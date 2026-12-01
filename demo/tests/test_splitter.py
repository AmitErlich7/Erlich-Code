"""Tests for the expense splitter, run the way a user runs it."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROGRAM = Path(__file__).resolve().parent.parent / "splitter.py"


def run(*arguments):
    return subprocess.run(
        [sys.executable, "-B", str(PROGRAM), *arguments],
        capture_output=True,
        text=True,
        timeout=10,
    )


def split(*payments):
    """Run the splitter on a CSV of "name,amount" rows."""
    with tempfile.TemporaryDirectory() as folder:
        expenses = Path(folder) / "expenses.csv"
        rows = ["payer,amount", *payments]
        expenses.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return run(str(expenses))


class SplitterTests(unittest.TestCase):
    def lines(self, *payments):
        done = split(*payments)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.splitlines()

    def test_prints_the_total_and_each_share_first(self):
        lines = self.lines("Dana,90", "Noa,30", "Omer,0")

        self.assertEqual(lines[:2], ["Total: 120.00", "Share: 40.00"])

    def test_lists_who_owes_whom(self):
        lines = self.lines("Dana,90", "Noa,30", "Omer,0")

        self.assertEqual(
            sorted(lines[2:]), ["Noa owes Dana 10.00", "Omer owes Dana 40.00"]
        )

    def test_adds_up_several_payments_by_one_person(self):
        lines = self.lines("Dana,50", "Noa,0", "Dana,30")

        self.assertEqual(lines, ["Total: 80.00", "Share: 40.00", "Noa owes Dana 40.00"])

    def test_rounds_an_uneven_split_to_cents(self):
        lines = self.lines("Dana,100", "Noa,0", "Omer,0")

        self.assertEqual(
            lines[1:],
            ["Share: 33.33", "Noa owes Dana 33.33", "Omer owes Dana 33.33"],
        )

    def test_says_when_everyone_is_settled_up(self):
        lines = self.lines("Dana,40", "Noa,40")

        self.assertEqual(
            lines, ["Total: 80.00", "Share: 40.00", "Everyone is settled up"]
        )

    def test_says_when_there_are_no_expenses(self):
        lines = self.lines()

        self.assertEqual(lines, ["Total: 0.00", "No expense"])

    def test_reports_a_missing_file_without_a_traceback(self):
        done = run("nothing.csv")

        self.assertEqual(done.returncode, 1)
        self.assertEqual(done.stderr.strip(), "File not found: nothing.csv")

    def test_explains_the_usage_when_no_file_is_given(self):
        done = run()

        self.assertEqual(done.returncode, 1)
        self.assertIn("Usage:", done.stderr)


if __name__ == "__main__":
    unittest.main()
