"""Test of one requested change: print the total and share before the debts.

Run with the path of a splitter program. Exit status 0 means it passed.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

CSV = "payer,amount\nDana,90\nNoa,30\nOmer,0\n"
SUMMARY = ["Total: 120.00", "Share: 40.00"]
DEBTS = ["Noa owes Dana 10.00", "Omer owes Dana 40.00"]


def main():
    program = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as folder:
        expenses = Path(folder) / "expenses.csv"
        expenses.write_text(CSV, encoding="ascii")
        done = subprocess.run(
            [sys.executable, "-B", str(program), str(expenses)],
            capture_output=True,
            text=True,
            timeout=10,
        )

    lines = done.stdout.splitlines()
    # The summary comes first; the debts may follow in either order
    if done.returncode == 0 and lines[:2] == SUMMARY and sorted(lines[2:]) == DEBTS:
        print("passed")
        return 0
    print(f"expected {SUMMARY + DEBTS}")
    print(f"got      {lines}")
    print(done.stderr, end="")
    return 1


if __name__ == "__main__":
    sys.exit(main())
