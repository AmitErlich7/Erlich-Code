"""Acceptance test for the model comparison: names and plain amounts.

The request the models get says: payer names that differ only by capital
letters or extra spaces are one person, shown as first written, and amounts are
printed as plain numbers with two decimals and no currency symbol.

This test uses an input that is not in the demo's own tests. It lives outside
the demo folder, so no model can read it, and it is never in the search index.

Run with the path of a splitter program. Exit status 0 means it passed. On a
failure it prints one line saying why.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

# Dana is written three ways and Noa two. The first spelling is the one shown.
CSV = "payer,amount\nDana,50\nnoa,20\ndana ,40\nNoa,10\nOmer,0\n"
EXPECTED_START = ["Total: 120.00", "Share: 40.00"]
EXPECTED_DEBTS = ["Omer owes Dana 40.00", "noa owes Dana 10.00"]


def main():
    program = Path(sys.argv[1]).resolve()
    if not program.is_file():
        print(f"{program.name} does not exist")
        return 1
    with tempfile.TemporaryDirectory() as folder:
        expenses = Path(folder) / "expenses.csv"
        expenses.write_text(CSV, encoding="ascii")
        try:
            done = subprocess.run(
                [sys.executable, "-B", str(program), str(expenses)],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except subprocess.TimeoutExpired:
            print("the program did not finish in 10 s")
            return 1

    if done.returncode != 0:
        error = done.stderr.strip().splitlines()
        print(f"the program failed: {error[-1] if error else done.returncode}")
        return 1
    lines = done.stdout.splitlines()
    if lines[:2] != EXPECTED_START or sorted(lines[2:]) != EXPECTED_DEBTS:
        print(f"unexpected output: {lines}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
