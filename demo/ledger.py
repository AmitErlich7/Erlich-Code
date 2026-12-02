"""Reading who paid what from a CSV file."""

import csv
from collections import defaultdict


def read_payments(csv_path):
    """Return the total each payer paid.

    Raises FileNotFoundError if the file is missing and ValueError if any
    amount in the CSV is negative.
    """
    paid = defaultdict(float)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            payer = row["payer"].strip()
            raw_amount = row["amount"].strip()
            amount = float(raw_amount)
            if amount < 0:
                raise ValueError(f"Negative amount for {payer}: {raw_amount}")
            paid[payer] += amount
    return paid
