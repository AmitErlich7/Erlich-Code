"""Reading who paid what from a CSV file."""

import csv
from collections import defaultdict


def read_payments(csv_path):
    """Return the total each payer paid. Raises FileNotFoundError."""
    paid = defaultdict(float)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            paid[row["payer"].strip()] += float(row["amount"].strip())
    return paid
