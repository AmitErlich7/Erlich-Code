import csv
import sys
from collections import defaultdict


def main():
    if len(sys.argv) < 2:
        print("Usage: python splitter.py <path_to_csv>", file=sys.stderr)
        sys.exit(1)

    csv_path = sys.argv[1]

    # Read CSV and accumulate amounts paid per person
    paid = defaultdict(float)
    persons = set()

    try:
        f = open(csv_path, newline="")
    except FileNotFoundError:
        print(f"File not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    with f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["payer"].strip()
            amount = float(row["amount"].strip())
            paid[name] += amount
            persons.add(name)

    n = len(persons)
    if n == 0:
        print(f"Total: 0.00")
        print("No expense")
        return

    total = sum(paid.values())
    share = total / n

    print(f"Total: {total:.2f}")
    print(f"Share: {share:.2f}")

    # Compute net balance: positive = owed money, negative = owes money
    net = {}
    for person in persons:
        net[person] = paid[person] - share

    # Separate debtors (net < 0) and creditors (net > 0)
    debtors = [(person, -bal) for person, bal in net.items() if bal < 0]
    creditors = [(person, bal) for person, bal in net.items() if bal > 0]

    # Sort for deterministic output
    debtors.sort()
    creditors.sort()

    # Settle debts greedily
    i = 0
    j = 0
    transactions = []
    while i < len(debtors) and j < len(creditors):
        debtor, deb_amount = debtors[i]
        creditor, cred_amount = creditors[j]
        amount = min(deb_amount, cred_amount)
        if amount > 0:
            transactions.append((debtor, creditor, amount))
            debtors[i] = (debtor, deb_amount - amount)
            creditors[j] = (creditor, cred_amount - amount)
        if deb_amount == amount:
            i += 1
        if cred_amount == amount:
            j += 1

    if not transactions:
        print("Everyone is settled up")
    # Print one line per debt
    for debtor, creditor, amount in transactions:
        print(f"{debtor} owes {creditor} {amount:.2f}")


if __name__ == "__main__":
    main()
