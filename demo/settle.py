"""Working out who owes whom."""


def settle(paid):
    """Return (total, share, transactions) for a non-empty dict of payments.

    Each transaction is (debtor, creditor, amount).
    """
    total = sum(paid.values())
    share = total / len(paid)

    # Positive balance = owed money, negative = owes money
    net = {person: paid[person] - share for person in paid}
    debtors = sorted((person, -bal) for person, bal in net.items() if bal < 0)
    creditors = sorted((person, bal) for person, bal in net.items() if bal > 0)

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
    return total, share, transactions
