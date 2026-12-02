"""The text the splitter prints."""


def no_expenses():
    return ["Total: 0.00", "No expense"]


def summary(total, share, transactions):
    lines = [f"Total: {total:.2f}", f"Share: {share:.2f}"]
    if not transactions:
        lines.append("Everyone is settled up")
    for debtor, creditor, amount in transactions:
        lines.append(f"{debtor} owes {creditor} {amount:.2f}")
    return lines
