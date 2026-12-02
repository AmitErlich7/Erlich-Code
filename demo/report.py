"""The text the splitter prints."""


def _money(amount):
    return f"${amount:.2f}"


def no_expenses():
    return [f"Total: {_money(0)}", "No expense"]


def summary(total, share, transactions):
    lines = [f"Total: {_money(total)}", f"Share: {_money(share)}"]
    if not transactions:
        lines.append("Everyone is settled up")
    for debtor, creditor, amount in transactions:
        lines.append(f"{debtor} owes {creditor} {_money(amount)}")
    return lines
