import sys

from ledger import read_payments
from report import no_expenses, summary
from settle import settle


def main():
    if len(sys.argv) < 2:
        print("Usage: python splitter.py <path_to_csv>", file=sys.stderr)
        sys.exit(1)

    csv_path = sys.argv[1]
    try:
        paid = read_payments(csv_path)
    except FileNotFoundError:
        print(f"File not found: {csv_path}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

    lines = summary(*settle(paid)) if paid else no_expenses()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
