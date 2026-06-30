from collections import defaultdict


def category_totals(account):
    """Sum of signed amounts per category (expenses negative, income positive)."""
    totals = defaultdict(float)
    for t in account.transactions:
        totals[t.category] += t.amount
    return dict(totals)


def total_expenses(account):
    """Total money spent, as a positive number. Income must be excluded."""
    return -sum(t.amount for t in account.expense_transactions())
