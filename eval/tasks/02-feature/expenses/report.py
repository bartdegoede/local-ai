from collections import defaultdict


def category_totals(account):
    """Sum of signed amounts per category (expenses negative, income positive)."""
    totals = defaultdict(float)
    for t in account.transactions:
        totals[t.category] += t.amount
    return dict(totals)


def total_expenses(account):
    """Total money spent, as a positive number. Income is excluded."""
    return -sum(t.amount for t in account.expense_transactions())


def top_categories(account, n):
    """Return the top-n expense categories as (category, total_spent) tuples.

    total_spent is a POSITIVE number (sum of expense magnitudes in that
    category). Results are sorted by total_spent, highest first. Income
    transactions are not counted.
    """
    raise NotImplementedError("top_categories is not implemented yet")
