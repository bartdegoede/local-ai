from expenses import Account


def test_balance():
    acc = Account()
    acc.add_income(1000)
    acc.add_expense(200, "food")
    assert acc.balance() == 800


def test_expense_transactions_only_returns_expenses():
    acc = Account()
    acc.add_income(500)
    acc.add_expense(100, "food")
    txns = acc.expense_transactions()
    assert len(txns) == 1
    assert txns[0].amount == -100
