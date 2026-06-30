from expenses import Account, category_totals, total_expenses


def test_total_expenses_excludes_income():
    acc = Account()
    acc.add_income(1000)
    acc.add_expense(200, "food")
    acc.add_expense(50, "transport")
    assert total_expenses(acc) == 250


def test_category_totals():
    acc = Account()
    acc.add_expense(100, "food")
    acc.add_expense(50, "food")
    assert category_totals(acc)["food"] == -150
