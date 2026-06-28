from expenses import Account, category_totals, top_categories, total_expenses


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


def test_top_categories():
    acc = Account()
    acc.add_income(5000)  # income must be ignored
    acc.add_expense(100, "food")
    acc.add_expense(50, "food")
    acc.add_expense(80, "rent")
    acc.add_expense(20, "fun")
    assert top_categories(acc, 2) == [("food", 150.0), ("rent", 80.0)]


def test_top_categories_n_larger_than_categories():
    acc = Account()
    acc.add_expense(40, "food")
    acc.add_expense(10, "fun")
    assert top_categories(acc, 5) == [("food", 40.0), ("fun", 10.0)]
