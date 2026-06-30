from dataclasses import dataclass, field


@dataclass
class Transaction:
    amount: float  # positive = income, negative = expense
    category: str


@dataclass
class Account:
    transactions: list = field(default_factory=list)

    def add_income(self, amount, category="income"):
        self.transactions.append(Transaction(abs(amount), category))

    def add_expense(self, amount, category):
        self.transactions.append(Transaction(-abs(amount), category))

    def balance(self):
        return sum(t.amount for t in self.transactions)

    def expense_transactions(self):
        # Should return only expenses (negative amounts).
        return [t for t in self.transactions]
