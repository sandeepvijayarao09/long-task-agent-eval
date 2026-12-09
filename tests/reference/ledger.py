"""Reference solution for the full ledger family."""
from decimal import ROUND_HALF_UP, Decimal


def _c(amount):
    return int((Decimal(str(amount)) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


class Ledger:
    def __init__(self):
        self._acc = {}
        self._seq = 0

    def open_account(self, name, overdraft=0, currency="USD"):
        if name in self._acc:
            raise ValueError("exists")
        self._acc[name] = {"bal": 0, "od": _c(overdraft), "cur": currency, "st": []}

    def _get(self, name):
        if name not in self._acc:
            raise KeyError(name)
        return self._acc[name]

    def _log(self, a, typ, cents):
        self._seq += 1
        a["st"].append({"type": typ, "amount": cents / 100, "balance": a["bal"] / 100, "seq": self._seq})

    @staticmethod
    def _pos(amount):
        c = _c(amount)
        if c <= 0:
            raise ValueError("amount must be positive")
        return c

    def deposit(self, name, amount):
        a = self._get(name)
        c = self._pos(amount)
        a["bal"] += c
        self._log(a, "deposit", c)

    def withdraw(self, name, amount):
        a = self._get(name)
        c = self._pos(amount)
        if a["bal"] - c < -a["od"]:
            raise ValueError("insufficient funds")
        a["bal"] -= c
        self._log(a, "withdraw", c)

    def get_balance(self, name):
        return round(self._get(name)["bal"] / 100, 2)

    balance = get_balance

    def transfer(self, src, dst, amount):
        a, b = self._get(src), self._get(dst)
        c = self._pos(amount)
        if a["cur"] != b["cur"]:
            raise ValueError("currency mismatch")
        if a["bal"] - c < -a["od"]:
            raise ValueError("insufficient funds")
        a["bal"] -= c
        b["bal"] += c
        self._log(a, "transfer_out", c)
        self._log(b, "transfer_in", c)

    def statement(self, name):
        return list(self._get(name)["st"])

    def close_account(self, name):
        if self._get(name)["bal"] != 0:
            raise ValueError("balance not zero")
        del self._acc[name]

    def apply_fees(self, fee):
        c = self._pos(fee)
        for a in self._acc.values():
            if a["bal"] < 10000:
                a["bal"] -= c
                self._log(a, "fee", c)

    def accounts(self):
        return sorted(self._acc)

    def total(self, currency="USD"):
        return round(sum(a["bal"] for a in self._acc.values() if a["cur"] == currency) / 100, 2)

    def apply_interest(self, rate):
        for a in self._acc.values():
            if a["bal"] > 0:
                c = int((Decimal(a["bal"]) * Decimal(str(rate))).quantize(Decimal(1), rounding=ROUND_HALF_UP))
                if c:
                    a["bal"] += c
                    self._log(a, "interest", c)
