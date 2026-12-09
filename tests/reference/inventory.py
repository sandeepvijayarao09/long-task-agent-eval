"""Reference solution for the full inventory family (used only to test that the hidden checks are satisfiable)."""
import json


class Inventory:
    def __init__(self):
        self._stock = {}  # warehouse -> {name: qty}
        self._prices = {}
        self._hist = []

    @staticmethod
    def _k(name):
        return name.lower()

    def add(self, name, qty, warehouse="main", _log=True):
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            raise ValueError("qty must be a positive int")
        w = self._stock.setdefault(warehouse, {})
        w[self._k(name)] = w.get(self._k(name), 0) + qty
        if _log:
            self._hist.append(("add", self._k(name), qty, warehouse))

    def remove(self, name, qty, warehouse="main", _log=True):
        k = self._k(name)
        w = self._stock.get(warehouse, {})
        if k not in w:
            raise KeyError(name)
        if qty <= 0 or qty > w[k]:
            raise ValueError("bad qty")
        w[k] -= qty
        if w[k] == 0:
            del w[k]
        if _log:
            self._hist.append(("remove", k, qty, warehouse))

    add_item = add
    remove_item = remove

    def get_qty(self, name, warehouse=None):
        k = self._k(name)
        if warehouse is None:
            return sum(w.get(k, 0) for w in self._stock.values())
        return self._stock.get(warehouse, {}).get(k, 0)

    def _totals(self):
        t = {}
        for w in self._stock.values():
            for k, q in w.items():
                t[k] = t.get(k, 0) + q
        return t

    def items(self):
        return sorted(self._totals().items())

    def set_price(self, name, price):
        if price < 0:
            raise ValueError("negative price")
        self._prices[self._k(name)] = price

    def total_value(self):
        return round(sum(q * self._prices.get(k, 0) for k, q in self._totals().items()), 2)

    def history(self):
        return [h[:3] for h in self._hist]

    def to_json(self):
        return json.dumps({"stock": self._stock, "prices": self._prices})

    @classmethod
    def from_json(cls, s):
        d = json.loads(s)
        inv = cls()
        inv._stock = d["stock"]
        inv._prices = d["prices"]
        return inv

    def low_stock(self, threshold):
        return sorted(k for k, q in self._totals().items() if q < threshold)

    def transfer(self, name, qty, src, dst):
        self.remove(name, qty, src, _log=False)
        self.add(name, qty, dst, _log=False)
        self._hist.append(("transfer", self._k(name), qty, (src, dst)))

    def undo(self):
        if not self._hist:
            raise IndexError("nothing to undo")
        op, k, qty, where = self._hist.pop()
        if op == "add":
            self.remove(k, qty, where, _log=False)
        elif op == "remove":
            self.add(k, qty, where, _log=False)
        else:
            self.remove(k, qty, where[1], _log=False)
            self.add(k, qty, where[0], _log=False)
