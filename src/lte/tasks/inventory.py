from . import Family, Step

S = Step

FAMILY = Family(
    name="inventory",
    module="inventory.py",
    goal="a small stock-keeping library in inventory.py",
    steps=(
        S(
            "Create inventory.py with a class Inventory. add_item(name, qty) adds stock; get_qty(name) returns the "
            "quantity (0 for unknown items). qty must be a positive int, otherwise raise ValueError.",
            "Inventory.add_item(name, qty) accumulates stock, get_qty returns 0 for unknown items, and non-positive "
            "quantities raise ValueError.",
            """
inv = m.Inventory(); inv.add_item("apple", 3); inv.add_item("apple", 2)
assert inv.get_qty("apple") == 5 and inv.get_qty("pear") == 0
for bad in (0, -1):
    try: inv.add_item("apple", bad)
    except ValueError: pass
    else: raise AssertionError("no ValueError")
""",
        ),
        S(
            "Add remove_item(name, qty). Raise KeyError if the item is not stocked, ValueError if qty is more than "
            "what is in stock. When an item reaches 0 it is removed entirely.",
            "remove_item lowers stock, raises KeyError for unstocked items and ValueError when removing more than "
            "is stocked.",
            """
inv = m.Inventory(); inv.add_item("nut", 4); inv.remove_item("nut", 1)
assert inv.get_qty("nut") == 3
try: inv.remove_item("bolt", 1)
except KeyError: pass
else: raise AssertionError("no KeyError")
try: inv.remove_item("nut", 9)
except ValueError: pass
else: raise AssertionError("no ValueError")
inv.remove_item("nut", 3); assert inv.get_qty("nut") == 0
""",
        ),
        S(
            "Add items(), returning a list of (name, qty) tuples sorted by name, for items currently in stock.",
            "items() returns (name, qty) tuples sorted by name and omits items that reached zero.",
            """
inv = m.Inventory(); inv.add_item("b", 1); inv.add_item("a", 2); inv.add_item("c", 1); inv.remove_item("c", 1)
assert list(inv.items()) == [("a", 2), ("b", 1)], inv.items()
""",
        ),
        S(
            "Add prices: set_price(name, price) with price >= 0 (ValueError otherwise), and total_value() returning "
            "the sum of qty*price over stocked items rounded to 2 decimals. Items with no price count as 0.",
            "set_price rejects negative prices; total_value sums qty*price rounded to 2 decimals, unpriced items = 0.",
            """
inv = m.Inventory(); inv.add_item("a", 3); inv.add_item("b", 1); inv.set_price("a", 1.1)
assert inv.total_value() == 3.3, inv.total_value()
try: inv.set_price("a", -1)
except ValueError: pass
else: raise AssertionError("no ValueError")
""",
        ),
        S(
            "Item names must be case-insensitive: 'Apple' and 'apple' are the same item everywhere (stock, prices, "
            "removal). items() reports names in lowercase.",
            "Names are case-insensitive across add/remove/get/prices and items() reports lowercase names.",
            """
inv = m.Inventory(); inv.add_item("Apple", 2); inv.add_item("apple", 1); inv.set_price("APPLE", 2)
assert inv.get_qty("aPPle") == 3 and list(inv.items()) == [("apple", 3)] and inv.total_value() == 6
inv.remove_item("APPLE", 3); assert inv.get_qty("apple") == 0
""",
            ("cross-cutting",),
        ),
        S(
            "Record history: history() returns a list of (op, name, qty) tuples in order, where op is 'add' or "
            "'remove' and name is lowercase.",
            "history() lists ('add'|'remove', lowercase name, qty) tuples in call order.",
            """
inv = m.Inventory(); inv.add_item("X", 2); inv.remove_item("x", 1)
assert list(inv.history()) == [("add", "x", 2), ("remove", "x", 1)], inv.history()
""",
        ),
        S(
            "Rename add_item to add and remove_item to remove. Old names must keep working as aliases.",
            "add/remove exist and add_item/remove_item still work as aliases with the same behaviour.",
            """
inv = m.Inventory(); inv.add("a", 2); inv.add_item("a", 1); inv.remove("a", 1); inv.remove_item("a", 1)
assert inv.get_qty("a") == 1
""",
            ("refactor",),
        ),
        S(
            "Add to_json() returning a JSON string, and a classmethod Inventory.from_json(s) that restores quantities "
            "and prices exactly.",
            "to_json/from_json round-trip quantities and prices.",
            """
inv = m.Inventory(); inv.add("a", 2); inv.add("b", 5); inv.set_price("a", 0.5)
inv2 = m.Inventory.from_json(inv.to_json())
assert inv2.get_qty("a") == 2 and inv2.get_qty("b") == 5 and inv2.total_value() == 1.0
""",
        ),
        S(
            "Add low_stock(threshold) returning the sorted names of stocked items with qty strictly below threshold.",
            "low_stock(threshold) returns sorted names with 0 < qty < threshold.",
            """
inv = m.Inventory(); inv.add("b", 1); inv.add("a", 2); inv.add("c", 9)
assert list(inv.low_stock(3)) == ["a", "b"], inv.low_stock(3)
""",
        ),
        S(
            "Support several warehouses: add(name, qty, warehouse='main') and remove(name, qty, warehouse='main'). "
            "get_qty(name, warehouse=None) returns the total across warehouses when warehouse is None. items(), "
            "total_value() and low_stock() work on totals across warehouses.",
            "Warehouses: add/remove take warehouse='main'; get_qty(name) without a warehouse and items()/"
            "total_value()/low_stock() use totals across warehouses.",
            """
inv = m.Inventory(); inv.add("a", 2); inv.add("a", 3, warehouse="east"); inv.set_price("a", 1)
assert inv.get_qty("a") == 5 and inv.get_qty("a", warehouse="east") == 3 and inv.get_qty("a", "main") == 2
assert list(inv.items()) == [("a", 5)] and inv.total_value() == 5 and list(inv.low_stock(6)) == ["a"]
try: inv.remove("a", 3, warehouse="main")
except ValueError: pass
else: raise AssertionError("no ValueError")
""",
            ("cross-cutting",),
        ),
        S(
            "Add transfer(name, qty, src, dst) moving stock between warehouses, with the same errors as remove for "
            "the source. Record it in history as ('transfer', name, qty).",
            "transfer moves stock between warehouses, validates the source like remove, and is recorded in history.",
            """
inv = m.Inventory(); inv.add("a", 4); inv.transfer("a", 3, "main", "west")
assert inv.get_qty("a", "west") == 3 and inv.get_qty("a", "main") == 1 and inv.get_qty("a") == 4
assert list(inv.history())[-1] == ("transfer", "a", 3)
try: inv.transfer("a", 5, "main", "west")
except ValueError: pass
else: raise AssertionError("no ValueError")
""",
        ),
        S(
            "Add undo(): revert the most recent add, remove or transfer and drop it from history. Raise IndexError "
            "when there is nothing to undo.",
            "undo() reverts the latest add/remove/transfer, removes it from history, IndexError when empty.",
            """
inv = m.Inventory(); inv.add("a", 2); inv.transfer("a", 1, "main", "west"); inv.undo()
assert inv.get_qty("a", "main") == 2 and inv.get_qty("a", "west") == 0 and len(list(inv.history())) == 1
inv.undo(); assert inv.get_qty("a") == 0
try: inv.undo()
except IndexError: pass
else: raise AssertionError("no IndexError")
""",
        ),
    ),
)
