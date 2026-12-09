from . import Family, Step

S = Step

FAMILY = Family(
    name="ledger",
    module="ledger.py",
    goal="a small bank-ledger library in ledger.py",
    steps=(
        S(
            "Create ledger.py with a class Ledger: open_account(name) (ValueError if it already exists), "
            "deposit(name, amount) and balance(name). Amounts must be positive (ValueError). Unknown accounts raise "
            "KeyError.",
            "open_account rejects duplicates, deposit requires positive amounts, unknown accounts raise KeyError.",
            """
l = m.Ledger(); l.open_account("a"); l.deposit("a", 5)
assert l.balance("a") == 5
for f in (lambda: l.open_account("a"), lambda: l.deposit("a", 0), lambda: l.deposit("a", -2)):
    try: f()
    except ValueError: pass
    else: raise AssertionError("no ValueError")
try: l.balance("zz")
except KeyError: pass
else: raise AssertionError("no KeyError")
""",
        ),
        S(
            "Add withdraw(name, amount). Raise ValueError if the balance would go below zero.",
            "withdraw lowers the balance and refuses to go below zero with ValueError.",
            """
l = m.Ledger(); l.open_account("a"); l.deposit("a", 5); l.withdraw("a", 2)
assert l.balance("a") == 3
try: l.withdraw("a", 4)
except ValueError: pass
else: raise AssertionError("no ValueError")
assert l.balance("a") == 3
""",
        ),
        S(
            "Store money exactly as integer cents internally. balance() returns a float rounded to 2 decimals, so "
            "three deposits of 0.1 give exactly 0.3.",
            "Money is kept in integer cents; balance() is exact to 2 decimals (3 x 0.1 == 0.3).",
            """
l = m.Ledger(); l.open_account("a")
for _ in range(3): l.deposit("a", 0.1)
assert l.balance("a") == 0.3, l.balance("a")
""",
        ),
        S(
            "Add transfer(src, dst, amount). It is atomic: if it fails (unknown account, bad amount, insufficient "
            "funds) neither balance changes.",
            "transfer moves money and is atomic on failure.",
            """
l = m.Ledger(); l.open_account("a"); l.open_account("b"); l.deposit("a", 10); l.transfer("a", "b", 4)
assert l.balance("a") == 6 and l.balance("b") == 4
for args in (("a", "b", 50), ("a", "nope", 1)):
    try: l.transfer(*args)
    except (ValueError, KeyError): pass
    else: raise AssertionError("transfer should fail")
assert l.balance("a") == 6 and l.balance("b") == 4
""",
        ),
        S(
            "Add statement(name): a list of dicts with keys 'type', 'amount' and 'balance' (balance after the entry), "
            "in order. Types: 'deposit', 'withdraw', 'transfer_in', 'transfer_out'.",
            "statement lists type/amount/balance-after entries in order, with transfer_in/transfer_out types.",
            """
l = m.Ledger(); l.open_account("a"); l.open_account("b"); l.deposit("a", 10); l.withdraw("a", 1); l.transfer("a", "b", 2)
st = [(e["type"], e["amount"], e["balance"]) for e in l.statement("a")]
assert st == [("deposit", 10, 10), ("withdraw", 1, 9), ("transfer_out", 2, 7)], st
assert [(e["type"], e["balance"]) for e in l.statement("b")] == [("transfer_in", 2)]
""",
        ),
        S(
            "open_account(name, overdraft=0): withdraw and transfer may take the balance down to -overdraft, not below.",
            "Accounts have an overdraft limit; balances may go down to -overdraft but not below.",
            """
l = m.Ledger(); l.open_account("a", overdraft=5); l.withdraw("a", 5)
assert l.balance("a") == -5
try: l.withdraw("a", 0.01)
except ValueError: pass
else: raise AssertionError("no ValueError")
""",
            ("cross-cutting",),
        ),
        S(
            "Add close_account(name): only allowed when the balance is exactly 0 (ValueError otherwise). Operations on "
            "a closed account raise KeyError; the name may be opened again as a fresh account.",
            "close_account requires a zero balance; closed accounts raise KeyError and can be reopened fresh.",
            """
l = m.Ledger(); l.open_account("a"); l.deposit("a", 1)
try: l.close_account("a")
except ValueError: pass
else: raise AssertionError("no ValueError")
l.withdraw("a", 1); l.close_account("a")
try: l.deposit("a", 1)
except KeyError: pass
else: raise AssertionError("no KeyError")
l.open_account("a"); assert l.balance("a") == 0
""",
        ),
        S(
            "open_account(name, overdraft=0, currency='USD'). Transfers between accounts with different currencies "
            "raise ValueError.",
            "Accounts carry a currency (default USD) and cross-currency transfers raise ValueError.",
            """
l = m.Ledger(); l.open_account("u"); l.open_account("e", currency="EUR"); l.deposit("u", 5)
try: l.transfer("u", "e", 1)
except ValueError: pass
else: raise AssertionError("no ValueError")
assert l.balance("u") == 5 and l.balance("e") == 0
""",
        ),
        S(
            "Add apply_fees(fee): charge fee to every open account whose balance is below 100. A fee may push the "
            "balance past the overdraft limit. Record it in statements with type 'fee'.",
            "apply_fees charges accounts under 100 (ignoring overdraft) and records 'fee' entries.",
            """
l = m.Ledger(); l.open_account("a"); l.open_account("b"); l.deposit("b", 200); l.apply_fees(2.5)
assert l.balance("a") == -2.5 and l.balance("b") == 200
assert l.statement("a")[-1]["type"] == "fee"
""",
        ),
        S(
            "Add accounts() returning the sorted names of open accounts, and total(currency='USD') returning the sum of "
            "balances in that currency.",
            "accounts() lists open accounts sorted; total(currency) sums balances of that currency.",
            """
l = m.Ledger(); l.open_account("b"); l.open_account("a"); l.open_account("e", currency="EUR")
l.deposit("a", 1.25); l.deposit("b", 2); l.deposit("e", 7); l.open_account("c"); l.close_account("c")
assert list(l.accounts()) == ["a", "b", "e"] and l.total() == 3.25 and l.total("EUR") == 7
""",
        ),
        S(
            "Add apply_interest(rate): add interest to every positive balance, rounded half-up to the cent, recorded "
            "as type 'interest'. Example: balance 10.05 at rate 0.1 gains 1.01 (1.005 rounds up).",
            "apply_interest credits positive balances with half-up cent rounding and records 'interest'.",
            """
l = m.Ledger(); l.open_account("a"); l.open_account("b", overdraft=10); l.deposit("a", 10.05); l.withdraw("b", 3)
l.apply_interest(0.1)
assert l.balance("a") == 11.06 and l.balance("b") == -3, (l.balance("a"), l.balance("b"))
assert l.statement("a")[-1]["type"] == "interest"
""",
        ),
        S(
            "Rename balance() to get_balance(); keep balance() as a deprecated alias. Every statement entry must also "
            "get a 'seq' key: an integer that increases across the whole ledger, not per account.",
            "get_balance exists with balance as alias, and statement entries carry a ledger-wide increasing 'seq'.",
            """
l = m.Ledger(); l.open_account("a"); l.open_account("b"); l.deposit("a", 1); l.deposit("b", 1); l.deposit("a", 1)
assert l.get_balance("a") == 2 == l.balance("a")
sa = [e["seq"] for e in l.statement("a")]; sb = [e["seq"] for e in l.statement("b")]
assert sa[0] < sb[0] < sa[1], (sa, sb)
""",
            ("refactor",),
        ),
    ),
)
