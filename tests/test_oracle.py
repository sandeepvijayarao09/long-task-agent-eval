from pathlib import Path

import pytest

from lte.oracle import label_steps, run_checks
from lte.tasks import families

REF = Path(__file__).parent / "reference"


@pytest.mark.parametrize("name", ["inventory", "textkit", "ledger"])
def test_reference_passes_every_hidden_check(name, tmp_path):
    fam = families()[name]
    (tmp_path / fam.module).write_text((REF / fam.module).read_text())
    res = run_checks(tmp_path, fam, len(fam.steps))
    failed = [(i + 1, r["error"]) for i, r in enumerate(res) if not r["passed"]]
    assert not failed, failed


def test_missing_module_fails_all(tmp_path):
    fam = families()["ledger"]
    assert all(not r["passed"] for r in run_checks(tmp_path, fam, 3))


def test_syntax_error_is_crash(tmp_path):
    fam = families()["textkit"]
    (tmp_path / fam.module).write_text("def broken(:\n")
    res = run_checks(tmp_path, fam, 2)
    assert all(r["error"].startswith("import:") for r in res)
    labels = label_steps([res[:1], res])
    assert labels[1]["modes"][0] == "crash"


def test_infinite_loop_times_out(tmp_path):
    fam = families()["textkit"]
    (tmp_path / fam.module).write_text("while True:\n    pass\n")
    res = run_checks(tmp_path, fam, 1, timeout=2)
    assert res[0]["error"] == "timeout"


def test_label_steps_regression_and_incomplete():
    ok, bad = {"passed": True, "error": ""}, {"passed": False, "error": "AssertionError"}
    per_step = [[ok], [ok, bad], [bad, ok, ok]]
    labels = label_steps(per_step)
    assert labels[0]["error"] is False
    assert labels[1]["modes"] == ["incomplete"]
    assert labels[2]["modes"] == ["regression"] and labels[2]["broke"] == [1]


def test_label_steps_inherited_bug_is_not_a_new_root_error():
    ok = {"passed": True, "error": ""}
    shadow = {"passed": False, "error": "TypeError: 'dict' object is not callable | at: inv.items()"}
    labels = label_steps([[ok], [ok, shadow], [ok, shadow, shadow]])
    assert labels[1]["root"] and labels[1]["modes"] == ["incomplete"]
    assert labels[2]["error"] and not labels[2]["root"] and labels[2]["modes"] == ["inherited"]
    bare = {"passed": False, "error": "AssertionError:  | at: x"}
    labels = label_steps([[bare], [bare, bare]])
    assert labels[1]["root"], "bare AssertionErrors are too generic to call inherited"
