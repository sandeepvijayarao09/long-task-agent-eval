import json

import numpy as np
import pytest

from lte import agent, llm
from lte.agent import diff_stats, parse_reply, run_task
from lte.sampler import StepRec, budget_for_recall, evaluate, recall_at
from lte.stats import auroc, cluster_bootstrap, cohen_kappa, wilson
from lte.tasks import families

REF = __import__("pathlib").Path(__file__).parent / "reference"


def test_parse_reply_blocks_and_fences():
    text = ('<file path="ledger.py">\n```python\nx = 1\n```\n</file>\n<file path="../evil.py">bad</file>'
            "<notes>\nremember x\n</notes>\n<confidence>87</confidence>")
    p = parse_reply(text, {"ledger.py"})
    assert p.files == {"ledger.py": "x = 1\n"} and p.notes == "remember x\n" and p.confidence == 87 and p.ok


def test_parse_reply_garbage_is_format_failure():
    p = parse_reply("I think the answer is 42", {"ledger.py"})
    assert not p.ok and p.files == {} and p.notes is None


def test_diff_stats():
    assert diff_stats("a\nb\nc", "a\nB\nc\nd") == {"added": 2, "removed": 1, "before_lines": 3, "after_lines": 4}


def test_stats_helpers():
    lo, hi = wilson(8, 10)
    assert 0.49 < lo < 0.5 and 0.94 < hi < 0.95
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert abs(cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0])) < 1e-9
    assert auroc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    lo, hi = cluster_bootstrap([1, 1, 1, 0], lambda cs: float(np.mean(cs)), n=500)
    assert 0 <= lo <= 0.75 <= hi <= 1


def test_recall_and_budget():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], bool)
    s = np.array([9, 1, 1, 8, 1, 1, 1, 1, 1, 1], float)
    assert recall_at(s, y, 0.2)[0] == 1.0
    assert budget_for_recall(s, y, 1.0) == 0.2


def _rec(fam, err, risk, i):
    feats = {"llm_risk": risk, "removed_frac": 0.0, "log_removed": 0.0, "log_added": 1.0, "low_conf": 0.1,
             "not_compiles": 0.0, "format_fail": 0.0, "cross_cutting": 0.0, "refactor": 0.0, "position": i / 10}
    return StepRec(f"{fam}-r", fam, 10, i, err, ["regression"] if err else [], feats)


def test_sampler_prefers_informative_signal():
    recs = [_rec(f, i % 5 == 0, 0.9 if i % 5 == 0 else 0.1, i) for f in ("a", "b", "c") for i in range(20)]
    res = evaluate(recs, n_random=50)
    assert res["strategies"]["llm_risk"]["recall"]["0.2"] == 1.0
    assert res["strategies"]["combined_lofo"]["recall"]["0.3"] == 1.0
    assert 0.1 < res["strategies"]["random"]["recall"]["0.2"] < 0.35


class FakeAgent:
    """Replies with a reference solution (or a broken one at a chosen step) instead of calling a model."""

    def __init__(self, fam, break_at=None):
        self.code = (REF / fam.module).read_text()
        self.break_at = break_at
        self.t = 0

    def __call__(self, model, system, prompt, sample=0, **kw):
        self.t += 1
        code = self.code
        if self.break_at and self.t >= self.break_at:
            code = code.replace("return round(self._get(name)[\"bal\"] / 100, 2)", "return 0")
        text = f'<file path="ledger.py">\n{code}</file>\n<notes>\nstep {self.t}\n</notes>\n<confidence>90</confidence>'
        return llm.Reply(text, 0.0, "fake", False, 0.0)


@pytest.mark.parametrize("break_at,expect", [(None, []), (3, [3, 4])])
def test_run_task_end_to_end_with_fake_agent(tmp_path, monkeypatch, break_at, expect):
    fam = families()["ledger"]
    monkeypatch.setattr(agent.llm, "complete", FakeAgent(fam, break_at))
    s = run_task(fam.task(4), tmp_path, model="fake", sample=0)
    assert s["error_steps"] == expect
    assert s["success"] is (break_at is None)
    traj = [json.loads(x) for x in (tmp_path / s["run_id"] / "trajectory.jsonl").read_text().splitlines()]
    assert len(traj) == 4 and (tmp_path / s["run_id"] / "checkpoints" / "step_04" / "NOTES.md").exists()
    if break_at:
        assert "regression" in traj[2]["label"]["modes"] and traj[2]["label"]["broke"] == [1, 2]


def test_cache_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("LTE_REPLAY", "1")
    with pytest.raises(llm.CacheMiss):
        llm.complete("haiku", "sys", "prompt")
    key = llm.cache_key("haiku", "sys", "prompt", 0)
    (tmp_path / f"{key}.json").write_text(json.dumps({"model": "m", "text": "hi", "cost_usd": 0.001}))
    r = llm.complete("haiku", "sys", "prompt")
    assert r.text == "hi" and r.cached
