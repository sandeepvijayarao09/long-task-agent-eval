from lte.judge import _json, judge_run
from lte import judge, llm
from lte.tasks import families


def test_json_extraction_ignores_braces_in_prose():
    text = ('Bug: `self.items = {}` shadows items().\n\n```json\n{"items": [{"id": 1, "verdict": "fail", '
            '"confidence": 90, "reason": "x"}]}\n```')
    assert _json(text, "items")["items"][0]["verdict"] == "fail"
    assert _json('prose {} then {"risk": 40, "reason": "r"}', "risk")["risk"] == 40
    assert _json("no json here", "risk") is None


def test_judge_run_maps_confidence_to_p_pass(monkeypatch):
    reply = '{"items": [{"id": 1, "verdict": "pass", "confidence": 80}, {"id": 2, "verdict": "fail", "confidence": 70}]}'
    monkeypatch.setattr(judge.llm, "complete", lambda *a, **k: llm.Reply(reply, 0.0, "fake", False, 0.0))
    out = judge_run(families()["ledger"].task(3), "code", "fake")
    p = [round(it["p_pass"], 2) for it in out["items"]]
    assert p == [0.8, 0.3, 0.5] and [it["parsed"] for it in out["items"]] == [True, True, False]
