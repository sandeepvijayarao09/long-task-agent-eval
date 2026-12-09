"""LLM judges.

* Rubric judge: reads the final code (no execution) and grades every rubric item pass/fail with a confidence.
* Step-risk judge: reads one step's diff plus the requirements so far and estimates the chance that the step
  failed its change or broke an earlier requirement. Its score feeds the review sampler.
"""
from __future__ import annotations

import json
import re

from . import llm
from .tasks import Task

RUBRIC_SYSTEM = """You are a strict code reviewer grading an agent's work against a rubric.
You can only read the code; you cannot run it. Grade every rubric item independently.
An item passes only if the code, as written, clearly satisfies it, including edge cases the item names.
Reply with JSON only:
{"items": [{"id": <int>, "verdict": "pass" | "fail", "confidence": <0-100 that your verdict is right>, "reason": "<short>"}]}"""

RISK_SYSTEM = """You review one step of a long coding project done by an agent.
Given the requirements so far, the change requested at this step and the diff the agent made, estimate the
probability (0-100) that after this step at least one requirement is NOT met: either the new change is wrong or
incomplete, or the diff broke an earlier requirement. Read the diff carefully for removed or rewritten behaviour.
Reply with JSON only: {"risk": <0-100>, "reason": "<short>"}"""

JSON_RE = re.compile(r"\{.*\}", re.S)
FENCED_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n?```", re.S)


def _json(text: str, key: str | None = None) -> dict | None:
    """Extract the JSON object from a reply that may include prose or a fenced block.

    Tries fenced blocks first, then every '{' position (prose like `x = {}` must not break it), and returns
    the last object that decodes and (if given) contains ``key``.
    """
    dec = json.JSONDecoder()
    for block in reversed(FENCED_RE.findall(text)):
        try:
            d = json.loads(block)
            if isinstance(d, dict) and (key is None or key in d):
                return d
        except json.JSONDecodeError:
            pass
    found = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            d, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and (key is None or key in d):
            found = d
    return found


def rubric_prompt(task: Task, code: str) -> str:
    items = "\n".join(f"{i}. {s.rubric}" for i, s in enumerate(task.steps, 1))
    return (f"Project: {task.family.goal}.\n\nRubric items:\n{items}\n\n"
            f"Final code ({task.family.module}):\n```python\n{code}\n```")


def judge_run(task: Task, code: str, model: str = "sonnet") -> dict:
    reply = llm.complete(model, RUBRIC_SYSTEM, rubric_prompt(task, code))
    d = _json(reply.text, "items") or {}
    by_id = {}
    for it in d.get("items", []):
        try:
            by_id[int(it["id"])] = it
        except (KeyError, TypeError, ValueError):
            continue
    items = []
    for i in range(1, task.length + 1):
        it = by_id.get(i)
        if it is None:
            items.append({"id": i, "verdict": "fail", "confidence": 0, "p_pass": 0.5, "parsed": False})
            continue
        conf = max(0, min(100, float(it.get("confidence", 50)))) / 100
        passed = str(it.get("verdict", "")).lower() == "pass"
        items.append({"id": i, "verdict": "pass" if passed else "fail", "confidence": conf,
                      "p_pass": conf if passed else 1 - conf, "reason": str(it.get("reason", ""))[:300],
                      "parsed": True})
    return {"model": reply.model, "cost_usd": reply.cost_usd, "items": items}


def risk_prompt(task: Task, t: int, diff: str) -> str:
    reqs = "\n".join(f"{i}. {s.rubric}" for i, s in enumerate(task.steps[:t], 1))
    return (f"Project: {task.family.goal}.\n\nRequirements so far:\n{reqs}\n\n"
            f"Change requested at step {t}:\n{task.steps[t - 1].instruction}\n\nDiff made by the agent:\n{diff}")


def step_risk(task: Task, t: int, diff: str, model: str = "haiku") -> dict:
    reply = llm.complete(model, RISK_SYSTEM, risk_prompt(task, t, diff))
    d = _json(reply.text, "risk") or {}
    try:
        risk = max(0.0, min(100.0, float(d.get("risk", 50)))) / 100
        parsed = "risk" in d
    except (TypeError, ValueError):
        risk, parsed = 0.5, False
    return {"risk": risk, "reason": str(d.get("reason", ""))[:300], "parsed": parsed, "cost_usd": reply.cost_usd}
