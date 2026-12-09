"""Risk-based step sampler: decide which agent steps a person should review.

Every step gets a risk score from cheap signals (diff shape, agent confidence, compile check, task tags) and
from the step-risk LLM judge. A reviewer with budget b reads the top b-fraction of steps in the pool.
We compare strategies by recall of erroneous steps (reference labels from the hidden checks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .stats import auroc, fit_logreg, predict_logreg, standardize

FEATURES = ["llm_risk", "removed_frac", "log_removed", "log_added", "low_conf", "not_compiles", "format_fail",
            "cross_cutting", "refactor", "position"]


@dataclass
class StepRec:
    run_id: str
    family: str
    length: int
    step: int
    error: bool
    modes: list[str]
    feats: dict[str, float] = field(default_factory=dict)
    model: str = ""


def features(rec: dict, length: int, risk: float | None) -> dict[str, float]:
    d = rec["diff"]
    conf = rec.get("confidence")
    return {
        "llm_risk": 0.5 if risk is None else risk,
        "removed_frac": d["removed"] / max(1, d["before_lines"]),
        "log_removed": math.log1p(d["removed"]),
        "log_added": math.log1p(d["added"]),
        "low_conf": 1.0 if conf is None else (100 - conf) / 100,
        "not_compiles": 0.0 if rec["compiles"] else 1.0,
        "format_fail": 0.0 if rec["format_ok"] else 1.0,
        "cross_cutting": 1.0 if "cross-cutting" in rec.get("tags", []) else 0.0,
        "refactor": 1.0 if "refactor" in rec.get("tags", []) else 0.0,
        "position": rec["step"] / length,
    }


def heuristic_score(f: dict[str, float]) -> float:
    """Hand-set rule: hard failures first, then how much old code was removed, then low confidence and tags."""
    return (10 * (f["not_compiles"] + f["format_fail"]) + 2 * f["removed_frac"] + f["low_conf"]
            + 0.5 * (f["cross_cutting"] + f["refactor"]))


def lofo_logreg_scores(recs: list[StepRec], cols: list[str] = FEATURES) -> np.ndarray:
    """Leave-one-family-out: each family is scored by a model trained only on the other families."""
    X = np.array([[r.feats[c] for c in cols] for r in recs], float)
    y = np.array([r.error for r in recs], float)
    fams = np.array([r.family for r in recs])
    out = np.zeros(len(recs))
    for fam in sorted(set(fams)):
        tr, te = fams != fam, fams == fam
        if y[tr].min() == y[tr].max():
            out[te] = y[tr].mean()
            continue
        Xtr, mu, sd = standardize(X[tr])
        w = fit_logreg(Xtr, y[tr])
        out[te] = predict_logreg(w, standardize(X[te], mu, sd)[0])
    return out


def strategy_scores(recs: list[StepRec], seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "random": rng.random(len(recs)),
        "last_steps": np.array([r.feats["position"] + 1e-3 * rng.random() for r in recs]),
        "heuristic": np.array([heuristic_score(r.feats) for r in recs]),
        "llm_risk": np.array([r.feats["llm_risk"] + 1e-6 * rng.random() for r in recs]),
        "combined_lofo": lofo_logreg_scores(recs),
    }


def recall_at(scores: np.ndarray, y: np.ndarray, budget: float) -> tuple[float, np.ndarray]:
    k = int(math.ceil(budget * len(y)))
    order = np.argsort(-scores, kind="stable")
    picked = np.zeros(len(y), bool)
    picked[order[:k]] = True
    total = y.sum()
    return (float((picked & y).sum() / total) if total else float("nan")), picked


def budget_for_recall(scores: np.ndarray, y: np.ndarray, target: float) -> float:
    order = np.argsort(-scores, kind="stable")
    caught = np.cumsum(y[order])
    need = math.ceil(target * y.sum())
    if need == 0:
        return 0.0
    k = int(np.searchsorted(caught, need) + 1)
    return k / len(y)


def evaluate(recs: list[StepRec], budgets=(0.1, 0.2, 0.3, 0.5), n_random: int = 200) -> dict:
    y = np.array([r.error for r in recs], bool)
    strategies = strategy_scores(recs)
    res = {"n_steps": len(recs), "n_errors": int(y.sum()), "strategies": {}}
    for name, s in strategies.items():
        if name == "random":
            # average over many random orders instead of one draw
            rows = {}
            for b in budgets:
                vals = [recall_at(np.random.default_rng(i).random(len(y)), y, b)[0] for i in range(n_random)]
                rows[str(b)] = float(np.mean(vals))
            need = {str(t): float(np.mean([budget_for_recall(np.random.default_rng(i).random(len(y)), y, t)
                                           for i in range(n_random)])) for t in (0.8, 0.9, 1.0)}
            res["strategies"][name] = {"recall": rows, "budget_for_recall": need, "auroc": 0.5}
            continue
        rows = {str(b): recall_at(s, y, b)[0] for b in budgets}
        need = {str(t): budget_for_recall(s, y, t) for t in (0.8, 0.9, 1.0)}
        res["strategies"][name] = {"recall": rows, "budget_for_recall": need, "auroc": auroc(s, y)}
    return res


def missed_errors(recs: list[StepRec], scores: np.ndarray, budget: float) -> list[dict]:
    y = np.array([r.error for r in recs], bool)
    _, picked = recall_at(scores, y, budget)
    return [{"run_id": r.run_id, "step": r.step, "modes": r.modes} for r, p in zip(recs, picked) if r.error and not p]
