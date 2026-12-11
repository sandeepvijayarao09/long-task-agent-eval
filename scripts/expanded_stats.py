"""Uncertainty for the headline claims on an expanded run set, split into original vs new samples.

    uv run python scripts/expanded_stats.py [results/runs] > results/expanded-2026-12-11/headline_cis.json

For the original samples (s0-s3, the committed study), the new samples (s4+, a fresh replication that nothing was
tuned on) and all runs together, it reports:
  * review sampler, per strategy: recall at 30% budget as k/n with a Wilson CI and a run-clustered bootstrap CI,
    AUROC with a run-clustered bootstrap CI, budget needed for 90% recall (with bootstrap CI);
  * rubric judges: run-level agreement with the executable checks (Wilson CI) and item kappa (bootstrap CI);
  * agent success by model and length (Wilson CI).
Uses only the repo's own functions (report._load, report.step_records, report.judge_agreement, sampler.*, stats.*).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lte.report import _load, autonomy, judge_agreement, step_records  # noqa: E402
from lte.sampler import budget_for_recall, recall_at, strategy_scores  # noqa: E402
from lte.stats import auroc, cluster_bootstrap, wilson  # noqa: E402

N_ORIG = 4  # samples 0..3 are the committed study


def _r(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def sampler_cis(runs, budget: float = 0.3) -> dict:
    recs = step_records(runs)
    y = np.array([r.error for r in recs], bool)
    by_run: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        by_run.setdefault(r.run_id, []).append(i)
    clusters = list(by_run.values())
    out = {"n_steps": len(recs), "n_errors": int(y.sum()), "n_runs": len(clusters), "strategies": {}}
    if not y.sum():
        return out
    # leave-one-family-out needs >1 family; skip the combined model when it cannot be fitted
    try:
        strat = strategy_scores(recs)
    except Exception:  # noqa: BLE001
        return out
    for name, s in strat.items():
        if name == "random":
            continue
        k = int(round(recall_at(s, y, budget)[0] * y.sum()))

        def boot(fn, s=s):
            def stat(cs):
                idx = np.array([i for c in cs for i in c])
                yy, ss = y[idx], s[idx]
                return fn(ss, yy) if yy.sum() and (~yy).sum() else float("nan")
            return [_r(v) for v in cluster_bootstrap(clusters, stat)]

        out["strategies"][name] = {
            f"recall_at_{budget}": _r(k / y.sum()), "caught": k, "errors": int(y.sum()),
            "recall_ci95_wilson": [_r(v) for v in wilson(k, int(y.sum()))],
            "recall_ci95_boot": boot(lambda ss, yy: recall_at(ss, yy, budget)[0]),
            "auroc": _r(auroc(s, y)), "auroc_ci95_boot": boot(lambda ss, yy: auroc(ss, yy)),
            "budget_for_90pct_recall": _r(budget_for_recall(s, y, 0.9)),
            "budget_for_90pct_recall_ci95_boot": boot(lambda ss, yy: budget_for_recall(ss, yy, 0.9)),
        }
    return out


def judge_cis(runs) -> dict:
    out = {}
    for m in ("sonnet", "haiku"):
        j = judge_agreement(runs, m)
        if j:
            out[m] = {"runs": j["runs"], "run_agreement_k": j["run_agreement_k"],
                      "run_agreement": _r(j["run_agreement"]),
                      "run_agreement_ci95_wilson": [_r(v) for v in j["run_agreement_ci95_wilson"]],
                      "item_accuracy": _r(j["item_accuracy"]), "item_kappa": _r(j["kappa"]),
                      "item_kappa_ci95_boot": [_r(v) for v in j["kappa_ci95"]],
                      "confusion": j["confusion"]}
    return out


def success(runs) -> dict:
    out = {}
    for m in sorted({s["model"] for s, _, _ in runs}):
        a = autonomy([r for r in runs if r[0]["model"] == m])
        out[m] = {L: {"success": v["success"], "runs": v["runs"],
                      "ci95": [_r(x) for x in v["success_ci95"]]} for L, v in a["by_length"].items()}
    return out


def main() -> None:
    runs_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "runs"
    runs = [r for r in _load(runs_dir) if r[2]]  # judged runs only
    subsets = {"original_s0-3": [r for r in runs if r[0]["sample"] < N_ORIG],
               "new_s4plus": [r for r in runs if r[0]["sample"] >= N_ORIG], "all": runs}
    rep = {}
    for name, rs in subsets.items():
        if not rs:
            continue
        models = sorted({r[0]["model"] for r in rs})
        rep[name] = {"runs": len(rs), "sampler": sampler_cis(rs), "judges": judge_cis(rs),
                     "judges_by_agent": {m: judge_cis([r for r in rs if r[0]["model"] == m]) for m in models},
                     "sampler_by_agent": {m: sampler_cis([r for r in rs if r[0]["model"] == m]) for m in models},
                     "success": success(rs)}
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
