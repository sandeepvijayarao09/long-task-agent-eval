"""Aggregate runs + judgements into results/report.json, results/report.md and plots."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .agent import load_run
from .sampler import StepRec, evaluate, features, missed_errors, strategy_scores
from .stats import cluster_bootstrap, cohen_kappa, wilson
from .tasks import families


def _load(runs_dir: Path):
    runs = []
    for rdir in sorted(p for p in runs_dir.iterdir() if (p / "summary.json").exists()):
        summary, traj = load_run(rdir)
        jpath = rdir / "judge.json"
        judge = json.loads(jpath.read_text()) if jpath.exists() else None
        runs.append((summary, traj, judge))
    return runs


def autonomy(runs) -> dict:
    by_len = defaultdict(list)
    for s, _, _ in runs:
        by_len[s["length"]].append(s)
    out = {"by_length": {}, "retention_first3": {}, "error_rate_by_step": {}, "first_error_step": {}}
    for L in sorted(by_len):
        ss = by_len[L]
        k = sum(s["success"] for s in ss)
        out["by_length"][L] = {"runs": len(ss), "success": k, "success_rate": k / len(ss),
                               "success_ci95": wilson(k, len(ss)),
                               "mean_score": float(np.mean([s["score"] for s in ss]))}
        kept = [p for s in ss for p in s["final_pass"][:3]]
        out["retention_first3"][L] = {"items": len(kept), "passing": sum(kept), "rate": sum(kept) / len(kept),
                                      "ci95": wilson(sum(kept), len(kept))}
    per_step = defaultdict(list)
    first_err = []
    longest = max(by_len) if by_len else 0
    for s, traj, _ in runs:
        if s["length"] != longest:
            continue
        for rec in traj:
            per_step[rec["step"]].append(rec["label"]["root"])
        first_err.append(s["error_steps"][0] if s["error_steps"] else None)
    out["error_rate_by_step"] = {t: {"n": len(v), "errors": sum(v), "rate": sum(v) / len(v)}
                                 for t, v in sorted(per_step.items())}
    out["first_error_step"] = {"length": longest, "values": first_err}
    modes = Counter()
    inherited = 0
    for _, traj, _ in runs:
        for rec in traj:
            if rec["label"]["root"]:
                modes[rec["label"]["modes"][0]] += 1
            elif rec["label"]["error"]:
                inherited += 1
    out["failure_modes"] = dict(modes.most_common())
    out["root_error_steps"] = sum(modes.values())
    out["inherited_error_steps"] = inherited
    failing_reqs = Counter()
    for s, _, _ in runs:
        for i, p in enumerate(s["final_pass"], 1):
            if not p:
                failing_reqs[f"{s['family']}#{i}"] += 1
    out["final_failing_requirements"] = dict(failing_reqs.most_common(12))
    return out


def judge_agreement(runs, judge_model: str) -> dict | None:
    clusters = []  # per run: (oracle item labels, judge verdicts, judge p_pass)
    for s, _, j in runs:
        if not j or judge_model not in j.get("rubric", {}):
            continue
        items = j["rubric"][judge_model]["items"]
        clusters.append({"run": s["run_id"], "oracle": list(map(bool, s["final_pass"])),
                         "judge": [it["verdict"] == "pass" for it in items],
                         "p": [it["p_pass"] for it in items], "unparsed": sum(not it["parsed"] for it in items)})
    if not clusters:
        return None

    def flat(cs, key):
        return [x for c in cs for x in c[key]]

    def acc(cs):
        o, g = flat(cs, "oracle"), flat(cs, "judge")
        return float(np.mean(np.array(o) == np.array(g))) if o else float("nan")

    def kap(cs):
        return cohen_kappa(flat(cs, "oracle"), flat(cs, "judge"))

    def run_acc(cs):
        return float(np.mean([all(c["oracle"]) == all(c["judge"]) for c in cs]))

    o, g = np.array(flat(clusters, "oracle")), np.array(flat(clusters, "judge"))
    n_runs = len(clusters)
    run_agree = sum(all(c["oracle"]) == all(c["judge"]) for c in clusters)
    # 2-fold calibration of the pass threshold on p_pass (fold = run index parity)
    cal = []
    for fold in (0, 1):
        tr = [c for i, c in enumerate(clusters) if i % 2 == fold]
        te = [c for i, c in enumerate(clusters) if i % 2 != fold]
        po, pp = np.array(flat(tr, "oracle")), np.array(flat(tr, "p"))
        best = max(np.linspace(0.05, 0.95, 19), key=lambda th: (np.mean((pp >= th) == po), -abs(th - 0.5)))
        to, tp = np.array(flat(te, "oracle")), np.array(flat(te, "p"))
        cal.append({"threshold": float(best), "heldout_acc": float(np.mean((tp >= best) == to)),
                    "heldout_kappa": cohen_kappa(to, tp >= best), "n": len(to)})
    return {
        "judge": judge_model, "runs": n_runs, "items": int(len(o)),
        "item_accuracy": acc(clusters), "item_accuracy_ci95": cluster_bootstrap(clusters, acc),
        "kappa": kap(clusters), "kappa_ci95": cluster_bootstrap(clusters, kap),
        "run_agreement": run_agree / n_runs, "run_agreement_k": run_agree,
        "run_agreement_ci95_wilson": wilson(run_agree, n_runs),
        "run_agreement_ci95_boot": cluster_bootstrap(clusters, run_acc),
        "confusion": {"judge_pass_oracle_pass": int((g & o).sum()), "judge_pass_oracle_fail": int((g & ~o).sum()),
                      "judge_fail_oracle_pass": int((~g & o).sum()), "judge_fail_oracle_fail": int((~g & ~o).sum())},
        "unparsed_items": sum(c["unparsed"] for c in clusters),
        "calibrated_threshold_2fold": cal,
    }


def human_agreement(runs, labels_path: Path) -> dict | None:
    if not labels_path.exists():
        return None
    by_run = {s["run_id"]: s for s, _, _ in runs}
    rows = [json.loads(x) for x in labels_path.read_text().splitlines() if x.strip()]
    pairs = [(h, by_run[r["run_id"]]["final_pass"]) for r in rows if r["run_id"] in by_run for h in [r["items"]]]
    if not pairs:
        return None
    hh = [x for h, _ in pairs for x in h]
    oo = [x for _, o in pairs for x in o]
    return {"runs": len(pairs), "items": len(hh), "human_vs_oracle_acc": float(np.mean(np.array(hh) == np.array(oo))),
            "kappa": cohen_kappa(hh, oo)}


def step_records(runs) -> list[StepRec]:
    recs = []
    for s, traj, j in runs:
        risks = [r["risk"] for r in j["risk"]] if j and j.get("risk") else [None] * len(traj)
        for rec, risk in zip(traj, risks):
            lab = rec["label"]
            recs.append(StepRec(s["run_id"], s["family"], s["length"], rec["step"], bool(lab["root"]),
                                lab["modes"], features(rec, s["length"], risk), s["model"]))
    return recs


def _display(model: str) -> str:
    from .llm import MODEL_ALIASES

    return f"{MODEL_ALIASES[model]} (alias '{model}')" if model in MODEL_ALIASES else model


def _plots(rep: dict, results: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    models = sorted(rep["autonomy"])
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4), squeeze=False)
    for ax, model in zip(axes[0], models):
        a = rep["autonomy"][model]
        Ls = sorted(a["by_length"], key=int)
        xs = [int(L) for L in Ls]
        sr = [a["by_length"][L]["success_rate"] for L in Ls]
        lo = [sr[i] - a["by_length"][L]["success_ci95"][0] for i, L in enumerate(Ls)]
        hi = [a["by_length"][L]["success_ci95"][1] - sr[i] for i, L in enumerate(Ls)]
        ax.errorbar(xs, sr, yerr=[lo, hi], marker="o", capsize=4, label="all requirements pass (95% CI)")
        ax.plot(xs, [a["by_length"][L]["mean_score"] for L in Ls], marker="s", label="mean fraction passing")
        ax.plot(xs, [a["retention_first3"][L]["rate"] for L in Ls], marker="^", label="first 3 reqs still pass")
        ax.set_xlabel("task length (steps)")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(xs)
        ax.set_title(f"agent: {_display(model)}")
        ax.legend(fontsize=7, loc="lower left")
    axes[0][0].set_ylabel("rate")
    fig.suptitle("Agent success vs task length")
    fig.tight_layout()
    fig.savefig(results / "success_vs_length.png", dpi=130)
    plt.close(fig)
    made.append("success_vs_length.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    width = 0.8 / max(1, len(models))
    for k, model in enumerate(models):
        er = rep["autonomy"][model]["error_rate_by_step"]
        steps = sorted(er, key=int)
        ax.bar([int(t) + (k - (len(models) - 1) / 2) * width for t in steps], [er[t]["rate"] for t in steps],
               width=width, label=_display(model))
    ax.set_xlabel("step index (12-step runs)")
    ax.set_ylabel("fraction of runs with an error")
    ax.set_title("Where errors happen")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(results / "error_rate_by_step.png", dpi=130)
    plt.close(fig)
    made.append("error_rate_by_step.png")

    sm = rep["sampler"]["strategies"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, d in sm.items():
        bs = sorted(d["recall"], key=float)
        ax.plot([float(b) for b in bs], [d["recall"][b] for b in bs], marker="o", label=name)
    ax.set_xlabel("fraction of steps reviewed")
    ax.set_ylabel("fraction of erroneous steps caught")
    ax.set_title("Review sampler: recall vs effort")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(results / "sampler_recall.png", dpi=130)
    plt.close(fig)
    made.append("sampler_recall.png")
    return made


def build_report(runs_dir: Path, results: Path) -> dict:
    runs = _load(runs_dir)
    if not runs:
        raise SystemExit(f"no runs in {runs_dir}")
    rep: dict = {"n_runs": len(runs), "n_steps": sum(len(t) for _, t, _ in runs)}
    rep["agent_cost_usd"] = round(sum(s["cost_usd"] for s, _, _ in runs), 4)
    models = sorted({s["model"] for s, _, _ in runs})
    rep["agent_models"] = models
    rep["autonomy"] = {m: autonomy([r for r in runs if r[0]["model"] == m]) for m in models}
    judges = sorted({m for _, _, j in runs if j for m in j.get("rubric", {})})
    rep["judges"] = {m: judge_agreement(runs, m) for m in judges}
    rep["judges_by_agent"] = {a: {m: judge_agreement([r for r in runs if r[0]["model"] == a], m) for m in judges}
                              for a in models}
    rep["judge_cost_usd"] = round(sum(j["rubric"][m]["cost_usd"] for _, _, j in runs if j for m in j["rubric"])
                                  + sum(r["cost_usd"] for _, _, j in runs if j for r in j["risk"]), 4)
    rep["human"] = human_agreement(runs, runs_dir.parents[1] / "labels" / "human.jsonl")
    recs = step_records(runs)
    rep["sampler"] = evaluate(recs)
    rep["sampler_by_agent"] = {}
    for m in models:
        sub = [r for r in recs if r.model == m]
        if sum(r.error for r in sub):
            rep["sampler_by_agent"][m] = evaluate(sub)
    best = max((k for k in rep["sampler"]["strategies"] if k != "random"),
               key=lambda k: rep["sampler"]["strategies"][k]["recall"]["0.3"])
    scores = strategy_scores(recs)[best]
    rep["sampler"]["best"] = best
    rep["sampler"]["missed_at_0.3"] = missed_errors(recs, scores, 0.3)
    rep["sampler"]["missed_modes_at_0.3"] = dict(Counter(m["modes"][0] for m in rep["sampler"]["missed_at_0.3"]))
    results.mkdir(parents=True, exist_ok=True)
    rep["plots"] = _plots(rep, results)
    sj = rep["judges"].get("sonnet") or next(iter(rep["judges"].values()), None)
    bs = rep["sampler"]["strategies"][best]
    rep["headline"] = {
        "runs": rep["n_runs"], "steps": rep["n_steps"],
        "success_by_model_and_length": {m: {L: round(v["success_rate"], 3) for L, v in a["by_length"].items()}
                                        for m, a in rep["autonomy"].items()},
        "judge": sj and {"model": sj["judge"], "run_agreement": round(sj["run_agreement"], 3),
                         "item_kappa": round(sj["kappa"], 3)},
        "sampler": {"best": best, "recall_at_30pct": round(bs["recall"]["0.3"], 3),
                    "budget_for_90pct_recall": round(bs["budget_for_recall"]["0.9"], 3),
                    "errors": rep["sampler"]["n_errors"]},
    }
    (results / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


def families_summary() -> dict:
    return {n: len(f.steps) for n, f in families().items()}
