"""Command line: lte run | judge | report | all | label."""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import llm
from .agent import load_run, run_id, unified_diff
from .agent import run_task
from .tasks import families

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = ROOT / "results" / "runs"


def _matrix(args) -> list[tuple]:
    fams = families()
    names = args.families.split(",") if args.families else list(fams)
    lengths = [int(x) for x in args.lengths.split(",")]
    return [(fams[n].task(L), s) for n in names for L in lengths for s in range(args.samples)]


def cmd_run(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = _matrix(args)
    t0 = time.monotonic()
    done = failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_task, task, out, args.model, s): (task, s) for task, s in jobs}
        for f in as_completed(futs):
            task, s = futs[f]
            done += 1
            try:
                r = f.result()
                print(f"[{done}/{len(jobs)}] {r['run_id']}: score {r['score']:.2f} errors at {r['error_steps']}",
                      flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"[{done}/{len(jobs)}] {task.id} s{s} FAILED: {e}", flush=True)
    print(f"agent runs done in {time.monotonic() - t0:.0f}s; llm {llm.stats()}")
    if failed:
        raise SystemExit(f"{failed} runs failed")


def _judge_one(rdir: Path, judge_models: list[str], risk_model: str) -> str:
    from .judge import judge_run, step_risk

    summary, traj = load_run(rdir)
    fam = families()[summary["family"]]
    task = fam.task(summary["length"])
    final_code_path = rdir / "checkpoints" / f"step_{task.length:02d}" / fam.module
    code = final_code_path.read_text() if final_code_path.exists() else "(no file)"
    out = {"run_id": summary["run_id"], "rubric": {}, "risk": []}
    for jm in judge_models:
        out["rubric"][jm] = judge_run(task, code, jm)
    prev = ""
    for t in range(1, task.length + 1):
        p = rdir / "checkpoints" / f"step_{t:02d}" / fam.module
        cur = p.read_text() if p.exists() else ""
        out["risk"].append(step_risk(task, t, unified_diff(prev, cur, fam.module), risk_model))
        prev = cur
    (rdir / "judge.json").write_text(json.dumps(out, indent=1))
    return summary["run_id"]


def cmd_judge(args) -> None:
    runs = sorted(p for p in Path(args.out).iterdir() if (p / "summary.json").exists())
    models = args.judges.split(",")
    t0 = time.monotonic()
    failed = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_judge_one, r, models, args.risk_model) for r in runs]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                print(f"[{i}/{len(runs)}] judged {f.result()}", flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"[{i}/{len(runs)}] judge FAILED: {e}", flush=True)
    print(f"judging done in {time.monotonic() - t0:.0f}s; llm {llm.stats()}")
    if failed:
        raise SystemExit(f"{failed} judge runs failed")


def cmd_report(args) -> None:
    from .report import build_report

    res = build_report(Path(args.out), Path(args.results))
    print(json.dumps(res["headline"], indent=1))


def cmd_label(args) -> None:
    """Interactive hand labelling of final rubric items for one run (writes labels/human.jsonl)."""
    rdir = Path(args.out) / args.run
    summary, _ = load_run(rdir)
    fam = families()[summary["family"]]
    task = fam.task(summary["length"])
    code = (rdir / "checkpoints" / f"step_{task.length:02d}" / fam.module).read_text()
    print(code)
    labels = []
    for i, s in enumerate(task.steps, 1):
        ans = input(f"\n[{i}] {s.rubric}\npass? [y/n] ").strip().lower()
        labels.append(ans.startswith("y"))
    path = ROOT / "labels" / "human.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"run_id": summary["run_id"], "labeler": args.labeler, "items": labels}) + "\n")
    print(f"saved to {path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="lte", description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_RUNS), help="runs directory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the agent on the task matrix")
    r.add_argument("--families", default="")
    r.add_argument("--lengths", default="3,6,12")
    r.add_argument("--samples", type=int, default=3)
    r.add_argument("--model", default="haiku")
    r.add_argument("--workers", type=int, default=6)
    j = sub.add_parser("judge", help="rubric-judge final code and risk-score every step")
    j.add_argument("--judges", default="sonnet,haiku")
    j.add_argument("--risk-model", default="haiku")
    j.add_argument("--workers", type=int, default=6)
    rp = sub.add_parser("report", help="metrics, plots and results/report.json")
    rp.add_argument("--results", default=str(ROOT / "results"))
    a = sub.add_parser("all", help="run + judge + report (use LTE_REPLAY=1 to rebuild from the cache)")
    for p in (a,):
        p.add_argument("--families", default="")
        p.add_argument("--lengths", default="3,6,12")
        p.add_argument("--samples", type=int, default=3)
        p.add_argument("--model", default="haiku")
        p.add_argument("--judges", default="sonnet,haiku")
        p.add_argument("--risk-model", default="haiku")
        p.add_argument("--workers", type=int, default=6)
        p.add_argument("--results", default=str(ROOT / "results"))
    lb = sub.add_parser("label", help="hand-label one run's final rubric items")
    lb.add_argument("run")
    lb.add_argument("--labeler", default="anon")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "judge":
        cmd_judge(args)
    elif args.cmd == "report":
        cmd_report(args)
    elif args.cmd == "label":
        cmd_label(args)
    else:
        cmd_run(args)
        cmd_judge(args)
        cmd_report(args)
    return None


if __name__ == "__main__":
    sys.exit(main())
