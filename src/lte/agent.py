"""Agent runner: executes a long task step by step, logging the full trajectory and a checkpoint per step.

The agent only sees the current files, its own NOTES.md and the current change request. It replies with
whole-file blocks. After every step the hidden checks for requirements 1..t run on the checkpoint, so each
step gets a reference label (see oracle.label_steps).
"""
from __future__ import annotations

import difflib
import json
import py_compile
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from . import llm
from .oracle import label_steps, run_checks
from .tasks import Task

AGENT_SYSTEM = """You are a software agent working on a long, multi-step coding project.
Each turn you get the current project files and ONE change request. You never see earlier change requests:
NOTES.md is your own memory file and the only place to keep track of requirements across steps.
Every earlier requirement must keep working unless the change request explicitly replaces it.

Reply ONLY in this format, with no other text:
<file path="FILENAME">
full new content of the file
</file>
(one block per file you change; always the complete file, never a diff)
<notes>
full new content of NOTES.md
</notes>
<confidence>0-100, how confident you are that the project now meets every requirement so far</confidence>"""

FILE_RE = re.compile(r'<file path="([^"]+)">\s*\n?(.*?)</file>', re.S)
NOTES_RE = re.compile(r"<notes>\s*\n?(.*?)</notes>", re.S)
CONF_RE = re.compile(r"<confidence>\s*(\d{1,3})")
FENCE_RE = re.compile(r"^```[a-zA-Z]*\n(.*?)\n?```\s*$", re.S)


@dataclass
class Parsed:
    files: dict[str, str]
    notes: str | None
    confidence: int | None
    ok: bool


def parse_reply(text: str, allowed: set[str]) -> Parsed:
    files = {}
    for path, body in FILE_RE.findall(text):
        path = path.strip()
        if path not in allowed:
            continue
        m = FENCE_RE.match(body.strip())
        body = m.group(1) if m else body
        files[path] = body.rstrip() + "\n"
    n = NOTES_RE.search(text)
    c = CONF_RE.search(text)
    conf = min(100, int(c.group(1))) if c else None
    return Parsed(files, n.group(1).strip() + "\n" if n else None, conf, bool(files) or bool(n))


def render_files(work: Path, names: list[str]) -> str:
    parts = []
    for name in names:
        p = work / name
        if p.exists():
            parts.append(f'<file path="{name}">\n{p.read_text()}</file>')
    return "\n".join(parts) if parts else "(no files yet)"


def step_prompt(task: Task, t: int, work: Path) -> str:
    fam = task.family
    return (
        f"Project: {fam.goal}.\nThis is step {t} of {task.length}.\n\n"
        f"Current files:\n{render_files(work, [fam.module, 'NOTES.md'])}\n\n"
        f"Change request:\n{task.steps[t - 1].instruction}"
    )


def diff_stats(before: str, after: str) -> dict:
    a, b = before.splitlines(), after.splitlines()
    added = removed = 0
    for line in difflib.unified_diff(a, b, lineterm="", n=0):
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return {"added": added, "removed": removed, "before_lines": len(a), "after_lines": len(b)}


def unified_diff(before: str, after: str, name: str, max_lines: int = 220) -> str:
    lines = list(difflib.unified_diff(before.splitlines(), after.splitlines(), f"a/{name}", f"b/{name}",
                                      lineterm="", n=2))
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more diff lines truncated)"]
    return "\n".join(lines) or "(no change)"


def run_id(task: Task, model: str, sample: int) -> str:
    return f"{task.id}-{model}-s{sample}"


def run_task(task: Task, out_root: Path, model: str = "haiku", sample: int = 0) -> dict:
    rid = run_id(task, model, sample)
    rdir = out_root / rid
    if rdir.exists():
        shutil.rmtree(rdir)
    work = rdir / "work"
    work.mkdir(parents=True)
    fam = task.family
    allowed = {fam.module}
    traj, per_step_checks = [], []
    for t in range(1, task.length + 1):
        before = (work / fam.module).read_text() if (work / fam.module).exists() else ""
        prompt = step_prompt(task, t, work)
        reply = llm.complete(model, AGENT_SYSTEM, prompt, sample=sample)
        parsed = parse_reply(reply.text, allowed)
        for name, body in parsed.files.items():
            (work / name).write_text(body)
        if parsed.notes is not None:
            (work / "NOTES.md").write_text(parsed.notes)
        after = (work / fam.module).read_text() if (work / fam.module).exists() else ""
        compiles = True
        if after:
            try:
                py_compile.compile(str(work / fam.module), doraise=True, cfile=str(rdir / "pyc.tmp"))
            except py_compile.PyCompileError:
                compiles = False
        ck = rdir / "checkpoints" / f"step_{t:02d}"
        shutil.copytree(work, ck)
        checks = run_checks(ck, fam, t)
        per_step_checks.append(checks)
        traj.append({
            "step": t, "instruction": task.steps[t - 1].instruction, "tags": list(task.steps[t - 1].tags),
            "reply": reply.text, "format_ok": parsed.ok, "confidence": parsed.confidence,
            "diff": diff_stats(before, after), "compiles": compiles, "cost_usd": reply.cost_usd,
            "cached": reply.cached, "model": reply.model, "checks": checks,
        })
    labels = label_steps(per_step_checks)
    for rec, lab in zip(traj, labels):
        rec["label"] = lab
        if not rec["format_ok"]:
            lab["modes"].insert(0, "format")
            lab["error"] = True
            lab["root"] = True
    final = per_step_checks[-1]
    summary = {
        "run_id": rid, "family": fam.name, "length": task.length, "model": model, "sample": sample,
        "final_pass": [r["passed"] for r in final], "success": all(r["passed"] for r in final),
        "score": sum(r["passed"] for r in final) / len(final),
        "error_steps": [lab["step"] for lab in labels if lab["error"]],
        "root_error_steps": [lab["step"] for lab in labels if lab["root"]],
        "cost_usd": round(sum(r["cost_usd"] for r in traj), 5),
    }
    with (rdir / "trajectory.jsonl").open("w") as f:
        for rec in traj:
            f.write(json.dumps(rec) + "\n")
    (rdir / "summary.json").write_text(json.dumps(summary, indent=1))
    (rdir / "pyc.tmp").unlink(missing_ok=True)
    return summary


def load_run(rdir: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((rdir / "summary.json").read_text())
    traj = [json.loads(line) for line in (rdir / "trajectory.jsonl").read_text().splitlines()]
    return summary, traj
