"""Reference labels from hidden executable checks.

Checks run in a separate Python process (``python -I``, cwd = checkpoint dir, timeout) so agent code can't
touch the harness. This isolates crashes and hangs; it is not a security sandbox (see docs/design.md).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .tasks import Family

RUNNER = r'''
import importlib.util, json, sys, traceback, io, contextlib
spec = json.loads(open(sys.argv[1]).read())
out = []
try:
    s = importlib.util.spec_from_file_location("agentmod", spec["module_path"])
    m = importlib.util.module_from_spec(s)
    with contextlib.redirect_stdout(io.StringIO()):
        s.loader.exec_module(m)
except BaseException as e:
    print(json.dumps([{"passed": False, "error": "import: " + repr(e)[:300]} for _ in spec["checks"]]))
    sys.exit(0)
for code in spec["checks"]:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "<check>", "exec"), {"m": m})
        out.append({"passed": True, "error": ""})
    except BaseException as e:
        tb = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == "<check>"]
        lines = code.splitlines()
        line = lines[tb[-1].lineno - 1].strip() if tb and 0 < tb[-1].lineno <= len(lines) else ""
        out.append({"passed": False, "error": (type(e).__name__ + ": " + str(e))[:200] + (" | at: " + (line or ""))[:160]})
print(json.dumps(out))
'''


def run_checks(workdir: Path, family: Family, upto: int, timeout: float = 20.0) -> list[dict]:
    """Run checks for requirements 1..upto against the module in ``workdir``."""
    checks = [s.check for s in family.steps[:upto]]
    mod = Path(workdir) / family.module
    if not mod.exists():
        return [{"passed": False, "error": "missing module"} for _ in checks]
    with tempfile.TemporaryDirectory() as td:
        spec = Path(td) / "spec.json"
        spec.write_text(json.dumps({"module_path": str(mod.resolve()), "checks": checks}))
        runner = Path(td) / "runner.py"
        runner.write_text(RUNNER)
        try:
            p = subprocess.run([sys.executable, "-I", str(runner), str(spec)], cwd=workdir,
                               capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return [{"passed": False, "error": "timeout"} for _ in checks]
    try:
        res = json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return [{"passed": False, "error": "runner crashed: " + p.stderr[-200:]} for _ in checks]
    return res


def label_steps(per_step_results: list[list[dict]]) -> list[dict]:
    """Turn the check results after each step into per-step error labels.

    per_step_results[t] = results of checks 1..t+1 at the checkpoint after step t+1.
    A step is an error if it failed its own new requirement ("incomplete") or broke a requirement that
    passed at the previous checkpoint ("regression"). Import failures are "crash".
    """
    labels = []
    prev: list[dict] = []

    def sig(r: dict) -> str:
        return r["error"].split(" | at:")[0]

    for t, res in enumerate(per_step_results):
        new_ok = res[t]["passed"]
        broke = [i for i, r in enumerate(prev) if r["passed"] and not res[i]["passed"]]
        crash = any(r["error"].startswith(("import:", "missing module", "timeout", "runner crashed")) for r in res)
        prev_fail = {sig(r) for r in prev if not r["passed"]}
        modes = []
        if crash:
            modes.append("crash")
        if broke:
            modes.append("regression")
        if not new_ok:
            # the new requirement fails with the same exception an earlier requirement already fails with:
            # the bug is older than this step
            generic = sig(res[t]).strip() in ("AssertionError:", "")
            modes.append("inherited" if (sig(res[t]) in prev_fail and not crash and not generic) else "incomplete")
        root = bool(modes) and modes != ["inherited"]
        labels.append({"step": t + 1, "error": bool(modes), "root": root, "modes": modes,
                       "broke": [i + 1 for i in broke], "new_passed": new_ok})
        prev = res
    return labels
