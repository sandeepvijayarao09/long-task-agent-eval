"""Model calls with an on-disk cache so every run can be replayed exactly.

Backends:
  * ``claude-cli`` (default): shells out to ``claude -p`` with tools, settings and MCP disabled.
  * ``anthropic``: the Anthropic Messages API over HTTPS (needs ANTHROPIC_API_KEY).

Every response is stored in ``cache/llm/<sha256>.json`` keyed by (model, system, prompt, sample).
With ``LTE_REPLAY=1`` a cache miss raises instead of calling a model, which is how CI rebuilds
the report without credentials.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("LTE_CACHE_DIR", ROOT / "cache" / "llm"))

MODEL_ALIASES = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}  # what the CLI aliases resolved to


class CacheMiss(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    cost_usd: float
    model: str
    cached: bool
    latency_s: float


_lock = threading.Lock()
_stats = {"calls": 0, "cached": 0, "cost_usd": 0.0}


def stats() -> dict:
    with _lock:
        return dict(_stats)


def cache_key(model: str, system: str, prompt: str, sample: int = 0) -> str:
    h = hashlib.sha256()
    for part in (model, system, prompt, str(sample)):
        h.update(part.encode())
        h.update(b"\x00")
    return h.hexdigest()


def _call_cli(model: str, system: str, prompt: str, timeout: int) -> tuple[str, float, str]:
    cmd = [
        "claude", "-p", prompt, "--model", model, "--tools", "", "--system-prompt", system,
        "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
        "--output-format", "json",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=os.environ.get("TMPDIR", "/tmp"))
    if out.returncode != 0:
        raise RuntimeError(f"claude exited {out.returncode}: {out.stderr[-400:]}")
    d = json.loads(out.stdout)
    if d.get("is_error"):
        raise RuntimeError(f"claude error: {str(d.get('result'))[:400]}")
    used = ",".join(d.get("modelUsage", {}).keys()) or model
    return d["result"], float(d.get("total_cost_usd", 0.0)), used


def _call_api(model: str, system: str, prompt: str, timeout: int) -> tuple[str, float, str]:
    model_id = MODEL_ALIASES.get(model, model)
    body = json.dumps({
        "model": model_id, "max_tokens": 8000, "system": system,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=body, method="POST",
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    text = "".join(b.get("text", "") for b in d["content"])
    return text, 0.0, d.get("model", model_id)


def complete(model: str, system: str, prompt: str, sample: int = 0, timeout: int = 240,
             retries: int = 2) -> Reply:
    key = cache_key(model, system, prompt, sample)
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        d = json.loads(path.read_text())
        with _lock:
            _stats["calls"] += 1
            _stats["cached"] += 1
        return Reply(d["text"], d["cost_usd"], d["model"], True, d.get("latency_s", 0.0))
    if os.environ.get("LTE_REPLAY") == "1":
        raise CacheMiss(f"no cached reply for {key[:12]} (model={model}); run without LTE_REPLAY to fill it")
    backend = os.environ.get("LTE_BACKEND", "claude-cli")
    fn = _call_api if backend == "anthropic" else _call_cli
    err: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.monotonic()
        try:
            text, cost, used = fn(model, system, prompt, timeout)
            break
        except Exception as e:  # noqa: BLE001 - network / CLI failures are retried
            err = e
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"model call failed after {retries + 1} attempts: {err}")
    latency = time.monotonic() - t0
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"model": used, "requested": model, "sample": sample, "text": text,
                               "cost_usd": cost, "latency_s": round(latency, 2)}))
    tmp.replace(path)
    with _lock:
        _stats["calls"] += 1
        _stats["cost_usd"] += cost
    return Reply(text, cost, used, False, latency)
