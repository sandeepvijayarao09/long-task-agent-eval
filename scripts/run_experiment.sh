#!/usr/bin/env bash
# The exact experiment behind RESULTS.md. With LTE_REPLAY=1 every model call is served from cache/llm/.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run lte run --samples 4 --model haiku --workers "${WORKERS:-6}"
uv run lte run --samples 4 --model claude-haiku-4-5 --workers "${WORKERS:-6}"
uv run lte judge --judges sonnet,haiku --risk-model haiku --workers "${WORKERS:-6}"
uv run lte report
