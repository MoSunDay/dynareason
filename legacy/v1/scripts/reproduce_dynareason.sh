#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -n "${DYNAREASON_PYTHON:-}" ]]; then
    PY="$DYNAREASON_PYTHON"
elif [[ -x "/root/miniconda3/envs/qwen3-ft/bin/python" ]]; then
    PY="/root/miniconda3/envs/qwen3-ft/bin/python"
elif [[ -x "$ROOT_DIR/.ontology-demo-venv/bin/python" ]]; then
    PY="$ROOT_DIR/.ontology-demo-venv/bin/python"
else
    PY="$(command -v python3)"
fi

echo "[DynaReason] Offline Reproducibility Runner"
echo "[DynaReason] ROOT=$ROOT_DIR"
echo "[DynaReason] PYTHON=$PY"

export PYTHONPATH="$ROOT_DIR"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

exec "$PY" -m dynareason.reproduce_all "$@"
