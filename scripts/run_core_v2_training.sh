#!/usr/bin/env bash
# Stage-1 -> Stage-2 -> Stage-3 DynaReason-Core-v2 training & gate runner with GPU window safety guard.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-${REPO_ROOT}/.venv/bin/torchrun}"

PROFILE="compact"
GPUS=1
PRECISION="bf16"
RESUME=0
S1_STEPS=60
S2_WARMUP=16
S2_JOINT=24
S3_SFT=32
S3_GRPO=8
EVAL_ITEMS=16
MIN_FREE_VRAM_MIB=2200
OUT_DIR="${REPO_ROOT}/artifacts/core_v2/checkpoints"
FROZEN_DIR="${REPO_ROOT}/artifacts/core_v2/frozen"
CORPUS_DIR="${REPO_ROOT}/artifacts/core_v2/corpus"
TOKENIZER="${REPO_ROOT}/artifacts/core_v2/tokenizer/tokenizer.json"
REPORT_JSON="${REPO_ROOT}/reports/core_v2_training_report.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --s1-steps) S1_STEPS="$2"; shift 2 ;;
    --s2-warmup) S2_WARMUP="$2"; shift 2 ;;
    --s2-joint) S2_JOINT="$2"; shift 2 ;;
    --s3-sft) S3_SFT="$2"; shift 2 ;;
    --s3-grpo) S3_GRPO="$2"; shift 2 ;;
    --eval-items) EVAL_ITEMS="$2"; shift 2 ;;
    --min-free-vram) MIN_FREE_VRAM_MIB="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --frozen-dir) FROZEN_DIR="$2"; shift 2 ;;
    --report-json) REPORT_JSON="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

HOSTNAME_NOW="$(hostname -s 2>/dev/null || echo unknown)"
if [[ "${HOSTNAME_NOW}" == *"node03"* && "${ALLOW_NODE03_WINDOW:-0}" != "1" ]]; then
  echo "[GUARD] Refusing to start training on node03 without explicit ALLOW_NODE03_WINDOW=1." >&2
  exit 1
fi

if [[ "${PROFILE}" == "full" && "${MIN_FREE_VRAM_MIB}" -lt 12000 ]]; then
  MIN_FREE_VRAM_MIB=12000
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  FREE_VRAM="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  echo "[GUARD] Host=${HOSTNAME_NOW} GPU0 free VRAM=${FREE_VRAM} MiB (required >= ${MIN_FREE_VRAM_MIB} MiB)"
  if [[ -n "${FREE_VRAM}" && "${FREE_VRAM}" -lt "${MIN_FREE_VRAM_MIB}" ]]; then
    echo "[GUARD] Insufficient free VRAM (${FREE_VRAM} < ${MIN_FREE_VRAM_MIB} MiB); aborting without touching live services." >&2
    exit 1
  fi
fi

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
mkdir -p "${OUT_DIR}" "${FROZEN_DIR}" "$(dirname "${REPORT_JSON}")"

if [[ ! -f "${CORPUS_DIR}/stage1_pretrain.jsonl" ]]; then
  echo "[PREP] Building 3-stage de-encyclopedized corpus..."
  "${PYTHON_BIN}" "${REPO_ROOT}/src/dynareason_v2/data_pipeline/mix_schedule.py" \
    --out-dir "${CORPUS_DIR}" --tokenizer "${TOKENIZER}"
fi

run_py() {
  local script="$1"; shift
  if [[ "${GPUS}" -gt 1 ]]; then
    "${TORCHRUN_BIN}" --standalone --nproc_per_node="${GPUS}" "${script}" "$@"
  else
    "${PYTHON_BIN}" "${script}" "$@"
  fi
}

RESUME_ARGS=()
if [[ "${RESUME}" -eq 1 && -f "${OUT_DIR}/stage1_ckpt.pt" ]]; then
  RESUME_ARGS=(--resume-from "${OUT_DIR}/stage1_ckpt.pt")
fi

echo "=== [Stage 1/3] Pretrain (${PROFILE}, steps=${S1_STEPS}, gpus=${GPUS}, precision=${PRECISION}) ==="
run_py "${REPO_ROOT}/src/dynareason_v2/backbone/train_pretrain.py" \
  --corpus "${CORPUS_DIR}/stage1_pretrain.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --out-dir "${OUT_DIR}" \
  --profile "${PROFILE}" \
  --steps "${S1_STEPS}" \
  --precision "${PRECISION}" \
  "${RESUME_ARGS[@]}"

echo "=== [Stage 2/3] Multimodal Alignment (warmup=${S2_WARMUP}, joint=${S2_JOINT}) ==="
run_py "${REPO_ROOT}/src/dynareason_v2/backbone/train_multimodal_align.py" \
  --stage1-ckpt "${OUT_DIR}/stage1_ckpt.pt" \
  --stage2-jsonl "${CORPUS_DIR}/stage2_multimodal.jsonl" \
  --patch-npz "${CORPUS_DIR}/multimodal/mm_patches_f16.npz" \
  --text-replay "${CORPUS_DIR}/stage1_pretrain.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --out-dir "${OUT_DIR}" \
  --warmup-steps "${S2_WARMUP}" \
  --joint-steps "${S2_JOINT}" \
  --precision "${PRECISION}"

echo "=== [Stage 3/3] Terminal Agentic SFT + Sandbox GRPO RL + Frozen Export ==="
run_py "${REPO_ROOT}/src/dynareason_v2/backbone/train_agentic_post.py" \
  --stage2-ckpt "${OUT_DIR}/stage2_ckpt.pt" \
  --stage3-jsonl "${CORPUS_DIR}/stage3_agentic.jsonl" \
  --tokenizer "${TOKENIZER}" \
  --eval-dir "${REPO_ROOT}/eval_data" \
  --out-dir "${OUT_DIR}" \
  --frozen-dir "${FROZEN_DIR}" \
  --sft-steps "${S3_SFT}" \
  --grpo-steps "${S3_GRPO}" \
  --eval-items "${EVAL_ITEMS}" \
  --precision "${PRECISION}"

"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
out = Path("${OUT_DIR}")
rep = {
    "host": "${HOSTNAME_NOW}",
    "profile": "${PROFILE}",
    "gpus": int("${GPUS}"),
    "precision": "${PRECISION}",
    "stage1": json.loads((out / "stage1_metrics.json").read_text(encoding="utf-8")),
    "stage2": json.loads((out / "stage2_metrics.json").read_text(encoding="utf-8")),
    "stage3": json.loads((out / "stage3_metrics.json").read_text(encoding="utf-8")),
}
rep["zero_nan_all_stages"] = (
    rep["stage1"]["nan_events"] == 0
    and rep["stage2"]["nan_events"] == 0
    and rep["stage3"]["nan_events"] == 0
)
rep["core_sha256"] = rep["stage3"]["core_sha256"]
Path("${REPORT_JSON}").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
print("[DONE] Training report saved -> ${REPORT_JSON}")
print(json.dumps({"zero_nan_all_stages": rep["zero_nan_all_stages"], "core_sha256": rep["core_sha256"], "eval_gate": rep["stage3"]["eval_gate"]}, indent=2))
PY
