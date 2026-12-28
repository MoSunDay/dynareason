#!/usr/bin/env bash
# Zero-NCCL 3xV100 DiLoCo (H=500) launcher for DynaReason-Core-v3 (Fast 350M / Main 450M)
# Never disturbs active inference services: verifies free VRAM before spawning any worker.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Parse optional --profile {fast_350m,main_450m}
PROFILE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:-}"; shift 2 ;;
    --profile=*) PROFILE="${1#*=}"; shift ;;
    *) shift ;;
  esac
done
if [[ "${PROFILE}" == "main_450m" ]]; then
  TIER="${TIER:-main}"
  SHARDS_DIR="${SHARDS_DIR:-${REPO_ROOT}/artifacts/core_v3_main/pretrain_shards}"
  WORK_DIR="${WORK_DIR:-${REPO_ROOT}/artifacts/core_v3_main/diloco_run_main}"
  SEQ_LEN="${SEQ_LEN:-1024}"
elif [[ "${PROFILE}" == "fast_350m" ]]; then
  TIER="${TIER:-fast}"
fi

PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
TIER="${TIER:-fast}"
GPU_IDS="${GPU_IDS:-0,1,2}"
INNER_STEPS="${INNER_STEPS:-500}"
OUTER_ROUNDS="${OUTER_ROUNDS:-20}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SEQ_LEN="${SEQ_LEN:-2048}"
INNER_LR="${INNER_LR:-4e-4}"
OUTER_LR="${OUTER_LR:-0.7}"
NESTEROV_MU="${NESTEROV_MU:-0.9}"
MIN_FREE_MIB="${MIN_FREE_MIB:-12000}"
SHARDS_DIR="${SHARDS_DIR:-${REPO_ROOT}/artifacts/core_v3/pretrain_shards}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/artifacts/core_v3/diloco_run_${TIER}}"
DRY_RUN="${DRY_RUN:-0}"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
mkdir -p "${WORK_DIR}"

IFS=',' read -r -a GPUS <<< "${GPU_IDS}"
ACTIVE_GPUS=()
for gid in "${GPUS[@]}"; do
  if command -v nvidia-smi >/dev/null 2>&1; then
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${gid}" 2>/dev/null | tr -d ' ' || echo 0)"
    if [[ "${free_mib:-0}" -ge "${MIN_FREE_MIB}" ]]; then
      ACTIVE_GPUS+=("${gid}")
    else
      echo "[DiLoCo] Skipping GPU ${gid} (free=${free_mib:-0} MiB < ${MIN_FREE_MIB} MiB; preserving running service)"
    fi
  else
    ACTIVE_GPUS+=("${gid}")
  fi
done

if [[ "${#ACTIVE_GPUS[@]}" -eq 0 ]]; then
  echo "[DiLoCo] No eligible GPU meets MIN_FREE_MIB=${MIN_FREE_MIB}; aborting cleanly without touching live services." >&2
  exit 2
fi

echo "[DiLoCo] tier=${TIER} active_gpus=${ACTIVE_GPUS[*]} H=${INNER_STEPS} rounds=${OUTER_ROUNDS} zero_nccl=true"
if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DiLoCo] DRY_RUN=1 complete."
  exit 0
fi

BASE_PT="${WORK_DIR}/base.pt"
OUTER_PT="${WORK_DIR}/outer_nesterov.pt"
if [[ ! -f "${BASE_PT}" ]]; then
  "${PYTHON_BIN}" -c "import torch; from dynareason_v2.backbone.core_v3_loop import make_core_v3_config, init_core_v3_params; from dynareason_v2.backbone.diloco_sync import flatten_core_v3_state; torch.save(flatten_core_v3_state(init_core_v3_params(make_core_v3_config('${TIER}', vision_enabled=False), include_hooks=False)), '${BASE_PT}')"
fi

TOTAL_STEPS=$((OUTER_ROUNDS * INNER_STEPS))
for ((round=0; round<OUTER_ROUNDS; round++)); do
  rdir="${WORK_DIR}/round_$(printf '%04d' "${round}")"
  mkdir -p "${rdir}"
  gstep=$((round * INNER_STEPS))
  PIDS=()
  WORKER_PTS=()

  for idx in "${!ACTIVE_GPUS[@]}"; do
    gid="${ACTIVE_GPUS[$idx]}"
    sbin="${SHARDS_DIR}/shard_$((idx % 3)).bin"
    wpt="${rdir}/worker_${idx}_gpu${gid}.pt"
    WORKER_PTS+=("${wpt}")
    CUDA_VISIBLE_DEVICES="${gid}" "${PYTHON_BIN}" -m dynareason_v2.backbone.diloco_worker train-worker \
      --tier "${TIER}" --base "${BASE_PT}" --shard-bin "${sbin}" --out "${wpt}" \
      --steps "${INNER_STEPS}" --batch-size "${BATCH_SIZE}" --seq-len "${SEQ_LEN}" \
      --lr "${INNER_LR}" --global-step "${gstep}" --total-steps "${TOTAL_STEPS}" \
      --seed $((1000 + round * 97 + idx * 13)) --device cuda:0 \
      > "${rdir}/worker_${idx}.log" 2>&1 &
    PIDS+=("$!")
  done

  for pid in "${PIDS[@]}"; do
    wait "${pid}"
  done

  "${PYTHON_BIN}" -m dynareason_v2.backbone.diloco_sync \
    --base "${BASE_PT}" --workers "${WORKER_PTS[@]}" \
    --out-base "${BASE_PT}" --outer-state "${OUTER_PT}" \
    --outer-lr "${OUTER_LR}" --nesterov-mu "${NESTEROV_MU}" \
    --report-json "${rdir}/merge_metrics.json"
done
echo "[DiLoCo] Completed ${OUTER_ROUNDS} rounds into ${BASE_PT}"
