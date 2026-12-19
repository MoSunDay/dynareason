#!/usr/bin/env bash
# Reproducible node04 toolchain check & setup helper for DynaReason v2.
# Environment variables (zero hardcoded URLs/tokens):
#   DYNAREASON_ROOT        Repo root (default: parent dir of this script)
#   DYNAREASON_VENV        Python venv path (default: $DYNAREASON_ROOT/.venv)
#   ORLM_ZIG_BIN           Side-by-side Zig 0.14.1 binary (default: /opt/zig/0.14.1/zig)
#   CUDA_NVCC_BIN          CUDA nvcc binary (default: /usr/local/cuda/bin/nvcc)
#   OPENCODER_SERVER_URL   Optional OpenCoder URL for connectivity check

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${DYNAREASON_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
VENV_DIR="${DYNAREASON_VENV:-$REPO_ROOT/.venv}"
ZIG_BIN="${ORLM_ZIG_BIN:-/opt/zig/0.14.1/zig}"
NVCC_BIN="${CUDA_NVCC_BIN:-/usr/local/cuda/bin/nvcc}"
MODE="${1:---check}"

log_info() { printf "[setup_node04_env] %s\n" "$*"; }
log_fail() { printf "[setup_node04_env] FAIL: %s\n" "$*" >&2; exit 1; }

check_zig() {
  [ -x "$ZIG_BIN" ] || log_fail "Zig 0.14.1 not found at $ZIG_BIN"
  local ver
  ver="$("$ZIG_BIN" version)"
  [ "$ver" = "0.14.1" ] || log_fail "Expected Zig 0.14.1 at $ZIG_BIN, got $ver"
  log_info "Zig side-by-side OK: $ZIG_BIN ($ver)"
  if command -v zig >/dev/null 2>&1; then
    log_info "System zig preserved: $(command -v zig) ($(zig version))"
  fi
}

check_nvcc() {
  [ -x "$NVCC_BIN" ] || log_fail "nvcc not found at $NVCC_BIN"
  local nvcc_line
  nvcc_line="$("$NVCC_BIN" --version | tail -n 1)"
  log_info "CUDA nvcc OK: $nvcc_line"
}

check_python_venv() {
  [ -x "$VENV_DIR/bin/python" ] || log_fail "Venv python missing at $VENV_DIR/bin/python"
  "$VENV_DIR/bin/python" - << "PYEOF"
import importlib
import sys

required = ("torch", "safetensors", "transformers", "tokenizers", "pytest", "PIL")
versions = {}
for name in required:
    mod = importlib.import_module(name)
    versions[name] = getattr(mod, "__version__", "ok")

import torch
if not torch.cuda.is_available():
    print("FAIL: torch.cuda.is_available() is False", file=sys.stderr)
    sys.exit(1)

dev_name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print(f"[setup_node04_env] Python venv OK: {versions}")
print(f"[setup_node04_env] CUDA GPU OK: {dev_name} (sm_{cap[0]}{cap[1]})")
PYEOF
}

check_opencoder() {
  if [ -z "${OPENCODER_SERVER_URL:-}" ]; then
    log_info "OPENCODER_SERVER_URL not set; skipping live OpenCoder probe"
    return 0
  fi
  command -v opencoder-cli >/dev/null 2>&1 || log_fail "opencoder-cli not found in PATH"
  local auth_flags=()
  if [ -n "${OPENCODER_TOKEN_FILE:-}" ]; then
    auth_flags+=(--token-file "$OPENCODER_TOKEN_FILE")
  else
    auth_flags+=(--no-auth)
  fi
  opencoder-cli --server "$OPENCODER_SERVER_URL" "${auth_flags[@]}" ontology environments list >/dev/null
  log_info "OpenCoder Ontology API probe OK ($OPENCODER_SERVER_URL)"
}

case "$MODE" in
  --check)
    check_zig
    check_nvcc
    check_python_venv
    check_opencoder
    log_info "ALL ENVIRONMENT CHECKS PASSED"
    ;;
  *)
    log_fail "Unsupported mode: $MODE (use --check)"
    ;;
esac
