# DynaReason v1 Archive (Frozen Historical Baseline)

This directory preserves the completed **DynaReason v1** research and production artifacts extracted from `git@github.com:MoSunDay/llm-research-lab.git` at commit `901dc2e6e34b41e4b8dd10f7167268fdb1e90442` (29/29 TODOs closed).

## Contents
- `dynareason/` — 5.157M frozen looped combat reasoning core (`DynaReason-v2-MetaRL`, `core_sha256 = 3646d61f...`), `V3-Hybrid` compiler (`min-AND DynFFN + HyperLoRA + SkillOp`), `.dkw`/`.dkwp` v1 exporter, cross-domain proofs (*Xianmeng Zhandao*, *Snake-Arena*, *NetOps Defense*).
- `ontology_memory_demo/` — M0/M1/M2 synthetic frozen-kernel isotropy & versioned runtime benchmarks (48/48 tests).
- `nano-vllm-rs/crates/nvllm-dynareason/` — Pure-Rust `candle 0.11` inference runtime (`P99 = 7.98–8.76 ms`).
- `docs/dynareason/` — Architecture whitepaper, M0–M6 benchmarks, Failure Modes (`FM-1..FM-7`), Iteration Retro & Checklist, and New Model Playbook.
- `scripts/` — `reproduce_dynareason.sh` & `preflight_new_model.py`.

> **Note**: Large binary weights (`.pt`, `.safetensors`, `.dkw`, `.dkwp`) are intentionally excluded from Git and remain regenerable via `scripts/reproduce_dynareason.sh`.
