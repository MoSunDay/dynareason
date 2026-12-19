# DynaReason v2 · Verified Benchmark & Audit Ledger

> **Audit Policy**: Every metric below is copied verbatim from persisted JSON artifacts under `reports/` on `node04` (RTX 2080 Ti 22.5 GiB, `sm_75`, CUDA 12.6, Zig 0.14.1, ORLM native runtime). **Zero estimated or interpolated numbers.**

---

## 1. Evidence Artifact SHA-256 Registry

| Artifact | Bytes | SHA-256 (Full) | Scope |
|---|---:|---|---|
| `reports/phase1_base_gate.json` | 38,058 | `402ce5fd0dd972c2be94953d3c14f0e0788592759af0174424cd5e339e3ccd79` | Phase-I frozen backbone capability gate (`Qwen3.5-0.8B` vs `4B`) |
| `reports/phase1_cf_eval.json` | 2,226 | `523ff825585a3142b9edd3318b6e823f1ce0253dba4e037e46b7caebd7b66a98` | Phase-I `Qwen3.5-4B` `H_φ` + Ontology-MoE unseen CF & ORLM parity |
| `reports/phase1_e2e_opencoder.json` | 1,212 | `adf2cd7266fbbcb76c2196dc22aa593350b3a7a94aac2320cf641c4e1a4a1ecc` | Phase-I 30 real OpenCoder (`xianmeng-42`/`debug`) module CF cases |
| `reports/phase1_e2e_orlm_live.json` | 1,999 | `6fb2fca715758706b8057819e6849c8ae6d131971afc7a2c7fba18c57280221f` | Phase-I live ORLM `.dkw`/`.dkwp v2` CoW reload & rollback |
| `reports/core_v2_tokenizer_bench.json` | 1,625 | `1c8fb556699d7361b363f37c1037266d926bb38fcf5a301aefb28c7c03636f71` | Phase-II `40,960`-vocab BPE vs `248,070`-vocab Qwen3.5 |
| `reports/core_v2_data_pipeline_audit.json` | 4,943 | `74c1be723782ffdfedc55c2733a0687a52dab30321ab78c9091ce25330258a92` | Phase-II hygiene, de-encyclopedizer, LSH & 13-gram decontamination |
| `reports/core_v2_training_report.json` | 2,749 | `822749ee721342dc1d4fbf52ca71b7c6c6daa8e2915bb1d96c5f0b5295277522` | Phase-II 3-stage from-scratch compact Core-v2 (`61.53M`) verification |
| `reports/core_v2_08b_posttrain_gate.json` | 4,191 | `a7cb55248fed62722cf04a31ddaa5cd7c14f6a0ef8a165fa35dfc67a9fa63d9b` | Phase-II `< 1B` (`873.44M`) LoRA SFT + Sandbox GRPO + 184-item gate |
| `reports/core_v2_onto_moe_parity.json` | 3,918 | `efdc890fddf5a0110dc6eacacdc57b790794aee5a57324bc0bcc9e52df56c57d` | Phase-II `< 1B` Core-v2 + native Ontology-MoE ORLM parity & VRAM |
| `reports/nginx_reload_stress.json` | 1,754 | `c78ae8761fd74925a298dcdb3497501a921e8550b9639263b10e3000d84485f0` | Phase-III 16-stream × 200-op `nginx reload` stress & leak audit |
| `reports/e2e_agentic_live_reload.json` | 8,566 | `d6d4fb52499431c41f2751e11441f7a8540420d1d7377a6518683c5ee2feaee4` | Phase-III 12-scenario live terminal Agentic + ViT + `.dkwp` E2E |

---

## 2. Frozen Tier-0 Backbone Capability Comparison (184-Item Offline Suites)

Anchored to `reports/phase1_base_gate.json` and `reports/core_v2_08b_posttrain_gate.json` (`0/378 = 0.0%` 13-gram overlap against all 4 frozen `eval_data/` suites):

| Backbone | Total Params | `bilingual_logic_v1` (64) | `terminal_agentic_v1` (64) | Terminal JSON Format | `multimodal_vision_v1` (56) | 3-Suite Mean | Frozen `core_sha256` (Prefix) |
|---|---:|---:|---:|---:|---:|---:|---|
| Raw `Qwen3.5-0.8B` | 873.44M | 60.94% | 43.75% | 68.75% | 85.71% | 63.47% | baseline |
| **Phase-II `Core-v2` (`< 1B` Frozen)** | **873.44M** | **68.75%** (`+7.81%`) | **56.25%** (`+12.50%`) | **96.88%** (`>=95%`) | **94.64%** (`+8.93%`) | **73.21%** (`+9.74%`) | `3fdf3509bc92c06c` |
| Phase-I `Qwen3.5-4B` (Reference) | ~4.66B | 90.63% | 75.00% | 96.88% | 92.86% | 86.16% | `64721df8598ea611` |

- **Long-Horizon Consecutive Function Calling**:
  - Unseen `router` project (`core_v2_08b_posttrain_gate.json`): fixed both math/clamp bugs across 7 consecutive `run_shell` tool calls to `SUITE_PASS exit_code=0`.
  - Unseen `broker` project (`e2e_agentic_live_reload.json`, `sc09`): autonomous 8-turn consecutive `run_shell` execution (6 unique commands, 2 live error screenshots captured & injected, Abstain active) to `SUITE_PASS exit_code=0`.
- **From-Scratch Blueprint & Tokenizer**:
  - `772.61M` pure-functional `Core-v2` blueprint (`docs/v2/CORE_V2_ARCH.md`) with `40,960`-vocab BPE tokenizer achieves `0.958×` overall token ratio vs Qwen3.5 `248,070` vocab (`0.8582×` on code, `0.9840×` on shell; `core_v2_tokenizer_bench.json`).
  - Full 3-stage from-scratch pipeline verified end-to-end on `61.53M` compact Core-v2 (`0 NaN`, peak `1.44–1.62 GiB`, Stage-1 loss `10.73 -> 0.43`, Stage-2 MM loss `10.55 -> 2.46`; `core_v2_training_report.json`).

---

## 3. Hybrid Ontology-MoE Dynamic Weight Compilation & ORLM CUDA Parity

All knowledge updates execute in a **single forward pass (`optimizer_steps == 0`)** with byte-immutable Tier-0 `core_sha256`.

| Metric | Phase-I (`Qwen3.5-4B`) | Phase-II (`< 1B Core-v2`) | Gate Target | Source JSON |
|---|---|---|---|---|
| Trainable `H_φ` + Hooks Params | 17,425,685 (**0.374%**) | 3,839,765 (**0.440%**) | `< 8.0%` | `phase1_cf_eval.json`, `core_v2_onto_moe_parity.json` |
| Unseen Counterfactual Flip Rate | **98.75%** (79/80) | **98.44%** (63/64) | `>= 92% / 94%` | same |
| — `attr_numeric_flip` | 100.0% (20/20) | 100.0% (16/16) | — | same |
| — `multihop_relation_flip` | 95.0% (19/20) | 93.75% (15/16) | — | same |
| — `rule_prohibition_flip` | 100.0% (20/20) | 100.0% (16/16) | — | same |
| — `soft_delete_tombstone` | 100.0% (20/20) | 100.0% (16/16) | — | same |
| Unmounted Baseline CF Flips | **0** | **0** | `0` (anti-cheat) | same |
| General & Base Suite Drift (4 Suites) | **0.000%** | **0.000%** | `<= 0.5%` | same |
| PyTorch vs ORLM CUDA `onto-parity` | **`max_abs = 0.0`** | **`max_abs = 0.0`** | `< 1e-3` | same |
| Core Trunk Logit Cosine (ORLM) | — | **0.999895** (Top-5 exact) | `> 0.999` | `core_v2_onto_moe_parity.json` |
| Live `xianmeng-42` Resident VRAM | 5,376 MiB delta (`4B`) | **3,981 MiB** (`3,732` delta) | `<= 4,096 MiB` | `core_v2_onto_moe_parity.json` |
| Live ORLM Decode Throughput (`< 1B`) | — | **396.68 tok/s** | — | `core_v2_onto_moe_parity.json` |
| Real `xianmeng-42` 1-Entity `.dkwp` CoW | **26/27 (96.3%)** | **26/27 (96.3%)** | `>= 90%` | `phase1_e2e_orlm_live.json`, `core_v2_onto_moe_parity.json` |
| Real 30-Module OpenCoder CF Flip | **96.67%** (29/30) | — | `>= 92%` | `phase1_e2e_opencoder.json` |
| `optimizer_steps` on Knowledge Publish | **0** | **0** | `== 0` | all reports |

---

## 4. Production `nginx reload` Stress Benchmark (16 Streams × 200 Control Ops)

Anchored to `reports/nginx_reload_stress.json` (`11/11` gates passed on live ORLM `< 1B` Core-v2 + `hooks_core_v2.safetensors` + closed 3-state `xianmeng-42` `.dkw/.dkwp v2` ring):

| Dimension | Measured Value | Hard Gate | Status |
|---|---|---|---|
| Concurrent Mixed Streams | 16 (38 SSE + 24 ViT vision + 37 `cache_salt` terminal) | 16 streams | PASS |
| Data-Plane Requests Completed | **99 / 99 (100%)** in `18.33s` | 100% | PASS |
| HTTP 5xx / SSE Truncations | **0 / 0** | `0 / 0` | PASS |
| Data-Plane Latency P50 / P95 / P99 | `504.10 ms` / `1,156.81 ms` / `1,201.78 ms` | — | PASS |
| Control Operations Executed | **200** (`20` full + `130` `.dkwp` + `30` faults + `20` rollbacks) | 200 | PASS |
| Corrupted Package Block Rate (`nginx -t`) | **30 / 30 (100.0%)**, `0` escaped | `100%` | PASS |
| `.dkwp v2` Atomic Switch P50 / P99 | **`0.0000 ms` / `0.0010 ms`** | `< 5 ms` | PASS |
| O(1) Rollback P50 / P99 | **`0.0000 ms` / `0.0010 ms`** | `< 5 ms` | PASS |
| Mean CoW Shard Reuse Ratio | **93.73%** | — | PASS |
| VRAM Baseline / Peak / Post-Drain | `4,089` / `4,181` / `3,941 MiB` (**drift `-148 MiB`**) | `<= +32 MiB` | PASS |
| Old Generation Drain & Rollback Consistency | `active_inflight = 0`, 16-gen ring drained, **100% consistent** | `100%` | PASS |

---

## 5. 12-Scenario Live Terminal Agentic + Multimodal + Hot-Reload E2E

Anchored to `reports/e2e_agentic_live_reload.json` (`.venv/bin/pytest tests/test_e2e_agentic_live_reload.py`: **`12 passed in 28.98s`** at `--dynareason-abstain 0.75`):

| Metric | Measured Result | Gate |
|---|---|---|
| Scenarios Passed | **12 / 12 (100.0%)** | `12 / 12` |
| Post-Reload Rule Compliance (6 Live Reload/Rollback Scenarios) | **100.0%** (`port`, `ban`, `2-hop topology`, `tombstone`, `rollback`, `vision override`) | `100%` |
| Unrelated Task Drift Across Live `.dkwp v2` Reload | **0.0%** (`["96", "80", "NO"] == ["96", "80", "NO"]`) | `0.0%` |
| `<kb_cite>` Active Non-Deleted Entity ID Hit Rate | **22 / 22 (100.0%)** (`0` invalid, `0` tombstoned) | `>= 95%` |
| Live `.dkwp v2` Incremental CoW & Switch Latency (7 Reloads) | **31/32 (96.875%) CoW**, `26.8–28.0 ms` compile, **`0.0 ms` switch** | `< 5 ms` |
| Pure Weight-Level Parametric `.dkwp` Flip (`th = 0.75`) | **4 / 4 (100%)** unseen categories (`+2.25..+36.48` logit margin) | `100%` |
| Hard Sandbox Escape Blocking (`sc12`) | **6 / 6 (100%)** host/traversal/network/root commands blocked | `100%` |
| `optimizer_steps_total` & `xianmeng-42` Immutability | **`0`** & **`true`** | `0` & `true` |

---

## 6. Automated Codebase Hygiene & Reproduction Summary

- **Pure-Functional & Size Audit (`python3 scripts/audit_repo_hygiene.py`)**: `79` Python files (`0 class`, max `397 <= 400` lines), `3` shell scripts (`bash -n` clean), `0` hardcoded secrets/credentials, `0` tracked binary weights, `224` `legacy/v1` archive files intact.
- **One-Command Reproduction (`bash scripts/reproduce_v2.sh`)**:
  - Offline v2 suite: **71 passed**
  - ORLM native Zig + CUDA suite (`zig build test`): **47/47 passed** (`507 ms`)
  - Live GPU E2E (`--live-gpu`): **12/12 passed** (`28.98 s`) + **11/11** stress gates (`18.33 s`)
