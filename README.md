# DynaReason

> **Frozen Reasoning Foundation + Ontology-to-Dynamic-Weights (`Ontology-MoE`) + `nginx reload`-Style Seamless Hot-Reload on ORLM**

[中文说明 (README.zh-CN.md)](README.zh-CN.md) · [v2 Architecture](docs/v2/ARCHITECTURE_V2.md) · [Core-v2 Spec](docs/v2/CORE_V2_ARCH.md) · [`.dkw/.dkwp v2` Protocol](docs/v2/DKW_V2_SPEC.md) · [Verified Benchmarks & SHA-256 Ledger](docs/v2/BENCHMARKS_V2.md) · [ORLM Runtime](https://github.com/MoSunDay/orlm) · [01model Curriculum](https://github.com/MoSunDay/01model) · [v1 Archive](legacy/v1/README.md)

---

## Core First Principle

Traditional LLMs bake volatile domain knowledge (business rules, schemas, APIs, entity topologies, numeric parameters) into static FFN weights. Every knowledge update forces expensive fine-tuning, risks catastrophic forgetting, and bloats small models with encyclopedia memorization.

**DynaReason** permanently decouples **universal reasoning (Tier-0, frozen `core_sha256`)** from **volatile domain knowledge (Tier-1, compiled from Ontology in one forward pass)**:

```text
pi(y | x, Ontology_v) = f_{theta_core}(x; W_onto = H_phi(Ontology_v), S_t)
where grad(theta_core, phi) == 0 at knowledge publish time (optimizer_steps == 0)
```

1. **Focused `< 1B` Tier-0 Foundation (`DynaReason-Core-v2`)**: Free from encyclopedia bloat, a `< 1B` (`873.44M`) backbone focuses on **CN/EN bilingual reasoning**, **multi-step (4–10 turn) Linux terminal Agentic execution**, **native multimodal vision**, and **Ontology-MoE routing** — running at **`396.68 tok/s`** inside **`<= 4 GB`** resident VRAM on a single RTX 2080 Ti (`sm_75`).
2. **Hybrid Ontology-MoE Dynamic Experts**:
   - **Dynamic Prototype-Key Router** (`tau <q_l(h), k_e>`) supports live expert add/remove without fixed gate shapes, plus a **Null / Abstain Gate** (`--dynareason-abstain`) guaranteeing **`0.0%` drift** on unrelated tasks.
   - **Composite Rule + Exact Fact Experts**: Each Ontology subgraph shard compiles (`optimizer_steps == 0`) into a low-rank SwiGLU rule expert (`E_rule`) paired with a sparse `min-AND` exact fact expert (`E_fact`), avoiding v1 `FM-2` memorization collapse.
3. **`nginx reload`-Style Zero-Downtime Publishing on [ORLM](https://github.com/MoSunDay/orlm)**:
   - **Pre-flight Validation (`POST /v1/dynareason/validate`)**: checks magic (`DRDKW002`/`DRDKWP02`), SHA-256 hash chain, `compatible_core_sha256`, and FM-1 key-isotropy collision (`max_cos < 0.75`).
   - **Copy-on-Write GPU Expert Bank (`POST /v1/dynareason/reload`)**: incremental `.dkwp v2` updates upload only dirty shards (`O(delta_M)` DMA/VRAM, `93.7%–96.9%` CoW reuse).
   - **Atomic Pointer Swap, Graceful Drain & O(1) Rollback (`POST /v1/dynareason/rollback`)**: **`0.001 ms` P99** switch/rollback latency, `0` dropped SSE streams, 16-generation ring buffer, and `sticky`/`latest` per-session KV isolation (`cache_salt`).

---

## Verified End-to-End Results (All Anchored to Persisted JSON SHA-256)

Full tables and exact artifact SHA-256 digests live in [docs/v2/BENCHMARKS_V2.md](docs/v2/BENCHMARKS_V2.md).

| Track & Scope | Key Measured Results | Evidence JSON |
|---|---|---|
| **Phase I (`Qwen3.5-4B` Frozen)** | `0.374%` trainable `H_φ`+hooks; **98.75%** (`79/80`) unseen CF flip; **0.000%** drift across 4 suites; ORLM CUDA parity **`max_abs = 0.0`**; **96.67%** (`29/30`) real OpenCoder (`xianmeng-42`/`debug`) cases; `26/27` (`96.3%`) CoW | `reports/phase1_cf_eval.json`, `reports/phase1_e2e_opencoder.json` |
| **Phase II (`< 1B Core-v2` Frozen)** | `873.44M` params (`0.0%` 13-gram eval overlap); 184-item ORLM mean **`63.47% → 73.21%`** (`+9.74%`), terminal format **`96.88%`**, vision **`94.64%`**; native Ontology-MoE (`0.440%` params) **`98.44%`** (`63/64`) unseen CF flip, **`0.000%`** drift, CUDA **`max_abs = 0.0`**, **`3,981 MiB`** VRAM (`<= 4 GB`), **`396.68 tok/s`** | `reports/core_v2_08b_posttrain_gate.json`, `reports/core_v2_onto_moe_parity.json` |
| **Phase III (`nginx reload` Stress)** | 16 concurrent mixed streams (`99/99` OK, **0 HTTP 5xx**, **0 SSE drop**) × **200 control ops** (`20` full + `130` `.dkwp` + `30/30` **100%** fault blocked + `20` rollbacks); `.dkwp`/rollback P99 **`0.001 ms`**, CoW **`93.73%`**, VRAM drift **`-148 MiB`** (0 leak), **100%** drain & rollback consistency | `reports/nginx_reload_stress.json` |
| **Phase III (12-Scenario Live E2E)** | **`12/12` (`100%`)** live ORLM pass (`28.98s`, `--dynareason-abstain 0.75`): **100%** post-reload rule compliance, **0.0%** unrelated drift, **`22/22 = 100%`** `<kb_cite>` entity ID hit rate, **8-turn** autonomous bug fix (`broker`), **6/6** sandbox escape blocks, **4/4** pure weight-level parametric CF flips, `optimizer_steps == 0` | `reports/e2e_agentic_live_reload.json` |

---

## Repository Architecture

```text
dynareason/
├── AGENTS.md                        # Hard rules: 0 class, <=400/800 lines, opt=0, 0 secrets
├── docs/v2/
│   ├── ARCHITECTURE_V2.md           # Hybrid Ontology-MoE + ORLM nginx-reload architecture
│   ├── CORE_V2_ARCH.md              # <1B DynaReason-Core-v2 hybrid GDN + Attn + ViT spec
│   ├── DKW_V2_SPEC.md               # 256-byte aligned DRDKW002 / DRDKWP02 binary protocol
│   └── BENCHMARKS_V2.md             # Full verified benchmark & SHA-256 ledger
├── src/dynareason_v2/               # Pure-functional Python modules (0 class, <=400L/file)
│   ├── ontology/                    # OpenCoder HTTP/CLI ingest, delta cursor, stable sharder
│   ├── protocol/                    # 256B-aligned .dkw/.dkwp v2 codec & SHA-256 verification
│   ├── moe/                         # Dynamic key router, Abstain gate, E_rule + E_fact hooks
│   ├── compiler/                    # Single-forward HyperCompiler H_phi & CF meta-training
│   ├── backbone/                    # <1B Core-v2 arch, 40,960 BPE, 3-stage train & ORLM export
│   ├── data_pipeline/               # Hygiene, de-encyclopedizer, 13-gram audit & 4-10 turn synth
│   ├── runtime/                     # Sandboxed terminal Agentic loop & live reload harness
│   └── eval/                        # Bilingual, logic, terminal, vision, CF & stress evaluators
├── scripts/
│   ├── audit_repo_hygiene.py        # Automated 0-class, line-limit, secret & v1 integrity audit
│   ├── reproduce_v2.sh              # One-command offline (+ optional --live-gpu) reproduction
│   ├── publish_ontology_dkw.py      # OpenCoder Ontology -> .dkw/.dkwp v2 -> ORLM reload CLI
│   ├── bench_nginx_reload_stress.py # 16-stream x 200-op zero-downtime hot-reload stress bench
│   └── verify_core_v2_orlm_parity.py# <1B Core-v2 + Ontology-MoE ORLM parity & VRAM gate
├── tests/                           # 71 offline + 12 live E2E tests (0 class)
├── eval_data/                       # 4 frozen deterministic evaluation suites (248 items)
├── reports/                         # Persisted JSON verification evidence artifacts
└── legacy/v1/                       # Complete frozen DynaReason v1 archive (224 files)
```

---

## Quick Reproduction & Live Serving

### 1. Offline Hygiene Audit & Full Core Verification
```bash
python3 scripts/audit_repo_hygiene.py
bash scripts/reproduce_v2.sh
```
Runs `scripts/audit_repo_hygiene.py` (`79` Python files `0 class`, max `397 <= 400` lines), all `71` offline pytest suites, `47/47` native ORLM Zig+CUDA unit tests (when `ORLM_REPO` is present), and SHA-256 verification of all persisted reports. Pass `--live-gpu` on a CUDA node to re-run the 200-op stress benchmark and 12-scenario live Agentic E2E suite.

### 2. Serving Frozen `< 1B` Core-v2 + Live Ontology-MoE on ORLM
```bash
orlm serve -m artifacts/core_v2/orlm_export \
  --port 18097 --gpu 0 --bf16-lm-head --max-batch 4 --mm-cache-mb 192 --host-ram-gb 8 --no-mtp \
  --dynareason-hooks artifacts/core_v2/onto_moe/hooks_core_v2.safetensors \
  --dynareason-dkw /path/to/ontology.dkw \
  --dynareason-abstain 0.75
```
Hot-publish an incremental Ontology update with zero restart:
```bash
curl -s -X POST http://127.0.0.1:18097/v1/dynareason/validate -H 'Content-Type: application/json' \
  -d '{"path":"/path/to/delta.dkwp","compatible_core_sha256":"<core_sha256>"}'
curl -s -X POST http://127.0.0.1:18097/v1/dynareason/reload -H 'Content-Type: application/json' \
  -d '{"path":"/path/to/delta.dkwp","compatible_core_sha256":"<core_sha256>"}'
curl -s -X POST http://127.0.0.1:18097/v1/dynareason/rollback -H 'Content-Type: application/json' \
  -d '{"gen_id":1}'
```

---

## Engineering Guardrails (`AGENTS.md`)

- **Pure Functional (`0 class`)**: Zero `class` declarations across all v2 Python modules, scripts, and tests.
- **Strict File Line Limits**: Every new file `<= 400` lines (current max across 79 Python files: `397`).
- **Zero-Gradient Knowledge Publish (`optimizer_steps == 0`)**: Tier-0 `core_sha256` stays byte-immutable across every `.dkw`/`.dkwp` compile, reload, and rollback.
- **Zero Hardcoded Secrets & Zero Direct DB Writes**: All endpoints/tokens via env vars or CLI flags; OpenCoder accessed strictly via read-only HTTP/CLI.

---

## Ecosystem Progression (`01model → ORLM → DynaReason v2`)

- **[`MoSunDay/01model`](https://github.com/MoSunDay/01model)** (`L0 → L5`): Zero-blackbox pure-functional (`0 class`) LLM training curriculum (from autograd & BPE to GRPO/RLVR, counterfactual anti-shortcut alignment, quantization, and KV-Cache; [Capstone Ch. 24](https://github.com/MoSunDay/01model/blob/main/docs/lessons/24_capstone_and_reproduce.md)).
- **[`MoSunDay/orlm`](https://github.com/MoSunDay/orlm)** (`L6`): Pure Zig 0.14 + CUDA (`sm_70`/`sm_75`) native inference runtime powering FP8 GEMV, PagedAttention, CUDA Graphs, Adaptive MTP, multimodal ViT, and DynaReason `nginx reload` dynamic expert hot-swapping.
- **[`MoSunDay/dynareason`](https://github.com/MoSunDay/dynareason)** (this repo): Frozen `< 1B` Tier-0 reasoning core + Hybrid Ontology-MoE `.dkw`/`.dkwp v2` zero-gradient dynamic weights (`optimizer_steps == 0`).
