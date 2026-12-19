# DynaReason

> **Frozen Reasoning Foundation + Ontology-to-Dynamic-Weights (`Ontology-MoE`) + `nginx reload`-Style Seamless Hot-Reload on ORLM**

[中文说明 (README.zh-CN.md)](README.zh-CN.md) · [v2 Architecture (docs/v2/ARCHITECTURE_V2.md)](docs/v2/ARCHITECTURE_V2.md) · [v1 Historical Archive (legacy/v1/)](legacy/v1/README.md)

---

## Core First Principle

Traditional LLMs pack volatile domain knowledge (business rules, schemas, APIs, entity topologies, numeric parameters) inside static FFN weights. Every knowledge update forces expensive fine-tuning, risks catastrophic forgetting, and wastes model capacity on encyclopedia memorization.

**DynaReason** permanently decouples **universal reasoning** from **volatile domain knowledge**:

```text
pi(y | x, Ontology_v) = f_{theta_core}(x; W_onto = H_phi(Ontology_v), S_t)
where grad(theta_core, phi) == 0 at knowledge publish time (optimizer_steps == 0)
```

Once volatile knowledge lives outside the base model in hot-swappable **Ontology-MoE Dynamic Expert Shards (`.dkw` / `.dkwp` v2)**:
1. **Focused `< 1B` Tier-0 Foundation**: The frozen base model only needs **CN/EN bilingual fluency**, **logical reasoning**, **Linux terminal Agentic execution**, **lightweight multimodal vision**, and **native Ontology-MoE routing** — no encyclopedia bloat.
2. **Hybrid Ontology-MoE Dynamic Weights**: Ontology subgraphs compile in a single forward pass (`optimizer_steps == 0`) into independent **Dynamic Experts** combining:
   - **Dynamic Prototype-Key Router** (`tau <q_l(h), k_e>`) supporting arbitrary live expert add/remove without fixed gate shapes, plus a **Null/Abstain Gate** guaranteeing `0%` degradation on general tasks;
   - **Rule/Behavior Experts (`E_rule`)**: low-rank SwiGLU / LoRA-FFN deltas encoding domain constraints and Agentic conventions;
   - **Exact Fact Experts (`E_fact`)**: sparse `min-AND` key-value `DynFFN` rows encoding discrete `(subject, relation, object, value)` triples for exact counterfactual flips.
3. **`nginx reload`-Style Seamless Publishing on ORLM**:
   - **Pre-flight Validation (`nginx -t`)**: verify magic (`DRDKW002`/`DRDKWP02`), SHA-256 chain, `compatible_core_sha256`, and FM-1 hypersphere key collision audit (`max_cos < 0.75`);
   - **Copy-on-Write GPU Expert Bank**: incremental `.dkwp v2` updates upload only dirty shards (`O(delta_M)` DMA & VRAM); unchanged experts share immutable device pointers;
   - **Atomic Generation Pinning & Graceful Drain**: `ExpertGeneration` swaps atomically (`0 ms` pause); in-flight streaming requests and `cache_salt` sessions finish cleanly on `G_n` while new requests enter `G_{n+1}`, with a 16-generation ring for `O(1)` rollback.

---

## Phased Roadmap

| Phase | Frozen Tier-0 Backbone | Inference Engine | Scope |
|---|---|---|---|
| **v1 (Archived in `legacy/v1/`)** | `DynaReason-v2-MetaRL` (5.157M looped combat core) | `nvllm-dynareason` (Rust / `candle`) | 29/29 completed; proved `V3-Hybrid`, `.dkw`/`.dkwp` v1, cross-domain transfer (*Xianmeng*, *Snake-Arena*, *NetOps*) & `FM-1..FM-7` guardrails |
| **v2 · Phase I (Bootstrap)** | `Qwen3.5-0.8B` (auto-promote to `Qwen3.5-4B` if capability gate fails) | **ORLM** (Zig + CUDA `sm_75`/`sm_70`) | End-to-end OpenCoder Ontology ingestion → `.dkw`/`.dkwp` v2 → ORLM `nginx reload` hot-swap + multimodal vision + counterfactual zero-drift gates |
| **v2 · Phase II (Endgame)** | **From-Scratch `< 1B` Focused Core (`DynaReason-Core-v2`, ~500M–800M)** | **ORLM** (Zig + CUDA) | De-encyclopedized bilingual CN/EN + logic + terminal Agentic + lightweight ViT + native Ontology-MoE backbone |

---

## Repository Layout

```text
dynareason/
├── AGENTS.md                   # Engineering guardrails (0 class, <=400/800 lines, opt=0)
├── docs/v2/
│   └── ARCHITECTURE_V2.md      # Hybrid Ontology-MoE + ORLM nginx-reload architecture spec
├── src/dynareason_v2/
│   ├── ontology/               # OpenCoder Ontology snapshot, revision delta & subgraph sharder
│   ├── protocol/               # .dkw v2 (DRDKW002) & incremental .dkwp v2 (DRDKWP02)
│   ├── moe/                    # Dynamic Key Router, E_rule, E_fact (min-AND DynFFN), Abstain hook
│   ├── compiler/               # Single-forward HyperCompiler H_phi & paired counterfactual meta-losses
│   ├── backbone/               # From-scratch <1B DynaReason-Core-v2 architecture & ORLM exporter
│   ├── runtime/                # ORLM reload publisher & sandboxed terminal Agentic loop
│   └── eval/                   # Bilingual, logic, terminal, multimodal & counterfactual gates
├── tests/                      # Pure-functional test suite (0 class)
├── scripts/                    # Environment setup, benchmarking & reproduction scripts
├── eval_data/                  # Frozen offline evaluation datasets
└── legacy/v1/                  # Complete frozen DynaReason v1 archive (llm-research-lab@901dc2e)
```

---

## Quick Verification (Scaffold)

```bash
python3 tests/test_scaffold.py
```
