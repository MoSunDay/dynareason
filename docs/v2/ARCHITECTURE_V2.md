# DynaReason v2 Architecture: Hybrid Ontology-MoE & ORLM `nginx reload` Hot-Swap

## 1. Design Motivation & Invariants

DynaReason v1 (`legacy/v1/`, 5.157M frozen combat core) proved that domain rules can be compiled in a single forward pass (`optimizer_steps == 0`) into hot-swappable binary dynamic weights (`.dkw`/`.dkwp`). However, v1 operated on fixed tabular action tensors rather than natural language, shell interaction, or visual inputs.

**DynaReason v2** lifts the exact same first principle to a **general-purpose compact reasoning foundation**:
- **Tier-0 (Frozen Core `theta_core`)**: Permanently frozen (`core_sha256` pinned, `optimizer_steps == 0` on all knowledge updates). Focuses strictly on **CN/EN language**, **multi-step logic**, **Linux terminal Agentic tool use**, and **lightweight multimodal vision**.
  - *Phase I*: `Qwen3.5-0.8B` on `node04` (auto-fallback to `Qwen3.5-4B` if baseline gates fail).
  - *Phase II*: From-scratch `< 1B` focused core (`DynaReason-Core-v2`, ~500M–800M, compact `32k–48k` bilingual+code+shell vocab, zero encyclopedia memorization).
- **Tier-1 (External Dynamic Expert Bank `W_onto`, `.dkw`/`.dkwp` v2)**: Compiled directly from **Ontology** (first-class source: OpenCoder Ontology entities, relationships, attributes, text revisions, aspects, actions, and `revision`/`audit_events` delta stream).
- **Tier-2 (Session Fast Weights `S_t`)**: Ephemeral per-session working memory for live tool outputs and mid-session discoveries; strictly isolated from Tier-0 and Tier-1.

---

## 2. Why Hybrid Ontology-MoE (and 3 Naive MoE Traps Avoided)

At selected Transformer hook layers `l in H`, hidden state `h_l` is augmented via a residual **External Dynamic Expert Bank**:

```text
h_l_out = h_l + FFN_frozen(h_l) + tanh(gamma_l) * sum_{e in TopK} g_e(h_l) * (E_rule_{l,e}(h_l) + E_fact_{l,e}(h_l))
```

### Avoiding Naive MoE Traps
1. **Trap 1 — Fixed Static Gate (`W_gate: R^d -> R^E`) blocks live add/remove**:
   - *Fix*: **Dynamic Prototype-Key Router**. The frozen HyperCompiler `H_phi` compiles each Ontology subgraph shard `e` into both its unit-sphere router key `k_e` and its expert weights. Routing scores `s_e(h) = tau * <q_l(h), k_e>` scale dynamically to any `M` without reshaping base parameters.
   - A dedicated **Null / Abstain** score `s_null` suppresses external injection (`sum g_e -> 0`) on general CN/EN, terminal, or visual queries unrelated to the loaded Ontology (`0%` base degradation).
2. **Trap 2 — Pure Low-Rank / SwiGLU Experts Fail Exact Discrete Fact Lookup (v1 `FM-2`)**:
   - In v1 ablation (`legacy/v1/dynareason/compiler/ablation_results.json`), pure low-rank `V2-HyperOp` collapsed to `47.62%` without explicit key-value addressing.
   - *Fix*: Every Ontology shard compiles into a **Dual-Component Hybrid Expert**:
     - **`E_rule` (Low-Rank SwiGLU / LoRA-FFN)**: `(U_gate, U_up, V_down)` for behavioral policies, domain conventions, and Agentic tool-use rules.
     - **`E_fact` (Sparse `min-AND` Key-Value `DynFFN`)**: `(K_subj, K_rel, V_obj, mask)` with steep conjunctive gating for zero-hallucination exact lookup and instant counterfactual flips when a single attribute or relation edge changes.
3. **Trap 3 — SFT-Only Training Causes "Fake Externalization" (v1 `FM-3`)**:
   - *Fix*: Train ONLY `H_phi`, dynamic router query projections, and residual gates (`theta_core` strictly `requires_grad=False`) using 4-term losses: **Paired Counterfactual Ontology-Swap**, **Abstain Zero-Drift KL**, **Hardest-Wrong-Fact Margin**, and **64-Way Router Isotropy** (preventing `FM-1` blind-cone collisions, audited at `max_cos < 0.75`).

---

## 3. Incremental Ontology Sharding & `.dkw`/`.dkwp` v2 Protocol

- **Deterministic Subgraph Sharding**: OpenCoder Ontology graphs partition by `(aspect / entity_type / bounded community)` into stable `ExpertShardSpec` units. Editing 1 entity or 2 edges dirties `<= 2` shards (`O(1)` local blast radius); `is_deleted=true` emits an explicit shard/fact Tombstone for instant unlearning.
- **Binary Framing**:
  - Full package: Magic `DRDKW002` + 4B LE `header_len` + Canonical JSON Header + 256B-aligned Safetensors Payload.
  - Incremental patch: Magic `DRDKWP02` carrying ONLY `upsert_shards` and `tombstone_shard_ids`, chained by `base_kb_sha256 -> target_kb_sha256` and pinned to `compatible_core_sha256`.
  - 6-step fail-closed validator ensures corrupted, mismatched, or out-of-order packages never touch active serving state.

---

## 4. `nginx reload`-Style Seamless Hot-Reload in ORLM

ORLM (Zig `0.14.1` + CUDA `sm_75`/`sm_70`) serves Tier-0 + Tier-1 natively with zero stop-the-world pauses:

```text
  [OpenCoder Ontology Delta] -> [H_phi Incremental Compile (<20ms, opt=0)] -> [.dkwp v2]
                                                                                  |
                                            POST /v1/dynareason/validate (nginx -t)
                                                                                  v
                                            CoW GPU Expert Slab: DMA ONLY dirty shards O(dM)
                                            Unchanged shards share immutable device pointers
                                                                                  |
                                            Atomic ExpertGeneration Swap: G_n -> G_{n+1}
                                              |-- In-flight streams & cache_salt sessions: drain cleanly on G_n
                                              |-- New incoming requests: route immediately to G_{n+1} (0ms pause)
                                              `-- 16-generation ring buffer: O(1) instant rollback
```

- **CUDA Graph Compatibility**: Expert kernels (`cuda/dynareason/onto_moe.cu`) dereference a compact device-side pointer indirection table (`d_slot_ptrs`) bound per generation, avoiding graph recapture on incremental weight swaps.
- **Multimodal & `Qwen3.5-0.8B/4B` Support**: Extends ORLM with `tie_word_embeddings` support, `sm_75` (`node04` RTX 2080 Ti) validation, and native ViT visual encoding replacing the legacy `visual.*` loader skip.
