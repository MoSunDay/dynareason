# DynaReason v2 Binary Contract Specification (`.dkw v2` / `.dkwp v2`)

> **Scope**: Byte-exact wire contract shared by Python `dynareason_v2.protocol.dkw_v2` and ORLM Zig + CUDA (`src/model/dynareason_bank.zig`, `cuda/dynareason/onto_moe.cu`).
> **Design Goal**: Decouple the frozen Tier-0 reasoning foundation (`core_sha256` pinned, `optimizer_steps == 0`) from incremental, shard-structured **Hybrid Ontology-MoE** dynamic expert weights with 256-byte zero-copy CUDA DMA alignment and fail-closed verification.

---

## 1. Outer Wire Frame (Little-Endian, 256-Byte Aligned)

```text
Offset                 Length        Field
0                      8 bytes       MAGIC:
                                       Full package  = ASCII "DRDKW002"
                                       Delta patch   = ASCII "DRDKWP02"
8                      4 bytes       header_len (u32 little-endian)
12                     header_len    UTF-8 Canonical JSON Header
                                     (sort_keys=True, separators=(",", ":"),
                                      right-padded with 0x20 spaces so
                                      (12 + header_len) % 256 == 0)
12 + header_len        payload_bytes Standard Safetensors Payload (256-byte aligned)
```

### 256-Byte Tensor Alignment Invariant
To guarantee every tensor is directly usable for zero-copy `mmap` and coalesced `float4`/`uint4` CUDA DMA while remaining **100% valid standard Safetensors**:
1. Outer `(12 + header_len) % 256 == 0` via trailing ASCII spaces in the outer JSON header.
2. Inner Safetensors `(8 + st_header_len) % 256 == 0` via trailing ASCII spaces in the inner Safetensors JSON header.
3. Every real expert tensor starts at `data_offset % 256 == 0`. Whenever a tensor's raw byte size is not a multiple of 256, an explicit zero-filled padding tensor `__align.<idx>` (`dtype="U8"`, `shape=[pad_bytes]`) fills the gap so Safetensors' contiguous-offset rule stays strictly satisfied. Loaders ignore all `__align.*` keys.

---

## 2. Canonical JSON Header Fields

| Field | Required In | Type | Semantics |
|---|---|---|---|
| `format_version` | Both | `string` | `"dkw-v2"` (full) or `"dkwp-v2"` (delta) |
| `kind` | Both | `string` | `"full"` or `"delta_patch"` |
| `arch_version` | Both | `string` | e.g. `"dynareason-v2-onto-moe-v1"` |
| `compatible_core_sha256` | Both | `hex64` | Hard pin to frozen Tier-0 base `core_sha256` |
| `hook_layers` | Both | `int[]` | Sorted Transformer layers hosting Ontology-MoE hooks |
| `d_model` | Both | `int` | Base model hidden size |
| `router_dim` | Both | `int` | Prototype router-key dimension (`S^{router_dim-1}`) |
| `rank_rule` | Both | `int` | Low-rank SwiGLU `E_rule` bottleneck rank |
| `fact_dim` | Both | `int` | Key dimension for exact `min-AND` `E_fact` (`DynFFN`) |
| `weight_dtype` | Both | `string` | `"BF16"` \| `"FP16"` \| `"F32"` |
| `alignment_bytes` | Both | `int` | Fixed `256` |
| `kb_version` | Both | `string` | Logical Ontology release label |
| `ontology_sha256` | Both | `hex64` | Upstream `OntologySnapshot["ontology_sha256"]` |
| `kb_sha256` | `.dkw v2` | `hex64` | Canonical digest of full active expert bank |
| `base_kb_sha256` | `.dkwp v2` | `hex64` | Exact required active `kb_sha256` before apply |
| `target_kb_sha256` | `.dkwp v2` | `hex64` | Exact expected `kb_sha256` after CoW merge |
| `payload_bytes` | Both | `int` | Exact byte length of Safetensors payload |
| `payload_sha256` | Both | `hex64` | `sha256(payload_bytes)` |
| `router_collision_max_cos` | Both | `float` | FM-1 pairwise router-key max cosine (`< 0.75`) |
| `shards` | Both | `object[]` | Sorted shard descriptors carried in this payload (`shard_id`, `shard_sha256`, `tensor_sha256`, `num_facts`, `tensors`) |
| `tombstone_shard_ids` | Both | `string[]` | Sorted shard IDs removed by this `.dkwp v2` (`[]` for full) |
| `all_shard_ids` | Both | `string[]` | Sorted complete active shard ID list after load/apply |

---

## 3. Per-Shard Expert Tensor Layout

For each active shard `sid = shard_id` (with `L = len(hook_layers)` and `F_e = num_facts >= 1`):

| Tensor Name | Shape | Dtype | Role |
|---|---|---|---|
| `shard.{sid}.router_key` | `[router_dim]` | `F32` | Unit-sphere prototype router key $k_e$ |
| `shard.{sid}.rule_u_gate` | `[L, rank_rule, d_model]` | `BF16`/`FP16`/`F32` | `E_rule` low-rank SwiGLU gate projection |
| `shard.{sid}.rule_u_up` | `[L, rank_rule, d_model]` | `BF16`/`FP16`/`F32` | `E_rule` low-rank SwiGLU up projection |
| `shard.{sid}.rule_v_down` | `[L, d_model, rank_rule]` | `BF16`/`FP16`/`F32` | `E_rule` low-rank SwiGLU down projection |
| `shard.{sid}.fact_k_subj` | `[F_e, fact_dim]` | `F32`/`FP16`/`BF16` | `E_fact` subject key vectors (`min-AND`) |
| `shard.{sid}.fact_k_rel` | `[F_e, fact_dim]` | `F32`/`FP16`/`BF16` | `E_fact` predicate/relation key vectors |
| `shard.{sid}.fact_v_obj` | `[F_e, d_model]` | `BF16`/`FP16`/`F32` | `E_fact` value residual injection vectors |
| `shard.{sid}.fact_mask` | `[F_e]` | `U8` | Active fact slot mask (`1` active, `0` masked) |

---

## 4. Canonical `kb_sha256` Merkle Digest

`kb_sha256` depends strictly on `(arch_version, compatible_core_sha256, hook_layers, d_model, router_dim, rank_rule, fact_dim, weight_dtype)` plus the sorted list of active shards `[(shard_id, shard_sha256, tensor_sha256, num_facts)]`, where `tensor_sha256` hashes each shard's 8 canonical tensors `(role, dtype, shape, raw_le_bytes)`.

This guarantees:
- **Incremental Equivalence**: `apply_dkwp_v2(full_v0, dkwp_v0_to_v1).kb_sha256 == pack_dkw_v2(full_v1).kb_sha256` bit-for-bit (`max_abs_diff == 0.0`).
- **CoW Structural Sharing**: Untouched shards preserve identical `tensor_sha256` and GPU buffer pointers across generations.

---

## 5. Mandatory 6-Step Fail-Closed Verification State Machine

Both Python and ORLM Zig loaders MUST abort atomically without touching active serving weights if any step fails:
1. **Magic & Framing**: Validate `len >= 12`, Magic (`DRDKW002`/`DRDKWP02`), `12 + header_len <= len`, and `(12 + header_len) % 256 == 0`.
2. **Schema & Arch**: Parse JSON header; validate `format_version`, `kind`, `arch_version == active_arch`, `alignment_bytes == 256`, and `router_collision_max_cos < 0.75`.
3. **Payload Integrity & Alignment**: Validate `len(payload) == payload_bytes`, `sha256(payload) == payload_sha256`, inner Safetensors data base `% 256 == 0`, every real tensor offset `% 256 == 0`, and declared shapes/dtypes match.
4. **Core Pinning**: Validate `compatible_core_sha256 == active_core_sha256`.
5. **Base Chain (`.dkwp v2` only)**: Validate `base_kb_sha256 == active_kb_sha256` (blocks out-of-order and duplicate patch replay).
6. **CoW Merge & Target Digest**: Construct new shard map by shallow-copying unchanged shards, removing `tombstone_shard_ids`, upserting patch shards, and asserting recomputed `kb_sha256 == target_kb_sha256` (or `header["kb_sha256"]` for `.dkw v2`) and `sorted(shards) == all_shard_ids`.
