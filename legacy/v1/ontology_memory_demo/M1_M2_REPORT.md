# M1 Multi-Seed Formal Acceptance & M2 Versioned Runtime Report

All numbers below come directly from GPU formal runs on `node03` (`Tesla V100-SXM2-32GB`, PyTorch `2.7.1+cu126`), locked to `source_sha256 = 25860b4eca027584de1d123259776edb1a978e821ff05d24e1cdcef018ca0c13`.

## 1. M0 → M1-v1 → M1+Isotropy Evolution (4 Independent Seeds)

M0 (`3974025`, see `FOLLOWUP.md`) suffered catastrophic single-relation slot collapses on unseen test worlds despite a high average (`0.9946`). M1 adds world×relation balanced losses, global `writer_value` object decoding, hardest-wrong-relation margin loss, fail-closed exhaustive audit gates, and fresh-seed evaluation plans.

During formal 4-seed GPU auditing, M1-v1 eliminated collapses on fixed M0 worlds `9000..9015` (`0.9999` mean, `0` weak relations), **but** fresh unseen test auditing exposed an anisotropic blind-cone tail (`seed 1234` fresh world `90560645700917` rel 6 = `0.0000`, `110/10000` random 8-relation worlds failing) caused by contrasting only `R=8` relations per training step. Adding `relation_isotropy_loss` (64-way symmetric full-sphere contrastive regularization on `reader_query`/`writer_key` dot-products) plus vectorizing `balanced_group_mean` eliminated the blind-cone collapse across all 4 seeds.

| Variant | Seeds Accepted | Fixed 16-World Mean (Min..Max) | Fresh 16-World Mean (Min..Max) | Worst Audited Rel Slot / Read | Catastrophic Rels (1024 slots) | Fresh Counterfactual |
|---|---:|---:|---:|---:|---:|---:|
| M0 baseline (`FOLLOWUP.md`) | 1/4 | 0.9946 (0.9902..1.0000) | N/A | 0.0000 / N/A | ≥3 worlds | 0.9961 |
| M1-v1 (pre-isotropy) | 3/4 | 0.9999 (0.9998..1.0000) | 0.9973 (0.9890..1.0000) | 0.0000 / 0.0000 | 2 (fresh) | 0.9971 |
| **M1+Isotropy (formal)** | **4/4** | **1.0000 (1.0000..1.0000)** | **1.0000 (1.0000..1.0000)** | **1.0000 / 1.0000** | **0** | **1.0000** |

### Per-Seed Formal M1+Isotropy Results (10,000 steps each, V100)

| Seed | Train s | Fresh 16-World Ans / Path | Fixed 16-World Ans | Fresh CF Compliance | Local Edit Median ms | Worst Fresh Slot / Read | Worst Fresh Margin | Sphere 10k Stress Fails | Parameter SHA256 (prefix) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1234 | 480.0 | 1.0000 / 1.0000 | 1.0000 | 1.0000 (256/256) | 0.849 | 1.0000 / 1.0000 | +4.480 | 4 / 10,000 | `23ca37228cc3` |
| 1235 | 475.5 | 1.0000 / 1.0000 | 1.0000 | 1.0000 (256/256) | 1.334 | 1.0000 / 1.0000 | +5.289 | 0 / 10,000 | `cb01693c09ee` |
| 1236 | 479.8 | 1.0000 / 1.0000 | 1.0000 | 1.0000 (256/256) | 1.373 | 1.0000 / 1.0000 | +5.533 | 2 / 10,000 | `729f153f3e9a` |
| 1237 | 475.5 | 1.0000 / 1.0000 | 1.0000 | 1.0000 (256/256) | 1.405 | 1.0000 / 1.0000 | +4.978 | 3 / 10,000 | `60a4641d3be2` |

- Every seed passed: training 4-world validation gate (`min_slot=1.0000`, `min_read=1.0000`), evaluation fresh-seed replications (`2/2 accepted`), exhaustive 16 fresh test worlds (`128` world×relation slots), exhaustive 16 fixed test worlds (`128` world×relation slots), and strict `parameter_sha256` invariance (`optimizer_steps == 0`).
- Raw JSON evidence: `m1_multiseed_results.json`, `benchmark_results.json`, `REPORT.md`.

## 2. M2 Versioned Runtime Multi-Scale Benchmark (`N = 64 → 4096`)

Benchmarked on `cuda:1` using the frozen formal M1 checkpoint (`seed 1234`, `parameter_sha256 = 23ca37228cc388d7449662f33c616df416126028db6c898499b7525e372ae841`, `optimizer_steps == 0` throughout), 3 repeats per scale after vectorizing `compile_fact_memory` (~13s → ~0.5–1.0s at `N=4096`) and adding auditable `bulk_insert` event support.

| Entities | Facts | Bulk Build ms | Snapshot ms | Sparse Insert ms | Sparse Update ms | Sparse Delete ms | Rollback ms | Snapshot Rebuild ms | Frozen & Cache Invariants |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | 512 | 30.84 | 23.42 | 20.04 | 19.72 | 19.83 | 23.20 | 41.25 | PASS (`opt=0`, sha exact) |
| 256 | 2,048 | 69.81 | 52.00 | 40.28 | 41.61 | 40.00 | 49.49 | 123.35 | PASS (`opt=0`, sha exact) |
| 1,024 | 8,192 | 246.18 | 228.04 | 120.69 | 121.00 | 121.59 | 159.06 | 492.43 | PASS (`opt=0`, sha exact) |
| 4,096 | 32,768 | 1020.97 | 846.48 | 497.76 | 595.72 | 468.22 | 767.31 | 1987.95 | PASS (`opt=0`, sha exact) |

Every scale verified:
- `optimizer_steps == 0` and `parameter_sha256` byte-identical before/after every operation;
- Edge-level query cache invalidation invalidates only modified edges (`affected_no_stale == True`) while keeping unaffected edges cached (`unaffected_stable == True`);
- Snapshot rollback restores `v1` active facts (`facts_hash` exact) and `rebuild_runtime(snapshot_id="v1")` reproduces compiled `keys`/`values` tensors bit-for-bit (`torch.equal == True`).
- Deterministic M2 smoke demo (`versioned_demo.py`) verified with `parameter_hash_unchanged == True` and `rollback.memory_matches_v1 == True`.
- Raw JSON evidence: `m2_scaling_results.json`.

## 3. Test Suite Verification

- `tests.py`: 15/15 PASS
- `tests_followup.py`: 6/6 PASS
- `tests_m1.py`: 14/14 PASS
- `tests_versioned.py` (`tests_versioned_core.py` + `tests_versioned_runtime.py`): 13/13 PASS
- Total: **48/48 PASS**, pure functional Python (0 `class`), all new files ≤ 400 lines, all modified files ≤ 800 lines.
