# DynaReason M3 Synthetic Multi-Step Rule Reasoning Report (TODO #11)

- **Source SHA256**: `915df7253f74a2bd66d56cf8d4cb8535b3860710c1f6191fed1bd9774a5ee7da`
- **Frozen Core**: `3007078` params (`3.007M`, `2M-8M` band), `parameter_sha256=b0127f2358557bee`, `optimizer_steps == 0`
- **Environment**: host=`m-96`, device=`cuda:0`, torch=`2.7.1+cu126`, train_time=`547.2s`

## 1. Unseen Rule-World Accuracy & Worst-Tail Gates (`T = 8`)

| Metric | Measured | Redline Gate | Status |
|---|---:|---|---|
| Overall Unseen Accuracy | **0.9810** | `>= 0.9800` | PASS |
| Worst Primitive (`conditional_resource`) | **0.9500** | `>= 0.9500` | PASS |
| Counterfactual Flip (Cond) | **1.0000** | `>= 0.9700` | PASS |
| Support-Disjoint Drift | **0.0000** (KL=`0.000000`) | `< 0.0050` | PASS |
| Frozen SHA-256 Lock | unchanged | exact match | PASS |

### Per-Primitive Breakdown (`T = 8`)

| Primitive | Unseen Accuracy |
|---|---:|
| `multihop_counter` | 0.9960 |
| `numeric_lethal` | 0.9840 |
| `conditional_resource` | 0.9500 |
| `composite_multihop` | 0.9940 |

## 2. Test-Time Compute Scaling (`T = 2 -> 4 -> 8`, Identical Frozen Weights)

| Loop Steps | Overall Unseen | Multi-Hop (4..6 hops) | Composite (4..6 hops) | Combined (4..6 hops) |
|---|---:|---:|---:|---:|
| **T=2** | 0.6675 | 0.2967 | 0.3120 | 0.3063 |
| **T=4** | 0.7845 | 0.4833 | 0.5140 | 0.5025 |
| **T=8** | 0.9810 | 0.9933 | 0.9940 | 0.9938 |

- **Strict Monotonicity (`T=2 < T=4 < T=8`)**: composite=`True`, combined_4to6=`True`.
- **Per-Hop Accuracy (`T=8`)**: `{"composite_H4": 0.982036, "composite_H5": 1.0, "composite_H6": 1.0, "multihop_H2": 1.0, "multihop_H3": 1.0, "multihop_H4": 0.98, "multihop_H5": 1.0, "multihop_H6": 1.0}`
- **Inference Latency (`T=8`, batch=1)**: p50=`27.877ms`, p99=`30.781ms`
