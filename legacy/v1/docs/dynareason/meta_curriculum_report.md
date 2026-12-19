# DynaReason-v1-Meta Curriculum Meta-Training & Scaling Report (TODO #15)

- **Source SHA256**: `d13c87dfab661abb16a5a3acf47b54523156276c7ad1f4b6728de532c1daa8c4`
- **Frozen Core (`DynaReason-v1-Meta`)**: `5157132` params (`5.157M <= 8M`), `SHA256=ed02a5150ea35997`, `optimizer_steps == 0`
- **Curriculum**: Phase A (`3v3`) → Phase B (`5v5`) → Phase C (`10v10` + 10-unit coord + Tier-2 fast weights), total train=`898.1s` on `cuda:1`
- **Environment**: host=`m-96`, torch=`2.7.1+cu126`

## 1. Strictly Unseen `10v10` Acceptance Gates (`T = 8`)

| Gate | Measured | Threshold | Status |
|---|---:|---|---|
| Unseen `10v10` Top-1 Endgame Acc | **0.9325** | `>= 0.9000` | PASS |
| Unseen `10v10` CF Flip (Cond / Uncond) | **0.9410 / 0.9375** | `>= 0.9200` | PASS |
| Unseen `10v10` Disjoint Drift | **0.0000** (KL=`0.000000`) | `< 0.0100` | PASS |
| `10v10` Arena Win Rate vs Heuristic | **0.9500** (38/40) | `>= 0.7500` | PASS |
| Strict Monotonic `T=2 -> 4 -> 8` | True | monotonic | PASS |
| Core Size `<= 8M` & Frozen SHA | `5.157M` | `<= 8.0M` | PASS |

## 2. Test-Time Compute Scaling (`T = 2 / 4 / 6 / 8`, Identical Frozen SHA)

| Loop Steps | Unseen `10v10` Top-1 | CF Flip (Cond) | CF Flip (Uncond) | Disjoint Drift | Arena Win Rate | Latency P50 / P99 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **T=2** | 0.7575 | 0.8449 | 0.8225 | 0.0000 | 1.0000 | 17.22 / 17.90 |
| **T=4** | 0.8775 | 0.8803 | 0.8775 | 0.0000 | 0.9375 | 23.97 / 25.07 |
| **T=6** | 0.9175 | 0.9183 | 0.9175 | 0.0000 | — | 30.69 / 31.60 |
| **T=8** | 0.9325 | 0.9410 | 0.9375 | 0.0000 | 0.9500 | 37.43 / 38.48 |

- **Per-Tactic `10v10` Accuracy (`T=8`)**: `{"cleanse_control": 1.0, "corpse_revive": 1.0, "counter_chain": 0.9313, "lethal_burst": 1.0, "shield_break": 0.7778}`
