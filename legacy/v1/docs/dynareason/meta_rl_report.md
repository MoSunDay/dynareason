# DynaReason-v2-MetaRL Frozen-KB-Randomization Self-Play Report (TODO #16)

- **Source SHA256**: `d141f555108bd1056a3b7c567f0d713b739be6a4fee0b8982a336e2312d3c4ee`
- **Base Anchor (`DynaReason-v1-Meta`)**: `SHA256=ed02a5150ea35997`
- **Promoted Core (`DynaReason-v2-MetaRL`)**: `5157132` params (`5.157M <= 8M`), `SHA256=3646d61f702d6265`, `optimizer_steps == 0`
- **Meta-RL Runtime**: `661.7s` on `cuda:1` (`12` iterations, Masked Autoregressive PPO + Dynamic KL Anchor + Paired CF Aux)

## 1. Dual-Gate Checkpoint Promotion Audit (Strictly Unseen `10v10` Worlds)

| Gate | `v1-Meta` | `v2-MetaRL` | Threshold | Status |
|---|---:|---:|---|---|
| Unseen `10v10` H2H Win Rate (Side-Swapped) | 0.5000 | **0.6500** (37W/19L/4D) | `>= 0.5800` | PASS |
| Unseen `10v10` Elo Delta vs `v1-Meta` | +0.0 | **+107.5** | `> 0.0` | PASS |
| Unseen `10v10` CF Flip (Cond / Uncond) | 0.9410 / 0.9375 | **0.9443 / 0.9425** (`Δ=+0.0050`) | `>= 0.92 & Δ >= -0.01` | PASS |
| Unseen `10v10` Disjoint Drift | 0.0000 | **0.0000** (KL=`0.000000`) | `< 0.0100` | PASS |
| Unseen `10v10` Top-1 Endgame Acc (`T=8`) | 0.9325 | **0.9425** | info (`>= 0.90`) | PASS |
| Overkill Duplicate-Target Ratio (`10v10`) | 0.6326 | **0.6578** | lower = better coord | — |

## 2. Preserved Test-Time Compute Scaling (`T = 2 / 4 / 6 / 8`)

| Loop Steps | Unseen `10v10` Top-1 | CF Flip (Cond) | CF Flip (Uncond) | Disjoint Drift |
|---|---:|---:|---:|---:|
| **T=2** | 0.7425 | 0.8552 | 0.8225 | 0.0000 |
| **T=4** | 0.8900 | 0.8989 | 0.8925 | 0.0000 |
| **T=6** | 0.9225 | 0.9322 | 0.9300 | 0.0000 |
| **T=8** | 0.9425 | 0.9443 | 0.9425 | 0.0000 |
