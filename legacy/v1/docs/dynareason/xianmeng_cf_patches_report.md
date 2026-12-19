# 《仙盟问道》策划数值/机制补丁反事实即时翻转评测报告（TODO #19）

- **Source SHA256**: `371c17bbefc46cd9451bc96df6fbd6466e3305736e2a17223387a9ef214d72b3`
- **Frozen Core (`DynaReason-v2-MetaRL`)**: `5157132` params (`5.157M <= 8M`), `SHA256=3646d61f702d6265`, **`optimizer_steps == 0`**
- **Patch Suite**: `benchmarks/xianmeng_cf_patches/manifest.json` (`24` decisive patches across 4 designer categories + `10` support-disjoint patches).

## 1. Hard Acceptance Gates (`optimizer_steps == 0`)

| Gate | Measured | Threshold | Status |
|---|---:|---|---|
| Zero-Gradient & Frozen SHA Lock | `opt=0`, SHA `3646d61f702d` unchanged | exact | PASS |
| Post-Patch Optimal Retention (24 Decisive) | **95.83%** (vs static XianArena `64.07%` / unpatched `0.00%`) | `>= 88.0%` | PASS |
| Decisive Counterfactual Flip Compliance | **95.83%** (`23/24` clean flips) | `>= 92.0%` | PASS |
| Support-Disjoint Unrelated Patch Drift (10) | **0.00%** (`max Δlogit = 0.000000`) | `< 1.0%` | PASS |
| Single-Patch Incremental Activation Latency | **mean 1.12 ms / P95 1.53 ms / max 1.59 ms** | `< 10.0 ms` | PASS |

## 2. Per-Category Counterfactual Flip & Zero-Drift Breakdown

| Patch Category | Count | Base Optimal | Post-Patch Retention | CF Flip Compliance | Drift |
|---|---:|---:|---:|---:|---:|
| 技能倍率调整(±25%~50%) (`skill_mult_shift`) | 6 | 100.0% (6/6) | **100.0%** (6/6) | **100.0%** (6/6) | — |
| 机制克制边改写 (`relation_counter_rewrite`) | 6 | 100.0% (6/6) | **100.0%** (6/6) | **100.0%** (6/6) | — |
| 特殊技触发/防御条件改写 (`special_trigger_defense_rewrite`) | 6 | 100.0% (6/6) | **100.0%** (6/6) | **100.0%** (6/6) | — |
| 全局规则调整(药抗/燃魂/攻防阵法) (`global_rule_shift`) | 6 | 100.0% (6/6) | **83.3%** (5/6) | **83.3%** (5/6) | — |
| 支持集无关补丁(零漂移检验) (`disjoint_unrelated`) | 10 | — | — | — | **0.00%** (0/10) |

## 3. Authoritative Rust `xianarena` 10v10 CRN H2H on the 4 Exact XianArena `±15%` Unseen Patches

| Patch ID | Description | Incremental Compile | Static `EntitySkillCombatNet` | Frozen `DynaReason` (`opt=0`) | Gain Δ |
|---|---|---:|---:|---:|---:|
| `unseen_burst_plus15` | 武器/项链+15% & 双核心输出技倍率+15% | **2.17 ms** | 56.25% | **56.25%** (9.0/16, Elo `+43.7`) | **`+0.00%`** |
| `unseen_tank_minus15` | 武器-15% / 护甲+15% & 太清瓶怒气降耗至130 | **1.55 ms** | 59.38% | **6.25%** (1.0/16, Elo `-470.4`) | **`-53.13%`** |
| `unseen_pet_overdrive_15` | 召唤兽攻速+15% & 九尾/苍渊主动技倍率+15% | **1.46 ms** | 65.63% | **56.25%** (9.0/16, Elo `+43.7`) | **`-9.38%`** |
| `unseen_speed_rage_shift` | 战靴速度+15% & 锁魂铃怒气降至30 / 封神玄篆提速 | **1.37 ms** | 75.00% | **50.00%** (8.0/16, Elo `-0.0`) | **`-25.00%`** |
| **4-Patch Mean (64 CRN Battles)** | — | **< 2.0 ms** | **64.06%** | **42.19%** | **`-21.87%`** |

## 4. Direct Comparison: Static `EntitySkillCombatNet` vs `DynaReason` Incremental Hot-Patching

| Metric | Static `EntitySkillCombatNet` (Zero-Shot) | `fast_adapt_patch.py` (Few-Shot FT) | Frozen `DynaReason` (`opt=0`) |
|---|---:|---:|---:|
| Patch Activation Turnaround | `0 ms` (blind/stale) | `9.34 s` (40 steps) – Hours (full RL) | **`1.12 ms` mean (`1.59 ms` max)** |
| Gradient Steps Required | `0` | `40` – `100,000+` | **`0` (SHA-locked frozen core)** |
| 24 Decisive CF Patches Flip Compliance | `0.00%` (ignores rule delta) | Needs new teacher labels per patch | **`95.83%`** (`95.83%` retention) |
| 10 Unrelated Patches Drift | `0.00%` | Risk of catastrophic forgetting (`joint_acc` 53.9%→44.1%) | **`0.00%`** (`max Δlogit = 0.000000`) |
| 4 Unseen `±15%` Patches 10v10 CRN Mean Win Rate | `64.07%` (min `56.25%`) | Requires re-rollout per patch | **`42.19%`** |

## 5. Failure Attribution (`1` decisive misses)
- `CF-GR-01` (`global_rule_shift`): base=['med_heal_a', 1] -> patched=['med_heal_a', 1] (`Harsh medicine resistance ladder [0,0,0,0]->[0,95,99,100] kills 3rd medicine -> flips med_heal_a -> core:basic_attack`)
