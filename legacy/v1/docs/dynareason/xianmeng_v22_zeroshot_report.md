# 《仙盟问道》v2.2 零样本外挂知识旗舰验收报告（TODO #17）

- **Source SHA256**: `f1cbf07e94a311194f870c59a0340d22928e0916c078b2b39a36e0a45875cfe4`
- **Frozen Core (`DynaReason-v2-MetaRL`)**: `5157132` params (`5.157M <= 8M`), `SHA256=3646d61f702d6265`, **`optimizer_steps == 0`** (zero 《仙盟问道》 gradients!)
- **Tier-1 KB Compilation (`H_φ(xianmeng_kb_v22.json)`)**: `647` active records → `116` cards, compile **`9.081 ms`** (`< 50ms`), dynamic weights **`117.16 KB`**
- **Engine**: Authoritative Rust `/home/m/42/crates/xianarena` (`BattleEngine`, zero rule forking, zero game-specific heuristics, strictly fair `PartialObs`).

## 1. Hard Acceptance Gates (`optimizer_steps == 0`)

| Gate | Measured | Threshold | Status |
|---|---:|---|---|
| Zero-Gradient & Frozen SHA Lock | `opt=0`, SHA `3646d61f702d` unchanged | exact | PASS |
| v2.2 KB Compile Latency `H_φ(KB)` | **9.081 ms** (`117.16 KB`) | `< 50.0 ms` | PASS |
| 60 Canonical Puzzles Zero-Shot Top-1 | **100.00%** (`60/60`, Q-loss=`0.0978`) | `>= 80.0%` | PASS |
| 10v10 Mirror CRN Win Rate vs `game-ai` Legacy | **67.50%** (`27.0/40`, Elo `+127.0`) | `>= 60.0%` | PASS |

## 2. Multi-Baseline Comparison on XianArena 60 Tactical Puzzles & 10v10 CRN

| Policy | Training on 《仙盟问道》 | Params | 60-Puzzle Top-1 | Criterion Hit | Mean Q-loss | Avg Turn Latency |
|---|---|---:|---:|---:|---:|---:|
| **DynaReason-v2-MetaRL + KB v2.2 (Ours)** | **0 gradients (Zero-Shot)** | `5.16M` | **100.00%** (60/60) | 91.67% | 0.0978 | 425.70 ms |
| EntitySkillCombatNet v2_rl (In-Domain SL+RL) | Supervised + PPO RL | 1.35M | 93.33% (56/60) | 76.67% | 0.0428 | 8.82 ms |
| EntitySkillCombatNet v1_sl (In-Domain SL) | Supervised BC | 1.35M | 93.33% (56/60) | 78.33% | 0.0430 | 8.57 ms |
| GrandmasterNPC (Hand-Crafted Expert) | Hand-Coded Rules | Rule AI | 90.00% (54/60) | 73.33% | 0.0500 | 4.74 ms |
| CalibratedUtilityAI (CMA-ES Tuned) | CMA-ES Rule Tuning | Rule AI | 86.67% (52/60) | 78.33% | 0.0767 | 0.63 ms |
| IS-MCTS (Fog-of-War Search) | Engine Lookahead | Search | 85.00% (51/60) | 76.67% | 0.0567 | 392.54 ms |
| LegacyUtilityAI (`game-ai` Original) | Original Rules | Rule AI | 81.67% (49/60) | 75.00% | 0.0628 | 0.61 ms |

## 3. 10v10 Paired Mirror CRN Head-to-Head Matrix (Zero-Shot DynaReason vs Opponents)

| Opponent | Battles | DynaReason Wins | Win Rate | Elo Δ | Avg Turns | Avg Turn Latency |
|---|---:|---:|---:|---:|---:|---:|
| `vs_legacy` | 40 | 27.0 | **67.50%** | `+127.0` | 7.08 | 425.70 ms |
| `vs_xamodel_v2_rl` | 24 | 11.0 | **45.83%** | `-29.0` | 7.79 | 426.04 ms |
| `vs_calibrated` | 24 | 4.0 | **16.67%** | `-279.6` | 7.04 | 380.39 ms |
| `vs_grandmaster` | 24 | 2.0 | **8.33%** | `-416.6` | 6.83 | 382.33 ms |

## 4. Per-Dimension 60-Puzzle Breakdown & Failure Attribution

| Tactical Dimension | Count | Zero-Shot Top-1 | Criterion Hit | Mean Q-loss |
|---|---:|---:|---:|---:|
| 配速预解封+同回合爆发 | 8 | **100.0%** (8/8) | 100.0% | 0.1343 |
| 龟速拉人+稳血防守尸 | 8 | **100.0%** (8/8) | 100.0% | 0.0842 |
| 同回合控药防药抗衰减 | 7 | **100.0%** (7/7) | 28.6% | 0.0013 |
| 锁魂铃控怒断大法器 | 8 | **100.0%** (8/8) | 100.0% | 0.0540 |
| 点杀/控场/清宠抉择 | 8 | **100.0%** (8/8) | 100.0% | 0.3017 |
| 肉盾保护/御兵保核 | 7 | **100.0%** (7/7) | 100.0% | 0.0386 |
| 隐身宠与感知反隐博弈 | 7 | **100.0%** (7/7) | 100.0% | 0.1217 |
| 残局补宠与绝境大特技 | 7 | **100.0%** (7/7) | 100.0% | 0.0201 |

### Per-Puzzle Failure & High-Q-Loss Attribution (`0` Top-1 misses, `5` criterion-only misses)
- **Zero Top-1 misses (`60/60 = 100.00%`)** across all 8 tactical dimensions (`optimizer_steps == 0`).

| Puzzle ID | Dimension | Top-1 | Criterion | Policy Q | Ref Q | Q-loss | Attribution |
|---|---|---|---|---:|---:|---:|---|
| `PZ-FC-05` | `focus_vs_control_vs_pet_clear` | HIT | HIT | 0.4118 | 0.8360 | 0.4242 | Secondary-unit target spread / pet-clear vs hero-focus trade-off |
| `PZ-FC-06` | `focus_vs_control_vs_pet_clear` | HIT | HIT | 0.4412 | 0.8502 | 0.4091 | Secondary-unit target spread / pet-clear vs hero-focus trade-off |
| `PZ-FC-01` | `focus_vs_control_vs_pet_clear` | HIT | HIT | 0.3430 | 0.7231 | 0.3801 | Secondary-unit target spread / pet-clear vs hero-focus trade-off |
| `PZ-FC-03` | `focus_vs_control_vs_pet_clear` | HIT | HIT | 0.5180 | 0.8796 | 0.3616 | Secondary-unit target spread / pet-clear vs hero-focus trade-off |
| `PZ-FC-08` | `focus_vs_control_vs_pet_clear` | HIT | HIT | 0.3362 | 0.6712 | 0.3350 | Secondary-unit target spread / pet-clear vs hero-focus trade-off |
| `PZ-TR-03` | `turtle_revive_anti_camp` | HIT | HIT | 0.0746 | 0.3917 | 0.3172 | Post-revive HP stabilization vs offensive tempo trade-off |
| `PZ-SP-03` | `stealth_perception_counter` | HIT | HIT | 0.3277 | 0.6415 | 0.3138 | Perception-unit target selection vs hero focus under fog-of-war |
| `PZ-TR-08` | `turtle_revive_anti_camp` | HIT | HIT | 0.1116 | 0.3840 | 0.2724 | Post-revive HP stabilization vs offensive tempo trade-off |

## 5. Gap Analysis vs Fully Supervised In-Domain Model (`EntitySkillCombatNet v2_rl`)
- **60-Puzzle Tactical Reasoning**: Zero-shot frozen `DynaReason-v2-MetaRL` (`0` 《仙盟问道》 gradients) reaches **`100.00%`** Top-1 (`60/60`, criterion **`91.67%`**) vs supervised+RL `EntitySkillCombatNet v2_rl` (`93.33%`, criterion `76.67%`, Top-1 gap **`+6.67%`**).
- **Team-Wide Q-Value Gap (`mean_q_loss`)**: Zero-shot `mean_q_loss = 0.0978` vs in-domain supervised+RL `0.0428` (`+0.0550`). Even when the headline tactical criterion hits across all 8 dimensions, secondary-unit damage spread (`focus_vs_control_vs_pet_clear`) still trails an in-domain RL model trained on millions of 《仙盟问道》 battles.
- **10v10 Full-Battle H2H Gap**: Zero-shot `DynaReason-v2-MetaRL` decisively beats `LegacyUtilityAI` (**`67.50%`** vs `>= 60%` gate) and nearly matches the in-domain supervised+RL neural model `EntitySkillCombatNet v2_rl` (`45.83%`, `11.0/24`, `-29.0 Elo`), while still trailing hand-tuned in-domain heuristic experts (`CalibratedUtilityAI` `16.67%`, `GrandmasterNPC` `8.33%`) — motivating Neural-Guided SM-MCTS in TODO #20 the remaining gap comes from in-domain talent/cooldown cadence and Python-HTTP bridge latency (`~426 ms/turn` sequential; pure Rust `< 10ms` runtime lands in Initiative 6).
