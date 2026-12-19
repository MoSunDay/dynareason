# 《仙盟问道》v2.2 → v3.0 大版本「零训练热扩展」极限压测报告（TODO #18）

- **Source SHA256**: `09d4ddc72ae722f83507729928ed95c0c9331b1ca4f7effa5e3b7e7ab1433243`
- **Frozen Core (`DynaReason-v2-MetaRL`)**: `5157132` params (`5.157M <= 8M`), `SHA256=3646d61f702d6265`, **`optimizer_steps == 0`**
- **Expansion Delta**: `v2.2` (`647` records, `116` cards, `5` edges, `burn=0%`) → `v3.0` (`1686` records, `202` cards, `28` edges, `burn=+10%`, 32 pets / 86 pet skills / 9-skill fusion / 甲乙丙丁戊).
- **Puzzle Suite**: `benchmarks/xianmeng_v30_puzzles/manifest.json` (`48` deterministic PartialObs puzzles across 8 v3.0 dimensions).

## 1. Hard Acceptance Gates (`optimizer_steps == 0`)

| Gate | Measured | Threshold | Status |
|---|---:|---|---|
| Zero-Gradient & Frozen SHA Lock | `opt=0`, SHA `3646d61f702d` unchanged | exact | PASS |
| v3.0 Raw 12-TOML → `kb_weights_v30` Compile | **52.99 ms** (`TOML 25.24 + Ext 12.41 + H_φ 15.15`; JSON swap `15.65 ms`, `208.01 KB`) | `< 80.0 ms` | PASS |
| v3.0 48-Puzzle Zero-Shot Accuracy | **97.92%** (`47/48`, Hot-Swap Gain **`+85.42%`** vs stale v2.2) | `>= 85.0%` | PASS |
| All 4 Core Counter Chains (断生/镇邪/洞虚/潜袭) | min = **83.3%** (断生 100.0% / 镇邪 100.0% / 洞虚 83.3% / 潜袭 100.0%) | each `>= 80.0%` | PASS |

## 2. Per-Dimension Causal Hot-Swap Matrix (Stale `kb_weights_v22` vs Hot-Swapped `kb_weights_v30`)

| v3.0 Tactical Dimension | Core Chain | Count | Stale `kb_weights_v22` | Hot-Swapped `kb_weights_v30` | Instant Zero-Train Gain |
|---|---|---:|---:|---:|---:|
| 洞虚反隐击杀遁形宠 (`dongxu_anti_stealth`) | CORE | 6 | 50.0% (3/6) | **83.3%** (5/6) | **`+33.3%`** |
| 断生克保命/金莲续命 (`duansheng_anti_revive`) | CORE | 6 | 0.0% (0/6) | **100.0%** (6/6) | **`+100.0%`** |
| 九尾灵焰低血/隐身增伤守尸 (`jiuwei_corpse_camp`) | Special/Sys | 6 | 0.0% (0/6) | **100.0%** (6/6) | **`+100.0%`** |
| 潜袭克棘返/反震博弈 (`qianxi_anti_thorns`) | CORE | 6 | 33.3% (2/6) | **100.0%** (6/6) | **`+66.7%`** |
| 燃魂+10%主力宠集火/保护 (`soul_burn_priority`) | Special/Sys | 6 | 16.7% (1/6) | **100.0%** (6/6) | **`+83.3%`** |
| 玄甲誓守挡刀减伤博弈 (`xuanjia_oath_guard`) | Special/Sys | 6 | 0.0% (0/6) | **100.0%** (6/6) | **`+100.0%`** |
| 御风净灵无药抗极速解封 (`yufeng_zero_med_cleanse`) | Special/Sys | 6 | 0.0% (0/6) | **100.0%** (6/6) | **`+100.0%`** |
| 镇邪克幽冥魂击飞 (`zhenxie_ghost_banish`) | CORE | 6 | 0.0% (0/6) | **100.0%** (6/6) | **`+100.0%`** |
| **TOTAL (48 v3.0 Puzzles)** | — | **48** | **12.50%** (6/48) | **97.92%** (47/48) | **`+85.42%`** |

## 3. Zero Backward Regression Check (Authoritative Rust `xianarena` 60 Canonical v2.2 Puzzles under Live Hot-Swapped `kb_weights_v30`)
- Live `POST /hot_swap` (`xianmeng_kb_v22.json` → `xianmeng_kb_v30.json`): **`22.912 ms`**, `1,686` active records → `202` cards (`208.01 KB`), `core_sha256` unchanged (`optimizer_steps == 0`).
- Authoritative Rust `xianarena` 60 Canonical v2.2 Puzzles under `kb_weights_v30`: **Top-1 = `100.00%` (`60/60`)**, Criterion = `91.67%`, `mean_q_loss = 0.0992` (**0.00% backward regression** vs v2.2 `100.00%`).

## 4. Engineering & Combat Comparison: Static In-Domain Model vs DynaReason Hot-Expansion

| Dimension | Static `EntitySkillCombatNet` (`catalog.rs`) | Frozen `DynaReason-v2-MetaRL` + `kb_weights_v30` |
|---|---|---|
| Encodable v3.0 Pet Archetypes | `5 / 32` (`27` new species OOV) | **`32 / 32` (100% via open-vocab symbol hashing)** |
| Encodable v3.0 New Pet Skills | `0 / 86` (OOV, requires catalog/tokenizer rewrite) | **`86 / 86` (100% compiled in `52.99 ms`)** |
| New v3.0 Counter Edges (断生/镇邪/洞虚/潜袭) | `0 / 16` (cannot represent relational edges) | **`16 / 16` (`min-AND` DynFFN exact match)** |
| Soul-Burn `+10%` Global Rule Shift | Hardcoded `0%`, requires new rollout & RL retrain | **Instant HyperLoRA + `burn_bonus=+10%` (`100%` 6/6)** |
| Deployment Turnaround for v3.0 Ship | Hours–Days (schema rewrite + millions of transitions + RL) | **`52.99 ms` raw TOML compile / `15.65 ms` live `/hot_swap` (`opt=0`)** |
| v3.0 48-Puzzle Zero-Shot Accuracy | Stale v2.2 baseline `12.50%` (`6/48`) | **`97.92%` (`47/48`, `+85.42%` instant gain)** |

## 5. Remaining Failure Attribution (`1` misses on v3.0 48-puzzle suite)
- `V30-DX-02` (`dongxu_anti_stealth`): picked `sp_soul_siphon_strike -> slot 6` vs expected `{'actor_slot': 5, 'expected_target_slots': [5], 'expected_cards': ['sp_soul_siphon_strike', 'core:basic_attack']}` — hybrid rage-drain + attack card (`sp_soul_siphon_strike`) prioritized enemy hero rage-drain over stealth counter.
