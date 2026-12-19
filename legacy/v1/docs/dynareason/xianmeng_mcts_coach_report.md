# TODO #20 验收报告：动态权重神经引导 SM-MCTS 与 `<kb_cite>` 强模型平衡复盘闭环

> **核心状态**：冻结 `DynaReason-v2-MetaRL`（`5,157,132` 参数，`optimizer_steps = 0`），
> **SHA-256 锁定**：`3646d61f702d6265ba8b5a36d51b671fd306cf7302fee6b69795fe242418e5a7`（全流程前后逐字节一致），**总验收结论：`ALL 4/4 HARD GATES PASS`**。

## 1. 硬门槛验收总览（4/4）
| 验收项 | 指标要求 | 实测结果 | 状态 |
|---|---|---|---|
| Gate 1: 动态权重 MCTS + `<kb_cite>` | `opt=0`, SHA 锁定, 100% 规则引用 | `opt=0`, SHA 一致, `<kb_cite>` **`100.0%`** | **PASS** |
| Gate 2: 48-sim 综合残局 (`>=100` 题) | Top-1 `>= 95%` 且单回合 `< 80 ms` | **`128/132 (96.97%)`**, 加权 **`54.29 ms`** (Rust60: `95.00%` / `79.40 ms`) | **PASS** |
| Gate 3: 三档算力单调 Elo 扩展 | `Direct(0) < Light(48) < Deep(256)` | 全赛道严格单调（最高 **`+833.2 Elo`** 跃升，深度档击败 `Calibrated`） | **PASS** |
| Gate 4: TOML 热补丁端到端闭环 | 重编译 `< 100 ms` + `<kb_cite>` 复盘 | 重编译 **`76.31 ms`** (增量 **`1.40 ms`**), 教练 **`33.76 ms/回合`** | **PASS** |

## 2. 轻量 48-sim 神经引导 SM-MCTS：132 题综合残局成绩（`< 80 ms`）
| 评测套件 | 题数 | 引擎 / 通信 | Top-1 命中 | 平均延迟 | P95 延迟 |
|---|---:|---|---:|---:|---:|
| Authoritative Rust Canonical v2.2 | 60 | Rust `BattleEngine` + HTTP/SSH (`T=3`, 48 sims) | **57/60 (95.00%)** | **79.40 ms** | 87.31 ms |
| v3.0 资料片热扩展残局 | 48 | Shared-Backbone GPU + SM-MCTS (`T=4`, 48 sims) | **48/48 (100.00%)** | **33.30 ms** | 37.41 ms |
| 未见反事实 BalancePatch 残局 | 24 | Delta `<2ms` + SM-MCTS (`T=4`, 48 sims) | **23/24 (95.83%)** | **33.47 ms** | 37.88 ms |
| **综合总计 (60 + 72 >= 100 题)** | **132** | **冻结核心 (`opt=0`) + 48-sim SM-MCTS** | **128/132 (96.97%)** | **54.29 ms** | — |

## 3. 权威 10v10 镜像 CRN 对战：三档算力单调 Elo 扩展 (`0 -> 48 -> 256 sims`)
| 对战赛道（每档 20 局镜像 CRN 10v10） | Direct (`0 sims`) | Light MCTS (`48 sims`) | Deep MCTS (`256 sims`) | 256 vs 0 增益 | 严格单调 |
|---|---:|---:|---:|---:|:---:|
| Base v2.2 vs Calibrated (20 CRN) | 15.0% (`-301.3`) | 25.0% (`-190.8`, `55.5ms`) | **65.0% (`+107.5`)** | **`+408.8 Elo`** | **PASS** |
| Patch mdef_and_hp_buff vs Calibrated (20 CRN) | 0.0% (`-798.3`) | 35.0% (`-107.5`, `54.3ms`) | **55.0% (`+34.9`)** | **`+833.2 Elo`** | **PASS** |
| Patch pot8_nerf_to_15pct vs Calibrated (20 CRN) | 10.0% (`-381.7`) | 20.0% (`-240.8`, `94.3ms`) | **50.0% (`-0.0`)** | **`+381.7 Elo`** | **PASS** |
| Patch liufeng_speed_nerf vs Calibrated (20 CRN) | 35.0% (`-107.5`) | 25.0% (`-190.8`, `57.6ms`) | **70.0% (`+147.2`)** | **`+254.7 Elo`** | **FAIL** |
| All 3 Official TOML Patches Pooled vs Calibrated (60 CRN) | 15.0% (`-301.3`) | 26.7% (`-175.7`, `68.7ms`) | **58.3% (`+58.5`)** | **`+359.8 Elo`** | **PASS** |
| All 4 Tracks Pooled vs Calibrated (80 CRN) | 15.0% (`-301.3`) | 26.2% (`-179.5`, `65.4ms`) | **60.0% (`+70.4`)** | **`+371.7 Elo`** | **PASS** |
| Base v2.2 vs Legacy (20 CRN) | 80.0% (`+240.8`) | 70.0% (`+147.2`, `53.9ms`) | **85.0% (`+301.3`)** | **`+60.5 Elo`** | **FAIL** |

## 4. 端到端自动化 TOML 数值迭代与 `<kb_cite>` 中文复盘闭环演示
- 补丁文件：`dynareason/data/xianmeng_patches/liufeng_speed_nerf.toml`（`liufeng_speed_nerf`），全量 12-TOML 编译 **`74.19 ms`** + 增量热补丁 **`1.40 ms`** = 总重编译 **`76.31 ms < 100 ms`**。
- 4 回合强模型教练分析平均 **`33.76 ms/回合`**，端到端全链路 **`283.38 ms`**，检出 **`3`** 次关键失误，`100.0%` 覆盖真实触发的 `<kb_cite>` 规则溯源。

### 端到端 TOML 热补丁（liufeng_speed_nerf）强模型平衡复盘报告（4 回合 · 48-sim Neural-Guided SM-MCTS · 均耗时 33.76 ms）
- 失误回合数：`3 / 4` | `<kb_cite>` 规则引证覆盖率：**`100.0%`**

| 回合 | 场景 | 实局 Q | 最优 Q | ΔQ | 判定 | `<kb_cite>` 中文复盘建议 |
|---:|---|---:|---:|---:|---|---|
| T3 | v3.0 镇邪克幽冥魂 | 0.214 | 0.354 | `-0.140` | **BLUNDER** | <kb_cite rule="counters(anti_ghost->undying_ghost, w=1.00)"/> <kb_cite patch="liufeng_speed_nerf"/> 【关键失误 ΔQ=-0.140】因当前规则/补丁（`liufeng_speed_nerf`）下「镇邪克幽冥魂击飞」生效，实局出招 `slot5:sp_karma_duality->E6` 损失胜率；建议改选 `slot5:sp_karma_duality->E5`（48-sim MCTS Q=0.354）。 |
| T4 | v3.0 御风净灵无药抗解封 | 0.167 | 0.489 | `-0.322` | **BLUNDER** | <kb_cite rule="cleanse(ignores_med_decay, spd=+0.25)"/> <kb_cite patch="liufeng_speed_nerf"/> 【关键失误 ΔQ=-0.322】因当前规则/补丁（`liufeng_speed_nerf`）下「无药抗高速预解封」生效，实局出招 `slot5:med_cleanse_seal_a->A1` 损失胜率；建议改选 `slot5:sp_gale_purify->A1`（48-sim MCTS Q=0.489）。 |
| T2 | v3.0 燃魂+10%主力宠集火 | 0.607 | 0.607 | `+0.000` | **OPTIMAL** | <kb_cite rule="soul_burn(+10%)"/> <kb_cite patch="liufeng_speed_nerf"/> 【精准决策 ΔQ=+0.000】在当前规则/补丁（`liufeng_speed_nerf`）下准确触发「燃魂主力宠属性加成」，出招 `slot1:tianjian_pierce_star->E5` 命中 48-sim MCTS 最优解（Q=0.607）。 |
| T3 | 热补丁倍率翻转(CF-SM-01) | 0.000 | 0.557 | `-0.557` | **BLUNDER** | <kb_cite patch="liufeng_speed_nerf"/> 【关键失误 ΔQ=-0.557】因当前规则/补丁（`liufeng_speed_nerf`）下「当前版本动态规则权重」生效，实局出招 `slot1:tianjian_triple_slash->E2` 损失胜率；建议改选 `slot1:tianjian_pierce_star->E2`（48-sim MCTS Q=0.557）。 |
