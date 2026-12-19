# DynaReason 全阶段实测基准汇总（M0 → M6 / Init 1–6）

> **数据溯源纪律**：本文档中每一项数值均直接提取自本仓库已落盘的真实运行 JSON 制品（附 SHA-256 指纹与路径），**零虚构、零估算指标**。所有部署/迁移评测均满足 `optimizer_steps == 0` 与 `core_sha256` 逐字节不变。

---

## 1. 核心制品指纹索引（Artifact & JSON SHA-256 Registry）

| 阶段 | 证据 JSON 路径 | JSON SHA-256 (前 16 位) | 核心参数 SHA-256 (前 16 位) |
|---|---|---|---|
| M1 多 Seed 基线 | `ontology_memory_demo/artifacts/m1_formal_multiseed.json` | `22105ec109bac01f` | `23ca37228cc388d7` (seed 1234) |
| M2 规模压测 | `ontology_memory_demo/artifacts/m2_scaling_results.json` | `119019018e5260e5` | `23ca37228cc388d7` |
| Init 2 编译器消融 | `dynareason/compiler/ablation_results.json` | `90a1abc4a7f2faf6` | source `74ee193e8fddab04` |
| Init 3 M3 推理底座 | `dynareason/m3_synth/m3_results.json` | `7ef416890f8b6187` | `b0127f2358557bee` (3.007M) |
| Init 4 元损失消融 | `dynareason/meta_combat/meta_loss_ablation.json` | `8cfe0b477f9e5131` | `43139d8552f364f0` vs `a3048a20e036a75b` |
| Init 4 v1 课程元训练 | `dynareason/meta_combat/meta_v1_results.json` | `d9809edac12881b4` | `ed02a5150ea35997` (5.157M) |
| Init 4 v2 Meta-RL | `dynareason/meta_combat/meta_v2_rl_results.json` | `222473997ba503af` | **`3646d61f702d6265`** (5.157M 旗舰核心) |
| Init 5 仙盟 v2.2 零样本 | `dynareason/xianmeng/v22_zeroshot_results.json` | `b68e2fe4378e670b` | `3646d61f702d6265` (`opt=0`) |
| Init 5 仙盟 v3.0 热扩展 | `dynareason/xianmeng/v30_hot_expansion_results.json` | `b6f972cc445bef3b` | `3646d61f702d6265` (`opt=0`) |
| Init 5 补丁反事实翻转 | `dynareason/xianmeng/cf_patches_results.json` | `d459d1653b3e9c8a` | `3646d61f702d6265` (`opt=0`) |
| Init 5 SM-MCTS & 教练 | `dynareason/xianmeng/mcts_coach_results.json` | `23fa0f55c44d5cde` | `3646d61f702d6265` (`opt=0`) |
| Init 6 量化双产物契约 | `dynareason/export/quant_contract_results.json` | 见文件内 `artifact_sha256` | `3646d61f702d6265` (`opt=0`) |
| Init 6 Rust 引擎对齐 | `dynareason/export/rust_parity_bench_results.json` | `290c7f2ee835663f` | `3646d61f702d6265` (`opt=0`) |
| Init 6 千人 Agent 集成 | `dynareason/export/game_ai_1000agent_bench.json` | `d41c0c54ffee230e` | `3646d61f702d6265` (`opt=0`) |
| Init 6 第二领域迁移 | `dynareason/cross_domain/snake_transfer_results.json` | 见实时复现输出 | `3646d61f702d6265` (`opt=0`) |
| Init 6 一键全离线复现 | `dynareason/export/reproduce_all_results.json` | 见实时复现输出 | `b0127f23` + `3646d61f` (`4/4 PASS`) |

---

## 2. M1 / M2 外挂记忆研究基线与规模扩展

- **M1 4-Seed 正式验收**（`m1_formal_multiseed.json`，seeds `1234/1235/1236/1237`）：
  4/4 seeds 全部门禁通过；Fixed/Fresh 完整答案准确率均为 **`1.0000`**，Fresh 反事实遵循率 **`1.0000`**，单次局部编辑中位延迟 **`0.849 ~ 1.405 ms`**，128 条关系审计零塌缩。
- **M2 N=64 → 4096 版本化编辑压测**（`m2_scaling_results.json`，`optimizer_steps == 0`）：

| 实体数 N | 事实数 | 全量构建 (ms) | 增量插入 (ms) | 增量更新 (ms) | 增量删除 (ms) | 快照回滚 (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 512 | 30.84 | 20.04 | 19.72 | 19.83 | 23.20 |
| 256 | 2,048 | 69.81 | 40.28 | 41.61 | 40.00 | 49.49 |
| 1,024 | 8,192 | 246.18 | 120.69 | 121.00 | 121.59 | 159.06 |
| 4,096 | 32,768 | 1,020.97 | 497.76 | 595.72 | 468.22 | 767.31 |

---

## 3. Init 2 · 编译器架构 3-Seed × 4-Variant 受控消融

来源：`dynareason/compiler/ablation_results.json`（3 seeds `101/202/303` × 1,800 steps，硬件 `V100-32GB`）。

| 变体 | 综合准确率 | 最差任务均值 | 反事实翻转 | 无关漂移 | 推理 P99 (ms) | v3.0 冷编 (ms) | v3.0 1卡热编 (ms) | 动态权重 (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `V0-KV` (被动 KV) | 77.57% ± 9.12% | 43.62% | 90.62% | 0.91% | 4.869 | 77.56 | 1.000 | 1,686.0 |
| `V1-DynFFN` | 93.49% ± 0.30% | 84.77% | 99.70% | 0.00% | 4.512 | 71.91 | 1.004 | 1,692.6 |
| `V2-HyperOp` | 47.62% ± 0.09% | 22.79% | 80.02% | 1.56% | 4.561 | 27.57 | 0.851 | 607.9 |
| **`V3-Hybrid` (锁定)** | **95.74% ± 0.47%** | **91.93%** | **99.28%** | **0.26%** | **5.792** | **98.66** | **1.805** | **2,300.5** |

---

## 4. Init 3 & Init 4 · M3 合成推理底座与程序化博弈元训练

### 4.1 M3 合成多步推理预训练（`m3_results.json`，`3.007M` 参数，`b0127f23...`）
- **7/7 硬门禁全过**：总体 **`98.10%`** | 最差原语 `conditional_resource` **`95.00%`** | `multihop_counter` `99.60%` | `composite_multihop` `99.40%` | `numeric_lethal` `98.40%` | 反事实翻转 **`100.00%`** | 无关漂移 **`0.00%`**（`KL = 0.0`）。
- **测试时计算缩放（4–6 跳复合链）**：`T=2: 31.2%` → `T=4: 51.4%` → **`T=8: 99.4%`**（严格单调）。

### 4.2 元训练反事实损失消融与 `DynaReason-v2-MetaRL` 晋级
- **反事实损失消融**（`meta_loss_ablation.json`，900 steps）：`sft_only` 仅 `34.42%` 条件翻转（Base Top-1 `53.75%`）；加入 `paired_cf_mech` 跃升至 **`65.43%`**（**`+31.01%`**，Base Top-1 `67.25%`，无关漂移 `0.00%`）。
- **三阶段课程元训练 → Meta-RL 自博弈**（`meta_v1_results.json` → `meta_v2_rl_results.json`，`5.157M` 参数，**`3646d61f702d6265`**）：
  - 未见 10v10 H2H 对战 `v2 vs v1`：**`65.0%` 胜率（37W/19L/4D，+107.5 Elo）**；
  - 未见 10v10 深度缩放：`T=2` `74.25%` → `T=4` `89.00%` → `T=6` `92.25%` → **`T=8` `94.25%`**（CF 条件翻转 **`94.43%`**，无关漂移 **`0.0000`**）。

---

## 5. Init 5 · 《仙盟斩道》旗舰落地验证（全流程 `opt=0`、`3646d61f` 锁定）

| 验证任务 | 实测核心指标 | 静态基线 / 对比参照 | 编译 / 热更开销 |
|---|---|---|---|
| **v2.2 零样本迁移** (`v22_zeroshot_results.json`) | 60 残局 Top-1 **`100.0% (60/60)`**（Criterion `91.67%`）；10v10 CRN 对 Legacy **`67.5% (+127 Elo)`** | `EntitySkillCombatNet v2_rl` (域内 SL+RL) 60 残局 `93.33%` (56/60) | `9.081 ms` (`117.16 KB`, 116 卡) |
| **v2.2 → v3.0 大版本零训练热扩展** (`v30_hot_expansion_results.json`) | 48 题 v3.0 新机制残局 **`97.92% (47/48)`**（7/8 维度 `100%`，`dongxu_anti_stealth` `5/6`） | 未热更旧 v2.2 权重仅 **`12.50% (6/48)`**（`+85.42%` 零训练跃升） | 全量 12-TOML **`52.992 ms`** (`208.01 KB`, 202 卡 / 28 边) |
| **策划数值/机制补丁即时翻转** (`cf_patches_results.json`) | 24 决定性补丁翻转 **`95.83% (23/24)`**；10 无关补丁漂移 **`0.00%` (`max_logit_diff = 0.0`)** | 未重训静态模型 `0.0%`；`XianArena` 4 补丁零样本天花板 `64.07%`（40 步微调 `44.12% @ 9.34s`） | 增量热编均值 **`1.122 ms`** (`P95 = 1.533 ms`) |
| **Neural-Guided SM-MCTS & `<kb_cite>` 教练** (`mcts_coach_results.json`) | 132 复合残局 **`96.97% (128/132)` @ `54.29 ms`**（v3.0 `48/48 = 100%`）；4 赛道 80 场 CRN 对 Calibrated 三档单调 **`+371.7 Elo`** | 原始 1-Ply 零样本全盘 CRN `-301.3 Elo` → 48-sim `-179.5` → 256-sim **`+70.4 Elo`** | 端到端 TOML 修改→复盘教练闭环 **`76.312 ms`**（`<kb_cite>` 覆盖 `100%`） |

---

## 6. Init 6 · 量化双产物、纯 Rust 运行时、千人并发与跨领域迁移

### 6.1 双产物量化与纯 Rust 数值对齐（`quant_contract_results.json` & `rust_parity_bench_results.json`）

| 精度模式 | 底座体积 (MB) | 72 题 Top-1 保持 | PyTorch↔Rust Max Logit Err (`real_v30`) | Policy KL | 10v10 CPU P99 (ms) |
|---|---:|---:|---:|---:|---:|
| FP32 | 20.63 | 97.22% (基准) | `1.2e-6` (`< 1e-4`) | `0.00e+00` | — |
| **FP16 (推荐)** | **10.36** | **97.22% (`Δ0.00%`)** | **`7.0e-4`** (`ref: 1.68e-3 < 2e-3`) | **`1.1e-7`** | **`8.758`** (`< 10 ms`, `candle 0.11`) |
| **INT8-PerChannel** | **5.30** (`lean: 3.85`) | **97.22% (`Δ0.00%`)** | `1.57e-2` | **`3.36e-5`** (`< 0.01`) | — |

- `.dkw` / `.dkwp` 体积：`xianmeng_v22.dkw` `305.25 KB`、`xianmeng_v30.dkw` `433.39 KB`、稀疏技能补丁 `CF-SM-01` **`4.19 KB`**、规则边补丁 `CF-RC-01` **`9.20 KB`**。
- `nvllm-dynareason` 100 次并发热更 + 回滚压测：**0 错误、0 非法/NaN 动作**。

### 6.2 `crates/game-ai` 生产集成与千人 Agent 热更压测（`game_ai_1000agent_bench.json`）
- **单回合 5v5 FP16 CPU（运行时 AVX2+FMA + `hd.cref.w1` 代数分解）**：`min = 3.510 ms` / **`P50 = 3.805 ms`** / `P95 = 4.409 ms`（较未向量化标量实现提速 **46.6×**）。
- **千人并发生态压测**：`1,000 / 1,000` 在线 WS Agent（0 掉线）、1,000 帮战 Agent（600 队回合 / `2.177 s`）、**`P50 = 6.266 ms` / `P95 = 11.124 ms` / `P99 = 12.644 ms < 15.0 ms`**、`0` 非法指令、`0` 战斗错误、`v2.2→v3.0` 热换 **`5.124 ms`**、`v3.0→CF-SM-01` 稀疏补丁 **`0.639 ms`**（战局下回合 logit 偏移 **`0.6244`**）、损坏/错配包 **`2/2` 拦截**、`O(1)` 回滚 **`< 1 µs`**；`wasm32` 客户端严格 **0 ML 依赖 / 0 warnings**。

### 6.3 第二领域零训练迁移验证：`Dynamic-Rule Snake-Arena`（`snake_transfer_results.json`）
在**零改动冻结底座（`3646d61f...`, `opt=0`）**与零词表交集下，从 `snake_arena_kb.toml` 编译动态权重执行 26 个跨领域测试场景：
- **克制边翻转**（`sonar_pulse ↔ ember_burst` vs `cloaked_scale`）：**`6/6 (100.0%)`**（热编 `2.14 ms`）
- **数值平衡热补丁**（`coil_bite ↔ venom_spit` 威力/费用互换）：**`6/6 (100.0%)`**（热编 `2.10 ms`）
- **未见新卡热插拔**（运行时热追加 `drill_fang` 破盾 `crystal_carapace`）：**`4/4 (100.0%)`**（热编 `2.21 ms`）
- **免疫规则翻转**（`iron_shell immune_to blunt_strike ↔ acid_burn`）：**`4/4 (100.0%)`**（热编 `2.18 ms`）
- **无关规则零漂移验证**（修改未使用卡片与无关边）：**`0/6 (0.0%)` 漂移，`max_abs_logit_diff = 0.00000000`**
- **总计**：决定性翻转 **`20/20 (100.0%)`** + `.dkw` 双产物字节级校验通过；全离线一键脚本 `bash scripts/reproduce_dynareason.sh` **`46.19 s` 4/4 阶段全绿**（`reproduce_all_results.json`）。
