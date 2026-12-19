# DynaReason 一期全链路迭代复盘与「8 大失效模式 / 工程红线」上线检查表

> **文档定位**：本文件为 `pg-01M9JSYT7BSS4FS9RSP62FPD9E`（Init 01–06，24/24 TODO 全部收官）的正式迭代复盘与可勾选上线门禁清单。所有指标与 SHA-256 均直接核验自仓库落盘 JSON 制品（零虚构、零估算），供后续演进 `DynaReason-v3` 或迁移至任何新业务/新模型时逐条验收。

---

## 1. 一期全链路迭代总览与核心指纹基线

- **旗舰冻结底座**：`DynaReason-v2-MetaRL`（`5,157,132` 参数，`arch_version = dynareason-v2-metarl-small-v1`）
- **核心参数 SHA-256**：`3646d61f702d6265ba8b5a36d51b671fd306cf7302fee6b69795fe242418e5a7`（部署/热更/跨领域全链路 `optimizer_steps == 0`）
- **端到端离线复现验证**：`bash scripts/reproduce_dynareason.sh`（证据 `dynareason/export/reproduce_all_results.json`，SHA-256 `74f66973569e9fc7`，4/4 阶段全绿）

| 迭代阶段 | 核心里程碑 | 关键证据 JSON（SHA-256 前 16 位） | 核心实测结果 |
|---|---|---|---|
| Init 01 · 基线与红线 | M1 4-seed 防塌缩 + M2 版本化 + 12-TOML 抽取 + 5 门禁 Harness | `m1_formal_multiseed.json` (`22105ec109bac01f`)<br>`m2_scaling_results.json` (`119019018e5260e5`) | 4/4 seed 1.0000 零塌缩；10k 规则 0 字节重放误差；5 类故障注入 100% 拦截 |
| Init 02 · 编译器锁定 | 3-seed × 4-variant 消融锁定 `V3-Hybrid` + Tier-2 4KB 快权重 | `ablation_results.json` (`90a1abc4a7f2faf6`) | `V3-Hybrid` 综合 95.74% / 最差 91.93% / CF 99.28% / 1 卡热编 1.805 ms；Tier-2 迷雾 +58.50% |
| Init 03 · 合成底座 | 3.007M 循环底座 M3 7/7 门禁 + `<kb_cite>` 因果审计 | `m3_results.json` (`7ef416890f8b6187`) | 总体 98.10% / 最差 95.00% / CF 100% / 漂移 0.00% / `T=2→4→8` 31.2%→51.4%→99.4%；因果忠实度 91.0% vs 安慰剂 0.0% |
| Init 04 · 防记忆元训练 | 程序化 0 交集世界 + Paired CF 损失 + 课程训练 + 双门禁 Meta-RL | `meta_loss_ablation.json` (`8cfe0b477f9e5131`)<br>`meta_v1_results.json` (`d9809edac12881b4`)<br>`meta_v2_rl_results.json` (`222473997ba503af`) | Paired CF 增益 +31.01%；v2 vs v1 未见 10v10 H2H 65.0% (+107.5 Elo)，Top-1 94.25%，CF 94.43%，漂移 0.0000 |
| Init 05 · 旗舰验证 | 《仙盟斩道》v2.2 零样本 + v3.0 热扩展 + 24 补丁 + SM-MCTS 教练 | `v22_zeroshot_results.json` (`b68e2fe4378e670b`)<br>`v30_hot_expansion_results.json` (`b6f972cc445bef3b`)<br>`cf_patches_results.json` (`d459d1653b3e9c8a`)<br>`mcts_coach_results.json` (`23fa0f55c44d5cde`) | v2.2 残局 100%；v3.0 52.99ms 热编 12.5%→97.92%；补丁 1.12ms 翻转 95.83%/漂移 0.00%；SM-MCTS 4 赛道 +371.7 Elo |
| Init 06 · 生产与迁移 | FP16/INT8 双产物契约 + `nvllm-dynareason` + 千人热更 + `Snake-Arena` | `quant_contract_results.json` (`e863bd36e4616946`)<br>`rust_parity_bench_results.json` (`290c7f2ee835663f`)<br>`game_ai_1000agent_bench.json` (`d41c0c54ffee230e`)<br>`snake_transfer_results.json` (`4852e67946f06536`) | FP16 10.36MB / INT8 5.30MB；10v10 CPU P99 8.758ms；千人并发 P99 12.644ms 0 非法；Snake-Arena 20/20 (100%) 迁移 |

---

## 2. 经实验证伪与锁定的 8 项核心架构决策复盘

| # | 架构议题 | 被证伪的直觉/基线方案 | 最终锁定方案与实证收益 | 证据锚点 |
|---|---|---|---|---|
| D1 | 动态权重结构选型 | `V0-KV` 被动注意力（77.57%，多跳 46.09%，σ=9.12%）或 `V2-HyperOp` 纯低秩无查表（塌缩至 47.62%） | **`V3-Hybrid`（精确 `min-AND DynFFN` + `HyperLoRA` + `SkillOp`）**：最少参数达 95.74% 均值、91.93% 最差任务、99.28% CF 翻转、0.0000 漂移 | `ablation_results.json` (`90a1abc4a7f2faf6`) |
| D2 | 元训练防记忆目标 | 纯监督蒸馏 `SFT-Only`（假外挂真记忆：条件 CF 翻转仅 34.42%，药抗仅 11.76%） | **四元联合损失（Paired CF Policy-Flip + Disjoint Zero-Drift + Mechanics Distill + 最差族加权）**：CF 翻转 **+31.01%**，无关漂移 **0.00%** | `meta_loss_ablation.json` (`8cfe0b477f9e5131`) |
| D3 | 球面符号关系覆盖 | M1-v1 8-way 训练在 fresh 世界留有盲锥（10k 球面压测 110/10000 失败） | **64-way 全向对称对比 `relation_isotropy_loss` + 最差关系槽门禁**：4/4 seed 全部 1.0000，40k 随机世界通过率 99.9775% | `m1_formal_multiseed.json` (`22105ec109bac01f`) |
| D4 | 循环推理中间态存储 | 单槽位工作记忆在多跳+单跳混训中覆写并诱发 2-hop 路由鞍点 | **多槽位正交工作记忆（`M=8..16`）+ 每步门控 Input Injection**：3/3 seed 彻底消除鞍点，`T=1..12` 0 NaN/0 梯度爆炸 | `ablation_results.json` (`90a1abc4a7f2faf6`) |
| D5 | 在线 RL 防遗忘策略 | 直接自博弈 PPO 易牺牲外挂读取能力退化回静态先验 | **Frozen-KB-Randomization + 动态 KL 锚点 + 交织 CF 批 + 双门禁晋级（Elo↑ 且 `ΔCF >= -1%`）**：H2H 65.0% (+107.5 Elo) 且 CF 反升 +0.50% | `meta_v2_rl_results.json` (`222473997ba503af`) |
| D6 | 1-Ply 长视界天花板 | 纯 1-Ply 零样本单步翻转 95.83%，但在 10v10 多回合防战/控药 CRN 胜率仅 42.19% | **Neural-Guided SM-MCTS + 动态权重先验/估值**：4 赛道 80 场 CRN 三档单调 **+371.7 Elo** 正面击败 `CalibratedUtilityAI` | `cf_patches_results.json` (`d459d1653b3e9c8a`)<br>`mcts_coach_results.json` (`23fa0f55c44d5cde`) |
| D7 | 量化精度按场景选型 | 盲目全局 INT8 忽略绝对 logit 误差（`max_logit_err = 0.2451`） | **纯策略排序/轻量部署用 `INT8`（5.30MB / lean 3.85MB，KL 3.36e-5）；MCTS / Q 标度融合优先 `FP16`（10.36MB，err 7.0e-4）** | `quant_contract_results.json` (`e863bd36e4616946`)<br>`rust_parity_bench_results.json` (`290c7f2ee835663f`) |
| D8 | 纯 Rust CPU 生产内核 | 编译期 `#[cfg(target_feature="avx2")]` + `mul_add` 回落 `fmaf@PLT`（5v5 177.46ms）及链式 `rollback_parent` 内存滞留 | **`is_x86_feature_detected!` 运行时 AVX2+FMA + `hd.cref.w1` 精确代数分解 + 16-snapshot 有界回滚环**：延迟降至 **3.805ms（46.6×）**，回滚 `<1µs` | `game_ai_1000agent_bench.json` (`d41c0c54ffee230e`) |

---

## 3. 「8 大失效模式 / 工程红线」上线前必检清单（Checklist）

任何新底座发布、新领域 `.dkw` 上线或大版本迭代，**必须逐项勾选全部 8 条红线（缺一即 fail-closed 拦截）**：

### 红线 1 · 零梯度与核心指纹锁定（对应核心不变量）
- [ ] 部署、冷编译、增量热补丁、回滚与推理全流程严格满足 `optimizer_steps == 0` 且 `core_sha256` 逐字节不变。
- [ ] 双产物 `.dkw` / `.dkwp` 强制校验 `compatible_core_sha256`、`arch_version` 与 `base_kb_sha256`，损坏或错配 100% 拦截。
- **硬阈值**：1-bit 篡改拦截率 `100%`；`optimizer_steps == 0`。
- **检验命令**：
  ```bash
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.tests_eval_harness
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.export.tests_dkw_contract
  ```
- **一期证据**：`dynareason/export/quant_contract_results.json` (`e863bd36e4616946`)、`dynareason/xianmeng/v22_zeroshot_results.json` (`b68e2fe4378e670b`)。

### 红线 2 · 零词表泄漏与球面碰撞审计（对应 FM-1）
- [ ] 模型无任何可学习实体/技能/标签 Embedding 表；所有符号走确定性 `BLAKE2b -> S^23` 单位球面投影；候选动作走动态 Pointer（可变 `catalog_size` / 实体数零改形状）。
- [ ] 元训练程序化规则世界与目标真实业务 KB 符号交集严格为 `0`。
- [ ] 发布 `.dkw` 前执行标签两两余弦相似度扫描（规划在 TODO #27 固化为自动化门禁），消除有限维近共线碰撞。
- **硬阈值**：训练/业务符号交集 `= 0`；标签碰撞 `max_{i != j} <t_i, t_j> < 0.75`；同源 KB 二次抽取字节 SHA-256 误差 `= 0`。
- **检验命令**：
  ```bash
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.core.tests_encoder_heads
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.meta_combat.tests_meta_combat
  ```
- **一期证据**：`ontology_memory_demo/artifacts/m1_formal_multiseed.json` (`22105ec109bac01f`)、`dynareason/cross_domain/snake_transfer_results.json` (`4852e67946f06536`)。

### 红线 3 · 必保 `V3-Hybrid` 与 `min-AND DynFFN` 离散寻址（对应 FM-2）
- [ ] 严禁省去精确 `min-AND` 稀疏 `DynFFN`（不得退化为纯被动 KV 或无查表 HyperLoRA）。
- [ ] 增量补丁编译（`.dkwp` / `apply_overlay`）与全量冷编译产出张量逐位/近逐位等价，杜绝陈旧缓存投毒。
- **硬阈值**：增量 vs 冷编译 `max_abs_err < 1e-6`；1-卡热编译 `< 5 ms`；单步推理 `O(K)` 恒定。
- **检验命令**：
  ```bash
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.compiler.tests_ffn_weights
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.compiler.tests_hyper_ops
  ```
- **一期证据**：`dynareason/compiler/ablation_results.json` (`90a1abc4a7f2faf6`，`V3-Hybrid` 95.74% vs `V2-HyperOp` 47.62% / `V0-KV` 77.57%)。

### 红线 4 · 成对反事实翻转 + 无关规则零漂移门禁（对应 FM-3）
- [ ] 任何新底座训练/RL 对齐均强制启用 **Paired Counterfactual Policy-Flip + Disjoint Invariance** 损失，拒绝纯 SFT。
- [ ] 任何新领域 `.dkw` 上线前均需通过决定性反事实翻转集与支撑集无关扰动集双验收。
- **硬阈值**：决定性反事实翻转遵从率 `>= 92%`（RL 晋级 `ΔCF >= -1%`）；无关规则预测翻转率 `< 0.5%`（`min-AND` 目标 `0.00%`，`max_logit_diff = 0.0`）。
- **检验命令**：
  ```bash
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.meta_combat.tests_meta_losses
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.xianmeng.tests_cf_patches
  ```
- **一期证据**：`dynareason/meta_combat/meta_loss_ablation.json` (`8cfe0b477f9e5131`)、`dynareason/xianmeng/cf_patches_results.json` (`d459d1653b3e9c8a`，95.83% 翻转 / 0.00% 漂移)。

### 红线 5 · 最差尾部门禁与计算深度 `T` 单调缩放（对应 FM-4）
- [ ] 评测报告严禁仅报均值，必须按「原语/规则族/跳数/机制链」四维展开并校验**最差单桶准确率**。
- [ ] 同一冻结 SHA 下必须验证测试时计算深度 `T=2 → 4 → 8` 严格单调提升；按线上场景分级路由 `T`（实时千人并发 `T=2`，残局/高难/复盘 `T=4..8`）。
- **硬阈值**：合成 M3 最差原语 `>= 95%`；业务核心机制链单项 `>= 80%`；`Acc(T=8) > Acc(T=4) > Acc(T=2)`。
- **检验命令**：
  ```bash
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.core.tests_looped_backbone
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.m3_synth.tests_m3
  ```
- **一期证据**：`dynareason/m3_synth/m3_results.json` (`7ef416890f8b6187`，4–6 跳 31.2%→51.4%→99.4%)、`dynareason/xianmeng/v30_hot_expansion_results.json` (`b6f972cc445bef3b`，四大克制链均 `>= 83.3%`)。

### 红线 6 · 长视界搜索补齐与速度序浅搜索护栏（对应 FM-5 / FM-6）
- [ ] 涉及多回合经济博弈、控药/资源续航或长局对抗时，必须将冻结动态权重接入 **Neural-Guided SM-MCTS**（不可把 1-Ply 零样本单步胜率等同于长局战力）。
- [ ] 涉及**行动速度序/优先级跳变**的平衡补丁，复盘或天梯搜索不得停留在浅模拟预算（48-sim 曾出现回撤），须采用 `>= 128–256 sims` 或更高 `T`。
- **硬阈值**：48-sim 综合残局 `>= 95%` 且 `< 80 ms`；深度档（256-sim）多赛道汇总单调超越浅档与纯先验。
- **检验命令**：
  ```bash
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.xianmeng.tests_mcts_coach
  ```
- **一期证据**：`dynareason/xianmeng/mcts_coach_results.json` (`23fa0f55c44d5cde`，132 题 96.97%@54.29ms，4 赛道 +371.7 Elo)。

### 红线 7 · 可解释轨迹因果忠实度与量化标度选型（对应 FM-7）
- [ ] 若开启 `<kb_cite>` 解释/复盘教练，必须走闭集微语法 + 活跃槽位 Pointer（屏蔽墓碑记录，0 幻觉），并通过**动态权重槽遮蔽干预 + 安慰剂对照**审计因果忠实度。
- [ ] 量化选型按场景落锁：纯 Softmax/排序选 `INT8-PerChannel`（5.30MB）；MCTS/Q-value 标度敏感场景强制选 **`FP16`**（10.36MB）。
- **硬阈值**：语法合法 `100%`、幻觉 `= 0`、因果忠实度 `>= 85%`（安慰剂 `~ 0%`）；FP16 `max_logit_err < 2e-3`、INT8 策略 `KL < 0.01`、权威胜率退化 `< 0.5%`。
- **检验命令**：
  ```bash
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.core.tests_trace_head
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.export.tests_dkw_contract
  ```
- **一期证据**：`dynareason/export/quant_contract_results.json` (`e863bd36e4616946`)、`dynareason/export/rust_parity_bench_results.json` (`290c7f2ee835663f`)。

### 红线 8 · 纯 Rust 生产部署、代码纪律与客户端隔离（对应 FM-8）
- [ ] Python 侧严格纯函数式（`0 class`）、新增文件 `<= 400` 行 / 迭代文件 `<= 800` 行；Tier-2 快权重（~4KB）对局结束严格清零且不污染 Tier-0/1。
- [ ] Rust 推理内核必须使用 **运行时 `is_x86_feature_detected!` AVX2+FMA 分发**（禁用仅编译期 SIMD + `f32::mul_add` 回退）与大矩阵精确代数分解。
- [ ] 热更引擎采用 **固定长度有界环形回滚队列**（如 `MAX_ROLLBACK_HISTORY = 16`）防长跑内存滞留；并发服务配备 `spawn_blocking` + 信号量限流 + `DecisionBudget` 超时熔断 + 合法性掩码兜底。
- [ ] 客户端目标（如 `wasm32-unknown-unknown`）通过 Cargo Feature 保持 `0` ML 依赖与 `0 warnings`。
- **硬阈值**：PyTorch↔Rust FP32 `< 1e-4` / FP16 `< 2e-3`；10v10 单回合 CPU `P99 < 10 ms`；千人并发 `P99 < 15 ms`、0 掉线、0 非法指令、100 次并发热更 0 错。
- **检验命令**：
  ```bash
  ! grep -rn "^class " dynareason/
  PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.compiler.tests_fast_weights
  cargo test --manifest-path nano-vllm-rs/Cargo.toml -p nvllm-dynareason --offline
  bash scripts/reproduce_dynareason.sh
  ```
- **一期证据**：`dynareason/export/rust_parity_bench_results.json` (`290c7f2ee835663f`，10v10 P99 8.758ms)、`dynareason/export/game_ai_1000agent_bench.json` (`d41c0c54ffee230e`，千人 P99 12.644ms)、`dynareason/export/reproduce_all_results.json` (`74f66973569e9fc7`)。

---

## 4. 二期迭代回灌增量（TODO #27 / #28 / #29 闭环升级）

- [ ] **一键红线预检门禁（替代手工逐条拼接）**：`PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python scripts/preflight_new_model.py --manifest <preflight_manifest.json> --eval-json <eval.json>`（自动审计 0 `class`、行数上限、`core_sha256`/`opt==0`、FM-1 标签球面余弦 `< 0.75`、CF 翻转+最差尾部与无关零漂移，5 门禁 fail-closed）。
- [ ] **FM-7 升级默认推荐 `int8_mixed_head`**：体积 `5.8924 MB < 6 MB`（lean `4.4230 MB`），72 题 `max_logit_err = 0.0148 < 0.02`、Rust `candle` 实测 `0.0039–0.0057`（证据 `dynareason/export/v3_targeted_ablation.json`）。
- [ ] **FM-4/5/6 升级手段**：实时 `T=2` 场景可用 `v3-Distill`（`51c0d99e`，`T=2` Top-1 `92.75%` / 破盾 `75.00%`）；速度序/持久战补丁接入 `speed_adaptive_mcts.py` 消除浅搜索回撤（4 赛道 `+16.25%` 胜率、0 回撤）。
- [ ] **第三非游戏领域复现锚点**：`PYTHONPATH=. /root/miniconda3/envs/qwen3-ft/bin/python -m dynareason.cross_domain.netops_defense.eval_netops_flight`（`netops_defense` 20/20 = 100%、`1.77 KB` `.dkwp`、Rust `P99 = 7.986 ms`、100 次并发热更 0 错，详见 `docs/dynareason/netops_maiden_flight_report.md`）。
