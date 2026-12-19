# DynaReason 失效模式、边界反例与工程防线记录

> **文档目的**：如实沉淀研究与工程落地过程中**真实观测到的退化现象、单案例失败与性能陷阱**（均附真实运行 JSON 溯源），明确架构的适用边界与必需的工程护栏，避免在后续迁移到新领域时重复踩坑。

---

## FM-1 · 有限维单位球面哈希碰撞的极端长尾（M1 10k-World 压测）
- **实测反例**（`ontology_memory_demo/artifacts/m1_formal_multiseed.json`）：4 个正式 Seed 在 128 条审计关系上全部达到 `1.0000` 准确率；但将随机世界扩大到 `10,000` 个做球面极限压测时，4 个 Seed 分别出现 `4 / 0 / 2 / 3` 个负间隔世界（约 `0.02%`，最差 `min_margin = -1.0083`）。
- **根因**：`BLAKE2b -> S^{d-1}` 随机符号投影在有限维度下，存在极小概率的近共线冲突（两条无关标签内积意外接近 `1.0`）。
- **工程防线**：
  1. 在 `DynFFN` 中采用 **`min-AND` 双端合取门控**（主语和宾语须同时高内积）+ 陡峭温度 `tau >= 23, bias in [-24, -16]`，把双标签同时碰撞的概率降到平方级；
  2. 生产 KB 编译器在离线发布 `.dkw` 前可增加一对标签余弦相似度审计（`max_{i != j} <t_i, t_j> < 0.75`），冲突时自动加盐重映射。

---

## FM-2 · 缺乏显式关系查找导致编译器表达力塌缩（`V2-HyperOp` 与 `V0-KV`）
- **实测反例**（`dynareason/compiler/ablation_results.json`）：
  - **`V2-HyperOp`（仅 HyperLoRA + SkillOp，无 DynFFN）**综合准确率塌缩至 **`47.62%`**（最差任务 `22.79%`）；
  - **`V0-KV`（被动 KV 注意力）**在 `multi_hop_counter` 上仅 **`46.09%`**（3-seed 最差任务低至 `21.88%`，标准差高达 `±9.12%`）。
- **根因**：低秩全局调制（HyperLoRA）适合表达全局标量规则系数，但无法按离散图边做高精度的精确寻址；而标准 softmax KV 注意力在多条无关事实干扰下容易稀释权重。
- **工程防线**：严禁省略 `min-AND` 稀疏 `DynFFN`；必须保持 **`V3-Hybrid`（DynFFN + HyperLoRA + SkillOp）**组合（综合 `95.74%`，最差任务 `91.93%`）。

---

## FM-3 · 纯监督元训练（SFT-Only）导致「假外挂、真记忆」
- **实测反例**（`dynareason/meta_combat/meta_loss_ablation.json`）：同样使用 `V3-Hybrid` 架构训练 900 步，`sft_only` 的条件反事实翻转率仅 **`34.42%`**，其中 `med_decay_flip` 仅 **`11.76%`**、`counter_redirect` 仅 **`19.30%`**；启用成对反事实翻转与力学蒸馏损失（`paired_cf_mech`）后立刻跃升至 **`65.43%`（+31.01%）**。
- **根因**：若训练批次中缺乏「同一盘面、两套互逆规则」的成对对比梯度，小模型会优先依赖统计先验（如默认选高倍率技能）而非真正去读取动态权重。
- **工程防线**：任何新底座预训练或微调**必须强制包含 Paired Counterfactual Policy-Flip 损失**，并在验收门禁中同时审计 `cf_flip_cond` 与 `disjoint_flip_rate`。

---

## FM-4 · 浅循环深度（`T=2`）在深多跳与破盾机制上的精度缺口
- **实测反例**（`m3_results.json`、`meta_v2_rl_results.json`）：
  - M3 合成 4–6 跳复合链：`T=2` 仅 **`31.2%`**、`T=4` `51.4%`、`T=8` **`99.4%`**；
  - 未见 10v10 博弈 `shield_break` 战术族：`T=2` 仅 **`33.33%`**，`T=4` `77.78%`，`T=8` **`88.89%`**。
- **根因**：权值共享循环底座将推理深度映射到时间步 `T`；当因果链条超过 `T` 步（如「识别护盾 → 检索破盾关系边 → 算破盾后斩杀线 → 组内竞争消元」），2 步信息传递尚不足以收敛。
- **工程防线**：按场景分级路由计算预算——千人并发普通 NPC 走 `T=2`（`P99 = 8.76–12.64 ms`）；高难 Boss、残局验证与复盘教练走 `T=4..8` 或搭配 SM-MCTS。

---

## FM-5 · 单步（1-Ply）零样本在长视界经济与完整 10v10 对抗中的天花板
- **实测反例**：
  1. `v22_zeroshot_results.json`：`medicine_resistance_control`（同回合控药防药抗衰减）虽然 Top-1 命中 `7/7 (100%)` 且 `mean_q_loss = 0.0013`，但严格多回合规则 `criterion_hit_rate` 仅 **`28.57%`**；
  2. `cf_patches_results.json`（`rust_4patch_crn_h2h`）：尽管 DynaReason 在 24 个决定性补丁单步翻转上以 **`95.83%`** 碾压静态基线（`0%` 未重训 / `64.07%` 4 补丁零样本），但在无搜索的纯 1-Ply 10v10 完整多回合 CRN 胜率上仅 **`42.19%`**，落后于域内专精训练的静态 `EntitySkillCombatNet`（`64.06%`）。
- **根因**：零样本冻结底座虽能瞬间读懂规则变更并正确翻转单回合最优解，但在 10v10 长程资源博弈（多回合集火节奏、药抗预算分配、复活链拉扯）中，1-Ply 估值头缺少多步对手应对推演。
- **工程防线**：在 `mcts_coach_results.json`（TODO #20）中接入 **Neural-Guided SM-MCTS**，用动态权重提供零样本先验与估值、用搜索补齐多回合视界——在 4 赛道 80 场 CRN 中实现 **`+371.7 Elo`** 跃升并正面击败 Calibrated 强基线。

---

## FM-6 · 浅搜索预算下速度序补丁的非单调回撤（MCTS 视野效应）
- **实测反例**（`mcts_coach_results.json`）：4 条评估赛道中 3 条及汇总均严格单调，唯独 `Patch liufeng_speed_nerf`（降速补丁）出现 `0-sim = -107.5 Elo` → `48-sim = -190.8 Elo` → `256-sim = +147.2 Elo` 的浅搜索回撤。
- **根因**：速度阈值扰动会导致先后手序列发生离散跳变；当 SM-MCTS 仅有 48 次模拟时，树搜索集中在少数分支上容易被速度反转的局部战术陷阱误导，需 ≥ 128–256 次模拟才能充分展开反制分支。
- **工程防线**：涉及速度序或行动优先级改动的补丁，在复盘/天梯搜索场景应优先采用 `>= 128–256` 模拟预算，或结合 `T=4..8` 更稳健的先验分布。

---

## FM-7 · 残余单点漏检与 INT8 Logit 幅值误差
- **实测反例**：
  - `v30_hot_expansion_results.json`：48 题中 1 题未中（`dongxu_anti_stealth` `5/6`），接入 48-sim MCTS 后补全至 `48/48 (100%)`；
  - `cf_patches_results.json`：24 题中 1 题未中（`global_rule_shift` `5/6`），源于全局规则改动同时叠加多单位耦合收益时的边界平局；
  - `quant_contract_results.json`：`INT8-PerChannel` 虽保持 `0.00%` Top-1 损失与极低策略 KL（`mean_kl = 1.01e-4`），但绝对 `max_logit_err` 可达 `0.2451`（而 FP16 仅 `0.0017`）。
- **工程防线**：在仅依赖排序/Softmax 策略的场景可放心使用 `INT8 (5.30 MB / lean 3.85 MB)`；若下游 MCTS 或 Q-value 融合强依赖精确 logit 标度，优先采用 **`FP16 (10.36 MB)`**。

---

## FM-8 · 生产纯 Rust CPU 部署陷阱与护栏（TODO #23 实测教训）
1. **编译期条件 SIMD 导致 `fmaf@PLT` 46× 性能崩塌**：初期 `sgemm_nt` 使用编译期 `#[cfg(target_feature = "avx2")]`，导致默认 `cargo test --release` 未传 `target-cpu=native` 时回落到标量 `f32::mul_add`（逐元素调用 `libm::fmaf@PLT`），5v5 单回合高达 **`177.46 ms`**、千人压测 P99 飙升至 **`251.90 ms`** 且 100% 超时回退。**修复**：改用 `#[target_feature(enable = "avx2,fma")]` + `is_x86_feature_detected!` 运行时分发 + 非 AVX2 标量改普通乘加 + `hd.cref.w1` 精确代数分解，延迟瞬间降至 **`3.805 ms`**（千人并发 `P99 = 12.644 ms`）。
2. **链式回滚指针导致长跑内存滞留**：若每次热更都在 `KbWeights` 中持有 `rollback_parent: Option<Arc<KbWeights>>` 形成无界链表，连续热更上千次将滞留全部历史权重。**修复**：改为 `DynamicKbSlot` 内部 16-snapshot 有界环形队列（`MAX_ROLLBACK_HISTORY = 16`），保证常数内存与 `< 1 µs` 回滚。
3. **异构核（P-Core / LP-E Core）调度抖动**：在混合架构 CPU 上高并发 WS I/O 与同步推理混跑时，极少数尾部请求会被 OS 调度至能效核产生 `18–25 ms` 尖刺（实测 `1/600 = 0.17%`）。**护栏**：`spawn_blocking` + 并发度信号量限流 + `DecisionBudget` 超时熔断回退 `UtilityBattlePolicy` + 权威合法性掩码校验，确保极端尖刺下依然 **0 非法指令、0 掉线**。
