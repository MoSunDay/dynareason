# DynaReason「生成新模型」双路径标准化操作手册（Playbook）

> **文档定位**：本手册是面向新游戏、新玩法或全新结构化决策任务的端到端工程 SOP。每一步均明确**输入契约、代码参考位置、硬验收阈值与常见失败回退策略**，并已对照 `Dynamic-Rule Snake-Arena`（路径 A）与《仙盟斩道》全链路（路径 B）逐条核验。

---

## 1. 立项路径分流决策树（Path A vs Path B）

在写任何训练代码之前，按以下 4 个判据做路径分流（**能走路径 A 绝不重训底座**）：

```
新业务 / 新模型需求
  ├─ Q1: 领域规则能否无损映射为「实体(16维) + 效果卡(19维) + 5类关系边(counters/pierces/immune_to/anti_revive/thorns) + 全局规则(14维)」？
  │      ├─ 否 ──► 走 路径 B（从零训练新领域族冻结底座）
  │      └─ 是 ─┐
  ├─ Q2: 动作空间是否为离散动态合法候选 Pointer (actor, card, target)？
  │      ├─ 否（如连续控制/自由文本/图像生成）──► 走 路径 B（重构编码器与决策头）
  │      └─ 是 ─┐
  ├─ Q3: 推理延迟与部署形态是否可由现有 5.157M 底座（FP16 10.36MB / INT8 5.30MB, 5v5 3.8ms / 10v10 8.76ms）满足？
  │      ├─ 否（如必须 <1MB 极端端侧）──► 走 路径 B（选用 micro 1.23M 预设重训）
  │      └─ 是 ─┐
  └─ Q4: 是否存在长视界经济/多回合规划需求？
         ├─ 否 ──► 走 路径 A（直接 T=2..8 直出，opt=0）
         └─ 是 ──► 走 路径 A + 接入 Neural-Guided SM-MCTS（48~256 sims）补齐视界
```

| 维度 | 路径 A · 零训练编译 `.dkw` 模型 | 路径 B · 从零训练新冻结底座 |
|---|---|---|
| 典型案例 | `Dynamic-Rule Snake-Arena`、《仙盟斩道》v2.2→v3.0 与 24 策划补丁 | 新游戏类型、新谓词体系、新动作头或新参数档位（`micro/small/base`） |
| 训练梯度 | 严格 **`optimizer_steps == 0`**（`core_sha256` 逐字节锁死） | M3 合成预训练 + 课程元训练 + 双门禁 Meta-RL |
| 交付周期 | 小时级开发 + **毫秒级编译（~2–55 ms）** | 天级研发 + 单卡 V100 小时级训练 |
| 交付产物 | `kb_vN.dkw` + 增量 `.dkwp` + 桥接器 | 新 `core.safetensors` + `core_manifest.json` + `.dkw`/`.dkwp` |

---

## 2. 路径 A · 零训练生成新领域 `.dkw` 模型（5 步 SOP）

> **参考标杆**：`dynareason/cross_domain/{snake_arena_kb.toml,snake_kb_compiler.py,eval_snake_transfer.py}`（零词表交集，20/20 = 100% 翻转，0.0% 无关漂移，~2.1 ms 编译）。

### Step A1 · 声明式规则抽取至 `Typed Rule-KB v2`
- **输入契约**：业务原始配置（TOML/JSON/表结构）→ 无损映射为 `dynareason/kb_schema.py` 的 4 类一等公民记录：`make_entity_attr`、`make_relation_edge`、`make_effect_card`、`make_global_rule`，接入 `dynareason/kb_store.py` 与 `dynareason/kb_diff.py`。
- **代码参考**：`dynareason/extractors/{xianmeng_toml.py,xianmeng_combat.py,xianmeng_systems.py,xianmeng_patch.py}`、`dynareason/cross_domain/snake_kb_compiler.py` (`load_snake_kb_toml`)。
- **硬验收阈值**：业务条目抽取覆盖率 `= 100.0%`（零遗漏审计）；同源配置两次独立抽取 `records_hash` / `kb_state_hash` 字节级误差 `= 0`；增量补丁支持 `apply_overlay` 与快照精确回滚。
- **常见失败与回退**：规则条件藏在隐式脚本中导致抽取遗漏 → 拆出显式谓词 AST（`dynareason/kb_ast.py`）与关系边，禁止在推理桥接层硬编码特判。

### Step A2 · 编写零词表特征与合法候选桥接器
- **输入契约**：严格对齐 `dynareason/meta_combat/combat_featurizer.py` 的张量维度（`SYM_DIM = 24`, `ENT_NUM_DIM = 16`, `CARD_NUM_DIM = 19`, `GLOBAL_NUM_DIM = 14`, `KB_FACT_DIM = 54`）与 5 类谓词映射 `KB_PRED_TO_IDX`（`counters/pierces/immune_to/anti_revive/thorns`）；所有实体/卡片/标签名经 `hash_typed_symbol`（`BLAKE2b -> S^23`）确定性哈希，**严禁新建可学习 ID Embedding 表**；仅传入当前局面合法 `(actor, card, target)` 候选。
- **代码参考**：`dynareason/cross_domain/snake_kb_compiler.py` (`_card_to_vector`, `build_snake_batch`)、`dynareason/xianmeng/kb_bridge.py`。
- **硬验收阈值**：与训练世界/其他领域符号交集 `= 0`；非法候选概率严格 `= 0.0`；同一冻结核心在 `catalog_size = 16..320` 与变长实体数下零改形状前向通过。
- **常见失败与回退**：数值量纲跨度过大或单位不统一 → 统一对齐倍率/比例语义槽位，避免把原始绝对大整数直接塞入比例槽位。

### Step A3 · 单次前向编译、标签碰撞审计与 `.dkw` / `.dkwp` 打包
- **输入契约**：加载冻结核心（如 `core_sha256 = 3646d61f702d6265...`），调用 `compile_dkw_tensors` + `export_dkw` / `export_dkwp_delta` 生成带 `DRDKW001` / `DRDKWP01` 规范头的二进制包，强绑定 `compatible_core_sha256`、`arch_version` 与 `base_kb_sha256`。
- **代码参考**：`dynareason/export/dkw_format.py`、`dynareason/xianmeng/kb_patch_delta.py`、`docs/dynareason/dkw_binary_contract_spec.md`。
- **硬验收阈值**：`optimizer_steps == 0` 且编译前后 `core_sha256` 逐字节一致；冷编译 `< 80 ms`、单补丁增量热编 `< 5 ms`；`.dkwp` 合并结果与全量重编张量/哈希 100% 逐位一致；标签两两余弦相似度 `max_{i != j} <t_i, t_j> < 0.75`（防 FM-1 球面碰撞）。
- **常见失败与回退**：出现标签高余弦碰撞（`>= 0.75`）→ 启用确定性命名空间加盐重映射并在 manifest 记录盐值；若 `.dkw` 校验失败 → 生产端立即 fail-closed 拦截并保持旧 RCU 快照不变。

### Step A4 · 4 类反事实翻转 + 无关规则零漂移验收
- **输入契约**：为新领域构造最小 4 类决定性反事实测试集（① 关系克制边翻转、② 数值倍率/费用热补丁、③ 运行时未见新卡热插拔、④ 免疫/条件触发翻转）+ 1 组支撑集无关扰动集，接入 `dynareason/eval_harness.py` (`run_kb_eval_harness`)。
- **代码参考**：`dynareason/cross_domain/eval_snake_transfer.py` (`run_cross_domain_transfer`)、`dynareason/xianmeng/eval_cf_patches.py`。
- **硬验收阈值**：决定性反事实翻转遵从率 `>= 92%`（4 类单项无短板塌缩，`>= 80%`）；无关规则预测翻转率 `< 0.5%`（`min-AND` 目标 `0.00%`、`max_logit_diff == 0.0`）；陈旧缓存检测误差 `= 0`。
- **常见失败与回退**：某单类机制翻转偏低 → 检查对应规则是否正确映射到了 `min-AND DynFFN` 的 `kb_facts` 与 `SkillOp` 槽位；若因新领域存在无法表达的全新谓词（超越 5 类原语），**果断切换至路径 B**。

### Step A5 · 生产运行时预算路由与搜索/回滚护栏
- **输入契约**：按业务场景配置循环深度 `T`、量化格式（纯策略排序选 `INT8 5.30MB`，MCTS/Q 标度融合选 **`FP16 10.36MB`**）及可选 Neural-Guided SM-MCTS，挂载至纯 Rust `nvllm-dynareason` 或 Feature-Gated 引擎。
- **代码参考**：`nano-vllm-rs/crates/nvllm-dynareason/`、`dynareason/xianmeng/mcts_bridge.py`、`dynareason/xianmeng/replay_coach.py`。
- **硬验收阈值**：实时高并发 `T=2` CPU `P99 < 10–15 ms`；长视界/高难/速度序跳变补丁走 `T=4..8` + `128–256 sim` MCTS（避开 FM-6 浅搜索回撤）；100 次并发热更 0 错误/0 非法；16-snapshot 有界回滚 `< 1 µs`。
- **常见失败与回退**：纯 1-Ply 长局胜率不足（FM-5）→ 接入 SM-MCTS 补齐多回合规划；若出现高并发尾延迟尖刺（FM-8）→ 启用 `spawn_blocking` + 并发信号量 + `DecisionBudget` 超时熔断回退规则 AI + 权威合法掩码校验。

---

## 3. 路径 B · 从零训练新领域族冻结底座（7 步 SOP）

> **参考标杆**：`pg-01M9JSYT7BSS4FS9RSP62FPD9E` Init 01–06 全流程（3.007M M3 底座 `b0127f23` → 5.157M `DynaReason-v2-MetaRL` `3646d61f`）。

### Step B1 · 定义领域无关 Typed Rule-KB Schema + Fail-Closed 红线 Harness（评测先行）
- **输入契约**：先设计新任务族的最小正交规则原语（属性/关系/算子/全局规则）与版本化 Diff 存储；**在写任何训练代码之前**落地 5 门禁裁判套件（冻结 SHA/`opt=0`、CF 翻转+防陈旧缓存、无关零漂移、四维最差尾部、编译/推理开销画像）。
- **代码参考**：`dynareason/{kb_schema.py,kb_ast.py,kb_store.py,kb_diff.py,kb_replay.py}`、`dynareason/{eval_harness.py,eval_metrics.py,eval_report.py}`。
- **硬验收阈值**：10,000 条混合记录重放确定性误差 `= 0`；5 类故障注入（1-bit 篡改、非零 `optimizer_steps`、陈旧缓存投毒、无关漂移、高均值掩盖 0% 单族塌缩）**100% 拦截**。
- **常见失败与回退**：未先建 Harness 导致后期“均值虚高、单族塌缩”无法归因 → 强制把 `tests_eval_harness.py` 作为 CI 第一道门槛。

### Step B2 · 零泄漏编码器 + `V3-Hybrid` 动态权重编译器受控消融
- **输入契约**：符号走不可学习 `BLAKE2b -> S^{d-1}`（支持 QR 正交），数值走 `signed_log1p` + 5 档多尺度 `tanh` + 门控多频 Fourier，输出走动态 Pointer；编译器实现 `min-AND DynFFN` + `HyperLoRA` + `SkillOp` 三路融合，并做 `>= 3 seeds` 小预算受控消融（对照 `V0-KV / V1-DynFFN / V2-HyperOp / V3-Hybrid`）。
- **代码参考**：`dynareason/core/{hybrid_encoder.py,decision_heads.py}`、`dynareason/compiler/{record_encoder.py,ffn_weights.py,hyper_lora.py,skill_ops.py,episode_fast_weights.py,ablation_runner.py}`。
- **硬验收阈值**：数值 OOD 探针（斩杀/先后手）`>= 99%`；`V3-Hybrid` 综合与最差任务底线全面领先各单路变体；核心参数预算 `<= 8M`、增量编译 `< 5 ms`、Tier-2 快权重更新 `< 0.2 ms`。
- **常见失败与回退**：去掉 `DynFFN` 导致表达力崩盘（FM-2）或高频未门控 Fourier 导致 OOD 相位过拟合 → 严格锁定 `V3-Hybrid` + 门控小初值 Fourier 残差支路。

### Step B3 · 构建权值共享循环推理骨干（2M~8M）与长循环稳定性验证
- **输入契约**：选用 `micro (1.23M)` / `small (3.57M)` / `base (7.55M)` 预设（Pre-RMSNorm + Q/K RMSNorm + SwiGLU + LayerScale + 门控 Input Injection + `M=8..16` 正交工作记忆槽 + PonderNet/ACT 早停），每步接入 Tier-1/Tier-2 并暴露活跃 `kb_reads` 供 `<kb_cite>` 溯源。
- **代码参考**：`dynareason/core/{backbone_presets.py,looped_backbone.py,trace_head.py}`。
- **硬验收阈值**：`T = 1, 2, 4, 8, 12` 全长循环 0 NaN / 0 梯度爆炸 / 0 消失；变长序列掩码泄漏 `< 1e-6`；单卡 V100 可稳定收敛；可选 `<kb_cite>` 语法合法 `100%`、幻觉 `0`、遮蔽因果忠实度 `>= 85%`（安慰剂 `~ 0%`）。
- **常见失败与回退**：单槽位工作记忆在多跳混训出现 2-hop 路由鞍点 → 必须保持多槽位独立工作记忆（`M >= 8`）；深循环遗忘输入 → 强制保留每步门控 Input Injection。

### Step B4 · 合成多步规则推理预训练（M3 阶段）
- **输入契约**：在 100% 合成、零业务词表的无限世界（96k+ 世界）训练 4 类基础推理原语（2–6 跳克制与覆写/豁免链、跨数量级数值斩杀、条件分支与资源约束、复合多跳），叠加 M1 级最差尾部均衡损失、`relation_isotropy_loss`（64-way 防球面盲锥）与配对反事实样本。
- **代码参考**：`dynareason/m3_synth/{primitives.py,m3_model.py,train_m3.py,audit_m3.py}`。
- **硬验收阈值**：未见测试世界总体 `>= 98%`、最差单原语 `>= 95%`、反事实翻转 `>= 97%`、无关漂移 `< 0.5%`；同一冻结权重下 4–6 跳题 `T=2 → 4 → 8` 严格单调跃升（标杆 `31.2% → 51.4% → 99.4%`）。
- **常见失败与回退**：fresh 世界出现个别关系槽塌缩（FM-1/M1 盲锥）→ 增加全向 `relation_isotropy_loss` 并将最差桶审计纳入早停门禁；若 `T` 不单调 → 加入中间跳轨迹对齐损失（`hop_trajectory_loss`）。

### Step B5 · 程序化反事实世界元训练（四元联合损失 + 规模课程）
- **输入契约**：构造与真实业务 **0 符号交集**的程序化规则世界生成器 + 纯函数确定性结算器 + 高速 1-Ply/SM-MCTS Oracle（吞吐 `>= 2,000 samples/sec`）；执行三阶段规模课程（如 `3v3 → 5v5 → 10v10` + 15% 多尺度回放 + Tier-2 迷雾快权重），采用**四元联合损失**（策略/价值蒸馏+战术族均权 + **Paired CF Policy-Flip** + Disjoint 零漂移正则 + 5 维力学动力学蒸馏）。
- **代码参考**：`dynareason/meta_combat/{ruleset_gen.py,sim_engine.py,sim_oracle.py,cf_pairs.py,meta_losses.py,combat_model.py,train_meta.py,eval_meta.py}`。
- **硬验收阈值**：程序化世界与真实业务符号交集 `= 0`；未见最大规模世界 Top-1 `>= 90%`、CF 翻转 `>= 92%`、无关漂移 `< 1%`（目标 `0.00%`）、vs 启发式胜率 `>= 75%`、`T=2→4→6→8` 严格单调。
- **常见失败与回退**：去掉 Paired CF 损失退化为静态先验记忆（FM-3，翻转暴跌 30%+）→ 严禁关闭成对反事实批；多进程随机世界重放不一致 → 禁用依赖 `PYTHONHASHSEED` 的哈希，改用确定性 BLAKE2b。

### Step B6 · 冻结规则随机化轻量 Meta-RL 自博弈对齐（双门禁晋级）
- **输入契约**：基于课程冻结底座 `v1-Meta`，每次并行环境 `reset()` 随机采样全新 `KB_i` 编译 `W_kb_i`，执行 Masked Autoregressive PPO + CTDE 价值估计 + 动态 KL 锚点 + 分层低学习率保护 Tier-1 编译器 + 每隔固定步交织 Paired CF 辅助批。
- **代码参考**：`dynareason/meta_combat/{meta_ppo_rollout.py,meta_ppo.py,tests_meta_ppo.py}`。
- **硬验收阈值（严格双门禁）**：① 未见最大规模换边镜像 H2H vs `v1-Meta` 胜率 `>= 58%`（标杆 `65.0% / +107.5 Elo`）；② CF 翻转率不退化（`ΔCF >= -1%`）且无关漂移 `< 1%`、`T=2..8` 保持单调。
- **常见失败与回退**：RL 过拟合导致 CF 翻转下滑或先手偏差 → 强制换边镜像评测验证精确 `0.50` 对称性，调大动态 KL 锚点或加大 CF 辅助批占比；未同时通过双门禁的 Checkpoint 一律丢弃。

### Step B7 · 量化双产物契约导出、纯 Rust 对齐与跨领域验证闭环
- **输入契约**：导出不可变 `core.safetensors`（FP16 + INT8-PerChannel）与 `core_manifest.json`（含 `core_sha256`、`arch_version` 与确定性参考 logit 向量），打包 `.dkw`/`.dkwp`，在离线 Rust 运行时做跨语言逐张量对齐、千人并发热更压测及**第二独立领域零训练迁移验证**。
- **代码参考**：`dynareason/export/{quantize_core.py,dkw_format.py,eval_quant_contract.py}`、`nano-vllm-rs/scripts/compare_dynareason_logits.py`、`nano-vllm-rs/crates/nvllm-dynareason/`、`scripts/reproduce_dynareason.sh`。
- **硬验收阈值**：FP16 `<= 12 MB` / INT8 `<= 6 MB`；量化策略 `KL < 0.01`、权威胜率退化 `< 0.5%`；PyTorch↔Rust FP32 `< 1e-4` / FP16 `< 2e-3`；10v10 CPU `P99 < 10 ms`；100 次并发热更 0 错；第二领域零训练翻转 `>= 92%`、`wasm32` 0 ML 依赖。
- **常见失败与回退**：Rust 出现 40×+ 性能异常 → 立即排查编译期 SIMD 回退至 `fmaf@PLT`（FM-8），改用运行时 AVX2+FMA 分发与大矩阵精确代数分解；发现 INT8 影响 MCTS 估值 → 切换 FP16（FM-7）或推进 TODO #28 混合精度输出头校准。

---

## 4. 新模型立项与交付快速核对卡

- [ ] 已完成「路径 A vs 路径 B」立项分流，避免无谓重训底座；
- [ ] 已按 [ITERATION_RETRO_AND_CHECKLIST.md](ITERATION_RETRO_AND_CHECKLIST.md) 逐条跑通 8 大工程红线检验命令；
- [ ] 全仓 Python 代码满足纯函数式（`0 class`）、新增文件 `<= 400` 行 / 迭代文件 `<= 800` 行，敏感凭证 0 硬编码；
- [ ] 全部对外报告数据均绑定落盘 JSON 与 SHA-256 指纹，并纳入一键全离线复现脚本。

---

## 5. 二期首飞与 v3 定向迭代回灌补丁（TODO #27 / #28 / #29 实战闭环）

1. **一键初始化与预检工具链（替代手工搭骨架）**：
   - 初始化新领域/新底座：`PYTHONPATH=. python -m dynareason.templates.scaffold --path a|b --name <slug> --out-dir <dir>`
   - 一键 5 门禁 fail-closed 红线预检（含 FM-1 标签碰撞 `< 0.75`）：`PYTHONPATH=. python scripts/preflight_new_model.py --kb <kb.toml> --eval-json <eval.json> --py-files <files...>`
2. **量化与浅步数 / 自适应搜索新默认（TODO #28 实证回灌）**：
   - **量化新默认**：优先采用 `quant_mode="int8_mixed_head"`（`5.89 MB` full / `4.42 MB` lean，仅保护 `t1.op.w1 / t1.op.uv.w / hd.cref.* / hd.val.*` 为 FP16），零格式变更原生兼容 Rust `nvllm-dynareason`，`max_logit_err` 较纯 INT8 降 **16.6×**（`0.0148`，Rust 实测 `0.0039–0.0057 < 0.02`），可直接驱动 MCTS；
   - **实时 `T=2` 底座升级**：使用 `dynareason/meta_combat/train_v3_distill.py` 深到浅步自蒸馏（`T=8 → T=2/4`）可将未见 10v10 `T=2` Top-1 从 `74.00%` 抬至 **`92.75%`**、破盾从 `37.50%` 翻倍至 **`75.00%`**；
   - **防浅搜索回撤**：接入 `dynareason/xianmeng/speed_adaptive_mcts.py` 自动识别速度序/持久战风险补丁并升级 `256-sim`（0 非单调回撤）。
3. **第三独立非游戏领域实战验证与接口经验（TODO #29 `netops_defense`）**：
   - 在完全非游戏场景 `dynareason/cross_domain/netops_defense/`（云原生网络应急防御，与仙盟/贪吃蛇 0 词表交集、FM-1 `max_cos=0.5217`）走完路径 A 全链路仅耗时分钟级：`v2/v3 × T=2/8` 全部 **`20/20 (100%)`** 规则翻转、`0.00%` 无关漂移，`netops_cf.dkwp` 仅 `1.77 KB`，Rust `int8_mixed_head` `P99 = 7.986 ms`、100 次并发热更 0 错误、CLI 预检 5/5 PASS（详见 `docs/dynareason/netops_maiden_flight_report.md`）；
   - **模板实操回灌（FM-9 接口注意点）**：生成 `.dkwp` 时 `export_dkwp_delta` 须传入已校验的 `base_dkw_obj` 字典与显式 `patch_id`（而非文件路径），且 `int8_mixed_head` 在 `core_manifest` 中自动收紧参考向量容差至 `0.02`。
