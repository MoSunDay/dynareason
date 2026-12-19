# DynaReason 架构白皮书：冻结小推理底座与「知识库 → 动态权重」外挂知识范式

> **核心结论**：将「通用结构化推理原语」与「易变领域知识」彻底解耦——用一个 **2M~8M 永久冻结的循环小推理底座（`optimizer_steps == 0`、`core_sha256` 字节级锁定）** 承载推理计算，将 100% 游戏/领域规则外挂在版本化知识库中并通过单次前向编译器实时转化为 **动态权重（`.dkw`/`.dkwp`）**，在毫秒级内实现零梯度热更新、跨领域零训练迁移与原子回滚。

---

## 1. 问题定义与第一性原理

传统端到端对战/决策模型（如固定词表的静态 Transformer）把「技能数值、机制克制图谱、全局规则公式」全部压缩进静态 FFN 权重中，导致结构性死循环：
- 模型越小，参数容量越无法同时承载推理能力与领域事实；
- 策划每次改数值、调公式或大版本新增数十个角色/技能，静态模型即面临词表越界与分布坍缩（例如静态基线在 ±15% 补丁上零样本胜率仅 `64.07%`），被迫重训或执行数小时 RL 微调。

**DynaReason 第一性原理**：
$$\pi_\theta(a \mid s, \text{KB}_v) = f_{\theta_{\text{core}}}\!\Big(s;\; W_{\text{kb}} = H_{\phi_{\text{core}}}(\text{KB}_v),\; S_t\Big), \quad \text{where } \nabla_{\theta_{\text{core}}, \phi_{\text{core}}} = 0 \text{ at deployment}$$

其中 $\theta_{\text{core}}$ 与编译器参数 $\phi_{\text{core}}$ 在上线后永久冻结；任何版本升级或规则补丁仅触发单次前向编译 $H_\phi(\text{KB}_v) \to W_{\text{kb}}$，无需反向传播或梯度更新。

---

## 2. 三层权重分离架构（Tier-0 / Tier-1 / Tier-2）

```
                   ┌──────────────────────────────────────────────┐
                   │   Declarative TOML / Typed Rule-KB v2 (KB_v) │
                   │   (effect_card / relation_edge / global_rule)│
                   └──────────────────────┬───────────────────────┘
                                          │ Single Forward Compile (<2~55 ms, opt=0)
                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ Tier-1 · 知识库动态权重 W_kb (.dkw / .dkwp, Lock-Free RCU Swap + O(1) Rollback)   │
│  ① 稀疏路由 min-AND DynFFN (kb_facts [R,54])   ② 全局规则 HyperLoRA (ΔW_l)       │
│  ③ 技能/机制状态转移算子 M_op (card_emb + FiLM + Low-Rank A/B)                    │
└─────────────────────────────────────────┬───────────────────────────────────────┘
                                          │ Injected per-turn (O(K) active compute)
                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ Tier-0 · 永久冻结小推理底座 θ_core (5.157M params, FP16 10.36MB / INT8 5.30MB)   │
│  • 零词表泄漏编码器: BLAKE2b->S^23 符号投影 + 多尺度 Tanh + 二进傅里叶数值编码       │
│  • 权值共享循环 Transformer (T=2..8 步, M 工作记忆槽, Gated Input Injection, ACT)  │
│  • 候选竞争细化与机制增强 Pointer 决策头 (hd.cref.* + lethal/counter/shield aux)   │
└─────────────────────────────────────────▲───────────────────────────────────────┘
                                          │ Read-only per battle (zero leakage)
┌─────────────────────────────────────────┴───────────────────────────────────────┐
│ Tier-2 · 局内战争迷雾快权重 S_t [H, d_v, d_k] (单局 KB 级矩阵，战后清零)            │
│  S_t = γ S_{t-1} + η (v_t - S_{t-1} k̂_t) k̂_t^T  (Delta-Rule 关联在线写入)         │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Tier-0：零词表泄漏编码器与权值共享循环底座
- **防泄漏符号投影（`hash.rs` / `kb_compiler.py`）**：严禁为任何实体、技能或标签分配可训练 Embedding 表。所有符号经 `BLAKE2b-512` 级联与 Box-Muller 变换确定性投影至 24 维单位球面 $S^{23}$：
  $$\text{sym}(ns, \text{name}) \in S^{23}, \quad \|\text{sym}\|_2 = 1$$
  该设计使底座在数学上无法记忆任何特定游戏的 ID，从而天然支持未见新卡热插拔与跨领域零训练迁移。
- **因子化多尺度数值编码（`hybrid_encoder.py` / `math.rs`）**：对血量、攻防、速度、费用、倍率等标量同时编码 `signed_log1p(x)`、5 档多尺度 `tanh(x · 10^{-k})` 与 5 频二进傅里叶特征 `sin/cos(2^f · signed_log1p(x))`，再经残差门控融合符号支路，支撑精确斩杀线与先手速度差判定。
- **循环计算深度缩放（Test-Time Compute Scaling）**：骨干仅含少量共享层，在 $t = 1 \dots T$ 步内联合自注意力更新「实体 token + 全局 token + $M$ 个工作记忆槽」，每步通过门控残差重新注入初始观测，防止深层循环遗忘。部署时可按延迟预算自由切换 $T=2$（线上实时）与 $T=4..8$（残局/MCTS 精确推演）。

### 2.2 Tier-1：知识库到动态权重编译器（锁定 `V3-Hybrid`）
通过 3-seed × 4-variant 受控消融（见 `BENCHMARKS.md`），系统正式锁定 **`V3-Hybrid`** 复合动态权重结构：
1. **精确 `min-AND` 稀疏关系 `DynFFN`**：将 KB 中每条 `(subj, pred, obj, amp)` 关系边编码为 54 维动态键值行 `[k_s(24), k_o(24), pred_oh(5), amp(1)]`。查询候选动作 `(actor, card, target)` 时，使用合取下界门控：
   $$g(a, c, t; r) = \sigma\!\Big(\tau \cdot \min\big(\max_{u \in T(a) \cup \{T(c)\}} \langle u, k_{s,r} \rangle,\; \max_{v \in T(t)} \langle v, k_{o,r} \rangle\big) + b\Big)$$
   `min-AND` 机制确保只有主语与宾语**同时命中**时规则才激活，从根源消除无关规则漂移（实测 disjoint 漂移 `0.0000`）。
2. **全局规则 `HyperLoRA`**：将全局规则向量 $g_{\text{kb}} \in \mathbb{R}^{14}$（伤害系数、防御系数、燃魂加成、药抗阶梯等）经超网络映射为层级低秩门控 $g_l = \tanh(W_g\,\text{GELU}(W_e\,\tilde{g}_{\text{kb}}))$，对第 $l$ 层 FFN 施加动态低秩修正：
   $$\Delta W_l(h) = \tanh(\alpha_l)\,\big(((h V_l) \odot g_l) U_l^\top\big)$$
3. **FiLM + 低秩 `SkillOp` 状态转移算子与候选竞争细化**：基于卡片数值、全局规则与 `DynFFN` 命中结果动态生成 FiLM 调制 $(\gamma_1, \beta_1, \gamma_2, \beta_2)$ 及双线性低秩因子 $(A_c, B_c)$，作用于严格无规则泄漏的 62 维可观测成对特征 $\phi(u, v)$，并在 `t = 0..T-1` 步执行组内相对最大/均值竞争消元：
   $$c^{(t+1)}_i = (1-\alpha) c^{(t)}_i + \alpha\, W_2\,\text{GELU}_{\text{FiLM}}\!\Big(W_1 [c^{(t)}_i,\; e^{(t)}_i,\; c^{(t)}_i - \max_j c^{(t)}_j,\; c^{(t)}_i - \bar{c}^{(t)}]\Big)$$

### 2.3 Tier-2：局内 Delta-Rule 迷雾快权重与三层隔离协议
单场对战中，随回合推进观测到的公开战报（伤害、治疗、封印、复活）以微秒级 Delta-Rule 在线写入单局独立矩阵 $S_t \in \mathbb{R}^{H \times d_v \times d_k}$：
$$S_t = \gamma S_{t-1} + \eta\,(v_t - S_{t-1}\hat{k}_t)\hat{k}_t^\top, \quad \hat{k}_t = \frac{k_t}{\|k_t\|_2}$$
- **严格隔离**：Tier-2 仅作用于当前对局的 Working-Memory Slots 读取门控，绝不回写 Tier-0 冻结核心或 Tier-1 共享 `.dkw`；开新局即清零。

---

## 3. 防记忆元训练与反事实目标（Meta-Training）

仅靠监督学习（SFT）训练的动态权重模型会偷懒退化为静态先验记忆。DynaReason 通过三重防作弊机制迫使底座「必须读动态权重才能赢」：
1. **程序化世界随机化（3v3 → 5v5 → 10v10 课程）**：每轮随机采样全新实体名、技能倍率、克制图谱与全局药抗/燃魂系数，训练世界与《仙盟斩道》真实 TOML 100% 物理隔离。
2. **成对反事实策略翻转损失（Paired Counterfactual Policy-Flip + Mechanics Distillation）**：对同一盘面构造 `(KB, KB')` 规则翻转对，显式优化策略翻转 KL 散度、无关规则零漂移正则以及辅助力学头（斩杀/克制/破盾/伤害蒸馏），将反事实遵循率提升 `+31.01%`。
3. **冻结规则随机化轻量 Meta-RL 自博弈（`DynaReason-v2-MetaRL`）**：在多随机规则世界上执行 PPO 自博弈，并设双门禁（未见 10v10 H2H 胜率 + 反事实不退化）晋级，最终固化 5.157M 参数核心 `3646d61f702d6265...`。

---

## 4. 双产物二进制契约与生产级纯 Rust 运行时

```
core.safetensors (Immutable, FP16 10.36MB / INT8 5.30MB) + core_manifest.json (core_sha256)
         │  strict SHA-256 + arch_version pinning
         ▼
kb_vN.dkw (DRDKW001, ~305–433KB) ──► patch_X.dkwp (DRDKWP01, 4.2KB sparse delta)
         │  RwLock<Arc<KbWeights>> + 16-snapshot bounded O(1) rollback ring
         ▼
nvllm-dynareason (candle 0.11)  /  crates/game-ai (feature="dynareason-policy", zero ML deps)
```

### 4.1 关键生产工程优化（`crates/game-ai/src/dynareason/`）
- **精确代数分解（2× FLOPs 减半，0 近似误差）**：预切分 `hd.cref.w1 = [W_cs | W_ev | W_dmax | W_dmean]` 为 $W_{\text{sum}} = W_0 + W_2 + W_3$ 与 $W_{\text{ev}}, W_{\text{dmax}}, W_{\text{dmean}}$，将每步最大 GEMM 化简为：
  $$W_1 [c, e, c-\max, c-\bar{c}] = c W_{\text{sum}}^\top + e W_{\text{ev}}^\top - \max_u W_{\text{dmax}}^\top - \bar{c}_u W_{\text{dmean}}^\top$$
  其中 $\max_u, \bar{c}_u$ 仅按行动单位数（5~10 行）而非候选数（127~160 行）计算，消除 520 KB 临时分配。
- **运行时 AVX2+FMA 分发**：`gemm.rs` 通过 `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")` 自动启用 12-累加器微内核，非 AVX2 平台走可向量化安全回退；单回合 5v5 延迟从 `177.46 ms` 降至 `3.805 ms`（46.6×）。
- **严格客户端零污染隔离**：`dynareason-policy` 为可选 Cargo feature；`game-client` 的 `wasm32-unknown-unknown` 目标保持 0 `game-ai`/ML 依赖与 0 体积增量。
