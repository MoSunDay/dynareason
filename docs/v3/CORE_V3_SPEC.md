# DynaReason-Core-v3 架构规格书（Fast 350M 极速版 & Main 450M+Loop 主力版）

> 遵循「**先跑通文本+多模态极速版（`Core-v3-Fast-MM`），再叠加主力版（`Core-v3-Main-MM`）**」战略与「**底座永久冻结 + 业务知识 100% 外挂 Ontology `.dkw/.dkwp v2`**」第一性原理。所有超参均通过纯函数配置表 `core_v3_config.py` 参数化统管，100% 对齐 **ORLM**（Zig + CUDA `qwen3_5` 引擎）`safetensors` 键名与 CUDA 算子约束。

---

## 1. 双档参数化架构对照表

| 规格项 | `Core-v3-Fast`（极速版，先上线） | `Core-v3-Main`（主力版，Phase F 叠加） | 统一契约说明 |
|---|---:|---:|---|
| 架构类型 (`model_type`) | `qwen3_5`（3:1 GDN : Full-Attn） | `qwen3_5`（3:1 GDN : Full-Attn） | 100% ORLM 原生 CUDA 算子 |
| 词表大小 (`vocab_size`) | `32,768`（tied embedding） | `32,768`（tied embedding） | 共享中英+Bash+36 控制/坐标符词表 |
| 隐藏维度 (`hidden_size`, `d_model`) | **`1,024`** | **`1,024`** | **跨档共享 `.dkw/.dkwp v2` 与 ViT Projector 维度** |
| 中间层维度 (`intermediate_size`) | `4,992`（`39 × 128`） | `4,224`（`33 × 128`） | 严格 128 对齐（Tensor Core / ORLM 约束） |
| 总层数 (`num_hidden_layers`) | **`16`**（12 GDN + 4 Full-Attn） | **`24`**（18 GDN + 6 Full-Attn） | `full_attention_interval = 4` |
| Full-Attn 头配置 (`ha / hkv / hd`) | `4 / 2 / 256` | `4 / 2 / 256` | `head_dim=256` 满足 ORLM `mrope_3d` / FP8-KV |
| GDN 线性注意力 (`hk / hv / dk / dv`) | `4 / 8 / 128 / 128`（`conv=4`） | `4 / 8 / 128 / 128`（`conv=4`） | 32K 长上下文恒定 `O(1)` 状态显存 |
| RoPE / 3D M-RoPE | `rotary_dim=64`, `theta=1e7`, `[11,11,10]` | `rotary_dim=64`, `theta=1e7`, `[11,11,10]` | 纯文本 `mrope_delta=0` 零开销，插视觉秒启 2D |
| 原生 Ontology-MoE Hook（4 层） | `(12, 13, 14, 15)` | `(20, 21, 22, 23)` | `router_dim=256, fact_dim=128, rank_rule=8` |
| 可选 Loop 递归 (`K = 1..3`) | `default=1`, `[6..12)` | `default=2`, `[8..16)` | 同参增深推理，无需重训词表/Hook |
| **纯文本骨干参数量** | **`346,362,560`（346.4M）** | **`446,143,008`（446.1M）** | 不含未启用的 ViT |
| 原生 4 层 Hook 参数量 | `2,229,272`（2.23M） | `2,229,272`（2.23M） | 与 `H_φ` 超编译器及 `.dkw v2` 原生对齐 |
| **纯文本活跃总参数量** | **`348,591,832`（348.6M）** | **`448,372,280`（448.4M）** | 精准命中 `350M` / `450M` 档位 |
| 预留 AnyRes PC 屏幕 ViT 参数量 | `82,482,432`（82.5M，纯文本期关闭） | `82,482,432`（82.5M，纯文本期关闭） | Phase E/F 无缝插装，无需改底座权重 |
| **多模态全量参数量（插装 ViT 后）** | **`431,074,264`（431.1M）** | **`530,854,712`（530.9M）** | `Core-v3-Fast-MM` / `Core-v3-Main-MM` |

---

## 2. 24K–32K 词表与首日预留控制/坐标符契约

- 目标词表 `32,768`（落于 `24K–32K` 基本中英 + Bash 聚焦区间），剥离生僻百科词条，将嵌入表压缩至 `33.55M`（tied embedding），加速 3×V100 预训练与 ORLM `lm_head` 解码。
- 首日固化 **36 个特殊控制符**（`CORE_V3_SPECIAL_TOKENS`，ID `0..35`），保证后续 Phase E 插装高分 PC 屏幕多模态时**词表与嵌入矩阵零扩容、零重训**：
  - **核心 / 工具 / Ontology（16 个，ID `0..15`）**：`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_result>`, `</tool_result>`, `<vision_start>`, `</vision_end>`, `<image_pad>`, `<video_pad>`, `<kb_cite>`, `</kb_cite>`, `<kb_abstain>`。
  - **PC 屏幕 AnyRes & 归一化 `[0..1000]` 坐标动作符（20 个，ID `16..35`）**：`<screen_start>`, `</screen_start>`, `<tile_global>`, `<tile_crop>`, `<point>`, `</point>`, `<bbox>`, `</bbox>`, `<click>`, `<double_click>`, `<right_click>`, `<drag>`, `<scroll>`, `<type_text>`, `<hotkey>`, `<wait>`, `<coord_x>`, `<coord_y>`, `<coord_sep>`, `<ui_target>`。

---

## 3. 原生 4 层 Ontology-MoE Hook 与零梯度热重载契约

- 在最顶 4 层 FFN 残差支路挂接 `forward_ontology_moe_hook`：
  `h'_l = h_l + FFN_frozen(h_l) + tanh(gamma_l) * (E_rule_sparse + E_fact_sparse) + Tier2_delta`
- **零漂移保证**：`onto_bank is None` 或 Abstain 门控触发时，外部残差严格为 `0.000000`；部署冻结底座后所有知识发布/更新/回滚严格满足 `optimizer_steps == 0` 且 `core_sha256` 逐字节不变。
- **跨档兼容**：Fast 与 Main 均使用 `d_model=1024, router_dim=256, fact_dim=128, rank_rule=8` 与 4 层 Hook，与 `08-3` 序列级 `H_φ` 超编译器及 `.dkw/.dkwp v2` 协议天然对齐。

---

## 4. 预留 2D M-RoPE & AnyRes PC 屏幕视觉槽契约（Phase E 零重写）

- **纯文本训练阶段（Phase B–D）**：`vision_enabled=False`，`params["vision"] is None`（`0` 视觉参数、`0 MB` 显存、`0` 步计算开销）；`build_core_v3_mrope_positions` 退化为 1D 位置编码（`mrope_delta = 0`），直接走 ORLM 高速 1D partial RoPE。
- **多模态插装阶段（Phase E `12-1`）**：启用 `vision_enabled=True` 挂载 `~82.5M` AnyRes ViT（`depth=10, hidden=768, heads=12, ff=2816, patch=16, spatial_merge=2, pos_embed=2304 (48×48), out_hidden=1024`），原生支持 `1080p`（`1920×1088 → 2,040 tokens`）至 `4K`（`3840×2176 → 8,160 tokens`）高分 PC 截图无损读图与精确坐标定位。
- **双注入接口**：`forward_core_v3` 同时支持 `vision_embeds`（预计算特征直插 `<image_pad>` 槽位，用于冻结底座快速对齐）与 `pixel_values`（端到端 ViT 前向），并对 `<image_pad>` 数量与 `d_model` 执行 fail-closed 严格校验。

---

## 5. ORLM `safetensors` 键名映射与零误差约束

- 权重命名 100% 遵循 ORLM `src/model/loader_safetensors.zig`（`qwen3_5`）：
  - `model.language_model.embed_tokens.weight`（BF16，tied `lm_head`）
  - `model.language_model.norm.weight`（F32，zero-centered `1 + w` RMSNorm）
  - `model.language_model.layers.{i}.{input_layernorm,post_attention_layernorm}.weight`（F32，`1 + w`）
  - GDN 层：`linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}.weight` + `conv1d.weight` / `dt_bias` / `A_log` / `norm.weight`（F32）
  - Full-Attn 层：`self_attn.{q_proj,k_proj,v_proj,o_proj}.weight` + `q_norm.weight` / `k_norm.weight`（F32，`1 + w`）
  - SwiGLU MLP：`mlp.{gate_proj,up_proj,down_proj}.weight`
  - 可选视觉（仅 `vision_enabled=True` 时写出）：`model.visual.*`（匹配 ORLM `src/vision/loader.zig`）。

---

## 6. 显存预算与实机 ORLM 验证结果（`node04` RTX 2080 Ti，`reports/core_v3_arch_verify.json`）

| 指标 | `Core-v3-Fast (350M)` 实测 | `Core-v3-Main (450M)` 实测 | 退出门禁 |
|---|---:|---:|:---:|
| ORLM 权重显存 (`BF16`) | **`0.65 GB`** | `0.83 GB` | — |
| ORLM Scratch 显存 | **`0.20 GB`** | `0.19 GB` | — |
| 常驻总显存（含 32K FP8-KV + GDN 状态） | **`0.981 GB`** | `1.217 GB` | **`<= 1.8 GB` (PASS)** |
| 视觉 `mm-cache`（纯文本期） | **`0 MB`** | `0 MB` | **`0 MB` (PASS)** |
| 1-Pass 解码速度（short / ctx=4096） | **`575.43 / 553.20 tok/s`** | `435.25 / 407.53 tok/s` | **`>= 550 tok/s` (PASS)** |
| ORLM `dump-hidden` 逐层对拍最低余弦 | **`0.9999700`**（`L1..L16`） | `0.9999275`（`L4, L24`） | **`> 0.9999` (PASS)** |
| ORLM 终层 Logits 对拍余弦 | **`0.9999741`** | `0.9999515` | **`> 0.9999` (PASS)** |

> 估算插装 `~82.5M` AnyRes ViT 后，`Core-v3-Fast-MM` 常驻总显存约 `1.27 GB`（含 32K FP8-KV），仍轻松运行于单张 `22 GB` RTX 2080 Ti 并为动态 `.dkw v2` 专家池保留 `> 18 GB` 充裕空间。
