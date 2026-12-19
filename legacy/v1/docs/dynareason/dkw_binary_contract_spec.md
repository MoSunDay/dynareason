# DynaReason 双产物二进制分发契约规范（v1）

> **适用范围**：Python 训练/编译侧（`dynareason/export/`）与 Rust 生产推理运行时（`nano-vllm-rs` / `game-ai`）之间的 100% 对齐二进制协议。  
> **设计目标**：将「冻结推理底座（`θ_core` + 可选 `H_φ`）」与「版本化游戏知识动态权重（`kb_vN.dkw` / `.dkwp`）」彻底解耦，实现与游戏主引擎和数值热更 DLC 相同的独立签名、秒级下发、强校验拦截与 `O(1)` 原子回滚。

---

## 1. 架构总览与强绑定关系

```
┌───────────────────────────────────────────────┐
│  Frozen Core Artifact (发布一次，长期冻结)      │
│  ├─ core.safetensors   (FP16 ~10.36MB /       │
│  │                      INT8 ~5.30MB <= 12MB) │
│  └─ core_manifest.json (cfg, core_sha256,     │
│                         artifact_sha256,      │
│                         reference_check)      │
└──────────────────────┬────────────────────────┘
                       │ compatible_core_sha256 == core_sha256
                       │ arch_version           == arch_version
                       ▼
┌───────────────────────────────────────────────┐
│  Dynamic Weight Package (随版本/补丁秒级下发)   │
│  ├─ kb_vN.dkw   (Magic: "DRDKW001", ~305-433KB)│
│  └─ patch.dkwp  (Magic: "DRDKWP01", ~4-9KB)    │
│      └─ base_kb_sha256 -> target_kb_sha256    │
└───────────────────────────────────────────────┘
```

---

## 2. 冻结底座产物：`core.safetensors` + `core_manifest.json`

### 2.1 量化方案（`quant_mode`）
- **`fp16`（推荐生产默认，约 `10.36 MB`）**：所有 `ndim >= 2` 的权重矩阵转为 `F16` 存储；所有 1D 偏置/LayerNorm/RMSNorm/标量保持 `F32`；加载端反量化或直接以混合精度计算。
- **`int8_per_channel`（极致体积，全量含 `H_φ` 约 `5.30 MB`，仅 `θ_core` 约 `3.85 MB`）**：
  - 对所有 `ndim >= 2` 且 `numel >= 256` 的张量 `W`，按输出通道（`dim=0`）对称量化：
    $$s_c = \frac{\max(\max_j |W_{c,j}|, 10^{-8})}{127}, \qquad Q_{c,j} = \text{clamp}(\text{round}(W_{c,j}/s_c), -127, 127) \in \text{I8}$$
  - 在 `core.safetensors` 中拆分为 `<name>.qweight`（`I8`，原 shape）与 `<name>.scale`（`F32`，`[out_channels]`）；其余小张量保持 `<name>`（`F32`）。
  - 反量化公式：`W_dq[c, ...] = (f32)qweight[c, ...] * scale[c]`。
- **`include_hypernet`**：`true` 时一并导出 `t1.*`（`H_φ` 超网络，支持端侧即时编译新规则）；`false` 时仅导出 `bb.* / enc.* / hd.*`（纯推理瘦底座，体积 `3.85 MB`）。

### 2.2 `core_manifest.json` 规范字段
| 字段 | 类型 | 说明 |
|---|---|---|
| `format_version` | `string` | 固定 `"dynareason-core-v1"` |
| `arch_version` | `string` | 固定 `"dynareason-v2-metarl-small-v1"`（不兼容架构变更必须递增） |
| `quant_mode` | `string` | `"fp16"` \| `"int8_per_channel"` \| `"fp32"` |
| `include_hypernet` | `bool` | 是否包含 `t1.*` |
| `core_sha256` | `hex64` | 原始冻结 FP32 参数的规范 SHA-256 身份指纹（`3646d61f...`） |
| `artifact_sha256` | `hex64` | `core.safetensors` 磁盘原始字节的 SHA-256（防篡改/防损坏） |
| `cfg` | `object` | 模型超参字典（供 Rust `candle` 构造网络，无需硬编码） |
| `tensors` | `object` | `{param_name: {scheme, shape}}` 反量化映射表 |
| `reference_check` | `object` | 固定种子 `20260621` 参考批次的 `fp32_logits` / `fp32_value` 与 `kl_tolerance=0.01` |

`core.safetensors` 的 safetensors `__metadata__` 同样写入 `format_version / arch_version / quant_mode / include_hypernet / core_sha256`。

---

## 3. 动态权重包 `kb_vN.dkw` 二进制布局

### 3.1 帧格式（Little-Endian）
```
Offset   Length        Field
0        8 bytes       MAGIC = ASCII "DRDKW001" (0x44 52 44 4B 57 30 30 31)
8        4 bytes       header_len (u32 little-endian)
12       header_len    UTF-8 Canonical JSON Header (sort_keys=True, separators=(",",":"))
12+H     payload_bytes Raw safetensors byte stream
```

### 3.2 必备 Header 字段
- `format_version`: `"dkw-v1"`，`kind`: `"full"`，`arch_version`: `"dynareason-v2-metarl-small-v1"`
- `kb_version`: 逻辑版本号（如 `"xianmeng-v2.2"` / `"xianmeng-v3.0"`）
- `kb_sha256`: 语义元数据（`card_ids / edges_meta / card_meta / scales`）+ 全部动态张量原始字节的规范 SHA-256
- `compatible_core_sha256`: 强绑定目标冻结底座的 `core_sha256`
- `payload_sha256` & `payload_bytes`: 尾部 safetensors 载荷的 SHA-256 与精确字节数
- `card_ids`, `card_meta`, `edges_meta`, `scales`, `pet_skill_tags`, `rel_tags`, `patch_history`, `tensor_manifest`

### 3.3 动态权重张量表（Safetensors Payload）
| 张量名 | 形状 | Dtype | 语义 |
|---|---|---|---|
| `dyn.kb_facts` | `[R, 54]` | `F32` | 动态规则 KB 键值表（`W_k_dyn / W_v_dyn`，24+24+4+1+1） |
| `dyn.kb_mask` | `[R]` | `U8` | 活跃规则稀疏路由掩码（`0/1`） |
| `dyn.rel_routing_idx` | `[R, 2]` | `I32` | 谓词路由索引 `[pred_id, active]`（`counters=0, pierces=1, immune_to=2, thorns=3`） |
| `dyn.hyperlora_dw` | `[L, d, d]` | `F16/F32` | 预编译全局规则 `HyperLoRA ΔW_l = α · U · diag(g) · V^T` |
| `dyn.hyperlora_u` / `v` | `[L, d, r]` | `F16/F32` | 低秩因子 `U, V`（供运行时 `O(d·r)` 极速前向） |
| `dyn.hyperlora_gate` | `[L, r]` | `F32` | 缩放门控向量 `α · g_l` |
| `dyn.card_sym` / `tag` | `[C, 24]` | `F32` | 技能/物品/法器符号与标签向量 |
| `dyn.card_num` | `[C, 19]` | `F32` | 19 维规范数值描述子 |
| `dyn.card_emb` | `[C, 256]` | `F16/F32` | 预编码 `encode_skill_cards` 静态卡牌表征 |
| `dyn.m_op_base` | `[C, 256]` | `F16/F32` | 预编译 `M_op` 技能算子基态隐向量 |
| `dyn.glob_base` / `sym` | `[14]` / `[24]` | `F32` | 全局规则数值与符号向量 |

---

## 4. 增量差量补丁 `.dkwp` 与原子回滚协议

### 4.1 帧格式
与 `.dkw` 同构，唯 Magic 固定为 **`b"DRDKWP01"`**，`format_version = "dkwp-v1"`，`kind = "delta_patch"`。

### 4.2 稀疏载荷规范
- 仅包含发生变更的切片：
  - `delta.card_indices`（`[K_touched]`, `I32`）+ `delta.{card_sym, card_tag, card_num, card_emb, m_op_base}`（`[K_touched, ...]`）
  - 仅当 `rules_changed=true` 时包含 `delta.{kb_facts, kb_mask, rel_routing_idx}`
  - 仅当 `glob_changed=true` 时包含 `delta.{glob_base, glob_sym}`
  - 仅当 `hyperlora_changed=true` 时包含 `delta.{hyperlora_dw, hyperlora_u, hyperlora_v, hyperlora_gate}`
- 典型单补丁体积：修改 2 张技能卡仅 **`~4.2 KB`**（相对 `433 KB` 全量 `.dkw` 缩小 **`103×`**），新增关系克制边仅 **`~9.2 KB`**。

### 4.3 强制校验拦截状态机（Python & Rust 运行时共同遵循）
加载/合并任一步失败必须原子中止并抛出错误，**绝不污染线上运行中的活跃权重**：
1. 校验 Magic（`DRDKW001` / `DRDKWP01`）与长度边界；
2. 解析 JSON Header，校验 `format_version` 与 `arch_version`；
3. 校验 `payload_bytes` 与 `sha256(payload) == payload_sha256`（拦截一切字节篡改/截断）；
4. 校验 `compatible_core_sha256 == active_core.core_sha256`（拦截跨底座版本错配）；
5. （`.dkwp` 专用）校验 `base_kb_sha256 == active_kb.kb_sha256`（拦截乱序/重复打补丁）；
6. 在不可变副本上 scatter 合并稀疏切片，重算完整 `kb_sha256` 并校验 `actual == target_kb_sha256`；
7. 全部校验通过后执行 **`ArcSwap::store`（Rust）或引用替换（Python）** 完成无锁热切换；旧版本指针保留在 `rollback_parent`，一键回滚为 **`O(1)` 原子指针切回**。
