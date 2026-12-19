# DynaReason

> **冻结推理底座 + Ontology 外挂动态权重（`Ontology-MoE`）+ ORLM `nginx reload` 式丝滑热重载**

[English (README.md)](README.md) · [v2 架构设计 (docs/v2/ARCHITECTURE_V2.md)](docs/v2/ARCHITECTURE_V2.md) · [v1 历史归档 (legacy/v1/)](legacy/v1/README.md)

---

## 核心理念（第一性原理不变）

传统大模型将大量易变领域知识（业务规则、实体关系、接口拓扑、数值参数）硬编码在静态 FFN 权重里，导致「一改知识就得微调/重训、小模型背不动百科、静态记忆引发遗忘与幻觉」。

**DynaReason** 将「通用基础推理底座（Tier-0，部署后永久冻结 `optimizer_steps == 0`、`core_sha256` 逐字节锁死）」与「易变领域知识（Tier-1，直接来自 **Ontology**、单次前向编译为动态权重 `.dkw`/`.dkwp`）」彻底解耦：

1. **聚焦型 `< 1B` 模型底座**：把百科知识彻底外挂后，底座只需专注 **中/英文双语理解与生成**、**逻辑推理**、**终端 Agentic 操作**、**轻量多模态视觉** 与 **原生外挂专家读取**。
2. **Hybrid Ontology-MoE 外挂动态专家架构**：
   - **动态原型键路由（Dynamic Key Router）**：超编译器 `H_φ` 为每个 Ontology 子图分片同时生成路由键 `k_e` 与专家权重，任意增删专家无需改动静态 Gate 形状；内置 **Null / Abstain 门控**，通用任务自动旁路、保持 `0%` 能力退化；
   - **双形态复合专家（规避 v1 `FM-2` 塌缩）**：每个分片由 **规则/行为低秩专家 `E_rule`**（Low-Rank SwiGLU，承载业务规范与工具使用约束）与 **精确事实专家 `E_fact`**（稀疏 `min-AND` `DynFFN`，承载精确三元组与数值属性）组成，确保单条改值即可 100% 反事实翻转。
3. **ORLM 上类似 `nginx reload` 的丝滑热发布与增量更新**：
   - **预检（`nginx -t`）**：旁路校验 Magic（`DRDKW002`/`DRDKWP02`）、SHA-256 哈希链、底座指纹与 FM-1 路由键余弦碰撞审计（`< 0.75`）；
   - **CoW 专家池增量上传**：修改局部 Ontology 仅重编受影响的 `1–2` 个专家分片（`.dkwp v2`），未改动专家共享不可变显存指针，上传延迟与额外显存均为 `O(ΔM)`；
   - **原子代际切换 + 在途排空 + `O(1)` 回滚**：`ExpertGeneration` 指针原子切至 `G_{n+1}`，在途流式生成与 `cache_salt` 会话继续钉在 `G_n` 平滑完成（无 KV 撕裂），16 代有界环支持瞬间回滚。

---

## 分期路线图

| 阶段 | 冻结底座（Tier-0） | 推理引擎 | 核心目标 |
|---|---|---|---|
| **v1（归档于 `legacy/v1/`）** | `DynaReason-v2-MetaRL`（5.157M 专用对战循环底座） | `nvllm-dynareason`（Rust / `candle`） | 已 29/29 收官；验证 `V3-Hybrid`、`.dkw`/`.dkwp` v1、三领域迁移与 `FM-1..FM-7` 红线 |
| **v2 · 一期（node04 先行闭环）** | `Qwen3.5-0.8B`（若摸底门禁不足自动晋级 `Qwen3.5-4B`） | **ORLM**（Zig + CUDA `sm_75`/`sm_70`） | 打通 OpenCoder Ontology → `.dkw`/`.dkwp` v2 → ORLM 多模态 & `nginx reload` 热更全链路 |
| **v2 · 二期（终极自研底座）** | **从头训练 `< 1B` 聚焦底座（`DynaReason-Core-v2`，~500M–800M）** | **ORLM**（Zig + CUDA） | 去百科化高密度训练，原生集成中英+逻辑+终端 Agentic+轻量多模态+Ontology-MoE 槽位 |

---

## 仓库目录结构

```text
dynareason/
├── AGENTS.md                   # 工程红线（0 class、<=400/800 行、opt=0、零硬编码凭证）
├── docs/v2/
│   └── ARCHITECTURE_V2.md      # Hybrid Ontology-MoE + ORLM nginx reload 架构设计
├── src/dynareason_v2/          # v2 核心纯函数模块（ontology / protocol / moe / compiler / backbone / runtime / eval）
├── tests/                      # 纯函数式测试套件（0 class）
├── scripts/                    # 环境搭建、压测与复现脚本
├── eval_data/                  # 离线评测基准集
└── legacy/v1/                  # 完整冻结的 DynaReason v1 资产归档（来自 llm-research-lab@901dc2e）
```

---

## 快速校验（骨架）

```bash
python3 tests/test_scaffold.py
```
