# DynaReason

> **冻结推理底座 + Ontology 外挂动态权重（`Ontology-MoE`）+ ORLM `nginx reload` 式丝滑热重载**

[English (README.md)](README.md) · [v2 架构设计](docs/v2/ARCHITECTURE_V2.md) · [Core-v2 底座规格](docs/v2/CORE_V2_ARCH.md) · [`.dkw/.dkwp v2` 协议](docs/v2/DKW_V2_SPEC.md) · [全量实测基准与 SHA-256 账本](docs/v2/BENCHMARKS_V2.md) · [ORLM 推理引擎](https://github.com/MoSunDay/orlm) · [01model 零黑盒教程](https://github.com/MoSunDay/01model) · [v1 历史归档](legacy/v1/README.md)

---

## 核心理念（第一性原理不变）

传统大模型将大量易变领域知识（业务规则、实体拓扑、CLI 规范、数值参数）硬编码进静态 FFN 权重，导致「一改知识就要微调、小模型背不动百科、持续训练引发遗忘与幻觉」。

**DynaReason** 将「通用推理底座（Tier-0，部署后永久冻结 `core_sha256`、`optimizer_steps == 0`）」与「易变领域知识（Tier-1，直接来自 **Ontology**、单次前向编译为动态专家权重 `.dkw`/`.dkwp v2`）」彻底解耦：

```text
pi(y | x, Ontology_v) = f_{theta_core}(x; W_onto = H_phi(Ontology_v), S_t)
知识发布期满足 grad(theta_core, phi) == 0 (optimizer_steps == 0)
```

1. **聚焦型 `< 1B` 推理底座（`DynaReason-Core-v2`）**：去百科化之后，`< 1B`（`873.44M`）底座专注 **中/英双语推理**、**4–10 轮连续终端函数调用（Agentic）**、**原生轻量多模态视觉** 与 **原生 Ontology-MoE 路由**；单卡 RTX 2080 Ti（`sm_75`）上实测常驻显存 **`3,981 MiB`（`<= 4 GB`）**、解码速度 **`396.68 tok/s`**。
2. **Hybrid Ontology-MoE 动态专家架构**：
   - **动态原型键路由（Dynamic Key Router）**：超编译器 `H_φ` 为每个 Ontology 子图分片同步生成路由键 `k_e` 与专家权重，任意增删专家无需改动静态 Gate 形状；配合 **Null / Abstain 门控**（`--dynareason-abstain`），无关通用任务保持 **`0.0%` 漂移**。
   - **双形态复合专家（规避 v1 `FM-2` 塌缩）**：每个分片由低秩规则专家 **`E_rule`**（Low-Rank SwiGLU）与精确事实专家 **`E_fact`**（稀疏 `min-AND` `DynFFN`）组成，实现单条改值即可反事实翻转。
3. **[ORLM](https://github.com/MoSunDay/orlm) 原生 `nginx reload` 式零中断热发布**：
   - **预检（`POST /v1/dynareason/validate`）**：旁路校验 Magic（`DRDKW002`/`DRDKWP02`）、SHA-256 链、`compatible_core_sha256` 与 FM-1 路由键余弦碰撞（`< 0.75`）。
   - **CoW 专家池增量上传（`POST /v1/dynareason/reload`）**：增量 `.dkwp v2` 仅重编并上传脏分片（`O(ΔM)` DMA 与显存，CoW 复用率 **`93.7%–96.9%`**）。
   - **原子切换 + 在途排空 + `O(1)` 回滚（`POST /v1/dynareason/rollback`）**：`.dkwp` 与回滚切换 P99 **`0.001 ms`**，16 路并发流式 0 断流，16 代历史环与 `cache_salt` 会话级 KV 隔离。

---

## 全量实测验收成绩（全部锚定落盘 JSON 与 SHA-256，零估算）

完整指标与 SHA-256 清单见 [docs/v2/BENCHMARKS_V2.md](docs/v2/BENCHMARKS_V2.md)。

| 阶段与验证范围 | 实测核心指标 | 落盘证据 |
|---|---|---|
| **一期闭环（冻结 `Qwen3.5-4B`）** | `H_φ`+Hook 仅 `0.374%` 参数；未见 CF 翻转 **`98.75%`（79/80）**；4 套基准漂移 **`0.000%`**；ORLM CUDA 误差 **`0.0`**；真实 OpenCoder（`xianmeng-42`/`debug`）30 组模块案例 **`96.67%`（29/30）**、CoW **`26/27 = 96.3%`** | `reports/phase1_cf_eval.json`、`reports/phase1_e2e_opencoder.json` |
| **二期自研（冻结 `< 1B Core-v2`）** | `873.44M` 参数（`0.0%` 13-gram 评测重叠）；184 题 ORLM 均分 **`63.47% → 73.21%`（`+9.74%`）**，终端格式 **`96.88%`**，视觉 **`94.64%`**；原生 Ontology-MoE（`0.440%` 参数）未见 CF 翻转 **`98.44%`（63/64）**、漂移 **`0.000%`**、CUDA 误差 **`0.0`**、常驻 **`3,981 MiB <= 4 GB`**、**`396.68 tok/s`** | `reports/core_v2_08b_posttrain_gate.json`、`reports/core_v2_onto_moe_parity.json` |
| **三期高并发 `nginx reload` 压测** | 16 路并发混合流（`99/99` 成功、**0 HTTP 5xx**、**0 SSE 截断**）× **200 次控制面热更**（20 全量 + 130 `.dkwp` + **30/30 故障 100% 拦截** + 20 回滚）；`.dkwp`/回滚 P99 **`0.001 ms`**、CoW **`93.73%`**、显存漂移 **`-148 MiB`**（零泄漏）、100% 排空与回滚一致 | `reports/nginx_reload_stress.json` |
| **三期 12 场景终端 Agentic 实战** | 实时 ORLM **`12/12`（`100%`）** 通过（`28.98s`，`--dynareason-abstain 0.75`）：热更遵循 **`100%`**、无关漂移 **`0.0%`**、`<kb_cite>` 实体 ID 校验 **`22/22 = 100%`**、未见 `broker` 自主 **8 轮连续工具链**修通双 Bug、**6/6** 越界拦截、**4/4** 纯权重层反事实翻转、`optimizer_steps == 0` | `reports/e2e_agentic_live_reload.json` |

---

## 仓库目录结构

```text
dynareason/
├── AGENTS.md                        # 工程红线（0 class、<=400/800 行、opt=0、零硬编码凭证）
├── docs/v2/
│   ├── ARCHITECTURE_V2.md           # Hybrid Ontology-MoE + ORLM nginx reload 架构白皮书
│   ├── CORE_V2_ARCH.md              # <1B DynaReason-Core-v2 混合 GDN+Attn+ViT 架构规格
│   ├── DKW_V2_SPEC.md               # 256B 对齐 DRDKW002 / DRDKWP02 二进制协议
│   └── BENCHMARKS_V2.md             # 全量实测基准与 JSON SHA-256 审计账本
├── src/dynareason_v2/               # v2 纯函数核心库（0 class，全部文件 <=400 行）
│   ├── ontology/                    # OpenCoder HTTP/CLI 接入、增量游标、稳定分片与 FM-1 守卫
│   ├── protocol/                    # 256B 对齐 .dkw/.dkwp v2 编解码与 SHA-256 校验
│   ├── moe/                         # 动态原型键路由、Abstain 门控、E_rule + E_fact 双专家
│   ├── compiler/                    # 单次前向超编译器 H_φ、增量编译与反事实联合训练
│   ├── backbone/                    # <1B Core-v2 架构、40,960 BPE、三阶段训练与 ORLM 导出
│   ├── data_pipeline/               # 清洗、去百科化、13-gram 去污染与 4–10 轮终端轨迹合成
│   ├── runtime/                     # 隔离沙盒终端 Agentic 循环与实时热更实战编排
│   └── eval/                        # 中英/逻辑/终端/多模态/反事实与压测评测模块
├── scripts/
│   ├── audit_repo_hygiene.py        # 全仓 0-class、行数、零凭证与 legacy/v1 自动化审计
│   ├── reproduce_v2.sh              # 一键离线复现（支持 --live-gpu 实跑压测与 12 场景 E2E）
│   ├── publish_ontology_dkw.py      # OpenCoder Ontology -> .dkw/.dkwp v2 -> ORLM 热发布 CLI
│   ├── bench_nginx_reload_stress.py # 16 路并发 × 200 次操作零中断压测脚本
│   └── verify_core_v2_orlm_parity.py# <1B Core-v2 + Ontology-MoE ORLM 对齐与显存门禁
├── tests/                           # 71 项离线单测 + 12 项实时 E2E 实战验收（0 class）
├── eval_data/                       # 4 套 248 样本离线冻结评测集
├── reports/                         # 全部落盘实测 JSON 报告
└── legacy/v1/                       # 完整冻结的 DynaReason v1 资产归档（224 文件）
```

---

## 一键审计、复现与实时部署

### 1. 全仓规范审计与一键离线复现
```bash
python3 scripts/audit_repo_hygiene.py
bash scripts/reproduce_v2.sh
```
一键运行全仓规范审计（79 份 Python 文件 `0 class`、最长 `397 <= 400` 行）、71 项离线 `pytest`、ORLM `47/47` Zig+CUDA 单元测试与全部 JSON 报告 SHA-256 校验；在 GPU 节点附加 `--live-gpu` 可重跑 200 次热更压测与 12 场景实时 E2E。

### 2. ORLM 启动 `< 1B` Core-v2 + 实时 Ontology-MoE 热重载
```bash
orlm serve -m artifacts/core_v2/orlm_export \
  --port 18097 --gpu 0 --bf16-lm-head --max-batch 4 --mm-cache-mb 192 --host-ram-gb 8 --no-mtp \
  --dynareason-hooks artifacts/core_v2/onto_moe/hooks_core_v2.safetensors \
  --dynareason-dkw /path/to/ontology.dkw \
  --dynareason-abstain 0.75
```
零重启增量发布与 O(1) 回滚：
```bash
curl -s -X POST http://127.0.0.1:18097/v1/dynareason/validate -H 'Content-Type: application/json' \
  -d '{"path":"/path/to/delta.dkwp","compatible_core_sha256":"<core_sha256>"}'
curl -s -X POST http://127.0.0.1:18097/v1/dynareason/reload -H 'Content-Type: application/json' \
  -d '{"path":"/path/to/delta.dkwp","compatible_core_sha256":"<core_sha256>"}'
curl -s -X POST http://127.0.0.1:18097/v1/dynareason/rollback -H 'Content-Type: application/json' \
  -d '{"gen_id":1}'
```

---

## 工程红线（`AGENTS.md`）

- **纯函数式（`0 class`）**：v2 全量 Python 源码、脚本与测试零 `class` 声明。
- **文件行数约束**：新增文件 `<= 400` 行（当前 79 份 Python 文件最长 `397` 行），迭代文件 `<= 800` 行。
- **零梯度知识更新（`optimizer_steps == 0`）**：每次编译、热更、回滚严禁修改冻结底座 `core_sha256`。
- **零硬编码凭证与零直写数据库**：所有地址与凭证通过环境变量或 CLI 参数注入；OpenCoder 严格通过只读 HTTP/CLI 访问。

---

## 开源生态进阶闭环（`01model → ORLM → DynaReason v2`）

- **[`MoSunDay/01model`](https://github.com/MoSunDay/01model)**（`L0 → L5` 零黑盒训练底座）：24 课纯函数式（`0 class`）手写大模型实战，涵盖预训练、SFT/LoRA、GRPO/RLVR、反事实防捷径与量化部署（见 [毕业第 24 课](https://github.com/MoSunDay/01model/blob/main/docs/lessons/24_capstone_and_reproduce.md)）。
- **[`MoSunDay/orlm`](https://github.com/MoSunDay/orlm)**（`L6` 原生高性能推理引擎）：纯 Zig 0.14 + CUDA（`sm_70`/`sm_75`）推理框架，提供 FP8 融合算子、PagedAttention、CUDA Graph、Adaptive MTP、多模态 ViT 及 DynaReason `nginx reload` 动态专家热重载能力。
- **[`MoSunDay/dynareason`](https://github.com/MoSunDay/dynareason)**（本仓库）：冻结 `< 1B` 通用推理底座 + Hybrid Ontology-MoE `.dkw`/`.dkwp v2` 零梯度动态外挂权重体系（`optimizer_steps == 0`）。
