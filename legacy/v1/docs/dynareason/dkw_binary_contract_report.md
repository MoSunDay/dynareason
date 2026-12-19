# TODO #21 验收报告：双产物二进制契约（`core.safetensors` + `kb_vN.dkw` / `.dkwp`）

> **规范文档**：`docs/dynareason/dkw_binary_contract_spec.md` | **核心指纹**：`3646d61f702d6265ba8b5a36d51b671fd306cf7302fee6b69795fe242418e5a7` | **验收结论：`ALL 4/4 HARD GATES PASS`**

## 1. 硬门槛验收总览（4/4）
| 验收项 | 指标要求 | 实测结果 | 结论 |
|---|---|---|---|
| Gate 1: 冻结底座体积 (`<= 12MB`) | FP16 / INT8 均 `<= 12 MB` | FP16 **`10.36 MB`**, INT8 **`5.30 MB`**, INT8-Lean **`3.85 MB`** | **PASS** |
| Gate 2: 量化策略 KL 散度 (`< 0.01`) | 72 题全量 `mean_KL < 0.01` & `max_KL < 0.01` | FP16 `mean=0.000000 / max=0.000002`; INT8 `mean=0.000101 / max=0.005930` | **PASS** |
| Gate 3: 量化精度与胜率退化 (`< 0.5%`) | 残局与 10v10 CRN 胜率退化 `< 0.5%` | FP16: 72题 `+0.00%`, Rust60 `+0.00%`, H2H `+0.00%`; INT8: 72题 `+0.00%`, Rust60 `+0.00%`, H2H `+10.00%` | **PASS** |
| Gate 4: 损坏/错配拦截与差量等价性 | 100% PASS + `.dkwp` 逐位等价 + `O(1)` 回滚 | 全部校验单测 100% PASS；`CF-SM-01` `.dkwp` 仅 **`4.19 KB`**（`103x` 压缩） | **PASS** |

## 2. 双产物磁盘体积与稀疏差量压缩比
| 产物文件 | 格式 / 方案 | 大小 | 关键说明 |
|---|---|---:|---|
| `core_fp16/core.safetensors` | FP16 (`θ_core + H_φ`) | **10.36 MB** | 5,157,132 参数，`KL=0.000000`，生产推荐默认 |
| `core_int8/core.safetensors` | INT8-PerChannel (`θ_core + H_φ`) | **5.30 MB** | 3.89x 体积压缩，`max_KL=0.005930 << 0.01` |
| `core_int8_lean/core.safetensors` | INT8-PerChannel (仅 `θ_core`) | **3.85 MB** | 极致轻量化端侧纯推理底座（不含 `H_φ`） |
| `xianmeng_v22.dkw` | `DRDKW001` (v2.2 全量动态权重) | **305.25 KB** | 116 卡 + 关系边 + HyperLoRA + `M_op` |
| `xianmeng_v30.dkw` | `DRDKW001` (v3.0 资料片全量) | **433.39 KB** | 207 卡 + 16 克制边 + HyperLoRA + `M_op` |
| `patch_cf-sm-01.dkwp` | `DRDKWP01` (技能倍率热补丁) | **4.19 KB** | 仅 2 张改动卡切片（**103x 压缩**，逐位等价） |
| `patch_cf-rc-01.dkwp` | `DRDKWP01` (关系克制边热补丁) | **9.20 KB** | 仅规则表与路由索引切片（**47x 压缩**，逐位等价） |
| `patch_cf-gr-01.dkwp` | `DRDKWP01` (全局规则 + HyperLoRA) | **402.76 KB** | 更新全局规则、HyperLoRA `ΔW` 与 `M_op` 基态 |

## 3. 真实量化保真度与权威 Rust 引擎胜率对比（`FP32` vs `FP16` vs `INT8-PerChannel`）
| 精度模式 | 72 题 v3.0+CF Top-1 | Mean KL / Max KL | Rust 60 残局 (48-sim) | Rust 20 局 CRN vs Legacy | 相对 FP32 胜率差 |
|---|---:|---:|---:|---:|---:|
| **FP32 (参考基线)** | **97.22%** | `0.000000 / 0.000000` | **57/60 (95.00%)** | **55.0% (`+34.9 Elo`)** | `0.00%` |
| **FP16 (`core.safetensors` + `.dkw`)** | **97.22%** (`+0.00%`) | `0.000000 / 0.000002` | **57/60 (95.00%)** | **55.0% (`+34.9 Elo`)** | **`+0.00%`** |
| **INT8-PC (`core.safetensors` + `.dkw`)** | **97.22%** (`+0.00%`) | `0.000101 / 0.005930` | **57/60 (95.00%)** | **65.0% (`+107.5 Elo`)** | **`+10.00%`** |
