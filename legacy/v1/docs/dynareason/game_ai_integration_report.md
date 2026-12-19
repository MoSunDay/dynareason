# TODO #23 验收报告：`crates/game-ai` Feature-Gated `DynaReasonPolicy` 与千人 Agent 在线热更压测

> **冻结底座指纹**：`3646d61f702d6265ba8b5a36d51b671fd306cf7302fee6b69795fe242418e5a7` | **`optimizer_steps == 0`** | **Feature Flag**：`dynareason-policy`（默认构建 & `wasm32-unknown-unknown` 严格零依赖） | **验收结论：`ALL 6/6 HARD GATES PASS`**

## 1. 模块架构与工程约束（`/home/m/42`）
- **Feature 隔离**：在 `crates/game-ai/Cargo.toml` 新增可选特性 `dynareason-policy = ["dep:serde_json"]`（在 `crates/agent-fleet/Cargo.toml` 透传），纯 Rust 实现，零外部 ML crate 依赖；`cargo tree -p game-client --target wasm32-unknown-unknown --edges normal --offline` 确认 `wasm32` 客户端零 `game-ai`/ML 依赖，`cargo check -p game-client --target wasm32-unknown-unknown --offline` 0 warnings。
- **模块化拆分（13 个新增文件全部 ≤ 400 行，最大 397 行）**：
  - `crates/game-ai/src/dynareason/`: `mod.rs` (31)、`codec.rs` (254)、`hash.rs` (206)、`gemm.rs` (233)、`math.rs` (253)、`weights.rs` (386)、`forward.rs` (389)、`tier1_head.rs` (372)、`hotswap.rs` (179)、`view_bridge.rs` (351)、`policy.rs` (313)。
  - 集成与压测套件：`crates/game-ai/tests/dynareason_policy_integration.rs` (373)、`crates/agent-fleet/tests/dynareason_1000_hotswap.rs` (397)。
- **关键生产优化**：
  - **运行时 AVX2+FMA 分发**：`gemm.rs` 通过 `#[target_feature(enable = "avx2,fma")]` + `is_x86_feature_detected!` 自动在 `x86_64` 启用 12-累加器微内核，非 AVX2 平台走可自动向量化安全回退（消除 `fmaf@PLT` 标量调用）；
  - **精确代数分解**：`load_and_verify_core` 预切分 `hd.cref.w1 = [W_cs | W_ev | W_dmax | W_dmean]` 为 `W_cs_sum = W_0 + W_2 + W_3`、`W_ev`、`W_dmax`、`W_dmean`，将 `t ≥ 1` 候选细化 GEMM FLOPs 减半且消除 520 KB 临时分配，PyTorch 对齐仍保持零近似误差（FP32 `< 1e-4`、FP16 `< 2e-3`、INT8 KL `< 0.01`）；5v5 单回合 CPU 延迟由 `177.46 ms` 降至 **`3.805 ms`**（46.6× 加速）；
  - **有界 RCU 热更环**：`DynamicKbSlot` 使用 `RwLock<Arc<KbWeights>>` + 16 快照有界回滚环与并发写入校验，避免长跑热更链式内存保留。

## 2. 千人 Agent 生态在线热更与故障注入压测（`--release`）
测试命令：`cargo test --release -p agent-fleet --features dynareason-policy --test dynareason_1000_hotswap --offline -- --nocapture`

| 指标 | 实测值 | 门禁要求 | 状态 |
|---|---:|---:|:---:|
| 在线 Headless WS Agent（`game-server`） | **`1000 / 1000`**（0 掉线 / 0 隔离故障） | 1,000 在线 0 掉线 | PASS |
| 并发帮战对战 Agent / 决策回合 | **`1000`** Agent（`100` 场 5v5 / `600` 队回合 / `2.177 s`） | ≥ 400 队回合 | PASS |
| 并发 CPU 推理延迟（P50 / P95 / **P99** / Max） | `6.266 ms` / `11.124 ms` / **`12.644 ms`** / `18.835 ms` | **P99 < 15.0 ms** | PASS |
| 非法指令 / 战斗错误 / 尾部熔断回退 | **`0`** / **`0`** / `1`（0.17%） | 0 非法、0 错误、≤ 2% 回退 | PASS |
| 线上热更耗时（`v2.2 → v3.0` / `v3.0 → CF-SM-01`） | **`5.124 ms`** / **`0.639 ms`** | 毫秒级零停机热换 | PASS |
| 异常包拦截（损坏 `.dkw` + 错配 `base_kb_sha256` `.dkwp`） | **`2` / 2 拦截**（线上版本零中断） | ≥ 2 拦截 | PASS |
| `O(1)` 原子回滚演练（`v3.0+CF-SM-01 → v3.0 → 重打补丁`） | **`1` 次 / `0 µs`**（`< 1 µs`） | O(1) 零停顿回滚 | PASS |
| 下回合规则即时生效（`optimizer_steps == 0`） | `v2.2→v3.0` 战局 logit 偏移 `0.0372`（探针 `2.0309`，189 实时回合）；`v3.0→CF-SM-01` 战局 logit 偏移 **`0.6244`**（158 实时回合） | > 0.01 即时生效 | PASS |

## 3. Feature 矩阵与 Workspace 回归验证
- `cargo test -p game-ai --offline`：**25/25 PASS（0 warnings）**
- `cargo test -p game-ai --features dynareason-policy --offline`：**28/28 PASS（0 warnings）**（含 Python PyTorch v3.0 数值对齐、5v5/10v10 宠战合法性、Tier-2 战争迷雾快权重、超时熔断、文件监听热更与 16-snapshot 有界回滚环）
- `cargo test -p game-ai --features "neural-onnx,dynareason-policy" --offline`：**32/32 PASS（0 warnings）**
- `cargo test -p agent-fleet --offline`：**7/7 PASS（0 warnings）** + `--release --features dynareason-policy --test dynareason_1000_hotswap`：**1/1 PASS（0 warnings）**
- `cargo check -p game-client --target wasm32-unknown-unknown --offline`：**PASS（0 warnings，0 ML 依赖）**
- `cargo test -p game-core -p game-data -p shared-proto -p xianforge-core -p xianforge-studio --offline` & `cargo test -p game-server --lib --offline`：**100% PASS（0 warnings）**
- 注：`/home/m/42` 工作区原本存在其他并行分支未提交的历史脏改动（`game-server/tests/tiangan_server_redline.rs`、`game-client/tests/gameplay_and_ui` 2 项、`xianarena/tests/balance_ci_closed_loop.rs`），与 DynaReason 零关联，已保持原样未干扰。
