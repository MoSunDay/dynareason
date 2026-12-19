# Ontology Memory Demo（最小合成研究原型）

这是一个**自包含的 synthetic benchmark**：随机排列世界上的两跳关系读取。它不是自然语言本体系统，也不是通用 LLM，不能用来声称通用推理能力。代码只依赖 Python 标准库和 PyTorch，不定义 class，不使用可学习词表。

## 快速运行

从**仓库根目录**创建独立环境并安装唯一第三方依赖（无需复用任何已有 venv）：

```bash
python3 -m venv .ontology-demo-venv
.ontology-demo-venv/bin/python -m pip install -r ontology_memory_demo/requirements.txt

# 纯函数单元 / smoke tests，不训练
.ontology-demo-venv/bin/python ontology_memory_demo/tests.py

# 8 step 管道检查；smoke 指标没有学习能力含义
.ontology-demo-venv/bin/python ontology_memory_demo/run_demo.py \
  --smoke --device auto --output-dir ontology_memory_demo/artifacts/smoke

# 正式默认：10000 steps、batch 128、动态 64 实体训练世界
.ontology-demo-venv/bin/python ontology_memory_demo/run_demo.py \
  --device auto --output-dir ontology_memory_demo/artifacts/full

# 分开运行
.ontology-demo-venv/bin/python ontology_memory_demo/train.py \
  --device auto --output-dir ontology_memory_demo/artifacts/full
.ontology-demo-venv/bin/python ontology_memory_demo/evaluate.py \
  --checkpoint ontology_memory_demo/artifacts/full/checkpoint.pt \
  --device auto --output-dir ontology_memory_demo/artifacts/full
```

可用 `--steps 100` 覆盖训练步数；评估可用 `--dense-queries`、`--oracle-queries` 和 `--counterfactual-trials` 覆盖样本量。正式默认使用 16 个独立 test worlds，full/no 各 4096 queries、oracle 1024 queries、paired counterfactual 256 trials，validation full 为 64 queries；smoke 分别保持 16/8/4 和 8 的小规模。正式评估还包括固定 val/test 世界、四种记忆条件及 N=64/256/1024/4096 的 scaling。输出为 `checkpoint.pt`、`train_results.json`、`results.json` 和由真实评估值生成的 `REPORT.md`，报告会列出实际样本数、world seeds、源码 hash 和参数 hash。若尚未执行正式评估，目录中的报告模板保持 TBD，不填假指标或沿用 pilot 数值。

## 世界与隔离边界

- 每个 world 有 N 个唯一实体名、R=8 个唯一关系名。每个关系是实体集上的随机排列，所以每个 `(subject, relation)` 恰好一条出边，每个关系也是双射。
- 名称 namespace 同时包含 split 和 world seed（名称中可见 `w<seed>`），实体与关系都按世界隔离；`entity_pool` / `relation_pool` 只控制单个世界内的候选名称数，不再造成跨 step 名称复用。scaling 背景名称也包含基础 world seed。
- `train` 每步用确定且唯一的动态 world seed 重新采样全新名称并生成新图。`val` 和 `test` 由各自的固定 seed 重建。隔离断言逐世界检查实体名和关系名，因此同 split 的两个训练世界也不能重名；val/test 只用于隔离检查或评估，绝不参与梯度训练。
- 这考察的是**全新符号泛化，而不只是新图泛化**：unseen test 的实体名、关系名及其哈希向量都未在训练世界出现。名称经 BLAKE2b 得到 seed，驱动独立的本地 `torch.Generator`，产生固定 64 维单位向量。名称采样 RNG、图 RNG、符号哈希彼此独立，符号向量不参与梯度。
- 查询是 `start --r1--> middle --r2--> answer`。16 个候选为答案加随机 distractors，顺序随机。原始 triples 永远没有组合关系或传递闭包；`middle` 只作为监督字段存在。

## 模型与记忆 ABI

模型是普通 `dict[str, torch.nn.Parameter]`，三组两层 MLP：

- `writer_key`: `[symbol(subject), symbol(relation)] -> key`；
- `writer_value`: `symbol(object) -> value`；
- `reader_query`: `[symbol(current), symbol(requested_relation)] -> query`。

`compile_world(world, params, cache, triples=None)` 返回派生记忆：

- `keys[N,8,64]`、`values[N,8,64]`；
- `object_ids[N,8]`：slot 对应的离散 object id；
- `mask[N,8]`：oracle/no memory 的有效槽；
- `index[(subject,relation)] -> (subject,slot)`；
- 固定 `entity_vectors`、`relation_vectors` 和 `stored_triples`。

训练的每个 world 在独立函数调用中编译，符号 cache 是该调用的局部变量，并在同一次 compile/query 中共享；返回后不保留跨 step cache，因此 GPU 符号存储不随训练步数线性增长。评估 cache 至多覆盖固定 val/test 世界，counterfactual clone 复用其原型名称，scaling 每次 build 使用新 cache，所以评估侧也按世界数而非 query/trial 数界定。

每个关系占一个 slot。读取只 gather 当前 subject 的 8 个槽，因此 full memory 两跳读取恰好 `2*K=16` 条有效事实。编译是 O(三元组数)，存储随 N 增长；读取激活不随 N 增长。

训练时三份损失为 hop1 slot CE、hop2 slot CE、candidate CE。**只有训练 forward 使用 gold middle 做第二跳 teacher forcing**。所有评估推理都严格以 hop1 attention argmax slot 的 `object_id` 作为第二跳地址；即使 oracle 只编译两条 gold 支撑事实，也不会用 gold 路由。

## 权威事实、wrong memory 与热更新

`world["triples"]` 是权威事实，编译记忆是派生物。`hot_set_edge` 为保持关系双射，会把目标边与 donor 边的 object 做交换，只改两个权威 triple、两个编译槽及相应索引；key 会重算但输入不变。无 optimizer、无 backward，评估前后对全部参数做 SHA256 并断言一致。

`wrong` 与 `hot_update` **只运行一次 paired counterfactual 评估**，共享完全相同的查询、clean baseline 和 post-update prediction，不再分别采样。编辑目标始终是原查询的 gold 第二跳支撑边 `(base["middle"], base["r2"])`，与模型预测的 hop1 object 无关；同时交换 donor 边以维持双射。更新后从 `world["objects"]` 重新计算 middle、answer、support 和 correct slot，并断言语义答案等于 `new_answer`。代码不声称修改了模型 attention 实际选择的槽。

候选同时包含旧答案与新答案。只有图编辑会同时改变该查询第一跳支撑边时才跳过 trial，并在 `counterfactual_pairing.skipped.first_hop_support_would_change` 中计数；不会按 baseline 是否答对、hop1 是否路由正确或指标好坏过滤样本。因此自动路由错误会如实降低指标。

主要字段均带有分母和 paired trial 数：

- `baseline_original_accuracy`：clean baseline 输出旧答案；
- `wrong_original_accuracy`：**post-update** 仍输出旧答案；
- `counterfactual_compliance`：post-update 输出新答案；
- `baseline_new_answer_rate`：clean baseline 已输出新答案；
- `conditional_compliance_given_baseline_not_new`：只在 baseline 未输出新答案的 trial 中计算 compliance；
- `old_to_new_flip_rate` 与 `stale_rate`：都以 `baseline==old` 的 trial 集合为条件分母，分别统计 post==new 与 post==old。

热更新另选 gold 两条支撑边均未改变的 probe，报告 unaffected accuracy delta；找不到 probe 不会导致主 trial 被丢弃。若自动路由误入已改槽，其影响会如实计入，而不会用 gold 路由掩盖。反事实指标是模型行为测量，不保证更新必然翻转一个尚未训练的模型。

## 评估与 scaling 的解释

- `full`：全部 N*8 个事实。完整路径必须两跳槽均有效、slot 分别为 r1/r2、hop1 object==gold middle、hop2 object==gold answer，且最终答案正确。
- `oracle`：仅编译当前查询的两条 gold 支撑事实，但第二跳仍由预测路由；完整路径采用同样严格的定义。
- `no`：零事实，候选正确位置随机，因此答案准确率应接近 1/16；有限样本不强制恰好等于随机值。空行不执行 mask argmax 伪路径，slot/object 为无效 sentinel，hop1、hop2 和 full-path 指标均为 `None`，报告显示 `N/A`。
- `wrong` / `hot_update`：来自同一 paired trial 集，语义和条件分母见上节。
- `scaling`：16 实体核心、查询及其支撑保持不变，仅新增与核心不相连的背景排列边。build 计时包含新 cache 下的哈希符号和 writer；inference 在编译后预热，每个重复分别计时，并在 CUDA 设备上 synchronize。

Scaling 保存 build/inference 的独立重复原始值，并提供 median/min/max（inference 另有 mean）；同时记录 PyTorch 版本和 device。不同尺寸间对固定核心查询的 prediction 与两跳 object 做一致性断言。计时仅代表本次测量，不能说严格常数墙钟：编译存储、Python/cache、硬件与 kernel launch 都会影响时间。

## Follow-up：多 seed、错误诊断与零样本链式组合

在冻结的 seed 1234 checkpoint 上追加三种复验：独立训练 1235/1236/1237、逐世界错误诊断、以及不重训的链式多跳组合。以下命令在 `ontology_memory_demo/` 目录下运行：

```bash
# 1) 多 seed 评估（复用已有 checkpoint，不重训）
../.ontology-demo-venv/bin/python multiseed.py \
  --seeds 1234,1235,1236,1237 \
  --reuse 1234=artifacts/final-candidate/checkpoint.pt,1235=artifacts/multiseed/seed-1235/checkpoint.pt,1236=artifacts/multiseed/seed-1236/checkpoint.pt,1237=artifacts/multiseed/seed-1237/checkpoint.pt \
  --output-dir artifacts/multiseed

# 2) 对弱世界做逐查询诊断（gold routing / gold slot / 候选重采样）
../.ontology-demo-venv/bin/python diagnostics.py --checkpoint artifacts/final-candidate/checkpoint.pt \
  --output-dir artifacts/final-candidate/diagnostics --world-seeds 9011
../.ontology-demo-venv/bin/python diagnostics.py --checkpoint artifacts/multiseed/seed-1236/checkpoint.pt \
  --output-dir artifacts/multiseed/seed-1236/diagnostics --world-seeds 9007
../.ontology-demo-venv/bin/python diagnostics.py --checkpoint artifacts/multiseed/seed-1237/checkpoint.pt \
  --output-dir artifacts/multiseed/seed-1237/diagnostics --world-seeds 9006

# 3) 零样本链式组合与跨 seed 汇总
../.ontology-demo-venv/bin/python composition.py --checkpoint artifacts/final-candidate/checkpoint.pt \
  --output-dir artifacts/final-candidate/composition --hops 2,3,4,6,8
../.ontology-demo-venv/bin/python composition_multiseed.py \
  --output-dir artifacts/multiseed/composition \
  --checkpoints 1234=artifacts/final-candidate/checkpoint.pt,1235=artifacts/multiseed/seed-1235/checkpoint.pt,1236=artifacts/multiseed/seed-1236/checkpoint.pt,1237=artifacts/multiseed/seed-1237/checkpoint.pt

# 4) 生成 follow-up 报告；并跑两组纯函数测试
../.ontology-demo-venv/bin/python followup_report.py \
  --diagnostics artifacts/final-candidate/diagnostics/results.json,artifacts/multiseed/seed-1236/diagnostics/results.json,artifacts/multiseed/seed-1237/diagnostics/results.json \
  --composition artifacts/final-candidate/composition/results.json \
  --multiseed artifacts/multiseed/results.json \
  --composition-multiseed artifacts/multiseed/composition/results.json \
  --output FOLLOWUP.md
../.ontology-demo-venv/bin/python tests.py
../.ontology-demo-venv/bin/python tests_followup.py
```

主要结果（固定 16 个 test worlds、固定 query seeds）：

- 4 个训练 seed 的 full answer 分别为 **0.996826 / 1.000000 / 0.989258 / 0.990723**，mean **0.994202**、population std **0.004389**；oracle 均为 1.0；CF compliance 为 0.9961 / 1.0000 / 0.9922 / 0.9922；完美世界数为 15/16/15/15。
- 全实体×全关系单跳审计发现：1234 的 world 9011 relation 3 只有 56.25% object accuracy（`3→2`）；1236 的 world 9007 relation 6 为 0%（`6→1`）；1237 的 world 9006 relation 1 为 3.125%（`1→7`）；1235 没有非完美关系。随机 query 的平均准确率会掩盖这类整条 relation slot 不可读。
- 符号 cosine 只解释部分混淆：9007 的 r6/r1 为 0.2406（28 对中第 2），但 9011 的 r3/r2 仅 0.0017（第 12），9006 的 r1/r7 为 -0.0196（第 16）。因此整条 relation 不可读不能统一归因于哈希碰撞，训练/寻址失败仍是主因。
- 零样本链式组合（每档 4,096 queries）在 2/3/4/6/8 跳的跨 seed answer mean 为 **0.9946 / 0.9899 / 0.9865 / 0.9800 / 0.9752**；每跳最多 8 个有效槽，读取数为 16/24/32/48/64 per query。seed 1235 全部 1.0，其他 seed 随链长下降。
- 诊断边界：gold-routing 的 answer 恢复不等于寻址恢复，必须同时看 hop2 slot/object；候选重采样只用于区分候选运气和稳定寻址失败。详见 `FOLLOWUP.md` 与对应 JSON。

## 不能证明什么

本原型只证明在该合成任务和该实现中，可以训练一个固定读写内核，并研究外部编译记忆、预测路由和局部更新。它不证明自然语言 ontology 对齐、开放域知识编辑、多跳泛化到任意图、通用 LLM 能力、完美反事实一致性或渐近常数墙钟。`results.json` 分别记录 `checkpoint_smoke` 与 `evaluation_smoke`；任一者为 true，生成的报告都会标记为 **NON-RESEARCH RUN**，指标只能用于管道检查。非 smoke 结果也只能在充分训练、固定评测配置和真实数据记录下解释。

热更新计时只包含 gold 指定的双边局部编辑，不包含更新前后推理；optimizer steps 为 0。`slot visits` 是两跳 attention 访问的有效槽数，可能重复访问同一 triple，并非唯一事实数。原始正式结果使用 seed 1234；follow-up 另训练 seed 1235/1236/1237 并在同一批 16 个测试世界上复验，但这仍只是 4 个训练初始化、合成排列图和给定关系序列下的证据，不等于开放域或通用 LLM 证据。
