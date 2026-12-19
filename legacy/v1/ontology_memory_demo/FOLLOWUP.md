# Ontology Memory Demo: Follow-up Report

本报告由保存的真实评估 JSON 生成。所有实验仍是 synthetic random-permutation 关系图，不是自然语言 Ontology 或通用 LLM 结果。

- 原始 checkpoint：`/root/llm-research-lab/ontology_memory_demo/artifacts/final-candidate/checkpoint.pt`
- 原始训练 seed / steps：`1234` / `10000`
- Follow-up source SHA256：`29577507b5652d9b086908d49e254dc673dca8ee29ce5c2019fc445d1a5484f0`
- 各实验前后参数 hash 不变：diagnostics `True`，composition `True`，multiseed `True`。

## 多训练 seed 复验

每个 seed 使用相同 16 个 test worlds、query seeds 和评估配置；不丢弃失败 seed。原始 seed 1234 复用冻结 checkpoint，其余 seed 独立训练。

| Train seed | Full answer | Full path | Oracle | No-memory | CF compliance | Old→new flip | 完美 worlds |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 0.996826 | 0.994873 | 1.0000 | 0.0671 | 0.9961 | 1.0000 | 15/16 |
| 1235 | 1.000000 | 1.000000 | 1.0000 | 0.0671 | 1.0000 | 1.0000 | 16/16 |
| 1236 | 0.989258 | 0.984375 | 1.0000 | 0.0671 | 0.9922 | 1.0000 | 15/16 |
| 1237 | 0.990723 | 0.986572 | 1.0000 | 0.0671 | 0.9922 | 0.9961 | 15/16 |

Cross-seed full answer：mean 0.994202，population std 0.004389，min 0.989258，max 1.000000。

| Test world | Mean answer | Min | Max | 完美 seed 数 |
|---:|---:|---:|---:|---:|
| 9000 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9001 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9002 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9003 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9004 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9005 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9006 | 0.9629 | 0.8516 | 1.0000 | 3/4 |
| 9007 | 0.9570 | 0.8281 | 1.0000 | 3/4 |
| 9008 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9009 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9010 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9011 | 0.9873 | 0.9492 | 1.0000 | 3/4 |
| 9012 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9013 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9014 | 1.0000 | 1.0000 | 1.0000 | 4/4 |
| 9015 | 1.0000 | 1.0000 | 1.0000 | 4/4 |

全实体×全关系单跳审计（每 seed 16×64×8=8192 queries）：

| Train seed | 非完美 world/relation 数 | 最低 relation object accuracy | 弱关系明细 |
|---:|---:|---:|---|
| 1234 | 1/128 | 0.5625 | world 9011 r3 0.5625 (28/64 errors) {"3->2": 29} |
| 1235 | 0/128 | 1.0000 | none |
| 1236 | 1/128 | 0.0000 | world 9007 r6 0.0000 (64/64 errors) {"6->1": 64} |
| 1237 | 1/128 | 0.0312 | world 9006 r1 0.0312 (62/64 errors) {"1->7": 64} |

该表只支持 4 个训练 seed 下的稳定性判断；不能外推为所有初始化或通用能力。

## 错误诊断（train seed 1234；诊断 world 9011）

- Full 复查：4083/4096，answer accuracy 0.996826。
- 全部 13 个错误的阶段分布：`{"hop1_object": 10, "hop2_slot": 3}`。
- 错误涉及 8 个 relation pair、10 个 start entity；失败阶段对应 relation id：`{"3": 13}`。
- 失败阶段 gold→预测槽：`{"hop1_object": {"3->2": 10}, "hop2_slot": {"3->2": 3}}`。
- 失败阶段 gold-logit 减最佳竞争 logit 的范围：`{"hop1_object": {"max": -0.03169560432434082, "mean": -0.14017292261123657, "min": -0.25907087326049805}, "hop2_slot": {"max": -0.25907087326049805, "mean": -0.26961398124694824, "min": -0.29070019721984863}}`；负值表示真实 argmax 错槽。

| World | Errors | Gold-routing answer | Gold-routing hop2 slot | Gold-routing hop2 object | Gold-slot scoring | 重采候选 answer | 恒错路径 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9011 | 13 | 1.0000 | 0.7692 | 0.7692 | 1.0000 | 0.1731 | 10/13 |

World 9011 全实体×全关系单跳扫描（512 queries）中的非完美关系：

| Relation | Object accuracy | Errors | Confusions |
|---:|---:|---:|---|
| 3 | 0.5625 | 28/64 | `{"3->2": 29}` |

Gold routing 把 gold middle 喂给第二跳，并使用一组固定重采候选；answer 恢复不等于 slot 恢复，所以同时报告 hop2 slot/object。Gold slot 直接读正确 value，绕过 attention。这些探针不是正常推理路径。候选重采样保持 `(start,r1,r2)` 不变，用于区分候选集合运气与稳定寻址失败；按 failure mode 的明细在 JSON 中。

## 错误诊断（train seed 1236；诊断 world 9007）

- Full 复查：4052/4096，answer accuracy 0.989258。
- 全部 44 个错误的阶段分布：`{"hop1_object": 36, "hop2_slot": 8}`。
- 错误涉及 12 个 relation pair、34 个 start entity；失败阶段对应 relation id：`{"6": 44}`。
- 失败阶段 gold→预测槽：`{"hop1_object": {"6->1": 36}, "hop2_slot": {"6->1": 8}}`。
- 失败阶段 gold-logit 减最佳竞争 logit 的范围：`{"hop1_object": {"max": -0.328768253326416, "mean": -0.9951169855064816, "min": -1.7601299285888672}, "hop2_slot": {"max": -0.6468071937561035, "mean": -0.9579723030328751, "min": -1.1254558563232422}}`；负值表示真实 argmax 错槽。

| World | Errors | Gold-routing answer | Gold-routing hop2 slot | Gold-routing hop2 object | Gold-slot scoring | 重采候选 answer | 恒错路径 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9007 | 44 | 0.8182 | 0.7273 | 0.7273 | 1.0000 | 0.0994 | 37/44 |

World 9007 全实体×全关系单跳扫描（512 queries）中的非完美关系：

| Relation | Object accuracy | Errors | Confusions |
|---:|---:|---:|---|
| 6 | 0.0000 | 64/64 | `{"6->1": 64}` |

Gold routing 把 gold middle 喂给第二跳，并使用一组固定重采候选；answer 恢复不等于 slot 恢复，所以同时报告 hop2 slot/object。Gold slot 直接读正确 value，绕过 attention。这些探针不是正常推理路径。候选重采样保持 `(start,r1,r2)` 不变，用于区分候选集合运气与稳定寻址失败；按 failure mode 的明细在 JSON 中。

## 错误诊断（train seed 1237；诊断 world 9006）

- Full 复查：4058/4096，answer accuracy 0.990723。
- 全部 38 个错误的阶段分布：`{"hop1_object": 22, "hop2_slot": 16}`。
- 错误涉及 13 个 relation pair、29 个 start entity；失败阶段对应 relation id：`{"1": 38}`。
- 失败阶段 gold→预测槽：`{"hop1_object": {"1->7": 22}, "hop2_slot": {"1->7": 16}}`。
- 失败阶段 gold-logit 减最佳竞争 logit 的范围：`{"hop1_object": {"max": -0.09419751167297363, "mean": -1.0361418290571733, "min": -1.326948642730713}, "hop2_slot": {"max": -0.09419751167297363, "mean": -0.9879498556256294, "min": -1.8023414611816406}}`；负值表示真实 argmax 错槽。

| World | Errors | Gold-routing answer | Gold-routing hop2 slot | Gold-routing hop2 object | Gold-slot scoring | 重采候选 answer | 恒错路径 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9006 | 38 | 0.7105 | 0.5000 | 0.5000 | 1.0000 | 0.1842 | 25/38 |

World 9006 全实体×全关系单跳扫描（512 queries）中的非完美关系：

| Relation | Object accuracy | Errors | Confusions |
|---:|---:|---:|---|
| 1 | 0.0312 | 62/64 | `{"1->7": 64}` |

Gold routing 把 gold middle 喂给第二跳，并使用一组固定重采候选；answer 恢复不等于 slot 恢复，所以同时报告 hop2 slot/object。Gold slot 直接读正确 value，绕过 attention。这些探针不是正常推理路径。候选重采样保持 `(start,r1,r2)` 不变，用于区分候选集合运气与稳定寻址失败；按 failure mode 的明细在 JSON 中。

## 零样本链式组合（不重训）

同一冻结两跳 reader 被重复调用；每一跳只使用上一跳 argmax object，不读取 gold middle。每跳最多 8 个有效槽，因此读取数随跳数线性增长。

| 跳数 | Queries | Answer | 全路径地址正确 | 逐跳 object accuracy | Reads/query |
|---:|---:|---:|---:|---|---:|
| 2 | 4096 | 0.9963 | 0.9927 | 0.9966, 0.9927 | 16 |
| 3 | 4096 | 0.9934 | 0.9905 | 0.9968, 0.9934, 0.9905 | 24 |
| 4 | 4096 | 0.9910 | 0.9893 | 0.9971, 0.9937, 0.9912, 0.9893 | 32 |
| 6 | 4096 | 0.9846 | 0.9817 | 0.9956, 0.9929, 0.9893, 0.9868, 0.9841, 0.9817 | 48 |
| 8 | 4096 | 0.9775 | 0.9741 | 0.9937, 0.9893, 0.9858, 0.9836, 0.9810, 0.9788, 0.9771, 0.9744 | 64 |

这里 path 要求每一跳预测 object 都等于 gold 路径节点；answer 还要求最终候选选择正确。这是合成排列图上的链式复用，不是开放域多跳推理证明。

## 链式组合的跨 seed 分布

| 跳数 | Answer mean | Std | Min | Max | 各 seed answer |
|---:|---:|---:|---:|---:|---|
| 2 | 0.9946 | 0.0039 | 0.9902 | 1.0000 | 0.9963, 1.0000, 0.9917, 0.9902 |
| 3 | 0.9899 | 0.0072 | 0.9827 | 1.0000 | 0.9934, 1.0000, 0.9827, 0.9836 |
| 4 | 0.9865 | 0.0095 | 0.9775 | 1.0000 | 0.9910, 1.0000, 0.9775, 0.9775 |
| 6 | 0.9800 | 0.0135 | 0.9658 | 1.0000 | 0.9846, 1.0000, 0.9695, 0.9658 |
| 8 | 0.9752 | 0.0157 | 0.9614 | 1.0000 | 0.9775, 1.0000, 0.9619, 0.9614 |

Seed 顺序：`[1234, 1235, 1236, 1237]`。

## 结论边界

这些结果把原先的单一 99.68% 数字分解为跨 seed 稳定性、具体寻址错误和链长扩展。它们不证明自然语言知识对齐、自主开放路由、任意图推理，或与训练进权重等价。反事实编辑仍使用 gold support；多跳链仍使用给定关系序列。
