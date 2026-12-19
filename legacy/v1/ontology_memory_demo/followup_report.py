"""Build a follow-up report from saved diagnostics, composition, and seed runs."""

import argparse
import json
import os


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _metric(value):
    return "N/A" if value is None else "%.4f" % value


def _composition_section(results):
    lines = [
        "## 零样本链式组合（不重训）",
        "",
        "同一冻结两跳 reader 被重复调用；每一跳只使用上一跳 argmax object，"
        "不读取 gold middle。每跳最多 8 个有效槽，因此读取数随跳数线性增长。",
        "",
        "| 跳数 | Queries | Answer | 全路径地址正确 | 逐跳 object accuracy | Reads/query |",
        "|---:|---:|---:|---:|---|---:|",
    ]
    for run in results["runs"]:
        per_hop = ", ".join("%.4f" % value for value in run["per_hop_accuracy"])
        lines.append("| %d | %d | %.4f | %.4f | %s | %.0f |" % (
            run["hops"], run["queries"], run["answer_accuracy"], run["path_accuracy"],
            per_hop, run["mean_valid_triples_read_per_query"]))
    lines += [
        "",
        "这里 path 要求每一跳预测 object 都等于 gold 路径节点；answer 还要求最终候选选择正确。"
        "这是合成排列图上的链式复用，不是开放域多跳推理证明。",
        "",
    ]
    return lines


def _diagnostics_section(results):
    summary = results["summary"]
    lines = [
        "## 错误诊断（train seed %d；诊断 world %s）" % (
            results["train_seed"], ", ".join(sorted(results["world_details"]))),
        "",
        "- Full 复查：%d/%d，answer accuracy %.6f。" % (
            summary["queries"] - summary["errors"], summary["queries"],
            summary["answer_accuracy"]),
        "- 全部 %d 个错误的阶段分布：`%s`。" % (
            summary["errors"], json.dumps(summary["failure_modes"], sort_keys=True)),
        "- 错误涉及 %d 个 relation pair、%d 个 start entity；失败阶段对应 relation id：`%s`。" % (
            summary["distinct_error_pairs"], summary["distinct_error_starts"],
            json.dumps(summary["failure_stage_relation_ids"], sort_keys=True)),
        "- 失败阶段 gold→预测槽：`%s`。" % json.dumps(
            summary["failure_stage_slot_confusions"], sort_keys=True),
        "- 失败阶段 gold-logit 减最佳竞争 logit 的范围：`%s`；负值表示真实 argmax 错槽。" % (
            json.dumps(summary["failure_stage_gold_margin_ranges"], sort_keys=True)),
        "",
        "| World | Errors | Gold-routing answer | Gold-routing hop2 slot | Gold-routing hop2 object | Gold-slot scoring | 重采候选 answer | 恒错路径 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, detail in sorted(results["world_details"].items()):
        stability = detail["candidate_resampling"]
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %d/%d |" % (
            seed, detail["errors"], _metric(detail["gold_hop1_routing_accuracy"]),
            _metric(detail["gold_hop1_routing_hop2_slot_accuracy"]),
            _metric(detail["gold_hop1_routing_hop2_object_accuracy"]),
            _metric(detail["gold_slot_scoring_accuracy"]), _metric(stability["mean_accuracy"]),
            stability["always_wrong"], stability["specs"]))
    for seed, detail in sorted(results["world_details"].items()):
        exhaustive = detail["exhaustive_single_hop"]
        weak = [(relation, row) for relation, row in exhaustive["per_relation"].items()
                if row["errors"]]
        lines += ["", "World %s 全实体×全关系单跳扫描（%d queries）中的非完美关系：" % (
            seed, exhaustive["queries"]), "",
                  "| Relation | Object accuracy | Errors | Confusions |",
                  "|---:|---:|---:|---|"]
        for relation, row in weak:
            lines.append("| %s | %.4f | %d/%d | `%s` |" % (
                relation, row["object_accuracy"], row["errors"], row["queries"],
                json.dumps(row["confusions"], sort_keys=True)))
    lines += [
        "",
        "Gold routing 把 gold middle 喂给第二跳，并使用一组固定重采候选；answer 恢复不等于 "
        "slot 恢复，所以同时报告 hop2 slot/object。Gold slot 直接读正确 value，绕过 attention。"
        "这些探针不是正常推理路径。候选重采样保持 `(start,r1,r2)` 不变，"
        "用于区分候选集合运气与稳定寻址失败；按 failure mode 的明细在 JSON 中。",
        "",
    ]
    return lines


def _multiseed_section(results):
    aggregate = results["aggregate"]
    lines = [
        "## 多训练 seed 复验",
        "",
        "每个 seed 使用相同 16 个 test worlds、query seeds 和评估配置；不丢弃失败 seed。"
        "原始 seed 1234 复用冻结 checkpoint，其余 seed 独立训练。",
        "",
        "| Train seed | Full answer | Full path | Oracle | No-memory | CF compliance | Old→new flip | 完美 worlds |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for index, run in enumerate(results["runs"]):
        lines.append("| %d | %.6f | %.6f | %.4f | %.4f | %.4f | %.4f | %d/16 |" % (
            run["train_seed"], run["full"]["answer_accuracy"],
            run["full"]["full_path_accuracy"], run["oracle"]["answer_accuracy"],
            run["no"]["answer_accuracy"],
            run["counterfactual"]["wrong"]["counterfactual_compliance"],
            run["counterfactual"]["hot_update"]["old_to_new_flip_rate"],
            aggregate["perfect_worlds_per_seed"][index]))
    answer = aggregate["answer_accuracy"]
    lines += [
        "",
        "Cross-seed full answer：mean %.6f，population std %.6f，min %.6f，max %.6f。" % (
            answer["mean"], answer["std"], answer["min"], answer["max"]),
        "",
        "| Test world | Mean answer | Min | Max | 完美 seed 数 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for seed, row in sorted(aggregate["per_world_answer_accuracy"].items(), key=lambda item: int(item[0])):
        lines.append("| %s | %.4f | %.4f | %.4f | %d/%d |" % (
            seed, row["mean"], row["min"], row["max"], row["perfect_seeds"],
            aggregate["seed_count"]))
    lines += [
        "",
        "全实体×全关系单跳审计（每 seed 16×64×8=8192 queries）：",
        "",
        "| Train seed | 非完美 world/relation 数 | 最低 relation object accuracy | 弱关系明细 |",
        "|---:|---:|---:|---|",
    ]
    for seed, row in sorted(aggregate["exhaustive_single_hop"].items(), key=lambda item: int(item[0])):
        weak = "; ".join(
            "world %d r%d %.4f (%d/%d errors) %s" % (
                item["world"], item["relation"], item["object_accuracy"],
                item["errors"], item["queries"], json.dumps(item["confusions"], sort_keys=True))
            for item in row["weak_relations"]) or "none"
        lines.append("| %s | %d/%d | %s | %s |" % (
            seed, row["weak_relation_count"], row["world_relation_slots"],
            _metric(row["min_relation_object_accuracy"]), weak))
    lines += [
        "",
        "该表只支持 %d 个训练 seed 下的稳定性判断；不能外推为所有初始化或通用能力。" % (
            aggregate["seed_count"]),
        "",
    ]
    return lines


def _composition_multiseed_section(results):
    lines = [
        "## 链式组合的跨 seed 分布",
        "",
        "| 跳数 | Answer mean | Std | Min | Max | 各 seed answer |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in results["aggregate"]:
        each = ", ".join("%.4f" % value for value in row["answer_each"])
        lines.append("| %d | %.4f | %.4f | %.4f | %.4f | %s |" % (
            row["hops"], row["answer_mean"], row["answer_std"], row["answer_min"],
            row["answer_max"], each))
    lines += ["", "Seed 顺序：`%s`。" % json.dumps(
        [run["train_seed"] for run in results["runs"]]), ""]
    return lines


def build_report(diagnostics, composition, multiseed, composition_multiseed=None):
    diagnostics_runs = diagnostics if isinstance(diagnostics, list) else [diagnostics]
    lines = [
        "# Ontology Memory Demo: Follow-up Report",
        "",
        "本报告由保存的真实评估 JSON 生成。所有实验仍是 synthetic random-permutation "
        "关系图，不是自然语言 Ontology 或通用 LLM 结果。",
        "",
        "- 原始 checkpoint：`%s`" % composition["checkpoint"],
        "- 原始训练 seed / steps：`%d` / `%d`" % (
            composition["train_seed"], composition["trained_steps"]),
        "- Follow-up source SHA256：`%s`" % composition["source_sha256"],
        "- 各实验前后参数 hash 不变：diagnostics `%s`，composition `%s`，multiseed `%s`。" % (
            all(run["parameters_unchanged"] for run in diagnostics_runs),
            composition["parameters_unchanged"],
            all(run["parameters_unchanged"] for run in multiseed["runs"])),
        "",
    ]
    lines += _multiseed_section(multiseed)
    for run in diagnostics_runs:
        lines += _diagnostics_section(run)
    lines += _composition_section(composition)
    if composition_multiseed is not None:
        lines += _composition_multiseed_section(composition_multiseed)
    lines += [
        "## 结论边界",
        "",
        "这些结果把原先的单一 99.68% 数字分解为跨 seed 稳定性、具体寻址错误和链长扩展。"
        "它们不证明自然语言知识对齐、自主开放路由、任意图推理，或与训练进权重等价。"
        "反事实编辑仍使用 gold support；多跳链仍使用给定关系序列。",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", required=True,
                        help="Comma-separated diagnostics results JSON paths")
    parser.add_argument("--composition", required=True)
    parser.add_argument("--multiseed", required=True)
    parser.add_argument("--composition-multiseed", default=None)
    parser.add_argument("--output", default="ontology_memory_demo/FOLLOWUP.md")
    args = parser.parse_args()
    report = build_report(
        [_load(path) for path in args.diagnostics.split(",")],
        _load(args.composition), _load(args.multiseed),
        _load(args.composition_multiseed) if args.composition_multiseed else None)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(report)
    print("report:", args.output)


if __name__ == "__main__":
    main()
