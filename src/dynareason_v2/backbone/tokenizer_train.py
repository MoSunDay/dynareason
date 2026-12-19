#!/usr/bin/env python3
"""Pure-functional compact 40,960 bilingual CN/EN + Shell/Code + Tool BPE tokenizer trainer (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.backbone.config import CORE_V2_SPECIAL_TOKENS  # noqa: E402

# Qwen2 / ORLM-compatible pre-tokenization regex (single digits, CJK/Latin words, whitespace runs).
QWEN2_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Held-out compression benchmark samples (strictly disjoint from procedural generator templates).
_BENCH_SAMPLES: dict[str, tuple[str, ...]] = {
    "zh_logic": (
        "若所有专家分片均通过校验且路由余弦碰撞小于零点七五，则允许原子指针切换；否则拒绝热重载并保持当前代次零中断。",
        "已知服务甲的吞吐高于服务乙，服务乙的吞吐高于服务丙，服务丁的吞吐低于服务丙。请按从快到慢排序并输出最慢节点。",
        "当前系统在只读模式下查询实体属性与多跳依赖关系，若实体已被标记软删除则必须触发级联墓碑并返回拒绝回答。",
    ),
    "en_tech": (
        "When an incremental delta patch modifies two dirty shards out of 128, copy-on-write slab reuse preserves 98.4% of resident GPU weights while switching generations atomically in under five milliseconds.",
        "The frozen reasoning backbone guarantees zero-gradient knowledge updates across every reload and rollback cycle without drifting general arithmetic or terminal tool-calling behavior.",
    ),
    "shell_tool": (
        '{"name":"run_shell","arguments":{"command":"find src/ -name \'*.py\' -type f -exec wc -l {} + | sort -n | tail -n 10"}}',
        '{"name":"run_shell","arguments":{"command":"curl -sf --noproxy \'*\' http://127.0.0.1:8091/v1/dynareason/status | python3 -m json.tool"}}',
        '{"name":"run_shell","arguments":{"command":"git status --short && git diff --name-only HEAD~1 HEAD && pytest -q tests/test_core_v2_arch.py"}}',
    ),
    "code_multi": (
        "def forward_ontology_moe_hook(h, base_ffn, params, bank, top_k=2, abstain_threshold=0.434):\n    route = route_ontology_experts(h, params['router'], bank['dynamic_keys'], top_k=top_k)\n    return h + base_ffn + torch.tanh(params['gamma']) * (rule_delta + fact_delta)\n",
        "pub fn reloadPackageBytes(mgr: *GenerationManager, raw_bytes: []const u8) !ReloadReport {\n    const gen = try stageGeneration(mgr, raw_bytes);\n    return atomicSwapActive(mgr, gen);\n}\n",
    ),
}

_ZH_VOCAB_POOL: tuple[str, ...] = (
    "人工智能", "大语言模型", "推理引擎", "知识图谱", "动态权重", "热更新", "热重载", "增量补丁", "原子切换", "显存管理",
    "专家路由", "稀疏激活", "低秩适配", "多跳推理", "反事实", "逻辑推导", "条件判断", "集合运算", "拓扑排序", "图遍历",
    "终端代理", "沙盒执行", "命令行", "文件系统", "单元测试", "集成测试", "性能压测", "吞吐量", "延迟分布", "零中断",
    "回滚机制", "故障注入", "校验和", "哈希摘要", "二进制协议", "版本号", "只读模式", "并发控制", "互斥锁", "读写分离",
    "多模态", "视觉编码", "图像块", "分辨率", "位置编码", "注意力机制", "线性注意力", "门控循环", "前馈网络", "归一化",
    "梯度裁剪", "混合精度", "词表压缩", "分词器", "上下文窗口", "思考预算", "工具调用", "返回结果", "错误处理", "异常捕获",
    "如果", "那么", "否则", "因为", "所以", "但是", "然而", "并且", "或者", "不仅", "而且", "虽然", "但是", "除非", "否则",
    "已知", "假设", "结论", "证明", "满足", "大于", "小于", "等于", "不等于", "高于", "低于", "包含", "属于", "依赖", "影响",
    "实体", "属性", "关系", "规则", "分片", "权重", "参数", "向量", "矩阵", "张量", "余弦", "相似度", "阈值", "概率", "分布",
    "系统", "服务", "节点", "集群", "端口", "接口", "协议", "请求", "响应", "状态码", "日志", "指标", "监控", "告警", "诊断",
    "代码", "函数", "变量", "类型", "结构体", "指针", "内存", "缓存", "队列", "栈", "链表", "哈希表", "二叉树", "算法", "复杂度",
    "当前", "所有", "任意", "存在", "唯一", "保持", "切换", "拒绝", "允许", "触发", "标记", "删除", "新增", "修改", "查询",
    "按照", "从快到慢", "从大到小", "排序", "输出", "最慢", "最快", "最高", "最低", "总计", "平均", "中位数", "分位数", "百分比",
    "零点", "一级", "二级", "阶段", "目标", "计划", "清单", "验收", "门禁", "闭环", "基线", "漂移", "翻转", "覆盖率", "召回率",
    "甲", "乙", "丙", "丁", "戊", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "百", "千", "万", "亿",
)

_EN_VOCAB_POOL: tuple[str, ...] = (
    "backbone", "reasoning", "frozen", "ontology", "expert", "shard", "router", "cosine", "collision", "isotropy",
    "incremental", "delta", "patch", "atomic", "pointer", "switch", "reload", "rollback", "generation", "manifest",
    "copy-on-write", "slab", "reuse", "resident", "memory", "latency", "throughput", "concurrent", "benchmark", "verification",
    "terminal", "agentic", "sandbox", "command", "pipeline", "stdout", "stderr", "exit_code", "json", "schema",
    "vision", "multimodal", "patch_embed", "merger", "rotary", "attention", "linear_attention", "swiglu", "rmsnorm", "bfloat16",
    "counterfactual", "multihop", "tombstone", "soft_delete", "abstain", "drift", "parity", "gradient", "checkpoint", "optimizer",
)

_SHELL_TEMPLATES: tuple[str, ...] = (
    '<tool_call>{{"name":"run_shell","arguments":{{"command":"{cmd}"}}}}</tool_call>\n<tool_result>{{"exit_code":{rc},"stdout":"{out}"}}</tool_result>',
    '<think>{thought}</think>\n<kb_cite>{cite}</kb_cite> {ans}',
    'bash -lc "{cmd}" && echo "status={rc}"',
    'rg -n "{pat}" src/ tests/ docs/ | head -n {n}',
    'python3 -m pytest -q tests/test_{mod}.py -k "{pat}"',
    'curl -sf http://127.0.0.1:{port}/v1/{ep} | jq -r ".{key}"',
)


def _iter_repo_texts(roots: Sequence[Path], max_files: int = 1600, max_bytes_per_file: int = 40960) -> Iterator[str]:
    exts = {".py", ".md", ".zig", ".cu", ".cuh", ".h", ".rs", ".sh", ".json", ".toml", ".txt"}
    skip_dirs = {".git", ".venv", "__pycache__", "zig-out", ".zig-cache", "target", "eval_data", "node_modules", "reports", "artifacts"}
    seen = 0
    for root in roots:
        if not root.exists():
            continue
        paths = [root] if root.is_file() else [
            Path(dp) / fn
            for dp, dns, fns in os.walk(root)
            if not dns.__setitem__(slice(None), sorted(d for d in dns if d not in skip_dirs))
            for fn in sorted(fns) if Path(fn).suffix.lower() in exts
        ]
        for p in paths:
            if seen >= max_files:
                return
            try:
                text = p.read_bytes()[:max_bytes_per_file].decode("utf-8", errors="ignore")
            except OSError:
                continue
            if text.strip():
                seen += 1
                yield text


def _iter_procedural_bilingual_corpus(count: int = 9000, seed: int = 20260601) -> Iterator[str]:
    rng = random.Random(seed)
    cmds = ("ls -la src/", "wc -l docs/v2/*.md", "git log -n 5 --oneline", "grep -rn 'def ' src/", "find . -maxdepth 3 -name '*.py' | sort", "df -h /", "nvidia-smi --query-gpu=memory.used --format=csv", "tar -czf /tmp/out.tar.gz src/", "sed -n '1,40p' README.md", "awk '{sum+=} END{print sum}'")
    for i in range(count):
        mode = i % 4
        if mode == 0:
            ws = rng.sample(_ZH_VOCAB_POOL, 10)
            yield f"{ws[0]}在{ws[1]}下执行{ws[2]}与{ws[3]}，{ws[4]}{ws[5]}{ws[6]}时{ws[7]}{ws[8]}并保证{ws[9]}（编号{i % 997}）。"
        elif mode == 1:
            ws = rng.sample(_EN_VOCAB_POOL, 9)
            yield f"During {ws[0]} {ws[1]}, the {ws[2]} {ws[3]} verifies {ws[4]} {ws[5]} under {ws[6]} {ws[7]} with {ws[8]} <= 0.{(i % 89) + 10}."
        elif mode == 2:
            tpl = _SHELL_TEMPLATES[i % len(_SHELL_TEMPLATES)]
            w1, w2 = rng.sample(_EN_VOCAB_POOL, 2)
            zh = rng.choice(_ZH_VOCAB_POOL)
            yield tpl.format(
                cmd=rng.choice(cmds), rc=0 if i % 5 else 1, out=f"{w1}={i % 128} {w2}=ok",
                thought=f"先检查{zh}与{w1}状态，再确认{w2}约束。", cite=f"shard:{w1}_{i % 32}",
                ans=f"{zh}已完成验证。", pat=w1, n=(i % 20) + 5, mod=w2.replace("-", "_"),
                port=8080 + (i % 20), ep=f"{w1}/status", key=w2,
            )
        else:
            zh_s = "".join(rng.sample(_ZH_VOCAB_POOL, 6))
            en_s = "_".join(rng.sample(_EN_VOCAB_POOL, 3))
            yield f"def check_{en_s}(x_{i % 64}: float, limit: float = 0.75) -> bool:\n    # {zh_s}\n    return (x_{i % 64} < limit) and ({i % 97} >= 0)\n"


def train_core_v2_tokenizer(
    *,
    out_dir: Path | str,
    vocab_size: int = 40960,
    extra_roots: Sequence[Path | str] = (),
    procedural_docs: int = 9000,
    min_frequency: int = 2,
) -> dict[str, Any]:
    """Train a compact 40,960 Qwen2/ORLM-compatible ByteLevel BPE tokenizer and save HuggingFace artifacts."""
    t0 = time.monotonic()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN2_SPLIT_PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        min_frequency=int(min_frequency),
        special_tokens=list(CORE_V2_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    default_roots = [
        REPO_ROOT / "src", REPO_ROOT / "docs", REPO_ROOT / "scripts", REPO_ROOT / "tests",
        Path("/root/orlm/src"), Path("/root/orlm/cuda"), Path("/root/orlm/docs"),
        Path("/root/llm-research-lab/README.md"), Path("/root/llm-research-lab/README.zh-CN.md"),
        Path("/root/llm-research-lab/agents"), Path("/root/llm-research-lab/features"), Path("/usr/local/lib/python3.13"),
    ]
    roots = [Path(r) for r in extra_roots] + [r for r in default_roots if r.exists()]

    def _corpus_iter() -> Iterator[str]:
        yield from _iter_repo_texts(roots, max_files=1400, max_bytes_per_file=36864)
        yield from _iter_procedural_bilingual_corpus(count=procedural_docs)

    tok.train_from_iterator(_corpus_iter(), trainer=trainer)
    tok_json = odir / "tokenizer.json"
    tok.save(str(tok_json))

    actual_vocab = int(tok.get_vocab_size())
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 32768,
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "added_tokens_decoder": {
            str(idx): {"content": s, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}
            for idx, s in enumerate(CORE_V2_SPECIAL_TOKENS)
        },
    }
    (odir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sha = hashlib.sha256(tok_json.read_bytes()).hexdigest()
    return {
        "out_dir": str(odir.resolve()), "tokenizer_json": str(tok_json.resolve()), "tokenizer_sha256": sha,
        "target_vocab_size": int(vocab_size), "actual_vocab_size": actual_vocab,
        "special_token_count": len(CORE_V2_SPECIAL_TOKENS), "wall_seconds": round(time.monotonic() - t0, 2),
    }


def benchmark_tokenizer_compression(
    core_v2_tok_path: Path | str,
    *,
    qwen_model_dir: Path | str | None = "/root/models/Qwen3.5-4B",
) -> dict[str, Any]:
    """Compare chars/token and token count of Core-v2 tokenizer vs Qwen3.5 across held-out domains."""
    v2_tok = Tokenizer.from_file(str(core_v2_tok_path))
    qwen_tok = Tokenizer.from_file(str(Path(qwen_model_dir) / "tokenizer.json")) if (qwen_model_dir and (Path(qwen_model_dir) / "tokenizer.json").exists()) else None
    results: dict[str, Any] = {"core_v2_vocab": v2_tok.get_vocab_size(), "qwen_vocab": qwen_tok.get_vocab_size() if qwen_tok else None, "domains": {}}
    tot_chars, tot_v2, tot_qw = 0, 0, 0
    for dom, texts in _BENCH_SAMPLES.items():
        chars = sum(len(t) for t in texts)
        n_v2 = sum(len(v2_tok.encode(t).ids) for t in texts)
        n_qw = sum(len(qwen_tok.encode(t).ids) for t in texts) if qwen_tok else 0
        tot_chars, tot_v2, tot_qw = tot_chars + chars, tot_v2 + n_v2, tot_qw + n_qw
        results["domains"][dom] = {
            "chars": chars, "core_v2_tokens": n_v2, "core_v2_chars_per_tok": round(chars / max(1, n_v2), 3),
            "qwen_tokens": n_qw if qwen_tok else None, "qwen_chars_per_tok": round(chars / max(1, n_qw), 3) if qwen_tok else None,
            "token_ratio_v2_over_qwen": round(n_v2 / max(1, n_qw), 4) if qwen_tok else None,
        }
    results["overall"] = {
        "chars": tot_chars, "core_v2_tokens": tot_v2, "core_v2_chars_per_tok": round(tot_chars / max(1, tot_v2), 3),
        "qwen_tokens": tot_qw if qwen_tok else None, "qwen_chars_per_tok": round(tot_chars / max(1, tot_qw), 3) if qwen_tok else None,
        "token_ratio_v2_over_qwen": round(tot_v2 / max(1, tot_qw), 4) if qwen_tok else None,
    }
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Train compact 40,960 DynaReason-Core-v2 BPE tokenizer.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "tokenizer"))
    ap.add_argument("--vocab-size", type=int, default=40960)
    ap.add_argument("--procedural-docs", type=int, default=9000)
    ap.add_argument("--qwen-ref", default="/root/models/Qwen3.5-4B")
    ap.add_argument("--report-json", default=str(REPO_ROOT / "reports" / "core_v2_tokenizer_bench.json"))
    args = ap.parse_args()
    meta = train_core_v2_tokenizer(out_dir=args.out_dir, vocab_size=args.vocab_size, procedural_docs=args.procedural_docs)
    bench = benchmark_tokenizer_compression(meta["tokenizer_json"], qwen_model_dir=args.qwen_ref)
    out = {"tokenizer": meta, "compression_benchmark": bench}
    rp = Path(args.report_json)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
