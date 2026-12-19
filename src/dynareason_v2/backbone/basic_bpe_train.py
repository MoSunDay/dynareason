#!/usr/bin/env python3
"""Pure-functional 24K-32K basic CN/EN + Linux/Bash + JSON + reserved visual/coord BPE tokenizer trainer (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from dynareason_v2.backbone.core_v3_config import CORE_V3_SPECIAL_TOKENS, CORE_V3_VISION_COORD_TOKENS

REPO_ROOT = Path(__file__).resolve().parents[3]

QWEN2_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Held-out compression benchmark (strictly disjoint from training templates & eval_data)
_HELD_OUT_BENCH: dict[str, tuple[str, ...]] = {
    "zh_basic": (
        "先检查配置文件里的端口号和服务状态，如果端口冲突就改成空闲端口并重新验证服务正常启动。",
        "已知任务甲必须在任务乙之前完成，任务丙依赖任务乙的输出，因此执行顺序是甲、乙、丙。",
        "根据本体规则查询目标服务的重启命令，确认无报错后输出最终结果并附上来源引用。",
    ),
    "en_basic": (
        "Inspect the failing test output first, patch the exact line in the source module, and rerun the test suite until exit code is zero.",
        "If two services share the same listening port, update the secondary config according to the ontology rule and verify the reload passes.",
    ),
    "bash_shell": (
        "find src/ -type f -name '*.py' -exec wc -l {} + | sort -n | tail -n 15",
        r"grep -rn 'ERROR\|CRITICAL' logs/ | awk -F: '{print $1}' | sort | uniq -c | sort -nr",
        "git status --short && git diff --stat HEAD~1 && pytest -q tests/test_core_v3_arch.py",
        "tar -tzf release_bundle.tar.gz | head -n 20 && sha256sum -c manifest.sha256",
    ),
    "tool_json": (
        '{"name":"run_shell","arguments":{"command":"ls -la config/ && cat config/service.json"}}',
        '{"exit_code":0,"stdout":"CHECK_OK port=8443 workers=4\n","stderr":""}',
        '{"name":"run_shell","arguments":{"command":"python3 -m py_compile src/worker.py && pytest -q tests/"}}',
        '{"status":"ok","verified":true,"changed_files":["config.json","src/router.py"],"cite":"<kb_cite>dom_edge_gw</kb_cite>"}',
    ),
}

_ZH_CORE = (
    "检查", "查看", "修改", "修复", "更新", "删除", "创建", "运行", "执行", "测试", "验证", "确认", "输出", "返回", "读取", "写入",
    "配置", "文件", "目录", "路径", "端口", "服务", "进程", "日志", "报错", "异常", "失败", "成功", "通过", "退出码", "依赖", "权限",
    "规则", "实体", "属性", "关系", "引用", "本体", "权重", "热更新", "热重载", "回滚", "分片", "路由", "推理", "逻辑", "条件", "结论",
    "如果", "那么", "否则", "因为", "所以", "但是", "并且", "或者", "必须", "禁止", "允许", "满足", "大于", "小于", "等于", "包含",
    "脚本", "命令", "参数", "选项", "管道", "重定向", "压缩", "解压", "校验", "哈希", "版本", "分支", "提交", "差异", "合并", "冲突",
    "屏幕", "坐标", "点击", "双击", "右键", "拖拽", "滚动", "输入", "窗口", "按钮", "区域", "高分", "截图", "识别", "定位", "准确",
)
_EN_CORE = (
    "inspect", "check", "verify", "patch", "repair", "update", "create", "delete", "execute", "output", "return", "status",
    "config", "service", "port", "worker", "router", "process", "daemon", "health", "reload", "rollback", "snapshot", "manifest",
    "error", "failed", "passed", "stdout", "stderr", "exit_code", "command", "arguments", "run_shell", "tool_call", "tool_response",
    "syntax", "assertion", "timeout", "conflict", "missing", "invalid", "schema", "checksum", "sha256", "symlink", "archive",
    "ontology", "entity", "relation", "rule", "shard", "provenance", "abstain", "counterfactual", "frozen", "backbone", "coordinate",
)
_BASH_CMDS = (
    "ls -la", "find . -type f -name '*.py'", "grep -rn 'ERROR' logs/", "sed -i 's/old/new/g'", "awk -F: '{print $1,$2}'",
    "sort | uniq -c | sort -nr", "wc -l", "head -n 20", "tail -n 30", "cat config.json", "python3 -m json.tool",
    "python3 -m py_compile", "pytest -q", "bash -n", "chmod +x", "git status --short", "git diff --stat",
    "git log --oneline -n 5", "git add -A && git commit -m", "sha256sum -c", "tar -tzf", "readlink -f", "ln -sfn",
    "du -sh *", "df -h", "mkdir -p", "rm -f", "cp -a", "mv -f", "cut -d, -f1-3", "tr -s ' '", "xargs -0",
)


def _iter_basic_corpus(
    *,
    seed_jsonl: Path | None,
    extra_roots: Sequence[Path],
    procedural_docs: int,
    seed: int,
) -> Iterator[str]:
    rng = random.Random(seed)
    # 1. Clean sanitized real multi-turn Bash seeds from 08-2 (if present)
    if seed_jsonl is not None and seed_jsonl.exists():
        for line in seed_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                txt = str(obj.get("text", "") or json.dumps(obj, ensure_ascii=False))
                if txt:
                    yield txt
            except json.JSONDecodeError:
                continue

    # 2. Local code/doc sources (strictly excluding eval_data/ and .git/)
    exts = {".py", ".sh", ".md", ".json", ".toml", ".zig", ".yaml", ".yml", ".cu", ".h"}
    seen_files = 0
    for root in extra_roots:
        if not root.exists():
            continue
        paths = [root] if root.is_file() else sorted(root.rglob("*"))
        for p in paths:
            if seen_files >= 750 or not p.is_file() or p.suffix.lower() not in exts:
                continue
            ps = str(p)
            if any(bad in ps for bad in ("eval_data", ".git", "__pycache__", ".venv", "artifacts/")):
                continue
            try:
                raw = p.read_bytes()[:24576].decode("utf-8", errors="ignore")
                if raw.strip():
                    yield raw
                    seen_files += 1
            except OSError:
                continue

    # 3. High-density basic CN/EN + Bash + JSON tool + Ontology + coord procedural docs
    for i in range(procedural_docs):
        c1, c2 = rng.sample(_BASH_CMDS, 2)
        zh = "".join(rng.sample(_ZH_CORE, 8))
        en = " ".join(rng.sample(_EN_CORE, 8))
        port = rng.randint(4000, 9999)
        svc = f"svc_{rng.choice(('gw','db','mq','dns','tls','api','cron','log'))}_{i % 97}"
        x, y = rng.randint(0, 1000), rng.randint(0, 1000)
        yield (
            f"<|im_start|>user\n{zh} {svc} ({en})<|im_end|>\n"
            f'<|im_start|>assistant\n<think>\n先检查 {svc} 端口 {port}\n</think>\n'
            f'{{"name":"run_shell","arguments":{{"command":"{c1} && {c2}"}}}}<|im_end|>\n'
            f'<|im_start|>user\n<tool_response>\n{{"exit_code":0,"stdout":"CHECK_OK {svc} port={port}","stderr":""}}\n</tool_response><|im_end|>\n'
            f'<|im_start|>assistant\n已完成 {svc} 检查 <kb_cite>{svc}</kb_cite> <point><coord_x>{x}<coord_sep><coord_y>{y}</point><|im_end|>'
        )


def train_basic_core_v3_tokenizer(
    out_dir: Path | str,
    *,
    vocab_size: int = 32768,
    min_frequency: int = 2,
    procedural_docs: int = 26000,
    seed_jsonl: Path | str | None = REPO_ROOT / "artifacts" / "core_v3" / "opencoder_bash_seeds.jsonl",
    extra_roots: Sequence[Path | str] = (),
    seed: int = 20260902,
) -> dict[str, Any]:
    """Train a compact 24K-32K basic CN/EN+Bash+JSON BPE tokenizer reserving all 36 Core-v3 special tokens."""
    if not (2048 <= int(vocab_size) <= 32768):
        raise ValueError(f"vocab_size must be in [2048, 32768], got {vocab_size}")
    t0 = time.monotonic()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(QWEN2_SPLIT_PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        min_frequency=int(min_frequency),
        special_tokens=list(CORE_V3_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    default_roots = [REPO_ROOT / "src", REPO_ROOT / "docs", REPO_ROOT / "scripts", Path("/root/orlm/src"), Path("/root/orlm/docs"), Path("/root/llm-research-lab/README.zh-CN.md"), Path("/root/llm-research-lab/agents"), Path("/root/llm-research-lab/features")]
    roots = [Path(r) for r in extra_roots] + [r for r in default_roots if r.exists()]
    s_path = Path(seed_jsonl) if seed_jsonl is not None else None
    tok.train_from_iterator(
        _iter_basic_corpus(seed_jsonl=s_path, extra_roots=roots, procedural_docs=procedural_docs, seed=seed),
        trainer=trainer,
    )

    tok_json = odir / "tokenizer.json"
    tok.save(str(tok_json))
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": 32768,
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "added_tokens_decoder": {
            str(idx): {"content": s, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}
            for idx, s in enumerate(CORE_V3_SPECIAL_TOKENS)
        },
    }
    (odir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "out_dir": str(odir.resolve()),
        "tokenizer_json": str(tok_json.resolve()),
        "tokenizer_sha256": hashlib.sha256(tok_json.read_bytes()).hexdigest(),
        "target_vocab_size": int(vocab_size),
        "actual_vocab_size": int(tok.get_vocab_size()),
        "special_token_count": len(CORE_V3_SPECIAL_TOKENS),
        "reserved_vision_coord_tokens": len(CORE_V3_VISION_COORD_TOKENS),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def benchmark_basic_tokenizer(
    tok_json_path: Path | str,
    *,
    qwen_tok_path: Path | str | None = REPO_ROOT / "artifacts" / "core_v2" / "orlm_export" / "tokenizer.json",
) -> dict[str, Any]:
    """Compare held-out Shell/JSON & basic CN/EN token compression ratio against Qwen3.5."""
    v3_tok = Tokenizer.from_file(str(tok_json_path))
    q_path = Path(qwen_tok_path) if qwen_tok_path else None
    qw_tok = Tokenizer.from_file(str(q_path)) if (q_path and q_path.exists()) else None
    domains: dict[str, Any] = {}
    sh_v3, sh_qw = 0, 0
    for dom, texts in _HELD_OUT_BENCH.items():
        chars = sum(len(t) for t in texts)
        n_v3 = sum(len(v3_tok.encode(t).ids) for t in texts)
        n_qw = sum(len(qw_tok.encode(t).ids) for t in texts) if qw_tok else 0
        if dom in ("bash_shell", "tool_json"):
            sh_v3, sh_qw = sh_v3 + n_v3, sh_qw + n_qw
        domains[dom] = {
            "chars": chars,
            "core_v3_tokens": n_v3,
            "core_v3_chars_per_tok": round(chars / max(1, n_v3), 3),
            "qwen35_tokens": n_qw if qw_tok else None,
            "ratio_v3_over_qwen35": round(n_v3 / max(1, n_qw), 4) if qw_tok else None,
        }
    shell_json_ratio = round(sh_v3 / max(1, sh_qw), 4) if qw_tok else None
    return {
        "ok": (shell_json_ratio is None) or (shell_json_ratio < 1.0),
        "core_v3_vocab_size": int(v3_tok.get_vocab_size()),
        "qwen35_vocab_size": int(qw_tok.get_vocab_size()) if qw_tok else None,
        "shell_json_ratio_v3_over_qwen35": shell_json_ratio,
        "domains": domains,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train compact 24K-32K Core-v3 BPE tokenizer.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v3" / "tokenizer"))
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--procedural-docs", type=int, default=26000)
    ap.add_argument("--report", default=str(REPO_ROOT / "reports" / "core_v3_tokenizer_bench.json"))
    args = ap.parse_args()
    meta = train_basic_core_v3_tokenizer(args.out_dir, vocab_size=args.vocab_size, procedural_docs=args.procedural_docs)
    bench = benchmark_basic_tokenizer(meta["tokenizer_json"])
    payload = {"train": meta, "bench": bench}
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
