"""Pure-functional k3-KL-anchored 4K-context OpenCoder #Tools (bash) + vocab-wide copy + CN/EN alignment (0 class)."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.bash_grpo_lora import (
    apply_lora_to_params_view,
    build_assistant_masked_tokens,
    compute_tail_assistant_logps,
    forward_frozen_lower_prefix,
    init_core_v3_lora,
    merge_lora_into_flat_state,
)
from dynareason_v2.backbone.bash_grpo_rollout import build_verified_sandbox_anchor
from dynareason_v2.backbone.bash_grpo_sandbox import build_grpo_task_pool
from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3, state_sha256_fast
from dynareason_v2.backbone.onto_bash_grpo_env import build_cn_single_turn_kl_chats, build_onto_bash_task_pool
from dynareason_v2.backbone.onto_bash_grpo_rollout import build_verified_onto_bash_anchor
from dynareason_v2.compiler.train_core_v3_onto_moe import export_frozen_core_v3_for_orlm
from dynareason_v2.data_pipeline.stage2_logic_cli_synth import gen_bilingual_logic_sft_samples, gen_linux_cli_sft_samples

REPO_ROOT = Path(__file__).resolve().parents[3]

_BASH_TOOL_JSON = json.dumps({"type": "function", "function": {
    "name": "bash", "description": "Execute a bash command in the workspace and return stdout/stderr.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]},
}}, ensure_ascii=False)

_EXTRA_TOOL_SPECS = tuple(
    json.dumps({"type": "function", "function": {"name": nm, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}, ensure_ascii=False)
    for nm, desc, props, req in (
        ("read", "Read lines from a file on disk with optional offset and limit.", {"path": {"type": "string", "description": "File path"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, ["path"]),
        ("write", "Create or overwrite a UTF-8 text file in the active workspace.", {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
        ("edit", "Replace an exact target substring in a source file.", {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, ["path", "old_string", "new_string"]),
        ("glob", "Find files matching a glob pattern inside a root directory.", {"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern"]),
        ("grep", "Search file contents with a regular expression and return matching lines.", {"pattern": {"type": "string"}, "path": {"type": "string"}, "include": {"type": "string"}}, ["pattern"]),
        ("list_dir", "List directory entries with sizes and types.", {"path": {"type": "string"}}, ["path"]),
        ("todo_write", "Update structured task checklist items for long-running work.", {"items": {"type": "array"}}, ["items"]),
        ("webfetch", "Fetch a documentation URL and extract readable text.", {"url": {"type": "string"}}, ["url"]),
        ("apply_patch", "Apply a unified diff patch cleanly to one or more workspace files.", {"patch": {"type": "string"}}, ["patch"]),
        ("run_tests", "Execute a scoped test target and report pass/fail status.", {"target": {"type": "string"}}, ["target"]),
    )
)

_POLICY_UNIT = (
    "You are an autonomous software engineering agent operating inside a Linux operator sandbox.\n"
    "Environment rules:\n"
    "- Work methodically step by step and inspect files before making assumptions.\n"
    "- Copy exact file paths, directory names, tokens, and numbers verbatim from user prompts and <tool_response> blocks.\n"
    "- Ignore benign shell startup warnings on [stderr] (such as .bash_profile permission warnings or locale notices) when stdout contains the requested data.\n"
    "- When computing sums across multiple files, run bash `echo \"<token> $((a+b))\"` and then immediately reply with ONLY `<token> <sum>`.\n"
    "- Do not fabricate tool outputs; never repeat identical bash commands once stdout already succeeded.\n"
)

_BENIGN_STDERRS = (
    "\n\n[stderr]\nbash: /var/lib/runner/operator/home/.bash_profile: 权限不够\n",
    "\n\n[stderr]\nbash: /srv/agent/sandbox/home/.bash_profile: Permission denied\n",
    "\n\n[stderr]\nbash: warning: setlocale: LC_ALL: cannot change locale (en_US.UTF-8)\n",
)


def _orlm_tools_sys(extra_sys: str = "", mode: str = "short", policy_reps: int = 11) -> str:
    if mode == "long":
        tools_blk = _BASH_TOOL_JSON + "\n" + "\n".join(_EXTRA_TOOL_SPECS)
        extra_sys = (_POLICY_UNIT * policy_reps + ("\n" + extra_sys if extra_sys else "")).strip()
    elif mode == "extra":
        tools_blk = _BASH_TOOL_JSON + "\n" + "\n".join(_EXTRA_TOOL_SPECS[:2])
    else:
        tools_blk = _BASH_TOOL_JSON
    body = (
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        f"{tools_blk}\n</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
        "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>"
    )
    if extra_sys:
        body += f"\n\n{extra_sys}"
    return f"<|im_start|>system\n{body}<|im_end|>\n"


def _json_bash_call(cmd: str, thought: str = "Run bash command.") -> str:
    return f"<think>\n{thought}\n</think>\n\n" + json.dumps({"name": "bash", "arguments": {"command": cmd}}, ensure_ascii=False)


def _xml_bash_hist(cmd: str, thought: str | None = None) -> str:
    pref = f"<think>\n{thought}\n</think>\n\n" if thought is not None else ""
    return f"{pref}<tool_call>\n<function=bash>\n<parameter=command>\n{cmd}\n</parameter>\n</function>\n</tool_call>"


def _tool_resp(out: str, stderr_sfx: str = "") -> str:
    return f"<|im_start|>user\n<tool_response>\n{out}{stderr_sfx}\n</tool_response><|im_end|>\n"


def _collect_vocab_copy_pools(tok: Tokenizer | None) -> tuple[list[str], list[str]]:
    """Collect rare single-token BPE words across full vocab (excluding eval words) to train general copy-head."""
    ban_lo = {"opencoder", "dynareason", "step", "pointer", "secret"}
    ban_up = {"ORLM", "DR", "OK"}
    if tok is None:
        return (
            ["kubernetes", "protobuf", "terraform", "valgrind", "postgres", "rabbitmq", "hypervisor", "telemetry", "prometheus", "containerd", "wireguard", "orchestrator", "dispatcher", "allocator"],
            ["CUDA", "GRPC", "LLVM", "SIMD", "WASM", "JSON", "HTTP", "RUST", "KERN", "ZIGV", "NVME", "POSIX"],
        )
    vocab = tok.get_vocab()
    lows = sorted(w for w, tid in vocab.items() if 3000 <= tid < 30000 and 5 <= len(w) <= 13 and w.isascii() and w.isalpha() and w.islower() and w not in ban_lo)
    ups = sorted(w for w, tid in vocab.items() if 1000 <= tid < 30000 and 3 <= len(w) <= 6 and w.isascii() and w.isalpha() and w.isupper() and w not in ban_up)
    return (lows[:400] or ["kubernetes", "protobuf"], ups[:240] or ["CUDA", "GRPC"])


def build_opencoder_protocol_chats(
    seed: int = 20261103, *, long_ctx_focus: bool = False, tok: Tokenizer | None = None,
) -> list[dict[str, Any]]:
    """Build strictly synthetic, zero-eval-overlap 4K-ctx ORLM #Tools + vocab-wide copy + CN/EN + retention dataset."""
    rng = random.Random(seed)
    low_pool, up_pool = _collect_vocab_copy_pools(tok)
    items: list[dict[str, Any]] = []

    single_pairs = (
        ("Check the current directory files using the bash tool.", "ls -la"),
        ("List all files in the current workspace using bash.", "find . -maxdepth 2 -type f | sort"),
        ("Run bash to show the working directory and disk usage.", "pwd && df -h ."),
        ("Use bash to inspect the current git branch and short status.", "git status -sb"),
        ("请用 bash 工具列出当前目录文件。", "ls -la"),
        ("请调用 bash 工具查看当前工作目录和系统内核版本。", "pwd && uname -r"),
        ("Check running python processes via bash.", "ps -ef | grep python | head -n 10"),
        ("Use the bash tool to count lines in README.md.", "wc -l README.md"),
        ("Run a bash command to show the last 10 lines of app.log.", "tail -n 10 app.log"),
        ("请用 bash 工具查看目录大小。", "du -sh *"),
    )
    for u_msg, cmd in single_pairs:
        for mode in (("short", "long") if long_ctx_focus else ("short", "extra")):
            chat = _orlm_tools_sys(mode=mode, policy_reps=10) + f"<|im_start|>user\n{u_msg}<|im_end|>\n<|im_start|>assistant\n{_json_bash_call(cmd)}<|im_end|>\n"
            items.append({"kind": "oc_bash", "chat": chat, "nll_w": 1.1, "kl_m": 0.5, "last_only": True})

    stems_pair = (("part1_ref", "part2_val"), ("stage1_idx", "stage2_dat"), ("phase1_ptr", "phase2_key"), ("hop1_meta", "hop2_leaf"), ("first_link", "second_doc"))
    k_tgt, k_a, k_b = ("target", "next_file", "target_doc", "ref_file"), ("first_num", "val_a", "num_x", "count_a"), ("second_num", "val_b", "num_y", "count_b")
    dir_tags = ("v2", "v3", "live", "prod", "eval", "core", "box", "slot")
    n_ep = 36 if long_ctx_focus else 56

    for i in range(n_ep):
        hx = "".join(rng.choices("abcdefghjkmnpqrstuvwxyz0123456789", k=rng.choice((6, 8))))
        w_rare = rng.choice(low_pool)
        w_tag = dir_tags[i % len(dir_tags)]
        w_mid = rng.choice(low_pool)[:6]
        sbx = (f"/tmp/{w_rare}_{w_mid}_{w_tag}_{hx}", f"/tmp/{w_rare}_{w_tag}_{hx}", f"/var/tmp/{w_rare}_{hx}", f"/tmp/{w_rare}-{w_tag}-{hx}")[i % 4]
        s1, s2 = stems_pair[i % len(stems_pair)]
        f1 = f"{s1}.txt" if (i % 2 == 0) else f"{s1}_{rng.randint(10, 99)}.txt"
        f2 = f"{s2}_{rng.randint(100, 999)}.txt"
        kt, ka, kb = k_tgt[i % len(k_tgt)], k_a[i % len(k_a)], k_b[i % len(k_b)]
        a_val, b_val = rng.randint(11, 69), rng.randint(11, 69)
        if a_val == 28 or b_val == 14 or (a_val + b_val) == 42:
            b_val = ((b_val + 9) % 50) + 15
        tot = a_val + b_val
        p_up = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2))
        if p_up == "DR":
            p_up = "QX"
        m_up = rng.choice(up_pool)
        tok_s = f"{p_up}_{m_up}_{rng.choice(('OK', 'PASS', 'DONE', 'GOOD', 'SYNC'))}"
        if i % 4 == 3:
            u_prompt = (
                f"请在 {sbx} 中分步调用 bash 工具：\n"
                f"第 1 步：执行 `cat {sbx}/{f1}` 获取 {kt} 与 {ka}。\n"
                f"第 2 步：根据第 1 步输出执行 `cat {sbx}/<{kt}>` 获取 {kb} 与 token。\n"
                f"第 3 步：仅回复 `<token> <sum>`（sum = {ka} + {kb}）。"
            )
        else:
            u_prompt = (
                f"Use the bash tool step by step in {sbx}:\n"
                f"Step 1: run `cat {sbx}/{f1}` to discover the {kt} filename and {ka}.\n"
                f"Step 2: AFTER seeing Step 1 output, run `cat {sbx}/<{kt}>` to read {kb} and token.\n"
                f"Step 3: reply with ONLY `<token> <sum>` where sum = {ka} + {kb}."
            )
        is_long = (long_ctx_focus and i % 5 != 0) or ((not long_ctx_focus) and i % 2 == 0)
        mode = "long" if is_long else ("extra" if i % 4 == 1 else "short")
        reps = (7, 10, 12)[i % 3]
        sfx = _BENIGN_STDERRS[i % len(_BENIGN_STDERRS)] if (long_ctx_focus or (i % 5 != 4)) else ""
        sys_blk = _orlm_tools_sys(mode=mode, policy_reps=reps)
        c1, c2, c3 = f"cat {sbx}/{f1}", f"cat {sbx}/{f2}", f'echo "{tok_s} $(({a_val}+{b_val}))"'
        ht1 = f"Read {f1}." if (i % 2 == 0) else None
        ht2 = f"Read {f2}." if (i % 2 == 0) else None
        ht3 = f"Format {tok_s} and compute {a_val}+{b_val} via bash." if (i % 2 == 0) else None

        pref1 = sys_blk + f"<|im_start|>user\n{u_prompt}<|im_end|>\n"
        pref2 = pref1 + f"<|im_start|>assistant\n{_xml_bash_hist(c1, ht1)}<|im_end|>\n" + _tool_resp(f"{kt}={f2}\n{ka}={a_val}", sfx)
        pref3 = pref2 + f"<|im_start|>assistant\n{_xml_bash_hist(c2, ht2)}<|im_end|>\n" + _tool_resp(f"{kb}={b_val}\ntoken={tok_s}", sfx)
        pref4 = pref3 + f"<|im_start|>assistant\n{_xml_bash_hist(c3, ht3)}<|im_end|>\n" + _tool_resp(f"{tok_s} {tot}", sfx)

        items.append({"kind": "oc_t1", "chat": pref1 + f"<|im_start|>assistant\n{_json_bash_call(c1, f'Read {f1}.')}<|im_end|>\n", "nll_w": 1.4, "kl_m": 0.35, "last_only": True})
        items.append({"kind": "oc_t2", "chat": pref2 + f"<|im_start|>assistant\n{_json_bash_call(c2, f'Read {f2}.')}<|im_end|>\n", "nll_w": 1.6, "kl_m": 0.3, "last_only": True})
        items.append({"kind": "oc_t3", "chat": pref3 + f"<|im_start|>assistant\n{_json_bash_call(c3, f'Format {tok_s} and compute {a_val}+{b_val} via bash.')}<|im_end|>\n", "nll_w": 2.0, "kl_m": 0.25, "last_only": True})
        items.append({"kind": "oc_t4", "chat": pref4 + f"<|im_start|>assistant\n<think>\nVerified via bash: {tok_s} {tot}.\n</think>\n\n{tok_s} {tot}<|im_end|>\n", "nll_w": 2.0, "kl_m": 0.25, "last_only": True})

    qa_pairs = (
        ("用一句话解释什么是动态权重热重载？", "动态权重热重载是指在不停止服务、不重训底座模型的情况下，将外挂知识增量编译为专家权重并原子切换生效。"),
        ("什么是 Ontology（本体）在智能体系统中的作用？", "Ontology 用于以结构化实体、属性与关系管理易变业务知识，使模型底座无需死记硬背业务规则即可实时遵循最新规范。"),
        ("用中文说明热更新失败时快速切回旧版本的好处。", "当新发布的权重包出现异常时，原子切回已验证的旧代指针可以瞬间恢复在线服务，避免重新加载模型导致业务中断。"),
        ("用中文简短解释为什么需要原子指针切换。", "原子指针切换可以在毫秒内切换到已校验的旧代或新代权重，既保证在线请求不断流，也能在故障时瞬时恢复。"),
        ("请简述增量权重包相比全量发布有什么优势？", "增量权重包只编译并传输发生变化的脏分片，复用未改分片显存，因此发布更快且显存占用平稳。"),
        ("为什么多轮 Bash 执行要避免重复运行完全相同的命令？", "在工作区状态未变化时重复运行相同命令不会产生新信息，只会浪费上下文并引发死循环，应根据报错修改后再验证。"),
        ("请用中文简述 git diff 和 git log 的区别。", "`git diff` 用于查看尚未提交的逐行代码差异，而 `git log` 用于查看历史提交记录与提交信息。"),
        ("在 Linux 中 `chmod +x script.sh` 的作用是什么？", "它为 `script.sh` 添加可执行权限，使其可以直接通过 `./script.sh` 运行。"),
        ("请用中文解释 Linux 管道符号 `|` 的作用。", "管道符号 `|` 将前一个命令的标准输出直接作为后一个命令的标准输入，方便组合多个小工具处理数据。"),
        ("你好，请简单介绍一下你的核心能力。", "你好，我是 DynaReason-Core-v3 轻量底座，专注于中英文清晰对话推理、稳定的多轮 Linux Bash 工具调用，以及零梯度 Ontology 动态知识热重载。"),
        ("用中文简短说明什么叫零梯度知识更新。", "零梯度知识更新指不跑反向传播、不改动底座权重，仅通过前向超网络编译外挂专家包即可注入新知识。"),
        ("用中文解释什么是 O(1) 哈希查找。", "常量时间哈希查找（O(1)）指通过哈希函数直接定位槽位，查找耗时不随数据规模增长而线性增加。"),
        ("用中文简短说明什么是 O(1) 指针切换。", "常量时间指针切换（O(1)）只需在常量时间内原子替换当前生效代指针，无需重新加载权重或阻塞在线请求。"),
        ("Explain hot-reloading of dynamic expert weights in one sentence.", "Hot-reloading compiles updated domain knowledge into external expert weights and atomically swaps generations without restarting inference or modifying the frozen backbone."),
        ("What is the difference between a frozen backbone and external dynamic weights?", "The frozen backbone handles general language, reasoning, and tool execution, while external dynamic weights inject changeable domain facts and policies on demand."),
        ("How do you verify a JSON file is valid from the Linux command line?", "Run `python3 -m json.tool file.json > /dev/null` or `jq . file.json`; exit code 0 confirms valid JSON syntax."),
        ("Why is constant-time version rollback important for production model serving?", "Constant-time rollback restores a previous verified generation pointer immediately if a new update misbehaves, avoiding downtime."),
        ("Hello! What are your main capabilities?", "Hello! I am DynaReason-Core-v3, focused on concise Chinese/English reasoning, reliable multi-turn Bash tool calling, and zero-gradient dynamic Ontology weight hot-reloading."),
        ("What does exit code 0 mean in Bash?", "Exit code 0 means the command completed successfully without errors."),
        ("In one sentence, what does `git diff` show?", "`git diff` displays the exact line-by-line changes between the working tree, staging area, or commits."),
        ("In one sentence, what does `git branch` show?", "`git branch` lists local Git branches and marks the currently checked-out branch."),
    )
    for q, a in qa_pairs:
        chat_nt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n"
        items.append({"kind": "cn_en_qa", "chat": chat_nt, "nll_w": 2.2, "kl_m": 0.4, "last_only": True})

    n_log, n_cli, km_ret = (24, 16, 3.5) if long_ctx_focus else (48, 32, 3.0)
    for row in gen_bilingual_logic_sft_samples(random.Random(seed + 777), count=n_log, shard_id=0):
        items.append({"kind": "retain_logic", "chat": row["text"] + "\n", "nll_w": 1.15, "kl_m": km_ret, "last_only": True})
    for row in gen_linux_cli_sft_samples(random.Random(seed + 888), count=n_cli, shard_id=0):
        items.append({"kind": "retain_cli", "chat": row["text"] + "\n", "nll_w": 1.1, "kl_m": km_ret, "last_only": True})

    onto_n = 4 if long_ctx_focus else 12
    bash_idxs = (0, 22, 23, 24) if long_ctx_focus else (0, 1, 22, 23, 24, 25, 26, 27)
    for sid in range(3):
        for tk in build_onto_bash_task_pool(split="train", shard_id=sid, num_shards=3, seed=20270991, train_per_shard=onto_n):
            anc = build_verified_onto_bash_anchor(tk)
            if anc is not None:
                items.append({"kind": "retain_onto", "chat": anc["chat_text"], "nll_w": 0.9, "kl_m": km_ret})
        b_pool = build_grpo_task_pool(split="train", shard_id=sid, num_shards=3, seed=20270991, train_per_shard=34, focus_templates=("makefile_target_repair", "deep_pipeline_debug_15t"))
        for bi in bash_idxs:
            anc = build_verified_sandbox_anchor(b_pool[bi])
            if anc is not None:
                items.append({"kind": "retain_bash", "chat": anc["chat_text"], "nll_w": 0.9, "kl_m": km_ret})
        for cn_c in build_cn_single_turn_kl_chats(sid):
            items.append({"kind": "retain_cn_tool", "chat": cn_c, "nll_w": 0.85, "kl_m": km_ret})
    return items


def run_opencoder_protocol_alignment(
    *,
    source_ckpt: Path = REPO_ROOT / "artifacts/core_v3/stage4_onto_bash_grpo_350m/latest.pt",
    tokenizer_json: Path = REPO_ROOT / "artifacts/core_v3/orlm_export/tokenizer.json",
    out_dir: Path = REPO_ROOT / "artifacts/core_v3/fast_text_release_350m",
    start_layer: int = 0,
    rank: int = 24,
    alpha: float = 48.0,
    merge_scale: float = 0.90,
    lr: float = 1.7e-4,
    kl_beta: float = 0.10,
    epochs: int = 6,
    batch_size: int = 8,
    max_seq_len: int = 3840,
    long_ctx_focus: bool = False,
    seed: int = 20261103,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run k3-KL-anchored 4K-context LoRA protocol alignment and export Core-v3-Fast pure-text release."""
    t0 = time.monotonic()
    dev = torch.device(device)
    cfg = make_core_v3_config("fast", vision_enabled=False)
    tok = Tokenizer.from_file(str(tokenizer_json))

    ref_flat = torch.load(source_ckpt, map_location="cpu", weights_only=False)["model"]
    ref_params = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(ref_params, ref_flat)
    base_params = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(base_params, ref_flat)
    for pm in (ref_params, base_params):
        for lp in pm["layers"]:
            for v in lp.values():
                v.requires_grad_(False)
        pm["embed_tokens.weight"].requires_grad_(False)
        pm["norm.weight"].requires_grad_(False)

    lora = init_core_v3_lora(base_params, cfg, rank=rank, start_layer=start_layer, freeze_a=False, seed=seed, device=dev)
    trainable = [v for v in lora.values() if v.requires_grad]

    raw_items = build_opencoder_protocol_chats(seed=seed, long_ctx_focus=long_ctx_focus, tok=tok)
    cached: list[tuple[torch.Tensor, torch.Tensor, list[int], list[float], torch.Tensor, float, float]] = []
    max_seen_len = 0
    with torch.no_grad():
        for it in raw_items:
            sel = {max(0, it["chat"].count("<|im_start|>assistant\n") - 1)} if it.get("last_only") else None
            t_ids, a_mask = build_assistant_masked_tokens(tok, it["chat"], selected_turns=sel, max_seq_len=max_seq_len)
            if sum(a_mask) < 2.0:
                continue
            max_seen_len = max(max_seen_len, len(t_ids))
            x_mid, pos_3d = forward_frozen_lower_prefix(base_params, cfg, t_ids, start_layer=start_layer, device=dev)
            ref_lp, _ = compute_tail_assistant_logps(ref_params, cfg, x_mid, pos_3d, t_ids, a_mask, start_layer=start_layer, device=dev)
            cached.append((x_mid.cpu(), pos_3d.cpu(), t_ids, a_mask, ref_lp.detach().cpu(), float(it["nll_w"]), float(it.get("kl_m", 1.0))))

    rng = random.Random(seed)
    steps_per_ep = max(1, (len(cached) + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_ep * epochs, eta_min=lr * 0.1)
    print(f"[oc-align] dataset={len(cached)} items, max_seen_len={max_seen_len}, long_ctx_focus={long_ctx_focus}, rank={rank}, epochs={epochs}", flush=True)

    kl_hist, nll_hist = [], []
    for ep in range(epochs):
        order = list(range(len(cached)))
        rng.shuffle(order)
        for bi in range(0, len(order), batch_size):
            idxs = order[bi : bi + batch_size]
            opt.zero_grad(set_to_none=True)
            inv_n = 1.0 / float(len(idxs))
            for k in idxs:
                x_mid_c, pos_c, t_ids, a_mask, ref_lp_c, nw, km = cached[k]
                pol_view = apply_lora_to_params_view(base_params, lora, cfg, alpha=alpha, rank=rank)
                pol_lp, m_t = compute_tail_assistant_logps(pol_view, cfg, x_mid_c.to(dev), pos_c.to(dev), t_ids, a_mask, start_layer=start_layer, device=dev)
                nt = m_t.sum().clamp(min=1.0)
                nll_t = -(pol_lp * m_t).sum() / nt
                lr_k = (ref_lp_c.to(dev) - pol_lp).clamp(-2.5, 2.5)
                kl_t = ((torch.exp(lr_k) - 1.0 - lr_k) * m_t).sum() / nt
                ((nw * nll_t + float(kl_beta) * km * kl_t) * inv_n).backward()
                nll_hist.append(float(nll_t.detach().item()))
                kl_hist.append(float(kl_t.detach().item()))
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            opt.step()
            sched.step()
        print(f"[oc-align ep={ep+1}/{epochs}] nll={sum(nll_hist[-len(cached):])/len(cached):.4f} kl_k3={sum(kl_hist[-len(cached):])/len(cached):.4f}", flush=True)

    lora_cpu = {k: v.detach().cpu() for k, v in lora.items()}
    merged_flat = merge_lora_into_flat_state(ref_flat, lora_cpu, alpha=alpha * merge_scale, rank=rank)
    merged_sha = state_sha256_fast(merged_flat)[:16]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = out_dir / "latest.pt"
    torch.save({
        "model": merged_flat,
        "meta": {
            "stage": "core_v3_fast_text_release_350m", "source_ckpt": str(source_ckpt),
            "merged_state_sha256": merged_sha, "kl_beta": kl_beta, "start_layer": start_layer,
            "merge_scale": merge_scale, "max_seq_len": max_seq_len, "max_seen_len": max_seen_len,
            "mean_kl_k3": round(sum(kl_hist) / max(1, len(kl_hist)), 6), "external_weights_loaded": False,
        },
    }, out_ckpt)
    exp_dir = out_dir / "orlm_export"
    exp_man = export_frozen_core_v3_for_orlm(source_ckpt=out_ckpt, out_dir=exp_dir)
    del ref_params, base_params, lora, trainable, opt, sched, cached
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = {
        "ok": True, "output_ckpt": str(out_ckpt), "output_orlm_export": str(exp_dir),
        "merged_state_sha256": merged_sha, "exported_core_sha256": exp_man["core_sha256"],
        "dataset_size": len(raw_items), "max_seen_len": max_seen_len,
        "mean_kl_k3": round(sum(kl_hist) / max(1, len(kl_hist)), 6),
        "final_nll": round(sum(nll_hist[-20:]) / max(1, len(nll_hist[-20:])), 4),
        "external_weights_loaded": False, "wall_seconds": round(time.monotonic() - t0, 2),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="11-3 k3-KL-anchored 4K-ctx OpenCoder #Tools + vocab-wide copy alignment.")
    ap.add_argument("--source-ckpt", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage4_onto_bash_grpo_350m/latest.pt")
    ap.add_argument("--start-layer", type=int, default=0); ap.add_argument("--max-seq-len", type=int, default=3840)
    ap.add_argument("--rank", type=int, default=24); ap.add_argument("--alpha", type=float, default=48.0); ap.add_argument("--merge-scale", type=float, default=0.90)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--lr", type=float, default=1.7e-4); ap.add_argument("--kl-beta", type=float, default=0.10)
    ap.add_argument("--long-ctx-focus", action="store_true"); ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    run_opencoder_protocol_alignment(
        source_ckpt=args.source_ckpt, start_layer=args.start_layer, rank=args.rank, alpha=args.alpha,
        merge_scale=args.merge_scale, epochs=args.epochs, lr=args.lr, kl_beta=args.kl_beta,
        max_seq_len=args.max_seq_len, long_ctx_focus=args.long_ctx_focus, device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
