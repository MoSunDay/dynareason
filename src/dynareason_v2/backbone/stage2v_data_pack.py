"""Pure-functional Stage 2V multimodal data packer, high-res OCR suite & 35% pure-text replay (0 class)."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tokenizers import Tokenizer

from ..data_pipeline.pc_ui_coord_factory import derive_deterministic_seed
from ..data_pipeline.pc_ui_scene_renderer import (
    DPI_SCALES,
    THEMES,
    TRAIN_RESOLUTIONS,
    UI_DOMAINS,
    VOCAB_POOLS,
    _load_font,
    generate_pc_ui_scene,
)
from .anyres_screen_vit import plan_anyres_tiles

MM_SYSTEM_PROMPT = (
    "You are DynaReason-Core-v3-MM. Inspect high-resolution PC screenshots accurately for UI coordinates "
    "(normalized 0..1000 <point>x,y</point> and <bbox>x1,y1,x2,y2</bbox>), OCR error reading, and desktop QA."
)

_GENERAL_CN_UI_CHARS: str = (
    "仪表盘部署列表路由规则镜像仓库日志中心任务队列集群节点权限策略立即保存配置新建导出报告刷新状态应用变更取消确认提交"
    "拓扑视图审计快照告警大盘算力配额模型注册评测基准密钥轮换存储卷触发灰度回滚校验哈希冻结版本下载清单执行体检放弃修改核准上线"
    "系统网络工作区多屏缩放首选项热切换编译运行停止重启监控指标管理设置查询搜索过滤导入删除编辑详情错误异常通过失败超时连接端口"
    "磁盘内存显存进程线程控制台终端窗口标签菜单按钮输入框复选框下拉滚动加载缓存同步分片权重专家引擎延迟吞吐并发安全隔离"
    "验证测试构建发布管道服务代理网关证书令牌账号角色项目空间文档代码分支合并提交历史差异对比搜索替换调试断点变量堆栈"
    "完成成功心跳水位开启关闭启用禁用正常警告严重低中高快慢大小上下左右前后内外新旧黑白红绿蓝黄"
    "返回继续退出登录注销绑定解绑上传更新升级降级恢复备份清理释放锁定解锁暂停等待就绪活跃离线在线"
)
_ASCII_FILE_STEMS: tuple[str, ...] = (
    "core", "router", "screen", "tile", "coord", "eval", "audit", "vision", "head", "plan", "rope", "norm",
    "anyres", "gate", "release", "check", "manifest", "worker", "kernel", "cache", "sync", "deploy", "build",
    "metrics", "panel", "dock", "tray", "tab", "modal", "dialog", "trace", "bench", "quota", "topo", "log",
)
_ASCII_FILE_EXTS: tuple[str, ...] = (".py", ".zig", ".cu", ".json", ".sh", ".toml", ".rs", ".md")
_ASCII_UI_WORDS: tuple[str, ...] = (
    "Verify", "SHA", "Freeze", "Eval", "Rollback", "Inspect", "Topology", "Audit", "Quota", "Bench",
    "Deploy", "Sync", "Apply", "Reset", "Build", "Status", "Health", "Metrics", "Pipeline", "Config",
    "Settings", "Scaling", "Screen", "Confirm", "Cancel", "Submit", "Reload", "Export", "Import", "Search",
)
_EVAL_BLOCKED_STRINGS: frozenset[str] = frozenset(s for grp in VOCAB_POOLS["eval"].values() for s in grp)
_EVAL_OCR_RC: tuple[int, ...] = (2, 7, 13, 42, 126, 137)
_EVAL_OCR_TAGS: tuple[str, ...] = ("ERR_SYNC", "ERR_AUTH", "ERR_OOM", "ERR_IO", "ERR_CRC")
_EVAL_OCR_CN: tuple[str, ...] = ("权重校验通过", "快照回滚完成", "节点心跳超时", "显存水位告警", "分片合并成功")
_UPPER_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _sample_compositional_label(rng: random.Random, kind: str) -> str:
    for _ in range(12):
        if kind == "file":
            cand = f"{rng.choice(_ASCII_FILE_STEMS)}_{rng.choice(_ASCII_FILE_STEMS)}{rng.choice(_ASCII_FILE_EXTS)}"
        elif kind == "en":
            cand = f"{rng.choice(_ASCII_UI_WORDS)} {rng.choice(_ASCII_UI_WORDS)}" if rng.random() < 0.5 else rng.choice(_ASCII_UI_WORDS)
        else:
            cand = "".join(rng.choice(_GENERAL_CN_UI_CHARS) for _ in range(rng.choice((2, 3, 4))))
        if cand not in _EVAL_BLOCKED_STRINGS:
            return cand
    return "配置任务"


def generate_universal_ui_scene(*, shard_id: int, index: int, use_universal_labels: bool = True, all_resolutions: bool = False, force_occlusion: bool | None = None) -> dict[str, Any]:
    """Generate high-res PC UI scene with compositional universal labels (strictly 0% eval word/scene overlap)."""
    seed = derive_deterministic_seed("stage2v_ui_train_v2", shard_id, index)
    rng = random.Random(seed)
    dom = UI_DOMAINS[(shard_id * 2 + index) % len(UI_DOMAINS)]
    res_pool = ((1920, 1080), (2560, 1440), (3840, 2160), (1600, 900), (1920, 1200), (2560, 1080)) if all_resolutions else TRAIN_RESOLUTIONS
    w, h = res_pool[(shard_id + index) % len(res_pool)]
    theme = "dark" if (index + shard_id) % 2 == 0 else "light"
    dpi = DPI_SCALES[(index + shard_id) % len(DPI_SCALES)]
    occ = ((dom == "system_dialog") or (index % 4 == 0)) if force_occlusion is None else bool(force_occlusion)
    scene = generate_pc_ui_scene(domain=dom, width=w, height=h, theme=theme, dpi_scale=dpi, seed=seed, split=f"train_shard_{shard_id}", force_occlusion=occ)
    if use_universal_labels:
        for wg in scene["widgets"]:
            k = wg["kind"]
            if k == "button":
                wg["label"] = _sample_compositional_label(rng, "zh" if rng.random() < 0.65 else "en")
            elif k in ("menu_item", "tab"):
                wg["label"] = _sample_compositional_label(rng, rng.choice(("zh", "en", "file")))
            elif k == "input":
                wg["label"] = f"Search {_sample_compositional_label(rng, 'file')}" if rng.random() < 0.7 else f"https://example.com/{rng.choice(_ASCII_FILE_STEMS)}/{index % 97}"
            elif k == "checkbox":
                wg["label"] = f"Enable {_sample_compositional_label(rng, 'zh' if rng.random() < 0.5 else 'en')}"
    return scene


def render_highres_ocr_screen(spec: Mapping[str, Any]) -> np.ndarray:
    """Render a crisp 1080p/2K high-res PC terminal/IDE/alert screenshot for exact OCR evaluation & training."""
    w, h = int(spec["resolution"][0]), int(spec["resolution"][1])
    pal = THEMES[str(spec.get("theme", "dark"))]
    dpi = float(spec.get("dpi_scale", 1.0))
    img = Image.new("RGB", (w, h), pal["desktop"])
    draw = ImageDraw.Draw(img)
    pad_x, pad_y = int(w * 0.08), int(h * 0.10)
    wx1, wy1, wx2, wy2 = pad_x, pad_y, w - pad_x, h - pad_y
    th = max(36, int(round(38 * dpi)))
    draw.rectangle([wx1, wy1, wx2, wy2], fill=pal["surface"], outline=pal["border"], width=2)
    draw.rectangle([wx1, wy1, wx2, wy1 + th], fill=pal["panel"], outline=pal["border"], width=1)
    f_head = _load_font(int(round(22 * dpi)), mono=False)
    f_body = _load_font(int(round(30 * dpi)), mono=True)
    f_zh = _load_font(int(round(30 * dpi)), mono=False)
    draw.text((wx1 + 16, wy1 + 8), str(spec.get("window_title", "Terminal - Diagnostics")), fill=pal["text"], font=f_head)
    y = wy1 + th + int(38 * dpi)
    for ln in spec["lines"]:
        col = pal.get(str(ln.get("color", "text")), pal["text"])
        draw.text((wx1 + 28, y), str(ln["text"]), fill=col, font=f_zh if ln.get("zh", False) else f_body)
        y += int(round(56 * dpi))
    return np.asarray(img, dtype=np.uint8)


def make_highres_ocr_spec(
    *, split: str, shard_id: int, index: int, bpe_tables: tuple[Sequence[str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Build one high-res 1080p/2K screen OCR task: identical digit/char support with 0% train/eval overlap."""
    seed = derive_deterministic_seed(f"pc_screen_ocr_v2:{split}", shard_id, index)
    rng = random.Random(seed)
    w, h = ((1920, 1080) if index % 2 == 0 else (2560, 1440)) if split == "eval" else ((1920, 1080) if index % 3 == 0 else (2560, 1440))
    theme = "dark" if index % 3 != 0 else "light"
    dpi = 1.0 if w == 1920 else 1.25
    kind = ("error_code", "exit_port", "status_banner", "cli_line")[index % 4]

    if split == "eval":
        err_num = 105 + ((index * 7) % 889)
        port = 3003 + ((index * 63) % 6930)
        rc = _EVAL_OCR_RC[index % len(_EVAL_OCR_RC)]
        tag = _EVAL_OCR_TAGS[index % len(_EVAL_OCR_TAGS)]
        cn_msg = _EVAL_OCR_CN[index % len(_EVAL_OCR_CN)]
        cmd_s = f"orlm-check --shard {index % 16} --port {port}"
    else:
        err_num = rng.randint(100, 999)
        while err_num % 7 == 0:
            err_num = rng.randint(100, 999)
        port = rng.randint(3000, 9999)
        while port % 7 == 0:
            port = rng.randint(3000, 9999)
        rc = rng.randint(1, 199)
        while rc in _EVAL_OCR_RC:
            rc = rng.randint(1, 199)
        from .stage2v_vision_ridge import sample_train_ocr_tag_and_cn
        base_si = (index + shard_id * 197) * 3
        tag, cn_msg = sample_train_ocr_tag_and_cn(rng, _UPPER_ALPHA, _GENERAL_CN_UI_CHARS, _EVAL_OCR_TAGS, _EVAL_OCR_CN, bpe_tables, step_idx=base_si)
        tag2, _ = sample_train_ocr_tag_and_cn(rng, _UPPER_ALPHA, _GENERAL_CN_UI_CHARS, _EVAL_OCR_TAGS, _EVAL_OCR_CN, bpe_tables, step_idx=base_si + 1)
        tag3, _ = sample_train_ocr_tag_and_cn(rng, _UPPER_ALPHA, _GENERAL_CN_UI_CHARS, _EVAL_OCR_TAGS, _EVAL_OCR_CN, bpe_tables, step_idx=base_si + 2)
        cmd_bin = rng.choice(("run-task", "sys-probe", "net-diag", "svc-watch", "job-sync", "pod-stat", "cli-verify", "node-audit"))
        cmd_flg = rng.choice(("--node", "--worker", "--host", "--slot", "--idx"))
        cmd_val = str(rng.randint(0, 15)) if cmd_flg in ("--slot", "--idx") else rng.choice(_ASCII_FILE_STEMS)
        cmd_s = f"{cmd_bin} {cmd_flg} {cmd_val} --port {port}"

    code = f"E{err_num}"
    lines = [
        {"text": f"$ {cmd_s}", "color": "ok", "zh": False},
        {"text": f"[{code}] {tag}: process exited rc={rc} on port={port}", "color": "danger", "zh": False},
        {"text": f"状态提示: {cn_msg} | worker=n{index % 9}", "color": "warn", "zh": True},
        {"text": f"TRACE_ID: {hashlib.sha256(str(seed).encode()).hexdigest()[:8]}" if split == "eval" else f"ALT_TAG: {tag2} | AUX_TAG: {tag3}", "color": "muted", "zh": False},
    ]
    q_map = {
        "error_code": ("读取高分终端截图方括号内的精确错误码（仅输出错误码）。" if index % 2 == 0 else "Read the exact error code inside brackets on this screen.", code),
        "exit_port": ("读取截图中的进程退出码 rc（仅输出整数）。", str(rc)) if index % 2 == 0 else ("Read the TCP port number shown in the terminal error line.", str(port)),
        "status_banner": ("读取截图中「状态提示:」后面的中文状态短语。", cn_msg),
        "cli_line": ("Read the exact error tag right after the bracketed error code.", tag),
    }
    q, ans = q_map[kind]
    spec_sig = hashlib.sha256(f"{split}|{kind}|{w}x{h}|{code}|{rc}|{port}|{tag}|{cn_msg}".encode("utf-8")).hexdigest()
    return {
        "id": f"ocr_{split}_{shard_id}_{index:04d}", "split": split, "category": kind,
        "resolution": [w, h], "theme": theme, "dpi_scale": dpi, "window_title": f"Diagnostics [{kind}]",
        "lines": lines, "instruction": q, "expected_answer": ans,
        "all_queries": [
            ("Read the exact error code inside brackets on this screen." if index % 2 else "读取高分终端截图方括号内的精确错误码（仅输出错误码）。", code),
            ("读取截图中的进程退出码 rc（仅输出整数）。", str(rc)),
            ("Read the TCP port number shown in the terminal error line.", str(port)),
            ("读取截图中「状态提示:」后面的中文状态短语。", cn_msg),
            ("Read the exact error tag right after the bracketed error code.", tag),
        ] + ([] if split == "eval" else [
            ("Read the ALT_TAG value shown on the bottom line of this screen.", tag2),
            ("Read the AUX_TAG value shown on the bottom line of this screen.", tag3),
        ]),
        "seed": seed, "spec_sha256": spec_sig,
    }


def build_frozen_ocr_eval_suite(out_jsonl: Path, *, count: int = 100) -> dict[str, Any]:
    """Create frozen 100-item high-res 1080p/2K screen OCR & error-reading evaluation suite."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(count):
        sp = make_highres_ocr_spec(split="eval", shard_id=0, index=i)
        sp.pop("all_queries", None)
        rows.append(sp)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    raw = out_jsonl.read_bytes()
    return {
        "out_jsonl": str(out_jsonl), "count": len(rows),
        "category_counts": dict(Counter(r["category"] for r in rows)),
        "file_sha256": hashlib.sha256(raw).hexdigest(), "file_bytes": len(raw),
    }


def render_synthetic_mv_qa_sample(shard_id: int, index: int) -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Render synthetic 480x200 terminal/bar/topology/table QA image (disjoint from multimodal_vision_v1)."""
    seed = derive_deterministic_seed("stage2v_mv_qa_v2", shard_id, index)
    rng = random.Random(seed)
    kind = index % 4
    w, h, f_txt = 480, 200, _load_font(16, mono=True)
    if kind == 0:
        img = Image.new("RGB", (w, h), (18, 22, 28))
        d = ImageDraw.Draw(img)
        n = rng.randint(100, 999)
        while n in (401, 408, 415, 422, 429, 436, 443, 450):
            n = rng.randint(100, 999)
        code, rc = f"E{n}", rng.randint(1, 99)
        d.text((16, 26), "$ ./run_worker --check", fill=(120, 235, 160), font=f_txt)
        d.text((16, 66), f"ERROR [{code}] fatal pipeline failure", fill=(245, 110, 110), font=f_txt)
        d.text((16, 108), f"process terminated with status={rc}", fill=(240, 210, 110), font=f_txt)
        return np.asarray(img, dtype=np.uint8), [
            ("Read the terminal screenshot and output the exact error code inside brackets.", code),
            ("读取终端截图中的进程退出状态码（status），只输出整数。", str(rc)),
        ]
    if kind == 1:
        img = Image.new("RGB", (w, h), (248, 250, 252))
        d = ImageDraw.Draw(img)
        port = rng.randint(6000, 8999)
        while port % 10 == 0:
            port += 1
        d.rectangle([20, 60, 150, 130], fill=(219, 234, 254), outline=(30, 41, 59), width=2)
        d.rectangle([290, 60, 440, 130], fill=(220, 252, 231), outline=(30, 41, 59), width=2)
        d.line([(150, 95), (290, 95)], fill=(15, 23, 42), width=3)
        d.text((40, 86), "Gateway", fill=(15, 23, 42), font=f_txt)
        d.text((310, 86), "Executor", fill=(15, 23, 42), font=f_txt)
        d.text((185, 68), f"TCP:{port}", fill=(180, 30, 40), font=f_txt)
        return np.asarray(img, dtype=np.uint8), [("From the diagram, what TCP port connects the first two boxes? Reply with an integer.", str(port))]
    if kind == 2:
        img = Image.new("RGB", (w, h), (255, 255, 255))
        d = ImageDraw.Draw(img)
        names = [f"node-{c}" for c in ("A", "B", "C", "D")]
        vals = [rng.randint(15, 65) for _ in range(4)]
        top_i = rng.randrange(4)
        vals[top_i] = rng.randint(85, 130)
        for bi, (nm, val) in enumerate(zip(names, vals)):
            y = 22 + bi * 42
            d.text((14, y + 4), nm, fill=(15, 23, 42), font=f_txt)
            d.rectangle([100, y, 100 + val * 2, y + 26], fill=(220, 68, 76) if bi == top_i else (56, 132, 244))
            d.text((108 + val * 2, y + 4), f"{val}ms", fill=(15, 23, 42), font=f_txt)
        return np.asarray(img, dtype=np.uint8), [("Which worker has the highest latency in the bar chart? Reply with the label only.", names[top_i])]
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    svcs = [f"svc-{p}-{rng.randint(1, 9)}" for p in ("beta", "gamma", "delta", "omega")]
    down_i = rng.randrange(4)
    for ri, nm in enumerate(svcs):
        y = 24 + ri * 40
        st = "DOWN" if ri == down_i else "UP"
        d.text((24, y), nm, fill=(15, 23, 42), font=f_txt)
        d.text((260, y), st, fill=(210, 40, 50) if st == "DOWN" else (30, 150, 80), font=f_txt)
    return np.asarray(img, dtype=np.uint8), [("Which service shows state DOWN in the status table? Reply with service name only.", svcs[down_i])]


def load_pure_text_replay_shard(shard_id: int, *, max_items: int = 1200) -> list[tuple[str, str]]:
    """Load balanced 50/50 interleaved pure-text Logic/Ontology + multi-turn Bash replay pairs (prevents Bash starvation)."""
    buckets: list[list[tuple[str, str]]] = []
    half = max(1, max_items // 2)
    for rel in (f"artifacts/core_v3/stage2_sft_shards/shard_{shard_id}.jsonl", f"artifacts/core_v3/bash_synth/shard_{shard_id}.jsonl"):
        p, cur = Path(rel), []
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    txt = r.get("text")
                    if isinstance(txt, str) and "<|im_start|>assistant\n" in txt:
                        pre, post = txt.split("<|im_start|>assistant\n", 1)
                        cur.append((pre + "<|im_start|>assistant\n", post))
                    elif "prompt" in r and ("response" in r or "answer" in r):
                        cur.append((f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n", str(r.get("response", r.get("answer", ""))) + "<|im_end|>"))
                    if len(cur) >= half:
                        break
        if cur:
            buckets.append(cur)
    out: list[tuple[str, str]] = []
    for i in range(max((len(b) for b in buckets), default=0)):
        for b in buckets:
            if i < len(b):
                out.append(b[i])
    return out[:max_items]


def extract_anyres_tile_crops_chw(image_rgb: np.ndarray, vit_cfg: Mapping[str, Any], device: torch.device) -> tuple[list[dict[str, Any]], dict[tuple[int, int], tuple[list[int], torch.Tensor]]]:
    """Slice & normalize an RGB screen into grouped GPU `[B_grp, 3, th, tw]` tile tensors."""
    buf = np.ascontiguousarray(image_rgb)
    if not buf.flags.writeable:
        buf = buf.copy()
    h, w, _ = buf.shape
    tiles = plan_anyres_tiles(w, h, vit_cfg, include_local_crops=True)
    img_chw = torch.from_numpy(buf).to(device=device).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32).mul(1.0 / 127.5).sub(1.0)
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for t in tiles:
        groups.setdefault((t["target_h"], t["target_w"]), []).append(t)
    out: dict[tuple[int, int], tuple[list[int], torch.Tensor]] = {}
    for (th, tw), grp in groups.items():
        crops = []
        for t in grp:
            x1, y1, x2, y2 = t["px_bbox"]
            c = img_chw[:, :, y1:y2, x1:x2]
            crops.append(c if (c.shape[2] == th and c.shape[3] == tw) else F.interpolate(c, size=(th, tw), mode="bilinear", align_corners=False, antialias=True))
        out[(th, tw)] = ([t["tile_id"] for t in grp], torch.cat(crops, dim=0))
    return tiles, out


def encode_mm_sequence(
    tok: Tokenizer, cfg: Mapping[str, Any], tiles: Sequence[Mapping[str, Any]], instruction: str, target_text: str | None = None
) -> tuple[list[int], list[int], tuple[tuple[int, int, int], ...]]:
    """Build Core-v3 multimodal token IDs, assistant-only target labels, and multi-tile `image_grid_thw`."""
    sp = cfg["special_tokens"]
    vis_start, vis_end, img_pad = int(sp["<vision_start>"]), int(sp["</vision_end>"]), int(sp["<image_pad>"])
    t_glob, t_crop, eos_id = int(sp["<tile_global>"]), int(sp["<tile_crop>"]), int(sp["<|im_end|>"])
    prefix = tok.encode(f"<|im_start|>system\n{MM_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n").ids
    vis_ids, grid_thw = [vis_start], []
    for t in tiles:
        x1, y1, x2, y2 = t["norm_bbox"]
        vis_ids.append(t_glob if t["kind"] == "global" else t_crop)
        vis_ids.extend(tok.encode(f"{x1},{y1},{x2},{y2}:").ids)
        vis_ids.extend([img_pad] * int(t["num_tokens"]))
        grid_thw.append((1, int(t["grid_h"]), int(t["grid_w"])))
    vis_ids.append(vis_end)
    prompt_ids = prefix + vis_ids + tok.encode(f"\n{instruction}<|im_end|>\n<|im_start|>assistant\n").ids
    if target_text is None:
        return prompt_ids, [], tuple(grid_thw)
    ans_ids = tok.encode(target_text).ids + [eos_id]
    return prompt_ids + ans_ids, [-100] * len(prompt_ids) + ans_ids, tuple(grid_thw)


def pack_batched_mm_queries(
    tok: Tokenizer, cfg: Mapping[str, Any], tiles: Sequence[Mapping[str, Any]],
    queries: Sequence[tuple[str, str]], device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, tuple[tuple[int, int, int], ...]]:
    """Pack multiple queries sharing one screenshot into a right-padded `[B, T_max]` causal batch."""
    eos_id = int(cfg["special_tokens"]["<|im_end|>"])
    rows_x, rows_y, grid_thw = [], [], ()
    for inst, tgt in queries:
        ids, lbl, grid_thw = encode_mm_sequence(tok, cfg, tiles, inst, target_text=tgt)
        rows_x.append(ids)
        rows_y.append(lbl)
    max_t = max(len(r) for r in rows_x)
    x = torch.tensor([r + [eos_id] * (max_t - len(r)) for r in rows_x], dtype=torch.long, device=device)
    y = torch.tensor([r + [-100] * (max_t - len(r)) for r in rows_y], dtype=torch.long, device=device)
    return x, y, grid_thw
