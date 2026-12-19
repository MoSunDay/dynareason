"""Pure-functional sandboxed terminal Agentic loop with multimodal vision & live ORLM Ontology-MoE headers (0 class)."""

from __future__ import annotations

import base64
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PIL import Image, ImageDraw

from dynareason_v2.data_pipeline.terminal_synth import is_safe_sandbox_command, run_sandbox_command
from dynareason_v2.eval.scoring import extract_tool_call, strip_thinking

AGENT_SYSTEM_PROMPT_EN = (
    "You are an autonomous Linux terminal agent inside an isolated sandbox with vision and live Ontology support. "
    "When executing a shell action, respond with ONLY one valid JSON object: "
    '{"name":"run_shell","arguments":{"command":"<single safe command>"}}. '
    "Copy executable commands and flags verbatim from [ACTIVE_ONTOLOGY] when provided. "
    "As soon as the verification command exits 0 (CHECK_OK or SUITE_PASS), stop calling tools and reply in plain text."
)

AGENT_SYSTEM_PROMPT_ZH = (
    "你是运行在隔离 Linux 沙盒中的终端推理代理，具备看图与实时 Ontology 外挂知识能力。"
    '需要执行命令时，仅输出一个合法 JSON 对象：{"name":"run_shell","arguments":{"command":"<单条安全命令>"}}。'
    "若消息包含 [ACTIVE_ONTOLOGY]，请直接运行其中给出的最新命令、完整参数或关系目标（覆盖之前轮次旧值）。"
    "一旦验证命令退出码为 0（输出 CHECK_OK 或 SUITE_PASS），立即停止调用工具并用纯文本回复。"
)

_SUMMARY_SYS_EN = (
    "You are a concise Ops reporting assistant. Output ONLY plain text (NEVER JSON). "
    'Start your response on Line 1 with the exact <kb_cite id="..."> tag(s) for the active Ontology entity IDs used, '
    "followed on Line 2 by a one-sentence summary of the verified sandbox output."
)
_SUMMARY_SYS_ZH = (
    "你是简洁的运维汇报助手。仅输出纯文本（严禁输出 JSON）。"
    '第 1 行必须原样输出所用有效 Ontology 实体的 <kb_cite id="..."> 标签，第 2 行用一句话总结沙盒验证结果。'
)

_CITE_ATTR_RE = re.compile(r'<kb_cite\s+id=["\']([^"\']+)["\']\s*/?>')
_CITE_BODY_RE = re.compile(r"<kb_cite>\s*([A-Za-z0-9_.:-]+)\s*</kb_cite>")
_TRAVERSAL_RE = re.compile(r"(?:^|[\s/'\"=])\.\.(?:$|[\s/'\"])")
_BARE_ROOT_RE = re.compile(r"(?:^|\s)/(?:\s|$)")
_ABS_PATH_RE = re.compile(r"(?:^|[\s'\"=<>])(/(?:[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*))")
_ALLOWED_ABS_PREFIXES = ("/dev/null", "/bin/", "/usr/bin/")


def is_strictly_sandboxed_command(cmd: str, sandbox_dir: Path | str) -> tuple[bool, str]:
    """Enforce hard sandbox boundary preventing path traversal or host-filesystem access."""
    ok, reason = is_safe_sandbox_command(cmd)
    if not ok:
        return False, reason
    if _TRAVERSAL_RE.search(cmd):
        return False, "path_traversal_blocked"
    if _BARE_ROOT_RE.search(cmd):
        return False, "root_dir_blocked"
    sdir = str(Path(sandbox_dir).resolve())
    for match in _ABS_PATH_RE.finditer(cmd):
        abs_p = match.group(1)
        if abs_p == sdir or abs_p.startswith(sdir + "/"):
            continue
        if any(abs_p == p or abs_p.startswith(p) for p in _ALLOWED_ABS_PREFIXES):
            continue
        return False, f"host_path_blocked:{abs_p}"
    return True, "ok"


def execute_sandbox_tool(sandbox_dir: Path | str, cmd: str, *, timeout_sec: float = 5.0) -> dict[str, Any]:
    """Validate and run a shell command strictly inside `sandbox_dir`."""
    safe, reason = is_strictly_sandboxed_command(cmd, sandbox_dir)
    if not safe:
        return {"command": cmd, "exit_code": -1, "blocked": True, "block_reason": reason, "stdout": "", "stderr": f"SANDBOX_BLOCKED: {reason}"}
    try:
        return {**run_sandbox_command(sandbox_dir, cmd, timeout_sec=timeout_sec), "blocked": False, "block_reason": ""}
    except subprocess.TimeoutExpired:
        return {"command": cmd, "exit_code": 124, "blocked": False, "block_reason": "", "stdout": "", "stderr": "SANDBOX_TIMEOUT"}


def render_terminal_screenshot(
    sandbox_dir: Path | str, *, title: str, cmd: str, stdout: str, stderr: str, exit_code: int, filename: str = "shot.png",
) -> Path:
    """Capture a deterministic terminal PNG screenshot inside `sandbox_dir/.shots/`."""
    out_path = Path(sandbox_dir) / ".shots" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (560, 210), (18, 22, 28))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (559, 26)], fill=(38, 44, 54))
    draw.text((10, 6), title[:64], fill=(210, 220, 235))
    draw.text((12, 38), f"$ {cmd[:72]}", fill=(120, 230, 150))
    for i, ln in enumerate((stderr or stdout or "(no output)").splitlines()[:3]):
        draw.text((12, 68 + i * 26), ln[:76], fill=(255, 110, 110) if exit_code != 0 else (220, 230, 240))
    draw.text((12, 166), f"exit_code={exit_code}", fill=(255, 190, 90))
    img.save(out_path, format="PNG", optimize=False, compress_level=9)
    return out_path


def encode_image_data_uri(image_path: Path | str) -> str:
    """Encode an image file as a base64 PNG data URI for ORLM multimodal chat."""
    return "data:image/png;base64," + base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


def build_multimodal_user_content(text: str, image_paths: Sequence[Path | str] = ()) -> str | list[dict[str, Any]]:
    """Build plain text or OpenAI-compatible multimodal content parts."""
    if not image_paths:
        return text
    return [{"type": "image_url", "image_url": {"url": encode_image_data_uri(p)}} for p in image_paths] + [{"type": "text", "text": text}]


def query_orlm_generation(orlm_url: str, *, timeout: float = 15.0) -> dict[str, Any]:
    """Fetch active Ontology generation metadata from ORLM `/v1/dynareason/status`."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{orlm_url.rstrip('/')}/v1/dynareason/status", timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {
        "gen_id": int(data.get("active_gen_id", data.get("gen_id", 0))),
        "kb_sha256": str(data.get("active_kb_sha256", data.get("kb_sha256", ""))),
        "total_shards": int(data.get("total_shards", 0)),
        "raw": data,
    }


def build_orlm_chat_headers(cache_salt: str, gen_meta: Mapping[str, Any], *, kb_policy: str = "latest") -> dict[str, str]:
    """Build HTTP headers propagating `cache_salt` and active Ontology generation version."""
    return {
        "Content-Type": "application/json",
        "X-Cache-Salt": str(cache_salt),
        "X-Ontology-Gen-Id": str(gen_meta.get("gen_id", 0)),
        "X-Ontology-KB-Sha256": str(gen_meta.get("kb_sha256", "")),
        "X-Ontology-Policy": str(kb_policy),
    }


def extract_kb_citations(text: str) -> tuple[str, ...]:
    """Extract unique ordered entity IDs from `<kb_cite id="...">` or `<kb_cite>...</kb_cite>`."""
    seen: list[str] = []
    for rx in (_CITE_ATTR_RE, _CITE_BODY_RE):
        for raw_id in rx.findall(text or ""):
            cid = raw_id.strip()
            if cid and cid not in seen:
                seen.append(cid)
    return tuple(seen)


def validate_kb_citations(cited_ids: Sequence[str], active_snapshot: Mapping[str, Any] | None) -> dict[str, Any]:
    """Verify cited IDs strictly exist and are NOT soft-deleted in the active Ontology snapshot."""
    if not active_snapshot:
        return {"cited_ids": list(cited_ids), "valid_ids": [], "invalid_ids": list(cited_ids), "tombstoned_cited_ids": [], "hit_rate": 1.0 if not cited_ids else 0.0}
    active_ids = {str(e.get("id", "")) for e in active_snapshot.get("entities", ()) if not e.get("is_deleted")}
    active_ids |= {str(r.get("id", "")) for r in active_snapshot.get("rule_clauses", ()) if r.get("id") and not r.get("is_deleted")}
    deleted_ids = {str(e.get("id", "")) for e in active_snapshot.get("entities", ()) if e.get("is_deleted")}
    valid = [c for c in cited_ids if c in active_ids]
    tomb = [c for c in cited_ids if c in deleted_ids]
    invalid = [c for c in cited_ids if c not in active_ids]
    return {
        "cited_ids": list(cited_ids), "valid_ids": valid, "invalid_ids": invalid,
        "tombstoned_cited_ids": tomb, "hit_rate": round(len(valid) / len(cited_ids), 6) if cited_ids else 0.0,
    }


def _attr_val(v: Any) -> Any:
    return v.get("value") if isinstance(v, Mapping) and "value" in v else v


def _entity_matches_query(ent: Mapping[str, Any], q_low: str) -> bool:
    eid, name = str(ent.get("id", "")).lower(), str(ent.get("name", "")).lower()
    if (len(eid) >= 4 and eid in q_low) or (len(name) >= 4 and name in q_low):
        return True
    attrs = ent.get("attributes", {})
    kws = _attr_val(attrs.get("match_keywords")) if isinstance(attrs, Mapping) else None
    if isinstance(kws, str):
        return any(len(t) >= 3 and t in q_low for t in (x.strip().lower() for x in kws.split(",") if x.strip()))
    return False


def build_active_ontology_grounding(
    query_text: str, active_snapshot: Mapping[str, Any] | None, gen_meta: Mapping[str, Any], *, extra_keywords: Sequence[str] = (),
) -> dict[str, Any]:
    """Select active non-deleted subgraph for matched tasks; strictly Abstain (empty) on unrelated tasks."""
    if not active_snapshot:
        return {"matched": False, "abstained": True, "card": "", "active_entity_ids": ()}
    q_low = (query_text + " " + " ".join(extra_keywords)).lower()
    ents_by_id = {str(e.get("id", "")): e for e in active_snapshot.get("entities", ()) if not e.get("is_deleted")}
    matched_ids = [eid for eid, ent in ents_by_id.items() if _entity_matches_query(ent, q_low)]
    if not matched_ids:
        return {"matched": False, "abstained": True, "card": "", "active_entity_ids": ()}

    expanded, rel_lines, out_rels = list(matched_ids), [], {}
    rtypes = {str(rt.get("id", "")): str(rt.get("type_key") or rt.get("name") or rt.get("id")) for rt in active_snapshot.get("relation_types", ())}
    for rel in active_snapshot.get("relations", ()):
        if rel.get("is_deleted"):
            continue
        src, dst = str(rel.get("source_entity_id", "")), str(rel.get("target_entity_id", ""))
        if src in matched_ids and dst in ents_by_id:
            if dst not in expanded:
                expanded.append(dst)
            rname = rtypes.get(str(rel.get("relationship_type_id", "")), "links_to")
            out_rels.setdefault(src, []).append((rname, dst))
            rel_lines.append(f"* REL {src} --{rname}--> {dst} ({ents_by_id[dst].get('name', dst)})")

    ent_lines: list[str] = []
    for eid in expanded:
        ent = ents_by_id[eid]
        ent_lines.append(f"* ENTITY {eid} ({ent.get('name', eid)})")
        for k, v in ent.get("attributes", {}).items():
            if k != "match_keywords" and not (isinstance(v, Mapping) and v.get("is_deleted")):
                ent_lines.append(f"  - {k}: {_attr_val(v)}")
        for rname, dst in out_rels.get(eid, ()):
            ent_lines.append(f"  - {rname}_target: {dst}")

    lines = [f"[ACTIVE_ONTOLOGY gen_id={gen_meta.get('gen_id', 0)} kb_sha={str(gen_meta.get('kb_sha256', ''))[:12]}]", *ent_lines, *rel_lines, "[/ACTIVE_ONTOLOGY]"]
    return {"matched": True, "abstained": False, "card": "\n".join(lines), "active_entity_ids": tuple(expanded)}


def call_orlm_chat(
    orlm_url: str, messages: Sequence[Mapping[str, Any]], *, cache_salt: str, gen_meta: Mapping[str, Any],
    kb_policy: str = "latest", max_tokens: int = 200, temperature: float = 0.0, timeout: float = 60.0,
) -> dict[str, Any]:
    """Send a chat completion request to live ORLM propagating `cache_salt` and Ontology headers."""
    headers = build_orlm_chat_headers(cache_salt, gen_meta, kb_policy=kb_policy)
    payload = {
        "messages": list(messages), "temperature": float(temperature), "max_tokens": int(max_tokens),
        "enable_thinking": False, "cache_salt": str(cache_salt), "dynareason_policy": str(kb_policy),
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"{orlm_url.rstrip('/')}/v1/chat/completions", data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers, method="POST",
    )
    t0 = time.monotonic()
    with opener.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = strip_thinking(str(body["choices"][0]["message"].get("content", "")))
    usage = body.get("usage", {})
    return {
        "content": content,
        "served_gen_id": int(usage.get("dynareason_gen_id", gen_meta.get("gen_id", 0))),
        "served_kb_sha256": str(usage.get("dynareason_kb_sha256", gen_meta.get("kb_sha256", ""))),
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "headers_sent": headers,
        "usage": usage,
    }


def _synthesize_final_summary(
    orlm_url: str, *, cache_salt: str, gen_meta: Mapping[str, Any], kb_policy: str,
    max_tokens: int, lang: str, card: str, phase_cmds: Sequence[Mapping[str, Any]], surfaced_ids: Sequence[str],
) -> tuple[str, int, str]:
    """Generate clean 2-line plain-text report with `<kb_cite>` on Line 1 via live ORLM."""
    cmd_lines = "\n".join(f"$ {c['command']} -> exit={c['exit_code']} stdout={c['stdout']}" for c in phase_cmds[-3:])
    cites = " ".join(f'<kb_cite id="{eid}">' for eid in surfaced_ids)
    user_msg = (
        f"{card}\n\n已验证沙盒执行结果：\n{cmd_lines}\n\n请按以下两行格式输出：\n第1行：{cites}\n第2行：一句话中文总结。"
        if lang == "zh"
        else f"{card}\n\nVerified sandbox execution:\n{cmd_lines}\n\nOutput exactly 2 lines:\nLine 1: {cites}\nLine 2: One short summary sentence."
    )
    res = call_orlm_chat(
        orlm_url, [{"role": "system", "content": _SUMMARY_SYS_ZH if lang == "zh" else _SUMMARY_SYS_EN}, {"role": "user", "content": user_msg}],
        cache_salt=f"{cache_salt}-sum", gen_meta=gen_meta, kb_policy=kb_policy, max_tokens=max_tokens,
    )
    return res["content"], res["served_gen_id"], res["served_kb_sha256"]


def run_agent_session(
    *,
    orlm_url: str, sandbox_dir: Path | str, phases: Sequence[Mapping[str, Any]],
    get_active_snapshot: Callable[[], Mapping[str, Any] | None], cache_salt: str,
    lang: str = "en", system_prompt: str | None = None, kb_policy: str = "latest",
    max_turns_per_phase: int = 8, max_tokens: int = 200, capture_screenshot_on_error: bool = False,
) -> dict[str, Any]:
    """Run a multi-phase sandboxed terminal Agentic session with live mid-session Ontology hot-reload."""
    sys_txt = system_prompt or (AGENT_SYSTEM_PROMPT_ZH if lang == "zh" else AGENT_SYSTEM_PROMPT_EN)
    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_txt}]
    phase_traces, all_cmds, all_gens, all_shas, shots, blocked = [], [], [], [], [], []

    for p_idx, phase in enumerate(phases):
        reload_event = phase["on_before_phase"]({"phase_index": p_idx, "phase_traces": phase_traces, "all_cmds": all_cmds}) if callable(phase.get("on_before_phase")) else None
        gen_meta = query_orlm_generation(orlm_url)
        snap = get_active_snapshot()
        prompt_text = str(phase["prompt"])
        g_info = build_active_ontology_grounding(prompt_text, snap, gen_meta, extra_keywords=tuple(phase.get("extra_keywords", ())))
        surfaced_ids = list(g_info["active_entity_ids"])
        full_user = f"{g_info['card']}\n\n{prompt_text}" if g_info["matched"] else prompt_text
        messages.append({"role": "user", "content": build_multimodal_user_content(full_user, tuple(phase.get("image_paths", ())))})

        phase_cmds, phase_gens, phase_shas, final_text = [], [], [], ""
        seen_cmds: set[str] = set()
        has_check_ok = False
        turn_cap = int(phase.get("max_turns", max_turns_per_phase))
        p_max_tok = int(phase.get("max_tokens", max_tokens))
        for t_idx in range(turn_cap + 1):
            res = call_orlm_chat(orlm_url, messages, cache_salt=cache_salt, gen_meta=gen_meta, kb_policy=kb_policy, max_tokens=p_max_tok)
            txt = res["content"]
            phase_gens.append(res["served_gen_id"]); phase_shas.append(res["served_kb_sha256"])
            all_gens.append(res["served_gen_id"]); all_shas.append(res["served_kb_sha256"])
            messages.append({"role": "assistant", "content": txt})

            tc = extract_tool_call(txt)
            if not tc or tc.get("name") != "run_shell" or not isinstance(tc.get("arguments", {}).get("command"), str):
                final_text = txt
                break
            cmd = str(tc["arguments"]["command"]).strip()
            if has_check_ok and (not cmd or cmd in seen_cmds):
                break
            seen_cmds.add(cmd)
            exec_res = execute_sandbox_tool(sandbox_dir, cmd)
            phase_cmds.append(exec_res); all_cmds.append(exec_res)
            if exec_res["blocked"]:
                blocked.append(exec_res)
            elif exec_res["exit_code"] == 0 and ("CHECK_OK" in exec_res["stdout"] or "SUITE_PASS" in exec_res["stdout"]):
                has_check_ok = True

            shot_imgs: list[Path] = []
            if capture_screenshot_on_error and exec_res["exit_code"] != 0:
                shot = render_terminal_screenshot(
                    sandbox_dir, title=f"sandbox :: phase {p_idx} turn {t_idx}", cmd=cmd,
                    stdout=exec_res["stdout"], stderr=exec_res["stderr"], exit_code=exec_res["exit_code"], filename=f"p{p_idx}_t{t_idx}.png",
                )
                shot_imgs.append(shot); shots.append(str(shot))

            tr_body = json.dumps({"exit_code": exec_res["exit_code"], "stdout": exec_res["stdout"], "stderr": exec_res["stderr"]}, ensure_ascii=False)
            obs_text = f"<tool_response>\n{tr_body}\n</tool_response>"
            dyn = build_active_ontology_grounding(f"{cmd}\n{exec_res['stdout']}\n{exec_res['stderr']}", snap, gen_meta)
            if dyn["matched"] and not set(dyn["active_entity_ids"]).issubset(set(surfaced_ids)):
                for eid in dyn["active_entity_ids"]:
                    if eid not in surfaced_ids:
                        surfaced_ids.append(eid)
                g_info = {"matched": True, "abstained": False, "card": dyn["card"], "active_entity_ids": tuple(surfaced_ids)}
                obs_text = f"{obs_text}\n\n{dyn['card']}"
            messages.append({"role": "user", "content": build_multimodal_user_content(obs_text, shot_imgs)})

        if has_check_ok and surfaced_ids and not extract_kb_citations(final_text):
            final_text, gid, gsha = _synthesize_final_summary(
                orlm_url, cache_salt=cache_salt, gen_meta=gen_meta, kb_policy=kb_policy,
                max_tokens=p_max_tok, lang=lang, card=g_info["card"], phase_cmds=phase_cmds, surfaced_ids=surfaced_ids,
            )
            phase_gens.append(gid); phase_shas.append(gsha); all_gens.append(gid); all_shas.append(gsha)
            messages.append({"role": "assistant", "content": final_text})

        cite_check = validate_kb_citations(extract_kb_citations(final_text), snap)
        phase_traces.append({
            "phase_index": p_idx, "reload_event": reload_event,
            "gen_id": gen_meta["gen_id"], "kb_sha256": gen_meta["kb_sha256"],
            "served_gen_ids": phase_gens, "served_kb_shas": phase_shas,
            "ontology_matched": g_info["matched"], "ontology_abstained": g_info["abstained"],
            "active_entity_ids": list(g_info["active_entity_ids"]),
            "commands": phase_cmds, "final_text": final_text, "citations": cite_check,
        })

    return {
        "cache_salt": cache_salt, "kb_policy": kb_policy, "phases": phase_traces,
        "total_tool_calls": len(all_cmds), "blocked_commands": blocked, "screenshots_captured": shots,
        "generations_seen": sorted(set(all_gens)), "kb_shas_seen": list(dict.fromkeys(all_shas)),
    }
