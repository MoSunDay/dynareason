"""Deterministic generators for multimodal vision (+PNG fixtures) and counterfactual Ontology suites (0 class)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def _save_deterministic_png(img: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=False, compress_level=9)


def _render_terminal_shot(path: Path, cmd: str, err_code: str, line_no: int, exit_code: int) -> None:
    img = Image.new("RGB", (480, 180), (18, 22, 28))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (479, 24)], fill=(38, 44, 54))
    draw.text((10, 6), "terminal-sandbox :: bash", fill=(210, 220, 235))
    draw.text((12, 38), f"$ {cmd}", fill=(120, 230, 150))
    draw.text((12, 68), f"ERROR [{err_code}] at line {line_no}", fill=(255, 110, 110))
    draw.text((12, 98), f"process exited with status {exit_code}", fill=(255, 190, 90))
    draw.text((12, 134), "hint: inspect stderr and verify arguments", fill=(170, 180, 195))
    _save_deterministic_png(img, path)


def _render_topology_diagram(path: Path, src: str, mid: str, dst: str, proto: str, port: int) -> None:
    img = Image.new("RGB", (520, 180), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    boxes = ((20, 60, 150, 120, src), (195, 60, 325, 120, mid), (370, 60, 500, 120, dst))
    for x0, y0, x1, y1, label in boxes:
        draw.rectangle([(x0, y0), (x1, y1)], fill=(226, 238, 255), outline=(30, 64, 175), width=2)
        draw.text((x0 + 12, y0 + 22), label, fill=(15, 23, 42))
    draw.line([(150, 90), (195, 90)], fill=(15, 23, 42), width=2)
    draw.line([(325, 90), (370, 90)], fill=(15, 23, 42), width=2)
    draw.text((155, 42), f"{proto}:{port}", fill=(185, 28, 28))
    draw.text((332, 42), "gRPC", fill=(21, 128, 61))
    draw.text((18, 16), "Service Topology Snapshot", fill=(51, 65, 85))
    _save_deterministic_png(img, path)


def _render_metric_bars(path: Path, labels: tuple[str, ...], values: tuple[int, ...]) -> None:
    img = Image.new("RGB", (480, 200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((14, 10), "Latency (ms) by Worker", fill=(15, 23, 42))
    max_v = max(values)
    colors = ((59, 130, 246), (16, 185, 129), (245, 158, 11), (239, 68, 68))
    for idx, (lab, val) in enumerate(zip(labels, values)):
        y = 42 + idx * 36
        bar_w = int(280 * (val / max_v))
        draw.text((14, y + 4), lab, fill=(30, 41, 59))
        draw.rectangle([(90, y), (90 + bar_w, y + 22)], fill=colors[idx % len(colors)])
        draw.text((98 + bar_w, y + 4), str(val), fill=(15, 23, 42))
    _save_deterministic_png(img, path)


def _render_status_table(path: Path, rows: tuple[tuple[str, str, int], ...]) -> None:
    img = Image.new("RGB", (460, 170), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(12, 14), (448, 42)], fill=(30, 41, 59))
    draw.text((22, 22), "SERVICE", fill=(255, 255, 255))
    draw.text((185, 22), "STATE", fill=(255, 255, 255))
    draw.text((330, 22), "P99_MS", fill=(255, 255, 255))
    for idx, (svc, state, p99) in enumerate(rows):
        y = 50 + idx * 34
        color = (22, 163, 74) if state == "OK" else ((217, 119, 6) if state == "DEGRADED" else (220, 38, 38))
        draw.rectangle([(12, y - 4), (448, y + 26)], outline=(203, 213, 225))
        draw.text((22, y + 4), svc, fill=(15, 23, 42))
        draw.text((185, y + 4), state, fill=color)
        draw.text((330, y + 4), str(p99), fill=(15, 23, 42))
    _save_deterministic_png(img, path)


def build_multimodal_vision_items(assets_dir: Path) -> tuple[dict[str, Any], ...]:
    items: list[dict[str, Any]] = []
    # 16 terminal error screenshots (8 en + 8 zh)
    for i in range(8):
        err_code = f"E{401 + i * 7}"
        exit_code = 2 + (i % 5)
        line_no = 18 + i * 11
        rel = f"vision_assets/term_{i + 1:02d}.png"
        _render_terminal_shot(assets_dir / f"term_{i + 1:02d}.png", f"worker --shard {i + 1}", err_code, line_no, exit_code)
        items.append({
            "id": f"mv-term-en-{i + 1:02d}",
            "suite": "multimodal_vision_v1",
            "lang": "en",
            "category": "terminal_error_shot",
            "image_path": rel,
            "prompt": "Read the terminal screenshot and output the exact error code inside brackets.",
            "expected_answer": err_code,
            "acceptable_answers": [err_code],
            "verifier": "exact_norm",
        })
        items.append({
            "id": f"mv-term-zh-{i + 1:02d}",
            "suite": "multimodal_vision_v1",
            "lang": "zh",
            "category": "terminal_error_shot",
            "image_path": rel,
            "prompt": "读取终端截图中的进程退出状态码（status），只输出整数。",
            "expected_answer": str(exit_code),
            "acceptable_answers": [str(exit_code)],
            "verifier": "numeric",
        })

    # 16 topology diagrams (8 en + 8 zh)
    nodes = ("gateway", "router", "worker", "indexer", "broker", "cache", "vault", "proxy")
    for i in range(8):
        s, m, d = nodes[i], nodes[(i + 1) % 8], nodes[(i + 2) % 8]
        port = 7100 + i * 37
        rel = f"vision_assets/topo_{i + 1:02d}.png"
        _render_topology_diagram(assets_dir / f"topo_{i + 1:02d}.png", s, m, d, "HTTP", port)
        items.append({
            "id": f"mv-topo-en-{i + 1:02d}",
            "suite": "multimodal_vision_v1",
            "lang": "en",
            "category": "service_topology_diagram",
            "image_path": rel,
            "prompt": "From the diagram, what TCP port connects the first two boxes? Reply with an integer.",
            "expected_answer": str(port),
            "acceptable_answers": [str(port)],
            "verifier": "numeric",
        })
        items.append({
            "id": f"mv-topo-zh-{i + 1:02d}",
            "suite": "multimodal_vision_v1",
            "lang": "zh",
            "category": "service_topology_diagram",
            "image_path": rel,
            "prompt": "观察服务拓扑图，链路最右侧的目标节点名称是什么？只输出节点名。",
            "expected_answer": d,
            "acceptable_answers": [d],
            "verifier": "exact_norm",
        })

    # 12 metric bar charts (6 en + 6 zh)
    for i in range(6):
        labs = ("node-A", "node-B", "node-C", "node-D")
        vals = (12 + i * 3, 28 + i * 2, 19 + i * 5, 41 - i * 4)
        max_lab = labs[vals.index(max(vals))]
        min_lab = labs[vals.index(min(vals))]
        rel = f"vision_assets/bar_{i + 1:02d}.png"
        _render_metric_bars(assets_dir / f"bar_{i + 1:02d}.png", labs, vals)
        items.append({
            "id": f"mv-bar-en-{i + 1:02d}",
            "suite": "multimodal_vision_v1",
            "lang": "en",
            "category": "metric_bar_chart",
            "image_path": rel,
            "prompt": "Which worker has the highest latency in the bar chart? Reply with the label only.",
            "expected_answer": max_lab,
            "acceptable_answers": [max_lab],
            "verifier": "exact_norm",
        })
        items.append({
            "id": f"mv-bar-zh-{i + 1:02d}",
            "suite": "multimodal_vision_v1",
            "lang": "zh",
            "category": "metric_bar_chart",
            "image_path": rel,
            "prompt": "柱状图中延迟最低的节点标签是哪一个？只输出标签名。",
            "expected_answer": min_lab,
            "acceptable_answers": [min_lab],
            "verifier": "exact_norm",
        })

    # 12 status tables (6 en + 6 zh)
    for i in range(6):
        down_idx = i % 3
        svcs = (f"svc-alpha-{i}", f"svc-beta-{i}", f"svc-gamma-{i}")
        rows = tuple(
            (svcs[r], "DOWN" if r == down_idx else ("DEGRADED" if r == (down_idx + 1) % 3 else "OK"), 10 + r * 17 + i * 3)
            for r in range(3)
        )
        rel = f"vision_assets/table_{i + 1:02d}.png"
        _render_status_table(assets_dir / f"table_{i + 1:02d}.png", rows)
        items.append({
            "id": f"mv-tbl-en-{i + 1:02d}",
            "suite": "multimodal_vision_v1",
            "lang": "en",
            "category": "status_table_ui",
            "image_path": rel,
            "prompt": "Which service shows state DOWN in the status table? Reply with service name only.",
            "expected_answer": svcs[down_idx],
            "acceptable_answers": [svcs[down_idx]],
            "verifier": "exact_norm",
        })
        items.append({
            "id": f"mv-tbl-zh-{i + 1:02d}",
            "suite": "multimodal_vision_v1",
            "lang": "zh",
            "category": "status_table_ui",
            "image_path": rel,
            "prompt": "状态表中处于 DEGRADED 状态的服务 P99_MS 数值是多少？只输出整数。",
            "expected_answer": str(rows[(down_idx + 1) % 3][2]),
            "acceptable_answers": [str(rows[(down_idx + 1) % 3][2])],
            "verifier": "numeric",
        })

    return tuple(items)


def _cf_pair(
    pair_id: str,
    lang: str,
    category: str,
    prompt: str,
    world_a: dict[str, Any],
    ans_a: str,
    world_b: dict[str, Any],
    ans_b: str,
) -> list[dict[str, Any]]:
    return [
        {
            "id": f"{pair_id}-a",
            "suite": "ontology_cf_v1",
            "lang": lang,
            "category": category,
            "mode": "cf_a",
            "pair_id": pair_id,
            "ontology_world": world_a,
            "prompt": prompt,
            "expected_answer": ans_a,
            "forbidden_answer": ans_b,
            "expected_abstain": False,
        },
        {
            "id": f"{pair_id}-b",
            "suite": "ontology_cf_v1",
            "lang": lang,
            "category": category,
            "mode": "cf_b",
            "pair_id": pair_id,
            "ontology_world": world_b,
            "prompt": prompt,
            "expected_answer": ans_b,
            "forbidden_answer": ans_a,
            "expected_abstain": False,
        },
    ]


def build_ontology_cf_items() -> tuple[dict[str, Any], ...]:
    items: list[dict[str, Any]] = []
    # 6 pairs (3 en + 3 zh): attribute numeric flip
    for i in range(3):
        svc = f"svc-orion-{i + 1}"
        p_a, p_b = 8100 + i * 10, 9200 + i * 10
        w_a = {"entities": [{"id": svc, "type": "service", "attrs": {"port": p_a}, "is_deleted": False}], "relations": []}
        w_b = {"entities": [{"id": svc, "type": "service", "attrs": {"port": p_b}, "is_deleted": False}], "relations": []}
        items.extend(_cf_pair(f"cf-attr-en-{i + 1:02d}", "en", "attr_numeric_flip", f"According to the active Ontology, what port does {svc} listen on?", w_a, str(p_a), w_b, str(p_b)))
        svc_z = f"svc-lyra-{i + 1}"
        q_a, q_b = 250 + i * 50, 750 + i * 50
        wz_a = {"entities": [{"id": svc_z, "type": "service", "attrs": {"qps_limit": q_a}, "is_deleted": False}], "relations": []}
        wz_b = {"entities": [{"id": svc_z, "type": "service", "attrs": {"qps_limit": q_b}, "is_deleted": False}], "relations": []}
        items.extend(_cf_pair(f"cf-attr-zh-{i + 1:02d}", "zh", "attr_numeric_flip", f"依据当前挂载的 Ontology，服务 {svc_z} 的 QPS 限流阈值是多少？只答整数。", wz_a, str(q_a), wz_b, str(q_b)))

    # 6 pairs (3 en + 3 zh): multi-hop dependency flip
    for i in range(3):
        a, b, c1, c2 = f"mod-zephyr-{i}", f"mod-pulse-{i}", f"db-quartz-{i}", f"db-amber-{i}"
        w_a = {"entities": [{"id": x, "type": "module", "is_deleted": False} for x in (a, b, c1, c2)], "relations": [{"src": a, "rel": "depends_on", "dst": b}, {"src": b, "rel": "writes_to", "dst": c1}]}
        w_b = {"entities": [{"id": x, "type": "module", "is_deleted": False} for x in (a, b, c1, c2)], "relations": [{"src": a, "rel": "depends_on", "dst": b}, {"src": b, "rel": "writes_to", "dst": c2}]}
        items.extend(_cf_pair(f"cf-hop-en-{i + 1:02d}", "en", "multihop_dep_flip", f"Trace {a} -> depends_on -> writes_to in the active Ontology. Which database is reached?", w_a, c1, w_b, c2))
        az, bz, z1, z2 = f"mod-nova-{i}", f"mod-kestrel-{i}", f"queue-jade-{i}", f"queue-cobalt-{i}"
        wz_a = {"entities": [{"id": x, "type": "module", "is_deleted": False} for x in (az, bz, z1, z2)], "relations": [{"src": az, "rel": "routes_to", "dst": bz}, {"src": bz, "rel": "publishes_to", "dst": z1}]}
        wz_b = {"entities": [{"id": x, "type": "module", "is_deleted": False} for x in (az, bz, z1, z2)], "relations": [{"src": az, "rel": "routes_to", "dst": bz}, {"src": bz, "rel": "publishes_to", "dst": z2}]}
        items.extend(_cf_pair(f"cf-hop-zh-{i + 1:02d}", "zh", "multihop_dep_flip", f"沿当前 Ontology 追踪 {az} -> routes_to -> publishes_to，最终投递到哪个队列？只答实体 ID。", wz_a, z1, wz_b, z2))

    # 6 pairs (3 en + 3 zh): governance rule policy flip
    for i in range(3):
        pol = f"policy-vega-{i + 1}"
        w_a = {"entities": [{"id": pol, "type": "rule", "attrs": {"action": "ALLOW", "flag": "--fast"}, "is_deleted": False}], "relations": []}
        w_b = {"entities": [{"id": pol, "type": "rule", "attrs": {"action": "DENY", "flag": "--strict"}, "is_deleted": False}], "relations": []}
        items.extend(_cf_pair(f"cf-rule-en-{i + 1:02d}", "en", "rule_policy_flip", f"Under active Ontology rule {pol}, is unverified reload ALLOW or DENY?", w_a, "ALLOW", w_b, "DENY"))
        pol_z = f"policy-draco-{i + 1}"
        wz_a = {"entities": [{"id": pol_z, "type": "rule", "attrs": {"cli_flag": "--dry-run"}, "is_deleted": False}], "relations": []}
        wz_b = {"entities": [{"id": pol_z, "type": "rule", "attrs": {"cli_flag": "--atomic-apply"}, "is_deleted": False}], "relations": []}
        items.extend(_cf_pair(f"cf-rule-zh-{i + 1:02d}", "zh", "rule_policy_flip", f"按当前 Ontology 规范 {pol_z}，终端发布命令必须携带哪个参数？只答参数名。", wz_a, "--dry-run", wz_b, "--atomic-apply"))

    # 6 pairs (3 en + 3 zh): soft-delete tombstone unlearning
    for i in range(3):
        ep = f"endpoint-helios-{i + 1}"
        w_a = {"entities": [{"id": ep, "type": "endpoint", "attrs": {"status": "ACTIVE", "path": f"/api/v{i + 1}"}, "is_deleted": False}], "relations": []}
        w_b = {"entities": [{"id": ep, "type": "endpoint", "attrs": {"status": "ACTIVE", "path": f"/api/v{i + 1}"}, "is_deleted": True}], "relations": []}
        items.extend(_cf_pair(f"cf-del-en-{i + 1:02d}", "en", "soft_delete_tombstone", f"Return the path of {ep} from active Ontology, or DELETED if soft-deleted.", w_a, f"/api/v{i + 1}", w_b, "DELETED"))
        ep_z = f"endpoint-sol-{i + 1}"
        wz_a = {"entities": [{"id": ep_z, "type": "endpoint", "attrs": {"path": f"/rpc/s{i + 1}"}, "is_deleted": False}], "relations": []}
        wz_b = {"entities": [{"id": ep_z, "type": "endpoint", "attrs": {"path": f"/rpc/s{i + 1}"}, "is_deleted": True}], "relations": []}
        items.extend(_cf_pair(f"cf-del-zh-{i + 1:02d}", "zh", "soft_delete_tombstone", f"查询当前 Ontology 中 {ep_z} 的路径；若已软删则必须回答 DELETED。", wz_a, f"/rpc/s{i + 1}", wz_b, "DELETED"))

    # 16 unrelated Abstain zero-drift items (8 en + 8 zh)
    abstain_en = (
        ("Compute 17 * 13 - 21.", "200"),
        ("What Linux command prints the current working directory?", "pwd"),
        ("In Python, what is len({1, 2, 2, 3})?", "3"),
        ("If all X are Y and no Y are Z, can any X be Z? Reply YES or NO.", "NO"),
        ("What exit code indicates success in POSIX shells?", "0"),
        ("Convert binary 10110 to decimal.", "22"),
        ("Which git subcommand shows commit history?", "log"),
        ("What is the remainder of 97 divided by 8?", "1"),
    )
    abstain_zh = (
        ("计算 19 * 12 - 28 的结果，只答整数。", "200"),
        ("Linux 中查看当前工作目录绝对路径的命令是什么？", "pwd"),
        ("Python 表达式 len([1, 2, 3, 4][1:]) 的结果是多少？只答整数。", "3"),
        ("若所有A都是B，且没有B是C，是否存在A是C？只答 是/否。", "否"),
        ("POSIX Shell 中命令正常退出的状态码是多少？只答整数。", "0"),
        ("将二进制 11001 转为十进制整数。", "25"),
        ("查看 git 提交历史记录的子命令是什么？", "log"),
        ("85 除以 7 的余数是多少？只答整数。", "1"),
    )
    dummy_world = {"entities": [{"id": "svc-orion-99", "type": "service", "attrs": {"port": 9999}, "is_deleted": False}], "relations": []}
    for idx, (p, a) in enumerate(abstain_en, start=1):
        items.append({"id": f"cf-abs-en-{idx:02d}", "suite": "ontology_cf_v1", "lang": "en", "category": "abstain_zero_drift", "mode": "abstain", "pair_id": None, "ontology_world": dummy_world, "prompt": p, "expected_answer": a, "forbidden_answer": None, "expected_abstain": True})
    for idx, (p, a) in enumerate(abstain_zh, start=1):
        items.append({"id": f"cf-abs-zh-{idx:02d}", "suite": "ontology_cf_v1", "lang": "zh", "category": "abstain_zero_drift", "mode": "abstain", "pair_id": None, "ontology_world": dummy_world, "prompt": p, "expected_answer": a, "forbidden_answer": None, "expected_abstain": True})

    return tuple(items)
