#!/usr/bin/env python3
"""End-to-end OpenCoder Ontology -> .dkw/.dkwp v2 -> ORLM validate/reload CLI pipeline (0 class)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
_VENV_PY = REPO_ROOT / ".venv" / "bin" / "python"
if _VENV_PY.exists():
    try:
        import torch  # noqa: F401
    except ImportError:
        os.execv(str(_VENV_PY), [str(_VENV_PY), *sys.argv])

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.compiler.incremental_compile import compile_full_dkw, compile_incremental_dkwp  # noqa: E402
from dynareason_v2.compiler.phase1_artifacts import load_phase1_artifacts  # noqa: E402
from dynareason_v2.compiler.qwen35_frozen_tail import _open_weight_index, make_qwen35_embed_text_fn  # noqa: E402
from dynareason_v2.ontology.delta import diff_snapshots  # noqa: E402
from dynareason_v2.ontology.opencoder_source import fetch_opencoder_snapshot, resolve_connection  # noqa: E402
from dynareason_v2.ontology.schema import snapshot_stats  # noqa: E402


def _http_json(url: str, method: str = "GET", payload: Mapping[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ORLM HTTP {exc.code} on {url}: {body}") from exc


def orlm_validate_package(orlm_url: str, pkg_path: Path | str, compatible_core_sha256: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"path": str(Path(pkg_path).resolve())}
    if compatible_core_sha256:
        body["compatible_core_sha256"] = str(compatible_core_sha256)
    return _http_json(f"{orlm_url.rstrip('/')}/v1/dynareason/validate", method="POST", payload=body)


def orlm_reload_package(orlm_url: str, pkg_path: Path | str, compatible_core_sha256: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"path": str(Path(pkg_path).resolve())}
    if compatible_core_sha256:
        body["compatible_core_sha256"] = str(compatible_core_sha256)
    return _http_json(f"{orlm_url.rstrip('/')}/v1/dynareason/reload", method="POST", payload=body)


def orlm_rollback(orlm_url: str, *, gen_id: int | None = None, kb_sha256: str | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if gen_id is not None:
        body["gen_id"] = int(gen_id)
    if kb_sha256:
        body["kb_sha256"] = str(kb_sha256)
    return _http_json(f"{orlm_url.rstrip('/')}/v1/dynareason/rollback", method="POST", payload=body)


def orlm_status(orlm_url: str) -> dict[str, Any]:
    return _http_json(f"{orlm_url.rstrip('/')}/v1/dynareason/status", method="GET")


def _pick_compile_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(0)
        if free_b >= 512 * 1024 * 1024:
            return torch.device("cuda:0")
    return torch.device("cpu")


def load_publish_compiler(artifact_dir: Path | str, *, device: str = "auto") -> dict[str, Any]:
    """Load frozen Phase-1 H_phi + frozen Qwen3.5 embed_tokens text encoder (opt=0)."""
    dev = _pick_compile_device(device)
    if dev.type == "cpu":
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 4)))
    h_phi, hooks, manifest = load_phase1_artifacts(artifact_dir, device=dev)
    mpath = Path(manifest["frozen_backbone_path"])
    tokenizer = AutoTokenizer.from_pretrained(mpath)
    wm, handles = _open_weight_index(mpath)
    ekey = "model.language_model.embed_tokens.weight" if "model.language_model.embed_tokens.weight" in wm else "model.embed_tokens.weight"
    embed_w_cpu = handles[wm[ekey]].get_tensor(ekey).to(dtype=torch.bfloat16).contiguous()
    embed_fn = make_qwen35_embed_text_fn(tokenizer, embed_w_cpu)
    return {
        "device": dev,
        "h_phi": h_phi,
        "hooks": hooks,
        "manifest": manifest,
        "tokenizer": tokenizer,
        "embed_w_cpu": embed_w_cpu,
        "embed_fn": embed_fn,
    }


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def publish_ontology_snapshot(
    snapshot: Mapping[str, Any],
    *,
    compiler_ctx: Mapping[str, Any],
    out_dir: Path | str,
    prev_state: Mapping[str, Any] | None = None,
    orlm_url: str | None = None,
    dry_run: bool = False,
    kb_version: str | None = None,
    buckets_per_group: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Auto-select full .dkw vs incremental .dkwp, audit FM-1, preflight validate, and reload ORLM."""
    mf = compiler_ctx["manifest"]
    h_phi = compiler_ctx["h_phi"]
    embed_fn = compiler_ctx["embed_fn"]
    core_sha = str(mf["compatible_core_sha256"])
    env_key = str(snapshot.get("env_key", "ontology"))
    ver = kb_version or f"{env_key}-r{snapshot.get('max_revision', 0)}-{str(snapshot['ontology_sha256'])[:8]}"

    use_incremental = False
    delta = None
    if prev_state is not None and prev_state.get("snapshot") is not None:
        prev_snap = prev_state["snapshot"]
        if str(prev_snap.get("ontology_sha256")) == str(snapshot["ontology_sha256"]):
            delta = diff_snapshots(prev_snap, snapshot)
            use_incremental = True
        else:
            delta = diff_snapshots(prev_snap, snapshot)
            use_incremental = True

    out_root = Path(out_dir)
    if use_incremental and delta is not None:
        state = compile_incremental_dkwp(
            prev_state, delta, h_phi, kb_version=ver, embed_text_fn=embed_fn
        )
        kind = "delta_patch"
        pkg_bytes = state["raw_patch_bytes"]
        hdr = state["patch_header"]
        pkg_path = out_root / f"{ver}.dkwp"
        max_cos = float(hdr["router_collision_max_cos"])
        kb_sha = str(hdr["target_kb_sha256"])
    else:
        state = compile_full_dkw(
            snapshot, h_phi,
            compatible_core_sha256=core_sha,
            hook_layers=mf["hook_layers"],
            d_model=int(mf["d_model"]),
            router_dim=int(mf["router_dim"]),
            rank_rule=int(mf["rank_rule"]),
            fact_dim=int(mf["fact_dim"]),
            enc_dim=int(mf["enc_dim"]),
            weight_dtype="BF16",
            buckets_per_group=buckets_per_group,
            kb_version=ver,
            embed_text_fn=embed_fn,
        )
        kind = "full"
        pkg_bytes = state["raw_bytes"]
        hdr = state["header"]
        pkg_path = out_root / f"{ver}.dkw"
        max_cos = float(hdr["router_collision_max_cos"])
        kb_sha = str(hdr["kb_sha256"])

    if max_cos >= 0.75:
        raise RuntimeError(f"FM-1 router collision gate failed: {max_cos:.4f} >= 0.75")
    if int(state["optimizer_steps"]) != 0:
        raise RuntimeError(f"Non-zero optimizer_steps detected: {state['optimizer_steps']}")
    _atomic_write_bytes(pkg_path, pkg_bytes)

    val_res: dict[str, Any] | None = None
    rel_res: dict[str, Any] | None = None
    if orlm_url:
        val_res = orlm_validate_package(orlm_url, pkg_path, compatible_core_sha256=core_sha)
        if not val_res.get("valid") or not val_res.get("probe_ok"):
            raise RuntimeError(f"ORLM validate preflight rejected package {pkg_path}: {val_res}")
        if not dry_run:
            rel_res = orlm_reload_package(orlm_url, pkg_path, compatible_core_sha256=core_sha)
            if rel_res.get("status") != "reloaded":
                raise RuntimeError(f"ORLM reload failed for {pkg_path}: {rel_res}")

    report = {
        "schema_version": "dynareason-publish-v1",
        "env_key": env_key,
        "mode": kind,
        "dry_run": bool(dry_run),
        "package_path": str(pkg_path.resolve()),
        "package_bytes": len(pkg_bytes),
        "kb_version": ver,
        "kb_sha256": kb_sha,
        "ontology_sha256": str(snapshot["ontology_sha256"]),
        "compatible_core_sha256": core_sha,
        "h_phi_sha256": str(state["h_phi_sha256"]),
        "optimizer_steps": int(state["optimizer_steps"]),
        "compiled_shard_count": int(state["compiled_shard_count"]),
        "total_shards": len(state["bundle"]["shards"]),
        "compile_ms": float(state["compile_ms"]),
        "router_collision_max_cos": round(max_cos, 6),
        "fm1_passed": max_cos < 0.75,
        "snapshot_stats": snapshot_stats(snapshot),
        "orlm_validate": val_res,
        "orlm_reload": rel_res,
    }
    return report, state


def _save_prev_state(state_path: Path, state: Mapping[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_bundle = {
        "header": state["bundle"]["header"],
        "kb_sha256": state["bundle"]["kb_sha256"],
        "shards": {
            sid: {
                "shard_id": sh["shard_id"],
                "shard_sha256": sh["shard_sha256"],
                "tensors": {k: v.detach().cpu() for k, v in sh["tensors"].items()},
            }
            for sid, sh in state["bundle"]["shards"].items()
        },
    }
    payload = {
        "bundle": cpu_bundle,
        "snapshot": state["snapshot"],
        "shards_spec": state["shards_spec"],
        "buckets_per_group": state.get("buckets_per_group", 2),
        "mirror_cross_shard_relations": state.get("mirror_cross_shard_relations", False),
        "enc_dim": state.get("enc_dim", 2560),
    }
    tmp = state_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, state_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile & publish OpenCoder Ontology to ORLM via .dkw/.dkwp v2.")
    ap.add_argument("--env", required=True, help="OpenCoder Ontology environment key (e.g. xianmeng-42, debug)")
    ap.add_argument("--server", default=os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091"))
    ap.add_argument("--no-auth", action="store_true", default=True)
    ap.add_argument("--token-file", default=None)
    ap.add_argument("--transport", choices=("http", "cli"), default="http")
    ap.add_argument("--snapshot-file", default=None, help="Optional local OntologySnapshot JSON (read-only offline mode)")
    ap.add_argument("--artifact-dir", default=str(REPO_ROOT / "artifacts" / "phase1"))
    ap.add_argument("--state-dir", default="/tmp/dynareason_publish_state")
    ap.add_argument("--out-dir", default="/tmp/dynareason_packages")
    ap.add_argument("--orlm-url", default=os.environ.get("ORLM_SERVER_URL", ""))
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--force-full", action="store_true", default=False)
    ap.add_argument("--buckets", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--kb-version", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.snapshot_file:
        snapshot = json.loads(Path(args.snapshot_file).read_text(encoding="utf-8"))
    else:
        no_auth = args.no_auth and not args.token_file and not os.environ.get("OPENCODER_SERVER_TOKEN")
        conn = resolve_connection(server=args.server, no_auth=no_auth, token_file=args.token_file)
        snapshot = fetch_opencoder_snapshot(
            args.env, conn=conn, transport=args.transport, include_details=True, fetch_text_content=False
        )

    compiler_ctx = load_publish_compiler(args.artifact_dir, device=args.device)
    state_path = Path(args.state_dir) / f"{args.env}.pt"
    prev_state = None
    if not args.force_full and state_path.exists():
        prev_state = torch.load(state_path, map_location="cpu", weights_only=False)

    report, next_state = publish_ontology_snapshot(
        snapshot, compiler_ctx=compiler_ctx, out_dir=args.out_dir, prev_state=prev_state,
        orlm_url=(args.orlm_url.strip() or None), dry_run=args.dry_run,
        kb_version=args.kb_version, buckets_per_group=args.buckets,
    )
    if not args.dry_run:
        _save_prev_state(state_path, next_state)
    report["total_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
