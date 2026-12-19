#!/usr/bin/env python3
"""Pure-functional frozen <1B DynaReason-Core-v2 ORLM native exporter & reference logits sealer (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.backbone.model import forward_core_v2  # noqa: E402
from dynareason_v2.backbone.posttrain_08b_lora import load_qwen08_text_trunk  # noqa: E402
from dynareason_v2.eval.scoring import compute_model_core_sha256  # noqa: E402

DEFAULT_CORE_V2_HOOK_LAYERS: tuple[int, ...] = (20, 21, 22, 23)
DEFAULT_REF_TOKEN_IDS: tuple[int, ...] = (151644, 872, 198, 9707, 151645)

_HF_COPY_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors.index.json",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _count_safetensors_params(model_dir: Path) -> dict[str, int]:
    total, text_n, vis_n, mtp_n = 0, 0, 0, 0
    for sf in sorted(model_dir.glob("*.safetensors")):
        if sf.is_symlink():
            continue
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                n = int(f.get_tensor(k).numel())
                total += n
                if k.startswith("model.language_model."):
                    text_n += n
                elif k.startswith("model.visual."):
                    vis_n += n
                elif k.startswith("mtp."):
                    mtp_n += n
    return {"total_params": total, "text_params": text_n, "vision_params": vis_n, "mtp_params": mtp_n}


def _dump_orlm_reference_vectors(
    export_dir: Path,
    *,
    orlm_bin: str,
    num_layers: int,
    token_ids: Sequence[int],
    gpu_id: int = 0,
) -> dict[str, Any]:
    """Run live `orlm dump-hidden` on exported directory to seal reference hidden states and logits."""
    ref_in = export_dir / "ref_tokens.bin"
    ref_h = export_dir / "ref_hidden.f16"
    ref_l = export_dir / "ref_logits.f32"
    ref_in.write_bytes(struct.pack("<II", 1, len(token_ids)) + struct.pack(f"<{len(token_ids)}i", *[int(x) for x in token_ids]))

    t0 = time.monotonic()
    cmd = [
        orlm_bin, "dump-hidden", "-m", str(export_dir), "--gpu", str(gpu_id),
        "--bf16-lm-head", "--no-mtp", "--host-ram-gb", "8",
        "--dump-layer", str(int(num_layers)),
        "--dump-in", str(ref_in), "--dump-out", str(ref_h), "--dump-ref-logits", str(ref_l),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
    orlm_logits = np.fromfile(ref_l, dtype=np.float32)
    top5 = [int(i) for i in np.argsort(orlm_logits)[-5:][::-1]]
    return {
        "ref_token_ids": [int(x) for x in token_ids],
        "ref_hidden_file": ref_h.name,
        "ref_logits_file": ref_l.name,
        "ref_logits_count": int(orlm_logits.size),
        "ref_logits_sha256": _sha256_file(ref_l),
        "ref_top5_tokens": top5,
        "orlm_dump_wall_ms": wall_ms,
        "orlm_stderr_tail": proc.stderr.strip()[-260:],
    }


def _verify_pytorch_vs_orlm_ref_logits(export_dir: Path, token_ids: Sequence[int], device: str = "cuda:0") -> dict[str, Any]:
    """Compare PyTorch forward_core_v2 logits against sealed ORLM ref_logits.f32."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    params, cfg = load_qwen08_text_trunk(export_dir, dev)
    cfg["hook_layers"] = ()
    cfg["max_loop_steps"] = 1
    cfg["special_tokens"] = {}
    params["vision"] = None
    params["hooks"] = {}
    with torch.no_grad():
        out = forward_core_v2(
            torch.tensor([list(token_ids)], dtype=torch.long, device=dev),
            params, cfg, onto_bank=None, loop_steps=1, simulate_orlm_fp8_kv=True,
        )
        pt_logits = out["logits"][0, -1].detach().cpu().float()
    orlm_logits = torch.from_numpy(np.fromfile(export_dir / "ref_logits.f32", dtype=np.float32))
    cos = float(F.cosine_similarity(pt_logits, orlm_logits, dim=0).item())
    pt_top5 = torch.topk(pt_logits, 5).indices.tolist()
    orlm_top5 = torch.topk(orlm_logits, 5).indices.tolist()
    del params
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "cos_logits": round(cos, 6),
        "top1_exact_match": int(pt_top5[0]) == int(orlm_top5[0]),
        "pt_top5": [int(x) for x in pt_top5],
        "orlm_top5": [int(x) for x in orlm_top5],
        "max_abs_logits": round(float((pt_logits - orlm_logits).abs().max().item()), 5),
    }


def export_frozen_core_v2_for_orlm(
    *,
    src_model_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "frozen_08b",
    out_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "orlm_export",
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    hook_layers: Sequence[int] = DEFAULT_CORE_V2_HOOK_LAYERS,
    ref_token_ids: Sequence[int] = DEFAULT_REF_TOKEN_IDS,
    gpu_id: int = 0,
    link_weights: bool = True,
) -> dict[str, Any]:
    """Export frozen <1B Core-v2 into an immutable ORLM directory with core_manifest.json and ref logits."""
    sdir, odir = Path(src_model_dir).resolve(), Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)

    for fn in _HF_COPY_FILES:
        src = sdir / fn
        if src.exists():
            shutil.copy2(src, odir / fn)

    weight_files: list[str] = []
    for sf in sorted(sdir.glob("*.safetensors")):
        if sf.is_symlink():
            continue
        dst = odir / sf.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if link_weights:
            try:
                os.link(sf, dst)
            except OSError:
                shutil.copy2(sf, dst)
        else:
            shutil.copy2(sf, dst)
        weight_files.append(sf.name)
    if not weight_files:
        raise FileNotFoundError(f"No .safetensors files found under {sdir}")

    cfg = json.loads((odir / "config.json").read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    pcounts = _count_safetensors_params(odir)
    if pcounts["total_params"] >= 1_000_000_000:
        raise ValueError(f"Exported Core-v2 must be < 1B params, got {pcounts['total_params']}")

    core_fp = compute_model_core_sha256(odir)
    ref_meta: dict[str, Any] = {"skipped": True}
    pt_parity: dict[str, Any] = {"skipped": True}
    if Path(orlm_bin).exists():
        ref_meta = _dump_orlm_reference_vectors(
            odir, orlm_bin=orlm_bin, num_layers=int(tc["num_hidden_layers"]), token_ids=ref_token_ids, gpu_id=gpu_id,
        )
        pt_parity = _verify_pytorch_vs_orlm_ref_logits(odir, ref_token_ids, device=f"cuda:{gpu_id}")

    manifest = {
        "schema_version": "core_v2_orlm_export_v1",
        "arch_name": "DynaReason-Core-v2-0.8B",
        "source_dir": str(sdir),
        "export_dir": str(odir),
        "core_sha256": core_fp["core_sha256"],
        "total_bytes": int(core_fp["total_bytes"]),
        "weight_files": weight_files,
        "param_counts": pcounts,
        "d_model": int(tc["hidden_size"]),
        "intermediate_size": int(tc["intermediate_size"]),
        "num_hidden_layers": int(tc["num_hidden_layers"]),
        "vocab_size": int(tc["vocab_size"]),
        "hook_layers": [int(x) for x in hook_layers],
        "optimizer_steps_on_reload": 0,
        "orlm_reference": ref_meta,
        "pytorch_vs_orlm_trunk_parity": pt_parity,
    }
    (odir / "core_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def verify_orlm_core_immutability(export_dir: Path | str) -> dict[str, Any]:
    """Verify byte-exact core_sha256 of exported Core-v2 directory against sealed core_manifest.json."""
    odir = Path(export_dir).resolve()
    manifest = json.loads((odir / "core_manifest.json").read_text(encoding="utf-8"))
    live_fp = compute_model_core_sha256(odir)
    unchanged = str(live_fp["core_sha256"]) == str(manifest["core_sha256"])
    return {
        "export_dir": str(odir),
        "expected_core_sha256": manifest["core_sha256"],
        "actual_core_sha256": live_fp["core_sha256"],
        "core_immutable": unchanged,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export frozen <1B Core-v2 to ORLM native directory with sealed manifest.")
    ap.add_argument("--src-model-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "frozen_08b"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "orlm_export"))
    ap.add_argument("--orlm-bin", default="/root/orlm/zig-out/bin/orlm")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    manifest = export_frozen_core_v2_for_orlm(
        src_model_dir=args.src_model_dir, out_dir=args.out_dir, orlm_bin=args.orlm_bin, gpu_id=args.gpu,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
