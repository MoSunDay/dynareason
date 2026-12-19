"""DynaReason Dual-Artifact Binary Distribution Contract (TODO #21).

Exports and verifies strictly decoupled artifacts:
  1. Frozen reasoning core: `core.safetensors` + `core_manifest.json` (FP16 / INT8-PerChannel)
  2. Versioned dynamic weight package: `kb_vN.dkw` (`DRDKW001`) + incremental delta `.dkwp` (`DRDKWP01`)
"""

from dynareason.export.dkw_format import (
    ARCH_VERSION,
    DKW_MAGIC,
    DKWP_MAGIC,
    apply_dkwp_patch,
    compile_dkw_tensors,
    export_dkw,
    export_dkwp_delta,
    load_and_verify_dkw,
    reconstruct_compiled_kb_from_dkw,
)
from dynareason.export.quantize_core import (
    CORE_FORMAT_VERSION,
    dequantize_core_tensors,
    export_frozen_core,
    load_and_verify_core,
    quantize_core_params,
)

__all__ = [
    "ARCH_VERSION", "CORE_FORMAT_VERSION", "DKW_MAGIC", "DKWP_MAGIC",
    "quantize_core_params", "dequantize_core_tensors", "export_frozen_core", "load_and_verify_core",
    "compile_dkw_tensors", "export_dkw", "load_and_verify_dkw",
    "export_dkwp_delta", "apply_dkwp_patch", "reconstruct_compiled_kb_from_dkw",
]
