"""L3 Kernel IR for TimelyRT (Section 5.1 & 6 of arXiv:2612.14413).

Represents each fused operator region with fixed tile sizes, wavefront size,
precision, register/LDS budget, and workspace formula. Lowers to HIP C++
(`hipcc --offload-arch=gfx928`) or Triton (`@triton.jit` + AOT `.hsaco`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class KernelRegion:
    """One fused custom kernel region in L3 Kernel IR."""
    kernel_name: str
    fused_ops: Tuple[str, ...]  # e.g., ("residual_add", "rms_norm") or ("qk_norm", "rope", "kv_store")
    dtype: str = "bf16"
    tile_m: int = 128
    tile_n: int = 128
    tile_k: int = 64
    block_size: int = 256  # multiple of wavefront_size=64 on K500SM
    wavefront_size: int = 64
    estimated_vgprs: int = 48
    estimated_lds_bytes: int = 8192
    workspace_bytes_formula: str = "0"
    attrs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class L3KernelIR:
    """Collection of all fused kernel regions for a compiled TimelyRT engine."""
    module_name: str
    target_arch: str = "gfx928"
    wavefront_size: int = 64
    regions: List[KernelRegion] = field(default_factory=list)
    merged_gemms: List[Dict[str, Any]] = field(default_factory=list)  # e.g. QKV, GateUp
    unfused_launch_count: int = 0
    fused_launch_count: int = 0
