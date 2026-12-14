"""Backend `describe()` resource callbacks (Section 5.1 & 6).

Returns kernel tile dimensions, wavefront size, workspace formulas, and register/LDS
estimates WITHOUT compiling GPU binaries, enabling fast L2 co-planning and cost-model
search in milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class KernelDescriptor:
    op_kind: str
    tile_m: int
    tile_n: int
    tile_k: int
    block_size: int
    wavefront_size: int
    estimated_vgprs: int
    estimated_lds_bytes: int
    workspace_bytes: int


def describe_k500sm_kernel(
    op_kind: str,
    *,
    hidden_size: int = 4096,
    num_heads: int = 32,
    head_dim: int = 128,
    max_tokens: int = 2048,
    wavefront_size: int = 64,
) -> KernelDescriptor:
    """Query K500SM (`gfx928`, 120 CUs, wavefront=64, 64KiB LDS) kernel characteristics."""
    if op_kind in ("gemm", "qkv_proj", "o_proj", "gate_up_proj", "down_proj", "lm_head"):
        # hipBLAS / hipBLASLt MFMA 16x16x16 BF16 tiles on gfx928 prefer 128x128x64 tiles
        # Workspace bounded to 32 MiB (shared across all GEMM calls in L2!)
        return KernelDescriptor(
            op_kind=op_kind,
            tile_m=128,
            tile_n=128,
            tile_k=64,
            block_size=256,
            wavefront_size=wavefront_size,
            estimated_vgprs=128,
            estimated_lds_bytes=32768,
            workspace_bytes=32 * 1024 * 1024,
        )
    if op_kind in ("attn", "paged_attn"):
        # Flash/Paged attention with split-KV workspace bounded by max_tokens * num_heads * head_dim * 4
        ws = max_tokens * num_heads * head_dim * 4
        return KernelDescriptor(
            op_kind=op_kind,
            tile_m=64,
            tile_n=64,
            tile_k=head_dim,
            block_size=256,
            wavefront_size=wavefront_size,
            estimated_vgprs=96,
            estimated_lds_bytes=32768,
            workspace_bytes=min(ws, 64 * 1024 * 1024),
        )
    if op_kind in ("gated_delta_net", "linear_attn"):
        return KernelDescriptor(
            op_kind=op_kind,
            tile_m=64,
            tile_n=64,
            tile_k=64,
            block_size=256,
            wavefront_size=wavefront_size,
            estimated_vgprs=80,
            estimated_lds_bytes=16384,
            workspace_bytes=16 * 1024 * 1024,
        )
    if op_kind in ("moe_grouped_gemm", "moe_ffn"):
        return KernelDescriptor(
            op_kind=op_kind,
            tile_m=128,
            tile_n=128,
            tile_k=64,
            block_size=256,
            wavefront_size=wavefront_size,
            estimated_vgprs=128,
            estimated_lds_bytes=32768,
            workspace_bytes=48 * 1024 * 1024,
        )
    # Fused memory-bound kernels (RMSNorm, ResidualAdd, QK-Norm, RoPE, SiLU*Mul, KVStore, Argmax)
    blk = 256 if hidden_size <= 8192 else 512
    return KernelDescriptor(
        op_kind=op_kind,
        tile_m=64,
        tile_n=64,
        tile_k=64,
        block_size=blk,
        wavefront_size=wavefront_size,
        estimated_vgprs=40,
        estimated_lds_bytes=4096,
        workspace_bytes=0,
    )


def describe_backend(arch: str, model_cfg: Dict[str, int]) -> Dict[str, KernelDescriptor]:
    """Return full descriptor table for a target architecture without compiling binaries."""
    wf = 64 if arch.startswith("gfx") else 32
    D = int(model_cfg.get("D", model_cfg.get("hidden_size", 4096)))
    Hq = int(model_cfg.get("Hq", model_cfg.get("num_attention_heads", 32)))
    Dh = int(model_cfg.get("Dh", model_cfg.get("head_dim", 128)))
    max_toks = int(model_cfg.get("max_batched_tokens", 2048))
    return {
        k: describe_k500sm_kernel(k, hidden_size=D, num_heads=Hq, head_dim=Dh, max_tokens=max_toks, wavefront_size=wf)
        for k in ("gemm", "attn", "gated_delta_net", "moe_grouped_gemm", "mem_fused")
    }
