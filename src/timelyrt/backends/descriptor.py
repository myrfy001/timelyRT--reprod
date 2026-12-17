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
    use_packed_mmac: bool = True,
) -> KernelDescriptor:
    """Query K500SM (`gfx928`, 120 CUs, wavefront=64, 64KiB LDS) kernel characteristics.

    Under Route-B standalone Packed-B MMAC (`use_packed_mmac=True`), GEMM kernels execute
    with 0 bytes of external BLAS workspace, while Split-K FlashDecoding reserves an exact
    static partial buffer (`256 * num_heads * (head_dim + 2) * 4` bytes when `head_dim==128`).
    """
    if op_kind in ("gemm", "qkv_proj", "o_proj", "gate_up_proj", "down_proj", "lm_head"):
        # Route-B XOR-swizzled double-buffered 128x128x32 MMAC (32 KiB LDS = 2 WG/CU) -> 0 B BLAS workspace!
        return KernelDescriptor(
            op_kind=op_kind,
            tile_m=128,
            tile_n=128,
            tile_k=32 if use_packed_mmac else 64,
            block_size=256,
            wavefront_size=wavefront_size,
            estimated_vgprs=128,
            estimated_lds_bytes=32768,
            workspace_bytes=0 if use_packed_mmac else 32 * 1024 * 1024,
        )
    if op_kind in ("attn", "paged_attn"):
        # Route-B GQA-shared FlashPrefill (zero global score scratch) + Split-K FlashDecoding static partials
        if use_packed_mmac:
            ws = (256 * num_heads * (head_dim + 2) * 4) if head_dim == 128 else 0
        else:
            ws = min(max_tokens * num_heads * head_dim * 4, 64 * 1024 * 1024)
        return KernelDescriptor(
            op_kind=op_kind,
            tile_m=64,
            tile_n=32 if use_packed_mmac else 64,
            tile_k=head_dim,
            block_size=256,
            wavefront_size=wavefront_size,
            estimated_vgprs=96,
            estimated_lds_bytes=32768,
            workspace_bytes=ws,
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
    I = int(model_cfg.get("I", model_cfg.get("intermediate_size", 12288)))
    Hq = int(model_cfg.get("Hq", model_cfg.get("num_attention_heads", 32)))
    Hk = int(model_cfg.get("Hk", model_cfg.get("num_key_value_heads", 8)))
    Dh = int(model_cfg.get("Dh", model_cfg.get("head_dim", 128)))
    V = int(model_cfg.get("V", model_cfg.get("vocab_size", 151936)))
    max_toks = int(model_cfg.get("max_batched_tokens", 2048))
    model_arch = str(model_cfg.get("MODEL_ARCH", "qwen3_dense"))
    tp = int(model_cfg.get("TP", 1))
    use_packed_mmac = (
        arch.startswith("gfx")
        and model_arch == "qwen3_dense"
        and tp == 1
        and (D % 32 == 0)
        and (I % 32 == 0)
        and ((Hq * Dh) % 32 == 0)
        and ((Hk * Dh) % 16 == 0)
        and (V % 16 == 0)
    )
    return {
        k: describe_k500sm_kernel(
            k,
            hidden_size=D,
            num_heads=Hq,
            head_dim=Dh,
            max_tokens=max_toks,
            wavefront_size=wf,
            use_packed_mmac=use_packed_mmac,
        )
        for k in ("gemm", "attn", "gated_delta_net", "moe_grouped_gemm", "mem_fused")
    }
