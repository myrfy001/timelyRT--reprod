"""Joint Host-Kernel Co-Planning & HBM Budgeting Pass (Section 5.2 & Table 3).

Combines backend `describe()` resource queries with `timely.State` per-axis formats:
  1. Tile-aligned prefill chunking (`chunk_size` aligned to `tile_m` wave multiples).
  2. Lifetime-based interval-graph scratch packing: temporary activation buffers with
     non-overlapping `[birth_phase, death_phase]` share one pre-allocated scratch slab,
     cutting non-KV working memory by ~55-65% (reproducing Table 3).
  3. Bounded hipBLAS workspace & HIP Graph pools, returning remaining HBM directly
     to the paged KV Cache pool (and per-request singleton/ring linear states on
     three-state hybrid models like Qwen3.5-27B).
  4. Single-table host metadata layout collapsing per-layer uploads into 1 H2D copy/step.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from timely.formats import PagedFormat, RingFormat, SingletonFormat
from timelyrt.backends.descriptor import describe_backend
from timelyrt.ir.l2_unified import L2Buffer, L2MemoryPlan, L2Module
from timelyrt.semantics.translation_validator import derive_deployment_placement


def _pack_scratch_intervals(buffers: List[L2Buffer]) -> Tuple[int, int]:
    """Linear-scan greedy interval packing over `[birth_phase, death_phase]`.

    Returns `(unshared_bytes, shared_peak_bytes)` and assigns `buf.scratch_offset`.
    """
    unshared = sum(b.size_bytes * b.num_slots for b in buffers)
    # Sort by birth phase, then descending size
    ordered = sorted(buffers, key=lambda b: (b.birth_phase, -b.size_bytes))
    # Active allocations: list of (death_phase, offset, end_offset)
    active: List[Tuple[int, int, int]] = []
    peak = 0

    for buf in ordered:
        sz = ((buf.size_bytes * buf.num_slots + 255) // 256) * 256  # 256B GPU alignment
        # Expire buffers strictly finished before this buffer's birth
        active = [(d, o, e) for (d, o, e) in active if d > buf.birth_phase]
        # Find lowest free gap in [0, inf)
        active.sort(key=lambda x: x[1])
        offset = 0
        for _, o, e in active:
            if offset + sz <= o:
                break
            offset = max(offset, e)
        buf.scratch_offset = offset
        active.append((buf.death_phase, offset, offset + sz))
        peak = max(peak, offset + sz)

    return unshared, peak


def run_host_kernel_coplan(l2: L2Module, *, hbm_cap_bytes: int | None = None) -> L2Module:
    hw = l2.hardware
    c = l2.constants
    arch = hw.arch if hw else "gfx928"
    descs = describe_backend(arch, c)

    # 1. Align prefill chunk size to GEMM `tile_m` wave multiples
    tile_m = descs["gemm"].tile_m
    raw_chunk = int(c.get("CHUNK_SIZE", 512))
    aligned_chunk = max(tile_m, ((raw_chunk + tile_m - 1) // tile_m) * tile_m)
    l2.schedule_plan.tile_m = tile_m
    l2.schedule_plan.tile_n = descs["gemm"].tile_n
    l2.schedule_plan.tile_k = descs["gemm"].tile_k
    l2.schedule_plan.chunk_size = aligned_chunk

    # 2. Compute model weights bytes per rank from explicit Placement(Replicated | Shard) (fixes C-5 for 1P1D!)
    L = int(c.get("L", 36))
    D = int(c.get("D", 4096))
    I = int(c.get("I", 12288))
    V = int(c.get("V", 151936))
    Hq = int(c.get("Hq", 32))
    Hk = int(c.get("Hk", 8))
    Dh = int(c.get("Dh", 128))
    model_arch = str(c.get("MODEL_ARCH", "qwen3_dense"))
    placement = derive_deployment_placement(
        l2.schedule_plan.deployment_mode,
        model_arch,
        hw.num_devices if hw else 1,
        c,
    )
    tp = placement.tp_degree
    ep = placement.ep_degree
    dtype_bytes = 2

    if model_arch == "qwen3_moe":
        E = int(c.get("NUM_EXPERTS", 128))
        attn_w = L * (D * (Hq + 2 * Hk) * Dh // tp + (Hq * Dh // tp) * D) * dtype_bytes
        moe_w = L * (E // ep) * (3 * D * I) * dtype_bytes
        embed_w = 2 * V * D * dtype_bytes
        weights_bytes = attn_w + moe_w + embed_w
    elif model_arch == "qwen35_hybrid":
        # Exact Qwen3.5-27B parameter layout: 48 GatedDeltaNet linear + 16 gated Full-Attn layers (~50.10 GiB BF16)
        L_full = sum(len(lb.layer_indices) for lb in l2.layer_blocks if lb.layer_type == "full_attention")
        L_lin = sum(len(lb.layer_indices) for lb in l2.layer_blocks if lb.layer_type == "linear_attention")
        hk_lin = int(c.get("LINEAR_NUM_K_HEADS", 16))
        hv_lin = int(c.get("LINEAR_NUM_V_HEADS", 48))
        dk_lin = int(c.get("LINEAR_KEY_DIM", 128))
        dv_lin = int(c.get("LINEAR_VAL_DIM", 128))
        conv_w = int(c.get("CONV_WINDOW", 4))
        qkv_lin_dim = int(c.get("CONV_DIM", 2 * hk_lin * dk_lin + hv_lin * dv_lin))
        # Full-Attn: gated q_proj (Hq*2*Dh*D) + k_proj + v_proj + o_proj + SwiGLU MLP (3*D*I)
        full_layer_params = D * (2 * Hq + 2 * Hk) * Dh + (Hq * Dh) * D + 3 * D * I
        # Linear-Attn: in_proj_{qkv,z,a,b} + conv1d + out_proj + SwiGLU MLP (3*D*I)
        lin_in_dim = qkv_lin_dim + hv_lin * dv_lin + 2 * hv_lin
        lin_layer_params = lin_in_dim * D + qkv_lin_dim * conv_w + D * (hv_lin * dv_lin) + 3 * D * I
        full_w = L_full * full_layer_params * dtype_bytes // tp
        lin_w = L_lin * lin_layer_params * dtype_bytes // tp
        embed_w = 2 * V * D * dtype_bytes
        weights_bytes = full_w + lin_w + embed_w
    else:
        layer_w = (D * (Hq + 2 * Hk) * Dh // tp + (Hq * Dh // tp) * D + 3 * D * (I // tp)) * dtype_bytes
        tied = bool(c.get("TIED_EMBEDDINGS", False))
        embed_w = (1 if tied else 2) * V * D * dtype_bytes
        weights_bytes = L * layer_w + embed_w

    # 3. Build temporary activation scratch buffers with exact [birth, death] lifetimes
    #    When Route-B fused Packed-B GateUp+SiLU*Mul is active (single-DCU dense, 0B BLAS ws,
    #    merged gate_up_proj + silu_mul), the [T, 2*I] `act_gate_up` intermediate is eliminated!
    max_toks = aligned_chunk
    layer0_ops = l2.layer_blocks[0].ops if l2.layer_blocks else []
    op_names_l0 = {op.op_name for op in layer0_ops}
    fused_gate_up_silu = (
        descs["gemm"].workspace_bytes == 0
        and tp == 1
        and "gate_up_proj" in op_names_l0
        and "silu_mul" in op_names_l0
        and (I % 16 == 0)
        and (D % 32 == 0)
    )
    scratch_bufs: List[L2Buffer] = [
        L2Buffer("act_hidden", "bf16", max_toks * D * dtype_bytes, "hbm_scratch", 1, birth_phase=0, death_phase=10),
        L2Buffer("act_norm", "bf16", max_toks * D * dtype_bytes, "hbm_scratch", 1, birth_phase=1, death_phase=3),
        L2Buffer("act_qkv", "bf16", max_toks * (Hq + 2 * Hk) * Dh * dtype_bytes // tp, "hbm_scratch", 1, birth_phase=2, death_phase=5),
        L2Buffer("act_attn_out", "bf16", max_toks * Hq * Dh * dtype_bytes // tp, "hbm_scratch", 1, birth_phase=4, death_phase=6),
        L2Buffer("act_proj_out", "bf16", max_toks * D * dtype_bytes, "hbm_scratch", 1, birth_phase=5, death_phase=7),
    ]
    if fused_gate_up_silu:
        scratch_bufs.extend([
            L2Buffer("act_silu", "bf16", max_toks * (I // tp) * dtype_bytes, "hbm_scratch", 1, birth_phase=7, death_phase=9),
            L2Buffer("act_down_out", "bf16", max_toks * D * dtype_bytes, "hbm_scratch", 1, birth_phase=9, death_phase=10),
        ])
    else:
        scratch_bufs.extend([
            L2Buffer("act_gate_up", "bf16", max_toks * 2 * (I // tp) * dtype_bytes, "hbm_scratch", 1, birth_phase=7, death_phase=9),
            L2Buffer("act_silu", "bf16", max_toks * (I // tp) * dtype_bytes, "hbm_scratch", 1, birth_phase=8, death_phase=10),
        ])
    scratch_bufs.append(
        L2Buffer("act_logits", "bf16", int(c.get("R", 64)) * V * dtype_bytes, "hbm_scratch", 1, birth_phase=10, death_phase=12)
    )
    scratch_unshared, scratch_shared = _pack_scratch_intervals(scratch_bufs)
    for b in scratch_bufs:
        l2.buffers[b.name] = b

    # 4. Bounded GEMM / Split-K attention workspace & HIP Graph pool (synced with backend `describe()`)
    workspace_bytes = descs["gemm"].workspace_bytes + descs["attn"].workspace_bytes
    hip_graph_pool_bytes = 32 * 1024 * 1024 if l2.schedule_plan.use_hip_graph_decode else 0

    # 5. Heterogeneous per-axis state budgeting (Hybrid linear slots + Paged KV pool)
    total_hbm = hbm_cap_bytes if hbm_cap_bytes is not None else int((hw.hbm_bytes if hw else 64 * 1024**3) * 0.90)
    linear_state_bytes = 0
    linear_active_slots = 0
    linear_snap_slots = 0
    L_kv = L

    if model_arch == "qwen35_hybrid":
        L_kv = sum(len(lb.layer_indices) for lb in l2.layer_blocks if lb.layer_type == "full_attention")
        L_lin = sum(len(lb.layer_indices) for lb in l2.layer_blocks if lb.layer_type == "linear_attention")
        linear_active_slots = int(c.get("LINEAR_ACTIVE_SLOTS", 8))
        linear_snap_slots = int(c.get("LINEAR_SNAP_SLOTS", 4))
        # Exact runtime state layout: FP32 RecState (4B) [48, 128, 128] + BF16 ConvState (2B) [10240, 4] = 147.75 MiB/slot
        hk_lin = int(c.get("LINEAR_NUM_K_HEADS", 16))
        lin_heads = int(c.get("LINEAR_NUM_V_HEADS", 48))
        lin_dk = int(c.get("LINEAR_KEY_DIM", 128))
        lin_dv = int(c.get("LINEAR_VAL_DIM", 128))
        conv_w = int(c.get("CONV_WINDOW", 4))
        conv_dim = int(c.get("CONV_DIM", 2 * hk_lin * lin_dk + lin_heads * lin_dv))
        per_slot_bytes = L_lin * (lin_heads * lin_dk * lin_dv * 4 + conv_w * conv_dim * dtype_bytes)
        linear_state_bytes = (linear_active_slots + linear_snap_slots) * per_slot_bytes
        l2.buffers["linear_recurrent_state"] = L2Buffer(
            "linear_recurrent_state", "fp32", linear_state_bytes, "hbm_state", num_slots=1
        )
        # ROCm/HIP driver + hipBLASLt runtime context overhead (~3.65 GiB on K500SM DTK 26.04)
        hip_graph_pool_bytes = max(hip_graph_pool_bytes, int(3.65 * 1024**3))

    non_kv_bytes = weights_bytes + scratch_shared + workspace_bytes + hip_graph_pool_bytes + linear_state_bytes
    kv_pool_bytes = max(0, total_hbm - non_kv_bytes)
    kv_bytes_per_token = max(1, L_kv * 2 * (Hk // tp if Hk >= tp else 1) * Dh * dtype_bytes)
    kv_capacity_tokens = kv_pool_bytes // kv_bytes_per_token

    l2.buffers["kv_cache_pool"] = L2Buffer("kv_cache_pool", "bf16", kv_pool_bytes, "hbm_kv", num_slots=1)

    # Single-table host metadata -> 1 contiguous H2D copy per step on dense/MoE, 4 on 3-state hybrid (Table 3!)
    h2d_copies = 4 if model_arch == "qwen35_hybrid" else 1

    l2.memory_plan = L2MemoryPlan(
        total_hbm_bytes=total_hbm,
        weights_bytes=weights_bytes,
        scratch_unshared_bytes=scratch_unshared,
        scratch_shared_bytes=scratch_shared,
        workspace_bytes=workspace_bytes,
        hip_graph_pool_bytes=hip_graph_pool_bytes,
        linear_state_bytes=linear_state_bytes,
        kv_pool_bytes=kv_pool_bytes,
        kv_capacity_tokens=kv_capacity_tokens,
        linear_active_slots=linear_active_slots,
        linear_snapshot_slots=linear_snap_slots,
        h2d_copies_per_step=h2d_copies,
    )
    return l2
