"""Hardware-Guided Analytical Cost Model & Schedule Search (Section 5.3 & Fig. 14b).

Evaluates candidate plans (NB=1 vs NB=2, II, CU-mask partition ratio, tile_m,
chunk size, LEAD=0/1, PD granularity G) WITHOUT compiling GPU binaries, using
backend `describe()` descriptors and `@timely.hardware` compute, HBM, link-BW,
and contention rules.

Key decisions produced:
  1. Optimal static execution plan (single-batch NB=1 vs dual-path NB=1/NB=2).
  2. Optimal CU-mask partition fraction `(f_comp, f_comm)` when `sm` rule is `"partition"`.
  3. Exact host token-count crossover threshold `nb_switch_tokens` where NB=2
     outperforms NB=1 (e.g., on PCIe K500SM: small decode batches stay on NB=1
     avoiding 2x weight reads; large batches switch to staggered NB=2 hiding AllReduce!).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from timelyrt.ir.l1_domain import L1Hardware
from timelyrt.ir.l2_unified import L2Module


@dataclass(frozen=True)
class ScheduleCandidate:
    nb: int  # 1 or 2
    ii: int  # 1 or 2
    comm_cu_frac: float  # fraction of CUs reserved for comm stream (0.0 .. 0.25)
    chunk_size: int  # 256, 512, 1024, 2048
    lead: int  # 0 or 1
    tile_m: int = 128


@dataclass
class PlanEvaluation:
    candidate: ScheduleCandidate
    step_time_ms: float
    compute_ms: float
    memory_ms: float
    comm_ms: float
    exposed_comm_ms: float
    wave_efficiency: float
    throughput_tok_s: float


def _wave_efficiency(tokens: int, tile_m: int, num_cus: int) -> float:
    """Estimate GPU thread-block wave efficiency from tile_m alignment (Section 5.2 & 7.4).

    Partial trailing waves when `ceil(tokens / tile_m)` leaves CUs idle lower effective TFLOPS.
    """
    m_tiles = max(1, math.ceil(tokens / tile_m))
    # Assume typical N-dimension produces ~32 tiles (e.g. 4096 / 128)
    total_blocks = m_tiles * 32
    waves = math.ceil(total_blocks / max(num_cus, 1))
    util = total_blocks / (waves * max(num_cus, 1))
    # Also penalize unaligned token count within the last M-tile
    m_fill = tokens / (m_tiles * tile_m)
    return max(0.35, min(1.0, util * (0.75 + 0.25 * m_fill)))


def estimate_step_time(
    hw: L1Hardware,
    model_cfg: Dict[str, float],
    tokens: int,
    cand: ScheduleCandidate,
    *,
    is_moe: bool = False,
    use_reduce_scatter: bool = False,
) -> PlanEvaluation:
    """Analytical step-time model for a multi-layer LLM forward pass on target hardware."""
    L = int(model_cfg.get("L", 36))
    D = int(model_cfg.get("D", 4096))
    I = int(model_cfg.get("I", 12288))
    Hq = int(model_cfg.get("Hq", 32))
    Hk = int(model_cfg.get("Hk", 8))
    Dh = int(model_cfg.get("Dh", 128))
    tp = max(1, int(model_cfg.get("TP", hw.num_devices if hw.num_devices > 1 and not is_moe else 1)))
    ep = max(1, int(model_cfg.get("EP", hw.num_devices if hw.num_devices > 1 and is_moe else 1)))
    top_k = int(model_cfg.get("TOP_K", 8)) if is_moe else 1
    num_experts = int(model_cfg.get("NUM_EXPERTS", 128)) if is_moe else 1
    dtype_bytes = 2  # BF16

    # Per-layer weight bytes per rank (QKV + O + FFN)
    qkv_params = D * (Hq + 2 * Hk) * Dh // tp
    o_params = (Hq * Dh // tp) * D
    if is_moe:
        # Active expert weights touched depends on batch tokens (up to all local experts)
        expected_active_experts = min(num_experts / ep, max(1.0, tokens * top_k / ep))
        ffn_params = int(expected_active_experts * 3 * D * I)
        ffn_flops_per_tok = 2 * top_k * 3 * D * I
    else:
        ffn_params = 3 * D * (I // tp)
        ffn_flops_per_tok = 2 * 3 * D * (I // tp)

    layer_weight_bytes = (qkv_params + o_params + ffn_params) * dtype_bytes
    layer_flops_per_tok = 2 * (qkv_params + o_params) + ffn_flops_per_tok

    # Effective hardware compute & bandwidth (calibrated against K500SM microbenchmarks)
    eff_tflops = hw.bf16_tflops * float(hw.attrs.get("gemm_efficiency", 0.49))
    eff_hbm_gbps = hw.hbm_bw_gbps * float(hw.attrs.get("hbm_efficiency", 0.83))
    # Per-layer fixed hipBLAS GEMM launch + small-M underutilization floor (calibrated: ~0.68ms/layer at M<=32 on K500SM TP=2)
    per_gemm_floor_ms = float(hw.attrs.get("gemm_floor_ms", 0.14))

    # Effective communication per layer (2 AllReduces per TP layer, or 2 AllToAlls per EP layer)
    if tp > 1 or ep > 1:
        p = tp if tp > 1 else ep
        ring_factor = 2.0 * (p - 1) / p
        if use_reduce_scatter:
            ring_factor *= 0.5
        comm_bytes_per_layer = 2 * tokens * D * dtype_bytes * ring_factor
        if is_moe and ep > 1:
            comm_bytes_per_layer = 2 * tokens * top_k * D * dtype_bytes * ((ep - 1) / ep)
        # Alpha-beta collective model (2 collectives per layer)
        comm_layer_ms = (
            2 * (hw.link_latency_us / 1000.0)
            + (comm_bytes_per_layer / (hw.link_bw_gbps * 1e9)) * 1000.0
        )
    else:
        comm_layer_ms = 0.0

    # Contention rules from @timely.hardware
    sm_policy = hw.contention_policy("sm", "compute", "comm")
    bw_policy = hw.contention_policy("hbm_bw", "compute", "comm")

    if cand.nb == 1:
        wave_eff = _wave_efficiency(tokens, cand.tile_m, hw.num_cus)
        comp_layer_ms = ((tokens * layer_flops_per_tok) / (eff_tflops * 1e12 * wave_eff)) * 1000.0
        mem_layer_ms = max((layer_weight_bytes / (eff_hbm_gbps * 1e9)) * 1000.0, 4.0 * per_gemm_floor_ms)
        exec_layer_ms = max(comp_layer_ms, mem_layer_ms) + 0.15 * min(comp_layer_ms, mem_layer_ms)
        total_layer_ms = exec_layer_ms + comm_layer_ms
        exposed_comm = comm_layer_ms
    else:
        # NB=2 microbatching: splits tokens in half -> reads weights TWICE (2x mem_layer_ms!)
        # Overlaps mb0 comm with mb1 compute!
        mb_tokens = max(1, tokens // 2)
        if sm_policy == "partition" and cand.comm_cu_frac > 0.0:
            comp_cu_frac = max(0.5, 1.0 - cand.comm_cu_frac)
            contention_penalty = 1.0
        else:
            comp_cu_frac = 1.0
            contention_penalty = 1.15 if comm_layer_ms > 0 else 1.0

        bw_penalty = 1.05 if (bw_policy == "shared" and comm_layer_ms > 0) else 1.0
        wave_eff = _wave_efficiency(mb_tokens, cand.tile_m, int(hw.num_cus * comp_cu_frac))

        mb_comp_ms = (
            (mb_tokens * layer_flops_per_tok)
            / (eff_tflops * 1e12 * comp_cu_frac * wave_eff)
        ) * 1000.0
        mb_mem_ms = max((layer_weight_bytes / (eff_hbm_gbps * 1e9)) * 1000.0, 4.0 * per_gemm_floor_ms) * bw_penalty
        mb_exec_ms = (max(mb_comp_ms, mb_mem_ms) + 0.15 * min(mb_comp_ms, mb_mem_ms)) * contention_penalty

        # Comm time per microbatch (half volume, same alpha latency -> 2x alpha!)
        if tp > 1 or ep > 1:
            p = tp if tp > 1 else ep
            ring_factor = 2.0 * (p - 1) / p * (0.5 if use_reduce_scatter else 1.0)
            mb_comm_bytes = 2 * mb_tokens * D * dtype_bytes * ring_factor
            if is_moe and ep > 1:
                mb_comm_bytes = 2 * mb_tokens * top_k * D * dtype_bytes * ((ep - 1) / ep)
            # Effective comm bandwidth scales with comm CUs if partitioned (saturates around 8-12 CUs)
            comm_bw_scale = 1.0 if cand.comm_cu_frac == 0.0 else min(1.0, (cand.comm_cu_frac * hw.num_cus) / 8.0)
            mb_comm_ms = (
                2 * (hw.link_latency_us / 1000.0)
                + (mb_comm_bytes / (hw.link_bw_gbps * comm_bw_scale * 1e9)) * 1000.0
            )
        else:
            mb_comm_ms = 0.0

        # Staggered 2-microbatch steady-state pipeline per layer:
        # 2 microbatches execute across 2 overlapped stages -> total ~ 2 * max(mb_exec, mb_comm) + pipeline_fill_overhead
        # (Exact overlap hides min(mb_exec, mb_comm) per microbatch, leaving 1 half-stage tail on the very first/last half)
        comp_layer_ms = 2.0 * mb_comp_ms
        mem_layer_ms = 2.0 * mb_mem_ms
        overlapped_body = 2.0 * max(mb_exec_ms, mb_comm_ms)
        # Small event-sync overhead per layer (~4 us)
        sync_overhead_ms = 0.004
        total_layer_ms = overlapped_body + sync_overhead_ms
        exposed_comm = max(0.0, total_layer_ms - 2.0 * mb_exec_ms)

    # Host bubble penalty: LEAD=0 adds ~80us host stall per step; LEAD=1 holds bubble to ~3-10us
    host_bubble_ms = 0.080 if cand.lead == 0 else 0.005
    step_ms = L * total_layer_ms + host_bubble_ms
    tput = tokens / (step_ms / 1000.0) if step_ms > 0 else 0.0

    return PlanEvaluation(
        candidate=cand,
        step_time_ms=step_ms,
        compute_ms=L * comp_layer_ms,
        memory_ms=L * mem_layer_ms,
        comm_ms=L * comm_layer_ms,
        exposed_comm_ms=L * exposed_comm,
        wave_efficiency=wave_eff,
        throughput_tok_s=tput,
    )


def run_cost_model_and_search(l2: L2Module) -> L2Module:
    """Select optimal execution plan, CU partition ratio, and NB=1/NB=2 switching threshold."""
    hw = l2.hardware
    if hw is None:
        return l2

    is_moe = any(lb.layer_type == "moe" for lb in l2.layer_blocks)
    sp = l2.schedule_plan
    c = l2.constants

    # Single-device deployment always uses full-CU NB=1
    if hw.num_devices <= 1:
        sp.nb_small = 1
        sp.nb_large = 1
        sp.nb_switch_tokens = 1 << 30
        sp.compute_cu_fraction = 1.0
        sp.comm_cu_fraction = 0.0
        ev1 = estimate_step_time(hw, c, 256, ScheduleCandidate(nb=1, ii=1, comm_cu_frac=0.0, chunk_size=sp.chunk_size, lead=sp.lead, tile_m=sp.tile_m), is_moe=is_moe)
        sp.estimated_step_ms_nb1 = round(ev1.step_time_ms, 3)
        sp.estimated_step_ms_nb2 = round(ev1.step_time_ms, 3)
        return l2

    # Multi-device deployment: sweep CU-mask fractions & token counts to find crossover!
    sm_policy = hw.contention_policy("sm", "compute", "comm")
    cu_fracs = [0.067, 0.10, 0.125, 0.167] if (sm_policy == "partition" and hw.cu_mask_supported) else [0.0]

    # Find best comm_cu_frac at large batch (1024 tokens)
    best_nb2_frac = 0.0
    best_nb2_ms_large = float("inf")
    for cf in cu_fracs:
        ev = estimate_step_time(
            hw, c, 1024,
            ScheduleCandidate(nb=2, ii=1, comm_cu_frac=cf, chunk_size=sp.chunk_size, lead=sp.lead, tile_m=sp.tile_m),
            is_moe=is_moe, use_reduce_scatter=sp.use_reduce_scatter,
        )
        if ev.step_time_ms < best_nb2_ms_large:
            best_nb2_ms_large = ev.step_time_ms
            best_nb2_frac = cf

    ev_nb1_large = estimate_step_time(
        hw, c, 1024,
        ScheduleCandidate(nb=1, ii=1, comm_cu_frac=0.0, chunk_size=sp.chunk_size, lead=sp.lead, tile_m=sp.tile_m),
        is_moe=is_moe, use_reduce_scatter=sp.use_reduce_scatter,
    )

    sp.estimated_step_ms_nb1 = round(ev_nb1_large.step_time_ms, 3)
    sp.estimated_step_ms_nb2 = round(best_nb2_ms_large, 3)

    if best_nb2_ms_large < ev_nb1_large.step_time_ms * 0.99:
        # NB=2 wins at large batches! Find exact crossover token count (aligned to 64 tokens)
        crossover = 1024
        for toks in (32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048):
            e1 = estimate_step_time(hw, c, toks, ScheduleCandidate(1, 1, 0.0, sp.chunk_size, sp.lead, sp.tile_m), is_moe=is_moe, use_reduce_scatter=sp.use_reduce_scatter)
            e2 = estimate_step_time(hw, c, toks, ScheduleCandidate(2, 1, best_nb2_frac, sp.chunk_size, sp.lead, sp.tile_m), is_moe=is_moe, use_reduce_scatter=sp.use_reduce_scatter)
            if e2.step_time_ms < e1.step_time_ms:
                crossover = toks
                break
        sp.nb_small = 1
        sp.nb_large = 2
        sp.nb_switch_tokens = crossover
        sp.comm_cu_fraction = best_nb2_frac
        sp.compute_cu_fraction = round(1.0 - best_nb2_frac, 4)
    else:
        # Fast link (e.g. NVLink) where reserving CUs/SMs slows GEMMs more than overlap saves -> pure NB=1!
        sp.nb_small = 1
        sp.nb_large = 1
        sp.nb_switch_tokens = 1 << 30
        sp.compute_cu_fraction = 1.0
        sp.comm_cu_fraction = 0.0

    return l2


def rank_schedule_space(
    hw: L1Hardware,
    model_cfg: Dict[str, float],
    candidates: Sequence[ScheduleCandidate],
    tokens: int = 1024,
    is_moe: bool = False,
) -> Tuple[List[PlanEvaluation], float]:
    """Rank a list of valid schedule candidates analytically (reproducing Section 7.5)."""
    t0 = time.perf_counter()
    evals = [estimate_step_time(hw, model_cfg, tokens, cand, is_moe=is_moe) for cand in candidates]
    evals.sort(key=lambda e: e.step_time_ms)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return evals, elapsed_ms
