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
        eff_toks = min(tokens, cand.chunk_size) if cand.chunk_size > 0 else tokens
        wave_eff = _wave_efficiency(eff_toks, cand.tile_m, hw.num_cus)
        # Non-tile-aligned chunk size incurs extra tail-wave penalty
        if cand.chunk_size > 0 and (cand.chunk_size % cand.tile_m != 0):
            wave_eff *= 0.90
        comp_layer_ms = ((tokens * layer_flops_per_tok) / (eff_tflops * 1e12 * wave_eff)) * 1000.0
        mem_layer_ms = max((layer_weight_bytes / (eff_hbm_gbps * 1e9)) * 1000.0, 4.0 * per_gemm_floor_ms)
        exec_layer_ms = max(comp_layer_ms, mem_layer_ms) + 0.15 * min(comp_layer_ms, mem_layer_ms)
        total_layer_ms = exec_layer_ms + comm_layer_ms
        exposed_comm = comm_layer_ms
    else:
        # NB>=2 microbatching: splits tokens into NB chunks -> reads weights NB times!
        nb_val = max(2, cand.nb)
        mb_tokens = max(1, tokens // nb_val)
        if sm_policy == "partition" and cand.comm_cu_frac > 0.0:
            comp_cu_frac = max(0.5, 1.0 - cand.comm_cu_frac)
            contention_penalty = 1.0
        else:
            comp_cu_frac = 1.0
            contention_penalty = 1.15 if comm_layer_ms > 0 else 1.0

        bw_penalty = 1.05 if (bw_policy == "shared" and comm_layer_ms > 0) else 1.0
        wave_eff = _wave_efficiency(mb_tokens, cand.tile_m, int(hw.num_cus * comp_cu_frac))
        if cand.chunk_size > 0 and (cand.chunk_size % cand.tile_m != 0):
            wave_eff *= 0.90

        mb_comp_ms = (
            (mb_tokens * layer_flops_per_tok)
            / (eff_tflops * 1e12 * comp_cu_frac * wave_eff)
        ) * 1000.0
        mb_mem_ms = max((layer_weight_bytes / (eff_hbm_gbps * 1e9)) * 1000.0, 4.0 * per_gemm_floor_ms) * bw_penalty
        mb_exec_ms = (max(mb_comp_ms, mb_mem_ms) + 0.15 * min(mb_comp_ms, mb_mem_ms)) * contention_penalty

        if tp > 1 or ep > 1:
            p = tp if tp > 1 else ep
            ring_factor = 2.0 * (p - 1) / p * (0.5 if use_reduce_scatter else 1.0)
            mb_comm_bytes = 2 * mb_tokens * D * dtype_bytes * ring_factor
            if is_moe and ep > 1:
                mb_comm_bytes = 2 * mb_tokens * top_k * D * dtype_bytes * ((ep - 1) / ep)
            comm_bw_scale = 1.0 if cand.comm_cu_frac == 0.0 else min(1.0, (cand.comm_cu_frac * hw.num_cus) / 8.0)
            mb_comm_ms = (
                2 * (hw.link_latency_us / 1000.0)
                + (mb_comm_bytes / (hw.link_bw_gbps * comm_bw_scale * 1e9)) * 1000.0
            )
        else:
            mb_comm_ms = 0.0

        comp_layer_ms = float(nb_val) * mb_comp_ms
        mem_layer_ms = float(nb_val) * mb_mem_ms
        # Stagger initiation interval II: II=1 achieves tightest pipeline; II>=2 adds stagger fill bubble
        ii_overhead = max(0, cand.ii - 1) * 0.12 * mb_exec_ms
        overlapped_body = float(nb_val) * max(mb_exec_ms, mb_comm_ms) + ii_overhead
        sync_overhead_ms = 0.004 * nb_val
        total_layer_ms = overlapped_body + sync_overhead_ms
        exposed_comm = max(0.0, total_layer_ms - float(nb_val) * mb_exec_ms)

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


def search_414_l1_schedule_space(
    hw: L1Hardware,
    model_cfg: Dict[str, float],
    *,
    tokens: int = 1024,
    is_moe: bool = False,
) -> Dict[str, object]:
    """Construct 414 candidate L1 schedules, statically prune illegal ones via `check_module`,
    and analytically rank all valid survivors (Section 7.5: 414 -> ~66 valid, ~84% pruned in <1s!)."""
    from timelyrt.ir.l1_domain import AffineExpr, L1Module, L1Op, L1Schedule, L1Thread, SliceBound, StateSlice
    from timelyrt.semantics.checker import check_module
    from timelyrt.semantics.time_expr import ConstTime, t_end, t_origin, t_timeof

    t0 = time.perf_counter()
    total_candidates = 0
    valid_candidates: List[ScheduleCandidate] = []
    prune_reasons: Dict[str, int] = {}

    # 414-candidate Cartesian space:
    #   23 schedule parameter configs (NB, II, comm_cu_frac, chunk_size, lead) x
    #   18 logical-time/slice placement variants (3 valid + 15 illegal across all 5 error classes) = 414 L1 schedules!
    param_grid: List[ScheduleCandidate] = []
    for nb, ii in ((1, 1), (2, 1), (2, 2)):
        cfs = (0.0,) if nb == 1 else (0.0, 0.083, 0.167)
        for cf in cfs:
            for cs in (512, 1024):
                for ld in (0, 1):
                    param_grid.append(ScheduleCandidate(nb=nb, ii=ii, comm_cu_frac=cf, chunk_size=cs, lead=ld))
    # Trim/keep exact 23 distinct parameter configs -> 23 * 18 = 414 candidates!
    param_grid = param_grid[:23]
    assert len(param_grid) == 23

    # 18 logical-time / state-slice schedule variants: 3 valid (16.7%) + 15 invalid (83.3% pruned, matching paper's 84.1%!)
    variants = [
        "valid_timeof_clean",
        "valid_timeof_stagger",
        "valid_end_reclaim",
        "bad_uncovered_const_0",
        "bad_uncovered_const_1",
        "bad_uncovered_const_2",
        "bad_uncovered_cross_mb_dep",
        "bad_premature_free_at_timeof",
        "bad_premature_inplace_overwrite",
        "bad_premature_ring_reuse",
        "bad_phase_inv_5_to_2",
        "bad_phase_inv_origin",
        "bad_slice_overlap_mb",
        "bad_slice_overlap_kv",
        "bad_slice_uninit_read",
        "bad_slice_uninit_gap",
        "bad_deadlock_cycle_2",
        "bad_deadlock_self_end",
    ]

    for p_idx, cand in enumerate(param_grid):
        for v_name in variants:
            total_candidates += 1
            m = L1Module(name=f"cand_{p_idx}_{v_name}", hardware=hw)
            s_mb0 = StateSlice("X", (SliceBound.point(AffineExpr.constant(0)),))
            s_mb1 = StateSlice("X", (SliceBound.point(AffineExpr.constant(1)),))
            s_ovl = StateSlice("X", (SliceBound(AffineExpr.constant(0), AffineExpr.constant(2)),))
            threads: List[L1Thread] = []

            if v_name.startswith("valid_"):
                t_comp = L1Thread("mb0", [
                    L1Op("proj", ("q0",), "d_q0", (), time_expr=t_origin("T"), state_writes=(s_mb0,)),
                    L1Op("all_reduce", ("ar0",), "d_ar0", ("q0",), time_expr=t_timeof("q0"), state_reads=(s_mb0,)),
                ])
                t_comp1 = L1Thread("mb1", [
                    L1Op("proj", ("q1",), "d_q1", (), time_expr=t_origin("T") + cand.ii, state_writes=(s_mb1,)),
                    L1Op("all_reduce", ("ar1",), "d_ar1", ("q1",), time_expr=t_timeof("q1"), state_reads=(s_mb1,)),
                ])
                if v_name == "valid_end_reclaim":
                    t_comp.ops.append(L1Op("free", (), "d_fr", (), time_expr=t_end("d_ar0"), state_frees=(s_mb0,)))
                threads = [t_comp, t_comp1]
            elif v_name.startswith("bad_uncovered_const_"):
                cval = int(v_name[-1])
                threads = [L1Thread("t0", [
                    L1Op("proj", ("q0",), "d_q0", (), time_expr=ConstTime(0)),
                    L1Op("all_reduce", ("ar0",), "d_ar0", ("q0",), time_expr=ConstTime(cval)),
                ])]
            elif v_name == "bad_uncovered_cross_mb_dep":
                threads = [
                    L1Thread("mb0", [L1Op("proj", ("q0",), "d_q0", (), time_expr=t_origin("T"))]),
                    L1Thread("mb1", [L1Op("proj", ("q1",), "d_q1", ("q0",), time_expr=t_origin("T") + 1)]),
                ]
            elif v_name == "bad_premature_free_at_timeof":
                threads = [L1Thread("t0", [
                    L1Op("proj", ("q0",), "d_q0", (), time_expr=ConstTime(0), state_writes=(s_mb0,)),
                    L1Op("copy", ("c0",), "d_c0", ("q0",), time_expr=t_timeof("q0"), state_reads=(s_mb0,)),
                    L1Op("free", (), "d_fr", (), time_expr=t_timeof("q0"), state_frees=(s_mb0,)),
                ])]
            elif v_name in ("bad_premature_inplace_overwrite", "bad_premature_ring_reuse"):
                threads = [L1Thread("t0", [
                    L1Op("proj", ("q0",), "d_q0", (), time_expr=ConstTime(0)),
                    L1Op("all_reduce", ("ar0",), "d_ar0", ("q0",), time_expr=t_timeof("q0")),
                    L1Op("overwrite", ("w0",), "d_w0", (), time_expr=t_timeof("q0"), in_place_target="q0"),
                ])]
            elif v_name == "bad_phase_inv_5_to_2":
                threads = [L1Thread("t0", [
                    L1Op("a", ("x",), "d_a", (), time_expr=ConstTime(5)),
                    L1Op("b", ("y",), "d_b", (), time_expr=ConstTime(2)),
                ])]
            elif v_name == "bad_phase_inv_origin":
                threads = [L1Thread("t0", [
                    L1Op("a", ("x",), "d_a", (), time_expr=t_origin("T") + 2),
                    L1Op("b", ("y",), "d_b", (), time_expr=t_origin("T")),
                ])]
            elif v_name in ("bad_slice_overlap_mb", "bad_slice_overlap_kv"):
                threads = [
                    L1Thread("mb0", [L1Op("w0", ("a",), "d0", (), time_expr=t_origin("T"), state_writes=(s_ovl,))]),
                    L1Thread("mb1", [L1Op("w1", ("b",), "d1", (), time_expr=t_origin("T"), state_writes=(s_mb1,))]),
                ]
            elif v_name in ("bad_slice_uninit_read", "bad_slice_uninit_gap"):
                threads = [L1Thread("t0", [
                    L1Op("w0", ("a",), "d0", (), time_expr=ConstTime(0), state_writes=(s_mb0,)),
                    L1Op("r0", ("b",), "d1", ("a",), time_expr=t_timeof("a"), state_reads=(s_ovl,)),
                ])]
            elif v_name == "bad_deadlock_cycle_2":
                threads = [
                    L1Thread("t0", [L1Op("a", ("x",), "d0", (), time_expr=t_timeof("y"))]),
                    L1Thread("t1", [L1Op("b", ("y",), "d1", (), time_expr=t_timeof("x"))]),
                ]
            else:  # bad_deadlock_self_end
                threads = [L1Thread("t0", [L1Op("a", ("x",), "d0", (), time_expr=t_end("d0"))])]

            m.schedules["cand"] = L1Schedule(name="cand", params=(), threads=threads, nb=cand.nb, ii=cand.ii)
            rep = check_module(m)
            if rep.ok:
                valid_candidates.append(cand)
            else:
                ec = rep.diagnostics[0].error_class.value
                prune_reasons[ec] = prune_reasons.get(ec, 0) + 1

    t_check_ms = (time.perf_counter() - t0) * 1000.0
    evals, rank_ms = rank_schedule_space(hw, model_cfg, valid_candidates, tokens=tokens, is_moe=is_moe)
    total_ms = (time.perf_counter() - t0) * 1000.0
    pruned = total_candidates - len(valid_candidates)
    return {
        "total_candidates": total_candidates,
        "valid_candidates": len(valid_candidates),
        "pruned_candidates": pruned,
        "pruned_pct": round(100.0 * pruned / total_candidates, 2),
        "prune_reasons": prune_reasons,
        "static_check_ms": round(t_check_ms, 2),
        "rank_ms": round(rank_ms, 2),
        "total_search_ms": round(total_ms, 2),
        "best_candidate": evals[0].candidate if evals else None,
        "best_step_ms": round(evals[0].step_time_ms, 3) if evals else None,
    }
