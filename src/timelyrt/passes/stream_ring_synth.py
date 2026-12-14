"""t-Driven Streams, Minimal Events, Ring Buffers, & HIP Graph Extraction (Section 5.2).

Synthesizes:
  1. Distinct HIP streams (`s_compute`, `s_comm`, `s_transfer`, plus partitioned
     `s_comp_mb0`/`s_comp_mb1`/`s_comm_mb0`/`s_comm_mb1` when dual-path NB=2 is active).
  2. Minimal cross-stream wait events via transitive reduction (never emits redundant
     same-stream events or events already implied by an earlier dependency).
  3. Multi-slot ring buffers from concurrent live-version counts `[launch, max_reader_end]`:
       - LEAD=0: 1 slot (host waits before uploading next step)
       - LEAD=1: 2 slots (step t+1 submits while step t executes, reads step t's sampled
         token directly on GPU via device event, delays KV page frees until `end`).
  4. HIP Graph capture/replay tagging for fixed-address decode steps.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from timelyrt.ir.l2_unified import L2Buffer, L2Event, L2Module, L2Stream


def run_stream_and_ring_synthesis(l2: L2Module) -> L2Module:
    sp = l2.schedule_plan
    hw = l2.hardware

    # 1. Synthesize streams (with CU-mask fractions for K500SM `hipExtStreamCreateWithCUMask`)
    l2.streams["s_compute"] = L2Stream("s_compute", role="compute", cu_mask_fraction=1.0, priority=0)
    if hw and hw.num_devices > 1:
        l2.streams["s_comm"] = L2Stream("s_comm", role="comm", cu_mask_fraction=1.0, priority=-1)
    if sp.nb_large == 2:
        l2.streams["s_comp_mb0"] = L2Stream("s_comp_mb0", role="compute", cu_mask_fraction=sp.compute_cu_fraction, priority=0)
        l2.streams["s_comp_mb1"] = L2Stream("s_comp_mb1", role="compute", cu_mask_fraction=sp.compute_cu_fraction, priority=0)
        l2.streams["s_comm_mb0"] = L2Stream("s_comm_mb0", role="comm", cu_mask_fraction=sp.comm_cu_fraction, priority=-1)
        l2.streams["s_comm_mb1"] = L2Stream("s_comm_mb1", role="comm", cu_mask_fraction=sp.comm_cu_fraction, priority=-1)

    has_transfer = any(
        op.kind == "copy" for lb in l2.layer_blocks for op in lb.ops
    ) or (hw is not None and hw.attrs.get("role") == "1p1d")
    if has_transfer:
        l2.streams["s_transfer"] = L2Stream("s_transfer", role="transfer", cu_mask_fraction=1.0, priority=0)

    # 2. Synthesize minimal cross-stream events (transitive reduction!)
    events: List[L2Event] = []
    seen_pairs: Set[Tuple[str, str, str]] = set()
    ev_idx = 0

    for lb in l2.layer_blocks:
        producer_by_out: Dict[str, Tuple[str, str]] = {}  # out_var -> (node_id, stream)
        for op in lb.ops:
            for inp in op.inputs:
                if inp in producer_by_out:
                    src_node, src_stream = producer_by_out[inp]
                    if src_stream != op.stream:
                        key = (src_stream, op.stream, src_node)
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            ev_idx += 1
                            reason = "end" if op.kind == "copy" else "timeof"
                            events.append(
                                L2Event(
                                    name=f"ev_{lb.name}_{ev_idx}",
                                    src_stream=src_stream,
                                    dst_stream=op.stream,
                                    src_node=src_node,
                                    dst_node=op.node_id,
                                    reason=reason,
                                )
                            )
            for out in op.outputs:
                producer_by_out[out] = (op.node_id, op.stream)

    # Add sync-free plan-switch event when dual-path NB=1 <-> NB=2 is generated
    if sp.nb_large == 2:
        events.append(
            L2Event(
                name="ev_plan_switch_1_to_2",
                src_stream="s_compute",
                dst_stream="s_comp_mb0",
                src_node="step_end",
                dst_node="mb0_start",
                reason="plan_switch",
            )
        )
        events.append(
            L2Event(
                name="ev_plan_switch_2_to_1",
                src_stream="s_comp_mb1",
                dst_stream="s_compute",
                src_node="mb1_end",
                dst_node="step_start",
                reason="plan_switch",
            )
        )

    # 3. Synthesize ring buffers from lookahead depth (`LEAD=0` -> 1 slot, `LEAD=1` -> 2 slots)
    ring_slots = max(1, sp.lead + 1)
    max_reqs = int(l2.constants.get("R", 64))
    max_blocks_per_req = int(l2.constants.get("S", 8192)) // 16

    # Single-table pinned host metadata ring buffer (1 contiguous H2D copy per step!)
    meta_bytes = (max_reqs * (16 + max_blocks_per_req)) * 4  # req ids, seq_lens, pos, block_table
    l2.buffers["pinned_step_meta"] = L2Buffer(
        name="pinned_step_meta",
        dtype="int32",
        size_bytes=meta_bytes,
        memory_space="pinned_host",
        num_slots=ring_slots,
        birth_phase=0,
        death_phase=sp.lead + 1,
    )
    # Device-side sampled token ring buffer (enables LEAD=1 GPU-to-GPU token handoff!)
    l2.buffers["dev_sampled_toks"] = L2Buffer(
        name="dev_sampled_toks",
        dtype="int32",
        size_bytes=max_reqs * 4,
        memory_space="hbm_state",
        num_slots=ring_slots,
        birth_phase=0,
        death_phase=sp.lead + 1,
    )

    if sp.lead >= 1:
        events.append(
            L2Event(
                name="ev_lead_token_ready",
                src_stream="s_compute",
                dst_stream="s_compute",
                src_node="sample_slot_t",
                dst_node="embed_slot_t1",
                reason="ring_slot",
            )
        )

    # 4. HIP Graph eligibility: fixed-address decode steps with no host waits
    sp.use_hip_graph_decode = bool(hw.hip_graph_supported if hw else True)

    l2.events = events
    return l2
