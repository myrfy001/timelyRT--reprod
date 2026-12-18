"""L2 Unified Optimization IR -> L3 Host IR + L3 Kernel IR lowering (Section 5.1)."""

from __future__ import annotations

from typing import Dict, List, Tuple

from timelyrt.backends.descriptor import describe_backend
from timelyrt.ir.l2_unified import L2Module
from timelyrt.ir.l3_host import HostStmt, HostTableField, L3HostIR
from timelyrt.ir.l3_kernel import KernelRegion, L3KernelIR
from timelyrt.semantics.verifier import VerificationResult, verify_l3


def lower_l2_to_l3(l2: L2Module) -> Tuple[L3HostIR, L3KernelIR, VerificationResult]:
    """Split optimized L2Module into target-independent L3 Host IR and L3 Kernel IR,
    then run the static zero-dynamic-allocation and hardware-budget verifier."""
    hw = l2.hardware
    sp = l2.schedule_plan
    mp = l2.memory_plan
    c = l2.constants
    arch = hw.arch if hw else "gfx928"
    wf = hw.wavefront_size if hw else 64
    model_arch = str(c.get("MODEL_ARCH", "qwen3_dense"))
    descs = describe_backend(arch, c)

    # --- 1. Build L3 Host IR ---
    max_reqs = str(c.get("R", 64))
    max_blocks = str(int(c.get("S", 8192)) // 16)
    ring_slots = str(max(1, sp.lead + 1))

    table_fields: List[HostTableField] = [
        HostTableField("req_state", "uint8_t", (max_reqs,), "host"),
        HostTableField("req_seq_len", "int32_t", (max_reqs,), "host_pinned"),
        HostTableField("req_prompt_pos", "int32_t", (max_reqs,), "host"),
        HostTableField("req_max_tok", "int32_t", (max_reqs,), "host"),
        HostTableField("req_dirty_mask", "uint64_t", (max_reqs,), "host"),
        HostTableField("step_input_ids", "int32_t", (ring_slots, str(sp.chunk_size)), "host_pinned"),
        HostTableField("step_positions", "int32_t", (ring_slots, str(sp.chunk_size)), "host_pinned"),
        HostTableField("step_slot_mapping", "int32_t", (ring_slots, str(sp.chunk_size)), "host_pinned"),
        HostTableField("block_tables", "int32_t", (max_reqs, max_blocks), "host_pinned"),
        HostTableField("dev_sampled_toks", "int32_t", (ring_slots, max_reqs), "device"),
    ]
    if model_arch == "qwen35_hybrid":
        table_fields.append(HostTableField("linear_slot_ids", "int32_t", (max_reqs,), "host_pinned"))
        table_fields.append(HostTableField("linear_snap_ids", "int32_t", (max_reqs,), "host_pinned"))

    init_stmts: List[HostStmt] = []
    for s in l2.streams.values():
        init_stmts.append(
            HostStmt("stream_create", s.name, stream=s.name, args={"role": s.role, "cu_frac": s.cu_mask_fraction})
        )
    for ev in l2.events:
        init_stmts.append(HostStmt("event_create", ev.name, stream=ev.src_stream, args={"reason": ev.reason}))
    for b in l2.buffers.values():
        init_stmts.append(
            HostStmt(
                "alloc",
                b.name,
                stream="host",
                args={"bytes": b.size_bytes * b.num_slots, "space": b.memory_space, "slots": b.num_slots},
                performs_dynamic_alloc=True,  # Legal ONLY in init_stmts!
            )
        )

    # Steady-state serving loop (STRICTLY ZERO dynamic allocations!)
    loop_stmts: List[HostStmt] = [
        HostStmt("table_update", "admit_and_form_tile_aligned_batch", stream="host", args={"tile_m": sp.tile_m, "chunk_size": sp.chunk_size}),
        HostStmt("delta_pack_h2d", "pack_and_upload_delta_meta", stream="s_compute", args={"h2d_copies": mp.h2d_copies_per_step if mp else 1}),
    ]
    if sp.nb_large == 2:
        loop_stmts.append(
            HostStmt(
                "branch_token_threshold",
                "select_nb1_or_nb2",
                stream="host",
                args={"threshold": sp.nb_switch_tokens, "nb_small": sp.nb_small, "nb_large": sp.nb_large},
            )
        )
    if sp.use_hip_graph_decode:
        loop_stmts.append(
            HostStmt("hip_graph_capture_or_replay", "decode_graph_step", stream="s_compute", args={"lead": sp.lead})
        )

    for lb in l2.layer_blocks:
        for op in lb.ops:
            skind = {
                "compute_gemm": "launch_gemm",
                "compute_attn": "launch_attn",
                "compute_mem": "launch_kernel",
                "fused_region": "launch_kernel",
                "comm": "launch_comm",
                "copy": "launch_copy",
            }.get(op.kind, "launch_kernel")
            loop_stmts.append(
                HostStmt(
                    skind,
                    f"{lb.name}.{op.op_name}",
                    stream=op.stream,
                    args={"layers": len(lb.layer_indices), "fused_ops": op.fused_ops},
                )
            )

    for ev in l2.events:
        loop_stmts.append(HostStmt("event_record", ev.name, stream=ev.src_stream))
        loop_stmts.append(HostStmt("stream_wait_event", ev.name, stream=ev.dst_stream))

    loop_stmts.extend([
        HostStmt("launch_kernel", "tail.final_rms_norm", stream="s_compute"),
        HostStmt("launch_gemm", "tail.lm_head", stream="s_compute"),
        HostStmt("launch_kernel", "tail.argmax_sample", stream="s_compute"),
        HostStmt("ring_rotate", "advance_lookahead_slot", stream="host", args={"slots": max(1, sp.lead + 1)}),
        HostStmt("reclaim_leased_pages", "free_completed_end_leases", stream="host", args={"leases": len(l2.leases)}),
        HostStmt("emit_token", "emit_ready_tokens", stream="host"),
    ])

    # Serialize structured L2 layer blocks & tail ops into L3HostIR so codegen is 100% IR-driven!
    l3_layer_blocks = []
    for lb in l2.layer_blocks:
        l3_layer_blocks.append(
            {
                "name": lb.name,
                "layer_type": lb.layer_type,
                "layer_indices": list(lb.layer_indices),
                "layer_input": lb.layer_input,
                "ops": [
                    {
                        "node_id": op.node_id,
                        "op_name": op.op_name,
                        "kind": op.kind,
                        "stream": op.stream,
                        "inputs": list(op.inputs),
                        "outputs": list(op.outputs),
                        "fused_ops": list(op.fused_ops),
                        "exposes_timeof": op.exposes_timeof,
                        "attrs": dict(op.attrs),
                    }
                    for op in lb.ops
                ],
            }
        )
    l3_tail_ops = [
        {
            "node_id": op.node_id,
            "op_name": op.op_name,
            "kind": op.kind,
            "stream": op.stream,
            "inputs": list(op.inputs),
            "outputs": list(op.outputs),
            "fused_ops": list(op.fused_ops),
            "exposes_timeof": op.exposes_timeof,
            "attrs": dict(op.attrs),
        }
        for op in l2.tail_nodes
    ]
    cross_layer_res = bool(l2.fusion_stats.get("cross_layer_res_norm_saved", 0) > 0)

    host_ir = L3HostIR(
        module_name=l2.name,
        model_arch=model_arch,
        model_config=dict(c),
        hardware_config={
            "device_name": hw.device_name if hw else "K500SM_AI",
            "arch": arch,
            "num_devices": hw.num_devices if hw else 1,
            "num_cus": hw.num_cus if hw else 120,
            "wavefront_size": wf,
            "topology": hw.link_topology if hw else "pcie",
        },
        schedule_config={
            "nb_small": sp.nb_small,
            "nb_large": sp.nb_large,
            "nb_switch_tokens": sp.nb_switch_tokens,
            "lead": sp.lead,
            "chunk_size": sp.chunk_size,
            "tile_m": sp.tile_m,
            "compute_cu_fraction": sp.compute_cu_fraction,
            "comm_cu_fraction": sp.comm_cu_fraction,
            "use_hip_graph_decode": sp.use_hip_graph_decode,
            "pd_stream_granularity": sp.pd_stream_granularity,
            "use_reduce_scatter": sp.use_reduce_scatter,
            "enable_scratch_packing": sp.enable_scratch_packing,
            "timeof_policy": sp.timeof_policy,
            "deployment_mode": sp.deployment_mode,
            "searched_lead": sp.searched_lead,
            "searched_chunk_size": sp.searched_chunk_size,
            "searched_pd_granularity_g": sp.searched_pd_granularity_g,
        },
        memory_config={
            "total_hbm_bytes": mp.total_hbm_bytes if mp else 0,
            "weights_bytes": mp.weights_bytes if mp else 0,
            "scratch_unshared_bytes": mp.scratch_unshared_bytes if mp else 0,
            "scratch_shared_bytes": mp.scratch_shared_bytes if mp else 0,
            "workspace_bytes": mp.workspace_bytes if mp else 0,
            "hip_graph_pool_bytes": mp.hip_graph_pool_bytes if mp else 0,
            "linear_state_bytes": mp.linear_state_bytes if mp else 0,
            "kv_pool_bytes": mp.kv_pool_bytes if mp else 0,
            "kv_capacity_tokens": mp.kv_capacity_tokens if mp else 0,
            "linear_active_slots": mp.linear_active_slots if mp else 0,
            "linear_snapshot_slots": mp.linear_snapshot_slots if mp else 0,
        },
        single_table_fields=table_fields,
        streams=[{"name": s.name, "role": s.role, "cu_frac": s.cu_mask_fraction} for s in l2.streams.values()],
        events=[{"name": e.name, "src": e.src_stream, "dst": e.dst_stream, "reason": e.reason} for e in l2.events],
        ring_buffers=[
            {"name": b.name, "slots": b.num_slots, "bytes": b.size_bytes, "space": b.memory_space}
            for b in l2.buffers.values()
            if b.num_slots > 1
        ],
        init_stmts=init_stmts,
        loop_stmts=loop_stmts,
        dual_path_enabled=(sp.nb_large == 2),
        nb_switch_tokens=sp.nb_switch_tokens,
        lead_steps=sp.lead,
        h2d_copies_per_step=mp.h2d_copies_per_step if mp else 1,
        deployment_mode=sp.deployment_mode,
        timeof_policy=sp.timeof_policy,
        enable_scratch_packing=sp.enable_scratch_packing,
        layer_blocks=l3_layer_blocks,
        tail_ops=l3_tail_ops,
        cross_layer_res_norm=cross_layer_res,
    )

    # --- 2. Build L3 Kernel IR ---
    regions: List[KernelRegion] = []
    seen_kernels = set()
    merged_gemms: List[Dict[str, object]] = []
    mem_desc = descs["mem_fused"]

    for lb in l2.layer_blocks:
        for op in lb.ops:
            if op.kind == "compute_gemm" and "merged_from" in op.attrs:
                merged_gemms.append({"name": op.op_name, "merged_from": op.attrs["merged_from"]})
            if op.kind in ("compute_mem", "fused_region"):
                kname = op.op_name
                if kname not in seen_kernels:
                    seen_kernels.add(kname)
                    regions.append(
                        KernelRegion(
                            kernel_name=kname,
                            fused_ops=op.fused_ops if op.fused_ops else (op.op_name,),
                            dtype="bf16",
                            tile_m=mem_desc.tile_m,
                            tile_n=mem_desc.tile_n,
                            tile_k=mem_desc.tile_k,
                            block_size=mem_desc.block_size,
                            wavefront_size=wf,
                            estimated_vgprs=mem_desc.estimated_vgprs,
                            estimated_lds_bytes=mem_desc.estimated_lds_bytes,
                            workspace_bytes_formula="0",
                        )
                    )

    # Ensure core fused kernels are present in Kernel IR
    for tail_op in l2.tail_nodes:
        if tail_op.kind == "compute_mem" and tail_op.op_name not in seen_kernels:
            seen_kernels.add(tail_op.op_name)
            regions.append(
                KernelRegion(
                    kernel_name=tail_op.op_name,
                    fused_ops=(tail_op.op_name,),
                    dtype="bf16",
                    tile_m=mem_desc.tile_m,
                    tile_n=mem_desc.tile_n,
                    tile_k=mem_desc.tile_k,
                    block_size=mem_desc.block_size,
                    wavefront_size=wf,
                    estimated_vgprs=mem_desc.estimated_vgprs,
                    estimated_lds_bytes=mem_desc.estimated_lds_bytes,
                )
            )

    kernel_ir = L3KernelIR(
        module_name=l2.name,
        target_arch=arch,
        wavefront_size=wf,
        regions=regions,
        merged_gemms=merged_gemms,
        unfused_launch_count=l2.fusion_stats.get("unfused_custom_launches", 0),
        fused_launch_count=l2.fusion_stats.get("fused_custom_launches", 0),
    )

    ver = verify_l3(host_ir, kernel_ir)
    return host_ir, kernel_ir, ver
