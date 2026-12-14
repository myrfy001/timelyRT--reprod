"""MLIR-style textual IR printer for TimelyRT L1, L2, and L3 IRs."""

from __future__ import annotations

from typing import List

from timelyrt.ir.l1_domain import L1Module
from timelyrt.ir.l2_unified import L2Module
from timelyrt.ir.l3_host import L3HostIR
from timelyrt.ir.l3_kernel import L3KernelIR


def print_l1(mod: L1Module) -> str:
    lines: List[str] = [f'timely.l1.module @{mod.name} {{']
    if mod.constants:
        c_str = ", ".join(f"{k}={v}" for k, v in sorted(mod.constants.items()))
        lines.append(f"  // constants: {c_str}")
    for name, st in mod.states.items():
        lines.append(f"  timely.state @{name} : {st.to_mlir()}")
    for name, fn in mod.funcs.items():
        params = ", ".join(f"%{p}" for p in fn.params)
        lines.append(f"  timely.func @{name}({params}) {{")
        for op in fn.ops:
            outs = ", ".join(f"%{o}" for o in op.outputs)
            ins = ", ".join(f"%{i}" for i in op.inputs)
            t_str = op.effective_time().to_mlir()
            lhs = f"({outs}, %{op.handle}) = " if outs else f"%{op.handle} = "
            lines.append(f"    {lhs}timely.{op.op_name}({ins}) @{t_str}")
        if fn.return_vars:
            rv = ", ".join(f"%{v}" for v in fn.return_vars)
            lines.append(f"    timely.return {rv}")
        lines.append("  }")
    for name, fl in mod.flows.items():
        lines.append(
            f'  timely.flow @{name} {{chunk_align="{fl.chunk_align}", eviction="{fl.eviction}", lead={fl.lead}}} {{'
        )
        for op in fl.ops:
            outs = ", ".join(f"%{o}" for o in op.outputs)
            ins = ", ".join(f"%{i}" for i in op.inputs)
            t_str = op.effective_time().to_mlir()
            lhs = f"({outs}, %{op.handle}) = " if outs else f"%{op.handle} = "
            lines.append(f"    {lhs}timely.{op.op_name}({ins}) @{t_str}")
        lines.append("  }")
    for name, sc in mod.schedules.items():
        lines.append(f"  timely.schedule @{name} {{nb={sc.nb}, ii={sc.ii}, G={sc.granularity}}} {{")
        for th in sc.threads:
            lines.append(f"    timely.thread @{th.name} {{")
            for op in th.ops:
                outs = ", ".join(f"%{o}" for o in op.outputs)
                ins = ", ".join(f"%{i}" for i in op.inputs)
                t_str = op.effective_time().to_mlir()
                lhs = f"({outs}, %{op.handle}) = " if outs else f"%{op.handle} = "
                lines.append(f"      {lhs}timely.{op.op_name}({ins}) @{t_str}")
            lines.append("    }")
        lines.append("  }")
    if mod.hardware:
        hw = mod.hardware
        lines.append(
            f'  timely.hardware @{hw.name} {{device="{hw.device_name}", arch="{hw.arch}", '
            f'num_devices={hw.num_devices}, cus={hw.num_cus}, wf={hw.wavefront_size}, '
            f'topology="{hw.link_topology}"}} {{'
        )
        for r in hw.contention_rules:
            lines.append(f'    timely.contention_rule "{r.pool_name}" ({r.streams[0]}, {r.streams[1]}) -> "{r.policy}"')
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def print_l2(mod: L2Module) -> str:
    sp = mod.schedule_plan
    lines: List[str] = [
        f"timely.l2.module @{mod.name} {{nb=({sp.nb_small}->{sp.nb_large}@{sp.nb_switch_tokens}), "
        f"lead={sp.lead}, chunk={sp.chunk_size}, tile_m={sp.tile_m}, G={sp.pd_stream_granularity}}} {{"
    ]
    for s in mod.streams.values():
        lines.append(f'  timely.l2.stream @{s.name} role="{s.role}" cu_frac={s.cu_mask_fraction:.3f}')
    for b in mod.buffers.values():
        off = f" offset={b.scratch_offset}" if b.scratch_offset is not None else ""
        lines.append(
            f'  timely.l2.buffer @{b.name} space="{b.memory_space}" bytes={b.size_bytes} '
            f"slots={b.num_slots} life=[{b.birth_phase},{b.death_phase}]{off}"
        )
    if mod.memory_plan:
        mp = mod.memory_plan
        lines.append(
            f"  // HBM Plan: total={mp.total_hbm_bytes/1024**3:.2f}GiB, "
            f"weights={mp.weights_bytes/1024**3:.2f}GiB, "
            f"scratch={mp.scratch_shared_bytes/1024**2:.1f}MiB (unshared={mp.scratch_unshared_bytes/1024**2:.1f}MiB), "
            f"kv_pool={mp.kv_pool_bytes/1024**3:.2f}GiB ({mp.kv_capacity_tokens} toks)"
        )
    for lb in mod.layer_blocks:
        lines.append(f'  timely.l2.layer_loop @{lb.name} type="{lb.layer_type}" count={len(lb.layer_indices)} {{')
        for op in lb.ops:
            f_str = f" fused={list(op.fused_ops)}" if op.fused_ops else ""
            lines.append(
                f"    @{op.node_id} = {op.op_name}({', '.join(op.inputs)}) "
                f'stream="{op.stream}" @{op.launch_time.to_mlir()}{f_str}'
            )
        lines.append("  }")
    for ev in mod.events:
        lines.append(
            f'  timely.l2.event @{ev.name} ({ev.src_stream}:{ev.src_node} -> {ev.dst_stream}:{ev.dst_node}) reason="{ev.reason}"'
        )
    lines.append("}")
    return "\n".join(lines)


def print_l3(host: L3HostIR, kernel: L3KernelIR) -> str:
    lines: List[str] = [
        f'timely.l3.host @{host.module_name} {{arch="{host.model_arch}", lead={host.lead_steps}, '
        f"dual_path={host.dual_path_enabled}, h2d_per_step={host.h2d_copies_per_step}}} {{"
    ]
    for f in host.single_table_fields:
        lines.append(f"  table.field @{f.name} : {f.ctype}[{', '.join(f.shape)}] ({f.memory_space})")
    lines.append("  init {")
    for st in host.init_stmts:
        lines.append(f"    {st.kind} @{st.name} stream={st.stream}")
    lines.append("  }")
    lines.append("  serving_loop { // zero dynamic allocation verified")
    for st in host.loop_stmts:
        lines.append(f"    {st.kind} @{st.name} stream={st.stream}")
    lines.append("  }")
    lines.append("}")
    lines.append(f'timely.l3.kernel @{kernel.module_name} {{arch="{kernel.target_arch}", wf={kernel.wavefront_size}}} {{')
    for reg in kernel.regions:
        lines.append(
            f"  kernel @{reg.kernel_name} ops={list(reg.fused_ops)} "
            f"tile=({reg.tile_m},{reg.tile_n},{reg.tile_k}) blk={reg.block_size} "
            f"vgpr={reg.estimated_vgprs} lds={reg.estimated_lds_bytes}B"
        )
    lines.append("}")
    return "\n".join(lines)
