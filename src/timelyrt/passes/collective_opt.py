"""Collective Rewrites & Rank-Parameterized Multi-DCU Optimization Pass (Section 5.3).

Applies algebraic collective transformations using tensor shardings & hardware rules:
  1. Redundant back-and-forth resharding cancellation.
  2. `AllReduce` followed by sequence-slice drop -> `ReduceScatter` (halves link traffic).
  3. Post-collective `ResidualAdd + RMSNorm` fusion immediately after `AllReduce`/`ReduceScatter`.
"""

from __future__ import annotations

from typing import List

from timelyrt.ir.l2_unified import L2Module, L2OpNode


def run_collective_rewrites(l2: L2Module) -> L2Module:
    hw = l2.hardware
    rewrites: List[str] = []
    if hw is None or hw.num_devices <= 1:
        l2.collective_rewrites = rewrites
        return l2

    for lb in l2.layer_blocks:
        new_ops: List[L2OpNode] = []
        i = 0
        while i < len(lb.ops):
            op = lb.ops[i]

            # 1. Cancel redundant back-to-back all_gather / reduce_scatter or reshard pairs
            if (
                i + 1 < len(lb.ops)
                and op.op_name == "all_gather"
                and lb.ops[i + 1].op_name == "seq_slice"
                and op.attrs.get("group") == lb.ops[i + 1].attrs.get("group")
            ):
                rewrites.append(f"{lb.name}:cancel_reshard({op.node_id}+{lb.ops[i+1].node_id})")
                i += 2
                continue

            # 2. AllReduce + seq_slice -> ReduceScatter (halves PCIe/link volume!)
            if (
                op.op_name == "all_reduce"
                and i + 1 < len(lb.ops)
                and lb.ops[i + 1].op_name == "seq_slice"
            ):
                rs = L2OpNode(
                    node_id=op.node_id.replace("ar_", "rs_"),
                    op_name="reduce_scatter",
                    kind="comm",
                    stream=op.stream,
                    inputs=op.inputs,
                    outputs=lb.ops[i + 1].outputs,
                    launch_time=op.launch_time,
                    phase_order=op.phase_order,
                    attrs={**op.attrs, "traffic_factor": 0.5},
                )
                new_ops.append(rs)
                l2.schedule_plan.use_reduce_scatter = True
                rewrites.append(f"{lb.name}:all_reduce_to_reduce_scatter({op.node_id})")
                i += 2
                continue

            # 3. Fuse post-collective residual_add (+ rms_norm if already fused) into comm epilogue
            if (
                op.kind == "comm"
                and op.op_name in ("all_reduce", "reduce_scatter")
                and i + 1 < len(lb.ops)
                and lb.ops[i + 1].kind in ("compute_mem", "fused_region")
                and not op.exposes_timeof
                and (
                    lb.ops[i + 1].op_name == "residual_add"
                    or (lb.ops[i + 1].fused_ops and lb.ops[i + 1].fused_ops[0] == "residual_add")
                )
            ):
                nxt = lb.ops[i + 1]
                epilogue_ops = nxt.fused_ops if nxt.fused_ops else (nxt.op_name,)
                fused_comm = L2OpNode(
                    node_id=f"{op.node_id}_fused_epilogue",
                    op_name=f"{op.op_name}_add_norm",
                    kind="comm",
                    stream=op.stream,
                    inputs=op.inputs,
                    outputs=nxt.outputs,
                    launch_time=op.launch_time,
                    phase_order=op.phase_order,
                    fused_ops=(op.op_name,) + epilogue_ops,
                    attrs={**op.attrs, "fused_epilogue": epilogue_ops},
                )
                new_ops.append(fused_comm)
                rewrites.append(f"{lb.name}:fuse_post_collective({op.node_id}+{nxt.node_id})")
                i += 2
                continue

            new_ops.append(op)
            i += 1
        lb.ops = new_ops

    l2.collective_rewrites = rewrites
    return l2
