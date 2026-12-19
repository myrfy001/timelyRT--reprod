"""L1 Domain IR -> L2 Unified Optimization IR lowering (Section 5.1).

Genuinely lowers the user's parsed `@timely.func` AST ops, `timely.State`
declarations, `@timely.flow` parameters, and `@timely.schedule` logical-time
annotations into L2 Unified Optimization IR — NEVER bypassing user AST math
with hardcoded model templates.

If the user edits `@timely.func` (e.g., removes `timely.qk_norm`, switches
`timely.silu_mul` to `timely.gelu_mul`, removes `timely.rope`, or adds an
external `timeof(k)` observer in `@timely.schedule`), the lowered L2 ops,
L3 IR, and generated C++/HIP/Triton code reflect that exact change.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from timelyrt.ir.l1_domain import L1Func, L1Hardware, L1Module, L1Op
from timelyrt.ir.l2_unified import (
    L2LayerBlock,
    L2Module,
    L2OpNode,
)
from timelyrt.semantics.checker import CheckReport
from timelyrt.semantics.time_expr import ConstTime, TimeExpr


_MEM_OPS = {
    "rms_norm",
    "residual_add",
    "add",
    "qk_norm",
    "q_norm",
    "k_norm",
    "rope",
    "silu_mul",
    "gelu_mul",
    "k_store",
    "v_store",
    "kv_store",
    "store",
    "load",
    "sample",
    "argmax",
    "embed",
    "conv1d_ring",
}
_GEMM_OPS = {
    "linear",
    "q_proj",
    "k_proj",
    "v_proj",
    "qkv_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "gate_up_proj",
    "down_proj",
    "lm_head",
    "proj_rope",
    "ffn",
    "moe_ffn",
    "router",
}
_ATTN_OPS = {"attn", "paged_attn", "gated_delta_net"}
_COMM_OPS = {"all_reduce", "reduce_scatter", "all_to_all"}
_COPY_OPS = {"copy"}


def _collect_observed_timeof_vars(l1: L1Module) -> Set[str]:
    """Collect variable/state names explicitly referenced in `timeof(x)` across `@timely.schedule`."""
    observed: Set[str] = set()
    for sched in l1.schedules.values():
        for thr in sched.threads:
            for op in thr.ops:
                if op.time_expr is not None:
                    for v in op.time_expr.referenced_values():
                        observed.add(v)
                        if "[" in v:
                            observed.add(v.split("[", 1)[0])
    return observed


def _extract_weight_attr(inputs: Tuple[str, ...]) -> Optional[str]:
    for inp in inputs:
        if inp.startswith("w."):
            return inp[2:]
    return None


def _non_weight_inputs(inputs: Tuple[str, ...]) -> Tuple[str, ...]:
    return tuple(i for i in inputs if not i.startswith("w."))


def _lower_func_ast_to_l2_ops(
    fn: L1Func,
    *,
    tp_size: int,
    ep_size: int,
    timeof_policy: str,
    schedule_observed_vars: Set[str],
    emit_pd_kv_tx: bool,
) -> List[L2OpNode]:
    """Walk `fn.ops` parsed from `@timely.func` AST and lower each op to L2OpNode."""
    nodes: List[L2OpNode] = []
    phase = 0
    # Track parallel same-input GEMM phase so q/k/v or gate/up share one logical phase
    # and can be merged by `t_fusion.py` when not blocked by `exposes_timeof`.
    merge_group_phase: Dict[Tuple[str, str], int] = {}
    emitted_kv_tx = False

    def _is_observed(outs: Tuple[str, ...], op_name: str) -> bool:
        if timeof_policy == "no_fusion":
            return True
        if timeof_policy == "mid_chain_k" and op_name in ("k_norm", "rope", "k_store", "v_store"):
            return True
        if timeof_policy == "layer_end_kv" and op_name in ("v_store",):
            return True
        for o in outs:
            if o in schedule_observed_vars:
                return True
        return False

    def _add(
        nid: str,
        op_name: str,
        kind: str,
        ins: Tuple[str, ...],
        outs: Tuple[str, ...],
        *,
        stream: Optional[str] = None,
        phase_override: Optional[int] = None,
        exposes: Optional[bool] = None,
        attrs: Optional[Dict[str, Any]] = None,
    ) -> L2OpNode:
        nonlocal phase
        p = phase if phase_override is None else phase_override
        st = stream or ("s_comm" if kind == "comm" else ("s_transfer" if kind == "copy" else "s_compute"))
        exp = _is_observed(outs, op_name) if exposes is None else exposes
        node = L2OpNode(
            node_id=nid,
            op_name=op_name,
            kind=kind,
            stream=st,
            inputs=ins,
            outputs=outs,
            launch_time=ConstTime(p),
            phase_order=p,
            exposes_timeof=exp,
            attrs=dict(attrs or {}),
        )
        nodes.append(node)
        if phase_override is None:
            phase += 1
        return node

    def _maybe_emit_tp_allreduce(src_node: L2OpNode, tag: str) -> str:
        if tp_size <= 1:
            return src_node.outputs[0] if src_node.outputs else f"{tag}_out"
        ar_out = f"{tag}_ar"
        _add(
            f"ar_{tag}",
            "all_reduce",
            "comm",
            src_node.outputs,
            (ar_out,),
            attrs={"group": "tp"},
        )
        return ar_out

    # Remap outputs if an AllReduce was inserted after o_proj/down_proj
    var_remap: Dict[str, str] = {}

    def _remap(ins: Tuple[str, ...]) -> Tuple[str, ...]:
        return tuple(var_remap.get(x, x) for x in ins)

    # Track whether K store has been seen so kv_tx fires right after both K and V stores
    saw_k_store = False
    load_state_map: Dict[str, str] = {}

    for idx, op in enumerate(fn.ops):
        name = op.op_name
        w_attr = _extract_weight_attr(op.inputs)
        data_ins = _remap(_non_weight_inputs(op.inputs))
        outs = op.outputs if op.outputs else (op.handle,)

        if name == "load":
            # Record SSA symbol -> State name for downstream attention/GDN state-read binding (C-1)
            st_n = op.state_reads[0].state_name if op.state_reads else "K"
            for o in outs:
                load_state_map[o] = st_n
            continue

        elif name == "rms_norm":
            norm_role = w_attr or ("in_norm" if len(nodes) == 0 else "post_norm")
            _add(
                f"rms_norm_{idx}",
                "rms_norm",
                "compute_mem",
                data_ins,
                outs,
                attrs={"weight": norm_role},
            )

        elif name == "linear":
            # Specialize projection name from weight attribute in AST (e.g. w.q_proj -> q_proj)
            proj_name = w_attr or "linear"
            mgroup: Optional[str] = None
            if proj_name in ("q_proj", "k_proj", "v_proj"):
                mgroup = "qkv"
            elif proj_name in ("gate_proj", "up_proj"):
                mgroup = "gate_up"

            if mgroup is not None and data_ins:
                gk = (mgroup, data_ins[0])
                if gk not in merge_group_phase:
                    merge_group_phase[gk] = phase
                    phase += 1
                p_ord = merge_group_phase[gk]
                _add(
                    f"{proj_name}_{idx}",
                    proj_name,
                    "compute_gemm",
                    data_ins,
                    outs,
                    phase_override=p_ord,
                    attrs={"weight": proj_name, "shared_input": data_ins[0], "merge_group": mgroup},
                )
            else:
                gnode = _add(
                    f"{proj_name}_{idx}",
                    proj_name,
                    "compute_gemm",
                    data_ins,
                    outs,
                    attrs={"weight": proj_name},
                )
                if proj_name in ("o_proj", "down_proj") and tp_size > 1:
                    ar_var = _maybe_emit_tp_allreduce(gnode, f"{proj_name}_{idx}")
                    if outs:
                        var_remap[outs[0]] = ar_var

        elif name == "qk_norm":
            q_in = data_ins[0] if len(data_ins) > 0 else "q"
            k_in = data_ins[1] if len(data_ins) > 1 else "k"
            q_out = outs[0] if len(outs) > 0 else f"q_n_{idx}"
            k_out = outs[1] if len(outs) > 1 else f"k_n_{idx}"
            _add(f"q_norm_{idx}", "q_norm", "compute_mem", (q_in,), (q_out,), attrs={"weight": "q_norm"})
            _add(f"k_norm_{idx}", "k_norm", "compute_mem", (k_in,), (k_out,), attrs={"weight": "k_norm"})

        elif name in ("q_norm", "k_norm"):
            _add(f"{name}_{idx}", name, "compute_mem", data_ins, outs, attrs={"weight": name})

        elif name == "rope":
            _add(f"rope_{idx}", "rope", "compute_mem", data_ins, outs, attrs=dict(op.attrs))

        elif name == "store":
            st_name = op.state_writes[0].state_name if op.state_writes else "K"
            is_v = st_name.lower().startswith("v")
            st_op = "v_store" if is_v else "k_store"
            slice_out = f"kv_slice_{idx}" if is_v else f"k_slice_{idx}"
            # Also check if schedule observed the state name itself (e.g., timeof(K_pre[l]))
            obs_state = (st_name in schedule_observed_vars) or (
                any(v.startswith("K") or v.startswith("V") for v in schedule_observed_vars)
            )
            _add(
                f"{st_op}_{idx}",
                st_op,
                "compute_mem",
                data_ins,
                (slice_out,),
                exposes=(_is_observed(outs + (st_name,), st_op) or (is_v and emit_pd_kv_tx) or obs_state),
                attrs={"state": st_name},
            )
            if not is_v:
                saw_k_store = True
            # Emit 1P1D streaming KV copy IMMEDIATELY at timeof(K_pre[l], V_pre[l]) (BEFORE attn & FFN!)
            if is_v and (emit_pd_kv_tx or timeof_policy == "layer_end_kv") and not emitted_kv_tx:
                emitted_kv_tx = True
                _add(
                    f"kv_tx_{idx}",
                    "copy",
                    "copy",
                    (slice_out,),
                    (f"kv_dec_slice_{idx}",),
                    stream="s_transfer",
                    attrs={"reason": "1p1d_stream_g1", "trigger": "timeof_kv_store"},
                )

        elif name in ("attn", "paged_attn"):
            attn_attrs = dict(op.attrs)
            if len(data_ins) >= 2 and data_ins[1] in load_state_map:
                attn_attrs["k_state"] = load_state_map[data_ins[1]]
            elif len(op.state_reads) >= 1:
                attn_attrs["k_state"] = op.state_reads[0].state_name
            if len(data_ins) >= 3 and data_ins[2] in load_state_map:
                attn_attrs["v_state"] = load_state_map[data_ins[2]]
            elif len(op.state_reads) >= 2:
                attn_attrs["v_state"] = op.state_reads[1].state_name
            _add(f"paged_attn_{idx}", "paged_attn", "compute_attn", data_ins, outs, attrs=attn_attrs)

        elif name == "proj_rope":
            # Concise spec macro used by hybrid/MoE specs: expands ONLY because user wrote `timely.proj_rope(...)`
            h_in = data_ins[0] if data_ins else "h_n"
            q_o = outs[0] if len(outs) > 0 else f"q_{idx}"
            k_o = outs[1] if len(outs) > 1 else f"k_{idx}"
            v_o = outs[2] if len(outs) > 2 else f"v_{idx}"
            qkv_p = phase
            phase += 1
            for pn, po in (("q_proj", f"{q_o}_raw"), ("k_proj", f"{k_o}_raw"), ("v_proj", v_o)):
                _add(
                    f"{pn}_{idx}",
                    pn,
                    "compute_gemm",
                    (h_in,),
                    (po,),
                    phase_override=qkv_p,
                    attrs={"weight": pn, "shared_input": h_in, "merge_group": "qkv"},
                )
            _add(f"q_norm_{idx}", "q_norm", "compute_mem", (f"{q_o}_raw",), (f"{q_o}_n",), attrs={"weight": "q_norm"})
            _add(f"k_norm_{idx}", "k_norm", "compute_mem", (f"{k_o}_raw",), (f"{k_o}_n",), attrs={"weight": "k_norm"})
            _add(f"rope_{idx}", "rope", "compute_mem", (f"{q_o}_n", f"{k_o}_n"), (q_o, k_o))

        elif name in ("silu_mul", "gelu_mul"):
            _add(f"{name}_{idx}", name, "compute_mem", data_ins, outs, attrs={"activation": name})

        elif name in ("residual_add", "add"):
            _add(f"res_{idx}", "residual_add", "compute_mem", data_ins, outs)

        elif name in ("ffn", "ffn_gelu"):
            # Concise spec macro used by hybrid spec: O-proj + res1 + post_norm + SwiGLU/GeGLU + down_proj + res2
            h_res = data_ins[0] if len(data_ins) > 0 else "h"
            a_in = data_ins[1] if len(data_ins) > 1 else "a"
            act_op = "gelu_mul" if name == "ffn_gelu" else "silu_mul"
            o_node = _add(f"o_proj_{idx}", "o_proj", "compute_gemm", (a_in,), (f"proj_out_{idx}",), attrs={"weight": "o_proj"})
            o_var = _maybe_emit_tp_allreduce(o_node, f"o_proj_{idx}")
            _add(f"res1_{idx}", "residual_add", "compute_mem", (h_res, o_var), (f"h_mid_{idx}",))
            _add(f"post_norm_{idx}", "rms_norm", "compute_mem", (f"h_mid_{idx}",), (f"h_ffn_{idx}",), attrs={"weight": "post_norm"})
            gu_p = phase
            phase += 1
            _add(f"gate_proj_{idx}", "gate_proj", "compute_gemm", (f"h_ffn_{idx}",), (f"g_{idx}",), phase_override=gu_p,
                 attrs={"weight": "gate_proj", "shared_input": f"h_ffn_{idx}", "merge_group": "gate_up"})
            _add(f"up_proj_{idx}", "up_proj", "compute_gemm", (f"h_ffn_{idx}",), (f"u_{idx}",), phase_override=gu_p,
                 attrs={"weight": "up_proj", "shared_input": f"h_ffn_{idx}", "merge_group": "gate_up"})
            _add(f"{act_op}_{idx}", act_op, "compute_mem", (f"g_{idx}", f"u_{idx}"), (f"act_{idx}",), attrs={"activation": act_op})
            d_node = _add(f"down_proj_{idx}", "down_proj", "compute_gemm", (f"act_{idx}",), (f"ffn_raw_{idx}",), attrs={"weight": "down_proj"})
            d_var = _maybe_emit_tp_allreduce(d_node, f"down_proj_{idx}")
            _add(f"res2_{idx}", "residual_add", "compute_mem", (f"h_mid_{idx}", d_var), outs)

        elif name == "gated_delta_net":
            h_in = data_ins[0] if data_ins else "h_n"
            gdn_attrs = dict(op.attrs)
            gdn_states = [load_state_map[di] for di in data_ins[1:] if di in load_state_map]
            if not gdn_states and op.state_reads:
                gdn_states = [sr.state_name for sr in op.state_reads]
            if len(gdn_states) >= 1:
                gdn_attrs["rec_state"] = gdn_states[0]
            if len(gdn_states) >= 2:
                gdn_attrs["conv_state"] = gdn_states[1]
            gdn_p = phase
            phase += 1
            for pn, po in (
                ("in_proj_qkv", f"qkv_lin_{idx}"),
                ("in_proj_z", f"z_lin_{idx}"),
                ("in_proj_a", f"a_lin_{idx}"),
                ("in_proj_b", f"b_lin_{idx}"),
            ):
                _add(
                    f"{pn}_{idx}",
                    pn,
                    "compute_gemm",
                    (h_in,),
                    (po,),
                    phase_override=gdn_p,
                    attrs={"weight": pn, "shared_input": h_in, "merge_group": "gdn_in"},
                )
            _add(f"conv_ring_{idx}", "conv1d_ring", "compute_mem", (f"qkv_lin_{idx}",), (f"qkv_conv_{idx}",))
            _add(f"gdn_{idx}", "gated_delta_net", "compute_attn", (f"qkv_conv_{idx}", f"z_lin_{idx}", f"a_lin_{idx}", f"b_lin_{idx}"), outs, attrs=gdn_attrs)

        elif name == "moe_ffn":
            h_in = data_ins[0] if data_ins else "h_ffn"
            top_k = int(op.attrs.get("top_k", 8))
            num_exp = int(op.attrs.get("num_experts", 128))
            _add(f"router_{idx}", "router", "compute_gemm", (h_in,), (f"router_logits_{idx}",), attrs={"weight": "gate"})
            _add(f"moe_permute_{idx}", "moe_permute", "compute_mem", (h_in, f"router_logits_{idx}"), (f"perm_in_{idx}",),
                 attrs={"top_k": top_k, "num_experts": num_exp})
            if ep_size > 1:
                _add(f"a2a_dispatch_{idx}", "all_to_all", "comm", (f"perm_in_{idx}",), (f"ep_in_{idx}",), attrs={"group": "ep"})
                _add(f"moe_gemm_{idx}", "moe_ffn", "compute_gemm", (f"ep_in_{idx}",), (f"ep_out_{idx}",),
                     attrs={"top_k": top_k, "num_experts": num_exp, "ep_size": ep_size})
                _add(f"a2a_combine_{idx}", "all_to_all", "comm", (f"ep_out_{idx}",), (f"perm_out_{idx}",), attrs={"group": "ep"})
            else:
                _add(f"moe_gemm_{idx}", "moe_ffn", "compute_gemm", (f"perm_in_{idx}",), (f"perm_out_{idx}",),
                     attrs={"top_k": top_k, "num_experts": num_exp, "ep_size": 1})
            _add(f"moe_unpermute_{idx}", "moe_unpermute", "compute_mem", (f"perm_out_{idx}",), outs,
                 attrs={"top_k": top_k, "num_experts": num_exp})

        elif name in _COMM_OPS:
            _add(f"{name}_{idx}", name, "comm", data_ins, outs, attrs=dict(op.attrs))

        elif name in _COPY_OPS:
            _add(f"{name}_{idx}", name, "copy", data_ins, outs, stream="s_transfer", attrs=dict(op.attrs))

        else:
            kind = "compute_mem" if name in _MEM_OPS else ("compute_gemm" if name in _GEMM_OPS else "compute_mem")
            _add(f"{name}_{idx}", name, kind, data_ins, outs, attrs=dict(op.attrs))

    return nodes


def _classify_func_layer_type(fn: L1Func) -> str:
    op_names = {op.op_name for op in fn.ops}
    if "gated_delta_net" in op_names:
        return "linear_attention"
    if "moe_ffn" in op_names:
        return "moe"
    return "dense"


def lower_l1_to_l2(
    l1: L1Module,
    check_report: Optional[CheckReport] = None,
    *,
    timeof_policy: str = "full_fusion",
) -> L2Module:
    """Lower checked L1 Domain IR into L2 Unified Optimization IR directly from user AST ops."""
    hw = l1.hardware or L1Hardware(name="k500sm_default")
    c = l1.constants

    num_layers = int(c.get("L", 36))
    has_tp_sched = "tp_overlap" in l1.schedules
    has_pd_sched = "pd_stream" in l1.schedules
    has_ep_sched = "ep_overlap" in l1.schedules

    tp_size = int(c.get("TP", hw.num_devices if has_tp_sched else 1))
    ep_size = int(c.get("EP", hw.num_devices if has_ep_sched else 1))
    schedule_observed = _collect_observed_timeof_vars(l1)

    emit_pd_kv_tx = False
    if has_pd_sched:
        g = l1.schedules["pd_stream"].granularity
        if g == 1:
            emit_pd_kv_tx = True
            if timeof_policy == "full_fusion":
                timeof_policy = "layer_end_kv"

    l2 = L2Module(
        name=l1.name,
        constants=dict(c),
        states=dict(l1.states),
        hardware=hw,
    )
    l2.schedule_plan.timeof_policy = timeof_policy
    # Table 4 distinction: `full_fusion` enables full interval-graph scratch packing;
    # `no_fusion` and `layer_end_kv` keep unshared scratch boundaries (no cross-phase aliasing across exported KV).
    l2.schedule_plan.enable_scratch_packing = (timeof_policy in ("full_fusion", "mid_chain_k"))

    # Propagate flow parameters
    if l1.flows:
        fl = next(iter(l1.flows.values()))
        l2.schedule_plan.lead = fl.lead
    if has_pd_sched:
        l2.schedule_plan.pd_stream_granularity = l1.schedules["pd_stream"].granularity

    # Host control nodes (single-table update + delta metadata pack)
    l2.host_nodes = [
        L2OpNode("host_admit", "single_table_admit_batch", "host", stream="host", phase_order=0),
        L2OpNode("host_pack", "delta_pack_h2d", "host", stream="host", inputs=("host_admit",), phase_order=1),
    ]

    # Walk actual parsed `@timely.func` ASTs instead of hardcoded model templates!
    layer_funcs: List[Tuple[str, L1Func, str]] = [
        (fname, fn, _classify_func_layer_type(fn))
        for fname, fn in l1.funcs.items()
    ]
    lin_funcs = [(n, f) for (n, f, k) in layer_funcs if k == "linear_attention"]
    moe_funcs = [(n, f) for (n, f, k) in layer_funcs if k == "moe"]
    dense_funcs = [(n, f) for (n, f, k) in layer_funcs if k == "dense"]

    if lin_funcs and dense_funcs:
        # Three-state hybrid model (derived from having both linear & full-attn @timely.func!)
        full_interval = int(c.get("FULL_ATTN_INTERVAL", 4))
        lin_idx = tuple(i for i in range(num_layers) if (i + 1) % full_interval != 0)
        full_idx = tuple(i for i in range(num_layers) if (i + 1) % full_interval == 0)
        l2.layer_blocks.append(
            L2LayerBlock(
                name=lin_funcs[0][0],
                layer_type="linear_attention",
                layer_indices=lin_idx,
                ops=_lower_func_ast_to_l2_ops(
                    lin_funcs[0][1],
                    tp_size=tp_size,
                    ep_size=1,
                    timeof_policy=timeof_policy,
                    schedule_observed_vars=schedule_observed,
                    emit_pd_kv_tx=False,
                ),
            )
        )
        l2.layer_blocks.append(
            L2LayerBlock(
                name=dense_funcs[0][0],
                layer_type="full_attention",
                layer_indices=full_idx,
                ops=_lower_func_ast_to_l2_ops(
                    dense_funcs[0][1],
                    tp_size=tp_size,
                    ep_size=1,
                    timeof_policy=timeof_policy,
                    schedule_observed_vars=schedule_observed,
                    emit_pd_kv_tx=emit_pd_kv_tx,
                ),
            )
        )
        l2.schedule_plan.deployment_mode = "hybrid_3state"
    elif moe_funcs:
        l2.layer_blocks.append(
            L2LayerBlock(
                name=moe_funcs[0][0],
                layer_type="moe",
                layer_indices=tuple(range(num_layers)),
                ops=_lower_func_ast_to_l2_ops(
                    moe_funcs[0][1],
                    tp_size=1,
                    ep_size=ep_size,
                    timeof_policy=timeof_policy,
                    schedule_observed_vars=schedule_observed,
                    emit_pd_kv_tx=emit_pd_kv_tx,
                ),
            )
        )
        l2.schedule_plan.deployment_mode = "moe_ep"
    elif dense_funcs:
        l2.layer_blocks.append(
            L2LayerBlock(
                name=dense_funcs[0][0],
                layer_type="dense",
                layer_indices=tuple(range(num_layers)),
                ops=_lower_func_ast_to_l2_ops(
                    dense_funcs[0][1],
                    tp_size=tp_size,
                    ep_size=1,
                    timeof_policy=timeof_policy,
                    schedule_observed_vars=schedule_observed,
                    emit_pd_kv_tx=emit_pd_kv_tx,
                ),
                layer_input=(dense_funcs[0][1].params[0] if dense_funcs[0][1].params else "h"),
            )
        )
        if has_pd_sched:
            l2.schedule_plan.deployment_mode = "pd_stream"
        elif has_tp_sched or tp_size > 1:
            l2.schedule_plan.deployment_mode = "tp_overlap"
        else:
            l2.schedule_plan.deployment_mode = "single_dense"
    else:
        raise ValueError(f"L1Module '{l1.name}' contains no @timely.func layer definitions to lower!")

    # Tail operations (final norm -> LM head -> sampling)
    l2.tail_nodes = [
        L2OpNode("final_norm", "rms_norm", "compute_mem", stream="s_compute", inputs=("h_out",), outputs=("h_final",),
                 phase_order=100, exposes_timeof=(timeof_policy == "no_fusion")),
        L2OpNode("lm_head", "lm_head", "compute_gemm", stream="s_compute", inputs=("h_final",), outputs=("logits",),
                 phase_order=101, exposes_timeof=(timeof_policy == "no_fusion")),
        L2OpNode("sample", "argmax", "compute_mem", stream="s_compute", inputs=("logits",), outputs=("toks",),
                 phase_order=102),
    ]

    # Propagate static end()-derived page leases from checker report
    if check_report and check_report.leases:
        l2.leases = {k: str(v) for k, v in check_report.leases.items()}

    return l2
