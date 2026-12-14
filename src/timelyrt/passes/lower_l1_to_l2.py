"""L1 Domain IR -> L2 Unified Optimization IR lowering (Section 5.1)."""

from __future__ import annotations

from typing import Dict, List, Optional

from timelyrt.ir.l1_domain import L1Hardware, L1Module, L1Op
from timelyrt.ir.l2_unified import (
    L2LayerBlock,
    L2Module,
    L2OpNode,
    L2SchedulePlan,
)
from timelyrt.semantics.checker import CheckReport
from timelyrt.semantics.time_expr import ConstTime, t_origin


_MEM_OPS = {
    "rms_norm",
    "residual_add",
    "add",
    "qk_norm",
    "rope",
    "silu_mul",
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
}
_ATTN_OPS = {"attn", "paged_attn", "gated_delta_net"}
_COMM_OPS = {"all_reduce", "reduce_scatter", "all_to_all"}
_COPY_OPS = {"copy"}


def _classify_op(op_name: str) -> str:
    if op_name in _GEMM_OPS:
        return "compute_gemm"
    if op_name in _ATTN_OPS:
        return "compute_attn"
    if op_name in _COMM_OPS:
        return "comm"
    if op_name in _COPY_OPS:
        return "copy"
    if op_name in _MEM_OPS:
        return "compute_mem"
    return "host"


def _expand_standard_transformer_layer(
    arch_kind: str,
    tp_size: int,
    ep_size: int,
    timeof_policy: str = "full_fusion",
) -> List[L2OpNode]:
    """Build canonical fine-grained per-layer L2 op graph before `t`-preserving fusion.

    Supports all 4 `timeof` placement policies from Table 4 of arXiv:2612.14413:
      - "no_fusion": Every phase marked externally observable (disables cross-t fusion)
      - "mid_chain_k": External transfer observes `timeof(k)` right after RoPE/KV-store
      - "layer_end_kv": External 1P1D transfer observes `timeof(kv)` at layer completion
      - "full_fusion": No intermediate external `timeof` observers (maximum fusion + pack)
    """
    nodes: List[L2OpNode] = []
    phase = 0

    def _add(nid: str, op: str, kind: str, ins, outs, exposes=False, **attrs):
        nonlocal phase
        nodes.append(
            L2OpNode(
                node_id=nid,
                op_name=op,
                kind=kind,
                stream="s_comm" if kind == "comm" else ("s_transfer" if kind == "copy" else "s_compute"),
                inputs=tuple(ins),
                outputs=tuple(outs),
                launch_time=ConstTime(phase),
                phase_order=phase,
                exposes_timeof=(exposes or timeof_policy == "no_fusion"),
                attrs=attrs,
            )
        )
        phase += 1

    if arch_kind == "linear_attention":
        # Qwen3.5-27B GatedDeltaNet linear-attention layer
        _add("in_norm", "rms_norm", "compute_mem", ("h_in",), ("h_norm",))
        _add("qkv_lin", "qkv_proj", "compute_gemm", ("h_norm",), ("qkv_raw",), shared_input="h_norm")
        _add("conv_ring", "conv1d_ring", "compute_mem", ("qkv_raw",), ("qkv_conv",))
        _add("gdn", "gated_delta_net", "compute_attn", ("qkv_conv",), ("attn_out",))
        _add("o_proj", "o_proj", "compute_gemm", ("attn_out",), ("proj_out",))
        if tp_size > 1:
            _add("ar_attn", "all_reduce", "comm", ("proj_out",), ("proj_ar",), group="tp")
            _add("res1", "residual_add", "compute_mem", ("h_in", "proj_ar"), ("h_mid",))
        else:
            _add("res1", "residual_add", "compute_mem", ("h_in", "proj_out"), ("h_mid",))
    else:
        # Standard GQA Transformer layer (Qwen3-0.6B, Qwen3-8B, Qwen3-30B-A3B, Qwen3.5 full-attn)
        _add("in_norm", "rms_norm", "compute_mem", ("h_in",), ("h_norm",))
        # Parallel same-phase projections sharing h_norm (merged into QKV GEMM by fusion pass!)
        qkv_phase = phase
        for p_name, out_name in (("q_proj", "q_raw"), ("k_proj", "k_raw"), ("v_proj", "v_raw")):
            nodes.append(
                L2OpNode(
                    node_id=p_name,
                    op_name=p_name,
                    kind="compute_gemm",
                    stream="s_compute",
                    inputs=("h_norm",),
                    outputs=(out_name,),
                    launch_time=ConstTime(qkv_phase),
                    phase_order=qkv_phase,
                    exposes_timeof=(timeof_policy == "no_fusion"),
                    attrs={"shared_input": "h_norm", "merge_group": "qkv"},
                )
            )
        phase += 1
        _add("q_norm", "q_norm", "compute_mem", ("q_raw",), ("q_n",))
        _add("k_norm", "k_norm", "compute_mem", ("k_raw",), ("k_n",),
             exposes=(timeof_policy == "mid_chain_k"))
        _add("rope_qk", "rope", "compute_mem", ("q_n", "k_n"), ("q_r", "k_r"),
             exposes=(timeof_policy == "mid_chain_k"))
        _add("k_store", "k_store", "compute_mem", ("k_r",), ("k_slice",),
             exposes=(timeof_policy == "mid_chain_k"))
        _add("v_store", "v_store", "compute_mem", ("v_raw",), ("kv_slice",),
             exposes=(timeof_policy in ("mid_chain_k", "layer_end_kv")))
        _add("paged_attn", "paged_attn", "compute_attn", ("q_r", "kv_slice"), ("attn_out",))
        _add("o_proj", "o_proj", "compute_gemm", ("attn_out",), ("proj_out",))
        if tp_size > 1:
            _add("ar_attn", "all_reduce", "comm", ("proj_out",), ("proj_ar",), group="tp")
            _add("res1", "residual_add", "compute_mem", ("h_in", "proj_ar"), ("h_mid",))
        else:
            _add("res1", "residual_add", "compute_mem", ("h_in", "proj_out"), ("h_mid",))

    # Post-attention norm + FFN / MoE
    _add("post_norm", "rms_norm", "compute_mem", ("h_mid",), ("h_ffn_in",))
    if arch_kind == "moe":
        _add("router", "linear", "compute_gemm", ("h_ffn_in",), ("router_logits",))
        if ep_size > 1:
            _add("a2a_dispatch", "all_to_all", "comm", ("h_ffn_in", "router_logits"), ("ep_in",), group="ep")
            _add("moe_gemm", "moe_ffn", "compute_gemm", ("ep_in",), ("ep_out",))
            _add("a2a_combine", "all_to_all", "comm", ("ep_out",), ("ffn_out",), group="ep")
        else:
            _add("moe_gemm", "moe_ffn", "compute_gemm", ("h_ffn_in", "router_logits"), ("ffn_out",))
    else:
        gu_phase = phase
        for p_name, out_name in (("gate_proj", "gate_raw"), ("up_proj", "up_raw")):
            nodes.append(
                L2OpNode(
                    node_id=p_name,
                    op_name=p_name,
                    kind="compute_gemm",
                    stream="s_compute",
                    inputs=("h_ffn_in",),
                    outputs=(out_name,),
                    launch_time=ConstTime(gu_phase),
                    phase_order=gu_phase,
                    exposes_timeof=(timeof_policy == "no_fusion"),
                    attrs={"shared_input": "h_ffn_in", "merge_group": "gate_up"},
                )
            )
        phase += 1
        _add("silu_mul", "silu_mul", "compute_mem", ("gate_raw", "up_raw"), ("act_out",))
        _add("down_proj", "down_proj", "compute_gemm", ("act_out",), ("ffn_raw",))
        if tp_size > 1:
            _add("ar_ffn", "all_reduce", "comm", ("ffn_raw",), ("ffn_out",), group="tp")
        else:
            # Rename output conceptually
            nodes[-1].outputs = ("ffn_out",)

    _add("res2", "residual_add", "compute_mem", ("h_mid", "ffn_out"), ("h_out",))

    # Optional layer-wise 1P1D KV transfer (G=1 streaming)
    if timeof_policy == "layer_end_kv" and arch_kind != "linear_attention":
        nodes.append(
            L2OpNode(
                node_id="kv_tx",
                op_name="copy",
                kind="copy",
                stream="s_transfer",
                inputs=("kv_slice",),
                outputs=("kv_dec_slice",),
                launch_time=ConstTime(phase),
                phase_order=phase,
                attrs={"reason": "1p1d_stream_g1"},
            )
        )
    return nodes


def lower_l1_to_l2(
    l1: L1Module,
    check_report: Optional[CheckReport] = None,
    *,
    timeof_policy: str = "full_fusion",
) -> L2Module:
    """Lower checked L1 Domain IR into L2 Unified Optimization IR."""
    hw = l1.hardware or L1Hardware(name="k500sm_default")
    c = l1.constants

    num_layers = int(c.get("L", 36))
    tp_size = int(c.get("TP", hw.num_devices if "tp_overlap" in l1.schedules else 1))
    ep_size = int(c.get("EP", hw.num_devices if "ep_overlap" in l1.schedules else 1))
    model_type = str(c.get("MODEL_ARCH", "qwen3_dense"))

    # If pd_stream schedule is present and policy not overridden, expose layer_end_kv
    if "pd_stream" in l1.schedules and timeof_policy == "full_fusion":
        g = l1.schedules["pd_stream"].granularity
        if g == 1:
            timeof_policy = "layer_end_kv"

    l2 = L2Module(
        name=l1.name,
        constants=dict(c),
        states=dict(l1.states),
        hardware=hw,
    )

    # Propagate flow parameters
    if l1.flows:
        fl = next(iter(l1.flows.values()))
        l2.schedule_plan.lead = fl.lead
    if "pd_stream" in l1.schedules:
        l2.schedule_plan.pd_stream_granularity = l1.schedules["pd_stream"].granularity

    # Host control nodes (single-table update + delta metadata pack)
    l2.host_nodes = [
        L2OpNode("host_admit", "single_table_admit_batch", "host", stream="host", phase_order=0),
        L2OpNode("host_pack", "delta_pack_h2d", "host", stream="host", inputs=("host_admit",), phase_order=1),
    ]

    # Compact repeated layer blocks (preserves O(L) compilation time!)
    if model_type == "qwen35_hybrid":
        full_interval = int(c.get("FULL_ATTN_INTERVAL", 4))
        lin_idx = tuple(i for i in range(num_layers) if (i + 1) % full_interval != 0)
        full_idx = tuple(i for i in range(num_layers) if (i + 1) % full_interval == 0)
        l2.layer_blocks.append(
            L2LayerBlock(
                name="linear_layers",
                layer_type="linear_attention",
                layer_indices=lin_idx,
                ops=_expand_standard_transformer_layer("linear_attention", tp_size, 1, timeof_policy),
            )
        )
        l2.layer_blocks.append(
            L2LayerBlock(
                name="full_attn_layers",
                layer_type="full_attention",
                layer_indices=full_idx,
                ops=_expand_standard_transformer_layer("dense", tp_size, 1, timeof_policy),
            )
        )
    elif model_type == "qwen3_moe":
        l2.layer_blocks.append(
            L2LayerBlock(
                name="moe_layers",
                layer_type="moe",
                layer_indices=tuple(range(num_layers)),
                ops=_expand_standard_transformer_layer("moe", tp_size, ep_size, timeof_policy),
            )
        )
    else:
        l2.layer_blocks.append(
            L2LayerBlock(
                name="dense_layers",
                layer_type="dense",
                layer_indices=tuple(range(num_layers)),
                ops=_expand_standard_transformer_layer("dense", tp_size, 1, timeof_policy),
            )
        )

    # Tail nodes: final RMSNorm -> LM Head GEMM -> Greedy Argmax Sample -> Emit
    l2.tail_nodes = [
        L2OpNode("final_norm", "rms_norm", "compute_mem", stream="s_compute", inputs=("h_out",), outputs=("h_final",), phase_order=100, exposes_timeof=(timeof_policy == "no_fusion")),
        L2OpNode("lm_head", "lm_head", "compute_gemm", stream="s_compute", inputs=("h_final",), outputs=("logits",), phase_order=101),
        L2OpNode("sample", "argmax", "compute_mem", stream="s_compute", inputs=("logits",), outputs=("next_tok",), phase_order=102, exposes_timeof=True),
    ]

    # Propagate static end-based leases from CheckReport
    if check_report:
        for res, linfo in check_report.leases.items():
            if linfo.reclaim_time is not None:
                l2.leases[res] = str(linfo.reclaim_time)

    return l2
