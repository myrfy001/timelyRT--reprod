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

import re
from typing import Any, Dict, List, Sequence, Tuple

from timely.formats import PagedFormat, RingFormat, SingletonFormat
from timelyrt.backends.descriptor import describe_backend
from timelyrt.ir.l2_unified import L2Buffer, L2MemoryPlan, L2Module
from timelyrt.semantics.translation_validator import derive_deployment_placement

_STD_LAYER_WEIGHTS = {
    "in_norm", "qkv_w", "q_w", "k_w", "v_w", "q_norm", "k_norm",
    "o_proj", "post_norm", "gate_up_w", "gate_w", "up_w", "down_proj",
}


def _eval_dim_expr(expr: str, mc: Dict[str, Any]) -> int:
    D = int(mc.get("D", 4096))
    I = int(mc.get("I", 12288))
    Hq = int(mc.get("Hq", 32))
    Hk = int(mc.get("Hk", 8))
    Dh = int(mc.get("Dh", 128))
    if expr == "CFG_D":
        return D
    if expr == "CFG_I":
        return I
    if expr == "(CFG_HQ * CFG_DH)":
        return Hq * Dh
    if expr == "(CFG_HK * CFG_DH)":
        return Hk * Dh
    if expr == "CFG_DH":
        return Dh
    return D


def infer_dense_layer_extra_specs(
    ops: Sequence[Any],
    mc: Dict[str, Any],
    *,
    layer_input: str = "h",
    tp: int = 1,
) -> Dict[str, Any]:
    """FV-Round 14: Model-agnostic SSA derivation of generic `compute_gemm` `(N, K)` dims,
    extra 1D norm / 2D GEMM layer weights, `has_post_norm`, and extra weight/scratch sizing.

    Shared by `host_kernel_coplan.py`, `emit_host_cpp.py`, and `translation_validator.py`
    so L2 memory planning, C++20 codegen/packing/prewarming, and formal validation agree exactly.
    """
    def _norm_op(o: Any) -> Dict[str, Any]:
        if isinstance(o, dict):
            return {
                "op_name": o.get("op_name", ""),
                "kind": o.get("kind", ""),
                "inputs": list(o.get("inputs", [])),
                "outputs": list(o.get("outputs", [])),
                "attrs": dict(o.get("attrs", {})),
                "fused_ops": list(o.get("fused_ops", [])),
            }
        return {
            "op_name": o.op_name,
            "kind": o.kind,
            "inputs": list(o.inputs),
            "outputs": list(o.outputs),
            "attrs": dict(o.attrs),
            "fused_ops": list(o.fused_ops),
        }

    norm_ops = [_norm_op(o) for o in ops]

    consumers_of: Dict[str, List[Tuple[str, int]]] = {}
    for op in norm_ops:
        subs = op["attrs"].get("sub_ops", [])
        if subs:
            for sub in subs:
                sname = sub.get("op_name", "")
                for ai, sym in enumerate(sub.get("inputs", [])):
                    consumers_of.setdefault(sym, []).append((sname, ai))
        else:
            oname = op["op_name"]
            for ai, sym in enumerate(op["inputs"]):
                consumers_of.setdefault(sym, []).append((oname, ai))

    sym_dim: Dict[str, str] = {layer_input: "CFG_D"}
    gemm_dims: Dict[int, Tuple[str, str]] = {}
    extra_weights_by_name: Dict[str, Dict[str, Any]] = {}
    has_post_norm = False
    dtype_bytes = 2

    tp_div = max(1, int(tp))

    def _reg_weight(w_raw: str, kind: str, n_expr: str, k_expr: str) -> None:
        nonlocal has_post_norm
        clean = re.sub(r"[^A-Za-z0-9_]", "_", w_raw)
        if clean == "post_norm":
            has_post_norm = True
            return
        if clean in _STD_LAYER_WEIGHTS:
            return
        n_val = _eval_dim_expr(n_expr, mc)
        k_val = _eval_dim_expr(k_expr, mc) if kind == "gemm_2d" else 1
        # 1D RMSNorm vectors are replicated on every TP rank; 2D extra GEMMs are sharded across TP
        nbytes = (n_val * k_val * dtype_bytes) if kind == "norm_1d" else ((n_val * k_val * dtype_bytes) // tp_div)
        if clean not in extra_weights_by_name:
            extra_weights_by_name[clean] = {
                "name": clean,
                "kind": kind,
                "n_expr": n_expr,
                "k_expr": k_expr,
                "n_val": n_val,
                "k_val": k_val,
                "bytes": nbytes,
            }

    known_gemms = {
        "qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_up_proj", "gate_proj", "up_proj", "down_proj",
    }

    for idx, op in enumerate(norm_ops):
        name = op["op_name"]
        kind = op["kind"]
        ins = op["inputs"]
        outs = op["outputs"]
        attrs = op["attrs"]
        subs = attrs.get("sub_ops", [])

        if subs:
            for sub in subs:
                sname = sub.get("op_name", "")
                sins = sub.get("inputs", [])
                souts = sub.get("outputs", [])
                sattrs = sub.get("attrs", {})
                if sname == "rms_norm":
                    in_d = sym_dim.get(sins[0], "CFG_D") if sins else "CFG_D"
                    _reg_weight(str(sattrs.get("weight", "post_norm")), "norm_1d", in_d, "1")
                    if souts:
                        sym_dim[souts[0]] = in_d
                elif sname == "residual_add":
                    if souts:
                        sym_dim[souts[0]] = "CFG_D"
                elif sname == "q_norm" and souts:
                    sym_dim[souts[0]] = "(CFG_HQ * CFG_DH)"
                elif sname == "k_norm" and souts:
                    sym_dim[souts[0]] = "(CFG_HK * CFG_DH)"
                elif sname == "rope":
                    if len(souts) >= 1:
                        sym_dim[souts[0]] = "(CFG_HQ * CFG_DH)"
                    if len(souts) >= 2:
                        sym_dim[souts[1]] = "(CFG_HK * CFG_DH)"
            continue

        if name == "rms_norm":
            in_d = sym_dim.get(ins[0], "CFG_D") if ins else "CFG_D"
            _reg_weight(str(attrs.get("weight", "in_norm" if idx == 0 else "post_norm")), "norm_1d", in_d, "1")
            if outs:
                sym_dim[outs[0]] = in_d
        elif name == "qkv_proj":
            if len(outs) >= 1:
                sym_dim[outs[0]] = "(CFG_HQ * CFG_DH)"
            if len(outs) >= 2:
                sym_dim[outs[1]] = "(CFG_HK * CFG_DH)"
            if len(outs) >= 3:
                sym_dim[outs[2]] = "(CFG_HK * CFG_DH)"
        elif name == "q_proj":
            if outs:
                sym_dim[outs[0]] = "(CFG_HQ * CFG_DH)"
        elif name in ("k_proj", "v_proj"):
            if outs:
                sym_dim[outs[0]] = "(CFG_HK * CFG_DH)"
        elif name == "q_norm":
            if outs:
                sym_dim[outs[0]] = "(CFG_HQ * CFG_DH)"
        elif name == "k_norm":
            if outs:
                sym_dim[outs[0]] = "(CFG_HK * CFG_DH)"
        elif name == "rope":
            if len(outs) >= 1:
                sym_dim[outs[0]] = "(CFG_HQ * CFG_DH)"
            if len(outs) >= 2:
                sym_dim[outs[1]] = "(CFG_HK * CFG_DH)"
        elif name == "paged_attn":
            if outs:
                sym_dim[outs[0]] = "(CFG_HQ * CFG_DH)"
        elif name in ("o_proj", "down_proj", "residual_add"):
            if outs:
                sym_dim[outs[0]] = "CFG_D"
        elif name == "gate_up_proj":
            for o in outs:
                sym_dim[o] = "CFG_I"
        elif name in ("gate_proj", "up_proj", "silu_mul", "gelu_mul"):
            if outs:
                sym_dim[outs[0]] = "CFG_I"
        elif kind == "compute_gemm" and name not in known_gemms:
            k_expr = sym_dim.get(ins[0], "CFG_D") if ins else "CFG_D"
            out_sym = outs[0] if outs else ""
            cons = consumers_of.get(out_sym, [])
            if any(cn in ("silu_mul", "gelu_mul", "down_proj") for cn, _ in cons):
                n_expr = "CFG_I"
            elif any(cn == "q_norm" or (cn in ("rope", "paged_attn") and ci == 0) for cn, ci in cons):
                n_expr = "(CFG_HQ * CFG_DH)"
            elif any(cn in ("k_norm", "k_store", "v_store") or (cn == "rope" and ci == 1) for cn, ci in cons):
                n_expr = "(CFG_HK * CFG_DH)"
            else:
                n_expr = "CFG_D"
            gemm_dims[idx] = (n_expr, k_expr)
            _reg_weight(str(attrs.get("weight", name)), "gemm_2d", n_expr, k_expr)
            if out_sym:
                sym_dim[out_sym] = n_expr

    extra_weights = list(extra_weights_by_name.values())
    extra_bytes_per_layer = sum(w["bytes"] for w in extra_weights)
    extra_act_hint = sum(1 for w in extra_weights if w["kind"] == "gemm_2d")
    return {
        "gemm_dims": gemm_dims,
        "extra_weights": extra_weights,
        "has_post_norm": has_post_norm or (not norm_ops),
        "extra_weights_bytes_per_layer": extra_bytes_per_layer,
        "extra_act_count_hint": extra_act_hint,
    }


def inspect_ssa_edges(
    ops: Sequence[Any],
    *,
    layer_input: str = "h",
) -> Dict[str, Any]:
    """FV-Round 15: Model-agnostic SSA edge inspector shared by TP, 1P1D, MoE, and Hybrid backends.

    Flattens fused sub-ops and recovers exact SSA dataflow edges:
      - `kv_mode`: `"normal"` (K<-k, V<-v), `"swap"` (K<-v, V<-k), `"dup_k"` (K<-k, V<-k), `"dup_v"` (K<-v, V<-v)
      - `attn_k_src` / `attn_v_src`: `"k"` or `"v"` cache pointer read by `paged_attn`
      - `res2_reads_orig_h`: True when the second `residual_add` consumes original layer input `h`
        instead of `h_mid` (requires out-of-place `act_res_mid` so `act_hidden` stays preserved!)
      - `post_attn_norm_w`, `pre_ffn_norm_w`, `post_ffn_norm_w`: Gemma4Norm-style 4-norm weights
      - `act_in0_role`, `act_in1_role`: ordered operands of non-commutative `silu_mul`/`gelu_mul`
      - `gdn_rec_state`, `gdn_conv_state`: ordered linear state names read by `gated_delta_net`
      - `unsupported_custom_ops`: non-standard compute_gemm ops not supported by fixed-skeleton multi-DCU backends
    """
    atoms: List[Dict[str, Any]] = []
    for o in ops:
        if isinstance(o, dict):
            attrs = dict(o.get("attrs", {}))
            subs = attrs.get("sub_ops", [])
            if subs:
                for s in subs:
                    atoms.append({
                        "op_name": str(s.get("op_name", "")),
                        "kind": str(s.get("kind", "")),
                        "inputs": list(s.get("inputs", [])),
                        "outputs": list(s.get("outputs", [])),
                        "attrs": dict(s.get("attrs", {})),
                    })
            else:
                atoms.append({
                    "op_name": str(o.get("op_name", "")),
                    "kind": str(o.get("kind", "")),
                    "inputs": list(o.get("inputs", [])),
                    "outputs": list(o.get("outputs", [])),
                    "attrs": attrs,
                })
        else:
            attrs = dict(o.attrs)
            subs = attrs.get("sub_ops", [])
            if subs:
                for s in subs:
                    atoms.append({
                        "op_name": str(s.get("op_name", "")),
                        "kind": str(s.get("kind", "")),
                        "inputs": list(s.get("inputs", [])),
                        "outputs": list(s.get("outputs", [])),
                        "attrs": dict(s.get("attrs", {})),
                    })
            else:
                atoms.append({
                    "op_name": str(o.op_name),
                    "kind": str(o.kind),
                    "inputs": list(o.inputs),
                    "outputs": list(o.outputs),
                    "attrs": attrs,
                })

    sym_role: Dict[str, str] = {}
    k_state_name = "K"
    v_state_name = "V_cache"
    k_store_role = "k"
    v_store_role = "v"
    attn_k_state: str | None = None
    attn_v_state: str | None = None
    gdn_rec_state: str | None = None
    gdn_conv_state: str | None = None

    in_norm_w = "in_norm"
    post_attn_norm_w: str | None = None
    pre_ffn_norm_w = "post_norm"
    post_ffn_norm_w: str | None = None

    res_ops: List[Tuple[List[str], List[str]]] = []
    o_proj_syms: set[str] = set()
    down_proj_syms: set[str] = set()
    sym_to_gu: Dict[str, str] = {}
    act_in0_role, act_in1_role = "gate", "up"
    saw_res1 = False
    saw_o_proj = False
    saw_down_proj = False
    has_qknorm = False
    has_gelu = False

    known_ops = {
        "rms_norm", "qkv_proj", "q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "qk_norm",
        "rope", "k_store", "v_store", "paged_attn", "o_proj", "residual_add", "all_reduce",
        "copy", "gate_up_proj", "gate_proj", "up_proj", "silu_mul", "gelu_mul", "down_proj",
        "router", "moe_permute", "all_to_all", "moe_ffn", "moe_unpermute",
        "gdn_in_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
        "conv1d_ring", "gated_delta_net",
    }
    unsupported_custom_ops: List[str] = []

    for a in atoms:
        on = a["op_name"]
        ins = a["inputs"]
        outs = a["outputs"]
        attrs = a["attrs"]

        if on not in known_ops and on:
            unsupported_custom_ops.append(on)

        if on == "qkv_proj":
            if len(outs) >= 1:
                sym_role[outs[0]] = "q"
            if len(outs) >= 2:
                sym_role[outs[1]] = "k"
            if len(outs) >= 3:
                sym_role[outs[2]] = "v"
        elif on == "q_proj" and outs:
            sym_role[outs[0]] = "q"
        elif on == "k_proj" and outs:
            sym_role[outs[0]] = "k"
        elif on == "v_proj" and outs:
            sym_role[outs[0]] = "v"
        elif on == "q_norm":
            has_qknorm = True
            if outs:
                sym_role[outs[0]] = sym_role.get(ins[0], "q") if ins else "q"
        elif on == "k_norm":
            has_qknorm = True
            if outs:
                sym_role[outs[0]] = sym_role.get(ins[0], "k") if ins else "k"
        elif on == "rope":
            if len(outs) >= 1:
                sym_role[outs[0]] = sym_role.get(ins[0], "q") if len(ins) >= 1 else "q"
            if len(outs) >= 2:
                sym_role[outs[1]] = sym_role.get(ins[1], "k") if len(ins) >= 2 else "k"
        elif on == "k_store":
            k_state_name = str(attrs.get("state", k_state_name))
            if ins:
                k_store_role = sym_role.get(ins[0], "k")
        elif on == "v_store":
            v_state_name = str(attrs.get("state", v_state_name))
            if ins:
                v_store_role = sym_role.get(ins[0], "v")
        elif on == "paged_attn":
            attn_k_state = attrs.get("k_state")
            attn_v_state = attrs.get("v_state")
        elif on == "gated_delta_net":
            gdn_rec_state = attrs.get("rec_state")
            gdn_conv_state = attrs.get("conv_state")
        elif on == "o_proj":
            saw_o_proj = True
            if outs:
                o_proj_syms.add(outs[0])
        elif on == "down_proj":
            saw_down_proj = True
            if outs:
                down_proj_syms.add(outs[0])
        elif on == "all_reduce":
            if ins and outs:
                if ins[0] in o_proj_syms:
                    o_proj_syms.add(outs[0])
                if ins[0] in down_proj_syms:
                    down_proj_syms.add(outs[0])
        elif on == "rms_norm":
            w_nm = re.sub(r"[^A-Za-z0-9_]", "_", str(attrs.get("weight", "post_norm")))
            in_sym = ins[0] if ins else ""
            if in_sym == layer_input and not saw_o_proj:
                in_norm_w = w_nm
            elif saw_o_proj and not saw_res1 and in_sym in o_proj_syms:
                post_attn_norm_w = w_nm
            elif saw_down_proj and in_sym in down_proj_syms:
                post_ffn_norm_w = w_nm
            elif saw_res1 and not saw_down_proj:
                pre_ffn_norm_w = w_nm
        elif on == "residual_add":
            res_ops.append((ins, outs))
            if not saw_res1:
                saw_res1 = True
        elif on == "gate_proj" and outs:
            sym_to_gu[outs[0]] = "gate"
        elif on == "up_proj" and outs:
            sym_to_gu[outs[0]] = "up"
        elif on == "gate_up_proj" and len(outs) >= 2:
            sym_to_gu[outs[0]] = "gate"
            sym_to_gu[outs[1]] = "up"
        elif on in ("silu_mul", "gelu_mul"):
            if on == "gelu_mul":
                has_gelu = True
            if len(ins) >= 2:
                act_in0_role = sym_to_gu.get(ins[0], "gate")
                act_in1_role = sym_to_gu.get(ins[1], "up")

    if k_store_role == "k" and v_store_role == "v":
        kv_mode = "normal"
    elif k_store_role == "v" and v_store_role == "k":
        kv_mode = "swap"
    elif k_store_role == "k" and v_store_role == "k":
        kv_mode = "dup_k"
    else:
        kv_mode = "dup_v"

    attn_k_src = "v" if (attn_k_state and attn_k_state == v_state_name and attn_k_state != k_state_name) else "k"
    attn_v_src = "k" if (attn_v_state and attn_v_state == k_state_name and attn_v_state != v_state_name) else "v"

    res2_reads_orig_h = False
    if len(res_ops) >= 2:
        r1_outs = set(res_ops[0][1])
        r2_ins = set(res_ops[1][0])
        if layer_input in r2_ins and not (r1_outs & r2_ins):
            res2_reads_orig_h = True

    return {
        "kv_mode": kv_mode,
        "k_state_name": k_state_name,
        "v_state_name": v_state_name,
        "attn_k_src": attn_k_src,
        "attn_v_src": attn_v_src,
        "res2_reads_orig_h": res2_reads_orig_h,
        "in_norm_w": in_norm_w,
        "post_attn_norm_w": post_attn_norm_w,
        "pre_ffn_norm_w": pre_ffn_norm_w,
        "post_ffn_norm_w": post_ffn_norm_w,
        "has_qknorm": has_qknorm or (not atoms),
        "has_gelu": has_gelu,
        "act_in0_role": act_in0_role,
        "act_in1_role": act_in1_role,
        "gdn_rec_state": gdn_rec_state,
        "gdn_conv_state": gdn_conv_state,
        "unsupported_custom_ops": unsupported_custom_ops,
    }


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
        layer0_ops_w = l2.layer_blocks[0].ops if l2.layer_blocks else []
        extra_spec = infer_dense_layer_extra_specs(layer0_ops_w, c, tp=tp)
        layer_w = (D * (Hq + 2 * Hk) * Dh // tp + (Hq * Dh // tp) * D + 3 * D * (I // tp)) * dtype_bytes
        layer_w += extra_spec["extra_weights_bytes_per_layer"]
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
    if model_arch not in ("qwen3_moe", "qwen35_hybrid"):
        extra_act_cnt = int(infer_dense_layer_extra_specs(layer0_ops, c)["extra_act_count_hint"])
        max_extra_dim = max(D, I, Hq * Dh, Hk * Dh)
        for ek in range(extra_act_cnt):
            scratch_bufs.append(
                L2Buffer(
                    f"act_ssa_extra_{ek}",
                    "bf16",
                    max_toks * max_extra_dim * dtype_bytes,
                    "hbm_scratch",
                    1,
                    birth_phase=1,
                    death_phase=10,
                )
            )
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
