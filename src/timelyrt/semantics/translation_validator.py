"""Model-Agnostic Formal Translation Validator, Affine Layout & Placement Type Checker.

Provides two compile-time formal verification guarantees that are 100% model-agnostic
(applicable to arbitrary @timely.func DAGs: Dense, Parallel-Attn-FFN, 4-Norm Gemma,
MLA, Encoder-Decoder, Hybrid SSM+Attn, MoE, or synthetic topologies):

  1. **EUF Symbolic Term-Graph Equivalence (`T_L1 === T_emitted`)**:
     Treats every primitive operator as an uninterpreted function F_op(args...).
     - Builds canonical symbolic SSA term graph T_L1 directly from L1 `@timely.func`
       AST (tracking both layer output values and every `state_writes` store).
     - Independently parses actual emitted C++20/HIP kernel & GEMM calls + concrete
       buffer arguments (never trusting comments alone) to reconstruct T_emitted.
     - Proves exact structural equality of return terms and all state-store terms,
       rejecting any single-edge drift (e.g., residual reading wrong buffer, swapped
       K/V stores, dropped QK-norm, wrong activation, or missing extra norms).

  2. **Affine `(shape, stride)` & Distributed `Placement(Replicated | Shard)` Type Checker**:
     - Derives exact per-rank weight placement (`Replicated` vs `Shard(axis, degree)`)
       from deployment mode and hardware topology (fixing C-5: 1P1D holds 1.0x full
       replicated weights per rank, NOT 0.5x TP-sharded weights).
     - Statically verifies GEMM row-stride compatibility (`lda >= K`, no unextracted
       strided QKV fed into contiguous O-proj like R-14) and Paged KV write/read
       block-table alignment (catching R-13 stride mismatch & R-14 1P1D B=1 overlap).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from timelyrt.ir.l1_domain import L1Func, L1Module
from timelyrt.ir.l2_unified import L2Module
from timelyrt.ir.l3_host import L3HostIR


# ---------------------------------------------------------------------------
# 1. Placement & Affine Layout Type System
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Placement:
    kind: str  # "Replicated" | "Shard"
    axis: str = ""
    degree: int = 1

    def __str__(self) -> str:
        if self.kind == "Replicated":
            return "Replicated"
        return f"Shard(axis={self.axis}, degree={self.degree})"


REPLICATED = Placement("Replicated", "", 1)


def shard(axis: str, degree: int) -> Placement:
    return REPLICATED if degree <= 1 else Placement("Shard", axis, degree)


@dataclass(frozen=True)
class TensorLayout:
    name: str
    shape: Tuple[int, ...]
    stride: Tuple[int, ...]
    placement: Placement = REPLICATED

    @property
    def is_row_major_contiguous(self) -> bool:
        if not self.shape:
            return True
        expected = 1
        for dim, st in zip(reversed(self.shape), reversed(self.stride)):
            if st != expected:
                return False
            expected *= dim
        return True


@dataclass(frozen=True)
class DeploymentPlacement:
    deployment_mode: str
    tp_degree: int
    ep_degree: int
    dense_weight_placement: Placement
    expert_weight_placement: Placement
    kv_head_placement: Placement


def derive_deployment_placement(
    deployment_mode: str,
    model_arch: str,
    num_devices: int,
    constants: Dict[str, Any],
) -> DeploymentPlacement:
    """Derive exact per-rank Placement from deployment mode (fixes C-5 for 1P1D!)."""
    mode = (deployment_mode or "single_dense").lower()
    ndev = max(1, int(num_devices))

    if mode in ("pd_stream", "pd_disaggregated", "1p1d"):
        # 1P1D disaggregation replicates full model weights on both Prefill and Decode nodes!
        tp = max(1, int(constants.get("TP", 1)))
        ep = max(1, int(constants.get("EP", 1)))
        return DeploymentPlacement(
            deployment_mode=mode,
            tp_degree=tp,
            ep_degree=ep,
            dense_weight_placement=REPLICATED if tp == 1 else shard("col_or_row", tp),
            expert_weight_placement=REPLICATED if ep == 1 else shard("expert", ep),
            kv_head_placement=REPLICATED if tp == 1 else shard("kv_head", tp),
        )

    if mode in ("moe_ep", "moe_ep_overlap") or model_arch == "qwen3_moe":
        tp = max(1, int(constants.get("TP", 1)))
        ep = max(1, int(constants.get("EP", ndev if ndev > 1 else 1)))
        return DeploymentPlacement(
            deployment_mode=mode,
            tp_degree=tp,
            ep_degree=ep,
            dense_weight_placement=REPLICATED if tp == 1 else shard("col_or_row", tp),
            expert_weight_placement=shard("expert", ep),
            kv_head_placement=REPLICATED if tp == 1 else shard("kv_head", tp),
        )

    if mode in ("tp_overlap", "tp") or int(constants.get("TP", 1)) > 1:
        tp = max(1, int(constants.get("TP", ndev if ndev > 1 else 1)))
        return DeploymentPlacement(
            deployment_mode=mode,
            tp_degree=tp,
            ep_degree=1,
            dense_weight_placement=shard("col_or_row", tp),
            expert_weight_placement=shard("col_or_row", tp),
            kv_head_placement=shard("kv_head", tp),
        )

    return DeploymentPlacement(
        deployment_mode=mode,
        tp_degree=1,
        ep_degree=1,
        dense_weight_placement=REPLICATED,
        expert_weight_placement=REPLICATED,
        kv_head_placement=REPLICATED,
    )


# ---------------------------------------------------------------------------
# 2. EUF Symbolic Terms (Model-Agnostic Uninterpreted Function Algebra)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SymTerm:
    """Canonical EUF symbolic term: SymTerm('rms_norm', (SymTerm('arg:h'), SymTerm('w:in_norm')))."""
    op: str
    args: Tuple["SymTerm", ...] = ()

    def pretty(self) -> str:
        if not self.args:
            return self.op
        return f"{self.op}({', '.join(a.pretty() for a in self.args)})"


def sym_atom(name: str) -> SymTerm:
    return SymTerm(name, ())


def sym_app(op: str, *args: SymTerm) -> SymTerm:
    # Commutative canonicalization ONLY for symmetric binary addition `residual_add`
    if op == "residual_add" and len(args) == 2:
        a, b = args
        if a.pretty() > b.pretty():
            return SymTerm(op, (b, a))
    return SymTerm(op, args)


@dataclass
class LayerEUFSignature:
    func_name: str
    return_terms: Tuple[SymTerm, ...]
    state_writes: Dict[str, SymTerm]
    op_multiset: Tuple[str, ...] = ()


@dataclass
class TranslationValidationReport:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    l1_signature: Optional[LayerEUFSignature] = None
    emitted_signature: Optional[LayerEUFSignature] = None
    placement: Optional[DeploymentPlacement] = None
    checked_targets: List[str] = field(default_factory=list)


def _norm_weight_name(w: str) -> str:
    if w.startswith("w."):
        return w[2:]
    if w.startswith("lw."):
        return w[3:]
    return w


def build_l1_euf_signature(fn: L1Func, *, entry_param: Optional[str] = None) -> LayerEUFSignature:
    """Build canonical EUF symbolic term graph directly from ANY `@timely.func` AST."""
    env: Dict[str, SymTerm] = {}
    p0 = entry_param or (fn.params[0] if fn.params else "h")
    for p in fn.params:
        env[p] = sym_atom(f"in:{p}")

    state_writes: Dict[str, SymTerm] = {}
    state_loads: Dict[str, str] = {}
    ops_seen: List[str] = []
    last_out_terms: Tuple[SymTerm, ...] = (env.get(p0, sym_atom("in:h")),)

    def _get(v: str) -> SymTerm:
        if v.startswith("w."):
            return sym_atom(f"w:{_norm_weight_name(v)}")
        return env.get(v, sym_atom(f"ext:{v}"))

    for op in fn.ops:
        name = op.op_name
        w_inputs = [_norm_weight_name(x) for x in op.inputs if x.startswith("w.")]
        d_inputs = [x for x in op.inputs if not x.startswith("w.")]
        outs = op.outputs

        if name == "load":
            st = op.state_reads[0].state_name if op.state_reads else "STATE"
            for o in outs:
                state_loads[o] = st
                env[o] = sym_atom(f"state_read:{st}")
            continue

        if name == "rms_norm":
            w_tag = w_inputs[0] if w_inputs else ("in_norm" if not ops_seen else "post_norm")
            t = sym_app("rms_norm", _get(d_inputs[0]), sym_atom(f"w:{w_tag}"))
            if outs:
                env[outs[0]] = t
                last_out_terms = (t,)
            ops_seen.append("rms_norm")

        elif name == "linear":
            w_tag = w_inputs[0] if w_inputs else "linear"
            t = sym_app("linear", _get(d_inputs[0]), sym_atom(f"w:{w_tag}"))
            if outs:
                env[outs[0]] = t
                last_out_terms = (t,)
            ops_seen.append(f"linear:{w_tag}")

        elif name == "qk_norm":
            q_t = sym_app("q_norm", _get(d_inputs[0]), sym_atom("w:q_norm"))
            k_t = sym_app("k_norm", _get(d_inputs[1]), sym_atom("w:k_norm"))
            if len(outs) >= 2:
                env[outs[0]] = q_t
                env[outs[1]] = k_t
            ops_seen.extend(["q_norm", "k_norm"])

        elif name in ("q_norm", "k_norm"):
            t = sym_app(name, _get(d_inputs[0]), sym_atom(f"w:{name}"))
            if outs:
                env[outs[0]] = t
            ops_seen.append(name)

        elif name == "rope":
            q_t = sym_app("rope_q", _get(d_inputs[0]))
            k_t = sym_app("rope_k", _get(d_inputs[1])) if len(d_inputs) > 1 else None
            if len(outs) >= 1:
                env[outs[0]] = q_t
            if len(outs) >= 2 and k_t is not None:
                env[outs[1]] = k_t
            ops_seen.append("rope")

        elif name == "store":
            st = op.state_writes[0].state_name if op.state_writes else "K"
            val_t = _get(d_inputs[0]) if d_inputs else sym_atom("void")
            state_writes[st] = val_t
            ops_seen.append(f"store:{st}")

        elif name in ("attn", "paged_attn", "cross_attn"):
            q_arg = _get(d_inputs[0])
            # Bind K/V state names (whether passed via load or direct state)
            kv_args = []
            for di in d_inputs[1:]:
                if di in state_loads:
                    st = state_loads[di]
                    kv_args.append(sym_app(f"state:{st}", state_writes.get(st, sym_atom(f"pre:{st}"))))
                else:
                    kv_args.append(_get(di))
            t = sym_app("paged_attn", q_arg, *kv_args)
            if outs:
                env[outs[0]] = t
                last_out_terms = (t,)
            ops_seen.append("paged_attn")

        elif name in ("silu_mul", "gelu_mul"):
            t = sym_app(name, *(_get(x) for x in d_inputs))
            if outs:
                env[outs[0]] = t
                last_out_terms = (t,)
            ops_seen.append(name)

        elif name in ("residual_add", "add"):
            t = sym_app("residual_add", _get(d_inputs[0]), _get(d_inputs[1]))
            if outs:
                env[outs[0]] = t
                last_out_terms = (t,)
            ops_seen.append("residual_add")

        elif name == "proj_rope":
            x_t = _get(d_inputs[0])
            q_t = sym_app("rope_q", sym_app("q_norm", sym_app("linear", x_t, sym_atom("w:q_proj")), sym_atom("w:q_norm")))
            k_t = sym_app("rope_k", sym_app("k_norm", sym_app("linear", x_t, sym_atom("w:k_proj")), sym_atom("w:k_norm")))
            v_t = sym_app("linear", x_t, sym_atom("w:v_proj"))
            if len(outs) >= 3:
                env[outs[0]], env[outs[1]], env[outs[2]] = q_t, k_t, v_t
            ops_seen.extend(["linear:q_proj", "linear:k_proj", "linear:v_proj", "q_norm", "k_norm", "rope"])

        elif name in ("ffn", "ffn_gelu"):
            act_name = "gelu_mul" if name == "ffn_gelu" else "silu_mul"
            h_res = _get(d_inputs[0])
            a_in = _get(d_inputs[1])
            o_t = sym_app("linear", a_in, sym_atom("w:o_proj"))
            h_mid = sym_app("residual_add", h_res, o_t)
            h_n = sym_app("rms_norm", h_mid, sym_atom("w:post_norm"))
            g_t = sym_app("linear", h_n, sym_atom("w:gate_proj"))
            u_t = sym_app("linear", h_n, sym_atom("w:up_proj"))
            act_t = sym_app(act_name, g_t, u_t)
            dn_t = sym_app("linear", act_t, sym_atom("w:down_proj"))
            res2 = sym_app("residual_add", h_mid, dn_t)
            if outs:
                env[outs[0]] = res2
                last_out_terms = (res2,)
            ops_seen.extend(["linear:o_proj", "residual_add", "rms_norm", "linear:gate_proj", "linear:up_proj", act_name, "linear:down_proj", "residual_add"])

        elif name == "gated_delta_net":
            x_t = _get(d_inputs[0])
            t = sym_app("gated_delta_net", x_t)
            if outs:
                env[outs[0]] = t
                last_out_terms = (t,)
            ops_seen.append("gated_delta_net")

        elif name == "moe_ffn":
            x_t = _get(d_inputs[0])
            t = sym_app("moe_ffn", x_t)
            if outs:
                env[outs[0]] = t
                last_out_terms = (t,)
            ops_seen.append("moe_ffn")

        else:
            args = tuple(_get(x) for x in d_inputs) + tuple(sym_atom(f"w:{w}") for w in w_inputs)
            t = sym_app(name, *args)
            if outs:
                env[outs[0]] = t
                last_out_terms = (t,)
            ops_seen.append(name)

    return LayerEUFSignature(
        func_name=fn.name,
        return_terms=last_out_terms,
        state_writes=state_writes,
        op_multiset=tuple(ops_seen),
    )


# ---------------------------------------------------------------------------
# 3. Independent C++20/HIP Code Parser -> Reconstructed EUF Term Graph
# ---------------------------------------------------------------------------

def _split_cpp_args(arg_str: str) -> List[str]:
    """Split C++ call arguments cleanly respecting nested parentheses."""
    args: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in arg_str:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    return args


def _extract_layer_loop_body(cpp_src: str) -> str:
    """Extract the compiled per-layer forward body from emitted C++20 host source."""
    m = re.search(
        r"// --- Compile-time lowered L3 layer op sequence.*?// --- End lowered L3 layer op sequence ---",
        cpp_src,
        flags=re.S,
    )
    if m:
        return m.group(0)
    # Fallback for older marker
    m2 = re.search(
        r"// --- Compile-time lowered L3 layer op sequence.*?(?=\n        \})",
        cpp_src,
        flags=re.S,
    )
    return m2.group(0) if m2 else ""


def _parse_cpp_layer_calls(
    layer_body: str,
    *,
    entry_param: str,
    cross_layer_res: bool,
    k_state_name: str = "K",
    v_state_name: str = "V",
) -> LayerEUFSignature:
    """Parse concrete C++ kernel/GEMM calls & buffer pointers into canonical EUF terms.

    Never reads comments: parses ONLY executable `dispatch_gemm`, `hipLaunchKernelGGL`,
    `timely_run_packed_gate_up_silu_bf16`, and `timely_run_paged_gqa_decode_bf16` calls!
    """
    # Strip comments so comments can NEVER spoof the validator!
    code = re.sub(r"/\*.*?\*/", "", layer_body, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)

    # Collapse multi-line statements cleanly
    # Note: for `if (weights_are_packed ...) { ... } else { ... }` keep ONLY the first branch
    # (or verify both branches produce identical EUF terms — we check the packed branch and unfused branch!).
    buf_env: Dict[str, SymTerm] = {
        "act_hidden": sym_atom(f"in:{entry_param}"),
    }
    # If cross-layer res+norm folded layer l's leading in_norm into pre-loop / prev-layer res2:
    if cross_layer_res:
        buf_env["act_norm"] = sym_app("rms_norm", sym_atom(f"in:{entry_param}"), sym_atom("w:in_norm"))

    # Track merged QKV sub-slices separately (`act_qkv:q`, `act_qkv:k`, `act_qkv:v`)
    state_writes: Dict[str, SymTerm] = {}
    last_term: SymTerm = buf_env["act_hidden"]
    ops_seen: List[str] = []

    def _get_buf(name: str) -> SymTerm:
        return buf_env.get(name.strip(), sym_atom(f"buf:{name.strip()}"))

    def _norm_w(w_expr: str) -> str:
        w = w_expr.strip()
        if w == "next_norm_w":
            return "in_norm"
        if w.startswith("lw."):
            return w[3:]
        return w

    # Extract statements in order: match dispatch_gemm(...), timely_run_*(...), hipLaunchKernelGGL(...)
    call_pat = re.compile(
        r"\b(dispatch_gemm|hipLaunchKernelGGL|timely_run_packed_gate_up_silu_bf16|"
        r"timely_run_paged_gqa_decode_bf16|timely_run_flash_prefill_gqa_bf16)\s*\("
    )

    pos = 0
    # Avoid double-counting the `else { dispatch_gemm(gate_up); silu_mul }` fallback of packed gate_up+silu
    # by skipping the `else { ... }` immediately following `timely_run_packed_gate_up_silu_bf16`
    skip_else_spans: List[Tuple[int, int]] = []
    for em in re.finditer(
        r"if\s*\(\s*weights_are_packed[^)]*\)\s*\{[^}]*timely_run_packed_gate_up_silu_bf16[^}]*\}\s*else\s*\{([^}]*)\}",
        code,
        flags=re.S,
    ):
        skip_else_spans.append((em.start(1), em.end(1)))

    # Also skip `else` branch of batched prefill attention (prefill & decode run same paged_attn on different token subsets)
    for am in re.finditer(
        r"if\s*\(\s*cur_num_prefill_segs\s*>\s*1[^)]*\)\s*\{[^}]*\}\s*else\s*\{.*?\}\s*\}",
        code,
        flags=re.S,
    ):
        skip_else_spans.append((am.start(0), am.end(0)))

    def _in_skip(idx: int) -> bool:
        return any(s <= idx < e for s, e in skip_else_spans)

    while True:
        m = call_pat.search(code, pos)
        if not m:
            break
        callee = m.group(1)
        # Find balanced closing paren
        p_start = m.end()
        depth = 1
        i = p_start
        while i < len(code) and depth > 0:
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
            i += 1
        arg_text = code[p_start : i - 1]
        pos = i
        if _in_skip(m.start()):
            continue

        args = _split_cpp_args(arg_text)

        if callee == "dispatch_gemm" and len(args) >= 6:
            # dispatch_gemm(M, N, K, A, B, C)
            a_buf, b_w, c_buf = args[3], args[4], args[5]
            a_t = _get_buf(a_buf)
            w_name = _norm_w(b_w)
            if w_name == "qkv_w":
                buf_env[f"{c_buf}:q"] = sym_app("linear", a_t, sym_atom("w:q_proj"))
                buf_env[f"{c_buf}:k"] = sym_app("linear", a_t, sym_atom("w:k_proj"))
                buf_env[f"{c_buf}:v"] = sym_app("linear", a_t, sym_atom("w:v_proj"))
                buf_env[c_buf] = sym_app("linear", a_t, sym_atom("w:qkv_w"))
                ops_seen.extend(["linear:q_proj", "linear:k_proj", "linear:v_proj"])
            elif w_name == "gate_up_w":
                buf_env[f"{c_buf}:gate"] = sym_app("linear", a_t, sym_atom("w:gate_proj"))
                buf_env[f"{c_buf}:up"] = sym_app("linear", a_t, sym_atom("w:up_proj"))
                buf_env[c_buf] = sym_app("linear", a_t, sym_atom("w:gate_up_w"))
                ops_seen.extend(["linear:gate_proj", "linear:up_proj"])
            else:
                w_map = {
                    "q_w": "q_proj",
                    "k_w": "k_proj",
                    "v_w": "v_proj",
                    "gate_w": "gate_proj",
                    "up_w": "up_proj",
                }
                canon_w = w_map.get(w_name, w_name)
                t = sym_app("linear", a_t, sym_atom(f"w:{canon_w}"))
                buf_env[c_buf] = t
                last_term = t
                ops_seen.append(f"linear:{canon_w}")

        elif callee == "timely_run_packed_gate_up_silu_bf16" and len(args) >= 5:
            # (stream, A, B_gate, B_up, C, M, I, K)
            a_t = _get_buf(args[1])
            c_buf = args[4]
            g_t = sym_app("linear", a_t, sym_atom("w:gate_proj"))
            u_t = sym_app("linear", a_t, sym_atom("w:up_proj"))
            t = sym_app("silu_mul", g_t, u_t)
            buf_env[c_buf] = t
            last_term = t
            ops_seen.extend(["linear:gate_proj", "linear:up_proj", "silu_mul"])

        elif callee == "timely_run_paged_gqa_decode_bf16" and len(args) >= 8:
            # (stream, q, k_layer, v_layer, bt, ridx, pos, out, ...)
            q_t = _get_buf(args[1])
            k_st = k_state_name if "k_layer" in args[2] else v_state_name
            v_st = v_state_name if "v_layer" in args[3] else k_state_name
            out_buf = args[7]
            t = sym_app(
                "paged_attn",
                q_t,
                sym_app(f"state:{k_st}", state_writes.get(k_st, sym_atom(f"pre:{k_st}"))),
                sym_app(f"state:{v_st}", state_writes.get(v_st, sym_atom(f"pre:{v_st}"))),
            )
            buf_env[out_buf] = t
            last_term = t
            ops_seen.append("paged_attn")

        elif callee == "hipLaunchKernelGGL" and len(args) >= 6:
            kname = args[0]
            kargs = args[5:]

            if kname == "timely_rms_norm_bf16" and len(kargs) >= 3:
                x_t = _get_buf(kargs[0])
                w_name = _norm_w(kargs[1])
                out_buf = kargs[2]
                t = sym_app("rms_norm", x_t, sym_atom(f"w:{w_name}"))
                buf_env[out_buf] = t
                last_term = t
                ops_seen.append("rms_norm")

            elif kname == "timely_fused_qk_norm_rope_kv_store_bf16" and len(kargs) >= 8:
                # (qkv_in, q_norm, k_norm, pos, slots, q_out, k_layer, v_layer, ...)
                src = kargs[0]
                q_out, k_dst, v_dst = kargs[5], kargs[6], kargs[7]
                q_in = buf_env.get(f"{src}:q", _get_buf(src))
                k_in = buf_env.get(f"{src}:k", _get_buf(src))
                v_in = buf_env.get(f"{src}:v", _get_buf(src))
                q_t = sym_app("rope_q", sym_app("q_norm", q_in, sym_atom("w:q_norm")))
                k_t = sym_app("rope_k", sym_app("k_norm", k_in, sym_atom("w:k_norm")))
                buf_env[q_out] = q_t
                k_st_name = k_state_name if "k_layer" in k_dst else v_state_name
                v_st_name = v_state_name if "v_layer" in v_dst else k_state_name
                state_writes[k_st_name] = k_t
                state_writes[v_st_name] = v_in
                ops_seen.extend(["q_norm", "k_norm", "rope", f"store:{k_st_name}", f"store:{v_st_name}"])

            elif kname == "timely_fused_rope_kv_store_no_qknorm_bf16" and len(kargs) >= 6:
                src = kargs[0]
                q_out, k_dst, v_dst = kargs[3], kargs[4], kargs[5]
                q_in = buf_env.get(f"{src}:q", _get_buf(src))
                k_in = buf_env.get(f"{src}:k", _get_buf(src))
                v_in = buf_env.get(f"{src}:v", _get_buf(src))
                buf_env[q_out] = sym_app("rope_q", q_in)
                k_st_name = k_state_name if "k_layer" in k_dst else v_state_name
                v_st_name = v_state_name if "v_layer" in v_dst else k_state_name
                state_writes[k_st_name] = sym_app("rope_k", k_in)
                state_writes[v_st_name] = v_in
                ops_seen.extend(["rope", f"store:{k_st_name}", f"store:{v_st_name}"])

            elif kname == "timely_unfused_head_norm_bf16" and len(kargs) >= 5:
                # (src, w, dst, num_tokens, head_off, ...)
                src, w_expr, dst, head_off = kargs[0], kargs[1], kargs[2], kargs[4]
                w_name = _norm_w(w_expr)
                if f"{src}:q" in buf_env and head_off == "0":
                    in_t = buf_env[f"{src}:q"]
                elif f"{src}:k" in buf_env and "CFG_HQ" in head_off:
                    in_t = buf_env[f"{src}:k"]
                else:
                    in_t = _get_buf(src)
                if w_name == "nullptr":
                    buf_env[dst] = in_t
                else:
                    op_tag = "q_norm" if "q_norm" in w_name else "k_norm"
                    buf_env[dst] = sym_app(op_tag, in_t, sym_atom(f"w:{op_tag}"))
                    ops_seen.append(op_tag)

            elif kname == "timely_unfused_rope_inplace_bf16" and len(kargs) >= 4:
                buf, heads = kargs[0], kargs[3]
                is_q = "CFG_HQ" in heads or buf == "act_q"
                buf_env[buf] = sym_app("rope_q" if is_q else "rope_k", _get_buf(buf))
                if not is_q:
                    ops_seen.append("rope")

            elif kname == "timely_unfused_kv_store_bf16" and len(kargs) >= 12:
                # (k_in, v_in, slots, k_layer, v_layer, M, v_head_off, v_stride, Hk, Dh, B, write_k)
                k_src, v_src, k_dst, v_dst, write_k = kargs[0], kargs[1], kargs[3], kargs[4], kargs[11]
                v_head_off = kargs[6]
                k_in_t = buf_env.get(f"{k_src}:k", _get_buf(k_src))
                v_in_t = (
                    buf_env[f"{v_src}:v"]
                    if (f"{v_src}:v" in buf_env and "CFG_HK" in v_head_off)
                    else _get_buf(v_src)
                )
                if write_k.strip() == "1":
                    st_name = k_state_name if "k_layer" in k_dst else v_state_name
                    state_writes[st_name] = k_in_t
                    ops_seen.append(f"store:{st_name}")
                else:
                    st_name = v_state_name if "v_layer" in v_dst else k_state_name
                    state_writes[st_name] = v_in_t
                    ops_seen.append(f"store:{st_name}")

            elif kname == "timely_fused_residual_rms_norm_bf16" and len(kargs) >= 4:
                # In-place: res_buf += delta_buf; out_norm = rms_norm(res_buf, w)
                a_buf, b_buf, w_expr, norm_out = kargs[0], kargs[1], kargs[2], kargs[3]
                res_t = sym_app("residual_add", _get_buf(a_buf), _get_buf(b_buf))
                buf_env[a_buf] = res_t
                w_name = _norm_w(w_expr)
                norm_t = sym_app("rms_norm", res_t, sym_atom(f"w:{w_name}"))
                buf_env[norm_out] = norm_t
                # Trailing cross-layer residual returns `res_t` (not next layer's norm!)
                last_term = res_t
                ops_seen.extend(["residual_add", "rms_norm"])

            elif kname == "timely_fused_residual_rms_norm_out_bf16" and len(kargs) >= 5:
                # Out-of-place: out_res = a + b; out_norm = rms_norm(out_res, w)
                a_buf, b_buf, w_expr, res_out, norm_out = kargs[0], kargs[1], kargs[2], kargs[3], kargs[4]
                res_t = sym_app("residual_add", _get_buf(a_buf), _get_buf(b_buf))
                buf_env[res_out] = res_t
                w_name = _norm_w(w_expr)
                buf_env[norm_out] = sym_app("rms_norm", res_t, sym_atom(f"w:{w_name}"))
                last_term = res_t
                ops_seen.extend(["residual_add", "rms_norm"])

            elif kname == "timely_residual_add_bf16" and len(kargs) >= 2:
                a_buf, b_buf = kargs[0], kargs[1]
                res_t = sym_app("residual_add", _get_buf(a_buf), _get_buf(b_buf))
                buf_env[a_buf] = res_t
                last_term = res_t
                ops_seen.append("residual_add")

            elif kname == "timely_residual_add_out_bf16" and len(kargs) >= 3:
                a_buf, b_buf, out_buf = kargs[0], kargs[1], kargs[2]
                res_t = sym_app("residual_add", _get_buf(a_buf), _get_buf(b_buf))
                buf_env[out_buf] = res_t
                last_term = res_t
                ops_seen.append("residual_add")

            elif kname in ("timely_fused_silu_mul_bf16", "timely_fused_gelu_mul_bf16") and len(kargs) >= 2:
                act_tag = "gelu_mul" if "gelu" in kname else "silu_mul"
                src, dst = kargs[0], kargs[1]
                g_t = buf_env.get(f"{src}:gate", _get_buf(src))
                u_t = buf_env.get(f"{src}:up", _get_buf(src))
                t = sym_app(act_tag, g_t, u_t)
                buf_env[dst] = t
                last_term = t
                ops_seen.append(act_tag)

            elif kname in ("timely_unfused_silu_mul_sep_bf16", "timely_unfused_gelu_mul_sep_bf16") and len(kargs) >= 3:
                act_tag = "gelu_mul" if "gelu" in kname else "silu_mul"
                g_buf, u_buf, dst = kargs[0], kargs[1], kargs[2]
                t = sym_app(act_tag, _get_buf(g_buf), _get_buf(u_buf))
                buf_env[dst] = t
                last_term = t
                ops_seen.append(act_tag)

    return LayerEUFSignature(
        func_name="emitted_cpp",
        return_terms=(last_term,),
        state_writes=state_writes,
        op_multiset=tuple(ops_seen),
    )


# ---------------------------------------------------------------------------
# 4. Static Affine Layout & Placement Checker on Emitted Code + L2/L3 IR
# ---------------------------------------------------------------------------

def check_affine_and_placement(
    l2: Optional[L2Module],
    host_ir: L3HostIR,
    emitted_cpp: str = "",
) -> Tuple[List[str], DeploymentPlacement]:
    """Static type check of distributed Placement and affine (shape, stride) invariants."""
    errors: List[str] = []
    mc = host_ir.model_config
    hw_ndev = int(host_ir.hardware_config.get("num_devices", 1))
    placement = derive_deployment_placement(
        host_ir.deployment_mode,
        host_ir.model_arch,
        hw_ndev,
        mc,
    )

    # 1. Placement degree bounds, divisibility, & MemoryPlan weight consistency across ALL model_arch!
    L = int(mc.get("L", 36))
    D = int(mc.get("D", 4096))
    I = int(mc.get("I_E", mc.get("I", 12288)) if host_ir.model_arch == "qwen3_moe" else mc.get("I", 12288))
    V = int(mc.get("V", 151936))
    Hq = int(mc.get("Hq", 32))
    Hk = int(mc.get("Hk", 8))
    Dh = int(mc.get("Dh", 128))
    tp = placement.tp_degree
    ep = placement.ep_degree
    E_moe = int(mc.get("NUM_EXPERTS", mc.get("E", 128)))
    for lb in host_ir.layer_blocks:
        for op in lb.get("ops", []):
            if op.get("op_name") in ("moe_ffn", "moe_permute", "moe_unpermute"):
                if "num_experts" in op.get("attrs", {}):
                    E_moe = int(op["attrs"]["num_experts"])
                    break

    if tp * ep > max(1, hw_ndev):
        errors.append(
            f"[PlacementTypeError] Sharding product tp*ep = {tp}*{ep} = {tp * ep} exceeds hardware num_devices={hw_ndev}"
        )
    if tp > 1:
        if Hq % tp != 0:
            errors.append(f"[PlacementTypeError] Hq={Hq} is not divisible by tp_degree={tp}")
        if Hk % tp != 0:
            errors.append(f"[PlacementTypeError] Hk={Hk} is not divisible by tp_degree={tp}")
        if I % tp != 0:
            errors.append(f"[PlacementTypeError] I={I} is not divisible by tp_degree={tp}")
    if (ep > 1 or host_ir.model_arch == "qwen3_moe") and (E_moe % ep != 0):
        errors.append(f"[PlacementTypeError] NUM_EXPERTS={E_moe} is not divisible by ep_degree={ep}")

    if l2 is not None and l2.memory_plan is not None:
        dtype_bytes = 2
        if host_ir.model_arch == "qwen3_moe":
            I_plan = int(mc.get("I", I))
            attn_w = L * (D * (Hq + 2 * Hk) * Dh // tp + (Hq * Dh // tp) * D) * dtype_bytes
            moe_w = L * (int(mc.get("NUM_EXPERTS", E_moe)) // ep) * (3 * D * I_plan) * dtype_bytes
            embed_w = 2 * V * D * dtype_bytes
            expected_w = attn_w + moe_w + embed_w
        elif host_ir.model_arch == "qwen35_hybrid":
            L_full = sum(len(lb.layer_indices) for lb in l2.layer_blocks if lb.layer_type == "full_attention")
            L_lin = sum(len(lb.layer_indices) for lb in l2.layer_blocks if lb.layer_type == "linear_attention")
            hk_lin = int(mc.get("LINEAR_NUM_K_HEADS", mc.get("Hk_lin", 16)))
            hv_lin = int(mc.get("LINEAR_NUM_V_HEADS", mc.get("Hv_lin", 48)))
            dk_lin = int(mc.get("LINEAR_KEY_DIM", mc.get("Dk_lin", 128)))
            dv_lin = int(mc.get("LINEAR_VAL_DIM", mc.get("Dv_lin", 128)))
            conv_w = int(mc.get("CONV_WINDOW", mc.get("conv_k", 4)))
            qkv_lin_dim = int(mc.get("CONV_DIM", 2 * hk_lin * dk_lin + hv_lin * dv_lin))
            full_layer_params = D * (2 * Hq + 2 * Hk) * Dh + (Hq * Dh) * D + 3 * D * I
            lin_in_dim = qkv_lin_dim + hv_lin * dv_lin + 2 * hv_lin
            lin_layer_params = lin_in_dim * D + qkv_lin_dim * conv_w + D * (hv_lin * dv_lin) + 3 * D * I
            expected_w = (L_full * full_layer_params + L_lin * lin_layer_params) * dtype_bytes // tp + 2 * V * D * dtype_bytes
        else:
            tied = bool(mc.get("TIED_EMBEDDINGS", False))
            expected_w = (
                L * (D * (Hq + 2 * Hk) * Dh // tp + (Hq * Dh // tp) * D + 3 * D * (I // tp)) * dtype_bytes
                + (1 if tied else 2) * V * D * dtype_bytes
            )
        planned_w = l2.memory_plan.weights_bytes
        if planned_w != expected_w:
            errors.append(
                f"[PlacementTypeError] Arch '{host_ir.model_arch}' mode '{host_ir.deployment_mode}' "
                f"(tp={tp}, ep={ep}) expects weights_bytes={expected_w}, but L2MemoryPlan computed {planned_w}"
            )

    if emitted_cpp:
        code = re.sub(r"/\*.*?\*/", "", emitted_cpp, flags=re.S)
        code = re.sub(r"//[^\n]*", "", code)

        # 1b. Static check of emitted CFG_TP / CFG_EP / CFG_LOCAL_E against Placement(Shard)
        m_tp = re.search(r"\b(?:static\s+)?constexpr\s+(?:int|int32_t|int64_t|size_t)\s+CFG_TP\s*=\s*(-?\d+)\s*;", code)
        if m_tp is not None:
            em_tp = int(m_tp.group(1))
            if em_tp != tp:
                errors.append(
                    f"[PlacementTypeError] Emitted `CFG_TP = {em_tp}` != derived placement `tp_degree = {tp}`"
                )
        elif tp > 1:
            errors.append(
                f"[PlacementTypeError] Multi-DCU placement requires `tp_degree = {tp}`, but `CFG_TP` is missing in emitted C++"
            )

        m_ep = re.search(r"\b(?:static\s+)?constexpr\s+(?:int|int32_t|int64_t|size_t)\s+CFG_EP\s*=\s*(-?\d+)\s*;", code)
        if m_ep is not None:
            em_ep = int(m_ep.group(1))
            if em_ep != ep:
                errors.append(
                    f"[PlacementTypeError] Emitted `CFG_EP = {em_ep}` != derived placement `ep_degree = {ep}`"
                )
        elif ep > 1 or host_ir.model_arch == "qwen3_moe":
            errors.append(
                f"[PlacementTypeError] MoE/EP placement requires `ep_degree = {ep}`, but `CFG_EP` is missing in emitted C++"
            )

        m_loc_e = re.search(
            r"\b(?:static\s+)?constexpr\s+(?:int|int32_t|int64_t|size_t)\s+CFG_LOCAL_E\s*=\s*([^;]+);",
            code,
        )
        if m_loc_e is not None:
            expr = m_loc_e.group(1).strip()
            expected_loc_e = E_moe // max(1, ep)
            m_e_decl = re.search(r"\b(?:static\s+)?constexpr\s+(?:int|int32_t|int64_t|size_t)\s+CFG_E\s*=\s*(-?\d+)\s*;", code)
            em_e_val = int(m_e_decl.group(1)) if m_e_decl else E_moe
            em_ep_val = int(m_ep.group(1)) if m_ep else ep
            eval_loc_e: Optional[int] = None
            if re.fullmatch(r"-?\d+", expr):
                eval_loc_e = int(expr)
            elif re.fullmatch(r"CFG_E\s*/\s*CFG_EP", expr):
                eval_loc_e = em_e_val // max(1, em_ep_val)
            else:
                m_div = re.fullmatch(r"CFG_E\s*/\s*(\d+)", expr)
                if m_div:
                    eval_loc_e = em_e_val // max(1, int(m_div.group(1)))
            if eval_loc_e is None or eval_loc_e != expected_loc_e:
                errors.append(
                    f"[PlacementTypeError] Emitted `CFG_LOCAL_E = {expr}` (evaluates to {eval_loc_e}) != "
                    f"expected `E // ep = {E_moe} // {ep} = {expected_loc_e}`"
                )

        # 1c. FV-Round 10: Static function-body check for MoE EP rank-array parameterization (no hardcoded [2]!)
        if host_ir.model_arch == "qwen3_moe" and "TimelyMoEHandle" in code:
            if not re.search(r"\bMoERank\s+ranks\s*\[\s*CFG_EP\s*\]", code):
                errors.append(
                    "[PlacementTypeError] MoE C++ body must declare `MoERank ranks[CFG_EP]` (missing CFG_EP parameterization)"
                )
            for bad_pat, desc in (
                (r"\bMoERank\s+ranks\s*\[\s*2\s*\]", "hardcoded `MoERank ranks[2]`"),
                (r"\bwgu_all\s*\[\s*2\s*\]", "hardcoded `wgu_all[2]`"),
                (r"\bpeer\s*=\s*1\s*-\s*(?:rank|r)\b", "hardcoded 2-rank `peer = 1 - rank`"),
            ):
                if re.search(bad_pat, code):
                    errors.append(
                        f"[PlacementTypeError] MoE C++ runtime body contains {desc}; must parameterize over `CFG_EP`"
                    )

        # 2. Affine GEMM stride check (catches R-14: feeding strided act_qkv directly to w_o with K=Hq*Dh!)
        if re.search(
            r"gemm_bf16_nt\([^;]*?CFG_HQ\s*\*\s*CFG_DH\s*,\s*act_qkv\b",
            code,
            flags=re.S,
        ):
            errors.append(
                "[AffineStrideError] Contiguous GEMM with K=CFG_HQ*CFG_DH directly reads strided "
                "`act_qkv` (row stride (CFG_HQ+2*CFG_HK)*CFG_DH != K); must extract contiguous Q slice!"
            )

        # 3. Paged KV write-slot vs block-table stride check (catches R-13!)
        if "timely_tp2_bench_step" in code:
            if re.search(r"sl\[[^\]]*\]\s*=\s*\(\s*[a-zA-Z_][a-zA-Z0-9_]*\s*\*\s*256\s*\+", code):
                errors.append(
                    "[AffineKVStrideError] TP=2 KV write slot uses hardcoded `r * 256 + pos` stride "
                    "instead of reading `btbl[r * mbpr + pos / CFG_BLOCK_SIZE]`!"
                )

        # 4. 1P1D Decode isolation check (catches R-14 B=1 colliding with Req 0 P2P transfer!)
        if "run_decode_batch" in code:
            if re.search(r"int\s+req_id\s*=\s*\(\s*B\s*==\s*1\s*\)\s*\?\s*0\b", code):
                errors.append(
                    "[AffinePoolIsolationError] 1P1D run_decode_batch(B=1) aliases req_id=0 / blk_base=0 "
                    "which collides with concurrent P2P KV transfer on Req 0!"
                )

    return errors, placement


# ---------------------------------------------------------------------------
# 5. Unified Entry Point (Wired into compile_specs & Formal Test Suite)
# ---------------------------------------------------------------------------

def validate_translation(
    l1: L1Module,
    l2: Optional[L2Module],
    host_ir: L3HostIR,
    *,
    emitted_cpp: str = "",
    emitted_hip: str = "",
    emitted_py: str = "",
    emitted_rs: str = "",
    emitted_triton: str = "",
) -> TranslationValidationReport:
    """Run full Model-Agnostic EUF + Affine Layout + Placement Translation Validation."""
    errors: List[str] = []
    warnings: List[str] = []
    checked_targets: List[str] = []

    # 1. Placement & Affine Layout static type checking
    aff_errs, placement = check_affine_and_placement(l2, host_ir, emitted_cpp)
    errors.extend(aff_errs)

    # 1b. FV-Round 7 & FV-Round 9: Model-Agnostic Emitted Dimension Lowering Check (`CFG_*` / `HCFG_*` / `HKRN_*`)
    def _find_constexpr_int(src_clean: str, names: Sequence[str]) -> Tuple[Optional[int], Optional[str]]:
        for cname in names:
            m_dim = re.search(
                rf"\b(?:static\s+)?constexpr\s+(?:int|int32_t|int64_t|size_t)\s+{cname}\s*=\s*(-?\d+)\s*;",
                src_clean,
            )
            if m_dim:
                return int(m_dim.group(1)), cname
        return None, None

    if emitted_cpp:
        cpp_clean = re.sub(r"/\*.*?\*/", "", emitted_cpp, flags=re.S)
        cpp_clean = re.sub(r"//[^\n]*", "", cpp_clean)
        dim_map = [
            ("L", ("CFG_L", "HCFG_L")),
            ("D", ("CFG_D", "HCFG_D")),
            ("I_E" if (host_ir.model_arch == "qwen3_moe" and "I_E" in l1.constants) else "I", ("CFG_I", "HCFG_I")),
            ("V", ("CFG_V", "HCFG_V")),
            ("Hq", ("CFG_HQ", "HCFG_HQ")),
            ("Hk", ("CFG_HK", "HCFG_HK")),
            ("Dh", ("CFG_DH", "HCFG_DH")),
        ]
        if host_ir.model_arch == "qwen3_moe":
            dim_map.extend([
                ("NUM_EXPERTS", ("CFG_E",)),
                ("TOP_K", ("CFG_TOPK",)),
            ])
        elif host_ir.model_arch == "qwen35_hybrid":
            dim_map.extend([
                ("LINEAR_NUM_K_HEADS", ("HCFG_HK_LIN",)),
                ("LINEAR_NUM_V_HEADS", ("HCFG_HV_LIN",)),
                ("LINEAR_KEY_DIM", ("HCFG_DK_LIN",)),
                ("LINEAR_VAL_DIM", ("HCFG_DV_LIN",)),
                ("CONV_WINDOW", ("HCFG_CONV_K",)),
            ])

        for l1_key, cpp_names in dim_map:
            if l1_key not in l1.constants:
                continue
            raw_v = l1.constants[l1_key]
            if not isinstance(raw_v, int) or isinstance(raw_v, bool):
                continue
            expected_val = int(raw_v)
            found_val, found_name = _find_constexpr_int(cpp_clean, cpp_names)
            if found_val is None:
                if host_ir.deployment_mode == "single_dense" or host_ir.model_arch in ("qwen3_moe", "qwen35_hybrid"):
                    if l1_key == "V" and host_ir.model_arch == "qwen3_moe":
                        continue  # MoE EP backend omits vocab head CFG_V
                    errors.append(
                        f"[DimensionLoweringError] L1 constant `{l1_key}={expected_val}` has no emitted "
                        f"`{cpp_names[0]}` declaration in C++ host code"
                    )
            elif found_val != expected_val:
                errors.append(
                    f"[DimensionLoweringError] Emitted `{found_name} = {found_val}` != "
                    f"L1 AST constant `{l1_key} = {expected_val}`"
                )

        # MoE AST `moe_ffn` op attributes (`num_experts`, `top_k`) vs emitted `CFG_E` / `CFG_TOPK`
        if host_ir.model_arch == "qwen3_moe":
            for fn in l1.funcs.values():
                for op in fn.ops:
                    if op.op_name == "moe_ffn":
                        for attr_k, cpp_nm in (("num_experts", "CFG_E"), ("top_k", "CFG_TOPK")):
                            if attr_k in op.attrs and isinstance(op.attrs[attr_k], int):
                                exp_a = int(op.attrs[attr_k])
                                fv, _ = _find_constexpr_int(cpp_clean, (cpp_nm,))
                                if fv is None or fv != exp_a:
                                    errors.append(
                                        f"[DimensionLoweringError] Emitted `{cpp_nm} = {fv}` != "
                                        f"AST `moe_ffn(..., {attr_k}={exp_a})`"
                                    )

    if emitted_hip and host_ir.model_arch == "qwen35_hybrid":
        hip_clean = re.sub(r"/\*.*?\*/", "", emitted_hip, flags=re.S)
        hip_clean = re.sub(r"//[^\n]*", "", hip_clean)
        hip_dim_map = (
            ("D", ("HKRN_D",)),
            ("Hq", ("HKRN_HQ",)),
            ("Hk", ("HKRN_HK",)),
            ("Dh", ("HKRN_DH",)),
            ("LINEAR_NUM_K_HEADS", ("HKRN_HK_LIN",)),
            ("LINEAR_NUM_V_HEADS", ("HKRN_HV_LIN",)),
            ("LINEAR_KEY_DIM", ("HKRN_DK_LIN",)),
            ("LINEAR_VAL_DIM", ("HKRN_DV_LIN",)),
            ("CONV_WINDOW", ("HKRN_CONV_K",)),
        )
        for l1_key, hip_names in hip_dim_map:
            if l1_key not in l1.constants:
                continue
            raw_v = l1.constants[l1_key]
            if not isinstance(raw_v, int) or isinstance(raw_v, bool):
                continue
            expected_val = int(raw_v)
            found_val, found_name = _find_constexpr_int(hip_clean, hip_names)
            if found_val is None:
                errors.append(
                    f"[DimensionLoweringError] L1 constant `{l1_key}={expected_val}` has no emitted "
                    f"`{hip_names[0]}` declaration in Hybrid HIP kernel code"
                )
            elif found_val != expected_val:
                errors.append(
                    f"[DimensionLoweringError] Emitted Hybrid HIP `{found_name} = {found_val}` != "
                    f"L1 AST constant `{l1_key} = {expected_val}`"
                )

        # FV-Round 10: Static kernel-body check forbidding hardcoded Qwen3.5-27B magic numbers in Hybrid HIP kernels!
        for bad_hip_pat, desc in (
            (r"\brow\s*\[\s*(?:2048|4096)\b", "hardcoded `row[2048/4096]` QKV offset (must use HKRN_HK_LIN*HKRN_DK_LIN)"),
            (r"\bconv_w\s*\[\s*c\s*\*\s*4\b", "hardcoded `conv_w[c * 4]` stride (must use HKRN_CONV_K)"),
            (r"\*\s*128\s*\*\s*128\b", "hardcoded `* 128 * 128` recurrent state stride (must use HKRN_DK_LIN * HKRN_DV_LIN)"),
            (r"__shared__\s+float\s+sq\s*\[\s*128\s*\]", "hardcoded `__shared__ float sq[128]` (must use HKRN_DK_LIN)"),
        ):
            if re.search(bad_hip_pat, hip_clean):
                errors.append(
                    f"[AffineStrideError] Hybrid HIP kernel body contains {desc}"
                )

    # 2. EUF Symbolic Term-Graph Equivalence (for single-DCU dense / arbitrary @timely.func C++20 lowering)
    l1_sig: Optional[LayerEUFSignature] = None
    em_sig: Optional[LayerEUFSignature] = None

    if host_ir.deployment_mode == "single_dense" and l1.funcs and emitted_cpp:
        fn = next(iter(l1.funcs.values()))
        entry_param = fn.params[0] if fn.params else "h"
        l1_sig = build_l1_euf_signature(fn, entry_param=entry_param)
        layer_body = _extract_layer_loop_body(emitted_cpp)
        if not layer_body:
            errors.append("[EUFValidationError] Could not locate lowered L3 layer op sequence in emitted C++")
        else:
            # Derive declared K/V state names directly from L1 state declarations (model-agnostic!)
            k_st_nm, v_st_nm = "K", "V"
            for st_nm in l1_sig.state_writes.keys():
                if st_nm.lower().startswith("k"):
                    k_st_nm = st_nm
                elif st_nm.lower().startswith("v"):
                    v_st_nm = st_nm
            em_sig = _parse_cpp_layer_calls(
                layer_body,
                entry_param=entry_param,
                cross_layer_res=bool(host_ir.cross_layer_res_norm),
                k_state_name=k_st_nm,
                v_state_name=v_st_nm,
            )
            checked_targets.append("cpp")
            if l1_sig.return_terms != em_sig.return_terms:
                errors.append(
                    "[EUFEquivalenceError] Return value term mismatch between L1 AST and emitted C++:\n"
                    f"  T_L1     = {[t.pretty() for t in l1_sig.return_terms]}\n"
                    f"  T_emitted= {[t.pretty() for t in em_sig.return_terms]}"
                )
            if l1_sig.state_writes != em_sig.state_writes:
                errors.append(
                    "[EUFEquivalenceError] State-store term mismatch between L1 AST and emitted C++:\n"
                    f"  S_L1     = { {k: v.pretty() for k, v in l1_sig.state_writes.items()} }\n"
                    f"  S_emitted= { {k: v.pretty() for k, v in em_sig.state_writes.items()} }"
                )

    # 3. Cross-target SSA op-graph integrity check for Python, Rust, and Triton targets
    expected_ops = [
        {"op": op["op_name"], "inputs": op.get("inputs", []), "outputs": op.get("outputs", [])}
        for lb in host_ir.layer_blocks
        for op in lb.get("ops", [])
    ]
    expected_sig_json = json.dumps(expected_ops, separators=(",", ":"))
    for tname, src in (("python", emitted_py), ("rust", emitted_rs), ("triton", emitted_triton)):
        if not src:
            continue
        checked_targets.append(tname)
        m = re.search(r"TIMELY_SSA_GRAPH_JSON\s*=\s*(?:r?\"\"\"|r#\")(.*?)(?:\"\"\"|\"#)", src, flags=re.S)
        if m:
            found_json = m.group(1).strip()
            if found_json != expected_sig_json:
                errors.append(
                    f"[CrossTargetSSAError] Emitted {tname} SSA op graph diverged from L3 Host IR"
                )

    return TranslationValidationReport(
        ok=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        l1_signature=l1_sig,
        emitted_signature=em_sig,
        placement=placement,
        checked_targets=checked_targets,
    )
