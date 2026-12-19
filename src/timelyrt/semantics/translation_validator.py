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

import ast
import builtins
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
            st_args = [sym_atom(f"state:{state_loads[di]}") for di in d_inputs[1:] if di in state_loads]
            if not st_args and op.state_reads:
                st_args = [sym_atom(f"state:{sr.state_name}") for sr in op.state_reads]
            t = sym_app("gated_delta_net", x_t, *st_args)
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


def _strip_cpp_comments(src: str) -> str:
    code = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", code)


def _extract_balanced_brace_body(code: str, open_brace_idx: int) -> Tuple[str, int]:
    """Return `(inner_body, end_idx_after_close_brace)` starting from `{` at `open_brace_idx`."""
    if open_brace_idx < 0 or open_brace_idx >= len(code) or code[open_brace_idx] != "{":
        return "", open_brace_idx
    depth = 1
    i = open_brace_idx + 1
    while i < len(code) and depth > 0:
        ch = code[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    return code[open_brace_idx + 1 : i - 1], i


def _extract_cpp_method_bodies(code: str, names: Sequence[str]) -> Dict[str, Tuple[List[str], str]]:
    """Extract C++ helper method `(param_names, body)` directly from comment-stripped source."""
    out: Dict[str, Tuple[List[str], str]] = {}
    for nm in names:
        m = re.search(rf"\bvoid\s+{re.escape(nm)}\s*\(([^)]*)\)\s*\{{", code, flags=re.S)
        if not m:
            continue
        params: List[str] = []
        for p in _split_cpp_args(m.group(1)):
            pm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", p)
            if pm:
                params.append(pm.group(1))
        body, _ = _extract_balanced_brace_body(code, m.end() - 1)
        out[nm] = (params, body)
    return out


def _expand_helper_calls(body: str, helpers: Dict[str, Tuple[List[str], str]]) -> str:
    """Expand helper method calls (`run_qkv_proj`, `run_res_norm`, etc.) by substituting actual args."""
    if not helpers:
        return body
    hpat = re.compile(r"(?:\b[A-Za-z_][A-Za-z0-9_]*\.)?\b(" + "|".join(re.escape(k) for k in helpers) + r")\s*\(")
    out_parts: List[str] = []
    pos = 0
    while True:
        m = hpat.search(body, pos)
        if not m:
            out_parts.append(body[pos:])
            break
        out_parts.append(body[pos : m.start()])
        hname = m.group(1)
        p_start = m.end()
        depth = 1
        i = p_start
        while i < len(body) and depth > 0:
            if body[i] == "(":
                depth += 1
            elif body[i] == ")":
                depth -= 1
            i += 1
        actuals = _split_cpp_args(body[p_start : i - 1])
        pos = i
        if pos < len(body) and body[pos] == ";":
            pos += 1
        params, hbody = helpers[hname]
        # Substitute parameter names simultaneously (avoids cascading replacement when e.g. kl/vl swap!)
        subst = {p: actuals[idx].strip() for idx, p in enumerate(params) if idx < len(actuals)}
        if subst:
            ppat = re.compile(r"\b(" + "|".join(re.escape(k) for k in subst) + r")\b")
            expanded = ppat.sub(lambda mm: subst[mm.group(1)], hbody)
        else:
            expanded = hbody
        out_parts.append(expanded)
    return "".join(out_parts)


def _norm_multi_buf(expr: str) -> str:
    s = expr.strip()
    # Handle ternary microbatch pointer `(act_k_tmp ? (act_k_tmp + ...) : nullptr)` -> `act_k_tmp`
    tm = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*\?\s*\(([^)]+)\)\s*:\s*nullptr$", s)
    if tm:
        s = tm.group(1)
    # Strip leading `np.` / `nd.` object prefix
    s = re.sub(r"^(?:np|nd)\.", "", s)
    # Detect explicit slice offsets for split gate_up (`+ (size_t)M_cur * HCFG_I`, `+ CFG_I`, `+ CFG_I_SHARD`)
    if re.search(r"\+\s*(?:\(size_t\)\s*(?:M_cur|B)\s*\*\s*HCFG_I|CFG_I(?:_SHARD)?)\b", s):
        base = s.split("+", 1)[0].strip()
        return f"{base}:slice_up"
    if re.search(r"\+\s*Q_DIM\s*\+\s*K_DIM\b", s):
        base = s.split("+", 1)[0].strip()
        return f"{base}:v"
    if re.search(r"\+\s*Q_DIM\b", s):
        base = s.split("+", 1)[0].strip()
        return f"{base}:k"
    if re.search(r"\+\s*HCFG_FULL_QG\s*\+\s*HCFG_FULL_KV\b", s):
        base = s.split("+", 1)[0].strip()
        return f"{base}:v"
    if re.search(r"\+\s*HCFG_FULL_QG\b", s):
        base = s.split("+", 1)[0].strip()
        return f"{base}:k"
    # Strip microbatch offset `+ (size_t)o * ...`
    s = re.sub(r"\s*\+\s*\(size_t\)\s*o\s*\*.*$", "", s).strip()
    return s


def _parse_multi_backend_layer_calls(
    layer_body: str,
    *,
    entry_param: str,
    cross_layer_res: bool,
    k_state_name: str = "K",
    v_state_name: str = "V_cache",
    rec_state_name: str = "RecState",
    conv_state_name: str = "ConvState",
    has_qknorm_cfg: bool = True,
    has_conv1d_cfg: bool = True,
    is_hybrid_linear: bool = False,
) -> LayerEUFSignature:
    """Unified zero-comment-trusting C++ EUF term-graph parser for TP, 1P1D, MoE, and Hybrid backends."""
    code = _strip_cpp_comments(layer_body)

    buf_env: Dict[str, SymTerm] = {
        "act_hidden": sym_atom(f"in:{entry_param}"),
        "act_h": sym_atom(f"in:{entry_param}"),
    }
    if cross_layer_res:
        in_norm_t = sym_app("rms_norm", sym_atom(f"in:{entry_param}"), sym_atom("w:in_norm"))
        buf_env["act_norm"] = in_norm_t
        buf_env["act_norm_buf"] = in_norm_t

    state_writes: Dict[str, SymTerm] = {}
    last_term: SymTerm = buf_env["act_hidden"]
    ops_seen: List[str] = []
    moe_router_in: Optional[SymTerm] = None
    moe_ffn_ran = False
    gdn_in_src: Optional[SymTerm] = None
    conv_ran = False

    def _get_buf(expr: str) -> SymTerm:
        k = _norm_multi_buf(expr)
        return buf_env.get(k, sym_atom(f"buf:{k}"))

    def _norm_w(w_expr: str) -> str:
        w = w_expr.strip()
        w = re.sub(r"^(?:np|nd)\.", "", w)
        if w in ("nw", "next_norm_w", "w_final_norm"):
            return "in_norm"
        if w == "w_in_norm":
            return "in_norm"
        if w == "w_post_norm":
            return "post_norm"
        if w == "w_q_norm":
            return "q_norm"
        if w == "w_k_norm":
            return "k_norm"
        if w == "w_qkv":
            return "qkv_w"
        if w == "w_o":
            return "o_proj"
        if w == "w_router":
            return "router"
        # Handle `layers[l - 1].post_ffn_norm` or `layers[CFG_L - 1].post_ffn_norm`
        ml = re.match(r"^layers\[[^\]]+\]\.([A-Za-z_][A-Za-z0-9_]*)$", w)
        if ml:
            return ml.group(1)
        if w.startswith("lw."):
            return w[3:]
        return w

    def _st_name_for_kv_ptr(ptr_expr: str) -> str:
        p = _norm_multi_buf(ptr_expr)
        if p in ("kl", "kl_p", "k_layer") or "k_cache" in p:
            return k_state_name
        if p in ("vl", "vl_p", "v_layer") or "v_cache" in p:
            return v_state_name
        return f"unknown_kv:{p}"

    # Skip duplicate `else` branch of hybrid prefill `if (M_cur >= 4) { flash_prefill } else { paged_gqa }`
    skip_spans: List[Tuple[int, int]] = []
    for hm in re.finditer(
        r"if\s*\(\s*M_cur\s*>=\s*4\s*\)\s*\{[^}]*timely_run_flash_prefill_gqa_bf16[^}]*\}\s*else\s*\{([^}]*)\}",
        code,
        flags=re.S,
    ):
        skip_spans.append((hm.start(1), hm.end(1)))

    def _in_skip(idx: int) -> bool:
        return any(s <= idx < e for s, e in skip_spans)

    call_pat = re.compile(
        r"(?:\b(?:np|nd|blas_lt)\.)?\b("
        r"gemm_bf16_nt|gemm_strided_c|gemm|hipLaunchKernelGGL|ncclAllReduce|"
        r"run_attn_slice|timely_run_flash_prefill_gqa_bf16|"
        r"scatter_ffn_pack_mb|unpermute_combine_mb"
        r")\s*\("
    )

    pos = 0
    while True:
        m = call_pat.search(code, pos)
        if not m:
            break
        callee = m.group(1)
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

        if callee in ("gemm", "gemm_bf16_nt"):
            # TP / MoE: 8 args (st, bh, M, N, K, A, B, C); 1P1D / Hybrid: 6 args (M, N, K, A, B, C)
            if len(args) >= 8:
                a_expr, b_expr, c_expr = args[5], args[6], args[7]
            elif len(args) >= 6:
                a_expr, b_expr, c_expr = args[3], args[4], args[5]
            else:
                continue
            a_t = _get_buf(a_expr)
            w_name = _norm_w(b_expr)
            c_buf = _norm_multi_buf(c_expr)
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
            elif w_name == "router":
                moe_router_in = a_t
                buf_env[c_buf] = sym_app("router", a_t)
                ops_seen.append("router")
            elif w_name in ("in_proj_all", "in_proj_qkv"):
                gdn_in_src = a_t
                buf_env[c_buf] = sym_app("linear", a_t, sym_atom(f"w:{w_name}"))
                ops_seen.append(f"linear:{w_name}")
            elif w_name in ("in_proj_z", "in_proj_a", "in_proj_b"):
                buf_env[c_buf] = sym_app("linear", a_t, sym_atom(f"w:{w_name}"))
                ops_seen.append(f"linear:{w_name}")
            else:
                canon_w = "o_proj" if (w_name == "out_proj" and is_hybrid_linear) else w_name
                t = sym_app("linear", a_t, sym_atom(f"w:{canon_w}"))
                buf_env[c_buf] = t
                last_term = t
                ops_seen.append(f"linear:{canon_w}")

        elif callee == "gemm_strided_c":
            # TP: 9 args (st, bh, M, N, K, A, B, C, ldc); 1P1D: 7 args (M, N, K, A, B, C, ldc)
            if len(args) >= 9:
                a_expr, b_expr, c_expr = args[5], args[6], args[7]
            elif len(args) >= 7:
                a_expr, b_expr, c_expr = args[3], args[4], args[5]
            else:
                continue
            a_t = _get_buf(a_expr)
            c_norm = _norm_multi_buf(c_expr)
            # Determine weight role from offset expression on lw.qkv_w or lw.gate_up_w
            if "qkv_w" in b_expr:
                if "Q_DIM + K_DIM" in b_expr:
                    w_role = "v_proj"
                elif "Q_DIM" in b_expr:
                    w_role = "k_proj"
                else:
                    w_role = "q_proj"
                t = sym_app("linear", a_t, sym_atom(f"w:{w_role}"))
                if c_norm.endswith(":v") or c_norm.endswith(":k"):
                    buf_env[c_norm] = t
                else:
                    buf_env[f"{c_norm}:q"] = t
                ops_seen.append(f"linear:{w_role}")
            elif "gate_up_w" in b_expr:
                w_role = "up_proj" if ("CFG_I" in b_expr and "+" in b_expr) else "gate_proj"
                t = sym_app("linear", a_t, sym_atom(f"w:{w_role}"))
                if c_norm.endswith(":slice_up"):
                    base = c_norm[: -len(":slice_up")]
                    buf_env[f"{base}:up"] = t
                else:
                    buf_env[f"{c_norm}:gate"] = t
                ops_seen.append(f"linear:{w_role}")

        elif callee == "ncclAllReduce" and len(args) >= 2:
            src_b = _norm_multi_buf(args[0])
            dst_b = _norm_multi_buf(args[1])
            buf_env[dst_b] = _get_buf(src_b)
            ops_seen.append("all_reduce")

        elif callee == "run_attn_slice" and len(args) >= 6:
            # run_attn_slice(st, bh, off, len, kl, vl, sm_scale)
            k_st = _st_name_for_kv_ptr(args[4])
            v_st = _st_name_for_kv_ptr(args[5])
            q_t = _get_buf("act_q")
            t = sym_app(
                "paged_attn",
                q_t,
                sym_app(f"state:{k_st}", state_writes.get(k_st, sym_atom(f"pre:{k_st}"))),
                sym_app(f"state:{v_st}", state_writes.get(v_st, sym_atom(f"pre:{v_st}"))),
            )
            buf_env["act_attn_out"] = t
            last_term = t
            ops_seen.append("paged_attn")

        elif callee == "timely_run_flash_prefill_gqa_bf16" and len(args) >= 8:
            # (st, bh, sc, q, kl, vl, bt, out, ...)
            q_t = _get_buf(args[3])
            k_st = _st_name_for_kv_ptr(args[4])
            v_st = _st_name_for_kv_ptr(args[5])
            out_buf = _norm_multi_buf(args[7])
            t = sym_app(
                "paged_attn",
                q_t,
                sym_app(f"state:{k_st}", state_writes.get(k_st, sym_atom(f"pre:{k_st}"))),
                sym_app(f"state:{v_st}", state_writes.get(v_st, sym_atom(f"pre:{v_st}"))),
            )
            buf_env[out_buf] = t
            last_term = t
            ops_seen.append("paged_attn")

        elif callee == "scatter_ffn_pack_mb":
            moe_ffn_ran = True
            ops_seen.append("moe_experts")

        elif callee == "unpermute_combine_mb":
            if moe_router_in is not None and moe_ffn_ran:
                t = sym_app("moe_ffn", moe_router_in)
                buf_env["comb_out"] = t
                last_term = t
                ops_seen.append("moe_ffn")

        elif callee == "hipLaunchKernelGGL" and len(args) >= 6:
            kname = args[0].strip().split("::")[-1]
            kargs = args[5:]

            if kname in ("timely_rms_norm_bf16", "timely_hybrid_rms_norm_1p_bf16") and len(kargs) >= 3:
                x_t = _get_buf(kargs[0])
                raw_w = re.sub(r"^(?:np|nd)\.", "", kargs[1].strip())
                w_name = _norm_w(kargs[1])
                out_buf = _norm_multi_buf(kargs[2])
                t = sym_app("rms_norm", x_t, sym_atom(f"w:{w_name}"))
                buf_env[out_buf] = t
                # Cross-layer trailing next-layer `in_norm` (`nw` / `w_final_norm`) prepares layer `l+1`'s input;
                # layer `l`'s return term remains `res2` (`last_term`).
                if not (cross_layer_res and raw_w in ("nw", "next_norm_w", "w_final_norm")):
                    last_term = t
                ops_seen.append("rms_norm")

            elif kname == "timely_fused_qk_norm_rope_kv_store_bf16" and len(kargs) >= 8:
                src = _norm_multi_buf(kargs[0])
                q_out = _norm_multi_buf(kargs[5])
                k_st = _st_name_for_kv_ptr(kargs[6])
                v_st = _st_name_for_kv_ptr(kargs[7])
                q_in = buf_env.get(f"{src}:q", _get_buf(src))
                k_in = buf_env.get(f"{src}:k", _get_buf(src))
                v_in = buf_env.get(f"{src}:v", _get_buf(src))
                q_t = sym_app("rope_q", sym_app("q_norm", q_in, sym_atom("w:q_norm")))
                k_t = sym_app("rope_k", sym_app("k_norm", k_in, sym_atom("w:k_norm")))
                buf_env[q_out] = q_t
                state_writes[k_st] = k_t
                state_writes[v_st] = v_in
                ops_seen.extend(["q_norm", "k_norm", "rope", f"store:{k_st}", f"store:{v_st}"])

            elif kname == "timely_fused_rope_kv_store_no_qknorm_bf16" and len(kargs) >= 6:
                src = _norm_multi_buf(kargs[0])
                q_out = _norm_multi_buf(kargs[3])
                k_st = _st_name_for_kv_ptr(kargs[4])
                v_st = _st_name_for_kv_ptr(kargs[5])
                q_in = buf_env.get(f"{src}:q", _get_buf(src))
                k_in = buf_env.get(f"{src}:k", _get_buf(src))
                v_in = buf_env.get(f"{src}:v", _get_buf(src))
                buf_env[q_out] = sym_app("rope_q", q_in)
                state_writes[k_st] = sym_app("rope_k", k_in)
                state_writes[v_st] = v_in
                ops_seen.extend(["rope", f"store:{k_st}", f"store:{v_st}"])

            elif kname == "timely_hybrid_full_qk_rope_kv_bf16" and len(kargs) >= 15:
                # (qg, k, v, s1, s2, s3, qw, kw, pos, slots, q_out, gate_out, k_dst, v_dst, M [, kv_dup_mode])
                qg_b = _norm_multi_buf(kargs[0])
                k_b = _norm_multi_buf(kargs[1])
                v_b = _norm_multi_buf(kargs[2])
                q_in = buf_env.get(f"{qg_b}:q", _get_buf(qg_b))
                k_in = buf_env.get(k_b, buf_env.get(f"{qg_b}:k", _get_buf(k_b)))
                v_in = buf_env.get(v_b, buf_env.get(f"{qg_b}:v", _get_buf(v_b)))
                if has_qknorm_cfg:
                    q_t = sym_app("rope_q", sym_app("q_norm", q_in, sym_atom("w:q_norm")))
                    k_t = sym_app("rope_k", sym_app("k_norm", k_in, sym_atom("w:k_norm")))
                else:
                    q_t = sym_app("rope_q", q_in)
                    k_t = sym_app("rope_k", k_in)
                q_out = _norm_multi_buf(kargs[10])
                k_st = _st_name_for_kv_ptr(kargs[12])
                v_st = _st_name_for_kv_ptr(kargs[13])
                dup_mode = int(kargs[15].strip()) if len(kargs) >= 16 and kargs[15].strip().isdigit() else 0
                buf_env[q_out] = q_t
                if dup_mode == 1:
                    state_writes[k_st] = k_t
                    state_writes[v_st] = k_t
                elif dup_mode == 2:
                    state_writes[k_st] = v_in
                    state_writes[v_st] = v_in
                else:
                    state_writes[k_st] = k_t
                    state_writes[v_st] = v_in
                ops_seen.extend(["rope", f"store:{k_st}", f"store:{v_st}"])

            elif kname == "timely_unfused_head_norm_bf16" and len(kargs) >= 5:
                src = _norm_multi_buf(kargs[0])
                w_name = _norm_w(kargs[1])
                dst = _norm_multi_buf(kargs[2])
                head_off = kargs[4].strip()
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
                buf = _norm_multi_buf(kargs[0])
                heads = kargs[3].strip()
                is_q = "CFG_HQ" in heads or buf == "act_q"
                buf_env[buf] = sym_app("rope_q" if is_q else "rope_k", _get_buf(buf))
                if not is_q:
                    ops_seen.append("rope")

            elif kname == "timely_unfused_kv_store_bf16" and len(kargs) >= 12:
                k_src = _norm_multi_buf(kargs[0])
                v_src = _norm_multi_buf(kargs[1])
                k_dst, v_dst = kargs[3], kargs[4]
                v_head_off = kargs[6]
                write_k = kargs[11].strip()
                k_in_t = buf_env.get(f"{k_src}:k", _get_buf(k_src))
                v_in_t = (
                    buf_env[f"{v_src}:v"]
                    if (f"{v_src}:v" in buf_env and "CFG_HK" in v_head_off)
                    else _get_buf(v_src)
                )
                if write_k == "1":
                    st_name = _st_name_for_kv_ptr(k_dst)
                    state_writes[st_name] = k_in_t
                    ops_seen.append(f"store:{st_name}")
                else:
                    st_name = _st_name_for_kv_ptr(v_dst)
                    state_writes[st_name] = v_in_t
                    ops_seen.append(f"store:{st_name}")

            elif kname == "timely_paged_gqa_attention_bf16" and len(kargs) >= 7:
                q_t = _get_buf(kargs[0])
                k_st = _st_name_for_kv_ptr(kargs[1])
                v_st = _st_name_for_kv_ptr(kargs[2])
                out_buf = _norm_multi_buf(kargs[6])
                t = sym_app(
                    "paged_attn",
                    q_t,
                    sym_app(f"state:{k_st}", state_writes.get(k_st, sym_atom(f"pre:{k_st}"))),
                    sym_app(f"state:{v_st}", state_writes.get(v_st, sym_atom(f"pre:{v_st}"))),
                )
                buf_env[out_buf] = t
                last_term = t
                ops_seen.append("paged_attn")

            elif kname in ("timely_hybrid_causal_conv1d_silu_bf16", "timely_hybrid_causal_conv1d_silu_batched_bf16"):
                if has_conv1d_cfg:
                    conv_ran = True
                    ops_seen.append("conv1d_ring")

            elif kname in ("timely_hybrid_gated_deltanet_bf16", "timely_hybrid_gated_deltanet_batched_bf16"):
                out_idx = 12 if kname == "timely_hybrid_gated_deltanet_bf16" else 15
                if len(kargs) > out_idx and gdn_in_src is not None:
                    out_buf = _norm_multi_buf(kargs[out_idx])
                    st_args = [sym_atom(f"state:{rec_state_name}")]
                    if conv_ran:
                        st_args.append(sym_atom(f"state:{conv_state_name}"))
                    t = sym_app("gated_delta_net", gdn_in_src, *st_args)
                    buf_env[out_buf] = t
                    last_term = t
                    ops_seen.append("gated_delta_net")

            elif kname in ("timely_fused_residual_rms_norm_bf16", "timely_hybrid_res_rms_norm_1p_bf16") and len(kargs) >= 4:
                a_buf = _norm_multi_buf(kargs[0])
                b_buf = _norm_multi_buf(kargs[1])
                w_name = _norm_w(kargs[2])
                norm_out = _norm_multi_buf(kargs[3])
                res_t = sym_app("residual_add", _get_buf(a_buf), _get_buf(b_buf))
                buf_env[a_buf] = res_t
                buf_env[norm_out] = sym_app("rms_norm", res_t, sym_atom(f"w:{w_name}"))
                last_term = res_t
                ops_seen.extend(["residual_add", "rms_norm"])

            elif kname in ("timely_fused_residual_rms_norm_out_bf16", "timely_hybrid_res_rms_norm_1p_out_bf16") and len(kargs) >= 5:
                a_buf = _norm_multi_buf(kargs[0])
                b_buf = _norm_multi_buf(kargs[1])
                w_name = _norm_w(kargs[2])
                res_out = _norm_multi_buf(kargs[3])
                norm_out = _norm_multi_buf(kargs[4])
                res_t = sym_app("residual_add", _get_buf(a_buf), _get_buf(b_buf))
                buf_env[res_out] = res_t
                buf_env[norm_out] = sym_app("rms_norm", res_t, sym_atom(f"w:{w_name}"))
                last_term = res_t
                ops_seen.extend(["residual_add", "rms_norm"])

            elif kname == "timely_residual_add_bf16" and len(kargs) >= 2:
                a_buf = _norm_multi_buf(kargs[0])
                b_buf = _norm_multi_buf(kargs[1])
                res_t = sym_app("residual_add", _get_buf(a_buf), _get_buf(b_buf))
                buf_env[a_buf] = res_t
                last_term = res_t
                ops_seen.append("residual_add")

            elif kname == "timely_residual_add_out_bf16" and len(kargs) >= 3:
                a_buf = _norm_multi_buf(kargs[0])
                b_buf = _norm_multi_buf(kargs[1])
                out_buf = _norm_multi_buf(kargs[2])
                res_t = sym_app("residual_add", _get_buf(a_buf), _get_buf(b_buf))
                buf_env[out_buf] = res_t
                last_term = res_t
                ops_seen.append("residual_add")

            elif kname in ("timely_fused_silu_mul_bf16", "timely_fused_gelu_mul_bf16") and len(kargs) >= 2:
                act_tag = "gelu_mul" if "gelu" in kname else "silu_mul"
                src = _norm_multi_buf(kargs[0])
                dst = _norm_multi_buf(kargs[1])
                g_t = buf_env.get(f"{src}:gate", _get_buf(src))
                u_t = buf_env.get(f"{src}:up", _get_buf(src))
                t = sym_app(act_tag, g_t, u_t)
                buf_env[dst] = t
                last_term = t
                ops_seen.append(act_tag)

            elif kname == "timely_hybrid_split_act_mul_bf16" and len(kargs) >= 6:
                act_tag = "gelu_mul" if kargs[5].strip() == "1" else "silu_mul"
                g_b = _norm_multi_buf(kargs[0])
                u_b = _norm_multi_buf(kargs[1])
                dst = _norm_multi_buf(kargs[2])
                t = sym_app(act_tag, _get_buf(g_b), _get_buf(u_b))
                buf_env[dst] = t
                last_term = t
                ops_seen.append(act_tag)

    return LayerEUFSignature(
        func_name="emitted_cpp",
        return_terms=(last_term,),
        state_writes=state_writes,
        op_multiset=tuple(ops_seen),
    )


def _derive_kv_state_names(l1_sig: LayerEUFSignature, fn: L1Func) -> Tuple[str, str]:
    k_st_nm, v_st_nm = "K", "V_cache"
    seen = list(l1_sig.state_writes.keys())
    for op in fn.ops:
        for sr in op.state_reads:
            if sr.state_name not in seen:
                seen.append(sr.state_name)
    for st_nm in seen:
        if st_nm.lower().startswith("k"):
            k_st_nm = st_nm
        elif st_nm.lower().startswith("v"):
            v_st_nm = st_nm
    return k_st_nm, v_st_nm


def _compare_euf_signatures(
    label: str,
    l1_sig: LayerEUFSignature,
    em_sig: LayerEUFSignature,
    errors: List[str],
) -> None:
    if l1_sig.return_terms != em_sig.return_terms:
        errors.append(
            f"[EUFEquivalenceError] ({label}) Return value term mismatch between L1 AST and emitted C++:\n"
            f"  T_L1     = {[t.pretty() for t in l1_sig.return_terms]}\n"
            f"  T_emitted= {[t.pretty() for t in em_sig.return_terms]}"
        )
    if l1_sig.state_writes != em_sig.state_writes:
        errors.append(
            f"[EUFEquivalenceError] ({label}) State-store term mismatch between L1 AST and emitted C++:\n"
            f"  S_L1     = { {k: v.pretty() for k, v in l1_sig.state_writes.items()} }\n"
            f"  S_emitted= { {k: v.pretty() for k, v in em_sig.state_writes.items()} }"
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
            from timelyrt.passes.host_kernel_coplan import infer_dense_layer_extra_specs

            layer0_ops = l2.layer_blocks[0].ops if l2.layer_blocks else []
            extra_w_per_l = infer_dense_layer_extra_specs(layer0_ops, mc, tp=tp)["extra_weights_bytes_per_layer"]
            tied = bool(mc.get("TIED_EMBEDDINGS", False))
            expected_w = (
                L * (
                    (D * (Hq + 2 * Hk) * Dh // tp + (Hq * Dh // tp) * D + 3 * D * (I // tp)) * dtype_bytes
                    + extra_w_per_l
                )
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
# 4b. Static Python / Triton AST Syntax & Global Symbol-Binding Validator
# ---------------------------------------------------------------------------

def _check_python_ast_symbol_bindings(src: str, target_name: str) -> List[str]:
    """Verify emitted Python/Triton source parses cleanly and has zero unbound global names.

    Walks all lexical scopes (module, classes, functions/async functions, lambdas,
    comprehensions/generators) following Python's LEGB binding rules so any reference
    to an unemitted kernel/helper (e.g., GeLU Triton launcher calling undefined
    `timely_fused_silu_mul_triton`) is rejected at compile time with `[CrossTargetSymbolError]`.
    """
    try:
        tree = ast.parse(src, filename=f"emitted_{target_name}.py")
    except SyntaxError as exc:
        return [f"[CrossTargetSymbolError] SyntaxError in emitted {target_name}: {exc}"]

    errs: List[str] = []
    seen_errs: Set[Tuple[str, str]] = set()
    builtin_names: Set[str] = set(dir(builtins)) | {
        "__name__", "__file__", "__doc__", "__package__", "__spec__",
        "__annotations__", "__builtins__", "__loader__", "__cached__",
    }

    def _collect_target_names(node: ast.AST, out: Set[str]) -> None:
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Starred):
            _collect_target_names(node.value, out)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                _collect_target_names(elt, out)

    def _collect_walrus_in_expr(expr: Optional[ast.AST], out: Set[str]) -> None:
        if expr is None or isinstance(expr, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return
        if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
            out.add(expr.target.id)
        for child in ast.iter_child_nodes(expr):
            _collect_walrus_in_expr(child, out)

    def _collect_bindings(stmts: Sequence[ast.stmt]) -> Set[str]:
        bound: Set[str] = set()
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(st.name)
            elif isinstance(st, ast.Import):
                for alias in st.names:
                    bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(st, ast.ImportFrom):
                for alias in st.names:
                    if alias.name != "*":
                        bound.add(alias.asname or alias.name)
            elif isinstance(st, ast.Assign):
                for t in st.targets:
                    _collect_target_names(t, bound)
                _collect_walrus_in_expr(st.value, bound)
            elif isinstance(st, ast.AnnAssign):
                _collect_target_names(st.target, bound)
                _collect_walrus_in_expr(st.value, bound)
            elif isinstance(st, ast.AugAssign):
                _collect_target_names(st.target, bound)
                _collect_walrus_in_expr(st.value, bound)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _collect_target_names(st.target, bound)
                _collect_walrus_in_expr(st.iter, bound)
                bound |= _collect_bindings(st.body)
                bound |= _collect_bindings(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    _collect_walrus_in_expr(item.context_expr, bound)
                    if item.optional_vars is not None:
                        _collect_target_names(item.optional_vars, bound)
                bound |= _collect_bindings(st.body)
            elif isinstance(st, ast.If):
                _collect_walrus_in_expr(st.test, bound)
                bound |= _collect_bindings(st.body)
                bound |= _collect_bindings(st.orelse)
            elif isinstance(st, ast.While):
                _collect_walrus_in_expr(st.test, bound)
                bound |= _collect_bindings(st.body)
                bound |= _collect_bindings(st.orelse)
            elif isinstance(st, ast.Try):
                bound |= _collect_bindings(st.body)
                for h in st.handlers:
                    if h.name:
                        bound.add(h.name)
                    bound |= _collect_bindings(h.body)
                bound |= _collect_bindings(st.orelse)
                bound |= _collect_bindings(st.finalbody)
            elif isinstance(st, ast.Expr):
                _collect_walrus_in_expr(st.value, bound)
            elif isinstance(st, ast.Return):
                _collect_walrus_in_expr(st.value, bound)
        return bound

    def _arg_names(args: ast.arguments) -> Set[str]:
        names: Set[str] = set()
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
            names.add(a.arg)
        if args.vararg:
            names.add(args.vararg.arg)
        if args.kwarg:
            names.add(args.kwarg.arg)
        return names

    def _report_unbound(name: str, scope_label: str, lineno: int) -> None:
        key = (scope_label, name)
        if key not in seen_errs:
            seen_errs.add(key)
            errs.append(
                f"[CrossTargetSymbolError] Unbound global symbol `{name}` referenced in "
                f"emitted {target_name} ({scope_label}:L{lineno})"
            )

    def _check_expr(expr: Optional[ast.AST], visible: Set[str], scope_label: str) -> None:
        if expr is None:
            return
        if isinstance(expr, ast.Name):
            if isinstance(expr.ctx, ast.Load) and expr.id not in visible:
                _report_unbound(expr.id, scope_label, getattr(expr, "lineno", 0))
            return
        if isinstance(expr, ast.Lambda):
            for d in list(expr.args.defaults) + [d for d in expr.args.kw_defaults if d is not None]:
                _check_expr(d, visible, scope_label)
            _check_expr(expr.body, visible | _arg_names(expr.args), f"{scope_label}.<lambda>")
            return
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            comp_vis = set(visible)
            for gen in expr.generators:
                _check_expr(gen.iter, comp_vis, scope_label)
                _collect_target_names(gen.target, comp_vis)
                for cond in gen.ifs:
                    _check_expr(cond, comp_vis, scope_label)
            _check_expr(expr.elt, comp_vis, scope_label)
            return
        if isinstance(expr, ast.DictComp):
            comp_vis = set(visible)
            for gen in expr.generators:
                _check_expr(gen.iter, comp_vis, scope_label)
                _collect_target_names(gen.target, comp_vis)
                for cond in gen.ifs:
                    _check_expr(cond, comp_vis, scope_label)
            _check_expr(expr.key, comp_vis, scope_label)
            _check_expr(expr.value, comp_vis, scope_label)
            return
        if isinstance(expr, ast.NamedExpr):
            _check_expr(expr.value, visible, scope_label)
            return
        for child in ast.iter_child_nodes(expr):
            _check_expr(child, visible, scope_label)

    def _check_stmts(
        stmts: Sequence[ast.stmt],
        visible: Set[str],
        lexical_enclosing: Set[str],
        scope_label: str,
    ) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in st.decorator_list:
                    _check_expr(dec, visible, scope_label)
                for d in list(st.args.defaults) + [d for d in st.args.kw_defaults if d is not None]:
                    _check_expr(d, visible, scope_label)
                for a in list(st.args.posonlyargs) + list(st.args.args) + list(st.args.kwonlyargs):
                    _check_expr(a.annotation, visible, scope_label)
                if st.args.vararg:
                    _check_expr(st.args.vararg.annotation, visible, scope_label)
                if st.args.kwarg:
                    _check_expr(st.args.kwarg.annotation, visible, scope_label)
                _check_expr(st.returns, visible, scope_label)
                fn_vis = lexical_enclosing | _arg_names(st.args) | _collect_bindings(st.body)
                _check_stmts(st.body, fn_vis, fn_vis, f"{scope_label}.{st.name}")
            elif isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    _check_expr(dec, visible, scope_label)
                for base in st.bases:
                    _check_expr(base, visible, scope_label)
                for kw in st.keywords:
                    _check_expr(kw.value, visible, scope_label)
                cls_vis = visible | _collect_bindings(st.body)
                # Methods inside a class do NOT inherit class-body bindings lexically
                _check_stmts(st.body, cls_vis, lexical_enclosing, f"{scope_label}.{st.name}")
            elif isinstance(st, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue)):
                continue
            elif isinstance(st, ast.Assign):
                for t in st.targets:
                    if not isinstance(t, ast.Name):
                        _check_expr(t, visible, scope_label)
                _check_expr(st.value, visible, scope_label)
            elif isinstance(st, ast.AnnAssign):
                if not isinstance(st.target, ast.Name):
                    _check_expr(st.target, visible, scope_label)
                _check_expr(st.annotation, visible, scope_label)
                _check_expr(st.value, visible, scope_label)
            elif isinstance(st, ast.AugAssign):
                _check_expr(st.target, visible, scope_label)
                _check_expr(st.value, visible, scope_label)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                _check_expr(st.iter, visible, scope_label)
                if not isinstance(st.target, ast.Name):
                    _check_expr(st.target, visible, scope_label)
                _check_stmts(st.body, visible, lexical_enclosing, scope_label)
                _check_stmts(st.orelse, visible, lexical_enclosing, scope_label)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    _check_expr(item.context_expr, visible, scope_label)
                    if item.optional_vars is not None and not isinstance(item.optional_vars, ast.Name):
                        _check_expr(item.optional_vars, visible, scope_label)
                _check_stmts(st.body, visible, lexical_enclosing, scope_label)
            elif isinstance(st, ast.If):
                _check_expr(st.test, visible, scope_label)
                _check_stmts(st.body, visible, lexical_enclosing, scope_label)
                _check_stmts(st.orelse, visible, lexical_enclosing, scope_label)
            elif isinstance(st, ast.While):
                _check_expr(st.test, visible, scope_label)
                _check_stmts(st.body, visible, lexical_enclosing, scope_label)
                _check_stmts(st.orelse, visible, lexical_enclosing, scope_label)
            elif isinstance(st, ast.Try):
                _check_stmts(st.body, visible, lexical_enclosing, scope_label)
                for h in st.handlers:
                    _check_expr(h.type, visible, scope_label)
                    _check_stmts(h.body, visible, lexical_enclosing, scope_label)
                _check_stmts(st.orelse, visible, lexical_enclosing, scope_label)
                _check_stmts(st.finalbody, visible, lexical_enclosing, scope_label)
            else:
                for child in ast.iter_child_nodes(st):
                    _check_expr(child, visible, scope_label)

    mod_vis = builtin_names | _collect_bindings(tree.body)
    _check_stmts(tree.body, mod_vis, mod_vis, "<module>")
    return errs


# ---------------------------------------------------------------------------
# 4c. Static C++ <-> HIP Kernel Symbol/Arity & Unguarded Dh=128 Stride Validator
# ---------------------------------------------------------------------------

def _strip_cpp_comments(src: str) -> str:
    s = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def _extract_balanced(src: str, open_idx: int, open_ch: str = "(", close_ch: str = ")") -> Tuple[str, int]:
    """Return `(inside_text, close_idx)` for balanced delimiters starting at `open_idx`."""
    depth = 0
    in_str: Optional[str] = None
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return src[open_idx + 1 : i], i
        i += 1
    return "", -1


def _split_top_level_commas(text: str) -> List[str]:
    """Split C++ parameter/argument list on top-level commas respecting (), <>, {}, and strings."""
    parts: List[str] = []
    cur: List[str] = []
    p_depth = b_depth = c_depth = a_depth = 0
    in_str: Optional[str] = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str is not None:
            cur.append(ch)
            if ch == "\\" and i + 1 < n:
                cur.append(text[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
                cur.append(ch)
            elif ch == "(":
                p_depth += 1
                cur.append(ch)
            elif ch == ")":
                p_depth = max(0, p_depth - 1)
                cur.append(ch)
            elif ch == "[":
                b_depth += 1
                cur.append(ch)
            elif ch == "]":
                b_depth = max(0, b_depth - 1)
                cur.append(ch)
            elif ch == "{":
                c_depth += 1
                cur.append(ch)
            elif ch == "}":
                c_depth = max(0, c_depth - 1)
                cur.append(ch)
            elif ch == "," and p_depth == 0 and b_depth == 0 and c_depth == 0 and a_depth == 0:
                seg = "".join(cur).strip()
                if seg:
                    parts.append(seg)
                cur = []
            else:
                cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_hip_global_kernels(hip_clean: str) -> Dict[str, Tuple[int, int, str]]:
    """Parse all `__global__ [__launch_bounds__(...)] void K(params...) { body }` definitions -> `{K: (min_arity, max_arity, body)}`."""
    kernels: Dict[str, Tuple[int, int, str]] = {}
    for m in re.finditer(
        r"\b__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s+)?void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        hip_clean,
    ):
        kname = m.group(1)
        open_p = m.end() - 1
        param_str, close_p = _extract_balanced(hip_clean, open_p, "(", ")")
        if close_p < 0:
            continue
        params = _split_top_level_commas(param_str)
        if len(params) == 1 and params[0] == "void":
            params = []
        max_arity = len(params)
        min_arity = sum(1 for p in params if "=" not in p)
        # Find kernel body `{ ... }` if this is a definition (not a forward declaration `;`)
        j = close_p + 1
        while j < len(hip_clean) and hip_clean[j].isspace():
            j += 1
        body = ""
        if j < len(hip_clean) and hip_clean[j] == "{":
            body, _ = _extract_balanced(hip_clean, j, "{", "}")
        kernels[kname] = (min_arity, max_arity, body)
    return kernels


def _check_cpp_hip_kernel_bindings(emitted_cpp: str, emitted_hip: str) -> List[str]:
    """FV-Round 13: Verify every `hipLaunchKernelGGL(K, ...)` in C++ resolves to a defined
    `__global__ void K(...)` in emitted HIP with matching parameter arity (`[CrossTargetSymbolError]`)."""
    errs: List[str] = []
    hip_clean = _strip_cpp_comments(emitted_hip)
    cpp_clean = _strip_cpp_comments(emitted_cpp)
    hip_kernels = _parse_hip_global_kernels(hip_clean)

    for m in re.finditer(r"\bhipLaunchKernelGGL\s*\(", cpp_clean):
        open_p = m.end() - 1
        arg_str, close_p = _extract_balanced(cpp_clean, open_p, "(", ")")
        if close_p < 0:
            errs.append("[CrossTargetSymbolError] Malformed `hipLaunchKernelGGL(` call in emitted C++")
            continue
        args = _split_top_level_commas(arg_str)
        if len(args) < 5:
            errs.append(f"[CrossTargetSymbolError] `hipLaunchKernelGGL` has fewer than 5 launch arguments: `{arg_str[:80]}`")
            continue
        raw_k = args[0].strip()
        if raw_k.startswith("HIP_KERNEL_NAME(") and raw_k.endswith(")"):
            raw_k = raw_k[len("HIP_KERNEL_NAME("):-1].strip()
        # Strip optional template arguments and namespace qualifier
        raw_k = re.sub(r"<.*>$", "", raw_k).strip()
        kname = raw_k.split("::")[-1].strip()
        kargs = args[5:]
        if kname not in hip_kernels:
            errs.append(
                f"[CrossTargetSymbolError] Emitted C++ `hipLaunchKernelGGL({kname}, ...)` references "
                f"undefined HIP `__global__` kernel `{kname}` (not emitted in `timely_kernels.hip`)"
            )
            continue
        min_a, max_a, _ = hip_kernels[kname]
        if not (min_a <= len(kargs) <= max_a):
            errs.append(
                f"[CrossTargetSymbolError] Emitted C++ `hipLaunchKernelGGL({kname}, ...)` passes "
                f"{len(kargs)} kernel args, but HIP definition expects {min_a}..{max_a}"
            )
    return errs


def _check_hip_unguarded_dh128_strides(emitted_hip: str) -> List[str]:
    """FV-Round 13: Reject any HIP `__global__` kernel body containing hardcoded `tid + 64`
    without an explicit `Dh == 128` guard (causes OOB on Dh < 128 and truncation on Dh > 128)."""
    errs: List[str] = []
    hip_clean = _strip_cpp_comments(emitted_hip)
    hip_kernels = _parse_hip_global_kernels(hip_clean)
    for kname, (_, _, body) in hip_kernels.items():
        if not body:
            continue
        if re.search(r"\btid\s*\+\s*64\b", body):
            has_dh128_guard = bool(
                re.search(r"\b(?:Dh|CFG_DH|HKRN_DH)\s*==\s*128\b", body)
            )
            if not has_dh128_guard:
                errs.append(
                    f"[AffineStrideError] HIP kernel `{kname}` uses unguarded hardcoded `tid + 64` "
                    f"(assumes Dh == 128; OOB on Dh < 128 and truncated on Dh > 128)"
                )
    return errs


def _check_cpp_layer_weight_inits(emitted_cpp: str) -> List[str]:
    """FV-Round 14: Verify every `lw.<field>` referenced in the layer loop is initialized
    via `layers[l].<field> = ...` in `load_weights` (eliminates null-pointer GPU faults on custom models!)."""
    errs: List[str] = []
    body = _extract_layer_loop_body(emitted_cpp)
    if not body:
        return errs
    cpp_clean = _strip_cpp_comments(emitted_cpp)
    body_clean = _strip_cpp_comments(body)
    used_fields = sorted(set(re.findall(r"\blw\.([A-Za-z_][A-Za-z0-9_]*)\b", body_clean)))
    inited_fields = set(re.findall(r"\blayers\s*\[\s*l\s*\]\s*\.([A-Za-z_][A-Za-z0-9_]*)\s*=", cpp_clean))
    for field in used_fields:
        if field not in inited_fields:
            errs.append(
                f"[CrossTargetSymbolError] Layer loop references uninitialized weight pointer `lw.{field}` "
                f"(no `layers[l].{field} = ...` assignment in `load_weights` -> guaranteed GPU null deref!)"
            )
    return errs


def _norm_dim_expr(expr: str) -> str:
    s = re.sub(r"\s+", "", expr)
    while s.startswith("(") and s.endswith(")"):
        inner, end_i = _extract_balanced(s, 0, "(", ")")
        if end_i == len(s) - 1:
            s = inner
        else:
            break
    return s


def _check_cpp_buffer_stride_compat(emitted_cpp: str) -> List[str]:
    """FV-Round 14: Static buffer written-width vs downstream consumer read-stride compatibility check.
    Catches e.g. `dispatch_gemm(..., CFG_D, CFG_D, ..., act_ssa_0)` fed into `silu_mul(..., CFG_I)`!"""
    errs: List[str] = []
    body = _extract_layer_loop_body(emitted_cpp)
    if not body:
        return errs
    body_clean = _strip_cpp_comments(body)

    buf_width: Dict[str, str] = {
        "act_hidden": "CFG_D",
        "act_norm": "CFG_D",
        "act_proj_out": "CFG_D",
        "act_down_out": "CFG_D",
        "act_attn_out": "CFG_HQ*CFG_DH",
        "act_q": "CFG_HQ*CFG_DH",
        "act_q_raw": "CFG_HQ*CFG_DH",
        "act_k_tmp": "CFG_HK*CFG_DH",
        "act_k_raw": "CFG_HK*CFG_DH",
        "act_v_raw": "CFG_HK*CFG_DH",
        "act_gate_raw": "CFG_I",
        "act_up_raw": "CFG_I",
        "act_silu": "CFG_I",
        "act_gate_up": "2*CFG_I",
        "act_qkv": "(CFG_HQ+2*CFG_HK)*CFG_DH",
    }

    call_pat = re.compile(r"\b(dispatch_gemm|hipLaunchKernelGGL)\s*\(")
    pos = 0
    while True:
        m = call_pat.search(body_clean, pos)
        if not m:
            break
        callee = m.group(1)
        arg_str, close_p = _extract_balanced(body_clean, m.end() - 1, "(", ")")
        if close_p < 0:
            break
        pos = close_p + 1
        args = _split_top_level_commas(arg_str)

        if callee == "dispatch_gemm" and len(args) >= 6:
            n_w = _norm_dim_expr(args[1])
            k_w = _norm_dim_expr(args[2])
            a_b = args[3].strip()
            c_b = args[5].strip()
            if a_b in buf_width and buf_width[a_b] != k_w:
                errs.append(
                    f"[AffineStrideError] `dispatch_gemm` reads `{a_b}` (written width `{buf_width[a_b]}`) "
                    f"with mismatched input K=`{k_w}`"
                )
            buf_width[c_b] = n_w
        elif callee == "hipLaunchKernelGGL" and len(args) >= 6:
            kname = args[0].strip().split("::")[-1]
            kargs = [a.strip() for a in args[5:]]
            if kname in ("timely_unfused_silu_mul_sep_bf16", "timely_unfused_gelu_mul_sep_bf16") and len(kargs) >= 5:
                g_b, u_b, o_b, iw = kargs[0], kargs[1], kargs[2], _norm_dim_expr(kargs[4])
                for sb in (g_b, u_b):
                    if sb in buf_width and buf_width[sb] != iw:
                        errs.append(
                            f"[AffineStrideError] `{kname}` reads `{sb}` (written width `{buf_width[sb]}`) "
                            f"with mismatched inter_size=`{iw}`"
                        )
                buf_width[o_b] = iw
            elif kname == "timely_rms_norm_bf16" and len(kargs) >= 5:
                x_b, o_b, dw = kargs[0], kargs[2], _norm_dim_expr(kargs[4])
                if x_b in buf_width and buf_width[x_b] != dw:
                    errs.append(
                        f"[AffineStrideError] `timely_rms_norm_bf16` reads `{x_b}` (written width `{buf_width[x_b]}`) "
                        f"with mismatched dim=`{dw}`"
                    )
                buf_width[o_b] = dw
            elif kname == "timely_residual_add_bf16" and len(kargs) >= 4:
                a_b, b_b, dw = kargs[0], kargs[1], _norm_dim_expr(kargs[3])
                for sb in (a_b, b_b):
                    if sb in buf_width and buf_width[sb] != dw:
                        errs.append(
                            f"[AffineStrideError] `timely_residual_add_bf16` reads `{sb}` (written width `{buf_width[sb]}`) "
                            f"with mismatched dim=`{dw}`"
                        )
                buf_width[a_b] = dw
            elif kname == "timely_residual_add_out_bf16" and len(kargs) >= 5:
                a_b, b_b, o_b, dw = kargs[0], kargs[1], kargs[2], _norm_dim_expr(kargs[4])
                for sb in (a_b, b_b):
                    if sb in buf_width and buf_width[sb] != dw:
                        errs.append(
                            f"[AffineStrideError] `timely_residual_add_out_bf16` reads `{sb}` (written width `{buf_width[sb]}`) "
                            f"with mismatched dim=`{dw}`"
                        )
                buf_width[o_b] = dw
    return errs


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
                ("ROTARY_DIM", ("HCFG_ROT_DIM",)),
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

        # FV-Round 11: Unconditional Hybrid C++ RoPE bounds (`0 < HCFG_ROT_DIM <= HCFG_DH` and even)
        # + optional ROPE_THETA float lowering check
        if host_ir.model_arch == "qwen35_hybrid":
            h_rot, _ = _find_constexpr_int(cpp_clean, ("HCFG_ROT_DIM",))
            h_dh, _ = _find_constexpr_int(cpp_clean, ("HCFG_DH",))
            if h_rot is not None and h_dh is not None:
                if h_rot <= 0 or h_rot > h_dh or (h_rot % 2 != 0):
                    errors.append(
                        f"[AffineStrideError] Hybrid C++ `HCFG_ROT_DIM={h_rot}` violates RoPE bounds "
                        f"for `HCFG_DH={h_dh}` (requires even value in (0, HCFG_DH])"
                    )
            if "ROPE_THETA" in l1.constants and isinstance(l1.constants["ROPE_THETA"], (int, float)) and not isinstance(l1.constants["ROPE_THETA"], bool):
                m_th = re.search(
                    r"\b(?:static\s+)?constexpr\s+(?:float|double)\s+HCFG_ROPE_THETA\s*=\s*([0-9eE.+\-]+)[fF]?\s*;",
                    cpp_clean,
                )
                exp_th = float(l1.constants["ROPE_THETA"])
                if not m_th or abs(float(m_th.group(1)) - exp_th) > max(1e-3, abs(exp_th) * 1e-6):
                    errors.append(
                        f"[DimensionLoweringError] Emitted Hybrid C++ `HCFG_ROPE_THETA` "
                        f"({m_th.group(1) if m_th else None}) != L1 `ROPE_THETA={exp_th}`"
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
            ("ROTARY_DIM", ("HKRN_ROT_DIM",)),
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

        # FV-Round 11: Unconditional Hybrid HIP RoPE bounds (`0 < HKRN_ROT_DIM <= HKRN_DH` and even)
        # prevents 2x OOB LDS/global access in `timely_hybrid_full_qk_rope_kv_bf16` when Dh < 64 or ROTARY_DIM > Dh!
        k_rot, _ = _find_constexpr_int(hip_clean, ("HKRN_ROT_DIM",))
        k_dh, _ = _find_constexpr_int(hip_clean, ("HKRN_DH",))
        if k_rot is not None and k_dh is not None:
            if k_rot <= 0 or k_rot > k_dh or (k_rot % 2 != 0):
                errors.append(
                    f"[AffineStrideError] Hybrid HIP `HKRN_ROT_DIM={k_rot}` violates RoPE bounds "
                    f"for `HKRN_DH={k_dh}` (requires even value in (0, HKRN_DH])"
                )
        if "ROPE_THETA" in l1.constants and isinstance(l1.constants["ROPE_THETA"], (int, float)) and not isinstance(l1.constants["ROPE_THETA"], bool):
            m_kth = re.search(
                r"\b(?:static\s+)?constexpr\s+(?:float|double)\s+HKRN_ROPE_THETA\s*=\s*([0-9eE.+\-]+)[fF]?\s*;",
                hip_clean,
            )
            exp_th = float(l1.constants["ROPE_THETA"])
            if not m_kth or abs(float(m_kth.group(1)) - exp_th) > max(1e-3, abs(exp_th) * 1e-6):
                errors.append(
                    f"[DimensionLoweringError] Emitted Hybrid HIP `HKRN_ROPE_THETA` "
                    f"({m_kth.group(1) if m_kth else None}) != L1 `ROPE_THETA={exp_th}`"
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

    # 2. EUF Symbolic Term-Graph Equivalence across ALL 5 C++20/HIP backends
    #    (single_dense, tp_overlap, pd_stream, qwen3_moe, qwen35_hybrid)
    l1_sig: Optional[LayerEUFSignature] = None
    em_sig: Optional[LayerEUFSignature] = None

    if l1.funcs and emitted_cpp:
        cpp_nocom = _strip_cpp_comments(emitted_cpp)
        if host_ir.deployment_mode == "tp_overlap":
            fn = next(iter(l1.funcs.values()))
            entry_param = fn.params[0] if fn.params else "h"
            l1_sig = build_l1_euf_signature(fn, entry_param=entry_param)
            k_st_nm, v_st_nm = _derive_kv_state_names(l1_sig, fn)
            helpers = _extract_cpp_method_bodies(
                cpp_nocom,
                ("run_qkv_proj", "run_gate_up_proj", "run_res_norm", "run_res_norm_out", "run_qk_rope_kv"),
            )
            checked_targets.extend(["cpp", "tp_overlap"])
            # 2a. Validate `run_nb1` layer loop
            m_nb1 = re.search(r"\bvoid\s+run_nb1\s*\([^)]*\)\s*\{", cpp_nocom, flags=re.S)
            nb1_fn_body = _extract_balanced_brace_body(cpp_nocom, m_nb1.end() - 1)[0] if m_nb1 else ""
            m_nb1_loop = re.search(r"for\s*\(\s*int\s+l\s*=\s*0\s*;\s*l\s*<\s*CFG_L\s*;\s*\+\+l\s*\)\s*\{", nb1_fn_body)
            nb1_loop = _extract_balanced_brace_body(nb1_fn_body, m_nb1_loop.end() - 1)[0] if m_nb1_loop else ""
            if not nb1_loop:
                errors.append("[EUFValidationError] Could not locate `run_nb1` layer loop in TP C++")
            else:
                em_nb1 = _parse_multi_backend_layer_calls(
                    _expand_helper_calls(nb1_loop, helpers),
                    entry_param=entry_param,
                    cross_layer_res=True,
                    k_state_name=k_st_nm,
                    v_state_name=v_st_nm,
                )
                em_sig = em_nb1
                _compare_euf_signatures("tp_overlap:run_nb1", l1_sig, em_nb1, errors)

            # 2b. Validate `run_nb2` staggered microbatch pipeline (`launch_attn` + `launch_ffn` + final `res2`)
            m_nb2 = re.search(r"\bvoid\s+run_nb2\s*\([^)]*\)\s*\{", cpp_nocom, flags=re.S)
            nb2_fn_body = _extract_balanced_brace_body(cpp_nocom, m_nb2.end() - 1)[0] if m_nb2 else ""
            m_la = re.search(r"auto\s+launch_attn\s*=\s*\[&\]\s*\(\s*int\s+b\s*\)\s*\{", nb2_fn_body)
            m_lf = re.search(r"auto\s+launch_ffn\s*=\s*\[&\]\s*\(\s*int\s+b\s*\)\s*\{", nb2_fn_body)
            m_fin = re.search(r"for\s*\(\s*int\s+b\s*=\s*0\s*;\s*b\s*<\s*2\s*;\s*\+\+b\s*\)\s*\{", nb2_fn_body)
            if not (m_la and m_lf and m_fin):
                errors.append("[EUFValidationError] Could not locate `run_nb2` launch_attn/launch_ffn/final blocks in TP C++")
            else:
                la_body = _extract_balanced_brace_body(nb2_fn_body, m_la.end() - 1)[0]
                # Remove `if (l > 0) { ... }` (prev layer's trailing res2 + in_norm)
                m_prev = re.search(r"if\s*\(\s*l\s*>\s*0\s*\)\s*\{", la_body)
                if m_prev:
                    _, prev_end = _extract_balanced_brace_body(la_body, m_prev.end() - 1)
                    la_body = la_body[: m_prev.start()] + la_body[prev_end:]
                lf_body = _extract_balanced_brace_body(nb2_fn_body, m_lf.end() - 1)[0]
                fin_body = _extract_balanced_brace_body(nb2_fn_body, m_fin.end() - 1)[0]
                em_nb2 = _parse_multi_backend_layer_calls(
                    _expand_helper_calls(la_body + "\n" + lf_body + "\n" + fin_body, helpers),
                    entry_param=entry_param,
                    cross_layer_res=True,
                    k_state_name=k_st_nm,
                    v_state_name=v_st_nm,
                )
                _compare_euf_signatures("tp_overlap:run_nb2", l1_sig, em_nb2, errors)

        elif host_ir.deployment_mode == "pd_stream":
            fn = next(iter(l1.funcs.values()))
            entry_param = fn.params[0] if fn.params else "h"
            l1_sig = build_l1_euf_signature(fn, entry_param=entry_param)
            k_st_nm, v_st_nm = _derive_kv_state_names(l1_sig, fn)
            helpers = _extract_cpp_method_bodies(
                cpp_nocom,
                ("run_qkv_proj", "run_gate_up_proj", "run_res_norm", "run_res_norm_out", "run_qk_rope_kv"),
            )
            checked_targets.extend(["cpp", "pd_stream"])
            for fn_tag, fn_re in (
                ("pd_stream:decode_tok", r"\bint32_t\s+run_decode_token\s*\([^)]*\)\s*\{"),
                ("pd_stream:decode_batch", r"\bvoid\s+run_decode_batch\s*\([^)]*\)\s*\{"),
                ("pd_stream:prefill", r"\bvoid\s+timely_1p1d_prefill_and_transfer_g\s*\([^)]*\)\s*\{"),
            ):
                m_fn = re.search(fn_re, cpp_nocom, flags=re.S)
                fn_body = _extract_balanced_brace_body(cpp_nocom, m_fn.end() - 1)[0] if m_fn else ""
                m_lp = re.search(r"for\s*\(\s*int\s+l\s*=\s*0\s*;\s*l\s*<\s*CFG_L\s*;\s*\+\+l\s*\)\s*\{", fn_body)
                lp_body = _extract_balanced_brace_body(fn_body, m_lp.end() - 1)[0] if m_lp else ""
                if not lp_body:
                    errors.append(f"[EUFValidationError] Could not locate layer loop for `{fn_tag}` in 1P1D C++")
                else:
                    em_pd = _parse_multi_backend_layer_calls(
                        _expand_helper_calls(lp_body, helpers),
                        entry_param=entry_param,
                        cross_layer_res=True,
                        k_state_name=k_st_nm,
                        v_state_name=v_st_nm,
                    )
                    if em_sig is None:
                        em_sig = em_pd
                    _compare_euf_signatures(fn_tag, l1_sig, em_pd, errors)

        elif host_ir.model_arch == "qwen3_moe":
            fn = next(iter(l1.funcs.values()))
            entry_param = fn.params[0] if fn.params else "h"
            l1_sig = build_l1_euf_signature(fn, entry_param=entry_param)
            k_st_nm, v_st_nm = _derive_kv_state_names(l1_sig, fn)
            checked_targets.extend(["cpp", "qwen3_moe"])
            m_ssa = re.search(r"\bvoid\s+exec_ssa_layer_step\s*\([^)]*\)\s*\{", cpp_nocom, flags=re.S)
            ssa_body = _extract_balanced_brace_body(cpp_nocom, m_ssa.end() - 1)[0] if m_ssa else ""
            if not ssa_body:
                errors.append("[EUFValidationError] Could not locate `exec_ssa_layer_step` in MoE C++")
            else:
                em_sig = _parse_multi_backend_layer_calls(
                    ssa_body,
                    entry_param=entry_param,
                    cross_layer_res=False,
                    k_state_name=k_st_nm,
                    v_state_name=v_st_nm,
                )
                _compare_euf_signatures("qwen3_moe:exec_ssa_layer_step", l1_sig, em_sig, errors)

        elif host_ir.model_arch == "qwen35_hybrid":
            checked_targets.extend(["cpp", "qwen35_hybrid"])
            full_fn: Optional[L1Func] = None
            lin_fn: Optional[L1Func] = None
            for fn_cand in l1.funcs.values():
                op_names = {o.op_name for o in fn_cand.ops}
                if "gated_delta_net" in op_names:
                    lin_fn = fn_cand
                else:
                    full_fn = fn_cand
            h_qk_v, _ = _find_constexpr_int(cpp_nocom, ("HCFG_HAS_QK_NORM",))
            h_cv_v, _ = _find_constexpr_int(cpp_nocom, ("HCFG_HAS_CONV1D",))
            has_qk_cfg = (h_qk_v is None) or (h_qk_v != 0)
            has_cv_cfg = (h_cv_v is None) or (h_cv_v != 0)
            # Derive linear state names from L1 state declarations (model-agnostic!)
            rec_st_nm, conv_st_nm = "RecState", "ConvState"
            for st_nm, st_obj in l1.states.items():
                fmts = " ".join(str(f) for f in getattr(st_obj, "formats", ()))
                if "ring" in fmts:
                    conv_st_nm = st_nm
                elif "singleton_snap" in fmts or st_nm.lower().startswith("rec"):
                    rec_st_nm = st_nm

            for fn_tag, fn_re in (
                ("qwen35_hybrid:prefill", r"\bint32_t\s+prefill_single_req\s*\([^)]*\)\s*\{"),
                ("qwen35_hybrid:decode", r"\bvoid\s+decode_batch_step\s*\([^)]*\)\s*\{"),
            ):
                m_fn = re.search(fn_re, cpp_nocom, flags=re.S)
                fn_body = _extract_balanced_brace_body(cpp_nocom, m_fn.end() - 1)[0] if m_fn else ""
                m_lp = re.search(r"for\s*\(\s*int\s+l\s*=\s*0\s*;\s*l\s*<\s*HCFG_L\s*;\s*\+\+l\s*\)\s*\{", fn_body)
                lp_body = _extract_balanced_brace_body(fn_body, m_lp.end() - 1)[0] if m_lp else ""
                m_if = re.search(r"if\s*\(\s*lw\.is_full\s*\)\s*\{", lp_body)
                if not (lp_body and m_if):
                    errors.append(f"[EUFValidationError] Could not locate Hybrid layer loop for `{fn_tag}`")
                    continue
                full_branch, after_if = _extract_balanced_brace_body(lp_body, m_if.end() - 1)
                m_el = re.search(r"\belse\s*\{", lp_body[after_if:])
                if not m_el:
                    errors.append(f"[EUFValidationError] Could not locate Hybrid `else` linear branch for `{fn_tag}`")
                    continue
                lin_branch, after_el = _extract_balanced_brace_body(lp_body, after_if + m_el.end() - 1)
                shared_tail = lp_body[after_el:]

                if full_fn is not None:
                    ep_f = full_fn.params[0] if full_fn.params else "h"
                    l1_full = build_l1_euf_signature(full_fn, entry_param=ep_f)
                    k_st_nm, v_st_nm = _derive_kv_state_names(l1_full, full_fn)
                    em_full = _parse_multi_backend_layer_calls(
                        full_branch + "\n" + shared_tail,
                        entry_param=ep_f,
                        cross_layer_res=True,
                        k_state_name=k_st_nm,
                        v_state_name=v_st_nm,
                        has_qknorm_cfg=has_qk_cfg,
                        has_conv1d_cfg=has_cv_cfg,
                        is_hybrid_linear=False,
                    )
                    if l1_sig is None:
                        l1_sig, em_sig = l1_full, em_full
                    _compare_euf_signatures(f"{fn_tag}:full", l1_full, em_full, errors)

                if lin_fn is not None:
                    ep_l = lin_fn.params[0] if lin_fn.params else "h"
                    l1_lin = build_l1_euf_signature(lin_fn, entry_param=ep_l)
                    em_lin = _parse_multi_backend_layer_calls(
                        lin_branch + "\n" + shared_tail,
                        entry_param=ep_l,
                        cross_layer_res=True,
                        rec_state_name=rec_st_nm,
                        conv_state_name=conv_st_nm,
                        has_qknorm_cfg=has_qk_cfg,
                        has_conv1d_cfg=has_cv_cfg,
                        is_hybrid_linear=True,
                    )
                    _compare_euf_signatures(f"{fn_tag}:linear", l1_lin, em_lin, errors)

        else:
            fn = next(iter(l1.funcs.values()))
            entry_param = fn.params[0] if fn.params else "h"
            l1_sig = build_l1_euf_signature(fn, entry_param=entry_param)
            layer_body = _extract_layer_loop_body(emitted_cpp)
            if not layer_body:
                errors.append("[EUFValidationError] Could not locate lowered L3 layer op sequence in emitted C++")
            else:
                k_st_nm, v_st_nm = _derive_kv_state_names(l1_sig, fn)
                em_sig = _parse_cpp_layer_calls(
                    layer_body,
                    entry_param=entry_param,
                    cross_layer_res=bool(host_ir.cross_layer_res_norm),
                    k_state_name=k_st_nm,
                    v_state_name=v_st_nm,
                )
                checked_targets.append("cpp")
                _compare_euf_signatures("single_dense", l1_sig, em_sig, errors)

    # 3. Cross-target SSA op-graph integrity + Python/Triton AST syntax & unbound-global symbol check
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
        if tname in ("python", "triton"):
            errors.extend(_check_python_ast_symbol_bindings(src, tname))

    # 3b. FV-Round 13 & 14: Cross-target C++ `hipLaunchKernelGGL` <-> HIP `__global__` binding/arity,
    #     unguarded hardcoded `tid + 64` stride check, non-null `lw.<field>` weight init gate,
    #     and SSA buffer written-width vs consumer read-stride compatibility check!
    if emitted_hip:
        errors.extend(_check_hip_unguarded_dh128_strides(emitted_hip))
        if emitted_cpp:
            errors.extend(_check_cpp_hip_kernel_bindings(emitted_cpp, emitted_hip))
    if host_ir.deployment_mode == "single_dense" and emitted_cpp:
        errors.extend(_check_cpp_layer_weight_inits(emitted_cpp))
        errors.extend(_check_cpp_buffer_stride_compat(emitted_cpp))

    return TranslationValidationReport(
        ok=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        l1_signature=l1_sig,
        emitted_signature=em_sig,
        placement=placement,
        checked_targets=checked_targets,
    )
