"""t-Preserving Operator Fusion & Shared-Input GEMM Merging Pass (Section 5.3 & Table 4).

Rules derived from Timely's formal semantics:
  1. Consecutive memory-bound operations (`compute_mem`) along sequential chains fuse
     into one custom kernel across logical phases whenever NO concurrent consumer
     observes an intermediate `timeof` value (`exposes_timeof == False`).
  2. Fusion stops at GEMM, attention, collective, explicit cast, or externally
     observed `timeof(x)` boundaries.
  3. Independent same-phase GEMMs sharing an input (`q_proj`, `k_proj`, `v_proj`
     sharing `h_norm`; `gate_proj`, `up_proj` sharing `h_ffn_in`) merge into one
     wider matrix multiplication (`qkv_proj`, `gate_up_proj`).
  4. Cross-layer residual+norm fusion: trailing `res2` of layer `l` merges with
     leading `in_norm` of layer `l+1` into `fused_residual_rms_norm`!
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from timelyrt.ir.l2_unified import L2LayerBlock, L2Module, L2OpNode


def _merge_shared_input_gemms(ops: List[L2OpNode]) -> Tuple[List[L2OpNode], int]:
    """Merge same-phase GEMMs sharing an input & merge_group into one wider GEMM.

    FV-Round 12 SSA-Faithfulness Rules:
      - `mgroup == "qkv"`: merge ONLY when all 3 projections (`q_proj`, `k_proj`, `v_proj`)
        share the exact same input, and ALWAYS reorder into canonical physical `[Q, K, V]`
        order (`("q_proj", "k_proj", "v_proj")`) so out-of-order statements never misalign
        weights and dual-latent MLA (`q_proj(q_lat)` vs `k_proj/v_proj(kv_lat)`) never
        mis-merges 2-way `(k_proj, v_proj)` into a 3-way `qkv_proj`.
      - `mgroup == "gate_up"`: merge ONLY when both `gate_proj` and `up_proj` share the exact
        same input AND every downstream consumer of their outputs is `silu_mul`/`gelu_mul`
        reading them in strict canonical order `(gate_out, up_out)` (non-commutative swaps
        like `silu_mul(u, g)`, `gelu_mul(u, g)`, or same-source `silu_mul(g, g)` stay unfused
        in separate buffers).
    """
    out: List[L2OpNode] = []
    merged_count = 0
    i = 0
    while i < len(ops):
        op = ops[i]
        mgroup = op.attrs.get("merge_group")
        if op.kind == "compute_gemm" and mgroup and not op.exposes_timeof:
            group = [op]
            j = i + 1
            while (
                j < len(ops)
                and ops[j].kind == "compute_gemm"
                and ops[j].attrs.get("merge_group") == mgroup
                and ops[j].phase_order == op.phase_order
                and ops[j].inputs == op.inputs
                and not ops[j].exposes_timeof
            ):
                group.append(ops[j])
                j += 1

            can_merge = False
            canonical_group = group
            if mgroup == "qkv":
                names = {g.op_name for g in group}
                if len(group) == 3 and names == {"q_proj", "k_proj", "v_proj"}:
                    by_name = {g.op_name: g for g in group}
                    canonical_group = [by_name["q_proj"], by_name["k_proj"], by_name["v_proj"]]
                    can_merge = True
            elif mgroup == "gate_up":
                names = {g.op_name for g in group}
                if len(group) == 2 and names == {"gate_proj", "up_proj"}:
                    by_name = {g.op_name: g for g in group}
                    canonical_group = [by_name["gate_proj"], by_name["up_proj"]]
                    g_out = canonical_group[0].outputs[0] if canonical_group[0].outputs else ""
                    u_out = canonical_group[1].outputs[0] if canonical_group[1].outputs else ""
                    gu_set = {g_out, u_out}
                    consumers = [
                        c for c in ops[j:]
                        if any(inp in gu_set for inp in c.inputs)
                    ]
                    if not consumers or all(
                        c.op_name in ("silu_mul", "gelu_mul") and tuple(c.inputs) == (g_out, u_out)
                        for c in consumers
                    ):
                        can_merge = True
            elif len(group) > 1:
                can_merge = True

            if can_merge:
                outs = tuple(o for g in canonical_group for o in g.outputs)
                merged_name = f"{mgroup}_proj"
                out.append(
                    L2OpNode(
                        node_id=f"merged_{merged_name}",
                        op_name=merged_name,
                        kind="compute_gemm",
                        stream=op.stream,
                        inputs=op.inputs,
                        outputs=outs,
                        launch_time=op.launch_time,
                        phase_order=op.phase_order,
                        attrs={
                            "merged_from": [g.op_name for g in canonical_group],
                            "merge_group": mgroup,
                        },
                    )
                )
                merged_count += len(canonical_group) - 1
                i = j
                continue
        out.append(op)
        i += 1
    return out, merged_count


_QKV_MEM_FAMILY = {"q_norm", "k_norm", "rope", "k_store", "v_store"}


def _fuse_mem_chains(ops: List[L2OpNode]) -> Tuple[List[L2OpNode], int, int]:
    """C-1 Fix: Fuse consecutive SSA-connected memory-bound ops unless an intermediate
    exposes `timeof`, preserving ALL external SSA inputs, ALL externally live SSA outputs,
    and exact constituent `sub_ops` metadata for lossless codegen & translation validation."""
    unfused_custom = sum(1 for o in ops if o.kind == "compute_mem")
    out: List[L2OpNode] = []
    n = len(ops)
    i = 0
    while i < n:
        op = ops[i]
        if op.kind != "compute_mem":
            out.append(op)
            i += 1
            continue

        chain = [op]
        chain_defs = set(op.outputs)
        j = i + 1
        while j < n:
            prev = chain[-1]
            nxt = ops[j]
            # Stop if previous op exposes an intermediate timeof to another stream!
            if prev.exposes_timeof:
                break
            if nxt.kind != "compute_mem" or nxt.stream != prev.stream:
                break
            # C-1 SSA dependency check: only fuse `nxt` if it consumes a value produced in `chain`
            # OR participates in the same Q/K/V post-projection head chain (e.g., q_norm + k_norm + rope + k_store + v_store).
            ssa_connected = any(inp in chain_defs for inp in nxt.inputs)
            same_qkv_post_chain = (prev.op_name in _QKV_MEM_FAMILY and nxt.op_name in _QKV_MEM_FAMILY)
            if not (ssa_connected or same_qkv_post_chain):
                break
            chain.append(nxt)
            chain_defs.update(nxt.outputs)
            j += 1

        if len(chain) == 1:
            out.append(op)
        else:
            fused_names = tuple(c.op_name for c in chain)
            fused_id = "fused_" + "_".join(fused_names)
            # Collect ALL external inputs needed by ANY op in `chain` (in deterministic order)
            seen_defs: set[str] = set()
            fused_inputs_list: List[str] = []
            for c in chain:
                for inp in c.inputs:
                    if inp not in seen_defs and inp not in fused_inputs_list:
                        fused_inputs_list.append(inp)
                seen_defs.update(c.outputs)
            # Collect ALL outputs produced in `chain` that are read by ops AFTER `chain` (plus final op's outputs)
            after_uses = {inp for later in ops[j:] for inp in later.inputs}
            fused_outputs_list: List[str] = []
            for c_idx, c in enumerate(chain):
                is_last_in_chain = (c_idx == len(chain) - 1)
                for o in c.outputs:
                    if (is_last_in_chain or o in after_uses) and o not in fused_outputs_list:
                        fused_outputs_list.append(o)
            sub_ops = [
                {
                    "node_id": c.node_id,
                    "op_name": c.op_name,
                    "inputs": list(c.inputs),
                    "outputs": list(c.outputs),
                    "attrs": dict(c.attrs),
                }
                for c in chain
            ]
            out.append(
                L2OpNode(
                    node_id=fused_id,
                    op_name=fused_id,
                    kind="fused_region",
                    stream=chain[0].stream,
                    inputs=tuple(fused_inputs_list),
                    outputs=tuple(fused_outputs_list),
                    launch_time=chain[0].launch_time,
                    phase_order=chain[0].phase_order,
                    fused_ops=fused_names,
                    exposes_timeof=chain[-1].exposes_timeof,
                    attrs={"sub_ops": sub_ops},
                )
            )
        i = j

    fused_custom = sum(1 for o in out if o.kind in ("compute_mem", "fused_region"))
    return out, unfused_custom, fused_custom


def run_t_preserving_fusion(l2: L2Module, *, enable_cross_layer_res_norm: bool = True) -> L2Module:
    """Apply t-preserving operator fusion + shared-input GEMM merging across L2Module."""
    total_unfused_custom = 0
    total_fused_custom = 0
    total_gemms_merged = 0
    cross_layer_saved = 0

    for lb in l2.layer_blocks:
        n_layers = len(lb.layer_indices)
        ops, g_merged = _merge_shared_input_gemms(lb.ops)
        ops, unf_c, fus_c = _fuse_mem_chains(ops)
        lb.ops = ops

        total_gemms_merged += g_merged * n_layers
        total_unfused_custom += unf_c * n_layers
        total_fused_custom += fus_c * n_layers

        # Cross-layer fusion: trailing `res2` of layer l fuses with leading `in_norm` of layer l+1
        # (only if neither exposes timeof!)
        if (
            enable_cross_layer_res_norm
            and n_layers > 1
            and lb.ops
            and lb.ops[0].op_name == "rms_norm"
            and not lb.ops[0].exposes_timeof
            and any(o.op_name == "residual_add" and not o.exposes_timeof for o in lb.ops[-2:])
        ):
            # Mark cross-layer fusion directly on the trailing residual_add & leading rms_norm
            lb.ops[0].attrs["fused_with_prev_residual"] = True
            for o in reversed(lb.ops[-2:]):
                if o.op_name == "residual_add" and not o.exposes_timeof:
                    o.attrs["fuse_with_next_norm"] = True
                    break
            # Each boundary between layer l and l+1 saves 1 custom kernel launch
            cross_layer_saved += n_layers - 1

    # Tail nodes (final_norm + sample)
    tail_unfused = sum(1 for o in l2.tail_nodes if o.kind == "compute_mem")
    # Also fuse final layer's res2 with final_norm if allowed
    if (
        enable_cross_layer_res_norm
        and l2.tail_nodes
        and l2.tail_nodes[0].op_name == "rms_norm"
        and not l2.tail_nodes[0].exposes_timeof
    ):
        l2.tail_nodes[0].attrs["fused_with_prev_residual"] = True
        cross_layer_saved += 1

    total_unfused_custom += tail_unfused
    total_fused_custom = max(1, total_fused_custom + tail_unfused - cross_layer_saved)

    l2.fusion_stats = {
        "unfused_custom_launches": total_unfused_custom,
        "fused_custom_launches": total_fused_custom,
        "launch_reduction_pct": round(
            100.0 * (1.0 - total_fused_custom / max(total_unfused_custom, 1)), 2
        ),
        "merged_gemm_launches_saved": total_gemms_merged,
        "cross_layer_res_norm_saved": cross_layer_saved,
    }
    return l2
