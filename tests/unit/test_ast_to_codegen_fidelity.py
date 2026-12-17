"""End-to-End AST -> L1 -> L2 -> L3 -> C++/HIP/Rust/Triton Fidelity Tests (Audit #1, #2, #3).

Proves that modifying the user's `@timely.func` AST or `@timely.schedule` `timeof`
annotations genuinely transforms L2 IR, L3 IR, emitted HIP kernels, emitted Triton
kernels, and emitted branch-free C++20 host code — ZERO hardcoded templates or
runtime `TIMELY_FUSION_MODE` branches!
"""

from __future__ import annotations

from pathlib import Path

from timely.ast_parser import parse_source
from timelyrt.backends.emit_host_cpp import emit_host_cpp
from timelyrt.backends.emit_host_python import emit_host_python
from timelyrt.backends.emit_host_rust import emit_host_rust
from timelyrt.backends.emit_kernel_hip import emit_hip_kernels
from timelyrt.backends.emit_kernel_triton import emit_triton_kernels
from timelyrt.passes import run_optimization_pipeline
from timelyrt.semantics.checker import check_module

SPECS = Path(__file__).resolve().parents[2] / "src" / "specs"


def _combine_sources(model_src: str) -> str:
    flow_src = (SPECS / "flows/continuous_batch.py").read_text(encoding="utf-8")
    hw_src = (SPECS / "hardware/k500sm_1x.py").read_text(encoding="utf-8")
    return model_src + "\n\n" + flow_src + "\n\n" + hw_src


def test_mutating_user_func_ast_changes_l2_l3_and_emitted_hip_cpp():
    """Audit #1 & #2: Deleting `timely.qk_norm` and switching `silu_mul` -> `gelu_mul`
    in `@timely.func` MUST change L2 ops, L3 kernel regions, `timely_kernels.hip`,
    `timely_kernels_triton.py`, and `engine_host.cpp`!"""
    base_model = (SPECS / "models/qwen3_dense.py").read_text(encoding="utf-8")
    mutated_model = (
        base_model
        .replace("    q, k = timely.qk_norm(q, k, w.q_norm, w.k_norm)\n", "")
        .replace("timely.silu_mul(", "timely.gelu_mul(")
    )
    assert mutated_model != base_model

    # Compile original AST
    l1_orig = parse_source(_combine_sources(base_model), module_name="orig")
    rep_orig = check_module(l1_orig)
    assert rep_orig.ok
    _, host_orig, krn_orig, ver_orig = run_optimization_pipeline(l1_orig, rep_orig)
    assert ver_orig.ok
    hip_orig = emit_hip_kernels(krn_orig)
    tri_orig = emit_triton_kernels(krn_orig)
    cpp_orig = emit_host_cpp(host_orig, krn_orig)

    # Compile mutated AST
    l1_mut = parse_source(_combine_sources(mutated_model), module_name="mut")
    rep_mut = check_module(l1_mut)
    assert rep_mut.ok
    _, host_mut, krn_mut, ver_mut = run_optimization_pipeline(l1_mut, rep_mut)
    assert ver_mut.ok
    hip_mut = emit_hip_kernels(krn_mut)
    tri_mut = emit_triton_kernels(krn_mut)
    cpp_mut = emit_host_cpp(host_mut, krn_mut)

    # Verify original emits QK-Norm + SiLU
    assert "timely_fused_qk_norm_rope_kv_store_bf16" in hip_orig
    assert "timely_fused_qk_norm_rope_kv_store_bf16" in cpp_orig
    assert "timely_fused_silu_mul_bf16" in hip_orig
    assert "timely_fused_silu_mul_triton" in tri_orig
    assert "timely_fused_gelu_mul_bf16" not in hip_orig

    # Verify mutated AST emits NO QK-Norm and DOES emit GeLU!
    assert "timely_fused_qk_norm_rope_kv_store_bf16" not in hip_mut
    assert "timely_fused_rope_kv_store_no_qknorm_bf16" in hip_mut
    assert "timely_fused_rope_kv_store_no_qknorm_bf16" in cpp_mut
    assert "CFG_HAS_QK_NORM = 0" in cpp_mut
    assert "timely_fused_gelu_mul_bf16" in hip_mut
    assert "timely_fused_gelu_mul_bf16" in cpp_mut
    assert "timely_fused_gelu_mul_triton" in tri_mut


def test_table4_four_policies_emit_distinct_branch_free_cpp_and_hip():
    """Audit #2: All 4 Table 4 policies MUST compile to distinct branch-free C++/HIP
    engines (ZERO `TIMELY_FUSION_MODE` runtime branching, and distinct scratch packing
    between `layer_end_kv` and `full_fusion`)!"""
    base_model = (SPECS / "models/qwen3_dense.py").read_text(encoding="utf-8")
    l1 = parse_source(_combine_sources(base_model), module_name="t4_test")
    rep = check_module(l1)
    assert rep.ok

    emitted_cpp = {}
    emitted_hip = {}
    for pol in ("no_fusion", "mid_chain_k", "layer_end_kv", "full_fusion"):
        _, host_ir, krn_ir, ver = run_optimization_pipeline(l1, rep, timeof_policy=pol)
        assert ver.ok
        cpp = emit_host_cpp(host_ir, krn_ir)
        hip = emit_hip_kernels(krn_ir)
        assert "TIMELY_FUSION_MODE" not in cpp, f"Runtime fusion branch found in {pol}!"
        assert "if (fusion_mode" not in cpp, f"Runtime fusion_mode branch found in {pol}!"
        emitted_cpp[pol] = cpp
        emitted_hip[pol] = hip

    # All 4 policies MUST produce strictly distinct generated C++ engines!
    assert len(set(emitted_cpp.values())) == 4, "Table 4 policies produced duplicate C++ code!"
    # Specific compile-time distinctions:
    assert "CFG_MERGED_QKV = 0" in emitted_cpp["no_fusion"]
    assert "CFG_MERGED_QKV = 1" in emitted_cpp["mid_chain_k"]
    assert "timely_unfused_head_norm_bf16" in emitted_cpp["mid_chain_k"]
    assert "timely_fused_qk_norm_rope_kv_store_bf16" in emitted_cpp["layer_end_kv"]
    assert "CFG_PACK_SCRATCH = 0" in emitted_cpp["layer_end_kv"]
    assert "CFG_PACK_SCRATCH = 1" in emitted_cpp["full_fusion"]


def test_rust_and_python_hosts_own_independent_schedulers():
    """Audit #3: Rust and Python emitted hosts MUST implement their own single-table
    schedulers calling fine-grained `timely_gpu_exec_step`, NOT wrapping `generate_batch`!"""
    base_model = (SPECS / "models/qwen3_06b.py").read_text(encoding="utf-8")
    l1 = parse_source(_combine_sources(base_model), module_name="hosts_test")
    rep = check_module(l1)
    _, host_ir, _, ver = run_optimization_pipeline(l1, rep)
    assert ver.ok

    rs = emit_host_rust(host_ir)
    py = emit_host_python(host_ir)
    assert "struct RustSingleTableHost" in rs
    assert "timely_gpu_exec_step" in rs
    assert "timely_engine_generate_batch" not in rs, "Rust host must NOT delegate scheduling to C++ generate_batch!"
    assert "class TimelyPythonNativeHostEngine" in py
    assert "timely_gpu_exec_step" in py


def test_multi_dcu_backends_are_ast_driven_pure_libraries():
    """Audit #4 & #5: TP=2, 1P1D, and MoE backends MUST be pure libraries (no hardcoded main())
    and TP=2/1P1D must reflect mutations to user `@timely.func` AST!"""
    from timelyrt.backends.emit_multi_dcu_cpp import (
        emit_1p1d_engine_cpp,
        emit_moe_ep2_engine_cpp,
        emit_tp2_engine_cpp,
    )

    base_model = (SPECS / "models/qwen3_dense.py").read_text(encoding="utf-8")
    mut_model = (
        base_model
        .replace("    q, k = timely.qk_norm(q, k, w.q_norm, w.k_norm)\n", "")
        .replace("timely.silu_mul(", "timely.gelu_mul(")
    )

    hw2 = (SPECS / "hardware/k500sm_2x_pcie.py").read_text(encoding="utf-8")
    tp_sched = (SPECS / "flows/tp_overlap.py").read_text(encoding="utf-8")
    pd_sched = (SPECS / "flows/pd_streaming.py").read_text(encoding="utf-8")

    def _compile_ir(model_src, sched_src):
        l1 = parse_source(model_src + "\n\n" + sched_src + "\n\n" + hw2, module_name="m")
        rep = check_module(l1)
        assert rep.ok, rep.diagnostics
        _, host_ir, _, ver = run_optimization_pipeline(l1, rep)
        assert ver.ok
        return host_ir

    tp_base = emit_tp2_engine_cpp(_compile_ir(base_model, tp_sched))
    tp_mut = emit_tp2_engine_cpp(_compile_ir(mut_model, tp_sched))
    pd_base = emit_1p1d_engine_cpp(_compile_ir(base_model, pd_sched))
    pd_mut = emit_1p1d_engine_cpp(_compile_ir(mut_model, pd_sched))
    moe_base_src = (SPECS / "models/qwen3_moe.py").read_text(encoding="utf-8")
    moe_mut_src = moe_base_src.replace("timely.moe_ffn(", "timely.moe_ffn_gelu(")
    moe_src = emit_moe_ep2_engine_cpp(_compile_ir(moe_base_src, tp_sched))
    moe_mut = emit_moe_ep2_engine_cpp(_compile_ir(moe_mut_src, tp_sched))

    for name, src in [("tp2", tp_base), ("1p1d", pd_base), ("moe", moe_src)]:
        assert "int main(" not in src, f"{name} backend must NOT embed hardcoded benchmark main()!"
        assert 'extern "C"' in src, f"{name} backend must export pure C ABI!"

    assert "timely_fused_qk_norm_rope_kv_store_bf16" in tp_base
    assert "timely_fused_rope_kv_store_no_qknorm_bf16" in tp_mut
    assert "timely_fused_gelu_mul_bf16" in tp_mut
    assert "timely_fused_rope_kv_store_no_qknorm_bf16" in pd_mut
    assert "timely_fused_gelu_mul_bf16" in pd_mut
    assert "timely_fused_silu_mul_bf16" in moe_src
    assert "timely_fused_gelu_mul_bf16" in moe_mut
    assert "timely_moe_unpermute_combine_ep2_bf16" in moe_src
    assert "s_exp[k] = create_stream_with_cu_fraction(" in moe_src
    assert "timely_moe_verify_parity" in moe_src

    # Hybrid Qwen3.5-27B: AST mutation (FULL_ATTN_INTERVAL + ffn -> ffn_gelu + no_fusion) changes generated C++!
    from timelyrt.backends.emit_hybrid_cpp import emit_hybrid_engine_cpp
    hw1 = (SPECS / "hardware/k500sm_1x.py").read_text(encoding="utf-8")
    cb_flow = (SPECS / "flows/continuous_batch.py").read_text(encoding="utf-8")
    hyb_base_text = (SPECS / "models/qwen35_hybrid.py").read_text(encoding="utf-8")
    hyb_mut_text = hyb_base_text.replace("FULL_ATTN_INTERVAL = 4", "FULL_ATTN_INTERVAL = 8").replace(
        "timely.ffn(", "timely.ffn_gelu("
    )
    l1_hb = parse_source(hyb_base_text + "\n\n" + cb_flow + "\n\n" + hw1, module_name="hyb_base")
    _, hir_hb, _, ver_hb = run_optimization_pipeline(l1_hb, check_module(l1_hb), timeof_policy="full_fusion")
    assert ver_hb.ok
    l1_hm = parse_source(hyb_mut_text + "\n\n" + cb_flow + "\n\n" + hw1, module_name="hyb_mut")
    _, hir_hm, _, ver_hm = run_optimization_pipeline(l1_hm, check_module(l1_hm), timeof_policy="no_fusion")
    assert ver_hm.ok
    hyb_base_cpp = emit_hybrid_engine_cpp(hir_hb)
    hyb_mut_cpp = emit_hybrid_engine_cpp(hir_hm)
    assert "int main(" not in hyb_base_cpp
    assert "static constexpr int HCFG_L_FULL = 16;" in hyb_base_cpp
    assert "static constexpr int HCFG_L_FULL = 8;" in hyb_mut_cpp
    assert "timely_fused_silu_mul_bf16" in hyb_base_cpp
    assert "timely_hybrid_split_act_mul_bf16" in hyb_mut_cpp
    assert "HCFG_MERGE_GATE_UP = 1" in hyb_base_cpp
    assert "HCFG_MERGE_GATE_UP = 0" in hyb_mut_cpp
    assert "HCFG_MERGE_FULL_QKV = 1" in hyb_base_cpp
    assert "HCFG_MERGE_FULL_QKV = 0" in hyb_mut_cpp
    assert "HCFG_MERGE_LIN_IN = 1" in hyb_base_cpp
    assert "HCFG_MERGE_LIN_IN = 0" in hyb_mut_cpp
    assert "HCFG_HAS_QK_NORM = 1" in hyb_base_cpp
    assert "HCFG_HAS_CONV1D = 1" in hyb_base_cpp
    assert "timely_hybrid_generate_auto" in hyb_base_cpp
    assert "timely_hybrid_create_capped" in hyb_base_cpp
    assert "snap_stride = 256" in hyb_base_cpp
    assert "timely_hybrid_gated_deltanet_batched_bf16" in hyb_base_cpp


def test_round5_l2_backend_alignment_hybrid_memory_and_unfused_multi_dcu():
    """Round 5 P1-2:
    1. Hybrid L2 `memory_plan` at 58.86 GiB accurately matches physical 50.10 GiB weights & ~51K KV tokens,
       and L2 `fusion_stats` merges 16*(3->1) + 48*(4->1) + 64*(2->1) = 240 GEMM launches per step!
    2. `collective_opt.py` records genuine cross-stream `all_reduce -> event -> fused_residual_add_rms_norm`
       handoff (never fictitious `all_reduce_add_norm` on `s_comm`).
    3. Unfused (`no_fusion`) L2 IR drives `emit_tp2_engine_cpp` and `emit_1p1d_engine_cpp` to emit
       separate Q/K/V, Gate/Up, and unfused `timely_residual_add_bf16` + `timely_rms_norm_bf16`!
    """
    from timelyrt.backends.emit_multi_dcu_cpp import emit_1p1d_engine_cpp, emit_tp2_engine_cpp

    hw1 = (SPECS / "hardware/k500sm_1x.py").read_text(encoding="utf-8")
    cb_flow = (SPECS / "flows/continuous_batch.py").read_text(encoding="utf-8")
    hyb_text = (SPECS / "models/qwen35_hybrid.py").read_text(encoding="utf-8")
    l1_hyb = parse_source(hyb_text + "\n\n" + cb_flow + "\n\n" + hw1, module_name="hyb_mem")
    l2_hyb, _, _, ver_hyb = run_optimization_pipeline(
        l1_hyb, check_module(l1_hyb), hbm_cap_bytes=int(round(58.86 * (1024**3)))
    )
    assert ver_hyb.ok and l2_hyb.memory_plan is not None
    w_gib = l2_hyb.memory_plan.weights_bytes / (1024**3)
    assert 49.8 <= w_gib <= 50.4, f"Expected ~50.10 GiB hybrid weights, got {w_gib:.3f}"
    assert 45_000 <= l2_hyb.memory_plan.kv_capacity_tokens <= 56_000, (
        f"Expected ~51K KV tokens at 58.86 GiB, got {l2_hyb.memory_plan.kv_capacity_tokens}"
    )
    assert l2_hyb.fusion_stats["merged_gemm_launches_saved"] == 240, l2_hyb.fusion_stats

    hw2 = (SPECS / "hardware/k500sm_2x_pcie.py").read_text(encoding="utf-8")
    tp_sched = (SPECS / "flows/tp_overlap.py").read_text(encoding="utf-8")
    pd_sched = (SPECS / "flows/pd_streaming.py").read_text(encoding="utf-8")
    dense_text = (SPECS / "models/qwen3_dense.py").read_text(encoding="utf-8")

    l1_tp = parse_source(dense_text + "\n\n" + tp_sched + "\n\n" + hw2, module_name="tp_align")
    l2_tp_fus, hir_tp_fus, _, ver_tp_fus = run_optimization_pipeline(l1_tp, check_module(l1_tp), timeof_policy="full_fusion")
    assert ver_tp_fus.ok
    assert not any(op.op_name == "all_reduce_add_norm" for blk in l2_tp_fus.layer_blocks for op in blk.ops)
    assert any("cross_stream_handoff(" in r for r in l2_tp_fus.collective_rewrites), l2_tp_fus.collective_rewrites
    assert any(
        op.op_name == "all_reduce" and op.attrs.get("signal_event") and op.attrs.get("epilogue_handoff")
        for blk in l2_tp_fus.layer_blocks
        for op in blk.ops
    )
    assert any(
        op.attrs.get("post_collective_epilogue") is True and op.attrs.get("wait_event")
        for blk in l2_tp_fus.layer_blocks
        for op in blk.ops
    )
    _, hir_tp_unf, _, ver_tp_unf = run_optimization_pipeline(
        l1_tp, check_module(l1_tp), timeof_policy="no_fusion", enable_cross_layer_res_norm=False
    )
    assert ver_tp_unf.ok
    tp_fus_cpp = emit_tp2_engine_cpp(hir_tp_fus)
    tp_unf_cpp = emit_tp2_engine_cpp(hir_tp_unf)
    assert "CFG_MERGED_QKV = 1" in tp_fus_cpp and "CFG_FUSE_RES_NORM = 1" in tp_fus_cpp
    assert "CFG_MERGED_QKV = 0" in tp_unf_cpp and "CFG_MERGED_GATE_UP = 0" in tp_unf_cpp
    assert "CFG_FUSE_RES_NORM = 0" in tp_unf_cpp
    assert "timely_residual_add_bf16" in tp_unf_cpp
    assert "gemm_strided_c(st, bh, ln, Q_DIM" in tp_unf_cpp

    l1_pd = parse_source(dense_text + "\n\n" + pd_sched + "\n\n" + hw2, module_name="pd_align")
    _, hir_pd_unf, _, ver_pd_unf = run_optimization_pipeline(
        l1_pd, check_module(l1_pd), timeof_policy="no_fusion", enable_cross_layer_res_norm=False
    )
    assert ver_pd_unf.ok
    pd_unf_cpp = emit_1p1d_engine_cpp(hir_pd_unf)
    assert "CFG_MERGED_QKV = 0" in pd_unf_cpp and "CFG_FUSE_RES_NORM = 0" in pd_unf_cpp
    assert "timely_residual_add_bf16" in pd_unf_cpp


def test_round6_separate_kernel_bridge_prewarm_and_fig12_warmup() -> None:
    """Round 6 regression checks:
    - P0-1: emit_host_cpp prewarms FlatPlanCache in alloc_pools() and keeps g_in_steady_step unmasked on non-graph steps.
    - P1-2: compile_specs emits separate kernel TU + API bridge; mutating CHUNK_SIZE changes engine_host.cpp SHA
      while keeping timely_kernels.hip SHA identical.
    - P1-3: TP=2 colocated mixed benchmark warms up exact (dec_B + chunk_size) shapes and outputs mean TPOT.
    """
    import hashlib
    from pathlib import Path
    import tempfile
    from timelyrt.driver import compile_specs

    with tempfile.TemporaryDirectory(prefix="timelyrt_r6_test_") as td:
        tmp = Path(td)
        cb_flow = (SPECS / "flows/continuous_batch.py").read_text(encoding="utf-8")
        mut_flow = tmp / "cb_mut.py"
        mut_flow.write_text(cb_flow.replace("CHUNK_SIZE = 1024", "CHUNK_SIZE = 512"), encoding="utf-8")

        res1 = compile_specs(
            [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
            tmp / "b1",
            build_native=False,
        )
        res2 = compile_specs(
            [SPECS / "models/qwen3_dense.py", mut_flow, SPECS / "hardware/k500sm_1x.py"],
            tmp / "b2",
            build_native=False,
        )
        assert (tmp / "b1/timely_kernels_tu.hip").exists()
        assert (tmp / "b1/timely_kernels_api.hpp").exists()
        h1_cpp = (tmp / "b1/engine_host.cpp").read_text(encoding="utf-8")
        h2_cpp = (tmp / "b2/engine_host.cpp").read_text(encoding="utf-8")
        k1_hip = (tmp / "b1/timely_kernels.hip").read_text(encoding="utf-8")
        k2_hip = (tmp / "b2/timely_kernels.hip").read_text(encoding="utf-8")
        assert "#ifdef TIMELY_USE_SEPARATE_KERNELS" in h1_cpp
        assert "prewarm_gemm_plans();" in h1_cpp
        assert "CFG_CHUNK_DEFAULT = 1024" in h1_cpp and "CFG_CHUNK_DEFAULT = 512" in h2_cpp
        assert hashlib.sha256(h1_cpp.encode()).hexdigest() != hashlib.sha256(h2_cpp.encode()).hexdigest()
        assert hashlib.sha256(k1_hip.encode()).hexdigest() == hashlib.sha256(k2_hip.encode()).hexdigest()

        compile_specs(
            [SPECS / "models/qwen3_dense.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
            tmp / "b_tp",
            build_native=False,
        )
        tp_cpp = (tmp / "b_tp/engine_host.cpp").read_text(encoding="utf-8")
        assert "double* out_iso_mean" in tp_cpp and "double* out_mix_mean" in tp_cpp
        assert "for (int extra_s = 0; extra_s <= 1; ++extra_s)" in tp_cpp
        assert (tmp / "b_tp/timely_kernels_api.hpp").exists()


def test_route_b_packed_mmac_gemm_headfirst_gqa_and_bridge() -> None:
    """Route-B gfx928 standalone kernel & host integration regression check:
    - emit_hip_kernels emits Packed-B MMAC GEMM (skinny + 64x128 prefill), Head-First GQA
      MMAC decode attention, and Head-First [blk, kh, off, Dh] KV cache indexing.
    - emit_host_cpp packs weights in-place via chunked 64 MiB buffer, skips hipBLASLt init
      when packed, dispatches GEMMs via timely_run_packed_mmac_gemm_bf16 and decode via
      timely_run_paged_gqa_decode_bf16, and gates HIP Graph capture on decode_seen_cnt >= 2.
    - driver._emit_separate_kernel_bridge skips __launch_bounds__ template kernels and
      exposes C++ launchers in timely_kernels_api.hpp.
    """
    import tempfile
    from timelyrt.driver import compile_specs

    with tempfile.TemporaryDirectory(prefix="timelyrt_routeb_test_") as td:
        tmp = Path(td)
        compile_specs(
            [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
            tmp / "b_dense",
            build_native=False,
        )
        krn_hip = (tmp / "b_dense/timely_kernels.hip").read_text(encoding="utf-8")
        api_hpp = (tmp / "b_dense/timely_kernels_api.hpp").read_text(encoding="utf-8")
        tu_hip = (tmp / "b_dense/timely_kernels_tu.hip").read_text(encoding="utf-8")
        host_cpp = (tmp / "b_dense/engine_host.cpp").read_text(encoding="utf-8")

        for sym in [
            "timely_pack_weight_mmac_bf16",
            "timely_packed_skinny_gemm_bf16",
            "timely_packed_prefill_64x128_bf16",
            "timely_run_packed_mmac_gemm_bf16",
            "timely_paged_gqa_headfirst_mmac_bf16",
            "timely_run_paged_gqa_decode_bf16",
        ]:
            assert sym in krn_hip, f"Missing Route-B kernel symbol {sym} in timely_kernels.hip"

        # Head-First KV layout: (((int64_t)phys_blk * Hk + kh) * block_size + blk_off) * Dh
        assert "(((int64_t)phys_blk * Hk + kh) * block_size + blk_off) * 128" in krn_hip
        assert "(((int64_t)blk_id * Hk + hk) * block_size + blk_off) * Dh" in krn_hip

        # Separate-kernel bridge must skip __launch_bounds__ template kernels and expose launchers
        assert "void timely_run_packed_mmac_gemm_bf16(" in api_hpp
        assert "void timely_run_paged_gqa_decode_bf16(" in api_hpp
        assert "timely_launch_timely_packed_skinny_gemm_bf16" not in api_hpp
        assert "timely_launch_timely_paged_gqa_headfirst_mmac_bf16" not in api_hpp
        assert "void timely_run_packed_mmac_gemm_bf16_api(" in tu_hip
        assert "void timely_run_paged_gqa_decode_bf16_api(" in tu_hip

        # Host integration: chunked in-place pack, packed dispatch, smart HIP Graph capture
        assert "constexpr size_t MAX_TMP_ELEMS = 32ULL * 1024 * 1024;" in host_cpp
        assert "timely_run_packed_mmac_gemm_bf16(" in host_cpp
        assert "timely_run_paged_gqa_decode_bf16(" in host_cpp
        assert "decode_seen_cnt[num_tokens] >= 2" in host_cpp


def test_route_b_v2_audit_r1_1p1d_pages_kernels_host_and_l2_coplan() -> None:
    """Route-B Round 1 Audit regression checks:
    - P0 Bug: 1P1D KV peer transfers page-align chunk boundaries and full tail pages for Head-First KV.
    - P0 Perf: Route-B v2 kernels (128x128/64x64 XOR-swizzled double-buffered GEMM, fused gate_up+SiLU,
      GQA-shared FlashPrefill, Split-K FlashDecoding, zero-copy packed TIED embedding), KV watermark
      admission control, and bucketed pre-captured Decode HIP Graphs are emitted and bridged cleanly.
    - P1 L2 Coplan: describe_backend() reports 0 B BLAS workspace + exact Split-K scratch on Route-B
      single-DCU dense, and 0.6B TIED_EMBEDDINGS packs w_embed in-place with zero duplicate lm_p copy.
    """
    import tempfile
    from timelyrt.driver import compile_specs
    from timelyrt.backends.descriptor import describe_backend

    with tempfile.TemporaryDirectory(prefix="timelyrt_rbv2_test_") as td:
        tmp = Path(td)
        res_8b = compile_specs(
            [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
            tmp / "b_8b",
            build_native=False,
        )
        res_06b = compile_specs(
            [SPECS / "models/qwen3_06b.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
            tmp / "b_06b",
            build_native=False,
        )
        compile_specs(
            [SPECS / "models/qwen3_dense.py", SPECS / "flows/pd_streaming.py", SPECS / "hardware/k500sm_2x_pcie.py"],
            tmp / "b_1p1d",
            build_native=False,
        )

        krn_8b = (tmp / "b_8b/timely_kernels.hip").read_text(encoding="utf-8")
        api_8b = (tmp / "b_8b/timely_kernels_api.hpp").read_text(encoding="utf-8")
        host_8b = (tmp / "b_8b/engine_host.cpp").read_text(encoding="utf-8")
        host_06b = (tmp / "b_06b/engine_host.cpp").read_text(encoding="utf-8")
        pd_cpp = (tmp / "b_1p1d/engine_host.cpp").read_text(encoding="utf-8")

        # 1. P0 1P1D page-aligned Head-First KV transfer
        assert "int step_chunk_cap = (np.max_toks / CFG_BLOCK_SIZE) * CFG_BLOCK_SIZE;" in pd_cpp
        assert "int start_page = off / CFG_BLOCK_SIZE;" in pd_cpp
        assert "int end_page = (off + chunk + CFG_BLOCK_SIZE - 1) / CFG_BLOCK_SIZE;" in pd_cpp
        assert "int total_pages = (S + CFG_BLOCK_SIZE - 1) / CFG_BLOCK_SIZE;" in pd_cpp

        # 2. Route-B v2 kernels + bridge + host control plane
        for sym in [
            "timely_embed_lookup_packed_bf16",
            "timely_flash_prefill_gqa_shared_bf16",
            "timely_packed_skinny_gate_up_silu_bf16",
            "timely_packed_prefill_128x128_db_bf16",
            "timely_packed_prefill_128x128_db_silu_bf16",
            "timely_packed_prefill_64x64_db_bf16",
            "timely_packed_prefill_64x64_db_silu_bf16",
            "timely_run_packed_gate_up_silu_bf16",
            "timely_paged_gqa_splitk_mmac_bf16",
            "timely_paged_gqa_splitk_reduce_bf16",
        ]:
            assert sym in krn_8b, f"Missing Route-B v2 symbol {sym}"
        assert "void timely_run_packed_gate_up_silu_bf16(" in api_8b
        assert "timely_run_packed_gate_up_silu_bf16(" in host_8b
        assert "precapture_decode_graphs();" in host_8b
        assert "reserved_headroom" in host_8b
        assert "d_splitk_part_o" in host_8b
        # Single-table 1-H2D invariant: prefill_segs folded into PackedStepMeta (NO separate d_prefill_segs[slot] H2D copy!)
        assert "int32_t* prefill_segs(void* base)" in host_8b
        assert "d_prefill_segs[slot]" not in host_8b

        # 3. Zero-copy TIED_EMBEDDINGS + L2 memory_plan alignment (act_gate_up omitted under fused GateUp+SiLU!)
        assert "hipMalloc(&lm_p" not in host_06b
        assert "embed_is_packed = true;" in host_06b
        assert "timely_embed_lookup_packed_bf16" in host_06b
        descs_8b = describe_backend("gfx928", {"MODEL_ARCH": "qwen3_dense", "TP": 1, "D": 4096, "I": 12288, "Hq": 32, "Hk": 8, "Dh": 128, "V": 151936})
        assert descs_8b["gemm"].workspace_bytes == 0
        assert descs_8b["attn"].workspace_bytes == 256 * 32 * 130 * 4
        assert abs(res_06b.summary["memory_plan"]["weights_gib"] - 1.11) < 0.02
        assert res_8b.summary["memory_plan"]["workspace_mib"] < 5.0
        assert res_8b.summary["memory_plan"]["scratch_shared_mib"] < 55.0, (
            f"Expected fused GateUp+SiLU L2 scratch_shared_mib < 55 MiB (eliminating act_gate_up), got {res_8b.summary['memory_plan']['scratch_shared_mib']}"
        )



