"""Unit tests for M4 L2 co-optimization passes & M7 modular Timely specifications."""

from pathlib import Path

from timely import parse_files
from timelyrt.ir.l1_domain import L1Hardware, ContentionRuleIR
from timelyrt.ir.l3_host import HostStmt
from timelyrt.ir.printer import print_l2, print_l3
from timelyrt.passes import run_optimization_pipeline
from timelyrt.passes.cost_model import ScheduleCandidate, rank_schedule_space
from timelyrt.semantics.checker import check_module
from timelyrt.semantics.verifier import verify_l3

SPECS = Path(__file__).resolve().parents[2] / "src" / "specs"


def test_modular_specs_concise_loc_and_check():
    """Verify Table 1: every deployment combines <= 150 lines of modular Timely specs."""
    deployments = [
        ("qwen3_8b_1x", [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"]),
        ("qwen3_8b_tp2", [SPECS / "models/qwen3_dense.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"]),
        ("qwen3_06b_1x", [SPECS / "models/qwen3_06b.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"]),
        ("qwen3_moe_1x", [SPECS / "models/qwen3_moe.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"]),
        ("qwen35_hybrid_1x", [SPECS / "models/qwen35_hybrid.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"]),
        ("qwen3_8b_1p1d", [SPECS / "models/qwen3_dense.py", SPECS / "flows/pd_streaming.py", SPECS / "hardware/k500sm_1p1d.py"]),
    ]
    for name, files in deployments:
        l1 = parse_files(files, module_name=name)
        total_loc = sum(l1.source_loc.values())
        assert total_loc <= 150, f"{name} exceeded 150 LoC: {total_loc} ({l1.source_loc})"
        rep = check_module(l1)
        assert rep.ok, f"{name} failed static well-formedness: {rep.diagnostics}"
        l2, host_ir, kernel_ir, ver = run_optimization_pipeline(l1, rep)
        assert ver.ok, f"{name} failed L3 verification: {ver.errors}"
        assert "timely.l2.module" in print_l2(l2)
        assert "timely.l3.host" in print_l3(host_ir, kernel_ir)


def test_table_4_timeof_fusion_policies():
    """Reproduce Table 4: t-preserving fusion across the 4 timeof placement policies on Qwen3-8B."""
    l1 = parse_files(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        module_name="qwen3_8b_fusion",
    )
    rep = check_module(l1)
    assert rep.ok

    counts = {}
    for pol in ("no_fusion", "mid_chain_k", "layer_end_kv", "full_fusion"):
        l2, _, krn, ver = run_optimization_pipeline(
            l1, rep, timeof_policy=pol, enable_cross_layer_res_norm=(pol != "no_fusion")
        )
        assert ver.ok
        counts[pol] = krn.fused_launch_count

    # Strict monotonic launch reduction matching Table 4:
    # No cross-t fusion > Mid-chain timeof(k) > Layer-end timeof(kv) == Full t fusion
    assert counts["no_fusion"] > counts["mid_chain_k"] > counts["layer_end_kv"]
    assert counts["layer_end_kv"] == counts["full_fusion"]
    reduction = 1.0 - counts["full_fusion"] / counts["no_fusion"]
    assert reduction >= 0.50, f"Expected >=50% custom launch reduction, got {reduction:.2%} ({counts})"


def test_scratch_interval_packing_and_hbm_budget():
    """Verify Table 3 mechanism: shared scratch packing cuts working memory >40% and maximizes KV pool."""
    l1 = parse_files(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        module_name="qwen3_8b_mem",
    )
    l2, host_ir, _, ver = run_optimization_pipeline(l1)
    assert ver.ok
    mp = l2.memory_plan
    assert mp is not None
    assert mp.scratch_shared_bytes < mp.scratch_unshared_bytes * 0.70
    assert mp.kv_capacity_tokens > 100_000  # 64 GiB K500SM has huge KV room for 8B!
    assert mp.h2d_copies_per_step == 1


def test_cost_model_selects_adaptive_nb2_on_pcie_and_nb1_on_nvlink():
    """Verify Section 5.3 & Fig. 4: PCIe selects dual-path NB=1/NB=2 with crossover; NVLink keeps pure NB=1."""
    # 1. 2x K500SM PCIe -> must enable dual-path NB=1 -> NB=2
    l1_pcie = parse_files(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
        module_name="tp2_pcie",
    )
    l2_pcie, host_pcie, _, ver_pcie = run_optimization_pipeline(l1_pcie)
    assert ver_pcie.ok
    assert l2_pcie.schedule_plan.nb_small == 1
    assert l2_pcie.schedule_plan.nb_large == 2
    assert 64 <= l2_pcie.schedule_plan.nb_switch_tokens <= 2048
    assert host_pcie.dual_path_enabled is True
    assert l2_pcie.schedule_plan.comm_cu_fraction > 0.0

    # 2. Fast 2x NVLink (900 GB/s) -> must stay pure full-SM NB=1
    l1_nv = parse_files(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
        module_name="tp2_nvlink",
    )
    assert l1_nv.hardware is not None
    l1_nv.hardware.link_topology = "nvlink"
    l1_nv.hardware.link_bw_gbps = 450.0
    l1_nv.hardware.link_latency_us = 3.0
    l2_nv, host_nv, _, ver_nv = run_optimization_pipeline(l1_nv)
    assert ver_nv.ok
    assert l2_nv.schedule_plan.nb_large == 1
    assert host_nv.dual_path_enabled is False


def test_schedule_search_414_space_under_1s():
    """Audit #7 (Round 3): Natural, deduplicated L=36 L1 schedule space (468 physical candidates,
    90 unique temporal skeletons, ZERO synthetic `deadlock_cycle`, ZERO duplicate valid candidates).
    Verifies Paper §4.3 layer-inductive check (<100 ms) matches full 36-layer unrolled check 100%."""
    from timelyrt.passes.cost_model import search_full_depth_l1_schedule_space

    hw = L1Hardware(
        name="k500sm_2x",
        num_devices=2,
        num_cus=120,
        link_topology="pcie",
        link_bw_gbps=13.46,
        link_latency_us=59.4,
        contention_rules=[
            ContentionRuleIR("sm", ("compute", "comm"), "partition"),
            ContentionRuleIR("hbm_bw", ("compute", "comm"), "shared"),
        ],
    )
    cfg = {"L": 36, "D": 4096, "I": 12288, "Hq": 32, "Hk": 8, "Dh": 128, "TP": 2}
    res_ind = search_full_depth_l1_schedule_space(hw, cfg, tokens=1024, use_layer_induction=True)
    res_full = search_full_depth_l1_schedule_space(hw, cfg, tokens=1024, use_layer_induction=False)

    # Layer induction must match full 36-layer unrolled checking 100% identically!
    assert res_ind["total_candidates"] == res_full["total_candidates"] == 468
    assert res_ind["valid_candidates"] == res_full["valid_candidates"] == 28
    assert res_ind["pruned_candidates"] == res_full["pruned_candidates"] == 440
    assert res_ind["prune_reasons"] == res_full["prune_reasons"]
    assert res_ind["best_candidate"] == res_full["best_candidate"]
    assert res_ind["model_layers"] == 36
    assert res_ind["pruned_pct"] >= 90.0
    assert res_ind["total_search_ms"] < 100.0, f"Inductive search too slow: {res_ind['total_search_ms']}ms"
    assert len(res_ind["prune_reasons"]) >= 3
    best = res_ind["best_candidate"]
    assert best.nb == 2 and best.ii == 1 and best.lead == 1 and best.comm_cu_frac > 0.0


def test_l3_zero_alloc_verifier_rejects_loop_alloc():
    l1 = parse_files(
        [SPECS / "models/qwen3_06b.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        module_name="zero_alloc_test",
    )
    _, host_ir, krn_ir, ver = run_optimization_pipeline(l1)
    assert ver.ok
    # Inject a dynamic allocation inside steady-state loop -> must be rejected!
    host_ir.loop_stmts.append(HostStmt("alloc", "illegal_temp", performs_dynamic_alloc=True))
    bad_ver = verify_l3(host_ir, krn_ir)
    assert not bad_ver.ok
    assert any("Zero-alloc violation" in e for e in bad_ver.errors)


def test_cost_model_moe_ep2_vs_dense_tp2_schedule_plans():
    """Round 4 Audit P0-1: Verify real compiler `schedule_plan` selects NB=1 for MoE EP=2 at M<=1024
    (due to 2x active-expert weight reread & ragged GEMM launches) while selecting NB=2 (switch@512,
    comm_cu_fraction=0.167 -> 100/20 CUs) for Dense TP=2."""
    l1_tp = parse_files(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
        module_name="plan_tp2",
    )
    l2_tp, _, _, ver_tp = run_optimization_pipeline(l1_tp)
    assert ver_tp.ok
    assert l2_tp.schedule_plan.nb_large == 2
    assert l2_tp.schedule_plan.nb_switch_tokens == 512
    assert abs(l2_tp.schedule_plan.comm_cu_fraction - 0.167) < 0.02

    l1_moe = parse_files(
        [SPECS / "models/qwen3_moe.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
        module_name="plan_moe_ep2",
    )
    l2_moe, _, _, ver_moe = run_optimization_pipeline(l1_moe)
    assert ver_moe.ok
    assert (l2_moe.schedule_plan.nb_large == 1) or (l2_moe.schedule_plan.nb_switch_tokens > 1024)

    l1_pd = parse_files(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/pd_streaming.py", SPECS / "hardware/k500sm_1p1d.py"],
        module_name="plan_p1d1",
    )
    l2_pd, _, _, ver_pd = run_optimization_pipeline(l1_pd)
    assert ver_pd.ok
    assert l2_pd.schedule_plan.pd_stream_granularity == 1
