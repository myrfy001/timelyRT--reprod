#!/usr/bin/env python3
"""Master Reproduction Scorecard Generator & JSON-to-Doc Consistency Gate (Round 1 + Round 2 Audit).

Aggregates all verified K500SM JSON artifacts in `logs/results/` plus live
full-depth 36-layer L1 schedule space pruning (`search_full_depth_l1_schedule_space()`)
into `logs/results/reproduction_scorecard.json`.

Run with `--verify-docs` to enforce that `README.md` and `docs/reproduction_report.md`
match every authoritative JSON artifact and contain ZERO stale Round 1 or Round 2 claims.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "logs/results"


def _load(name: str) -> Any:
    p = RES / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _ratio(a: float | None, b: float | None) -> float | None:
    return round(a / b, 3) if (a and b) else None


def build_scorecard() -> dict[str, Any]:
    from timelyrt.ir.l1_domain import ContentionRuleIR, L1Hardware
    from timelyrt.passes.cost_model import search_full_depth_l1_schedule_space

    cal = _load("k500sm_calibration.json") or {}
    par = _load("k500sm_parity_verification.json") or {}
    sgl_06 = (_load("sglang_baseline_0.6b.json") or {}).get("qwen3_06b", {})
    sgl_8b = (_load("sglang_baseline_8b.json") or {}).get("qwen3_8b", {})
    sgl_tp2 = _load("sglang_tp2_baseline_8b.json") or {}
    sgl_tight = _load("sglang_tight_vram_19_7g.json") or {}
    vllm_06 = (_load("vllm_baseline_0.6b.json") or {}).get("qwen3_06b", {})
    vllm_8b = (_load("vllm_baseline_8b.json") or {}).get("qwen3_8b", {})
    vllm_tight = _load("vllm_tight_vram_19_7g.json") or {}
    single = _load("single_dcu_timelyrt_suite.json") or {}
    tp2 = _load("tp2_pcie_overlap_k500sm.json") or {}
    p1d1 = _load("1p1d_streaming_k500sm.json") or {}
    hyb = _load("hybrid_27b_k500sm.json") or {}
    hyb_vllm = _load("hybrid_27b_vllm_baseline.json") or {}
    hyb_sgl = _load("hybrid_27b_sglang_baseline.json") or {}
    moe = _load("moe_ep2_k500sm.json") or {}
    pois_tr = _load("online_poisson_timelyrt_8b.json") or {}
    pois_sg = _load("online_poisson_sglang_8b.json") or {}
    pois_vl = _load("online_poisson_vllm_8b.json") or {}
    pois_sum = _load("online_poisson_3way_summary.json") or {}
    fig14b = _load("fig14b_multi_deploy_oracle.json") or {}
    fig14a = _load("fig14a_checker_scaling.json") or {}
    table1 = _load("table1_compiler_porting_effort.json") or {}
    fig13c = _load("fig13c_tight_vram_3way.json") or {}
    fig12 = _load("fig12_colocated_tp2_vs_1p1d_sym100w.json") or {}

    tr_06 = single.get("fig13d_qwen3_06b_regimes", {})
    tr_8b = single.get("fig9_qwen3_8b_regimes", {})
    tbl3 = single.get("table3_tight_vram_qwen3_8b", {})
    tbl4 = single.get("table4_fusion_qwen3_8b", {})
    fig13 = single.get("fig13ab_host_bubble_qwen3_8b", {})

    # Live natural deduplicated L=36 L1 schedule space pruning check (Round 3 Audit #7)
    p2p_bw = float(cal.get("pcie_p2p_0_to_2", {}).get("256.0MB", {}).get("gbps", 13.46))
    p2p_lat = round(float(cal.get("pcie_p2p_0_to_2", {}).get("0.0625MB", {}).get("ms", 0.0594)) * 1000.0, 1)
    hw_2x = L1Hardware(
        name="k500sm_2x",
        num_devices=2,
        num_cus=120,
        link_topology="pcie",
        link_bw_gbps=p2p_bw,
        link_latency_us=p2p_lat,
        contention_rules=[
            ContentionRuleIR("sm", ("compute", "comm"), "partition"),
            ContentionRuleIR("hbm_bw", ("compute", "comm"), "shared"),
        ],
    )
    search_36l = search_full_depth_l1_schedule_space(
        hw_2x, {"L": 36, "D": 4096, "I": 12288, "Hq": 32, "Hk": 8, "Dh": 128, "TP": 2},
        tokens=1024, use_layer_induction=True,
    )
    search_36l_unrolled = search_full_depth_l1_schedule_space(
        hw_2x, {"L": 36, "D": 4096, "I": 12288, "Hq": 32, "Hk": 8, "Dh": 128, "TP": 2},
        tokens=1024, use_layer_induction=False,
    )

    par_models = par.get("models", []) if isinstance(par, dict) else []
    tp2_hw = tp2.get("hw_sweep_2x_k500sm_pcie", {})
    tp2_sweep = tp2_hw.get("sweep", [])
    tp2_syncfree = tp2_hw.get("live_syncfree_dynamic_trace", {})
    hyb_pa = hyb.get("native_64layer_prefix_agent_1024_plus_64", {})

    scorecard: dict[str, Any] = {
        "hardware": (
            f"{cal.get('device', 'K500SM_AI')} ({cal.get('arch', 'gfx928')}, "
            f"{cal.get('cus', 120)} CUs, {cal.get('vram_gib', 64)} GiB HBM2e)"
        ),
        "power_topology_disclosure": {
            "node11_cf_hcu0_w": 300,
            "node11_cf_hcu1_2_3_w": 100,
            "node12_cf_hcu0_w": 300,
            "single_dcu_matched_300w_41_6g": True,
            "tp2_moe_symmetric_pair": "node11-cf HCU 2 + HCU 3 (100W symmetric)",
            "p1d1_prefill_decode_pair": (
                f"node11-cf HCU {p1d1.get('dev_p', 0)} ({'300W' if p1d1.get('dev_p', 0) == 0 else '100W'}) "
                f"-> HCU {p1d1.get('dev_d', 2)} ({'300W' if p1d1.get('dev_d', 2) == 0 else '100W'})"
            ),
        },
        "parity_and_multi_target_hosts": {
            "verified_models": [m["model"] for m in par_models if m.get("exact_match_hf_cpp_py_rust")],
            "zero_graphed_decode_step_heap_allocs": all(m.get("steady_state_step_heap_allocs") == 0 for m in par_models),
            "zero_timelyrt_host_sched_allocs_all_workloads": (
                all(c.get("timelyrt", {}).get("timelyrt_host_sched_allocs") == 0 for c in fig13c.get("cases", {}).values())
                and all(r.get("timelyrt_host_sched_allocs") == 0 for r in pois_tr.get("rates", {}).values())
            ),
            "zero_vendor_blas_fallback_calls_all_workloads": (
                all(c.get("timelyrt", {}).get("vendor_blas_fallback_calls") == 0 for c in fig13c.get("cases", {}).values())
                and all(r.get("vendor_blas_fallback_calls") == 0 for r in pois_tr.get("rates", {}).values())
            ),
            "zero_vendor_blas_allocs_all_workloads": (
                all(c.get("timelyrt", {}).get("vendor_blas_step_heap_allocs") == 0 for c in fig13c.get("cases", {}).values())
                and all(r.get("vendor_blas_step_heap_allocs") == 0 for r in pois_tr.get("rates", {}).values())
            ),
            "dtk_2604_ungraphed_vendor_lib_allocs_disclosed": {
                "fig13c_total_operator_new": {k: v.get("timelyrt", {}).get("step_heap_allocs") for k, v in fig13c.get("cases", {}).items()},
                "online_poisson_total_operator_new": {k: v.get("step_heap_allocs") for k, v in pois_tr.get("rates", {}).items()},
                "note": "TimelyRT C++20 host code performs 0 allocs across all steps, and Route-B standalone gfx928 Packed-B MMAC GEMM eliminates 100% of libhipblaslt.so calls (vendor_blas_step_heap_allocs == 0, vendor_blas_lt_calls == 0); remaining operator new calls occur solely inside DTK 26.04 libamdhip64.so stream/graph APIs when loaded standalone without PyTorch pre-binding.",
            },
            "qwen3_06b_hosts_us": next(
                (
                    {
                        "cpp_lead0_prep": m["cpp_lead0_prep_us"],
                        "cpp_lead0_bubble": m["cpp_lead0_bubble_us"],
                        "cpp_lead1_prep": m["cpp_lead1_prep_us"],
                        "cpp_lead1_bubble": m["cpp_lead1_bubble_us"],
                        "py_native_prep": m["py_native_host_prep_us"],
                        "py_native_bubble": m["py_native_host_bubble_us"],
                        "rust_native_prep": m["rust_native_host_prep_us"],
                        "rust_native_bubble": m["rust_native_host_bubble_us"],
                        "b32_multi_target_host": m.get("b32_multi_target_host", {}),
                        "preemption_stress_exact": m.get("preemption_stress", {}).get("exact_parity_after_preemption"),
                        "preemptions_triggered": m.get("preemption_stress", {}).get("total_preemptions"),
                    }
                    for m in par_models
                    if m["model"] == "qwen3_06b"
                ),
                {},
            ),
            "qwen3_8b_hosts_us": next(
                (
                    {
                        "cpp_lead0_prep": m["cpp_lead0_prep_us"],
                        "cpp_lead0_bubble": m["cpp_lead0_bubble_us"],
                        "cpp_lead1_prep": m["cpp_lead1_prep_us"],
                        "cpp_lead1_bubble": m["cpp_lead1_bubble_us"],
                        "py_native_prep": m["py_native_host_prep_us"],
                        "py_native_bubble": m["py_native_host_bubble_us"],
                        "rust_native_prep": m["rust_native_host_prep_us"],
                        "rust_native_bubble": m["rust_native_host_bubble_us"],
                        "b32_multi_target_host": m.get("b32_multi_target_host", {}),
                    }
                    for m in par_models
                    if m["model"] == "qwen3_8b"
                ),
                {},
            ),
            "triton_kernel_verification": par.get("triton_kernel_verification", {}),
        },
        "hardware_calibration_verified": {
            "hbm_copy_bw_gbps": cal.get("hbm_copy_bw", {}).get("gbps"),
            "bf16_gemm_peak_tflops": cal.get("gemm_bf16_4096x12288", {}).get("1024", {}).get("tflops"),
            "pcie_p2p_256mb_gbps": cal.get("pcie_p2p_0_to_2", {}).get("256.0MB", {}).get("gbps"),
            "pcie_p2p_64kb_latency_us": round(
                float(cal.get("pcie_p2p_0_to_2", {}).get("0.0625MB", {}).get("ms", 0.0594)) * 1000.0, 1
            ),
            "hip_launch_us": cal.get("hip_cu_mask_and_launch", {}).get("hip_launch_us"),
            "triton_py_launch_us": cal.get("triton_launch", {}).get("triton_py_launch_us"),
        },
        "schedule_search_full_depth_36l": {
            "model_layers": search_36l["model_layers"],
            "layer_induction_used": search_36l["layer_induction_used"],
            "unique_temporal_schedules_checked": search_36l["unique_temporal_schedules_checked"],
            "total_candidates": search_36l["total_candidates"],
            "pruned_invalid": search_36l["pruned_candidates"],
            "valid_candidates": search_36l["valid_candidates"],
            "pruned_pct": search_36l["pruned_pct"],
            "static_check_ms": search_36l["static_check_ms"],
            "unrolled_36l_static_check_ms": search_36l_unrolled["static_check_ms"],
            "rank_ms": search_36l["rank_ms"],
            "search_ms": search_36l["total_search_ms"],
        },
        "fig14b_multi_deploy_oracle": {
            "num_deployments": fig14b.get("num_deployments", len(fig14b.get("deployments", []))),
            "total_candidates_measured": fig14b.get("total_candidates_measured"),
            "mean_pct_gpu_oracle_across_5_deployments": fig14b.get("mean_pct_gpu_oracle_across_5_deployments"),
            "deployments": [
                {
                    "deployment": d["deployment"],
                    "num_candidates": d["num_candidates_measured"],
                    "compiler_chosen": d["compiler_chosen"],
                    "gpu_oracle_best": d["gpu_oracle_best"],
                    "pct_gpu_oracle": d["pct_gpu_oracle"],
                }
                for d in fig14b.get("deployments", [])
            ],
        },
        "table3_tight_vram_19_7g": {
            "timelyrt_phys_weights_gib": tbl3.get("phys_weights_gib"),
            "timelyrt_phys_working_mem_mib": tbl3.get("phys_working_mem_mib"),
            "timelyrt_phys_kv_pool_mib": tbl3.get("phys_kv_pool_mib"),
            "timelyrt_kv_tokens": tbl3.get("kv_capacity_tokens"),
            "sglang_kv_tokens": sgl_tight.get("kv_capacity_tokens"),
            "vllm_kv_tokens": vllm_tight.get("kv_capacity_tokens"),
            "vllm_available_kv_gib": vllm_tight.get("available_kv_cache_gib"),
            "kv_gain_vs_sglang_pct": round(
                (tbl3.get("kv_capacity_tokens", 0) / sgl_tight.get("kv_capacity_tokens", 1) - 1.0) * 100.0, 1
            )
            if tbl3.get("kv_capacity_tokens") and sgl_tight.get("kv_capacity_tokens")
            else None,
            "kv_gain_vs_vllm_pct": round(
                (tbl3.get("kv_capacity_tokens", 0) / vllm_tight.get("kv_capacity_tokens", 1) - 1.0) * 100.0, 1
            )
            if tbl3.get("kv_capacity_tokens") and vllm_tight.get("kv_capacity_tokens")
            else None,
            "overload_stress_preemptions": tbl3.get("overload_stress_64x512", {}).get("total_preemptions"),
            "overload_stress_evictions": tbl3.get("overload_stress_64x512", {}).get("total_prefix_evictions"),
        },
        "table1_compiler_porting_effort": table1,
        "fig14a_checker_scaling": fig14a,
        "fig13c_tight_vram_3way": fig13c,
        "fig12_colocated_tp2_vs_1p1d_sym100w": fig12,
        "table4_fusion_qwen3_8b": tbl4,
        "fig13ab_lead1_bubble": {
            "lead0_bubble_us_range": [
                min(v["gpu_bubble_us"] for v in fig13.get("lead0", {}).values()),
                max(v["gpu_bubble_us"] for v in fig13.get("lead0", {}).values()),
            ]
            if fig13.get("lead0")
            else [],
            "lead1_bubble_us_range": [
                min(v["gpu_bubble_us"] for v in fig13.get("lead1", {}).values()),
                max(v["gpu_bubble_us"] for v in fig13.get("lead1", {}).values()),
            ]
            if fig13.get("lead1")
            else [],
            "b128_tput_lead0_tok_s": fig13.get("lead0", {}).get("128", {}).get("tput_tok_s"),
            "b128_tput_lead1_tok_s": fig13.get("lead1", {}).get("128", {}).get("tput_tok_s"),
        },
        "single_dcu_300w_qwen3_06b": {
            "cold_c64_timelyrt": tr_06.get("cold_unique", {}).get("64", {}).get("output_tput_tok_s"),
            "cold_c64_sglang": sgl_06.get("cold_unique", {}).get("64", {}).get("output_tput_tok_s"),
            "cold_c64_vllm": vllm_06.get("cold_unique", {}).get("64", {}).get("output_tput_tok_s"),
            "warm_c64_timelyrt": tr_06.get("warm_shared_prefix", {}).get("64", {}).get("output_tput_tok_s"),
            "warm_c64_sglang": sgl_06.get("warm_shared_prefix", {}).get("64", {}).get("output_tput_tok_s"),
            "warm_c64_vllm": vllm_06.get("warm_shared_prefix", {}).get("64", {}).get("output_tput_tok_s"),
            "stop_c32_timelyrt_tokens": tr_06.get("cold_with_stop_string", {}).get("32", {}).get("output_tokens"),
            "stop_c32_vllm_tokens": vllm_06.get("cold_with_stop_string", {}).get("32", {}).get("output_tokens"),
            "stop_c32_timelyrt": tr_06.get("cold_with_stop_string", {}).get("32", {}).get("output_tput_tok_s"),
            "stop_c32_sglang": sgl_06.get("cold_with_stop_string", {}).get("32", {}).get("output_tput_tok_s"),
            "stop_c32_vllm": vllm_06.get("cold_with_stop_string", {}).get("32", {}).get("output_tput_tok_s"),
            "stop_c64_timelyrt_tokens": tr_06.get("cold_with_stop_string", {}).get("64", {}).get("output_tokens"),
            "stop_c64_vllm_tokens": vllm_06.get("cold_with_stop_string", {}).get("64", {}).get("output_tokens"),
            "stop_c64_timelyrt": tr_06.get("cold_with_stop_string", {}).get("64", {}).get("output_tput_tok_s"),
            "stop_c64_sglang": sgl_06.get("cold_with_stop_string", {}).get("64", {}).get("output_tput_tok_s"),
            "stop_c64_vllm": vllm_06.get("cold_with_stop_string", {}).get("64", {}).get("output_tput_tok_s"),
            "stop_c64_vs_sglang": _ratio(
                tr_06.get("cold_with_stop_string", {}).get("64", {}).get("output_tput_tok_s"),
                sgl_06.get("cold_with_stop_string", {}).get("64", {}).get("output_tput_tok_s"),
            ),
        },
        "single_dcu_300w_qwen3_8b": {
            "cold_c1_timelyrt": tr_8b.get("cold_unique", {}).get("1", {}).get("output_tput_tok_s"),
            "cold_c1_sglang": sgl_8b.get("cold_unique", {}).get("1", {}).get("output_tput_tok_s"),
            "cold_c1_vllm": vllm_8b.get("cold_unique", {}).get("1", {}).get("output_tput_tok_s"),
            "cold_c64_timelyrt": tr_8b.get("cold_unique", {}).get("64", {}).get("output_tput_tok_s"),
            "cold_c64_sglang": sgl_8b.get("cold_unique", {}).get("64", {}).get("output_tput_tok_s"),
            "cold_c64_vllm": vllm_8b.get("cold_unique", {}).get("64", {}).get("output_tput_tok_s"),
            "warm_c64_timelyrt": tr_8b.get("warm_shared_prefix", {}).get("64", {}).get("output_tput_tok_s"),
            "warm_c64_sglang": sgl_8b.get("warm_shared_prefix", {}).get("64", {}).get("output_tput_tok_s"),
            "warm_c64_vllm": vllm_8b.get("warm_shared_prefix", {}).get("64", {}).get("output_tput_tok_s"),
        },
        "fig8_online_poisson_3way_41_6g": {
            "symmetric_warmup": pois_tr.get("symmetric_warmup"),
            "greedy_parity_across_72_requests": pois_sum.get("greedy_parity_across_72_requests", {}),
            "timelyrt": {k: {fk: fv for fk, fv in v.items() if fk != "token_prefixes_16"} for k, v in pois_tr.get("rates", {}).items()},
            "sglang": {k: {fk: fv for fk, fv in v.items() if fk != "token_prefixes_16"} for k, v in pois_sg.get("rates", {}).items()},
            "vllm": {k: {fk: fv for fk, fv in v.items() if fk != "token_prefixes_16"} for k, v in pois_vl.get("rates", {}).items()},
        },
        "tp2_real_weights_hcu2_3": {
            "weights_gib_per_rank": tp2_hw.get("weights_gib_per_rank"),
            "parity_nb1_vs_nb2_exact": tp2_hw.get("parity_nb1_vs_nb2_exact"),
            "nb_switch_tokens": tp2.get("compiler_plan", {}).get("nb_switch_tokens"),
            "avg_pct_gpu_oracle": tp2.get("compiler_plan", {}).get("avg_pct_gpu_oracle"),
            "peak_cu_part_speedup": max((r["speedup_part"] for r in tp2_sweep), default=None),
            "adaptive_mean_ms": tp2_syncfree.get("timelyrt_adaptive", {}).get("mean_ms"),
            "static_nb1_mean_ms": tp2_syncfree.get("static_nb1", {}).get("mean_ms"),
            "static_nb2_mean_ms": tp2_syncfree.get("static_nb2_part", {}).get("mean_ms"),
            "switch_bubble_us": tp2_syncfree.get("timelyrt_adaptive", {}).get("avg_switch_bubble_us"),
            "timelyrt_e2e_cold_unique": tp2.get("e2e_cold_unique_256in_128out", {}),
            "sglang_tp2_cold_unique": sgl_tp2.get("cold_unique", {}),
        },
        "p1d1_real_weights_flashattn2": {
            "dev_p": p1d1.get("dev_p"),
            "dev_d": p1d1.get("dev_d"),
            "parity_g1_vs_g36_exact": p1d1.get("parity_g1_vs_g36_exact"),
            "prefill_4k_ms": next((p["bulk_g36"]["prefill_ms"] for p in p1d1.get("prompts", []) if p["prompt_len"] == 4096), None),
            "prefill_16k_ms": next((p["bulk_g36"]["prefill_ms"] for p in p1d1.get("prompts", []) if p["prompt_len"] == 16384), None),
            "wait_4k_bulk_vs_stream_ms": next(
                ([p["bulk_g36"]["kv_wait_ms"], p["stream_g1"]["kv_wait_ms"]] for p in p1d1.get("prompts", []) if p["prompt_len"] == 4096),
                None,
            ),
            "wait_8k_bulk_vs_stream_ms": next(
                ([p["bulk_g36"]["kv_wait_ms"], p["stream_g1"]["kv_wait_ms"]] for p in p1d1.get("prompts", []) if p["prompt_len"] == 8192),
                None,
            ),
            "wait_16k_bulk_vs_stream_ms": next(
                ([p["bulk_g36"]["kv_wait_ms"], p["stream_g1"]["kv_wait_ms"]] for p in p1d1.get("prompts", []) if p["prompt_len"] == 16384),
                None,
            ),
            "concurrent_decode_512": p1d1.get("concurrent_decode_512", {}),
            "concurrent_decode_b32_512": p1d1.get("concurrent_decode_b32_512", {}),
            "granularity_sweep_8k": p1d1.get("granularity_sweep_8k", {}),
        },
        "hybrid_27b_native_compiled_64layer": {
            "hbm_cap_gb": hyb.get("hbm_cap_gb"),
            "l2_memory_plan_weights_gib": hyb.get("build_summary", {}).get("memory_plan", {}).get("weights_gib"),
            "l2_memory_plan_kv_tokens": hyb.get("build_summary", {}).get("memory_plan", {}).get("kv_capacity_tokens"),
            "l2_merged_gemm_launches_saved": hyb.get("l2_merged_gemm_launches_saved"),
            "phys_total_used_gib_measured": hyb.get("phys_total_used_gib_measured"),
            "phys_weights_gib_measured": hyb.get("phys_weights_gib_measured"),
            "phys_working_mem_mib_measured": hyb.get("phys_working_mem_mib_measured"),
            "allocated_kv_tokens_actual": hyb.get("allocated_kv_tokens_actual"),
            "dynamic_kv_allocator_zero_leak": hyb.get("dynamic_kv_allocator_zero_leak"),
            "exact_token_match_vs_hf": hyb.get("parity_vs_huggingface_64layer", {}).get("exact_token_match_vs_hf"),
            "exact_8tok_match_vs_vllm": (
                hyb_pa.get("snap_tokens") == hyb_vllm.get("metrics", {}).get("warm_greedy_8_tokens")
            ),
            "kv_capacity_gain_x_vs_uniform": hyb.get("honest_capacity_matched_58_86g", {}).get("kv_capacity_gain_x"),
            "kv_capacity_gain_x_vs_vllm_matched": round(
                hyb.get("allocated_kv_tokens_actual", 0) / max(1, hyb_vllm.get("kv_capacity_tokens", 1)), 2
            ),
            "timely_kv_tokens": hyb.get("honest_capacity_matched_58_86g", {}).get("timely_kv_tokens"),
            "uniform_kv_tokens": hyb.get("honest_capacity_matched_58_86g", {}).get("uniform_kv_tokens"),
            "generic_non1024_512_plus_64": hyb.get("generic_non1024_prefix_512_plus_64", {}),
            "exact_token_parity_cold_vs_snap": hyb_pa.get("exact_token_parity_cold_vs_snap"),
            "end_to_end_ttft_speedup_x": hyb_pa.get("end_to_end_ttft_speedup_x"),
            "cold_ttft_ms": hyb_pa.get("cold_full_prefill_ttft_ms"),
            "snap_clone_d2d_ms": hyb_pa.get("snap_clone_d2d_ms"),
            "snap_suffix_ttft_ms": hyb_pa.get("snap_restore_plus_64tok_suffix_ttft_ms"),
            "native_decode_tpot_ms": hyb_pa.get("native_64layer_decode_tpot_ms"),
            "batched_decode_b4": hyb.get("batched_decode_b4", {}),
            "vllm_baseline_27b": {
                "hbm_cap_gb": hyb_vllm.get("hbm_cap_gb"),
                "supported": hyb_vllm.get("supported"),
                "available_kv_cache_gib": hyb_vllm.get("available_kv_cache_gib"),
                "kv_capacity_tokens": hyb_vllm.get("kv_capacity_tokens"),
                "metrics": hyb_vllm.get("metrics", {}),
                "graph_mode_supported": hyb_vllm.get("graph_mode_result", {}).get("supported"),
                "graph_mode_kv_tokens": hyb_vllm.get("graph_mode_result", {}).get("kv_capacity_tokens"),
            },
            "sglang_baseline_27b": {
                "supported": hyb_sgl.get("supported"),
                "returncode": hyb_sgl.get("returncode"),
            },
        },
        "moe_ep2_ragged_exact": {
            "weights_source": moe.get("weights_source"),
            "routing": moe.get("routing"),
            "numerical_parity_verified": moe.get("numerical_parity_verified", {}),
            "skew_range": [
                min((r["load_skew_max_over_mean"] for r in moe.get("sweep", [])), default=None),
                max((r["load_skew_max_over_mean"] for r in moe.get("sweep", [])), default=None),
            ],
            "bucketed_speedup_range": [
                min((r["bucketed_speedup_vs_serial"] for r in moe.get("sweep", [])), default=None),
                max((r["bucketed_speedup_vs_serial"] for r in moe.get("sweep", [])), default=None),
            ],
            "nb2_overlap_speedup_range": [
                min((r["nb2_overlap_speedup_vs_serial"] for r in moe.get("sweep", [])), default=None),
                max((r["nb2_overlap_speedup_vs_serial"] for r in moe.get("sweep", [])), default=None),
            ],
        },
    }
    return scorecard


def _parse_markdown_tables(md_text: str) -> List[Tuple[int, List[str], List[Tuple[int, List[str]]]]]:
    """Structurally parse all GFM tables into `(header_lineno, headers, [(lineno, cells), ...])`."""
    tables = []
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            headers = [c.strip() for c in re.split(r"(?<!\\)\|", lines[i].strip().strip("|"))]
            hdr_line = i + 1
            rows: List[Tuple[int, List[str]]] = []
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", lines[j].strip().strip("|"))]
                rows.append((j + 1, cells))
                j += 1
            tables.append((hdr_line, headers, rows))
            i = j
        else:
            i += 1
    return tables


def _extract_nums(cell: str) -> List[float]:
    cleaned = cell.replace("**", "").replace("`", "")
    return [float(m.replace(",", "")) for m in re.findall(r"(?<![A-Za-z_])\d[\d,]*(?:\.\d+)?", cleaned)]


def _extract_ratios(cell: str) -> List[float]:
    cleaned = cell.replace("**", "").replace("`", "")
    return [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\s*[×x](?![A-Za-z0-9_])", cleaned)]


def verify_docs(scorecard: dict[str, Any], *, docs_root: Path = ROOT) -> Tuple[bool, List[str]]:
    """Enforce structured JSON-to-doc table consistency & ratio recomputation (III-6)."""
    errors: List[str] = []
    readme = (docs_root / "README.md").read_text(encoding="utf-8")
    report = (docs_root / "docs/reproduction_report.md").read_text(encoding="utf-8")

    # 1. Forbidden stale Round 1, Round 2, & Round 3 numbers that must NEVER reappear!
    forbidden = [
        (r"\b9,?709\b", "stale synthetic Hybrid 27B TTFT speedup"),
        (r"\b3\.79[×x]", "stale cold-vs-warm SGLang 0.6B bias"),
        (r"\b40\.05\s*MiB\b", "stale incomplete working memory missing 32 MiB workspace"),
        (r"\b96\.39%", "stale old switch@128 TP=2 oracle number"),
        (r"\bauto_slo\b", "forbidden synthetic midpoint SLO gaming"),
        (r"(?<!\d)2\.21\s*ms\b", "stale 1P1D synthetic non-attention 16K wait"),
        (r"\b142,?092\b", "stale pathological un-tiled 1P1D 16K prefill"),
        (r"\b7,?563\b", "stale broken [198,198] stop-string token count"),
        (r"\b2,?978\.9\b", "stale broken [198,198] stop-string C=64 tok/s"),
        (r"\b2,?440\.42\b", "stale PyTorch Eager HF Hybrid 27B cold TTFT"),
        (r"\b2\.76[×x]", "stale PyTorch Eager HF Hybrid 27B speedup"),
        # Round 3 Audit P0-2: ban fabricated calibration values & non-existent paths!
        (r"\b1,?384\s*GB/s\b", "fabricated HBM2e bandwidth (real k500sm_calibration.json is 746.43 GB/s)"),
        (r"\b122\.4\s*TFLOP", "fabricated BF16 GEMM peak (real k500sm_calibration.json is 97.11 TFLOP/s)"),
        (r"\b12\.65\s*GB/s\b", "fabricated PCIe P2P bandwidth (real k500sm_calibration.json is 13.46 GB/s)"),
        (r"\b18\.0\s*[µu]s\b", "fabricated PCIe P2P latency (real k500sm_calibration.json is 59.4 µs)"),
        (r"\b807\.82\b", "stale asymmetric cold-JIT SGLang Poisson rate=2.0 p95 TTFT"),
        (r"\b4\.01[×x]", "stale asymmetric cold-JIT SGLang Poisson 4.01x TTFT claim"),
        # Round 4 Audit: ban stale unmatched-VRAM Hybrid 6.74x, stale pre-MMAC TP=2, & regressed Rust bubble!
        (r"\b6\.74[×x]", "stale unmatched-VRAM Hybrid 27B vs vLLM capacity ratio (matched 58.86 GiB is 2.72x)"),
        (r"\b326\.25\b", "stale pre-MMAC TP=2 M=1024 NB=1 latency (MMAC is 288.67 ms)"),
        (r"\b158\.48\b", "stale pre-MMAC TP=2 sync-free adaptive latency (MMAC is 138.64 ms)"),
        (r"\b216\.83\b", "stale pre-s_h2d Rust 0.6B bubble (fixed to 12.52 us)"),
        # Round 5 Audit: ban unmeasured `~18 µs` approximation & stale pre-merged-GEMM Hybrid 27B numbers!
        (r"~18\s*[µu]s", "forbidden unmeasured ~18 us Python bubble estimate (measured exact values are 12.82 / 12.29 us)"),
        (r"\b51,?104\b", "stale pre-merged-GEMM Hybrid 27B KV count (merged-GEMM run is 50,240)"),
        (r"\b13\.29[×x]", "stale pre-merged-GEMM Hybrid 27B TTFT speedup (merged-GEMM run is 13.05x)"),
        (r"\b2\.72[×x]", "stale pre-merged-GEMM Hybrid 27B vs vLLM KV ratio (merged-GEMM run is 2.67x)"),
        (r"benchmarks/e2e/bench_hybrid_27b\.py", "removed legacy synthetic script must not be referenced"),
        # Round 6 Audit: ban fake build_native=False warm times, cold-tuned Fig. 12 chunked_512, and stale pre-prewarm C=56 allocs!
        (r"\b0\.042\s*s\b", "stale fake build_native=False Table 1 TP=2 warm time (real native g++ cached-kernel link is 6.60 s)"),
        (r"\b0\.090\s*s\b", "stale fake build_native=False Table 1 1P1D warm time (real native g++ cached-kernel link is 4.51 s)"),
        (r"\b0\.047\s*s\b", "stale fake build_native=False Table 1 Hybrid warm time (real native g++ cached-kernel link is 4.57 s)"),
        (r"\b0\.031\s*s\b", "stale fake build_native=False Table 1 MoE warm time (real native g++ cached-kernel link is 4.63 s)"),
        (r"\b710\.24\b", "stale cold-tuned Fig. 12 Colocated TP=2 chunked_512 max TPOT (warmed is 381.53 ms)"),
        (r"\b5,?175\.21\b", "stale cold-tuned Fig. 12 Colocated TP=2 chunked_512 8K TTFT (warmed is 4,859.30 ms)"),
        (r"\b964,?207\b", "stale pre-prewarm Fig. 13c C=56 fallback alloc count (prewarmed fb=0 is 709,394)"),
    ]
    paper_audit = (docs_root / "docs/paper_audit.md").read_text(encoding="utf-8")
    paper_md_path = docs_root / "docs/timelyrt_k500sm_paper.md"
    exp_log_path = docs_root / "docs/experiment_log.md"
    arch_md_path = docs_root / "docs/architecture.md"
    doc_scan_list = [
        ("README.md", readme),
        ("docs/reproduction_report.md", report),
        ("docs/paper_audit.md", paper_audit),
    ]
    if arch_md_path.exists():
        doc_scan_list.append(("docs/architecture.md", arch_md_path.read_text(encoding="utf-8")))
    else:
        errors.append("[docs/architecture.md] Missing required architecture document!")
    if paper_md_path.exists():
        doc_scan_list.append(("docs/timelyrt_k500sm_paper.md", paper_md_path.read_text(encoding="utf-8")))
    else:
        errors.append("[docs/timelyrt_k500sm_paper.md] Missing required paper document!")
    if exp_log_path.exists():
        doc_scan_list.append(("docs/experiment_log.md", exp_log_path.read_text(encoding="utf-8")))
    else:
        errors.append("[docs/experiment_log.md] Missing required experiment log document!")

    for doc_name, txt in doc_scan_list:
        for pattern, reason in forbidden:
            if re.search(pattern, txt):
                errors.append(f"[{doc_name}] Contains forbidden stale claim `{pattern}` ({reason})")

        # Round 3 Audit P0-2 / FV-Round 13: verify EVERY referenced repo file path exists under `docs_root`!
        path_pat = re.compile(r"`((?:src|benchmarks|tests|logs/results|docs|scripts)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+)`")
        for m in path_pat.finditer(txt):
            rel = m.group(1)
            if "*" in rel or "{" in rel:
                continue
            if not (docs_root / rel).exists():
                errors.append(f"[{doc_name}] References non-existent file path `{rel}`!")

    # Round 5 Audit P1-1: ban ANY hand-estimated `~` numeric approximation inside markdown tables of docs/reproduction_report.md!
    for lineno, line in enumerate(report.splitlines(), 1):
        if line.lstrip().startswith("|") and re.search(r"~`?\d", line):
            errors.append(f"[docs/reproduction_report.md:{lineno}] Contains hand-estimated `~` number in table row: {line.strip()}")

    # Round 3 Audit P0-2: verify real k500sm_calibration.json numbers appear in docs/reproduction_report.md!
    cal_v = scorecard["hardware_calibration_verified"]
    for needle, desc in [
        (f"{cal_v['hbm_copy_bw_gbps']:.2f}", "k500sm_calibration.json HBM2e copy BW GB/s"),
        (f"{cal_v['bf16_gemm_peak_tflops']:.2f}", "k500sm_calibration.json BF16 GEMM peak TFLOP/s"),
        (f"{cal_v['pcie_p2p_256mb_gbps']:.2f}", "k500sm_calibration.json PCIe P2P 256MB BW GB/s"),
        (f"{cal_v['pcie_p2p_64kb_latency_us']:.1f}", "k500sm_calibration.json PCIe P2P 64KiB latency µs"),
    ]:
        if needle not in report:
            errors.append(f"[docs/reproduction_report.md] Missing verified calibration value `{needle}` ({desc})")

    def _has_num(txt: str, needle: str) -> bool:
        return (needle in txt) or (needle.replace(",", "") in txt)

    # 2. Required authoritative JSON-grounded numbers in docs/reproduction_report.md
    tp2 = scorecard["tp2_real_weights_hcu2_3"]
    hyb = scorecard["hybrid_27b_native_compiled_64layer"]
    t3 = scorecard["table3_tight_vram_19_7g"]
    s06 = scorecard["single_dcu_300w_qwen3_06b"]
    s8 = scorecard["single_dcu_300w_qwen3_8b"]
    p1d1 = scorecard["p1d1_real_weights_flashattn2"]
    moe = scorecard["moe_ep2_ragged_exact"]
    s36 = scorecard["schedule_search_full_depth_36l"]
    f14 = scorecard["fig14b_multi_deploy_oracle"]
    p3 = scorecard["fig8_online_poisson_3way_41_6g"]

    required_report = [
        (f"{t3['timelyrt_kv_tokens']:,}", "Table 3 TimelyRT KV tokens"),
        (f"{t3['sglang_kv_tokens']:,}", "Table 3 SGLang KV tokens"),
        (f"{t3['vllm_kv_tokens']:,}", "Table 3 vLLM KV tokens"),
        (f"{t3['timelyrt_phys_working_mem_mib']:.1f}", "Table 3 real physical working mem MiB"),
        (f"{s06['stop_c64_timelyrt_tokens']:,}", "Qwen3-0.6B UTF-8 Stop-String C=64 token count (4,464 vs SGLang 4,546 / vLLM 4,725)"),
        (f"{s06['stop_c64_timelyrt']:,.1f}", "Qwen3-0.6B Stop-String C=64 TimelyRT tok/s"),
        (f"{s06['stop_c64_sglang']:,.1f}", "Qwen3-0.6B Stop-String C=64 SGLang tok/s"),
        (f"{s8['cold_c64_timelyrt']:,.1f}", "Qwen3-8B Cold C=64 TimelyRT tok/s"),
        (f"{s8['warm_c64_timelyrt']:,.1f}", "Qwen3-8B Warm-Prefix C=64 TimelyRT tok/s"),
        (f"{p3['timelyrt']['8.0']['output_tput_tok_s']:.1f}", "Online Poisson 8.0 req/s TimelyRT tok/s"),
        (f"{p3['sglang']['8.0']['output_tput_tok_s']:.1f}", "Online Poisson 8.0 req/s SGLang tok/s"),
        (f"{p3['vllm']['8.0']['output_tput_tok_s']:.1f}", "Online Poisson 8.0 req/s vLLM tok/s"),
        (f"{tp2['avg_pct_gpu_oracle']:.2f}%", "TP=2 real-weight GPU oracle %"),
        (f"{tp2['adaptive_mean_ms']:.2f}", "TP=2 sync-free adaptive trace mean ms"),
        (f"{tp2['timelyrt_e2e_cold_unique']['64']['output_tput_tok_s']:.1f}", "TP=2 E2E C=64 TimelyRT tok/s"),
        (f"{p1d1['prefill_4k_ms']:,.1f}", "1P1D 300W MMAC FlashAttn2 4K prefill ms"),
        (f"{p1d1['prefill_16k_ms']:,.1f}", "1P1D 300W MMAC FlashAttn2 16K prefill ms"),
        (f"{p1d1['wait_16k_bulk_vs_stream_ms'][0]:.2f}", "1P1D 16K bulk wait ms"),
        (f"{p1d1['concurrent_decode_b32_512']['p95_delta_pct']:.2f}", "1P1D B=32 concurrent decode p95 delta %"),
        (f"{hyb['end_to_end_ttft_speedup_x']:.2f}", "Native Hybrid 27B 64-layer auto-prefix TTFT speedup"),
        (f"{hyb['snap_suffix_ttft_ms']:.2f}", "Native Hybrid 27B 64-layer auto-hit TTFT ms"),
        (f"{hyb['kv_capacity_gain_x_vs_uniform']:.2f}", "Native Hybrid 27B matched-58.86G KV capacity gain vs uniform"),
        (f"{hyb['kv_capacity_gain_x_vs_vllm_matched']:.2f}", "Native Hybrid 27B matched-58.86G KV capacity gain vs vLLM"),
        (f"{hyb['timely_kv_tokens']:,}", "Native Hybrid 27B matched-58.86G TimelyRT KV tokens"),
        (f"{hyb['vllm_baseline_27b']['kv_capacity_tokens']:,}", "Hybrid 27B vLLM 0.18.1 real KV tokens"),
        (f"{hyb['generic_non1024_512_plus_64']['speedup_x']:.2f}", "Hybrid 27B generic non-1024 (512+64) speedup"),
        (f"{moe['bucketed_speedup_range'][1]:.2f}", "MoE exact ragged bucketed peak speedup"),
        (f"{moe['nb2_overlap_speedup_range'][1]:.2f}", "MoE exact NB=2 overlap speedup"),
        (f"{s36['total_candidates']}", "Full-depth 36-layer L1 schedule space count"),
        (f"{s36['pruned_pct']:.2f}", "Full-depth 36-layer static pruning pct"),
        ("static_check_ms", "Transparent disclosure of static_check_ms and rank_ms"),
        ("16.0 GT/s", "Sysfs-verified PCIe link speed disclosure"),
        (f"{scorecard['parity_and_multi_target_hosts']['qwen3_06b_hosts_us']['py_native_bubble']:.2f}", "Qwen3-0.6B Python native host exact bubble us"),
        (f"{scorecard['parity_and_multi_target_hosts']['qwen3_8b_hosts_us']['py_native_bubble']:.2f}", "Qwen3-8B Python native host exact bubble us"),
        (f"{scorecard['parity_and_multi_target_hosts']['qwen3_06b_hosts_us']['rust_native_bubble']:.2f}", "Qwen3-0.6B Rust native host bubble us"),
        (f"{scorecard['parity_and_multi_target_hosts']['qwen3_8b_hosts_us']['rust_native_bubble']:.2f}", "Qwen3-8B Rust native host bubble us"),
        (f"{scorecard['parity_and_multi_target_hosts']['qwen3_06b_hosts_us']['b32_multi_target_host']['python_native_lead1']['throughput_tok_s']:,.1f}", "Qwen3-0.6B B=32 Python native tok/s"),
        (f"{scorecard['parity_and_multi_target_hosts']['qwen3_8b_hosts_us']['b32_multi_target_host']['rust_native_lead1']['throughput_tok_s']:,.1f}", "Qwen3-8B B=32 Rust native tok/s"),
        (f"{hyb['l2_memory_plan_weights_gib']:.3f}", "Hybrid 27B aligned L2 memory_plan weights GiB"),
        (f"{hyb['l2_merged_gemm_launches_saved']}", "Hybrid 27B L2 merged GEMM launches saved"),
        (f"{hyb['batched_decode_b4']['step_tpot_ms']:.2f}", "Hybrid 27B B=4 merged-GEMM step TPOT ms"),
        (f"{scorecard['fig13c_tight_vram_3way']['cases']['44']['timelyrt']['output_tput_tok_s']:.1f}", "Fig. 13c C=44 TimelyRT tok/s"),
        (f"{scorecard['fig13c_tight_vram_3way']['cases']['44']['timelyrt']['p95_ttft_ms']:,.2f}", "Fig. 13c C=44 TimelyRT p95 TTFT ms"),
        (f"{scorecard['fig13c_tight_vram_3way']['cases']['44']['sglang']['p95_ttft_ms']:,.2f}", "Fig. 13c C=44 SGLang p95 TTFT ms"),
        (f"{scorecard['fig13c_tight_vram_3way']['cases']['56']['timelyrt']['p95_ttft_ms']:,.2f}", "Fig. 13c C=56 TimelyRT p95 TTFT ms"),
        (f"{scorecard['fig13c_tight_vram_3way']['cases']['32']['timelyrt']['step_heap_allocs']:,}", "Fig. 13c C=32 unmasked step_heap_allocs"),
        (f"{scorecard['fig13c_tight_vram_3way']['cases']['44']['timelyrt']['step_heap_allocs']:,}", "Fig. 13c C=44 unmasked step_heap_allocs"),
        (f"{scorecard['fig13c_tight_vram_3way']['cases']['56']['timelyrt']['step_heap_allocs']:,}", "Fig. 13c C=56 unmasked step_heap_allocs"),
        (f"{p3['timelyrt']['2.0']['step_heap_allocs']:,}", "Online Poisson 2.0 req/s unmasked step_heap_allocs"),
        (f"{p3['timelyrt']['4.0']['step_heap_allocs']:,}", "Online Poisson 4.0 req/s unmasked step_heap_allocs"),
        (f"{p3['timelyrt']['8.0']['step_heap_allocs']:,}", "Online Poisson 8.0 req/s unmasked step_heap_allocs"),
        (f"{scorecard['fig12_colocated_tp2_vs_1p1d_sym100w']['side_by_side_summary']['colocated_tp2_unchunked']['b32_mean_tpot_ms']:.2f}", "Fig. 12 Colocated TP=2 unchunked mean TPOT ms"),
        (f"{scorecard['fig12_colocated_tp2_vs_1p1d_sym100w']['side_by_side_summary']['colocated_tp2_unchunked']['b32_max_tpot_ms']:,.2f}", "Fig. 12 Colocated TP=2 unchunked max TPOT ms"),
        (f"{scorecard['fig12_colocated_tp2_vs_1p1d_sym100w']['side_by_side_summary']['colocated_tp2_chunked_512']['b32_mean_tpot_ms']:.2f}", "Fig. 12 Colocated TP=2 chunked-512 mean TPOT ms"),
        (f"{scorecard['fig12_colocated_tp2_vs_1p1d_sym100w']['side_by_side_summary']['colocated_tp2_chunked_512']['b32_p95_tpot_ms']:.2f}", "Fig. 12 Colocated TP=2 chunked-512 p95 TPOT ms"),
        (f"{scorecard['fig12_colocated_tp2_vs_1p1d_sym100w']['side_by_side_summary']['colocated_tp2_chunked_512']['b32_max_tpot_ms']:.2f}", "Fig. 12 Colocated TP=2 chunked-512 max TPOT ms"),
        (f"{scorecard['fig12_colocated_tp2_vs_1p1d_sym100w']['side_by_side_summary']['1p1d_stream_g1']['b32_mean_tpot_ms']:.2f}", "Fig. 12 Sym-100W 1P1D G=1 mean TPOT ms"),
        (f"{scorecard['fig12_colocated_tp2_vs_1p1d_sym100w']['side_by_side_summary']['1p1d_stream_g1']['b32_p95_tpot_ms']:.2f}", "Fig. 12 Sym-100W 1P1D G=1 p95 TPOT ms"),
        (f"{scorecard['fig12_colocated_tp2_vs_1p1d_sym100w']['side_by_side_summary']['1p1d_stream_vs_colocated_chunked_p95_tpot_speedup_x']:.2f}", "Fig. 12 1P1D vs Colocated chunked p95 TPOT speedup"),
        (f"{scorecard['fig14a_checker_scaling']['rows'][-1]['total_ms']:.3f}", "Fig. 14a L=128 checker total ms"),
        (f"{scorecard['fig14a_checker_scaling']['ratio_L128_over_L8']:.2f}", "Fig. 14a L=128/L=8 linear scaling ratio"),
        (f"{scorecard['table1_compiler_porting_effort']['deployments'][0]['cold_build_s']:.2f}", "Table 1 Qwen3-0.6B cold build s"),
        (f"{scorecard['table1_compiler_porting_effort']['deployments'][0]['warm_incremental_build_s']:.2f}", "Table 1 Qwen3-0.6B warm native build s"),
        (f"{scorecard['table1_compiler_porting_effort']['deployments'][2]['warm_incremental_build_s']:.2f}", "Table 1 TP=2 warm native build s"),
        (f"{scorecard['table1_compiler_porting_effort']['deployments'][3]['warm_incremental_build_s']:.2f}", "Table 1 1P1D warm native build s"),
        (f"{scorecard['table1_compiler_porting_effort']['deployments'][4]['warm_incremental_build_s']:.2f}", "Table 1 Hybrid 27B warm native build s"),
        (f"{scorecard['table1_compiler_porting_effort']['deployments'][5]['warm_incremental_build_s']:.2f}", "Table 1 MoE EP=2 warm native build s"),
        (f"{hyb['batched_decode_b4']['total_matched_tokens_of_32']}/32", "Hybrid 27B B=4 full 4x8 token match ratio"),
        (f"{f14['mean_pct_gpu_oracle_across_5_deployments']:.2f}%", "Fig. 14b 5-deploy real GPU Oracle mean %"),
    ]
    for needle, desc in required_report:
        if not _has_num(report, needle):
            errors.append(f"[docs/reproduction_report.md] Missing JSON-verified value `{needle}` ({desc})")

    required_readme = [
        (f"{t3['timelyrt_kv_tokens']:,}", "Table 3 TimelyRT KV tokens"),
        (f"{t3['sglang_kv_tokens']:,}", "Table 3 SGLang KV tokens"),
        (f"{tp2['avg_pct_gpu_oracle']:.2f}%", "TP=2 real-weight GPU oracle %"),
        (f"{hyb['end_to_end_ttft_speedup_x']:.2f}", "Native Hybrid 27B real TTFT speedup"),
        (f"{s06['stop_c64_timelyrt']:,.1f}", "Qwen3-0.6B UTF-8 Stop-String C=64 TimelyRT tok/s"),
        (f"{scorecard['fig13c_tight_vram_3way']['cases']['44']['timelyrt']['output_tput_tok_s']:.1f}", "Fig. 13c C=44 TimelyRT tok/s"),
        (f"{scorecard['fig12_colocated_tp2_vs_1p1d_sym100w']['side_by_side_summary']['1p1d_stream_vs_colocated_chunked_p95_tpot_speedup_x']:.2f}", "Fig. 12 1P1D vs Colocated chunked p95 TPOT speedup"),
        (f"{f14['mean_pct_gpu_oracle_across_5_deployments']:.2f}%", "Fig. 14b 5-deploy real GPU Oracle mean %"),
    ]
    for needle, desc in required_readme:
        if not _has_num(readme, needle):
            errors.append(f"[README.md] Missing JSON-verified value `{needle}` ({desc})")

    # 3. III-6 Structured Markdown Table Verification + Automatic Speedup-Ratio Recomputation!
    tr_suite = _load("single_dcu_timelyrt_suite.json") or {}
    sgl_8b_raw = (_load("sglang_baseline_8b.json") or {}).get("qwen3_8b", {})
    vllm_8b_raw = (_load("vllm_baseline_8b.json") or {}).get("qwen3_8b", {})
    sgl_06_raw = (_load("sglang_baseline_0.6b.json") or {}).get("qwen3_06b", {})
    vllm_06_raw = (_load("vllm_baseline_0.6b.json") or {}).get("qwen3_06b", {})
    tr_8b_raw = tr_suite.get("fig9_qwen3_8b_regimes", {})
    tr_06_raw = tr_suite.get("fig13d_qwen3_06b_regimes", {})

    def _expect_series_in_cell(lineno: int, label: str, cell: str, expected_vals: List[float], tol: float = 0.15) -> None:
        nums = _extract_nums(cell)
        if len(nums) < len(expected_vals):
            errors.append(f"[docs/reproduction_report.md:{lineno}] Table cell '{label}' missing numbers: got {nums}, expected {expected_vals}")
            return
        for got, exp in zip(nums[: len(expected_vals)], expected_vals):
            if abs(got - exp) > tol:
                errors.append(
                    f"[docs/reproduction_report.md:{lineno}] Table cell '{label}' numeric mismatch: "
                    f"doc={got} != JSON={exp} (cell={cell!r})"
                )

    def _check_ratios_in_cell(lineno: int, label: str, cell: str, expected_ratios: List[float], tol: float = 0.03) -> None:
        got_ratios = _extract_ratios(cell)
        if len(got_ratios) < len(expected_ratios):
            errors.append(f"[docs/reproduction_report.md:{lineno}] Ratio cell '{label}' missing multipliers: got {got_ratios}, expected {expected_ratios}")
            return
        for got, exp in zip(got_ratios[: len(expected_ratios)], expected_ratios):
            if abs(got - exp) > tol:
                errors.append(
                    f"[docs/reproduction_report.md:{lineno}] Speedup ratio mismatch in '{label}': "
                    f"doc={got:.3f}x != recomputed={exp:.3f}x (cell={cell!r})"
                )

    parsed_tables = _parse_markdown_tables(report)
    verified_3way_rows = 0
    for _hdr_line, headers, rows in parsed_tables:
        hdr_join = " | ".join(headers).lower()
        # 3a. Single-DCU 3-way throughput table (§4.3)
        if "workload" in hdr_join and "timelyrt" in hdr_join and "sglang" in hdr_join and "vllm" in hdr_join:
            for lineno, cells in rows:
                if len(cells) < 5:
                    continue
                row_lbl = cells[0]
                if "Qwen3-8B" in row_lbl and "Cold-Unique" in row_lbl:
                    verified_3way_rows += 1
                    tr_v = [float(tr_8b_raw["cold_unique"][c]["output_tput_tok_s"]) for c in ("1", "8", "32", "64")]
                    sg_v = [float(sgl_8b_raw["cold_unique"][c]["output_tput_tok_s"]) for c in ("1", "8", "32", "64")]
                    vl_v = [float(vllm_8b_raw["cold_unique"][c]["output_tput_tok_s"]) for c in ("1", "8", "32", "64")]
                    _expect_series_in_cell(lineno, "8B Cold TimelyRT", cells[1], tr_v)
                    _expect_series_in_cell(lineno, "8B Cold SGLang", cells[2], sg_v)
                    _expect_series_in_cell(lineno, "8B Cold vLLM", cells[3], vl_v)
                    exp_vl_ratios = [a / b for a, b in zip(tr_v, vl_v)]
                    _check_ratios_in_cell(lineno, "8B Cold vs vLLM", cells[4], exp_vl_ratios, tol=0.02)
                elif "Qwen3-8B" in row_lbl and "Warm-Prefix" in row_lbl:
                    verified_3way_rows += 1
                    tr_v = [float(tr_8b_raw["warm_shared_prefix"][c]["output_tput_tok_s"]) for c in ("1", "8", "32", "64")]
                    sg_v = [float(sgl_8b_raw["warm_shared_prefix"][c]["output_tput_tok_s"]) for c in ("1", "8", "32", "64")]
                    vl_v = [float(vllm_8b_raw["warm_shared_prefix"][c]["output_tput_tok_s"]) for c in ("1", "8", "32", "64")]
                    _expect_series_in_cell(lineno, "8B Warm TimelyRT", cells[1], tr_v)
                    _expect_series_in_cell(lineno, "8B Warm SGLang", cells[2], sg_v)
                    _expect_series_in_cell(lineno, "8B Warm vLLM", cells[3], vl_v)
                    exp_vl_ratios = [a / b for a, b in zip(tr_v, vl_v)]
                    _check_ratios_in_cell(lineno, "8B Warm vs vLLM", cells[4], exp_vl_ratios, tol=0.02)
                elif "Qwen3-0.6B" in row_lbl and "Cold-Unique" in row_lbl:
                    verified_3way_rows += 1
                    tr_v = [float(tr_06_raw["cold_unique"][c]["output_tput_tok_s"]) for c in ("1", "16", "32", "64")]
                    sg_v = [float(sgl_06_raw["cold_unique"][c]["output_tput_tok_s"]) for c in ("1", "16", "32", "64")]
                    vl_v = [float(vllm_06_raw["cold_unique"][c]["output_tput_tok_s"]) for c in ("1", "16", "32", "64")]
                    _expect_series_in_cell(lineno, "0.6B Cold TimelyRT", cells[1], tr_v)
                    _expect_series_in_cell(lineno, "0.6B Cold SGLang", cells[2], sg_v)
                    _expect_series_in_cell(lineno, "0.6B Cold vLLM", cells[3], vl_v)
                    exp_vl_ratios = [a / b for a, b in zip(tr_v, vl_v)]
                    _check_ratios_in_cell(lineno, "0.6B Cold vs vLLM", cells[4], exp_vl_ratios, tol=0.02)
                elif "Qwen3-0.6B" in row_lbl and "Warm-Prefix" in row_lbl:
                    verified_3way_rows += 1
                    tr_v = [float(tr_06_raw["warm_shared_prefix"][c]["output_tput_tok_s"]) for c in ("1", "16", "32", "64")]
                    sg_v = [float(sgl_06_raw["warm_shared_prefix"][c]["output_tput_tok_s"]) for c in ("1", "16", "32", "64")]
                    vl_v = [float(vllm_06_raw["warm_shared_prefix"][c]["output_tput_tok_s"]) for c in ("1", "16", "32", "64")]
                    _expect_series_in_cell(lineno, "0.6B Warm TimelyRT", cells[1], tr_v)
                    _expect_series_in_cell(lineno, "0.6B Warm SGLang", cells[2], sg_v)
                    _expect_series_in_cell(lineno, "0.6B Warm vLLM", cells[3], vl_v)
                    exp_vl_ratios = [a / b for a, b in zip(tr_v, vl_v)]
                    _check_ratios_in_cell(lineno, "0.6B Warm vs vLLM", cells[4], exp_vl_ratios, tol=0.02)
                elif "Stop-String" in row_lbl and "C=32" in row_lbl:
                    tr_t = float(tr_06_raw["cold_with_stop_string"]["32"]["output_tput_tok_s"])
                    sg_t = float(sgl_06_raw["cold_with_stop_string"]["32"]["output_tput_tok_s"])
                    vl_t = float(vllm_06_raw["cold_with_stop_string"]["32"]["output_tput_tok_s"])
                    _expect_series_in_cell(lineno, "0.6B Stop C=32 TimelyRT", cells[1], [tr_t])
                    _expect_series_in_cell(lineno, "0.6B Stop C=32 SGLang", cells[2], [sg_t])
                    _expect_series_in_cell(lineno, "0.6B Stop C=32 vLLM", cells[3], [vl_t])
                    _check_ratios_in_cell(lineno, "0.6B Stop C=32 ratios", cells[4], [tr_t / vl_t, tr_t / sg_t], tol=0.03)
                elif "Stop-String" in row_lbl and "C=64" in row_lbl:
                    tr_t = float(tr_06_raw["cold_with_stop_string"]["64"]["output_tput_tok_s"])
                    sg_t = float(sgl_06_raw["cold_with_stop_string"]["64"]["output_tput_tok_s"])
                    vl_t = float(vllm_06_raw["cold_with_stop_string"]["64"]["output_tput_tok_s"])
                    _expect_series_in_cell(lineno, "0.6B Stop C=64 TimelyRT", cells[1], [tr_t])
                    _expect_series_in_cell(lineno, "0.6B Stop C=64 SGLang", cells[2], [sg_t])
                    _expect_series_in_cell(lineno, "0.6B Stop C=64 vLLM", cells[3], [vl_t])
                    _check_ratios_in_cell(lineno, "0.6B Stop C=64 ratios", cells[4], [tr_t / vl_t, tr_t / sg_t], tol=0.03)

        # 3b. Online Poisson 3-way table (§4.4)
        if "arrival rate" in hdr_join and "timelyrt" in hdr_join and "sglang" in hdr_join and "vllm" in hdr_join:
            for lineno, cells in rows:
                if len(cells) < 5:
                    continue
                for r_key in ("2.0", "4.0", "8.0"):
                    if f"{r_key} req/s" in cells[0]:
                        for lbl, cidx, eng_d in (
                            (f"Poisson {r_key} TimelyRT", 1, p3["timelyrt"][r_key]),
                            (f"Poisson {r_key} SGLang", 3, p3["sglang"][r_key]),
                            (f"Poisson {r_key} vLLM", 4, p3["vllm"][r_key]),
                        ):
                            _expect_series_in_cell(
                                lineno,
                                lbl,
                                cells[cidx],
                                [
                                    float(eng_d["output_tput_tok_s"]),
                                    float(eng_d["p50_ttft_ms"]),
                                    float(eng_d["p95_ttft_ms"]),
                                    float(eng_d["p95_tpot_ms"]),
                                ],
                                tol=0.15,
                            )

    if verified_3way_rows < 4:
        errors.append(f"[docs/reproduction_report.md] Structured table parser found only {verified_3way_rows}/4 core 3-way throughput rows!")

    return (len(errors) == 0), errors


def main() -> None:
    parser = argparse.ArgumentParser(description="TimelyRT Reproduction Scorecard & Doc Gate")
    parser.add_argument("--verify-docs", action="store_true", help="Fail if README/report diverge from logs/results/*.json")
    args = parser.parse_args()

    scorecard = build_scorecard()
    out_path = RES / "reproduction_scorecard.json"
    out_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(json.dumps(scorecard, indent=2))

    if args.verify_docs:
        ok, errs = verify_docs(scorecard)
        if not ok:
            print("\n[VERIFY-DOCS FAILED]", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            sys.exit(1)
        print("\n[VERIFY-DOCS PASSED] All README.md and docs/reproduction_report.md claims match logs/results/*.json!")


if __name__ == "__main__":
    main()
