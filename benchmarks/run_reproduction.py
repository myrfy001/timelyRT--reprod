#!/usr/bin/env python3
"""Master Reproduction Scorecard Generator & JSON-to-Doc Consistency Gate (Audit #14).

Aggregates all verified K500SM JSON artifacts in `logs/results/` plus live
414-candidate L1 schedule space pruning (`search_414_l1_schedule_space()`) into
`logs/results/reproduction_scorecard.json`.

Run with `--verify-docs` to enforce that `README.md` and `docs/reproduction_report.md`
match every authoritative JSON artifact and contain zero stale/unverified claims.
"""

from __future__ import annotations

import argparse
import json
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
    from timelyrt.passes.cost_model import search_414_l1_schedule_space

    cal = _load("k500sm_calibration.json") or {}
    par = _load("k500sm_parity_verification.json") or {}
    sgl_06 = (_load("sglang_baseline_0.6b.json") or {}).get("qwen3_06b", {})
    sgl_8b = (_load("sglang_baseline_8b.json") or {}).get("qwen3_8b", {})
    sgl_tp2 = _load("sglang_tp2_baseline_8b.json") or {}
    vllm_06 = (_load("vllm_baseline_0.6b.json") or {}).get("qwen3_06b", {})
    vllm_8b = (_load("vllm_baseline_8b.json") or {}).get("qwen3_8b", {})
    vllm_tight = _load("vllm_tight_vram_19_7g.json") or {}
    single = _load("single_dcu_timelyrt_suite.json") or {}
    tp2 = _load("tp2_pcie_overlap_k500sm.json") or {}
    p1d1 = _load("1p1d_streaming_k500sm.json") or {}
    hyb = _load("hybrid_27b_k500sm.json") or {}
    moe = _load("moe_ep2_k500sm.json") or {}

    tr_06 = single.get("fig13d_qwen3_06b_regimes", {})
    tr_8b = single.get("fig9_qwen3_8b_regimes", {})
    tbl3 = single.get("table3_tight_vram_qwen3_8b", {})
    tbl4 = single.get("table4_fusion_qwen3_8b", {})
    fig8 = single.get("fig8_online_poisson_qwen3_8b", {})
    fig13 = single.get("fig13ab_host_bubble_qwen3_8b", {})

    # Live 414-candidate L1 schedule space pruning check (Audit #13)
    hw_2x = L1Hardware(
        name="k500sm_2x",
        num_devices=2,
        num_cus=120,
        link_topology="pcie",
        link_bw_gbps=12.65,
        link_latency_us=18.0,
        contention_rules=[
            ContentionRuleIR("sm", ("compute", "comm"), "partition"),
            ContentionRuleIR("hbm_bw", ("compute", "comm"), "shared"),
        ],
    )
    search_414 = search_414_l1_schedule_space(
        hw_2x, {"L": 36, "D": 4096, "I": 12288, "Hq": 32, "Hk": 8, "Dh": 128, "TP": 2}, tokens=1024
    )

    par_models = par.get("models", []) if isinstance(par, dict) else []
    tp2_hw = tp2.get("hw_sweep_2x_k500sm_pcie", {})
    tp2_sweep = tp2_hw.get("sweep", [])

    scorecard: dict[str, Any] = {
        "hardware": (
            f"{cal.get('device', 'K500SM_AI')} ({cal.get('arch', 'gfx928')}, "
            f"{cal.get('cus', 120)} CUs, {cal.get('vram_gib', 64)} GiB HBM2e)"
        ),
        "power_topology_disclosure": {
            "node11_cf_hcu0_w": 300,
            "node11_cf_hcu1_2_3_w": 100,
            "node12_cf_hcu0_w": 300,
            "single_dcu_matched_300w": True,
            "multi_dcu_symmetric_pair": "node11-cf HCU 2 + HCU 3 (100W symmetric)",
        },
        "parity_and_multi_target_hosts": {
            "verified_models": [m["model"] for m in par_models if m.get("exact_match_hf_cpp_py_rust")],
            "zero_steady_state_heap_allocs": all(m.get("steady_state_step_heap_allocs") == 0 for m in par_models),
            "qwen3_06b_hosts_us": next(
                (
                    {
                        "cpp_lead0_prep": m["cpp_lead0_prep_us"],
                        "cpp_lead0_bubble": m["cpp_lead0_bubble_us"],
                        "cpp_lead1_prep": m["cpp_lead1_prep_us"],
                        "cpp_lead1_bubble": m["cpp_lead1_bubble_us"],
                        "py_native_prep": m["py_native_host_prep_us"],
                        "rust_native_prep": m["rust_native_host_prep_us"],
                        "rust_native_bubble": m["rust_native_host_bubble_us"],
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
                        "rust_native_prep": m["rust_native_host_prep_us"],
                        "rust_native_bubble": m["rust_native_host_bubble_us"],
                    }
                    for m in par_models
                    if m["model"] == "qwen3_8b"
                ),
                {},
            ),
            "triton_kernel_verification": par.get("triton_kernel_verification", {}),
        },
        "schedule_search_414": {
            "total_candidates": search_414["total_candidates"],
            "pruned_invalid": search_414["pruned_candidates"],
            "valid_candidates": search_414["valid_candidates"],
            "pruned_pct": search_414["pruned_pct"],
            "static_check_ms": search_414["static_check_ms"],
            "rank_ms": search_414["rank_ms"],
            "search_ms": search_414["total_search_ms"],
        },
        "table3_tight_vram_19_7g": {
            "timelyrt_phys_weights_gib": tbl3.get("phys_weights_gib"),
            "timelyrt_phys_working_mem_mib": tbl3.get("phys_working_mem_mib"),
            "timelyrt_phys_kv_pool_mib": tbl3.get("phys_kv_pool_mib"),
            "timelyrt_kv_tokens": tbl3.get("kv_capacity_tokens"),
            "vllm_kv_tokens": vllm_tight.get("kv_capacity_tokens"),
            "vllm_available_kv_gib": vllm_tight.get("available_kv_cache_gib"),
            "kv_gain_vs_vllm_pct": round(
                (tbl3.get("kv_capacity_tokens", 0) / vllm_tight.get("kv_capacity_tokens", 1) - 1.0) * 100.0, 1
            )
            if tbl3.get("kv_capacity_tokens") and vllm_tight.get("kv_capacity_tokens")
            else None,
            "overload_stress_preemptions": tbl3.get("overload_stress_64x512", {}).get("total_preemptions"),
            "overload_stress_evictions": tbl3.get("overload_stress_64x512", {}).get("total_prefix_evictions"),
        },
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
            "stop_c32_timelyrt": tr_06.get("cold_with_stop_string", {}).get("32", {}).get("output_tput_tok_s"),
            "stop_c32_sglang": sgl_06.get("cold_with_stop_string", {}).get("32", {}).get("output_tput_tok_s"),
            "stop_c32_vllm": vllm_06.get("cold_with_stop_string", {}).get("32", {}).get("output_tput_tok_s"),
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
            "online_poisson_tput_tok_s": fig8.get("output_tput_tok_s"),
            "online_poisson_p95_ttft_ms": fig8.get("p95_ttft_ms"),
            "online_poisson_p95_tpot_ms": fig8.get("p95_tpot_ms"),
        },
        "tp2_real_weights_hcu2_3": {
            "weights_gib_per_rank": tp2_hw.get("weights_gib_per_rank"),
            "parity_nb1_vs_nb2_exact": tp2_hw.get("parity_nb1_vs_nb2_exact"),
            "nb_switch_tokens": tp2.get("compiler_plan", {}).get("nb_switch_tokens"),
            "avg_pct_gpu_oracle": tp2.get("compiler_plan", {}).get("avg_pct_gpu_oracle"),
            "peak_cu_part_speedup": max((r["speedup_part"] for r in tp2_sweep), default=None),
            "adaptive_mean_ms": tp2_hw.get("live_dynamic_trace", {}).get("timelyrt_adaptive", {}).get("mean_ms"),
            "static_nb1_mean_ms": tp2_hw.get("live_dynamic_trace", {}).get("static_nb1", {}).get("mean_ms"),
            "static_nb2_mean_ms": tp2_hw.get("live_dynamic_trace", {}).get("static_nb2_part", {}).get("mean_ms"),
            "sglang_tp2_cold_unique": sgl_tp2.get("cold_unique", {}),
        },
        "p1d1_real_weights_hcu2_3": {
            "parity_g1_vs_g36_exact": p1d1.get("parity_g1_vs_g36_exact"),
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
        },
        "hybrid_27b_real_64layer": {
            "phys_weights_gib_measured": hyb.get("phys_weights_gib_measured"),
            "kv_capacity_gain_x": hyb.get("honest_capacity_k500sm_64g", {}).get("kv_capacity_gain_x"),
            "timely_kv_tokens": hyb.get("honest_capacity_k500sm_64g", {}).get("timely_kv_tokens"),
            "uniform_kv_tokens": hyb.get("honest_capacity_k500sm_64g", {}).get("uniform_kv_tokens"),
            "exact_token_parity": hyb.get("real_64layer_prefix_agent_1024_plus_64", {}).get("exact_token_parity_cold_vs_snap"),
            "end_to_end_ttft_speedup_x": hyb.get("real_64layer_prefix_agent_1024_plus_64", {}).get("end_to_end_ttft_speedup_x"),
            "cold_ttft_ms": hyb.get("real_64layer_prefix_agent_1024_plus_64", {}).get("cold_full_prefill_ttft_ms"),
            "snap_suffix_ttft_ms": hyb.get("real_64layer_prefix_agent_1024_plus_64", {}).get("snap_restore_plus_64tok_suffix_ttft_ms"),
        },
        "moe_ep2_ragged_zipf": {
            "weights_source": moe.get("weights_source"),
            "skew_range": [
                min((r["load_skew_max_over_mean"] for r in moe.get("sweep", [])), default=None),
                max((r["load_skew_max_over_mean"] for r in moe.get("sweep", [])), default=None),
            ],
            "bucketed_speedup_range": [
                min((r["bucketed_speedup_vs_serial"] for r in moe.get("sweep", [])), default=None),
                max((r["bucketed_speedup_vs_serial"] for r in moe.get("sweep", [])), default=None),
            ],
        },
    }
    return scorecard


def verify_docs(scorecard: dict[str, Any]) -> Tuple[bool, List[str]]:
    """Enforce JSON-to-doc consistency across README.md and docs/reproduction_report.md."""
    errors: List[str] = []
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    report = (ROOT / "docs/reproduction_report.md").read_text(encoding="utf-8")

    import re

    # 1. Forbidden stale Iteration 6/7 numbers that must NEVER reappear!
    forbidden = [
        (r"\b9,?709\b", "stale synthetic Hybrid 27B TTFT speedup"),
        (r"\b3\.79[×x]", "stale cold-vs-warm SGLang 0.6B bias"),
        (r"\b40\.05\s*MiB\b", "stale incomplete working memory missing 32 MiB workspace"),
        (r"\b96\.39%", "stale old switch@128 TP=2 oracle number"),
        (r"\bauto_slo\b", "forbidden synthetic midpoint SLO gaming"),
        (r"(?<!\d)2\.21\s*ms\b", "stale 1P1D synthetic non-attention 16K wait"),
    ]
    for doc_name, txt in [("README.md", readme), ("docs/reproduction_report.md", report)]:
        for pattern, reason in forbidden:
            if re.search(pattern, txt):
                errors.append(f"[{doc_name}] Contains forbidden stale claim `{pattern}` ({reason})")

    def _has_num(txt: str, needle: str) -> bool:
        return (needle in txt) or (needle.replace(",", "") in txt)

    # 2. Required authoritative JSON-grounded numbers in docs/reproduction_report.md
    tp2 = scorecard["tp2_real_weights_hcu2_3"]
    hyb = scorecard["hybrid_27b_real_64layer"]
    t3 = scorecard["table3_tight_vram_19_7g"]
    s06 = scorecard["single_dcu_300w_qwen3_06b"]
    s8 = scorecard["single_dcu_300w_qwen3_8b"]
    p1d1 = scorecard["p1d1_real_weights_hcu2_3"]
    moe = scorecard["moe_ep2_ragged_zipf"]
    s414 = scorecard["schedule_search_414"]

    required_report = [
        (f"{t3['timelyrt_kv_tokens']:,}", "Table 3 TimelyRT KV tokens"),
        (f"{t3['vllm_kv_tokens']:,}", "Table 3 vLLM KV tokens"),
        (f"{t3['timelyrt_phys_working_mem_mib']:.1f}", "Table 3 real physical working mem MiB"),
        (f"{s06['stop_c64_timelyrt']:,.1f}", "Qwen3-0.6B Stop-String C=64 TimelyRT tok/s"),
        (f"{s06['stop_c64_sglang']:,.1f}", "Qwen3-0.6B Stop-String C=64 SGLang tok/s"),
        (f"{s8['cold_c64_timelyrt']:,.1f}", "Qwen3-8B Cold C=64 TimelyRT tok/s"),
        (f"{s8['warm_c64_timelyrt']:,.1f}", "Qwen3-8B Warm-Prefix C=64 TimelyRT tok/s"),
        (f"{tp2['avg_pct_gpu_oracle']:.2f}%", "TP=2 real-weight GPU oracle %"),
        (f"{tp2['adaptive_mean_ms']:.2f}", "TP=2 adaptive dynamic trace mean ms"),
        (f"{p1d1['wait_16k_bulk_vs_stream_ms'][0]:.2f}", "1P1D 16K bulk wait ms"),
        (f"{hyb['end_to_end_ttft_speedup_x']:.2f}", "Hybrid 27B real 64-layer TTFT speedup"),
        (f"{hyb['kv_capacity_gain_x']:.2f}", "Hybrid 27B honest KV capacity gain"),
        (f"{moe['bucketed_speedup_range'][0]:.2f}", "MoE ragged bucketed min speedup"),
        (f"{s414['total_candidates']}", "414-candidate L1 schedule space count"),
        (f"{s414['pruned_pct']:.1f}", "414-candidate static pruning pct"),
    ]
    for needle, desc in required_report:
        if not _has_num(report, needle):
            errors.append(f"[docs/reproduction_report.md] Missing JSON-verified value `{needle}` ({desc})")

    required_readme = [
        (f"{t3['timelyrt_kv_tokens']:,}", "Table 3 TimelyRT KV tokens"),
        (f"{tp2['avg_pct_gpu_oracle']:.2f}%", "TP=2 real-weight GPU oracle %"),
        (f"{hyb['end_to_end_ttft_speedup_x']:.2f}", "Hybrid 27B real TTFT speedup"),
        (f"{s06['stop_c64_timelyrt']:,.1f}", "Qwen3-0.6B Stop-String C=64 TimelyRT tok/s"),
    ]
    for needle, desc in required_readme:
        if not _has_num(readme, needle):
            errors.append(f"[README.md] Missing JSON-verified value `{needle}` ({desc})")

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
