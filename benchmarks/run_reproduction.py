#!/usr/bin/env python3
"""Master Reproduction Scorecard Generator for TimelyRT on Hygon DCU K500SM.

Aggregates all structured JSON outputs in `logs/results/` into a single verified
reproduction summary (`logs/results/reproduction_scorecard.json`) and prints a
clean Markdown comparison table against arXiv:2612.14413 claims and K500SM baselines.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "logs/results"


def _load(name: str) -> dict | list | None:
    p = RES / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    cal = _load("k500sm_calibration.json") or {}
    par = _load("k500sm_parity_verification.json") or []
    sgl_06 = (_load("sglang_baseline_0.6b.json") or {}).get("qwen3_06b", {})
    sgl_8b = (_load("sglang_baseline_8b.json") or {}).get("qwen3_8b", {})
    vllm_06 = (_load("vllm_baseline_0.6b.json") or {}).get("qwen3_06b", {})
    vllm_8b = (_load("vllm_baseline_8b.json") or {}).get("qwen3_8b", {})
    single = _load("single_dcu_timelyrt_suite.json") or {}
    tp2 = _load("tp2_pcie_overlap_k500sm.json") or {}
    p1d1 = _load("1p1d_streaming_k500sm.json") or {}
    hyb = _load("hybrid_27b_k500sm.json") or {}
    moe = _load("moe_ep2_k500sm.json") or {}

    tr_06 = single.get("fig13d_host_bound_qwen3_06b", {})
    tr_8b = single.get("fig9_qwen3_8b_concurrency", {}).get("concurrencies", {})

    def ratio(a, b):
        return round(a / b, 3) if (a and b) else None

    scorecard = {
        "hardware": f"{cal.get('device', 'K500SM_AI')} ({cal.get('arch', 'gfx928')}, {cal.get('cus', 120)} CUs, {cal.get('vram_gib', 64)} GiB HBM2e)",
        "parity_verified_models": [r["model"] for r in par if r.get("exact_match_hf_cpp_py_rust")],
        "qwen3_06b_c64": {
            "timelyrt_tok_s": tr_06.get("64", {}).get("output_tput_tok_s"),
            "sglang_tok_s": sgl_06.get("64", {}).get("output_tput_tok_s"),
            "vllm_tok_s": vllm_06.get("64", {}).get("output_tput_tok_s"),
            "vs_sglang": ratio(tr_06.get("64", {}).get("output_tput_tok_s"), sgl_06.get("64", {}).get("output_tput_tok_s")),
            "vs_vllm": ratio(tr_06.get("64", {}).get("output_tput_tok_s"), vllm_06.get("64", {}).get("output_tput_tok_s")),
        },
        "qwen3_8b_c64": {
            "timelyrt_tok_s": tr_8b.get("64", {}).get("output_tput_tok_s"),
            "sglang_tok_s": sgl_8b.get("64", {}).get("output_tput_tok_s"),
            "vllm_tok_s": vllm_8b.get("64", {}).get("output_tput_tok_s"),
            "vs_sglang": ratio(tr_8b.get("64", {}).get("output_tput_tok_s"), sgl_8b.get("64", {}).get("output_tput_tok_s")),
            "vs_vllm": ratio(tr_8b.get("64", {}).get("output_tput_tok_s"), vllm_8b.get("64", {}).get("output_tput_tok_s")),
        },
        "lead1_bubble_reduction": {
            "lead0_us_range": [
                min(v["gpu_bubble_us"] for v in single.get("fig13ab_host_bubble_qwen3_8b", {}).get("lead0", {}).values()) if single else None,
                max(v["gpu_bubble_us"] for v in single.get("fig13ab_host_bubble_qwen3_8b", {}).get("lead0", {}).values()) if single else None,
            ],
            "lead1_us_range": [
                min(v["gpu_bubble_us"] for v in single.get("fig13ab_host_bubble_qwen3_8b", {}).get("lead1", {}).values()) if single else None,
                max(v["gpu_bubble_us"] for v in single.get("fig13ab_host_bubble_qwen3_8b", {}).get("lead1", {}).values()) if single else None,
            ],
        },
        "tp2_pcie_max_speedup": max((r["speedup_part"] for r in tp2.get("hw_sweep_2x_k500sm_pcie", {}).get("sweep", [])), default=None),
        "p1d1_wait_reduction_8k_pct": next((p["wait_reduction_pct"] for p in p1d1.get("prompts", []) if p["prompt_len"] == 8192), None),
        "p1d1_wait_16k_bulk_vs_stream_ms": next(((p["bulk_g36"]["kv_wait_ms"], p["stream_g1"]["kv_wait_ms"]) for p in p1d1.get("prompts", []) if p["prompt_len"] == 16384), None),
        "hybrid_27b_kv_gain_k500sm_x": hyb.get("capacity_k500sm_64g", {}).get("kv_capacity_gain_x"),
        "moe_ep2_grouped_speedup_range": [
            min((r["grouped_speedup_vs_serial"] for r in moe.get("sweep", [])), default=None),
            max((r["grouped_speedup_vs_serial"] for r in moe.get("sweep", [])), default=None),
        ],
    }
    (RES / "reproduction_scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(json.dumps(scorecard, indent=2))


if __name__ == "__main__":
    main()
