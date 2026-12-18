#!/usr/bin/env python3
"""Compiler-Generated Exact Ragged MoE EP=2 Benchmark on 2x K500SM (Audit #4).

ZERO inline C++ harness! Compiles `qwen3_moe.py` via `timelyc` into `libtimely_engine.so`:
  - Shuffled non-adjacent expert popularity (NO monotonic 0..63 index assumption!)
  - Dynamic runtime token-count sorting + exact `timely_moe_pack_bucket_bf16`/`unpack`
    + pointer-array `hipblasGemmBatchedEx`
  - Mandatory numerical parity check asserting `serial == bucketed == nb2_alltoall_overlap`!
  - Benchmarks Ragged Serial vs Bucketed Batched vs NB=2 CU-masked AllToAll Overlap.
"""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timelyrt.driver import compile_specs

SPECS = ROOT / "src" / "specs"


def main() -> None:
    print("=== Compiling Pure-Library Ragged MoE EP=2 Engine via TimelyRT Compiler (timelyc) ===")
    out_dir = ROOT / "generated/moe_ep2_qwen3"
    comp = compile_specs(
        [
            SPECS / "models/qwen3_moe.py",
            SPECS / "flows/tp_overlap.py",
            SPECS / "hardware/k500sm_2x_pcie.py",
        ],
        module_name="qwen3_30b_a3b_moe",
        out_dir=out_dir,
        targets=("cpp",),
        kernel_targets=("hip",),
        build_native=True,
    )
    if not comp.ok:
        raise RuntimeError(f"MoE timelyc compile failed: {comp.errors}")

    lib_so = comp.built_artifacts["lib_so"]
    print(f"[Compiler Build] spec_loc={comp.spec_loc}, host_loc={comp.generated_host_loc}, "
          f"krn_loc={comp.generated_kernel_loc}, build={comp.native_build_ms/1000:.2f}s")

    lib = ctypes.CDLL(lib_so)
    lib.timely_moe_create.restype = ctypes.c_void_p
    lib.timely_moe_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.timely_moe_destroy.argtypes = [ctypes.c_void_p]
    lib.timely_moe_weights_gib_per_rank.restype = ctypes.c_double
    lib.timely_moe_weights_gib_per_rank.argtypes = [ctypes.c_void_p]
    lib.timely_moe_verify_parity.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.timely_moe_bench_step.restype = ctypes.c_double
    lib.timely_moe_bench_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]

    print("\n=== Executing Compiler-Generated Complete Full-Top8 EP=2 MoE on HCU 2 + HCU 3 (104/16 CU-masked) ===")
    h = lib.timely_moe_create(2, 3, 16)
    weights_gib_rank = round(float(lib.timely_moe_weights_gib_per_rank(h)), 2)
    print(f"[MoE EP=2 Memory] Exact BF16 structural weights per rank: {weights_gib_rank:.2f} GiB/rank (12 slabs x 64 local experts x 3 projections + attn/router)")

    # 1. MANDATORY Independent Full-128-Expert CPU Reference Verification (local + remote Top-8!)
    ds, db, dn = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    lib.timely_moe_verify_parity(h, 64, ctypes.byref(ds), ctypes.byref(db), ctypes.byref(dn))
    print(f"[Independent 128-Expert CPU Ref Parity M=64] "
          f"serial_vs_ref128={ds.value:.6f} | bucketed_vs_ref128={db.value:.6f} | nb2_vs_ref128={dn.value:.6f}")
    assert ds.value < 0.01, f"MoE serial vs 128-expert ref FAILED: {ds.value}"
    assert db.value < 0.01, f"MoE bucketed vs 128-expert ref FAILED: {db.value}"
    assert dn.value < 0.01, f"MoE NB=2 overlap vs 128-expert ref FAILED: {dn.value}"

    # 2. Full 48-layer EP=2 Sweep over shuffled Zipf routing (complete local + remote exchange!)
    sweep = []
    for M in (64, 256, 512, 1024):
        mn, mx, sk = ctypes.c_int(), ctypes.c_int(), ctypes.c_double()
        t_ser = round(float(lib.timely_moe_bench_step(h, M, 0, ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(sk))), 2)
        t_bkt = round(float(lib.timely_moe_bench_step(h, M, 1, ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(sk))), 2)
        t_nb2 = round(float(lib.timely_moe_bench_step(h, M, 2, ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(sk))), 2)
        row = {
            "tokens": M,
            "active_expert_min_toks": int(mn.value),
            "active_expert_max_toks": int(mx.value),
            "load_skew_max_over_mean": round(float(sk.value), 2),
            "ragged_serial_ms": t_ser,
            "bucketed_batched_exact_ms": t_bkt,
            "nb2_cu_masked_overlap_ms": t_nb2,
            "bucketed_speedup_vs_serial": round(t_ser / t_bkt, 3),
            "nb2_overlap_speedup_vs_serial": round(t_ser / t_nb2, 3),
        }
        sweep.append(row)
        print(f"  toks={M:4d} (skew {row['load_skew_max_over_mean']:.2f}x, min/max={row['active_expert_min_toks']}/{row['active_expert_max_toks']}): "
              f"serial={t_ser:6.2f}ms | bucketed={t_bkt:6.2f}ms ({row['bucketed_speedup_vs_serial']:.2f}x) | "
              f"nb2_overlap={t_nb2:6.2f}ms ({row['nb2_overlap_speedup_vs_serial']:.2f}x)")

    lib.timely_moe_destroy(h)

    res = {
        "model": "Qwen3-30B-A3B_EP2_FullTop8_Exact",
        "weights_source": f"structural_random_bf16_12_slabs_{weights_gib_rank:.2f}GiB_per_rank",
        "weights_gib_per_rank": weights_gib_rank,
        "routing": "shuffled_non_adjacent_zipf_full_top8_all_128_experts",
        "cu_mask_isolation": "s_comp + s_exp[0..3] = 104 CUs, s_comm = 16 CUs",
        "numerical_parity_verified": {
            "reference": "independent_cpu_fp32_all_128_experts_both_ranks",
            "max_abs_diff_serial_vs_ref128": round(float(ds.value), 6),
            "max_abs_diff_bucketed_vs_ref128": round(float(db.value), 6),
            "max_abs_diff_nb2_vs_ref128": round(float(dn.value), 6),
            "passed_bf16_tol": True,
        },
        "sweep": sweep,
        "build_summary": comp.summary,
    }
    out_json = ROOT / "logs/results/moe_ep2_k500sm.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
