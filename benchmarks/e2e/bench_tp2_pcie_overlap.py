#!/usr/bin/env python3
"""Compiler-Generated Real-Weight TP=2 Adaptive Overlap Benchmark on 2x K500SM (Audit #4 & #5).

Drives the pure-library `.so` compiled by `timelyc` (`emit_tp2_engine_cpp`, ZERO hardcoded main!):
  1. Verifies 100% greedy token parity between NB=1 and staggered single-comm-stream NB=2.
  2. Sweeps real-weight Qwen3-8B TP=2 (8.788 GiB/rank) across M=8..2048 tokens with
     staggered CU-masked NB=2 vs unpartitioned NB=2 vs NB=1.
  3. Runs TRUE sync-free GPU-event dynamic switching trace (ZERO hipStreamSynchronize between steps!)
     reporting exact switch bubble (µs) and fixed pre-declared SLOs.
  4. Runs FAIR end-to-end 256-in / 128-out batch throughput at C=1, 8, 32, 64 on HCU 2 + HCU 3
     directly comparable against `sglang_tp2_baseline_8b.json`!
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
MODEL_8B = "/models/Qwen3-8B"


def make_unique_prompts(n: int, prompt_len: int, salt: int) -> list[list[int]]:
    out = []
    for i in range(n):
        uid = salt * 1000 + i
        out.append([1000 + ((uid * 17 + j * 31) % 30000) for j in range(prompt_len)])
    return out


def main() -> None:
    print("=== Compiling Pure-Library Real-Weight TP=2 Engine via TimelyRT Compiler (timelyc) ===")
    out_dir = ROOT / "generated/tp2_qwen3_8b"
    comp = compile_specs(
        [
            SPECS / "models/qwen3_dense.py",
            SPECS / "flows/tp_overlap.py",
            SPECS / "hardware/k500sm_2x_pcie.py",
        ],
        module_name="qwen3_8b_tp2",
        out_dir=out_dir,
        targets=("cpp",),
        kernel_targets=("hip",),
        build_native=True,
    )
    if not comp.ok:
        raise RuntimeError(f"timelyc TP=2 compile failed: {comp.errors}")

    lib_so = comp.built_artifacts["lib_so"]
    plan = comp.summary["schedule_plan"]
    print(f"[Compiler Plan] spec_loc={comp.spec_loc}, host_loc={comp.generated_host_loc}, "
          f"build={comp.native_build_ms/1000:.2f}s, NB=1->2 @ switch={plan['nb_switch_tokens']}, "
          f"comm_cu_frac={plan['comm_cu_fraction']}")

    lib = ctypes.CDLL(lib_so)
    lib.timely_tp2_create.restype = ctypes.c_void_p
    lib.timely_tp2_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.timely_tp2_destroy.argtypes = [ctypes.c_void_p]
    lib.timely_tp2_weights_gib.restype = ctypes.c_double
    lib.timely_tp2_weights_gib.argtypes = [ctypes.c_void_p]
    lib.timely_tp2_generate_greedy.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32)
    ]
    lib.timely_tp2_bench_step.restype = ctypes.c_double
    lib.timely_tp2_bench_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.timely_tp2_run_syncfree_trace.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.timely_tp2_generate_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
    ]

    print("\n=== Loading Sharded Real Qwen3-8B Weights on HCU 2 + HCU 3 ===")
    h = lib.timely_tp2_create(MODEL_8B.encode("utf-8"), 2, 3)
    w_gib = round(float(lib.timely_tp2_weights_gib(h)), 3)

    # 1. Greedy Parity Check: NB=1 vs Staggered NB=2
    prompt = [3146, 705, 553, 825, 25, 220, 16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11,
              220, 20, 11, 220, 21, 11, 220, 22, 11, 220, 23, 11, 220, 24, 11, 220, 16, 15, 11]
    c_p = (ctypes.c_int32 * len(prompt))(*prompt)
    out1, out2 = (ctypes.c_int32 * 16)(), (ctypes.c_int32 * 16)()
    lib.timely_tp2_generate_greedy(h, c_p, len(prompt), 16, 0, out1)
    lib.timely_tp2_generate_greedy(h, c_p, len(prompt), 16, 1, out2)
    g1, g2 = list(out1), list(out2)
    parity_ok = (g1 == g2)
    print(f"[Parity] NB=1 == Staggered NB=2: {parity_ok} | tokens={g1}")
    assert parity_ok, f"TP=2 NB=1 vs NB=2 parity mismatch: {g1} vs {g2}"

    # 2. Real-Weight Token Sweep (M=8..2048)
    sweep = []
    oracle_ratios = []
    sw = int(plan["nb_switch_tokens"])
    for M in (8, 32, 64, 128, 256, 512, 1024, 2048):
        iters = 6 if M <= 256 else 4
        nb1 = round(float(lib.timely_tp2_bench_step(h, M, 0, iters)), 2)
        nb2_u = round(float(lib.timely_tp2_bench_step(h, M, 1, iters)), 2)
        nb2_p = round(float(lib.timely_tp2_bench_step(h, M, 2, iters)), 2)
        sp_u = round(nb1 / nb2_u, 4)
        sp_p = round(nb1 / nb2_p, 4)
        sweep.append({
            "tokens": M, "nb1_ms": nb1, "nb2_unpart_ms": nb2_u, "nb2_part_ms": nb2_p,
            "speedup_unpart": sp_u, "speedup_part": sp_p,
        })
        chosen = nb2_p if M >= sw else nb1
        oracle = min(nb1, nb2_p)
        oracle_ratios.append(oracle / chosen)
        print(f"  toks={M:4d}: NB1={nb1:6.2f}ms | NB2_unpart={nb2_u:6.2f}ms ({sp_u:.3f}x) | NB2_CUpart={nb2_p:6.2f}ms ({sp_p:.3f}x)")

    avg_oracle = round(sum(oracle_ratios) / len(oracle_ratios) * 100.0, 2)
    print(f"\n[Compiler vs Real-Weight GPU Oracle] switch@{sw} -> {avg_oracle:.2f}% mean GPU oracle!")

    # 3. TRUE Sync-Free GPU-Event Dynamic Arrival Trace (ZERO host sync between steps!)
    trace = [32, 64, 32, 64, 512, 1024, 2048, 1024, 32, 64, 512, 2048, 32, 64, 1024, 32]
    c_tr = (ctypes.c_int32 * len(trace))(*trace)
    live_trace = {}
    for pname, pid in (("static_nb1", 0), ("static_nb2_part", 1), ("timelyrt_adaptive", 2)):
        c_ms = (ctypes.c_double * len(trace))()
        c_bub = ctypes.c_double(0.0)
        lib.timely_tp2_run_syncfree_trace(h, c_tr, len(trace), pid, c_ms, ctypes.byref(c_bub))
        lats = [float(c_ms[i]) for i in range(len(trace))]
        val = [lats[i] for i in range(len(trace)) if trace[i] < 256]
        bst = [lats[i] for i in range(len(trace)) if trace[i] >= 256]
        sl = sorted(lats)
        live_trace[pname] = {
            "mean_ms": round(sum(lats) / len(lats), 2),
            "valley_ms": round(sum(val) / len(val), 2),
            "burst_ms": round(sum(bst) / len(bst), 2),
            "p95_ms": round(sl[min(len(sl) - 1, int(len(sl) * 0.95))], 2),
            "avg_switch_bubble_us": round(float(c_bub.value), 2),
            "slo_150ms_pct": round(100.0 * sum(1 for x in lats if x <= 150.0) / len(lats), 1),
            "slo_250ms_pct": round(100.0 * sum(1 for x in lats if x <= 250.0) / len(lats), 1),
            "slo_400ms_pct": round(100.0 * sum(1 for x in lats if x <= 400.0) / len(lats), 1),
        }
    print("[Sync-Free GPU Dynamic Trace]", json.dumps(live_trace, indent=2))

    # 4. Fair End-to-End Batch Benchmark (256-in / 128-out, identical to SGLang TP=2!)
    e2e_cold = {}
    for idx, C in enumerate((1, 8, 32, 64)):
        prompts = make_unique_prompts(C, 256, salt=700 + idx)
        flat, offs = [], [0]
        for p in prompts:
            flat.extend(p)
            offs.append(len(flat))
        c_flat = (ctypes.c_int32 * len(flat))(*flat)
        c_offs = (ctypes.c_int32 * len(offs))(*offs)
        c_out = (ctypes.c_int32 * (C * 128))()
        c_tot = ctypes.c_double(0.0)
        lib.timely_tp2_generate_batch(h, c_flat, c_offs, C, 128, c_out, ctypes.byref(c_tot))
        tot_ms = float(c_tot.value)
        tput = (C * 128) / (tot_ms / 1000.0)
        e2e_cold[str(C)] = {
            "total_ms": round(tot_ms, 2),
            "output_tokens": C * 128,
            "output_tput_tok_s": round(tput, 1),
        }
        print(f"[TimelyRT TP=2 E2E 256in/128out] C={C:2d}: {tput:7.1f} tok/s ({tot_ms:.1f} ms)")

    lib.timely_tp2_destroy(h)

    res = {
        "build_summary": comp.summary,
        "compiler_plan": {
            "nb_small": plan["nb_small"],
            "nb_large": plan["nb_large"],
            "nb_switch_tokens": sw,
            "comp_cus": 120 - max(8, min(40, int(round(120 * plan["comm_cu_fraction"])))),
            "comm_cus": max(8, min(40, int(round(120 * plan["comm_cu_fraction"])))),
            "avg_pct_gpu_oracle": avg_oracle,
        },
        "hw_sweep_2x_k500sm_pcie": {
            "model": "Qwen3-8B_TP2_real_weights",
            "gpus": "node11-cf HCU 2 + HCU 3 (100W symmetric)",
            "weights_gib_per_rank": w_gib,
            "parity_nb1_vs_nb2_exact": parity_ok,
            "greedy_tokens": g1,
            "sweep": sweep,
            "live_syncfree_dynamic_trace": live_trace,
        },
        "e2e_cold_unique_256in_128out": e2e_cold,
    }
    out_json = ROOT / "logs/results/tp2_pcie_overlap_k500sm.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
