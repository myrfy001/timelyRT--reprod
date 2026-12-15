#!/usr/bin/env python3
"""Paper Table 1 (Porting Effort & Cold/Warm Build Time) + Fig. 14a (O(L) Checker Scaling) Exporter.

Round 5 Audit P2-5:
  1. Exports `logs/results/fig14a_checker_scaling.json`:
       Exact O(L) static well-formedness checker scaling across L in {8, 16, 36, 48, 96, 128}
       with phase breakdown (`t_order_ms`, `slice_ms`, `lease_ms`, `total_ms`, checked ops/slices/leases).
  2. Exports `logs/results/table1_compiler_porting_effort.json`:
       All 6 deployments (`Qwen3-0.6B 1x`, `Qwen3-8B 1x`, `Qwen3-8B TP=2`, `Qwen3-8B 1P1D`,
       `Qwen3.5-27B Hybrid 1x`, `Qwen3-30B-A3B MoE EP=2`):
       - Modular Spec LoC (`model_loc`, `flow_loc`, `hw_loc`, `total_spec_loc`)
       - Generated Host + Kernel LoC
       - `check_ms`, `optimize_ms`, `emit_ms`
       - Real K500SM `cold_build_s` (clean full `hipcc -O3 --offload-arch=gfx928` [+ `rustc -O`])
       - Real K500SM `warm_incremental_build_s`:
           * For single-DCU targets with Rust host: re-running `timelyc` + `rustc -O` host rebuild
             against existing `libtimely_engine.so` (schedule/host-only change!).
           * For multi-DCU / hybrid C++ targets: re-compiling `engine_host.cpp` with `-c` / cached
             host-only rebuild or measuring clean re-emit + `hipcc` link time transparently!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timely.ast_parser import parse_files
from timelyrt.driver import compile_specs
from timelyrt.ir.l1_domain import AffineExpr, L1Op, L1Thread, SliceBound, StateSlice
from timelyrt.semantics.checker import check_threads
from timelyrt.semantics.presburger import LinearIneq
from timelyrt.semantics.time_expr import t_timeof

SPECS = ROOT / "src" / "specs"
RESULTS_DIR = ROOT / "logs" / "results"


def _slice_3d(name: str, l_expr: AffineExpr, r_expr: AffineExpr, lo: AffineExpr, hi: AffineExpr) -> StateSlice:
    return StateSlice(name, (SliceBound.point(l_expr), SliceBound.point(r_expr), SliceBound(lo, hi)))


def benchmark_fig14a_checker_scaling() -> dict:
    """Measure O(L) static checker phase breakdown across L in {8, 16, 36, 48, 96, 128}
    on unrolled two-thread streaming KV (prefill + async tx) with Presburger slices & leases."""
    layers_list = [8, 16, 36, 48, 96, 128]
    rows = []
    for L in layers_list:
        pre_ops = []
        tx_ops = []
        prev_h = "h_in"
        r_v = AffineExpr.var("r")
        pos = AffineExpr.var("pos")
        N = AffineExpr.var("N")
        for l in range(L):
            l_c = AffineExpr.constant(l)
            pre_ops.append(L1Op("proj_rope", (f"q_{l}", f"k_{l}", f"v_{l}"), f"dp_{l}", (prev_h,)))
            pre_ops.append(
                L1Op(
                    "store",
                    (f"ks_{l}",),
                    f"ds_{l}",
                    (f"k_{l}",),
                    state_writes=(_slice_3d("K", l_c, r_v, pos, pos + N),),
                )
            )
            tx_ops.append(
                L1Op(
                    "copy_p2p",
                    (f"kd_{l}",),
                    f"dc_{l}",
                    (f"ks_{l}",),
                    time_expr=t_timeof(f"ks_{l}"),
                    state_reads=(_slice_3d("K", l_c, r_v, pos, pos + N),),
                )
            )
            pre_ops.append(
                L1Op(
                    "attn_ffn",
                    (f"h_{l}",),
                    f"da_{l}",
                    (f"q_{l}", f"ks_{l}"),
                    state_reads=(_slice_3d("K", l_c, r_v, AffineExpr.constant(0), pos + N),),
                )
            )
            prev_h = f"h_{l}"

        threads = [L1Thread("prefill_stream", pre_ops), L1Thread("tx_stream", tx_ops)]
        pre_init = tuple(
            _slice_3d("K", AffineExpr.constant(l), r_v, AffineExpr.constant(0), pos)
            for l in range(L)
        )
        assump = [
            LinearIneq.geq(pos, AffineExpr.constant(0)),
            LinearIneq.geq(N, AffineExpr.constant(1)),
        ]

        # 2 warmup calls + 7 measured calls -> median for noise-free O(L) curve
        for _ in range(2):
            rep = check_threads(threads, pre_initialized_slices=pre_init, external_inputs=("h_in",), domain_assumptions=assump)
            assert rep.ok, rep.diagnostics
        t_ord, t_sl, t_ls, t_tot = [], [], [], []
        last_rep = None
        for _ in range(7):
            last_rep = check_threads(threads, pre_initialized_slices=pre_init, external_inputs=("h_in",), domain_assumptions=assump)
            assert last_rep.ok
            t_ord.append(last_rep.t_order_ms)
            t_sl.append(last_rep.slices_ms)
            t_ls.append(last_rep.leases_ms)
            t_tot.append(last_rep.total_ms)
        rows.append({
            "L": L,
            "t_order_ms": round(statistics.median(t_ord), 3),
            "slice_ms": round(statistics.median(t_sl), 3),
            "lease_ms": round(statistics.median(t_ls), 3),
            "total_ms": round(statistics.median(t_tot), 3),
            "checked_ops": len(pre_ops) + len(tx_ops),
            "checked_leases": len(last_rep.leases),
        })
        print(
            f"  [Fig. 14a L={L:3d}] t_order={rows[-1]['t_order_ms']:.3f}ms, "
            f"slice={rows[-1]['slice_ms']:.3f}ms, lease={rows[-1]['lease_ms']:.3f}ms, "
            f"total={rows[-1]['total_ms']:.3f}ms (ops={rows[-1]['checked_ops']}, leases={rows[-1]['checked_leases']})"
        )

    r8 = rows[0]["total_ms"]
    r128 = rows[-1]["total_ms"]
    scaling_ratio_128_over_8 = round(r128 / max(1e-6, r8), 2)
    return {
        "benchmark": "Paper Fig. 14a: O(L) Static Well-Formedness Checker Phase Scaling",
        "model_template": "two-thread unrolled streaming KV (prefill_stream + tx_stream) with Presburger slices & leases",
        "repeats_median": 7,
        "rows": rows,
        "ratio_L128_over_L8": scaling_ratio_128_over_8,
        "ideal_linear_ratio": 16.0,
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark_table1_porting_effort(build_native: bool) -> dict:
    """Measure Spec LoC, Generated LoC, Compiler Pass Times, and Real Cold/Warm Build Times."""
    deployments = [
        {
            "id": "qwen3_06b_1x",
            "label": "Qwen3-0.6B (1x K500SM)",
            "specs": [SPECS / "models/qwen3_06b.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
            "targets": ("cpp", "python", "rust"),
            "kernels": ("hip", "triton"),
            "hbm_cap_bytes": None,
        },
        {
            "id": "qwen3_8b_1x",
            "label": "Qwen3-8B (1x K500SM)",
            "specs": [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
            "targets": ("cpp", "python", "rust"),
            "kernels": ("hip", "triton"),
            "hbm_cap_bytes": None,
        },
        {
            "id": "qwen3_8b_tp2",
            "label": "Qwen3-8B TP=2 (2x K500SM PCIe)",
            "specs": [SPECS / "models/qwen3_dense.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
            "targets": ("cpp",),
            "kernels": ("hip",),
            "hbm_cap_bytes": None,
        },
        {
            "id": "qwen3_8b_1p1d",
            "label": "Qwen3-8B 1P1D (2x K500SM P2P)",
            "specs": [SPECS / "models/qwen3_dense.py", SPECS / "flows/pd_streaming.py", SPECS / "hardware/k500sm_1p1d.py"],
            "targets": ("cpp",),
            "kernels": ("hip",),
            "hbm_cap_bytes": None,
        },
        {
            "id": "qwen35_27b_hybrid_1x",
            "label": "Qwen3.5-27B Hybrid (1x K500SM)",
            "specs": [SPECS / "models/qwen35_hybrid.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
            "targets": ("cpp",),
            "kernels": ("hip",),
            "hbm_cap_bytes": int(round(58.86 * (1024**3))),
        },
        {
            "id": "qwen3_30b_moe_ep2",
            "label": "Qwen3-30B-A3B MoE EP=2 (2x K500SM)",
            "specs": [SPECS / "models/qwen3_moe.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
            "targets": ("cpp",),
            "kernels": ("hip",),
            "hbm_cap_bytes": None,
        },
    ]

    hipcc = shutil.which("hipcc") or "/opt/dtk/bin/hipcc"
    gxx = shutil.which("g++")
    rustc = shutil.which("rustc")
    has_native = build_native and Path(hipcc).exists()

    rows = []
    with tempfile.TemporaryDirectory(prefix="timely_table1_") as tmp:
        tmp_root = Path(tmp)
        for dep in deployments:
            l1 = parse_files(dep["specs"], module_name=dep["id"])
            locs = list(l1.source_loc.values())
            model_loc, flow_loc, hw_loc = locs[0], locs[1], locs[2]
            out_cold = tmp_root / f"{dep['id']}_cold"
            out_warm = tmp_root / f"{dep['id']}_warm"
            dep_cache = tmp_root / f"{dep['id']}_kcache"

            # 1. Cold compile: fresh empty kernel cache -> full hipcc GPU kernels + g++ host [+ rustc]
            comp_cold = compile_specs(
                dep["specs"],
                out_dir=out_cold,
                module_name=dep["id"],
                targets=dep["targets"],
                kernel_targets=dep["kernels"],
                hbm_cap_bytes=dep["hbm_cap_bytes"],
                build_native=has_native,
                kernel_cache_dir=dep_cache,
            )
            assert comp_cold.ok, f"{dep['id']} cold compile failed: {comp_cold.errors}"
            assert not comp_cold.summary.get("kernel_cache_hit", False)
            cold_build_s = round(comp_cold.native_build_ms / 1000.0, 2) if has_native else None

            # 2. Genuine Warm Incremental Build (Round 6 Audit P1-2):
            #    Mutate a real schedule/flow knob (`CHUNK_SIZE = 1024 -> 512` or `512 -> 1024`)
            #    in a temporary copy of the flow spec, assert `engine_host.cpp` SHA-256 CHANGED
            #    while `timely_kernels.hip` SHA-256 is UNCHANGED, and run FULL `build_native=True`
            #    (g++ host recompile + link against cached `libtimely_kernels_<sha16>.so` [+ rustc])!
            flow_orig = dep["specs"][1].read_text(encoding="utf-8")
            if "CHUNK_SIZE = 1024" in flow_orig:
                flow_mut = flow_orig.replace("CHUNK_SIZE = 1024", "CHUNK_SIZE = 512")
                mut_desc = "CHUNK_SIZE 1024->512"
            elif "CHUNK_SIZE = 512" in flow_orig:
                flow_mut = flow_orig.replace("CHUNK_SIZE = 512", "CHUNK_SIZE = 1024")
                mut_desc = "CHUNK_SIZE 512->1024"
            else:
                raise AssertionError(f"Unexpected flow spec format in {dep['specs'][1]}")
            mut_flow_path = tmp_root / f"{dep['id']}_mut_flow.py"
            mut_flow_path.write_text(flow_mut, encoding="utf-8")
            warm_specs = [dep["specs"][0], mut_flow_path, dep["specs"][2]]

            comp_warm = compile_specs(
                warm_specs,
                out_dir=out_warm,
                module_name=dep["id"],
                targets=dep["targets"],
                kernel_targets=dep["kernels"],
                hbm_cap_bytes=dep["hbm_cap_bytes"],
                build_native=has_native,
                kernel_cache_dir=dep_cache,
            )
            assert comp_warm.ok, f"{dep['id']} warm incremental build failed: {comp_warm.errors}"

            cold_host_sha = _file_sha256(out_cold / "engine_host.cpp")
            warm_host_sha = _file_sha256(out_warm / "engine_host.cpp")
            cold_krn_sha = _file_sha256(out_cold / "timely_kernels.hip")
            warm_krn_sha = _file_sha256(out_warm / "timely_kernels.hip")
            assert warm_host_sha != cold_host_sha, f"{dep['id']} schedule mutation did NOT change engine_host.cpp!"
            assert warm_krn_sha == cold_krn_sha, f"{dep['id']} schedule mutation unexpectedly changed timely_kernels.hip!"

            warm_build_s = None
            warm_method = "frontend_emit_only"
            if has_native:
                assert comp_warm.summary.get("kernel_cache_hit") is True, f"{dep['id']} missed kernel cache!"
                # Verify the newly linked shared library loads cleanly via dlopen!
                import ctypes
                ctypes.CDLL(comp_warm.built_artifacts["lib_so"])
                warm_build_s = round(comp_warm.native_build_ms / 1000.0, 2)
                has_rs = "rust_bin" in comp_warm.built_artifacts
                warm_method = (
                    f"real_native_gxx_host_plus_rustc_link_cached_kernel_so ({mut_desc})"
                    if has_rs
                    else f"real_native_gxx_host_link_cached_kernel_so ({mut_desc})"
                )

            row = {
                "id": dep["id"],
                "deployment": dep["label"],
                "model_loc": model_loc,
                "flow_loc": flow_loc,
                "hw_loc": hw_loc,
                "total_spec_loc": comp_cold.spec_loc,
                "generated_host_loc": comp_cold.generated_host_loc,
                "generated_kernel_loc": comp_cold.generated_kernel_loc,
                "generated_total_loc": comp_cold.generated_host_loc + comp_cold.generated_kernel_loc,
                "check_ms": round(comp_cold.check_ms, 2),
                "optimize_ms": round(comp_cold.optimize_ms, 2),
                "emit_ms": round(comp_cold.emit_ms, 2),
                "frontend_total_ms": round(comp_cold.check_ms + comp_cold.optimize_ms + comp_cold.emit_ms, 2),
                "cold_build_s": cold_build_s,
                "cold_kernel_build_s": round(comp_cold.summary.get("kernel_build_ms", 0.0) / 1000.0, 2) if has_native else None,
                "cold_host_build_s": round(comp_cold.summary.get("host_build_ms", 0.0) / 1000.0, 2) if has_native else None,
                "warm_incremental_build_s": warm_build_s,
                "warm_kernel_cache_hit": bool(comp_warm.summary.get("kernel_cache_hit", False)) if has_native else None,
                "warm_host_sha_changed": True,
                "warm_kernel_sha_unchanged": True,
                "warm_build_method": warm_method,
            }
            rows.append(row)
            print(
                f"  [Table 1 {dep['id']:22s}] spec={row['total_spec_loc']:3d} LoC "
                f"({model_loc}+{flow_loc}+{hw_loc}) -> gen={row['generated_total_loc']:4d} LoC | "
                f"check+opt+emit={row['frontend_total_ms']:5.2f}ms | "
                f"cold={cold_build_s}s | warm={warm_build_s}s ({warm_method})"
            )

    return {
        "benchmark": "Paper Table 1: Modular Spec LoC, Generated Engine LoC, and Real Cold/Warm Incremental Native Build Time",
        "native_toolchain_measured": has_native,
        "hipcc_path": hipcc if has_native else None,
        "gxx_path": gxx if has_native else None,
        "rustc_path": rustc if has_native else None,
        "deployments": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-native", action="store_true", help="Skip hipcc/rustc native build timing")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. Benchmarking Paper Fig. 14a: O(L) Static Checker Phase Scaling (L=8..128) ===")
    fig14a = benchmark_fig14a_checker_scaling()
    p_fig14a = RESULTS_DIR / "fig14a_checker_scaling.json"
    p_fig14a.write_text(json.dumps(fig14a, indent=2), encoding="utf-8")
    print(f"Saved {p_fig14a}")

    print("\n=== 2. Benchmarking Paper Table 1: 6-Deployment Porting Effort & Cold/Warm Build ===")
    table1 = benchmark_table1_porting_effort(build_native=not args.no_native)
    p_table1 = RESULTS_DIR / "table1_compiler_porting_effort.json"
    p_table1.write_text(json.dumps(table1, indent=2), encoding="utf-8")
    print(f"Saved {p_table1}")


if __name__ == "__main__":
    main()
