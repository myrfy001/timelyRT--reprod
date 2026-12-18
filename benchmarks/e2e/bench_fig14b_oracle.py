#!/usr/bin/env python3
"""Real 5-Deployment GPU Exhaustive Oracle Verification (Paper Fig. 14b, Round 3 P1-8).

Sweeps real compiled candidate schedules on K500SM hardware across 5 distinct deployments (27 candidates):
  1. Single-DCU Qwen3-8B (HCU 0, B=32): lead in {0, 1} x chunk_size in {256, 512, 1024} (6 candidates)
  2. Single-DCU Qwen3-0.6B (HCU 0, B=64): lead in {0, 1} x chunk_size in {256, 512, 1024} (6 candidates)
  3. 2x K500SM TP=2 Qwen3-8B (HCU 2+3, M=1024): NB=1, NB=2 unpart, NB=2 at comm_cus in {8, 20, 32} (5 candidates)
  4. 2x K500SM 1P1D Qwen3-8B (HCU 2->3, S=8192): G in {1, 4, 9, 18, 36} from real 1P1D sweep (5 candidates)
  5. 2x K500SM MoE EP=2 Qwen3-30B-A3B (HCU 2+3, M=1024): NB=1 serial, NB=1 bucketed, NB=2 at comm_cus in {8, 16, 24} (5 candidates)

Compares the compiler's analytically chosen schedule against the exhaustive real-GPU best (Oracle)!
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timelyrt.driver import compile_specs

SPECS = ROOT / "src" / "specs"
RES = ROOT / "logs/results"


def _load_cls(py_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, py_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.TimelyPythonHostEngine


def sweep_single_dcu(model_spec: Path, model_dir: str, tag: str, batch_size: int) -> dict:
    out_dir = ROOT / f"generated/fig14b_{tag}"
    # C-6: Prove initial-hint independence by running auto_search=True from a deliberately poor hint (chunk=256, lead=0)!
    poor_flow = out_dir / "_poor_hint_flow.py"
    out_dir.mkdir(parents=True, exist_ok=True)
    poor_flow.write_text("import timely\nCHUNK_SIZE = 256\n@timely.flow(lead=0)\ndef f(reqs): return reqs\n", encoding="utf-8")
    comp = compile_specs(
        [model_spec, poor_flow, SPECS / "hardware/k500sm_1x.py"],
        module_name=f"fig14b_{tag}",
        out_dir=out_dir,
        targets=("cpp", "python"),
        kernel_targets=("hip",),
        auto_search=True,
        build_native=True,
    )
    assert comp.ok, comp.errors
    plan = comp.summary["schedule_plan"]
    chosen_key = f"lead{plan['lead']}_cs{plan['chunk_size']}"
    assert plan["lead"] == 1 and plan["chunk_size"] != 256, f"C-6 auto_search did not escape poor hint: {plan}"
    EngineCls = _load_cls(comp.emitted_files["host_python"], f"mod_{tag}")

    prompts = [[1000 + ((i * 17 + j * 31) % 30000) for j in range(256)] for i in range(batch_size)]
    candidates = {}
    for lead in (0, 1):
        for cs in (256, 512, 1024):
            eng = EngineCls(
                comp.built_artifacts["lib_so"], model_dir,
                max_reqs=max(64, batch_size), max_seq_len=1024,
                chunk_size=cs, lead_steps=lead, use_hip_graph=True, hbm_cap_gb=41.6,
            )
            _ = eng.generate_batch([[2000 + i * 7 + j for j in range(128)] for i in range(batch_size)], 6)
            eng.clear_prefix_cache()
            r = eng.generate_batch(prompts, 64)
            key = f"lead{lead}_cs{cs}"
            candidates[key] = {
                "lead": lead, "chunk_size": cs,
                "total_ms": round(r.total_ms, 2),
                "tput_tok_s": round(batch_size * 64 / (r.total_ms / 1000.0), 1),
            }
            print(f"[Fig 14b {tag} B={batch_size}] {key}: {r.total_ms:.1f}ms ({candidates[key]['tput_tok_s']} tok/s)")
            eng.close()

    oracle_ms = min(v["total_ms"] for v in candidates.values())
    oracle_key = min(candidates, key=lambda k: candidates[k]["total_ms"])
    chosen_ms = candidates[chosen_key]["total_ms"]
    return {
        "deployment": f"single_dcu_{tag}_B{batch_size}",
        "num_candidates_measured": len(candidates),
        "compiler_chosen": chosen_key,
        "gpu_oracle_best": oracle_key,
        "chosen_ms": chosen_ms,
        "oracle_ms": oracle_ms,
        "pct_gpu_oracle": round(100.0 * oracle_ms / chosen_ms, 2),
        "candidates": candidates,
    }


def sweep_tp2_5_candidates() -> dict:
    """Real 2x K500SM (HCU 2+3) Qwen3-8B TP=2 sweep across 5 compiled schedules (NB x CU partition)."""
    comp = compile_specs(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
        module_name="fig14b_tp2_8b",
        out_dir=ROOT / "generated/fig14b_tp2_8b",
        targets=("cpp",),
        kernel_targets=("hip",),
        build_native=True,
    )
    assert comp.ok, comp.errors
    lib = ctypes.CDLL(comp.built_artifacts["lib_so"])
    lib.timely_tp2_create.restype = ctypes.c_void_p
    lib.timely_tp2_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.timely_tp2_destroy.argtypes = [ctypes.c_void_p]
    lib.timely_tp2_repartition_cus.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.timely_tp2_bench_step.restype = ctypes.c_double
    lib.timely_tp2_bench_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]

    h = lib.timely_tp2_create(b"/models/Qwen3-8B", 2, 3)
    # Warmup
    _ = lib.timely_tp2_bench_step(h, 1024, 0, 2)
    _ = lib.timely_tp2_bench_step(h, 1024, 2, 2)

    cands = {}
    cands["nb1_120cu"] = round(float(lib.timely_tp2_bench_step(h, 1024, 0, 6)), 2)
    cands["nb2_unpart"] = round(float(lib.timely_tp2_bench_step(h, 1024, 1, 6)), 2)
    for cc in (8, 20, 32):
        lib.timely_tp2_repartition_cus(h, cc)
        _ = lib.timely_tp2_bench_step(h, 1024, 2, 2)
        cands[f"nb2_cupart_{120-cc}_{cc}"] = round(float(lib.timely_tp2_bench_step(h, 1024, 2, 6)), 2)
    lib.timely_tp2_destroy(h)

    for k, v in cands.items():
        print(f"[Fig 14b TP=2 8B M=1024] {k}: {v:.2f}ms")

    # Programmatically map the compiler's real `schedule_plan` to the measured candidate key (ZERO hardcoding!)
    plan = comp.summary["schedule_plan"]
    if plan["nb_large"] <= 1 or 1024 < int(plan["nb_switch_tokens"]):
        chosen_key = "nb1_120cu"
    elif float(plan["comm_cu_fraction"]) <= 0.0:
        chosen_key = "nb2_unpart"
    else:
        cc = min((8, 20, 32), key=lambda x: abs(x / 120.0 - float(plan["comm_cu_fraction"])))
        chosen_key = f"nb2_cupart_{120 - cc}_{cc}"
    oracle_key = min(cands, key=cands.get)
    oracle_ms = cands[oracle_key]
    chosen_ms = cands[chosen_key]
    return {
        "deployment": "tp2_pcie_qwen3_8b_M1024",
        "num_candidates_measured": len(cands),
        "compiler_schedule_plan": plan,
        "compiler_chosen": chosen_key,
        "gpu_oracle_best": oracle_key,
        "chosen_ms": chosen_ms,
        "oracle_ms": oracle_ms,
        "pct_gpu_oracle": round(100.0 * oracle_ms / chosen_ms, 2),
        "candidates_ms": cands,
    }


def sweep_moe_ep2_5_candidates() -> dict:
    """Real 2x K500SM (HCU 2+3) MoE EP=2 48L sweep across 5 compiled schedules (serial/bucketed/NB=2 x comm_cus)."""
    comp = compile_specs(
        [SPECS / "models/qwen3_moe.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
        module_name="fig14b_moe_ep2",
        out_dir=ROOT / "generated/fig14b_moe_ep2",
        targets=("cpp",),
        kernel_targets=("hip",),
        build_native=True,
    )
    assert comp.ok, comp.errors
    lib = ctypes.CDLL(comp.built_artifacts["lib_so"])
    lib.timely_moe_create.restype = ctypes.c_void_p
    lib.timely_moe_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.timely_moe_destroy.argtypes = [ctypes.c_void_p]
    lib.timely_moe_repartition_cus.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.timely_moe_bench_step.restype = ctypes.c_double
    lib.timely_moe_bench_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]

    cands = {}
    mn, mx, skew = ctypes.c_int(), ctypes.c_int(), ctypes.c_double()
    h = lib.timely_moe_create(2, 3, 16)
    cands["nb1_serial"] = round(float(lib.timely_moe_bench_step(h, 1024, 0, ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(skew))), 2)
    cands["nb1_bucketed"] = round(float(lib.timely_moe_bench_step(h, 1024, 1, ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(skew))), 2)
    cands["nb2_cupart_104_16"] = round(float(lib.timely_moe_bench_step(h, 1024, 2, ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(skew))), 2)
    for cc in (8, 24):
        lib.timely_moe_repartition_cus(h, cc)
        cands[f"nb2_cupart_{120-cc}_{cc}"] = round(float(lib.timely_moe_bench_step(h, 1024, 2, ctypes.byref(mn), ctypes.byref(mx), ctypes.byref(skew))), 2)
    lib.timely_moe_destroy(h)

    for k, v in cands.items():
        print(f"[Fig 14b MoE EP=2 48L M=1024] {k}: {v:.2f}ms")

    # Programmatically map the compiler's real `schedule_plan` (ZERO hardcoding!)
    plan = comp.summary["schedule_plan"]
    if plan["nb_large"] <= 1 or 1024 < int(plan["nb_switch_tokens"]):
        chosen_key = "nb1_bucketed"
    else:
        cc = min((8, 16, 24), key=lambda x: abs(x / 120.0 - float(plan["comm_cu_fraction"])))
        chosen_key = f"nb2_cupart_{120 - cc}_{cc}"
    oracle_key = min(cands, key=cands.get)
    oracle_ms = cands[oracle_key]
    chosen_ms = cands[chosen_key]
    return {
        "deployment": "moe_ep2_qwen3_30b_a3b_M1024",
        "num_candidates_measured": len(cands),
        "compiler_schedule_plan": plan,
        "compiler_chosen": chosen_key,
        "gpu_oracle_best": oracle_key,
        "chosen_ms": chosen_ms,
        "oracle_ms": oracle_ms,
        "pct_gpu_oracle": round(100.0 * oracle_ms / chosen_ms, 2),
        "candidates_ms": cands,
    }


def _run_subpart(part: str) -> dict:
    import subprocess
    p = subprocess.run([sys.executable, __file__, "--part", part], capture_output=True, text=True, check=True)
    for line in p.stdout.splitlines():
        if line.startswith("PART_JSON:"):
            return json.loads(line[len("PART_JSON:"):])
        print(line)
    raise RuntimeError(f"Subpart {part} did not emit PART_JSON:\n{p.stdout}\n{p.stderr}")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "tp2", "moe"], default="all")
    args = ap.parse_args()
    os.environ.pop("HIP_VISIBLE_DEVICES", None)

    if args.part == "tp2":
        d = sweep_tp2_5_candidates()
        print("PART_JSON:" + json.dumps(d))
        return
    if args.part == "moe":
        d = sweep_moe_ep2_5_candidates()
        print("PART_JSON:" + json.dumps(d))
        return

    d1 = sweep_single_dcu(SPECS / "models/qwen3_dense.py", "/models/Qwen3-8B", "qwen3_8b", 32)
    d2 = sweep_single_dcu(SPECS / "models/qwen3_06b.py", "/models/Qwen3-0.6B", "qwen3_06b", 64)
    d3 = _run_subpart("tp2")

    # Deployment 4: 2x K500SM 1P1D Qwen3-8B across 5 real granularities G in {1, 4, 9, 18, 36}
    # Programmatically read `pd_stream_granularity` from `compile_specs` (ZERO hardcoding!)
    comp_pd = compile_specs(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/pd_streaming.py", SPECS / "hardware/k500sm_1p1d.py"],
        module_name="fig14b_p1d1_8b",
        out_dir=ROOT / "generated/fig14b_p1d1_8b",
        targets=("cpp",),
        kernel_targets=("hip",),
        auto_search=True,
        build_native=False,
    )
    assert comp_pd.ok, comp_pd.errors
    pd_plan = comp_pd.summary["schedule_plan"]
    pd_chosen_key = f"stream_g{int(pd_plan['pd_stream_granularity'])}"
    p1d1 = json.loads((RES / "1p1d_streaming_k500sm.json").read_text(encoding="utf-8"))
    pd_cands = {f"stream_g{r['G']}": r["ttft_ms"] for r in p1d1["granularity_sweep_8k"].values()}
    pd_oracle_key = min(pd_cands, key=pd_cands.get)
    pd_oracle = pd_cands[pd_oracle_key]
    pd_chosen = pd_cands[pd_chosen_key]
    d4 = {
        "deployment": "p1d1_pcie_qwen3_8b_S8192",
        "num_candidates_measured": len(pd_cands),
        "compiler_schedule_plan": pd_plan,
        "compiler_chosen": pd_chosen_key,
        "gpu_oracle_best": pd_oracle_key,
        "chosen_ms": pd_chosen,
        "oracle_ms": pd_oracle,
        "pct_gpu_oracle": round(100.0 * pd_oracle / pd_chosen, 2),
        "candidates_ms": pd_cands,
    }
    print(f"[Fig 14b 1P1D 8B S=8192] {pd_cands} -> {d4['pct_gpu_oracle']:.2f}% oracle")

    d5 = _run_subpart("moe")

    deployments = [d1, d2, d3, d4, d5]
    total_cands = sum(d["num_candidates_measured"] for d in deployments)
    mean_oracle = round(sum(d["pct_gpu_oracle"] for d in deployments) / len(deployments), 2)
    out = {
        "num_deployments": len(deployments),
        "total_candidates_measured": total_cands,
        "mean_pct_gpu_oracle_across_5_deployments": mean_oracle,
        "deployments": deployments,
    }
    (RES / "fig14b_multi_deploy_oracle.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Fig 14b Real-GPU Oracle Summary: {mean_oracle:.2f}% mean across 5 deployments ({total_cands} real candidates) ===")


if __name__ == "__main__":
    main()
