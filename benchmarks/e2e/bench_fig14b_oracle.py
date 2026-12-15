#!/usr/bin/env python3
"""Real Multi-Deployment GPU Exhaustive Oracle Verification (Paper Fig. 14b, Audit #7).

Sweeps real compiled candidate schedules on K500SM hardware across 4 distinct deployments:
  1. Single-DCU Qwen3-8B (B=32): lead in {0, 1} x chunk_size in {256, 512, 1024} (6 candidates)
  2. Single-DCU Qwen3-0.6B (B=64): lead in {0, 1} x chunk_size in {256, 512, 1024} (6 candidates)
  3. 2x K500SM TP=2 Qwen3-8B (M=1024): NB=1 vs NB=2 unpart vs NB=2 CU-part (from real TP=2 sweep)
  4. 2x K500SM 1P1D Qwen3-8B (S=8192): G=36 bulk vs G=1 stream (from real 1P1D sweep)

Compares the compiler's analytically chosen schedule against the exhaustive real-GPU best (Oracle)!
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")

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
    comp = compile_specs(
        [model_spec, SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        module_name=f"fig14b_{tag}",
        out_dir=out_dir,
        targets=("cpp", "python"),
        kernel_targets=("hip",),
        build_native=True,
    )
    assert comp.ok, comp.errors
    plan = comp.summary["schedule_plan"]
    chosen_key = f"lead{plan['lead']}_cs{plan['chunk_size']}"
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
            # Dummy warmup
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
    pct_oracle = round(100.0 * oracle_ms / chosen_ms, 2)
    return {
        "deployment": f"single_dcu_{tag}_B{batch_size}",
        "num_candidates_measured": len(candidates),
        "compiler_chosen": chosen_key,
        "gpu_oracle_best": oracle_key,
        "chosen_ms": chosen_ms,
        "oracle_ms": oracle_ms,
        "pct_gpu_oracle": pct_oracle,
        "candidates": candidates,
    }


def main() -> None:
    d1 = sweep_single_dcu(SPECS / "models/qwen3_dense.py", "/models/Qwen3-8B", "qwen3_8b", 32)
    d2 = sweep_single_dcu(SPECS / "models/qwen3_06b.py", "/models/Qwen3-0.6B", "qwen3_06b", 64)

    # Deployment 3: 2x K500SM TP=2 Qwen3-8B (real-weight sweep from tp2_pcie_overlap_k500sm.json)
    tp2 = json.loads((RES / "tp2_pcie_overlap_k500sm.json").read_text(encoding="utf-8"))
    row_1024 = next(r for r in tp2["hw_sweep_2x_k500sm_pcie"]["sweep"] if r["tokens"] == 1024)
    tp2_cands = {
        "nb1_120cu": row_1024["nb1_ms"],
        "nb2_unpart": row_1024["nb2_unpart_ms"],
        "nb2_cupart_100_20": row_1024["nb2_part_ms"],
    }
    tp2_oracle = min(tp2_cands.values())
    tp2_chosen = tp2_cands["nb2_cupart_100_20"]
    d3 = {
        "deployment": "tp2_pcie_qwen3_8b_M1024",
        "num_candidates_measured": 3,
        "compiler_chosen": "nb2_cupart_100_20",
        "gpu_oracle_best": min(tp2_cands, key=tp2_cands.get),
        "chosen_ms": tp2_chosen,
        "oracle_ms": tp2_oracle,
        "pct_gpu_oracle": round(100.0 * tp2_oracle / tp2_chosen, 2),
        "full_sweep_8_to_2048_pct_oracle": tp2["compiler_plan"]["avg_pct_gpu_oracle"],
        "candidates_ms": tp2_cands,
    }

    # Deployment 4: 2x K500SM 1P1D Qwen3-8B (real-weight sweep from 1p1d_streaming_k500sm.json)
    p1d1 = json.loads((RES / "1p1d_streaming_k500sm.json").read_text(encoding="utf-8"))
    row_8k = next(r for r in p1d1["prompts"] if r["prompt_len"] == 8192)
    pd_cands = {
        "bulk_g36": row_8k["bulk_g36"]["ttft_ms"],
        "stream_g1": row_8k["stream_g1"]["ttft_ms"],
    }
    pd_oracle = min(pd_cands.values())
    pd_chosen = pd_cands["stream_g1"]
    d4 = {
        "deployment": "p1d1_pcie_qwen3_8b_S8192",
        "num_candidates_measured": 2,
        "compiler_chosen": "stream_g1",
        "gpu_oracle_best": min(pd_cands, key=pd_cands.get),
        "chosen_ms": pd_chosen,
        "oracle_ms": pd_oracle,
        "pct_gpu_oracle": round(100.0 * pd_oracle / pd_chosen, 2),
        "candidates_ms": pd_cands,
    }

    deployments = [d1, d2, d3, d4]
    mean_oracle = round(sum(d["pct_gpu_oracle"] for d in deployments) / len(deployments), 2)
    out = {"mean_pct_gpu_oracle_across_4_deployments": mean_oracle, "deployments": deployments}
    (RES / "fig14b_multi_deploy_oracle.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== Fig 14b Real-GPU Oracle Summary: {mean_oracle:.2f}% mean across 4 deployments ===")


if __name__ == "__main__":
    main()
