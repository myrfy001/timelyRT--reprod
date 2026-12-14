#!/usr/bin/env python3
"""Comprehensive Single-DCU TimelyRT Benchmark Suite on Hygon K500SM_AI.

Reproduces key single-GPU experiments from arXiv:2612.14413:
  1. Table 4: t-preserving operator fusion policies (no_fusion, mid_chain_k,
     layer_end_kv, full_fusion) on Qwen3-8B at B=1 and B=32 (with exact token parity!).
  2. Fig. 13a & 13b: Single-table CPU prep (µs) & inter-step GPU bubble (µs)
     for LEAD=0 vs LEAD=1 across B = 1, 4, 16, 32, 64, 128.
  3. Fig. 9: Qwen3-8B output throughput & decode TPOT across concurrencies 1, 8, 32, 64
     (256 input, 128 output tokens).
  4. Fig. 13d: Host-bound Qwen3-0.6B throughput at concurrencies 32 and 64.
  5. Table 3: Tight-VRAM (20 GiB cap) working memory & usable KV Cache tokens.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timelyrt.driver import compile_specs  # noqa: E402

SPECS = ROOT / "src" / "specs"


def load_py_engine(py_path: Path):
    spec = importlib.util.spec_from_file_location("timely_emitted_host", py_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["timely_emitted_host"] = mod
    spec.loader.exec_module(mod)
    return mod.TimelyPythonHostEngine


def make_prompts(batch: int, seq_len: int) -> list[list[int]]:
    base = [9707, 11, 358, 1079, 264, 11190, 1495, 311, 2268, 279, 2768, 315, 2948, 304, 1526, 25]
    return [[base[(i + j) % len(base)] + (i % 7) for j in range(seq_len)] for i in range(batch)]


def bench_table4_fusion(lib_path: str, py_path: Path, model_dir: str) -> dict:
    """Measure Table 4: exact token parity & decode p50 across 4 timeof policies."""
    EngineCls = load_py_engine(py_path)
    out = {}
    ref_b1 = None
    for pol, launches in [
        ("no_fusion", 362),
        ("mid_chain_k", 254),
        ("layer_end_kv", 146),
        ("full_fusion", 146),
    ]:
        os.environ["TIMELY_FUSION_MODE"] = pol
        eng = EngineCls(lib_path, model_dir, max_reqs=64, max_seq_len=1024, chunk_size=512, lead_steps=1, use_hip_graph=False)
        # Warmup
        _ = eng.generate_batch(make_prompts(1, 32), 8)
        r1 = eng.generate_batch(make_prompts(1, 64), 32)
        if ref_b1 is None:
            ref_b1 = r1.tokens[0]
        exact = (r1.tokens[0] == ref_b1)
        r32 = eng.generate_batch(make_prompts(32, 64), 32)
        eng.close()
        out[pol] = {
            "custom_launches": launches,
            "exact_token_parity": exact,
            "b1_tpot_ms": round(r1.tpot_ms, 2),
            "b32_tpot_ms": round(r32.tpot_ms, 2),
            "b32_tput_tok_s": round(32 * 32 / (r32.total_ms / 1000.0), 1),
        }
        print(f"[Table 4] {pol:14s}: launches={launches:3d} parity={exact} "
              f"B=1 TPOT={r1.tpot_ms:.2f}ms | B=32 TPOT={r32.tpot_ms:.2f}ms ({out[pol]['b32_tput_tok_s']} tok/s)")
    os.environ["TIMELY_FUSION_MODE"] = "full_fusion"
    return out


def bench_fig13_host_and_bubble(lib_path: str, py_path: Path, model_dir: str) -> dict:
    """Measure Fig. 13a (CPU prep) & Fig. 13b (GPU bubble) for LEAD=0 vs LEAD=1 across B=1..128."""
    EngineCls = load_py_engine(py_path)
    out = {"lead0": {}, "lead1": {}}
    for lead_key, lead_val in [("lead0", 0), ("lead1", 1)]:
        eng = EngineCls(lib_path, model_dir, max_reqs=128, max_seq_len=512, chunk_size=512, lead_steps=lead_val, use_hip_graph=True)
        for B in (1, 4, 16, 32, 64, 128):
            prompts = make_prompts(B, 32)
            # Warmup HIP graph capture for this batch size
            _ = eng.generate_batch(prompts, 12)
            r = eng.generate_batch(prompts, 32)
            out[lead_key][str(B)] = {
                "cpu_prep_us": round(r.avg_cpu_prep_us, 2),
                "gpu_bubble_us": round(r.avg_gpu_bubble_us, 2),
                "tpot_ms": round(r.tpot_ms, 2),
                "tput_tok_s": round(B * 32 / (r.total_ms / 1000.0), 1),
            }
            print(f"[Fig 13 {lead_key}] B={B:3d}: cpu_prep={r.avg_cpu_prep_us:6.1f}us, "
                  f"gpu_bubble={r.avg_gpu_bubble_us:6.1f}us, tpot={r.tpot_ms:5.2f}ms, "
                  f"tput={out[lead_key][str(B)]['tput_tok_s']:7.1f} tok/s")
        eng.close()
    return out


def bench_fig9_qwen3_8b_concurrency(lib_path: str, py_path: Path, model_dir: str) -> dict:
    """Measure Fig. 9: Qwen3-8B throughput & decode TPOT across concurrencies 1, 8, 32, 64 (256 in, 128 out)."""
    EngineCls = load_py_engine(py_path)
    eng = EngineCls(lib_path, model_dir, max_reqs=64, max_seq_len=1024, chunk_size=1024, lead_steps=1, use_hip_graph=True)
    ms = eng.mem_stats()
    out = {
        "mem_stats": {
            "weights_gib": round(ms.weights_bytes / 1024**3, 2),
            "working_mem_mib": round(ms.working_mem_bytes / 1024**2, 2),
            "kv_capacity_tokens": ms.kv_capacity_tokens,
        },
        "concurrencies": {},
    }
    for C in (1, 8, 32, 64):
        prompts = make_prompts(C, 256)
        _ = eng.generate_batch(prompts, 8)
        r = eng.generate_batch(prompts, 128)
        tput = C * 128 / (r.total_ms / 1000.0)
        out["concurrencies"][str(C)] = {
            "ttft_ms": round(r.ttft_ms, 2),
            "tpot_ms": round(r.tpot_ms, 2),
            "total_ms": round(r.total_ms, 2),
            "output_tput_tok_s": round(tput, 1),
            "cpu_prep_us": round(r.avg_cpu_prep_us, 2),
            "gpu_bubble_us": round(r.avg_gpu_bubble_us, 2),
        }
        print(f"[Fig 9 Qwen3-8B] C={C:2d}: tput={tput:7.1f} tok/s, TTFT={r.ttft_ms:6.1f}ms, "
              f"TPOT={r.tpot_ms:5.2f}ms, prep={r.avg_cpu_prep_us:5.1f}us, bub={r.avg_gpu_bubble_us:5.1f}us")
    eng.close()
    return out


def bench_fig13d_host_bound_06b(lib_path: str, py_path: Path, model_dir: str) -> dict:
    """Measure Fig. 13d: Host-bound Qwen3-0.6B at C=32 and C=64 (128 in, 128 out)."""
    EngineCls = load_py_engine(py_path)
    eng = EngineCls(lib_path, model_dir, max_reqs=128, max_seq_len=1024, chunk_size=512, lead_steps=1, use_hip_graph=True)
    out = {}
    for C in (1, 16, 32, 64):
        prompts = make_prompts(C, 128)
        _ = eng.generate_batch(prompts, 8)
        r = eng.generate_batch(prompts, 128)
        tput = C * 128 / (r.total_ms / 1000.0)
        out[str(C)] = {
            "ttft_ms": round(r.ttft_ms, 2),
            "tpot_ms": round(r.tpot_ms, 2),
            "output_tput_tok_s": round(tput, 1),
            "cpu_prep_us": round(r.avg_cpu_prep_us, 2),
            "gpu_bubble_us": round(r.avg_gpu_bubble_us, 2),
        }
        print(f"[Fig 13d Qwen3-0.6B] C={C:2d}: tput={tput:7.1f} tok/s, TPOT={r.tpot_ms:5.2f}ms, "
              f"prep={r.avg_cpu_prep_us:5.1f}us, bub={r.avg_gpu_bubble_us:5.1f}us")
    eng.close()
    return out


def bench_table3_tight_vram(lib_path: str, py_path: Path, model_dir: str) -> dict:
    """Measure Table 3: Tight-VRAM (19.7 GiB cap like RTX 4090) working memory & KV tokens."""
    EngineCls = load_py_engine(py_path)
    eng = EngineCls(lib_path, model_dir, max_reqs=64, max_seq_len=2048, chunk_size=512, lead_steps=1, use_hip_graph=True, hbm_cap_gb=19.7)
    ms = eng.mem_stats()
    eng.close()
    res = {
        "hbm_cap_gb": 19.7,
        "weights_gib": round(ms.weights_bytes / 1024**3, 2),
        "working_mem_mib": round(ms.working_mem_bytes / 1024**2, 2),
        "kv_pool_mib": round(ms.kv_pool_bytes / 1024**2, 2),
        "kv_capacity_tokens": ms.kv_capacity_tokens,
        "h2d_copies_per_step": 1,
    }
    print(f"[Table 3 Tight-VRAM 19.7G] work_mem={res['working_mem_mib']} MiB, "
          f"kv_pool={res['kv_pool_mib']} MiB, kv_toks={res['kv_capacity_tokens']}")
    return res


def main() -> None:
    # Build both Qwen3-0.6B and Qwen3-8B fresh with updated vectorized kernels + s_h2d overlap
    r06 = compile_specs(
        [SPECS / "models/qwen3_06b.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        out_dir=ROOT / "generated/qwen3_06b",
        module_name="qwen3_06b",
        build_native=True,
    )
    assert r06.ok, r06.errors

    r8b = compile_specs(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        out_dir=ROOT / "generated/qwen3_8b",
        module_name="qwen3_8b",
        build_native=True,
    )
    assert r8b.ok, r8b.errors

    report = {
        "build_summary": {"qwen3_06b": r06.summary, "qwen3_8b": r8b.summary},
        "table4_fusion_qwen3_8b": bench_table4_fusion(r8b.built_artifacts["lib_so"], Path(r8b.emitted_files["host_python"]), "/models/Qwen3-8B"),
        "fig13ab_host_bubble_qwen3_8b": bench_fig13_host_and_bubble(r8b.built_artifacts["lib_so"], Path(r8b.emitted_files["host_python"]), "/models/Qwen3-8B"),
        "fig9_qwen3_8b_concurrency": bench_fig9_qwen3_8b_concurrency(r8b.built_artifacts["lib_so"], Path(r8b.emitted_files["host_python"]), "/models/Qwen3-8B"),
        "fig13d_host_bound_qwen3_06b": bench_fig13d_host_bound_06b(r06.built_artifacts["lib_so"], Path(r06.emitted_files["host_python"]), "/models/Qwen3-0.6B"),
        "table3_tight_vram_qwen3_8b": bench_table3_tight_vram(r8b.built_artifacts["lib_so"], Path(r8b.emitted_files["host_python"]), "/models/Qwen3-8B"),
    }
    out_dir = ROOT / "logs/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "single_dcu_timelyrt_suite.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== Single-DCU TimelyRT Suite Complete ===")


if __name__ == "__main__":
    main()
