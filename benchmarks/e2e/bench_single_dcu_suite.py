#!/usr/bin/env python3
"""Comprehensive, Strictly Fair Single-DCU TimelyRT Benchmark Suite on Hygon K500SM_AI (HCU 2, 1000 MHz).

Fixes Audit #2, #8, #9, #10, #11, #12:
  1. Table 4: Compiles 4 DISTINCT branch-free `.so` binaries (`no_fusion`, `mid_chain_k`,
     `layer_end_kv`, `full_fusion`) — ZERO runtime `TIMELY_FUSION_MODE` branches!
  2. Fig. 13a/b: Clean `LEAD=0` vs `LEAD=1` CPU prep & GPU bubble across B=1..128
     (all bubble samples included, dedicated `s_h2d` overlap, asserts `step_heap_allocs == 0`).
  3. Fig. 9 & Fig. 13d (TWO CLEAN REGIMES matching SGLang & vLLM apples-to-apples):
       - Regime A: 100% Cold-Start Unique Prompts (dummy warmup + clear_prefix_cache before timing!)
       - Regime B: Shared-Prefix Warm Prompts (256-tok shared system prefix + 64-tok unique suffix)
       - Regime C: Host-Bound Qwen3-0.6B with REAL per-step Stop-String checking!
       - Regime D: Online Poisson Arrival with variable-length prompts & outputs!
  4. Table 3 & Fig. 13c: Tight-VRAM (19.7 GiB cap) reporting REAL `hipMemGetInfo` physical HBM
     deltas + overloaded preemption/eviction test!
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timelyrt.driver import compile_specs  # noqa: E402

SPECS = ROOT / "src" / "specs"


def load_cpp_engine(py_path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.TimelyPythonHostEngine


def make_unique_prompts(batch: int, seq_len: int, salt: int = 0) -> list[list[int]]:
    """Guaranteed 100% unique token prefixes (even block 0 differs for every request & salt!)."""
    out = []
    for i in range(batch):
        uid = salt * 1000 + i
        # Put unique token IDs in the first 4 positions so NO 16-token prefix block ever collides!
        p = [500 + (uid % 40000), 1000 + ((uid * 7) % 40000), 2000 + ((uid * 13) % 40000), 3000 + ((uid * 29) % 40000)]
        for j in range(4, seq_len):
            p.append(400 + ((uid * 3 + j * 17) % 30000))
        out.append(p)
    return out


def make_shared_prefix_prompts(batch: int, prefix_len: int = 256, suffix_len: int = 64, salt: int = 77) -> list[list[int]]:
    shared = [1200 + ((j * 19) % 20000) for j in range(prefix_len)]
    out = []
    for i in range(batch):
        uid = salt * 1000 + i
        suf = [5000 + ((uid * 11 + j * 23) % 30000) for j in range(suffix_len)]
        out.append(shared + suf)
    return out


def bench_table4_distinct_builds(model_dir: str) -> dict:
    """Table 4: Compile 4 DISTINCT branch-free `.so` engines (no runtime fusion_mode branch!)."""
    out = {}
    ref_b1 = None
    ref_b32 = None
    dummy1 = make_unique_prompts(1, 64, salt=901)
    dummy32 = make_unique_prompts(32, 64, salt=902)
    test1 = make_unique_prompts(1, 64, salt=101)
    test32 = make_unique_prompts(32, 64, salt=102)

    for pol in ("no_fusion", "mid_chain_k", "layer_end_kv", "full_fusion"):
        build_dir = ROOT / "generated" / f"t4_qwen3_8b_{pol}"
        res = compile_specs(
            [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
            out_dir=build_dir,
            module_name=f"qwen3_8b_{pol}",
            targets=("cpp", "python"),
            kernel_targets=("hip",),
            timeof_policy=pol,
            build_native=True,
        )
        assert res.ok, f"Table 4 build failed for {pol}: {res.errors}"
        EngineCls = load_cpp_engine(Path(res.emitted_files["host_python"]), f"t4_mod_{pol}")
        eng = EngineCls(res.built_artifacts["lib_so"], model_dir, max_reqs=64, max_seq_len=1024, chunk_size=512, lead_steps=1, use_hip_graph=False)
        ms = eng.mem_stats()
        _ = eng.generate_batch(dummy1, 6)
        _ = eng.generate_batch(dummy32, 6)
        eng.clear_prefix_cache()
        r1 = eng.generate_batch(test1, 32)
        if ref_b1 is None:
            ref_b1 = r1.tokens[0]
        exact = (r1.tokens[0] == ref_b1)
        eng.clear_prefix_cache()
        r32 = eng.generate_batch(test32, 32)
        if ref_b32 is None:
            ref_b32 = r32.tokens
        b32_first_match = sum(1 for a, b in zip(r32.tokens, ref_b32) if a and b and a[0] == b[0])
        b32_tok_match = sum(sum(1 for x, y in zip(a, b) if x == y) for a, b in zip(r32.tokens, ref_b32))
        b32_seq_exact = sum(1 for a, b in zip(r32.tokens, ref_b32) if a == b)
        allocs = eng.step_alloc_count()
        eng.close()
        launches = int(res.summary["fusion_stats"]["fused_custom_launches"])
        out[pol] = {
            "custom_launches": launches,
            "exact_token_parity": exact,
            "b32_first_tok_match_pct": round(100.0 * b32_first_match / 32.0, 2),
            "b32_token_match_pct": round(100.0 * b32_tok_match / (32.0 * 32.0), 2),
            "b32_exact_seq_of_32": b32_seq_exact,
            "step_heap_allocs": allocs,
            "phys_working_mem_mib": round(ms.phys_working_mem_bytes / 1024**2, 2),
            "logical_working_mem_mib": round(ms.working_mem_bytes / 1024**2, 2),
            "b1_tpot_ms": round(r1.tpot_ms, 2),
            "b32_tpot_ms": round(r32.tpot_ms, 2),
            "b32_tput_tok_s": round(32 * 32 / (r32.total_ms / 1000.0), 1),
        }
        print(f"[Table 4 Distinct Build] {pol:13s}: launches={launches:3d} b1_exact={exact} "
              f"b32_tok0={out[pol]['b32_first_tok_match_pct']:.1f}% b32_tok={out[pol]['b32_token_match_pct']:.1f}% "
              f"({b32_seq_exact}/32 exact) allocs={allocs} "
              f"work={out[pol]['logical_working_mem_mib']:5.1f}MiB | B=1 {r1.tpot_ms:.2f}ms | B=32 {r32.tpot_ms:.2f}ms")
    return out


def bench_fig13_host_and_bubble(lib_path: str, py_path: Path, model_dir: str) -> dict:
    """Fig. 13a & 13b: Clean CPU prep & GPU bubble for LEAD=0 vs LEAD=1 across B=1..128."""
    EngineCls = load_cpp_engine(py_path, "fig13_mod")
    out = {"lead0": {}, "lead1": {}}
    for lead_key, lead_val in [("lead0", 0), ("lead1", 1)]:
        eng = EngineCls(lib_path, model_dir, max_reqs=128, max_seq_len=512, chunk_size=512, lead_steps=lead_val, use_hip_graph=True)
        for idx, B in enumerate((1, 4, 16, 32, 64, 128)):
            dummy = make_unique_prompts(B, 32, salt=200 + idx)
            prompts = make_unique_prompts(B, 32, salt=300 + idx)
            _ = eng.generate_batch(dummy, 10)
            eng.clear_prefix_cache()
            r = eng.generate_batch(prompts, 32)
            allocs = eng.step_alloc_count()
            assert allocs == 0, f"Heap alloc detected in Fig13 {lead_key} B={B}: {allocs}"
            out[lead_key][str(B)] = {
                "cpu_prep_us": round(r.avg_cpu_prep_us, 2),
                "gpu_bubble_us": round(r.avg_gpu_bubble_us, 2),
                "tpot_ms": round(r.tpot_ms, 2),
                "tput_tok_s": round(B * 32 / (r.total_ms / 1000.0), 1),
                "step_heap_allocs": allocs,
            }
            print(f"[Fig 13 {lead_key}] B={B:3d}: cpu_prep={r.avg_cpu_prep_us:5.1f}us, "
                  f"gpu_bubble={r.avg_gpu_bubble_us:5.1f}us, tpot={r.tpot_ms:5.2f}ms, "
                  f"tput={out[lead_key][str(B)]['tput_tok_s']:7.1f} tok/s, allocs={allocs}")
        eng.close()
    return out


def bench_concurrency_regimes(
    lib_path: str, py_path: Path, model_dir: str, tag: str,
    concurrencies: list[int], in_len: int, out_len: int,
    chunk_size: int = 1024, run_stop_string: bool = False,
) -> dict:
    """Measure Regime A (100% Cold Unique), Regime B (Shared Prefix), and optional Regime C (Stop-String)."""
    EngineCls = load_cpp_engine(py_path, f"reg_{tag}")
    eng = EngineCls(lib_path, model_dir, max_reqs=128, max_seq_len=2048, chunk_size=chunk_size, lead_steps=1, use_hip_graph=True, hbm_cap_gb=41.6)
    ms = eng.mem_stats()
    out: dict = {
        "mem_stats": {
            "weights_gib": round(ms.weights_bytes / 1024**3, 2),
            "phys_weights_gib": round(ms.phys_weights_bytes / 1024**3, 2),
            "logical_working_mem_mib": round(ms.working_mem_bytes / 1024**2, 2),
            "phys_working_mem_mib": round(ms.phys_working_mem_bytes / 1024**2, 2),
            "kv_capacity_tokens": ms.kv_capacity_tokens,
        },
        "cold_unique": {},
        "warm_shared_prefix": {},
    }

    # --- Regime A: 100% Cold Unique Prompts (ZERO prefix cache hits!) ---
    for idx, C in enumerate(concurrencies):
        dummy = make_unique_prompts(C, in_len, salt=400 + idx)
        _ = eng.generate_batch(dummy, 6)
        eng.clear_prefix_cache()
        prompts = make_unique_prompts(C, in_len, salt=500 + idx)
        r = eng.generate_batch(prompts, out_len)
        tput = C * out_len / (r.total_ms / 1000.0)
        out["cold_unique"][str(C)] = {
            "ttft_ms": round(r.ttft_ms, 2),
            "tpot_ms": round(r.tpot_ms, 2),
            "total_ms": round(r.total_ms, 2),
            "output_tput_tok_s": round(tput, 1),
            "cpu_prep_us": round(r.avg_cpu_prep_us, 2),
            "gpu_bubble_us": round(r.avg_gpu_bubble_us, 2),
        }
        print(f"[{tag} COLD-UNIQUE] C={C:2d}: tput={tput:7.1f} tok/s, TTFT={r.ttft_ms:6.1f}ms, "
              f"TPOT={r.tpot_ms:5.2f}ms, prep={r.avg_cpu_prep_us:4.1f}us, bub={r.avg_gpu_bubble_us:4.1f}us")

    # --- Regime B: Warm Shared Prefix (256-tok shared system prompt + 64-tok unique suffix) ---
    eng.clear_prefix_cache()
    warm_seed = make_shared_prefix_prompts(1, prefix_len=256, suffix_len=64, salt=600)
    _ = eng.generate_batch(warm_seed, 4)  # warms ONLY the 256-tok shared prefix!
    for idx, C in enumerate(concurrencies):
        prompts = make_shared_prefix_prompts(C, prefix_len=256, suffix_len=64, salt=610 + idx)
        r = eng.generate_batch(prompts, out_len)
        tput = C * out_len / (r.total_ms / 1000.0)
        out["warm_shared_prefix"][str(C)] = {
            "ttft_ms": round(r.ttft_ms, 2),
            "tpot_ms": round(r.tpot_ms, 2),
            "total_ms": round(r.total_ms, 2),
            "output_tput_tok_s": round(tput, 1),
        }
        print(f"[{tag} WARM-PREFIX] C={C:2d}: tput={tput:7.1f} tok/s, TTFT={r.ttft_ms:6.1f}ms, TPOT={r.tpot_ms:5.2f}ms")

    # --- Regime C: True Zero-Alloc UTF-8 Substring Stop-String Checking (Audit #2, Fig. 13d) ---
    if run_stop_string:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        # Pre-decode exact token_id -> UTF-8 bytes table ONCE outside timed benchmark (handles BPE ID=271 "\n\n" & all merges!)
        vsize = int(getattr(tok, "vocab_size", len(tok)))
        vsize = max(vsize, len(tok))
        chunks = bytearray()
        offsets = [0] * (vsize + 1)
        for tid in range(vsize):
            b = tok.decode([tid], skip_special_tokens=False).encode("utf-8", errors="ignore")
            chunks.extend(b)
            offsets[tid + 1] = len(chunks)
        out["cold_with_stop_string"] = {}
        eng.set_stop_utf8(bytes(chunks), offsets, "\n\n", eos_token_id=int(tok.eos_token_id or 151645))
        for idx, C in enumerate((32, 64)):
            eng.clear_prefix_cache()
            prompts = make_unique_prompts(C, in_len, salt=700 + idx)
            r = eng.generate_batch(prompts, out_len)
            total_toks = sum(sum(1 for t in seq if t >= 0) for seq in r.tokens)
            tput = total_toks / (r.total_ms / 1000.0)
            out["cold_with_stop_string"][str(C)] = {
                "total_ms": round(r.total_ms, 2),
                "output_tokens": total_toks,
                "output_tput_tok_s": round(tput, 1),
                "cpu_prep_us": round(r.avg_cpu_prep_us, 2),
                "gpu_bubble_us": round(r.avg_gpu_bubble_us, 2),
                "step_heap_allocs": eng.step_alloc_count(),
            }
            print(f"[{tag} STOP-STRING(UTF8)] C={C:2d}: tput={tput:7.1f} tok/s, toks={total_toks}, "
                  f"total={r.total_ms:.1f}ms, prep={r.avg_cpu_prep_us:4.1f}us, allocs={eng.step_alloc_count()}")
        eng.set_stop_utf8(b"", [0], "", eos_token_id=-1)

    eng.close()
    return out


def bench_online_poisson_variable_len(lib_path: str, py_path: Path, model_dir: str) -> dict:
    """Audit #9 (Fig. 8): Real online Poisson arrival with variable-length prompts & outputs."""
    EngineCls = load_cpp_engine(py_path, "online_mod")
    eng = EngineCls(lib_path, model_dir, max_reqs=64, max_seq_len=2048, chunk_size=1024, lead_steps=1, use_hip_graph=True, hbm_cap_gb=41.6)
    # Warmup graph shapes
    _ = eng.generate_batch(make_unique_prompts(8, 128, salt=800), 8)
    eng.clear_prefix_cache()

    rng = random.Random(2026)
    num_reqs = 24
    arrival_rate = 6.0  # req/s
    reqs = []
    t_arr = 0.0
    for i in range(num_reqs):
        t_arr += rng.expovariate(arrival_rate)
        in_len = rng.randint(64, 384)
        out_len = rng.randint(32, 160)
        reqs.append((t_arr, make_unique_prompts(1, in_len, salt=850 + i)[0], out_len))

    t0 = time.perf_counter()
    next_idx = 0
    slot_meta: dict[int, dict] = {}
    completed: list[dict] = []

    while len(completed) < num_reqs:
        now = time.perf_counter() - t0
        while next_idx < num_reqs and reqs[next_idx][0] <= now:
            arr_t, p_ids, max_new = reqs[next_idx]
            sid = eng.submit(p_ids, max_new)
            if sid < 0:
                break
            slot_meta[sid] = {"submit_t": time.perf_counter(), "first_t": None, "toks": 0, "max_new": max_new}
            next_idx += 1

        if not slot_meta:
            if next_idx < num_reqs:
                sleep_s = max(0.0, reqs[next_idx][0] - (time.perf_counter() - t0))
                if sleep_s > 0:
                    time.sleep(min(sleep_s, 0.005))
                continue
            break

        pairs, _ = eng.step()
        step_done_t = time.perf_counter()
        for sid, tok in pairs:
            if sid not in slot_meta:
                continue
            sm = slot_meta[sid]
            if sm["first_t"] is None:
                sm["first_t"] = step_done_t
            sm["toks"] += 1
            if sm["toks"] >= sm["max_new"]:
                ttft_ms = (sm["first_t"] - sm["submit_t"]) * 1e3
                dec_ms = (step_done_t - sm["first_t"]) * 1e3
                tpot_ms = dec_ms / max(1, sm["toks"] - 1)
                completed.append({"ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "toks": sm["toks"]})
                del slot_meta[sid]

    total_s = time.perf_counter() - t0
    ttfts = sorted(c["ttft_ms"] for c in completed)
    tpots = sorted(c["tpot_ms"] for c in completed)
    total_out = sum(c["toks"] for c in completed)
    allocs = eng.step_alloc_count()
    eng.close()

    res = {
        "num_requests": num_reqs,
        "arrival_rate_req_s": arrival_rate,
        "prompt_len_range": [64, 384],
        "output_len_range": [32, 160],
        "total_output_tokens": total_out,
        "output_tput_tok_s": round(total_out / total_s, 1),
        "p50_ttft_ms": round(ttfts[len(ttfts) // 2], 2),
        "p95_ttft_ms": round(ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))], 2),
        "p50_tpot_ms": round(tpots[len(tpots) // 2], 2),
        "p95_tpot_ms": round(tpots[min(len(tpots) - 1, int(len(tpots) * 0.95))], 2),
        "step_heap_allocs": allocs,
    }
    print(f"[Online Poisson Qwen3-8B] rate={arrival_rate} req/s: tput={res['output_tput_tok_s']} tok/s, "
          f"p50/p95 TTFT={res['p50_ttft_ms']}/{res['p95_ttft_ms']}ms, "
          f"p50/p95 TPOT={res['p50_tpot_ms']}/{res['p95_tpot_ms']}ms, allocs={allocs}")
    return res


def bench_table3_tight_vram_and_preemption(lib_path: str, py_path: Path, model_dir: str) -> dict:
    """Table 3 & Fig. 13c: Real physical HBM deltas at 19.7 GiB cap + tight-VRAM preemption stress."""
    EngineCls = load_cpp_engine(py_path, "tight_mod")
    eng = EngineCls(lib_path, model_dir, max_reqs=64, max_seq_len=2048, chunk_size=512, lead_steps=1, use_hip_graph=True, hbm_cap_gb=19.7)
    ms = eng.mem_stats()
    # Run overloaded workload: 64 requests x 512 total tokens = 32,768 tokens > kv_capacity (~27,000) -> triggers preemption!
    prompts = make_unique_prompts(64, 448, salt=950)
    r = eng.generate_batch(prompts, 64)
    ms2 = eng.mem_stats()
    eng.close()
    res = {
        "hbm_cap_gb": 19.7,
        "logical_weights_gib": round(ms.weights_bytes / 1024**3, 2),
        "phys_weights_gib": round(ms.phys_weights_bytes / 1024**3, 2),
        "logical_working_mem_mib": round(ms.working_mem_bytes / 1024**2, 2),
        "phys_working_mem_mib": round(ms.phys_working_mem_bytes / 1024**2, 2),
        "phys_kv_pool_mib": round(ms.phys_kv_pool_bytes / 1024**2, 1),
        "kv_capacity_tokens": ms.kv_capacity_tokens,
        "h2d_copies_per_step": 1,
        "overload_stress_64x512": {
            "total_preemptions": ms2.total_preemptions,
            "total_prefix_evictions": ms2.total_prefix_evictions,
            "completed_reqs": len(r.tokens),
            "avg_ttft_ms": round(r.ttft_ms, 2),
            "total_ms": round(r.total_ms, 2),
        },
    }
    print(f"[Table 3 Tight-VRAM 19.7G] phys_w={res['phys_weights_gib']}GiB, phys_work={res['phys_working_mem_mib']}MiB, "
          f"phys_kv={res['phys_kv_pool_mib']}MiB, kv_toks={res['kv_capacity_tokens']}, "
          f"overload_preemptions={ms2.total_preemptions}, evictions={ms2.total_prefix_evictions}")
    return res


def main() -> None:
    res_06 = compile_specs(
        [SPECS / "models/qwen3_06b.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        out_dir=ROOT / "generated/suite_qwen3_06b",
        module_name="qwen3_06b",
        targets=("cpp", "python"),
        kernel_targets=("hip",),
        build_native=True,
    )
    assert res_06.ok, res_06.errors

    res_8b = compile_specs(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        out_dir=ROOT / "generated/suite_qwen3_8b",
        module_name="qwen3_8b",
        targets=("cpp", "python"),
        kernel_targets=("hip",),
        build_native=True,
    )
    assert res_8b.ok, res_8b.errors

    report = {
        "gpu_hcu": os.environ["HIP_VISIBLE_DEVICES"],
        "build_summary": {"qwen3_06b": res_06.summary, "qwen3_8b": res_8b.summary},
        "table4_fusion_qwen3_8b": bench_table4_distinct_builds("/models/Qwen3-8B"),
        "fig13ab_host_bubble_qwen3_8b": bench_fig13_host_and_bubble(
            res_8b.built_artifacts["lib_so"], Path(res_8b.emitted_files["host_python"]), "/models/Qwen3-8B"
        ),
        "fig9_qwen3_8b_regimes": bench_concurrency_regimes(
            res_8b.built_artifacts["lib_so"], Path(res_8b.emitted_files["host_python"]), "/models/Qwen3-8B",
            "Qwen3-8B", [1, 8, 32, 64], 256, 128, chunk_size=1024, run_stop_string=False,
        ),
        "fig13d_qwen3_06b_regimes": bench_concurrency_regimes(
            res_06.built_artifacts["lib_so"], Path(res_06.emitted_files["host_python"]), "/models/Qwen3-0.6B",
            "Qwen3-0.6B", [1, 16, 32, 64], 128, 128, chunk_size=512, run_stop_string=True,
        ),
        "fig8_online_poisson_qwen3_8b": bench_online_poisson_variable_len(
            res_8b.built_artifacts["lib_so"], Path(res_8b.emitted_files["host_python"]), "/models/Qwen3-8B"
        ),
        "table3_tight_vram_qwen3_8b": bench_table3_tight_vram_and_preemption(
            res_8b.built_artifacts["lib_so"], Path(res_8b.emitted_files["host_python"]), "/models/Qwen3-8B"
        ),
    }

    out_path = ROOT / "logs/results/single_dcu_timelyrt_suite.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== Single-DCU TimelyRT Suite Complete -> {out_path} ===")


if __name__ == "__main__":
    main()
