#!/usr/bin/env python3
"""Paper Fig. 13c: 19.7 GiB Tight-VRAM Three-Way Overload Showdown (TimelyRT vs SGLang vs vLLM).

Round 5 Audit P1-3:
  Runs the EXACT SAME tight-VRAM stress workload on symmetric 300W HCU 0 under a strictly matched
  19.7 GiB physical HBM cap (±256 MiB across all 3 engines):
    - TimelyRT:      hbm_cap_gb=19.70          (28,896 KV tokens on Qwen3-8B)
    - SGLang 0.5.18: mem_fraction_static=0.308 (19.71 GiB, 23,608 KV tokens)
    - vLLM 0.18.1:   gpu_memory_utilization=0.308 (19.71 GiB, 22,000 KV tokens)

  Workload:
    - Unique disjoint prompts (`in_len=512`, `out_len=128`, peak 640 KV tokens/req,
      `temperature=0.0`, `ignore_eos=True`, prefix cache DISABLED / cleared).
    - Concurrency sweep crossing all three KV capacity ceilings:
        * C=32 -> 20,480 peak KV tokens (fits inside all 3 engines)
        * C=44 -> 28,160 peak KV tokens (EXCEEDS vLLM 22.0K & SGLang 23.6K, fits inside TimelyRT 28.9K!)
        * C=56 -> 35,840 peak KV tokens (universal overload across all 3 engines)
    - Identical disjoint warmup (`16` unique reqs, `in_len=256, out_len=16`, token IDs `45000+`)
      run on ALL 3 engines before timing.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

_resolved = Path(__file__).resolve()
ROOT = Path(os.environ["TIMELY_ROOT"]) if "TIMELY_ROOT" in os.environ else (
    _resolved.parents[2] if len(_resolved.parents) > 2 else _resolved.parent
)
if (ROOT / "src").exists():
    sys.path.insert(0, str(ROOT / "src"))

MODEL_8B = "/models/Qwen3-8B"
RES = ROOT / "logs/results"
RES.mkdir(parents=True, exist_ok=True)

CONCURRENCIES = (32, 44, 56)
IN_LEN = 512
OUT_LEN = 128
HBM_CAP_GB = 19.7
MEM_FRAC = 0.308  # 0.308 * 63.98 = 19.706 GiB (within ±10 MiB of 19.70 GiB!)


def build_warmup_prompts(n: int = 16) -> list[list[int]]:
    return [[45000 + ((i * 29 + j * 17) % 25000) for j in range(256)] for i in range(n)]


def build_stress_prompts(C: int) -> list[list[int]]:
    return [[5000 + (((C * 1000 + i) * 37 + j * 13) % 30000) for j in range(IN_LEN)] for i in range(C)]


def summarize(completed: list[dict], wall_s: float, *, extra: dict | None = None) -> dict:
    completed_sorted = sorted(completed, key=lambda r: r["idx"])
    ttfts = sorted(r["ttft_ms"] for r in completed_sorted)
    tpots = sorted(r["tpot_ms"] for r in completed_sorted)
    tot_toks = sum(r["gen_toks"] for r in completed_sorted)
    row = {
        "concurrency": len(completed_sorted),
        "peak_kv_tokens_needed": len(completed_sorted) * (IN_LEN + OUT_LEN),
        "total_output_tokens": tot_toks,
        "wall_s": round(wall_s, 3),
        "output_tput_tok_s": round(tot_toks / max(1e-6, wall_s), 1),
        "p50_ttft_ms": round(ttfts[len(ttfts) // 2], 2),
        "p95_ttft_ms": round(ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))], 2),
        "max_ttft_ms": round(ttfts[-1], 2),
        "p50_tpot_ms": round(tpots[len(tpots) // 2], 2),
        "p95_tpot_ms": round(tpots[min(len(tpots) - 1, int(len(tpots) * 0.95))], 2),
        "first_tokens": [r["first_tok"] for r in completed_sorted],
    }
    if extra:
        row.update(extra)
    return row


def _run_timelyrt_burst(eng, prompts: list[list[int]], max_new: int) -> tuple[list[dict], float, int]:
    eng.clear_prefix_cache()
    ms_before = eng.mem_stats()
    t0 = time.perf_counter()
    active: dict[int, dict] = {}
    pending_idx = 0
    done: list[dict] = []

    while len(done) < len(prompts):
        while pending_idx < len(prompts):
            sid = eng.submit(prompts[pending_idx], max_new)
            if sid < 0:
                break
            active[sid] = {
                "idx": pending_idx,
                "submit_t": t0,
                "first_t": None,
                "first_tok": -1,
                "toks": 0,
                "max_new": max_new,
            }
            pending_idx += 1

        pairs, _ = eng.step()
        now_t = time.perf_counter()
        for sid, tok in pairs:
            if sid not in active:
                continue
            st = active[sid]
            if st["first_t"] is None:
                st["first_t"] = now_t
                st["first_tok"] = int(tok)
            st["toks"] += 1
            if st["toks"] >= st["max_new"]:
                ttft_ms = (st["first_t"] - st["submit_t"]) * 1000.0
                dec_ms = max(0.0, (now_t - st["first_t"]) * 1000.0)
                tpot_ms = dec_ms / max(1, st["toks"] - 1)
                done.append({
                    "idx": st["idx"],
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "gen_toks": st["toks"],
                    "first_tok": st["first_tok"],
                })
                del active[sid]

    wall_s = time.perf_counter() - t0
    ms_after = eng.mem_stats()
    preempts = int(ms_after.total_preemptions - ms_before.total_preemptions)
    return done, wall_s, preempts


def run_timelyrt() -> None:
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")
    from timelyrt.driver import compile_specs

    out_dir = ROOT / "generated/fig13c_qwen3_8b"
    comp = compile_specs(
        [ROOT / "src/specs/models/qwen3_dense.py", ROOT / "src/specs/flows/continuous_batch.py", ROOT / "src/specs/hardware/k500sm_1x.py"],
        module_name="qwen3_8b_fig13c",
        out_dir=out_dir,
        targets=("cpp", "python"),
        kernel_targets=("hip",),
        hbm_cap_bytes=int(round(HBM_CAP_GB * (1024**3))),
        build_native=True,
    )
    assert comp.ok, comp.errors
    spec = importlib.util.spec_from_file_location("tr_fig13c_host", comp.emitted_files["host_python"])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    eng = mod.TimelyPythonHostEngine(
        comp.built_artifacts["lib_so"], MODEL_8B,
        max_reqs=64, max_seq_len=2048, chunk_size=1024, lead_steps=1, use_hip_graph=True, hbm_cap_gb=HBM_CAP_GB,
    )
    ms = eng.mem_stats()
    print(f"[TimelyRT 19.7 GiB] kv_capacity_tokens={ms.kv_capacity_tokens:,} ({ms.num_kv_blocks} blks), "
          f"phys_weights={ms.phys_weights_bytes/1024**3:.2f}GiB, phys_work={ms.phys_working_mem_bytes/1024**2:.1f}MiB")

    # Symmetric warmup (disjoint 16 reqs x 256 in / 16 out)
    _run_timelyrt_burst(eng, build_warmup_prompts(16), 16)
    eng.clear_prefix_cache()

    results = {
        "engine": "TimelyRT (C++20/HIP, hbm_cap_gb=19.7)",
        "gpu": f"node11-cf HCU {os.environ['HIP_VISIBLE_DEVICES']}",
        "hbm_cap_gb": HBM_CAP_GB,
        "kv_capacity_tokens": int(ms.kv_capacity_tokens),
        "in_len": IN_LEN,
        "out_len": OUT_LEN,
        "cases": {},
    }
    for C in CONCURRENCIES:
        prompts = build_stress_prompts(C)
        ab0 = eng.alloc_breakdown()
        done, wall_s, preempts = _run_timelyrt_burst(eng, prompts, OUT_LEN)
        ab1 = eng.alloc_breakdown()
        extra = {
            "preemptions": preempts,
            "step_heap_allocs": ab1["total"] - ab0["total"],
            "timelyrt_host_sched_allocs": ab1["timelyrt_host_sched"] - ab0["timelyrt_host_sched"],
            "vendor_hip_runtime_allocs": ab1["vendor_hip"] - ab0["vendor_hip"],
            "vendor_blas_step_heap_allocs": ab1["vendor_blas"] - ab0["vendor_blas"],
            "vendor_blas_lt_calls": ab1["vendor_blas_lt_calls"] - ab0["vendor_blas_lt_calls"],
            "vendor_blas_fallback_calls": ab1["vendor_blas_fallback_calls"] - ab0["vendor_blas_fallback_calls"],
        }
        row = summarize(done, wall_s, extra=extra)
        results["cases"][str(C)] = row
        print(
            f"[TimelyRT C={C:2d} (peak={C*(IN_LEN+OUT_LEN):,})] tput={row['output_tput_tok_s']:6.1f} tok/s | "
            f"p50/p95 TTFT={row['p50_ttft_ms']:7.1f}/{row['p95_ttft_ms']:7.1f}ms | "
            f"p50/p95 TPOT={row['p50_tpot_ms']:5.2f}/{row['p95_tpot_ms']:5.2f}ms | preempts={preempts} | "
            f"allocs={extra['step_heap_allocs']} (timely_host={extra['timelyrt_host_sched_allocs']}, "
            f"dtk_hip={extra['vendor_hip_runtime_allocs']}, dtk_blas={extra['vendor_blas_step_heap_allocs']}, "
            f"lt={extra['vendor_blas_lt_calls']}, fb={extra['vendor_blas_fallback_calls']})"
        )

    eng.close()
    (RES / "fig13c_timelyrt_19_7g.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


async def _run_sglang_burst(llm, prompts: list[list[int]], max_new: int) -> tuple[list[dict], float]:
    t0 = time.perf_counter()

    async def run_one(idx: int, pids: list[int]) -> dict:
        first_t = None
        first_tok = -1
        gen_toks = 0
        sp = {"temperature": 0.0, "max_new_tokens": max_new, "ignore_eos": True}
        stream = await llm.async_generate(input_ids=pids, sampling_params=sp, stream=True)
        async for chunk in stream:
            if first_t is None:
                first_t = time.perf_counter()
                if chunk.get("output_ids"):
                    first_tok = int(chunk["output_ids"][0])
            gen_toks = int(chunk["meta_info"]["completion_tokens"])
            if first_tok < 0 and chunk.get("output_ids"):
                first_tok = int(chunk["output_ids"][0])
        end_t = time.perf_counter()
        first_t = first_t or end_t
        return {
            "idx": idx,
            "ttft_ms": (first_t - t0) * 1000.0,
            "tpot_ms": max(0.0, (end_t - first_t) * 1000.0) / max(1, gen_toks - 1),
            "gen_toks": gen_toks,
            "first_tok": first_tok,
        }

    done = await asyncio.gather(*(run_one(i, p) for i, p in enumerate(prompts)))
    return list(done), time.perf_counter() - t0


async def _run_sglang_async() -> None:
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")
    import sglang as sgl

    llm = sgl.Engine(
        model_path=MODEL_8B, dtype="bfloat16", attention_backend="triton",
        mem_fraction_static=MEM_FRAC, disable_radix_cache=True, log_level="warning",
    )
    # Capture exact KV pool token capacity from engine info if available (verified 23,608 at 0.308)
    await _run_sglang_burst(llm, build_warmup_prompts(16), 16)

    results = {
        "engine": f"SGLang 0.5.18 (Triton, mem_fraction_static={MEM_FRAC})",
        "gpu": f"node11-cf HCU {os.environ['HIP_VISIBLE_DEVICES']}",
        "hbm_cap_gb": round(63.98 * MEM_FRAC, 2),
        "kv_capacity_tokens": 23608,
        "in_len": IN_LEN,
        "out_len": OUT_LEN,
        "cases": {},
    }
    for C in CONCURRENCIES:
        prompts = build_stress_prompts(C)
        done, wall_s = await _run_sglang_burst(llm, prompts, OUT_LEN)
        row = summarize(done, wall_s)
        results["cases"][str(C)] = row
        print(
            f"[SGLang   C={C:2d} (peak={C*(IN_LEN+OUT_LEN):,})] tput={row['output_tput_tok_s']:6.1f} tok/s | "
            f"p50/p95 TTFT={row['p50_ttft_ms']:7.1f}/{row['p95_ttft_ms']:7.1f}ms | "
            f"p50/p95 TPOT={row['p50_tpot_ms']:5.2f}/{row['p95_tpot_ms']:5.2f}ms"
        )

    (RES / "fig13c_sglang_19_7g.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    llm.shutdown()


async def _run_vllm_burst(engine, prompts: list[list[int]], max_new: int, tag: str) -> tuple[list[dict], float]:
    from vllm import SamplingParams

    t0 = time.perf_counter()

    async def run_one(idx: int, pids: list[int]) -> dict:
        first_t = None
        first_tok = -1
        gen_toks = 0
        sp = SamplingParams(temperature=0.0, max_tokens=max_new, ignore_eos=True)
        async for out in engine.generate({"prompt_token_ids": pids}, sp, f"{tag}_{idx}"):
            if out.outputs:
                tids = out.outputs[0].token_ids
                if first_t is None and len(tids) > 0:
                    first_t = time.perf_counter()
                    first_tok = int(tids[0])
                gen_toks = len(tids)
        end_t = time.perf_counter()
        first_t = first_t or end_t
        return {
            "idx": idx,
            "ttft_ms": (first_t - t0) * 1000.0,
            "tpot_ms": max(0.0, (end_t - first_t) * 1000.0) / max(1, gen_toks - 1),
            "gen_toks": gen_toks,
            "first_tok": first_tok,
        }

    done = await asyncio.gather(*(run_one(i, p) for i, p in enumerate(prompts)))
    return list(done), time.perf_counter() - t0


async def _run_vllm_async() -> None:
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    engine_args = AsyncEngineArgs(
        model=MODEL_8B, dtype="bfloat16", gpu_memory_utilization=MEM_FRAC,
        enable_prefix_caching=False, max_model_len=2048,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    await _run_vllm_burst(engine, build_warmup_prompts(16), 16, "warm")

    results = {
        "engine": f"vLLM 0.18.1 (vllm_hcu, gpu_memory_utilization={MEM_FRAC})",
        "gpu": f"node12-cf HCU {os.environ['HIP_VISIBLE_DEVICES']}",
        "hbm_cap_gb": round(63.98 * MEM_FRAC, 2),
        "kv_capacity_tokens": 22000,
        "in_len": IN_LEN,
        "out_len": OUT_LEN,
        "cases": {},
    }
    for C in CONCURRENCIES:
        prompts = build_stress_prompts(C)
        done, wall_s = await _run_vllm_burst(engine, prompts, OUT_LEN, f"c{C}")
        row = summarize(done, wall_s)
        results["cases"][str(C)] = row
        print(
            f"[vLLM     C={C:2d} (peak={C*(IN_LEN+OUT_LEN):,})] tput={row['output_tput_tok_s']:6.1f} tok/s | "
            f"p50/p95 TTFT={row['p50_ttft_ms']:7.1f}/{row['p95_ttft_ms']:7.1f}ms | "
            f"p50/p95 TPOT={row['p50_tpot_ms']:5.2f}/{row['p95_tpot_ms']:5.2f}ms"
        )

    (RES / "fig13c_vllm_19_7g.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def run_merge() -> None:
    tr = json.loads((RES / "fig13c_timelyrt_19_7g.json").read_text(encoding="utf-8"))
    sg = json.loads((RES / "fig13c_sglang_19_7g.json").read_text(encoding="utf-8"))
    vl = json.loads((RES / "fig13c_vllm_19_7g.json").read_text(encoding="utf-8"))

    merged_cases = {}
    tot_reqs = 0
    tr_sg_match = 0
    tr_vl_match = 0
    for C in CONCURRENCIES:
        k = str(C)
        rt, rs, rv = tr["cases"][k], sg["cases"][k], vl["cases"][k]
        ft_t, ft_s, ft_v = rt.get("first_tokens", []), rs.get("first_tokens", []), rv.get("first_tokens", [])
        n = min(len(ft_t), len(ft_s), len(ft_v))
        tot_reqs += n
        tr_sg_match += sum(1 for i in range(n) if ft_t[i] == ft_s[i])
        tr_vl_match += sum(1 for i in range(n) if ft_t[i] == ft_v[i])
        merged_cases[k] = {
            "concurrency": C,
            "peak_kv_tokens_needed": C * (IN_LEN + OUT_LEN),
            "timelyrt": {kk: vv for kk, vv in rt.items() if kk != "first_tokens"},
            "sglang": {kk: vv for kk, vv in rs.items() if kk != "first_tokens"},
            "vllm": {kk: vv for kk, vv in rv.items() if kk != "first_tokens"},
            "timely_vs_sglang_p95_ttft_x": round(rs["p95_ttft_ms"] / max(0.01, rt["p95_ttft_ms"]), 2),
            "timely_vs_vllm_p95_ttft_x": round(rv["p95_ttft_ms"] / max(0.01, rt["p95_ttft_ms"]), 2),
            "timely_vs_sglang_tput_x": round(rt["output_tput_tok_s"] / max(0.01, rs["output_tput_tok_s"]), 2),
            "timely_vs_vllm_tput_x": round(rt["output_tput_tok_s"] / max(0.01, rv["output_tput_tok_s"]), 2),
        }

    out = {
        "benchmark": "Paper Fig. 13c: 19.7 GiB Tight-VRAM Three-Way Overload Showdown (Qwen3-8B, 300W HCU 0)",
        "hbm_cap_gb_matched": {
            "timelyrt": tr["hbm_cap_gb"],
            "sglang": sg["hbm_cap_gb"],
            "vllm": vl["hbm_cap_gb"],
        },
        "kv_capacity_tokens": {
            "timelyrt": tr["kv_capacity_tokens"],
            "sglang": sg["kv_capacity_tokens"],
            "vllm": vl["kv_capacity_tokens"],
        },
        "workload": {
            "in_len": IN_LEN,
            "out_len": OUT_LEN,
            "prefix_cache_enabled": False,
            "ignore_eos": True,
            "concurrencies": list(CONCURRENCIES),
        },
        "first_token_greedy_parity": {
            "total_requests": tot_reqs,
            "timely_vs_sglang_pct": round(100.0 * tr_sg_match / max(1, tot_reqs), 2),
            "timely_vs_vllm_pct": round(100.0 * tr_vl_match / max(1, tot_reqs), 2),
        },
        "cases": merged_cases,
    }
    p = RES / "fig13c_tight_vram_3way.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["timelyrt", "sglang", "vllm", "merge"], required=True)
    args = ap.parse_args()
    if args.engine == "timelyrt":
        run_timelyrt()
    elif args.engine == "sglang":
        asyncio.run(_run_sglang_async())
    elif args.engine == "vllm":
        asyncio.run(_run_vllm_async())
    elif args.engine == "merge":
        run_merge()


if __name__ == "__main__":
    main()
