#!/usr/bin/env python3
"""Fair Three-Way Online Poisson Arrival (Fig. 8) & Table 3 SGLang 19.7 GiB Check (Audit #8).

Runs the EXACT SAME deterministic variable-length Poisson arrival trace (seed=2026,
in_len in [64, 384], out_len in [32, 160], 24 requests per rate) at 3 arrival rates
(2.0, 4.0, 8.0 req/s) under matched 41.6 GiB physical HBM pool on 300W HCU 0 across:
  - TimelyRT (`--engine timelyrt`, node11-cf HCU 0, hbm_cap_gb=41.6)
  - SGLang 0.5.18 (`--engine sglang`, node11-cf HCU 0, mem_fraction_static=0.65)
  - vLLM 0.18.1 (`--engine vllm`, node12-cf HCU 0, gpu_memory_utilization=0.65)
Plus `--engine sglang_tight` to measure SGLang 0.5.18's exact Table 3 KV token capacity
under the matched 19.7 GiB HBM cap (`mem_fraction_static=0.308`)!
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import random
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


def build_poisson_trace(rate_req_s: float, num_reqs: int = 24, seed: int = 2026) -> list[dict]:
    rng = random.Random(seed + int(rate_req_s * 100))
    t_arr = 0.0
    reqs = []
    for i in range(num_reqs):
        t_arr += rng.expovariate(rate_req_s)
        in_len = rng.randint(64, 384)
        out_len = rng.randint(32, 160)
        uid = int(rate_req_s * 1000) + i
        prompt_ids = [1000 + ((uid * 17 + j * 31) % 30000) for j in range(in_len)]
        reqs.append({"idx": i, "arr_s": t_arr, "prompt_ids": prompt_ids, "in_len": in_len, "out_len": out_len})
    return reqs


def summarize(completed: list[dict], wall_s: float) -> dict:
    ttfts = sorted(r["ttft_ms"] for r in completed)
    tpots = sorted(r["tpot_ms"] for r in completed)
    tot_toks = sum(r["gen_toks"] for r in completed)
    return {
        "num_requests": len(completed),
        "total_output_tokens": tot_toks,
        "wall_s": round(wall_s, 2),
        "output_tput_tok_s": round(tot_toks / max(1e-6, wall_s), 1),
        "p50_ttft_ms": round(ttfts[len(ttfts) // 2], 2),
        "p95_ttft_ms": round(ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))], 2),
        "p50_tpot_ms": round(tpots[len(tpots) // 2], 2),
        "p95_tpot_ms": round(tpots[min(len(tpots) - 1, int(len(tpots) * 0.95))], 2),
    }


def run_timelyrt() -> None:
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")
    from timelyrt.driver import compile_specs

    out_dir = ROOT / "generated/online_qwen3_8b"
    comp = compile_specs(
        [ROOT / "src/specs/models/qwen3_dense.py", ROOT / "src/specs/flows/continuous_batch.py", ROOT / "src/specs/hardware/k500sm_1x.py"],
        module_name="qwen3_8b_online",
        out_dir=out_dir,
        targets=("cpp", "python"),
        kernel_targets=("hip",),
        build_native=True,
    )
    assert comp.ok, comp.errors
    spec = importlib.util.spec_from_file_location("tr_online_host", comp.emitted_files["host_python"])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    eng = mod.TimelyPythonHostEngine(
        comp.built_artifacts["lib_so"], MODEL_8B,
        max_reqs=64, max_seq_len=2048, chunk_size=1024, lead_steps=1, use_hip_graph=True, hbm_cap_gb=41.6,
    )
    # Pre-capture decode HIP Graphs (B=1..24) & pre-warm 64-row mixed prefill hipBLASLt buckets
    # (matching vLLM's pre-timing CUDA graph capture so live Poisson steps incur zero autotune/capture stalls)
    for b in range(1, 25):
        _ = eng.generate_batch([[2000 + b * 13 + i * 7 + j for j in range(16)] for i in range(b)], 4)
        eng.clear_prefix_cache()
    for plen in (64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024):
        _ = eng.generate_batch([[3000 + plen + j for j in range(plen)]], 2)
        eng.clear_prefix_cache()

    results = {"engine": "TimelyRT (C++20/HIP, 41.6 GiB cap)", "gpu": f"node11-cf HCU {os.environ['HIP_VISIBLE_DEVICES']}", "rates": {}}
    for rate in (2.0, 4.0, 8.0):
        eng.clear_prefix_cache()
        allocs_before = eng.step_alloc_count()
        trace = build_poisson_trace(rate)
        t0 = time.perf_counter()
        next_i = 0
        active: dict[int, dict] = {}
        done: list[dict] = []
        while len(done) < len(trace):
            now = time.perf_counter() - t0
            while next_i < len(trace) and trace[next_i]["arr_s"] <= now:
                r = trace[next_i]
                sid = eng.submit(r["prompt_ids"], r["out_len"])
                if sid < 0:
                    break
                active[sid] = {"submit_t": time.perf_counter(), "first_t": None, "toks": 0, "max_new": r["out_len"]}
                next_i += 1
            if not active:
                if next_i < len(trace):
                    slp = max(0.0, trace[next_i]["arr_s"] - (time.perf_counter() - t0))
                    if slp > 0:
                        time.sleep(min(slp, 0.005))
                continue
            pairs, _ = eng.step()
            now_t = time.perf_counter()
            for sid, _tok in pairs:
                if sid not in active:
                    continue
                st = active[sid]
                if st["first_t"] is None:
                    st["first_t"] = now_t
                st["toks"] += 1
                if st["toks"] >= st["max_new"]:
                    ttft_ms = (st["first_t"] - st["submit_t"]) * 1000.0
                    dec_ms = max(0.0, (now_t - st["first_t"]) * 1000.0)
                    tpot_ms = dec_ms / max(1, st["toks"] - 1)
                    done.append({"ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "gen_toks": st["toks"]})
                    del active[sid]
        wall_s = time.perf_counter() - t0
        row = summarize(done, wall_s)
        row["step_heap_allocs"] = eng.step_alloc_count() - allocs_before
        results["rates"][str(rate)] = row
        print(f"[TimelyRT Poisson rate={rate:.1f}] {row}")

    eng.close()
    (RES / "online_poisson_timelyrt_8b.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


async def _run_sglang_async() -> None:
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")
    import sglang as sgl

    llm = sgl.Engine(
        model_path=MODEL_8B, dtype="bfloat16", attention_backend="triton",
        mem_fraction_static=0.65, disable_radix_cache=True, log_level="error",
    )
    # Warmup (must use async_generate inside running asyncio loop)
    _ = await llm.async_generate(
        input_ids=[2000 + j for j in range(128)],
        sampling_params={"temperature": 0.0, "max_new_tokens": 6, "ignore_eos": True},
    )

    results = {"engine": "SGLang 0.5.18 (Triton, 41.6 GiB cap)", "gpu": f"node11-cf HCU {os.environ['HIP_VISIBLE_DEVICES']}", "rates": {}}
    for rate in (2.0, 4.0, 8.0):
        trace = build_poisson_trace(rate)
        t0 = time.perf_counter()

        async def run_one(r: dict) -> dict:
            delay = r["arr_s"] - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            sub_t = time.perf_counter()
            first_t = None
            gen_toks = 0
            sp = {"temperature": 0.0, "max_new_tokens": r["out_len"], "ignore_eos": True}
            stream = await llm.async_generate(input_ids=r["prompt_ids"], sampling_params=sp, stream=True)
            async for chunk in stream:
                if first_t is None:
                    first_t = time.perf_counter()
                gen_toks = int(chunk["meta_info"]["completion_tokens"])
            end_t = time.perf_counter()
            first_t = first_t or end_t
            return {
                "ttft_ms": (first_t - sub_t) * 1000.0,
                "tpot_ms": max(0.0, (end_t - first_t) * 1000.0) / max(1, gen_toks - 1),
                "gen_toks": gen_toks,
            }

        done = await asyncio.gather(*(run_one(r) for r in trace))
        wall_s = time.perf_counter() - t0
        row = summarize(list(done), wall_s)
        results["rates"][str(rate)] = row
        print(f"[SGLang Poisson rate={rate:.1f}] {row}")

    (RES / "online_poisson_sglang_8b.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    llm.shutdown()


async def _run_vllm_async() -> None:
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

    engine_args = AsyncEngineArgs(
        model=MODEL_8B, dtype="bfloat16", gpu_memory_utilization=0.65,
        enable_prefix_caching=False, max_model_len=2048,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    # Warmup
    async for _ in engine.generate({"prompt_token_ids": [2000 + j for j in range(128)]},
                                   SamplingParams(temperature=0.0, max_tokens=6, ignore_eos=True), "warm0"):
        pass

    results = {"engine": "vLLM 0.18.1 (vllm_hcu, 41.6 GiB cap)", "gpu": f"node12-cf HCU {os.environ['HIP_VISIBLE_DEVICES']}", "rates": {}}
    for rate in (2.0, 4.0, 8.0):
        trace = build_poisson_trace(rate)
        t0 = time.perf_counter()

        async def run_one(r: dict) -> dict:
            delay = r["arr_s"] - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            sub_t = time.perf_counter()
            first_t = None
            gen_toks = 0
            sp = SamplingParams(temperature=0.0, max_tokens=r["out_len"], ignore_eos=True)
            async for out in engine.generate({"prompt_token_ids": r["prompt_ids"]}, sp, f"r{rate}_{r['idx']}"):
                if first_t is None and out.outputs and len(out.outputs[0].token_ids) > 0:
                    first_t = time.perf_counter()
                if out.outputs:
                    gen_toks = len(out.outputs[0].token_ids)
            end_t = time.perf_counter()
            first_t = first_t or end_t
            return {
                "ttft_ms": (first_t - sub_t) * 1000.0,
                "tpot_ms": max(0.0, (end_t - first_t) * 1000.0) / max(1, gen_toks - 1),
                "gen_toks": gen_toks,
            }

        done = await asyncio.gather(*(run_one(r) for r in trace))
        wall_s = time.perf_counter() - t0
        row = summarize(list(done), wall_s)
        results["rates"][str(rate)] = row
        print(f"[vLLM Poisson rate={rate:.1f}] {row}")

    (RES / "online_poisson_vllm_8b.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def run_sglang_tight_vram() -> None:
    """Audit #8: Measure SGLang 0.5.18 exact Table 3 KV token capacity under 19.7 GiB HBM cap."""
    import re
    import subprocess

    os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")
    code = f"""
import sglang as sgl
llm = sgl.Engine(
    model_path={MODEL_8B!r}, dtype="bfloat16", attention_backend="triton",
    mem_fraction_static=0.308, log_level="info",
)
info = llm.get_server_info()
print("SGL_INFO_MAX_TOK:", info.get("max_total_num_tokens"))
llm.shutdown()
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ.copy())
    combined = p.stdout + "\n" + p.stderr
    max_toks = None
    kv_gib = None
    m1 = re.search(r"KV Cache is allocated\.\s*#tokens:\s*(\d+),\s*K size:\s*([\d.]+)\s*GB,\s*V size:\s*([\d.]+)\s*GB", combined)
    if m1:
        max_toks = int(m1.group(1))
        kv_gib = round(float(m1.group(2)) + float(m1.group(3)), 2)
    m2 = re.search(r"SGL_INFO_MAX_TOK:\s*(\d+)", combined)
    if max_toks is None and m2:
        max_toks = int(m2.group(1))
    res = {
        "engine": "SGLang 0.5.18 (Triton)",
        "model": MODEL_8B,
        "gpu": f"node11-cf HCU {os.environ['HIP_VISIBLE_DEVICES']} (K500SM_AI, 300W, 63.98 GiB)",
        "hbm_cap_gb": 19.7,
        "mem_fraction_static": 0.308,
        "available_kv_cache_gib": kv_gib,
        "kv_capacity_tokens": max_toks,
        "returncode": p.returncode,
    }
    print("[SGLang 19.7 GiB Tight-VRAM]", json.dumps(res, indent=2))
    if max_toks is None:
        print(combined[-2000:])
        raise RuntimeError("Could not parse SGLang KV token capacity under 19.7 GiB cap")
    (RES / "sglang_tight_vram_19_7g.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["timelyrt", "sglang", "vllm", "sglang_tight"])
    args = ap.parse_args()
    if args.engine == "timelyrt":
        run_timelyrt()
    elif args.engine == "sglang":
        asyncio.run(_run_sglang_async())
    elif args.engine == "vllm":
        asyncio.run(_run_vllm_async())
    elif args.engine == "sglang_tight":
        run_sglang_tight_vram()


if __name__ == "__main__":
    main()
