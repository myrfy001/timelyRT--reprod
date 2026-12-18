#!/usr/bin/env python3
"""Fair Symmetric Three-Way Online Poisson Arrival (Fig. 8, Round 3 P0-3) & Table 3 SGLang 19.7 GiB Check.

Runs the EXACT SAME deterministic variable-length Poisson arrival trace (seed=2026,
in_len in [64, 384], out_len in [32, 160], 24 requests per rate) at 3 arrival rates
(2.0, 4.0, 8.0 req/s) under matched 41.6 GiB physical HBM pool on 300W HCU 0 across:
  - TimelyRT (`--engine timelyrt`, same physical node HCU 0, hbm_cap_gb=41.6)
  - SGLang 0.5.18 (`--engine sglang`, same physical node HCU 0, mem_fraction_static=0.65)
  - vLLM 0.18.1 (`--engine vllm`, same physical node HCU 0, gpu_memory_utilization=0.65)

Round 3 P0-3 Symmetry Guarantee:
  - ALL THREE engines execute an IDENTICAL multi-concurrency variable-length warmup trace
    (16 requests, rate=8.0 req/s, in_len in [64, 384], out_len=20, disjoint token IDs 40000+)
    BEFORE timing rate=2.0, 4.0, 8.0, eliminating cold Triton JIT spikes at rate=2.0!
  - ALL THREE engines record per-request greedy output token prefixes (first 16 tokens x 72 requests)
    so `--engine compare` reports exact 3-way greedy output parity alongside TTFT/TPOT/throughput!
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import random
import socket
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


def build_symmetric_warmup_trace(num_reqs: int = 16, seed: int = 9999) -> list[dict]:
    """Disjoint mixed-length multi-concurrency warmup trace run identically by ALL 3 engines."""
    rng = random.Random(seed)
    t_arr = 0.0
    reqs = []
    for i in range(num_reqs):
        t_arr += rng.expovariate(8.0)
        in_len = rng.randint(64, 384)
        out_len = 20
        prompt_ids = [40000 + ((i * 23 + j * 37) % 25000) for j in range(in_len)]
        reqs.append({"idx": i, "arr_s": t_arr, "prompt_ids": prompt_ids, "in_len": in_len, "out_len": out_len})
    return reqs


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
    completed_sorted = sorted(completed, key=lambda r: r["idx"])
    ttfts = sorted(r["ttft_ms"] for r in completed_sorted)
    tpots = sorted(r["tpot_ms"] for r in completed_sorted)
    tot_toks = sum(r["gen_toks"] for r in completed_sorted)
    return {
        "num_requests": len(completed_sorted),
        "total_output_tokens": tot_toks,
        "wall_s": round(wall_s, 2),
        "output_tput_tok_s": round(tot_toks / max(1e-6, wall_s), 1),
        "p50_ttft_ms": round(ttfts[len(ttfts) // 2], 2),
        "p95_ttft_ms": round(ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))], 2),
        "p50_tpot_ms": round(tpots[len(tpots) // 2], 2),
        "p95_tpot_ms": round(tpots[min(len(tpots) - 1, int(len(tpots) * 0.95))], 2),
        "token_prefixes_16": [r.get("toks_full", [])[:16] for r in completed_sorted],
        "full_token_seqs": [r.get("toks_full", []) for r in completed_sorted],
    }


def _run_timelyrt_trace(eng, trace: list[dict]) -> tuple[list[dict], float]:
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
            # III-3 Fix: Strictly anchor TTFT start to client scheduled arrival time `t0 + r["arr_s"]`!
            active[sid] = {
                "idx": r["idx"], "arr_abs_t": t0 + r["arr_s"], "first_t": None,
                "toks": 0, "max_new": r["out_len"], "tok_ids": [],
            }
            next_i += 1
        if not active:
            if next_i < len(trace):
                slp = max(0.0, trace[next_i]["arr_s"] - (time.perf_counter() - t0))
                if slp > 0:
                    time.sleep(min(slp, 0.005))
            continue
        pairs, _ = eng.step()
        now_t = time.perf_counter()
        for sid, tok in pairs:
            if sid not in active:
                continue
            st = active[sid]
            if st["first_t"] is None:
                st["first_t"] = now_t
            st["toks"] += 1
            st["tok_ids"].append(int(tok))
            if st["toks"] >= st["max_new"]:
                ttft_ms = max(0.0, (st["first_t"] - st["arr_abs_t"]) * 1000.0)
                dec_ms = max(0.0, (now_t - st["first_t"]) * 1000.0)
                tpot_ms = dec_ms / max(1, st["toks"] - 1)
                done.append({
                    "idx": st["idx"], "ttft_ms": ttft_ms, "tpot_ms": tpot_ms,
                    "gen_toks": st["toks"], "toks_full": st["tok_ids"],
                })
                del active[sid]
    return done, time.perf_counter() - t0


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
    # Startup decode HIP Graph pre-capture (B=1..24), matching SGLang's 36 & vLLM's 54 startup graphs
    for b in range(1, 25):
        _ = eng.generate_batch([[35000 + b * 13 + i * 7 + j for j in range(16)] for i in range(b)], 3)
        eng.clear_prefix_cache()
    # Symmetric multi-concurrency warmup trace (IDENTICAL to SGLang & vLLM!)
    warm_trace = build_symmetric_warmup_trace()
    _run_timelyrt_trace(eng, warm_trace)
    eng.clear_prefix_cache()

    results = {
        "engine": "TimelyRT (C++20/HIP, 41.6 GiB cap)",
        "gpu": f"{socket.gethostname()} HCU {os.environ['HIP_VISIBLE_DEVICES']}",
        "ttft_anchor": "client_scheduled_arrival_t0_plus_arr_s",
        "max_num_batched_tokens": 1024,
        "detokenize": False,
        "symmetric_warmup": "16-req mixed-length (64..384 in, 20 out) @ 8.0 req/s",
        "rates": {},
    }
    for rate in (2.0, 4.0, 8.0):
        eng.clear_prefix_cache()
        ab0 = eng.alloc_breakdown()
        trace = build_poisson_trace(rate)
        done, wall_s = _run_timelyrt_trace(eng, trace)
        ab1 = eng.alloc_breakdown()
        row = summarize(done, wall_s)
        row["step_heap_allocs"] = ab1["total"] - ab0["total"]
        row["timelyrt_host_sched_allocs"] = ab1["timelyrt_host_sched"] - ab0["timelyrt_host_sched"]
        row["vendor_hip_runtime_allocs"] = ab1["vendor_hip"] - ab0["vendor_hip"]
        row["vendor_blas_step_heap_allocs"] = ab1["vendor_blas"] - ab0["vendor_blas"]
        row["vendor_blas_lt_calls"] = ab1["vendor_blas_lt_calls"] - ab0["vendor_blas_lt_calls"]
        row["vendor_blas_fallback_calls"] = ab1["vendor_blas_fallback_calls"] - ab0["vendor_blas_fallback_calls"]
        results["rates"][str(rate)] = row
        print(
            f"[TimelyRT Poisson rate={rate:.1f}] tput={row['output_tput_tok_s']} | "
            f"p50/p95 TTFT={row['p50_ttft_ms']}/{row['p95_ttft_ms']}ms | "
            f"p50/p95 TPOT={row['p50_tpot_ms']}/{row['p95_tpot_ms']}ms | "
            f"allocs={row['step_heap_allocs']} (timely_host={row['timelyrt_host_sched_allocs']}, "
            f"dtk_hip={row['vendor_hip_runtime_allocs']}, dtk_blas={row['vendor_blas_step_heap_allocs']}, "
            f"lt={row['vendor_blas_lt_calls']}, fb={row['vendor_blas_fallback_calls']})"
        )

    eng.close()
    (RES / "online_poisson_timelyrt_8b.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


async def _run_sglang_trace(llm, trace: list[dict]) -> tuple[list[dict], float]:
    t0 = time.perf_counter()

    async def run_one(r: dict) -> dict:
        arr_abs_t = t0 + r["arr_s"]
        delay = arr_abs_t - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        first_t = None
        gen_toks = 0
        out_ids: list[int] = []
        sp = {"temperature": 0.0, "max_new_tokens": r["out_len"], "ignore_eos": True}
        stream = await llm.async_generate(input_ids=r["prompt_ids"], sampling_params=sp, stream=True)
        async for chunk in stream:
            if first_t is None:
                first_t = time.perf_counter()
            gen_toks = int(chunk["meta_info"]["completion_tokens"])
            if "output_ids" in chunk and chunk["output_ids"]:
                out_ids = [int(x) for x in chunk["output_ids"]]
        end_t = time.perf_counter()
        first_t = first_t or end_t
        return {
            "idx": r["idx"],
            "ttft_ms": max(0.0, (first_t - arr_abs_t) * 1000.0),
            "tpot_ms": max(0.0, (end_t - first_t) * 1000.0) / max(1, gen_toks - 1),
            "gen_toks": gen_toks,
            "toks_full": out_ids,
        }

    done = await asyncio.gather(*(run_one(r) for r in trace))
    return list(done), time.perf_counter() - t0


async def _run_sglang_async() -> None:
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")
    import sglang as sgl

    llm = sgl.Engine(
        model_path=MODEL_8B, dtype="bfloat16", attention_backend="triton",
        mem_fraction_static=0.65, disable_radix_cache=True,
        chunked_prefill_size=1024, skip_tokenizer_init=True, log_level="error",
    )
    # Symmetric multi-concurrency warmup trace (IDENTICAL to TimelyRT & vLLM, eliminates cold Triton JIT!)
    warm_trace = build_symmetric_warmup_trace()
    await _run_sglang_trace(llm, warm_trace)

    results = {
        "engine": "SGLang 0.5.18 (Triton, 41.6 GiB cap)",
        "gpu": f"{socket.gethostname()} HCU {os.environ['HIP_VISIBLE_DEVICES']}",
        "ttft_anchor": "client_scheduled_arrival_t0_plus_arr_s",
        "max_num_batched_tokens": 1024,
        "detokenize": False,
        "symmetric_warmup": "16-req mixed-length (64..384 in, 20 out) @ 8.0 req/s",
        "rates": {},
    }
    for rate in (2.0, 4.0, 8.0):
        trace = build_poisson_trace(rate)
        done, wall_s = await _run_sglang_trace(llm, trace)
        row = summarize(done, wall_s)
        results["rates"][str(rate)] = row
        print(f"[SGLang Poisson rate={rate:.1f}] tput={row['output_tput_tok_s']} | p50/p95 TTFT={row['p50_ttft_ms']}/{row['p95_ttft_ms']}ms | p50/p95 TPOT={row['p50_tpot_ms']}/{row['p95_tpot_ms']}ms")

    (RES / "online_poisson_sglang_8b.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    llm.shutdown()


async def _run_vllm_trace(engine, trace: list[dict], tag: str) -> tuple[list[dict], float]:
    from vllm import SamplingParams

    t0 = time.perf_counter()

    async def run_one(r: dict) -> dict:
        arr_abs_t = t0 + r["arr_s"]
        delay = arr_abs_t - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        first_t = None
        gen_toks = 0
        out_ids: list[int] = []
        sp = SamplingParams(temperature=0.0, max_tokens=r["out_len"], ignore_eos=True, detokenize=False)
        async for out in engine.generate({"prompt_token_ids": r["prompt_ids"]}, sp, f"{tag}_{r['idx']}"):
            if first_t is None and out.outputs and len(out.outputs[0].token_ids) > 0:
                first_t = time.perf_counter()
            if out.outputs:
                tids = out.outputs[0].token_ids
                gen_toks = len(tids)
                out_ids = [int(x) for x in tids]
        end_t = time.perf_counter()
        first_t = first_t or end_t
        return {
            "idx": r["idx"],
            "ttft_ms": max(0.0, (first_t - arr_abs_t) * 1000.0),
            "tpot_ms": max(0.0, (end_t - first_t) * 1000.0) / max(1, gen_toks - 1),
            "gen_toks": gen_toks,
            "toks_full": out_ids,
        }

    done = await asyncio.gather(*(run_one(r) for r in trace))
    return list(done), time.perf_counter() - t0


async def _run_vllm_async() -> None:
    os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    engine_args = AsyncEngineArgs(
        model=MODEL_8B, dtype="bfloat16", gpu_memory_utilization=0.65,
        enable_prefix_caching=False, max_model_len=2048,
        max_num_batched_tokens=1024,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    # Symmetric multi-concurrency warmup trace (IDENTICAL to TimelyRT & SGLang!)
    warm_trace = build_symmetric_warmup_trace()
    await _run_vllm_trace(engine, warm_trace, "warm")

    results = {
        "engine": "vLLM 0.18.1 (vllm_hcu, 41.6 GiB cap)",
        "gpu": f"{socket.gethostname()} HCU {os.environ['HIP_VISIBLE_DEVICES']}",
        "ttft_anchor": "client_scheduled_arrival_t0_plus_arr_s",
        "max_num_batched_tokens": 1024,
        "detokenize": False,
        "symmetric_warmup": "16-req mixed-length (64..384 in, 20 out) @ 8.0 req/s",
        "rates": {},
    }
    for rate in (2.0, 4.0, 8.0):
        trace = build_poisson_trace(rate)
        done, wall_s = await _run_vllm_trace(engine, trace, f"r{rate}")
        row = summarize(done, wall_s)
        results["rates"][str(rate)] = row
        print(f"[vLLM Poisson rate={rate:.1f}] tput={row['output_tput_tok_s']} | p50/p95 TTFT={row['p50_ttft_ms']}/{row['p95_ttft_ms']}ms | p50/p95 TPOT={row['p50_tpot_ms']}/{row['p95_tpot_ms']}ms")

    (RES / "online_poisson_vllm_8b.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def run_compare_parity() -> None:
    tr = json.loads((RES / "online_poisson_timelyrt_8b.json").read_text(encoding="utf-8"))
    sg = json.loads((RES / "online_poisson_sglang_8b.json").read_text(encoding="utf-8"))
    vl = json.loads((RES / "online_poisson_vllm_8b.json").read_text(encoding="utf-8"))

    summary = {
        "nodes": {"timelyrt": tr.get("gpu"), "sglang": sg.get("gpu"), "vllm": vl.get("gpu")},
        "ttft_anchor": tr.get("ttft_anchor", "client_scheduled_arrival_t0_plus_arr_s"),
        "rates": {},
    }
    tot_reqs = 0
    tr_sg_exact_tok0 = 0
    tr_vl_exact_tok0 = 0
    sg_vl_exact_tok0 = 0
    tr_sg_tok_match = 0
    tr_vl_tok_match = 0
    tot_toks = 0
    tr_sg_full_tok_match = 0
    tr_vl_full_tok_match = 0
    sg_vl_full_tok_match = 0
    tot_full_toks = 0
    tr_sg_full_req_exact = 0
    tr_vl_full_req_exact = 0
    sg_vl_full_req_exact = 0

    for rate in ("2.0", "4.0", "8.0"):
        p_tr = tr["rates"][rate].get("token_prefixes_16", [])
        p_sg = sg["rates"][rate].get("token_prefixes_16", [])
        p_vl = vl["rates"][rate].get("token_prefixes_16", [])
        f_tr = tr["rates"][rate].get("full_token_seqs", p_tr)
        f_sg = sg["rates"][rate].get("full_token_seqs", p_sg)
        f_vl = vl["rates"][rate].get("full_token_seqs", p_vl)
        n = min(len(p_tr), len(p_sg), len(p_vl))
        for i in range(n):
            tot_reqs += 1
            a, b, c = p_tr[i], p_sg[i], p_vl[i]
            if a and b and a[0] == b[0]:
                tr_sg_exact_tok0 += 1
            if a and c and a[0] == c[0]:
                tr_vl_exact_tok0 += 1
            if b and c and b[0] == c[0]:
                sg_vl_exact_tok0 += 1
            m = min(len(a), len(b), len(c))
            tot_toks += m
            for k in range(m):
                if a[k] == b[k]:
                    tr_sg_tok_match += 1
                if a[k] == c[k]:
                    tr_vl_tok_match += 1
            fa, fb, fc = f_tr[i], f_sg[i], f_vl[i]
            fm = min(len(fa), len(fb), len(fc))
            tot_full_toks += fm
            if fa and fa == fb:
                tr_sg_full_req_exact += 1
            if fa and fa == fc:
                tr_vl_full_req_exact += 1
            if fb and fb == fc:
                sg_vl_full_req_exact += 1
            for k in range(fm):
                if fa[k] == fb[k]:
                    tr_sg_full_tok_match += 1
                if fa[k] == fc[k]:
                    tr_vl_full_tok_match += 1
                if fb[k] == fc[k]:
                    sg_vl_full_tok_match += 1
        summary["rates"][rate] = {
            "timelyrt_p95_ttft_ms": tr["rates"][rate]["p95_ttft_ms"],
            "sglang_p95_ttft_ms": sg["rates"][rate]["p95_ttft_ms"],
            "vllm_p95_ttft_ms": vl["rates"][rate]["p95_ttft_ms"],
            "timelyrt_tput": tr["rates"][rate]["output_tput_tok_s"],
            "sglang_tput": sg["rates"][rate]["output_tput_tok_s"],
            "vllm_tput": vl["rates"][rate]["output_tput_tok_s"],
            "timelyrt_step_heap_allocs": tr["rates"][rate].get("step_heap_allocs"),
            "timelyrt_host_sched_allocs": tr["rates"][rate].get("timelyrt_host_sched_allocs"),
            "timelyrt_vendor_hip_runtime_allocs": tr["rates"][rate].get("vendor_hip_runtime_allocs"),
            "timelyrt_vendor_blas_step_heap_allocs": tr["rates"][rate].get("vendor_blas_step_heap_allocs"),
            "timelyrt_vendor_blas_lt_calls": tr["rates"][rate].get("vendor_blas_lt_calls"),
            "timelyrt_vendor_blas_fallback_calls": tr["rates"][rate].get("vendor_blas_fallback_calls"),
        }

    summary["greedy_parity_across_72_requests"] = {
        "total_requests": tot_reqs,
        "total_full_tokens_compared": tot_full_toks,
        "first_token_match_timely_vs_sglang_pct": round(100.0 * tr_sg_exact_tok0 / max(1, tot_reqs), 2),
        "first_token_match_timely_vs_vllm_pct": round(100.0 * tr_vl_exact_tok0 / max(1, tot_reqs), 2),
        "first_token_match_sglang_vs_vllm_pct": round(100.0 * sg_vl_exact_tok0 / max(1, tot_reqs), 2),
        "prefix16_token_match_timely_vs_sglang_pct": round(100.0 * tr_sg_tok_match / max(1, tot_toks), 2),
        "prefix16_token_match_timely_vs_vllm_pct": round(100.0 * tr_vl_tok_match / max(1, tot_toks), 2),
        "full_seq_token_match_timely_vs_sglang_pct": round(100.0 * tr_sg_full_tok_match / max(1, tot_full_toks), 2),
        "full_seq_token_match_timely_vs_vllm_pct": round(100.0 * tr_vl_full_tok_match / max(1, tot_full_toks), 2),
        "full_seq_token_match_sglang_vs_vllm_pct": round(100.0 * sg_vl_full_tok_match / max(1, tot_full_toks), 2),
        "full_seq_exact_req_timely_vs_sglang_pct": round(100.0 * tr_sg_full_req_exact / max(1, tot_reqs), 2),
        "full_seq_exact_req_timely_vs_vllm_pct": round(100.0 * tr_vl_full_req_exact / max(1, tot_reqs), 2),
        "full_seq_exact_req_sglang_vs_vllm_pct": round(100.0 * sg_vl_full_req_exact / max(1, tot_reqs), 2),
    }
    print(json.dumps(summary, indent=2))
    (RES / "online_poisson_3way_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_sglang_tight_vram() -> None:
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
        "gpu": f"{socket.gethostname()} HCU {os.environ['HIP_VISIBLE_DEVICES']} (K500SM_AI, 63.98 GiB)",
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
    ap.add_argument("--engine", required=True, choices=["timelyrt", "sglang", "vllm", "sglang_tight", "compare"])
    args = ap.parse_args()
    if args.engine == "timelyrt":
        run_timelyrt()
    elif args.engine == "sglang":
        asyncio.run(_run_sglang_async())
    elif args.engine == "vllm":
        asyncio.run(_run_vllm_async())
    elif args.engine == "sglang_tight":
        run_sglang_tight_vram()
    elif args.engine == "compare":
        run_compare_parity()


if __name__ == "__main__":
    main()
