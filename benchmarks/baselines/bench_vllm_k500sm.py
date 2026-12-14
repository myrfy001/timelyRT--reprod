#!/usr/bin/env python3
"""Reproducible vLLM 0.18.1 Baseline Benchmark on Hygon DCU K500SM_AI (HCU 0).

Runs vLLM on the EXACT SAME K500SM_AI hardware and EXACT SAME prompts/lengths as TimelyRT & SGLang:
  1. Qwen3-0.6B host-bound at concurrencies C = 1, 16, 32, 64 (128 input, 128 output tokens, greedy).
  2. Qwen3-8B dense at concurrencies C = 1, 8, 32, 64 (256 input, 128 output tokens, greedy).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")


def make_prompts(batch: int, seq_len: int) -> list[list[int]]:
    base = [9707, 11, 358, 1079, 264, 11190, 1495, 311, 2268, 279, 2768, 315, 2948, 304, 1526, 25]
    return [[base[(i + j) % len(base)] + (i % 7) for j in range(seq_len)] for i in range(batch)]


def bench_model_vllm(model_path: str, concurrencies: list[int], in_len: int, out_len: int) -> dict:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    print(f"\n=== vLLM Baseline: {model_path} ===")
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.65,
        max_model_len=2048,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=out_len, ignore_eos=True)

    # Warmup
    _ = llm.generate([TokensPrompt(prompt_token_ids=p) for p in make_prompts(1, 32)], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True), use_tqdm=False)

    res = {}
    for C in concurrencies:
        prompts = [TokensPrompt(prompt_token_ids=p) for p in make_prompts(C, in_len)]
        # Warmup this concurrency shape (eliminates one-time Triton JIT compile stall)
        _ = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True), use_tqdm=False)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        total_out = sum(len(o.outputs[0].token_ids) for o in outs)
        tput = total_out / dt
        res[str(C)] = {
            "total_ms": round(dt * 1000.0, 2),
            "output_tokens": total_out,
            "output_tput_tok_s": round(tput, 1),
            "avg_ms_per_out_tok": round((dt * 1000.0) / max(1, out_len), 2),
        }
        print(f"[vLLM {Path(model_path).name}] C={C:2d}: tput={tput:7.1f} tok/s, total={dt*1000:7.1f}ms")

    del llm
    import gc, torch
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("logs/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    if which in ("all", "0.6b"):
        report["qwen3_06b"] = bench_model_vllm("/models/Qwen3-0.6B", [1, 16, 32, 64], 128, 128)
    if which in ("all", "8b"):
        report["qwen3_8b"] = bench_model_vllm("/models/Qwen3-8B", [1, 8, 32, 64], 256, 128)
    out_file = out_dir / f"vllm_baseline_{which}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
