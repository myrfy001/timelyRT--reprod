#!/usr/bin/env python3
"""Strictly Fair vLLM 0.18.1 Baseline Benchmark on Hygon DCU K500SM_AI (HCU 0, 1000 MHz, 300W).

Matches TimelyRT & SGLang regimes apples-to-apples:
  - Regime A (Cold Unique Prompts): `enable_prefix_caching=False`, per-C dummy warmup (0% prefix hit, 0% JIT!).
  - Regime B (Warm Shared Prefix): `enable_prefix_caching=True`, pre-warms ONLY the 256-tok shared prefix.
  - Regime C (Host-Bound Qwen3-0.6B with Stop-String Check): `ignore_eos=False, stop=["\n\n"]`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")


def make_unique_prompts(batch: int, seq_len: int, salt: int = 0) -> list[list[int]]:
    out = []
    for i in range(batch):
        uid = salt * 1000 + i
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


def bench_model_vllm(
    model_path: str, concurrencies: list[int], in_len: int, out_len: int, run_stop: bool = False
) -> dict:
    import gc, torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    print(f"\n=== vLLM Fair Baseline (HCU {os.environ['HIP_VISIBLE_DEVICES']}): {model_path} ===")
    res: dict = {"gpu_hcu": os.environ["HIP_VISIBLE_DEVICES"], "cold_unique": {}, "warm_shared_prefix": {}}
    sp = SamplingParams(temperature=0.0, max_tokens=out_len, ignore_eos=True)
    sp_warm = SamplingParams(temperature=0.0, max_tokens=6, ignore_eos=True)

    # --- Regime A: 100% Cold Unique Prompts ---
    llm_cold = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.65,
        max_model_len=2048,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
    )
    for idx, C in enumerate(concurrencies):
        dummy = [TokensPrompt(prompt_token_ids=p) for p in make_unique_prompts(C, in_len, salt=400 + idx)]
        _ = llm_cold.generate(dummy, sp_warm, use_tqdm=False)
        prompts = [TokensPrompt(prompt_token_ids=p) for p in make_unique_prompts(C, in_len, salt=500 + idx)]
        t0 = time.perf_counter()
        outs = llm_cold.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        total_out = sum(len(o.outputs[0].token_ids) for o in outs)
        tput = total_out / dt
        res["cold_unique"][str(C)] = {
            "total_ms": round(dt * 1000.0, 2),
            "output_tokens": total_out,
            "output_tput_tok_s": round(tput, 1),
        }
        print(f"[vLLM COLD-UNIQUE {Path(model_path).name}] C={C:2d}: tput={tput:7.1f} tok/s, total={dt*1000:7.1f}ms")

    if run_stop:
        res["cold_with_stop_string"] = {}
        sp_stop = SamplingParams(temperature=0.0, max_tokens=out_len, ignore_eos=False, stop=["\n\n"])
        for idx, C in enumerate((32, 64)):
            prompts = [TokensPrompt(prompt_token_ids=p) for p in make_unique_prompts(C, in_len, salt=700 + idx)]
            t0 = time.perf_counter()
            outs = llm_cold.generate(prompts, sp_stop, use_tqdm=False)
            dt = time.perf_counter() - t0
            total_out = sum(len(o.outputs[0].token_ids) for o in outs)
            tput = total_out / dt
            res["cold_with_stop_string"][str(C)] = {
                "total_ms": round(dt * 1000.0, 2),
                "output_tokens": total_out,
                "output_tput_tok_s": round(tput, 1),
            }
            print(f"[vLLM STOP-STRING {Path(model_path).name}] C={C:2d}: tput={tput:7.1f} tok/s, toks={total_out}")

    del llm_cold
    gc.collect()
    torch.cuda.empty_cache()

    # --- Regime B: Warm Shared Prefix ---
    llm_warm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.65,
        max_model_len=2048,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
    )
    _ = llm_warm.generate([TokensPrompt(prompt_token_ids=p) for p in make_shared_prefix_prompts(1, 256, 64, salt=600)], sp_warm, use_tqdm=False)
    for idx, C in enumerate(concurrencies):
        prompts = [TokensPrompt(prompt_token_ids=p) for p in make_shared_prefix_prompts(C, 256, 64, salt=610 + idx)]
        t0 = time.perf_counter()
        outs = llm_warm.generate(prompts, sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        total_out = sum(len(o.outputs[0].token_ids) for o in outs)
        tput = total_out / dt
        res["warm_shared_prefix"][str(C)] = {
            "total_ms": round(dt * 1000.0, 2),
            "output_tokens": total_out,
            "output_tput_tok_s": round(tput, 1),
        }
        print(f"[vLLM WARM-PREFIX {Path(model_path).name}] C={C:2d}: tput={tput:7.1f} tok/s, total={dt*1000:7.1f}ms")

    del llm_warm
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("logs/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    if which in ("all", "0.6b"):
        report["qwen3_06b"] = bench_model_vllm("/models/Qwen3-0.6B", [1, 16, 32, 64], 128, 128, run_stop=True)
    if which in ("all", "8b"):
        report["qwen3_8b"] = bench_model_vllm("/models/Qwen3-8B", [1, 8, 32, 64], 256, 128, run_stop=False)
    out_file = out_dir / f"vllm_baseline_{which}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
