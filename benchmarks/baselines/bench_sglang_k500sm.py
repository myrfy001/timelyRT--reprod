#!/usr/bin/env python3
"""Reproducible SGLang 0.5.18 Baseline Benchmark on Hygon DCU K500SM_AI.

Runs SGLang 0.5.18 offline/engine serving on the EXACT SAME K500SM_AI device and
EXACT SAME prompts/lengths as TimelyRT:
  1. Qwen3-8B at concurrencies C = 1, 8, 32, 64 (256 input, 128 output tokens, greedy).
  2. Qwen3-0.6B host-bound at concurrencies C = 1, 16, 32, 64 (128 input, 128 output tokens, greedy).
Captures output throughput (tok/s), latency, and working memory for direct apples-to-apples comparison.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def make_prompts(batch: int, seq_len: int) -> list[list[int]]:
    base = [9707, 11, 358, 1079, 264, 11190, 1495, 311, 2268, 279, 2768, 315, 2948, 304, 1526, 25]
    return [[base[(i + j) % len(base)] + (i % 7) for j in range(seq_len)] for i in range(batch)]


def bench_model_sglang(model_path: str, concurrencies: list[int], in_len: int, out_len: int) -> dict:
    import sglang as sgl

    print(f"\n=== SGLang Baseline: {model_path} ===")
    llm = sgl.Engine(
        model_path=model_path,
        dtype="bfloat16",
        attention_backend="triton",
        mem_fraction_static=0.85,
        disable_radix_cache=False,
        log_level="warning",
    )
    sampling = {"temperature": 0.0, "max_new_tokens": out_len, "ignore_eos": True}

    # Warmup
    _ = llm.generate(input_ids=make_prompts(1, 32), sampling_params={"temperature": 0.0, "max_new_tokens": 8, "ignore_eos": True})

    res = {}
    for C in concurrencies:
        prompts = make_prompts(C, in_len)
        t0 = time.perf_counter()
        outs = llm.generate(input_ids=prompts, sampling_params=sampling)
        dt = time.perf_counter() - t0
        total_out = sum(len(o["meta_info"]["completion_tokens"]) if isinstance(o["meta_info"].get("completion_tokens"), list) else int(o["meta_info"].get("completion_tokens", out_len)) for o in outs)
        tput = total_out / dt
        tpot_est = (dt * 1000.0) / max(1, out_len)
        res[str(C)] = {
            "total_ms": round(dt * 1000.0, 2),
            "output_tokens": total_out,
            "output_tput_tok_s": round(tput, 1),
            "avg_ms_per_out_tok": round(tpot_est, 2),
        }
        print(f"[SGLang {Path(model_path).name}] C={C:2d}: tput={tput:7.1f} tok/s, total={dt*1000:7.1f}ms")

    llm.shutdown()
    return res


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_dir = ROOT / "logs/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    if which in ("all", "0.6b"):
        report["qwen3_06b"] = bench_model_sglang("/models/Qwen3-0.6B", [1, 16, 32, 64], 128, 128)
    if which in ("all", "8b"):
        report["qwen3_8b"] = bench_model_sglang("/models/Qwen3-8B", [1, 8, 32, 64], 256, 128)
    out_file = out_dir / f"sglang_baseline_{which}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
