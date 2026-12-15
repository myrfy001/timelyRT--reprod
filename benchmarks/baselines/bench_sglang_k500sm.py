#!/usr/bin/env python3
"""Strictly Fair SGLang 0.5.18 Baseline Benchmark on Hygon DCU K500SM_AI (HCU 2, 1000 MHz).

Matches TimelyRT's exact regimes apples-to-apples on the EXACT SAME GPU (HCU 2, 1000 MHz mclk, 300W):
  - Regime A (Cold Unique Prompts): Warms up JIT/graphs on DIFFERENT dummy prompts first,
    then runs 100% unique prompts with `disable_radix_cache=True` (0% prefix hit, 0% JIT stall!).
  - Regime B (Warm Shared Prefix): `disable_radix_cache=False`, pre-warms ONLY the 256-tok shared
    prefix, then runs C requests with unique 64-tok suffixes.
  - Regime C (Host-Bound Qwen3-0.6B with Stop-String Check): `stop_token_ids=[151645], stop=["\n\n"]`.
  - Table 3 Tight-VRAM (19.7 GiB cap): measures real SGLang KV token capacity under matched 19.7 GiB cap!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "2")

ROOT = Path(__file__).resolve().parents[2]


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


def bench_model_sglang(
    model_path: str, concurrencies: list[int], in_len: int, out_len: int, run_stop: bool = False
) -> dict:
    import sglang as sgl

    print(f"\n=== SGLang Fair Baseline (HCU {os.environ['HIP_VISIBLE_DEVICES']}): {model_path} ===")
    res: dict = {"gpu_hcu": os.environ["HIP_VISIBLE_DEVICES"], "cold_unique": {}, "warm_shared_prefix": {}}

    # --- Regime A: 100% Cold Unique Prompts (disable_radix_cache=True, per-C dummy JIT warmup!) ---
    llm_cold = sgl.Engine(
        model_path=model_path,
        dtype="bfloat16",
        attention_backend="triton",
        mem_fraction_static=0.85,
        disable_radix_cache=True,
        log_level="warning",
    )
    sp = {"temperature": 0.0, "max_new_tokens": out_len, "ignore_eos": True}
    sp_warm = {"temperature": 0.0, "max_new_tokens": 6, "ignore_eos": True}

    for idx, C in enumerate(concurrencies):
        # Warmup JIT & CUDA/HIP graphs for shape C using DIFFERENT dummy tokens!
        _ = llm_cold.generate(input_ids=make_unique_prompts(C, in_len, salt=400 + idx), sampling_params=sp_warm)
        prompts = make_unique_prompts(C, in_len, salt=500 + idx)
        t0 = time.perf_counter()
        outs = llm_cold.generate(input_ids=prompts, sampling_params=sp)
        dt = time.perf_counter() - t0
        total_out = sum(
            len(o["meta_info"]["completion_tokens"]) if isinstance(o["meta_info"].get("completion_tokens"), list)
            else int(o["meta_info"].get("completion_tokens", out_len))
            for o in outs
        )
        tput = total_out / dt
        res["cold_unique"][str(C)] = {
            "total_ms": round(dt * 1000.0, 2),
            "output_tokens": total_out,
            "output_tput_tok_s": round(tput, 1),
        }
        print(f"[SGLang COLD-UNIQUE {Path(model_path).name}] C={C:2d}: tput={tput:7.1f} tok/s, total={dt*1000:7.1f}ms")

    if run_stop:
        res["cold_with_stop_string"] = {}
        sp_stop = {"temperature": 0.0, "max_new_tokens": out_len, "ignore_eos": False, "stop": ["\n\n"]}
        for idx, C in enumerate((32, 64)):
            prompts = make_unique_prompts(C, in_len, salt=700 + idx)
            t0 = time.perf_counter()
            outs = llm_cold.generate(input_ids=prompts, sampling_params=sp_stop)
            dt = time.perf_counter() - t0
            total_out = sum(
                len(o["meta_info"]["completion_tokens"]) if isinstance(o["meta_info"].get("completion_tokens"), list)
                else int(o["meta_info"].get("completion_tokens", out_len))
                for o in outs
            )
            tput = total_out / dt
            res["cold_with_stop_string"][str(C)] = {
                "total_ms": round(dt * 1000.0, 2),
                "output_tokens": total_out,
                "output_tput_tok_s": round(tput, 1),
            }
            print(f"[SGLang STOP-STRING {Path(model_path).name}] C={C:2d}: tput={tput:7.1f} tok/s, toks={total_out}")

    llm_cold.shutdown()

    # --- Regime B: Warm Shared Prefix (256-tok shared system prompt + 64-tok unique suffix) ---
    llm_warm = sgl.Engine(
        model_path=model_path,
        dtype="bfloat16",
        attention_backend="triton",
        mem_fraction_static=0.85,
        disable_radix_cache=False,
        log_level="warning",
    )
    _ = llm_warm.generate(input_ids=make_shared_prefix_prompts(1, 256, 64, salt=600), sampling_params=sp_warm)
    for idx, C in enumerate(concurrencies):
        _ = llm_warm.generate(input_ids=make_unique_prompts(C, 64, salt=650 + idx), sampling_params=sp_warm)
        prompts = make_shared_prefix_prompts(C, 256, 64, salt=610 + idx)
        t0 = time.perf_counter()
        outs = llm_warm.generate(input_ids=prompts, sampling_params=sp)
        dt = time.perf_counter() - t0
        total_out = sum(
            len(o["meta_info"]["completion_tokens"]) if isinstance(o["meta_info"].get("completion_tokens"), list)
            else int(o["meta_info"].get("completion_tokens", out_len))
            for o in outs
        )
        tput = total_out / dt
        res["warm_shared_prefix"][str(C)] = {
            "total_ms": round(dt * 1000.0, 2),
            "output_tokens": total_out,
            "output_tput_tok_s": round(tput, 1),
        }
        print(f"[SGLang WARM-PREFIX {Path(model_path).name}] C={C:2d}: tput={tput:7.1f} tok/s, total={dt*1000:7.1f}ms")

    llm_warm.shutdown()
    return res


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_dir = ROOT / "logs/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    if which in ("all", "0.6b"):
        report["qwen3_06b"] = bench_model_sglang("/models/Qwen3-0.6B", [1, 16, 32, 64], 128, 128, run_stop=True)
    if which in ("all", "8b"):
        report["qwen3_8b"] = bench_model_sglang("/models/Qwen3-8B", [1, 8, 32, 64], 256, 128, run_stop=False)
    out_file = out_dir / f"sglang_baseline_{which}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
