#!/usr/bin/env python3
"""Fair SGLang 0.5.18 TP=2 baseline on K500SM (HCU 2 + HCU 3, Qwen3-8B) for Audit #4."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "2,3"
os.environ.pop("ROCR_VISIBLE_DEVICES", None)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sglang as sgl
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL = "/models/Qwen3-8B"


def make_unique_prompts(tok, n: int, prompt_len: int, salt: int) -> list[str]:
    base_words = [
        "quantum", "compiler", "pipeline", "memory", "kernel", "schedule",
        "latency", "throughput", "tensor", "attention", "cache", "stream",
        "hardware", "register", "bandwidth", "matrix", "vector", "routing",
    ]
    out = []
    for i in range(n):
        words = [base_words[(i * 7 + j * 13 + salt * 31) % len(base_words)] for j in range(prompt_len * 2)]
        ids = tok.encode(" ".join(words), add_special_tokens=False)[:prompt_len]
        out.append(tok.decode(ids, skip_special_tokens=True))
    return out


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    llm = sgl.Engine(
        model_path=MODEL,
        tp_size=2,
        dtype="bfloat16",
        attention_backend="triton",
        disable_radix_cache=True,
        mem_fraction_static=0.78,
        log_level="error",
    )
    sp = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}
    # Warmup with unique dummy prompts
    _ = llm.generate(make_unique_prompts(tok, 8, 128, salt=9001), {"temperature": 0.0, "max_new_tokens": 16, "ignore_eos": True})

    res = {
        "engine": "SGLang 0.5.18 (tp_size=2, disable_radix_cache=True)",
        "model": MODEL,
        "gpus": "node11-cf HCU 2 + HCU 3 (K500SM_AI, 100W symmetric cap)",
        "cold_unique": {},
    }
    for idx, c in enumerate([1, 8, 32, 64]):
        prompts = make_unique_prompts(tok, c, 256, salt=700 + idx)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gen_toks = sum(o["meta_info"]["completion_tokens"] for o in outs)
        tput = gen_toks / (elapsed_ms / 1000.0)
        res["cold_unique"][str(c)] = {
            "total_ms": round(elapsed_ms, 2),
            "output_tokens": int(gen_toks),
            "output_tput_tok_s": round(tput, 1),
            "avg_step_ms": round(elapsed_ms / max(1, 128), 2),
        }
        print(f"[SGLang TP=2 Qwen3-8B] C={c:2d}: {tput:7.1f} tok/s ({elapsed_ms:.1f} ms)")

    llm.shutdown()
    out_path = ROOT / "logs/results/sglang_tp2_baseline_8b.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
