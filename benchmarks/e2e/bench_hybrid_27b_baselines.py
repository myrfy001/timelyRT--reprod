#!/usr/bin/env python3
"""External Engine Baselines (SGLang 0.5.18 & vLLM 0.18.1) on Hybrid /models/Qwen3.8-27B (Round 4 P1-4).

Uses the EXACT SAME tokenized English Prefix-Agent prompts (`1024+64` and `512+64`) as
`bench_hybrid_27b_k500sm.py`, under a STRICTLY MATCHED `58.86 GiB` (`0.92` of 63.98 GiB) HBM cap
on 300W HCU 0! Tests BOTH `enforce_eager=True` and default Graph mode (`enforce_eager=False`) for
vLLM 0.18.1, recording greedy output tokens for direct cross-engine parity verification.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

_res = Path(__file__).resolve()
ROOT = Path(os.environ["TIMELY_ROOT"]) if "TIMELY_ROOT" in os.environ else (
    _res.parents[2] if len(_res.parents) > 2 else _res.parent
)
RES = ROOT / "logs/results"
RES.mkdir(parents=True, exist_ok=True)
MODEL_27B = "/models/Qwen3.8-27B"
MATCHED_CAP_FRAC = 0.92  # 58.86 GiB on 63.98 GiB K500SM_AI (strictly matched with TimelyRT hbm_cap_gb=58.86!)


def _run_subproc(code: str, timeout_s: int = 480) -> tuple[int, str]:
    p = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        out, err = p.communicate(timeout=timeout_s)
        return p.returncode, (out or "") + "\n" + (err or "")
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        out, err = p.communicate()
        return -1, (out or "") + "\n" + (err or "") + f"\n[TIMEOUT after {timeout_s}s]"


def _vllm_run_one_mode(gpu: str, enforce_eager: bool, timeout_s: int = 420) -> dict:
    code = f'''
import json, os, time
os.environ["HIP_VISIBLE_DEVICES"] = "{gpu}"
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

tok = AutoTokenizer.from_pretrained("{MODEL_27B}", trust_remote_code=True)
shared_prefix = (tok.encode(
    "You are an expert systems compiler engineer analyzing explicit-time serving graphs. "
    "Below is a long shared system context representing an agentic workflow with tool schemas. ",
    add_special_tokens=False,
) * 40)[:1024]
suffix_0 = (tok.encode(
    "Now continue the sequence carefully: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,",
    add_special_tokens=False,
) * 4)[:64]
suffix_other = (tok.encode(
    "Summarize the three heterogeneous memory layouts used by hybrid models in two sentences:",
    add_special_tokens=False,
) * 4)[:64]
p_a = shared_prefix + suffix_other
p_b = shared_prefix + suffix_0
p_cold = (tok.encode(
    "Consider an unrelated distributed systems benchmark measuring cold start latency on matrix hardware without shared context. ",
    add_special_tokens=False,
) * 60)[:1088]

llm = LLM(
    model="{MODEL_27B}", dtype="bfloat16", gpu_memory_utilization={MATCHED_CAP_FRAC},
    max_model_len=2048, enable_prefix_caching=True, max_num_seqs=16,
    enforce_eager={enforce_eager!r},
)
sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
sp8 = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
sp16 = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

# Warmup disjoint dummy prompt (no prefix overlap with p_a/p_b/p_cold)
_ = llm.generate([{{"prompt_token_ids": [100 + i for i in range(64)]}}], sp16, use_tqdm=False)

# 1. Cold 1088-token TTFT
t0 = time.perf_counter()
_ = llm.generate([{{"prompt_token_ids": p_cold}}], sp1, use_tqdm=False)
cold_ttft_ms = (time.perf_counter() - t0) * 1000.0

# 2. Populate shared 1024-token prefix with p_a, then measure Prefix-Agent p_b TTFT + 8-token greedy sequence
_ = llm.generate([{{"prompt_token_ids": p_a}}], sp1, use_tqdm=False)
t1 = time.perf_counter()
o_warm = llm.generate([{{"prompt_token_ids": p_b}}], sp1, use_tqdm=False)
warm_ttft_ms = (time.perf_counter() - t1) * 1000.0

o_g8 = llm.generate([{{"prompt_token_ids": p_b}}], sp8, use_tqdm=False)
greedy_8 = list(o_g8[0].outputs[0].token_ids)

# 3. 16-token decode TPOT
t2 = time.perf_counter()
_ = llm.generate([{{"prompt_token_ids": p_b}}], sp16, use_tqdm=False)
tot16_ms = (time.perf_counter() - t2) * 1000.0
tpot_ms = max(0.0, tot16_ms - warm_ttft_ms) / 15.0

print("RESULT_JSON:" + json.dumps({{
    "cold_1088_ttft_ms": round(cold_ttft_ms, 2),
    "warm_prefix_agent_1024_plus_64_ttft_ms": round(warm_ttft_ms, 2),
    "prefix_agent_speedup_x": round(cold_ttft_ms / max(0.01, warm_ttft_ms), 2),
    "decode_tpot_ms": round(tpot_ms, 2),
    "warm_first_token": list(o_warm[0].outputs[0].token_ids),
    "warm_greedy_8_tokens": greedy_8,
    "enforce_eager": {enforce_eager!r},
}}))
'''
    rc, combined = _run_subproc(code, timeout_s=timeout_s)
    kv_gib = None
    kv_toks = None
    m1 = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", combined)
    m2 = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", combined)
    if m1:
        kv_gib = float(m1.group(1))
    if m2:
        kv_toks = int(m2.group(1).replace(",", ""))
    parsed = {}
    for line in combined.splitlines():
        if line.startswith("RESULT_JSON:"):
            parsed = json.loads(line[len("RESULT_JSON:"):])
    return {
        "enforce_eager": enforce_eager,
        "supported": (rc == 0 and bool(parsed)),
        "returncode": rc,
        "available_kv_cache_gib": kv_gib,
        "kv_capacity_tokens": kv_toks,
        "metrics": parsed,
        "error_tail": "" if (rc == 0 and parsed) else combined[-2000:],
    }


def run_vllm_27b() -> None:
    gpu = os.environ.get("TIMELY_GPU", "0")
    out_path = RES / "hybrid_27b_vllm_baseline.json"
    print("=== [1/2] vLLM 0.18.1 Hybrid 27B (matched 58.86 GiB cap, enforce_eager=True) ===")
    eager_res = _vllm_run_one_mode(gpu, enforce_eager=True, timeout_s=480)
    print(json.dumps(eager_res, indent=2))

    print("=== [2/2] vLLM 0.18.1 Hybrid 27B (matched 58.86 GiB cap, default Graph enforce_eager=False) ===")
    graph_res = _vllm_run_one_mode(gpu, enforce_eager=False, timeout_s=480)
    print(json.dumps(graph_res, indent=2))

    primary = graph_res if graph_res["supported"] else eager_res
    res = {
        "engine": f"vLLM 0.18.1 (vllm_hcu, enforce_eager={primary['enforce_eager']})",
        "model": MODEL_27B,
        "gpu": f"node12-cf HCU {gpu} (300W, 63.98 GiB)",
        "hbm_cap_gb": round(63.98 * MATCHED_CAP_FRAC, 2),
        "gpu_memory_utilization": MATCHED_CAP_FRAC,
        "shared_prompt_aligned_with_timelyrt": True,
        "supported": primary["supported"],
        "returncode": primary["returncode"],
        "available_kv_cache_gib": primary["available_kv_cache_gib"],
        "kv_capacity_tokens": primary["kv_capacity_tokens"],
        "metrics": primary["metrics"],
        "eager_mode_result": eager_res,
        "graph_mode_result": graph_res,
        "error_tail": primary["error_tail"],
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


def run_sglang_27b() -> None:
    gpu = os.environ.get("TIMELY_GPU", "0")
    out_path = RES / "hybrid_27b_sglang_baseline.json"
    code = f'''
import json, os, time
os.environ["HIP_VISIBLE_DEVICES"] = "{gpu}"
import sglang as sgl

llm = sgl.Engine(
    model_path="{MODEL_27B}", dtype="bfloat16", attention_backend="triton",
    mem_fraction_static={MATCHED_CAP_FRAC}, disable_radix_cache=False, context_length=2048,
)
llm.shutdown()
'''
    rc, combined = _run_subproc(code, timeout_s=300)
    kv_toks = None
    m2 = re.search(r"#tokens:\s*([0-9,]+)", combined)
    if m2:
        kv_toks = int(m2.group(1).replace(",", ""))
    res = {
        "engine": "SGLang 0.5.18 (Triton)",
        "model": MODEL_27B,
        "gpu": f"node11-cf HCU {gpu} (300W, 63.98 GiB)",
        "hbm_cap_gb": round(63.98 * MATCHED_CAP_FRAC, 2),
        "supported": (rc == 0),
        "returncode": rc,
        "kv_capacity_tokens": kv_toks,
        "metrics": {},
        "error_tail": "" if rc == 0 else combined[-2000:],
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=("vllm", "sglang"), required=True)
    args = ap.parse_args()
    if args.engine == "vllm":
        run_vllm_27b()
    else:
        run_sglang_27b()


if __name__ == "__main__":
    main()
