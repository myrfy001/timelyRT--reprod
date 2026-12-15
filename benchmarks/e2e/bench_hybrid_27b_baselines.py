#!/usr/bin/env python3
"""External Engine Baselines (SGLang 0.5.18 & vLLM 0.18.1) on Hybrid /models/Qwen3.8-27B (Round 3 Audit P1-4).

Measures real KV capacity, Cold 1024+64 TTFT, Warm Shared-Prefix (Prefix-Agent) TTFT,
and decode throughput on 300W HCU 0. If a framework does not support the Qwen3.5 GatedDeltaNet
hybrid architecture or OOMs on 64 GiB, captures the exact error message into JSON transparently.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

_res = Path(__file__).resolve()
ROOT = Path(os.environ["TIMELY_ROOT"]) if "TIMELY_ROOT" in os.environ else (
    _res.parents[2] if len(_res.parents) > 2 else _res.parent
)
RES = ROOT / "logs/results"
RES.mkdir(parents=True, exist_ok=True)
MODEL_27B = "/models/Qwen3.8-27B"


def build_prefix_agent_prompts() -> tuple[list[int], list[int], list[int]]:
    prefix_1024 = [500 + ((i * 29 + 7) % 20000) for i in range(1024)]
    suffix_a = [21000 + ((i * 13 + 3) % 5000) for i in range(64)]
    suffix_b = [27000 + ((i * 19 + 5) % 5000) for i in range(64)]
    return prefix_1024, prefix_1024 + suffix_a, prefix_1024 + suffix_b


def _run_subproc(code: str, timeout_s: int = 600) -> tuple[int, str]:
    import signal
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


def run_vllm_27b() -> None:
    gpu = os.environ.get("TIMELY_GPU", "0")
    out_path = RES / "hybrid_27b_vllm_baseline.json"
    code = f'''
import json, os, time
os.environ["HIP_VISIBLE_DEVICES"] = "{gpu}"
from vllm import LLM, SamplingParams

prefix = [500 + ((i * 29 + 7) % 20000) for i in range(1024)]
p_a = prefix + [21000 + ((i * 13 + 3) % 5000) for i in range(64)]
p_b = prefix + [27000 + ((i * 19 + 5) % 5000) for i in range(64)]
p_cold = [15000 + ((i * 31 + 11) % 20000) for i in range(1088)]

llm = LLM(
    model="{MODEL_27B}", dtype="bfloat16", gpu_memory_utilization=0.92,
    max_model_len=2048, enable_prefix_caching=True, max_num_seqs=16,
    enforce_eager=True,
)
sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
sp16 = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

# Warmup dummy
_ = llm.generate([{{"prompt_token_ids": [100 + i for i in range(64)]}}], sp16, use_tqdm=False)

# 1. Cold 1088-token TTFT
t0 = time.perf_counter()
o_cold = llm.generate([{{"prompt_token_ids": p_cold}}], sp1, use_tqdm=False)
cold_ttft_ms = (time.perf_counter() - t0) * 1000.0

# 2. Populate shared 1024-token prefix with p_a, then measure Prefix-Agent p_b TTFT
_ = llm.generate([{{"prompt_token_ids": p_a}}], sp1, use_tqdm=False)
t1 = time.perf_counter()
o_warm = llm.generate([{{"prompt_token_ids": p_b}}], sp1, use_tqdm=False)
warm_ttft_ms = (time.perf_counter() - t1) * 1000.0

# 3. 16-token decode TPOT
t2 = time.perf_counter()
o_dec = llm.generate([{{"prompt_token_ids": p_b}}], sp16, use_tqdm=False)
tot16_ms = (time.perf_counter() - t2) * 1000.0
tpot_ms = max(0.0, tot16_ms - warm_ttft_ms) / 15.0

print("RESULT_JSON:" + json.dumps({{
    "cold_1088_ttft_ms": round(cold_ttft_ms, 2),
    "warm_prefix_agent_1024_plus_64_ttft_ms": round(warm_ttft_ms, 2),
    "prefix_agent_speedup_x": round(cold_ttft_ms / max(0.01, warm_ttft_ms), 2),
    "decode_tpot_ms": round(tpot_ms, 2),
    "warm_first_token": list(o_warm[0].outputs[0].token_ids),
    "enforce_eager": True,
}}))
'''
    rc, combined = _run_subproc(code, timeout_s=600)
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
    res = {
        "engine": "vLLM 0.18.1 (vllm_hcu, enforce_eager=True)",
        "model": MODEL_27B,
        "gpu": f"node12-cf HCU {gpu} (300W, 63.98 GiB)",
        "supported": (rc == 0 and bool(parsed)),
        "returncode": rc,
        "available_kv_cache_gib": kv_gib,
        "kv_capacity_tokens": kv_toks,
        "metrics": parsed,
        "error_tail": "" if (rc == 0 and parsed) else combined[-2500:],
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


def run_sglang_27b() -> None:
    gpu = os.environ.get("TIMELY_GPU", "0")
    out_path = RES / "hybrid_27b_sglang_baseline.json"
    code = f'''
import json, os, time
os.environ["HIP_VISIBLE_DEVICES"] = "{gpu}"
import sglang as sgl

prefix = [500 + ((i * 29 + 7) % 20000) for i in range(1024)]
p_a = prefix + [21000 + ((i * 13 + 3) % 5000) for i in range(64)]
p_b = prefix + [27000 + ((i * 19 + 5) % 5000) for i in range(64)]
p_cold = [15000 + ((i * 31 + 11) % 20000) for i in range(1088)]

llm = sgl.Engine(
    model_path="{MODEL_27B}", dtype="bfloat16", attention_backend="triton",
    mem_fraction_static=0.92, disable_radix_cache=False, context_length=2048,
)
sp1 = {{"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True}}
sp16 = {{"temperature": 0.0, "max_new_tokens": 16, "ignore_eos": True}}

_ = llm.generate(input_ids=[[100 + i for i in range(64)]], sampling_params=sp16)

t0 = time.perf_counter()
_ = llm.generate(input_ids=[p_cold], sampling_params=sp1)
cold_ttft_ms = (time.perf_counter() - t0) * 1000.0

_ = llm.generate(input_ids=[p_a], sampling_params=sp1)
t1 = time.perf_counter()
o_warm = llm.generate(input_ids=[p_b], sampling_params=sp1)
warm_ttft_ms = (time.perf_counter() - t1) * 1000.0

t2 = time.perf_counter()
_ = llm.generate(input_ids=[p_b], sampling_params=sp16)
tot16_ms = (time.perf_counter() - t2) * 1000.0
tpot_ms = max(0.0, tot16_ms - warm_ttft_ms) / 15.0

print("RESULT_JSON:" + json.dumps({{
    "cold_1088_ttft_ms": round(cold_ttft_ms, 2),
    "warm_prefix_agent_1024_plus_64_ttft_ms": round(warm_ttft_ms, 2),
    "prefix_agent_speedup_x": round(cold_ttft_ms / max(0.01, warm_ttft_ms), 2),
    "decode_tpot_ms": round(tpot_ms, 2),
}}))
llm.shutdown()
'''
    rc, combined = _run_subproc(code, timeout_s=600)
    kv_toks = None
    m2 = re.search(r"#tokens:\s*([0-9,]+)", combined)
    if m2:
        kv_toks = int(m2.group(1).replace(",", ""))
    parsed = {}
    for line in combined.splitlines():
        if line.startswith("RESULT_JSON:"):
            parsed = json.loads(line[len("RESULT_JSON:"):])
    res = {
        "engine": "SGLang 0.5.18 (Triton)",
        "model": MODEL_27B,
        "gpu": f"node11-cf HCU {gpu} (300W, 63.98 GiB)",
        "supported": (rc == 0 and bool(parsed)),
        "returncode": rc,
        "kv_capacity_tokens": kv_toks,
        "metrics": parsed,
        "error_tail": "" if (rc == 0 and parsed) else combined[-2500:],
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
