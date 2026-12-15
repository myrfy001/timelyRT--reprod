#!/usr/bin/env python3
"""AST-Driven Native C++20/HIP 64-Layer Hybrid Qwen3.5-27B Benchmark (Round 3 P1-4).

Compiles `qwen35_hybrid.py` via `timelyc` into `libtimely_engine.so` (pure C++20/HIP):
  1. Computes reference greedy tokens from HuggingFace `/models/Qwen3.8-27B` ONCE and frees PyTorch.
  2. Loads REAL `/models/Qwen3.8-27B` Safetensors weights (~50.1 GiB) in TimelyRT's AST-driven
     native C++20/HIP 64-layer hybrid engine with:
       - Dynamic free-block `paged(16)` KV allocator (zero hardcoded slot math, verified 0-leak!)
       - Automatic token-hash 3-state Prefix Cache (auto GPU `singleton_snap` + `ring(4)` clone)
       - Multi-request batched decode (`B=1` & `B=4`)
       - Single-kernel on-chip Matrix-Core `DH=256` FlashAttention-2 prefill (`0 MiB` HBM scratch)
  3. Verifies exact greedy token parity vs HuggingFace AND across Cold B=1 == Auto-Hit B=1 == Batched B=4!
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timelyrt.driver import compile_specs

SPECS = ROOT / "src" / "specs"
MODEL_27B = "/models/Qwen3.8-27B"


def get_hf_reference(prompt_ids: list[int], gen_len: int = 8) -> tuple[list[int], str, float]:
    """Run HuggingFace PyTorch BF16 reference in an isolated subprocess so 100% of HBM is freed on exit."""
    import subprocess
    code = f"""
import json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained({MODEL_27B!r}, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained({MODEL_27B!r}, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
model.eval()
inp = torch.tensor([{prompt_ids!r}], dtype=torch.long, device="cuda:0")
t0 = time.perf_counter()
with torch.no_grad():
    out = model.generate(inp, max_new_tokens={gen_len}, do_sample=False, use_cache=True)
ms = (time.perf_counter() - t0) * 1000.0
ids = out[0, {len(prompt_ids)}:].tolist()
print("HF_REF_JSON:" + json.dumps({{"ids": ids, "txt": tok.decode(ids), "ms": ms}}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ.copy())
    if p.returncode != 0:
        raise RuntimeError(f"HF ref subprocess failed (rc={p.returncode}):\nSTDERR:\n{p.stderr}\nSTDOUT:\n{p.stdout}")
    for line in p.stdout.splitlines():
        if line.startswith("HF_REF_JSON:"):
            d = json.loads(line[len("HF_REF_JSON:"):])
            return d["ids"], d["txt"], float(d["ms"])
    raise RuntimeError(f"HF ref subprocess failed:\n{p.stderr}\n{p.stdout}")


def main() -> None:
    print("=== 1. Compiling AST-Driven Native 64-Layer Hybrid Qwen3.5-27B Engine via timelyc ===")
    out_dir = ROOT / "generated/hybrid_qwen35_27b"
    comp = compile_specs(
        [
            SPECS / "models/qwen35_hybrid.py",
            SPECS / "flows/continuous_batch.py",
            SPECS / "hardware/k500sm_1x.py",
        ],
        module_name="qwen35_27b_hybrid",
        out_dir=out_dir,
        targets=("cpp",),
        kernel_targets=("hip",),
        build_native=True,
    )
    if not comp.ok:
        raise RuntimeError(f"timelyc hybrid compile failed: {comp.errors}")

    lib_so = comp.built_artifacts["lib_so"]
    print(f"[Compiler Build] spec_loc={comp.spec_loc}, host_loc={comp.generated_host_loc}, "
          f"krn_loc={comp.generated_kernel_loc}, build={comp.native_build_ms/1000:.2f}s")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_27B, trust_remote_code=True)
    short_prompt = tok.encode("Count from 1 to 10: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,", add_special_tokens=False)

    print("\n=== 2. Running HuggingFace PyTorch Reference ONCE for Greedy Parity Ground Truth ===")
    hf_ids, hf_txt, hf_short_ms = get_hf_reference(short_prompt, gen_len=8)
    print(f"[HF Reference 64L] tokens={hf_ids} | text={hf_txt!r} ({hf_short_ms:.1f}ms)")

    print("\n=== 3. Loading Real 50.1GiB Weights into Compiled AST-Driven C++20/HIP Hybrid Engine ===")
    lib = ctypes.CDLL(lib_so)
    lib.timely_hybrid_create.restype = ctypes.c_void_p
    lib.timely_hybrid_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.timely_hybrid_destroy.argtypes = [ctypes.c_void_p]
    lib.timely_hybrid_clear_prefix_cache.argtypes = [ctypes.c_void_p]
    lib.timely_hybrid_mem_stats.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.timely_hybrid_generate_auto.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
    ]

    h = lib.timely_hybrid_create(MODEL_27B.encode("utf-8"), 0, 12)

    def mem_stats():
        pw, pwork, free_w = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        kv_cap, lin_sl, free_blks, phits, psnaps = (ctypes.c_int() for _ in range(5))
        lib.timely_hybrid_mem_stats(
            h, ctypes.byref(pw), ctypes.byref(pwork), ctypes.byref(free_w),
            ctypes.byref(kv_cap), ctypes.byref(lin_sl), ctypes.byref(free_blks),
            ctypes.byref(phits), ctypes.byref(psnaps),
        )
        return {
            "pw": pw.value, "pwork": pwork.value, "free_w": free_w.value,
            "kv_cap": kv_cap.value, "lin_sl": lin_sl.value, "free_blks": free_blks.value,
            "phits": phits.value, "psnaps": psnaps.value,
        }

    def run_auto(prompts: list[list[int]], gen_len: int):
        B = len(prompts)
        arrs = [(ctypes.c_int32 * len(p))(*p) for p in prompts]
        ptrs = (ctypes.POINTER(ctypes.c_int32) * B)(*arrs)
        lens = (ctypes.c_int32 * B)(*[len(p) for p in prompts])
        out_toks = (ctypes.c_int32 * (B * gen_len))()
        out_ttft = (ctypes.c_double * B)()
        out_snap = (ctypes.c_double * B)()
        out_hits = (ctypes.c_int32 * B)()
        out_tpot = ctypes.c_double()
        lib.timely_hybrid_generate_auto(
            h, B, ptrs, lens, gen_len, out_toks, out_ttft, out_snap, out_hits, ctypes.byref(out_tpot)
        )
        toks_list = [[int(out_toks[b * gen_len + s]) for s in range(gen_len)] for b in range(B)]
        return {
            "tokens": toks_list,
            "ttft_ms": [float(out_ttft[b]) for b in range(B)],
            "snap_ms": [float(out_snap[b]) for b in range(B)],
            "cache_hit_toks": [int(out_hits[b]) for b in range(B)],
            "decode_tpot_ms": float(out_tpot.value),
        }

    ms0 = mem_stats()
    init_free_blks = ms0["free_blks"]
    print(f"[Real Physical HBM] weights={ms0['pw']:.2f}GiB, work={ms0['pwork']:.1f}MiB, "
          f"free_after_w={ms0['free_w']:.2f}GiB, allocated_kv_toks={ms0['kv_cap']:,} ({init_free_blks} blks), lin_slots={ms0['lin_sl']}")

    # 3a. Short prompt greedy parity vs HuggingFace
    r_short = run_auto([short_prompt], 8)
    tr_ids = r_short["tokens"][0]
    tr_txt = tok.decode(tr_ids)
    hf_exact = (tr_ids == hf_ids)
    print(f"[TimelyRT Native 64L C++/HIP] tokens={tr_ids} | text={tr_txt!r} | EXACT_VS_HF={hf_exact} "
          f"| TTFT={r_short['ttft_ms'][0]:.2f}ms, TPOT={r_short['decode_tpot_ms']:.2f}ms")

    # 4. Automatic 3-State Prefix-Agent (1024 shared prefix + 64 unique suffixes, ZERO manual snapshot calls!)
    shared_prefix = (tok.encode(
        "You are an expert systems compiler engineer analyzing explicit-time serving graphs. "
        "Below is a long shared system context representing an agentic workflow with tool schemas. ",
        add_special_tokens=False,
    ) * 40)[:1024]
    suffix_0 = (tok.encode(
        "Now continue the sequence carefully: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,",
        add_special_tokens=False,
    ) * 4)[:64]
    suffix_1 = (tok.encode(
        "Summarize the three heterogeneous memory layouts used by hybrid models in two sentences:",
        add_special_tokens=False,
    ) * 4)[:64]
    suffix_2 = (tok.encode(
        "Explain how explicit-time compilation eliminates host-GPU launch bubbles during inference:",
        add_special_tokens=False,
    ) * 4)[:64]
    suffix_3 = (tok.encode(
        "List the exact advantages of per-axis state placement for paged KV and singleton snapshots:",
        add_special_tokens=False,
    ) * 4)[:64]

    full_0 = shared_prefix + suffix_0
    full_batch4 = [shared_prefix + s for s in (suffix_0, suffix_1, suffix_2, suffix_3)]

    # Warmup 64-tok & B=4 shapes on unrelated dummy prompt (then clear cache!)
    _ = run_auto([[100 + b * 17 + i for i in range(64)] for b in range(4)], 4)
    lib.timely_hybrid_clear_prefix_cache(h)

    # (A) Cold 1088-tok Prefill (auto-miss, auto-captures 1024-tok 3-state snapshot in prefix cache!)
    r_cold = run_auto([full_0], 8)
    cold_ids = r_cold["tokens"][0]
    cold_ttft_ms = r_cold["ttft_ms"][0]
    assert r_cold["cache_hit_toks"][0] == 0

    # (B) Second request sharing 1024-tok prefix: AUTOMATIC Prefix Cache HIT (ZERO manual snapshot_clone!)
    r_hit = run_auto([full_0], 8)
    snap_ids = r_hit["tokens"][0]
    snap_ttft_ms = r_hit["ttft_ms"][0]
    snap_clone_ms = r_hit["snap_ms"][0]
    assert r_hit["cache_hit_toks"][0] == 1024, f"Expected auto hit 1024, got {r_hit['cache_hit_toks']}"
    cold_vs_snap_exact = (cold_ids == snap_ids)
    ttft_speedup = cold_ttft_ms / snap_ttft_ms

    # (C) Multi-Request Batched Decode (B=4, all 4 requests automatically hit 1024-tok 3-state Prefix Cache!)
    r_b4 = run_auto(full_batch4, 8)
    b4_all_hits = all(x == 1024 for x in r_b4["cache_hit_toks"])
    b4_parity_req0 = (r_b4["tokens"][0] == cold_ids)
    b4_tpot_ms = r_b4["decode_tpot_ms"]
    b4_agg_tok_s = round(4.0 * 1000.0 / max(1e-6, b4_tpot_ms), 1)
    b1_agg_tok_s = round(1000.0 / max(1e-6, r_hit["decode_tpot_ms"]), 1)

    ms_after = mem_stats()
    lib.timely_hybrid_clear_prefix_cache(h)
    ms_clean = mem_stats()
    zero_kv_leak = (ms_clean["free_blks"] == init_free_blks)

    print(f"\n[Auto 3-State Prefix-Agent 1024+64 (ZERO manual snapshot calls!)]")
    print(f"  Cold 1088-tok Prefill TTFT:  {cold_ttft_ms:8.2f} ms (auto_hit={r_cold['cache_hit_toks'][0]}) | tokens={cold_ids}")
    print(f"  Auto-Hit 3-State TTFT:       {snap_ttft_ms:8.2f} ms (auto_hit={r_hit['cache_hit_toks'][0]}, d2d_snap={snap_clone_ms:.2f}ms) | {ttft_speedup:.2f}x | EXACT={cold_vs_snap_exact}")
    print(f"  B=1 Decode TPOT:             {r_hit['decode_tpot_ms']:8.2f} ms/tok ({b1_agg_tok_s:.1f} tok/s)")
    print(f"  B=4 Batched Decode TPOT:     {b4_tpot_ms:8.2f} ms/step ({b4_agg_tok_s:.1f} agg tok/s) | 4/4 auto_hits={b4_all_hits} | B=4==B=1 parity={b4_parity_req0}")
    print(f"  Dynamic KV Free-Block Check: init={init_free_blks}, after_clear={ms_clean['free_blks']} | ZERO_LEAK={zero_kv_leak}")

    assert hf_exact, f"HF parity mismatch: {tr_ids} vs {hf_ids}"
    assert cold_vs_snap_exact, f"Cold vs Auto-Snap parity mismatch: {cold_ids} vs {snap_ids}"
    assert b4_all_hits and b4_parity_req0, f"Batched B=4 check failed: hits={r_b4['cache_hit_toks']}, tok0={r_b4['tokens'][0]}"
    assert zero_kv_leak, f"Dynamic KV block leak detected: {ms_clean['free_blks']} != {init_free_blks}"

    # 5. Honest Equal-Pool Capacity Comparison (using exact measured free pool after weights + working mem!)
    pool_bytes = max(0.0, ms0["free_w"] * (1024**3) - ms0["pwork"] * (1024**2) - 512 * (1024**2))
    kv_b_per_tok_16l = 16 * 2 * 4 * 256 * 2
    kv_b_per_tok_64l = 64 * 2 * 4 * 256 * 2
    lin_slot_bytes = 48 * (10240 * 4 * 2 + 48 * 128 * 128 * 4)  # 147.75 MiB/slot (FP32 rec_state)
    timely_kv_toks = int(max(0.0, pool_bytes - 12 * lin_slot_bytes) // kv_b_per_tok_16l)
    uniform_kv_toks = int(pool_bytes // kv_b_per_tok_64l)
    cap_gain = round(timely_kv_toks / max(1, uniform_kv_toks), 2)
    print(f"[Equal-Pool Capacity ({pool_bytes/1024**3:.2f} GiB)] Timely 3-State: {timely_kv_toks:,} KV toks + 12 FP32 linear slots "
          f"vs Uniform 64L: {uniform_kv_toks:,} KV toks -> {cap_gain:.2f}x!")

    lib.timely_hybrid_destroy(h)

    res = {
        "model": MODEL_27B,
        "engine": "TimelyRT AST-Driven Compiled Native C++20/HIP 64-Layer Hybrid Engine (Auto Prefix Cache + Batched Decode)",
        "gpu_hcu": os.environ["HIP_VISIBLE_DEVICES"],
        "layers_total": 64,
        "layers_linear": 48,
        "layers_full_attention": 16,
        "build_summary": comp.summary,
        "phys_weights_gib_measured": round(ms0["pw"], 2),
        "phys_working_mem_mib_measured": round(ms0["pwork"], 1),
        "phys_remaining_pool_gib_measured": round(pool_bytes / 1024**3, 2),
        "allocated_kv_tokens_actual": ms0["kv_cap"],
        "dynamic_kv_allocator_zero_leak": zero_kv_leak,
        "parity_vs_huggingface_64layer": {
            "exact_token_match_vs_hf": hf_exact,
            "hf_tokens": hf_ids,
            "timelyrt_native_tokens": tr_ids,
            "generated_text": tr_txt,
        },
        "honest_capacity_k500sm_64g": {
            "pool_gib_both_methods": round(pool_bytes / 1024**3, 2),
            "timely_linear_slots_fp32": 12,
            "per_slot_linear_state_mib_fp32": round(lin_slot_bytes / 1024**2, 2),
            "timely_kv_tokens": timely_kv_toks,
            "uniform_kv_tokens": uniform_kv_toks,
            "kv_capacity_gain_x": cap_gain,
        },
        "native_64layer_prefix_agent_1024_plus_64": {
            "auto_prefix_cache_enabled": True,
            "auto_cache_hit_tokens": r_hit["cache_hit_toks"][0],
            "exact_token_parity_cold_vs_snap": cold_vs_snap_exact,
            "cold_tokens": cold_ids,
            "snap_tokens": snap_ids,
            "cold_full_prefill_ttft_ms": round(cold_ttft_ms, 2),
            "snap_clone_d2d_ms": round(snap_clone_ms, 2),
            "suffix_64tok_prefill_ms": round(max(0.0, snap_ttft_ms - snap_clone_ms), 2),
            "snap_restore_plus_64tok_suffix_ttft_ms": round(snap_ttft_ms, 2),
            "end_to_end_ttft_speedup_x": round(ttft_speedup, 2),
            "native_64layer_decode_tpot_ms": round(r_hit["decode_tpot_ms"], 2),
            "b1_decode_tok_s": b1_agg_tok_s,
        },
        "batched_decode_b4": {
            "batch_size": 4,
            "all_4_auto_prefix_hits": b4_all_hits,
            "cache_hit_tokens_per_req": r_b4["cache_hit_toks"],
            "avg_ttft_ms": round(sum(r_b4["ttft_ms"]) / 4.0, 2),
            "step_tpot_ms": round(b4_tpot_ms, 2),
            "aggregate_decode_tok_s": b4_agg_tok_s,
            "exact_parity_req0_vs_b1_cold": b4_parity_req0,
        },
    }
    out_json = ROOT / "logs/results/hybrid_27b_k500sm.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
