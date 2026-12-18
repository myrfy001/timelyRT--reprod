#!/usr/bin/env python3
"""Paper Fig. 12: Symmetric 100W (HCU 2 + HCU 3) Colocated TP=2 vs 1P1D Mixed-Traffic Showdown.

Round 5 Audit P1-4:
  Runs BOTH compiled engines (`Colocated TP=2` and `1P1D` Bulk G=36 / Stream G=1) on the EXACT SAME
  symmetric 100W GPU pair (`HCU 2 + HCU 3`, Qwen3-8B real weights, MMAC FlashAttention-2) under the
  identical mixed traffic workload:
    - Continuous `B=32, ctx=512` batched Decode interleaved with `8K` Prefill arrivals!
    - Reports side-by-side:
        1. Colocated TP=2 (Unchunked 8K prefill)
        2. Colocated TP=2 (Chunked-512 prefill, adaptive NB=2 at M=544)
        3. 1P1D Bulk (`G=36`, HCU 2 -> HCU 3)
        4. 1P1D Streaming (`G=1`, HCU 2 -> HCU 3, P2P at exact `timeof(K_pre[l])`)
    - Also captures the symmetric 100W 4K/8K/16K 1P1D KV-wait sweep alongside the heterogeneous
      300W HCU 0 -> 100W HCU 2 data in `1p1d_streaming_k500sm.json`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timelyrt.driver import compile_specs

SPECS = ROOT / "src" / "specs"
MODEL_8B = "/models/Qwen3-8B"
RES = ROOT / "logs/results"
RES.mkdir(parents=True, exist_ok=True)


def run_colocated_tp2(dev0: int, dev1: int) -> dict:
    print(f"=== [Fig. 12 Part A] Compiling & Running Colocated TP=2 on Symmetric 100W HCU {dev0}+{dev1} ===")
    out_dir = ROOT / "generated/fig12_tp2_sym100w"
    comp = compile_specs(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
        module_name="qwen3_8b_fig12_tp2",
        out_dir=out_dir,
        targets=("cpp",),
        kernel_targets=("hip",),
        build_native=True,
    )
    assert comp.ok, comp.errors
    lib = ctypes.CDLL(comp.built_artifacts["lib_so"])
    lib.timely_tp2_create.restype = ctypes.c_void_p
    lib.timely_tp2_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.timely_tp2_destroy.argtypes = [ctypes.c_void_p]
    lib.timely_tp2_bench_mixed_colocated.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]

    h = lib.timely_tp2_create(MODEL_8B.encode("utf-8"), dev0, dev1)
    out = {"devs": [dev0, dev1], "power_domain": "symmetric_100W"}

    for tag, chunk_sz in (("unchunked_8k", 8192), ("chunked_512", 512)):
        ip50, imean, ip95, imax = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        mp50, mmean, mp95, mmax = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        ttft8k = ctypes.c_double()
        lib.timely_tp2_bench_mixed_colocated(
            h, 8192, 32, 512, chunk_sz,
            ctypes.byref(ip50), ctypes.byref(imean), ctypes.byref(ip95), ctypes.byref(imax),
            ctypes.byref(mp50), ctypes.byref(mmean), ctypes.byref(mp95), ctypes.byref(mmax),
            ctypes.byref(ttft8k),
        )
        out[tag] = {
            "chunk_size": chunk_sz,
            "isolated_b32_p50_tpot_ms": round(ip50.value, 2),
            "isolated_b32_mean_tpot_ms": round(imean.value, 2),
            "isolated_b32_p95_tpot_ms": round(ip95.value, 2),
            "isolated_b32_max_tpot_ms": round(imax.value, 2),
            "mixed_b32_p50_tpot_ms": round(mp50.value, 2),
            "mixed_b32_mean_tpot_ms": round(mmean.value, 2),
            "mixed_b32_p95_tpot_ms": round(mp95.value, 2),
            "mixed_b32_max_tpot_ms": round(mmax.value, 2),
            "mean_tpot_inflation_x": round(mmean.value / max(0.01, imean.value), 2),
            "p95_tpot_inflation_x": round(mp95.value / max(0.01, ip95.value), 2),
            "max_tpot_inflation_x": round(mmax.value / max(0.01, imax.value), 2),
            "prefill_8k_ttft_ms": round(ttft8k.value, 2),
        }
        print(
            f"  [Colocated TP=2 {tag:12s}] B=32 Decode TPOT p50/mean/p95/max = "
            f"{mp50.value:.2f} / {mmean.value:.2f} / {mp95.value:.2f} / {mmax.value:.2f} ms "
            f"(iso mean/p95={imean.value:.2f}/{ip95.value:.2f}ms, {out[tag]['mean_tpot_inflation_x']}x mean, "
            f"{out[tag]['p95_tpot_inflation_x']}x p95, {out[tag]['max_tpot_inflation_x']}x max) | 8K TTFT = {ttft8k.value:.2f} ms"
        )

    lib.timely_tp2_destroy(h)
    return out


def run_1p1d_sym(dev_p: int, dev_d: int) -> dict:
    print(f"=== [Fig. 12 Part B] Compiling & Running 1P1D on Symmetric 100W HCU {dev_p} -> HCU {dev_d} ===")
    out_dir = ROOT / "generated/fig12_1p1d_sym100w"
    comp = compile_specs(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/pd_streaming.py", SPECS / "hardware/k500sm_1p1d.py"],
        module_name="qwen3_8b_fig12_1p1d",
        out_dir=out_dir,
        targets=("cpp",),
        kernel_targets=("hip",),
        build_native=True,
    )
    assert comp.ok, comp.errors
    lib = ctypes.CDLL(comp.built_artifacts["lib_so"])
    lib.timely_1p1d_create.restype = ctypes.c_void_p
    lib.timely_1p1d_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.timely_1p1d_destroy.argtypes = [ctypes.c_void_p]
    lib.timely_1p1d_p2p_capable.restype = ctypes.c_int
    lib.timely_1p1d_p2p_capable.argtypes = [ctypes.c_void_p]
    lib.timely_1p1d_prefill_and_transfer.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.timely_1p1d_decode_step.restype = ctypes.c_int32
    lib.timely_1p1d_decode_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.timely_1p1d_concurrent_interference_full.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ]
    lib.timely_1p1d_bench_mixed_matched.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]

    h = lib.timely_1p1d_create(MODEL_8B.encode("utf-8"), dev_p, dev_d)
    p2p_ok = bool(lib.timely_1p1d_p2p_capable(h))

    # Warmup 1024-token shape
    w1024 = (ctypes.c_int32 * 1024)(*([555] * 1024))
    p0, w0, ft0 = ctypes.c_double(), ctypes.c_double(), ctypes.c_int32()
    lib.timely_1p1d_prefill_and_transfer(h, w1024, 1024, 1, ctypes.byref(p0), ctypes.byref(w0), ctypes.byref(ft0))

    # 1. Symmetric 100W 4K/8K/16K Bulk G=36 vs Stream G=1 KV-Wait Sweep + Parity
    prompts_sweep = []
    for S in (4096, 8192, 16384):
        arr = (ctypes.c_int32 * S)(*[500 + ((i * 17) % 20000) for i in range(S)])
        pb, wb, ftb = ctypes.c_double(), ctypes.c_double(), ctypes.c_int32()
        ps, ws, fts = ctypes.c_double(), ctypes.c_double(), ctypes.c_int32()
        lib.timely_1p1d_prefill_and_transfer(h, arr, S, 0, ctypes.byref(pb), ctypes.byref(wb), ctypes.byref(ftb))
        dt_b = int(lib.timely_1p1d_decode_step(h, int(ftb.value), S, 0, 1))
        lib.timely_1p1d_prefill_and_transfer(h, arr, S, 1, ctypes.byref(ps), ctypes.byref(ws), ctypes.byref(fts))
        dt_s = int(lib.timely_1p1d_decode_step(h, int(fts.value), S, 1, 0))
        red = round((1.0 - ws.value / wb.value) * 100.0, 2) if wb.value > 1e-6 else 0.0
        row = {
            "prompt_len": S,
            "tok_match": (dt_b == dt_s and int(ftb.value) == int(fts.value)),
            "bulk_g36": {"prefill_ms": round(pb.value, 2), "kv_wait_ms": round(wb.value, 2), "ttft_ms": round(pb.value + wb.value, 2)},
            "stream_g1": {"prefill_ms": round(ps.value, 2), "kv_wait_ms": round(ws.value, 2), "ttft_ms": round(ps.value + ws.value, 2)},
            "wait_reduction_pct": red,
        }
        prompts_sweep.append(row)
        print(
            f"  [1P1D Sym-100W S={S:5d}] Bulk G=36 wait={wb.value:6.2f}ms (TTFT={pb.value+wb.value:7.1f}ms) | "
            f"Stream G=1 wait={ws.value:5.2f}ms (TTFT={ps.value+ws.value:7.1f}ms) | cut={red:6.2f}% | match={row['tok_match']}"
        )

    # 2. Sustained Mixed Traffic: B=32, ctx=512 Decode on HCU 3 during 4x8K Bulk G=36 vs Stream G=1 on HCU 2
    modes = {}
    for tag, sg1 in (("bulk_g36", 0), ("stream_g1", 1)):
        ip50, imean, ip95, imax = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        cp50, cmean, cp95, cmax = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        apre, await_ms = ctypes.c_double(), ctypes.c_double()
        csteps = ctypes.c_int()
        lib.timely_1p1d_concurrent_interference_full(
            h, 8192, 512, 32, sg1,
            ctypes.byref(ip50), ctypes.byref(imean), ctypes.byref(ip95), ctypes.byref(imax),
            ctypes.byref(cp50), ctypes.byref(cmean), ctypes.byref(cp95), ctypes.byref(cmax),
            ctypes.byref(apre), ctypes.byref(await_ms), ctypes.byref(csteps),
        )
        modes[tag] = {
            "concurrent_decode_steps_measured": int(csteps.value),
            "isolated_b32_p50_tpot_ms": round(ip50.value, 2),
            "isolated_b32_mean_tpot_ms": round(imean.value, 2),
            "isolated_b32_p95_tpot_ms": round(ip95.value, 2),
            "isolated_b32_max_tpot_ms": round(imax.value, 2),
            "mixed_b32_p50_tpot_ms": round(cp50.value, 2),
            "mixed_b32_mean_tpot_ms": round(cmean.value, 2),
            "mixed_b32_p95_tpot_ms": round(cp95.value, 2),
            "mixed_b32_max_tpot_ms": round(cmax.value, 2),
            "p95_delta_pct": round((cp95.value / max(0.01, ip95.value) - 1.0) * 100.0, 2),
            "prefill_8k_compute_ms": round(apre.value, 2),
            "prefill_8k_kv_wait_ms": round(await_ms.value, 2),
            "prefill_8k_ttft_ms": round(apre.value + await_ms.value, 2),
        }
        print(
            f"  [1P1D Sym-100W {tag:9s}] B=32 Decode TPOT p50/mean/p95/max = "
            f"{cp50.value:.2f} / {cmean.value:.2f} / {cp95.value:.2f} / {cmax.value:.2f} ms "
            f"(iso mean/p95={imean.value:.2f}/{ip95.value:.2f}ms, delta={modes[tag]['p95_delta_pct']:+.2f}%, steps={csteps.value}) | "
            f"8K TTFT = {apre.value+await_ms.value:.2f} ms (wait={await_ms.value:.2f}ms)"
        )

    # 2b. R-14 Matched-Traffic Trace (EXACT SAME 48 decode steps + 2 x 8K prefills at steps 4 & 28 as Colocated TP=2!)
    matched_modes = {}
    for tag, sg1 in (("bulk_g36", 0), ("stream_g1", 1)):
        ip50, imean, ip95, imax = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        mp50, mmean, mp95, mmax = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        apre, await_ms = ctypes.c_double(), ctypes.c_double()
        lib.timely_1p1d_bench_mixed_matched(
            h, 32, 512, 8192, sg1,
            ctypes.byref(ip50), ctypes.byref(imean), ctypes.byref(ip95), ctypes.byref(imax),
            ctypes.byref(mp50), ctypes.byref(mmean), ctypes.byref(mp95), ctypes.byref(mmax),
            ctypes.byref(apre), ctypes.byref(await_ms),
        )
        matched_modes[tag] = {
            "trace": "48_decode_steps_plus_2x8k_at_step4_and_step28",
            "isolated_b32_p50_tpot_ms": round(ip50.value, 2),
            "isolated_b32_mean_tpot_ms": round(imean.value, 2),
            "isolated_b32_p95_tpot_ms": round(ip95.value, 2),
            "isolated_b32_max_tpot_ms": round(imax.value, 2),
            "mixed_b32_p50_tpot_ms": round(mp50.value, 2),
            "mixed_b32_mean_tpot_ms": round(mmean.value, 2),
            "mixed_b32_p95_tpot_ms": round(mp95.value, 2),
            "mixed_b32_max_tpot_ms": round(mmax.value, 2),
            "p95_delta_pct": round((mp95.value / max(0.01, ip95.value) - 1.0) * 100.0, 2),
            "prefill_8k_compute_ms": round(apre.value, 2),
            "prefill_8k_kv_wait_ms": round(await_ms.value, 2),
            "prefill_8k_ttft_ms": round(apre.value + await_ms.value, 2),
        }
        print(
            f"  [1P1D Matched-Trace {tag:9s}] B=32 Decode TPOT p50/mean/p95/max = "
            f"{mp50.value:.2f} / {mmean.value:.2f} / {mp95.value:.2f} / {mmax.value:.2f} ms "
            f"| 8K TTFT = {apre.value+await_ms.value:.2f} ms (wait={await_ms.value:.2f}ms)"
        )

    # 3. Non-16-Multiple Head-First KV Tail-Page Parity (S=37, S=250: verifies kh=1..Hk-1 on tail page!)
    non16_parity = {}
    for S_odd in (37, 250):
        arr = (ctypes.c_int32 * S_odd)(*[500 + ((i * 17) % 20000) for i in range(S_odd)])
        pb, wb, ftb = ctypes.c_double(), ctypes.c_double(), ctypes.c_int32()
        ps, ws, fts = ctypes.c_double(), ctypes.c_double(), ctypes.c_int32()
        lib.timely_1p1d_prefill_and_transfer(h, arr, S_odd, 0, ctypes.byref(pb), ctypes.byref(wb), ctypes.byref(ftb))
        toks_b = [int(ftb.value)]
        cur = int(ftb.value)
        for st in range(7):
            cur = int(lib.timely_1p1d_decode_step(h, cur, S_odd + st, 0, 1))
            toks_b.append(cur)
        lib.timely_1p1d_prefill_and_transfer(h, arr, S_odd, 1, ctypes.byref(ps), ctypes.byref(ws), ctypes.byref(fts))
        toks_s = [int(fts.value)]
        cur = int(fts.value)
        for st in range(7):
            cur = int(lib.timely_1p1d_decode_step(h, cur, S_odd + st, 1, 0))
            toks_s.append(cur)
        assert toks_b == toks_s, f"1P1D non-16 parity mismatch bulk vs stream on S={S_odd}: {toks_b} vs {toks_s}"
        non16_parity[f"S{S_odd}"] = {
            "prompt_len": S_odd,
            "bulk_g36_8tok": toks_b,
            "stream_g1_8tok": toks_s,
            "bulk_eq_stream": True,
        }
        print(f"  [1P1D Non-16 Head-First Parity S={S_odd:3d}] bulk==stream 8/8 EXACT: {toks_s}")

    lib.timely_1p1d_destroy(h)

    # Verify non-16-multiple S=37 & S=250 8-token outputs against PyTorch HuggingFace BF16 reference
    import torch
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(MODEL_8B, torch_dtype=torch.bfloat16, device_map=f"cuda:{dev_p}").eval()
    for S_odd in (37, 250):
        ids = torch.tensor([[500 + ((i * 17) % 20000) for i in range(S_odd)]], dtype=torch.long, device=f"cuda:{dev_p}")
        with torch.no_grad():
            out_hf = hf.generate(ids, max_new_tokens=8, do_sample=False)[0, S_odd:].tolist()
        key = f"S{S_odd}"
        non16_parity[key]["hf_ref_8tok"] = out_hf
        non16_parity[key]["exact_vs_hf"] = (non16_parity[key]["stream_g1_8tok"] == out_hf)
        assert non16_parity[key]["exact_vs_hf"], f"1P1D S={S_odd} mismatch vs HF: {non16_parity[key]['stream_g1_8tok']} vs {out_hf}"
        print(f"  [1P1D Non-16 HF Parity S={S_odd:3d}] EXACT_VS_HF=True (8/8): {out_hf}")
    del hf
    torch.cuda.empty_cache()

    return {
        "dev_p": dev_p,
        "dev_d": dev_d,
        "power_domain": "symmetric_100W",
        "p2p_capable": p2p_ok,
        "prompts_sweep": prompts_sweep,
        "mixed_b32_8k": modes,
        "matched_trace_b32_2x8k": matched_modes,
        "non16_headfirst_parity": non16_parity,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "tp2", "1p1d"], default="all")
    ap.add_argument("--dev0", type=int, default=2)
    ap.add_argument("--dev1", type=int, default=3)
    args = ap.parse_args()

    if args.part == "tp2":
        d = run_colocated_tp2(args.dev0, args.dev1)
        (RES / "_fig12_tp2_tmp.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
        return
    if args.part == "1p1d":
        d = run_1p1d_sym(args.dev0, args.dev1)
        (RES / "_fig12_1p1d_tmp.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
        return

    # Run Part A (Colocated TP=2) and Part B (1P1D) in isolated subprocesses so RCCL & P2P stay clean!
    subprocess.run([sys.executable, "-u", __file__, "--part", "tp2", "--dev0", str(args.dev0), "--dev1", str(args.dev1)], check=True)
    subprocess.run([sys.executable, "-u", __file__, "--part", "1p1d", "--dev0", str(args.dev0), "--dev1", str(args.dev1)], check=True)

    tp2 = json.loads((RES / "_fig12_tp2_tmp.json").read_text(encoding="utf-8"))
    p1d1 = json.loads((RES / "_fig12_1p1d_tmp.json").read_text(encoding="utf-8"))
    (RES / "_fig12_tp2_tmp.json").unlink(missing_ok=True)
    (RES / "_fig12_1p1d_tmp.json").unlink(missing_ok=True)

    c_unch = tp2["unchunked_8k"]
    c_chk = tp2["chunked_512"]
    d_bulk = p1d1["mixed_b32_8k"]["bulk_g36"]
    d_str = p1d1["mixed_b32_8k"]["stream_g1"]

    summary = {
        "benchmark": "Paper Fig. 12: Symmetric 100W (HCU 2 + HCU 3) Colocated TP=2 vs 1P1D Mixed Traffic (B=32 ctx=512 + 8K Prefill)",
        "model": "Qwen3-8B (real BF16 weights, MMAC FlashAttention-2)",
        "devices": [args.dev0, args.dev1],
        "power_domain": "symmetric_100W_both_cards",
        "colocated_tp2": tp2,
        "disaggregated_1p1d": p1d1,
        "side_by_side_summary": {
            "colocated_tp2_unchunked": {
                "b32_p50_tpot_ms": c_unch["mixed_b32_p50_tpot_ms"],
                "b32_mean_tpot_ms": c_unch["mixed_b32_mean_tpot_ms"],
                "b32_p95_tpot_ms": c_unch["mixed_b32_p95_tpot_ms"],
                "b32_max_tpot_ms": c_unch["mixed_b32_max_tpot_ms"],
                "prefill_8k_ttft_ms": c_unch["prefill_8k_ttft_ms"],
            },
            "colocated_tp2_chunked_512": {
                "b32_p50_tpot_ms": c_chk["mixed_b32_p50_tpot_ms"],
                "b32_mean_tpot_ms": c_chk["mixed_b32_mean_tpot_ms"],
                "b32_p95_tpot_ms": c_chk["mixed_b32_p95_tpot_ms"],
                "b32_max_tpot_ms": c_chk["mixed_b32_max_tpot_ms"],
                "prefill_8k_ttft_ms": c_chk["prefill_8k_ttft_ms"],
            },
            "1p1d_bulk_g36": {
                "b32_p50_tpot_ms": d_bulk["mixed_b32_p50_tpot_ms"],
                "b32_mean_tpot_ms": d_bulk["mixed_b32_mean_tpot_ms"],
                "b32_p95_tpot_ms": d_bulk["mixed_b32_p95_tpot_ms"],
                "b32_max_tpot_ms": d_bulk["mixed_b32_max_tpot_ms"],
                "prefill_8k_ttft_ms": d_bulk["prefill_8k_ttft_ms"],
                "prefill_8k_kv_wait_ms": d_bulk["prefill_8k_kv_wait_ms"],
            },
            "1p1d_stream_g1": {
                "b32_p50_tpot_ms": d_str["mixed_b32_p50_tpot_ms"],
                "b32_mean_tpot_ms": d_str["mixed_b32_mean_tpot_ms"],
                "b32_p95_tpot_ms": d_str["mixed_b32_p95_tpot_ms"],
                "b32_max_tpot_ms": d_str["mixed_b32_max_tpot_ms"],
                "prefill_8k_ttft_ms": d_str["prefill_8k_ttft_ms"],
                "prefill_8k_kv_wait_ms": d_str["prefill_8k_kv_wait_ms"],
            },
            "1p1d_stream_vs_colocated_unchunked_mean_tpot_speedup_x": round(
                c_unch["mixed_b32_mean_tpot_ms"] / max(0.01, d_str["mixed_b32_mean_tpot_ms"]), 2
            ),
            "1p1d_stream_vs_colocated_chunked_mean_tpot_speedup_x": round(
                c_chk["mixed_b32_mean_tpot_ms"] / max(0.01, d_str["mixed_b32_mean_tpot_ms"]), 2
            ),
            "1p1d_stream_vs_colocated_chunked_p95_tpot_speedup_x": round(
                c_chk["mixed_b32_p95_tpot_ms"] / max(0.01, d_str["mixed_b32_p95_tpot_ms"]), 2
            ),
            "1p1d_stream_vs_colocated_unchunked_max_tpot_speedup_x": round(
                c_unch["mixed_b32_max_tpot_ms"] / max(0.01, d_str["mixed_b32_max_tpot_ms"]), 2
            ),
        },
    }
    out_path = RES / "fig12_colocated_tp2_vs_1p1d_sym100w.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
