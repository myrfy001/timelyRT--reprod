#!/usr/bin/env python3
"""Compiler-Generated Real-Weight 1P1D Disaggregated Streaming Benchmark on 2x K500SM_AI (HCU 2 -> HCU 3).

Fixes Audit #5 completely:
  - Compiles the real 1P1D engine from `qwen3_dense.py` + `pd_streaming.py` + `k500sm_1p1d.py`
    via `timelyc` (`compile_specs`).
  - Loads REAL `Qwen3-8B` Safetensors weights on BOTH DCU P (HCU 2) and DCU D (HCU 3).
  - Runs full 36-layer Prefill WITH REAL O(S^2) Causal Paged(16) Attention across 4K / 8K / 16K prompts.
  - Triggers P2P `hipMemcpyPeerAsync` at exact `timeof(K_pre[l], V_pre[l])` right after KV-store
    (BEFORE Attention & FFN!).
  - Runs REAL Decode Attention on DCU D reading the transferred `k_dec/v_dec` and asserts
    100% greedy token parity (`G=1 == G=36`).
  - Measures continuous Prefill + concurrent 512-token Decode p50/p95 TPOT interference.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timelyrt.driver import compile_specs  # noqa: E402

SPECS = ROOT / "src" / "specs"


def main() -> None:
    out_dir = ROOT / "generated/p1d1_qwen3_8b"
    print("=== Compiling Real-Weight 1P1D Engine via TimelyRT Compiler (timelyc) ===")
    res = compile_specs(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/pd_streaming.py", SPECS / "hardware/k500sm_1p1d.py"],
        out_dir=out_dir,
        module_name="qwen3_8b_1p1d",
        targets=("cpp",),
        kernel_targets=("hip",),
        build_native=True,
    )
    assert res.ok, f"1P1D compile failed: {res.errors}"
    bin_path = res.built_artifacts["multi_dcu_bin"]
    print(f"[Compiler Build] spec_loc={res.spec_loc}, host_loc={res.generated_host_loc}, build={res.native_build_ms/1000:.2f}s")

    print("\n=== Executing Compiler-Generated Real-Weight Qwen3-8B 1P1D Engine (HCU 2 -> HCU 3) ===")
    proc = subprocess.run([bin_path, "/models/Qwen3-8B", "2", "3"], capture_output=True, text=True)
    if proc.returncode != 0:
        print("STDERR:\n", proc.stderr)
        print("STDOUT:\n", proc.stdout)
        raise RuntimeError(f"1P1D engine failed with rc={proc.returncode}")

    hw = json.loads(proc.stdout.strip().splitlines()[-1])
    assert hw["parity_g1_vs_g36_exact"], "1P1D G=1 vs G=36 greedy token mismatch!"
    for p in hw["prompts"]:
        assert p["tok_match"], f"Decode token mismatch at prompt_len={p['prompt_len']}!"
        print(f"  Prompt {p['prompt_len']:5d} ({p['kv_total_mb']:6.1f} MiB KV): "
              f"Bulk G=36 wait={p['bulk_g36']['kv_wait_ms']:6.2f}ms (TTFT {p['bulk_g36']['ttft_ms']:7.2f}ms) | "
              f"Stream G=1 wait={p['stream_g1']['kv_wait_ms']:5.2f}ms (TTFT {p['stream_g1']['ttft_ms']:7.2f}ms) | "
              f"cut={p['wait_reduction_pct']:.2f}%")
    print(f"  Concurrent Decode@512: {hw['concurrent_decode_512']}")

    hw["build_summary"] = res.summary
    out_file = ROOT / "logs/results/1p1d_streaming_k500sm.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(hw, indent=2), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
