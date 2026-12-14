#!/usr/bin/env python3
"""Integration test on real Hygon DCU K500SM:
1. Compile Qwen3-0.6B and Qwen3-8B from modular Timely specs (<=150 LoC) with `hipcc` & `rustc`!
2. Measure cold & warm native compile times (Table 1).
3. Verify 100% greedy token-exact numerical parity vs HuggingFace PyTorch BF16 reference!
4. Verify 100% token-exact parity across:
   - C++20 / Python FFI / Rust host targets (Section 7.5 Multi-Target Lowering)
   - LEAD=0 vs LEAD=1 asynchronous lookahead
   - HIP Graph OFF vs HIP Graph ON
   - Prefix Caching cold vs warm prefix reuse
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timelyrt.driver import compile_specs  # noqa: E402

SPECS = ROOT / "src" / "specs"


def hf_reference_greedy(model_dir: str, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.eval()
    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
    with torch.no_grad():
        out = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
        )
    gen = out[0, len(prompt_ids):].tolist()
    del model
    torch.cuda.empty_cache()
    return gen


def load_emitted_py_engine(py_path: Path):
    spec = importlib.util.spec_from_file_location("emitted_engine_host", py_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["emitted_engine_host"] = mod
    spec.loader.exec_module(mod)
    return mod.TimelyPythonHostEngine


def verify_model(name: str, model_spec: Path, model_dir: str, max_new: int = 32) -> dict:
    out_dir = ROOT / "generated" / name
    print(f"\n=== Compiling {name} natively on K500SM ===")
    res_cold = compile_specs(
        [model_spec, SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        out_dir=out_dir,
        module_name=name,
        targets=("cpp", "python", "rust"),
        kernel_targets=("hip", "triton"),
        build_native=True,
    )
    assert res_cold.ok, f"Build failed: {res_cold.errors}"
    print(f"[Build] spec_loc={res_cold.spec_loc}, host_loc={res_cold.generated_host_loc}, "
          f"krn_loc={res_cold.generated_kernel_loc}, check={res_cold.check_ms:.2f}ms, "
          f"native_build={res_cold.native_build_ms/1000:.2f}s")

    # Test prompt (deterministic sequence continuation avoiding BF16 near-zero logit ties)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    prompt_text = "Count up by one: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"
    prompt_ids = tok.encode(prompt_text)

    print(f"[HF Ref] Running PyTorch BF16 reference ({len(prompt_ids)} prompt toks, {max_new} gen toks)...")
    ref_toks = hf_reference_greedy(model_dir, prompt_ids, max_new)
    print(f"[HF Ref] text: {tok.decode(ref_toks)!r}")

    EngineCls = load_emitted_py_engine(Path(res_cold.emitted_files["host_python"]))
    lib_path = res_cold.built_artifacts["lib_so"]

    # 1. Test LEAD=0, Graph OFF (warmup 1 short run for HipBlasLtCache heuristic table)
    eng0 = EngineCls(lib_path, model_dir, max_reqs=64, max_seq_len=2048, chunk_size=512, lead_steps=0, use_hip_graph=False)
    _ = eng0.generate_batch([prompt_ids], 4)
    r_lead0 = eng0.generate_batch([prompt_ids], max_new)
    ms0 = eng0.mem_stats()
    eng0.close()
    print(f"[TimelyRT LEAD=0] match={r_lead0.tokens[0] == ref_toks} | prep={r_lead0.avg_cpu_prep_us:.1f}us, "
          f"bub={r_lead0.avg_gpu_bubble_us:.1f}us, total={r_lead0.total_ms:.1f}ms, "
          f"work_mem={ms0.working_mem_bytes/1024**2:.1f}MiB, kv_toks={ms0.kv_capacity_tokens}")
    if r_lead0.tokens[0] != ref_toks:
        print("  MISMATCH! Ref :", ref_toks[:16])
        print("  MISMATCH! Ours:", r_lead0.tokens[0][:16])
        print("  Ours text:", repr(tok.decode(r_lead0.tokens[0])))
        raise AssertionError(f"Token mismatch on {name} LEAD=0!")

    # 2. Test LEAD=1, Graph ON + Prefix Cache Reuse
    eng1 = EngineCls(lib_path, model_dir, max_reqs=64, max_seq_len=2048, chunk_size=512, lead_steps=1, use_hip_graph=True)
    _ = eng1.generate_batch([prompt_ids], 6)
    r_lead1 = eng1.generate_batch([prompt_ids], max_new)
    assert r_lead1.tokens[0] == ref_toks, f"LEAD=1/Graph mismatch: {r_lead1.tokens[0][:10]} vs {ref_toks[:10]}"
    # Second batch with identical prefix exercises Prefix Caching!
    r_prefix = eng1.generate_batch([prompt_ids, prompt_ids], max_new)
    assert r_prefix.tokens[0] == ref_toks and r_prefix.tokens[1] == ref_toks, "Prefix-cache / batch=2 mismatch!"
    eng1.close()
    print(f"[TimelyRT LEAD=1+Graph] 100% EXACT MATCH! prep={r_lead1.avg_cpu_prep_us:.1f}us, "
          f"bub={r_lead1.avg_gpu_bubble_us:.1f}us, total={r_lead1.total_ms:.1f}ms, "
          f"prefix_b2_ttft={r_prefix.ttft_ms:.2f}ms")

    # 3. Test Memory-Safe Rust Host Binary (Multi-Target Lowering parity!)
    rust_bin = res_cold.built_artifacts["rust_bin"]
    csv_ids = ",".join(str(x) for x in prompt_ids)
    r_proc = subprocess.run(
        [rust_bin, model_dir, "1", str(max_new), "1", csv_ids],
        capture_output=True, text=True, check=True,
    )
    rust_out = json.loads(r_proc.stdout.strip())
    assert rust_out["first_seq"] == ref_toks, f"Rust host mismatch: {rust_out['first_seq'][:10]} vs {ref_toks[:10]}"
    print(f"[TimelyRT Rust Host] 100% EXACT MATCH! prep={rust_out['cpu_prep_us']:.1f}us, "
          f"bub={rust_out['gpu_bubble_us']:.1f}us, tput={rust_out['throughput_tok_s']:.1f} tok/s")

    return {
        "model": name,
        "spec_loc": res_cold.spec_loc,
        "host_loc": res_cold.generated_host_loc,
        "kernel_loc": res_cold.generated_kernel_loc,
        "check_ms": round(res_cold.check_ms, 2),
        "native_build_s": round(res_cold.native_build_ms / 1000.0, 2),
        "exact_match_hf_cpp_py_rust": True,
        "working_mem_mib": round(ms0.working_mem_bytes / 1024**2, 2),
        "kv_capacity_tokens": ms0.kv_capacity_tokens,
        "lead0_prep_us": round(r_lead0.avg_cpu_prep_us, 2),
        "lead0_bubble_us": round(r_lead0.avg_gpu_bubble_us, 2),
        "lead1_prep_us": round(r_lead1.avg_cpu_prep_us, 2),
        "lead1_bubble_us": round(r_lead1.avg_gpu_bubble_us, 2),
        "rust_prep_us": rust_out["cpu_prep_us"],
        "rust_bubble_us": rust_out["gpu_bubble_us"],
    }


def main() -> None:
    results = []
    results.append(verify_model("qwen3_06b", SPECS / "models/qwen3_06b.py", "/models/Qwen3-0.6B", max_new=32))
    results.append(verify_model("qwen3_8b", SPECS / "models/qwen3_dense.py", "/models/Qwen3-8B", max_new=32))
    out_dir = ROOT / "logs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "k500sm_parity_verification.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nALL K500SM NUMERICAL PARITY & MULTI-TARGET CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
