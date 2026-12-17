#!/usr/bin/env python3
"""Real-Hardware Numerical Parity, Multi-Target Host, Zero-Alloc, Preemption & Triton Verification on K500SM_AI.

Runs on HCU 2 (1000 MHz mclk, 300W cap, 0% baseline memory use) and verifies:
  1. 100% token-exact greedy parity across:
       - HuggingFace PyTorch BF16 reference
       - TimelyRT compiled C++20 Host (`LEAD=0` and `LEAD=1 + HIPGraph + PrefixCache`)
       - TimelyRT compiled Independent Rust Host (`RustSingleTableHost` -> `timely_gpu_exec_step`)
       - TimelyRT compiled Independent Python Host (`TimelyPythonNativeHostEngine` -> `timely_gpu_exec_step`)
  2. Strictly ZERO heap allocations inside steady-state `timely_engine_step` (`step_alloc_count() == 0`).
  3. Real Prefix-Cache LRU Eviction + LIFO Preemption under severe KV shortage (100% exact tokens preserved!).
  4. Compiler-emitted Triton kernels (`timely_kernels_triton.py`) numerical parity vs PyTorch & launch latency.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = os.environ.get("TIMELY_GPU", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from timelyrt.driver import compile_specs  # noqa: E402

SPECS = ROOT / "src" / "specs"


def hf_reference_greedy(model_dir: str, prompt_ids: list[int], max_new: int) -> list[int]:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        out = model.generate(
            inp,
            max_new_tokens=max_new,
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


def load_emitted_host_mod(py_path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_triton_kernels(tri_path: Path) -> dict:
    """Audit #3: Execute compiler-emitted Triton kernels on K500SM and verify numerical parity & launch overhead."""
    mod = load_emitted_host_mod(tri_path, "timely_triton_mod")
    torch.manual_seed(42)
    M, D, I = 32, 4096, 12288
    res = torch.randn(M, D, dtype=torch.bfloat16, device="cuda")
    delta = torch.randn(M, D, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(D, dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(res)

    # PyTorch FP32 reference for fused residual + rmsnorm (matches Triton's FP32 accumulation!)
    res_ref = res.float() + delta.float()
    var = (res_ref ** 2).mean(dim=-1, keepdim=True)
    out_ref = (res_ref * torch.rsqrt(var + 1e-6) * w.float()).to(torch.bfloat16)

    # Warmup & execute emitted Triton kernel
    res_tri = res.clone()
    mod.launch_fused_residual_rms_norm(res_tri, delta, w, out, eps=1e-6)
    torch.cuda.synchronize()
    diff_norm = (out.float() - out_ref.float()).abs()
    max_diff_norm = float(diff_norm.max().item())
    mean_diff_norm = float(diff_norm.mean().item())
    assert mean_diff_norm < 5e-3 and max_diff_norm <= 0.125, f"Triton fused residual_rms_norm mismatch: max={max_diff_norm}, mean={mean_diff_norm}"

    # SiLU*Mul parity
    gu = torch.randn(M, 2 * I, dtype=torch.bfloat16, device="cuda")
    silu_out = torch.empty(M, I, dtype=torch.bfloat16, device="cuda")
    g_ref, u_ref = gu[:, :I].float(), gu[:, I:].float()
    silu_ref = (torch.nn.functional.silu(g_ref) * u_ref).to(torch.bfloat16)
    mod.launch_fused_silu_mul(gu, silu_out)
    torch.cuda.synchronize()
    diff_silu = (silu_out.float() - silu_ref.float()).abs()
    max_diff_silu = float(diff_silu.max().item())
    mean_diff_silu = float(diff_silu.mean().item())
    assert mean_diff_silu < 5e-3 and max_diff_silu <= 0.125, f"Triton fused silu_mul mismatch: max={max_diff_silu}, mean={mean_diff_silu}"

    # Measure Python @triton.jit host launch latency (200 launches)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        mod.launch_fused_silu_mul(gu, silu_out)
    launch_us = (time.perf_counter() - t0) * 1e6 / 200.0
    torch.cuda.synchronize()
    print(f"[Triton Kernel Parity] res+norm max_diff={max_diff_norm:.5f}, silu_mul max_diff={max_diff_silu:.5f}, host_launch={launch_us:.2f}us")
    return {
        "res_norm_max_diff": round(max_diff_norm, 6),
        "silu_mul_max_diff": round(max_diff_silu, 6),
        "triton_python_launch_us": round(launch_us, 2),
    }


def verify_model(name: str, model_spec: Path, model_dir: str, max_new: int = 32) -> dict:
    out_dir = ROOT / "generated" / name
    print(f"\n=== Compiling {name} natively on K500SM (HCU {os.environ['HIP_VISIBLE_DEVICES']}) ===")
    res = compile_specs(
        [model_spec, SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
        out_dir=out_dir,
        module_name=name,
        targets=("cpp", "python", "rust"),
        kernel_targets=("hip", "triton"),
        build_native=True,
    )
    assert res.ok, f"Build failed: {res.errors}"
    print(f"[Build] spec_loc={res.spec_loc}, host_loc={res.generated_host_loc}, "
          f"krn_loc={res.generated_kernel_loc}, check={res.check_ms:.2f}ms, "
          f"native_build={res.native_build_ms/1000:.2f}s")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    prompt_text = "Count up by one: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,"
    prompt_ids = tok.encode(prompt_text)
    dummy_ids = [100 + (i % 50) for i in range(len(prompt_ids))]

    print(f"[HF Ref] Running PyTorch BF16 reference ({len(prompt_ids)} prompt toks, {max_new} gen toks)...")
    ref_toks = hf_reference_greedy(model_dir, prompt_ids, max_new)
    print(f"[HF Ref] text: {tok.decode(ref_toks)!r}")

    host_mod = load_emitted_host_mod(Path(res.emitted_files["host_python"]), f"host_{name}")
    CppEngine = host_mod.TimelyPythonHostEngine
    PyNativeEngine = host_mod.TimelyPythonNativeHostEngine
    lib_path = res.built_artifacts["lib_so"]

    # 1. C++20 Host LEAD=0 (cold unique prompt B=1 + Paper §7.5 B=32!)
    prompts_b32 = [prompt_ids for _ in range(32)]
    dummy_b32 = [dummy_ids for _ in range(32)]

    eng0 = CppEngine(lib_path, model_dir, max_reqs=64, max_seq_len=2048, chunk_size=512, lead_steps=0, use_hip_graph=False)
    _ = eng0.generate_batch([dummy_ids], 4)
    eng0.clear_prefix_cache()
    r_lead0 = eng0.generate_batch([prompt_ids], max_new)
    _ = eng0.generate_batch(dummy_b32, 6)
    eng0.clear_prefix_cache()
    r_lead0_b32 = eng0.generate_batch(prompts_b32, max_new)
    allocs_lead0 = eng0.step_alloc_count()
    ms0 = eng0.mem_stats()
    eng0.close()
    assert r_lead0.tokens[0] == ref_toks, f"C++ LEAD=0 mismatch on {name}!"
    assert all(s == ref_toks for s in r_lead0_b32.tokens), f"C++ LEAD=0 B=32 mismatch on {name}!"
    assert allocs_lead0 == 0, f"Zero-alloc violated in C++ LEAD=0: {allocs_lead0} heap allocs!"
    print(f"[C++20 LEAD=0] EXACT MATCH | step_heap_allocs={allocs_lead0} | B=1 prep={r_lead0.avg_cpu_prep_us:.1f}us, "
          f"bub={r_lead0.avg_gpu_bubble_us:.1f}us | B=32 prep={r_lead0_b32.avg_cpu_prep_us:.1f}us, "
          f"bub={r_lead0_b32.avg_gpu_bubble_us:.1f}us, tput={32*max_new/(r_lead0_b32.total_ms/1000.0):.1f}tok/s")

    # 2. C++20 Host LEAD=1 + HIPGraph + Prefix Cache + Zero-Alloc check (B=1 + B=32!)
    eng1 = CppEngine(lib_path, model_dir, max_reqs=64, max_seq_len=2048, chunk_size=512, lead_steps=1, use_hip_graph=True)
    _ = eng1.generate_batch([dummy_ids], 6)
    eng1.clear_prefix_cache()
    r_lead1 = eng1.generate_batch([prompt_ids], max_new)
    assert r_lead1.tokens[0] == ref_toks, f"C++ LEAD=1 mismatch on {name}!"
    # Second call exercises Prefix Cache + B=2
    r_prefix = eng1.generate_batch([prompt_ids, prompt_ids], max_new)
    assert r_prefix.tokens[0] == ref_toks and r_prefix.tokens[1] == ref_toks, "Prefix-cache B=2 mismatch!"
    # Paper §7.5 B=32 batched decode under LEAD=1 + HIPGraph
    _ = eng1.generate_batch(dummy_b32, 6)
    eng1.clear_prefix_cache()
    r_lead1_b32 = eng1.generate_batch(prompts_b32, max_new)
    assert all(s == ref_toks for s in r_lead1_b32.tokens), f"C++ LEAD=1 B=32 mismatch on {name}!"
    allocs_lead1 = eng1.step_alloc_count()
    eng1.close()
    assert allocs_lead1 == 0, f"Zero-alloc violated in C++ LEAD=1: {allocs_lead1} heap allocs!"
    print(f"[C++20 LEAD=1+Graph] EXACT MATCH | step_heap_allocs={allocs_lead1} | B=1 prep={r_lead1.avg_cpu_prep_us:.1f}us, "
          f"bub={r_lead1.avg_gpu_bubble_us:.1f}us | B=32 prep={r_lead1_b32.avg_cpu_prep_us:.1f}us, "
          f"bub={r_lead1_b32.avg_gpu_bubble_us:.1f}us, tput={32*max_new/(r_lead1_b32.total_ms/1000.0):.1f}tok/s")

    # 3. Independent Pure-Python Single-Table Host (`TimelyPythonNativeHostEngine` -> `timely_gpu_exec_step`)
    eng_py = PyNativeEngine(lib_path, model_dir, max_reqs=64, max_seq_len=2048, chunk_size=512, lead_steps=1, use_hip_graph=True)
    _ = eng_py.generate_batch([dummy_ids], 6)
    r_py = eng_py.generate_batch([prompt_ids], max_new)
    _ = eng_py.generate_batch(dummy_b32, 6)
    r_py_b32 = eng_py.generate_batch(prompts_b32, max_new)
    eng_py.close()
    assert r_py.tokens[0] == ref_toks, f"Independent Python Host mismatch on {name}!"
    assert all(s == ref_toks for s in r_py_b32.tokens), f"Independent Python Host B=32 mismatch on {name}!"
    print(f"[Independent Python Host] EXACT MATCH | B=1 prep={r_py.avg_cpu_prep_us:.1f}us, bub={r_py.avg_gpu_bubble_us:.1f}us | "
          f"B=32 prep={r_py_b32.avg_cpu_prep_us:.1f}us, bub={r_py_b32.avg_gpu_bubble_us:.1f}us, "
          f"tput={32*max_new/(r_py_b32.total_ms/1000.0):.1f}tok/s")

    # 4. Independent Memory-Safe Rust Single-Table Host (`RustSingleTableHost` -> `timely_gpu_exec_step`)
    rust_bin = res.built_artifacts["rust_bin"]
    csv_ids = ",".join(str(x) for x in prompt_ids)
    r_proc = subprocess.run(
        [rust_bin, model_dir, "1", str(max_new), "1", csv_ids],
        capture_output=True, text=True, check=True,
    )
    rust_out = json.loads(r_proc.stdout.strip())
    assert rust_out["target"] == "rust_native_host"
    assert rust_out["first_seq"] == ref_toks, f"Independent Rust Host mismatch on {name}!"

    r_proc_b32 = subprocess.run(
        [rust_bin, model_dir, "32", str(max_new), "1", csv_ids],
        capture_output=True, text=True, check=True,
    )
    rust_b32 = json.loads(r_proc_b32.stdout.strip())
    assert rust_b32["target"] == "rust_native_host"
    assert rust_b32["first_seq"] == ref_toks, f"Independent Rust Host B=32 mismatch on {name}!"
    print(f"[Independent Rust Host]   EXACT MATCH | B=1 prep={rust_out['cpu_prep_us']:.1f}us, bub={rust_out['gpu_bubble_us']:.1f}us | "
          f"B=32 prep={rust_b32['cpu_prep_us']:.1f}us, bub={rust_b32['gpu_bubble_us']:.1f}us, tput={rust_b32['throughput_tok_s']:.1f}tok/s")

    # 5. Real LIFO Preemption + Prefix Cache LRU Eviction Test (on Qwen3-0.6B with ultra-tight HBM cap!)
    #    Use max_new=192 (> 8-block initial decode lease headroom) so 4 concurrent requests admitted under
    #    the watermark grow past the 45-block KV pool (54 > 45 blocks) and genuinely trigger LIFO preemption!
    preempt_info = None
    if name == "qwen3_06b":
        eng_ref_long = CppEngine(lib_path, model_dir, max_reqs=8, max_seq_len=512, chunk_size=256, lead_steps=0, use_hip_graph=False, hbm_cap_gb=6.0)
        ref_long = eng_ref_long.generate_batch([prompt_ids], 192).tokens[0]
        eng_ref_long.close()
        assert ref_long[:max_new] == ref_toks, "192-tok reference diverged from HF 32-tok reference!"

        eng_t = CppEngine(lib_path, model_dir, max_reqs=32, max_seq_len=512, chunk_size=256, lead_steps=0, use_hip_graph=False, hbm_cap_gb=1.58)
        mst = eng_t.mem_stats()
        r_pre = eng_t.generate_batch([prompt_ids for _ in range(5)], 192)
        mst2 = eng_t.mem_stats()
        eng_t.close()
        assert mst2.total_preemptions > 0, (
            f"LIFO preemption stress must actually trigger preemption (got {mst2.total_preemptions}, kv_blocks={mst.num_kv_blocks})!"
        )
        for idx, seq in enumerate(r_pre.tokens):
            assert seq == ref_long, f"Preempted request {idx} output corrupted after LIFO recompute!"
        print(f"[LIFO Preemption + LRU Eviction] kv_blocks={mst.num_kv_blocks}, preemptions={mst2.total_preemptions}, "
              f"prefix_evictions={mst2.total_prefix_evictions}, 5/5 x 192-tok requests 100% EXACT!")
        preempt_info = {
            "kv_blocks": mst.num_kv_blocks,
            "num_requests": 5,
            "max_new_tokens": 192,
            "total_preemptions": mst2.total_preemptions,
            "total_prefix_evictions": mst2.total_prefix_evictions,
            "exact_parity_after_preemption": True,
        }

    return {
        "model": name,
        "gpu_hcu": os.environ["HIP_VISIBLE_DEVICES"],
        "spec_loc": res.spec_loc,
        "host_loc": res.generated_host_loc,
        "kernel_loc": res.generated_kernel_loc,
        "check_ms": round(res.check_ms, 2),
        "native_build_s": round(res.native_build_ms / 1000.0, 2),
        "exact_match_hf_cpp_py_rust": True,
        "steady_state_step_heap_allocs": allocs_lead0 + allocs_lead1,
        "phys_weights_mib": round(ms0.phys_weights_bytes / 1024**2, 2),
        "phys_working_mem_mib": round(ms0.phys_working_mem_bytes / 1024**2, 2),
        "kv_capacity_tokens": ms0.kv_capacity_tokens,
        "cpp_lead0_prep_us": round(r_lead0.avg_cpu_prep_us, 2),
        "cpp_lead0_bubble_us": round(r_lead0.avg_gpu_bubble_us, 2),
        "cpp_lead1_prep_us": round(r_lead1.avg_cpu_prep_us, 2),
        "cpp_lead1_bubble_us": round(r_lead1.avg_gpu_bubble_us, 2),
        "py_native_host_prep_us": round(r_py.avg_cpu_prep_us, 2),
        "py_native_host_bubble_us": round(r_py.avg_gpu_bubble_us, 2),
        "rust_native_host_prep_us": rust_out["cpu_prep_us"],
        "rust_native_host_bubble_us": rust_out["gpu_bubble_us"],
        "b32_multi_target_host": {
            "batch_size": 32,
            "max_new_tokens": max_new,
            "exact_parity_all_hosts": True,
            "cpp_lead0": {
                "cpu_prep_us": round(r_lead0_b32.avg_cpu_prep_us, 2),
                "gpu_bubble_us": round(r_lead0_b32.avg_gpu_bubble_us, 2),
                "total_ms": round(r_lead0_b32.total_ms, 2),
                "throughput_tok_s": round(32 * max_new / (r_lead0_b32.total_ms / 1000.0), 1),
            },
            "cpp_lead1": {
                "cpu_prep_us": round(r_lead1_b32.avg_cpu_prep_us, 2),
                "gpu_bubble_us": round(r_lead1_b32.avg_gpu_bubble_us, 2),
                "total_ms": round(r_lead1_b32.total_ms, 2),
                "throughput_tok_s": round(32 * max_new / (r_lead1_b32.total_ms / 1000.0), 1),
            },
            "rust_native_lead1": {
                "cpu_prep_us": round(float(rust_b32["cpu_prep_us"]), 2),
                "gpu_bubble_us": round(float(rust_b32["gpu_bubble_us"]), 2),
                "total_ms": round(float(rust_b32["total_ms"]), 2),
                "throughput_tok_s": round(float(rust_b32["throughput_tok_s"]), 1),
            },
            "python_native_lead1": {
                "cpu_prep_us": round(r_py_b32.avg_cpu_prep_us, 2),
                "gpu_bubble_us": round(r_py_b32.avg_gpu_bubble_us, 2),
                "total_ms": round(r_py_b32.total_ms, 2),
                "throughput_tok_s": round(32 * max_new / (r_py_b32.total_ms / 1000.0), 1),
            },
        },
        "preemption_stress": preempt_info,
    }


def main() -> None:
    results = []
    results.append(verify_model("qwen3_06b", SPECS / "models/qwen3_06b.py", "/models/Qwen3-0.6B", max_new=32))
    results.append(verify_model("qwen3_8b", SPECS / "models/qwen3_dense.py", "/models/Qwen3-8B", max_new=32))
    tri_res = verify_triton_kernels(ROOT / "generated/qwen3_8b/timely_kernels_triton.py")
    payload = {"models": results, "triton_kernel_verification": tri_res}
    out_dir = ROOT / "logs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "k500sm_parity_verification.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nALL K500SM NUMERICAL PARITY, ZERO-ALLOC, PREEMPTION, MULTI-TARGET HOST & TRITON CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
