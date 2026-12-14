"""Codegen tests for M5 Multi-Target Host (C++20, Python, Rust) & Kernel (HIP, Triton) Emitters."""

import ast
import tempfile
from pathlib import Path

from timelyrt.driver import compile_specs

SPECS = Path(__file__).resolve().parents[2] / "src" / "specs"


def test_compile_all_targets_qwen3_06b_and_8b():
    for model_name, model_file in [
        ("qwen3_06b", SPECS / "models/qwen3_06b.py"),
        ("qwen3_8b", SPECS / "models/qwen3_dense.py"),
    ]:
        with tempfile.TemporaryDirectory() as td:
            res = compile_specs(
                [model_file, SPECS / "flows/continuous_batch.py", SPECS / "hardware/k500sm_1x.py"],
                out_dir=td,
                module_name=model_name,
                targets=("cpp", "python", "rust"),
                kernel_targets=("hip", "triton"),
                build_native=False,
            )
            assert res.ok, f"Compile failed for {model_name}: {res.errors}"
            assert res.spec_loc <= 150
            assert res.generated_host_loc > 200
            assert res.generated_kernel_loc > 200

            out = Path(td)
            for fname in (
                "ir_l1.mlir",
                "ir_l2.mlir",
                "ir_l3.mlir",
                "timely_ffi.h",
                "timely_hip_rt.hpp",
                "timely_kernels.hip",
                "timely_kernels_triton.py",
                "engine_host.cpp",
                "engine_host.py",
                "engine_host.rs",
                "compile_summary.json",
            ):
                assert (out / fname).exists(), f"Missing generated file: {fname}"

            # Verify emitted Python files parse cleanly as valid Python syntax
            ast.parse((out / "engine_host.py").read_text(encoding="utf-8"))
            ast.parse((out / "timely_kernels_triton.py").read_text(encoding="utf-8"))

            # Verify no external framework imports in generated Python runtime
            py_txt = (out / "engine_host.py").read_text(encoding="utf-8")
            assert "import vllm" not in py_txt
            assert "import sglang" not in py_txt

            # Verify K500SM wavefront=64 in generated HIP kernels
            hip_txt = (out / "timely_kernels.hip").read_text(encoding="utf-8")
            assert "WF_SIZE = 64" in hip_txt
            assert "timely_fused_qk_norm_rope_kv_store_bf16" in hip_txt
            assert "timely_fused_residual_rms_norm_bf16" in hip_txt
