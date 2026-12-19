"""End-to-End TimelyRT Compiler Driver (`timelyc`) (Section 3.2, 6, Table 1).

Pipeline:
  Timely specs (Model + Flow/Schedule + Hardware)
    -> [M1] Pure AST Parser -> L1 Domain IR
    -> [M3] O(L) Static Well-Formedness Checker (rejects invalid schedules before lowering!)
    -> [M4] L1->L2->L3 Co-Optimization Passes (fusion, collective rewrites, HBM co-plan, cost model, streams/rings)
    -> [M3] L3 Zero-Allocation & Resource Budget Verifier
    -> [M5] Multi-Target Code Emission:
           Host:   C++20 (`engine_host.cpp`), Python (`engine_host.py`), Rust (`engine_host.rs`)
           Kernel: HIP C++ (`timely_kernels.hip`), Triton (`timely_kernels_triton.py`)
    -> Optional Native Build (`hipcc -O3 -std=c++20 --offload-arch=gfx928`, `rustc -O`) with warm/cold timing!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from timely.ast_parser import parse_files
from timelyrt.backends.emit_host_cpp import emit_host_cpp
from timelyrt.backends.emit_host_python import emit_host_python
from timelyrt.backends.emit_host_rust import emit_host_rust
from timelyrt.backends.emit_kernel_hip import emit_hip_kernels
from timelyrt.backends.emit_kernel_triton import emit_triton_kernels
from timelyrt.backends.emit_hybrid_cpp import emit_hybrid_engine_cpp, emit_hybrid_kernels_hip
from timelyrt.backends.emit_multi_dcu_cpp import (
    emit_1p1d_engine_cpp,
    emit_moe_ep2_engine_cpp,
    emit_tp2_engine_cpp,
)
from timelyrt.ir.printer import print_l1, print_l2, print_l3
from timelyrt.passes import run_optimization_pipeline
from timelyrt.semantics.checker import CheckReport, check_module
from timelyrt.semantics.translation_validator import validate_translation


RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"


@dataclass
class CompileResult:
    ok: bool
    module_name: str
    out_dir: Path
    spec_loc: int = 0
    generated_host_loc: int = 0
    generated_kernel_loc: int = 0
    check_ms: float = 0.0
    optimize_ms: float = 0.0
    emit_ms: float = 0.0
    native_build_ms: float = 0.0
    emitted_files: Dict[str, str] = field(default_factory=dict)
    built_artifacts: Dict[str, str] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    summary: Dict[str, object] = field(default_factory=dict)


def _loc(text: str) -> int:
    return sum(1 for ln in text.splitlines() if ln.strip())


def _emit_separate_kernel_bridge(hip_src: str) -> Tuple[str, str]:
    """Generate `(timely_kernels_tu.hip, timely_kernels_api.hpp)` for genuine Kernel/Host
    separate native compilation & SHA-256 kernel caching (Round 6 Audit P1-2).

    `timely_kernels_tu.hip` is compiled ONCE by `hipcc --offload-arch=gfx928` into a cached
    `libtimely_kernels_<sha16>.so`. `engine_host.cpp` includes `timely_kernels_api.hpp` and
    compiles via plain `g++ -O3 -std=c++20` (~1s) whenever only schedule/flow changes!
    """
    kernels: List[Tuple[str, str, str]] = []
    # Strip C/C++ comments BEFORE matching parameter lists so parentheses inside comments
    # (e.g., `// (exp(-exp(A_log)))`) never truncate parameter parsing!
    src_nocomment = re.sub(r"/\*.*?\*/", "", hip_src, flags=re.S)
    src_nocomment = re.sub(r"//[^\n]*", "", src_nocomment)
    # Match every non-template `__global__ [__launch_bounds__(...)] void <name>(<params>)`
    pat = re.compile(
        r"(?m)^\s*__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s+)?void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)"
    )
    for m in pat.finditer(src_nocomment):
        # Skip template kernels (preceded by `template<...>` within previous 2 non-blank lines, e.g. with `__launch_bounds__`)
        prefix_lines = [ln.strip() for ln in src_nocomment[:m.start()].splitlines() if ln.strip()]
        if any(ln.startswith("template") for ln in prefix_lines[-2:]):
            continue
        kname = m.group(1)
        clean = m.group(2)
        parts = [p.strip() for p in clean.split(",") if p.strip()]
        decl_parts: List[str] = []
        arg_names: List[str] = []
        for p in parts:
            p_no_res = re.sub(r"\b__restrict__\b", "", p)
            p_no_res = " ".join(p_no_res.split())
            nm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", p_no_res)
            if not nm:
                continue
            decl_parts.append(p_no_res)
            arg_names.append(nm.group(1))
        kernels.append((kname, ", ".join(decl_parts), ", ".join(arg_names)))

    has_flash = "timely_run_flash_prefill_gqa_bf16" in hip_src
    has_flash_batched = "timely_run_flash_prefill_gqa_batched_bf16" in hip_src
    has_packed_gemm = "timely_run_packed_mmac_gemm_bf16" in hip_src
    has_packed_gate_up_silu = "timely_run_packed_gate_up_silu_bf16" in hip_src
    has_gqa_decode = "timely_run_paged_gqa_decode_bf16" in hip_src

    tu_lines = [
        '// Auto-generated separate GPU kernel compilation unit (cached by SHA-256)',
        '#include <hip/hip_runtime.h>',
        '#include <hip/hip_bfloat16.h>',
        '#include <hipblas/hipblas.h>',
        '#include <cstdint>',
        '#include "timely_hip_rt.hpp"',
        '#include "timely_kernels.hip"',
        '',
        'namespace timelyrt_kernels {',
    ]
    api_lines = [
        '// Auto-generated pure-C++20 host kernel launcher bridge (zero AMDGPU device code!)',
        '#pragma once',
        '#include <hip/hip_runtime.h>',
        '#include <hip/hip_bfloat16.h>',
        '#include <hipblas/hipblas.h>',
        '#include <cstdint>',
        '#include "timely_hip_rt.hpp"',
        '',
        'namespace timelyrt_kernels {',
        'static constexpr int WF_SIZE = 64;',
        'static constexpr int BLOCK_THREADS = 256;',
    ]

    if has_flash:
        flash_sig = (
            "hipStream_t stream, hipblasHandle_t blas, timelyrt::FlashPrefillScratch& sc, "
            "const hip_bfloat16* q_in, const hip_bfloat16* k_cache_layer, "
            "const hip_bfloat16* v_cache_layer, const int32_t* block_table_r, "
            "hip_bfloat16* o_out, int q_off, int M_q, int q_pos_start, "
            "int Hq, int Hk, int Dh, int block_size, float sm_scale"
        )
        tu_lines.append(f'void timely_run_flash_prefill_gqa_bf16_api({flash_sig}) {{')
        tu_lines.append(
            '    timely_run_flash_prefill_gqa_bf16('
            'stream, blas, sc, q_in, k_cache_layer, v_cache_layer, block_table_r, '
            'o_out, q_off, M_q, q_pos_start, Hq, Hk, Dh, block_size, sm_scale);'
        )
        tu_lines.append('}')
        api_lines.append(f'void timely_run_flash_prefill_gqa_bf16_api({flash_sig});')
        api_lines.append(f'inline void timely_run_flash_prefill_gqa_bf16({flash_sig}) {{')
        api_lines.append(
            '    timely_run_flash_prefill_gqa_bf16_api('
            'stream, blas, sc, q_in, k_cache_layer, v_cache_layer, block_table_r, '
            'o_out, q_off, M_q, q_pos_start, Hq, Hk, Dh, block_size, sm_scale);'
        )
        api_lines.append('}')

    if has_flash_batched:
        fb_sig = (
            "hipStream_t stream, const hip_bfloat16* q_in, const hip_bfloat16* k_cache_layer, "
            "const hip_bfloat16* v_cache_layer, const int32_t* block_tables, const int32_t* seg_meta, "
            "hip_bfloat16* o_out, int num_segs, int max_seg_toks, int max_blocks_per_req, "
            "int Hq, int Hk, int Dh, int block_size, float sm_scale"
        )
        tu_lines.append(f'void timely_run_flash_prefill_gqa_batched_bf16_api({fb_sig}) {{')
        tu_lines.append(
            '    timely_run_flash_prefill_gqa_batched_bf16('
            'stream, q_in, k_cache_layer, v_cache_layer, block_tables, seg_meta, o_out, '
            'num_segs, max_seg_toks, max_blocks_per_req, Hq, Hk, Dh, block_size, sm_scale);'
        )
        tu_lines.append('}')
        api_lines.append(f'void timely_run_flash_prefill_gqa_batched_bf16_api({fb_sig});')
        api_lines.append(f'inline void timely_run_flash_prefill_gqa_batched_bf16({fb_sig}) {{')
        api_lines.append(
            '    timely_run_flash_prefill_gqa_batched_bf16_api('
            'stream, q_in, k_cache_layer, v_cache_layer, block_tables, seg_meta, o_out, '
            'num_segs, max_seg_toks, max_blocks_per_req, Hq, Hk, Dh, block_size, sm_scale);'
        )
        api_lines.append('}')

    if has_packed_gemm:
        pgemm_sig = (
            "hipStream_t stream, const hip_bfloat16* A, const hip_bfloat16* B_pack, "
            "hip_bfloat16* C, int M, int N, int K"
        )
        tu_lines.append(f'void timely_run_packed_mmac_gemm_bf16_api({pgemm_sig}) {{')
        tu_lines.append('    timely_run_packed_mmac_gemm_bf16(stream, A, B_pack, C, M, N, K);')
        tu_lines.append('}')
        api_lines.append(f'void timely_run_packed_mmac_gemm_bf16_api({pgemm_sig});')
        api_lines.append(f'inline void timely_run_packed_mmac_gemm_bf16({pgemm_sig}) {{')
        api_lines.append('    timely_run_packed_mmac_gemm_bf16_api(stream, A, B_pack, C, M, N, K);')
        api_lines.append('}')

    if has_packed_gate_up_silu:
        pgus_sig = (
            "hipStream_t stream, const hip_bfloat16* A, const hip_bfloat16* B_gate_pack, "
            "const hip_bfloat16* B_up_pack, hip_bfloat16* C, int M, int I, int K"
        )
        tu_lines.append(f'void timely_run_packed_gate_up_silu_bf16_api({pgus_sig}) {{')
        tu_lines.append('    timely_run_packed_gate_up_silu_bf16(stream, A, B_gate_pack, B_up_pack, C, M, I, K);')
        tu_lines.append('}')
        api_lines.append(f'void timely_run_packed_gate_up_silu_bf16_api({pgus_sig});')
        api_lines.append(f'inline void timely_run_packed_gate_up_silu_bf16({pgus_sig}) {{')
        api_lines.append('    timely_run_packed_gate_up_silu_bf16_api(stream, A, B_gate_pack, B_up_pack, C, M, I, K);')
        api_lines.append('}')

    if has_gqa_decode:
        dec_sig_tu = (
            "hipStream_t stream, const hip_bfloat16* q, const hip_bfloat16* k_cache_layer, "
            "const hip_bfloat16* v_cache_layer, const int32_t* block_tables, "
            "const int32_t* token_req_idx, const int32_t* positions, hip_bfloat16* out, "
            "int num_tokens, int Hq, int Hk, int Dh, int block_size, int max_blocks_per_req, float sm_scale, "
            "float* splitk_part_o, float* splitk_part_ml, int splitk_max_tok_splits"
        )
        dec_sig_api = (
            "hipStream_t stream, const hip_bfloat16* q, const hip_bfloat16* k_cache_layer, "
            "const hip_bfloat16* v_cache_layer, const int32_t* block_tables, "
            "const int32_t* token_req_idx, const int32_t* positions, hip_bfloat16* out, "
            "int num_tokens, int Hq, int Hk, int Dh, int block_size, int max_blocks_per_req, float sm_scale, "
            "float* splitk_part_o = nullptr, float* splitk_part_ml = nullptr, int splitk_max_tok_splits = 0"
        )
        tu_lines.append(f'void timely_run_paged_gqa_decode_bf16_api({dec_sig_tu}) {{')
        tu_lines.append(
            '    timely_run_paged_gqa_decode_bf16('
            'stream, q, k_cache_layer, v_cache_layer, block_tables, token_req_idx, positions, '
            'out, num_tokens, Hq, Hk, Dh, block_size, max_blocks_per_req, sm_scale, '
            'splitk_part_o, splitk_part_ml, splitk_max_tok_splits);'
        )
        tu_lines.append('}')
        api_lines.append(f'void timely_run_paged_gqa_decode_bf16_api({dec_sig_tu});')
        api_lines.append(f'inline void timely_run_paged_gqa_decode_bf16({dec_sig_api}) {{')
        api_lines.append(
            '    timely_run_paged_gqa_decode_bf16_api('
            'stream, q, k_cache_layer, v_cache_layer, block_tables, token_req_idx, positions, '
            'out, num_tokens, Hq, Hk, Dh, block_size, max_blocks_per_req, sm_scale, '
            'splitk_part_o, splitk_part_ml, splitk_max_tok_splits);'
        )
        api_lines.append('}')

    tu_lines.append('extern "C" {')
    api_lines.append('extern "C" {')
    for kname, decls, args in kernels:
        comma_d = (", " + decls) if decls else ""
        comma_a = (", " + args) if args else ""
        sig = (
            f"void timely_launch_{kname}("
            f"unsigned _gx, unsigned _gy, unsigned _gz, "
            f"unsigned _bx, unsigned _by, unsigned _bz, "
            f"size_t _sm, hipStream_t _st{comma_d})"
        )
        api_lines.append(sig + ";")
        tu_lines.append(sig + " {")
        tu_lines.append(
            f"    hipLaunchKernelGGL({kname}, dim3(_gx, _gy, _gz), dim3(_bx, _by, _bz), _sm, _st{comma_a});"
        )
        tu_lines.append("}")
    tu_lines.append('} // extern "C"')
    tu_lines.append('} // namespace timelyrt_kernels')
    api_lines.append('} // extern "C"')
    api_lines.append('} // namespace timelyrt_kernels')
    api_lines.extend([
        '',
        '#ifdef hipLaunchKernelGGL',
        '#undef hipLaunchKernelGGL',
        '#endif',
        '#define hipLaunchKernelGGL(K, g, b, sm, st, ...) \\',
        '    do { \\',
        '        dim3 _tg = (g); dim3 _tb = (b); \\',
        '        ::timelyrt_kernels::timely_launch_##K( \\',
        '            _tg.x, _tg.y, _tg.z, _tb.x, _tb.y, _tb.z, (size_t)(sm), (st), ##__VA_ARGS__); \\',
        '    } while (0)',
    ])
    return "\n".join(tu_lines) + "\n", "\n".join(api_lines) + "\n"


def compile_specs(
    spec_paths: Sequence[Union[str, Path]],
    out_dir: Union[str, Path],
    *,
    module_name: str = "timely_engine",
    targets: Sequence[str] = ("cpp", "python", "rust"),
    kernel_targets: Sequence[str] = ("hip", "triton"),
    timeof_policy: str = "full_fusion",
    hbm_cap_bytes: Optional[int] = None,
    build_native: bool = False,
    kernel_cache_dir: Optional[Union[str, Path]] = None,
    auto_search: bool = False,
    validate_ir: bool = True,
) -> CompileResult:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    res = CompileResult(ok=False, module_name=module_name, out_dir=out_path)

    # 1. M1 Frontend: Pure AST -> L1 Domain IR
    l1 = parse_files(spec_paths, module_name=module_name)
    res.spec_loc = sum(l1.source_loc.values())

    # 2. M3 Static Well-Formedness Check on L1
    rep: CheckReport = check_module(l1)
    res.check_ms = rep.total_ms
    if not rep.ok:
        res.errors = [f"[{d.error_class.value}] {d.message}" for d in rep.diagnostics]
        return res

    # 3. M4 L1->L2->L3 Co-Optimization & L3 Zero-Alloc Verification
    t_opt0 = time.perf_counter()
    l2, host_ir, kernel_ir, ver = run_optimization_pipeline(
        l1, rep, timeof_policy=timeof_policy, hbm_cap_bytes=hbm_cap_bytes, auto_search=auto_search
    )
    res.optimize_ms = (time.perf_counter() - t_opt0) * 1000.0
    if not ver.ok:
        res.errors = list(ver.errors)
        return res

    # 4. M5 Emit IR dumps + Multi-Target Host & Kernel code
    t_em0 = time.perf_counter()
    (out_path / "ir_l1.mlir").write_text(print_l1(l1), encoding="utf-8")
    (out_path / "ir_l2.mlir").write_text(print_l2(l2), encoding="utf-8")
    (out_path / "ir_l3.mlir").write_text(print_l3(host_ir, kernel_ir), encoding="utf-8")

    # Copy thin runtime headers into generated engine directory so it is 100% standalone
    for hdr in ("timely_ffi.h", "timely_hip_rt.hpp"):
        shutil.copy2(RUNTIME_DIR / hdr, out_path / hdr)

    hip_src = ""
    tu_src = ""
    if "hip" in kernel_targets:
        hip_src = emit_hip_kernels(kernel_ir, host_ir=host_ir)
        if host_ir.model_arch == "qwen35_hybrid":
            hip_src = hip_src + "\n" + emit_hybrid_kernels_hip(host_ir)
        hip_file = out_path / "timely_kernels.hip"
        hip_file.write_text(hip_src, encoding="utf-8")
        res.emitted_files["kernel_hip"] = str(hip_file)
        res.generated_kernel_loc += _loc(hip_src)

        tu_src, api_src = _emit_separate_kernel_bridge(hip_src)
        (out_path / "timely_kernels_tu.hip").write_text(tu_src, encoding="utf-8")
        (out_path / "timely_kernels_api.hpp").write_text(api_src, encoding="utf-8")

    tri_src = ""
    if "triton" in kernel_targets:
        tri_src = emit_triton_kernels(kernel_ir, host_ir=host_ir)
        tri_file = out_path / "timely_kernels_triton.py"
        tri_file.write_text(tri_src, encoding="utf-8")
        res.emitted_files["kernel_triton"] = str(tri_file)
        res.generated_kernel_loc += _loc(tri_src)

    cpp_src = ""
    py_src = ""
    rs_src = ""
    if "cpp" in targets:
        if host_ir.deployment_mode == "tp_overlap":
            cpp_src = emit_tp2_engine_cpp(host_ir)
        elif host_ir.deployment_mode == "pd_stream":
            cpp_src = emit_1p1d_engine_cpp(host_ir)
        elif host_ir.model_arch == "qwen3_moe":
            cpp_src = emit_moe_ep2_engine_cpp(host_ir)
        elif host_ir.model_arch == "qwen35_hybrid":
            cpp_src = emit_hybrid_engine_cpp(host_ir)
        else:
            cpp_src = emit_host_cpp(host_ir, kernel_ir)
        cpp_file = out_path / "engine_host.cpp"
        cpp_file.write_text(cpp_src, encoding="utf-8")
        res.emitted_files["host_cpp"] = str(cpp_file)
        res.generated_host_loc += _loc(cpp_src)

    if "python" in targets:
        py_src = emit_host_python(host_ir)
        py_file = out_path / "engine_host.py"
        py_file.write_text(py_src, encoding="utf-8")
        res.emitted_files["host_python"] = str(py_file)

    if "rust" in targets:
        rs_src = emit_host_rust(host_ir)
        rs_file = out_path / "engine_host.rs"
        rs_file.write_text(rs_src, encoding="utf-8")
        res.emitted_files["host_rust"] = str(rs_file)

    res.emit_ms = (time.perf_counter() - t_em0) * 1000.0

    # 4b. Model-Agnostic EUF + Affine Layout + Placement Translation Validation Gate!
    if validate_ir:
        tv = validate_translation(
            l1,
            l2,
            host_ir,
            emitted_cpp=cpp_src,
            emitted_hip=hip_src,
            emitted_py=py_src,
            emitted_rs=rs_src,
            emitted_triton=tri_src,
        )
        if not tv.ok:
            res.errors.extend(tv.errors)
            return res

    # 5. Optional Native Compilation on Hygon DCU K500SM (Separate Kernel Cache + Host g++ + rustc!)
    kernel_cache_hit = False
    kernel_sha16 = ""
    kernel_build_ms = 0.0
    host_build_ms = 0.0
    rust_build_ms = 0.0
    if build_native:
        t_b0 = time.perf_counter()
        arch = kernel_ir.target_arch
        hipcc = shutil.which("hipcc") or "/opt/dtk/bin/hipcc"
        gxx = shutil.which("g++")
        if "cpp" in targets and Path(hipcc).exists():
            so_path = out_path / "libtimely_engine.so"
            needs_rccl = (host_ir.deployment_mode == "tp_overlap") or (host_ir.model_arch == "qwen3_moe")
            libs = ["-lhipblaslt", "-lhipblas", "-lamdhip64", "-lpthread"]
            if needs_rccl:
                libs.insert(0, "-lrccl")

            # 5a. Content-addressed GPU kernel shared library (`libtimely_kernels_<sha16>.so`)
            kcache = Path(
                kernel_cache_dir
                if kernel_cache_dir is not None
                else os.environ.get("TIMELY_KERNEL_CACHE_DIR", str(Path.home() / ".cache" / "timelyrt" / "kernels"))
            )
            kcache.mkdir(parents=True, exist_ok=True)
            kernel_sha16 = hashlib.sha256((arch + "\n" + hip_src + "\n" + tu_src).encode("utf-8")).hexdigest()[:16]
            k_so_name = f"libtimely_kernels_{kernel_sha16}.so"
            cached_k_so = kcache / k_so_name

            if cached_k_so.exists():
                kernel_cache_hit = True
            else:
                t_k0 = time.perf_counter()
                tmp_k_so = kcache / f".tmp_{k_so_name}.{os.getpid()}"
                kcmd = [
                    hipcc, "-O3", "-std=c++20", "-shared", "-fPIC",
                    f"--offload-arch={arch}",
                    "-x", "hip", str(out_path / "timely_kernels_tu.hip"),
                    "-I", str(out_path),
                    "-I", "/opt/dtk/include",
                    "-L", "/opt/dtk/lib",
                    "-lamdhip64",
                    "-o", str(tmp_k_so),
                ]
                kproc = subprocess.run(kcmd, capture_output=True, text=True)
                if kproc.returncode != 0:
                    tmp_k_so.unlink(missing_ok=True)
                    res.errors.append(f"hipcc kernel build failed:\n{kproc.stderr}\n{kproc.stdout}")
                    return res
                tmp_k_so.replace(cached_k_so)
                kernel_build_ms = (time.perf_counter() - t_k0) * 1000.0
            res.built_artifacts["kernel_so"] = str(cached_k_so)

            # 5b. Pure-C++20 host compilation via `g++` (zero AMDGPU device compile on schedule changes!)
            t_h0 = time.perf_counter()
            if gxx:
                hcmd = [
                    gxx, "-O3", "-std=c++20", "-D__HIP_PLATFORM_AMD__", "-DTIMELY_USE_SEPARATE_KERNELS",
                    "-shared", "-fPIC",
                    str(out_path / "engine_host.cpp"),
                    "-I", str(out_path),
                    "-I", "/opt/dtk/include",
                    "-L", str(kcache),
                    "-L", "/opt/dtk/lib",
                    f"-Wl,-rpath,{kcache}",
                    f"-ltimely_kernels_{kernel_sha16}",
                    *libs,
                    "-o", str(so_path),
                ]
            else:
                hcmd = [
                    hipcc, "-O3", "-std=c++20", "-DTIMELY_USE_SEPARATE_KERNELS", "-shared", "-fPIC",
                    f"--offload-arch={arch}",
                    str(out_path / "engine_host.cpp"),
                    "-I", str(out_path),
                    "-I", "/opt/dtk/include",
                    "-L", str(kcache),
                    "-L", "/opt/dtk/lib",
                    f"-Wl,-rpath,{kcache}",
                    f"-ltimely_kernels_{kernel_sha16}",
                    *libs,
                    "-o", str(so_path),
                ]
            proc = subprocess.run(hcmd, capture_output=True, text=True)
            if proc.returncode != 0:
                res.errors.append(f"host build failed:\n{proc.stderr}\n{proc.stdout}")
                return res
            host_build_ms = (time.perf_counter() - t_h0) * 1000.0
            res.built_artifacts["lib_so"] = str(so_path)

            if host_ir.deployment_mode not in ("tp_overlap", "pd_stream") and host_ir.model_arch not in ("qwen3_moe", "qwen35_hybrid"):
                # Build Rust host binary linking against libtimely_engine.so if rustc is present
                rustc = shutil.which("rustc")
                if "rust" in targets and rustc:
                    t_r0 = time.perf_counter()
                    rs_bin = out_path / "timely_engine_rust"
                    rcmd = [
                        rustc, "-O", str(out_path / "engine_host.rs"),
                        "-L", f"native={out_path}",
                        "-l", "dylib=timely_engine",
                        "-C", f"link-arg=-Wl,-rpath,{out_path}",
                        "-C", f"link-arg=-Wl,-rpath,{kcache}",
                        "-o", str(rs_bin),
                    ]
                    rproc = subprocess.run(rcmd, capture_output=True, text=True)
                    if rproc.returncode != 0:
                        res.errors.append(f"rustc build failed:\n{rproc.stderr}")
                        return res
                    rust_build_ms = (time.perf_counter() - t_r0) * 1000.0
                    res.built_artifacts["rust_bin"] = str(rs_bin)
        else:
            res.errors.append(f"Native build requested but hipcc not found at {hipcc}")
            return res
        res.native_build_ms = (time.perf_counter() - t_b0) * 1000.0

    sp = l2.schedule_plan
    mp = l2.memory_plan
    res.summary = {
        "module_name": module_name,
        "spec_loc": res.spec_loc,
        "generated_host_loc": res.generated_host_loc,
        "generated_kernel_loc": res.generated_kernel_loc,
        "check_ms": round(res.check_ms, 2),
        "optimize_ms": round(res.optimize_ms, 2),
        "emit_ms": round(res.emit_ms, 2),
        "native_build_ms": round(res.native_build_ms, 2),
        "kernel_cache_hit": kernel_cache_hit,
        "kernel_sha16": kernel_sha16,
        "kernel_build_ms": round(kernel_build_ms, 2),
        "host_build_ms": round(host_build_ms, 2),
        "rust_build_ms": round(rust_build_ms, 2),
        "fusion_stats": l2.fusion_stats,
        "schedule_plan": {
            "nb_small": sp.nb_small,
            "nb_large": sp.nb_large,
            "nb_switch_tokens": sp.nb_switch_tokens,
            "lead": sp.lead,
            "chunk_size": sp.chunk_size,
            "tile_m": sp.tile_m,
            "compute_cu_fraction": sp.compute_cu_fraction,
            "comm_cu_fraction": sp.comm_cu_fraction,
            "pd_stream_granularity": sp.pd_stream_granularity,
        },
        "memory_plan": {
            "weights_gib": round(mp.weights_bytes / 1024**3, 3) if mp else 0.0,
            "scratch_shared_mib": round(mp.scratch_shared_bytes / 1024**2, 2) if mp else 0.0,
            "scratch_unshared_mib": round(mp.scratch_unshared_bytes / 1024**2, 2) if mp else 0.0,
            "workspace_mib": round(mp.workspace_bytes / 1024**2, 2) if mp else 0.0,
            "kv_capacity_tokens": mp.kv_capacity_tokens if mp else 0,
            "h2d_copies_per_step": mp.h2d_copies_per_step if mp else 1,
        },
    }
    (out_path / "compile_summary.json").write_text(json.dumps(res.summary, indent=2), encoding="utf-8")
    res.ok = True
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="TimelyRT Compiler (timelyc)")
    ap.add_argument("specs", nargs="+", help="Timely specification files (model, flow/schedule, hardware)")
    ap.add_argument("-o", "--out-dir", required=True, help="Output directory for generated engine")
    ap.add_argument("--name", default="timely_engine", help="Compiled module name")
    ap.add_argument("--targets", default="cpp,python,rust", help="Comma-separated host targets")
    ap.add_argument("--kernels", default="hip,triton", help="Comma-separated kernel targets")
    ap.add_argument("--timeof-policy", default="full_fusion", choices=["no_fusion", "mid_chain_k", "layer_end_kv", "full_fusion"])
    ap.add_argument("--build", action="store_true", help="Invoke hipcc/rustc to compile native binaries")
    args = ap.parse_args(argv)

    res = compile_specs(
        args.specs,
        args.out_dir,
        module_name=args.name,
        targets=[t.strip() for t in args.targets.split(",") if t.strip()],
        kernel_targets=[k.strip() for k in args.kernels.split(",") if k.strip()],
        timeof_policy=args.timeof_policy,
        build_native=args.build,
    )
    if not res.ok:
        for e in res.errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res.summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
