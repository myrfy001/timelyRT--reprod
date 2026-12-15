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
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from timely.ast_parser import parse_files
from timelyrt.backends.emit_host_cpp import emit_host_cpp
from timelyrt.backends.emit_host_python import emit_host_python
from timelyrt.backends.emit_host_rust import emit_host_rust
from timelyrt.backends.emit_kernel_hip import emit_hip_kernels
from timelyrt.backends.emit_kernel_triton import emit_triton_kernels
from timelyrt.backends.emit_multi_dcu_cpp import emit_1p1d_engine_cpp, emit_tp2_engine_cpp
from timelyrt.ir.printer import print_l1, print_l2, print_l3
from timelyrt.passes import run_optimization_pipeline
from timelyrt.semantics.checker import CheckReport, check_module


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
        l1, rep, timeof_policy=timeof_policy, hbm_cap_bytes=hbm_cap_bytes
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

    if "hip" in kernel_targets:
        hip_src = emit_hip_kernels(kernel_ir)
        hip_file = out_path / "timely_kernels.hip"
        hip_file.write_text(hip_src, encoding="utf-8")
        res.emitted_files["kernel_hip"] = str(hip_file)
        res.generated_kernel_loc += _loc(hip_src)

    if "triton" in kernel_targets:
        tri_src = emit_triton_kernels(kernel_ir)
        tri_file = out_path / "timely_kernels_triton.py"
        tri_file.write_text(tri_src, encoding="utf-8")
        res.emitted_files["kernel_triton"] = str(tri_file)
        res.generated_kernel_loc += _loc(tri_src)

    if "cpp" in targets:
        if host_ir.deployment_mode == "tp_overlap":
            cpp_src = emit_tp2_engine_cpp(host_ir)
        elif host_ir.deployment_mode == "pd_stream":
            cpp_src = emit_1p1d_engine_cpp(host_ir)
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

    # 5. Optional Native Compilation on Hygon DCU K500SM (`hipcc` + `rustc`)
    if build_native:
        t_b0 = time.perf_counter()
        arch = kernel_ir.target_arch
        hipcc = shutil.which("hipcc") or "/opt/dtk/bin/hipcc"
        if "cpp" in targets and Path(hipcc).exists():
            if host_ir.deployment_mode in ("tp_overlap", "pd_stream"):
                bin_path = out_path / f"timely_{host_ir.deployment_mode}_engine"
                libs = ["-lhipblaslt", "-lhipblas", "-lamdhip64", "-lpthread"]
                if host_ir.deployment_mode == "tp_overlap":
                    libs.insert(0, "-lrccl")
                cmd = [
                    hipcc, "-O3", "-std=c++20",
                    f"--offload-arch={arch}",
                    "-x", "hip", str(out_path / "engine_host.cpp"),
                    "-I", str(out_path),
                    "-I", "/opt/dtk/include",
                    "-L", "/opt/dtk/lib",
                    *libs,
                    "-o", str(bin_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    res.errors.append(f"hipcc multi-DCU build failed:\n{proc.stderr}\n{proc.stdout}")
                    return res
                res.built_artifacts["multi_dcu_bin"] = str(bin_path)
            else:
                so_path = out_path / "libtimely_engine.so"
                cmd = [
                    hipcc, "-O3", "-std=c++20", "-shared", "-fPIC",
                    f"--offload-arch={arch}",
                    "-x", "hip", str(out_path / "engine_host.cpp"),
                    "-I", str(out_path),
                    "-I", "/opt/dtk/include",
                    "-L", "/opt/dtk/lib",
                    "-lhipblaslt", "-lhipblas", "-lamdhip64",
                    "-o", str(so_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    res.errors.append(f"hipcc build failed:\n{proc.stderr}\n{proc.stdout}")
                    return res
                res.built_artifacts["lib_so"] = str(so_path)

                # Build Rust host binary linking against libtimely_engine.so if rustc is present
                rustc = shutil.which("rustc")
                if "rust" in targets and rustc:
                    rs_bin = out_path / "timely_engine_rust"
                    rcmd = [
                        rustc, "-O", str(out_path / "engine_host.rs"),
                        "-L", f"native={out_path}",
                        "-l", "dylib=timely_engine",
                        "-C", f"link-arg=-Wl,-rpath,{out_path}",
                        "-o", str(rs_bin),
                    ]
                    rproc = subprocess.run(rcmd, capture_output=True, text=True)
                    if rproc.returncode != 0:
                        res.errors.append(f"rustc build failed:\n{rproc.stderr}")
                        return res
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
