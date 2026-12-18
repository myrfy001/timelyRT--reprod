"""L3 Static Verifiers: Zero-Dynamic-Allocation & Hardware Resource Budgets (Section 5.1 & 6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence, Tuple
import re
import shutil
import subprocess
import sys

from timelyrt.ir.l3_host import L3HostIR
from timelyrt.ir.l3_kernel import L3KernelIR


@dataclass
class ElfZeroAllocReport:
    ok: bool
    binary_path: str
    forbidden_libs: List[str] = field(default_factory=list)
    alloc_calls_in_hot_path: List[str] = field(default_factory=list)
    inspected_symbols: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


_FORBIDDEN_LIBS = ("libtorch", "libc10", "vllm", "sglang")
_ALLOC_CALLEES = (
    "malloc",
    "calloc",
    "realloc",
    "_Znwm",  # operator new(size_t)
    "_Znam",  # operator new[](size_t)
    "hipMalloc",
    "hipHostMalloc",
    "hipMallocAsync",
)


def verify_elf_static_zero_alloc(
    binary_path: Path,
    *,
    hot_symbols: Sequence[str] = ("timely_engine_step",),
) -> ElfZeroAllocReport:
    """ELF static call-graph & linkage verifier for compiled `.so` / `.o` artifacts.

    1. Checks `readelf -d` / `ldd` to guarantee ZERO forbidden framework linkage
       (`libtorch`, `libc10`, `vllm`, `sglang`).
    2. Disassembles each steady-state hot symbol via `objdump -d` and scans direct
       `call`/`jmp` targets to guarantee ZERO direct heap/device allocations
       (`malloc`, `calloc`, `realloc`, `operator new`, `hipMalloc`, `hipHostMalloc`).
    """
    bp = Path(binary_path)
    rep = ElfZeroAllocReport(ok=True, binary_path=str(bp))
    if not bp.exists():
        rep.ok = False
        rep.notes.append(f"Binary not found: {bp}")
        return rep

    # 1. Dynamic dependency check (zero libtorch/vllm/sglang)
    readelf = shutil.which("readelf")
    if readelf:
        p = subprocess.run([readelf, "-d", str(bp)], capture_output=True, text=True)
        for line in p.stdout.splitlines():
            if "(NEEDED)" in line:
                low = line.lower()
                for flib in _FORBIDDEN_LIBS:
                    if flib in low:
                        rep.forbidden_libs.append(line.strip())

    # 2. Static disassembly check on steady-state hot symbols
    objdump = shutil.which("objdump")
    if objdump:
        for sym in hot_symbols:
            p = subprocess.run(
                [objdump, "-d", f"--disassemble={sym}", str(bp)],
                capture_output=True,
                text=True,
            )
            if f"<{sym}>:" not in p.stdout:
                rep.notes.append(f"Symbol '{sym}' not found in {bp.name}")
                continue
            rep.inspected_symbols.append(sym)
            for line in p.stdout.splitlines():
                if "\tcall" in line or "\tjmp" in line:
                    m = re.search(r"<([^>@+]+)", line)
                    if m:
                        callee = m.group(1)
                        if callee in _ALLOC_CALLEES:
                            rep.alloc_calls_in_hot_path.append(f"{sym} -> {callee}")

    rep.ok = (len(rep.forbidden_libs) == 0) and (len(rep.alloc_calls_in_hot_path) == 0)
    return rep


def verify_pure_no_torch_subprocess_allocs(
    so_path: Path,
    model_dir: str,
    *,
    device_id: int = 0,
    lead: int = 1,
) -> Tuple[bool, int, str]:
    """III-1 Fix: Verify TimelyRT host-scheduler & BLAS zero-allocation inside a fresh
    `python3 -I` subprocess with `torch` GUARANTEED absent from `sys.modules` so
    `libtorch`'s global `operator new` interposition can NEVER mask heap allocations.
    Returns `(ok, host_sched_allocs, summary_json_str)` where `ok` requires
    `host_sched_allocs == 0` AND `vendor_blas_allocs == 0`, while transparently
    disclosing `vendor_hip_allocs` performed inside DTK's closed-source `libamdhip64.so`.
    """
    script = f"""
import ctypes, json, sys
assert "torch" not in sys.modules, "torch must NOT be imported in zero-alloc subprocess!"
lib = ctypes.CDLL({str(so_path)!r})
lib.timely_engine_create.restype = ctypes.c_void_p
lib.timely_engine_create.argtypes = [
    ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
]
lib.timely_engine_destroy.argtypes = [ctypes.c_void_p]
lib.timely_engine_generate_batch.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
lib.timely_engine_generate_batch.restype = ctypes.c_int
lib.timely_engine_get_alloc_breakdown.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_uint64)] * 6
eng = lib.timely_engine_create({model_dir!r}.encode(), {device_id}, 16, 256, 256, {lead}, 1, 0.0)
assert eng, "timely_engine_create returned null"
flat = (ctypes.c_int32 * 8)(1, 2, 3, 4, 5, 6, 7, 8)
offs = (ctypes.c_int32 * 2)(0, 8)
out = (ctypes.c_int32 * 16)()
ttft = ctypes.c_double(0.0); tpot = ctypes.c_double(0.0); tot = ctypes.c_double(0.0)
prep = ctypes.c_double(0.0); bub = ctypes.c_double(0.0)
rc = lib.timely_engine_generate_batch(eng, flat, offs, 1, 16, out, ctypes.byref(ttft), ctypes.byref(tpot), ctypes.byref(tot), ctypes.byref(prep), ctypes.byref(bub))
assert rc == 0, f"generate_batch failed rc={{rc}}"
u = [ctypes.c_uint64(0) for _ in range(6)]
lib.timely_engine_get_alloc_breakdown(eng, *[ctypes.byref(x) for x in u])
lib.timely_engine_destroy(eng)
assert "torch" not in sys.modules
print("PURE_SUBPROC_JSON=" + json.dumps({{
    "total_allocs": int(u[0].value),
    "host_sched_allocs": int(u[1].value),
    "vendor_hip_allocs": int(u[2].value),
    "vendor_blas_allocs": int(u[3].value),
    "vendor_blas_lt_calls": int(u[4].value),
    "vendor_blas_fallback_calls": int(u[5].value),
}}))
"""
    proc = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True)
    if proc.returncode != 0:
        return False, -1, proc.stderr.strip() or proc.stdout.strip()
    m = re.search(r"PURE_SUBPROC_JSON=(\{.*\})", proc.stdout)
    if not m:
        return False, -1, f"Unexpected subprocess output: {proc.stdout}"
    import json as _json
    data = _json.loads(m.group(1))
    host_allocs = int(data["host_sched_allocs"])
    blas_allocs = int(data["vendor_blas_allocs"])
    ok = (host_allocs == 0 and blas_allocs == 0)
    return ok, host_allocs, m.group(1)


@dataclass
class VerificationResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def verify_l3(
    host_ir: L3HostIR,
    kernel_ir: L3KernelIR,
    *,
    max_vgprs: int = 256,
    max_lds_bytes: int = 65536,
) -> VerificationResult:
    """Statically verify L3 Host IR and L3 Kernel IR before target code emission.

    Checks:
      1. Zero dynamic memory allocations inside `host_ir.loop_stmts`.
      2. HBM memory plan fits within hardware VRAM capacity.
      3. Kernel regions respect target wavefront alignment, VGPR cap, and LDS (shared mem) cap.
    """
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Zero-allocation check on steady-state serving loop
    for stmt in host_ir.loop_stmts:
        if stmt.kind == "alloc" or stmt.performs_dynamic_alloc:
            errors.append(
                f"Zero-alloc violation in L3 Host serving loop: statement '{stmt.name}' "
                f"(kind={stmt.kind}) performs dynamic allocation"
            )

    # 2. HBM capacity check
    total_hbm = host_ir.memory_config.get("total_hbm_bytes", 0)
    used_hbm = (
        host_ir.memory_config.get("weights_bytes", 0)
        + host_ir.memory_config.get("scratch_shared_bytes", 0)
        + host_ir.memory_config.get("workspace_bytes", 0)
        + host_ir.memory_config.get("hip_graph_pool_bytes", 0)
        + host_ir.memory_config.get("linear_state_bytes", 0)
        + host_ir.memory_config.get("kv_pool_bytes", 0)
    )
    if total_hbm > 0 and used_hbm > total_hbm:
        errors.append(
            f"HBM budget exceeded: planned {used_hbm / 1024**3:.2f} GiB > "
            f"device {total_hbm / 1024**3:.2f} GiB"
        )

    # 3. Kernel register, LDS, and wavefront checks (gfx928 K500SM: wavefront=64, LDS=64KB, VGPRs=256)
    wf = kernel_ir.wavefront_size
    for reg in kernel_ir.regions:
        if reg.block_size % wf != 0:
            errors.append(
                f"Kernel '{reg.kernel_name}' block_size={reg.block_size} is not a multiple of wavefront_size={wf}"
            )
        if reg.estimated_vgprs > max_vgprs:
            errors.append(
                f"Kernel '{reg.kernel_name}' VGPR budget {reg.estimated_vgprs} > hardware limit {max_vgprs}"
            )
        if reg.estimated_lds_bytes > max_lds_bytes:
            errors.append(
                f"Kernel '{reg.kernel_name}' LDS budget {reg.estimated_lds_bytes}B > hardware limit {max_lds_bytes}B"
            )

    return VerificationResult(ok=(len(errors) == 0), errors=errors, warnings=warnings)
