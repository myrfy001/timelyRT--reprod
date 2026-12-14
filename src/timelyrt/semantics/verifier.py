"""L3 Static Verifiers: Zero-Dynamic-Allocation & Hardware Resource Budgets (Section 5.1 & 6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from timelyrt.ir.l3_host import L3HostIR
from timelyrt.ir.l3_kernel import L3KernelIR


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
