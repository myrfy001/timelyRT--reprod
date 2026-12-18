"""TimelyRT L1->L2->L3 Cross-Layer Co-Optimization Pipeline."""

from __future__ import annotations

from typing import Optional, Tuple

from timelyrt.ir.l1_domain import L1Module
from timelyrt.ir.l2_unified import L2Module
from timelyrt.ir.l3_host import L3HostIR
from timelyrt.ir.l3_kernel import L3KernelIR
from timelyrt.passes.collective_opt import run_collective_rewrites
from timelyrt.passes.cost_model import run_cost_model_and_search
from timelyrt.passes.host_kernel_coplan import run_host_kernel_coplan
from timelyrt.passes.lower_l1_to_l2 import lower_l1_to_l2
from timelyrt.passes.lower_l2_to_l3 import lower_l2_to_l3
from timelyrt.passes.stream_ring_synth import run_stream_and_ring_synthesis
from timelyrt.passes.t_fusion import run_t_preserving_fusion
from timelyrt.semantics.checker import CheckReport
from timelyrt.semantics.verifier import VerificationResult


def run_optimization_pipeline(
    l1: L1Module,
    check_report: Optional[CheckReport] = None,
    *,
    timeof_policy: str = "full_fusion",
    hbm_cap_bytes: Optional[int] = None,
    enable_cross_layer_res_norm: bool = True,
    auto_search: bool = False,
) -> Tuple[L2Module, L3HostIR, L3KernelIR, VerificationResult]:
    l2 = lower_l1_to_l2(l1, check_report=check_report, timeof_policy=timeof_policy)
    l2 = run_t_preserving_fusion(l2, enable_cross_layer_res_norm=enable_cross_layer_res_norm)
    l2 = run_collective_rewrites(l2)
    l2 = run_host_kernel_coplan(l2, hbm_cap_bytes=hbm_cap_bytes)
    l2 = run_cost_model_and_search(l2, auto_search=auto_search)
    l2 = run_stream_and_ring_synthesis(l2)
    host_ir, kernel_ir, ver = lower_l2_to_l3(l2)
    return l2, host_ir, kernel_ir, ver
