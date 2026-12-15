"""L3 Host IR for TimelyRT (Section 5.1 & 6 of arXiv:2612.14413).

Target-independent representation of the single-table host runtime, pre-allocated
buffers, explicit streams/events, lookahead ring-buffers, and steady-state serving
loop. Statically checked for zero dynamic memory allocations before code emission
to C++20, Python, or Rust.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class HostTableField:
    name: str
    ctype: str  # e.g., "int32_t", "uint64_t", "float"
    shape: Tuple[str, ...]
    memory_space: str = "host_pinned"  # "host" | "host_pinned" | "device"


@dataclass
class HostStmt:
    """One statement in L3 Host IR."""
    kind: str
    # Supported kinds:
    #   "alloc" (ONLY legal in init_stmts, FORBIDDEN in loop_stmts!)
    #   "stream_create", "event_create", "event_record", "stream_wait_event"
    #   "table_update", "delta_pack_h2d", "branch_token_threshold"
    #   "launch_kernel", "launch_gemm", "launch_attn", "launch_comm", "launch_copy"
    #   "hip_graph_capture_or_replay", "ring_rotate", "reclaim_leased_pages", "emit_token"
    name: str
    stream: str = "s_compute"
    args: Dict[str, Any] = field(default_factory=dict)
    performs_dynamic_alloc: bool = False


@dataclass
class L3HostIR:
    """Target-independent L3 Host IR lowered to C++20, Python, or Rust."""
    module_name: str
    model_arch: str  # "qwen3_dense" | "qwen3_moe" | "qwen35_hybrid"
    model_config: Dict[str, Any] = field(default_factory=dict)
    hardware_config: Dict[str, Any] = field(default_factory=dict)
    schedule_config: Dict[str, Any] = field(default_factory=dict)
    memory_config: Dict[str, Any] = field(default_factory=dict)
    single_table_fields: List[HostTableField] = field(default_factory=list)
    streams: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    ring_buffers: List[Dict[str, Any]] = field(default_factory=list)
    init_stmts: List[HostStmt] = field(default_factory=list)
    loop_stmts: List[HostStmt] = field(default_factory=list)
    dual_path_enabled: bool = False  # True if both NB=1 and NB=2 paths emitted
    nb_switch_tokens: int = 256
    lead_steps: int = 1
    h2d_copies_per_step: int = 1
    deployment_mode: str = "single_dense"
    timeof_policy: str = "full_fusion"
    enable_scratch_packing: bool = True
    layer_blocks: List[Dict[str, Any]] = field(default_factory=list)
    tail_ops: List[Dict[str, Any]] = field(default_factory=list)
    cross_layer_res_norm: bool = True
