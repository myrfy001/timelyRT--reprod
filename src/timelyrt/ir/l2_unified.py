"""L2 Unified Optimization IR for TimelyRT (Section 5.1–5.3 of arXiv:2612.14413).

Expands single-request math, per-axis state formats, and request flows into a
single batched host-device graph annotated with `t` timing relations, keeping
repeated Transformer layers compact (`LayerLoop`) for O(L) compilation scaling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from timely.formats import StateSpec
from timelyrt.ir.l1_domain import L1Hardware
from timelyrt.semantics.time_expr import ConstTime, TimeExpr


@dataclass
class L2Stream:
    """Synthesized physical GPU/DCU stream with optional CU-mask quota."""
    name: str
    role: str  # "compute" | "comm" | "transfer"
    cu_mask_fraction: float = 1.0  # 1.0 = full CUs, e.g. 0.875 = 105/120 CUs
    priority: int = 0


@dataclass
class L2Event:
    """Minimal cross-stream synchronization event derived from `timeof`/`end`."""
    name: str
    src_stream: str
    dst_stream: str
    src_node: str
    dst_node: str
    reason: str  # "timeof" | "end" | "ring_slot" | "plan_switch"


@dataclass
class L2Buffer:
    """Pre-allocated device/pinned buffer with compile-time lifetime & slot count."""
    name: str
    dtype: str
    size_bytes: int
    memory_space: str  # "hbm_weight" | "hbm_kv" | "hbm_state" | "hbm_scratch" | "pinned_host"
    num_slots: int = 1  # >1 for ring buffers (e.g., LEAD=1 -> 2 slots)
    birth_phase: int = 0
    death_phase: int = 0  # last reader end(d)
    scratch_offset: Optional[int] = None  # packed offset within shared scratch pool
    reclaim_on_end: Optional[str] = None  # handle name whose end() releases pages


@dataclass
class L2OpNode:
    """Batched host or device operation inside the unified L2 graph."""
    node_id: str
    op_name: str
    kind: str  # "host" | "compute_gemm" | "compute_mem" | "compute_attn" | "comm" | "copy" | "fused_region"
    stream: str = "s_compute"
    inputs: Tuple[str, ...] = ()
    outputs: Tuple[str, ...] = ()
    launch_time: TimeExpr = field(default_factory=lambda: ConstTime(0))
    phase_order: int = 0
    fused_ops: Tuple[str, ...] = ()  # non-empty when kind == "fused_region"
    exposes_timeof: bool = False  # True if an external stream reads timeof(output)
    attrs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class L2LayerBlock:
    """Compact repeated-layer representation (prevents IR blowup on deep models)."""
    name: str
    layer_type: str  # "dense" | "moe" | "full_attention" | "linear_attention"
    layer_indices: Tuple[int, ...]
    ops: List[L2OpNode] = field(default_factory=list)
    layer_input: str = "h"


@dataclass
class L2MemoryPlan:
    """Joint HBM budget computed from backend workspace + scratch reuse."""
    total_hbm_bytes: int
    weights_bytes: int
    scratch_unshared_bytes: int
    scratch_shared_bytes: int
    workspace_bytes: int
    hip_graph_pool_bytes: int
    linear_state_bytes: int
    kv_pool_bytes: int
    kv_capacity_tokens: int
    linear_active_slots: int = 0
    linear_snapshot_slots: int = 0
    h2d_copies_per_step: int = 1


@dataclass
class L2SchedulePlan:
    """Selected execution plan from analytical cost model & co-planning."""
    nb_small: int = 1
    nb_large: int = 1
    nb_switch_tokens: int = 256  # host token-count threshold for sync-free NB=1 <-> NB=2
    ii: int = 1
    lead: int = 1
    chunk_size: int = 512  # aligned to tile_m
    tile_m: int = 128
    tile_n: int = 128
    tile_k: int = 64
    compute_cu_fraction: float = 1.0
    comm_cu_fraction: float = 0.0
    use_hip_graph_decode: bool = True
    pd_stream_granularity: int = 1  # G=1 layer-wise streaming vs G=L bulk
    use_reduce_scatter: bool = False
    enable_scratch_packing: bool = True
    timeof_policy: str = "full_fusion"
    deployment_mode: str = "single_dense"  # "single_dense" | "tp_overlap" | "pd_stream" | "hybrid_3state" | "moe_ep"
    estimated_step_ms_nb1: float = 0.0
    estimated_step_ms_nb2: float = 0.0
    searched_lead: int = 1
    searched_chunk_size: int = 512
    searched_pd_granularity_g: int = 1


@dataclass
class L2Module:
    """Unified L2 Optimization IR holding host control, states, and device regions."""
    name: str
    constants: Dict[str, Any] = field(default_factory=dict)
    states: Dict[str, StateSpec] = field(default_factory=dict)
    hardware: Optional[L1Hardware] = None
    host_nodes: List[L2OpNode] = field(default_factory=list)
    layer_blocks: List[L2LayerBlock] = field(default_factory=list)
    tail_nodes: List[L2OpNode] = field(default_factory=list)
    streams: Dict[str, L2Stream] = field(default_factory=dict)
    events: List[L2Event] = field(default_factory=list)
    buffers: Dict[str, L2Buffer] = field(default_factory=dict)
    memory_plan: Optional[L2MemoryPlan] = None
    schedule_plan: L2SchedulePlan = field(default_factory=L2SchedulePlan)
    leases: Dict[str, str] = field(default_factory=dict)  # state_slice -> end(handle)
    fusion_stats: Dict[str, int] = field(default_factory=dict)
    collective_rewrites: List[str] = field(default_factory=list)
