"""L1 Domain IR for TimelyRT (Section 5.1 of arXiv:2612.14413).

Captures single-request `@timely.func` math, per-axis `timely.State` declarations,
`@timely.flow` request lifecycles, `@timely.schedule` logical-time annotations,
tensor shardings, and `@timely.hardware` resource pools and contention rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from timely.formats import StateSpec
from timelyrt.semantics.time_expr import ConstTime, TimeExpr, t_max, t_timeof


@dataclass(frozen=True)
class AffineExpr:
    """Linear integer expression: const + sum(coeff * var)."""
    const: int = 0
    terms: Tuple[Tuple[str, int], ...] = ()

    @staticmethod
    def constant(c: int) -> "AffineExpr":
        return AffineExpr(const=c, terms=())

    @staticmethod
    def var(name: str, coeff: int = 1) -> "AffineExpr":
        return AffineExpr(const=0, terms=((name, coeff),))

    def to_dict(self) -> Dict[str, int]:
        d: Dict[str, int] = {}
        for k, v in self.terms:
            d[k] = d.get(k, 0) + v
        return {k: v for k, v in d.items() if v != 0}

    @staticmethod
    def from_dict(const: int, d: Dict[str, int]) -> "AffineExpr":
        items = tuple(sorted((k, v) for k, v in d.items() if v != 0))
        return AffineExpr(const=const, terms=items)

    def __add__(self, other: Union["AffineExpr", int]) -> "AffineExpr":
        if isinstance(other, int):
            return AffineExpr(const=self.const + other, terms=self.terms)
        d = self.to_dict()
        for k, v in other.terms:
            d[k] = d.get(k, 0) + v
        return AffineExpr.from_dict(self.const + other.const, d)

    def __sub__(self, other: Union["AffineExpr", int]) -> "AffineExpr":
        if isinstance(other, int):
            return AffineExpr(const=self.const - other, terms=self.terms)
        d = self.to_dict()
        for k, v in other.terms:
            d[k] = d.get(k, 0) - v
        return AffineExpr.from_dict(self.const - other.const, d)

    def __mul__(self, factor: int) -> "AffineExpr":
        return AffineExpr.from_dict(self.const * factor, {k: v * factor for k, v in self.terms})

    def substitute(self, env: Dict[str, int]) -> "AffineExpr":
        c = self.const
        d: Dict[str, int] = {}
        for k, v in self.terms:
            if k in env:
                c += v * env[k]
            else:
                d[k] = d.get(k, 0) + v
        return AffineExpr.from_dict(c, d)

    def is_const(self) -> bool:
        return len(self.terms) == 0

    def __str__(self) -> str:
        parts: List[str] = []
        for k, v in self.terms:
            if v == 1:
                parts.append(k)
            elif v == -1:
                parts.append(f"-{k}")
            else:
                parts.append(f"{v}*{k}")
        if self.const != 0 or not parts:
            parts.append(str(self.const))
        return " + ".join(parts).replace("+ -", "- ")


@dataclass(frozen=True)
class SliceBound:
    """Half-open integer interval [lo, hi) along one state axis.

    A single index `i` is represented as `[i, i + 1)`.
    """
    lo: AffineExpr
    hi: AffineExpr

    @staticmethod
    def point(idx: AffineExpr) -> "SliceBound":
        return SliceBound(lo=idx, hi=idx + 1)

    def substitute(self, env: Dict[str, int]) -> "SliceBound":
        return SliceBound(self.lo.substitute(env), self.hi.substitute(env))

    def __str__(self) -> str:
        if self.hi == self.lo + 1:
            return str(self.lo)
        return f"{self.lo}:{self.hi}"


@dataclass(frozen=True)
class StateSlice:
    """Indexed slice of a persistent `timely.State`, e.g., `K[l, r, pos:pos+N]`."""
    state_name: str
    axes: Tuple[SliceBound, ...]

    def substitute(self, env: Dict[str, int]) -> "StateSlice":
        return StateSlice(self.state_name, tuple(a.substitute(env) for a in self.axes))

    def __str__(self) -> str:
        inner = ", ".join(str(a) for a in self.axes)
        return f"{self.state_name}[{inner}]"


@dataclass
class L1Op:
    """One primitive or composite operation in the Timely core calculus:
        let (outputs, handle) = op(inputs) @ time_expr
    """
    op_name: str
    outputs: Tuple[str, ...]
    handle: str
    inputs: Tuple[str, ...]
    time_expr: Optional[TimeExpr] = None  # None -> desugars to max(timeof(x) for x in inputs)
    state_reads: Tuple[StateSlice, ...] = ()
    state_writes: Tuple[StateSlice, ...] = ()
    state_frees: Tuple[StateSlice, ...] = ()
    attrs: Dict[str, Any] = field(default_factory=dict)
    source_line: int = 0
    is_composite: bool = False
    early_publishes: Tuple[str, ...] = ()  # outputs/slices published before end(handle)
    in_place_target: Optional[str] = None  # buffer/slot overwritten in place

    def effective_time(self) -> TimeExpr:
        if self.time_expr is not None:
            return self.time_expr.simplify()
        if not self.inputs:
            return ConstTime(0)
        return t_max(*(t_timeof(x) for x in self.inputs))


@dataclass
class L1Thread:
    """An independent concurrent thread (sequence of `let` bindings in core program `p`)."""
    name: str
    ops: List[L1Op] = field(default_factory=list)
    domain_constraints: List[Tuple[AffineExpr, int]] = field(default_factory=list)  # expr >= 0
    stream_hint: Optional[str] = None  # "compute" | "comm" | "transfer"


@dataclass
class L1Func:
    """Single-request model math (`@timely.func`)."""
    name: str
    params: Tuple[str, ...]
    ops: List[L1Op] = field(default_factory=list)
    return_vars: Tuple[str, ...] = ()
    attrs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class L1Flow:
    """Request progression and continuous batching specification (`@timely.flow`)."""
    name: str
    params: Tuple[str, ...]
    chunk_align: str = "tile_m"
    eviction: str = "lifo"
    lead: int = 1
    max_concurrency: int = 64
    prefix_caching: bool = True
    ops: List[L1Op] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class L1Schedule:
    """Logical-time schedule (`@timely.schedule`) with explicit concurrent threads."""
    name: str
    params: Tuple[str, ...]
    threads: List[L1Thread] = field(default_factory=list)
    nb: int = 1
    ii: int = 1
    granularity: int = 1  # e.g., G=1 (layer-wise streaming) vs G=L (bulk)
    attrs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ContentionRuleIR:
    pool_name: str
    streams: Tuple[str, str]
    policy: str  # "partition" | "shared"


@dataclass
class L1Hardware:
    """Hardware resources, topology, and contention rules (`@timely.hardware`)."""
    name: str
    device_name: str = "K500SM_AI"
    arch: str = "gfx928"
    num_devices: int = 1
    num_cus: int = 120
    wavefront_size: int = 64
    hbm_bytes: int = 64 * 1024**3
    hbm_bw_gbps: float = 896.0
    bf16_tflops: float = 196.0
    link_topology: str = "pcie"  # "single" | "pcie" | "nvlink"
    link_bw_gbps: float = 12.0  # unidirectional PCIe Gen3 x16 effective
    link_latency_us: float = 15.0
    cu_mask_supported: bool = True
    hip_graph_supported: bool = True
    resource_pools: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    contention_rules: List[ContentionRuleIR] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)

    def contention_policy(self, pool: str, s1: str, s2: str) -> str:
        for r in self.contention_rules:
            if r.pool_name == pool and (
                r.streams == (s1, s2) or r.streams == (s2, s1)
            ):
                return r.policy
        return "shared"


@dataclass
class L1Module:
    """Top-level L1 Domain IR module combining Model, Method, and Hardware specs."""
    name: str
    constants: Dict[str, Any] = field(default_factory=dict)
    states: Dict[str, StateSpec] = field(default_factory=dict)
    funcs: Dict[str, L1Func] = field(default_factory=dict)
    flows: Dict[str, L1Flow] = field(default_factory=dict)
    schedules: Dict[str, L1Schedule] = field(default_factory=dict)
    hardware: Optional[L1Hardware] = None
    pre_initialized_states: Tuple[str, ...] = ()
    source_loc: Dict[str, int] = field(default_factory=dict)
