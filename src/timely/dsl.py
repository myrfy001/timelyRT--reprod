"""Timely Frontend DSL (Section 4 of arXiv:2612.14413).

Provides decorators and symbolic builders for writing modular model (`@timely.func`,
`timely.State`), inference method (`@timely.flow`, `@timely.schedule`), and hardware
(`@timely.hardware`) specifications.

The TimelyRT frontend parses these declarations from Python AST into L1 Domain IR
without executing model bodies or making scheduling decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

from timely.formats import (
    AxisFormat,
    BucketedFormat,
    DenseFormat,
    PagedFormat,
    RaggedFormat,
    RingFormat,
    ShardingSpec,
    SingletonFormat,
    StateSpec,
    bucketed,
    dense,
    paged,
    ragged,
    ring,
    singleton,
    singleton_snap,
)


class _TileMeta(type):
    def __getitem__(cls, spec: str) -> str:
        return f"Tile[{spec}]"


class Tile(metaclass=_TileMeta):
    """Symbolic tile type annotation, e.g., `h: Tile['N,D']`."""


class _SymbolicExpr:
    """Placeholder expression returned if DSL functions are inspected outside AST."""

    def __init__(self, op: str, *args: Any, **kwargs: Any) -> None:
        self.op = op
        self.args = args
        self.kwargs = kwargs
        self.time_expr: Any = None

    def at(self, t: Any) -> "_SymbolicExpr":
        self.time_expr = t
        return self


@dataclass
class DecoratedSpec:
    kind: str  # "func" | "flow" | "schedule" | "hardware"
    fn: Callable[..., Any]
    options: Dict[str, Any] = field(default_factory=dict)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


def func(fn: Optional[Callable[..., Any]] = None, **options: Any) -> Any:
    """Decorator marking single-request model math (`@timely.func`)."""
    def _wrap(f: Callable[..., Any]) -> DecoratedSpec:
        return DecoratedSpec(kind="func", fn=f, options=options)
    return _wrap(fn) if fn is not None else _wrap


def flow(
    fn: Optional[Callable[..., Any]] = None,
    *,
    chunk_align: str = "tile_m",
    eviction: str = "lifo",
    lead: int = 1,
    max_concurrency: int = 64,
    prefix_caching: bool = True,
    **options: Any,
) -> Any:
    """Decorator marking request lifecycle and continuous batching flow (`@timely.flow`)."""
    opts = {
        "chunk_align": chunk_align,
        "eviction": eviction,
        "lead": lead,
        "max_concurrency": max_concurrency,
        "prefix_caching": prefix_caching,
        **options,
    }
    def _wrap(f: Callable[..., Any]) -> DecoratedSpec:
        return DecoratedSpec(kind="flow", fn=f, options=opts)
    return _wrap(fn) if fn is not None else _wrap


def schedule(fn: Optional[Callable[..., Any]] = None, **options: Any) -> Any:
    """Decorator marking logical-time multi-stream schedule (`@timely.schedule`)."""
    def _wrap(f: Callable[..., Any]) -> DecoratedSpec:
        return DecoratedSpec(kind="schedule", fn=f, options=options)
    return _wrap(fn) if fn is not None else _wrap


def hardware(fn: Optional[Callable[..., Any]] = None, **options: Any) -> Any:
    """Decorator marking hardware topology, pools, and contention rules (`@timely.hardware`)."""
    def _wrap(f: Callable[..., Any]) -> DecoratedSpec:
        return DecoratedSpec(kind="hardware", fn=f, options=options)
    return _wrap(fn) if fn is not None else _wrap


def State(
    shape: Sequence[Union[int, str]],
    formats: Sequence[AxisFormat],
    *,
    dtype: str = "bf16",
    name: str = "",
    sharding: Optional[ShardingSpec] = None,
    layer_subset: Optional[str] = None,
) -> StateSpec:
    return StateSpec(
        shape=tuple(shape),
        formats=tuple(formats),
        dtype=dtype,
        name=name,
        sharding=sharding,
        layer_subset=layer_subset,
    )


def Shard(*axes: Optional[str]) -> ShardingSpec:
    return ShardingSpec(axes=tuple(axes))


# Logical-time origin symbol
T = _SymbolicExpr("origin", "T")


def timeof(x: Any) -> _SymbolicExpr:
    return _SymbolicExpr("timeof", x)


def end(d: Any) -> _SymbolicExpr:
    return _SymbolicExpr("end", d)


def domain(count: int, *, at: Callable[[int], Any]) -> _SymbolicExpr:
    return _SymbolicExpr("domain", count, at=at)


# Primitive operations (parsed from AST into L1 Domain IR)
def load(slice_expr: Any) -> _SymbolicExpr:
    return _SymbolicExpr("load", slice_expr)


def store(slice_expr: Any, value: Any) -> _SymbolicExpr:
    return _SymbolicExpr("store", slice_expr, value)


def attn(q: Any, k: Any, v: Any, **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("attn", q, k, v, **kwargs)


def gated_delta_net(q: Any, k: Any, v: Any, state: Any, conv_state: Any, **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("gated_delta_net", q, k, v, state, conv_state, **kwargs)


def rms_norm(x: Any, weight: Any, eps: float = 1e-6) -> _SymbolicExpr:
    return _SymbolicExpr("rms_norm", x, weight, eps=eps)


def qk_norm(q: Any, k: Any, w_q: Any, w_k: Any, eps: float = 1e-6) -> _SymbolicExpr:
    return _SymbolicExpr("qk_norm", q, k, w_q, w_k, eps=eps)


def rope(q: Any, k: Any, pos: Any, **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("rope", q, k, pos, **kwargs)


def proj_rope(x: Any, w: Any, pos: Any) -> _SymbolicExpr:
    return _SymbolicExpr("proj_rope", x, w, pos)


def linear(x: Any, w: Any, **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("linear", x, w, **kwargs)


def silu_mul(gate: Any, up: Any) -> _SymbolicExpr:
    return _SymbolicExpr("silu_mul", gate, up)


def residual_add(a: Any, b: Any) -> _SymbolicExpr:
    return _SymbolicExpr("residual_add", a, b)


def ffn(h: Any, a: Any, w: Any = None) -> _SymbolicExpr:
    return _SymbolicExpr("ffn", h, a, w)


def moe_ffn(h: Any, w: Any, top_k: int = 8, num_experts: int = 128) -> _SymbolicExpr:
    return _SymbolicExpr("moe_ffn", h, w, top_k=top_k, num_experts=num_experts)


def req_prompt(req: Any) -> _SymbolicExpr:
    return _SymbolicExpr("req_prompt", req)


def submit(model: Any, toks: Any, state: Any, *, chunk: bool = True, **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("submit", model, toks, state, chunk=chunk, **kwargs)


def sample(logits: Any, *, wait: bool = False, **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("sample", logits, wait=wait, **kwargs)


def emit(req: Any, toks: Any) -> _SymbolicExpr:
    return _SymbolicExpr("emit", req, toks)


def copy(dst: Any, src: Any, **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("copy", dst, src, **kwargs)


def all_reduce(x: Any, *, group: str = "tp", **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("all_reduce", x, group=group, **kwargs)


def reduce_scatter(x: Any, *, group: str = "tp", **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("reduce_scatter", x, group=group, **kwargs)


def all_to_all(x: Any, *, group: str = "ep", **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("all_to_all", x, group=group, **kwargs)


def free(slice_expr: Any) -> _SymbolicExpr:
    return _SymbolicExpr("free", slice_expr)


def ResourcePool(name: str, capacity: Optional[float] = None, unit: str = "") -> _SymbolicExpr:
    return _SymbolicExpr("resource_pool", name, capacity=capacity, unit=unit)


def ContentionRule(pool: Any, streams: Tuple[str, str], policy: str) -> _SymbolicExpr:
    return _SymbolicExpr("contention_rule", pool, streams, policy)


def DeviceMesh(num_devices: int, topology: str = "pcie", **kwargs: Any) -> _SymbolicExpr:
    return _SymbolicExpr("device_mesh", num_devices, topology=topology, **kwargs)


__all__ = [
    "AxisFormat",
    "BucketedFormat",
    "ContentionRule",
    "DecoratedSpec",
    "DenseFormat",
    "DeviceMesh",
    "PagedFormat",
    "RaggedFormat",
    "ResourcePool",
    "RingFormat",
    "Shard",
    "ShardingSpec",
    "SingletonFormat",
    "State",
    "StateSpec",
    "T",
    "Tile",
    "all_reduce",
    "all_to_all",
    "attn",
    "bucketed",
    "copy",
    "dense",
    "domain",
    "emit",
    "end",
    "ffn",
    "flow",
    "free",
    "func",
    "gated_delta_net",
    "hardware",
    "linear",
    "load",
    "moe_ffn",
    "paged",
    "proj_rope",
    "qk_norm",
    "ragged",
    "reduce_scatter",
    "req_prompt",
    "residual_add",
    "ring",
    "rms_norm",
    "rope",
    "sample",
    "schedule",
    "silu_mul",
    "singleton",
    "singleton_snap",
    "store",
    "submit",
    "timeof",
]
