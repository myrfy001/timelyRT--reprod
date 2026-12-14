"""Per-axis storage formats for `timely.State` (Section 3.1 & 5.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union


@dataclass(frozen=True)
class AxisFormat:
    kind: str

    def to_mlir(self) -> str:
        return self.kind


@dataclass(frozen=True)
class DenseFormat(AxisFormat):
    kind: str = "dense"


@dataclass(frozen=True)
class SingletonFormat(AxisFormat):
    """One stable slot per active request (KV request axis & recurrent states)."""
    kind: str = "singleton"
    snapshot_slots: int = 0

    def to_mlir(self) -> str:
        if self.snapshot_slots > 0:
            return f"singleton(snap={self.snapshot_slots})"
        return "singleton"


@dataclass(frozen=True)
class PagedFormat(AxisFormat):
    """Paged block pool along sequence axis with optional prefix reuse."""
    block_size: int = 16
    prefix_reuse: bool = True
    kind: str = "paged"

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"paged block_size must be > 0, got {self.block_size}")

    def to_mlir(self) -> str:
        p = ", prefix" if self.prefix_reuse else ""
        return f"paged({self.block_size}{p})"


@dataclass(frozen=True)
class RaggedFormat(AxisFormat):
    """Unpadded variable-length packed sequence axis."""
    kind: str = "ragged"


@dataclass(frozen=True)
class RingFormat(AxisFormat):
    """Circular ring window (e.g., sliding-window attention or conv1d state ring(4))."""
    window_size: int = 4
    kind: str = "ring"

    def __post_init__(self) -> None:
        if self.window_size <= 0:
            raise ValueError(f"ring window_size must be > 0, got {self.window_size}")

    def to_mlir(self) -> str:
        return f"ring({self.window_size})"


@dataclass(frozen=True)
class BucketedFormat(AxisFormat):
    """Expert-grouped buckets for sparse MoE routing."""
    num_buckets: int = 128
    kind: str = "bucketed"

    def to_mlir(self) -> str:
        return f"bucketed({self.num_buckets})"


# Public DSL helpers matching Listing 1 syntax
dense = DenseFormat()
singleton = SingletonFormat()
ragged = RaggedFormat()


def paged(block_size: int = 16, prefix_reuse: bool = True) -> PagedFormat:
    return PagedFormat(block_size=block_size, prefix_reuse=prefix_reuse)


def ring(window_size: int = 4) -> RingFormat:
    return RingFormat(window_size=window_size)


def bucketed(num_buckets: int = 128) -> BucketedFormat:
    return BucketedFormat(num_buckets=num_buckets)


def singleton_snap(snapshot_slots: int = 32) -> SingletonFormat:
    return SingletonFormat(snapshot_slots=snapshot_slots)


@dataclass(frozen=True)
class ShardingSpec:
    """Tensor sharding across a device mesh axis (e.g., 'tp', 'ep', 'replicated')."""
    axes: Tuple[Optional[str], ...]

    def to_mlir(self) -> str:
        inner = ", ".join(a if a is not None else "*" for a in self.axes)
        return f"shard<{inner}>"


@dataclass(frozen=True)
class StateSpec:
    """Declarative per-axis persistent state specification (`timely.State`)."""
    shape: Tuple[Union[int, str], ...]
    formats: Tuple[AxisFormat, ...]
    dtype: str = "bf16"
    name: str = ""
    sharding: Optional[ShardingSpec] = None
    layer_subset: Optional[str] = None  # e.g. "full_attention" or "linear_attention"

    def __post_init__(self) -> None:
        if len(self.shape) != len(self.formats):
            raise ValueError(
                f"State shape rank ({len(self.shape)}) != formats rank ({len(self.formats)})"
            )

    def has_format(self, kind: str) -> bool:
        return any(f.kind == kind for f in self.formats)

    def paged_block_size(self) -> Optional[int]:
        for f in self.formats:
            if isinstance(f, PagedFormat):
                return f.block_size
        return None

    def ring_window(self) -> Optional[int]:
        for f in self.formats:
            if isinstance(f, RingFormat):
                return f.window_size
        return None

    def to_mlir(self) -> str:
        s = ", ".join(str(d) for d in self.shape)
        f = ", ".join(fmt.to_mlir() for fmt in self.formats)
        sh = f" {self.sharding.to_mlir()}" if self.sharding else ""
        ls = f" subset={self.layer_subset}" if self.layer_subset else ""
        return f"state<{self.dtype}>([{s}], ({f})){sh}{ls}"
