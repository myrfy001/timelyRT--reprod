"""Logical time (t) calculus and symbolic ordering algebra for TimelyRT.

Core grammar (Section 4.3 of arXiv:2612.14413):
    t ::= n | timeof(x) | end(d) | t + n | max(t1, t2)
Plus local schedule origin `timely.T` (represented as OriginTime) and symbolic
linear offsets (e.g. `timely.T + b * II` instantiated per microbatch `b`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple, Union


class TimeExpr:
    """Base class for logical time expressions."""

    def __add__(self, offset: int) -> "TimeExpr":
        if not isinstance(offset, int):
            raise TypeError(f"Logical time offset must be int, got {type(offset)}")
        if offset == 0:
            return self
        return AddTime(self, offset).simplify()

    def __radd__(self, offset: int) -> "TimeExpr":
        return self.__add__(offset)

    def simplify(self) -> "TimeExpr":
        return self

    def referenced_values(self) -> FrozenSet[str]:
        return frozenset()

    def referenced_handles(self) -> FrozenSet[str]:
        return frozenset()

    def is_constant(self) -> bool:
        return False

    def eval(self, sigma_val: Dict[str, int], sigma_end: Dict[str, int], origin: int = 0) -> Optional[int]:
        """Evaluate [[t]]_sigma in N. Returns None if any referenced x/d is not yet in sigma."""
        raise NotImplementedError

    def to_mlir(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class ConstTime(TimeExpr):
    value: int

    def __post_init__(self) -> None:
        if self.value < 0:
            raise ValueError(f"Logical phase must be in N (>= 0), got {self.value}")

    def is_constant(self) -> bool:
        return True

    def eval(self, sigma_val: Dict[str, int], sigma_end: Dict[str, int], origin: int = 0) -> Optional[int]:
        return self.value

    def to_mlir(self) -> str:
        return str(self.value)

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class OriginTime(TimeExpr):
    """Local logical-time origin `timely.T` for a schedule or step."""
    name: str = "T"

    def eval(self, sigma_val: Dict[str, int], sigma_end: Dict[str, int], origin: int = 0) -> Optional[int]:
        return origin

    def to_mlir(self) -> str:
        return f"%{self.name}"

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class TimeOf(TimeExpr):
    """Phase when value or state slice `var` becomes valid to read."""
    var: str

    def referenced_values(self) -> FrozenSet[str]:
        return frozenset({self.var})

    def eval(self, sigma_val: Dict[str, int], sigma_end: Dict[str, int], origin: int = 0) -> Optional[int]:
        return sigma_val.get(self.var)

    def to_mlir(self) -> str:
        return f"timeof({self.var})"

    def __str__(self) -> str:
        return f"timeof({self.var})"


@dataclass(frozen=True)
class EndOf(TimeExpr):
    """Phase when call or transfer `handle` completes all internal writes/reads."""
    handle: str

    def referenced_handles(self) -> FrozenSet[str]:
        return frozenset({self.handle})

    def eval(self, sigma_val: Dict[str, int], sigma_end: Dict[str, int], origin: int = 0) -> Optional[int]:
        return sigma_end.get(self.handle)

    def to_mlir(self) -> str:
        return f"end({self.handle})"

    def __str__(self) -> str:
        return f"end({self.handle})"


@dataclass(frozen=True)
class AddTime(TimeExpr):
    base: TimeExpr
    offset: int

    def __post_init__(self) -> None:
        if self.offset < 0:
            raise ValueError(f"Logical time offset n must be in N (>= 0), got {self.offset}")

    def simplify(self) -> TimeExpr:
        b = self.base.simplify()
        if self.offset == 0:
            return b
        if isinstance(b, ConstTime):
            return ConstTime(b.value + self.offset)
        if isinstance(b, AddTime):
            return AddTime(b.base, b.offset + self.offset).simplify()
        if isinstance(b, MaxTime):
            return MaxTime(tuple(AddTime(a, self.offset).simplify() for a in b.args)).simplify()
        return AddTime(b, self.offset)

    def referenced_values(self) -> FrozenSet[str]:
        return self.base.referenced_values()

    def referenced_handles(self) -> FrozenSet[str]:
        return self.base.referenced_handles()

    def is_constant(self) -> bool:
        return self.base.is_constant()

    def eval(self, sigma_val: Dict[str, int], sigma_end: Dict[str, int], origin: int = 0) -> Optional[int]:
        v = self.base.eval(sigma_val, sigma_end, origin)
        return None if v is None else v + self.offset

    def to_mlir(self) -> str:
        return f"({self.base.to_mlir()} + {self.offset})"

    def __str__(self) -> str:
        return f"({self.base} + {self.offset})"


@dataclass(frozen=True)
class MaxTime(TimeExpr):
    args: Tuple[TimeExpr, ...]

    def simplify(self) -> TimeExpr:
        flat: List[TimeExpr] = []
        max_const: Optional[int] = None
        for a in self.args:
            sa = a.simplify()
            if isinstance(sa, MaxTime):
                flat.extend(sa.args)
            elif isinstance(sa, ConstTime):
                max_const = sa.value if max_const is None else max(max_const, sa.value)
            else:
                flat.append(sa)

        # Deduplicate same base keeping largest offset
        best_offsets: Dict[TimeExpr, int] = {}
        for item in flat:
            if isinstance(item, AddTime):
                base, off = item.base, item.offset
            else:
                base, off = item, 0
            if base not in best_offsets or off > best_offsets[base]:
                best_offsets[base] = off

        dedup: List[TimeExpr] = []
        if max_const is not None:
            # ConstTime(0) is absorbed by any non-negative TimeExpr
            if not best_offsets or max_const > 0:
                dedup.append(ConstTime(max_const))
        for base, off in best_offsets.items():
            dedup.append(base if off == 0 else AddTime(base, off))

        if not dedup:
            return ConstTime(0)
        if len(dedup) == 1:
            return dedup[0]
        return MaxTime(tuple(dedup))

    def referenced_values(self) -> FrozenSet[str]:
        out: Set[str] = set()
        for a in self.args:
            out.update(a.referenced_values())
        return frozenset(out)

    def referenced_handles(self) -> FrozenSet[str]:
        out: Set[str] = set()
        for a in self.args:
            out.update(a.referenced_handles())
        return frozenset(out)

    def is_constant(self) -> bool:
        return all(a.is_constant() for a in self.args)

    def eval(self, sigma_val: Dict[str, int], sigma_end: Dict[str, int], origin: int = 0) -> Optional[int]:
        vals: List[int] = []
        for a in self.args:
            v = a.eval(sigma_val, sigma_end, origin)
            if v is None:
                return None
            vals.append(v)
        return max(vals) if vals else 0

    def to_mlir(self) -> str:
        inner = ", ".join(a.to_mlir() for a in self.args)
        return f"max({inner})"

    def __str__(self) -> str:
        inner = ", ".join(str(a) for a in self.args)
        return f"max({inner})"


def t_max(*exprs: TimeExpr) -> TimeExpr:
    if not exprs:
        return ConstTime(0)
    return MaxTime(tuple(exprs)).simplify()


def t_const(n: int) -> ConstTime:
    return ConstTime(n)


def t_timeof(var: str) -> TimeOf:
    return TimeOf(var)


def t_end(handle: str) -> EndOf:
    return EndOf(handle)


def t_origin(name: str = "T") -> OriginTime:
    return OriginTime(name)


# --- Symbolic Lower-Bound / Dominance Engine ---

Atom = Union[OriginTime, TimeOf, EndOf]


def decompose_max_terms(expr: TimeExpr) -> List[Tuple[Optional[Atom], int]]:
    """Express `expr` as max_j (atom_j + offset_j), where atom=None means constant."""
    s = expr.simplify()
    if isinstance(s, ConstTime):
        return [(None, s.value)]
    if isinstance(s, (OriginTime, TimeOf, EndOf)):
        return [(s, 0)]
    if isinstance(s, AddTime):
        # After simplify(), AddTime.base is atomic
        assert isinstance(s.base, (OriginTime, TimeOf, EndOf))
        return [(s.base, s.offset)]
    if isinstance(s, MaxTime):
        terms: List[Tuple[Optional[Atom], int]] = []
        for a in s.args:
            terms.extend(decompose_max_terms(a))
        return terms
    raise TypeError(f"Unsupported TimeExpr: {s!r}")


class SymbolicTimeEnv:
    """Symbolic partial order over logical-time atoms.

    Records sound inequalities of the form:
        atom_a >= expr_b
    derived from program structure:
      - For `let (y, d) = op(x)@t`:
          timeof(y) >= t  (St-Finish fires at k >= launch k_start)
          end(d)    >= timeof(y)  (composite readiness <= completion)
          end(d)    >= t
      - For composite calls publishing early slice `y_i` before handle `d`:
          end(d) >= timeof(y_i)
      - OriginTime("T") >= 0
    """

    def __init__(self) -> None:
        # Map canonical atom -> list of decomposed (atom_or_None, offset) lower bounds: atom >= base + off
        self.lower_bounds: Dict[Atom, List[Tuple[Optional[Atom], int]]] = {}
        # Equivalence map: alias_atom -> canonical_atom (e.g. non-composite timeof(o) == end(d))
        self.equiv: Dict[Atom, Atom] = {}
        self._cache_dom: Dict[Tuple[Atom, Atom], Optional[int]] = {}
        self._cache_const: Dict[Atom, int] = {}
        self._topo_depth: Dict[Atom, int] = {}
        self._topo_dirty: bool = True

    def _canon(self, a: Atom) -> Atom:
        eq = self.equiv
        nxt = eq.get(a)
        if nxt is None:
            return a
        while True:
            nxt2 = eq.get(nxt)
            if nxt2 is None or nxt2 == nxt:
                eq[a] = nxt
                return nxt
            nxt = nxt2

    def add_equiv(self, alias: Atom, canonical: Atom) -> None:
        """Declare alias == canonical (eliminates 2-cycles in the inequality DAG)."""
        c_alias = self._canon(alias)
        c_canon = self._canon(canonical)
        if c_alias != c_canon:
            self.equiv[c_alias] = c_canon
            if c_alias in self.lower_bounds:
                self.lower_bounds.setdefault(c_canon, []).extend(self.lower_bounds.pop(c_alias))
            if self._cache_dom:
                self._cache_dom.clear()
            if self._cache_const:
                self._cache_const.clear()
            self._topo_dirty = True

    def add_geq(self, lhs: Atom, rhs: TimeExpr) -> None:
        c_lhs = self._canon(lhs)
        terms = decompose_max_terms(rhs)
        self.lower_bounds.setdefault(c_lhs, []).extend(terms)
        if self._cache_dom:
            self._cache_dom.clear()
        if self._cache_const:
            self._cache_const.clear()
        self._topo_dirty = True

    def _ensure_topo(self) -> None:
        """Compute longest-path DAG depth for every canonical atom in O(|V|+|E|)."""
        if not self._topo_dirty:
            return
        self._topo_depth.clear()
        visiting: Set[Atom] = set()
        lb_map = self.lower_bounds
        depth_map = self._topo_depth
        canon = self._canon

        def _depth(u: Atom) -> int:
            cu = canon(u)
            d_cached = depth_map.get(cu)
            if d_cached is not None:
                return d_cached
            if cu in visiting:
                return 0
            visiting.add(cu)
            d = 0
            for atom, _ in lb_map.get(cu, ()):
                if atom is not None:
                    ca = canon(atom)
                    if ca != cu:
                        nd = _depth(ca) + 1
                        if nd > d:
                            d = nd
            visiting.remove(cu)
            depth_map[cu] = d
            return d

        for u in list(lb_map.keys()):
            _depth(u)
        self._topo_dirty = False

    def min_gap(self, a: Atom, b: Optional[Atom]) -> Optional[int]:
        """Return max known integer c >= 0 such that `a >= b + c` (or `a >= c` if b is None)."""
        ca = self._canon(a)
        if b is None:
            return self._min_const_lb(ca, set())
        cb = self._canon(b)
        if ca == cb:
            return 0
        if self._topo_dirty:
            self._ensure_topo()
        if self._topo_depth.get(ca, 0) <= self._topo_depth.get(cb, 0):
            return None
        key = (ca, cb)
        if key in self._cache_dom:
            return self._cache_dom[key]
        res = self._dfs_gap(ca, cb, self._topo_depth.get(cb, 0), set())
        self._cache_dom[key] = res
        return res

    def _min_const_lb(self, a: Atom, visiting: Set[Atom]) -> int:
        ca = self._canon(a)
        cached = self._cache_const.get(ca)
        if cached is not None:
            return cached
        if ca in visiting:
            return 0
        visiting.add(ca)
        best = 0
        for atom, off in self.lower_bounds.get(ca, ()):
            if atom is None:
                if off > best:
                    best = off
            else:
                val = self._min_const_lb(atom, visiting) + off
                if val > best:
                    best = val
        visiting.remove(ca)
        self._cache_const[ca] = best
        return best

    def _dfs_gap(self, a: Atom, target: Atom, target_depth: int, visiting: Set[Atom]) -> Optional[int]:
        ca = self._canon(a)
        if ca == target:
            return 0
        if self._topo_depth.get(ca, 0) <= target_depth:
            return None
        key = (ca, target)
        if key in self._cache_dom:
            return self._cache_dom[key]
        if ca in visiting:
            return None
        visiting.add(ca)
        best: Optional[int] = None
        for atom, off in self.lower_bounds.get(ca, ()):
            if atom is None:
                continue
            cat = self._canon(atom)
            if cat == target:
                if best is None or off > best:
                    best = off
            elif cat != ca and self._topo_depth.get(cat, 0) > target_depth:
                sub = self._dfs_gap(cat, target, target_depth, visiting)
                if sub is not None:
                    cand = sub + off
                    if best is None or cand > best:
                        best = cand
        visiting.remove(ca)
        self._cache_dom[key] = best
        return best

    def dominates(self, lhs: TimeExpr, rhs: TimeExpr) -> bool:
        """Statically prove `lhs >= rhs` under all valid non-negative op durations.

        Since lhs = max_i L_i and rhs = max_j R_j:
            lhs >= rhs  <=>  forall j, exists i such that L_i >= R_j.
        """
        if lhs == rhs:
            return True
        l_terms = decompose_max_terms(lhs)
        r_terms = decompose_max_terms(rhs)
        for r_atom, r_off in r_terms:
            covered = False
            for l_atom, l_off in l_terms:
                if r_atom is None:
                    if l_atom is None:
                        if l_off >= r_off:
                            covered = True
                            break
                    else:
                        const_lb = self.min_gap(l_atom, None)
                        assert const_lb is not None
                        if l_off + const_lb >= r_off:
                            covered = True
                            break
                else:
                    if l_atom is None:
                        # A constant cannot dominate a variable-duration atom!
                        continue
                    gap = self.min_gap(l_atom, r_atom)
                    if gap is not None and (gap + l_off) >= r_off:
                        covered = True
                        break
            if not covered:
                return False
        return True

    def strictly_less_possible(self, t1: TimeExpr, t2: TimeExpr) -> bool:
        """Return True unless we can statically prove t1 <= t2 (i.e. t2 dominates t1)."""
        return not self.dominates(t2, t1)
