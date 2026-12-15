"""Affine / Presburger Linear Integer Slice Constraint Solver (Section 4.3 & 6).

Solves conjunctions of linear integer inequalities:
    sum_i a_i * x_i + c >= 0
using:
  1. Exact analytical axis projection for rectangular slices (eliminates index vars
     in O(1) without introducing extra dimensions!).
  2. Exact rational Fourier-Motzkin elimination with redundancy pruning + integer
     branch-and-bound for general affine constraints.

Used by the L1 Static Well-Formedness Checker to prove in microseconds:
  - Disjointness of concurrent writes to persistent `timely.State` slices.
  - Initialized-read containment (every index in a read slice is covered by
    prior completed writes along all axes).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor, gcd
from typing import Dict, List, Optional, Sequence, Set, Tuple

from timelyrt.ir.l1_domain import AffineExpr, SliceBound, StateSlice


@dataclass(frozen=True)
class LinearIneq:
    """Represents `sum(coeffs[v] * v) + const >= 0` with exact integer coefficients."""
    coeffs: Tuple[Tuple[str, int], ...]
    const: int

    @staticmethod
    def from_expr_geq_zero(expr: AffineExpr) -> "LinearIneq":
        d = expr.to_dict()
        vals = [abs(v) for v in d.values()]
        if vals:
            g = vals[0]
            for x in vals[1:]:
                g = gcd(g, x)
            if g > 1:
                d = {k: v // g for k, v in d.items()}
                c = expr.const // g
                return LinearIneq(tuple(sorted(d.items())), c)
        return LinearIneq(tuple(sorted(d.items())), expr.const)

    @staticmethod
    def geq(lhs: AffineExpr, rhs: AffineExpr) -> "LinearIneq":
        return LinearIneq.from_expr_geq_zero(lhs - rhs)

    @staticmethod
    def gt(lhs: AffineExpr, rhs: AffineExpr) -> "LinearIneq":
        return LinearIneq.from_expr_geq_zero((lhs - rhs) - 1)

    @staticmethod
    def leq(lhs: AffineExpr, rhs: AffineExpr) -> "LinearIneq":
        return LinearIneq.from_expr_geq_zero(rhs - lhs)

    @staticmethod
    def lt(lhs: AffineExpr, rhs: AffineExpr) -> "LinearIneq":
        return LinearIneq.from_expr_geq_zero((rhs - lhs) - 1)

    def vars(self) -> Set[str]:
        return {k for k, _ in self.coeffs}


def _rational_feasible(ineqs: List[LinearIneq]) -> Tuple[bool, Optional[Dict[str, Fraction]]]:
    """Exact Fourier-Motzkin elimination over Q with immediate contradiction & duplicate pruning."""
    cur: List[Tuple[Dict[str, Fraction], Fraction]] = []
    for ineq in ineqs:
        if not ineq.coeffs:
            if ineq.const < 0:
                return False, None
            continue
        cur.append(({k: Fraction(v) for k, v in ineq.coeffs}, Fraction(ineq.const)))

    all_vars = sorted({k for cmap, _ in cur for k in cmap})
    stack: List[Tuple[str, List[Tuple[Dict[str, Fraction], Fraction]], List[Tuple[Dict[str, Fraction], Fraction]]]] = []

    for var in all_vars:
        pos: List[Tuple[Dict[str, Fraction], Fraction]] = []
        neg: List[Tuple[Dict[str, Fraction], Fraction]] = []
        zero: List[Tuple[Dict[str, Fraction], Fraction]] = []
        for cmap, c in cur:
            a = cmap.get(var, Fraction(0))
            if a == 0:
                zero.append((cmap, c))
            else:
                rest = {k: v for k, v in cmap.items() if k != var}
                if a > 0:
                    pos.append(({k: -v / a for k, v in rest.items()}, -c / a))
                else:
                    neg.append(({k: v / (-a) for k, v in rest.items()}, c / (-a)))

        stack.append((var, pos, neg))
        # Deduplicate keeping tightest constant for identical variable maps
        tightest: Dict[Tuple[Tuple[str, Fraction], ...], Fraction] = {}

        def _insert(cmap: Dict[str, Fraction], c: Fraction) -> bool:
            if not cmap:
                return c >= 0
            key = tuple(sorted(cmap.items()))
            prev = tightest.get(key)
            if prev is None or c < prev:
                tightest[key] = c
            return True

        for cmap, c in zero:
            if not _insert(cmap, c):
                return False, None
        for lb_map, lb_c in pos:
            for ub_map, ub_c in neg:
                comb: Dict[str, Fraction] = dict(ub_map)
                for k, v in lb_map.items():
                    comb[k] = comb.get(k, Fraction(0)) - v
                comb = {k: v for k, v in comb.items() if v != 0}
                if not _insert(comb, ub_c - lb_c):
                    return False, None

        cur = [(dict(k), c) for k, c in tightest.items()]

    witness: Dict[str, Fraction] = {}
    for var, pos, neg in reversed(stack):
        lo: Optional[Fraction] = None
        hi: Optional[Fraction] = None
        for lb_map, lb_c in pos:
            val = lb_c + sum(v * witness[k] for k, v in lb_map.items())
            lo = val if lo is None else max(lo, val)
        for ub_map, ub_c in neg:
            val = ub_c + sum(v * witness[k] for k, v in ub_map.items())
            hi = val if hi is None else min(hi, val)
        if lo is not None and hi is not None:
            if lo > hi:
                return False, None
            c_lo = ceil(lo)
            witness[var] = Fraction(c_lo) if c_lo <= hi else (lo + hi) / 2
        elif lo is not None:
            witness[var] = Fraction(ceil(lo))
        elif hi is not None:
            witness[var] = Fraction(floor(hi))
        else:
            witness[var] = Fraction(0)
    return True, witness


def is_integer_satisfiable(ineqs: Sequence[LinearIneq], max_branches: int = 32) -> Tuple[bool, Optional[Dict[str, int]]]:
    """Decide integer satisfiability via Fourier-Motzkin + branch-and-bound."""
    # Quick constant check
    for ineq in ineqs:
        if not ineq.coeffs and ineq.const < 0:
            return False, None

    def _solve(constraints: List[LinearIneq], depth: int) -> Tuple[bool, Optional[Dict[str, int]]]:
        sat, wit = _rational_feasible(constraints)
        if not sat or wit is None:
            return False, None
        frac_vars = [(v, val) for v, val in wit.items() if val.denominator != 1]
        if not frac_vars:
            return True, {v: int(val) for v, val in wit.items()}
        if depth <= 0:
            return True, None
        var, val = frac_vars[0]
        ok1, w1 = _solve(constraints + [LinearIneq.leq(AffineExpr.var(var), AffineExpr.constant(floor(val)))], depth - 1)
        if ok1:
            return True, w1
        return _solve(constraints + [LinearIneq.geq(AffineExpr.var(var), AffineExpr.constant(ceil(val)))], depth - 1)

    return _solve(list(ineqs), max_branches)


def _bound_nonempty(b: SliceBound) -> LinearIneq:
    return LinearIneq.lt(b.lo, b.hi)


def slices_may_overlap(
    s1: StateSlice,
    s2: StateSlice,
    extra_constraints: Sequence[LinearIneq] = (),
) -> Tuple[bool, Optional[Dict[str, int]]]:
    """Return (True, witness) if slices s1 and s2 can share an integer index point.

    Analytical axis projection (exact over Z):
      exists idx : lo1 <= idx < hi1 and lo2 <= idx < hi2
      <=>  lo1 < hi1  and  lo2 < hi2  and  lo1 < hi2  and  lo2 < hi1.
    """
    if s1.state_name != s2.state_name or len(s1.axes) != len(s2.axes):
        return False, None

    all_const = True
    ineqs: List[LinearIneq] = []
    for b1, b2 in zip(s1.axes, s2.axes):
        if b1.lo.is_const() and b1.hi.is_const() and b2.lo.is_const() and b2.hi.is_const():
            if not (b1.lo.const < b1.hi.const and b2.lo.const < b2.hi.const and b1.lo.const < b2.hi.const and b2.lo.const < b1.hi.const):
                return False, None
        else:
            all_const = False
            ineqs.append(LinearIneq.lt(b1.lo, b1.hi))
            ineqs.append(LinearIneq.lt(b2.lo, b2.hi))
            ineqs.append(LinearIneq.lt(b1.lo, b2.hi))
            ineqs.append(LinearIneq.lt(b2.lo, b1.hi))
    if all_const:
        return True, {}
    return is_integer_satisfiable(list(extra_constraints) + ineqs)


def _subtract_box(
    box: Tuple[SliceBound, ...],
    sub: Tuple[SliceBound, ...],
    extra: Sequence[LinearIneq],
) -> List[Tuple[SliceBound, ...]]:
    """Exact difference of axis-aligned boxes: `box \\ sub` as a disjoint union of sub-boxes.

    For each axis `d` where `box[d]` and `sub[d]` can differ, splits `box` into:
      - left slice `[box.lo, min(box.hi, sub.lo))` (if satisfiable with `box.lo < sub.lo`)
      - right slice `[max(box.lo, sub.hi), box.hi)` (if satisfiable with `sub.hi < box.hi`)
    and narrows the remaining box along axis `d` to the overlap with `sub[d]`.
    This avoids introducing any index variables and handles `K[l,r,0:pos] U K[l,r,pos:pos+N]`
    in O(rank) time!
    """
    # Quick check: do box and sub even overlap?
    ov_ineqs = list(extra)
    for b1, b2 in zip(box, sub):
        ov_ineqs.append(LinearIneq.lt(b1.lo, b1.hi))
        ov_ineqs.append(LinearIneq.lt(b2.lo, b2.hi))
        ov_ineqs.append(LinearIneq.lt(b1.lo, b2.hi))
        ov_ineqs.append(LinearIneq.lt(b2.lo, b1.hi))
    ov_sat, _ = is_integer_satisfiable(ov_ineqs)
    if not ov_sat:
        return [box]

    pieces: List[Tuple[SliceBound, ...]] = []
    rem = list(box)

    for d, (rb, sb) in enumerate(zip(box, sub)):
        # If bounds are syntactically identical on axis d, no residue on axis d!
        if rb.lo == sb.lo and rb.hi == sb.hi:
            continue

        # Left residue: rb.lo <= x < sb.lo (and x < rb.hi)
        left_cond = list(extra) + [
            LinearIneq.lt(rb.lo, sb.lo),
            LinearIneq.lt(rb.lo, rb.hi),
        ]
        # Can sb.lo <= rb.hi? Use sb.lo if rb.hi >= sb.lo else rb.hi
        left_sat, _ = is_integer_satisfiable(left_cond)
        if left_sat:
            # Check if rb.hi can be < sb.lo vs >= sb.lo
            ge_sat, _ = is_integer_satisfiable(left_cond + [LinearIneq.geq(rb.hi, sb.lo)])
            if ge_sat:
                p = list(rem)
                p[d] = SliceBound(rb.lo, sb.lo)
                pieces.append(tuple(p))
            lt_sat, _ = is_integer_satisfiable(left_cond + [LinearIneq.lt(rb.hi, sb.lo)])
            if lt_sat:
                p = list(rem)
                p[d] = SliceBound(rb.lo, rb.hi)
                pieces.append(tuple(p))

        # Right residue: sb.hi <= x < rb.hi (and x >= rb.lo)
        right_cond = list(extra) + [
            LinearIneq.lt(sb.hi, rb.hi),
            LinearIneq.lt(rb.lo, rb.hi),
        ]
        right_sat, _ = is_integer_satisfiable(right_cond)
        if right_sat:
            le_sat, _ = is_integer_satisfiable(right_cond + [LinearIneq.leq(rb.lo, sb.hi)])
            if le_sat:
                p = list(rem)
                p[d] = SliceBound(sb.hi, rb.hi)
                pieces.append(tuple(p))
            gt_sat, _ = is_integer_satisfiable(right_cond + [LinearIneq.gt(rb.lo, sb.hi)])
            if gt_sat:
                p = list(rem)
                p[d] = SliceBound(rb.lo, rb.hi)
                pieces.append(tuple(p))

        # Narrow remainder along axis d to intersection [max(rb.lo, sb.lo), min(rb.hi, sb.hi))
        # Exact when order is known; otherwise keep tighter known bound
        if rb.lo == sb.lo:
            new_lo = rb.lo
        elif not is_integer_satisfiable(list(extra) + [LinearIneq.gt(rb.lo, sb.lo)])[0]:
            new_lo = sb.lo
        elif not is_integer_satisfiable(list(extra) + [LinearIneq.gt(sb.lo, rb.lo)])[0]:
            new_lo = rb.lo
        else:
            new_lo = sb.lo

        if rb.hi == sb.hi:
            new_hi = rb.hi
        elif not is_integer_satisfiable(list(extra) + [LinearIneq.lt(rb.hi, sb.hi)])[0]:
            new_hi = sb.hi
        elif not is_integer_satisfiable(list(extra) + [LinearIneq.lt(sb.hi, rb.hi)])[0]:
            new_hi = rb.hi
        else:
            new_hi = sb.hi

        rem[d] = SliceBound(new_lo, new_hi)

    return pieces


def slice_is_covered_by(
    read_slice: StateSlice,
    written_slices: Sequence[StateSlice],
    extra_constraints: Sequence[LinearIneq] = (),
) -> Tuple[bool, Optional[Dict[str, int]]]:
    """Prove every point in `read_slice` is contained in the union of `written_slices`."""
    matching = [
        w for w in written_slices
        if w.state_name == read_slice.state_name and len(w.axes) == len(read_slice.axes)
    ]

    # O(1) constant non-emptiness & single-writer containment fast path
    r_all_const = all(b.lo.is_const() and b.hi.is_const() for b in read_slice.axes)
    if r_all_const:
        if any(b.lo.const >= b.hi.const for b in read_slice.axes):
            return True, None
        if not matching:
            return False, {}
        for w in matching:
            if w.axes == read_slice.axes:
                return True, None
            if all(
                wb.lo.is_const() and wb.hi.is_const() and wb.lo.const <= rb.lo.const and rb.hi.const <= wb.hi.const
                for rb, wb in zip(read_slice.axes, w.axes)
            ):
                return True, None
    else:
        for w in matching:
            if w.axes == read_slice.axes:
                return True, None
        # Check if read_slice itself is non-empty
        r_ineqs = list(extra_constraints) + [_bound_nonempty(b) for b in read_slice.axes]
        r_sat, r_wit = is_integer_satisfiable(r_ineqs)
        if not r_sat:
            return True, None
        if not matching:
            return False, r_wit

    uncovered: List[Tuple[SliceBound, ...]] = [read_slice.axes]
    for w in matching:
        next_uncovered: List[Tuple[SliceBound, ...]] = []
        for box in uncovered:
            next_uncovered.extend(_subtract_box(box, w.axes, extra_constraints))
        uncovered = next_uncovered
        if not uncovered:
            return True, None

    # Filter any remaining boxes that are empty under extra_constraints
    for box in uncovered:
        b_ineqs = list(extra_constraints) + [_bound_nonempty(b) for b in box]
        sat, wit = is_integer_satisfiable(b_ineqs)
        if sat:
            return False, wit
    return True, None
