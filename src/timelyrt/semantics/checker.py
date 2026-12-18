"""O(L) Static Well-Formedness Checker for TimelyRT L1 Domain IR (Section 4.3 & 7.5).

Statically rejects all four paper error classes plus explicit cycle/deadlock detection:
  1. UNCOVERED_DEPENDENCY: An operation reads a variable-duration input at a phase `t`
     that does not symbolically dominate `timeof(input)` (e.g., constant phase `@3`).
  2. PREMATURE_BUFFER_REUSE: Overwriting an in-place buffer/slot or reclaiming/freeing
     state pages at a phase that does not dominate `end(d)` of all prior/concurrent readers.
  3. PHASE_INVERSION: Sequential statements within one thread violate `t1 <= t2`.
  4. STATE_SLICE_CONFLICT: Uninitialized state-slice read or overlapping concurrent writes
     (checked with Presburger linear integer solver alongside `t` ordering).
  5. DEADLOCK_CYCLE: Circular `timeof`/`end` dependency across threads or statements.

Also derives exact static Leases (end-based reclamation handles) for every state/buffer
and records timing breakdown (t_order_ms, slices_ms, leases_ms) matching Fig. 14a.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple

from timelyrt.ir.l1_domain import (
    AffineExpr,
    L1Module,
    L1Op,
    L1Schedule,
    L1Thread,
    SliceBound,
    StateSlice,
)
from timelyrt.semantics.presburger import LinearIneq, slice_is_covered_by, slices_may_overlap
from timelyrt.semantics.time_expr import (
    Atom,
    EndOf,
    SymbolicTimeEnv,
    TimeExpr,
    TimeOf,
    t_end,
    t_max,
    t_timeof,
)


class ErrorClass(str, Enum):
    UNCOVERED_DEPENDENCY = "UNCOVERED_DEPENDENCY"
    PREMATURE_BUFFER_REUSE = "PREMATURE_BUFFER_REUSE"
    PHASE_INVERSION = "PHASE_INVERSION"
    STATE_SLICE_CONFLICT = "STATE_SLICE_CONFLICT"
    DEADLOCK_CYCLE = "DEADLOCK_CYCLE"


@dataclass(frozen=True)
class CheckDiagnostic:
    error_class: ErrorClass
    message: str
    thread: str = ""
    op_handle: str = ""
    source_line: int = 0


@dataclass
class LeaseInfo:
    resource: str
    writer_handle: Optional[str]
    reader_handles: Tuple[str, ...]
    reclaim_time: Optional[TimeExpr]


@dataclass
class CheckReport:
    ok: bool
    diagnostics: List[CheckDiagnostic] = field(default_factory=list)
    leases: Dict[str, LeaseInfo] = field(default_factory=dict)
    t_order_ms: float = 0.0
    slices_ms: float = 0.0
    leases_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.t_order_ms + self.slices_ms + self.leases_ms

    def error_classes(self) -> Set[ErrorClass]:
        return {d.error_class for d in self.diagnostics}


def check_threads(
    threads: Sequence[L1Thread],
    *,
    pre_initialized_slices: Sequence[StateSlice] = (),
    external_inputs: Sequence[str] = (),
    domain_assumptions: Sequence[LinearIneq] = (),
    fail_fast: bool = False,
) -> CheckReport:
    """Run O(L) well-formedness checking over a set of concurrent L1 threads."""
    diags: List[CheckDiagnostic] = []
    t0 = time.perf_counter()

    # 1. Index all producers (outputs -> op, handle -> op) and build dependency graph
    val_producer: Dict[str, Tuple[str, L1Op]] = {}
    handle_producer: Dict[str, Tuple[str, L1Op]] = {}
    all_ops: List[Tuple[str, L1Op]] = []

    for th in threads:
        for op in th.ops:
            all_ops.append((th.name, op))
            handle_producer[op.handle] = (th.name, op)
            for o in op.outputs:
                val_producer[o] = (th.name, op)
            for ep in op.early_publishes:
                val_producer[ep] = (th.name, op)

    # 1b. C-2: Validate every value/handle referenced in effective_time() is defined (no ghost/OOB refs!)
    ext_set = set(external_inputs)
    for th_name, op in all_ops:
        t_eff = op.effective_time()
        for v in t_eff.referenced_values():
            root_v = v.split(".", 1)[0]
            if v not in val_producer and v not in ext_set and root_v not in ext_set:
                diags.append(
                    CheckDiagnostic(
                        error_class=ErrorClass.UNCOVERED_DEPENDENCY,
                        message=(
                            f"Undefined value '{v}' referenced in logical-time expression @{t_eff} "
                            f"of '{op.op_name}' ({op.handle})"
                        ),
                        thread=th_name,
                        op_handle=op.handle,
                        source_line=op.source_line,
                    )
                )
                if fail_fast:
                    t1 = time.perf_counter()
                    return CheckReport(ok=False, diagnostics=diags, t_order_ms=(t1 - t0) * 1000.0)
        for h in t_eff.referenced_handles():
            if h not in handle_producer:
                diags.append(
                    CheckDiagnostic(
                        error_class=ErrorClass.UNCOVERED_DEPENDENCY,
                        message=(
                            f"Undefined handle '{h}' referenced in end({h}) of '{op.op_name}' ({op.handle})"
                        ),
                        thread=th_name,
                        op_handle=op.handle,
                        source_line=op.source_line,
                    )
                )
                if fail_fast:
                    t1 = time.perf_counter()
                    return CheckReport(ok=False, diagnostics=diags, t_order_ms=(t1 - t0) * 1000.0)

    # 2. Detect cyclic timeof/end dependencies (DEADLOCK_CYCLE) via 3-color DFS
    adj: Dict[str, Set[str]] = {op.handle: set() for _, op in all_ops}
    for _, op in all_ops:
        t_eff = op.effective_time()
        for v in t_eff.referenced_values():
            if v in val_producer:
                adj[op.handle].add(val_producer[v][1].handle)
        for h in t_eff.referenced_handles():
            if h in handle_producer:
                adj[op.handle].add(h)

    color: Dict[str, int] = {}  # 0=white, 1=gray, 2=black

    def _dfs_cycle(u: str) -> bool:
        color[u] = 1
        for nxt in adj.get(u, ()):
            c = color.get(nxt, 0)
            if c == 1:
                return True
            if c == 0 and _dfs_cycle(nxt):
                return True
        color[u] = 2
        return False

    cycle_found = False
    for _, op in all_ops:
        if color.get(op.handle, 0) == 0:
            if _dfs_cycle(op.handle):
                cycle_found = True
                diags.append(
                    CheckDiagnostic(
                        error_class=ErrorClass.DEADLOCK_CYCLE,
                        message=f"Cyclic logical-time dependency involving handle '{op.handle}' ({op.op_name})",
                        op_handle=op.handle,
                        source_line=op.source_line,
                    )
                )
                break

    # 3. Build SymbolicTimeEnv partial order: timeof(y) >= t_launch, end(d) >= timeof(y) >= t_launch
    tenv = SymbolicTimeEnv()
    # External schedule inputs are available at the schedule's initial phase T
    from timelyrt.semantics.time_expr import t_origin
    for ext in ext_set:
        if ext not in val_producer:
            tenv.add_equiv(t_timeof(ext), t_origin("T"))
    if not cycle_found:
        for _, op in all_ops:
            t_eff = op.effective_time()
            end_atom = t_end(op.handle)
            tenv.add_geq(end_atom, t_eff)
            # Composite early publishes occur in monotonic order before final outputs & end(d)
            prev_ep: Optional[Atom] = None
            for ep in op.early_publishes:
                ep_atom = t_timeof(ep)
                tenv.add_geq(ep_atom, t_eff)
                if prev_ep is not None:
                    tenv.add_geq(ep_atom, prev_ep)
                tenv.add_geq(end_atom, ep_atom)
                prev_ep = ep_atom
            for o in op.outputs:
                o_atom = t_timeof(o)
                if not op.is_composite:
                    # For non-composite primitive ops, timeof(o) and end(d) coincide (canonicalize!)
                    tenv.add_equiv(o_atom, end_atom)
                else:
                    tenv.add_geq(o_atom, t_eff)
                    if prev_ep is not None:
                        tenv.add_geq(o_atom, prev_ep)
                    tenv.add_geq(end_atom, o_atom)

    # 4. Check UNCOVERED_DEPENDENCY and PHASE_INVERSION
    for th in threads:
        prev_time: Optional[TimeExpr] = None
        prev_op: Optional[L1Op] = None
        for op in th.ops:
            t_eff = op.effective_time()

            # 4a. Uncovered dependency: for every input x produced by an op, t_eff must dominate timeof(x)
            for inp in op.inputs:
                if inp in val_producer and inp not in ext_set:
                    if not tenv.dominates(t_eff, t_timeof(inp)):
                        diags.append(
                            CheckDiagnostic(
                                error_class=ErrorClass.UNCOVERED_DEPENDENCY,
                                message=(
                                    f"Op '{op.op_name}' ({op.handle}) reads '{inp}' at phase @{t_eff}, "
                                    f"which does not statically cover timeof({inp})"
                                ),
                                thread=th.name,
                                op_handle=op.handle,
                                source_line=op.source_line,
                            )
                        )
                        if fail_fast:
                            t1 = time.perf_counter()
                            return CheckReport(ok=False, diagnostics=diags, t_order_ms=(t1 - t0) * 1000.0)

            # 4b. Phase inversion: sequential statements in one thread must satisfy t_prev <= t_cur
            if prev_time is not None and prev_op is not None:
                if not tenv.dominates(t_eff, prev_time):
                    diags.append(
                        CheckDiagnostic(
                            error_class=ErrorClass.PHASE_INVERSION,
                            message=(
                                f"Phase inversion in thread '{th.name}': '{op.op_name}' @{t_eff} "
                                f"cannot be proven >= previous '{prev_op.op_name}' @{prev_time}"
                            ),
                            thread=th.name,
                            op_handle=op.handle,
                            source_line=op.source_line,
                        )
                    )
                    if fail_fast:
                        t1 = time.perf_counter()
                        return CheckReport(ok=False, diagnostics=diags, t_order_ms=(t1 - t0) * 1000.0)
            prev_time = t_eff
            prev_op = op

    t1 = time.perf_counter()

    # 5. State-Slice Conflicts (Presburger solver alongside `t` ordering)
    # Partition accesses by state_name (keeps complexity O(L) across layers!)
    writes_by_state: Dict[str, List[Tuple[str, L1Op, StateSlice]]] = {}
    reads_by_state: Dict[str, List[Tuple[str, L1Op, StateSlice]]] = {}
    frees_by_state: Dict[str, List[Tuple[str, L1Op, StateSlice]]] = {}

    for th_name, op in all_ops:
        for sl in op.state_writes:
            writes_by_state.setdefault(sl.state_name, []).append((th_name, op, sl))
        for sl in op.state_reads:
            reads_by_state.setdefault(sl.state_name, []).append((th_name, op, sl))
        for sl in op.state_frees:
            frees_by_state.setdefault(sl.state_name, []).append((th_name, op, sl))

    pre_by_state: Dict[str, List[StateSlice]] = {}
    for psl in pre_initialized_slices:
        pre_by_state.setdefault(psl.state_name, []).append(psl)

    def _ordered_before(op_a: L1Op, op_b: L1Op) -> bool:
        """Return True if op_a statically completes (end(a)) <= op_b launch."""
        if op_a.handle == op_b.handle:
            return False
        return tenv.dominates(op_b.effective_time(), t_end(op_a.handle))

    def _read_ordered_after_write(write_op: L1Op, read_op: L1Op) -> bool:
        """Return True if read_op launches >= write_op's ready time (timeof or end)."""
        if write_op.handle == read_op.handle:
            return False
        t_r = read_op.effective_time()
        if tenv.dominates(t_r, t_end(write_op.handle)):
            return True
        for o in write_op.outputs + write_op.early_publishes:
            if tenv.dominates(t_r, t_timeof(o)):
                return True
        return False

    def _leading_const_key(sl: StateSlice) -> Optional[int]:
        if sl.axes:
            a0 = sl.axes[0]
            if a0.lo.is_const() and a0.hi.is_const() and a0.hi.const == a0.lo.const + 1:
                return a0.lo.const
        return None

    # 5a. Concurrent disjoint writes (bucketed by constant leading axis like layer `l` for O(L)!)
    for st_name, wlist in writes_by_state.items():
        buckets: Dict[Optional[int], List[Tuple[str, L1Op, StateSlice]]] = {}
        for item in wlist:
            buckets.setdefault(_leading_const_key(item[2]), []).append(item)

        wildcard = buckets.get(None, [])
        for key, group in buckets.items():
            compare_pool = group if key is None else group + wildcard
            n = len(group)
            for i in range(n):
                th1, op1, sl1 = group[i]
                for j in range(i + 1, len(compare_pool)):
                    th2, op2, sl2 = compare_pool[j]
                    if op1.handle == op2.handle:
                        continue
                    # If strictly ordered by `end`, sequential reuse is allowed
                    if _ordered_before(op1, op2) or _ordered_before(op2, op1):
                        continue
                    overlap, wit = slices_may_overlap(sl1, sl2, domain_assumptions)
                    if overlap:
                        diags.append(
                            CheckDiagnostic(
                                error_class=ErrorClass.STATE_SLICE_CONFLICT,
                                message=(
                                    f"Concurrent overlapping writes to '{st_name}': "
                                    f"{op1.handle} writes {sl1} and {op2.handle} writes {sl2} "
                                    f"(witness={wit})"
                                ),
                                thread=f"{th1}|{th2}",
                                op_handle=op2.handle,
                                source_line=op2.source_line,
                            )
                        )
                        if fail_fast:
                            t2 = time.perf_counter()
                            return CheckReport(ok=False, diagnostics=diags, t_order_ms=(t1 - t0) * 1000.0, slices_ms=(t2 - t1) * 1000.0)

    # 5b. Initialized reads: every read slice must be covered by pre-init + completed writes

    for st_name, rlist in reads_by_state.items():
        wlist = writes_by_state.get(st_name, [])
        pre_list = pre_by_state.get(st_name, [])
        w_buckets: Dict[Optional[int], List[Tuple[str, L1Op, StateSlice]]] = {}
        for item in wlist:
            w_buckets.setdefault(_leading_const_key(item[2]), []).append(item)
        w_wild = w_buckets.get(None, [])

        pre_buckets: Dict[Optional[int], List[StateSlice]] = {}
        for psl in pre_list:
            pre_buckets.setdefault(_leading_const_key(psl), []).append(psl)
        pre_wild = pre_buckets.get(None, [])

        for th_r, op_r, sl_r in rlist:
            key = _leading_const_key(sl_r)
            # C-4 Fix: When key is None (interval/symbolic leading axis like K[0:2]), merge ALL constant buckets + wildcards!
            cand_writes = (w_buckets.get(key, []) + w_wild) if key is not None else wlist
            prior_slices: List[StateSlice] = (
                (list(pre_buckets.get(key, [])) + list(pre_wild)) if key is not None else list(pre_list)
            )
            for _, op_w, sl_w in cand_writes:
                if _read_ordered_after_write(op_w, op_r):
                    prior_slices.append(sl_w)
            covered, wit = slice_is_covered_by(sl_r, prior_slices, domain_assumptions)
            if not covered:
                diags.append(
                    CheckDiagnostic(
                        error_class=ErrorClass.STATE_SLICE_CONFLICT,
                        message=(
                            f"Uninitialized read of state slice {sl_r} in '{op_r.op_name}' "
                            f"({op_r.handle}) @{op_r.effective_time()} (uncovered witness={wit})"
                        ),
                        thread=th_r,
                        op_handle=op_r.handle,
                        source_line=op_r.source_line,
                    )
                )

    t2 = time.perf_counter()

    # 6. Premature Buffer Reuse & End-Based Lease Derivation
    leases: Dict[str, LeaseInfo] = {}

    readers_of_var: Dict[str, List[L1Op]] = {}
    for _, op in all_ops:
        for inp in op.inputs:
            readers_of_var.setdefault(inp, []).append(op)

    for th_name, op in all_ops:
        if op.in_place_target:
            buf = op.in_place_target
            for r_op in readers_of_var.get(buf, []):
                if r_op.handle == op.handle:
                    continue
                if not tenv.dominates(op.effective_time(), t_end(r_op.handle)):
                    diags.append(
                        CheckDiagnostic(
                            error_class=ErrorClass.PREMATURE_BUFFER_REUSE,
                            message=(
                                f"Premature in-place reuse of '{buf}' by '{op.op_name}' ({op.handle}) "
                                f"@{op.effective_time()} before end({r_op.handle}) of reader '{r_op.op_name}'"
                            ),
                            thread=th_name,
                            op_handle=op.handle,
                            source_line=op.source_line,
                        )
                    )

    # Bucket reads AND writes by leading constant axis for O(L) free/overwrite lease checks (C-3 symmetric free vs read & write)
    for st_name, flist in frees_by_state.items():
        rlist = reads_by_state.get(st_name, [])
        r_buckets: Dict[Optional[int], List[Tuple[str, L1Op, StateSlice]]] = {}
        for item in rlist:
            r_buckets.setdefault(_leading_const_key(item[2]), []).append(item)
        r_wild = r_buckets.get(None, [])

        wlist_f = writes_by_state.get(st_name, [])
        w_buckets_f: Dict[Optional[int], List[Tuple[str, L1Op, StateSlice]]] = {}
        for item in wlist_f:
            w_buckets_f.setdefault(_leading_const_key(item[2]), []).append(item)
        w_wild_f = w_buckets_f.get(None, [])

        for th_f, op_f, sl_f in flist:
            key = _leading_const_key(sl_f)
            cand_reads = (r_buckets.get(key, []) + r_wild) if key is not None else rlist
            for _, op_r, sl_r in cand_reads:
                if op_r.handle == op_f.handle:
                    continue
                ov, _ = slices_may_overlap(sl_f, sl_r, domain_assumptions)
                if ov and not tenv.dominates(op_f.effective_time(), t_end(op_r.handle)):
                    diags.append(
                        CheckDiagnostic(
                            error_class=ErrorClass.PREMATURE_BUFFER_REUSE,
                            message=(
                                f"Premature free/reclaim of {sl_f} by '{op_f.op_name}' ({op_f.handle}) "
                                f"@{op_f.effective_time()} while reader '{op_r.op_name}' ({op_r.handle}) "
                                f"has not reached end({op_r.handle})"
                            ),
                            thread=th_f,
                            op_handle=op_f.handle,
                            source_line=op_f.source_line,
                        )
                    )
                    if fail_fast:
                        t3 = time.perf_counter()
                        return CheckReport(ok=False, diagnostics=diags, t_order_ms=(t1 - t0) * 1000.0, slices_ms=(t2 - t1) * 1000.0, leases_ms=(t3 - t2) * 1000.0)

            # C-3 Fix: free(S[sigma]) is destructive against overlapping writes too unless strictly ordered!
            cand_writes_f = (w_buckets_f.get(key, []) + w_wild_f) if key is not None else wlist_f
            for _, op_w, sl_w in cand_writes_f:
                if op_w.handle == op_f.handle:
                    continue
                # If write happens strictly after free completes (re-allocation), that is valid sequential reuse
                if tenv.dominates(op_w.effective_time(), t_end(op_f.handle)):
                    continue
                ov, _ = slices_may_overlap(sl_f, sl_w, domain_assumptions)
                write_done_before_free = tenv.dominates(op_f.effective_time(), t_end(op_w.handle)) or (
                    op_w.is_composite and _read_ordered_after_write(op_w, op_f)
                )
                if ov and not write_done_before_free:
                    diags.append(
                        CheckDiagnostic(
                            error_class=ErrorClass.PREMATURE_BUFFER_REUSE,
                            message=(
                                f"Premature free/reclaim of {sl_f} by '{op_f.op_name}' ({op_f.handle}) "
                                f"@{op_f.effective_time()} while writer '{op_w.op_name}' ({op_w.handle}) "
                                f"has not reached end({op_w.handle})"
                            ),
                            thread=th_f,
                            op_handle=op_f.handle,
                            source_line=op_f.source_line,
                        )
                    )
                    if fail_fast:
                        t3 = time.perf_counter()
                        return CheckReport(ok=False, diagnostics=diags, t_order_ms=(t1 - t0) * 1000.0, slices_ms=(t2 - t1) * 1000.0, leases_ms=(t3 - t2) * 1000.0)

    for st_name, wlist in writes_by_state.items():
        rlist = reads_by_state.get(st_name, [])
        r_buckets = {}
        for item in rlist:
            r_buckets.setdefault(_leading_const_key(item[2]), []).append(item)
        r_wild = r_buckets.get(None, [])
        for th_w, op_w, sl_w in wlist:
            key = _leading_const_key(sl_w)
            cand_reads = r_buckets.get(key, []) + (r_wild if key is not None else []) if key is not None else rlist
            for _, op_r, sl_r in cand_reads:
                if op_r.handle == op_w.handle:
                    continue
                if _read_ordered_after_write(op_w, op_r):
                    continue
                ov, _ = slices_may_overlap(sl_w, sl_r, domain_assumptions)
                if ov and not tenv.dominates(op_w.effective_time(), t_end(op_r.handle)):
                    diags.append(
                        CheckDiagnostic(
                            error_class=ErrorClass.PREMATURE_BUFFER_REUSE,
                            message=(
                                f"Premature overwrite of {sl_w} by '{op_w.op_name}' ({op_w.handle}) "
                                f"@{op_w.effective_time()} before end({op_r.handle}) of reader '{op_r.op_name}'"
                            ),
                            thread=th_w,
                            op_handle=op_w.handle,
                            source_line=op_w.source_line,
                        )
                    )
                    if fail_fast:
                        t3 = time.perf_counter()
                        return CheckReport(ok=False, diagnostics=diags, t_order_ms=(t1 - t0) * 1000.0, slices_ms=(t2 - t1) * 1000.0, leases_ms=(t3 - t2) * 1000.0)

    # 6c. Derive automatic end-based Leases for all tracked values & state slices
    if not fail_fast:
        for val, (_, w_op) in val_producer.items():
            r_handles = tuple(r.handle for r in readers_of_var.get(val, []) if r.handle != w_op.handle)
            reclaim_t = t_max(*(t_end(h) for h in r_handles)) if r_handles else t_end(w_op.handle)
            leases[val] = LeaseInfo(
                resource=val,
                writer_handle=w_op.handle,
                reader_handles=r_handles,
                reclaim_time=reclaim_t,
            )

        for st_name, rlist in reads_by_state.items():
            r_handles = tuple(dict.fromkeys(op.handle for _, op, _ in rlist))
            reclaim_t = t_max(*(t_end(h) for h in r_handles)) if r_handles else None
            leases[f"state:{st_name}"] = LeaseInfo(
                resource=f"state:{st_name}",
                writer_handle=writes_by_state[st_name][0][1].handle if st_name in writes_by_state else None,
                reader_handles=r_handles,
                reclaim_time=reclaim_t,
            )

    t3 = time.perf_counter()

    return CheckReport(
        ok=(len(diags) == 0),
        diagnostics=diags,
        leases=leases,
        t_order_ms=(t1 - t0) * 1000.0,
        slices_ms=(t2 - t1) * 1000.0,
        leases_ms=(t3 - t2) * 1000.0,
    )


def check_module(mod: L1Module, *, fail_fast: bool = False) -> CheckReport:
    """Run static well-formedness checking across all funcs, flows, and schedules in L1Module."""
    all_diags: List[CheckDiagnostic] = []
    all_leases: Dict[str, LeaseInfo] = {}
    t_ord = 0.0
    t_sl = 0.0
    t_ls = 0.0

    # Common positive domain assumptions for single-request symbolic params (pos >= 0, N >= 1)
    default_assumptions = [
        LinearIneq.geq(AffineExpr.var("pos"), AffineExpr.constant(0)),
        LinearIneq.geq(AffineExpr.var("N"), AffineExpr.constant(1)),
        LinearIneq.geq(AffineExpr.var("l"), AffineExpr.constant(0)),
        LinearIneq.geq(AffineExpr.var("r"), AffineExpr.constant(0)),
    ]

    # Check each @timely.func assuming prior prefix [0, pos) is pre-initialized in KV states
    for fname, fn in mod.funcs.items():
        pre_slices: List[StateSlice] = []
        for sname, sspec in mod.states.items():
            if sspec.has_format("paged"):  # paged KV state: K[l, r, 0:pos] pre-initialized
                pre_slices.append(
                    StateSlice(
                        sname,
                        (
                            SliceBound.point(AffineExpr.var("l")),
                            SliceBound.point(AffineExpr.var("r")),
                            SliceBound(AffineExpr.constant(0), AffineExpr.var("pos")),
                        ),
                    )
                )
            else:  # recurrent / ring state: S[l, r] pre-initialized
                pre_slices.append(
                    StateSlice(
                        sname,
                        (
                            SliceBound.point(AffineExpr.var("l")),
                            SliceBound.point(AffineExpr.var("r")),
                        ),
                    )
                )
        rep = check_threads(
            [L1Thread(name=f"func:{fname}", ops=fn.ops)],
            pre_initialized_slices=pre_slices,
            external_inputs=fn.params,
            domain_assumptions=default_assumptions,
        )
        all_diags.extend(rep.diagnostics)
        all_leases.update(rep.leases)
        t_ord += rep.t_order_ms
        t_sl += rep.slices_ms
        t_ls += rep.leases_ms

    # Check each @timely.flow
    for flname, fl in mod.flows.items():
        rep = check_threads(
            [L1Thread(name=f"flow:{flname}", ops=fl.ops)],
            external_inputs=fl.params,
            domain_assumptions=default_assumptions,
        )
        all_diags.extend(rep.diagnostics)
        all_leases.update(rep.leases)
        t_ord += rep.t_order_ms
        t_sl += rep.slices_ms
        t_ls += rep.leases_ms

    # Check each @timely.schedule
    for scname, sc in mod.schedules.items():
        # Any state passed as schedule parameter (e.g. X, K_pre) is pre-initialized along its full param extent
        pre_slices = []
        for p in sc.params:
            if p in mod.states or p.startswith(("X", "K", "V", "S")):
                pre_slices.append(
                    StateSlice(p, (SliceBound(AffineExpr.constant(0), AffineExpr.constant(1024)),))
                )
        rep = check_threads(
            sc.threads,
            pre_initialized_slices=pre_slices,
            external_inputs=sc.params,
            domain_assumptions=default_assumptions,
            fail_fast=fail_fast,
        )
        all_diags.extend(rep.diagnostics)
        all_leases.update(rep.leases)
        t_ord += rep.t_order_ms
        t_sl += rep.slices_ms
        t_ls += rep.leases_ms

    return CheckReport(
        ok=(len(all_diags) == 0),
        diagnostics=all_diags,
        leases=all_leases,
        t_order_ms=t_ord,
        slices_ms=t_sl,
        leases_ms=t_ls,
    )
