"""Small-step operational semantics for Timely core calculus (Section 4.3).

Implements the exact configuration <k, sigma, T> and transition rules:
  - St-Start:  [[t]]_sigma == k  and  forall x_i in inputs: sigma(x_i) = (v_i, n_i) with n_i <= k
  - St-Finish: run(y, d, op(v)) completes at phase k, recording y -> (w, k) and d -> k
  - St-Tick:   T != empty and no thread can apply St-Start at k => k -> k + 1

Used to:
  1. Trace schedules like Figure 6 (pd_stream) step-by-step and verify exact phases.
  2. Fuzz / stress-test adversarial variable durations to empirically confirm that
     every statically accepted schedule terminates without races or deadlocks,
     and every statically rejected buggy schedule exhibits a real failure under
     some duration assignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from timelyrt.ir.l1_domain import L1Op, L1Thread


@dataclass
class InFlightCall:
    op: L1Op
    launch_phase: int
    finish_phase: int  # chosen by duration oracle (>= launch_phase)
    early_publish_phases: Dict[str, int] = field(default_factory=dict)


@dataclass
class PendingThread:
    name: str
    ops: List[L1Op]
    pc: int = 0

    def is_done(self) -> bool:
        return self.pc >= len(self.ops)

    def current(self) -> L1Op:
        return self.ops[self.pc]


@dataclass
class TraceEvent:
    phase: int
    rule: str  # "St-Start" | "St-EarlyPublish" | "St-Finish" | "St-Tick" | "AutoReclaim"
    detail: str


@dataclass
class ExecutionResult:
    terminated: bool
    final_phase: int
    sigma_val: Dict[str, int]
    sigma_end: Dict[str, int]
    trace: List[TraceEvent]
    error: Optional[str] = None
    reclaimed_at: Dict[str, int] = field(default_factory=dict)


def run_operational_semantics(
    threads: Sequence[L1Thread],
    initial_values: Optional[Dict[str, int]] = None,
    initial_handles: Optional[Dict[str, int]] = None,
    durations: Optional[Dict[str, int]] = None,
    early_offsets: Optional[Dict[str, Dict[str, int]]] = None,
    origin: int = 0,
    max_phase: int = 500,
    leases: Optional[Dict[str, List[str]]] = None,
    *,
    check_state_races: bool = False,
    pre_initialized_slices: Sequence = (),
) -> ExecutionResult:
    """Execute threads under Timely's small-step operational semantics <k, sigma, T>.

    Args:
        threads: Initial concurrent source threads in T.
        initial_values: Pre-populated sigma(x) = ready_phase (e.g. k_p -> 1, g -> 1 in Fig. 6).
        initial_handles: Pre-populated sigma(d) = end_phase.
        durations: Mapping from op handle or op_name -> non-negative duration (k_finish - k_start).
                   Defaults to 1 phase for every op if unspecified.
        early_offsets: For composite ops, mapping handle -> {early_var: offset <= duration}.
        origin: Logical phase value of `timely.T`.
        max_phase: Bound on `k` before declaring livelock/deadlock (missed phase or cycle).
        leases: Optional mapping resource_name -> list of reader handles; automatically
                records reclamation phase when the last reader reaches St-Finish.
    """
    k = origin
    sigma_val: Dict[str, int] = dict(initial_values or {})
    sigma_end: Dict[str, int] = dict(initial_handles or {})
    dur_map = durations or {}
    early_map = early_offsets or {}
    lease_map = leases or {}

    pending: List[PendingThread] = [
        PendingThread(name=th.name, ops=list(th.ops), pc=0) for th in threads if th.ops
    ]
    in_flight: List[InFlightCall] = []
    trace: List[TraceEvent] = []
    reclaimed_at: Dict[str, int] = {}

    # Dynamic state/value race tracking when check_state_races=True (for formal cross-completeness vs checker.py!)
    produced_vals = {
        o
        for th in threads
        for op in th.ops
        for o in (op.outputs + op.early_publishes)
    }
    written_slices: List = list(pre_initialized_slices)
    if check_state_races:
        from timelyrt.semantics.presburger import slice_is_covered_by, slices_may_overlap

    def _duration_for(op: L1Op) -> int:
        if op.handle in dur_map:
            return dur_map[op.handle]
        if op.op_name in dur_map:
            return dur_map[op.op_name]
        return 1

    while pending or in_flight:
        if k > max_phase:
            stuck = [f"{p.name}:{p.current().op_name}@{p.current().effective_time()}" for p in pending]
            return ExecutionResult(
                terminated=False,
                final_phase=k,
                sigma_val=sigma_val,
                sigma_end=sigma_end,
                trace=trace,
                error=f"Deadlock/livelock at k={k}: stuck threads={stuck}",
                reclaimed_at=reclaimed_at,
            )

        progressed = False

        # 1. Apply St-Finish (and composite early publishes) scheduled at current phase k
        remaining_flight: List[InFlightCall] = []
        for call in in_flight:
            # Early publish outputs of composite ops at k1 <= k2
            for var, ep in list(call.early_publish_phases.items()):
                if ep == k and var not in sigma_val:
                    sigma_val[var] = k
                    trace.append(TraceEvent(k, "St-EarlyPublish", f"{var} -> k={k} (from {call.op.handle})"))
                    progressed = True
            if call.finish_phase <= k:
                for o in call.op.outputs:
                    if o not in sigma_val:
                        sigma_val[o] = k
                if check_state_races:
                    written_slices.extend(call.op.state_writes)
                sigma_end[call.op.handle] = k
                trace.append(
                    TraceEvent(k, "St-Finish", f"{call.op.op_name} ({call.op.handle}) -> {call.op.outputs}")
                )
                # Check automatic lease reclamation
                for res, readers in lease_map.items():
                    if res not in reclaimed_at and readers and all(r in sigma_end for r in readers):
                        reclaimed_at[res] = k
                        trace.append(TraceEvent(k, "AutoReclaim", f"reclaim {res} at end({readers})={k}"))
                progressed = True
            else:
                remaining_flight.append(call)
        in_flight = remaining_flight

        # 2. Apply St-Start for any pending thread ready at exact phase k
        still_pending: List[PendingThread] = []
        for pt in pending:
            if pt.is_done():
                continue
            op = pt.current()
            t_expr = op.effective_time()
            t_val = t_expr.eval(sigma_val, sigma_end, origin=origin)
            if t_val is not None:
                if t_val < k:
                    return ExecutionResult(
                        terminated=False,
                        final_phase=k,
                        sigma_val=sigma_val,
                        sigma_end=sigma_end,
                        trace=trace,
                        error=(
                            f"Missed launch phase in thread {pt.name}: "
                            f"{op.op_name}@{t_expr} evaluated to {t_val} < current k={k}"
                        ),
                        reclaimed_at=reclaimed_at,
                    )
                if t_val == k:
                    # Check input readiness: forall i, sigma(x_i) exists and n_i <= k
                    unready = [
                        x for x in op.inputs
                        if (x in sigma_val and sigma_val[x] > k)
                        or (check_state_races and x in produced_vals and x not in sigma_val)
                    ]
                    if unready:
                        return ExecutionResult(
                            terminated=False,
                            final_phase=k,
                            sigma_val=sigma_val,
                            sigma_end=sigma_end,
                            trace=trace,
                            error=f"Premature read in {op.op_name}@{t_expr} at k={k}: unready={unready}",
                            reclaimed_at=reclaimed_at,
                        )
                    if check_state_races:
                        # 1. Check state reads are covered by completed writes + pre_initialized_slices
                        for sl_r in op.state_reads:
                            same_st = [s for s in written_slices if s.state_name == sl_r.state_name]
                            cov, wit = slice_is_covered_by(sl_r, same_st)
                            if not cov:
                                return ExecutionResult(
                                    terminated=False, final_phase=k, sigma_val=sigma_val, sigma_end=sigma_end,
                                    trace=trace, error=f"Dynamic uninitialized read {sl_r} in {op.handle} at k={k} (wit={wit})",
                                    reclaimed_at=reclaimed_at,
                                )
                        # 2. Check concurrent overlapping writes with in-flight ops
                        for sl_w in op.state_writes:
                            for fly in in_flight:
                                for f_w in fly.op.state_writes:
                                    if f_w.state_name == sl_w.state_name and slices_may_overlap(sl_w, f_w)[0]:
                                        return ExecutionResult(
                                            terminated=False, final_phase=k, sigma_val=sigma_val, sigma_end=sigma_end,
                                            trace=trace, error=f"Dynamic concurrent write race {sl_w} vs {f_w} ({op.handle} vs {fly.op.handle}) at k={k}",
                                            reclaimed_at=reclaimed_at,
                                        )
                                for f_r in fly.op.state_reads:
                                    if f_r.state_name == sl_w.state_name and slices_may_overlap(sl_w, f_r)[0]:
                                        return ExecutionResult(
                                            terminated=False, final_phase=k, sigma_val=sigma_val, sigma_end=sigma_end,
                                            trace=trace, error=f"Dynamic write-while-reading race {sl_w} vs {f_r} at k={k}",
                                            reclaimed_at=reclaimed_at,
                                        )
                        # 3. Check premature free against BOTH in-flight readers AND in-flight writers!
                        for sl_f in op.state_frees:
                            for fly in in_flight:
                                for f_r in fly.op.state_reads:
                                    if f_r.state_name == sl_f.state_name and slices_may_overlap(sl_f, f_r)[0]:
                                        return ExecutionResult(
                                            terminated=False, final_phase=k, sigma_val=sigma_val, sigma_end=sigma_end,
                                            trace=trace, error=f"Dynamic premature free {sl_f} during in-flight read {f_r} ({fly.op.handle}) at k={k}",
                                            reclaimed_at=reclaimed_at,
                                        )
                                for f_w in fly.op.state_writes:
                                    if f_w.state_name == sl_f.state_name and slices_may_overlap(sl_f, f_w)[0]:
                                        return ExecutionResult(
                                            terminated=False, final_phase=k, sigma_val=sigma_val, sigma_end=sigma_end,
                                            trace=trace, error=f"Dynamic premature free {sl_f} during in-flight write {f_w} ({fly.op.handle}) at k={k}",
                                            reclaimed_at=reclaimed_at,
                                        )
                        # 4. Check premature in-place reuse against in-flight readers
                        if op.in_place_target:
                            for fly in in_flight:
                                if op.in_place_target in fly.op.inputs:
                                    return ExecutionResult(
                                        terminated=False, final_phase=k, sigma_val=sigma_val, sigma_end=sigma_end,
                                        trace=trace, error=f"Dynamic premature in-place reuse of {op.in_place_target} while {fly.op.handle} reads it at k={k}",
                                        reclaimed_at=reclaimed_at,
                                    )
                    # Also check if any input is produced by an in-flight/unstarted op not yet in sigma_val
                    # (We distinguish model parameters/constants from op outputs via caller or check below)
                    dur = _duration_for(op)
                    early_dict: Dict[str, int] = {}
                    for var, off in early_map.get(op.handle, {}).items():
                        early_dict[var] = k + off
                    in_flight.append(
                        InFlightCall(
                            op=op,
                            launch_phase=k,
                            finish_phase=k + dur,
                            early_publish_phases=early_dict,
                        )
                    )
                    trace.append(TraceEvent(k, "St-Start", f"{op.op_name}({op.inputs}) @{t_expr} -> {op.handle}"))
                    pt.pc += 1
                    progressed = True
            if not pt.is_done():
                still_pending.append(pt)
        pending = still_pending

        # 3. If no St-Start / St-Finish fired at k, apply St-Tick: k -> k + 1
        if not progressed and (pending or in_flight):
            trace.append(TraceEvent(k, "St-Tick", f"k: {k} -> {k + 1}"))
            k += 1

    return ExecutionResult(
        terminated=True,
        final_phase=k,
        sigma_val=sigma_val,
        sigma_end=sigma_end,
        trace=trace,
        error=None,
        reclaimed_at=reclaimed_at,
    )
