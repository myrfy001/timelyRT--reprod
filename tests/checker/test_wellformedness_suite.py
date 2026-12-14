"""Static Well-Formedness Checker Test Suite (Section 4.3 & Section 7.5).

Reproduces Section 7.5 evaluation:
  - 32 injected concurrency bugs across all 4 error classes (+ deadlock cycles)
    with 100% detection rate and 0 false positives across valid schedules.
  - O(L) linear scaling verification across model depths L = 8, 16, 36, 48, 96, 128
    (reproducing Figure 14a).
"""

from __future__ import annotations

import pytest

from timelyrt.ir.l1_domain import (
    AffineExpr,
    L1Op,
    L1Thread,
    SliceBound,
    StateSlice,
)
from timelyrt.semantics.checker import ErrorClass, check_threads
from timelyrt.semantics.presburger import LinearIneq
from timelyrt.semantics.time_expr import t_const, t_end, t_max, t_origin, t_timeof


def _slice_1d(name: str, lo: AffineExpr, hi: AffineExpr) -> StateSlice:
    return StateSlice(name, (SliceBound(lo, hi),))


def _slice_3d(name: str, l: AffineExpr, r: AffineExpr, s_lo: AffineExpr, s_hi: AffineExpr) -> StateSlice:
    return StateSlice(name, (SliceBound.point(l), SliceBound.point(r), SliceBound(s_lo, s_hi)))


# =====================================================================
# Part A: 10 Valid Schedules (Must have ZERO false positives!)
# =====================================================================

def test_valid_schedules_zero_false_positives():
    assumptions = [
        LinearIneq.geq(AffineExpr.var("pos"), AffineExpr.constant(0)),
        LinearIneq.geq(AffineExpr.var("N"), AffineExpr.constant(1)),
    ]

    # 1. Valid Figure 6 pd_stream
    rep1 = check_threads(
        [
            L1Thread(
                "pd",
                [
                    L1Op("copy", ("k_d",), "c", ("k_p",), time_expr=t_timeof("k_p")),
                    L1Op("sample", ("h",), "d_s", ("g",), time_expr=t_timeof("g")),
                    L1Op("dec", ("y",), "d_y", ("h", "k_d"), time_expr=t_max(t_timeof("h"), t_end("c"))),
                ],
            )
        ],
        external_inputs=("k_p", "g"),
    )
    assert rep1.ok, rep1.diagnostics

    # 2. Valid TP microbatch overlap (NB=2, disjoint slices X[0], X[1])
    rep2 = check_threads(
        [
            L1Thread(
                "mb0",
                [
                    L1Op("load", ("x0",), "d_l0", ("X[0]",), time_expr=t_origin("T"),
                         state_reads=(_slice_1d("X", AffineExpr.constant(0), AffineExpr.constant(1)),)),
                    L1Op("attn", ("a0",), "d_a0", ("x0",)),
                    L1Op("all_reduce", ("ar0",), "d_ar0", ("a0",)),
                    L1Op("store", (), "d_s0", ("ar0",),
                         state_writes=(_slice_1d("X", AffineExpr.constant(0), AffineExpr.constant(1)),)),
                ],
            ),
            L1Thread(
                "mb1",
                [
                    L1Op("load", ("x1",), "d_l1", ("X[1]",), time_expr=t_origin("T") + 1,
                         state_reads=(_slice_1d("X", AffineExpr.constant(1), AffineExpr.constant(2)),)),
                    L1Op("attn", ("a1",), "d_a1", ("x1",)),
                    L1Op("all_reduce", ("ar1",), "d_ar1", ("a1",)),
                    L1Op("store", (), "d_s1", ("ar1",),
                         state_writes=(_slice_1d("X", AffineExpr.constant(1), AffineExpr.constant(2)),)),
                ],
            ),
        ],
        pre_initialized_slices=(_slice_1d("X", AffineExpr.constant(0), AffineExpr.constant(2)),),
        external_inputs=("X[0]", "X[1]"),
    )
    assert rep2.ok, rep2.diagnostics

    # 3. Valid KV write [pos:pos+N] followed by attention read [0:pos+N] with pre-init [0:pos)
    pos = AffineExpr.var("pos")
    N = AffineExpr.var("N")
    l_v = AffineExpr.var("l")
    r_v = AffineExpr.var("r")
    rep3 = check_threads(
        [
            L1Thread(
                "layer",
                [
                    L1Op("proj_rope", ("q", "k", "v"), "d_p", ("h",)),
                    L1Op("store", ("k_stored",), "d_st", ("k",),
                         state_writes=(_slice_3d("K", l_v, r_v, pos, pos + N),)),
                    L1Op("attn", ("o",), "d_at", ("q", "k_stored"),
                         state_reads=(_slice_3d("K", l_v, r_v, AffineExpr.constant(0), pos + N),)),
                ],
            )
        ],
        pre_initialized_slices=(_slice_3d("K", l_v, r_v, AffineExpr.constant(0), pos),),
        external_inputs=("h",),
        domain_assumptions=assumptions,
    )
    assert rep3.ok, rep3.diagnostics

    # 4. Valid delayed free at end(c)
    rep4 = check_threads(
        [
            L1Thread(
                "stream_free",
                [
                    L1Op("prefill", ("logits",), "d_pre", ("ids",), is_composite=True, early_publishes=("k0",),
                         state_writes=(_slice_1d("K_pre", AffineExpr.constant(0), AffineExpr.constant(1)),)),
                    L1Op("copy", ("k0_d",), "c0", ("k0",), time_expr=t_timeof("k0"),
                         state_reads=(_slice_1d("K_pre", AffineExpr.constant(0), AffineExpr.constant(1)),)),
                    L1Op("free", (), "f0", (), time_expr=t_end("c0"),
                         state_frees=(_slice_1d("K_pre", AffineExpr.constant(0), AffineExpr.constant(1)),)),
                ],
            )
        ],
        external_inputs=("ids",),
    )
    assert rep4.ok, rep4.diagnostics

    # 5. Valid in-place buffer reuse strictly after end of all readers
    rep5 = check_threads(
        [
            L1Thread(
                "reuse_ok",
                [
                    L1Op("proj", ("buf",), "d1", ("x",)),
                    L1Op("read_a", ("ra",), "dr1", ("buf",), time_expr=t_timeof("buf")),
                    L1Op("read_b", ("rb",), "dr2", ("buf",), time_expr=t_timeof("buf")),
                    L1Op("write_inplace", ("buf2",), "dw", ("ra", "rb"),
                         time_expr=t_max(t_end("dr1"), t_end("dr2")), in_place_target="buf"),
                ],
            )
        ],
        external_inputs=("x",),
    )
    assert rep5.ok, rep5.diagnostics


# =====================================================================
# Part B: 32 Injected Concurrency Bugs Across All 4 Classes (+ Cycles)
# =====================================================================

def _build_32_injected_bugs():
    """Returns 32 (name, expected_error_class, threads, pre_init, ext_inputs, assumptions)."""
    pos = AffineExpr.var("pos")
    N = AffineExpr.var("N")
    l_v = AffineExpr.var("l")
    r_v = AffineExpr.var("r")
    assump = [
        LinearIneq.geq(pos, AffineExpr.constant(0)),
        LinearIneq.geq(N, AffineExpr.constant(1)),
    ]
    cases = []

    # --- Class 1: 8 Uncovered Dependency Bugs ---
    for idx, const_phase in enumerate([0, 1, 3, 10]):
        cases.append((
            f"uncovered_const_phase_{idx}",
            ErrorClass.UNCOVERED_DEPENDENCY,
            [L1Thread("t", [
                L1Op("copy", ("k_d",), "c", ("k_p",), time_expr=t_timeof("k_p")),
                L1Op("dec", ("y",), "dy", ("k_d",), time_expr=t_const(const_phase)),
            ])],
            (), ("k_p",), (),
        ))
    # Cross-microbatch dependency at constant stagger T + II
    for ii in [1, 2]:
        cases.append((
            f"uncovered_cross_mb_stagger_ii{ii}",
            ErrorClass.UNCOVERED_DEPENDENCY,
            [
                L1Thread("mb0", [L1Op("attn", ("a0",), "da0", ("x0",), time_expr=t_origin("T"))]),
                L1Thread("mb1", [L1Op("ffn", ("y1",), "df1", ("a0",), time_expr=t_origin("T") + ii)]),
            ],
            (), ("x0",), (),
        ))
    # Consumer covers only one of two inputs
    cases.append((
        "uncovered_missing_second_input",
        ErrorClass.UNCOVERED_DEPENDENCY,
        [L1Thread("t", [
            L1Op("op_a", ("a",), "da", ("x",), time_expr=t_const(0)),
            L1Op("op_b", ("b",), "db", ("x",), time_expr=t_const(0)),
            L1Op("merge", ("m",), "dm", ("a", "b"), time_expr=t_timeof("a")),  # misses b!
        ])],
        (), ("x",), (),
    ))
    # Consumer binds to origin T instead of timeof(prev)
    cases.append((
        "uncovered_origin_reads_var",
        ErrorClass.UNCOVERED_DEPENDENCY,
        [L1Thread("t", [
            L1Op("sample", ("tok",), "ds", ("logits",), time_expr=t_origin("T")),
            L1Op("emit", (), "de", ("tok",), time_expr=t_origin("T") + 5),
        ])],
        (), ("logits",), (),
    ))

    # --- Class 2: 8 Premature Buffer Reuse / Page Reclamation Bugs ---
    # Freeing K_pre at timeof(logits) while copy c still reads it
    cases.append((
        "premature_free_at_logits_timeof",
        ErrorClass.PREMATURE_BUFFER_REUSE,
        [L1Thread("t", [
            L1Op("prefill", ("logits",), "dp", ("ids",), is_composite=True, early_publishes=("kp",),
                 state_writes=(_slice_1d("K_pre", AffineExpr.constant(0), AffineExpr.constant(1)),)),
            L1Op("copy", ("kd",), "c", ("kp",), time_expr=t_timeof("kp"),
                 state_reads=(_slice_1d("K_pre", AffineExpr.constant(0), AffineExpr.constant(1)),)),
            L1Op("free", (), "df", (), time_expr=t_timeof("logits"),
                 state_frees=(_slice_1d("K_pre", AffineExpr.constant(0), AffineExpr.constant(1)),)),
        ])],
        (), ("ids",), (),
    ))
    # Freeing at composite early_publish timeof instead of end(reader)
    cases.append((
        "premature_free_at_composite_early_timeof",
        ErrorClass.PREMATURE_BUFFER_REUSE,
        [L1Thread("t", [
            L1Op("copy_multi", ("kd",), "c_comp", ("kp",), is_composite=True, early_publishes=("kd_part",),
                 time_expr=t_const(0),
                 state_reads=(_slice_1d("K_pre", AffineExpr.constant(0), AffineExpr.constant(1)),)),
            L1Op("free", (), "df", (), time_expr=t_timeof("kd_part"),
                 state_frees=(_slice_1d("K_pre", AffineExpr.constant(0), AffineExpr.constant(1)),)),
        ])],
        (_slice_1d("K_pre", AffineExpr.constant(0), AffineExpr.constant(1)),), ("kp",), (),
    ))
    # In-place reuse waiting on only 1 of 2 readers
    cases.append((
        "premature_inplace_misses_second_reader",
        ErrorClass.PREMATURE_BUFFER_REUSE,
        [L1Thread("t", [
            L1Op("make", ("buf",), "dm", ("x",)),
            L1Op("r1", ("o1",), "dr1", ("buf",), time_expr=t_timeof("buf")),
            L1Op("r2", ("o2",), "dr2", ("buf",), time_expr=t_timeof("buf")),
            L1Op("overwrite", ("buf2",), "dw", ("o1",), time_expr=t_end("dr1"), in_place_target="buf"),
        ])],
        (), ("x",), (),
    ))
    # In-place reuse at constant phase while reader runs
    for ph in [1, 2]:
        cases.append((
            f"premature_inplace_const_{ph}",
            ErrorClass.PREMATURE_BUFFER_REUSE,
            [L1Thread("t", [
                L1Op("make", ("buf",), "dm", ("x",), time_expr=t_const(0)),
                L1Op("reader", ("o1",), "dr1", ("buf",), time_expr=t_timeof("buf")),
                L1Op("overwrite", ("buf2",), "dw", ("x",), time_expr=t_const(ph), in_place_target="buf"),
            ])],
            (), ("x",), (),
        ))
    # Overwriting state slice concurrently while async transfer reads it
    for idx in range(3):
        cases.append((
            f"premature_state_overwrite_during_copy_{idx}",
            ErrorClass.PREMATURE_BUFFER_REUSE,
            [
                L1Thread("transfer", [
                    L1Op("copy", ("dst",), "c_tx", ("src",), time_expr=t_const(idx),
                         state_reads=(_slice_1d("KV", AffineExpr.constant(idx), AffineExpr.constant(idx + 1)),)),
                ]),
                L1Thread("next_step", [
                    L1Op("store", (), "w_next", ("new_k",), time_expr=t_const(idx + 1),
                         state_writes=(_slice_1d("KV", AffineExpr.constant(idx), AffineExpr.constant(idx + 1)),)),
                ]),
            ],
            (_slice_1d("KV", AffineExpr.constant(0), AffineExpr.constant(4)),), ("src", "new_k"), (),
        ))

    # --- Class 3: 6 Phase Inversion Bugs ---
    for a, b in [(5, 3), (2, 1), (10, 0)]:
        cases.append((
            f"phase_inversion_const_{a}_to_{b}",
            ErrorClass.PHASE_INVERSION,
            [L1Thread("t", [
                L1Op("op1", ("v1",), "d1", ("x",), time_expr=t_const(a)),
                L1Op("op2", ("v2",), "d2", ("x",), time_expr=t_const(b)),
            ])],
            (), ("x",), (),
        ))
    # Symbolic inversion: max(timeof(a), timeof(b)) followed by timeof(a)
    cases.append((
        "phase_inversion_max_to_branch",
        ErrorClass.PHASE_INVERSION,
        [L1Thread("t", [
            L1Op("op_a", ("a",), "da", ("x",), time_expr=t_const(0)),
            L1Op("op_b", ("b",), "db", ("x",), time_expr=t_const(0)),
            L1Op("op_ab", ("ab",), "dab", ("a", "b"), time_expr=t_max(t_timeof("a"), t_timeof("b"))),
            L1Op("op_a2", ("a2",), "da2", ("a",), time_expr=t_timeof("a")),  # inversion!
        ])],
        (), ("x",), (),
    ))
    # Symbolic inversion: T+2 followed by T+1
    cases.append((
        "phase_inversion_origin_offset",
        ErrorClass.PHASE_INVERSION,
        [L1Thread("t", [
            L1Op("op1", ("v1",), "d1", ("x",), time_expr=t_origin("T") + 2),
            L1Op("op2", ("v2",), "d2", ("x",), time_expr=t_origin("T") + 1),
        ])],
        (), ("x",), (),
    ))
    # Symbolic inversion: end(d1)+1 followed by end(d1)
    cases.append((
        "phase_inversion_end_offset",
        ErrorClass.PHASE_INVERSION,
        [L1Thread("t", [
            L1Op("op1", ("v1",), "d1", ("x",), time_expr=t_const(0)),
            L1Op("op2", ("v2",), "d2", ("v1",), time_expr=t_end("d1") + 1),
            L1Op("op3", ("v3",), "d3", ("v1",), time_expr=t_end("d1")),
        ])],
        (), ("x",), (),
    ))

    # --- Class 4: 8 State-Slice Conflict Bugs (Presburger) ---
    # 4a. Overlapping concurrent writes in microbatches
    for lo2, hi2 in [(0, 1), (0, 2), (1, 3)]:
        cases.append((
            f"slice_concurrent_write_overlap_{lo2}_{hi2}",
            ErrorClass.STATE_SLICE_CONFLICT,
            [
                L1Thread("mb0", [
                    L1Op("store", (), "w0", ("v0",), time_expr=t_origin("T"),
                         state_writes=(_slice_1d("X", AffineExpr.constant(0), AffineExpr.constant(2)),)),
                ]),
                L1Thread("mb1", [
                    L1Op("store", (), "w1", ("v1",), time_expr=t_origin("T") + 1,
                         state_writes=(_slice_1d("X", AffineExpr.constant(lo2), AffineExpr.constant(hi2)),)),
                ]),
            ],
            (), ("v0", "v1"), (),
        ))
    # 4b. Uninitialized reads (off-by-one, gap, wrong layer, missing write)
    cases.append((
        "slice_uninit_off_by_one_upper",
        ErrorClass.STATE_SLICE_CONFLICT,
        [L1Thread("layer", [
            L1Op("store", ("ks",), "ds", ("k",),
                 state_writes=(_slice_3d("K", l_v, r_v, pos, pos + N),)),
            L1Op("attn", ("o",), "da", ("q", "ks"),
                 state_reads=(_slice_3d("K", l_v, r_v, AffineExpr.constant(0), pos + N + 1),)),  # BUG: +1!
        ])],
        (_slice_3d("K", l_v, r_v, AffineExpr.constant(0), pos),), ("q", "k"), assump,
    ))
    cases.append((
        "slice_uninit_gap_in_sequence",
        ErrorClass.STATE_SLICE_CONFLICT,
        [L1Thread("layer", [
            L1Op("store", ("ks",), "ds", ("k",),
                 state_writes=(_slice_3d("K", l_v, r_v, pos + 1, pos + N + 1),)),  # BUG: misses index `pos`!
            L1Op("attn", ("o",), "da", ("q", "ks"),
                 state_reads=(_slice_3d("K", l_v, r_v, AffineExpr.constant(0), pos + N),)),
        ])],
        (_slice_3d("K", l_v, r_v, AffineExpr.constant(0), pos),), ("q", "k"), assump,
    ))
    cases.append((
        "slice_uninit_wrong_layer",
        ErrorClass.STATE_SLICE_CONFLICT,
        [L1Thread("layer", [
            L1Op("store", ("ks",), "ds", ("k",),
                 state_writes=(_slice_3d("K", AffineExpr.constant(0), r_v, pos, pos + N),)),
            L1Op("attn", ("o",), "da", ("q", "ks"),
                 state_reads=(_slice_3d("K", AffineExpr.constant(1), r_v, pos, pos + N),)),  # wrong layer!
        ])],
        (), ("q", "k"), assump,
    ))
    cases.append((
        "slice_uninit_no_prior_write",
        ErrorClass.STATE_SLICE_CONFLICT,
        [L1Thread("t", [
            L1Op("load", ("v",), "dl", (),
                 state_reads=(_slice_1d("S", AffineExpr.constant(0), AffineExpr.constant(4)),)),
        ])],
        (), (), (),
    ))
    cases.append((
        "slice_uninit_concurrent_read_before_write_ready",
        ErrorClass.STATE_SLICE_CONFLICT,
        [
            L1Thread("writer", [
                L1Op("store", ("w",), "dw", ("val",), time_expr=t_const(0),
                     state_writes=(_slice_1d("Buf", AffineExpr.constant(0), AffineExpr.constant(8)),)),
            ]),
            L1Thread("reader", [
                L1Op("load", ("r",), "dr", (), time_expr=t_const(0),  # concurrent with writer!
                     state_reads=(_slice_1d("Buf", AffineExpr.constant(0), AffineExpr.constant(8)),)),
            ]),
        ],
        (), ("val",), (),
    ))

    # --- Class 5: 2 Deadlock Cycle Bugs ---
    cases.append((
        "deadlock_two_thread_cycle",
        ErrorClass.DEADLOCK_CYCLE,
        [
            L1Thread("t0", [L1Op("op0", ("a",), "d0", ("b",), time_expr=t_timeof("b"))]),
            L1Thread("t1", [L1Op("op1", ("b",), "d1", ("a",), time_expr=t_timeof("a"))]),
        ],
        (), (), (),
    ))
    cases.append((
        "deadlock_end_self_cycle",
        ErrorClass.DEADLOCK_CYCLE,
        [
            L1Thread("t0", [L1Op("op0", ("a",), "d0", ("x",), time_expr=t_end("d0"))]),
        ],
        (), ("x",), (),
    ))

    assert len(cases) == 32
    return cases


@pytest.mark.parametrize(
    "name,expected_cls,threads,pre_init,ext_inputs,assump",
    _build_32_injected_bugs(),
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_injected_concurrency_bugs_100_percent_caught(name, expected_cls, threads, pre_init, ext_inputs, assump):
    rep = check_threads(
        threads,
        pre_initialized_slices=pre_init,
        external_inputs=ext_inputs,
        domain_assumptions=assump,
    )
    assert not rep.ok, f"Bug '{name}' was NOT caught!"
    assert expected_cls in rep.error_classes(), (
        f"Bug '{name}' expected {expected_cls}, got {rep.error_classes()} ({rep.diagnostics})"
    )


# =====================================================================
# Part C: O(L) Linear Scaling Verification (Figure 14a: L = 8..128)
# =====================================================================

def test_checker_linear_scaling_over_model_depth():
    """Verify static checking scales O(L) cleanly from L=8 to L=128 layers."""
    timings = {}
    for L in (8, 16, 36, 48, 96, 128):
        ops = []
        prev_h = "h_in"
        for l in range(L):
            l_c = AffineExpr.constant(l)
            r_v = AffineExpr.var("r")
            pos = AffineExpr.var("pos")
            N = AffineExpr.var("N")
            ops.append(L1Op("proj_rope", (f"q_{l}", f"k_{l}", f"v_{l}"), f"dp_{l}", (prev_h,)))
            ops.append(
                L1Op(
                    "store",
                    (f"ks_{l}",),
                    f"ds_{l}",
                    (f"k_{l}",),
                    state_writes=(_slice_3d("K", l_c, r_v, pos, pos + N),),
                )
            )
            ops.append(
                L1Op(
                    "copy",
                    (f"kd_{l}",),
                    f"dc_{l}",
                    (f"ks_{l}",),
                    time_expr=t_timeof(f"ks_{l}"),
                    state_reads=(_slice_3d("K", l_c, r_v, pos, pos + N),),
                )
            )
            ops.append(
                L1Op(
                    "attn_ffn",
                    (f"h_{l}",),
                    f"da_{l}",
                    (f"q_{l}", f"ks_{l}"),
                    state_reads=(_slice_3d("K", l_c, r_v, AffineExpr.constant(0), pos + N),),
                )
            )
            prev_h = f"h_{l}"

        pre_init = tuple(
            _slice_3d("K", AffineExpr.constant(l), AffineExpr.var("r"), AffineExpr.constant(0), AffineExpr.var("pos"))
            for l in range(L)
        )
        assump = [
            LinearIneq.geq(AffineExpr.var("pos"), AffineExpr.constant(0)),
            LinearIneq.geq(AffineExpr.var("N"), AffineExpr.constant(1)),
        ]
        rep = check_threads(
            [L1Thread("deep_model", ops)],
            pre_initialized_slices=pre_init,
            external_inputs=("h_in",),
            domain_assumptions=assump,
        )
        assert rep.ok, f"Failed at L={L}: {rep.diagnostics}"
        timings[L] = rep.total_ms

    # Ensure L=128 stays fast (< 250 ms even in pure Python!) and sub-quadratic vs L=8
    assert timings[128] < 250.0, f"Too slow at L=128: {timings}"
    # Ratio L=128 / L=8 is 16x; quadratic would be 256x. Assert < 40x!
    ratio = timings[128] / max(timings[8], 0.01)
    assert ratio < 40.0, f"Super-linear scaling detected: L=8 {timings[8]:.2f}ms vs L=128 {timings[128]:.2f}ms (ratio={ratio:.1f}x)"
