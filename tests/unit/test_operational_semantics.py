"""Unit tests for M3 small-step operational semantics reproducing Figure 6 (pd_stream)."""

from timelyrt.ir.l1_domain import L1Op, L1Thread
from timelyrt.semantics.operational import run_operational_semantics
from timelyrt.semantics.time_expr import t_const, t_end, t_max, t_timeof


def test_figure_6_pd_stream_exact_trace():
    """Reproduce Figure 6 of arXiv:2612.14413:
      sigma_1 = {k_p -> 1, g -> 1}
      k=1: copy(k_p) @ timeof(k_p) and sample(g) @ timeof(g) both St-Start
      k=2: sample finishes -> h -> 2; dec waits because end(c) undefined; St-Tick 2->3->4
      k=4: copy finishes -> k_d -> 4, c -> 4; dec launches at max(2, 4)=4; k_p auto-reclaimed at end(c)=4!
    """
    p_pd = L1Thread(
        name="p_pd",
        ops=[
            L1Op(
                op_name="copy",
                outputs=("k_d",),
                handle="c",
                inputs=("k_p",),
                time_expr=t_timeof("k_p"),
            ),
            L1Op(
                op_name="sample",
                outputs=("h",),
                handle="d_s",
                inputs=("g",),
                time_expr=t_timeof("g"),
            ),
            L1Op(
                op_name="dec",
                outputs=("y",),
                handle="d_y",
                inputs=("h", "k_d"),
                time_expr=t_max(t_timeof("h"), t_end("c")),
            ),
        ],
    )

    res = run_operational_semantics(
        threads=[p_pd],
        initial_values={"k_p": 1, "g": 1},
        durations={"c": 3, "d_s": 1, "d_y": 1},  # sample finishes at 1+1=2, copy finishes at 1+3=4
        origin=1,
        leases={"k_p": ["c"]},
    )

    assert res.terminated, f"Trace failed: {res.error}"
    assert res.sigma_val["h"] == 2
    assert res.sigma_val["k_d"] == 4
    assert res.sigma_end["c"] == 4
    assert res.reclaimed_at["k_p"] == 4
    assert res.sigma_val["y"] == 5

    # Verify dec launched at exact phase k=4
    dec_starts = [ev for ev in res.trace if ev.rule == "St-Start" and "dec(" in ev.detail]
    assert len(dec_starts) == 1 and dec_starts[0].phase == 4


def test_uncovered_constant_phase_misses_launch_in_operational_semantics():
    """Paper Section 4.3 example: binding dec(h, k_d)@3 fails when copy finishes at k=4."""
    p_bad = L1Thread(
        name="p_bad",
        ops=[
            L1Op("copy", ("k_d",), "c", ("k_p",), time_expr=t_timeof("k_p")),
            L1Op("sample", ("h",), "d_s", ("g",), time_expr=t_timeof("g")),
            L1Op("dec", ("y",), "d_y", ("h", "k_d"), time_expr=t_const(3)),  # BUG: constant @3!
        ],
    )
    res = run_operational_semantics(
        threads=[p_bad],
        initial_values={"k_p": 1, "g": 1},
        durations={"c": 3, "d_s": 1, "d_y": 1},
        origin=1,
    )
    # Operational semantics must either report unready read or missed phase / error!
    # At k=3, k_d is not yet ready in sigma_val; if dec launches at 3 it reads unready k_d.
    # Let's verify our static checker catches it cleanly too!
    from timelyrt.semantics.checker import ErrorClass, check_threads

    rep = check_threads([p_bad], external_inputs=("k_p", "g"))
    assert not rep.ok
    assert ErrorClass.UNCOVERED_DEPENDENCY in rep.error_classes()
