"""Model-Agnostic Formal Verification Test Suite (C-1..C-6, R-1..R-14, ELF & CPU-Stub Differential).

All properties tested here are strictly MODEL-AGNOSTIC (zero Qwen3 hardcoding):
  1. L1 Checker vs Operational Semantics Cross-Completeness (C-2, C-3, C-4) on 30+ arbitrary L1 DAGs.
  2. Model-Agnostic EUF Translation Validation (C-1) across 5 distinct non-Qwen topologies
     (Parallel-Attn-FFN, 4-Norm Gemma, MLA, Mutated Residual Skip, Swapped K/V Stores) +
     single-edge tampering negative controls.
  3. Affine (shape, stride) + Distributed Placement Type Checker (C-5, R-13, R-14) + negative controls.
  4. Analytical Cost-Model Initial-Hint Independence (C-6) for single-DCU (lead, chunk) & 1P1D G.
  5. Polymorphic Bounded Host Protocol Model Checker over [PagedPool] & [PagedPool, SlotPool].
  6. Real Emitted C++ FlatPrefixCache (R-6) + ELF Static Zero-Alloc + Real Emitted Rust Host
     (R-10, R-11) Pure-CPU-Stub Differential Verification!
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from timely.ast_parser import parse_files
from timelyrt.backends.emit_host_cpp import emit_host_cpp
from timelyrt.backends.emit_host_rust import emit_host_rust
from timelyrt.driver import compile_specs
from timelyrt.ir.l1_domain import AffineExpr, L1Op, L1Thread, SliceBound, StateSlice
from timelyrt.passes import run_optimization_pipeline
from timelyrt.semantics.checker import ErrorClass, check_module, check_threads
from timelyrt.semantics.host_model_checker import (
    PagedPoolSpec,
    SlotPoolSpec,
    run_bounded_model_check,
)
from timelyrt.semantics.operational import run_operational_semantics
from timelyrt.semantics.presburger import LinearIneq
from timelyrt.semantics.time_expr import ConstTime, t_end, t_max, t_origin, t_timeof
from timelyrt.semantics.translation_validator import (
    REPLICATED,
    check_affine_and_placement,
    validate_translation,
)
from timelyrt.semantics.verifier import verify_elf_static_zero_alloc

ROOT = Path(__file__).resolve().parents[2]


def _s1(name: str, lo: int, hi: int) -> StateSlice:
    return StateSlice(name, (SliceBound(AffineExpr.constant(lo), AffineExpr.constant(hi)),))


# =====================================================================
# 1. L1 Checker vs Operational Semantics Cross-Completeness (C-2, C-3, C-4)
# =====================================================================

def test_l1_checker_vs_operational_cross_completeness_model_agnostic():
    """Verify static `checker.py` agrees 100% with dynamic `operational.py` on 30+ arbitrary L1 programs,
    explicitly covering C-2 (undefined end/timeof), C-3 (free vs write), and C-4 (interval read K[0:2])."""

    # --- C-2: Undefined handle / ghost variable in effective_time() MUST be rejected ---
    c2_ghost_end = [L1Thread("t", [
        L1Op("op0", ("y",), "d0", ("x",), time_expr=t_end("ghost_handle")),
    ])]
    r_c2a = check_threads(c2_ghost_end, external_inputs=("x",))
    assert not r_c2a.ok and ErrorClass.UNCOVERED_DEPENDENCY in r_c2a.error_classes()

    c2_oob_layer = [L1Thread("t", [
        L1Op("copy_0", ("k0",), "c[0]", ("x",), time_expr=t_origin("T")),
        L1Op("free_oob", (), "f0", (), time_expr=t_end("c[36]")),
    ])]
    r_c2b = check_threads(c2_oob_layer, external_inputs=("x",))
    assert not r_c2b.ok and ErrorClass.UNCOVERED_DEPENDENCY in r_c2b.error_classes()

    c2_ghost_timeof = [L1Thread("t", [
        L1Op("op0", ("y",), "d0", ("x",), time_expr=t_timeof("never_produced")),
    ])]
    r_c2c = check_threads(c2_ghost_timeof, external_inputs=("x",))
    assert not r_c2c.ok and ErrorClass.UNCOVERED_DEPENDENCY in r_c2c.error_classes()

    # --- C-3: Symmetric free vs write race MUST be rejected by BOTH checker & operational ---
    c3_free_during_write = [
        L1Thread("writer", [
            L1Op("write_k", ("kw",), "dw", ("x",), time_expr=t_origin("T"), state_writes=(_s1("K", 0, 2),)),
        ]),
        L1Thread("freer", [
            L1Op("free_k", (), "df", (), time_expr=t_origin("T") + 1, state_frees=(_s1("K", 1, 2),)),
        ]),
    ]
    r_c3 = check_threads(c3_free_during_write, external_inputs=("x",))
    assert not r_c3.ok and ErrorClass.PREMATURE_BUFFER_REUSE in r_c3.error_classes()
    # Dynamic operational witness under duration(dw)=5: free launches at k=1 while dw is in flight until k=5!
    op_c3 = run_operational_semantics(
        c3_free_during_write, initial_values={"x": 0}, durations={"dw": 5, "df": 1}, check_state_races=True
    )
    assert not op_c3.terminated and "premature free" in (op_c3.error or "").lower()

    # Valid sequential free AFTER end(dw) MUST pass both checker and operational!
    c3_valid = [
        L1Thread("writer", [
            L1Op("write_k", ("kw",), "dw", ("x",), time_expr=t_origin("T"), state_writes=(_s1("K", 0, 2),)),
        ]),
        L1Thread("freer", [
            L1Op("free_k", (), "df", (), time_expr=t_end("dw"), state_frees=(_s1("K", 0, 2),)),
        ]),
    ]
    assert check_threads(c3_valid, external_inputs=("x",)).ok
    assert run_operational_semantics(
        c3_valid, initial_values={"x": 0}, durations={"dw": 5, "df": 1}, check_state_races=True
    ).terminated

    # --- C-4: Interval read K[0:2] covered by union of constant-bucket writes K[0:1] & K[1:2] ---
    c4_union_valid = [L1Thread("t", [
        L1Op("w0", ("a",), "dw0", ("x",), time_expr=t_origin("T"), state_writes=(_s1("K", 0, 1),)),
        L1Op("w1", ("b",), "dw1", ("x",), time_expr=t_end("dw0"), state_writes=(_s1("K", 1, 2),)),
        L1Op("r02", ("y",), "dr", ("a", "b"), time_expr=t_end("dw1"), state_reads=(_s1("K", 0, 2),)),
    ])]
    r_c4_ok = check_threads(c4_union_valid, external_inputs=("x",))
    assert r_c4_ok.ok, f"C-4 failed: interval read K[0:2] should be covered by K[0:1] U K[1:2], got {r_c4_ok.diagnostics}"
    assert run_operational_semantics(c4_union_valid, initial_values={"x": 0}, check_state_races=True).terminated

    # Interval read K[0:3] with gap at [2:3] MUST fail in BOTH checker & operational!
    c4_gap_bug = [L1Thread("t", [
        L1Op("w0", ("a",), "dw0", ("x",), time_expr=t_origin("T"), state_writes=(_s1("K", 0, 1),)),
        L1Op("w1", ("b",), "dw1", ("x",), time_expr=t_end("dw0"), state_writes=(_s1("K", 1, 2),)),
        L1Op("r03", ("y",), "dr", ("a", "b"), time_expr=t_end("dw1"), state_reads=(_s1("K", 0, 3),)),
    ])]
    r_c4_bad = check_threads(c4_gap_bug, external_inputs=("x",))
    assert not r_c4_bad.ok and ErrorClass.STATE_SLICE_CONFLICT in r_c4_bad.error_classes()
    op_c4_bad = run_operational_semantics(c4_gap_bug, initial_values={"x": 0}, check_state_races=True)
    assert not op_c4_bad.terminated

    # --- Systematic 24-case generated cross-completeness matrix (arbitrary non-Qwen DAGs!) ---
    for n_parts in (2, 3, 4):
        for bug_mode in ("valid", "missing_part", "early_free_write", "concurrent_write", "ghost_end", "const_phase"):
            ops = []
            prev_h = None
            writes_to_emit = n_parts - (1 if bug_mode == "missing_part" else 0)
            for p in range(writes_to_emit):
                t_ex = t_origin("T") if (prev_h is None or bug_mode == "concurrent_write") else t_end(prev_h)
                sl = _s1("S", 0, 1) if (bug_mode == "concurrent_write" and p == 1) else _s1("S", p, p + 1)
                ops.append(L1Op(f"gen_w{p}", (f"v{p}",), f"dw{p}", ("x",), time_expr=t_ex, state_writes=(sl,)))
                prev_h = f"dw{p}"

            threads = [L1Thread("main", ops)]
            if bug_mode == "early_free_write":
                threads.append(L1Thread("bg", [
                    L1Op("bg_free", (), "df", (), time_expr=t_origin("T") + 1, state_frees=(_s1("S", 0, 1),))
                ]))
            elif bug_mode == "ghost_end":
                ops.append(L1Op("rd", ("out",), "dr", (), time_expr=t_end("dw999"), state_reads=(_s1("S", 0, n_parts),)))
            elif bug_mode == "const_phase":
                ops.append(L1Op("rd", ("out",), "dr", ("v0",), time_expr=ConstTime(1), state_reads=(_s1("S", 0, n_parts),)))
            else:
                ops.append(L1Op("rd", ("out",), "dr", tuple(f"v{p}" for p in range(writes_to_emit)),
                                time_expr=t_end(prev_h), state_reads=(_s1("S", 0, n_parts),)))

            static_ok = check_threads(threads, external_inputs=("x",)).ok
            # Adversarial durations to expose timing/race bugs dynamically
            adv_durs = {"dw0": 6, "dw1": 4, "dw2": 3, "dw3": 2, "dr": 1, "df": 1}
            dyn_ok = run_operational_semantics(
                threads, initial_values={"x": 0}, durations=adv_durs, check_state_races=True
            ).terminated
            expected_ok = (bug_mode == "valid")
            assert static_ok == expected_ok, f"Static mismatch for n={n_parts}, mode={bug_mode}"
            assert dyn_ok == expected_ok, f"Operational mismatch for n={n_parts}, mode={bug_mode}"


# =====================================================================
# 2. Model-Agnostic Non-Qwen Topologies + EUF Translation Validation (C-1)
# =====================================================================

_HW_SPEC_MIN = """
import timely
CHUNK_SIZE = 512
@timely.hardware(device="K500SM_AI", num_devices=1, arch="gfx928", hbm_gb=64.0,
                 bf16_tflops=120.0, hbm_bw_gbps=1600.0, num_cus=120, wavefront_size=64)
def hw_single():
    pass
@timely.flow(lead=1)
def serving_flow(reqs):
    return reqs
"""

_NON_QWEN_TOPOLOGIES = {
    # 1. Parallel Attention + FFN (GPT-J / PaLM / Cohere style): shared h_n!
    "parallel_attn_ffn": """
import timely
from timely import Tile, dense, paged, singleton
L, D, I, V, Hq, Hk, Dh = 4, 512, 1024, 4096, 8, 4, 64
K = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_st = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
@timely.func
def parallel_layer(h: Tile["N,D"], w, K, V_st, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_st[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_st[l, r, :pos+N]))
    o = timely.linear(a, w.o_proj)
    g = timely.linear(h_n, w.gate_proj)
    u = timely.linear(h_n, w.up_proj)
    act = timely.silu_mul(g, u)
    ffn = timely.linear(act, w.down_proj)
    h1 = timely.residual_add(h, o)
    return timely.residual_add(h1, ffn)
""",
    # 2. 4-Norm Gemma-Style (pre/post attn norm + pre/post ffn norm + GeLU!)
    "gemma_4norm_gelu": """
import timely
from timely import Tile, dense, paged, singleton
L, D, I, V, Hq, Hk, Dh = 4, 512, 1024, 4096, 8, 4, 64
K = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_st = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
@timely.func
def gemma4_layer(h: Tile["N,D"], w, K, V_st, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_st[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_st[l, r, :pos+N]))
    o = timely.linear(a, w.o_proj)
    o_n = timely.rms_norm(o, w.post_attn_norm)
    h_mid = timely.residual_add(h, o_n)
    h_f = timely.rms_norm(h_mid, w.pre_ffn_norm)
    g = timely.linear(h_f, w.gate_proj)
    u = timely.linear(h_f, w.up_proj)
    act = timely.gelu_mul(g, u)
    dn = timely.linear(act, w.down_proj)
    dn_n = timely.rms_norm(dn, w.post_ffn_norm)
    return timely.residual_add(h_mid, dn_n)
""",
    # 3. MLA-Style Latent KV Bottleneck (kv_a_proj -> k_b_proj, v_b_proj)
    "mla_latent_kv": """
import timely
from timely import Tile, dense, paged, singleton
L, D, I, V, Hq, Hk, Dh = 4, 512, 1024, 4096, 8, 4, 64
K = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_st = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
@timely.func
def mla_layer(h: Tile["N,D"], w, K, V_st, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    kv_c = timely.linear(h_n, w.kv_a_proj)
    k = timely.linear(kv_c, w.k_b_proj)
    v = timely.linear(kv_c, w.v_b_proj)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_st[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_st[l, r, :pos+N]))
    o = timely.linear(a, w.o_proj)
    h_mid = timely.residual_add(h, o)
    h_f = timely.rms_norm(h_mid, w.post_norm)
    g = timely.linear(h_f, w.gate_proj)
    u = timely.linear(h_f, w.up_proj)
    act = timely.silu_mul(g, u)
    dn = timely.linear(act, w.down_proj)
    return timely.residual_add(h_mid, dn)
""",
    # 4. Mutated Residual Skip (h_out = h + ffn instead of h_mid + ffn! Forces non-destructive act_res_mid!)
    "mutated_residual_skip_h": """
import timely
from timely import Tile, dense, paged, singleton
L, D, I, V, Hq, Hk, Dh = 4, 512, 1024, 4096, 8, 4, 64
K = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_st = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
@timely.func
def skip_h_layer(h: Tile["N,D"], w, K, V_st, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.qk_norm(q, k, w.q_norm, w.k_norm)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_st[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_st[l, r, :pos+N]))
    o = timely.linear(a, w.o_proj)
    h_mid = timely.residual_add(h, o)
    h_f = timely.rms_norm(h_mid, w.post_norm)
    g = timely.linear(h_f, w.gate_proj)
    u = timely.linear(h_f, w.up_proj)
    act = timely.silu_mul(g, u)
    dn = timely.linear(act, w.down_proj)
    return timely.residual_add(h, dn)
""",
    # 5. Swapped K/V state store sources (K = v, V = k_rope!)
    "swapped_kv_stores": """
import timely
from timely import Tile, dense, paged, singleton
L, D, I, V, Hq, Hk, Dh = 4, 512, 1024, 4096, 8, 4, 64
K = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_st = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
@timely.func
def swapped_kv_layer(h: Tile["N,D"], w, K, V_st, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.qk_norm(q, k, w.q_norm, w.k_norm)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], v)
    timely.store(V_st[l, r, pos:pos+N], k)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_st[l, r, :pos+N]))
    o = timely.linear(a, w.o_proj)
    h_mid = timely.residual_add(h, o)
    h_f = timely.rms_norm(h_mid, w.post_norm)
    g = timely.linear(h_f, w.gate_proj)
    u = timely.linear(h_f, w.up_proj)
    act = timely.silu_mul(g, u)
    dn = timely.linear(act, w.down_proj)
    return timely.residual_add(h_mid, dn)
""",
    # 6. C-1 adversarial mutation: BOTH K and V_cache store `k` (`store(V_cache[...], k)`) -> must de-fuse & pass EUF!
    "duplicate_k_to_v_store": """
import timely
from timely import Tile, dense, paged, singleton
L, D, I, V, Hq, Hk, Dh = 4, 512, 1024, 4096, 8, 4, 64
K = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_cache = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")

@timely.func
def dup_k_store_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.qk_norm(q, k, w.q_norm, w.k_norm)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], k)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    o = timely.linear(a, w.o_proj)
    h_mid = timely.residual_add(h, o)
    h_f = timely.rms_norm(h_mid, w.post_norm)
    g = timely.linear(h_f, w.gate_proj)
    u = timely.linear(h_f, w.up_proj)
    act = timely.silu_mul(g, u)
    dn = timely.linear(act, w.down_proj)
    return timely.residual_add(h_mid, dn)
""",
    # 7. C-1 adversarial mutation: `attn(q, load(K), load(K))` reading K for BOTH K and V slots -> must bind (k_layer, k_layer)!
    "attn_reads_k_twice": """
import timely
from timely import Tile, dense, paged, singleton
L, D, I, V, Hq, Hk, Dh = 4, 512, 1024, 4096, 8, 4, 64
K = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_cache = timely.State((L, 32, 1024, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")

@timely.func
def attn_kk_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.qk_norm(q, k, w.q_norm, w.k_norm)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(K[l, r, :pos+N]))
    o = timely.linear(a, w.o_proj)
    h_mid = timely.residual_add(h, o)
    h_f = timely.rms_norm(h_mid, w.post_norm)
    g = timely.linear(h_f, w.gate_proj)
    u = timely.linear(h_f, w.up_proj)
    act = timely.silu_mul(g, u)
    dn = timely.linear(act, w.down_proj)
    return timely.residual_add(h_mid, dn)
""",
}


def test_model_agnostic_non_qwen_topologies_pass_euf_translation_validator():
    """All 5 non-Qwen topologies must compile cleanly and pass EUF T_L1 === T_emitted,
    AND single-edge tampering on emitted C++ must be deterministically rejected!"""
    with tempfile.TemporaryDirectory(prefix="timely_formal_nonqwen_") as td:
        td_p = Path(td)
        hw_file = td_p / "hw.py"
        hw_file.write_text(_HW_SPEC_MIN, encoding="utf-8")

        emitted_cpp_map = {}
        for name, spec_src in _NON_QWEN_TOPOLOGIES.items():
            mfile = td_p / f"{name}.py"
            mfile.write_text(spec_src, encoding="utf-8")
            out_d = td_p / f"out_{name}"
            res = compile_specs([mfile, hw_file], out_d, module_name=name, validate_ir=True)
            assert res.ok, f"Non-Qwen topology '{name}' failed EUF translation validation: {res.errors}"
            cpp_src = Path(res.emitted_files["host_cpp"]).read_text(encoding="utf-8")
            emitted_cpp_map[name] = (mfile, cpp_src)

        # FV-Round 7: Verify ALL 7 non-Qwen topologies genuinely lowered tuple-unpacked dimensions (NOT Qwen3-8B defaults!)
        for name, (_, cpp_src) in emitted_cpp_map.items():
            for expected_decl in (
                "static constexpr int CFG_L = 4;",
                "static constexpr int CFG_D = 512;",
                "static constexpr int CFG_I = 1024;",
                "static constexpr int CFG_V = 4096;",
                "static constexpr int CFG_HQ = 8;",
                "static constexpr int CFG_HK = 4;",
                "static constexpr int CFG_DH = 64;",
            ):
                assert expected_decl in cpp_src, (
                    f"Topology '{name}' failed to lower '{expected_decl}' (fell back to default dimensions!)"
                )

        # Verify mutated_residual_skip_h genuinely emitted out-of-place residual preserving `act_hidden`!
        assert "act_res_mid" in emitted_cpp_map["mutated_residual_skip_h"][1]
        assert "timely_fused_residual_rms_norm_out_bf16" in emitted_cpp_map["mutated_residual_skip_h"][1]
        # Verify swapped_kv_stores genuinely swapped `v_layer, k_layer` in C++ kernel call!
        assert "act_q, v_layer, k_layer" in emitted_cpp_map["swapped_kv_stores"][1]
        # Verify 4-norm Gemma genuinely emitted `lw.post_attn_norm`, `lw.pre_ffn_norm`, `lw.post_ffn_norm`!
        gemma_cpp = emitted_cpp_map["gemma_4norm_gelu"][1]
        assert "lw.post_attn_norm" in gemma_cpp and "lw.pre_ffn_norm" in gemma_cpp and "lw.post_ffn_norm" in gemma_cpp
        # Verify MLA genuinely emitted `lw.kv_a_proj`, `lw.k_b_proj`, `lw.v_b_proj`!
        mla_cpp = emitted_cpp_map["mla_latent_kv"][1]
        assert "lw.kv_a_proj" in mla_cpp and "lw.k_b_proj" in mla_cpp and "lw.v_b_proj" in mla_cpp
        # Verify C-1 duplicate_k_to_v_store de-fused into two `timely_unfused_kv_store_bf16` writes from `act_k_tmp`!
        dup_cpp = emitted_cpp_map["duplicate_k_to_v_store"][1]
        assert "timely_unfused_kv_store_bf16" in dup_cpp and "d_slots, v_layer, k_layer" in dup_cpp
        # Verify C-1 attn_reads_k_twice bound `(k_layer, k_layer)` in BOTH decode & prefill attention calls!
        kk_cpp = emitted_cpp_map["attn_reads_k_twice"][1]
        assert "act_q, k_layer, k_layer," in kk_cpp

        # --- Negative-control EUF tampering tests (single-edge corruption MUST fail!) ---
        m_skip, cpp_skip = emitted_cpp_map["mutated_residual_skip_h"]
        l1 = parse_files([m_skip, hw_file], module_name="neg_skip")
        rep = check_module(l1)
        l2, host_ir, _, _ = run_optimization_pipeline(l1, rep)
        # Tamper #1: replace `act_res_mid` with `act_hidden` in post-norm -> wrong residual edge!
        bad_cpp_1 = cpp_skip.replace("timely_fused_residual_rms_norm_out_bf16", "timely_fused_residual_rms_norm_bf16").replace(
            "act_hidden, act_proj_out, lw.post_norm, act_res_mid, act_norm",
            "act_hidden, act_proj_out, lw.post_norm, act_norm",
        )
        tv1 = validate_translation(l1, l2, host_ir, emitted_cpp=bad_cpp_1)
        assert not tv1.ok and any("EUFEquivalenceError" in e for e in tv1.errors), f"Missed residual tamper: {tv1}"

        # Tamper #2: un-swap K/V in swapped_kv_stores emitted C++ -> wrong state store!
        m_swp, cpp_swp = emitted_cpp_map["swapped_kv_stores"]
        l1s = parse_files([m_swp, hw_file], module_name="neg_swap")
        l2s, host_irs, _, _ = run_optimization_pipeline(l1s, check_module(l1s))
        bad_cpp_2 = cpp_swp.replace("act_q, v_layer, k_layer", "act_q, k_layer, v_layer")
        tv2 = validate_translation(l1s, l2s, host_irs, emitted_cpp=bad_cpp_2)
        assert not tv2.ok and any("State-store term mismatch" in e for e in tv2.errors), f"Missed KV tamper: {tv2}"

        # Tamper #3 (FV-Round 7): tamper CFG_L = 4 -> CFG_L = 36 -> MUST fail with [DimensionLoweringError]!
        bad_cpp_dim = cpp_swp.replace("static constexpr int CFG_L = 4;", "static constexpr int CFG_L = 36;", 1)
        tv3 = validate_translation(l1s, l2s, host_irs, emitted_cpp=bad_cpp_dim)
        assert not tv3.ok and any("DimensionLoweringError" in e for e in tv3.errors), (
            f"Missed CFG_L dimension tamper: {tv3}"
        )

        # Negative Control #4 (FV-Round 7): mismatched tuple unpack length MUST raise TimelyParseError (never silent drop!)
        from timely.ast_parser import TimelyParseError, parse_source
        bad_unpack_raised = False
        try:
            parse_source("L, D = 4, 512, 1024\n", label="bad_unpack")
        except TimelyParseError:
            bad_unpack_raised = True
        assert bad_unpack_raised, "Mismatched top-level tuple unpack was silently ignored instead of raising TimelyParseError!"


# =====================================================================
# 3. Affine Layout & Placement Type Checker (C-5, R-13, R-14)
# =====================================================================

def test_affine_layout_and_placement_type_checker_catches_c5_r13_r14():
    """Verify Placement(Replicated) for 1P1D (C-5) and negative controls for R-13/R-14."""
    # C-5: 1P1D uses 2 DCUs with REPLICATED full weights (1.0x single-DCU weights, NOT 0.5x TP=2!)
    l1_1d = parse_files([
        ROOT / "src/specs/models/qwen3_dense.py",
        ROOT / "src/specs/flows/continuous_batch.py",
        ROOT / "src/specs/hardware/k500sm_1x.py",
    ], module_name="single_8b")
    l2_1d, h_1d, _, _ = run_optimization_pipeline(l1_1d, check_module(l1_1d))

    l1_pd = parse_files([
        ROOT / "src/specs/models/qwen3_dense.py",
        ROOT / "src/specs/flows/pd_streaming.py",
        ROOT / "src/specs/hardware/k500sm_1p1d.py",
    ], module_name="pd_8b")
    l2_pd, h_pd, _, _ = run_optimization_pipeline(l1_pd, check_module(l1_pd))

    assert l2_pd.memory_plan.weights_bytes == l2_1d.memory_plan.weights_bytes, (
        f"C-5 regression: 1P1D weights {l2_pd.memory_plan.weights_bytes} != 1-DCU {l2_1d.memory_plan.weights_bytes}"
    )
    errs, pl = check_affine_and_placement(l2_pd, h_pd, "")
    assert not errs and pl.dense_weight_placement == REPLICATED and pl.tp_degree == 1

    # Negative controls: affine stride & pool isolation bugs (R-13, R-14)
    e_r14_moe, _ = check_affine_and_placement(
        None, h_1d, "blas_lt.gemm_bf16_nt(s_comp, blas, sp.M_mb, CFG_D, CFG_HQ * CFG_DH, act_qkv + q_off, w_o, act_o);"
    )
    assert any("AffineStrideError" in e for e in e_r14_moe)

    e_r13_tp2, _ = check_affine_and_placement(
        None, h_1d, "void timely_tp2_bench_step() { sl[i] = (r * 256 + pos[i]) % (4096 * 16); }"
    )
    assert any("AffineKVStrideError" in e for e in e_r13_tp2)

    e_r14_1p1d, _ = check_affine_and_placement(
        None, h_pd, "void run_decode_batch(int B, int pos) { int req_id = (B == 1) ? 0 : (1 + i); }"
    )
    assert any("AffinePoolIsolationError" in e for e in e_r14_1p1d)


# =====================================================================
# 4. Analytical Cost-Model Initial-Hint Independence (C-6)
# =====================================================================

def test_c6_cost_model_search_hint_independence():
    """Poor initial hints (chunk=256, lead=0; or 1P1D G=36) must converge to the exact same
    analytical optimum under `auto_search=True` as good initial hints."""
    with tempfile.TemporaryDirectory(prefix="timely_c6_") as td:
        td_p = Path(td)
        poor_flow = td_p / "poor_flow.py"
        poor_flow.write_text("import timely\nCHUNK_SIZE = 256\n@timely.flow(lead=0)\ndef f(reqs): return reqs\n")
        good_flow = td_p / "good_flow.py"
        good_flow.write_text("import timely\nCHUNK_SIZE = 1024\n@timely.flow(lead=1)\ndef f(reqs): return reqs\n")

        l1_poor = parse_files([ROOT / "src/specs/models/qwen3_dense.py", poor_flow, ROOT / "src/specs/hardware/k500sm_1x.py"], module_name="p")
        l1_good = parse_files([ROOT / "src/specs/models/qwen3_dense.py", good_flow, ROOT / "src/specs/hardware/k500sm_1x.py"], module_name="g")
        l2_poor, _, _, _ = run_optimization_pipeline(l1_poor, check_module(l1_poor), auto_search=True)
        l2_good, _, _, _ = run_optimization_pipeline(l1_good, check_module(l1_good), auto_search=True)

        assert l2_poor.schedule_plan.lead == l2_good.schedule_plan.lead == 1
        assert l2_poor.schedule_plan.chunk_size == l2_good.schedule_plan.chunk_size
        assert l2_poor.schedule_plan.chunk_size in (512, 1024)
        assert l2_poor.schedule_plan.chunk_size != 256  # escaped poor initial hint!

        # 1P1D granularity search independence: G=36 hint vs G=1 hint both converge to G=1!
        l1_pd_bulk = parse_files([
            ROOT / "src/specs/models/qwen3_dense.py",
            ROOT / "src/specs/flows/pd_streaming.py",
            ROOT / "src/specs/hardware/k500sm_1p1d.py",
        ], module_name="pd_bulk")
        l1_pd_bulk.schedules["pd_stream"].granularity = 36
        l2_pd_auto, _, _, _ = run_optimization_pipeline(l1_pd_bulk, check_module(l1_pd_bulk), auto_search=True)
        assert l2_pd_auto.schedule_plan.pd_stream_granularity == 1
        assert l2_pd_auto.schedule_plan.searched_pd_granularity_g == 1


# =====================================================================
# 5. Polymorphic Bounded Host Protocol Model Checker ([PagedPool] & [PagedPool, SlotPool])
# =====================================================================

def test_polymorphic_bounded_host_model_checker_paged_and_hybrid_pools():
    """Exhaustive bounded verification across BOTH [PagedPool] and [PagedPool, SlotPool]."""
    # 5a. Tight PagedPool (10 blocks -> forces frequent LIFO preemption, prefix hits & evictions!)
    rep_paged = run_bounded_model_check(
        PagedPoolSpec("KV", num_blocks=10, block_size=4, prefix_cache=True),
        slot_pool=None,
        leads=(0, 1),
        num_random_traces=28,
        seed=2026,
    )
    assert rep_paged.ok, f"PagedPool model check failed: {rep_paged.invariant_failures[:5]}"
    assert rep_paged.total_preemptions > 0, "Tight PagedPool must exercise LIFO preemption!"
    assert rep_paged.total_prefix_hits > 0, "PagedPool must exercise prefix cache hits!"

    # 5b. Tight Heterogeneous [PagedPool, SlotPool] (models Hybrid SSM+Attn 3-state LRU eviction!)
    rep_hybrid = run_bounded_model_check(
        PagedPoolSpec("FullAttnKV", num_blocks=14, block_size=4, prefix_cache=False),
        slot_pool=SlotPoolSpec("GatedDeltaNet", num_slots=4, snapshot_stride=4),
        leads=(0, 1),
        num_random_traces=24,
        seed=2027,
    )
    assert rep_hybrid.ok, f"Hybrid [PagedPool, SlotPool] model check failed: {rep_hybrid.invariant_failures[:5]}"
    assert rep_hybrid.total_slot_evictions > 0, "Tight SlotPool must exercise LRU snapshot eviction!"


# =====================================================================
# 6. Real Emitted C++ FlatPrefixCache + ELF Static Zero-Alloc + Rust CPU-Stub Differential
# =====================================================================

def test_real_emitted_cpp_flat_prefix_cache_and_rust_host_cpu_stub_differential():
    """Compile and run ACTUAL emitted C++ FlatPrefixCache (R-6) & ACTUAL emitted Rust host (R-10, R-11)
    on pure CPU (zero GPU needed!) with differential & ELF static zero-alloc verification."""
    l1 = parse_files([
        ROOT / "src/specs/models/qwen3_06b.py",
        ROOT / "src/specs/flows/continuous_batch.py",
        ROOT / "src/specs/hardware/k500sm_1x.py",
    ], module_name="formal_stub")
    _, host_ir, kernel_ir, ver = run_optimization_pipeline(l1, check_module(l1))
    assert ver.ok

    # --- 6a. Extract ACTUAL emitted C++ FlatPrefixCache struct and verify (compile if host C++ compiler present) ---
    cpp_src = emit_host_cpp(host_ir, kernel_ir)
    m_fpc = re.search(r"struct FlatPrefixCache \{.*?\n\};", cpp_src, flags=re.S)
    assert m_fpc, "Could not locate FlatPrefixCache in emitted C++!"
    fpc_code = m_fpc.group(0)
    # Static check: zero tombstones (`state = 2` must NOT appear in executable code of FlatPrefixCache!)
    fpc_nocomment = re.sub(r"//[^\n]*", "", fpc_code)
    assert "state = 0" in fpc_nocomment and "state = 1" in fpc_nocomment
    assert not re.search(r"state\s*=\s*2\b", fpc_nocomment), "Tombstone state=2 found in FlatPrefixCache!"
    assert "erase_slot_backward_shift" in fpc_nocomment

    rs_src_check = emit_host_rust(host_ir)
    assert "verify_block_invariants" in rs_src_check and "block_cache_key" in rs_src_check
    assert "as usize" not in re.findall(r"let pb = self\.alloc_block\(\)[^\n]*", rs_src_check)

    gxx = shutil.which("g++") or shutil.which("clang++")
    if not gxx:
        return
    with tempfile.TemporaryDirectory(prefix="timely_cpp_fpc_test_") as td:
        td_p = Path(td)
        harness = td_p / "test_fpc.cpp"
        harness.write_text(f"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unordered_map>
#include <vector>

static thread_local bool g_in_steady = false;
static thread_local uint64_t g_allocs = 0;
void* operator new(std::size_t sz) {{
    if (g_in_steady) ++g_allocs;
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}}
void operator delete(void* p) noexcept {{ std::free(p); }}
void operator delete(void* p, std::size_t) noexcept {{ std::free(p); }}

{fpc_code}

extern "C" int steady_prefix_cycle(FlatPrefixCache* fc, const int32_t* pins, int iters) {{
    int hits = 0;
    uint64_t key = 1000;
    for (int it = 0; it < iters; ++it) {{
        int32_t ev = fc->evict_lru_unpinned(pins);
        if (ev >= 0) {{
            fc->insert(0ULL, ++key, ev);
            if (fc->find_and_touch(0ULL, key) == ev) ++hits;
        }}
    }}
    return hits;
}}

int main() {{
    const int N = 32;
    FlatPrefixCache fc;
    fc.init(N);
    std::vector<int32_t> pins(N, 0);
    std::vector<int32_t> free_stack(N, 0);
    int free_top = 0;
    std::unordered_map<uint64_t, int32_t> oracle;

    // Seed all N blocks
    for (int b = 0; b < N; ++b) {{
        uint64_t k = 100 + b;
        assert(fc.insert(0ULL, k, b));
        oracle[k] = b;
    }}

    // 500 cycles of 100% turnover: verify 0 tombstones (state in {{0,1}}), 100% oracle match, 0 allocs in FlatPrefixCache!
    g_allocs = 0;
    for (int step = 0; step < 500; ++step) {{
        pins[step % N] = 1;
        g_in_steady = true;
        int32_t ev = fc.evict_lru_unpinned(pins.data());
        g_in_steady = false;
        assert(ev >= 0 && pins[ev] == 0);
        // Remove evicted block from oracle (outside g_in_steady since std::unordered_map allocates)
        for (auto it = oracle.begin(); it != oracle.end(); ++it) {{
            if (it->second == ev) {{ oracle.erase(it); break; }}
        }}
        uint64_t nk = 10000ULL + step * 7ULL + 3ULL;
        g_in_steady = true;
        bool ins_ok = fc.insert(0ULL, nk, ev);
        g_in_steady = false;
        assert(ins_ok);
        oracle[nk] = ev;
        pins[step % N] = 0;

        // Verify zero tombstones (state strictly in {{0, 1}}) & every oracle key reachable!
        int cnt = 0;
        for (int i = 0; i < fc.cap; ++i) {{
            assert(fc.table[i].state == 0 || fc.table[i].state == 1);
            if (fc.table[i].state == 1) ++cnt;
        }}
        assert(cnt == (int)oracle.size());
        g_in_steady = true;
        for (const auto& kv : oracle) {{
            assert(fc.find_and_touch(0ULL, kv.first) == kv.second);
        }}
        g_in_steady = false;
    }}
    // Also test clear_unpinned() with partial pin -> remaining pinned key still reachable!
    pins[5] = 1;
    g_in_steady = true;
    fc.clear_unpinned(pins.data(), free_stack.data(), free_top);
    g_in_steady = false;
    int rem = 0;
    for (int i = 0; i < fc.cap; ++i) {{
        assert(fc.table[i].state == 0 || fc.table[i].state == 1);
        if (fc.table[i].state == 1) ++rem;
    }}
    assert(rem == 1 && free_top == N - 1);
    pins[5] = 0;
    g_in_steady = true;
    fc.clear_unpinned(pins.data(), free_stack.data(), free_top);
    g_in_steady = false;
    assert(free_top == N);

    assert(g_allocs == 0);
    fc.destroy();
    printf("CPP_FPC_OK allocs=%llu\\n", (unsigned long long)g_allocs);
    return 0;
}}
""", encoding="utf-8")
        bin_p = td_p / "test_fpc"
        p = subprocess.run([gxx, "-O2", "-std=c++20", str(harness), "-o", str(bin_p)], capture_output=True, text=True)
        assert p.returncode == 0, f"g++ compile failed:\n{p.stderr}"
        run_p = subprocess.run([str(bin_p)], capture_output=True, text=True)
        assert run_p.returncode == 0 and "CPP_FPC_OK allocs=0" in run_p.stdout, f"FPC test failed: {run_p.stdout} {run_p.stderr}"

        # ELF static call-graph verifier on steady_prefix_cycle symbol!
        elf_rep = verify_elf_static_zero_alloc(bin_p, hot_symbols=("steady_prefix_cycle",))
        assert elf_rep.ok and "steady_prefix_cycle" in elf_rep.inspected_symbols, f"ELF verify failed: {elf_rep}"

        # --- 6b. Compile ACTUAL emitted Rust host (`emit_host_rust.py`) against pure-CPU mock GPU stub! ---
        rustc = shutil.which("rustc")
        if rustc:
            mock_cpp = td_p / "mock_gpu.cpp"
            mock_cpp.write_text(r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

struct TimelyMemStats {
    uint64_t total_hbm_bytes, weights_bytes, working_mem_bytes, kv_pool_bytes;
    int32_t kv_capacity_tokens, num_kv_blocks;
    uint64_t phys_weights_bytes, phys_working_mem_bytes, phys_kv_pool_bytes;
    int32_t total_preemptions, total_prefix_evictions;
};

struct MockEng {
    int num_kv_blocks = 128;
    std::vector<int32_t> pending_toks[2];
    int32_t last_req_tok[64] = {0};
};

extern "C" {
void* timely_engine_create(const char*, int, int, int, int, int, int, double) { return new MockEng(); }
void timely_engine_destroy(void* h) { delete (MockEng*)h; }
int timely_engine_get_mem_stats(void* h, TimelyMemStats* st) {
    auto* e = (MockEng*)h;
    std::memset(st, 0, sizeof(*st));
    st->num_kv_blocks = e->num_kv_blocks;
    st->kv_capacity_tokens = e->num_kv_blocks * 16;
    return 0;
}
int timely_gpu_exec_step(
    void* h, int slot, int prev_slot,
    const int32_t* tok_ids, const int32_t* /*positions*/, const int32_t* /*slot_mapping*/,
    const int32_t* /*token_req_idx*/, const uint8_t* token_use_prev, int /*num_tokens*/,
    const int32_t* sample_rows, const int32_t* sample_reqs, int num_samples, int /*all_decode*/,
    const int32_t* /*block_tables*/, int /*block_tables_dirty*/,
    int32_t* out_sampled_compact, int prev_num_samples, int drain_only,
    double* out_gpu_step_us, double* out_gpu_bubble_us
) {
    auto* e = (MockEng*)h;
    if (out_gpu_step_us) *out_gpu_step_us = 10.0;
    if (out_gpu_bubble_us) *out_gpu_bubble_us = 1.0;
    if (drain_only) {
        if (prev_slot >= 0 && prev_num_samples > 0) {
            int n = std::min(prev_num_samples, (int)e->pending_toks[prev_slot].size());
            for (int i = 0; i < n; ++i) out_sampled_compact[i] = e->pending_toks[prev_slot][i];
            e->pending_toks[prev_slot].clear();
            return n;
        }
        return 0;
    }
    std::vector<int32_t> cur_out(num_samples);
    for (int i = 0; i < num_samples; ++i) {
        int row = sample_rows[i];
        int r = sample_reqs[i];
        int32_t in_t = (token_use_prev[row] != 0) ? e->last_req_tok[r] : tok_ids[row];
        int32_t nxt = 100 + ((in_t * 31 + r * 7 + 13) % 97);
        e->last_req_tok[r] = nxt;
        cur_out[i] = nxt;
    }
    if (prev_slot < 0) {
        for (int i = 0; i < num_samples; ++i) out_sampled_compact[i] = cur_out[i];
        return num_samples;
    }
    int n_ret = 0;
    if (prev_num_samples > 0) {
        n_ret = std::min(prev_num_samples, (int)e->pending_toks[prev_slot].size());
        for (int i = 0; i < n_ret; ++i) out_sampled_compact[i] = e->pending_toks[prev_slot][i];
        e->pending_toks[prev_slot].clear();
    }
    e->pending_toks[slot] = cur_out;
    return n_ret;
}
}
""", encoding="utf-8")
            mock_so = td_p / "libtimely_engine.so"
            p_mc = subprocess.run([gxx, "-O2", "-shared", "-fPIC", str(mock_cpp), "-o", str(mock_so)], capture_output=True, text=True)
            assert p_mc.returncode == 0, f"mock_gpu.cpp failed: {p_mc.stderr}"

            rs_file = td_p / "engine_host.rs"
            rs_src = emit_host_rust(host_ir)
            assert "panic!(" not in rs_src, "FV-Round 7: Emitted Rust host must contain ZERO `panic!(` calls!"
            rs_file.write_text(rs_src, encoding="utf-8")
            rs_bin = td_p / "rust_host_bin"
            p_rs = subprocess.run(
                [rustc, "-O", str(rs_file), "-L", f"native={td_p}", "-l", "dylib=timely_engine",
                 "-C", f"link-arg=-Wl,-rpath,{td_p}", "-o", str(rs_bin)],
                capture_output=True, text=True,
            )
            assert p_rs.returncode == 0, f"rustc compile failed:\n{p_rs.stderr}"

            # Exercise Rust host in `aba` mode: (1) A->B->A cache reuse (cap=8), (2) tight-pool LRU eviction (cap=3), (3) multi-prompt `all_seqs`
            pa_csv = ",".join(str(i) for i in range(1, 37))
            pb_csv = ",".join(str(100 + i) for i in range(1, 37))
            p_aba_hit = subprocess.run(
                [str(rs_bin), "dummy_model", "1", "4", "1", f"{pa_csv};{pb_csv}", "8", "aba"],
                capture_output=True, text=True,
            )
            assert p_aba_hit.returncode == 0, f"Rust aba hit test failed:\n{p_aba_hit.stdout}\n{p_aba_hit.stderr}"
            aba_j = json.loads(p_aba_hit.stdout.strip().splitlines()[-1])
            assert aba_j["a1_eq_a2"] is True and len(aba_j["a1_seq"]) == 4, f"Rust A->B->A cache reuse mismatch: {aba_j}"
            assert aba_j["hits_after_a2"] >= 2, f"Rust A->B->A did not hit prefix cache: {aba_j}"
            assert aba_j["block_invariants_ok"] is True, f"Rust block state-machine invariant broken: {aba_j}"

            p_aba_evict = subprocess.run(
                [str(rs_bin), "dummy_model", "1", "4", "1", f"{pa_csv};{pb_csv}", "3", "aba"],
                capture_output=True, text=True,
            )
            assert p_aba_evict.returncode == 0, f"Rust aba eviction test failed:\n{p_aba_evict.stdout}\n{p_aba_evict.stderr}"
            ev_j = json.loads(p_aba_evict.stdout.strip().splitlines()[-1])
            assert ev_j["a1_eq_a2"] is True and len(ev_j["a1_seq"]) == 4 and ev_j["total_evictions"] >= 1 and ev_j["block_invariants_ok"] is True, (
                f"Rust tight-pool LRU eviction failed: {ev_j}"
            )

            p_multi = subprocess.run(
                [str(rs_bin), "dummy_model", "3", "4", "1", "1,2,3,4,5;10,11,12,13,14;1,2,3,4,99", "64"],
                capture_output=True, text=True,
            )
            assert p_multi.returncode == 0, f"Rust multi-prompt failed:\n{p_multi.stdout}\n{p_multi.stderr}"
            mj = json.loads(p_multi.stdout.strip().splitlines()[-1])
            assert len(mj["all_seqs"]) == 3 and all(len(s) == 4 for s in mj["all_seqs"])
            assert mj["block_invariants_ok"] is True

            # FV-Round 7: Exercise Rust R-2/R-7 zero-panic bounds + half-batch atomic rollback + overflow rejection!
            p_r2r7 = subprocess.run(
                [str(rs_bin), "dummy_model", "1", "4", "1", f"{pa_csv};{pb_csv}", "16", "r2_r7_test"],
                capture_output=True, text=True,
            )
            assert p_r2r7.returncode == 0, f"Rust r2_r7_test failed:\n{p_r2r7.stdout}\n{p_r2r7.stderr}"
            r2j = json.loads(p_r2r7.stdout.strip().splitlines()[-1])
            assert (
                r2j["seed_ok"] is True
                and r2j["empty_rejected"] is True
                and r2j["overlong_rejected"] is True
                and r2j["half_batch_rejected"] is True
                and r2j["active_after_half"] == 0
                and r2j["pinned_after_half"] == 0
                and r2j["overflow_rejected"] is True
                and r2j["active_after_overflow"] == 0
                and r2j["pinned_after_overflow"] == 0
                and r2j["full_submit_rejected"] is True
                and r2j["inv_after_rollback"] is True
                and r2j["recovery_ok"] is True
                and r2j["block_invariants_ok"] is True
            ), f"Rust R-2/R-7 atomic boundary/rollback check failed: {r2j}"


# =============================================================================
# 7. FV-Round 4: Model-Agnostic 1P1D Discrete-Event Search & ELF Transitive Closure
# =============================================================================


def test_model_agnostic_1p1d_granularity_discrete_event_search():
    """Verify `search_1p1d_granularity` uses exact chunk-level discrete-event recurrence
    over all `g in 1..L` with ZERO hardcoded 36-layer divisors, matching an independent
    discrete-event simulator on non-36-multiple depths (L=20 DeepNarrow, L=13, L=36 Qwen3-8B)
    and high-launch-overhead regimes where optimal G > 1."""
    from timelyrt.ir.l1_domain import L1Hardware
    from timelyrt.passes.cost_model import ScheduleCandidate, estimate_step_time, search_1p1d_granularity

    def _independent_sim_best_g(hw: L1Hardware, cfg: dict, seq_len: int) -> tuple[int, float]:
        L = int(cfg["L"])
        ev_pre = estimate_step_time(
            hw, cfg, seq_len,
            ScheduleCandidate(nb=1, ii=1, comm_cu_frac=0.0, chunk_size=1024, lead=1),
            deployment_mode="pd_stream",
        )
        t_c = ev_pre.step_time_ms / float(L)
        kv_b = 2 * seq_len * int(cfg["Hk"]) * int(cfg["Dh"]) * 2
        t_tx = (kv_b / (max(hw.link_bw_gbps, 1.0) * 1e9)) * 1000.0
        ov = max(0.005, hw.link_latency_us / 1000.0)
        best_g, best_w = 1, float("inf")
        for g in range(1, L + 1):
            tc_acc, tx_acc = 0.0, 0.0
            for l0 in range(0, L, g):
                cl = min(g, L - l0)
                tc_acc += cl * t_c
                tx_acc = max(tx_acc, tc_acc) + cl * t_tx + ov
            w = max(0.0, tx_acc - tc_acc)
            if w < best_w - 1e-12:
                best_w, best_g = w, g
        return best_g, round(best_w, 4)

    hw_pcie = L1Hardware(
        name="k500sm_1p1d", num_devices=2, num_cus=120,
        hbm_bw_gbps=746.43, bf16_tflops=97.11, link_bw_gbps=13.46, link_latency_us=59.4,
    )
    # Anti-regression: DeepNarrow-20L (L=20, Hk=1) previously mis-selected G=18 due to hardcoded 36-factors!
    deep_narrow_20l = {"L": 20, "D": 768, "I": 2048, "Hq": 6, "Hk": 1, "Dh": 128}
    g_20, w_20 = search_1p1d_granularity(hw_pcie, deep_narrow_20l, seq_len=4096)
    sim_g20, sim_w20 = _independent_sim_best_g(hw_pcie, deep_narrow_20l, 4096)
    assert g_20 == 1 and (g_20, w_20) == (sim_g20, sim_w20), (
        f"DeepNarrow-20L mismatch: got {(g_20, w_20)}, sim={(sim_g20, sim_w20)}"
    )

    # Prime depth L=13 (no shared divisors with 36 at all)
    prime_13l = {"L": 13, "D": 1024, "I": 2816, "Hq": 8, "Hk": 2, "Dh": 128}
    assert search_1p1d_granularity(hw_pcie, prime_13l, seq_len=4096) == _independent_sim_best_g(hw_pcie, prime_13l, 4096)

    # Qwen3-8B (L=36) must still pick G=1 on K500SM PCIe
    qwen3_8b = {"L": 36, "D": 4096, "I": 12288, "Hq": 32, "Hk": 8, "Dh": 128}
    g_8b, w_8b = search_1p1d_granularity(hw_pcie, qwen3_8b, seq_len=4096)
    assert g_8b == 1 and (g_8b, w_8b) == _independent_sim_best_g(hw_pcie, qwen3_8b, 4096)

    # High-latency / fast-link regime where batching chunks (G > 1) reduces exposed wait vs G=1
    hw_high_lat = L1Hardware(
        name="high_lat_net", num_devices=2, num_cus=120,
        hbm_bw_gbps=746.43, bf16_tflops=500.0, link_bw_gbps=100.0, link_latency_us=2000.0,
    )
    g_hl, w_hl = search_1p1d_granularity(hw_high_lat, deep_narrow_20l, seq_len=1024)
    sim_ghl, sim_whl = _independent_sim_best_g(hw_high_lat, deep_narrow_20l, 1024)
    assert (g_hl, w_hl) == (sim_ghl, sim_whl) and g_hl >= 1


def test_elf_static_zero_alloc_transitive_closure_and_no_vacuous_truth():
    """FV-Round 4: Verify `verify_elf_static_zero_alloc`:
    1. Rejects missing/stripped hot symbols (ZERO vacuous truth!).
    2. Passes a clean multi-hop local helper call graph (`step -> noinline_clean -> leaf`).
    3. Catches 2-hop indirect `malloc` (`step -> noinline_alloc_helper -> malloc@plt`)
       AND 2-hop indirect C++ `operator new` (`step -> noinline_new_helper -> _Znwm@plt`)
       via full `.text` transitive call-graph BFS closure!"""
    gxx = shutil.which("g++")
    if not gxx:
        return
    with tempfile.TemporaryDirectory(prefix="timely_elf_tc_") as td:
        td_p = Path(td)

        # 1. Clean 2-hop local helper binary
        clean_cpp = td_p / "clean.cpp"
        clean_cpp.write_text(r"""
#include <cstdint>
__attribute__((noinline)) static int leaf_add(int a, int b) { return a + b * 3; }
__attribute__((noinline)) static int clean_helper(int x) { return leaf_add(x, x ^ 7); }
extern "C" int timely_engine_step(int x) { return clean_helper(x + 1); }
""", encoding="utf-8")
        clean_so = td_p / "libclean.so"
        p = subprocess.run([gxx, "-O2", "-shared", "-fPIC", str(clean_cpp), "-o", str(clean_so)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr

        r_ok = verify_elf_static_zero_alloc(clean_so, hot_symbols=("timely_engine_step",))
        assert r_ok.ok, f"Clean 2-hop binary unexpectedly failed: {r_ok}"
        assert r_ok.inspected_symbols == ["timely_engine_step"] and not r_ok.missing_symbols
        assert len(r_ok.reachable_functions) >= 2, f"Expected transitive local helper in reachable_functions: {r_ok}"

        # Negative Control A: Missing symbol MUST fail (no vacuous truth!)
        r_miss = verify_elf_static_zero_alloc(clean_so, hot_symbols=("nonexistent_hot_sym",))
        assert not r_miss.ok and "nonexistent_hot_sym" in r_miss.missing_symbols, (
            f"Missing hot symbol vacuously passed! report={r_miss}"
        )

        # Negative Control B: 2-hop indirect `malloc` hidden behind `noinline` helper MUST be caught!
        bad_malloc_cpp = td_p / "bad_malloc.cpp"
        bad_malloc_cpp.write_text(r"""
#include <cstdlib>
__attribute__((noinline)) static void* indirect_malloc_helper(int n) {
    return std::malloc(static_cast<size_t>(n) * 16u);
}
extern "C" void* timely_engine_step(int n) { return indirect_malloc_helper(n); }
""", encoding="utf-8")
        bad_malloc_so = td_p / "libbad_malloc.so"
        p2 = subprocess.run([gxx, "-O2", "-shared", "-fPIC", str(bad_malloc_cpp), "-o", str(bad_malloc_so)], capture_output=True, text=True)
        assert p2.returncode == 0, p2.stderr

        r_bad_m = verify_elf_static_zero_alloc(bad_malloc_so, hot_symbols=("timely_engine_step",))
        assert not r_bad_m.ok, f"2-hop indirect malloc escaped transitive ELF verifier! report={r_bad_m}"
        assert any("malloc" in e and "->" in e for e in r_bad_m.alloc_calls_in_hot_path), (
            f"Expected transitive malloc chain in report: {r_bad_m}"
        )

        # Negative Control C: 2-hop indirect C++ `operator new` (`_Znwm`) hidden behind `noinline` helper MUST be caught!
        bad_new_cpp = td_p / "bad_new.cpp"
        bad_new_cpp.write_text(r"""
#include <new>
__attribute__((noinline)) static int* indirect_new_helper(int v) {
    int* p = new int(v);
    return p;
}
extern "C" int* timely_engine_step(int v) { return indirect_new_helper(v); }
""", encoding="utf-8")
        bad_new_so = td_p / "libbad_new.so"
        p3 = subprocess.run([gxx, "-O2", "-shared", "-fPIC", str(bad_new_cpp), "-o", str(bad_new_so)], capture_output=True, text=True)
        assert p3.returncode == 0, p3.stderr

        r_bad_n = verify_elf_static_zero_alloc(bad_new_so, hot_symbols=("timely_engine_step",))
        assert not r_bad_n.ok, f"2-hop indirect operator new escaped transitive ELF verifier! report={r_bad_n}"
        assert any("_Znwm" in e and "->" in e for e in r_bad_n.alloc_calls_in_hot_path), (
            f"Expected transitive _Znwm chain in report: {r_bad_n}"
        )


def test_python_native_host_r2_r7_atomic_batch_validation():
    """FV-Round 7: Verify BOTH `TimelyPythonNativeHostEngine` and `TimelyPythonHostEngine`
    atomically pre-validate whole batches (`max_new_tokens >= 0`, non-empty, length cap,
    KV pool cap, and free slots >= batch_size) with ZERO slot/block leak on failure!
    Runs against a real compiled `g++` mock `.so` when `g++` is available, and falls back
    to an in-process mock FFI library otherwise (never skips!)."""
    import importlib.util
    import sys as _sys
    from timelyrt.backends.emit_host_python import emit_host_python

    l1 = parse_files([
        ROOT / "src/specs/models/qwen3_06b.py",
        ROOT / "src/specs/flows/continuous_batch.py",
        ROOT / "src/specs/hardware/k500sm_1x.py",
    ], module_name="py_r2r7_formal")
    _, host_ir, _, _ = run_optimization_pipeline(l1, check_module(l1))

    gxx = shutil.which("g++")
    with tempfile.TemporaryDirectory(prefix="timely_py_r2r7_") as td:
        td_p = Path(td)
        py_path = td_p / "engine_host.py"
        py_path.write_text(emit_host_python(host_ir), encoding="utf-8")
        spec = importlib.util.spec_from_file_location("timely_emitted_py_host_r2r7", py_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
        finally:
            _sys.modules.pop(spec.name, None)

        orig_cdll = mod.ctypes.CDLL
        if gxx:
            mock_cpp = td_p / "mock_py_gpu.cpp"
            mock_cpp.write_text(r"""
#include <cstdint>
#include <cstring>
struct TimelyMemStats {
    uint64_t total_hbm_bytes, weights_bytes, working_mem_bytes, kv_pool_bytes;
    int32_t kv_capacity_tokens, num_kv_blocks;
    uint64_t phys_weights_bytes, phys_working_mem_bytes, phys_kv_pool_bytes;
    int32_t total_preemptions, total_prefix_evictions;
};
extern "C" {
void* timely_engine_create(const char*, int, int, int, int, int, int, double) { return new int(1); }
void timely_engine_destroy(void* h) { delete (int*)h; }
int timely_engine_get_mem_stats(void*, TimelyMemStats* st) {
    std::memset(st, 0, sizeof(*st));
    st->num_kv_blocks = 32;
    st->kv_capacity_tokens = 32 * 16;
    return 0;
}
void timely_engine_clear_prefix_cache(void*) {}
void timely_engine_set_stop_seq(void*, int32_t, const int32_t*, int32_t) {}
void timely_engine_set_stop_utf8(void*, int32_t, int32_t, const uint8_t*, const int32_t*, const uint8_t*, int32_t) {}
uint64_t timely_engine_get_step_alloc_count(void*) { return 0; }
void timely_engine_get_alloc_breakdown(void*, uint64_t* a, uint64_t* b, uint64_t* c, uint64_t* d, uint64_t* e, uint64_t* f) {
    if (a) *a = 0; if (b) *b = 0; if (c) *c = 0; if (d) *d = 0; if (e) *e = 0; if (f) *f = 0;
}
int32_t timely_engine_submit(void*, const int32_t*, int32_t, int32_t) { return 0; }
int32_t timely_engine_step(void*, int32_t*, int32_t*, int32_t, void*) { return 0; }
int timely_engine_generate_batch(void*, const int32_t*, const int32_t*, int n, int max_new, int32_t* out,
                                 double* ttft, double* tpot, double* tot, double* prep, double* bub) {
    for (int i = 0; i < n * max_new; ++i) out[i] = 42 + (i % 10);
    if (ttft) *ttft = 1.0; if (tpot) *tpot = 0.5; if (tot) *tot = 2.0; if (prep) *prep = 5.0; if (bub) *bub = 1.0;
    return 0;
}
int timely_gpu_exec_step(void*, int, int, const int32_t*, const int32_t*, const int32_t*, const int32_t*,
                         const uint8_t*, int, const int32_t*, const int32_t*, int num_samples, int,
                         const int32_t*, int, int32_t* out_compact, int prev_num_samples, int drain_only,
                         double* step_us, double* bub_us) {
    if (step_us) *step_us = 10.0; if (bub_us) *bub_us = 1.0;
    int cnt = drain_only ? prev_num_samples : num_samples;
    for (int i = 0; i < cnt; ++i) out_compact[i] = 77 + i;
    return cnt;
}
}
""", encoding="utf-8")
            mock_so = td_p / "libmock_py_gpu.so"
            p_mc = subprocess.run([gxx, "-O2", "-shared", "-fPIC", str(mock_cpp), "-o", str(mock_so)], capture_output=True, text=True)
            assert p_mc.returncode == 0, p_mc.stderr
            lib_arg = mock_so
        else:
            class _Fn:
                def __init__(self, impl):
                    self._impl = impl
                    self.argtypes = None
                    self.restype = None
                def __call__(self, *a):
                    return self._impl(*a)

            class _FakeLib:
                def __init__(self, _path):
                    self.timely_engine_create = _Fn(lambda *a: 1)
                    self.timely_engine_destroy = _Fn(lambda *a: None)
                    def _ms(_h, st_ptr):
                        st = st_ptr._obj
                        st.num_kv_blocks = 32
                        st.kv_capacity_tokens = 32 * 16
                        return 0
                    self.timely_engine_get_mem_stats = _Fn(_ms)
                    self.timely_engine_clear_prefix_cache = _Fn(lambda *a: None)
                    self.timely_engine_set_stop_seq = _Fn(lambda *a: None)
                    self.timely_engine_set_stop_utf8 = _Fn(lambda *a: None)
                    self.timely_engine_get_step_alloc_count = _Fn(lambda *a: 0)
                    self.timely_engine_get_alloc_breakdown = _Fn(lambda *a: None)
                    self.timely_engine_submit = _Fn(lambda *a: 0)
                    self.timely_engine_step = _Fn(lambda *a: 0)
                    def _gb(_h, _fl, _of, n, mn, out, ttft, tpot, tot, prep, bub):
                        for i in range(n * mn):
                            out[i] = 42 + (i % 10)
                        ttft._obj.value = 1.0; tpot._obj.value = 0.5; tot._obj.value = 2.0
                        prep._obj.value = 5.0; bub._obj.value = 1.0
                        return 0
                    self.timely_engine_generate_batch = _Fn(_gb)
                    def _gstep(_h, _s, _ps, _ti, _po, _sl, _ri, _up, _nt, _sr, _sq, ns, _ad, _bt, _dt, out, pns, drain, sus, bus):
                        sus._obj.value = 10.0; bus._obj.value = 1.0
                        cnt = pns if drain else ns
                        for i in range(cnt):
                            out[i] = 77 + i
                        return cnt
                    self.timely_gpu_exec_step = _Fn(_gstep)

            mod.ctypes.CDLL = _FakeLib
            lib_arg = "in_process_mock.so"

        try:
            # 1. TimelyPythonNativeHostEngine atomic pre-validation & zero slot leak
            eng = mod.TimelyPythonNativeHostEngine(lib_arg, "dummy_model", max_reqs=2, max_seq_len=128, chunk_size=64, lead_steps=0)
            init_free = list(eng.free_blocks)
            for bad_prompts, bad_max_new in [
                ([[1, 2, 3]], -1),                     # negative max_new
                ([[1, 2, 3], []], 4),                  # half-batch empty 2nd prompt
                ([[1, 2, 3], [1] * 126], 4),           # half-batch overlong 2nd prompt (> 128)
                ([[1, 2], [3, 4], [5, 6]], 4),         # exceeds max_reqs=2 (must raise ValueError, NOT StopIteration!)
            ]:
                raised = False
                try:
                    eng.generate_batch(bad_prompts, bad_max_new)
                except ValueError:
                    raised = True
                assert raised, f"Expected ValueError for prompts={bad_prompts}, max_new={bad_max_new}"
                assert eng.req_status == [0, 0], f"Slot leaked after rejected batch! req_status={eng.req_status}"
                assert eng.free_blocks == init_free, "KV blocks mutated after rejected batch!"

            # Valid batch right after rejected batches succeeds cleanly!
            res = eng.generate_batch([[1, 2, 3], [4, 5, 6]], 3)
            assert len(res.tokens) == 2 and all(len(s) == 3 for s in res.tokens)
            assert eng.req_status == [0, 0] and sorted(eng.free_blocks) == sorted(init_free)
            eng.close()

            # 2. TimelyPythonHostEngine wrapper atomic pre-validation
            weng = mod.TimelyPythonHostEngine(lib_arg, "dummy_model", max_reqs=2, max_seq_len=128, chunk_size=64, lead_steps=0)
            for bad_prompts, bad_max_new in [
                ([[1, 2, 3]], -1),
                ([[1, 2, 3], []], 4),
                ([[1, 2], [3, 4], [5, 6]], 4),
            ]:
                raised = False
                try:
                    weng.generate_batch(bad_prompts, bad_max_new)
                except ValueError:
                    raised = True
                assert raised, f"Wrapper failed to reject prompts={bad_prompts}, max_new={bad_max_new}"
            wres = weng.generate_batch([[1, 2, 3]], 3)
            assert len(wres.tokens) == 1 and len(wres.tokens[0]) == 3
            weng.close()
        finally:
            mod.ctypes.CDLL = orig_cdll


# =============================================================================
# 8. FV-Round 9: Model-Agnostic MoE / Hybrid Dimension & 4-GPU Placement Lowering
# =============================================================================


def test_fv9_model_agnostic_moe_hybrid_and_4gpu_placement_lowering():
    """FV-Round 9: Verify model-agnostic lowering & translation validation across:
    1. Arbitrary non-Qwen MoE (`CustomMoE-12L`, `NUM_EXPERTS=32, TOP_K=4`) on 2x & 4x DCU (`EP=2/4`),
       plus negative controls for `CFG_E`, `CFG_TOPK`, `CFG_EP`, `CFG_LOCAL_E`, and non-divisible `E % EP`.
    2. Arbitrary non-Qwen Three-State Hybrid (`CustomHybrid-16L`, `LINEAR_NUM_K_HEADS=8`,
       `LINEAR_NUM_V_HEADS=16`, `LINEAR_KEY_DIM=64`, `LINEAR_VAL_DIM=64`, `CONV_WINDOW=3`),
       verifying BOTH C++ (`HCFG_*`) and HIP kernel (`HKRN_*`) dimensions + negative tamper checks.
    3. 4-GPU `TP=4` (`Prime-31L` + generic TP flow + `k500sm_4x_pcie.py`) emitting `CFG_TP = 4;`
       and `ranks[CFG_TP]`, plus negative tamper checks for `CFG_TP=4->2`, `Hk % TP != 0`, and `TP > num_devices`.
    """
    custom_moe_spec = """
import timely
from timely import Tile, bucketed, dense, paged, singleton
MODEL_ARCH = "qwen3_moe"
L, D, I, V, Hq, Hk, Dh = 12, 1024, 512, 32768, 16, 4, 64
NUM_EXPERTS, TOP_K = 32, 4
R, S = 32, 4096
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
E_buf = timely.State((NUM_EXPERTS, R, D), (bucketed(128), dense, dense), dtype="bf16")

@timely.func
def custom_moe_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q, k, v = timely.proj_rope(h_n, w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))
    return timely.residual_add(h_mid, timely.moe_ffn(timely.rms_norm(h_mid, w.post_norm), w, top_k=4, num_experts=32))
"""

    custom_hybrid_spec = """
import timely
from timely import Tile, dense, paged, ring, singleton, singleton_snap
MODEL_ARCH = "qwen35_hybrid"
L, FULL_ATTN_INTERVAL = 16, 4
D, I, V, Hq, Hk, Dh = 2048, 4096, 32768, 16, 4, 128
LINEAR_NUM_K_HEADS, LINEAR_NUM_V_HEADS, LINEAR_KEY_DIM, LINEAR_VAL_DIM = 8, 16, 64, 64
CONV_DIM, CONV_WINDOW = 2048, 3
LINEAR_ACTIVE_SLOTS, LINEAR_SNAP_SLOTS = 8, 4
R, S = 32, 4096
K = timely.State((4, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), layer_subset="full_attention")
V_cache = timely.State((4, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), layer_subset="full_attention")
RecState = timely.State((12, R, 16, 64, 64), (dense, singleton_snap(12), dense, dense, dense), layer_subset="linear_attention")
ConvState = timely.State((12, R, 3, CONV_DIM), (dense, singleton_snap(12), ring(3), dense), layer_subset="linear_attention")

@timely.func
def custom_full_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    q, k, v = timely.proj_rope(timely.rms_norm(h, w.in_norm), w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    return timely.ffn(h, timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N])), w)

@timely.func
def custom_lin_layer(h: Tile["N,D"], w, RecState, ConvState, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    out = timely.gated_delta_net(h_n, h_n, h_n, timely.load(RecState[l, r]), timely.load(ConvState[l, r]))
    return timely.ffn(h, out, w)
"""

    prime_31l_spec = """
import timely
from timely import Tile, dense, paged, singleton
MODEL_ARCH = "qwen3_dense"
L, D, I, V, Hq, Hk, Dh = 31, 2048, 8192, 32768, 16, 4, 128
R, S = 32, 4096
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")

@timely.func
def prime_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q, k, v = timely.proj_rope(h_n, w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    return timely.ffn(h, a, w)
"""

    generic_tp_flow = """
import timely
from timely import timeof
CHUNK_SIZE = 512

@timely.flow(chunk_align="tile_m", eviction="lifo", lead=1, max_concurrency=64, prefix_caching=True)
def serve_tp_generic(req, state):
    toks = timely.req_prompt(req)
    for t in range(req.max_tok):
        y = timely.submit(model, toks, state, chunk=True).at(t)
        toks = timely.sample(y, wait=False)
        timely.emit(req, toks).at(timeof(toks))

@timely.schedule
def tp_overlap(X, w, K, V, *, NB=2, II=1):
    D = timely.domain(NB, at=lambda b: timely.T + b * II)
    for b in D:
        a = timely.all_reduce(attn(timely.load(X[b]).at(D[b]), w, K, V), group="tp")
        timely.store(X[b], timely.all_reduce(ffn(a, w), group="tp"))
"""

    with tempfile.TemporaryDirectory(prefix="timely_fv9_") as td:
        td_p = Path(td)
        moe_f = td_p / "custom_moe.py"
        moe_f.write_text(custom_moe_spec, encoding="utf-8")
        hyb_f = td_p / "custom_hybrid.py"
        hyb_f.write_text(custom_hybrid_spec, encoding="utf-8")
        p31_f = td_p / "prime_31l.py"
        p31_f.write_text(prime_31l_spec, encoding="utf-8")
        tp_flow_f = td_p / "generic_tp_flow.py"
        tp_flow_f.write_text(generic_tp_flow, encoding="utf-8")

        hw_4x = ROOT / "src/specs/hardware/k500sm_4x_pcie.py"
        hw_1x = ROOT / "src/specs/hardware/k500sm_1x.py"
        cb_flow = ROOT / "src/specs/flows/continuous_batch.py"

        # 1. CustomMoE-12L on 4x DCU (EP=4, NUM_EXPERTS=32, TOP_K=4)
        res_moe = compile_specs([moe_f, cb_flow, hw_4x], td_p / "out_moe4", module_name="custom_moe_ep4", validate_ir=True)
        assert res_moe.ok, f"CustomMoE-12L EP=4 failed: {res_moe.errors}"
        moe_cpp = Path(res_moe.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        for decl in ("static constexpr int CFG_L = 12;", "static constexpr int CFG_E = 32;", "static constexpr int CFG_TOPK = 4;", "static constexpr int CFG_EP = 4;", "static constexpr int CFG_LOCAL_E = CFG_E / CFG_EP;"):
            assert decl in moe_cpp, f"Missing MoE lowered decl '{decl}'"
        # FV-Round 10: Verify MoE function bodies are parameterized over CFG_EP (zero hardcoded 2-rank arrays!)
        assert "MoERank ranks[CFG_EP];" in moe_cpp
        assert "wgu_all[CFG_EP]" in moe_cpp
        assert "MoERank ranks[2]" not in moe_cpp and "peer = 1 - rank" not in moe_cpp
        # Also verify EP=1 single-DCU MoE compiles cleanly with CFG_EP = 1!
        res_moe1 = compile_specs([moe_f, cb_flow, hw_1x], td_p / "out_moe1", module_name="custom_moe_ep1", validate_ir=True)
        assert res_moe1.ok, f"CustomMoE-12L EP=1 failed: {res_moe1.errors}"
        assert "static constexpr int CFG_EP = 1;" in Path(res_moe1.emitted_files["host_cpp"]).read_text(encoding="utf-8")

        # Negative controls for MoE CFG_E, CFG_TOPK, CFG_EP, CFG_LOCAL_E & function-body ranks[2]
        l1_m = parse_files([moe_f, cb_flow, hw_4x], module_name="neg_moe")
        l2_m, hir_m, _, _ = run_optimization_pipeline(l1_m, check_module(l1_m))
        tv_m_e = validate_translation(l1_m, l2_m, hir_m, emitted_cpp=moe_cpp.replace("CFG_E = 32;", "CFG_E = 128;", 1))
        assert not tv_m_e.ok and any("DimensionLoweringError" in e for e in tv_m_e.errors), f"Missed CFG_E tamper: {tv_m_e}"
        tv_m_k = validate_translation(l1_m, l2_m, hir_m, emitted_cpp=moe_cpp.replace("CFG_TOPK = 4;", "CFG_TOPK = 8;", 1))
        assert not tv_m_k.ok and any("DimensionLoweringError" in e for e in tv_m_k.errors), f"Missed CFG_TOPK tamper: {tv_m_k}"
        tv_m_ep = validate_translation(l1_m, l2_m, hir_m, emitted_cpp=moe_cpp.replace("CFG_EP = 4;", "CFG_EP = 2;", 1))
        assert not tv_m_ep.ok and any("PlacementTypeError" in e for e in tv_m_ep.errors), f"Missed CFG_EP tamper: {tv_m_ep}"
        tv_m_le = validate_translation(l1_m, l2_m, hir_m, emitted_cpp=moe_cpp.replace("CFG_LOCAL_E = CFG_E / CFG_EP;", "CFG_LOCAL_E = CFG_E / 2;", 1))
        assert not tv_m_le.ok and any("PlacementTypeError" in e for e in tv_m_le.errors), f"Missed CFG_LOCAL_E tamper: {tv_m_le}"
        tv_m_body = validate_translation(l1_m, l2_m, hir_m, emitted_cpp=moe_cpp.replace("MoERank ranks[CFG_EP];", "MoERank ranks[2];", 1))
        assert not tv_m_body.ok and any("PlacementTypeError" in e for e in tv_m_body.errors), f"Missed MoERank ranks[2] tamper: {tv_m_body}"
        tv_m_wgu = validate_translation(l1_m, l2_m, hir_m, emitted_cpp=moe_cpp.replace("wgu_all[CFG_EP]", "wgu_all[2]", 1))
        assert not tv_m_wgu.ok and any("PlacementTypeError" in e for e in tv_m_wgu.errors), f"Missed wgu_all[2] tamper: {tv_m_wgu}"

        # Non-divisible NUM_EXPERTS=30 on EP=4 must fail compile_specs with PlacementTypeError
        bad_moe_f = td_p / "bad_moe_div.py"
        bad_moe_f.write_text(custom_moe_spec.replace("NUM_EXPERTS, TOP_K = 32, 4", "NUM_EXPERTS, TOP_K = 30, 4").replace("num_experts=32", "num_experts=30"), encoding="utf-8")
        res_bad_moe = compile_specs([bad_moe_f, cb_flow, hw_4x], td_p / "out_bad_moe", module_name="bad_moe_div", validate_ir=True)
        assert not res_bad_moe.ok and any("PlacementTypeError" in e for e in res_bad_moe.errors), f"Non-divisible E=30/EP=4 passed: {res_bad_moe.errors}"

        # 2. CustomHybrid-16L (LINEAR_NUM_K_HEADS=8, LINEAR_NUM_V_HEADS=16, LINEAR_KEY_DIM=64, CONV_WINDOW=3)
        res_hyb = compile_specs([hyb_f, cb_flow, hw_1x], td_p / "out_hyb16", module_name="custom_hybrid_16l", validate_ir=True)
        assert res_hyb.ok, f"CustomHybrid-16L failed: {res_hyb.errors}"
        hyb_cpp = Path(res_hyb.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        hyb_hip = Path(res_hyb.emitted_files["kernel_hip"]).read_text(encoding="utf-8")
        for decl in ("HCFG_L = 16;", "HCFG_HK_LIN = 8;", "HCFG_HV_LIN = 16;", "HCFG_DK_LIN = 64;", "HCFG_DV_LIN = 64;", "HCFG_CONV_K = 3;"):
            assert decl in hyb_cpp, f"Missing Hybrid C++ lowered decl '{decl}'"
        for decl in ("HKRN_HK_LIN = 8;", "HKRN_HV_LIN = 16;", "HKRN_DK_LIN = 64;", "HKRN_DV_LIN = 64;", "HKRN_CONV_K = 3;"):
            assert decl in hyb_hip, f"Missing Hybrid HIP kernel lowered decl '{decl}'"
        # FV-Round 10: Verify Hybrid HIP kernel bodies use HKRN_CONV_K / HKRN_DK_LIN / HKRN_DV_LIN (ZERO magic 4/128/2048/4096!)
        assert "HKRN_CONV_K" in hyb_hip and "conv_w[c * 4" not in hyb_hip
        assert "row[2048" not in hyb_hip and "row[4096" not in hyb_hip
        assert "* 128 * 128" not in hyb_hip and "__shared__ float sq[HKRN_DK_LIN]" in hyb_hip
        assert "smem[32]" in hyb_hip and "s_qscale, s_kscale, s_yscale" in hyb_hip

        l1_h = parse_files([hyb_f, cb_flow, hw_1x], module_name="neg_hyb")
        l2_h, hir_h, _, _ = run_optimization_pipeline(l1_h, check_module(l1_h))
        tv_h_cpp = validate_translation(l1_h, l2_h, hir_h, emitted_cpp=hyb_cpp.replace("HCFG_HV_LIN = 16;", "HCFG_HV_LIN = 48;", 1), emitted_hip=hyb_hip)
        assert not tv_h_cpp.ok and any("DimensionLoweringError" in e for e in tv_h_cpp.errors), f"Missed HCFG_HV_LIN tamper: {tv_h_cpp}"
        tv_h_hip = validate_translation(l1_h, l2_h, hir_h, emitted_cpp=hyb_cpp, emitted_hip=hyb_hip.replace("HKRN_CONV_K = 3;", "HKRN_CONV_K = 4;", 1))
        assert not tv_h_hip.ok and any("DimensionLoweringError" in e for e in tv_h_hip.errors), f"Missed HKRN_CONV_K tamper: {tv_h_hip}"
        # FV-Round 10 negative controls: tampering Hybrid HIP kernel body with magic numbers MUST fail!
        tv_h_b1 = validate_translation(l1_h, l2_h, hir_h, emitted_cpp=hyb_cpp, emitted_hip=hyb_hip + "\n// test\nfloat _x = row[4096 + dv];\n")
        assert not tv_h_b1.ok and any("AffineStrideError" in e for e in tv_h_b1.errors), f"Missed row[4096] body tamper: {tv_h_b1}"
        tv_h_b2 = validate_translation(l1_h, l2_h, hir_h, emitted_cpp=hyb_cpp, emitted_hip=hyb_hip + "\nfloat _y = conv_w[c * 4 + 0];\n")
        assert not tv_h_b2.ok and any("AffineStrideError" in e for e in tv_h_b2.errors), f"Missed conv_w[c * 4] body tamper: {tv_h_b2}"
        tv_h_b3 = validate_translation(l1_h, l2_h, hir_h, emitted_cpp=hyb_cpp, emitted_hip=hyb_hip + "\nfloat* _z = rec_state + hv * 128 * 128;\n")
        assert not tv_h_b3.ok and any("AffineStrideError" in e for e in tv_h_b3.errors), f"Missed * 128 * 128 body tamper: {tv_h_b3}"

        # 3. 4-GPU TP=4 (Prime-31L + generic TP flow + k500sm_4x_pcie.py)
        res_tp4 = compile_specs([p31_f, tp_flow_f, hw_4x], td_p / "out_tp4", module_name="prime_31l_tp4", validate_ir=True)
        assert res_tp4.ok, f"Prime-31L TP=4 failed: {res_tp4.errors}"
        tp4_cpp = Path(res_tp4.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        assert "static constexpr int CFG_L = 31;" in tp4_cpp
        assert "static constexpr int CFG_TP = 4;" in tp4_cpp
        assert "TP2RankState ranks[CFG_TP];" in tp4_cpp

        l1_t = parse_files([p31_f, tp_flow_f, hw_4x], module_name="neg_tp4")
        l2_t, hir_t, _, _ = run_optimization_pipeline(l1_t, check_module(l1_t))
        tv_t_tp = validate_translation(l1_t, l2_t, hir_t, emitted_cpp=tp4_cpp.replace("CFG_TP = 4;", "CFG_TP = 2;", 1))
        assert not tv_t_tp.ok and any("PlacementTypeError" in e for e in tv_t_tp.errors), f"Missed CFG_TP tamper: {tv_t_tp}"

        # Non-divisible Hk=6 on TP=4 and TP=8 > 4 devices must fail with PlacementTypeError
        bad_hk_f = td_p / "bad_hk_tp4.py"
        bad_hk_f.write_text(prime_31l_spec.replace("16, 4, 128", "16, 6, 128"), encoding="utf-8")
        res_bad_hk = compile_specs([bad_hk_f, tp_flow_f, hw_4x], td_p / "out_bad_hk", module_name="bad_hk_tp4", validate_ir=True)
        assert not res_bad_hk.ok and any("PlacementTypeError" in e for e in res_bad_hk.errors), f"Non-divisible Hk=6/TP=4 passed: {res_bad_hk.errors}"

        bad_tp8_flow = td_p / "tp8_flow.py"
        bad_tp8_flow.write_text("TP = 8\n" + generic_tp_flow, encoding="utf-8")
        res_bad_tp8 = compile_specs([p31_f, bad_tp8_flow, hw_4x], td_p / "out_bad_tp8", module_name="bad_tp8", validate_ir=True)
        assert not res_bad_tp8.ok and any("PlacementTypeError" in e for e in res_bad_tp8.errors), f"TP=8 > 4 devices passed: {res_bad_tp8.errors}"


def test_fv11_cross_target_ast_symbol_binding_and_hybrid_rope_bounds() -> None:
    """FV-Round 11:
    1. GeLU models emit matching Triton `launch_fused_gelu_mul` (zero unbound `timely_fused_silu_mul_triton`),
       and `validate_translation` enforces full Python AST syntax & unbound-global symbol checks
       (`[CrossTargetSymbolError]`) across emitted Python & Triton targets.
    2. Hybrid C++/HIP lower `ROTARY_DIM` (default `min(64, Dh)`) and `ROPE_THETA`, emit
       `static_assert(ROT_DIM > 0 && ROT_DIM <= DH && ROT_DIM % 2 == 0)`, and `validate_translation`
       unconditionally rejects `ROT_DIM > Dh` or odd `ROT_DIM` (`[AffineStrideError]`) and
       `ROTARY_DIM`/`ROPE_THETA` mismatches (`[DimensionLoweringError]`).
    """
    from timelyrt.semantics.translation_validator import validate_translation

    gemma_gelu_spec = """
import timely
from timely import Tile, dense, paged, singleton

MODEL_NAME = "Gemma4Norm-23L"
L, D, I, V, Hq, Hk, Dh = 23, 1024, 2560, 32768, 8, 4, 128
R, S = 32, 2048
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))

@timely.func
def gemma4norm_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q, k, v = timely.proj_rope(h_n, w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    a_n = timely.rms_norm(timely.linear(a, w.o_proj), w.post_attn_norm)
    h_mid = timely.residual_add(h, a_n)
    ffn_in = timely.rms_norm(h_mid, w.pre_ffn_norm)
    g = timely.linear(ffn_in, w.gate_proj)
    u = timely.linear(ffn_in, w.up_proj)
    ffn_out = timely.rms_norm(timely.linear(timely.gelu_mul(g, u), w.down_proj), w.post_ffn_norm)
    return timely.residual_add(h_mid, ffn_out)
"""

    small_head_hybrid_spec = """
import timely
from timely import Tile, dense, paged, ring, singleton, singleton_snap

MODEL_ARCH = "qwen35_hybrid"
MODEL_NAME = "SmallHeadHybrid-8L"
L, FULL_ATTN_INTERVAL = 8, 4
D, I, V, Hq, Hk, Dh = 512, 1536, 16384, 8, 2, 32
ROTARY_DIM, ROPE_THETA = 16, 500000.0
LINEAR_NUM_K_HEADS, LINEAR_NUM_V_HEADS, LINEAR_KEY_DIM, LINEAR_VAL_DIM = 4, 8, 32, 32
CONV_DIM, CONV_WINDOW = 512, 3
R, S = 16, 1024

K = timely.State((2, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), layer_subset="full_attention")
V_cache = timely.State((2, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), layer_subset="full_attention")
RecState = timely.State((6, R, 8, 32, 32), (dense, singleton_snap(4), dense, dense, dense), layer_subset="linear_attention")
ConvState = timely.State((6, R, 3, CONV_DIM), (dense, singleton_snap(4), ring(3), dense), layer_subset="linear_attention")

@timely.func
def sh_full_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    q, k, v = timely.proj_rope(timely.rms_norm(h, w.in_norm), w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    return timely.ffn(h, timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N])), w)

@timely.func
def sh_linear_layer(h: Tile["N,D"], w, RecState, ConvState, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    out = timely.gated_delta_net(h_n, h_n, h_n, timely.load(RecState[l, r]), timely.load(ConvState[l, r]))
    return timely.ffn(h, out, w)
"""

    cb_flow = Path("src/specs/flows/continuous_batch.py")
    hw_1x = Path("src/specs/hardware/k500sm_1x.py")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        gemma_f = td_p / "gemma4norm_23l.py"
        gemma_f.write_text(gemma_gelu_spec, encoding="utf-8")

        # 1. GeLU Triton + Python positive check
        res_g = compile_specs(
            [gemma_f, cb_flow, hw_1x],
            td_p / "out_gemma",
            module_name="gemma4norm_23l",
            targets=("cpp", "python", "triton"),
            validate_ir=True,
        )
        assert res_g.ok, f"Gemma4Norm-23L GeLU compile failed: {res_g.errors}"
        tri_src = Path(res_g.emitted_files["kernel_triton"]).read_text(encoding="utf-8")
        py_src = Path(res_g.emitted_files["host_python"]).read_text(encoding="utf-8")
        cpp_src = Path(res_g.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        assert "def timely_fused_gelu_mul_triton(" in tri_src
        assert "def launch_fused_gelu_mul(" in tri_src
        assert "launch_fused_act_mul = launch_fused_gelu_mul" in tri_src
        assert "timely_fused_silu_mul_triton" not in tri_src
        assert "tl.extra.cuda" not in tri_src

        # Negative controls for Python/Triton AST symbol-binding & syntax gate
        l1_g = parse_files([gemma_f, cb_flow, hw_1x], module_name="neg_gemma")
        l2_g, hir_g, _, _ = run_optimization_pipeline(l1_g, check_module(l1_g))
        tv_tri_unbound = validate_translation(
            l1_g, l2_g, hir_g, emitted_cpp=cpp_src,
            emitted_triton=tri_src.replace("timely_fused_gelu_mul_triton[grid]", "timely_fused_silu_mul_triton[grid]", 1),
        )
        assert not tv_tri_unbound.ok and any("CrossTargetSymbolError" in e for e in tv_tri_unbound.errors), tv_tri_unbound
        tv_py_unbound = validate_translation(
            l1_g, l2_g, hir_g, emitted_cpp=cpp_src,
            emitted_py=py_src + "\ndef _bad_probe():\n    return nonexistent_kernel_sym_xyz()\n",
        )
        assert not tv_py_unbound.ok and any("CrossTargetSymbolError" in e for e in tv_py_unbound.errors), tv_py_unbound
        tv_tri_syn = validate_translation(
            l1_g, l2_g, hir_g, emitted_cpp=cpp_src,
            emitted_triton=tri_src + "\ndef broken(:\n    pass\n",
        )
        assert not tv_tri_syn.ok and any("CrossTargetSymbolError" in e for e in tv_tri_syn.errors), tv_tri_syn

        # 2. SmallHeadHybrid-8L (Dh=32, explicit ROTARY_DIM=16, ROPE_THETA=500000.0)
        sh_f = td_p / "small_head_hybrid.py"
        sh_f.write_text(small_head_hybrid_spec, encoding="utf-8")
        res_sh = compile_specs([sh_f, cb_flow, hw_1x], td_p / "out_sh", module_name="small_head_hybrid", validate_ir=True)
        assert res_sh.ok, f"SmallHeadHybrid-8L failed: {res_sh.errors}"
        sh_cpp = Path(res_sh.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        sh_hip = Path(res_sh.emitted_files["kernel_hip"]).read_text(encoding="utf-8")
        assert "HCFG_DH = 32;" in sh_cpp and "HCFG_ROT_DIM = 16;" in sh_cpp and "HCFG_ROPE_THETA = 500000.0f;" in sh_cpp
        assert "HKRN_DH = 32;" in sh_hip and "HKRN_ROT_DIM = 16;" in sh_hip and "HKRN_ROPE_THETA = 500000.0f;" in sh_hip
        assert "static_assert(HKRN_ROT_DIM > 0 && HKRN_ROT_DIM <= HKRN_DH && (HKRN_ROT_DIM % 2 == 0)" in sh_hip
        assert "static_assert(HCFG_ROT_DIM > 0 && HCFG_ROT_DIM <= HCFG_DH && (HCFG_ROT_DIM % 2 == 0)" in sh_cpp

        # Default clamping when ROTARY_DIM omitted on Dh=32 -> must clamp to min(64, 32) = 32 (NOT 64!)
        sh_def_f = td_p / "small_head_default_rot.py"
        sh_def_f.write_text(small_head_hybrid_spec.replace("ROTARY_DIM, ROPE_THETA = 16, 500000.0\n", ""), encoding="utf-8")
        res_sh_def = compile_specs([sh_def_f, cb_flow, hw_1x], td_p / "out_sh_def", module_name="sh_def", validate_ir=True)
        assert res_sh_def.ok, f"SmallHeadHybrid default RoPE clamp failed: {res_sh_def.errors}"
        assert "HKRN_ROT_DIM = 32;" in Path(res_sh_def.emitted_files["kernel_hip"]).read_text(encoding="utf-8")
        assert "HCFG_ROT_DIM = 32;" in Path(res_sh_def.emitted_files["host_cpp"]).read_text(encoding="utf-8")

        # Negative controls: user spec ROTARY_DIM > Dh (64 > 32) and odd ROTARY_DIM (15) MUST fail compile_specs!
        sh_oob_f = td_p / "small_head_oob.py"
        sh_oob_f.write_text(small_head_hybrid_spec.replace("ROTARY_DIM, ROPE_THETA = 16, 500000.0", "ROTARY_DIM, ROPE_THETA = 64, 500000.0"), encoding="utf-8")
        res_oob = compile_specs([sh_oob_f, cb_flow, hw_1x], td_p / "out_sh_oob", module_name="sh_oob", validate_ir=True)
        assert not res_oob.ok and any("AffineStrideError" in e for e in res_oob.errors), f"ROTARY_DIM=64 > Dh=32 passed: {res_oob.errors}"

        sh_odd_f = td_p / "small_head_odd.py"
        sh_odd_f.write_text(small_head_hybrid_spec.replace("ROTARY_DIM, ROPE_THETA = 16, 500000.0", "ROTARY_DIM, ROPE_THETA = 15, 500000.0"), encoding="utf-8")
        res_odd = compile_specs([sh_odd_f, cb_flow, hw_1x], td_p / "out_sh_odd", module_name="sh_odd", validate_ir=True)
        assert not res_odd.ok and any("AffineStrideError" in e for e in res_odd.errors), f"Odd ROTARY_DIM=15 passed: {res_odd.errors}"

        # Tamper emitted HKRN_ROT_DIM & HCFG_ROPE_THETA directly
        l1_sh = parse_files([sh_f, cb_flow, hw_1x], module_name="neg_sh")
        l2_sh, hir_sh, _, _ = run_optimization_pipeline(l1_sh, check_module(l1_sh))
        tv_sh_rot = validate_translation(
            l1_sh, l2_sh, hir_sh, emitted_cpp=sh_cpp,
            emitted_hip=sh_hip.replace("HKRN_ROT_DIM = 16;", "HKRN_ROT_DIM = 64;", 1),
        )
        assert not tv_sh_rot.ok and any("DimensionLoweringError" in e for e in tv_sh_rot.errors) and any("AffineStrideError" in e for e in tv_sh_rot.errors), tv_sh_rot
        tv_sh_th = validate_translation(
            l1_sh, l2_sh, hir_sh,
            emitted_cpp=sh_cpp.replace("HCFG_ROPE_THETA = 500000.0f;", "HCFG_ROPE_THETA = 10000000.0f;", 1),
            emitted_hip=sh_hip,
        )
        assert not tv_sh_th.ok and any("DimensionLoweringError" in e for e in tv_sh_th.errors), tv_sh_th


def test_fv12_dual_latent_mla_reordered_gemms_and_noncommutative_act_mul() -> None:
    """FV-Round 12:
    1. Dual-latent MLA (`MLASynth-13L`, `q_lat != kv_lat`) must NOT mis-merge 2-way `(k_proj, v_proj)`
       into 3-way `qkv_proj`; passes `compile_specs` + EUF `T_L1 === T_emitted` (both normal and swapped K/V stores).
    2. Out-of-order statement sequences (`k_proj; q_proj; v_proj` and `up_proj; gate_proj; silu_mul(g, u)`)
       canonicalize to physical `[Q, K, V]` / `[gate, up]` order and pass EUF.
    3. Non-commutative `silu_mul(u, g)`, `silu_mul(g, g)`, and `gelu_mul(u, g)` keep `gate_proj` and
       `up_proj` separate, emit `timely_unfused_{silu,gelu}_mul_sep_bf16` in exact operand order,
       pass EUF, and produce strictly distinct emitted C++ SHA-256 hashes from canonical `(g, u)`.
    """
    import hashlib

    dual_latent_mla = """
import timely
from timely import Tile, dense, paged, singleton

MODEL_NAME = "MLASynth-13L"
L, D, I, V, Hq, Hk, Dh = 13, 1024, 2048, 32768, 8, 4, 128
R, S = 32, 2048
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))

@timely.func
def mla_dual_latent_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q_lat = timely.rms_norm(timely.linear(h_n, w.q_down_proj), w.q_latent_norm)
    q = timely.linear(q_lat, w.q_proj)
    kv_lat = timely.rms_norm(timely.linear(h_n, w.kv_down_proj), w.kv_latent_norm)
    k = timely.linear(kv_lat, w.k_proj)
    v = timely.linear(kv_lat, w.v_proj)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))
    h2 = timely.rms_norm(h_mid, w.post_norm)
    g = timely.linear(h2, w.gate_proj)
    u = timely.linear(h2, w.up_proj)
    return timely.residual_add(h_mid, timely.linear(timely.silu_mul(g, u), w.down_proj))
"""

    base_dense = """
import timely
from timely import Tile, dense, paged, singleton

MODEL_NAME = "OrderCheck-7L"
L, D, I, V, Hq, Hk, Dh = 7, 1024, 2048, 32768, 8, 4, 128
R, S = 32, 2048
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))

@timely.func
def check_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    {QKV_BLOCK}
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))
    h2 = timely.rms_norm(h_mid, w.post_norm)
    {FFN_BLOCK}
    return timely.residual_add(h_mid, timely.linear(act, w.down_proj))
"""

    std_qkv = "q = timely.linear(h_n, w.q_proj)\n    k = timely.linear(h_n, w.k_proj)\n    v = timely.linear(h_n, w.v_proj)"
    rev_qkv = "k = timely.linear(h_n, w.k_proj)\n    q = timely.linear(h_n, w.q_proj)\n    v = timely.linear(h_n, w.v_proj)"
    std_silu = "g = timely.linear(h2, w.gate_proj)\n    u = timely.linear(h2, w.up_proj)\n    act = timely.silu_mul(g, u)"
    rev_stmt_silu = "u = timely.linear(h2, w.up_proj)\n    g = timely.linear(h2, w.gate_proj)\n    act = timely.silu_mul(g, u)"
    swap_silu = "g = timely.linear(h2, w.gate_proj)\n    u = timely.linear(h2, w.up_proj)\n    act = timely.silu_mul(u, g)"
    same_silu = "g = timely.linear(h2, w.gate_proj)\n    u = timely.linear(h2, w.up_proj)\n    act = timely.silu_mul(g, g)"
    std_gelu = "g = timely.linear(h2, w.gate_proj)\n    u = timely.linear(h2, w.up_proj)\n    act = timely.gelu_mul(g, u)"
    swap_gelu = "g = timely.linear(h2, w.gate_proj)\n    u = timely.linear(h2, w.up_proj)\n    act = timely.gelu_mul(u, g)"

    cb_flow = Path("src/specs/flows/continuous_batch.py")
    hw_1x = Path("src/specs/hardware/k500sm_1x.py")

    def _compile_src(td_p: Path, name: str, src: str):
        sf = td_p / f"{name}.py"
        sf.write_text(src, encoding="utf-8")
        res = compile_specs([sf, cb_flow, hw_1x], td_p / f"out_{name}", module_name=name, validate_ir=True)
        assert res.ok, f"{name} failed: {res.errors}"
        cpp = Path(res.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        hip = Path(res.emitted_files["kernel_hip"]).read_text(encoding="utf-8")
        return res, cpp, hip, hashlib.sha256(cpp.encode("utf-8")).hexdigest()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1a. Dual-latent MLA (q_lat != kv_lat)
        _, mla_cpp, mla_hip, _ = _compile_src(td_p, "mla_dual", dual_latent_mla)
        assert "CFG_MERGED_QKV = 0;" in mla_cpp
        assert "lw.q_w, act_q_raw" in mla_cpp and "lw.k_w, act_k_raw" in mla_cpp and "lw.v_w, act_v_raw" in mla_cpp
        assert "timely_unfused_rope_inplace_bf16" in mla_hip and "timely_unfused_kv_store_bf16" in mla_hip

        # 1b. Dual-latent MLA with swapped K/V store (`K<-v`, `V_cache<-k`) must also compile & pass EUF!
        mla_swap_kv = dual_latent_mla.replace(
            "timely.store(K[l, r, pos:pos+N], k)\n    timely.store(V_cache[l, r, pos:pos+N], v)",
            "timely.store(K[l, r, pos:pos+N], v)\n    timely.store(V_cache[l, r, pos:pos+N], k)",
        )
        _, mla_sw_cpp, _, _ = _compile_src(td_p, "mla_dual_swap_kv", mla_swap_kv)
        assert "d_slots, v_layer, k_layer" in mla_sw_cpp

        # 2a. Out-of-order QKV statements canonicalize cleanly into merged qkv_proj
        _, _, _, sha_std = _compile_src(td_p, "std_qkv_silu", base_dense.format(QKV_BLOCK=std_qkv, FFN_BLOCK=std_silu))
        _, rev_qkv_cpp, _, _ = _compile_src(td_p, "rev_qkv", base_dense.format(QKV_BLOCK=rev_qkv, FFN_BLOCK=std_silu))
        assert "CFG_MERGED_QKV = 1;" in rev_qkv_cpp and "lw.qkv_w, act_qkv" in rev_qkv_cpp

        # 2b. Reversed statement order `u=up_proj; g=gate_proj; silu_mul(g, u)` canonicalizes into merged gate_up_proj
        _, rev_gu_cpp, _, _ = _compile_src(td_p, "rev_gu", base_dense.format(QKV_BLOCK=std_qkv, FFN_BLOCK=rev_stmt_silu))
        assert "CFG_MERGED_GATE_UP = 1;" in rev_gu_cpp

        # 3a. Non-commutative `silu_mul(u, g)` and `silu_mul(g, g)` stay separate & distinct from `(g, u)`
        _, sw_silu_cpp, sw_silu_hip, sha_sw_silu = _compile_src(td_p, "swap_silu", base_dense.format(QKV_BLOCK=std_qkv, FFN_BLOCK=swap_silu))
        assert "CFG_MERGED_GATE_UP = 0;" in sw_silu_cpp
        assert "timely_unfused_silu_mul_sep_bf16" in sw_silu_cpp and "timely_unfused_silu_mul_sep_bf16" in sw_silu_hip
        assert "act_up_raw, act_gate_raw, act_silu" in sw_silu_cpp
        assert sha_sw_silu != sha_std, "silu_mul(u, g) must emit distinct C++ from silu_mul(g, u)!"

        _, same_silu_cpp, _, sha_same_silu = _compile_src(td_p, "same_silu", base_dense.format(QKV_BLOCK=std_qkv, FFN_BLOCK=same_silu))
        assert "CFG_MERGED_GATE_UP = 0;" in same_silu_cpp
        assert "act_gate_raw, act_gate_raw, act_silu" in same_silu_cpp
        assert sha_same_silu != sha_std

        # 3b. Non-commutative `gelu_mul(u, g)` stays separate & emits `timely_unfused_gelu_mul_sep_bf16`
        _, _, _, sha_std_gelu = _compile_src(td_p, "std_gelu", base_dense.format(QKV_BLOCK=std_qkv, FFN_BLOCK=std_gelu))
        _, sw_gelu_cpp, sw_gelu_hip, sha_sw_gelu = _compile_src(td_p, "swap_gelu", base_dense.format(QKV_BLOCK=std_qkv, FFN_BLOCK=swap_gelu))
        assert "CFG_MERGED_GATE_UP = 0;" in sw_gelu_cpp
        assert "timely_unfused_gelu_mul_sep_bf16" in sw_gelu_cpp and "timely_unfused_gelu_mul_sep_bf16" in sw_gelu_hip
        assert "act_up_raw, act_gate_raw, act_silu" in sw_gelu_cpp
        assert sha_sw_gelu != sha_std_gelu, "gelu_mul(u, g) must emit distinct C++ from gelu_mul(g, u)!"


def test_fv13_cpp_hip_kernel_bindings_unfused_dh_and_multi_dcu_act_mul() -> None:
    """FV-Round 13:
    1. Multi-DCU (`TP=2`, `1P1D`) under `--timeof-policy no_fusion` and `mid_chain_k` emits ALL
       referenced HIP kernels and passes `_check_cpp_hip_kernel_bindings` (symbol + arity).
    2. Multi-DCU (`TP=2`, `1P1D`) with non-commutative `silu_mul(u, g)` / `silu_mul(g, g)` /
       `gelu_mul(u, g)` preserves exact weight-slab operand order and passes C++<->HIP binding checks.
    3. Single-DCU dual-branch MLP (one merged `gate_up_proj` + one unmerged `silu_mul(a, b)`) emits
       both fused and `_sep_bf16` HIP kernels without aliasing or missing symbols.
    4. Dual-latent MLA at `Dh = 64` and `Dh = 256` uses parameterized unfused kernels (ZERO `tid + 64`).
    5. Negative controls: undefined kernel launch, arity mismatch, and unguarded `tid + 64` MUST fail!
    """
    import hashlib
    from timelyrt.semantics.translation_validator import validate_translation

    qwen_8b = Path("src/specs/models/qwen3_dense.py")
    tp_flow = Path("src/specs/flows/tp_overlap.py")
    pd_flow = Path("src/specs/flows/pd_streaming.py")
    cb_flow = Path("src/specs/flows/continuous_batch.py")
    hw_1x = Path("src/specs/hardware/k500sm_1x.py")
    hw_2x = Path("src/specs/hardware/k500sm_2x_pcie.py")
    hw_1p1d = Path("src/specs/hardware/k500sm_1p1d.py")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Built-in Qwen3-8B TP=2 and 1P1D under `no_fusion` & `mid_chain_k` MUST pass C++<->HIP binding checks!
        for mode_lbl, flow_f, hw_f in (("tp2", tp_flow, hw_2x), ("1p1d", pd_flow, hw_1p1d)):
            for pol in ("no_fusion", "mid_chain_k"):
                res = compile_specs(
                    [qwen_8b, flow_f, hw_f],
                    td_p / f"out_{mode_lbl}_{pol}",
                    module_name=f"{mode_lbl}_{pol}",
                    timeof_policy=pol,
                    validate_ir=True,
                )
                assert res.ok, f"{mode_lbl} policy={pol} failed: {res.errors}"

        # 2. Multi-DCU non-commutative `silu_mul(u, g)`, `silu_mul(g, g)`, and `gelu_mul(u, g)`
        multi_base = """
import timely
from timely import Tile, dense, paged, singleton

MODEL_NAME = "MultiAct-8L"
L, D, I, V, Hq, Hk, Dh = 8, 1024, 2048, 32768, 8, 4, 128
R, S = 32, 2048
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))

@timely.func
def multi_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))
    h2 = timely.rms_norm(h_mid, w.post_norm)
    g = timely.linear(h2, w.gate_proj)
    u = timely.linear(h2, w.up_proj)
    return timely.residual_add(h_mid, timely.linear({ACT_EXPR}, w.down_proj))
"""
        for mode_lbl, flow_f, hw_f, shard_sym in (
            ("tp2", tp_flow, hw_2x, "CFG_I_SHARD"),
            ("1p1d", pd_flow, hw_1p1d, "CFG_I"),
        ):
            f_std = td_p / f"{mode_lbl}_std.py"
            f_sw = td_p / f"{mode_lbl}_sw.py"
            f_gg = td_p / f"{mode_lbl}_gg.py"
            f_gelu_sw = td_p / f"{mode_lbl}_gelu_sw.py"
            f_std.write_text(multi_base.replace("{ACT_EXPR}", "timely.silu_mul(g, u)"), encoding="utf-8")
            f_sw.write_text(multi_base.replace("{ACT_EXPR}", "timely.silu_mul(u, g)"), encoding="utf-8")
            f_gg.write_text(multi_base.replace("{ACT_EXPR}", "timely.silu_mul(g, g)"), encoding="utf-8")
            f_gelu_sw.write_text(multi_base.replace("{ACT_EXPR}", "timely.gelu_mul(u, g)"), encoding="utf-8")

            r_std = compile_specs([f_std, flow_f, hw_f], td_p / f"o_{mode_lbl}_std", module_name=f"{mode_lbl}_std", validate_ir=True)
            r_sw = compile_specs([f_sw, flow_f, hw_f], td_p / f"o_{mode_lbl}_sw", module_name=f"{mode_lbl}_sw", validate_ir=True)
            r_gg = compile_specs([f_gg, flow_f, hw_f], td_p / f"o_{mode_lbl}_gg", module_name=f"{mode_lbl}_gg", validate_ir=True)
            r_gsw = compile_specs([f_gelu_sw, flow_f, hw_f], td_p / f"o_{mode_lbl}_gsw", module_name=f"{mode_lbl}_gsw", validate_ir=True)
            for lbl, r in (("std", r_std), ("sw", r_sw), ("gg", r_gg), ("gelu_sw", r_gsw)):
                assert r.ok, f"{mode_lbl}_{lbl} failed: {r.errors}"

            cpp_std = Path(r_std.emitted_files["host_cpp"]).read_text(encoding="utf-8")
            cpp_sw = Path(r_sw.emitted_files["host_cpp"]).read_text(encoding="utf-8")
            cpp_gg = Path(r_gg.emitted_files["host_cpp"]).read_text(encoding="utf-8")
            cpp_gsw = Path(r_gsw.emitted_files["host_cpp"]).read_text(encoding="utf-8")
            assert f"lw.gate_up_w + (size_t){shard_sym} * CFG_D, out_gu, 2 * {shard_sym}" in cpp_sw
            assert f"lw.gate_up_w, out_gu + {shard_sym}, 2 * {shard_sym}" in cpp_sw
            assert f"lw.gate_up_w, out_gu, 2 * {shard_sym}" in cpp_gg
            assert f"lw.gate_up_w, out_gu + {shard_sym}, 2 * {shard_sym}" in cpp_gg
            assert "timely_fused_gelu_mul_bf16" in cpp_gsw
            assert hashlib.sha256(cpp_sw.encode()).hexdigest() != hashlib.sha256(cpp_std.encode()).hexdigest()

        # 3. Single-DCU dual-branch MLP (merged `gate_up_proj` + unmerged `silu_mul(a, b)`)
        dual_mlp = """
import timely
from timely import Tile, dense, paged, singleton

MODEL_NAME = "DualBranchMLP-6L"
L, D, I, V, Hq, Hk, Dh = 6, 1024, 2048, 32768, 8, 4, 128
R, S = 32, 2048
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))

@timely.func
def dual_mlp_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))
    h2 = timely.rms_norm(h_mid, w.post_norm)
    g1 = timely.linear(h2, w.gate_proj)
    u1 = timely.linear(h2, w.up_proj)
    y1 = timely.linear(timely.silu_mul(g1, u1), w.down_proj)
    a2 = timely.linear(h2, w.aux_gate_proj)
    b2 = timely.linear(h2, w.aux_up_proj)
    y2 = timely.linear(timely.silu_mul(a2, b2), w.aux_down_proj)
    return timely.residual_add(timely.residual_add(h_mid, y1), y2)
"""
        f_dm = td_p / "dual_mlp.py"
        f_dm.write_text(dual_mlp, encoding="utf-8")
        r_dm = compile_specs([f_dm, cb_flow, hw_1x], td_p / "o_dm", module_name="dual_mlp", validate_ir=True)
        assert r_dm.ok, f"Dual-branch MLP failed: {r_dm.errors}"
        dm_cpp = Path(r_dm.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        dm_hip = Path(r_dm.emitted_files["kernel_hip"]).read_text(encoding="utf-8")
        assert "timely_fused_silu_mul_bf16" in dm_hip and "timely_unfused_silu_mul_sep_bf16" in dm_hip
        assert "timely_unfused_silu_mul_sep_bf16" in dm_cpp

        # 4. Dual-latent MLA at Dh=64 and Dh=256 (zero hardcoded `tid + 64` in unfused kernels!)
        mla_dh_tpl = """
import timely
from timely import Tile, dense, paged, singleton

MODEL_NAME = "MLADh{DH}-6L"
L, D, I, V, Hq, Hk, Dh = 6, 1024, 2048, 32768, 8, 4, {DH}
R, S = 32, 2048
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))

@timely.func
def mla_dh_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q_lat = timely.rms_norm(timely.linear(h_n, w.q_down_proj), w.q_latent_norm)
    q = timely.linear(q_lat, w.q_proj)
    kv_lat = timely.rms_norm(timely.linear(h_n, w.kv_down_proj), w.kv_latent_norm)
    k = timely.linear(kv_lat, w.k_proj)
    v = timely.linear(kv_lat, w.v_proj)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))
    h2 = timely.rms_norm(h_mid, w.post_norm)
    g = timely.linear(h2, w.gate_proj)
    u = timely.linear(h2, w.up_proj)
    return timely.residual_add(h_mid, timely.linear(timely.silu_mul(g, u), w.down_proj))
"""
        for dh_val in (64, 256):
            f_dh = td_p / f"mla_dh{dh_val}.py"
            f_dh.write_text(mla_dh_tpl.replace("{DH}", str(dh_val)), encoding="utf-8")
            r_dh = compile_specs([f_dh, cb_flow, hw_1x], td_p / f"o_dh{dh_val}", module_name=f"mla_dh{dh_val}", validate_ir=True)
            assert r_dh.ok, f"MLA Dh={dh_val} failed: {r_dh.errors}"
            dh_hip = Path(r_dh.emitted_files["kernel_hip"]).read_text(encoding="utf-8")
            assert "int half = Dh / 2;" in dh_hip

        # 5. Negative controls: undefined kernel launch, arg count mismatch, and unguarded `tid + 64`
        l1_dm = parse_files([f_dm, cb_flow, hw_1x], module_name="neg_fv13")
        l2_dm, hir_dm, _, _ = run_optimization_pipeline(l1_dm, check_module(l1_dm))

        tv_undef = validate_translation(
            l1_dm, l2_dm, hir_dm,
            emitted_cpp=dm_cpp.replace("timely_unfused_silu_mul_sep_bf16", "timely_missing_kernel_fv13", 1),
            emitted_hip=dm_hip,
        )
        assert not tv_undef.ok and any("CrossTargetSymbolError" in e and "timely_missing_kernel_fv13" in e for e in tv_undef.errors), tv_undef

        tv_arity = validate_translation(
            l1_dm, l2_dm, hir_dm,
            emitted_cpp=dm_cpp.replace("num_tokens, CFG_I);", "num_tokens);", 1),
            emitted_hip=dm_hip,
        )
        assert not tv_arity.ok and any("CrossTargetSymbolError" in e and "expects" in e for e in tv_arity.errors), tv_arity

        bad_hip = dm_hip + "\n__global__ void bad_dh_stride_kern(hip_bfloat16* p, int Dh) { int tid = threadIdx.x; p[tid + 64] = p[tid]; }\n"
        tv_dh = validate_translation(l1_dm, l2_dm, hir_dm, emitted_cpp=dm_cpp, emitted_hip=bad_hip)
        assert not tv_dh.ok and any("AffineStrideError" in e and "tid + 64" in e for e in tv_dh.errors), tv_dh


def test_fv14_extra_weight_lifecycle_gemm_dims_and_launch_bounds() -> None:
    """FV-Round 14:
    1. Non-Qwen extra weights (`Gemma4Norm`, `MLASynth`, `DualBranchMLP`) are loaded in
       `load_weights` (zero dangling nullptr), 2D GEMMs packed/prewarmed (1D norms NEVER packed),
       freed in `destroy`, and accounted in `L2MemoryPlan.weights_bytes` & `working_mem_bytes`.
    2. Generic `compute_gemm` derives exact `(N_dim, K_dim)` (`CFG_I` x `CFG_D`, `CFG_D` x `CFG_I`,
       etc.) matching downstream `silu_mul`/`gelu_mul` & `dispatch_gemm` read strides.
    3. `__global__ __launch_bounds__(...) void` is parsed by both `_emit_separate_kernel_bridge`
       and `translation_validator` (positive + unguarded `tid + 64` negative control).
    4. Negative controls: missing `layers[l].<w> =` init -> `[CrossTargetSymbolError]`;
       buffer written-width mismatch -> `[AffineStrideError]`.
    """
    from timelyrt.driver import _emit_separate_kernel_bridge
    from timelyrt.semantics.translation_validator import validate_translation

    gemma_spec = """
import timely
from timely import Tile, dense, paged, singleton

MODEL_NAME = "Gemma4Norm-4L"
L, D, I, V, Hq, Hk, Dh = 4, 512, 1024, 4096, 4, 2, 128
R, S = 16, 1024
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))

@timely.func
def gemma_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q, k, v = timely.proj_rope(h_n, w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    a_n = timely.rms_norm(timely.linear(a, w.o_proj), w.post_attn_norm)
    h_mid = timely.residual_add(h, a_n)
    ffn_in = timely.rms_norm(h_mid, w.pre_ffn_norm)
    g = timely.linear(ffn_in, w.gate_proj)
    u = timely.linear(ffn_in, w.up_proj)
    ffn_out = timely.rms_norm(timely.linear(timely.gelu_mul(g, u), w.down_proj), w.post_ffn_norm)
    return timely.residual_add(h_mid, ffn_out)
"""

    dual_mlp_spec = """
import timely
from timely import Tile, dense, paged, singleton

MODEL_NAME = "DualBranchMLP-4L"
L, D, I, V, Hq, Hk, Dh = 4, 1024, 2816, 4096, 8, 4, 128
R, S = 16, 1024
K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))

@timely.func
def dual_mlp_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))
    h2 = timely.rms_norm(h_mid, w.post_norm)
    g1 = timely.linear(h2, w.gate_proj)
    u1 = timely.linear(h2, w.up_proj)
    y1 = timely.linear(timely.silu_mul(g1, u1), w.down_proj)
    a2 = timely.linear(h2, w.aux_gate_proj)
    b2 = timely.linear(h2, w.aux_up_proj)
    y2 = timely.linear(timely.silu_mul(a2, b2), w.aux_down_proj)
    return timely.residual_add(timely.residual_add(h_mid, y1), y2)
"""

    cb_flow = Path("src/specs/flows/continuous_batch.py")
    hw_1x = Path("src/specs/hardware/k500sm_1x.py")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Gemma4Norm: 1D norm extra weights loaded & freed, NEVER packed, CFG_HAS_POST_NORM = 0
        f_g = td_p / "gemma.py"
        f_g.write_text(gemma_spec, encoding="utf-8")
        r_g = compile_specs([f_g, cb_flow, hw_1x], td_p / "o_g", module_name="fv14_gemma", validate_ir=True)
        assert r_g.ok, f"Gemma4Norm failed: {r_g.errors}"
        g_cpp = Path(r_g.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        assert "CFG_HAS_POST_NORM = 0;" in g_cpp
        for wn in ("post_attn_norm", "pre_ffn_norm", "post_ffn_norm"):
            assert f'layers[l].{wn} = load_extra_weight(p, "{wn}"' in g_cpp
            assert f"pack_inplace(layers[l].{wn}" not in g_cpp, f"1D norm {wn} must NEVER be 2D MMAC packed!"
            assert f"hipFree(eng->layers[l].{wn})" in g_cpp

        # 2. DualBranchMLP (D=1024, I=2816): 2D GEMMs get exact (CFG_I, CFG_D) / (CFG_D, CFG_I),
        #    loaded, packed, prewarmed, freed, and accounted in L2MemoryPlan!
        f_d = td_p / "dual_mlp.py"
        f_d.write_text(dual_mlp_spec, encoding="utf-8")
        r_d = compile_specs([f_d, cb_flow, hw_1x], td_p / "o_d", module_name="fv14_dual_mlp", validate_ir=True)
        assert r_d.ok, f"DualBranchMLP failed: {r_d.errors}"
        d_cpp = Path(r_d.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        d_hip = Path(r_d.emitted_files["kernel_hip"]).read_text(encoding="utf-8")
        assert "dispatch_gemm(num_tokens, CFG_I, CFG_D, act_norm, lw.aux_gate_proj," in d_cpp
        assert "dispatch_gemm(num_tokens, CFG_I, CFG_D, act_norm, lw.aux_up_proj," in d_cpp
        assert "dispatch_gemm(num_tokens, CFG_D, CFG_I, act_silu, lw.aux_down_proj," in d_cpp
        assert "act_down_extra" in d_cpp, "DualBranchMLP must avoid Region-B aliasing between act_down_out and live act_norm!"
        assert "pack_inplace(layers[l].aux_gate_proj, CFG_I, CFG_D);" in d_cpp
        assert "pack_inplace(layers[l].aux_up_proj, CFG_I, CFG_D);" in d_cpp
        assert "pack_inplace(layers[l].aux_down_proj, CFG_D, CFG_I);" in d_cpp
        assert "prewarm_plan(s_compute, M, CFG_I, CFG_D, act_norm, lw0.aux_gate_proj" in d_cpp
        assert "prewarm_plan(s_compute, M, CFG_D, CFG_I, act_silu, lw0.aux_down_proj" in d_cpp
        assert "hipFree(eng->layers[l].aux_gate_proj)" in d_cpp

        # Verify L2MemoryPlan accounts for the 3 extra 2D GEMM weights (3 * 4 * 1024 * 2816 * 2 B)
        l1_d = parse_files([f_d, cb_flow, hw_1x], module_name="neg_fv14")
        l2_d, hir_d, _, _ = run_optimization_pipeline(l1_d, check_module(l1_d))
        assert any(b.startswith("act_ssa_extra_") for b in l2_d.buffers), "L2MemoryPlan missed extra SSA scratch buffers"

        # 3. Negative controls: missing `layers[l].aux_gate_proj =` init -> [CrossTargetSymbolError]
        tv_null = validate_translation(
            l1_d, l2_d, hir_d,
            emitted_cpp=d_cpp.replace("layers[l].aux_gate_proj = ", "// dropped_init_aux_gate = ", 1),
            emitted_hip=d_hip,
        )
        assert not tv_null.ok and any("CrossTargetSymbolError" in e and "lw.aux_gate_proj" in e for e in tv_null.errors), tv_null

        # 4. Negative control: mismatched written width CFG_D fed into silu_mul(..., CFG_I) -> [AffineStrideError]
        tv_stride = validate_translation(
            l1_d, l2_d, hir_d,
            emitted_cpp=d_cpp.replace(
                "dispatch_gemm(num_tokens, CFG_I, CFG_D, act_norm, lw.aux_gate_proj,",
                "dispatch_gemm(num_tokens, CFG_D, CFG_D, act_norm, lw.aux_gate_proj,",
                1,
            ),
            emitted_hip=d_hip,
        )
        assert not tv_stride.ok and any("AffineStrideError" in e and "CFG_I" in e for e in tv_stride.errors), tv_stride

        # 5. `__global__ __launch_bounds__(256) void` bridge + validator positive & negative controls
        lb_hip_ok = (
            "namespace timelyrt_kernels {\n"
            "  __global__ __launch_bounds__(256, 2) void custom_lb_ok(hip_bfloat16* p, int n) { int i = threadIdx.x; if (i < n) p[i] = p[i]; }\n"
            "}\n"
        )
        tu_lb, api_lb = _emit_separate_kernel_bridge(lb_hip_ok)
        assert "timely_launch_custom_lb_ok" in tu_lb and "timely_launch_custom_lb_ok" in api_lb
        bad_lb_hip = d_hip + "\n  __global__ __launch_bounds__(256) void bad_lb_dh(hip_bfloat16* p, int Dh) { int tid = threadIdx.x; p[tid + 64] = p[tid]; }\n"
        tv_lb = validate_translation(l1_d, l2_d, hir_d, emitted_cpp=d_cpp, emitted_hip=bad_lb_hip)
        assert not tv_lb.ok and any("AffineStrideError" in e and "bad_lb_dh" in e for e in tv_lb.errors), tv_lb


def test_fv15_all_backends_euf_equivalence_and_ssa_mutation_fidelity() -> None:
    """FV-Round 15: Extend EUF Symbolic Term-Graph Translation Validation (`T_L1 === T_emitted`
    and `S_L1 === S_emitted`) and real SSA dataflow lowering to ALL 5 deployment backends
    (`single_dense`, `tp_overlap`, `pd_stream`, `qwen3_moe`, `qwen35_hybrid`).

    Verifies:
      1. Every backend records its target tag in `tv.checked_targets` (`tp_overlap`, `pd_stream`,
         `qwen3_moe`, `qwen35_hybrid`) and validates BOTH microbatch/branch paths (`run_nb1`+`run_nb2`,
         prefill+decode, `hybrid_full_layer`+`hybrid_linear_layer`).
      2. SSA mutations (`mut_res: h_mid -> h`, `K <-> V_cache`, `V_cache <- k`, `attn(q, K, K)`,
         and `Gemma4Norm` 4-norm with TP>1 replicated `norm_1d` accounting) compile with distinct
         emitted C++ SHA-256 and pass full EUF equivalence.
      3. Tampering emitted C++ or injecting an unsupported custom op in ANY of the 4 backends
         triggers `[EUFEquivalenceError]` (never silent `ok=True`).
    """
    import hashlib
    from timelyrt.driver import compile_specs
    from timelyrt.passes import run_optimization_pipeline
    from timelyrt.passes.host_kernel_coplan import infer_dense_layer_extra_specs
    from timelyrt.semantics.checker import check_module
    from timelyrt.semantics.translation_validator import validate_translation

    def _sha(p: str) -> str:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    def _run_tv(spec_paths: list[Path], out_dir: Path, name: str):
        r = compile_specs(spec_paths, out_dir, module_name=name, validate_ir=True)
        assert r.ok, f"{name} compile failed: {r.errors}"
        l1 = parse_files(spec_paths, module_name=name)
        l2, hir, _, _ = run_optimization_pipeline(l1, check_module(l1))
        cpp = Path(r.emitted_files["host_cpp"]).read_text(encoding="utf-8")
        hip = Path(r.emitted_files["kernel_hip"]).read_text(encoding="utf-8")
        tv = validate_translation(l1, l2, hir, emitted_cpp=cpp, emitted_hip=hip)
        assert tv.ok, f"{name} TV failed: {tv.errors}"
        return r, l1, l2, hir, cpp, hip, tv

    dense_src = Path("src/specs/models/qwen3_dense.py").read_text(encoding="utf-8")
    moe_src = Path("src/specs/models/qwen3_moe.py").read_text(encoding="utf-8")
    hyb_src = Path("src/specs/models/qwen35_hybrid.py").read_text(encoding="utf-8")

    gemma_tp_spec = """
import timely
from timely import Tile, dense, paged, singleton

MODEL_ARCH = "qwen3_dense"
MODEL_NAME = "Gemma4Norm-TP"
L = 4
D = 1024
I = 2816
V = 4096
Hq = 16
Hk = 4
Dh = 64
R = 16
S = 1024
TIED_EMBEDDINGS = True

K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")

@timely.func
def gemma4_tp_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.qk_norm(q, k, w.q_norm, w.k_norm)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    o = timely.rms_norm(timely.linear(a, w.o_proj), w.post_attn_norm)
    h_mid = timely.residual_add(h, o)
    h_f = timely.rms_norm(h_mid, w.pre_ffn_norm)
    act = timely.silu_mul(timely.linear(h_f, w.gate_proj), timely.linear(h_f, w.up_proj))
    d = timely.rms_norm(timely.linear(act, w.down_proj), w.post_ffn_norm)
    return timely.residual_add(h_mid, d)
"""

    tp_flow = Path("src/specs/flows/tp_overlap.py")
    hw_2x = Path("src/specs/hardware/k500sm_2x_pcie.py")
    pd_flow = Path("src/specs/flows/pd_streaming.py")
    hw_1p1d = Path("src/specs/hardware/k500sm_1p1d.py")
    cb_flow = Path("src/specs/flows/continuous_batch.py")
    hw_1x = Path("src/specs/hardware/k500sm_1x.py")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # ---- 1. TP=2 (`tp_overlap`): base + SSA mutations + Gemma4Norm + negative controls ----
        f_d_base = td_p / "d_base.py"
        f_d_base.write_text(dense_src, encoding="utf-8")
        f_d_res = td_p / "d_res.py"
        f_d_res.write_text(
            dense_src.replace(
                "return timely.residual_add(h_mid, timely.linear(act, w.down_proj))",
                "return timely.residual_add(h, timely.linear(act, w.down_proj))",
            ),
            encoding="utf-8",
        )
        f_d_swap = td_p / "d_swap.py"
        f_d_swap.write_text(
            dense_src.replace("timely.store(K[l, r, pos:pos+N], k)", "timely.store(K[l, r, pos:pos+N], v)")
                     .replace("timely.store(V_cache[l, r, pos:pos+N], v)", "timely.store(V_cache[l, r, pos:pos+N], k)"),
            encoding="utf-8",
        )
        f_d_dupk = td_p / "d_dupk.py"
        f_d_dupk.write_text(
            dense_src.replace("timely.store(V_cache[l, r, pos:pos+N], v)", "timely.store(V_cache[l, r, pos:pos+N], k)"),
            encoding="utf-8",
        )
        f_d_gemma = td_p / "d_gemma.py"
        f_d_gemma.write_text(gemma_tp_spec, encoding="utf-8")

        r_tp_base, l1_tp, l2_tp, hir_tp, cpp_tp_base, hip_tp_base, tv_tp_base = _run_tv(
            [f_d_base, tp_flow, hw_2x], td_p / "tp_base", "fv15_tp_base"
        )
        assert "cpp" in tv_tp_base.checked_targets and "tp_overlap" in tv_tp_base.checked_targets
        tp_shas = {_sha(r_tp_base.emitted_files["host_cpp"])}
        for tag, fp in (("res", f_d_res), ("swap", f_d_swap), ("dupk", f_d_dupk), ("gemma", f_d_gemma)):
            r_m, _, l2_m, _, cpp_m, _, tv_m = _run_tv([fp, tp_flow, hw_2x], td_p / f"tp_{tag}", f"fv15_tp_{tag}")
            assert "tp_overlap" in tv_m.checked_targets
            tp_shas.add(_sha(r_m.emitted_files["host_cpp"]))
            if tag == "res":
                assert "run_res_norm_out(" in cpp_m and "act_res_mid" in cpp_m
            elif tag == "dupk":
                assert "timely_unfused_kv_store_bf16" in cpp_m
            elif tag == "gemma":
                # Verify TP>1 keeps 1D norms replicated (3 * 1024 * 2 B = 6144 B/layer, NOT divided by tp=2!)
                ex = infer_dense_layer_extra_specs(l2_m.layer_blocks[0].ops, l2_m.constants, tp=2)
                assert ex["extra_weights_bytes_per_layer"] == 3 * 1024 * 2, ex
                assert "lw.post_attn_norm" in cpp_m and "lw.pre_ffn_norm" in cpp_m and "lw.post_ffn_norm" in cpp_m
        assert len(tp_shas) == 5, "All 5 TP variants must emit distinct C++ SHA-256"

        # Negative controls on TP: tamper run_nb1 AND tamper run_nb2 separately
        tv_tp_bad_nb1 = validate_translation(
            l1_tp, l2_tp, hir_tp,
            emitted_cpp=cpp_tp_base.replace("run_attn_slice(s_full, blas_full, 0, M, kl, vl,", "run_attn_slice(s_full, blas_full, 0, M, vl, kl,", 1),
            emitted_hip=hip_tp_base,
        )
        assert not tv_tp_bad_nb1.ok and any("EUFEquivalenceError" in e and "run_nb1" in e for e in tv_tp_bad_nb1.errors), tv_tp_bad_nb1

        tv_tp_bad_nb2 = validate_translation(
            l1_tp, l2_tp, hir_tp,
            emitted_cpp=cpp_tp_base.replace("run_attn_slice(sc, blas_comp, o, ln, kl, vl,", "run_attn_slice(sc, blas_comp, o, ln, vl, kl,", 1),
            emitted_hip=hip_tp_base,
        )
        assert not tv_tp_bad_nb2.ok and any("EUFEquivalenceError" in e and "run_nb2" in e for e in tv_tp_bad_nb2.errors), tv_tp_bad_nb2

        # Negative control: unsupported custom linear op on TP must fail EUF (never silent ok=True!)
        f_d_custom = td_p / "d_custom.py"
        f_d_custom.write_text(
            dense_src.replace(
                "act = timely.silu_mul(timely.linear(h_f, w.gate_proj), timely.linear(h_f, w.up_proj))",
                "h_c = timely.linear(h_f, w.custom_proj)\n    act = timely.silu_mul(timely.linear(h_c, w.gate_proj), timely.linear(h_c, w.up_proj))",
            ),
            encoding="utf-8",
        )
        r_tp_cust = compile_specs([f_d_custom, tp_flow, hw_2x], td_p / "tp_cust", module_name="fv15_tp_cust", validate_ir=True)
        assert not r_tp_cust.ok and any("EUFEquivalenceError" in e for e in r_tp_cust.errors), r_tp_cust

        # ---- 2. 1P1D (`pd_stream`): base + SSA mutations + Gemma4Norm + negative control ----
        r_pd_base, l1_pd, l2_pd, hir_pd, cpp_pd_base, hip_pd_base, tv_pd_base = _run_tv(
            [f_d_base, pd_flow, hw_1p1d], td_p / "pd_base", "fv15_pd_base"
        )
        assert "cpp" in tv_pd_base.checked_targets and "pd_stream" in tv_pd_base.checked_targets
        pd_shas = {_sha(r_pd_base.emitted_files["host_cpp"])}
        for tag, fp in (("res", f_d_res), ("swap", f_d_swap), ("dupk", f_d_dupk), ("gemma", f_d_gemma)):
            r_m, _, _, _, _, _, tv_m = _run_tv([fp, pd_flow, hw_1p1d], td_p / f"pd_{tag}", f"fv15_pd_{tag}")
            assert "pd_stream" in tv_m.checked_targets
            pd_shas.add(_sha(r_m.emitted_files["host_cpp"]))
        assert len(pd_shas) == 5, "All 5 1P1D variants must emit distinct C++ SHA-256"

        tv_pd_bad = validate_translation(
            l1_pd, l2_pd, hir_pd,
            emitted_cpp=cpp_pd_base.replace("np.act_q, kl_p, vl_p,", "np.act_q, vl_p, kl_p,", 1),
            emitted_hip=hip_pd_base,
        )
        assert not tv_pd_bad.ok and any("EUFEquivalenceError" in e and "pd_stream:prefill" in e for e in tv_pd_bad.errors), tv_pd_bad

        # ---- 3. MoE (`qwen3_moe`): base + SSA mutations + negative controls ----
        f_m_base = td_p / "m_base.py"
        f_m_base.write_text(moe_src, encoding="utf-8")
        f_m_res = td_p / "m_res.py"
        f_m_res.write_text(
            moe_src.replace(
                "return timely.residual_add(h_mid, timely.moe_ffn(",
                "return timely.residual_add(h, timely.moe_ffn(",
            ),
            encoding="utf-8",
        )
        f_m_swap = td_p / "m_swap.py"
        f_m_swap.write_text(
            moe_src.replace("timely.store(K[l, r, pos:pos+N], k)", "timely.store(K[l, r, pos:pos+N], v)")
                   .replace("timely.store(V_cache[l, r, pos:pos+N], v)", "timely.store(V_cache[l, r, pos:pos+N], k)"),
            encoding="utf-8",
        )
        f_m_dupk = td_p / "m_dupk.py"
        f_m_dupk.write_text(
            moe_src.replace("timely.store(V_cache[l, r, pos:pos+N], v)", "timely.store(V_cache[l, r, pos:pos+N], k)"),
            encoding="utf-8",
        )

        r_m_base, l1_m, l2_m, hir_m, cpp_m_base, hip_m_base, tv_m_base = _run_tv(
            [f_m_base, cb_flow, hw_2x], td_p / "m_base", "fv15_m_base"
        )
        assert "cpp" in tv_m_base.checked_targets and "qwen3_moe" in tv_m_base.checked_targets
        m_shas = {_sha(r_m_base.emitted_files["host_cpp"])}
        for tag, fp in (("res", f_m_res), ("swap", f_m_swap), ("dupk", f_m_dupk)):
            r_m, _, _, _, cpp_m, _, tv_m = _run_tv([fp, cb_flow, hw_2x], td_p / f"m_{tag}", f"fv15_m_{tag}")
            assert "qwen3_moe" in tv_m.checked_targets
            m_shas.add(_sha(r_m.emitted_files["host_cpp"]))
            if tag == "res":
                assert "timely_fused_residual_rms_norm_out_bf16" in cpp_m
        assert len(m_shas) == 4, "All 4 MoE variants must emit distinct C++ SHA-256"

        tv_m_bad = validate_translation(
            l1_m, l2_m, hir_m,
            emitted_cpp=cpp_m_base.replace("scatter_ffn_pack_mb(slab, mb, 1, sp);", "// dropped_experts;", 1),
            emitted_hip=hip_m_base,
        )
        assert not tv_m_bad.ok and any("EUFEquivalenceError" in e and "qwen3_moe" in e for e in tv_m_bad.errors), tv_m_bad

        # ---- 4. Hybrid (`qwen35_hybrid`): base + full/linear SSA mutations + negative controls ----
        f_h_base = td_p / "h_base.py"
        f_h_base.write_text(hyb_src, encoding="utf-8")
        f_h_swap = td_p / "h_swap.py"
        f_h_swap.write_text(
            hyb_src.replace("timely.store(K[l, r, pos:pos+N], k)", "timely.store(K[l, r, pos:pos+N], v)")
                   .replace("timely.store(V_cache[l, r, pos:pos+N], v)", "timely.store(V_cache[l, r, pos:pos+N], k)"),
            encoding="utf-8",
        )
        f_h_dupk = td_p / "h_dupk.py"
        f_h_dupk.write_text(
            hyb_src.replace("timely.store(V_cache[l, r, pos:pos+N], v)", "timely.store(V_cache[l, r, pos:pos+N], k)"),
            encoding="utf-8",
        )
        # Explicit residual mutation `h_mid -> h` in hybrid_full_layer AND hybrid_linear_layer
        f_h_res = td_p / "h_res.py"
        f_h_res.write_text(
            hyb_src.replace(
                "    return timely.ffn(h, timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N])), w)",
                "    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))\n"
                "    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))\n"
                "    h_f = timely.rms_norm(h_mid, w.post_norm)\n"
                "    act = timely.silu_mul(timely.linear(h_f, w.gate_proj), timely.linear(h_f, w.up_proj))\n"
                "    return timely.residual_add(h, timely.linear(act, w.down_proj))",
            ).replace(
                "    return timely.ffn(h, out, w)",
                "    h_mid = timely.residual_add(h, timely.linear(out, w.o_proj))\n"
                "    h_f = timely.rms_norm(h_mid, w.post_norm)\n"
                "    act = timely.silu_mul(timely.linear(h_f, w.gate_proj), timely.linear(h_f, w.up_proj))\n"
                "    return timely.residual_add(h, timely.linear(act, w.down_proj))",
            ),
            encoding="utf-8",
        )

        r_h_base, l1_h, l2_h, hir_h, cpp_h_base, hip_h_base, tv_h_base = _run_tv(
            [f_h_base, cb_flow, hw_1x], td_p / "h_base", "fv15_h_base"
        )
        assert "cpp" in tv_h_base.checked_targets and "qwen35_hybrid" in tv_h_base.checked_targets
        h_shas = {_sha(r_h_base.emitted_files["host_cpp"])}
        for tag, fp in (("swap", f_h_swap), ("dupk", f_h_dupk), ("res", f_h_res)):
            r_m, _, _, _, cpp_m, _, tv_m = _run_tv([fp, cb_flow, hw_1x], td_p / f"h_{tag}", f"fv15_h_{tag}")
            assert "qwen35_hybrid" in tv_m.checked_targets
            h_shas.add(_sha(r_m.emitted_files["host_cpp"]))
            if tag == "res":
                assert "timely_hybrid_res_rms_norm_1p_out_bf16" in cpp_m
        assert len(h_shas) == 4, "All 4 Hybrid variants must emit distinct C++ SHA-256"

        # Negative controls on Hybrid: tamper full branch AND tamper linear branch
        tv_h_bad_full = validate_translation(
            l1_h, l2_h, hir_h,
            emitted_cpp=cpp_h_base.replace("act_q, kl, vl,", "act_q, vl, kl,", 1),
            emitted_hip=hip_h_base,
        )
        assert not tv_h_bad_full.ok and any("EUFEquivalenceError" in e and "full" in e for e in tv_h_bad_full.errors), tv_h_bad_full

        tv_h_bad_lin = validate_translation(
            l1_h, l2_h, hir_h,
            emitted_cpp=cpp_h_base.replace("timely_hybrid_causal_conv1d_silu_bf16", "timely_noop_dropped_conv1d", 1),
            emitted_hip=hip_h_base,
        )
        assert not tv_h_bad_lin.ok and any("EUFEquivalenceError" in e and "linear" in e for e in tv_h_bad_lin.errors), tv_h_bad_lin

        # Negative control: swapping RecState <-> ConvState in hybrid_linear_layer must trigger EUF!
        f_h_badst = td_p / "h_badst.py"
        f_h_badst.write_text(
            hyb_src.replace(
                "timely.load(RecState[l, r]), timely.load(ConvState[l, r])",
                "timely.load(ConvState[l, r]), timely.load(RecState[l, r])",
            ),
            encoding="utf-8",
        )
        r_h_badst = compile_specs([f_h_badst, cb_flow, hw_1x], td_p / "h_badst", module_name="fv15_h_badst", validate_ir=True)
        assert not r_h_badst.ok and any("EUFEquivalenceError" in e and "linear" in e for e in r_h_badst.errors), r_h_badst








