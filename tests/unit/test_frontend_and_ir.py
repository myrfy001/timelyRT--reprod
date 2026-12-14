"""Unit tests for M1 (Timely AST Frontend) and M2 (L1/L2/L3 IR & MLIR printer)."""

from timely import parse_source
from timelyrt.ir.printer import print_l1
from timelyrt.semantics.checker import check_module


LISTING_1_SRC = """
import timely
from timely import Tile, dense, singleton, paged, timeof

L = 36
R = 64
S = 8192
Hk = 8
Dh = 128

K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))
V = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense))

@timely.func
def layer(h: Tile["N,D"], w, K, V, *, l, r, pos):
    q, k, v = proj_rope(rms_norm(h, w.norm), w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V[l, r, pos:pos+N], v)
    return ffn(h, timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V[l, r, :pos+N])))

@timely.flow(chunk_align="tile_m", eviction="lifo", lead=1)
def serve(req, state):
    toks = timely.req_prompt(req)
    for t in range(req.max_tok):
        y = timely.submit(model, toks, state, chunk=True).at(t)
        toks = timely.sample(y, wait=False)
        timely.emit(req, toks).at(timeof(toks))

@timely.hardware
def gpu():
    device_name = "K500SM_AI"
    arch = "gfx928"
    num_cus = 120
    hbm_gb = 64
    sm = timely.ResourcePool("sm", capacity=120)
    bw = timely.ResourcePool("hbm_bw", capacity=896.0)
    timely.ContentionRule(sm, ("compute", "comm"), "partition")
    timely.ContentionRule(bw, ("compute", "comm"), "shared")
"""

LISTING_2_SRC = """
import timely
from timely import timeof, end

L = 4

@timely.schedule
def tp_overlap(X, w, K, V, *, NB=2, II=1):
    D = timely.domain(NB, at=lambda b: timely.T + b * II)
    for b in D:
        a = timely.all_reduce(attn(timely.load(X[b]).at(D[b]), w, K, V), group="tp")
        timely.store(X[b], timely.all_reduce(ffn(a, w), group="tp"))

@timely.schedule
def pd_stream(ids, K_pre, K_dec, w):
    logits = prefill(ids, K_pre, w)
    for l in range(L):
        c[l] = timely.copy(K_dec[l], K_pre[l]).at(timeof(K_pre[l]))
    h = embed(timely.sample(logits).at(timeof(logits)), w)
    for l in range(L):
        h = dec(h, K_dec[l], w).at(max(timeof(h), end(c[l])))
"""


def test_parse_listing_1_pure_ast():
    mod = parse_source(LISTING_1_SRC, module_name="qwen3_listing1")
    assert mod.constants["L"] == 36
    assert "K" in mod.states and "V" in mod.states
    assert mod.states["K"].paged_block_size() == 16
    assert mod.states["K"].formats[1].kind == "singleton"
    assert "layer" in mod.funcs
    assert "serve" in mod.flows
    assert mod.flows["serve"].chunk_align == "tile_m"
    assert mod.flows["serve"].eviction == "lifo"
    assert mod.flows["serve"].lead == 1
    assert mod.hardware is not None
    assert mod.hardware.num_cus == 120
    assert mod.hardware.contention_policy("sm", "compute", "comm") == "partition"
    assert mod.hardware.contention_policy("hbm_bw", "compute", "comm") == "shared"

    rep = check_module(mod)
    assert rep.ok, f"Expected Listing 1 to pass well-formedness, got: {rep.diagnostics}"

    mlir_text = print_l1(mod)
    assert "timely.l1.module @qwen3_listing1" in mlir_text
    assert "paged(16, prefix)" in mlir_text


def test_parse_listing_2_schedules():
    mod = parse_source(LISTING_2_SRC, module_name="schedules_listing2")
    assert "tp_overlap" in mod.schedules
    assert "pd_stream" in mod.schedules
    tp = mod.schedules["tp_overlap"]
    assert tp.nb == 2
    assert len(tp.threads) == 2
    assert tp.threads[0].name == "tp_overlap_mb0"
    assert tp.threads[1].name == "tp_overlap_mb1"

    rep = check_module(mod)
    assert rep.ok, f"Expected Listing 2 to pass well-formedness, got: {rep.diagnostics}"
