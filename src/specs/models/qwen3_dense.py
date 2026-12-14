"""Model spec: Qwen3-8B Dense Transformer (36 layers, GQA 32/8, QK-Norm, RoPE, SwiGLU)."""

import timely
from timely import Tile, dense, paged, singleton

MODEL_ARCH = "qwen3_dense"
MODEL_NAME = "Qwen3-8B"
L = 36
D = 4096
I = 12288
V = 151936
Hq = 32
Hk = 8
Dh = 128
R = 64
S = 8192
TIED_EMBEDDINGS = False
RMS_EPS = 1e-6
ROPE_THETA = 1000000.0

K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")


@timely.func
def qwen3_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q = timely.linear(h_n, w.q_proj)
    k = timely.linear(h_n, w.k_proj)
    v = timely.linear(h_n, w.v_proj)
    q, k = timely.qk_norm(q, k, w.q_norm, w.k_norm)
    q, k = timely.rope(q, k, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))
    h_f = timely.rms_norm(h_mid, w.post_norm)
    act = timely.silu_mul(timely.linear(h_f, w.gate_proj), timely.linear(h_f, w.up_proj))
    return timely.residual_add(h_mid, timely.linear(act, w.down_proj))
