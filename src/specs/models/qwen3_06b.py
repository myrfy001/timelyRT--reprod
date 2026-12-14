"""Model spec: Qwen3-0.6B Host-Bound Dense Transformer (28 layers, GQA 16/8, tied embed)."""

import timely
from timely import Tile, dense, paged, singleton

MODEL_ARCH = "qwen3_dense"
MODEL_NAME = "Qwen3-0.6B"
L = 28
D = 1024
I = 3072
V = 151936
Hq = 16
Hk = 8
Dh = 128
R = 128
S = 4096
TIED_EMBEDDINGS = True
RMS_EPS = 1e-6
ROPE_THETA = 1000000.0

K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")


@timely.func
def qwen3_06b_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q, k, v = timely.proj_rope(h_n, w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    return timely.ffn(h, a, w)
