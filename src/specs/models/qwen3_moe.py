"""Model spec: Qwen3-30B-A3B Sparse MoE (48 layers, 128 experts, top-8)."""

import timely
from timely import Tile, bucketed, dense, paged, singleton

MODEL_ARCH = "qwen3_moe"
MODEL_NAME = "Qwen3-30B-A3B"
L = 48
D = 2048
I = 768
V = 151936
Hq = 32
Hk = 4
Dh = 128
NUM_EXPERTS = 128
TOP_K = 8
R = 64
S = 8192

K = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
V_cache = timely.State((L, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), dtype="bf16")
E_buf = timely.State((NUM_EXPERTS, R, D), (bucketed(128), dense, dense), dtype="bf16")


@timely.func
def qwen3_moe_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    q, k, v = timely.proj_rope(h_n, w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    a = timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N]))
    h_mid = timely.residual_add(h, timely.linear(a, w.o_proj))
    return timely.residual_add(h_mid, timely.moe_ffn(timely.rms_norm(h_mid, w.post_norm), w, top_k=8, num_experts=128))
