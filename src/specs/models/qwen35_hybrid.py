"""Model spec: Qwen3.5-27B Three-State Hybrid (48 GatedDeltaNet + 16 Full-Attn)."""

import timely
from timely import Tile, dense, paged, ring, singleton, singleton_snap

MODEL_ARCH = "qwen35_hybrid"
MODEL_NAME = "Qwen3.5-27B"
L = 64
FULL_ATTN_INTERVAL = 4
D = 5120
I = 17408
V = 248320
Hq = 24
Hk = 4
Dh = 256
LINEAR_NUM_K_HEADS = 16
LINEAR_NUM_V_HEADS = 48
LINEAR_KEY_DIM = 128
LINEAR_VAL_DIM = 128
CONV_DIM = 10240
CONV_WINDOW = 4
LINEAR_ACTIVE_SLOTS = 8
LINEAR_SNAP_SLOTS = 4
R = 32
S = 8192

# Three heterogeneous per-axis state pools (eliminates uniform block padding!)
K = timely.State((16, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), layer_subset="full_attention")
V_cache = timely.State((16, R, S, Hk, Dh), (dense, singleton, paged(16), dense, dense), layer_subset="full_attention")
RecState = timely.State((48, R, 48, 128, 128), (dense, singleton_snap(12), dense, dense, dense), layer_subset="linear_attention")
ConvState = timely.State((48, R, 4, CONV_DIM), (dense, singleton_snap(12), ring(4), dense), layer_subset="linear_attention")


@timely.func
def hybrid_full_layer(h: Tile["N,D"], w, K, V_cache, *, l, r, pos):
    q, k, v = timely.proj_rope(timely.rms_norm(h, w.in_norm), w, pos)
    timely.store(K[l, r, pos:pos+N], k)
    timely.store(V_cache[l, r, pos:pos+N], v)
    return timely.ffn(h, timely.attn(q, timely.load(K[l, r, :pos+N]), timely.load(V_cache[l, r, :pos+N])), w)


@timely.func
def hybrid_linear_layer(h: Tile["N,D"], w, RecState, ConvState, *, l, r, pos):
    h_n = timely.rms_norm(h, w.in_norm)
    out = timely.gated_delta_net(h_n, h_n, h_n, timely.load(RecState[l, r]), timely.load(ConvState[l, r]))
    return timely.ffn(h, out, w)
