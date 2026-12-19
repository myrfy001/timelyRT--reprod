"""L3 Host IR -> AST-Driven Pure-Library 64-Layer Hybrid Qwen3.5-27B C++20/HIP Engine (Round 3 P1-4).

Compiles `qwen35_hybrid.py` directly from `L3HostIR.layer_blocks` into a standalone `.so`
(`libtimely_engine.so`) executing ALL 64 layers of `/models/Qwen3.8-27B` natively in C++20/HIP:
  - AST-driven layer schedule & kernel selection (`HCFG_IS_FULL[]`, activation kernel `silu_mul`/`gelu_mul`,
    merged vs separate `gate_proj`/`up_proj`, `qk_norm`, `conv1d_ring` all derived from `host_ir.layer_blocks`).
  - Real dynamic free-block `paged(16)` KV allocator with reference counting (zero hardcoded slot arithmetic).
  - Automatic token-hash 3-state Prefix Cache: automatically matches cached prefix hashes, clones GPU
    `singleton_snap` (`RecState`) + `ring(4)` (`ConvState`), and zero-copy shares `paged(16)` KV blocks.
  - Multi-request batched decode (`B >= 1`) across both 48 GatedDeltaNet linear layers and 16 Full-Attn layers.
  - Single-kernel on-chip Matrix-Core `DH=256` FlashAttention-2 prefill (`0 MiB` global HBM scratch).
"""

from __future__ import annotations

from typing import Any, Dict, List

from timelyrt.ir.l3_host import L3HostIR
from timelyrt.passes.host_kernel_coplan import inspect_ssa_edges


def _inspect_hybrid_ir(host_ir: L3HostIR) -> Dict[str, Any]:
    mc = host_ir.model_config
    L = int(mc.get("L", 64))
    full_indices: List[int] = []
    lin_indices: List[int] = []
    full_ops: List[str] = []
    lin_ops: List[str] = []
    full_raw_ops: List[Dict[str, Any]] = []
    lin_raw_ops: List[Dict[str, Any]] = []

    for blk in host_ir.layer_blocks:
        ltype = blk.get("layer_type", "")
        idxs = [int(i) for i in blk.get("layer_indices", [])]
        ops: List[str] = []
        raw_ops = list(blk.get("ops", []))
        for o in raw_ops:
            oname = str(o.get("op_name", ""))
            if oname:
                ops.append(oname)
            for fo in o.get("fused_ops", []):
                if fo:
                    ops.append(str(fo))
        if ltype == "linear_attention":
            lin_indices.extend(idxs)
            lin_ops.extend(ops)
            lin_raw_ops.extend(raw_ops)
        else:
            full_indices.extend(idxs)
            full_ops.extend(ops)
            full_raw_ops.extend(raw_ops)

    if not full_indices and not lin_indices:
        interval = int(mc.get("FULL_ATTN_INTERVAL", 4))
        full_indices = [i for i in range(L) if (i + 1) % interval == 0]
        lin_indices = [i for i in range(L) if (i + 1) % interval != 0]

    full_ssa = inspect_ssa_edges(full_raw_ops)
    lin_ssa = inspect_ssa_edges(lin_raw_ops)

    full_set = set(full_indices)
    all_ops = full_ops + lin_ops
    use_gelu = any("gelu" in op for op in all_ops)
    merge_gate_up = (
        any("gate_up" in op for op in all_ops)
        and (host_ir.timeof_policy != "no_fusion")
    )
    merge_full_qkv = (
        any("qkv_proj" in op for op in full_ops)
        and (host_ir.timeof_policy != "no_fusion")
    )
    merge_lin_in = (
        any("gdn_in_proj" in op for op in lin_ops)
        and (host_ir.timeof_policy != "no_fusion")
    )
    has_qk_norm = (not full_ops) or any(("q_norm" in op or "qk_norm" in op) for op in full_ops)
    has_conv1d = (not lin_ops) or any("conv1d" in op for op in lin_ops)

    return {
        "L": L,
        "full_indices": sorted(full_set),
        "lin_indices": sorted(i for i in range(L) if i not in full_set),
        "is_full_arr": [1 if i in full_set else 0 for i in range(L)],
        "use_gelu": use_gelu,
        "act_kernel": "timely_fused_gelu_mul_bf16" if use_gelu else "timely_fused_silu_mul_bf16",
        "merge_gate_up": merge_gate_up,
        "merge_full_qkv": merge_full_qkv,
        "merge_lin_in": merge_lin_in,
        "has_qk_norm": has_qk_norm,
        "has_conv1d": has_conv1d,
        "full_ops": full_ops,
        "lin_ops": lin_ops,
        "full_kv_mode": full_ssa["kv_mode"],
        "full_attn_k_src": full_ssa["attn_k_src"],
        "full_attn_v_src": full_ssa["attn_v_src"],
        "full_res2_orig_h": full_ssa["res2_reads_orig_h"],
        "lin_res2_orig_h": lin_ssa["res2_reads_orig_h"],
        "act_in0_role": full_ssa["act_in0_role"] if full_raw_ops else lin_ssa["act_in0_role"],
        "act_in1_role": full_ssa["act_in1_role"] if full_raw_ops else lin_ssa["act_in1_role"],
    }


def emit_hybrid_kernels_hip(host_ir: L3HostIR) -> str:
    """Emit all Qwen3.5-27B Hybrid __global__ GPU kernels separately from host scheduling logic
    so schedule/flow edits reuse the compiled gfx928 kernel cache (Round 6 Audit P1-2)."""
    mc = host_ir.model_config
    spec = _inspect_hybrid_ir(host_ir)
    D = int(mc.get("D", 5120))
    Hq = int(mc.get("Hq", 24))
    Hk = int(mc.get("Hk", 4))
    Dh = int(mc.get("Dh", 256))
    rotary_dim = int(mc.get("ROTARY_DIM", min(64, Dh)))
    rope_theta = float(mc.get("ROPE_THETA", 10000000.0))
    hk_lin = int(mc.get("LINEAR_NUM_K_HEADS", mc.get("Hk_lin", 16)))
    hv_lin = int(mc.get("LINEAR_NUM_V_HEADS", mc.get("Hv_lin", 48)))
    dk_lin = int(mc.get("LINEAR_KEY_DIM", mc.get("Dk_lin", 128)))
    dv_lin = int(mc.get("LINEAR_VAL_DIM", mc.get("Dv_lin", 128)))
    conv_k = int(mc.get("CONV_WINDOW", mc.get("conv_k", 4)))
    rms_eps = float(mc.get("RMS_EPS", 1e-6))
    has_qk_norm_int = 1 if spec["has_qk_norm"] else 0

    return f'''
// --- Qwen3.5 Native Hybrid HIP Kernels (emitted into timely_kernels.hip for separate kernel caching) ---
namespace timelyrt_kernels {{

static constexpr int HKRN_D = {D};
static constexpr int HKRN_HQ = {Hq};
static constexpr int HKRN_HK = {Hk};
static constexpr int HKRN_DH = {Dh};
static constexpr int HKRN_ROT_DIM = {rotary_dim};
static_assert(HKRN_ROT_DIM > 0 && HKRN_ROT_DIM <= HKRN_DH && (HKRN_ROT_DIM % 2 == 0),
              "HKRN_ROT_DIM must be even and in (0, HKRN_DH]");
static constexpr float HKRN_ROPE_THETA = {rope_theta}f;
static constexpr int HKRN_HK_LIN = {hk_lin};
static constexpr int HKRN_HV_LIN = {hv_lin};
static constexpr int HKRN_DK_LIN = {dk_lin};
static constexpr int HKRN_DV_LIN = {dv_lin};
static constexpr int HKRN_CONV_K = {conv_k};
static constexpr int HKRN_BLOCK_SIZE = 16;
static constexpr float HKRN_RMS_EPS = {rms_eps}f;
static constexpr int HKRN_HAS_QK_NORM = {has_qk_norm_int};

__global__ void timely_hybrid_split_act_mul_bf16(
    const hip_bfloat16* __restrict__ gate,
    const hip_bfloat16* __restrict__ up,
    hip_bfloat16* __restrict__ out,
    int M, int I, int use_gelu
) {{
    int tok = blockIdx.x;
    if (tok >= M) return;
    const hip_bfloat16* g = gate + (int64_t)tok * I;
    const hip_bfloat16* u = up + (int64_t)tok * I;
    hip_bfloat16* o = out + (int64_t)tok * I;
    for (int i = threadIdx.x; i < I; i += blockDim.x) {{
        float gv = bf16_to_f32(g[i]);
        float uv = bf16_to_f32(u[i]);
        float act = use_gelu
            ? (0.5f * gv * (1.0f + tanhf(0.7978845608f * (gv + 0.044715f * gv * gv * gv))))
            : (gv / (1.0f + expf(-gv)));
        o[i] = f32_to_bf16(act * uv);
    }}
}}

__global__ void timely_hybrid_rms_norm_1p_bf16(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ w,
    hip_bfloat16* __restrict__ out,
    int M, int D, float eps
) {{
    __shared__ float smem[8];
    int tok = blockIdx.x;
    if (tok >= M) return;
    const bf16x8* x8 = reinterpret_cast<const bf16x8*>(x + (int64_t)tok * D);
    const bf16x8* w8 = reinterpret_cast<const bf16x8*>(w);
    bf16x8* o8 = reinterpret_cast<bf16x8*>(out + (int64_t)tok * D);
    int n8 = D / 8;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {{
        bf16x8 vx = x8[i];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {{ float v = bf16_to_f32(vx.v[k]); sq = fmaf(v, v, sq); }}
    }}
    float tot = block_reduce_sum(sq, smem);
    __shared__ float inv;
    if (threadIdx.x == 0) inv = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {{
        bf16x8 vx = x8[i], vw = w8[i], vo;
        #pragma unroll
        for (int k = 0; k < 8; ++k) vo.v[k] = f32_to_bf16(bf16_to_f32(vx.v[k]) * inv * (1.0f + bf16_to_f32(vw.v[k])));
        o8[i] = vo;
    }}
}}

__global__ void timely_hybrid_res_rms_norm_1p_bf16(
    hip_bfloat16* __restrict__ residual,
    const hip_bfloat16* __restrict__ delta,
    const hip_bfloat16* __restrict__ w,
    hip_bfloat16* __restrict__ out,
    int M, int D, float eps
) {{
    __shared__ float smem[8];
    int tok = blockIdx.x;
    if (tok >= M) return;
    bf16x8* r8 = reinterpret_cast<bf16x8*>(residual + (int64_t)tok * D);
    const bf16x8* d8 = reinterpret_cast<const bf16x8*>(delta + (int64_t)tok * D);
    const bf16x8* w8 = reinterpret_cast<const bf16x8*>(w);
    bf16x8* o8 = reinterpret_cast<bf16x8*>(out + (int64_t)tok * D);
    int n8 = D / 8;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {{
        bf16x8 vr = r8[i], vd = d8[i], vs;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {{
            float v = bf16_to_f32(vr.v[k]) + bf16_to_f32(vd.v[k]);
            vs.v[k] = f32_to_bf16(v);
            sq = fmaf(v, v, sq);
        }}
        r8[i] = vs;
    }}
    float tot = block_reduce_sum(sq, smem);
    __shared__ float inv;
    if (threadIdx.x == 0) inv = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {{
        bf16x8 vs = r8[i], vw = w8[i], vo;
        #pragma unroll
        for (int k = 0; k < 8; ++k) vo.v[k] = f32_to_bf16(bf16_to_f32(vs.v[k]) * inv * (1.0f + bf16_to_f32(vw.v[k])));
        o8[i] = vo;
    }}
}}

__global__ void timely_hybrid_res_rms_norm_1p_out_bf16(
    const hip_bfloat16* __restrict__ a,
    const hip_bfloat16* __restrict__ b,
    const hip_bfloat16* __restrict__ w,
    hip_bfloat16* __restrict__ res_out,
    hip_bfloat16* __restrict__ out,
    int M, int D, float eps
) {{
    __shared__ float smem[8];
    int tok = blockIdx.x;
    if (tok >= M) return;
    const bf16x8* a8 = reinterpret_cast<const bf16x8*>(a + (int64_t)tok * D);
    const bf16x8* b8 = reinterpret_cast<const bf16x8*>(b + (int64_t)tok * D);
    const bf16x8* w8 = reinterpret_cast<const bf16x8*>(w);
    bf16x8* r8 = reinterpret_cast<bf16x8*>(res_out + (int64_t)tok * D);
    bf16x8* o8 = reinterpret_cast<bf16x8*>(out + (int64_t)tok * D);
    int n8 = D / 8;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {{
        bf16x8 va = a8[i], vb = b8[i], vs;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {{
            float v = bf16_to_f32(va.v[k]) + bf16_to_f32(vb.v[k]);
            vs.v[k] = f32_to_bf16(v);
            sq = fmaf(v, v, sq);
        }}
        r8[i] = vs;
    }}
    float tot = block_reduce_sum(sq, smem);
    __shared__ float inv;
    if (threadIdx.x == 0) inv = rsqrtf(tot / (float)D + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {{
        bf16x8 vs = r8[i], vw = w8[i], vo;
        #pragma unroll
        for (int k = 0; k < 8; ++k) vo.v[k] = f32_to_bf16(bf16_to_f32(vs.v[k]) * inv * (1.0f + bf16_to_f32(vw.v[k])));
        o8[i] = vo;
    }}
}}

__global__ void timely_hybrid_full_qk_rope_kv_bf16(
    const hip_bfloat16* __restrict__ qg_in,
    const hip_bfloat16* __restrict__ k_in,
    const hip_bfloat16* __restrict__ v_in,
    int qg_stride, int k_stride, int v_stride,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slots,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ gate_out,
    hip_bfloat16* __restrict__ k_cache_layer,
    hip_bfloat16* __restrict__ v_cache_layer,
    int M, int kv_dup_mode
) {{
    __shared__ float buf[HKRN_DH];
    __shared__ float smem[8];
    int tok = blockIdx.x, h = blockIdx.y;
    if (tok >= M) return;
    int tid = threadIdx.x;
    int pos = positions[tok];
    constexpr int HALF_ROT = HKRN_ROT_DIM / 2;

    if (h < HKRN_HQ) {{
        const hip_bfloat16* src_q = qg_in + (int64_t)tok * qg_stride + (int64_t)h * (2 * HKRN_DH);
        const hip_bfloat16* src_g = src_q + HKRN_DH;
        hip_bfloat16* dst_g = gate_out + ((int64_t)tok * HKRN_HQ + h) * HKRN_DH;
        float sq = 0.0f;
        for (int d = tid; d < HKRN_DH; d += blockDim.x) {{
            float v = bf16_to_f32(src_q[d]);
            buf[d] = v;
            sq = fmaf(v, v, sq);
            dst_g[d] = src_g[d];
        }}
        if constexpr (HKRN_HAS_QK_NORM != 0) {{
            float tot = block_reduce_sum(sq, smem);
            __shared__ float inv;
            if (tid == 0) inv = rsqrtf(tot / (float)HKRN_DH + HKRN_RMS_EPS);
            __syncthreads();
            for (int d = tid; d < HKRN_DH; d += blockDim.x) {{
                buf[d] = buf[d] * inv * (1.0f + bf16_to_f32(q_norm_w[d]));
            }}
        }}
        __syncthreads();
        hip_bfloat16* dst_q = q_out + ((int64_t)tok * HKRN_HQ + h) * HKRN_DH;
        for (int d = tid; d < HALF_ROT; d += blockDim.x) {{
            float freq = 1.0f / powf(HKRN_ROPE_THETA, (2.0f * (float)d) / (float)HKRN_ROT_DIM);
            float cs, sn; sincosf((float)pos * freq, &sn, &cs);
            float x0 = buf[d], x1 = buf[d + HALF_ROT];
            dst_q[d] = f32_to_bf16(x0 * cs - x1 * sn);
            dst_q[d + HALF_ROT] = f32_to_bf16(x1 * cs + x0 * sn);
        }}
        for (int d = HKRN_ROT_DIM + tid; d < HKRN_DH; d += blockDim.x) {{
            dst_q[d] = f32_to_bf16(buf[d]);
        }}
    }} else {{
        int kh = h - HKRN_HQ;
        const hip_bfloat16* src_k = k_in + (int64_t)tok * k_stride + (int64_t)kh * HKRN_DH;
        const hip_bfloat16* src_v = v_in + (int64_t)tok * v_stride + (int64_t)kh * HKRN_DH;
        float sq = 0.0f;
        for (int d = tid; d < HKRN_DH; d += blockDim.x) {{
            float v = bf16_to_f32(src_k[d]);
            buf[d] = v;
            sq = fmaf(v, v, sq);
        }}
        if constexpr (HKRN_HAS_QK_NORM != 0) {{
            float tot = block_reduce_sum(sq, smem);
            __shared__ float inv;
            if (tid == 0) inv = rsqrtf(tot / (float)HKRN_DH + HKRN_RMS_EPS);
            __syncthreads();
            for (int d = tid; d < HKRN_DH; d += blockDim.x) {{
                buf[d] = buf[d] * inv * (1.0f + bf16_to_f32(k_norm_w[d]));
            }}
        }}
        __syncthreads();
        int slot = slots[tok];
        int phys_blk = slot / HKRN_BLOCK_SIZE;
        int blk_off = slot % HKRN_BLOCK_SIZE;
        int64_t kv_base = (((int64_t)phys_blk * HKRN_HK + kh) * HKRN_BLOCK_SIZE + blk_off) * HKRN_DH;
        hip_bfloat16* dst_k = k_cache_layer + kv_base;
        hip_bfloat16* dst_v = v_cache_layer + kv_base;
        if (kv_dup_mode == 2) {{
            for (int d = tid; d < HKRN_DH; d += blockDim.x) {{
                dst_k[d] = src_v[d];
                dst_v[d] = src_v[d];
            }}
        }} else {{
            for (int d = tid; d < HALF_ROT; d += blockDim.x) {{
                float freq = 1.0f / powf(HKRN_ROPE_THETA, (2.0f * (float)d) / (float)HKRN_ROT_DIM);
                float cs, sn; sincosf((float)pos * freq, &sn, &cs);
                float x0 = buf[d], x1 = buf[d + HALF_ROT];
                hip_bfloat16 r0 = f32_to_bf16(x0 * cs - x1 * sn);
                hip_bfloat16 r1 = f32_to_bf16(x1 * cs + x0 * sn);
                dst_k[d] = r0;
                dst_k[d + HALF_ROT] = r1;
                if (kv_dup_mode == 1) {{
                    dst_v[d] = r0;
                    dst_v[d + HALF_ROT] = r1;
                }}
            }}
            for (int d = HKRN_ROT_DIM + tid; d < HKRN_DH; d += blockDim.x) {{
                hip_bfloat16 r = f32_to_bf16(buf[d]);
                dst_k[d] = r;
                if (kv_dup_mode == 1) dst_v[d] = r;
            }}
            if (kv_dup_mode == 0) {{
                for (int d = tid; d < HKRN_DH; d += blockDim.x) dst_v[d] = src_v[d];
            }}
        }}
    }}
}}

__global__ void timely_hybrid_attn_gate_bf16(
    hip_bfloat16* __restrict__ attn_out,
    const hip_bfloat16* __restrict__ gate,
    int total_elems
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float a = bf16_to_f32(attn_out[idx]);
    float g = bf16_to_f32(gate[idx]);
    attn_out[idx] = f32_to_bf16(a / (1.0f + expf(-g)));
}}

__global__ void timely_hybrid_causal_conv1d_silu_bf16(
    hip_bfloat16* __restrict__ qkv,
    hip_bfloat16* __restrict__ conv_state,
    const hip_bfloat16* __restrict__ conv_w,
    int M, int C, int qkv_stride
) {{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w[HKRN_CONV_K];
    float s[HKRN_CONV_K];
    #pragma unroll
    for (int k = 0; k < HKRN_CONV_K; ++k) {{
        w[k] = bf16_to_f32(conv_w[(int64_t)c * HKRN_CONV_K + k]);
        s[k] = bf16_to_f32(conv_state[(int64_t)c * HKRN_CONV_K + k]);
    }}
    for (int t = 0; t < M; ++t) {{
        float x = bf16_to_f32(qkv[(int64_t)t * qkv_stride + c]);
        #pragma unroll
        for (int k = 0; k + 1 < HKRN_CONV_K; ++k) s[k] = s[k + 1];
        s[HKRN_CONV_K - 1] = x;
        float y = 0.0f;
        #pragma unroll
        for (int k = 0; k < HKRN_CONV_K; ++k) y += s[k] * w[k];
        y = y / (1.0f + expf(-y));
        qkv[(int64_t)t * qkv_stride + c] = f32_to_bf16(y);
    }}
    #pragma unroll
    for (int k = 0; k < HKRN_CONV_K; ++k) {{
        conv_state[(int64_t)c * HKRN_CONV_K + k] = f32_to_bf16(s[k]);
    }}
}}

__global__ void timely_hybrid_causal_conv1d_silu_batched_bf16(
    hip_bfloat16* __restrict__ qkv,
    hip_bfloat16* __restrict__ conv_pool,
    const int32_t* __restrict__ slot_ids,
    const hip_bfloat16* __restrict__ conv_w,
    size_t conv_slot_elems, int lin_idx, int B, int C, int qkv_stride
) {{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C || b >= B) return;
    int sid = slot_ids[b];
    hip_bfloat16* cs = conv_pool + (size_t)sid * conv_slot_elems + (size_t)lin_idx * C * HKRN_CONV_K;
    float s[HKRN_CONV_K];
    #pragma unroll
    for (int k = 0; k + 1 < HKRN_CONV_K; ++k) {{
        s[k] = bf16_to_f32(cs[(int64_t)c * HKRN_CONV_K + (k + 1)]);
    }}
    s[HKRN_CONV_K - 1] = bf16_to_f32(qkv[(int64_t)b * qkv_stride + c]);
    float y = 0.0f;
    #pragma unroll
    for (int k = 0; k < HKRN_CONV_K; ++k) {{
        y += s[k] * bf16_to_f32(conv_w[(int64_t)c * HKRN_CONV_K + k]);
    }}
    y = y / (1.0f + expf(-y));
    qkv[(int64_t)b * qkv_stride + c] = f32_to_bf16(y);
    #pragma unroll
    for (int k = 0; k < HKRN_CONV_K; ++k) {{
        cs[(int64_t)c * HKRN_CONV_K + k] = f32_to_bf16(s[k]);
    }}
}}

__global__ void timely_hybrid_gated_deltanet_bf16(
    const hip_bfloat16* __restrict__ qkv,
    const hip_bfloat16* __restrict__ z_in,
    const hip_bfloat16* __restrict__ a_in,
    const hip_bfloat16* __restrict__ b_in,
    int qkv_stride, int z_stride, int a_stride, int b_stride,
    const hip_bfloat16* __restrict__ A_log,
    const hip_bfloat16* __restrict__ dt_bias,
    const hip_bfloat16* __restrict__ norm_w,
    float* __restrict__ rec_state,
    hip_bfloat16* __restrict__ out,
    int M
) {{
    int hv = blockIdx.x;
    int dv = threadIdx.x;
    if (hv >= HKRN_HV_LIN || dv >= HKRN_DV_LIN) return;
    int hk = hv / (HKRN_HV_LIN / HKRN_HK_LIN);

    constexpr int Q_DIM_LIN = HKRN_HK_LIN * HKRN_DK_LIN;
    constexpr int K_OFF_LIN = Q_DIM_LIN;
    constexpr int V_OFF_LIN = 2 * Q_DIM_LIN;
    __shared__ float sq[HKRN_DK_LIN], sk[HKRN_DK_LIN], smem[32];
    __shared__ float s_qscale, s_kscale, s_yscale, s_gexp, s_beta;
    float* state_hv = rec_state + (int64_t)hv * HKRN_DK_LIN * HKRN_DV_LIN;

    float s_col[HKRN_DK_LIN];
    for (int dk = 0; dk < HKRN_DK_LIN; ++dk) s_col[dk] = state_hv[(int64_t)dk * HKRN_DV_LIN + dv];

    float neg_exp_A = -expf(bf16_to_f32(A_log[hv]));
    float dt_b = bf16_to_f32(dt_bias[hv]);
    float nw = bf16_to_f32(norm_w[dv]);
    const float q_scale = rsqrtf((float)HKRN_DK_LIN);

    for (int t = 0; t < M; ++t) {{
        const hip_bfloat16* row = qkv + (int64_t)t * qkv_stride;
        float q_part = 0.0f, k_part = 0.0f;
        for (int dk = dv; dk < HKRN_DK_LIN; dk += blockDim.x) {{
            float qv = bf16_to_f32(row[(int64_t)hk * HKRN_DK_LIN + dk]);
            float kv = bf16_to_f32(row[(int64_t)K_OFF_LIN + (int64_t)hk * HKRN_DK_LIN + dk]);
            sq[dk] = qv;
            sk[dk] = kv;
            q_part += qv * qv;
            k_part += kv * kv;
        }}
        float vv = bf16_to_f32(row[(int64_t)V_OFF_LIN + (int64_t)hv * HKRN_DV_LIN + dv]);

        float q_sq = block_reduce_sum(q_part, smem);
        __syncthreads();
        if (dv == 0) s_qscale = rsqrtf(q_sq + 1e-6f) * q_scale;
        __syncthreads();

        float k_sq = block_reduce_sum(k_part, smem);
        __syncthreads();
        if (dv == 0) {{
            s_kscale = rsqrtf(k_sq + 1e-6f);
            float x = bf16_to_f32(a_in[(int64_t)t * a_stride + hv]) + dt_b;
            float sp = (x > 20.0f) ? x : log1pf(expf(x));
            s_gexp = expf(neg_exp_A * sp);
            float bv = bf16_to_f32(b_in[(int64_t)t * b_stride + hv]);
            s_beta = 1.0f / (1.0f + expf(-bv));
        }}
        __syncthreads();
        for (int dk = dv; dk < HKRN_DK_LIN; dk += blockDim.x) {{
            sq[dk] *= s_qscale;
            sk[dk] *= s_kscale;
        }}
        __syncthreads();

        float gexp = s_gexp, beta = s_beta;
        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int dk = 0; dk < HKRN_DK_LIN; ++dk) {{
            s_col[dk] *= gexp;
            kv_mem = fmaf(s_col[dk], sk[dk], kv_mem);
        }}
        float delta = (vv - kv_mem) * beta;
        float yv = 0.0f;
        #pragma unroll 4
        for (int dk = 0; dk < HKRN_DK_LIN; ++dk) {{
            s_col[dk] = fmaf(sk[dk], delta, s_col[dk]);
            yv = fmaf(s_col[dk], sq[dk], yv);
        }}

        float y_sq = block_reduce_sum(yv * yv, smem);
        __syncthreads();
        if (dv == 0) s_yscale = rsqrtf(y_sq / (float)HKRN_DV_LIN + HKRN_RMS_EPS);
        __syncthreads();
        float yn = bf16_to_f32(f32_to_bf16(yv * s_yscale)) * nw;
        float zv = bf16_to_f32(z_in[(int64_t)t * z_stride + (int64_t)hv * HKRN_DV_LIN + dv]);
        float z_silu = zv / (1.0f + expf(-zv));
        out[(int64_t)t * HKRN_HV_LIN * HKRN_DV_LIN + (int64_t)hv * HKRN_DV_LIN + dv] = f32_to_bf16(yn * z_silu);
        __syncthreads();
    }}

    for (int dk = 0; dk < HKRN_DK_LIN; ++dk) state_hv[(int64_t)dk * HKRN_DV_LIN + dv] = s_col[dk];
}}

__global__ void timely_hybrid_gated_deltanet_batched_bf16(
    const hip_bfloat16* __restrict__ qkv,
    const hip_bfloat16* __restrict__ z_in,
    const hip_bfloat16* __restrict__ a_in,
    const hip_bfloat16* __restrict__ b_in,
    int qkv_stride, int z_stride, int a_stride, int b_stride,
    const hip_bfloat16* __restrict__ A_log,
    const hip_bfloat16* __restrict__ dt_bias,
    const hip_bfloat16* __restrict__ norm_w,
    float* __restrict__ rec_pool,
    const int32_t* __restrict__ slot_ids,
    size_t rec_slot_elems, int lin_idx,
    hip_bfloat16* __restrict__ out,
    int B
) {{
    int hv = blockIdx.x;
    int b = blockIdx.y;
    int dv = threadIdx.x;
    if (hv >= HKRN_HV_LIN || b >= B || dv >= HKRN_DV_LIN) return;
    int hk = hv / (HKRN_HV_LIN / HKRN_HK_LIN);
    int sid = slot_ids[b];

    constexpr int Q_DIM_LIN = HKRN_HK_LIN * HKRN_DK_LIN;
    constexpr int K_OFF_LIN = Q_DIM_LIN;
    constexpr int V_OFF_LIN = 2 * Q_DIM_LIN;
    __shared__ float sq[HKRN_DK_LIN], sk[HKRN_DK_LIN], smem[32];
    __shared__ float s_qscale, s_kscale, s_yscale, s_gexp, s_beta;
    float* state_hv = rec_pool + (size_t)sid * rec_slot_elems
        + ((size_t)lin_idx * HKRN_HV_LIN + hv) * HKRN_DK_LIN * HKRN_DV_LIN;

    const hip_bfloat16* row = qkv + (int64_t)b * qkv_stride;
    float q_part = 0.0f, k_part = 0.0f;
    for (int dk = dv; dk < HKRN_DK_LIN; dk += blockDim.x) {{
        float qv = bf16_to_f32(row[(int64_t)hk * HKRN_DK_LIN + dk]);
        float kv = bf16_to_f32(row[(int64_t)K_OFF_LIN + (int64_t)hk * HKRN_DK_LIN + dk]);
        sq[dk] = qv;
        sk[dk] = kv;
        q_part += qv * qv;
        k_part += kv * kv;
    }}
    float vv = bf16_to_f32(row[(int64_t)V_OFF_LIN + (int64_t)hv * HKRN_DV_LIN + dv]);

    const float q_scale = rsqrtf((float)HKRN_DK_LIN);
    float q_sq = block_reduce_sum(q_part, smem);
    __syncthreads();
    if (dv == 0) s_qscale = rsqrtf(q_sq + 1e-6f) * q_scale;
    __syncthreads();

    float k_sq = block_reduce_sum(k_part, smem);
    __syncthreads();
    if (dv == 0) {{
        s_kscale = rsqrtf(k_sq + 1e-6f);
        float neg_exp_A = -expf(bf16_to_f32(A_log[hv]));
        float x = bf16_to_f32(a_in[(int64_t)b * a_stride + hv]) + bf16_to_f32(dt_bias[hv]);
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        s_gexp = expf(neg_exp_A * sp);
        float bv = bf16_to_f32(b_in[(int64_t)b * b_stride + hv]);
        s_beta = 1.0f / (1.0f + expf(-bv));
    }}
    __syncthreads();
    for (int dk = dv; dk < HKRN_DK_LIN; dk += blockDim.x) {{
        sq[dk] *= s_qscale;
        sk[dk] *= s_kscale;
    }}
    __syncthreads();

    float gexp = s_gexp, beta = s_beta;
    float s_col[HKRN_DK_LIN];
    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int dk = 0; dk < HKRN_DK_LIN; ++dk) {{
        float sv = state_hv[(int64_t)dk * HKRN_DV_LIN + dv] * gexp;
        s_col[dk] = sv;
        kv_mem = fmaf(sv, sk[dk], kv_mem);
    }}
    float delta = (vv - kv_mem) * beta;
    float yv = 0.0f;
    #pragma unroll 4
    for (int dk = 0; dk < HKRN_DK_LIN; ++dk) {{
        float sv = fmaf(sk[dk], delta, s_col[dk]);
        state_hv[(int64_t)dk * HKRN_DV_LIN + dv] = sv;
        yv = fmaf(sv, sq[dk], yv);
    }}

    float y_sq = block_reduce_sum(yv * yv, smem);
    __syncthreads();
    if (dv == 0) s_yscale = rsqrtf(y_sq / (float)HKRN_DV_LIN + HKRN_RMS_EPS);
    __syncthreads();
    float yn = bf16_to_f32(f32_to_bf16(yv * s_yscale)) * bf16_to_f32(norm_w[dv]);
    float zv = bf16_to_f32(z_in[(int64_t)b * z_stride + (int64_t)hv * HKRN_DV_LIN + dv]);
    float z_silu = zv / (1.0f + expf(-zv));
    out[(int64_t)b * HKRN_HV_LIN * HKRN_DV_LIN + (int64_t)hv * HKRN_DV_LIN + dv] = f32_to_bf16(yn * z_silu);
}}

}} // namespace timelyrt_kernels
'''


def emit_hybrid_engine_cpp(host_ir: L3HostIR) -> str:
    mc = host_ir.model_config
    spec = _inspect_hybrid_ir(host_ir)
    L = spec["L"]
    L_full = len(spec["full_indices"])
    L_lin = len(spec["lin_indices"])
    D = int(mc.get("D", 5120))
    I = int(mc.get("I", 17408))
    V = int(mc.get("V", 248320))
    Hq = int(mc.get("Hq", 24))
    Hk = int(mc.get("Hk", 4))
    Dh = int(mc.get("Dh", 256))
    rotary_dim = int(mc.get("ROTARY_DIM", min(64, Dh)))
    rope_theta = float(mc.get("ROPE_THETA", 10000000.0))
    hk_lin = int(mc.get("LINEAR_NUM_K_HEADS", mc.get("Hk_lin", 16)))
    hv_lin = int(mc.get("LINEAR_NUM_V_HEADS", mc.get("Hv_lin", 48)))
    dk_lin = int(mc.get("LINEAR_KEY_DIM", mc.get("Dk_lin", 128)))
    dv_lin = int(mc.get("LINEAR_VAL_DIM", mc.get("Dv_lin", 128)))
    conv_k = int(mc.get("CONV_WINDOW", mc.get("conv_k", 4)))
    rms_eps = float(mc.get("RMS_EPS", 1e-6))

    is_full_init = ", ".join("true" if x else "false" for x in spec["is_full_arr"])
    act_kernel = spec["act_kernel"]
    merge_gate_up_int = 1 if spec["merge_gate_up"] else 0
    merge_full_qkv_int = 1 if spec["merge_full_qkv"] else 0
    merge_lin_in_int = 1 if spec["merge_lin_in"] else 0
    has_qk_norm_int = 1 if spec["has_qk_norm"] else 0
    has_conv1d_int = 1 if spec["has_conv1d"] else 0
    full_ops_str = ", ".join(spec["full_ops"][:24])
    lin_ops_str = ", ".join(spec["lin_ops"][:24])

    full_kv_mode = spec["full_kv_mode"]
    kv_dst_pair = "vl, kl" if full_kv_mode == "swap" else "kl, vl"
    kv_dup_flag = 1 if full_kv_mode == "dup_k" else (2 if full_kv_mode == "dup_v" else 0)
    h_attn_k = "kl" if spec["full_attn_k_src"] == "k" else "vl"
    h_attn_v = "vl" if spec["full_attn_v_src"] == "v" else "kl"
    need_res_mid = bool(spec["full_res2_orig_h"] or spec["lin_res2_orig_h"])
    res_mid_alloc = "        TIMELY_HIP_CHECK(hipMalloc(&act_res_mid,  T * HCFG_D * 2));\n" if need_res_mid else ""

    def _hyb_res1(orig_h: bool, m_expr: str) -> str:
        if orig_h:
            return (
                f"hipLaunchKernelGGL(timely_hybrid_res_rms_norm_1p_out_bf16, dim3({m_expr}), dim3(BLOCK_THREADS), 0, s_comp,\n"
                f"                        act_hidden, act_proj_out, lw.post_norm, act_res_mid, act_norm, {m_expr}, HCFG_D, HCFG_RMS_EPS);"
            )
        return (
            f"hipLaunchKernelGGL(timely_hybrid_res_rms_norm_1p_bf16, dim3({m_expr}), dim3(BLOCK_THREADS), 0, s_comp,\n"
            f"                        act_hidden, act_proj_out, lw.post_norm, act_norm, {m_expr}, HCFG_D, HCFG_RMS_EPS);"
        )

    full_res1_pre = _hyb_res1(spec["full_res2_orig_h"], "M_cur")
    lin_res1_pre = _hyb_res1(spec["lin_res2_orig_h"], "M_cur")
    full_res1_dec = _hyb_res1(spec["full_res2_orig_h"], "B")
    lin_res1_dec = _hyb_res1(spec["lin_res2_orig_h"], "B")

    if spec["merge_full_qkv"]:
        full_w_load = '''uint64_t qkv_b = 0;
                lw.qkv_w = (hip_bfloat16*)loader.load_merged_rows_to_device(
                    {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, qkv_b);'''
        full_qkv_emit_prefill = f'''gemm(M_cur, HCFG_FULL_QKV, HCFG_D, act_norm, lw.qkv_w, act_full_qkv);
                    hipLaunchKernelGGL(timely_hybrid_full_qk_rope_kv_bf16,
                        dim3(M_cur, HCFG_HQ + HCFG_HK), dim3(BLOCK_THREADS), 0, s_comp,
                        act_full_qkv, act_full_qkv + HCFG_FULL_QG, act_full_qkv + HCFG_FULL_QG + HCFG_FULL_KV,
                        HCFG_FULL_QKV, HCFG_FULL_QKV, HCFG_FULL_QKV,
                        lw.q_norm, lw.k_norm, d_positions, d_slots,
                        act_q, act_gate, {kv_dst_pair}, M_cur, {kv_dup_flag});'''
        full_qkv_emit_decode = f'''gemm(B, HCFG_FULL_QKV, HCFG_D, act_norm, lw.qkv_w, act_full_qkv);
                hipLaunchKernelGGL(timely_hybrid_full_qk_rope_kv_bf16,
                    dim3(B, HCFG_HQ + HCFG_HK), dim3(BLOCK_THREADS), 0, s_comp,
                    act_full_qkv, act_full_qkv + HCFG_FULL_QG, act_full_qkv + HCFG_FULL_QG + HCFG_FULL_KV,
                    HCFG_FULL_QKV, HCFG_FULL_QKV, HCFG_FULL_QKV,
                    lw.q_norm, lw.k_norm, d_positions, d_slots,
                    act_q, act_gate, {kv_dst_pair}, B, {kv_dup_flag});'''
    else:
        full_w_load = '''lw.q_proj = (hip_bfloat16*)loader.load_to_device(p + "self_attn.q_proj.weight", (uint64_t)HCFG_FULL_QG * HCFG_D * 2);
                lw.k_proj = (hip_bfloat16*)loader.load_to_device(p + "self_attn.k_proj.weight", (uint64_t)HCFG_FULL_KV * HCFG_D * 2);
                lw.v_proj = (hip_bfloat16*)loader.load_to_device(p + "self_attn.v_proj.weight", (uint64_t)HCFG_FULL_KV * HCFG_D * 2);'''
        full_qkv_emit_prefill = f'''gemm(M_cur, HCFG_FULL_QG, HCFG_D, act_norm, lw.q_proj, act_qg);
                    gemm(M_cur, HCFG_FULL_KV, HCFG_D, act_norm, lw.k_proj, act_k);
                    gemm(M_cur, HCFG_FULL_KV, HCFG_D, act_norm, lw.v_proj, act_v);
                    hipLaunchKernelGGL(timely_hybrid_full_qk_rope_kv_bf16,
                        dim3(M_cur, HCFG_HQ + HCFG_HK), dim3(BLOCK_THREADS), 0, s_comp,
                        act_qg, act_k, act_v,
                        HCFG_FULL_QG, HCFG_FULL_KV, HCFG_FULL_KV,
                        lw.q_norm, lw.k_norm, d_positions, d_slots,
                        act_q, act_gate, {kv_dst_pair}, M_cur, {kv_dup_flag});'''
        full_qkv_emit_decode = f'''gemm(B, HCFG_FULL_QG, HCFG_D, act_norm, lw.q_proj, act_qg);
                gemm(B, HCFG_FULL_KV, HCFG_D, act_norm, lw.k_proj, act_k);
                gemm(B, HCFG_FULL_KV, HCFG_D, act_norm, lw.v_proj, act_v);
                hipLaunchKernelGGL(timely_hybrid_full_qk_rope_kv_bf16,
                    dim3(B, HCFG_HQ + HCFG_HK), dim3(BLOCK_THREADS), 0, s_comp,
                    act_qg, act_k, act_v,
                    HCFG_FULL_QG, HCFG_FULL_KV, HCFG_FULL_KV,
                    lw.q_norm, lw.k_norm, d_positions, d_slots,
                    act_q, act_gate, {kv_dst_pair}, B, {kv_dup_flag});'''

    if spec["merge_lin_in"]:
        lin_w_load = '''uint64_t lin_b = 0;
                lw.in_proj_all = (hip_bfloat16*)loader.load_merged_rows_to_device(
                    {p + "linear_attn.in_proj_qkv.weight", p + "linear_attn.in_proj_z.weight",
                     p + "linear_attn.in_proj_a.weight", p + "linear_attn.in_proj_b.weight"}, lin_b);'''
        lin_proj_emit_prefill = '''gemm(M_cur, HCFG_LIN_ALL, HCFG_D, act_norm, lw.in_proj_all, act_lin_all);
                    if constexpr (HCFG_HAS_CONV1D != 0) {
                        hipLaunchKernelGGL(timely_hybrid_causal_conv1d_silu_bf16,
                            dim3((HCFG_QKV_LIN + 255) / 256), dim3(256), 0, s_comp,
                            act_lin_all, c_st, lw.conv1d_w, M_cur, HCFG_QKV_LIN, HCFG_LIN_ALL);
                    }
                    hipLaunchKernelGGL(timely_hybrid_gated_deltanet_bf16,
                        dim3(HCFG_HV_LIN), dim3(HCFG_DV_LIN), 0, s_comp,
                        act_lin_all, act_lin_all + HCFG_QKV_LIN,
                        act_lin_all + HCFG_QKV_LIN + HCFG_LIN_Z,
                        act_lin_all + HCFG_QKV_LIN + HCFG_LIN_Z + HCFG_HV_LIN,
                        HCFG_LIN_ALL, HCFG_LIN_ALL, HCFG_LIN_ALL, HCFG_LIN_ALL,
                        lw.A_log, lw.dt_bias, lw.lin_norm, r_st, act_lin_out, M_cur);'''
        lin_proj_emit_decode = '''gemm(B, HCFG_LIN_ALL, HCFG_D, act_norm, lw.in_proj_all, act_lin_all);
                if constexpr (HCFG_HAS_CONV1D != 0) {
                    hipLaunchKernelGGL(timely_hybrid_causal_conv1d_silu_batched_bf16,
                        dim3((HCFG_QKV_LIN + 255) / 256, B), dim3(256), 0, s_comp,
                        act_lin_all, d_conv_states, d_lin_slot_ids, lw.conv1d_w,
                        conv_slot_elems, lw.sub_idx, B, HCFG_QKV_LIN, HCFG_LIN_ALL);
                }
                hipLaunchKernelGGL(timely_hybrid_gated_deltanet_batched_bf16,
                    dim3(HCFG_HV_LIN, B), dim3(HCFG_DV_LIN), 0, s_comp,
                    act_lin_all, act_lin_all + HCFG_QKV_LIN,
                    act_lin_all + HCFG_QKV_LIN + HCFG_LIN_Z,
                    act_lin_all + HCFG_QKV_LIN + HCFG_LIN_Z + HCFG_HV_LIN,
                    HCFG_LIN_ALL, HCFG_LIN_ALL, HCFG_LIN_ALL, HCFG_LIN_ALL,
                    lw.A_log, lw.dt_bias, lw.lin_norm,
                    d_rec_states, d_lin_slot_ids, rec_slot_elems, lw.sub_idx, act_lin_out, B);'''
    else:
        lin_w_load = '''lw.in_proj_qkv = (hip_bfloat16*)loader.load_to_device(p + "linear_attn.in_proj_qkv.weight", (uint64_t)HCFG_QKV_LIN * HCFG_D * 2);
                lw.in_proj_z = (hip_bfloat16*)loader.load_to_device(p + "linear_attn.in_proj_z.weight", (uint64_t)HCFG_LIN_Z * HCFG_D * 2);
                lw.in_proj_a = (hip_bfloat16*)loader.load_to_device(p + "linear_attn.in_proj_a.weight", (uint64_t)HCFG_HV_LIN * HCFG_D * 2);
                lw.in_proj_b = (hip_bfloat16*)loader.load_to_device(p + "linear_attn.in_proj_b.weight", (uint64_t)HCFG_HV_LIN * HCFG_D * 2);'''
        lin_proj_emit_prefill = '''gemm(M_cur, HCFG_QKV_LIN, HCFG_D, act_norm, lw.in_proj_qkv, act_qkv_lin);
                    gemm(M_cur, HCFG_LIN_Z, HCFG_D, act_norm, lw.in_proj_z, act_z);
                    gemm(M_cur, HCFG_HV_LIN, HCFG_D, act_norm, lw.in_proj_a, act_a);
                    gemm(M_cur, HCFG_HV_LIN, HCFG_D, act_norm, lw.in_proj_b, act_b);
                    if constexpr (HCFG_HAS_CONV1D != 0) {
                        hipLaunchKernelGGL(timely_hybrid_causal_conv1d_silu_bf16,
                            dim3((HCFG_QKV_LIN + 255) / 256), dim3(256), 0, s_comp,
                            act_qkv_lin, c_st, lw.conv1d_w, M_cur, HCFG_QKV_LIN, HCFG_QKV_LIN);
                    }
                    hipLaunchKernelGGL(timely_hybrid_gated_deltanet_bf16,
                        dim3(HCFG_HV_LIN), dim3(HCFG_DV_LIN), 0, s_comp,
                        act_qkv_lin, act_z, act_a, act_b,
                        HCFG_QKV_LIN, HCFG_LIN_Z, HCFG_HV_LIN, HCFG_HV_LIN,
                        lw.A_log, lw.dt_bias, lw.lin_norm, r_st, act_lin_out, M_cur);'''
        lin_proj_emit_decode = '''gemm(B, HCFG_QKV_LIN, HCFG_D, act_norm, lw.in_proj_qkv, act_qkv_lin);
                gemm(B, HCFG_LIN_Z, HCFG_D, act_norm, lw.in_proj_z, act_z);
                gemm(B, HCFG_HV_LIN, HCFG_D, act_norm, lw.in_proj_a, act_a);
                gemm(B, HCFG_HV_LIN, HCFG_D, act_norm, lw.in_proj_b, act_b);
                if constexpr (HCFG_HAS_CONV1D != 0) {
                    hipLaunchKernelGGL(timely_hybrid_causal_conv1d_silu_batched_bf16,
                        dim3((HCFG_QKV_LIN + 255) / 256, B), dim3(256), 0, s_comp,
                        act_qkv_lin, d_conv_states, d_lin_slot_ids, lw.conv1d_w,
                        conv_slot_elems, lw.sub_idx, B, HCFG_QKV_LIN, HCFG_QKV_LIN);
                }
                hipLaunchKernelGGL(timely_hybrid_gated_deltanet_batched_bf16,
                    dim3(HCFG_HV_LIN, B), dim3(HCFG_DV_LIN), 0, s_comp,
                    act_qkv_lin, act_z, act_a, act_b,
                    HCFG_QKV_LIN, HCFG_LIN_Z, HCFG_HV_LIN, HCFG_HV_LIN,
                    lw.A_log, lw.dt_bias, lw.lin_norm,
                    d_rec_states, d_lin_slot_ids, rec_slot_elems, lw.sub_idx, act_lin_out, B);'''

    if spec["merge_gate_up"]:
        ffn_gemm_emit = f'''gemm(M_cur, 2 * HCFG_I, HCFG_D, act_norm, lw.gate_up_w, act_gate_up);
                hipLaunchKernelGGL({act_kernel}, dim3(M_cur), dim3(BLOCK_THREADS), 0, s_comp,
                    act_gate_up, act_silu, M_cur, HCFG_I);'''
        ffn_weight_load = '''uint64_t gu_b = 0;
            lw.gate_up_w = (hip_bfloat16*)loader.load_merged_rows_to_device(
                {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, gu_b);'''
    else:
        hyb_gu_w0 = "lw.gate_proj" if spec["act_in0_role"] == "gate" else "lw.up_proj"
        hyb_gu_w1 = "lw.gate_proj" if spec["act_in1_role"] == "gate" else "lw.up_proj"
        ffn_gemm_emit = f'''gemm(M_cur, HCFG_I, HCFG_D, act_norm, {hyb_gu_w0}, act_gate_up);
                gemm(M_cur, HCFG_I, HCFG_D, act_norm, {hyb_gu_w1}, act_gate_up + (size_t)M_cur * HCFG_I);
                hipLaunchKernelGGL(timely_hybrid_split_act_mul_bf16, dim3(M_cur), dim3(BLOCK_THREADS), 0, s_comp,
                    act_gate_up, act_gate_up + (size_t)M_cur * HCFG_I, act_silu, M_cur, HCFG_I, {1 if spec["use_gelu"] else 0});'''
        ffn_weight_load = '''lw.gate_proj = (hip_bfloat16*)loader.load_to_device(p + "mlp.gate_proj.weight", (uint64_t)HCFG_I * HCFG_D * 2);
            lw.up_proj = (hip_bfloat16*)loader.load_to_device(p + "mlp.up_proj.weight", (uint64_t)HCFG_I * HCFG_D * 2);'''

    return f'''// Auto-generated by TimelyRT L3 Host IR -> AST-Driven Pure-Library 64-Layer Hybrid Engine (Round 3 P1-4)
// Module: {host_ir.module_name} | Arch: {host_ir.model_arch} | Policy: {host_ir.timeof_policy}
// Lowered AST Full-Attn Layers ({L_full}): {spec["full_indices"]}
// Lowered AST Full-Attn Ops: {full_ops_str}
// Lowered AST Linear-Attn Layers ({L_lin}): {spec["lin_indices"][:8]}...
// Lowered AST Linear-Attn Ops: {lin_ops_str}
// Lowered AST Activation: {act_kernel} | MergeGateUp={merge_gate_up_int} | QKNorm={has_qk_norm_int} | Conv1D={has_conv1d_int} | FullKV={full_kv_mode} | FullAttn=({spec["full_attn_k_src"]},{spec["full_attn_v_src"]}) | Res2OrigH=(full:{spec["full_res2_orig_h"]},lin:{spec["lin_res2_orig_h"]})

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "timely_hip_rt.hpp"
#ifdef TIMELY_USE_SEPARATE_KERNELS
#include "timely_kernels_api.hpp"
#else
#include "timely_kernels.hip"
#endif

using namespace timelyrt;
using namespace timelyrt_kernels;

static constexpr int HCFG_L = {L};
static constexpr int HCFG_L_FULL = {L_full};
static constexpr int HCFG_L_LIN = {L_lin};
static constexpr bool HCFG_IS_FULL[HCFG_L] = {{ {is_full_init} }};
static constexpr int HCFG_D = {D};
static constexpr int HCFG_I = {I};
static constexpr int HCFG_V = {V};
static constexpr int HCFG_HQ = {Hq};
static constexpr int HCFG_HK = {Hk};
static constexpr int HCFG_DH = {Dh};
static constexpr int HCFG_ROT_DIM = {rotary_dim};
static_assert(HCFG_ROT_DIM > 0 && HCFG_ROT_DIM <= HCFG_DH && (HCFG_ROT_DIM % 2 == 0),
              "HCFG_ROT_DIM must be even and in (0, HCFG_DH]");
static constexpr float HCFG_ROPE_THETA = {rope_theta}f;
static constexpr int HCFG_HK_LIN = {hk_lin};
static constexpr int HCFG_HV_LIN = {hv_lin};
static constexpr int HCFG_DK_LIN = {dk_lin};
static constexpr int HCFG_DV_LIN = {dv_lin};
static constexpr int HCFG_QKV_LIN = 2 * HCFG_HK_LIN * HCFG_DK_LIN + HCFG_HV_LIN * HCFG_DV_LIN;
static constexpr int HCFG_LIN_Z = HCFG_HV_LIN * HCFG_DV_LIN;
static constexpr int HCFG_LIN_ALL = HCFG_QKV_LIN + HCFG_LIN_Z + 2 * HCFG_HV_LIN;
static constexpr int HCFG_FULL_QG = HCFG_HQ * 2 * HCFG_DH;
static constexpr int HCFG_FULL_KV = HCFG_HK * HCFG_DH;
static constexpr int HCFG_FULL_QKV = HCFG_FULL_QG + 2 * HCFG_FULL_KV;
static constexpr int HCFG_CONV_K = {conv_k};
static constexpr int HCFG_BLOCK_SIZE = 16;
static constexpr float HCFG_RMS_EPS = {rms_eps}f;
static constexpr int HCFG_MERGE_GATE_UP = {merge_gate_up_int};
static constexpr int HCFG_MERGE_FULL_QKV = {merge_full_qkv_int};
static constexpr int HCFG_MERGE_LIN_IN = {merge_lin_in_int};
static constexpr int HCFG_HAS_QK_NORM = {has_qk_norm_int};
static constexpr int HCFG_HAS_CONV1D = {has_conv1d_int};
static constexpr int HCFG_MAX_BATCH = 16;
static constexpr int HCFG_CHUNK_SIZE = {int(host_ir.schedule_config.get("chunk_size", 1024))};
static constexpr int HCFG_MAX_PREFIX_ENTRIES = 64;

struct HybridLayerWeights {{
    bool is_full = false;
    int sub_idx = 0;
    hip_bfloat16 *in_norm = nullptr, *post_norm = nullptr;
    hip_bfloat16 *gate_up_w = nullptr, *gate_proj = nullptr, *up_proj = nullptr, *down_proj = nullptr;
    // Full attention
    hip_bfloat16 *qkv_w = nullptr, *q_proj = nullptr, *k_proj = nullptr, *v_proj = nullptr;
    hip_bfloat16 *q_norm = nullptr, *k_norm = nullptr, *o_proj = nullptr;
    // Linear GatedDeltaNet
    hip_bfloat16 *in_proj_all = nullptr, *in_proj_qkv = nullptr, *in_proj_z = nullptr, *in_proj_a = nullptr, *in_proj_b = nullptr;
    hip_bfloat16 *conv1d_w = nullptr, *A_log = nullptr, *dt_bias = nullptr, *lin_norm = nullptr, *out_proj = nullptr;
}};

struct HybridPrefixEntry {{
    bool valid = false;
    uint64_t hash = 0;
    uint64_t lru_stamp = 0;
    int prefix_len = 0;
    int snap_slot = -1;
    std::vector<int32_t> kv_blocks;
    std::vector<int32_t> prefix_toks;
}};

static inline uint64_t hash_prefix_tokens(const int32_t* toks, int n) {{
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; ++i) {{
        h ^= (uint64_t)(uint32_t)toks[i];
        h *= 1099511628211ULL;
    }}
    return h;
}}

struct TimelyHybridHandle {{
    int dev_id = 0;
    hipStream_t s_comp = nullptr;
    hipblasHandle_t blas = nullptr;
    HipBlasLtCache blas_lt;
    FlashPrefillScratch flash_sc;

    hip_bfloat16 *w_embed = nullptr, *w_final_norm = nullptr, *w_lm_head = nullptr;
    HybridLayerWeights layers[HCFG_L];

    int max_toks = HCFG_CHUNK_SIZE;
    int num_linear_slots = 12;
    int num_kv_blocks = 2048;
    int max_blocks_per_req = 256;
    int snap_stride = 256; // Generic block-aligned snapshot stride (auto-snapshots at multiples of 256 toks)

    // Dynamic free-block paged KV allocator + linear slot pool + 3-state Prefix Cache
    std::vector<int32_t> free_kv_blocks;
    std::vector<int32_t> kv_refcount;
    std::vector<int32_t> free_lin_slots;
    std::vector<HybridPrefixEntry> prefix_cache;
    uint64_t lru_clock = 0;
    int total_prefix_hits = 0;
    int total_prefix_snaps = 0;
    int total_prefix_evictions = 0;

    // Physical HBM telemetry (measured via hipMemGetInfo!)
    uint64_t phys_weights_bytes = 0, phys_work_bytes = 0, phys_state_pool_bytes = 0;
    uint64_t free_after_weights_bytes = 0, phys_total_used_bytes = 0;

    // Activations
    hip_bfloat16 *act_hidden = nullptr, *act_norm = nullptr, *act_full_qkv = nullptr, *act_qg = nullptr;
    hip_bfloat16 *act_k = nullptr, *act_v = nullptr, *act_q = nullptr, *act_gate = nullptr;
    hip_bfloat16 *act_attn_out = nullptr, *act_proj_out = nullptr;
    hip_bfloat16 *act_lin_all = nullptr, *act_qkv_lin = nullptr, *act_z = nullptr, *act_a = nullptr, *act_b = nullptr, *act_lin_out = nullptr;
    hip_bfloat16 *act_gate_up = nullptr, *act_silu = nullptr, *act_down_out = nullptr, *act_res_mid = nullptr;
    hip_bfloat16 *act_sample_h = nullptr, *act_logits = nullptr;

    // Heterogeneous 3-State Pool:
    //   1. `paged(16)` KV cache for ONLY Full-Attention layers
    //   2. `ring(4)` conv_state [num_linear_slots, L_lin, 10240, 4] BF16
    //   3. `singleton_snap` rec_state [num_linear_slots, L_lin, 48, 128, 128] FP32
    hip_bfloat16 *d_k_cache = nullptr, *d_v_cache = nullptr;
    hip_bfloat16 *d_conv_states = nullptr;
    float *d_rec_states = nullptr;
    size_t conv_slot_elems = (size_t)HCFG_L_LIN * HCFG_QKV_LIN * HCFG_CONV_K;
    size_t rec_slot_elems = (size_t)HCFG_L_LIN * HCFG_HV_LIN * HCFG_DK_LIN * HCFG_DV_LIN;

    int32_t *d_tok_ids = nullptr, *d_positions = nullptr, *d_slots = nullptr, *d_req_idx = nullptr;
    int32_t *d_lin_slot_ids = nullptr;
    int32_t *d_block_tables = nullptr, *d_samp_rows = nullptr, *d_samp_reqs = nullptr, *d_sampled = nullptr;

    // Pre-allocated pinned host staging buffers (eliminates stack std::vector UAF in hipMemcpyAsync!)
    int32_t *h_tok_ids = nullptr, *h_positions = nullptr, *h_slots = nullptr, *h_req_idx = nullptr;
    int32_t *h_lin_slot_ids = nullptr, *h_block_tables = nullptr;
    int32_t *h_samp_rows = nullptr, *h_samp_reqs = nullptr, *h_sampled = nullptr;

    ~TimelyHybridHandle() {{
        if (s_comp) (void)hipStreamSynchronize(s_comp);
        auto dfree = [](void* p) {{ if (p) (void)hipFree(p); }};
        auto hfree = [](void* p) {{ if (p) (void)hipHostFree(p); }};
        dfree(w_embed);
        if (w_lm_head && w_lm_head != w_embed) dfree(w_lm_head);
        dfree(w_final_norm);
        for (int l = 0; l < HCFG_L; ++l) {{
            auto& lw = layers[l];
            dfree(lw.in_norm); dfree(lw.post_norm);
            dfree(lw.gate_up_w); dfree(lw.gate_proj); dfree(lw.up_proj); dfree(lw.down_proj);
            dfree(lw.qkv_w); dfree(lw.q_proj); dfree(lw.k_proj); dfree(lw.v_proj);
            dfree(lw.q_norm); dfree(lw.k_norm); dfree(lw.o_proj);
            dfree(lw.in_proj_all); dfree(lw.in_proj_qkv); dfree(lw.in_proj_z);
            dfree(lw.in_proj_a); dfree(lw.in_proj_b);
            dfree(lw.conv1d_w); dfree(lw.A_log); dfree(lw.dt_bias); dfree(lw.lin_norm); dfree(lw.out_proj);
        }}
        dfree(act_hidden); dfree(act_norm); dfree(act_full_qkv); dfree(act_qg);
        dfree(act_k); dfree(act_v); dfree(act_q); dfree(act_gate);
        dfree(act_attn_out); dfree(act_proj_out);
        dfree(act_lin_all); dfree(act_qkv_lin); dfree(act_z); dfree(act_a); dfree(act_b); dfree(act_lin_out);
        dfree(act_gate_up); dfree(act_silu); dfree(act_down_out); dfree(act_res_mid);
        dfree(act_sample_h); dfree(act_logits);
        dfree(d_k_cache); dfree(d_v_cache); dfree(d_conv_states); dfree(d_rec_states);
        dfree(d_tok_ids); dfree(d_positions); dfree(d_slots); dfree(d_req_idx);
        dfree(d_lin_slot_ids); dfree(d_block_tables); dfree(d_samp_rows); dfree(d_samp_reqs); dfree(d_sampled);
        hfree(h_tok_ids); hfree(h_positions); hfree(h_slots); hfree(h_req_idx);
        hfree(h_lin_slot_ids); hfree(h_block_tables);
        hfree(h_samp_rows); hfree(h_samp_reqs); hfree(h_sampled);
        if (blas) (void)hipblasDestroy(blas);
        if (s_comp) (void)hipStreamDestroy(s_comp);
    }}

    void gemm(int M, int N, int K, const hip_bfloat16* A, const hip_bfloat16* B, hip_bfloat16* C) {{
        if (M == 1 && (K % 8 == 0)) {{
            hipLaunchKernelGGL(timely_gemv_bf16_nt, dim3((N + 3) / 4, 1), dim3(BLOCK_THREADS), 0, s_comp, A, B, C, M, N, K);
        }} else {{
            blas_lt.gemm_bf16_nt(s_comp, blas, M, N, K, A, B, C);
        }}
    }}

    bool evict_lru_snapshot(int exclude_idx = -1, const std::vector<bool>* protected_mask = nullptr) {{
        int vic = -1;
        uint64_t best_stamp = UINT64_MAX;
        for (int pass = 0; pass < 2 && vic < 0; ++pass) {{
            for (int i = 0; i < (int)prefix_cache.size(); ++i) {{
                if (i == exclude_idx || !prefix_cache[i].valid) continue;
                if (pass == 0 && protected_mask && i < (int)protected_mask->size() && (*protected_mask)[i]) continue;
                if (prefix_cache[i].lru_stamp < best_stamp) {{
                    best_stamp = prefix_cache[i].lru_stamp;
                    vic = i;
                }}
            }}
        }}
        if (vic < 0) return false;
        auto& e = prefix_cache[vic];
        for (int32_t b : e.kv_blocks) release_kv_block(b);
        if (e.snap_slot >= 0) release_lin_slot(e.snap_slot);
        e.valid = false;
        e.hash = 0;
        e.lru_stamp = 0;
        e.prefix_len = 0;
        e.snap_slot = -1;
        e.kv_blocks.clear();
        e.prefix_toks.clear();
        total_prefix_evictions++;
        return true;
    }}

    int32_t alloc_kv_block(int exclude_idx = -1, const std::vector<bool>* protected_mask = nullptr) {{
        while (free_kv_blocks.empty()) {{
            if (!evict_lru_snapshot(exclude_idx, protected_mask)) {{
                return -1;
            }}
        }}
        int32_t blk = free_kv_blocks.back();
        free_kv_blocks.pop_back();
        kv_refcount[blk] = 1;
        return blk;
    }}

    void release_kv_block(int32_t blk) {{
        if (blk < 0 || blk >= num_kv_blocks) return;
        if (kv_refcount[blk] > 0 && --kv_refcount[blk] == 0) {{
            free_kv_blocks.push_back(blk);
        }}
    }}

    int alloc_lin_slot(int exclude_idx = -1, const std::vector<bool>* protected_mask = nullptr) {{
        while (free_lin_slots.empty()) {{
            if (!evict_lru_snapshot(exclude_idx, protected_mask)) {{
                return -1;
            }}
        }}
        int s = free_lin_slots.back();
        free_lin_slots.pop_back();
        return s;
    }}

    void release_lin_slot(int s) {{
        if (s >= 0 && s < num_linear_slots) free_lin_slots.push_back(s);
    }}

    void clear_prefix_cache() {{
        for (auto& e : prefix_cache) {{
            if (!e.valid) continue;
            for (int32_t b : e.kv_blocks) release_kv_block(b);
            if (e.snap_slot >= 0) release_lin_slot(e.snap_slot);
            e.valid = false;
            e.lru_stamp = 0;
            e.kv_blocks.clear();
            e.prefix_toks.clear();
            e.snap_slot = -1;
        }}
        total_prefix_hits = 0;
        total_prefix_snaps = 0;
        total_prefix_evictions = 0;
    }}

    void init(const std::string& model_dir, int dev, int n_lin_slots, double hbm_cap_gb = 0.0) {{
        dev_id = dev;
        num_linear_slots = n_lin_slots;
        TIMELY_HIP_CHECK(hipSetDevice(dev_id));
        TIMELY_HIP_CHECK(hipStreamCreateWithFlags(&s_comp, hipStreamNonBlocking));
        TIMELY_HIPBLAS_CHECK(hipblasCreate(&blas));
        TIMELY_HIPBLAS_CHECK(hipblasSetStream(blas, s_comp));
        blas_lt.init();

        size_t f0 = 0, tot = 0;
        TIMELY_HIP_CHECK(hipMemGetInfo(&f0, &tot));

        SafetensorsLoader loader;
        loader.index_dir(model_dir);
        uint64_t emb_b = (uint64_t)HCFG_V * HCFG_D * 2;
        w_embed = (hip_bfloat16*)loader.load_to_device("model.language_model.embed_tokens.weight", emb_b);
        w_final_norm = (hip_bfloat16*)loader.load_to_device("model.language_model.norm.weight", (uint64_t)HCFG_D * 2);
        w_lm_head = (hip_bfloat16*)loader.load_to_device("lm_head.weight", emb_b);

        int fi = 0, li = 0;
        for (int l = 0; l < HCFG_L; ++l) {{
            std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.is_full = HCFG_IS_FULL[l];
            lw.in_norm = (hip_bfloat16*)loader.load_to_device(p + "input_layernorm.weight", (uint64_t)HCFG_D * 2);
            lw.post_norm = (hip_bfloat16*)loader.load_to_device(p + "post_attention_layernorm.weight", (uint64_t)HCFG_D * 2);
            {ffn_weight_load}
            lw.down_proj = (hip_bfloat16*)loader.load_to_device(p + "mlp.down_proj.weight", (uint64_t)HCFG_D * HCFG_I * 2);
            if (lw.is_full) {{
                lw.sub_idx = fi++;
                {full_w_load}
                lw.q_norm = (hip_bfloat16*)loader.load_to_device(p + "self_attn.q_norm.weight", (uint64_t)HCFG_DH * 2);
                lw.k_norm = (hip_bfloat16*)loader.load_to_device(p + "self_attn.k_norm.weight", (uint64_t)HCFG_DH * 2);
                lw.o_proj = (hip_bfloat16*)loader.load_to_device(p + "self_attn.o_proj.weight", (uint64_t)HCFG_D * HCFG_HQ * HCFG_DH * 2);
            }} else {{
                lw.sub_idx = li++;
                {lin_w_load}
                lw.conv1d_w = (hip_bfloat16*)loader.load_to_device(p + "linear_attn.conv1d.weight", (uint64_t)HCFG_QKV_LIN * HCFG_CONV_K * 2);
                lw.A_log = (hip_bfloat16*)loader.load_to_device(p + "linear_attn.A_log", (uint64_t)HCFG_HV_LIN * 2);
                lw.dt_bias = (hip_bfloat16*)loader.load_to_device(p + "linear_attn.dt_bias", (uint64_t)HCFG_HV_LIN * 2);
                lw.lin_norm = (hip_bfloat16*)loader.load_to_device(p + "linear_attn.norm.weight", (uint64_t)HCFG_DV_LIN * 2);
                lw.out_proj = (hip_bfloat16*)loader.load_to_device(p + "linear_attn.out_proj.weight", (uint64_t)HCFG_D * HCFG_HV_LIN * HCFG_DV_LIN * 2);
            }}
        }}
        size_t f1 = 0;
        TIMELY_HIP_CHECK(hipMemGetInfo(&f1, &tot));
        phys_weights_bytes = (f0 > f1) ? (f0 - f1) : 0;
        free_after_weights_bytes = f1;

        flash_sc.init(HCFG_HQ, HCFG_HK, HCFG_DH); // 0 bytes for single-kernel on-chip MMAC FlashAttn-2!
        size_t T = (size_t)max_toks;
        TIMELY_HIP_CHECK(hipMalloc(&act_hidden,   T * HCFG_D * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_norm,     T * HCFG_D * 2));
        if constexpr (HCFG_MERGE_FULL_QKV != 0) {{
            TIMELY_HIP_CHECK(hipMalloc(&act_full_qkv, T * HCFG_FULL_QKV * 2));
        }} else {{
            TIMELY_HIP_CHECK(hipMalloc(&act_qg,   T * HCFG_FULL_QG * 2));
            TIMELY_HIP_CHECK(hipMalloc(&act_k,    T * HCFG_FULL_KV * 2));
            TIMELY_HIP_CHECK(hipMalloc(&act_v,    T * HCFG_FULL_KV * 2));
        }}
        TIMELY_HIP_CHECK(hipMalloc(&act_q,        T * HCFG_HQ * HCFG_DH * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_gate,     T * HCFG_HQ * HCFG_DH * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_attn_out, T * HCFG_HQ * HCFG_DH * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_proj_out, T * HCFG_D * 2));
        if constexpr (HCFG_MERGE_LIN_IN != 0) {{
            TIMELY_HIP_CHECK(hipMalloc(&act_lin_all, T * HCFG_LIN_ALL * 2));
        }} else {{
            TIMELY_HIP_CHECK(hipMalloc(&act_qkv_lin, T * HCFG_QKV_LIN * 2));
            TIMELY_HIP_CHECK(hipMalloc(&act_z,       T * HCFG_LIN_Z * 2));
            TIMELY_HIP_CHECK(hipMalloc(&act_a,       T * HCFG_HV_LIN * 2));
            TIMELY_HIP_CHECK(hipMalloc(&act_b,       T * HCFG_HV_LIN * 2));
        }}
        TIMELY_HIP_CHECK(hipMalloc(&act_lin_out,  T * HCFG_HV_LIN * HCFG_DV_LIN * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_gate_up,  T * 2 * HCFG_I * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_silu,     T * HCFG_I * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_down_out, T * HCFG_D * 2));
{res_mid_alloc}        TIMELY_HIP_CHECK(hipMalloc(&act_sample_h, (size_t)HCFG_MAX_BATCH * HCFG_D * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_logits,   (size_t)HCFG_MAX_BATCH * HCFG_V * 2));
        TIMELY_HIP_CHECK(hipMalloc(&d_tok_ids, T * 4));
        TIMELY_HIP_CHECK(hipMalloc(&d_positions, T * 4));
        TIMELY_HIP_CHECK(hipMalloc(&d_slots, T * 4));
        TIMELY_HIP_CHECK(hipMalloc(&d_req_idx, T * 4));
        TIMELY_HIP_CHECK(hipMalloc(&d_lin_slot_ids, (size_t)HCFG_MAX_BATCH * 4));
        TIMELY_HIP_CHECK(hipMalloc(&d_block_tables, (size_t)HCFG_MAX_BATCH * max_blocks_per_req * 4));
        TIMELY_HIP_CHECK(hipMalloc(&d_samp_rows, (size_t)HCFG_MAX_BATCH * 4));
        TIMELY_HIP_CHECK(hipMalloc(&d_samp_reqs, (size_t)HCFG_MAX_BATCH * 4));
        TIMELY_HIP_CHECK(hipMalloc(&d_sampled, (size_t)HCFG_MAX_BATCH * 4));
        TIMELY_HIP_CHECK(hipHostMalloc(&h_tok_ids, T * 4));
        TIMELY_HIP_CHECK(hipHostMalloc(&h_positions, T * 4));
        TIMELY_HIP_CHECK(hipHostMalloc(&h_slots, T * 4));
        TIMELY_HIP_CHECK(hipHostMalloc(&h_req_idx, T * 4));
        TIMELY_HIP_CHECK(hipHostMalloc(&h_lin_slot_ids, (size_t)HCFG_MAX_BATCH * 4));
        TIMELY_HIP_CHECK(hipHostMalloc(&h_block_tables, (size_t)HCFG_MAX_BATCH * max_blocks_per_req * 4));
        TIMELY_HIP_CHECK(hipHostMalloc(&h_samp_rows, (size_t)HCFG_MAX_BATCH * 4));
        TIMELY_HIP_CHECK(hipHostMalloc(&h_samp_reqs, (size_t)HCFG_MAX_BATCH * 4));
        TIMELY_HIP_CHECK(hipHostMalloc(&h_sampled, (size_t)HCFG_MAX_BATCH * 4));

        size_t f2 = 0;
        TIMELY_HIP_CHECK(hipMemGetInfo(&f2, &tot));
        phys_work_bytes = (f1 > f2) ? (f1 - f2) : 0;

        // Allocate Heterogeneous 3-State Pool inside remaining HBM
        size_t lin_bytes = (size_t)num_linear_slots * (conv_slot_elems * 2ULL + rec_slot_elems * 4ULL);
        TIMELY_HIP_CHECK(hipMalloc(&d_conv_states, (size_t)num_linear_slots * conv_slot_elems * 2ULL));
        TIMELY_HIP_CHECK(hipMalloc(&d_rec_states,  (size_t)num_linear_slots * rec_slot_elems * 4ULL));

        size_t f3 = 0;
        TIMELY_HIP_CHECK(hipMemGetInfo(&f3, &tot));
        uint64_t kv_avail = (f3 > 512ULL * 1024 * 1024) ? (f3 - 512ULL * 1024 * 1024) : (256ULL * 1024 * 1024);
        if (hbm_cap_gb > 0.0) {{
            uint64_t cap_bytes = (uint64_t)(hbm_cap_gb * 1024.0 * 1024.0 * 1024.0);
            uint64_t used_now = (tot > f3) ? (tot - f3) : 0;
            uint64_t cap_rem = (cap_bytes > used_now) ? (cap_bytes - used_now) : 0;
            kv_avail = std::min<uint64_t>(kv_avail, cap_rem);
        }}
        uint64_t bytes_per_blk_full = (uint64_t)HCFG_L_FULL * 2ULL * HCFG_BLOCK_SIZE * HCFG_HK * HCFG_DH * 2ULL;
        num_kv_blocks = std::max<int>(64, (int)std::min<uint64_t>(kv_avail / bytes_per_blk_full, 32768ULL));
        uint64_t half_kv = (uint64_t)HCFG_L_FULL * num_kv_blocks * HCFG_BLOCK_SIZE * HCFG_HK * HCFG_DH * 2ULL;
        TIMELY_HIP_CHECK(hipMalloc(&d_k_cache, half_kv));
        TIMELY_HIP_CHECK(hipMalloc(&d_v_cache, half_kv));
        size_t f4 = 0;
        TIMELY_HIP_CHECK(hipMemGetInfo(&f4, &tot));
        phys_state_pool_bytes = (f2 > f4) ? (f2 - f4) : (lin_bytes + 2ULL * half_kv);
        phys_total_used_bytes = (tot > f4) ? (tot - f4) : 0;

        // Initialize dynamic free-block stack, linear slot pool, and 3-state prefix cache
        free_kv_blocks.resize(num_kv_blocks);
        kv_refcount.assign(num_kv_blocks, 0);
        for (int b = 0; b < num_kv_blocks; ++b) free_kv_blocks[b] = num_kv_blocks - 1 - b;
        free_lin_slots.resize(num_linear_slots);
        for (int s = 0; s < num_linear_slots; ++s) free_lin_slots[s] = num_linear_slots - 1 - s;
        prefix_cache.resize(HCFG_MAX_PREFIX_ENTRIES);
    }}

    void upload_req_block_table(int req_row, const std::vector<int32_t>& bt) {{
        int32_t* h_dst = h_block_tables + (size_t)req_row * max_blocks_per_req;
        std::memcpy(h_dst, bt.data(), bt.size() * 4);
        TIMELY_HIP_CHECK(hipMemcpyAsync(
            d_block_tables + (size_t)req_row * max_blocks_per_req,
            h_dst, bt.size() * 4, hipMemcpyHostToDevice, s_comp));
    }}

    int32_t prefill_single_req(
        int req_row, int lin_slot, const std::vector<int32_t>& bt,
        const int32_t* toks, int M, int start_pos, bool sample_last
    ) {{
        int64_t lkv = (int64_t)num_kv_blocks * HCFG_BLOCK_SIZE * HCFG_HK * HCFG_DH;
        float sm_scale = 1.0f / sqrtf((float)HCFG_DH);
        upload_req_block_table(req_row, bt);

        for (int off = 0; off < M; off += max_toks) {{
            if (off > 0) TIMELY_HIP_CHECK(hipStreamSynchronize(s_comp));
            int M_cur = std::min(max_toks, M - off);
            bool is_last = (off + M_cur == M);
            for (int i = 0; i < M_cur; ++i) {{
                int p = start_pos + off + i;
                int phys_blk = bt[p / HCFG_BLOCK_SIZE];
                h_tok_ids[i] = toks[off + i];
                h_positions[i] = p;
                h_slots[i] = phys_blk * HCFG_BLOCK_SIZE + (p % HCFG_BLOCK_SIZE);
                h_req_idx[i] = req_row;
            }}
            TIMELY_HIP_CHECK(hipMemcpyAsync(d_tok_ids, h_tok_ids, M_cur * 4, hipMemcpyHostToDevice, s_comp));
            TIMELY_HIP_CHECK(hipMemcpyAsync(d_positions, h_positions, M_cur * 4, hipMemcpyHostToDevice, s_comp));
            TIMELY_HIP_CHECK(hipMemcpyAsync(d_slots, h_slots, M_cur * 4, hipMemcpyHostToDevice, s_comp));
            TIMELY_HIP_CHECK(hipMemcpyAsync(d_req_idx, h_req_idx, M_cur * 4, hipMemcpyHostToDevice, s_comp));

            hipLaunchKernelGGL(timely_embed_lookup_bf16, dim3(M_cur), dim3(BLOCK_THREADS), 0, s_comp,
                w_embed, d_tok_ids, nullptr, d_req_idx, nullptr, act_hidden, M_cur, HCFG_D);
            hipLaunchKernelGGL(timely_hybrid_rms_norm_1p_bf16, dim3(M_cur), dim3(BLOCK_THREADS), 0, s_comp,
                act_hidden, layers[0].in_norm, act_norm, M_cur, HCFG_D, HCFG_RMS_EPS);

            hip_bfloat16* conv_base = d_conv_states + (size_t)lin_slot * conv_slot_elems;
            float* rec_base = d_rec_states + (size_t)lin_slot * rec_slot_elems;

            for (int l = 0; l < HCFG_L; ++l) {{
                const auto& lw = layers[l];
                if (lw.is_full) {{
                    hip_bfloat16* kl = d_k_cache + (int64_t)lw.sub_idx * lkv;
                    hip_bfloat16* vl = d_v_cache + (int64_t)lw.sub_idx * lkv;
                    {full_qkv_emit_prefill}
                    if (M_cur >= 4) {{
                        timely_run_flash_prefill_gqa_bf16(
                            s_comp, blas, flash_sc, act_q, {h_attn_k}, {h_attn_v},
                            d_block_tables + (size_t)req_row * max_blocks_per_req,
                            act_attn_out, 0, M_cur, start_pos + off,
                            HCFG_HQ, HCFG_HK, HCFG_DH, HCFG_BLOCK_SIZE, sm_scale);
                    }} else {{
                        hipLaunchKernelGGL(timely_paged_gqa_attention_bf16,
                            dim3(M_cur, HCFG_HQ), dim3(BLOCK_THREADS), 0, s_comp,
                            act_q, {h_attn_k}, {h_attn_v}, d_block_tables, d_req_idx, d_positions,
                            act_attn_out, M_cur, HCFG_HQ, HCFG_HK, HCFG_DH, HCFG_BLOCK_SIZE, max_blocks_per_req, sm_scale);
                    }}
                    int total_ao = M_cur * HCFG_HQ * HCFG_DH;
                    hipLaunchKernelGGL(timely_hybrid_attn_gate_bf16, dim3((total_ao + 255) / 256), dim3(256), 0, s_comp,
                        act_attn_out, act_gate, total_ao);
                    gemm(M_cur, HCFG_D, HCFG_HQ * HCFG_DH, act_attn_out, lw.o_proj, act_proj_out);
                    {full_res1_pre}
                }} else {{
                    hip_bfloat16* c_st = conv_base + (size_t)lw.sub_idx * HCFG_QKV_LIN * HCFG_CONV_K;
                    float* r_st = rec_base + (size_t)lw.sub_idx * HCFG_HV_LIN * HCFG_DK_LIN * HCFG_DV_LIN;
                    {lin_proj_emit_prefill}
                    gemm(M_cur, HCFG_D, HCFG_HV_LIN * HCFG_DV_LIN, act_lin_out, lw.out_proj, act_proj_out);
                    {lin_res1_pre}
                }}
                {ffn_gemm_emit}
                gemm(M_cur, HCFG_D, HCFG_I, act_silu, lw.down_proj, act_down_out);
                const hip_bfloat16* nw = (l + 1 < HCFG_L) ? layers[l + 1].in_norm : w_final_norm;
                hipLaunchKernelGGL(timely_hybrid_res_rms_norm_1p_bf16, dim3(M_cur), dim3(BLOCK_THREADS), 0, s_comp,
                    act_hidden, act_down_out, nw, act_norm, M_cur, HCFG_D, HCFG_RMS_EPS);
            }}
            if (is_last && sample_last) {{
                h_samp_rows[0] = M_cur - 1;
                h_samp_reqs[0] = 0;
                TIMELY_HIP_CHECK(hipMemcpyAsync(d_samp_rows, h_samp_rows, 4, hipMemcpyHostToDevice, s_comp));
                TIMELY_HIP_CHECK(hipMemcpyAsync(d_samp_reqs, h_samp_reqs, 4, hipMemcpyHostToDevice, s_comp));
                hipLaunchKernelGGL(timely_gather_rows_bf16, dim3(1), dim3(BLOCK_THREADS), 0, s_comp,
                    act_norm, d_samp_rows, act_sample_h, 1, HCFG_D);
                gemm(1, HCFG_V, HCFG_D, act_sample_h, w_lm_head, act_logits);
                hipLaunchKernelGGL(timely_argmax_sample_bf16, dim3(1), dim3(BLOCK_THREADS), 0, s_comp,
                    act_logits, d_samp_reqs, d_sampled, d_sampled, 1, HCFG_V);
            }}
        }}
        if (!sample_last) {{
            TIMELY_HIP_CHECK(hipStreamSynchronize(s_comp));
            return -1;
        }}
        TIMELY_HIP_CHECK(hipMemcpyAsync(h_sampled, d_sampled, 4, hipMemcpyDeviceToHost, s_comp));
        TIMELY_HIP_CHECK(hipStreamSynchronize(s_comp));
        return h_sampled[0];
    }}

    void decode_batch_step(
        int B, const int32_t* tok_ids, const int32_t* pos_ids, const int32_t* kv_slots,
        const int32_t* lin_slots, int32_t* out_next_toks
    ) {{
        int M_cur = B;
        int64_t lkv = (int64_t)num_kv_blocks * HCFG_BLOCK_SIZE * HCFG_HK * HCFG_DH;
        float sm_scale = 1.0f / sqrtf((float)HCFG_DH);

        for (int b = 0; b < B; ++b) {{
            h_tok_ids[b] = tok_ids[b];
            h_positions[b] = pos_ids[b];
            h_slots[b] = kv_slots[b];
            h_req_idx[b] = b;
            h_lin_slot_ids[b] = lin_slots[b];
            h_samp_rows[b] = b;
            h_samp_reqs[b] = b;
        }}

        TIMELY_HIP_CHECK(hipMemcpyAsync(d_tok_ids, h_tok_ids, B * 4, hipMemcpyHostToDevice, s_comp));
        TIMELY_HIP_CHECK(hipMemcpyAsync(d_positions, h_positions, B * 4, hipMemcpyHostToDevice, s_comp));
        TIMELY_HIP_CHECK(hipMemcpyAsync(d_slots, h_slots, B * 4, hipMemcpyHostToDevice, s_comp));
        TIMELY_HIP_CHECK(hipMemcpyAsync(d_req_idx, h_req_idx, B * 4, hipMemcpyHostToDevice, s_comp));
        TIMELY_HIP_CHECK(hipMemcpyAsync(d_lin_slot_ids, h_lin_slot_ids, B * 4, hipMemcpyHostToDevice, s_comp));

        hipLaunchKernelGGL(timely_embed_lookup_bf16, dim3(B), dim3(BLOCK_THREADS), 0, s_comp,
            w_embed, d_tok_ids, nullptr, d_req_idx, nullptr, act_hidden, B, HCFG_D);
        hipLaunchKernelGGL(timely_hybrid_rms_norm_1p_bf16, dim3(B), dim3(BLOCK_THREADS), 0, s_comp,
            act_hidden, layers[0].in_norm, act_norm, B, HCFG_D, HCFG_RMS_EPS);

        for (int l = 0; l < HCFG_L; ++l) {{
            const auto& lw = layers[l];
            if (lw.is_full) {{
                hip_bfloat16* kl = d_k_cache + (int64_t)lw.sub_idx * lkv;
                hip_bfloat16* vl = d_v_cache + (int64_t)lw.sub_idx * lkv;
                {full_qkv_emit_decode}
                hipLaunchKernelGGL(timely_paged_gqa_attention_bf16,
                    dim3(B, HCFG_HQ), dim3(BLOCK_THREADS), 0, s_comp,
                    act_q, {h_attn_k}, {h_attn_v}, d_block_tables, d_req_idx, d_positions,
                    act_attn_out, B, HCFG_HQ, HCFG_HK, HCFG_DH, HCFG_BLOCK_SIZE, max_blocks_per_req, sm_scale);
                int total_ao = B * HCFG_HQ * HCFG_DH;
                hipLaunchKernelGGL(timely_hybrid_attn_gate_bf16, dim3((total_ao + 255) / 256), dim3(256), 0, s_comp,
                    act_attn_out, act_gate, total_ao);
                gemm(B, HCFG_D, HCFG_HQ * HCFG_DH, act_attn_out, lw.o_proj, act_proj_out);
                {full_res1_dec}
            }} else {{
                {lin_proj_emit_decode}
                gemm(B, HCFG_D, HCFG_HV_LIN * HCFG_DV_LIN, act_lin_out, lw.out_proj, act_proj_out);
                {lin_res1_dec}
            }}
            {ffn_gemm_emit}
            gemm(B, HCFG_D, HCFG_I, act_silu, lw.down_proj, act_down_out);
            const hip_bfloat16* nw = (l + 1 < HCFG_L) ? layers[l + 1].in_norm : w_final_norm;
            hipLaunchKernelGGL(timely_hybrid_res_rms_norm_1p_bf16, dim3(B), dim3(BLOCK_THREADS), 0, s_comp,
                act_hidden, act_down_out, nw, act_norm, B, HCFG_D, HCFG_RMS_EPS);
        }}

        TIMELY_HIP_CHECK(hipMemcpyAsync(d_samp_rows, h_samp_rows, B * 4, hipMemcpyHostToDevice, s_comp));
        TIMELY_HIP_CHECK(hipMemcpyAsync(d_samp_reqs, h_samp_reqs, B * 4, hipMemcpyHostToDevice, s_comp));
        gemm(B, HCFG_V, HCFG_D, act_norm, w_lm_head, act_logits);
        hipLaunchKernelGGL(timely_argmax_sample_bf16, dim3(B), dim3(BLOCK_THREADS), 0, s_comp,
            act_logits, d_samp_reqs, d_sampled, d_sampled, B, HCFG_V);
        TIMELY_HIP_CHECK(hipMemcpyAsync(h_sampled, d_sampled, B * 4, hipMemcpyDeviceToHost, s_comp));
        TIMELY_HIP_CHECK(hipStreamSynchronize(s_comp));
        std::memcpy(out_next_toks, h_sampled, B * 4);
    }}

    int find_prefix_match(const int32_t* toks, int plen) {{
        int best_idx = -1, best_len = 0;
        for (int i = 0; i < (int)prefix_cache.size(); ++i) {{
            const auto& e = prefix_cache[i];
            if (!e.valid || e.prefix_len >= plen || e.prefix_len <= best_len) continue;
            uint64_t h = hash_prefix_tokens(toks, e.prefix_len);
            if (h == e.hash && std::memcmp(toks, e.prefix_toks.data(), e.prefix_len * 4) == 0) {{
                best_idx = i;
                best_len = e.prefix_len;
            }}
        }}
        return best_idx;
    }}

    int generate_batch_auto(
        int B, const int32_t* const* prompts, const int32_t* prompt_lens, int gen_len,
        int32_t* out_tokens, double* out_ttft_ms, double* out_snap_ms,
        int32_t* out_cache_hit_toks, double* out_decode_tpot_ms
    ) {{
        if (B <= 0 || B > HCFG_MAX_BATCH || B > num_linear_slots || gen_len <= 0 || !prompts || !prompt_lens) {{
            return -1;
        }}
        int max_seq_cap = max_blocks_per_req * HCFG_BLOCK_SIZE;
        int64_t total_needed_blks = 0;
        for (int b = 0; b < B; ++b) {{
            int plen = prompt_lens[b];
            if (!prompts[b] || plen <= 0 || plen + gen_len > max_seq_cap) return -2;
            total_needed_blks += (plen + gen_len + HCFG_BLOCK_SIZE - 1) / HCFG_BLOCK_SIZE;
        }}
        if (total_needed_blks > num_kv_blocks) return -3;

        TIMELY_HIP_CHECK(hipSetDevice(dev_id));
        // Protect prefix cache entries matched by any request in this batch while evicting LRU snapshots to guarantee >= B free linear slots
        std::vector<bool> protected_mask(prefix_cache.size(), false);
        for (int b = 0; b < B; ++b) {{
            int hi = find_prefix_match(prompts[b], prompt_lens[b]);
            if (hi >= 0) protected_mask[hi] = true;
        }}
        while ((int)free_lin_slots.size() < B) {{
            if (!evict_lru_snapshot(-1, &protected_mask)) return -4;
        }}

        std::vector<int32_t> lin_slots(B, -1);
        std::vector<std::vector<int32_t>> bts(B);
        std::vector<int32_t> cur_toks(B, 0), cur_pos(B, 0);
        auto cleanup_partial = [&]() {{
            for (int b = 0; b < B; ++b) {{
                for (int32_t pb : bts[b]) release_kv_block(pb);
                bts[b].clear();
                if (lin_slots[b] >= 0) {{ release_lin_slot(lin_slots[b]); lin_slots[b] = -1; }}
            }}
        }};

        // 1. Automatic 3-State Prefix Cache Lookup + Dynamic Block Allocation + Prefill for each request
        for (int b = 0; b < B; ++b) {{
            double t0 = now_us();
            int plen = prompt_lens[b];
            const int32_t* ptoks = prompts[b];
            int lin_s = alloc_lin_slot(-1, &protected_mask);
            if (lin_s < 0) {{ cleanup_partial(); return -4; }}
            lin_slots[b] = lin_s;

            int hit_idx = find_prefix_match(ptoks, plen);
            int total_blks = (plen + gen_len + HCFG_BLOCK_SIZE - 1) / HCFG_BLOCK_SIZE;
            bts[b].reserve(total_blks);
            double snap_ms = 0.0;
            int matched_len = 0;

            if (hit_idx >= 0) {{
                // AUTOMATIC 3-State Prefix Cache HIT!
                auto& e = prefix_cache[hit_idx];
                e.lru_stamp = ++lru_clock;
                matched_len = e.prefix_len;
                total_prefix_hits++;
                double ts0 = now_us();
                TIMELY_HIP_CHECK(hipMemcpyAsync(
                    d_conv_states + (size_t)lin_s * conv_slot_elems,
                    d_conv_states + (size_t)e.snap_slot * conv_slot_elems,
                    conv_slot_elems * 2ULL, hipMemcpyDeviceToDevice, s_comp));
                TIMELY_HIP_CHECK(hipMemcpyAsync(
                    d_rec_states + (size_t)lin_s * rec_slot_elems,
                    d_rec_states + (size_t)e.snap_slot * rec_slot_elems,
                    rec_slot_elems * 4ULL, hipMemcpyDeviceToDevice, s_comp));
                TIMELY_HIP_CHECK(hipStreamSynchronize(s_comp));
                snap_ms = (now_us() - ts0) / 1000.0;

                // Zero-copy share prefix KV blocks & allocate fresh dynamic blocks ONLY for suffix
                for (int32_t pb : e.kv_blocks) {{
                    kv_refcount[pb]++;
                    bts[b].push_back(pb);
                }}
                int need_blks = (plen + HCFG_BLOCK_SIZE - 1) / HCFG_BLOCK_SIZE;
                while ((int)bts[b].size() < need_blks) {{
                    int32_t nb = alloc_kv_block(hit_idx, &protected_mask);
                    if (nb < 0) {{ cleanup_partial(); return -5; }}
                    bts[b].push_back(nb);
                }}
                cur_toks[b] = prefill_single_req(b, lin_s, bts[b], ptoks + matched_len, plen - matched_len, matched_len, true);
            }} else {{
                // Cold Miss: zero linear state, dynamically allocate blocks
                TIMELY_HIP_CHECK(hipMemsetAsync(d_conv_states + (size_t)lin_s * conv_slot_elems, 0, conv_slot_elems * 2ULL, s_comp));
                TIMELY_HIP_CHECK(hipMemsetAsync(d_rec_states  + (size_t)lin_s * rec_slot_elems,  0, rec_slot_elems * 4ULL, s_comp));
                int need_blks = (plen + HCFG_BLOCK_SIZE - 1) / HCFG_BLOCK_SIZE;
                for (int k = 0; k < need_blks; ++k) {{
                    int32_t nb = alloc_kv_block(-1, &protected_mask);
                    if (nb < 0) {{ cleanup_partial(); return -5; }}
                    bts[b].push_back(nb);
                }}

                // Automatically snapshot 3-state prefix at the longest generic `snap_stride` (256-tok) boundary < plen
                // With LRU eviction when snapshot pool is full (so 12-prefix rotation & full-cache B=4 NEVER abort!)
                int snap_len = (plen > snap_stride) ? (((plen - 1) / snap_stride) * snap_stride) : 0;
                int free_cache_i = -1;
                int min_free_needed = (B - b); // (B - 1 - b) remaining batch slots + 1 slot for this snapshot
                if (snap_len >= snap_stride && num_linear_slots > B) {{
                    while ((int)free_lin_slots.size() < min_free_needed) {{
                        if (!evict_lru_snapshot(-1, &protected_mask)) break;
                    }}
                    if ((int)free_lin_slots.size() >= min_free_needed) {{
                        for (int i = 0; i < (int)prefix_cache.size(); ++i) {{
                            if (!prefix_cache[i].valid) {{ free_cache_i = i; break; }}
                        }}
                        if (free_cache_i < 0 && evict_lru_snapshot(-1, &protected_mask)) {{
                            for (int i = 0; i < (int)prefix_cache.size(); ++i) {{
                                if (!prefix_cache[i].valid) {{ free_cache_i = i; break; }}
                            }}
                        }}
                    }}
                }}
                if (free_cache_i >= 0) {{
                    prefill_single_req(b, lin_s, bts[b], ptoks, snap_len, 0, false);
                    int snap_s = alloc_lin_slot(-1, &protected_mask);
                    if (snap_s >= 0) {{
                        TIMELY_HIP_CHECK(hipMemcpyAsync(
                            d_conv_states + (size_t)snap_s * conv_slot_elems,
                            d_conv_states + (size_t)lin_s * conv_slot_elems,
                            conv_slot_elems * 2ULL, hipMemcpyDeviceToDevice, s_comp));
                        TIMELY_HIP_CHECK(hipMemcpyAsync(
                            d_rec_states + (size_t)snap_s * rec_slot_elems,
                            d_rec_states + (size_t)lin_s * rec_slot_elems,
                            rec_slot_elems * 4ULL, hipMemcpyDeviceToDevice, s_comp));
                        auto& e = prefix_cache[free_cache_i];
                        e.valid = true;
                        e.prefix_len = snap_len;
                        e.hash = hash_prefix_tokens(ptoks, snap_len);
                        e.lru_stamp = ++lru_clock;
                        e.snap_slot = snap_s;
                        e.prefix_toks.assign(ptoks, ptoks + snap_len);
                        int n_pb = snap_len / HCFG_BLOCK_SIZE;
                        e.kv_blocks.assign(bts[b].begin(), bts[b].begin() + n_pb);
                        for (int32_t pb : e.kv_blocks) kv_refcount[pb]++;
                        total_prefix_snaps++;
                    }}
                    cur_toks[b] = prefill_single_req(b, lin_s, bts[b], ptoks + snap_len, plen - snap_len, snap_len, true);
                }} else {{
                    cur_toks[b] = prefill_single_req(b, lin_s, bts[b], ptoks, plen, 0, true);
                }}
            }}

            out_ttft_ms[b] = (now_us() - t0) / 1000.0;
            out_snap_ms[b] = snap_ms;
            out_cache_hit_toks[b] = matched_len;
            out_tokens[b * gen_len + 0] = cur_toks[b];
            cur_pos[b] = plen;
        }}

        // 2. Multi-Request Batched Decode (all B requests decoded simultaneously per step!)
        double dec_t0 = now_us();
        std::vector<int32_t> kv_slots(B), next_toks(B);
        for (int s = 1; s < gen_len; ++s) {{
            for (int b = 0; b < B; ++b) {{
                int p = cur_pos[b];
                int blk_i = p / HCFG_BLOCK_SIZE;
                while ((int)bts[b].size() <= blk_i) {{
                    int32_t nb = alloc_kv_block(-1, nullptr);
                    if (nb < 0) {{ cleanup_partial(); return -5; }}
                    bts[b].push_back(nb);
                    upload_req_block_table(b, bts[b]);
                }}
                kv_slots[b] = bts[b][blk_i] * HCFG_BLOCK_SIZE + (p % HCFG_BLOCK_SIZE);
            }}
            decode_batch_step(B, cur_toks.data(), cur_pos.data(), kv_slots.data(), lin_slots.data(), next_toks.data());
            for (int b = 0; b < B; ++b) {{
                cur_toks[b] = next_toks[b];
                out_tokens[b * gen_len + s] = next_toks[b];
                cur_pos[b]++;
            }}
        }}
        double dec_ms = (now_us() - dec_t0) / 1000.0;
        *out_decode_tpot_ms = (gen_len > 1) ? (dec_ms / (double)(gen_len - 1)) : 0.0;

        // 3. Cleanly release unshared dynamic KV blocks & active linear slots
        cleanup_partial();
        return 0;
    }}
}};

extern "C" {{

TimelyHybridHandle* timely_hybrid_create(const char* model_dir, int dev, int num_linear_slots) {{
    auto* h = new TimelyHybridHandle();
    h->init(model_dir, dev, num_linear_slots, 0.0);
    return h;
}}

TimelyHybridHandle* timely_hybrid_create_capped(const char* model_dir, int dev, int num_linear_slots, double hbm_cap_gb) {{
    auto* h = new TimelyHybridHandle();
    h->init(model_dir, dev, num_linear_slots, hbm_cap_gb);
    return h;
}}

double timely_hybrid_total_used_gib(TimelyHybridHandle* h) {{
    return h ? (h->phys_total_used_bytes / (1024.0 * 1024.0 * 1024.0)) : 0.0;
}}

void timely_hybrid_destroy(TimelyHybridHandle* h) {{ delete h; }}

void timely_hybrid_clear_prefix_cache(TimelyHybridHandle* h) {{ h->clear_prefix_cache(); }}

void timely_hybrid_mem_stats(
    TimelyHybridHandle* h, double* phys_w_gib, double* phys_work_mib, double* free_after_w_gib,
    int* kv_capacity_tokens, int* lin_slots, int* free_kv_blks_now, int* prefix_hits, int* prefix_snaps
) {{
    *phys_w_gib = h->phys_weights_bytes / (1024.0 * 1024.0 * 1024.0);
    *phys_work_mib = h->phys_work_bytes / (1024.0 * 1024.0);
    *free_after_w_gib = h->free_after_weights_bytes / (1024.0 * 1024.0 * 1024.0);
    *kv_capacity_tokens = h->num_kv_blocks * HCFG_BLOCK_SIZE;
    *lin_slots = h->num_linear_slots;
    *free_kv_blks_now = (int)h->free_kv_blocks.size();
    *prefix_hits = h->total_prefix_hits;
    *prefix_snaps = h->total_prefix_snaps;
}}

int timely_hybrid_prefix_evictions(TimelyHybridHandle* h) {{
    return h ? h->total_prefix_evictions : 0;
}}

int timely_hybrid_generate_auto(
    TimelyHybridHandle* h,
    int B,
    const int32_t* const* prompts,
    const int32_t* prompt_lens,
    int gen_len,
    int32_t* out_tokens,
    double* out_ttft_ms,
    double* out_snap_ms,
    int32_t* out_cache_hit_toks,
    double* out_decode_tpot_ms
) {{
    return h ? h->generate_batch_auto(B, prompts, prompt_lens, gen_len, out_tokens, out_ttft_ms, out_snap_ms, out_cache_hit_toks, out_decode_tpot_ms) : -1;
}}

}} // extern "C"
'''
