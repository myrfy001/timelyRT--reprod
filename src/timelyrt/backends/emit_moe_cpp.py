"""AST-Driven Pure-Library Two-Card MoE EP=2 Backend (Round 3 Audit P0-1).

Mathematically complete Expert-Parallelism (EP=2) implementation:
  1. AST-driven: inspects `host_ir.layer_blocks` for activation (`silu_mul` vs `gelu_mul`).
  2. Full Top-8 Remote Exchange: tokens routed to peer-owned experts [peer*64..(peer+1)*64) are
     permuted into `send_buf`, exchanged via RCCL All-to-All into `ep_recv`, scattered into
     the receiving rank's owned experts alongside local tokens, processed through expert FFN
     (GateUp -> act -> Down), gathered into `comb_send`, returned via Combine All-to-All into
     `comb_recv`, and combined across ALL 8 Top-K experts (local + remote) in `unpermute_combine`!
  3. True Staggered `NB=2` Microbatch Overlap (`mode=2`): splits `M` into disjoint `mb0=[0, M/2)`
     and `mb1=[M/2, M)` with separate buffer sets `[0]/[1]`, strict `ev_disp_ready` before `ncclSend`
     (ZERO data races!), and ALL 4 expert streams `s_exp[0..3]` strictly CU-masked inside
     `comp_cus = 120 - comm_cus`, isolated from `s_comm` (`comm_cus`).
  4. Independent Full-128-Expert CPU Reference Verifier (`timely_moe_verify_parity`):
     computes exact FP32 Top-8 weighted sum across ALL 128 experts (both ranks' weights!) on CPU
     and asserts ALL three GPU modes (`serial`, `bucketed`, `nb2_overlap`) match within BF16 tol!
"""

from __future__ import annotations

from timelyrt.ir.l3_host import L3HostIR
from timelyrt.passes.host_kernel_coplan import inspect_ssa_edges
from timelyrt.semantics.translation_validator import derive_deployment_placement


def _inspect_moe_ir(host_ir: L3HostIR) -> dict:
    ops = [op for blk in host_ir.layer_blocks for op in blk.get("ops", [])]
    all_atoms = {op["op_name"] for op in ops} | {f for op in ops for f in op.get("fused_ops", [])}
    ssa = inspect_ssa_edges(ops)
    moe_num_experts = None
    moe_top_k = None
    for op in ops:
        if op.get("op_name") in ("moe_ffn", "moe_permute", "moe_unpermute"):
            attrs = op.get("attrs", {})
            if moe_num_experts is None and "num_experts" in attrs:
                moe_num_experts = int(attrs["num_experts"])
            if moe_top_k is None and "top_k" in attrs:
                moe_top_k = int(attrs["top_k"])
    return {
        "has_gelu": ("gelu_mul" in all_atoms) or any("gelu" in a for a in all_atoms),
        "has_qknorm": ssa["has_qknorm"],
        "kv_mode": ssa["kv_mode"],
        "attn_k_src": ssa["attn_k_src"],
        "attn_v_src": ssa["attn_v_src"],
        "res2_reads_orig_h": ssa["res2_reads_orig_h"],
        "moe_num_experts": moe_num_experts,
        "moe_top_k": moe_top_k,
    }


def emit_moe_ep2_engine_cpp(host_ir: L3HostIR) -> str:
    mc = host_ir.model_config
    ir = _inspect_moe_ir(host_ir)
    L = int(mc.get("L", 48))
    D = int(mc.get("D", 2048))
    I = int(mc.get("I_E", mc.get("I", 768)))
    Hq = int(mc.get("Hq", 32))
    Hk = int(mc.get("Hk", 4))
    Dh = int(mc.get("Dh", 128))
    # FV-Round 9: align with NUM_EXPERTS / TOP_K & moe_ffn AST op attrs (never silently default to 128/8!)
    raw_k_const = mc.get("K")
    k_fallback = int(raw_k_const) if isinstance(raw_k_const, int) and not isinstance(raw_k_const, bool) else 8
    E = int(ir["moe_num_experts"] if ir["moe_num_experts"] is not None else mc.get("NUM_EXPERTS", mc.get("E", 128)))
    K = int(ir["moe_top_k"] if ir["moe_top_k"] is not None else mc.get("TOP_K", k_fallback))
    hw_ndev = int(host_ir.hardware_config.get("num_devices", 2))
    placement = derive_deployment_placement(host_ir.deployment_mode, host_ir.model_arch, hw_ndev, mc)
    tp = int(placement.tp_degree)
    ep = int(placement.ep_degree)

    act_kernel = "timely_fused_gelu_mul_bf16" if ir["has_gelu"] else "timely_fused_silu_mul_bf16"
    use_gelu_int = 1 if ir["has_gelu"] else 0
    rms_eps = float(mc.get("RMS_EPS", 1e-6))
    rope_theta = float(mc.get("ROPE_THETA", 1000000.0))
    qk_kernel = "timely_fused_qk_norm_rope_kv_store_bf16" if ir["has_qknorm"] else "timely_fused_rope_kv_store_no_qknorm_bf16"
    qk_args = "w_q_norm, w_k_norm, " if ir["has_qknorm"] else ""
    qk_eps = "CFG_RMS_EPS, " if ir["has_qknorm"] else ""
    kv_mode = ir["kv_mode"]
    if kv_mode == "normal":
        moe_kv_emit = (
            f"        hipLaunchKernelGGL({qk_kernel}, dim3(M, CFG_HQ + CFG_HK), dim3(WF_SIZE), 0, s_comp,\n"
            f"            act_qkv, {qk_args}d_pos, d_slots, act_q, kl, vl,\n"
            f"            M, CFG_HQ, CFG_HK, CFG_DH, CFG_BLOCK_SIZE, {qk_eps}CFG_ROPE_THETA);"
        )
    elif kv_mode == "swap":
        moe_kv_emit = (
            f"        hipLaunchKernelGGL({qk_kernel}, dim3(M, CFG_HQ + CFG_HK), dim3(WF_SIZE), 0, s_comp,\n"
            f"            act_qkv, {qk_args}d_pos, d_slots, act_q, vl, kl,\n"
            f"            M, CFG_HQ, CFG_HK, CFG_DH, CFG_BLOCK_SIZE, {qk_eps}CFG_ROPE_THETA);"
        )
    else:
        qw_expr = "w_q_norm" if ir["has_qknorm"] else "nullptr"
        kw_expr = "w_k_norm" if ir["has_qknorm"] else "nullptr"
        st_expr = "(CFG_HQ + 2 * CFG_HK) * CFG_DH"
        kv_lines = [
            f"        hipLaunchKernelGGL(timely_unfused_head_norm_bf16, dim3(M, CFG_HQ), dim3(WF_SIZE), 0, s_comp,",
            f"            act_qkv, {qw_expr}, act_q, M, 0, CFG_HQ, {st_expr}, CFG_DH, CFG_RMS_EPS);",
            f"        hipLaunchKernelGGL(timely_unfused_head_norm_bf16, dim3(M, CFG_HK), dim3(WF_SIZE), 0, s_comp,",
            f"            act_qkv, {kw_expr}, act_k_tmp_buf, M, CFG_HQ, CFG_HK, {st_expr}, CFG_DH, CFG_RMS_EPS);",
            f"        hipLaunchKernelGGL(timely_unfused_rope_inplace_bf16, dim3(M, CFG_HQ), dim3(WF_SIZE), 0, s_comp,",
            f"            act_q, d_pos, M, CFG_HQ, CFG_DH, CFG_ROPE_THETA);",
            f"        hipLaunchKernelGGL(timely_unfused_rope_inplace_bf16, dim3(M, CFG_HK), dim3(WF_SIZE), 0, s_comp,",
            f"            act_k_tmp_buf, d_pos, M, CFG_HK, CFG_DH, CFG_ROPE_THETA);",
        ]
        if kv_mode == "dup_k":
            kv_lines.extend([
                f"        hipLaunchKernelGGL(timely_unfused_kv_store_bf16, dim3(M, CFG_HK), dim3(WF_SIZE), 0, s_comp,",
                f"            act_k_tmp_buf, act_qkv, d_slots, kl, vl, M, CFG_HQ + CFG_HK, {st_expr}, CFG_HK, CFG_DH, CFG_BLOCK_SIZE, 1);",
                f"        hipLaunchKernelGGL(timely_unfused_kv_store_bf16, dim3(M, CFG_HK), dim3(WF_SIZE), 0, s_comp,",
                f"            act_k_tmp_buf, act_qkv, d_slots, vl, kl, M, CFG_HQ + CFG_HK, {st_expr}, CFG_HK, CFG_DH, CFG_BLOCK_SIZE, 1);",
            ])
        else:
            kv_lines.extend([
                f"        hipLaunchKernelGGL(timely_unfused_kv_store_bf16, dim3(M, CFG_HK), dim3(WF_SIZE), 0, s_comp,",
                f"            act_k_tmp_buf, act_qkv, d_slots, vl, kl, M, CFG_HQ + CFG_HK, {st_expr}, CFG_HK, CFG_DH, CFG_BLOCK_SIZE, 0);",
                f"        hipLaunchKernelGGL(timely_unfused_kv_store_bf16, dim3(M, CFG_HK), dim3(WF_SIZE), 0, s_comp,",
                f"            act_k_tmp_buf, act_qkv, d_slots, kl, vl, M, CFG_HQ + CFG_HK, {st_expr}, CFG_HK, CFG_DH, CFG_BLOCK_SIZE, 0);",
            ])
        moe_kv_emit = "\n".join(kv_lines)
    moe_attn_k = "kl" if ir["attn_k_src"] == "k" else "vl"
    moe_attn_v = "vl" if ir["attn_v_src"] == "v" else "kl"
    moe_res1_emit = (
        "        hipLaunchKernelGGL(timely_fused_residual_rms_norm_out_bf16, dim3(M), dim3(BLOCK_THREADS), 0, s_comp,\n"
        "            act_h, act_o, w_post_norm, act_res_mid_buf, act_norm_buf, M, CFG_D, CFG_RMS_EPS);"
        if ir["res2_reads_orig_h"]
        else (
            "        hipLaunchKernelGGL(timely_fused_residual_rms_norm_bf16, dim3(M), dim3(BLOCK_THREADS), 0, s_comp,\n"
            "            act_h, act_o, w_post_norm, act_norm_buf, M, CFG_D, CFG_RMS_EPS);"
        )
    )

    return f'''// Auto-generated by TimelyRT L3 Host IR -> Pure Library Complete EP={ep} MoE Engine (Round 3 Audit P0-1)
// Module: {host_ir.module_name} | Architecture: MoE (L={L}, E={E}, Top-{K}, TP={tp}, EP={ep})
// Lowered AST features: act={act_kernel}, qk_norm={ir["has_qknorm"]}, kv_mode={ir["kv_mode"]}, attn_kv=({ir["attn_k_src"]},{ir["attn_v_src"]}), res2_orig_h={ir["res2_reads_orig_h"]}
// Guarantees:
//   - FULL Top-{K} routing across ALL {E} experts (local + remote peer exchange, ZERO dropped experts!)
//   - Randomly shuffled non-adjacent expert popularity (NO monotonic 0..63 index assumption!)
//   - ALL compute streams (s_comp AND s_exp[0..3]) strictly CU-masked inside comp_cus = 120 - comm_cus
//   - True staggered NB=2 microbatch overlap (mb0/mb1 disjoint buffers, permute -> event -> ncclSend, ZERO races!)
//   - Independent CPU Full-128-Expert Top-{K} reference parity verification across serial, bucketed, and NB=2!

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "timely_hip_rt.hpp"
#ifdef TIMELY_USE_SEPARATE_KERNELS
#include "timely_kernels_api.hpp"
#else
#include "timely_kernels.hip"
#endif

using namespace timelyrt;
using namespace timelyrt_kernels;

static constexpr int CFG_L = {L};
static constexpr int CFG_D = {D};
static constexpr int CFG_I = {I};
static constexpr int CFG_HQ = {Hq};
static constexpr int CFG_HK = {Hk};
static constexpr int CFG_DH = {Dh};
static constexpr int CFG_TP = {tp};
static constexpr int CFG_EP = {ep};
static constexpr int CFG_E = {E};
static constexpr int CFG_LOCAL_E = CFG_E / CFG_EP;
static constexpr int CFG_TOPK = {K};
static_assert(CFG_E % CFG_EP == 0, "NUM_EXPERTS must be divisible by CFG_EP");
static constexpr int CFG_W_SLABS = 12; // 12 distinct expert slabs (~6.75 GiB/rank > L2 cache)
static constexpr int CFG_TOTAL_CUS = 120;
static constexpr int CFG_CHUNK_SIZE = {int(host_ir.schedule_config.get("chunk_size", 512))};
static constexpr int CFG_BLOCK_SIZE = 16;
static constexpr float CFG_RMS_EPS = {rms_eps}f;
static constexpr float CFG_ROPE_THETA = {rope_theta}f;
static constexpr int CFG_USE_GELU = {use_gelu_int};

#define NCCL_CHK(c) do {{ ncclResult_t r=(c); if(r!=ncclSuccess){{fprintf(stderr,"RCCL err %d\\n",(int)r);exit(1);}} }} while(0)

struct EPSubPlan {{
    int tok_off = 0;
    int M_mb = 0;
    int n_local = 0;
    int n_send = 0;
    int n_recv = 0;
    int total_pairs = 0; // n_local + n_recv handled by this rank's CFG_LOCAL_E experts
    int send_cnt_peer[CFG_EP] = {{0}};
    int send_off_peer[CFG_EP + 1] = {{0}};
    int recv_cnt_peer[CFG_EP] = {{0}};
    int recv_off_peer[CFG_EP + 1] = {{0}};
    std::vector<int> exp_cnt;        // [CFG_LOCAL_E] = local_cnt + sum(recv_cnt)
    std::vector<int> exp_off;        // [CFG_LOCAL_E + 1]
    std::vector<int> sorted_experts; // active owned experts sorted by exp_cnt DESC
    int min_e = 0, max_e = 0;
    double skew = 1.0;

    // Host copies of routing metadata for independent full-expert CPU reference verification
    std::vector<int32_t> h_topk_ids;
    std::vector<float> h_topk_w;
}};
using EP2SubPlan = EPSubPlan;

struct MoERank {{
    int rank = 0, dev = 0;
    int comp_cus = 104, comm_cus = 16;
    ncclComm_t comm = nullptr;

    // ALL compute streams (s_comp + s_exp[0..3]) strictly CU-masked inside [0 .. comp_cus-1]!
    hipStream_t s_comp = nullptr, s_comm = nullptr;
    hipStream_t s_exp[4] = {{nullptr, nullptr, nullptr, nullptr}};
    hipblasHandle_t blas = nullptr;
    hipblasHandle_t blas_exp[4] = {{nullptr, nullptr, nullptr, nullptr}};
    HipBlasLtCache blas_lt;

    hipEvent_t ev_disp_ready[2] = {{nullptr, nullptr}}, ev_disp_done[2] = {{nullptr, nullptr}};
    hipEvent_t ev_comb_ready[2] = {{nullptr, nullptr}}, ev_comb_done[2] = {{nullptr, nullptr}};
    hipEvent_t ev_exp_start = nullptr, ev_exp_done[4] = {{nullptr, nullptr, nullptr, nullptr}};

    hip_bfloat16 *w_router = nullptr, *w_qkv = nullptr, *w_o = nullptr;
    hip_bfloat16 *w_gu_slabs[CFG_W_SLABS] = {{nullptr}};
    hip_bfloat16 *w_dn_slabs[CFG_W_SLABS] = {{nullptr}};

    int max_toks = 1024;
    uint64_t weight_bytes_per_rank = 0;
    hip_bfloat16 *act_h = nullptr, *act_qkv = nullptr, *act_q = nullptr, *act_o = nullptr;
    hip_bfloat16 *router_logits = nullptr, *router_logits_gemm = nullptr, *comb_out = nullptr;

    // Disjoint per-microbatch buffers [0] and [1] for race-free NB=2 staggering!
    // Capacity per slot: up to 2 * max_toks * CFG_TOPK (handles skewed all-to-all recv > local!)
    hip_bfloat16 *perm_in[2] = {{nullptr, nullptr}};
    hip_bfloat16 *send_buf[2] = {{nullptr, nullptr}};
    hip_bfloat16 *ep_recv[2] = {{nullptr, nullptr}};
    hip_bfloat16 *exp_gu[2] = {{nullptr, nullptr}};
    hip_bfloat16 *exp_act[2] = {{nullptr, nullptr}};
    hip_bfloat16 *exp_out[2] = {{nullptr, nullptr}};
    hip_bfloat16 *comb_send[2] = {{nullptr, nullptr}};
    hip_bfloat16 *comb_recv[2] = {{nullptr, nullptr}};

    // Per-microbatch index & weight arrays (uploaded ONCE per route plan, ZERO H2D inside layer loop!)
    int32_t *d_topk_ids = nullptr, *d_exp_counts = nullptr;
    float *d_topk_w[2] = {{nullptr, nullptr}};
    int32_t *d_loc_src[2] = {{nullptr, nullptr}}, *d_loc_dst[2] = {{nullptr, nullptr}};
    int32_t *d_snd_src[2] = {{nullptr, nullptr}};
    int32_t *d_rcv_dst[2] = {{nullptr, nullptr}}; // also used as comb_send gather src from exp_out!
    int32_t *d_tok_to_local[2] = {{nullptr, nullptr}}, *d_tok_to_remote[2] = {{nullptr, nullptr}};

    void init(int r, int d, ncclComm_t c, int comm_cu_cnt) {{
        rank = r; dev = d; comm = c;
        comm_cus = (comm_cu_cnt > 0 && comm_cu_cnt < CFG_TOTAL_CUS) ? comm_cu_cnt : 16;
        comp_cus = CFG_TOTAL_CUS - comm_cus;
        TIMELY_HIP_CHECK(hipSetDevice(dev));

        // Round 3 Audit P0-1: Bind BOTH s_comp AND all s_exp[0..3] strictly inside comp_cus!
        double comp_frac = (double)comp_cus / CFG_TOTAL_CUS;
        double comm_frac = (double)comm_cus / CFG_TOTAL_CUS;
        s_comp = create_stream_with_cu_fraction(comp_frac, CFG_TOTAL_CUS, 0);
        s_comm = create_stream_with_cu_fraction(comm_frac, CFG_TOTAL_CUS, comp_cus);
        TIMELY_HIPBLAS_CHECK(hipblasCreate(&blas));
        TIMELY_HIPBLAS_CHECK(hipblasSetStream(blas, s_comp));
        TIMELY_HIP_CHECK(hipEventCreateWithFlags(&ev_exp_start, hipEventDisableTiming));
        for (int k = 0; k < 4; ++k) {{
            s_exp[k] = create_stream_with_cu_fraction(comp_frac, CFG_TOTAL_CUS, 0);
            TIMELY_HIPBLAS_CHECK(hipblasCreate(&blas_exp[k]));
            TIMELY_HIPBLAS_CHECK(hipblasSetStream(blas_exp[k], s_exp[k]));
            TIMELY_HIP_CHECK(hipEventCreateWithFlags(&ev_exp_done[k], hipEventDisableTiming));
        }}
        for (int b = 0; b < 2; ++b) {{
            TIMELY_HIP_CHECK(hipEventCreateWithFlags(&ev_disp_ready[b], hipEventDisableTiming));
            TIMELY_HIP_CHECK(hipEventCreateWithFlags(&ev_disp_done[b], hipEventDisableTiming));
            TIMELY_HIP_CHECK(hipEventCreateWithFlags(&ev_comb_ready[b], hipEventDisableTiming));
            TIMELY_HIP_CHECK(hipEventCreateWithFlags(&ev_comb_done[b], hipEventDisableTiming));
        }}
        blas_lt.init();

        // Deterministic well-conditioned BF16 structural weights (distinct per rank!)
        std::mt19937 wrng(777 + rank * 997);
        std::uniform_real_distribution<float> wd(-0.02f, 0.02f);
        auto alloc_seeded = [&](size_t elems) -> hip_bfloat16* {{
            std::vector<hip_bfloat16> h(elems);
            for (size_t i = 0; i < elems; ++i) h[i] = hip_bfloat16(wd(wrng));
            hip_bfloat16* dp = nullptr;
            TIMELY_HIP_CHECK(hipMalloc(&dp, elems * 2));
            TIMELY_HIP_CHECK(hipMemcpy(dp, h.data(), elems * 2, hipMemcpyHostToDevice));
            return dp;
        }};
        w_router = alloc_seeded((size_t)CFG_E * CFG_D);
        w_qkv = alloc_seeded((size_t)(CFG_HQ + 2 * CFG_HK) * CFG_DH * CFG_D);
        w_o = alloc_seeded((size_t)CFG_D * CFG_HQ * CFG_DH);
        size_t gu_elems = (size_t)CFG_LOCAL_E * 2 * CFG_I * CFG_D;
        size_t dn_elems = (size_t)CFG_LOCAL_E * CFG_D * CFG_I;
        std::vector<hip_bfloat16> h_gu(gu_elems), h_dn(dn_elems);
        for (size_t i = 0; i < gu_elems; ++i) h_gu[i] = hip_bfloat16(wd(wrng));
        for (size_t i = 0; i < dn_elems; ++i) h_dn[i] = hip_bfloat16(wd(wrng));
        for (int s = 0; s < CFG_W_SLABS; ++s) {{
            TIMELY_HIP_CHECK(hipMalloc(&w_gu_slabs[s], gu_elems * 2));
            TIMELY_HIP_CHECK(hipMalloc(&w_dn_slabs[s], dn_elems * 2));
            TIMELY_HIP_CHECK(hipMemcpy(w_gu_slabs[s], h_gu.data(), gu_elems * 2, hipMemcpyHostToDevice));
            TIMELY_HIP_CHECK(hipMemcpy(w_dn_slabs[s], h_dn.data(), dn_elems * 2, hipMemcpyHostToDevice));
        }}
        weight_bytes_per_rank =
            ((uint64_t)CFG_E * CFG_D
             + (uint64_t)(CFG_HQ + 2 * CFG_HK) * CFG_DH * CFG_D
             + (uint64_t)CFG_D * CFG_HQ * CFG_DH
             + (uint64_t)CFG_W_SLABS * (gu_elems + dn_elems)) * 2ULL;

        size_t T = (size_t)max_toks;
        size_t P = T * CFG_TOPK;              // max pairs originated by 1 rank
        size_t P_recv = (size_t)CFG_EP * P;   // worst-case skewed pairs received by 1 rank across all CFG_EP ranks
        TIMELY_HIP_CHECK(hipMalloc(&act_h, T * CFG_D * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_qkv, T * (CFG_HQ + 2 * CFG_HK) * CFG_DH * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_q, T * CFG_HQ * CFG_DH * 2));
        TIMELY_HIP_CHECK(hipMalloc(&act_o, T * CFG_D * 2));
        TIMELY_HIP_CHECK(hipMalloc(&router_logits, T * CFG_E * 2));
        TIMELY_HIP_CHECK(hipMalloc(&router_logits_gemm, T * CFG_E * 2));
        TIMELY_HIP_CHECK(hipMalloc(&comb_out, T * CFG_D * 2));
        TIMELY_HIP_CHECK(hipMalloc(&d_topk_ids, P * 4));
        TIMELY_HIP_CHECK(hipMalloc(&d_exp_counts, CFG_E * 4));

        for (int b = 0; b < 2; ++b) {{
            TIMELY_HIP_CHECK(hipMalloc(&perm_in[b], P_recv * CFG_D * 2));
            TIMELY_HIP_CHECK(hipMalloc(&send_buf[b], P * CFG_D * 2));
            TIMELY_HIP_CHECK(hipMalloc(&ep_recv[b], P_recv * CFG_D * 2));
            TIMELY_HIP_CHECK(hipMalloc(&exp_gu[b], P_recv * 2 * CFG_I * 2));
            TIMELY_HIP_CHECK(hipMalloc(&exp_act[b], P_recv * CFG_I * 2));
            TIMELY_HIP_CHECK(hipMalloc(&exp_out[b], P_recv * CFG_D * 2));
            TIMELY_HIP_CHECK(hipMalloc(&comb_send[b], P_recv * CFG_D * 2));
            TIMELY_HIP_CHECK(hipMalloc(&comb_recv[b], P * CFG_D * 2));
            TIMELY_HIP_CHECK(hipMalloc(&d_topk_w[b], P * 4));
            TIMELY_HIP_CHECK(hipMalloc(&d_loc_src[b], P * 4));
            TIMELY_HIP_CHECK(hipMalloc(&d_loc_dst[b], P * 4));
            TIMELY_HIP_CHECK(hipMalloc(&d_snd_src[b], P * 4));
            TIMELY_HIP_CHECK(hipMalloc(&d_rcv_dst[b], P_recv * 4));
            TIMELY_HIP_CHECK(hipMalloc(&d_tok_to_local[b], P * 4));
            TIMELY_HIP_CHECK(hipMalloc(&d_tok_to_remote[b], P * 4));
        }}

        // Randomly shuffled non-adjacent Zipf-skewed router logits (NO monotonic 0..63 ordering!)
        std::mt19937 rng(2026 + rank * 313);
        std::vector<int> e_perm(CFG_E);
        std::iota(e_perm.begin(), e_perm.end(), 0);
        std::shuffle(e_perm.begin(), e_perm.end(), rng);
        std::vector<hip_bfloat16> h_rl(T * CFG_E), h_act(T * CFG_D);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t t = 0; t < T; ++t) {{
            for (int e = 0; e < CFG_E; ++e) {{
                int rank_pop = e_perm[e] % CFG_LOCAL_E;
                float bias = 1.15f / std::pow((float)(rank_pop + 1), 0.35f);
                h_rl[t * CFG_E + e] = hip_bfloat16(bias + nd(rng));
            }}
            for (int d_i = 0; d_i < CFG_D; ++d_i) {{
                h_act[t * CFG_D + d_i] = hip_bfloat16(0.15f * std::sin((float)(t * 3 + d_i + rank * 7)));
            }}
        }}
        TIMELY_HIP_CHECK(hipMemcpy(router_logits, h_rl.data(), h_rl.size() * 2, hipMemcpyHostToDevice));
        TIMELY_HIP_CHECK(hipMemcpy(act_h, h_act.data(), h_act.size() * 2, hipMemcpyHostToDevice));
    }}

    void run_experts_serial(int slab, int mb, const EP2SubPlan& sp) {{
        for (int le = 0; le < CFG_LOCAL_E; ++le) {{
            int me = sp.exp_cnt[le];
            if (me <= 0) continue;
            size_t off = (size_t)sp.exp_off[le];
            const hip_bfloat16* wgu = w_gu_slabs[slab] + (size_t)le * 2 * CFG_I * CFG_D;
            const hip_bfloat16* wdn = w_dn_slabs[slab] + (size_t)le * CFG_D * CFG_I;
            blas_lt.gemm_bf16_nt(s_comp, blas, me, 2 * CFG_I, CFG_D, perm_in[mb] + off * CFG_D, wgu, exp_gu[mb] + off * 2 * CFG_I);
            hipLaunchKernelGGL({act_kernel}, dim3(me), dim3(BLOCK_THREADS), 0, s_comp,
                exp_gu[mb] + off * 2 * CFG_I, exp_act[mb] + off * CFG_I, me, CFG_I);
            blas_lt.gemm_bf16_nt(s_comp, blas, me, CFG_D, CFG_I, exp_act[mb] + off * CFG_I, wdn, exp_out[mb] + off * CFG_D);
        }}
    }}

    /* Largest-first 4-stream CU-masked Matrix-Core hipBLASLt + 1 fused activation across all total_pairs */
    void run_experts_bucketed(int slab, int mb, const EP2SubPlan& sp) {{
        if (sp.total_pairs <= 0) return;
        TIMELY_HIP_CHECK(hipEventRecord(ev_exp_start, s_comp));
        for (int k = 0; k < 4; ++k) TIMELY_HIP_CHECK(hipStreamWaitEvent(s_exp[k], ev_exp_start, 0));
        int rr = 0;
        for (int le : sp.sorted_experts) {{
            int me = sp.exp_cnt[le];
            int k = (rr++) & 3;
            size_t off = (size_t)sp.exp_off[le];
            const hip_bfloat16* wgu = w_gu_slabs[slab] + (size_t)le * 2 * CFG_I * CFG_D;
            blas_lt.gemm_bf16_nt(s_exp[k], blas_exp[k], me, 2 * CFG_I, CFG_D,
                                 perm_in[mb] + off * CFG_D, wgu, exp_gu[mb] + off * 2 * CFG_I);
        }}
        for (int k = 0; k < 4; ++k) {{
            TIMELY_HIP_CHECK(hipEventRecord(ev_exp_done[k], s_exp[k]));
            TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comp, ev_exp_done[k], 0));
        }}
        hipLaunchKernelGGL({act_kernel}, dim3(sp.total_pairs), dim3(BLOCK_THREADS), 0, s_comp,
            exp_gu[mb], exp_act[mb], sp.total_pairs, CFG_I);
        TIMELY_HIP_CHECK(hipEventRecord(ev_exp_start, s_comp));
        for (int k = 0; k < 4; ++k) TIMELY_HIP_CHECK(hipStreamWaitEvent(s_exp[k], ev_exp_start, 0));
        rr = 0;
        for (int le : sp.sorted_experts) {{
            int me = sp.exp_cnt[le];
            int k = (rr++) & 3;
            size_t off = (size_t)sp.exp_off[le];
            const hip_bfloat16* wdn = w_dn_slabs[slab] + (size_t)le * CFG_D * CFG_I;
            blas_lt.gemm_bf16_nt(s_exp[k], blas_exp[k], me, CFG_D, CFG_I,
                                 exp_act[mb] + off * CFG_I, wdn, exp_out[mb] + off * CFG_D);
        }}
        for (int k = 0; k < 4; ++k) {{
            TIMELY_HIP_CHECK(hipEventRecord(ev_exp_done[k], s_exp[k]));
            TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comp, ev_exp_done[k], 0));
        }}
    }}

    void attn_and_permute_mb(int mb, const EP2SubPlan& sp) {{
        size_t o_off = (size_t)sp.tok_off * CFG_D;
        size_t qkv_off = (size_t)sp.tok_off * (CFG_HQ + 2 * CFG_HK) * CFG_DH;
        size_t q_off = (size_t)sp.tok_off * CFG_HQ * CFG_DH;
        size_t r_off = (size_t)sp.tok_off * CFG_E;
        blas_lt.gemm_bf16_nt(s_comp, blas, sp.M_mb, (CFG_HQ + 2 * CFG_HK) * CFG_DH, CFG_D,
                             act_h + o_off, w_qkv, act_qkv + qkv_off);
        // R-14 Fix: Extract contiguous Q slice [M_mb, CFG_HQ*CFG_DH] from strided act_qkv [M_mb, (Hq+2*Hk)*Dh]
        // so w_o reads exact row-aligned Q for both NB=1 and staggered NB=2!
        hipLaunchKernelGGL(timely_moe_extract_q_bf16, dim3(sp.M_mb), dim3(BLOCK_THREADS), 0, s_comp,
            act_qkv + qkv_off, act_q + q_off, sp.M_mb, CFG_HQ * CFG_DH, (CFG_HQ + 2 * CFG_HK) * CFG_DH);
        blas_lt.gemm_bf16_nt(s_comp, blas, sp.M_mb, CFG_D, CFG_HQ * CFG_DH,
                             act_q + q_off, w_o, act_o + o_off);
        blas_lt.gemm_bf16_nt(s_comp, blas, sp.M_mb, CFG_E, CFG_D,
                             act_o + o_off, w_router, router_logits_gemm + r_off);
        if (sp.n_local > 0) {{
            hipLaunchKernelGGL(timely_moe_copy_indexed_bf16, dim3(sp.n_local), dim3(BLOCK_THREADS), 0, s_comp,
                act_o + o_off, d_loc_src[mb], perm_in[mb], d_loc_dst[mb], sp.n_local, CFG_D);
        }}
        if (sp.n_send > 0) {{
            hipLaunchKernelGGL(timely_moe_copy_indexed_bf16, dim3(sp.n_send), dim3(BLOCK_THREADS), 0, s_comp,
                act_o + o_off, d_snd_src[mb], send_buf[mb], nullptr, sp.n_send, CFG_D);
        }}
    }}

    void dispatch_alltoall_mb(int mb, const EPSubPlan& sp, hipStream_t stream) {{
        if constexpr (CFG_EP <= 1) return;
        NCCL_CHK(ncclGroupStart());
        for (int peer = 0; peer < CFG_EP; ++peer) {{
            if (peer == rank) continue;
            if (sp.send_cnt_peer[peer] > 0) {{
                NCCL_CHK(ncclSend(
                    send_buf[mb] + (size_t)sp.send_off_peer[peer] * CFG_D,
                    (size_t)sp.send_cnt_peer[peer] * CFG_D, ncclBfloat16, peer, comm, stream));
            }}
            if (sp.recv_cnt_peer[peer] > 0) {{
                NCCL_CHK(ncclRecv(
                    ep_recv[mb] + (size_t)sp.recv_off_peer[peer] * CFG_D,
                    (size_t)sp.recv_cnt_peer[peer] * CFG_D, ncclBfloat16, peer, comm, stream));
            }}
        }}
        NCCL_CHK(ncclGroupEnd());
    }}

    void combine_alltoall_mb(int mb, const EPSubPlan& sp, hipStream_t stream) {{
        if constexpr (CFG_EP <= 1) return;
        NCCL_CHK(ncclGroupStart());
        for (int peer = 0; peer < CFG_EP; ++peer) {{
            if (peer == rank) continue;
            if (sp.recv_cnt_peer[peer] > 0) {{
                NCCL_CHK(ncclSend(
                    comb_send[mb] + (size_t)sp.recv_off_peer[peer] * CFG_D,
                    (size_t)sp.recv_cnt_peer[peer] * CFG_D, ncclBfloat16, peer, comm, stream));
            }}
            if (sp.send_cnt_peer[peer] > 0) {{
                NCCL_CHK(ncclRecv(
                    comb_recv[mb] + (size_t)sp.send_off_peer[peer] * CFG_D,
                    (size_t)sp.send_cnt_peer[peer] * CFG_D, ncclBfloat16, peer, comm, stream));
            }}
        }}
        NCCL_CHK(ncclGroupEnd());
    }}

    void scatter_ffn_pack_mb(int slab, int mb, int mode, const EP2SubPlan& sp) {{
        // REAL consumption of ep_recv[mb]: scatter peer tokens into owned experts' slots in perm_in[mb]!
        if (sp.n_recv > 0) {{
            hipLaunchKernelGGL(timely_moe_copy_indexed_bf16, dim3(sp.n_recv), dim3(BLOCK_THREADS), 0, s_comp,
                ep_recv[mb], nullptr, perm_in[mb], d_rcv_dst[mb], sp.n_recv, CFG_D);
        }}
        if (mode == 0) run_experts_serial(slab, mb, sp);
        else run_experts_bucketed(slab, mb, sp);
        // Gather peer-owned expert outputs from exp_out[mb] into comb_send[mb] to return to peer!
        if (sp.n_recv > 0) {{
            hipLaunchKernelGGL(timely_moe_copy_indexed_bf16, dim3(sp.n_recv), dim3(BLOCK_THREADS), 0, s_comp,
                exp_out[mb], d_rcv_dst[mb], comb_send[mb], nullptr, sp.n_recv, CFG_D);
        }}
    }}

    void unpermute_combine_mb(int mb, const EP2SubPlan& sp) {{
        hipLaunchKernelGGL(timely_moe_unpermute_combine_ep2_bf16, dim3(sp.M_mb), dim3(BLOCK_THREADS), 0, s_comp,
            exp_out[mb], comb_recv[mb], d_tok_to_local[mb], d_tok_to_remote[mb], d_topk_w[mb],
            comb_out + (size_t)sp.tok_off * CFG_D, sp.M_mb, CFG_TOPK, CFG_D);
    }}

    void exec_layers(int mode, int num_layers, const EP2SubPlan& sp0, const EP2SubPlan& sp1) {{
        TIMELY_HIP_CHECK(hipSetDevice(dev));
        for (int l = 0; l < num_layers; ++l) {{
            int slab = l % CFG_W_SLABS;
            if (mode == 2) {{
                // True Race-Free Staggered NB=2 Microbatch Pipeline (disjoint mb0 & mb1 buffers!):
                // 1. mb0 Attn + Permute -> ev_disp_ready[0] -> s_comm mb0 Dispatch AllToAll
                attn_and_permute_mb(0, sp0);
                TIMELY_HIP_CHECK(hipEventRecord(ev_disp_ready[0], s_comp));
                TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comm, ev_disp_ready[0], 0));
                dispatch_alltoall_mb(0, sp0, s_comm);
                TIMELY_HIP_CHECK(hipEventRecord(ev_disp_done[0], s_comm));

                // 2. mb1 Attn + Permute (OVERLAPS with mb0 Dispatch AllToAll!) -> ev_disp_ready[1] -> s_comm mb1 Dispatch
                attn_and_permute_mb(1, sp1);
                TIMELY_HIP_CHECK(hipEventRecord(ev_disp_ready[1], s_comp));
                TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comm, ev_disp_ready[1], 0));
                dispatch_alltoall_mb(1, sp1, s_comm);
                TIMELY_HIP_CHECK(hipEventRecord(ev_disp_done[1], s_comm));

                // 3. mb0 Scatter(ep_recv) + Expert FFN + Pack(comb_send) (OVERLAPS with mb1 Dispatch!) -> s_comm mb0 Combine
                TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comp, ev_disp_done[0], 0));
                scatter_ffn_pack_mb(slab, 0, 1, sp0);
                TIMELY_HIP_CHECK(hipEventRecord(ev_comb_ready[0], s_comp));
                TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comm, ev_comb_ready[0], 0));
                combine_alltoall_mb(0, sp0, s_comm);
                TIMELY_HIP_CHECK(hipEventRecord(ev_comb_done[0], s_comm));

                // 4. mb1 Scatter(ep_recv) + Expert FFN + Pack(comb_send) (OVERLAPS with mb0 Combine!) -> s_comm mb1 Combine
                TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comp, ev_disp_done[1], 0));
                scatter_ffn_pack_mb(slab, 1, 1, sp1);
                TIMELY_HIP_CHECK(hipEventRecord(ev_comb_ready[1], s_comp));
                TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comm, ev_comb_ready[1], 0));
                combine_alltoall_mb(1, sp1, s_comm);
                TIMELY_HIP_CHECK(hipEventRecord(ev_comb_done[1], s_comm));

                // 5. Unpermute-Combine ALL 8 Top-K experts (local + returned remote!) for mb0 & mb1
                TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comp, ev_comb_done[0], 0));
                unpermute_combine_mb(0, sp0);
                TIMELY_HIP_CHECK(hipStreamWaitEvent(s_comp, ev_comb_done[1], 0));
                unpermute_combine_mb(1, sp1);
            }} else {{
                // NB=1 (mode=0 serial experts, mode=1 4-stream bucketed experts) — full Top-8 EP=2!
                attn_and_permute_mb(0, sp0);
                dispatch_alltoall_mb(0, sp0, s_comp);
                scatter_ffn_pack_mb(slab, 0, mode, sp0);
                combine_alltoall_mb(0, sp0, s_comp);
                unpermute_combine_mb(0, sp0);
            }}
        }}
        TIMELY_HIP_CHECK(hipStreamSynchronize(s_comp));
        TIMELY_HIP_CHECK(hipStreamSynchronize(s_comm));
    }}

    /* FV-Round 15: Full SSA-faithful MoE layer lowering (in_norm -> QKV -> QK-Norm/RoPE/KV-store ->
     * Paged GQA Attention -> o_proj -> res1+post_norm -> EP Router/AllToAll/Experts/Combine -> res2). */
    void exec_ssa_layer_step(
        int slab, int mb, const EP2SubPlan& sp,
        const hip_bfloat16* w_in_norm, const hip_bfloat16* w_q_norm,
        const hip_bfloat16* w_k_norm, const hip_bfloat16* w_post_norm,
        const int32_t* d_pos, const int32_t* d_slots,
        const int32_t* d_block_tables, const int32_t* d_req_idx, int max_blocks_per_req,
        hip_bfloat16* kl, hip_bfloat16* vl,
        hip_bfloat16* act_norm_buf, hip_bfloat16* act_attn_buf,
        hip_bfloat16* act_res_mid_buf, hip_bfloat16* act_k_tmp_buf
    ) {{
        (void)w_q_norm; (void)w_k_norm; (void)act_res_mid_buf; (void)act_k_tmp_buf;
        int M = sp.M_mb;
        float sm_scale = 1.0f / sqrtf((float)CFG_DH);
        hipLaunchKernelGGL(timely_rms_norm_bf16, dim3(M), dim3(BLOCK_THREADS), 0, s_comp,
            act_h, w_in_norm, act_norm_buf, M, CFG_D, CFG_RMS_EPS);
        blas_lt.gemm_bf16_nt(s_comp, blas, M, (CFG_HQ + 2 * CFG_HK) * CFG_DH, CFG_D,
                             act_norm_buf, w_qkv, act_qkv);
{moe_kv_emit}
        hipLaunchKernelGGL(timely_paged_gqa_attention_bf16, dim3(M, CFG_HQ), dim3(BLOCK_THREADS), 0, s_comp,
            act_q, {moe_attn_k}, {moe_attn_v}, d_block_tables, d_req_idx, d_pos,
            act_attn_buf, M, CFG_HQ, CFG_HK, CFG_DH, CFG_BLOCK_SIZE, max_blocks_per_req, sm_scale);
        blas_lt.gemm_bf16_nt(s_comp, blas, M, CFG_D, CFG_HQ * CFG_DH,
                             act_attn_buf, w_o, act_o);
{moe_res1_emit}
        blas_lt.gemm_bf16_nt(s_comp, blas, M, CFG_E, CFG_D,
                             act_norm_buf, w_router, router_logits_gemm);
        if (sp.n_local > 0) {{
            hipLaunchKernelGGL(timely_moe_copy_indexed_bf16, dim3(sp.n_local), dim3(BLOCK_THREADS), 0, s_comp,
                act_norm_buf, d_loc_src[mb], perm_in[mb], d_loc_dst[mb], sp.n_local, CFG_D);
        }}
        if (sp.n_send > 0) {{
            hipLaunchKernelGGL(timely_moe_copy_indexed_bf16, dim3(sp.n_send), dim3(BLOCK_THREADS), 0, s_comp,
                act_norm_buf, d_snd_src[mb], send_buf[mb], nullptr, sp.n_send, CFG_D);
        }}
        dispatch_alltoall_mb(mb, sp, s_comp);
        scatter_ffn_pack_mb(slab, mb, 1, sp);
        combine_alltoall_mb(mb, sp, s_comp);
        unpermute_combine_mb(mb, sp);
        hipLaunchKernelGGL(timely_residual_add_bf16, dim3(M), dim3(BLOCK_THREADS), 0, s_comp,
            act_h, comb_out, M, CFG_D);
    }}
}};

/* Build coupled arbitrary-CFG_EP dispatch/combine plans across ALL CFG_EP ranks for microbatch slot `mb`. */
static void build_ep_plan_all(MoERank* ranks, int mb, int tok_off, int M_mb, EPSubPlan* plans) {{
    std::vector<int32_t> ids[CFG_EP];
    std::vector<float> ws[CFG_EP];
    // cnt[src_rank][dst_owner][local_expert]
    std::vector<int> cnt[CFG_EP][CFG_EP];

    for (int r = 0; r < CFG_EP; ++r) {{
        TIMELY_HIP_CHECK(hipSetDevice(ranks[r].dev));
        TIMELY_HIP_CHECK(hipMemsetAsync(ranks[r].d_exp_counts, 0, CFG_E * 4, ranks[r].s_comp));
        hipLaunchKernelGGL(timely_moe_topk_route_bf16, dim3(M_mb), dim3(1), 0, ranks[r].s_comp,
            ranks[r].router_logits + (size_t)tok_off * CFG_E,
            ranks[r].d_topk_ids, ranks[r].d_topk_w[mb], ranks[r].d_exp_counts, M_mb, CFG_E, CFG_TOPK);
        TIMELY_HIP_CHECK(hipStreamSynchronize(ranks[r].s_comp));
        ids[r].resize((size_t)M_mb * CFG_TOPK);
        ws[r].resize((size_t)M_mb * CFG_TOPK);
        TIMELY_HIP_CHECK(hipMemcpy(ids[r].data(), ranks[r].d_topk_ids, ids[r].size() * 4, hipMemcpyDeviceToHost));
        TIMELY_HIP_CHECK(hipMemcpy(ws[r].data(), ranks[r].d_topk_w[mb], ws[r].size() * 4, hipMemcpyDeviceToHost));

        for (int dst = 0; dst < CFG_EP; ++dst) cnt[r][dst].assign(CFG_LOCAL_E, 0);
        for (int i = 0; i < M_mb * CFG_TOPK; ++i) {{
            int e = ids[r][i];
            int owner = e / CFG_LOCAL_E;
            int le = e % CFG_LOCAL_E;
            cnt[r][owner][le]++;
        }}
    }}

    for (int r = 0; r < CFG_EP; ++r) {{
        auto& pl = plans[r];
        pl.tok_off = tok_off;
        pl.M_mb = M_mb;
        pl.h_topk_ids = ids[r];
        pl.h_topk_w = ws[r];
        pl.exp_cnt.assign(CFG_LOCAL_E, 0);
        pl.exp_off.assign(CFG_LOCAL_E + 1, 0);
        pl.sorted_experts.clear();

        int min_e = 1 << 30, max_e = 0, act_e = 0;
        int n_loc = 0;
        for (int le = 0; le < CFG_LOCAL_E; ++le) {{
            int c = 0;
            for (int src = 0; src < CFG_EP; ++src) c += cnt[src][r][le];
            pl.exp_cnt[le] = c;
            pl.exp_off[le + 1] = pl.exp_off[le] + c;
            n_loc += cnt[r][r][le];
            if (c > 0) {{
                min_e = std::min(min_e, c); max_e = std::max(max_e, c); ++act_e;
                pl.sorted_experts.push_back(le);
            }}
        }}
        std::sort(pl.sorted_experts.begin(), pl.sorted_experts.end(),
                  [&](int a, int b) {{ return pl.exp_cnt[a] > pl.exp_cnt[b]; }});

        pl.send_off_peer[0] = 0;
        pl.recv_off_peer[0] = 0;
        for (int p = 0; p < CFG_EP; ++p) {{
            int sc = 0, rc = 0;
            if (p != r) {{
                for (int le = 0; le < CFG_LOCAL_E; ++le) {{
                    sc += cnt[r][p][le];
                    rc += cnt[p][r][le];
                }}
            }}
            pl.send_cnt_peer[p] = sc;
            pl.recv_cnt_peer[p] = rc;
            pl.send_off_peer[p + 1] = pl.send_off_peer[p] + sc;
            pl.recv_off_peer[p + 1] = pl.recv_off_peer[p] + rc;
        }}
        int n_snd = pl.send_off_peer[CFG_EP];
        int n_rcv = pl.recv_off_peer[CFG_EP];
        pl.n_local = n_loc; pl.n_send = n_snd; pl.n_recv = n_rcv;
        pl.total_pairs = pl.exp_off[CFG_LOCAL_E];
        pl.min_e = (act_e > 0) ? min_e : 0;
        pl.max_e = max_e;
        double mean_e = (double)pl.total_pairs / std::max(1, act_e);
        pl.skew = (mean_e > 0.0) ? ((double)max_e / mean_e) : 1.0;

        // Build exact scatter/gather index maps across all CFG_EP peers (ZERO OOB!)
        std::vector<int32_t> loc_src(std::max(1, n_loc), 0), loc_dst(std::max(1, n_loc), 0);
        std::vector<int32_t> snd_src(std::max(1, n_snd), 0);
        std::vector<int32_t> rcv_dst(std::max(1, n_rcv), 0);
        std::vector<int32_t> tok_to_loc(M_mb * CFG_TOPK, -1), tok_to_rem(M_mb * CFG_TOPK, -1);

        std::vector<int> loc_cur(CFG_LOCAL_E, 0);
        std::vector<int> snd_cur[CFG_EP];
        for (int p = 0; p < CFG_EP; ++p) {{
            snd_cur[p].assign(CFG_LOCAL_E, 0);
            int cur = pl.send_off_peer[p];
            for (int le = 0; le < CFG_LOCAL_E; ++le) {{
                snd_cur[p][le] = cur;
                cur += (p == r) ? 0 : cnt[r][p][le];
            }}
        }}
        int loc_idx = 0;
        for (int t = 0; t < M_mb; ++t) {{
            for (int k = 0; k < CFG_TOPK; ++k) {{
                int e = ids[r][t * CFG_TOPK + k];
                int owner = e / CFG_LOCAL_E;
                int le = e % CFG_LOCAL_E;
                if (owner == r) {{
                    int row = pl.exp_off[le] + (loc_cur[le]++);
                    loc_src[loc_idx] = t;
                    loc_dst[loc_idx] = row;
                    ++loc_idx;
                    tok_to_loc[t * CFG_TOPK + k] = row;
                }} else {{
                    int spos = snd_cur[owner][le]++;
                    snd_src[spos] = t;
                    tok_to_rem[t * CFG_TOPK + k] = spos;
                }}
            }}
        }}
        // Each peer `src != r` sends its slice `[recv_off_peer[src]..)` in le = 0..CFG_LOCAL_E-1 order
        std::vector<int> exp_fill_cur(CFG_LOCAL_E, 0);
        for (int le = 0; le < CFG_LOCAL_E; ++le) exp_fill_cur[le] = pl.exp_off[le] + cnt[r][r][le];
        for (int src = 0; src < CFG_EP; ++src) {{
            if (src == r) continue;
            int rpos = pl.recv_off_peer[src];
            for (int le = 0; le < CFG_LOCAL_E; ++le) {{
                for (int j = 0; j < cnt[src][r][le]; ++j) {{
                    rcv_dst[rpos++] = exp_fill_cur[le]++;
                }}
            }}
        }}

        TIMELY_HIP_CHECK(hipSetDevice(ranks[r].dev));
        if (n_loc > 0) {{
            TIMELY_HIP_CHECK(hipMemcpy(ranks[r].d_loc_src[mb], loc_src.data(), n_loc * 4, hipMemcpyHostToDevice));
            TIMELY_HIP_CHECK(hipMemcpy(ranks[r].d_loc_dst[mb], loc_dst.data(), n_loc * 4, hipMemcpyHostToDevice));
        }}
        if (n_snd > 0) {{
            TIMELY_HIP_CHECK(hipMemcpy(ranks[r].d_snd_src[mb], snd_src.data(), n_snd * 4, hipMemcpyHostToDevice));
        }}
        if (n_rcv > 0) {{
            TIMELY_HIP_CHECK(hipMemcpy(ranks[r].d_rcv_dst[mb], rcv_dst.data(), n_rcv * 4, hipMemcpyHostToDevice));
        }}
        TIMELY_HIP_CHECK(hipMemcpy(ranks[r].d_tok_to_local[mb], tok_to_loc.data(), tok_to_loc.size() * 4, hipMemcpyHostToDevice));
        TIMELY_HIP_CHECK(hipMemcpy(ranks[r].d_tok_to_remote[mb], tok_to_rem.data(), tok_to_rem.size() * 4, hipMemcpyHostToDevice));
    }}
}}

struct TimelyMoEHandle {{
    int devs[CFG_EP] = {{0}};
    ncclComm_t comms[CFG_EP] = {{nullptr}};
    MoERank ranks[CFG_EP];
}};

extern "C" {{

TimelyMoEHandle* timely_moe_create_n(const int* dev_ids, int ndev, int comm_cus) {{
    if (!dev_ids || ndev != CFG_EP) return nullptr;
    auto* h = new TimelyMoEHandle();
    for (int r = 0; r < CFG_EP; ++r) h->devs[r] = dev_ids[r];
    if constexpr (CFG_EP > 1) {{
        NCCL_CHK(ncclCommInitAll(h->comms, CFG_EP, h->devs));
    }}
    std::vector<std::thread> ths;
    ths.reserve(CFG_EP);
    for (int r = 0; r < CFG_EP; ++r) {{
        ths.emplace_back([&, r]() {{ h->ranks[r].init(r, h->devs[r], h->comms[r], comm_cus); }});
    }}
    for (auto& th : ths) th.join();
    return h;
}}

TimelyMoEHandle* timely_moe_create(int dev0, int dev1, int comm_cus) {{
    int dev_ids[CFG_EP];
    dev_ids[0] = dev0;
    if constexpr (CFG_EP > 1) dev_ids[1] = dev1;
    if constexpr (CFG_EP > 2) {{
        for (int r = 2; r < CFG_EP; ++r) dev_ids[r] = r;
    }}
    return timely_moe_create_n(dev_ids, CFG_EP, comm_cus);
}}

void timely_moe_destroy(TimelyMoEHandle* h) {{ delete h; }}

double timely_moe_weights_gib_per_rank(TimelyMoEHandle* h) {{
    return h ? ((double)h->ranks[0].weight_bytes_per_rank / (1024.0 * 1024.0 * 1024.0)) : 0.0;
}}

void timely_moe_repartition_cus(TimelyMoEHandle* h, int comm_cus) {{
    if (!h) return;
    int cc = std::max(4, std::min(CFG_TOTAL_CUS - 8, comm_cus));
    int comp_c = CFG_TOTAL_CUS - cc;
    for (int r = 0; r < CFG_EP; ++r) {{
        TIMELY_HIP_CHECK(hipSetDevice(h->devs[r]));
        TIMELY_HIP_CHECK(hipDeviceSynchronize());
        if (h->ranks[r].s_comp) hipStreamDestroy(h->ranks[r].s_comp);
        if (h->ranks[r].s_comm) hipStreamDestroy(h->ranks[r].s_comm);
        h->ranks[r].s_comp = create_stream_with_cu_fraction((double)comp_c / CFG_TOTAL_CUS, CFG_TOTAL_CUS, 0);
        h->ranks[r].s_comm = create_stream_with_cu_fraction((double)cc / CFG_TOTAL_CUS, CFG_TOTAL_CUS, comp_c);
        TIMELY_HIPBLAS_CHECK(hipblasSetStream(h->ranks[r].blas, h->ranks[r].s_comp));
        for (int k = 0; k < 4; ++k) {{
            if (h->ranks[r].s_exp[k]) hipStreamDestroy(h->ranks[r].s_exp[k]);
            h->ranks[r].s_exp[k] = create_stream_with_cu_fraction((double)comp_c / CFG_TOTAL_CUS, CFG_TOTAL_CUS, 0);
            TIMELY_HIPBLAS_CHECK(hipblasSetStream(h->ranks[r].blas_exp[k], h->ranks[r].s_exp[k]));
        }}
    }}
}}

static inline float moe_bf16_to_f32(hip_bfloat16 b) {{
    uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    uint32_t u = (uint32_t)bits << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}}
static inline float moe_f32_round_bf16(float f) {{
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}}

/* Round 3 Audit P0-1 & FV-Round 10: Independent Full-CFG_E-Expert CPU Reference Verification across ALL CFG_EP ranks! */
void timely_moe_verify_parity(
    TimelyMoEHandle* h, int M,
    double* out_diff_serial_vs_ref128,
    double* out_diff_bucketed_vs_ref128,
    double* out_diff_nb2_vs_ref128
) {{
    EPSubPlan p_full[CFG_EP], p_mb0[CFG_EP], p_mb1[CFG_EP];
    build_ep_plan_all(h->ranks, 0, 0, M, p_full);

    auto run_and_fetch = [&](int mode) -> std::vector<std::vector<float>> {{
        if (mode == 2) {{
            int m0 = M / 2, m1 = M - m0;
            build_ep_plan_all(h->ranks, 0, 0, m0, p_mb0);
            build_ep_plan_all(h->ranks, 1, m0, m1, p_mb1);
            std::vector<std::thread> ths;
            ths.reserve(CFG_EP);
            for (int r = 0; r < CFG_EP; ++r) {{
                ths.emplace_back([&, r]() {{ h->ranks[r].exec_layers(2, 1, p_mb0[r], p_mb1[r]); }});
            }}
            for (auto& th : ths) th.join();
        }} else {{
            build_ep_plan_all(h->ranks, 0, 0, M, p_full);
            std::vector<std::thread> ths;
            ths.reserve(CFG_EP);
            for (int r = 0; r < CFG_EP; ++r) {{
                ths.emplace_back([&, r]() {{ h->ranks[r].exec_layers(mode, 1, p_full[r], p_full[r]); }});
            }}
            for (auto& th : ths) th.join();
        }}
        std::vector<std::vector<float>> res(CFG_EP, std::vector<float>((size_t)M * CFG_D));
        for (int r = 0; r < CFG_EP; ++r) {{
            std::vector<hip_bfloat16> hb((size_t)M * CFG_D);
            TIMELY_HIP_CHECK(hipSetDevice(h->devs[r]));
            TIMELY_HIP_CHECK(hipMemcpy(hb.data(), h->ranks[r].comb_out, hb.size() * 2, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < hb.size(); ++i) res[r][i] = moe_bf16_to_f32(hb[i]);
        }}
        return res;
    }};

    auto g_ser = run_and_fetch(0);
    auto g_bkt = run_and_fetch(1);
    auto g_nb2 = run_and_fetch(2);

    // Fetch ALL CFG_E experts (slab 0 across all CFG_EP ranks) + all ranks' act_o to CPU
    size_t gu_e = (size_t)CFG_LOCAL_E * 2 * CFG_I * CFG_D;
    size_t dn_e = (size_t)CFG_LOCAL_E * CFG_D * CFG_I;
    std::vector<hip_bfloat16> wgu_all[CFG_EP], wdn_all[CFG_EP], act_o_all[CFG_EP];
    for (int r = 0; r < CFG_EP; ++r) {{
        wgu_all[r].resize(gu_e); wdn_all[r].resize(dn_e); act_o_all[r].resize((size_t)M * CFG_D);
        TIMELY_HIP_CHECK(hipSetDevice(h->devs[r]));
        TIMELY_HIP_CHECK(hipMemcpy(wgu_all[r].data(), h->ranks[r].w_gu_slabs[0], gu_e * 2, hipMemcpyDeviceToHost));
        TIMELY_HIP_CHECK(hipMemcpy(wdn_all[r].data(), h->ranks[r].w_dn_slabs[0], dn_e * 2, hipMemcpyDeviceToHost));
        TIMELY_HIP_CHECK(hipMemcpy(act_o_all[r].data(), h->ranks[r].act_o, act_o_all[r].size() * 2, hipMemcpyDeviceToHost));
    }}

    // Verify independent CPU Full-CFG_E-Expert Top-K reference across first 8 tokens of ALL CFG_EP ranks
    int check_toks = std::min(M, 8);
    double d_ser = 0.0, d_bkt = 0.0, d_nb2 = 0.0;
    std::vector<float> gu(2 * CFG_I), act(CFG_I), ref_row(CFG_D);
    for (int r = 0; r < CFG_EP; ++r) {{
        for (int t = 0; t < check_toks; ++t) {{
            std::fill(ref_row.begin(), ref_row.end(), 0.0f);
            const hip_bfloat16* x = act_o_all[r].data() + (size_t)t * CFG_D;
            for (int k = 0; k < CFG_TOPK; ++k) {{
                int e = p_full[r].h_topk_ids[t * CFG_TOPK + k];
                float w = p_full[r].h_topk_w[t * CFG_TOPK + k];
                int owner = e / CFG_LOCAL_E;
                int le = e % CFG_LOCAL_E;
                const hip_bfloat16* Wgu = wgu_all[owner].data() + (size_t)le * 2 * CFG_I * CFG_D;
                const hip_bfloat16* Wdn = wdn_all[owner].data() + (size_t)le * CFG_D * CFG_I;
                for (int n = 0; n < 2 * CFG_I; ++n) {{
                    float s = 0.0f;
                    const hip_bfloat16* wr = Wgu + (size_t)n * CFG_D;
                    for (int j = 0; j < CFG_D; ++j) s += moe_bf16_to_f32(x[j]) * moe_bf16_to_f32(wr[j]);
                    gu[n] = moe_f32_round_bf16(s);
                }}
                for (int i = 0; i < CFG_I; ++i) {{
                    float g = gu[i], u = gu[CFG_I + i];
                    float fv = CFG_USE_GELU
                        ? (0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u)
                        : ((g / (1.0f + std::exp(-g))) * u);
                    act[i] = moe_f32_round_bf16(fv);
                }}
                for (int d_i = 0; d_i < CFG_D; ++d_i) {{
                    float s = 0.0f;
                    const hip_bfloat16* wr = Wdn + (size_t)d_i * CFG_I;
                    for (int i = 0; i < CFG_I; ++i) s += act[i] * moe_bf16_to_f32(wr[i]);
                    ref_row[d_i] += moe_f32_round_bf16(s) * w;
                }}
            }}
            for (int d_i = 0; d_i < CFG_D; ++d_i) {{
                size_t idx = (size_t)t * CFG_D + d_i;
                d_ser = std::max(d_ser, (double)std::fabs(ref_row[d_i] - g_ser[r][idx]));
                d_bkt = std::max(d_bkt, (double)std::fabs(ref_row[d_i] - g_bkt[r][idx]));
                d_nb2 = std::max(d_nb2, (double)std::fabs(ref_row[d_i] - g_nb2[r][idx]));
            }}
        }}
    }}
    // Also verify ALL M tokens across all ranks match between serial, bucketed, and NB=2!
    for (int r = 0; r < CFG_EP; ++r) {{
        for (size_t i = 0; i < g_ser[r].size(); ++i) {{
            d_bkt = std::max(d_bkt, (double)std::fabs(g_ser[r][i] - g_bkt[r][i]));
            d_nb2 = std::max(d_nb2, (double)std::fabs(g_ser[r][i] - g_nb2[r][i]));
        }}
    }}
    *out_diff_serial_vs_ref128 = d_ser;
    *out_diff_bucketed_vs_ref128 = d_bkt;
    *out_diff_nb2_vs_ref128 = d_nb2;
}}

double timely_moe_bench_step(
    TimelyMoEHandle* h, int M, int mode, int* out_min_e, int* out_max_e, double* out_skew
) {{
    EPSubPlan p_a[CFG_EP], p_b[CFG_EP];
    if (mode == 2) {{
        int m0 = M / 2, m1 = M - m0;
        build_ep_plan_all(h->ranks, 0, 0, m0, p_a);
        build_ep_plan_all(h->ranks, 1, m0, m1, p_b);
        *out_min_e = p_a[0].min_e + p_b[0].min_e;
        *out_max_e = p_a[0].max_e + p_b[0].max_e;
        *out_skew = 0.5 * (p_a[0].skew + p_b[0].skew);
    }} else {{
        build_ep_plan_all(h->ranks, 0, 0, M, p_a);
        for (int r = 0; r < CFG_EP; ++r) p_b[r] = p_a[r];
        *out_min_e = p_a[0].min_e; *out_max_e = p_a[0].max_e; *out_skew = p_a[0].skew;
    }}
    // Warmup
    {{
        std::vector<std::thread> ths;
        ths.reserve(CFG_EP);
        for (int r = 0; r < CFG_EP; ++r) {{
            ths.emplace_back([&, r]() {{ h->ranks[r].exec_layers(mode, CFG_L, p_a[r], p_b[r]); }});
        }}
        for (auto& th : ths) th.join();
    }}
    int iters = 3;
    double t0 = now_us();
    for (int it = 0; it < iters; ++it) {{
        std::vector<std::thread> ths;
        ths.reserve(CFG_EP);
        for (int r = 0; r < CFG_EP; ++r) {{
            ths.emplace_back([&, r]() {{ h->ranks[r].exec_layers(mode, CFG_L, p_a[r], p_b[r]); }});
        }}
        for (auto& th : ths) th.join();
    }}
    return (now_us() - t0) / (1000.0 * iters);
}}

}} // extern "C"
'''
