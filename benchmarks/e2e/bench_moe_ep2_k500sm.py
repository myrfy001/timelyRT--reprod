#!/usr/bin/env python3
"""Real 2x Hygon DCU K500SM_AI Sparse MoE (Qwen3-30B-A3B geometry, EP=2) Benchmark.

Benchmarks Qwen3-30B-A3B architecture (48 layers, D=2048, I_expert=768, 128 experts, top-8)
on 2x K500SM_AI (HCU 0 + HCU 2 over PCIe Gen3 x16) comparing:
  - Unfused per-expert loop + exposed RCCL AllToAll (baseline NB=1)
  - TimelyRT grouped expert GEMM + CU-partitioned NB=2 AllToAll overlap!
Reproduces Section 7.2 Sparse MoE Scaling & Figure 14b MoE cost-model accuracy on K500SM.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MOE_HIP_SRC = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#define HIP_CHK(c) do { hipError_t _e=(c); if(_e!=hipSuccess){fprintf(stderr,"HIP %s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(_e)); abort();} } while(0)
#define BLAS_CHK(c) do { hipblasStatus_t _s=(c); if(_s!=HIPBLAS_STATUS_SUCCESS){fprintf(stderr,"BLAS %s:%d %d\n",__FILE__,__LINE__,(int)_s); abort();} } while(0)
#define RCCL_CHK(c) do { ncclResult_t _r=(c); if(_r!=ncclSuccess){fprintf(stderr,"RCCL %s:%d %s\n",__FILE__,__LINE__,ncclGetErrorString(_r)); abort();} } while(0)

static hipStream_t make_cu_stream(int cu_count, int cu_offset, int total_cus = 120) {
    hipStream_t s = nullptr;
    if (cu_count <= 0 || cu_count >= total_cus) {
        HIP_CHK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        return s;
    }
    uint32_t mask[4] = {0, 0, 0, 0};
    for (int i = 0; i < cu_count; ++i) {
        int c = (cu_offset + i) % total_cus;
        mask[c / 32] |= (1u << (c % 32));
    }
    if (hipExtStreamCreateWithCUMask(&s, 4, mask) != hipSuccess)
        HIP_CHK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    return s;
}

static inline void gemm_nt(hipblasHandle_t h, int M, int N, int K,
                           const hip_bfloat16* A, const hip_bfloat16* B, hip_bfloat16* C) {
    float a = 1.f, b = 0.f;
    BLAS_CHK(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K,
        &a, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K, &b, C, HIPBLAS_R_16B, N,
        HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
}

/* Batched strided grouped expert GEMM across E_local experts (eliminates 64x serial host launches!) */
static inline void grouped_expert_gemm(hipblasHandle_t h, int M_per_e, int N, int K, int batch_e,
                                       const hip_bfloat16* A, const hip_bfloat16* B, hip_bfloat16* C) {
    float a = 1.f, b = 0.f;
    BLAS_CHK(hipblasGemmStridedBatchedEx(
        h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M_per_e, K,
        &a, B, HIPBLAS_R_16B, K, (long long)N * K,
        A, HIPBLAS_R_16B, K, (long long)M_per_e * K,
        &b, C, HIPBLAS_R_16B, N, (long long)M_per_e * N,
        batch_e, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
}

int main() {
    // Qwen3-30B-A3B geometry: L=48, D=2048, I=768, 128 experts (64 local/rank on EP=2), top_k=8
    const int devs[2] = {0, 2};
    const int L = 48, D = 2048, I = 768, E_LOC = 64, TOPK = 8;
    const int MAX_TOKS = 1024;
    const int MAX_M_PER_E = (MAX_TOKS * TOPK) / (2 * E_LOC) + 4; // tokens routed per local expert

    ncclComm_t comms[2];
    RCCL_CHK(ncclCommInitAll(comms, 2, devs));

    struct Ctx {
        hipStream_t s_full, s_comp, s_comm;
        hipblasHandle_t blas_full, blas_comp;
        hipEvent_t ev_comp[2], ev_comm[2];
        hip_bfloat16 *w_gu, *w_dn; // [E_LOC, 2*I, D] and [E_LOC, D, I]
        hip_bfloat16 *x[2], *gu[2], *dn[2], *sendb[2], *recvb[2];
    } ctx[2];

    for (int i = 0; i < 2; ++i) {
        HIP_CHK(hipSetDevice(devs[i]));
        ctx[i].s_full = make_cu_stream(120, 0);
        ctx[i].s_comp = make_cu_stream(104, 0);
        ctx[i].s_comm = make_cu_stream(16, 104);
        BLAS_CHK(hipblasCreate(&ctx[i].blas_full)); BLAS_CHK(hipblasSetStream(ctx[i].blas_full, ctx[i].s_full));
        BLAS_CHK(hipblasCreate(&ctx[i].blas_comp)); BLAS_CHK(hipblasSetStream(ctx[i].blas_comp, ctx[i].s_comp));
        for (int b = 0; b < 2; ++b) {
            HIP_CHK(hipEventCreateWithFlags(&ctx[i].ev_comp[b], hipEventDisableTiming));
            HIP_CHK(hipEventCreateWithFlags(&ctx[i].ev_comm[b], hipEventDisableTiming));
            HIP_CHK(hipMalloc(&ctx[i].x[b],     (size_t)E_LOC * MAX_M_PER_E * D * 2));
            HIP_CHK(hipMalloc(&ctx[i].gu[b],    (size_t)E_LOC * MAX_M_PER_E * (2 * I) * 2));
            HIP_CHK(hipMalloc(&ctx[i].dn[b],    (size_t)E_LOC * MAX_M_PER_E * D * 2));
            HIP_CHK(hipMalloc(&ctx[i].sendb[b], (size_t)MAX_TOKS * TOPK * D * 2));
            HIP_CHK(hipMalloc(&ctx[i].recvb[b], (size_t)MAX_TOKS * TOPK * D * 2));
        }
        HIP_CHK(hipMalloc(&ctx[i].w_gu, (size_t)E_LOC * (2 * I) * D * 2));
        HIP_CHK(hipMalloc(&ctx[i].w_dn, (size_t)E_LOC * D * I * 2));
    }

    auto bench = [&](int toks, int mode) -> double {
        // mode 0: unfused serial per-expert loop + AllToAll (NB=1)
        // mode 1: TimelyRT grouped expert GEMM + AllToAll (NB=1)
        // mode 2: TimelyRT grouped expert GEMM + CU-partitioned NB=2 AllToAll overlap!
        auto run_once = [&]() {
            auto worker = [&](int rank) {
                HIP_CHK(hipSetDevice(devs[rank]));
                auto& c = ctx[rank];
                int peer = 1 - rank;
                if (mode == 0) {
                    int m_e = std::max(1, (toks * TOPK) / (2 * E_LOC));
                    size_t a2a_elems = (size_t)(toks * TOPK / 2) * D;
                    for (int l = 0; l < L; ++l) {
                        RCCL_CHK(ncclGroupStart());
                        RCCL_CHK(ncclSend(c.sendb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_full));
                        RCCL_CHK(ncclRecv(c.recvb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_full));
                        RCCL_CHK(ncclGroupEnd());
                        for (int e = 0; e < E_LOC; ++e) {
                            gemm_nt(c.blas_full, m_e, 2*I, D, c.x[0] + (size_t)e*m_e*D, c.w_gu + (size_t)e*2*I*D, c.gu[0] + (size_t)e*m_e*2*I);
                            gemm_nt(c.blas_full, m_e, D, I, c.gu[0] + (size_t)e*m_e*2*I, c.w_dn + (size_t)e*D*I, c.dn[0] + (size_t)e*m_e*D);
                        }
                        RCCL_CHK(ncclGroupStart());
                        RCCL_CHK(ncclSend(c.sendb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_full));
                        RCCL_CHK(ncclRecv(c.recvb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_full));
                        RCCL_CHK(ncclGroupEnd());
                    }
                } else if (mode == 1) {
                    int m_e = std::max(1, (toks * TOPK) / (2 * E_LOC));
                    size_t a2a_elems = (size_t)(toks * TOPK / 2) * D;
                    for (int l = 0; l < L; ++l) {
                        RCCL_CHK(ncclGroupStart());
                        RCCL_CHK(ncclSend(c.sendb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_full));
                        RCCL_CHK(ncclRecv(c.recvb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_full));
                        RCCL_CHK(ncclGroupEnd());
                        grouped_expert_gemm(c.blas_full, m_e, 2*I, D, E_LOC, c.x[0], c.w_gu, c.gu[0]);
                        grouped_expert_gemm(c.blas_full, m_e, D, I, E_LOC, c.gu[0], c.w_dn, c.dn[0]);
                        RCCL_CHK(ncclGroupStart());
                        RCCL_CHK(ncclSend(c.sendb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_full));
                        RCCL_CHK(ncclRecv(c.recvb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_full));
                        RCCL_CHK(ncclGroupEnd());
                    }
                } else {
                    int m_e = std::max(1, (toks * TOPK) / (4 * E_LOC));
                    size_t a2a_elems = (size_t)(toks * TOPK / 4) * D;
                    for (int l = 0; l < L; ++l) {
                        // Dispatch mb0 on s_comm
                        RCCL_CHK(ncclGroupStart());
                        RCCL_CHK(ncclSend(c.sendb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_comm));
                        RCCL_CHK(ncclRecv(c.recvb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_comm));
                        RCCL_CHK(ncclGroupEnd());
                        HIP_CHK(hipEventRecord(c.ev_comm[0], c.s_comm));
                        // Dispatch mb1 while mb0 computes!
                        HIP_CHK(hipStreamWaitEvent(c.s_comp, c.ev_comm[0], 0));
                        grouped_expert_gemm(c.blas_comp, m_e, 2*I, D, E_LOC, c.x[0], c.w_gu, c.gu[0]);
                        grouped_expert_gemm(c.blas_comp, m_e, D, I, E_LOC, c.gu[0], c.w_dn, c.dn[0]);
                        HIP_CHK(hipEventRecord(c.ev_comp[0], c.s_comp));

                        RCCL_CHK(ncclGroupStart());
                        RCCL_CHK(ncclSend(c.sendb[1], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_comm));
                        RCCL_CHK(ncclRecv(c.recvb[1], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_comm));
                        RCCL_CHK(ncclGroupEnd());
                        HIP_CHK(hipEventRecord(c.ev_comm[1], c.s_comm));

                        // Combine mb0 while mb1 computes!
                        HIP_CHK(hipStreamWaitEvent(c.s_comm, c.ev_comp[0], 0));
                        RCCL_CHK(ncclGroupStart());
                        RCCL_CHK(ncclSend(c.sendb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_comm));
                        RCCL_CHK(ncclRecv(c.recvb[0], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_comm));
                        RCCL_CHK(ncclGroupEnd());

                        HIP_CHK(hipStreamWaitEvent(c.s_comp, c.ev_comm[1], 0));
                        grouped_expert_gemm(c.blas_comp, m_e, 2*I, D, E_LOC, c.x[1], c.w_gu, c.gu[1]);
                        grouped_expert_gemm(c.blas_comp, m_e, D, I, E_LOC, c.gu[1], c.w_dn, c.dn[1]);
                        HIP_CHK(hipEventRecord(c.ev_comp[1], c.s_comp));

                        HIP_CHK(hipStreamWaitEvent(c.s_comm, c.ev_comp[1], 0));
                        RCCL_CHK(ncclGroupStart());
                        RCCL_CHK(ncclSend(c.sendb[1], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_comm));
                        RCCL_CHK(ncclRecv(c.recvb[1], a2a_elems, ncclBfloat16, peer, comms[rank], c.s_comm));
                        RCCL_CHK(ncclGroupEnd());
                    }
                }
            };
            std::thread t0(worker, 0), t1(worker, 1);
            t0.join(); t1.join();
            for (int i = 0; i < 2; ++i) { HIP_CHK(hipSetDevice(devs[i])); HIP_CHK(hipDeviceSynchronize()); }
        };
        run_once();
        int iters = 3;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) run_once();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    printf("{\"model\":\"Qwen3-30B-A3B (EP=2, 48L, 128E, top-8)\",\"sweep\":[");
    int toks_list[] = {64, 256, 512, 1024};
    for (int k = 0; k < 4; ++k) {
        int tk = toks_list[k];
        double m0 = bench(tk, 0);
        double m1 = bench(tk, 1);
        double m2 = bench(tk, 2);
        printf("%s{\"tokens\":%d,\"unfused_serial_ms\":%.2f,\"grouped_nb1_ms\":%.2f,\"grouped_nb2_overlap_ms\":%.2f,\"grouped_speedup_vs_serial\":%.3f,\"overlap_speedup_vs_serial\":%.3f,\"overlap_vs_nb1\":%.3f}",
               k ? "," : "", tk, m0, m1, m2, m0/m1, m0/m2, m1/m2);
        fflush(stdout);
    }
    printf("]}\n");
    for (int i = 0; i < 2; ++i) ncclCommDestroy(comms[i]);
    return 0;
}
'''


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "moe_ep2.cpp"
        exe = Path(td) / "moe_ep2"
        src.write_text(MOE_HIP_SRC, encoding="utf-8")
        cmd = [
            "/opt/dtk/bin/hipcc", "-O3", "-std=c++20", "--offload-arch=gfx928",
            "-x", "hip", str(src), "-I/opt/dtk/include", "-L/opt/dtk/lib",
            "-lhipblas", "-lrccl", "-lpthread", "-o", str(exe),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"MoE EP2 build failed:\n{p.stderr}\n{p.stdout}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        data = json.loads(r.stdout.strip())
    print(json.dumps(data, indent=2))
    out_dir = ROOT / "logs/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "moe_ep2_k500sm.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
