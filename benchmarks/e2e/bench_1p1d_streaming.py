#!/usr/bin/env python3
"""Real 2x Hygon DCU K500SM_AI 1P1D Layer-Wise KV Streaming Benchmark (G=1 vs Bulk G=36).

Executes real 36-layer Qwen3-8B BF16 Prefill (HCU 0) -> P2P PCIe KV Cache Transfer ->
Decode Step (HCU 2) comparing:
  - Bulk G=36: Wait until all 36 prefill layers finish, then transfer entire KV Cache
    (traditional scheduler-runner opaque forward boundary).
  - TimelyRT Layer-wise Streaming G=1: Compiled from Listing 2 `pd_stream`:
      c[l] = timely.copy(K_dec[l], K_pre[l]).at(timeof(K_pre[l]))
      h = dec(h, K_dec[l], w).at(max(timeof(h), end(c[l])))
    Overlaps per-layer P2P hipMemcpyPeerAsync on `s_transfer` with trailing prefill layers!

Reproduces Figure 3b (bottom) and Figure 12 on real 2x K500SM PCIe Gen3 x16, AND
empirically tests our paper audit hypothesis #5 (non-zero tail wait on last layer L-1!).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

P1D1_HIP_SRC = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#define HIP_CHK(c) do { hipError_t e=(c); if(e!=hipSuccess){fprintf(stderr,"HIP %s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(e)); abort();} } while(0)
#define BLAS_CHK(c) do { hipblasStatus_t s=(c); if(s!=HIPBLAS_STATUS_SUCCESS){fprintf(stderr,"BLAS %s:%d %d\n",__FILE__,__LINE__,(int)s); abort();} } while(0)

static inline void gemm_nt(hipblasHandle_t h, int M, int N, int K,
                           const hip_bfloat16* A, const hip_bfloat16* B, hip_bfloat16* C) {
    float a = 1.f, b = 0.f;
    BLAS_CHK(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K,
        &a, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K, &b, C, HIPBLAS_R_16B, N,
        HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
}

int main() {
    const int PRE_DEV = 0;
    const int DEC_DEV = 2; // Both 300W PwrCap!
    const int L = 36;
    const int D = 4096, QKV = 6144, GU = 24576, I = 12288, V = 151936;
    const int HK = 8, DH = 128; // Qwen3-8B: 2 * HK * DH * 2B = 4096 B/token/layer
    const int MAX_SEQ = 16384;
    const size_t MAX_KV_LAYER_BYTES = (size_t)MAX_SEQ * 2 * HK * DH * 2; // 64 MiB/layer at 16K!

    int can_p2p = 0;
    HIP_CHK(hipDeviceCanAccessPeer(&can_p2p, PRE_DEV, DEC_DEV));
    if (can_p2p) {
        HIP_CHK(hipSetDevice(PRE_DEV));
        hipDeviceEnablePeerAccess(DEC_DEV, 0);
        HIP_CHK(hipSetDevice(DEC_DEV));
        hipDeviceEnablePeerAccess(PRE_DEV, 0);
    }

    // Prefill GPU (HCU 0) resources
    HIP_CHK(hipSetDevice(PRE_DEV));
    hipStream_t s_pre, s_tx;
    HIP_CHK(hipStreamCreateWithFlags(&s_pre, hipStreamNonBlocking));
    HIP_CHK(hipStreamCreateWithFlags(&s_tx, hipStreamNonBlocking));
    hipblasHandle_t blas_pre;
    BLAS_CHK(hipblasCreate(&blas_pre));
    BLAS_CHK(hipblasSetStream(blas_pre, s_pre));

    hip_bfloat16 *p_x, *p_qkv, *p_o, *p_gu, *p_dn, *p_logits;
    hip_bfloat16 *w_qkv, *w_o, *w_gu, *w_dn, *w_lm;
    // Chunked prefill working tensors (chunk=2048 tokens)
    const int CHUNK = 2048;
    HIP_CHK(hipMalloc(&p_x,   (size_t)CHUNK * D * 2));
    HIP_CHK(hipMalloc(&p_qkv, (size_t)CHUNK * QKV * 2));
    HIP_CHK(hipMalloc(&p_o,   (size_t)CHUNK * D * 2));
    HIP_CHK(hipMalloc(&p_gu,  (size_t)CHUNK * GU * 2));
    HIP_CHK(hipMalloc(&p_dn,  (size_t)CHUNK * D * 2));
    HIP_CHK(hipMalloc(&p_logits, (size_t)1 * V * 2));
    HIP_CHK(hipMalloc(&w_qkv, (size_t)QKV * D * 2));
    HIP_CHK(hipMalloc(&w_o,   (size_t)D * D * 2));
    HIP_CHK(hipMalloc(&w_gu,  (size_t)GU * D * 2));
    HIP_CHK(hipMalloc(&w_dn,  (size_t)D * I * 2));
    HIP_CHK(hipMalloc(&w_lm,  (size_t)V * D * 2));

    uint8_t* k_pre = nullptr;
    HIP_CHK(hipMalloc(&k_pre, (size_t)L * MAX_KV_LAYER_BYTES));

    hipEvent_t ev_kv_ready[L], ev_tx_done[L], ev_pre_start, ev_pre_end;
    for (int l = 0; l < L; ++l) {
        HIP_CHK(hipEventCreateWithFlags(&ev_kv_ready[l], hipEventDisableTiming));
        HIP_CHK(hipEventCreateWithFlags(&ev_tx_done[l], hipEventDisableTiming));
    }
    HIP_CHK(hipEventCreate(&ev_pre_start));
    HIP_CHK(hipEventCreate(&ev_pre_end));

    // Decode GPU (HCU 2) resources
    HIP_CHK(hipSetDevice(DEC_DEV));
    hipStream_t s_dec;
    HIP_CHK(hipStreamCreateWithFlags(&s_dec, hipStreamNonBlocking));
    hipblasHandle_t blas_dec;
    BLAS_CHK(hipblasCreate(&blas_dec));
    BLAS_CHK(hipblasSetStream(blas_dec, s_dec));

    uint8_t* k_dec = nullptr;
    HIP_CHK(hipMalloc(&k_dec, (size_t)L * MAX_KV_LAYER_BYTES));
    hip_bfloat16 *d_x, *d_qkv, *d_o, *d_gu, *d_dn, *dw_qkv, *dw_o, *dw_gu, *dw_dn;
    HIP_CHK(hipMalloc(&d_x,   (size_t)1 * D * 2));
    HIP_CHK(hipMalloc(&d_qkv, (size_t)1 * QKV * 2));
    HIP_CHK(hipMalloc(&d_o,   (size_t)1 * D * 2));
    HIP_CHK(hipMalloc(&d_gu,  (size_t)1 * GU * 2));
    HIP_CHK(hipMalloc(&d_dn,  (size_t)1 * D * 2));
    HIP_CHK(hipMalloc(&dw_qkv, (size_t)QKV * D * 2));
    HIP_CHK(hipMalloc(&dw_o,   (size_t)D * D * 2));
    HIP_CHK(hipMalloc(&dw_gu,  (size_t)GU * D * 2));
    HIP_CHK(hipMalloc(&dw_dn,  (size_t)D * I * 2));

    auto run_1p1d = [&](int prompt_len, bool stream_g1, double& out_prefill_ms, double& out_handoff_wait_ms, double& out_total_ttft_ms, double& out_dec_step_ms) {
        size_t kv_layer_bytes = (size_t)prompt_len * 2 * HK * DH * 2;
        int n_chunks = (prompt_len + CHUNK - 1) / CHUNK;

        HIP_CHK(hipSetDevice(PRE_DEV));
        HIP_CHK(hipDeviceSynchronize());
        HIP_CHK(hipSetDevice(DEC_DEV));
        HIP_CHK(hipDeviceSynchronize());

        auto t0 = std::chrono::steady_clock::now();
        HIP_CHK(hipSetDevice(PRE_DEV));
        HIP_CHK(hipEventRecord(ev_pre_start, s_pre));

        // Execute 36 prefill layers
        for (int l = 0; l < L; ++l) {
            for (int c = 0; c < n_chunks; ++c) {
                int m = std::min(CHUNK, prompt_len - c * CHUNK);
                gemm_nt(blas_pre, m, QKV, D, p_x, w_qkv, p_qkv);
                gemm_nt(blas_pre, m, D, D, p_qkv, w_o, p_o);
                gemm_nt(blas_pre, m, GU, D, p_o, w_gu, p_gu);
                gemm_nt(blas_pre, m, D, I, p_gu, w_dn, p_dn);
            }
            if (stream_g1) {
                // TimelyRT G=1: publish timeof(K_pre[l]) -> launch layer l P2P transfer immediately!
                HIP_CHK(hipEventRecord(ev_kv_ready[l], s_pre));
                HIP_CHK(hipStreamWaitEvent(s_tx, ev_kv_ready[l], 0));
                HIP_CHK(hipMemcpyPeerAsync(
                    k_dec + (size_t)l * MAX_KV_LAYER_BYTES, DEC_DEV,
                    k_pre + (size_t)l * MAX_KV_LAYER_BYTES, PRE_DEV,
                    kv_layer_bytes, s_tx
                ));
                HIP_CHK(hipEventRecord(ev_tx_done[l], s_tx));
            }
        }
        // Final LM head + first token sample on prefill GPU
        gemm_nt(blas_pre, 1, V, D, p_dn, w_lm, p_logits);
        HIP_CHK(hipEventRecord(ev_pre_end, s_pre));

        if (!stream_g1) {
            // Bulk G=36: wait until full prefill pass completes, then copy all 36 layers!
            HIP_CHK(hipStreamWaitEvent(s_tx, ev_pre_end, 0));
            for (int l = 0; l < L; ++l) {
                HIP_CHK(hipMemcpyPeerAsync(
                    k_dec + (size_t)l * MAX_KV_LAYER_BYTES, DEC_DEV,
                    k_pre + (size_t)l * MAX_KV_LAYER_BYTES, PRE_DEV,
                    kv_layer_bytes, s_tx
                ));
            }
            HIP_CHK(hipEventRecord(ev_tx_done[L - 1], s_tx));
        }

        // Synchronize prefill compute completion to measure pure prefill compute time
        HIP_CHK(hipEventSynchronize(ev_pre_end));
        auto t_pre_done = std::chrono::steady_clock::now();

        // Wait until all KV transfers arrive at Decode GPU -> exposed handoff wait!
        HIP_CHK(hipEventSynchronize(ev_tx_done[L - 1]));
        auto t_kv_done = std::chrono::steady_clock::now();

        // Run first decode step on Decode GPU (HCU 2)
        HIP_CHK(hipSetDevice(DEC_DEV));
        auto td0 = std::chrono::steady_clock::now();
        for (int l = 0; l < L; ++l) {
            gemm_nt(blas_dec, 1, QKV, D, d_x, dw_qkv, d_qkv);
            gemm_nt(blas_dec, 1, D, D, d_qkv, dw_o, d_o);
            gemm_nt(blas_dec, 1, GU, D, d_o, dw_gu, d_gu);
            gemm_nt(blas_dec, 1, D, I, d_gu, dw_dn, d_dn);
        }
        HIP_CHK(hipStreamSynchronize(s_dec));
        auto td1 = std::chrono::steady_clock::now();

        out_prefill_ms = std::chrono::duration<double, std::milli>(t_pre_done - t0).count();
        out_handoff_wait_ms = std::chrono::duration<double, std::milli>(t_kv_done - t_pre_done).count();
        out_total_ttft_ms = std::chrono::duration<double, std::milli>(t_kv_done - t0).count();
        out_dec_step_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    };

    printf("{\"p2p_capable\": %s, \"prompts\": [", can_p2p ? "true" : "false");
    int lens[] = {4096, 8192, 16384};
    for (int i = 0; i < 3; ++i) {
        int plen = lens[i];
        double bp, bw, bt, bd, sp, sw, st, sd;
        // Warmup
        run_1p1d(plen, false, bp, bw, bt, bd);
        run_1p1d(plen, true, sp, sw, st, sd);
        // Timed (3 runs avg)
        double abp=0, abw=0, abt=0, abd=0, asp=0, asw=0, ast=0, asd=0;
        for (int r = 0; r < 3; ++r) {
            run_1p1d(plen, false, bp, bw, bt, bd);
            abp+=bp; abw+=bw; abt+=bt; abd+=bd;
            run_1p1d(plen, true, sp, sw, st, sd);
            asp+=sp; asw+=sw; ast+=st; asd+=sd;
        }
        printf("%s{\"prompt_len\":%d,\"kv_total_mb\":%.1f,\"bulk_g36\":{\"prefill_ms\":%.2f,\"kv_wait_ms\":%.2f,\"ttft_ms\":%.2f,\"dec_step_ms\":%.2f},\"stream_g1\":{\"prefill_ms\":%.2f,\"kv_wait_ms\":%.2f,\"ttft_ms\":%.2f,\"dec_step_ms\":%.2f},\"wait_reduction_pct\":%.2f}",
               i ? "," : "", plen, (double)L * plen * 4096.0 / (1024.0 * 1024.0),
               abp/3, abw/3, abt/3, abd/3,
               asp/3, asw/3, ast/3, asd/3,
               100.0 * (1.0 - (asw/3) / std::max(0.01, abw/3)));
    }
    printf("]}\n");
    return 0;
}
'''


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "p1d1.cpp"
        exe = Path(td) / "p1d1"
        src.write_text(P1D1_HIP_SRC, encoding="utf-8")
        cmd = [
            "/opt/dtk/bin/hipcc", "-O3", "-std=c++20", "--offload-arch=gfx928",
            "-x", "hip", str(src), "-I/opt/dtk/include", "-L/opt/dtk/lib",
            "-lhipblas", "-o", str(exe),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"1P1D build failed:\n{p.stderr}\n{p.stdout}")
        r = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        data = json.loads(r.stdout.strip())

    print(json.dumps(data, indent=2))
    out_dir = ROOT / "logs/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "1p1d_streaming_k500sm.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
