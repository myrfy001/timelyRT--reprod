#!/usr/bin/env python3
"""K500SM_AI Hardware Calibration Microbenchmark Suite.

Measures real Hygon DCU K500SM_AI (gfx928, 120 CUs, 64 GiB HBM2e, PCIe Gen3 x16):
  1. BF16 GEMM TFLOPS & wave-boundary throughput cliffs (M aligned vs unaligned to tile_m=128)
  2. HBM2e copy bandwidth (GB/s)
  3. 2-DCU PCIe P2P hipMemcpyPeerAsync bandwidth & latency (HCU 0 <-> HCU 2)
  4. Native HIP C++ kernel vs Python @triton.jit launch latency (µs)
  5. hipExtStreamCreateWithCUMask empirical CU partitioning behavior on K500SM!
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch


def bench_gemm_and_waves(device: str = "cuda:0") -> dict:
    K, N = 4096, 12288  # Qwen3-8B FFN shape
    w = torch.randn((K, N), dtype=torch.bfloat16, device=device)
    results = {}
    for M in (1, 16, 32, 64, 120, 128, 130, 256, 260, 512, 520, 1024, 1030, 2048):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        for _ in range(5):
            _ = x @ w
        torch.cuda.synchronize(device)
        iters = 40 if M <= 520 else 20
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            _ = x @ w
        ev1.record()
        torch.cuda.synchronize(device)
        ms = ev0.elapsed_time(ev1) / iters
        tflops = (2.0 * M * N * K) / (ms * 1e-3) / 1e12
        results[str(M)] = {"ms": round(ms, 4), "tflops": round(tflops, 2)}
    return results


def bench_hbm_bw(device: str = "cuda:0") -> dict:
    # 512 MiB copy (read + write = 1024 MiB)
    nbytes = 512 * 1024 * 1024
    a = torch.empty(nbytes // 2, dtype=torch.bfloat16, device=device)
    b = torch.empty_like(a)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize(device)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters = 30
    ev0.record()
    for _ in range(iters):
        b.copy_(a)
    ev1.record()
    torch.cuda.synchronize(device)
    ms = ev0.elapsed_time(ev1) / iters
    gbps = (2.0 * nbytes) / (ms * 1e-3) / 1e9
    return {"ms": round(ms, 4), "gbps": round(gbps, 2)}


def bench_pcie_p2p(src_id: int = 0, dst_id: int = 2) -> dict:
    if torch.cuda.device_count() <= max(src_id, dst_id):
        return {"skipped": True}
    out = {}
    for size_mb in (0.0625, 1.0, 16.0, 64.0, 256.0):  # 64 KiB .. 256 MiB
        nelem = int(size_mb * 1024 * 1024 // 2)
        src = torch.empty(nelem, dtype=torch.bfloat16, device=f"cuda:{src_id}")
        dst = torch.empty(nelem, dtype=torch.bfloat16, device=f"cuda:{dst_id}")
        for _ in range(3):
            dst.copy_(src)
        torch.cuda.synchronize(dst_id)
        iters = 30 if size_mb <= 16.0 else 10
        t0 = time.perf_counter()
        for _ in range(iters):
            dst.copy_(src)
        torch.cuda.synchronize(dst_id)
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        gbps = (nelem * 2) / (ms * 1e-3) / 1e9
        out[f"{size_mb}MB"] = {"ms": round(ms, 4), "gbps": round(gbps, 2)}
    return out


def bench_cu_mask_and_launch() -> dict:
    """Compile and run a tiny HIP microbenchmark testing hipExtStreamCreateWithCUMask & HIP launch latency."""
    hip_code = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <vector>
#include <chrono>

__global__ void empty_k() {}

static hipStream_t make_cu_stream(int cu_count, int offset) {
    hipStream_t s = nullptr;
    uint32_t mask[4] = {0, 0, 0, 0};
    for (int i = 0; i < cu_count; ++i) {
        int c = (offset + i) % 120;
        mask[c / 32] |= (1u << (c % 32));
    }
    hipError_t e = hipExtStreamCreateWithCUMask(&s, 4, mask);
    if (e != hipSuccess) return nullptr;
    return s;
}

int main() {
    hipSetDevice(0);
    // 1. Measure raw HIP kernel launch latency
    hipStream_t s_full;
    hipStreamCreateWithFlags(&s_full, hipStreamNonBlocking);
    for (int i = 0; i < 100; ++i) hipLaunchKernelGGL(empty_k, dim3(1), dim3(64), 0, s_full);
    hipStreamSynchronize(s_full);
    auto t0 = std::chrono::steady_clock::now();
    const int N = 2000;
    for (int i = 0; i < N; ++i) hipLaunchKernelGGL(empty_k, dim3(1), dim3(64), 0, s_full);
    hipStreamSynchronize(s_full);
    auto t1 = std::chrono::steady_clock::now();
    double launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N;

    // 2. Test hipExtStreamCreateWithCUMask on GEMM scaling (120 CUs vs 104 CUs vs 60 CUs)
    int M = 1024, K = 4096, NN = 4096;
    hip_bfloat16 *A, *B, *C;
    hipMalloc(&A, (size_t)M*K*2);
    hipMalloc(&B, (size_t)NN*K*2);
    hipMalloc(&C, (size_t)M*NN*2);
    hipblasHandle_t blas;
    hipblasCreate(&blas);
    float alpha = 1.f, beta = 0.f;

    auto time_gemm = [&](hipStream_t s) -> double {
        if (!s) return -1.0;
        hipblasSetStream(blas, s);
        for (int i = 0; i < 3; ++i)
            hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, NN, M, K, &alpha, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K, &beta, C, HIPBLAS_R_16B, NN, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT);
        hipStreamSynchronize(s);
        hipEvent_t e0, e1;
        hipEventCreate(&e0); hipEventCreate(&e1);
        hipEventRecord(e0, s);
        for (int i = 0; i < 20; ++i)
            hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, NN, M, K, &alpha, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K, &beta, C, HIPBLAS_R_16B, NN, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT);
        hipEventRecord(e1, s);
        hipEventSynchronize(e1);
        float ms = 0.f;
        hipEventElapsedTime(&ms, e0, e1);
        hipEventDestroy(e0); hipEventDestroy(e1);
        return ms / 20.0;
    };

    hipStream_t s104 = make_cu_stream(104, 0);
    hipStream_t s60  = make_cu_stream(60, 0);
    double ms120 = time_gemm(s_full);
    double ms104 = time_gemm(s104);
    double ms60  = time_gemm(s60);

    printf("{\"hip_launch_us\": %.3f, \"cu_mask_ok\": %s, \"gemm_120cu_ms\": %.4f, \"gemm_104cu_ms\": %.4f, \"gemm_60cu_ms\": %.4f}\n",
           launch_us, (s104 && s60) ? "true" : "false", ms120, ms104, ms60);
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "cu_bench.cpp"
        exe = Path(td) / "cu_bench"
        src.write_text(hip_code)
        cmd = [
            "/opt/dtk/bin/hipcc", "-O3", "--offload-arch=gfx928",
            "-x", "hip", str(src), "-lhipblas", "-o", str(exe)
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            return {"error": p.stderr}
        r = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        return json.loads(r.stdout.strip())


def bench_triton_launch(device: str = "cuda:0") -> dict:
    import triton
    import triton.language as tl

    @triton.jit
    def _empty_triton(ptr):
        pass

    x = torch.empty(1, device=device)
    for _ in range(10):
        _empty_triton[(1,)](x)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    iters = 500
    for _ in range(iters):
        _empty_triton[(1,)](x)
    torch.cuda.synchronize(device)
    us = (time.perf_counter() - t0) * 1e6 / iters
    return {"triton_py_launch_us": round(us, 3)}


def main() -> None:
    p = torch.cuda.get_device_properties(0)
    report = {
        "device": p.name,
        "arch": getattr(p, "gcnArchName", "gfx928"),
        "cus": p.multi_processor_count,
        "vram_gib": round(p.total_memory / 1024**3, 2),
        "wavefront": p.warp_size,
        "gemm_bf16_4096x12288": bench_gemm_and_waves("cuda:0"),
        "hbm_copy_bw": bench_hbm_bw("cuda:0"),
        "pcie_p2p_0_to_2": bench_pcie_p2p(0, 2),
        "hip_cu_mask_and_launch": bench_cu_mask_and_launch(),
        "triton_launch": bench_triton_launch("cuda:0"),
    }
    print(json.dumps(report, indent=2))
    out_dir = Path("logs/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "k500sm_calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
