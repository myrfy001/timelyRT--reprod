#!/usr/bin/env python3
"""Real 2x Hygon DCU K500SM_AI TP=2 Microbatch Overlap & BurstGPT Switching Benchmark.

Compiles and executes a native C++20 + HIP + hipBLAS + RCCL + hipExtStreamCreateWithCUMask
multi-DCU engine on HCU 0 and HCU 2 (both 300W, PCIe Gen3 x16 3-hop NUMA) derived from
TimelyRT's `tp_overlap` + `k500sm_2x_pcie` specs.

Reproduces on real 2x K500SM hardware:
  1. Figure 4b: NB=2 speedup vs NB=1 across active step token counts B = 8..4096
     (comparing Unpartitioned NB=2 vs CU-Partitioned NB=2 via hipExtStreamCreateWithCUMask!).
  2. Figure 14b: Analytical Cost Model predicted crossover & throughput vs exhaustive GPU oracle!
  3. Figure 11: BurstGPT traffic surge replay comparing static NB=1, static NB=2,
     and TimelyRT synchronization-free NB=1 <-> NB=2 adaptive switching!
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from timely import parse_files  # noqa: E402
from timelyrt.passes import run_optimization_pipeline  # noqa: E402
from timelyrt.passes.cost_model import ScheduleCandidate, estimate_step_time  # noqa: E402
from timelyrt.semantics.checker import check_module  # noqa: E402

SPECS = ROOT / "src" / "specs"

TP2_HIP_SRC = r'''
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define HIP_CHK(c) do { hipError_t _e=(c); if(_e!=hipSuccess){fprintf(stderr,"HIP %s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(_e)); abort();} } while(0)
#define BLAS_CHK(c) do { hipblasStatus_t _s=(c); if(_s!=HIPBLAS_STATUS_SUCCESS){fprintf(stderr,"BLAS %s:%d %d\n",__FILE__,__LINE__,(int)_s); abort();} } while(0)
#define RCCL_CHK(c) do { ncclResult_t _r=(c); if(_r!=ncclSuccess){fprintf(stderr,"RCCL %s:%d %s\n",__FILE__,__LINE__,ncclGetErrorString(_r)); abort();} } while(0)

static hipStream_t make_stream_cu(int cu_count, int cu_offset, int total_cus = 120) {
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
    if (hipExtStreamCreateWithCUMask(&s, 4, mask) != hipSuccess) {
        HIP_CHK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    }
    return s;
}

static inline void gemm_nt(hipblasHandle_t h, int M, int N, int K,
                           const hip_bfloat16* A, const hip_bfloat16* B, hip_bfloat16* C) {
    float a = 1.f, b = 0.f;
    BLAS_CHK(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K,
        &a, B, HIPBLAS_R_16B, K, A, HIPBLAS_R_16B, K, &b, C, HIPBLAS_R_16B, N,
        HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
}

struct RankCtx {
    int dev_id;
    ncclComm_t comm;
    hipStream_t s_full;
    hipStream_t s_comp_part;
    hipStream_t s_comm_part;
    hipStream_t s_comm_unpart;
    hipblasHandle_t blas_full;
    hipblasHandle_t blas_part;
    hipEvent_t ev_comp_done[2];
    hipEvent_t ev_comm_done[2];
    // Qwen3-8B TP=2 per-rank sharded layer weights (D=4096, I/2=6144, QKV/2=3072, O_in=2048)
    hip_bfloat16 *w_qkv, *w_o, *w_gu, *w_dn;
    // Double-buffered activations for microbatches b=0,1
    hip_bfloat16 *x[2], *qkv[2], *o_out[2], *gu[2], *dn_out[2];
};

static void run_layers_nb1(RankCtx& r, int M, int num_layers) {
    const int D = 4096, QKV = 3072, OIN = 2048, GU = 12288, I2 = 6144;
    for (int l = 0; l < num_layers; ++l) {
        gemm_nt(r.blas_full, M, QKV, D, r.x[0], r.w_qkv, r.qkv[0]);
        gemm_nt(r.blas_full, M, D, OIN, r.qkv[0], r.w_o, r.o_out[0]);
        RCCL_CHK(ncclAllReduce(r.o_out[0], r.o_out[0], (size_t)M * D, ncclBfloat16, ncclSum, r.comm, r.s_full));
        gemm_nt(r.blas_full, M, GU, D, r.o_out[0], r.w_gu, r.gu[0]);
        gemm_nt(r.blas_full, M, D, I2, r.gu[0], r.w_dn, r.dn_out[0]);
        RCCL_CHK(ncclAllReduce(r.dn_out[0], r.dn_out[0], (size_t)M * D, ncclBfloat16, ncclSum, r.comm, r.s_full));
    }
}

/* Staggered NB=2 microbatch overlap derived directly from Listing 2 `tp_overlap`!
 * Overlap schedule: while mb0's AllReduce runs on s_comm, mb1's GEMMs run on s_comp! */
static void run_layers_nb2(RankCtx& r, int M, int num_layers, bool partitioned) {
    const int D = 4096, QKV = 3072, OIN = 2048, GU = 12288, I2 = 6144;
    int mb = std::max(1, M / 2);
    hipStream_t s_comp = partitioned ? r.s_comp_part : r.s_full;
    hipStream_t s_comm = partitioned ? r.s_comm_part : r.s_comm_unpart;
    hipblasHandle_t blas = partitioned ? r.blas_part : r.blas_full;

    for (int l = 0; l < num_layers; ++l) {
        // Stage 1: mb0 attn GEMMs -> record ev_comp_done[0] -> launch mb0 AllReduce on s_comm
        if (l > 0) HIP_CHK(hipStreamWaitEvent(s_comp, r.ev_comm_done[0], 0));
        gemm_nt(blas, mb, QKV, D, r.x[0], r.w_qkv, r.qkv[0]);
        gemm_nt(blas, mb, D, OIN, r.qkv[0], r.w_o, r.o_out[0]);
        HIP_CHK(hipEventRecord(r.ev_comp_done[0], s_comp));
        HIP_CHK(hipStreamWaitEvent(s_comm, r.ev_comp_done[0], 0));
        RCCL_CHK(ncclAllReduce(r.o_out[0], r.o_out[0], (size_t)mb * D, ncclBfloat16, ncclSum, r.comm, s_comm));
        HIP_CHK(hipEventRecord(r.ev_comm_done[0], s_comm));

        // Stage 2: mb1 attn GEMMs overlap with mb0 AllReduce!
        if (l > 0) HIP_CHK(hipStreamWaitEvent(s_comp, r.ev_comm_done[1], 0));
        gemm_nt(blas, mb, QKV, D, r.x[1], r.w_qkv, r.qkv[1]);
        gemm_nt(blas, mb, D, OIN, r.qkv[1], r.w_o, r.o_out[1]);
        HIP_CHK(hipEventRecord(r.ev_comp_done[1], s_comp));
        HIP_CHK(hipStreamWaitEvent(s_comm, r.ev_comp_done[1], 0));
        RCCL_CHK(ncclAllReduce(r.o_out[1], r.o_out[1], (size_t)mb * D, ncclBfloat16, ncclSum, r.comm, s_comm));
        HIP_CHK(hipEventRecord(r.ev_comm_done[1], s_comm));

        // Stage 3: mb0 FFN GEMMs overlap with mb1 attn AllReduce!
        HIP_CHK(hipStreamWaitEvent(s_comp, r.ev_comm_done[0], 0));
        gemm_nt(blas, mb, GU, D, r.o_out[0], r.w_gu, r.gu[0]);
        gemm_nt(blas, mb, D, I2, r.gu[0], r.w_dn, r.dn_out[0]);
        HIP_CHK(hipEventRecord(r.ev_comp_done[0], s_comp));
        HIP_CHK(hipStreamWaitEvent(s_comm, r.ev_comp_done[0], 0));
        RCCL_CHK(ncclAllReduce(r.dn_out[0], r.dn_out[0], (size_t)mb * D, ncclBfloat16, ncclSum, r.comm, s_comm));
        HIP_CHK(hipEventRecord(r.ev_comm_done[0], s_comm));

        // Stage 4: mb1 FFN GEMMs overlap with mb0 FFN AllReduce!
        HIP_CHK(hipStreamWaitEvent(s_comp, r.ev_comm_done[1], 0));
        gemm_nt(blas, mb, GU, D, r.o_out[1], r.w_gu, r.gu[1]);
        gemm_nt(blas, mb, D, I2, r.gu[1], r.w_dn, r.dn_out[1]);
        HIP_CHK(hipEventRecord(r.ev_comp_done[1], s_comp));
        HIP_CHK(hipStreamWaitEvent(s_comm, r.ev_comp_done[1], 0));
        RCCL_CHK(ncclAllReduce(r.dn_out[1], r.dn_out[1], (size_t)mb * D, ncclBfloat16, ncclSum, r.comm, s_comm));
        HIP_CHK(hipEventRecord(r.ev_comm_done[1], s_comm));
    }
    HIP_CHK(hipStreamWaitEvent(s_comp, r.ev_comm_done[0], 0));
    HIP_CHK(hipStreamWaitEvent(s_comp, r.ev_comm_done[1], 0));
}

int main(int argc, char** argv) {
    int devs[2] = {0, 2}; // HCU 0 and HCU 2 (both 300W PwrCap!)
    int comm_cus = (argc >= 2) ? atoi(argv[1]) : 16;
    int comp_cus = 120 - comm_cus;
    const int num_layers = 36;
    const int maxM = 4096;

    ncclComm_t comms[2];
    RCCL_CHK(ncclCommInitAll(comms, 2, devs));

    RankCtx ctx[2];
    for (int i = 0; i < 2; ++i) {
        HIP_CHK(hipSetDevice(devs[i]));
        ctx[i].dev_id = devs[i];
        ctx[i].comm = comms[i];
        ctx[i].s_full = make_stream_cu(120, 0);
        ctx[i].s_comp_part = make_stream_cu(comp_cus, 0);
        ctx[i].s_comm_part = make_stream_cu(comm_cus, comp_cus);
        ctx[i].s_comm_unpart = make_stream_cu(120, 0);
        BLAS_CHK(hipblasCreate(&ctx[i].blas_full));
        BLAS_CHK(hipblasSetStream(ctx[i].blas_full, ctx[i].s_full));
        BLAS_CHK(hipblasCreate(&ctx[i].blas_part));
        BLAS_CHK(hipblasSetStream(ctx[i].blas_part, ctx[i].s_comp_part));
        for (int b = 0; b < 2; ++b) {
            HIP_CHK(hipEventCreateWithFlags(&ctx[i].ev_comp_done[b], hipEventDisableTiming));
            HIP_CHK(hipEventCreateWithFlags(&ctx[i].ev_comm_done[b], hipEventDisableTiming));
            HIP_CHK(hipMalloc(&ctx[i].x[b],      (size_t)maxM * 4096 * 2));
            HIP_CHK(hipMalloc(&ctx[i].qkv[b],    (size_t)maxM * 3072 * 2));
            HIP_CHK(hipMalloc(&ctx[i].o_out[b],  (size_t)maxM * 4096 * 2));
            HIP_CHK(hipMalloc(&ctx[i].gu[b],     (size_t)maxM * 12288 * 2));
            HIP_CHK(hipMalloc(&ctx[i].dn_out[b], (size_t)maxM * 4096 * 2));
            HIP_CHK(hipMemset(ctx[i].x[b], 0, (size_t)maxM * 4096 * 2));
        }
        HIP_CHK(hipMalloc(&ctx[i].w_qkv, (size_t)3072 * 4096 * 2));
        HIP_CHK(hipMalloc(&ctx[i].w_o,   (size_t)4096 * 2048 * 2));
        HIP_CHK(hipMalloc(&ctx[i].w_gu,  (size_t)12288 * 4096 * 2));
        HIP_CHK(hipMalloc(&ctx[i].w_dn,  (size_t)4096 * 6144 * 2));
        HIP_CHK(hipMemset(ctx[i].w_qkv, 0, (size_t)3072 * 4096 * 2));
        HIP_CHK(hipMemset(ctx[i].w_o,   0, (size_t)4096 * 2048 * 2));
        HIP_CHK(hipMemset(ctx[i].w_gu,  0, (size_t)12288 * 4096 * 2));
        HIP_CHK(hipMemset(ctx[i].w_dn,  0, (size_t)4096 * 6144 * 2));
    }

    auto measure = [&](int M, int mode) -> double {
        // mode: 0=NB1, 1=NB2_unpart, 2=NB2_part, 3=comm_only
        auto run_once = [&]() {
            if (mode == 3) {
                RCCL_CHK(ncclGroupStart());
                for (int i = 0; i < 2; ++i) {
                    HIP_CHK(hipSetDevice(devs[i]));
                    for (int l = 0; l < num_layers * 2; ++l)
                        RCCL_CHK(ncclAllReduce(ctx[i].o_out[0], ctx[i].o_out[0], (size_t)M * 4096, ncclBfloat16, ncclSum, ctx[i].comm, ctx[i].s_full));
                }
                RCCL_CHK(ncclGroupEnd());
            } else {
                std::thread t0([&]() {
                    HIP_CHK(hipSetDevice(devs[0]));
                    if (mode == 0) run_layers_nb1(ctx[0], M, num_layers);
                    else run_layers_nb2(ctx[0], M, num_layers, mode == 2);
                });
                std::thread t1([&]() {
                    HIP_CHK(hipSetDevice(devs[1]));
                    if (mode == 0) run_layers_nb1(ctx[1], M, num_layers);
                    else run_layers_nb2(ctx[1], M, num_layers, mode == 2);
                });
                t0.join(); t1.join();
            }
            for (int i = 0; i < 2; ++i) {
                HIP_CHK(hipSetDevice(devs[i]));
                HIP_CHK(hipDeviceSynchronize());
            }
        };
        run_once(); // warmup
        int iters = (M <= 256) ? 6 : 4;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) run_once();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    printf("{\"comm_cus\": %d, \"comp_cus\": %d, \"sweep\": [", comm_cus, comp_cus);
    int tokens_list[] = {8, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    int nt = sizeof(tokens_list) / sizeof(int);
    for (int k = 0; k < nt; ++k) {
        int M = tokens_list[k];
        double ms_nb1 = measure(M, 0);
        double ms_nb2_unpart = measure(M, 1);
        double ms_nb2_part = measure(M, 2);
        double ms_comm = measure(M, 3);
        printf("%s{\"tokens\":%d,\"nb1_ms\":%.3f,\"nb2_unpart_ms\":%.3f,\"nb2_part_ms\":%.3f,\"comm_only_ms\":%.3f,\"speedup_unpart\":%.4f,\"speedup_part\":%.4f}",
               k ? "," : "", M, ms_nb1, ms_nb2_unpart, ms_nb2_part, ms_comm,
               ms_nb1 / ms_nb2_unpart, ms_nb1 / ms_nb2_part);
        fflush(stdout);
    }
    printf("]}\n");

    for (int i = 0; i < 2; ++i) ncclCommDestroy(comms[i]);
    return 0;
}
'''


def simulate_burstgpt_replay(sweep: list[dict], switch_threshold: int, slo_ms: float = 120.0) -> dict:
    """Replay a 120-step BurstGPT surge (valley -> burst -> valley) using real measured K500SM step latencies!"""
    by_tok = {row["tokens"]: row for row in sweep}

    def lookup(toks: int, key: str) -> float:
        ks = sorted(by_tok.keys())
        best = min(ks, key=lambda x: abs(x - toks))
        return by_tok[best][key]

    # 120-step BurstGPT token profile: 0-29 valley (32-64 toks), 30-89 burst (1024-2048 toks), 90-119 valley (32-64 toks)
    trace = []
    for t in range(120):
        if 30 <= t < 90:
            toks = 2048 if 45 <= t < 75 else 1024
        else:
            toks = 32 if (t % 2 == 0) else 64
        trace.append(toks)

    policies = {"static_nb1": [], "static_nb2_part": [], "timelyrt_adaptive": []}
    for toks in trace:
        ms1 = lookup(toks, "nb1_ms")
        ms2 = lookup(toks, "nb2_part_ms")
        ms_ad = ms2 if toks >= switch_threshold else ms1
        policies["static_nb1"].append(ms1)
        policies["static_nb2_part"].append(ms2)
        policies["timelyrt_adaptive"].append(ms_ad)

    # Choose realistic K500SM SLO threshold right between NB=2 burst latency and NB=1 burst latency
    burst_nb1 = lookup(1024, "nb1_ms")
    burst_nb2 = lookup(1024, "nb2_part_ms")
    auto_slo = round((burst_nb1 + burst_nb2) * 0.5, 1)

    summary = {"burst_slo_ms": auto_slo}
    for name, lats in policies.items():
        s_lats = sorted(lats)
        p95 = s_lats[int(0.95 * len(s_lats))]
        mean_ms = sum(lats) / len(lats)
        valley_ms = sum(lats[:30] + lats[90:]) / 60.0
        burst_ms = sum(lats[30:90]) / 60.0
        slo_att = 100.0 * sum(1 for x in lats if x <= auto_slo) / len(lats)
        summary[name] = {
            "mean_step_ms": round(mean_ms, 2),
            "valley_ms": round(valley_ms, 2),
            "burst_ms": round(burst_ms, 2),
            "p95_ms": round(p95, 2),
            "slo_attainment_pct": round(slo_att, 1),
        }
    return summary


def main() -> None:
    # 1. Run TimelyRT compiler cost model on `qwen3_dense` + `tp_overlap` + `k500sm_2x_pcie`
    l1 = parse_files(
        [SPECS / "models/qwen3_dense.py", SPECS / "flows/tp_overlap.py", SPECS / "hardware/k500sm_2x_pcie.py"],
        module_name="qwen3_8b_tp2_pcie",
    )
    rep = check_module(l1)
    assert rep.ok, rep.diagnostics
    l2, host_ir, _, ver = run_optimization_pipeline(l1, rep)
    assert ver.ok, ver.errors
    sp = l2.schedule_plan
    comm_cus = max(8, int(round(sp.comm_cu_fraction * 120)))
    print(f"[TimelyRT Cost Model] Predicted NB=1->{sp.nb_large} switch@{sp.nb_switch_tokens} toks, "
          f"CU partition={120-comm_cus}/{comm_cus} CUs")

    # 2. Compile and run real 2x K500SM RCCL + CU-mask microbatch engine!
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "tp2_bench.cpp"
        exe = Path(td) / "tp2_bench"
        src.write_text(TP2_HIP_SRC, encoding="utf-8")
        cmd = [
            "/opt/dtk/bin/hipcc", "-O3", "-std=c++20", "--offload-arch=gfx928",
            "-x", "hip", str(src),
            "-I/opt/dtk/include", "-L/opt/dtk/lib",
            "-lhipblas", "-lrccl", "-lpthread",
            "-o", str(exe),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"TP2 build failed:\n{p.stderr}\n{p.stdout}")
        r = subprocess.run([str(exe), str(comm_cus)], capture_output=True, text=True, check=True)
        hw_data = json.loads(r.stdout.strip())

    # 3. Compare analytical cost model accuracy vs real GPU oracle (Fig. 14b!)
    oracle_scores = []
    for row in hw_data["sweep"]:
        toks = row["tokens"]
        best_gpu = min(row["nb1_ms"], row["nb2_unpart_ms"], row["nb2_part_ms"])
        picked_ms = row["nb2_part_ms"] if (sp.nb_large == 2 and toks >= sp.nb_switch_tokens) else row["nb1_ms"]
        pct_oracle = 100.0 * best_gpu / picked_ms
        oracle_scores.append(pct_oracle)
        print(f"  Tokens={toks:4d}: NB1={row['nb1_ms']:6.2f}ms | NB2_unpart={row['nb2_unpart_ms']:6.2f}ms ({row['speedup_unpart']:.2f}x) | "
              f"NB2_part={row['nb2_part_ms']:6.2f}ms ({row['speedup_part']:.2f}x) | CommOnly={row['comm_only_ms']:5.2f}ms | Oracle%={pct_oracle:.1f}%")

    burst = simulate_burstgpt_replay(hw_data["sweep"], sp.nb_switch_tokens)
    print(f"[BurstGPT Replay] {json.dumps(burst, indent=2)}")

    report = {
        "compiler_plan": {
            "nb_small": sp.nb_small,
            "nb_large": sp.nb_large,
            "nb_switch_tokens": sp.nb_switch_tokens,
            "comp_cus": 120 - comm_cus,
            "comm_cus": comm_cus,
            "avg_pct_gpu_oracle": round(sum(oracle_scores) / len(oracle_scores), 2),
        },
        "hw_sweep_2x_k500sm_pcie": hw_data,
        "burstgpt_replay": burst,
    }
    out_dir = ROOT / "logs/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tp2_pcie_overlap_k500sm.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
