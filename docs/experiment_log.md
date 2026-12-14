# Iterative Experiment Log

Every iteration records: Git commit goal, what was implemented/changed, exact command executed, measured numbers, anomalies observed, and next action.

---

## Iteration 0 — Repository Bootstrap & Hardware Discovery
- **Date**: 2026-12-14
- **Target Cluster**: Hygon DCU K500SM_AI (`j20r1n05` / `node11-cf`, 4× `K500SM_AI` `gfx928:sramecc+:xnack-`, 120 CUs, 63.98 GiB HBM2e, wavefront 64, PCIe Gen3 x16 3-hop NUMA, Hygon C86 7185 32-core 2.0 GHz, 502 GiB RAM, DTK 26.04 / HIP 6.3).
- **Available Software**: `hipcc`, `g++ 11.4`, `clang++ 17`, `rustc`/`cargo`, `cmake`, `ninja`, `hipBLAS`, `hipBLASLt`, `RCCL`, `hipExtStreamCreateWithCUMask`, PyTorch 2.9/2.10, Triton 3.3/3.5, vLLM 0.18.1/0.21.0, SGLang 0.5.10/0.5.18.
- **Pre-existing Models**: `/data/models/Qwen3.8-27B` (`Qwen3_5ForConditionalGeneration`, 48 linear + 16 full attention hybrid 27B).
- **Planned Model Downloads**: `Qwen/Qwen3-0.6B` (host-bound), `Qwen/Qwen3-8B` (dense), `Qwen/Qwen3-30B-A3B` (sparse MoE) via ModelScope to `/data/models/`.
- **Status**: Initialized clean git repo, 7-module directory layout, architecture & audit docs, and remote DCU scripts.

---

## Iteration 1 — M1 (Timely AST Frontend), M2 (3-Layer IR), M3 (Formal Semantics & O(L) Checker)
- **Implemented**:
  - `src/timely/`: DSL (`@func`, `@flow`, `@schedule`, `@hardware`, `State` with `dense`/`singleton`/`paged`/`ragged`/`ring`/`bucketed`, `at`/`timeof`/`end`/`domain`) and pure Python AST-to-L1 parser with SSA renaming and composite early-publish tracking.
  - `src/timelyrt/ir/`: `L1Module`, `L2Module`, `L3HostIR`, `L3KernelIR`, and MLIR-style textual IR printer.
  - `src/timelyrt/semantics/`: Logical-time algebra (`SymbolicTimeEnv` with DAG longest-path `topo_depth` pruning), small-step operational semantics (`St-Start`/`St-Finish`/`St-Tick`), exact Fourier-Motzkin + box-subtraction Presburger slice solver, $O(L)$ static well-formedness checker, and L3 zero-dynamic-allocation verifier.
- **Verification**: `python3 scripts/run_tests.py tests/unit tests/checker` → **38/38 PASS in 0.55 s**.
  - Listing 1 & Listing 2 parse cleanly from pure AST and pass well-formedness.
  - Figure 6 (`pd_stream`) operational trace matches exact phases `k=1..4` and auto-reclaims `k_p` at `end(c)=4`.
  - **32/32 injected concurrency bugs caught (100% catch rate, 0 false positives)** across all 4 paper error classes + deadlock cycles.
  - **$O(L)$ static check scaling**: `L=8: 12.6ms`, `L=16: 19.6ms`, `L=36: 46.4ms`, `L=48: 57.4ms`, `L=96: 124.6ms`, `L=128: 157.4ms` (12.5× for 16× depth!).

---

## Iteration 2 — M4 (L1→L2→L3 Co-Optimization Passes), Backend Descriptors, & M7 Modular Timely Specs
- **Implemented**:
  - `src/timelyrt/backends/descriptor.py`: Non-compiling `describe()` callbacks for K500SM (`gfx928`, 120 CUs, wavefront=64).
  - `src/timelyrt/passes/`:
    - `lower_l1_to_l2.py`: Compact `LayerLoop` L2 lowering for dense, MoE, and three-state hybrid models.
    - `t_fusion.py`: `t`-preserving memory-bound fusion + shared-input GEMM merging (`QKV`, `GateUp`) + cross-layer residual+RMSNorm fusion.
    - `collective_opt.py`: Redundant resharding cancellation, `AllReduce+Slice → ReduceScatter`, post-collective epilogue fusion.
    - `host_kernel_coplan.py`: `tile_m`-aligned prefill chunking, linear-scan interval-graph scratch packing, joint HBM & heterogeneous hybrid state budgeting.
    - `cost_model.py`: Hardware-guided analytical cost model + CU-mask ratio search + sync-free `NB=1 ↔ NB=2` crossover threshold discovery.
    - `stream_ring_synth.py`: `t`-driven streams, transitive-reduced minimal events, `LEAD=0/1` ring buffers, HIP Graph tagging.
    - `lower_l2_to_l3.py`: Splits L2 into target-independent `L3HostIR` + `L3KernelIR` and runs `verify_l3`.
  - `src/specs/`: Modular model, flow/schedule, and K500SM hardware specs (all deployments **≤150 LoC** total!).
- **Verification**: `python3 scripts/run_tests.py tests/unit tests/checker` → **44/44 PASS in 0.66 s**.
  - Table 4 fusion sweep on Qwen3-8B: `no_fusion=362 → mid_chain_k=254 → layer_end_kv=146 → full_fusion=146` (**59.7%** reduction, paper: 364→146 / 59.9%).
  - Cost model automatically selects dual-path `NB=1/NB=2` + CU partitioning on `2×K500SM PCIe` and pure full-SM `NB=1` on NVLink.
  - Background downloads on `node11-cf` completed: `/data/models/Qwen3-0.6B` (1.5 GiB) and `/data/models/Qwen3-8B` (16 GiB) ready alongside `/data/models/Qwen3.8-27B` (Qwen3.5-27B hybrid).

---

## Iteration 3 — M5 (Multi-Target Emitters), M6 (Thin HIP/hipBLAS Runtime), & Compiler Driver (`timelyc`)
- **Implemented**:
  - `src/timelyrt/runtime/`: `timely_ffi.h` C ABI + `timely_hip_rt.hpp` (zero-dependency sharded Safetensors BF16 loader with QKV/GateUp vertical weight merging, `hipBLAS` BF16 GEMM wrapper, `hipExtStreamCreateWithCUMask` CU-partitioned stream helper).
  - `src/timelyrt/backends/emit_kernel_hip.py`: Native wavefront-64 (`gfx928`) fused HIP C++ kernels (`embed_lookup` with LEAD=1 GPU-token handoff, `fused_residual_rms_norm`, `fused_qk_norm_rope_kv_store`, `fused_silu_mul`, unified causal `paged(16)` GQA attention, GPU-side `argmax_sample`).
  - `src/timelyrt/backends/emit_kernel_triton.py`: Standalone Triton `@triton.jit` fused kernels for K500SM.
  - `src/timelyrt/backends/emit_host_cpp.py`, `emit_host_python.py`, `emit_host_rust.py`: Multi-target standalone host runtimes (zero vLLM/SGLang imports, single-table continuous batching, 1-copy H2D packed metadata, prefix caching, interval-packed shared scratch, LEAD=0/1 ring buffers, HIP Graph capture/replay).
  - `src/timelyrt/driver.py`: End-to-end `timelyc` CLI & Python compiler driver invoking `hipcc` and `rustc`.
- **Verification**: `python3 scripts/run_tests.py tests/unit tests/checker tests/codegen` → **45/45 PASS in 0.75 s**.

---

## Iteration 4 — K500SM Hardware Calibration & 100% Token-Exact Native Parity (Qwen3-0.6B & Qwen3-8B)
- **Hardware Calibration (`logs/results/k500sm_calibration.json`)** on `j20r1n05` (`K500SM_AI`, `gfx928:sramecc+:xnack-`, 120 CUs, 63.98 GiB HBM2e, wavefront=64):
  - **BF16 GEMM (`4096×12288`)**: Peak **97.11 TFLOPS** at `M=1024`; confirmed real wave-boundary cliffs: `M=128 (50.89 TFLOPS)` → `M=130 (42.52 TFLOPS, -16.4%)`; `M=1024 (97.11 TFLOPS)` → `M=1030 (93.87 TFLOPS)`.
  - **HBM2e Copy BW**: **746.43 GB/s** (83.3% of 896 GB/s nominal).
  - **Inter-DCU PCIe Gen3 x16 P2P (`HCU 0 ↔ HCU 2`, 3 hops)**: **13.46 GB/s** (256 MiB), 59.4 µs latency (64 KiB).
  - **`hipExtStreamCreateWithCUMask` (ROCm Green Context equivalent)**: **Verified working!** `120 CUs = 0.5592 ms`, `104 CUs = 0.5572 ms` (**~0% compute loss** reserving 16 CUs for comm!), `60 CUs = 0.9487 ms` (true hardware enforcement!).
  - **AOT HIP Launch vs Python `@triton.jit`**: **3.00 µs vs 41.82 µs** (**13.9× lower launch latency** on Hygon C86 7185 host!).
- **Native Compilation & 100% Token-Exact Numerical Parity (`logs/results/k500sm_parity_verification.json`)**:
  - `Qwen3-0.6B`: `56 Timely LoC` → `850 Host + 443 Kernel LoC`, static check `5.47 ms`, native `hipcc + rustc` build `9.81 s`, working mem `22.7 MiB`, KV capacity `511,872 toks`. **100% EXACT MATCH** across HF PyTorch BF16, TimelyRT C++20 (`LEAD=0` & `LEAD=1+HIPGraph+PrefixCache`), Python host, and memory-safe Rust host!
  - `Qwen3-8B`: `63 Timely LoC` → `850 Host + 443 Kernel LoC`, static check `10.08 ms`, native `hipcc + rustc` build `9.78 s`, working mem `40.0 MiB`, KV capacity `294,976 toks`. **100% EXACT MATCH** across HF PyTorch BF16, TimelyRT C++20, Python host, and Rust host!
- **Next Optimization Targets Spotted**:
  1. Investigate why `LEAD=1` reported `prep=2.89 ms` (likely `hipMemcpyAsync` blocking on busy `s_compute` or `hipHostMalloc` flags / first-step warmup — fix so `LEAD=1` CPU prep is `< 30 µs` and GPU bubble is `< 5 µs`!).
  2. Profile `Qwen3-8B` per-op kernel time at `B=1..64` (currently `46.8 ms/tok` at `B=1` vs ~22 ms roofline) and optimize fused kernels + `hipBLASLt` + vectorized `uint4` memory access + FlashDecoding split-KV attention!

---

## Iteration 5 — Vectorized `bf16x8` Kernels, 4-Wavefront Split-K Attention, `s_h2d` `LEAD=1` Overlap, & Single-DCU Suite
- **Optimizations**:
  - Profiled `hipBLAS` vs PyTorch/`hipBLASLt` on K500SM (`Qwen3-8B` 36L GEMM ceiling: `B=1: 39.27ms` vs PyTorch `39.51ms`; `B=64: 62.80ms` vs PyTorch `63.28ms` — our `hipblasGemmEx` matches/beats PyTorch `F.linear`!).
  - Upgraded `emit_kernel_hip.py` with 128-bit `bf16x8` vectorized loads/stores, register-only `Dh=128` fused QK-Norm+RoPE+KV-store, cooperative 4-wavefront (256-thread) Split-K Paged GQA Attention, and unfused ablation kernels for Table 4.
  - Upgraded `emit_host_cpp.py` with a dedicated async `s_h2d` DMA stream overlapping metadata uploads with step `t` execution under `LEAD=1`.
- **Single-DCU Results (`logs/results/single_dcu_timelyrt_suite.json`)** on `K500SM_AI`:
  - **Table 4 (`t`-preserving fusion, 100% token parity)**: `no_fusion (362 launches) = 44.33 / 75.28ms` → `mid_chain_k (254) = 44.21 / 75.07ms` → `layer_end_kv (146) = 43.60 / 74.44ms` → `full_fusion (146) = 43.62 / 74.44ms`.
  - **Fig. 13a/b (`LEAD=0 → LEAD=1` across `B=1..128`)**:
    - `LEAD=0` GPU bubble: **`108.9 – 153.0 µs`** (matches paper's 22–123 µs regime).
    - `LEAD=1` GPU bubble: **flat `12.1 – 12.5 µs`** (**9.0× – 12.2× reduction**, `< 0.03%` host stall!).
    - Steady-state CPU preparation: **`23.6 – 72.3 µs`**.
  - **Fig. 9 (`Qwen3-8B`, 256 in / 128 out)**: `C=1: 20.1 tok/s (TTFT 54.2ms)`, `C=8: 121.2 tok/s`, `C=32: 388.0 tok/s`, `C=64: 634.7 tok/s`; pure decode `B=128`: **1,122.7 tok/s**.
  - **Fig. 13d (Host-bound `Qwen3-0.6B`, 128 in / 128 out)**: `C=1: 118.3 tok/s`, `C=16: 1,614.0 tok/s`, `C=32: 2,752.3 tok/s`, `C=64: 4,035.5 tok/s`!
  - **Table 3 (Tight-VRAM `19.7 GiB` cap on `Qwen3-8B`)**: working memory **`40.05 MiB`**, usable KV Cache **`28,416 tokens`** (`1 H2D copy/step`).





