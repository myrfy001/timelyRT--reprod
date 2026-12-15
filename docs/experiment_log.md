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

---

## Iteration 6 — Auto-Tuned `hipBLASLt` + WF64 `bf16x8` GEMV + Pinned Block Tables, Real Baselines (SGLang & vLLM), & Full Multi-DCU / Hybrid / MoE Suite
- **Engine Optimizations & Bug Fixes**:
  - **WF64 `bf16x8` Skinny GEMV (`M == 1`)** (`src/timelyrt/backends/emit_kernel_hip.py`): Cuts `Qwen3-8B` `B=1` decode TPOT from `42.60 ms` → **`27.21 ms`** (**1.57× speedup**, reaching ~75% of K500SM's 746 GB/s HBM2e bandwidth roofline!) and `Qwen3-0.6B` `B=1` TPOT from `8.44 ms` → **`5.38 ms`** (**1.57×**).
  - **Auto-Tuned `HipBlasLtCache` (`M >= 2`)** (`src/timelyrt/runtime/timely_hip_rt.hpp`): Discovered that DTK 26.04 `hipblasLtMatmulAlgoGetHeuristic` `heur[0]` can be **2.0–2.8× slower** than `heur[3..7]` (`137.8 ms` vs `48.8 ms` at `M=32`!). Added one-time per-`(M, N, K)` micro-tuning across `hipBLAS` + top-16 `hipBLASLt` heuristics outside graph capture (`max_diff = 0.000000` bit-for-bit identical!), cutting 36-layer GEMM latency by **1.22–1.33×** at `M=32..128`.
  - **Zero-Division Bit-Shift `Dh=128` Paged(16) Attention** (`emit_kernel_hip.py`) & `CHUNK_SIZE = 1024` aligned to K500SM's 97.1 TFLOPS GEMM peak.
  - **Pinned `h_block_tables` (`hipHostMalloc`)** (`emit_host_cpp.py`): Fixed synchronous ROCm DMA stall on pageable `std::vector` block table updates during `LEAD=1`, cutting `cpu_prep` from `8,983–23,720 µs` back down to **`22.8–48.7 µs`** across `B=1..128`.
  - **Zero-Aliasing `down_proj` Scratch Fix** (`emit_host_cpp.py`): Caught by our `B=2` parity test — `down_proj` previously read `act_silu` (Region B) and wrote `act_proj_out` (Region B). Redirecting `down_proj` output to dead Region C (`act_gate_up`) eliminated aliasing with **0 extra HBM bytes** and restored **100% token-exact parity** across HF PyTorch, C++20 (`LEAD=0`, `LEAD=1+HIPGraph+PrefixCache`), Python, and Rust on both `Qwen3-0.6B` and `Qwen3-8B`.
- **Single-DCU Results (`logs/results/single_dcu_timelyrt_suite.json`, `k500sm_parity_verification.json`) vs Real K500SM Baselines**:
  - **Baselines measured on identical `K500SM_AI` HCU 0**:
    - **SGLang 0.5.18 (`attention_backend="triton"`, `j20r1n05`)**: `Qwen3-0.6B` (`C=1: 159.6`, `C=16: 547.5`, `C=32: 3,227.7`, `C=64: 3,085.9 tok/s`); `Qwen3-8B` (`C=1: 22.8`, `C=8: 102.2`, `C=32: 416.8`, `C=64: 674.4 tok/s`).
    - **vLLM 0.18.1 (`vllm_hcu`, `j20r1n15`, vendor CK/FlashAttention)**: `Qwen3-0.6B` (`C=1: 223.4`, `C=16: 2,361.8`, `C=32: 4,006.2`, `C=64: 4,993.7 tok/s`); `Qwen3-8B` (`C=1: 38.5`, `C=8: 254.3`, `C=32: 916.6`, `C=64: 1,132.2 tok/s`).
  - **TimelyRT Compiler-Emitted Engine (`j20r1n05`)**:
    - `Qwen3-0.6B` (`128 in / 128 out`): `C=1: 169.6`, `C=16: 2,073.6`, `C=32: 3,841.5`, `C=64: 4,709.6 tok/s` (**1.53× SGLang**, **94.3% of vLLM**).
    - `Qwen3-8B` (`256 in / 128 out`): `C=1: 32.4 (TPOT 29.56 ms)`, `C=8: 156.6`, `C=32: 513.5`, `C=64: 826.9 tok/s` (**1.23–1.53× SGLang** across all concurrencies, **73% of vLLM** with pure compiler-generated HIP attention vs vendor assembly CK/FA).
    - `Fig. 13a/b` (`B=1..128`): `cpu_prep = 22.5–48.7 µs`; `LEAD=0` GPU bubble `100.2–128.3 µs` → `LEAD=1` **`15.3–19.0 µs`** (**6.6×–7.2× reduction**, `< 0.05%` host stall).
    - `Table 4` (`Qwen3-8B`, 100% token parity): `no_fusion (362) 28.39/78.15 ms` → `mid_chain_k (254) 28.11/77.56 ms` → `layer_end_kv (146) 27.57/76.68 ms` → `full_fusion (146) 27.59/76.65 ms`.
- **Multi-DCU, Hybrid, & MoE Results on 2× K500SM (`HCU 0 + HCU 2`, PCIe Gen3 x16 3-hop)**:
  - **TP=2 PCIe Compute-Comm Overlap (`logs/results/tp2_pcie_overlap_k500sm.json`, Fig. 2b, 10, 14b)**:
    - Small batches (`8–64 toks`): static `NB=2` slows to **`0.54×–0.67×`** (reproducing paper's `0.53–0.73×`).
    - Large batches (`512–4096 toks`): `hipExtStreamCreateWithCUMask` (100/20 CUs) `NB=2` reaches **`1.19×–1.20×`** speedup (matching paper's `1.21×`!) and beats unpartitioned `NB=2` by **+11%** at `2048 toks` (`407.97 ms` vs `452.52 ms`).
    - Calibrated cost model picks `switch @ 512 toks` → **99.96% mean GPU oracle** across `8..4096 toks` and **+25% SLO attainment** on BurstGPT replay.
  - **1P1D Layer-by-Layer KV Streaming (`logs/results/1p1d_streaming_k500sm.json`, Fig. 3b, 11)**:
    - `4K`: `44.86 ms → 0.00 ms` (`99.99%` cut); `8K`: `89.10 ms → 0.00 ms` (`100.0%` cut); `16K`: `179.15 ms → 2.21 ms` (`98.77%` cut — directly confirming Audit Hypothesis #5!).
  - **Hybrid 27B Three-State Pool (`logs/results/hybrid_27b_k500sm.json`, Fig. 12)**:
    - Real `/models/Qwen3.8-27B` (48 GatedDeltaNet + 16 full-attn, `51.75 GiB`): heterogeneous pool delivers **3.52×** KV tokens on 64 GiB K500SM (`133,471` vs `37,899` uniform) and **3.26×** on 73 GiB cap (`288,486` vs `88,473`); 48-layer linear snapshot restore takes **`0.212 ms`** vs **`2,061.6 ms`** 4K prefix recompute (**9,725×** faster!).
  - **MoE EP=2 Grouped Expert GEMMs (`logs/results/moe_ep2_k500sm.json`, Fig. 10/14)**:
    - `Qwen3-30B-A3B` EP=2 on 2× K500SM: `hipblasGemmStridedBatchedEx` grouped GEMMs achieve **`2.19×–3.29×`** speedup over serial per-expert launches (`285.2 ms → 86.8 ms` at 64 toks; `512.0 ms → 233.8 ms` at 1024 toks), while confirming blind `NB=2` at ≤1024 toks regresses (`0.51×–0.80×`) due to reading 64 local experts twice.
- **Verification**: `python3 benchmarks/run_reproduction.py` generated `logs/results/reproduction_scorecard.json`; `python3 scripts/run_tests.py tests/unit tests/checker tests/codegen` → **45/45 PASS in 0.70 s**.






## Iteration 8 (Commit `4732ab2`) — First-Principles Compiler Overhaul (Audit #1–#3, #9–#13)
- Rewrote `lower_l1_to_l2.py` to walk user `@timely.func`/`@timely.schedule` AST ops directly (eliminated `_expand_standard_transformer_layer`).
- Rewrote `emit_kernel_hip.py`, `emit_kernel_triton.py`, and `emit_host_cpp.py` to be 100% IR-driven and branch-free (removed `TIMELY_FUSION_MODE`), adding fixed-capacity open-addressing LRU `FlatPrefixCache`, real LIFO preemption, per-step stop-sequence checking, thread-local `operator new` zero-alloc verifier, and real `hipMemGetInfo` physical HBM telemetry.
- Rewrote `emit_host_rust.py` and `emit_host_python.py` as genuine independent single-table hosts calling fine-grained `timely_gpu_exec_step`.
- Implemented `search_414_l1_schedule_space()` pruning 345/414 (`83.33%`) invalid candidates via `check_module` in `~120 ms`.
- Added `tests/unit/test_ast_to_codegen_fidelity.py` → **48/48 tests PASS**.

## Iteration 9 (Commit `dab2bbf`) — Fair 300 W Single-DCU Suites, Real 64L Hybrid 27B, & Multi-DCU Backends (Audit #3, #6, #8–#12)
- Discovered `node11-cf` power asymmetry (`HCU 0` = 300 W vs `HCU 1..3` = 100 W); ran all single-DCU TimelyRT, SGLang 0.5.18, and vLLM 0.18.1 suites strictly on matched 300 W `HCU 0` across clean `COLD-UNIQUE`, `WARM-PREFIX`, `STOP-STRING` (Fig. 13d), and `Online Poisson` (Fig. 8) regimes.
- Measured real `19.7 GiB` tight-VRAM physical HBM: TimelyRT `98.0 MiB` phys working mem → **`28,896` KV tokens** vs vLLM 0.18.1 **`22,000` KV tokens (+31.3%)**, plus `64×512` overload stress (`10` LIFO preemptions, `171` LRU evictions, zero deadlocks).
- Verified 100% parity across HF, C++20 (`LEAD=0/1`), independent Rust (`1.18 µs`), independent Python (`57.0 µs`), Triton kernels (`res+norm max_diff=0.0`), and strictly `0` steady-state heap allocations.
- Executed real 64-layer `/models/Qwen3.8-27B` on K500SM: `50.30 GiB` weights, **`3.59×`** honest equal-pool KV capacity, **`2.76×`** real 64-layer Prefix-Agent TTFT speedup (`2,440.42 -> 885.58 ms`, exact token parity).

## Iteration 10 (Final Audit Closure) — Compiler-Generated Real-Weight TP=2 & 1P1D, Ragged Zipf MoE EP=2, & `--verify-docs` Gate (Audit #4, #5, #7, #14)
- Fixed `create_stream_with_cu_fraction` in `emit_multi_dcu_cpp.py`, MoE `silu_mul` emission in `emit_kernel_hip.py`, `P_pad` & `router_logits_gemm` buffer isolation in `bench_moe_ep2_k500sm.py`, and `--exclude='logs/results'` in `scripts/sync_to_dcu.sh`.
- **Real-Weight `TP=2` (`Qwen3-8B`, `8.788 GiB/rank`, `HCU 2 + HCU 3`)**: 100% parity (`NB=1 == NB=2`), **`99.58%` mean GPU oracle** (`switch@512`), **`1.276×`** peak CU-masked speedup (`M=1024`), **`167.76 ms`** adaptive live-trace mean.
- **Real-Weight `1P1D` (`Qwen3-8B`, full $O(S^2)$ causal attention, `timeof(K_pre[l])`)**: **`100.0%` KV wait cut** at 4K/8K/16K (`182.11 -> 0.00 ms`), 100% token parity, `<0.6%` concurrent decode interference.
- **Ragged Zipf `MoE EP=2` (`12` slabs `2.25 GiB/rank`, `2.47×–3.38×` skew)**: **`1.54×–1.94×`** bucketed grouped speedup over ragged serial.
- Implemented `--verify-docs` consistency gate in `benchmarks/run_reproduction.py` — **PASSED** along with **48/48** compiler tests.

---

## Round 2 First-Principles Audit Closure (Iterations 11–15)

### Iteration 11 (Commit `d3d0bf9`) — FlashAttention-2 Prefill, Zero-Alloc UTF-8 Stop-String, Unmasked `FlatPlanCache` Verifier, Matched `41.6 GiB` Pool
- Implemented Matrix-Core FlashAttention-2 causal prefill (`timely_run_flash_prefill_gqa_bf16`, bounded `19.1 MiB` `FlashPrefillScratch`), open-addressing `FlatPlanCache` + flat `decode_graphs[2][513]`, unmasked `g_in_steady_step` on non-graph/prefill steps, and zero-alloc static UTF-8 substring Stop-String matcher (`timely_engine_set_stop_utf8`).
- Re-ran parity & single-DCU suites on 300W `HCU 0` under matched `41.6 GiB` / `19.7 GiB` pools:
  - **UTF-8 Stop-String (`Qwen3-0.6B C=64`)**: **`4,725 == 4,725`** exact token match vs vLLM (`C=32`: `2,391` vs `2,392` = `99.96%`), **`2,185.8 tok/s`** (`2,161.7 ms`) vs SGLang `1,906.1 tok/s` (`2,384.9 ms`, **`1.15×`** faster on identical tokens, `allocs = 0`).
  - **FlashAttention-2 Single-DCU**: `Qwen3-8B Cold C=64` TTFT cut `3,297.8 → 2,478.9 ms`, tput `382.1 → 425.3 tok/s`.
  - **Table 3 (`19.7 GiB`)**: TimelyRT `phys_work = 116.0 MiB` → **`28,768` KV tokens** (`11` preemptions, `207` evictions in overload stress).

### Iteration 12 (Commit `7997b7d`) — Pure-Library AST-Driven Multi-DCU Backends (`TP=2`, `1P1D`, Exact Ragged `MoE EP=2`)
- Converted `emit_tp2_engine_cpp`, `emit_1p1d_engine_cpp`, and `emit_moe_ep2_engine_cpp` into AST-driven pure libraries exporting C ABIs (removed all hardcoded benchmark `main()` and benchmark-side `HARNESS_CPP`; added AST mutation test -> **49/49 tests PASS**).
- **`TP=2` (`HCU 2 + HCU 3`, `8.788 GiB/rank`)**: Strictly staggered 1× `100-CU` `s_comp` + 1× `20-CU` `s_comm` (RCCL stream-safe); `NB=1 == NB=2` exact parity; `1.245×` at `M=1024`; **`100.00%`** mean GPU oracle (`switch@512`); TRUE sync-free GPU-event dynamic trace **`158.48 ms`** (`22.32 µs` switch bubble); fair E2E `256-in/128-out` `C=1: 28.7 vs 17.3 tok/s` (`1.66×` SGLang TP=2), `C=64: 617.7 vs 706.5 tok/s`.
- **Exact Ragged `MoE EP=2` (`HCU 2 + HCU 3`)**: Randomly shuffled non-adjacent expert IDs (skew `3.09×–3.68×`); replaced slow DTK `hipblasGemmBatchedEx` with largest-first 4-stream parallel `hipBLASLt` + single fused `silu_mul` + `NB=2` CU-masked AllToAll overlap; verified **`max_abs_diff = 0.000000`** (serial vs bucketed) and **`0.000085`** (vs `NB=2` overlap); `1.39×` at `M=64`, **`1.24×`** (`NB=2` overtaking `NB=1`) at `M=1024`.

### Iteration 13 (Commit `9929222`) — Compiled Native C++20/HIP 64-Layer Hybrid `Qwen3.5-27B` Engine
- Built `src/timelyrt/backends/emit_hybrid_cpp.py` (`spec_loc=65, host_loc=624, krn_loc=734, build=11.03s`) loading real `50.10 GiB` `/models/Qwen3.8-27B` weights natively in C++20/HIP (48 GatedDeltaNet + 16 Full-Attn layers, ZERO PyTorch forward!).
- Verified **100% exact 64-layer greedy parity vs HuggingFace** (`' 11, 12,'`), **`12.04×`** native Prefix-Agent (`1024+64`) TTFT speedup (`3,693.09 → 306.86 ms`, `0.61 ms` GPU snap clone, `EXACT_COLD_VS_SNAP=True`), `116.79 ms/tok` native decode TPOT, and **`3.51×`** equal-pool (`9.46 GiB`) KV capacity (`136,096` vs `38,752` tok).

### Iteration 14 (Commit `f2dcc99`) — 3-Way Online Poisson (Fig. 8), Table 3 SGLang `19.7 GiB`, Natural 36L Search + 4-Deploy Fig. 14b Oracle, 300W `1P1D`
- **Table 3 SGLang `19.7 GiB` (`sglang_tight_vram_19_7g.json`)**: Measured **`23,608` KV tokens** → TimelyRT (`28,768`) leads SGLang by **`+21.9%`** and vLLM (`22,000`) by **`+30.8%`**.
- **3-Way Online Poisson (`41.6 GiB` cap, 300W `HCU 0`)**: Identical `2.0 / 4.0 / 8.0 req/s` trace: TimelyRT **`141.7 / 185.4 / 267.0 tok/s`** beats SGLang `128.2 / 175.2 / 251.1 tok/s` on throughput, p50/p95 TTFT, and p50/p95 TPOT at all 3 rates (vLLM `vllm_hcu`: `164.5 / 248.9 / 394.5 tok/s`).
- **Full-Depth 36-Layer Schedule Search + Fig. 14b Real GPU Oracle**: Removed `[:23]` slicing & 2-op toys (`336` natural full 36L candidates, `304` pruned = **`90.48%`**); swept 17 compiled candidates across 4 real K500SM deployments → **`99.94%`** mean of exhaustive GPU Oracle.
- **300W `1P1D` FlashAttention-2 (`HCU 0 → HCU 2`)**: `4K: 1,903.4 ms`, `8K: 5,895.8 ms`, `16K: 20,152.4 ms` (`7.05×` faster than un-tiled `142s`), `100.0%` KV wait cut (`181.19 → 0.00 ms`), `260` sustained concurrent Decode@512 steps (`+0.8% p50 / +2.0% p95`), 100% parity.

### Iteration 15 — Final Scorecard, Documentation Rewrite, & `--verify-docs` Gate
- Upgraded `benchmarks/run_reproduction.py` with Round 2 forbidden-stale-claim checks and required JSON-grounded assertions across all 14 JSON artifacts.
- Rewrote `docs/reproduction_report.md`, `README.md`, `docs/paper_audit.md`, and `docs/experiment_log.md`; verified `--verify-docs` **PASSED** and `49/49` compiler tests **PASSED**.
