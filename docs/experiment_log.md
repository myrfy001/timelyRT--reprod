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
  - **Table 3 (Tight-VRAM `19.7 GiB` cap on `Qwen3-8B`)**: early pre-workspace logical working memory `~40 MiB` (superseded by physical workspace-inclusive accounting in Iter 11), usable KV Cache **`28,416 tokens`** (`1 H2D copy/step`).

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
    - `4K`: `44.86 ms → 0.00 ms` (`99.99%` cut); `8K`: `89.10 ms → 0.00 ms` (`100.0%` cut); `16K`: `179.15 ms → ~2.2 ms` (`98.77%` cut on early non-attention synthetic loop; superseded by real MMAC FlashAttn-2 `0.00 ms` in Iter 18).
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
- Executed early PyTorch-eager 64-layer `/models/Qwen3.8-27B` prototype on K500SM (`50.30 GiB` weights, `3.59×` equal-pool KV capacity, `~2.8×` eager Prefix-Agent TTFT speedup before native C++20/HIP compiler backend replaced it in Iter 13).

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
- **`TP=2` (`HCU 2 + HCU 3`, `8.788 GiB/rank`)**: Strictly staggered 1× `100-CU` `s_comp` + 1× `20-CU` `s_comm` (RCCL stream-safe); `NB=1 == NB=2` exact parity; `1.245×` at `M=1024`; **`100.00%`** mean GPU oracle (`switch@512`); TRUE sync-free GPU-event dynamic trace (pre-MMAC; later improved to `138.6 ms` with MMAC in Iter 23); fair E2E `256-in/128-out` `C=1: 28.7 vs 17.3 tok/s` (`1.66×` SGLang TP=2), `C=64: 617.7 vs 706.5 tok/s`.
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


---

## Round 3 First-Principles Audit Closure (Iterations 16–21)

### Iteration 16 (Commit `85abce4`) — Verified Hardware Calibration (`P0-2`) & `<50 ms` Deduped Natural 36-Layer Schedule Search (`P1-7`)
- Aligned `src/specs/hardware/{k500sm_1x,k500sm_2x_pcie,k500sm_4x_pcie,k500sm_1p1d}.py` to exact `logs/results/k500sm_calibration.json` measurements (`746.43 GB/s`, `97.11 TFLOP/s`, `13.46 GB/s`, `59.4 µs`).
- Removed synthetic `"deadlock_cycle"` and duplicate `NB=1` candidates in `src/timelyrt/passes/cost_model.py`; optimized `presburger.py`, `time_expr.py`, and `checker.py` + Paper §4.3 layer induction → **`468`** natural candidates / **`90`** unique skeletons / **`440` pruned (`94.02%`)** / **`28` unique valid** in **`42.61 ms`** static check + **`0.36 ms`** rank (`311.27 ms` unrolled 36L, 100% identical pruning mask).
- Hardened `verify_docs()` in `benchmarks/run_reproduction.py` to enforce exact calibration numbers, ban stale claims, and verify disk existence of EVERY referenced repo file path.

### Iteration 17 (Commit `2f1343e`) — Complete Full-128-Expert `MoE EP=2` with Independent CPU Reference Parity (`P0-1`)
- Built AST-driven `src/timelyrt/backends/emit_moe_cpp.py` executing complete peer activation/output exchange across **all 128 experts** (zero dropped remote experts), race-free staggered `NB=2` microbatching (`permute → event → ncclSend`), and CU-masked `s_exp[0..3]` (`104/16` CUs).
- Verified against an independent CPU FP32 Full-128-Expert Top-8 reference across both ranks (`serial_vs_ref128 = 0.000000`, `bucketed_vs_ref128 = 0.000000`, `nb2_vs_ref128 = 0.000216`).
- Real `HCU 2 + HCU 3` 48-layer sweep (`M=64..1024`, shuffled Zipf skew `2.30×–2.75×`): `nb1_bucketed` achieves **`1.14×–1.43×`** over serial, while `NB=2` reads local expert weights twice (`0.76×–0.93×`), confirming why the analytical cost model picks `nb1_bucketed` at `M <= 1024`.

### Iteration 18 (Commit `96e72dc`) — Single-Kernel On-Chip `gfx928` MMAC FlashAttention-2, Real `s_h2d` Overlap & `1P1D` `B=32` Interference (`P1-5` & `P1-6`)
- Implemented single-kernel on-chip LDS/register fused causal GQA FlashAttention-2 using Hygon `gfx928` native `__builtin_amdgcn_mmac_f32_16x16x16bf16` (`0 MiB` global HBM scratch, 1 kernel launch/layer):
  - `1P1D` 300W Prefill cut to **`4K: 897.8 ms`**, **`8K: 1,996.9 ms`**, **`16K: 4,818.2 ms`** (`29.5×` faster than un-tiled), `100.0%` KV wait hidden (`178.30 → 0.00 ms`), 5-granularity sweep `G ∈ {1, 4, 9, 18, 36}`, and sustained concurrent decode interference `+0.45%` p95 (`B=1`, `176` steps) & **`+0.44%`** p95 (`B=32, ctx=512`, `89` steps).
  - Table 3 (`19.7 GiB`) physical working memory dropped from `116.0 → 98.0 MiB` (`0 MiB` FlashAttn scratch), raising KV capacity to **`28,896` tokens** (`+22.4%` vs SGLang `23,608`, `+31.3%` vs vLLM `22,000`).
- Wired double-buffered `d_block_tables[2]` + `d_meta_ring[2]` onto dedicated `s_h2d` + `ev_h2d_done[slot]` (`P1-5`), dropping `LEAD=1` GPU bubble to **`12.01–12.30 µs`** across `B=1..64` (`9.3×–11.4×` reduction vs `LEAD=0`).

### Iteration 19 (Commit `6bf9262`) — AST-Driven Hybrid `Qwen3.5-27B`, Auto 3-State Prefix Cache, `B=4` Batched Decode & Real External Baselines (`P1-4`)
- Upgraded `emit_hybrid_cpp.py` to be 100% AST-driven from `host_ir.layer_blocks` (verified in `test_ast_to_codegen_fidelity.py`), templated single-kernel MMAC FlashAttention-2 to `DH=256`, added dynamic zero-leak paged KV allocator (`7,930 → 7,930`), automatic token-hash 3-state Prefix Cache, and batched `B=4` decode.
- Real `50.10 GiB` `/models/Qwen3.8-27B` on 300W `HCU 0` (uncapped `63.98 GiB` run; later matched to `58.86 GiB` in Iter 24): **`EXACT_VS_HF=True`**, **`126,880`** actual KV tokens (`3.27×` equal-pool uniform 64L), **`12.24×`** automatic Prefix-Agent TTFT speedup (`3,656.10 → 298.78 ms`, `0.52 ms` GPU snap clone — **`2.82×`** lower than vLLM's `841.99 ms`), `B=1` decode TPOT `115.89 ms` (`1.19×` faster than vLLM's `137.95 ms`), and `B=4` batched decode (`4/4` auto hits, exact parity vs `B=1`). SGLang `0.5.18` DTK 26.04 startup failure (`AttributeError: _C.rms_norm`) authentically captured in `logs/results/hybrid_27b_sglang_baseline.json`.

### Iteration 20 (Commit `c7a8fd3`) — Symmetric 3-Way Online Poisson + 72-Req Parity (`P0-3`) & 5-Deployment 27-Candidate Fig. 14b Oracle (`P1-8`)
- Enforced identical startup graph capture + identical 16-request mixed-length warmup across TimelyRT, SGLang `0.5.18`, and vLLM `0.18.1` (`online_poisson_{timelyrt,sglang,vllm}_8b.json`): eliminated cold Triton JIT spikes (`rate=2.0/4.0/8.0` monotonic), TimelyRT beats SGLang across all 3 rates (`141.9/185.8/271.2` vs `129.7/175.4/255.1 tok/s`; p95 TTFT `197.1/233.8/265.7` vs `258.7/253.8/287.9 ms`), **`100.0%` (`72/72`)** first-token parity vs SGLang (`95.83%` vs vLLM, identical to SGLang vs vLLM).
- Expanded `bench_fig14b_oracle.py` to **5 real deployments / 27 hardware candidates** (`1×8B`, `1×0.6B`, `TP=2 8B` 5 CU masks, `1P1D 8B` 5 granularities, `MoE EP=2` 5 schedules) → **`99.88%`** mean real-GPU Oracle!

### Iteration 21 — Final Hardened `--verify-docs` Gate, Full Documentation Alignment & Cluster Sync
- Rewrote `README.md`, `docs/reproduction_report.md`, `docs/paper_audit.md`, and `docs/experiment_log.md` with exact `k500sm_calibration.json` numbers, verified file paths, transparent `static_check_ms` & `rank_ms`, and every Round 3 hardware result; verified `--verify-docs` **PASSED** and `49/49` tests **PASSED**.


---

## Round 4 First-Principles Audit Closure (Iterations 22–25)

### Iteration 22 (Commit `9fea9cb`) — First-Principles MoE Cost Model & Zero-Hardcoding Programmatic Fig. 14b Oracle (`P0-1`)
- Fixed `src/timelyrt/passes/cost_model.py` to model full-128-expert `EP=2` ragged GEMMs from first principles (`local_active_experts`, per-expert average rows `m_exp` into `_wave_efficiency`, and 4-stream parallel expert GEMM floor `(2 + 2*exp_active/4) * per_gemm_floor_ms` with zero fudge factors) — `compile_specs` now naturally selects `NB=1` (`nb_large=1`) for `qwen3_moe.py` at `M <= 1024` while preserving `nb_switch_tokens = 512, comm_cu_fraction = 0.167` (`100/20`) for Dense `TP=2`.
- Removed EVERY hardcoded `chosen_key` literal from `benchmarks/e2e/bench_fig14b_oracle.py`; all 5 deployments now map 100% programmatically from `comp.summary["schedule_plan"]` (`test_cost_model_moe_ep2_vs_dense_tp2_schedule_plans` added → **50/50 tests PASS**).

### Iteration 23 (Commit `d8a0f33`) — `timely_gpu_exec_step` `s_h2d` Overlap (`P1-3`), `TP=2` MMAC Refresh (`P1-2`) & Programmatic Fig. 14b (`P0-1`)
- Wired double-buffered `s_h2d` + `ev_h2d_done[slot]` overlap (and capture-step bubble isolation) into `timely_gpu_exec_step` (`src/timelyrt/backends/emit_host_cpp.py`), cutting `Qwen3-0.6B` Rust native host bubble **`15.0×`** (down to `14.50 µs`) and `Qwen3-8B` Rust native host bubble to **`11.65 µs`** (`0.93 µs` prep).
- Refreshed `tp2_pcie_overlap_k500sm.json` with MMAC FlashAttention-2 (`M=1024: 288.67 → 221.91 ms [1.301×]`, sync-free adaptive `138.64 ms`, E2E `C=64: 633.6 tok/s`, matching Fig. 14b to `<0.1%`), refreshed `moe_ep2_k500sm.json` (`1.14×–1.44×` bucketed, `nb_large=1` plan), and ran 100%-programmatic 5-deployment Fig. 14b Oracle → **`100.00%`** mean across 27 real candidates!

### Iteration 24 (Commit `efc8986`) — Strictly Matched `58.86 GiB` Hybrid `Qwen3.5-27B` vs `vLLM 0.18.1` on Identical Prompts & Generic `snap_stride=256` Auto Prefix Cache (`P1-4`)
- Added `hbm_cap_gb` (`timely_hybrid_create_capped`) and replaced hardcoded `snap_boundary = 1024` with generic `snap_stride = 256` in `src/timelyrt/backends/emit_hybrid_cpp.py`.
- Re-ran TimelyRT and `vLLM 0.18.1` (`enforce_eager=True` + default graph mode `enforce_eager=False`) under identical **`58.86 GiB` (`0.92`)** physical HBM cap and bit-identical tokenized prompts: **8/8 exact greedy match** (`[220, 271, 248068, 198, 760, 1156, 369, 9859]`), pre-merged-GEMM run (`~51K` KV vs `vLLM`'s `18,816`, `2.57×` uniform 64L; superseded by merged-GEMM `50,240` KV in Iter 27), **`2.82×`** faster auto-hit `1024+64` TTFT than `vLLM` (`298.96` vs `844.03 ms`), **`120.83 ms`** decode TPOT (`1.15×` faster than `vLLM` `138.42 ms`), and **`7.19×`** generic non-1024 `512+64` auto-hit (`EXACT=True`).

### Iteration 25 — Sysfs PCIe Link Verification (`P1-5`), `P2-6` Disclosures, Restored 4-Host Table & Hardened `--verify-docs` Gate
- Verified all four `node11-cf` K500SM devices negotiate **`16.0 GT/s PCIe x16`** (PCIe Gen4 x16) via sysfs while cross-root NUMA P2P DMA yields `13.46 GB/s`; unified descriptions across specs and docs.
- Restored full 4-host comparison table in `docs/reproduction_report.md` §3, added explicit MoE precomputed-route and Stop-String BF16 early-stop disclosures (`P2-6`), hardened `verify_docs()` to ban stale Round 3 claims, and verified `--verify-docs` **PASSED** + **50/50** tests **PASSED**.


---

## Round 5 First-Principles Audit & Full Paper Figure Closure (Iterations 26–30)

### Iteration 26 (Commit `a26fd5c`) — L2↔Backend Alignment (`P1-2`), Legacy Synthetic Cleanup & Table 1/Fig. 14a Exporter (`P2-5`)
- Fixed `src/timelyrt/passes/host_kernel_coplan.py` (`qwen35_hybrid` exact 50.096 GiB weights, FP32 `RecState`, `CONV_DIM=10240` BF16 `ConvState`, 12 slots), lowered `in_proj_{qkv,z,a,b}` with `merge_group="gdn_in"` in `lower_l1_to_l2.py`, and implemented L2-driven `[q,k,v]` (3→1) & `[qkv,z,a,b]` (4→1) merged projections in `emit_hybrid_cpp.py` (**240 GEMM launches saved/step**).
- Replaced fictitious `all_reduce_add_norm` on `s_comm` in `collective_opt.py` with cross-stream `all_reduce -> event -> fused_residual_add_rms_norm` handoff annotations, and drove `merge_qkv`, `merge_gate_up`, and `fuse_res_norm` directly from `host_ir.layer_blocks` in `emit_multi_dcu_cpp.py` (verified via negative `no_fusion` codegen test in `test_ast_to_codegen_fidelity.py` → **51/51 tests PASS**).
- Permanently deleted legacy synthetic hybrid benchmark script and added `benchmarks/e2e/bench_compiler_table1_fig14a.py`.

### Iteration 27 (Commit `6062b75`) — Exact Python Native Bubble & §7.5 `B=32` Multi-Target Host (`P1-1`), Merged-GEMM Hybrid 27B (`P1-2`), & Table 1 / Fig. 14a Hardware Runs (`P2-5`)
- Persisted exact `py_native_host_bubble_us` (`12.82 µs` `0.6B` / `12.29 µs` `8B`) and added **`B=32 × 32`** 4-host decode benchmarks in `logs/results/k500sm_parity_verification.json` (`100%` exact greedy parity; `LEAD=1 + s_h2d` hides Python's `311.74 / 313.88 µs` prep to `11.34 / 12.23 µs` bubble, matching C++20 & Rust within `1.4%`: `0.6B: 3,891.2 / 3,827.1 / 3,836.7 tok/s`; `8B: 492.1 / 518.8 / 508.2 tok/s`).
- Re-ran merged-GEMM Hybrid `Qwen3.5-27B` @ `58.86 GiB` (`logs/results/hybrid_27b_k500sm.json`): aligned L2 `memory_plan` (`50.096` vs `50.15 GiB`), **`240`** merged GEMMs/step cutting `B=4` step TPOT to **`209.73 ms`** (`19.1 agg tok/s`), `50,240` KV tokens (`2.67×` vLLM), `12.96×` `1024+64` TTFT, `6.96×` `512+64` TTFT, `100%` parity (`B=1` & `B=4` short `32/32` vs HF, `8/8` vs vLLM).
- Exported real K500SM `logs/results/table1_compiler_porting_effort.json` (`56–72` spec LoC, `10.98–12.93 s` cold `hipcc`, `1.71–1.72 s` warm `rustc` host rebuild) and `logs/results/fig14a_checker_scaling.json` (`L=8: 12.087 ms → L=128: 188.735 ms`, `15.61×` linear scaling).

### Iteration 28 (Commit `d9d980c`) — Paper Fig. 13c `19.7 GiB` Tight-VRAM Three-Way Overload Showdown (`P1-3`)
- Built and ran `benchmarks/e2e/bench_fig13c_tight_vram_3way.py` on symmetric 300W `HCU 0` (`19.70 / 19.71 / 19.71 GiB`, `512 in / 128 out`, `C ∈ {32, 44, 56}`, prefix cache disabled, `ignore_eos=True`, **`132/132 = 100.0%`** exact first-token greedy parity across TimelyRT == SGLang == vLLM).
- At the `C=44` (`28,160` KV) crossover, TimelyRT runs with **`0` preemptions** at **`339.5 tok/s`** (**`1.34×`** SGLang `253.3 tok/s`) and **`4,692.16 ms` p95 TTFT** (**`2.88×`** lower than SGLang's `13,519.77 ms`); at `C=56`, TimelyRT holds `p95 TTFT` at `8,613.74 ms` (`1.69×` lower than SGLang, `1.41×` lower than vLLM).

### Iteration 29 (Commit `11d1fb9`) — Paper Fig. 12 Symmetric `100 W` (`HCU 2+3`) `Colocated TP=2` vs `1P1D` Mixed-Traffic Showdown (`P1-4`)
- Upgraded `run_attn_slice` in `emit_multi_dcu_cpp.py` to split mixed `[decode | prefill]` microbatches into Split-K + MMAC FlashAttention-2, raised `max_blocks_per_req=640`, and ran `benchmarks/e2e/bench_fig12_colocated_vs_1p1d.py` on identical symmetric `100 W HCU 2 + HCU 3` (`B=32 ctx=512` decode + `8K` prefill).
- `1P1D Stream (G=1)` holds `B=32` `p95 TPOT` at **`92.57 ms`** (`+1.80%`, `0.00 ms` KV wait) — **`4.15×`** lower than `Colocated TP=2 Chunked-512` (`384.32 ms`) and **`28.41×`** lower `max TPOT` than `Colocated Unchunked` (`2,662.62 ms`).

### Iteration 30 — Hardened Zero-`~` `--verify-docs` Gate, Complete Paper Tables & Cluster Sync
- Hardened `benchmarks/run_reproduction.py` (`--verify-docs`) to ban any hand-estimated `~` numeric approximation inside markdown tables of `docs/reproduction_report.md`, verify all Table 1 / Fig. 12 / Fig. 13c / Fig. 14a / `B=32` / Hybrid-27B exact JSON metrics, updated all docs, verified `--verify-docs` **PASSED** + **51/51** tests **PASSED**, and synced to `node11-cf`.

---

## Round 6 First-Principles Audit Closure (Iterations 31–36)

### Iteration 31 (`a362199`) — Round 6 `P0-1`: `FlatPlanCache` Startup Prewarming & Honest Unmasked Allocation Attribution
- Added `HipBlasLtCache::prewarm_plan()` in `src/timelyrt/runtime/timely_hip_rt.hpp` and `prewarm_gemm_plans()` in `src/timelyrt/backends/emit_host_cpp.py` (prewarming all layer `(eff_M, N, K)` and LM-Head `(M, CFG_V, CFG_D)` buckets during `alloc_pools()` while keeping `g_in_steady_step = true` unmasked on every step `>= 4`).
- Wired `step_heap_allocs` into `benchmarks/e2e/bench_online_poisson_3way.py`.

### Iteration 32 (`a1eb37b`) — Round 6 `P1-2`: Real Kernel/Host Separate Incremental Native Build Cache
- Factored Hybrid 27B's 9 `__global__` kernels out of `emit_hybrid_engine_cpp` into `emit_hybrid_kernels_hip(host_ir)`.
- Implemented `_emit_separate_kernel_bridge(hip_src)` and SHA-256 content-addressed kernel shared-library caching (`libtimely_kernels_<sha16>.so` via `hipcc --offload-arch=gfx928`; pure-C++20 `engine_host.cpp` via `g++ -O3 -std=c++20 -DTIMELY_USE_SEPARATE_KERNELS` linking `-ltimely_kernels_<sha16>`) in `src/timelyrt/driver.py`.
- Rewrote `benchmarks/e2e/bench_compiler_table1_fig14a.py` so ALL 6 deployments mutate `CHUNK_SIZE` (`1024->512` or `512->1024`), assert `host_sha` changed & `kernel_sha` unchanged, run full `build_native=True`, verify `kernel_cache_hit == True`, and verify `ctypes.CDLL(lib_so)` loads cleanly.

### Iteration 33 (`3445a87`) — Round 6 `P1-3` & `P2-4` Code + Regression Tests
- Updated `timely_tp2_bench_mixed_colocated` (`src/timelyrt/backends/emit_multi_dcu_cpp.py`) to warm up 100% of exact timed `(M, n_dec, ns)` shapes 2× before timing (`chunked_512`: `M=544, ns=32/33`; `unchunked_8k`: `M=1024, ns=0/1`) and emit `mean TPOT` alongside `p50/p95/max TPOT` for both `Colocated TP=2` and `1P1D`.
- Updated `benchmarks/e2e/bench_hybrid_27b_k500sm.py` to persist all 4×8 `b4_tokens`, `b1_reference_tokens`, `per_req_exact_8_of_8`, `per_req_first_token_exact`, `per_req_matched_tokens_of_8`, and `total_matched_tokens_of_32`.
- Added Round 6 regression unit test `test_round6_separate_kernel_bridge_prewarm_and_fig12_warmup` (**52/52** tests PASS).

### Iterations 34–35 (`ff884b0`, `3e5eb29`) — Full K500SM Hardware Re-Runs & 16-Algo Empirical `prewarm_plan()` Tuning
- **Table 1 & Fig. 14a (`K500SM`)**: All 6 deployments passed real cold (`13.22–15.23 s`) and warm incremental kernel-cached `g++`(+`rustc`) builds (`4.51–6.60 s`, `2.31×–3.13×` speedup) + `ctypes.CDLL` load checks; Fig. 14a `L=8..128` scaled `12.114 -> 188.584 ms` (`15.57×`).
- **DTK `26.04` Direct Allocation Probe & 3-Way Attribution**: Proved directly on K500SM that DTK `26.04`'s `libhipblaslt.so` performs `35` internal `operator new` calls per un-graphed `hipblasLtMatmul` (`hipblasGemmEx` performs `53`), and `libamdhip64.so` performs internal stream/graph allocations when loaded standalone. Upgraded `prewarm_plan()` to run the 16-algorithm empirical timing sweep at startup:
  - **Fig. 13c (`19.7 GiB`, 300W `HCU 0`)**: `C=32: 347.4 tok/s` (`1.04×` SGLang), `C=44: 396.3 tok/s` (`0` preempts, **`1.56×`** SGLang, p95 TTFT `4,707.18 ms` = **`2.87×`** lower than SGLang), `C=56: 268.1 tok/s` (p95 TTFT `7,834.29 ms` = **`1.86×`** lower than SGLang, **`1.55×`** lower than vLLM); across all 3 cases `timelyrt_host_sched_allocs == 0`, `vendor_blas_fallback_calls == 0`, total unmasked `step_heap_allocs = 137,137 / 172,187 / 709,394`.
  - **Online Poisson (`41.6 GiB`, 300W `HCU 0`)**: `138.6 / 180.2 / 265.3 tok/s`, p95 TTFT `177.05 / 219.81 / 238.39 ms` (`timelyrt_host_sched_allocs == 0`, `vendor_blas_fallback_calls == 0`, total `254,081 / 189,438 / 161,289`).
- **Fig. 12 (`100W HCU 2+3`)**: Exact warmup cut `Colocated TP=2 chunked_512` `max TPOT` from its cold-tuned outlier down to `381.53 ms` (`mean 224.13 ms`, `p95 370.93 ms`, `8K TTFT 4,859.30 ms`) and disclosed `unchunked_8k` `mean TPOT = 172.09 ms` (`max 2,658.43 ms`); `1P1D Stream G=1` (`mean 90.38 ms`, `p95 92.27 ms`, `max 93.25 ms`) delivers `2.48×` lower mean / `4.02×` lower p95 TPOT vs `chunked_512` and `1.90×` lower mean / `28.51×` lower max TPOT vs `unchunked_8k`.
- **Hybrid `Qwen3.5-27B` (`58.86 GiB`, `HCU 0`)**: `13.05×` auto-hit TTFT (`3,839.44 -> 294.16 ms`), `B=1` TPOT `118.81 ms`, `B=4` TPOT `209.44 ms` (`19.1 agg tok/s`), all 4×8 `B=4` & `B=1` reference tokens persisted (`4/4` hits, `4/4` first-token match, `25/32` matched: `[2, 8, 8, 7]/8`).

### Iteration 36 — Hardened Scorecard, `--verify-docs` Gate & Final Sync
- Updated `benchmarks/run_reproduction.py` (`reproduction_scorecard.json` + `--verify-docs` banning all stale Round 6 numbers and enforcing all Round 6 JSON metrics), `docs/reproduction_report.md`, `README.md`, `docs/paper_audit.md`, and `docs/experiment_log.md`.
- Verified `python3 benchmarks/run_reproduction.py --verify-docs` **PASSED** and `python3 scripts/run_tests.py tests/unit tests/checker tests/codegen` **52/52 PASSED**, committed, and synced to `node11-cf`.

---

## Comparative Paper, Vector PDF & Route-B Standalone `gfx928` Kernels (Iterations 37–40)

### Iterations 37–38 (`534d344`, `05139d8`) — Full Comparative Empirical Paper & JSON-Driven XeLaTeX/TikZ PDF
- Wrote full side-by-side empirical paper (`docs/timelyrt_k500sm_paper.md`) comparing all K500SM results against `arXiv:2612.14413` and disclosing all 6 new findings.
- Built `scripts/build_paper_pdf.py` to generate 8 vector TikZ/pgfplots figures + 4 tables directly from `logs/results/*.json` into camera-ready 6-page A4 `docs/timelyrt_k500sm_paper.pdf`.

### Iteration 39 — Route-B Standalone `gfx928` Packed-B MMAC GEMM & Head-First GQA Decode Kernels (Zero `libtorch`/`vllm_hcu`)
- **Hardware Profiling & ISA Disassembly Study**: Probed `K500SM_AI` pure `uint4` HBM ceiling (`834.1 GB/s`), disassembled Hygon `libflash_attention.so` (`gfx936` ELF via `llvm-objdump --mcpu=gfx928`) & `aiter/jit/module_attention.so` (`ds_read_b128`, interleaved `v_mmac_f32_16x16x16_bf16`, `v_exp_f32_e32`, GQA head packing into `M=16` MMAC rows), and diagnosed the two root causes of the single-DCU gap: (1) row-major 16-row strides (`8–24 KB`) throttling DTK `hipBLASLt` to `244–393 GB/s` on skinny `M ≤ 64`; (2) `[blk, tok, hk, Dh]` KV layout causing `4×` redundant KV HBM reads + scalar loads.
- **Standalone Zero-Dependency Implementation (`emit_kernel_hip.py`, `emit_host_cpp.py`, `emit_hybrid_cpp.py`, `driver.py`)**:
  - Switched paged KV cache layout to Head-First Contiguous Page `[num_blocks, Hk, 16, Dh]` across dense & hybrid backends.
  - Added `timely_pack_weight_mmac_bf16` (chunked `64 MiB` in-place pack into `[N/16, K/32, 64_lanes, 8_bf16]` for 1,024-byte contiguous wave bursts), `timely_packed_skinny_gemm_bf16` (`M ≤ 64`, `1.53–2.16×` faster than `hipBLASLt`/`PyTorch`), and `timely_packed_prefill_64x128_bf16` (`M > 64`, `26.6 KB` LDS, 2 WG/CU, L2 `GROUP_M=8` swizzle), eliminating 100% of `libhipblaslt.so` calls and its `32 MiB` workspace on single-DCU dense engines (`vendor_blas_step_heap_allocs == 0` everywhere!).
  - Added `timely_paged_gqa_headfirst_mmac_bf16` (`<4,8>` / `<1,8>` auto-dispatch, zero-branch `full_blks` loop, `exp2f`) and gated HIP Graph capture on `decode_seen_cnt[num_tokens] >= 2`.
  - Fixed `driver._emit_separate_kernel_bridge` for `__launch_bounds__` template kernels and added `test_route_b_packed_mmac_gemm_headfirst_gqa_and_bridge` (**53/53** tests PASS).

### Iteration 40 — Full K500SM Single-DCU, Hybrid 27B & Table 1 Hardware Refresh + Updated Paper & PDF
- **Parity & §7.5 `B=32` (`k500sm_parity_verification.json`)**: 100% exact HF parity across C++20/Rust/Python (`0.6B B=32`: `5,432.6 / 5,354.0 / 5,273.5 tok/s`; `8B B=32`: `789.7 / 799.6 / 787.2 tok/s`; `LEAD=1` flat `11.5–12.2 µs` bubble up to `B=128` at `1,443.2 tok/s`).
- **Table 3 & Table 4 (`single_dcu_timelyrt_suite.json`)**: Physical working memory dropped `98.0 → 40.0 MiB` (`0 MiB` BLAS ws), lifting `19.7 GiB` KV capacity to **`29,312` tokens** (`+24.2%` vs SGLang, `+33.2%` vs vLLM); Table 4 `full_fusion` improves both `B=1` (`-5.4%`) and **`B=32` (`42.69 → 39.35 ms`, `-7.8%`)**.
- **Fig. 9 & Fig. 13d (`single_dcu_timelyrt_suite.json`)**: `Qwen3-8B` Cold `C=64` jumped `+81.8%` (`463.9 → 843.6 tok/s`, `0.986×` `vllm_hcu` `855.2`), Warm `C=64` reached **`1,286.3 tok/s`** (**`1.12×` `vllm_hcu`**); `Qwen3-0.6B` Cold/Warm beat **both `vllm_hcu` (`1.04–1.39×`) and SGLang (`1.47–1.97×`)** across all 4 concurrencies; UTF-8 Stop-String hit **`2,912.9 tok/s`** at `C=32` (**`1.19×` vLLM**, `1.56×` SGLang) and **`3,830.2 tok/s`** at `C=64` (**`2.01×` SGLang**, faster wall time than vLLM `1,154.2 vs 1,191.5 ms`).
- **Fig. 13c `19.7 GiB` (`fig13c_tight_vram_3way.json`, `132/132 = 100.0%` 3-way parity)**: `C=44` reached **`523.2 tok/s`** (`0` preempts, **`1.19×` vLLM**, **`2.07×` SGLang**); `C=56` cut p95 TTFT to **`6,988.02 ms`** (**`2.09×` lower than SGLang**, **`1.74×` lower than vLLM**) while cutting unmasked allocs **`-87.0%`** (`709,394 → 92,005`, `vendor_blas_step_heap_allocs == 0`).
- **Fig. 8 Online Poisson (`online_poisson_3way_summary.json`, `41.6 GiB`)**: **`161.3 / 252.4 / 403.0 tok/s`**, p95 TTFT **`134.70 / 218.80 / 203.82 ms`** — beating **BOTH `vllm_hcu` and SGLang** on throughput at `4.0` & `8.0 req/s` and on p95 TTFT at `2.0` & `8.0 req/s` (`0` host allocs, `0` BLAS allocs).
- **Hybrid 27B & Table 1 Non-Regression**: Hybrid `Qwen3.5-27B` passed `EXACT_VS_HF=True`, `8/8` exact vs vLLM, and **`32/32` (`[8, 8, 8, 8]/8`)** exact `B=4` parity (`13.01×` `1024+64` TTFT, `7.00×` `512+64` TTFT); all 6 Table 1 deployments passed cold (`14.78–16.87 s`) & real kernel-cached warm (`4.48–6.73 s`) native builds + `ctypes.CDLL` loads; Fig. 14a scaled `11.831 → 187.023 ms` (`15.81×`).
- Updated all docs, comparative paper (`docs/timelyrt_k500sm_paper.md`), and rebuilt camera-ready PDF (`docs/timelyrt_k500sm_paper.pdf`); verified `53/53` tests and `--verify-docs` **PASSED**.

### Iteration 41 (`918a8b9`) — Route-B v2 Audit Closure: `112.3 TFLOP/s` SB-LDS Prefill, Fused `GateUp+SiLU`, Coalesced KV Decode, Bucketed Graphs, Watermark Admission, `1P1D` Page-Alignment & L2 Co-Plan Sync
- **P0 Correctness (`1P1D` Non-16-Multiple Head-First KV Transfer)**: Fixed `emit_multi_dcu_cpp.py` to enforce `step_chunk_cap % CFG_BLOCK_SIZE == 0` and transfer complete `[start_page..end_page)` physical Head-First KV pages; verified **`8/8 EXACT_VS_HF=True`** on `S=37` and `S=250` for both `bulk_g36` and `stream_g1` (persisted in `logs/results/fig12_colocated_tp2_vs_1p1d_sym100w.json`).
- **Route-B v2 `gfx928` Kernels (`emit_kernel_hip.py`, `timely_hip_rt.hpp`)**:
  - `slc` non-temporal streaming loads + `vmcnt` FIFO software pipelining (`BM_TILES > 1`) on `timely_packed_skinny_gemm_bf16` and `16`-row tile-interleaved fused `timely_packed_skinny_gate_up_silu_bf16` (breaking `96 MiB` HBM bank-aliasing conflicts and eliminating 36 launches & `[M, 2*I]` HBM round-trips/step).
  - Upgraded `128×128` & `128×128_silu` prefill GEMMs to `16 KB` single-buffered XOR-swizzled LDS (`__launch_bounds__(256, 2)`) with 100%-coalesced `uint4` `C_lds` epilogue (**`112.3 TFLOP/s`**, `-161 ms` on `Cold C=32`, `-322 ms` on `Fig. 13c C=32`!), plus `64×64` (`4 WG/CU`) for small prefill tiles.
  - Upgraded Head-First GQA Decode to 100%-coalesced 1,024-byte contiguous bursts (`563.4 GB/s` on Cold unique KV, `1.65–1.88×` speedup): Split-K FlashDecoding for `B ≤ 8` + software-pipelined 1-wave MMAC Decode for `B ≥ 9`, Batched GQA-Shared FlashPrefill (`grid.z = num_segs`, `kv_pos >> 4` shift-mask), single-pass 512-thread `ResNorm`, and zero-copy `timely_embed_lookup_packed_bf16` (saving `297 MiB` on `Qwen3-0.6B`, `phys_weights = 1,142.0 MiB`).
- **Host Control Plane & L2 Co-Plan Sync (`emit_host_cpp.py`, `descriptor.py`, `host_kernel_coplan.py`, `driver.py`)**:
  - Folded `prefill_segs[256×4]` into `PackedStepMeta` (strictly `1` single-table H2D copy/step on `s_h2d`); added KV Lease Watermark admission (`93 → 0` preemptions on `Fig. 13c C=56`); pre-captured 16 bucketed padded Decode HIP Graphs at init (`0` mid-run `hipGraphInstantiate` stalls).
  - Synced `descriptor.py` (`0 B` BLAS ws + exact Split-K partial buffer) and `host_kernel_coplan.py` (omits `act_gate_up` under fused `GateUp+SiLU*Mul`, L2 `scratch_shared_mib < 55 MiB`).
  - Upgraded `test_k500sm_parity.py` `preemption_stress` to `5 × 192` tokens (`assert total_preemptions > 0`, verified `preemptions=1`, `5/5 × 192` exact parity) and added Round 1–4 regression assertions in `test_ast_to_codegen_fidelity.py` (**54/54** PASS).

### Iteration 42 — Full K500SM Hardware Refresh (**24/24 Single-DCU Clean Sweep Over `vllm_hcu`**), Updated Comparative Paper & Vector PDF
- **24/24 Single-DCU `300 W HCU 0` Clean Sweep (`1.003×–1.61×` vs `vllm_hcu`, ZERO `libtorch`/`vllm_hcu`)**:
  - `Qwen3-8B` Cold `C=1/8/32/64`: **`38.3 / 262.0 / 744.0 / 999.4 tok/s`** (`1.008× / 1.119× / 1.020× / 1.169×` vLLM); Warm: **`38.6 / 281.2 / 941.9 / 1,411.6 tok/s`** (`1.003× / 1.133× / 1.036× / 1.228×` vLLM).
  - `Qwen3-0.6B` Cold `C=1/16/32/64`: **`334.9 / 3,826.5 / 5,474.5 / 6,683.8 tok/s`** (`1.18–1.61×` vLLM); Warm: **`324.1 / 3,495.0 / 5,375.1 / 6,912.0 tok/s`** (`1.31–1.58×` vLLM); UTF-8 Stop-String `C=32`: **`3,442.8 tok/s`** (`1.40×` vLLM), `C=64`: **`4,601.8 tok/s`** (`1.16×` vLLM, `2.41×` SGLang, `allocs=0`).
  - **Table 3 & Fig. 13c `19.7 GiB`**: Working mem **`32.0 MiB`**, **`29,360` KV** (`+24.4%` SGLang, `+33.5%` vLLM); `C=32`: **`562.9 tok/s`** (`1.05×` vLLM, p95 TTFT `2,935.52 ms`), `C=44`: **`612.3 tok/s`** (`1.39×` vLLM, `2.42×` SGLang, p95 TTFT `4,047.87 ms`), `C=56`: **`527.3 tok/s`** (`1.22×` vLLM, `1.59×` SGLang, p95 TTFT `9,667.17 ms`), **`0` preempts across all 3**, `0` host / `0` BLAS allocs, `132/132 = 100.0%` 3-way first-token parity.
  - **Table 4**: `362 → 146` launches (`-59.7%`), `98.0 → 32.0 MiB` (`-67.3%`), `B=1: 27.52 → 25.95 ms` (`-5.7%`), `B=32: 41.01 → 36.09 ms` (**`-12.0%`**, `637.6 → 732.8 tok/s`).
  - **Fig. 8 Online Poisson (`41.6 GiB`)**: **`164.3 / 260.3 / 423.7 tok/s`** & p95 TTFT **`133.67 / 178.06 / 167.98 ms`** — beating BOTH vLLM and SGLang on BOTH throughput & latency across all 3 rates (`98.61%` first-token match vs vLLM).
  - **Fig. 12 Symmetric `100 W HCU 2+3` & Table 1 / Fig. 14a**: `1P1D Stream G=1` `mean/p95/max = 88.89 / 90.79 / 91.62 ms` (`4.21×` lower p95 TPOT vs `Chunked-512`, `29.09×` lower max TPOT vs `Unchunked`), `S=37`/`S=250` `8/8 EXACT_VS_HF=True`; Table 1 cold `17.90–20.23 s` → warm `4.53–7.00 s` (`6/6` `kernel_cache_hit=True`); Fig. 14a `11.888 → 185.664 ms` (`15.62×`).
- Refreshed all docs, `docs/timelyrt_k500sm_paper.md`, and 6-page vector PDF `docs/timelyrt_k500sm_paper.pdf`; verified `54/54` tests and `--verify-docs` **PASSED**.



---

## Round 7–12 Full Audit, Model-Agnostic Formal Verification & Same-Node Hardware Re-Verification (Iterations 45–49)

### Iteration 45 (`7d68e1e`) — Full Runtime Bug Eradication (`R-1..R-11` & `BUG-8`)
- Fixed single-DCU C++20/Python/Rust hosts & `HipBlasLtCache`: `R-1` (`LEAD=0/1` early-stop exact length & in-flight skip), `R-2` (request bounds validation & completion check), `R-3` (`max_reqs * max_blocks_per_req` reclaim buffer), `R-4` (`req_has_gpu_tok` reset on unscheduled decode), `R-5` (prevent preempting completed requests), `R-6` (zero-tombstone backward-shift `FlatPrefixCache`), `R-7` (atomic batch submit rollback), `R-8` (`MAX_PREFILL_SEGS` break guard), `R-9` (`slot_in_flight` sync + real Python TTFT/TPOT), `R-10/R-11` (unified Rust LRU block state machine without `-1i32 as usize` UB), and `BUG-8` (`HipBlasLtCache::prewarm_plan` benchmarks `hipblasGemmEx` vs `hipblasLt` + independent `if (use_hip_graph)` precapture).

### Iteration 46 (`a7840bc`) — Hybrid 27B LRU (`R-12`), `TP=2` Stride (`R-13`), `1P1D` Isolation & `MoE` Contiguous Q (`R-14`)
- Added true LRU 3-state snapshot eviction + pinned DMA staging + complete destructor in `emit_hybrid_cpp.py` (`R-12`).
- Aligned `TP=2` KV write slot stride with `btbl[r * mbpr + blk]` (`R-13`), isolated `1P1D` `B=1` onto `blk_base=1152` + added matched `48 + 2×8K` trace export (`R-14`), and added `timely_moe_extract_q_bf16` + exact `6.79 GiB/rank` weight accounting in `emit_moe_cpp.py` (`R-14`).

### Iteration 47 (`536d5ed`) — Model-Agnostic Formal Verification Suite & `C-1..C-6` Closure
- Fixed `checker.py` (`C-2` undefined handles, `C-3` symmetric `free vs write`, `C-4` range-read constant-bucket merge) and added dynamic race verification in `operational.py`.
- Upgraded `t_fusion.py`, `lower_l1_to_l2.py`, `emit_host_cpp.py`, and `emit_kernel_hip.py` to true SSA-driven lowering with out-of-place residuals, generic `fused_region` decomposition, de-fused non-standard K/V stores (`store(V_cache, k)`), and dynamic attention state reads (`attn(q, load(K), load(K))`) (`C-1`).
- Built `src/timelyrt/semantics/translation_validator.py` (compile-time EUF symbolic term-graph equivalence across 7 non-Qwen topologies & mutations + affine `(shape, stride)` / `Placement` type checking fixing `C-5`), `src/timelyrt/semantics/host_model_checker.py` (polymorphic bounded protocol model checker over paged & hybrid pools, 52 traces), `verify_elf_static_zero_alloc` + `verify_pure_no_torch_subprocess_allocs` (`III-1`), and hint-independent `auto_search=True` (`C-6`).

### Iteration 48 (`e93409c`, `3c6f6d6`) — Methodology Hardening (`III-1..III-6`, `C-7`) & 61/61 DCU Formal Pass
- Upgraded `test_k500sm_parity.py` (32 distinct prompts, Rust all-32 + `A->B->A` + tight-pool eviction, `R-1` early-stop, `LEAD=0/1` preemption, pure no-`torch` + ELF zero-alloc), `bench_online_poisson_3way.py` (strict same-node `t0 + arr_s` anchor, `max_num_batched_tokens=1024`, `detokenize=False`, all 72 full sequences), `bench_hybrid_27b_k500sm.py` (same-prompt cold vs warm + 12-prefix LRU), `bench_single_dcu_suite.py` (Table 4 `B=32` match rate), `bench_fig14b_oracle.py` (`auto_search=True` from poor hints), and `run_reproduction.py` (structured GFM table + speedup-ratio verification with negative-control unit test). Passed **61/61** tests on `node11-cf` including live compiled C++20 `FlatPrefixCache` + ELF verifier + compiled Rust CPU-stub differential.

### Iteration 49 — Full Real-Hardware K500SM Re-Verification, Same-Node Online Poisson, Regenerated Docs & Vector PDF
- **Parity (`k500sm_parity_verification.json`)**: `32/32` distinct HF seqs (`1,024/1,024` toks) exact on BOTH `0.6B` & `8B` across C++20/Rust/Python (`0.6B B=32` Rust `7,382.2 tok/s`, `11.51 µs` bub; `8B B=32` Rust `973.9 tok/s`, `12.55 µs` bub); `R-1` early-stop `[7, 24]` exact; `LEAD=0/1` preemption `pre=1` exact; ELF `elf_ok=True`; pure no-`torch` subprocess proved `host_sched=0`, `vendor_blas=0`, exposing DTK `libamdhip64.so` internal `3,583`/`4,449` `operator new` calls (~260–275/step).
- **Single-DCU 24/24 & Fig. 13c (`single_dcu_timelyrt_suite.json`, `fig13c_tight_vram_3way.json`)**: All 24/24 single-DCU points remain strictly `>= vllm_hcu` (`8B` Cold `C=64: 997.4`, Warm `C=64: 1,408.1`; `0.6B` Cold `C=64: 6,701.0`, Stop-String `C=64: 4,609.4`; Fig. 13c `C=32/44/56: 562.7 / 612.3 / 527.2 tok/s`, `0` preempts).
- **Strict Same-Node Online Poisson (`j20r1n15 HCU 0`, `online_poisson_3way_summary.json`)**: All 3 engines run serially on `j20r1n15 HCU 0`: TimelyRT `166.8 / 264.7 / 426.6 tok/s` beats vLLM (`164.4 / 249.0 / 393.8`) & SGLang (`132.6 / 164.9 / 259.4`) on throughput & p95 TPOT at all 3 rates (`4.0 req/s` p95 TTFT `201.74` vs `235.77 / 2,358.02 ms`), with `75.38%` full-72-seq (`7,154` toks) match vs SGLang (matching SGLang-vs-vLLM `75.20%`, 1st-token `98.61%`).
- **Hybrid 27B & Multi-DCU (`hybrid_27b_k500sm.json`, `tp2_pcie_overlap_k500sm.json`, `1p1d_streaming_k500sm.json`, `fig12_colocated_tp2_vs_1p1d_sym100w.json`, `moe_ep2_k500sm.json`, `fig14b_multi_deploy_oracle.json`, `table1_compiler_porting_effort.json`, `fig14a_checker_scaling.json`)**: Hybrid 27B honest same-prompt `7.89×` (`2,322.60 → 294.52 ms`, `2.87×` faster than vLLM), `R-12` 12-prefix LRU zero-abort PASS; `TP=2` `1.301×`, adaptive `138.60 ms`; `Fig. 12` `1P1D Stream G=1` `4.38×` lower p95 / `29.91×` lower max TPOT + matched-trace `48+2×8K` + `S=37/250` `8/8` HF exact; `MoE EP=2` `0.000000` diff across all 3 modes (`6.79 GiB/rank`, `1.14×–1.35×` bucketed); `Fig. 14b` hint-independent `auto_search=True` **`97.35%`** mean Oracle; `Table 1` `18.11–21.04 s` cold / `4.54–7.66 s` warm; `Fig. 14a` `11.948 → 188.057 ms` (`15.74×`).
- Regenerated all reports & vector PDF (`docs/timelyrt_k500sm_paper.pdf`), visually inspected every PDF page, and passed 61/61 tests + `--verify-docs` + zero-sensitive-info check.

### Iteration 50 — FV-Round 4 Model-Agnostic Formal Soundness Closure (63/63 PASS)
- **Exact Discrete-Event `1P1D` Granularity Search (`src/timelyrt/passes/cost_model.py`)**: Replaced hardcoded 36-layer divisors and approximate `trailing_g` backlog in `search_1p1d_granularity()` with exact chunk-level discrete-event recurrence over all `g in 1..L`, eliminating non-divisible `L=20` mis-selection (`G=18 → G=1`) while keeping `Qwen3-8B` (`L=36`) at `G=1`.
- **Transitive Call-Graph ELF Static Zero-Alloc Verifier (`src/timelyrt/semantics/verifier.py`)**: Eliminated vacuous-truth passes on missing/stripped hot symbols or missing `readelf`/`objdump`, and upgraded to full `.text` disassembly BFS transitive call-graph closure catching multi-hop indirect `malloc`/`_Znwm`/`hipMalloc` behind `noinline` helpers; verified `ok=True` across all reachable local functions on real DCU-compiled `Qwen3-0.6B` & `Qwen3-8B` `libtimely_engine.so`.
- **Expanded `--verify-docs` Gate (`benchmarks/run_reproduction.py`)**: Added explicit per-concurrency vLLM ratio recomputation on `Qwen3-0.6B` Cold-Unique & Warm-Prefix rows and extended `forbidden` + backtick file-path existence scanning to `docs/timelyrt_k500sm_paper.md` and `docs/experiment_log.md`.
- Added standalone adversarial formal & negative-control unit tests (`test_model_agnostic_1p1d_granularity_discrete_event_search`, `test_elf_static_zero_alloc_transitive_closure_and_no_vacuous_truth`, plus 3 new negative controls in `test_verify_docs_structured.py`), rebuilt `docs/timelyrt_k500sm_paper.pdf`, and passed **63/63** tests + `--verify-docs` on both local and `node11-cf`.

### Iteration 51 — FV-Round 7 AST Tuple-Unpack Dimension Lowering & Rust/Python Host `R-2`/`R-7` Alignment (64/64 PASS)
- **AST Top-Level Tuple Unpacking & `CFG_*` Dimension Verification (`src/timely/ast_parser.py`, `src/timelyrt/semantics/translation_validator.py`)**: Supported top-level `(ast.Tuple, ast.List)` unpack constant assignments (`L, D, I, V, Hq, Hk, Dh = ...`) with strict `TimelyParseError` on length/target mismatch instead of silent drop, and added compile-time `[DimensionLoweringError]` checking emitted `CFG_L..CFG_DH` / `HCFG_*` against `l1.constants`. All 7 non-Qwen topologies now emit exact `CFG_L = 4; CFG_D = 512; CFG_DH = 64;` (verified with negative tamper test).
- **Zero-`panic!` Rust Host `R-2`/`R-7` (`src/timelyrt/backends/emit_host_rust.py`)**: Changed `RustSingleTableHost::submit` and `run_batch` to return `Result<..., &'static str>`, eliminated `panic!`, added strict empty/overlong/pool-cap/slot-availability checks + `rollback_slot()` atomic rollback on mid-batch failure, and verified in live `rustc -O` CPU-stub `r2_r7_test` mode (`verify_block_invariants() == true`).
- **Python Native & Wrapper Host `R-2`/`R-7` (`src/timelyrt/backends/emit_host_python.py`)**: Added whole-batch atomic pre-validation (`max_new_tokens >= 0`, non-empty, length cap, pool cap, free slots `>= len(prompts)`) BEFORE mutating any `req_status` or `free_blocks`, verified by `test_python_native_host_r2_r7_atomic_batch_validation`.
- Rebuilt `docs/timelyrt_k500sm_paper.pdf` (10 pages) and passed **64/64** tests (including `rustc -O` CPU-stub) + `--verify-docs` on both local and `node11-cf`.

### Iteration 52 — FV-Round 9 MoE/Hybrid Dimension Lowering, Multi-DCU `TP`/`EP` Placement Validation & Default Formal Entry (65/65 PASS)
- **MoE Dimension Lowering (`src/timelyrt/backends/emit_moe_cpp.py`, `src/timelyrt/semantics/translation_validator.py`)**: Aligned `emit_moe_ep2_engine_cpp` with `moe_ffn` AST op attributes and `NUM_EXPERTS`/`TOP_K`/`I_E` constants + `CFG_TP`/`CFG_EP`/`CFG_LOCAL_E = CFG_E / CFG_EP` (`static_assert(CFG_E % CFG_EP == 0)`), and enforced `[DimensionLoweringError]` on `CFG_E`/`CFG_TOPK` against both `l1.constants` and `moe_ffn` op attrs.
- **Hybrid C++ & HIP Dimension Lowering (`src/timelyrt/backends/emit_hybrid_cpp.py`, `src/timelyrt/driver.py`, `translation_validator.py`)**: Aligned both `emit_hybrid_kernels_hip` and `emit_hybrid_engine_cpp` with `LINEAR_NUM_K_HEADS`/`LINEAR_NUM_V_HEADS`/`LINEAR_KEY_DIM`/`LINEAR_VAL_DIM`/`CONV_WINDOW`, wired `emitted_hip=hip_src` into `validate_translation`, and enforced `[DimensionLoweringError]` on both `HCFG_*` (C++) and `HKRN_*` (HIP).
- **Multi-DCU `Placement(Shard)` Generalization & Validation (`src/timelyrt/backends/emit_multi_dcu_cpp.py`, `translation_validator.py`)**: Parameterized `emit_tp2_engine_cpp` `CFG_TP = tp_degree`, `ranks[CFG_TP]`, `comms[CFG_TP]`, and rank thread loops (`timely_tp_create_n`); extended `check_affine_and_placement` `weights_bytes` checks to all 3 `model_arch` (`qwen3_dense`, `qwen3_moe`, `qwen35_hybrid`), enforced `tp * ep <= num_devices`, divisibility (`Hq/Hk/I % tp == 0`, `NUM_EXPERTS % ep == 0`), and static `CFG_TP`/`CFG_EP`/`CFG_LOCAL_E` agreement (`[PlacementTypeError]`).
- **Default Formal Test Entry (`scripts/run_tests.py`)**: Added `"tests/formal"` to zero-arg default suite (`unit + checker + codegen + formal`), added `test_fv9_model_agnostic_moe_hybrid_and_4gpu_placement_lowering`, rebuilt `docs/timelyrt_k500sm_paper.pdf` (10 pages), and passed **65/65** tests + `--verify-docs` on both local and `node11-cf`.

### Iteration 53 — FV-Round 10 MoE/Hybrid Function-Body Parameterization, Static Body Verification & 7-Target Native `hipcc` Builds (65/65 PASS)
- **Full Arbitrary-`CFG_EP` MoE Runtime Body Parameterization (`src/timelyrt/backends/emit_moe_cpp.py`, `src/timelyrt/backends/emit_multi_dcu_cpp.py`)**: Replaced all remaining 2-rank hardcoded assumptions in `emit_moe_ep2_engine_cpp` (`EP2SubPlan` -> `EPSubPlan` with `send_cnt_peer[CFG_EP]` / `recv_cnt_peer[CFG_EP]` offset tables, `P_recv = CFG_EP * P` receive buffers, `build_ep_plan_all` multi-rank routing, `if constexpr (CFG_EP <= 1) return;` + multi-peer `ncclSend`/`ncclRecv` loops, `TimelyMoEHandle` `ranks[CFG_EP]`/`comms[CFG_EP]`/`devs[CFG_EP]`, `timely_moe_create_n(dev_ids, ndev, comm_cus)` + backwards-compatible `timely_moe_create`, and parameterized `timely_moe_repartition_cus` / `timely_moe_verify_parity` (`wgu_all[CFG_EP]`) / `timely_moe_bench_step`), plus `if constexpr (CFG_TP > 2)` array-bounds guard in `emit_multi_dcu_cpp.py`.
- **Full Hybrid HIP Kernel Body Parameterization (`src/timelyrt/backends/emit_hybrid_cpp.py`)**: Parameterized all 4 HIP kernels (`timely_hybrid_causal_conv1d_silu_{,_batched}_bf16` and `timely_hybrid_gated_deltanet_{,_batched}_bf16`) over `HKRN_CONV_K`, `HKRN_HK_LIN`, `HKRN_HV_LIN`, `HKRN_DK_LIN`, `HKRN_DV_LIN`, replacing all Qwen3.5-27B literals (`4`, `128`, `2048`, `4096`, `128 * 128`, `0.088388...f`) with strided `dk` loops (supporting `DK_LIN != DV_LIN`), `rsqrtf((float)HKRN_DK_LIN)`, and non-aliasing shared memory (`smem[32]` + `s_qscale, s_kscale, s_yscale, s_gexp, s_beta`).
- **Static Body Verification & 7-Target Real `hipcc` + Real DCU Parity (`src/timelyrt/semantics/translation_validator.py`, `tests/formal/test_model_agnostic_formal_verification.py`)**: Enforced compile-time static body checks (`[PlacementTypeError]` rejecting `ranks[2]`/`wgu_all[2]`/`peer = 1 - r` in MoE C++; `[AffineStrideError]` rejecting `row[2048/4096]`/`conv_w[c * 4]`/`* 128 * 128`/`sq[128]` in Hybrid HIP) with 5 new negative-control tamper tests. Verified real `hipcc` + `g++` native builds & `ctypes.CDLL` loads on `node11-cf` across all **7 targets** (`Qwen3-30B-A3B EP=2`, `Qwen3.5-27B Hybrid`, `CustomMoE-12L EP=4`, `CustomMoE-12L EP=1`, `CustomHybrid-16L 64/64/3`, `CustomHybrid-16L 64/128/5`, `Dense TP=4`) plus real DCU hardware numerical parity `diff = 0.0` (serial/bucketed/nb2) for both `Qwen3-30B-A3B EP=2` (2x K500SM) and `CustomMoE-12L EP=1` (1x K500SM via `timely_moe_create_n`). Passed **65/65** tests + `--verify-docs` + 10-page vector PDF rebuild.

### Iteration 54 — FV-Round 11 Cross-Target Python/Triton AST Symbol Binding, Backend-Agnostic Triton GeLU & Hybrid RoPE Bounds (66/66 PASS)
- **GeLU Triton Launcher Alignment & Backend-Agnostic `tanh` (`src/timelyrt/backends/emit_kernel_triton.py`)**: Aligned emitted launcher with `"gelu_mul" in ops` (`launch_fused_gelu_mul` + `launch_fused_act_mul` alias calling `timely_fused_gelu_mul_triton`, vs `launch_fused_silu_mul` for SiLU), eliminating the unbound `timely_fused_silu_mul_triton` `NameError` on GeLU models; additionally replaced CUDA-only `tl.extra.cuda.libdevice.tanh` with backend-agnostic `2.0 * tl.sigmoid(clamp(2*z, -20, 20)) - 1.0` caught during live HCU Triton 3.6 execution (`max_abs_diff = 0.000000` vs PyTorch on `node11-cf` DCU 0!).
- **Static Python/Triton AST Syntax & Unbound-Global Validator (`src/timelyrt/semantics/translation_validator.py`)**: Added full LEGB scope analyzer `_check_python_ast_symbol_bindings()` in `validate_translation` over both `emitted_py` and `emitted_triton`, rejecting any syntax error or unbound global `ast.Name(Load)` with `[CrossTargetSymbolError]`.
- **Hybrid `ROTARY_DIM` / `ROPE_THETA` Lowering & Unconditional Bounds (`src/timelyrt/backends/emit_hybrid_cpp.py`, `src/timelyrt/semantics/translation_validator.py`)**: Replaced hardcoded `rotary_dim = 64` / `rope_theta = 10000000.0` with `int(mc.get("ROTARY_DIM", min(64, Dh)))` and `float(mc.get("ROPE_THETA", 10000000.0))` plus `static_assert(ROT_DIM > 0 && ROT_DIM <= DH && (ROT_DIM % 2 == 0))` in both C++ and HIP, and enforced `[DimensionLoweringError]` (for explicit `ROTARY_DIM`/`ROPE_THETA`) + unconditional `[AffineStrideError]` bounds checks (`0 < ROT_DIM <= DH` and even) in `validate_translation`.
- **Verification**: Added `test_fv11_cross_target_ast_symbol_binding_and_hybrid_rope_bounds` (positive + 7 negative controls), verified real `hipcc`+`g++` native builds & `ctypes.CDLL` loads on `node11-cf` for `SmallHeadHybrid-8L` (`Dh=32, ROTARY_DIM=16` & default-clamped `32`), verified live DCU Triton `launch_fused_gelu_mul` (`max_abs_diff = 0.000000`), rebuilt 10-page vector PDF, and passed **66/66** tests + `--verify-docs` on both local and `node11-cf`.

### Iteration 55 — FV-Round 12 Dual-Latent MLA, Reordered GEMMs, Non-Commutative `silu_mul`/`gelu_mul` & `scripts/` Doc Gate (67/67 PASS)
- **Strict Canonical GEMM Merging (`src/timelyrt/passes/t_fusion.py`)**: Restricted `mgroup == "qkv"` merging strictly to full 3-way `{"q_proj", "k_proj", "v_proj"}` reordered into canonical `[Q, K, V]` order (preventing dual-latent MLA `q_lat != kv_lat` from mis-merging 2-way `[k_proj, v_proj]` into `qkv_proj`, while supporting out-of-order QKV statements), and restricted `mgroup == "gate_up"` merging strictly to canonical `("gate_proj", "up_proj")` whose downstream `silu_mul`/`gelu_mul` consumers match ordered `(g_out, u_out)`.
- **Non-Commutative `silu_mul`/`gelu_mul` & Unfused K/V Store Fidelity (`src/timelyrt/backends/emit_host_cpp.py`, `src/timelyrt/backends/emit_kernel_hip.py`)**: Replaced unordered `set(...) == set(...)` with ordered `list(...) == list(...)` for fused GateUp+SiLU, added separate-buffer `timely_unfused_gelu_mul_sep_bf16` in both HIP and C++ emitters (preserving exact operand order for `silu_mul(u, g)`, `silu_mul(g, g)`, and `gelu_mul(u, g)` with distinct SHA-256), ensured `has_unfused_qk_rope` emits unfused RoPE/KV-store HIP kernels whenever `not qkv_merged`, and aligned `k_store`/`v_store` in the unfused `sub_ops` fallback with `sym_role.get(src_sym)`.
- **Expanded `verify_docs()` Path Gate (`benchmarks/run_reproduction.py`, `tests/unit/test_verify_docs_structured.py`)**: Added `scripts` to the backtick file-existence regex `(?:src|benchmarks|tests|logs/results|docs|scripts)` with Negative Control 6 testing dead `scripts/` paths.
- **Verification**: Added `test_fv12_dual_latent_mla_reordered_gemms_and_noncommutative_act_mul`, verified real `hipcc`+`g++` native builds & `ctypes.CDLL` loads on `node11-cf` for `MLASynth-13L`, `gelu_mul(u, g)`, and `silu_mul(u, g)` (`20.9–21.2 s`), rebuilt 10-page vector PDF, and passed **67/67** tests + `--verify-docs` on both local and `node11-cf`.

### Iteration 56 — FV-Round 13 Cross-Target C++↔HIP Kernel Binding/Arity Gate, Arbitrary-`Dh` Unfused Kernels & `docs_root` Verification (68/68 PASS)
- **Cross-Target C++↔HIP Kernel Binding & Arity Validator (`src/timelyrt/semantics/translation_validator.py`, `src/timelyrt/backends/emit_kernel_hip.py`, `src/timelyrt/driver.py`, `src/timelyrt/backends/emit_host_cpp.py`)**: Added `_check_cpp_hip_kernel_bindings()` parsing all HIP `__global__ void K(...)` definitions and all C++ `hipLaunchKernelGGL(K, ...)` calls (`[CrossTargetSymbolError]` on undefined kernel or arity mismatch). Passed `host_ir` into `emit_hip_kernels()`, emitted both fused & `_sep_bf16` activation kernels for SiLU/GeLU (fixing dual-branch MLPs & multi-DCU `--timeof-policy no_fusion`/`mid_chain_k`), and also closed 2 extra missing-kernel paths automatically caught by the new validator (`Gemma4Norm`/`ParallelAttnFFN`/`DualBranchMLP` `timely_residual_add_bf16` and `duplicate_k_to_v_store` `timely_unfused_*`).
- **Multi-DCU Non-Commutative `act_mul` Order Preservation (`src/timelyrt/backends/emit_multi_dcu_cpp.py`)**: Tracked ordered `(act_in0_role, act_in1_role)` of `silu_mul`/`gelu_mul` in `_inspect_multi_ir` so unmerged `(u, g)` / `(g, g)` writes the exact gate/up weight slabs into `out_gu[0..I)` and `out_gu[I..2*I)` on both `TP` and `1P1D`, and aligned `fuse_res_norm` with `rms_norm` in `fused_ops`.
- **Arbitrary-`Dh` Unfused Head-Norm / RoPE / KV-Store Kernels (`src/timelyrt/backends/emit_kernel_hip.py`, `src/timelyrt/semantics/translation_validator.py`)**: Replaced hardcoded `tid + 64` in `timely_unfused_head_norm_bf16`, `timely_unfused_rope_inplace_bf16`, and `timely_unfused_kv_store_bf16` with general strided loops over arbitrary even `Dh > 0`, and added `_check_hip_unguarded_dh128_strides()` (`[AffineStrideError]` on any unguarded `tid + 64`).
- **Hardened `verify_docs()` & Architecture Sync (`benchmarks/run_reproduction.py`, `docs/architecture.md`, `README.md`, `tests/unit/test_verify_docs_structured.py`)**: Included `docs/architecture.md` in `doc_scan_list`, fixed file-existence checks to validate strictly against `docs_root / rel` (with Negative Controls 7–8), updated `docs/architecture.md` (zero-PyTorch `TimelyPythonNativeHostEngine`, `tests/formal/`, M3 formal verification, PCIe Gen4 calibration) and `README.md` (`68 tests`).
- **Real DCU Verification**: Added `test_fv13_cpp_hip_kernel_bindings_unfused_dh_and_multi_dcu_act_mul`; verified real `hipcc`+`g++` native builds & `ctypes.CDLL` loads on `node11-cf` for `Qwen3-8B TP=2 no_fusion` (`20.1 s`), `Single-DCU DualBranchMLP-6L` (`21.1 s`), `Dual-Latent MLA Dh=64` (`21.2 s`), and `Dh=256` (`21.3 s`); verified live DCU `Dh=64` and `Dh=256` unfused HeadNorm+RoPE+KV-store numerical parity **`0.00000` diff & `0` canary OOB**; rebuilt 10-page vector PDF and passed **68/68** tests + `--verify-docs` on both local and `node11-cf`.

### Iteration 57 — FV-Round 14 Non-Qwen Extra-Weight Lifecycle, SSA Generic GEMM Dims, Physical Scratch Alias Protection & E2E `.safetensors` Parity (69/69 PASS)
- **Full Non-Qwen Extra-Weight Lifecycle & L2 Accounting (`src/timelyrt/passes/host_kernel_coplan.py`, `src/timelyrt/backends/emit_host_cpp.py`, `src/timelyrt/semantics/translation_validator.py`)**: Added shared `infer_dense_layer_extra_specs()` deriving every extra 1D norm / 2D GEMM weight and exact `(N_dim, K_dim)`. Wired `load_extra_weight()` (4-candidate key lookup, throwing on missing), `pack_inplace` (2D GEMMs only; 1D norms never packed), `prewarm_gemm_plans`, `hipFree` on destroy, `CFG_HAS_POST_NORM` gating, `working_mem_bytes` extra-act accounting, and synchronized `L2MemoryPlan.weights_bytes` / `scratch_bufs` + `_check_cpp_layer_weight_inits()` (`[CrossTargetSymbolError]` on any uninitialized `lw.<field>`).
- **SSA Generic `compute_gemm` Dims, Cross-Layer Norm Guard & Physical Region-B/C Alias Protection (`src/timelyrt/backends/emit_host_cpp.py`, `src/timelyrt/semantics/translation_validator.py`)**: Replaced hardcoded `(CFG_D, CFG_D)` on generic `compute_gemm` with SSA producer/consumer-derived `(N_dim, K_dim)` (`CFG_I`, `CFG_D`, `CFG_HQ*CFG_DH`, `CFG_HK*CFG_DH`) + `_check_cpp_buffer_stride_compat()` (`[AffineStrideError]`); fixed `effective_cross_res` to require trailing `fuse_with_next_norm`; and upgraded `_buf_still_live` with physical Region-B/C alias sets under interval scratch packing (catching & eliminating `act_down_out` overwriting live `act_norm` in `DualBranchMLP`).
- **`__global__ __launch_bounds__(...) void` Parsing (`src/timelyrt/driver.py`, `src/timelyrt/semantics/translation_validator.py`)**: Extended both `_emit_separate_kernel_bridge` and `_parse_hip_global_kernels` regexes to accept optional `__launch_bounds__(...)` between `__global__` and `void`.
- **Real `.safetensors` End-to-End DCU Execution & PyTorch Parity (`node11-cf`)**: Compiled and executed REAL `timely_engine_create` (with HIP Graph precapture + Packed-B MMAC) + `timely_engine_submit` + `timely_engine_step` on real temporary `.safetensors` checkpoints for all 3 non-Qwen architectures against independent PyTorch references: **`Gemma4Norm` 4-norm GeLU `8/8` EXACT (`host_allocs=0, blas_allocs=0`)**, **`Dual-Latent MLASynth` `8/8` EXACT (`host_allocs=0, blas_allocs=0`)**, and **`DualBranchMLP (D=512, I=1536)` `8/8` EXACT (`host_allocs=0, blas_allocs=0`)**. Added `test_fv14_extra_weight_lifecycle_gemm_dims_and_launch_bounds`, rebuilt 10-page vector PDF, and passed **69/69** tests + `--verify-docs` on both local and `node11-cf`.

### Iteration 58 — FV-Round 15 Full 5-Backend EUF Translation Validation & Multi-DCU/MoE/Hybrid SSA Lowering (70/70 PASS)
- **Full 5-Backend EUF Equivalence Gate (`src/timelyrt/semantics/translation_validator.py`)**: Extended EUF Symbolic Term-Graph Translation Validation (`T_L1 === T_emitted` and `S_L1 === S_emitted`) from `single_dense` to **ALL 5 C++20/HIP backends** (`single_dense`, `tp_overlap` checking BOTH `run_nb1` and `run_nb2`, `pd_stream` checking `run_decode_token` / `run_decode_batch` / `timely_1p1d_prefill_and_transfer_g`, `qwen3_moe` checking compiled `exec_ssa_layer_step`, and `qwen35_hybrid` checking BOTH `hybrid_full_layer` and `hybrid_linear_layer` across prefill & decode with `RecState`/`ConvState` binding). Every backend records its target tag in `tv.checked_targets`, reduces `ncclAllReduce`/EP `AllToAll` as semantic sharding identity/aggregation, and strictly rejects tampered C++ or dropped custom ops with `[EUFEquivalenceError]`.
- **Real SSA Dataflow Lowering Across TP, 1P1D, MoE & Hybrid**:
  - Shared `inspect_ssa_edges()` (`src/timelyrt/passes/host_kernel_coplan.py`) + `tp`-aware `infer_dense_layer_extra_specs(..., tp=tp)` (replicated 1D norms vs TP-sharded 2D GEMMs).
  - `src/timelyrt/backends/emit_multi_dcu_cpp.py` (`TP=2/4` & `1P1D`): lowers `normal`/`swap`/`dup_k`/`dup_v` KV store modes (`run_qk_rope_kv`), `paged_attn` `(k_read, v_read)` binding, `res2_reads_orig_h` (`act_res_mid` + `run_res_norm_out` across both `run_nb1` and staggered `run_nb2` microbatches), and `Gemma4Norm` 4-norm extra 1D weight load/execute/free (`post_attn_norm`, `pre_ffn_norm`, `post_ffn_norm`).
  - `src/timelyrt/backends/emit_moe_cpp.py` (`qwen3_moe`): emits real compiled `MoERank::exec_ssa_layer_step(...)` honoring `kv_mode`, `attn_k/v`, `res2_reads_orig_h`, and `has_qknorm` while preserving exact `0.000000` 128-expert 2-DCU CPU FP32 parity.
  - `src/timelyrt/backends/emit_hybrid_cpp.py` (`qwen35_hybrid`): adds `kv_dup_mode` (`0/1/2`) to `timely_hybrid_full_qk_rope_kv_bf16`, out-of-place `timely_hybrid_res_rms_norm_1p_out_bf16`, and independent `full_res2_orig_h` / `lin_res2_orig_h` + `attn_k/v` lowering in both prefill and decode.
- **Native DCU Verification (`node11-cf`)**: Compiled natively (`build_native=True`, `hipcc`+`g++`) and loaded via `ctypes.CDLL` all 4 mutated/extended engines (`tp_gemma_dupk_res` `6.91 s`, `pd_gemma_dupk_res` `18.37 s`, `moe_dupk_res` `18.64 s`, `hyb_swap_res` `19.87 s`), verified real 2x DCU MoE parity (`serial=0.000000`, `bucket=0.000000`, `nb2=0.000000`), added `test_fv15_all_backends_euf_equivalence_and_ssa_mutation_fidelity`, rebuilt 10-page vector PDF, and passed **70/70** tests + `--verify-docs` on both local and `node11-cf`.
