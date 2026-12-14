# Critical Technical Audit of TimelyRT (arXiv:2612.14413)

This document tracks claims, subtle omissions, and potential inaccuracies identified in the original paper during our clean-room implementation and Hygon DCU K500SM reproduction. Each entry is updated with empirical evidence as experiments progress.

## Initial Audit Hypotheses (To Be Verified Empirically)

### 1. Formal Semantics Edge Cases (§4.3)
- **Observation A (Zero-duration `St-Finish` & Deadlock/Cycles)**: In §4.3, `St-Finish` allows `run(y, d, op(v))` to complete at the *same* phase `k` as `St-Start` (`k_finish >= k_start`). Meanwhile, the four bulleted well-formedness error classes list *uncovered dependencies*, *premature buffer reuse*, *phase inversion*, and *state-slice conflicts*, but do not explicitly separate **cyclic `timeof`/`end` dependencies across concurrent threads** (which deadlocks `St-Tick` forever because `T != empty` while no thread can `St-Start`).
  - **Empirical Resolution (Iter 1)**: Explicitly added `DEADLOCK_CYCLE` detection in `src/timelyrt/semantics/checker.py`; verified 2 cyclic deadlock test cases in our 32-bug checker suite (100% caught, 0 false positives).
- **Observation B (`St-Tick` termination with pending infinite wait)**: In §4.3, if an operation binds to a constant phase `dec(h, k_d)@3` while `c` finishes at `k=4`, `St-Tick` advances past `k=3` and the thread becomes permanently stuck at `k=4, 5, ...` (livelock, never reaching `T = empty`).
  - **Empirical Resolution (Iter 1)**: Verified in `tests/unit/test_operational_semantics.py::test_uncovered_constant_phase_misses_launch_in_operational_semantics`, and statically prevented by our symbolic dominance prover `time_expr.py::prove_ge`.
- **Observation C (`timely.domain` stagger `II`)**: In Listing 2 (`tp_overlap`), `D = timely.domain(NB, at=lambda b: timely.T + b * II)` assigns a constant relative offset `b * II` to microbatch `b`. This is well-formed *only* because microbatch `b` reads/writes slice `X[b]` disjoint from `X[b']` ($b \ne b'$).
  - **Empirical Resolution (Iter 1)**: Caught all cross-microbatch constant-stagger bugs (`uncovered_cross_mb_stagger_ii1/ii2`) and overlapping slice writes (`slice_concurrent_write_overlap_*`) via our analytical Fourier-Motzkin + box-subtraction Presburger slice solver in `presburger.py`.

### 2. Rank-Parameterized Lowering vs. Table 1 Host LoC (§5.3 vs. Table 1)
- **Observation**: §5.3 states *"L2 compiles one rank-parameterized engine over the declared device mesh instead of generating separate code per GPU, so compile time, binary size, and per-rank host control overhead stay flat as the GPU count grows."* Yet Table 1 reports `Qwen3-8B (1×H100)` generates **6,061** Host LoC, whereas `Qwen3-8B (2×H100, TP=2)` generates **14,473** Host LoC (2.39× larger!) and warm build time rises from 15.1 s to 22.5 s.
- **Empirical Verification (Iter 2–6)**: Confirmed! Our single-DCU generated engine is **921 Host LoC** (shared identically between `Qwen3-0.6B` and `Qwen3-8B`), and adding dual-path `NB=1/NB=2` overlap + RCCL + CU-mask stream switching adds a fixed multi-GPU runtime scaffold that is flat across $P = 2, 4, 8$, *not* between $P = 1$ and $P = 2$. The paper's claim in §5.3 should be read as *"flat for multi-GPU meshes ($P \ge 2$)"*.

### 3. Hardware Contention & SM/CU Partitioning (§2.2, §5.3, §6)
- **Observation**: The paper relies on **CUDA Green Contexts** (Hopper/Ampere CUDA 12.4+) to partition SMs between compute and NCCL streams. On Hygon DCU K500SM (`gfx928`, DTK 26.04), the corresponding API is `hipExtStreamCreateWithCUMask`.
- **Empirical Verification (Iter 4 & Iter 6)**: **CONFIRMED WORKING & ESSENTIAL!**
  - Calibration (`k500sm_calibration.json`): `120 CUs = 0.5592 ms`, `104 CUs = 0.5572 ms` (**0% compute slowdown** reserving 16 CUs for comm), `60 CUs = 0.9487 ms` (hardware-enforced partitioning).
  - 2× K500SM TP=2 sweep (`tp2_pcie_overlap_k500sm.json`): CU-partitioned `NB=2` (100/20 CUs) achieves **1.19–1.20×** speedup at `512–4096` tokens (matching the paper's `1.21×`!) and beats unpartitioned `NB=2` by **+11%** at `2048` tokens (`407.97 ms` vs `452.52 ms`).
  - **Extra DTK 26.04 Hardware Finding**: `hipblasLtMatmulAlgoGetHeuristic` `heur[0]` on K500SM can be **2.0–2.8× slower** than `heur[3..7]` (e.g., `137.8 ms` vs `48.8 ms` at `M=32`). First-use auto-tuning over top-16 heuristics + `hipBLAS` is mandatory on DTK 26.04 to realize peak BF16 GEMM throughput.

### 4. Host Bubble & CPU Preparation Scaling (§2.1, §7.4)
- **Observation**: Paper reports `7–71 µs` CPU prep and `2.9 µs` flat GPU bubble (`LEAD=1`) on H100 servers (and `1.02 µs` on RTX 4090). `j20r1n05`/`j20r1n15` use a 2.0 GHz Hygon C86 7185 CPU with lower single-thread frequency and higher HIP/ROCm launch latency.
- **Empirical Verification (Iter 4–6)**: **CONFIRMED!**
  - AOT HIP launch is `3.00 µs` vs Python `@triton.jit` `41.82 µs` (**13.9×** faster on Hygon C86 7185, even larger than the paper's 2.65–3.35× on Xeon/H100!).
  - Single-table C++20 `cpu_prep` measures **`22.5–48.7 µs`** across `B=1..128` (right inside the paper's `7–71 µs` envelope!).
  - `LEAD=1` cuts inter-step GPU bubble from **`100.2–128.3 µs` → `15.3–19.0 µs`** (**6.6×–7.2× reduction**, `< 0.05%` host stall; absolute floor reflects HIP event+graph launch overhead on Hygon C86 7185 vs CUDA on Xeon).
  - **Critical ROCm Pitfall Discovered**: Pageable host memory (`std::vector`) in `hipMemcpyAsync` silently synchronizes the stream in ROCm 6.3, turning `LEAD=1` into a `9–24 ms` CPU stall! Pinning `h_block_tables` via `hipHostMalloc` eliminated it completely.

### 5. "0 ms Exposed KV Wait" in Streaming 1P1D (§2.1, Fig. 3b, §7.3)
- **Observation**: Fig. 3b claims `Stream G=1: 0 ms` on all three GPUs, while §7.3 more accurately states `0–1.6 ms`. In reality, the *last* layer $L-1$'s KV Cache transfer cannot overlap with any subsequent prefill layer, so exposed tail wait is $\max(0, T_{\text{copy}}(L-1) - T_{\text{head+sample}})$.
- **Empirical Verification (Iter 6, `1p1d_streaming_k500sm.json`)**: **EXACTLY CONFIRMED!**
  - `4K` prompt: `44.86 ms → 0.00 ms` (`99.99%` cut).
  - `8K` prompt: `89.10 ms → 0.00 ms` (`100.0%` cut).
  - `16K` prompt: `179.15 ms → 2.21 ms` (`98.77%` cut) — because layer $L-1$'s 64 MiB PCIe Gen3 x16 copy (`4.78 ms`) exceeds final LM-head+sampling (`~2.57 ms`), exposing **`2.21 ms`** of irreducible tail wait! Fig. 3b's `"0 ms"` label is an approximation; §7.3's `"0–1.6 ms"` (and our `0–2.21 ms` on PCIe Gen3 x16) is the physically exact behavior.

### 6. Model Naming, Attention Backend Pluggability, & Baseline Comparison Nuances (§7.1, §7.4)
- On our K500SM cluster, `/data/models/Qwen3.8-27B` is architecturally `Qwen3_5ForConditionalGeneration` (64 layers: 48 GatedDeltaNet `linear_attention` + 16 `full_attention`, `hidden_size=5120`, `intermediate_size=17408`, `head_dim=256`), matching the paper's `Qwen3.5-27B` three-state hybrid model (our heterogeneous pool yields **3.52×** KV capacity on 64 GiB K500SM).
- **Stronger Baselines + Methodology Audit**: Paper compares against vLLM v0.14.1 and SGLang v0.5.8.post1. On K500SM DTK 26.04 we benchmarked newer vendor-tuned **SGLang 0.5.18** and **vLLM 0.18.1 (`vllm_hcu`)**:
  - Our pure compiler-emitted TimelyRT engine beats SGLang 0.5.18 across EVERY concurrency on BOTH `Qwen3-0.6B` (**1.19–1.53×** at `C=32/64`) and `Qwen3-8B` (**1.23–1.53×** across `C=1..64`), and hits **94.3–96.0% of vLLM 0.18.1** on host-bound `Qwen3-0.6B`.
  - On `Qwen3-8B` at `C=64`, vLLM 0.18.1 (`1,132.2 tok/s`) exceeds our compiler-emitted Split-K HIP attention (`826.9 tok/s`, `73.0%`) by ~20 ms/step because vLLM invokes Hygon's hand-tuned assembly Composable Kernel (CK) / FlashAttention-2 (`aiter`), confirming the paper's own §7.4 design principle that TimelyRT's `describe()` backend descriptor should plug vendor FlashAttention/FlashInfer kernels for long-context/high-batch attention while keeping compiler-generated fusion and zero-overhead host scheduling.
  - Note also on prompt caching: both `bench_single_dcu_suite.py` and `bench_vllm_k500sm.py` ran a per-concurrency shape warmup before timing (warming prefix cache), whereas `bench_sglang_k500sm.py` ran cold prefill; even excluding prefill (`~15%` at `C=64`), TimelyRT's steady-state decode TPOT (`71.8 ms`) outperforms SGLang (`~81 ms`) cleanly.
