# Critical Technical Audit of TimelyRT (arXiv:2612.14413)

This document tracks claims, subtle omissions, and potential inaccuracies identified in the original paper during our clean-room implementation and Hygon DCU K500SM reproduction. Each entry is updated with empirical evidence as experiments progress.

## Initial Audit Hypotheses (To Be Verified Empirically)

### 1. Formal Semantics Edge Cases (§4.3)
- **Observation A (Zero-duration `St-Finish` & Deadlock/Cycles)**: In §4.3, `St-Finish` allows `run(y, d, op(v))` to complete at the *same* phase `k` as `St-Start` (`k_finish >= k_start`). Meanwhile, the four bulleted well-formedness error classes list *uncovered dependencies*, *premature buffer reuse*, *phase inversion*, and *state-slice conflicts*, but do not explicitly separate **cyclic `timeof`/`end` dependencies across concurrent threads** (which deadlocks `St-Tick` forever because `T != empty` while no thread can `St-Start`). Our static checker must explicitly include cycle/deadlock detection.
- **Observation B (`St-Tick` termination with pending infinite wait)**: In §4.3, if an operation binds to a constant phase `dec(h, k_d)@3` while `c` finishes at `k=4`, `St-Tick` advances past `k=3` and the thread becomes permanently stuck at `k=4, 5, ...` (livelock, never reaching `T = empty`). Proving progress statically requires showing that for every `op(x)@t`, `t` symbolically dominates `max_i timeof(x_i)` under *arbitrary* non-negative durations $\Delta \ge 0$.
- **Observation C (`timely.domain` stagger `II`)**: In Listing 2 (`tp_overlap`), `D = timely.domain(NB, at=lambda b: timely.T + b * II)` assigns a constant relative offset `b * II` to microbatch `b`. This is well-formed *only* because microbatch `b` reads/writes slice `X[b]` disjoint from `X[b']` ($b \ne b'$). Any cross-microbatch data dependency under constant `II` would be an uncovered dependency bug — our Presburger slice checker + dependency checker must catch that!

### 2. Rank-Parameterized Lowering vs. Table 1 Host LoC (§5.3 vs. Table 1)
- **Observation**: §5.3 states *"L2 compiles one rank-parameterized engine over the declared device mesh instead of generating separate code per GPU, so compile time, binary size, and per-rank host control overhead stay flat as the GPU count grows."* Yet Table 1 reports `Qwen3-8B (1×H100)` generates **6,061** Host LoC, whereas `Qwen3-8B (2×H100, TP=2)` generates **14,473** Host LoC (2.39× larger!) and warm build time rises from 15.1 s to 22.5 s.
- **Likely cause**: Dual-path code generation (`NB=1` + staggered `NB=2` streams, partitioned contexts, RCCL/NCCL communicator bootstrap, and sync-free switching) adds roughly 2× host runtime boilerplate — independent of rank count `P` (so flat in `P=2, 4, 8`), but *not* flat when transitioning from 1-GPU to multi-GPU overlap! We will inspect our own generated Host LoC across `P=1, 2, 4` to verify exact scaling.

### 3. Hardware Contention & SM/CU Partitioning (§2.2, §5.3, §6)
- **Observation**: The paper relies on **CUDA Green Contexts** (Hopper/Ampere CUDA 12.4+) to partition SMs between compute and NCCL streams. On Hygon DCU K500SM (`gfx928`, DTK 26.04), the corresponding API is `hipExtStreamCreateWithCUMask`.
- **Key question to verify empirically**: Does `hipExtStreamCreateWithCUMask` actually isolate compute CUs and RCCL communication CUs on K500SM without degrading hipBLAS GEMM efficiency, and what is the real crossover token count (`NB=1` vs `NB=2`) on K500SM's 120 CUs + PCIe Gen3 x16?
- **Empirical Verification (Iter 4)**: **CONFIRMED WORKING!** On K500SM (`1024×4096×4096` BF16 GEMM), `120 CUs = 0.5592 ms`, `104 CUs = 0.5572 ms` (**0% slowdown** when dedicating 16 CUs to comm), and `60 CUs = 0.9487 ms` (proving genuine hardware CU masking). Also measured AOT HIP launch = `3.00 µs` vs Python `@triton.jit` = `41.82 µs` (**13.9×** faster on Hygon C86 7185, even larger than the paper's 2.65–3.35× on Xeon/H100!).

### 4. Host Bubble & CPU Preparation Scaling (§2.1, §7.4)
- **Observation**: Paper reports `7–71 µs` CPU prep and `2.9 µs` flat GPU bubble (`LEAD=1`) on H100 servers (and `1.02 µs` on RTX 4090). Note that `j20r1n05`/`j20r1n15` use a 2.0 GHz Hygon C86 7185 CPU with lower single-thread frequency than H100 Xeon/EPYC hosts, AND HIP kernel launch / event latency differs from CUDA.
- **Hypothesis**: Absolute microseconds will scale with Hygon C86 7185 + HIP driver overhead, while the *relative* speedup of TimelyRT single-table C++20 + `LEAD=1` over Python-scheduled vLLM/SGLang should be **equal or even larger** on K500SM!

### 5. "0 ms Exposed KV Wait" in Streaming 1P1D (§2.1, Fig. 3b, §7.3)
- **Observation**: Fig. 3b claims `Stream G=1: 0 ms` on all three GPUs, while §7.3 more accurately states `0–1.6 ms`. In reality, the *last* layer $L-1$'s KV Cache transfer cannot overlap with any subsequent prefill layer (only with final RMSNorm + LM Head + sampling), so exposed tail wait is $\max(0, T_{\text{copy}}(L-1) - T_{\text{head+sample}})$, which is non-zero whenever per-layer KV transfer over PCIe exceeds LM-head+sampling time (especially on 16K prompts over PCIe Gen3 x16!). We will measure this exact tail wait on 2× K500SM.

### 6. Model Naming & Baseline Comparison Nuances (§7.1)
- On our K500SM cluster, `/data/models/Qwen3.8-27B` is architecturally `Qwen3_5ForConditionalGeneration` (64 layers: 48 GatedDeltaNet `linear_attention` + 16 `full_attention`, `hidden_size=5120`, `intermediate_size=17408`, `head_dim=256`), matching the paper's `Qwen3.5-27B` three-state hybrid model.
- Paper compares against vLLM v0.14.1 and SGLang v0.5.8.post1; on K500SM DTK 26.04 we have newer DTK-optimized vLLM (`0.18.1` / `0.21.0`) and SGLang (`0.5.10` / `0.5.18`), which is an even stronger bar for baselines!
