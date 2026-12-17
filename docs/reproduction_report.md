# TimelyRT (`arXiv:2612.14413`) Full Reproduction Report on Hygon DCU `K500SM_AI`

This report documents the complete, first-principles reproduction of **TimelyRT** (*Compiling Explicit-Time Inference Engines for LLMs*, `arXiv:2612.14413`) on real **Hygon DCU `K500SM_AI`** hardware (`gfx928:sramecc+:xnack-`, 120 CUs, 63.98 GiB HBM2e, PCIe Gen4 x16 [`16.0 GT/s × 16` via sysfs; `13.46 GB/s` cross-root NUMA P2P DMA], DTK `26.04`). Every metric in this report is strictly verified against committed JSON artifacts in `logs/results/` (with zero unmeasured `~` estimates in tables and 100% file-path existence checks) by `python3 benchmarks/run_reproduction.py --verify-docs`.

---

## 1. Hardware Platform, Power Topology & Verified Calibration

All measurements explicitly respect the physical power and PCIe topology of the cluster:
- **`node11-cf HCU 0` & `node12-cf HCU 0`**: `300 W` TDP (`63.98 GiB` HBM2e). Used for **all** single-DCU 3-way comparisons (TimelyRT, SGLang `0.5.18`, vLLM `0.18.1`), Fig. 13c `19.7 GiB` 3-way tight-VRAM overload, Hybrid `Qwen3.5-27B` runs, and the heterogeneous-power `1P1D` Prefill rank.
- **`node11-cf HCU 2 + HCU 3`**: symmetric `100 W` TDP P2P pair. Used for all `TP=2`, `MoE EP=2`, and **Fig. 12 symmetric `100 W` `Colocated TP=2` vs `1P1D` mixed-traffic** benchmarks.
- **Heterogeneous `1P1D` Supplement**: `node11-cf HCU 0` (`300 W` Prefill) $\to$ `node11-cf HCU 2` (`100 W` Decode) (`logs/results/1p1d_streaming_k500sm.json`).
- **Physical PCIe Link Verification (`sysfs`)**: `/sys/bus/pci/devices/0000:{04,27,43,63}:00.0/current_link_speed` and `current_link_width` report **`16.0 GT/s PCIe x16`** (PCIe Gen4 x16) on all 4 devices; cross-root/3-hop NUMA P2P DMA throughput measures **`13.46 GB/s`** (`59.4 µs` at 64 KiB).

Verified real-hardware microbenchmark calibration (`logs/results/k500sm_calibration.json`, 300W `HCU 0` / `HCU 0 → 2` P2P):
- **HBM2e copy bandwidth (256 MiB)**: **`746.43 GB/s`** (pure `uint4` read ceiling measured at `834.1 GB/s`)
- **BF16 Matrix-Core GEMM peak (`4096×12288`, `M=1024`)**: **`97.11 TFLOP/s`**
- **PCIe Gen4 x16 (`16.0 GT/s × 16`) cross-root NUMA P2P bandwidth (256 MiB)**: **`13.46 GB/s`**
- **PCIe P2P small-packet latency (64 KiB)**: **`59.4 µs`**
- **HIP kernel launch overhead**: **`3.00 µs`** (`hip_launch_us = 2.999 µs`) vs Triton Python dispatch **`41.82 µs`**

---

## 2. Compiler Architecture, Route-B `gfx928` Kernels, Table 1 Porting Effort & Fig. 14a $O(L)$ Scaling (§3–§6, §7.5)

The TimelyRT compiler is structured into 4 cleanly separated stages with full L1 $\to$ L2 $\to$ L3 $\to$ backend IR alignment (zero hardcoded template shortcuts, zero `libtorch` / `vllm_hcu` / `aiter` runtime dependencies):
1. **Explicit-Time Frontend (`src/timely/ast_parser.py`, `src/timelyrt/ir/l1_domain.py`)**: Parses user `@timely.func`, `@timely.flow`, `@timely.schedule`, `.at(t)`, `timeof(...)`, and per-axis `State` layouts directly from Python AST.
2. **Static Well-Formedness Checker (`src/timelyrt/semantics/checker.py`, `src/timelyrt/semantics/time_expr.py`, `src/timelyrt/semantics/presburger.py`, `src/timelyrt/semantics/operational.py`)**: Verifies symbolic causal dominance, lifetime safety, phase monotonicity, Presburger slice non-overlap/initialization, and deadlock freedom. Catches **32/32 (`100%`)** injected concurrency bugs across all 4 bug classes with **0 false positives** (`tests/checker/test_wellformedness_suite.py`).
3. **AST-Driven L2/L3 Optimizer (`src/timelyrt/passes/lower_l1_to_l2.py`, `src/timelyrt/passes/t_fusion.py`, `src/timelyrt/passes/collective_opt.py`, `src/timelyrt/passes/cost_model.py`, `src/timelyrt/passes/host_kernel_coplan.py`, `src/timelyrt/passes/lower_l2_to_l3.py`, `src/timelyrt/semantics/verifier.py`)**: Lowers actual `@timely.func` AST ops into `L2` and `L3HostIR.layer_blocks`; performs `timeof`-respecting fusion (`362 → 146` launches on Dense 8B; **`240` merged GEMM launches saved/step** on Hybrid 27B), cross-stream `all_reduce -> event -> fused_residual_add_rms_norm` handoff annotations, exact physical HBM co-planning (Hybrid L2 `memory_plan` predicts `50.096 GiB` weights / `52,852` KV tokens at `58.86 GiB`, matching runtime `50.15 GiB` / `50,240` KV), hardware-calibrated schedule ranking, and L3 zero-allocation verification.
4. **Multi-Target Pure-Library Backends & Route-B Standalone `gfx928` Kernels**:
   - **Standalone `gfx928` Packed-B MMAC GEMM & Head-First GQA Decode (`src/timelyrt/backends/emit_kernel_hip.py`, `src/timelyrt/backends/emit_host_cpp.py`)**: Informed by `gfx928/gfx936` ISA disassembly of vendor kernels (`ds_read_b128`, interleaved `v_mmac_f32_16x16x16_bf16`, `v_exp_f32_e32`, GQA head packing into `M=16` MMAC rows), single-DCU dense engines pack weights in-place at load time via a fixed `64 MiB` chunk buffer into `[N/16, K/32, 64_lanes, 8_bf16]` (converting strided 8–24 KB row-major reads into contiguous 1,024-byte wavefront bursts), dispatch `M ≤ 64` to `timely_packed_skinny_gemm_bf16` and `M > 64` to `timely_packed_prefill_64x128_bf16` (`26.6 KB` LDS, 2 WG/CU, L2 `GROUP_M=8` swizzle), eliminate `libhipblaslt.so` (`0` BLAS calls, `0` BLAS heap allocs, `32 MiB` workspace freed), store paged KV in Head-First `[num_blocks, Hk, 16, Dh]` contiguous 4 KB DRAM pages served by `timely_paged_gqa_headfirst_mmac_bf16` (`<4,8>` / `<1,8>` auto-dispatch, zero-branch `full_blks` loop, `exp2f`), and gate HIP Graph capture on `decode_seen_cnt[num_tokens] >= 2`.
   - Independent single-table Rust & Python hosts (`src/timelyrt/backends/emit_host_rust.py`, `src/timelyrt/backends/emit_host_python.py`) calling fine-grained `timely_gpu_exec_step` with `LEAD=1` `s_h2d` overlap
   - Triton kernel backend (`src/timelyrt/backends/emit_kernel_triton.py`) verified numerically on K500SM (`res+norm max_diff=0.00000`, `silu_mul max_diff=0.003906`, `54.58 µs` Python launch)
   - Multi-DCU & specialized pure-library backends (`src/timelyrt/backends/emit_multi_dcu_cpp.py`, `src/timelyrt/backends/emit_moe_cpp.py`, `src/timelyrt/backends/emit_hybrid_cpp.py`) — all L2-fusion-driven (including negative unfused `no_fusion` codegen verification, Round 6 separate-kernel/prewarm/warmup checks, and Route-B kernel/bridge regression checks in `tests/unit/test_ast_to_codegen_fidelity.py`, **53/53** tests passing in `1.20 s`).

### 2.1 Paper Table 1 — Porting Effort & Real Kernel-Cached Cold/Warm Native Build Time (`logs/results/table1_compiler_porting_effort.json`)
Measured natively on K500SM with `/opt/dtk/bin/hipcc -O3 -std=c++20 --offload-arch=gfx928` (for `libtimely_kernels_<sha16>.so`), `/usr/bin/g++ -O3 -std=c++20 -DTIMELY_USE_SEPARATE_KERNELS` (for pure-C++20 `engine_host.cpp`), and `/usr/bin/rustc -O`. For **every** deployment, the warm incremental build genuinely mutates `CHUNK_SIZE` (`1024→512` or `512→1024`), asserts `sha256(engine_host.cpp)` changed while `sha256(timely_kernels.hip)` stayed identical, hits the SHA-256 cached `libtimely_kernels_<sha16>.so`, recompiles + links `libtimely_engine.so` via `g++` (plus `rustc` on single-DCU), and verifies `ctypes.CDLL(lib_so)` loads cleanly:

| Deployment Target | Spec LoC (`Model+Flow+HW`) | Generated LoC (`Host+Kernel`) | `Check / Opt / Emit` (`ms`) | Cold Native Build (`s`) | Warm Native Incremental (`s`) | Real Warm Rebuild Path (`build_native=True`, `kernel_cache_hit=True`) |
|---|---|---|---|---|---|---|
| **`Qwen3-0.6B` (`1× K500SM`)** | **`56`** (`27+11+18`) | `3,119` (`1,860+1,259`) | `4.52 / 0.83 / 7.56` (`12.91 ms`) | **`16.85 s`** (`10.12s krn + 5.05s host`) | **`6.71 s`** (`2.51×`) | `CHUNK_SIZE 1024→512`: `g++` host + `rustc` linked to cached kernel `.so` |
| **`Qwen3-8B` (`1× K500SM`)** | **`63`** (`34+11+18`) | `3,119` (`1,860+1,259`) | `7.75 / 0.95 / 6.79` (`15.48 ms`) | **`16.87 s`** (`10.13s krn + 5.06s host`) | **`6.73 s`** (`2.51×`) | `CHUNK_SIZE 1024→512`: `g++` host + `rustc` linked to cached kernel `.so` |
| **`Qwen3-8B TP=2` (`2× PCIe`)** | **`72`** (`34+18+20`) | `2,070` (`881+1,189`) | `29.99 / 2.94 / 14.20` (`47.13 ms`) | **`16.79 s`** (`10.18s krn + 6.60s host`) | **`6.57 s`** (`2.56×`) | `CHUNK_SIZE 512→1024`: `g++` host linked to cached kernel `.so` |
| **`Qwen3-8B 1P1D` (`2× P2P`)** | **`72`** (`34+20+18`) | `1,737` (`488+1,249`) | `59.43 / 1.42 / 6.89` (`67.74 ms`) | **`14.78 s`** (`10.28s krn + 4.50s host`) | **`4.48 s`** (`3.30×`) | `CHUNK_SIZE 1024→512`: `g++` host linked to cached kernel `.so` |
| **`Qwen3.5-27B Hybrid` (`1×`)** | **`67`** (`38+11+18`) | `2,327` (`657+1,670`) | `12.14 / 2.45 / 26.54` (`41.13 ms`) | **`15.96 s`** (`11.38s krn + 4.58s host`) | **`4.55 s`** (`3.51×`) | `CHUNK_SIZE 1024→512`: `g++` host linked to cached kernel `.so` |
| **`Qwen3-30B-A3B MoE EP=2`** | **`66`** (`28+18+20`) | `1,938` (`643+1,295`) | `15.67 / 2.27 / 16.09` (`34.03 ms`) | **`14.79 s`** (`10.28s krn + 4.51s host`) | **`4.54 s`** (`3.26×`) | `CHUNK_SIZE 512→1024`: `g++` host linked to cached kernel `.so` |

### 2.2 Paper Fig. 14a — $O(L)$ Static Checker Phase Scaling (`logs/results/fig14a_checker_scaling.json`)
Median of 7 runs on unrolled two-thread streaming KV (`prefill_stream + tx_stream`) with Presburger slice verification and static leases (`L=128 / L=8 = 15.81×` vs ideal linear `16.00×`):

| Model Depth `L` | Checked Ops | Checked Leases | `t_order_ms` | `slice_ms` | `lease_ms` | `total_ms` |
|---|---|---|---|---|---|---|
| `L = 8` | `32` | `49` | `2.135 ms` | `8.952 ms` | `0.714 ms` | **`11.831 ms`** |
| `L = 16` | `64` | `97` | `4.206 ms` | `18.039 ms` | `1.244 ms` | **`23.480 ms`** |
| `L = 36` | `144` | `217` | `9.497 ms` | `39.986 ms` | `2.664 ms` | **`52.273 ms`** |
| `L = 48` | `192` | `289` | `12.780 ms` | `53.917 ms` | `3.615 ms` | **`70.463 ms`** |
| `L = 96` | `384` | `577` | `25.782 ms` | `106.505 ms` | `7.133 ms` | **`139.773 ms`** |
| `L = 128` | `512` | `769` | `34.442 ms` | `142.181 ms` | `9.809 ms` | **`187.023 ms`** |

### 2.3 Full-Depth 36-Layer Schedule Space Search (§7.5)
In `src/timelyrt/passes/cost_model.py` (`search_full_depth_l1_schedule_space`), the search space is generated naturally from physical compiler knobs (`NB × II × act_buf_slots × meta_ring_slots × lead × reclaim_offset × comm_trigger × comm_cu_frac × chunk_size` = **`468`** total candidates, **`90`** unique temporal skeletons, zero synthetic deadlocks, zero duplicate `NB=1` plans):
- **Static Pruning**: **`440 / 468` (`94.02%`)** invalid candidates pruned statically; **`28`** unique valid plans retained.
- **Transparent Latency Breakdown (both disclosed)**:
  - Layer-inductive (`Paper §4.3`, verified 100% identical pruning mask to full 36-layer unrolling): **`static_check_ms = 42.61 ms`**, **`rank_ms = 0.36 ms`** (`total = 42.98 ms`).
  - Full unrolled 36-layer check: **`unrolled_36l_static_check_ms = 311.27 ms`**.

---

## 3. Multi-Target Numerical Parity, Zero-Alloc & §7.5 `B=1` / `B=32` Host Comparison (Fig. 13a/b)

Verified in `logs/results/k500sm_parity_verification.json` & `logs/results/single_dcu_timelyrt_suite.json` (with Route-B Packed-B MMAC GEMM + Head-First GQA Decode + `s_h2d` double-buffered overlap wired into **both** `timely_engine_step` and `timely_gpu_exec_step`):

| Model (300W `HCU 0`, `B=1` Parity) | Host Target | Greedy Parity vs HF | `step_heap_allocs` | Host Prep (`µs`) | GPU Inter-Step Bubble (`µs`) |
|---|---|---|---|---|---|
| **`Qwen3-0.6B`** (`28L`) | C++20 `LEAD=0` | **EXACT** | `0` | `22.06 µs` | `97.01 µs` |
| **`Qwen3-0.6B`** (`28L`) | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `0` | `46.36 µs` | **`11.37 µs`** |
| **`Qwen3-0.6B`** (`28L`) | Rust Native Host (`LEAD=1 + s_h2d`) | **EXACT** | `0` | **`1.03 µs`** | **`11.34 µs`** |
| **`Qwen3-0.6B`** (`28L`) | Python Native Host (`LEAD=1 + s_h2d`) | **EXACT** | — | `54.64 µs` | **`11.56 µs`** |
| **`Qwen3-8B`** (`36L`) | C++20 `LEAD=0` | **EXACT** | `0` | `13.45 µs` | `92.97 µs` |
| **`Qwen3-8B`** (`36L`) | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `0` | `50.80 µs` | **`11.64 µs`** |
| **`Qwen3-8B`** (`36L`) | Rust Native Host (`LEAD=1 + s_h2d`) | **EXACT** | `0` | **`1.42 µs`** | **`11.38 µs`** |
| **`Qwen3-8B`** (`36L`) | Python Native Host (`LEAD=1 + s_h2d`) | **EXACT** | — | `54.96 µs` | **`12.46 µs`** |

### Paper §7.5 — `B=32` Multi-Target Host Batched Decode (`32 prompts × 32 decode steps`, 300W `HCU 0`)
All four hosts produce **100% identical greedy tokens (`32/32` sequences exact vs HF)**. Under `LEAD=1 + s_h2d`, even pure-Python's `314.45–316.18 µs` per-step host preparation is completely hidden behind GPU execution (`11.67 / 11.75 µs` bubble), delivering throughput within `1.6–2.9%` of C++20 and Rust:

| Model (`B=32 × 32`, `300 W HCU 0`) | Host Target | Exact Parity | Host Prep (`µs`) | GPU Bubble (`µs`) | Total (`ms`) | Throughput (`tok/s`) |
|---|---|---|---|---|---|---|
| **`Qwen3-0.6B`** | C++20 `LEAD=0` | **EXACT** | `21.78 µs` | `99.75 µs` | `199.02 ms` | `5,145.3 tok/s` |
| **`Qwen3-0.6B`** | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `68.40 µs` | **`11.54 µs`** | `188.49 ms` | **`5,432.6 tok/s`** |
| **`Qwen3-0.6B`** | Rust Native Host (`LEAD=1`) | **EXACT** | **`3.40 µs`** | **`12.07 µs`** | `191.26 ms` | **`5,354.0 tok/s`** |
| **`Qwen3-0.6B`** | Python Native Host (`LEAD=1`) | **EXACT** | `316.18 µs` | **`11.75 µs`** | `194.18 ms` | **`5,273.5 tok/s`** |
| **`Qwen3-8B`** | C++20 `LEAD=0` | **EXACT** | `18.61 µs` | `102.12 µs` | `1,310.98 ms` | `781.1 tok/s` |
| **`Qwen3-8B`** | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `56.90 µs` | **`12.00 µs`** | `1,296.70 ms` | **`789.7 tok/s`** |
| **`Qwen3-8B`** | Rust Native Host (`LEAD=1`) | **EXACT** | **`3.59 µs`** | **`12.11 µs`** | `1,280.69 ms` | **`799.6 tok/s`** |
| **`Qwen3-8B`** | Python Native Host (`LEAD=1`) | **EXACT** | `314.45 µs` | **`11.67 µs`** | `1,300.89 ms` | **`787.2 tok/s`** |

- **Batch-Sweep `LEAD=0 → LEAD=1 + s_h2d` (`Qwen3-8B`, `B=1..128`)**: GPU inter-step bubbles drop from **`83.97–128.99 µs`** (`LEAD=0`) to a flat **`11.49–12.19 µs`** all the way up to `B=128` (**`7.2×–10.6×`** reduction, `1,443.2 tok/s` @ `B=128`, `1,168.2 tok/s` @ `B=64`, `807.0 tok/s` @ `B=32`) with strictly **`step_heap_allocs == 0`** across all HIP-graphed steps.
- **LIFO Preemption + Open-Addressing LRU Prefix Eviction**: Verified under tight 36-block stress (`6/6` requests 100% exact parity vs HF) and 19.7 GiB `64×512` overload (`9` preemptions, `148` prefix evictions, zero leaks/deadlocks).

---

## 4. Single-DCU 300W `HCU 0` Benchmarks (Tables 3–4, Figs. 8, 9, 13c, 13d)

### 4.1 Table 3 & Fig. 13c — Matched `19.7 GiB` Tight-VRAM Capacity & Three-Way Overload Showdown (`Qwen3-8B`)
Measured on symmetric 300W `HCU 0` under a strictly matched `19.7 GiB` (`±10 MiB`: TimelyRT `19.70 GiB`, SGLang `19.71 GiB`, vLLM `19.71 GiB`) physical HBM cap:

| Engine (`19.7 GiB` HBM cap) | Weights | Non-KV Runtime + Working Overhead | Available KV Tokens | Relative Capacity |
|---|---|---|---|---|
| **TimelyRT (C++20/HIP, Route-B)** | `15.26 GiB` | **`40.0 MiB`** physical working mem (`0 MiB` FlashAttn scratch + **`0 MiB` hipBLASLt ws** + interval-packed activations) | **`29,312`** (`4,124.0 MiB` KV; `29,008` @ `chunk=1024`) | **Baseline (`+24.2%` vs SGLang, `+33.2%` vs vLLM)** |
| **SGLang `0.5.18` (Triton)** | `15.26 GiB` | `1.21 GiB` (`19.71 - 15.26 - 3.24` runtime + pool overhead) | **`23,608`** (`3.24 GiB` KV) | `0.805×` |
| **vLLM `0.18.1` (`vllm_hcu`)** | `15.26 GiB` | `1.43 GiB` (`19.71 - 15.26 - 3.02` runtime + pool overhead) | **`22,000`** (`3.02 GiB` KV) | `0.751×` |

**Paper Fig. 13c Three-Way Overload Showdown (`logs/results/fig13c_tight_vram_3way.json`, `512 in / 128 out`, unique disjoint prompts, prefix cache disabled, `ignore_eos=True`, symmetric 16-req warmup; `132 / 132 = 100.0%` exact 3-way first-token greedy parity vs both SGLang & vLLM; Route-B standalone Packed-B MMAC GEMM eliminates 100% of `libhipblaslt.so` calls, yielding `vendor_blas_step_heap_allocs == 0`, `vendor_blas_lt_calls == 0`, and `timelyrt_host_sched_allocs == 0` across all 3 concurrencies)**:

| Concurrency (`Peak KV Needed`) | TimelyRT (`29,008` KV) | TimelyRT Steady-State Allocs (`Host / DTK HIP / DTK BLAS` \| `Total`) | SGLang `0.5.18` (`23,608` KV) | vLLM `0.18.1` (`22,000` KV) | Crossover Behavior |
|---|---|---|---|---|---|
| **`C = 32`** (`20,480` toks — fits all 3) | **`476.9 tok/s`** \| p95 TTFT `3,983.36 ms` \| p95 TPOT **`61.54 ms`** \| `0` preempts | **`0`** host / `53,228` HIP / **`0`** BLAS \| **`53,228`** | `334.2 tok/s` \| p95 TTFT `2,937.73 ms` \| p95 TPOT `84.53 ms` | `538.1 tok/s` \| p95 TTFT `3,129.43 ms` \| p95 TPOT `55.59 ms` | All 3 fit in KV pool; Route-B lifts TimelyRT **`1.43×`** above SGLang (`0.89×` vLLM) |
| **`C = 44`** (`28,160` toks — **KV crossover**) | **`523.2 tok/s`** \| p95 TTFT **`5,489.52 ms`** \| p95 TPOT `75.12 ms` \| **`0` preempts** | **`0`** host / `52,660` HIP / **`0`** BLAS \| **`52,660`** | `253.3 tok/s` \| p95 TTFT **`13,519.77 ms`** \| p95 TPOT `89.30 ms` | `440.0 tok/s` \| p95 TTFT `4,239.84 ms` \| p95 TPOT `73.79 ms` | Both SGLang & vLLM hit KV wall; TimelyRT scales to **`523.2 tok/s`** with **`0` preempts** — **`1.19×` vLLM** & **`2.07×` SGLang** (`2.46×` lower p95 TTFT vs SGLang)! |
| **`C = 56`** (`35,840` toks — universal overload) | **`331.3 tok/s`** \| p95 TTFT **`6,988.02 ms`** \| p95 TPOT `123.31 ms` \| `93` preempts | **`0`** host / `92,005` HIP / **`0`** BLAS \| **`92,005`** | `331.2 tok/s` \| p95 TTFT `14,598.28 ms` \| p95 TPOT `89.37 ms` | `432.7 tok/s` \| p95 TTFT `12,129.16 ms` \| p95 TPOT `87.15 ms` | Eliminating `libhipblaslt.so` cuts `C=56` allocs **`-87.0%`**; TimelyRT achieves **`2.09×`** lower p95 TTFT vs SGLang & **`1.74×`** lower p95 TTFT vs vLLM |

> **Full Steady-State Heap Allocation Attribution Disclosure (DTK `26.04`)**: Keeping `g_in_steady_step = true` unmasked across every step (`step_counter >= 4`), TimelyRT's generated C++20 single-table runtime (`timelyrt_host_sched_allocs`) performs strictly **`0`** heap allocations across all Fig. 13c and Online Poisson workloads, AND Route-B's standalone `gfx928` Packed-B MMAC GEMM completely removes `libhipblaslt.so` from single-DCU dense execution (`vendor_blas_step_heap_allocs == 0`, `vendor_blas_lt_calls == 0`, `vendor_blas_fallback_calls == 0`, eliminating the `35 operator new / call` previously observed inside DTK `libhipblaslt.so`). Direct microbenchmarking on DTK `26.04` confirms that 100% of the remaining reported `step_heap_allocs` originate inside Hygon's `libamdhip64.so` stream/graph APIs when `libtimely_engine.so` is loaded standalone without PyTorch pre-binding `libamdhip64.so`. Conversely, HIP-graphed decode benchmarks where PyTorch loads `libamdhip64.so` first record `0` observed `step_heap_allocs` (§3, Table 4).

### 4.2 Table 4 — Four Independently Compiled Branch-Free `timeof` Fusion Builds (`Qwen3-8B`)

| Compiled Policy (Separate `.so`) | Custom Launches | Exact Parity | `step_heap_allocs` | Logical / Physical Work Mem | `B=1` TPOT | `B=32` TPOT |
|---|---|---|---|---|---|---|
| `no_fusion` (unmerged GEMMs + unshared scratch) | `362` | `True` | `60,573` | `92.10 / 94.0 MiB` | `28.69 ms` | `42.69 ms` |
| `mid_chain_k` (k-export + interval packing) | `254` | `True` | `0` | `40.05 / 40.0 MiB` | `27.64 ms` | `40.14 ms` |
| `layer_end_kv` (fused, unshared KV boundary) | `146` | `True` | `0` | `92.10 / 94.0 MiB` | `27.17 ms` | `39.34 ms` |
| `full_fusion` (fused + interval scratch packing) | **`146`** (`-59.7%`) | `True` | **`0`** | **`40.05 / 40.0 MiB`** (`-57.4%`) | **`27.14 ms`** (`-5.4%`) | **`39.35 ms`** (`-7.8%`) |

### 4.3 Clean Cold-Unique vs Warm-Prefix & True UTF-8 Stop-String (`300 W HCU 0`)

| Workload (`256 in / 128 out` 8B; `128 in / 128 out` 0.6B; 300W `HCU 0`) | TimelyRT (Route-B) | SGLang `0.5.18` | vLLM `0.18.1` (`vllm_hcu`) | Notes |
|---|---|---|---|---|
| `Qwen3-8B` Cold-Unique `C=1` | **`36.1 tok/s`** | `22.8 tok/s` | `38.0 tok/s` | TimelyRT **`1.58×` SGLang**, `0.950×` vLLM |
| `Qwen3-8B` Cold-Unique `C=8` | **`244.5 tok/s`** | `128.9 tok/s` | `234.2 tok/s` | TimelyRT beats **BOTH** (`1.90×` SGLang, **`1.044×` vLLM**) |
| `Qwen3-8B` Cold-Unique `C=64` | **`843.6 tok/s`** | `603.7 tok/s` | `855.2 tok/s` | Route-B lifted `C=64` `+81.8%` (`463.9 → 843.6`): **`1.40×` SGLang**, **`0.986×` vLLM**! |
| `Qwen3-8B` Warm-Prefix `C=64` | **`1,286.3 tok/s`** | `744.4 tok/s` | `1,149.9 tok/s` | TimelyRT beats **BOTH** (**`1.12×` vLLM**, **`1.73×` SGLang**) |
| `Qwen3-0.6B` Cold-Unique `C=1 / 16 / 32 / 64` | **`284.5 / 3,321.2 / 4,842.3 / 5,864.8 tok/s`** | `156.3 / 1,946.0 / 3,276.1 / 2,974.9` | `222.6 / 2,381.3 / 4,012.4 / 5,659.3` | Beats **BOTH vLLM (`1.04–1.39×`) & SGLang (`1.48–1.97×`)** at ALL 4 concurrencies |
| `Qwen3-0.6B` Warm-Prefix `C=1 / 16 / 32 / 64` | **`268.0 / 2,981.9 / 4,604.4 / 5,797.3 tok/s`** | `156.7 / 1,871.7 / 3,142.7 / 3,015.7` | `219.4 / 2,212.4 / 3,617.7 / 5,294.3` | Beats **BOTH vLLM (`1.10–1.35×`) & SGLang (`1.47–1.92×`)** at ALL 4 concurrencies |
| **Fig. 13d `Qwen3-0.6B` UTF-8 Stop-String `C=32`** (`stop=["\n\n"]`) | **`2,912.9 tok/s`** (`2,087` toks, `716.5 ms`) | `1,864.5 tok/s` (`2,186` toks) | `2,453.5 tok/s` (`2,392` toks, `974.9 ms`) | Zero-alloc UTF-8 matcher (`allocs=0`); beats **BOTH** (**`1.19×` vLLM**, **`1.56×` SGLang**) |
| **Fig. 13d `Qwen3-0.6B` UTF-8 Stop-String `C=64`** (`stop=["\n\n"]`) | **`3,830.2 tok/s`** (`4,421` toks, `1,154.2 ms`) | `1,906.1 tok/s` (`4,546` toks) | `3,965.5 tok/s` (`4,725` toks, `1,191.5 ms`) | **`2.01×` SGLang**, `0.97×` vLLM tok/s with faster wall time (`1,154.2` vs `1,191.5 ms`, `allocs=0`; `-2.7%` toks vs SGLang, `-6.4%` vs vLLM from BF16 1-ULP early-stop divergence) |

### 4.4 Fig. 8 — Symmetric 3-Way Online Poisson Arrival (`Qwen3-8B`, `41.6 GiB` cap, 300W `HCU 0`)
All three engines execute startup graph capture plus the **identical** 16-request mixed-length warmup trace (`64..384` in, `20` out @ `8.0 req/s`), followed by identical 24-request deterministic Poisson traces at `2.0 / 4.0 / 8.0 req/s` (`72` total requests, `disable_radix_cache=True` / `enable_prefix_caching=False`). **3-way greedy parity across all 72 requests**: TimelyRT vs SGLang **`100.0%`** (`72/72`) first-token match (`90.45%` 16-token prefix match); TimelyRT vs vLLM **`95.83%`** (`69/72`, identical to SGLang vs vLLM `95.83%`). Unmasked `step_heap_allocs` confirms strictly **`0` TimelyRT host allocations** and **`0` `libhipblaslt.so` allocations** at all 3 rates:

| Arrival Rate | TimelyRT (`tput` / `p50` / `p95` TTFT / `p95` TPOT) | TimelyRT Allocs (`Host / DTK HIP / DTK BLAS` \| `Total`) | SGLang `0.5.18` | vLLM `0.18.1` (`vllm_hcu`) |
|---|---|---|---|---|
| **`2.0 req/s`** | **`161.3 tok/s`** \| `92.32 / 134.70 ms` \| `33.41 ms` | **`0`** / `178,383` / **`0`** \| **`178,383`** | `129.7 tok/s` \| `191.74 / 258.65 ms` \| `77.64 ms` | `163.9 tok/s` \| `121.14 / 156.10 ms` \| `34.31 ms` |
| **`4.0 req/s`** | **`252.4 tok/s`** \| `116.40 / 218.80 ms` \| `39.81 ms` | **`0`** / `93,344` / **`0`** \| **`93,344`** | `175.4 tok/s` \| `203.58 / 253.81 ms` \| `96.24 ms` | `248.6 tok/s` \| `138.63 / 198.25 ms` \| `40.40 ms` |
| **`8.0 req/s`** | **`403.0 tok/s`** \| `133.05 / 203.82 ms` \| `41.95 ms` | **`0`** / `58,857` / **`0`** \| **`58,857`** | `255.1 tok/s` \| `250.89 / 287.89 ms` \| `70.32 ms` | `393.8 tok/s` \| `144.56 / 206.39 ms` \| `41.92 ms` |

---

## 5. Multi-DCU `TP=2`, `1P1D` vs Colocated `TP=2`, Hybrid `Qwen3.5-27B`, & MoE `EP=2` (Figs. 10, 12, 14b)

### 5.1 Real-Weight `TP=2` PCIe Overlap with MMAC FlashAttention-2 (`Qwen3-8B`, `HCU 2+3`, `logs/results/tp2_pcie_overlap_k500sm.json`)
- **Compiler-generated pure-library engine**: real sharded weights (`8.788 GiB/rank`), single `100-CU` `s_comp` + single `20-CU` `s_comm` strictly staggered microbatching (`mb0`/`mb1`, RCCL single-communicator stream-safe), `NB=1 == NB=2` greedy parity **`True`**.
- **Sweep (`M=8..2048`)**: `NB=2` (`100/20` CUs) achieves **`1.301×`** at `M=1024` (`288.67 → 221.91 ms`, matching Fig. 14b's `288.68 → 222.18 ms` to `<0.1%`!) and **`1.294×`** at `M=2048` (`543.84 → 420.31 ms`); compiler `switch@512` achieves **`100.00%`** mean GPU Oracle.
- **Sync-Free GPU-Event Dynamic Switching** (zero host sync between steps): TimelyRT Adaptive averages **`138.64 ms`** vs static `NB=1` `167.73 ms` and static `NB=2` `150.24 ms`, with **`21.81 µs`** event-handoff bubble.
- **Fair E2E Cold-Unique (`256 in / 128 out`, `C=64`)**: TimelyRT **`633.6 tok/s`** vs SGLang TP=2 `706.5 tok/s` (`0.897×` — honest comparison with identical prompts/prefill).

### 5.2 Paper Fig. 12 — Symmetric `100 W` (`HCU 2 + HCU 3`) `Colocated TP=2` vs `1P1D` Mixed-Traffic Showdown (`logs/results/fig12_colocated_tp2_vs_1p1d_sym100w.json`)
Running the **exact same mixed workload** (`B=32, ctx=512` continuous decode interleaved with `8K` Prefill arrivals) on the **exact same symmetric `100 W` GPU pair (`HCU 2 + HCU 3`)**, with 100% of exact timed `(M, n_dec, ns)` shapes warmed up 2× before timing (`chunked_512`: `M=544, ns=32/33`; `unchunked_8k`: `M=1024, ns=0/1`) so zero `HipBlasLtCache` auto-tuning leaks into the timed window:

| Deployment on Symmetric `100 W HCU 2 + HCU 3` | `B=32` Decode `p50 TPOT` | `B=32` Decode `mean TPOT` | `B=32` Decode `p95 TPOT` | `B=32` Decode `max TPOT` | `8K` Prefill TTFT | Exposed KV Wait |
|---|---|---|---|---|---|---|
| **Colocated `TP=2` (Unchunked `8K`)** | `63.83 ms` | **`172.09 ms`** (`2.69×` vs iso) | `66.64 ms` | **`2,658.43 ms`** (`40.20×` stall!) | `2,593.73 ms` | `0.00 ms` |
| **Colocated `TP=2` (`chunk_size=512`, `NB=2`)** | `268.77 ms` | **`224.13 ms`** (`3.50×` vs iso) | **`370.93 ms`** (`5.63×` vs iso!) | **`381.53 ms`** (`5.77×`) | `4,859.30 ms` | `0.00 ms` |
| **`1P1D` Bulk (`G=36`, `HCU 2 → HCU 3`)** | `90.14 ms` | `90.34 ms` | `92.44 ms` (`+0.32%` vs iso) | `95.23 ms` | `4,002.31 ms` | `94.00 ms` |
| **`1P1D` Stream (`G=1`, `HCU 2 → HCU 3`)** | **`90.26 ms`** | **`90.38 ms`** | **`92.27 ms`** (`+1.74%` vs iso) | **`93.25 ms`** | **`3,910.77 ms`** | **`0.00 ms` (`100.0%` cut)** |

- **Key Fig. 12 Takeaways (Symmetric `100 W HCU 2 + HCU 3`)**:
  - `1P1D Stream (G=1)` achieves **`2.48×` lower `mean TPOT`** (`90.38` vs `224.13 ms`), **`4.02×` lower `p95 TPOT`** (`92.27` vs `370.93 ms`), and **`4.09×` lower `max TPOT`** (`93.25` vs `381.53 ms`) than `Colocated TP=2 Chunked-512` (plus `948.5 ms` faster `8K` TTFT: `3,910.77` vs `4,859.30 ms`), AND **`1.90×` lower `mean TPOT`** (`90.38` vs `172.09 ms`) / **`28.51×` lower `max TPOT`** (`93.25` vs `2,658.43 ms`) than `Colocated TP=2 Unchunked`!
  - Symmetric `100 W` `4K / 8K / 16K` `1P1D` KV wait elimination (`tok_match = True` at all 3 lengths): `4K: 45.88 → 0.00 ms` (`1,727.06 ms`), `8K: 90.51 → 0.00 ms` (`3,911.29 ms`), `16K: 181.58 → 0.00 ms` (`9,646.21 ms`).
- **Heterogeneous-Power Supplement (`300 W HCU 0 → 100 W HCU 2`, `logs/results/1p1d_streaming_k500sm.json`)**: Single-kernel MMAC FlashAttention-2 runs `4K` in `897.8 ms`, `8K` in `1,996.9 ms`, and `16K` in `4,818.2 ms` (`178.30 → 0.00 ms` KV wait, `100.0%` hidden; `B=32, ctx=512` concurrent decode p95 delta **`+0.44%`** across 89 steps; `8K` 5-granularity sweep `G=1: 1,996.92 ms` vs `G=36: 2,084.90 ms`).

### 5.3 AST-Driven 64-Layer Hybrid `Qwen3.5-27B` Under Strictly Matched `58.86 GiB` Cap (`/models/Qwen3.8-27B`, 300W `HCU 0`, `logs/results/hybrid_27b_k500sm.json`)
Compiled from `src/specs/models/qwen35_hybrid.py` via `src/timelyrt/backends/emit_hybrid_cpp.py` with L2-driven merged projections (**`240` GEMM launches saved/step**: 16 Full-Attn `[q,k,v]` 3→1 + 48 Linear `[qkv,z,a,b]` 4→1 + 64 FFN `[gate,up]` 2→1), aligned L2 `memory_plan` (**`50.096 GiB`** predicted weights vs `50.15 GiB` physical; `52,852` predicted vs `50,240` physical KV tokens), Head-First `[blk, Hk, off, Dh]` KV cache + `DH=256` MMAC FlashAttention-2, zero-leak dynamic paged KV (`3,140 → 3,140` blocks), generic `snap_stride = 256` automatic 3-state Prefix Cache, and multi-request batched decode (`B=4`), capped strictly to **`58.86 GiB`** (`0.92` of `63.98 GiB`, **`0.00 GiB` delta** vs `vLLM 0.18.1`!):
- **Cross-Engine Greedy Parity**: **`EXACT_VS_HF = True`** (`[220, 16, 16, 11, 220, 16, 17, 11]`), **`B=4` short vs HF `32/32` EXACT**, **8/8 EXACT MATCH vs `vLLM 0.18.1`** on the bit-identical `1024+64` prompt (`[220, 271, 248068, 198, 760, 1156, 369, 9859]`), Cold vs Auto-Hit **`True`**, AND **`B=4` full 4×8 sequences `32/32` EXACT** (`[8, 8, 8, 8]/8`, `4/4` auto prefix hits, `4/4` exact 8-of-8 vs `B=1` references, persisted verbatim in `hybrid_27b_k500sm.json`).
- **Generic Non-1024 Prefix-Cache Verification (`512 + 64`, `snap_stride = 256`)**: Cold `576` TTFT `2,046.59 ms` $\to$ Auto-Hit `512 + 64` TTFT **`292.51 ms`** (`auto_hit = 512`, **`7.00×`** speedup, `EXACT = True`).
- **Strictly Matched `58.86 GiB` Cap & Bit-Identical `1024+64` Prompt Comparison**:
  - **TimelyRT Native C++20/HIP (`tot_used = 58.86 GiB`)**: **`50,240`** actual allocated KV tokens (`+12` FP32 linear state slots — **`2.67×`** `vLLM 0.18.1`'s `18,816` and **`2.56×`** equal-pool uniform 64L `19,652`), Cold `1088` TTFT `3,831.70 ms` $\to$ Auto-Hit `1024+64` TTFT **`294.44 ms`** (`0.52 ms` GPU D2D snap clone, **`13.01×`** speedup), `B=1` decode TPOT **`119.10 ms`** (`8.4 tok/s`), `B=4` batched decode **`209.34 ms/step`** (`19.1 agg tok/s`, `4/4` auto prefix hits, `32/32` exact).
  - **vLLM `0.18.1` (`vllm_hcu`, `gpu_memory_utilization = 0.92 = 58.86 GiB`, `logs/results/hybrid_27b_vllm_baseline.json`)**:
    - `enforce_eager = True`: **`18,816` KV tokens** (`4.60 GiB` KV), Cold `1088` TTFT `3,920.61 ms`, Warm `1024+64` TTFT **`844.03 ms`** (`4.65×` — TimelyRT is **`2.87×`** faster!), Decode TPOT **`138.42 ms`** (TimelyRT is **`1.16×`** faster!).
    - Default Graph mode (`enforce_eager = False`): allocated `18,032` KV tokens (`4.55 GiB`), finished capturing 7 piecewise + 5 full graphs, and hung on replay (timed out after `480 s`, recorded in JSON).
  - **SGLang `0.5.18` (`logs/results/hybrid_27b_sglang_baseline.json`)**: Crashes at startup (`returncode=-9`) with `AttributeError: '_OpNamespace' '_C' object has no attribute 'rms_norm'` inside `sglang/srt/layers/layernorm.py:1192 (forward_hip)` on DTK `26.04`.

### 5.4 Full-128-Expert MoE `EP=2` (`HCU 2+3`, `logs/results/moe_ep2_k500sm.json`)
AST-driven pure-library engine (`src/timelyrt/backends/emit_moe_cpp.py`) executing complete peer dispatch/combine across **all 128 experts** (zero dropped remote experts), CU-masked `s_comp` + `s_exp[0..3]` (`104 CUs`) vs `s_comm` (`16 CUs`), and shuffled non-adjacent Zipf routing (`skew 2.30×–2.75×`, 12 structural BF16 slabs = `2.25 GiB/rank` since `Qwen3-30B-A3B` weights are not on disk). **Routing disclosure**: `router_logits_gemm` executes inside every timed layer for compute accounting, while the per-rank dispatch/combine index plans (`build_ep2_plan_pair`) are precomputed outside the 48-layer loop, so the benchmark measures the 48-layer compute + cross-DCU All-to-All data plane under the given skewed routing distribution.
- **Independent CPU FP32 Full-128-Expert Top-8 Reference Parity (BOTH ranks)**: `serial_vs_ref128 = 0.000000`, `bucketed_vs_ref128 = 0.000000`, `nb2_vs_ref128 = 0.000216` (`passed_bf16_tol = True`).
- **48-Layer Performance (`M=64..1024`)**: Bucketed 4-stream parallel `hipBLASLt` delivers **`1.14×–1.44×`** over ragged serial (`327.70 → 228.02 ms` at `M=64`, `704.09 → 616.25 ms` at `M=1024`). Under full 128-expert exchange, `NB=2` reads all 64 local experts' weights twice per step (`0.77×–0.93×` vs serial at `M <= 1024`), matching the first-principles cost model's selection of **`nb1_bucketed`** (`nb_large = 1`)!

### 5.5 Fig. 14b — 5-Deployment Real-GPU Exhaustive Oracle Verification (`logs/results/fig14b_multi_deploy_oracle.json`)
Every single deployment below maps its `Compiler Choice` **100% programmatically from `comp.summary["schedule_plan"]`** (zero hardcoded keys):

| Real K500SM Deployment | Candidates Measured | Compiler Choice (from `schedule_plan`) | Real GPU Oracle | Compiler / Oracle |
|---|---|---|---|---|
| `single_dcu_qwen3_8b_B32` (`HCU 0`) | 6 (`lead × chunk_size`) | `lead1_cs1024` (`7,442.2 ms`) | `lead1_cs1024` (`7,442.2 ms`) | **`100.00%`** |
| `single_dcu_qwen3_06b_B64` (`HCU 0`) | 6 (`lead × chunk_size`) | `lead1_cs1024` (`2,327.6 ms`) | `lead1_cs1024` (`2,327.6 ms`) | **`100.00%`** |
| `tp2_pcie_qwen3_8b_M1024` (`HCU 2+3`) | 5 (`NB=1`, `unpart`, `112/8`, `100/20`, `88/32`) | `nb2_cupart_100_20` (`222.18 ms`) | `nb2_cupart_100_20` (`222.18 ms`) | **`100.00%`** |
| `p1d1_pcie_qwen3_8b_S8192` (`HCU 0→2`) | 5 (`G ∈ {1, 4, 9, 18, 36}`) | `stream_g1` (`1,996.92 ms`) | `stream_g1` (`1,996.92 ms`) | **`100.00%`** |
| `moe_ep2_qwen3_30b_a3b_M1024` (`HCU 2+3`) | 5 (`serial`, `bucketed`, `NB=2 × {8,16,24}` CUs) | `nb1_bucketed` (`609.12 ms`) | `nb1_bucketed` (`609.12 ms`) | **`100.00%`** |
| **Mean across 5 deployments (`27` real candidates)** | **27** | — | — | **`100.00%`** |
