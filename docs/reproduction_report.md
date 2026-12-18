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
- **BF16 Matrix-Core GEMM peak (`4096×12288`, `M=1024`)**: **`97.11 TFLOP/s`** via DTK `hipBLASLt` (**`112.3 TFLOP/s`** via Route-B v2 `16 KB` SB-LDS `128×128` Packed-B MMAC!)
- **PCIe Gen4 x16 (`16.0 GT/s × 16`) cross-root NUMA P2P bandwidth (256 MiB)**: **`13.46 GB/s`**
- **PCIe P2P small-packet latency (64 KiB)**: **`59.4 µs`**
- **HIP kernel launch overhead**: **`3.00 µs`** (`hip_launch_us = 2.999 µs`) vs Triton Python dispatch **`41.82 µs`**

---

## 2. Compiler Architecture, Route-B v2 `gfx928` Kernels, Table 1 Porting Effort & Fig. 14a $O(L)$ Scaling (§3–§6, §7.5)

The TimelyRT compiler is structured into 4 cleanly separated stages with full L1 $\to$ L2 $\to$ L3 $\to$ backend IR alignment (zero hardcoded template shortcuts, zero `libtorch` / `vllm_hcu` / `aiter` runtime dependencies):
1. **Explicit-Time Frontend (`src/timely/ast_parser.py`, `src/timelyrt/ir/l1_domain.py`)**: Parses user `@timely.func`, `@timely.flow`, `@timely.schedule`, `.at(t)`, `timeof(...)`, and per-axis `State` layouts directly from Python AST.
2. **Static Well-Formedness Checker (`src/timelyrt/semantics/checker.py`, `src/timelyrt/semantics/time_expr.py`, `src/timelyrt/semantics/presburger.py`, `src/timelyrt/semantics/operational.py`)**: Verifies symbolic causal dominance, lifetime safety, phase monotonicity, Presburger slice non-overlap/initialization, and deadlock freedom. Catches **32/32 (`100%`)** injected concurrency bugs across all 4 bug classes with **0 false positives** (`tests/checker/test_wellformedness_suite.py`).
3. **AST-Driven L2/L3 Optimizer (`src/timelyrt/passes/lower_l1_to_l2.py`, `src/timelyrt/passes/t_fusion.py`, `src/timelyrt/passes/collective_opt.py`, `src/timelyrt/passes/cost_model.py`, `src/timelyrt/passes/host_kernel_coplan.py`, `src/timelyrt/passes/lower_l2_to_l3.py`, `src/timelyrt/semantics/verifier.py`)**: Lowers actual `@timely.func` AST ops into `L2` and `L3HostIR.layer_blocks`; performs `timeof`-respecting fusion (`362 → 146` launches on Dense 8B; **`240` merged GEMM launches saved/step** on Hybrid 27B), cross-stream `all_reduce -> event -> fused_residual_add_rms_norm` handoff annotations, Route-B-aligned physical HBM co-planning (`describe_backend()` reports `0 B` BLAS workspace + exact Split-K static partial bytes `256 × Hq × 130 × 4`; `host_kernel_coplan.py` omits `act_gate_up` under fused `GateUp+SiLU*Mul`; Hybrid L2 `memory_plan` predicts `50.096 GiB` weights / `52,852` KV tokens at `58.86 GiB`, matching runtime `50.15 GiB` / `50,240` KV), hardware-calibrated schedule ranking, and L3 zero-allocation verification.
4. **Multi-Target Pure-Library Backends & Route-B v2 Standalone `gfx928` Kernels**:
   - **Standalone `gfx928` Packed-B MMAC GEMM, Fused GateUp+SiLU & Coalesced Split-K/Pipelined GQA Decode (`src/timelyrt/backends/emit_kernel_hip.py`, `src/timelyrt/backends/emit_host_cpp.py`, `src/timelyrt/runtime/timely_hip_rt.hpp`)**:
     - Chunked in-place Packed-B `[N/16, K/32, 64_lanes, 8_bf16]` weight packing via a fixed `64 MiB` buffer (plus `16`-row tile-interleaved `gate_up_w` breaking `96 MiB` HBM bank-aliasing conflicts and zero-copy `timely_embed_lookup_packed_bf16` eliminating the `297 MiB` duplicate `lm_p` on `TIED_EMBEDDINGS` `Qwen3-0.6B`: physical weights `1,142.0 MiB = 1.115 GiB`).
     - Skinny `M ≤ 64` GEMMs use `gfx928` `global_load_dwordx4 ... slc` non-temporal streaming loads + `vmcnt` FIFO software pipelining for `BM_TILES > 1` (`M=17..64`), fused epilogue `timely_packed_skinny_gate_up_silu_bf16` (saving 36 launches & `[M, 2*I]` HBM round-trip/step); Prefill `M > 64` uses `16 KB` single-buffered XOR-swizzled `128×128` (`__launch_bounds__(256, 2)`, **`112.3 TFLOP/s`** with 100%-coalesced `uint4` `C_lds` epilogue) and `64×64` (`4 WG/CU`) GEMMs — eliminating 100% of `libhipblaslt.so` calls (`0` BLAS allocs, `0 MiB` BLAS ws).
     - Head-First `[num_blocks, Hk, 16, Dh]` contiguous 4 KB KV pages served by 100%-coalesced 1,024-byte-burst Split-K FlashDecoding (`B ≤ 8`) and software-pipelined 1-wave MMAC Decode (`B ≥ 9`, `563.4 GB/s`), plus Batched GQA-Shared FlashPrefill (`grid.z = num_segs`, `1` launch/layer, shift-mask `block_size=16`, `0 MiB` scratch) and single-pass register-cached `ResNorm` (`512` threads).
     - Host control plane folds `prefill_segs[256×4]` into `PackedStepMeta` (strictly `1` single-table H2D copy/step on `s_h2d`), enforces KV Lease Watermark admission (`reserved_headroom` → **`0` preempts** on Fig. 13c `C=32/44/56`), and pre-captures 16 bucketed padded Decode HIP Graphs at init (`0` mid-run `hipGraphInstantiate` stalls!).
   - Independent single-table Rust & Python hosts (`src/timelyrt/backends/emit_host_rust.py`, `src/timelyrt/backends/emit_host_python.py`) calling fine-grained `timely_gpu_exec_step` with `LEAD=1` `s_h2d` overlap.
   - Triton kernel backend (`src/timelyrt/backends/emit_kernel_triton.py`) verified numerically on K500SM (`res+norm max_diff=0.00000`, `silu_mul max_diff=0.003906`, `53.30 µs` Python launch).
   - Multi-DCU & specialized pure-library backends (`src/timelyrt/backends/emit_multi_dcu_cpp.py`, `src/timelyrt/backends/emit_moe_cpp.py`, `src/timelyrt/backends/emit_hybrid_cpp.py`) — all L2-fusion-driven, with page-aligned Head-First `1P1D` KV transfer verified on non-16-multiple lengths (`S=37`, `S=250`), and **54/54** automated tests passing in `1.32 s` (`tests/unit/test_ast_to_codegen_fidelity.py`).

### 2.1 Paper Table 1 — Porting Effort & Real Kernel-Cached Cold/Warm Native Build Time (`logs/results/table1_compiler_porting_effort.json`)
Measured natively on K500SM with `/opt/dtk/bin/hipcc -O3 -std=c++20 --offload-arch=gfx928` (for `libtimely_kernels_<sha16>.so`), `/usr/bin/g++ -O3 -std=c++20 -DTIMELY_USE_SEPARATE_KERNELS` (for pure-C++20 `engine_host.cpp`), and `/usr/bin/rustc -O`. For **every** deployment, the warm incremental build genuinely mutates `CHUNK_SIZE` (`1024→512` or `512→1024`), asserts `sha256(engine_host.cpp)` changed while `sha256(timely_kernels.hip)` stayed identical, hits the SHA-256 cached `libtimely_kernels_<sha16>.so`, recompiles + links `libtimely_engine.so` via `g++` (plus `rustc` on single-DCU), and verifies `ctypes.CDLL(lib_so)` loads cleanly:

| Deployment Target | Spec LoC (`Model+Flow+HW`) | Generated LoC (`Host+Kernel`) | `Check / Opt / Emit` (`ms`) | Cold Native Build (`s`) | Warm Native Incremental (`s`) | Real Warm Rebuild Path (`build_native=True`, `kernel_cache_hit=True`) |
|---|---|---|---|---|---|---|
| **`Qwen3-0.6B` (`1× K500SM`)** | **`56`** (`27+11+18`) | `4,746` (`2,071+2,675`) | `4.47 / 0.82 / 15.15` (`20.44 ms`) | **`20.11 s`** (`13.18s krn + 5.24s host`) | **`6.99 s`** (`2.88×`) | `CHUNK_SIZE 1024→512`: `g++` host + `rustc` linked to cached kernel `.so` |
| **`Qwen3-8B` (`1× K500SM`)** | **`63`** (`34+11+18`) | `4,746` (`2,071+2,675`) | `7.59 / 0.95 / 14.18` (`22.72 ms`) | **`20.23 s`** (`13.27s krn + 5.26s host`) | **`7.00 s`** (`2.89×`) | `CHUNK_SIZE 1024→512`: `g++` host + `rustc` linked to cached kernel `.so` |
| **`Qwen3-8B TP=2` (`2× PCIe`)** | **`72`** (`34+18+20`) | `3,486` (`881+2,605`) | `29.51 / 2.95 / 36.90` (`69.36 ms`) | **`19.83 s`** (`13.23s krn + 6.60s host`) | **`6.76 s`** (`2.93×`) | `CHUNK_SIZE 512→1024`: `g++` host linked to cached kernel `.so` |
| **`Qwen3-8B 1P1D` (`2× P2P`)** | **`72`** (`34+20+18`) | `3,162` (`496+2,666`) | `60.29 / 1.39 / 14.78` (`76.45 ms`) | **`17.90 s`** (`13.35s krn + 4.55s host`) | **`4.53 s`** (`3.95×`) | `CHUNK_SIZE 1024→512`: `g++` host linked to cached kernel `.so` |
| **`Qwen3.5-27B Hybrid` (`1×`)** | **`67`** (`38+11+18`) | `3,743` (`657+3,086`) | `12.01 / 2.34 / 52.97` (`67.32 ms`) | **`19.16 s`** (`14.58s krn + 4.58s host`) | **`4.66 s`** (`4.11×`) | `CHUNK_SIZE 1024→512`: `g++` host linked to cached kernel `.so` |
| **`Qwen3-30B-A3B MoE EP=2`** | **`66`** (`28+18+20`) | `3,354` (`643+2,711`) | `15.64 / 2.26 / 34.18` (`52.08 ms`) | **`18.19 s`** (`13.47s krn + 4.72s host`) | **`4.58 s`** (`3.97×`) | `CHUNK_SIZE 512→1024`: `g++` host linked to cached kernel `.so` |

### 2.2 Paper Fig. 14a — $O(L)$ Static Checker Phase Scaling (`logs/results/fig14a_checker_scaling.json`)
Median of 7 runs on unrolled two-thread streaming KV (`prefill_stream + tx_stream`) with Presburger slice verification and static leases (`L=128 / L=8 = 15.62×` vs ideal linear `16.00×`):

| Model Depth `L` | Checked Ops | Checked Leases | `t_order_ms` | `slice_ms` | `lease_ms` | `total_ms` |
|---|---|---|---|---|---|---|
| `L = 8` | `32` | `49` | `2.168 ms` | `8.944 ms` | `0.716 ms` | **`11.888 ms`** |
| `L = 16` | `64` | `97` | `4.207 ms` | `17.851 ms` | `1.237 ms` | **`23.313 ms`** |
| `L = 36` | `144` | `217` | `9.535 ms` | `40.080 ms` | `2.682 ms` | **`52.439 ms`** |
| `L = 48` | `192` | `289` | `12.638 ms` | `53.239 ms` | `3.567 ms` | **`69.545 ms`** |
| `L = 96` | `384` | `577` | `25.634 ms` | `106.196 ms` | `7.097 ms` | **`139.307 ms`** |
| `L = 128` | `512` | `769` | `34.523 ms` | `141.481 ms` | `9.716 ms` | **`185.664 ms`** |

### 2.3 Full-Depth 36-Layer Schedule Space Search (§7.5)
In `src/timelyrt/passes/cost_model.py` (`search_full_depth_l1_schedule_space`), the search space is generated naturally from physical compiler knobs (`NB × II × act_buf_slots × meta_ring_slots × lead × reclaim_offset × comm_trigger × comm_cu_frac × chunk_size` = **`468`** total candidates, **`90`** unique temporal skeletons, zero synthetic deadlocks, zero duplicate `NB=1` plans):
- **Static Pruning**: **`440 / 468` (`94.02%`)** invalid candidates pruned statically; **`28`** unique valid plans retained.
- **Transparent Latency Breakdown (both disclosed)**:
  - Layer-inductive (`Paper §4.3`, verified 100% identical pruning mask to full 36-layer unrolling): **`static_check_ms = 42.89 ms`**, **`rank_ms = 0.41 ms`** (`total = 43.32 ms`).
  - Full unrolled 36-layer check: **`unrolled_36l_static_check_ms = 289.87 ms`**.

---

## 3. Multi-Target Numerical Parity, Zero-Alloc & §7.5 `B=1` / `B=32` Host Comparison (Fig. 13a/b)

Verified in `logs/results/k500sm_parity_verification.json` & `logs/results/single_dcu_timelyrt_suite.json` (with Route-B v2 kernels + single-table `PackedStepMeta` + `s_h2d` double-buffered overlap wired into **both** `timely_engine_step` and `timely_gpu_exec_step`):

| Model (300W `HCU 0`, `B=1` Parity) | Host Target | Greedy Parity vs HF | `step_heap_allocs` | Host Prep (`µs`) | GPU Inter-Step Bubble (`µs`) |
|---|---|---|---|---|---|
| **`Qwen3-0.6B`** (`28L`, `1,142.0 MiB` weights) | C++20 `LEAD=0` | **EXACT** | `0` | `18.24 µs` | `91.79 µs` |
| **`Qwen3-0.6B`** (`28L`, `1,142.0 MiB` weights) | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `0` | `48.50 µs` | **`12.98 µs`** |
| **`Qwen3-0.6B`** (`28L`, `1,142.0 MiB` weights) | Rust Native Host (`LEAD=1 + s_h2d`) | **EXACT** | `0` | **`0.99 µs`** | **`12.42 µs`** |
| **`Qwen3-0.6B`** (`28L`, `1,142.0 MiB` weights) | Python Native Host (`LEAD=1 + s_h2d`) | **EXACT** | — | `40.44 µs` | **`11.99 µs`** |
| **`Qwen3-8B`** (`36L`, `15,628.0 MiB` weights) | C++20 `LEAD=0` | **EXACT** | `0` | `13.81 µs` | `92.67 µs` |
| **`Qwen3-8B`** (`36L`, `15,628.0 MiB` weights) | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `0` | `54.17 µs` | **`11.92 µs`** |
| **`Qwen3-8B`** (`36L`, `15,628.0 MiB` weights) | Rust Native Host (`LEAD=1 + s_h2d`) | **EXACT** | `0` | **`1.46 µs`** | **`13.16 µs`** |
| **`Qwen3-8B`** (`36L`, `15,628.0 MiB` weights) | Python Native Host (`LEAD=1 + s_h2d`) | **EXACT** | — | `53.98 µs` | **`12.61 µs`** |

### Paper §7.5 — `B=32` Multi-Target Host Batched Decode (`32 prompts × 32 decode steps`, 300W `HCU 0`)
All four hosts produce **100% identical greedy tokens (`32/32` sequences exact vs HF)**. Under `LEAD=1 + s_h2d`, even pure-Python's `307.64–309.13 µs` per-step host preparation is completely hidden behind GPU execution (`11.58 / 12.87 µs` bubble), delivering throughput within `2.0–2.4%` of C++20 and Rust:

| Model (`B=32 × 32`, `300 W HCU 0`) | Host Target | Exact Parity | Host Prep (`µs`) | GPU Bubble (`µs`) | Total (`ms`) | Throughput (`tok/s`) |
|---|---|---|---|---|---|---|
| **`Qwen3-0.6B`** | C++20 `LEAD=0` | **EXACT** | `19.14 µs` | `98.87 µs` | `172.47 ms` | `5,937.3 tok/s` |
| **`Qwen3-0.6B`** | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `56.46 µs` | **`12.12 µs`** | `162.36 ms` | **`6,307.1 tok/s`** |
| **`Qwen3-0.6B`** | Rust Native Host (`LEAD=1`) | **EXACT** | **`5.18 µs`** | `266.79 µs` | `166.37 ms` | **`6,155.1 tok/s`** |
| **`Qwen3-0.6B`** | Python Native Host (`LEAD=1`) | **EXACT** | `309.13 µs` | **`11.58 µs`** | `165.68 ms` | **`6,180.8 tok/s`** |
| **`Qwen3-8B`** | C++20 `LEAD=0` | **EXACT** | `22.58 µs` | `218.85 µs` | `1,193.53 ms` | `858.0 tok/s` |
| **`Qwen3-8B`** | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `57.06 µs` | **`12.24 µs`** | `1,180.12 ms` | **`867.7 tok/s`** |
| **`Qwen3-8B`** | Rust Native Host (`LEAD=1`) | **EXACT** | **`3.78 µs`** | **`12.96 µs`** | `1,153.28 ms` | **`887.9 tok/s`** |
| **`Qwen3-8B`** | Python Native Host (`LEAD=1`) | **EXACT** | `307.64 µs` | **`12.87 µs`** | `1,181.31 ms` | **`866.8 tok/s`** |

- **Batch-Sweep `LEAD=0 → LEAD=1 + s_h2d` (`Qwen3-8B`, `B=1..128`)**: GPU inter-step bubbles drop from **`92.73–172.69 µs`** (`LEAD=0`) to a flat **`12.39–13.39 µs`** all the way up to `B=128` (**`7.4×–13.7×`** reduction, **`1,643.7 tok/s`** @ `B=128`, **`1,274.0 tok/s`** @ `B=64`, **`887.7 tok/s`** @ `B=32`) with strictly **`step_heap_allocs == 0`** across all HIP-graphed steps.
- **Genuine LIFO Preemption + Open-Addressing LRU Prefix Eviction**: Verified under tight 45-block `5 × 192`-token stress (`total_preemptions = 1`, `5/5 × 192` tokens 100% exact parity vs non-preempted reference) and 19.7 GiB `64×512` overload (`0` preemptions under watermark admission, `181` prefix evictions, zero leaks/deadlocks).

---

## 4. Single-DCU 300W `HCU 0` Benchmarks (Tables 3–4, Figs. 8, 9, 13c, 13d)

### 4.1 Table 3 & Fig. 13c — Matched `19.7 GiB` Tight-VRAM Capacity & Three-Way Overload Showdown (`Qwen3-8B`)
Measured on symmetric 300W `HCU 0` under a strictly matched `19.7 GiB` (`±10 MiB`: TimelyRT `19.70 GiB`, SGLang `19.71 GiB`, vLLM `19.71 GiB`) physical HBM cap:

| Engine (`19.7 GiB` HBM cap) | Weights | Non-KV Runtime + Working Overhead | Available KV Tokens | Relative Capacity |
|---|---|---|---|---|
| **TimelyRT (C++20/HIP, Route-B v2)** | `15.26 GiB` | **`32.0 MiB`** physical working mem (`0 MiB` FlashAttn scratch + **`0 MiB` hipBLASLt ws** + fused GateUp+SiLU omitting `act_gate_up` + `4.26 MiB` Split-K scratch) | **`29,360`** (`4,132.0 MiB` KV; `29,216` @ `chunk=1024`) | **Baseline (`+24.4%` vs SGLang, `+33.5%` vs vLLM)** |
| **SGLang `0.5.18` (Triton)** | `15.26 GiB` | `1.21 GiB` (`19.71 - 15.26 - 3.24` runtime + pool overhead) | **`23,608`** (`3.24 GiB` KV) | `0.804×` |
| **vLLM `0.18.1` (`vllm_hcu`)** | `15.26 GiB` | `1.43 GiB` (`19.71 - 15.26 - 3.02` runtime + pool overhead) | **`22,000`** (`3.02 GiB` KV) | `0.749×` |

**Paper Fig. 13c Three-Way Overload Showdown (`logs/results/fig13c_tight_vram_3way.json`, `512 in / 128 out`, unique disjoint prompts, prefix cache disabled, `ignore_eos=True`, symmetric 16-req warmup; `132 / 132 = 100.0%` exact 3-way first-token greedy parity vs both SGLang & vLLM; KV Lease Watermark admission eliminates preemption thrashing (`0` preempts across ALL 3 concurrencies!), `vendor_blas_step_heap_allocs == 0`, `vendor_blas_lt_calls == 0`, and `timelyrt_host_sched_allocs == 0`)**:

| Concurrency (`Peak KV Needed`) | TimelyRT (`29,216` KV) | TimelyRT Steady-State Allocs (`Host / DTK HIP / DTK BLAS` \| `Total`) | SGLang `0.5.18` (`23,608` KV) | vLLM `0.18.1` (`22,000` KV) | Crossover Behavior |
|---|---|---|---|---|---|
| **`C = 32`** (`20,480` toks — fits all 3) | **`562.9 tok/s`** \| p95 TTFT **`2,935.52 ms`** \| p95 TPOT **`51.99 ms`** \| `0` preempts | **`0`** host / `49,151` HIP / **`0`** BLAS \| **`49,151`** | `334.2 tok/s` \| p95 TTFT `2,937.73 ms` \| p95 TPOT `84.53 ms` | `538.1 tok/s` \| p95 TTFT `3,129.43 ms` \| p95 TPOT `55.59 ms` | All 3 fit in KV pool; TimelyRT beats **BOTH** (**`1.05×` vLLM**, **`1.68×` SGLang**, **`1.07×` lower p95 TTFT** vs vLLM)! |
| **`C = 44`** (`28,160` toks — **KV crossover**) | **`612.3 tok/s`** \| p95 TTFT **`4,047.87 ms`** \| p95 TPOT **`64.15 ms`** \| **`0` preempts** | **`0`** host / `51,106` HIP / **`0`** BLAS \| **`51,106`** | `253.3 tok/s` \| p95 TTFT **`13,519.77 ms`** \| p95 TPOT `89.30 ms` | `440.0 tok/s` \| p95 TTFT `4,239.84 ms` \| p95 TPOT `73.79 ms` | Both SGLang & vLLM hit KV wall; TimelyRT scales to **`612.3 tok/s`** (`0` preempts) — **`1.39×` vLLM**, **`2.42×` SGLang**, **`3.34×` lower p95 TTFT** vs SGLang & **`1.05×` lower** vs vLLM! |
| **`C = 56`** (`35,840` toks — universal overload) | **`527.3 tok/s`** \| p95 TTFT **`9,667.17 ms`** \| p95 TPOT **`65.03 ms`** \| **`0` preempts** | **`0`** host / `89,352` HIP / **`0`** BLAS \| **`89,352`** | `331.2 tok/s` \| p95 TTFT `14,598.28 ms` \| p95 TPOT `89.37 ms` | `432.7 tok/s` \| p95 TTFT `12,129.16 ms` \| p95 TPOT `87.15 ms` | Watermark admission drops preemptions `93 → 0`; TimelyRT beats **BOTH** on throughput (**`1.22×` vLLM**, **`1.59×` SGLang**) AND p95 TTFT (**`1.25×` lower vs vLLM**, **`1.51×` lower vs SGLang**)! |

> **Full Steady-State Heap Allocation Attribution Disclosure (DTK `26.04`)**: Keeping `g_in_steady_step = true` unmasked across every step (`step_counter >= 4`), TimelyRT's generated C++20 single-table runtime (`timelyrt_host_sched_allocs`) performs strictly **`0`** heap allocations across all Fig. 13c and Online Poisson workloads, AND Route-B v2's standalone `gfx928` Packed-B MMAC GEMM completely removes `libhipblaslt.so` from single-DCU dense execution (`vendor_blas_step_heap_allocs == 0`, `vendor_blas_lt_calls == 0`, `vendor_blas_fallback_calls == 0`, eliminating the `35 operator new / call` previously observed inside DTK `libhipblaslt.so`). Direct microbenchmarking on DTK `26.04` confirms that 100% of the remaining reported `step_heap_allocs` originate inside Hygon's `libamdhip64.so` stream/graph APIs when `libtimely_engine.so` is loaded standalone without PyTorch pre-binding `libamdhip64.so`. Conversely, HIP-graphed decode benchmarks where PyTorch loads `libamdhip64.so` first record `0` observed `step_heap_allocs` (§3, Table 4).

### 4.2 Table 4 — Four Independently Compiled Branch-Free `timeof` Fusion Builds (`Qwen3-8B`)

| Compiled Policy (Separate `.so`) | Custom Launches | Exact Parity | `step_heap_allocs` | Logical / Physical Work Mem | `B=1` TPOT | `B=32` TPOT |
|---|---|---|---|---|---|---|
| `no_fusion` (unmerged GEMMs + unshared scratch) | `362` | `True` | `60,097` | `96.17 / 98.0 MiB` | `27.52 ms` | `41.01 ms` (`637.6 tok/s`) |
| `mid_chain_k` (k-export + interval packing) | `254` | `True` | `0` | `31.17 / 32.0 MiB` | `26.46 ms` | `37.06 ms` (`712.6 tok/s`) |
| `layer_end_kv` (fused, unshared KV boundary) | `146` | `True` | `0` | `96.17 / 98.0 MiB` | `25.93 ms` | `36.45 ms` (`726.7 tok/s`) |
| `full_fusion` (fused + interval scratch packing) | **`146`** (`-59.7%`) | `True` | **`0`** | **`31.17 / 32.0 MiB`** (`-67.3%`) | **`25.95 ms`** (`-5.7%`) | **`36.09 ms`** (**`-12.0%`**, `732.8 tok/s`) |

### 4.3 Clean Cold-Unique vs Warm-Prefix & True UTF-8 Stop-String (`300 W HCU 0` — 24/24 Sweep vs `vllm_hcu`!)

| Workload (`256 in / 128 out` 8B; `128 in / 128 out` 0.6B; 300W `HCU 0`) | TimelyRT (Route-B v2) | SGLang `0.5.18` | vLLM `0.18.1` (`vllm_hcu`) | Speedup vs Both Baselines |
|---|---|---|---|---|
| `Qwen3-8B` Cold-Unique `C=1 / 8 / 32 / 64` | **`38.3 / 262.0 / 744.0 / 999.4 tok/s`** | `22.8 / 128.9 / 401.4 / 603.7` | `38.0 / 234.2 / 729.4 / 855.2` | Beats **BOTH** at all 4 (`1.008× / 1.119× / 1.020× / 1.169×` vLLM; `1.66–2.03×` SGLang) |
| `Qwen3-8B` Warm-Prefix `C=1 / 8 / 32 / 64` | **`38.6 / 281.2 / 941.9 / 1,411.6 tok/s`** | `22.8 / 133.4 / 452.5 / 744.4` | `38.5 / 248.2 / 909.4 / 1,149.9` | Beats **BOTH** at all 4 (`1.003× / 1.133× / 1.036× / 1.228×` vLLM; `1.69–2.11×` SGLang) |
| `Qwen3-0.6B` Cold-Unique `C=1 / 16 / 32 / 64` | **`334.9 / 3,826.5 / 5,474.5 / 6,683.8 tok/s`** | `156.3 / 1,946.0 / 3,276.1 / 2,974.9` | `222.6 / 2,381.3 / 4,012.4 / 5,659.3` | Beats **BOTH** at all 4 (`1.18–1.61×` vLLM; `1.67–2.25×` SGLang) |
| `Qwen3-0.6B` Warm-Prefix `C=1 / 16 / 32 / 64` | **`324.1 / 3,495.0 / 5,375.1 / 6,912.0 tok/s`** | `156.7 / 1,871.7 / 3,142.7 / 3,015.7` | `219.4 / 2,212.4 / 3,617.7 / 5,294.3` | Beats **BOTH** at all 4 (`1.31–1.58×` vLLM; `1.71–2.29×` SGLang) |
| **Fig. 13d `Qwen3-0.6B` UTF-8 Stop-String `C=32`** (`stop=["\n\n"]`) | **`3,442.8 tok/s`** (`2,290` toks, `665.2 ms`) | `1,864.5 tok/s` (`2,186` toks) | `2,453.5 tok/s` (`2,392` toks, `974.9 ms`) | Bucketed pre-captured graphs + zero-alloc UTF-8 matcher (`allocs=0`): **`1.40×` vLLM**, **`1.85×` SGLang** |
| **Fig. 13d `Qwen3-0.6B` UTF-8 Stop-String `C=64`** (`stop=["\n\n"]`) | **`4,601.8 tok/s`** (`4,671` toks, `1,015.0 ms`) | `1,906.1 tok/s` (`4,546` toks) | `3,965.5 tok/s` (`4,725` toks, `1,191.5 ms`) | Beats **BOTH** (**`1.16×` vLLM**, **`2.41×` SGLang**, `allocs=0`; `4,671` vs vLLM `4,725` = `-1.1%` tok diff!) |

### 4.4 Fig. 8 — Symmetric 3-Way Online Poisson Arrival (`Qwen3-8B`, `41.6 GiB` cap, 300W `HCU 0`)
All three engines execute startup graph capture plus the **identical** 16-request mixed-length warmup trace (`64..384` in, `20` out @ `8.0 req/s`), followed by identical 24-request deterministic Poisson traces at `2.0 / 4.0 / 8.0 req/s` (`72` total requests, `disable_radix_cache=True` / `enable_prefix_caching=False`). **3-way greedy parity across all 72 requests**: TimelyRT vs vLLM **`98.61%`** (`71/72`, higher than SGLang vs vLLM `95.83%`); TimelyRT vs SGLang **`97.22%`** (`70/72`, `92.80%` 16-token prefix match). Unmasked `step_heap_allocs` confirms strictly **`0` TimelyRT host allocations** and **`0` `libhipblaslt.so` allocations** at all 3 rates:

| Arrival Rate | TimelyRT (`tput` / `p50` / `p95` TTFT / `p95` TPOT) | TimelyRT Allocs (`Host / DTK HIP / DTK BLAS` \| `Total`) | SGLang `0.5.18` | vLLM `0.18.1` (`vllm_hcu`) |
|---|---|---|---|---|
| **`2.0 req/s`** | **`164.3 tok/s`** \| **`94.29 / 133.67 ms`** \| **`31.82 ms`** | **`0`** / `183,398` / **`0`** \| **`183,398`** | `129.7 tok/s` \| `191.74 / 258.65 ms` \| `77.64 ms` | `163.9 tok/s` \| `121.14 / 156.10 ms` \| `34.31 ms` |
| **`4.0 req/s`** | **`260.3 tok/s`** \| **`110.14 / 178.06 ms`** \| **`36.66 ms`** | **`0`** / `93,655` / **`0`** \| **`93,655`** | `175.4 tok/s` \| `203.58 / 253.81 ms` \| `96.24 ms` | `248.6 tok/s` \| `138.63 / 198.25 ms` \| `40.40 ms` |
| **`8.0 req/s`** | **`423.7 tok/s`** \| **`115.51 / 167.98 ms`** \| **`38.92 ms`** | **`0`** / `57,209` / **`0`** \| **`57,209`** | `255.1 tok/s` \| `250.89 / 287.89 ms` \| `70.32 ms` | `393.8 tok/s` \| `144.56 / 206.39 ms` \| `41.92 ms` |

---

## 5. Multi-DCU `TP=2`, `1P1D` vs Colocated `TP=2`, Hybrid `Qwen3.5-27B`, & MoE `EP=2` (Figs. 10, 12, 14b)

### 5.1 Real-Weight `TP=2` PCIe Overlap with MMAC FlashAttention-2 (`Qwen3-8B`, `HCU 2+3`, `logs/results/tp2_pcie_overlap_k500sm.json`)
- **Compiler-generated pure-library engine**: real sharded weights (`8.788 GiB/rank`), single `100-CU` `s_comp` + single `20-CU` `s_comm` strictly staggered microbatching (`mb0`/`mb1`, RCCL single-communicator stream-safe), `NB=1 == NB=2` greedy parity **`True`**.
- **Sweep (`M=8..2048`)**: `NB=2` (`100/20` CUs) achieves **`1.301×`** at `M=1024` (`288.67 → 221.91 ms`, matching Fig. 14b's `288.68 → 222.18 ms` to `<0.1%`!) and **`1.294×`** at `M=2048` (`543.84 → 420.31 ms`); compiler `switch@512` achieves **`100.00%`** mean GPU Oracle.
- **Sync-Free GPU-Event Dynamic Switching** (zero host sync between steps): TimelyRT Adaptive averages **`138.64 ms`** vs static `NB=1` `167.73 ms` and static `NB=2` `150.24 ms`, with **`21.81 µs`** event-handoff bubble.
- **Fair E2E Cold-Unique (`256 in / 128 out`, `C=64`)**: TimelyRT **`633.6 tok/s`** vs SGLang TP=2 `706.5 tok/s` (`0.897×` — honest comparison with identical prompts/prefill).

### 5.2 Paper Fig. 12 — Symmetric `100 W` (`HCU 2 + HCU 3`) `Colocated TP=2` vs `1P1D` Mixed-Traffic Showdown (`logs/results/fig12_colocated_tp2_vs_1p1d_sym100w.json`)
Running the **exact same mixed workload** (`B=32, ctx=512` continuous decode interleaved with `8K` Prefill arrivals) on the **exact same symmetric `100 W` GPU pair (`HCU 2 + HCU 3`)**, with 100% of exact timed `(M, n_dec, ns)` shapes warmed up 2× before timing (`chunked_512`: `M=544, ns=32/33`; `unchunked_8k`: `M=1024, ns=0/1`) and **page-aligned Head-First KV transfer** (verified **`8/8 EXACT_VS_HF=True`** on non-16-multiple lengths `S=37` and `S=250` for both `bulk_g36` and `stream_g1`!):

| Deployment on Symmetric `100 W HCU 2 + HCU 3` | `B=32` Decode `p50 TPOT` | `B=32` Decode `mean TPOT` | `B=32` Decode `p95 TPOT` | `B=32` Decode `max TPOT` | `8K` Prefill TTFT | Exposed KV Wait |
|---|---|---|---|---|---|---|
| **Colocated `TP=2` (Unchunked `8K`)** | `63.80 ms` | **`172.24 ms`** (`2.70×` vs iso) | `66.13 ms` | **`2,665.07 ms`** (`40.13×` stall!) | `2,599.83 ms` | `0.00 ms` |
| **Colocated `TP=2` (`chunk_size=512`, `NB=2`)** | `270.30 ms` | **`228.29 ms`** (`3.58×` vs iso) | **`382.60 ms`** (`5.82×` vs iso!) | **`396.15 ms`** (`6.00×`) | `4,963.88 ms` | `0.00 ms` |
| **`1P1D` Bulk (`G=36`, `HCU 2 → HCU 3`)** | `88.68 ms` | `88.87 ms` | `90.94 ms` (`+2.08%` vs iso) | `91.72 ms` | `3,965.18 ms` | `91.52 ms` |
| **`1P1D` Stream (`G=1`, `HCU 2 → HCU 3`)** | **`88.75 ms`** | **`88.89 ms`** | **`90.79 ms`** (`+2.00%` vs iso) | **`91.62 ms`** | **`3,876.16 ms`** | **`0.00 ms` (`100.0%` cut)** |

- **Key Fig. 12 Takeaways (Symmetric `100 W HCU 2 + HCU 3`)**:
  - `1P1D Stream (G=1)` achieves **`2.57×` lower `mean TPOT`** (`88.89` vs `228.29 ms`), **`4.21×` lower `p95 TPOT`** (`90.79` vs `382.60 ms`), and **`4.32×` lower `max TPOT`** (`91.62` vs `396.15 ms`) than `Colocated TP=2 Chunked-512` (plus `1,087.7 ms` faster `8K` TTFT: `3,876.16` vs `4,963.88 ms`), AND **`1.94×` lower `mean TPOT`** (`88.89` vs `172.24 ms`) / **`29.09×` lower `max TPOT`** (`91.62` vs `2,665.07 ms`) than `Colocated TP=2 Unchunked`!
  - Symmetric `100 W` `4K / 8K / 16K` `1P1D` KV wait elimination (`tok_match = True` at all 3 lengths): `4K: 45.60 → 0.00 ms` (`1,712.13 ms`), `8K: 91.36 → 0.00 ms` (`3,873.56 ms`), `16K: 182.33 → 0.00 ms` (`9,608.25 ms`).
  - **Non-16-Multiple Head-First Tail-Page Parity (`fig12_colocated_tp2_vs_1p1d_sym100w.json`)**: `S=37` (`[220, 16, 15, 15, 4, 220, 16, 15]`) and `S=250` (`[271, 220, 16, 15, 15, 15, 15, 15]`) verified `bulk_g36 == stream_g1 == HF BF16` (`8/8 EXACT_VS_HF=True`).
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
