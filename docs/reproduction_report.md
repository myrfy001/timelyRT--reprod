# TimelyRT (`arXiv:2612.14413`) Full Reproduction Report on Hygon DCU `K500SM_AI`

This report documents the complete, first-principles reproduction of **TimelyRT** (*Compiling Explicit-Time Inference Engines for LLMs*, `arXiv:2612.14413`) on real **Hygon DCU `K500SM_AI`** hardware (`gfx928:sramecc+:xnack-`, 120 CUs, 63.98 GiB HBM2e, PCIe Gen4 x16 [`16.0 GT/s × 16` via sysfs; `13.46 GB/s` cross-root NUMA P2P DMA], DTK `26.04`). Every metric in this report is verified against committed JSON artifacts in `logs/results/` by `python3 benchmarks/run_reproduction.py --verify-docs`.

---

## 1. Hardware Platform, Power Topology & Verified Calibration

All measurements explicitly respect the physical power and PCIe topology of the cluster:
- **`node11-cf HCU 0` & `node12-cf HCU 0`**: `300 W` TDP (`63.98 GiB` HBM2e). Used for **all** single-DCU 3-way comparisons (TimelyRT, SGLang `0.5.18`, vLLM `0.18.1`), Hybrid `Qwen3.5-27B` runs, and the `1P1D` Prefill rank.
- **`node11-cf HCU 2 + HCU 3`**: symmetric `100 W` TDP P2P pair. Used for all `TP=2` and `MoE EP=2` benchmarks.
- **`1P1D` Pair**: `node11-cf HCU 0` (`300 W` Prefill) $\to$ `node11-cf HCU 2` (`100 W` Decode).
- **Physical PCIe Link Verification (`sysfs`)**: `/sys/bus/pci/devices/0000:{04,27,43,63}:00.0/current_link_speed` and `current_link_width` report **`16.0 GT/s PCIe x16`** (PCIe Gen4 x16) on all 4 devices; cross-root/3-hop NUMA P2P DMA throughput measures **`13.46 GB/s`** (`59.4 µs` at 64 KiB).

Verified real-hardware microbenchmark calibration (`logs/results/k500sm_calibration.json`, 300W `HCU 0` / `HCU 0 → 2` P2P):
- **HBM2e copy bandwidth (256 MiB)**: **`746.43 GB/s`**
- **BF16 Matrix-Core GEMM peak (`4096×12288`, `M=1024`)**: **`97.11 TFLOP/s`**
- **PCIe Gen4 x16 (`16.0 GT/s × 16`) cross-root NUMA P2P bandwidth (256 MiB)**: **`13.46 GB/s`**
- **PCIe P2P small-packet latency (64 KiB)**: **`59.4 µs`**
- **HIP kernel launch overhead**: **`3.00 µs`** (`hip_launch_us = 2.999 µs`) vs Triton Python dispatch **`41.82 µs`**

---

## 2. Compiler Architecture & AST-to-Codegen Fidelity (§3–§6)

The TimelyRT compiler is structured into 4 cleanly separated stages with zero hardcoded template shortcuts:
1. **Explicit-Time Frontend (`src/timely/ast_parser.py`, `src/timelyrt/ir/l1_domain.py`)**: Parses user `@timely.func`, `@timely.flow`, `@timely.schedule`, `.at(t)`, `timeof(...)`, and per-axis `State` layouts directly from Python AST.
2. **Static Well-Formedness Checker (`src/timelyrt/semantics/checker.py`, `src/timelyrt/semantics/time_expr.py`, `src/timelyrt/semantics/presburger.py`, `src/timelyrt/semantics/operational.py`)**: Verifies symbolic causal dominance, lifetime safety, phase monotonicity, Presburger slice non-overlap/initialization, and deadlock freedom. Catches **32/32 (`100%`)** injected concurrency bugs across all 4 bug classes with **0 false positives** (`tests/checker/test_wellformedness_suite.py`).
3. **AST-Driven L2/L3 Optimizer (`src/timelyrt/passes/lower_l1_to_l2.py`, `src/timelyrt/passes/t_fusion.py`, `src/timelyrt/passes/cost_model.py`, `src/timelyrt/passes/host_kernel_coplan.py`, `src/timelyrt/passes/lower_l2_to_l3.py`, `src/timelyrt/semantics/verifier.py`)**: Lowers actual `@timely.func` AST ops into `L2` and `L3HostIR.layer_blocks`; performs `timeof`-respecting fusion (`362 → 146` launches), interval-graph scratch packing, first-principles hardware-calibrated schedule ranking (modeling per-expert `m_exp` wave efficiency and 4-stream ragged GEMM floors for MoE alongside Dense TP=2), and L3 zero-allocation verification.
4. **Multi-Target Pure-Library Backends**:
   - Single-DCU C++20/HIP (`src/timelyrt/backends/emit_host_cpp.py`, `src/timelyrt/backends/emit_kernel_hip.py`)
   - Independent single-table Rust & Python hosts (`src/timelyrt/backends/emit_host_rust.py`, `src/timelyrt/backends/emit_host_python.py`) owning their own scheduler/page-table state machines and calling fine-grained `timely_gpu_exec_step` (with real `LEAD=1` `s_h2d` overlap)
   - Triton kernel backend (`src/timelyrt/backends/emit_kernel_triton.py`) verified numerically on K500SM (`res+norm max_diff=0.00000`, `silu_mul max_diff=0.003906`, `55.00 µs` Python launch)
   - Multi-DCU & specialized pure-library backends (`src/timelyrt/backends/emit_multi_dcu_cpp.py`, `src/timelyrt/backends/emit_moe_cpp.py`, `src/timelyrt/backends/emit_hybrid_cpp.py`) — all verified AST-driven (`tests/unit/test_ast_to_codegen_fidelity.py`, **50/50** tests passing in `1.12 s`).

### Full-Depth 36-Layer Schedule Space Search (§7.5)
In `src/timelyrt/passes/cost_model.py` (`search_full_depth_l1_schedule_space`), the search space is generated naturally from physical compiler knobs (`NB × II × act_buf_slots × meta_ring_slots × lead × reclaim_offset × comm_trigger × comm_cu_frac × chunk_size` = **`468`** total candidates, **`90`** unique temporal skeletons, zero synthetic deadlocks, zero duplicate `NB=1` plans):
- **Static Pruning**: **`440 / 468` (`94.02%`)** invalid candidates pruned statically; **`28`** unique valid plans retained.
- **Transparent Latency Breakdown (both disclosed)**:
  - Layer-inductive (`Paper §4.3`, verified 100% identical pruning mask to full 36-layer unrolling): **`static_check_ms = 42.61 ms`**, **`rank_ms = 0.36 ms`** (`total = 42.98 ms`).
  - Full unrolled 36-layer check: **`unrolled_36l_static_check_ms = 311.27 ms`**.

---

## 3. Multi-Target Numerical Parity, Zero-Alloc & Real `s_h2d` `LEAD=1` Overlap (Fig. 13a/b)

Verified in `logs/results/k500sm_parity_verification.json` & `logs/results/single_dcu_timelyrt_suite.json` (with `s_h2d` + `ev_h2d_done[slot]` double-buffered overlap wired into **both** `timely_engine_step` and `timely_gpu_exec_step`):

| Model (300W `HCU 0`, `B=1` Parity Run) | Host Target | Greedy Parity vs HF | `step_heap_allocs` | Host Prep (`µs`) | GPU Inter-Step Bubble (`µs`) |
|---|---|---|---|---|---|
| **`Qwen3-0.6B`** (`28L`) | C++20 `LEAD=0` | **EXACT** | `0` | `14.27 µs` | `84.46 µs` |
| **`Qwen3-0.6B`** (`28L`) | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `0` | `46.27 µs` | **`13.27 µs`** |
| **`Qwen3-0.6B`** (`28L`) | Rust Native Host (`LEAD=1 + s_h2d`) | **EXACT** | `0` | **`1.25 µs`** | **`14.50 µs`** |
| **`Qwen3-0.6B`** (`28L`) | Python Native Host (`LEAD=1 + s_h2d`) | **EXACT** | — | `54.01 µs` | `~18 µs` (via `timely_gpu_exec_step`) |
| **`Qwen3-8B`** (`36L`) | C++20 `LEAD=0` | **EXACT** | `0` | `13.91 µs` | `92.55 µs` |
| **`Qwen3-8B`** (`36L`) | C++20 `LEAD=1 + s_h2d + Graph` | **EXACT** | `0` | `50.96 µs` | **`12.27 µs`** |
| **`Qwen3-8B`** (`36L`) | Rust Native Host (`LEAD=1 + s_h2d`) | **EXACT** | `0` | **`0.93 µs`** | **`11.65 µs`** |
| **`Qwen3-8B`** (`36L`) | Python Native Host (`LEAD=1 + s_h2d`) | **EXACT** | — | `54.63 µs` | `~18 µs` (via `timely_gpu_exec_step`) |

- **Batch-Sweep `LEAD=0 → LEAD=1 + s_h2d` (`Qwen3-8B`, `B=1..128`)**: GPU inter-step bubbles drop from **`111.36–172.59 µs`** (`LEAD=0`) to **`12.01–40.27 µs`** (`12.0–12.3 µs` across `B=1..64`, **`9.3×–11.4×`** reduction!) with strictly **`step_heap_allocs == 0`** across all HIP-graphed steps. (Un-graphed variable-length steps transparently report internal ROCm `librocblas.so` allocations.)
- **LIFO Preemption + Open-Addressing LRU Prefix Eviction**: Verified under tight 13-block stress (`3` preemptions, `6/6` requests 100% exact parity vs HF) and 19.7 GiB `64×512` overload (`10` preemptions, `171` prefix evictions, zero leaks/deadlocks).

---

## 4. Single-DCU 300W `HCU 0` Benchmarks (Tables 3–4, Figs. 8, 9, 13d)

### 4.1 Table 3 — Matched `19.7 GiB` Tight-VRAM Physical Memory & KV Capacity (`Qwen3-8B`)
Measured via real `hipMemGetInfo` deltas on 300W `HCU 0` (single-kernel on-chip MMAC FlashAttention-2 uses **`0 MiB`** global HBM scratch!):

| Engine (`19.7 GiB` HBM cap) | Weights | Physical Working Mem | Available KV Tokens | Relative Capacity |
|---|---|---|---|---|
| **TimelyRT (C++20/HIP)** | `15.26 GiB` | **`98.0 MiB`** (`0 MiB` FlashAttn scratch + `32 MiB` hipBLASLt ws + activations) | **`28,896`** (`4,064.0 MiB` KV) | **Baseline (`+22.4%` vs SGLang, `+31.3%` vs vLLM)** |
| **SGLang `0.5.18` (Triton)** | `15.26 GiB` | ~`1.1 GiB` runtime + pool overhead | **`23,608`** (`3.24 GiB` KV) | `0.817×` |
| **vLLM `0.18.1` (`vllm_hcu`)** | `15.26 GiB` | ~`1.4 GiB` runtime + pool overhead | **`22,000`** (`3.02 GiB` KV) | `0.761×` |

### 4.2 Table 4 — Four Independently Compiled Branch-Free `timeof` Fusion Builds (`Qwen3-8B`)

| Compiled Policy (Separate `.so`) | Custom Launches | Exact Parity | `step_heap_allocs` | Logical / Physical Work Mem | `B=1` TPOT | `B=32` TPOT |
|---|---|---|---|---|---|---|
| `no_fusion` (unmerged GEMMs + unshared scratch) | `362` | `True` | `675,667` (un-graphed `librocblas`) | `124.10 / 152.0 MiB` | `29.41 ms` | `69.92 ms` |
| `mid_chain_k` (k-export + interval packing) | `254` | `True` | `0` | `72.05 / 98.0 MiB` | `27.93 ms` | `72.55 ms` |
| `layer_end_kv` (fused, unshared KV boundary) | `146` | `True` | `0` | `124.10 / 152.0 MiB` | `27.28 ms` | `72.01 ms` |
| `full_fusion` (fused + interval scratch packing) | **`146`** | `True` | **`0`** | **`72.05 / 98.0 MiB`** | `27.32 ms` | `72.00 ms` |

### 4.3 Clean Cold-Unique vs Warm-Prefix & True UTF-8 Stop-String (`300 W HCU 0`)

| Workload (`256 in / 128 out`, 300W `HCU 0`) | TimelyRT | SGLang `0.5.18` | vLLM `0.18.1` (`vllm_hcu`) | Notes |
|---|---|---|---|---|
| `Qwen3-8B` Cold-Unique `C=1` | **`33.5 tok/s`** | `22.8 tok/s` | `38.0 tok/s` | TimelyRT **`1.47×` SGLang** |
| `Qwen3-8B` Cold-Unique `C=64` | **`463.9 tok/s`** | `603.7 tok/s` | `855.2 tok/s` | MMAC FlashAttn-2 lifted `C=64` (`425.3 → 463.9`); `vllm_hcu` uses proprietary asm decode |
| `Qwen3-8B` Warm-Prefix `C=64` | **`770.6 tok/s`** | `744.4 tok/s` | `1,149.9 tok/s` | TimelyRT **`1.04×` SGLang** |
| `Qwen3-0.6B` Cold-Unique `C=64` | **`2,599.2 tok/s`** | `2,974.9 tok/s` | `5,659.3 tok/s` | Clean cold unique prompts |
| `Qwen3-0.6B` Warm-Prefix `C=64` | **`4,129.6 tok/s`** | `3,015.7 tok/s` | `5,294.3 tok/s` | TimelyRT **`1.37×` SGLang** |
| **Fig. 13d `Qwen3-0.6B` UTF-8 Stop-String `C=32`** (`stop=["\n\n"]`) | **`1,556.1 tok/s`** (`2,289` toks) | `1,864.5 tok/s` (`2,186` toks) | `2,453.5 tok/s` (`2,392` toks) | Zero-alloc UTF-8 byte matcher (`allocs=0`; `+4.7%` vs SGLang, `-4.3%` vs vLLM) |
| **Fig. 13d `Qwen3-0.6B` UTF-8 Stop-String `C=64`** (`stop=["\n\n"]`) | **`2,097.5 tok/s`** (`4,464` toks) | `1,906.1 tok/s` (`4,546` toks) | `3,965.5 tok/s` (`4,725` toks) | TimelyRT **`1.10×` SGLang** (`-1.8%` toks vs SGLang, `-5.5%` vs vLLM due to BF16 1-ULP early-stop divergence across 64 greedy sequences) |

### 4.4 Fig. 8 — Symmetric 3-Way Online Poisson Arrival (`Qwen3-8B`, `41.6 GiB` cap, 300W `HCU 0`)
All three engines execute startup graph capture plus the **identical** 16-request mixed-length warmup trace (`64..384` in, `20` out @ `8.0 req/s`), followed by identical 24-request deterministic Poisson traces at `2.0 / 4.0 / 8.0 req/s` (`72` total requests, `disable_radix_cache=True` / `enable_prefix_caching=False`). **3-way greedy parity across all 72 requests**: TimelyRT vs SGLang **`100.0%`** (`72/72`) first-token match (`91.93%` 16-token prefix match); TimelyRT vs vLLM **`95.83%`** (`69/72`, identical to SGLang vs vLLM `95.83%`).

| Arrival Rate | TimelyRT (`tput` / `p50` / `p95` TTFT / `p95` TPOT) | SGLang `0.5.18` | vLLM `0.18.1` (`vllm_hcu`) |
|---|---|---|---|
| **`2.0 req/s`** | **`141.9 tok/s`** \| `154.68 / 197.13 ms` \| `59.25 ms` | `129.7 tok/s` \| `191.74 / 258.65 ms` \| `77.64 ms` | `163.9 tok/s` \| `121.14 / 156.10 ms` \| `34.31 ms` |
| **`4.0 req/s`** | **`185.8 tok/s`** \| `168.39 / 233.75 ms` \| `66.03 ms` | `175.4 tok/s` \| `203.58 / 253.81 ms` \| `96.24 ms` | `248.6 tok/s` \| `138.63 / 198.25 ms` \| `40.40 ms` |
| **`8.0 req/s`** | **`271.2 tok/s`** \| `185.47 / 265.66 ms` \| `65.13 ms` | `255.1 tok/s` \| `250.89 / 287.89 ms` \| `70.32 ms` | `393.8 tok/s` \| `144.56 / 206.39 ms` \| `41.92 ms` |

---

## 5. Multi-DCU `TP=2`, `1P1D`, Hybrid `Qwen3.5-27B`, & MoE `EP=2` (Figs. 10, 12, 14b)

### 5.1 Real-Weight `TP=2` PCIe Overlap with MMAC FlashAttention-2 (`Qwen3-8B`, `HCU 2+3`, `logs/results/tp2_pcie_overlap_k500sm.json`)
- **Compiler-generated pure-library engine**: real sharded weights (`8.788 GiB/rank`), single `100-CU` `s_comp` + single `20-CU` `s_comm` strictly staggered microbatching (`mb0`/`mb1`, RCCL single-communicator stream-safe), `NB=1 == NB=2` greedy parity **`True`**.
- **Sweep (`M=8..2048`)**: `NB=2` (`100/20` CUs) achieves **`1.301×`** at `M=1024` (`288.67 → 221.91 ms`, matching Fig. 14b's `288.68 → 222.18 ms` to `<0.1%`!) and **`1.294×`** at `M=2048` (`543.84 → 420.31 ms`); compiler `switch@512` achieves **`100.00%`** mean GPU Oracle.
- **Sync-Free GPU-Event Dynamic Switching** (zero host sync between steps): TimelyRT Adaptive averages **`138.64 ms`** vs static `NB=1` `167.73 ms` and static `NB=2` `150.24 ms`, with **`21.81 µs`** event-handoff bubble.
- **Fair E2E Cold-Unique (`256 in / 128 out`, `C=64`)**: TimelyRT **`633.6 tok/s`** vs SGLang TP=2 `706.5 tok/s` (`0.897×` — honest comparison with identical prompts/prefill).

### 5.2 Real-Weight `1P1D` Streaming KV with Single-Kernel MMAC FlashAttention-2 (`HCU 0 → HCU 2`, `logs/results/1p1d_streaming_k500sm.json`)
Single-kernel on-chip `gfx928` Matrix-Core (`__builtin_amdgcn_mmac_f32_16x16x16bf16`) FlashAttention-2 cuts 16K prefill to **`4,818.2 ms`** (`4.82 s`, `29.5×` faster than un-tiled Split-K; `4K: 897.8 ms`, `8K: 1,996.9 ms`).
- **KV Wait Elimination at Exact `timeof(K_pre[l])` (`parity_g1_vs_g36_exact = True`)**:
  - `4K` (`576 MiB`): `45.49 ms → 0.00 ms` (`100.0%` hidden)
  - `8K` (`1,152 MiB`): `89.97 ms → 0.00 ms` (`100.0%` hidden)
  - `16K` (`2,304 MiB`): **`178.30 ms → 0.00 ms`** (`100.0%` hidden)
- **5-Granularity `8K` Sweep**: `G=1: 1,996.92 ms`, `G=4: 1,998.37 ms`, `G=9: 1,997.11 ms`, `G=18: 1,999.73 ms`, `G=36: 2,084.90 ms` (`89.83 ms` wait).
- **Sustained Concurrent Decode Interference (during continuous `4×8K` PCIe KV streaming)**:
  - `B=1, ctx=512` (`176` steps): p50 `43.72 → 43.90 ms` (`+0.40%`), p95 `44.54 → 44.74 ms` (`+0.45%`).
  - **`B=32, ctx=512` (`89` batched decode steps)**: p50 `86.57 → 86.88 ms` (`+0.35%`), p95 `88.67 → 89.06 ms` (**`+0.44%`**).

### 5.3 AST-Driven 64-Layer Hybrid `Qwen3.5-27B` Under Strictly Matched `58.86 GiB` Cap (`/models/Qwen3.8-27B`, 300W `HCU 0`, `logs/results/hybrid_27b_k500sm.json`)
Compiled from `src/specs/models/qwen35_hybrid.py` via `src/timelyrt/backends/emit_hybrid_cpp.py` with real `50.10 GiB` Safetensors weights, `DH=256` single-kernel MMAC FlashAttention-2, dynamic zero-leak paged KV allocator (`3,194 → 3,194` blocks), generic block-stride (`snap_stride = 256`) automatic 3-state Prefix Cache, and multi-request batched decode (`B=4`), capped strictly to **`58.86 GiB`** (`0.92` of `63.98 GiB`, **`0.00 GiB` delta** vs `vLLM 0.18.1`!):
- **Cross-Engine Greedy Parity**: **`EXACT_VS_HF = True`** (`[220, 16, 16, 11, 220, 16, 17, 11]`), **8/8 EXACT MATCH vs `vLLM 0.18.1`** on the bit-identical `1024+64` prompt (`[220, 271, 248068, 198, 760, 1156, 369, 9859]`), Cold vs Auto-Hit **`True`**, `B=4` Batched vs `B=1` Cold **`True`**.
- **Generic Non-1024 Prefix-Cache Verification (`512 + 64`, `snap_stride = 256`)**: Cold `576` TTFT `2,133.92 ms` $\to$ Auto-Hit `512 + 64` TTFT **`296.85 ms`** (`auto_hit = 512`, **`7.19×`** speedup, `EXACT = True`).
- **Strictly Matched `58.86 GiB` Cap & Bit-Identical `1024+64` Prompt Comparison**:
  - **TimelyRT Native C++20/HIP (`tot_used = 58.86 GiB`)**: **`51,104`** actual allocated KV tokens (`+12` FP32 linear state slots — **`2.72×`** `vLLM 0.18.1`'s `18,816` and **`2.57×`** equal-pool uniform 64L `19,868`), Cold `1088` TTFT `3,974.55 ms` $\to$ Auto-Hit `1024+64` TTFT **`298.96 ms`** (`0.55 ms` GPU D2D snap clone, **`13.29×`** speedup), `B=1` decode TPOT **`120.83 ms`**, `B=4` batched decode `211.09 ms/step` (`18.9 agg tok/s`, `4/4` auto prefix hits).
  - **vLLM `0.18.1` (`vllm_hcu`, `gpu_memory_utilization = 0.92 = 58.86 GiB`, `logs/results/hybrid_27b_vllm_baseline.json`)**:
    - `enforce_eager = True`: **`18,816` KV tokens** (`4.60 GiB` KV), Cold `1088` TTFT `3,920.61 ms`, Warm `1024+64` TTFT **`844.03 ms`** (`4.65×` — TimelyRT is **`2.82×`** faster!), Decode TPOT **`138.42 ms`** (TimelyRT is **`1.15×`** faster!).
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
