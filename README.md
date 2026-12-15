# TimelyRT (`arXiv:2612.14413`) — Hygon DCU `K500SM_AI` Compiler & Serving Reproduction

Standalone, first-principles implementation and real-hardware reproduction of **TimelyRT** (*Compiling Explicit-Time Inference Engines for LLMs*, `arXiv:2612.14413`) targeting **Hygon DCU `K500SM_AI` (`gfx928`, 120 CUs, 63.98 GiB HBM2e, PCIe Gen4 x16 [`16.0 GT/s × 16` sysfs; `13.46 GB/s` cross-root NUMA P2P DMA])** using ROCm/DTK `26.04`, `hipcc`, `hipBLASLt`, `RCCL`, and `Triton`.

All performance claims below are verified by an automated JSON-to-doc consistency gate (`python3 benchmarks/run_reproduction.py --verify-docs`) against authoritative hardware measurements stored in `logs/results/*.json` (closing all Round 1–6 first-principles audit items with zero hand-estimated `~` numbers in report tables).

---

## Architecture Overview

| Stage | Module(s) | Key Capabilities |
|---|---|---|
| **L1 Explicit-Time DSL** | `src/timely/ast_parser.py`, `src/timelyrt/ir/l1_domain.py` | Pure-Python AST parser for `@timely.func`, `@timely.flow`, `@timely.schedule`, `.at(t)`, `timeof(...)`, and per-axis `State` layouts (`paged`, `ring`, `singleton_snap`, `bucketed`). |
| **Static Checker (§3–§4)** | `src/timelyrt/semantics/checker.py`, `src/timelyrt/semantics/time_expr.py`, `src/timelyrt/semantics/presburger.py`, `src/timelyrt/semantics/operational.py` | Linear-time $O(L)$ symbolic dominance + Presburger slice checker (`L=8..128`: `12.114 → 188.584 ms`, `15.57×` vs ideal `16.0×`), catching 100% of 32 injected concurrency bugs and pruning `94.02%` of 468 36-layer schedules in `42.61 ms`. |
| **L1 → L2 → L3 Optimizer (§5)** | `src/timelyrt/passes/lower_l1_to_l2.py`, `src/timelyrt/passes/t_fusion.py`, `src/timelyrt/passes/collective_opt.py`, `src/timelyrt/passes/cost_model.py`, `src/timelyrt/passes/host_kernel_coplan.py`, `src/timelyrt/passes/lower_l2_to_l3.py`, `src/timelyrt/semantics/verifier.py` | AST-driven lowering, `timeof`-respecting kernel fusion (`362 → 146` launches on 8B; `240` merged GEMM launches/step on Hybrid 27B), cross-stream collective handoff annotations, exact HBM co-planning, 100%-programmatic real-GPU Oracle (`100.00%` across 5 deployments), and static L3 zero-alloc verification. |
| **Multi-Target Backends (§6)** | `src/timelyrt/backends/emit_host_cpp.py`, `src/timelyrt/backends/emit_host_rust.py`, `src/timelyrt/backends/emit_host_python.py`, `src/timelyrt/backends/emit_kernel_hip.py`, `src/timelyrt/backends/emit_kernel_triton.py`, `src/timelyrt/backends/emit_multi_dcu_cpp.py`, `src/timelyrt/backends/emit_moe_cpp.py`, `src/timelyrt/backends/emit_hybrid_cpp.py` | L2-fusion-driven pure-library C++20/HIP engines (Dense 1×/TP=2/1P1D, Hybrid 64L `Qwen3.5-27B`, Full-128-Expert MoE `EP=2`), single-kernel on-chip `gfx928` Matrix-Core (`mmac`) FlashAttention-2 (`Dh=128/256`, `0 MiB` scratch), independent Rust & Python single-table hosts with `s_h2d` overlap, and Triton kernels. |

---

## Verified Real-Hardware Scorecard (`K500SM_AI`, `logs/results/*.json`)

| Dimension | Authoritative K500SM Measurement | JSON Source |
|---|---|---|
| **Hardware Calibration (300W `HCU 0`)** | HBM2e copy: **`746.43 GB/s`** \| BF16 GEMM: **`97.11 TFLOP/s`** \| PCIe Gen4 x16 (`16.0 GT/s × 16` sysfs): **`13.46 GB/s`** cross-root NUMA P2P, **`59.4 µs`** (64 KiB) \| HIP launch: **`3.00 µs`** | `logs/results/k500sm_calibration.json` |
| **Table 1 & Fig. 14a Compiler Effort** | All 6 deployments **`56–72` spec LoC** $\to$ `1,240–2,494` generated LoC; cold `hipcc`+`g++` build **`13.22–15.23 s`**, real warm kernel-cached `g++`(+`rustc`) rebuild **`4.51–6.60 s`** (mutating `CHUNK_SIZE` on all 6); $O(L)$ checker scales `12.114 → 188.584 ms` (`L=8..128`, `15.57×`) | `logs/results/table1_compiler_porting_effort.json`, `logs/results/fig14a_checker_scaling.json` |
| **Multi-Target Host Parity (`B=1` & `B=32`)** | `Qwen3-0.6B` & `Qwen3-8B` **EXACT** across HF, C++20, Rust, Python (`B=1` bubbles `12.29–13.30 µs`; **`B=32`** `LEAD=1`: `0.6B` C++/Rust/Py **`3,891.2 / 3,827.1 / 3,836.7 tok/s`** [`11.34–11.62 µs` bubble]; `8B` **`492.1 / 518.8 / 508.2 tok/s`** [`11.30–12.23 µs` bubble]); `0` TimelyRT host allocs across all workloads | `logs/results/k500sm_parity_verification.json`, `logs/results/single_dcu_timelyrt_suite.json` |
| **Table 3 & Fig. 13c Tight-VRAM (`19.7 GiB`)** | TimelyRT **`28,896` KV tokens** (`98.0 MiB` working mem) vs SGLang **`23,608` (`+22.4%`)** & vLLM **`22,000` (`+31.3%`)**; in Fig. 13c (`512 in / 128 out`, `99.24%` first-token parity, `0` TimelyRT host allocs, `0` `librocblas` fallbacks), at `C=44` (`28,160` KV) TimelyRT hits **`396.3 tok/s`** (`0` preempts, p95 TTFT **`4,707.18 ms`**) vs SGLang `253.3 tok/s` (`13,519.77 ms`, **`2.87×`** lower p95 TTFT & **`1.56×`** higher tput!) | `logs/results/single_dcu_timelyrt_suite.json`, `logs/results/fig13c_tight_vram_3way.json` |
| **Table 4 Branch-Free Fusion Ablation** | 4 independently compiled `.so` builds: `362 → 146` launches; physical working mem `152.0 MiB` (`layer_end_kv`) → `98.0 MiB` (`full_fusion`); all 4 `parity=True` | `logs/results/single_dcu_timelyrt_suite.json` |
| **Fig. 13d `Qwen3-0.6B` UTF-8 Stop-String** | Zero-alloc static UTF-8 matcher (`stop=["\n\n"]`): `4,464` toks (`C=64`, `-1.8%` vs SGLang `4,546`, `-5.5%` vs vLLM `4,725`); **`2,097.5 tok/s`** vs SGLang **`1,906.1 tok/s` (`1.10×`)**, vLLM `3,965.5 tok/s` | `logs/results/single_dcu_timelyrt_suite.json`, `logs/results/sglang_baseline_0.6b.json`, `logs/results/vllm_baseline_0.6b.json` |
| **Fig. 8 Symmetric Online Poisson (`41.6 GiB`)** | Identical 16-req mixed warmup + 72-req trace (`2/4/8 req/s`): TimelyRT **`138.6 / 180.2 / 265.3 tok/s`** (p95 TTFT **`177.05 / 219.81 / 238.39 ms`**) beats SGLang (`129.7 / 175.4 / 255.1 tok/s`, p95 TTFT `258.65 / 253.81 / 287.89 ms`) at every rate (`0` TimelyRT host allocs, `0` fallbacks) | `logs/results/online_poisson_timelyrt_8b.json`, `logs/results/online_poisson_sglang_8b.json`, `logs/results/online_poisson_vllm_8b.json`, `logs/results/online_poisson_3way_summary.json` |
| **Fig. 10 Real-Weight `TP=2` MMAC (`HCU 2+3`)** | Sharded `Qwen3-8B` (`8.788 GiB/rank`), single-comm staggered `NB=2` (`100/20` CUs): **`1.301×`** @ `M=1024` (`288.67 → 221.91 ms`), **`100.00%`** GPU Oracle (`switch@512`), sync-free dynamic trace **`138.64 ms`** vs static `NB=1` `167.73 ms` (`21.81 µs` switch bubble), E2E `C=64: 633.6 tok/s` | `logs/results/tp2_pcie_overlap_k500sm.json`, `logs/results/sglang_tp2_baseline_8b.json` |
| **Fig. 12 Symmetric `100 W` `Colocated TP=2` vs `1P1D`** | Exact-warmup on identical `100 W HCU 2+3` (`B=32 ctx=512` + `8K` prefill): `1P1D Stream (G=1)` keeps `B=32` `mean / p95 / max TPOT` at **`90.38 / 92.27 / 93.25 ms`** (`0.00 ms` KV wait) — **`2.48×`** lower mean & **`4.02×`** lower p95 TPOT than `Colocated Chunked-512` (`224.13 / 370.93 / 381.53 ms`), and **`1.90×`** lower mean / **`28.51×`** lower max TPOT than `Colocated Unchunked` (`172.09 / 2,658.43 ms`) | `logs/results/fig12_colocated_tp2_vs_1p1d_sym100w.json`, `logs/results/1p1d_streaming_k500sm.json` |
| **Hybrid `Qwen3.5-27B` (Matched `58.86 GiB`, Merged GEMMs)** | L2-driven merged projections (**`240` GEMM launches saved/step**), aligned L2 `memory_plan` (`50.096 GiB`): **`EXACT_VS_HF=True`** & **8/8 EXACT vs vLLM**; **`50,240`** actual KV tokens (**`2.67×`** vLLM's `18,816`, **`2.56×`** uniform 64L); **`13.05×`** auto-hit `1024+64` TTFT (`3,839.44 → 294.16 ms`, **`2.87×`** faster than vLLM `844.03 ms`), `B=4` TPOT **`209.44 ms`** (`19.1 tok/s`, full 4×8 tokens persisted: `4/4` hits, `25/32` matched) | `logs/results/hybrid_27b_k500sm.json`, `logs/results/hybrid_27b_vllm_baseline.json`, `logs/results/hybrid_27b_sglang_baseline.json` |
| **MoE `EP=2` Full-128-Expert (`HCU 2+3`)** | Complete peer exchange across ALL 128 experts, CU-masked `s_exp[0..3]` (`104/16`), independent CPU FP32 128-expert parity (`0.000000` / `0.000216`); bucketed **`1.14×–1.44×`** over serial; cost model naturally selects `NB=1` at `M <= 1024` | `logs/results/moe_ep2_k500sm.json` |
| **Fig. 14b 5-Deployment Real-GPU Oracle** | **`100.00%`** mean of exhaustive real-GPU Oracle across **5 deployments / 27 hardware candidates** (100% programmatic mapping from `comp.summary["schedule_plan"]`, zero hardcoded keys) | `logs/results/fig14b_multi_deploy_oracle.json` |

---

## Quick Verification Commands

```bash
# 1. Run full unit + static checker (32 concurrency bugs) + AST-to-codegen fidelity + cost model + multi-target test suite
python3 scripts/run_tests.py tests/unit tests/checker tests/codegen

# 2. Regenerate scorecard & run hardened JSON-to-doc + zero-`~` + file-path consistency gate
python3 benchmarks/run_reproduction.py --verify-docs
```

See [docs/reproduction_report.md](docs/reproduction_report.md) for the complete technical analysis, [docs/paper_audit.md](docs/paper_audit.md) for the first-principles hardware audit, and [docs/experiment_log.md](docs/experiment_log.md) for the chronological iteration log.
