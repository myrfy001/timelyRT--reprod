# TimelyRT-Reprod (Hygon DCU K500SM)

Clean-room compiler framework implementation and real-hardware reproduction of **TimelyRT: Compiling LLM Serving Engines with Explicit Time** ([arXiv:2612.14413](https://arxiv.org/pdf/2612.14413)) on **Hygon DCU K500SM_AI** (`gfx928`, 120 CUs, 63.98 GiB HBM2e, PCIe Gen3 x16, DTK 26.04 / HIP / `hipBLASLt` / RCCL / Triton).

## Verified Reproduction Highlights (K500SM_AI)

| Benchmark / Claim | Measured K500SM_AI Result | Source JSON |
| :--- | :--- | :--- |
| **Compiler & Formal Checker** | **45/45** tests pass; **32/32** injected concurrency bugs caught (0 FP); $O(L)$ scaling (`L=8: 12.6ms → L=128: 157.4ms`) | `tests/` |
| **End-to-End Multi-Target Parity** | **100% token-exact match** across HF PyTorch BF16, TimelyRT C++20 (`LEAD=0`, `LEAD=1+HIPGraph+Prefix`), Python, & Rust (`Qwen3-0.6B` 56 LoC, `Qwen3-8B` 63 LoC) | [k500sm_parity_verification.json](logs/results/k500sm_parity_verification.json) |
| **Host-Bound `Qwen3-0.6B` (Fig. 13d)** | `C=64`: **4,709.6 tok/s** (**1.53× SGLang 0.5.18**, **94.3% vLLM 0.18.1**); `C=32`: **3,841.5 tok/s** (**1.19× SGLang**) | [single_dcu_timelyrt_suite.json](logs/results/single_dcu_timelyrt_suite.json) |
| **Dense `Qwen3-8B` (Fig. 9)** | `C=1..64`: **32.4 / 156.6 / 513.5 / 826.9 tok/s** (**1.23–1.53× SGLang 0.5.18**); `B=1` TPOT **27.21 ms**; `B=128` decode **1,092.5 tok/s** | [single_dcu_timelyrt_suite.json](logs/results/single_dcu_timelyrt_suite.json) |
| **`LEAD=1` GPU Bubble (Fig. 13a/b)** | Single-table CPU prep **22.5–48.7 µs** (`B=1..128`); GPU bubble cut **100.2–128.3 µs → 15.3–19.0 µs** (**6.6×–7.2×**, `<0.05%` stall) | [single_dcu_timelyrt_suite.json](logs/results/single_dcu_timelyrt_suite.json) |
| **`t`-Preserving Fusion (Table 4)** | `362 → 146` launches (**-59.7%**), **100% exact token parity** across all 4 policies | [single_dcu_timelyrt_suite.json](logs/results/single_dcu_timelyrt_suite.json) |
| **Tight-VRAM 19.7 GiB (Table 3)** | Working memory **40.05 MiB**, usable KV **28,416 tokens**, **1 H2D/step** | [single_dcu_timelyrt_suite.json](logs/results/single_dcu_timelyrt_suite.json) |
| **TP=2 PCIe + CU Masking (Fig. 10/14b)** | Small (`8–64`): `0.54–0.67×`; Large (`512–4096`): **1.19–1.20×** (100/20 CUs); **99.96%** oracle; BurstGPT **+25% SLO** | [tp2_pcie_overlap_k500sm.json](logs/results/tp2_pcie_overlap_k500sm.json) |
| **1P1D KV Streaming (Fig. 3b/11)** | `4K`: **99.99%** cut; `8K`: **100.0%** cut; `16K`: `179.15 → 2.21 ms` (**98.77%** cut, confirms tail-wait audit) | [1p1d_streaming_k500sm.json](logs/results/1p1d_streaming_k500sm.json) |
| **Hybrid `Qwen3.5-27B` (Fig. 12)** | **3.52×** KV capacity on 64 GiB K500SM (`133,471` vs `37,899`); 48L linear snapshot restore **0.212 ms** vs `2,061.6 ms` recompute | [hybrid_27b_k500sm.json](logs/results/hybrid_27b_k500sm.json) |
| **MoE EP=2 `Qwen3-30B-A3B`** | Grouped expert GEMMs **2.19×–3.29×** vs serial per-expert launches | [moe_ep2_k500sm.json](logs/results/moe_ep2_k500sm.json) |

See [docs/reproduction_report.md](docs/reproduction_report.md) for the complete analysis, [docs/paper_audit.md](docs/paper_audit.md) for critical paper discrepancies verified empirically, and [docs/experiment_log.md](docs/experiment_log.md) for the iteration-by-iteration engineering log.

## Directory Layout

| Directory | Responsibility |
| :--- | :--- |
| `src/timely/` | **[M1]** Timely Frontend DSL (`@timely.func`, `timely.State`, `@timely.flow`, `@timely.schedule`, `@timely.hardware`) and Python AST-to-L1 parser |
| `src/timelyrt/ir/` | **[M2]** Three-Layer TimelyRT IR (`L1 Domain IR`, `L2 Unified Optimization IR`, `L3 Host IR` & `L3 Kernel IR`) + MLIR-style printer |
| `src/timelyrt/semantics/` | **[M3]** Formal `t`-calculus, small-step operational semantics (`St-Start`/`St-Finish`/`St-Tick`), Presburger affine slice solver, $O(L)$ static well-formedness checker, L3 zero-alloc verifier |
| `src/timelyrt/passes/` | **[M4]** L1→L2→L3 passes: single-table host-kernel co-planning, `t`-driven streams/events/ring-buffers/HIP-Graph, `t`-preserving fusion, collective rewrites, analytical cost model & adaptive `NB=1/NB=2` search |
| `src/timelyrt/backends/` | **[M5]** Backend `describe()` callbacks & multi-target emitters: Host (`C++20`, `Python`, `Rust`) + Kernel (`HIP C++`, `Triton`) |
| `src/timelyrt/runtime/` | **[M6]** Thin native support headers (`timely_hip_rt.hpp`, `timely_ffi.h`) for HIP/auto-tuned `hipBLASLt`/RCCL/CU-Masking/Safetensors |
| `src/specs/` | **[M7]** Modular Timely deployment specs (≤150 LoC each: `models/`, `flows/`, `hardware/`) |
| `tests/` | Automated unit, static checker (32 injected bugs & $O(L)$ scaling), multi-target codegen, and real K500SM numerical parity tests |
| `benchmarks/` | K500SM calibration, single-DCU suite, TP=2 PCIe overlap, 1P1D streaming, Hybrid 27B, MoE EP=2, SGLang/vLLM baselines, and master scorecard generator |
| `scripts/` | Zero-dependency test runner (`run_tests.py`) and remote SSH/Docker sync/exec scripts for Hygon DCU K500SM |
| `docs/` | Architecture spec, critical paper audit, iterative experiment log, and final reproduction report |
| `logs/results/` | Structured reproducible JSON outputs and master `reproduction_scorecard.json` (raw logs live in gitignored `logs/raw/`) |

## Quick Start

```bash
# 1. Run compiler unit, checker (32 bugs + O(L) scaling), and multi-target codegen tests locally
python3 scripts/run_tests.py tests/unit tests/checker tests/codegen

# 2. Regenerate the master reproduction scorecard from logs/results/*.json
python3 benchmarks/run_reproduction.py

# 3. Sync to Hygon DCU K500SM and run native parity + full benchmark suites
./scripts/sync_to_dcu.sh
./scripts/dcu_exec.sh "python3 -u tests/integration/test_k500sm_parity.py"
./scripts/dcu_exec.sh "python3 -u benchmarks/e2e/bench_single_dcu_suite.py"
./scripts/dcu_exec.sh "python3 -u benchmarks/e2e/bench_tp2_pcie_overlap.py"
./scripts/dcu_exec.sh "python3 -u benchmarks/e2e/bench_1p1d_streaming.py"
./scripts/dcu_exec.sh "python3 -u benchmarks/e2e/bench_hybrid_27b_k500sm.py"
./scripts/dcu_exec.sh "python3 -u benchmarks/e2e/bench_moe_ep2_k500sm.py"
```
