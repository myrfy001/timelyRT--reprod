# TimelyRT-Reprod (Hygon DCU K500SM)

Clean-room implementation and hardware reproduction of **TimelyRT: Compiling LLM Serving Engines with Explicit Time** ([arXiv:2612.14413](https://arxiv.org/pdf/2612.14413)) on **Hygon DCU K500SM_AI** (`gfx928`, 120 CUs, 64 GiB HBM2e, PCIe Gen3 x16, DTK 26.04 / HIP / hipBLAS / RCCL / Triton).

## Directory Layout

| Directory | Responsibility |
| :--- | :--- |
| `src/timely/` | **[M1]** Timely Frontend DSL (`@timely.func`, `timely.State`, `@timely.flow`, `@timely.schedule`, `@timely.hardware`) and Python AST-to-L1 parser |
| `src/timelyrt/ir/` | **[M2]** Three-Layer TimelyRT IR (`L1 Domain IR`, `L2 Unified Optimization IR`, `L3 Host IR` & `L3 Kernel IR`) + MLIR-style printer |
| `src/timelyrt/semantics/` | **[M3]** Formal `t`-calculus, small-step operational semantics (`St-Start`/`St-Finish`/`St-Tick`), Presburger affine slice solver, $O(L)$ static well-formedness checker, L3 zero-alloc verifier |
| `src/timelyrt/passes/` | **[M4]** L1→L2→L3 passes: single-table host-kernel co-planning, `t`-driven streams/events/ring-buffers/HIP-Graph, `t`-preserving fusion, collective rewrites, analytical cost model & adaptive `NB=1/NB=2` search |
| `src/timelyrt/backends/` | **[M5]** Backend `describe()` callbacks & multi-target emitters: Host (`C++20`, `Python`, `Rust`) + Kernel (`HIP C++`, `Triton`) |
| `src/timelyrt/runtime/` | **[M6]** Thin native support headers (`timely_hip_rt.hpp`, `timely_ffi.h`) for HIP/hipBLAS/RCCL/CU-Masking/safetensors |
| `src/specs/` | **[M7]** Modular Timely deployment specs (≤150 LoC each: `models/`, `flows/`, `hardware/`) |
| `tests/` | Automated unit, static checker (30+ injected bugs & $O(L)$ scaling), codegen parity, and DCU integration tests |
| `benchmarks/` | K500SM hardware calibration microbenchmarks, online serving benchmarks (ShareGPT, Prefix-Agent, BurstGPT, 1P1D, Tight-VRAM, Host-bound), and vLLM/SGLang baseline harnesses |
| `scripts/` | Remote SSH/Docker sync and execution scripts for Hygon DCU K500SM (`j20r1n05` / `j20r1n15`) |
| `docs/` | Architecture specification, critical paper audit, iterative experiment log, and final reproduction report |
| `logs/` | Structured benchmark JSON/CSV summaries (`logs/results/`); raw verbose logs live in gitignored `logs/raw/` |

## Quick Start

```bash
# Run compiler unit + checker + codegen tests locally
PYTHONPATH=src pytest tests/unit tests/checker tests/codegen

# Sync to Hygon DCU K500SM and run hardware tests / benchmarks
./scripts/sync_to_dcu.sh
./scripts/dcu_exec.sh "pytest tests/integration"
```
