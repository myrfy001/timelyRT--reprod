# TimelyRT Compiler Architecture & Repository Specification

## 1. Repository Layout & Conventions

To guarantee clean separation between the compiler framework foundation, modular Timely specifications, automated verification, benchmarks, logs, and documentation, the repository enforces the following layout:

- **Source Code (`src/`)**: Organized into **7 modules (M1–M7)** with strict unidirectional dependencies:
  `M1 (timely)` → `M2 (timelyrt.ir)` → `M3 (timelyrt.semantics)` → `M4 (timelyrt.passes)` → `M5 (timelyrt.backends)` → `M6 (timelyrt.runtime)`, driven by `M7 (specs)` and `timelyrt.driver`.
- **Tests (`tests/`)**:
  - `tests/unit/`: Pure-Python/CPU tests for AST parsing, IR round-tripping, operational semantics interpreter, Presburger solver, and L2 passes.
  - `tests/checker/`: Static well-formedness test suite reproducing the paper's 30+ injected concurrency bugs across all 4 error classes plus cycle/deadlock detection and $O(L)$ scaling benchmark ($L \in \{8, 16, 36, 48, 96, 128\}$).
  - `tests/codegen/`: Multi-target emitter tests verifying zero dynamic allocations in L3 Host IR and bit-identical/token-identical execution across C++20, Python, and Rust host targets plus HIP/Triton kernel targets.
  - `tests/formal/`: Model-agnostic 4-pillar formal verification suite (`L1` cross-completeness, EUF symbolic term-graph translation validation, affine/placement/cross-target AST & C++-HIP symbol/arity type checking, bounded polymorphic host model checking, and transitive `.text` ELF static zero-alloc verification).
  - `tests/integration/`: Real Hygon DCU K500SM execution tests checking numerical exactness against HuggingFace weights and baseline parity.
- **Benchmarks (`benchmarks/`)**:
  - `benchmarks/microbench/`: K500SM hardware characterization (BF16 GEMM TFLOPS & wave boundaries, HBM2e bandwidth, PCIe Gen3 x16 P2P / RCCL AllReduce bandwidth & latency, `hipExtStreamCreateWithCUMask` partitioning behavior, HIP kernel & HIP Graph launch overhead).
  - `benchmarks/e2e/`: End-to-end serving harnesses (ShareGPT, Prefix-Agent, BurstGPT surge, 1P1D streaming disaggregation, tight-VRAM preemption, host-bound small model).
  - `benchmarks/baselines/`: Reproducible vLLM and SGLang baseline runners on K500SM under matched HBM caps (±256 MiB).
- **Logs (`logs/`)**:
  - `logs/results/`: Structured JSON/CSV experiment summaries committed to git, tagged with git commit SHA, hardware node, and timestamp.
  - `logs/raw/`: Verbose stdout/stderr, profiler dumps, and server logs (gitignored).
- **Documentation (`docs/`)**:
  - `docs/architecture.md`: This design specification.
  - `docs/paper_audit.md`: Critical technical audit of arXiv:2612.14413 claims, ambiguities, and hardware-specific findings.
  - `docs/experiment_log.md`: Chronological record of every iteration, measurement, bottleneck, and fix.
  - `docs/reproduction_report.md`: Final quantitative comparison against paper figures/tables and K500SM baselines.

## 2. The Seven Compiler Modules

### M1: Timely Frontend DSL & AST Parser (`src/timely/`)
- Declares `@timely.func`, `timely.State`, `@timely.flow`, `@timely.schedule`, `@timely.hardware`.
- Supports per-axis storage formats: `dense`, `singleton`, `paged(B)`, `ragged`, `ring(W)`, `bucketed`.
- Supports explicit logical time syntax: `.at(t)`, `timeof(x)`, `end(d)`, `timely.domain(NB, at=...)`, `timely.T`, `max(t1, t2)`, `t + n`.
- **Pure AST Parsing**: Parses Python AST directly into L1 Domain IR without executing model bodies or making scheduling decisions.

### M2: Three-Layer TimelyRT IR (`src/timelyrt/ir/`)
- **L1 (Domain IR)**: Preserves single-request math, per-axis `State` formats, request flows, logical-time expressions, tensor shardings, and hardware `ResourcePool`/`ContentionRule` declarations.
- **L2 (Unified Optimization IR)**: Expands single-request logic into a single batched host-device graph annotated with `t` launch/readiness/completion relations. Keeps repeated Transformer layers compact (`LayerLoop`) during planning so analysis scales cleanly as $O(L)$ rather than exploding.
- **L3 (Host IR & Kernel IR)**:
  - `Host IR`: Pre-allocated single-table state, steady-state serving loop, explicit delta page-table H2D packing, HIP streams/events, multi-slot ring buffers (`LEAD=0/1`), HIP Graph capture/replay, and zero-sync `NB=1/NB=2` branch.
  - `Kernel IR`: Fused memory-bound operator regions with fixed tile parameters (`tile_m`, `tile_n`, `tile_k`, `wavefront=64`), precision, and workspace formulas.

### M3: Formal Semantics & Static Verification (`src/timelyrt/semantics/`)
- Implements the exact core calculus:
  - $t ::= n \mid \text{timeof}(x) \mid \text{end}(d) \mid t + n \mid \max(t_1, t_2)$
  - $p ::= \text{skip} \mid \text{let } (\bar{y}, d) = \text{op}(\bar{x})@t \text{ in } p$
- Reference small-step operational interpreter implementing `St-Start`, `St-Finish`, `St-Tick` over $\langle k, \sigma, T \rangle$ (used to cross-check the static checker on adversarial schedules!).
- Static Well-Formedness Checker enforcing:
  1. **Uncovered dependencies** (every input's `timeof(x)` is statically bounded by the consumer's `t`; rejects constant phases reading variable-duration ops)
  2. **Premature buffer reuse** (in-place writes and page reclamation must be dominated by `end(d)` of all prior readers, not merely `timeof`)
  3. **Phase inversion** (sequential `let` statements within a thread satisfy $t_1 \le t_2$)
  4. **State-slice conflicts** (affine/Presburger integer linear constraint solver via Fourier-Motzkin elimination proving initialized reads and disjoint concurrent writes)
  5. **Deadlock / cycle freedom** (dependency graph acyclicity over `timeof`/`end` edges)
- L3 Static Verifier asserting zero dynamic memory allocations inside the steady-state serving loop (including transitive `.text` ELF call-graph closure), plus model-agnostic EUF symbolic translation validation, affine `(shape, stride)` / `Placement(TP/EP)` type checking, and cross-target Python/Triton AST & C++-HIP `hipLaunchKernelGGL` symbol/arity verification (`src/timelyrt/semantics/translation_validator.py`).

### M4: Cross-Layer Co-Optimization Passes (`src/timelyrt/passes/`)
1. **Host-Kernel Co-Planning**: Queries backend `describe()` for `tile_m` and workspace bounds → aligns prefill chunk size to `tile_m` wave multiples; packs non-overlapping activation scratch tensors via interval graph coloring → maximizes HBM KV Cache capacity; compiles heterogeneous per-axis state pools (e.g. Qwen3.5-27B: 48 `singleton`+`ring(4)` GatedDeltaNet layers + 16 `paged(16)` full-attention layers).
2. **`t`-Driven Stream, Event, Ring-Buffer & HIP-Graph Synthesis**: Assigns concurrent compute/comm/transfer ops to distinct streams, performs transitive reduction to emit minimal cross-stream events, computes live version counts `[launch, max_reader_end]` to size ring buffers (`LEAD=1` 2-slot async lookahead with GPU-side token handoff & delayed page reclamation), and extracts fixed-address decode steps for HIP Graph capture.
3. **`t`-Preserving Operator Fusion**: Fuses sequential memory-bound chains (`RMSNorm`, `ResidualAdd`, `QKNorm`, `RoPE`, `SiLUMul`, `KVCacheWrite`, `Argmax`) across logical phases when no concurrent branch observes an intermediate `timeof(x)`. Merges same-phase shared-input GEMMs (`Q+K+V → QKV`, `Gate+Up → GateUp`).
4. **Collective Rewrites & Analytical Cost Model**: Eliminates redundant resharding, rewrites `AllReduce + Slice → ReduceScatter`, fuses post-collective `Add + RMSNorm`, and uses K500SM-calibrated roofline + PCIe/RCCL + CU-contention analytical models to search valid schedules and select the exact token threshold for sync-free `NB=1 ↔ NB=2` switching.

### M5 & M6: Multi-Target Emitters & Thin Native Runtime (`src/timelyrt/backends/`, `src/timelyrt/runtime/`)
- **Host Targets**:
  - `C++20` (`g++ -O3 -std=c++20` + HIP/hipBLAS/RCCL): Primary high-performance standalone engine with zero Python overhead and microsecond CPU preparation.
  - `Python`: Zero-PyTorch pure Python `ctypes` single-table host scheduler (`TimelyPythonNativeHostEngine`) with atomic batch pre-validation (`R-2`/`R-7`) driving fine-grained `timely_gpu_exec_step`.
  - `Rust` (`rustc -O` via `timely_ffi.h`): Memory-safe native host runtime proving multi-target L3 Host IR generality.
- **Kernel Targets**:
  - `HIP C++` (`hipcc --offload-arch=gfx928`): Ahead-of-time compiled `.hsaco` / shared library fused kernels with minimal launch latency and native 64-lane wavefront shuffles (`__shfl_down` / warp-64 reductions).
  - `Triton` (`@triton.jit` + AOT `.hsaco` compilation via Triton AMDGPU backend): Reproducing the paper's Triton kernel route on DCU.

## 3. Target Hardware Mapping: NVIDIA CUDA → Hygon DCU K500SM (DTK 26.04)

| TimelyRT Paper Concept (NVIDIA) | Hygon DCU K500SM Equivalent (DTK 26.04) | Key Engineering Notes |
| :--- | :--- | :--- |
| GPU Architecture (SMs, 32-thread warp) | `K500SM_AI` (`gfx928`, **120 CUs**, **64-thread wavefront**) | Reductions and tile shapes must account for `wavefront=64` |
| HBM Capacity | 64 GiB HBM2e per card (4 cards/node) | 63.98 GiB usable |
| Interconnect (NVLink / PCIe PXB / NODE) | PCIe Gen4 x16 (`16.0 GT/s × 16` sysfs, `13.46 GB/s` cross-root NUMA P2P) | Bandwidth-constrained like paper's `2×4090 NODE` / `4×A100 SYS` → prime target for `NB=2` overlap & `G=1` 1P1D streaming |
| Host CPU | Hygon C86 7185 32-core (2.0 GHz, 4 NUMA nodes) | Lower single-core IPC makes Python framework host overhead even heavier → amplifies TimelyRT C++20 + `LEAD=1` advantage |
| cuBLAS / cuBLASLt | `hipBLAS` / `hipBLASLt` | Native vendor GEMMs retained (unlike megakernels) |
| NCCL | `RCCL` (`rccl.h`) + `hipMemcpyPeerAsync` | Collective comms & layer-wise 1P1D KV streaming |
| CUDA Green Contexts (SM partitioning) | `hipExtStreamCreateWithCUMask` | Driver-level CU bitmask partitioning; must be empirically benchmarked on K500SM |
| CUDA Graphs | HIP Graphs (`hipStreamBeginCapture` / `hipGraphLaunch`) | Fixed-address decode step capture |
| Triton `.ttir → .cubin` | Triton AMDGPU `.ttir → .hsaco` & `hipcc → .hsaco` | Verify AOT launch latency delta vs Python `@triton.jit` |
