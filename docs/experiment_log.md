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



