# TimelyRT (`arXiv:2612.14413`) — Full Compiler & K500SM Reproduction

A clean-room, first-principles implementation of the **TimelyRT** three-level time-explicit LLM serving compiler (`L1 -> L2 -> L3 -> C++20/Python/Rust Host + HIP/Triton Kernels`) targeting **Hygon DCU K500SM_AI (`gfx928`, 120 CUs, 64 GiB HBM2e, DTK 26.04 / ROCm HIP / RCCL / hipBLASLt)**.

---

## Verified Reproduction Highlights (100% JSON-Gated)

Every metric below is automatically verified by `python3 benchmarks/run_reproduction.py --verify-docs` against [`logs/results/`](file:///mnt/share/timelyRT-reprod/logs/results/) (see [`docs/reproduction_report.md`](file:///mnt/share/timelyRT-reprod/docs/reproduction_report.md) for full tables, power-cap disclosures, and bottleneck analysis):

- **Genuine AST-to-Codegen Compiler (`48/48` tests pass in `<1s`)**:
  - AST-driven `L1 -> L2` lowering ([`lower_l1_to_l2.py`](file:///mnt/share/timelyRT-reprod/src/timelyrt/passes/lower_l1_to_l2.py)) + branch-free IR-driven `L3 -> C++/HIP` codegen ([`emit_host_cpp.py`](file:///mnt/share/timelyRT-reprod/src/timelyrt/backends/emit_host_cpp.py), [`emit_kernel_hip.py`](file:///mnt/share/timelyRT-reprod/src/timelyrt/backends/emit_kernel_hip.py), [`emit_multi_dcu_cpp.py`](file:///mnt/share/timelyRT-reprod/src/timelyrt/backends/emit_multi_dcu_cpp.py)).
  - **414-Candidate L1 Schedule Search (§7.5)**: Statically prunes **345/414 (`83.33%`)** invalid schedules via `check_module` and ranks all 69 valid plans in **`120.98 ms`**.
  - **Independent Multi-Target Hosts + Zero Steady-State Heap Allocations**: Native C++20 (`27.7 µs` prep, `16.0 µs` bubble), independent Rust (`1.18 µs` prep, `16.7 µs` bubble), and independent Python (`57.0 µs` prep) single-table hosts all achieve **100% bit-exact greedy parity** with HuggingFace on `Qwen3-0.6B` & `Qwen3-8B` with **`0` steady-state heap allocations** (verified by thread-local `operator new` counter). Triton kernels verified on K500SM (`res+norm max_diff = 0.000000`, `silu_mul max_diff = 0.003906`).
- **Matched 300 W Single-DCU Evaluation (`HCU 0`, Cold / Warm / Stop-String / Online Poisson)**:
  - **Host-Bound Stop-String `Qwen3-0.6B` (Fig. 13d)**: **`2,978.9 tok/s`** at `C=64` (**1.56×** SGLang 0.5.18's `1,906.1 tok/s`; matches vLLM 0.18.1 at `C=32`: `2,458.2` vs `2,453.5` tok/s).
  - **`LEAD=1` GPU Bubble Reduction (Fig. 13a/b)**: Cuts GPU step bubble from `90.34–145.92 µs` down to **`15.61–33.03 µs`** (**4.4×–6.8×**), reaching `1,203.5 tok/s` (`B=128` decode).
  - **Tight-VRAM `19.7 GiB` KV Capacity (Table 3 & Fig. 13c)**: Real `hipMemGetInfo` physical working memory **`98.0 MiB`** yields **`28,896` KV tokens** vs vLLM 0.18.1's **`22,000` KV tokens** (**`+31.3%`**), with real LIFO preemption (`10` preemptions, `171` LRU evictions) completing `64×512` overload cleanly.
  - **Table 4 `timeof` Fusion Ablation**: 4 distinct branch-free `.so` builds cut custom launches `362 -> 146` and physical working memory `152.0 -> 98.0 MiB` (`full_fusion` vs `layer_end_kv`).
- **Compiler-Generated Real-Weight Multi-DCU & Hybrid Architectures**:
  - **Real-Weight `TP=2` (`Qwen3-8B`, `8.788 GiB/rank`, `HCU 2 + HCU 3`)**: 100% greedy parity (`NB=1 == NB=2`), **`99.58%` mean GPU oracle** at analytical `switch@512`, **`1.276×`** peak CU-masked speedup (`M=1024`), and **`167.76 ms`** adaptive live-trace mean (vs `195.93 ms` static `NB=1` / `179.20 ms` static `NB=2`).
  - **Real-Weight `1P1D` (`Qwen3-8B`, full $O(S^2)$ causal attention, `timeof(K_pre[l])`)**: **`100.0%` KV wait reduction** across 4K (`46.18 -> 0.00 ms`), 8K (`91.31 -> 0.00 ms`), and 16K (`182.11 -> 0.00 ms`), 100% token parity, `<0.6%` concurrent decode interference.
  - **Real 64-Layer Hybrid `Qwen3.5-27B` (`/models/Qwen3.8-27B`)**: **`3.59×`** honest equal-pool KV capacity (`167,616` vs `46,632` tokens) and **`2.76×`** real 64-layer Prefix-Agent TTFT speedup (`2,440.42 -> 885.58 ms`, 100% exact parity).
  - **Ragged Zipf `MoE EP=2` (`Qwen3-30B-A3B` structure, 12 slabs `2.25 GiB/rank`)**: **`1.54×–1.94×`** `bucketed` grouped speedup under real `2.47×–3.38×` Zipf routing skew.

---

## Repository Layout

```text
timelyRT-reprod/
├── src/
│   ├── timelyrt/
│   │   ├── dsl/          # @timely.func, @timely.flow, @timely.schedule, @timely.hardware
│   │   ├── ir/           # L1 Domain IR, L2 Unified Graph IR, L3 Host/Kernel IR
│   │   ├── semantics/    # Symbolic TimeExpr algebra & L1 well-formedness checker
│   │   ├── passes/       # AST->L2 lowering, t-preserving fusion, interval packing, 414-plan cost model, L2->L3
│   │   ├── backends/     # IR-driven C++20/Python/Rust host, HIP/Triton kernel, & TP=2/1P1D multi-DCU emitters
│   │   ├── runtime/      # timely_hip_rt.hpp (Safetensors + sharded TP + hipBLASLt), timely_ffi.h, Rust crate
│   │   └── driver.py     # End-to-end `timelyc` compilation driver
│   └── specs/            # Concise L1 specs: Qwen3 Dense/MoE, Qwen3.5-27B Hybrid, TP-Overlap, 1P1D
├── tests/                # 48 unit, checker, AST-to-codegen fidelity, and parity tests
├── benchmarks/           # Calibration, single-DCU suites, fair SGLang/vLLM baselines, multi-DCU/Hybrid/MoE, & --verify-docs gate
├── scripts/              # Test runner & remote K500SM sync script
├── docs/                 # Reproduction report, paper audit, experiment log, architecture spec
└── logs/results/         # Authoritative K500SM JSON artifacts & reproduction_scorecard.json
```

---

## Quick Verification Commands

```bash
# 1. Run full compiler & AST-to-codegen fidelity test suite (48 tests, <1s)
python3 scripts/run_tests.py tests/unit tests/checker tests/codegen

# 2. Regenerate scorecard & verify 100% JSON-to-doc consistency
python3 benchmarks/run_reproduction.py --verify-docs
```
