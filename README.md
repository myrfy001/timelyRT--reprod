# TimelyRT (`arXiv:2612.14413`) — Standalone Compiler & Hygon DCU `K500SM_AI` Reproduction

Independent from-scratch implementation of the **TimelyRT** temporal LLM serving compiler (`L1 → Checker → L2 → L3 → C++20/HIP/Rust/Python/Triton`) and full real-hardware evaluation on **Hygon DCU `K500SM_AI`** (`gfx928`, 120 CUs, 64 GiB HBM2e, DTK 26.04).

---

## Verified Headline Results (`logs/results/*.json`, enforced by `--verify-docs`)

| Paper Target | Hardware Regime | Key Verified Measurement |
|---|---|---|
| **Compiler & Checker (§3–§5)** | Host CPU (`49/49` tests pass) | True AST-driven `L1 → L2 → L3 → C++/HIP/Rust/Py/Triton`; `32/32` injected concurrency bugs caught (`0` FP); natural full-depth **36-layer** L1 space (**336** candidates, **`90.48%`** statically pruned, `<1 ms` ranking). |
| **Multi-Target Parity (§5.4 / §6)** | `300W HCU 0` (`Qwen3-0.6B`, `8B`) | **100% bit-exact** greedy parity across HF, C++20 (`LEAD=0/1`), independent Rust (`1.15–1.35 µs` prep) & Python hosts, Triton kernels (`0.0` res+norm diff), and LIFO preemption (`6/6` exact), **`0`** steady-state heap allocs. |
| **Table 3 (`19.7 GiB` Tight VRAM)** | `300W HCU 0` (`Qwen3-8B`, matched cap) | TimelyRT **`28,768`** KV tokens (`116.0 MiB` real `hipMemGetInfo` working mem) vs SGLang **`23,608`** (**`+21.9%`**) vs vLLM **`22,000`** (**`+30.8%`**); `64×512` overload stress: `11` preemptions, `207` evictions, `64/64` completed. |
| **Table 4 (`timeof` Fusion)** | `300W HCU 0` (`Qwen3-8B`, 4 separate `.so`) | Launches cut `362 → 146` (`-59.7%`); interval scratch packing cuts real physical working mem `170.0 → 116.0 MiB` (`-54.0 MiB`); `0` heap allocs on all graphed builds. |
| **Fig. 13a/b (`LEAD=1` Overlap)** | `300W HCU 0` (`Qwen3-8B`, `B=1..128`) | True kernel-to-kernel GPU bubble cut `101.01–147.74 µs` → **`15.72–34.40 µs`** (`6.4×` reduction). |
| **Fig. 13d (UTF-8 Stop-String)** | `300W HCU 0` (`Qwen3-0.6B`, `stop=["\n\n"]`) | Static zero-alloc UTF-8 matcher hits **`4,725 == 4,725`** exact token parity vs vLLM (`C=64`), achieving **`2,185.8 tok/s`** (`2,161.7 ms`) vs SGLang `1,906.1 tok/s` (`2,384.9 ms`, **`1.15×`** faster on identical tokens, `0` allocs). |
| **Fig. 8 (3-Way Online Poisson)** | `300W HCU 0` (`Qwen3-8B`, `41.6 GiB` cap) | Identical trace at `2.0 / 4.0 / 8.0 req/s`: TimelyRT **`141.7 / 185.4 / 267.0 tok/s`** beats SGLang `128.2 / 175.2 / 251.1 tok/s` on throughput, p95 TTFT (up to `4.01×` lower), and p95 TPOT at every rate (vLLM `vllm_hcu`: `164.5 / 248.9 / 394.5 tok/s`). |
| **Fig. 10–11 (`TP=2` PCIe Overlap)** | `2× K500SM` (`HCU 2+3`, real `Qwen3-8B`) | Pure-library staggered `NB=2` (`100/20 CU` split): `1.245×` at `M=1024`, **`100.00%`** mean GPU oracle (`switch@512`); sync-free GPU-event dynamic trace **`158.48 ms`** vs `185.96 ms` static `NB=1` (`22.32 µs` switch bubble); E2E `C=1`: `28.7 vs 17.3 tok/s` (`1.66×` SGLang TP=2). |
| **Fig. 12 (`1P1D` FlashAttn-2)** | `2× K500SM` (`300W HCU 0 → HCU 2`, real `8B`) | Matrix-Core FlashAttention-2 (`4K`: `1,903.4 ms`, `16K`: `20,152.4 ms`, `7.05×` faster than un-tiled); `G=1` streaming at exact `timeof(K_pre[l])` cuts KV wait **`100.0%`** (`45.57 / 89.52 / 181.19 ms → 0.00 ms`); `260` sustained concurrent Decode@512 steps: `+0.8% p50 / +2.0% p95`. |
| **Native 64L Hybrid `Qwen3.5-27B`** | `300W HCU 0` (real `50.10 GiB` weights) | Compiled native C++20/HIP 64L engine (**ZERO PyTorch forward**): **100% exact greedy parity vs HF**; Prefix-Agent `1024+64`: `3,693.09 → 306.86 ms` (**`12.04×`** speedup, `0.61 ms` GPU snap clone); **`3.51×`** equal-pool KV capacity (`136,096` vs `38,752` tok). |
| **Exact Ragged `MoE EP=2`** | `2× K500SM` (`HCU 2+3`, shuffled Zipf) | Pure-library compiled MoE with **verified parity (`max_abs_diff = 0.000000` / `0.000085`)**: `1.39×` bucketed at `M=64`, **`1.24×`** with `NB=2` CU-masked AllToAll overlap overtaking `NB=1` at `M=512..1024`. |
| **Fig. 14b (Multi-Deploy Oracle)** | 4 real K500SM deployments (17 candidates) | Analytical cost model achieves **`99.94%`** mean of exhaustive real-GPU Oracle across `Qwen3-8B`, `Qwen3-0.6B`, `TP=2`, and `1P1D`. |

---

## Repository Structure

```text
timelyRT-reprod/
├── src/
│   ├── timelyrt/
│   │   ├── frontend/          # Python DSL decorators + AST -> L1 parser
│   │   ├── ir/                # L1 temporal IR, L2 schedule/memory IR, L3 host/kernel IR, printers
│   │   ├── semantics/         # Linear-time static well-formedness checker + operational semantics
│   │   ├── passes/            # AST-driven L1->L2 lowering, fusion, memory_plan, cost_model, L3 verifier
│   │   ├── backends/          # Pure-library C++20, HIP, Multi-DCU (TP2/1P1D/MoE), Hybrid 27B, Rust, Python, Triton
│   │   ├── runtime/           # timely_hip_rt.hpp (Safetensors, FlatPlanCache, FlashPrefillScratch) + timely_ffi.h
│   │   ├── driver.py          # End-to-end compilation + native hipcc/rustc orchestration
│   │   └── cli.py             # `timelyc` CLI entry point
│   └── specs/                 # Concise user specs (models/, flows/, schedules/, hardware/)
├── tests/                     # 49 unit, static-checker (32 bugs), codegen, and K500SM parity tests
├── benchmarks/
│   ├── micro/                 # K500SM hardware calibration
│   ├── e2e/                   # Single-DCU, Online Poisson 3-way, TP=2, 1P1D, Hybrid 27B, MoE EP=2, Fig. 14b
│   └── run_reproduction.py    # Master JSON scorecard + `--verify-docs` consistency gate
├── docs/                      # architecture.md, reproduction_report.md, paper_audit.md, experiment_log.md
└── logs/results/              # Authoritative JSON artifacts from real K500SM hardware runs
```

---

## Quick Verification Commands

```bash
# 1. Run full compiler unit, static-checker (32 bugs), AST-fidelity & codegen suite (49/49 PASS)
python3 scripts/run_tests.py tests/unit tests/checker tests/codegen

# 2. Enforce JSON-to-documentation consistency gate
python3 benchmarks/run_reproduction.py --verify-docs
```

See [docs/reproduction_report.md](docs/reproduction_report.md) for full tables and methodology, [docs/paper_audit.md](docs/paper_audit.md) for paper-vs-hardware technical notes, and [docs/experiment_log.md](docs/experiment_log.md) for the complete chronological iteration log (Iter 0–15).
