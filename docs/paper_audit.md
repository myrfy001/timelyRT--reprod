# First-Principles Audit of `arXiv:2612.14413` on Hygon DCU K500SM

This document records empirical findings where real **Hygon DCU K500SM (`gfx928`, PCIe Gen4)** measurements confirm, refine, or reveal architectural boundaries relative to the NVIDIA B200/H200/RTX 5090 claims in `arXiv:2612.14413`.

## 1. Confirmed Core Compiler Principles
1. **Explicit Time Enables Safe Static Verification & Pruning (§3–§4, §7.5)**: Encoding explicit logical time (`@`, `timeof`, `after`) lets `check_module` prune **345/414 (`83.33%`)** invalid schedules statically in `120.11 ms` (paper: `84.1%` in `<1s`), with zero false negatives on causal violations, circular `timeof`, and `state.at(t)` aliasing.
2. **Zero-Allocation Single-Table Host + `LEAD=1` Eliminates Host Bubbles (§5.4, Fig. 13a/b/d)**:
   - Compiling single-table host control flow into zero-alloc C++20 (`step_heap_allocs == 0`) / Rust (`1.18 µs` prep) cuts GPU inter-step bubbles **4.4×–6.8×** (`90.34–145.92 µs` → `15.61–33.03 µs`).
   - Under `Qwen3-0.6B` per-step Stop-String checking (Fig. 13d), TimelyRT beats SGLang 0.5.18 by **1.32×–1.56×** (`2,978.9` vs `1,906.1 tok/s` at `C=64`) and matches vLLM 0.18.1 at `C=32` (`2,458.2` vs `2,453.5 tok/s`).
3. **Static Interval Scratch Packing Expands Usable KV Capacity (Table 3 & Table 4)**:
   - Under an identical `19.7 GiB` physical HBM cap on `Qwen3-8B`, TimelyRT achieves **`28,896` usable KV tokens** (`98.0 MiB` real physical working memory via `hipMemGetInfo`, including `32 MiB` hipBLASLt workspace) vs vLLM 0.18.1's **`22,000` KV tokens** (**`+31.3%`**).
   - Table 4 branch-free builds cleanly separate launch-count savings (`362 -> 146` launches) from interval scratch packing (`152.0 -> 98.0 MiB` physical HBM between `layer_end_kv` and `full_fusion`).
4. **CU-Mask Partitioning (`hipExtStreamCreateWithCUMask`) Is Essential on PCIe TP=2 (§7.2, Fig. 10)**:
   - On real sharded `Qwen3-8B` (`8.788 GiB/rank`), unpartitioned `NB=2` suffers severe RCCL/GEMM contention at small batches (`0.32×–0.72×`) and barely breaks even at `M=1024` (`1.007×`).
   - Reserving `20/120` CUs for RCCL (`100/20` split) turns `M=1024` into **`1.276×`** speedup (`331.63 -> 259.98 ms`), and the compiler's analytical `switch@512` achieves **`99.58%` mean GPU oracle** and **`167.76 ms`** adaptive live-trace mean (vs `195.93 ms` static `NB=1` and `179.20 ms` static `NB=2`).
5. **Exact `timeof(K_pre[l])` Triggering Hides 100% of PCIe 1P1D KV Transfer (§7.2, Fig. 11–12)**:
   - Triggering `hipMemcpyPeerAsync` immediately after KV-store (before layer `l`'s $O(S^2)$ causal prefill attention and FFN) hides **100.0%** of the `46.18 / 91.31 / 182.11 ms` KV transfer across 4K, 8K, and 16K contexts while keeping concurrent 512-token Decode interference below `0.6%` (`43.23 -> 43.47 ms` p50).
6. **Heterogeneous 3-State Hybrid Memory (`Qwen3.5-27B`) Delivers Real Capacity & Prefix TTFT Gains (§7.3)**:
   - On real 64-layer `/models/Qwen3.8-27B` (`50.30 GiB` weights), separating `paged(16)` (16 full-attn layers) from `singleton_snap`/`ring(4)` (48 GatedDeltaNet layers) yields **`3.59×`** equal-pool KV capacity (`167,616` vs `46,632` tokens) and **`2.76×`** real end-to-end Prefix-Agent TTFT speedup (`2,440.42 -> 885.58 ms`, 100% exact token parity).

## 2. Key Refinements, Discrepancies, & Hardware Boundaries Found
1. **Attention Kernel Gap Under High-Batch Cold Prefill**: When prefix-cache bias is removed (Regime A `COLD-UNIQUE`), our compiler-emitted Split-K BF16 attention trails SGLang's Triton FlashAttention and vLLM's vendor CK/FlashAttention-2 assembly kernels at `C=32/64` (`Qwen3-8B C=64`: TimelyRT `382.1` vs SGLang `603.7` vs vLLM `855.2 tok/s`). This empirically confirms why paper §7.4 plugs vendor FlashAttention/FlashInfer behind `describe()` instead of relying on compiler-emitted attention kernels for large prefill.
2. **Real Physical Working Memory vs Logical Scratch**: Logical activation scratch is `72.05 MiB`, but `hipMemGetInfo` reveals **`98.0 MiB`** physical working memory once the `32 MiB` `HipBlasLtCache` workspace and HIP Graph capture pools are honestly accounted for.
3. **Python Triton Launch Floor on K500SM**: Measured `@triton.jit` host dispatch on K500SM is `41.8–56.25 µs` (vs `3.0 µs` native HIP C++), confirming why TimelyRT's native C++/HIP emitter + HIP Graph capture is essential to keep `LEAD=1` bubbles at `16 µs`.
4. **Cluster Power-Cap Asymmetry**: On `node11-cf`, `HCU[1..3]` are hardware-capped at 100 W while `HCU[0]` runs at 300 W. Single-DCU benchmarks were strictly matched on 300 W `HCU[0]` (`node11-cf` & `node12-cf`), while 2-DCU experiments used symmetric 100 W `HCU[2]+HCU[3]`.
5. **MoE Weight Availability Boundary**: `/models/Qwen3-30B-A3B` is not present on the cluster, so `bench_moe_ep2_k500sm.py` uses structural BF16 weights across 12 distinct slabs (`2.25 GiB/rank` > L2 cache) with compiler-emitted Top-K Router + `bucketed` Permute/Unpermute kernels and real Zipf heavy-tail skew (`2.47×–3.38×`), achieving **`1.54×–1.94×`** speedup.
