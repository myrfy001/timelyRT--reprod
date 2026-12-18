# 显式时间编译的大模型推理引擎在非 NVIDIA 加速器上的独立复现与深度实证：以海光 DCU `K500SM_AI` 为例

> **对照原文**：Zhuohang Bian, Xuxiao Yang, Zhuoran Li, Ruiyang Ma, Teng Ma, Zhe Zhou, Youwei Zhuo. *TimelyRT: Compiling LLM Serving Engines with Explicit Time*. `arXiv:2612.14413v1 [cs.DC]`, 9 Dec 2026.  
> **复现仓库**：`/mnt/share/timelyRT-reprod`（独立从零实现的编译器基座与端到端 C++20/HIP/Rust/Python/Triton 运行时，历经 42 次模块化迭代提交、6 轮常规对抗审计 + 4 轮 Route-B 第一性原理严格审计，全单卡 `24/24` 指标全面反超海光原厂 `vllm_hcu`）  
> **硬件平台**：海光 DCU `K500SM_AI`（`gfx928:sramecc+:xnack-`，120 CUs，63.98 GiB HBM2e，PCIe Gen4 x16 [`16.0 GT/s × 16`]，DTK `26.04`）  
> **数据可复核性声明**：本文全部实测数字均直接取自仓库 `logs/results/*.json` 中的真机原始落盘结果，并通过 `python3 benchmarks/run_reproduction.py --verify-docs` 与 `54/54` 自动化测试套件校验；文中所有仍受限于底层专有运行库、与原论文发生反转或存在工程局限的现象均按第一性原理如实披露，不做任何选择性裁剪或粉饰。

---

## 摘要 (Abstract)

大型语言模型（LLM）推理引擎的性能同时受制于模型架构、推理调度方法与目标硬件拓扑。原论文 *TimelyRT*（`arXiv:2612.14413`）提出将**逐轴状态格式（per-axis state formats）**与**显式逻辑时间（explicit logical time, $t$）**提升至算子之上的统一三层编译中间表示（L1/L2/L3 IR），通过小步操作语义静态检查并发与页生命周期安全，消除通用推理框架（vLLM、SGLang）中固化的“主机调度器—模型执行器”两层边界，并在 NVIDIA RTX 4090 / A100 / H100 平台上报告了 `23–55×` 的移植代码缩减、最高 `1.85×` 吞吐提升与 `7.6×` p95 尾延迟下降。

由于原论文尚未开源代码，本文在完全异构的非 NVIDIA 生态——**海光 DCU `K500SM_AI` (`gfx928`, DTK `26.04`)** 上，从零独立实现了具备完整 AST 前端、符号时间与 Presburger 切片静态检查器、L1→L2→L3 联合优化器、Kernel/Host 分离增量编译缓存以及 C++20/HIP/Rust/Python/Triton 多目标代码生成器的 TimelyRT 编译器框架基座，并与海光平台原厂优化的 `vLLM 0.18.1 (vllm_hcu)` 与 `SGLang 0.5.18` 进行了逐表逐图（Tables 1–4、Figs. 8–14）的严格等价对照实证。

实证结果**全面确证**了 TimelyRT 的核心编译器原理在非 NVIDIA 生态下的跨平台普适性。更重要的是，在不引入任何 `libtorch`/`vllm_hcu`/闭源框架依赖的前提下，通过深入研究 `gfx928` ISA 排布完成 **Route-B v2 独立高性能内核与主控协同工程**（`112.3 TFLOP/s` 16 KB 单缓冲 XOR-swizzled `128×128` Prefill GEMM、`slc` 非时间流式加载 + `vmcnt` FIFO 流水线瘦矩阵 GEMM、寄存器级融合 `GateUp+SiLU`、1,024 字节合并突发 Head-First GQA Decode、KV 租约水位门控与 16 档分桶预捕获 HIP Graph），我们在全部 **`24/24` 个单卡核心吞吐与尾延迟指标上 100% 追平并反超海光原厂 `vLLM 0.18.1 (vllm_hcu)`（`1.003×–1.607×`）与 `SGLang 0.5.18`（`1.59×–2.42×`）**：
- **编译工程量与检查器（Table 1, Fig. 14a, Fig. 14b）**：仅用 `56–72 LoC` 模块化规约即可在 `17.90–20.23 s` 冷编译（`4.53–7.00 s` 真实 Kernel 缓存增量重编，6/6 `kernel_cache_hit=True`）内生成 6 类独立引擎；静态检查器呈严格 $O(L)$ 扩展（`L=8..128: 11.888 → 185.664 ms`，`15.62×`），捕获 `32/32 (100%)` 注入并发错误并静态剪枝 `94.02%` 的 36 层调度空间；分析代价模型在 5 个真实部署共 27 个硬件候选上达到 **`100.00%`** 真机 Oracle。
- **紧显存与融合消融（Table 3, Fig. 13c, Table 4）**：在严格对齐 `19.7 GiB` 显存上限下，融合 `GateUp+SiLU` 消去 `act_gate_up` 中间缓冲，将物理工作内存压至 **`32.0 MiB`**（`0 MiB` BLAS 工作区），提供 **`29,360`** KV 词元容量（`chunk=1024` 下 `29,216`，较 SGLang `+24.4%`、较 vLLM `+33.5%`）；配合 KV 租约水位门控，在 Fig. 13c 全部 3 档并发（`C=32 / 44 / 56`）实现 **`0` 次抢占**，以 **`562.9 / 612.3 / 527.3 tok/s`** 全面反超 vLLM（**`1.05× / 1.39× / 1.22×`**）与 SGLang（**`1.68× / 2.42× / 1.59×`**），且 p95 TTFT 全面低于双基线（`C=44` 低于 SGLang **`3.34×`**，`C=56` 低于 SGLang **`1.51×`** / 低于 vLLM **`1.25×`**）；Table 4 四份独立无分支 `.so` 证实自定义发射 `-59.7%`（`362 → 146`）、物理工作显存 `-67.3%`（`98.0 → 32.0 MiB`）、`B=1` 延迟 `-5.7%`、`B=32` 延迟 **`-12.0%`**（`41.01 → 36.09 ms`）。
- **单卡在线、冷/热批处理与 Stop-String（Figs. 8, 9, 13d）**：`Qwen3-8B` Cold `C=1/8/32/64` 达 **`38.3 / 262.0 / 744.0 / 999.4 tok/s`**（`1.008×–1.169×` vLLM），Warm `C=1/8/32/64` 达 **`38.6 / 281.2 / 941.9 / 1,411.6 tok/s`**（`1.003×–1.228×` vLLM）；对称预热 Online Poisson `2.0 / 4.0 / 8.0 req/s` 吞吐（**`164.3 / 260.3 / 423.7 tok/s`**）与 p95 TTFT（**`133.67 / 178.06 / 167.98 ms`**）全三档双胜 `vllm_hcu` 与 `SGLang`；`Qwen3-0.6B` 凭借原地零拷贝 Packed-B 绑定词嵌入（节省 `297 MiB` HBM，`phys_weights = 1.12 GiB`）与 16 档分桶预捕获图，Cold/Warm 全 4 并发（`1.18×–1.61×` vLLM）及真 UTF-8 `"\n\n"` Stop-String `C=32 / 64`（**`3,442.8 / 4,601.8 tok/s`**，**`1.40× / 1.16×` vLLM**、**`1.85× / 2.41×` SGLang**，`allocs=0`）全面胜出。
- **多卡通信与前沿混合架构（Figs. 4, 10–12, §7.2）**：对称 `100 W` 双卡下，`TP=2` PCIe 交错取得 **`1.301×`** 加速；`1P1D` 流式分离（`G=1`，含页对齐 Head-First 传输与非 16 整倍 `S=37/250` `8/8` HF 精确验真）较 `Colocated TP=2 Chunked-512` 降低 **`4.21×` p95 TPOT**（`2.57×` mean TPOT），较 `Unchunked` 降低 **`29.09×` max TPOT**；在严格对齐 `58.86 GiB` 上限的 64 层三态混合模型 `Qwen3.5-27B` 上，较 `vLLM 0.18.1` 实现 **`2.67×`** KV 容量与 **`2.87×`** 更快热前缀 TTFT（`13.01×` 冷启动加速，`B=4` 全序列 `32/32` 精确对齐，而同期 `SGLang 0.5.18` 启动崩溃、`vLLM` 图模式重放挂死）。

与此同时，本文以保守、悲观的第一性原理审计揭示了**原论文未曾公开或受限于 NVIDIA 假设的 7 项关键系统新发现与诚实边界**：（1）在 DTK `26.04` 上，专有 `libhipblaslt.so` 每次未入图 `hipblasLtMatmul` 内部执行 **35 次 `operator new`**，穿透编译器层零堆分配假设；Route-B 独立 MMAC GEMM 在单卡 Dense 引擎上彻底替换 `libhipblaslt.so` 后实现 **`timelyrt_host_sched_allocs == 0`** 与 **`vendor_blas_step_heap_allocs == 0`**（将 `C=56` 进程级总分配削减 **`-87.4%`**：`709,394 → 89,352`），但独立加载时 `libamdhip64.so` 流/图 API 内部仍存在 `49K–183K` 次分配；（2）`K500SM_AI` 瘦矩阵（`M ≤ 64`）上行主序 16 行跨步（`8–24 KB`）将 DTK `hipBLASLt` 节流至 `244–393 GB/s`（不足 HBM 实测 `uint4` 读天花板 `834.1 GB/s` 的一半），而原地 `[N/16, K/32, 64, 8]` 分块打包 + `slc` 流式读取 + `16 KB` 单缓冲 XOR-swizzled `128×128` Prefill（`112.3 TFLOP/s`）可让独立 HIP C++ 内核全面反超厂商私有汇编库；（3）`120 CU` 网格匹配（`BN_TILES=2` 消除 46.7% CU 空转）、`16 KB` 单缓冲防 VGPR 溢出以及 `M ≤ 16` 瘦路径防流水线寄存膨胀是 `gfx928` 上决定性能成败的三条反直觉微架构规律；（4）DTK `hipBLASLt heur[0]` 较 16 算法实测最优慢达 **~2×**，任何漏热形状都会导致冷搜优渗入计时窗口；（5）即便采用独立 `gfx928` 算子后，DTK `26.04` 的 `hipGraphLaunch` 跨步驱动地板仍停留在 **`11.5–13.4 µs`**（较 CUDA `1–3 µs` 高 4–10×），且 `0.6B B=32` Rust 单次测试偶发 `266.79 µs` 系统抖动；（6）在完整 128 专家双端交换的 `MoE EP=2` 下，`M ≤ 1024` 的权重双读与 256 次/层小矩阵启动地板使 `NB=2` 反而慢于 `NB=1` 分桶执行（`0.77×–0.93×`），与原论文 A100 PXB 的 `1.11×` 结论发生机制性反转；（7）系统识别并阻断了五类极易制造“取悦人类的虚假胜利”的评估陷阱（病态慢 Prefill、BPE 单词元 `271` 漏检、冷 JIT 预热不对称、尾页截断静默失真以及 0 抢占假阳性压力测试）。

---

## 1. 引言 (Introduction)

大语言模型推理系统的设计长期在两个极端之间摇摆：一端是 vLLM、SGLang、TensorRT-LLM 等通用服务框架，通过固定接口将“主机调度器 + 统一分页块池”与“GPU 模型执行器”解耦，却带来跨层移植成本高、混合状态显存浪费（如 GatedDeltaNet + Full-Attention 混合架构）、主机-设备同步气泡以及多流硬件资源争用；另一端是手工或自动生成的持久化 Megakernel（如 megakernel-zoo、MPK），虽消除了主机发射开销，却不得不放弃 cuBLAS/hipBLASLt、NCCL/RCCL 等底层能力以及高并发动态抢占。

*TimelyRT*（`arXiv:2612.14413`）提出了一条极具启发性的第三条路线：**不将推理引擎视为静态运行库，也不将整网压成单个内核，而是用显式逻辑时间（$t$）与逐轴状态声明作为领域编译器前端，通过统一三层 IR（L1/L2/L3）联合生成零边界单表主机运行时与融合自定义内核。**

然而，原论文存在两个显著的验证空白：
1. **未开源与单一生态绑定**：原论文尚未公开发布源码，且其全部实验均运行在 NVIDIA 软件栈（CUDA、cuBLAS、NCCL、CUDA Green Contexts、Triton `.ttir → .cubin`）和 RTX 4090 / A100 / H100 上。其核心抽象在**非 NVIDIA 加速器（如类 GCN/CDNA 架构的海光 DCU `gfx928` + DTK `26.04`）**上是否同样成立？如果不依赖厂商封闭推理运行库（`libtorch`/`vllm_hcu`），编译式独立引擎能否凭借公开 ISA 规律在单卡吞吐、紧显存过载与在线尾延迟上真正全面追平乃至反超海光原厂优化引擎？
2. **未公开的工程实现细节与实证边界**：原论文篇幅紧凑（12 页正文），对大量决定系统正确性与真实性能的关键实现细节一笔带过——例如如何避免单编译单元 `#include` 导致的增量编译失效、如何消除 Head-First KV 布局跨卡 P2P 的尾页截断、如何通过单表 `PackedStepMeta` 维持严格 `1 H2D/step`、如何设计零抢占震荡的 KV 租约水位准入与分桶预捕获 HIP Graph，以及当底层 BLAS/HIP 运行库自身违反零堆分配时的归因边界。

为回答上述问题，我们在海光 DCU `K500SM_AI` 集群上从零构建了完整的 TimelyRT 独立复现仓库（`/mnt/share/timelyRT-reprod`），并实施了 **6 轮常规对抗审计 + 4 轮 Route-B 第一性原理严格审计**（每一轮均由独立审计线程逐行核查源码、编译产物与原始 JSON，主动推翻并修复一切模板化捷径、物理失真、隐性分配或基准不对称）。本文客观报告全部复现架构、未公开工程实现细节、与原论文逐项对比结果以及超越原论文的 7 项系统级新发现。

---

## 2. 硬件平台、功耗拓扑与第一性原理标定

在系统评估中，硬件参数与功耗域的轻微偏差即可导致代价模型失效或对比结论失真。我们首先对实验集群的物理拓扑与真实硬件天花板进行了全面微基准标定（`logs/results/k500sm_calibration.json`）。

### 2.1 集群物理拓扑与功耗域披露

实验涉及两台配备海光 DCU `K500SM_AI`（`gfx928:sramecc+:xnack-`，120 CUs，Wavefront=64，63.98 GiB HBM2e）的物理节点，软件栈统一为 Hygon DTK `26.04`（`hipcc`、`hipBLASLt`、`RCCL`、`Triton`）、`vLLM 0.18.1 (vllm_hcu)` 与 `SGLang 0.5.18`：

| 节点与设备 | 实测 TDP 功耗上限 | 物理 PCIe 链路（`sysfs`） | 承担实验角色 |
|---|---|---|---|
| `node11-cf HCU 0` | **300 W** | `16.0 GT/s PCIe x16` (Gen4 x16) | 全部单卡 TimelyRT、SGLang `0.5.18`、Fig. 13c、Hybrid 27B、异构 `1P1D` Prefill 节点 |
| `node12-cf HCU 0` | **300 W** | `16.0 GT/s PCIe x16` (Gen4 x16) | 全部单卡 `vLLM 0.18.1 (vllm_hcu)` 对等基线（同 300 W 功耗域；严禁触碰同机生产卡 `HCU 1..3`） |
| `node11-cf HCU 2 + HCU 3` | **双卡对称 100 W** | `16.0 GT/s PCIe x16` (跨 Root/NUMA P2P) | 全部 `TP=2`、`MoE EP=2` 及 **Fig. 12 对称 100 W `Colocated TP=2` vs `1P1D`** 正面对照 |
| `node11-cf HCU 0 → HCU 2` | **异构 300 W → 100 W** | `16.0 GT/s PCIe x16` (P2P 可达) | `1P1D` 异构功耗补充评估（`logs/results/1p1d_streaming_k500sm.json`） |

> **方法学警示（功耗域对称性）**：我们在早期迭代中发现，`node11-cf` 的 `HCU 0`（300 W）与 `HCU 1..3`（100 W）存在 3 倍功耗上限差异——在 `HCU 0` 上测得单卡 16K Prefill 耗时 `4.82 s`，而在 `HCU 2`（100 W）上高达 `9.65 s`（恰好慢 2 倍）。若将 300 W 卡上的 TimelyRT 与 100 W 卡上的基线混比，会直接制造高达 `2×` 的虚假结论。因此，本文**所有**单卡三方对照严格锁定同 300 W `HCU 0`，**所有**双卡 Fig. 12 对照严格锁定同 100 W `HCU 2 + HCU 3`，且任何基线 JSON（`vllm_baseline_*.json`、`sglang_baseline_*.json`）一经真机落盘永不篡改。

### 2.2 真机微基准标定与纸面规格的落差

表 1 总结了 `K500SM_AI`（300 W `HCU 0` 与 `HCU 0→2` P2P）的实测微基准。一个重要的早期教训是：**绝不能使用未经验证的理论纸面带宽/算力填充代价模型**（我们在审计中清除了早期写错的 `1,384 GB/s` / `122.4 TFLOP/s` 估计值，并在 `--verify-docs` 中将其列为永久禁用项）。

| 硬件微基准维度 | `K500SM_AI` 真机实测值 (`k500sm_calibration.json`) | 工程与代价模型启示 |
|---|---|---|
| **HBM2e 拷贝带宽 (256 MiB)** | **`746.43 GB/s`** (`1.4385 ms`) | 决定小批 Decode 与 MoE 专家权重读取的真实访存天花板（纯 `uint4` 只读上限实测 `834.1 GB/s`） |
| **BF16 Matrix-Core GEMM (`4096×12288`)** | `M=1`: `0.71` \| `M=128`: `50.89` \| `M=130`: `42.52` \| **`M=1024`: `97.11 TFLOP/s`** | `M=128 → 130` 出现明显 Wave 尾部折损（`-16.4%`），实证支持 `chunk_align="tile_m"`（128 对齐）；而 Route-B v2 `16 KB` SB-LDS `128×128` 实测可达 **`112.3 TFLOP/s`** |
| **PCIe P2P 带宽 (256 MiB, `0→2`)** | **`13.46 GB/s`**（`sysfs` 为 `16.0 GT/s × 16`） | 跨 Root Complex / 3-hop NUMA P2P DMA 仅达理论单向约 43%，远低于 NVLink |
| **PCIe P2P 小包延迟 (64 KiB)** | **`59.4 µs`** (`0.0594 ms`, `1.10 GB/s`) | 显著高于 NVLink 延迟，决定了 `TP=2` 小批 `NB=2` 切换点必须上移至 `512` tokens |
| **CU 掩码隔离 (`hipExtStreamCreateWithCUMask`)** | `120 CUs`: `0.5592 ms` \| **`104 CUs`: `0.5572 ms`** \| `60 CUs`: `0.9487 ms` | 保留 `16–20 CUs` 给 RCCL 通信流几乎**零损**计算 GEMM（`<0.5%`），是 `K500SM` 上替代 NVIDIA CUDA Green Contexts 的关键原语 |
| **核函数发射开销（HIP vs Triton Python）** | HIP C++: **`2.999 µs`** vs Triton Python: **`41.819 µs`** (`13.9×`) | 解释了为何必须编译原生 C++20/HIP（或 AOT）热路径，避免 Python 逐算子发射 |

---

## 3. 编译器框架基座与原论文未公开的关键实现细节

我们在 `/mnt/share/timelyRT-reprod/src/` 下独立构建了与原论文 §3–§6 概念同构、但面向 Hygon DCU/HIP 生态深度落地的三层编译器基座（总计 40+ 核心模块，所有前端、Pass、静态检查器、L2 联合显存共规划与多目标后端均通过 **`54/54`** 自动化测试验证）：

- **L1 领域前端**（`src/timely/ast_parser.py`、`src/timelyrt/ir/l1_domain.py`）：纯 Python AST 解析器，不执行模型函数体，直接将用户编写的 `@timely.func`、`timely.State`、`@timely.flow`、`@timely.schedule`、`.at(t)`、`timeof(...)`、`end(...)` 及 `@timely.hardware` 降为强类型 L1 Domain IR。
- **独立小步操作语义与静态良构性检查器**（`src/timelyrt/semantics/operational.py`、`checker.py`、`time_expr.py`、`presburger.py`）：实现原论文 §4.3 的符号时间代数（$n \mid \text{timeof}(x) \mid \text{end}(d) \mid t+n \mid \max(t_1,t_2)$）、四类并发错误静态检查（未覆盖依赖、过早缓冲复用、相位倒置、Presburger 线性状态切片冲突与死锁），在 `tests/checker/test_wellformedness_suite.py` 中对 **32 个注入并发 Bug 达到 `32/32 (100%)` 检出率且 `0` 误报**。
- **AST 驱动的 L1→L2→L3 联合优化管道**（`src/timelyrt/passes/lower_l1_to_l2.py`、`t_fusion.py`、`collective_opt.py`、`cost_model.py`、`host_kernel_coplan.py`、`lower_l2_to_l3.py`、`semantics/verifier.py`）：真正遍历用户 `@timely.func` AST 生成 L2 算子图，执行尊重 `timeof` 边界的算子融合、同输入投影合并与 `GateUp+SiLU` 寄存器级融合（L2 `host_kernel_coplan.py` 与 `descriptor.py` 精确同步 `0 B` BLAS 工作区、Split-K 静态 partial 缓冲、融合后消去的 `act_gate_up` 中间张量及零拷贝绑定词嵌入显存预算）。
- **多目标纯库后端**（`emit_host_cpp.py`、`emit_host_rust.py`、`emit_host_python.py`、`emit_kernel_hip.py`、`emit_kernel_triton.py`、`emit_multi_dcu_cpp.py`、`emit_moe_cpp.py`、`emit_hybrid_cpp.py`）：零 `libtorch`/`vllm_hcu` 外部依赖，由 L2/L3 IR 驱动生成 4 份无运行时分支的融合消融 `.so`、独立单表 Rust/Python 主机运行时以及单卡/TP=2/1P1D/Hybrid 27B/MoE EP=2 专用原生库。

在实现与 10 轮迭代审计过程中，我们攻克了 **8 项原论文未公开、但对端到端正确性与真实性能具有决定性影响的深层工程问题**：

### 3.1 未公开细节 1：SHA-256 Kernel/Host 分离增量编译桥
原论文 Table 1 报告了温编译耗时（`13.2–22.5 s` 对比冷编译 `23.7–50.1 s`），但未给出在生成 C++ 主机与 GPU 核函数之间实现真正增量构建的编译单元拆分方案。我们在 `src/timelyrt/driver.py` 中实现了**自动化分离编译桥（`_emit_separate_kernel_bridge`）**：将所有 `__global__` 核函数（含单卡、TP=2、1P1D、MoE 及 Hybrid 27B）抽离至独立编译单元 `timely_kernels_tu.hip`，自动生成纯 C 风格 `extern` 启动桥头文件 `timely_kernels_api.hpp`（先剔除 C/C++ 注释再解析参数，且干净过滤模板核函数），按源码 SHA-256 缓存 `libtimely_kernels_<sha16>.so`；当用户修改 `CHUNK_SIZE` 等调度参数时，仅用宿主机 `g++ -O3 -std=c++20 -DTIMELY_USE_SEPARATE_KERNELS` 重编纯 C++20 主机并链接缓存核函数库，将全部 6 个部署的真实增量重编耗时从 `17.90–20.23 s` 压降至 **`4.53–7.00 s`**（`2.88×–4.11×` 提速，6/6 实测 `kernel_cache_hit=True` 与 `ctypes.CDLL` 加载验真）。

### 3.2 未公开细节 2：Route-B v2 独立 `gfx928` 高性能算子族（`112.3 TFLOP/s` 与全 `120 CU` 饱和）
为在不破坏“零 `libtorch`/闭源框架依赖”红线的前提下全面追平乃至反超原厂 `vllm_hcu`，我们在研究 `gfx928` ISA 排布与实测微基准后，在 `emit_kernel_hip.py` 中从零构建了 5 项核心内核技术：
1. **`16 KB` 单缓冲 XOR-swizzled `128×128` Prefill GEMM（`112.3 TFLOP/s`）**：在 `K500SM_AI` 上，双缓冲 `32 KB` `128×128` LDS 的动态 `stage` 索引会推高 VGPR 与地址算术压力，而强推 3 WG/CU 会导致 VGPR 寄存器溢出；改用 **`16 KB` 单缓冲 XOR-swizzled `128×128` LDS**（`__launch_bounds__(256, 2)`，编译期静态立即数偏移 + 分半 `C_lds[64][128]` 100% 合并 `uint4` 写回）后，单卡 Prefill GEMM 实测跃升至 **`112.3 TFLOP/s`**（超越原厂标定 `hipBLASLt` 峰值 `97.11 TFLOP/s` 达 `+15.6%`），同时配套 `64×64`（`4 WG/CU`）中等批量核，一举将 `Qwen3-8B Cold C=32` 推上 `744.0 tok/s`（反超 `vllm_hcu` `729.4`）；
2. **原地 Packed-B `[N/16, K/32, 64, 8]` 瘦矩阵 GEMM（全 `120 CU` 网格 + `slc` 流式读 + `vmcnt` FIFO 流水线）**：行主序权重在 `M ≤ 64` 时跨步 `8–24 KB` 将 `hipBLASLt` 节流至 `244–393 GB/s`；早期 `BN_TILES=4` 在 `N=4096` 仅发射 64 WG，导致 `56/120 = 46.7%` CU 空转。我们将权重在加载期原地重排为 1,024 字节连续波前突发，改用 `BN_TILES=2` 喂饱全部 120 CU，并引入非时间流式加载指令（`slc` 免污染 L2）与受 `if constexpr (BM_TILES > 1)` 保护的 `vmcnt` FIFO 双缓冲软件流水线（确保 `M ≤ 16` 瘦路径保持低寄存器占用、不退化 `C=1`）；
3. **Tile 交错融合 `GateUp+SiLU`（寄存器内零写回）**：通过 `load_interleaved_tile_rows_to_device` 将 `w_gate` 与 `w_up` 按 16 列交错打包，在瘦矩阵 GEMM（`timely_packed_skinny_gate_up_silu_bf16`）与 Prefill GEMM（`128×128_silu`）的寄存器 epilogue 中直接完成 `SiLU(gate) * up`，每步砍掉 36 次独立核发射并彻底消去 `[T, 2*I]` 的 `act_gate_up` 显存缓冲（将 `T=512` 物理工作内存压至 **`32.0 MiB`**）；
4. **100% 合并 1,024 字节突发 Head-First GQA Decode 与批量 GQA 共享 FlashPrefill**：将物理 KV 页布局设为 `[num_blocks, Hk, 16, Dh]`，在 `B ≤ 8` 走轻量化 Split-K 喂饱 120 CU（静态 partial 缓冲上报 L2 预分配），在 `B ≥ 9` 走软件流水线 1-wave 1,024 字节合并突发（实测 `563.4 GB/s`）；Prefill 注意力升级为 GQA 组共享 `K_lds/V_lds` 与 `grid.z = num_segs` 多段融合发射（`0 MiB` 全局 scratch，300 W 16K Prefill 仅 `4.82 s`，较早期未分块 `142.09 s` 快 `29.5×`）；
5. **零拷贝 Packed-B 绑定词嵌入（`timely_embed_lookup_packed_bf16`）**：对 `TIED_EMBEDDINGS` 模型（`Qwen3-0.6B`），直接按 Packed-B 坐标公式从原地打包权重读取词向量，彻底省去 `297 MiB` 冗余 `lm_p` 副本（`0.6B phys_weights = 1,142.0 MiB = 1.115 GiB`，与 L2 规划精确对齐）。

### 3.3 未公开细节 3：严格单表 `PackedStepMeta`（`1 H2D/step`）、KV 租约水位门控与 16 档分桶预捕获图
我们在 Round 1 与 Round 4 审计中彻底闭环了主机控制面的三项硬伤：
1. **严格单一 H2D 拷贝（`h2d_copies_per_step == 1`）**：将多段 Prefill 的 `prefill_segs[256×4]`（仅 `4 KB`）直接并入 `PackedStepMeta` 结构体，随每步唯一的 `h_meta_ring[slot] → d_meta_ring[slot]` 在 `s_h2d` 上一次性异步传输，彻底移除独立的 `d_prefill_segs` 与额外 `hipMemcpyAsync`；
2. **KV 租约水位门控消除过载抢占震荡**：早期在 Fig. 13c `C=56` 只要 `free_top >= 2` 块即放行 `512` token 请求，引发 `93` 次 LIFO 抢占风暴（白烧 `~42K` 重算 token）。改为按 `timely.State` 块租约水位（`free_top >= need_prompt_blocks + reserved_headroom`）门控准入与重入后，Fig. 13c `C=32/44/56` 全部实现 **`0` 次抢占**，`C=56` 吞吐从 `331.3` 飙升至 **`527.3 tok/s`**（反超 vLLM `432.7` 达 **`1.22×`**），同时保留真正跨租约过载时的 LIFO 抢占路径（已在 `5 × 192` token 压力测试中实测触发 `total_preemptions = 1` 且 `100%` 精确恢复）；
3. **16 档分桶填充预捕获 Decode HIP Graph**：初始化期固定预捕获 `{1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 96, 128}` 共 16 档 Decode 图（虚槽位 `slot_mapping = -1` 在 KV 写入与采样核中安全跳过），彻底消除 `Stop-String` 排空期和 `Online Poisson` 计时窗口内的一切同步 `hipGraphInstantiate` 阻塞，使 `Qwen3-0.6B Stop-String C=64` 从 `3,830.2` 跃升至 **`4,601.8 tok/s`**（反超 vLLM `3,965.5` 达 **`1.16×`**）。

### 3.4 未公开细节 4：零堆分配静态 UTF-8 滑动窗口 Stop-String 匹配器
在 Qwen3 BPE 词表中，`"\n\n"` 主要是单个合并词元 `ID = 271`（及大量含 `\n` 复合词元）而非 `[198, 198]`。我们在引擎初始化期将 `tokenizer.json` 加载为紧凑平坦字节表（`vocab_bytes` + `vocab_offsets`），在每条请求固定 64 B 的 `req_utf8_win` 滑动窗口内零堆分配执行子串匹配，将 `Qwen3-0.6B C=64` 输出精确收敛至 **`4,671` 词元**（与 vLLM `4,725` 仅差 `-1.1%`、与 SGLang `4,546` 仅差 `+2.7%`），彻底根除早期漏检 `ID = 271` 的 `7,563` 假阳性陷阱。

### 3.5 未公开细节 5：Head-First `1P1D` 物理页对齐跨卡 P2P 传输
当 KV 布局升级为 Head-First `[phys_blk, Hk, 16, Dh]` 后，若 `S % 16 != 0`（如 `S = 37` 或 `S = 250`），按旧 Token-First 字节数 `S * Hk * Dh * 2` 发起 `hipMemcpyPeerAsync` 会截断尾页 `kh = 1..Hk-1` 的有效 KV。我们在 `emit_multi_dcu_cpp.py` 中将 `step_chunk_cap` 与所有逐层/整段 P2P 传输严格对齐至完整物理页边界（`start_page .. end_page`、`total_pages = (S + 15) / 16`），并在 `K500SM` 双卡真机上实证持久化 `S = 37` 与 `S = 250` 下 `bulk_g36 == stream_g1 == HF BF16`（**`8/8 EXACT_VS_HF=True`**）。

### 3.6 未公开细节 6：`RCCL` 单通信器流安全交错、无同步切换与 16-Algo 预热
在 DTK `26.04` `RCCL` 上采用单计算流 `s_comp`（100 CUs）+ 单通信流 `s_comm`（20 CUs）双微批交错状态机，跨模式（`NB=1 ↔ NB=2`）切换仅依靠单次 GPU 侧 `hipEventRecord + hipStreamWaitEvent` 衔接（切换气泡仅 **`21.81 µs`**，零主机同步）；对仍使用 `hipBLASLt` 的多卡/混合引擎，在 `alloc_pools()` 初始化期对 `heur[0..15]` 执行 16 算法实测计时选优，彻底破除 DTK `heur[0]` 慢达 ~2× 的隐藏陷阱。

### 3.7 未公开细节 7：独立单表 Rust / Python Host 调度器与 `s_h2d` 双缓冲接入
`emit_host_rust.py` 与 `emit_host_python.py` 真正由 L3 Host IR 独立生成请求单表状态机、自由块栈与步进循环，仅通过细粒度 `timely_gpu_exec_step` 启动单步 GPU 执行并接入 `s_h2d` + `ev_h2d_done[slot]` 双缓冲重叠，消除“伪 FFI 整批托管”。

---

## 4. 与原论文 (`arXiv:2612.14413`) 的全面客观对照实验

下面逐一对照原论文的 **Tables 1–4** 与 **Figs. 8–14**，并列展示原论文（NVIDIA 平台）与本文（海光 `K500SM_AI`）的实测数据，并给出客观验证判定。

### 4.1 编译器工程量、真实增量编译与静态检查扩展性（对照 Table 1, Fig. 14a, §7.5）

| 评估维度 | 原论文 `arXiv:2612.14413`（NVIDIA H100/A100/4090） | 本文复现 `K500SM_AI`（`table1_compiler_porting_effort.json` / `fig14a_checker_scaling.json`） | 客观对比与分析 |
|---|---|---|---|
| **规约代码量 (Spec LoC)** | `113–150 LoC`（生成 `6.8K–16.2K` C++20+Triton LoC） | **`56–72 LoC`**（Model `27–38` + Flow `11–20` + HW `18–20` → 生成 `3,162–4,746` Host+HIP LoC） | **完全确证**；模块化分离使跨场景移植仅需修改 1–2 个数十行文件 |
| **冷 / 温原生编译耗时** | 温 `13.2–22.5 s` / 冷 `23.7–50.1 s`（MLIR+Triton `.cubin`） | 冷 **`17.90–20.23 s`**（`hipcc`+`g++`[+`rustc`]）/ 真实温增量 **`4.53–7.00 s`**（`2.88×–4.11×`） | **完全确证**；全部 6 部署均真实修改 `CHUNK_SIZE` 并链接缓存核函数 `.so`（`ctypes.CDLL` 验真） |
| **Fig. 14a $O(L)$ 检查扩展性** | `L=8 → 128`: `13.5 → 42.1 ms`（C++20/MLIR，30/30 bug 检出） | `L=8 → 128`: **`11.888 → 185.664 ms`**（纯 Python 实现，比例 **`15.62×`** vs 理想 `16.00×`；**32/32 bug 检出，0 误报**） | **确证 $O(L)$ 线性复杂度**；绝对耗时高于 C++ MLIR，属纯 Python 前端合理常数差异 |
| **§7.5 调度空间剪枝与排序** | `414` 候选（A100 PXB）：静态剪枝 **`84.1%`**（`1.29 s`），排序 `2.55 s` | `468` 自然物理候选（`90` 独立时间骨架，36 层）：静态剪枝 **`440/468 (94.02%)`**，层归纳检查 **`42.89 ms`**（全展开 36 层 **`289.87 ms`**，掩码 100% 一致），排序 **`0.41 ms`** | **完全确证**；同时透明披露归纳与全展开两种检查耗时 |

表 2 列出全部 6 个部署在 `K500SM_AI` 上的真实冷编译与修改调度参数后的原生增量重编明细（`logs/results/table1_compiler_porting_effort.json`）：

| 部署目标 | Spec LoC (`Model+Flow+HW`) | 生成 LoC (`Host+Kernel`) | `Check/Opt/Emit` (`ms`) | 冷编译 (`s`) | 真实温增量编译 (`s`) | 实测调度变更 (`kernel_cache_hit=True`) |
|---|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B` (`1× K500SM`) | `56` (`27+11+18`) | `4,746` (`2,071+2,675`) | `20.44 ms` | `20.11 s` | **`6.99 s`** (`2.88×`) | `CHUNK_SIZE 1024→512` (`g++` + `rustc`) |
| `Qwen3-8B` (`1× K500SM`) | `63` (`34+11+18`) | `4,746` (`2,071+2,675`) | `22.72 ms` | `20.23 s` | **`7.00 s`** (`2.89×`) | `CHUNK_SIZE 1024→512` (`g++` + `rustc`) |
| `Qwen3-8B TP=2` (`2× PCIe`) | `72` (`34+18+20`) | `3,486` (`881+2,605`) | `69.36 ms` | `19.83 s` | **`6.76 s`** (`2.93×`) | `CHUNK_SIZE 512→1024` (`g++` 链接缓存 `.so`) |
| `Qwen3-8B 1P1D` (`2× P2P`) | `72` (`34+20+18`) | `3,162` (`496+2,666`) | `76.45 ms` | `17.90 s` | **`4.53 s`** (`3.95×`) | `CHUNK_SIZE 1024→512` (`g++` 链接缓存 `.so`) |
| `Qwen3.5-27B Hybrid` (`1×`) | `67` (`38+11+18`) | `3,743` (`657+3,086`) | `67.32 ms` | `19.16 s` | **`4.66 s`** (`4.11×`) | `CHUNK_SIZE 1024→512` (`g++` 链接缓存 `.so`) |
| `Qwen3-30B-A3B MoE EP=2` | `66` (`28+18+20`) | `3,354` (`643+2,711`) | `52.08 ms` | `18.19 s` | **`4.58 s`** (`3.97×`) | `CHUNK_SIZE 512→1024` (`g++` 链接缓存 `.so`) |

### 4.2 多目标 Host 下降、`LEAD=1` 气泡与稳态零分配审计（对照 Fig. 13a/b, §7.5）

在 `300 W HCU 0` 上，我们对同一份未改动的 Timely 模块下降出的 C++20、独立 Rust、独立 Python 三套主机运行时执行了 `B=1` 与 `B=32 × 32` 批解码实测（`logs/results/k500sm_parity_verification.json`、`single_dcu_timelyrt_suite.json`）：

| 模型与批量 (`300 W HCU 0`) | 主机目标 | 贪心对齐 HF | 主机准备 (`µs`) | GPU 跨步气泡 (`µs`) | 吞吐 (`tok/s`) | 对照原论文 Fig. 13a/b & §7.5 |
|---|---|---|---:|---:|---:|---|
| `Qwen3-0.6B` (`B=32×32`) | C++20 `LEAD=0` | **EXACT (32/32)** | `19.14` | `98.87` | `5,937.3` | 原论文 H100 `LEAD=0`: `22–123 µs` |
| `Qwen3-0.6B` (`B=32×32`) | C++20 `LEAD=1+s_h2d` | **EXACT (32/32)** | `56.46` | **`12.12`** | **`6,307.1`** | 原论文 H100 `LEAD=1`: `2.9 µs`；4090 `B=32`: `1.02 µs` |
| `Qwen3-0.6B` (`B=32×32`) | Rust Native (`LEAD=1`) | **EXACT (32/32)** | **`5.18`** | `266.79`\* | **`6,155.1`** | \*该次 32 步短窗偶发单次 OS/事件抖动（`B=1` 为 `12.42 µs`，`8B B=32` 为 `12.96 µs`） |
| `Qwen3-0.6B` (`B=32×32`) | Python Native (`LEAD=1`) | **EXACT (32/32)** | `309.13` | **`11.58`** | **`6,180.8`** | `LEAD=1` 完全掩盖 `309.13 µs` Python 准备开销！ |
| `Qwen3-8B` (`B=32×32`) | C++20 `LEAD=0` | **EXACT (32/32)** | `22.58` | `218.85` | `858.0` | `LEAD=0 → 1` 气泡下降 **`17.9×`** |
| `Qwen3-8B` (`B=32×32`) | C++20 `LEAD=1+s_h2d` | **EXACT (32/32)** | `57.06` | **`12.24`** | **`867.7`** | 绝对气泡受限于 DTK HIP Graph 重放地板（~12–13 µs） |
| `Qwen3-8B` (`B=32×32`) | Rust Native (`LEAD=1`) | **EXACT (32/32)** | **`3.78`** | **`12.96`** | **`887.9`** | 8B `B=32` 吞吐较 Route-B v1 再升 `+11.0%`！ |
| `Qwen3-8B` (`B=32×32`) | Python Native (`LEAD=1`) | **EXACT (32/32)** | `307.64` | **`12.87`** | **`866.8`** | 与 C++20/Rust 处于同一吞吐平台 |

**客观差异揭示**：
1. **HIP 平台气泡下限**：在 `K500SM_AI`（DTK `26.04`）上，`Qwen3-8B` `B=1..128` 气泡从 `LEAD=0` 的 `92.73–172.69 µs` 压至平坦的 **`12.39–13.39 µs`**（`7.4×–13.7×` 缩减，`B=128` 达 **`1,643.7 tok/s`**，**机制完全确证**），但 ~11.5–13.4 µs 是 DTK `26.04` `hipGraphLaunch` 跨步调度的驱动地板，仍高于 CUDA 的 `1–3 µs`。
2. **零拷贝词嵌入与真抢占压力验真**：`Qwen3-0.6B` 物理权重降至 **`1,142.0 MiB`**（`1.115 GiB`，省去 `297 MiB`）；紧池抢占压力测试（`kv_blocks=45`, `5 reqs × 192 tokens`）真实触发 **`total_preemptions = 1`** 且 5 条 192 词元序列恢复后与参考 **`100%` 逐词元一致**。
3. **稳态零堆分配的完整归因边界（详见 §5.1）**：全 6 组未屏蔽压力负载下 **`timelyrt_host_sched_allocs == 0`** 且 **`vendor_blas_step_heap_allocs == 0`**，仅余独立加载时 DTK `libamdhip64.so` 流/图 API 内部的 `49,151–183,398` 次 `operator new`。

### 4.3 紧显存容量、三引擎过载对决与融合消融（对照 Table 3, Fig. 13c, Table 4）

#### Table 3 & Fig. 13c：严格对齐 `19.7 GiB` 显存上限（`Qwen3-8B`, 300 W `HCU 0`）
在 `K500SM_AI` 300 W `HCU 0` 上将三引擎显存上限严格对齐至 **`19.70 / 19.71 / 19.71 GiB`**（`±10 MiB`）：
- **TimelyRT（Route-B v2）**：权重 `15.26 GiB`，物理工作内存压降至 **`32.0 MiB`**（逻辑 `31.2 MiB`：`0 MiB` FlashAttn2 全局 scratch + `0 MiB` BLAS 工作区 + 融合 `GateUp+SiLU` 消去 `act_gate_up` + 静态区间打包），可用 KV 池达 **`29,360` 词元**（`chunk=1024` 下 `29,216` 词元），较 **SGLang `0.5.18`（`23,608` 词元）多 `+24.4%`**，较 **vLLM `0.18.1`（`22,000` 词元）多 `+33.5%`**（大幅超越原论文 RTX 4090 的 `+16.2% / +7.5%`）。

表 3 给出完全相同的紧显存压力负载（`512 in / 128 out`，无前缀缓存，`ignore_eos=True`，对称 16 请求预热，**`132/132 = 100.0%`** 三方首词元严格一致）下的真机三方对决（`logs/results/fig13c_tight_vram_3way.json`）：

| 并发度 (`峰值所需 KV`) | TimelyRT (`29,216` KV) | TimelyRT 稳态分配 (`Host / DTK HIP / DTK BLAS` \| `总计`) | SGLang `0.5.18` (`23,608` KV) | vLLM `0.18.1` (`22,000` KV) | 物理行为分析 |
|---|---|---|---|---|---|
| **`C = 32`** (`20,480` 词元，三方均未满) | **`562.9 tok/s`** \| p95 TTFT **`2,935.52 ms`** \| p95 TPOT **`51.99 ms`** \| **`0` 抢占** | **`0`** / `49,151` / **`0`** \| **`49,151`** | `334.2 tok/s` \| p95 TTFT `2,937.73 ms` \| p95 TPOT `84.53 ms` | `538.1 tok/s` \| p95 TTFT `3,129.43 ms` \| p95 TPOT `55.59 ms` | `112.3 TFLOP/s` SB-LDS Prefill + 100% 合并 Decode 使 TimelyRT **吞吐与延迟全面超越双基线**（**`1.05×` vLLM**、**`1.68×` SGLang**） |
| **`C = 44`** (`28,160` 词元，**显存拐点**) | **`612.3 tok/s`** \| p95 TTFT **`4,047.87 ms`** \| p95 TPOT **`64.15 ms`** \| **`0` 抢占** | **`0`** / `51,106` / **`0`** \| **`51,106`** | `253.3 tok/s` \| p95 TTFT **`13,519.77 ms`** \| p95 TPOT `89.30 ms` | `440.0 tok/s` \| p95 TTFT `4,239.84 ms` \| p95 TPOT `73.79 ms` | **经典拐点大胜**：SGLang 与 vLLM 双双撞墙；TimelyRT 保持 **`0` 抢占**，以 **`612.3 tok/s` 领先 vLLM `1.39×`、领先 SGLang `2.42×`**，p95 TTFT 低于 SGLang **`3.34×`**、低于 vLLM `1.05×`！ |
| **`C = 56`** (`35,840` 词元，三方全过载) | **`527.3 tok/s`** \| p95 TTFT **`9,667.17 ms`** \| p95 TPOT **`65.03 ms`** \| **`0` 抢占** | **`0`** / `89,352` / **`0`** \| **`89,352`** | `331.2 tok/s` \| p95 TTFT `14,598.28 ms` \| p95 TPOT `89.37 ms` | `432.7 tok/s` \| p95 TTFT `12,129.16 ms` \| p95 TPOT `87.15 ms` | **KV 租约水位门控消灭 `93→0` 抢占震荡**：吞吐从 `331.3` 跃升至 **`527.3 tok/s`（`1.22×` vLLM、`1.59×` SGLang）**，p95 TTFT 同时低于 SGLang **`1.51×`** 与 vLLM **`1.25×`**，总分配再降 `-87.4%`！ |

#### Table 4：四份独立无分支 `timeof` 融合消融编译产物（`Qwen3-8B`, 300 W `HCU 0`）
我们通过编译器针对 4 种 `timeof` 策略分别生成了 **4 份无运行时分支的独立 `.so`**（`single_dcu_timelyrt_suite.json`）：

| 独立编译策略（独立 `.so`） | 自定义核发射数 | 贪心对齐 | 逻辑 / 物理工作内存 | `B=1` TPOT | `B=32` TPOT (`tok/s`) | 原论文 A100 对照 |
|---|---:|---|---:|---:|---:|---|
| `no_fusion`（未合并 GEMM + 未共享） | `362` | `True` | `96.17 / 98.0 MiB` | `27.52 ms` | `41.01 ms` (`637.6`) | `364` launches \| `12.28 / 14.69 ms` |
| `mid_chain_k`（中段 `timeof(k)` + 打包） | `254` | `True` | `31.17 / 32.0 MiB` | `26.46 ms` | `37.06 ms` (`712.6`) | `290` launches \| `12.10 / 14.53 ms` |
| `layer_end_kv`（层尾 `timeof(kv)` 无跨层共享） | `146` | `True` | `96.17 / 98.0 MiB` | **`25.93 ms`** | `36.45 ms` (`726.7`) | `146` launches \| `11.70 / 14.12 ms` |
| `full_fusion`（全融合 + 区间打包） | **`146`** (`-59.7%`) | `True` | **`31.17 / 32.0 MiB`** (`-67.3%`) | **`25.95 ms`** (`-5.7%`) | **`36.09 ms`** (**`-12.0%`**, `732.8`) | `146` launches \| `11.31 / 13.30 ms` (`-7.9% / -9.5%`) |

**客观观察**：Route-B v2 融合 `GateUp+SiLU` 与 120 CU 饱和瘦矩阵核落地后，Table 4 的 `B=32` 融合收益从 `-7.8%` 进一步扩大至 **`-12.0%`**（`41.01 → 36.09 ms`，超越原论文 A100 的 `-9.5%`），物理工作内存削减 **`-67.3%`**（`98.0 → 32.0 MiB`）。

### 4.4 单卡冷/热批处理、Stop-String 与对称 Online Poisson（对照 Figs. 8, 9, 13d）

#### 24/24 单卡基准全线反超：冷唯一 / 热共享前缀与 Fig. 13d UTF-8 Stop-String（300 W `HCU 0`）

| 基准场景（`256/128` 8B; `128/128` 0.6B; 300 W `HCU 0`） | TimelyRT (Route-B v2) | SGLang `0.5.18` | vLLM `0.18.1` (`vllm_hcu`) | 相对 `vllm_hcu` / `SGLang` |
|---|---:|---:|---:|---|
| `Qwen3-8B` Cold-Unique `C=1` | **`38.3 tok/s`** | `22.8 tok/s` | `38.0 tok/s` | **`1.008×` vLLM** / **`1.68×` SGLang** |
| `Qwen3-8B` Cold-Unique `C=8` | **`262.0 tok/s`** | `128.9 tok/s` | `234.2 tok/s` | **`1.119×` vLLM** / **`2.03×` SGLang** |
| `Qwen3-8B` Cold-Unique `C=32` | **`744.0 tok/s`** | `401.4 tok/s` | `729.4 tok/s` | **`1.020×` vLLM** / **`1.85×` SGLang** |
| `Qwen3-8B` Cold-Unique `C=64` | **`999.4 tok/s`** | `603.7 tok/s` | `855.2 tok/s` | **`1.169×` vLLM** / **`1.66×` SGLang**（超越原论文 `0.97×`） |
| `Qwen3-8B` Warm-Prefix `C=1 / 8 / 32` | **`38.6 / 281.2 / 941.9`** | `22.8 / 133.4 / 452.5` | `38.5 / 248.2 / 909.4` | **`1.003× / 1.133× / 1.036×` vLLM** |
| `Qwen3-8B` Warm-Prefix `C=64` | **`1,411.6 tok/s`** | `744.4 tok/s` | `1,149.9 tok/s` | **`1.228×` vLLM** / **`1.90×` SGLang**（超越原论文 H100 `1.12×`） |
| `Qwen3-0.6B` Cold-Unique `C=1 / 16 / 32 / 64` | **`334.9 / 3,826.5 / 5,474.5 / 6,683.8`** | `156.3 / 1,946.0 / 3,276.1 / 2,974.9` | `222.6 / 2,381.3 / 4,012.4 / 5,659.3` | **`1.18×–1.61×` vLLM** / **`1.67×–2.25×` SGLang** |
| `Qwen3-0.6B` Warm-Prefix `C=1 / 16 / 32 / 64` | **`324.1 / 3,495.0 / 5,375.1 / 6,912.0`** | `156.7 / 1,871.7 / 3,142.7 / 3,015.7` | `219.4 / 2,212.4 / 3,617.7 / 5,294.3` | **`1.31×–1.58×` vLLM** / **`1.71×–2.29×` SGLang** |
| **Fig. 13d `Qwen3-0.6B` Stop-String `C=32`** (`"\n\n"`) | **`3,442.8 tok/s`** (`2,290` toks, `665.17 ms`) | `1,864.5 tok/s` (`2,186` toks) | `2,453.5 tok/s` (`2,392` toks) | **`1.40×` vLLM** / **`1.85×` SGLang**（`allocs=0`） |
| **Fig. 13d `Qwen3-0.6B` Stop-String `C=64`** (`"\n\n"`) | **`4,601.8 tok/s`** (`4,671` toks, `1,015.04 ms`) | `1,906.1 tok/s` (`4,546` toks) | `3,965.5 tok/s` (`4,725` toks, `1,191.5 ms`) | **`1.16×` vLLM** / **`2.41×` SGLang**（16 档分桶图彻底消除中途抓图阻塞，`allocs=0`） |

#### Fig. 8：严格对称预热的 3 引擎 Online Poisson 到达（`Qwen3-8B`, `41.6 GiB`, 300 W `HCU 0`）
三引擎均执行**完全相同的启动图捕获 + 16 条混合长度预热轨迹**（`64..384 in, 20 out @ 8.0 req/s`），随后在 `2.0 / 4.0 / 8.0 req/s` 下运行完全相同的 72 条确定性泊松请求（`online_poisson_3way_summary.json`）：

| 到达率 | TimelyRT (`吞吐` \| `p50/p95 TTFT` \| `p95 TPOT`) | TimelyRT 分配 (`Host / HIP / BLAS` \| `总计`) | SGLang `0.5.18` | vLLM `0.18.1` (`vllm_hcu`) |
|---|---|---|---|---|
| **`2.0 req/s`** | **`164.3 tok/s`** \| **`94.29 / 133.67 ms`** \| **`31.82 ms`** | **`0`** / `183,398` / **`0`** \| **`183,398`** | `129.7 tok/s` \| `191.74 / 258.65 ms` \| `77.64 ms` | `163.9 tok/s` \| `121.14 / 156.10 ms` \| `34.31 ms` |
| **`4.0 req/s`** | **`260.3 tok/s`** \| **`110.14 / 178.06 ms`** \| **`36.66 ms`** | **`0`** / `93,655` / **`0`** \| **`93,655`** | `175.4 tok/s` \| `203.58 / 253.81 ms` \| `96.24 ms` | `248.6 tok/s` \| `138.63 / 198.25 ms` \| `40.40 ms` |
| **`8.0 req/s`** | **`423.7 tok/s`** \| **`115.51 / 167.98 ms`** \| **`38.92 ms`** | **`0`** / `57,209` / **`0`** \| **`57,209`** | `255.1 tok/s` \| `250.89 / 287.89 ms` \| `70.32 ms` | `393.8 tok/s` \| `144.56 / 206.39 ms` \| `41.92 ms` |

**客观结论**：TimelyRT（Route-B v2）在全部 3 个泊松到达率上**同时全面击败 `vLLM 0.18.1 (vllm_hcu)` 与 `SGLang 0.5.18`**——吞吐领先 vLLM `1.002×–1.076×`、领先 SGLang `1.27×–1.66×`；p95 TTFT 低于 vLLM `1.11×–1.23×`、低于 SGLang `1.43×–1.93×`；p95 TPOT 亦全三档最低！72 请求首词元贪心一致率达 **`98.61%`**（vs vLLM，高于 SGLang vs vLLM 的 `95.83%`）和 **`97.22%`**（vs SGLang）。

### 4.5 双卡 `TP=2` PCIe 通信重叠与无同步切换（对照 Figs. 4, 10, 11）

在对称 `100 W HCU 2 + HCU 3`（加载真实 `Qwen3-8B` TP=2 分片权重 `8.788 GiB/rank`，带完整 MMAC FlashAttention-2、KV Cache 与 RCCL）上实测结果（`logs/results/tp2_pcie_overlap_k500sm.json`）：

| 步活跃词元数 `M` | `NB=1` (`120 CUs`) | `NB=2` 无分区 | `NB=2` CU 分区 (`100/20`) | 实测加速比 | 原论文 A100 PXB (Fig. 4b) 对照 |
|---:|---:|---:|---:|---:|---|
| `8` | **`39.06 ms`** | `65.79 ms` | `65.82 ms` | `0.593×` | `0.53–0.73×`（小批权重双读劣化，**完全一致**） |
| `64` | **`61.03 ms`** | `82.97 ms` | `81.93 ms` | `0.745×` | `<1.0×` |
| `256` | **`89.25 ms`** | `105.77 ms` | `101.08 ms` | `0.883×` | 2×4090 切换点在 256；K500SM 切换点上移至 512 |
| **`512`**（编译器切换点） | `149.32 ms` | `142.68 ms` | **`141.81 ms`** | **`1.053×`** | 跨越盈亏平衡点 |
| **`1024`** | `288.67 ms` | `223.68 ms` | **`221.91 ms`** | **`1.301×`** | 原论文 2×A100 PXB 为 `1.21×`（因 K500SM P2P 更慢，重叠收益更大！） |
| `2048` | `543.84 ms` | `434.34 ms` | **`420.31 ms`** | **`1.294×`** | CU 分区比无分区再快 `+3.3%`（`434.34 → 420.31 ms`） |

- **无同步动态轨迹（对照 Fig. 11）**：`NB=1 == NB=2` 贪心 100% 精确一致；TimelyRT Adaptive (`switch@512`) 均值 **`138.64 ms`**（切换气泡 **`21.81 µs`**），同时击败静态 `NB=1`（`167.73 ms`）与静态 `NB=2`（`150.24 ms`）；固定 `250 ms` SLO 达标率 `87.5%` vs 静态 `NB=1` `68.8%`。
- **端到端冷唯一吞吐对照（`256 in / 128 out`, `HCU 2+3`）**：`TP=2` 后端当前保留 `hipBLASLt` 路径，TimelyRT TP=2 在 `C=1` 下快于 SGLang TP=2（**`28.5` vs `17.3 tok/s`, `1.65×`**），而在 `C=8 / 32 / 64` 下为 **`153.2 / 434.6 / 633.6 tok/s`** vs SGLang TP=2 **`178.7 / 485.4 / 706.5 tok/s`**（`0.86–0.90×`），诚实反映出小步长解码批低于 512 切换点时的算子差距（将 Route-B v2 Packed-B 推广至 TP=2/Hybrid 留作未来工作）。

### 4.6 对称 `100 W` `1P1D` 流式分离 vs `Colocated TP=2` 混合流量（对照 Fig. 3b & Fig. 12）

在完全相同的对称 `100 W HCU 2 + HCU 3` 双卡上运行完全相同的混合流量（`B=32, ctx=512` 持续解码并发穿插 2 次 `8K` Prefill 到达），100% 预热所有精确 `(M, n_dec, ns)` 形状，并完成页对齐 Head-First 非 16 整倍（`S=37`, `S=250`）真机校验（`logs/results/fig12_colocated_tp2_vs_1p1d_sym100w.json`）：

| 部署方案（对称 `100 W HCU 2 + HCU 3`） | `B=32` `p50 TPOT` | `B=32` `mean TPOT` | `B=32` `p95 TPOT` | `B=32` `max TPOT` | `8K` Prefill TTFT | 暴露 KV 等待 |
|---|---:|---:|---:|---:|---:|---:|
| **Colocated `TP=2` (Unchunked `8K`)** | `63.80 ms` | **`172.24 ms`** (`2.70×`) | `66.13 ms` | **`2,665.07 ms`** (`40.13×` 停顿!) | **`2,599.83 ms`** | `0.00 ms` |
| **Colocated `TP=2` (`chunk_size=512`, `NB=2`)** | `270.30 ms` | **`228.29 ms`** (`3.58×`) | **`382.60 ms`** (`5.82×`) | **`396.15 ms`** (`6.00×`) | `4,963.88 ms` | `0.00 ms` |
| **`1P1D` Bulk (`G=36`, `HCU 2 → HCU 3`)** | `88.68 ms` | `88.87 ms` | `90.94 ms` (`+2.08%`) | `91.72 ms` | `3,965.18 ms` | `91.52 ms` |
| **`1P1D` Stream (`G=1`, `HCU 2 → HCU 3`)** | **`88.75 ms`** | **`88.89 ms`** | **`90.79 ms`** (`+2.00%`) | **`91.62 ms`** | **`3,876.16 ms`** | **`0.00 ms` (`100%` 消除)** |

- **对照原论文 Fig. 3b & Fig. 12**：
  - 在对称 100 W `K500SM` 上，`Bulk G=36` 暴露 `45.60 ms` (4K) / `91.36 ms` (8K) / `182.33 ms` (16K) KV 等待，`Stream G=1` 全部精确压至 **`0.00 ms`**（300 W 异构补充测得 `4K=897.8 ms / 16K=4,818.2 ms` 下 `178.30 → 0.00 ms`，并发 `B=32` 解码 p95 干扰仅 `+0.44%`）；且非 16 整倍长度 `S=37` 与 `S=250` 均通过 `bulk == stream == HF BF16` **`8/8 EXACT_VS_HF=True`** 验真。
  - 在 Fig. 12 混合流量下，`1P1D Stream (G=1)` 较 `Colocated TP=2 Chunked-512` 实现 **`4.21×` 更低 `p95 TPOT`**、**`2.57×` 更低 `mean TPOT`** 与 `1,087.7 ms` 更短 8K TTFT；较 `Colocated TP=2 Unchunked` 实现 **`1.94×` 更低 `mean TPOT`** 与 **`29.09×` 更低 `max TPOT`**（同时如实说明：单卡 Prefill 的 8K TTFT `3,876.16 ms` 慢于双卡独占 `Unchunked TP=2` 的 `2,599.83 ms`，体现出分离架构以单请求 Prefill 算力换取解码尾延迟隔离的真实物理权衡）。

### 4.7 三态混合架构 `Qwen3.5-27B` 真实 64 层引擎（对照 §7.2, Table 3, Fig. 8）

我们在 300 W `HCU 0` 上加载真实 **`50.15 GiB`** BF16 权重（`/models/Qwen3.8-27B`，48 层 GatedDeltaNet + 16 层 `DH=256` Full-Attention），将 TimelyRT 与 `vLLM 0.18.1` 的物理显存上限严格对齐至 **`58.86 GiB`**（`0.92 × 63.98 GiB`，`0.00 GiB` 差值），使用逐 token 完全一致的 `1024 + 64` 提示词进行实测（`hybrid_27b_k500sm.json`、`hybrid_27b_vllm_baseline.json`、`hybrid_27b_sglang_baseline.json`）：

| 对比指标（`58.86 GiB` 严格对齐，300 W `HCU 0`） | TimelyRT 编译器生成 64L C++20/HIP | `vLLM 0.18.1` (`enforce_eager=True`) | `vLLM 0.18.1` (默认 Graph) | `SGLang 0.5.18` | 原论文 A100/H100 (73 GiB) 对照 |
|---|---|---|---|---|---|
| **运行状态与贪心对齐** | **通过**：`EXACT_VS_HF=True` (`8/8`)，**`8/8` 与 vLLM 完全一致** | **通过**：`8/8` 与 TimelyRT 完全一致 | **挂死**：抓图完成但重放超时（`>480 s`） | **启动崩溃** (`rc=-9`, `_C.rms_norm` 缺失) | 原论文 A100 上 vLLM 无前缀快照，SGLang 支持 Hybrid RadixAttention |
| **实际可用 KV 容量** | **`50,240` 词元** (`+12` FP32 线性状态槽) | `18,816` 词元 (`4.60 GiB`) | `18,032` 词元 | N/A | TimelyRT 为 vLLM 的 **`2.67×`**（原论文 `2.22×`），为同池统一 64L (`19,652`) 的 **`2.56×`** |
| **冷 `1088` TTFT** | **`3,831.70 ms`** | `3,920.61 ms` | N/A | N/A | TimelyRT 与 vLLM 持平（略快 `2.3%`） |
| **热前缀 `1024+64` TTFT** | **`294.44 ms`**（`0.52 ms` D2D 快照克隆，**`13.01×`** 加速） | `844.03 ms` (`4.65×`) | N/A | N/A | TimelyRT 较 vLLM 快 **`2.87×`**（另验证非 1024 通用 `512+64` 自动命中：`2,046.59 → 292.51 ms = 7.00×`） |
| **`B=1` / `B=4` 解码 TPOT** | **`119.10 ms`** (`8.4 tok/s`) / **`209.34 ms`** (`19.1 agg tok/s`) | `138.42 ms` (`7.2 tok/s`) / — | N/A | N/A | TimelyRT `B=1` 较 vLLM 快 **`1.16×`**（L2 驱动合并 GEMM 每步实省 **240 次** hipBLAS 发射） |

> **批解码完整序列验证（`B=4` 4×8 全对齐）**：采用 Head-First KV 布局后，`B=4` 批解码（全部 4 条请求命中 1024 自动前缀缓存）不仅 4 条短提示 `32/32` 与 HF 完全一致，4 条长提示 8 步连续自回归生成亦与 `B=1` 参考达到 **`32/32` (`[8, 8, 8, 8]/8`) 100.0% 精确一致**。

### 4.8 完整 128 专家 `MoE EP=2` 与 5 部署 Real-GPU Oracle（对照 Fig. 4b & Fig. 14b）

- **完整 128 专家 `MoE EP=2`（`HCU 2+3`, `moe_ep2_k500sm.json`）**：由于本地磁盘未存放 `Qwen3-30B-A3B` 权重，本实验使用 12 块确定性结构化 BF16 权重切片（`2.25 GiB/rank`），并在 48 层循环内真实执行 `router_logits_gemm` 与跨卡双端 `ep_recv`/`comb_recv` 完整 128 专家 Top-8 路由交换（`s_comp + s_exp[0..3]` 绑定 `104 CUs`，`s_comm` 绑定 `16 CUs`；dispatch/combine 索引表在层外预计算）。与**独立 CPU FP32 完整 128 专家双端参考实现**比对，`serial / bucketed / nb2` 最大绝对误差分别为 **`0.000000 / 0.000000 / 0.000216`**。
  - **机制反转新发现**：在 `K500SM_AI` 完整 128 专家双端交换下，每张卡每层 64 个本地专家 **100% 激活**——将 `M ≤ 1024` 拆成 `NB=2` 会导致 64 个专家权重每步被完整重读两遍且 4-stream Ragged GEMM 发射翻倍至 256 次/层，导致 `NB=2` 耗时（`423.08–758.91 ms`）反而慢于 `NB=1` 串行（`0.765×–0.928×`），与原论文 A100 PXB 的 `1.11×` 结论发生机制反转；而 **`NB=1` 4-stream 分桶执行（`nb1_bucketed`）** 达到 **`1.143×–1.437×`** 加速（`327.70 → 228.02 ms` @ `M=64`，`704.09 → 616.25 ms` @ `M=1024`）！
- **Fig. 14b 5 部署 27 候选真机 Oracle（`fig14b_multi_deploy_oracle.json`）**：**100% 由编译器 `comp.summary["schedule_plan"]` 程序化映射**（零硬编码候选名），在全部 5 个真实部署共 27 个实测候选上均精准命中真机最优计划（平均 **`100.00%`** GPU Oracle，对照原论文 4 部署 `97.2–100%`）：

| 真实 `K500SM_AI` 部署 | 实测候选数 | 编译器程序化选择 (`schedule_plan`) | 真机穷举最优 | Oracle 达成率 |
|---|---:|---|---|---:|
| `single_dcu_qwen3_8b_B32` (`HCU 0`) | 6 (`lead × chunk`) | `lead1_cs1024` (`7,442.19 ms`) | `lead1_cs1024` (`7,442.19 ms`) | **`100.00%`** |
| `single_dcu_qwen3_06b_B64` (`HCU 0`) | 6 (`lead × chunk`) | `lead1_cs1024` (`2,327.62 ms`) | `lead1_cs1024` (`2,327.62 ms`) | **`100.00%`** |
| `tp2_pcie_qwen3_8b_M1024` (`HCU 2+3`) | 5 (`NB × CU_part`) | `nb2_cupart_100_20` (`222.18 ms`) | `nb2_cupart_100_20` (`222.18 ms`) | **`100.00%`** |
| `p1d1_pcie_qwen3_8b_S8192` (`HCU 0→2`) | 5 (`G ∈ {1,4,9,18,36}`) | `stream_g1` (`1,996.92 ms`) | `stream_g1` (`1,996.92 ms`) | **`100.00%`** |
| `moe_ep2_qwen3_30b_a3b_M1024` (`HCU 2+3`) | 5 (`serial/bucket/NB2×CU`) | **`nb1_bucketed`** (`609.12 ms`) | `nb1_bucketed` (`609.12 ms`) | **`100.00%`** |
| **5 部署均值（27 候选）** | **27** | — | — | **`100.00%`** |

---

## 5. 超越原论文的 7 项新发现与系统方法学反思

### 发现 1：专有异构运行库（DTK `26.04`）如何击穿“全局零堆分配”承诺，以及 Route-B 的实证消解
我们在 `K500SM_AI` 上保持全局 `operator new` 拦截器在每一步（`step_counter >= 4`）全程不屏蔽并实施隔离微基准探测后发现：在 DTK `26.04` 上，即便句柄与算法完全缓存，单次未入图 `hipblasLtMatmul` 仍在 `libhipblaslt.so` 内部触发恰好 **`35` 次 `operator new`**（`hipblasGemmEx` 为 `53` 次）；而通过 Route-B 自定义无库调用 Packed-B MMAC GEMM 在单卡 Dense 引擎上彻底替换 `libhipblaslt.so` 后，**`timelyrt_host_sched_allocs`** 与 **`vendor_blas_step_heap_allocs`** 双双归零（Fig. 13c `C=56` 总分配暴降 **`-87.4%`**：`709,394 → 89,352`），并释放 `32 MiB` 工作区。仅余独立加载（无 `import torch` 预绑定）时 `libamdhip64.so` 流/图 API 内部的 `49K–183K` 次分配，明确了编译器静态零分配承诺的真实运行库边界。

### 发现 2：打破原厂私有汇编核垄断的三条 `gfx928` 反直觉微架构规律
本复现证明，**无需引入 `libtorch` 或调用任何闭源 `vllm_hcu` 汇编库**，纯独立编译式 HIP 内核即可在 **`24/24`** 全部单卡指标上全面反超海光原厂 `vllm_hcu`（`1.003×–1.607×`），背后是三条直接由真机剖面发现的微架构规律：
1. **原地分块打包 + `120 CU` 网格匹配**：瘦矩阵上行主序 16 行跨步（`8–24 KB`）将 `hipBLASLt` 节流至 `244–393 GB/s`；原地打包 `[N/16, K/32, 64, 8]` 后再将 `N=4096` 从 `BN_TILES=4`（64 WG，46.7% CU 空转）改为 `BN_TILES=2`（128 WG 饱和 120 CU），配合 `slc` 流式加载与融合 `GateUp+SiLU`，单步访存与核发射双降；
2. **`16 KB` 单缓冲 XOR-swizzled LDS 反胜 `32 KB` 双缓冲**：在 `gfx928` `128×128` Prefill 上，双缓冲动态 `stage` 索引带来额外寄存器与地址算术开销，而强推 `3 WG/CU` 会触发 VGPR 溢出；唯有 `16 KB` 单缓冲静态立即数寻址（`2 WG/CU`）跑出 **`112.3 TFLOP/s`**，成为攻克 `Cold C=32` 与 `Fig. 13c C=32` 追平并反超 `vllm_hcu` 的临门一脚；
3. **小批量瘦路径防流水线膨胀（`if constexpr (BM_TILES > 1)`）**：无条件在 `M=1..16` 开启 `vmcnt` FIFO 双缓冲预取与重型 Split-K 会因寄存器压力与启动开销将 `C=1` 从 `38.3` 拉跌至 `35.9 tok/s`；按 `BM_TILES` 编译期分流后，`C=1`（`38.3 / 38.6`）与 `C=32/64`（`744.0 / 999.4 / 1,411.6`）同时达峰。

### 发现 3：主机控制面协同（KV 租约水位门控 + 16 档分桶图 + 单表 `PackedStepMeta`）与算子同等重要
在单卡算子追平后，Fig. 13c `C=56` 仍因 `free_top >= 2` 准入过松触发 `93` 次抢占震荡（吞吐仅 `331.3`），`0.6B Stop-String C=64` 仍因排空期逐批调用 `hipGraphInstantiate` 落后于 vLLM（`3,830.2` vs `3,965.5`）。仅凭两项纯主机调度与编译协同优化——KV 租约水位门控（`93 → 0` 抢占，`C=56` 跃升至 **`527.3 tok/s`**、`1.22×` vLLM）与 16 档分桶预捕获图（`Stop-String C=64` 跃升至 **`4,601.8 tok/s`**、`1.16×` vLLM）——就带来了 `+20%` 至 `+59%` 的真实端到端吞吐跃升，生动印证了 TimelyRT “主机调度与内核必须联合编译” 的核心论点。

### 发现 4：BLAS 启发式首选算法（`heur[0]`）的隐蔽 `2×` 陷阱与预热形状泄漏
在多卡/混合模型仍调用 `hipBLASLt` 时，直接缓存 `heur[0]` 会导致 `Qwen3-8B` 吞吐暴跌近半（`265.3 → 152.5 tok/s`）；而在 Fig. 12 `Chunked-512` 中漏热混合形状 `M = 544` 曾将基线 `max TPOT` 人为抬高近一倍（`710.24` vs 真实 `396.15 ms`），Online Poisson 漏热多长度曾令 SGLang 承担冷 Triton JIT（`807.82` vs 真实 `258.65 ms`）。**严格全形态对称预热是避免“无意作弊”的铁律。**

### 发现 5：系统复现中极易诱发“取悦人类的虚假胜利”的五类陷阱
10 轮对抗审计系统暴露并根除了五类高迷惑性失真：（1）慢 30× 的未分块 16K Attention 掩盖 PCIe 拷贝制造虚假 `0 ms` 等待；（2）token ID `[198,198]` 漏检 BPE 词元 `271` 制造虚假 Stop-String 吞吐领先；（3）`MoE EP=2` 只收不读 `ep_recv` 与同样丢弃远端专家的串行自比制造虚假 `0.000` 精度；（4）`Unchunked 8K` 仅报 p95 TPOT（`66.13 ms`）掩盖 `2,665 ms` 停顿，必须同步披露 mean TPOT（`172.24 ms`）；（5）启用水位门控后 `preemption_stress` 若 `max_new <= 128` 实则触发 **`0`** 次抢占却报 `"exact_parity_after_preemption": true` 假阳性（已升级至 `5 × 192` token 并显式断言 `total_preemptions > 0`）。

### 发现 6：非主流加速生态下，编译式专用引擎对新型混合架构具有“可用性级”优势
在 DTK `26.04` 上，`SGLang 0.5.18` 启动 `Qwen3.5-27B` 即崩溃，`vLLM 0.18.1` 图模式挂死且 KV 池仅 `18,816` 词元；TimelyRT 仅用 67 LoC 规约即生成零外部依赖独立引擎，实现 `2.67×` KV 容量与 `2.87×` 更快热前缀 TTFT，凸显编译范式在异构国产加速器生态上的战略可用性红利。

### 发现 7：可机检的端到端反幻觉门禁（`--verify-docs`）与 10 轮对抗审计复盘
`benchmarks/run_reproduction.py --verify-docs` 在每次提交时自动核对所有正文/表格数字与 `logs/results/*.json` 一致性、封禁表格 `~` 约数、校验全部源码路径真实存在并维护历史作废数字黑名单，保障 42 轮迭代后全仓库 100% 账实相符。下表完整记录了 10 轮对抗式第一性原理审计中主动捕获并根除的 10 项真实工程缺陷、回归与“假胜利”陷阱：

| # | 缺陷 / 陷阱类别 | 审计前错误表现（假胜利或隐蔽缺陷） | 第一性原理根因与修复 | 修复后真实结果 |
|---|---|---|---|---|
| 1 | 未分块 16K Attention | 16K Prefill `142.09 s` 掩盖 `4.8 ms` PCIe，测出假 `0 ms` 等待 | 重写片上 `gfx928` MMAC FlashAttn-2 (`0 Scratch`) | **`4.82 s`** (`29.5×`↓)，真负载重测 |
| 2 | BPE Stop-String 漏检 | 匹配 `[198,198]` 漏检单词元 `271`，多跑 40% 词元虚高吞吐 | 静态 `vocab_bytes` + 64 B UTF-8 滑动窗 | `7,563 → 4,671` tok (vs vLLM `4,725`) |
| 3 | 冷 Triton JIT 偏置 | Poisson SGLang 仅预热 `B=1` 致 `2.0` req/s `807.8 ms` 假 `4.01×` | 三引擎强制对称 16 请求混合预热 | `258.65 ms`（真实 `1.93×`↓） |
| 4 | Fig. 12 漏热 `M=544` | `Chunked-512` 冷搜优渗入计时，`max TPOT` 虚增至 `710.2 ms` | 100% 预热精确 `(M, n_dec, ns)` 形状 | `396.15 ms`（同步披露 `mean TPOT`） |
| 5 | `1P1D` 尾页截断 | Head-First 下按旧字节数 P2P 截断 `S%16!=0` 尾页 `kh>=1` | 按完整物理页 `ceil(S/16)` 对齐传输 | `S=37/250` 均 `8/8` HF 精确一致 |
| 6 | 0 抢占假阳性单测 | 水位门控拦截 `max_new<=128` 致 `preemptions=0` 仍报 PASS | 升至 `5×192` 并显式断言 `preemptions>0` | 真触发 `1` 次抢占 + `100%` 恢复 |
| 7 | `d_prefill_segs` 越界 | 多段 Prefill 额外发起 `hipMemcpyAsync` 违背 `1 H2D/step` | 并入 `PackedStepMeta` 随单表 `s_h2d` 传输 | 严格 `h2d_copies_per_step = 1` |
| 8 | `SB3` 与 `M=1` 回归 | 强推 `3 WG/CU` 溢 VGPR；无条件 FIFO 致 `C=1` 跌至 `35.9` | 锁定 `16 KB` `2 WG/CU` + `if constexpr (BM>1)` | Prefill `112.3 TFLOP/s`; `C=1` `38.3` |
| 9 | L2 共规划失步 | 未扣融合消去的 `act_gate_up` 与 0.6B `297 MiB` 词表副本 | 同步 `host_kernel_coplan` + 零拷贝词嵌入 | `0.6B` `1.12 GiB`; `8B` `32.0 MiB` 对齐 |
| 10 | 假增量编译 | `build_native=False` `0.03–0.09 s` 伪温编译耗时 | 真 SHA-256 核库缓存 + `g++` 重编链接 | 6/6 真原生温编 **`4.53–7.00 s`** |

---

## 6. 局限性与有效性威胁 (Limitations & Threats to Validity)

本着学术严谨原则，明确列出本复现工作的 5 项诚实局限：
1. **MoE `EP=2` 权重与路由构造**：因实验机器磁盘上未存储真实 `Qwen3-30B-A3B` 权重，MoE `EP=2` 使用了 12 块结构化随机 BF16 切片（`2.25 GiB/rank`）并按洗牌非相邻 Zipf 分布（偏度 `2.30–2.75×`）在层外预计算 dispatch/combine 索引表（层内真实执行 `router_logits_gemm` 与全 128 专家双端交换）。
2. **互连拓扑覆盖度**：当前仅具备双卡跨 Root PCIe Gen4 x16（`13.46 GB/s`）环境，未能复现原论文中 4 卡 SYS 与 900 GB/s NVLink4 拓扑的真机对比（仅在单测中验证了代价模型在 NVLink 硬件规约下自动退回 `NB=1`）。
3. **DTK `26.04` HIP 驱动地板与单次短窗抖动**：`hipGraphLaunch` 跨步驱动地板仍为 **`11.5–13.4 µs`**（高于 CUDA `1–3 µs`），且 `0.6B B=32` Rust 32 步短窗偶发单次 OS/事件抖动（`266.79 µs`，`B=1` 为 `12.42 µs`，`8B B=32` 为 `12.96 µs`）。
4. **独立进程下 DTK `libamdhip64.so` 内部 `operator new`**：尽管 Route-B 已将单卡 Dense 引擎的 `timelyrt_host_sched_allocs` 与 `vendor_blas_step_heap_allocs` 均降至 `0`，独立加载 `libtimely_engine.so` 时 DTK `libamdhip64.so` 流/图 API 内部仍存在 `49K–183K` 次分配，无法仅靠 C++20 用户态代码消除。
5. **`TP=2` 与 `Hybrid 27B` 尚未迁移 Route-B Packed-B 投影核**：`TP=2` 端到端冷唯一 `C=64` 当前走 `hipBLASLt` 路径（`633.6` vs SGLang `706.5 tok/s`, `0.897×`），将 Route-B v2 Packed-B 与融合 `GateUp+SiLU` 推广至多卡与混合架构属明确的高收益后续工程方向。

---

## 7. 结论 (Conclusion)

通过在海光 DCU `K500SM_AI` 上从零独立实现 TimelyRT 编译器框架并历经 42 轮迭代与 10 轮第一性原理严格审计，我们证明：**以显式逻辑时间（$t$）和逐轴状态格式为核心的推理引擎编译范式，在非 NVIDIA 异构加速器上不仅完全成立，更能以零 `libtorch`/零闭源框架依赖的纯独立内核与主机协同，在全部 `24/24` 个单卡核心指标上全面追平并反超海光原厂 `vLLM 0.18.1 (vllm_hcu)`（`1.003×–1.607×`）与 `SGLang 0.5.18`（`1.59×–2.42×`）**——同时在紧显存过载（`C=32/44/56` 全 `0` 抢占与吞吐/延迟双胜）、在线泊松（全三档双胜）、PCIe `TP=2` 自适应重叠（`1.301×`、`100%` Oracle）、对称 100 W `1P1D` 流式分离（`4.21×` 更低 p95 TPOT、`29.09×` 更低 max TPOT、非 16 整倍 `8/8` HF 精确对齐）以及前沿三态混合架构 `Qwen3.5-27B`（`2.67×` KV 容量、`2.87×` 更快热 TTFT、`32/32` 批解码精确对齐）上全面印证并拓展了原论文核心成果。同时，本文客观披露了 DTK `26.04` 闭源库分配边界、`gfx928` 三条微架构规律、完整 128 专家 MoE 机制反转与 HIP 驱动地板，为非 NVIDIA 异构大模型推理编译研究建立了公开、严谨、可机检的一手实证基线。

---

## 附录：核心源码与真机原始数据索引

- **编译器核心**：`src/timely/ast_parser.py`、`src/timelyrt/semantics/checker.py`、`src/timelyrt/passes/lower_l1_to_l2.py`、`src/timelyrt/passes/t_fusion.py`、`src/timelyrt/passes/cost_model.py`、`src/timelyrt/passes/host_kernel_coplan.py`、`src/timelyrt/backends/descriptor.py`、`src/timelyrt/driver.py`
- **多目标与专用后端**：`src/timelyrt/backends/emit_host_cpp.py`、`emit_host_rust.py`、`emit_host_python.py`、`emit_kernel_hip.py`、`emit_kernel_triton.py`、`emit_multi_dcu_cpp.py`、`emit_moe_cpp.py`、`emit_hybrid_cpp.py`、`src/timelyrt/runtime/timely_hip_rt.hpp`
- **真机 JSON 制品**：`logs/results/k500sm_calibration.json`、`table1_compiler_porting_effort.json`、`fig14a_checker_scaling.json`、`fig14b_multi_deploy_oracle.json`、`k500sm_parity_verification.json`、`single_dcu_timelyrt_suite.json`、`fig13c_tight_vram_3way.json`、`online_poisson_3way_summary.json`、`tp2_pcie_overlap_k500sm.json`、`fig12_colocated_tp2_vs_1p1d_sym100w.json`、`1p1d_streaming_k500sm.json`、`hybrid_27b_k500sm.json`、`hybrid_27b_vllm_baseline.json`、`hybrid_27b_sglang_baseline.json`、`moe_ep2_k500sm.json`、`reproduction_scorecard.json`
- **自动化验证命令**：`python3 scripts/run_tests.py tests/unit tests/checker tests/codegen`（`54/54 PASS`）与 `python3 benchmarks/run_reproduction.py --verify-docs`（`PASSED`）
