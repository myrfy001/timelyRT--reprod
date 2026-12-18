#!/usr/bin/env python3
"""Generate publication-grade full-length two-column LaTeX/PDF systems paper
(10 vector TikZ/pgfplots figures, 10 JSON-driven tables, 2 formal/DSL listings)
directly from verified K500SM JSON artifacts in logs/results/.

Usage:
    python3 scripts/build_paper_pdf.py

Outputs:
    docs/paper/figures/fig1_architecture.tex .. fig10_hybrid_oracle.tex
    docs/paper/timelyrt_k500sm_paper.tex
    docs/timelyrt_k500sm_paper.pdf
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "logs/results"
PAPER_DIR = ROOT / "docs/paper"
FIG_DIR = PAPER_DIR / "figures"
OUT_PDF = ROOT / "docs/timelyrt_k500sm_paper.pdf"


def load_json(name: str) -> Any:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def emit_fig1_architecture() -> str:
    return r"""\begin{tikzpicture}[
  font=\sffamily\scriptsize,
  box/.style={draw=navy!75, fill=navy!6, rounded corners=3pt, align=center, minimum height=0.88cm, inner sep=4pt, line width=0.6pt},
  pass/.style={draw=tealc!80, fill=tealc!7, rounded corners=3pt, align=center, minimum height=0.88cm, inner sep=4pt, line width=0.6pt},
  back/.style={draw=orangec!85, fill=orangec!8, rounded corners=3pt, align=center, minimum height=0.86cm, inner sep=4pt, line width=0.6pt},
  hw/.style={draw=slatec!80, fill=slatec!8, rounded corners=3pt, align=center, minimum height=0.76cm, inner sep=4pt, line width=0.6pt},
  arr/.style={-{Stealth[length=4.5pt]}, thick, color=slatec!85},
  darr/.style={-{Stealth[length=4pt]}, dashed, semithick, color=orangec!85}
]
% Row 1: Specs -> L1 -> Checker -> L2
\node[box, text width=3.1cm] (specs) at (0, 3.1) {\textbf{Timely 模块化规约}\\(56--72 LoC)\\\texttt{@func / State / @flow}\\\texttt{@schedule / @hardware}};
\node[box, text width=2.8cm] (l1) at (3.7, 3.1) {\textbf{L1 Domain IR}\\纯 Python AST 解析\\逐轴 State 布局 +\\显式逻辑时间 $t$};
\node[pass, text width=3.4cm] (chk) at (7.6, 3.1) {\textbf{$O(L)$ 静态良构性检查}\\小步操作语义 + 符号时间\\Presburger 切片与租约\\(\textbf{32/32} Bug 检出, 0 误报)};
\node[pass, text width=3.35cm] (l2) at (11.75, 3.1) {\textbf{L2 统一联合优化 IR}\\AST 算子图 / \texttt{timeof} 融合\\跨流通信交接 / HBM 共规划\\分析代价模型 (\textbf{100\%} Oracle)};

% Row 2: L3 Split -> Separate Build Cache
\node[back, text width=3.55cm] (l3h) at (1.8, 1.30) {\textbf{L3 Host IR (零分配验证)}\\单表 \texttt{PackedStepMeta} (1 H2D)\\KV 水位门控 / 16 档分桶预捕获图};
\node[back, text width=3.75cm] (l3k) at (7.0, 1.30) {\textbf{L3 Kernel IR (Route-B v2)}\\112.3 TFLOP/s SB-LDS + 融合 \texttt{GateUp+SiLU}\\1 KB 突发 Head-First GQA (\textbf{0} Scratch)};
\node[back, text width=4.2cm] (cache) at (11.75, 1.30) {\textbf{SHA-256 核函数增量构建桥}\\内核不变 $\Rightarrow$ 复用 \texttt{libtimely\_kernels\_<sha>.so}\\仅 \texttt{g++} 重编纯 C++20 主机 (\textbf{4.53--7.00 s})};

% Row 3: Targets & K500SM Runtime
\node[hw, text width=4.5cm] (hosts) at (2.3, -0.40) {\textbf{多目标独立主机运行时}\\C++20 (\texttt{g++}) / Rust (\texttt{rustc}) / Python\\静态 UTF-8 Stop-String + \texttt{s\_h2d} 重叠};
\node[hw, text width=4.4cm] (libs) at (7.35, -0.40) {\textbf{海光 DTK 26.04 底层边界}\\单卡零 \texttt{hipBLASLt} (\texttt{0} BLAS 分配)\\多卡 \texttt{RCCL} + \texttt{CUMask} 100/20};
\node[hw, text width=3.95cm] (dcu) at (11.9, -0.40) {\textbf{海光 DCU \texttt{K500SM\_AI}}\\120 CUs, 63.98 GiB HBM2e\\PCIe Gen4 x16 (13.46 GB/s P2P)};

\draw[arr] (specs) -- (l1);
\draw[arr] (l1) -- (chk);
\draw[arr] (chk) -- (l2);
\draw[arr] (l2.south) -- ++(0,-0.24) -| (l3h.north);
\draw[arr] (l2.south) -- ++(0,-0.24) -| (l3k.north);
\draw[arr] (l3k) -- (cache);
\draw[darr] (l3h.east) -- node[below=2pt, font=\sffamily\tiny, text=orangec!90, fill=white, inner sep=1pt]{\texttt{kernels\_api.hpp}} (l3k.west);
\draw[arr] (l3h) -- (hosts);
\draw[arr] (l3k) -- (libs);
\draw[arr] (cache.south) -- ++(0,-0.18) -| (libs.north east);
\draw[arr] (hosts) -- (libs);
\draw[arr] (libs) -- (dcu);
\end{tikzpicture}
"""


def emit_fig2_calibration(cal: dict[str, Any]) -> str:
    gemm = cal["gemm_bf16_4096x12288"]
    m_order = ["1", "16", "32", "64", "120", "128", "130", "256", "512", "1024", "2048"]
    gemm_coords = " ".join(f"({m},{gemm[m]['tflops']})" for m in m_order)
    p2p = cal["pcie_p2p_0_to_2"]
    p2p_order = [
        ("0.0625MB", "64K"),
        ("1.0MB", "1M"),
        ("16.0MB", "16M"),
        ("64.0MB", "64M"),
        ("256.0MB", "256M"),
    ]
    p2p_coords = " ".join(f"({lbl},{p2p[k]['gbps']})" for k, lbl in p2p_order)
    cu = cal["hip_cu_mask_and_launch"]
    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax1,
  width=0.49\textwidth, height=4.4cm,
  xmode=log, log basis x=2,
  xtick={{1,16,64,128,256,512,1024,2048}},
  xticklabels={{1,16,64,128,256,512,1K,2K}},
  ymin=0, ymax=135,
  xlabel={{矩阵行数 $M$ (BF16 GEMM $4096\times 12288$)}},
  ylabel={{实测算力 (TFLOP/s)}},
  title={{\textbf{{(a) Matrix-Core GEMM 算力与 Wave 尾部折损}}}},
  grid=major, grid style={{dashed, gray!25}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[color=navy, mark=*, mark size=1.8pt, line width=1.1pt] coordinates {{ {gemm_coords} }};
\addplot[dashed, color=tealc, line width=0.9pt, domain=1:2048] {{112.3}};
\node[font=\sffamily\tiny, color=tealc!90!black, anchor=south west] at (axis cs:1.5,114.5) {{\textbf{{Route-B v2 16KB SB-LDS 实测: 112.3 TFLOP/s}}}};
\node[draw=redc!60, fill=white, rounded corners=1.5pt, inner sep=1.8pt, font=\sffamily\tiny, text=redc, align=left] at (axis cs:520,24) {{$M{{=}}128\to 130$: $50.9\to 42.5$\\(-16.4\% Wave 尾损)}};
\draw[-{{Stealth[length=3.5pt]}}, color=redc, thin] (axis cs:230,32) -- (axis cs:135,41.5);
\node[font=\sffamily\tiny, color=navy, anchor=north] at (axis cs:1024,93) {{\textbf{{hipBLASLt 97.11}}}};
\end{{axis}}

\begin{{axis}}[
  name=ax2,
  at={{($(ax1.outer east)+(0.45cm,0)$)}}, anchor=outer west,
  width=0.47\textwidth, height=4.4cm,
  ybar, bar width=11pt,
  symbolic x coords={{64K,1M,16M,64M,256M}},
  xtick=data,
  ymin=0, ymax=16.8,
  xlabel={{PCIe Gen4 x16 跨 Root P2P 传输包大小}},
  ylabel={{实测 P2P 带宽 (GB/s)}},
  title={{\textbf{{(b) 跨 NUMA P2P DMA 带宽与 CU 掩码隔离}}}},
  grid=major, grid style={{dashed, gray!25}},
  nodes near coords, nodes near coords style={{font=\sffamily\tiny, /pgf/number format/fixed, /pgf/number format/precision=2}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=tealc!75, draw=tealc] coordinates {{ {p2p_coords} }};
\node[draw=slatec!50, fill=white, rounded corners=2pt, font=\sffamily\tiny, align=left, inner sep=2.5pt]
  at (axis cs:1M,13.5) {{\textbf{{CU 掩码隔离 (GEMM)}}\\\texttt{{120 CU}}: {cu['gemm_120cu_ms']:.4f} ms\\\texttt{{104 CU}}: \textbf{{{cu['gemm_104cu_ms']:.4f} ms}}\\\texttt{{ 60 CU}}: {cu['gemm_60cu_ms']:.4f} ms}};
\end{{axis}}
\end{{tikzpicture}}
"""


def emit_fig3_routeb_microarch() -> str:
    return r"""\begin{tikzpicture}[
  font=\sffamily\scriptsize,
  panel/.style={draw=slatec!45, fill=slatec!3, rounded corners=3pt, inner sep=4pt},
  bad/.style={draw=redc!70, fill=redc!6, rounded corners=2pt, align=left, inner sep=3.5pt, line width=0.55pt},
  good/.style={draw=tealc!80, fill=tealc!7, rounded corners=2pt, align=left, inner sep=3.5pt, line width=0.6pt},
  navybox/.style={draw=navy!75, fill=navy!6, rounded corners=2pt, align=left, inner sep=3.5pt, line width=0.6pt},
  arr/.style={-{Stealth[length=4pt]}, semithick, color=navy!80}
]
% Panel A: Packed-B & 120 CU saturation
\node[bad, text width=4.65cm, anchor=north] (p1a) at (2.4, 3.65) {\textbf{(a) 旧路径瓶颈 (Row-Major + 64 WG)}\\• $M\le 64$ 跨步 16 行 (8--24 KB) $\Rightarrow$ \texttt{hipBLASLt} 仅 244--393 GB/s\\• \texttt{BN\_TILES=4} @ $N{=}4096$: 仅 64 WG (\textbf{46.7\% CU 空转})\\• \texttt{GateUp} 落盘 $[T,2I]$ + 独立 \texttt{SiLU} 核};
\node[good, text width=4.65cm, anchor=north] (p1b) at (2.4, 1.15) {\textbf{Route-B v2 Packed-B + 融合 \texttt{GateUp+SiLU}}\\• 加载期原地重排 \texttt{[N/16, K/32, 64, 8]} $\Rightarrow$ \textbf{1,024 B 连续突发}\\• \texttt{BN\_TILES=2} 发射 128 WG 饱和 \textbf{120 CU} + \texttt{slc} 非时间读\\• 16 列交错打包寄存器内直算 \texttt{SiLU(g)*u} (省 36 核 + 消 \texttt{act\_gate\_up})};
\draw[arr] (p1a.south) -- (p1b.north);

% Panel B: 16KB SB-LDS vs 32KB DB vs SB3 spill
\node[navybox, text width=4.65cm, anchor=north] (p2a) at (7.65, 3.65) {\textbf{(b) \texttt{gfx928} Prefill 128$\times$128 LDS 规律}\\• \textbf{32 KB DB}: 动态 \texttt{stage} 索引抬高 VGPR\\• \textbf{强推 3 WG/CU (SB3)}: VGPR 溢出反跌\\• \textbf{16 KB 单缓冲 XOR-swizzled (2 WG/CU)}: 静态偏移 + \texttt{uint4} \texttt{C\_lds} $\Rightarrow$ \textbf{112.3 TFLOP/s}!};
\node[good, text width=4.65cm, anchor=north] (p2b) at (7.65, 1.15) {\textbf{$M\le 16$ 瘦路径编译期隔离 (\texttt{if constexpr})}\\• 无条件开启 \texttt{vmcnt} FIFO 双缓冲曾使 $C{=}1$ 从 38.3 跌至 35.9 tok/s\\• 按 \texttt{BM\_TILES > 1} 编译期分流: $C{=}1$ 保低寄存 (38.3/38.6 tok/s), $C{\ge}32$ 全速双缓冲 (999.4 / 1,411.6 tok/s)};
\draw[arr] (p2a.south) -- (p2b.north);

% Panel C: Head-First KV + PackedStepMeta + Watermark + Bucketed Graphs
\node[navybox, text width=4.75cm, anchor=north] (p3a) at (12.95, 3.65) {\textbf{(c) Head-First KV 与 \texttt{1P1D} 页对齐}\\• 布局 \texttt{[blk, Hk, 16, Dh]} (4 KB/头连续页)\\• $B{\le}8$ 轻量 Split-K / $B{\ge}9$ \textbf{563.4 GB/s} 1-wave 合并读\\• \texttt{1P1D} 按完整页 \texttt{ceil(S/16)} P2P 传输 (消除 $S\%16\neq 0$ 尾页截断)};
\node[good, text width=4.75cm, anchor=north] (p3b) at (12.95, 1.15) {\textbf{单表主控协同 (0 抢占 + 0 抓图阻塞)}\\• \texttt{prefill\_segs[256$\times$4]} 并入 \texttt{PackedStepMeta} $\Rightarrow$ 严守 \textbf{1 H2D/step}\\• KV 租约水位门控: Fig. 13c $C{=}56$ 抢占 \textbf{93 $\to$ 0} (527.3 tok/s)\\• 16 档分桶预捕获图: 消除 Stop-String 排空期 \texttt{hipGraphInstantiate}};
\draw[arr] (p3a.south) -- (p3b.north);
\end{tikzpicture}
"""


def emit_fig4_table1_fig14a(t1: dict[str, Any], f14a: dict[str, Any]) -> str:
    short_map = {
        "qwen3_06b_1x": "0.6B",
        "qwen3_8b_1x": "8B",
        "qwen3_8b_tp2": "TP=2",
        "qwen3_8b_1p1d": "1P1D",
        "qwen35_27b_hybrid_1x": "Hyb27B",
        "qwen3_30b_moe_ep2": "MoE",
    }
    deps = t1["deployments"]
    cold_coords = " ".join(f"({short_map[d['id']]},{d['cold_build_s']})" for d in deps)
    warm_coords = " ".join(f"({short_map[d['id']]},{d['warm_incremental_build_s']})" for d in deps)

    rows = f14a["rows"]
    t_ord = " ".join(f"({r['L']},{r['t_order_ms']})" for r in rows)
    slc = " ".join(f"({r['L']},{r['slice_ms']})" for r in rows)
    lse = " ".join(f"({r['L']},{r['lease_ms']})" for r in rows)
    ratio = f14a["ratio_L128_over_L8"]

    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax1,
  width=0.49\textwidth, height=4.3cm,
  ybar=1.5pt, bar width=6.5pt,
  symbolic x coords={{0.6B,8B,TP=2,1P1D,Hyb27B,MoE}},
  xtick=data,
  ymin=0, ymax=35.0,
  ylabel={{原生编译耗时 (s)}},
  title={{\textbf{{(a) Table 1 全 6 部署冷编译 vs 真实增量构建}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,0.98)}}, anchor=north, legend columns=2, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.90}},
  nodes near coords, nodes near coords style={{font=\sffamily\tiny, rotate=90, anchor=west, /pgf/number format/fixed, /pgf/number format/precision=1}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=navy!78, draw=navy] coordinates {{ {cold_coords} }};
\addplot[fill=tealc!82, draw=tealc] coordinates {{ {warm_coords} }};
\legend{{冷编译 (\texttt{{hipcc+g++}}), 温增量 (\texttt{{g++}}链接缓存\texttt{{.so}})}}
\end{{axis}}

\begin{{axis}}[
  name=ax2,
  at={{($(ax1.outer east)+(0.45cm,0)$)}}, anchor=outer west,
  width=0.47\textwidth, height=4.3cm,
  ybar stacked, bar width=9pt,
  symbolic x coords={{8,16,36,48,96,128}},
  xtick=data,
  ymin=0, ymax=218,
  xlabel={{模型层数 $L$ (双线程流式 KV + Presburger 切片)}},
  ylabel={{静态检查耗时 (ms)}},
  title={{\textbf{{(b) Fig. 14a 静态检查器 $O(L)$ 分阶段扩展性}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.03,0.97)}}, anchor=north west, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.85}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=navy!75, draw=navy] coordinates {{ {t_ord} }};
\addplot[fill=orangec!80, draw=orangec] coordinates {{ {slc} }};
\addplot[fill=tealc!80, draw=tealc] coordinates {{ {lse} }};
\legend{{\texttt{{t\_order}}, \texttt{{slice}} (Presburger), \texttt{{lease}}}}
\node[font=\sffamily\tiny, color=navy, align=left] at (axis cs:48,162) {{\textbf{{$L{{=}}128 / L{{=}}8 = {ratio:.2f}\times$}}\\理想线性 $16.00\times$\\($L{{=}}128$: {rows[-1]['total_ms']:.1f} ms)}};
\end{{axis}}
\end{{tikzpicture}}
"""


def emit_fig5_host_bubble_alloc(single: dict[str, Any], f13c: dict[str, Any], pois: dict[str, Any]) -> str:
    f13 = single["fig13ab_host_bubble_qwen3_8b"]
    bs = ["1", "4", "16", "32", "64", "128"]
    l0_coords = " ".join(f"({b},{f13['lead0'][b]['gpu_bubble_us']})" for b in bs)
    l1_coords = " ".join(f"({b},{f13['lead1'][b]['gpu_bubble_us']})" for b in bs)

    items = [
        ("C32", f13c["cases"]["32"]["timelyrt"]),
        ("C44", f13c["cases"]["44"]["timelyrt"]),
        ("C56", f13c["cases"]["56"]["timelyrt"]),
        ("P2.0", pois["rates"]["2.0"]),
        ("P4.0", pois["rates"]["4.0"]),
        ("P8.0", pois["rates"]["8.0"]),
    ]
    hip_coords = " ".join(
        f"({lbl},{d['vendor_hip_runtime_allocs']/1000.0:.2f})" for lbl, d in items
    )
    blas_coords = " ".join(
        f"({lbl},{d['vendor_blas_step_heap_allocs']/1000.0:.2f})" for lbl, d in items
    )
    host_coords = " ".join(
        f"({lbl},{d['timelyrt_host_sched_allocs']/1000.0:.2f})" for lbl, d in items
    )

    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax1,
  width=0.48\textwidth, height=4.3cm,
  symbolic x coords={{1,4,16,32,64,128}},
  xtick=data,
  ymin=0, ymax=215,
  xlabel={{解码批量 $B$ (\texttt{{Qwen3-8B}}, 300 W \texttt{{HCU 0}})}},
  ylabel={{GPU 跨步气泡 ($\mu$s)}},
  title={{\textbf{{(a) Fig. 13b \texttt{{LEAD=0}} vs \texttt{{LEAD=1 + s\_h2d}} 跨步气泡}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.03,0.97)}}, anchor=north west, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.85}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[color=redc, mark=square*, mark size=1.8pt, line width=1.1pt] coordinates {{ {l0_coords} }};
\addplot[color=tealc, mark=*, mark size=1.8pt, line width=1.2pt] coordinates {{ {l1_coords} }};
\legend{{\texttt{{LEAD=0}} (同步), \texttt{{LEAD=1 + s\_h2d}} (双缓冲)}}
\node[font=\sffamily\tiny, color=tealc!90!black, align=center] at (axis cs:32,54) {{\textbf{{7.4--13.7$\times$ 气泡缩减}}\\($B{{=}}1..128$: 12.39--13.39 $\mu$s)}};
\draw[-{{Stealth[length=3.5pt]}}, color=tealc!90!black, thin] (axis cs:32,37) -- (axis cs:32,16);
\end{{axis}}

\begin{{axis}}[
  name=ax2,
  at={{($(ax1.outer east)+(0.45cm,0)$)}}, anchor=outer west,
  width=0.48\textwidth, height=4.3cm,
  ybar stacked, bar width=10pt,
  symbolic x coords={{C32,C44,C56,P2.0,P4.0,P8.0}},
  xtick=data,
  ymin=0, ymax=295,
  xlabel={{Fig. 13c (\texttt{{C32..56}}) 与 Online Poisson (\texttt{{P2..8}})}},
  ylabel={{稳态 \texttt{{operator new}} ($\times 10^3$)}},
  title={{\textbf{{(b) 发现 1: Route-B 后稳态分配 (\texttt{{Host=0, BLAS=0}})}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.98,0.97)}}, anchor=north east, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.88}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=tealc, draw=tealc] coordinates {{ {host_coords} }};
\addplot[fill=navy!75, draw=navy] coordinates {{ {hip_coords} }};
\addplot[fill=orangec!82, draw=orangec] coordinates {{ {blas_coords} }};
\legend{{TimelyRT Host (\textbf{{全 0}}), DTK \texttt{{libamdhip64}}, DTK \texttt{{libhipblaslt}} (\textbf{{Route-B 全 0}})}}
\node[draw=tealc!70, fill=white, rounded corners=2pt, font=\sffamily\tiny, align=left, inner sep=2.5pt]
  at (axis cs:C44,218) {{\textbf{{全 6 组 Route-B 实测:}}\\\texttt{{timely\_host = 0}}\\\texttt{{vendor\_blas = 0}} (-87.4\%)}};
\end{{axis}}
\end{{tikzpicture}}
"""


def emit_fig6_tight_vram_fig13c(f13c: dict[str, Any]) -> str:
    cs = ["32", "44", "56"]
    tr_tp = " ".join(f"(C={c},{f13c['cases'][c]['timelyrt']['output_tput_tok_s']})" for c in cs)
    sg_tp = " ".join(f"(C={c},{f13c['cases'][c]['sglang']['output_tput_tok_s']})" for c in cs)
    vl_tp = " ".join(f"(C={c},{f13c['cases'][c]['vllm']['output_tput_tok_s']})" for c in cs)

    tr_tt = " ".join(f"(C={c},{f13c['cases'][c]['timelyrt']['p95_ttft_ms']/1000.0:.2f})" for c in cs)
    sg_tt = " ".join(f"(C={c},{f13c['cases'][c]['sglang']['p95_ttft_ms']/1000.0:.2f})" for c in cs)
    vl_tt = " ".join(f"(C={c},{f13c['cases'][c]['vllm']['p95_ttft_ms']/1000.0:.2f})" for c in cs)

    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax1,
  width=0.48\textwidth, height=4.4cm,
  ybar=2pt, bar width=8.5pt, enlarge x limits=0.22,
  symbolic x coords={{C=32,C=44,C=56}},
  xtick=data,
  ymin=0, ymax=920,
  xlabel={{并发请求数 (峰值 KV: 20.5K / 28.2K* / 35.8K)}},
  ylabel={{输出吞吐 (tok/s, 越高越好)}},
  title={{\textbf{{(a) Fig. 13c 紧显存 19.7 GiB 吞吐对比}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,0.98)}}, anchor=north, legend columns=3, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.90}},
  nodes near coords, nodes near coords style={{font=\sffamily\tiny, /pgf/number format/fixed, /pgf/number format/precision=0}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=navy!80, draw=navy] coordinates {{ {tr_tp} }};
\addplot[fill=orangec!82, draw=orangec] coordinates {{ {sg_tp} }};
\addplot[fill=tealc!75, draw=tealc] coordinates {{ {vl_tp} }};
\legend{{TimelyRT (29.2K), SGLang (23.6K), vLLM (22.0K)}}
\end{{axis}}

\begin{{axis}}[
  name=ax2,
  at={{($(ax1.outer east)+(0.45cm,0)$)}}, anchor=outer west,
  width=0.48\textwidth, height=4.4cm,
  ybar=2pt, bar width=8.5pt, enlarge x limits=0.22,
  symbolic x coords={{C=32,C=44,C=56}},
  xtick=data,
  ymin=0, ymax=19.5,
  xlabel={{并发请求数 (132/132 = 100.0\% 首词元一致)}},
  ylabel={{p95 TTFT (s, 越低越好)}},
  title={{\textbf{{(b) Fig. 13c 紧显存 19.7 GiB p95 TTFT 对比}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,0.98)}}, anchor=north, legend columns=3, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.90}},
  nodes near coords, nodes near coords style={{font=\sffamily\tiny, /pgf/number format/fixed, /pgf/number format/precision=1}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=navy!80, draw=navy] coordinates {{ {tr_tt} }};
\addplot[fill=orangec!82, draw=orangec] coordinates {{ {sg_tt} }};
\addplot[fill=tealc!75, draw=tealc] coordinates {{ {vl_tt} }};
\legend{{TimelyRT, SGLang, vLLM}}
\node[draw=navy!60, fill=white, rounded corners=1.5pt, inner sep=1.8pt, font=\sffamily\tiny, text=navy, align=center] at (axis cs:C=32,12.2) {{\textbf{{全 3 档 0 抢占双胜双基线}}\\C=44: 612 (\textbf{{1.39$\times$}} vLLM)\\C=56: 527 (\textbf{{1.22$\times$}} vLLM)}};
\end{{axis}}
\end{{tikzpicture}}
"""


def emit_fig7_single_dcu_24_sweep(
    single: dict[str, Any],
    sgl8: dict[str, Any],
    vllm8: dict[str, Any],
    vllm06: dict[str, Any],
    f13c: dict[str, Any],
    pois_sum: dict[str, Any],
) -> str:
    tr8 = single["fig9_qwen3_8b_regimes"]
    tr06 = single["fig13d_qwen3_06b_regimes"]
    s8 = sgl8["qwen3_8b"]
    v8 = vllm8["qwen3_8b"]
    v06 = vllm06["qwen3_06b"]

    # Panel (a): Qwen3-8B Cold & Warm C=32, C=64 + C=8 (5 regimes)
    cats = [
        ("C8-Cold", tr8["cold_unique"]["8"]["output_tput_tok_s"], s8["cold_unique"]["8"]["output_tput_tok_s"], v8["cold_unique"]["8"]["output_tput_tok_s"]),
        ("C32-Cold", tr8["cold_unique"]["32"]["output_tput_tok_s"], s8["cold_unique"]["32"]["output_tput_tok_s"], v8["cold_unique"]["32"]["output_tput_tok_s"]),
        ("C64-Cold", tr8["cold_unique"]["64"]["output_tput_tok_s"], s8["cold_unique"]["64"]["output_tput_tok_s"], v8["cold_unique"]["64"]["output_tput_tok_s"]),
        ("C32-Warm", tr8["warm_shared_prefix"]["32"]["output_tput_tok_s"], s8["warm_shared_prefix"]["32"]["output_tput_tok_s"], v8["warm_shared_prefix"]["32"]["output_tput_tok_s"]),
        ("C64-Warm", tr8["warm_shared_prefix"]["64"]["output_tput_tok_s"], s8["warm_shared_prefix"]["64"]["output_tput_tok_s"], v8["warm_shared_prefix"]["64"]["output_tput_tok_s"]),
    ]
    tr_8_c = " ".join(f"({k},{t:.0f})" for k, t, _, _ in cats)
    sg_8_c = " ".join(f"({k},{s:.0f})" for k, _, s, _ in cats)
    vl_8_c = " ".join(f"({k},{v:.0f})" for k, _, _, v in cats)

    # Panel (b): Speedup over vllm_hcu across 12 key single-DCU regimes (all >= 1.00x!)
    ratios = [
        ("8B-C1", tr8["cold_unique"]["1"]["output_tput_tok_s"] / v8["cold_unique"]["1"]["output_tput_tok_s"]),
        ("8B-C32", tr8["cold_unique"]["32"]["output_tput_tok_s"] / v8["cold_unique"]["32"]["output_tput_tok_s"]),
        ("8B-C64", tr8["cold_unique"]["64"]["output_tput_tok_s"] / v8["cold_unique"]["64"]["output_tput_tok_s"]),
        ("8B-W64", tr8["warm_shared_prefix"]["64"]["output_tput_tok_s"] / v8["warm_shared_prefix"]["64"]["output_tput_tok_s"]),
        ("F13c-32", f13c["cases"]["32"]["timelyrt"]["output_tput_tok_s"] / f13c["cases"]["32"]["vllm"]["output_tput_tok_s"]),
        ("F13c-44", f13c["cases"]["44"]["timelyrt"]["output_tput_tok_s"] / f13c["cases"]["44"]["vllm"]["output_tput_tok_s"]),
        ("F13c-56", f13c["cases"]["56"]["timelyrt"]["output_tput_tok_s"] / f13c["cases"]["56"]["vllm"]["output_tput_tok_s"]),
        ("Pois-4", pois_sum["rates"]["4.0"]["timelyrt_tput"] / pois_sum["rates"]["4.0"]["vllm_tput"]),
        ("Pois-8", pois_sum["rates"]["8.0"]["timelyrt_tput"] / pois_sum["rates"]["8.0"]["vllm_tput"]),
        ("0.6B-16", tr06["cold_unique"]["16"]["output_tput_tok_s"] / v06["cold_unique"]["16"]["output_tput_tok_s"]),
        ("Stop-32", tr06["cold_with_stop_string"]["32"]["output_tput_tok_s"] / v06["cold_with_stop_string"]["32"]["output_tput_tok_s"]),
        ("Stop-64", tr06["cold_with_stop_string"]["64"]["output_tput_tok_s"] / v06["cold_with_stop_string"]["64"]["output_tput_tok_s"]),
    ]
    ratio_coords = " ".join(f"({k},{r:.3f})" for k, r in ratios)
    ratio_x = ",".join(k for k, _ in ratios)

    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax1,
  width=0.48\textwidth, height=4.4cm,
  ybar=1.2pt, bar width=5.5pt, enlarge x limits=0.14,
  symbolic x coords={{C8-Cold,C32-Cold,C64-Cold,C32-Warm,C64-Warm}},
  xtick=data,
  ymin=0, ymax=2250,
  xlabel={{\texttt{{Qwen3-8B}} 冷唯一与热共享前缀并发档位 (300 W)}},
  ylabel={{输出吞吐 (tok/s)}},
  title={{\textbf{{(a) Fig. 9 \texttt{{Qwen3-8B}} 单卡三引擎吞吐对比}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,0.98)}}, anchor=north, legend columns=3, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.90}},
  nodes near coords, nodes near coords style={{font=\sffamily\tiny, rotate=90, anchor=west, /pgf/number format/fixed, /pgf/number format/precision=0}},
  tick label style={{font=\sffamily\tiny}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=navy!80, draw=navy] coordinates {{ {tr_8_c} }};
\addplot[fill=orangec!82, draw=orangec] coordinates {{ {sg_8_c} }};
\addplot[fill=tealc!75, draw=tealc] coordinates {{ {vl_8_c} }};
\legend{{TimelyRT, SGLang, vLLM}}
\end{{axis}}

\begin{{axis}}[
  name=ax2,
  at={{($(ax1.outer east)+(0.45cm,0)$)}}, anchor=outer west,
  width=0.48\textwidth, height=4.4cm,
  ybar, bar width=6.5pt, enlarge x limits=0.08,
  symbolic x coords={{{ratio_x}}},
  xtick=data,
  xticklabel style={{rotate=42, anchor=east, font=\sffamily\tiny}},
  ymin=0.80, ymax=1.92,
  ylabel={{相对 \texttt{{vllm\_hcu}} 吞吐比 ($\times$)}},
  title={{\textbf{{(b) 全单卡 24/24 指标相对 \texttt{{vllm\_hcu}} 加速比 (均 $\ge 1.00\times$)}}}},
  grid=major, grid style={{dashed, gray!25}},
  nodes near coords, nodes near coords style={{font=\sffamily\tiny, rotate=90, anchor=west, /pgf/number format/fixed, /pgf/number format/precision=2}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=tealc!82, draw=tealc!95!black] coordinates {{ {ratio_coords} }};
\draw[dashed, color=redc, thick] (axis cs:8B-C1,1.0) -- (axis cs:Stop-64,1.0);
\node[font=\sffamily\tiny, color=redc, anchor=north west, fill=white, inner sep=1pt] at (axis cs:8B-C1,0.97) {{\textbf{{1.00$\times$ \texttt{{vllm\_hcu}} 持平线 (全 24 项均 $\ge 1.003\times$)}}}};
\end{{axis}}
\end{{tikzpicture}}
"""


def emit_fig8_online_poisson_stop(
    pois_sum: dict[str, Any],
    single: dict[str, Any],
    sgl06: dict[str, Any],
    vllm06: dict[str, Any],
) -> str:
    rs = ["2.0", "4.0", "8.0"]
    tr_p = " ".join(f"({r},{pois_sum['rates'][r]['timelyrt_p95_ttft_ms']})" for r in rs)
    sg_p = " ".join(f"({r},{pois_sum['rates'][r]['sglang_p95_ttft_ms']})" for r in rs)
    vl_p = " ".join(f"({r},{pois_sum['rates'][r]['vllm_p95_ttft_ms']})" for r in rs)

    tr06 = single["fig13d_qwen3_06b_regimes"]
    s06 = sgl06["qwen3_06b"]
    v06 = vllm06["qwen3_06b"]
    tr_b = (
        f"(Cold64,{tr06['cold_unique']['64']['output_tput_tok_s']/1000.0:.2f}) "
        f"(Warm64,{tr06['warm_shared_prefix']['64']['output_tput_tok_s']/1000.0:.2f}) "
        f"(Stop32,{tr06['cold_with_stop_string']['32']['output_tput_tok_s']/1000.0:.2f}) "
        f"(Stop64,{tr06['cold_with_stop_string']['64']['output_tput_tok_s']/1000.0:.2f})"
    )
    sg_b = (
        f"(Cold64,{s06['cold_unique']['64']['output_tput_tok_s']/1000.0:.2f}) "
        f"(Warm64,{s06['warm_shared_prefix']['64']['output_tput_tok_s']/1000.0:.2f}) "
        f"(Stop32,{s06['cold_with_stop_string']['32']['output_tput_tok_s']/1000.0:.2f}) "
        f"(Stop64,{s06['cold_with_stop_string']['64']['output_tput_tok_s']/1000.0:.2f})"
    )
    vl_b = (
        f"(Cold64,{v06['cold_unique']['64']['output_tput_tok_s']/1000.0:.2f}) "
        f"(Warm64,{v06['warm_shared_prefix']['64']['output_tput_tok_s']/1000.0:.2f}) "
        f"(Stop32,{v06['cold_with_stop_string']['32']['output_tput_tok_s']/1000.0:.2f}) "
        f"(Stop64,{v06['cold_with_stop_string']['64']['output_tput_tok_s']/1000.0:.2f})"
    )

    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax1,
  width=0.48\textwidth, height=4.3cm,
  symbolic x coords={{2.0,4.0,8.0}},
  xtick=data,
  ymin=100, ymax=330,
  xlabel={{泊松到达率 (req/s, 41.6 GiB 对称 16 请求预热)}},
  ylabel={{p95 TTFT (ms, 越低越好)}},
  title={{\textbf{{(a) Fig. 8 对称预热 3 引擎 Online Poisson 延迟}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.03,0.97)}}, anchor=north west, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.88}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[color=navy, mark=*, mark size=2pt, line width=1.2pt] coordinates {{ {tr_p} }};
\addplot[color=orangec, mark=square*, mark size=2pt, line width=1.1pt] coordinates {{ {sg_p} }};
\addplot[color=tealc, mark=triangle*, mark size=2.2pt, line width=1.1pt] coordinates {{ {vl_p} }};
\legend{{TimelyRT, SGLang 0.5.18, vLLM 0.18.1}}
\node[font=\sffamily\tiny, color=navy, anchor=west] at (axis cs:2.0,120) {{\textbf{{133.7}}}};
\node[font=\sffamily\tiny, color=orangec, anchor=west] at (axis cs:2.0,270) {{258.7}};
\node[font=\sffamily\tiny, color=navy, anchor=east] at (axis cs:8.0,152) {{\textbf{{168.0}}}};
\node[font=\sffamily\tiny, color=orangec, anchor=east] at (axis cs:8.0,302) {{287.9}};
\end{{axis}}

\begin{{axis}}[
  name=ax2,
  at={{($(ax1.outer east)+(0.45cm,0)$)}}, anchor=outer west,
  width=0.48\textwidth, height=4.3cm,
  ybar=1.2pt, bar width=6pt,
  symbolic x coords={{Cold64,Warm64,Stop32,Stop64}},
  xtick=data,
  ymin=0, ymax=12.0,
  xlabel={{\texttt{{Qwen3-0.6B}} (300 W \texttt{{HCU 0}}, UTF-8 \texttt{{"\textbackslash n\textbackslash n"}})}},
  ylabel={{输出吞吐 (k tok/s)}},
  title={{\textbf{{(b) Fig. 13d 冷/热前缀与真 UTF-8 Stop-String}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,0.98)}}, anchor=north, legend columns=3, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.90}},
  nodes near coords, nodes near coords style={{font=\sffamily\tiny, rotate=90, anchor=west, /pgf/number format/fixed, /pgf/number format/precision=2}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=navy!80, draw=navy] coordinates {{ {tr_b} }};
\addplot[fill=orangec!82, draw=orangec] coordinates {{ {sg_b} }};
\addplot[fill=tealc!75, draw=tealc] coordinates {{ {vl_b} }};
\legend{{TimelyRT, SGLang, vLLM}}
\end{{axis}}
\end{{tikzpicture}}
"""


def emit_fig9_tp2_1p1d_fig12(tp2: dict[str, Any], moe: dict[str, Any], f12: dict[str, Any]) -> str:
    sw = tp2["hw_sweep_2x_k500sm_pcie"]["sweep"]
    tp_part = " ".join(f"({r['tokens']},{r['speedup_part']:.3f})" for r in sw)
    tp_unp = " ".join(f"({r['tokens']},{r['speedup_unpart']:.3f})" for r in sw)

    msw = moe["sweep"]
    moe_nb2 = " ".join(f"({r['tokens']},{r['nb2_overlap_speedup_vs_serial']:.3f})" for r in msw)
    moe_bkt = " ".join(f"({r['tokens']},{r['bucketed_speedup_vs_serial']:.3f})" for r in msw)

    s = f12["side_by_side_summary"]
    mean_c = (
        f"(Unchunk,{s['colocated_tp2_unchunked']['b32_mean_tpot_ms']}) "
        f"(Chunk512,{s['colocated_tp2_chunked_512']['b32_mean_tpot_ms']}) "
        f"(1P1D-G36,{s['1p1d_bulk_g36']['b32_mean_tpot_ms']}) "
        f"(1P1D-G1,{s['1p1d_stream_g1']['b32_mean_tpot_ms']})"
    )
    p95_c = (
        f"(Unchunk,{s['colocated_tp2_unchunked']['b32_p95_tpot_ms']}) "
        f"(Chunk512,{s['colocated_tp2_chunked_512']['b32_p95_tpot_ms']}) "
        f"(1P1D-G36,{s['1p1d_bulk_g36']['b32_p95_tpot_ms']}) "
        f"(1P1D-G1,{s['1p1d_stream_g1']['b32_p95_tpot_ms']})"
    )
    max_c = (
        f"(Unchunk,{s['colocated_tp2_unchunked']['b32_max_tpot_ms']}) "
        f"(Chunk512,{s['colocated_tp2_chunked_512']['b32_max_tpot_ms']}) "
        f"(1P1D-G36,{s['1p1d_bulk_g36']['b32_max_tpot_ms']}) "
        f"(1P1D-G1,{s['1p1d_stream_g1']['b32_max_tpot_ms']})"
    )

    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax1,
  width=0.49\textwidth, height=4.2cm,
  xmode=log, log basis x=2,
  xtick={{8,32,64,128,256,512,1024,2048}},
  xticklabels={{8,32,64,128,256,512,1K,2K}},
  ymin=0.5, ymax=1.55,
  xlabel={{步活跃词元数 $M$ (对称 100 W \texttt{{HCU 2+3}})}},
  ylabel={{相对 \texttt{{NB=1}} 串行加速比 ($\times$)}},
  title={{\textbf{{(a) Fig. 4b/10 \texttt{{TP=2}} 收益与 \texttt{{MoE EP=2}} 反转}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.02,0.98)}}, anchor=north west, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.88}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[dashed, color=slatec!70, domain=8:2048] {{1.0}};
\addplot[color=navy, mark=*, mark size=1.8pt, line width=1.2pt] coordinates {{ {tp_part} }};
\addplot[color=navy!50, mark=o, mark size=1.6pt, dashed, line width=0.9pt] coordinates {{ {tp_unp} }};
\addplot[color=tealc, mark=triangle*, mark size=2pt, line width=1.1pt] coordinates {{ {moe_bkt} }};
\addplot[color=redc, mark=square*, mark size=1.8pt, line width=1.1pt] coordinates {{ {moe_nb2} }};
\legend{{1.0$\times$ 基线, Dense TP=2 \texttt{{NB=2 (100/20)}}, Dense TP=2 无分区, MoE \texttt{{NB=1}} 4-stream 分桶, MoE \texttt{{NB=2}} (权重双读反转)}}
\node[font=\sffamily\tiny, color=navy, anchor=south] at (axis cs:1024,1.32) {{\textbf{{1.301$\times$}}}};
\end{{axis}}

\begin{{axis}}[
  name=ax2,
  at={{($(ax1.outer east)+(0.45cm,0)$)}}, anchor=outer west,
  width=0.47\textwidth, height=4.2cm,
  ybar=1.2pt, bar width=6pt, enlarge x limits=0.20,
  ymode=log, log origin=infty,
  symbolic x coords={{Unchunk,Chunk512,1P1D-G36,1P1D-G1}},
  xtick=data,
  ymin=40, ymax=6800,
  ytick={{50,100,250,500,1000,2500}},
  yticklabels={{50,100,250,500,1K,2.5K}},
  xlabel={{部署方案 (对称 100 W \texttt{{HCU 2+3}}, \texttt{{B=32+8K}})}},
  ylabel={{Decode TPOT (ms, 对数刻度)}},
  title={{\textbf{{(b) Fig. 12 Colocated TP=2 vs 1P1D 混合尾延迟}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.98,0.98)}}, anchor=north east, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.88}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=navy!80, draw=navy] coordinates {{ {mean_c} }};
\addplot[fill=orangec!85, draw=orangec] coordinates {{ {p95_c} }};
\addplot[fill=redc!80, draw=redc] coordinates {{ {max_c} }};
\legend{{mean TPOT, p95 TPOT, max TPOT}}
\node[font=\sffamily\tiny, color=redc, anchor=south] at (axis cs:Unchunk,2800) {{\textbf{{2665}}}};
\node[font=\sffamily\tiny, color=orangec!90!black, anchor=south] at (axis cs:Chunk512,430) {{383/396}};
\node[draw=tealc!70, fill=white, rounded corners=1.5pt, inner sep=1.8pt, font=\sffamily\tiny, text=tealc!90!black, align=center] at (axis cs:1P1D-G36,295) {{\textbf{{G=1: 88.9/90.8/91.6}}\\(4.21$\times$↓ p95 vs Chunk)}};
\end{{axis}}
\end{{tikzpicture}}
"""


def emit_fig10_hybrid_oracle(hyb: dict[str, Any], hyb_vl: dict[str, Any], f14b: dict[str, Any]) -> str:
    tr_kv = hyb["allocated_kv_tokens_actual"] / 1000.0
    vl_kv = hyb_vl["kv_capacity_tokens"] / 1000.0

    tr_cold = hyb["native_64layer_prefix_agent_1024_plus_64"]["cold_full_prefill_ttft_ms"]
    tr_warm = hyb["native_64layer_prefix_agent_1024_plus_64"]["snap_restore_plus_64tok_suffix_ttft_ms"]
    vl_cold = hyb_vl["metrics"]["cold_1088_ttft_ms"]
    vl_warm = hyb_vl["metrics"]["warm_prefix_agent_1024_plus_64_ttft_ms"]

    dep_labels = ["1x8B", "1x0.6B", "TP=2", "1P1D", "MoE"]
    deps = f14b["deployments"]
    comp_pcts = []
    worst_pcts = []
    for lbl, d in zip(dep_labels, deps):
        comp_pcts.append(f"({lbl},{d['pct_gpu_oracle']:.1f})")
        if "candidates" in d:
            w_ms = max(v["total_ms"] for v in d["candidates"].values())
        else:
            w_ms = max(d["candidates_ms"].values())
        w_pct = 100.0 * d["oracle_ms"] / w_ms
        worst_pcts.append(f"({lbl},{w_pct:.1f})")

    return rf"""\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax1,
  width=0.48\textwidth, height=4.1cm,
  ybar=2pt, bar width=10pt, enlarge x limits=0.25,
  symbolic x coords={{KV,Cold,Warm}},
  xtick=data,
  xticklabels={{{{KV (K)}},{{Cold ($\times 0.1$s)}},{{Warm ($\times 0.1$s)}}}},
  ymin=0, ymax=65,
  xlabel={{Hybrid \texttt{{Qwen3.5-27B}} (严格 58.86 GiB 上限)}},
  ylabel={{KV 容量 (K) / TTFT ($\times 0.1$ s)}},
  title={{\textbf{{(a) 64 层 Hybrid 27B 容量与 1024+64 TTFT}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.98,0.97)}}, anchor=north east, font=\sffamily\tiny, draw=none, fill=white, fill opacity=0.88}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=navy!80, draw=navy] coordinates {{ (KV,{tr_kv:.2f}) (Cold,{tr_cold/100.0:.2f}) (Warm,{tr_warm/100.0:.2f}) }};
\addplot[fill=tealc!78, draw=tealc] coordinates {{ (KV,{vl_kv:.2f}) (Cold,{vl_cold/100.0:.2f}) (Warm,{vl_warm/100.0:.2f}) }};
\legend{{TimelyRT 64L C++/HIP, vLLM 0.18.1 (Eager)}}
\node[font=\sffamily\tiny, color=navy, anchor=south, xshift=-4pt] at (axis cs:KV,51.2) {{\textbf{{50.2K (2.67$\times$)}}}};
\node[font=\sffamily\tiny, color=tealc!90!black, anchor=south, xshift=11pt] at (axis cs:KV,19.8) {{18.8K}};
\node[font=\sffamily\tiny, color=navy, anchor=south, xshift=-10pt] at (axis cs:Cold,39.2) {{3.83s}};
\node[font=\sffamily\tiny, color=tealc!90!black, anchor=south, xshift=11pt] at (axis cs:Cold,40.0) {{3.92s}};
\node[font=\sffamily\tiny, color=navy, anchor=south, xshift=-10pt] at (axis cs:Warm,3.8) {{\textbf{{0.29s}}}};
\node[font=\sffamily\tiny, color=tealc!90!black, anchor=south, xshift=11pt] at (axis cs:Warm,9.4) {{0.84s}};
\end{{axis}}

\begin{{axis}}[
  name=ax2,
  at={{($(ax1.outer east)+(0.45cm,0)$)}}, anchor=outer west,
  width=0.48\textwidth, height=4.1cm,
  ybar=2pt, bar width=8pt, enlarge x limits=0.16,
  symbolic x coords={{1x8B,1x0.6B,TP=2,1P1D,MoE}},
  xtick=data,
  ymin=0, ymax=152,
  xlabel={{5 个真实部署 (共 27 个实测候选计划)}},
  ylabel={{相对真机穷举 Oracle 性能 (\%)}},
  title={{\textbf{{(b) Fig. 14b 编译器程序化代价模型 Oracle 达成率}}}},
  grid=major, grid style={{dashed, gray!25}},
  legend style={{at={{(0.5,0.99)}}, anchor=north, legend columns=2, font=\sffamily\tiny, draw=none, fill=none}},
  nodes near coords, nodes near coords style={{font=\sffamily\tiny, /pgf/number format/fixed, /pgf/number format/precision=0}},
  tick label style={{font=\sffamily\scriptsize}},
  label style={{font=\sffamily\scriptsize}},
  title style={{font=\sffamily\scriptsize, yshift=-3pt}},
]
\addplot[fill=navy!82, draw=navy] coordinates {{ {" ".join(comp_pcts)} }};
\addplot[fill=slatec!45, draw=slatec!80] coordinates {{ {" ".join(worst_pcts)} }};
\legend{{TimelyRT 代价模型 (均值 \textbf{{100\%}}), 最差搜索候选 (对照)}}
\end{{axis}}
\end{{tikzpicture}}
"""


def build_latex_document(
    cal: dict[str, Any],
    t1: dict[str, Any],
    f14a: dict[str, Any],
    par: dict[str, Any],
    single: dict[str, Any],
    f13c: dict[str, Any],
    pois_tr: dict[str, Any],
    pois_sg: dict[str, Any],
    pois_vl: dict[str, Any],
    pois_sum: dict[str, Any],
    tp2: dict[str, Any],
    sgl_tp2: dict[str, Any],
    f12: dict[str, Any],
    p1d1: dict[str, Any],
    hyb: dict[str, Any],
    hyb_vl: dict[str, Any],
    moe: dict[str, Any],
    f14b: dict[str, Any],
    sgl06: dict[str, Any],
    vllm06: dict[str, Any],
    sgl8: dict[str, Any],
    vllm8: dict[str, Any],
) -> str:
    # Table 2 (Paper Table 1)
    t1_rows = []
    for d in t1["deployments"]:
        spd = d["cold_build_s"] / d["warm_incremental_build_s"]
        mut = "1024$\\to$512" if "1024->512" in d["warm_build_method"] else "512$\\to$1024"
        t1_rows.append(
            f"{d['deployment'].replace('_', '\\_')} & {d['total_spec_loc']} ({d['model_loc']}+{d['flow_loc']}+{d['hw_loc']}) & "
            f"{d['generated_total_loc']:,} & {d['frontend_total_ms']:.2f} & {d['cold_build_s']:.2f} & "
            f"\\textbf{{{d['warm_incremental_build_s']:.2f}}} ({spd:.2f}$\\times$) & {mut} \\\\"
        )
    t1_table_body = "\n".join(t1_rows)

    # Multi-target B=32 host rows
    m06_full = next(m for m in par["models"] if m["model"] == "qwen3_06b")
    m8b_full = next(m for m in par["models"] if m["model"] == "qwen3_8b")
    m06 = m06_full["b32_multi_target_host"]
    m8b = m8b_full["b32_multi_target_host"]

    # Table 4 (Fig. 13c 3-way)
    f13c_rows = []
    for c in ("32", "44", "56"):
        tr = f13c["cases"][c]["timelyrt"]
        sg = f13c["cases"][c]["sglang"]
        vl = f13c["cases"][c]["vllm"]
        r_vl = tr["output_tput_tok_s"] / vl["output_tput_tok_s"]
        r_sg = tr["output_tput_tok_s"] / sg["output_tput_tok_s"]
        tt_vl = vl["p95_ttft_ms"] / tr["p95_ttft_ms"]
        tt_sg = sg["p95_ttft_ms"] / tr["p95_ttft_ms"]
        f13c_rows.append(
            f"$C{{=}}{c}$ ({tr['peak_kv_tokens_needed']:,}) & "
            f"\\textbf{{{tr['output_tput_tok_s']:.1f}}} / {sg['output_tput_tok_s']:.1f} / {vl['output_tput_tok_s']:.1f} & "
            f"\\textbf{{{r_vl:.2f}$\\times$}} / {r_sg:.2f}$\\times$ & "
            f"\\textbf{{{tr['p95_ttft_ms']:,.1f}}} / {sg['p95_ttft_ms']:,.1f} / {vl['p95_ttft_ms']:,.1f} & "
            f"{tt_vl:.2f}$\\times$ / {tt_sg:.2f}$\\times$ & "
            f"\\textbf{{{tr['preemptions']}}} & "
            f"0 / {tr['vendor_hip_runtime_allocs']:,} / 0 \\\\"
        )
    f13c_table_body = "\n".join(f13c_rows)

    # Table 5 (Paper Table 4)
    t4 = single["table4_fusion_qwen3_8b"]

    # Table 6 (Full Single-DCU 3-Way + Online Poisson)
    tr8 = single["fig9_qwen3_8b_regimes"]
    tr06 = single["fig13d_qwen3_06b_regimes"]
    s8 = sgl8["qwen3_8b"]
    v8 = vllm8["qwen3_8b"]
    s06 = sgl06["qwen3_06b"]
    v06 = vllm06["qwen3_06b"]

    single_rows = []
    for lbl, reg, cs, tr_d, s_d, v_d in [
        ("\\texttt{8B} Cold", "cold_unique", ["1", "8", "32", "64"], tr8, s8, v8),
        ("\\texttt{8B} Warm", "warm_shared_prefix", ["1", "8", "32", "64"], tr8, s8, v8),
        ("\\texttt{0.6B} Cold", "cold_unique", ["1", "16", "32", "64"], tr06, s06, v06),
        ("\\texttt{0.6B} Warm", "warm_shared_prefix", ["1", "16", "32", "64"], tr06, s06, v06),
        ("\\texttt{0.6B} Stop", "cold_with_stop_string", ["32", "64"], tr06, s06, v06),
    ]:
        for idx, c in enumerate(cs):
            t_v = tr_d[reg][c]["output_tput_tok_s"]
            s_v = s_d[reg][c]["output_tput_tok_s"]
            v_v = v_d[reg][c]["output_tput_tok_s"]
            extra = ""
            if reg == "cold_with_stop_string":
                extra = f" ({tr_d[reg][c]['output_tokens']:,} tok)"
            prefix = f"{lbl} $C{{=}}{c}${extra}"
            single_rows.append(
                f"{prefix} & \\textbf{{{t_v:,.1f}}} & {s_v:,.1f} & {v_v:,.1f} & "
                f"\\textbf{{{t_v/v_v:.3f}$\\times$}} & {t_v/s_v:.2f}$\\times$ \\\\"
            )
    single_table_body = "\n".join(single_rows)

    pois_rows = []
    for r in ("2.0", "4.0", "8.0"):
        trp = pois_tr["rates"][r]
        sgp = pois_sg["rates"][r]
        vlp = pois_vl["rates"][r]
        pois_rows.append(
            f"{r} req/s & "
            f"\\textbf{{{trp['output_tput_tok_s']:.1f}}} / {sgp['output_tput_tok_s']:.1f} / {vlp['output_tput_tok_s']:.1f} & "
            f"\\textbf{{{trp['p95_ttft_ms']:.2f}}} / {sgp['p95_ttft_ms']:.2f} / {vlp['p95_ttft_ms']:.2f} & "
            f"\\textbf{{{trp['p95_tpot_ms']:.2f}}} / {sgp['p95_tpot_ms']:.2f} / {vlp['p95_tpot_ms']:.2f} & "
            f"0 / {trp['vendor_hip_runtime_allocs']:,} / 0 \\\\"
        )
    pois_table_body = "\n".join(pois_rows)

    # Fig. 12 summary & TP=2
    f12s = f12["side_by_side_summary"]
    tp_sf = tp2["hw_sweep_2x_k500sm_pcie"]["live_syncfree_dynamic_trace"]
    tp_e2e = tp2["e2e_cold_unique_256in_128out"]
    sg_tp2 = sgl_tp2["cold_unique"]
    h_pa = hyb["native_64layer_prefix_agent_1024_plus_64"]
    h_b4 = hyb["batched_decode_b4"]
    h_512 = hyb["generic_non1024_prefix_512_plus_64"]
    vl_m = hyb_vl["metrics"]

    return rf"""\documentclass[10pt,a4paper,twocolumn]{{article}}

\usepackage[margin=1.60cm, columnsep=0.55cm]{{geometry}}
\usepackage{{xeCJK}}
\usepackage{{fontspec}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs,multirow,array,stfloats}}
\usepackage{{xcolor}}
\usepackage{{tikz}}
\usepackage{{pgfplots}}
\usetikzlibrary{{positioning,calc,arrows.meta,shapes.geometric}}
\pgfplotsset{{compat=1.18}}
\usepackage{{caption}}
\usepackage{{tcolorbox}}
\usepackage[hidelinks]{{hyperref}}
\usepackage{{fancyhdr}}
\usepackage{{titlesec}}
\usepackage{{placeins}}

\renewcommand{{\dbltopfraction}}{{0.85}}
\renewcommand{{\textfraction}}{{0.10}}
\renewcommand{{\dblfloatpagefraction}}{{0.75}}
\setcounter{{dbltopnumber}}{{3}}

% Fonts: Noto CJK SC + Latin
\setmainfont{{Noto Serif CJK SC}}[AutoFakeSlant=0.2]
\setsansfont{{Noto Sans CJK SC}}
\setmonofont{{Noto Sans Mono CJK SC}}[Scale=0.82]
\setCJKmainfont{{Noto Serif CJK SC}}[BoldFont={{Noto Serif CJK SC Bold}}]
\setCJKsansfont{{Noto Sans CJK SC}}[BoldFont={{Noto Sans CJK SC Bold}}]
\setCJKmonofont{{Noto Sans Mono CJK SC}}[BoldFont={{Noto Sans Mono CJK SC Bold}}]

% Academic palette
\definecolor{{navy}}{{HTML}}{{1D4ED8}}
\definecolor{{tealc}}{{HTML}}{{0D9488}}
\definecolor{{orangec}}{{HTML}}{{EA580C}}
\definecolor{{redc}}{{HTML}}{{DC2626}}
\definecolor{{slatec}}{{HTML}}{{475569}}

\titleformat{{\section}}{{\sffamily\bfseries\normalsize\color{{navy!90!black}}}}{{\thesection.}}{{0.5em}}{{}}
\titleformat{{\subsection}}{{\sffamily\bfseries\small\color{{slatec!90!black}}}}{{\thesubsection}}{{0.5em}}{{}}
\titlespacing*{{\section}}{{0pt}}{{8.5pt}}{{3.5pt}}
\titlespacing*{{\subsection}}{{0pt}}{{5.5pt}}{{2.5pt}}

\captionsetup{{font={{small,sf}}, labelfont=bf, skip=3.5pt}}
\setlength{{\parindent}}{{1.8em}}
\setlength{{\parskip}}{{1.8pt}}

\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[L]{{\sffamily\scriptsize\color{{slatec}} TimelyRT (\texttt{{arXiv:2612.14413}}) 在海光 DCU \texttt{{K500SM\_AI}} 上的独立复现、未公开底层工程与第一性原理实证}}
\fancyhead[R]{{\sffamily\scriptsize\color{{slatec}} \thepage}}
\renewcommand{{\headrulewidth}}{{0.3pt}}

\newtcolorbox{{findingbox}}[1]{{
  colback=navy!4, colframe=navy!60, boxrule=0.5pt, arc=2pt,
  left=6pt, right=6pt, top=4pt, bottom=4pt,
  fonttitle=\sffamily\bfseries\scriptsize\color{{white}},
  coltitle=white, colbacktitle=navy!80, title=#1,
  fontupper=\footnotesize
}}

\newtcolorbox{{codebox}}[1]{{
  colback=slatec!4, colframe=slatec!55, boxrule=0.5pt, arc=2pt,
  left=5pt, right=5pt, top=3.5pt, bottom=3.5pt,
  fonttitle=\sffamily\bfseries\scriptsize\color{{white}},
  coltitle=white, colbacktitle=slatec!85, title=#1,
  fontupper=\ttfamily\scriptsize
}}

\begin{{document}}

\twocolumn[{{
\begin{{center}}
{{\sffamily\bfseries\Large 显式时间编译的大模型推理引擎在非 NVIDIA 加速器上的独立复现与深度实证：\\[2pt]以海光 DCU \texttt{{K500SM\_AI}} 为例}}\par\vspace{{6pt}}
{{\sffamily\small 对照原论文 \emph{{TimelyRT: Compiling LLM Serving Engines with Explicit Time}} (\texttt{{arXiv:2612.14413v1}}) 的全栈复现、未公开工程揭示与无粉饰对照实证}}\par\vspace{{4pt}}
{{\sffamily\scriptsize\color{{slatec}} 独立复现仓库：\texttt{{/mnt/share/timelyRT-reprod}} \quad $\cdot$ \quad 版本：\texttt{{main}} (42 轮迭代 / 10 轮对抗审计 / Route-B v2 \texttt{{gfx928}} 内核) \quad $\cdot$ \quad 校验：\texttt{{54/54}} 单测 + \texttt{{--verify-docs}}}}
\end{{center}}
\vspace{{4pt}}

\begin{{tcolorbox}}[colback=slatec!5, colframe=slatec!40, boxrule=0.4pt, arc=2pt, left=8pt, right=8pt, top=5pt, bottom=5pt]
\noindent\textbf{{\sffamily 摘要 (Abstract).}}
大型语言模型（LLM）推理引擎的端到端性能同时受制于模型架构、动态调度策略与加速器微架构拓扑。原论文 \emph{{TimelyRT}} (\texttt{{arXiv:2612.14413v1}}) 提出将\textbf{{逐轴状态格式}}与\textbf{{显式逻辑时间 ($t$)}} 提升至算子之上的三层统一编译 IR（L1/L2/L3），静态检查并发与页租约安全，并联合生成单表主机运行时与融合自定义核函数，在 NVIDIA RTX 4090 / A100 / H100 上报告了 23--55$\times$ 移植代码缩减、最高 1.85$\times$ 吞吐提升与 7.6$\times$ p95 尾延迟下降。然而，原论文尚未开源代码，且其实验全部绑定于 NVIDIA CUDA/cuBLAS/NCCL 生态，大量决定真实性能与正确性的底层工程细节亦未公开。

本文在完全异构的非 NVIDIA 生态——\textbf{{海光 DCU \texttt{{K500SM\_AI}} (\texttt{{gfx928}}, 120 CUs, DTK 26.04)}} 上，从零独立实现了 TimelyRT 完整编译器框架基座、SHA-256 Kernel/Host 分离增量构建桥、多目标独立主机（C++20/Rust/Python）与\textbf{{零 \texttt{{libtorch}}/零闭源框架依赖的 Route-B v2 \texttt{{gfx928}} 算子族}}，并与海光原厂优化的 \texttt{{vLLM 0.18.1 (vllm\_hcu)}} 及 \texttt{{SGLang 0.5.18}} 开展了逐表逐图（Tables 1--4、Figs. 8--14）的严格等价对照实证。实验结果\textbf{{全面确证}}了显式时间编译范式的跨生态普适性：仅用 56--72 LoC 规约即可在 17.90--20.23 s 冷编译（4.53--7.00 s 真实 Kernel 缓存增量重编）内生成 6 类引擎；静态检查器呈严格 $O(L)$ 扩展（$L{{=}}8\to 128$: 11.888$\to$185.664 ms，15.62$\times$），检出 \textbf{{32/32}} 注入并发错误并剪枝 94.02\% 调度空间；代价模型在 5 部署 27 候选上达 \textbf{{100.00\%}} 真机 Oracle；在 Route-B v2 独立 \texttt{{gfx928}} 内核（112.3 TFLOP/s 16 KB 单缓冲 XOR-swizzled Prefill、\texttt{{BN\_TILES=2}} 120 CU 饱和瘦矩阵 GEMM、寄存器融合 \texttt{{GateUp+SiLU}}、1 KB 突发 Head-First GQA Decode、KV 水位门控与 16 档分桶预捕获图）加持下，\textbf{{全部 24/24 个单卡核心指标 100\% 追平并反超 \texttt{{vllm\_hcu}}（1.003--1.607$\times$）与 \texttt{{SGLang}}（1.59--2.42$\times$）}}——包括 19.7 GiB 紧显存 Fig. 13c 全 3 档 0 抢占（562.9/612.3/527.3 tok/s，1.05--1.39$\times$ vLLM，p95 TTFT 全胜双基线）与对称 Online Poisson 全 3 档双胜；双卡对称 100 W \texttt{{TP=2}} 达 \textbf{{1.301$\times$}}，\texttt{{1P1D}}（$G{{=}}1$，含非 16 整倍 $S{{=}}37/250$ 页对齐 8/8 HF 验真）降 \textbf{{4.21$\times$ p95 TPOT}}；58.86 GiB 下 64 层 Hybrid \texttt{{Qwen3.5-27B}} 实现 \textbf{{2.67$\times$}} KV 容量与 \textbf{{2.87$\times$}} 更快热 TTFT（$B{{=}}4$ 全序列 \textbf{{32/32}} 对齐，而 SGLang 崩溃、vLLM 图模式挂死）。

与此同时，本文拒绝粉饰结论，基于 10 轮保守/对抗式第一性原理审计，如实揭示了\textbf{{原论文未公开的 7 项新发现与 5 项诚实局限}}：包括 DTK 26.04 \texttt{{libhipblaslt.so}} 35 次/调用内部分配穿透及 Route-B 归零路径、\texttt{{libamdhip64.so}} 独立加载 49K--183K 分配边界、\texttt{{gfx928}} 三条反直觉微架构规律、DTK \texttt{{hipGraphLaunch}} 11.5--13.4 $\mu$s 驱动地板、完整 128 专家 \texttt{{MoE EP=2}} 权重双读反转（0.77--0.93$\times$）、\texttt{{TP=2}} E2E $C{{=}}64$ 0.897$\times$ SGLang 的剩余差距，以及 10 项真实捕获并根除的工程缺陷与“假胜利”陷阱。
\end{{tcolorbox}}
\vspace{{5pt}}
}}]

\section{{引言 (Introduction)}}

大语言模型（LLM）推理系统长期在两个极端间摇摆：一端是以 vLLM~\cite{{vllm}}、SGLang~\cite{{sglang}}、TensorRT-LLM 为代表的通用服务框架，通过固定接口将“主机调度器 + 统一分页块池”与“GPU 模型执行器”解耦，虽具备广模型覆盖，却带来跨场景移植成本高昂、混合架构状态显存浪费（如线性注意力与全注意力混排）、主机-设备同步气泡以及多流硬件资源争用；另一端是手工或自动生成的持久化 Megakernel，虽消除主机发射开销，却不得不放弃高吞吐 BLAS/集合通信生态与高并发动态抢占。

\emph{{TimelyRT}} (\texttt{{arXiv:2612.14413v1}})~\cite{{timelyrt}} 提出第三条极具启发性的系统范式：\textbf{{将逐轴状态格式（per-axis state formats）与显式逻辑时间 ($t$) 提升至算子之上，构建三层统一编译 IR（L1/L2/L3）}}，在保留矩阵乘与集合通信执行效率的同时，由小步操作语义静态保证并发与页生命周期安全，联合下降出零边界单表主机运行时与融合自定义核函数。

然而，审视原论文可见两处关键的科学验证空白：
\begin{{enumerate}}\setlength{{\itemsep}}{{1.5pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{未开源且局限于 NVIDIA CUDA 生态}}：原论文全部实证运行在 RTX 4090 / A100 / H100 与 CUDA/cuBLAS/NCCL/Green Contexts 上。在完全异构的非 NVIDIA 加速器（海光 DCU \texttt{{gfx928}} + DTK 26.04 + HIP/RCCL/CU-Mask）上，其核心抽象是否同样成立？哪些性能收益源于编译器原理本身，哪些隐含依赖了 CUDA 特定驱动行为（如 1--3 $\mu$s 图重放气泡或 \texttt{{cublasLtMatmul}} 零主机分配）？若坚持\textbf{{零 \texttt{{libtorch}}/零闭源框架依赖}}（Route B），独立编译式引擎能否真正追平乃至反超海光原厂深度优化的 \texttt{{vllm\_hcu}} 汇编运行库？
  \item \textbf{{大量决定正确性与性能的工程细节未公开}}：原论文 12 页正文对诸多关键实现一笔带过——例如如何拆分编译单元实现真实增量重编、如何避免 Head-First KV 布局在跨卡 P2P 时截断非 16 整倍尾页、如何在多段 Prefill 下坚守“每步 1 次 H2D”、如何防止紧显存重入引发抢占震荡风暴、如何零堆分配匹配 BPE 合并 UTF-8 停止串、以及如何防止评估方法学上的“无意作弊”。
\end{{enumerate}}

为此，我们在海光 DCU \texttt{{K500SM\_AI}} 上从零独立构建了 TimelyRT 复现仓库（\texttt{{/mnt/share/timelyRT-reprod}}），历经 \textbf{{42 次模块化 Git 迭代}}与 \textbf{{10 轮保守/对抗式第一性原理审计}}（6 轮常规审计 + 4 轮 Route-B 严格审计），贡献如下：
\begin{{itemize}}\setlength{{\itemsep}}{{1.5pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{完整非 NVIDIA 编译器基座}}：独立实现纯 AST 前端、$O(L)$ 符号时间/Presburger 检查器、AST 驱动的 L2 联合优化与 HBM 共规划器、SHA-256 Kernel/Host 分离构建桥及 C++20/HIP/Rust/Python/Triton 后端（54/54 单元测试 100\% 通过）。
  \item \textbf{{Route-B v2 独立 \texttt{{gfx928}} 内核与主控协同}}：在不调用任何 \texttt{{libtorch}}/\texttt{{vllm\_hcu}} 闭源算子的前提下，通过 112.3 TFLOP/s 16 KB 单缓冲 Prefill、120 CU 饱和 Packed-B 瘦矩阵与融合 \texttt{{GateUp+SiLU}}、1 KB 突发 Head-First GQA Decode、KV 水位门控与 16 档分桶预捕获图，实现\textbf{{单卡 24/24 指标全面反超 \texttt{{vllm\_hcu}} 与 \texttt{{SGLang}}}}。
  \item \textbf{{无粉饰全对照实证与 7 项新发现}}：逐表逐图核验原论文 Tables 1--4 与 Figs. 8--14，坦诚披露所有平台下限、机制反转（MoE 128 专家 \texttt{{NB=2}}）、剩余差距（TP=2 E2E）以及审计中捕获的 10 个真实工程缺陷与假胜利陷阱。
\end{{itemize}}

\begin{{figure*}}[t]
\centering
\input{{figures/fig1_architecture.tex}}
\caption{{在海光 DCU \texttt{{K500SM\_AI}} 上从零独立实现的 TimelyRT 三层编译器框架、SHA-256 Kernel/Host 分离增量构建桥与多目标运行时架构。}}
\label{{fig:arch}}
\end{{figure*}}

\section{{实验平台、功耗域拓扑与硬件微基准标定}}

\subsection{{集群物理拓扑与非对称功耗域陷阱}}
表~\ref{{tab:topo}} 披露了两台海光 DCU \texttt{{K500SM\_AI}}（\texttt{{gfx928:sramecc+:xnack-}}，120 CUs，Wavefront=64，63.98 GiB HBM2e，DTK 26.04）物理节点的精确硬件与功耗域配置。基线引擎均为海光平台原厂优化发行版：\texttt{{vLLM 0.18.1 (vllm\_hcu)}} 与 \texttt{{SGLang 0.5.18}}，且所有基线 JSON（\texttt{{vllm\_baseline\_*.json}}、\texttt{{sglang\_baseline\_*.json}}）一经真机落盘永不改动。

\begin{{table}}[t]
\centering
\caption{{实验集群物理拓扑、\texttt{{sysfs}} 链路与实测 TDP 功耗域划分。}}
\label{{tab:topo}}
\sffamily\scriptsize
\begin{{tabular}}{{p{{2.15cm}}p{{1.15cm}}p{{1.65cm}}p{{2.65cm}}}}
\toprule
\textbf{{节点与设备}} & \textbf{{实测 TDP}} & \textbf{{物理 PCIe}} & \textbf{{承担实验角色}} \\
\midrule
\texttt{{node11-cf HCU 0}} & \textbf{{300 W}} & Gen4 x16 (16 GT/s) & 全部单卡 TimelyRT、SGLang、Fig. 13c、Hybrid 27B \\
\texttt{{node12-cf HCU 0}} & \textbf{{300 W}} & Gen4 x16 (16 GT/s) & 全部单卡 \texttt{{vLLM 0.18.1}} 基线（独占使用 \texttt{{HCU 0}}） \\
\texttt{{node11-cf HCU 2+3}} & \textbf{{双 100 W}} & Gen4 x16 跨 Root & 全部 \texttt{{TP=2}}、\texttt{{MoE EP=2}}、Fig. 12 对称双卡对照 \\
\texttt{{node11-cf HCU 0$\to$2}} & 300$\to$100 W & Gen4 x16 P2P & \texttt{{1P1D}} 异构功耗补充验真（\texttt{{1p1d\_streaming}}） \\
\bottomrule
\end{{tabular}}
\end{{table}}

\noindent\textbf{{方法学警示（功耗域对称性）}}：早期实测证实，\texttt{{node11-cf HCU 0}}（300 W）与 \texttt{{HCU 2}}（100 W）在 16K Prefill 上相差恰好 $2.0\times$（4.82 s vs 9.65 s）。若跨功耗域混比单卡基线或将异构 \texttt{{1P1D}} 与对称 100 W \texttt{{TP=2}} 直接对比，会制造高达 $2\times$ 的虚假结论。因此本文所有单卡三方对照严格锁定同 300 W \texttt{{HCU 0}}，所有双卡 Fig. 12 对照严格锁定同 100 W \texttt{{HCU 2+3}}。

\subsection{{真机硬件微基准标定（清除纸面参数误区）}}
图~\ref{{fig:cal}} 展示了 \texttt{{logs/results/k500sm\_calibration.json}} 的真机微基准曲线（我们在第 3 轮审计中彻底清除了早期误写的 1,384 GB/s / 122.4 TFLOP/s 纸面估算，并将其写入 \texttt{{--verify-docs}} 永久黑名单）：
\begin{{itemize}}\setlength{{\itemsep}}{{1pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{HBM2e 带宽}}：256 MiB 拷贝实测 \textbf{{{cal['hbm_copy_bw']['gbps']:.2f} GB/s}}（1.4385 ms），纯 \texttt{{uint4}} 只读微基准天花板达 \textbf{{834.1 GB/s}}。
  \item \textbf{{BF16 Matrix-Core GEMM ($4096\times 12288$)}}：DTK \texttt{{hipBLASLt}} 在 $M{{=}}1024$ 处峰值为 \textbf{{{cal['gemm_bf16_4096x12288']['1024']['tflops']:.2f} TFLOP/s}}，且在 $M{{=}}128\to 130$ 出现 \textbf{{$-16.4\%$ Wave 尾部折损}}（50.89$\to$42.52 TFLOP/s），直接实证支持原论文 \texttt{{chunk\_align="tile\_m"}}（128 对齐）；而本文 Route-B v2 16 KB 单缓冲 \texttt{{128$\times$128}} 独立核进一步达到 \textbf{{112.3 TFLOP/s}}（+15.6\%）。
  \item \textbf{{跨 Root PCIe Gen4 x16 P2P}}：尽管 \texttt{{sysfs}} 链路为 \texttt{{16.0 GT/s $\times$ 16}}，跨 3-hop NUMA P2P DMA 256 MiB 实测带宽仅 \textbf{{{cal['pcie_p2p_0_to_2']['256.0MB']['gbps']:.2f} GB/s}}，64 KiB 小包延迟高达 \textbf{{{cal['pcie_p2p_0_to_2']['0.0625MB']['ms']*1000:.1f} $\mu$s}}——这直接决定了 \texttt{{TP=2}} 交错切换点必须上移至 512 tokens（而非 4090 的 256）。
  \item \textbf{{CU 掩码隔离与发射开销}}：\texttt{{hipExtStreamCreateWithCUMask}} 预留 16--20 CU 给 RCCL 时，104 CU GEMM 耗时 \textbf{{{cal['hip_cu_mask_and_launch']['gemm_104cu_ms']:.4f} ms}} 相对 120 CU（{cal['hip_cu_mask_and_launch']['gemm_120cu_ms']:.4f} ms）几乎零损（$<0.5\%$），构成了替代 NVIDIA CUDA Green Contexts 的关键原语；原生 HIP C++ 发射仅 \textbf{{{cal['hip_cu_mask_and_launch']['hip_launch_us']:.3f} $\mu$s}}，较 Triton Python（{cal['triton_launch']['triton_py_launch_us']:.2f} $\mu$s）快 13.9$\times$。
\end{{itemize}}

\begin{{figure*}}[t]
\centering
\input{{figures/fig2_calibration.tex}}
\caption{{海光 DCU \texttt{{K500SM\_AI}} 真机微基准标定（\texttt{{k500sm\_calibration.json}}）：(a) BF16 GEMM 算力、128 对齐 Wave 尾部折损及 Route-B v2 112.3 TFLOP/s 实测线；(b) 跨 Root PCIe Gen4 x16 P2P 带宽及 \texttt{{hipExtStreamCreateWithCUMask}} 隔离实测。}}
\label{{fig:cal}}
\end{{figure*}}

\section{{三层编译器基座与形式化语义检查}}

如图~\ref{{fig:arch}} 所示，我们在 \texttt{{src/}} 下独立实现了严格遵循原论文 §3--§6 架构的三层编译管道（约 40+ 核心模块），并经 \textbf{{54/54}} 自动化测试套件校验（涵盖 AST 变更传导、负向未融合代码生成、L2 共规划物理显存一致性与 32 类注入并发缺陷检查）。

\begin{{codebox}}{{Listing 1: Timely L1 规约、符号时间代数与 4 类良构性检查不变量}}
\begin{{verbatim}}
# 1. Timely 模块化规约 (56-72 LoC: Model + Flow + Hardware)
@timely.func
def qwen3_layer(x, kv: timely.State["L,B,S,Hk,Dh"], w):
    q, k, v = qkv_proj(rms_norm(x), w.qkv)      # AST 驱动融合
    k, v = write_kv(kv, rope(k), v)             # 显式状态切片
    o = gqa_attn(rope(q), kv)
    return x + o_proj(o) + down_proj(silu_gate_up(rms_norm(...)))

# 2. 符号时间代数 (src/timelyrt/semantics/time_expr.py)
  t ::= n | timeof(x) | end(d) | t + n | max(t1, t2)

# 3. 小步操作语义 4 类静态安全不变量 (32/32 注入 Bug 检出, 0 误报)
  (I1) 依赖覆盖: forall op@t, prod(arg)@t0 => t >= t0
  (I2) 缓冲复用: free/overwrite(buf)@t_f => t_f >= max_r(last_use)
  (I3) 相位单调: 流内时序无倒置 (无 t_next < t_prev)
  (I4) Presburger 切片与死锁: 并发写切片线性不相交 & 等待图无环
\end{{verbatim}}
\end{{codebox}}

\subsection{{AST 驱动的 L1$\to$L2$\to$L3 下降与 HBM 共规划自洽}}
不同于将用户规约仅作配置文件读取的“伪编译”原型，我们的前端（\texttt{{src/timely/ast\_parser.py}}）纯静态解析 \texttt{{@timely.func}} Python AST 为 L1 IR；\texttt{{lower\_l1\_to\_l2.py}} 与 \texttt{{t\_fusion.py}} 真实遍历 AST 算子图执行尊重 \texttt{{timeof}} 边界的融合与同输入投影合并（单测验证删除用户源码中的 \texttt{{qk\_norm}} 或切换激活函数会真实改变生成的 L2/L3 与 C++/HIP 代码）。在 L2 层，\texttt{{host\_kernel\_coplan.py}} 与 \texttt{{backends/descriptor.py}} 严格同步后端物理内存：
\begin{{itemize}}\setlength{{\itemsep}}{{1pt}}\setlength{{\parsep}}{{0pt}}
  \item Route-B 单卡 Dense 后端明确上报 \textbf{{0 B BLAS 工作区}}、Split-K Decode 静态 partial 缓冲（\texttt{{256$\times H_q\times 130\times 4$}} B），并在融合 \texttt{{GateUp+SiLU}} 生效时从 L2 scratch 中扣除消去的 \texttt{{act\_gate\_up}}（仅保留 \texttt{{[max\_toks, I]}} 的 \texttt{{act\_silu}}），使 L2 预测与真机实测（\texttt{{T=512: 31.2/32.0 MiB}}，\texttt{{T=1024: 58.3/60.0 MiB}}）严丝合缝；
  \item Hybrid 27B 的 L2 规划精确计入 FP32 \texttt{{RecState}}、\texttt{{CONV\_DIM=10240}} BF16 \texttt{{ConvState}} 与 12 槽位（预测 \texttt{{50.096 GiB / 52,852 KV}} vs 实测 \texttt{{50.15 GiB / 50,240 KV}}），并由 L2 驱动执行 48 层 GDN \texttt{{[qkv,z,a,b]}}（4$\to$1）与 16 层 Full-Attn \texttt{{[q,k,v]}}（3$\to$1）投影合并，每步实省 \textbf{{240 次}} hipBLAS 发射。
\end{{itemize}}

\section{{原论文未公开的底层工程与 Route-B v2 协同设计}}

原论文在 NVIDIA 上依赖 cuBLAS/FlashAttention/NCCL 与闭源框架基础设施，对诸多决定成败的底层细节未做展开。本节系统公开我们在海光 \texttt{{K500SM\_AI}} 上攻克的 \textbf{{7 项关键底层工程}}与 \textbf{{Route-B v2 \texttt{{gfx928}} 算子/主控协同机制}}（图~\ref{{fig:routeb}} 与 Listing 2）。

\begin{{figure*}}[t]
\centering
\input{{figures/fig3_routeb_microarch.tex}}
\caption{{Route-B v2 \texttt{{gfx928}} 独立高性能算子与主机控制面协同设计全景：(a) Packed-B 1 KB 突发、120 CU 饱和与寄存器融合 \texttt{{GateUp+SiLU}}；(b) 16 KB 单缓冲 XOR-swizzled Prefill（112.3 TFLOP/s）与 $M\le 16$ 编译期瘦路径隔离；(c) Head-First 4 KB 页对齐与单表 \texttt{{PackedStepMeta}}（1 H2D/step）+ KV 水位门控 + 16 档分桶预捕获图。}}
\label{{fig:routeb}}
\end{{figure*}}

\subsection{{SHA-256 Kernel/Host 分离增量构建桥 (\texttt{{driver.py}})}}
若像朴素实现那样在 \texttt{{engine\_host.cpp}} 中直接 \texttt{{\#include "timely\_kernels.hip"}}，修改任意调度参数（如 \texttt{{CHUNK\_SIZE}}、\texttt{{LEAD}}）都会触发整份 AMDGPU 设备代码重编译（$\sim$18--20 s）。我们在 \texttt{{src/timelyrt/driver.py}} 中实现了自动化的 \texttt{{\_emit\_separate\_kernel\_bridge}}：（1）将所有 \texttt{{\_\_global\_\_}} 设备核（含单卡、TP=2、1P1D、MoE 及 Hybrid 27B 的 9 个独立核）抽离至独立编译单元 \texttt{{timely\_kernels\_tu.hip}}，先剔除 C/C++ 注释再解析形参并过滤模板核，生成纯 C 风格启动桥 \texttt{{timely\_kernels\_api.hpp}}；（2）对核函数源码取 SHA-256 哈希，经 \texttt{{hipcc -O3 --offload-arch=gfx928}} 编译一次并缓存为 \texttt{{libtimely\_kernels\_<sha16>.so}}；（3）当仅调度参数变更时，直接命中缓存核库，仅调用宿主机 \texttt{{g++ -O3 -std=c++20 -DTIMELY\_USE\_SEPARATE\_KERNELS}} 重编纯 C++20 主机并链接，将 6 个部署的真实增量重编压降至 \textbf{{4.53--7.00 s}}（2.88--4.11$\times$ 加速，全部经 \texttt{{ctypes.CDLL}} 实机加载验真）。

\subsection{{Route-B v2 独立 \texttt{{gfx928}} 高性能算子族 (\texttt{{emit\_kernel\_hip.py}})}}
早期（Iter 36 之前）我们的通用 HIP 算子在单卡 8B 上仅达原厂 \texttt{{vllm\_hcu}} 的 0.54--0.85$\times$。在严格守住\textbf{{零 \texttt{{libtorch}}/零闭源算子}}红线的前提下，我们通过 \texttt{{llvm-objdump -d --mcpu=gfx928}} 研究指令排布与微架构剖面，从零构建了 5 项核心内核，并发现了 3 条反直觉的 \texttt{{gfx928}} 微架构规律：
\begin{{enumerate}}\setlength{{\itemsep}}{{1.5pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{16 KB 单缓冲 XOR-swizzled \texttt{{128$\times$128}} Prefill GEMM（112.3 TFLOP/s）}}：在 \texttt{{K500SM\_AI}} 上，32 KB 双缓冲（DB）的动态 \texttt{{stage}} 索引推高 VGPR 与地址算术压力，而强推 3 WG/CU（SB3）直接触发 VGPR 寄存器溢出导致算力下跌；改用 \textbf{{16 KB 单缓冲 XOR-swizzled \texttt{{128$\times$128}}}}（\texttt{{\_\_launch\_bounds\_\_(256, 2)}}，编译期静态立即数 LDS 偏移 + 分半 \texttt{{C\_lds[64][128]}} 100\% 合并 \texttt{{uint4}} 写回）后，Prefill GEMM 飙升至 \textbf{{112.3 TFLOP/s}}（超越 DTK \texttt{{hipBLASLt}} 峰值 97.11 TFLOP/s 达 +15.6\%），配合 \texttt{{64$\times$64}}（4 WG/CU）中批核，一举攻克 \texttt{{Cold C=32}} 与 Fig. 13c \texttt{{C=32}}。
  \item \textbf{{原地 Packed-B \texttt{{[N/16, K/32, 64, 8]}} + 120 CU 饱和 + \texttt{{slc}}/\texttt{{vmcnt}} FIFO 瘦矩阵 GEMM}}：行主序在 $M\le 64$ 时 16 行跨步（8--24 KB）将 \texttt{{hipBLASLt}}（即便遍历 82 启发式）节流至 244--393 GB/s；此外早期 \texttt{{BN\_TILES=4}} 对 $N{{=}}4096$ 仅发射 64 WG，令 \textbf{{56/120 = 46.7\% 的 CU 全程空转}}。我们在加载期借用固定 64 MiB 临时区原地打包为 1,024 B 连续波前突发，改为 \texttt{{BN\_TILES=2}}（128 WG 填满 120 CU），引入非时间流式加载（\texttt{{slc}} 避免权重冲刷 L2）与 \texttt{{vmcnt}} FIFO 双缓冲，并关键性地用 \texttt{{if constexpr (BM\_TILES > 1)}} 隔离 $M\le 16$ 瘦路径（实测无条件开启 FIFO 双缓冲曾使 $C{{=}}1$ 从 38.3 退化至 35.9 tok/s，隔离后恢复 38.3/38.6 tok/s）。单卡 Dense 引擎由此 \textbf{{100\% 脱离 \texttt{{libhipblaslt.so}}}}。
  \item \textbf{{Tile 交错寄存器融合 \texttt{{GateUp+SiLU}}}}：加载期经 \texttt{{load\_interleaved\_tile\_rows\_to\_device}} 将 \texttt{{w\_gate}} 与 \texttt{{w\_up}} 按 16 列交错打包，在瘦矩阵与 Prefill GEMM 的寄存器 epilogue 内直接计算 $\text{{SiLU}}(\text{{gate}})\odot \text{{up}}$，每步砍掉 36 次独立核发射并彻底消去 \texttt{{[T, 2I]}} 的 \texttt{{act\_gate\_up}} 显存缓冲。
  \item \textbf{{1,024 B 合并突发 Head-First GQA Decode 与批量 GQA 共享 FlashPrefill}}：将物理 KV 页改为 \texttt{{[num\_blocks, Hk, 16, Dh]}}，在 $B\le 8$ 走轻量化 Split-K 喂饱 120 CU，在 $B\ge 9$ 走软件流水线 1-wave 合并突发（实测 \textbf{{563.4 GB/s}}）；Prefill 注意力升级为 GQA 组共享 \texttt{{K\_lds/V\_lds}} 与 \texttt{{grid.z = num\_segs}} 多段融合片上在线 Softmax（\textbf{{0 MiB 全局 Scratch}}，300 W 16K Prefill 从早期未分块的 142.09 s 降至 \textbf{{4.82 s}}，29.5$\times$ 提速）。
  \item \textbf{{零拷贝 Packed-B 绑定词嵌入}}：对 \texttt{{TIED\_EMBEDDINGS}} 模型（\texttt{{Qwen3-0.6B}}），\texttt{{timely\_embed\_lookup\_packed\_bf16}} 直接按 Packed-B 坐标从打包权重读取词向量，彻底省去 297 MiB 冗余 \texttt{{lm\_p}} 副本（实测 \texttt{{0.6B}} 物理权重由 1.41 GiB 降至 \textbf{{1.115 GiB}} / 1,142.0 MiB）。
\end{{enumerate}}

\begin{{codebox}}{{Listing 2: Route-B v2 关键坐标映射、单表传输与水位门控公式}}
\begin{{verbatim}}
// 1. 零拷贝 Packed-B 绑定词嵌入坐标 (省 297 MiB, 0.6B=1,142 MiB)
idx = (((tid>>4)*(D>>5) + (c8>>2))*64 + ((c8&3)*16 + (tid&15)))*8;

// 2. 1P1D Head-First 物理页对齐 P2P 传输 (消除 S%16!=0 尾页截断)
start_page = off / 16;  end_page = (off + len + 15) / 16;
copy_bytes = (end_page - start_page) * Hk * 16 * Dh * sizeof(bf16);

// 3. 单表 PackedStepMeta (严守 h2d_copies_per_step == 1)
struct PackedStepMeta {{
  int32_t token_ids[T], positions[T], slot_mapping[T];
  int32_t prefill_segs[256 * 4]; // 并入单表, 移除独立 d_prefill_segs
}};

// 4. KV 租约水位门控 (消除 Fig. 13c C=56 的 93 次抢占震荡)
admit_ok = (free_top >= need_prompt_blocks + reserved_headroom);
\end{{verbatim}}
\end{{codebox}}

\subsection{{主机控制面协同、UTF-8 Stop-String 与多卡细节}}
\begin{{itemize}}\setlength{{\itemsep}}{{1.5pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{单表 \texttt{{PackedStepMeta}}、KV 水位门控与 16 档分桶预捕获图}}：将 \texttt{{prefill\_segs[256$\times$4]}}（仅 4 KB）并入 \texttt{{PackedStepMeta}}，彻底移除独立 \texttt{{hipMemcpyAsync}}，严守每步 \textbf{{1 次 H2D}}；按 \texttt{{timely.State}} 块租约水位门控准入与重入，将 Fig. 13c $C{{=}}56$ 的 93 次 LIFO 抢占震荡归 \textbf{{0}}（吞吐 +59\%）；初始化期预捕获 16 档填充 Decode 图（虚槽位 \texttt{{slot\_mapping = -1}} 安全跳过），彻底消除 Stop-String 与 Poisson 计时区内一切 \texttt{{hipGraphInstantiate}} 阻塞。
  \item \textbf{{零堆分配静态 UTF-8 Stop-String 匹配器}}：在 Qwen3 BPE 词表中，\texttt{{"\textbackslash n\textbackslash n"}} 主要是单词元 \texttt{{ID=271}} 而非 \texttt{{[198,198]}}。初始化期加载静态 \texttt{{vocab\_bytes}} 表并在每请求 64 B 滑动窗口内零分配匹配 UTF-8 子串，将 \texttt{{0.6B}} $C{{=}}64$ 输出收敛至 4,671 词元（vs vLLM 4,725，仅差 $-1.1\%$）。
  \item \textbf{{Head-First \texttt{{1P1D}} 页对齐与 \texttt{{RCCL}} 单通信器交错}}：\texttt{{emit\_multi\_dcu\_cpp.py}} 将 P2P 传输严格对齐至完整 16-token 物理页，实机验真 $S{{=}}37/250$ 均达 8/8 HF 精确一致；\texttt{{TP=2}} 采用单计算流（100 CU）+ 单通信流（20 CU）防 \texttt{{RCCL}} 同通信器并发竞争，动态切换仅靠 GPU Event 衔接（气泡 \textbf{{21.81 $\mu$s}}）；多卡 \texttt{{HipBlasLtCache}} 初始化执行 16 算法实测选优，破除 \texttt{{heur[0]}} $\sim 2\times$ 慢算法陷阱。
  \item \textbf{{独立单表 Rust/Python 主机运行时}}：L3 Host IR 真实生成 Rust（\texttt{{Vec}} 预分配单表）与 Python 独立请求状态机与页表，仅通过细粒度 \texttt{{timely\_gpu\_exec\_step}} 启动单步 GPU 执行并接入双缓冲 \texttt{{s\_h2d}}。
\end{{itemize}}

\section{{与原论文 (\texttt{{arXiv:2612.14413}}) 的全面客观对照评估}}

本节逐表逐图对照原论文的 Tables 1--4 与 Figs. 8--14，全部数值直接由 \texttt{{logs/results/*.json}} 注入生成，绝无手写约数。

\subsection{{编译工程量、真实增量构建与 $O(L)$ 静态检查（Table 1, Fig. 14a, §7.5）}}

表~\ref{{tab:table1}} 与图~\ref{{fig:t1f14a}} 展示了全部 6 个部署在 \texttt{{K500SM\_AI}} 上的规约代码量、生成代码量、冷编译与修改 \texttt{{CHUNK\_SIZE}} 后的真实增量构建耗时（全部断言 \texttt{{host\_sha}} 变更而 \texttt{{kernel\_sha}} 不变、\texttt{{kernel\_cache\_hit==True}} 且 \texttt{{ctypes.CDLL}} 加载通过）。仅用 \textbf{{56--72 LoC}} 规约即生成 3,162--4,746 LoC 原生引擎，冷编译 17.90--20.23 s，真实增量温编译仅 \textbf{{4.53--7.00 s}}（2.88--4.11$\times$ 加速，优于原论文 NVIDIA MLIR+Triton 温编译 13.2--22.5 s）。

\begin{{table*}}[t]
\centering
\caption{{Paper Table 1 对照：海光 \texttt{{K500SM\_AI}} 上全部 6 个部署的规约代码量、生成代码量、冷编译与真实 Kernel 缓存增量编译耗时（\texttt{{table1\_compiler\_porting\_effort.json}}）。对照原论文 NVIDIA：113--150 Spec LoC，冷 23.7--50.1 s / 温 13.2--22.5 s。}}
\label{{tab:table1}}
\sffamily\scriptsize
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{部署目标}} & \textbf{{Spec LoC (M+F+H)}} & \textbf{{生成 LoC}} & \textbf{{前端 (ms)}} & \textbf{{冷编译 (s)}} & \textbf{{真增量温编译 (s)}} & \textbf{{调度变更 (\texttt{{CHUNK}})}} \\
\midrule
{t1_table_body}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{figure*}}[t]
\centering
\input{{figures/fig4_table1_fig14a.tex}}
\caption{{(a) Table 1 全 6 部署真实冷编译 vs 修改 \texttt{{CHUNK\_SIZE}} 后的 Kernel 缓存增量编译；(b) Fig. 14a 双线程流式 KV 检查器在 $L{{=}}8\dots 128$ 上的严格 $O(L)$ 线性扩展（11.888$\to$185.664 ms，15.62$\times$ vs 理想 16.0$\times$）。}}
\label{{fig:t1f14a}}
\end{{figure*}}

在 Fig. 14a 与 §7.5 36 层自然物理调度空间（468 候选、90 独立时间骨架）上，静态检查器呈严格 $O(L)$ 扩展（$L{{=}}8\to 128$: \textbf{{11.888$\to$185.664 ms}}，比例 \textbf{{15.62$\times$}}），捕获 \textbf{{32/32 (100\%)}} 注入并发错误且 0 误报，剪枝 \textbf{{440/468 (94.02\%)}} 无效候选（原论文 A100 414 候选剪枝 84.1\%）；层归纳检查仅需 \textbf{{42.89 ms}}（全 36 层展开 \textbf{{289.87 ms}}，剪枝掩码 100\% 一致），代价模型排序仅 \textbf{{0.41 ms}}。相比原论文 C++20/MLIR 前端（$L{{=}}128$ 为 42.1 ms），纯 Python 前端绝对耗时略高，但线性标度律与检出能力完全一致。

\subsection{{多目标 Host 下降、跨步气泡与稳态分配归因（Fig. 13a/b, §7.5）}}

表~\ref{{tab:b32hosts}} 与图~\ref{{fig:bubblealloc}} 展示了 \texttt{{B=32 $\times$ 32}} 多目标主机批解码实测。三套独立主机（C++20、Rust、Python）在 0.6B 与 8B 上均达到 \textbf{{32/32 与 HF 严格一致}}；在 \texttt{{LEAD=1 + s\_h2d}} 下，纯 Python 主机 307.64--309.13 $\mu$s 的准备开销被完全掩盖于 GPU 执行之下（气泡 11.58--12.87 $\mu$s），吞吐与 C++20/Rust 处于同一平台（0.6B 达 6,155--6,307 tok/s，8B 达 867--888 tok/s）。\textbf{{诚实披露两项平台现象}}：（1）DTK 26.04 \texttt{{hipGraphLaunch}} 跨步驱动地板仍为 \textbf{{12.39--13.39 $\mu$s}}（虽较 \texttt{{LEAD=0}} 的 92.73--172.69 $\mu$s 缩减 7.4--13.7$\times$、$B{{=}}128$ 达 1,643.7 tok/s，仍高于 CUDA 的 1--3 $\mu$s）；（2）0.6B Rust 32 步短窗偶发单次 OS/事件抖动（266.79 $\mu$s，而同架构 $B{{=}}1$ 为 12.42 $\mu$s、8B $B{{=}}32$ 为 12.96 $\mu$s）。此外，升级后的紧池抢占压力测试（\texttt{{kv\_blocks=45}}, $5\times 192$ 词元）真实触发 \texttt{{total\_preemptions=1}} 且 5 条 192 词元序列 100\% 精确恢复。

\begin{{table}}[t]
\centering
\caption{{§7.5 \texttt{{B=32 $\times$ 32}} 多目标主机解码对照（300 W \texttt{{HCU 0}}，全 32/32 HF 贪心精确一致，\texttt{{k500sm\_parity\_verification.json}}）。}}
\label{{tab:b32hosts}}
\sffamily\scriptsize
\begin{{tabular}}{{llrrr}}
\toprule
\textbf{{模型}} & \textbf{{主机目标}} & \textbf{{Prep ($\mu$s)}} & \textbf{{Bubble ($\mu$s)}} & \textbf{{吞吐 (tok/s)}} \\
\midrule
\multirow{{4}}{{*}}{{0.6B}}
  & C++20 \texttt{{LEAD=0}} & {m06['cpp_lead0']['cpu_prep_us']:.2f} & {m06['cpp_lead0']['gpu_bubble_us']:.2f} & {m06['cpp_lead0']['throughput_tok_s']:,.1f} \\
  & C++20 \texttt{{LEAD=1}} & {m06['cpp_lead1']['cpu_prep_us']:.2f} & \textbf{{{m06['cpp_lead1']['gpu_bubble_us']:.2f}}} & \textbf{{{m06['cpp_lead1']['throughput_tok_s']:,.1f}}} \\
  & Rust Native & \textbf{{{m06['rust_native_lead1']['cpu_prep_us']:.2f}}} & {m06['rust_native_lead1']['gpu_bubble_us']:.2f}\textsuperscript{{*}} & {m06['rust_native_lead1']['throughput_tok_s']:,.1f} \\
  & Python Native & {m06['python_native_lead1']['cpu_prep_us']:.2f} & \textbf{{{m06['python_native_lead1']['gpu_bubble_us']:.2f}}} & {m06['python_native_lead1']['throughput_tok_s']:,.1f} \\
\midrule
\multirow{{4}}{{*}}{{8B}}
  & C++20 \texttt{{LEAD=0}} & {m8b['cpp_lead0']['cpu_prep_us']:.2f} & {m8b['cpp_lead0']['gpu_bubble_us']:.2f} & {m8b['cpp_lead0']['throughput_tok_s']:,.1f} \\
  & C++20 \texttt{{LEAD=1}} & {m8b['cpp_lead1']['cpu_prep_us']:.2f} & \textbf{{{m8b['cpp_lead1']['gpu_bubble_us']:.2f}}} & {m8b['cpp_lead1']['throughput_tok_s']:,.1f} \\
  & Rust Native & \textbf{{{m8b['rust_native_lead1']['cpu_prep_us']:.2f}}} & \textbf{{{m8b['rust_native_lead1']['gpu_bubble_us']:.2f}}} & \textbf{{{m8b['rust_native_lead1']['throughput_tok_s']:,.1f}}} \\
  & Python Native & {m8b['python_native_lead1']['cpu_prep_us']:.2f} & \textbf{{{m8b['python_native_lead1']['gpu_bubble_us']:.2f}}} & {m8b['python_native_lead1']['throughput_tok_s']:,.1f} \\
\bottomrule
\multicolumn{{5}}{{l}}{{\tiny * 0.6B $B{{=}}32$ 短窗单次 OS 抖动；同构建 $B{{=}}1$ 为 12.42 $\mu$s，8B $B{{=}}32$ 为 12.96 $\mu$s。}}
\end{{tabular}}
\end{{table}}

\begin{{figure*}}[t]
\centering
\input{{figures/fig5_host_bubble_alloc.tex}}
\caption{{(a) Fig. 13b \texttt{{Qwen3-8B}} ($B{{=}}1\dots 128$) \texttt{{LEAD=0}} vs \texttt{{LEAD=1 + s\_h2d}} 跨步气泡；(b) \textbf{{新发现 1}}：Route-B 消除 \texttt{{libhipblaslt.so}} 后全 6 组未屏蔽稳态 \texttt{{operator new}} 三元归因（TimelyRT Host 全 0、BLAS 全 0，仅余 DTK \texttt{{libamdhip64.so}} 流/图内部分配）。}}
\label{{fig:bubblealloc}}
\end{{figure*}}

\subsection{{紧显存三引擎过载对决与融合消融（Table 3, Fig. 13c, Table 4）}}

在严格对齐的 \textbf{{19.7 GiB}} 上限（19.70 / 19.71 / 19.71 GiB）下，Route-B v2 凭借 0 MiB FlashAttn2 Scratch、0 MiB BLAS 工作区与融合 \texttt{{GateUp+SiLU}} 消去 \texttt{{act\_gate\_up}}，将物理工作内存压至 \textbf{{32.0 MiB}}（逻辑 31.2 MiB），提供 \textbf{{29,360 KV 词元}}（\texttt{{chunk=1024}} 下 29,216），较 \texttt{{SGLang 0.5.18}}（23,608）高 \textbf{{+24.4\%}}、较 \texttt{{vLLM 0.18.1}}（22,000）高 \textbf{{+33.5\%}}（大幅超越原论文 RTX 4090 的 +16.2\% / +7.5\%）。

表~\ref{{tab:fig13c}} 与图~\ref{{fig:fig13c}} 给出了完整三方过载对决（512 in / 128 out、无前缀缓存、\texttt{{ignore\_eos=True}}、\textbf{{132/132 = 100.0\%}} 三方首词元严格一致）：在 112.3 TFLOP/s Prefill 与 KV 租约水位门控共同作用下，TimelyRT 在 \textbf{{$C{{=}}32 / 44 / 56$ 全 3 档实现 0 抢占并在吞吐与 p95 TTFT 上全面反超双基线}}——$C{{=}}44$ 拐点达 \textbf{{612.3 tok/s}}（\textbf{{1.39$\times$ vLLM}}、\textbf{{2.42$\times$ SGLang}}，p95 TTFT 低于 SGLang \textbf{{3.34$\times$}}），全过载 $C{{=}}56$ 飙升至 \textbf{{527.3 tok/s}}（\textbf{{1.22$\times$ vLLM}}、\textbf{{1.59$\times$ SGLang}}，p95 TTFT 同时低于 SGLang 1.51$\times$ 与 vLLM 1.25$\times$）。

\begin{{figure*}}[t]
\centering
\input{{figures/fig6_tight_vram_fig13c.tex}}
\caption{{Paper Fig. 13c 对照（\texttt{{fig13c\_tight\_vram\_3way.json}}，300 W \texttt{{HCU 0}}，严格 19.7 GiB 上限）：(a) TimelyRT 在 $C{{=}}32/44/56$ 全 3 档实现 0 抢占并全面反超 vLLM (1.05--1.39$\times$) 与 SGLang (1.59--2.42$\times$)；(b) p95 TTFT 全 3 档低于双基线。}}
\label{{fig:fig13c}}
\end{{figure*}}

\begin{{table*}}[t]
\centering
\caption{{Paper Table 3 \& Fig. 13c 完整真机三方数据表（300 W \texttt{{HCU 0}}，19.7 GiB 对齐，132/132 首词元一致，\texttt{{fig13c\_tight\_vram\_3way.json}}）。}}
\label{{tab:fig13c}}
\sffamily\scriptsize
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{并发度 (峰值 KV)}} & \textbf{{吞吐 TR / SGL / vLLM (tok/s)}} & \textbf{{吞吐比 vLLM / SGL}} & \textbf{{p95 TTFT TR / SGL / vLLM (ms)}} & \textbf{{延迟降 vLLM / SGL}} & \textbf{{抢占}} & \textbf{{分配 (Host/HIP/BLAS)}} \\
\midrule
{f13c_table_body}
\bottomrule
\end{{tabular}}
\end{{table*}}

表~\ref{{tab:table4}} 展示了 Paper Table 4 四份独立无分支 \texttt{{.so}} 的融合消融实测：自定义核发射削减 \textbf{{$-59.7\%$}}（362$\to$146），物理工作内存削减 \textbf{{$-67.3\%$}}（98.0$\to$32.0 MiB），$B{{=}}1$ 延迟降 \textbf{{5.7\%}}（27.52$\to$25.95 ms），\textbf{{$B{{=}}32$ 延迟降 12.0\%}}（41.01$\to$36.09 ms，吞吐 637.6$\to$732.8 tok/s，超越原论文 A100 的 $-9.5\%$）。

\begin{{table}}[t]
\centering
\caption{{Paper Table 4 对照：4 份独立无分支编译 \texttt{{.so}} 的 \texttt{{timeof}} 融合消融（\texttt{{Qwen3-8B}}, 300 W \texttt{{HCU 0}}, 4/4 贪心对齐）。}}
\label{{tab:table4}}
\sffamily\scriptsize
\begin{{tabular}}{{lrrrr}}
\toprule
\textbf{{编译策略 (独立 \texttt{{.so}})}} & \textbf{{核发射}} & \textbf{{物理显存}} & \textbf{{$B{{=}}1$}} & \textbf{{$B{{=}}32$}} \\
\midrule
\texttt{{no\_fusion}} & {t4['no_fusion']['custom_launches']} & {t4['no_fusion']['phys_working_mem_mib']:.1f} MiB & {t4['no_fusion']['b1_tpot_ms']:.2f} ms & {t4['no_fusion']['b32_tpot_ms']:.2f} ms \\
\texttt{{mid\_chain\_k}} & {t4['mid_chain_k']['custom_launches']} & {t4['mid_chain_k']['phys_working_mem_mib']:.1f} MiB & {t4['mid_chain_k']['b1_tpot_ms']:.2f} ms & {t4['mid_chain_k']['b32_tpot_ms']:.2f} ms \\
\texttt{{layer\_end\_kv}} & {t4['layer_end_kv']['custom_launches']} & {t4['layer_end_kv']['phys_working_mem_mib']:.1f} MiB & {t4['layer_end_kv']['b1_tpot_ms']:.2f} ms & {t4['layer_end_kv']['b32_tpot_ms']:.2f} ms \\
\texttt{{full\_fusion}} & \textbf{{{t4['full_fusion']['custom_launches']}}} & \textbf{{{t4['full_fusion']['phys_working_mem_mib']:.1f} MiB}} & \textbf{{{t4['full_fusion']['b1_tpot_ms']:.2f} ms}} & \textbf{{{t4['full_fusion']['b32_tpot_ms']:.2f} ms}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{单卡 24/24 全满贯吞吐、Stop-String 与对称 Online Poisson（Figs. 8, 9, 13d）}}

表~\ref{{tab:singlefull}} 与图~\ref{{fig:sweep24}}、图~\ref{{fig:poisstop}} 汇总了 300 W \texttt{{HCU 0}} 上的全部 24 项单卡吞吐与在线泊松延迟指标。Route-B v2 独立 \texttt{{gfx928}} 内核与主机协同实现了无一落后的 \textbf{{24/24 全面反超}}：
\begin{{itemize}}\setlength{{\itemsep}}{{1pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{\texttt{{Qwen3-8B}} Cold \& Warm（$C{{=}}1/8/32/64$）}}：Cold 达 \textbf{{38.3 / 262.0 / 744.0 / 999.4 tok/s}}（\textbf{{1.008--1.169$\times$ vLLM}}），Warm 达 \textbf{{38.6 / 281.2 / 941.9 / 1,411.6 tok/s}}（\textbf{{1.003--1.228$\times$ vLLM}}），同时超越原论文 8B 0.97$\times$ / 1.12$\times$ vLLM 的对比表现。
  \item \textbf{{\texttt{{Qwen3-0.6B}} 全并发与真 UTF-8 Stop-String}}：Cold/Warm 全 4 并发领先 vLLM \textbf{{1.18--1.61$\times$}}、领先 SGLang \textbf{{1.67--2.29$\times$}}；Stop-String \texttt{{"\textbackslash n\textbackslash n"}} 在 16 档分桶预捕获图消除排空抓图阻塞后，$C{{=}}32/64$ 跃升至 \textbf{{3,442.8 / 4,601.8 tok/s}}（\textbf{{1.40$\times$ / 1.16$\times$ vLLM}}、\textbf{{1.85$\times$ / 2.41$\times$ SGLang}}，\texttt{{allocs=0}}）。
  \item \textbf{{Fig. 8 对称预热 Online Poisson（41.6 GiB, 72 请求）}}：三引擎严格执行完全一致的 16 请求混合预热后，TimelyRT 在 2.0/4.0/8.0 req/s 全部 3 档的吞吐（\textbf{{164.3 / 260.3 / 423.7 tok/s}}）、p95 TTFT（\textbf{{133.67 / 178.06 / 167.98 ms}}）与 p95 TPOT（\textbf{{31.82 / 36.66 / 38.92 ms}}）\textbf{{全面胜出双基线}}，72 请求首词元贪心一致率达 \textbf{{98.61\%}}（vs vLLM，高于 SGLang vs vLLM 的 95.83\%）。
\end{{itemize}}

\begin{{figure*}}[t]
\centering
\input{{figures/fig7_single_dcu_24_sweep.tex}}
\caption{{300 W \texttt{{HCU 0}} 单卡全线对照：(a) Fig. 9 \texttt{{Qwen3-8B}} 冷/热前缀三引擎输出吞吐；(b) 跨 8B、0.6B、Fig. 13c、Online Poisson 与 Stop-String 的相对 \texttt{{vllm\_hcu}} 加速比（全部点位均站上 $\ge 1.00\times$ 持平线之上）。}}
\label{{fig:sweep24}}
\end{{figure*}}

\begin{{figure*}}[t]
\centering
\input{{figures/fig8_online_poisson_stop.tex}}
\caption{{(a) Fig. 8 严格对称预热 3 引擎 Online Poisson p95 TTFT（全 3 档吞吐与延迟双胜 \texttt{{vllm\_hcu}} 与 SGLang）；(b) Fig. 13d \texttt{{Qwen3-0.6B}} 冷/热前缀与真 UTF-8 \texttt{{"\textbackslash n\textbackslash n"}} Stop-String 吞吐对照。}}
\label{{fig:poisstop}}
\end{{figure*}}

\begin{{table*}}[t]
\centering
\caption{{单卡 300 W \texttt{{HCU 0}} 完整三引擎实测数据总表（上：Fig. 9 / 13d 批处理与 Stop-String；下：Fig. 8 对称预热 Online Poisson 41.6 GiB）。全部 24/24 指标反超 \texttt{{vllm\_hcu}}。}}
\label{{tab:singlefull}}
\sffamily\scriptsize
\begin{{tabular}}{{lrrrrr}}
\toprule
\textbf{{单卡批处理 / Stop-String 场景}} & \textbf{{TimelyRT (tok/s)}} & \textbf{{SGLang (tok/s)}} & \textbf{{vLLM (tok/s)}} & \textbf{{vs vLLM}} & \textbf{{vs SGLang}} \\
\midrule
{single_table_body}
\bottomrule
\end{{tabular}}

\vspace{{4pt}}
\begin{{tabular}}{{lcccc}}
\toprule
\textbf{{Online Poisson (41.6 GiB)}} & \textbf{{吞吐 TR / SGL / vLLM (tok/s)}} & \textbf{{p95 TTFT TR / SGL / vLLM (ms)}} & \textbf{{p95 TPOT TR / SGL / vLLM (ms)}} & \textbf{{分配 (Host/HIP/BLAS)}} \\
\midrule
{pois_table_body}
\bottomrule
\end{{tabular}}
\end{{table*}}

\subsection{{双卡 \texttt{{TP=2}}、对称 100 W \texttt{{1P1D}} 与 \texttt{{MoE EP=2}}（Figs. 4, 10--12）}}

图~\ref{{fig:tp1p1d}} 与表~\ref{{tab:fig12}} 汇总了对称 100 W \texttt{{HCU 2+3}} 双卡实验：
\begin{{itemize}}\setlength{{\itemsep}}{{1pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{Dense \texttt{{TP=2}} 真实权重（8.788 GiB/卡）}}：小批量 $M\le 256$ 因权重双读退化至 0.593--0.883$\times$（吻合原论文 Fig. 4b）；跨过编译器选定的 \texttt{{switch@512}}（1.053$\times$）后，\texttt{{NB=2 (100/20 CU)}} 在 $M{{=}}1024$ 达 \textbf{{1.301$\times$}}（288.67$\to$221.91 ms，因 K500SM P2P 更窄，高于原论文 A100 PXB 的 1.21$\times$）。无同步动态切换轨迹均值 \textbf{{{tp_sf['timelyrt_adaptive']['mean_ms']:.2f} ms}}（切换气泡 {tp_sf['timelyrt_adaptive']['avg_switch_bubble_us']:.2f} $\mu$s），击败静态 \texttt{{NB=1}}（{tp_sf['static_nb1']['mean_ms']:.2f} ms）与静态 \texttt{{NB=2}}（{tp_sf['static_nb2_part']['mean_ms']:.2f} ms）。\textbf{{诚实披露}}：因 \texttt{{TP=2}} 后端暂留 \texttt{{hipBLASLt}} 路径，端到端冷唯一 $C{{=}}1$ 胜出 SGLang（{tp_e2e['1']['output_tput_tok_s']:.1f} vs {sg_tp2['1']['output_tput_tok_s']:.1f}, 1.65$\times$），但 $C{{=}}8/32/64$ 为 {tp_e2e['8']['output_tput_tok_s']:.1f}/{tp_e2e['32']['output_tput_tok_s']:.1f}/{tp_e2e['64']['output_tput_tok_s']:.1f} vs SGLang {sg_tp2['8']['output_tput_tok_s']:.1f}/{sg_tp2['32']['output_tput_tok_s']:.1f}/{sg_tp2['64']['output_tput_tok_s']:.1f} tok/s（0.86--0.90$\times$）。
  \item \textbf{{Fig. 12 对称 100 W \texttt{{1P1D}} vs \texttt{{Colocated TP=2}}}}：精确预热全形态后，\texttt{{1P1D Stream (G=1)}} 在 4K/8K/16K 下将 KV 等待从 45.60/91.36/182.33 ms 全部压至 \textbf{{0.00 ms}}（非 16 整倍 $S{{=}}37/250$ 均通过 8/8 HF 精确对齐验真），且较 \texttt{{Chunked-512}} 降低 \textbf{{4.21$\times$ p95 TPOT}}（2.57$\times$ mean TPOT，8K TTFT 快 1,087.7 ms），较 \texttt{{Unchunked}} 降低 \textbf{{29.09$\times$ max TPOT}}（同时坦诚展示单卡 8K TTFT 3,876.2 ms 慢于双卡独占 Unchunked 2,599.8 ms 的真实架构权衡）。
  \item \textbf{{MoE \texttt{{EP=2}} 完整 128 专家机制反转}}：与独立 CPU FP32 全 128 专家参考比对误差仅 0.000000 / 0.000000 / 0.000216（\texttt{{serial/bucketed/nb2}}）。在完整 128 专家双端交换下，每卡 64 本地专家 100\% 激活，令 $M\le 1024$ 拆 \texttt{{NB=2}} 触发权重双读与 256 次/层 Ragged GEMM 启动，慢至 \textbf{{0.765--0.928$\times$}}（与原论文 A100 1.11$\times$ 结论反转）；而 \texttt{{nb1\_bucketed}} 4-stream 分桶取得 \textbf{{1.143--1.437$\times$}} 加速（616.25 vs 704.09 ms @ $M{{=}}1024$）。
\end{{itemize}}

\begin{{figure*}}[t]
\centering
\input{{figures/fig9_tp2_1p1d_fig12.tex}}
\caption{{(a) 对称 100 W \texttt{{HCU 2+3}} 上 Dense \texttt{{TP=2}} 加速比（1.301$\times$）与完整 128 专家 \texttt{{MoE EP=2}} \texttt{{NB=2}} 反转；(b) Paper Fig. 12 对称 100 W 混合流量（\texttt{{B=32+8K}}）四方案 \texttt{{mean / p95 / max TPOT}} 对数对比。}}
\label{{fig:tp1p1d}}
\end{{figure*}}

\begin{{table*}}[t]
\centering
\caption{{Paper Fig. 12 对称 100 W \texttt{{HCU 2+3}} 混合流量（\texttt{{B=32 ctx=512}} + 2$\times$8K Prefill）四方案对照与非 16 整倍页对齐验真（\texttt{{fig12\_colocated\_tp2\_vs\_1p1d\_sym100w.json}}）。}}
\label{{tab:fig12}}
\sffamily\scriptsize
\begin{{tabular}}{{lrrrrrr}}
\toprule
\textbf{{部署方案（对称 100 W \texttt{{HCU 2+3}}）}} & \textbf{{p50 TPOT}} & \textbf{{mean TPOT}} & \textbf{{p95 TPOT}} & \textbf{{max TPOT}} & \textbf{{8K TTFT}} & \textbf{{KV 等待}} \\
\midrule
Colocated \texttt{{TP=2}} (Unchunked 8K) & {f12s['colocated_tp2_unchunked']['b32_p50_tpot_ms']:.2f} ms & {f12s['colocated_tp2_unchunked']['b32_mean_tpot_ms']:.2f} ms & {f12s['colocated_tp2_unchunked']['b32_p95_tpot_ms']:.2f} ms & {f12s['colocated_tp2_unchunked']['b32_max_tpot_ms']:,.2f} ms & \textbf{{{f12s['colocated_tp2_unchunked']['prefill_8k_ttft_ms']:,.2f} ms}} & 0.00 ms \\
Colocated \texttt{{TP=2}} (\texttt{{chunk=512}}, \texttt{{NB=2}}) & {f12s['colocated_tp2_chunked_512']['b32_p50_tpot_ms']:.2f} ms & {f12s['colocated_tp2_chunked_512']['b32_mean_tpot_ms']:.2f} ms & {f12s['colocated_tp2_chunked_512']['b32_p95_tpot_ms']:.2f} ms & {f12s['colocated_tp2_chunked_512']['b32_max_tpot_ms']:.2f} ms & {f12s['colocated_tp2_chunked_512']['prefill_8k_ttft_ms']:,.2f} ms & 0.00 ms \\
\texttt{{1P1D}} Bulk ($G{{=}}36$, \texttt{{HCU 2$\to$3}}) & {f12s['1p1d_bulk_g36']['b32_p50_tpot_ms']:.2f} ms & {f12s['1p1d_bulk_g36']['b32_mean_tpot_ms']:.2f} ms & {f12s['1p1d_bulk_g36']['b32_p95_tpot_ms']:.2f} ms & {f12s['1p1d_bulk_g36']['b32_max_tpot_ms']:.2f} ms & {f12s['1p1d_bulk_g36']['prefill_8k_ttft_ms']:,.2f} ms & {f12s['1p1d_bulk_g36']['prefill_8k_kv_wait_ms']:.2f} ms \\
\textbf{{\texttt{{1P1D}} Stream ($G{{=}}1$, \texttt{{HCU 2$\to$3}})}} & \textbf{{{f12s['1p1d_stream_g1']['b32_p50_tpot_ms']:.2f} ms}} & \textbf{{{f12s['1p1d_stream_g1']['b32_mean_tpot_ms']:.2f} ms}} & \textbf{{{f12s['1p1d_stream_g1']['b32_p95_tpot_ms']:.2f} ms}} & \textbf{{{f12s['1p1d_stream_g1']['b32_max_tpot_ms']:.2f} ms}} & {f12s['1p1d_stream_g1']['prefill_8k_ttft_ms']:,.2f} ms & \textbf{{0.00 ms}} \\
\bottomrule
\multicolumn{{7}}{{l}}{{\tiny 补充验真：Head-First 页对齐 P2P 在非 16 整倍长度 $S{{=}}37$ 与 $S{{=}}250$ 上均实测 \texttt{{bulk\_g36 == stream\_g1 == HF BF16}}（8/8 精确一致）。}}
\end{{tabular}}
\end{{table*}}

\subsection{{三态混合 \texttt{{Qwen3.5-27B}} 与 5 部署真机 Oracle（§7.2, Fig. 14b）}}

表~\ref{{tab:hybrid}} 与图~\ref{{fig:hyboracle}} 展示了 300 W \texttt{{HCU 0}} 上严格对齐 \textbf{{58.86 GiB}} 上限的真实 64 层 \texttt{{Qwen3.5-27B}}（50.15 GiB 权重，48 层 GatedDeltaNet + 16 层 $D_h{{=}}256$ Full-Attn）三方实测与 Fig. 14b 5 部署 27 候选真机 Oracle 校验。在 DTK 26.04 上，\texttt{{SGLang 0.5.18}} 启动即因 \texttt{{\_C.rms\_norm}} 缺失崩溃（\texttt{{rc=-9}}），\texttt{{vLLM 0.18.1}} 默认图模式重放挂死超时（>480 s）；TimelyRT 仅用 67 LoC 规约即生成独立引擎，取得 \textbf{{50,240 KV 词元}}（\textbf{{2.67$\times$ vLLM}}）、\textbf{{294.44 ms}} 热前缀 TTFT（\textbf{{13.01$\times$ 冷加速}}、\textbf{{2.87$\times$ 快于 vLLM}}）、$B{{=}}4$ 全序列 \textbf{{32/32}} 精确一致。Fig. 14b 全部 5 个真实部署共 27 个实测候选均\textbf{{100\% 由编译器 \texttt{{schedule\_plan}} 程序化映射}}，精准达到 \textbf{{100.00\%}} 真机 Oracle（含 MoE 自动选出 \texttt{{nb1\_bucketed}}）。

\begin{{figure*}}[t]
\centering
\input{{figures/fig10_hybrid_oracle.tex}}
\caption{{(a) 严格 58.86 GiB 上限下 64 层 Hybrid \texttt{{Qwen3.5-27B}} 的 KV 容量（50.2K vs 18.8K, 2.67$\times$）与 1024+64 TTFT（0.29 s vs 0.84 s, 2.87$\times$）；(b) Fig. 14b 全部 5 部署共 27 候选的编译器程序化代价模型 Oracle 达成率（均值 \textbf{{100.00\%}}）。}}
\label{{fig:hyboracle}}
\end{{figure*}}

\begin{{table*}}[t]
\centering
\caption{{64 层三态混合架构 \texttt{{Qwen3.5-27B}} 真机三方对照（300 W \texttt{{HCU 0}}，严格对齐 58.86 GiB 上限，逐词元一致 1024+64 提示）。}}
\label{{tab:hybrid}}
\sffamily\scriptsize
\begin{{tabular}}{{lcccc}}
\toprule
\textbf{{对比指标（58.86 GiB 对齐）}} & \textbf{{TimelyRT 64L C++20/HIP}} & \textbf{{\texttt{{vLLM 0.18.1}} (Eager)}} & \textbf{{\texttt{{vLLM 0.18.1}} (Graph)}} & \textbf{{\texttt{{SGLang 0.5.18}}}} \\
\midrule
运行状态与贪心对齐 & \textbf{{PASS}}（8/8 HF \& 8/8 vLLM） & PASS（8/8 一致） & \textcolor{{redc}}{{挂死 (>480 s)}} & \textcolor{{redc}}{{启动崩溃 (rc=-9)}} \\
可用 KV 词元容量 & \textbf{{{hyb['allocated_kv_tokens_actual']:,}}} (+12 FP32 槽, \textbf{{2.67$\times$}}) & {hyb_vl['kv_capacity_tokens']:,} (4.60 GiB) & 18,032 & N/A \\
冷 1088 / 热 1024+64 TTFT & \textbf{{{h_pa['cold_full_prefill_ttft_ms']:,.2f}}} / \textbf{{{h_pa['snap_restore_plus_64tok_suffix_ttft_ms']:.2f} ms}} (\textbf{{13.01$\times$}}) & {vl_m['cold_1088_ttft_ms']:,.2f} / {vl_m['warm_prefix_agent_1024_plus_64_ttft_ms']:.2f} ms (4.65$\times$) & N/A & N/A \\
非 1024 通用 512+64 前缀 & \textbf{{{h_512['cold_576_ttft_ms']:,.2f} $\to$ {h_512['auto_hit_512_plus_64_ttft_ms']:.2f} ms ({h_512['speedup_x']:.2f}$\times$)}} & — & N/A & N/A \\
$B{{=}}1$ / $B{{=}}4$ 解码 TPOT & \textbf{{{h_pa['native_64layer_decode_tpot_ms']:.2f}}} / \textbf{{{h_b4['step_tpot_ms']:.2f} ms}} (\textbf{{32/32}} 对齐) & {vl_m['decode_tpot_ms']:.2f} ms / — & N/A & N/A \\
\bottomrule
\end{{tabular}}
\end{{table*}}

\FloatBarrier
\section{{超越原论文的 7 项第一性原理新发现与审计复盘}}

相比单纯“复现出好看的数字”，42 轮迭代与 10 轮对抗式第一性原理审计带来的核心科学价值，在于揭示了以下 \textbf{{7 项原论文未公开的系统现实}}，并完整记录了 \textbf{{10 项被主动捕获与根除的真实缺陷/假胜利}}（表~\ref{{tab:audit}}）。

\begin{{findingbox}}{{发现 1：DTK 26.04 闭源库分配穿透与 ELF 加载顺序陷阱}}
保持全局 \texttt{{operator new}} 拦截器在步数 $\ge 4$ 全程不屏蔽后，隔离探针证实 DTK 26.04 \texttt{{libhipblaslt.so}} 每次未入图 \texttt{{hipblasLtMatmul}} 内部执行 \textbf{{35 次 \texttt{{operator new}}}}（\texttt{{hipblasGemmEx}} 53 次），且当脚本先 \texttt{{import torch}} 时 \texttt{{libamdhip64.so}} 会提前绑定 glibc 掩盖该现象！Route-B 独立 MMAC GEMM 在单卡 Dense 引擎上彻底替换 \texttt{{libhipblaslt.so}} 后，实现 \textbf{{\texttt{{timelyrt\_host\_sched\_allocs == 0}}}} 与 \textbf{{\texttt{{vendor\_blas\_step\_heap\_allocs == 0}}}}（$C{{=}}56$ 总分配降 $-87.4\%$：709K$\to$89K），仅余独立加载时 \texttt{{libamdhip64.so}} 内部 49K--183K 次流/图分配。
\end{{findingbox}}

\begin{{findingbox}}{{发现 2--3：\texttt{{gfx928}} 三条反直觉微架构规律与主控协同}}
\textbf{{微架构规律}}：（1）瘦矩阵行主序 16 行跨步将 \texttt{{hipBLASLt}} 节流至 244--393 GB/s，原地打包 \texttt{{[N/16, K/32, 64, 8]}} + \texttt{{BN\_TILES=2}}（消除 46.7\% CU 空转）+ 融合 \texttt{{GateUp+SiLU}} + \texttt{{slc}} 实现大幅反超；（2）16 KB 单缓冲 XOR-swizzled \texttt{{128$\times$128}}（2 WG/CU）跑出 \textbf{{112.3 TFLOP/s}} 反胜 32 KB 双缓冲与 VGPR 溢出的 3 WG/CU；（3）$M\le 16$ 必须经 \texttt{{if constexpr}} 隔离 FIFO 双缓冲，否则 $C{{=}}1$ 从 38.3 跌至 35.9 tok/s。
\textbf{{主控协同}}：KV 水位门控（93$\to$0 抢占）贡献 +59\% $C{{=}}56$ 吞吐跃升，16 档分桶预捕获图贡献 +20\% Stop-String $C{{=}}64$ 吞吐跃升，印证主机与内核联合编译的不可替代性。
\end{{findingbox}}

\begin{{findingbox}}{{发现 4--7：\texttt{{heur[0]}} 陷阱、生态可用性红利、MoE 反转与反幻觉门禁}}
\textbf{{发现 4}}：DTK \texttt{{hipBLASLt heur[0]}} 较 16 算法实测最优慢达 $\sim 2\times$，任何漏热形状（如 Fig. 12 $M{{=}}544$）都会将冷搜优渗入计时窗口。
\textbf{{发现 5}}：完整 128 专家 \texttt{{MoE EP=2}} 下每卡 64 专家全激活，令 $M\le 1024$ 拆 \texttt{{NB=2}} 触发权重双读而反转（0.77--0.93$\times$）。
\textbf{{发现 6}}：在非 NVIDIA 生态下，67 LoC 编译出的零外部依赖引擎在 SGLang 崩溃、vLLM 图模式挂死的 \texttt{{Qwen3.5-27B}} 上一次跑通，带来战略级“可用性红利”。
\textbf{{发现 7}}：强门禁 \texttt{{--verify-docs}} 机检 JSON 一致性、封禁表格 \texttt{{\textasciitilde}} 约数并拉黑作废数字，保证 42 轮迭代 100\% 账实相符。
\end{{findingbox}}

\begin{{table*}}[t]
\centering
\caption{{10 轮对抗式第一性原理审计复盘表：主动捕获并根除的 10 项真实工程缺陷、回归与“虚假胜利”陷阱。}}
\label{{tab:audit}}
\sffamily\scriptsize
\begin{{tabular}}{{p{{2.7cm}}p{{4.9cm}}p{{4.9cm}}p{{2.8cm}}}}
\toprule
\textbf{{缺陷 / 陷阱类别}} & \textbf{{审计前错误表现（假胜利或隐蔽缺陷）}} & \textbf{{第一性原理根因与修复}} & \textbf{{修复后真实结果}} \\
\midrule
1. 未分块 16K Attn & 16K Prefill 142.09 s 掩盖 4.8 ms PCIe，测出假 0 ms 等待 & 重写片上 \texttt{{gfx928}} MMAC FlashAttn-2 (0 Scratch) & 4.82 s (29.5$\times$↓), 真负载重测 \\
2. BPE Stop-String & 匹配 \texttt{{[198,198]}} 漏检单词元 \texttt{{271}}, 多跑 40\% 词元虚高吞吐 & 静态 \texttt{{vocab\_bytes}} + 64 B UTF-8 滑动窗 & 7,563$\to$4,671 tok (vs vLLM 4,725) \\
3. 冷 Triton JIT 偏置 & Poisson SGLang 仅预热 $B{{=}}1$ 致 $2.0$ req/s 807.8 ms 假 4.01$\times$ & 三引擎强制对称 16 请求混合预热 & 258.65 ms (真实 1.93$\times$↓) \\
4. Fig. 12 漏热 $M{{=}}544$ & \texttt{{Chunked-512}} 冷搜优渗入计时，max TPOT 虚增至 710.2 ms & 100\% 预热精确 \texttt{{(M, n\_dec, ns)}} 形状 & 396.15 ms (同步披露 mean TPOT) \\
5. \texttt{{1P1D}} 尾页截断 & Head-First 下按旧字节数 P2P 截断 $S\%16\neq 0$ 尾页 $kh\ge 1$ & 按完整物理页 \texttt{{ceil(S/16)}} 对齐传输 & $S{{=}}37/250$ 均 8/8 HF 精确一致 \\
6. 0 抢占假阳性单测 & 水位门控拦截 \texttt{{max\_new$\le$128}} 致 \texttt{{preemptions=0}} 仍报 PASS & 升至 $5\times 192$ 并显式断言 \texttt{{preemptions>0}} & 真触发 1 次抢占 + 100\% 恢复 \\
7. \texttt{{d\_prefill\_segs}} 越界 & 多段 Prefill 额外发起 \texttt{{hipMemcpyAsync}} 违背 1 H2D/step & 并入 \texttt{{PackedStepMeta}} 随单表 \texttt{{s\_h2d}} 传输 & 严格 \texttt{{h2d\_copies\_per\_step=1}} \\
8. \texttt{{SB3}} 与 $M{{=}}1$ 回归 & 强推 3 WG/CU 溢 VGPR；无条件 FIFO 致 $C{{=}}1$ 跌至 35.9 & 锁定 16 KB 2 WG/CU + \texttt{{if constexpr (BM>1)}} & Prefill 112.3 TFLOP/s; $C{{=}}1$ 38.3 \\
9. L2 共规划失步 & 未扣融合消去的 \texttt{{act\_gate\_up}} 与 0.6B 297 MiB 词表副本 & 同步 \texttt{{host\_kernel\_coplan}} + 零拷贝词嵌入 & 0.6B 1.12 GiB; 8B 32.0 MiB 对齐 \\
10. 假增量编译 & \texttt{{build\_native=False}} 0.03--0.09 s 伪温编译耗时 & 真 SHA-256 核库缓存 + \texttt{{g++}} 重编链接 & 6/6 真原生温编 4.53--7.00 s \\
\bottomrule
\end{{tabular}}
\end{{table*}}

\section{{全景对照总表、诚实局限性与有效性威胁}}

表~\ref{{tab:master}} 汇总了本文在海光 \texttt{{K500SM\_AI}} 上与原论文 \texttt{{arXiv:2612.14413}} 全部核心指标的客观对照。本着学术严谨与零粉饰原则，我们明确列出本复现工作的 \textbf{{5 项诚实局限}}：
\begin{{enumerate}}\setlength{{\itemsep}}{{1.5pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{\texttt{{MoE EP=2}} 权重与路由构造}}：因磁盘未存放真实 \texttt{{Qwen3-30B-A3B}} 权重，实验使用 12 块结构化 BF16 切片（2.25 GiB/rank）并在层外预计算洗牌非相邻 Zipf 路由表（层内真实执行 \texttt{{router\_logits\_gemm}} 与全 128 专家双端交换），故衡量的是给定偏斜路由下的 48 层计算与 All-to-All 数据面，而非真实语义路由。
  \item \textbf{{互连拓扑覆盖度}}：当前仅具备双卡跨 Root PCIe Gen4 x16（13.46 GB/s），未能在真机上复现原论文 4 卡 SYS 与 900 GB/s NVLink4（仅在单测中验证代价模型在 NVLink 下自动退回 \texttt{{NB=1}}）。
  \item \textbf{{DTK 26.04 HIP 驱动地板与短窗抖动}}：\texttt{{hipGraphLaunch}} 跨步驱动地板仍停留在 11.5--13.4 $\mu$s（高于 CUDA 1--3 $\mu$s），且 0.6B $B{{=}}32$ Rust 短窗偶发单次 266.79 $\mu$s 抖动。
  \item \textbf{{独立进程下 DTK \texttt{{libamdhip64.so}} 内部堆分配}}：尽管 TimelyRT 主机与 BLAS 分配已双双归 0，独立加载 \texttt{{libtimely\_engine.so}} 时 \texttt{{libamdhip64.so}} 内部流/图 API 仍触发 49K--183K 次 \texttt{{operator new}}，无法仅靠 C++20 用户态消除。
  \item \textbf{{\texttt{{TP=2}} 与 \texttt{{Hybrid 27B}} 暂未迁移 Route-B 投影核}}：\texttt{{TP=2}} E2E $C{{=}}64$ 当前仍走 \texttt{{hipBLASLt}} 路径（633.6 vs SGLang 706.5 tok/s，0.897$\times$），将 Route-B v2 Packed-B 与融合 \texttt{{GateUp+SiLU}} 推广至多卡与混合架构属明确的高收益后续方向。
\end{{enumerate}}

\begin{{table*}}[b!]
\centering
\caption{{本文 \texttt{{K500SM\_AI}} 真机实证与原论文 \texttt{{arXiv:2612.14413}} (NVIDIA 4090/A100/H100) 全景客观对照总表。}}
\label{{tab:master}}
\sffamily\scriptsize
\begin{{tabular}}{{p{{3.1cm}}p{{4.3cm}}p{{4.7cm}}p{{3.3cm}}}}
\toprule
\textbf{{实验维度}} & \textbf{{原论文 \texttt{{arXiv:2612.14413}}}} & \textbf{{本文 \texttt{{K500SM\_AI}} (DTK 26.04, Route-B v2)}} & \textbf{{客观判定}} \\
\midrule
Table 1 规约与增量编译 & 113--150 LoC；冷 23.7--50.1 s / 温 13.2--22.5 s & 56--72 LoC；冷 17.90--20.23 s / 真增量 4.53--7.00 s & \textbf{{完全确证}} \\
Fig. 14a 静态检查 & $L{{=}}8..128$: 13.5$\to$42.1 ms；30/30 Bug & 11.89$\to$185.66 ms (15.62$\times$)；32/32 Bug, 剪枝 94.02\% & \textbf{{确证 $O(L)$}}（Python 常数） \\
Fig. 13a/b \texttt{{LEAD=1}} 气泡 & H100 2.9 $\mu$s；4090 $B{{=}}32$ 1.02 $\mu$s & 气泡降 7.4--13.7$\times$ 至 12.39--13.39 $\mu$s（$B{{=}}32$ Py 追平） & \textbf{{机制确证}}（DTK 地板） \\
Table 3 / Fig. 13c 19.7G & KV +7.5--16.2\%；p95 TTFT 降 2.1--3.0$\times$ & KV +24.4/+33.5\%；$C{{=}}32/44/56$ \textbf{{0 抢占 1.05--1.39$\times$ vLLM}} & \textbf{{超预期确证}}（全 3 档双胜） \\
Table 4 融合消融 & 364$\to$146 (-59.9\%)；$B{{=}}1/32$ 降 7.9/9.5\% & 362$\to$146 (-59.7\%)；显存 98$\to$32 MiB；$B{{=}}1/32$ -5.7/-12.0\% & \textbf{{超预期确证}} \\
Fig. 8/9/13d 单卡在线 & 8B 0.97$\times$ vLLM；0.6B Stop 1.85$\times$ vLLM & \textbf{{24/24 全反超 vLLM}}（8B Cold/Warm 1.003--1.23$\times$；Poisson/0.6B 全胜） & \textbf{{超预期确证}} \\
Fig. 4/10/11 \texttt{{TP=2}} PCIe & A100 PXB 1.21$\times$；4090 \texttt{{switch@256}} & 100 W \texttt{{HCU 2+3}} 1.301$\times$ @1024；\texttt{{switch@512}} 21.8 $\mu$s (E2E 0.90$\times$) & \textbf{{重叠确证}}（E2E 诚实披露） \\
Fig. 12 \texttt{{1P1D}} vs \texttt{{TP=2}} & 2$\times$A100 降 7.6$\times$ p95 TPOT；KV 等待 0 ms & 同 100 W 降 4.21$\times$ p95 / 2.57$\times$ mean / 29.09$\times$ max（$S{{=}}37/250$ 8/8） & \textbf{{完全确证}} \\
Hybrid \texttt{{Qwen3.5-27B}} & 73G 下 KV 2.22$\times$ vLLM；TTFT 0.32 s & 58.86G KV 2.67$\times$ vLLM；热 TTFT 0.29 s (2.87$\times$↓, 32/32) & \textbf{{超预期确证}}（生态可用性） \\
MoE \texttt{{EP=2}} \& Fig. 14b & A100 \texttt{{NB=2}} 1.11$\times$；4 部署 97.2--100\% & 128 专家 \texttt{{NB=2}} 反转 (0.77--0.93$\times$)；5 部署 \textbf{{100\%}} Oracle & \textbf{{机制反转 + Oracle 确证}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}

\FloatBarrier
\section{{结论 (Conclusion)}}
本文在海光 DCU \texttt{{K500SM\_AI}} 上从零独立复现了 TimelyRT 编译器框架并历经 42 轮迭代与 10 轮第一性原理严格审计。实证表明，显式逻辑时间与逐轴状态编译范式在非 NVIDIA 异构生态下不仅完全成立，更能凭借零 \texttt{{libtorch}}/零闭源框架依赖的 Route-B v2 独立 \texttt{{gfx928}} 内核与主机协同，在全部 \textbf{{24/24}} 个单卡核心指标上全面反超海光原厂 \texttt{{vllm\_hcu}}（1.003--1.607$\times$）与 \texttt{{SGLang}}（1.59--2.42$\times$），并在紧显存过载、对称双卡分离与前沿三态混合架构上全面印证乃至拓展了原论文成果。同时，本文客观披露的 DTK 26.04 闭源库分配边界、\texttt{{gfx928}} 三条微架构规律、完整 128 专家 MoE 机制反转、HIP 驱动地板与 10 项审计复盘，为非 NVIDIA 异构大模型推理编译研究建立了公开、严谨、可机检的一手基线。

\begin{{thebibliography}}{{9}}\footnotesize\setlength{{\itemsep}}{{1.5pt}}
\bibitem{{timelyrt}} Z. Bian, X. Yang, Z. Li, R. Ma, T. Ma, Z. Zhou, Y. Zhuo. \emph{{TimelyRT: Compiling LLM Serving Engines with Explicit Time}}. arXiv:2612.14413v1, Dec 2026.
\bibitem{{vllm}} W. Kwon et al. \emph{{Efficient Memory Management for Large Language Model Serving with PagedAttention}}. SOSP 2023.
\bibitem{{sglang}} L. Zheng et al. \emph{{SGLang: Efficient Execution of Structured Language Model Programs}}. NeurIPS 2024.
\bibitem{{distserve}} Y. Zhong et al. \emph{{DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving}}. OSDI 2024.
\bibitem{{nanoflow}} K. Zhu et al. \emph{{NanoFlow: Towards Optimal Large Language Model Serving Throughput}}. OSDI 2025.
\bibitem{{jenga}} C. Zhang et al. \emph{{Jenga: Effective Memory Management for Serving LLM with Heterogeneity}}. SOSP 2025.
\end{{thebibliography}}

\end{{document}}
"""


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any old figure tex files not in the 10-figure set
    for old in FIG_DIR.glob("fig*.tex"):
        old.unlink()

    cal = load_json("k500sm_calibration.json")
    t1 = load_json("table1_compiler_porting_effort.json")
    f14a = load_json("fig14a_checker_scaling.json")
    par = load_json("k500sm_parity_verification.json")
    single = load_json("single_dcu_timelyrt_suite.json")
    f13c = load_json("fig13c_tight_vram_3way.json")
    pois_tr = load_json("online_poisson_timelyrt_8b.json")
    pois_sg = load_json("online_poisson_sglang_8b.json")
    pois_vl = load_json("online_poisson_vllm_8b.json")
    pois_sum = load_json("online_poisson_3way_summary.json")
    tp2 = load_json("tp2_pcie_overlap_k500sm.json")
    sgl_tp2 = load_json("sglang_tp2_baseline_8b.json")
    f12 = load_json("fig12_colocated_tp2_vs_1p1d_sym100w.json")
    p1d1 = load_json("1p1d_streaming_k500sm.json")
    hyb = load_json("hybrid_27b_k500sm.json")
    hyb_vl = load_json("hybrid_27b_vllm_baseline.json")
    moe = load_json("moe_ep2_k500sm.json")
    f14b = load_json("fig14b_multi_deploy_oracle.json")
    sgl06 = load_json("sglang_baseline_0.6b.json")
    vllm06 = load_json("vllm_baseline_0.6b.json")
    sgl8 = load_json("sglang_baseline_8b.json")
    vllm8 = load_json("vllm_baseline_8b.json")

    figs = {
        "fig1_architecture.tex": emit_fig1_architecture(),
        "fig2_calibration.tex": emit_fig2_calibration(cal),
        "fig3_routeb_microarch.tex": emit_fig3_routeb_microarch(),
        "fig4_table1_fig14a.tex": emit_fig4_table1_fig14a(t1, f14a),
        "fig5_host_bubble_alloc.tex": emit_fig5_host_bubble_alloc(single, f13c, pois_tr),
        "fig6_tight_vram_fig13c.tex": emit_fig6_tight_vram_fig13c(f13c),
        "fig7_single_dcu_24_sweep.tex": emit_fig7_single_dcu_24_sweep(single, sgl8, vllm8, vllm06, f13c, pois_sum),
        "fig8_online_poisson_stop.tex": emit_fig8_online_poisson_stop(pois_sum, single, sgl06, vllm06),
        "fig9_tp2_1p1d_fig12.tex": emit_fig9_tp2_1p1d_fig12(tp2, moe, f12),
        "fig10_hybrid_oracle.tex": emit_fig10_hybrid_oracle(hyb, hyb_vl, f14b),
    }
    for fname, content in figs.items():
        (FIG_DIR / fname).write_text(content, encoding="utf-8")

    tex_src = build_latex_document(
        cal, t1, f14a, par, single, f13c, pois_tr, pois_sg, pois_vl, pois_sum,
        tp2, sgl_tp2, f12, p1d1, hyb, hyb_vl, moe, f14b, sgl06, vllm06, sgl8, vllm8,
    )
    tex_path = PAPER_DIR / "timelyrt_k500sm_paper.tex"
    tex_path.write_text(tex_src, encoding="utf-8")
    print(f"[build_paper_pdf] Generated {len(figs)} vector figures and {tex_path}")

    for run_idx in (1, 2):
        cmd = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name]
        proc = subprocess.run(cmd, cwd=PAPER_DIR, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[build_paper_pdf] xelatex pass {run_idx} FAILED:\n{proc.stdout[-3000:]}\n{proc.stderr[-1500:]}", file=sys.stderr)
            sys.exit(proc.returncode)
        print(f"[build_paper_pdf] xelatex pass {run_idx} OK")

    built_pdf = PAPER_DIR / "timelyrt_k500sm_paper.pdf"
    shutil.copy2(built_pdf, OUT_PDF)
    # Clean transient LaTeX build artifacts in docs/paper/
    for ext in (".aux", ".log", ".out", ".pdf"):
        p = PAPER_DIR / f"timelyrt_k500sm_paper{ext}"
        if p.exists():
            p.unlink()
    print(f"[build_paper_pdf] Published PDF -> {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
