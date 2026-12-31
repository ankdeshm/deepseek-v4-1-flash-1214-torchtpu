#!/usr/bin/env python3
"""Generate publication-quality DeepSeek-V4.1-Flash-1214 TPU v7x-16 charts directly from raw JSON results."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RES_V7X16 = REPO / "results" / "v7x-16"
RES_V7X8 = REPO / "results" / "v7x-8"
RES_V5P = REPO / "results" / "v5p-16"
OUT = REPO / "assets" / "v7x-16"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "#fcfcfd",
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
})

C_VLLM_BASE = "#94a3b8"
C_VLLM_DP32 = "#60a5fa"
C_VLLM_4X8 = "#1d4ed8"
C_SGL_BASE = "#f59e0b"
C_SGL_OPT = "#047857"


def load_case(root: Path, engine: str, cfg: str, suite: str, case: str) -> dict:
    p = root / engine / cfg / suite / f"{case}.json"
    if not p.exists():
        p = root / engine / cfg / f"{case}.json"
    return json.loads(p.read_text())


def load_rep(root: Path, engine: str, cfg: str, case: str) -> tuple[float, float, float]:
    vals = [json.loads((root / engine / cfg / "replicates" / f"{case}_r{i}.json").read_text())["output_tok_s"] for i in (1, 2, 3)]
    m = statistics.mean(vals)
    return m, m - min(vals), max(vals) - m


def chart_01_throughput_scaling() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.3))

    concs = ["c=64", "c=256", "c=512\n(1-wave)", "c=1024\n(2-wave)", "c=2048\n(1-wave)"]
    cases = [
        ("short_cold", "isl1k_osl960_c64"),
        ("short_cold", "isl1k_osl960_c256"),
        ("short_cold", "isl1k_osl960_c512"),
        ("scale_16chip", "isl1k_osl960_c1024"),
        ("scale_16chip", "isl1k_osl960_c2048"),
    ]
    x = np.arange(len(concs))
    w = 0.165

    vb = [load_case(RES_V7X16, "vllm-torchtpu", "dp32-ep32-baseline-cold", st, cn)["output_tok_s"] / 1000 for st, cn in cases]
    vd = [load_case(RES_V7X16, "vllm-torchtpu", "dp32-ep32-ced-dspark-opt", st, cn)["output_tok_s"] / 1000 for st, cn in cases]
    v4 = [load_case(RES_V7X16, "vllm-torchtpu", "fleet-4x-dp8-ep8-ced-dspark-opt", st, cn)["output_tok_s"] / 1000 for st, cn in cases]
    sb = [load_case(RES_V7X16, "sglang-torchtpu", "baseline-cold", st, cn)["output_tok_s"] / 1000 for st, cn in cases]
    so = [load_case(RES_V7X16, "sglang-torchtpu", "optimized-fused-ep-dspark", st, cn)["output_tok_s"] / 1000 for st, cn in cases]

    bars = [
        ax1.bar(x - 2 * w, vb, w, label="vLLM Base (DP=32)", color=C_VLLM_BASE, edgecolor="white"),
        ax1.bar(x - 1 * w, vd, w, label="vLLM Tuned (DP=32)", color=C_VLLM_DP32, edgecolor="white"),
        ax1.bar(x + 0 * w, v4, w, label="vLLM Opt (4× DP=8)", color=C_VLLM_4X8, edgecolor="white"),
        ax1.bar(x + 1 * w, sb, w, label="SGLang Base (4× DP=8)", color=C_SGL_BASE, edgecolor="white"),
        ax1.bar(x + 2 * w, so, w, label="SGLang Opt (4× DP=8)", color=C_SGL_OPT, edgecolor="white"),
    ]
    for grp_idx, grp in enumerate(bars):
        if grp_idx not in (2, 4):
            continue
        for b in grp:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.1f}K", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_VLLM_4X8 if grp_idx == 2 else C_SGL_OPT)
    ax1.set_xticks(x)
    ax1.set_xticklabels(concs, fontsize=9.0)
    ax1.set_ylabel("Aggregate Output Throughput (K tok/s)")
    ax1.set_title("ISL 1K / OSL 960 Scaling (16× TPU v7x)")
    ax1.set_ylim(0, max(v4) * 1.20)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="upper left")

    cases_b = [
        ("short_cold", "isl512_osl256_c1"),
        ("short_cold", "isl512_osl256_c16"),
        ("short_cold", "isl512_osl256_c64"),
        ("short_cold", "isl512_osl256_c256"),
        ("scale_16chip", "isl512_osl256_c1024"),
    ]
    labels_b = ["c=1", "c=16", "c=64", "c=256", "c=1024"]
    xb = np.arange(len(labels_b))
    v4b = [load_case(RES_V7X16, "vllm-torchtpu", "fleet-4x-dp8-ep8-ced-dspark-opt", st, cn)["output_tok_s"] / 1000 for st, cn in cases_b]
    vdb = [load_case(RES_V7X16, "vllm-torchtpu", "dp32-ep32-ced-dspark-opt", st, cn)["output_tok_s"] / 1000 for st, cn in cases_b]
    sob = [load_case(RES_V7X16, "sglang-torchtpu", "optimized-fused-ep-dspark", st, cn)["output_tok_s"] / 1000 for st, cn in cases_b]
    sbb = [load_case(RES_V7X16, "sglang-torchtpu", "baseline-cold", st, cn)["output_tok_s"] / 1000 for st, cn in cases_b]

    ax2.plot(xb, v4b, "o-", color=C_VLLM_4X8, lw=2.6, ms=7, label="vLLM Opt (4× DP=8)")
    ax2.plot(xb, vdb, "o--", color=C_VLLM_DP32, lw=2.0, ms=6, label="vLLM Tuned (DP=32)")
    ax2.plot(xb, sob, "s-", color=C_SGL_OPT, lw=2.6, ms=7, label="SGLang Opt (4× DP=8)")
    ax2.plot(xb, sbb, "s--", color=C_SGL_BASE, lw=1.8, ms=5.5, label="SGLang Base (4× DP=8)")
    for i in range(len(xb)):
        fmt4 = f"{v4b[i]*1000:.0f}" if v4b[i] < 1.0 else f"{v4b[i]:.1f}K"
        fmts = f"{sob[i]*1000:.0f}" if sob[i] < 1.0 else f"{sob[i]:.1f}K"
        if i == 0:
            ax2.annotate(fmt4, (xb[i], v4b[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.0, color=C_VLLM_4X8, fontweight="bold")
            ax2.annotate(fmts, (xb[i], sob[i]), textcoords="offset points", xytext=(16, 2), ha="left", fontsize=8.0, color=C_SGL_OPT, fontweight="bold")
        elif i == 1:
            ax2.annotate(fmt4, (xb[i], v4b[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.0, color=C_VLLM_4X8, fontweight="bold")
            ax2.annotate(fmts, (xb[i], sob[i]), textcoords="offset points", xytext=(14, -4), ha="left", fontsize=8.0, color=C_SGL_OPT, fontweight="bold")
        elif i == 4:
            ax2.annotate(fmts, (xb[i], sob[i]), textcoords="offset points", xytext=(-4, 9), ha="center", fontsize=8.0, color=C_SGL_OPT, fontweight="bold")
            ax2.annotate(fmt4, (xb[i], v4b[i]), textcoords="offset points", xytext=(-24, -14), ha="center", fontsize=8.0, color=C_VLLM_4X8, fontweight="bold")
        elif v4b[i] >= sob[i]:
            ax2.annotate(fmt4, (xb[i], v4b[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.0, color=C_VLLM_4X8, fontweight="bold")
            ax2.annotate(fmts, (xb[i], sob[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.0, color=C_SGL_OPT, fontweight="bold")
        else:
            ax2.annotate(fmts, (xb[i], sob[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.0, color=C_SGL_OPT, fontweight="bold")
            ax2.annotate(fmt4, (xb[i], v4b[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.0, color=C_VLLM_4X8, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("Aggregate Output Throughput (K tok/s)")
    ax2.set_title("ISL 512 / OSL 256 Scaling (16× TPU v7x)")
    ax2.set_ylim(0, max(sob) * 1.18)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3, loc="upper left")

    fig.suptitle("DeepSeek-V4.1-Flash-1214 on Cloud TPU v7x-16 (MXFP4 MoE + FP8 Dense, DSpark K=5)", fontsize=12.6, fontweight="bold", y=1.02)
    fig.savefig(OUT / "01_vllm_vs_sglang_throughput_scaling.png")
    plt.close(fig)


def chart_02_topology_ablation_and_replicates() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.3))

    # Left: Short-context n=3 replicates (2-wave c=512 & c=1024)
    short_reps = [("1K/960 c=512\n(2-wave, n=1024)", "isl1k_osl960_c512"), ("1K/960 c=1024\n(2-wave, n=2048)", "isl1k_osl960_c1024")]
    x1 = np.arange(len(short_reps))
    w = 0.24
    cfgs = [
        ("vLLM Tuned (DP=32)", "vllm-torchtpu", "dp32-ep32-ced-dspark-opt", C_VLLM_DP32),
        ("vLLM Opt (4× DP=8)", "vllm-torchtpu", "fleet-4x-dp8-ep8-ced-dspark-opt", C_VLLM_4X8),
        ("SGLang Opt (4× DP=8)", "sglang-torchtpu", "optimized-fused-ep-dspark", C_SGL_OPT),
    ]
    for idx, (lbl, eng, cfg, col) in enumerate(cfgs):
        ms, los, his = [], [], []
        for _, cn in short_reps:
            m, lo, hi = load_rep(RES_V7X16, eng, cfg, cn)
            ms.append(m / 1000); los.append(lo / 1000); his.append(hi / 1000)
        bars = ax1.bar(x1 + (idx - 1) * w, ms, w, yerr=[los, his], capsize=4, label=lbl, color=col, edgecolor="white", error_kw={"elinewidth": 1.3, "ecolor": "#1e293b"})
        for b, m, hi in zip(bars, ms, his):
            ax1.text(b.get_x() + b.get_width() / 2, m + hi + 1.0, f"{m:.1f}K", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([l for l, _ in short_reps])
    ax1.set_ylabel("Output Throughput (K tok/s, n=3 mean ± min/max)")
    ax1.set_title("Short-Context 2-Wave Replicates (n=3)")
    ax1.set_ylim(0, 56)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3, loc="upper left")

    # Right: Long-context 32K n=3 replicates (cold c=64 & 95% PC c=64)
    long_reps = [("32K Cold\nc=64 (n=128)", "isl32k_osl256_c64"), ("32K 30.4K PC (95%)\nc=64 (n=128)", "pc_isl32k_p30k4_hr100_c64")]
    x2 = np.arange(len(long_reps))
    for idx, (lbl, eng, cfg, col) in enumerate(cfgs):
        ms, los, his = [], [], []
        for _, cn in long_reps:
            m, lo, hi = load_rep(RES_V7X16, eng, cfg, cn)
            ms.append(m); los.append(lo); his.append(hi)
        bars = ax2.bar(x2 + (idx - 1) * w, ms, w, yerr=[los, his], capsize=4, label=lbl, color=col, edgecolor="white", error_kw={"elinewidth": 1.3, "ecolor": "#1e293b"})
        for b, m, hi in zip(bars, ms, his):
            ax2.text(b.get_x() + b.get_width() / 2, m + hi + 90, f"{m:,.0f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for l, _ in long_reps])
    ax2.set_ylabel("Output Throughput (tok/s, n=3 mean ± min/max)")
    ax2.set_title("Long-Context 32K Replicates (n=3)")
    ax2.set_ylim(0, 5400)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3, loc="upper left")

    fig.suptitle("Controlled Topology Comparison (4× DP=8/EP=8 vs. DP=32/EP=32) & Replicate Stability (16× TPU v7x)", fontsize=12.4, fontweight="bold", y=1.02)
    fig.savefig(OUT / "02_topology_ablation_and_replicates.png")
    plt.close(fig)


def chart_03_long_context_and_prefix() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.3))

    ctx_labels = ["32K", "64K", "128K"]
    ctx_cases = ["isl32k_osl256_c1", "isl64k_osl256_c1", "isl128k_osl256_c1"]
    x = np.arange(len(ctx_labels))
    w = 0.165

    vb = [load_case(RES_V7X16, "vllm-torchtpu", "dp32-ep32-baseline-cold", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    vd = [load_case(RES_V7X16, "vllm-torchtpu", "dp32-ep32-ced-dspark-opt", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    v4 = [load_case(RES_V7X16, "vllm-torchtpu", "fleet-4x-dp8-ep8-ced-dspark-opt", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    sb = [load_case(RES_V7X16, "sglang-torchtpu", "baseline-cold", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    so = [load_case(RES_V7X16, "sglang-torchtpu", "optimized-fused-ep-dspark", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]

    bars = [
        ax1.bar(x - 2 * w, vb, w, label="vLLM Base (40L DP=32)", color=C_VLLM_BASE, edgecolor="white"),
        ax1.bar(x - 1 * w, vd, w, label="vLLM CED (DP=32)", color=C_VLLM_DP32, edgecolor="white"),
        ax1.bar(x + 0 * w, v4, w, label="vLLM CED (4× DP=8)", color=C_VLLM_4X8, edgecolor="white"),
        ax1.bar(x + 1 * w, sb, w, label="SGLang Base (40L)", color=C_SGL_BASE, edgecolor="white"),
        ax1.bar(x + 2 * w, so, w, label="SGLang Opt (40L)", color=C_SGL_OPT, edgecolor="white"),
    ]
    for grp_idx, grp in enumerate(bars):
        for b in grp:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}s", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctx_labels)
    ax1.set_ylabel("Median TTFT (seconds — lower is better)")
    ax1.set_title("Cold Long-Context TTFT (c=1, 32K–128K)")
    ax1.set_ylim(0, max(vb + sb) * 1.18)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="upper left")

    pc_cases = [
        ("Cold\n(0%)", "pc_isl32k_p0_hr0_c32"),
        ("16K\n(100%)", "pc_isl32k_p16k_hr100_c32"),
        ("25.6K\n(50%)", "pc_isl32k_p25k6_hr50_c32"),
        ("25.6K\n(80%)", "pc_isl32k_p25k6_hr80_c32"),
        ("25.6K\n(100%)", "pc_isl32k_p25k6_hr100_c32"),
        ("30.4K\n(100%)", "pc_isl32k_p30k4_hr100_c32"),
    ]
    xp = np.arange(len(pc_cases))
    v4_pc = [load_case(RES_V7X16, "vllm-torchtpu", "fleet-4x-dp8-ep8-ced-dspark-opt", "prefix_sweep", c)["output_tok_s"] for _, c in pc_cases]
    vd_pc = [load_case(RES_V7X16, "vllm-torchtpu", "dp32-ep32-ced-dspark-opt", "prefix_sweep", c)["output_tok_s"] for _, c in pc_cases]
    sg_pc = [load_case(RES_V7X16, "sglang-torchtpu", "optimized-fused-ep-dspark", "prefix_sweep", c)["output_tok_s"] for _, c in pc_cases]

    ax2.plot(xp, v4_pc, "o-", color=C_VLLM_4X8, lw=2.6, ms=7, label="vLLM Opt (4× DP=8, CED+PC)")
    ax2.plot(xp, sg_pc, "s-", color=C_SGL_OPT, lw=2.4, ms=7, label="SGLang Opt (4× DP=8, Radix)")
    ax2.plot(xp, vd_pc, "^--", color=C_VLLM_DP32, lw=2.0, ms=6, label="vLLM Tuned (DP=32, CED+PC)")
    for i in range(len(xp)):
        dy_v = 11 if i == 4 else 9
        dx_v = -10 if i == 4 else 0
        ax2.annotate(f"{v4_pc[i]:,.0f}", (xp[i], v4_pc[i]), textcoords="offset points", xytext=(dx_v, dy_v), ha="center", fontsize=8.0, color=C_VLLM_4X8, fontweight="bold")
        if i == 0:
            ax2.annotate(f"{sg_pc[i]:,.0f}", (xp[i], sg_pc[i]), textcoords="offset points", xytext=(14, -4), ha="left", fontsize=8.0, color=C_SGL_OPT, fontweight="bold")
        elif i == 2:
            ax2.annotate(f"{sg_pc[i]:,.0f}", (xp[i], sg_pc[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.0, color=C_SGL_OPT, fontweight="bold")
        elif i == 3:
            ax2.annotate(f"{sg_pc[i]:,.0f}", (xp[i], sg_pc[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.0, color=C_SGL_OPT, fontweight="bold")
        else:
            ax2.annotate(f"{sg_pc[i]:,.0f}", (xp[i], sg_pc[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.0, color=C_SGL_OPT, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([l for l, _ in pc_cases], fontsize=8.4)
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax2.set_title("32K Context Prefix-Caching Sweep (c=32)")
    ax2.set_ylim(0, max(v4_pc) * 1.18)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2, loc="upper left")

    fig.suptitle("DeepSeek-V4.1-Flash-1214 Long-Context (32K–128K) & Prefix Caching on 16× TPU v7x", fontsize=12.6, fontweight="bold", y=1.02)
    fig.savefig(OUT / "03_long_context_ttft_and_prefix_cache.png")
    plt.close(fig)


def chart_04_pareto_and_3topology_scaling() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.5))

    # Left panel: Single uniform shape (ISL 1K / OSL 960) across all 5 concurrencies including c=256 2-wave dip
    pts = [
        ("c=64", "short_cold", "isl1k_osl960_c64"),
        ("c=256\n(2-wave)", "short_cold", "isl1k_osl960_c256"),
        ("c=512*\n(1-wave)", "short_cold", "isl1k_osl960_c512"),
        ("c=1024\n(2-wave)", "scale_16chip", "isl1k_osl960_c1024"),
        ("c=2048\n(1-wave)", "scale_16chip", "isl1k_osl960_c2048"),
    ]
    series = [
        ("vLLM Base (DP=32)", "vllm-torchtpu", "dp32-ep32-baseline-cold", C_VLLM_BASE, "o--"),
        ("vLLM Tuned (DP=32)", "vllm-torchtpu", "dp32-ep32-ced-dspark-opt", C_VLLM_DP32, "^--"),
        ("vLLM Opt (4× DP=8)", "vllm-torchtpu", "fleet-4x-dp8-ep8-ced-dspark-opt", C_VLLM_4X8, "o-"),
        ("SGLang Opt (4× DP=8)", "sglang-torchtpu", "optimized-fused-ep-dspark", C_SGL_OPT, "s-"),
    ]
    for label, eng, cfg, col, style in series:
        xs, ys, tags = [], [], []
        for tag, st, cn in pts:
            d = load_case(RES_V7X16, eng, cfg, st, cn)
            xs.append(d["tpot_ms"]["p50"])
            ys.append(d["output_tok_s"] / 16.0)
            tags.append(tag.split("\n")[0])
        lw = 2.5 if style.endswith("-") and not style.endswith("--") else 1.5
        ax1.plot(xs, ys, style, color=col, lw=lw, ms=6.8, label=label)
        if "Opt (4× DP=8)" in label:
            for x0, y0, t in zip(xs, ys, tags):
                if "vLLM" in label:
                    off = {
                        "c=64": (-4, 10),
                        "c=256": (9, -11),
                        "c=512*": (8, 6),
                        "c=1024": (9, -10),
                        "c=2048": (9, 6),
                    }[t]
                else:
                    off = {
                        "c=64": (9, -4),
                        "c=256": (-40, 2),
                        "c=512*": (-42, 4),
                        "c=1024": (9, -13),
                        "c=2048": (9, 4),
                    }[t]
                ax1.annotate(t, (x0, y0), textcoords="offset points", xytext=off, fontsize=7.8, color=col, fontweight="bold")
    ax1.set_xlabel("Median TPOT (ms/token — lower is better)")
    ax1.set_ylabel("Per-Chip Output Throughput (tok/s/chip)")
    ax1.set_title("TPU v7x-16 ISL 1K / OSL 960 Frontier (incl. c=256 2-wave dip)")
    ax1.set_xlim(0, 68)
    ax1.set_ylim(0, 3550)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.1, loc="upper right")

    # Right panel: 3-Topology Per-Chip Scaling at MATCHED per-chip concurrency between v7x-8 & v7x-16
    # (64 req/chip on 1K/960: v7x-8 c=512 vs v7x-16 c=1024; 4 req/chip on 32K: v7x-8 c=32 vs v7x-16 c=64)
    group_labels = [
        "1K/960 Saturation\n(v7x: 64/ch | v5p: 32/ch)",
        "32K Cold\n(v7x: 4/ch | v5p: 2/ch)",
        "32K 30.4K PC\n(v7x: 4/ch | v5p: 2/ch)",
    ]
    xc = np.arange(len(group_labels))
    w = 0.135
    bars_spec = [
        ("v5p-16 vLLM", RES_V5P, "vllm-torchtpu", "optimized-v5p-champion", 16.0, "#93c5fd",
         [("short_cold", "isl1k_osl960_c512"), ("long_cold", "isl32k_osl256_c32"), ("prefix_sweep", "pc_isl32k_p30k4_hr100_c32")]),
        ("v5p-16 SGLang", RES_V5P, "sglang-torchtpu", "optimized-champion", 16.0, "#6ee7b7",
         [("short_cold", "isl1k_osl960_c512"), ("long_cold", "isl32k_osl256_c32"), ("prefix_sweep", "pc_isl32k_p30k4_hr100_c32")]),
        ("v7x-8 vLLM", RES_V7X8, "vllm-torchtpu", "optimized-ced-dspark-pc", 8.0, "#3b82f6",
         [("short_cold", "isl1k_osl960_c512"), ("long_cold", "isl32k_osl256_c32"), ("prefix_sweep", "pc_isl32k_p30k4_hr100_c32")]),
        ("v7x-8 SGLang", RES_V7X8, "sglang-torchtpu", "optimized-fused-ep-dspark", 8.0, "#10b981",
         [("short_cold", "isl1k_osl960_c512"), ("long_cold", "isl32k_osl256_c32"), ("prefix_sweep", "pc_isl32k_p30k4_hr100_c32")]),
        ("v7x-16 vLLM", RES_V7X16, "vllm-torchtpu", "fleet-4x-dp8-ep8-ced-dspark-opt", 16.0, C_VLLM_4X8,
         [("scale_16chip", "isl1k_osl960_c1024"), ("scale_16chip", "isl32k_osl256_c64"), ("scale_16chip", "pc_isl32k_p30k4_hr100_c64")]),
        ("v7x-16 SGLang", RES_V7X16, "sglang-torchtpu", "optimized-fused-ep-dspark", 16.0, C_SGL_OPT,
         [("scale_16chip", "isl1k_osl960_c1024"), ("scale_16chip", "isl32k_osl256_c64"), ("scale_16chip", "pc_isl32k_p30k4_hr100_c64")]),
    ]
    for idx, (lbl, root, eng, cfg, chips, col, case_list) in enumerate(bars_spec):
        ys = [load_case(root, eng, cfg, st, cn)["output_tok_s"] / chips for st, cn in case_list]
        offset = (idx - 2.5) * w
        bs = ax2.bar(xc + offset, ys, w, label=lbl, color=col, edgecolor="white")
        for b in bs:
            h = b.get_height()
            txt = f"{h/1000:.1f}K" if h >= 1000 else f"{h:.0f}"
            ax2.text(b.get_x() + b.get_width() / 2, h * 1.12, txt, ha="center", va="bottom", fontsize=6.8, fontweight="bold", rotation=90)
    ax2.set_yscale("log")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(group_labels, fontsize=8.5)
    ax2.set_xlabel("Slice concurrency — v7x-8: c=512/32/32 | v7x-16: c=1024/64/64 | v5p-16: c=512/32/32", fontsize=8.3)
    ax2.set_ylabel("Per-Chip Output Throughput (tok/s/chip, log scale)")
    ax2.set_title("3-Topology Per-Chip Scaling (Matched v7x Per-Chip Concurrency)")
    ax2.set_ylim(3, 18000)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6, ncol=2, loc="upper right")

    fig.suptitle("TPU v7x-16 Efficiency Frontier & 3-Topology Per-Chip Scaling", fontsize=12.4, fontweight="bold", y=1.02)
    fig.savefig(OUT / "04_tpot_pareto_and_3topology_scaling.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_01_throughput_scaling()
    chart_02_topology_ablation_and_replicates()
    chart_03_long_context_and_prefix()
    chart_04_pareto_and_3topology_scaling()
    print("CHARTS_GENERATED:", sorted(p.name for p in OUT.glob("*.png")))
