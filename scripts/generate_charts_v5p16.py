#!/usr/bin/env python3
"""Generate publication-quality DeepSeek-V4.1-Flash-1214 TPU v5p-16 charts directly from raw JSON results."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RES_V5P = REPO / "results" / "v5p-16"
RES_V7X8 = REPO / "results" / "v7x-8"
OUT = REPO / "assets" / "v5p-16"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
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
C_VLLM_MID = "#60a5fa"
C_VLLM_OPT = "#1d4ed8"
C_SGL_BASE = "#f59e0b"
C_SGL_M1 = "#fbbf24"
C_SGL_M2 = "#a3e635"
C_SGL_M3 = "#34d399"
C_SGL_M4 = "#10b981"
C_SGL_OPT = "#047857"


def load_case(root: Path, engine: str, cfg: str, suite: str, case: str) -> dict:
    p = root / engine / cfg / suite / f"{case}.json"
    if not p.exists():
        # baseline-dp16-ep16-cold and prefix-cache-radix store JSONs in config root
        p = root / engine / cfg / f"{case}.json"
    return json.loads(p.read_text())


def load_rep_stats(root: Path, engine: str, cfg: str, suite: str, case: str) -> tuple[float, float, float]:
    """Return (mean, mean - min, max - mean) for asymmetric min/max error bars."""
    base = root / engine / cfg
    vals = [load_case(root, engine, cfg, suite, case)["output_tok_s"]]
    for rep in ("rep2", "rep3"):
        p = base / "replicates" / rep / f"{case}.json"
        if p.exists():
            vals.append(json.loads(p.read_text())["output_tok_s"])
    m = statistics.mean(vals)
    return m, m - min(vals), max(vals) - m


def chart_01_throughput_scaling() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    concs = ["c=64", "c=256", "c=512 (1-wave)"]
    cases = ["isl1k_osl960_c64", "isl1k_osl960_c256", "isl1k_osl960_c512"]
    x = np.arange(len(concs))
    w = 0.20

    v_base = [load_case(RES_V5P, "vllm-torchtpu", "baseline-full-cold", "short_cold", c)["output_tok_s"] for c in cases]
    v_opt = [load_case(RES_V5P, "vllm-torchtpu", "optimized-v5p-champion", "short_cold", c)["output_tok_s"] for c in cases]
    s_base = [load_case(RES_V5P, "sglang-torchtpu", "baseline-dp16-ep16-cold", "short_cold", c)["output_tok_s"] for c in cases]
    s_opt = [load_case(RES_V5P, "sglang-torchtpu", "optimized-champion", "short_cold", c)["output_tok_s"] for c in cases]

    bars = [
        ax1.bar(x - 1.5 * w, v_base, w, label="vLLM Baseline (40L Cold)", color=C_VLLM_BASE, edgecolor="white"),
        ax1.bar(x - 0.5 * w, v_opt, w, label="vLLM Optimized (CED+DSpark+PC)", color=C_VLLM_OPT, edgecolor="white"),
        ax1.bar(x + 0.5 * w, s_base, w, label="SGLang Baseline (Cold)", color=C_SGL_BASE, edgecolor="white"),
        ax1.bar(x + 1.5 * w, s_opt, w, label="SGLang Optimized (INT8+Pallas+SC)", color=C_SGL_OPT, edgecolor="white"),
    ]
    for grp in bars:
        for b in grp:
            h = b.get_height()
            lbl = f"{h/1000:.2f}K" if h >= 1000 else f"{h:.0f}"
            ax1.text(b.get_x() + b.get_width() / 2, h + 130, lbl, ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(concs)
    ax1.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax1.set_title("ISL 1K / OSL 960 Throughput Scaling (16× TPU v5p)")
    ax1.set_ylim(0, max(s_opt) * 1.20)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3, loc="upper left")

    cases_b = ["isl512_osl256_c1", "isl512_osl256_c16", "isl512_osl256_c64", "isl512_osl256_c256"]
    labels_b = ["c=1", "c=16", "c=64", "c=256"]
    xb = np.arange(len(labels_b))
    vb = [load_case(RES_V5P, "vllm-torchtpu", "baseline-full-cold", "short_cold", c)["output_tok_s"] for c in cases_b]
    vo = [load_case(RES_V5P, "vllm-torchtpu", "optimized-v5p-champion", "short_cold", c)["output_tok_s"] for c in cases_b]
    sb = [load_case(RES_V5P, "sglang-torchtpu", "baseline-dp16-ep16-cold", "short_cold", c)["output_tok_s"] for c in cases_b]
    so = [load_case(RES_V5P, "sglang-torchtpu", "optimized-champion", "short_cold", c)["output_tok_s"] for c in cases_b]

    ax2.plot(xb, vb, "o--", color=C_VLLM_BASE, lw=2, ms=6, label="vLLM Baseline")
    ax2.plot(xb, vo, "o-", color=C_VLLM_OPT, lw=2.5, ms=7, label="vLLM Optimized")
    ax2.plot(xb, sb, "s--", color=C_SGL_BASE, lw=2, ms=6, label="SGLang Baseline")
    ax2.plot(xb, so, "s-", color=C_SGL_OPT, lw=2.5, ms=7, label="SGLang Optimized")
    for i in range(len(xb)):
        if i == 0:
            ax2.annotate(f"{vo[i]:,.0f}", (xb[i], vo[i]), textcoords="offset points", xytext=(14, -4), ha="left", fontsize=8.2, color=C_VLLM_OPT, fontweight="bold")
            ax2.annotate(f"{so[i]:,.0f}", (xb[i], so[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.2, color=C_SGL_OPT, fontweight="bold")
        elif i == 1:
            ax2.annotate(f"{vo[i]:,.0f}", (xb[i], vo[i]), textcoords="offset points", xytext=(16, -2), ha="left", fontsize=8.2, color=C_VLLM_OPT, fontweight="bold")
            ax2.annotate(f"{so[i]:,.0f}", (xb[i], so[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.2, color=C_SGL_OPT, fontweight="bold")
        else:
            ax2.annotate(f"{vo[i]:,.0f}", (xb[i], vo[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.2, color=C_VLLM_OPT, fontweight="bold")
            ax2.annotate(f"{so[i]:,.0f}", (xb[i], so[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.2, color=C_SGL_OPT, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax2.set_title("ISL 512 / OSL 256 Scaling (16× TPU v5p)")
    ax2.set_ylim(0, max(so) * 1.18)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, loc="upper left")

    fig.suptitle("DeepSeek-V4.1-Flash-1214 on Cloud TPU v5p-16 (DP=16/EP=16; vLLM MXFP4/FP8 vs. SGLang INT8 W8A8)", fontsize=12.4, fontweight="bold", y=1.02)
    fig.savefig(OUT / "01_vllm_vs_sglang_throughput_scaling.png")
    plt.close(fig)


def chart_02_optimization_progression() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.5))
    fig.subplots_adjust(wspace=0.24)

    v_steps = [
        ("vLLM\nBaseline", "baseline-full-cold", C_VLLM_BASE),
        ("vLLM +CED\n+DSpark", "ced-dspark-k5", C_VLLM_MID),
        ("vLLM\nOptimized", "optimized-v5p-champion", C_VLLM_OPT),
    ]
    s_steps = [
        ("SGLang\nBase (k=1)", "baseline-dp16-ep16-cold", C_SGL_BASE),
        ("SGLang\n+DSpark (FP4)", "dspark-k5", C_SGL_M1),
        ("SGLang INT8\nD+MoE (k=1)", "int8-dense-moe-code-arm", C_SGL_M2),
        ("SGLang +Pallas\n+SC (k=1)", "pallas-hc-sctopk", C_SGL_M3),
        ("SGLang INT8\n+Pal+DSpark", "int8-pallas-sc-dspark", C_SGL_M4),
        ("SGLang Opt.\n(+ZG+KV+bs4)", "optimized-champion", C_SGL_OPT),
    ]

    labels = [l for l, _, _ in v_steps] + [l for l, _, _ in s_steps]
    cols = [c for _, _, c in v_steps] + [c for _, _, c in s_steps]
    x = np.arange(len(labels))

    vals1 = (
        [load_case(RES_V5P, "vllm-torchtpu", cfg, "short_cold", "isl512_osl256_c1")["output_tok_s"] for _, cfg, _ in v_steps]
        + [load_case(RES_V5P, "sglang-torchtpu", cfg, "short_cold", "isl512_osl256_c1")["output_tok_s"] for _, cfg, _ in s_steps]
    )
    b1 = axes[0].bar(x, vals1, color=cols, edgecolor="white", width=0.66)
    for b in b1:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[0].axvline(2.5, color="#64748b", ls=":", lw=1.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.6, rotation=36, ha="right")
    axes[0].set_ylabel("Output Throughput (tok/s)")
    axes[0].set_title("Single-Request Speed (512/256, c=1)")
    axes[0].set_ylim(0, max(vals1) * 1.20)

    vals2 = (
        [load_case(RES_V5P, "vllm-torchtpu", cfg, "short_cold", "isl1k_osl960_c512")["output_tok_s"] for _, cfg, _ in v_steps]
        + [load_case(RES_V5P, "sglang-torchtpu", cfg, "short_cold", "isl1k_osl960_c512")["output_tok_s"] for _, cfg, _ in s_steps]
    )
    b2 = axes[1].bar(x, [v / 1000 for v in vals2], color=cols, edgecolor="white", width=0.66)
    for b in b2:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.14, f"{h:.2f}K", ha="center", va="bottom", fontsize=7.7, fontweight="bold")
    axes[1].axvline(2.5, color="#64748b", ls=":", lw=1.2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.6, rotation=36, ha="right")
    axes[1].set_ylabel("Output Throughput (K tok/s)")
    axes[1].set_title("Peak Throughput (1K/960, c=512 1-wave)")
    axes[1].set_ylim(0, max(vals2) / 1000 * 1.20)

    p3 = [
        ("vLLM Base.\n(Cold)", "vllm-torchtpu", "baseline-full-cold", "long_cold", "isl32k_osl256_c32", C_VLLM_BASE),
        ("vLLM +PC\n(40L)", "vllm-torchtpu", "prefix-cache-swa", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32", "#93c5fd"),
        ("vLLM +CED\n+DS (PC)", "vllm-torchtpu", "ced-dspark-k5", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32", C_VLLM_MID),
        ("vLLM Opt.\n(30.4K PC)", "vllm-torchtpu", "optimized-v5p-champion", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32", C_VLLM_OPT),
        ("SGL Base.\n(Cold)", "sglang-torchtpu", "baseline-dp16-ep16-cold", "long_cold", "isl32k_osl256_c32", C_SGL_BASE),
        ("SGL +Radix\n(30.4K PC)", "sglang-torchtpu", "prefix-cache-radix", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32", C_SGL_M1),
        ("SGL INT8+Pal\n(k=1, PC)", "sglang-torchtpu", "pallas-hc-sctopk", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32", C_SGL_M3),
        ("SGL Opt.\n(30.4K PC)", "sglang-torchtpu", "optimized-champion", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32", C_SGL_OPT),
    ]
    x3 = np.arange(len(p3))
    v3 = [load_case(RES_V5P, eng, cfg, st, cn)["output_tok_s"] for _, eng, cfg, st, cn, _ in p3]
    c3 = [c for *_, c in p3]
    b3 = axes[2].bar(x3, v3, color=c3, edgecolor="white", width=0.66)
    for b in b3:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 16, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[2].axvline(3.5, color="#64748b", ls=":", lw=1.2)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels([l for l, *_ in p3], fontsize=7.6, rotation=36, ha="right")
    axes[2].set_ylabel("Output Throughput (tok/s)")
    axes[2].set_title("32K Context (c=32, Cold → 30.4K Prefix Hit)")
    axes[2].set_ylim(0, max(v3) * 1.20)

    fig.suptitle("Optimization Progression Across Both Engines (16× TPU v5p)", fontsize=13.0, fontweight="bold", y=1.02)
    fig.savefig(OUT / "02_optimization_progression.png")
    plt.close(fig)


def chart_03_long_context_and_prefix() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    ctx_labels = ["32K", "64K", "128K"]
    ctx_cases = ["isl32k_osl256_c1", "isl64k_osl256_c1", "isl128k_osl256_c1"]
    x = np.arange(len(ctx_labels))
    w = 0.20

    vb = [load_case(RES_V5P, "vllm-torchtpu", "baseline-full-cold", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    vo = [load_case(RES_V5P, "vllm-torchtpu", "optimized-v5p-champion", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    sb = [load_case(RES_V5P, "sglang-torchtpu", "baseline-dp16-ep16-cold", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    so = [load_case(RES_V5P, "sglang-torchtpu", "optimized-champion", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]

    bars = [
        ax1.bar(x - 1.5 * w, vb, w, label="vLLM Baseline (40L Full)", color=C_VLLM_BASE, edgecolor="white"),
        ax1.bar(x - 0.5 * w, vo, w, label="vLLM Optimized (20L CED)", color=C_VLLM_OPT, edgecolor="white"),
        ax1.bar(x + 0.5 * w, sb, w, label="SGLang Baseline (Cold)", color=C_SGL_BASE, edgecolor="white"),
        ax1.bar(x + 1.5 * w, so, w, label="SGLang Optimized (INT8+Pallas+SC)", color=C_SGL_OPT, edgecolor="white"),
    ]
    for grp in bars:
        for b in grp:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 3.5, f"{h:.0f}s", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctx_labels)
    ax1.set_ylabel("Median TTFT (seconds, lower is better)")
    ax1.set_title("Cold Long-Context TTFT (c=1, 32K–128K)")
    ax1.set_ylim(0, max(vb) * 1.18)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3, loc="upper left")

    pc_cases = [
        ("Cold\n(0%)", "pc_isl32k_p0_hr0_c32"),
        ("16K pfx\n(100% hit)", "pc_isl32k_p16k_hr100_c32"),
        ("25.6K\n(50% hit)", "pc_isl32k_p25k6_hr50_c32"),
        ("25.6K\n(80% hit)", "pc_isl32k_p25k6_hr80_c32"),
        ("25.6K\n(100% hit)", "pc_isl32k_p25k6_hr100_c32"),
        ("30.4K\n(100% hit)", "pc_isl32k_p30k4_hr100_c32"),
    ]
    xp = np.arange(len(pc_cases))
    v_pc = [load_case(RES_V5P, "vllm-torchtpu", "optimized-v5p-champion", "prefix_sweep", c)["output_tok_s"] for _, c in pc_cases]
    s_pc = [load_case(RES_V5P, "sglang-torchtpu", "optimized-champion", "prefix_sweep", c)["output_tok_s"] for _, c in pc_cases]

    ax2.plot(xp, v_pc, "o-", color=C_VLLM_OPT, lw=2.5, ms=7, label="vLLM Optimized (20L CED + PC)")
    ax2.plot(xp, s_pc, "s-", color=C_SGL_OPT, lw=2.5, ms=7, label="SGLang Optimized (INT8 + Radix)")
    for i in range(len(xp)):
        if s_pc[i] >= v_pc[i]:
            dx_s = -14 if i == 4 else 0
            ax2.annotate(f"{v_pc[i]:,.0f}", (xp[i], v_pc[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.2, color=C_VLLM_OPT, fontweight="bold")
            ax2.annotate(f"{s_pc[i]:,.0f}", (xp[i], s_pc[i]), textcoords="offset points", xytext=(dx_s, 9), ha="center", fontsize=8.2, color=C_SGL_OPT, fontweight="bold")
        else:
            ax2.annotate(f"{v_pc[i]:,.0f}", (xp[i], v_pc[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.2, color=C_VLLM_OPT, fontweight="bold")
            ax2.annotate(f"{s_pc[i]:,.0f}", (xp[i], s_pc[i]), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8.2, color=C_SGL_OPT, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([l for l, _ in pc_cases], fontsize=8.3)
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax2.set_title("32K Context Prefix-Caching Sweep (c=32)")
    ax2.set_ylim(0, max(s_pc) * 1.18)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, loc="upper left")

    fig.suptitle("DeepSeek-V4.1-Flash-1214 Long-Context (32K–128K) & Prefix Caching on 16× TPU v5p", fontsize=12.8, fontweight="bold", y=1.02)
    fig.savefig(OUT / "03_long_context_ttft_and_prefix_cache.png")
    plt.close(fig)


def chart_04_pareto_and_cross_gen() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.3))

    pts = [
        ("c=1", "short_cold", "isl512_osl256_c1"),
        ("c=16", "short_cold", "isl512_osl256_c16"),
        ("c=64", "short_cold", "isl1k_osl960_c64"),
        ("c=256", "short_cold", "isl1k_osl960_c256"),
        ("c=512", "short_cold", "isl1k_osl960_c512"),
    ]
    series = [
        ("vLLM Baseline (40L)", "vllm-torchtpu", "baseline-full-cold", C_VLLM_BASE, "o--"),
        ("vLLM Optimized", "vllm-torchtpu", "optimized-v5p-champion", C_VLLM_OPT, "o-"),
        ("SGLang Baseline", "sglang-torchtpu", "baseline-dp16-ep16-cold", C_SGL_BASE, "s--"),
        ("SGLang Optimized", "sglang-torchtpu", "optimized-champion", C_SGL_OPT, "s-"),
    ]
    for label, eng, cfg, col, style in series:
        xs, ys, tags = [], [], []
        for tag, suite, cname in pts:
            d = load_case(RES_V5P, eng, cfg, suite, cname)
            xs.append(d["tpot_ms"]["p50"])
            ys.append(d["output_tok_s"] / 16.0)
            tags.append(tag)
        ax1.plot(xs, ys, style, color=col, lw=2.3 if style.endswith("-") and not style.endswith("--") else 1.6, ms=6.5, label=label)
        if "Optimized" in label:
            for x0, y0, t in zip(xs, ys, tags):
                dx, dy = 6, (7 if "SGLang" in label else -13)
                if t == "c=1" and "vLLM" in label:
                    dx, dy = 4, 8
                elif t == "c=16" and "vLLM" in label:
                    dx, dy = 8, -4
                elif t == "c=256" and "vLLM" in label:
                    dx, dy = -12, -15
                elif t == "c=512" and "vLLM" in label:
                    dx, dy = 6, 6
                ax1.annotate(t, (x0, y0), textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color=col, fontweight="bold")
    ax1.set_xlabel("Median TPOT (ms/token — lower is better)")
    ax1.set_ylabel("Per-Chip Output Throughput (tok/s/chip)")
    ax1.set_title("TPU v5p-16 Latency–Throughput Frontier")
    ax1.set_xlim(0, 170)
    ax1.set_ylim(0, 480)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4, loc="upper right")

    # Right panel: Cross-generation per-chip scaling (v5p-16 vs v7x-8, n=3 means with min/max error bars where available)
    cg_cases = [
        ("1K/960\nc=256", "short_cold", "isl1k_osl960_c256", False),
        ("1K/960\nc=512 (1-wave)", "short_cold", "isl1k_osl960_c512", True),
        ("32K 30.4K PC\nc=32", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32", True),
    ]
    xc = np.arange(len(cg_cases))
    w = 0.20

    def get_per_chip(root: Path, eng: str, cfg: str, suite: str, cname: str, chips: int, use_rep: bool) -> tuple[float, float, float]:
        if use_rep:
            m, lo, hi = load_rep_stats(root, eng, cfg, suite, cname)
            return m / chips, lo / chips, hi / chips
        v = load_case(root, eng, cfg, suite, cname)["output_tok_s"] / chips
        return v, 0.0, 0.0

    # Note: v7x-8 SGLang c=512 & pc32 single-run used matched protocol (n=512 / warmup=16), so plot single-run consistently across all 4 bars for exact protocol alignment
    v5_vl = [load_case(RES_V5P, "vllm-torchtpu", "optimized-v5p-champion", st, cn)["output_tok_s"] / 16.0 for _, st, cn, _ in cg_cases]
    v5_sg = [load_case(RES_V5P, "sglang-torchtpu", "optimized-champion", st, cn)["output_tok_s"] / 16.0 for _, st, cn, _ in cg_cases]
    v7_vl = [load_case(RES_V7X8, "vllm-torchtpu", "optimized-ced-dspark-pc", st, cn)["output_tok_s"] / 8.0 for _, st, cn, _ in cg_cases]
    v7_sg = [load_case(RES_V7X8, "sglang-torchtpu", "optimized-fused-ep-dspark", st, cn)["output_tok_s"] / 8.0 for _, st, cn, _ in cg_cases]

    b_cg = [
        ax2.bar(xc - 1.5 * w, v5_vl, w, label="v5p-16 vLLM (MXFP4/FP8)", color=C_VLLM_MID, edgecolor="white"),
        ax2.bar(xc - 0.5 * w, v5_sg, w, label="v5p-16 SGLang (INT8 W8A8)", color=C_SGL_M3, edgecolor="white"),
        ax2.bar(xc + 0.5 * w, v7_vl, w, label="v7x-8 vLLM (MXFP4/FP8)", color=C_VLLM_OPT, edgecolor="white"),
        ax2.bar(xc + 1.5 * w, v7_sg, w, label="v7x-8 SGLang (MXFP4/FP8)", color=C_SGL_OPT, edgecolor="white"),
    ]
    for grp in b_cg:
        for b in grp:
            h = b.get_height()
            lbl = f"{h:,.0f}" if h >= 100 else f"{h:.0f}"
            ax2.text(b.get_x() + b.get_width() / 2, h + 55, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([l for l, *_ in cg_cases])
    ax2.set_ylabel("Per-Chip Output Throughput (tok/s/chip)")
    ax2.set_title("Cross-Generation Per-Chip Scaling (v5p-16 vs. v7x-8)")
    ax2.set_ylim(0, max(v7_vl) * 1.18)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="upper right")

    fig.suptitle("TPU v5p-16 Efficiency Frontier & Cross-Generation Comparison (Single-Run Matched Protocol)", fontsize=12.6, fontweight="bold", y=1.02)
    fig.savefig(OUT / "04_tpot_vs_throughput_pareto_and_cross_gen.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_01_throughput_scaling()
    chart_02_optimization_progression()
    chart_03_long_context_and_prefix()
    chart_04_pareto_and_cross_gen()
    print("CHARTS_GENERATED:", sorted(p.name for p in OUT.glob("*.png")))
