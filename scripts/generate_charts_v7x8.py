#!/usr/bin/env python3
"""Generate publication-quality DeepSeek-V4.1-Flash-1214 TPU v7x-8 charts directly from raw JSON results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results" / "v7x-8"
OUT = REPO / "assets" / "v7x-8"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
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
C_VLLM_OPT = "#1d4ed8"
C_SGL_BASE = "#f59e0b"
C_SGL_OPT = "#059669"
C_VLLM_MID = "#60a5fa"
C_SGL_M1 = "#fbbf24"
C_SGL_M2 = "#34d399"


def load_case(engine: str, cfg: str, suite: str, case: str) -> dict:
    p = RES / engine / cfg / suite / f"{case}.json"
    return json.loads(p.read_text())


def chart_01_throughput_scaling() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    concs = ["c=64", "c=256", "c=512 (1-wave)"]
    cases = ["isl1k_osl960_c64", "isl1k_osl960_c256", "isl1k_osl960_c512"]
    x = np.arange(len(concs))
    w = 0.20

    v_base = [load_case("vllm-torchtpu", "baseline-full-cold", "short_cold", c)["output_tok_s"] for c in cases]
    v_opt = [load_case("vllm-torchtpu", "optimized-ced-dspark-pc", "short_cold", c)["output_tok_s"] for c in cases]
    s_base = [load_case("sglang-torchtpu", "baseline-cold", "short_cold", c)["output_tok_s"] for c in cases]
    s_opt = [load_case("sglang-torchtpu", "optimized-fused-ep-dspark", "short_cold", c)["output_tok_s"] for c in cases]

    bars = [
        ax1.bar(x - 1.5 * w, v_base, w, label="vLLM Baseline (40L Cold)", color=C_VLLM_BASE, edgecolor="white"),
        ax1.bar(x - 0.5 * w, v_opt, w, label="vLLM Optimized (CED+DSpark+PC)", color=C_VLLM_OPT, edgecolor="white"),
        ax1.bar(x + 0.5 * w, s_base, w, label="SGLang Baseline (Cold)", color=C_SGL_BASE, edgecolor="white"),
        ax1.bar(x + 1.5 * w, s_opt, w, label="SGLang Optimized (Fused EP+DSpark)", color=C_SGL_OPT, edgecolor="white"),
    ]
    for group in bars:
        for b in group:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 380, f"{h/1000:.1f}K", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(concs)
    ax1.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax1.set_title("ISL 1K / OSL 960 Throughput Scaling (8× TPU v7x)")
    ax1.set_ylim(0, max(v_opt) * 1.18)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5, loc="upper left")

    cases_b = ["isl512_osl256_c1", "isl512_osl256_c16", "isl512_osl256_c64", "isl512_osl256_c256"]
    labels_b = ["c=1", "c=16", "c=64", "c=256"]
    xb = np.arange(len(labels_b))
    vb = [load_case("vllm-torchtpu", "baseline-full-cold", "short_cold", c)["output_tok_s"] for c in cases_b]
    vo = [load_case("vllm-torchtpu", "optimized-ced-dspark-pc", "short_cold", c)["output_tok_s"] for c in cases_b]
    sb = [load_case("sglang-torchtpu", "baseline-cold", "short_cold", c)["output_tok_s"] for c in cases_b]
    so = [load_case("sglang-torchtpu", "optimized-fused-ep-dspark", "short_cold", c)["output_tok_s"] for c in cases_b]

    ax2.plot(xb, vb, "o--", color=C_VLLM_BASE, lw=2, ms=6, label="vLLM Baseline")
    ax2.plot(xb, vo, "o-", color=C_VLLM_OPT, lw=2.5, ms=7, label="vLLM Optimized")
    ax2.plot(xb, sb, "s--", color=C_SGL_BASE, lw=2, ms=6, label="SGLang Baseline")
    ax2.plot(xb, so, "s-", color=C_SGL_OPT, lw=2.5, ms=7, label="SGLang Optimized")
    for i in range(len(xb)):
        if i == 0:
            ax2.annotate(f"{vo[i]:,.0f}", (xb[i], vo[i]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.5, color=C_VLLM_OPT, fontweight="bold")
            ax2.annotate(f"{so[i]:,.0f}", (xb[i], so[i]), textcoords="offset points", xytext=(20, 3), ha="left", fontsize=8.5, color=C_SGL_OPT, fontweight="bold")
        elif i == 1:
            ax2.annotate(f"{vo[i]:,.0f}", (xb[i], vo[i]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.5, color=C_VLLM_OPT, fontweight="bold")
            ax2.annotate(f"{so[i]:,.0f}", (xb[i], so[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color=C_SGL_OPT, fontweight="bold")
        else:
            ax2.annotate(f"{vo[i]:,.0f}", (xb[i], vo[i]), textcoords="offset points", xytext=(0, 9 if i != 3 else -15), ha="center", fontsize=8.5, color=C_VLLM_OPT, fontweight="bold")
            ax2.annotate(f"{so[i]:,.0f}", (xb[i], so[i]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color=C_SGL_OPT, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax2.set_title("ISL 512 / OSL 256 Scaling (8× TPU v7x)")
    ax2.set_ylim(0, max(so) * 1.18)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.6, loc="upper left")

    fig.suptitle("DeepSeek-V4.1-Flash-1214 on Cloud TPU v7x-8 (MXFP4 MoE + FP8 Dense; vLLM FP8 KV / SGLang BF16 KV)", fontsize=12.8, fontweight="bold", y=1.02)
    fig.savefig(OUT / "01_vllm_vs_sglang_throughput_scaling.png")
    plt.close(fig)


def chart_02_optimization_progression() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    v_steps = [
        ("vLLM Baseline\n(40L Cold)", "baseline-full-cold", C_VLLM_BASE),
        ("vLLM +CED\n+DSpark (no PC)", "ced-dspark-k5", C_VLLM_MID),
        ("vLLM Optimized\n(+PC & Tuning)", "optimized-ced-dspark-pc", C_VLLM_OPT),
    ]
    s_steps = [
        ("SGLang Baseline\n(Cold)", "baseline-cold", C_SGL_BASE),
        ("SGLang +Radix\n+SWA Replay", "radix-swa-replay", C_SGL_M1),
        ("SGLang +DSpark\n(K=5)", "dspark-k5", C_SGL_M2),
        ("SGLang Optimized\n(+Fused EP FP4)", "optimized-fused-ep-dspark", C_SGL_OPT),
    ]

    labels = [l for l, _, _ in v_steps] + [l for l, _, _ in s_steps]
    vals = (
        [load_case("vllm-torchtpu", cfg, "short_cold", "isl512_osl256_c1")["output_tok_s"] for _, cfg, _ in v_steps]
        + [load_case("sglang-torchtpu", cfg, "short_cold", "isl512_osl256_c1")["output_tok_s"] for _, cfg, _ in s_steps]
    )
    cols = [c for _, _, c in v_steps] + [c for _, _, c in s_steps]
    x = np.arange(len(labels))
    b1 = axes[0].bar(x, vals, color=cols, edgecolor="white", width=0.64)
    for b in b1:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 4, f"{h:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].axvline(2.5, color="#64748b", ls=":", lw=1.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.9, rotation=28, ha="right")
    axes[0].set_ylabel("Output Throughput (tok/s)")
    axes[0].set_title("Single-Request Speed (512/256, c=1)")
    axes[0].set_ylim(0, max(vals) * 1.18)

    vals2 = (
        [load_case("vllm-torchtpu", cfg, "short_cold", "isl1k_osl960_c512")["output_tok_s"] for _, cfg, _ in v_steps]
        + [load_case("sglang-torchtpu", cfg, "short_cold", "isl1k_osl960_c512")["output_tok_s"] for _, cfg, _ in s_steps]
    )
    b2 = axes[1].bar(x, [v / 1000 for v in vals2], color=cols, edgecolor="white", width=0.64)
    for b in b2:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.1f}K", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].axvline(2.5, color="#64748b", ls=":", lw=1.2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.9, rotation=28, ha="right")
    axes[1].set_ylabel("Output Throughput (K tok/s)")
    axes[1].set_title("Peak Throughput (1K/960, c=512 1-wave)")
    axes[1].set_ylim(0, max(vals2) / 1000 * 1.18)

    p3_labels = [
        "vLLM Baseline\n(Cold)",
        "vLLM Opt.\n(Cold)",
        "vLLM Opt.\n(30.4K PC)",
        "SGLang Base.\n(Cold)",
        "SGLang +Radix\n(30.4K PC)",
        "SGLang +DS\n(30.4K PC)",
        "SGLang Opt.\n(30.4K PC)",
    ]
    p3_vals = [
        load_case("vllm-torchtpu", "baseline-full-cold", "long_cold", "isl32k_osl256_c32")["output_tok_s"],
        load_case("vllm-torchtpu", "optimized-ced-dspark-pc", "prefix_sweep", "pc_isl32k_p0_hr0_c32")["output_tok_s"],
        load_case("vllm-torchtpu", "optimized-ced-dspark-pc", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32")["output_tok_s"],
        load_case("sglang-torchtpu", "baseline-cold", "long_cold", "isl32k_osl256_c32")["output_tok_s"],
        load_case("sglang-torchtpu", "radix-swa-replay", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32")["output_tok_s"],
        load_case("sglang-torchtpu", "dspark-k5", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32")["output_tok_s"],
        load_case("sglang-torchtpu", "optimized-fused-ep-dspark", "prefix_sweep", "pc_isl32k_p30k4_hr100_c32")["output_tok_s"],
    ]
    p3_cols = [C_VLLM_BASE, C_VLLM_MID, C_VLLM_OPT, C_SGL_BASE, C_SGL_M1, C_SGL_M2, C_SGL_OPT]
    x3 = np.arange(len(p3_labels))
    b3 = axes[2].bar(x3, p3_vals, color=p3_cols, edgecolor="white", width=0.64)
    for b in b3:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 30, f"{h:,.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[2].axvline(2.5, color="#64748b", ls=":", lw=1.2)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(p3_labels, fontsize=7.9, rotation=28, ha="right")
    axes[2].set_ylabel("Output Throughput (tok/s)")
    axes[2].set_title("32K Long-Context (c=32, Cold → 95% Prefix Hit)")
    axes[2].set_ylim(0, max(p3_vals) * 1.18)

    fig.suptitle("Optimization Progression Across Both Engines (8× TPU v7x)", fontsize=13.2, fontweight="bold", y=1.02)
    fig.savefig(OUT / "02_optimization_progression.png")
    plt.close(fig)


def chart_03_long_context_and_prefix() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ctx_labels = ["32K", "64K", "128K"]
    ctx_cases = ["isl32k_osl256_c1", "isl64k_osl256_c1", "isl128k_osl256_c1"]
    x = np.arange(len(ctx_labels))
    w = 0.20

    vb = [load_case("vllm-torchtpu", "baseline-full-cold", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    vo = [load_case("vllm-torchtpu", "optimized-ced-dspark-pc", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    sb = [load_case("sglang-torchtpu", "baseline-cold", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]
    so = [load_case("sglang-torchtpu", "optimized-fused-ep-dspark", "long_cold", c)["ttft_ms"]["p50"] / 1000 for c in ctx_cases]

    bars = [
        ax1.bar(x - 1.5 * w, vb, w, label="vLLM Baseline (40L Full)", color=C_VLLM_BASE, edgecolor="white"),
        ax1.bar(x - 0.5 * w, vo, w, label="vLLM Optimized (20L CED)", color=C_VLLM_OPT, edgecolor="white"),
        ax1.bar(x + 0.5 * w, sb, w, label="SGLang Baseline (Cold)", color=C_SGL_BASE, edgecolor="white"),
        ax1.bar(x + 1.5 * w, so, w, label="SGLang Optimized (Fused EP)", color=C_SGL_OPT, edgecolor="white"),
    ]
    for grp in bars:
        for b in grp:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.45, f"{h:.1f}s", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ctx_labels)
    ax1.set_ylabel("Median TTFT (seconds, lower is better)")
    ax1.set_title("Cold Long-Context TTFT (c=1, 32K–128K)")
    ax1.set_ylim(0, max(sb) * 1.18)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.6, loc="upper left")

    pc_cases = [
        ("Cold\n(0%)", "pc_isl32k_p0_hr0_c32"),
        ("16K pfx\n(100% hit)", "pc_isl32k_p16k_hr100_c32"),
        ("25.6K\n(50% hit)", "pc_isl32k_p25k6_hr50_c32"),
        ("25.6K\n(80% hit)", "pc_isl32k_p25k6_hr80_c32"),
        ("25.6K\n(100% hit)", "pc_isl32k_p25k6_hr100_c32"),
        ("30.4K\n(100% hit)", "pc_isl32k_p30k4_hr100_c32"),
    ]
    xp = np.arange(len(pc_cases))
    v_pc = [load_case("vllm-torchtpu", "optimized-ced-dspark-pc", "prefix_sweep", c)["output_tok_s"] for _, c in pc_cases]
    s_pc = [load_case("sglang-torchtpu", "optimized-fused-ep-dspark", "prefix_sweep", c)["output_tok_s"] for _, c in pc_cases]

    ax2.plot(xp, v_pc, "o-", color=C_VLLM_OPT, lw=2.5, ms=7, label="vLLM Optimized (PC + SWA Replay)")
    ax2.plot(xp, s_pc, "s-", color=C_SGL_OPT, lw=2.5, ms=7, label="SGLang Optimized (Radix + SWA Replay)")
    for i in range(len(xp)):
        ax2.annotate(f"{v_pc[i]:,.0f}", (xp[i], v_pc[i]), textcoords="offset points", xytext=(0, -14 if s_pc[i] >= v_pc[i] else 8), ha="center", fontsize=8.3, color=C_VLLM_OPT, fontweight="bold")
        ax2.annotate(f"{s_pc[i]:,.0f}", (xp[i], s_pc[i]), textcoords="offset points", xytext=(0, 8 if s_pc[i] >= v_pc[i] else -14), ha="center", fontsize=8.3, color=C_SGL_OPT, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([l for l, _ in pc_cases], fontsize=8.4)
    ax2.set_ylabel("Aggregate Output Throughput (tok/s)")
    ax2.set_title("32K Context Prefix-Caching Sweep (c=32)")
    ax2.set_ylim(0, max(max(v_pc), max(s_pc)) * 1.18)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.6, loc="upper left")

    fig.suptitle("DeepSeek-V4.1-Flash-1214 Long-Context (32K–128K) & Prefix Caching on 8× TPU v7x", fontsize=13.2, fontweight="bold", y=1.02)
    fig.savefig(OUT / "03_long_context_ttft_and_prefix_cache.png")
    plt.close(fig)


def chart_04_pareto() -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    pts = [
        ("c=1 (512/256)", "short_cold", "isl512_osl256_c1"),
        ("c=16 (512/256)", "short_cold", "isl512_osl256_c16"),
        ("c=64 (1K/960)", "short_cold", "isl1k_osl960_c64"),
        ("c=256 (1K/960)", "short_cold", "isl1k_osl960_c256"),
        ("c=512 (1K/960)", "short_cold", "isl1k_osl960_c512"),
    ]
    series = [
        ("vLLM Baseline (40L Cold)", "vllm-torchtpu", "baseline-full-cold", C_VLLM_BASE, "o--"),
        ("vLLM Optimized (CED+DSpark+PC)", "vllm-torchtpu", "optimized-ced-dspark-pc", C_VLLM_OPT, "o-"),
        ("SGLang Baseline (Cold)", "sglang-torchtpu", "baseline-cold", C_SGL_BASE, "s--"),
        ("SGLang Optimized (Fused EP+DSpark)", "sglang-torchtpu", "optimized-fused-ep-dspark", C_SGL_OPT, "s-"),
    ]

    for label, eng, cfg, col, style in series:
        xs, ys, tags = [], [], []
        for tag, suite, cname in pts:
            d = load_case(eng, cfg, suite, cname)
            xs.append(d["tpot_ms"]["p50"])
            ys.append(d["output_tok_s_per_chip"])
            tags.append(tag.split()[0])
        ax.plot(xs, ys, style, color=col, lw=2.3 if "-" == style[-1] else 1.7, ms=7, label=label)
        if "Optimized" in label:
            for x0, y0, t in zip(xs, ys, tags):
                dx, dy = 6, (8 if "vLLM" in label else -13)
                if t == "c=256" and "vLLM" in label:
                    dy = -14
                elif t == "c=1" and "SGLang" in label:
                    dx, dy = 8, -2
                elif t == "c=16" and "SGLang" in label:
                    dx, dy = 8, 4
                ax.annotate(t, (x0, y0), textcoords="offset points", xytext=(dx, dy), fontsize=8.3, color=col, fontweight="bold")

    ax.set_xlabel("Median TPOT (ms/token — lower is better)")
    ax.set_ylabel("Per-Chip Output Throughput (tok/s/chip — higher is better)")
    ax.set_title("DeepSeek-V4.1-Flash-1214 on 8× TPU v7x: Latency–Throughput Frontier")
    ax.set_xlim(0, 44)
    ax.set_ylim(0, 4200)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=9.0, loc="upper right")
    fig.savefig(OUT / "04_tpot_vs_throughput_pareto.png")
    plt.close(fig)


if __name__ == "__main__":
    chart_01_throughput_scaling()
    chart_02_optimization_progression()
    chart_03_long_context_and_prefix()
    chart_04_pareto()
    print("CHARTS_GENERATED:", sorted(p.name for p in OUT.glob("*.png")))
