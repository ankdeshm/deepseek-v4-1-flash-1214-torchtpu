#!/usr/bin/env python3
"""Programmatically generate comparison tables and publication charts from raw JSONs
for:
  1. Cloud TPU v7x-16 Stage-3 Raiden PD Disaggregation (1P3D, 2P2D, 3P1D vs Collocated 4xDP8)
  2. Cloud TPU v5p-16 vllm-torchtpu Split-Encoder Mask & Compile-Bucket Progression vs SGLang
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"


def load_flat(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for p in sorted(path.glob("*.json")):
        out[p.stem] = json.loads(p.read_text())
    return out


def load_nested(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for p in sorted(path.rglob("*.json")):
        if "replicates" in p.parts:
            continue
        out[p.stem] = json.loads(p.read_text())
    return out


def fmt_ms(v: float) -> str:
    return f"{v:,.0f}" if v >= 1000.0 else f"{v:.1f}"


def fmt_tps(v: float) -> str:
    return f"{v:,.1f}"


def generate_v7x16_pd_markdown() -> None:
    colloc = load_nested(RES / "v7x-16" / "vllm-torchtpu" / "fleet-4x-dp8-ep8-ced-dspark-opt")
    p13 = load_flat(RES / "v7x-16" / "vllm-torchtpu" / "raiden-pd-1p3d")
    p22 = load_flat(RES / "v7x-16" / "vllm-torchtpu" / "raiden-pd-2p2d")
    p31 = load_flat(RES / "v7x-16" / "vllm-torchtpu" / "raiden-pd-3p1d")

    shared_cases = [
        ("isl512_osl256_c1", "512/256 c=1"),
        ("isl512_osl256_c16", "512/256 c=16"),
        ("isl512_osl256_c64", "512/256 c=64"),
        ("isl512_osl256_c256", "512/256 c=256"),
        ("isl1k_osl256_c64", "1K/256 c=64"),
        ("isl1k_osl256_c256", "1K/256 c=256"),
        ("isl1k_osl960_c64", "1K/960 c=64"),
        ("isl1k_osl960_c256", "1K/960 c=256"),
        ("isl8k_osl256_c16", "8K/256 c=16"),
        ("isl8k_osl256_c64", "8K/256 c=64"),
        ("isl32k_osl256_c1", "32K/256 c=1"),
        ("isl32k_osl256_c16", "32K/256 c=16"),
        ("isl32k_osl256_c32", "32K/256 c=32"),
        ("isl64k_osl256_c1", "64K/256 c=1"),
        ("isl64k_osl256_c16", "64K/256 c=16"),
        ("isl128k_osl256_c1", "128K/256 c=1"),
        ("isl128k_osl256_c8", "128K/256 c=8"),
    ]

    p13_scale = [
        ("isl512_osl256_c1024", "512/256 c=1024 (n=2048)"),
        ("isl1k_osl960_c512", "1K/960 c=512 (1-wave)"),
        ("isl1k_osl960_c1024", "1K/960 c=1024 (2-wave)"),
        ("isl1k_osl960_c2048", "1K/960 c=2048 (1-wave)"),
        ("isl32k_osl256_c64", "32K/256 c=64 (cold)"),
        ("isl64k_osl256_c32", "64K/256 c=32 (cold)"),
        ("isl128k_osl256_c16", "128K/256 c=16 (cold)"),
        ("pc_isl32k_p30k4_hr100_c64", "32K/256 c=64 (30.4K PC)"),
    ]

    def cell(d: dict | None, bold_tok: bool = False, bold_ttft: bool = False) -> str:
        if not d or "output_tok_s" not in d:
            return "—"
        tok = fmt_tps(d["output_tok_s"])
        ttft = fmt_ms(d["ttft_ms"]["p50"])
        tpot = f"{d['tpot_ms']['p50']:.2f}"
        if bold_tok:
            tok = f"**{tok}**"
        if bold_ttft:
            ttft = f"**{ttft}**"
        return f"{tok} \\| {ttft} ms \\| {tpot} ms"

    lines = [
        "# Cloud TPU `v7x-16` Stage-3 Raiden PD Disaggregation Comparison (`DeepSeek-V4.1-Flash-1214`)",
        "",
        "All tables below are programmatically generated from raw JSON artifacts under `results/v7x-16/vllm-torchtpu/raiden-pd-{1p3d,2p2d,3p1d}/` and `results/v7x-16/vllm-torchtpu/fleet-4x-dp8-ep8-ced-dspark-opt/`.",
        "",
        "- **Topology:** 4 hosts × 4 chips / 8 TensorCores per host (16 chips / 32 TensorCores, `2x2x4`). Each host runs an independent single-host `DP=8 / EP=8` replica (`vllm-torchtpu`, `execution=ced`, MXFP4 W4A8 `fused_ep_moe_v2`, FP8 KV cache, DVFS P7).",
        "- **Important parity & confound disclosures:** (1) Stage-3 Raiden PD (`TPURaidenConnector`) runs with non-speculative `k=1` decode and `--no-enable-prefix-caching`, whereas the collocated `4 × DP=8/EP=8` reference runs with DSpark `K=5` and prefix caching enabled (`pc_isl32k_p30k4_hr100_c64` on `1P3D` therefore yields `1.008×` vs. cold `isl32k_osl256_c64` by design). (2) `1P3D` Decode workers omitted `--compilation-config` (retaining default fine-grained decode buckets `<= 32`, `c=1` TPOT `15.53–15.88 ms`, `system_fingerprint: vllm-0.34.0-dp8-ep-8869193e`), whereas `2P2D` and `3P1D` Decode workers passed `--compilation-config '{\"compile_sizes\": [64, 512, 2048]}'` (padding `c=1` decode into `T=64`, raising `c=1` TPOT `+14.9%–16.4%` to `17.81–18.28 ms`, `system_fingerprint: vllm-0.34.0-dp8-ep-21ea00a4`; all three ratios used identical DVFS P7 `--xla_tpu_dvfs_p_state=7`). Consequently, `1P3D`'s `+14.7%` short-context advantage over `2P2D` on `1K/960 c=256` is confounded by this Decode bucket difference, while `2P2D`/`3P1D`'s `+12.0%–15.5%` long-context wins occurred *despite* that `+2.3 ms` Decode bucket penalty. (3) All PD runs are `n=1` (zero replicates), and three shared cases ran different `num_requests` across arms (`1K/960 c=64`: `1P3D n=192` vs. `2P2D/3P1D n=128`; `32K c=1`: `n=8` vs. `n=4`; `128K c=1`: `n=4` vs. `n=2`).",
        "- **Accuracy:** Custom 100-question GSM8K script (`gsm8k_100q.json`, distinct from `lm_eval` 5-shot `n=200`): `96/100` (`96.0% ± 2.0%` binomial SE, `0` errors) on `1P3D` (GSM8K not run on `2P2D`/`3P1D`); Needle-in-a-Haystack `32K–120K`: `4/4` (`100%`) across `1P3D`, `2P2D`, and `3P1D`.",
        "",
        "## 1. Prefill/Decode Ratio Sweep (`1P3D` vs. `2P2D` vs. `3P1D`) and Collocated Reference",
        "",
        "| Workload | `1P3D` (tok/s \\| TTFT p50 \\| TPOT p50) | `2P2D` (tok/s \\| TTFT p50 \\| TPOT p50) | `3P1D` (tok/s \\| TTFT p50 \\| TPOT p50) | Collocated `4×DP=8` + DSpark `K=5` | Best PD Ratio |",
        "|---|---:|---:|---:|---:|---|",
    ]

    for key, label in shared_cases:
        d13, d22, d31, dc = p13.get(key), p22.get(key), p31.get(key), colloc.get(key)
        pd_avail = [(n, d) for n, d in [("1P3D", d13), ("2P2D", d22), ("3P1D", d31)] if d and "output_tok_s" in d]
        best_tok_name = max(pd_avail, key=lambda x: x[1]["output_tok_s"])[0]
        best_ttft_name = min(pd_avail, key=lambda x: x[1]["ttft_ms"]["p50"])[0]
        best_tok = dict(pd_avail)[best_tok_name]["output_tok_s"]
        if best_tok_name == best_ttft_name:
            verdict = f"**{best_tok_name}** (tok/s & TTFT)"
        else:
            verdict = f"**{best_tok_name}** tok/s; **{best_ttft_name}** TTFT"
        lines.append(
            f"| `{label}` | {cell(d13, best_tok_name=='1P3D', best_ttft_name=='1P3D')} | "
            f"{cell(d22, best_tok_name=='2P2D', best_ttft_name=='2P2D')} | "
            f"{cell(d31, best_tok_name=='3P1D', best_ttft_name=='3P1D')} | "
            f"{cell(dc)} | {verdict} |"
        )

    lines += [
        "",
        "## 2. High-Concurrency Saturation & TPOT Isolation (`1P3D` vs. Collocated `4×DP=8`)",
        "",
        "| Workload | `1P3D` (tok/s \\| TTFT p50 \\| TPOT p50) | `1P3D` Failed | Collocated `4×DP=8` + DSpark `K=5` | Key Architectural Behavior |",
        "|---|---:|---:|---:|---|",
    ]
    for key, label in p13_scale:
        d13, dc = p13.get(key), colloc.get(key)
        if not d13:
            continue
        failed = d13.get("failed_requests", 0)
        ratio_str = f"`{d13['output_tok_s']/dc['output_tok_s']:.2f}×` colloc tok/s" if dc else "—"
        tpot_note = f"TPOT `{d13['tpot_ms']['p50']:.2f} ms`"
        lines.append(
            f"| `{label}` | {cell(d13)} | `{failed}/{d13['num_requests']}` | {cell(dc)} | {tpot_note} ({ratio_str}) |"
        )

    lines += [
        "",
        "## 3. Needle-in-a-Haystack Verification (`32K–120K`, Depth 50%)",
        "",
        "| Configuration | Pass Rate | 32K Latency | 64K Latency | 96K Latency | 120K Latency |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, dmap in [("`1P3D`", p13), ("`2P2D`", p22), ("`3P1D`", p31)]:
        nd = dmap.get("needle_32k_120k")
        if not nd:
            continue
        lats = [f"{c['latency_s']:.2f}s" for c in nd["cases"]]
        lines.append(f"| {name} | **`{nd['passed']}/{nd['total']}` (`{nd['pass_rate']*100:.0f}%`)** | {' | '.join(lats)} |")

    out = REPO / "comparisons" / "v7x-16-raiden-pd-disaggregation.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


def generate_v5p16_mask_markdown() -> None:
    vprev = load_nested(RES / "v5p-16" / "vllm-torchtpu" / "optimized-v5p-champion")
    sgl = load_nested(RES / "v5p-16" / "sglang-torchtpu" / "optimized-champion")
    m512 = load_flat(RES / "v5p-16" / "vllm-torchtpu" / "fused-ep-pred-mask-mnbt512")
    m1024 = load_flat(RES / "v5p-16" / "vllm-torchtpu" / "fused-ep-pred-mask-b1024")
    m256 = load_flat(RES / "v5p-16" / "vllm-torchtpu" / "fused-ep-pred-mask-b256-1024")

    core_cases = [
        ("isl512_osl256_c1", "512/256 c=1"),
        ("isl512_osl256_c16", "512/256 c=16"),
        ("isl512_osl256_c64", "512/256 c=64"),
        ("isl512_osl256_c256", "512/256 c=256"),
        ("isl1k_osl960_c256", "1K/960 c=256"),
        ("isl1k_osl960_c512", "1K/960 c=512 (1-wave peak)"),
        ("isl32k_osl256_c1", "32K/256 c=1"),
        ("isl32k_osl256_c16", "32K/256 c=16"),
        ("isl32k_osl256_c32", "32K/256 c=32"),
        ("isl64k_osl256_c1", "64K/256 c=1"),
        ("isl128k_osl256_c1", "128K/256 c=1"),
    ]

    def cell(d: dict | None, bold_tok: bool = False) -> str:
        if not d or "output_tok_s" not in d:
            return "—"
        tok = fmt_tps(d["output_tok_s"])
        ttft = fmt_ms(d["ttft_ms"]["p50"])
        tpot = f"{d['tpot_ms']['p50']:.2f}"
        if bold_tok:
            tok = f"**{tok}**"
        return f"{tok} \\| {ttft} ms \\| {tpot} ms"

    lines = [
        "# Cloud TPU `v5p-16` `vllm-torchtpu` Split-Encoder Masking & Compile-Bucket Tuning (`DeepSeek-V4.1-Flash-1214`)",
        "",
        "All tables below are programmatically generated from raw JSON artifacts under `results/v5p-16/vllm-torchtpu/` and `results/v5p-16/sglang-torchtpu/optimized-champion/`.",
        "",
        "## 1. Optimization Progression: Prior `vllm-torchtpu` Champion → Split-Encoder `pred[T]` Mask → Compile-Bucket Ladder vs. `sglang-torchtpu`",
        "",
        "- **Prior `vllm-torchtpu` Champion (`optimized-v5p-champion`):** 20L CED + DSpark `K=5` + `fused_ep_w4a8`, `mnbt=512`, `--compile-sizes [64, 512]` (unmasked split-encoder padded rows).",
        "- **Masked `mnbt=512` (`fused-ep-pred-mask-mnbt512`):** Activates upstream split-encoder `pred[T]` padded-token masking (`TPU_MOE_SKIP_PADDED_TOKENS=1`, arming `TokenPaddingState` in `tpu_runner.py:7435` so `_route_padded_rows_nowhere()` + `local_padding_rows()` mask padded rows across all 10 MoE modules), reducing Encoder MoE `-74.3%` at `c=16` and `-74.2%` at `c=256` across all `29/29` workloads. Accuracy: custom 100-question GSM8K `97/100` (`97.0% ± 1.7%` binomial SE, distinct from `lm_eval` 5-shot `n=200`), Needle `32K–120K`: `4/4` (`100%`).",
        "- **Masked `[64, 128, 1024]` (`fused-ep-pred-mask-b1024`, `n=1`, `11/29` cases):** Raises `mnbt=1024` and adds `128` bucket (`--compile-sizes [64, 128, 1024]`), improving `c=1` and `c=256` (`4,352.9 tok/s`) but leaving a bucket gap between `128` and `1024` that pads `c=512` (`192` real tokens/chip) into `1024` (`4,315.6 tok/s`, regression). Needle `4/4` (GSM8K not run).",
        "- **Masked `[64, 128, 256, 1024]` (`fused-ep-pred-mask-b256-1024`, `n=1`, `11/29` targeted cases, zero replicates/GSM8K/XProf):** Closes the `128→1024` bucket gap by adding `256` (`--compile-sizes [64, 128, 256, 1024]`), reaching **`5,594.8 tok/s`** (`349.7 tok/s/chip`, `+60.0%` vs. prior champion `rep1` `3,497.0` / `+50.5%` vs. prior `n=3` mean `3,718.4 ± 219.0`, `+29.6%` vs. `[64, 128, 1024]`, `+14.6%` vs. `m512` `n=3` mean `4,880.3 ± 332.5`), **`4,615.6 tok/s`** on `1K/960 c=256` (`+86.7%` vs. prior champion), and `4/4` (`100%`) Needle up to `120K`. On `512/256 c=1`, warm `n=1` `68.8 tok/s` is `+7.1%` (`<1 SD`) vs. SGLang `n=3` mean (`64.2 ± 4.9`, `+17.0%` vs. SGLang `rep1` `58.8`) and `1.91×` vs. prior vLLM `n=3` mean (`36.0 ± 6.9`, `2.45×` vs. prior `rep1` `28.1` cold outlier), with `4.13×` lower TTFT than SGLang (`232.7` vs. `961.2 ms`).",
        "",
        "| Workload | Prior `vllm-torchtpu` Champ | Masked `mnbt=512` `[64,512]` | Masked `mnbt=1024` `[64,128,1024]` | **Masked `mnbt=1024` `[64,128,256,1024]`** | `sglang-torchtpu` Champ (`INT8 W8A8`) | New vLLM vs. Prior vLLM \\| vs. SGLang |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    for key, label in core_cases:
        dp, d5, d10, d25, ds = vprev.get(key), m512.get(key), m1024.get(key), m256.get(key), sgl.get(key)
        best_vllm = max([x for x in [dp, d5, d10, d25] if x], key=lambda x: x["output_tok_s"])
        vs_prev = f"**`{d25['output_tok_s']/dp['output_tok_s']:.2f}×`**" if (dp and d25) else "—"
        if ds and d25:
            ratio = d25["output_tok_s"] / ds["output_tok_s"]
            vs_sgl = f"**vLLM `{ratio:.2f}×`**" if ratio >= 1.0 else f"SGLang `{1/ratio:.2f}×`"
        else:
            vs_sgl = "—"
        lines.append(
            f"| `{label}` | {cell(dp)} | {cell(d5, d5 is best_vllm)} | {cell(d10, d10 is best_vllm)} | "
            f"{cell(d25, d25 is best_vllm)} | {cell(ds)} | {vs_prev} \\| {vs_sgl} |"
        )

    # Full 29-case comparison for Masked mnbt=512 vs Prior vLLM Champ & SGLang
    extra_keys = [
        ("isl1k_osl256_c1", "1K/256 c=1"),
        ("isl1k_osl256_c64", "1K/256 c=64"),
        ("isl1k_osl256_c256", "1K/256 c=256"),
        ("isl1k_osl960_c64", "1K/960 c=64"),
        ("isl64k_osl256_c16", "64K/256 c=16"),
        ("isl128k_osl256_c8", "128K/256 c=8"),
        ("pc_isl1536_p0_hr0_c64", "1.5K p0 hr0 c=64"),
        ("pc_isl1536_p768_hr100_c64", "1.5K p768 hr100 c=64"),
        ("pc_isl1536_p1280_hr50_c64", "1.5K p1280 hr50 c=64"),
        ("pc_isl1536_p1280_hr80_c64", "1.5K p1280 hr80 c=64"),
        ("pc_isl1536_p1280_hr100_c64", "1.5K p1280 hr100 c=64"),
        ("pc_isl32k_p0_hr0_c32", "32K p0 hr0 c=32"),
        ("pc_isl32k_p16k_hr100_c32", "32K p16K hr100 c=32"),
        ("pc_isl32k_p25k6_hr50_c32", "32K p25.6K hr50 c=32"),
        ("pc_isl32k_p25k6_hr80_c32", "32K p25.6K hr80 c=32"),
        ("pc_isl32k_p25k6_hr100_c32", "32K p25.6K hr100 c=32"),
        ("pc_isl32k_p30k4_hr100_c32", "32K p30.4K hr100 c=32"),
        ("pc_isl64k_p51k2_hr100_c16", "64K p51.2K hr100 c=16"),
    ]
    lines += [
        "",
        "## 2. Extended 18-Case Cold & Prefix-Caching Sweep (Masked `mnbt=512` vs. Prior `vllm-torchtpu` Champion)",
        "",
        "| Workload | Prior `vllm-torchtpu` Champ | Masked `mnbt=512` (`pred[T]`) | Gain vs. Prior Champ | `sglang-torchtpu` Champ |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in extra_keys:
        dp, d5, ds = vprev.get(key), m512.get(key), sgl.get(key)
        if not d5:
            continue
        gain = f"**`+{(d5['output_tok_s']/dp['output_tok_s']-1)*100:.1f}%`**" if dp else "—"
        lines.append(f"| `{label}` | {cell(dp)} | {cell(d5, True)} | {gain} | {cell(ds)} |")

    # Replicate stability for Masked mnbt=512
    rep_dir = RES / "v5p-16" / "vllm-torchtpu" / "fused-ep-pred-mask-mnbt512" / "replicates"
    if rep_dir.exists():
        lines += [
            "",
            "## 3. Replicate Stability (`n=3`, Masked `mnbt=512`)",
            "",
            "*Note: `isl32k_osl256_c1` ran `num_requests=8` in Rep 1 vs. `num_requests=4` in Reps 2–3; all other replicate cells used identical `num_requests` across all 3 repetitions.*",
            "",
            "| Workload | Rep 1 | Rep 2 | Rep 3 | Mean ± SD |",
            "|---|---:|---:|---:|---:|",
        ]
        for cname, label in [
            ("isl32k_osl256_c1", "32K/256 c=1 (TTFT p50 ms)"),
            ("isl512_osl256_c256", "512/256 c=256 (tok/s)"),
            ("isl1k_osl960_c256", "1K/960 c=256 (tok/s)"),
            ("isl1k_osl960_c512", "1K/960 c=512 (tok/s)"),
        ]:
            r1 = m512.get(cname)
            r2p = rep_dir / "rep2" / f"{cname}.json"
            r3p = rep_dir / "rep3" / f"{cname}.json"
            if r1 and r2p.exists() and r3p.exists():
                r2 = json.loads(r2p.read_text())
                r3 = json.loads(r3p.read_text())
                if "TTFT" in label:
                    vals = [r1["ttft_ms"]["p50"], r2["ttft_ms"]["p50"], r3["ttft_ms"]["p50"]]
                else:
                    vals = [r1["output_tok_s"], r2["output_tok_s"], r3["output_tok_s"]]
                mu = statistics.mean(vals)
                sd = statistics.stdev(vals)
                lines.append(
                    f"| `{label}` | `{vals[0]:,.1f}` | `{vals[1]:,.1f}` | `{vals[2]:,.1f}` | **`{mu:,.1f} ± {sd:,.1f}`** |"
                )

    out = REPO / "comparisons" / "v5p-16-vllm-split-encoder-mask-tuning.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}")


def generate_v7x16_pd_chart() -> None:
    colloc = load_nested(RES / "v7x-16" / "vllm-torchtpu" / "fleet-4x-dp8-ep8-ced-dspark-opt")
    p13 = load_flat(RES / "v7x-16" / "vllm-torchtpu" / "raiden-pd-1p3d")
    p22 = load_flat(RES / "v7x-16" / "vllm-torchtpu" / "raiden-pd-2p2d")
    p31 = load_flat(RES / "v7x-16" / "vllm-torchtpu" / "raiden-pd-3p1d")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=180)

    # Panel A: Normalized throughput ratio across short-decode-heavy vs long-prefill-heavy workloads
    cases = [
        ("512/256\nc=256", "isl512_osl256_c256"),
        ("1K/256\nc=256", "isl1k_osl256_c256"),
        ("1K/960\nc=256", "isl1k_osl960_c256"),
        ("32K/256\nc=16", "isl32k_osl256_c16"),
        ("32K/256\nc=32", "isl32k_osl256_c32"),
        ("64K/256\nc=16", "isl64k_osl256_c16"),
        ("128K/256\nc=8", "isl128k_osl256_c8"),
    ]
    labels = [c[0] for c in cases]
    x = np.arange(len(labels))
    w = 0.25

    v13 = [p13[k]["output_tok_s"] for _, k in cases]
    v22 = [p22[k]["output_tok_s"] for _, k in cases]
    v31 = [p31[k]["output_tok_s"] for _, k in cases]
    # Normalize each workload to 1P3D = 1.00 so short (11K tok/s) and long (170 tok/s) are clearly visible side-by-side
    r13 = [1.0 for _ in cases]
    r22 = [a / b for a, b in zip(v22, v13)]
    r31 = [a / b for a, b in zip(v31, v13)]

    b1 = ax1.bar(x - w, r13, w, label="1P3D (1 Prefill / 3 Decode)", color="#1f77b4")
    b2 = ax1.bar(x, r22, w, label="2P2D (2 Prefill / 2 Decode)", color="#ff7f0e")
    b3 = ax1.bar(x + w, r31, w, label="3P1D (3 Prefill / 1 Decode)", color="#2ca02c")
    ax1.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9)
    ax1.axvline(2.5, color="#888888", linestyle=":", linewidth=1.1)
    ax1.text(1.0, 1.44, "Short ISL (Decode-heavy:\n1P3D leads)", ha="center", va="top", fontsize=9, color="#1f77b4", fontweight="bold")
    ax1.text(4.8, 1.44, "Long ISL 32K–64K (Prefill-heavy:\n2P2D / 3P1D lead +12%–16%)", ha="center", va="top", fontsize=9, color="#2ca02c", fontweight="bold")

    for bars, raw_vals in [(b1, v13), (b2, v22), (b3, v31)]:
        for bar, rv in zip(bars, raw_vals):
            h = bar.get_height()
            txt = f"{rv/1000:.1f}k" if rv >= 1000 else f"{rv:.0f}"
            ax1.annotate(txt, (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 1.50)
    ax1.set_ylabel("Output Throughput Relative to 1P3D (raw tok/s labeled)")
    ax1.set_title("A. Raiden PD Ratio Crossover (v7x-16, k=1 Decode)")
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Decode TPOT p50 stability across contexts (1P3D vs 2P2D vs 3P1D vs Collocated 4xDP8)
    tcases = [
        ("512\nc=1", "isl512_osl256_c1"),
        ("512\nc=64", "isl512_osl256_c64"),
        ("1K/960\nc=256", "isl1k_osl960_c256"),
        ("32K\nc=16", "isl32k_osl256_c16"),
        ("32K\nc=32", "isl32k_osl256_c32"),
        ("64K\nc=16", "isl64k_osl256_c16"),
        ("128K\nc=8", "isl128k_osl256_c8"),
    ]
    tx = np.arange(len(tcases))
    t13 = [p13[k]["tpot_ms"]["p50"] for _, k in tcases]
    t22 = [p22[k]["tpot_ms"]["p50"] for _, k in tcases]
    t31 = [p31[k]["tpot_ms"]["p50"] for _, k in tcases]
    tcol = [colloc[k]["tpot_ms"]["p50"] for _, k in tcases]

    ax2.plot(tx, t13, "-o", color="#1f77b4", linewidth=2.2, markersize=6.5, label="Raiden 1P3D (k=1, fine buckets): 15.9–19.1 ms (c<=256)")
    ax2.plot(tx, t22, "-s", color="#ff7f0e", linewidth=2.0, markersize=6.0, label="Raiden 2P2D (k=1, T=64 floor): 18.3–22.4 ms")
    ax2.plot(tx, t31, "-^", color="#2ca02c", linewidth=2.0, markersize=6.0, label="Raiden 3P1D (k=1, T=64 floor): 18.0–25.5 ms")
    ax2.plot(tx, tcol, "--D", color="#d62728", linewidth=2.0, markersize=6.0, label="Collocated 4×DP=8 + DSpark K=5")

    for i in [0, 2, 4, 6]:
        ax2.annotate(f"{t13[i]:.1f}", (tx[i], t13[i]), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#1f77b4", fontweight="bold")
        if i == 2:
            xy_off = (0, -14)
        elif i == 4:
            xy_off = (-20, -12)
        else:
            xy_off = (0, 8)
        ax2.annotate(f"{tcol[i]:.1f}", (tx[i], tcol[i]), xytext=xy_off, textcoords="offset points", ha="center", fontsize=8, color="#d62728", fontweight="bold")

    ax2.set_xticks(tx)
    ax2.set_xticklabels([c[0] for c in tcases], fontsize=8.8)
    ax2.set_ylim(0, 36)
    ax2.set_ylabel("Decode TPOT p50 (ms/token, lower is better)")
    ax2.set_title("B. Decode TPOT Isolation Across 512–128K Contexts (v7x-16)")
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.94)
    ax2.grid(alpha=0.25)

    fig.suptitle("DeepSeek-V4.1-Flash-1214 on Cloud TPU v7x-16: Stage-3 Raiden PD Disaggregation Ratios", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = REPO / "assets" / "v7x-16" / "05_raiden_pd_disaggregation_ratios.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


def generate_v5p16_mask_chart() -> None:
    vprev = load_nested(RES / "v5p-16" / "vllm-torchtpu" / "optimized-v5p-champion")
    sgl = load_nested(RES / "v5p-16" / "sglang-torchtpu" / "optimized-champion")
    m512 = load_flat(RES / "v5p-16" / "vllm-torchtpu" / "fused-ep-pred-mask-mnbt512")
    m1024 = load_flat(RES / "v5p-16" / "vllm-torchtpu" / "fused-ep-pred-mask-b1024")
    m256 = load_flat(RES / "v5p-16" / "vllm-torchtpu" / "fused-ep-pred-mask-b256-1024")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=180)

    # Panel A: High-throughput progression at 1K/960 c=256 and c=512 + 512/256 c=64
    p_cases = [
        ("512/256\nc=64", "isl512_osl256_c64"),
        ("512/256\nc=256", "isl512_osl256_c256"),
        ("1K/960\nc=256", "isl1k_osl960_c256"),
        ("1K/960\nc=512 Peak", "isl1k_osl960_c512"),
    ]
    x = np.arange(len(p_cases))
    w = 0.16
    series = [
        ("Prior vLLM Champ (unmasked)", vprev, "#9e9e9e"),
        ("Masked mnbt=512 [64,512]", m512, "#6baed6"),
        ("Masked mnbt=1024 [64,128,1024]", m1024, "#fd8d3c"),
        ("Masked [64,128,256,1024] Champ", m256, "#1f77b4"),
        ("SGLang Opt Champ (INT8 W8A8)", sgl, "#2ca02c"),
    ]
    for idx, (lbl, dmap, col) in enumerate(series):
        vals = [dmap[k]["output_tok_s"] for _, k in p_cases]
        bars = ax1.bar(x + (idx - 2) * w, vals, w, label=lbl, color=col)
        for bar, v in zip(bars, vals):
            if idx in (0, 3, 4) or (idx in (1, 2) and v == vals[-1]):
                ax1.annotate(f"{v:,.0f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3),
                             textcoords="offset points", ha="center", va="bottom", fontsize=7.3, rotation=90,
                             fontweight="bold" if idx == 3 else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in p_cases], fontsize=9.2)
    ax1.set_ylim(0, 7700)
    ax1.set_ylabel("Aggregate Output Throughput (tok/s, 16 chips)")
    ax1.set_title("A. High-Concurrency Throughput Progression (+60% Peak vLLM)")
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Cold Long-Context TTFT p50 (32K, 64K, 128K c=1)
    l_cases = [
        ("32K/256\nc=1", "isl32k_osl256_c1"),
        ("64K/256\nc=1", "isl64k_osl256_c1"),
        ("128K/256\nc=1", "isl128k_osl256_c1"),
    ]
    lx = np.arange(len(l_cases))
    lw = 0.24
    lseries = [
        ("Prior vLLM Champ (unmasked)", vprev, "#9e9e9e"),
        ("Masked vLLM [64,128,256,1024]", m256, "#1f77b4"),
        ("SGLang Opt Champ (INT8 W8A8)", sgl, "#2ca02c"),
    ]
    for idx, (lbl, dmap, col) in enumerate(lseries):
        vals = [dmap[k]["ttft_ms"]["p50"] / 1000.0 for _, k in l_cases]
        bars = ax2.bar(lx + (idx - 1) * lw, vals, lw, label=lbl, color=col)
        for bar, v in zip(bars, vals):
            ax2.annotate(f"{v:.1f}s", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=8.5,
                         fontweight="bold" if idx == 1 else "normal")

    ax2.set_xticks(lx)
    ax2.set_xticklabels([c[0] for c in l_cases], fontsize=9.5)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Cold Prefill TTFT p50 (seconds, lower is better)")
    ax2.set_title("B. Cold Long-Context TTFT Reduction (2.9× Faster vLLM, 3.55×–3.94× vs. SGLang)")
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("DeepSeek-V4.1-Flash-1214 on Cloud TPU v5p-16: Split-Encoder pred[T] Mask & Bucket Tuning", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = REPO / "assets" / "v5p-16" / "05_vllm_split_encoder_mask_and_bucket_tuning.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    generate_v7x16_pd_markdown()
    generate_v5p16_mask_markdown()
    generate_v7x16_pd_chart()
    generate_v5p16_mask_chart()
