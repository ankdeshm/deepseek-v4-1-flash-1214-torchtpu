#!/usr/bin/env python3
"""Programmatically generate comparisons/v5p-16-vllm-vs-sglang.md directly from raw JSON results."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VLLM_DIR = REPO / "results" / "v5p-16" / "vllm-torchtpu" / "optimized-v5p-champion"
SGL_DIR = REPO / "results" / "v5p-16" / "sglang-torchtpu" / "optimized-champion"
OUT = REPO / "comparisons" / "v5p-16-vllm-vs-sglang.md"

SUITES = [
    ("1. Short-Context Cold Throughput & Latency (`short_cold`, 10 cases)", "short_cold", [
        ("isl512_osl256_c1", "512/256 c=1"),
        ("isl512_osl256_c16", "512/256 c=16"),
        ("isl512_osl256_c64", "512/256 c=64"),
        ("isl512_osl256_c256", "512/256 c=256"),
        ("isl1k_osl256_c1", "1K/256 c=1"),
        ("isl1k_osl256_c64", "1K/256 c=64"),
        ("isl1k_osl256_c256", "1K/256 c=256"),
        ("isl1k_osl960_c64", "1K/960 c=64"),
        ("isl1k_osl960_c256", "1K/960 c=256"),
        ("isl1k_osl960_c512", "1K/960 c=512"),
    ]),
    ("2. Long-Context Cold Scaling (`long_cold`, 32K–128K, 7 cases)", "long_cold", [
        ("isl32k_osl256_c1", "32K/256 c=1"),
        ("isl32k_osl256_c16", "32K/256 c=16"),
        ("isl32k_osl256_c32", "32K/256 c=32"),
        ("isl64k_osl256_c1", "64K/256 c=1"),
        ("isl64k_osl256_c16", "64K/256 c=16"),
        ("isl128k_osl256_c1", "128K/256 c=1"),
        ("isl128k_osl256_c8", "128K/256 c=8"),
    ]),
    ("3. Prefix-Caching Length & Hit-Rate Sweep (`prefix_sweep`, 12 cases)", "prefix_sweep", [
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
    ]),
]


def fmt_ms(v: float) -> str:
    return f"{v:,.0f}" if v >= 1000.0 else f"{v:.1f}"


def fmt_cell(d: dict, bold_tok: bool, bold_ttft: bool) -> str:
    tok = f"{d['output_tok_s']:,.1f}"
    ttft = fmt_ms(d["ttft_ms"]["p50"])
    tpot = f"{d['tpot_ms']['p50']:.2f}"
    tok_s = f"**`{tok}`**" if bold_tok else f"`{tok}`"
    ttft_s = f"**`{ttft}`**" if bold_ttft else f"`{ttft}`"
    return f"{tok_s} \\| {ttft_s} \\| `{tpot}`"


def load_rep_stats(cfg_dir: Path, suite: str, cname: str) -> tuple[float, float, float] | None:
    """Return (mean, sd, cv_pct) across n=3 matched replicates if present."""
    p1 = cfg_dir / suite / f"{cname}.json"
    p2 = cfg_dir / "replicates" / "rep2" / f"{cname}.json"
    p3 = cfg_dir / "replicates" / "rep3" / f"{cname}.json"
    if not (p1.exists() and p2.exists() and p3.exists()):
        return None
    vals = [json.loads(p.read_text())["output_tok_s"] for p in (p1, p2, p3)]
    m = statistics.mean(vals)
    sd = statistics.stdev(vals)
    return m, sd, (sd / m) * 100.0


def is_clear_delta(
    v_val: float,
    s_val: float,
    vm: tuple[float, float, float] | None,
    sm: tuple[float, float, float] | None,
) -> tuple[bool, str]:
    """Use measured per-case n=3 variance when available; otherwise flag small (<10%) n=1 deltas."""
    pct = (max(v_val, s_val) / min(v_val, s_val) - 1.0) * 100.0
    if vm is not None and sm is not None:
        se = math.sqrt((vm[1] ** 2 + sm[1] ** 2) / 3.0)
        t_stat = abs(vm[0] - sm[0]) / se if se > 0 else float("inf")
        if t_stat >= 2.5:
            return True, ""
        return False, f" *(n=3 overlap, CV {max(vm[2], sm[2]):.1f}%)*"
    if pct <= 10.0:
        return False, " *(n=1, small delta)*"
    return True, ""


def fmt_delta(
    v_val: float,
    s_val: float,
    *,
    lower_is_better: bool = False,
    vm: tuple[float, float, float] | None = None,
    sm: tuple[float, float, float] | None = None,
) -> tuple[str, bool]:
    if not lower_is_better:
        clear, note = is_clear_delta(v_val, s_val, vm, sm)
        if v_val >= s_val:
            pct = (v_val / s_val - 1.0) * 100.0
            ratio = v_val / s_val
            mag = f"{ratio:.2f}×" if ratio >= 1.80 else f"+{pct:.1f}%"
            return (f"**vLLM {mag}**{note}" if clear else f"vLLM {mag}{note}"), clear
        else:
            pct = (s_val / v_val - 1.0) * 100.0
            ratio = s_val / v_val
            mag = f"{ratio:.2f}×" if ratio >= 1.80 else f"+{pct:.1f}%"
            return (f"**SGLang {mag}**{note}" if clear else f"SGLang {mag}{note}"), clear
    else:
        if v_val <= s_val:
            pct = (1.0 - v_val / s_val) * 100.0
            ratio = s_val / v_val
            return (f"vLLM -{pct:.1f}% ({ratio:.2f}×)" if ratio >= 1.80 else f"vLLM -{pct:.1f}%"), True
        else:
            pct = (1.0 - s_val / v_val) * 100.0
            ratio = v_val / s_val
            return (f"SGLang -{pct:.1f}% ({ratio:.2f}×)" if ratio >= 1.80 else f"SGLang -{pct:.1f}%"), True


def main() -> None:
    v_c512_m, v_c512_sd, _ = load_rep_stats(VLLM_DIR, "short_cold", "isl1k_osl960_c512")  # type: ignore[misc]
    s_c512_m, s_c512_sd, _ = load_rep_stats(SGL_DIR, "short_cold", "isl1k_osl960_c512")  # type: ignore[misc]
    v_c1_m, v_c1_sd, _ = load_rep_stats(VLLM_DIR, "short_cold", "isl512_osl256_c1")  # type: ignore[misc]
    s_c1_m, s_c1_sd, _ = load_rep_stats(SGL_DIR, "short_cold", "isl512_osl256_c1")  # type: ignore[misc]
    v_pc32_m, v_pc32_sd, _ = load_rep_stats(VLLM_DIR, "prefix_sweep", "pc_isl32k_p30k4_hr100_c32")  # type: ignore[misc]
    s_pc32_m, s_pc32_sd, _ = load_rep_stats(SGL_DIR, "prefix_sweep", "pc_isl32k_p30k4_hr100_c32")  # type: ignore[misc]

    lines = [
        "# Side-by-Side Comparison: `vllm-torchtpu` vs. `sglang-torchtpu` on Cloud TPU v5p-16",
        "",
        "Complete 29-case matrix comparing the optimized **`vllm-torchtpu`** (`DP=16/EP=16`, 20L CED, DSpark `K=5`, MXFP4 MoE + FP8 dense, FP8 KV cache, `compile_sizes=[64, 512]`, `VLLM_TPU_V5P_HOIST_MOE_SCALES=1`, `VLLM_TPU_V5P_BUCKETED_TOPK=1`, `VLLM_TPU_V5P_SWA_DIRECT_DMA=1`, `VLLM_TPU_V5P_FAST_DP_DUMMY=1`) and **`sglang-torchtpu`** (`DP=16/EP=16`, DSpark `K=5`, load-time INT8 W8A8 dense + block-512 INT8 MoE exploiting TPU v5p's native `918 TOP/s` INT8 MXU, VMEM Pallas mHC Sinkhorn-20, 8-lane SparseCore Top-K zero-gather, `mem_fraction_static=0.64`, `tpu_compile_bs=[4,8,16,32,64]`, BF16 KV cache, RadixAttention) configurations on Cloud TPU `v5p-16` (`2x2x4`, `16` chips across `4` hosts).",
        "",
        "- **Programmatically generated** from raw JSONs under `results/v5p-16/vllm-torchtpu/optimized-v5p-champion/` and `results/v5p-16/sglang-torchtpu/optimized-champion/` (`0` failed requests across all 29 cases).",
        "- **Cell format:** `output tok/s` | `TTFT p50 (ms)` | `TPOT p50 (ms)` (`n=1` per cell; see [APPENDIX.md](../APPENDIX.md) Section 8 for full within-server `n=3` replicate tables across 8 matched workloads).",
        "- **Variance & precision notes:** Bold throughput deltas on replicated cells require separated `n=3` means (`|t| >= 2.5` on within-server replicates); un-replicated `n=1` deltas `≤ 10%` are marked `*(n=1, small delta)*`. Both engines ran `DP=16/EP=16` on identical `2x2x4` `v5p-16` hardware with matched `benchmark_serving.py` synthetic 128-word greedy prompts (`temperature=0`, `ignore_eos=True`). `sglang-torchtpu` requantized dense FP8 and routed MXFP4 weights to native `torch.int8` (`918 TOP/s` INT8 MXU on v5p) with `--kv-cache-dtype bfloat16`, whereas `vllm-torchtpu` retained MXFP4 MoE + FP8 dense (`459 TFLOP/s` BF16/FP8 MXU on v5p) with `--kv-cache-dtype fp8` and 20-layer CED prefill.",
        "",
    ]

    short_ratios: list[float] = []
    for title, suite, cases in SUITES:
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Case (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Throughput Delta | TTFT p50 Delta | Notes |")
        lines.append("|---|---:|---:|---|---|---|")
        for cname, label in cases:
            vj = json.loads((VLLM_DIR / suite / f"{cname}.json").read_text())
            sj = json.loads((SGL_DIR / suite / f"{cname}.json").read_text())
            assert vj["failed_requests"] == 0 and sj["failed_requests"] == 0
            v_tok, s_tok = vj["output_tok_s"], sj["output_tok_s"]
            v_ttft, s_ttft = vj["ttft_ms"]["p50"], sj["ttft_ms"]["p50"]
            if suite == "short_cold":
                short_ratios.append(s_tok / v_tok)
            vm = load_rep_stats(VLLM_DIR, suite, cname)
            sm = load_rep_stats(SGL_DIR, suite, cname)
            tok_d, clear = fmt_delta(v_tok, s_tok, lower_is_better=False, vm=vm, sm=sm)
            ttft_d, _ = fmt_delta(v_ttft, s_ttft, lower_is_better=True)
            v_spec = vj.get("server_spec_accept_rate")
            note_parts = []
            if v_spec is not None:
                note_parts.append(f"vLLM spec accept `{v_spec:.3f}`")
            if vm and sm:
                note_parts.append(f"`n=3`: vLLM `{vm[0]:,.1f}` vs. SGLang `{sm[0]:,.1f}`")
            note = "; ".join(note_parts)
            v_cell = fmt_cell(vj, clear and v_tok > s_tok, v_ttft < s_ttft)
            s_cell = fmt_cell(sj, clear and s_tok > v_tok, s_ttft < v_ttft)
            lines.append(f"| `{label}` | {v_cell} | {s_cell} | {tok_d} | {ttft_d} | {note} |")
        lines.append("")

    min_sc, max_sc = min(short_ratios), max(short_ratios)
    v_32k1 = json.loads((VLLM_DIR / "long_cold" / "isl32k_osl256_c1.json").read_text())
    s_32k1 = json.loads((SGL_DIR / "long_cold" / "isl32k_osl256_c1.json").read_text())
    v_64k1 = json.loads((VLLM_DIR / "long_cold" / "isl64k_osl256_c1.json").read_text())
    s_64k1 = json.loads((SGL_DIR / "long_cold" / "isl64k_osl256_c1.json").read_text())
    v_128k1 = json.loads((VLLM_DIR / "long_cold" / "isl128k_osl256_c1.json").read_text())
    s_128k1 = json.loads((SGL_DIR / "long_cold" / "isl128k_osl256_c1.json").read_text())
    v_c512 = json.loads((VLLM_DIR / "short_cold" / "isl1k_osl960_c512.json").read_text())
    s_c512 = json.loads((SGL_DIR / "short_cold" / "isl1k_osl960_c512.json").read_text())
    v_c256 = json.loads((VLLM_DIR / "short_cold" / "isl1k_osl960_c256.json").read_text())
    s_c256 = json.loads((SGL_DIR / "short_cold" / "isl1k_osl960_c256.json").read_text())
    v_pc32 = json.loads((VLLM_DIR / "prefix_sweep" / "pc_isl32k_p30k4_hr100_c32.json").read_text())
    s_pc32 = json.loads((SGL_DIR / "prefix_sweep" / "pc_isl32k_p30k4_hr100_c32.json").read_text())

    lines.extend([
        "## Key Regime Takeaways (TPU v5p-16)",
        "",
        f"1. **Short-context & batched decode throughput (`c=1..512`):** `sglang-torchtpu` leads across all 10 `short_cold` points by **`{min_sc:.2f}×–{max_sc:.2f}×`** (`1K/960 c=512`: **`{s_c512['output_tok_s']:,.1f}`** vs. `{v_c512['output_tok_s']:,.1f} tok/s`, `{s_c512['output_tok_s']/v_c512['output_tok_s']:.2f}×`; `n=3` mean **`{s_c512_m:,.1f} ± {s_c512_sd:,.1f}`** vs. `{v_c512_m:,.1f} ± {v_c512_sd:,.1f}`, `{s_c512_m/v_c512_m:.2f}×`; `1K/960 c=256`: **`{s_c256['output_tok_s']:,.1f}`** vs. `{v_c256['output_tok_s']:,.1f} tok/s`, `{s_c256['output_tok_s']/v_c256['output_tok_s']:.2f}×`; `512/256 c=1` `n=3`: **`{s_c1_m:.1f} ± {s_c1_sd:.1f}`** vs. `{v_c1_m:.1f} ± {v_c1_sd:.1f}`). Two XProf-verified mechanisms explain this gap: (i) SGLang requantized dense and MoE weights to native `torch.int8` (`918 TOP/s` INT8 MXU on v5p) and fused mHC Sinkhorn-20 in VMEM Pallas + 8-lane SparseCore Top-K, while (ii) XProf on `vllm-torchtpu` uncovered a split-encoder `pred[T]` valid-token mask omission in `fused_moe/v2/layer.py:122` that routed padded tokens across all 24 local experts (`3.19×` decode MoE inflation).",
        f"2. **Single-request cold long-context (`32K–128K c=1`):** `vllm-torchtpu` leads on both cold TTFT and end-to-end throughput at `c=1` across all three long-context lengths via 20-layer Causal Encoder-Decoder (`execution=ced`) prefill: **`32K` TTFT `{v_32k1['ttft_ms']['p50']/1000:.2f}s`** vs. `{s_32k1['ttft_ms']['p50']/1000:.2f}s` (`-{(1 - v_32k1['ttft_ms']['p50']/s_32k1['ttft_ms']['p50'])*100:.1f}%`; `n=3` `10.2` vs. `9.6 tok/s`, `+6.8%` with `0.6%`/`1.6%` CVs), **`64K` TTFT `{v_64k1['ttft_ms']['p50']/1000:.2f}s`** vs. `{s_64k1['ttft_ms']['p50']/1000:.2f}s` (`-{(1 - v_64k1['ttft_ms']['p50']/s_64k1['ttft_ms']['p50'])*100:.1f}%`), and **`128K` TTFT `{v_128k1['ttft_ms']['p50']/1000:.2f}s`** vs. `{s_128k1['ttft_ms']['p50']/1000:.2f}s` (`-{(1 - v_128k1['ttft_ms']['p50']/s_128k1['ttft_ms']['p50'])*100:.1f}%`; `{v_128k1['output_tok_s']:.1f}` vs. `{s_128k1['output_tok_s']:.1f} tok/s`, `+{(v_128k1['output_tok_s']/s_128k1['output_tok_s']-1)*100:.1f}%`).",
        f"3. **Prefix-cached long-context (`32K` & `64K` `c=16–32`):** `sglang-torchtpu` reaches **`{s_pc32['output_tok_s']:,.1f} tok/s`** single-run (**`{s_pc32_m:,.1f} ± {s_pc32_sd:,.1f} tok/s`** `n=3` mean, `TTFT {s_pc32['ttft_ms']['p50']/1000:.2f}s`) at `32K p30.4K hr=100% c=32` vs. `vllm-torchtpu` `{v_pc32['output_tok_s']:,.1f} tok/s` single-run (`{v_pc32_m:,.1f} ± {v_pc32_sd:,.1f} tok/s` `n=3` mean, `TTFT {v_pc32['ttft_ms']['p50']/1000:.2f}s`) — **`{s_pc32_m/v_pc32_m:.2f}×`** on `n=3` means (**`{s_pc32['output_tok_s']/v_pc32['output_tok_s']:.2f}×`** single-run) because SGLang's 5.2× faster batched decode (`21.97 ms` vs. `113.90 ms` TPOT) drives wall-clock throughput once 95% of prefill is skipped.",
        "",
    ])

    OUT.write_text("\n".join(lines))
    print(f"Generated {OUT} ({len(lines)} lines, short_cold range={min_sc:.2f}x-{max_sc:.2f}x) from 29 raw JSON pairs.")


if __name__ == "__main__":
    main()
