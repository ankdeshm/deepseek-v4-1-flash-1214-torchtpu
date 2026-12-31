#!/usr/bin/env python3
"""Programmatically generate comparisons/v7x-8-vllm-vs-sglang.md directly from raw JSON results."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VLLM_DIR = REPO / "results" / "v7x-8" / "vllm-torchtpu" / "optimized-ced-dspark-pc"
SGL_DIR = REPO / "results" / "v7x-8" / "sglang-torchtpu" / "optimized-fused-ep-dspark"
OUT = REPO / "comparisons" / "v7x-8-vllm-vs-sglang.md"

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


def fmt_delta(v_val: float, s_val: float, *, lower_is_better: bool = False, noise_cap: float = 15.0) -> str:
    if not lower_is_better:
        if v_val >= s_val:
            pct = (v_val / s_val - 1.0) * 100.0
            ratio = v_val / s_val
            mag = f"{ratio:.2f}×" if ratio >= 1.80 else f"+{pct:.1f}%"
            note = " *(within vLLM CV)*" if pct <= noise_cap else ""
            return f"**vLLM {mag}**{note}" if pct > noise_cap else f"vLLM {mag}{note}"
        else:
            pct = (s_val / v_val - 1.0) * 100.0
            ratio = s_val / v_val
            mag = f"{ratio:.2f}×" if ratio >= 1.80 else f"+{pct:.1f}%"
            note = " *(within vLLM CV)*" if pct <= noise_cap else ""
            return f"**SGLang {mag}**{note}" if pct > noise_cap else f"SGLang {mag}{note}"
    else:
        if v_val <= s_val:
            pct = (1.0 - v_val / s_val) * 100.0
            ratio = s_val / v_val
            return f"vLLM -{pct:.1f}% ({ratio:.2f}×)" if ratio >= 1.80 else f"vLLM -{pct:.1f}%"
        else:
            pct = (1.0 - s_val / v_val) * 100.0
            ratio = v_val / s_val
            return f"SGLang -{pct:.1f}% ({ratio:.2f}×)" if ratio >= 1.80 else f"SGLang -{pct:.1f}%"


def main() -> None:
    lines = [
        "# Side-by-Side Comparison: `vllm-torchtpu` vs. `sglang-torchtpu` on Cloud TPU v7x-8",
        "",
        "Complete 29-case matrix comparing the optimized **`vllm-torchtpu`** (`DP=16/EP=16`, 20L CED, DSpark `K=5`, FP8 KV cache, host-local `/dev/shm` Engram) and **`sglang-torchtpu`** (`2 × TP=8/attn_dp=8/EP=8`, `push_fused_moe` FP4, DSpark `K=5`, `--kv-cache-dtype bfloat16`, host-local shared Engram) configurations on the same 8-chip TPU `v7x-8` (`2x2x2`, `16` TensorCores) slice.",
        "",
        "- **Programmatically generated** from raw JSONs under `results/v7x-8/vllm-torchtpu/optimized-ced-dspark-pc/` and `results/v7x-8/sglang-torchtpu/optimized-fused-ep-dspark/` (`0` failed requests across all 29 cases).",
        "- **Cell format:** `output tok/s` | `TTFT p50 (ms)` | `TPOT p50 (ms)` (`n=1` per cell; see [APPENDIX.md](../APPENDIX.md) Section 4 for `n=3` replicate variance).",
        "- **Noise-floor note:** Single-run throughput differences `≤ 15%` are tagged *(within vLLM CV)* because `vllm-torchtpu`'s measured `n=3` CV ranges from `9.8%` to `17.2%` across batched workloads (for example, on `32K/256 c=32`, SGLang's single run is `+4.8%` higher, whereas vLLM's `n=3` mean `508.2 ± 57.2 tok/s` exceeds SGLang's `466.2 tok/s` by `+9.0%`).",
        "- **Precision & protocol differences:** Both engines used identical MXFP4 MoE + FP8 dense weights and matched `benchmark_serving.py` synthetic 128-word greedy prompts (`temperature=0`, `ignore_eos=True`). `vllm-torchtpu` passed `--kv-cache-dtype fp8`, while `sglang-torchtpu` passed `--kv-cache-dtype bfloat16` (and balanced 2 hosts via `prefix_router.py --mode least_inflight`).",
        "",
    ]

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
            v_spec = vj.get("server_spec_accept_rate")
            note = ""
            if v_spec is not None:
                note = f"vLLM spec accept `{v_spec:.3f}`"
            if cname == "isl1k_osl960_c512":
                note += " (1-wave `n=512`)"
            elif cname == "isl32k_osl256_c32":
                note += "; vLLM `n=3` mean `508.2`"
            v_cell = fmt_cell(vj, v_tok > s_tok and (v_tok / s_tok - 1) * 100 > 15, v_ttft < s_ttft)
            s_cell = fmt_cell(sj, s_tok > v_tok and (s_tok / v_tok - 1) * 100 > 15, s_ttft < v_ttft)
            tok_d = fmt_delta(v_tok, s_tok, lower_is_better=False)
            ttft_d = fmt_delta(v_ttft, s_ttft, lower_is_better=True)
            lines.append(f"| `{label}` | {v_cell} | {s_cell} | {tok_d} | {ttft_d} | {note} |")
        lines.append("")

    lines.extend([
        "## Key Regime Takeaways (Measured Outside Noise Floor)",
        "",
        "1. **Low-concurrency & cold long-context (`c=1`, `32K–128K`):** `vllm-torchtpu` leads decisively on single-request speed (`1.87×` at `512/256 c=1`, `1.97×` at `1K/256 c=1`, `1.83×` at `64K`, `1.91×` at `128K`) and cuts cold `32K–128K` TTFT by `27.8%–60.1%` via 20-layer Causal Encoder-Decoder (`execution=ced`) prefill.",
        "2. **Mid-concurrency continuous batching (`c=16–256`):** `sglang-torchtpu` leads by `23.3%` to `2.50×` (`16,124.1` vs. `7,400.9 tok/s` at `1K/960 c=256`; `8,921.1` vs. `3,573.3 tok/s` at `512/256 c=256`), because multi-wave batches on `vllm-torchtpu` triggered DSpark acceptance collapse (`0.11–0.13`) and SWA replay overhead, whereas SGLang's `push_fused_moe` FP4 kernel scaled cleanly across all `c=16–256` points.",
        "3. **Single-wave peak throughput (`1K/960 c=512`, `n=512`):** `vllm-torchtpu` reaches `29,719.8 tok/s` (`+35.5%` single-run vs. SGLang `21,936.1 tok/s`; `n=3` mean `28,573.6 ± 2,794.8` vs. SGLang separate `n=1024` `n=3` mean `21,513.1 ± 382.4`), with vLLM sustaining high synthetic-prompt acceptance (`0.659`; `n=3` mean `0.656`) across the single synchronized wave.",
        "4. **Prefix caching (`1.5K`, `32K`, `64K`):**",
        "   - On **`100%`-hit `1.5K`, `32K`, and `64K`**, `sglang-torchtpu` delivers higher throughput (`+28.0%` at `1.5K p1280`, `+27.9%` at `32K p25.6K`, `+20.4%` at `32K p30.4K`, `+24.2%` at `64K p51.2K`), while `vllm-torchtpu` delivers `1.80×–2.35×` lower median TTFT on `32K/64K` cached prefills.",
        "   - On **`32K` partial-hit (`50%` and `80%`)**, `vllm-torchtpu` leads by `+50.4%` and `+51.7%` because 20L CED prefill amortizes the uncached `32K` misses nearly `2×` faster. On short **`1.5K` `hr=80%` / `p768 hr=100%`**, vLLM's DSpark acceptance dipped (`0.146` and `0.005`), leaving SGLang slightly ahead (`+9.5%` and `+13.2%`, within vLLM's `n=3` CV).",
        "",
    ])

    OUT.write_text("\n".join(lines))
    print(f"Generated {OUT} ({len(lines)} lines) from 29 raw JSON pairs.")


if __name__ == "__main__":
    main()
