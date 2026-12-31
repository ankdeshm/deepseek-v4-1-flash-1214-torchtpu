# Side-by-Side Comparison: `vllm-torchtpu` vs. `sglang-torchtpu` on Cloud TPU v5p-16

Complete 29-case matrix comparing the optimized **`vllm-torchtpu`** (`DP=16/EP=16`, 20L CED, DSpark `K=5`, MXFP4 MoE + FP8 dense, FP8 KV cache, `compile_sizes=[64, 512]`, `VLLM_TPU_V5P_HOIST_MOE_SCALES=1`, `VLLM_TPU_V5P_BUCKETED_TOPK=1`, `VLLM_TPU_V5P_SWA_DIRECT_DMA=1`, `VLLM_TPU_V5P_FAST_DP_DUMMY=1`) and **`sglang-torchtpu`** (`DP=16/EP=16`, DSpark `K=5`, load-time INT8 W8A8 dense + block-512 INT8 MoE exploiting TPU v5p's native `918 TOP/s` INT8 MXU, VMEM Pallas mHC Sinkhorn-20, 8-lane SparseCore Top-K zero-gather, `mem_fraction_static=0.64`, `tpu_compile_bs=[4,8,16,32,64]`, BF16 KV cache, RadixAttention) configurations on Cloud TPU `v5p-16` (`2x2x4`, `16` chips across `4` hosts).

- **Programmatically generated** from raw JSONs under `results/v5p-16/vllm-torchtpu/optimized-v5p-champion/` and `results/v5p-16/sglang-torchtpu/optimized-champion/` (`0` failed requests across all 29 cases).
- **Cell format:** `output tok/s` | `TTFT p50 (ms)` | `TPOT p50 (ms)` (`n=1` per cell; see [APPENDIX.md](../APPENDIX.md) Section 8 for full within-server `n=3` replicate tables across 8 matched workloads).
- **Variance & precision notes:** Bold throughput deltas on replicated cells require separated `n=3` means (`|t| >= 2.5` on within-server replicates); un-replicated `n=1` deltas `≤ 10%` are marked `*(n=1, small delta)*`. Both engines ran `DP=16/EP=16` on identical `2x2x4` `v5p-16` hardware with matched `benchmark_serving.py` synthetic 128-word greedy prompts (`temperature=0`, `ignore_eos=True`). `sglang-torchtpu` requantized dense FP8 and routed MXFP4 weights to native `torch.int8` (`918 TOP/s` INT8 MXU on v5p) with `--kv-cache-dtype bfloat16`, whereas `vllm-torchtpu` retained MXFP4 MoE + FP8 dense (`459 TFLOP/s` BF16/FP8 MXU on v5p) with `--kv-cache-dtype fp8` and 20-layer CED prefill.

## 1. Short-Context Cold Throughput & Latency (`short_cold`, 10 cases)

| Case (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Throughput Delta | TTFT p50 Delta | Notes |
|---|---:|---:|---|---|---|
| `512/256 c=1` | `28.1` \| **`544.2`** \| `23.79` | **`58.8`** \| `961.2` \| `12.07` | **SGLang 2.09×** | vLLM -43.4% | vLLM spec accept `0.523`; `n=3`: vLLM `36.0` vs. SGLang `64.2` |
| `512/256 c=16` | `408.8` \| **`769.7`** \| `32.22` | **`697.9`** \| `1,241` \| `12.01` | **SGLang +70.7%** | vLLM -38.0% | vLLM spec accept `0.675` |
| `512/256 c=64` | `1,089.8` \| **`1,458`** \| `47.16` | **`1,867.7`** \| `1,698` \| `19.46` | **SGLang +71.4%** | vLLM -14.1% | vLLM spec accept `0.648`; `n=3`: vLLM `977.9` vs. SGLang `2,086.7` |
| `512/256 c=256` | `1,923.4` \| **`2,175`** \| `88.87` | **`3,279.3`** \| `2,279` \| `56.10` | **SGLang +70.5%** | vLLM -4.6% | vLLM spec accept `0.625`; `n=3`: vLLM `2,042.8` vs. SGLang `3,477.1` |
| `1K/256 c=1` | `23.3` \| `4,814` \| `24.00` | **`56.5`** \| **`1,266`** \| `12.49` | **SGLang 2.42×** | SGLang -73.7% (3.80×) | vLLM spec accept `0.612` |
| `1K/256 c=64` | `972.9` \| `2,290` \| `50.83` | **`1,625.5`** \| **`1,909`** \| `26.88` | **SGLang +67.1%** | SGLang -16.6% | vLLM spec accept `0.603` |
| `1K/256 c=256` | `1,893.7` \| `3,742` \| `90.00` | **`2,542.7`** \| **`2,782`** \| `71.28` | **SGLang +34.3%** | SGLang -25.6% | vLLM spec accept `0.620` |
| `1K/960 c=64` | `1,469.6` \| **`1,858`** \| `36.10` | **`2,974.9`** \| `2,141` \| `17.06` | **SGLang 2.02×** | vLLM -13.2% | vLLM spec accept `0.796` |
| `1K/960 c=256` | `2,472.7` \| `3,016` \| `73.79` | **`5,797.2`** \| **`2,645`** \| `34.62` | **SGLang 2.34×** | SGLang -12.3% | vLLM spec accept `0.787` |
| `1K/960 c=512` | `3,497.0` \| `21,639` \| `76.71` | **`6,637.9`** \| **`14,638`** \| `44.69` | **SGLang 1.90×** | SGLang -32.4% | vLLM spec accept `0.796`; `n=3`: vLLM `3,718.4` vs. SGLang `6,688.8` |

## 2. Long-Context Cold Scaling (`long_cold`, 32K–128K, 7 cases)

| Case (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Throughput Delta | TTFT p50 Delta | Notes |
|---|---:|---:|---|---|---|
| `32K/256 c=1` | **`10.1`** \| **`18,496`** \| `26.29` | `9.6` \| `22,894` \| `14.55` | **vLLM +4.8%** | vLLM -19.2% | vLLM spec accept `0.551`; `n=3`: vLLM `10.2` vs. SGLang `9.6` |
| `32K/256 c=16` | `71.6` \| **`21,892`** \| `89.40` | **`82.6`** \| `23,695` \| `60.38` | **SGLang +15.3%** | vLLM -7.6% | vLLM spec accept `0.562` |
| `32K/256 c=32` | `106.8` \| `26,807` \| `103.96` | **`133.2`** \| **`24,426`** \| `101.08` | **SGLang +24.7%** | SGLang -8.9% | vLLM spec accept `0.521`; `n=3`: vLLM `88.8` vs. SGLang `134.2` |
| `64K/256 c=1` | **`5.9`** \| **`35,783`** \| `30.09` | `5.1` \| `46,350` \| `14.03` | **vLLM +14.2%** | vLLM -22.8% | vLLM spec accept `0.536` |
| `64K/256 c=16` | `49.3` \| **`42,776`** \| `95.30` | **`78.2`** \| `47,258` \| `18.64` | **SGLang +58.6%** | vLLM -9.5% | vLLM spec accept `0.566` |
| `128K/256 c=1` | **`3.2`** \| **`71,203`** \| `36.95` | `2.6` \| `94,400` \| `13.89` | **vLLM +21.4%** | vLLM -24.6% | vLLM spec accept `0.497` |
| `128K/256 c=8` | `14.1` \| **`80,125`** \| `110.94` | **`17.9`** \| `110,205` \| `16.14` | **SGLang +27.0%** | vLLM -27.3% | vLLM spec accept `0.498` |

## 3. Prefix-Caching Length & Hit-Rate Sweep (`prefix_sweep`, 12 cases)

| Case (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Throughput Delta | TTFT p50 Delta | Notes |
|---|---:|---:|---|---|---|
| `1.5K p0 hr0 c=64` | `979.6` \| `2,709` \| `45.56` | **`1,377.9`** \| **`2,440`** \| `31.11` | **SGLang +40.7%** | SGLang -9.9% | vLLM spec accept `0.606` |
| `1.5K p768 hr100 c=64` | `623.9` \| **`1,776`** \| `65.00` | **`1,218.0`** \| `2,621` \| `27.94` | **SGLang 1.95×** | vLLM -32.2% | vLLM spec accept `0.438` |
| `1.5K p1280 hr50 c=64` | `854.8` \| **`2,144`** \| `54.69` | **`1,435.3`** \| `2,771` \| `24.61` | **SGLang +67.9%** | vLLM -22.6% | vLLM spec accept `0.609` |
| `1.5K p1280 hr80 c=64` | `1,112.2` \| **`1,976`** \| `43.26` | **`1,282.9`** \| `2,096` \| `32.07` | **SGLang +15.3%** | vLLM -5.7% | vLLM spec accept `0.612` |
| `1.5K p1280 hr100 c=64` | `915.7` \| `1,455` \| `47.40` | **`1,524.2`** \| **`1,380`** \| `20.29` | **SGLang +66.5%** | SGLang -5.2% | vLLM spec accept `0.504` |
| `32K p0 hr0 c=32` | `85.3` \| `26,237` \| `102.89` | **`134.6`** \| **`24,362`** \| `102.20` | **SGLang +57.7%** | SGLang -7.1% | vLLM spec accept `0.541` |
| `32K p16K hr100 c=32` | `156.6` \| `16,818` \| `105.51` | **`239.2`** \| **`13,538`** \| `59.54` | **SGLang +52.7%** | SGLang -19.5% | vLLM spec accept `0.504` |
| `32K p25.6K hr50 c=32` | `120.3` \| `23,892` \| `109.11` | `109.7` \| **`22,686`** \| `185.16` | vLLM +9.6% *(n=1, small delta)* | SGLang -5.0% | vLLM spec accept `0.511` |
| `32K p25.6K hr80 c=32` | `172.0` \| `13,110` \| `97.53` | `158.2` \| **`11,315`** \| `119.34` | vLLM +8.7% *(n=1, small delta)* | SGLang -13.7% | vLLM spec accept `0.586` |
| `32K p25.6K hr100 c=32` | `182.9` \| `8,164` \| `111.46` | **`395.0`** \| **`6,485`** \| `35.15` | **SGLang 2.16×** | SGLang -20.6% | vLLM spec accept `0.517` |
| `32K p30.4K hr100 c=32` | `193.9` \| `5,075` \| `113.90` | **`827.1`** \| **`3,375`** \| `21.97` | **SGLang 4.26×** | SGLang -33.5% | vLLM spec accept `0.521`; `n=3`: vLLM `201.8` vs. SGLang `747.0` |
| `64K p51.2K hr100 c=16` | `64.5` \| `13,734` \| `117.40` | **`247.6`** \| **`11,335`** \| `18.10` | **SGLang 3.84×** | SGLang -17.5% | vLLM spec accept `0.534`; `n=3`: vLLM `75.0` vs. SGLang `227.5` |

## Key Regime Takeaways (TPU v5p-16)

1. **Short-context & batched decode throughput (`c=1..512`):** `sglang-torchtpu` leads across all 10 `short_cold` points by **`1.34×–2.42×`** (`1K/960 c=512`: **`6,637.9`** vs. `3,497.0 tok/s`, `1.90×`; `n=3` mean **`6,688.8 ± 144.1`** vs. `3,718.4 ± 219.0`, `1.80×`; `1K/960 c=256`: **`5,797.2`** vs. `2,472.7 tok/s`, `2.34×`; `512/256 c=1` `n=3`: **`64.2 ± 4.9`** vs. `36.0 ± 6.9`). Two XProf-verified mechanisms explain this gap: (i) SGLang requantized dense and MoE weights to native `torch.int8` (`918 TOP/s` INT8 MXU on v5p) and fused mHC Sinkhorn-20 in VMEM Pallas + 8-lane SparseCore Top-K, while (ii) XProf on `vllm-torchtpu` uncovered a split-encoder `pred[T]` valid-token mask omission in `fused_moe/v2/layer.py:122` that routed padded tokens across all 24 local experts (`3.19×` decode MoE inflation).
2. **Single-request cold long-context (`32K–128K c=1`):** `vllm-torchtpu` leads on both cold TTFT and end-to-end throughput at `c=1` across all three long-context lengths via 20-layer Causal Encoder-Decoder (`execution=ced`) prefill: **`32K` TTFT `18.50s`** vs. `22.89s` (`-19.2%`; `n=3` `10.2` vs. `9.6 tok/s`, `+6.8%` with `0.6%`/`1.6%` CVs), **`64K` TTFT `35.78s`** vs. `46.35s` (`-22.8%`), and **`128K` TTFT `71.20s`** vs. `94.40s` (`-24.6%`; `3.2` vs. `2.6 tok/s`, `+21.4%`).
3. **Prefix-cached long-context (`32K` & `64K` `c=16–32`):** `sglang-torchtpu` reaches **`827.1 tok/s`** single-run (**`747.0 ± 102.2 tok/s`** `n=3` mean, `TTFT 3.38s`) at `32K p30.4K hr=100% c=32` vs. `vllm-torchtpu` `193.9 tok/s` single-run (`201.8 ± 7.1 tok/s` `n=3` mean, `TTFT 5.08s`) — **`3.70×`** on `n=3` means (**`4.26×`** single-run) because SGLang's 5.2× faster batched decode (`21.97 ms` vs. `113.90 ms` TPOT) drives wall-clock throughput once 95% of prefill is skipped.
