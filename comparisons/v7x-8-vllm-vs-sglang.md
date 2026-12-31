# Side-by-Side Comparison: `vllm-torchtpu` vs. `sglang-torchtpu` on Cloud TPU v7x-8

Complete 29-case matrix comparing the optimized **`vllm-torchtpu`** (`DP=16/EP=16`, 20L CED, DSpark `K=5`, FP8 KV cache, host-local `/dev/shm` Engram) and **`sglang-torchtpu`** (`2 × TP=8/attn_dp=8/EP=8`, `push_fused_moe` FP4, DSpark `K=5`, `--kv-cache-dtype bfloat16`, host-local shared Engram) configurations on the same 8-chip TPU `v7x-8` (`2x2x2`, `16` TensorCores) slice.

- **Programmatically generated** from raw JSONs under `results/v7x-8/vllm-torchtpu/optimized-ced-dspark-pc/` and `results/v7x-8/sglang-torchtpu/optimized-fused-ep-dspark/` (`0` failed requests across all 29 cases).
- **Cell format:** `output tok/s` | `TTFT p50 (ms)` | `TPOT p50 (ms)` (`n=1` per cell; see [APPENDIX.md](../APPENDIX.md) Section 4 for `n=3` replicate variance).
- **Noise-floor note:** Single-run throughput differences `≤ 15%` are tagged *(within vLLM CV)* because `vllm-torchtpu`'s measured `n=3` CV ranges from `9.8%` to `17.2%` across batched workloads (for example, on `32K/256 c=32`, SGLang's single run is `+4.8%` higher, whereas vLLM's `n=3` mean `508.2 ± 57.2 tok/s` exceeds SGLang's `466.2 tok/s` by `+9.0%`).
- **Precision & protocol differences:** Both engines used identical MXFP4 MoE + FP8 dense weights and matched `benchmark_serving.py` synthetic 128-word greedy prompts (`temperature=0`, `ignore_eos=True`). `vllm-torchtpu` passed `--kv-cache-dtype fp8`, while `sglang-torchtpu` passed `--kv-cache-dtype bfloat16` (and balanced 2 hosts via `prefix_router.py --mode least_inflight`).

## 1. Short-Context Cold Throughput & Latency (`short_cold`, 10 cases)

| Case (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Throughput Delta | TTFT p50 Delta | Notes |
|---|---:|---:|---|---|---|
| `512/256 c=1` | **`235.4`** \| **`206.3`** \| `3.27` | `126.0` \| `375.4` \| `6.00` | **vLLM 1.87×** | vLLM -45.0% (1.82×) | vLLM spec accept `0.661` |
| `512/256 c=16` | `1,393.2` \| **`214.6`** \| `9.98` | **`1,737.7`** \| `506.7` \| `6.60` | **SGLang +24.7%** | vLLM -57.6% (2.36×) | vLLM spec accept `0.650` |
| `512/256 c=64` | `2,736.2` \| **`571.0`** \| `19.02` | **`3,937.5`** \| `602.5` \| `9.60` | **SGLang +43.9%** | vLLM -5.2% | vLLM spec accept `0.668` |
| `512/256 c=256` | `3,573.3` \| **`658.7`** \| `65.98` | **`8,921.1`** \| `918.4` \| `19.08` | **SGLang 2.50×** | vLLM -28.3% | vLLM spec accept `0.111` |
| `1K/256 c=1` | **`217.7`** \| **`210.0`** \| `3.68` | `110.4` \| `407.0` \| `7.29` | **vLLM 1.97×** | vLLM -48.4% (1.94×) | vLLM spec accept `0.582` |
| `1K/256 c=64` | `3,073.6` \| `625.9` \| `17.15` | **`3,892.5`** \| **`620.0`** \| `11.02` | **SGLang +26.6%** | SGLang -0.9% | vLLM spec accept `0.652` |
| `1K/256 c=256` | `3,858.9` \| **`631.9`** \| `61.77` | **`7,710.7`** \| `967.8` \| `22.29` | **SGLang 2.00×** | vLLM -34.7% | vLLM spec accept `0.113` |
| `1K/960 c=64` | `5,250.3` \| **`418.5`** \| `10.85` | **`6,475.0`** \| `715.7` \| `7.00` | **SGLang +23.3%** | vLLM -41.5% | vLLM spec accept `0.570` |
| `1K/960 c=256` | `7,400.9` \| **`602.9`** \| `33.51` | **`16,124.1`** \| `963.6` \| `11.96` | **SGLang 2.18×** | vLLM -37.4% | vLLM spec accept `0.130` |
| `1K/960 c=512` | **`29,719.8`** \| **`2,384`** \| `10.54` | `21,936.1` \| `4,338` \| `14.73` | **vLLM +35.5%** | vLLM -45.0% (1.82×) | vLLM spec accept `0.659` (1-wave `n=512`) |

## 2. Long-Context Cold Scaling (`long_cold`, 32K–128K, 7 cases)

| Case (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Throughput Delta | TTFT p50 Delta | Notes |
|---|---:|---:|---|---|---|
| `32K/256 c=1` | `39.9` \| **`3,483`** \| `4.17` | `36.4` \| `4,823` \| `9.07` | vLLM +9.6% *(within vLLM CV)* | vLLM -27.8% | vLLM spec accept `0.476` |
| `32K/256 c=16` | `410.5` \| **`4,127`** \| `20.98` | `453.2` \| `6,674` \| `8.75` | SGLang +10.4% *(within vLLM CV)* | vLLM -38.2% | vLLM spec accept `0.471` |
| `32K/256 c=32` | `444.7` \| **`4,924`** \| `48.88` | `466.2` \| `6,745` \| `32.01` | SGLang +4.8% *(within vLLM CV)* | vLLM -27.0% | vLLM spec accept `0.454`; vLLM `n=3` mean `508.2` |
| `64K/256 c=1` | **`40.4`** \| **`5,250`** \| `4.13` | `22.1` \| `9,497` \| `8.46` | **vLLM 1.83×** | vLLM -44.7% (1.81×) | vLLM spec accept `0.494` |
| `64K/256 c=16` | `241.2` \| **`5,544`** \| `41.58` | `268.1` \| `12,868` \| `8.63` | SGLang +11.1% *(within vLLM CV)* | vLLM -56.9% (2.32×) | vLLM spec accept `0.508` |
| `128K/256 c=1` | **`23.4`** \| **`9,880`** \| `4.21` | `12.3` \| `18,725` \| `8.35` | **vLLM 1.91×** | vLLM -47.2% (1.90×) | vLLM spec accept `0.517` |
| `128K/256 c=8` | **`96.9`** \| **`10,230`** \| `40.47` | `72.3` \| `25,661` \| `9.70` | **vLLM +34.0%** | vLLM -60.1% (2.51×) | vLLM spec accept `0.518` |

## 3. Prefix-Caching Length & Hit-Rate Sweep (`prefix_sweep`, 12 cases)

| Case (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Throughput Delta | TTFT p50 Delta | Notes |
|---|---:|---:|---|---|---|
| `1.5K p0 hr0 c=64` | `3,517.5` \| **`563.5`** \| `14.92` | `3,714.0` \| `704.1` \| `10.63` | SGLang +5.6% *(within vLLM CV)* | vLLM -20.0% | vLLM spec accept `0.615` |
| `1.5K p768 hr100 c=64` | `2,011.3` \| **`591.8`** \| `29.65` | `2,277.0` \| `1,729` \| `11.59` | SGLang +13.2% *(within vLLM CV)* | vLLM -65.8% (2.92×) | vLLM spec accept `0.005` |
| `1.5K p1280 hr50 c=64` | **`3,911.4`** \| **`596.6`** \| `12.93` | `2,502.7` \| `1,500` \| `11.37` | **vLLM +56.3%** | vLLM -60.2% (2.51×) | vLLM spec accept `0.625` |
| `1.5K p1280 hr80 c=64` | `2,516.0` \| **`632.1`** \| `21.25` | `2,754.3` \| `689.1` \| `13.14` | SGLang +9.5% *(within vLLM CV)* | vLLM -8.3% | vLLM spec accept `0.146` |
| `1.5K p1280 hr100 c=64` | `3,588.9` \| `482.7` \| `14.65` | **`4,593.5`** \| **`394.6`** \| `8.15` | **SGLang +28.0%** | SGLang -18.3% | vLLM spec accept `0.395` |
| `32K p0 hr0 c=32` | `470.6` \| **`3,257`** \| `46.06` | `459.3` \| `6,843` \| `30.50` | vLLM +2.5% *(within vLLM CV)* | vLLM -52.4% (2.10×) | vLLM spec accept `0.499` |
| `32K p16K hr100 c=32` | `713.1` \| **`1,977`** \| `32.18` | `757.5` \| `3,773` \| `20.85` | SGLang +6.2% *(within vLLM CV)* | vLLM -47.6% (1.91×) | vLLM spec accept `0.476` |
| `32K p25.6K hr50 c=32` | **`616.3`** \| **`3,075`** \| `41.33` | `409.7` \| `5,864` \| `47.56` | **vLLM +50.4%** | vLLM -47.6% (1.91×) | vLLM spec accept `0.476` |
| `32K p25.6K hr80 c=32` | **`818.3`** \| **`1,284`** \| `30.12` | `539.5` \| `3,296` \| `33.39` | **vLLM +51.7%** | vLLM -61.1% (2.57×) | vLLM spec accept `0.467` |
| `32K p25.6K hr100 c=32` | `1,095.2` \| **`1,035`** \| `22.34` | **`1,400.5`** \| `1,864` \| `13.49` | **SGLang +27.9%** | vLLM -44.5% (1.80×) | vLLM spec accept `0.442` |
| `32K p30.4K hr100 c=32` | `1,508.7` \| **`531.7`** \| `16.13` | **`1,817.0`** \| `1,058` \| `10.09` | **SGLang +20.4%** | vLLM -49.7% (1.99×) | vLLM spec accept `0.450` |
| `64K p51.2K hr100 c=16` | `547.8` \| **`1,422`** \| `19.97` | **`680.3`** \| `3,342` \| `8.83` | **SGLang +24.2%** | vLLM -57.4% (2.35×) | vLLM spec accept `0.498` |

## Key Regime Takeaways (Measured Outside Noise Floor)

1. **Low-concurrency & cold long-context (`c=1`, `32K–128K`):** `vllm-torchtpu` leads decisively on single-request speed (`1.87×` at `512/256 c=1`, `1.97×` at `1K/256 c=1`, `1.83×` at `64K`, `1.91×` at `128K`) and cuts cold `32K–128K` TTFT by `27.8%–60.1%` via 20-layer Causal Encoder-Decoder (`execution=ced`) prefill.
2. **Mid-concurrency continuous batching (`c=16–256`):** `sglang-torchtpu` leads by `23.3%` to `2.50×` (`16,124.1` vs. `7,400.9 tok/s` at `1K/960 c=256`; `8,921.1` vs. `3,573.3 tok/s` at `512/256 c=256`), because multi-wave batches on `vllm-torchtpu` triggered DSpark acceptance collapse (`0.11–0.13`) and SWA replay overhead, whereas SGLang's `push_fused_moe` FP4 kernel scaled cleanly across all `c=16–256` points.
3. **Single-wave peak throughput (`1K/960 c=512`, `n=512`):** `vllm-torchtpu` reaches `29,719.8 tok/s` (`+35.5%` single-run vs. SGLang `21,936.1 tok/s`; `n=3` mean `28,573.6 ± 2,794.8` vs. SGLang separate `n=1024` `n=3` mean `21,513.1 ± 382.4`), with vLLM sustaining high synthetic-prompt acceptance (`0.659`; `n=3` mean `0.656`) across the single synchronized wave.
4. **Prefix caching (`1.5K`, `32K`, `64K`):**
   - On **`100%`-hit `1.5K`, `32K`, and `64K`**, `sglang-torchtpu` delivers higher throughput (`+28.0%` at `1.5K p1280`, `+27.9%` at `32K p25.6K`, `+20.4%` at `32K p30.4K`, `+24.2%` at `64K p51.2K`), while `vllm-torchtpu` delivers `1.80×–2.35×` lower median TTFT on `32K/64K` cached prefills.
   - On **`32K` partial-hit (`50%` and `80%`)**, `vllm-torchtpu` leads by `+50.4%` and `+51.7%` because 20L CED prefill amortizes the uncached `32K` misses nearly `2×` faster. On short **`1.5K` `hr=80%` / `p768 hr=100%`**, vLLM's DSpark acceptance dipped (`0.146` and `0.005`), leaving SGLang slightly ahead (`+9.5%` and `+13.2%`, within vLLM's `n=3` CV).
