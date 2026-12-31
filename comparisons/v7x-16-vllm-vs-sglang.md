# Side-by-Side Comparison: `vllm-torchtpu` vs. `sglang-torchtpu` on Cloud TPU v7x-16

Complete **36-case** matrix on Cloud TPU `v7x-16` (`2x2x4`, `16` physical chips / `32` TensorCores across `4` hosts) comparing:

- **`vllm-torchtpu` Optimized (`4 × DP=8/EP=8`, zero inter-host ICI):** 4 independent single-host `2x2x1` replicas behind `prefix_router.py --mode least_inflight` (`execution=ced`, `moe=fused_ep_w4a8`, `model_plan.profile=agentx-dp8-ep-dspark`, host-local `/dev/shm` Engram, FP8 KV cache, `swa-bounded-replay`, `compile_sizes=[16,64,96,192,384,2048]`, DSpark `K=5`, `LIBTPU_INIT_ARGS=--xla_tpu_dvfs_p_state=7`).
- **`vllm-torchtpu` Full-Slice (`1 × DP=32/EP=32`, identical flags):** Single 4-host `2x2x4` slice with the exact same image, branch, flags, buckets, DVFS P7, and host-local `/dev/shm` Engram — isolating the pure topology effect of inter-host `EP=32` ICI vs. single-host `4 × DP=8/EP=8`.
- **`sglang-torchtpu` Optimized (`4 × TP=8/attn_dp=8/EP=8`, zero inter-host ICI):** 4 independent single-host `2x2x1` replicas behind `prefix_router.py --mode least_inflight` (`push_fused_moe` FP4, `SGLANG_SHARED_EXPERT_TP1=1`, host-local `shared` Engram, BF16 KV cache, RadixAttention, `--enable-encoder-swa-bounded-replay`, `--enable-prefill-delayer`, DSpark `K=5`, DVFS P7).

- **Programmatically generated** from raw JSONs under `results/v7x-16/` (`0` failed requests across all `36 × 3 = 108` primary cases and all `36` replicate runs).
- **Cell format:** `output tok/s` | `TTFT p50 (ms)` | `TPOT p50 (ms)` (`n=1` per cell; Section 5 reports full within-server `n=3` replicates with Welch `t` separation).
- **Protocol & precision notes:** Both engines retained native checkpoint MXFP4 MoE + FP8 dense weights with DSpark `K=5` under identical synthetic 128-word greedy prompts (`temperature=0`, `ignore_eos=True`). Key engine differences: `vllm-torchtpu` used `--kv-cache-dtype fp8` and 20-layer CED prefill (`execution=ced`), whereas `sglang-torchtpu` used `--kv-cache-dtype bfloat16` and 40-layer prefill. Note that SGLang per-case JSON files record `null` for `server_prefix_cache_hit_rate` and `server_spec_accept_rate` because `benchmark_serving.py` parses `vllm:*` metric names; SGLang RadixCache hits (`2.18M–2.29M` cached tokens/host on `prefix_sweep`) and synthetic-prompt DSpark acceptance (`mean spec_accept_length = 4.02–5.07`) are verified in the archived end-of-suite `metrics_host{0..3}.prom` snapshots.

## 1. Short-Context Cold Throughput & Latency (`short_cold`, 10 cases)

| Case (`ISL/OSL`, conc.) | `vllm` Opt (`4× DP=8/EP=8`) | `vllm` Tuned (`DP=32/EP=32`) | `sglang` Opt (`4× TP=8/DP=8/EP=8`) | `vLLM 4×DP8` vs. `SGLang` | `4×DP8 / DP32` | Notes |
|---|---:|---:|---:|---|---:|---|
| `512/256 c=1` | **`255.1`** \| **`149.9`** \| `3.48` | `174.3` \| `305.7` \| `4.69` | `113.1` \| `371.6` \| `6.86` | **vLLM 4×DP8 2.26×** | **`1.46×`** | spec: `4×8=0.609`, `DP32=0.613` |
| `512/256 c=16` | **`2,551.8`** \| **`151.8`** \| `4.17` | `1,016.5` \| `547.5` \| `12.24` | `1,378.9` \| `412.7` \| `6.84` | **vLLM 4×DP8 1.85×** | **`2.51×`** | spec: `4×8=0.653`, `DP32=0.647` |
| `512/256 c=64` | **`6,746.8`** \| **`293.1`** \| `7.56` | `1,683.5` \| `656.9` \| `26.30` | `5,177.8` \| `550.4` \| `7.40` | **vLLM 4×DP8 +30.3%** | **`4.01×`** | spec: `4×8=0.680`, `DP32=0.218` |
| `512/256 c=256` | `9,557.4` \| **`423.6`** \| `23.78` | `4,069.6` \| `1,247` \| `40.19` | **`13,297.4`** \| `763.7` \| `11.77` | **SGLang +39.1%** | **`2.35×`** | spec: `4×8=0.130`, `DP32=0.030` |
| `1K/256 c=1` | **`284.4`** \| **`159.2`** \| `2.85` | `191.7` \| `316.8` \| `3.94` | `122.5` \| `422.6` \| `6.49` | **vLLM 4×DP8 2.32×** | **`1.48×`** | spec: `4×8=0.705`, `DP32=0.711` |
| `1K/256 c=64` | **`6,534.9`** \| **`306.3`** \| `8.17` | `2,311.3` \| `637.4` \| `24.77` | `4,713.1` \| `681.0` \| `8.44` | **vLLM 4×DP8 +38.7%** | **`2.83×`** | spec: `4×8=0.638`, `DP32=0.658` |
| `1K/256 c=256` | `10,410.4` \| **`424.1`** \| `21.96` | `3,540.8` \| `1,191` \| `52.98` | `11,160.3` \| `862.1` \| `14.28` | SGLang +7.2% *(n=1, small delta)* | **`2.94×`** | spec: `4×8=0.147`, `DP32=0.016` |
| `1K/960 c=64` | **`12,582.7`** \| **`278.1`** \| `4.38` | `4,843.4` \| `591.1` \| `11.94` | `7,672.8` \| `656.9` \| `6.33` | **vLLM 4×DP8 +64.0%** | **`2.60×`** | spec: `4×8=0.847`, `DP32=0.831` |
| `1K/960 c=256` | `15,959.5` \| **`395.1`** \| `15.13` | `6,946.9` \| `1,261` \| `32.73` | **`20,386.3`** \| `889.8` \| `8.08` | **SGLang +27.7%** | **`2.30×`** | spec: `4×8=0.139`, `DP32=0.039` |
| `1K/960 c=512 (1-wave)` | **`49,978.6`** \| **`1,042`** \| `5.47` | `9,879.8` \| `1,985` \| `49.65` | `30,983.3` \| `2,594` \| `9.24` | **vLLM 4×DP8 +61.3%** | **`5.06×`** | spec: `4×8=0.723`, `DP32=0.000` |

## 2. Long-Context Cold Scaling (`long_cold`, 32K–128K, 7 cases)

| Case (`ISL/OSL`, conc.) | `vllm` Opt (`4× DP=8/EP=8`) | `vllm` Tuned (`DP=32/EP=32`) | `sglang` Opt (`4× TP=8/DP=8/EP=8`) | `vLLM 4×DP8` vs. `SGLang` | `4×DP8 / DP32` | Notes |
|---|---:|---:|---:|---|---:|---|
| `32K/256 c=1` | **`47.1`** \| **`2,532`** \| `4.23` | `22.0` \| `4,989` \| `6.24` | `36.9` \| `4,840` \| `8.03` | **vLLM 4×DP8 +27.7%** | **`2.15×`** | spec: `4×8=0.418`, `DP32=0.387` |
| `32K/256 c=16` | **`385.0`** \| **`2,147`** \| `5.42` | `172.8` \| `13,977` \| `43.92` | `324.7` \| `5,734` \| `9.34` | **vLLM 4×DP8 +18.6%** | **`2.23×`** | spec: `4×8=0.476`, `DP32=0.473` |
| `32K/256 c=32` | `954.1` \| **`2,119`** \| `18.51` | `369.5` \| `5,193` \| `60.41` | `868.9` \| `6,640` \| `8.75` | vLLM 4×DP8 +9.8% *(n=1, small delta)* | **`2.58×`** | spec: `4×8=0.497`, `DP32=0.476` |
| `64K/256 c=1` | **`60.4`** \| **`3,314`** \| `3.66` | `26.8` \| `8,222` \| `4.97` | `22.0` \| `9,481` \| `8.45` | **vLLM 4×DP8 2.75×** | **`2.25×`** | spec: `4×8=0.526`, `DP32=0.536` |
| `64K/256 c=16` | **`498.2`** \| **`3,412`** \| `9.34` | `216.7` \| `8,660` \| `34.78` | `235.2` \| `14,816` \| `9.47` | **vLLM 4×DP8 2.12×** | **`2.30×`** | spec: `4×8=0.467`, `DP32=0.471` |
| `128K/256 c=1` | **`35.6`** \| **`6,262`** \| `3.61` | `14.8` \| `15,759` \| `4.96` | `12.3` \| `18,917` \| `7.48` | **vLLM 4×DP8 2.90×** | **`2.41×`** | spec: `4×8=0.555`, `DP32=0.406` |
| `128K/256 c=8` | **`191.9`** \| **`6,257`** \| `3.80` | `62.4` \| `15,196` \| `61.60` | `77.2` \| `21,874` \| `16.51` | **vLLM 4×DP8 2.49×** | **`3.07×`** | spec: `4×8=0.516`, `DP32=0.488` |

## 3. Prefix-Caching Length & Hit-Rate Sweep (`prefix_sweep`, 12 cases)

| Case (`ISL/OSL`, conc.) | `vllm` Opt (`4× DP=8/EP=8`) | `vllm` Tuned (`DP=32/EP=32`) | `sglang` Opt (`4× TP=8/DP=8/EP=8`) | `vLLM 4×DP8` vs. `SGLang` | `4×DP8 / DP32` | Notes |
|---|---:|---:|---:|---|---:|---|
| `1.5K p0 hr0 c=64` | **`7,392.8`** \| **`271.6`** \| `6.71` | `2,884.0` \| `569.6` \| `18.17` | `4,743.3` \| `659.3` \| `8.65` | **vLLM 4×DP8 +55.9%** | **`2.56×`** | spec: `4×8=0.628`, `DP32=0.627` |
| `1.5K p768 hr100 c=64` | **`5,102.6`** \| **`253.3`** \| `7.80` | `2,058.8` \| `535.6` \| `24.02` | `2,436.1` \| `2,391` \| `10.19` | **vLLM 4×DP8 2.09×** | **`2.48×`** | spec: `4×8=0.402`, `DP32=0.402`; vLLM PC hit `44.0%` |
| `1.5K p1280 hr50 c=64` | **`6,569.7`** \| **`252.7`** \| `6.40` | `2,784.1` \| `495.4` \| `18.88` | `3,142.9` \| `1,473` \| `8.83` | **vLLM 4×DP8 2.09×** | **`2.36×`** | spec: `4×8=0.629`, `DP32=0.615`; vLLM PC hit `33.2%` |
| `1.5K p1280 hr80 c=64` | **`5,762.1`** \| **`235.4`** \| `7.96` | `2,702.6` \| `561.2` \| `20.01` | `3,849.3` \| `467.2` \| `8.52` | **vLLM 4×DP8 +49.7%** | **`2.13×`** | spec: `4×8=0.586`, `DP32=0.375`; vLLM PC hit `55.8%` |
| `1.5K p1280 hr100 c=64` | **`6,707.5`** \| **`237.0`** \| `6.60` | `3,360.4` \| `573.0` \| `15.67` | `4,770.1` \| `336.2` \| `7.85` | **vLLM 4×DP8 +40.6%** | **`2.00×`** | spec: `4×8=0.596`, `DP32=0.615`; vLLM PC hit `74.0%` |
| `32K p0 hr0 c=32` | **`1,097.4`** \| **`2,034`** \| `16.83` | `647.8` \| `4,403` \| `29.28` | `909.2` \| `6,631` \| `8.45` | **vLLM 4×DP8 +20.7%** | **`1.69×`** | spec: `4×8=0.512`, `DP32=0.516` |
| `32K p16K hr100 c=32` | **`1,665.8`** \| **`1,170`** \| `11.65` | `583.2` \| `2,759` \| `42.66` | `1,278.4` \| `3,735` \| `9.35` | **vLLM 4×DP8 +30.3%** | **`2.86×`** | spec: `4×8=0.472`, `DP32=0.463`; vLLM PC hit `48.4%` |
| `32K p25.6K hr50 c=32` | **`1,324.8`** \| **`1,933`** \| `13.39` | `609.4` \| `4,128` \| `38.26` | `736.6` \| `3,793` \| `21.63` | **vLLM 4×DP8 +79.9%** | **`2.17×`** | spec: `4×8=0.438`, `DP32=0.427`; vLLM PC hit `38.6%` |
| `32K p25.6K hr80 c=32` | **`1,777.7`** \| **`667.9`** \| `11.59` | `649.8` \| `1,562` \| `36.64` | `988.6` \| `1,924` \| `22.12` | **vLLM 4×DP8 +79.8%** | **`2.74×`** | spec: `4×8=0.460`, `DP32=0.464`; vLLM PC hit `61.0%` |
| `32K p25.6K hr100 c=32` | **`2,342.0`** \| **`590.6`** \| `8.82` | `730.9` \| `1,582` \| `36.32` | `1,546.5` \| `1,861` \| `9.42` | **vLLM 4×DP8 +51.4%** | **`3.20×`** | spec: `4×8=0.438`, `DP32=0.443`; vLLM PC hit `75.9%` |
| `32K p30.4K hr100 c=32` | **`4,096.6`** \| **`279.3`** \| `5.29` | `961.3` \| `781.9` \| `28.33` | `1,831.9` \| `938.7` \| `9.29` | **vLLM 4×DP8 2.24×** | **`4.26×`** | spec: `4×8=0.468`, `DP32=0.464`; vLLM PC hit `94.5%` |
| `64K p51.2K hr100 c=16` | **`1,386.4`** \| **`866.2`** \| `6.39` | `400.1` \| `2,195` \| `29.43` | `579.5` \| `3,092` \| `15.28` | **vLLM 4×DP8 2.39×** | **`3.47×`** | spec: `4×8=0.466`, `DP32=0.480`; vLLM PC hit `79.7%` |

## 4. 16-Chip High-Concurrency Saturation (`scale_16chip`, 7 cases)

| Case (`ISL/OSL`, conc.) | `vllm` Opt (`4× DP=8/EP=8`) | `vllm` Tuned (`DP=32/EP=32`) | `sglang` Opt (`4× TP=8/DP=8/EP=8`) | `vLLM 4×DP8` vs. `SGLang` | `4×DP8 / DP32` | Notes |
|---|---:|---:|---:|---|---:|---|
| `512/256 c=1024 (n=2048)` | `21,628.7` \| **`760.6`** \| `31.09` | `14,623.0` \| `1,280` \| `56.44` | **`26,035.8`** \| `966.1` \| `26.87` | **SGLang +20.4%** | **`1.48×`** | spec: `4×8=0.377`, `DP32=0.368` |
| `1K/960 c=1024 (n=2048)` | **`47,255.0`** \| **`720.6`** \| `14.66` | `23,443.8` \| `1,434` \| `32.78` | `38,699.8` \| `1,293` \| `18.39` | **vLLM 4×DP8 +22.1%** | **`2.02×`** | spec: `4×8=0.522`, `DP32=0.513` |
| `1K/960 c=2048 (n=2048)` | `48,797.0` \| **`3,313`** \| `14.27` | `37,767.6` \| `5,866` \| `26.91` | `45,923.2` \| `7,836` \| `25.46` | vLLM 4×DP8 +6.3% *(n=1, small delta)* | **`1.29×`** | spec: `4×8=0.535`, `DP32=0.592` |
| `32K/256 c=64 (n=128)` | **`1,611.2`** \| **`2,209`** \| `24.76` | `696.8` \| `4,778` \| `61.24` | `917.8` \| `6,846` \| `30.92` | **vLLM 4×DP8 +75.6%** | **`2.31×`** | spec: `4×8=0.479`, `DP32=0.485` |
| `64K/256 c=32 (n=64)` | **`797.5`** \| **`3,618`** \| `18.23` | `376.5` \| `7,886` \| `43.86` | `528.6` \| `12,801` \| `8.90` | **vLLM 4×DP8 +50.9%** | **`2.12×`** | spec: `4×8=0.473`, `DP32=0.475` |
| `128K/256 c=16 (n=32)` | **`301.2`** \| **`6,445`** \| `12.53` | `106.5` \| `14,843` \| `72.00` | `144.1` \| `25,573` \| `9.68` | **vLLM 4×DP8 2.09×** | **`2.83×`** | spec: `4×8=0.443`, `DP32=0.415` |
| `32K p30.4K hr100 c=64` | **`4,633.5`** \| **`317.7`** \| `9.45` | `1,718.2` \| `819.5` \| `30.01` | `3,240.9` \| `1,118` \| `10.48` | **vLLM 4×DP8 +43.0%** | **`2.70×`** | spec: `4×8=0.495`, `DP32=0.480`; vLLM PC hit `87.1%` |

## 5. Within-Server `n=3` Replicates & Statistical Separation (`effective deployment n=1`)

All three optimized configurations ran 3 back-to-back cache-flushed replicates on one live deployment (`n=3` within-server replicates, `effective deployment n=1`). Note that `isl1k_osl960_c512` replicates used **`num_requests=1024` (2 waves)** vs. `num_requests=512` (1 synchronized wave) in `short_cold`.

| Workload (`n=3` each) | `vllm` Opt (`4× DP=8/EP=8`) mean ± sd (CV, TPOT p50) | `vllm` Tuned (`DP=32/EP=32`) mean ± sd (CV) | `sglang` Opt (`4× TP=8/DP=8/EP=8`) mean ± sd (CV, TPOT p50) | `vLLM 4×DP8` vs. `SGLang` (Welch-Satterthwaite, within-server `n=3`) |
|---|---:|---:|---:|---|
| `1K/960 c=512 (2-wave, n=1024)` | **`20,525.7 ± 3,354.2`** (`16.3%`, `24.17 ms`) | `9,769.9 ± 278.1` (`2.8%`) | **`29,514.0 ± 1,911.1`** (`6.5%`, `11.66 ms`) | **SGLang +43.8%** (`t=-4.03`, `df=3.17`, `p=0.025`) |
| `1K/960 c=1024 (2-wave, n=2048)` | **`45,849.4 ± 1,725.0`** (`3.8%`, `15.05 ms`) | `23,757.9 ± 844.8` (`3.6%`) | **`41,984.8 ± 1,201.5`** (`2.9%`, `18.02 ms`) | **vLLM 4×DP8 +9.2%** (`t=+3.18`, `df=3.57`, `p=0.039`) |
| `32K/256 c=64 cold (n=128)` | **`1,750.9 ± 149.6`** (`8.5%`, `20.46 ms`) | `734.7 ± 39.6` (`5.4%`) | **`920.9 ± 7.9`** (`0.9%`, `30.82 ms`) | **vLLM 4×DP8 1.90×** (`t=+9.60`, `df=2.01`, `p=0.010`) |
| `32K p30.4K hr100 c=64 (n=128)` | **`4,578.2 ± 105.1`** (`2.3%`, `9.29 ms`) | `1,738.2 ± 158.6` (`9.1%`) | **`3,705.2 ± 149.1`** (`4.0%`, `10.10 ms`) | **vLLM 4×DP8 +23.6%** (`t=+8.29`, `df=3.59`, `p=0.0018`) |

## 6. Key Regime Takeaways (TPU v7x-16)

1. **Controlled Topology Verdict (`4 × DP=8/EP=8` vs. identical-flag `1 × DP=32/EP=32`):** Eliminating inter-host `2x2x4` ICI collectives via 4 single-host replicas wins **36/36 (`100%`)** workloads by **`1.29×–5.06×`** — even at `1K/960 c=64` where both topologies hold matched `0.83–0.85` DSpark acceptance (`12,582.7` vs. `4,843.4 tok/s`, `2.60×`). Full-slice `DP=32/EP=32` additionally suffered severe DSpark acceptance collapse (`0.0003–0.039`) across `c=256–512`.
2. **Overall Engine Leadership (`vllm-torchtpu 4 × DP=8/EP=8` vs. `sglang-torchtpu 4 × TP=8/attn_dp=8/EP=8`):** At matched `4 × 4-chip` zero-inter-host-ICI topology, **`vllm-torchtpu` leads 32/36 cases** and **`sglang-torchtpu` leads 4/36 cases**:
   - **High-concurrency saturation (`1K/960 c=1024–2048`):** `vllm-torchtpu` reaches **`48,797.0 tok/s`** (`3,050 tok/s/chip`) at `c=2048` vs. `sglang-torchtpu` `45,923.2` (`2,870/chip`, `+6.3%` `n=1` small delta), and leads `c=1024` within-server `n=3` replicates **`45,849.4 ± 1,725.0`** vs. `41,984.8 ± 1,201.5` (`+9.2%`, `p=0.039` within-server at `effective deployment n=1`; correspondingly lower TPOT `15.05` vs. `18.02 ms`, noting that output throughput and TPOT are algebraically coupled at fixed concurrency).
   - **Long-context cold (`32K–128K`, 10 cases):** `vllm-torchtpu` leads aggregate throughput and TTFT on all 10 cases by **`1.10×–2.90×`** (`32K c=64` `n=3`: **`1,750.9`** vs. `920.9 tok/s`, **`1.90×`**) driven by 20-layer CED prefill (`106.0 ms` per `2048`-token chunk vs. SGLang `373.8 ms` per `2048` tokens in 40L prefill). Conversely, on high-concurrency `64K/256 c=32` and `128K/256 c=16`, `sglang-torchtpu` achieves lower decode TPOT p50 (`8.90` vs. `18.23 ms`, `2.05×` lower; and `9.68` vs. `12.53 ms`, `1.29×` lower) even while trailing on TTFT (`3.54×` and `3.97×` higher) and overall throughput.
   - **Prefix caching (`1.5K–64K`, 13 cases):** `vllm-torchtpu` leads all 13 cases by **`1.21×–2.39×`** (`32K p30.4K c=64` `n=3`: **`4,578.2`** vs. `3,705.2 tok/s`, **`1.24×`**).
   - **Mid-concurrency 2-wave mixed prefill+decode (`c=256 n=512`, `512/256 c=1024`, and 2-wave `1K/960 c=512 n=1024`):** `sglang-torchtpu` leads cleanly (`1K/960 c=512 n=1024` `n=3`: **`29,514.0 ± 1,911.1`** vs. `20,525.7 ± 3,354.2`, **`1.44×`**) because XProf forensics (`vllm_v7x16_fleet_4x_dp8_opt_xprof.md`) show `vllm`'s `execution=ced` scatters only `192`/`384` bounded-replay tokens into zero-filled `bf16[2049,5120]` buffers fed to `dflash.py:846` during mixed `T=2048` Wave-2 steps, collapsing DSpark acceptance to `0.054–0.147` in that regime (whereas 1-wave pure-decode `1K/960 c=512 n=512` holds `spec=0.723` at `49,978.6 tok/s`).
