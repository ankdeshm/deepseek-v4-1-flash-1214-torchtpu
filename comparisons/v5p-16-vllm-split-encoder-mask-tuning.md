# Cloud TPU `v5p-16` `vllm-torchtpu` Split-Encoder Masking & Compile-Bucket Tuning (`DeepSeek-V4.1-Flash-1214`)

All tables below are programmatically generated from raw JSON artifacts under `results/v5p-16/vllm-torchtpu/` and `results/v5p-16/sglang-torchtpu/optimized-champion/`.

## 1. Optimization Progression: Prior `vllm-torchtpu` Champion → Split-Encoder `pred[T]` Mask → Compile-Bucket Ladder vs. `sglang-torchtpu`

- **Prior `vllm-torchtpu` Champion (`optimized-v5p-champion`):** 20L CED + DSpark `K=5` + `fused_ep_w4a8`, `mnbt=512`, `--compile-sizes [64, 512]` (unmasked split-encoder padded rows).
- **Masked `mnbt=512` (`fused-ep-pred-mask-mnbt512`):** Activates upstream split-encoder `pred[T]` padded-token masking (`TPU_MOE_SKIP_PADDED_TOKENS=1`, arming `TokenPaddingState` in `tpu_runner.py:7435` so `_route_padded_rows_nowhere()` + `local_padding_rows()` mask padded rows across all 10 MoE modules), reducing Encoder MoE `-74.3%` at `c=16` and `-74.2%` at `c=256` across all `29/29` workloads. Accuracy: custom 100-question GSM8K `97/100` (`97.0% ± 1.7%` binomial SE, distinct from `lm_eval` 5-shot `n=200`), Needle `32K–120K`: `4/4` (`100%`).
- **Masked `[64, 128, 1024]` (`fused-ep-pred-mask-b1024`, `n=1`, `11/29` cases):** Raises `mnbt=1024` and adds `128` bucket (`--compile-sizes [64, 128, 1024]`), improving `c=1` and `c=256` (`4,352.9 tok/s`) but leaving a bucket gap between `128` and `1024` that pads `c=512` (`192` real tokens/chip) into `1024` (`4,315.6 tok/s`, regression). Needle `4/4` (GSM8K not run).
- **Masked `[64, 128, 256, 1024]` (`fused-ep-pred-mask-b256-1024`, `n=1`, `11/29` targeted cases, zero replicates/GSM8K/XProf):** Closes the `128→1024` bucket gap by adding `256` (`--compile-sizes [64, 128, 256, 1024]`), reaching **`5,594.8 tok/s`** (`349.7 tok/s/chip`, `+60.0%` vs. prior champion `rep1` `3,497.0` / `+50.5%` vs. prior `n=3` mean `3,718.4 ± 219.0`, `+29.6%` vs. `[64, 128, 1024]`, `+14.6%` vs. `m512` `n=3` mean `4,880.3 ± 332.5`), **`4,615.6 tok/s`** on `1K/960 c=256` (`+86.7%` vs. prior champion), and `4/4` (`100%`) Needle up to `120K`. On `512/256 c=1`, warm `n=1` `68.8 tok/s` is `+7.1%` (`<1 SD`) vs. SGLang `n=3` mean (`64.2 ± 4.9`, `+17.0%` vs. SGLang `rep1` `58.8`) and `1.91×` vs. prior vLLM `n=3` mean (`36.0 ± 6.9`, `2.45×` vs. prior `rep1` `28.1` cold outlier), with `4.13×` lower TTFT than SGLang (`232.7` vs. `961.2 ms`).

| Workload | Prior `vllm-torchtpu` Champ | Masked `mnbt=512` `[64,512]` | Masked `mnbt=1024` `[64,128,1024]` | **Masked `mnbt=1024` `[64,128,256,1024]`** | `sglang-torchtpu` Champ (`INT8 W8A8`) | New vLLM vs. Prior vLLM \| vs. SGLang |
|---|---:|---:|---:|---:|---:|---|
| `512/256 c=1` | 28.1 \| 544.2 ms \| 23.79 ms | 47.5 \| 308.4 ms \| 14.87 ms | 68.7 \| 234.9 ms \| 13.65 ms | **68.8** \| 232.7 ms \| 13.65 ms | 58.8 \| 961.2 ms \| 12.07 ms | **`2.45×`** \| **vLLM `1.17×`** |
| `512/256 c=16` | 408.8 \| 769.7 ms \| 32.22 ms | **598.5** \| 546.5 ms \| 20.81 ms | 570.6 \| 507.1 ms \| 24.54 ms | 597.8 \| 450.8 ms \| 22.20 ms | 697.9 \| 1,241 ms \| 12.01 ms | **`1.46×`** \| SGLang `1.17×` |
| `512/256 c=64` | 1,089.8 \| 1,458 ms \| 47.16 ms | 1,288.8 \| 971.3 ms \| 34.07 ms | 1,202.0 \| 1,053 ms \| 41.00 ms | **1,490.1** \| 800.0 ms \| 36.20 ms | 1,867.7 \| 1,698 ms \| 19.46 ms | **`1.37×`** \| SGLang `1.25×` |
| `512/256 c=256` | 1,923.4 \| 2,175 ms \| 88.87 ms | **2,754.1** \| 1,999 ms \| 64.76 ms | 2,696.7 \| 2,097 ms \| 67.59 ms | 2,739.7 \| 2,108 ms \| 64.30 ms | 3,279.3 \| 2,279 ms \| 56.10 ms | **`1.42×`** \| SGLang `1.20×` |
| `1K/960 c=256` | 2,472.7 \| 3,016 ms \| 73.79 ms | 3,658.0 \| 2,747 ms \| 50.28 ms | 4,352.9 \| 2,576 ms \| 49.13 ms | **4,615.6** \| 2,261 ms \| 45.13 ms | 5,797.2 \| 2,645 ms \| 34.62 ms | **`1.87×`** \| SGLang `1.26×` |
| `1K/960 c=512 (1-wave peak)` | 3,497.0 \| 21,639 ms \| 76.71 ms | 5,263.4 \| 14,099 ms \| 62.53 ms | 4,315.6 \| 11,683 ms \| 90.20 ms | **5,594.8** \| 11,024 ms \| 67.58 ms | 6,637.9 \| 14,638 ms \| 44.69 ms | **`1.60×`** \| SGLang `1.19×` |
| `32K/256 c=1` | 10.1 \| 18,496 ms \| 26.29 ms | **22.9** \| 6,325 ms \| 20.17 ms | 21.6 \| 6,456 ms \| 17.92 ms | 22.9 \| 6,448 ms \| 17.90 ms | 9.6 \| 22,894 ms \| 14.55 ms | **`2.27×`** \| **vLLM `2.38×`** |
| `32K/256 c=16` | 71.6 \| 21,892 ms \| 89.40 ms | 92.5 \| 21,191 ms \| 66.78 ms | **107.9** \| 15,048 ms \| 80.95 ms | 105.3 \| 14,970 ms \| 85.85 ms | 82.6 \| 23,695 ms \| 60.38 ms | **`1.47×`** \| **vLLM `1.28×`** |
| `32K/256 c=32` | 106.8 \| 26,807 ms \| 103.96 ms | 128.0 \| 25,860 ms \| 91.62 ms | 132.1 \| 24,708 ms \| 117.40 ms | **150.7** \| 23,232 ms \| 115.40 ms | 133.2 \| 24,426 ms \| 101.08 ms | **`1.41×`** \| **vLLM `1.13×`** |
| `64K/256 c=1` | 5.9 \| 35,783 ms \| 30.09 ms | 14.1 \| 12,870 ms \| 19.01 ms | 14.2 \| 12,243 ms \| 22.91 ms | **14.6** \| 11,775 ms \| 22.85 ms | 5.1 \| 46,350 ms \| 14.03 ms | **`2.48×`** \| **vLLM `2.84×`** |
| `128K/256 c=1` | 3.2 \| 71,203 ms \| 36.95 ms | 7.9 \| 26,902 ms \| 21.40 ms | **8.1** \| 23,662 ms \| 27.78 ms | 8.0 \| 24,508 ms \| 27.75 ms | 2.6 \| 94,400 ms \| 13.89 ms | **`2.50×`** \| **vLLM `3.04×`** |

## 2. Extended 18-Case Cold & Prefix-Caching Sweep (Masked `mnbt=512` vs. Prior `vllm-torchtpu` Champion)

| Workload | Prior `vllm-torchtpu` Champ | Masked `mnbt=512` (`pred[T]`) | Gain vs. Prior Champ | `sglang-torchtpu` Champ |
|---|---:|---:|---:|---:|
| `1K/256 c=1` | 23.3 \| 4,814 ms \| 24.00 ms | **34.3** \| 1,337 ms \| 14.47 ms | **`+47.0%`** | 56.5 \| 1,266 ms \| 12.49 ms |
| `1K/256 c=64` | 972.9 \| 2,290 ms \| 50.83 ms | **1,004.7** \| 1,984 ms \| 39.81 ms | **`+3.3%`** | 1,625.5 \| 1,909 ms \| 26.88 ms |
| `1K/256 c=256` | 1,893.7 \| 3,742 ms \| 90.00 ms | **2,441.0** \| 3,660 ms \| 72.96 ms | **`+28.9%`** | 2,542.7 \| 2,782 ms \| 71.28 ms |
| `1K/960 c=64` | 1,469.6 \| 1,858 ms \| 36.10 ms | **2,004.0** \| 1,285 ms \| 25.87 ms | **`+36.4%`** | 2,974.9 \| 2,141 ms \| 17.06 ms |
| `64K/256 c=16` | 49.3 \| 42,776 ms \| 95.30 ms | **55.8** \| 41,488 ms \| 88.55 ms | **`+13.2%`** | 78.2 \| 47,258 ms \| 18.64 ms |
| `128K/256 c=8` | 14.1 \| 80,125 ms \| 110.94 ms | **36.2** \| 45,992 ms \| 37.23 ms | **`+157.8%`** | 17.9 \| 110,205 ms \| 16.14 ms |
| `1.5K p0 hr0 c=64` | 979.6 \| 2,709 ms \| 45.56 ms | **1,229.1** \| 2,450 ms \| 35.98 ms | **`+25.5%`** | 1,377.9 \| 2,440 ms \| 31.11 ms |
| `1.5K p768 hr100 c=64` | 623.9 \| 1,776 ms \| 65.00 ms | **848.0** \| 1,401 ms \| 46.03 ms | **`+35.9%`** | 1,218.0 \| 2,621 ms \| 27.94 ms |
| `1.5K p1280 hr50 c=64` | 854.8 \| 2,144 ms \| 54.69 ms | **1,222.9** \| 1,535 ms \| 38.78 ms | **`+43.1%`** | 1,435.3 \| 2,771 ms \| 24.61 ms |
| `1.5K p1280 hr80 c=64` | 1,112.2 \| 1,976 ms \| 43.26 ms | **1,443.0** \| 1,285 ms \| 33.74 ms | **`+29.7%`** | 1,282.9 \| 2,096 ms \| 32.07 ms |
| `1.5K p1280 hr100 c=64` | 915.7 \| 1,455 ms \| 47.40 ms | **1,213.0** \| 952.9 ms \| 41.24 ms | **`+32.5%`** | 1,524.2 \| 1,380 ms \| 20.29 ms |
| `32K p0 hr0 c=32` | 85.3 \| 26,237 ms \| 102.89 ms | **114.3** \| 25,197 ms \| 86.14 ms | **`+33.9%`** | 134.6 \| 24,362 ms \| 102.20 ms |
| `32K p16K hr100 c=32` | 156.6 \| 16,818 ms \| 105.51 ms | **179.6** \| 18,611 ms \| 92.80 ms | **`+14.6%`** | 239.2 \| 13,538 ms \| 59.54 ms |
| `32K p25.6K hr50 c=32` | 120.3 \| 23,892 ms \| 109.11 ms | **138.6** \| 24,151 ms \| 98.28 ms | **`+15.2%`** | 109.7 \| 22,686 ms \| 185.16 ms |
| `32K p25.6K hr80 c=32` | 172.0 \| 13,110 ms \| 97.53 ms | **187.1** \| 14,088 ms \| 90.99 ms | **`+8.8%`** | 158.2 \| 11,315 ms \| 119.34 ms |
| `32K p25.6K hr100 c=32` | 182.9 \| 8,164 ms \| 111.46 ms | **221.5** \| 6,608 ms \| 94.90 ms | **`+21.1%`** | 395.0 \| 6,485 ms \| 35.15 ms |
| `32K p30.4K hr100 c=32` | 193.9 \| 5,075 ms \| 113.90 ms | **288.7** \| 3,071 ms \| 79.17 ms | **`+48.9%`** | 827.1 \| 3,375 ms \| 21.97 ms |
| `64K p51.2K hr100 c=16` | 64.5 \| 13,734 ms \| 117.40 ms | **86.5** \| 11,901 ms \| 95.92 ms | **`+34.1%`** | 247.6 \| 11,335 ms \| 18.10 ms |

## 3. Replicate Stability (`n=3`, Masked `mnbt=512`)

*Note: `isl32k_osl256_c1` ran `num_requests=8` in Rep 1 vs. `num_requests=4` in Reps 2–3; all other replicate cells used identical `num_requests` across all 3 repetitions.*

| Workload | Rep 1 | Rep 2 | Rep 3 | Mean ± SD |
|---|---:|---:|---:|---:|
| `32K/256 c=1 (TTFT p50 ms)` | `6,324.8` | `6,311.3` | `6,307.5` | **`6,314.5 ± 9.1`** |
| `512/256 c=256 (tok/s)` | `2,754.1` | `2,797.1` | `2,769.2` | **`2,773.4 ± 21.8`** |
| `1K/960 c=256 (tok/s)` | `3,658.0` | `3,694.7` | `3,986.6` | **`3,779.8 ± 180.1`** |
| `1K/960 c=512 (tok/s)` | `5,263.4` | `4,665.8` | `4,711.7` | **`4,880.3 ± 332.5`** |
