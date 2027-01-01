# Cloud TPU `v7x-16` Stage-3 Raiden PD Disaggregation Comparison (`DeepSeek-V4.1-Flash-1214`)

All tables below are programmatically generated from raw JSON artifacts under `results/v7x-16/vllm-torchtpu/raiden-pd-{1p3d,2p2d,3p1d}/` and `results/v7x-16/vllm-torchtpu/fleet-4x-dp8-ep8-ced-dspark-opt/`.

- **Topology:** 4 hosts × 4 chips / 8 TensorCores per host (16 chips / 32 TensorCores, `2x2x4`). Each host runs an independent single-host `DP=8 / EP=8` replica (`vllm-torchtpu`, `execution=ced`, MXFP4 W4A8 `fused_ep_moe_v2`, FP8 KV cache, DVFS P7).
- **Important parity & confound disclosures:** (1) Stage-3 Raiden PD (`TPURaidenConnector`) runs with non-speculative `k=1` decode and `--no-enable-prefix-caching`, whereas the collocated `4 × DP=8/EP=8` reference runs with DSpark `K=5` and prefix caching enabled (`pc_isl32k_p30k4_hr100_c64` on `1P3D` therefore yields `1.008×` vs. cold `isl32k_osl256_c64` by design). (2) `1P3D` Decode workers omitted `--compilation-config` (retaining default fine-grained decode buckets `<= 32`, `c=1` TPOT `15.53–15.88 ms`, `system_fingerprint: vllm-0.34.0-dp8-ep-8869193e`), whereas `2P2D` and `3P1D` Decode workers passed `--compilation-config '{"compile_sizes": [64, 512, 2048]}'` (padding `c=1` decode into `T=64`, raising `c=1` TPOT `+14.9%–16.4%` to `17.81–18.28 ms`, `system_fingerprint: vllm-0.34.0-dp8-ep-21ea00a4`; all three ratios used identical DVFS P7 `--xla_tpu_dvfs_p_state=7`). Consequently, `1P3D`'s `+14.7%` short-context advantage over `2P2D` on `1K/960 c=256` is confounded by this Decode bucket difference, while `2P2D`/`3P1D`'s `+12.0%–15.5%` long-context wins occurred *despite* that `+2.3 ms` Decode bucket penalty. (3) All PD runs are `n=1` (zero replicates), and three shared cases ran different `num_requests` across arms (`1K/960 c=64`: `1P3D n=192` vs. `2P2D/3P1D n=128`; `32K c=1`: `n=8` vs. `n=4`; `128K c=1`: `n=4` vs. `n=2`).
- **Accuracy:** Custom 100-question GSM8K script (`gsm8k_100q.json`, distinct from `lm_eval` 5-shot `n=200`): `96/100` (`96.0% ± 2.0%` binomial SE, `0` errors) on `1P3D` (GSM8K not run on `2P2D`/`3P1D`); Needle-in-a-Haystack `32K–120K`: `4/4` (`100%`) across `1P3D`, `2P2D`, and `3P1D`.

## 1. Prefill/Decode Ratio Sweep (`1P3D` vs. `2P2D` vs. `3P1D`) and Collocated Reference

| Workload | `1P3D` (tok/s \| TTFT p50 \| TPOT p50) | `2P2D` (tok/s \| TTFT p50 \| TPOT p50) | `3P1D` (tok/s \| TTFT p50 \| TPOT p50) | Collocated `4×DP=8` + DSpark `K=5` | Best PD Ratio |
|---|---:|---:|---:|---:|---|
| `512/256 c=1` | **55.4** \| 256.6 ms \| 15.88 ms | 52.0 \| 270.2 ms \| 18.28 ms | 53.8 \| **173.9** ms \| 17.95 ms | 255.1 \| 149.9 ms \| 3.48 ms | **1P3D** tok/s; **3P1D** TTFT |
| `512/256 c=16` | **880.6** \| 376.6 ms \| 16.36 ms | 781.9 \| 342.4 ms \| 18.58 ms | 799.8 \| **279.2** ms \| 18.78 ms | 2,551.8 \| 151.8 ms \| 4.17 ms | **1P3D** tok/s; **3P1D** TTFT |
| `512/256 c=64` | **3,237.1** \| 477.9 ms \| 16.97 ms | 2,932.5 \| 454.5 ms \| 19.73 ms | 2,849.4 \| **387.6** ms \| 20.81 ms | 6,746.8 \| 293.1 ms \| 7.56 ms | **1P3D** tok/s; **3P1D** TTFT |
| `512/256 c=256` | **8,028.6** \| 1,870 ms \| 18.88 ms | 7,444.3 \| 1,621 ms \| 22.69 ms | 6,487.6 \| **1,442** ms \| 26.37 ms | 9,557.4 \| 423.6 ms \| 23.78 ms | **1P3D** tok/s; **3P1D** TTFT |
| `1K/256 c=64` | **3,312.9** \| 456.0 ms \| 16.87 ms | 2,950.2 \| 402.4 ms \| 19.70 ms | 2,881.0 \| **354.3** ms \| 20.49 ms | 6,534.9 \| 306.3 ms \| 8.17 ms | **1P3D** tok/s; **3P1D** TTFT |
| `1K/256 c=256` | **8,224.4** \| 1,933 ms \| 18.53 ms | 7,550.9 \| 1,706 ms \| 22.14 ms | 6,637.7 \| **1,654** ms \| 25.11 ms | 10,410.4 \| 424.1 ms \| 21.96 ms | **1P3D** tok/s; **3P1D** TTFT |
| `1K/960 c=64` | **3,622.6** \| **411.0** ms \| 17.05 ms | 3,139.0 \| 455.5 ms \| 19.75 ms | 3,028.8 \| 430.4 ms \| 20.63 ms | 12,582.7 \| 278.1 ms \| 4.38 ms | **1P3D** (tok/s & TTFT) |
| `1K/960 c=256` | **11,470.7** \| **1,461** ms \| 19.06 ms | 9,998.2 \| 1,598 ms \| 22.36 ms | 8,806.5 \| 1,555 ms \| 25.45 ms | 15,959.5 \| 395.1 ms \| 15.13 ms | **1P3D** (tok/s & TTFT) |
| `8K/256 c=16` | — | 699.8 \| 923.8 ms \| 18.56 ms | **723.6** \| **809.0** ms \| 18.78 ms | — | **3P1D** (tok/s & TTFT) |
| `8K/256 c=64` | — | 2,371.4 \| **1,021** ms \| 19.92 ms | **2,382.3** \| 1,057 ms \| 20.83 ms | — | **3P1D** tok/s; **2P2D** TTFT |
| `32K/256 c=1` | **43.9** \| **1,862** ms \| 15.61 ms | 39.7 \| 1,869 ms \| 17.94 ms | 39.8 \| 1,874 ms \| 17.81 ms | 47.1 \| 2,532 ms \| 4.23 ms | **1P3D** (tok/s & TTFT) |
| `32K/256 c=16` | 541.5 \| 2,386 ms \| 16.19 ms | 560.9 \| 2,321 ms \| 18.60 ms | **561.2** \| **2,246** ms \| 18.99 ms | 385.0 \| 2,147 ms \| 5.42 ms | **3P1D** (tok/s & TTFT) |
| `32K/256 c=32` | 848.2 \| 2,958 ms \| 16.54 ms | 979.0 \| **2,434** ms \| 19.15 ms | **980.0** \| 2,463 ms \| 20.06 ms | 954.1 \| 2,119 ms \| 18.51 ms | **3P1D** tok/s; **2P2D** TTFT |
| `64K/256 c=1` | **34.0** \| **3,550** ms \| 15.58 ms | 31.1 \| 3,594 ms \| 18.14 ms | 31.4 \| 3,598 ms \| 17.86 ms | 60.4 \| 3,314 ms \| 3.66 ms | **1P3D** (tok/s & TTFT) |
| `64K/256 c=16` | 394.3 \| 4,257 ms \| 16.13 ms | **441.6** \| 4,107 ms \| 18.95 ms | 435.3 \| **3,954** ms \| 19.49 ms | 498.2 \| 3,412 ms \| 9.34 ms | **2P2D** tok/s; **3P1D** TTFT |
| `128K/256 c=1` | **24.0** \| **6,700** ms \| 15.53 ms | 22.6 \| 6,721 ms \| 18.00 ms | 22.7 \| 6,740 ms \| 17.86 ms | 35.6 \| 6,262 ms \| 3.61 ms | **1P3D** (tok/s & TTFT) |
| `128K/256 c=8` | **173.0** \| 7,198 ms \| 16.24 ms | 172.1 \| **6,726** ms \| 19.15 ms | 166.3 \| 6,985 ms \| 19.40 ms | 191.9 \| 6,257 ms \| 3.80 ms | **1P3D** tok/s; **2P2D** TTFT |

## 2. High-Concurrency Saturation & TPOT Isolation (`1P3D` vs. Collocated `4×DP=8`)

| Workload | `1P3D` (tok/s \| TTFT p50 \| TPOT p50) | `1P3D` Failed | Collocated `4×DP=8` + DSpark `K=5` | Key Architectural Behavior |
|---|---:|---:|---:|---|
| `512/256 c=1024 (n=2048)` | 10,041.7 \| 13,476 ms \| 20.16 ms | `8/2048` | 21,628.7 \| 760.6 ms \| 31.09 ms | TPOT `20.16 ms` (`0.46×` colloc tok/s) |
| `1K/960 c=512 (1-wave)` | 16,541.7 \| 8,326 ms \| 21.23 ms | `0/512` | 49,978.6 \| 1,042 ms \| 5.47 ms | TPOT `21.23 ms` (`0.33×` colloc tok/s) |
| `1K/960 c=1024 (2-wave)` | 18,870.4 \| 15,563 ms \| 22.07 ms | `1/2048` | 47,255.0 \| 720.6 ms \| 14.66 ms | TPOT `22.07 ms` (`0.40×` colloc tok/s) |
| `1K/960 c=2048 (1-wave)` | 21,945.6 \| 28,228 ms \| 34.55 ms | `0/2048` | 48,797.0 \| 3,313 ms \| 14.27 ms | TPOT `34.55 ms` (`0.45×` colloc tok/s) |
| `32K/256 c=64 (cold)` | 964.4 \| 10,127 ms \| 16.59 ms | `0/128` | 1,611.2 \| 2,209 ms \| 24.76 ms | TPOT `16.59 ms` (`0.60×` colloc tok/s) |
| `64K/256 c=32 (cold)` | 496.7 \| 9,551 ms \| 16.39 ms | `0/64` | 797.5 \| 3,618 ms \| 18.23 ms | TPOT `16.39 ms` (`0.62×` colloc tok/s) |
| `128K/256 c=16 (cold)` | 255.7 \| 8,774 ms \| 16.10 ms | `0/32` | 301.2 \| 6,445 ms \| 12.53 ms | TPOT `16.10 ms` (`0.85×` colloc tok/s) |
| `32K/256 c=64 (30.4K PC)` | 971.8 \| 10,060 ms \| 16.57 ms | `0/128` | 4,633.5 \| 317.7 ms \| 9.45 ms | TPOT `16.57 ms` (`0.21×` colloc tok/s) |

## 3. Needle-in-a-Haystack Verification (`32K–120K`, Depth 50%)

| Configuration | Pass Rate | 32K Latency | 64K Latency | 96K Latency | 120K Latency |
|---|---:|---:|---:|---:|---:|
| `1P3D` | **`4/4` (`100%`)** | 2.40s | 4.02s | 5.61s | 6.61s |
| `2P2D` | **`4/4` (`100%`)** | 4.47s | 6.18s | 5.57s | 6.64s |
| `3P1D` | **`4/4` (`100%`)** | 2.46s | 4.04s | 5.57s | 6.61s |
