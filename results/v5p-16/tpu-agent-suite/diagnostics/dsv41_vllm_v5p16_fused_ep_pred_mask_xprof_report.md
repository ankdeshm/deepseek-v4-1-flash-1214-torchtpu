# XProf Diagnostic Analysis: DeepSeek-V4.1-Flash-1214 Split-Encoder Masked Fused-EP (`pred[T]` Split-Encoder Mask) on TPU v5p-16

- **XProf Version:** `xprof 2.24.4` (`xprof.cli.xprof_cli`)
- **Analysis Mode:** Offline XProf analysis (`captured=false`, zero TPU jobs launched)
- **Traces Analyzed (Host-0 `rank0`, archived offline; all 3 distinct SHA-256 hashes verified):**
  - `v5p-16 pred_mask decode_c16`: Host-0 `rank0` XProf trace (`594.3 MiB` / `623,154,296 B`, SHA-256 prefix `5668d0bdbb816a96`, manifest `2027_01_01_00_55_35`, `start_http=200`, `completed_reqs=4`, read duration: **141.3 s**)
  - `v5p-16 pred_mask decode_c256`: Host-0 `rank0` XProf trace (`435.8 MiB` / `456,960,616 B`, SHA-256 prefix `921422bd340f4bd6`, manifest `2027_01_01_00_57_17`, `start_http=200`, `completed_reqs=0`, read duration: **123.1 s**)
  - `v5p-16 pred_mask prefill_32k`: Host-0 `rank0` XProf trace (`704.1 MiB` / `738,256,026 B`, SHA-256 prefix `9807cdd028de50b4`, manifest `2027_01_01_00_59_17`, `start_http=200`, `completed_reqs=0`, read duration: **164.4 s**)
- **Split-Encoder Masked Fused-EP Configuration:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` on Cloud TPU `v5p-16` (`2x2x4`, `DP=16/EP=16`), 20-layer Causal Encoder Prefill (`_forward_split_encoder`, `--max-num-batched-tokens 512`, `--compile-sizes [64, 512]`), `fused_ep_w4a8` (`fused_ep_moe_v2_fp4w`), DSpark `K=5` speculative decoding (`3L` draft), prefix caching, Tier-4 SparseCore offload, and **`TPU_MOE_SKIP_PADDED_TOKENS=1` split-encoder `pred[T]` mask fix via `_route_padded_rows_nowhere()` and `local_padding_rows()`**.
- **Reference Reports & Measured Benchmarks Compared Against:**
  - Prior v5p-16 vLLM Optimized Champion XProf report: `results/v5p-16/tpu-agent-suite/diagnostics/vllm_v5p16_optimized_champion_xprof.md`
  - Split-Encoder Masked Fused-EP Benchmark Suite (`29/29` succeeded, `GSM8K 97.0%` 97/100, `Needle 100%` 4/4 at 32K–120K, plus rep2/rep3): `results/v5p-16/vllm-torchtpu/fused-ep-pred-mask-mnbt512/`
  - Prior Champion Benchmark Suite: `results/v5p-16/vllm-torchtpu/optimized-v5p-champion/`
  - Analytic TPU v5p Speed-of-Light Roofline: `results/v5p-16/tpu-agent-suite/roofline/deepseek_v41_flash_v5p_roofline.md`

> **Provenance Separation:** Every timing, op count, SHA-256 hash, HLO instruction body, verbatim tensor shape/layout, HBM footprint, bandwidth, and share in Sections 1–6 is **measured** directly from `xprof 2.24.4` CLI tools and DuckDB SQL queries over the materialized Events DB (plus measured benchmark JSONs). Speed-of-Light (SoL) ceilings are **modeled** from `deepseek_v41_flash_v5p_roofline.md`. The `mnbt=1024/2048` headroom projections in Section 5 and ranked bottleneck levers in Section 7 are **inferred** from the measured 4-point empirical scaling curve and device breakdowns.

---

## Executive Summary & Direct Answer to All Three Verification Questions

1. **Verification 1 — `pred[64]` / `pred[512]` Padded-Token Masking Across ALL Split-Encoder, Decoder, and DSpark Modules: 100% CONFIRMED (10/10 MoE Modules).**
   - Direct HLO inspection (`Events DB` + `get_hlo_neighborhood` + `get_graph_viewer --output_type=short_txt`) proves that **every single one of the 6 split-encoder modules** (`enc64_L0`, `enc64_L1_13`, `enc64_L14_19`, `enc512_L0`, `enc512_L1_13`, `enc512_L14_19`), **both decoder modules** (`dec64_L20_39`, `dec512_L20_39`), and **both DSpark 3L modules** (`dspark_40`, `dspark_80` — newly fixed as well!) now receive `pred[T]` (`pred[64]`, `pred[512]`, `pred[40]`, `pred[80]`) at `fused_moe/v2/layer.py:122` (`local_padding_rows()` via `masked_fill(-inf)` + `is-finite` + `reduce_or`) and `fused_moe/v2/layer.py:1100` (`_route_padded_rows_nowhere()` via `broadcast_select_fusion` substituting sentinel expert ID `s32[] constant(384)`, outside valid `0..383`, while zeroing routing weights at `layer.py:196` / `:1099`).
   - **Measured Encoder MoE Impact vs Prior Champion:**
     - `decode_c16` (`64-tok`): Encoder L0–L19 MoE dropped **`46.89 ms -> 12.05 ms` (`-74.3%`, `3.89x` faster)**, reaching 1:1 parity with Decoder L20–L39 (`12.91 ms`). Clean 64-tok step active `XLA Ops` fell **`105.87 -> 69.02 ms` (`-34.8%`, `1.53x` faster)**; wall span fell **`107.21 -> 72.03 ms` (`-32.8%`)**.
     - `decode_c256` (`512-tok`, first clean multi-step `c=256` capture — 12 consecutive steady-state pure decode steps with zero `barrier-cores` stalls): Encoder L0–L19 MoE dropped from `~157 ms` (`7,305–8,089 us/L` in prior champion's partial `c=256` trace) to **`40.48 ms` (`2,024 us/L`, `3.88x` faster)** — matching Decoder L20–L39 (`41.61 ms`, `2,080 us/L`) within **2.7%**. Steady-state pure `c=256` decode wall cadence is **`238.68 ms/step`** (`p50 239.25 ms`, `0.26 ms` host gap, `99.88%` streaming duty cycle).
     - `prefill_32k` (`c=8` on `DP=16`, 61 consecutive streaming 20L CED chunks): Encoder L0–L19 MoE dropped **`163.25 -> 89.81 ms/chunk` (`-45.0%`, `-73.44 ms/chunk`)**, cutting 20L CED chunk wall cadence from **`236.33 -> 164.13 ms/chunk` (`-30.5%`, `1.44x` faster)** (`0.133 ms` host gap, `99.92%` streaming duty cycle; projected `c=8` 32K TTFT drops **`15.13 s -> 10.50 s`**).
2. **Verification 2 — Exact Per-Step Device Time, Op Breakdown, and Benchmark Reconciliation Across All Three Phases:**
   - **Measured 29/29 Benchmark Suite Gains (`Split-Encoder Masked Fused-EP` vs `Prior Champion`):** Every single benchmark case improved throughput (`+3.3%` to `+157.8%`), while preserving accuracy (**GSM8K 97.0%** 97/100, **Needle 100%** 4/4 at 32K–120K). `isl32k_osl256_c1` TTFT p50 dropped **-65.8%** (`18,496 -> 6,325 ms`, `2.92x` faster) because 15/16 idle DP ranks stop routing padded tokens; `isl512_osl256_c16` TPOT p50 dropped **-35.4%** (`32.2 -> 20.8 ms`, `+46.4%` output tok/s), matching the `-34.8%` step-time drop; `isl512_osl256_c256` TPOT p50 dropped **-27.1%** (`88.9 -> 64.8 ms`, `1,923 -> 2,754 tok/s`, `+43.2%`), and `isl1k_osl960_c512` hit **`5,263.4 tok/s` (`+50.5%`)**.
   - **New #1 Decode Bottleneck at `c=256` (`recompilation-padding`):** In steady-state `decode_c256` (`16 seqs/chip x 6 DSpark toks = 96` real tokens/chip), because `--compile-sizes [64, 512]` omits `128` and `256`, those `96` real tokens pad **5.33x into the `512`-tok bucket**. While `pred[512]` skips the 416 padded tokens inside `fused_ep_moe` (`82.09 ms`), **non-MoE ops still execute at full 512-tok width (`~133 ms` = 56% of the step: `39.31 ms` EP dispatch AG, `32.87 ms` emulated Dense FP8, `25.60 ms` CSA2/SWA, `21.65 ms` AttnProj/RoPE, `7.49 ms` indexer, `6.77 ms` mHC)**. Adding `128` (and `256`) to `--compile-sizes` reclaims **`~85–92 ms/step` (`-36% to -39%` wall: `238.7 -> ~147–153 ms`, `+56% to +62%` `c=256` decode throughput)** with zero kernel changes.
   - **New #2/#3 Decode Bottlenecks at `c=16` (`69.02 ms` XLA Ops):** With Encoder MoE fixed (`24.96 ms` = `36.2%` across all 40L, still `~4.1x` above `6.09 ms` HBM floor), **emulated Dense FP8** (`13.11 ms`, **`19.0%`**, stuck at `89–163 GB/s/core` vs `1,257 GB/s/core` BF16 LM Head) and **unfused mHC/Sinkhorn** (`6.96 ms`, **`10.1%`**, `12,125` ops/step) plus **padded 64-tok EP dispatch AG** (`5.43 ms`, **`7.9%`**) now rival MoE itself (`37.0%` combined).
   - **Capture Provenance Notes (Critical for Interpreting Whole-Trace KPIs):**
     - In `decode_c16` (`56.6 s` capture, `4` TPU steps on `rank0`), `rank0` hit 4 large `barrier-cores` / `gloo:all_reduce` inter-rank waits (`185.5 ms`, `5,849.9 ms`, `126.7 ms`, `7,377.8 ms` `barrier-cores` plus a `37.1 s` inter-step gap while waiting for peer DP ranks / sparse `c=16` burst arrival), depressing whole-trace `duty_cycle_percent` to `0.8%`. The active device compute inside all 3 64-tok steps is rock-solid (`68.67–69.02 ms` `XLA Ops`; clean steps 1 & 4 wall = `71.14 / 72.92 ms`).
     - In `prefill_32k` (`c=8` on `DP=16`), CPU tracing proves `rank0` is **one of the 8 idle DP ranks** (`66x execute_dummy_batch`). Because all 16 ranks execute lockstep EP MoE and `all_gather` barriers, `rank0` directly measures the true slice-wide chunk cadence (`164.13 ms`), true 4,096-token EP MoE time (`89.81 ms`), AND exposes the 8 active ranks' exact 32K indexer latencies via `ep_sync_all_gather` (`layer.py:1283`): **`4.99 ms/chunk`** in pure CED20 (`L2 1.74 + L8 1.69 + L14 1.56 ms`), **`46.15 ms`** in mixed 32K 512-tok (`L20 10.35 + 4x6.22 + 3x3.65 ms`), and **`11.68 ms`** in 32K 64-tok decode (`83.96 ms` wall).
3. **Verification 3 — Exact Prefill Bottleneck at `mnbt=512` vs Quantified Headroom at `mnbt=1024 / 2048`:**
   - Measuring the exact same 20-layer `Enc512` modules across 4 real EP-token loads (`~512–1,024`, `1,536`, `4,096`, `8,192` EP tokens) proves that **non-MoE ops are 100% fixed at `~67.5 ms` (+ `~5.5 ms` 32K indexer = `~73 ms`) per 512-tok chunk**, while **`fused_ep_moe` (20L) scales linearly above `c=8` at `20.01 us / EP-tok` (`89.81 ms` @ `4,096` -> `171.77 ms` @ `8,192` = `1.91x` time for `2.00x` tokens)** — sitting **`18.1x` slower than TPU v5p's 459 TFLOP/s MXU SoL** (`171.8 ms` vs `9.49 ms` SoL = `5.5%` MXU peak) due to FP4 VPU microscale dequantization on v5p's 14 TFLOP/s FP32 VPU.
   - **Headroom at `mnbt=1024 / 2048` is sharply concurrency-dependent:**
     - **Low concurrency (`c=1`):** Large **`1.50x–1.65x` TTFT speedup** (`6.32 s -> ~3.8–4.2 s`), because `mnbt=512` runs `64` chunks dominated 74% by fixed non-MoE overhead and under-filled `c=128` MoE tiles (`8` toks/expert -> `16–32` toks/expert).
     - **Medium concurrency (`c=8`):** Modest **`+10%–14%` TTFT gain** (`10.50 s -> ~9.2–9.6 s`), because `4,096 -> 8,192` EP-token MoE already scales `1.91x` linearly.
     - **Saturated concurrency (`c >= 16`):** Only **`+8%–15%` aggregate prefill tok/s gain**, because **79.6%** of saturated `Enc512` (`240.3 ms`) scales linearly with tokens (`71.5%` FP4 MoE + `8.1%` ICI `all_gather`). Unlocking `>2x` saturated prefill requires optimizing the FP4 MoE kernel (coarse K-block / INT8 W8A8 requantization), FP8 EP dispatch AG, and W8A16/INT8 Dense FP8.
     - **Mandatory Guardrail:** Never raise `--max-num-batched-tokens` to `1024/2048` without adding intermediate buckets (`--compile-sizes [64, 128, 256, 512, 1024]`); otherwise `decode_c256` (`96` real toks/chip) will pad `10.7x` into `1024` and regress decode latency severely.

---

## 1. Direct Comparison: Split-Encoder Masked Fused-EP (`pred_mask`) vs Prior v5p-16 Champion, Baseline & TPU v5p SoL Roofline

### 1.1 Measured XProf Phase-by-Phase Progression

| Phase / Step Regime | Metric | Prior `baseline-full-cold` (`k=1`, 40L, `mnbt=64`) | Prior `optimized-v5p-champion` (`K=5`, 20L CED, `mnbt=512`, unmasked Enc) | **Split-Encoder Masked Fused-EP `pred_mask`** (`K=5`, 20L CED, `mnbt=512`, masked Enc+Dec+DS) | **Delta (`Split-Encoder Masked Fused-EP` vs `Prior Champ`)** | Modeled v5p SoL (`DP16/EP16`) | Remaining Gap vs SoL |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| **`decode_c16`** *(64-tok clean, n=2; active n=3)* | Wall Span / Active `XLA Ops` | `101.52 ms` / `92.30 ms` | `107.21 ms` / `105.87 ms` | **`72.03 ms`** (`71.14–72.92`) / **`69.02 ms`** (n=3: `68.67 ms`) | **`-32.8%` wall / `-34.8%` active (`1.53x` faster)** | `~8–10 ms` (`k=5` total) | `~7.2–9.0x` |
| **`decode_c16`** *(64-tok)* | Encoder L0–19 MoE / Decoder L20–39 MoE | `14.3` / `14.3 ms` | `46.89 ms` / `14.69 ms` | **`12.05 ms` / `12.91 ms`** (`24.96 ms` 40L) | **`-74.3%` Enc MoE (`3.89x` faster); 1:1 parity!** | `6.09 ms` (40L HBM floor) | `4.10x` |
| **`decode_c16`** *(512-tok mixed, n=1)* | Active `XLA Ops` / Enc20L MoE | N/A | `352.85 ms` / `192.62 ms` | **`199.67 ms` / `34.00 ms`** (`Dec20L: 14.54 ms`) | **`-43.4%` active (`1.77x`), `-82.3%` Enc MoE (`5.67x`)** | — | — |
| **`decode_c256`** *(steady pure decode, n=12)* | Wall Cadence / Active `XLA Ops` / Host Gap | `117.35 ms` / `107.87 ms` / `9.5 ms` | *(rank0 dup of c16; supp. 293MB partial `~335 ms`)* | **`238.68 ms`** (`p50 239.25`) / **`238.12 ms`** / **`0.26 ms`** | **`~-29%` vs partial c256 (`-116.5 ms` Enc MoE saved)** | `16.95 ms` (`k=5`, `4.84 ms` TPOT @ `tau=3.5`) | `14.1x` (`~8.9x` w/ 128-tok bucket) |
| **`decode_c256`** *(steady pure decode, n=12)* | Encoder L0–19 MoE / Decoder L20–39 MoE | — | `~157 ms` (`7.3–8.1 ms/L`) / `41.93 ms` | **`40.48 ms` (`2,024 us/L`) / `41.61 ms` (`2,080 us/L`)** | **`-74.2%` Enc MoE (`3.88x` faster); within 2.7% of Dec!** | `6.36 ms` (40L `k=5`) | `12.9x` |
| **`decode_c256`** *(ramp-up mixed 512, n=11)* | Wall Cadence / Active `XLA Ops` / Enc20L MoE | N/A | N/A | **`397.51 ms`** / **`394.62 ms`** / **`171.77 ms`** (`8,589 us/L`) | Full 16-rank saturation (`8,192` real EP toks) | — | — |
| **`prefill_32k`** *(pure 20L CED `c=8`, n=61)* | Chunk Wall / Active `XLA Ops` / Host Gap | `118.51 ms` (64 tok, 40L) | `236.33 ms` / `236.08 ms` / `0.09 ms` | **`164.13 ms`** (`p50 164.13`) / **`163.77 ms`** / **`0.13 ms`** | **`-30.5%` chunk (`-72.2 ms`, `1.44x` faster)** | `33.7 ms/512-tok` (20L SoL) | `4.87x` (`c=8`) / `7.13x` (sat) |
| **`prefill_32k`** *(pure 20L CED `c=8`)* | 20L MoE / Projected 32K TTFT (`64x`) | `60.68 s` (40L) | `163.25 ms` / `15.13 s` | **`89.81 ms` / `10.50 s`** (`c=1` bench: **`6.32 s`**!) | **`-45.0%` MoE (`-73.4 ms`), `-4.63 s` TTFT (`-65.8%` @ c=1)** | `2.16 s` (20L @ `mnbt=2048`) | `4.86x` (`2.93x` @ c=1) |
| **`prefill_32k`** *(mixed 512, n=2; 32K dec64, n=1)* | Wall Span (`512` mixed / `64` 32K decode) | N/A | `437.25 ms` (`512` mixed) / `363.17 ms` (`512e+64d`) | **`258.76 ms`** (`277.3 / 240.3`) / **`83.96 ms`** (`dec64` @ 32K) | **`-40.8%` on 512 mixed (`-178.5 ms`)** | — | — |
| **Peak HBM** (`c16` / `c256` / `p32k`) | Peak Usage (`95.73 GiB` cap, `25.8–26.0 GiB` free) | `65.37–65.59 GiB` | `69.84 / 69.82 GiB` | **`69.69 / 69.90 / 69.84 GiB`** (`72.8%–73.0%`, frag `13.4–14.1%`) | Flat (`±0.1 GiB`); `25.8–26.0 GiB` free headroom | `26.28 GiB` weights + KV | `25.8 GiB` free |

### 1.2 Measured Split-Encoder Masked Fused-EP Benchmark Suite (`29/29` Succeeded) vs Prior Champion & XProf Reconciliation

- **Accuracy (Measured, zero degradation from `pred[T]` masking):**
  - **GSM8K (`100` samples):** **`97.0%`** (`97/100` correct, `0` errors, `72.64 s` elapsed).
  - **Needle-in-a-Haystack (`32K–120K`, depth `0.5`):** **`100%` (`4/4` passed)** — 32K (`6.69 s`), 64K (`12.64 s`), 96K (`19.32 s`), 120K (`24.10 s`) — matching prior champion `4/4` while running **~2.7x faster** at single-request long context.

| Benchmark Case (`v5p-16`, `DP=16/EP=16`) | Prior Champ TTFT p50 | **Split-Encoder Masked Fused-EP TTFT p50** | TTFT Delta | Prior Champ TPOT p50 | **Split-Encoder Masked Fused-EP TPOT p50** | TPOT Delta | Prior Champ Out tok/s | **Split-Encoder Masked Fused-EP Out tok/s** | Out Delta | Spec Accept (`tau`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `isl512_osl256_c1` | 544.2 ms | **308.4 ms** | -43.3% | 23.8 ms | **14.9 ms** | -37.5% | 28.1 | **47.5** | **+68.8%** | 57.4% (`3.87`) |
| `isl512_osl256_c16` | 769.7 ms | **546.5 ms** | -29.0% | 32.2 ms | **20.8 ms** | -35.4% | 408.8 | **598.5** | **+46.4%** | 66.3% (`4.31`) |
| `isl512_osl256_c64` | 1,458.3 ms | **971.3 ms** | -33.4% | 47.2 ms | **34.1 ms** | -27.8% | 1,089.8 | **1,288.8** | **+18.3%** | 62.6% (`4.13`) |
| `isl512_osl256_c256` | 2,175.4 ms | **1,998.6 ms** | -8.1% | 88.9 ms | **64.8 ms** | -27.1% | 1,923.4 | **2,754.1** | **+43.2%** | 62.8% (`4.14`) |
| `isl1k_osl256_c1` | 4,813.7 ms | **1,337.4 ms** | -72.2% | 24.0 ms | **14.5 ms** | -39.7% | 23.3 | **34.3** | **+47.0%** | 62.8% (`4.14`) |
| `isl1k_osl256_c64` | 2,289.9 ms | **1,984.0 ms** | -13.4% | 50.8 ms | **39.8 ms** | -21.7% | 972.9 | **1,004.7** | **+3.3%** | 61.1% (`4.05`) |
| `isl1k_osl256_c256` | 3,741.6 ms | **3,659.9 ms** | -2.2% | 90.0 ms | **73.0 ms** | -18.9% | 1,893.7 | **2,441.0** | **+28.9%** | 60.8% (`4.04`) |
| `isl1k_osl960_c64` | 1,857.8 ms | **1,284.9 ms** | -30.8% | 36.1 ms | **25.9 ms** | -28.3% | 1,469.6 | **2,004.0** | **+36.4%** | 78.4% (`4.92`) |
| `isl1k_osl960_c256` | 3,016.0 ms | **2,747.3 ms** | -8.9% | 73.8 ms | **50.3 ms** | -31.9% | 2,472.7 | **3,658.0** | **+47.9%** | 79.1% (`4.96`) |
| `isl1k_osl960_c512` | 21,638.7 ms | **14,098.9 ms** | -34.8% | 76.7 ms | **62.5 ms** | -18.5% | 3,497.0 | **5,263.4** | **+50.5%** | 80.2% (`5.01`) |
| `isl32k_osl256_c1` | 18,495.8 ms | **6,324.8 ms** | -65.8% | 26.3 ms | **20.2 ms** | -23.3% | 10.1 | **22.9** | **+127.6%** | 54.9% (`3.75`) |
| `isl32k_osl256_c16` | 21,891.6 ms | **21,191.5 ms** | -3.2% | 89.4 ms | **66.8 ms** | -25.3% | 71.6 | **92.5** | **+29.2%** | 50.4% (`3.52`) |
| `isl32k_osl256_c32` | 26,806.7 ms | **25,859.8 ms** | -3.5% | 104.0 ms | **91.6 ms** | -11.9% | 106.8 | **128.0** | **+19.9%** | 54.6% (`3.73`) |
| `isl64k_osl256_c1` | 35,783.4 ms | **12,869.8 ms** | -64.0% | 30.1 ms | **19.0 ms** | -36.8% | 5.9 | **14.1** | **+140.3%** | 55.7% (`3.79`) |
| `isl64k_osl256_c16` | 42,776.4 ms | **41,488.0 ms** | -3.0% | 95.3 ms | **88.5 ms** | -7.1% | 49.3 | **55.8** | **+13.2%** | 50.9% (`3.54`) |
| `isl128k_osl256_c1` | 71,203.3 ms | **26,901.6 ms** | -62.2% | 37.0 ms | **21.4 ms** | -42.1% | 3.2 | **7.9** | **+147.8%** | 63.1% (`4.15`) |
| `isl128k_osl256_c8` | 80,125.0 ms | **45,992.4 ms** | -42.6% | 110.9 ms | **37.2 ms** | -66.4% | 14.1 | **36.2** | **+157.8%** | 51.7% (`3.58`) |
| `pc_isl1536_p1280_hr100_c64` | 1,455.5 ms | **952.9 ms** | -34.5% | 47.4 ms | **41.2 ms** | -13.0% | 915.7 | **1,213.0** | **+32.5%** | 59.4% (`3.97`) |
| `pc_isl32k_p0_hr0_c32` | 26,237.0 ms | **25,196.7 ms** | -4.0% | 102.9 ms | **86.1 ms** | -16.3% | 85.3 | **114.3** | **+33.9%** | 52.2% (`3.61`) |
| `pc_isl32k_p25k6_hr100_c32` | 8,164.5 ms | **6,608.4 ms** | -19.1% | 111.5 ms | **94.9 ms** | -14.9% | 182.9 | **221.5** | **+21.1%** | 46.4% (`3.32`) |
| `pc_isl32k_p30k4_hr100_c32` | 5,075.1 ms | **3,071.2 ms** | -39.5% | 113.9 ms | **79.2 ms** | -30.5% | 193.9 | **288.7** | **+48.9%** | 53.7% (`3.69`) |
| `pc_isl64k_p51k2_hr100_c16` | 13,733.5 ms | **11,901.1 ms** | -13.3% | 117.4 ms | **95.9 ms** | -18.3% | 64.5 | **86.5** | **+34.1%** | 50.3% (`3.51`) |

**Replicate Stability (`rep2` / `rep3`):** `isl32k_osl256_c1` TTFT p50 = `6,324.8 / 6,311.3 / 6,307.5 ms` (`<0.3%` spread); `isl512_osl256_c256` Out tok/s = `2,754.1 / 2,797.1 / 2,769.2 tok/s` (`<1.5%` spread, TPOT p50 `64.8 / 62.8 / 60.4 ms`); `isl1k_osl960_c256` Out tok/s = `3,658.0 / 3,694.7 / 3,986.6 tok/s` (TPOT p50 `50.3 / 52.0 / 50.6 ms`); `isl1k_osl960_c512` Out tok/s = `5,263.4 / 4,665.8 / 4,711.7 tok/s` (TPOT p50 `62.5 / 63.4 / 62.7 ms`).

**Exact Quantitative Reconciliation Between XProf Step Times and End-to-End Benchmarks:**
- **`isl512_osl256_c16` (`TPOT p50 = 20.8 ms`, `-35.4%`):** Clean 64-tok XProf step = `72.03 ms` (`-32.8%`). At measured `spec_accept_rate = 66.3%` (`tau = 1 + 5 x 0.663 = 4.32 tok/step`), pure-decode TPOT is `72.03 / 4.32 = 16.7 ms/tok` (rising to `20.8 ms` p50 with mixed 512-tok prompt steps).
- **`isl512_osl256_c256` (`TPOT p50 = 64.8 ms`, `-27.1%`) & `isl1k_osl960_c256` (`TPOT p50 = 50.3 ms`, `-31.9%`):** Steady-state pure `decode_c256` XProf step = `238.68 ms`. At `isl512` `tau = 4.14` (`62.8%`), pure-decode TPOT = `238.68 / 4.14 = 57.7 ms/tok` (`64.8 ms` p50 incl. ramp-up mixed steps at `397.5 ms`); at `isl1k_osl960` `tau = 4.96` (`79.1%`, long OSL minimizes ramp-up share), pure-decode TPOT = `238.68 / 4.96 = 48.2 ms/tok` vs **`50.3 ms`** measured (**within 4.2%**!).
- **`isl32k_osl256_c1` (`TTFT p50 = 6,324.8 ms`, `-65.8%`) vs `isl32k_osl256_c16` (`21,191.5 ms`, `-3.2%`):** At `c=1` on `DP=16`, 15/16 DP ranks are idle dummy ranks; `pred[512]` cuts EP tokens `16x` (`8,192 -> 512`), dropping 20L MoE from `~163 ms -> ~25 ms/chunk`, leaving `~73 ms` fixed non-MoE + `~25 ms` MoE = `~98 ms/chunk x 64 = 6.27 s` (matching `6.32 s` to `<1%`!). At `c=16`, all 16 DP ranks prefill real 512-tok chunks (`8,192` real EP tokens), so `pred[512]` has zero padded tokens to skip during pure prefill (`-3.2%` TTFT, while decode TPOT still drops `-25.3%` and output tok/s rises `+29.2%`!).

---

## 2. Verification 1: HLO Proof of `pred[T]` Masking Across All 10 Compiled MoE Modules

Every single compiled MoE module in Split-Encoder Masked Fused-EP — all **6 split-encoder modules** (`v41_encoder_head/middle/tail` at `T=64` and `T=512`), both **decoder modules** (`v41_decoder` at `T=64` and `T=512`), and both **DSpark 3L draft modules** (`T=40` and `T=80`) — now carries active `pred[T]` padded-token masking on **100% of MoE layers**.

| Module Role (Program ID) | Layers | Prior Champ `layer.py:122` Inputs | **Split-Encoder Masked Fused-EP `layer.py:122` Inputs** (`n` ops) | **Split-Encoder Masked Fused-EP `layer.py:1100` Inputs** (`n` ops) | Prior Champ MoE (`us/L`) | **Split-Encoder Masked Fused-EP `decode_c16` (`us/L`)** | **Split-Encoder Masked Fused-EP `decode_c256` (`us/L`)** | **Split-Encoder Masked Fused-EP `prefill_32k` (`us/L`)** |
| :--- | :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `enc64_L0` (`13192243775034783086`) | 1 | `['bf16[64,384]']` (NO MASK) | `['bf16[64,384]', 'pred[64]']` (1) | `['s32[64,6]', 'pred[64]']` (1) | 2,611.8 (c16) | **420.1** (`6.22x`) | — | 730.1 (32K d64) |
| `enc64_L1_13` (`5970853827247803692`) | 13 | `['bf16[64,384]']` (NO MASK) | `['bf16[64,384]', 'pred[64]']` (13) | `['s32[64,6]', 'pred[64]']` (13) | 2,352.6 (c16) | **591.4** (`3.98x`) | — | 704.3 (32K d64) |
| `enc64_L14_19` (`15265355963445247022`) | 6 | `['bf16[64,384]']` (NO MASK) | `['bf16[64,384]', 'pred[64]']` (6) | `['s32[64,6]', 'pred[64]']` (6) | 2,282.5 (c16) | **633.0** (`3.61x`) | — | 733.5 (32K d64) |
| `dec64_L20_39` (`2966280578708480405`) | 20 | `['bf16[64,384]', 'pred[64]']` | `['bf16[64,384]', 'pred[64]']` (20) | `['s32[64,6]', 'pred[64]']` (20) | 734.7 (c16) | **641.4** (parity) | — | 577.8 (32K d64) |
| `enc512_L0` (`16690032290475176923`) | 1 | `['bf16[512,384]']` (NO MASK) | `['bf16[512,384]', 'pred[512]']` (1) | `['s32[512,6]', 'pred[512]']` (1) | 10,781.5 (c16) / 8,712 (p32k) | **1,491.8** (`7.23x`) | **1,956.3** pure / 9,804 ramp | **5,189.4** (`1.68x`) |
| `enc512_L1_13` (`14536953945018942747`) | 13 | `['bf16[512,384]']` (NO MASK) | `['bf16[512,384]', 'pred[512]']` (13) | `['s32[512,6]', 'pred[512]']` (13) | 9,643.7 (c16) / 8,261 (p32k) | **1,741.6** (`5.54x`) | **2,065.1** pure / 8,667 ramp | **4,423.6** (`1.87x`) |
| `enc512_L14_19` (`9811025891140110166`) | 6 | `['bf16[512,384]']` (NO MASK) | `['bf16[512,384]', 'pred[512]']` (6) | `['s32[512,6]', 'pred[512]']` (6) | 9,412.0 (c16) / 8,537 (p32k) | **1,644.1** (`5.72x`) | **1,947.0** pure / 8,216 ramp | **4,519.6** (`1.89x`) |
| `dec512_L20_39` (`16747960664826289559`) | 20 | `['bf16[512,384]', 'pred[512]']` | `['bf16[512,384]', 'pred[512]']` (20) | `['s32[512,6]', 'pred[512]']` (20) | 712.1 (c16) / 2,097 (c256) | **727.0** | **2,080.3** pure / 3,385 ramp | **952.9** (mixed) |
| `dspark_40` (`6876085359107200375`) | 3 | `['bf16[40,128]']` (NO MASK) | `['bf16[40,128]', 'pred[40]']` (3) | `['s32[40,3]', 'pred[40]']` (3) | 393.8 (c16) | **372.1** | 982.3 (ramp) | 301.9–407.4 |
| `dspark_80` (`3502699983590021187`) | 3 | *(not captured)* | `['bf16[80,128]', 'pred[80]']` (3) | `['s32[80,3]', 'pred[80]']` (3) | — | — | **1,707.3** pure / 1,464 ramp | — |

### 2.1 Verbatim HLO Mechanism Proof (`get_graph_viewer --output_type=short_txt` on `enc64_L0` & `enc512_L0`)

Inspecting the compiled HLO bodies of `enc64_L0` (`13192243775034783086`) and `enc512_L0` (`16690032290475176923`) confirms the exact two-stage mask pipeline (`local_padding_rows()` -> `_route_padded_rows_nowhere()`):

1. **Module Input Parameter (`pred[512]`):** `param.35 = pred[512]{0:T(512)(128)(4,1)} parameter(38)` in `enc64_L0` (sliced to `pred[64]`) and `param.34 = pred[512]{0:T(512)(128)(4,1)} parameter(38)` in `enc512_L0` propagate directly into every MoE layer.
2. **`local_padding_rows()` (`layer.py:122`, `fused_computation.67` in `enc64_L0` / `fused_computation.106` in `enc512_L0`):**
   ```text
   as_strided.49   = pred[64,384]  broadcast(param_1.1706), dimensions={0}       # mask from pred[64]
   masked_fill.12  = f32[64,384]   select(as_strided.49, broadcast(-inf), convert(bf16[64,384]))
   is_finite.8     = pred[64,384]  is-finite(masked_fill.12)
   reduce.267      = pred[64]      reduce(is_finite.8, constant(false)), dimensions={1}, to_apply=reduce_or
   ```
   Every padded row has its 384 router logits filled with `-inf`, producing `false` in `reduce_or` (`valid_row_mask`).
3. **`_route_padded_rows_nowhere()` (`layer.py:1100`, `fused_computation.126` in `enc64_L0` / `fused_computation.121` in `enc512_L0`):**
   ```text
   constant.93.clone.1 = s32[]{:T(128)} constant(384)                            # out-of-range sentinel E=384
   broadcast_in_dim.97 = s32[64,6]      broadcast(constant.93.clone.1), dimensions={}
   ROOT select_n.208   = s32[64,6]      select(broadcast(pred[64]), topk_ids, broadcast_in_dim.97)
   ```
   Simultaneously, `select_bitcast_fusion` (`layer.py:196`, `T=64`) and `divide_select_fusion` (`layer.py:1099`, `T=512`) zero the top-k routing weights (`select(pred[T], normalized_weights, 0.0)`). Because sentinel expert ID `384` lies outside `[0..383]` on every EP rank, `fused_ep_moe_v2_fp4w` accumulates **0 tokens** for every padded row across all 16 chips.

---

## 3. Trace Coverage, Capture Provenance Audit & SparseCore / Async Overlap

### 3.1 Hardware Coverage & `op_event_counts` (Excluding Hardware Perf Counters)

| Trace | Chip Traced | `TPU:0` XLA Ops | `TPU:1` XLA Ops | `TPU:0 SC 0` Ops | `TEC 0` Ops (4x SC) | Untraced Ranks |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `decode_c16` | Rank 0 (`1/16` chips) | `98,958` (`406.30 ms`) | `98,958` (`406.29 ms`) | `1,136` (`9.25 ms`) | `2,411–2,735` (`7.54–8.36 ms`) | Ranks `1–15` (`15/16` chips) |
| `decode_c256` | Rank 0 (`1/16` chips) | `564,357` (`8,228.78 ms`) | `564,357` (`8,228.77 ms`) | `7,556` (`140.04 ms`) | `36,492–38,589` (`126.65–134.04 ms`) | Ranks `1–15` (`15/16` chips) |
| `prefill_32k` | Rank 0 (`1/16` chips, idle DP dummy rank) | `728,949` (`10,958.99 ms`) | `728,949` (`10,958.97 ms`) | `9,522` (`114.06 ms`) | `48,664–51,310` (`93.65–106.23 ms`) | Ranks `1–15` (`15/16` chips) |

*Every trace covers 1 of 16 chips (symmetric MegaCore `TPU:0` and `TPU:1` with identical op counts and active times within `<0.01%`). Rankings apply to Host-0 `rank0` alone; `ep_sync_all_gather` (`layer.py:1283`) directly reflects straggler delay from the 15 untraced EP ranks.*

### 3.2 Critical Capture Window & Idle-Gap Provenance Audit

- **`decode_c16` (`56.63 s` capture window, 4 TPU steps on `rank0`):**
  - Step 1 (`[5,317.5..5,388.7 ms]`, `1 req, 64 toks, kv_len=650`): **Clean 64-tok decode = `71.14 ms`** (`69.0 ms` XLA Ops, `1.98 ms` `barrier-cores`).
  - Step 2 (`[5,396.3..11,503.5 ms]`, `1 req, 64 toks, kv_len=655`): Active compute is normal (`67.97 ms` XLA Ops), but `rank0` waited in `barrier-cores` for `185.47 ms` entering `Dec64` and `5,849.90 ms` entering `DSpark`, while host waited in `gloo:all_reduce` (`_dp_coordinated_step`, `6,045.2 ms`).
  - Step 3 (`[11,503.8..19,224.3 ms]`, `2 reqs, 512 toks, kv_len min=0 avg=330 max=660`): Active compute is **`199.67 ms`** (`XLA Ops`, `-43.4%` vs prior champion!), with `126.71 ms` + `7,377.79 ms` `barrier-cores` waits, followed by a `37.1 s` inter-step `gloo:all_reduce` wait (`44,755 ms` total) until Step 4.
  - Step 4 (`[56,320.3..56,393.2 ms]`, `2 reqs, 64 toks, kv_len=506..666`): **Clean 64-tok decode = `72.92 ms`** (`69.0 ms` XLA Ops, `0.01 ms` `barrier-cores`).
  - *Consequence:* Whole-trace KPIs (`duty_cycle=0.8%`, `roofline=5.80%`) reflect those 4 inter-rank capture stalls (triggered by sparse `c=16` burst arrival / peer-rank DP wait during the 56s window). All per-step breakdowns below isolate exact active `XLA Ops` and clean steps 1 & 4.
- **`decode_c256` (`15.80 s` capture window, 26 full 512-tok steps on `rank0`, ZERO `barrier-cores` >5 ms):**
  - Step 1 (`[23.9..341.8 ms]`): Partial first step (`317.9 ms`), followed by a `4.70 s` inter-request idle gap before the `c=256` burst begins (`duty_cycle=61.3%` overall, **`99.88%` streaming**).
  - Steps 2–13 (`[5,039.9..10,266.1 ms]`, `6 -> 16 reqs/rank`): **12 ramp-up mixed prefill+decode steps** (`397.51 ms` mean clean span, `n=11`; Step 4 had a one-time `203.6 ms` host pause switching DSpark bucket `dspark_40 -> dspark_80`). All 16 DP ranks are saturated at 512 real tokens/chip in Enc20L (`240.30 ms`), while Dec20L grows (`127.5 -> 156.9 ms`) as active decoding sequences climb `6 -> 16`.
  - Step 14 (`[10,266.4..10,588.9 ms]`, `16 reqs/rank`, `kv_len 516..536`): Transition step (`322.51 ms`) as prompts finish prefilling.
  - **Steps 15–26 (`[10,589.2..13,456.5 ms]`, `16 reqs/rank`, `kv_len 518 -> 577`): 12 consecutive steady-state pure `c=256` decode steps (`238.68 ms` mean span, `p50 239.25 ms`, `0.26 ms` host gap, `0.09 ms` `barrier-cores`)!**
- **`prefill_32k` (`120.17 s` capture window, 67 TPU steps on `rank0`):**
  - CPU tracing proves `rank0` executed **`66x execute_dummy_batch`** (`_run_dp_idle_pairing` -> `_dummy_run`, `0 ModelForward` events) — i.e., `rank0` is **one of the 8 idle DP ranks** during `c=8` 32K prefill on `DP=16`.
  - Steps 1–2 (`7.76 s` and `4.90 s` gaps at burst arrival), followed by **61 consecutive streaming pure 20L CED prefill chunks (Steps 3–63, `[12,963.5..22,983.5 ms]`)** at **`164.13 ms/chunk`** (`0.133 ms` host gap, **`99.92%` streaming duty cycle**; overall `9.2%` duty cycle is strictly due to the `90.08 s` post-prefill idle gap before Step 67 and a `3.95 s` `barrier-cores` stall on Step 66).
  - Steps 64–65 (`[22,983.6..23,501.3 ms]`): 2 clean 32K mixed 512-tok steps (`277.28 ms` and `240.25 ms`, `0.12 ms` host gap). Step 67 (`[119,476.3..119,560.3 ms]`): 1 clean 32K 64-tok decode step (`83.96 ms`).

### 3.3 Tier-4 SparseCore Utilization & Async Overlap (`analyze_async_overlap`)

| Trace | Async Ops Count | Hidden / Partial / Exposed | **Async Overlap Ratio** | `SC 0` Busy / Active TC Span | **TC / SC Concurrency Ratio** | Per-Step `SC 0` Busy |
| :--- | ---: | :--- | ---: | :--- | ---: | :--- |
| `decode_c16` | `23,226` | `18,849` / `3,177` / `1,200` | **`97.45%`** | `9.25 ms` / `406.30 ms` active (`2.28%` active; `0.02%` wall) | **`99.44%`** | `1.05 ms` (`64-tok`), `6.17 ms` (`512` mixed) |
| `decode_c256` | `154,263` | `120,477` / `23,095` / `10,691` | **`98.45%`** | `140.05 ms` / `8,228.78 ms` active (`1.70%` active; `1.04%` span) | **`99.67%`** | `5.07 ms` (pure c256), `5.72 ms` (ramp-up) |
| `prefill_32k` | `200,064` | `159,984` / `27,236` / `12,844` | **`99.04%`** | `114.06 ms` / `10,958.99 ms` active (`1.04%` active; `0.10%` span) | **`99.63%`** | `1.66 ms` (CED20 dummy), `4.02 ms` (mixed), `0.98 ms` (d64) |

Tier-4 SparseCore offloading hides **97.45%–99.04%** of async DMA/KV/gather work behind TensorCore compute (`99.44%–99.67%` TC/SC concurrency) while consuming only **1.0%–2.3%** of SparseCore capacity during active steps (~98% SparseCore headroom remains unused).

---

## 4. KPI Summary, Cost-Model Blind Spots & Mutually-Exclusive Per-Step Op Breakdown

### 4.1 Measured KPIs Across All Three Traces

| Metric | `decode_c16` (`rank0`) | `decode_c256` (`rank0`) | `prefill_32k` (`rank0`) | Source Tool | Notes / Caveats |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `step_active_time_ms` | `69.02 ms` (`64-tok` n=2; `199.67` mixed) | `238.12 ms` (pure c256 n=12; `394.62` ramp) | `163.77 ms` (CED20 n=61; `257.29` mix; `79.49` d64) | `query_events_db` | Sum of disjoint `TPU:0` `XLA Ops` `self_time_ns` per clean step. |
| `wall_cadence_ms` | `72.03 ms` (`71.14–72.92` clean n=2) | `238.68 ms` (`p50 239.25` pure n=12) | `164.13 ms` (`p50 164.13` CED20 n=61) | `query_events_db` | Exact inter-step TPU wall cadence excluding capture-boundary stalls. |
| `host_idle_gap_ms` | `3.81 ms` *(n=1 clean gap; 2 stalls >5s)* | `0.26 ms` (pure n=12; `0.28 ms` ramp) | `0.13 ms` (streaming CED20 n=61) | `query_events_db` | Near-zero streaming host gap (`99.88%–99.92%` streaming duty cycle). |
| `duty_cycle_percent` | `0.8%` *(whole trace; 95%+ in clean steps)* | `61.3%` *(`99.88%` streaming)* | `9.2%` *(`99.92%` streaming)* | `get_kpi_metrics` | Whole-trace duty cycles lowered by capture-window inter-burst waits (`c16` 56s, `c256` 4.7s, `p32k` 90s). |
| `mxu_utilization_percent` | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `get_kpi_metrics, get_kernel_utilization` | Hardware perf counters absent; `compute_efficiency_percent` (`0.02%–1.89%`) is NOT MXU util. |
| `hbm_bw_utilization_percent` | `5.80%` *(idle-diluted)* | `147.21%` *(phantom artifact)* | `22.21%` *(idle-diluted)* | `get_roofline_model` | Static cost-model phantom bytes (Sec 4.2). Real BF16 LM Head: `88.5%–90.9%` HBM (`64-tok`) / `91.4%` MXU (`512-tok`); Dense FP8: `6.5%–11.8%` HBM. |
| `ici_bw_utilization_percent` | `76.8%` (`64-tok`: `76.8 GB/s`) / `81.0%` (`512-tok`) | `81.0%` (`81.0 GB/s` on `512-tok` AG) | `81.0%` (`81.0 GB/s`; `88.1%` L0) | `query_events_db` | `(15/16 * output_bytes) / p50_us` vs v5p `100 GB/s` one-way link peak (`layer.py:1254`). |
| `sparsecore_utilization_percent` | `2.28%` active (`0.02%` span) | `1.70%` active (`1.04%` span) | `1.04%` active (`0.10%` span) | `events_db_info, analyze_async_overlap` | `TPU:0 SparseCore 0` `Sparse Core Ops` busy / active `TPU:0` time (and total span). |
| `async_overlap_percent` | `97.45%` (`99.44%` TC/SC) | `98.45%` (`99.67%` TC/SC) | `99.04%` (`99.63%` TC/SC) | `analyze_async_overlap` | Overall async op overlap ratio + TC/SC pairwise concurrency. |
| `peak_hbm_gib` | `69.69 GiB` (`72.8%`) | `69.9 GiB` (`73.0%`) | `69.84 GiB` (`73.0%`) | `get_kpi_metrics, get_memory_profile` | `95.73 GiB` cap (`25.82–26.04 GiB` free; `13.4%–14.1%` frag). |

### 4.2 Cost-Model Blind Spots & Bandwidth Forensic Audit

1. **Opaque Pallas Custom Calls (`flops_provenance: "mixed"`, `derived_flops_fraction: 0.0008 / 0.0061 / 0.0092`, `has_opaque_custom_calls: true`):** XLA assigns `0 FLOPs` and `0 bytes` to `fused_ep_moe_v2_fp4w`, `csa2`, `wo_a_projection`, `qb_rope`, `qa_rope`, `compress_rope`, `delayed_post_pre_flat_jax`, and `moe_v2_combine`. In `decode_c256`, `custom_call_share_pct = 40.86%` of total device self-time (and `~55%–70%` of active step time across phases). `compute_efficiency_percent` (`0.02% / 1.89% / 0.27%`) is strictly a lower bound over non-custom-call XLA ops (further diluted by IDLE time in `c16` and `p32k`).
2. **Hardware Perf Counters & LLO Debug Info Absent:** `mxu_utilization_percent` is `null` (`unavailable`, `0` counter devices) and `get_llo_analysis` returned `status: "UNAVAILABLE", reason: "LLO_DATA_ABSENT"` (`required_flags: ["--xla_xprof_register_llo_debug_info=true"]`) on all 3 traces. All Pallas kernels are measured as opaque timing blocks with verbatim HLO `call_shapes`.
3. **Phantom-Byte Roofline Bandwidth Artifacts (`get_hlo_stats --sort_by=bandwidth`) vs Real Measured HBM/MXU Performance:**
   - In `decode_c256`, `conditional.127` (`0.013 us/call`, `52` calls) reports **`1,264,468,846 GB/s` (`1.26 EB/s`!)** from full KV-pool tensor shapes attached to branch headers, inflating program `hbm_bw_gibs` to `1,895.22 GiB/s` vs `1,287.45 GiB/s` per-core peak (`147.21%`).
   - In `prefill_32k`, `publish_swa_word_pool.call-start.2.update` and `csa2_publish_words_scales.call-update` (`0.125–0.128 us/call`) report **`376,653,367–382,662,864 GB/s` (`~383 PB/s`!)**.
   - **Real Verified Compute-Op Bandwidth (Events DB):**
     - **BF16 LM Head (`utils.py:91`, `bf16[64,5120]x[129280,5120]`):** `533–549 us` -> **`1,222.5–1,257.1 GB/s/core` (`88.5%–90.9%` of `1,382 GB/s/core` peak HBM BW!)**.
     - **BF16 LM Head (`512-tok`, `bf16[512,5120]x[129280,5120]` in `decode_c256`):** `1,615 us` -> **`419.7 TFLOP/s` (`91.4%` of v5p's `459 TFLOP/s` BF16 MXU peak!)** (`452.5 GB/s/core`, compute-bound).
     - **Emulated Dense FP8 (`quantized_matmul/util.py:92`, `f8e4m3fn x f8e4m3fn`):** stuck at **`89.3–162.9 GB/s/core` (`6.5%–11.8%` of peak HBM BW)** across every shape (`[512,8192]x[8192,5120]` = `392.7 us` @ `118.9 GB/s/core`; `[512,15360]x[15360,5120]` = `514.0 us` @ `89.3 GB/s/core`; `[64,1280]x[1280,4096]` = `81.9 us` @ `154.8 GB/s/core`) — proving XLA FP8 emulation remains a severe **~8–10x** bandwidth bottleneck on TPU v5p.

### 4.3 Complete Mutually-Exclusive Per-Step Op Breakdown (`TPU:0` Disjoint `XLA Ops`)

Every cell below sums `self_time_ns` over disjoint `category = 'XLA Ops'` buckets on `TPU:0` (zero double-counting), reconciled against exact TPU wall span:

| Subsystem (`TPU:0` Disjoint `XLA Ops`) | Prior Champ `c16` 64-tok | **Split-Encoder Masked Fused-EP `c16` 64-tok (n=2)** | **Split-Encoder Masked Fused-EP `c16` 512 mixed (n=1)** | **Split-Encoder Masked Fused-EP `c256` Pure Decode (n=12)** | **Split-Encoder Masked Fused-EP `c256` Ramp Mixed (n=11)** | **Split-Encoder Masked Fused-EP `p32k` 20L CED (n=61)** | **Split-Encoder Masked Fused-EP `p32k` 512 Mixed (n=2)** | **Split-Encoder Masked Fused-EP `p32k` 32K Dec64 (n=1)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main 40L/20L FP4 MoE (`fused_ep_moe_g24`) | 61.54 (58.1%) | **24.96 (36.2%)** | 48.54 (24.3%) | **82.09 (34.5%)** | 239.47 (60.7%) | **89.81 (54.8%)** | 71.82 (27.9%) | 25.28 (31.8%) |
| DSpark 3L FP4 MoE (`fused_ep_moe_g8`) | 1.16 (1.1%) | 1.18 (1.7%) | 1.12 (0.6%) | 5.12 (2.2%) | 4.13 (1.0%) | 0.00 (0.0%) | 1.22 (0.5%) | 0.97 (1.2%) |
| EP Token Dispatch `all_gather` (`layer.py:1254`) | 5.03 (4.8%) | **5.43 (7.9%)** | 39.13 (19.6%) | **39.31 (16.5%)** | 39.26 (9.9%) | **19.34 (11.8%)** | 38.97 (15.1%) | 5.43 (6.8%) |
| EP Sync Wait `all-gather` (`layer.py:1283`) | 2.36 (2.2%) | 1.25 (1.8%) | 1.47 (0.7%) | 1.37 (0.6%) | 1.62 (0.4%) | 5.59 (3.4%) | 47.41 (18.4%) | 12.69 (16.0%) |
| Dense FP8 `quantized_matmul/util.py:92` (emulated) | 13.11 (12.4%) | **13.11 (19.0%)** | 32.80 (16.4%) | **32.87 (13.8%)** | 32.86 (8.3%) | **17.04 (10.4%)** | 32.80 (12.7%) | 13.11 (16.5%) |
| CSA2 / SWA Attention (`csa2.py`, `paged_swa.py`) | 4.61 (4.4%) | 4.60 (6.7%) | 25.70 (12.9%) | 25.59 (10.7%) | 26.08 (6.6%) | 12.04 (7.4%) | 24.58 (9.6%) | 4.67 (5.9%) |
| Attn Proj / RoPE Pallas (`wo_a`, `qb/qa/comp_rope`) | 3.24 (3.1%) | 3.32 (4.8%) | 21.55 (10.8%) | 21.65 (9.1%) | 21.62 (5.5%) | 10.99 (6.7%) | 21.78 (8.5%) | 3.35 (4.2%) |
| mHC / Sinkhorn (`mhc.py` unfused + `delayed_*`) | 6.96 (6.6%) | **6.96 (10.1%)** | 7.25 (3.6%) | **6.77 (2.8%)** | 6.83 (1.7%) | **3.25 (2.0%)** | 7.26 (2.8%) | 6.96 (8.8%) |
| Indexer / Bucketed Top-K (`indexer_*.py`) | 0.57 (0.5%) | 1.03 (1.5%) | 7.68 (3.8%) | 7.49 (3.1%) | 7.61 (1.9%) | 0.08 (0.0%) | 0.12 (0.0%) | 0.15 (0.2%) |
| MoE Router / Dispatch / Combine Prep (`layer.py`) | 3.42 (3.2%) | 3.36 (4.9%) | 5.30 (2.7%) | 5.30 (2.2%) | 5.30 (1.3%) | 2.54 (1.5%) | 5.29 (2.1%) | 3.36 (4.2%) |
| Data Formatting / Layout Copies | 1.48 (1.4%) | 1.30 (1.9%) | 3.05 (1.5%) | 3.01 (1.3%) | 3.04 (0.8%) | 1.33 (0.8%) | 2.38 (0.9%) | 1.18 (1.5%) |
| BF16 LM Head & Router MM (`utils.py:91`) | 1.30 (1.2%) | 1.30 (1.9%) | 1.55 (0.8%) | 2.68 (1.1%) | 2.10 (0.5%) | 0.69 (0.4%) | 1.53 (0.6%) | 1.30 (1.6%) |
| Engram Device Ops (`engram`) | 0.08 (0.1%) | 0.08 (0.1%) | 0.23 (0.1%) | 0.23 (0.1%) | 0.23 (0.1%) | 0.23 (0.1%) | 0.23 (0.1%) | 0.08 (0.1%) |
| Other XLA Ops | 1.01 (1.0%) | 1.15 (1.7%) | 4.30 (2.2%) | 4.65 (2.0%) | 4.47 (1.1%) | 0.84 (0.5%) | 1.90 (0.7%) | 0.96 (1.2%) |
| **Subtotal: Active `XLA Ops` (`TPU:0`)** | **105.87** | **69.02** | **199.67** | **238.12** | **394.62** | **163.77** | **257.29** | **79.49** |
| Within-module `barrier-cores` (`XLA TraceMe`) | 0.28 | 1.00 | *(7,504.5 stall)* | **0.09** | 1.30 | **0.12** | 1.02 | 3.89 |
| Inter-step Streaming Host Idle Gap | 0.68 | 3.81 *(1 clean gap)* | — | **0.26** | **0.28** | **0.13** | **0.12** | — |
| **Total Clean TPU Step Span** | **107.21 ms** | **72.03 ms** | **~200 ms** *(active)* | **238.68 ms** | **397.51 ms** | **164.13 ms** | **258.76 ms** | **83.96 ms** |

### 4.4 Crucial `decode_c256` Discovery: `512`-Token Bucket Padding Waste (`~85–92 ms/step`)

Breaking `decode_c256` steady-state pure decode (`Steps 15–26`, `n=12`, `16 seqs/chip x 6 DSpark toks = 96` real tokens/chip, `238.12 ms` `XLA Ops`) by module group exposes the single fastest remaining decode optimization:

- **`Enc512_20L` (`108.40 ms`):** FP4 MoE `40.48 ms` + EP dispatch AG `19.41 ms` + Dense FP8 `16.48 ms` + CSA2/SWA `12.26 ms` + AttnProj/RoPE `10.71 ms` + mHC `3.25 ms` + router/combine `2.54 ms` + other `3.27 ms`.
- **`Dec512_20L` (`117.13 ms`):** FP4 MoE `41.61 ms` + EP dispatch AG `19.43 ms` + Dense FP8 `14.96 ms` + CSA2/SWA `13.00 ms` + AttnProj/RoPE `10.56 ms` + Indexer `7.36 ms` + mHC `3.14 ms` + router/combine `2.52 ms` + other `4.55 ms`.
- **`DSpark80_3L` (`8.68 ms`):** 3L FP4 MoE `5.12 ms` + Dense FP8 `0.88 ms` + BF16 LM Head/router `0.74 ms` + EP AG `0.47 ms` + mHC/Attn `1.47 ms`.
- **`LM_and_Aux` (`3.92 ms`):** BF16 512-tok LM Head `1.62 ms` + index_copy/sampler/other `2.30 ms`.

**Why this matters:** `Enc512` and `Dec512` MoE are now 100% symmetric (`40.48` vs `41.61 ms`) thanks to `pred[512]` skipping all 416 padded rows/chip. **However, because `--compile-sizes [64, 512]` lacks `128` and `256`**, `96` real tokens/chip pads **5.33x into `512`**, forcing every non-MoE op (`EP dispatch AG 39.31 ms`, `Dense FP8 32.87 ms`, `CSA2/SWA 25.60 ms`, `AttnProj/RoPE 21.65 ms`, `Indexer 7.49 ms`, `router/data_fmt 8.31 ms` = **`135.2 ms` total!**) to process **81.25% padded zeros**. Adding `128` (and `256`) to `--compile-sizes [64, 128, 256, 512]` cuts `EP dispatch AG` `4x` (`39.3 -> ~9.8 ms`), `CSA2/SWA` `~3x` (`25.6 -> ~8 ms`), `AttnProj/RoPE` `~3.2x` (`21.6 -> ~6.5 ms`), `Dense FP8` `~2x` (`32.9 -> ~16–17 ms`), and `Indexer/router` `~2x` (`15.8 -> ~7.5 ms`), reclaiming **`~85–92 ms/step` (`-36% to -39%` wall: `238.7 -> ~147–153 ms`, `+56% to +62%` `c=256` throughput!)** with zero kernel rewrites.

### 4.5 Exact 32K Indexer Latency Reconstructed from `prefill_32k` `ep_sync_all_gather`

Because `rank0` ran `execute_dummy_batch` during `prefill_32k` (`c=8` on `DP=16`), `rank0` skipped its local 32K indexer (`0.08–0.15 ms`) and waited inside `all-gather` (`layer.py:1283`) at the exact 8 `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`, giving a clean measurement of the 8 active 32K-context ranks' indexer cost:
- **Pure 20L CED (`Steps 3–63`, `512` prompt toks/chunk):** `L2 = 1.74 ms`, `L8 = 1.69 ms`, `L14 = 1.56 ms` (**`4.99 ms/chunk`** total across 3 encoder indexers; all other 17 layers `28–30 us` each).
- **Mixed 32K `512`-tok (`Steps 64–65`):** `L2/L8/L14 = 3.68 / 3.63 / 3.63 ms` (`10.94 ms` Enc) + `L20 = 10.35 ms` + `L24/28/32/36 = 6.21–6.23 ms x 4` (`24.86 ms`) = **`46.15 ms/step`** (`18.4%` of mixed step!).
- **32K `64`-tok Decode (`Step 67`, `83.96 ms` wall):** `L2/L8/L14 = 0.91–0.93 ms x 3` (`2.76 ms` Enc) + `L20 = 2.37 ms` + `L24/28/32/36 = 1.64 ms x 4` (`6.55 ms`) = **`11.68 ms/step`** (`14.7%` of 32K decode, explaining the entire `+11.9 ms` step jump from `72.0 ms` @ 512 ctx to `84.0 ms` @ 32K ctx!).

---

## 5. Verification 3: Exact Prefill Bottleneck at `mnbt=512` vs Expected Headroom at `mnbt=1024 / 2048`

### 5.1 Measured 4-Point Scaling Law of the 20-Layer Causal Encoder (`Enc512`)

Across our 3 traces we directly measured the **exact same 3 `Enc512` compiled modules** (`L0` + `L1–13` + `L14–19`) at **four distinct real EP-token loads (`T_ep`)** from ~10% to 100% fill:

| `Enc512` 20L Subsystem (`TPU:0` `XLA Ops`) | `c16` Step 3 (~512–1,024 EP toks, ~10% fill) | `c256` Pure Decode (`~1,536` EP toks, 19% fill) | `prefill_32k` `c=8` (`4,096` EP toks, 50% fill) | `c256` Ramp Sat-16 (`8,192` EP toks, 100% fill) | Scaling Behavior |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Main 20L FP4 MoE (`fused_ep_moe_g24`)** | 34.00 ms | 40.48 ms | 89.81 ms | **171.77 ms** | Tile floor <=1.5K; **linear `20.01 us/EP-tok`** (`4K -> 8K`: `1.91x`!) |
| EP Dispatch `all_gather` (`layer.py:1254`) | 19.45 ms | 19.41 ms | 19.34 ms | **19.41 ms** | **Strictly linear in bucket size `T`** (`81.0 GB/s` ICI, 0% savings @ sat) |
| Emulated Dense FP8 (`quantized_matmul`) | 16.49 ms | 16.48 ms | 16.48 ms | **16.49 ms** | Fixed `16.48 ms` @ `T=512` (`89–182 GB/s/core`; sub-linear w/ larger `T`) |
| CSA2 / SWA Attention (`csa2`, `paged_swa`) | 12.24 ms | 12.26 ms | 11.96 ms | **12.49 ms** | Fixed `12.0–12.5 ms` @ `T=512` (sub-linear weight/launch amortization) |
| Attn Proj / RoPE Pallas (`wo_a`, `qb/qa/comp`) | 10.69 ms | 10.71 ms | 10.90 ms | **10.71 ms** | Fixed `10.7–10.9 ms` @ `T=512` (sub-linear weight amortization) |
| mHC / Sinkhorn (`3,848` unfused ops) | 3.25 ms | 3.25 ms | 3.25 ms | **3.24 ms** | Fixed `3.25 ms` @ `T=512` (launch-overhead heavy -> amortizes well) |
| MoE Router / Dispatch / Combine Prep | 2.54 ms | 2.54 ms | 2.54 ms | **2.54 ms** | Fixed `2.54 ms` @ `T=512` (partial amortization) |
| Data Formatting + Engram + RouterMM + Other | 2.50 ms | 2.48 ms | 2.47 ms | **2.50 ms** | Fixed `~2.48 ms` @ `T=512` |
| Indexer (32K L2/8/14) + EP Sync (`layer.py:1283`) | 1.14 ms | 0.79 ms | 5.67 ms *(32K idx)* | 1.15 ms *(512 ctx)* | Scales w/ context + chunk count |
| **Total `Enc512` 20L Active `XLA Ops`** | **102.30 ms** | **108.40 ms** | **162.41 ms** | **240.30 ms** | **Non-MoE fixed = `67.5 ms` (`+5.5 ms` 32K idx)** |

### 5.2 Root Cause of the `mnbt=512` Prefill Bottleneck (Measured Physics)

1. **At Full Saturation (`c >= 16`, `T_ep = 8,192` real tokens = `128` toks/expert avg):** `Enc512` takes **`240.3 ms/chunk`** (`~245 ms` at 32K ctx incl. 32K indexer -> `~15.7 s` pure prefill for 32K, matching benchmark `isl32k_osl256_c16` `21.2 s` TTFT incl. decode interleaving). Of that `240.3 ms`:
   - **`71.5%` (`171.77 ms` = `8,589 us/L`) is `fused_ep_moe_v2_fp4w`** — **`18.1x` slower than TPU v5p's 459 TFLOP/s MXU Speed-of-Light** (`607.04 ms / 64 chunks = 9.485 ms/chunk` = `474 us/L` in `deepseek_v41_flash_v5p_roofline.md`). Achieved effective MXU throughput is only **`~25.3 TFLOP/s` (`5.5%` of peak)**, because TPU v5p has **no native FP4 MXU hardware** and executes FP4→BF16 unpack + `32x32` `ue8m0` scale dequantization on v5p's **14 TFLOP/s FP32-only VPU**, compounded by `+11.1%` FFN dimension padding (`2304->2560`, `4608->5120`).
   - **`8.1%` (`19.42 ms`) is synchronous BF16 EP dispatch `all_gather`** (`81.0 GB/s` = `81%` of `100 GB/s` link peak on the `2x2x4` non-wraparound mesh) — strictly linear in token count.
   - **`20.4%` (`49.1 ms`, plus `~5 ms` 32K indexer) is non-MoE / non-AG compute** (`16.49 ms` emulated Dense FP8 @ `89–182 GB/s/core`, `12.49 ms` CSA2/SWA, `10.71 ms` AttnProj/RoPE, `3.24 ms` mHC, `2.54 ms` router/combine, `3.6 ms` other).
2. **At Low Concurrency (`c=1`, `T_ep = 512` = `8` toks/expert avg):** The bottleneck flips completely! `pred[512]` cuts 20L MoE down to `~25 ms/chunk`, so **`~74%` (`~73 ms/chunk`) of `isl32k_osl256_c1` (`98.8 ms/chunk x 64 = 6.32 s`) is fixed non-MoE per-512-tok-chunk work** (plus `16x` under-filled `c=128` Pallas tiles inside MoE).

### 5.3 Expected Headroom at `mnbt=1024` and `mnbt=2048` (Inferred from 4-Point Measured Law)

Using the measured linear MoE slope (`20.01 us / EP-tok` above tile saturation, `~7.9 ms` 20L floor), measured linear ICI AG (`19.4 ms` @ `512` -> `38.8 ms` @ `1024` -> `77.6 ms` @ `2048`), and HBM-weight-read amortization on Dense FP8 / AttnProj / CSA2 / mHC / Indexer:

| Concurrency Regime (`DP=16/EP=16`, 32K Prompt) | Measured `mnbt=512` (64 chunks) | **Projected `mnbt=1024`** (32 chunks) | **Projected `mnbt=2048`** (16 chunks) | Why / Limiting Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **`c=1`** (`1/16` ranks active; `8 -> 16 -> 32` toks/expert) | **`6.32 s`** *(bench)* (`~99 ms/chunk`: `25` MoE + `73` non-MoE) | **`~3.9–4.3 s`** (**`1.47x–1.62x` faster**) (`~125–135 ms/chunk`) | **`~3.7–4.1 s`** (**`1.54x–1.71x` faster**) (`~230–255 ms/chunk`) | Big win! Halves/quarters fixed non-MoE launches & fills `c=128` MoE tiles (`8 -> 32` toks/expert). Diminishing returns past `1024` as 4x larger BF16 EP AG (`77.6 ms/chunk` = `1.24 s` over 16 chunks) stays linear. |
| **`c=8`** (`8/16` ranks active; `64 -> 128 -> 256` toks/expert) | **`10.50 s`** *(XProf `64 x 164.1 ms`)* (`89.8` MoE + `74.3` non-MoE) | **`~9.2–9.6 s`** (**`1.09x–1.14x` faster**) (`~288–300 ms/chunk`: `172` MoE + `39` AG + `~80` other) | **`~8.5–9.0 s`** (**`1.17x–1.24x` faster**) (`~530–560 ms/chunk`: `~336` MoE + `78` AG + `~130` other) | **Modest win — NOT `2x`!** `T_ep = 4,096 -> 8,192` is ALREADY measured to scale MoE `1.91x` (`89.8 -> 171.8 ms`). Savings come almost entirely from amortizing `~55 ms` non-MoE/non-AG ops. |
| **`c >= 16` Saturated** (`16/16` ranks; `128 -> 256 -> 512` toks/expert) | **`~15.7 s` pure / `21.2 s` bench** (`245 ms/chunk`: `172` MoE + `19.4` AG + `54` other) | **`~14.2–14.7 s` pure** (**`+7%–11%` prefill tok/s**) | **`~13.5–14.2 s` pure** (**`+10%–16%` prefill tok/s**) | **Saturated prefill is NOT `mnbt`-limited!** `79.6%` (`171.8` MoE + `19.4` AG) scales linearly with tokens (`128 -> 256 -> 512` toks/expert = `1 -> 2 -> 4` `c=128` tiles). |

**HBM Headroom & Compile-Bucket Guardrail for `mnbt=1024 / 2048`:**
- **HBM capacity:** Peak HBM is `69.90 / 95.73 GiB` (**`25.82 GiB` free**). Raising `mnbt` expands `fused_ep_moe` output buffer `bf16[49664,40,128]` (`509 MiB` @ `512`) to `~1.0 GiB` (@ `1024`) and `~2.0 GiB` (@ `2048`) — both fit comfortably in `25.8 GiB` free HBM (leaving `~23–24 GiB` for KV cache), though `mnbt=2048` requires verifying Pallas index buffer sizing (`s32[49920]` -> `~200K`) and longer chunk latency (`~550 ms` ITL stall on interleaved decode requests!).
- **Recommendation:** **`mnbt=1024` paired with `--compile-sizes [64, 128, 256, 512, 1024]`** is the sweet spot: it captures `~90%` of the `c=1` TTFT speedup (`6.32 s -> ~4.0 s`), gives `+8%–14%` prefill throughput at `c=8..16`, keeps prefill-interleaved decode pause under `~300 ms` (vs `~550 ms` at `2048`), AND adding `128`/`256` simultaneously unlocks **`+56%–62%` `decode_c256` throughput**! Beyond `mnbt=1024`, large saturated prefill speedups (`2x–4x`) require attacking the **`171.8 ms` FP4 MoE VPU bottleneck** (coarse K-block or INT8 W8A8 requantization), **FP8 EP dispatch AG** (`-9.7 ms/512-tok`), and **W8A16/INT8 Dense FP8** (`-12 ms/512-tok`).

---

## 6. Top-30 HLO Ops & Complete Pallas/Mosaic Custom-Call Inventory (Verbatim HLO `call_shapes`)

*(All `/dev/shm/src/` prefixes abbreviated in tables below; full in-pod paths are preserved verbatim in `profiling_result.json`. Because these are offline traces with no live server, `source_file` host copies were not introspected and are omitted.)*

### 6.1 Complete Pallas / Mosaic Custom-Call Inventory (`37` `tpu_custom_call` Families, Verbatim `{layout}`)

| Custom-Call Family (`@bucket`) | In-Pod Source (`source`) | Fusion / Fused With | Verbatim HLO `call_shapes` (`operands -> outputs`) |
| :--- | :--- | :--- | :--- |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2@512` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | `null` / `[]` | `in`: s32[24,16]{1,0:T(8,128)S(1)}, s32[24,16]{1,0:T(8,128)S(1)}, s32[24,16]{1,0:T(8,128)S(1)}, s32[24,16]{1,0:T(8,128)S(1)}, s32[24,16]{1,0:T(8,128)S(1)}, s32[24]{0:T(128)S(1)}, s32[24]{0:T(128)S(1)}, s32[24]{0:T(128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[1,1]{1,0:T(1,128)}, s32[49920]{0:T(1024)S(1)}, bf16[8192,40,128]{2,1,0:T(8,128)(2,1)}, f4e2m1fn[24,5120,5120]{2,1,0:T(64,128)(8,1)E(4)}, f4e2m1fn[24,2560,5120]{2,1,0:T(64,128)(8,1)E(4)}, f32[24,10,5120]{2,1,0:T(8,128)}, f32[24,5,5120]{2,1,0:T(8,128)} -> `out`: bf16[3456,40,128]{2,1,0:T(8,128)(2,1)}, f32[797,128]{1,0:T(8,128)}, bf16[49664,40,128]{2,1,0:T(8,128)(2,1)}, f32[438,128]{1,0:T(8,128)} |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g8_c128_nb2@dspark80` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | `null` / `[]` | `in`: s32[8,16]{1,0:T(8,128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[8]{0:T(128)S(1)}, s32[8]{0:T(128)S(1)}, s32[8]{0:T(128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[1,1]{1,0:T(1,128)}, s32[4352]{0:T(1024)S(1)}, bf16[1280,40,128]{2,1,0:T(8,128)(2,1)}, f4e2m1fn[8,5120,5120]{2,1,0:T(64,128)(8,1)E(4)}, f4e2m1fn[8,2560,5120]{2,1,0:T(64,128)(8,1)E(4)}, f32[8,10,5120]{2,1,0:T(8,128)}, f32[8,5,5120]{2,1,0:T(8,128)} -> `out`: bf16[368,40,128]{2,1,0:T(8,128)(2,1)}, f32[260,128]{1,0:T(8,128)}, bf16[4096,40,128]{2,1,0:T(8,128)(2,1)}, f32[50,128]{1,0:T(8,128)} |
| `csa2@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093:11` | `null` / `[]` | `in`: s32[65]{0:T(128)S(1)}, s32[512]{0:T(512)S(1)}, s32[512]{0:T(512)S(1)}, s32[13,64]{1,0:T(8,128)S(1)}, s32[128]{0:T(128)S(1)}, bf16[512,64,512]{2,1,0:T(8,128)(2,1)}, s32[512,512,128]{2,1,0:T(8,128)}, f32[512,1,512]{2,1,0:T(1,128)S(1)}, s32[261120,128,128]{2,1,0:T(8,128)}, s32[261120,128,128]{2,1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)S(1)}, f32[512,2,128]{2,1,0:T(2,128)S(1)} -> `out`: bf16[512,64,512]{2,1,0:T(8,128)(2,1)} |
| `wo_a_projection@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/o_projection.py:444:11` | `null` / `[]` | `in`: bf16[512,64,512]{2,1,0:T(8,128)(2,1)}, f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}, f32[1,8192]{1,0:T(1,128)S(1)} -> `out`: bf16[512,8192]{1,0:T(8,128)(2,1)} |
| `qb_rope_t512_h16_s8@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411:11` | `null` / `[]` | `in`: bf16[512,1280]{1,0:T(8,128)(2,1)S(1)}, f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}, f32[32768]{0:T(1024)S(1)}, f32[512,64]{1,0:T(8,128)S(1)} -> `out`: bf16[512,64,512]{2,1,0:T(8,128)(2,1)} |
| `qa_rope_t256@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266:14` | `null` / `[]` | `in`: bf16[512,5120]{1,0:T(8,128)(2,1)S(1)}, f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)S(1)}, f32[1792]{0:T(1024)S(1)}, bf16[1280]{0:T(1024)(128)(2,1)S(1)}, bf16[512]{0:T(512)(128)(2,1)S(1)}, f32[512,64]{1,0:T(8,128)S(1)} -> `out`: bf16[512,1280]{1,0:T(8,128)(2,1)}, bf16[512,512]{1,0:T(8,128)(2,1)} |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g8_c128_nb2@dspark40` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | `null` / `[]` | `in`: s32[8,16]{1,0:T(8,128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[8]{0:T(128)S(1)}, s32[8]{0:T(128)S(1)}, s32[8]{0:T(128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[1,1]{1,0:T(1,128)}, s32[2432]{0:T(1024)S(1)}, bf16[640,40,128]{2,1,0:T(8,128)(2,1)}, f4e2m1fn[8,5120,5120]{2,1,0:T(64,128)(8,1)E(4)}, f4e2m1fn[8,2560,5120]{2,1,0:T(64,128)(8,1)E(4)}, f32[8,10,5120]{2,1,0:T(8,128)}, f32[8,5,5120]{2,1,0:T(8,128)} -> `out`: bf16[248,40,128]{2,1,0:T(8,128)(2,1)}, f32[259,128]{1,0:T(8,128)}, bf16[2176,40,128]{2,1,0:T(8,128)(2,1)}, f32[35,128]{1,0:T(8,128)} |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2@64` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | `null` / `[]` | `in`: s32[24,16]{1,0:T(8,128)S(1)}, s32[24,16]{1,0:T(8,128)S(1)}, s32[24,16]{1,0:T(8,128)S(1)}, s32[24,16]{1,0:T(8,128)S(1)}, s32[24,16]{1,0:T(8,128)S(1)}, s32[24]{0:T(128)S(1)}, s32[24]{0:T(128)S(1)}, s32[24]{0:T(128)S(1)}, s32[8,16]{1,0:T(8,128)S(1)}, s32[1,1]{1,0:T(1,128)}, s32[6912]{0:T(1024)S(1)}, bf16[1024,40,128]{2,1,0:T(8,128)(2,1)}, f4e2m1fn[24,5120,5120]{2,1,0:T(64,128)(8,1)E(4)}, f4e2m1fn[24,2560,5120]{2,1,0:T(64,128)(8,1)E(4)}, f32[24,10,5120]{2,1,0:T(8,128)}, f32[24,5,5120]{2,1,0:T(8,128)} -> `out`: bf16[768,40,128]{2,1,0:T(8,128)(2,1)}, f32[776,128]{1,0:T(8,128)}, bf16[6656,40,128]{2,1,0:T(8,128)(2,1)}, f32[102,128]{1,0:T(8,128)} |
| `compress_rope_ratio2_t256_c256@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512:14` | `null` / `[]` | `in`: s32[1024]{0:T(1024)}, s32[3]{0:T(128)S(1)}, s32[1024]{0:T(1024)}, s32[3]{0:T(128)S(1)}, bf16[512,5120]{1,0:T(8,128)(2,1)}, bf16[5120,1024]{1,0:T(8,128)(2,1)S(1)}, bf16[512]{0:T(512)(128)(2,1)S(1)}, s32[512,1]{1,0:T(8,128)S(1)}, s32[512,1]{1,0:T(8,128)S(1)}, f32[512,64]{1,0:T(8,128)S(1)}, s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} -> `out`: bf16[512,512]{1,0:T(8,128)(2,1)}, s32[512,128]{1,0:T(8,128)}, f32[512,1]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} |
| `write_packed_fp8_pages@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/cache.py:383:11` | `null` / `[]` | `in`: s32[513]{0:T(1024)}, s32[512]{0:T(512)}, s32[33,512]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} -> `out`: s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} |
| `rope_quant@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491:11` | `null` / `[]` | `in`: s32[512]{0:T(512)S(1)}, bf16[512,32,128]{2,1,0:T(8,128)(2,1)}, f32[131072,64]{1,0:T(8,128)} -> `out`: f8e4m3fn[512,32,128]{2,1,0:T(8,128)(4,1)}, f32[512,32]{1,0:T(8,128)} |
| `tpu_custom_call@512` | `vllm_torchtpu/kernels/deepseek_v4/mhc/post_kernel.py:103:10` | `null` / `[]` | `in`: bf16[512,5120]{1,0:T(8,128)(2,1)}, bf16[512,20480]{1,0:T(8,128)(2,1)}, f32[512,4]{1,0:T(8,128)}, f32[512,16]{1,0:T(8,128)} -> `out`: bf16[512,20480]{1,0:T(8,128)(2,1)} |
| `qa_rope_t256_kv@mod_7833` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266:14` | `null` / `[]` | `in`: bf16[512,5120]{1,0:T(8,128)(2,1)S(1)}, f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)S(1)}, f32[512]{0:T(512)}, bf16[512]{0:T(512)(128)(2,1)S(1)}, f32[512,64]{1,0:T(8,128)S(1)} -> `out`: bf16[512,512]{1,0:T(8,128)(2,1)} |
| `moe_v2_combine_t512_k6_b64@512` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:3008:15` | `null` / `[]` | `in`: s32[3072]{0:T(1024)S(1)}, f32[3072]{0:T(1024)S(1)}, bf16[3456,40,128]{2,1,0:T(8,128)(2,1)} -> `out`: bf16[512,5120]{1,0:T(8,128)(2,1)} |
| `rope@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491:11` | `null` / `[]` | `in`: s32[512]{0:T(512)S(1)}, bf16[512,128]{1,0:T(8,128)(2,1)}, f32[131072,64]{1,0:T(8,128)} -> `out`: bf16[512,128]{1,0:T(8,128)(2,1)} |
| `gather_page_ids@512` | `vllm_torchtpu/kernels/deepseek_v4/core_attention/sparse_mla.py:115:10` | `null` / `[]` | `in`: s32[512,512]{1,0:T(8,128)S(1)}, s32[512,512]{1,0:T(8,128)S(1)} -> `out`: s32[512,512]{1,0:T(8,128)} |
| `compress_rope_ratio1_t256_c256@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512:14` | `null` / `[]` | `in`: bf16[512,5120]{1,0:T(8,128)(2,1)S(1)}, bf16[5120,512]{1,0:T(8,128)(2,1)S(1)}, bf16[512]{0:T(512)(128)(2,1)S(1)}, s32[512,1]{1,0:T(8,128)}, s32[512,1]{1,0:T(8,128)}, f32[512,64]{1,0:T(8,128)S(1)} -> `out`: bf16[512,512]{1,0:T(8,128)(2,1)}, s32[512,128]{1,0:T(8,128)}, f32[512,1]{1,0:T(8,128)} |
| `wo_a_projection@dspark80` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/o_projection.py:444:11` | `null` / `[]` | `in`: bf16[80,64,512]{2,1,0:T(8,128)(2,1)}, f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}, f32[1,8192]{1,0:T(1,128)S(1)} -> `out`: bf16[80,8192]{1,0:T(8,128)(2,1)} |
| `qb_rope_t96_h16_s8@dspark80` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411:11` | `null` / `[]` | `in`: bf16[96,1280]{1,0:T(8,128)(2,1)}, f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}, f32[32768]{0:T(1024)S(1)}, f32[96,64]{1,0:T(8,128)S(1)} -> `out`: bf16[80,64,512]{2,1,0:T(8,128)(2,1)} |
| `csa2@dspark80` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093:11` | `null` / `[]` | `in`: s32[17]{0:T(128)S(1)}, s32[80]{0:T(128)S(1)}, s32[80]{0:T(128)}, s32[7,16]{1,0:T(8,128)S(1)}, s32[32]{0:T(128)}, bf16[80,64,512]{2,1,0:T(8,128)(2,1)}, s32[261120,128,128]{2,1,0:T(8,128)}, s32[261120,128,128]{2,1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)S(1)}, f32[80,2,128]{2,1,0:T(2,128)S(1)} -> `out`: bf16[80,64,512]{2,1,0:T(8,128)(2,1)} |
| `qa_rope_t256_kv@mod_1248` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266:14` | `null` / `[]` | `in`: bf16[512,5120]{1,0:T(8,128)(2,1)}, f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)S(1)}, f32[512]{0:T(512)}, bf16[512]{0:T(512)(128)(2,1)S(1)}, f32[512,64]{1,0:T(8,128)S(1)} -> `out`: bf16[512,512]{1,0:T(8,128)(2,1)} |
| `tile_scatter@mod_3980` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/tile_scatter.py:148:15` | `null` / `[]` | `in`: s32[512]{0:T(512)S(1)}, s32[512]{0:T(512)S(1)}, s32[4177920]{0:T(1024)} -> `out`: s32[4177920]{0:T(1024)} |
| `shard_map@512` | `vllm_torchtpu/kernels/fused_moe/v2/router_ops.py:103:11` | `null` / `[]` | `in`: f32[512,384]{1,0:T(8,128)}, f32[512,384]{1,0:T(8,128)} -> `out`: f32[512,6]{1,0:T(8,128)}, s32[512,6]{1,0:T(8,128)} |
| `qa_rope_t80@dspark80` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266:14` | `null` / `[]` | `in`: bf16[80,5120]{1,0:T(8,128)(2,1)S(1)}, f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)S(1)}, f32[1792]{0:T(1024)S(1)}, bf16[1280]{0:T(1024)(128)(2,1)S(1)}, bf16[512]{0:T(512)(128)(2,1)S(1)}, f32[80,64]{1,0:T(8,128)S(1)} -> `out`: bf16[80,1280]{1,0:T(8,128)(2,1)}, bf16[80,512]{1,0:T(8,128)(2,1)} |
| `csa2@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093:11` | `null` / `[]` | `in`: s32[65]{0:T(128)S(1)}, s32[64]{0:T(128)S(1)}, s32[64]{0:T(128)S(1)}, s32[6,64]{1,0:T(8,128)S(1)}, s32[128]{0:T(128)S(1)}, bf16[64,64,512]{2,1,0:T(8,128)(2,1)}, s32[64,512,128]{2,1,0:T(8,128)}, f32[64,1,512]{2,1,0:T(1,128)S(1)}, s32[261120,128,128]{2,1,0:T(8,128)}, s32[261120,128,128]{2,1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)S(1)}, f32[64,2,128]{2,1,0:T(2,128)S(1)} -> `out`: bf16[64,64,512]{2,1,0:T(8,128)(2,1)} |
| `tpu_custom_call@dspark80` | `vllm_torchtpu/kernels/deepseek_v4/mhc/post_kernel.py:103:10` | `null` / `[]` | `in`: bf16[128,5120]{1,0:T(8,128)(2,1)S(1)}, bf16[128,20480]{1,0:T(8,128)(2,1)}, f32[128,4]{1,0:T(8,128)S(1)}, f32[128,16]{1,0:T(8,128)S(1)} -> `out`: bf16[128,20480]{1,0:T(8,128)(2,1)} |
| `indexer_sorted_fp8_prepare@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/prepare.py:96:11` | `null` / `[]` | `in`: bf16[512,128]{1,0:T(8,128)(2,1)}, s32[512]{0:T(512)S(1)}, s32[512]{0:T(512)}, f32[512]{0:T(512)S(1)} -> `out`: s32[512]{0:T(512)}, s32[33,512]{1,0:T(8,128)} |
| `qb_rope_t64_h16_s8@dspark40` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411:11` | `null` / `[]` | `in`: bf16[64,1280]{1,0:T(8,128)(2,1)}, f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}, f32[32768]{0:T(1024)S(1)}, f32[64,64]{1,0:T(8,128)} -> `out`: bf16[40,64,512]{2,1,0:T(8,128)(2,1)} |
| `qb_rope_t64_h16_s8@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411:11` | `null` / `[]` | `in`: bf16[64,1280]{1,0:T(8,128)(2,1)S(1)}, f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}, f32[32768]{0:T(1024)S(1)}, f32[64,64]{1,0:T(8,128)S(1)} -> `out`: bf16[64,64,512]{2,1,0:T(8,128)(2,1)} |
| `wo_a_projection@dspark40` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/o_projection.py:444:11` | `null` / `[]` | `in`: bf16[40,64,512]{2,1,0:T(8,128)(2,1)}, f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}, f32[1,8192]{1,0:T(1,128)S(1)} -> `out`: bf16[40,8192]{1,0:T(8,128)(2,1)} |
| `shard_map@dspark80` | `vllm_torchtpu/kernels/fused_moe/v2/router_ops.py:103:11` | `null` / `[]` | `in`: f32[80,128]{1,0:T(8,128)}, f32[80,128]{1,0:T(8,128)} -> `out`: f32[80,3]{1,0:T(8,128)}, s32[80,3]{1,0:T(8,128)} |
| `wo_a_projection@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/o_projection.py:444:11` | `null` / `[]` | `in`: bf16[64,64,512]{2,1,0:T(8,128)(2,1)}, f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}, f32[1,8192]{1,0:T(1,128)S(1)} -> `out`: bf16[64,8192]{1,0:T(8,128)(2,1)} |
| `extract_packed_suffix@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/packed_suffix.py:34:10` | `null` / `[]` | `in`: s32[1,24576]{1,0:T(1,128)} -> `out`: s32[1,24576]{1,0:T(1,128)} |
| `csa2@dspark40` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093:11` | `null` / `[]` | `in`: s32[9]{0:T(128)S(1)}, s32[40]{0:T(128)S(1)}, s32[40]{0:T(128)}, s32[6,8]{1,0:T(8,128)S(1)}, s32[16]{0:T(128)}, bf16[40,64,512]{2,1,0:T(8,128)(2,1)}, s32[261120,128,128]{2,1,0:T(8,128)}, s32[261120,128,128]{2,1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)S(1)}, f32[40,2,128]{2,1,0:T(2,128)S(1)} -> `out`: bf16[40,64,512]{2,1,0:T(8,128)(2,1)} |
| `qa_rope_t48@dspark40` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266:14` | `null` / `[]` | `in`: bf16[48,5120]{1,0:T(8,128)(2,1)}, f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)S(1)}, f32[1792]{0:T(1024)S(1)}, bf16[1280]{0:T(1024)(128)(2,1)S(1)}, bf16[512]{0:T(512)(128)(2,1)S(1)}, f32[48,64]{1,0:T(8,128)} -> `out`: bf16[48,1280]{1,0:T(8,128)(2,1)}, bf16[48,512]{1,0:T(8,128)(2,1)} |
| `delayed_post_pre_flat_jax@64` | `vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:501:11` | `null` / `[]` | `in`: bf16[64,5120]{1,0:T(8,128)(2,1)}, bf16[64,20480]{1,0:T(8,128)(2,1)S(1)}, f32[64,4]{1,0:T(8,128)S(1)}, f32[64,16]{1,0:T(8,128)S(1)}, bf16[20480,128]{1,0:T(8,128)(2,1)}, f32[64,4]{1,0:T(8,128)S(1)} -> `out`: bf16[64,20480]{1,0:T(8,128)(2,1)}, f32[64,24]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)}, bf16[64,5120]{1,0:T(8,128)(2,1)} |
| `compress_rope_ratio2_t64_c256@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512:14` | `null` / `[]` | `in`: s32[128]{0:T(128)}, s32[2]{0:T(128)S(1)}, s32[128]{0:T(128)}, s32[2]{0:T(128)S(1)}, bf16[64,5120]{1,0:T(8,128)(2,1)}, bf16[5120,1024]{1,0:T(8,128)(2,1)S(1)}, bf16[512]{0:T(512)(128)(2,1)S(1)}, s32[64,1]{1,0:T(8,128)S(1)}, s32[64,1]{1,0:T(8,128)}, f32[64,64]{1,0:T(8,128)S(1)}, s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} -> `out`: bf16[64,512]{1,0:T(8,128)(2,1)}, s32[64,128]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} |

### 6.2 Representative Top Fused Ops (`quantized_matmul` Emulated Dense FP8 & BF16 LM Head)

| Trace Name | HLO Op | `source` | Per-Call (`us`) | Measured Core BW / Compute | `fusion` | `fused_with` |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| `fusion.1613.sub_x_ref` (`dec64_L20_39`) | `convolution fusion` | `vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `139.3` | **154.9 GB/s/core** (`11.2%` HBM) | `fused_computation.3016` | `broadcast, convert, convolution, multiply` |
| `convolution_multiply_fusion.3` (`enc512_L0`) | `convolution fusion` | `vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `392.7` | **118.9 GB/s/core** (`8.6%` HBM) | `fused_computation.134` | `broadcast, convolution, fusion, multiply` |
| `fusion` (`lm_head_64`, `bf16[64,5120]x[129280,5120]`) | `convolution fusion` | `vllm/model_executor/layers/utils.py:91` | `533.4` | **1,257.1 GB/s/core** (`90.9%` HBM) | `fused_computation.2` | `convolution, fusion` |
| `fusion` (`lm_head_512`, `bf16[512,5120]x[129280,5120]`) | `convolution fusion` | `vllm/model_executor/layers/utils.py:91` | `1,614.9` | **419.7 TFLOP/s** (`91.4%` MXU; `452.5 GB/s/core`) | `fused_computation.2` | `convolution, fusion` |
| `fusion.156` (`dspark_40` LM Head) | `convolution fusion` | `vllm/model_executor/layers/utils.py:91` | `526.5` | **1,267.5 GB/s/core** (`91.7%` HBM) | `fused_computation.351` | `convolution, fusion` |

### 6.3 Top-30 HLO Ops — `decode_c16` (`total_self_time_ms_all_records = 812.68 ms`, `top_level_records = 45,910`)

*(Note: `get_hlo_stats` `Self Time %` divides by 102,162 ms wall incl. IDLE; `% Active` divides by `total_self_time_ms_all_records = 812.68 ms` across 2 cores.)*

| Rank | Trace Name | HLO Op | `source` | Wall % (`get_hlo_stats`) | Active % | Per-Call (`us`) | Occ (2 cores) | Program ID | Fusion / Fused With |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.31` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.01% | 0.73% | 983.0 | 6 | `2966280578708480405` | `null` / `[]` |
| 2 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.11` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.01% | 0.68% | 926.8 | 6 | `15265355963445247022` | `null` / `[]` |
| 3 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.13` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.59% | 804.7 | 6 | `5970853827247803692` | `null` / `[]` |
| 4 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.17` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.57% | 2333.4 | 2 | `14536953945018942747` | `null` / `[]` |
| 5 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.23` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.57% | 769.9 | 6 | `2966280578708480405` | `null` / `[]` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.21` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.57% | 765.9 | 6 | `2966280578708480405` | `null` / `[]` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.25` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.56% | 763.7 | 6 | `2966280578708480405` | `null` / `[]` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.27` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.56% | 758.9 | 6 | `2966280578708480405` | `null` / `[]` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.20` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.55% | 739.6 | 6 | `2966280578708480405` | `null` / `[]` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.13` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.53% | 2160.6 | 2 | `14536953945018942747` | `null` / `[]` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.18` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.53% | 718.1 | 6 | `5970853827247803692` | `null` / `[]` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.29` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.53% | 716.2 | 6 | `2966280578708480405` | `null` / `[]` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.16` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.53% | 2144.4 | 2 | `14536953945018942747` | `null` / `[]` |
| 14 | `fusion.156` | `convolution fusion` | `vllm/model_executor/layers/utils.py:91:0` | 0.00% | 0.52% | 526.5 | 8 | `6876085359107200375` | see Sec 6.2 / `null` (not queried individually) |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.22` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.51% | 2059.6 | 2 | `14536953945018942747` | `null` / `[]` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.9` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.50% | 2050.3 | 2 | `9811025891140110166` | `null` / `[]` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.24` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.50% | 681.4 | 6 | `2966280578708480405` | `null` / `[]` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.35` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.50% | 680.6 | 6 | `2966280578708480405` | `null` / `[]` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.8` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.50% | 677.8 | 6 | `15265355963445247022` | `null` / `[]` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.37` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.50% | 677.0 | 6 | `2966280578708480405` | `null` / `[]` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.28` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.50% | 673.3 | 6 | `2966280578708480405` | `null` / `[]` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.24` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.50% | 672.4 | 6 | `5970853827247803692` | `null` / `[]` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.18` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.49% | 1974.0 | 2 | `14536953945018942747` | `null` / `[]` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.9` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.47% | 635.2 | 6 | `15265355963445247022` | `null` / `[]` |
| 25 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.15` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.46% | 628.2 | 6 | `5970853827247803692` | `null` / `[]` |
| 26 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.8` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.46% | 1878.2 | 2 | `9811025891140110166` | `null` / `[]` |
| 27 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.20` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.46% | 1872.7 | 2 | `14536953945018942747` | `null` / `[]` |
| 28 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.33` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.44% | 599.0 | 6 | `2966280578708480405` | `null` / `[]` |
| 29 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.16` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.44% | 590.8 | 6 | `5970853827247803692` | `null` / `[]` |
| 30 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.17` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.00% | 0.43% | 586.5 | 6 | `5970853827247803692` | `null` / `[]` |

### 6.4 Top-30 HLO Ops — `decode_c256` (`total_self_time_ms_all_records = 16457.34 ms`, `top_level_records = 24,028`)

*(Note: `get_hlo_stats` `Self Time %` divides by 26,865 ms wall incl. 4.7s pre-burst idle; `% Active` divides by `total_self_time_ms_all_records = 16,457.34 ms` across 2 cores.)*

| Rank | Trace Name | HLO Op | `source` | Wall % (`get_hlo_stats`) | Active % | Per-Call (`us`) | Occ (2 cores) | Program ID | Fusion / Fused With |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.16` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.32% | 2.15% | 7078.7 | 50 | `14536953945018942747` | `null` / `[]` |
| 2 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.9` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.31% | 2.14% | 6757.1 | 52 | `9811025891140110166` | `null` / `[]` |
| 3 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.8` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.30% | 2.12% | 6721.8 | 52 | `9811025891140110166` | `null` / `[]` |
| 4 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.17` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.27% | 2.08% | 6585.4 | 52 | `14536953945018942747` | `null` / `[]` |
| 5 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.22` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.27% | 2.07% | 6554.6 | 52 | `14536953945018942747` | `null` / `[]` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.23` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.22% | 2.00% | 6319.9 | 52 | `14536953945018942747` | `null` / `[]` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.20` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.16% | 1.90% | 6012.3 | 52 | `14536953945018942747` | `null` / `[]` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.18` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.12% | 1.83% | 5802.1 | 52 | `14536953945018942747` | `null` / `[]` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.1` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.09% | 1.78% | 5854.9 | 50 | `16690032290475176923` | `null` / `[]` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.19` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.04% | 1.70% | 5374.6 | 52 | `14536953945018942747` | `null` / `[]` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.6` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.98% | 1.60% | 5071.6 | 52 | `9811025891140110166` | `null` / `[]` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.24` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.92% | 1.50% | 4755.5 | 52 | `14536953945018942747` | `null` / `[]` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.14` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.90% | 1.47% | 4848.9 | 50 | `14536953945018942747` | `null` / `[]` |
| 14 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.13` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.90% | 1.47% | 4840.8 | 50 | `14536953945018942747` | `null` / `[]` |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.35` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.88% | 1.43% | 4534.8 | 52 | `16747960664826289559` | `null` / `[]` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.21` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.86% | 1.40% | 4430.3 | 52 | `14536953945018942747` | `null` / `[]` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.7` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.84% | 1.37% | 4321.8 | 52 | `9811025891140110166` | `null` / `[]` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.11` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.82% | 1.34% | 4225.4 | 52 | `9811025891140110166` | `null` / `[]` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.25` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.77% | 1.26% | 3993.9 | 52 | `14536953945018942747` | `null` / `[]` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.10` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.77% | 1.26% | 3985.2 | 52 | `9811025891140110166` | `null` / `[]` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.15` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.75% | 1.23% | 4035.7 | 50 | `14536953945018942747` | `null` / `[]` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.37` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.64% | 1.04% | 3298.2 | 52 | `16747960664826289559` | `null` / `[]` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.29` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.62% | 1.02% | 3221.8 | 52 | `16747960664826289559` | `null` / `[]` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.28` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.62% | 1.01% | 3205.2 | 52 | `16747960664826289559` | `null` / `[]` |
| 25 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.34` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.62% | 1.01% | 3183.8 | 52 | `16747960664826289559` | `null` / `[]` |
| 26 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.20` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.61% | 0.99% | 3148.3 | 52 | `16747960664826289559` | `null` / `[]` |
| 27 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.25` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.60% | 0.98% | 3094.7 | 52 | `16747960664826289559` | `null` / `[]` |
| 28 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.26` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.54% | 0.89% | 2815.6 | 52 | `16747960664826289559` | `null` / `[]` |
| 29 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.32` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.53% | 0.86% | 2731.2 | 52 | `16747960664826289559` | `null` / `[]` |
| 30 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.38` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.52% | 0.85% | 2687.3 | 52 | `16747960664826289559` | `null` / `[]` |

### 6.5 Top-30 HLO Ops — `prefill_32k` (`total_self_time_ms_all_records = 21917.54 ms`, `top_level_records = 44,423`)

*(Note: `get_hlo_stats` `Self Time %` divides by 239,086 ms wall incl. 90s post-prefill idle; `% Active` divides by `total_self_time_ms_all_records = 21,917.54 ms` across 2 cores.)*

| Rank | Trace Name | HLO Op | `source` | Wall % (`get_hlo_stats`) | Active % | Per-Call (`us`) | Occ (2 cores) | Program ID | Fusion / Fused With |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.17` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.41% | 4.42% | 7453.8 | 130 | `14536953945018942747` | `null` / `[]` |
| 2 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.9` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.32% | 3.47% | 5849.7 | 130 | `9811025891140110166` | `null` / `[]` |
| 3 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.8` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.31% | 3.41% | 5746.8 | 130 | `9811025891140110166` | `null` / `[]` |
| 4 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.18` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.29% | 3.18% | 5355.9 | 130 | `14536953945018942747` | `null` / `[]` |
| 5 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.22` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.29% | 3.14% | 5289.6 | 130 | `14536953945018942747` | `null` / `[]` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.20` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.29% | 3.12% | 5266.6 | 130 | `14536953945018942747` | `null` / `[]` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.1` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.27% | 2.99% | 5120.4 | 128 | `16690032290475176923` | `null` / `[]` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.6` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.26% | 2.79% | 4696.5 | 130 | `9811025891140110166` | `null` / `[]` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.14` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.23% | 2.56% | 4384.3 | 128 | `14536953945018942747` | `null` / `[]` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.13` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.23% | 2.46% | 4212.2 | 128 | `14536953945018942747` | `null` / `[]` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.16` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.21% | 2.32% | 3980.7 | 128 | `14536953945018942747` | `null` / `[]` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.23` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.21% | 2.32% | 3905.0 | 130 | `14536953945018942747` | `null` / `[]` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.7` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.21% | 2.31% | 3888.2 | 130 | `9811025891140110166` | `null` / `[]` |
| 14 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.19` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.21% | 2.28% | 3847.6 | 130 | `14536953945018942747` | `null` / `[]` |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.21` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.20% | 2.21% | 3728.8 | 130 | `14536953945018942747` | `null` / `[]` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.11` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.19% | 2.05% | 3455.4 | 130 | `9811025891140110166` | `null` / `[]` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.24` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.18% | 1.91% | 3227.5 | 130 | `14536953945018942747` | `null` / `[]` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.10` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.17% | 1.86% | 3139.0 | 130 | `9811025891140110166` | `null` / `[]` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.25` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.17% | 1.85% | 3118.3 | 130 | `14536953945018942747` | `null` / `[]` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.15` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.16% | 1.80% | 3077.9 | 128 | `14536953945018942747` | `null` / `[]` |
| 21 | `all-gather.1` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1283:19` | 0.10% | 1.04% | 1781.6 | 128 | `14536953945018942747` | `null` / `[]` |
| 22 | `all-gather.7` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1283:19` | 0.09% | 1.02% | 1716.3 | 130 | `14536953945018942747` | `null` / `[]` |
| 23 | `all-gather` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1283:19` | 0.09% | 0.94% | 1585.0 | 130 | `9811025891140110166` | `null` / `[]` |
| 24 | `all_gather.65.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.05% | 0.58% | 972.2 | 130 | `14536953945018942747` | `null` / `[]` |
| 25 | `all_gather.35.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.05% | 0.58% | 971.8 | 130 | `9811025891140110166` | `null` / `[]` |
| 26 | `all_gather.71.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.05% | 0.58% | 971.5 | 130 | `14536953945018942747` | `null` / `[]` |
| 27 | `all_gather.29.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.05% | 0.58% | 971.2 | 130 | `9811025891140110166` | `null` / `[]` |
| 28 | `all_gather.73.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.05% | 0.58% | 970.9 | 130 | `14536953945018942747` | `null` / `[]` |
| 29 | `all_gather.33.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.05% | 0.58% | 970.8 | 130 | `9811025891140110166` | `null` / `[]` |
| 30 | `all_gather.25.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.05% | 0.58% | 970.3 | 130 | `9811025891140110166` | `null` / `[]` |

---

## 7. Ranked Remaining Optimization Levers (Inferred Root Causes & Next Steps)

### 7.1 `decode_c16` (Ranked by Clean 64-tok Decode Active Step = `69.02 ms`, Wall = `72.03 ms`)

| Rank | Kind | Share (`%` Active) | % of Roofline | Target Op / Trace Name | Summary | Next Step |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | `kernel-block` | **36.16%** | 24.4% | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.31` | 40L FP4 MoE (`24.96 ms` = `12.05` Enc + `12.91` Dec, parity achieved) sits `4.1x` above v5p `6.09 ms` HBM SoL due to FP4 VPU unpack and `11.1%` K/N padding. Offline trace (`kernel.py:2394` not introspected). | Re-capture with `--xla_xprof_register_llo_debug_info=true`, remove `2304->2560`/`4608->5120` padding, and optimize FP4->BF16 VPU unpack / coarse K-block scales (`512` or INT8 W8A8). |
| 2 | `kernel-block` | **18.99%** | 11.2% | `fusion.1613.sub_x_ref` | Emulated XLA `f8e4m3fn x f8e4m3fn` dense linears (`quantized_matmul/util.py:92`) take `13.11 ms/step` at `154.9 GB/s/core` (`11.2%` peak HBM BW vs `90.9%` on BF16 LM Head). Offline trace (not introspected). | Replace XLA `f8e4m3fn` dense matmuls with W8A16 Pallas FP8 (VMEM dequant -> BF16 MXU) or native INT8 W8A8 (`918 TOP/s`) to reclaim `~9–10 ms/step` (`-14%` wall). |
| 3 | `kernel-block` | **10.08%** | N/A | `delayed_post_pre_flat_jax.46` | Unfused mHC/Sinkhorn (`common/mhc.py`) takes `6.96 ms/step` across `12,125` XLA ops (`~41x` above `0.17 ms` roofline). Offline trace (not introspected). | Fuse the 20-iteration Sinkhorn loop (`mhc.py:77–88`) into a single Pallas VMEM kernel (`~5.5–6.0 ms/step` saved, `-8%` wall). |
| 4 | `exposed-collective` | **7.87%** | 76.8% | — | `43x` synchronous EP dispatch `all_gather` ops (`layer.py:1254`, `bf16[1024,40,128]`, `76.8 GB/s` ICI) take `5.43 ms/step`, inflated by 64-tok bucket padding at `c=16` (~6 real toks/chip). | Add smaller decode compile buckets (`[8, 16, 32, 64]`), switch EP dispatch AG to FP8 (halves ICI bytes), and overlap with shared expert. |
| 5 | `kernel-block` | **6.67%** | N/A | `csa2.8.x_ref` | CSA2/SWA Attention takes `4.60 ms/step` (`25.70 ms` in 512-tok mixed). Offline trace (not introspected). | Profile `csa2` with LLO debug info and add intermediate compile buckets so low-concurrency mixed steps avoid 512-tok CSA2. |
| 6 | `kernel-block` | **4.81%** | N/A | `wo_a_projection.14` | Attention preprocessing & output projection Pallas kernels (`wo_a`, `qb_rope`, `qa_rope`, `compress_rope`) take `3.32 ms/step`. Offline trace (not introspected). | Capture LLO debug info and add `[16, 32]` decode buckets to trim padded-row work. |

### 7.2 `decode_c256` (Ranked by Steady-State Pure `c=256` Decode = `238.12 ms` Active / `238.68 ms` Wall)

| Rank | Kind | Share (`%` Active) | % of Roofline | Target Op / Trace Name | Summary | Next Step |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | `recompilation-padding` | **37.0%** *(~88 ms wasted across non-MoE ops)* | N/A | — | `--compile-sizes [64, 512]` lacks `128`/`256`, forcing `16 seqs/chip x 6 DSpark toks = 96` real tokens/chip to pad **5.33x into `512`**, wasting `~85–92 ms/step` across non-MoE ops (`39.3 ms` EP AG, `32.9 ms` Dense FP8, `25.6 ms` CSA2, `21.6 ms` AttnProj/RoPE, `7.5 ms` indexer). | **Immediate zero-kernel-change win:** Set `--compile-sizes [64, 128, 256, 512]` (or `[32, 64, 128, 256, 512, 1024]`) to drop `c=256` decode wall from `238.7 -> ~147–153 ms` (`+56%–62%` decode throughput!). |
| 2 | `kernel-block` | **34.47%** | 7.7% | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.16` | 40L FP4 MoE (`82.09 ms` = `40.48` Enc + `41.61` Dec, symmetric) sits `12.9x` above v5p `6.36 ms` `k=5` HBM SoL floor due to FP4 VPU dequantization and `c=128` tile overhead across ~1,536 real EP tokens. Offline trace (not introspected). | Re-capture with LLO debug info; optimize FP4->BF16 VPU unpack, test coarse K-block scales / INT8 W8A8, and remove `2304->2560` padding. |
| 3 | `exposed-collective` | **16.51%** | 81.0% | — | `43x` synchronous BF16 EP dispatch `all_gather` (`layer.py:1254`, `971 us/L` @ `81.0 GB/s` ICI) take `39.31 ms/step` (81.25% padded zeros). | Shrink `512 -> 128` bucket (`-29.5 ms`) and quantize EP dispatch `all_gather` from BF16 to FP8 (halves remaining ICI bytes). |
| 4 | `kernel-block` | **13.80%** | 9.9% | `convolution_multiply_fusion.3` | 40L emulated Dense FP8 (`quantized_matmul/util.py:92`) takes `32.87 ms/step` at `115–182 GB/s/core` (`8%–13%` peak HBM BW). Offline trace (not introspected). | Replace emulated XLA `f8e4m3fn` matmuls with W8A16 Pallas FP8 or native INT8 W8A8 (`918 TOP/s`). |
| 5 | `kernel-block` | **10.75%** | N/A | `csa2.23.x_ref` | 40L 512-tok CSA2/SWA Attention takes `25.60 ms/step` (`~17–19 ms` reclaimable via `128`-tok bucket). Offline trace (not introspected). | Add `128`-tok compile bucket and profile `csa2` with LLO debug info. |
| 6 | `kernel-block` | **9.09%** | N/A | `wo_a_projection.6` | 40L 512-tok AttnProj/RoPE Pallas kernels (`wo_a`, `qb_rope`, `qa_rope`, `compress_rope`) take `21.65 ms/step` (`~15–16 ms` reclaimable via `128`-tok bucket). Offline trace (not introspected). | Add `128`-tok compile bucket and inspect LLO schedule for `wo_a_projection` / `qb_rope`. |

### 7.3 `prefill_32k` (Ranked by Pure 20L CED Chunk = `163.77 ms` Active / `164.13 ms` Wall at `c=8`, plus Saturated `Enc512` = `240.30 ms`)

| Rank | Kind | Share (`%` CED20 `c=8` / Sat `c=16`) | % of Roofline | Target Op / Trace Name | Summary | Next Step |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | `kernel-block` | **54.84%** *(71.5% sat)* | 5.5% | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.17` | 20L Encoder FP4 MoE takes `89.81 ms/chunk` at `c=8` (`4,096` real EP toks) and `171.77 ms/chunk` at `c=16` (`8,192` real EP toks) — `18.1x` slower than v5p `9.49 ms` MXU SoL (`~25.3 TFLOP/s` = `5.5%` MXU peak) due to FP4 VPU microscale unpack. Offline trace (not introspected). | Re-capture with LLO debug info (`--xla_xprof_register_llo_debug_info=true`); attack FP4 VPU dequant (coarse K-block scales or load-time INT8 W8A8 -> `918 TOP/s` native v5p MXU) and strip `11.1%` FFN padding. |
| 2 | `exposed-collective` | **11.81%** *(8.1% sat)* | 81.0% | — | `20x` synchronous BF16 EP dispatch `all_gather` (`layer.py:1254`, `971 us/L` @ `81.0 GB/s` ICI) takes `19.34 ms/chunk` (`38.97 ms` in 40L mixed) and scales linearly with `mnbt`. | Quantize EP dispatch `all_gather` to FP8 (halves ICI bytes -> saves `~9.7 ms` per 512-tok chunk) and overlap with shared expert. |
| 3 | `kernel-block` | **10.40%** *(6.9% sat)* | 9.3% | `convolution_multiply_fusion.3` | 20L emulated Dense FP8 (`quantized_matmul/util.py:92`) takes `17.04 ms/chunk` (`16.48 ms` in Enc20L + `0.55 ms` aux) at `89–182 GB/s/core`. Offline trace (not introspected). | Replace with W8A16 Pallas FP8 or native INT8 W8A8 (`918 TOP/s`) to save `~12–13 ms/chunk`. |
| 4 | `kernel-block` | **7.35%** *(5.2% sat)* | N/A | `csa2.23.x_ref` | 20L 512-tok CSA2/SWA Attention takes `12.04 ms/chunk`. Offline trace (not introspected). | Raise `mnbt` to `1024` (with `[64, 128, 256, 512, 1024]` buckets) to amortize chunk overhead (`1.5x` TTFT win at `c=1`, `+8–14%` at `c=8..16`), and tune `csa2` KV tiling with LLO info. |
| 5 | `kernel-block` | **6.71%** *(4.5% sat)* | N/A | `wo_a_projection.6` | 20L 512-tok AttnProj/RoPE Pallas kernels take `10.99 ms/chunk`. Offline trace (not introspected). | Amortize via `mnbt=1024` and profile with LLO debug info. |
| 6 | `load-imbalance` | **3.41%** *(18.4% mixed / 16.0% 32K d64)* | N/A | — | On `c=8`, idle DP ranks stall `5.59 ms/chunk` in `ep_sync_all_gather` waiting on active ranks' 3 encoder indexers (`L2/8/14`: `4.99 ms`); at 32K context, active ranks' 8-layer indexer stalls peers `47.41 ms` (`18.4%`) in 512 mixed and `12.69 ms` (`16.0%`) in 32K `dec64`. | Pallas-accelerate or SparseCore-offload (98% SC idle!) the 32K bucketed-topk gather/select ops (`indexer_select.py:68/78`, `indexer_fp8.py:494`) and avoid mixing 32K prefill with short decode. |

---

## 8. Saved Raw Tool Outputs & Next-Capture Recommendations

All raw `xprof 2.24.4` CLI outputs (`create_events_db`, `events_db_info`, `events_db_top_ops`, `get_kpi_metrics`, `get_overview`, `get_roofline_model`, `get_memory_profile`, `get_peak_allocations`, `get_step_trace`, `get_hlo_stats`, `get_hlo_stats_bw`, `get_hlo_stats_custom_call`, `get_top_hlo_ops`, `get_kernel_stats`, `get_kernel_utilization`, `get_llo_analysis`, `analyze_async_overlap`) plus derived analysis JSONs (`full_attribution.json`, `enc20_scaling_and_c256_split.json`, `pred_mask_hlo_proofs.json`, `custom_call_shapes_clean.json`, `bandwidth_audit.json`, `top30_hlo_ops.json`, `benchmark_comparison.json`, `enc64_L0_short.hlo`, `enc512_L0_short.hlo`) were archived offline during the profiling session.

**Next-Capture Recommendations:**
1. **Enable compile-time LLO debug info** (`LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` set strictly before `import jax`; **never** enable `--xla_xprof_enable_custom_call_tracing`) on the next profiling run so `get_llo_static_analysis` can inspect VPU vs MXU bundle utilization, register spills, and BDI stalls inside `fused_ep_moe_v2_fp4w`, `csa2`, and `wo_a_projection`.
2. **Capture an active DP rank during `prefill_32k`** (either `c=16` so all 16 DP ranks are active, or capture all 4 Host-0 ranks) to observe local 32K indexer ops alongside `fused_ep_moe`.
3. **Capture `decode_c16` in steady state** (after requests are already streaming, without inter-burst `gloo:all_reduce` idle windows) when evaluating `--compile-sizes [64, 128, 256, 512, 1024]`.
