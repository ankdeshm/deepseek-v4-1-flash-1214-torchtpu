> **Baseline Comparison Note:** Baseline deltas in this archived diagnostic report originally referenced an earlier preliminary baseline capture. For authoritative full-slice 16/16 baseline comparisons (`decode_c16` `3.28×` wall / `2.90×` active speedup; `TPU_FP8_LINEAR_W8A16_MAX_ROWS=64` neutral at `0.028 → 0.039 ms/step`), compare directly against [vllm_v7x8_baseline_full_cold_xprof.md](vllm_v7x8_baseline_full_cold_xprof.md) and [APPENDIX.md](../../../../APPENDIX.md).

# DeepSeek-V4.1-Flash-1214 on Cloud TPU v7x-8 — 3-Phase vLLM-TorchTPU XProf Diagnostics Report (`optimized-ced-dspark-pc`)

**Profiler Version:** `xprof 2.24.4` (`python3 -m xprof.cli.xprof_cli`)  
**Run ID:** `<run-id>`  
**Configuration Under Test (`optimized-ced-dspark-pc`):** DeepSeek-V4.1-Flash-1214 (`DeepseekV41ForCausalLM`, 552.15B backbone + 14.26B DSpark 3L + 196.61B CPU Engram) on pure upstream `vllm-torchtpu` (`d85f3f3`) over Cloud TPU `v7x-8` (`2x2x2` = 8 physical chips / 16 logical TensorCore devices, 2 `tpu7x-standard-4t` hosts). Flags: `--execution ced`, DSpark `K=5`, `--enable-prefix-caching --swa-bounded-replay`, `--no-engram-across-dp --engram-dp-shm` (host-local `/dev/shm` Engram + split-encoder async overlap), `--model-plan-profile agentx-dp8-ep-dspark`, `TPU_FP8_LINEAR_W8A16_MAX_ROWS=64`, `compile_sizes=[16,32,96,192,288,2048]`, `max_num_seqs=48`, FP8 Main KV / BF16 SWA KV, Internal DPLB.  
**Observed Sharding Ground Truth (Measured from HLO):** `DP=16 / EP=16 / TP=1` — verified directly from compiled HLO (`g24` = `384/16 = 24` local FP4 experts/device, 16-way EP `all-gather` `s32[16,1,...]` and `f8e4m3fn[16*T,40,128]`, and full `64` Q heads `bf16[T,64,512]` in `csa2`/`qb_rope`). `--model-plan-profile agentx-dp8-ep-dspark` did **not** switch sharding to `DP=8 / TP=2`.  
**Primary Traces Read (Measured):** `decode_c16/gke-tpu-node.xplane.pb` (694.3 MiB, read in `149s`), `decode_c256/rank0_gke-tpu-node.xplane.pb` (500.8 MiB, read in `91s`), and `prefill_32k/rank0_gke-tpu-node.xplane.pb` (719.0 MiB, read in `151s`); cross-checked against `decode_c16/rank1`, `decode_c256/rank1`, `decode_c256/rank2`, and `prefill_32k/rank2`.  
**Comparison References:** Measured `baseline-full-cold` baseline (`vllm_baseline-full-cold_xprof_report.md`, same run) and modeled v7x-8 SoL floor (`deepseek_v41_flash_v7x8_roofline.json`).

> **Measured vs. Inferred Separation:** All timings, event counts, `ModelForward` batch/KV-length progressions, tensor shapes/layouts, hardware performance counters, and host-gap durations below are **directly measured** by `xprof 2.24.4`. All SoL floors are **modeled** from `deepseek_v41_flash_v7x8_roofline.json`. Root-cause diagnoses, bottleneck labels, and `ablation-sc-offload-b128` speedup projections are **inferred** from the measured traces and hardware limits.

---

## 1. Executive Headline: `optimized-ced-dspark-pc` vs. `baseline-full-cold` Baseline & Modeled SoL

| Metric | `decode_c16` (`ISL=512/OSL=192, C=16`) | `decode_c256` (`ISL=512/OSL=192, C=256`) | `prefill_32k` (`ISL=32K/OSL=16, C=8`) | Provenance |
|---|---:|---:|---:|---|
| Primary Active Step Kind (Bucket) | `enc16_dec16` (`n=76`, bucket **16** verify / **40–48** draft) + 19 mixed CED prefill chunks | `enc192_dec192` (`n=107`, bucket **192** verify / **160** draft, pure decode) | `enc2048_decNone` (`n=31`, pure **20L CED** bucket **2048**) + 36 mixed CED chunks | Measured (`query_events_db`, `get_hlo_text`) |
| Observed Sharding (HLO) | `DP=16 / EP=16 / TP=1` (`g24`, `H_q=64`) | `DP=16 / EP=16 / TP=1` (`g24`, `H_q=64`) | `DP=16 / EP=16 / TP=1` (`g24`, `H_q=64`) | Measured (`get_hlo_text`) |
| **Measured Device Step / Chunk Time (p50)** | **15.32 ms** (`12.90` 40L + `0.50` LMH + `1.68` DSpark + `0.15` aux) | **33.56 ms** (`18.37` ENC + `11.98` DEC + `0.56` LMH + `2.36` DSpark + `0.29` aux) | **149.94 ms** (`5.37` L0 + `95.45` L1–13 + `48.02` L14–19 + `1.43` aux; **0** 2048-tok Decoder runs) | Measured (`query_events_db`) |
| `baseline` Device Time (p50) | 11.68 ms (`k=1` bucket 16) | 20.34 ms (`k=1` bucket 64) | 297.52 ms (40L full bucket 2048) | Measured (`baseline` report) |
| **Measured Active Host/Idle Gap (p50)** | **5.97 ms** (`27.3%` wall; host queue-drain across 8 tiny pre-step ops) | **1.94 ms** (`5.5%` wall; `1.77` L0→L1 Engram + `0.008` inter-step) | **0.083 ms** (**0.05%** wall; **-99.7% vs `baseline`!**) | Measured (`query_events_db`) |
| `baseline` Host/Idle Gap (p50) | 6.59 ms (`36.0%` wall, Gloo Engram) | 7.07 ms (`25.8%` wall, Gloo Engram) | 28.83 ms (`8.8%` wall, Gloo Engram) | Measured (`baseline` report) |
| **Measured Wall Step / Chunk Time (p50)** | **21.87 ms/step** (mixed prefill: `164.5 ms`) | **35.46 ms/step** (`avg = 35.62 ms`) | **150.02 ms/chunk** (`avg = 152.10 ms`; **~2.40 s** 32K TTFT) | Measured (`query_events_db`) |
| Empirical DSpark Acceptance (`tau`, `ModelForward`) | **3.574 tok/step** (`n=54`, dist `1..6`) | **1.000 tok/step** (`0.0%` accept, `177–179/179` steps on ranks 0,1,2!) | N/A (prefill phase) | Measured (`query_events_db`) |
| **Implied Effective TPOT / 32K TTFT** | **6.12 ms/tok** wall (**2.99x** faster vs `baseline` `18.31 ms`!) | **35.46 ms/tok** wall (**1.29x slower** than `baseline` `27.43 ms` due to `tau=1.0`!) | **~2,400 ms** 32K TTFT (**2.18x** faster vs `baseline` `5,176 ms`!) | Computed (`measured / tau` or `×16`) |
| Modeled v7x-8 SoL Floor (`DP=16/EP=16`) | **1.99 ms/tok** (`k=5` `tau=3.5`, `6.98 ms` step) | **3.62 ms/tok** (`k=5` `tau=3.5`, `12.66 ms` step) | **66.1 ms/chunk** (**1,058 ms** 20L CED SoL) | Modeled (`deepseek_v41_flash_v7x8_roofline.json`) |
| Gap vs. Modeled SoL | **3.07x** (`6.12 / 1.99`) | **9.80x** (`35.46 / 3.62`; would be `2.74x` at `tau=3.57`) | **2.27x** (`150.0 / 66.1`; down from `4.89x` in `baseline`) | Computed (`measured / modeled`) |
| Duty Cycle (`get_kpi_metrics` / Active Window) | **84.6%** whole / **68.35%** pure decode (`88.13%` 4.9s span) | **39.8%** whole (1× 5.02 s idle pause) / **94.69%** steady-state active | **50.8%** whole (2× 5.0 s idle pauses) / **96.76%** active (**99.95%** pure CED) | Measured (`get_kpi_metrics`, `query_events_db`) |
| HW MXU Util (`get_utilization_viewer`, whole / est. active) | **0.85%** whole (~8.5% active; diluted ~10× by 88 s idle tail) | **8.65%** whole (~20% active; FP8 5.61%, BF16 3.04%) | **9.01%** whole (~16.9% active; FP8 6.45%, BF16 2.57%) | Measured (`get_utilization_viewer`) |
| HW HBM BW Util (`get_utilization_viewer`, whole / est. active) | **1.35%** whole (Rd 80.0%; diluted ~10× by 88 s idle tail) | **11.53%** whole (~26.7% active; Rd 79.1%, Wr 20.9%) | **9.21%** whole (~17.2% active; Rd 71.9%, Wr 28.1%) | Measured (`get_utilization_viewer`) |
| HW VPU / VALU / ICI / SC (`get_utilization_viewer`) | VPU `0.54%` / VALU `0.90%` / ICI `0.30/0.34%` / SC `0.05%` | VPU `5.52%` / VALU `9.08%` / ICI `2.88/3.00%` / SC `0.62%` | VPU `5.88%` / VALU `9.69%` / ICI `2.91/3.24%` / SC `0.43%` | Measured (`get_utilization_viewer`) |
| Peak HBM Usage (`get_memory_profile`) | **76.88 GiB** / 94.74 GiB (`81.15%`) | **77.03 GiB** / 94.74 GiB (`81.31%`) | **76.91 GiB** / 94.74 GiB (`81.18%`) | Measured (`get_memory_profile`) |
| LLO Debug Info (`get_llo_analysis`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | Measured (`get_llo_analysis`) |

### Headline Findings (Measured Evidence)

1. **Cross-Host Gloo Engram Stall Was 100% Eliminated Across All 3 Phases (Host-Local `/dev/shm` + Split-Encoder Async Overlap Works):**
   - `gloo:all_gather` and `gloo:all_to_all` dropped to **0 calls** across `decode_c16`, `decode_c256`, and `prefill_32k` (vs `2×` calls/step consuming `2.78–28.7 ms` in `baseline`).
   - `_prepare_engram` p50 fell **82%–93%**: `3.63 -> 0.648 ms` (`decode_c16`), `3.70 -> 0.661 ms` (`decode_c256`), and `24.16 -> 1.731 ms` (`prefill_32k`). Local `/dev/shm` table reads (`engram::gather_weight_scale`) take only `0.21–0.83 ms`, and PCIe H2D (`engram::h2d_wait`) takes `0.05–0.32 ms`.
   - Split-encoder compilation (`L0` → `L1–L13` → `L14–L19`) completely overlaps L14 Engram behind `L1–L13` (`0.011 ms` gap in all 3 phases!), driving **`prefill_32k` pure CED host gap down 347x (`28.83 -> 0.083 ms`, `99.95%` active duty cycle)** and **`decode_c256` steady-state host gap down 72.6% (`7.07 -> 1.937 ms`, `94.69%` active duty cycle)**, with `1.773 ms` exposed solely between `ENC_L0` (`0.793 ms`) and `ENC_L1_13`.
   - Conversely, on **`decode_c16` (`15.32 ms` device step)**, the TPU outruns the ~21 ms Python host loop (`_dp_coordinated_step` `3.91 ms` + `sample_tokens`/`propose` `4.04 ms` + `$ced.py:47 coordinate_decoder_replay` `2.39 ms` + `_prepare_inputs` `1.75 ms`), causing **5.967 ms** of queue-drain micro-stalls across 8 tiny pre-step XLA modules (`68.35%` pure-decode duty cycle).
2. **20L CED Prefill Delivered the Full Predicted ~2.18x Wall Speedup (`326.4 -> 150.0 ms/chunk`):**
   - Zero 2048-token Decoder L20–39 runs occurred in `prefill_32k`. Pure 20L CED chunks (`n=31`) execute in **`149.94 ms` device / `150.02 ms` wall (`99.95%` duty cycle)**; even mixed prefill+decode steps (`enc2048_dec16`, `n=27`; `enc2048_dec192`, `n=9`) strip prefill tokens via CED and run Decoder L20–39 only on the tiny decode bucket (`5.55–10.49 ms`).
   - Remaining 32K prefill bottlenecks are now sharply concentrated in two blocks: **`fused_ep_moe_v2` (`65.63 ms/chunk` = `43.7%` wall)** and **`C=8 < DP=16` cross-DP straggler wait inside L2/L8/L14 metadata `all-gather` (`27.86 ms/chunk` = `19.1%` wall)** — because `optimized-ced-dspark-pc` stayed on `DP=16 / TP=1`.
3. **CRITICAL REGRESSION ON `decode_c256`: Empirical DSpark Acceptance Collapsed to `tau = 1.000` (`0.0%` Accept) + `--swa-bounded-replay` Doubled Encoder MoE (`+4.09 ms/step`) & Overflowed Bucket `96 -> 192`:**
   - While **`decode_c16` achieved `tau = 3.574 tokens/step`** (`n=54`, `kv_len` deltas `1..6`, cutting effective TPOT **2.99x** from `18.31 -> 6.12 ms/tok`), **`decode_c256` advanced `kv_len` by EXACTLY `+1.000` token/step across `177/177` steps on `rank0` (`14 reqs`), `179/179` on `rank1` (`16 reqs`), and `178/178` on `rank2` (`16 reqs`)** — taking ~192 steps to generate `OSL=192` tokens (`0 / >40,000` draft tokens accepted!).
   - Simultaneously, **Encoder L0–19 (`18.37 ms`) took `1.53x` longer than Decoder L20–39 (`11.98 ms`)** on `decode_c256`: `CSA2`, `RoPE`, `Output Proj`, `FP8 Act All-Gather`, and `MoE Router/Scatter` were **1.00x identical**, whereas **`fused_ep_moe_v2` was `2.10x` slower in Encoder (`7.828 ms` = `391 us/L` vs `3.735 ms` = `187 us/L` in Decoder, `+4.093 ms/step`)** and **`fp8_paged_mqa_logits_dense` was `1.84x` slower in Encoder (`301/634 us` vs `164/345 us`)**, while `14–16 reqs/rank` overflowed bucket `96` into **bucket `192`**! Notice also DSpark Layer 3 MoE (`18.8 us`) ran 5.6x faster than Layers 1–2 (`110.4 / 99.8 us`). Fixing `tau` + SWA-replay Encoder bloat + bucket `128/144` is the single largest `ablation-sc-offload-b128` lever (**4.4x–5.5x** effective TPOT recovery at `C=256`!).
4. **All 43 `decode_c256` FP8 Activation All-Gathers (`15.0 MiB` Gathered = `4.12 ms/step`, `11.6%` Wall) Still Run Synchronously on TensorCore While SparseCore Sits `99.4%` Idle:**
   - Whereas `prefill_32k` offloads all 20 FP8 activation all-gathers to SparseCore (`0.555 ms` exposed / `0.809 ms` SC busy = `31%` overlap, `10.77 ms/chunk` exposed), `decode_c256` (`bucket 192`, `f8e4m3fn[3072,40,128]` = `15.0 MiB`) offloads **0 of 43** (`40L` backbone `3.874 ms` + `3L` DSpark `0.247 ms` = **`4.121 ms/step`**).
5. **`TPU_FP8_LINEAR_W8A16_MAX_ROWS=64` Verified Active on Bucket 16 (and Missed by Bucket 192):**
   - On `decode_c16` bucket 16, `quantized_matmul/util.py:316/326` dynamic W8A8 activation quantization collapsed from `0.30 ms/step` (`baseline`) to **`0.038 ms/step`** (`-87%`). On `decode_c256` bucket 192 (`192 > 64`), `util.py:316/326` still burned **`0.175 ms/step`** (raising `MAX_ROWS=128` covers buckets `<= 128` while staying safely below TPU v7x's `156.3` W8A16 ridge).

---

## 2. Trace Coverage, Capture Integrity & Cost-Model Visibility Caveats

| Phase | Primary Trace File Read | Read Time | Devices Traced (Chip 0 of 8) | `TPU:0` XLA Ops | `TPU:1` XLA Ops | `TPU:0 SC0` Ops | Idle Capture Gaps | Active Span Preserved |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `decode_c16` | `gke-tpu-node.xplane.pb` (694.3 MiB) | 149s | `TPU:0`, `TPU:1`, 4× SparseCore | 1,408,487 | 1,404,291 | 28,263 | `0..5.21s` early + `10.13..98.56s` post-load tail (`84.7s` `gloo:all_reduce`) | 4,922.6 ms |
| `decode_c256` | `rank0_gke-tpu-node.xplane.pb` (500.8 MiB) | 91s | `TPU:0`, `TPU:1`, 4× SparseCore | 1,364,576 | 1,364,673 | 44,571 | `1× 5,021.96 ms` pre-load DP pause (`24.3..5,046.3 ms`) | 3,822.7 ms |
| `prefill_32k` | `rank0_gke-tpu-node.xplane.pb` (719.0 MiB) | 151s | `TPU:0`, `TPU:1`, 4× SparseCore | 1,248,235 | 1,255,912 | 34,918 | `2× ~5.0 s` pre-load DP pauses (`32.2..10,069.6 ms`, `10.01 s` total) | 11,470.8 ms |

- **Slice Coverage (2 of 16 Logical TensorCores = 12.5% per Primary File):** On `tpu7x-8` (2 hosts × 4 chips × 2 chiplets), each even-rank file records both chiplets (`TPU:0`, `TPU:1`) and 4 SparseCores (`TEC 0` on all 4 SCs, `Sparse Core Ops` on `TPU:0 SparseCore 0`) of one physical chip on host 0. Sibling verification confirmed:
  - Odd ranks (`decode_c16/rank1`: `2,128,032` host events; `decode_c256/rank1`: `2,369,629` host events) carry `cpu:0` host traces only (`0` TPU planes).
  - In `decode_c16`, `capture_manifest.json` shows all 4 even ranks wrote to the same unprefixed filename `gke-tpu-node.xplane.pb` (retaining the last writer, 728.0 MB).
  - Sibling even-rank checks on `decode_c256/rank2` (`1,364,705` / `1,364,660` XLA ops) and `prefill_32k/rank2` (`1,249,876` / `1,252,359` XLA ops) exposed cross-DP straggler imbalance invisible from `rank0` alone. Host 1 (`ranks 8–15`, chips 4–7) was not captured.
- **Why Whole-Capture KPIs Differ from Steady-State Active Windows (Critical Diagnostic):**
  - `decode_c16`: TPU finished at `10.13 s`, but the profiler kept capturing idle host threads until `98.56 s` (`gloo:all_reduce` `max = 84,698 ms`), diluting `get_utilization_viewer`'s free-running clock counters ~10× (`MXU = 0.85%`, `HBM = 1.35%`).
  - `decode_c256` & `prefill_32k`: Pre-load 5-second DP keepalive pauses (`1× 5.02 s` in `decode_c256`; `2× 5.0 s = 10.01 s` in `prefill_32k`) pulled whole-capture `duty_cycle_percent` down to `39.8%` / `50.8%` and diluted whole-capture HW counters by `~2.3×` / `~1.87×`, masking true steady-state active duty cycles of **`94.69%`** (`decode_c256`) and **`96.76%` / `99.95%`** (`prefill_32k`).
- **What XProf's Cost Model Cannot See:**
  - **Opaque Pallas Custom Calls (`custom_call_share_pct` = `54.98%` / `23.36%` / `31.79%` of total profile time, ~55–65% of active device time):** XLA assigns 0 FLOPs to `fused_ep_moe_v2`, `fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`, `csa2`, `fused_output_projection`, `qa_rope`/`qb_rope`, `_post_pre_rms_jax`, and `moe_v2_combine`, making `compute_efficiency_percent` (`1.74% / 0.92% / 1.30%`) a severe lower bound.
  - **Phantom `roofline_utilization` (`1240.50% / 667.50% / 337.51%`):** In `get_top_hlo_ops.top_by_bytes_accessed`, `async-update` markers (`publish_swa_word_pool.call-update` and `csa2_publish_words_scales.call-update`, `~0.005–0.008 ms`) are charged by XLA's static cost model with the entire 34.5 GB banked KV cache (`4.66–7.45 TB` over 135–216 calls), inflating static `hbm_bw_gibs` to `11,587–42,586 GiB/s`. Use `get_utilization_viewer` HW counters for true HBM utilization.
  - **Missing LLO Debug Info (`LLO_DATA_ABSENT`):** `get_llo_analysis` returned `status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT` on all 3 traces; re-capture with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` (without `--xla_xprof_enable_custom_call_tracing`) for bundle-level kernel diagnostics.
  - **Missing TF Step Markers:** `get_overview` reports `steptime_ms_average = 0.00`, `tc_idle_ms_average = 0.00`, `tc_infeed_ms_average = 0.00` (`get_step_trace` returns `NO_DATA`). All exact step/chunk timings were reconstructed directly from `Events` (`XLA Modules`, `XLA Ops`, `host`).

---

## 3. Requested Fields Summary (Verbatim XProf Values)

| Requested Field | `decode_c16` | `decode_c256` | `prefill_32k` | Primary `source_tool` | Interpretation Note |
|---|---:|---:|---:|---|---|
| `duty_cycle_percent` | `84.6%` | `39.8%` | `50.8%` | `get_kpi_metrics` | Active window excl. >500 ms pre-load idle pauses: **88.1%** (`68.4%` decode) / **94.7%** / **96.8%** (`99.95%` pure CED) |
| `mxu_utilization_percent` | `0.85` % | `8.65` % | `9.01` % | `get_utilization_viewer` | Whole-capture HW counters (`get_kpi_metrics` = `null`); est. active MXU: ~8.5% / **~20%** / ~16.9% |
| `roofline_utilization` | `1240.50%` | `667.50%` | `337.51%` | `get_kpi_metrics` | Static `async-update` 34.5 GB KV alias artifact (`provenance: mixed`); real HW HBM: `1.35% / 11.53% / 9.21%` whole |
| `peak_hbm_gib` | `76.88` GiB | `77.03` GiB | `76.91` GiB | `get_kpi_metrics` | `81.2%–81.3%` of `94.74 GiB` (`10.40` stack + `66.5–66.6` heap; `-8.2 GiB` vs `baseline`) |
| `tc_idle_ms_average` | `0.00` ms | `0.00` ms | `0.00` ms | `get_overview` | `0.00` (no step markers); real Events DB active host gaps: **5.97 / 1.94 / 0.083 ms** |
| `sc_idle_ms_average` | `null` | `null` | `null` | `none` | Unreported; HW `SC Vector Issue` = `0.05% / 0.62% / 0.43%` whole-capture |
| `tc_infeed_ms_average` | `0.00` ms | `0.00` ms | `0.00` ms | `get_overview` | `0.00` (inference uses host dispatch + `/dev/shm` Engram H2D `0.05–0.32 ms`) |

---

## 4. Host / Dispatch Idle Gap & Engram Gloo Verification (`baseline` vs. `optimized-ced-dspark-pc`)

| Host Event (`VLLM::Worker_DP`, `cpu:0`) | `decode_c16` p50 (`baseline` → **`optimized`**) | `decode_c256` p50 (`baseline` → **`optimized`**) | `prefill_32k` p50 (`baseline` → **`optimized`**) | Diagnosis |
|---|---:|---:|---:|---|
| **`TPU:0` Active Step Host Gap (measured)** | `6.59 ms` → **`5.97 ms`** (`-9.4%`) | `7.07 ms` → **`1.94 ms`** (**`-72.6%`**) | `28.83 ms` → **`0.083 ms`** (**`-99.7%`**) | Gloo Engram gone; C=16 now Python-loop-bound |
| `gloo:all_gather` (cross-host Engram) | `1.08 ms` (640) → **`0` calls** | `1.08 ms` (506) → **`0` calls** | `3.26 ms` (90) → **`0` calls** | **100% eliminated** by `--no-engram-across-dp --engram-dp-shm` |
| `gloo:all_to_all` (cross-host Engram) | `0.85 ms` (640) → **`0` calls** | `1.15 ms` (506) → **`0` calls** | `12.73 ms` (90) → **`0` calls** | **100% eliminated** (saved ~25.5 ms/chunk in prefill!) |
| `$model.py:545 _prepare_engram` | `3.63 ms` → **`0.648 ms`** (`-82%`) | `3.70 ms` → **`0.661 ms`** (`-82%`) | `24.16 ms` → **`1.731 ms`** (`-93%`) | Local `/dev/shm` + fused device hash prep |
| `$model.py:724 _stage_engram_layers` | `3.13 ms` → **`0.632 ms`** (`-80%`) | `3.27 ms` → **`0.729 ms`** (`-78%`) | `22.49 ms` → **`0.677 ms`** (`-97%`) | L14 100% hidden behind L1–13; L1 partially exposed on decode |
| `engram::gather_weight_scale` (`/dev/shm`) | `0.25 ms` → **`0.212 ms`** | `0.24 ms` → **`0.228 ms`** | `1.45 ms` → **`0.831 ms`** | Local host RAM gather (2×/layer) |
| `engram::h2d_wait` (PCIe H2D) | `0.08 ms` → **`0.051 ms`** | `0.09 ms` → **`0.104 ms`** | `0.43 ms` → **`0.316 ms`** | Negligible PCIe H2D cost |
| `gloo:all_reduce` (DP step & CED sync) | `2.45 ms` → **`2.827 ms`** (`max 84.7s` idle) | `1.54 ms` → **`2.610 ms`** (`max 4.98s` pause) | `3.92 ms` → **`7.618 ms`** (`max 5.04s` pause) | Now runs for `_dp_coordinated_step` + `$ced.py:47` |
| `$tpu_runner.py:4764 _dp_coordinated_step` | N/A → **`3.912 ms`** | N/A → **`3.669 ms`** | N/A → **`9.717 ms`** | Hidden on C=256/prefill; **exposed on fast C=16!** |
| `$ced.py:47 coordinate_decoder_replay` | N/A → **`2.388 ms`** | N/A → **`1.707 ms`** | N/A → **`0.91 ms`** | Cross-DP replay sync between Encoder & Decoder |
| `$tpu_runner.py:6479 sample_tokens` | N/A → **`4.003 ms`** | N/A → **`4.106 ms`** | N/A → **`4.254 ms`** | Includes `$dspark.py:246 propose` (`2.16–2.30 ms`) |
| `$tpu_runner.py:3863 _prepare_inputs` | N/A → **`1.751 ms`** | N/A → **`1.865 ms`** | N/A → **`2.410 ms`** | Host metadata preparation per step |

**Why the Three Phases Have Different Residual Gaps (Unified Queue-Depth Physics):**
- **`prefill_32k` (`150.0 ms` device >> ~5 ms host):** CPU stays permanently ahead of TPU (even hitting `engram::slot_consumer_wait` `p95 = 76.6 ms` ring-buffer backpressure) → **`0.083 ms` TPU gap (`99.95%` duty cycle)**.
- **`decode_c256` (`33.56 ms` device > ~22 ms host):** CPU stays ahead across all 25+ pre-step/post-step modules (`post_gap = 0.008 ms`), stalling TPU **only** between `ENC_L0` (`0.793 ms`) and `ENC_L1_13` (**`1.773 ms` p50**) while synchronous L1 Engram staging (`_stage_engram_layers` `0.73 ms` + `aot_autograd` dispatch `0.76 ms`) finishes after the short 1-layer L0 execution → **`94.69%` active duty cycle**.
- **`decode_c16` (`15.32 ms` device < ~21 ms host):** Because the fast bucket-16 step finishes before the Python host loop (`_dp_coordinated_step` `3.91 ms` + `sample_tokens`/`propose` `4.00 ms` + `coordinate_decoder_replay` `2.39 ms` + `_prepare_inputs` `1.75 ms`), the TPU queue drains at the end of `DSPARK_DRAFT` and stalls in lockstep between **8 tiny pre-step XLA modules** (`constant_pad_nd` `1.06 ms`, `attention_metadata` `0.63 ms`, `substitute_placeholder` `0.53 ms`, `extract_draft` `0.19 ms`, `embedding` `0.73 ms`, `engram_hash` `0.77 ms`, `ENC_L0` `0.27 ms`, `ENC_L0→L1` `0.80 ms`) totaling **`5.967 ms` p50** (`68.35%` pure-decode duty cycle).

---

## 5. Phase 1: `decode_c16` (`ISL=512, OSL=192, C=16` — DSpark `K=5` Working at `tau = 3.574`)

- **Capture composition (`4,922.6 ms` active TPU window, `t = 5,211..10,134 ms`, followed by 88 s idle tail):**
  - **76 pure decode steps (`enc16_dec16`, bucket 16 verify / bucket 40–48 draft):** `wall p50 = 21.872 ms` (`avg 23.008`), `dev p50 = 15.324 ms`, `gap p50 = 5.967 ms`, active duty cycle **`68.35%`**. `ModelForward` shows `1–2 reqs/rank, 16 toks` with empirical `kv_len` delta **`mean = 3.574 tokens/step`** (`n=54`, distribution: `4(12), 5(10), 1(10), 6(9), 2(8), 3(5)`), yielding **`6.12 ms/tok` wall effective TPOT** (`4.29 ms/tok` device) — **2.99× faster than `baseline` (`18.31 ms/tok`)**!
  - **19 mixed CED prefill+decode steps (`17× enc2048_dec192`, `p50 wall = 164.51 ms`, `99.06%` duty cycle; `2× enc2048_dec288`, `p50 wall = 175.44 ms`, `99.91%` duty cycle):** Encoder L0–19 ran 2048-tok prefill (`8.05 + 95.37 + 46.14 = 149.55 ms`), and **CED stripped prefill tokens** so Decoder L20–39 ran only on bucket 192 (`10.41 ms`) or bucket 288 (`14.47 ms`) instead of 2048 (`146 ms`) — cutting mixed prefill interference nearly in half vs `baseline`'s `320.5 ms`!

### 5.1 DSpark Draft vs. Verify Stage Breakdown (`decode_c16` Pure Decode `enc16_dec16`, `n=76`, `p50 wall = 21.872 ms`)

| Stage / Module (`TPU:0`) | Bucket | p50 (ms) | avg (ms) | % Device | % Wall Step | Role |
|---|---:|---:|---:|---:|---:|---|
| `ENC_L0` (`13788526124897504927`) | 16 | **0.886** | 0.928 | 5.78% | 4.05% | Verify Encoder L0 (overlaps L1 Engram host prep) |
| `ENC_L1_13` (`1162836508280721622`) | 16 | **4.494** | 4.613 | 29.33% | 20.55% | Verify Encoder L1–13 (13L; overlaps L14 Engram) |
| `ENC_L14_19` (`13283748315262110403`) | 16 | **1.936** | 1.935 | 12.63% | 8.85% | Verify Encoder L14–19 (6L) |
| `DEC_L20_39` (`16921590181902996262`) | 16 | **5.579** | 5.798 | 36.41% | 25.51% | Verify Decoder L20–39 (20L) |
| **Subtotal: Target Verify Backbone (40L)** | **16** | **12.895** | **13.274** | **84.15%** | **58.96%** | `fused_ep_moe_v2` uniform ~79–80 us/L across L1–39 |
| `LM_HEAD` (`8139280197600940225`) | 16 | **0.497** | 0.497 | 3.24% | 2.27% | Target BF16 `[5120, 129280]` LM Head |
| `DSPARK_CTX_PREP` (`4658843493235530674`) | 16 | **0.112** | 0.103 | 0.73% | 0.51% | `qa_rope_t16_kv` + SWA pool publish for draft ctx |
| `DSPARK_DRAFT` (`11867983424553808481`) | 40/48 | **1.572** | 1.588 | 10.26% | 7.19% | DSpark 3L (`g8` MoE `0.176 ms`) + Draft LMH (`0.528 ms`) + 5× sampler |
| **Subtotal: DSpark Draft Total** | **40/48** | **1.684** | **1.691** | **10.99%** | **7.70%** | **Only 7.7% of wall step for `tau = 3.574` tok/step!** |
| `AUX` (Engram hash, rejection, metadata) | — | **0.149** | 0.264 | 0.97% | 0.68% | 12 tiny prologue/epilogue XLA modules |
| **Total Device Busy (`dev_ms`)** | — | **15.324** | **15.726** | **100.0%** | **70.06%** | `sum(dev)/sum(wall) = 68.35%` |
| **Host Queue-Drain + L0→L1 Gap (`gap_ms`)** | — | **5.967** | **7.282** | — | **27.28%** | Dominated by Python host loop (~21 ms > 15.3 ms dev) |

### 5.2 Architectural Block Breakdown (`decode_c16` Pure Decode `enc16_dec16`)

#### Verify Encoder L0–19 (`n=77`, `sum XLA Ops = 5.987 ms/step`)
| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| MoE: Fused EP W4A8 Kernel | 120.44 | **1.564** | 26.13% | 7.15% | 1,540 |
| MoE: Host/Router/Permute/Scatter | 47.02 | **0.611** | 10.20% | 2.79% | 162,701 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 43.44 | **0.564** | 9.42% | 2.58% | 3,080 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 40.53 | **0.526** | 8.79% | 2.41% | 1,540 |
| Attn Preproc: QA/QB/Compress RoPE | 40.43 | **0.525** | 8.77% | 2.40% | 8,932 |
| Dense FP8: Linear Matmul (util.py:92) | 37.54 | **0.488** | 8.14% | 2.23% | 3,465 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 31.06 | **0.403** | 6.74% | 1.84% | 1,540 |
| CSA2: Core Attention Kernel | 20.09 | **0.261** | 4.36% | 1.19% | 1,540 |
| mHC: Shifted Post/Pre RMS & Mix | 18.34 | **0.238** | 3.98% | 1.09% | 36,113 |
| SWA: Sliding Window Attention & Cache | 11.32 | **0.147** | 2.46% | 0.67% | 40,040 |
| XLA Layout / Copy / Pad / Slice | 10.57 | **0.137** | 2.29% | 0.63% | 164,626 |
| Indexer: FP8 Dense Logits | 9.85 | **0.128** | 2.14% | 0.58% | 385 |
| Other XLA Ops | 7.82 | **0.102** | 1.70% | 0.46% | 27,643 |
| CSA2: KV Cache Gather/Publish (SC) | 6.91 | **0.090** | 1.50% | 0.41% | 9,779 |
| Dense BF16 GEMM / LM Head | 6.38 | **0.083** | 1.38% | 0.38% | 2,079 |
| Indexer: Candidate Gather & TopK (SC/TC) | 4.51 | **0.059** | 0.98% | 0.27% | 7,084 |
| Engram: Device Hash/Proj/Prep | 2.74 | **0.036** | 0.59% | 0.16% | 6,006 |
| Dense FP8: Dynamic W8A8 Act Quant | 2.01 | **0.026** | 0.44% | 0.12% | 8,855 |

#### Verify Decoder L20–39 (`n=77`, `sum XLA Ops = 5.461 ms/step`)
| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| MoE: Fused EP W4A8 Kernel | 123.73 | **1.607** | 29.43% | 7.35% | 1,540 |
| MoE: Host/Router/Permute/Scatter | 48.63 | **0.632** | 11.57% | 2.89% | 161,007 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 40.65 | **0.528** | 9.67% | 2.41% | 1,540 |
| Attn Preproc: QA/QB/Compress RoPE | 37.36 | **0.485** | 8.89% | 2.22% | 5,082 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 31.21 | **0.405** | 7.42% | 1.85% | 1,540 |
| Dense FP8: Linear Matmul (util.py:92) | 25.55 | **0.332** | 6.08% | 1.52% | 3,465 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 24.67 | **0.320** | 5.87% | 1.46% | 3,080 |
| CSA2: Core Attention Kernel | 22.94 | **0.298** | 5.46% | 1.36% | 1,540 |
| mHC: Shifted Post/Pre RMS & Mix | 16.90 | **0.219** | 4.02% | 1.00% | 22,484 |
| SWA: Sliding Window Attention & Cache | 13.38 | **0.174** | 3.18% | 0.79% | 39,809 |
| XLA Layout / Copy / Pad / Slice | 6.75 | **0.088** | 1.60% | 0.40% | 141,449 |
| Dense BF16 GEMM / LM Head | 6.34 | **0.082** | 1.51% | 0.38% | 1,925 |
| Other XLA Ops | 6.23 | **0.081** | 1.48% | 0.37% | 20,458 |
| Indexer: Candidate Gather & TopK (SC/TC) | 4.94 | **0.064** | 1.17% | 0.29% | 3,576 |
| CSA2: KV Cache Gather/Publish (SC) | 4.92 | **0.064** | 1.17% | 0.29% | 5,082 |
| Indexer: FP8 Dense Logits | 2.81 | **0.036** | 0.67% | 0.17% | 231 |
| Indexer: FP8 Sparse/Gathered Logits | 2.52 | **0.033** | 0.60% | 0.15% | 1,420 |
| Dense FP8: Dynamic W8A8 Act Quant | 0.98 | **0.013** | 0.23% | 0.06% | 8,855 |

#### DSpark 3L Draft + Sample (`11867983424553808481`, `n=96`, `sum XLA Ops = 1.528 ms/step`)
| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| Dense BF16 GEMM / LM Head | 65.61 | **0.683** | 44.72% | 3.12% | 856 |
| MoE: Fused EP W4A8 Kernel | 16.93 | **0.176** | 11.54% | 0.81% | 286 |
| mHC: Shifted Post/Pre RMS & Mix | 11.90 | **0.124** | 8.11% | 0.57% | 105,782 |
| MoE: Host/Router/Permute/Scatter | 8.72 | **0.091** | 5.95% | 0.42% | 31,945 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 8.11 | **0.085** | 5.53% | 0.39% | 286 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 7.56 | **0.079** | 5.16% | 0.36% | 286 |
| Attn Preproc: QA/QB/Compress RoPE | 6.57 | **0.069** | 4.48% | 0.31% | 1,911 |
| Dense FP8: Linear Matmul (util.py:92) | 5.16 | **0.054** | 3.52% | 0.25% | 572 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 4.46 | **0.046** | 3.04% | 0.21% | 572 |
| CSA2: Core Attention Kernel | 3.23 | **0.034** | 2.21% | 0.15% | 286 |
| SWA: Sliding Window Attention & Cache | 2.31 | **0.024** | 1.57% | 0.11% | 7,477 |
| Other XLA Ops | 1.88 | **0.020** | 1.28% | 0.09% | 4,784 |
| DSpark / Speculative Misc Ops | 1.75 | **0.018** | 1.20% | 0.08% | 1,901 |
| CSA2: KV Cache Gather/Publish (SC) | 1.17 | **0.012** | 0.80% | 0.06% | 2,976 |
| XLA Layout / Copy / Pad / Slice | 1.00 | **0.010** | 0.68% | 0.05% | 33,349 |
| Dense FP8: Dynamic W8A8 Act Quant | 0.31 | **0.003** | 0.22% | 0.02% | 1,430 |

### 5.3 `decode_c16` Top-30 HLO Operations (`get_hlo_stats`, `total_self_time_ms_all_records = 8330.64 ms`, `total_records = 34705`)
*(Note: Whole-capture top-30 is dominated by the 19 mixed 2048-tok prefill chunks, which represent 65% of total device time across the 4.92 s window.)*

| # | Trace Name | HLO Op | Occ | Self (ms) | Share (%) | Per-Call (us) | Fusion / Fused With | Source (`file:line`) |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.18` | `custom-call` | 38 | 185.77 | 1.89% | 4888.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 2 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.6` | `custom-call` | 38 | 181.89 | 1.85% | 4786.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 3 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.23` | `custom-call` | 38 | 181.13 | 1.84% | 4766.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 4 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.1` | `custom-call` | 38 | 178.64 | 1.81% | 4701.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 5 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.25` | `custom-call` | 38 | 178.48 | 1.81% | 4697.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.11` | `custom-call` | 38 | 178.40 | 1.81% | 4694.7 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.20` | `custom-call` | 38 | 178.28 | 1.81% | 4691.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.8` | `custom-call` | 38 | 178.24 | 1.81% | 4690.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.9` | `custom-call` | 38 | 178.23 | 1.81% | 4690.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.10` | `custom-call` | 38 | 178.08 | 1.81% | 4686.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.16` | `custom-call` | 38 | 177.91 | 1.81% | 4681.7 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.17` | `custom-call` | 38 | 177.80 | 1.80% | 4678.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.24` | `custom-call` | 38 | 177.79 | 1.80% | 4678.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 14 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.15` | `custom-call` | 38 | 176.21 | 1.79% | 4637.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.22` | `custom-call` | 38 | 176.03 | 1.79% | 4632.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.13` | `custom-call` | 38 | 166.71 | 1.69% | 4387.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.14` | `custom-call` | 38 | 152.20 | 1.54% | 4005.3 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.7` | `custom-call` | 38 | 148.80 | 1.51% | 3915.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.21` | `custom-call` | 38 | 122.61 | 1.24% | 3226.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.19` | `custom-call` | 38 | 122.06 | 1.24% | 3212.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 21 | `all-gather.1` | `all-gather` | 38 | 105.11 | 1.07% | 2766.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 22 | `all-gather` | `all-gather` | 38 | 103.19 | 1.05% | 2715.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 23 | `fusion.177` | `fusion` | 190 | 100.05 | 1.02% | 526.6 | `fused_computation.358` (convolution, fusion) | `vllm/model_executor/layers/utils.py:91` |
| 24 | `all-gather.7` | `all-gather` | 38 | 82.89 | 0.84% | 2181.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 25 | `fusion` | `fusion` | 154 | 76.25 | 0.77% | 495.1 | `fused_computation.2` (convolution, fusion) | `vllm/model_executor/layers/utils.py:91` |
| 26 | `all-gather.27.cloned.1.call-done.refs_11_` | `call-done` | 38 | 23.59 | 0.24% | 620.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` |
| 27 | `all-gather.17.cloned.1.call-done.refs_11_` | `call-done` | 38 | 20.56 | 0.21% | 541.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` |
| 28 | `all-gather.21.cloned.1.call-done.refs_11_` | `call-done` | 38 | 20.56 | 0.21% | 540.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` |
| 29 | `all-gather.19.cloned.1.call-done.refs_11_` | `call-done` | 38 | 20.54 | 0.21% | 540.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` |
| 30 | `all-gather.15.cloned.1.call-done.refs_11_` | `call-done` | 38 | 20.54 | 0.21% | 540.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` |

### 5.4 `decode_c16` Distinct Custom-Call & Offload Kernels (`call_shapes` with Exact HLO Layouts)

| Representative Op | HLO Op | Per-Call (us) | Source (`file:line`) | Operand Shapes (with `{layout}`) | Output Shapes (with `{layout}`) |
|---|---|---:|---|---|---|
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.18` | `custom-call` | 4866.9 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` | `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}` (+13 more; full list in JSON) | `f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[869,128]{1,0:T(8,128)}`, `f8e4m3fn[197120,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[1590,128]{1,0:T(8,128)}` |
| `all-gather.27.cloned.1.call-done.refs_11_` | `call-done` | 620.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` | `((f8e4m3fn[2048,40,128]{2,1,0:T(8,128)(4,1)}), f8e4m3fn[32768,40,128]{2,1,0:T(8,128)(4,1)})` | `f8e4m3fn[32768,40,128]{2,1,0:T(8,128)(4,1)}` |
| `fp8_paged_mqa_logits_dense.1` | `custom-call` | 466.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` | `s32[49]{0:T(128)}`, `s32[2048]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[2048,32,128]{2,1,0:T(32,128)(4,1)}` (+4 more; full list in JSON) | `f32[2048,65536]{1,0:T(8,128)}` |
| `csa2.1.x` | `custom-call` | 399.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1036` | `s32[49]{0:T(128)S(1)}`, `s32[2048]{0:T(1024)S(1)}`, `s32[2048]{0:T(1024)S(1)}`, `s32[37,48]{1,0:T(8,128)S(1)}` (+6 more; full list in JSON) | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` |
| `block_topk.call-done` | `call-done` | 387.5 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/block_topk.py:380` | `((f32[2048,65536]{1,0:T(8,128)}, s32[2048]{0:T(1024)}), s32[2048,512]{1,0:T(8,128)})` | `s32[2048,512]{1,0:T(8,128)}` |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g8_c128_nb2_i3_lhscache32.3` | `custom-call` | 64.5 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` | `s32[8,16]{1,0:T(8,128)}`, `s32[8,16]{1,0:T(8,128)}`, `s32[8,16]{1,0:T(8,128)}`, `s32[8,16]{1,0:T(8,128)}` (+13 more; full list in JSON) | `f8e4m3fn[248,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[259,128]{1,0:T(8,128)}`, `f8e4m3fn[2176,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[35,128]{1,0:T(8,128)}` |
| `fused_output_projection.2.refs_0_` | `custom-call` | 217.5 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[2048,5120]{1,0:T(8,128)(2,1)}` |
| `all_gather.13.refs_11_` | `all-gather` | 28.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` | `f8e4m3fn[40,40,128]{2,1,0:T(8,128)(4,1)S(1)}` | `f8e4m3fn[640,40,128]{2,1,0:T(8,128)(4,1)}` |
| `fused_output_projection.3` | `custom-call` | 26.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[40,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[48,5120]{1,0:T(8,128)(2,1)}` |
| `qb_rope_t512_h16_s8.1.q_hbm` | `custom-call` | 134.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[2048,64]{1,0:T(8,128)}` | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` |
| `fused_output_projection.13.xh` | `custom-call` | 26.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[16,5120]{1,0:T(8,128)(2,1)}` |
| `qb_rope_t32_h16_s8.24.q_hbm` | `custom-call` | 24.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[32,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[32,64]{1,0:T(8,128)}` | `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}` |
| `_post_pre_rms_jax.34` | `custom-call` | 91.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/mhc/shifted_post_pre_rms.py:442` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `bf16[2048,20480]{1,0:T(8,128)(2,1)}`, `f32[4,2048]{1,0:T(4,128)S(1)}`, `f32[4,4,2048]{2,1,0:T(4,128)S(1)}` (+3 more; full list in JSON) | `bf16[2048,20480]{1,0:T(8,128)(2,1)}`, `bf16[2048,5120]{1,0:T(16,128)(2,1)}`, `f32[24,2048]{1,0:T(8,128)S(1)}`, `f32[1,2048]{1,0:T(1,128)S(1)}` |
| `csa2_banked_word_scale_gather.call-done.4` | `call-done` | 101.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/cache.py:374` | `((s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, f32[33423360]{0:T(8)L(1024)}, f32[33423360]{0:T(8)L(1024)}, s32[2048,128]{1,0:T(8)L(1024)}, /*index=5*/f32[2048]{0:T(8)L(1024)}, s32[98304]{0:T(8)L(1024)}), (s32[98304,128]{1,0:T(8)L(1024)}, f32[98304]{0:T(8)L(1024)}))` | `s32[98304,128]{1,0:T(8)L(1024)}`, `f32[98304]{0:T(8)L(1024)}` |
| `qb_rope_t64_h16_s8.3.q_hbm` | `custom-call` | 16.9 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[64,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[64,64]{1,0:T(8,128)}` | `bf16[40,64,512]{2,1,0:T(8,128)(2,1)}` |
| `compress_rope_ratio2_t16_c256.1` | `custom-call` | 21.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `s32[32]{0:T(128)S(1)}`, `s32[2]{0:T(128)S(1)}`, `s32[32]{0:T(128)S(1)}`, `s32[2]{0:T(128)S(1)}` (+8 more; full list in JSON) | `bf16[16,512]{1,0:T(16,128)(2,1)S(1)}`, `s32[16,128]{1,0:T(8,128)S(1)}`, `f32[16,1]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) |
| `sc_ragged_gather_v2.call-done` | `call-done` | 18.4 | `vllm_torchtpu/kernels/sparse_core/ragged_gather_v2.py:266` | `((s32[1]{0:T(128)}, s32[1]{0:T(128)}, f32[65536,128]{1,0:T(8,128)}, s32[512]{0:T(512)}), f32[512,128]{1,0:T(8,128)})` | `f32[512,128]{1,0:T(8,128)}` |
| `moe_v2_combine_t2048_k6_b64.20` | `custom-call` | 65.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2784` | `s32[12288]{0:T(1024)}`, `f32[12288]{0:T(1024)}`, `f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}` | `bf16[2048,5120]{1,0:T(16,128)(2,1)}` |
| `qa_rope_t512.1` | `custom-call` | 38.5 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `bf16[2048,512]{1,0:T(8,128)(2,1)S(1)}` |
| `compress_rope_ratio2_t512_c512.2` | `custom-call` | 38.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `s32[4096]{0:T(1024)S(1)}`, `s32[5]{0:T(128)S(1)}`, `s32[4096]{0:T(1024)S(1)}`, `s32[5]{0:T(128)S(1)}` (+8 more; full list in JSON) | `bf16[2048,512]{1,0:T(16,128)(2,1)}`, `s32[2048,128]{1,0:T(8,128)}`, `f32[2048,1]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) |
| `streaming_topk.call-done.1` | `custom-call` | 9.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/streaming_topk.py:979` | — | — |
| `publish_swa_word_pool.call-done.2` | `call-done` | 8.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/paged_swa.py:284` | `((s32[512]{0:T(8)L(512)}, s32[512,128]{1,0:T(8)L(1024)}, s32[512,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}), (s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}))` | `s32[33423360,128]{1,0:T(8)L(1024)}`, `s32[33423360,128]{1,0:T(8)L(1024)}` |
| `paged_mqa_candidate_gather_direct.call-done` | `call-done` | 33.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/candidates.py:1034` | `((s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, s32[12288,64]{1,0:T(8)L(1024)}, s32[16]{0:T(8)L(128)}), s32[1622016,128]{1,0:T(8)L(1024)})` | `s32[1622016,128]{1,0:T(8)L(1024)}` |
| `qb_rope_t192_h16_s8.24.q_hbm` | `custom-call` | 30.9 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[192,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[192,64]{1,0:T(8,128)}` | `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}` |
| `qa_rope_t48.3` | `custom-call` | 5.3 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[48,5120]{1,0:T(8,128)(2,1)S(1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[48,1280]{1,0:T(8,128)(2,1)S(1)}`, `bf16[48,512]{1,0:T(8,128)(2,1)S(1)}` |
| `fp8_gathered_mqa_logits.7` | `custom-call` | 7.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/sparse_logits.py:408` | — | — |

---

## 6. Phase 2: `decode_c256` (`ISL=512, OSL=192, C=256` — `tau = 1.000` Regression, 2.1× Encoder Replay Bloat & Un-Offloaded TC Collectives)

- **Capture composition (`8,844.6 ms` total TPU span = `1` early step + `1× 5,021.96 ms` pre-load DP barrier + `3,822.7 ms` steady-state window):**
  - Inside the continuous steady-state window (`t = 5,050..8,865 ms`), **107 consecutive pure decode steps (`enc192_dec192`, bucket 192 verify / bucket 160 draft)** execute with **`wall p50 = 35.463 ms`** (`avg 35.616`), **`dev p50 = 33.559 ms`**, **`gap p50 = 1.937 ms`** (`1.773 ms` L0→L1 Engram wait + `0.008 ms` inter-step gap), and **active duty cycle = `94.69%`** (up +21 pts vs `baseline`'s `73.7%`!).
- **CRITICAL MEASURED ANOMALY #1 — Zero DSpark Draft Acceptance (`tau = 1.000` Across 177–179 Consecutive Steps on Ranks 0, 1, and 2):**
  - `ModelForward` on `rank0` (`14 reqs, 192 toks`), `rank1` (`16 reqs, 192 toks`), and `rank2` (`16 reqs, 192 toks`) shows `kv_len` (`min`, `avg`, `max`) incrementing by **EXACTLY `+1` on every step** (`rank0`: `521..540` → `698..717` over `177/177` consecutive steps; `rank1`: `179/179`; `rank2`: `178/178`; and Wave 2 at `t=12.96..15.03s` again incremented `505 → 512` by `+1` per step!).
  - Across >8,000 request-steps on 46 independent requests, **0 draft tokens were accepted** (taking ~192 steps to generate `OSL=192` tokens), collapsing effective TPOT to **`35.46 ms/tok`** (**1.29× slower** than `baseline` `k=1`'s `27.43 ms/tok`, and **9.80×** above `3.62 ms/tok` modeled `k=5` SoL).
  - Note also an anomaly inside `DSPARK_DRAFT` (`2238020738232587085`): `fused_ep_moe_v2...g8` Layer 1 took `110.4 us` and Layer 2 took `99.8 us`, whereas **Layer 3 (`...g8...5`) dropped to `18.8 us`** (5.6× faster than L1–2; on `decode_c16`, L1/L2/L3 were `64.5 / 61.8 / 51.2 us`). Inspect whether bucket-160/192 DSpark masking/positions or `--swa-bounded-replay` (or a synthetic random-token benchmark payload) caused 100% rejection!
- **CRITICAL MEASURED ANOMALY #2 — 2.10× Encoder vs. Decoder MoE Split (`+4.09 ms/step`) & Bucket `96 → 192` Overflow:**
  - Compare Encoder L0–19 (`17.843 ms` XLA Ops) vs. Decoder L20–39 (`11.921 ms` XLA Ops) on identical bucket-192 shapes:
    - Fixed-shape ops (`CSA2`: `0.886 vs 0.910 ms`, `FP8 Act All-Gather`: `1.942 vs 1.932 ms`, `Output Proj`: `0.609 vs 0.608 ms`, `RoPE`: `0.638 vs 0.637 ms`, `MoE Host/Router/Scatter`: `1.047 vs 1.078 ms`) are **1.00× identical**.
    - Token-count-sensitive kernels are **~2× slower in Encoder**: **`fused_ep_moe_v2` = `7.828 ms` (`391 us/L`) in Encoder vs. `3.735 ms` (`187 us/L`) in Decoder (`2.10×`, `+4.093 ms/step`)**, and **`fp8_paged_mqa_logits_dense` = `301 us` (rank0) / `633.5 us` (rank2) in Encoder vs. `164 us` (rank0) / `344.6 us` (rank2) in Decoder (`1.84×`)** — even though Decoder L20's output tensor `f32[96, 131072]` is 2× wider than Encoder's `f32[96, 65536]`!
    - **Inferred cause:** Every step rejects all 5 draft tokens (`tau=1.0`), forcing `--swa-bounded-replay` to replay uncommitted tokens through Encoder L0–19 (`~10–12` real tokens/req × `16 reqs = ~192` tokens, overflowing bucket `96` into **bucket `192`**), after which `$ced.py:65 plan_decoder_replay` + `$ced.py:47 coordinate_decoder_replay` (`1.71 ms` host) compacts Decoder L20–39 down to only the `~6` verify tokens/req (`~96` real tokens masked inside bucket 192!).
- **CRITICAL MEASURED ANOMALY #3 — Zero SparseCore Offload of `15.0 MiB` Decode Activation All-Gathers (`4.12 ms/step` = `11.6%` Wall):**
  - All 40 backbone (`f8e4m3fn[3072,40,128]`, `97 us/L` = `3.874 ms`) + 3 DSpark (`f8e4m3fn[2560,40,128]`, `82 us/L` = `0.247 ms`) FP8 activation `all_gather.*.refs_11_` execute **100% synchronously on TensorCore** while SparseCore sits **99.38% idle (`SC Vector Issue = 0.62%`)**.

### 6.1 DSpark Draft vs. Verify Stage Breakdown (`decode_c256` Steady State `enc192_dec192`, `n=107`, `p50 wall = 35.463 ms`)

| Stage / Module (`TPU:0`) | Bucket | p50 (ms) | avg (ms) | % Device | % Wall Step | Role |
|---|---:|---:|---:|---:|---:|---|
| `ENC_L0` (`4723910670024537691`) | 192 | **0.793** | 0.809 | 2.36% | 2.24% | Verify Encoder L0 (`fused_ep_moe_v2 = 378 us`) |
| `ENC_L1_13` (`14481726996874699921`) | 192 | **11.818** | 11.966 | 35.22% | 33.32% | Verify Encoder L1–13 (13L; `MoE = 381 us/L`, `4.95 ms`) |
| `ENC_L14_19` (`14738210808228611455`) | 192 | **5.759** | 5.759 | 17.16% | 16.24% | Verify Encoder L14–19 (6L; `MoE = 415 us/L`, `2.49 ms`) |
| `DEC_L20_39` (`14678529139069994878`) | 192 | **11.975** | 11.975 | 35.68% | 33.77% | Verify Decoder L20–39 (20L; `MoE = 187 us/L`, `3.74 ms`!) |
| **Subtotal: Target Verify Backbone (40L)** | **192** | **30.345** | **30.509** | **90.42%** | **85.57%** | Encoder 20L (`18.37 ms`) is `+6.40 ms` slower than Decoder 20L! |
| `LM_HEAD` (`2377812235390151018`) | 192 | **0.564** | 0.564 | 1.68% | 1.59% | Target BF16 `[5120, 129280]` LM Head |
| `DSPARK_CTX_PREP` (`17320339483784251037`) | 192 | **0.121** | 0.121 | 0.36% | 0.34% | `qa_rope_t192_kv` + SWA pool publish |
| `DSPARK_DRAFT` (`2238020738232587085`) | 160 | **2.234** | 2.235 | 6.66% | 6.30% | 3L Draft (`0.23` MoE + `0.25` AG) + LMH (`0.56`) + 5× sampler (`0.25`) + `as_strided.17` (`0.11`) |
| **Subtotal: DSpark Draft Total** | **160** | **2.355** | **2.356** | **7.02%** | **6.64%** | Compact (`6.6%` wall), but `0%` accepted in `decode_c256`! |
| `AUX` (Engram hash `0.067 ms`, rejection, metadata) | — | **0.293** | 0.295 | 0.87% | 0.83% | 13 tiny prologue/epilogue XLA modules |
| **Total Device Busy (`dev_ms`)** | — | **33.559** | **33.723** | **100.0%** | **94.63%** | Active duty cycle `sum(dev)/sum(wall) = 94.69%` |
| **Exposed Host Gap (`gap_ms`)** | — | **1.937** | **1.893** | — | **5.46%** | **`1.773 ms` L0→L1 Engram wait** + `0.008 ms` inter-step |

### 6.2 Architectural Block Breakdown (`decode_c256` Steady State `enc192_dec192`, `n=107`)

#### Verify Encoder L0–19 (`sum XLA Ops = 17.843 ms/step`)
| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| MoE: Fused EP W4A8 Kernel | 837.57 | **7.828** | 43.87% | 22.07% | 2,142 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 207.80 | **1.942** | 10.88% | 5.48% | 2,142 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 162.51 | **1.519** | 8.51% | 4.28% | 4,284 |
| MoE: Host/Router/Permute/Scatter | 112.01 | **1.047** | 5.87% | 2.95% | 213,145 |
| Indexer: FP8 Dense Logits | 102.01 | **0.953** | 5.34% | 2.69% | 856 |
| CSA2: Core Attention Kernel | 94.77 | **0.886** | 4.96% | 2.50% | 2,142 |
| mHC: Shifted Post/Pre RMS & Mix | 70.60 | **0.660** | 3.70% | 1.86% | 50,812 |
| Attn Preproc: QA/QB/Compress RoPE | 68.31 | **0.638** | 3.58% | 1.80% | 5,892 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 65.17 | **0.609** | 3.41% | 1.72% | 2,142 |
| Dense FP8: Linear Matmul (util.py:92) | 52.99 | **0.495** | 2.78% | 1.40% | 5,035 |
| CSA2: KV Cache Gather/Publish (SC) | 37.40 | **0.350** | 1.96% | 0.99% | 13,004 |
| XLA Layout / Copy / Pad / Slice | 26.16 | **0.244** | 1.37% | 0.69% | 257,775 |
| Indexer: Candidate Gather & TopK (SC/TC) | 16.62 | **0.155** | 0.87% | 0.44% | 11,558 |
| Other XLA Ops | 16.57 | **0.155** | 0.87% | 0.44% | 44,405 |
| Engram: Device Hash/Proj/Prep | 15.14 | **0.141** | 0.79% | 0.40% | 6,450 |
| Dense FP8: Dynamic W8A8 Act Quant | 10.61 | **0.099** | 0.56% | 0.28% | 12,318 |
| SWA: Sliding Window Attention & Cache | 7.49 | **0.070** | 0.39% | 0.20% | 8,572 |
| Dense BF16 GEMM / LM Head | 5.41 | **0.051** | 0.28% | 0.14% | 2,891 |

#### Verify Decoder L20–39 (`sum XLA Ops = 11.921 ms/step`)
| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| MoE: Fused EP W4A8 Kernel | 399.60 | **3.735** | 31.33% | 10.53% | 2,140 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 206.68 | **1.932** | 16.20% | 5.45% | 2,140 |
| MoE: Host/Router/Permute/Scatter | 115.30 | **1.078** | 9.04% | 3.04% | 210,897 |
| CSA2: Core Attention Kernel | 97.39 | **0.910** | 7.64% | 2.57% | 2,140 |
| Attn Preproc: QA/QB/Compress RoPE | 68.16 | **0.637** | 5.34% | 1.80% | 4,815 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 65.06 | **0.608** | 5.10% | 1.71% | 2,140 |
| mHC: Shifted Post/Pre RMS & Mix | 64.17 | **0.600** | 5.03% | 1.69% | 31,458 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 56.88 | **0.532** | 4.46% | 1.50% | 4,280 |
| CSA2: KV Cache Gather/Publish (SC) | 48.67 | **0.455** | 3.82% | 1.28% | 5,564 |
| Dense FP8: Linear Matmul (util.py:92) | 37.39 | **0.349** | 2.93% | 0.99% | 4,815 |
| Indexer: FP8 Sparse/Gathered Logits | 25.52 | **0.238** | 2.00% | 0.67% | 2,568 |
| Indexer: FP8 Dense Logits | 20.08 | **0.188** | 1.57% | 0.53% | 428 |
| XLA Layout / Copy / Pad / Slice | 16.60 | **0.155** | 1.30% | 0.44% | 232,832 |
| Indexer: Candidate Gather & TopK (SC/TC) | 16.08 | **0.150** | 1.26% | 0.42% | 7,276 |
| Other XLA Ops | 15.45 | **0.144** | 1.21% | 0.41% | 33,598 |
| SWA: Sliding Window Attention & Cache | 8.90 | **0.083** | 0.70% | 0.23% | 8,560 |
| Dense FP8: Dynamic W8A8 Act Quant | 8.35 | **0.078** | 0.66% | 0.22% | 12,305 |
| Dense BF16 GEMM / LM Head | 5.27 | **0.049** | 0.41% | 0.14% | 2,675 |

#### DSpark 3L Draft + Sample (`2238020738232587085`, `sum XLA Ops = 2.148 ms/step`)
| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| Dense BF16 GEMM / LM Head | 86.98 | **0.813** | 37.84% | 2.29% | 963 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 26.38 | **0.247** | 11.48% | 0.70% | 321 |
| MoE: Fused EP W4A8 Kernel | 24.51 | **0.229** | 10.67% | 0.65% | 321 |
| mHC: Shifted Post/Pre RMS & Mix | 14.23 | **0.133** | 6.19% | 0.38% | 13,910 |
| DSpark / Speculative Misc Ops | 13.88 | **0.130** | 6.04% | 0.37% | 2,140 |
| MoE: Host/Router/Permute/Scatter | 11.63 | **0.109** | 5.06% | 0.31% | 34,240 |
| CSA2: Core Attention Kernel | 10.69 | **0.100** | 4.65% | 0.28% | 321 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 9.50 | **0.089** | 4.13% | 0.25% | 321 |
| Attn Preproc: QA/QB/Compress RoPE | 8.11 | **0.076** | 3.53% | 0.21% | 642 |
| Dense FP8: Linear Matmul (util.py:92) | 6.29 | **0.059** | 2.74% | 0.17% | 642 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 5.17 | **0.048** | 2.25% | 0.14% | 642 |
| Other XLA Ops | 4.05 | **0.038** | 1.76% | 0.11% | 5,671 |
| SWA: Sliding Window Attention & Cache | 3.44 | **0.032** | 1.49% | 0.09% | 8,346 |
| CSA2: KV Cache Gather/Publish (SC) | 2.13 | **0.020** | 0.93% | 0.06% | 2,889 |
| XLA Layout / Copy / Pad / Slice | 1.82 | **0.017** | 0.79% | 0.05% | 32,742 |
| Dense FP8: Dynamic W8A8 Act Quant | 1.03 | **0.010** | 0.45% | 0.03% | 1,605 |

### 6.3 `decode_c256` Top-30 HLO Operations (`get_hlo_stats`, `total_self_time_ms_all_records = 7041.49 ms`, `total_records = 12737`)

| # | Trace Name | HLO Op | Occ | Self (ms) | Share (%) | Per-Call (us) | Fusion / Fused With | Source (`file:line`) |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `fusion.28` | `fusion` | 216 | 121.22 | 0.69% | 561.2 | `fused_computation.83` (convolution, copy, fusion) | `vllm/model_executor/layers/utils.py:91` |
| 2 | `fusion` | `fusion` | 216 | 120.80 | 0.68% | 559.3 | `fused_computation.2` (convolution, fusion) | `vllm/model_executor/layers/utils.py:91` |
| 3 | `fp8_paged_mqa_logits_dense.6` | `custom-call` | 214 | 99.44 | 0.56% | 464.7 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 4 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.18` | `custom-call` | 214 | 98.22 | 0.56% | 459.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 5 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.23` | `custom-call` | 214 | 98.15 | 0.55% | 458.7 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.25` | `custom-call` | 214 | 94.25 | 0.53% | 440.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.8` | `custom-call` | 214 | 93.90 | 0.53% | 438.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.6` | `custom-call` | 214 | 92.69 | 0.52% | 433.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.10` | `custom-call` | 214 | 91.27 | 0.52% | 426.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.24` | `custom-call` | 214 | 90.80 | 0.51% | 424.3 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.15` | `custom-call` | 214 | 89.22 | 0.50% | 416.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.13` | `custom-call` | 216 | 88.79 | 0.50% | 411.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.11` | `custom-call` | 214 | 88.42 | 0.50% | 413.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 14 | `all-gather` | `all-gather` | 214 | 87.71 | 0.50% | 409.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 15 | `all-gather.1` | `all-gather` | 214 | 87.47 | 0.49% | 408.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.9` | `custom-call` | 214 | 85.14 | 0.48% | 397.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.7` | `custom-call` | 214 | 81.63 | 0.46% | 381.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.1` | `custom-call` | 216 | 81.62 | 0.46% | 377.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.22` | `custom-call` | 214 | 79.72 | 0.45% | 372.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.17` | `custom-call` | 214 | 78.75 | 0.45% | 368.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.16` | `custom-call` | 214 | 75.15 | 0.42% | 351.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.19` | `custom-call` | 214 | 73.07 | 0.41% | 341.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.14` | `custom-call` | 214 | 69.68 | 0.39% | 325.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 24 | `fp8_paged_mqa_logits_dense.4` | `custom-call` | 214 | 68.67 | 0.39% | 320.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 25 | `fp8_paged_mqa_logits_dense.2` | `custom-call` | 214 | 68.60 | 0.39% | 320.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 26 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.21` | `custom-call` | 214 | 64.74 | 0.37% | 302.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 27 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.20` | `custom-call` | 214 | 60.11 | 0.34% | 280.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 28 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.22` | `custom-call` | 214 | 55.62 | 0.31% | 259.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 29 | `fp8_paged_mqa_logits_dense.2` | `custom-call` | 214 | 52.67 | 0.30% | 246.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 30 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.20` | `custom-call` | 214 | 47.97 | 0.27% | 224.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |

### 6.4 `decode_c256` Distinct Custom-Call & Offload Kernels (`call_shapes` with Exact HLO Layouts)

| Representative Op | HLO Op | Per-Call (us) | Source (`file:line`) | Operand Shapes (with `{layout}`) | Output Shapes (with `{layout}`) |
|---|---|---:|---|---|---|
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.18` | `custom-call` | 459.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` | `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}` (+13 more; full list in JSON) | `f8e4m3fn[1536,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[782,128]{1,0:T(8,128)}`, `f8e4m3fn[18944,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[198,128]{1,0:T(8,128)}` |
| `fp8_paged_mqa_logits_dense.4` | `custom-call` | 301.2 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` | `s32[49]{0:T(128)}`, `s32[192]{0:T(256)}`, `s32[]{:T(128)}`, `f8e4m3fn[192,32,128]{2,1,0:T(32,128)(4,1)}` (+4 more; full list in JSON) | `f32[96,65536]{1,0:T(8,128)}` |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g8_c128_nb2_i3_lhscache32.3` | `custom-call` | 110.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` | `s32[8,16]{1,0:T(8,128)}`, `s32[8,16]{1,0:T(8,128)}`, `s32[8,16]{1,0:T(8,128)}`, `s32[8,16]{1,0:T(8,128)}` (+13 more; full list in JSON) | `f8e4m3fn[608,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[262,128]{1,0:T(8,128)}`, `f8e4m3fn[7936,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[80,128]{1,0:T(8,128)}` |
| `all_gather.67.refs_11_` | `all-gather` | 99.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` | `f8e4m3fn[192,40,128]{2,1,0:T(8,128)(4,1)S(1)}` | `f8e4m3fn[3072,40,128]{2,1,0:T(8,128)(4,1)}` |
| `csa2_banked_word_scale_gather.call-done.1` | `call-done` | 95.2 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/cache.py:374` | `((s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, f32[33423360]{0:T(8)L(1024)}, f32[33423360]{0:T(8)L(1024)}, s32[2048,128]{1,0:T(8)L(1024)}, /*index=5*/f32[2048]{0:T(8)L(1024)}, s32[98304]{0:T(8)L(1024)}), (s32[98304,128]{1,0:T(8)L(1024)}, f32[98304]{0:T(8)L(1024)}))` | `s32[98304,128]{1,0:T(8)L(1024)}`, `f32[98304]{0:T(8)L(1024)}` |
| `csa2.39.x` | `custom-call` | 45.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1036` | `s32[49]{0:T(128)S(1)}`, `s32[192]{0:T(256)S(1)}`, `s32[192]{0:T(256)S(1)}`, `s32[8,48]{1,0:T(8,128)S(1)}` (+8 more; full list in JSON) | `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}` |
| `paged_mqa_candidate_gather_direct.call-done` | `call-done` | 40.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/candidates.py:1034` | `((s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, s32[12288,64]{1,0:T(8)L(1024)}, s32[16]{0:T(8)L(128)}), s32[1622016,128]{1,0:T(8)L(1024)})` | `s32[1622016,128]{1,0:T(8)L(1024)}` |
| `qb_rope_t192_h16_s8.24.q_hbm` | `custom-call` | 33.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[192,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[192,64]{1,0:T(8,128)}` | `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}` |
| `fused_output_projection.36.xh` | `custom-call` | 31.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[192,5120]{1,0:T(8,128)(2,1)}` |
| `fp8_gathered_mqa_logits.10` | `custom-call` | 29.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/sparse_logits.py:408` | — | — |
| `block_topk.call-done.2` | `call-done` | 24.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/block_topk.py:380` | `((f32[96,65536]{1,0:T(8,128)}, s32[128]{0:T(128)}), s32[96,512]{1,0:T(8,128)})` | `s32[96,512]{1,0:T(8,128)}` |
| `qb_rope_t160_h16_s8.4.q_hbm` | `custom-call` | 19.3 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[160,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[160,64]{1,0:T(8,128)}` | `bf16[160,64,512]{2,1,0:T(8,128)(2,1)}` |
| `publish_swa_word_pool.call-done.2` | `call-done` | 16.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/paged_swa.py:284` | `((s32[2048]{0:T(8)L(1024)}, s32[2048,128]{1,0:T(8)L(1024)}, s32[512,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}), (s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}))` | `s32[33423360,128]{1,0:T(8)L(1024)}`, `s32[33423360,128]{1,0:T(8)L(1024)}` |
| `_post_pre_rms_jax.12` | `custom-call` | 14.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/mhc/shifted_post_pre_rms.py:442` | `bf16[160,5120]{1,0:T(8,128)(2,1)}`, `bf16[160,20480]{1,0:T(8,128)(2,1)}`, `f32[4,256]{1,0:T(4,128)S(1)}`, `f32[4,4,256]{2,1,0:T(4,128)S(1)}` (+3 more; full list in JSON) | `bf16[160,20480]{1,0:T(8,128)(2,1)}`, `bf16[160,5120]{1,0:T(8,128)(2,1)S(1)}`, `f32[24,256]{1,0:T(8,128)S(1)}`, `f32[1,256]{1,0:T(1,128)S(1)}` |
| `compress_rope_ratio2_t192_c256.2` | `custom-call` | 13.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `s32[384]{0:T(512)S(1)}`, `s32[2]{0:T(128)S(1)}`, `s32[384]{0:T(512)S(1)}`, `s32[2]{0:T(128)S(1)}` (+8 more; full list in JSON) | `bf16[192,512]{1,0:T(16,128)(2,1)S(1)}`, `s32[192,128]{1,0:T(8,128)S(1)}`, `f32[192,1]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) |
| `sc_ragged_gather_v2.call-done` | `call-done` | 10.4 | `vllm_torchtpu/kernels/sparse_core/ragged_gather_v2.py:266` | `((s32[1]{0:T(128)}, s32[1]{0:T(128)}, f32[65536,128]{1,0:T(8,128)}, s32[512]{0:T(512)}), f32[512,128]{1,0:T(8,128)})` | `f32[512,128]{1,0:T(8,128)}` |
| `streaming_topk.call-done.5` | `custom-call` | 9.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/streaming_topk.py:979` | — | — |
| `qa_rope_t192.28` | `custom-call` | 7.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[192,5120]{1,0:T(8,128)(2,1)S(1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[192,1280]{1,0:T(16,128)(2,1)S(1)}`, `bf16[192,512]{1,0:T(8,128)(2,1)S(1)}` |
| `tile_scatter.1` | `custom-call` | 7.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/tile_scatter.py:148` | `s32[192]{0:T(256)S(1)}`, `s32[192]{0:T(256)S(1)}`, `s32[4177920]{0:T(1024)}` | `s32[4177920]{0:T(1024)}` |
| `scatter_offload_async_done.1` | `call-done` | 6.5 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1125` | `((s32[19072]{0:T(1024)}, s32[18432]{0:T(1024)}, s32[18432]{0:T(1024)}), s32[19072]{0:T(1024)})` | `s32[19072]{0:T(1024)}` |
| `qa_rope_t160.3` | `custom-call` | 6.3 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[160,5120]{1,0:T(8,128)(2,1)S(1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[160,1280]{1,0:T(8,128)(2,1)S(1)}`, `bf16[160,512]{1,0:T(8,128)(2,1)S(1)}` |
| `compress_rope_ratio1_t192_c256.1` | `custom-call` | 4.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `bf16[192,5120]{1,0:T(8,128)(2,1)S(1)}`, `bf16[5120,512]{1,0:T(8,128)(2,1)}`, `bf16[512]{0:T(512)(128)(2,1)S(1)}`, `s32[192,1]{1,0:T(8,128)S(1)}` (+2 more; full list in JSON) | `bf16[192,512]{1,0:T(16,128)(2,1)S(1)}`, `s32[192,128]{1,0:T(8,128)S(1)}`, `f32[192,1]{1,0:T(8,128)S(1)}` |

---

## 7. Phase 3: `prefill_32k` (`ISL=32768, OSL=16, C=8` — 20L CED Verified at `150.0 ms/chunk`, `99.95%` Duty Cycle)

- **Capture composition (`21,481.4 ms` total TPU span = `2× ~5.0 s` pre-load idle DP pauses + `11,470.8 ms` active prefill window):**
  - **31 pure 20L CED prefill chunks (`enc2048_decNone`):** `ENC_L0` (`5.374 ms`) + `ENC_L1_13` (`95.446 ms`) + `ENC_L14_19` (`48.022 ms`) + `LM_HEAD` (`0.512 ms`) + `DSPARK_CTX_PREP` (`0.663 ms`) + `AUX` (`0.256 ms`) = **`149.937 ms` p50 device / `150.021 ms` p50 wall (`avg = 152.10 ms`)**, **`0.083 ms` host gap**, **`99.95%` active duty cycle**!
  - **Zero** 2048-token Decoder L20–39 runs occurred (confirming `--execution ced` completely eliminated `baseline`'s `145.76 ms` Decoder L20–39 prefill cost!).
  - **36 mixed CED prefill+decode chunks (`27× enc2048_dec16`, `167.01 ms` wall, `98.99%` duty cycle; `9× enc2048_dec192`, `169.77 ms` wall, `99.77%` duty cycle)** plus **26 pure decode steps (`enc16_dec16`, `26.25 ms` wall)** for `OSL=16` generation tails.
  - **2.18× Wall Chunk Speedup vs. `baseline` (`326.40 → 150.02 ms/chunk`):** Implied 16-chunk 32K TTFT drops from **`5,176 ms` → `~2,400–2,434 ms`**, cutting the gap vs. modeled 20L CED SoL (`1,057.6 ms`) from **`4.89×` → `2.27×`**.
- **Remaining Bottleneck #1 — `fused_ep_moe_v2` (`65.63 ms/chunk` = `43.4%` Device / `43.7%` Wall):**
  - Averages **`3.28 ms/layer`** across 20 Encoder layers (`3.17–3.54 ms/L`), ~2.16× above modeled 20L SoL (`~30.5 ms/chunk` for Routed MoE + EP Collect) with active HW MXU ~16.9% / HBM ~17.2% (`VPU` block-32 dequant + exposed intra-kernel EP collect). Requires an LLO capture (`--xla_xprof_register_llo_debug_info=true`) to inspect kernel internals.
- **Remaining Bottleneck #2 — `C=8 < DP=16` Cross-DP Straggler Wait Inside L2/L8/L14 `all-gather` (`27.86 ms/chunk` = `19.1%` Wall):**
  - Direct cross-rank proof (`rank0` vs `rank2`):
    - `rank0` finished its prompt early (`t=13.9 s`, only `36` prefill `ModelForward` calls) and spent **`27.86 ms/chunk`** stalled in the 3 encoder indexer metadata barriers (`all-gather.1` = `9.32 ms`, `all-gather.7` = `8.98 ms`, `all-gather` = `9.55 ms`, max `14.28 ms`) while its own `fp8_paged_mqa_logits_dense` averaged only `1.70 ms` (`p50 = 0.27 ms`).
    - `rank2` stayed active all the way to `t=23.8 s` (`102` prefill `ModelForward` calls), spending **`5.58 ms` avg (`max = 13.08 ms`)** per encoder indexer in `fp8_paged_mqa_logits_dense.1/.2` — and still spent `13.05 ms/chunk` in `all-gather` waiting for sibling ranks at deeper KV positions!
  - Because `optimized-ced-dspark-pc` remained on `DP=16 / TP=1`, `C=8` leaves half of the 16 DP ranks idle. Switching to true **`DP=8 / TP=2 / EP=16`** fills 8/8 DP ranks and halves dense-indexer compute via intra-chip `600 GB/s` `TP=2`.
- **Remaining Bottleneck #3 — Exposed SparseCore FP8 Activation All-Gathers (`10.77 ms/chunk` = `7.2%` Wall):**
  - All 20 Encoder FP8 activation all-gathers (`f8e4m3fn[32768,40,128]` = `160 MiB` gathered) offload to SparseCore (`all-gather.*.cloned.1.call-done`), taking **`0.809 ms` SC busy** on non-indexer layers and exposing **`0.555 ms` on TensorCore** (**31% overlapped / 69% exposed**; `analyze_async_overlap` reports `89.6%` overall overlap across all async copies/calls).

### 7.1 Pure 20L CED Prefill Architectural Block Breakdown (`prefill_32k`, `n=67` Full 20L Chunks, `sum XLA Ops = 151.227 ms/chunk`)

| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| MoE: Fused EP W4A8 Kernel | 4397.09 | **65.628** | 43.40% | 43.75% | 1,340 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 1920.44 | **28.663** | 18.95% | 19.11% | 2,680 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 721.36 | **10.767** | 7.12% | 7.18% | 4,020 |
| CSA2: Core Attention Kernel | 643.52 | **9.605** | 6.35% | 6.40% | 4,355 |
| Indexer: FP8 Dense Logits | 342.45 | **5.111** | 3.38% | 3.41% | 335 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 330.11 | **4.927** | 3.26% | 3.28% | 2,680 |
| mHC: Shifted Post/Pre RMS & Mix | 298.56 | **4.456** | 2.95% | 2.97% | 24,120 |
| Attn Preproc: QA/QB/Compress RoPE | 271.02 | **4.045** | 2.67% | 2.70% | 6,365 |
| Dense FP8: Linear Matmul (util.py:92) | 208.89 | **3.118** | 2.06% | 2.08% | 3,283 |
| CSA2: KV Cache Gather/Publish (SC) | 193.11 | **2.882** | 1.91% | 1.92% | 21,306 |
| MoE: Host/Router/Permute/Scatter | 191.60 | **2.860** | 1.89% | 1.91% | 131,521 |
| Engram: Device Hash/Proj/Prep | 131.89 | **1.968** | 1.30% | 1.31% | 4,288 |
| Indexer: Candidate Gather & TopK (SC/TC) | 111.89 | **1.670** | 1.10% | 1.11% | 6,030 |
| MoE: Combine Kernel | 87.79 | **1.310** | 0.87% | 0.87% | 1,340 |
| Dense FP8: Dynamic W8A8 Act Quant | 85.21 | **1.272** | 0.84% | 0.85% | 9,045 |
| XLA Layout / Copy / Pad / Slice | 69.67 | **1.040** | 0.69% | 0.69% | 275,102 |
| Other XLA Ops | 65.24 | **0.974** | 0.64% | 0.65% | 38,391 |
| SWA: Sliding Window Attention & Cache | 37.02 | **0.552** | 0.37% | 0.37% | 28,073 |
| Dense BF16 GEMM / LM Head | 25.33 | **0.378** | 0.25% | 0.25% | 1,809 |

### 7.2 `prefill_32k` Top-30 HLO Operations (`get_hlo_stats`, `total_self_time_ms_all_records = 21869.11 ms`, `total_records = 35650`)

| # | Trace Name | HLO Op | Occ | Self (ms) | Share (%) | Per-Call (us) | Fusion / Fused With | Source (`file:line`) |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `all-gather` | `all-gather` | 134 | 1185.55 | 2.76% | 8847.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 2 | `all-gather.1` | `all-gather` | 134 | 1146.86 | 2.67% | 8558.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 3 | `all-gather.7` | `all-gather` | 134 | 929.98 | 2.16% | 6940.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 4 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.18` | `custom-call` | 134 | 558.68 | 1.30% | 4169.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 5 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.25` | `custom-call` | 134 | 544.79 | 1.27% | 4065.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.9` | `custom-call` | 134 | 533.57 | 1.24% | 3981.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.6` | `custom-call` | 134 | 522.70 | 1.22% | 3900.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 8 | `fp8_paged_mqa_logits_dense.3` | `custom-call` | 134 | 496.05 | 1.15% | 3701.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.8` | `custom-call` | 134 | 481.57 | 1.12% | 3593.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.14` | `custom-call` | 134 | 470.32 | 1.09% | 3509.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.11` | `custom-call` | 134 | 464.45 | 1.08% | 3466.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.24` | `custom-call` | 134 | 442.24 | 1.03% | 3300.3 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.1` | `custom-call` | 136 | 433.57 | 1.01% | 3188.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 14 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.17` | `custom-call` | 134 | 428.93 | 1.00% | 3201.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.7` | `custom-call` | 134 | 428.00 | 1.00% | 3194.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.16` | `custom-call` | 134 | 421.96 | 0.98% | 3148.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.23` | `custom-call` | 134 | 419.24 | 0.98% | 3128.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.10` | `custom-call` | 134 | 419.03 | 0.97% | 3127.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.20` | `custom-call` | 134 | 404.62 | 0.94% | 3019.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.15` | `custom-call` | 134 | 400.94 | 0.93% | 2992.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.13` | `custom-call` | 136 | 388.04 | 0.90% | 2853.3 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.21` | `custom-call` | 134 | 385.71 | 0.90% | 2878.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.19` | `custom-call` | 134 | 330.47 | 0.77% | 2466.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.22` | `custom-call` | 134 | 329.86 | 0.77% | 2461.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 25 | `fp8_paged_mqa_logits_dense.1` | `custom-call` | 134 | 326.03 | 0.76% | 2433.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 26 | `fp8_paged_mqa_logits_dense.2` | `custom-call` | 134 | 325.71 | 0.76% | 2430.7 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 27 | `all-gather.27.cloned.1.call-done.refs_11_` | `call-done` | 136 | 88.04 | 0.20% | 647.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` |
| 28 | `all-gather.19.cloned.1.call-done.refs_11_` | `call-done` | 134 | 74.75 | 0.17% | 557.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` |
| 29 | `all-gather.17.cloned.1.call-done.refs_11_` | `call-done` | 134 | 74.74 | 0.17% | 557.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` |
| 30 | `all-gather.21.cloned.1.call-done.refs_11_` | `call-done` | 134 | 74.72 | 0.17% | 557.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` |

### 7.3 `prefill_32k` Distinct Custom-Call & Offload Kernels (`call_shapes` with Exact HLO Layouts)

| Representative Op | HLO Op | Per-Call (us) | Source (`file:line`) | Operand Shapes (with `{layout}`) | Output Shapes (with `{layout}`) |
|---|---|---:|---|---|---|
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.18` | `custom-call` | 4169.3 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` | `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}` (+13 more; full list in JSON) | `f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[869,128]{1,0:T(8,128)}`, `f8e4m3fn[197120,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[1590,128]{1,0:T(8,128)}` |
| `fp8_paged_mqa_logits_dense.1` | `custom-call` | 1709.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` | `s32[49]{0:T(128)}`, `s32[2048]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[2048,32,128]{2,1,0:T(32,128)(4,1)}` (+4 more; full list in JSON) | `f32[2048,65536]{1,0:T(8,128)}` |
| `all-gather.27.cloned.1.call-done.refs_11_` | `call-done` | 647.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` | `((f8e4m3fn[2048,40,128]{2,1,0:T(8,128)(4,1)}), f8e4m3fn[32768,40,128]{2,1,0:T(8,128)(4,1)})` | `f8e4m3fn[32768,40,128]{2,1,0:T(8,128)(4,1)}` |
| `csa2.1.x` | `custom-call` | 441.2 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1036` | `s32[49]{0:T(128)S(1)}`, `s32[2048]{0:T(1024)S(1)}`, `s32[2048]{0:T(1024)S(1)}`, `s32[37,48]{1,0:T(8,128)S(1)}` (+6 more; full list in JSON) | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` |
| `block_topk.call-done` | `call-done` | 442.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/block_topk.py:380` | `((f32[2048,65536]{1,0:T(8,128)}, s32[2048]{0:T(1024)}), s32[2048,512]{1,0:T(8,128)})` | `s32[2048,512]{1,0:T(8,128)}` |
| `fused_output_projection.2.refs_0_` | `custom-call` | 219.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[2048,5120]{1,0:T(8,128)(2,1)}` |
| `qb_rope_t512_h16_s8.1.q_hbm` | `custom-call` | 143.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[2048,64]{1,0:T(8,128)}` | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` |
| `_post_pre_rms_jax.50` | `custom-call` | 91.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/mhc/shifted_post_pre_rms.py:442` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `bf16[2048,20480]{1,0:T(8,128)(2,1)}`, `f32[4,2048]{1,0:T(4,128)S(1)}`, `f32[4,4,2048]{2,1,0:T(4,128)S(1)}` (+3 more; full list in JSON) | `bf16[2048,20480]{1,0:T(8,128)(2,1)}`, `bf16[2048,5120]{1,0:T(16,128)(2,1)}`, `f32[24,2048]{1,0:T(8,128)S(1)}`, `f32[1,2048]{1,0:T(1,128)S(1)}` |
| `moe_v2_combine_t2048_k6_b64.1` | `custom-call` | 65.5 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2784` | `s32[12288]{0:T(1024)}`, `f32[12288]{0:T(1024)}`, `f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}` | `bf16[2048,5120]{1,0:T(16,128)(2,1)}` |
| `csa2_banked_word_scale_gather.call-done.6` | `call-done` | 62.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/cache.py:374` | `((s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, f32[33423360]{0:T(8)L(1024)}, f32[33423360]{0:T(8)L(1024)}, s32[2048,128]{1,0:T(8)L(1024)}, /*index=5*/f32[2048]{0:T(8)L(1024)}, s32[65536]{0:T(8)L(1024)}), (s32[65536,128]{1,0:T(8)L(1024)}, f32[65536]{0:T(8)L(1024)}))` | `s32[65536,128]{1,0:T(8)L(1024)}`, `f32[65536]{0:T(8)L(1024)}` |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g8_c128_nb2_i3_lhscache32.3` | `custom-call` | 60.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` | `s32[8,16]{1,0:T(8,128)}`, `s32[8,16]{1,0:T(8,128)}`, `s32[8,16]{1,0:T(8,128)}`, `s32[8,16]{1,0:T(8,128)}` (+13 more; full list in JSON) | `f8e4m3fn[248,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[259,128]{1,0:T(8,128)}`, `f8e4m3fn[2176,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[35,128]{1,0:T(8,128)}` |
| `compress_rope_ratio2_t512_c512.2` | `custom-call` | 41.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `s32[4096]{0:T(1024)S(1)}`, `s32[5]{0:T(128)S(1)}`, `s32[4096]{0:T(1024)S(1)}`, `s32[5]{0:T(128)S(1)}` (+8 more; full list in JSON) | `bf16[2048,512]{1,0:T(16,128)(2,1)}`, `s32[2048,128]{1,0:T(8,128)}`, `f32[2048,1]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) |
| `qa_rope_t512.1` | `custom-call` | 38.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `bf16[2048,512]{1,0:T(8,128)(2,1)S(1)}` |
| `all_gather.17.refs_11_` | `all-gather` | 29.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1205` | `f8e4m3fn[40,40,128]{2,1,0:T(8,128)(4,1)S(1)}` | `f8e4m3fn[640,40,128]{2,1,0:T(8,128)(4,1)}` |
| `fused_output_projection.5` | `custom-call` | 26.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[40,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[48,5120]{1,0:T(8,128)(2,1)}` |
| `compress_rope_ratio1_t256_c256.1` | `custom-call` | 22.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `bf16[5120,512]{1,0:T(8,128)(2,1)}`, `bf16[512]{0:T(512)(128)(2,1)S(1)}`, `s32[2048,1]{1,0:T(8,128)S(1)}` (+2 more; full list in JSON) | `bf16[2048,512]{1,0:T(16,128)(2,1)}`, `s32[2048,128]{1,0:T(8,128)}`, `f32[2048,1]{1,0:T(8,128)S(1)}` |
| `fused_output_projection.23.xh` | `custom-call` | 26.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[16,5120]{1,0:T(8,128)(2,1)}` |
| `publish_swa_word_pool.call-done.2` | `call-done` | 27.9 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/paged_swa.py:284` | `((s32[8192]{0:T(8)L(1024)}, s32[8192,128]{1,0:T(8)L(1024)}, s32[8192,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}), (s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}))` | `s32[33423360,128]{1,0:T(8)L(1024)}`, `s32[33423360,128]{1,0:T(8)L(1024)}` |
| `qb_rope_t32_h16_s8.28.q_hbm` | `custom-call` | 22.2 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[32,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[32,64]{1,0:T(8,128)}` | `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}` |
| `qb_rope_t64_h16_s8.3.q_hbm` | `custom-call` | 16.9 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[64,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[64,64]{1,0:T(8,128)}` | `bf16[40,64,512]{2,1,0:T(8,128)(2,1)}` |
| `csa2_publish_words_scales.call-done.1` | `call-done` | 15.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/cache.py:499` | `((s32[2048]{0:T(8)L(1024)}, s32[2048,128]{1,0:T(8)L(1024)}, f32[2048]{0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, /*index=5*/f32[33423360]{0:T(8)L(1024)}, f32[33423360]{0:T(8)L(1024)}), (s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, f32[33423360]{0:T(8)L(1024)}, f32[33423360]{0:T(8)L(1024)}))` | `s32[33423360,128]{1,0:T(8)L(1024)}`, `s32[33423360,128]{1,0:T(8)L(1024)}`, `f32[33423360]{0:T(8)L(1024)}`, `f32[33423360]{0:T(8)L(1024)}` |
| `qa_rope_t256_kv.4` | `custom-call` | 20.9 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[512]{0:T(512)S(1)}`, `bf16[512]{0:T(512)(128)(2,1)S(1)}` (+1 more; full list in JSON) | `bf16[2048,512]{1,0:T(8,128)(2,1)S(1)}` |
| `scatter_offload_async_done.15` | `call-done` | 13.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1125` | `((s32[197248]{0:T(1024)}, s32[196608]{0:T(1024)}, s32[196608]{0:T(1024)}), s32[197248]{0:T(1024)})` | `s32[197248]{0:T(1024)}` |
| `sc_ragged_gather_v2.call-done` | `call-done` | 11.3 | `vllm_torchtpu/kernels/sparse_core/ragged_gather_v2.py:266` | `((s32[1]{0:T(128)}, s32[1]{0:T(128)}, f32[65536,128]{1,0:T(8,128)}, s32[512]{0:T(512)}), f32[512,128]{1,0:T(8,128)})` | `f32[512,128]{1,0:T(8,128)}` |
| `compress_rope_ratio2_t16_c256.1` | `custom-call` | 21.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `s32[32]{0:T(128)S(1)}`, `s32[2]{0:T(128)S(1)}`, `s32[32]{0:T(128)S(1)}`, `s32[2]{0:T(128)S(1)}` (+8 more; full list in JSON) | `bf16[16,512]{1,0:T(16,128)(2,1)S(1)}`, `s32[16,128]{1,0:T(8,128)S(1)}`, `f32[16,1]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) |
| `paged_mqa_candidate_gather_direct.call-done` | `call-done` | 57.9 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/candidates.py:1034` | `((s32[33423360,128]{1,0:T(8)L(1024)}, s32[33423360,128]{1,0:T(8)L(1024)}, s32[12288,64]{1,0:T(8)L(1024)}, s32[16]{0:T(8)L(128)}), s32[1622016,128]{1,0:T(8)L(1024)})` | `s32[1622016,128]{1,0:T(8)L(1024)}` |

---

## 8. Ranked Bottleneck Levers by Phase & Concrete `ablation-sc-offload-b128` Action Plan

### 8.1 Per-Phase Ranked Levers (Biggest First by Wall Step Share)

#### `decode_c16` (Pure Decode `enc16_dec16`, `21.87 ms` Wall Step, `tau = 3.574` → `6.12 ms/tok`)
| Rank | Kind | Share (% Wall) | Phase | Source Tool | Summary & Next Step |
|---:|---|---:|---|---|---|
| 1 | `host-critical-path` | **27.3%** | `decode` | `query_events_db` | Although cross-host Gloo Engram (gloo:all_gather/all_to_all) was 100% eliminated, the fast 15.32 ms bucket-16 DSpark step drains the TPU queue behind the ~21 ms host Python loop (_dp_coordinated_step gloo:all_reduce 3.91 ms + sample_tokens/propose 4.04 ms + ced.py coordinate_decoder_replay 2.39 ms + _prepare_inputs 1.75 ms + L0->L1 Engram wait 0.80 ms), stalling 5.967 ms p50 across 8 tiny pre-step XLA modules. **Next:** Fuse the 7 tiny pre-step prologue XLA modules (constant_pad_nd, subtract_rejected, attention_metadata, substitute_placeholder, extract_draft, embedding, engram_hash) into one compiled graph, move DP step / CED replay coordination off CPU Gloo (or halve ranks via DP=8/TP=2), and prefetch L1 Engram during the prior step's DSpark draft. |
| 2 | `kernel-block` | **15.3%** | `decode` | `query_events_db, get_hlo_stats` | 40L fused EP W4A8 MoE Pallas kernel consumes 3.171 ms/step (1.564 ms ENC + 1.607 ms DEC, ~79-80 us/layer) + 0.176 ms in DSpark 3L = 3.347 ms/step at bucket-16 decode; source_file omitted because server files under /dev/shm/vllm-torchtpu-dsv41/src/ are remote and no running server was provided. **Next:** Capture an LLO trace (--xla_xprof_register_llo_debug_info=true) to inspect bucket-16 HBM weight-read efficiency in fused_ep_moe_v2 and evaluate DP=8/TP=2/EP=16 (agentx-dp8-ep-dspark) to halve non-MoE replicated weight reads. |
| 3 | `exposed-collective` | **8.3%** | `decode` | `query_events_db, get_hlo_stats` | 40L EP metadata all-gather (0.884 ms/step) + 40L TensorCore-synchronous FP8 activation all_gather.*.refs_11_ (0.808 ms/step) + DSpark 3L collectives (0.131 ms/step) = 1.823 ms/step exposed on TC. **Next:** Switch from DP=16/TP=1 to true DP=8/TP=2/EP=16 to halve DP rank count and cut metadata barrier variance while keeping bucket-16 activation all-gathers on TC (below SparseCore's ~13.5 us launch floor). |
| 4 | `kernel-block` | **7.7%** | `decode` | `query_events_db, get_hlo_stats` | DSpark 3L draft + context prep (1.684 ms/step: Draft LM Head bf16[40,129280] 0.528 ms + 5x Markov sampler 0.155 ms + 3L g8 MoE 0.176 ms + attn/collectives) plus Target LM Head (0.497 ms) = 2.181 ms/step (Draft alone = 7.7% wall); source_file omitted (remote server pod). **Next:** Shard Target and Draft LM Head weights across intra-chip TP=2 (600 GB/s D2D under DP=8/TP=2) to cut LM head HBM reads in half (~0.51 ms/step savings) and shrink DSpark draft bucket from 40/48 tokens to exact active 2*5=10 tokens. |
| 5 | `sharding-overhead` | **6.1%** | `decode` | `query_events_db` | Unfused MoE host/router/permute/scatter ops across 40L + 3L DSpark (356K tiny events) consume 1.334 ms/step (6.1% wall), plus 1.054 ms/step in 40L replicated CSA2 fused_output_projection and 1.010 ms/step in QA/QB RoPE. **Next:** Enable true TP=2 head/output-projection sharding via DP=8/TP=2/EP=16 (halving replicated output_projection, RoPE, and dense FP8 weight reads) and fuse MoE router/scatter epilogues. |
| 6 | `kernel-block` | **4.8%** | `decode` | `query_events_db` | 40L CSA2 fused output projection (wo_a/wo_b) Pallas kernel takes 1.054 ms/step (0.526 ms ENC + 0.528 ms DEC, ~26.4 us/layer) with replicated TP=1 weights; source_file omitted (remote server pod). **Next:** Switch to DP=8/TP=2/EP=16 so intra-chip TP=2 halves output_projection weight HBM reads per TensorCore. |

#### `decode_c256` (Steady-State Decode `enc192_dec192`, `35.46 ms` Wall Step, `tau = 1.000` → `35.46 ms/tok`)
| Rank | Kind | Share (% Wall) | Phase | Source Tool | Summary & Next Step |
|---:|---|---:|---|---|---|
| 1 | `other` | **32.6%** | `decode` | `query_events_db, get_hlo_stats, get_hlo_text` | CRITICAL: Empirical DSpark acceptance collapsed to tau = 1.000 tokens/step (0/5 draft tokens accepted across 177/177 consecutive steps on rank0, 179/179 on rank1, 178/178 on rank2), making effective TPOT 35.46 ms/tok (1.29x slower than baseline k=1) while triggering --swa-bounded-replay to double active Encoder L0-19 tokens (~192 vs ~96 in Decoder), causing +4.093 ms/step Encoder MoE bloat (7.828 vs 3.735 ms), +1.7 ms/step Encoder indexer/barrier bloat, and bucket 96->192 overflow. **Next:** URGENT ablation-sc-offload-b128 gate: Diagnose why decode_c256 had 0.0% DSpark acceptance (check benchmark prompt vs DSpark bucket-160/192 & --swa-bounded-replay verify positions and why DSpark L3 MoE ran in 18.8 us vs L1/L2 110/100 us), add intermediate compile buckets [64, 96, 128, 144, 192], and bound/eliminate Encoder replay overhead. Restoring tau~3.5 + bucket 96/128 cuts effective TPOT ~4.4x-5.5x (35.46 -> ~6.5-8.0 ms/tok). |
| 2 | `kernel-block` | **32.6%** | `decode` | `query_events_db, get_hlo_stats` | 40L fused EP W4A8 MoE Pallas kernel consumes 11.563 ms/step (7.828 ms in Encoder L0-19 at 391 us/L vs 3.735 ms in Decoder L20-39 at 187 us/L — 2.10x Encoder bloat from replay/bucket-192 tokens); source_file omitted (remote server pod). **Next:** Eliminate Encoder 2x token bloat from rejected-token SWA replay / bucket-192 padding (immediately recovers ~4.1 ms/step in Encoder MoE) and capture an LLO trace (--xla_xprof_register_llo_debug_info=true) for fused_ep_moe_v2. |
| 3 | `exposed-collective` | **17.5%** | `decode` | `query_events_db, get_hlo_stats, get_utilization_viewer` | ALL 43 FP8 activation all_gather.*.refs_11_ (40L backbone f8e4m3fn[3072,40,128] = 15.0 MiB gathered at 97 us/L = 3.874 ms + 3L DSpark 12.5 MiB = 0.247 ms -> 4.121 ms/step) run 100% synchronously on TensorCore while SparseCore sits 99.38% idle (SC Vector Issue = 0.62%), plus 2.099 ms/step in metadata all-gathers (incl. 1.29 ms cross-DP 14-vs-16-req indexer straggler barriers). **Next:** Enable SparseCore async collective offload for decode buckets >= 96 (15.0 MiB gathered easily amortizes SC launch cost, targeting ~2.0-3.0 ms/step overlap) and switch to true DP=8/TP=2/EP=16 to halve DP skew in metadata barriers. |
| 4 | `kernel-block` | **6.6%** | `decode` | `query_events_db, get_hlo_stats` | DSpark 3L draft + context prep consumes 2.355 ms/step (6.6% wall: Draft LM Head bf16[160,129280] 0.561 ms, 5x sampler 0.250 ms, 3L all_gather 0.247 ms, 3L g8 MoE 0.229 ms, as_strided.17 bf16[32,646400] copy 0.113 ms, plus Target LM Head 0.564 ms); source_file omitted (remote server pod). **Next:** Investigate DSpark L3 MoE (18.8 us vs L1/L2 110/100 us) & tau=1.000 rejection; shard Draft & Target LM heads via intra-chip TP=2 (saving ~0.55 ms/step) and fuse dspark.py:615 as_strided.17 + 5x sampler. |
| 5 | `sharding-overhead` | **6.3%** | `decode` | `query_events_db` | Unfused MoE host/router/permute/scatter ops across 40L + 3L DSpark (458K events) consume 2.234 ms/step (6.3% wall), alongside replicated TP=1 CSA2 attention (1.796 ms), RoPE (1.275 ms), and output_projection (1.217 ms). **Next:** Move from DP=16/TP=1 to true DP=8/TP=2/EP=16 (halving replicated attention, output_projection, RoPE, and dense FP8 linear weight reads) and fuse MoE router/scatter dispatch epilogues. |
| 6 | `host-critical-path` | **5.5%** | `decode` | `query_events_db` | Cross-host Gloo Engram stall was eliminated (down 72.6% from 7.07 ms in baseline to 1.937 ms p50; active duty cycle jumped to 94.69%), leaving only 1.773 ms p50 exposed strictly between ENC_L0 (0.793 ms) and ENC_L1_13 while local /dev/shm L1 Engram staging (_stage_engram_layers 0.73 ms + dispatch 0.76 ms) completes. **Next:** Kick off L1 host Engram hash/gather/H2D asynchronously during the prior step's LM Head + DSpark Draft (2.80 ms window) so L1 Engram is ready before ENC_L0 finishes, pushing decode_c256 active duty cycle from 94.7% toward ~99%. |
| 7 | `kernel-block` | **5.1%** | `decode` | `query_events_db, get_hlo_stats, get_hlo_text` | 40L CSA2 core attention (1.796 ms) + SC KV cache gather (0.805 ms) + 4x FP8 dense/sparse indexer logits (1.379 ms on rank0; up to 2.25 ms on 16-req rank2) run on 2x-padded bucket 192 with replicated TP=1 heads; source_file omitted (remote server pod). **Next:** Eliminate bucket 96->192 overflow (add bucket 128/144 + fix replay token doubling) and enable true DP=8/TP=2 head sharding to halve per-device CSA2 and dense indexer cost. |

#### `prefill_32k` (Pure 20L CED Prefill `enc2048_decNone`, `150.02 ms` Wall Chunk)
| Rank | Kind | Share (% Wall) | Phase | Source Tool | Summary & Next Step |
|---:|---|---:|---|---|---|
| 1 | `kernel-block` | **43.7%** | `prefill` | `query_events_db, get_hlo_stats, get_utilization_viewer` | 20L CED fused EP W4A8 MoE Pallas kernel consumes 65.628 ms/chunk (43.4% device / 43.7% of 150.02 ms wall chunk; 3.28 ms/layer — ~2.16x above 20L SoL with active HW MXU ~16.9%); source_file omitted (remote server pod). **Next:** Capture an LLO trace (LIBTPU_INIT_ARGS='--xla_xprof_register_llo_debug_info=true', without custom-call tracing) to isolate block-32 VPU dequantization vs intra-kernel EP collect stalls in fused_ep_moe_v2, and evaluate coarse/per-channel requantization. |
| 2 | `load-imbalance` | **19.1%** | `prefill` | `query_events_db, get_hlo_stats` | 3 Encoder indexer-layer metadata all-gather barriers (L2 all-gather.1 = 9.32 ms, L8 all-gather.7 = 8.98 ms, L14 all-gather = 9.55 ms -> 27.86 ms/chunk, 28.66 ms/chunk total metadata AG) stall rank0 for 19.1% of the 150 ms CED chunk because DP=16 (TP=1) is still active at C=8 (verified on rank2: active 32K prompt hits 13.08 ms/layer in fp8_paged_mqa_logits_dense while idle/finished rank0 waits in all-gather). **Next:** Actually launch true DP=8 / TP=2 / EP=16 (--data-parallel-size 8 --tensor-parallel-size 2; optimized kept DP=16/TP=1 despite --model-plan-profile agentx-dp8-ep-dspark): fills 8/8 DP ranks at C=8 and uses 600 GB/s intra-chip TP=2 to halve per-device 32K dense indexer time, targeting -20 to -28 ms/chunk (~15-19% TTFT reduction). |
| 3 | `exposed-collective` | **7.2%** | `prefill` | `query_events_db, get_hlo_stats, analyze_async_overlap` | 20L SparseCore-offloaded FP8 activation all-gather.*.cloned.1.call-done exposes 10.767 ms/chunk on TC (0.555 ms exposed per 0.809 ms SC call = 31% hidden / 69% exposed). **Next:** Hoist/pipeline SparseCore FP8 activation all-gather start earlier against preceding attention/norm compute to raise overlap from 31% toward 70%+ (~4-6 ms/chunk savings). |
| 4 | `kernel-block` | **6.4%** | `prefill` | `query_events_db, get_hlo_stats` | 20L CSA2 core attention (9.605 ms/chunk) + SparseCore banked KV gather/publish (2.882 ms/chunk) = 12.487 ms/chunk (8.3% wall, core CSA2 = 6.4% wall) with replicated TP=1 heads; source_file omitted (remote server pod). **Next:** Switch to true DP=8/TP=2/EP=16 so intra-chip TP=2 splits 64 Q heads -> 32 heads/device, cutting CSA2 attention and output_projection compute in half (~7 ms/chunk). |
| 5 | `kernel-block` | **4.5%** | `prefill` | `query_events_db, get_hlo_stats` | 3 Encoder DSA2 FP8 dense indexers (L2, L8, L14) consume 5.111 ms/chunk on rank0 (up to 14.22 ms avg / 33 ms peak on active 32K prompt rank2) + 1.670 ms/chunk block_topk = 6.781 ms/chunk (4.5% rank0 wall; up to 20% on straggler rank); source_file omitted (remote server pod). **Next:** Enable true DP=8/TP=2/EP=16 to split indexer heads across TP=2 (cutting the 13.08 ms peak dense logits straggler time in half) and align chunk scheduling across active prompts. |
| 6 | `kernel-block` | **3.3%** | `prefill` | `query_events_db` | 20L CSA2 fused output projection (4.927 ms/chunk, 3.3% wall) + 20L mHC shifted_post_pre_rms (4.456 ms) + QA/QB/compress RoPE (4.045 ms) + dense FP8 matmul/quant (4.390 ms, incl. 1.272 ms W8A8 util.py:316/326 quant); source_file omitted (remote server pod). **Next:** True TP=2 under DP=8/TP=2 halves output_projection and dense FP8 linear FLOPs per device, and fusing util.py:316/326 dynamic FP8 quant epilogues saves ~1.27 ms/chunk. |

### 8.2 Concrete `ablation-sc-offload-b128` Optimization Roadmap (Prioritized by Measured Impact)

| Priority | Optimization Lever for `ablation-sc-offload-b128` | Exact Measured `optimized` Cost Targeted | Expected Impact (Inferred + Modeled) | Verification Gate |
|---:|---|---|---|---|
| **P0** | **Fix `decode_c256` `tau = 1.000` Rejection & `--swa-bounded-replay` Encoder 2× Bloat + Bucket Alignment (`[16,32,64,96,128,144,192,288,2048]`)** | `decode_c256` `tau = 1.000` (`0%` accept over 177–179 steps) + **`+4.09 ms/step`** Encoder MoE bloat (`7.83` vs `3.74 ms`) + `+1.7 ms/step` Encoder indexer bloat + bucket `96 → 192` padding | **4.4×–5.5× effective TPOT speedup at `C=256`** (`35.46 ms/tok → ~6.5–8.0 ms/tok` if `tau ~ 3.5` restored and verify lands in bucket `96/128` at `~23–28 ms/step`) | Audit benchmark prompt vs DSpark bucket-160/192 & `--swa-bounded-replay` verify positions + DSpark L3 MoE (`18.8 us`); verify `tau >= 3.0` at `C=256` + `gsm8k`/needle parity. |
| **P1** | **True `DP=8 / TP=2 / EP=16` Sharding (`--data-parallel-size 8 --tensor-parallel-size 2`)** | Verified `optimized` stayed on `DP=16/TP=1`: **`27.86 ms/chunk`** (`19.1%` wall) `C=8<DP=16` prefill straggler barriers + **`2.05 ms/step`** `decode_c256` metadata barrier skew + replicated `CSA2/output_proj/RoPE/LM head` (`5.0 ms` decode_c256, `24 ms` prefill) | **-20 to -28 ms/chunk (`-15% to -19%` 32K TTFT → `~1.95–2.10 s`)** and **-12% to -18% decode device latency** (halves dense indexer, CSA2, output_proj, and Target/Draft LM heads via `600 GB/s` intra-chip D2D `TP=2`, while filling 8/8 DP ranks at `C=8`) | Confirm HLO shows `H_q=32` (`TP=2`) and `all-gather s32[8,...]` (`DP=8`) while keeping `g24` (`EP=16`); verify intra-chip D2D TP all-reduce overhead stays `< 1.0 ms/step`. |
| **P2** | **SparseCore Async Collective Offload for Decode Activation All-Gathers (`bucket >= 96`) + Prefill SC Overlap Tuning** | **`4.121 ms/step`** (`11.6%` wall) in `decode_c256` (43× un-offloaded TC `all_gather.*.refs_11_`, `15.0 MiB` gathered; SC `99.4%` idle) + **`10.77 ms/chunk`** (`7.2%` wall) exposed SC all-gathers in `prefill_32k` (`31%` overlap) | **`-2.0 to -3.0 ms/step` (`-6% to -9%`) on `decode_c256`** and **`-4 to -6 ms/chunk` (`-3% to -4%`) on `prefill_32k`** | Threshold offload to `bucket >= 96` (`>= 5 MiB` gathered) so bucket-16 does not hit SparseCore launch floor (~13.5 us). |
| **P3** | **Host Prologue Graph Fusion + Async L1 Engram Prefetch Behind Prior Step's DSpark Draft** | **`5.97 ms/step`** (`27.3%` wall) host queue-drain stalls across 8 tiny pre-step XLA modules in `decode_c16` (`_dp_coordinated_step` `3.91 ms`, `coordinate_decoder_replay` `2.39 ms`); **`1.77 ms/step`** (`5.0%` wall) `L0→L1` Engram gap in `decode_c256` | **`-3.5 to -4.5 ms/step` (`-16% to -21%` wall) on `decode_c16`** (`6.12 → ~4.9 ms/tok`) and **`-1.5 ms/step` (`-4.2%` wall) on `decode_c256`** (pushing active duty cycle to `~99%`) | Fuse the 7 tiny prologue modules into 1 graph; move DP/CED step sync off CPU Gloo (halved automatically by `DP=8`); overlap L1 Engram gather with prior `LM_HEAD + DSPARK_DRAFT` (`2.80 ms`). |
| **P4** | **LLO-Guided `fused_ep_moe_v2` Kernel Tuning + `TPU_FP8_LINEAR_W8A16_MAX_ROWS=128`** | **`65.63 ms/chunk`** (`43.7%` wall, ~2.16× SoL) in `prefill_32k` (`LLO_DATA_ABSENT`) + `0.175 ms/step` W8A8 quant on `decode_c256` (`192 > 64`) | Targets the **2.16×** prefill MoE kernel gap (coarse/per-channel requantization + intra-kernel EP collect overlap) and eliminates W8A8 quant on buckets `<= 128` (below `156.3` ridge) | Capture one trace with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` (no custom-call tracing) to run `get_llo_analysis` / `get_llo_static_analysis`. |

---

## 9. Saved Raw XProf Artifacts

All raw XProf CLI outputs, DuckDB Events DB SQL query outputs, full untruncated HLO module texts, sibling rank checks, and the schema-validated structured `profiling-result` JSON are archived under:
- `<xprof-tool-artifact>`
  - Per-phase XProf JSONs & HLO texts: `optimized-ced-dspark-pc/{decode_c16,decode_c256,prefill_32k}/`
  - Sibling rank verification (`decode_c16/rank1`, `decode_c256/rank1`, `decode_c256/rank2`, `prefill_32k/rank2`): `optimized-ced-dspark-pc/sibling_ranks/`
  - Structured `profiling-result` JSON: `<xprof-tool-artifact>`
- Authoritative Profiling Report (requested `report_path`): `<xprof-tool-artifact>`
