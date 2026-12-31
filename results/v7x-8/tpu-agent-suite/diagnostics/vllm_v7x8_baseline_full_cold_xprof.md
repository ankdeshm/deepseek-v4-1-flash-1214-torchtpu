# DeepSeek-V4.1-Flash-1214 on Cloud TPU v7x-8 — 3-Phase Full-Slice 16/16 DP Baseline XProf Diagnostics Report (`baseline-full-cold`)

**Profiler Version:** `xprof 2.24.4` (`python3 -m xprof.cli.xprof_cli`)  
**Session Run ID:** `<run-id>` *(Note: request passed `run_id = <run-id>` which had no directory and a `report_path` outside the session artifact root; all outputs were written strictly under `<xprof-tool-artifact>`.)*  
**Configuration Under Test (`baseline-full-cold`):** DeepSeek-V4.1-Flash-1214 (`DeepseekV41ForCausalLM`, 552.15B backbone + 196.61B Engram) on stock `vllm-torchtpu` over Cloud TPU `v7x-8` (`2x2x2` = 8 physical chips / 16 logical TensorCore devices, 2 `tpu7x-standard-4t` hosts). Baseline settings: stock `--execution full` (monolithic 40-layer forward for both prefill and decode), no prefix caching, no DSpark (`k = 1`), FP8 Main KV / BF16 SWA KV, `DP=16 / EP=16 / TP=1`, Internal DPLB, Layer 0/1 HBM Engram + Layer 14 cross-host Gloo Engram, `max_num_seqs = 64` (compiled buckets `[16, 64, 512, 2048]`).  
**Observed Sharding & Engram Placement Ground Truth (Measured from HLO):**
- **`DP=16 / EP=16 / TP=1`:** Verified directly from compiled HLO (`g24` = `384/16 = 24` local FP4 experts/device `f4e2m1fn[24,5120,5120]`, 16-way EP `all-gather` `s32[1,1,N] -> s32[16,1,N]` and `f8e4m3fn[T,40,128] -> f8e4m3fn[16*T,40,128]`, full `H_q = 64` Q heads `bf16[T,64,512]`, and replicated `bf16[129280,5120]` LM head).
- **Layer 0/1 HBM Engram (`engram_hbm.py:215-239`):** Confirmed HBM-resident table `u8[48001319,256]` + scale `u8[48001319,8]` (`~11.8 GiB/device`), sharded 8-way via device `all-to-all` (`s32[8,1,384]` / `s32[8,1,1536]` / `s32[8,2048,24]`), executing on-device in only `~0.03 ms/step` (decode) / `~0.35 ms/chunk` (prefill) while raising peak HBM to **`85.18–85.28 GiB` (`89.9%–90.0%`)** (`+8.2 GiB` vs `optimized-ced-dspark-pc`).
- **Layer 14 Cross-Host Gloo Engram (`host_engram.py` / `model.py:545,724`):** Runs **synchronously on CPU before the monolithic 40-layer backbone** on every step (`hash_on_host` + `gloo:all_gather` + `engram::gather_weight_scale` + `gloo:all_to_all` + `engram::h2d_wait`), directly stalling TPU execution for **`4.72 ms/step`** (`decode_c16`), **`5.07 ms/step`** (`decode_c256`), and **`26.79 ms/chunk`** (`prefill_32k`).

**Primary Traces Read (Measured):**
- `decode_c16`: `vllm_baseline-full-cold/decode_c16/gke-tpu-node.xplane.pb` (`548.4 MiB`, read in `98s`); sibling `rank1` verified host-only.
- `decode_c256`: `vllm_baseline-full-cold/decode_c256/rank0_gke-tpu-node.xplane.pb` (`688.1 MiB`, read in `120s`); sibling `rank2`, `rank4`, `rank6` verified across all 4 Host-0 chips (`8/16` TensorCores, `<1.3%` chip-to-chip skew); `rank1` verified host-only.
- `prefill_32k`: `vllm_baseline-full-cold/prefill_32k/gke-tpu-node.xplane.pb` (`647.0 MiB`, read in `104s`); sibling `rank1` verified host-only.

**Comparison References:** Measured `optimized-ced-dspark-pc` (`vllm_v7x8_optimized_ced_dspark_xprof.md`) and modeled `v7x-8` SoL floor (`deepseek_v41_flash_v7x8_roofline.md`).

> **Measured vs. Inferred Separation:** Every timing, event count, tensor shape/layout, HBM usage, HW performance counter, and host gap below for `baseline-full-cold` is **directly measured** from these `.xplane.pb` traces by `xprof 2.24.4`. `optimized-ced-dspark-pc` comparison numbers are cited from `vllm_v7x8_optimized_ced_dspark_xprof.md`. SoL floors are **modeled** from `deepseek_v41_flash_v7x8_roofline.md`. Active-window counter scaling, root-cause attributions, bottleneck labels, and next-step recommendations are **inferred** from the measured data.

---

## 1. Executive Headline: Full-Slice `baseline-full-cold` Baseline vs. `optimized-ced-dspark-pc` & Modeled SoL

| Metric | `decode_c16` (`ISL=512/OSL=192, C=16`) | `decode_c256` (`ISL=512/OSL=192, C=256`) | `prefill_32k` (`ISL=32K/OSL=16, C=8`) | Provenance |
|---|---:|---:|---:|---|
| Primary Active Step Kind (Compiled Bucket) | Monolithic 40L bucket **`16`** (`n=127`, `k=1`) + 2 prefill (`2048`) | Monolithic 40L bucket **`64`** (`n=119`, `16 reqs -> 4x pad`, `k=1`) + 5 prefill (`2048`) + 1 (`512`) | Monolithic 40L bucket **`2048`** (`n=46`, full 40L) + 2 (`512`) + 1 (`16`) | Measured (`query_events_db`, `get_hlo_text`) |
| Observed Sharding (HLO) | `DP=16 / EP=16 / TP=1` (`g24`, `H_q=64`) | `DP=16 / EP=16 / TP=1` (`g24`, `H_q=64`) | `DP=16 / EP=16 / TP=1` (`g24`, `H_q=64`) | Measured (`get_hlo_text`) |
| **Measured Device Step / Chunk Time (p50)** | **11.689 ms** (`11.103` 40L + `0.498` LMH + `0.067` aux; active-req steps `11.423 ms`) | **19.220 ms** (`18.690` 40L + `0.494` LMH + `0.035` aux; `rank0/2/4/6` `18.69–18.92 ms`) | **300.805 ms** (`299.977` 40L + `0.504` LMH + `0.274` aux; `avg = 293.92 ms`) | Measured (`query_events_db`) |
| `optimized-ced-dspark-pc` Device Time (p50) | `15.32 ms` (40L verify + 3L DSpark `K=5`) | `33.56 ms` (bucket 192 + SWA replay + DSpark) | `149.94 ms` (**20L CED**, `2.01x` faster dev) | Cited (`optimized` report) |
| **Measured Active Host/Gloo/Engram Gap (p50)** | **8.177 ms** (**40.7%** wall; `4.722` Gloo Engram + `2.064` DP loop; active-req steps `6.162 ms`) | **6.723 ms** (**25.8%** wall; `5.072` Gloo Engram + `1.016` pre-embed + `0.540` dispatch) | **28.980 ms** (**8.8%** wall; `26.786` Gloo Engram + `1.902` pre-embed + `1.029` dispatch) | Measured (`query_events_db`) |
| `optimized-ced-dspark-pc` Host/Idle Gap (p50) | `5.97 ms` (`-27%` vs this baseline; Python loop-bound) | `1.94 ms` (**`-71.1%`** vs this baseline) | `0.083 ms` (**`-99.7%`** vs this baseline) | Cited (`optimized` report) |
| **Measured Wall Step / Chunk Time (p50)** | **20.085 ms/step** (`avg 21.81 ms`; active-req `17.773 ms`, dummy-DP `20.590 ms`) | **26.030 ms/step** (`avg 26.085 ms`; `k=1` -> **26.03 ms/tok** eff. TPOT) | **329.430 ms/chunk** (`avg 320.855 ms`; **~5,271 ms** 32K TTFT = `16 × 329.43 ms`) | Measured (`query_events_db`) |
| `optimized-ced-dspark-pc` Wall Eff. TPOT / 32K TTFT | `6.12 ms/tok` (`tau=3.574`; **3.28x** faster vs `20.09 ms`, **2.90x** vs `17.77 ms` active) | `35.46 ms/tok` (`tau=1.000` regression; **`baseline` is 1.36x faster!**) | `~2,400 ms` 32K TTFT (`150.02 ms/chunk`; **2.20x** faster than `baseline`) | Cited (`optimized` report) |
| Modeled v7x-8 SoL Floor (`DP=16/EP=16`, `k=1` / 40L) | `3.82 ms/tok` (`k=1` HBM-bound) | `8.18 ms/tok` (`k=1` HBM-bound) | `132.8 ms/chunk` (`2,125 ms` 40L full; `1,058 ms` 20L CED) | Modeled (`roofline.md`) |
| Gap vs. Modeled SoL (`baseline` / SoL) | **5.26x** (`20.09 / 3.82`; `4.65x` active-req) | **3.18x** (`26.03 / 8.18`) | **2.48x** vs 40L SoL (**4.98x** vs 20L CED SoL) | Computed (`measured / modeled`) |
| Duty Cycle (`get_kpi_metrics` / Active Pure Phase) | **60.2%** whole / **54.36%** pure decode (`61.68%` 3.36s span) | **38.9%** whole (4.78s pause) / **73.87%** pure decode (`78.85%` 4.47s span) | **14.9%** whole (76.4s pauses) / **91.60%** pure 40L prefill (`91.12%` 14.42s span) | Measured (`get_kpi_metrics`, `query_events_db`) |
| HW MXU Util (`get_utilization_viewer`, whole / est. active) | **0.37%** whole (~10.8% active-scaled / ~17.5% busy; FP8 0.23%, BF16 0.14%; ~29.2x tail dilution) | **7.50%** whole (~25.1% active-scaled / ~31.4% busy; FP8 5.03%, BF16 2.46%; ~3.34x dilution) | **2.34%** whole (~14.3% active-scaled / ~15.7% busy; FP8 1.60%, BF16 0.74%; ~6.12x dilution) | Measured (`get_utilization_viewer`) + scaled |
| HW HBM BW Util (`get_utilization_viewer`, whole / est. active) | **1.21%** whole (~35.3% active-scaled / ~57.3% busy; Rd 91.9%, Wr 8.1%) | **11.22%** whole (~37.5% active-scaled / ~46.9% busy; Rd 84.1%, Wr 15.9%) | **2.44%** whole (~14.9% active-scaled / ~16.4% busy; Rd 68.8%, Wr 31.2%) | Measured (`get_utilization_viewer`) + scaled |
| HW VPU / VALU / ICI / SC (`get_utilization_viewer`, whole) | VPU `0.24%` / VALU `0.41%` / ICI `0.11/0.11%` / SC `0.03%` | VPU `5.00%` / VALU `8.39%` / ICI `2.42/2.46%` / SC `0.47%` | VPU `1.51%` / VALU `2.46%` / ICI `0.95/0.93%` / SC `0.21%` | Measured (`get_utilization_viewer`) |
| Peak HBM Usage (`get_memory_profile`) | **85.18 GiB** / 94.74 GiB (**89.91%**) | **85.20 GiB** / 94.74 GiB (**89.93%**) | **85.28 GiB** / 94.74 GiB (**90.01%**) | Measured (`get_memory_profile`) |
| Encoder L0–19 vs Decoder L20–39 Ratio (1-Step Split) | `5.67 vs 5.25 ms` (**1.08x**; MoE **1.00x**) | `10.07 vs 8.15 ms` (**1.24x**; MoE **1.13x** vs `optimized` `2.10x`!) | `145.88 vs 124.11 ms` (**1.18x**; **46.0%** wasted in L20–39!) | Measured (`query_events_db`) |
| LLO Debug Info (`get_llo_analysis`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | Measured (`get_llo_analysis`) |

### Key Full-Slice Baseline Findings

1. **Synchronous Layer 14 Cross-Host Gloo Engram Is the #1 Decode Bottleneck (`40.7%` wall at `C=16`, `25.8%` wall at `C=256`, `8.8%` wall in `prefill_32k`):**
   - Although Layer 0/1 Engram is resident in HBM (`11.8 GiB/device`, costing only `~0.03 ms` in decode / `~0.35 ms` in prefill), **Layer 14 Engram still runs synchronously on CPU via cross-host Gloo (`gloo:all_gather` + `engram::gather_weight_scale` + `gloo:all_to_all` + `engram::h2d_wait`)** right between `tt_jit_embedding` and `tt_jit_execute_as_strided` before the monolithic 40-layer backbone launches.
   - Measured `embedding -> execute_as_strided` TPU idle stall alone is **`4.722 ms` p50 (`decode_c16`)**, **`5.072 ms` p50 (`decode_c256`)**, and **`26.786 ms` p50 (`prefill_32k`)** — directly confirming why switching Layer 14 to host-local `/dev/shm` + split-encoder overlap in `optimized-ced-dspark-pc` eliminated `71%–99.7%` of the host stall (`decode_c256: 6.72 -> 1.94 ms`, `prefill_32k: 28.98 -> 0.083 ms`).
   - On `decode_c16`, Internal DPLB at `C=16` (`1 req/rank` across `DP=16`) also triggers `execute_dummy_batch` on drained ranks (`103` dummy-DP steps at `20.59 ms` wall / `8.64 ms` gap vs `21` active-request steps at `17.77 ms` wall / `6.16 ms` gap), adding **`2.064 ms` p50** in post-`LM_HEAD` `_dp_coordinated_step` (`gloo:all_reduce` `8.294 ms` p50) queue-drain waits.
2. **Baseline `decode_c256` Proves Balanced `1.13x` Encoder/Decoder MoE (Validating `optimized`'s `2.10x` SWA-Replay Regression) AND Exposes `4x` Bucket-64 Token Padding:**
   - In `decode_c256`, `ModelForward` shows `16 reqs, 64 toks` (`k=1`, `kv_len` advancing `+1` tok/step across `509 -> 624`): because compiled buckets jump from `16` directly to `64` (no bucket `24`/`32`) and occasional 17-req DP ranks exceed `16`, all 16 DP ranks run **bucket 64** (`4x` padded over 16 active tokens!). That inflates 40L `fused_ep_moe_v2` from `2.11 ms` (bucket 16) to **`5.56 ms`** (`139 us/L`), and inflates `fp8_paged_mqa_logits_dense` **5.1x** from `0.314 ms` to **`1.598 ms`** (`6.14%` wall).
   - Even with 4x padding and `6.72 ms` Gloo Engram stall, baseline `baseline` (`26.03 ms/tok` wall) is **1.36x faster than `optimized-ced-dspark-pc` (`35.46 ms/tok`)** because `baseline` maintains a normal **`1.13x`** Encoder/Decoder MoE ratio (`2.98 vs 2.63 ms`) without `optimized`'s `tau=1.0` DSpark failure or `2.10x` SWA-replay Encoder bloat.
   - Across all 4 captured Host-0 chips (`rank0`, `rank2`, `rank4`, `rank6` = 8 of 16 TensorCores), steady-state decode backbone latency is tightly synchronized (**`18.69 / 18.70 / 18.92 / 18.83 ms`**, `<1.3%` chip-to-chip skew).
3. **Stock `--execution full` Prefill Wastes `124.1 ms/chunk` (`46.0%` Device Time) in Redundant Decoder L20–39 + `37.5 ms/chunk` (`11.4%` Wall) in `C=8 < DP=16` Straggler Barriers:**
   - Monolithic 40L bucket-2048 prefill runs `145.88 ms` in Encoder L0–19 and **`124.11 ms` (`46.0%`) in Decoder L20–39** (including `55.56 ms` of Decoder MoE and `10.90 ms` of Decoder activation all-gathers) — explaining why 20L CED in `optimized-ced-dspark-pc` cut prefill chunk wall time **2.20x** (`329.43 -> 150.02 ms`).
   - Because `C=8 < DP=16`, the 8 indexer-layer metadata `all-gather` barriers (`layer.py:1209`: `L2` `9.64 ms`, `L8` `7.09 ms`, `L14` `6.96 ms`, `L20` `4.86 ms`, `L24` `3.69 ms`, `L28/32/36` `1.06–1.17 ms`) burn **`37.519 ms/chunk` (`11.4%` wall)** waiting on cross-DP stragglers, paired with `4.4–10.4 ms` stalls on the corresponding SparseCore activation `all-gather` ops.
4. **SparseCore Collective Offload Is Active in Prefill (`40/40`, `33.1%` Overlap) but Completely Off in Decode (`0/40`):**
   - In `prefill_32k`, all 40 FP8 activation all-gathers offload to SparseCore (`all-gather.*.cloned.1.call-done.refs_11_`, `839 us/L` on SC with `561 us/L` exposed on TC = `33.1%` hidden; `21.24 ms/chunk` exposed).
   - In `decode_c16` (`0.802 ms/step`, `20.5 us/L`) and `decode_c256` (`1.553 ms/step`, `39 us/L`), **0 of 40** decode activation all-gathers offload to SparseCore — SparseCore runs only KV/indexer gathers (`csa2_banked_word_scale_gather`, `paged_mqa_candidate_metadata`) and sits >98% idle (`SC Vector Issue = 0.03% / 0.47%` whole).

---

## 2. Trace Coverage, Capture Integrity & Cost-Model Visibility Caveats

| Phase | Primary Trace File Read | Read Time | Devices Traced (Chip 0 of 8) | `TPU:0` XLA Ops | `TPU:1` XLA Ops | `TPU:0 SC0` Ops | Idle Capture Pauses / Tails | Active Window Preserved |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `decode_c16` | `gke-tpu-node.xplane.pb` (548.4 MiB) | 98s | `TPU:0`, `TPU:1`, 4× SparseCore | 1,468,194 | 1,471,859 | 27,582 | `0..5.21s` pre-load + `8.57..98.13s` post-load tail (`89.5s`) | 3,360.1 ms |
| `decode_c256` | `rank0_gke-tpu-node.xplane.pb` (688.1 MiB) | 120s | `TPU:0`, `TPU:1`, 4× SparseCore | 1,440,627 | 1,440,633 | 38,456 | `1× 4,776.2 ms` pre-load DP pause (`0.27..5.05s`) + `6.25s` tail | 4,472.9 ms (steady) + 244.2 ms |
| `prefill_32k` | `gke-tpu-node.xplane.pb` (647.0 MiB) | 104s | `TPU:0`, `TPU:1`, 4× SparseCore | 787,307 | 786,947 | 31,496 | `4,733.0 ms` pre-load + `71,709.8 ms` post-load DP pause (`gloo:all_reduce max=72.3s`) | 14,422.6 ms (steady) + 594.6 ms |

- **Multi-Rank & Slice Coverage Audit:**
  - Each even-rank `.xplane.pb` captures both chiplets (`TPU:0`, `TPU:1`, symmetric within `<1.5%` total module duration) and 4 SparseCores (`TEC 0` on all 4 SCs, `Sparse Core Ops` on `TPU:0 SparseCore 0`) of one physical TPU v7x chip (**2 of 16 logical TensorCores = 12.5%** per file). Zero hardware performance-counter rows (`VF_CHIP_*` / `*COUNTER*`) contaminate `XLA Ops` or `Sparse Core Ops`.
  - Odd-rank files (`decode_c16/rank1`: 1,812,413 host events; `decode_c256/rank1`: 1,343,162 host events; `prefill_32k/rank1`: 1,230,293 host events) are **host-only (`cpu:0`, 0 TPU planes)**.
  - In `decode_c16` and `prefill_32k`, `capture_manifest.json` confirms all 4 Host-0 even ranks wrote to the unprefixed filename `gke-tpu-node.xplane.pb` (retaining the last writer).
  - In `decode_c256`, all 4 Host-0 even ranks were saved separately (`rank0`, `rank2`, `rank4`, `rank6` = **8 of 16 logical TensorCores = 50% of the slice**). Sibling cross-check:
    - `rank0`: `119` decode steps, backbone `p50 = 18.687 ms`, `5` prefill (`272.18 ms`), `1` bucket-512 (`80.57 ms`).
    - `rank2`: `119` decode steps, backbone `p50 = 18.700 ms`, `5` prefill (`271.93 ms`), `1` bucket-512 (`80.47 ms`).
    - `rank4`: `117` decode steps, backbone `p50 = 18.922 ms`, `6` prefill (`274.58 ms`), `1` bucket-512 (`81.55 ms`) (captured to `14.61 s`).
    - `rank6`: `119` decode steps, backbone `p50 = 18.832 ms`, `5` prefill (`271.76 ms`), `1` bucket-512 (`80.65 ms`).
  - Host 1 (`ranks 8–15`, chips 4–7) was not captured. On `prefill_32k` (`C=8 < DP=16`), collective wait on the traced chip (`37.5 ms/chunk`) reflects work performed on untraced straggler ranks.
- **What XProf's Cost Model Cannot See:**
  - **Opaque Custom Calls (`31.97% / 24.12% / 10.04%` of whole-profile self-time; `~48%–65%` of active device ops):** XLA assigns 0 FLOPs to Pallas/Mosaic kernels (`fused_ep_moe_v2`, `fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`, `csa2`, `fused_output_projection`, `qa_rope`/`qb_rope`/`compress_rope`, `_post_pre_rms_jax`, `moe_v2_combine`), making `compute_efficiency_percent` (`0.47% / 0.44% / 0.42%`) an extreme lower bound.
  - **Static `async-update` Phantom HBM Bandwidth (`roofline_utilization = 1954.02% / 702.46% / 82.77%`):** XLA's static roofline charges the entire 34.5 GB banked KV cache to `0.003–0.009 ms` `async-update` markers (`csa2_banked_word_scale_gather.call-start.*.update`, `8.76 / 8.21 / 3.14 TB` each), inflating static `hbm_bw_gibs` to `67,081.6 / 24,115.6 / 2,841.4 GiB/s`. Always use `get_utilization_viewer` hardware counters (adjusted for idle capture tails) for true HBM & MXU utilization.
  - **Whole-Capture Free-Running Clock Dilution:** `get_utilization_viewer` denominators run across the entire capture (`98.1 s / 15.8 s / 91.9 s`), diluting active hardware utilization by **`29.2x`** (`decode_c16`), **`3.34x`** (`decode_c256`), and **`6.12x`** (`prefill_32k`).
  - **Missing LLO Debug Info (`LLO_DATA_ABSENT`):** `get_llo_analysis` returned `status: UNAVAILABLE`, `reason: LLO_DATA_ABSENT` on all 3 traces (`required_flags: ["--xla_xprof_register_llo_debug_info=true"]`).
  - **No TF Step Markers:** `get_overview` reports `steptime_ms_average = 0.00`, `tc_idle_ms_average = 0.00`, `tc_infeed_ms_average = 0.00`. All step/chunk timings and host wait gaps were measured directly via `query_events_db`.

---

## 3. Requested Fields Summary (Verbatim XProf Values)

| Requested Field | `decode_c16` | `decode_c256` | `prefill_32k` | `source_tool` | Interpretation Note |
|---|---:|---:|---:|---|---|
| `duty_cycle_percent` | `60.2%` | `38.9%` | `14.9%` | `get_kpi_metrics` | Active steady-state pure-phase duty cycles (`query_events_db`): **`54.36%`** / **`73.87%`** / **`91.60%`** |
| `mxu_utilization_percent` | `0.37` % | `7.5` % | `2.34` % | `get_utilization_viewer` | Whole-capture HW counters (`get_kpi_metrics` = `null`); est. active-window scaled: ~10.8% / **~25.1%** / ~14.3% |
| `roofline_utilization` | `1954.02%` | `702.46%` | `82.77%` | `get_kpi_metrics` | `provenance: mixed`; distorted by static 34.5 GB KV `async-update` artifact; real HW HBM: `1.21% / 11.22% / 2.44%` whole (~35% / ~38% / ~15% active) |
| `peak_hbm_gib` | `85.18` GiB | `85.2` GiB | `85.28` GiB | `get_kpi_metrics` | `89.91%–90.01%` of `94.74 GiB` (`10.33` stack + `74.85–74.95` heap; includes `11.8 GiB/dev` Layer 0/1 HBM Engram) |
| `tc_idle_ms_average` | `0.00` ms | `0.00` ms | `0.00` ms | `get_overview` | `0.00` (no TF step markers); actual active host/Gloo/Engram wait gaps: **`8.177`** / **`6.723`** / **`28.980 ms`** p50 |
| `sc_idle_ms_average` | `null` | `null` | `null` | `none` | Unreported; HW `SC Vector Issue` = `0.03% / 0.47% / 0.21%` whole; SC Ops active time `253.5 / 544.4 / 1,133.9 ms` |
| `tc_infeed_ms_average` | `0.00` ms | `0.00` ms | `0.00` ms | `get_overview` | `0.00` (host dispatch + Engram PCIe H2D `engram::h2d_wait` `0.076 / 0.105 / 0.328 ms` p50) |

---

## 4. Host / Gloo / Engram Wait Gap Analysis (`baseline-full-cold` Baseline vs. `optimized-ced-dspark-pc`)

Because stock `baseline-full-cold` compiles all 40 layers into **one monolithic XLA module** (`tt_jit_ir_ops_L70C0_rms_norm_to_copy_copy_*`), Layer 14's cross-host CPU Gloo Engram fetch **cannot overlap with Encoder L0–13**: the host must finish `hash_on_host -> gloo:all_gather -> gather_weight_scale -> gloo:all_to_all -> H2D` synchronously between `tt_jit_embedding` and `tt_jit_execute_as_strided` before launching the 40-layer forward pass.

| Host Event / TPU Gap (`TPU:0` & `cpu:0` active window) | `decode_c16` p50 (`baseline` → `optimized`) | `decode_c256` p50 (`baseline` → `optimized`) | `prefill_32k` p50 (`baseline` → `optimized`) | Root-Cause Mechanism in `baseline-full-cold` |
|---|---:|---:|---:|---|
| **Total `TPU:0` Active Step Host Gap (p50)** | **`8.177 ms`** (`40.7%` wall) → `5.97 ms` | **`6.723 ms`** (`25.8%` wall) → `1.94 ms` | **`28.980 ms`** (`8.8%` wall) → `0.083 ms` | Monolithic 40L module blocks behind Layer 14 Gloo Engram |
| ↳ `embedding -> execute_as_strided` (Engram TPU stall) | **`4.722 ms`** (avg `5.299`) | **`5.072 ms`** (avg `5.137`) | **`26.786 ms`** (avg `24.357`) | **Direct TPU idle wait on Layer 14 cross-host Gloo Engram** |
| ↳ `LM_HEAD -> block_table_delta` (post-step host loop) | **`2.064 ms`** (avg `3.383`) | `0.009 ms` (hidden) | `0.003 ms` (hidden) | Fast `11.7 ms` C=16 step drains TPU queue on DP sync |
| ↳ `substitute_placeholder -> embedding` (pre-embed) | `0.485 ms` (attn_meta→emb) | **`1.016 ms`** | **`1.902 ms`** | Host token lookback + attention metadata staging |
| ↳ `execute_as_strided -> 40L backbone` (launch) | **`0.589 ms`** | **`0.540 ms`** | **`1.029 ms`** | `aot_autograd` + PJRT executable launch overhead |
| `$model.py:545 _prepare_engram` (`cpu:0`) | **`3.460 ms`** → `0.648 ms` | **`3.949 ms`** → `0.661 ms` | **`25.148 ms`** → `1.731 ms` | Synchronous Layer 14 host Engram preparation |
| `$model.py:724 _stage_engram_layers` (`cpu:0`) | **`3.016 ms`** → `0.632 ms` | **`3.504 ms`** → `0.729 ms` | **`23.501 ms`** → `0.677 ms` | Wraps `gloo:all_gather` + `gather_raw` + `gloo:all_to_all` |
| `gloo:all_gather` (cross-host Engram hashes) | **`1.075 ms`** (`p95 5.42`) → `0` | **`1.277 ms`** (`p95 2.24`) → `0` | **`2.991 ms`** (`p95 295.8` skew) → `0` | Cross-host Gloo hash exchange across 16 DP ranks |
| `gloo:all_to_all` (cross-host Engram rows) | **`0.910 ms`** (`p95 1.11`) → `0` | **`1.180 ms`** (`p95 1.45`) → `0` | **`12.360 ms`** (`p95 15.43`) → `0` | Cross-host Gloo payload exchange (12.4 ms/chunk in 2K prefill!) |
| `engram::gather_weight_scale` (CPU RAM gather) | **`0.251 ms`** | **`0.235 ms`** | **`1.305 ms`** | Local host RAM table gather (`gather_raw` `0.45–2.53 ms`) |
| `engram::h2d_wait` (PCIe H2D upload) | **`0.076 ms`** | **`0.105 ms`** | **`0.328 ms`** | Negligible PCIe transfer (<1.2% of Engram stall) |
| `gloo:all_reduce` (`_dp_coordinated_step`) | **`8.294 ms`** (`p95 20.90`) | **`2.526 ms`** (`p95 3.30`) | **`6.882 ms`** (`max 72.3s` pause) | Cross-DP step barrier (inflated on C=16 by dummy/active skew) |
| `$tpu_runner.py:3863 _prepare_inputs` | **`1.113 ms`** | **`1.145 ms`** | **`1.318 ms`** | Host metadata & block-table delta preparation |
| `$tpu_runner.py:6479 sample_tokens` | **`1.022 ms`** | **`1.013 ms`** | **`1.142 ms`** | Greedy sampling (`k=1`, no DSpark propose) |
| **On-Device Layer 0/1 HBM Engram (`engram_hbm.py`)** | **`~0.03 ms/step`** (`gather_fusion` 8+5 us + 3× `all_to_all` 17 us) | **`~0.04 ms/step`** | **`~0.35 ms/chunk`** (`gather_offload` 100 us + `all_to_all` 156 us) | Fast on device, but consumes **`11.8 GiB/device`** HBM (`u8[48M,256]`) |

---

## 5. Phase 1: `decode_c16` (`ISL=512, OSL=192, C=16`, Bucket 16, `k=1`)

- **Capture composition (`3,360.1 ms` active TPU span, `t = 5,209.8..8,570.0 ms`, followed by 89.5 s idle host tail):**
  - **127 pure decode steps (`mod=12873268273578397645`, monolithic 40L bucket 16):** across `n=126` step intervals, **`wall p50 = 20.085 ms`** (`avg = 21.809 ms`), **`dev p50 = 11.689 ms`** (`40L backbone 11.103 ms` + `LM head 0.498 ms` + `aux 0.067 ms`), **`gap p50 = 8.177 ms`** (`avg = 9.953 ms`, `40.7%` wall), active duty cycle **`54.36%`**.
  - **Active-local-request vs. dummy-DP-rank split:** Because `C=16` on `DP=16` assigns 1 req/rank and requests finish unevenly, this rank executed `103` `execute_dummy_batch` steps (`5,210..7,454 ms`: `wall p50 = 20.590 ms`, `dev p50 = 11.740 ms`, `gap p50 = 8.642 ms`, `dc = 54.79%`) and `21` active local-request steps (`7,454..8,570 ms`, `ModelForward: 1 reqs, 16 toks`, `kv_len 517 -> 545`: **`wall p50 = 17.773 ms`**, **`dev p50 = 11.423 ms`**, **`gap p50 = 6.162 ms`**, `dc = 58.86%`), plus `2` bucket-2048 prefill chunks (`wall p50 = 299.06 ms`, `dev = 287.03 ms`, `gap = 12.03 ms`).
  - **Encoder L0–19 vs. Decoder L20–39 (1-step split, `10.922 ms`):** Encoder `5.672 ms` (`51.9%`, MoE `1.006 ms` = `50.3 us/L`) vs Decoder `5.251 ms` (`48.1%`, MoE `1.009 ms` = `50.5 us/L`) — balanced **`1.08x`** total / **`1.00x`** MoE.

### 5.1 Architectural Block Breakdown (`decode_c16` Monolithic 40L Bucket 16, `n=127`, `wall p50 = 20.085 ms`)

| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| MoE: Fused EP W4A8 Kernel | 267.58 | **2.107** | 19.37% | 10.49% | 5,056 |
| MoE: Router/Permute/Scatter/Aux | 155.35 | **1.223** | 11.25% | 6.09% | 532,494 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 142.00 | **1.118** | 10.28% | 5.57% | 5,057 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 128.15 | **1.009** | 9.28% | 5.02% | 5,057 |
| Attn Preproc: QA/QB/Compress RoPE | 122.60 | **0.965** | 8.88% | 4.81% | 22,916 |
| CSA2: Core Attention Kernel | 122.44 | **0.964** | 8.86% | 4.80% | 11,638 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 101.85 | **0.802** | 7.37% | 3.99% | 5,057 |
| Dense FP8: Linear Matmul (util.py:92) | 98.16 | **0.773** | 7.11% | 3.85% | 17,573 |
| mHC: Shifted Post/Pre RMS & Mix | 56.19 | **0.442** | 4.07% | 2.20% | 84,478 |
| Indexer: FP8 Dense Logits | 39.93 | **0.314** | 2.89% | 1.57% | 1,013 |
| SWA: Sliding Window Attention & Cache | 37.73 | **0.297** | 2.73% | 1.48% | 132,134 |
| Other XLA Ops | 23.67 | **0.186** | 1.71% | 0.93% | 62,213 |
| XLA Layout / Copy / Pad / Slice | 22.71 | **0.179** | 1.64% | 0.89% | 474,431 |
| Dense BF16 GEMM / Linear | 20.64 | **0.163** | 1.49% | 0.81% | 6,575 |
| Indexer: Candidate Gather & TopK (SC/TC) | 15.43 | **0.121** | 1.12% | 0.60% | 16,528 |
| CSA2: KV Cache Gather/Publish (SC) | 12.61 | **0.099** | 0.91% | 0.49% | 13,553 |
| Engram: Device Hash/Proj/Gating | 9.62 | **0.076** | 0.70% | 0.38% | 12,573 |
| Dense FP8: Dynamic W8A8 Act Quant (util.py:316/326) | 3.60 | **0.028** | 0.26% | 0.14% | 22,758 |
| Indexer: FP8 Sparse/Gathered Logits | 1.12 | **0.009** | 0.08% | 0.04% | 440 |
| **Total XLA Ops (`TPU:0`)** | **1381.39** | **10.877** | **100.00%** | **54.16%** | **1,431,544** |

### 5.2 Top-25 HLO Operations (`decode_c16` `get_hlo_stats`, `total_self_time_ms_all_records = 4046.35 ms`, `total_records = 27822`)

| # | Trace Name | HLO Op | Occ | Self (ms) | Share (%) | Per-Call (us) | Fusion / Fused With | Source (`file:line`) |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `fusion` | `fusion` | 127 | 63.14 | 0.94% | 497.2 | `fused_computation.2` (fusion, convolution) | `vllm/model_executor/layers/utils.py:91` |
| 2 | `fusion` | `fusion` | 125 | 62.06 | 0.92% | 496.5 | `fused_computation.2` (fusion, convolution) | `vllm/model_executor/layers/utils.py:91` |
| 3 | `fp8_paged_mqa_logits_dense.7` | `custom-call` | 252 | 47.84 | 0.71% | 189.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 4 | `all-gather.2` | `all-gather` | 254 | 47.34 | 0.70% | 186.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 5 | `all-gather.20` | `all-gather` | 252 | 41.19 | 0.61% | 163.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 6 | `all-gather.2` | `all-gather` | 4 | 37.72 | 0.56% | 9429.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 7 | `all-gather.14` | `all-gather` | 4 | 20.69 | 0.31% | 5173.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 8 | `all-gather.8` | `all-gather` | 4 | 20.51 | 0.30% | 5127.7 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 9 | `all-gather.20` | `all-gather` | 4 | 19.66 | 0.29% | 4916.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.60` | `custom-call` | 4 | 17.77 | 0.26% | 4443.7 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.53` | `custom-call` | 4 | 17.52 | 0.26% | 4379.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.46` | `custom-call` | 4 | 17.35 | 0.26% | 4338.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.54` | `custom-call` | 4 | 17.34 | 0.26% | 4336.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 14 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.57` | `custom-call` | 4 | 17.09 | 0.25% | 4272.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 15 | `all-gather.14` | `all-gather` | 254 | 16.91 | 0.25% | 66.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.59` | `custom-call` | 4 | 16.85 | 0.25% | 4212.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.62` | `custom-call` | 4 | 16.85 | 0.25% | 4212.7 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.41` | `custom-call` | 254 | 16.85 | 0.25% | 66.3 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 19 | `all-gather.8` | `all-gather` | 254 | 16.82 | 0.25% | 66.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.56` | `custom-call` | 4 | 16.69 | 0.25% | 4172.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.40` | `custom-call` | 4 | 16.66 | 0.25% | 4165.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.79` | `custom-call` | 4 | 16.55 | 0.25% | 4136.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.65` | `custom-call` | 4 | 16.53 | 0.25% | 4133.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.58` | `custom-call` | 4 | 16.50 | 0.24% | 4125.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 25 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.45` | `custom-call` | 4 | 16.49 | 0.24% | 4123.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |

### 5.3 Distinct Custom-Call & Collective Kernels (`decode_c16`, Verbatim HLO `call_shapes` with `{layout}`)

| Representative Op | HLO Op | Per-Call (us) | Source (`file:line`) | Operand Shapes (with `{layout}`) | Output Shapes (with `{layout}`) |
|---|---|---:|---|---|---|
| `fp8_paged_mqa_logits_dense.7` | `custom-call` | 189.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` | `s32[65]{0:T(128)}`, `s32[16]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[16,32,128]{2,1,0:T(32,128)(4,1)}` (+4 more; full list in JSON) | `f32[16,131072]{1,0:T(8,128)}` |
| `all-gather.2` | `all-gather` | 186.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` | `s32[1,1,640]{2,1,0:T(1,128)S(1)}` | `s32[16,1,640]{2,1,0:T(1,128)S(1)}` |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.60` | `custom-call` | 4443.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` | `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}` (+13 more; full list in JSON) | `f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[869,128]{1,0:T(8,128)}`, `f8e4m3fn[197120,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[1590,128]{1,0:T(8,128)}` |
| `fused_output_projection.41.xh` | `custom-call` | 26.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[16,5120]{1,0:T(8,128)(2,1)}` |
| `csa2.53.x` | `custom-call` | 20.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1036` | `s32[65]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[6,64]{1,0:T(8,128)S(1)}` (+8 more; full list in JSON) | `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}` |
| `qb_rope_t32_h16_s8.48.q_hbm` | `custom-call` | 22.3 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[32,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[32,64]{1,0:T(8,128)}` | `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}` |
| `_post_pre_rms_jax.210` | `custom-call` | 4.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/mhc/shifted_post_pre_rms.py:442` | `bf16[16,5120]{1,0:T(8,128)(2,1)}`, `bf16[16,20480]{1,0:T(8,128)(2,1)}`, `f32[4,128]{1,0:T(4,128)S(1)}`, `f32[4,4,128]{2,1,0:T(4,128)S(1)}` (+3 more; full list in JSON) | `bf16[16,20480]{1,0:T(8,128)(2,1)S(1)}`, `bf16[16,5120]{1,0:T(16,128)(2,1)S(1)}`, `f32[24,128]{1,0:T(8,128)S(1)}`, `f32[1,128]{1,0:T(1,128)S(1)}` |
| `qa_rope_t16.72` | `custom-call` | 5.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[16,5120]{1,0:T(8,128)(2,1)S(1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[16,1280]{1,0:T(8,128)(2,1)S(1)}`, `bf16[16,512]{1,0:T(8,128)(2,1)S(1)}` |
| `qb_rope_t512_h16_s8.42.q_hbm` | `custom-call` | 128.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[2048,64]{1,0:T(8,128)}` | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` |
| `fp8_gathered_mqa_logits.4` | `custom-call` | 1015.2 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/sparse_logits.py:408` | `s32[2049]{0:T(1024)}`, `s32[8192]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[2048,32,128]{2,1,0:T(32,128)(4,1)}` (+2 more; full list in JSON) | `f32[2048,16384]{1,0:T(8,128)}` |
| `moe_v2_combine_t2048_k6_b64.59` | `custom-call` | 65.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2784` | `s32[12288]{0:T(1024)}`, `f32[12288]{0:T(1024)}`, `f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}` | `bf16[2048,5120]{1,0:T(16,128)(2,1)}` |
| `shard_map.40` | `custom-call` | 0.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/router_ops.py:227` | `f32[16,384]{1,0:T(8,128)S(1)}`, `f32[16,384]{1,0:T(8,128)S(1)}` | `f32[6,16]{1,0:T(8,128)S(1)}`, `s32[6,16]{1,0:T(8,128)S(1)}` |
| `rope_quant.9` | `custom-call` | 2.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `s32[16]{0:T(128)}`, `bf16[16,32,128]{2,1,0:T(8,128)(2,1)}`, `f32[131072,64]{1,0:T(8,128)}` | `f8e4m3fn[16,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[16,32]{1,0:T(8,128)}` |
| `qa_rope_t512.40` | `custom-call` | 63.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `bf16[2048,512]{1,0:T(8,128)(2,1)S(1)}` |
| `compress_rope_ratio2_t16_c256.5` | `custom-call` | 7.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `s32[32]{0:T(128)S(1)}`, `s32[2]{0:T(128)S(1)}`, `s32[32]{0:T(128)S(1)}`, `s32[2]{0:T(128)S(1)}` (+8 more; full list in JSON) | `bf16[16,512]{1,0:T(16,128)(2,1)S(1)}`, `s32[16,128]{1,0:T(8,128)S(1)}`, `f32[16,1]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) |
| `tpu_custom_call.3` | `custom-call` | 2.9 | `vllm_torchtpu/kernels/deepseek_v4/mhc/post_kernel.py:103` | `bf16[16,5120]{1,0:T(8,128)(2,1)}`, `bf16[16,20480]{1,0:T(8,128)(2,1)}`, `f32[16,4]{1,0:T(8,128)}`, `f32[16,16]{1,0:T(8,128)}` | `bf16[16,20480]{1,0:T(16,128)(2,1)}` |
| `rope.7` | `custom-call` | 2.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `s32[16]{0:T(128)}`, `bf16[16,128]{1,0:T(8,128)(2,1)}`, `f32[131072,64]{1,0:T(8,128)}` | `bf16[16,128]{1,0:T(8,128)(2,1)}` |
| `write_packed_fp8_pages.7` | `custom-call` | 3.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/cache.py:383` | `s32[17]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[33,128]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) | `s32[33423360,128]{1,0:T(8,128)}`, `s32[33423360,128]{1,0:T(8,128)}` |
| `gather_page_ids.8` | `custom-call` | 28.8 | `vllm_torchtpu/kernels/deepseek_v4/core_attention/sparse_mla.py:115` | `s32[2048,512]{1,0:T(8,128)S(1)}`, `s32[2048,512]{1,0:T(8,128)S(1)}` | `s32[2048,512]{1,0:T(8,128)S(1)}` |
| `compress_rope_ratio1_t16_c256.1` | `custom-call` | 2.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `bf16[16,5120]{1,0:T(8,128)(2,1)S(1)}`, `bf16[5120,512]{1,0:T(8,128)(2,1)S(1)}`, `bf16[512]{0:T(512)(128)(2,1)S(1)}`, `s32[16,1]{1,0:T(8,128)S(1)}` (+2 more; full list in JSON) | `bf16[16,512]{1,0:T(16,128)(2,1)S(1)}`, `s32[16,128]{1,0:T(8,128)S(1)}`, `f32[16,1]{1,0:T(8,128)S(1)}` |
| `delayed_pre_flat_jax.3` | `custom-call` | 74.9 | `vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:239` | `bf16[2048,20480]{1,0:T(8,128)(2,1)}`, `bf16[20480,128]{1,0:T(8,128)(2,1)}`, `f32[2048,4]{1,0:T(8,128)S(1)}` | `f32[2048,24]{1,0:T(8,128)S(1)}`, `f32[2048,1]{1,0:T(8,128)S(1)}`, `bf16[2048,5120]{1,0:T(16,128)(2,1)}` |

### 5.4 Ranked Levers (`decode_c16`, Decode Phase)

| Rank | Kind | Phase | Share (% Wall) | Source Tool | Summary | Next Step |
|---:|---|---|---:|---|---|---|
| 1 | `host-critical-path` | `decode` | **40.7%** | `query_events_db` | Synchronous Layer 14 cross-host Gloo Engram stall (4.722 ms p50 before backbone; _prepare_engram 3.460 ms, gloo:all_gather 1.075 ms + gloo:all_to_all 0.910 ms) plus Python DP coordination/queue-drain gaps (2.064 ms LM_HEAD->delta, _dp_coordinated_step 8.536 ms p50) leave TPU:0 idle 8.177 ms/step (40.7% of 20.085 ms wall; 6.162 ms / 34.7% during local active-request steps). | Enable host-local /dev/shm Engram (--no-engram-across-dp --engram-dp-shm) with split-encoder async overlap and DSpark K=5 to amortize the host loop. |
| 2 | `kernel-block` | `decode` | **10.5%** | `query_events_db, get_hlo_stats` | 40L FP4 W4A8 routed MoE kernel (2.107 ms/step, ~50-53 us/L in bucket 16, 19.4% of device ops). source_file omitted because served kernel files lived under /dev/shm/vllm-torchtpu-dsv41/src/ on the remote pod with no local copy or live server supplied (HLO source: fused_moe_v2/kernel.py:2525). | Enable DSpark K=5 speculative decoding to amortize FP4 expert weight reads over ~3.5 accepted tokens/step, and capture with --xla_xprof_register_llo_debug_info=true for static LLO bundle analysis. |
| 3 | `exposed-collective` | `decode` | **9.6%** | `query_events_db, get_hlo_stats` | Synchronous 16-way EP metadata all-gathers (1.118 ms/step, 5.57% wall, layer.py:1209; L2/L8/L14/L20 absorb cross-DP skew) plus 40 un-offloaded TC FP8 activation all-gathers (0.802 ms/step, 3.99% wall, 20.5 us/L, layer.py:1205) total 1.920 ms/step. | Amortize collective latency per token via DSpark K=5 and evaluate DP=8/TP=2/EP=16 to cut cross-DP straggler variance. |
| 4 | `other` | `decode` | **6.1%** | `query_events_db` | MoE router, permute, token scatter, and auxiliary dispatch ops around fused_ep_moe_v2 consume 1.223 ms/step (6.09% wall, 11.25% device ops) across 40 layers. | Fuse router/scatter prologue ops or amortize over K=5 speculative tokens. |
| 5 | `kernel-block` | `decode` | **5.0%** | `query_events_db, get_hlo_stats` | 40L fused_output_projection (wo_a/wo_b) consumes 1.009 ms/step (5.02% wall, ~25 us/L in bucket 16). source_file omitted (remote /dev/shm tree, no local copy or live server; HLO source: output_projection.py:494). | Amortize weight reads with DSpark K=5 or halve per-device Q heads via TP=2. |

---

## 6. Phase 2: `decode_c256` (`ISL=512, OSL=192, C=256`, Bucket 64, `k=1`)

- **Capture composition (`9,493.3 ms` TPU span = 1 pre-load chunk `244.2 ms` + `1× 4,776.2 ms` pre-load DP pause + `4,472.9 ms` steady-state active window `5,045..9,518 ms`, followed by 6.25 s post-load tail):**
  - **119 pure decode steps (`mod=11153542050297251656`, monolithic 40L bucket 64):** across `n=118` steady-state intervals, **`wall p50 = 26.030 ms`** (`avg = 26.085 ms`), **`dev p50 = 19.220 ms`** (`40L backbone 18.690 ms` + `LM head 0.494 ms` + `aux 0.035 ms`), **`gap p50 = 6.723 ms`** (`avg = 6.815 ms`, **`25.8%` wall**), pure-decode active duty cycle **`73.87%`** (`78.85%` over full 4.47 s steady-state window including 5 prefill chunks at `316.8 ms` wall and 1 bucket-512 step at `89.3 ms` wall).
  - **4× Token-Padding Diagnosis (`16 reqs -> bucket 64`):** `ModelForward` confirms `16 reqs, 64 toks` (`kv_len` advancing `+1` tok/step: `509 -> 624`) on steady-state decode steps, with `LM Head` (`13066238472137730482`) gathering 16 rows out of `bf16[64,5120]`. Because compiled buckets jump from `16` to `64` with no `24`/`32` bucket (and occasional 17-req DP ranks force all 16 ranks up to bucket 64), decode runs 4× over-padded — inflating `fused_ep_moe_v2` to `5.561 ms/step` (`139 us/L`), `fp8_paged_mqa_logits_dense` to `1.598 ms/step` (`6.14%` wall), and un-offloaded TC FP8 activation `all_gather` to `1.553 ms/step` (`39 us/L`, `f8e4m3fn[64->1024,40,128]`).
  - **Encoder L0–19 vs. Decoder L20–39 (1-step split, `18.216 ms`):** Encoder `10.067 ms` (`55.3%`, MoE `2.976 ms` = `148.8 us/L`) vs Decoder `8.149 ms` (`44.7%`, MoE `2.628 ms` = `131.4 us/L`) — normal **`1.24x`** total / **`1.13x`** MoE baseline ratio (proving `optimized-ced-dspark-pc`'s `2.10x` Encoder MoE slowdown is an `optimized` `--swa-bounded-replay` artifact, not intrinsic to the model!).
  - **4-Chip Host-0 Symmetry (`8/16` TensorCores):** `rank0 = 18.69 ms`, `rank2 = 18.70 ms`, `rank4 = 18.92 ms`, `rank6 = 18.83 ms` (`<1.3%` skew).

### 6.1 Architectural Block Breakdown (`decode_c256` Monolithic 40L Bucket 64, `n=119`, `wall p50 = 26.030 ms`)

| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| MoE: Fused EP W4A8 Kernel | 661.73 | **5.561** | 30.79% | 21.36% | 4,733 |
| Indexer: FP8 Dense Logits | 190.19 | **1.598** | 8.85% | 6.14% | 948 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 184.78 | **1.553** | 8.60% | 5.97% | 4,733 |
| CSA2: Core Attention Kernel | 172.74 | **1.452** | 8.04% | 5.58% | 10,895 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 169.07 | **1.421** | 7.87% | 5.46% | 4,734 |
| MoE: Router/Permute/Scatter/Aux | 161.78 | **1.360** | 7.53% | 5.22% | 455,703 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 125.13 | **1.051** | 5.82% | 4.04% | 4,734 |
| Attn Preproc: QA/QB/Compress RoPE | 119.73 | **1.006** | 5.57% | 3.87% | 16,592 |
| Dense FP8: Linear Matmul (util.py:92) | 101.44 | **0.852** | 4.72% | 3.27% | 16,448 |
| mHC: Shifted Post/Pre RMS & Mix | 86.95 | **0.731** | 4.05% | 2.81% | 79,020 |
| SWA: Sliding Window Attention & Cache | 40.92 | **0.344** | 1.90% | 1.32% | 123,695 |
| XLA Layout / Copy / Pad / Slice | 25.54 | **0.215** | 1.19% | 0.82% | 496,667 |
| Indexer: Candidate Gather & TopK (SC/TC) | 24.23 | **0.204** | 1.13% | 0.78% | 17,055 |
| CSA2: KV Cache Gather/Publish (SC) | 21.78 | **0.183** | 1.01% | 0.70% | 9,490 |
| Other XLA Ops | 20.44 | **0.172** | 0.95% | 0.66% | 58,625 |
| Indexer: FP8 Sparse/Gathered Logits | 12.31 | **0.103** | 0.57% | 0.40% | 2,360 |
| Engram: Device Hash/Proj/Gating | 11.70 | **0.098** | 0.54% | 0.38% | 10,344 |
| Dense BF16 GEMM / Linear | 9.46 | **0.080** | 0.44% | 0.31% | 6,154 |
| Dense FP8: Dynamic W8A8 Act Quant (util.py:316/326) | 9.44 | **0.079** | 0.44% | 0.30% | 21,301 |
| **Total XLA Ops (`TPU:0`)** | **2149.38** | **18.062** | **100.00%** | **69.39%** | **1,344,231** |

### 6.2 Top-25 HLO Operations (`decode_c256` `get_hlo_stats`, `total_self_time_ms_all_records = 7139.87 ms`, `total_records = 39664`)

| # | Trace Name | HLO Op | Occ | Self (ms) | Share (%) | Per-Call (us) | Fusion / Fused With | Source (`file:line`) |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `fp8_paged_mqa_logits_dense.4` | `custom-call` | 238 | 165.89 | 0.87% | 697.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 2 | `fp8_paged_mqa_logits_dense.5` | `custom-call` | 238 | 87.62 | 0.46% | 368.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 3 | `fp8_paged_mqa_logits_dense.6` | `custom-call` | 236 | 86.86 | 0.46% | 368.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 4 | `fp8_paged_mqa_logits_dense.7` | `custom-call` | 236 | 84.91 | 0.45% | 359.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 5 | `fp8_paged_mqa_logits_dense.5` | `custom-call` | 8 | 83.02 | 0.44% | 10376.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 6 | `fusion` | `fusion` | 118 | 62.26 | 0.33% | 527.6 | `fused_computation.2` (fusion, convolution) | `vllm/model_executor/layers/utils.py:91` |
| 7 | `fusion` | `fusion` | 118 | 58.09 | 0.31% | 492.3 | `fused_computation.2` (fusion, convolution) | `vllm/model_executor/layers/utils.py:91` |
| 8 | `all-gather.8` | `all-gather` | 9 | 52.17 | 0.28% | 5796.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 9 | `all-gather.14` | `all-gather` | 9 | 52.08 | 0.27% | 5787.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 10 | `fp8_paged_mqa_logits_dense.6` | `custom-call` | 9 | 51.08 | 0.27% | 5675.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 11 | `fp8_paged_mqa_logits_dense.7` | `custom-call` | 9 | 51.06 | 0.27% | 5673.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.41` | `custom-call` | 238 | 45.19 | 0.24% | 189.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.56` | `custom-call` | 236 | 44.01 | 0.23% | 186.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 14 | `all-gather.8` | `all-gather` | 238 | 43.79 | 0.23% | 184.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 15 | `all-gather.14` | `all-gather` | 236 | 43.76 | 0.23% | 185.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.62` | `custom-call` | 236 | 43.13 | 0.23% | 182.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.46` | `custom-call` | 238 | 42.37 | 0.22% | 178.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.75` | `custom-call` | 9 | 41.72 | 0.22% | 4635.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.53` | `custom-call` | 236 | 39.16 | 0.21% | 165.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.40` | `custom-call` | 238 | 38.08 | 0.20% | 160.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.45` | `custom-call` | 238 | 37.82 | 0.20% | 158.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.77` | `custom-call` | 9 | 37.52 | 0.20% | 4169.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.73` | `custom-call` | 236 | 36.96 | 0.20% | 156.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.59` | `custom-call` | 236 | 36.69 | 0.19% | 155.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 25 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.74` | `custom-call` | 236 | 36.09 | 0.19% | 152.9 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |

### 6.3 Distinct Custom-Call & Collective Kernels (`decode_c256`, Verbatim HLO `call_shapes` with `{layout}`)

| Representative Op | HLO Op | Per-Call (us) | Source (`file:line`) | Operand Shapes (with `{layout}`) | Output Shapes (with `{layout}`) |
|---|---|---:|---|---|---|
| `fp8_paged_mqa_logits_dense.4` | `custom-call` | 697.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` | `s32[65]{0:T(128)}`, `s32[64]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[64,32,128]{2,1,0:T(32,128)(4,1)}` (+4 more; full list in JSON) | `f32[64,65536]{1,0:T(8,128)}` |
| `all-gather.8` | `all-gather` | 5796.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` | `s32[1,1,14720]{2,1,0:T(1,128)S(1)}` | `s32[16,1,14720]{2,1,0:T(1,128)S(1)}` |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.41` | `custom-call` | 189.9 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` | `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}` (+13 more; full list in JSON) | `f8e4m3fn[768,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[776,128]{1,0:T(8,128)}`, `f8e4m3fn[6656,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[102,128]{1,0:T(8,128)}` |
| `csa2.70.x` | `custom-call` | 39.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1036` | `s32[65]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[64]{0:T(128)S(1)}`, `s32[6,64]{1,0:T(8,128)S(1)}` (+8 more; full list in JSON) | `bf16[64,64,512]{2,1,0:T(8,128)(2,1)}` |
| `fused_output_projection.41.xh` | `custom-call` | 27.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[64,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[64,5120]{1,0:T(8,128)(2,1)}` |
| `_post_pre_rms_jax.180` | `custom-call` | 8.5 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/mhc/shifted_post_pre_rms.py:442` | `bf16[64,5120]{1,0:T(8,128)(2,1)}`, `bf16[64,20480]{1,0:T(8,128)(2,1)}`, `f32[4,128]{1,0:T(4,128)S(1)}`, `f32[4,4,128]{2,1,0:T(4,128)S(1)}` (+3 more; full list in JSON) | `bf16[64,20480]{1,0:T(8,128)(2,1)S(1)}`, `bf16[64,5120]{1,0:T(16,128)(2,1)S(1)}`, `f32[24,128]{1,0:T(8,128)S(1)}`, `f32[1,128]{1,0:T(1,128)S(1)}` |
| `qb_rope_t64_h16_s8.64.q_hbm` | `custom-call` | 24.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[64,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[64,64]{1,0:T(8,128)}` | `bf16[64,64,512]{2,1,0:T(8,128)(2,1)}` |
| `qa_rope_t64.68` | `custom-call` | 6.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[64,5120]{1,0:T(8,128)(2,1)S(1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[64,1280]{1,0:T(16,128)(2,1)S(1)}`, `bf16[64,512]{1,0:T(8,128)(2,1)S(1)}` |
| `qb_rope_t512_h16_s8.60.q_hbm` | `custom-call` | 144.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[2048,64]{1,0:T(8,128)}` | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` |
| `fp8_gathered_mqa_logits.5` | `custom-call` | 706.3 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/sparse_logits.py:408` | `s32[2049]{0:T(1024)}`, `s32[8192]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[2048,32,128]{2,1,0:T(32,128)(4,1)}` (+2 more; full list in JSON) | `f32[2048,16384]{1,0:T(8,128)}` |
| `moe_v2_combine_t2048_k6_b64.79` | `custom-call` | 65.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2784` | `s32[12288]{0:T(1024)}`, `f32[12288]{0:T(1024)}`, `f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}` | `bf16[2048,5120]{1,0:T(16,128)(2,1)}` |
| `qa_rope_t512.40` | `custom-call` | 59.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `bf16[2048,512]{1,0:T(8,128)(2,1)S(1)}` |
| `write_packed_fp8_pages.7` | `custom-call` | 347.9 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/cache.py:383` | `s32[2049]{0:T(1024)S(1)}`, `s32[2048]{0:T(1024)S(1)}`, `s32[33,2048]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) | `s32[33423360,128]{1,0:T(8,128)}`, `s32[33423360,128]{1,0:T(8,128)}` |
| `shard_map.40` | `custom-call` | 0.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/router_ops.py:227` | `f32[64,384]{1,0:T(8,128)S(1)}`, `f32[64,384]{1,0:T(8,128)S(1)}` | `f32[6,64]{1,0:T(8,128)S(1)}`, `s32[6,64]{1,0:T(8,128)S(1)}` |
| `rope_quant.12` | `custom-call` | 3.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `s32[64]{0:T(128)}`, `bf16[64,32,128]{2,1,0:T(8,128)(2,1)}`, `f32[131072,64]{1,0:T(8,128)}` | `f8e4m3fn[64,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[64,32]{1,0:T(8,128)}` |
| `tpu_custom_call.4` | `custom-call` | 6.4 | `vllm_torchtpu/kernels/deepseek_v4/mhc/post_kernel.py:103` | `bf16[64,5120]{1,0:T(8,128)(2,1)}`, `bf16[64,20480]{1,0:T(8,128)(2,1)}`, `f32[64,4]{1,0:T(8,128)}`, `f32[64,16]{1,0:T(8,128)}` | `bf16[64,20480]{1,0:T(8,128)(2,1)}` |
| `compress_rope_ratio2_t64_c256.3` | `custom-call` | 8.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `s32[128]{0:T(128)S(1)}`, `s32[2]{0:T(128)S(1)}`, `s32[128]{0:T(128)S(1)}`, `s32[2]{0:T(128)S(1)}` (+8 more; full list in JSON) | `bf16[64,512]{1,0:T(16,128)(2,1)S(1)}`, `s32[64,128]{1,0:T(8,128)S(1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) |
| `gather_page_ids.14` | `custom-call` | 28.9 | `vllm_torchtpu/kernels/deepseek_v4/core_attention/sparse_mla.py:115` | `s32[2048,512]{1,0:T(8,128)S(1)}`, `s32[2048,512]{1,0:T(8,128)S(1)}` | `s32[2048,512]{1,0:T(8,128)S(1)}` |
| `delayed_pre_flat_jax.2` | `custom-call` | 5.5 | `vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:239` | `bf16[64,20480]{1,0:T(8,128)(2,1)S(1)}`, `bf16[20480,128]{1,0:T(8,128)(2,1)}`, `f32[64,4]{1,0:T(8,128)S(1)}` | `f32[64,24]{1,0:T(8,128)S(1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `bf16[64,5120]{1,0:T(8,128)(2,1)S(1)}` |
| `rope.7` | `custom-call` | 2.5 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `s32[64]{0:T(128)}`, `bf16[64,128]{1,0:T(8,128)(2,1)}`, `f32[131072,64]{1,0:T(8,128)}` | `bf16[64,128]{1,0:T(8,128)(2,1)}` |
| `moe_v2_combine_t512_k6_b64.63` | `custom-call` | 19.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2784` | `s32[3072]{0:T(1024)}`, `f32[3072]{0:T(1024)}`, `f8e4m3fn[3456,40,128]{2,1,0:T(8,128)(4,1)}` | `bf16[512,5120]{1,0:T(16,128)(2,1)}` |
| `qa_rope_t256.40` | `custom-call` | 31.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[512,5120]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[512,1280]{1,0:T(8,128)(2,1)S(1)}`, `bf16[512,512]{1,0:T(8,128)(2,1)S(1)}` |
| `compress_rope_ratio2_t512_c512.4` | `custom-call` | 40.1 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `s32[4096]{0:T(1024)S(1)}`, `s32[5]{0:T(128)S(1)}`, `s32[4096]{0:T(1024)S(1)}`, `s32[5]{0:T(128)S(1)}` (+8 more; full list in JSON) | `bf16[2048,512]{1,0:T(16,128)(2,1)}`, `s32[2048,128]{1,0:T(8,128)}`, `f32[2048,1]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) |
| `compress_rope_ratio1_t64_c256.1` | `custom-call` | 3.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `bf16[64,5120]{1,0:T(8,128)(2,1)S(1)}`, `bf16[5120,512]{1,0:T(8,128)(2,1)S(1)}`, `bf16[512]{0:T(512)(128)(2,1)S(1)}`, `s32[64,1]{1,0:T(8,128)S(1)}` (+2 more; full list in JSON) | `bf16[64,512]{1,0:T(16,128)(2,1)S(1)}`, `s32[64,128]{1,0:T(8,128)S(1)}`, `f32[64,1]{1,0:T(8,128)S(1)}` |

### 6.4 Ranked Levers (`decode_c256`, Decode Phase)

| Rank | Kind | Phase | Share (% Wall) | Source Tool | Summary | Next Step |
|---:|---|---|---:|---|---|---|
| 1 | `host-critical-path` | `decode` | **25.8%** | `query_events_db` | Synchronous Layer 14 cross-host Gloo Engram stall (5.072 ms p50 embedding->execute_as_strided; _prepare_engram 3.949 ms, gloo:all_gather 1.277 ms + gloo:all_to_all 1.180 ms) plus pre-embedding prep (1.016 ms) and aot_autograd dispatch (0.540 ms) stall TPU:0 for 6.723 ms/step (25.8% of 26.030 ms wall). | Replace Layer 14 Gloo Engram with host-local /dev/shm (--no-engram-across-dp --engram-dp-shm) + split-encoder async overlap (already proven in optimized-ced-dspark-pc to cut gap by 72.6% to 1.94 ms). |
| 2 | `kernel-block` | `decode` | **21.4%** | `query_events_db, get_hlo_stats` | 40L FP4 W4A8 routed MoE kernel consumes 5.561 ms/step (21.4% wall / 30.8% device ops; ~139 us/L, balanced 1.13x Enc/Dec ratio), amplified because 16-17 reqs/rank pad 4x into compiled bucket 64. source_file omitted (remote /dev/shm tree, no local copy or live server; HLO source: fused_moe_v2/kernel.py:2525). | Add a bucket-24/32 compile size to eliminate 4x bucket-64 token padding for C=256 k=1, and enable DSpark K=5 (with healthy tau>3.0 and without SWA-replay Encoder bloat). |
| 3 | `exposed-collective` | `decode` | **11.4%** | `query_events_db, get_hlo_stats` | 40 un-offloaded synchronous TC FP8 activation all-gathers (1.553 ms/step, 5.97% wall, 39 us/L, f8e4m3fn[64->1024,40,128]; SparseCore idle) plus 40 metadata all-gathers (1.421 ms/step, 5.46% wall, layer.py:1209) total 2.974 ms/step. | Enable SparseCore async offload for >=64-tok decode activation all-gathers and reduce bucket padding via bucket 32. |
| 4 | `kernel-block` | `decode` | **6.1%** | `query_events_db, get_hlo_stats` | FP8 dense indexer logits across 8 indexer layers consume 1.598 ms/step (6.1% wall / 8.85% device ops; 697 us + 3x 360-368 us in bucket 64, 5.1x higher than bucket 16 due to 64-tok padding). source_file omitted (remote /dev/shm tree, no local copy or live server; HLO source: dense_logits.py:528). | Compile tighter decode token buckets (e.g. 24/32) so 16-req decode does not compute dense indexer logits over 64 padded query rows. |
| 5 | `kernel-block` | `decode` | **5.6%** | `query_events_db, get_hlo_stats` | 40L core CSA2 attention kernel consumes 1.452 ms/step (5.6% wall, ~39 us/L in bucket 64). source_file omitted (remote /dev/shm tree, no local copy or live server; HLO source: csa2.py:1036). | Evaluate true DP=8/TP=2/EP=16 (halves H_q from 64 to 32/device) and tighter decode buckets. |
| 6 | `other` | `decode` | **5.2%** | `query_events_db` | MoE router, permute, and scatter aux ops consume 1.360 ms/step (5.2% wall, 7.53% device ops) across 40 layers. | Eliminate 4x bucket-64 padding via bucket 32 and fuse scatter prologue ops. |

---

## 7. Phase 3: `prefill_32k` (`ISL=32K, OSL=16, C=8`, Monolithic 40L Bucket 2048)

- **Capture composition (`91,460.0 ms` TPU span = 1 pre-load chunk `284.4 ms` + `4,733.0 ms` pre-load DP pause + `14,422.6 ms` active prefill window `5,043..19,466 ms` + `71,709.8 ms` post-load DP pause + 1 trailing chunk `310.2 ms`):**
  - **46 full 40L 2048-tok prefill chunks (`mod=6774320017772483721`):** across `n=43` consecutive steady-state chunks, **`wall p50 = 329.430 ms`** (`avg = 320.855 ms`; **~5,271 ms** 32K TTFT at 16 chunks, `5,134 ms` avg), **`dev p50 = 300.805 ms`** (`avg = 293.916 ms`: `40L backbone 299.977 ms` + `LM head 0.504 ms` + `aux 0.274 ms`), **`gap p50 = 28.980 ms`** (`avg = 26.939 ms`, **`8.8%` wall**), pure-prefill active duty cycle **`91.60%`**. Plus `2` bucket-512 chunks (`109.25 ms` wall / `82.94 ms` dev) and `1` bucket-16 decode step (`46.85 ms` wall / `12.73 ms` dev).
  - **Encoder L0–19 vs. Decoder L20–39 (1-step split, `269.993 ms`):** Encoder `145.882 ms` (`54.0%`, MoE `60.856 ms` = `3.04 ms/L`, MetaAG `34.95 ms`, ActAG `10.56 ms`, CSA2 `8.76 ms`) vs **Decoder L20–39 `124.112 ms` (`46.0%`, MoE `55.564 ms` = `2.78 ms/L`, MetaAG `13.81 ms`, ActAG `10.90 ms`, CSA2 `9.45 ms`)** — `100%` of that `124.1 ms` Decoder prefill cost is eliminated by 20L CED in `optimized-ced-dspark-pc`.
  - **`C=8 < DP=16` Straggler Barrier Cost (`37.519 ms/chunk`, `11.4%` Wall):** The 8 indexer-layer metadata `all-gather` ops (`layer.py:1209`) account for `all-gather.2` (`9.64 ms`), `.8` (`7.09 ms`), `.14` (`6.96 ms`), `.20` (`4.86 ms`), `.24` (`3.69 ms`), `.28` (`1.17 ms`), `.36` (`1.10 ms`), `.32` (`1.06 ms`), paired with `4.38–10.38 ms` stalls inside the nested SparseCore activation `all-gather` ops (`all-gather.84/.96/.108/.120/.128`).
  - **SparseCore Collective Overlap:** Non-indexer FP8 activation all-gathers (`all-gather.*.cloned.1.call-done.refs_11_`) execute in `839 us/L` on `TPU:0 SparseCore 0` with `561 us/L` exposed on `TPU:0` (**33.1% hidden behind TC compute**), leaving `21.240 ms/chunk` (`6.45%` wall) exposed across all 40 layers.

### 7.1 Architectural Block Breakdown (`prefill_32k` Monolithic 40L Bucket 2048, `n=46`, `wall p50 = 329.430 ms`)

| Architectural Block | Total (ms) | Per-Step (ms) | % Stage Ops | % Wall Step | Events |
|---|---:|---:|---:|---:|---:|
| MoE: Fused EP W4A8 Kernel | 6430.40 | **139.791** | 48.02% | 42.43% | 1,838 |
| EP Collective: Metadata All-Gather (layer.py:1209) | 1725.86 | **37.519** | 12.89% | 11.39% | 1,838 |
| EP Collective: FP8 Act All-Gather (TC/SC) | 977.04 | **21.240** | 7.30% | 6.45% | 3,676 |
| CSA2: Core Attention Kernel | 928.33 | **20.181** | 6.93% | 6.13% | 16,002 |
| CSA2: Fused Output Projection (wo_a/wo_b) | 451.58 | **9.817** | 3.37% | 2.98% | 3,676 |
| mHC: Shifted Post/Pre RMS & Mix | 365.28 | **7.941** | 2.73% | 2.41% | 20,139 |
| Indexer: FP8 Dense Logits | 337.15 | **7.329** | 2.52% | 2.22% | 411 |
| Attn Preproc: QA/QB/Compress RoPE | 317.12 | **6.894** | 2.37% | 2.09% | 5,910 |
| CSA2: KV Cache Gather/Publish (SC) | 314.52 | **6.837** | 2.35% | 2.08% | 26,405 |
| Indexer: Candidate Gather & TopK (SC/TC) | 314.17 | **6.830** | 2.35% | 2.07% | 6,931 |
| MoE: Router/Permute/Scatter/Aux | 260.69 | **5.667** | 1.95% | 1.72% | 178,961 |
| Dense FP8: Linear Matmul (util.py:92) | 248.03 | **5.392** | 1.85% | 1.64% | 8,450 |
| MoE: Combine Kernel | 120.53 | **2.620** | 0.90% | 0.80% | 1,838 |
| Engram: Device Hash/Proj/Gating | 112.98 | **2.456** | 0.84% | 0.75% | 3,811 |
| Indexer: FP8 Sparse/Gathered Logits | 111.14 | **2.416** | 0.83% | 0.73% | 480 |
| Other XLA Ops | 110.21 | **2.396** | 0.82% | 0.73% | 39,899 |
| Dense FP8: Dynamic W8A8 Act Quant (util.py:316/326) | 104.20 | **2.265** | 0.78% | 0.69% | 8,268 |
| XLA Layout / Copy / Pad / Slice | 74.86 | **1.627** | 0.56% | 0.49% | 379,248 |
| SWA: Sliding Window Attention & Cache | 51.86 | **1.127** | 0.39% | 0.34% | 38,849 |
| Dense BF16 GEMM / Linear | 34.99 | **0.761** | 0.26% | 0.23% | 2,388 |
| Other Collective | 0.03 | **0.001** | 0.00% | 0.00% | 1,838 |
| **Total XLA Ops (`TPU:0`)** | **13390.99** | **291.108** | **100.00%** | **88.37%** | **750,856** |

### 7.2 Top-25 HLO Operations (`prefill_32k` `get_hlo_stats`, `total_self_time_ms_all_records = 26918.47 ms`, `total_records = 39604`)

| # | Trace Name | HLO Op | Occ | Self (ms) | Share (%) | Per-Call (us) | Fusion / Fused With | Source (`file:line`) |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `all-gather.2` | `all-gather` | 91 | 882.81 | 0.48% | 9701.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 2 | `all-gather.8` | `all-gather` | 91 | 519.97 | 0.28% | 5714.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 3 | `all-gather.14` | `all-gather` | 91 | 510.71 | 0.28% | 5612.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 4 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.57` | `custom-call` | 91 | 431.85 | 0.24% | 4745.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 5 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.53` | `custom-call` | 91 | 426.97 | 0.23% | 4692.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 6 | `all-gather.20` | `all-gather` | 91 | 410.75 | 0.22% | 4513.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.46` | `custom-call` | 91 | 396.42 | 0.22% | 4356.3 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.54` | `custom-call` | 91 | 371.57 | 0.20% | 4083.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.62` | `custom-call` | 91 | 365.85 | 0.20% | 4020.3 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.60` | `custom-call` | 91 | 361.20 | 0.20% | 3969.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.79` | `custom-call` | 91 | 359.46 | 0.20% | 3950.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.56` | `custom-call` | 91 | 356.74 | 0.20% | 3920.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.59` | `custom-call` | 91 | 353.99 | 0.19% | 3890.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 14 | `all-gather.24` | `all-gather` | 91 | 353.63 | 0.19% | 3886.0 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.65` | `custom-call` | 91 | 347.63 | 0.19% | 3820.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.45` | `custom-call` | 91 | 345.58 | 0.19% | 3797.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.52` | `custom-call` | 91 | 345.36 | 0.19% | 3795.2 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.40` | `custom-call` | 90 | 344.67 | 0.19% | 3829.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.55` | `custom-call` | 91 | 340.94 | 0.19% | 3746.5 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.51` | `custom-call` | 91 | 336.83 | 0.18% | 3701.4 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.44` | `custom-call` | 91 | 335.22 | 0.18% | 3683.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.74` | `custom-call` | 91 | 334.95 | 0.18% | 3680.8 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.73` | `custom-call` | 91 | 334.44 | 0.18% | 3675.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.58` | `custom-call` | 91 | 333.94 | 0.18% | 3669.6 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |
| 25 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.42` | `custom-call` | 91 | 314.14 | 0.17% | 3452.1 | `null` (`[]`) | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` |

### 7.3 Distinct Custom-Call & Collective Kernels (`prefill_32k`, Verbatim HLO `call_shapes` with `{layout}`)

| Representative Op | HLO Op | Per-Call (us) | Source (`file:line`) | Operand Shapes (with `{layout}`) | Output Shapes (with `{layout}`) |
|---|---|---:|---|---|---|
| `all-gather.2` | `all-gather` | 9701.2 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/layer.py:1209` | `s32[1,1,14720]{2,1,0:T(1,128)S(1)}` | `s32[16,1,14720]{2,1,0:T(1,128)S(1)}` |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2_i3_lhscache32.57` | `custom-call` | 4745.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2525` | `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}`, `s32[24,16]{1,0:T(8,128)}` (+13 more; full list in JSON) | `f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[869,128]{1,0:T(8,128)}`, `f8e4m3fn[197120,40,128]{2,1,0:T(8,128)(4,1)}`, `f32[1590,128]{1,0:T(8,128)}` |
| `csa2.160.x` | `custom-call` | 425.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1036` | `s32[65]{0:T(128)S(1)}`, `s32[2048]{0:T(1024)S(1)}`, `s32[2048]{0:T(1024)S(1)}`, `s32[37,64]{1,0:T(8,128)S(1)}` (+6 more; full list in JSON) | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` |
| `fp8_paged_mqa_logits_dense.7` | `custom-call` | 2903.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/dense_logits.py:528` | `s32[65]{0:T(128)}`, `s32[2048]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[2048,32,128]{2,1,0:T(32,128)(4,1)}` (+4 more; full list in JSON) | `f32[2048,65536]{1,0:T(8,128)}` |
| `fused_output_projection.84.refs_0_` | `custom-call` | 219.4 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/output_projection.py:494` | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}`, `f8e4m3fn[4096,8192]{1,0:T(32,128)(4,1)}`, `f32[1,8192]{1,0:T(1,128)}`, `f8e4m3fn[8192,5120]{1,0:T(32,128)(4,1)}` (+1 more; full list in JSON) | `bf16[2048,5120]{1,0:T(8,128)(2,1)}` |
| `_post_pre_rms_jax.244` | `custom-call` | 92.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/mhc/shifted_post_pre_rms.py:442` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `bf16[2048,20480]{1,0:T(8,128)(2,1)}`, `f32[4,2048]{1,0:T(4,128)S(1)}`, `f32[4,4,2048]{2,1,0:T(4,128)S(1)}` (+3 more; full list in JSON) | `bf16[2048,20480]{1,0:T(8,128)(2,1)}`, `bf16[2048,5120]{1,0:T(16,128)(2,1)}`, `f32[24,2048]{1,0:T(8,128)S(1)}`, `f32[1,2048]{1,0:T(1,128)S(1)}` |
| `qb_rope_t512_h16_s8.48.q_hbm` | `custom-call` | 132.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[2048,64]{1,0:T(8,128)}` | `bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` |
| `moe_v2_combine_t2048_k6_b64.59` | `custom-call` | 65.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2784` | `s32[12288]{0:T(1024)}`, `f32[12288]{0:T(1024)}`, `f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}` | `bf16[2048,5120]{1,0:T(16,128)(2,1)}` |
| `fp8_gathered_mqa_logits.7` | `custom-call` | 979.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/sparse_logits.py:408` | `s32[2049]{0:T(1024)}`, `s32[8192]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[2048,32,128]{2,1,0:T(32,128)(4,1)}` (+2 more; full list in JSON) | `f32[2048,16384]{1,0:T(8,128)}` |
| `qa_rope_t512.40` | `custom-call` | 61.6 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[2048,1280]{1,0:T(8,128)(2,1)}`, `bf16[2048,512]{1,0:T(8,128)(2,1)S(1)}` |
| `rope_quant.12` | `custom-call` | 57.7 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `s32[2048]{0:T(1024)}`, `bf16[2048,32,128]{2,1,0:T(8,128)(2,1)}`, `f32[131072,64]{1,0:T(8,128)}` | `f8e4m3fn[2048,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[2048,32]{1,0:T(8,128)}` |
| `write_packed_fp8_pages.7` | `custom-call` | 134.2 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/cache.py:383` | `s32[2049]{0:T(1024)S(1)}`, `s32[2048]{0:T(1024)S(1)}`, `s32[33,2048]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) | `s32[33423360,128]{1,0:T(8,128)}`, `s32[33423360,128]{1,0:T(8,128)}` |
| `tpu_custom_call.5` | `custom-call` | 98.0 | `vllm_torchtpu/kernels/deepseek_v4/mhc/post_kernel.py:103` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `bf16[2048,20480]{1,0:T(8,128)(2,1)}`, `f32[2048,4]{1,0:T(8,128)}`, `f32[2048,16]{1,0:T(8,128)}` | `bf16[2048,20480]{1,0:T(8,128)(2,1)}` |
| `shard_map.62` | `custom-call` | 6.2 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/router_ops.py:227` | `f32[2048,384]{1,0:T(8,128)S(1)}`, `f32[2048,384]{1,0:T(8,128)S(1)}` | `f32[6,2048]{1,0:T(8,128)S(1)}`, `s32[6,2048]{1,0:T(8,128)S(1)}` |
| `gather_page_ids.10` | `custom-call` | 28.8 | `vllm_torchtpu/kernels/deepseek_v4/core_attention/sparse_mla.py:115` | `s32[2048,512]{1,0:T(8,128)S(1)}`, `s32[2048,512]{1,0:T(8,128)S(1)}` | `s32[2048,512]{1,0:T(8,128)S(1)}` |
| `rope.6` | `custom-call` | 39.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `s32[2048]{0:T(1024)}`, `bf16[2048,128]{1,0:T(8,128)(2,1)}`, `f32[131072,64]{1,0:T(8,128)}` | `bf16[2048,128]{1,0:T(8,128)(2,1)}` |
| `delayed_pre_flat_jax.3` | `custom-call` | 75.3 | `vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:239` | `bf16[2048,20480]{1,0:T(8,128)(2,1)}`, `bf16[20480,128]{1,0:T(8,128)(2,1)}`, `f32[2048,4]{1,0:T(8,128)S(1)}` | `f32[2048,24]{1,0:T(8,128)S(1)}`, `f32[2048,1]{1,0:T(8,128)S(1)}`, `bf16[2048,5120]{1,0:T(16,128)(2,1)}` |
| `compress_rope_ratio2_t512_c512.5` | `custom-call` | 40.5 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `s32[4096]{0:T(1024)S(1)}`, `s32[5]{0:T(128)S(1)}`, `s32[4096]{0:T(1024)S(1)}`, `s32[5]{0:T(128)S(1)}` (+8 more; full list in JSON) | `bf16[2048,512]{1,0:T(16,128)(2,1)}`, `s32[2048,128]{1,0:T(8,128)}`, `f32[2048,1]{1,0:T(8,128)S(1)}`, `s32[33423360,128]{1,0:T(8,128)}` (+1 more; full list in JSON) |
| `moe_v2_combine_t512_k6_b64.76` | `custom-call` | 19.3 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/fused_moe_v2/kernel.py:2784` | `s32[3072]{0:T(1024)}`, `f32[3072]{0:T(1024)}`, `f8e4m3fn[3456,40,128]{2,1,0:T(8,128)(4,1)}` | `bf16[512,5120]{1,0:T(16,128)(2,1)}` |
| `qa_rope_t256.40` | `custom-call` | 25.8 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `bf16[512,5120]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[5120,1792]{1,0:T(32,128)(4,1)}`, `f32[1792]{0:T(1024)S(1)}`, `bf16[1280]{0:T(1024)(128)(2,1)S(1)}` (+2 more; full list in JSON) | `bf16[512,1280]{1,0:T(8,128)(2,1)S(1)}`, `bf16[512,512]{1,0:T(8,128)(2,1)S(1)}` |
| `compress_rope_ratio1_t256_c256.1` | `custom-call` | 23.0 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `bf16[2048,5120]{1,0:T(8,128)(2,1)}`, `bf16[5120,512]{1,0:T(8,128)(2,1)}`, `bf16[512]{0:T(512)(128)(2,1)S(1)}`, `s32[2048,1]{1,0:T(8,128)S(1)}` (+2 more; full list in JSON) | `bf16[2048,512]{1,0:T(16,128)(2,1)}`, `s32[2048,128]{1,0:T(8,128)}`, `f32[2048,1]{1,0:T(8,128)S(1)}` |
| `qb_rope_t32_h16_s8.60.q_hbm` | `custom-call` | 22.2 | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `bf16[32,1280]{1,0:T(8,128)(2,1)}`, `f8e4m3fn[1280,32768]{1,0:T(32,128)(4,1)}`, `f32[32768]{0:T(1024)}`, `f32[32,64]{1,0:T(8,128)}` | `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}` |

### 7.4 Ranked Levers (`prefill_32k`, Prefill Phase)

| Rank | Kind | Phase | Share (% Wall) | Source Tool | Summary | Next Step |
|---:|---|---|---:|---|---|---|
| 1 | `kernel-block` | `prefill` | **42.4%** | `query_events_db, get_hlo_stats` | Monolithic 40L FP4 W4A8 routed MoE kernel consumes 139.791 ms/chunk (42.4% of 329.43 ms wall / 48.0% of device ops; ~3.49 ms/L, including 55.6 ms of redundant Decoder L20-39 MoE inside 124.1 ms [46.0%] of full-stack Decoder prefill work). source_file omitted (remote /dev/shm tree, no local copy or live server; HLO source: fused_moe_v2/kernel.py:2525). | Switch --execution full to --execution ced (20L CED cuts Decoder L20-39 prefill completely, dropping prefill chunk time 2.20x from 329.4 to 150.0 ms as confirmed in optimized-ced-dspark-pc), then capture LLO debug info to optimize fused_ep_moe_v2 tiling. |
| 2 | `load-imbalance` | `prefill` | **11.4%** | `query_events_db, get_hlo_stats` | C=8 < DP=16 cross-DP straggler barrier wait inside the 8 indexer-layer metadata all-gather ops (layer.py:1209: L2 9.64 ms, L8 7.09 ms, L14 6.96 ms, L20 4.86 ms, L24 3.69 ms, L28/32/36 1.06-1.17 ms) burns 37.519 ms/chunk (11.4% wall / 12.9% device ops) because half of the 16 DP ranks lack active 32K prefill requests. | Switch sharding from DP=16/TP=1 to true DP=8/TP=2/EP=16 so C=8 populates 100% of DP ranks (eliminating straggler wait and halving attention/indexer latency). |
| 3 | `host-critical-path` | `prefill` | **8.8%** | `query_events_db` | Synchronous Layer 14 cross-host Gloo Engram stall (26.786 ms p50 embedding->execute_as_strided; _prepare_engram 25.15 ms p50, gloo:all_to_all 12.36 ms p50, gloo:all_gather 2.99 ms p50) plus pre-embedding/dispatch overhead (2.93 ms) stalls TPU:0 for 28.980 ms/chunk (8.8% wall). | Enable host-local /dev/shm Engram (--no-engram-across-dp --engram-dp-shm) with split-encoder async overlap (eliminated 99.7% of prefill host gap to 0.083 ms in optimized-ced-dspark-pc). |
| 4 | `exposed-collective` | `prefill` | **6.5%** | `query_events_db, get_hlo_stats` | Exposed TensorCore wait on 40 SparseCore-offloaded FP8 activation all-gathers (all-gather.*.cloned.1.call-done.refs_11_: 561-676 us/L exposed out of 839 us/L SC busy = 33.1% overlap) totals 21.240 ms/chunk (6.5% wall). | Enable 20L CED (cuts to 20 layers -> ~10.8 ms/chunk) and widen SparseCore async overlap window. |
| 5 | `kernel-block` | `prefill` | **6.1%** | `query_events_db, get_hlo_stats` | 40L core CSA2 attention kernel consumes 20.181 ms/chunk (6.1% wall, ~426 us/L in bucket 2048). source_file omitted (remote /dev/shm tree, no local copy or live server; HLO source: csa2.py:1036). | Enable 20L CED (halves prefill CSA2 calls) and TP=2 (halves Q heads per device from 64 to 32). |
| 6 | `kernel-block` | `prefill` | **3.0%** | `query_events_db, get_hlo_stats` | 40L fused_output_projection (wo_a/wo_b) consumes 9.817 ms/chunk (3.0% wall, ~219 us/L in bucket 2048). source_file omitted (remote /dev/shm tree, no local copy or live server; HLO source: output_projection.py:494). | Enable 20L CED and TP=2. |

---

## 8. Saved Raw Tool Outputs & Reproducibility

All raw `xprof 2.24.4` JSON outputs, Events DB SQL query outputs, and exported HLO module texts are archived under:
`<xprof-tool-artifact>`

- Structured JSON result: `<xprof-tool-artifact>`
- Diagnostic report: `<xprof-tool-artifact>`
