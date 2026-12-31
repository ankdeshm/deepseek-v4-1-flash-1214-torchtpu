# Full-Device 3-Phase XProf Analysis: DeepSeek-V4.1-Flash-1214 (`vllm-torchtpu` `fleet-4x-dp8-ep8-ced-dspark-opt`, Cloud TPU v7x-16)

- **Status:** `reported` (all 3 requested phase directories — 24 `.xplane.pb` rank files covering 100% of Host 0's 4 physical chips / 8 TensorCores / 16 SparseCores + 8 host CPU workers — validated and analyzed end-to-end)
- **Profiler version:** `xprof 2.24.4` (`python3 -m xprof.cli.xprof_cli`)
- **Workload configuration (from request & `capture_manifest.json`):** `deepseek-ai/DeepSeek-V4.1-Flash-1214` on Cloud TPU `v7x-16` configured as **4 independent single-host `2x2x1` replicas of `DP=8 / EP=8`** behind `prefix_router.py` (**zero inter-host ICI**; profiled on Host 0: `decode_c16` at `c=16` [`isl=512, osl=192, completed_reqs=68`], `decode_c256` at `c=64` per host [= fleet `c=256`, `isl=512, osl=192, completed_reqs=130`], `prefill_32k` at `c=4` per host [= fleet `c=16`, `isl=32768, osl=16, completed_reqs=19`]). Launch flags: `execution=ced`, `moe=fused_ep_w4a8`, `model_plan.profile=agentx-dp8-ep-dspark`, `engram_config={cpu_offload:true, embedding_across_dp:false, dp_shared_memory:true}`, `enable_prefix_caching + swa_bounded_replay`, `kv_cache_dtype=fp8`, `block_size=256`, `max_num_batched_tokens=2048`, `max_num_seqs=64`, `compile_sizes=[16,64,96,192,384,2048]`, `speculative_config={method:dspark, num_speculative_tokens:5}`, `LIBTPU_INIT_ARGS=--xla_tpu_dvfs_p_state=7`.
- **Session run namespace & artifacts:** `<xprof-artifacts>/` *(Note: request `run_id` `<xprof-run>` had no initialized run directory, and the requested `report_path` escaped the run's artifact root; per execution contract, all artifacts, the report, and session journal entries live under the active session namespace `<xprof-run>`.)*
- **Reference baselines compared:**
  - `vllm-torchtpu` v7x-16 `DP=32/EP=32` cold baseline: `vllm_v7x16_dp32_baseline_cold_xprof.md`
  - `sglang-torchtpu` v7x-16 `4× DP=8/EP=8` optimized (`push_fused_moe` + DSpark): `sglang_v7x16_optimized_fused_ep_dspark_xprof.md`
  - Analytic TPU v7x-16 Roofline SoL model: `deepseek_v41_flash_v7x16_roofline.md`

---

## 1. Executive Summary (Measured vs. Inferred)

### 1.1 Measured Headline Results
1. **Verified `dvfs_p_state=7` Clock Boost & Massive Hardware Utilization Surge Across All 3 Phases:**
   - `get_roofline_model` confirms **`time_scale_multiplier = 1.15789`** (`1.15758` in `prefill_32k`) vs `1.0` in baseline — directly confirming `--xla_tpu_dvfs_p_state=7` (`+15.8%` clock scaling).
   - **Device Duty Cycle (`get_overview`, across all 4 chips `rank0/2/4/6`):** surged to **`86.5%–86.7%`** (`decode_c16`), **`91.8%–91.9%`** (`decode_c256`), and **`97.1%–97.3%`** (`prefill_32k`) — up dramatically from `58.0% / 48.9% / 49.1%` in `vllm` DP=32 baseline and beating `sglang` optimized (`62.0% / 78.7% / 62.8%`) in every phase.
   - **Physical HW MXU Utilization (`get_utilization_viewer` dev0, whole capture, across all 4 chips):** jumped to **`10.33%–11.90%`** (`rank0: 10.33%`, `6.5×` vs DP=32 baseline `1.59%`, `1.96×` vs SGLang `5.27%`) in `decode_c16`, **`12.72%–14.70%`** (`rank0: 12.72%`, `2.62×` vs baseline `4.85%`, `1.48×` vs SGLang `8.58%`) in `decode_c256`, and **`16.21%–18.23%`** (`rank0: 16.21%`, `2.23×` vs SGLang `7.27%`) in `prefill_32k`.
   - **Physical HW HBM BW Utilization (`get_utilization_viewer` dev0):** **`15.76%–16.01%`** (`decode_c16`, `2.54×` vs baseline `6.22%`), **`17.25%–17.52%`** (`decode_c256`, `2.10×` vs baseline `8.21%`), and **`17.75%–18.06%`** (`prefill_32k`, `1.20×` vs SGLang `14.82%`).
   - **Peak HBM Usage (`get_memory_profile`, across all 4 chips):** **`94.53–94.61 / 94.74 GiB` (`99.78%–99.86%`, only `0.13–0.21 GiB` free, `60.5%–68.6%` fragmentation)** in `decode_c16`; **`94.42–94.43 GiB` (`99.66%–99.67%`, `0.31–0.32 GiB` free, `27.3%–53.5%` fragmentation)** in `decode_c256`; **`94.52 GiB` (`99.77%`, `0.21–0.22 GiB` free, `29.5%–48.2%` fragmentation)** in `prefill_32k`. With `48` local experts/TC (`42.43 GiB` weights) + aggressive KV pool reservation (`84.6–84.7 GiB` heap + `9.85 GiB` stack), HBM headroom is near zero (`~0.2–0.3 GiB`).
   - **LLO / VREG Spills (`get_llo_analysis`):** **`UNAVAILABLE` (`reason: LLO_DATA_ABSENT`)** in all 3 traces (`--xla_xprof_register_llo_debug_info=true` was not set). Zero `PJRT_Client_Compile` events occurred in any phase.
2. **Exact Pure-Phase Step Cadences & Host Idle Gaps (`query_events_db`, `rank0 TPU:0` `XLA Modules`, exact identity `active + idle_gap = wall_cadence`):**
   - **`decode_c16` (pure `T=64` DSpark K=5 cycle, `n=62` steady `LM16` steps out of `77` `D` + `17` interleaved `P` steps):**
     - **TPU Active / Cycle:** **`16.733 ms` p50** (`8.31 ms` 20L Encoder `T=64` + `5.89 ms` 20L Decoder `T=64` + `0.47 ms` LM Head + `0.11 ms` DSpark Context KV + **`1.43 ms` DSpark Draft `T=40`** + `0.17 ms` aux; `15.22 ms` XLA Ops self-time).
     - **Total Host Idle Gap:** **`3.047 ms` p50 (`15.3%` wall; `3.289 ms` avg)** — decomposed into **`0.743 ms` p50 (`0.904 ms` avg) Engram L1 wait between `ENC_L0` and `ENC_L1_13`**, **`0.024 ms` at L14** (fully hidden), **`~0.03 ms` between Verify → LM Head → Context KV → Draft** (**zero draft↔verify bubble!** vs SGLang's `7.2–9.0 ms`!), and **`1.632 ms` p50 post-draft async dispatch gap**.
     - **Pure-Decode Wall Cadence:** **`19.852 ms` p50** (`20.207 ms` avg; overall mixed `76 D + 17 P` cadence: `20.228 ms` p50 / `36.726 ms` avg) — **`1.18×` faster for a full K=5 DSpark cycle than DP=32 baseline was for 1 token (`23.46 ms`), and `1.63×` faster per K=5 cycle than SGLang optimized (`32.35 ms`)!**
   - **`decode_c256` (pure `T=64` DSpark K=5 cycle, `n=61` steady `LM64` steps out of `63` `D` + `32` heavily interleaved `P` steps):**
     - **TPU Active / Cycle (pure `D`):** **`17.631 ms` p50** (`9.02 ms` 20L Encoder `T=64` + `6.39 ms` 20L Decoder `T=64` + `0.51 ms` LM Head + `0.11 ms` DSpark Context KV + **`1.41 ms` DSpark Draft `T=80`** + `0.20 ms` aux; `15.86 ms` XLA Ops).
     - **Total Host Idle Gap (pure `D`):** **`2.824 ms` p50 (`13.7%` wall; `3.133 ms` avg)** (`0.828 ms` p50 `L0→L1` Engram L1 wait + `1.460 ms` p50 post-draft gap) — **`2.46×` smaller than DP=32 baseline (`6.93 ms`) and `4.51×` smaller than SGLang (`12.73 ms`)!**
     - **Pure-Decode Wall Cadence:** **`20.674 ms` p50** (`20.875 ms` avg) at `c=64`/host (`8 seqs/DP-rank`, fleet `c=256`) — **`1.64×` faster for K=5 than DP=32 baseline for `k=1` (`34.00 ms`)** *(note: SGLang's `decode_c256` trace [`61.32 ms`] ran at `c=256`/host = `32 seqs/DP-rank` = fleet `c=1024`, a `4×` higher per-rank batch load, so the two `decode_c256` traces are not directly load-matched).*
     - **Interleaved `T=2048` Mixed Prefill+Decode Steps (`n=32`: `29` `DEC_T192` + `3` `DEC_T384`, `33.7%` of all steps / `51.6%` of Wave-2 steps / `74.4%` of TPU time!):** **`103.589 ms` p50** (`DEC_T192`: `103.42 ms` active + `0.17 ms` gap) and **`114.393 ms` p50** (`DEC_T384`: `114.22 ms` active + `0.17 ms` gap), pulling overall mixed mean cadence from `20.94 ms` up to **`49.274 ms` avg** (`21.452 ms` p50)!
   - **`prefill_32k` (`execution=ced` `T=2048` 20L Encoder + `T=16` 20L Decoder, `n=72` `DEC_T16` + `8` `DEC_T192` chunks = `81` complete chunks):**
     - **Steady `T=2048` CED Chunk (`n=44` `LM64` / `14` `LM8` / `14` `LM16`):** **`102.95–108.62 ms` active** (`105.316 ms` p50 primary bucket: `97.89 ms` 20L Encoder `T=2048` + `4.50 ms` 20L Decoder `T=16` + `0.51 ms` LM Head + `0.62 ms` Context KV + `1.39 ms` DSpark Draft `T=40` + `0.47 ms` aux; `104.06 ms` XLA Ops).
     - **Inter-Chunk Host Idle Gap:** **`0.128 ms` p50 (`0.1%` wall) / `1.706 ms` avg (`1.6%` wall)** — **`250×` smaller median (`19×` smaller mean)** than DP=32 baseline (`32.55 ms` p50)!
     - **Steady Wall Cadence per `T=2048` Chunk:** **`105.998 ms` p50** (`107.455 ms` p50 / `108.618 ms` avg across all 81 chunks) — **`5.08×` faster per 2048-token chunk than DP=32 40L baseline (`538.92 ms`), `3.53×` faster per token than SGLang 40L optimized (`186.88 ms × 2 = 373.76 ms`), and `46.4%` of the analytic 20L CED `4× DP=8/EP=8` Roofline SoL (`49.13 ms/chunk`)!**
3. **Host-Local `/dev/shm` Engram Completely Eliminated Cross-Host Gloo:**
   - Across all 3 phases, **`gloo:all_gather = 0` and `gloo:all_to_all = 0`** (eliminating the `2.69–14.3 ms` `gloo:all_gather` + `0.83–15.49 ms` `gloo:all_to_all` serialized in DP=32 baseline!). `_prepare_engram` dropped to **`0.685 ms` (`decode_c16`), `0.676 ms` (`decode_c256`), and `1.713 ms` (`prefill_32k`)** (`7×–15×` faster!), and intra-host `_dp_coordinated_step` (`gloo:all_reduce`) dropped `5.1×–6.1×` (`12.13/11.28 ms -> 1.98/2.22 ms`).
4. **Intra-Host `EP=8` Collectives vs. Baseline `EP=32` Inter-Host ICI:**
   - Verified verbatim in HLO (`replica_groups={{0,1,2,3,4,5,6,7}}`): token activation `all-gather` (`layer.py:1205`) dropped **`2.64×`** in `decode_c16` (`1.776 -> 0.673 ms` despite `4×` larger `T=64` bucket), **`4.64×`** in `decode_c256` (`3.139 -> 0.676 ms`), and **`14.63×`** in `prefill_32k` (`52.692 -> 3.602 ms`, combining EP=8 + 20L CED).
   - `fused_ep_moe_v2` (`g48`, `EP=8`, `has_communication=true`) dropped **`2.70×–4.3×` per layer** in `T=2048` prefill (`7.71 ms/L -> 1.60–2.86 ms/L`, total `308.24 ms -> 37.34 ms` = **`8.25×` faster per chunk** with 20L CED!) and **`1.40×` faster** in `decode_c256` pure decode (`6.686 -> 4.777 ms`) despite holding `4×` more experts (`48` vs `12`).

### 1.2 Top Inferred Bottlenecks & Key Diagnostic Takeaways
1. **Prefill `c=4`/host (`16` fleet) Leaves Half the 8 DP Ranks in `execute_dummy_batch`, Creating a `16.52 ms` (`15.6%`) 3-Layer Indexer `all-gather` Barrier Wall:** Across all 8 TensorCores of Host 0 (`rank0..rank7`), `fp8_paged_mqa_logits_dense + all-gather(L2, L8, L14)` is conserved within `1.3%` at **`1,680–1,703 ms`** (`rank4 TPU:0` ran `97` real steps with `867.9 ms` MQA + `813.3 ms` AG, while `rank0 TPU:1` ran `36` real / `80` dummy steps with `282.6 ms` MQA + `1,397.3 ms` AG). Keeping all 8 DP ranks uniformly loaded (`c >= 8`/host) immediately reclaims `~12–15 ms/chunk` (`~12–15%` prefill speedup toward `~90 ms/chunk`).
2. **Decode `c=16` & `c=256` Are Now Dominated by `fused_ep_moe_v2` (`g48`, `22.6%–23.1%` Wall), Residual Host Gaps (`13.7%–15.3%` Wall — `~0.8 ms` Engram L1 Wait After 1-Layer `ENC_L0` + `~1.5 ms` Post-Draft Dispatch), and Heavy Mixed Prefill Interleaving (`32/95` Steps in `decode_c256`):** In `decode_c16`, `2` seqs/rank × `6` tokens = `12` tokens still pads `5.3×` into `T=64` (never using compiled `T=16`), and in `decode_c256`, `32` interleaved `T=2048` prefill steps (`103.6–114.4 ms`) inflate mean step latency `2.38×` (`20.67 -> 49.27 ms`).
3. **Critical Trace Evidence Behind vLLM's DSpark Acceptance Drop (`0.13–0.15` in Mixed Prefill+Decode 2-Wave Runs — Section 7):** While XProf traces do not record runtime token IDs or acceptance counts, `decode_c256` exposes **three concrete, measured trace anomalies** during Wave-2 mixed prefill+decode (`t >= 787.9 ms`, `62` steps):
   - **(i) CED Sparse Aux-Hidden Zero-Fill Scatter into DSpark Context KV (`pid=6412833195715410390` / `4644710162348763959` → `pid=1616501336536106473`, `dflash.py:846`):** On all `32` mixed `T=2048` steps in `decode_c256` (`51.6%` of Wave-2 steps!), CED `L20..39` Decoder runs only on `192` (`29×`) or `384` (`3×`) bounded-replay tokens; `index_copy` zero-initializes three `bf16[2049,5120]` buffers (`broadcast.10`) and scatters ONLY those `192`/`384` rows before `dflash.py:846` projects `f8e4m3fn[2048,15360] -> bf16[2048,5120]` and publishes into DSpark's 3-layer KV cache (`publish_swa_word_pool`) — leaving non-replayed prompt positions either zeroed or omitted from DSpark's draft context KV!
   - **(ii) Wave-2 Spec-Decode Metadata & Lookback Churn:** `$speculative_decoding_manager.py:428 upload` jumps **`8.0×`/step** (`6` calls in 33 Wave-1 pure decode steps vs `90` calls in 62 Wave-2 mixed steps), `$token_lookback.py:146 compiled_shift_lookback_token_ids` fires `0 -> 14` times (with `8` `block_table.swap_row` events), and `get_spec_decode_metadata` slows `3.3×` (`0.065 -> 0.213 ms`).
   - **(iii) Rapid `T=64 ↔ T=2048` Async Spec-Substitution Bucket Toggling (`33` switches in `decode_c256`):** `_substitute_placeholder_token_scatter`, `subtract_num_rejected_tokens_sub`, `extract_draft_token_ids_index`, and `_layout_draft_block_clamp` toggle continuously between `T=2048` and `T=64` compiled variants across mixed waves (while zero recompiles, zero DSpark skips, and zero draft↔verify TPU sync gaps occurred).

---

## 2. All-8-Rank Device Coverage, Read Durations & Cost-Model Caveats

### 2.1 Complete Coverage Matrix Across Ranks `0..7` (Host 0 of 4 Single-Host Replicas)

On Cloud TPU v7x (dual-chiplet, 2 TensorCores + 4 SparseCores per physical chip), **even ranks (`rank0, rank2, rank4, rank6`) own physical Chips `0, 1, 2, 3`** and record full device timelines for **both** TensorCores (`TPU:0`, `TPU:1`), **all 4 SparseCores** (`TPU:0 SC0/1`, `TPU:1 SC0/1`), periodic hardware performance counters (`device=0` only), HBM memory profile, and `cpu:0` host worker events. **Odd ranks (`rank1, rank3, rank5, rank7`) record `/host:CPU` (`cpu:0`) only** (`device_core_count = 0`, `device_type = "CPU"`, zero TPU planes). Thus Host 0's complete **`DP=8/EP=8` replica (8/8 TensorCores, 16/16 SparseCores)** is 100% covered across the 4 even rank files, while **Hosts 1–3 (the other 3 independent replicas = 24/32 TensorCores of the v7x-16 fleet)** are untraced.

| Phase (`Session`, Read Time) | Rank (Role) | File Size | `TPU:0` XLA Ops (Excl. Counters) | `TPU:1` XLA Ops (Excl. Counters) | `cpu:0` Host Events | Duty Cycle / Idle | HW MXU / HBM / ICI (Rd/Wr) / SC | Peak HBM (`Free`, `Frag`) |
|---|---|---:|---:|---:|---:|---|---|---|
| **`decode_c16`**<br>(`2026_12_31_14_18_04`, `332 s`) | `rank0` (Chip 0) | `828 MiB` | `1,404,658` (`2,964.5 ms`) | `1,407,503` (`2,965.2 ms`) | `4,772,293` | `86.7%` / `13.6%` | `10.33%` / `15.82%` / `1.97/2.47%` / `0.59%` | `94.54 GiB` (`0.20`, `65.2%`) |
| | `rank2` (Chip 1) | `826 MiB` | `1,405,692` (`2,961.3 ms`) | `1,406,294` (`2,961.0 ms`) | `4,656,118` | `86.5%` / `13.7%` | `11.23%` / `15.76%` / `2.28/2.40%` / `0.59%` | `94.61 GiB` (`0.13`, `68.6%`) |
| | `rank4` (Chip 2) | `820 MiB` | `1,405,755` (`2,963.4 ms`) | `1,405,870` (`2,963.3 ms`) | `4,462,882` | `86.7%` / `13.6%` | `11.90%` / `16.01%` / `2.60/2.30%` / `0.59%` | `94.55 GiB` (`0.19`, `60.5%`) |
| | `rank6` (Chip 3) | `817 MiB` | `1,405,807` (`2,960.2 ms`) | `1,405,811` (`2,960.3 ms`) | `4,435,917` | `86.5%` / `13.7%` | `10.40%` / `15.87%` / `2.64/2.31%` / `0.60%` | `94.53 GiB` (`0.21`, `66.5%`) |
| | `rank1,3,5,7` (Odd) | `76–81 MiB` | `0` (CPU-only) | `0` (CPU-only) | `4.35M–4.68M` | `0.0%` (CPU) | `N/A` (no TPU plane) | `N/A` |
| **`decode_c256`**<br>(`2026_12_31_14_19_58`, `319 s`) | `rank0` (Chip 0) | `745 MiB` | `1,346,335` (`4,292.8 ms`) | `1,346,368` (`4,293.1 ms`) | `5,190,945` | `91.8%` / `8.4%` | `12.72%` / `17.27%` / `2.47/3.14%` / `0.70%` | `94.43 GiB` (`0.31`, `33.7%`) |
| | `rank2` (Chip 1) | `744 MiB` | `1,346,297` (`4,292.4 ms`) | `1,346,396` (`4,292.3 ms`) | `5,201,104` | `91.8%` / `8.4%` | `14.03%` / `17.39%` / `2.90/2.99%` / `0.70%` | `94.43 GiB` (`0.31`, `43.5%`) |
| | `rank4` (Chip 2) | `735 MiB` | `1,346,318` (`4,291.9 ms`) | `1,346,330` (`4,291.3 ms`) | `4,901,712` | `91.8%` / `8.4%` | `14.70%` / `17.52%` / `3.24/2.87%` / `0.70%` | `94.42 GiB` (`0.32`, `27.3%`) |
| | `rank6` (Chip 3) | `740 MiB` | `1,346,395` (`4,291.9 ms`) | `1,346,282` (`4,292.5 ms`) | `4,938,205` | `91.9%` / `8.3%` | `12.72%` / `17.25%` / `3.27/2.88%` / `0.70%` | `94.42 GiB` (`0.32`, `53.5%`) |
| | `rank1,3,5,7` (Odd) | `83–91 MiB` | `0` (CPU-only) | `0` (CPU-only) | `4.70M–5.21M` | `0.0%` (CPU) | `N/A` (no TPU plane) | `N/A` |
| **`prefill_32k`**<br>(`2026_12_31_14_21_47`, `280 s`) | `rank0` (Chip 0) | `543 MiB` | `1,201,791` (`8,641.1 ms`) | `1,198,615` (`8,640.5 ms`) | `3,895,184` | `97.1%` / `3.3%` | `16.21%` / `17.75%` / `3.34/4.09%` / `0.86%` | `94.52 GiB` (`0.22`, `29.5%`) |
| | `rank2` (Chip 1) | `552 MiB` | `1,198,556` (`8,609.7 ms`) | `1,203,492` (`8,609.7 ms`) | `3,922,640` | `97.1%` / `3.3%` | `18.23%` / `17.99%` / `3.84/3.92%` / `0.90%` | `94.52 GiB` (`0.21`, `35.5%`) |
| | `rank4` (Chip 2) | `540 MiB` | `1,201,314` (`8,590.8 ms`) | `1,200,164` (`8,590.3 ms`) | `3,918,410` | `97.3%` / `3.3%` | `17.66%` / `18.06%` / `4.06/3.85%` / `1.00%` | `94.52 GiB` (`0.21`, `34.0%`) |
| | `rank6` (Chip 3) | `548 MiB` | `1,198,778` (`8,640.6 ms`) | `1,201,928` (`8,640.8 ms`) | `3,906,998` | `97.1%` / `3.3%` | `16.87%` / `17.91%` / `4.38/3.75%` / `0.92%` | `94.52 GiB` (`0.22`, `48.2%`) |
| | `rank1,3,5,7` (Odd) | `68 MiB` | `0` (CPU-only) | `0` (CPU-only) | `3.91M–3.94M` | `0.0%` (CPU) | `N/A` (no TPU plane) | `N/A` |

### 2.2 What XProf's Cost Model Cannot See & Capture-Window Caveats
1. **Opaque Custom Calls (`52.65% / 59.81% / 59.52%` of whole-capture device self-time):** `fused_ep_moe_v2_*`, `csa2`, `fused_output_projection`, `qb_rope_*`, `qa_rope_*`, `fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`, `_post_pre_rms_jax`, `moe_v2_combine`, `compress_rope_*`, and `rope_quant` carry `0` XLA cost-model FLOPs (`flops_provenance: "mixed"`, `derived_flops_fraction: 0.2848 / 0.3103 / 0.3817`, `has_opaque_custom_calls: true`). Consequently `get_roofline_model` `compute_efficiency_percent` (`2.79% / 3.56% / 3.90%`) is a strict lower bound; **use `get_utilization_viewer` periodic hardware counters (`10.33%–18.23%` MXU) for physical compute utilization.**
2. **XLA Static Roofline HBM BW Corruption (`1700.52% / 1379.45% / 877.34%`):** In `get_top_hlo_ops` (`top_by_bytes_accessed`), `publish_swa_word_pool.call-start.*.update` (`6,242.3 GB` each in `0.006–0.039 ms`) and `csa2_banked_word_scale_gather.call-start.*.update` (`4,261.8–5,580.9 GB` each in `0.004–0.005 ms`) corrupt static `hbm_bw_gibs` to `58,379 / 47,357 / 30,119 GiB/s`. **Use `get_utilization_viewer` hardware counters (`15.76%–18.06%`) exclusively for physical HBM BW utilization.**
3. **Hardware Trace Buffer Saturation Tail (`Trace Buffers Dropped` on `XLA TraceMe`):** Because all 3 captures recorded dense multi-second bursts (`9.16 s`, `11.08 s`, `15.01 s` host windows), the TPU on-chip `XLA Ops` trace buffer filled after **`3.43 s` (`94` steps) in `decode_c16`**, **`4.68 s` (`95` steps) in `decode_c256`**, and **`8.92 s` (`81` full chunks) in `prefill_32k`**, dropping the trailing `4.63 s / 5.38 s / 5.33 s` TPU op events cleanly without truncating interior steps. Host CPU timelines and periodic hardware counters cover the full capture window; active traffic ran continuously during the dropped tail (confirmed by `86.7% / 91.8% / 97.1%` duty cycle).
4. **Missing LLO Debug Info (`LLO_DATA_ABSENT`):** Static LLO bundle schedules, register pressure, and VREG spill counts are unavailable without `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` (omit `--xla_xprof_enable_custom_call_tracing=true`).
5. **Untraced Fleet Replicas (`24/32` TensorCores on Hosts 1–3):** Host 0's `DP=8/EP=8` replica is 100% traced (`8/8` TCs), but `prefix_router.py` load balance across Hosts 1–3 cannot be verified from Host 0 traces alone.

---

## 3. Consolidated Per-Phase Hardware Metrics & Requested Fields (`rank0`, with 4-Chip Range)

**TPU v7x per-TensorCore ceilings (`get_roofline_model` `device_info` + `get_memory_profile`):** Nominal peak BF16-normalized compute = `1,028,750.0 GFLOP/s` (`time_scale_multiplier = 1.15789` under `dvfs_p_state=7`); Peak HBM BW = `3,433.0 GiB/s` (`3,686.16 GB/s`, ridge = `279.085 FLOP/byte`); Peak VMEM Rd/Wr = `27,180 / 19,932 GiB/s`; HBM capacity = `94.74 GiB/core`.

| Metric (Source Tool) | `decode_c16` (`rank0` [4-Chip Range]) | `decode_c256` (`rank0` [4-Chip Range]) | `prefill_32k` (`rank0` [4-Chip Range]) |
|---|---:|---:|---:|
| **Pure-Phase Step Shape** (`query_events_db` + HLO) | `ENC T=64 + DEC T=64 + LM16 + DRAFT T=40` (`n=62` steady; `+14` LM64, `+17` `P`) | `ENC T=64 + DEC T=64 + LM64 + DRAFT T=80` (`n=61` pure `D`; `+32` `P` `T=2048`) | `ENC T=2048 + DEC T=16 + LM64/8/16 + DRAFT T=40` (`n=72` + `8` `DEC T=192`) |
| **Pure-Phase TPU Active / Step p50** (`query_events_db`) | **`16.733 ms`** (`15.22 ms` XLA Ops) | **`17.631 ms`** (`15.86 ms` XLA Ops)<br>*(Mixed `P` `T=2048`: `103.42 ms`)* | **`105.316 ms`** (`104.06 ms` XLA Ops)<br>*(Range `102.95–108.62 ms`)* |
| **Pure-Phase Host Idle Gap p50 (`%` Wall)** (`query_events_db`) | **`3.047 ms` (`15.3%`)** (`3.289 ms` avg)<br>*(`L0→L1`: `0.743 ms`; post-draft: `1.632 ms`)* | **`2.824 ms` (`13.7%`)** (`3.133 ms` avg)<br>*(`L0→L1`: `0.828 ms`; post-draft: `1.460 ms`)* | **`0.128 ms` (`0.1%`)** (`1.706 ms` avg = `1.6%`) |
| **Pure-Phase Steady Wall Cadence p50 (Avg)** (`query_events_db`) | **`19.852 ms`** (`20.207 ms` avg)<br>*(All `76D+17P`: `20.23` p50 / `36.73` avg)* | **`20.674 ms`** (`20.875 ms` avg)<br>*(All `63D+32P`: `21.45` p50 / **`49.27` avg**)* | **`105.998 ms`** (`107.535 ms` avg)<br>*(All `81` chunks: `107.46` p50 / `108.62` avg)* |
| **`duty_cycle_percent`** (`get_kpi_metrics` / `get_overview`) | **`"86.7%"`** [`86.5%–86.7%`] (`13.6%` idle) | **`"91.8%"`** [`91.8%–91.9%`] (`8.4%` idle) | **`"97.1%"`** [`97.1%–97.3%`] (`3.3%` idle) |
| **`mxu_utilization_percent`** (`get_utilization_viewer` dev0) | **`10.33%`** [`10.33%–11.90%`]<br>*(`BF16 3.44%`, `FP8 6.89%`, `matpush 11.06%`)* | **`12.72%`** [`12.72%–14.70%`]<br>*(`BF16 4.10%`, `FP8 8.62%`, `matpush 12.28%`)* | **`16.21%`** [`16.21%–18.23%`]<br>*(`BF16 5.22%`, `FP8 10.99%`, `matpush 12.87%`)* |
| **Derived Active-Window MXU Proxy** (`MXU / duty_cycle`) | `~11.91%` [`11.91%–13.73%`] | `~13.86%` [`13.84%–16.01%`] | `~16.69%` [`16.69%–18.77%`] |
| **HW HBM BW Util — Whole Capture** (`get_utilization_viewer`) | **`15.82%`** [`15.76%–16.01%`] (`Rd 81.6%`) | **`17.27%`** [`17.25%–17.52%`] (`Rd 79.6%`) | **`17.75%`** [`17.75%–18.06%`] (`Rd 73.0%`) |
| **Derived Active-Window HBM BW Proxy** (`HBM / duty_cycle`) | `~18.25%` (`~626 GiB/s`) | `~18.81%` (`~646 GiB/s`) | `~18.28%` (`~628 GiB/s`) |
| **HW ICI Util (Read / Write)** (`get_utilization_viewer`) | **`1.97% / 2.47%`** [`1.97–2.64 / 2.30–2.47%`] | **`2.47% / 3.14%`** [`2.47–3.27 / 2.87–3.14%`] | **`3.34% / 4.09%`** [`3.34–4.38 / 3.75–4.09%`] |
| **HW Vector ALU / Scalar / VPU / VMEM Ld-St** (`get_utilization_viewer`) | `11.14% / 2.14% / 6.59% / 9.88%–6.90%` | `13.51% / 2.46% / 8.07% / 11.60%–8.36%` | `16.81% / 2.80% / 10.35% / 14.27%–11.23%` |
| **HW SparseCore (`SC Vector Issue`) / Droop** (`get_utilization_viewer`) | **`0.59%`** [`0.59–0.60%`] / `0.36%` | **`0.70%`** [`0.70%`] / `0.54%` | **`0.86%`** [`0.86–1.00%`] / `0.51%` |
| **TC–SC Concurrent Execution Ratio** (`analyze_async_overlap`) | **`99.75%`** (`517.0 / 518.3 ms` SC busy) | **`99.82%`** (`811.8 / 813.3 ms` SC busy) | **`99.91%`** (`2,787.0 / 2,789.4 ms` SC busy) |
| **Async Op Overlap Ratio** (`analyze_async_overlap`) | **`69.44%`** (`copy 90.2%`, `call 44.9%`, `slice 97.8%`) | **`78.38%`** (`copy 89.1%`, `call 59.4%`, `slice 97.7%`) | **`88.71%`** (`copy 90.9%`, `call 77.3%`, `slice 98.0%`) |
| **`roofline_utilization`** (`get_kpi_metrics`, **corrupted**) | `"1700.52%"` (`compute_eff=2.79%`, invalid HBM) | `"1379.45%"` (`compute_eff=3.56%`, invalid HBM) | `"877.34%"` (`compute_eff=3.90%`, invalid HBM) |
| **`peak_hbm_gib`** (`get_kpi_metrics` / `get_memory_profile`) | **`94.54 GiB`** [`94.53–94.61`] (`0.20` free, `65.2%` frag) | **`94.43 GiB`** [`94.42–94.43`] (`0.31` free, `33.7%` frag) | **`94.52 GiB`** [`94.52`] (`0.22` free, `29.5%` frag) |
| **`tc_idle_ms_average` / `tc_infeed_ms_average`** (`get_overview`) | `"0.00"` / `"0.00"` *(no step markers)* | `"0.00"` / `"0.00"` *(no step markers)* | `"0.00"` / `"0.00"` *(no step markers)* |
| **`sc_idle_ms_average`** (`get_overview` / `none`) | `null` *(not emitted without step markers)* | `null` *(not emitted without step markers)* | `null` *(not emitted without step markers)* |

---

## 4. Exact Per-Phase Architecture Block Breakdown (Pure Compiled Module Stacks)

Under `execution=ced`, each forward pass splits the 20-layer Causal Encoder at the two Engram injection sites (`L0`, `L1–13`, `L14–19`) plus one 20-layer Decoder module (`L20–39`), followed back-to-back on TPU (`<0.04 ms` total internal gap) by `LM_HEAD`, `DSPARK_CTX_KV`, and `DSPARK_DRAFT` (3L `g16` Fused-EP FP4 MoE + draft LM head). Table values normalize `get_hlo_stats --limit=0` self-time by exact effective 2-TC invocations per module.

| Architecture Block (Dispatcher Source) | `decode_c16` Pure `T=64` (`15.22 ms` Ops) | `decode_c256` Pure `T=64` (`15.86 ms` Ops) | `decode_c256` Mixed `T=2048/192` (`101.48 ms` Ops) | `prefill_32k` CED `T=2048/16` (`104.06 ms` Ops) |
|---|---:|---:|---:|---:|
| **MoE — Fused-EP v2 FP4 (`g48`, `EP=8`, `has_comm=true`)** (`fused_moe_v2/kernel.py:2525`) | **`4.476 ms` (`29.41%`)** | **`4.777 ms` (`30.12%`)** | **`46.208 ms` (`45.53%`)** | **`37.340 ms` (`35.88%`)** |
| **Collectives — EP=8 `all-gather` (Indexer Barriers L2/L8/L14/L20)** (`layer.py:1209`) | *(in Router: `0.24 ms`)* | *(in Router: `0.13 ms`)* | **`5.707 ms` (`5.62%`)** | **`16.517 ms` (`15.87%`)** |
| **Collectives — EP=8 `all-gather` (Token Activation)** (`layer.py:1205`) | `0.673 ms` (`4.42%`) | `0.676 ms` (`4.26%`) | `3.973 ms` (`3.92%`) | `3.602 ms` (`3.46%`) |
| **Collectives — EP=8 `all-gather` (Non-Indexer Router)** (`layer.py:1209`) | `0.763 ms` (`5.01%`) | `0.526 ms` (`3.32%`) | `0.839 ms` (`0.83%`) | `0.896 ms` (`0.86%`) |
| **MoE — Routing, Prep & Combine** (`fused_moe_v2/layer.py`, `ragged_gather_v2.py`) | `1.338 ms` (`8.79%`) | `1.347 ms` (`8.49%`) | `4.188 ms` (`4.13%`) | `3.560 ms` (`3.42%`) |
| **Attention — CSA2 Sparse Attention** (`csa2/csa2.py:1036`) | `0.817 ms` (`5.37%`) | `0.734 ms` (`4.63%`) | `8.680 ms` (`8.55%`) | `9.204 ms` (`8.85%`) |
| **Attention — Fused Output Projection (`wo_a/wo_b`)** (`output_projection.py:494`) | `1.052 ms` (`6.91%`) | `1.059 ms` (`6.67%`) | `5.143 ms` (`5.07%`) | `5.041 ms` (`4.84%`) |
| **Attention — Q/K Prep + RoPE** (`qb_rope.py:411`, `qa_rope.py:266`) | `1.032 ms` (`6.78%`) | `1.051 ms` (`6.62%`) | `3.865 ms` (`3.81%`) | `4.056 ms` (`3.90%`) |
| **Dense FP8 Linears & Shared Expert** (`quantized_matmul/util.py:92`) | `1.013 ms` (`6.66%`) | `1.022 ms` (`6.44%`) | `4.681 ms` (`4.61%`) | `4.510 ms` (`4.33%`) |
| **Attention — Indexer (FP8 MQA Logits + TopK)** (`dense_logits.py:528`) | `0.435 ms` (`2.86%`) | `0.969 ms` (`6.11%`) | `3.889 ms` (`3.83%`) | `5.314 ms` (`5.11%`) |
| **Attention — CSA2 KV Cache Gather/Publish** (`csa2/cache.py:374`) | `0.222 ms` (`1.46%`) | `0.214 ms` (`1.35%`) | `3.208 ms` (`3.16%`) | `2.755 ms` (`2.65%`) |
| **Attention — SWA (L0–1 Sliding Window)** (`csa2/paged_swa.py`) | `0.338 ms` (`2.22%`) | `0.340 ms` (`2.14%`) | `0.583 ms` (`0.57%`) | `0.658 ms` (`0.63%`) |
| **mHC — Shifted Post/Pre RMS & Hyper-Connections** (`shifted_post_pre_rms.py:442`) | `0.705 ms` (`4.63%`) | `0.712 ms` (`4.49%`) | `4.426 ms` (`4.36%`) | `4.145 ms` (`3.98%`) |
| **Engram — Device HBM / Gating / Hash** (`engram.py`, `engram_hash.py`) | `0.042 ms` (`0.28%`) | `0.042 ms` (`0.27%`) | `1.685 ms` (`1.66%`) | `1.929 ms` (`1.85%`) |
| **Target LM Head** (`vllm/model_executor/layers/utils.py:91`) | `0.468 ms` (`3.07%`) | `0.509 ms` (`3.21%`) | `0.515 ms` (`0.51%`) | `0.511 ms` (`0.49%`) |
| **DSpark — Context KV Projection & Publish** (`dflash.py:846`) | `0.090 ms` (`0.59%`) | `0.090 ms` (`0.57%`) | `0.533 ms` (`0.52%`) | `0.601 ms` (`0.58%`) |
| **DSpark Draft (3L `g16` MoE + Attn + EP=8 AG + LM Head)** (`dspark.py:620`) | `1.345 ms` (`8.83%`) | `1.386 ms` (`8.74%`) | `1.386 ms` (`1.37%`) | `1.365 ms` (`1.31%`) |
| **Misc / Elementwise / Norms / Copies** | `0.412 ms` (`2.71%`) | `0.407 ms` (`2.57%`) | `1.972 ms` (`1.94%`) | `2.057 ms` (`1.98%`) |
| **Sum: Active XLA Ops / Step / Core** | **`15.219 ms` (`100%`)** | **`15.863 ms` (`100%`)** | **`101.483 ms` (`100%`)** | **`104.060 ms` (`100%`)** |
| *Total TPU Module Active Time (incl. module/barrier overhead)* | *`16.733 ms` p50* | *`17.631 ms` p50* | *`103.420 ms` p50* | *`105.316 ms` p50* |
| *Host Idle Gap p50 (`%` of Wall Cadence)* | *`+3.047 ms` (`15.3%`)* | *`+2.824 ms` (`13.7%`)* | *`+0.166 ms` (`0.2%`)* | *`+0.128 ms` (`0.1%`)* |
| **Steady-State Wall Cadence p50** | **`19.852 ms`** | **`20.674 ms`** | **`103.589 ms`** | **`105.998 ms`** |

---

## 5. Direct Quantitative 3-Way Comparison (vLLM Opt vs. vLLM DP=32 Baseline vs. SGLang Opt vs. Roofline SoL)

| Dimension | **vLLM Opt (`4× DP=8/EP=8` CED + DSpark, DVFS P7)** | vLLM Baseline (`DP=32/EP=32`, 40L, `k=1`) | SGLang Opt (`4× DP=8/EP=8`, 40L, `push_fused_moe` + DSpark) | Analytic Roofline SoL (`4× DP=8/EP=8`, `k=5`/`20L CED`) |
|---|---|---|---|---|
| **Decode `c=16` Pure Wall Cadence (Active / Gap)** | **`19.85 ms` K=5** (`16.73` act / **`3.05` gap**) | `23.46 ms` `k=1` (`14.02` act / `9.11` gap) — **vLLM Opt `1.18×` faster for K=5 vs `k=1`!** | `32.35 ms` K=5 (`21.81` act / `10.08` gap) — **vLLM Opt `1.63×` faster!** | `~10.35 ms` (`b=64 k=5`) |
| **Decode `c=256` Pure Wall Cadence (Active / Gap)** | **`20.67 ms` K=5** (`17.63` act / **`2.82` gap**, `c=64`/host = `8` seqs/rank)<br>*(Mixed `63D+32P` avg: `49.27 ms`)* | `34.00 ms` `k=1` (`26.94` act / `6.93` gap) — **vLLM Opt `1.64×` faster for K=5 vs `k=1`!** | `61.32 ms` K=5 (`48.54` act / `12.73` gap, `c=256`/host = `32` seqs/rank `192` toks — `4×` higher batch load, not load-matched) | **`14.16 ms`** (`b=256 k=5`: `20.67 ms` = **`68.5%` of SoL**!) |
| **Prefill per `2048` Tokens/Rank Wall Cadence (Active / Gap)** | **`106.00 ms` (`20L CED`)** (`105.32` act / **`0.13` p50 gap**; `108.62` avg) | `538.92 ms` (`40L Full`, `507.1` act / `32.55` gap) — **vLLM Opt `5.08×` faster!** | `373.76 ms` (`2 × 186.88 ms` `40L Full`, `1024` chunk) — **vLLM Opt `3.53×` faster/tok!** | **`49.13 ms`** (`786.1 ms / 16` 20L CED: **`46.4%` of SoL**!) |
| **DSpark Draft Module Latency (`K=5`)** | **`1.40–1.43 ms`** (3L `g16` Fused-EP + LM Head, **zero draft↔verify gap!**) | `N/A` (no DSpark) | `2.97 ms` (`c16`) / `4.34 ms` (`c256`) (legacy AR + `gmm_v2` + `7.2–9.0 ms` gap!) | Included in `k=5` SoL |
| **MoE + EP Collectives (`decode_c256` Pure / `prefill_32k` per 2048 toks)** | `7.33 ms` (`c256` pure) / **`61.92 ms`** (`prefill` incl. `16.5 ms` idx skew!) | `16.12 ms` (`c256` `k=1`) / `427.56 ms` (`prefill` 40L EP=32) | `14.78 ms` (`c256` `bs=32`) / `128.78 ms` (`2 × 64.39 ms` 40L) | `11.60 ms` (`b=256 k=5`) / `37.2 ms` (`20L` SoL) |
| **SWA + Indexer + mHC (`prefill_32k` per 2048 toks)** | **`0.66` SWA + `5.31` Idx + `4.15` mHC = `10.12 ms`** | `1.14` + `6.24` + `7.57` = `14.95 ms` | `57.12` SWA + `43.24` Idx + `35.56` mHC = **`135.92 ms`** (`13.4×` slower!) | `~14 ms` combined |
| **Host Engram (`_prepare_engram` / Gloo)** | **`0.68 / 0.68 / 1.71 ms`** (`0` `gloo:all_gather`, `0` `gloo:all_to_all` via `/dev/shm`!) | `4.91 / ~17 / ~25 ms` (cross-host `gloo:all_gather` + `all_to_all`!) | `<0.15 ms` (host-local `memfd`, zero cross-host Gloo) | Unmodelled host |
| **HW MXU Util (`decode_c16` / `c256` / `prefill_32k`)** | **`10.33% / 12.72% / 16.21%`** (`rank0`; up to `18.23%` on `rank2`) | `1.59% / 4.85% / 0.74%` *(diluted)* | `5.27% / 8.58% / 7.27%` *(11.58% active)* | Roofline peak |
| **HW HBM BW Util (`decode_c16` / `c256` / `prefill_32k`)** | **`15.82% / 17.27% / 17.75%`** | `6.22% / 8.21% / 1.13%` *(diluted)* | `17.30% / 18.22% / 14.82%` | Roofline peak |
| **Peak HBM (`Free`, `Frag`)** | **`94.43–94.61 / 94.74 GiB` (`0.13–0.32` free, `27–69%` frag!)** | `77.23–77.29 GiB` (`17.5` free, `20.5%` frag) | `85.12–85.25 GiB` (`9.5` free, `35–38%` frag) | `42.43 GiB` weights + `41.89 GiB` KV (`92%`) |

*Note on Roofline `b=256 k=5` SoL Comparison:* At `decode_c256` (`c=256` fleet = `8` seqs/TC, `T=64` compiled bucket), vLLM Opt's pure K=5 active time (`17.63 ms`) is **`1.25×` of the `14.16 ms` analytic `4× DP=8/EP=8` `b=256 k=5` SoL** (`19.85–20.67 ms` wall = **`68.5%` of SoL** — assisted by `dvfs_p_state=7`'s `+15.8%` clock boost!). In `prefill_32k`, removing the `16.52 ms` `c=4` dummy-rank indexer skew brings chunk time to `~89.5 ms` (`~55%` of the `49.13 ms` 20L CED SoL, with `fused_ep_moe_v2` `37.34 ms` accounting for most of the remaining gap).

---

## 6. Deep-Dive Diagnostics: Intra-Host EP=8, Cross-Rank Indexer Skew & `/dev/shm` Engram

### 6.1 Mathematical Proof of `prefill_32k` Indexer Load Imbalance Across All 8 TensorCores
In `prefill_32k` (`c=4` per host across 8 DP ranks), Host 0's 8 DP ranks executed vastly unequal shares of real vs. dummy chunks (`rank4`: `97` `execute_model` / `23` `execute_dummy_batch`; `rank0`: `33` `execute_model` / `83` `execute_dummy_batch`). Summing `fp8_paged_mqa_logits_dense` (`mqa_ms`) + the 3 encoder indexer-layer `all-gather` barriers (`all-gather.1` L2, `all-gather.7` L8, `all-gather` L14) across all 8 TensorCores proves an exact conservation law:

| Logical Rank (Chip / TC) | Real `execute_model` / `execute_dummy_batch` | `fp8_paged_mqa_logits_dense` (`mqa_ms`) | `all-gather` L2+L8 (`ag_enc`) | `all-gather` L14 (`ag_enc2`) | **Conserved Sum (`mqa + ag`)** |
|---|---:|---:|---:|---:|---:|
| Rank 0 (`Chip 0 TPU:0`) | `33` / `83` | `355.79 ms` | `920.98 ms` | `421.36 ms` | **`1,698.13 ms`** |
| Rank 1 (`Chip 0 TPU:1`) | `36` / `80` | `282.58 ms` | `952.94 ms` | `444.38 ms` | **`1,679.90 ms`** |
| Rank 2 (`Chip 1 TPU:0`) | `43` / `74` | `355.72 ms` | `913.01 ms` | `419.66 ms` | **`1,688.39 ms`** |
| Rank 3 (`Chip 1 TPU:1`) | `50` / `67` | `397.14 ms` | `895.54 ms` | `410.28 ms` | **`1,702.96 ms`** |
| **Rank 4 (`Chip 2 TPU:0`, busiest)** | **`97` / `23`** | **`867.85 ms`** | **`558.50 ms`** | **`254.79 ms`** | **`1,681.14 ms`** |
| Rank 5 (`Chip 2 TPU:1`) | `80` / `39` | `644.46 ms` | `708.45 ms` | `330.95 ms` | **`1,683.86 ms`** |
| Rank 6 (`Chip 3 TPU:0`) | `53` / `65` | `355.16 ms` | `912.36 ms` | `414.80 ms` | **`1,682.32 ms`** |
| Rank 7 (`Chip 3 TPU:1`) | `61` / `56` | `355.68 ms` | `913.96 ms` | `419.51 ms` | **`1,689.15 ms`** |

Every single one of the 8 TensorCores sits within **`1.3%`** of **`1,688 ms`**. On non-indexer layers, the exact same `s32[8,1,14720]` router `all-gather` executes in **`33–34 us/call`**; at L2, L8, and L14 it spikes **`165×`** to **`5,661 / 5,607 / 5,284 us/call` (`16.52 ms/chunk` = `15.87%` active)** solely because faster/dummy DP ranks stall waiting for whichever rank holds the longest 32K KV history.

### 6.2 Host-Local `/dev/shm` Engram & Residual Decode Gap Anatomy
- **Cross-host Gloo eliminated:** `gloo:all_gather = 0` and `gloo:all_to_all = 0` in all 3 phases. Host Engram prep (`_prepare_engram`: `0.685 / 0.676 / 1.713 ms` p50; `gather_weight_scale`: `0.243 / 0.218 / 0.882 ms`; `h2d_submit`: `0.044 ms`; `h2d_wait`: `0.066 / 0.062 / 0.325 ms`; `MapDmaBuffer`: `0.005–0.006 ms`) runs entirely host-locally.
- **Residual decode host gap (`3.05 ms` in `decode_c16`, `2.82 ms` in `decode_c256`):**
  1. **`ENC_L0 → ENC_L1_13` Engram L1 wait (`0.743 ms` p50 / `0.904 ms` avg in `c16`; `0.828 ms` p50 / `1.110 ms` avg in `c256`):** Because `ENC_L0(T64)` runs only 1 layer (`0.35–0.99 ms`), it finishes before CPU Engram L1 staging completes, exposing `~0.8 ms` idle gap. By contrast, `ENC_L1_13(T64)` (`5.1–5.7 ms`) hides Engram L14 completely (`L13→L14` gap = **`0.024 ms` p50**!).
  2. **`DSPARK_DRAFT → next ENC_L0` async dispatch (`1.632 ms` p50 in `c16`; `1.460 ms` p50 in `c256`):** Driven by async output extraction, `dflash` host metadata prep (`_build_attn_metadata_for_draft` `0.33–0.56 ms`, `propose` `2.28–2.42 ms` partially overlapped), `stage_block_table_uploads` (`0.38–0.39 ms`), `aot_compile.py:237` (`0.64–0.65 ms`), and intra-host `_dp_coordinated_step` (`gloo:all_reduce` `1.98–2.22 ms`).
  3. **Zero Verify↔Draft Sync Gap:** `DEC_L20_39 → LM_HEAD → DSPARK_CTX_KV → DSPARK_DRAFT` chains continuously on TPU with `0.004–0.011 ms` gaps (`~0.03 ms` total).

---

## 7. Forensic Analysis of vLLM DSpark Acceptance Drop (`0.13–0.15`) in Mixed Prefill+Decode 2-Wave Runs

*Methodological note:* XProf traces record HLO ops, tensor shapes, module timelines, and host Python spans — **not** runtime token IDs or per-step accepted-token counts. Below we strictly separate **directly measured trace evidence** in `decode_c256` (and `decode_c16`) from **inferred root-cause hypotheses** to verify in server source code.

### 7.1 Directly Measured Trace Evidence (`decode_c256`, `rank0`)
1. **Heavy Mixed Prefill+Decode Interleaving During Wave 2 (`t = 787.9..4,791.4 ms`):**
   - Steps `0..32` (`t = 110.4..787.8 ms`, Wave 1): **33 consecutive pure decode (`D`) steps** (`ENC_T64 + DEC_T64 + LM64 + CTX64 + DSPARK80`, `20.67 ms` p50).
   - Steps `33..94` (`t = 787.9..4,791.4 ms`, Wave 2, `62` steps): **`32` `T=2048` mixed prefill+decode (`P`) steps (`51.6%` of Wave-2 steps; `33.7%` of all steps; `74.4%` of total TPU active time)** heavily interleaved with `30` `D` steps — including uninterrupted streaks of **5 (`steps 50..54`) and 9 (`steps 76..84`, `958 ms` solid) consecutive `T=2048` steps** (`DEC_T192` `29×` at `103.6 ms` + `DEC_T384` `3×` at `114.4 ms`). *(In `decode_c16`, only `17/94` steps = `18.1%` were `T=2048` mixed steps.)*
2. **CED Sparse `192/384 → 2049` Zero-Filled Aux-Hidden Scatter Feeding `dflash.py:846` (`_update_draft_kv_cache_from_target`):**
   - On every **pure decode (`D`) step** (`n=63`), all `64` tokens run through `DEC_L20_39(T64)`, `pid=1801575647110261409` scatters all `64` rows into three `bf16[65,5120]` buffers, and `pid=1831700780523289454` (`dflash.py:846`) projects `f8e4m3fn[64,15360] → f32[64,5120]` + `qa_rope_t64_kv` + `publish_swa_word_pool` (`s32[512]`).
   - On every **mixed `P` step** (`29` `DEC_T192` + `3` `DEC_T384` in `decode_c256`), `ENC_L0..19` processes `T=2048` tokens, **but under `execution=ced + swa_bounded_replay`, `DEC_L20_39` processes ONLY `192` (`29×`) or `384` (`3×`) bounded-replay + decode tokens**. Immediately afterward, `pid=6412833195715410390` (`T=192`) / `pid=4644710162348763959` (`T=384`) executes `broadcast.10` (`bf16[] -> bf16[2049,5120]`, zero-fill!) + `3 × scatter_fusion` scattering ONLY `bf16[192,5120]` / `bf16[384,5120]` into `bf16[2049,5120]`. Immediately after `LM_HEAD(64b)`, **`pid=1616501336536106473` (`dflash.py:846`) takes those 3 `bf16[2048,5120]` tensors**, concatenates `cat/cat -> bf16[2048,15360]`, projects `f8e4m3fn[2048,15360] × f8e4m3fn[15360,5120] -> bf16[2048,5120]`, runs `qa_rope_t256_kv.{3,4,5}`, and publishes into DSpark's 3-layer paged KV pool (`publish_swa_word_pool.{3,4,5}` `s32[8192] -> s32[33423360,128]`).
   - *(Identical behavior occurs on `prefill_32k` via `pid=13719227298957100102` scattering `bf16[16,5120]` into zero-filled `bf16[2049,5120]`.)*
3. **Wave-2 Spec-Decode Upload, Lookback Shift & Bucket-Switching Churn (Wave 1 `33` steps vs. Wave 2 `62` steps):**
   - `$speculative_decoding_manager.py:428 upload`: **`6` calls (`0.18/step`) in Wave 1 → `90` calls (`1.45/step`, `8.0×` jump!) in Wave 2** (`54` total in `decode_c16`).
   - `$token_lookback.py:146 compiled_shift_lookback_token_ids` (`pid=8902703648154272899`): **`0` in Wave 1 → `14` in Wave 2** (alongside `8` `block_table.swap_row` events).
   - `$speculative_decoding_manager.py:279 get_spec_decode_metadata`: **`0.065 ms` → `0.213 ms` (`3.3×` slower)**; `$ced.py:47 coordinate_decoder_replay`: **`1.826 ms` → `2.591 ms` (`+42%`)**.
   - Async spec-substitution pipeline (`_substitute_placeholder_token_scatter`, `subtract_num_rejected_tokens_sub`, `extract_draft_token_ids_index`, `_layout_draft_block_clamp`) toggled **`33` times** between `T=2048` (`12959176324537230667` / `8940209239583091760`) and `T=64` (`14130109412845942316` / `876000397347325053`) compiled variants.
4. **Ruled-Out Causes (Directly Disproved by Trace):**
   - **No XLA recompiles:** `PJRT_Client_Compile = 0`.
   - **No DSpark skip/disable:** `dspark_L620C0__dflash_forward_and_sample_stack` (`2198906207434540690`/`11569998481969183010`) and `rejection_sampler` (`14443287791362547200`) ran on **`95/95` (`100%`)** steps in `decode_c256`.
   - **No draft↔verify sync bubble or DP dummy starvation:** `DEC→LM→CTX→DRAFT` gaps stayed `0.004–0.011 ms`; all 8 DP ranks ran `183` real `execute_model` vs only `6` `execute_dummy_batch`.

### 7.2 Inferred Hypotheses for Code Audit (Ranked)
1. **Primary Suspect (`execution=ced + swa_bounded_replay` × `dflash.py:846` Context KV Corruption/Omission):** Because `execution=ced` skips `L20..39` Decoder on non-replayed prompt tokens (e.g., first `~384` of `512` prompt tokens), the three `bf16[2049,5120]` aux-hidden buffers fed to `dflash.py:846` contain zeros outside the `192`/`384` replayed positions. Either DSpark publishes projected zero-vector KV entries for non-replayed prompt tokens, or skips publishing those positions — starving DSpark's 3-layer CSA2 draft attention of valid target hidden-state context on every Wave-2 request prefilled in a mixed CED chunk. **Test:** Compare acceptance rate with `execution=ced` + `swa_bounded_replay` OFF (or full-prompt decoder aux capture) vs ON.
2. **Secondary Suspect (Async Spec-Substitution / Slot-Mapping Interaction Across `T=64 ↔ T=2048` Transitions & `swap_row`):** The `8.0×` jump in `speculative_decoding_manager.py:428 upload`, `14×` `shift_lookback_token_ids`, `8×` `block_table.swap_row`, and `33×` `T=64 ↔ T=2048` bucket toggles in `tpu_runner.py:525` (`_substitute_placeholder_token_scatter`) occur strictly during Wave 2 and warrant checking for stale draft token IDs or misaligned rejection-offset indices across mixed prefill+decode boundaries.

---

## 8. Ranked Optimization Levers (Per Trace, Descending by Share of Steady-State Phase Wall Cadence)

### 8.1 `decode_c16` (`phase: decode`, steady pure `T=64` K=5 cadence = `19.852 ms` p50 = `16.733 ms` active + `3.047 ms` gap)
| Rank | Kind | Share (`wall` / `active`) | Source Tool | Cost Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `kernel-block` | **`22.55%`** / `29.41%` (`4.476 ms`) | `get_hlo_stats, query_events_db` | 40 calls/step of `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g48_c128_nb2_i3_lhscache32` (`g48`, `EP=8`, `has_communication=true`, padded `5.3×` from `12` real tokens/TC into `T=64`); `source_file` omitted (offline trace without server image introspection). | Enable/route `T=16` (`compile_sizes` already includes `16`!) for `c=16` (`2` reqs/rank × `6` = `12` toks) instead of `T=64`, and re-capture with `--xla_xprof_register_llo_debug_info=true`. |
| 2 | `host-critical-path` | **`15.35%`** (`3.047 ms` p50 / `3.289 ms` avg) | `query_events_db` | Residual TPU idle gap split between `ENC_L0→ENC_L1_13` Engram L1 staging stall (`0.743 ms` p50) and `DSPARK_DRAFT→next ENC_L0` async dispatch (`1.632 ms` p50, incl. `aot_compile` `0.64 ms`, `stage_block_table_uploads` `0.39 ms`, intra-host `_dp_coordinated_step` `1.98 ms`). | Pre-stage Engram L1 hashes/DMA before `ENC_L0` (hiding the `0.74 ms` gap like L14's `0.024 ms`) and fuse/overlap post-draft host metadata prep. |
| 3 | `exposed-collective` | **`7.23%`** / `9.43%` (`1.436 ms`) | `get_hlo_stats, query_events_db` | 40 EP=8 token activation `all-gather` (`0.673 ms`, `f8e4m3fn[512,40,128]`) + 40 router `all-gather` (`0.763 ms`, incl. `0.24 ms` at L2/8/14/20). | Routing `c=16` to `T=16` shrinks activation `all-gather` payload `4×` (`512 -> 128`); evaluate `push_fused_moe`-style SparseCore async dispatch. |
| 4 | `kernel-block` | **`6.77%`** / `8.83%` (`1.345 ms` Ops / `1.43 ms` mod) | `get_hlo_stats, query_events_db` | DSpark 3L Draft (`dspark_L620C0__dflash_forward_and_sample_stack`, `T=40` = `8` seqs × 5 padded `4×` from `2` seqs/rank: LM Head `0.65 ms`, `g16` MoE `0.17 ms`, Attn/Other `0.53 ms`); `source_file` omitted (offline trace). | Add a `T=10`/`T=20` (`2–4` seqs) DSpark draft bucket for low-concurrency decode. |
| 5 | `sharding-overhead` | **`6.74%`** / `8.79%` (`1.338 ms`) | `get_hlo_stats, query_events_db` | MoE routing, `sc_ragged_gather_v2`, and scatter/gather packing (`fused_moe_v2`). | Cut `T=64 -> T=16` bucket padding (`4×` fewer routed tokens to pack). |
| 6 | `scheduler-batching` | **`5.80%`** *(overall cadence impact: `19.85 -> 36.73 ms` avg)* | `query_events_db` | `17/94` steps (`18.1%`) in `decode_c16` trigger `103–155 ms` `T=2048` mixed prefill chunks (`1` step ran full 40L `DEC_T2048` at `154.9 ms`), inflating mean cadence `1.85×`. | Use prefill delayer / smaller mixed prefill chunk cap (`max_num_batched_tokens=512/1024`) when protecting low-c TPOT. |
| 7 | `memory-capacity` | **`0.21%`** *(free HBM = `0.13–0.21 GiB`, `60–69%` frag)* | `get_memory_profile` | Peak HBM `94.53–94.61 / 94.74 GiB` (`99.8%` util, `65.2%–68.6%` fragmentation across 6 buckets) leaves near-zero OOM headroom. | Audit allocator fragmentation across the 6 compiled bucket shapes and `gpu_memory_utilization`. |

### 8.2 `decode_c256` (`phase: decode`, steady pure `T=64` K=5 cadence = `20.674 ms` p50 = `17.631 ms` active + `2.824 ms` gap; overall mixed avg = `49.274 ms`)
| Rank | Kind | Share (`wall` / `active`) | Source Tool | Cost Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `scheduler-batching` | **`58.04%`** *(of `49.27 ms` mixed avg cadence; `74.4%` of TPU time)* | `query_events_db` | `32/95` steps (`51.6%` of Wave-2 steps) run `103.6–114.4 ms` `T=2048` mixed prefill+decode chunks (`ENC T=2048 + DEC T=192/T=384`), inflating mean step latency `2.38×` (`20.67 -> 49.27 ms`) and correlating with CED zero-filled aux-hidden scatter into `dflash.py:846` + `8.0×` spec-manager upload churn. | Disaggregate prefill/decode across the 4 single-host replicas (e.g., `1–2` hosts prefill + `2–3` hosts decode) or cap mixed chunk size; audit `dflash.py:846` CED aux-hidden handling to restore DSpark acceptance. |
| 2 | `kernel-block` | **`23.11%`** / `30.12%` (`4.777 ms` pure `D`; `46.21 ms` mixed `P`) | `get_hlo_stats, query_events_db` | 40 calls/step of `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g48_c128_nb2_i3_lhscache32` (`g48`, `EP=8`, `has_communication=true`); `source_file` omitted (offline trace). | Re-capture with `--xla_xprof_register_llo_debug_info=true` to inspect `g48` FP4 HBM/MXU efficiency and ICI overlap. |
| 3 | `host-critical-path` | **`13.66%`** (`2.824 ms` p50 / `3.133 ms` avg pure `D`) | `query_events_db` | Pure-decode TPU idle gap split between `ENC_L0→ENC_L1_13` Engram L1 wait (`0.828 ms` p50 / `1.110 ms` avg) and post-draft async dispatch (`1.460 ms` p50). | Pre-stage Engram L1 before `ENC_L0` and pipeline post-draft host prep (`aot_compile`, `stage_block_table_uploads`, `_dp_coordinated_step`). |
| 4 | `kernel-block` | **`6.70%`** / `8.74%` (`1.386 ms` Ops / `1.41 ms` mod) | `get_hlo_stats, query_events_db` | DSpark 3L Draft (`dspark_L620C0__dflash_forward_and_sample_stack`, `T=80` = `16` seqs × 5, `2×` padded from `8` seqs/rank: LM Head `0.68 ms`, `g16` MoE `0.14 ms`, Attn/Other `0.57 ms`); `source_file` omitted (offline trace). | Audit `dflash.py:846` acceptance rate first (improving acceptance `0.15 -> 3.0+` yields far larger TPOT gains than trimming `1.41 ms`). |
| 5 | `sharding-overhead` | **`6.52%`** / `8.49%` (`1.347 ms` pure `D`; `4.19 ms` mixed `P`) | `get_hlo_stats, query_events_db` | MoE routing, `sc_ragged_gather_v2`, and scatter/gather packing (`fused_moe_v2`). | Fuse router scatter/gather prep into `fused_ep_moe_v2`. |
| 6 | `exposed-collective` | **`5.81%`** / `7.58%` (`1.202 ms` pure `D`; `10.52 ms` mixed `P`) | `get_hlo_stats, query_events_db` | 40 EP=8 token activation `all-gather` (`0.676 ms`) + 40 router `all-gather` (`0.526 ms`) in pure `D` (rising to `5.71 ms` indexer barrier + `3.97 ms` token AG in mixed `P`). | Balance incoming prefill chunks evenly across DP ranks to cut mixed-step `5.71 ms` indexer barriers. |
| 7 | `kernel-block` | **`5.12%`** / `6.67%` (`1.059 ms`) | `get_hlo_stats, query_events_db` | 40 calls/step of `fused_output_projection` (`wo_a/wo_b`, `26.5 us/call`); `source_file` omitted (offline trace). | Audit FP8 weight read bandwidth with LLO debug info. |

### 8.3 `prefill_32k` (`phase: prefill`, steady `T=2048` 20L CED chunk cadence = `105.998 ms` p50 = `105.316 ms` active + `0.128 ms` p50 / `1.706 ms` avg gap)
| Rank | Kind | Share (`wall` / `active`) | Source Tool | Cost Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `kernel-block` | **`35.23%`** / `35.88%` (`37.340 ms`) | `get_hlo_stats, query_events_db` | 20L `T=2048` Encoder (`1.60–2.48 ms/L`) + 20L `T=16` Decoder (`0.064 ms/L`) `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g48_c128_nb2_i3_lhscache32` (`has_communication=true`); `source_file` omitted (offline trace). | Re-capture with `--xla_xprof_register_llo_debug_info=true` to inspect `g48` FP4 MXU saturation (`16.2%–18.2%` HW MXU) and intra-host EP=8 ICI overlap. |
| 2 | `load-imbalance` | **`15.58%`** / `15.87%` (`16.517 ms`) | `get_hlo_stats, query_events_db` | 3 encoder indexer-layer `all-gather` barriers (`L2: 5.63 ms`, `L8: 5.61 ms`, `L14: 5.28 ms`; vs `0.034 ms` on non-indexer layers!), proven conserved (`1,680–1,703 ms`) across all 8 TCs because `c=4`/host leaves half the 8 DP ranks running `execute_dummy_batch`. | Route `>= 8` concurrent prompts per host (or balance prefix-cache misses evenly across all 8 DP ranks) to reclaim **`~12–15 ms/chunk` (`~12–15%` immediate prefill speedup)**! |
| 3 | `kernel-block` | **`8.68%`** / `8.85%` (`9.204 ms`) | `get_hlo_stats, query_events_db` | 20L Encoder `csa2` sparse attention (`388–400 us/call`, `bf16[2048,64,512]`); `source_file` omitted (offline trace). | Re-capture with LLO debug info to audit long-context 32K CSA2 schedule. |
| 4 | `kernel-block` | **`5.01%`** / `5.11%` (`5.314 ms`) | `get_hlo_stats, query_events_db` | FP8 dense MQA indexer (`fp8_paged_mqa_logits_dense` `1,264–1,308 us/call` on active chunks, `f32[2048,65536]`) + SparseCore `block_topk`; `source_file` omitted (offline trace). | Audit `fp8_paged_mqa_logits_dense` LLO schedule on long 32K contexts (also drives Rank #2 barrier skew). |
| 5 | `kernel-block` | **`4.76%`** / `4.84%` (`5.041 ms`) | `get_hlo_stats, query_events_db` | 20L Encoder `fused_output_projection` (`200.5 us/call`, `bf16[2048,64,512] -> bf16[2048,5120]`); `source_file` omitted (offline trace). | Audit MXU saturation with LLO debug info. |
| 6 | `exposed-collective` | **`4.24%`** / `4.32%` (`4.498 ms`) | `get_hlo_stats, query_events_db` | 20 SparseCore-offloaded EP=8 token activation `all-gather` (`3.602 ms`, `f8e4m3fn[16384,40,128]`, `157 us/call` exposed — already `14.6×` faster than DP=32 baseline!) + 17 non-indexer router `all-gather` (`0.896 ms`). | Already small (`4.2%`); push remaining SparseCore `all-gather` overlap closer to 100%. |
| 7 | `other` | **`3.91%`** / `3.98%` (`4.145 ms`) | `get_hlo_stats, query_events_db` | mHC shifted post/pre RMS (`_post_pre_rms_jax` `80.3 us/call`) + `tpu_custom_call` stream mixing (`102 us/call`). | Already `8.6×` faster/token than SGLang (`17.78 ms` per 1024 tokens); minor secondary lever. |

---

## 9. Key Hot Ops & Verbatim Custom-Call Shapes (With `{layout}` Suffixes)

Full verified machine-readable `hot_ops` arrays (top-30 ops + every distinct custom-call family with verbatim operand/output shapes and `{layout}` suffixes from `get_graph_viewer --output_type=short_txt`, fusion membership, and dispatcher stack frames replacing TorchTPU's `pallas.py` wrapper) are archived in `{decode_c16,decode_c256,prefill_32k}/hot_ops_verified.json` and returned in `traces[*].hot_ops`.

| Custom-Call / Op Family (Dispatcher) | `decode_c16` / `decode_c256` Pure `T=64` | `decode_c256` Mixed `T=2048/192` | `prefill_32k` CED `T=2048/16` |
|---|---|---|---|
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g48_c128_nb2_i3_lhscache32` (`fused_moe_v2/kernel.py:2525`) | `w13: f4e2m1fn[48,5120,5120]{2,1,0:T(64,128)(8,1)E(4)}`, `w2: f4e2m1fn[48,2560,5120]{...}` -> `out0: f8e4m3fn[768,40,128]{2,1,0:T(8,128)(4,1)}` (`102–173 us`) | `T=2048` Enc: `out0: f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}` (`2,014–2,842 us`); `T=192` Dec: `out0: f8e4m3fn[1536,40,128]` (`164–201 us`) | `T=2048` Enc: `out0: f8e4m3fn[12672,40,128]{2,1,0:T(8,128)(4,1)}` (`1,596–2,479 us`); `T=16` Dec: `out0: f8e4m3fn[480,40,128]` (`61–83 us`) |
| `fused_ep_moe_v2_fp4w_..._g16_...` DSpark 3L (`fused_moe_v2/kernel.py:2525`) | `c16` (`T=40`): `in f8e4m3fn[320,40,128]` -> `out0 f8e4m3fn[248,40,128]{2,1,0:T(8,128)(4,1)}` (`46–76 us`) | `c256` (`T=80`): `in f8e4m3fn[640,40,128]` -> `out0 f8e4m3fn[368,40,128]{2,1,0:T(8,128)(4,1)}` (`49–80 us`) | `T=40`: `out0 f8e4m3fn[248,40,128]{2,1,0:T(8,128)(4,1)}` (`55–76 us`) |
| `all-gather` token activation (`fused_moe_v2/layer.py:1205`, `replica_groups={{0..7}}`) | `f8e4m3fn[64,40,128] -> f8e4m3fn[512,40,128]{2,1,0:T(8,128)(4,1)}` (`16.8–16.9 us`) | SC-offload `f8e4m3fn[2048,40,128] -> f8e4m3fn[16384,40,128]{2,1,0:T(8,128)(4,1)}` (`155 us` exposed) | SC-offload `f8e4m3fn[16384,40,128]{2,1,0:T(8,128)(4,1)}` (`157 us` exposed) |
| `all-gather` router / indexer barrier (`fused_moe_v2/layer.py:1209`, `replica_groups={{0..7}}`) | `s32[8,1,896]{2,1,0:T(1,128)S(1)}` (`11–18 us` std; `30–62 us` idx) | `s32[8,1,14720]{2,1,0:T(1,128)S(1)}` (`26–47 us` std; `1,764–1,790 us` L2/8/14; `380 us` L20) | `s32[8,1,14720]{2,1,0:T(1,128)S(1)}` (`33–34 us` std; **`5,284–5,661 us` L2/8/14!**) |
| `csa2` (`kernels/csa2/csa2.py:1036`) | `out: bf16[64,64,512]{2,1,0:T(8,128)(2,1)}` (`17.3–19.8 us`) | `out: bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` (`348–355 us`) | `out: bf16[2048,64,512]{2,1,0:T(8,128)(2,1)}` (`388–400 us`) |
| `fp8_paged_mqa_logits_dense` (`index_selection/fp8/dense_logits.py:528`) | `f8e4m3fn[64,32,128] -> f32[64,65536/131072]{1,0:T(8,128)}` (`48 us` `c16`; `167–170 us` `c256`) | `f8e4m3fn[2048,32,128] -> f32[2048,65536]{1,0:T(8,128)}` (`470–473 us`) | `f8e4m3fn[2048,32,128] -> f32[2048,65536]{1,0:T(8,128)}` (`1,264–1,308 us`) |
| `fused_output_projection` (`output_projection.py:494`) | `bf16[64,64,512] -> bf16[64,5120]{1,0:T(8,128)(2,1)}` (`26.0 us`) | `bf16[2048,64,512] -> bf16[2048,5120]{1,0:T(8,128)(2,1)}` (`200 us`) | `bf16[2048,64,512] -> bf16[2048,5120]{1,0:T(8,128)(2,1)}` (`200.5 us`) |
| `qb_rope` (`attention_preprocessing/qb_rope.py:411`) | `qb_rope_t64_h16_s8`: `bf16[64,1280] -> bf16[64,64,512]{2,1,0:T(8,128)(2,1)}` (`16.8 us`) | `qb_rope_t512_h16_s8`: `bf16[2048,1280] -> bf16[2048,64,512]` (`120 us`) | `qb_rope_t512_h16_s8`: `bf16[2048,1280] -> bf16[2048,64,512]` (`115–134 us`) |
| `_post_pre_rms_jax` (`mhc/shifted_post_pre_rms.py:442`) | `bf16[64,5120], bf16[64,20480] -> 4-tuple` (`~6.5 us`) | `bf16[2048,5120], bf16[2048,20480] -> 4-tuple` (`80 us`) | `bf16[2048,5120], bf16[2048,20480] -> 4-tuple` (`80.3 us`) |
| `qa_rope_t256_kv` / `qa_rope_t64_kv` DSpark Ctx KV (`dflash.py:846`) | `bf16[64,5120] -> bf16[64,512]{1,0:T(8,128)(2,1)S(1)}` (`2.7 us`) | `bf16[2048,5120] -> bf16[2048,512]{1,0:T(8,128)(2,1)S(1)}` (`18.9 us`) | `bf16[2048,5120] -> bf16[2048,512]{1,0:T(8,128)(2,1)S(1)}` (`18.8 us`) |
| Target / Draft LM Head `fusion` (`utils.py:91`, fused `[convolution, fusion]`) | Target: `bf16[16/64,129280]` (`466/507 us`); Draft: `bf16[40/80,129280]` (`493/504 us`) | Target: `bf16[64,129280]` (`507 us`); Draft: `bf16[80,129280]` (`504 us`) | Target: `bf16[64/16/8,129280]` (`464–502 us`); Draft: `bf16[40,129280]` (`493 us`) |

---

## 10. Saved Raw XProf Tool Outputs

All raw tool JSON/HLO outputs are saved under `<xprof-artifacts>/{decode_c16,decode_c256,prefill_32k}/`:
- Per-phase `rank0`: `rank0_get_kpi_metrics.json`, `rank0_get_overview.json`, `rank0_get_step_trace.json`, `rank0_get_roofline_model.json`, `rank0_get_memory_profile.json`, `rank0_get_utilization_viewer_dev0.json`, `rank0_get_utilization_viewer_dev1.json`, `rank0_get_llo_analysis.json`, `rank0_get_kernel_stats.json`, `rank0_get_top_hlo_ops.json`, `rank0_get_hlo_stats.json`, `rank0_get_hlo_stats_nested.json`, `rank0_analyze_async_overlap.json`, `rank0_create_events_db.json`, `rank0_events_db_info.json`, `rank0_hlo_modules.json`, `hlo_*.json`, `hot_ops_verified.json`.
- Per-phase `rank1..rank7`: `rank{1..7}_create_events_db.json`, `rank{1..7}_events_db_info.json`, `rank{1,2,4,6}_get_overview.json`, `rank{2,4,6}_get_utilization_viewer_dev0.json`, `rank{2,4,6}_get_memory_profile.json`.
- Cross-phase rollup: `pure_phase_breakdowns.json`.
