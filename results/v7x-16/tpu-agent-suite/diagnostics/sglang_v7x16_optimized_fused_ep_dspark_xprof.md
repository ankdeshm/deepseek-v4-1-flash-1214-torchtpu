# Full-Device 3-Phase XProf Analysis: DeepSeek-V4.1-Flash-1214 (SGLang-TorchTPU `optimized-fused-ep-dspark` vs. `baseline-cold`, Cloud TPU v7x-16)

- **Status:** `reported` (full TPU-device traces validated on all 3 phases; `capture_valid_for_device_analysis = true`, `capture_valid_for_counter_sampling = true`, `capture_valid_for_llo_analysis = false` per phase)
- **Profiler version:** `xprof 2.24.4` (`python3 -m xprof.cli.xprof_cli`)
- **Workload config (from request):** DeepSeek-V4.1-Flash-1214 on Cloud TPU v7x-16 (Host 0 of 4 independent single-host `2x2x1` replicas; `--tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enable-prefill-delayer --enable-encoder-swa-bounded-replay --attention-backend dsv4 --kv-cache-dtype bfloat16` with RadixCache ON; `SGLANG_DSV4_FP4_EXPERTS=1`, `SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=auto`, `SGLANG_SHARED_EXPERT_TP1=1`, `SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM=1`, `SGLANG_TPU_SCTOPK_COMPACT=1`, `SGLANG_TPU_SCTOPK_FLAT_SCORES=1`, `SGLANG_TPU_DSA_INDEX_MXU_KEY_SCALES=1`, `SGLANG_TPU_DSA_INDEX_TC_BLOCK_MAXIMA=1`, `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1`, `SGLANG_TPU_PADDED_LOGITS_SAMPLING=1`; `docker.io/lmsysorg/sglang:nightly-dev-tpu-20261230-9f14796`)
- **Baseline compared against:** `results/v7x-16/tpu-agent-suite/diagnostics/sglang_v7x16_baseline_cold_xprof.md`
- **Artifacts directory:** `xprof_artifacts/` *(Note: request passed `run_id=<run-id>`, which has no directory on disk; artifacts and session journal are written to the session-provisioned run namespace `<run-id>`.)*

---

## 1. Executive Summary (Measured vs. Inferred)

### Headline Measured Results (Direct Comparison vs. `baseline-cold`)
1. **Target Blocking MoE `distributed_all_reduce` & DP-Attn `all-gather` — `100.0%` Eliminated in Target Forward Across All 3 Phases:**
   - In `baseline-cold`, 40 blocking MoE `distributed_all_reduce` (`twolevel_allreduce.py:624`) + 40 DP-Attn `all-gather` (`dp_attention.py:778`) calls consumed **`3.37 ms/step` (`21.8%` active)** in `decode_c16`, **`5.31 ms/step` (`21.6%` active)** in `decode_c256`, and **`82.69 ms/step` (`36.0%` active)** in `prefill_32k`.
   - In `optimized-fused-ep-dspark`, `SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=auto` replaces the entire MoE dispatch + FP4 `gmm_v2` + `vl_routing` + `distributed_all_reduce` + `all-gather` path in the target model with `push_fused_moe_fp4w_silu_and_mul_with_clamp_g48_c128_nb2_s2_notail_hbmst_da25_1b` + `moe_tc_routing_exchange` + SparseCore `moe_sc_prepush_2c_s2` (+ `moe_v2_combine` in prefill), yielding **`0.00 ms` (`-100.0%`) target blocking `distributed_all_reduce`** and **`0.00 ms` (`-100.0%`) target DP-Attn `all-gather`** across all 3 phases.
   - **Total Target MoE + Collectives Time (`prefill_32k` exact matched-chunk `EXTEND toks=1024`):** dropped **`-86.15 ms/step` (`-57.2%`, `2.34×` faster)** from **`150.54 ms/step`** (`65.5%` active) in `baseline-cold` down to **`64.39 ms/step`** (`37.2%` active; plus `2.96 ms` local TP1 shared expert in `fp8_linear.py:410` -> `67.35 ms` total vs `150.54 ms` = **`-83.19 ms/step`, `-55.3%`**).
   - **Residual Legacy Collectives in DSpark Draft:** The 3-layer DSpark Draft model (`4628822768324798230` / `16101672282616445512`) still runs legacy non-fused MoE (`distributed_all_reduce` `0.301 ms` in `decode_c16` = `12.5%` of draft active; `0.998 ms` in `decode_c256` = `24.1%` of draft active; plus `all-gather` `0.063 / 0.189 ms` and 6 legacy `gmm_v2` calls `0.146 / 0.205 ms`).
2. **Per-Phase Step Times & DSpark K=5 Speculative Cycle Breakdown (`TPU:0` `XLA Modules` + `XLA Ops`):**
   - **`prefill_32k` (`EXTEND bs=1 toks=1024`, 7 complete chunks vs. `baseline-cold` `EXTEND toks=1024`):**
     - **Active forward (`XLA Modules` p50):** **`178.51 ms`** (`175.90 ms` avg; `172.94 ms/step` XLA Ops self-time) vs. `baseline-cold` `239.35 ms` (**`-60.84 ms`, `-25.4%`, `1.34×` faster**).
     - **Inter-step host gap (p50):** **`7.50 ms`** (`4.0%` of cadence) vs. `baseline-cold` `10.56 ms` (**`-3.06 ms`, `-29.0%`**).
     - **Steady-state wall cadence (p50):** **`186.88 ms`** (`184.59 ms` avg, incl. `0.64 ms` draft KV write) vs. `baseline-cold` `250.15 ms` (**`-63.27 ms`, `-25.3%`, `1.34×` faster**).
     - *Why `-60.8 ms` instead of `-86.2 ms`?* The new `--enable-encoder-swa-bounded-replay` + SWA page-copy pipeline added **`+28.56 ms/step`** (`17.72 ms` unvectorized `attention_backend.py:1088` `gather_fusion` + `2.69 ms` `:1089`/prep + `8.14 ms` `paged_swa` incl. `2.13 ms` `write_swa_owned_pages`), partially offsetting Fused-EP's `-86.15 ms` MoE win.
     - *End-of-prefill rank skew:* Tail Chunk 8 (`toks=172`, `188.15 ms`) spent **`100.41 ms`** in `barrier-cores` + `87.60 ms` XLA Ops, followed by a **`667.33 ms` `gloo:broadcast` barrier** waiting for other DP ranks before transitioning to 7 trailing DSpark decode cycles.
   - **`decode_c16` (14 complete DSpark K=5 `bs=8` [padded from `bs=2`/DP-rank] cycles vs. `baseline-cold` 1-token `DECODE bs=2`):**
     - **Target Verify active forward (`XLA Modules` p50):** **`18.13 ms`** (`17.04 ms` XLA Ops + `~1.07 ms` `barrier-cores`) verifying **K=5 candidate tokens/request (`48` padded tokens/rank)** vs. `16.40 ms` for 1 token in `baseline-cold` (**`+10.5%`** active forward cost for **`5×`** candidate tokens!).
     - **Full DSpark K=5 cycle breakdown (`32.35 ms` p50 wall across all 14 full cycles; `32.15 ms` steady cycles 0–10; `34.91 ms` late cycles 11–13):**
       - Target Verify (`783119515880796375`): **`18.13 ms` (`56.1%` of wall)**
       - DSpark Draft (`4628822768324798230`): **`2.97 ms` (`9.2%` of wall)** (`2.41 ms` XLA Ops + `~0.55 ms` `barrier-cores`)
       - Draft KV Write (`8869507147705217459`): **`0.49 ms` (`1.5%` of wall)**
       - 49 Micro-ops/cycle: **`0.28 ms` (`0.9%` of wall)**
       - **Total TPU-active / cycle:** **`21.81 ms` p50 (`67.4%` of wall)** (vs. `16.40 ms` for 1 token baseline -> `4.36 ms/draft-slot` active)
       - **TPU-idle host gaps (2 per cycle):** **`10.08 ms` p50 (`31.2%` of wall)** (`~7.2 ms` draft→verify + `~3.0 ms` verify→draft; rising to **`14.17 ms` = `40.6%`** in cycles 11–13!) vs. `6.00 ms` (`26.6%`) in `baseline-cold` (**`+4.08 ms` host gap regression**).
     - *Break-even acceptance:* `32.35 / 22.58 = 1.43` tokens/step out of 5 (any mean accepted length `> 1.43` improves TPOT over `baseline-cold`).
   - **`decode_c256` (7 complete draft→draft DSpark K=5 `bs=32` cycles [plus 1 final cycle + 6 `EXTEND` + 1 `bs=48` cycle] vs. `baseline-cold` 1-token `DECODE bs=32`):**
     - **Target Verify active forward (`XLA Modules` p50, 8 full steps):** **`43.20 ms`** (`41.91 ms` XLA Ops + `~1.13 ms` `barrier-cores`) verifying **K=5 candidate tokens/request (`192` padded tokens/rank)** vs. `26.18 ms` for 1 token in `baseline-cold` (**`1.65×`** active forward cost for **`5×`** candidate tokens = **`3.03×`** candidate-token processing rate per active ms!).
     - **Full DSpark K=5 `bs=32` cycle breakdown (`61.32 ms` p50 wall across 7 full draft→draft cycles):**
       - Target Verify (`14492538824918935698`): **`43.20 ms` (`70.5%` of wall)**
       - DSpark Draft (`16101672282616445512`): **`4.34 ms` (`7.1%` of wall)** (`4.15 ms` XLA Ops + `~0.18 ms` `barrier-cores`)
       - Draft KV Write (`16817033748686556857`): **`0.48 ms` (`0.8%` of wall)**
       - 48 Micro-ops/cycle: **`0.51 ms` (`0.8%` of wall)**
       - **Total TPU-active / cycle:** **`48.54 ms` p50 (`79.2%` of wall)**
       - **TPU-idle host gaps (2 per cycle):** **`12.73 ms` p50 (`20.8%` of wall)** (`~9.0 ms` draft→verify + `~3.8 ms` verify→draft) vs. `7.43 ms` (`22.5%`) in `baseline-cold` (**`+5.30 ms` absolute host gap increase**).
     - *Break-even acceptance:* `61.32 / 33.05 = 1.86` tokens/step out of 5.
3. **Hardware Utilization, Async Overlap, and Peak HBM vs. `baseline-cold` (`get_utilization_viewer` dev0, `analyze_async_overlap`, `get_memory_profile`):**
   - **MXU Utilization (whole capture):** `decode_c16` **`5.27%`** (**`2.70×`** vs. `1.95%`), `decode_c256` **`8.58%`** (`+11.7%` vs. `7.68%`), `prefill_32k` **`7.27%`** (active-adjusted **`11.58%`** vs. `11.09%` baseline — whole-capture figure is depressed solely by the `667.3 ms` `gloo` barrier + trailing decode steps in `prefill_32k`).
   - **HBM BW Utilization (whole capture):** `decode_c16` **`17.30%`** (**`1.80×`** vs. `9.60%`; active-adjusted `27.9%` vs. `20.7%`), `decode_c256` **`18.22%`** (vs. `18.35%`), `prefill_32k` **`14.82%`** (active-adjusted `23.6%` vs. `25.5%`).
   - **ICI Utilization (Read / Write):** `decode_c16` **`0.99%` / `0.99%`** (`3.30×` vs. `0.30%`, reflecting 5× verify tokens + higher duty cycle), `decode_c256` **`2.02%` / `2.02%`** (**`-45.8%`** vs. `3.73%`), `prefill_32k` **`1.82%` / `1.82%`** (**`-66.0%`** vs. `5.35%`, confirming Fused-EP eliminated the redundant `[8192,5120]` `all-reduce` broadcast traffic!).
   - **SparseCore (`SC Vector Issue`) & TC–SC Concurrency:** `1.46%` (`2.09×` vs. `0.70%`), `2.31%` (vs. `2.38%`), `2.11%` (active-adjusted `3.36%` vs. `4.25%`), running **`99.56%` / `99.77%` / `99.86%` concurrent** with TensorCore `XLA Ops`.
   - **Async Overlap Ratio (`analyze_async_overlap`):** jumped across all 3 phases — **`96.20%`** (vs. `85.68%`), **`90.23%`** (vs. `73.27%`), and **`94.27%`** (vs. `73.29%`)!
   - **Peak HBM Usage (`get_memory_profile`):** dropped **`-3.06` to `-3.16 GiB`** across all 3 phases — **`85.12 GiB` (`89.85%`)**, **`85.25 GiB` (`89.98%`)**, **`85.16 GiB` (`89.89%`)** vs. `88.25–88.32 GiB` (`93.15–93.22%`) in `baseline-cold`, increasing free HBM from `6.4 GiB` to **`9.5–9.6 GiB`** (`stack_reservation_gib` dropped `6.56 -> 5.93 GiB`, `heap_allocation_gib` dropped `81.7 -> 79.2–79.3 GiB`), though reported `fragmentation_percent` rose from `0.18%` to **`35.0%–38.2%`**.
   - **LLO / VREG Spills:** **`UNAVAILABLE` (`reason: LLO_DATA_ABSENT`)** in all 3 traces (same as baseline); `--xla_xprof_register_llo_debug_info=true` was not set in `LIBTPU_INIT_ARGS`.

### Top Remaining Optimization Headroom (Inferred, Quantified)
1. **Eliminate Dual Host-TPU Sync Gaps in DSpark K=5 Decode (`10.08 ms/cycle` = `31.2%` wall in `decode_c16`; `12.73 ms/cycle` = `20.8%` wall in `decode_c256`):** DSpark splits each step into Draft (`2.97 / 4.34 ms`) + `7.2–9.0 ms` host gap + Verify (`18.13 / 43.20 ms`) + `3.0–3.8 ms` host gap, launching **51–52 XLA modules** and **`200+` `aten::to` / `102` `aten::_to_copy` / `10` `CopyTpuToCpu` barriers** per cycle. Fusing the post-draft/post-verify metadata prep on-device and pipelining draft+verify removes **`~8–11 ms/cycle` (`25–30%` of `decode_c16` wall, `15–18%` of `decode_c256` wall)**.
2. **Vectorize / Offload to SparseCore the New SWA Bounded-Replay `gather_fusion` (`attention_backend.py:1088-1089`) & `paged_swa` Pipeline (`2.72 ms` = `8.4%` wall in `decode_c16`; `9.12 ms` = `14.9%` wall in `decode_c256`; `28.56 ms` = `15.3%` wall in `prefill_32k`):** `attention_backend.py:1088` runs 40 unvectorized TensorCore gathers (`bf16[51200,512] -> bf16[1024/4096/8192,512]`) at **`18–54 GB/s` (`0.5–1.5%` of v7x HBM peak)** (`1.90 / 2.97 / 17.72 ms/step`, climbing to `7.52 ms` at `bs=48`), while SparseCore is only `1.5–2.3%` busy.
3. **Fix Still-Unresolved `selection.py:64` `gather_fusion` (`0.65 ms` in `decode_c16`, `2.59 ms` in `decode_c256`, `13.88 ms/step` = `7.4%` wall / `8.0%` active in `prefill_32k`):** Literally unchanged from `baseline-cold` (`3,470.5 us × 4 = 13.88 ms` in `prefill_32k`, `#1–#4` single hottest ops). Rewriting as a vectorized Pallas/SparseCore gather reclaims **`~13.5 ms/step`** in prefill and **`~2.5 ms/step`** in `decode_c256`.
4. **Fix Still-Unresolved `cos_sin_cache_hbm_ref` Full-Table Transpose — Now 3× per DSpark Cycle (`1.04 ms/cycle` in `decode_c16` [`3.2%` wall] & `decode_c256` [`1.7%` wall]; `0.71 ms/step` in `prefill_32k`):** Two copies in verify (`2 × 346 us`) plus one in draft (`347 us`) transpose the `256 MiB` `f32[1048576,64]{0,1} -> {1,0}` table (`1.5 GiB/cycle` wasted HBM traffic). Pre-storing once in `{1,0}` is a trivial, zero-risk immediate win.
5. **Migrate DSpark Draft Model to Fused-EP (`0.36 ms/cycle` legacy collectives in `decode_c16`; `1.19 ms/cycle` = `28.6%` of draft active in `decode_c256`):** Draft still runs 3 legacy blocking `distributed_all_reduce` + 3 `all-gather` + 6 `gmm_v2` calls.
6. **Tune `push_fused_moe_fp4w` with LLO Debug Info (`3.78 ms` `decode_c16`, `11.80 ms` `decode_c256`, `55.32 ms` = `32.0%` active `prefill_32k`):** Now the #1 active compute block across all 3 phases; re-capture with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` to inspect MXU/VPU schedule and VREG spills.
7. **Fuse mHC (`deepseek_v4_mhc.py` + `hooks.py:519-520`: `1.48 ms` `decode_c16`, `4.05 ms` `decode_c256`, `17.78 ms` = `9.5%` wall `prefill_32k`)** and **mitigate DP/EP=8 prefill straggler skew** (`100.4 ms` `barrier-cores` on Chunk 8 + `667.3 ms` `gloo:broadcast` barrier at end of prefill).

---

## 2. Trace Coverage & Measurement Caveats

All three captures contain complete TPU TensorCore (`XLA Modules`, `XLA Ops`, `Async XLA Ops`, `XLA TraceMe`), SparseCore (`Sparse Core Ops`, `TEC 0`), periodic hardware counters (`counters_0`, `94,039` counter events on local `TPU:0`), and `/host:CPU` timelines. Each capture covers **one TPU chip (2 of 8 TP/DP/EP cores)**: `decode_c16` and `decode_c256` trace **Chip 0 (`TP-0-DP-0-EP-0`, logical ranks 0–1)** while `prefill_32k` traces **Chip 3 (`TP-6-DP-6-EP-6`, logical ranks 6–7, recorded as local `/device:TPU:0` and `/device:TPU:1`)**. The remaining 6 of 8 ranks are untraced in every capture.

| Phase | Rank / Host | Trace File Size | Read Duration | `/device:TPU:0` XLA Ops (Excl. 94,039 Counters) | `/device:TPU:1` XLA Ops | Chip SparseCore Ops (`SC Ops` + `TEC 0`) | Coverage Note |
|---|---|---:|---:|---:|---:|---:|---|
| `decode_c16` | `TP-0-DP-0-EP-0` (`tpu-host0`) | `361.5 MiB` (`379.1 MB`) | `138 s` | `362,463` (`418.04 ms`) | `362,577` (`417.81 ms`) | `TPU:0 SC0: 4,294+32,665`, `SC1: 32,651`; `TPU:1 SC0: 32,541`, `SC1: 32,527` | 2 of 8 cores (Chip 0) covered; spans **1 EXTEND + 15 DSpark K=5 `bs=8` cycles**; ranks 2–7 untraced. |
| `decode_c256` | `TP-0-DP-0-EP-0` (`tpu-host0`) | `841.2 MiB` (`882.1 MB`) | `231 s` | `352,116` (`1,349.70 ms`) | `351,980` (`1,348.08 ms`) | `TPU:0 SC0: 5,864+115,213`, `SC1: 115,214`; `TPU:1 SC0: 117,089`, `SC1: 117,156` | 2 of 8 cores (Chip 0) covered; spans **1 partial + 8 full DSpark `bs=32` cycles + 6 EXTEND + 1 `bs=48` cycle**; ranks 2–7 untraced. |
| `prefill_32k` | `TP-6-DP-6-EP-6` (`tpu-host0`) | `634.9 MiB` (`665.7 MB`) | `188 s` | `357,609` (`1,593.77 ms`) | `357,609` (`1,594.02 ms`) | `TPU:0 SC0: 6,559+103,809`, `SC1: 103,730`; `TPU:1 SC0: 103,800`, `SC1: 103,730` | 2 of 8 cores (Chip 3, logical ranks 6–7) covered; spans **1 partial + 7 full `EXTEND toks=1024` + 1 tail `toks=172` + `667 ms` gloo gap + 7 DSpark cycles**; ranks 0–5 untraced. |

### What the Cost Model Cannot See (Critical Caveats)
1. **Opaque Custom Calls (`16.52%` / `28.32%` / `23.92%` of whole-capture device time in `get_overview`, and `33.2%` / `39.0%` / `46.4%` of pure-phase active XLA Ops):** `push_fused_moe_fp4w_*`, `moe_tc_routing_exchange_*`, `moe_v2_combine_*`, `csa2`, `fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`, `rope`, `gmm_v2` (draft), `write_packed_fp8_pages`, and `gather_page_ids` carry `0` cost-model FLOPs (`flops_provenance: "mixed"`, `derived_flops_fraction: 0.0002`, `has_opaque_custom_calls: true`). Therefore `get_roofline_model` `compute_efficiency_percent` (`2.35%` / `4.65%` / `2.98%`) is a strict lower bound and excludes nearly all MoE/attention FLOPs; **always use `get_utilization_viewer` periodic hardware counters (`5.27%` / `8.58%` / `7.27%`) for physical MXU utilization.**
2. **XLA Static Roofline HBM BW Inflation (`70.42%` / `74.22%` / `55.36%`):** In `get_hlo_op_profile`, `async-update` (`moe_sc_prepush_2c_s2.call-start.*.update`) attributes **`2.55 TB` (`decode_c16`), `2.57 TB` (`decode_c256`), and `1.84 TB` (`prefill_32k`)** to just `0.89–1.32 ms` of `async-update` self-time — inflating static `hbm_bw_gibs` to `2,417.6 / 2,547.9 / 1,900.7 GiB/s`. **Always use `get_utilization_viewer` hardware performance counters (`17.30%` / `18.22%` / `14.82%` whole-capture) for physical HBM bandwidth utilization.**
3. **Whole-Capture Counter Denominator & Mixed-Phase Windows:** `get_utilization_viewer` divides achieved cycles/bytes by the free-running TensorCore clock across the entire capture window, including idle gaps and mixed phases (e.g., `prefill_32k` includes a `667.3 ms` `gloo:broadcast` barrier + 7 decode cycles, pulling whole-capture `device_duty_cycle_percent` down to `62.8%`). Active-window proxies (`counter / duty_cycle`) are explicitly labeled as derived arithmetic.
4. **Missing LLO Debug Info (`LLO_DATA_ABSENT`):** `get_llo_analysis` returned `status: "UNAVAILABLE"`, `reason: "LLO_DATA_ABSENT"` on all 3 traces. Static bundle schedules, register pressure, and VREG spills cannot be inspected without re-capturing with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` (without `--xla_xprof_enable_custom_call_tracing=true`).
5. **Cross-Rank Visibility (2 of 8 Cores):** Because 6 of 8 TP/DP/EP ranks are untraced in each file, `barrier-cores` (`0.7–1.8 ms` in decode, `0.8–6.4 ms` in prefill, `100.4 ms` on Chunk 8) and `push_fused_moe` EP exchange latencies include arrival skew and token-routing imbalance from untraced ranks.

---

## 3. Direct Side-by-Side Comparison: `optimized-fused-ep-dspark` vs. `baseline-cold`

### 3.1 TPU v7x Per-Core Hardware Ceilings (`get_roofline_model` `device_info` + `get_memory_profile`)
- **Peak BF16-normalized compute:** `1,028,750.0` GFLOP/s (`1,028.75` TFLOP/s)
- **Peak HBM bandwidth:** `3,433.0` GiB/s (`= 3,686.16` GB/s; `HBM ridge point = 279.085` FLOP/byte)
- **Peak VMEM read / write bandwidth:** `27,180.0` GiB/s / `19,932.0` GiB/s (`ridge points = 35.25` / `48.07` FLOP/byte)
- **HBM capacity per core:** `94.74` GiB

### 3.2 Consolidated Per-Phase Metrics vs. `baseline-cold`

| Metric (Tool) | `decode_c16` Baseline -> **Optimized (Delta)** | `decode_c256` Baseline -> **Optimized (Delta)** | `prefill_32k` Baseline -> **Optimized (Delta)** |
|---|---|---|---|
| **Workload Step Shape** | `DECODE bs=2` (1 tok/req) -> **DSpark K=5 `bs=8` (5 cand/req, 48 padded toks)** | `DECODE bs=32` (1 tok/req) -> **DSpark K=5 `bs=32` (5 cand/req, 192 padded toks)** | `EXTEND toks=1024` -> **`EXTEND toks=1024` (identical chunk!)** |
| **Target Active Forward p50** (`query_events_db`, `XLA Modules`) | `16.40 ms` -> **`18.13 ms` verify** (`+10.5%` for 5× toks; XLA Ops `15.44 -> 17.04 ms`) | `26.18 ms` -> **`43.20 ms` verify** (`1.65×` for 5× toks; XLA Ops `24.59 -> 41.91 ms`) | `239.35 ms` -> **`178.51 ms`** (**`-60.84 ms`, `-25.4%`**, `1.34×` faster; XLA Ops `229.68 -> 172.94 ms`) |
| **DSpark Draft + KV Write p50** (`query_events_db`) | `N/A` -> **`2.97 ms` draft + `0.49 ms` KV** (`+0.28 ms` micro-ops) | `N/A` -> **`4.34 ms` draft + `0.48 ms` KV** (`+0.51 ms` micro-ops) | `N/A` -> **`0.64 ms` draft KV write** |
| **Total Active TPU / Step p50** (`query_events_db`) | `16.40 ms` (1 tok) -> **`21.81 ms` (K=5 cycle)** (`4.36 ms/draft-slot`) | `26.18 ms` (1 tok) -> **`48.54 ms` (K=5 cycle)** (`9.71 ms/draft-slot`) | `239.35 ms` -> **`179.15 ms`** (**`-60.20 ms`, `-25.2%`**) |
| **Inter-Step TPU Idle Gap p50** (`query_events_db`) | `6.00 ms` (`26.6%`) -> **`10.08 ms` (`31.2%`; `14.17 ms` late)** (`+4.08 ms`, 2 sync gaps!) | `7.43 ms` (`22.5%`) -> **`12.73 ms` (`20.8%`)** (`+5.30 ms`, 2 sync gaps!) | `10.56 ms` (`4.2%`) -> **`7.50 ms` (`4.0%`)** (**`-3.06 ms`, `-29.0%`**) |
| **Steady-State Wall Cadence p50** (`query_events_db`) | `22.58 ms` (1 tok) -> **`32.35 ms` (K=5 cycle; `32.15` steady)** (break-even `1.43` tok/step) | `33.05 ms` (1 tok) -> **`61.32 ms` (K=5 cycle)** (break-even `1.86` tok/step) | `250.15 ms` -> **`186.88 ms`** (**`-63.27 ms`, `-25.3%`**, `1.34×` faster) |
| **Target Blocking MoE `distributed_all_reduce`** (`query_events_db, get_hlo_stats`) | `2.71 ms` (`17.58%`) -> **`0.00 ms` (`-100%`)** *(Draft: `0.301 ms`)* | `4.52 ms` (`18.39%`) -> **`0.00 ms` (`-100%`)** *(Draft: `0.998 ms`)* | `67.75 ms` (`29.50%`) -> **`0.00 ms` (`-100%`)** |
| **Target DP-Attn `all-gather`** (`query_events_db, get_hlo_stats`) | `0.66 ms` (`4.25%`) -> **`0.00 ms` (`-100%`)** *(Draft: `0.063 ms`)* | `0.79 ms` (`3.22%`) -> **`0.00 ms` (`-100%`)** *(Draft: `0.189 ms`)* | `14.94 ms` (`6.51%`) -> **`0.00 ms` (`-100%`)** |
| **Target MoE FP4 Kernel (`gmm_v2` -> `push_fused_moe`)** | `2.46 ms` `gmm_v2` -> **`3.78 ms` `push_fused_moe`** *(incl. EP exchange+act for 5× toks!)* | `4.57 ms` `gmm_v2` -> **`11.80 ms` `push_fused_moe`** *(incl. EP exchange+act for 5× toks!)* | `31.75 ms` `gmm_v2` -> **`55.32 ms` `push_fused_moe`** *(replaces `150.54 ms` MoE+Coll with `64.39 ms`!)* |
| **Device Duty Cycle / Idle** (`get_overview`, whole capture) | `46.4%` / `44.7%` -> **`62.0%` / `46.8%`** (`+15.6 pp`) | `75.5%` / `24.3%` -> **`78.7%` / `22.1%`** (`+3.2 pp`) | `89.9%` / `12.7%` -> **`62.8%` / `40.1%`** *(skewed by `667 ms` gloo gap + 7 decode steps)* |
| **HW MXU Util — Whole Capture** (`get_utilization_viewer` dev0) | `1.95%` (`BF16 0.31 / FP8 1.64`) -> **`5.27%` (`BF16 1.76 / FP8 3.51`)** (**`2.70×`**) | `7.68%` (`BF16 2.48 / FP8 5.20`) -> **`8.58%` (`BF16 3.05 / FP8 5.53`)** (`+11.7%`) | `9.97%` (`BF16 3.04 / FP8 6.93`) -> **`7.27%` (`BF16 2.33 / FP8 4.94`)** *(mixed window)* |
| **Derived Active-Window MXU Proxy** (`MXU / duty_cycle`) | `~4.20%` -> **`~8.50%`** (**`2.02×`**) | `~10.17%` -> **`~10.90%`** (`+7.2%`) | `~11.09%` -> **`~11.58%`** (`+4.4%`) |
| **HW HBM BW — Whole Capture** (`get_utilization_viewer` dev0) | `9.60%` -> **`17.30%`** (`Rd 81.1 / Wr 18.9`; **`1.80×`**) | `18.35%` -> **`18.22%`** (`Rd 69.1 / Wr 30.9`) | `22.92%` -> **`14.82%`** (`Rd 68.6 / Wr 31.4`) |
| **Derived Active-Window HBM Proxy** (`HBM / duty_cycle`) | `~20.69%` (`~710` GiB/s) -> **`~27.90%` (`~958` GiB/s)** (`+34.9%`) | `~24.30%` (`~834` GiB/s) -> **`~23.15%` (`~795` GiB/s)** | `~25.50%` (`~875` GiB/s) -> **`~23.60%` (`~810` GiB/s)** |
| **HW ICI Util (Read / Write)** (`get_utilization_viewer` dev0) | `0.30% / 0.30%` -> **`0.99% / 0.99%`** (`3.30×`) | `3.73% / 3.73%` -> **`2.02% / 2.02%`** (**`-45.8%`**) | `5.35% / 5.35%` -> **`1.82% / 1.82%`** (**`-66.0%`**) |
| **HW Vector ALU / Scalar / VPU / VMEM Ld-St** (`get_utilization_viewer`) | `3.13 / 2.26 / - / 3.76–2.24` -> **`8.08 / 4.76 / 4.68 / 7.75–5.13`** | `15.04 / 9.57 / 10.17 / 9.65–8.05` -> **`12.96 / 10.04 / 8.10 / 10.90–9.00`** | `19.24 / 12.50 / 13.52 / 11.40–9.68` -> **`10.61 / 8.14 / 6.73 / 8.55–6.99`** |
| **HW SparseCore (`SC Vector Issue`) / Droop** (`get_utilization_viewer`) | `0.70%` / `0.34%` -> **`1.46%` (`2.09×`)** / `0.40%` | `2.38%` / `0.90%` -> **`2.31%`** / `0.77%` | `3.82%` / `1.03%` -> **`2.11%`** / `0.63%` |
| **TC–SC Concurrent Execution Ratio** (`analyze_async_overlap`) | `98.58%` -> **`99.56%`** (`52.69 / 52.92 ms`) | `99.69%` -> **`99.77%`** (`179.60 / 180.03 ms`) | `99.87%` -> **`99.86%`** (`220.87 / 221.18 ms`) |
| **Async Op Overlap Ratio** (`analyze_async_overlap`) | `85.68%` -> **`96.20%`** (`+10.5 pp`; `126.8 ms` exp / `3,336 ms`) | `73.27%` -> **`90.23%`** (`+17.0 pp`; `610.0 ms` exp / `6,244 ms`) | `73.29%` -> **`94.27%`** (`+21.0 pp`; `413.7 ms` exp / `7,222 ms`) |
| **XLA Static Roofline (Cost-Model Caveat)** (`get_roofline_model`) | `145.23%` HBM -> **`70.42%` HBM** (inflated by `2.55 TB` `async-update`), `2.35%` compute eff, `b_OI=9.31` | `89.63%` HBM -> **`74.22%` HBM** (inflated by `2.57 TB` `async-update`), `4.65%` compute eff, `b_OI=17.47` | `88.34%` HBM -> **`55.36%` HBM** (inflated by `1.84 TB` `async-update`), `2.98%` compute eff, `b_OI=15.03` |
| **Peak HBM Memory / Free / Frag** (`get_memory_profile`) | `88.25 GiB` (`93.15%`, `6.49` free, `0.18%` frag) -> **`85.12 GiB` (`89.85%`, `9.61` free, `38.24%` frag)** (**`-3.13 GiB`**) | `88.31 GiB` (`93.22%`, `6.43` free, `0.18%` frag) -> **`85.25 GiB` (`89.98%`, `9.49` free, `37.44%` frag)** (**`-3.06 GiB`**) | `88.32 GiB` (`93.22%`, `6.42` free, `0.18%` frag) -> **`85.16 GiB` (`89.89%`, `9.58` free, `34.97%` frag)** (**`-3.16 GiB`**) |
| **LLO Analysis / VREG Spills** (`get_llo_analysis`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) -> **`UNAVAILABLE` (`LLO_DATA_ABSENT`)** | `UNAVAILABLE` (`LLO_DATA_ABSENT`) -> **`UNAVAILABLE` (`LLO_DATA_ABSENT`)** | `UNAVAILABLE` (`LLO_DATA_ABSENT`) -> **`UNAVAILABLE` (`LLO_DATA_ABSENT`)** |

---

## 4. Exact Complete-Step Architecture Block Breakdown (Pure Phase Modules, Stack-Attributed)

Computed by joining `TPU:0` `XLA Ops` self-time from `query_events_db` restricted strictly to **complete invocations** (excluding truncated step 0 in `decode_c256` and truncated chunk 0 in `prefill_32k`) with full Python stack metadata from `get_hlo_stats --limit=0` (**`0.000 ms/step` unmatched metadata** across every module).

### 4.1 Target Forward Modules vs. `baseline-cold` (Active `TPU:0` XLA Ops Self-Time / Step)

| Architecture Block | `decode_c16` Baseline `15.44 ms` -> **Verify `bs=8` (`17.04 ms`, 15 full)** | `decode_c256` Baseline `24.59 ms` -> **Verify `bs=32` (`41.91 ms`, 8 full)** | `prefill_32k` Baseline `229.68 ms` -> **Extend `1024` (`172.94 ms`, 7 full)** |
|---|---:|---:|---:|
| **Collectives — MoE `distributed_all_reduce`** | `2.71 ms` (`17.6%`) -> **`0.00 ms` (`0.0%`)** | `4.52 ms` (`18.4%`) -> **`0.00 ms` (`0.0%`)** | `67.75 ms` (`29.5%`) -> **`0.00 ms` (`0.0%`)** |
| **Collectives — DP-Attn `all-gather`** | `0.66 ms` (`4.3%`) -> **`0.00 ms` (`0.0%`)** | `0.79 ms` (`3.2%`) -> **`0.00 ms` (`0.0%`)** | `14.94 ms` (`6.5%`) -> **`0.00 ms` (`0.0%`)** |
| **MoE — Legacy `gmm_v2` + Dispatch/Combine + `vl_routing`** | `4.74 ms` (`30.8%`) -> **`0.00 ms` (`0.0%`)** | `9.15 ms` (`37.2%`) -> **`0.00 ms` (`0.0%`)** | `67.85 ms` (`29.5%`) -> **`0.00 ms` (`0.0%`)** |
| **MoE — Fused-EP (`push_fused_moe` + `routing_exchange` + `combine` + `prepush`)** | `0.00 ms` -> **`5.24 ms` (`30.7%`)** *(`3.78` kernel + `0.54` route + `0.92` prep)* | `0.00 ms` -> **`14.78 ms` (`35.3%`)** *(`11.80` kernel + `1.06` route + `1.92` prep)* | `0.00 ms` -> **`64.39 ms` (`37.2%`)** *(`55.32` kernel + `4.91` route + `1.61` comb + `2.55` prep)* |
| **Attention — QKV/O FP8 & MLA Proj** *(incl. local TP1 shared expert `0.49 / 1.16 / 2.96 ms`)* | `2.76 ms` (`17.9%`) -> **`3.63 ms` (`21.3%`)** | `2.91 ms` (`11.8%`) -> **`5.43 ms` (`12.9%`)** | `16.86 ms` (`7.3%`) -> **`20.85 ms` (`12.1%`)** |
| **Attention — SWA Bounded-Replay `attention_backend.py:1088-1089` Gather** *(NEW)* | `~0 ms` -> **`2.21 ms` (`13.0%`)** *(`1.90` `:1088` + `0.30` `:1089`)* | `~0 ms` -> **`4.58 ms` (`10.9%`)** *(`2.97` `:1088` + `1.61` `:1089`)* | `~0 ms` -> **`20.41 ms` (`11.8%`)** *(`17.72` `:1088` + `2.69` `:1089`)* |
| **Attention — SWA `paged_swa` + `write_swa_owned_pages`** *(NEW)* | `~0 ms` -> **`0.51 ms` (`3.0%`)** | `~0 ms` -> **`4.55 ms` (`10.9%`)** *(`1.64` write_swa + `2.91` paged_swa)* | `~0 ms` -> **`8.14 ms` (`4.7%`)** *(`2.13` write_swa + `2.72` `:91` + `3.29` rest)* |
| **Attention — CSA2 Sparse Attention & Cache** | `0.83 ms` (`5.4%`) -> **`0.97 ms` (`5.7%`)** | `2.73 ms` (`11.1%`) -> **`2.77 ms` (`6.6%`)** | `13.31 ms` (`5.8%`) -> **`13.36 ms` (`7.7%`)** |
| **Attention — Indexer (FP8 MQA + `selection.py:64` + SC TopK)** | `0.30 ms` (`2.0%`) -> **`0.97 ms` (`5.7%`)** *(`0.65 ms` `selection.py:64`)* | `0.82 ms` (`3.3%`) -> **`3.31 ms` (`7.9%`)** *(`2.59 ms` `selection.py:64`)* | `20.23 ms` (`8.8%`) -> **`21.62 ms` (`12.5%`)** *(`13.88 ms` `selection.py:64`)* |
| **Attention — RoPE Custom-Call** | `0.22 ms` (`1.5%`) -> **`0.32 ms` (`1.9%`)** | `0.30 ms` (`1.2%`) -> **`0.53 ms` (`1.3%`)** | `1.48 ms` (`0.6%`) -> **`1.50 ms` (`0.9%`)** |
| **mHC (`deepseek_v4_mhc.py` + `hooks.py:519-520`)** | `1.66 ms` (`10.8%`) -> **`1.40 ms` (`8.2%`)** *(copies `12,240 -> 80`)* | `1.50 ms` (`6.1%`) -> **`3.82 ms` (`9.1%`)** | `19.62 ms` (`8.5%`) -> **`17.78 ms` (`10.3%`)** |
| **DataFmt — `cos_sin_cache_hbm_ref` 2× Full-Table Transpose** | `0.69 ms` (`4.5%`) -> **`0.69 ms` (`4.1%`)** *(unchanged!)* | `0.69 ms` (`2.8%`) -> **`0.69 ms` (`1.7%`)** *(unchanged!)* | `0.67 ms` (`0.3%`) -> **`0.71 ms` (`0.4%`)** *(unchanged!)* |
| **LM Head / Logits Processor** | `0.48 ms` (`3.1%`) -> **`0.49 ms` (`2.9%`)** | `0.51 ms` (`2.1%`) -> **`0.55 ms` (`1.3%`)** | `0.50 ms` (`0.2%`) -> **`0.51 ms` (`0.3%`)** |
| **Engram (Total Device incl. `engram.py:1778` Linear)** | `0.15 ms` (`1.0%`) -> **`0.14 ms` (`0.8%`)** | `0.16 ms` (`0.7%`) -> **`0.22 ms` (`0.5%`)** | `1.09 ms` (`0.5%`) -> **`1.11 ms` (`0.6%`)** |
| **Dense / Residual / Other Unattributed** | `0.23 ms` (`1.5%`) -> **`0.46 ms` (`2.7%`)** | `0.50 ms` (`2.0%`) -> **`0.70 ms` (`1.7%`)** | `5.38 ms` (`2.3%`) -> **`2.56 ms` (`1.5%`)** |
| **Total Active Target XLA Ops / Step** | `15.44 ms` -> **`17.04 ms`** *(5× tokens!)* | `24.59 ms` -> **`41.91 ms`** *(5× tokens!)* | `229.68 ms` -> **`172.94 ms`** (**`-56.74 ms`, `-24.7%`**) |

*(Note: `decode_c256` also captured 1 `VERIFY bs=48` step [`16459538706888939474`, `57.89 ms` XLA Ops / `59.13 ms` module], where SWA `attention_backend.py:1088-1089` [`10.12 ms`, `17.5%`] + `paged_swa` [`6.76 ms`, `11.7%`] jumped to **`16.88 ms` = `29.2%` of active time** — surpassing `push_fused_moe` [`16.17 ms`, `27.9%`]!)*

### 4.2 DSpark K=5 Draft Model Breakdown (`TPU:0` Active XLA Ops Self-Time / Step)

| Draft Model Block | `decode_c16` `DRAFT bs=8` (`2.41 ms` XLA Ops / `2.97 ms` mod, 15 full) | `decode_c256` `DRAFT bs=32` (`4.15 ms` XLA Ops / `4.34 ms` mod, 8 full) |
|---|---:|---:|
| **DSpark Draft Head / Projection (`models/dspark.py:142` LM head `0.50 / 0.54 ms` + projections)** | `0.890 ms` (`37.0%`) | `1.275 ms` (`30.7%`) |
| **Collectives — Legacy Blocking MoE `distributed_all_reduce` (`3 calls`)** | **`0.301 ms` (`12.5%`)** *(`100.5 us × 3`)* | **`0.998 ms` (`24.1%`)** *(`332.8 us × 3`, max `448.5 us`)* |
| **DataFmt — `cos_sin_cache_hbm_ref` 3rd Full-Table Transpose (`1 call`)** | **`0.347 ms` (`14.4%`)** | **`0.347 ms` (`8.4%`)** |
| **MoE — Legacy `gmm_v2` (`6 calls`) + `ragged_gather_reduce_v2` + `topk`** | `0.428 ms` (`17.8%`) | `0.514 ms` (`12.4%`) |
| **Collectives — Legacy DP-Attn `all-gather` (`3 calls`)** | `0.063 ms` (`2.6%`) | `0.189 ms` (`4.6%`) |
| **Attention (QKV/O + CSA2 + SWA + RoPE) + mHC + Misc** | `0.376 ms` (`15.6%`) | `0.827 ms` (`19.9%`) |
| **Total Draft XLA Ops Self-Time** | **`2.405 ms` (`100.0%`)** | **`4.150 ms` (`100.0%`)** |

---

## 5. Deep-Dive Diagnostics

### 5.1 Fused-EP (`push_fused_moe`) Completely Eliminates Blocking Target `all-reduce`
- Every one of the 40 MoE layers in target forward now runs:
  1. `shard_map` router top-6 selection (`fused_moe_v2/router_ops.py:232`, `0.8–3.2 us/layer`)
  2. `moe_tc_routing_exchange_ep8_*` (`push_fused_moe/plan_kernel.py:477`, `13.5 / 26.4 / 122.8 us/layer`)
  3. SparseCore async `moe_sc_prepush_2c_s2` (`push_fused_moe/sc_dispatch.py:154`, `>99%` hidden behind TC compute, exposed wait `<1.5 us/layer`; runs `ep_run_kernel` on SparseCore `TEC 0` for `26.8 / 104.2 / 102.1 ms` across captures)
  4. `push_fused_moe_fp4w_silu_and_mul_with_clamp_g48_c128_nb2_s2_notail_hbmst_da25_1b` (`push_fused_moe/kernel.py:1873`, **`94.6 / 295.0 / 1,382.9 us/layer`**) taking **native `f4e2m1fn[48,5120,5120]` + `f4e2m1fn[48,2560,5120]` weights** and **`f8e4m3fn` activations** directly!
  5. In `prefill_32k`, `moe_v2_combine_t1024_k6_b64_p4_fs` (`fused_moe_v2/kernel.py:2574`, `40.2 us/layer = 1.61 ms/step`) combines routed outputs back to `bf16[1024,5120]`.
- **Net result on `prefill_32k`:** MoE + Collectives dropped from `150.54 ms` (`65.5%`) to `64.39 ms` (`37.2%`) — **`-86.15 ms/step` (`-57.2%`)**, cutting HW ICI counter utilization by **`-66.0%`** (`5.35% -> 1.82%`) and pushing `analyze_async_overlap` from `73.3%` to **`94.3%`**.

### 5.2 DSpark K=5 Dual Inter-Module Host Sync Bubbles & `barrier-cores` Arrival Skew
- On `decode_c16` (`bs=8`), each DSpark cycle executes **52 XLA modules** (`1` draft, `1` verify, `1` draft KV write, `49` tiny helper modules totaling `0.28 ms`). Between Draft and Verify the TPU sits completely idle for **`7.0–7.5 ms`** (jumping to **`10.2–10.6 ms`** in cycles 11–13), and between Verify and the next Draft for **`~3.0 ms`** (jumping to **`~4.1 ms`** in cycles 11–13) — **`10.08 ms` p50 (`31.2%` of `32.35 ms` wall)**, rising to **`14.17 ms` (`40.6%`)** in late cycles.
- On `decode_c256` (`bs=32`), each cycle launches **51–55 XLA modules** with **`8.6–9.8 ms`** draft→verify idle + **`~3.8–4.5 ms`** verify→draft idle = **`12.73 ms` p50 (`20.8%` of `61.32 ms` wall)**.
- `/host:CPU` inspection during these gaps shows `sglang::schedul` blocked in **`aten::to` (`188–202` calls = `6.3–10.0 ms`), `aten::_to_copy` (`102` calls = `6.1–9.8 ms`), `CopyTpuToCpu` (`7` calls draft→verify + `3` blocking calls verify→draft), `aten::pin_memory` (`40` calls), and `17` sequential PJRT launches (`ExecutionTask::Run`)**.
- Furthermore, `XLA TraceMe` reveals **`barrier-cores`** cross-rank arrival skew at module entry: `0.74–1.80 ms` on Verify + `0.25–0.70 ms` on Draft in `decode_c16` cycles 0–10 (`~1.7 ms/cycle` = `5.3%` of wall). When TP-0 slowed on host prep in cycles 11–14, its `barrier-cores` dropped to `0.000 ms` (confirming TP-0 became the launch straggler!). Zero `PJRT_Client_Compile` events occurred in any of the 3 captures.

### 5.3 New SWA Bounded-Replay Regression (`attention_backend.py:1088` + `paged_swa`: `2.72 / 9.12 / 28.56 ms/step`)
- Enabling `--enable-encoder-swa-bounded-replay` + `SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM=1` introduced 40 TensorCore `gather_fusion` calls/step at `deepseek_v41/attention_backend.py:1088:0` (`custom-call, gather, reshape, slice, transpose`), gathering rows from the `50 MiB` SWA KV pool (`bf16[51200,512]{1,0:T(8,128)(2,1)}`):
  - `decode_c16`: `bf16[1024,512]` (`1 MiB`) in **`47.5 us × 40 = 1.90 ms/step`** (`~21 GB/s`, `0.6%` of HBM peak).
  - `decode_c256`: `bf16[4096,512]` (`4 MiB`) in **`74.2 us × 40 = 2.97 ms/step`** (`~54 GB/s`, `1.5%` of HBM peak; scales to **`188.1 us × 40 = 7.52 ms`** at `bs=48`!).
  - `prefill_32k`: `bf16[8192,512]` (`8 MiB`) in **`443.0 us × 40 = 17.72 ms/step`** (`~18 GB/s`, `0.5%` of HBM peak!).
- Combined with `attention_backend.py:1089:0` (`0.30 / 1.61 / 2.69 ms`) and `kernels/paged_swa.py` (`0.51 / 4.55 / 8.14 ms`, including `write_swa_owned_pages.call-done` `0.01 / 1.64 / 2.13 ms` exposed TC wait and `paged_swa.py:91` `gather_fusion` `0.25 / 0.86 / 2.72 ms`), this SWA pipeline is now the **#2 active compute bottleneck in both `decode_c256` (`21.8%` active) and `prefill_32k` (`16.5%` active)** and **#3 in `decode_c16` (`16.0%` active)**.

### 5.4 Still-Unfixed `baseline-cold` Bugs (`selection.py:64` & `3×` `cos_sin_cache_hbm_ref`)
- **`index_candidates/selection.py:64:12` (`gather_fusion.0..3` / `.0..7`):** Completely unchanged from `baseline-cold`. Gathers `s32[524288]` (`2 MiB`) from `s32[1024,2048]` in VMEM at **`3,470.5 us × 4 = 13.882 ms/step`** (`8.0%` active `prefill_32k`, `#1–#4` single hottest ops), **`324.2 us × 8 = 2.594 ms/step`** (`6.2%` active `decode_c256`), and **`162.4 us × 4 = 0.650 ms/step`** (`3.8%` active `decode_c16`).
- **`copy.*.cos_sin_cache_hbm_ref`:** Completely unchanged (`f32[1048576,64]{0,1:T(8,128)} -> {1,0:T(8,128)}`, `256 MiB`, `346 us/copy`) — and now runs **3× per decode cycle** (`2×` in Verify `0.691 ms` + `1×` in Draft `0.347 ms` = **`1.038 ms/cycle`**, `1.5 GiB` wasted HBM traffic per cycle!).

### 5.5 `prefill_32k` Cross-Rank EP Load Swing & End-of-Prefill Barrier Skew (`100.4 ms` + `667.3 ms`)
- Across the 7 full `EXTEND toks=1024` chunks on `TP-6`, Chunks 1–4 ran `178.5–179.2 ms` (`barrier-cores = 0.76–1.05 ms`), while Chunks 5–7 dropped `11.5 ms` in `XLA Ops` (`177.7 -> 166.2 ms`) because `push_fused_moe` ran `0.21–0.73 ms/layer` faster as other DP ranks had fewer routed tokens, while `barrier-cores` grew to `4.17–6.41 ms`.
- On tail Chunk 8 (`toks=172`, module `17710189606134537089`), TP-6 stalled **`100.41 ms`** in `barrier-cores` before executing `87.60 ms` of active ops, and then stalled **`667.33 ms`** in host `gloo:broadcast` (`1467–2315 ms`) waiting for other DP ranks before transitioning to DSpark decode.

### 5.6 Audit of Enabled Optimization Flags & Peak HBM Fragmentation
- **Effective & Confirmed in Traces:**
  - `SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=auto` + `SGLANG_DSV4_FP4_EXPERTS=1`: Eliminated 100% of target `distributed_all_reduce` / `all-gather`, switched to native `f4e2m1fn` weights (`push_fused_moe`), `-86.15 ms/step` MoE+Coll in prefill.
  - `SGLANG_SHARED_EXPERT_TP1=1`: Confirmed local per-rank FP8 linear (`fused_ep_op.py:918`, `0.49 / 1.16 / 2.96 ms/step`) with zero collective.
  - `SGLANG_TPU_SCTOPK_COMPACT=1` / `FLAT_SCORES=1` / `DSA_INDEX_*`: `sparsecore_topk` (`0.03 / - / 1.77 ms` TC wait) and `block_topk` (`0.02 / 0.03 / 0.75 ms` TC wait) run `>99.5%` concurrent on SparseCore.
  - `SGLANG_TPU_PADDED_LOGITS_SAMPLING=1`: Confirmed padded LM head (`[48/192/64, 129280]`, `0.49 / 0.55 / 0.51 ms/step`, zero recompiles).
  - mHC copy optimization: `decode_c16` mHC `data formatting` copies dropped **153×** (`12,240 -> 80/step`, `0.53 -> 0.08 ms`).
  - `Engram`: Confirmed non-bottleneck (`0.14 / 0.22 / 1.11 ms/step`, `<0.85%` active across all 3 phases).
- **Did Not Trigger / Side-Effects:**
  - `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1`: No `small_m` Pallas custom calls appear in any trace; all `fp8_linear.py:410` matmuls lowered via XLA `convolution fusion` (`M=48/192/1024`).
  - `--enable-encoder-swa-bounded-replay` + `SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM=1`: Added `2.72 / 9.12 / 28.56 ms/step` of TensorCore `gather_fusion` + `paged_swa` overhead (see Section 5.3).
  - **Peak HBM & Fragmentation:** Peak HBM fell `-3.06` to `-3.16 GiB` (`88.3 -> 85.1–85.3 GiB`, `9.5–9.6 GiB` free), while `fragmentation_percent` jumped from `0.18%` to `35.0%–38.2%` (likely from multiple compiled DSpark bucket shapes + RadixCache + Fused-EP scratch buffers).

---

## 6. Ranked Levers Tables (Matches `traces[*].levers`, Descending by Share of Steady-State Phase Wall Cadence)

### 6.1 `decode_c16` (`phase: decode`, DSpark K=5 `bs=8` wall cadence = `32.35 ms` p50 across 14 full cycles)
| Rank | Kind | Share (`wall` / `verify active`) | Source Tool | Cost Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `host-critical-path` | **`31.2%`** (`10.08 ms/cycle`; `40.6%` late) | `query_events_db` | Two inter-module TPU-idle host gaps per DSpark K=5 cycle (`~7.2 ms` draft→verify + `~3.0 ms` verify→draft) from `188–202` `aten::to`, `CopyTpuToCpu`, and `52` XLA launches/cycle. | Move draft/verify glue metadata on-device, cut `aten::to`/`CopyTpuToCpu` sync barriers, and overlap scheduler prep with TPU execution. |
| 2 | `kernel-block` | **`16.2%`** / `30.7%` (`5.24 ms/cycle`) | `query_events_db, get_hlo_stats` | Target Fused-EP FP4 MoE (`push_fused_moe_fp4w_...` `3.78 ms`, `moe_tc_routing_exchange` `0.54 ms`, prep `0.92 ms`; `source_file` omitted: offline trace without server/image introspection). | Re-capture with `--xla_xprof_register_llo_debug_info=true` for LLO/VREG spill audit; tighten `bs=2 -> bs=8` (`48` toks) padding bucket. |
| 3 | `kernel-block` | **`8.4%`** / `16.0%` (`2.72 ms/cycle`) | `query_events_db, get_hlo_stats` | SWA bounded-replay `gather_fusion` (`attention_backend.py:1088-1089` `2.21 ms` at `~21 GB/s`) + `paged_swa` (`0.51 ms`); `source_file` omitted: offline trace without server/image introspection. | Vectorize `attention_backend.py:1088` SWA KV gather as a Pallas/SparseCore kernel (SparseCore only `1.46%` busy). |
| 4 | `kernel-block` | **`6.0%`** / `11.4%` (`1.95 ms/cycle`) | `query_events_db, get_hlo_stats` | Attention CSA2 (`0.97 ms`) + Indexer (`0.97 ms`, dominated by `0.65 ms` unvectorized `selection.py:64` `gather_fusion.0..3`); `source_file` omitted: offline trace. | Replace `selection.py:64` `gather_fusion` with vectorized Pallas/SparseCore gather; audit CSA2 LLO after re-capture. |
| 5 | `load-imbalance` | **`5.3%`** (`~1.70 ms/cycle`) | `query_events_db` | `XLA TraceMe` `barrier-cores` cross-rank arrival skew at Verify (`0.74–1.80 ms`) + Draft (`0.25–0.70 ms`) module entry in cycles 0–10. | Reduce host launch jitter across DP/EP=8 ranks to eliminate per-module `barrier-cores` stalls. |
| 6 | `other` | **`4.6%`** (`1.48 ms/cycle`) | `query_events_db, get_hlo_stats` | mHC stream mixing (`deepseek_v4_mhc.py` + `hooks.py`: `1.40 ms` verify + `0.08 ms` draft; copies already cut 153×). | Fuse mHC Sinkhorn/stream-mixing reductions in VMEM/bf16. |
| 7 | `sharding-overhead` | **`3.2%`** (`1.04 ms/cycle`) | `query_events_db, get_hlo_stats, get_graph_viewer` | 3× full-table `256 MiB` `cos_sin_cache_hbm_ref` `{0,1}->{1,0}` transpose copies (`2×` verify `0.69 ms` + `1×` draft `0.35 ms` = `1.5 GiB/cycle`). | Pre-store `cos_sin_cache` once in `{1,0}` layout matching `rope`. |
| 8 | `exposed-collective` | **`1.1%`** (`0.36 ms/cycle`, `15.1%` of Draft active) | `query_events_db, get_hlo_stats` | DSpark Draft still runs 3 legacy blocking `distributed_all_reduce` (`0.30 ms`) + 3 `all-gather` (`0.06 ms`) + 6 `gmm_v2` calls. | Enable Fused-EP for the DSpark Draft MoE layers. |

### 6.2 `decode_c256` (`phase: decode`, DSpark K=5 `bs=32` wall cadence = `61.32 ms` p50 across 7 full draft→draft cycles)
| Rank | Kind | Share (`wall` / `verify active`) | Source Tool | Cost Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `kernel-block` | **`24.1%`** / `35.3%` (`14.78 ms/cycle`) | `query_events_db, get_hlo_stats` | Target Fused-EP FP4 MoE (`push_fused_moe_fp4w_...` `11.80 ms` at `295 us/layer`, `moe_tc_routing_exchange` `1.06 ms`, prep `1.92 ms`; `source_file` omitted: offline trace). | Re-capture with `--xla_xprof_register_llo_debug_info=true` to inspect `push_fused_moe` MXU utilization and VREG spills at `bs=32 × K=5`. |
| 2 | `host-critical-path` | **`20.8%`** (`12.73 ms/cycle`) | `query_events_db` | Two inter-module TPU-idle host gaps per DSpark `bs=32` cycle (`~9.0 ms` draft→verify + `~3.8 ms` verify→draft) from `aten::to` (`260` calls), `CopyTpuToCpu`, and `51` XLA launches/cycle. | Fuse draft↔verify host metadata prep on-device and eliminate synchronous `CopyTpuToCpu` barriers. |
| 3 | `kernel-block` | **`14.9%`** / `21.8%` (`9.12 ms/cycle`) | `query_events_db, get_hlo_stats` | SWA bounded-replay `gather_fusion` (`attention_backend.py:1088-1089` `4.58 ms` at `~54 GB/s`) + `paged_swa` (`4.55 ms`, incl. `1.64 ms` `write_swa_owned_pages.call-done`); escalates to `16.88 ms` (`29.2%` active) at `bs=48`; `source_file` omitted: offline trace. | Offload `attention_backend.py:1088` SWA gather and `paged_swa.py:91` gather to vectorized Pallas/SparseCore (`2.31%` busy); overlap `write_swa_owned_pages` earlier. |
| 4 | `kernel-block` | **`9.9%`** / `14.5%` (`6.08 ms/cycle`) | `query_events_db, get_hlo_stats` | Attention Indexer (`3.31 ms`, dominated by `2.59 ms` unvectorized `selection.py:64` `gather_fusion.0..7`) + CSA2 (`2.77 ms`); `source_file` omitted: offline trace. | Vectorize `selection.py:64` `gather_fusion` (~`2.5 ms/cycle` immediate win) and audit CSA2 LLO schedule. |
| 5 | `other` | **`6.6%`** (`4.05 ms/cycle`) | `query_events_db, get_hlo_stats` | mHC stream mixing (`3.82 ms` verify + `0.23 ms` draft). | Fuse mHC stream-mixing reductions in VMEM/bf16. |
| 6 | `exposed-collective` | **`1.9%`** (`1.19 ms/cycle`, **`28.6%` of Draft active!**) | `query_events_db, get_hlo_stats` | DSpark Draft still runs 3 legacy blocking `distributed_all_reduce` (`1.00 ms`, max `449 us`) + 3 `all-gather` (`0.19 ms`) over `bf16[1280,5120]`. | Migrate DSpark Draft MoE layers to Fused-EP. |
| 7 | `sharding-overhead` | **`1.7%`** (`1.04 ms/cycle`) | `query_events_db, get_hlo_stats, get_graph_viewer` | 3× full-table `256 MiB` `cos_sin_cache_hbm_ref` transpose copies (`2×` verify + `1×` draft). | Pre-store `cos_sin_cache` once in `{1,0}` layout. |

### 6.3 `prefill_32k` (`phase: prefill`, `EXTEND bs=1 toks=1024` wall cadence = `186.88 ms` p50 across 7 complete chunks)
| Rank | Kind | Share (`wall` / `active`) | Source Tool | Cost Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `kernel-block` | **`34.5%`** / `37.2%` (`64.39 ms/step`) | `query_events_db, get_hlo_stats` | Target Fused-EP FP4 MoE (`push_fused_moe_fp4w_...` `55.32 ms` at `1.383 ms/layer`, `moe_tc_routing_exchange` `4.91 ms`, `moe_v2_combine` `1.61 ms`, prep `2.55 ms`; already `-86.15 ms` vs. baseline; `source_file` omitted: offline trace). | Re-capture with `--xla_xprof_register_llo_debug_info=true` to inspect `push_fused_moe` MXU schedule and VREG spills at `toks=1024`. |
| 2 | `kernel-block` | **`15.3%`** / `16.5%` (`28.56 ms/step`) | `query_events_db, get_hlo_stats` | SWA bounded-replay `gather_fusion` (`attention_backend.py:1088` `17.72 ms` gathering `bf16[8192,512]` at `~18 GB/s` + `:1089` `2.69 ms`) + `paged_swa` (`8.14 ms`, incl. `2.72 ms` `:91` + `2.13 ms` `write_swa_owned_pages`); `source_file` omitted: offline trace. | Rewrite `attention_backend.py:1088` and `paged_swa.py:91` gathers as vectorized Pallas/SparseCore kernels (`~20–24 ms/step` headroom). |
| 3 | `kernel-block` | **`11.6%`** / `12.5%` (`21.62 ms/step`) | `query_events_db, get_hlo_stats` | Indexer dominated by still-unfixed `selection.py:64` `gather_fusion.0..3` (`4 × 3.47 ms = 13.88 ms/step`, `#1–#4` single hottest ops!) + FP8 MQA logits (`4.12 ms`) + SC TopK (`2.52 ms`); `source_file` omitted: offline trace. | Rewrite `selection.py:64` `gather_fusion` as a vectorized Pallas/SparseCore gather (`~13.5 ms/step` immediate win). |
| 4 | `other` | **`9.5%`** / `10.3%` (`17.78 ms/step`) | `query_events_db, get_hlo_stats` | mHC stream mixing (`deepseek_v4_mhc.py:655` + `hooks.py:519-520`). | Fuse mHC stream-mixing ops in VMEM/bf16. |
| 5 | `kernel-block` | **`7.1%`** / `7.7%` (`13.36 ms/step`) | `query_events_db, get_hlo_stats` | Attention CSA2 (`12.63 ms` across 96 calls, `131.5 us/call`) + cache gather; `source_file` omitted: offline trace. | Re-capture with LLO debug info to audit CSA2 prefill schedule. |
| 6 | `host-critical-path` | **`4.0%`** (`7.50 ms/step` p50 steady; **`667.3 ms`** end-of-prefill barrier) | `query_events_db` | Steady `7.50 ms` inter-chunk gap (`-29%` vs. baseline) plus `667.33 ms` `gloo:broadcast` stall after Chunk 8 waiting for other DP ranks before decode transition. | Tune `--enable-prefill-delayer` / DP prefill load balancing so all 8 DP ranks finish 32K chunks synchronously. |
| 7 | `load-imbalance` | **`3.0%`** (`~5.6 ms` Chunks 5–7; **`100.4 ms`** Chunk 8) | `query_events_db` | `barrier-cores` grows from `0.78 ms` (Chunks 1–4) to `4.17–6.41 ms` (Chunks 5–7) and spikes to `100.41 ms` on tail Chunk 8 (`toks=172`), with an `11.5 ms` `push_fused_moe` EP swing across chunks. | Balance chunk sizes across DP/EP=8 ranks and align RadixCache prefix hits across replicas. |

---

## 7. Key Hot Ops & Verbatim Custom-Call Shapes Across Phases

Full machine-readable `hot_ops` rows (with provenance, `fusion`, `fused_with`, and verbatim operand/output shapes with `{layout}` suffixes from `get_graph_viewer --output_type=short_txt`) are returned in `traces[*].hot_ops` and saved in `{decode_c16,decode_c256,prefill_32k}/hot_ops_verified.json`.

| Op / Custom Call | `decode_c16` (`VERIFY bs=8` / `DRAFT bs=8`) | `decode_c256` (`VERIFY bs=32` / `DRAFT bs=32`) | `prefill_32k` (`EXTEND toks=1024`) |
|---|---|---|---|
| `push_fused_moe_fp4w_silu_and_mul_with_clamp_g48_c128_nb2_s2_notail_hbmst_da25_1b` | `f8e4m3fn[288,40,128]` × `f4e2m1fn[48,5120,5120]` + `[48,2560,5120]` -> `f8e4m3fn[672,40,128]` (`94.6 us × 40 = 3.78 ms`) | `f8e4m3fn[1152,40,128]` × `f4e2m1fn[48,5120,5120]` + `[48,2560,5120]` -> `f8e4m3fn[1536,40,128]` (`295.0 us × 40 = 11.80 ms`) | `f8e4m3fn[6144,40,128]` × `f4e2m1fn[48,5120,5120]` + `[48,2560,5120]` -> `f8e4m3fn[6528,40,128]` (`1,382.9 us × 40 = 55.32 ms`) |
| `moe_tc_routing_exchange_ep8_*` | `f8e4m3fn[48,40,128]` -> `f8e4m3fn[288,40,128]` (`13.5 us × 40 = 0.54 ms`) | `f8e4m3fn[192,40,128]` -> `f8e4m3fn[1152,40,128]` (`26.4 us × 40 = 1.06 ms`) | `f8e4m3fn[1024,40,128]` -> `f8e4m3fn[6144,40,128]` (`122.8 us × 40 = 4.91 ms`) |
| `moe_v2_combine_t1024_k6_b64_p4_fs` | N/A | N/A (in `VERIFY bs=32`) | `f8e4m3fn[6528,40,128]` -> `bf16[1024,5120]{1,0:T(16,128)(2,1)}` (`40.2 us × 40 = 1.61 ms`) |
| `gather_fusion` (`attention_backend.py:1088`) | `bf16[51200,512]` + `s32[1024]` -> `bf16[1024,512]` (`47.5 us × 40 = 1.90 ms`) | `bf16[51200,512]` + `s32[4096]` -> `bf16[4096,512]` (`74.2 us × 40 = 2.97 ms`) | `bf16[51200,512]` + `s32[8192]` -> `bf16[8192,512]` (`443.0 us × 40 = 17.72 ms`) |
| `gather_fusion` (`selection.py:64`) | `s32[48,2048]` + `s32[24576]` -> `s32[24576]` (`162.4 us × 4 = 0.65 ms`) | `s32[96,2048]` + `s32[49152]` -> `s32[49152]` (`324.2 us × 8 = 2.59 ms`) | `s32[1024,2048]` + `s32[524288]` -> `s32[524288]` (`3,470.5 us × 4 = 13.88 ms`) |
| `csa2` | `out: bf16[48,64,512]{2,1,0:T(8,128)(2,1)}` (`19.8 us × 40 = 0.79 ms`) | `out: bf16[192,64,512]{2,1,0:T(8,128)(2,1)}` (`52.9 us × 48 = 2.54 ms`) | `out: bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}` (`131.5 us × 96 = 12.63 ms`) |
| `write_swa_owned_pages.call-done` | `bf16[200,256,512]` (`0.2 us × 40` TC wait) | `bf16[200,256,512]` (`41.0 us × 40 = 1.64 ms` TC wait) | `bf16[200,256,512]` (`53.2 us × 40 = 2.13 ms` TC wait) |
| `copy.*.cos_sin_cache_hbm_ref` | `f32[1048576,64]{0,1} -> {1,0}` (`346 us × 2` verify + `347 us × 1` draft = `1.04 ms`) | `f32[1048576,64]{0,1} -> {1,0}` (`346 us × 2` verify + `347 us × 1` draft = `1.04 ms`) | `f32[1048576,64]{0,1} -> {1,0}` (`356 us × 2 = 0.71 ms`) |
| Draft `distributed_all_reduce` + `gmm_v2` | `bf16[320,5120]` (`100.5 us × 3 = 0.30 ms`); `gmm_v2` `m=960` (`0.15 ms`) | `bf16[1280,5120]` (`332.8 us × 3 = 1.00 ms`); `gmm_v2` `m=3840` (`0.21 ms`) | N/A in prefill |

---

## 8. Saved Raw Tool Outputs
All raw outputs are archived under `xprof_artifacts/{decode_c16,decode_c256,prefill_32k}/`:
- `inspect_capture.json`, `get_hosts.json`, `get_overview.json`, `get_kpi_metrics.json`, `get_step_trace.json`, `get_roofline_model.json`, `get_hlo_op_profile_category.json`, `get_hlo_stats.json`, `get_hlo_stats_nested.json`, `get_hlo_stats_custom_call.json`, `get_hlo_stats_all.json`, `get_top_hlo_ops.json`, `get_kernel_stats.json`, `get_kernel_stats_all.json`, `get_kernel_utilization.json`, `get_utilization_viewer_dev0.json`, `get_utilization_viewer_dev1.json`, `get_memory_profile.json`, `get_llo_analysis.json`, `list_hlo_modules.json`, `analyze_async_overlap.json`, `create_events_db.json`, `events_db_info.json`, `events_db_top_ops.json`, `xla_modules_summary.json`, `xla_major_modules_timeline.json`, `host_step_labels.json`, `sparsecore_ops_summary.json`, `coverage_op_counts.json`, `complete_ops_*.json`, `hlo_*.txt`, `extracted_hlo_shapes_*.json`, `hot_ops_verified.json`, `timing.json`, and `../exact_complete_breakdowns.json`.
