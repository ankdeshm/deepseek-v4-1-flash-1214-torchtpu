# DeepSeek-V4.1-Flash-1214 on sglang-torchtpu INT8+Pallas+DSpark (`v5p-16`, `DP16/EP16`): XProf Diagnostics & Iteration Comparison Report

**Profiler:** `xprof 2.24.4` (run via `python3 -m xprof.cli.xprof_cli`)  
**Configuration Analyzed:** SGLang INT8+Pallas+DSpark (`INT8_DENSE=1` + `INT8_MOE=1` + Pallas VMEM `mHC` Sinkhorn `HC_PALLAS=1` + 8-lane SparseCore Top-K `SC_TOPK=1` + **DSpark `k=5` speculative decoding** + Radix Cache ON; `2x2x4` Cloud TPU `v5p-16`, `DP=16, EP=16, TP=1`; GSM8K `n=200` `95.0%` exact match, Needle 32K–120K `4/4` `100%`)  
**Baselines Compared:** Archived SGLang Prefix Cache (Radix) (`sglang_v5p16_prefix_cache_xprof.md`), Archived SGLang Pallas+SC (k=1) (`sglang_v5p16_pallas_hc_sctopk_xprof.md`), Analytic TPU v5p Roofline SoL (`deepseek_v41_flash_v5p_roofline.json`), and End-to-End SGLang Benchmark Suites (`baseline-cold`, `prefix-cache`, `dspark-k5`, `optimized-arm`, `int8-pallas-sc-dspark`)  
**Run Namespace:** `<session-run-id>`  
**Artifact Note:** Both the requested `report_path` and companion JSON path under `results/v5p-16/tpu-agent-suite/diagnostics/` escaped this session run's artifacts root (`<run-artifacts>/`, and the requested `run_id` `<session-run-id>` has no directory on disk). Per the artifact-root contract, this Markdown report (`sglang_v5p16_int8_pallas_sc_dspark_xprof.md`), the matching JSON summary (`sglang_v5p16_int8_pallas_sc_dspark_xprof.md`), and all raw XProf tool outputs are written under `<xprof-artifacts>/`.

---

## 1. Headline Summary: Measured INT8+Pallas+DSpark vs. Pallas+SC (k=1) vs. Baseline Prefix Cache (Radix) vs. Modelled Roofline SoL

All three existing single-host XProf traces (`tpu-host0`, Chip 0 = `1/16` of the `v5p-16` slice) were read in full (`42.94 s`, `78.57 s`, and `45.16 s` Stage-1 read durations). Every figure below strictly separates **measured** XProf numbers from **modelled** TPU v5p Speed-of-Light (SoL) ceilings and **inferred** root causes.

### 1.1 End-to-End Progression Summary (`Prefix Cache (Radix)` → `Pallas+SC (k=1)` → `INT8+Pallas+DSpark`)

| Metric | `decode_c16` Prefix Cache (Radix) | `decode_c16` Pallas+SC (k=1) | `decode_c16` **INT8+Pallas+DSpark** (`k=5`) | `decode_c256` Pallas+SC (k=1) (Steady DECODE) | `decode_c256` **INT8+Pallas+DSpark** (Steady `k=5`*) | `prefill_32k` Prefix Cache (Radix) (1K chunk) | `prefill_32k` Pallas+SC (k=1) (1K chunk) | `prefill_32k` **INT8+Pallas+DSpark** (1K chunk**) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Captured Phase & Executed Bucket** | 15 `DECODE bs=1` (`bs=8` pad, `8` tok/rank) | 15 `DECODE bs=1` (`bs=8` pad, `8` tok/rank) | **15 `DRAFT+VERIFY bs=8`** (`40` draft / **`48` verify** tok/rank) | 13 `DECODE bs=16` (`16` tok/rank) | **11 `DRAFT+VERIFY bs=32`** (`160` draft / **`192` verify** tok/rank) + 4 `EXTEND` | 8 `EXTEND 1K` (active) | 14 `EXTEND 1K` (active) | **15 steady `EXTEND 1K`** (Chip 0 idle `bs=0`) |
| **DSpark 3L Draft (`TPU:0` incl.)** | — | — | **`4.487 ms`** (`3.993 ms` ops) | — | **`7.827 ms`** (`7.243 ms` ops) | — | — | — |
| **Target 40L Fwd/Verify (`TPU:0` incl.)** | `63.92 ms` | `24.22 ms` | **`53.341 ms`** (`2.20×` Pallas+SC (k=1)) | `35.16 ms` | **`128.692 ms`** (`3.66×` Pallas+SC (k=1)) | `1,343.75 ms` | `690.77 ms` | **`719.215 ms`** (`+4.1%` vs Pallas+SC (k=1)) |
| **Draft KV Write (`TPU:0` incl.)** | — | — | **`0.516 ms`** (`0.345 ms` RoPE copy!) | — | **`0.507 ms`** (`0.345 ms` RoPE copy!) | — | — | **`0.914 ms`** (`0.345 ms` RoPE copy!) |
| **Helper JITs (`TPU:0`)** | ~0 ms | ~0 ms | `~0.422 ms` | ~0 ms | `~0.967 ms` | ~0 ms | ~0 ms | `~1.183 ms` |
| **Total Device Active / Cycle** | `63.92 ms` | `24.22 ms` | **`58.766 ms`** | `35.16 ms` | **`137.993 ms`** | `1,343.75 ms` | `690.77 ms` | **`720.149 ms`** (+`1.18 ms` helpers) |
| **Host Sync Gaps / Cycle** | `6.15 ms` | `6.02 ms` | **`10.279 ms`** (`7.331` d→v + `2.948` v→d) | `6.20 ms` | **`13.858 ms`** (`10.398` d→v + `3.460` v→d) | `12.77 ms` | `11.45 ms` | **`15.111 ms`** steady (`25.17 ms` w/ 166 ms gloo) |
| **Total Wall Time / Step or Cycle** | `70.09 ms` | `30.24 ms` | **`68.769 ms`** (`68.750 ms` sum) | `41.36 ms` | **`150.938 ms`** consec (`151.250 ms` sum) | `1,356.04 ms` | `702.22 ms` | **`735.260 ms`** steady |
| **Effective TPOT (Benchmarked `p50`)** | `71.7 ms` (c=16) | `30.0 ms` (c=16) | **`14.78 ms`** (`c=16`, τ ≈ 4.56); **`13.35 ms`** (`c=1`) | `60.2 ms` (`c=256`)/`77.0` (`c=512`) | **`55.19 ms`** (`c=256`) / **`48.01 ms`** (`c=512`, τ ≈ 3.59) | — | — | — |
| **Modelled v5p Roofline SoL Ceiling** | `3.94 ms` act / `9.84 ms` stat | `3.94 ms` act / `9.84 ms` stat | `~9.8–11.5 ms` `k=5` active SoL | `10.91 ms` (BF16 KV, `k=1`) | **`16.66 ms`** step / `4.76 ms` TPOT (`k=5, τ=3.5, bs=16/rank`) | `135.3 ms` 40L / `67.4 ms` 20L | `135.3 ms` 40L / `67.4 ms` 20L | `135.3 ms` 40L / `67.4 ms` 20L (270.7/134.8 @ 2K) |
| **`duty_cycle_percent` (`get_kpi_metrics`)** | `"84.4%"` | `"77.3%"` | **`"82.7%"`** (`+5.4 pp`) | `"83.1%"` (mixed) | **`"88.3%"`** (mixed, `+5.2 pp`) | `"95.4%"` | `"93.3%"` | **`"96.7%"`** (`+3.4 pp`) |
| **`mxu_utilization_percent` (HW counters)** | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) |
| **XLA `compute_efficiency_percent` (LB)** | `"7.41%"` | `"11.85%"` | **`"32.68%"`** (**`2.76×`** Pallas+SC (k=1)!) | `"44.41%"` (mixed) | **`"60.24%"`** (mixed) | `"49.25%"` | `"62.62%"` | **`"61.85%"`** |
| **XLA `roofline_utilization` (LB)** | `"75.50%"` (HBM) | `"87.31%"` (HBM) | **`"44.38%"`** (HBM; `26.5%` opaque CC) | `"44.41%"` (Compute, mixed) | **`"60.24%"`** (Compute, mixed) | `"49.25%"` (Compute) | `"62.62%"` (Compute) | **`"61.85%"`** (Compute) |
| **XLA `hbm_bw_gibs` / Util (per core)** | `971.97` (`75.5%`) | `1,124.10` (`87.3%`) | `571.41` (`44.4%`) | `486.21` (`37.8%`) | `370.19` (`28.8%`) | `423.80` (`32.9%`) | `362.28` (`28.1%`) | `305.45` (`23.7%`) |
| **`peak_hbm_gib` (`get_kpi_metrics`)** | `78.47 GiB` | `62.66 GiB` | **`60.58 GiB`** (`35.15 GiB` free!) | `62.80 GiB` | **`60.72 GiB`** (`35.00 GiB` free!) | `78.62 GiB` | `62.80 GiB` | **`60.63 GiB`** (`35.10 GiB` free!) |
| **Paged CSA2+Indexer KV Pool (HLO)** | `94,434` pages | `14,598` pages | **`4,571` pages** (`1.883 GiB`, `3.19×` < Pallas+SC (k=1)) | `14,598` pages | **`4,571` pages** (`1.883 GiB`) | `94,434` pages | `14,598` pages | **`4,571` pages** (`1.883 GiB`) |

*\*INT8+Pallas+DSpark `decode_c256` (even with 25 s warmup) is a **MIXED** trace: 11 complete steady-state `DRAFT+VERIFY bs=32` cycles + 1 partial verify + 4 interleaved `EXTEND` chunks (`2 × 1K` at `651.4 ms`, `2 × 512` at `388.8 ms`, plus 1 live `28.31 ms` `PJRT_Client_Compile`). Whole-session KPIs cover the mixed span; all per-cycle timings are strictly isolated to the 11 steady `bs=32` cycles via Events DB.*  
*\*\*In INT8+Pallas+DSpark `prefill_32k` (`c=8` on `DP=16`), Chip 0 is an **IDLE DP rank** (`step[DECODE bs=0]`), so local indexer time on Chip 0 is `~0 ms` and the 8 active ranks' `~110 ms/chunk` indexer cost appears inside Chip 0's `distributed_all_gather` on the exact 8 indexer layers (`L02/L08/L14/L20/L24/L28/L32/L36`).*

### 1.2 Executive Answers to All Four Questions

1. **Exact Per-Step Timings, Utilization & Executed Shapes:**
   - **`decode_c16`** executes `15` clean DSpark `k=5` cycles padded from `bs=1` to **`bs=8`** (`40` draft tok/rank, **`48` verify tok/rank = `768` tok/slice**, `gmm_v2 g=24 m=4,608`, `all-gather`/`all-reduce bf16[768, 5120]`, draft `g=8 m=1,920`, `bf16[640, 5120]`, output `s64[8, 5]`). Wall cycle = **`68.77 ms`** (`4.49` draft + `7.33` host gap + `53.34` verify + `0.52` `draft_kv` + `~0.42` helpers + `2.95` host gap). XLA cost-model `compute_efficiency_percent` jumps **`2.76×`** (`11.85% → 32.68%`) as OI rises from `14.6` to `88.7 FLOP/B` (still HBM-bound below the `171.2` ridge).
   - **`decode_c256`** executes **`bs=32`** (**2× over-padded** above `c=256/16 = 16` reqs/rank!), giving **`160` draft tok/rank** and **`192` verify tok/rank (`3,072` tok/slice, `gmm_v2 g=24 m=18,432`, `bf16[3072, 5120]` collectives, `48` `csa2` calls)** across `11` steady cycles (`150.94 ms` wall = `7.83` draft + `10.40` gap + `128.69` verify + `0.51` `draft_kv` + `0.97` helpers + `3.46` gap), **interrupted twice by `>1.1 s` pairs of `EXTEND1K` (`651.4 ms`) + `EXTEND512` (`388.8 ms`) chunks**! At `3,072` tok/slice, verify crosses the v5p compute ridge (`OI = 235.4 > 171.2`, Compute-bound).
   - **`prefill_32k`** executes `16` `EXTEND1K` chunks (`1,024` tok/rank, `16,384` tok/slice, `m=98,304`, `96` `csa2` calls) + `16 × draft_kv` (`0.914 ms`). Steady `#2..#16` wall = **`735.26 ms/chunk`** (`719.22` extend + `0.91` `draft_kv` + `15.11` host gap, plus one `165.97 ms` `gloo:all_gather` stall before chunk #10) — `+4.7%` vs Pallas+SC (k=1)'s `702.22 ms`, while benchmark cold 32K TTFT at `c=1`/`c=16` is within `+0.3%–0.7%` of Pallas+SC (k=1).
2. **DSpark `k=5` Overhead Decomposition vs. Pallas+SC (k=1):**
   - **3L Parallel Markov Draft is cheap (`4.49 ms` at `bs=8`, `7.83 ms` at `bs=32`)**, because DSpark generates all `k=5` tokens in ONE parallel 3-layer forward pass (`gmm_v2` is only `0.11 / 0.25 ms`!). Surprisingly, **`distributed_all_reduce + all_gather` (`1.12 / 3.24 ms` = `28%–45%` of draft XLA ops)**, LM head (`0.54 / 0.73 ms`), and a redundant `256 MiB` `copy.cos_sin_cache_hbm_ref` (`0.345 ms`) dominate draft time.
   - **Target Verify carries the bulk of the step expansion (`+29.12 ms` in `decode_c16` to `53.34 ms`; `+93.53 ms` in `decode_c256` to `128.69 ms`)**, driven primarily by MoE `gmm_v2 + AG + AR` jumping `7.93 → 26.92 ms` (`c=16`) and `12.20 → 72.47 ms` (`c=256`).
   - **Two Hidden Speculative Taxes Caught by XProf:** (a) **Double host-device sync gap** (`7.33 + 2.95 = 10.28 ms` in `c=16`; `10.40 + 3.46 = 13.86 ms` in `c=256`, **`+4.26 / +7.66 ms` worse** than Pallas+SC (k=1)'s single host gap); and (b) **FOUR redundant `256 MiB` `copy.cos_sin_cache_hbm_ref` copies per cycle** (`2×` verify + `1×` draft + `1×` `draft_kv` = **`1.38 ms/cycle`**, 67%–68% of `draft_kv` alone!).
3. **Component-Level Timings:**
   - **`INT8_DENSE` (`fp8_linear.py:47`, 210/210 matched):** `1.64 ms` (`+0.91 ms` quant) in `c=16` verify (Engram `86.2%` HBM peak), `5.44 ms` (`+1.56 ms` quant) in `c=256` verify (`450–625 TOP/s`), `22.79 ms` (`+10.55 ms` quant) in `prefill_32k` (`802–851 TOP/s` = `87%–93%` of v5p's `918 TOP/s` INT8 MXU!).
   - **`INT8_MOE` + EP Collectives:** Active-expert marginal cost holds at `28.4 µs/expert` (`49.5%` HBM roofline), but `6×`/`12×` verify token counts expand local `gmm_v2` from `1.79 → 11.46 ms` (`c=16`, ~9.5 active experts/chip, up to 15/24) and `3.41 → 19.65 ms` (`c=256`, saturating all 24 experts, max `1,181 µs`), while `AG + AR` hits `15.47 ms` (`c=16`) and `52.82 ms` (`c=256`).
   - **Pallas VMEM `mHC` Sinkhorn (`hc_split_sinkhorn_pallas`):** Rock-solid **`0.22 / 0.21 / 0.18 ms`** kernel (`0.52 / 0.50 / 0.46 ms` w/ wrapper, plus `0.016 / 0.013 ms` kernel in 3L draft) — completely solved; non-Sinkhorn FP32 residual mixing + `hc_fence` rises to `1.96 / 5.40 / 22.15 ms`.
   - **`CSA2` / `SWA` Attention:** `csa2` = `2.45 ms` (40 calls, `c=16` verify), `8.82 ms` (48 calls = 32 single + 16 tuple-out, `c=256` verify), `44.48 ms` (96 calls, `prefill_32k`); KV/SWA ops = `0.99 / 3.43 / 7.09 ms`.
   - **8-Lane SparseCore Top-K + Post-TopK TensorCore Gather Bug:** SparseCore `sc_topk_direct` + `block_topk` itself takes only `0.045 / 0.037 ms` exposed TC (`0.65 ms` SC in `c=16`), **but** the `sparsecore_topk.py:1467` + `selection.py:64` 2D scalar `GatherScatterIndicesBitpacked` TC gather bug now also hits decode verify (**`1.20 ms`** in `c=16`, **`4.66 ms`** in `c=256`, **10×** Pallas+SC (k=1)'s `0.45 ms`!) and remains **`65.01 ms/chunk`** in `extend1k` (`decode_c256/extend1k` live measurement!).
4. **Why INT8+Pallas+DSpark Achieves `3.94×` (`c=1/c=16`) and `2.27×` (`c=512`), Yet Trades `-5% to -13%` Throughput for `-9% to -21%` Lower Median TPOT on `32K/64K` Prefix-Sweep:**
   - **At `c=1/c=16`:** Deeply HBM-bound (`OI = 88.7 < 171.2`), so `6×` tokens cost only `2.27×` wall time (`30.24 → 68.77 ms`), divided by `~4.56–4.83` accepted tokens/cycle → **`2.03×–2.09×` lower TPOT (`13.3–14.8 ms`)** and **`1.74×` over Pallas+SC (k=1) (`3.94×` / `3.93×` over Baseline Cold)**!
   - **At `c=512` (`isl1k_osl960_c512`):** At `bs=32 × 6 = 192` tok/rank (`3,072` tok/slice), verify crosses into the Compute/ICI-saturated regime (`OI = 235.4 > 171.2`), making cycle time jump `3.65×` (`41.36 → 150.94 ms` at 512 ctx, `172.1 ms` at 1K/960) and nearly offsetting `~3.59` accepted tokens/cycle → modest **`1.12×` throughput gain over Pallas+SC (k=1) (`5,424 → 6,089 tok/s`, `2.27×` over Baseline Cold)** while still cutting median TPOT `77.0 → 48.0 ms`.
   - **On High-Concurrency `32K/64K` Prefix-Sweep (`c=16..32`):** Four measured mechanisms combine: (a) **3.19× smaller paged CSA2/indexer KV cache (`14,598 → 4,571` pages = `1.883 GiB`, plus `17,152` draft SWA slots) despite `35.1 GiB` free HBM**; (b) **interleaved uncached prefill preemption stalls** (`itl_p99` explodes from `33 ms` in Pallas+SC (k=1) to **`1,265 ms` at `p30k4`, `5,218 ms` at `p25k6`, `11,682 ms` at `p16k`, and `22,904 ms` at `p0`** — matching exact uncached chunk count × `~735 ms/chunk` and caught live as two `1.1 s` `EXTEND` stalls in `decode_c256`!); (c) **0× speculative speedup on prefill + `+0.91 ms` `draft_kv` + `+3.7 ms` host gap**; and (d) **`6×` query-token scaling in `csa2`, `fp8_*_mqa_logits`, and post-TopK TC gathers** at long context.

---

## 2. What Ran, Trace Coverage, Executed Shapes & Profiler Blind Spots

### 2.1 Sessions Read & Exact Captured Steps

| Session | Path Read | File Size | Stage-1 Read Duration | Actual Steps / Cycles Captured (`Events` DB `XLA Modules` + `sglang::schedul`) |
| :--- | :--- | ---: | ---: | :--- |
| `decode_c16` | `.../xprof/sglang_v5p16_int8_pallas_sc_dspark/decode_c16` | 149 MiB (`156,339,472 B`) | 42.94 s | **15 complete steady-state `DRAFT bs=8 + VERIFY bs=8 + DRAFT_KV` cycles** (`0` `PJRT_Client_Compile` events). Draft `4.487 ms` (mod `1075782663770429735`), gap `7.331 ms`, Verify `53.341 ms` (mod `13851241990487004959`), `draft_kv` `0.516 ms` (mod `7012797808536214244`), gap `2.948 ms` → **`68.769 ms` consecutive wall/cycle** (`67.89–69.56 ms`). |
| `decode_c256` | `.../xprof/sglang_v5p16_int8_pallas_sc_dspark/decode_c256` | 407 MiB (`426,348,034 B`) | 78.57 s | **MIXED despite 25 s warmup:** 1 initial partial verify (`111.80 ms`), **11 complete steady-state `DRAFT bs=32 + VERIFY bs=32 + DRAFT_KV` cycles** (draft `7.827 ms` mod `12963010487565543447`, gap `10.398 ms`, verify `128.692 ms` mod `6876569039617495152`, `draft_kv` `0.507 ms` mod `4736592489305908043`, steady consec gap `3.460 ms` → **`150.938 ms` wall/cycle**), **AND 4 interleaved `EXTEND` chunks** (`2 × EXTEND1K` `656.24 / 646.55 ms` mod `15703358830005181218` + `2 × EXTEND512` `430.09 / 347.41 ms` mod `13959251238525248999` + `1 × PJRT_Client_Compile` `28.31 ms` for `tt_jit_zeros` inside a `118.12 ms` gap!). |
| `prefill_32k` | `.../xprof/sglang_v5p16_int8_pallas_sc_dspark/prefill_32k` | 235 MiB (`246,550,565 B`) | 45.16 s | **16 `EXTEND1K` chunks + 16 `DRAFT_KV` writes** (mod `15703358830005181218` + `16729624475952994844`, `0` compiles): **Chip 0 is an IDLE DP rank (`step[DECODE bs=0]`, `completed_reqs=0`)** executing dummy 1,024-token chunks in lockstep with the 8 active `32K` prefill ranks! Chunk #1 = `697.85 ms`; **15 steady chunks `#2..#16`** = `719.215 ms` (`717.43–720.84 ms`) + `0.914 ms` `draft_kv` + `15.111 ms` steady host gap = **`735.260 ms` wall** (plus one `165.97 ms` `gloo:all_gather` stall before chunk #10). |

### 2.2 Device Coverage (Exact Non-Counter Op Occurrences)

All three traces contain a single host (`tpu-host0`) covering **Chip 0 only** (`1/16` of the `v5p-16` `DP16/EP16` slice): both Megacore TensorCores (`/device:TPU:0`, `/device:TPU:1`) and all 4 SparseCores (`/device:TPU:0 SparseCore 0/1`, `/device:TPU:1 SparseCore 0/1`), plus `/host:CPU`. Zero hardware performance-counter rows (`VF_CHIP_*`, `*COUNTER*`) exist (`counter_events = 0` verified across every plane and category via `q_device_coverage.json`).

| Trace | `/device:TPU:0` (`XLA Ops`) | `/device:TPU:1` (`XLA Ops`) | `/device:TPU:0 SparseCore 0` (`SC Ops` + `TEC 0`) | `/device:TPU:0 SC 1` (`TEC 0`) | `/device:TPU:1 SC 0` (`TEC 0`) | `/device:TPU:1 SC 1` (`TEC 0`) | Slice Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `decode_c16` | 188,400 | 188,400 | 118,593 (4,440 + 114,153) | 114,161 | 113,950 | 113,791 | **1 / 16 chips** (Chips 1–15 untraced) |
| `decode_c256` | 210,648 | 210,648 | 326,618 (5,100 + 321,518) | 319,794 | 313,313 | 313,196 | **1 / 16 chips** (Chips 1–15 untraced) |
| `prefill_32k` | 218,096 | 218,096 | 648,551 (6,166 + 642,385) | 508,245 | 508,245 | 508,245 | **1 / 16 chips** (Chip 0 is **idle `bs=0`**; 8 active prefill chips untraced!) |

> **Coverage Caveat:** Because Chips 1–15 are not traced, device-op rankings reflect Chip 0 alone. Collective durations inside `distributed_all_reduce` include EP straggler wait for untraced remote ranks, and in `prefill_32k` (where Chip 0 is an idle `bs=0` rank), `distributed_all_gather` absorbs **`109.77 ms/chunk`** of barrier wait for the 8 untraced active ranks' indexer/post-TopK work (proven layer-by-layer in Section 4.3).

### 2.3 Exact Executed Batch, Spec-Verify, Draft & KV-Pool Shapes (Verified from Exported HLO)

| Module / Phase | Executed Bucket | Tokens / Rank | Tokens / Slice (`EP16`) | `all-gather` / `all-reduce` Shape | `gmm_v2` Shape (`g, m`) | `csa2` Calls & Shape | Output Logits / Drafts |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `decode_c16` **Draft** (`1075782663770429735`) | `DRAFT bs=8` (`k=5`) | `40` (`8×5`) | `640` | `3× bf16[640, 5120]` | `g=8, m=1,920` (`top_k=3`) | `3× bf16[40, 64, 512]` | `s64[8, 5]` (5 draft tok/seq) |
| `decode_c16` **Verify** (`13851241990487004959`) | `VERIFY bs=8` (`k+1=6`) | `48` (`8×6`) | `768` | `40× bf16[768, 5120]` | `g=24, m=4,608` (`top_k=6`) | `40× bf16[48, 64, 512]` | `f32[48, 129280]` + `bf16[48, 15360]` |
| `decode_c256` **Draft** (`12963010487565543447`) | `DRAFT bs=32` (`k=5`) | `160` (`32×5`) | `2,560` | `3× bf16[2560, 5120]` | `g=8, m=7,680` (`top_k=3`) | `3× bf16[160, 64, 512]` | `s64[32, 5]` |
| `decode_c256` **Verify** (`6876569039617495152`) | `VERIFY bs=32` (`k+1=6`) | `192` (`32×6`) | `3,072` | `40× bf16[3072, 5120]` | `g=24, m=18,432` (`top_k=6`) | **`48×`** (`32` + `16` tuple) `bf16[192, 64, 512]` | `f32[192, 129280]` + `bf16[192, 15360]` |
| `decode_c256` **EXTEND512** (`13959251238525248999`) | `EXTEND 512` | `512` | `8,192` | `40× bf16[8192, 5120]` | `g=24, m=49,152` | `40× bf16[512, 64, 512]` | `f32[64, 129280]` + `bf16[512, 15360]` |
| `prefill_32k` & `c256` **EXTEND1K** (`15703358830005181218`) | `EXTEND 1024` | `1,024` | `16,384` | `40× bf16[16384, 5120]` | `g=24, m=98,304` | **`96×`** (`32` + `64` tuple) `bf16[1024, 64, 512]` | `f32[64, 129280]` + `bf16[1024, 15360]` |

**KV / Indexer / SWA Cache Footprint Discovery (HLO ENTRY Params):**
- **Main CSA2 + Indexer Paged Pool (`12` tensors):** `3× s32[4571, 40, 128]` + `3× s32[4571, 128, 128]` + `1× s32[4571, 72, 128]` + `1× s32[4571, 256, 128]` + `4× f32[4571, 8, 128]` = **`4,571` pages (`1.883 GiB/chip`)** — **`3.19×` smaller than Pallas+SC (k=1)'s `14,598` pages (`6.01 GiB`)** and **`20.66×` smaller than Prefix Cache (Radix)'s `94,434` pages (`38.9 GiB`)**!
- **Main SWA Paged Pool (`40` tensors):** `40× bf16[104, 256, 512]` = **`1.016 GiB/chip`** (`104 × 256 = 26,624` SWA slots, verified from `constant(26624)` and `bitcast bf16[26624, 512]`).
- **Draft SWA Paged Pool (`3` tensors):** `3× bf16[67, 256, 512]` = **`0.050 GiB/chip`** (`67 × 256 = 17,152` draft SWA slots, verified from `constant(17152)` in `hlo_draft.txt`).
- **Unused HBM Headroom:** `get_memory_profile` shows `peak_memory_usage_gib = 60.58–60.72 GiB` out of `95.73 GiB` (`63.3%–63.4%` util, `10.3%–10.6%` fragmentation) — **`35.0–35.15 GiB` of HBM sits completely unused!**

### 2.4 What XProf Could Not See (Cost-Model & Counter Caveats)

1. **MXU Hardware Counters Absent (`mxu_utilization_percent: null`):** `get_kpi_metrics` and `get_overview` return `mxu_utilization_status.status = "unavailable"` (`get_kernel_utilization` returned `devices: []`). Measured MXU utilization is **unknown (not measured)** — never read `null` as `0%`.
2. **LLO Debug Info Absent (`get_llo_analysis`: `status: "UNAVAILABLE"`, `reason: "LLO_DATA_ABSENT"`):** All Pallas kernels (`gmm_v2`, `hc_split_sinkhorn_pallas`, `csa2`, `sc_topk_direct_*`, `block_topk`, `fp8_*_mqa_logits*`, `rope`, `decode_swa_sort_pack`, `dsv41_main_records_matrix`) appear as opaque timing blocks. Re-capture with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` (only that flag, before `import jax`) if LLO schedule inspection is required.
3. **Opaque Custom Calls Make Cost-Model Roofline a Lower Bound (`flops_provenance: "mixed"`, `derived_flops_fraction: 0.0`):** `has_opaque_custom_calls: true`, with opaque custom calls accounting for **`26.48%`** (`decode_c16`), **`18.67%`** (`decode_c256`), and **`11.19%`** (`prefill_32k` idle rank) of device self time. Notice why `decode_c16` `roofline_utilization` reads `"44.38%"` vs Pallas+SC (k=1)'s `"87.31%"`: `gmm_v2` expanded `6.4×` (`1.79 → 11.46 ms`) and `csa2` expanded to `2.45 ms`, pushing opaque zero-byte custom calls from `11.3%` to `26.5%` of device time and lowering XLA's *measured-cost-model* average `hbm_bw_gibs` from `1,124` to `571 GiB/s/core` even though real HBM+MXU throughput increased sharply!
4. **No XProf Step Markers (`steptime_ms_average = "0.00"`):** `get_step_trace` returned `NO_DATA`, and `get_overview` reported `"0.00"` for `tc_idle_ms_average` and `tc_infeed_ms_average`. All per-cycle/chunk timings are measured directly from `Events` DB (`TPU:0` `XLA Modules`, `XLA Ops`, and `XLA TraceMe` `barrier-cores`).

---

## 3. Requested KPI Fields & Roofline / HBM Memory Profile (Exact Verbatim Tool Outputs)

| Requested Field | `decode_c16` (`Pallas+SC (k=1)` → `INT8+Pallas+DSpark`) | `decode_c256` (`Pallas+SC (k=1)` → `INT8+Pallas+DSpark` mixed) | `prefill_32k` (`Pallas+SC (k=1)` → `INT8+Pallas+DSpark`) | Source Tool | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `duty_cycle_percent` | `"77.3%"` → **`"82.7%"`** | `"83.1%"` → **`"88.3%"`** | `"93.3%"` → **`"96.7%"`** | `get_kpi_metrics` | Higher TPU active fraction in all 3 traces |
| `mxu_utilization_percent` | `null` → **`null`** (`unavailable`) | `null` → **`null`** (`unavailable`) | `null` → **`null`** (`unavailable`) | `get_kpi_metrics` | HW perf counters absent; unknown, not 0% |
| `roofline_utilization` | `"87.31%"` → **`"44.38%"`** | `"44.41%"` → **`"60.24%"`** | `"62.62%"` → **`"61.85%"`** | `get_kpi_metrics` | Lower bound (`flops_provenance="mixed"`, `derived_flops_fraction=0.0`); `decode_c16` has `26.48%` opaque custom calls |
| `peak_hbm_gib` | `62.66` → **`60.58` GiB** | `62.80` → **`60.72` GiB** | `62.80` → **`60.63` GiB** | `get_kpi_metrics` | Out of `95.73 GiB` (`63.3%–63.4%` util, `10.3%–10.6%` frag, **`35.0–35.15 GiB` free!**) |
| `tc_idle_ms_average` | `"0.00"` → **`"0.00"` ms** | `"0.00"` → **`"0.00"` ms** | `"0.00"` → **`"0.00"` ms** | `get_overview` | No step markers; actual Events DB host gaps + `barrier-cores` = `11.50 ms` / `15.27 ms` / `15.94 ms` |
| `sc_idle_ms_average` | `null` → **`null`** | `null` → **`null`** | `null` → **`null`** | `none` | Not emitted; SC0 busy `84.09 ms` / `236.15 ms` / `477.26 ms` (`99.5%–99.9%` concurrent with TC) |
| `tc_infeed_ms_average` | `"0.00"` → **`"0.00"` ms** | `"0.00"` → **`"0.00"` ms** | `"0.00"` → **`"0.00"` ms** | `get_overview` | No step markers; inputs & Engram H2D (`0.24–0.66 ms`) use host copies, not XLA infeed |

**XProf Roofline Model Context (`get_roofline_model`, per-core `TPU v5` `megacore=1.0`, `peak_flop_rate=236,700 GFLOP/s/core`, `peak_hbm_bw=1,287.45 GiB/s/core`, `hbm_ridge_point=171.225 FLOP/B`):**
- `decode_c16`: `bound_by = "HBM"`, `OI = 88.70 FLOP/B` (`bottleneck_OI = 126.07 < 171.23`), `hbm_bw = 571.41 GiB/s/core` (`44.38%`), `measured_flop_rate = 77,348 GFLOP/s/core` (**`compute_efficiency = 32.68%`** — **`2.76×`** Pallas+SC (k=1)'s `11.85%`!).
- `decode_c256` (mixed session): `bound_by = "Compute"`, `OI = 235.39 FLOP/B` (`> 171.23` ridge!), `hbm_bw = 370.19 GiB/s/core` (`28.75%`), `measured_flop_rate = 142,581 GFLOP/s/core` (**`compute_efficiency = 60.24%`**).
- `prefill_32k`: `bound_by = "Compute"`, `OI = 294.51 FLOP/B`, `hbm_bw = 305.45 GiB/s/core` (`23.73%`), `measured_flop_rate = 146,395 GFLOP/s/core` (**`compute_efficiency = 61.85%`**).

---

## 4. Exact 100%-Reconciled Per-Cycle / Per-Step Breakdown & Component Forensics

### 4.1 Complete 100%-Reconciled Breakdown (`Events` DB on `TPU:0`, Pallas+SC (k=1) vs. INT8+Pallas+DSpark)

Every steady-state average below strictly excludes truncated outliers (`decode_c16`: `n=15` cycles; `decode_c256`: `n=11` complete steady `bs=32` cycles `#2..#12` with `n=8` consecutive decode→decode gaps; `prefill_32k`: `n=15` steady `EXTEND1K` chunks `#2..#16` with `n=14` steady gaps excluding the `165.97 ms` `gloo` outlier):

| Component | `decode_c16` Pallas+SC (k=1) (`k=1`) | `decode_c16` INT8+Pallas+DSpark **Verify** (`bs=8×6`) | `decode_c16` INT8+Pallas+DSpark **Draft+KV** | `decode_c16` INT8+Pallas+DSpark **Total Cycle (`% wall`)** | `decode_c256` Pallas+SC (k=1) (`bs=16`) | `decode_c256` INT8+Pallas+DSpark **Verify** (`bs=32×6`) | `decode_c256` INT8+Pallas+DSpark **Draft+KV** | `decode_c256` INT8+Pallas+DSpark **Total Cycle (`% wall`)** | `decode_c256` INT8+Pallas+DSpark `EXTEND 1K / 512` | `prefill_32k` Pallas+SC (k=1) (active) | `prefill_32k` INT8+Pallas+DSpark **Idle `bs=0` (`% wall`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Collectives: `distributed_all_reduce` (wire + EP wait) | 4.938 ms | 11.664 ms | 0.882 ms | **12.546 ms (18.2%)** | 7.126 ms | 38.501 ms | 2.350 ms | **40.851 ms (27.0%)** | 250.27 / 159.32 ms | 260.135 ms | **306.476 ms (41.7%)** |
| Collectives: `distributed_all_gather` (EP dispatch) | 1.204 ms | 3.802 ms | 0.241 ms | **4.043 ms (5.9%)** | 1.662 ms | 14.317 ms | 0.889 ms | **15.206 ms (10.1%)** | 75.53 / 53.19 ms | 76.932 ms | **182.018 ms (24.8%)*** |
| MoE `gmm_v2` gate_up (INT8 + fused SiLU-mul) | 1.128 ms | 7.892 ms | 0.068 ms | **7.960 ms (11.6%)** | 2.268 ms | 13.644 ms | 0.164 ms | **13.808 ms (9.1%)** | 36.14 / 11.95 ms | 31.310 ms | **23.806 ms (3.2%)** |
| MoE `gmm_v2` down (INT8) | 0.664 ms | 3.566 ms | 0.038 ms | **3.604 ms (5.2%)** | 1.142 ms | 6.008 ms | 0.082 ms | **6.090 ms (4.0%)** | 15.64 / 5.28 ms | 13.560 ms | **10.351 ms (1.4%)** |
| MoE permute / unpermute (`ragged_gather*`) | 3.705 ms | 2.507 ms | 0.563 ms | **3.070 ms (4.5%)** | 4.966 ms | 1.424 ms | 0.267 ms | **1.691 ms (1.1%)** | 3.51 / 1.91 ms | 6.643 ms | **5.576 ms (0.8%)** |
| MoE router top-k (`vl_routing:104`, `topk.py`) | 0.616 ms | 1.333 ms | 0.083 ms | **1.416 ms (2.1%)** | 0.784 ms | 4.010 ms | 0.214 ms | **4.224 ms (2.8%)** | 19.61 / 9.77 ms | 20.202 ms | **19.592 ms (2.7%)** |
| MoE router gather (`vl_routing.py:105+`) | 0.579 ms | 1.728 ms | 0.000 ms | **1.728 ms (2.5%)** | 0.747 ms | 4.822 ms | 0.000 ms | **4.822 ms (3.2%)** | 24.27 / 12.30 ms | 24.259 ms | **24.231 ms (3.3%)** |
| Dense INT8 matmul (`fp8_linear.py:47`, 210 ops + draft) | 0.859 ms | 1.635 ms | 0.142 ms | **1.777 ms (2.6%)** | 1.062 ms | 5.439 ms | 0.371 ms | **5.810 ms (3.8%)** | 22.83 / 11.45 ms | 22.888 ms | **23.007 ms (3.1%)** |
| Dense INT8 dynamic quant (`fp8_linear.py:435–437`) | 0.571 ms | 0.912 ms | 0.066 ms | **0.978 ms (1.4%)** | 0.766 ms | 1.562 ms | 0.129 ms | **1.691 ms (1.1%)** | 10.65 / 8.25 ms | 10.758 ms | **10.613 ms (1.4%)** |
| mHC Sinkhorn-20 (`hc_split_sinkhorn_pallas` + wrap) | 0.725 ms | 0.525 ms | 0.037 ms | **0.562 ms (0.8%)** | 0.728 ms | 0.496 ms | 0.032 ms | **0.528 ms (0.3%)** | 0.47 / 0.55 ms | 0.469 ms | **0.465 ms (0.1%)** |
| mHC 4× residual mixing + `hc_fence` | 0.568 ms | 1.959 ms | 0.139 ms | **2.098 ms (3.1%)** | 0.938 ms | 5.396 ms | 0.311 ms | **5.707 ms (3.8%)** | 23.34 / 11.45 ms | 22.873 ms | **22.145 ms (3.0%)** |
| CSA2 core attention Pallas kernel (VMEM-acc) | 1.550 ms | 2.452 ms | 0.058 ms | **2.510 ms (3.7%)** | 4.771 ms | 8.822 ms | 0.183 ms | **9.005 ms (6.0%)** | 44.83 / 22.13 ms | 44.421 ms | **44.477 ms (6.0%)** |
| Indexer 8-lane SC Top-K exposed TC (`sc_topk_direct`) | 0.060 ms | 0.045 ms | 0.000 ms | **0.045 ms (0.1%)** | 0.061 ms | 0.037 ms | 0.000 ms | **0.037 ms (0.0%)** | 0.14 / 0.00 ms | 1.094 ms | **0.000 ms*** |
| Indexer post-TopK TC gather (`sparsecore_topk.py:1467`) | 0.115 ms | 0.629 ms | 0.000 ms | **0.629 ms (0.9%)** | 0.224 ms | 2.378 ms | 0.000 ms | **2.378 ms (1.6%)** | **52.93** / 0.00 ms | 51.909 ms | **0.000 ms*** |
| Indexer post-TopK TC gather (`selection.py:64`) | 0.120 ms | 0.575 ms | 0.000 ms | **0.575 ms (0.8%)** | 0.229 ms | 2.277 ms | 0.000 ms | **2.277 ms (1.5%)** | **12.09** / 0.00 ms | 12.109 ms | **0.000 ms*** |
| Indexer Pallas logits (`fp8_paged/gathered_mqa_logits`) | 0.153 ms | 0.293 ms | 0.000 ms | **0.293 ms (0.4%)** | 0.651 ms | 1.463 ms | 0.000 ms | **1.463 ms (1.0%)** | 7.72 / 0.00 ms | 40.132 ms | **0.000 ms*** |
| Indexer misc | 0.155 ms | 0.245 ms | 0.000 ms | **0.245 ms (0.4%)** | 0.166 ms | 0.317 ms | 0.000 ms | **0.317 ms (0.2%)** | 0.64 / 0.36 ms | 0.732 ms | **0.545 ms (0.1%)** |
| KV cache & SWA ops (`paged_swa`, `csa2/cache`, `gather_page_ids`) | 0.517 ms | 0.985 ms | 0.117 ms | **1.102 ms (1.6%)** | 0.565 ms | 3.427 ms | 0.093 ms | **3.520 ms (2.3%)** | 7.10 / 5.98 ms | 7.101 ms | **7.217 ms (1.0%)** |
| RoPE Pallas kernel (`dsv4/rope.py`) | 0.200 ms | 0.295 ms | 0.021 ms | **0.316 ms (0.5%)** | 0.197 ms | 0.430 ms | 0.030 ms | **0.460 ms (0.3%)** | 2.74 / 1.80 ms | 1.216 ms | **1.319 ms (0.2%)** |
| **Redundant `256 MiB` `copy.*cos_sin_cache_hbm_ref`** | 0.689 ms | 0.690 ms | **0.690 ms** | **1.380 ms (2.0%)** | 0.689 ms | 0.691 ms | **0.690 ms** | **1.381 ms (0.9%)** | 0.69 / 0.69 ms | 0.690 ms | **1.037 ms (0.1%)** |
| LM Head & DSpark draft LM head (`convolution_convert`) | 0.528 ms | 0.529 ms | 0.543 ms | **1.072 ms (1.6%)** | 0.543 ms | 0.648 ms | 0.728 ms | **1.376 ms (0.9%)** | 0.54 / 0.55 ms | 0.543 ms | **0.543 ms (0.1%)** |
| DSpark spec misc (`dspark.py:109–111`, `block_draft_worker`) | — | 0.000 ms | 0.366 ms | **0.366 ms (0.5%)** | — | 0.000 ms | 0.632 ms | **0.632 ms (0.4%)** | — | — | **0.002 ms (0.0%)** |
| `wo_a` grouped matmul (`torch/functional.py:372`) | 1.43 ms | 1.592 ms | 0.114 ms | **1.706 ms (2.5%)** | 1.45 ms | 2.787 ms | 0.169 ms | **2.956 ms (2.0%)** | 12.27 / 6.09 ms | 12.1 ms | **12.103 ms (1.6%)** |
| Backbone misc (`deepseek_v2:606`, norms, `attention_backend`, Engram) | 0.74 ms | 2.918 ms | 0.080 ms | **2.998 ms (4.4%)** | 1.08 ms | 3.765 ms | 0.144 ms | **3.909 ms (2.6%)** | 13.28 / 7.53 ms | 14.4 ms | **12.966 ms (1.8%)** |
| Async `copy-done` + layout copies & misc | 1.624 ms | 3.338 ms | 0.242 ms | **3.580 ms (5.2%)** | 1.565 ms | 5.202 ms | 0.252 ms | **5.454 ms (3.6%)** | 11.04 / 6.74 ms | 9.065 ms | **10.453 ms (1.4%)** |
| **Sum of `XLA Ops` Self-Time (`TPU:0`)** | **23.436 ms** | **52.110 ms** | **4.489 ms** | **56.599 ms (82.3%)** | **34.383 ms** | **127.863 ms** | **7.730 ms** | **135.593 ms (89.6%)** | **648.22 / 337.26 ms** | **685.543 ms** | **718.943 ms (97.8%)** |
| Intra-module bubble (`barrier-cores` + dispatch) | 0.784 ms | 1.231 ms | 0.514 ms | **1.745 ms (2.5%)** | 0.773 ms | 0.829 ms | 0.604 ms | **1.433 ms (0.9%)** | 3.17 / 51.49 ms | 5.228 ms | **1.186 ms (0.2%)** |
| **Major Modules Wall Time (Draft + Verify + Draft-KV)** | **24.220 ms** | **53.341 ms** | **5.003 ms** | **58.344 ms (84.9%)** | **35.156 ms** | **128.692 ms** | **8.334 ms** | **137.026 ms (90.6%)** | **651.39 / 388.75 ms** | **690.771 ms** | **720.129 ms (97.9%)** |
| Small helper JITs + `verify→draft_kv` gap | — | — | — | `0.126 ms` (+helpers in gaps) | — | — | — | `0.366 ms` (+helpers in gaps) | 0.05 / 2.63 ms | — | `0.020 ms` |
| Host Sync Gap #1 (`draft → verify`) | — | — | — | **7.331 ms (10.7%)** | — | — | — | **10.398 ms (6.9%)** | — | — | — |
| Host Sync Gap #2 (`verify/chunk → next`) | 6.018 ms | — | — | **2.948 ms (4.3%)** | 6.200 ms | — | — | **3.460 ms (2.3%)** | — | 11.452 ms | **15.111 ms (2.1%)** |
| **Total Measured Wall-Clock Cycle / Chunk** | **30.238 ms** | — | — | **68.750 ms (68.77 consec)** | **41.356 ms** | — | — | **151.250 ms (150.94 consec)** | — | **702.223 ms** | **735.260 ms (steady)** |

*\*In `prefill_32k`, Chip 0 is an idle `bs=0` rank, so `AG = 182.02 ms` = `73.0 ms` wire floor + **`109.77 ms` barrier wait** for the 8 active ranks' indexer (`~52.9 + 12.1 + 40.1 + 1.1 ms`)! Active Chip-0 `decode_c256/extend1k` confirms `AG = 75.53 ms` and `sparsecore_topk.py:1467 + selection.py:64 = 65.01 ms`.*

### 4.2 Deep Dive 1 — DSpark `k=5` Draft + Target Verify + Double Host Sync Overhead vs. Pallas+SC (k=1)

1. **DSpark 3-Layer Parallel Markov Draft (`4.49 ms` at `bs=8`, `7.83 ms` at `bs=32`):**
   - Unlike autoregressive draft models (e.g., EAGLE-3 running 5 serial forward steps), DSpark executes **all `k=5` draft tokens in a single 3-layer parallel forward pass** (`bf16[40, 64, 512]` at `bs=8`; `bf16[160, 64, 512]` at `bs=32`; `gmm_v2 g=8`, `top_k=3`).
   - Local MoE compute inside draft is tiny (**`0.106 ms`** at `bs=8`, **`0.246 ms`** at `bs=32`), and `csa2` is only `0.058 / 0.183 ms`. Instead, **70% of draft device time is pure overhead**:
     - `distributed_all_reduce` + `all_gather` (3 layers): **`1.123 ms`** (`c=16`, with `0.882 ms` AR vs `~0.23 ms` wire floor = `~0.65 ms` remote EP skew!) and **`3.239 ms`** (`c=256`, `2.350 ms` AR + `0.889 ms` AG!).
     - Draft LM head (`dspark.py:142` `convolution_convert_fusion`): **`0.543 ms`** (`c=16`) / **`0.728 ms`** (`c=256`).
     - Redundant `256 MiB` `copy.cos_sin_cache_hbm_ref`: **`0.345 ms`** (`c=16` and `c=256`).
     - TC fallback `ragged_gather_reduce_v2.py:109/112` in `c=16` draft (`0.563 ms` for just 3 layers!).
2. **Target 40-Layer Verify Scaling (`24.22 → 53.34 ms` in `c=16` [`2.20×`]; `35.16 → 128.69 ms` in `c=256` [`3.66×`]):**
   - In `decode_c16`, moving from `8` tokens/rank (Pallas+SC (k=1)) to `48` tokens/rank (`768` tok/slice) increases `AR + AG + gmm_v2` by **`+18.99 ms`** (`7.93 → 26.92 ms`), `vl_routing` by **`+1.87 ms`**, `mHC` residual by **`+1.39 ms`**, `csa2` by **`+0.90 ms`**, and post-TopK TC gathers by **`+0.97 ms`**.
   - In `decode_c256`, over-padding `bs=16 → bs=32` (`192` tokens/rank = `3,072` tok/slice — **12×** Pallas+SC (k=1)'s `256` tok/slice!) pushes `AR + AG + gmm_v2` up **`+60.27 ms`** (`12.20 → 72.47 ms`!), `vl_routing` up **`+7.30 ms`**, `mHC` residual up **`+4.46 ms`**, `INT8_DENSE` up **`+5.17 ms`**, post-TopK TC gathers up **`+4.20 ms`**, and `csa2` up **`+4.05 ms`**.
3. **Double Host-Device Sync Penalty (`10.28 ms` in `c=16`, `13.86 ms` in `c=256`) & 4× Redundant RoPE Copies (`1.38 ms`):**
   - `cpu:0` gap attribution (`q_host_gap_d2v.json`, `q_host_gap_v2d.json`) shows that SGLang performs a **synchronous `CopyTpuToCpu` + Python `step[VERIFY]` dispatch (`7.33 ms` in `c=16`, `10.40 ms` in `c=256`)** between draft and verify, PLUS a second **`CopyTpuToCpu` + `step[DRAFT]` sync (`2.95 ms` in `c=16`, `3.46 ms` in `c=256`)** after `draft_kv`! Removing the mid-cycle `draft → verify` host handoff alone reclaims **`~7–10 ms/cycle`**.
   - Meanwhile, **`copy.cos_sin_cache_hbm_ref` (`345 µs` each)** executes **FOUR times per speculative cycle** (`2×` in verify = `0.690 ms`, `1×` in draft = `0.345 ms`, `1×` in `draft_kv` = `0.345 ms` — **`67%–68%` of `draft_kv`'s entire runtime!**) = **`1.380 ms/cycle`** of pure wasted HBM copy bandwidth!

### 4.3 Deep Dive 2 — Component Forensics (`INT8_DENSE`, `INT8_MOE` + EP, `mHC` Sinkhorn, `CSA2`/`SWA`, `SC_TOPK` + Post-Gather)

1. **`INT8_DENSE` (`fp8_linear.py:47`, 210/210 ops matched in HLO):**
   - **`decode_c16/verify` (`48` tok/rank, `1.637 ms` total; 207/210 weights VMEM-prefetched):** Shared expert `down` (`0.506 ms`, `12.7 µs` ea on `768` slice toks) + `gate_up` (`0.185 ms`), Attention `wq_b` (`0.342 ms`, `8.5 µs`) + `wo_b` (`0.308 ms`, `7.7 µs`) + `wq_a/wkv_a` (`0.145 ms`) + `idx` (`0.018 ms`), Engram L1/L14 (`0.132 ms`, `66.2 µs` ea HBM-resident = **`2,384 GB/s` chip-wide = `86.2%` of v5p HBM peak**).
   - **`decode_c256/verify` (`192` tok/rank, `5.439 ms` total):** Shared expert `down` (`1.733 ms`, `43.3 µs`) + `gate_up` (`0.616 ms`), Attention `wq_b` (`1.431 ms`, `35.8 µs` HBM = **`450 TOP/s`**) + `wo_b` (`1.075 ms`, `26.9 µs` HBM = **`599 TOP/s`**) + `wq_a/wkv_a` (`0.359 ms`, VMEM) + `idx` (`0.032 ms`), Engram (`0.193 ms`, `96.7 µs` = **`625 TOP/s` = `68.1%` of `918 TOP/s` INT8 MXU**).
   - **`prefill_32k/extend1k` (`1,024` tok/rank, `22.794 ms` total — identical to Pallas+SC (k=1)'s `22.89 ms`!):** `wq_b` VMEM `100.9 µs` (**`851.3 TOP/s` = `92.7%` peak!**), `wq_a/wkv_a` `23.0 µs` (**`817 TOP/s` = `89.0%`**), Engram `401.8 µs` (**`801.7 TOP/s` = `87.3%`**), `wo_b` `141.0 µs` (**`609 TOP/s` = `66.4%`**), shared `down` `8.510 ms` (HBM-bound fused with `f32[16448, 5120]` accumulation).
2. **`INT8_MOE` (`gmm_v2`) & Layer-by-Layer EP Collective Pairing:**
   - **`decode_c16/verify` (Step #5, `m=4,608`):** `gmm_v2` quantizes cleanly at **`+28.4 µs/expert`** (`49.5%` HBM roofline): lowest layer L14 (`101.7 µs` = 3 experts → `AR = 360.3 µs`), highest layers L15/L27/L01 (`442.6–444.3 µs` = 15 active experts → `AR` drops to its ICI wire floor of **`152.4 µs`**!). Thus `AR` (`11.66 ms`) = **`6.10 ms` wire floor + `5.57 ms` remote EP straggler wait**.
   - **`decode_c256/verify` (Step #5, `m=18,432`):** All 24 local experts activate; L10 hits `160.5 µs` (`AR = 1,315.2 µs`), while hot layer L29 hits **`1,180.6 µs`** (`AR` drops to its ICI wire floor of **`505.0 µs`**!). Thus `AR` (`38.50 ms`) = **`20.20 ms` wire floor + `18.30 ms` remote EP straggler wait**, and `AG` adds `14.32 ms` (`357 µs/layer` on `30 MiB`).
   - **`prefill_32k/extend1k` (Step #5, `m=98,304`, Chip 0 idle `bs=0`):** Local Chip-0 `gmm_v2` = `34.12 ms` (`6.9 µs` empty L37/L14 → `3,384 µs` L07), while `AR` = **`306.19 ms`** (`3,261 µs` L07 → `13,435 µs` L02 = `~90 ms` wire floor + **`~216 ms` EP skew wait**!). Meanwhile, **`AG` (`183.82 ms`) exposes the exact 8 indexer layers to the microsecond**: all 32 non-indexer layers run at `1,826–1,955 µs` (`73.0 ms` wire floor), while the **EXACT 8 indexer layers** spike to: **`L02 = 18.26 ms`, `L08 = 18.21 ms`, `L14 = 17.34 ms`, `L20 = 9.44 ms`, `L24 = 14.66 ms`, `L28 = 15.86 ms`, `L32 = 15.03 ms`, `L36 = 15.57 ms`** — total excess AG wait = **`109.77 ms/chunk`**, directly measuring the 8 active ranks' indexer + post-TopK TC gather latency!
3. **Pallas VMEM `mHC` Sinkhorn (`hc_split_sinkhorn_pallas`):**
   - Identical `f32[1,24,8,128]` kernel across all 3 traces: **`0.220 ms` kernel (`2.75 µs/call`, `0.525 ms` w/ pad+slice)** in `decode_c16/verify` (`+0.016 ms` kernel / `0.037 ms` w/ wrap in draft), **`0.212 ms` (`0.496 ms` w/ wrap)** in `decode_c256/verify` (`+0.013 ms` / `0.032 ms` in draft), **`0.175 ms` (`0.465 ms` w/ wrap)** in `prefill_32k`. Completely solved; non-Sinkhorn FP32 residual mixing + `hc_fence` takes `1.96 / 5.40 / 22.15 ms`.
4. **`CSA2` / `SWA` Attention & `40 → 48 → 96` `csa2` Call Scaling:**
   - `decode_c16/verify` invokes `40` single-output `csa2` calls (`bf16[48, 64, 512]`, `2.45 ms`); `decode_c256/verify` jumps to **`48` calls** (`32` single-output + `16` tuple-output `(bf16[192,64,512], s32[192,512,128])`, `8.82 ms`, `183 µs/call`); `prefill_32k` runs **`96` calls** (`32` single + `64` tuple-output, `44.48 ms`). SWA + KV cache ops (`write_swa_owned_pages`, `csa2_banked_word_scale_gather`, `paged_swa`, `decode_swa_sort_pack`) take `1.10 / 3.52 / 7.22 ms`.
5. **8-Lane SparseCore Top-K + Post-TopK TensorCore Gather Bug (`sparsecore_topk.py:1467` & `selection.py:64`):**
   - SparseCore `sc_topk_direct_b(48, 192, 1024)_n16384_k512_p1` + `block_topk` remains very fast (`0.045 ms` exposed TC / `0.65 ms` SC in `c=16`; `0.037 ms` exposed TC / `1.23 ms` SC in `c=256`).
   - **However, the post-TopK 2D scalar `GatherScatterIndicesBitpacked` TC gather bug now hurts decode verify too:** **`1.204 ms/cycle`** (`0.629 + 0.575 ms`) in `decode_c16`, **`4.655 ms/cycle`** (`2.378 + 2.277 ms`, **`10.3×` Pallas+SC (k=1)'s `0.453 ms`!**) in `decode_c256`, and **`65.01 ms/chunk`** (`52.93 + 12.09 ms`) in active `extend1k` (`decode_c256/extend1k`!). Fixing this single bug reclaims **`~60 ms/chunk` in prefill AND `~4.5 ms/cycle` in high-concurrency decode verify**.

---

## 5. Why INT8+Pallas+DSpark Wins `3.94×` at `c=1/c=16` and `2.27×` at `c=512`, Yet Trades Throughput for Lower TPOT on `32K/64K` Prefix-Sweep

### 5.1 Side-by-Side End-to-End Serving Benchmarks Linked to XProf Measurements

| Benchmark Scenario | Baseline Cold/1B (`out tok/s` / `tpot p50`) | Pallas+SC (k=1) (`out` / `tpot p50` / `itl p99`) | **INT8+Pallas+DSpark** (`out` / `tpot p50` / `itl p50` / `itl p99`) | Speedup vs optimized-arm | Ratio vs Pallas+SC (k=1) (`out` / `tpot`) | Implied τ & XProf Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `isl512_osl256_c1` | `14.2` / `64.6 ms` | `32.1` / `27.8 ms` / `29.1 ms` | **`55.9`** / **`13.3 ms`** / `64.5 ms` / `68.5 ms` | **`3.94×`** | **`1.74×` / `0.48×`** | τau ≈ 4.83; HBM-bound (`OI=88.7`), `2.27×` cycle / `4.83` tok |
| `isl512_osl256_c16` | `184.1` / `71.7 ms` | `416.0` / `30.0 ms` / `31.6 ms` | **`723.1`** / **`14.8 ms`** / `67.4 ms` / `71.0 ms` | **`3.93×`** | **`1.74×` / `0.49×`** | τau ≈ 4.56; matches measured **`68.77 ms`** cycle! |
| `isl512_osl256_c256` | `1,488.9` / `127.6 ms` | `2,974.1` / `60.2 ms` / `52.2 ms` | **`3,324.8`** / **`55.2 ms`** / `109.1 ms` / **`2,371 ms`** | `2.23×` | `1.12×` / `0.92×` | Crosses compute ridge (`bs=32` `150.9 ms`) + `1.1 s` `EXTEND` stalls! |
| `isl1k_osl960_c512` | `2,681.6` / `156.2 ms` | `5,424.0` / `77.0 ms` / `76.7 ms` | **`6,089.4`** / **`48.0 ms`** / `172.1 ms` / `203.3 ms` | **`2.27×`** | `1.12×` / `0.62×` | τau ≈ 3.59; `bs=32×6=192` Compute/ICI-bound (`3.65×` cycle!) |
| `pc_isl1536_p1280_hr100_c64` | `626.4` / `81.2 ms` | `1,275.9` / `38.0 ms` / `~40 ms` | **`1,619.4`** / **`22.4 ms`** / `71.9 ms` / `1,176 ms` | `2.59×` | **`1.27×` / `0.59×`** | Short-ctx high hit rate: DSpark wins big on both `out` & `tpot` |
| `pc_isl32k_p30k4_hr100_c32` | `275.2` / `86.3 ms` | `629.8` / `35.8 ms` / `33.6 ms` | `596.5` / **`28.4 ms`** / `71.9 ms` / **`1,265 ms`** | `2.17×` | `0.95×` / **`0.79×`** | **2 uncached chunks (`~1.47 s`) stall decode** → `itl_p99 = 1.27 s` |
| `pc_isl32k_p25k6_hr100_c32` | `185.6` / `104.0 ms` | `411.0` / `44.0 ms` / `33.1 ms` | `361.1` / **`40.0 ms`** / `70.4 ms` / **`5,218 ms`** | `1.95×` | `0.88×` / **`0.91×`** | **7 uncached chunks (`~5.1 s`) stall decode** → `itl_p99 = 5.22 s` |
| `pc_isl32k_p16k_hr100_c32` | `111.5` / `130.3 ms` | `238.7` / `57.5 ms` / `33.3 ms` | `202.1` / `68.5 ms` / `70.8 ms` / **`11,682 ms`** | `1.81×` | `0.85×` / `1.19×` | **16 uncached chunks (`~11.8 s`) stall decode** → `itl_p99 = 11.68 s` |
| `pc_isl32k_p0_hr0_c32` | `67.5` / `176.3 ms` | `141.2` / `79.9 ms` / `33.3 ms` | `122.8` / `111.4 ms` / `71.3 ms` / **`22,904 ms`** | `1.82×` | `0.87×` / `1.39×` | **32 uncached chunks (`~23.5 s`) stall decode** → `itl_p99 = 22.90 s` |
| `pc_isl64k_p51k2_hr100_c16` | `94.4` / `74.6 ms` | `196.4` / `31.6 ms` / `32.7 ms` | `176.1` / **`28.2 ms`** / `70.1 ms` / **`220.4 ms`** | `1.87×` | `0.90×` / **`0.89×`** | `tpot_p50` drops `-10.8%`, `tpot_mean` `32.3→40.0 ms`, wall `41.7→46.5 s` |
| `isl128k_osl256_c8` | `10.2` / `71.2 ms` | `19.5` / `33.1 ms` / `31.6 ms` | `16.5` / **`18.3 ms`** / `69.1 ms` / `458.8 ms` | `1.63×` | `0.85×` / **`0.55×`** | `tpot_p50` drops **`-44.7%`**, but TTFT `96.9→118.6 s` (`+22%`) |

### 5.2 Four Trace-Proven Reasons Behind the High-Concurrency `32K/64K` Prefix-Sweep Tradeoff

1. **3.19× Smaller Paged CSA2/Indexer KV Pool (`14,598 → 4,571` pages = `1.883 GiB`, plus `17,152` Draft SWA Slots) Despite `35.1 GiB` Free HBM:** Every INT8+Pallas+DSpark trace allocates only `4,571` CSA2/indexer pages (`1.883 GiB`), down `3.19×` from Pallas+SC (k=1) (`14,598` pages = `6.01 GiB`) and `20.66×` from Prefix Cache (Radix) (`94,434` pages = `38.9 GiB`), leaving `35.0–35.15 GiB` of HBM unallocated. Under high-concurrency `32K/64K` prefix-sweep (`c=16..32` + cached Radix prefix tree), the reduced KV/Radix pool forces tighter admission/eviction cycles.
2. **Interleaved Uncached Prefill Stalls Freeze Active Decoding (`itl_p99 = 1.27 s → 22.90 s` vs. Pallas+SC (k=1)'s `33 ms`):** Look at the exact mathematical match across the `32K` prefix sweep: `p30k4` (`1.6K` uncached = 2 chunks × `735 ms` = `1.47 s` → `itl_p99 = 1.27 s`), `p25k6` (`6.4K` = 7 chunks = `5.15 s` → `5.22 s`), `p16k` (`16K` = 16 chunks = `11.76 s` → `11.68 s`), `p0` (`32K` = 32 chunks = `23.5 s` → `22.90 s`)! We caught this exact interleaving live inside `decode_c256` (two `~1.1 s` `EXTEND1K + EXTEND512` bursts interrupting steady `DRAFT+VERIFY`). Median requests during uninterrupted decode enjoy lower TPOT (`28.2–28.4 ms` via DSpark `k=5`), while tail/wave-boundary requests stall behind uncached prefills, stretching total benchmark wall time (`26.0 → 27.5 s`, `39.9 → 45.4 s`, `41.7 → 46.5 s`) and trimming aggregate `output_tok_s` by `5%–13%`.
3. **Zero Speculative Speedup on Prefill + `+0.91 ms` `draft_kv` + `+3.7 ms` Host Gap + `gloo` Sync Overhead:** Speculative decoding accelerates only the `256`-token decode phase (`~7–10 s`), whereas uncached 32K/64K prefill accounts for most of wall time (`~735 ms/1K chunk` vs `702 ms` in Pallas+SC (k=1), plus the `166 ms` `gloo:all_gather` stall caught in `prefill_32k`).
4. **Long-Context Verify Scaling (`6×` Query Tokens in `csa2`, `fp8_*_mqa_logits`, and Post-TopK TC Gathers):** Even at `isl=512`, `decode_c256` verify spends `14.94 ms/cycle` (`8.82` `csa2` + `4.66` post-TopK TC gathers + `1.46` `fp8_*_mqa_logits`) vs `5.87 ms` in Pallas+SC (k=1) (`2.55×`). At `32K/64K` context, `fp8_paged_mqa_logits_dense` and `csa2` scale with context × `(k+1)=6`, narrowing DSpark's decode margin at high concurrency.

---

## 6. Ranked Remaining Optimization Levers (Post-INT8+Pallas+DSpark)

### 6.1 `decode_c16` Priority Ranking (Steady Cycle = `68.77 ms` wall)

| Rank | Lever Kind | Phase | Share (`% wall`) | Pct of Roofline | Summary & Next Step |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | `kernel-block` | `decode` | **16.8%** (`query_events_db`) | 49.5% | Local Chip-0 INT8 gmm_v2 across 40 verify layers (g=24, m=4608: 7.89 ms gate_up + 3.57 ms down = 11.46 ms) + 3 draft layers (0.11 ms) = 11.56 ms/cycle (16.8% wall). At 48 tok/rank (768 tok/slice), active experts/chip jump from ~1.4 (Pallas+SC (k=1)) to ~9.5 (up to 15/24, 444 us max) at 28.4 us/expert (49.5% HBM roofline), also driving #2 EP straggler wait. (`gmm_v2-g_24-m_4608-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.66.lhs_ref`) **Next step:** Tune gmm_v2 decode-verify tiling (tm=32/64 vs 128) and evaluate fast-LUT INT4/FP4 MoE weights to halve per-expert HBM read bytes from 39.3 MB toward the 14.2 us / 7.1 us floor. |
| **2** | `host-critical-path` | `decode` | **16.7%** (`query_events_db`) | — | Double host-device synchronization bubble per DSpark cycle: 7.33 ms draft->verify gap (CopyTpuToCpu + step[VERIFY bs=8] dispatch) + 2.95 ms verify->draft gap + 1.22 ms barrier-cores = 11.50 ms/cycle (16.7% wall; +4.97 ms higher than Pallas+SC (k=1)'s single 6.53 ms gap). **Next step:** Fuse DSpark draft->verify handoff on-device (remove host CopyTpuToCpu between draft and verify) and overlap verify->draft scheduling to reclaim ~7-9 ms/cycle. |
| **3** | `exposed-collective` | `decode` | **15.1%** (`query_events_db`) | — | Exposed MoE EP ICI wire floor across 40 verify layers (AG 3.80 ms + AR 6.10 ms wire floor at 152.4 us/layer on bf16[768,5120]) + 3 draft layers (AG 0.24 ms + ~0.23 ms AR floor) = ~10.37 ms/cycle (15.1% wall). **Next step:** Replace replicated all-reduce (bf16[768,5120]) with reduce-scatter (halves combine volume) and quantize AG dispatch to INT8/FP8. |
| **4** | `load-imbalance` | `decode` | **9.0%** (`query_events_db`) | — | Remote EP straggler wait inside distributed_all_reduce: ~5.57 ms/cycle in verify (11.66 ms measured vs 6.10 ms wire floor) + ~0.65 ms/cycle in 3L draft (0.88 ms vs ~0.23 ms floor) = ~6.22 ms/cycle (9.0% wall), amplified by padding c=16 (bs=1/rank) to bs=8 (42/48 dummy tokens/rank). **Next step:** Add smaller verify batch buckets (bs=1,2,4 instead of padding bs=1->8) and zero/mask dummy tokens before MoE routing so padded tokens do not activate ~8 extra experts/chip. |
| **5** | `sharding-overhead` | `decode` | **9.0%** (`query_events_db`) | — | MoE token routing + permute/unpermute staging across verify + draft: vl_routing.py:104/105 (3.06 ms) + verify permute/unpermute (2.51 ms) + draft TC fallback ragged_gather_reduce_v2.py:109/112 (0.56 ms) + draft router (0.08 ms) = 6.21 ms/cycle (9.0% wall). **Next step:** Compute router top-k on local 48 tokens before all-gather (16x smaller input) and enable SparseCore sc_ragged_gather_reduce_v2 for the 3 draft layers. |
| **6** | `kernel-block` | `decode` | **3.7%** (`query_events_db`) | — | csa2 Pallas attention (VMEM-acc fallback) across 40 verify layers (bf16[48,64,512]: 2.45 ms) + 3 draft layers (bf16[40,64,512]: 0.06 ms) = 2.51 ms/cycle (3.7% wall). (`csa2.66`) **Next step:** Pipeline register/MXU accumulators in csa2 to remove VMEM RMW fallback. |
| **7** | `other` | `decode` | **2.0%** (`query_events_db`) | — | Four redundant 256 MiB static RoPE table HBM copies (copy.*cos_sin_cache_hbm_ref: 2x in verify = 0.69 ms + 1x in draft = 0.345 ms + 1x in draft_kv = 0.345 ms) = 1.38 ms/cycle (2.0% wall; 67% of draft_kv alone!). **Next step:** Bind cos_sin_cache_hbm_ref via read-only buffer aliasing across verify, draft, and draft_kv to reclaim 1.38 ms/cycle immediately. |
| **8** | `kernel-block` | `decode` | **1.7%** (`query_events_db`) | — | Post-SC-TopK TensorCore 2D scalar gather_fusion bug now hits decode verify: sparsecore_topk.py:1467 (0.63 ms) + selection.py:64 (0.58 ms) = 1.20 ms/cycle (1.7% wall, 5x larger than Pallas+SC (k=1)'s 0.24 ms), while SparseCore sc_topk_direct_b48 + block_topk itself takes only 0.045 ms exposed TC. (`gather_fusion.9`) **Next step:** Return (values, indices) directly from sc_topk_direct and offload selection.py:64 to SparseCore. |
| **9** | `recompilation-padding` | `decode` | **1.5%** (`query_events_db`) | — | Padding bs=1/rank up to bs=8 (8x padded tokens = 48 instead of 6) drives 42/48 dummy verify tokens/rank (inflating gmm_v2 active experts, collectives, and mHC) plus 0.33 ms/cycle hc_split_sinkhorn_pallas pad/slice wrapper overhead. **Next step:** Compile smaller speculative verify buckets (bs=1, 2, 4) for low-concurrency latency-critical serving. |


### 6.2 `decode_c256` Priority Ranking (Steady `bs=32` Cycle = `150.94 ms` wall; Mixed Trace)

| Rank | Lever Kind | Phase | Share (`% wall`) | Pct of Roofline | Summary & Next Step |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | `exposed-collective` | `decode` | **24.1%** (`query_events_db`) | — | Exposed MoE EP ICI wire floor in steady-state bs=32 verify+draft (bf16[3072,5120] 30 MiB verify + bf16[2560,5120] draft): verify AG 14.32 ms + verify AR wire floor 20.20 ms (505 us/layer) + draft AG 0.89 ms + ~1.05 ms draft AR floor = ~36.46 ms/cycle (24.1% of 151.25 ms steady wall). **Next step:** Replace replicated all-reduce (bf16[3072,5120]) with reduce-scatter (cuts combine ICI bytes 2x, saving ~10 ms/cycle), compress AG to FP8/INT8 (~7 ms saved), and add bs=16 verify bucket so c=256 does not over-pad 2x to bs=32. |
| **2** | `kernel-block` | `decode` | **13.2%** (`query_events_db`) | — | Local Chip-0 INT8 gmm_v2 in steady-state bs=32 verify+draft: 40L verify (g=24, m=18,432: 13.64 ms gate_up + 6.01 ms down = 19.65 ms, up 5.76x from Pallas+SC (k=1)'s 3.41 ms) + 3L draft (0.25 ms) = 19.90 ms/cycle (13.2% wall). At 3,072 tok/slice (18,432 expert assignments), all 24 experts saturate and hot layers hit 1,181 us, also driving #3 EP straggler wait. (`gmm_v2-g_24-m_18432-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref`) **Next step:** Adopt true W8A8 (s8 LHS x s8 RHS) INT8 MXU inside gmm_v2 (currently bf16 LHS x s8 RHS), tune tm=256 for compute-bound verify, and avoid bs=16->32 over-padding. |
| **3** | `load-imbalance` | `decode` | **13.0%** (`query_events_db`) | — | Remote EP straggler wait inside distributed_all_reduce in steady-state bs=32 verify+draft: ~18.30 ms/cycle in verify (38.50 ms measured vs 20.20 ms wire floor) + ~1.30 ms/cycle in 3L draft (2.35 ms vs ~1.05 ms floor) = ~19.60 ms/cycle (13.0% wall), amplified by bs=16->32 dummy tokens. **Next step:** Eliminate bs=16->32 padding (compile bs=16 and bs=24 verify buckets) and mask dummy tokens out of MoE routing. |
| **4** | `host-critical-path` | `decode` | **10.1%** (`query_events_db`) | — | Double host-device sync gap in steady-state bs=32 DSpark cycle: 10.40 ms draft->verify + 3.46 ms verify->draft + 1.41 ms barrier-cores = 15.27 ms/cycle (10.1% wall; +8.58 ms higher than Pallas+SC (k=1)'s 6.69 ms). **Next step:** Keep draft->verify handoff on-device (remove host CopyTpuToCpu sync) and overlap verify->draft scheduler prep. |
| **5** | `sharding-overhead` | `decode` | **7.1%** (`query_events_db`) | — | MoE router top-k + gather on replicated 3,072 tokens (vl_routing.py:104 4.01 ms + :105 4.82 ms) + verify/draft permute-unpermute (1.69 ms) + draft router (0.21 ms) = 10.73 ms/cycle (7.1% wall; 5x higher than Pallas+SC (k=1)). **Next step:** Compute router top-k on local 192 tokens before all-gather (16x less routing work, reclaiming ~7-8 ms/cycle). |
| **6** | `kernel-block` | `decode` | **6.0%** (`query_events_db`) | — | csa2 Pallas attention (VMEM-acc fallback) across 48 verify calls (32 single-out + 16 tuple-out on bf16[192,64,512]: 8.82 ms) + 3 draft calls (0.18 ms) = 9.01 ms/cycle (6.0% wall; scales with context length at 32K/64K). (`csa2.69`) **Next step:** Pipeline register/MXU accumulators in csa2 and investigate why bs=32 verify triggers 48 csa2 calls (16 extra tuple-out stages vs 40 in decode_c16). |
| **7** | `scheduler-batching` | `mixed` | **5.5%** (`query_events_db`) | — | Mixed prefill-into-decode preemption + bs=16->32 verify over-padding: two interleaved EXTEND1K+EXTEND512 pairs (2.20 s total = 54% of capture) interrupt steady decode for >1.1 s each (driving benchmark itl_p99=2.37 s at c=256 and 1.27-22.9 s on 32K prefix-sweep), while running bs=32 (192 tok/rank) for c=256 (16 reqs/rank) doubles verify token load past the compute ridge. **Next step:** Add bs=16/24 verify buckets, raise KV pool size from 4,571 pages (using 35.0 GiB free HBM) to avoid forced prefill-decode interleaving/evictions, and adaptively reduce k (k=5 -> k=2/1) when active batch exceeds the compute ridge (bs >= 16/rank). |
| **8** | `kernel-block` | `decode` | **3.1%** (`query_events_db`) | — | Post-SC-TopK TensorCore 2D scalar gather_fusion bug in steady bs=32 verify: sparsecore_topk.py:1467 (2.38 ms) + selection.py:64 (2.28 ms) = 4.66 ms/cycle (3.1% wall; plus 65.01 ms/chunk in interleaved EXTEND1K!), while SC sc_topk_direct_b192 + block_topk itself takes only 0.037 ms exposed TC. (`gather_fusion.9`) **Next step:** Return (values, indices) directly from sc_topk_direct and offload selection.py:64 to SparseCore (reclaims ~4.5 ms/cycle in decode verify and ~60 ms/chunk in prefill). |
| **9** | `memory-capacity` | `mixed` | **2.0%** (`get_memory_profile`) | — | 3.19x smaller paged CSA2/indexer KV pool (4,571 pages = 1.883 GiB vs Pallas+SC (k=1)'s 14,598 pages = 6.01 GiB; plus 17,152 draft SWA slots) despite 35.00 GiB free HBM (60.72 / 95.73 GiB), constraining concurrent long-context KV + Radix prefix cache residency on 32K/64K c=16..32 sweeps. **Next step:** Increase SGLang mem_fraction_static / KV pool allocator headroom under DSpark+INT8_MOE so free HBM (~25+ GiB usable) expands KV/Radix capacity back toward >=15,000-25,000 pages. |


### 6.3 `prefill_32k` Priority Ranking (Steady 1K Chunk = `735.26 ms` wall; Chip 0 Idle `bs=0`)

| Rank | Lever Kind | Phase | Share (`% wall`) | Pct of Roofline | Summary & Next Step |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | `load-imbalance` | `prefill` | **29.4%** (`query_events_db`) | — | EP straggler wait inside distributed_all_reduce on 40L 1K prefill (~216.5 ms/chunk above ~90 ms ICI wire floor; 306.48 ms total AR vs 34.16 ms local Chip-0 gmm_v2; up +35.6 ms in AR+GMM vs Pallas+SC (k=1) due to 8 idle DP ranks routing 8,192 identical dummy tokens onto the same experts on remote chips). **Next step:** Mask dummy tokens from idle DP ranks out of MoE routing/group counts so 8 idle ranks do not create hot-expert stragglers on remote chips (~170-210 ms/chunk savings). |
| **2** | `exposed-collective` | `prefill` | **22.2%** (`query_events_db`) | — | Exposed MoE EP ICI wire floor across all 40 layers + 40L vs 20L Causal Encoder tax: 73.0 ms AG wire floor (1.83 ms/layer on 160 MiB) + ~90 ms AR wire floor = ~163 ms/chunk wire floor (22.2% wall; executing all 40L instead of 20L Causal Encoder doubles total prefill time!). **Next step:** Skip Decoder layers L20-39 during prompt prefill (20L Causal Encoder halves prefill time ~2x), replace replicated all-reduce with reduce-scatter (~45 ms saved), and quantize AG dispatch to FP8/INT8. |
| **3** | `kernel-block` | `prefill` | **14.9%** (`query_events_db`) | — | Active-rank indexer + post-SC-TopK TensorCore 2D scalar gather_fusion bug: directly measured as 109.77 ms/chunk excess AG barrier wait on Chip 0's exact 8 indexer layers (L02/L08/L14/L20/L24/L28/L32/L36: AG=9.44-18.26 ms vs 1.83 ms floor), and directly confirmed on active Chip 0 in decode_c256/extend1k (same module 15703358830005181218) where sparsecore_topk.py:1467 = 52.93 ms + selection.py:64 = 12.09 ms = 65.01 ms/chunk TC scalar gather + ~40 ms fp8_*_mqa_logits at 32K! (`distributed_all_gather_into_tensor.88`) **Next step:** Return (values, indices) directly from sc_topk_direct and offload selection.py:64 to SparseCore (~60 ms/chunk immediate savings), and skip L20-39 decoder indexers in 20L prefill (~15 ms saved). |
| **4** | `kernel-block` | `prefill` | **6.0%** (`query_events_db`) | — | csa2 Pallas core attention (VMEM-acc fallback, 96 calls = 32 single-out + 64 tuple-out on bf16[1024,64,512]): 44.48 ms/chunk (6.0% wall; unchanged from Pallas+SC (k=1)'s 44.42 ms). (`csa2.121`) **Next step:** Pipeline register/MXU accumulators in csa2 and skip L20-39 in 20L prompt prefill. |
| **5** | `sharding-overhead` | `prefill` | **6.0%** (`query_events_db`) | — | MoE router top-k and gather executed on replicated 16,384 tokens across EP16 (vl_routing.py:105 gather_fusion 24.23 ms + vl_routing.py:104 topk 19.59 ms) = 43.82 ms/chunk (6.0% wall; unchanged from Pallas+SC (k=1)'s 44.46 ms). **Next step:** Run MoE router top-k on local 1,024 tokens before all-gather (16x less work -> saves ~40 ms/chunk). |
| **6** | `kernel-block` | `prefill` | **4.6%** (`query_events_db`) | — | Local Chip-0 INT8 gmm_v2 (g=24, m=98,304: gate_up 23.81 ms w/ fused SiLU-mul + down 10.35 ms) = 34.16 ms/chunk (4.6% wall on Chip 0; 51.77 ms on active Chip 0 in decode_c256/extend1k; bf16 LHS x s8 RHS interface). (`gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref`) **Next step:** Upgrade gmm_v2 prefill to true W8A8 (s8 LHS x s8 RHS) with tm=256/512 and skip L20-39 in 20L prefill. |
| **7** | `other` | `prefill` | **3.0%** (`query_events_db`) | — | Non-Sinkhorn FP32 mHC 4x residual stream mixing + 79 hc_fence copies = 22.15 ms/chunk (3.0% wall; hc_split_sinkhorn_pallas itself is only 0.175 ms kernel / 0.465 ms with wrapper). **Next step:** Keep 4x mHC residual stream in BF16 and eliminate redundant hc_fence copies (~12-15 ms/chunk saved). |
| **8** | `host-critical-path` | `prefill` | **2.2%** (`query_events_db`) | — | Inter-step host gap (15.11 ms/chunk steady, up +3.66 ms from Pallas+SC (k=1)'s 11.45 ms; plus one 165.97 ms gloo:all_gather stall before chunk #10) + barrier-cores (0.83 ms/chunk) = 15.94 ms/chunk steady (2.2% wall). **Next step:** Overlap host chunk scheduling and gloo DP metadata sync with TPU execution. |
| **9** | `other` | `prefill` | **0.2%** (`query_events_db`) | — | DSpark prefill draft_kv write (0.914 ms/chunk, of which 0.345 ms is a 3rd redundant 256 MiB copy.cos_sin_cache_hbm_ref) + main model's 2x redundant cos_sin_cache copies (0.692 ms) = 1.61 ms/chunk (0.2% wall). **Next step:** Alias cos_sin_cache_hbm_ref read-only and fuse draft_kv KV projection into the main prefill graph. |


---

## 7. Top 35 HLO Operations & Custom Call Provenance, Fusion & Verbatim Call Shapes

> **Provenance Note:** All `source` lines come directly from `get_hlo_stats` stack traces and `get_top_hlo_ops` (zero `_internal/pallas.py` wrapper overrides were required; SGLang's Pallas dispatchers already carry their direct `sglang_tpu/...` call-site lines). `per_call_us` equals `total_self_time_us / occurrences` from `get_hlo_stats` (which sums across both Megacore cores `TPU:0 + TPU:1`, so dividing by `occurrences` yields exact per-core per-call microseconds). `fusion` and `fused_with` are extracted directly from the exported HLO module text (`hlo_*.txt`). `source_file` is omitted on `hot_ops` and `levers` because all `/sgl-workspace/sglang/...` and `/dev/shm/hc_split_sinkhorn_pallas.py` paths reside inside the remote server container image and these are offline archived traces with no live server job to introspect.

### decode_c16 (`51` ops: Top 35 by `get_hlo_stats` self time + representative Pallas/Mosaic custom calls)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `convolution_convert_fusion.3` | `fusion` | `/sgl-workspace/sglang/python/sglang/srt/models/dspark.py:142` | 543.21 | `convolution_convert_fusion.3` | `fusion, convolution, convert` |
| #2 | `convolution_convert_fusion.40` | `fusion` | `...orkspace/sglang/python/sglang/srt/layers/logits_processor.py:1759` | 529.23 | `convolution_convert_fusion.40` | `fusion, convolution, convert` |
| #3 | `distributed_all_reduce.245` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 426.80 | `null` | `[]` |
| #4 | `distributed_all_reduce.238` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 415.15 | `null` | `[]` |
| #5 | `distributed_all_reduce.240` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 409.17 | `null` | `[]` |
| #6 | `distributed_all_reduce.224` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 378.79 | `null` | `[]` |
| #7 | `distributed_all_reduce.233` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 362.65 | `null` | `[]` |
| #8 | `distributed_all_reduce.217` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 362.31 | `null` | `[]` |
| #9 | `distributed_all_reduce.231` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 362.25 | `null` | `[]` |
| #10 | `distributed_all_reduce.226` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 346.41 | `null` | `[]` |
| #11 | `distributed_all_reduce.259` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 346.20 | `null` | `[]` |
| #12 | `copy.3794.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 346.00 | `null` | `[]` |
| #13 | `copy.9.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 345.01 | `null` | `[]` |
| #14 | `copy.165.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 344.85 | `null` | `[]` |
| #15 | `copy.3822.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 343.86 | `null` | `[]` |
| #16 | `distributed_all_reduce.216` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 339.32 | `null` | `[]` |
| #17 | `distributed_all_reduce.251` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 331.55 | `null` | `[]` |
| #18 | `distributed_all_reduce.210` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 327.03 | `null` | `[]` |
| #19 | `distributed_all_reduce.239` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 319.82 | `null` | `[]` |
| #20 | `distributed_all_reduce.272` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 317.64 | `null` | `[]` |
| #21 | `distributed_all_reduce.225` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 311.29 | `null` | `[]` |
| #22 | `distributed_all_reduce.273` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 306.85 | `null` | `[]` |
| #23 | `distributed_all_reduce.212` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 303.69 | `null` | `[]` |
| #24 | `distributed_all_reduce.253` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 301.52 | `null` | `[]` |
| #25 | `distributed_all_reduce.20` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 300.44 | `null` | `[]` |
| #26 | `gmm_v2-g_24-m_4608-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.41.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 300.41 | `null` | `[]` |
| #27 | `distributed_all_reduce.223` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 299.11 | `null` | `[]` |
| #28 | `gmm_v2-g_24-m_4608-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.73.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 298.34 | `null` | `[]` |
| #29 | `distributed_all_reduce.275` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 297.75 | `null` | `[]` |
| #30 | `distributed_all_reduce.16` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 295.27 | `null` | `[]` |
| #31 | `distributed_all_reduce.274` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 292.67 | `null` | `[]` |
| #32 | `distributed_all_reduce.261` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 291.87 | `null` | `[]` |
| #33 | `distributed_all_reduce.265` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 290.96 | `null` | `[]` |
| #34 | `distributed_all_reduce.232` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 287.69 | `null` | `[]` |
| #35 | `distributed_all_reduce.15` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 286.49 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_4608-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.41` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 134.15 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...ng/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 81.91 | `null` | `[]` |
| CC | `csa2.66` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 73.09 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.6` | `custom-call` | `...ng_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 56.89 | `null` | `[]` |
| CC | `gmm_v2-g_8-m_1920-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.3.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 25.98 | `null` | `[]` |
| CC | `csa2.3` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 18.71 | `null` | `[]` |
| CC | `gmm_v2-g_8-m_1920-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.4` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 14.23 | `null` | `[]` |
| CC | `rope.104` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 7.07 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.11` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 4.78 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.159` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 4.58 | `null` | `[]` |
| CC | `rope.166.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 3.43 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 3.31 | `null` | `[]` |
| CC | `rope.6.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 2.90 | `null` | `[]` |
| CC | `write_packed_fp8_pages.6` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 2.40 | `null` | `[]` |
| CC | `rope.11` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 2.02 | `null` | `[]` |
| CC | `rope.3` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 1.91 | `null` | `[]` |

**Verbatim HLO Custom-Call Shapes (`decode_c16`):**

- **`gmm_v2-g_24-m_4608-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.41.lhs_ref`** (300.41 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=9.01, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[4608,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[4608,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_4608-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.73.lhs_ref`** (298.34 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=8.95, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[4608,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[4608,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_4608-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.41`** (134.15 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=4.02, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[4608,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[4608,5120]{1,0:T(8,128)(2,1)}`
- **`fp8_paged_mqa_logits_dense.7`** (81.91 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=2.46, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (7): `s32[9]{0:T(128)}`, `s32[48]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[48,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[48,32]{1,0:T(8,128)}`, `s32[329112,128]{1,0:T(8,128)}`, `s32[8,2,512]{2,1,0:T(2,128)}`
  - Outputs (1): `f32[48,131072]{1,0:T(8,128)}`
- **`csa2.66`** (73.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=2.19, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (11): `s32[9]{0:T(128)S(1)}`, `s32[48]{0:T(128)S(1)}`, `s32[48]{0:T(128)}`, `s32[8,6]{1,0:T(8,128)}`, `s32[8,2]{1,0:T(8,128)}`, `bf16[48,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[48,512,128]{2,1,0:T(8,128)}`, `f32[48,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[48,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[48,64,512]{2,1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.6`** (56.89 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=1.71, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (6): `s32[49]{0:T(128)S(1)}`, `s32[192]{0:T(256)}`, `s32[]{:T(128)}`, `f8e4m3fn[48,32,128]{2,1,0:T(32,128)(4,1)S(1)}`, `f32[48,32]{1,0:T(8,128)S(1)}`, `s32[405504,128]{1,0:T(8,128)}`
  - Outputs (1): `f32[48,16384]{1,0:T(8,128)}`
- **`gmm_v2-g_8-m_1920-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.3.lhs_ref`** (25.98 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=draft (program_id=1075782663770429735, total_self_ms_2cores=0.78, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[8]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[1920,5120]{1,0:T(8,128)(2,1)}`, `s8[8,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[8,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[1920,2560]{1,0:T(8,128)(2,1)}`
- **`csa2.3`** (18.71 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, module=draft (program_id=1075782663770429735, total_self_ms_2cores=0.56, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (9): `s32[9]{0:T(128)S(1)}`, `s32[40]{0:T(128)S(1)}`, `s32[40]{0:T(128)}`, `s32[8,6]{1,0:T(8,128)S(1)}`, `s32[8,2]{1,0:T(8,128)S(1)}`, `bf16[40,64,512]{2,1,0:T(8,128)(2,1)}`, `bf16[268,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[40,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[40,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_8-m_1920-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.4`** (14.23 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=draft (program_id=1075782663770429735, total_self_ms_2cores=0.43, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[8]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[1920,2560]{1,0:T(8,128)(2,1)}`, `s8[8,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[8,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[1920,5120]{1,0:T(8,128)(2,1)}`
- **`rope.104`** (7.07 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=0.21, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[48]{0:T(128)S(1)}`, `bf16[48,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[48,512]{1,0:T(8,128)(2,1)}`
- **`hc_split_sinkhorn_pallas.11`** (4.78 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, module=draft (program_id=1075782663770429735, total_self_ms_2cores=0.14, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.159`** (4.58 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=0.14, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`rope.166.q_hbm`** (3.43 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=0.10, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[48]{0:T(128)}`, `bf16[48,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[48,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gather_page_ids.8`** (3.31 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=0.10, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (2): `s32[48,512]{1,0:T(8,128)}`, `s32[48,512]{1,0:T(8,128)S(1)}`
  - Outputs (1): `s32[48,512]{1,0:T(8,128)}`
- **`rope.6.q_hbm`** (2.90 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=draft (program_id=1075782663770429735, total_self_ms_2cores=0.09, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[40]{0:T(128)S(1)}`, `bf16[40,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[40,64,512]{2,1,0:T(8,128)(2,1)}`
- **`write_packed_fp8_pages.6`** (2.40 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, module=verify (program_id=13851241990487004959, total_self_ms_2cores=0.07, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (6): `s32[49]{0:T(128)S(1)}`, `s32[49]{0:T(128)S(1)}`, `s32[49]{0:T(128)S(1)}`, `s32[48]{0:T(128)S(1)}`, `s32[33,128]{1,0:T(8,128)}`, `s32[4571,40,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[4571,40,128]{2,1,0:T(8,128)}`
- **`rope.11`** (2.02 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=draft (program_id=1075782663770429735, total_self_ms_2cores=0.06, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[40]{0:T(128)S(1)}`, `bf16[40,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[40,512]{1,0:T(8,128)(2,1)}`
- **`rope.3`** (1.91 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=draft_kv (program_id=7012797808536214244, total_self_ms_2cores=0.06, occ_2cores=30) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[48]{0:T(128)S(1)}`, `bf16[48,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[48,512]{1,0:T(8,128)(2,1)}`

### decode_c256 (`71` ops: Top 35 by `get_hlo_stats` self time + representative Pallas/Mosaic custom calls)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `gather_fusion.9` | `fusion` | `...sglang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 13123.23 | `gather_fusion.9` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate, ...` |
| #2 | `gather_fusion.3` | `fusion` | `...sglang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 13122.58 | `gather_fusion.3` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate, ...` |
| #3 | `gather_fusion.5` | `fusion` | `...sglang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 13119.29 | `gather_fusion.5` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate, ...` |
| #4 | `gather_fusion.7` | `fusion` | `...sglang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 13112.93 | `gather_fusion.7` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate, ...` |
| #5 | `distributed_all_reduce.272` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9661.85 | `null` | `[]` |
| #6 | `distributed_all_reduce.219` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8991.95 | `null` | `[]` |
| #7 | `distributed_all_reduce.274` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8918.15 | `null` | `[]` |
| #8 | `distributed_all_reduce.272` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1479.37 | `null` | `[]` |
| #9 | `distributed_all_reduce.224` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1386.47 | `null` | `[]` |
| #10 | `distributed_all_reduce.212` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8270.83 | `null` | `[]` |
| #11 | `distributed_all_reduce.247` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8163.93 | `null` | `[]` |
| #12 | `distributed_all_reduce.226` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1318.09 | `null` | `[]` |
| #13 | `distributed_all_reduce.216` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7900.48 | `null` | `[]` |
| #14 | `distributed_all_reduce.259` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7875.46 | `null` | `[]` |
| #15 | `distributed_all_reduce.211` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7629.82 | `null` | `[]` |
| #16 | `distributed_all_reduce.253` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7504.01 | `null` | `[]` |
| #17 | `distributed_all_reduce.245` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1230.44 | `null` | `[]` |
| #18 | `distributed_all_reduce.238` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7363.10 | `null` | `[]` |
| #19 | `distributed_all_reduce.238` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1221.25 | `null` | `[]` |
| #20 | `distributed_all_reduce.233` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7268.85 | `null` | `[]` |
| #21 | `distributed_all_reduce.252` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7188.03 | `null` | `[]` |
| #22 | `distributed_all_reduce.240` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1190.43 | `null` | `[]` |
| #23 | `distributed_all_reduce.233` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1188.84 | `null` | `[]` |
| #24 | `distributed_all_reduce.226` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7049.04 | `null` | `[]` |
| #25 | `distributed_all_reduce.274` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1152.18 | `null` | `[]` |
| #26 | `distributed_all_reduce.268` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6903.69 | `null` | `[]` |
| #27 | `distributed_all_reduce.251` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1149.46 | `null` | `[]` |
| #28 | `distributed_all_reduce.212` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6829.38 | `null` | `[]` |
| #29 | `distributed_all_reduce.231` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6715.21 | `null` | `[]` |
| #30 | `distributed_all_reduce.231` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1116.63 | `null` | `[]` |
| #31 | `distributed_all_reduce.244` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6687.72 | `null` | `[]` |
| #32 | `distributed_all_reduce.251` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6674.51 | `null` | `[]` |
| #33 | `distributed_all_reduce.239` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1109.43 | `null` | `[]` |
| #34 | `distributed_all_reduce.253` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1101.58 | `null` | `[]` |
| #35 | `distributed_all_reduce.223` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1083.15 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...ng/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 939.40 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...ng/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 4615.08 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_18432-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 721.20 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 3169.80 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_18432-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.69` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 312.85 | `null` | `[]` |
| CC | `csa2.69` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 228.31 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.69` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 1359.82 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_49152-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.47.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 1288.11 | `null` | `[]` |
| CC | `csa2.106` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 1119.49 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.6` | `custom-call` | `...ng_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 138.14 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.7` | `custom-call` | `...ng_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 772.02 | `null` | `[]` |
| CC | `csa2.52` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 574.70 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_49152-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.47` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 554.41 | `null` | `[]` |
| CC | `gmm_v2-g_8-m_7680-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.4.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 77.03 | `null` | `[]` |
| CC | `csa2.3` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 60.56 | `null` | `[]` |
| CC | `gmm_v2-g_8-m_7680-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.4` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 37.12 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 55.54 | `null` | `[]` |
| CC | `rope.119` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 47.32 | `null` | `[]` |
| CC | `rope.134` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 35.44 | `null` | `[]` |
| CC | `rope.134` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 5.89 | `null` | `[]` |
| CC | `rope.161.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 34.90 | `null` | `[]` |
| CC | `rope.137.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 5.59 | `null` | `[]` |
| CC | `decode_swa_sort_pack.3` | `custom-call` | `.../sglang_tpu/models/deepseek_v41/kernels/decode_preparation.py:111` | 4.85 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 28.14 | `null` | `[]` |
| CC | `rope.8.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 5.04 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.83` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 4.80 | `null` | `[]` |
| CC | `write_packed_fp8_pages.5` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 4.37 | `null` | `[]` |
| CC | `rope.168.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 22.59 | `null` | `[]` |
| CC | `dsv41_main_records_matrix.13` | `custom-call` | `.../sglang_tpu/models/deepseek_v41/kernels/decode_preparation.py:111` | 3.24 | `null` | `[]` |
| CC | `rope.5.refs_1_` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 2.84 | `null` | `[]` |
| CC | `rope.11` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 2.60 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.6` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.25 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 3.44 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.159` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.88 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.113` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.81 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 2.12 | `null` | `[]` |

**Verbatim HLO Custom-Call Shapes (`decode_c256`):**

- **`fp8_paged_mqa_logits_dense.7`** (939.40 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=22.55, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (7): `s32[33]{0:T(128)}`, `s32[192]{0:T(256)}`, `s32[]{:T(128)}`, `f8e4m3fn[192,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[192,32]{1,0:T(8,128)}`, `s32[329112,128]{1,0:T(8,128)}`, `s32[32,2,512]{2,1,0:T(2,128)}`
  - Outputs (1): `f32[192,131072]{1,0:T(8,128)}`
- **`fp8_paged_mqa_logits_dense.7`** (4615.08 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=18.46, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (7): `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[329112,128]{1,0:T(8,128)}`, `s32[64,2,512]{2,1,0:T(2,128)}`
  - Outputs (1): `f32[1024,131072]{1,0:T(8,128)}`
- **`gmm_v2-g_24-m_18432-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref`** (721.20 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=17.31, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[18432,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[18432,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref`** (3169.80 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=12.68, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[98304,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_18432-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.69`** (312.85 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=7.51, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[18432,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[18432,5120]{1,0:T(8,128)(2,1)}`
- **`csa2.69`** (228.31 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=5.48, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (11): `s32[33]{0:T(128)S(1)}`, `s32[192]{0:T(256)S(1)}`, `s32[192]{0:T(256)S(1)}`, `s32[32,8]{1,0:T(8,128)S(1)}`, `s32[32,2]{1,0:T(8,128)S(1)}`, `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[192,512,128]{2,1,0:T(8,128)}`, `f32[192,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[192,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.69`** (1359.82 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=5.44, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_49152-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.47.lhs_ref`** (1288.11 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=extend512 (program_id=13959251238525248999, total_self_ms_2cores=5.15, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[49152,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[49152,2560]{1,0:T(8,128)(2,1)}`
- **`csa2.106`** (1119.49 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=4.48, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (11): `s32[65]{0:T(128)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[64,21]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[1024,512,128]{2,1,0:T(8,128)}`, `f32[1024,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[1024,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.6`** (138.14 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=3.32, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (6): `s32[193]{0:T(256)S(1)}`, `s32[768]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[192,32,128]{2,1,0:T(32,128)(4,1)S(1)}`, `f32[192,32]{1,0:T(8,128)S(1)}`, `s32[1622016,128]{1,0:T(8,128)}`
  - Outputs (1): `f32[192,16384]{1,0:T(8,128)}`
- **`fp8_gathered_mqa_logits.7`** (772.02 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=3.09, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (6): `s32[1025]{0:T(1024)S(1)}`, `s32[4096]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)S(1)}`, `s32[8650752,128]{1,0:T(8,128)}`
  - Outputs (1): `f32[1024,16384]{1,0:T(8,128)}`
- **`csa2.52`** (574.70 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, module=extend512 (program_id=13959251238525248999, total_self_ms_2cores=2.30, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (11): `s32[65]{0:T(128)S(1)}`, `s32[512]{0:T(512)S(1)}`, `s32[512]{0:T(512)S(1)}`, `s32[64,13]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[512,512,128]{2,1,0:T(8,128)}`, `f32[512,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[512,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_49152-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.47`** (554.41 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=extend512 (program_id=13959251238525248999, total_self_ms_2cores=2.22, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[49152,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[49152,5120]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_8-m_7680-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.4.lhs_ref`** (77.03 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=draft (program_id=12963010487565543447, total_self_ms_2cores=1.69, occ_2cores=22) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[8]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[7680,5120]{1,0:T(8,128)(2,1)}`, `s8[8,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[8,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[7680,2560]{1,0:T(8,128)(2,1)}`
- **`csa2.3`** (60.56 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, module=draft (program_id=12963010487565543447, total_self_ms_2cores=1.33, occ_2cores=22) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (9): `s32[33]{0:T(128)S(1)}`, `s32[160]{0:T(256)S(1)}`, `s32[160]{0:T(256)}`, `s32[32,8]{1,0:T(8,128)S(1)}`, `s32[32,2]{1,0:T(8,128)S(1)}`, `bf16[160,64,512]{2,1,0:T(8,128)(2,1)}`, `bf16[268,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[160,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[160,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_8-m_7680-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.4`** (37.12 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=draft (program_id=12963010487565543447, total_self_ms_2cores=0.82, occ_2cores=22) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[8]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[7680,2560]{1,0:T(8,128)(2,1)}`, `s8[8,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[8,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[7680,5120]{1,0:T(8,128)(2,1)}`
- **`gather_page_ids.8`** (55.54 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=0.22, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (2): `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,512]{1,0:T(8,128)S(1)}`
  - Outputs (1): `s32[1024,512]{1,0:T(8,128)}`
- **`rope.119`** (47.32 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=0.19, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[1024,512]{1,0:T(8,128)(2,1)}`
- **`rope.134`** (35.44 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=extend512 (program_id=13959251238525248999, total_self_ms_2cores=0.14, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[512]{0:T(512)S(1)}`, `bf16[512,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[512,512]{1,0:T(8,128)(2,1)}`
- **`rope.134`** (5.89 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=0.14, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[192]{0:T(256)S(1)}`, `bf16[192,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[192,512]{1,0:T(8,128)(2,1)}`
- **`rope.161.q_hbm`** (34.90 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=0.14, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`rope.137.q_hbm`** (5.59 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=0.13, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[192]{0:T(256)S(1)}`, `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}`
- **`decode_swa_sort_pack.3`** (4.85 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/decode_preparation.py:111`, module=draft_kv (program_id=4736592489305908043, total_self_ms_2cores=0.12, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (2): `s32[1,192]{1,0:T(1,128)S(1)}`, `bf16[192,512]{1,0:T(8,128)(2,1)}`
  - Outputs (3): `s32[512,1]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)}`
- **`gather_page_ids.8`** (28.14 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`, module=extend512 (program_id=13959251238525248999, total_self_ms_2cores=0.11, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (2): `s32[512,512]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)S(1)}`
  - Outputs (1): `s32[512,512]{1,0:T(8,128)}`
- **`rope.8.q_hbm`** (5.04 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=draft (program_id=12963010487565543447, total_self_ms_2cores=0.11, occ_2cores=22) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[160]{0:T(256)S(1)}`, `bf16[160,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[160,64,512]{2,1,0:T(8,128)(2,1)}`
- **`hc_split_sinkhorn_pallas.83`** (4.80 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=0.11, occ_2cores=22) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`write_packed_fp8_pages.5`** (4.37 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=0.10, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (6): `s32[257]{0:T(512)S(1)}`, `s32[257]{0:T(512)S(1)}`, `s32[257]{0:T(512)S(1)}`, `s32[192]{0:T(256)S(1)}`, `s32[33,256]{1,0:T(8,128)}`, `s32[4571,40,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[4571,40,128]{2,1,0:T(8,128)}`
- **`rope.168.q_hbm`** (22.59 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=extend512 (program_id=13959251238525248999, total_self_ms_2cores=0.09, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[512]{0:T(512)S(1)}`, `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`
- **`dsv41_main_records_matrix.13`** (3.24 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/decode_preparation.py:111`, module=verify (program_id=6876569039617495152, total_self_ms_2cores=0.08, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[192,512]{1,0:T(8,128)S(1)}`, `s32[32,512]{1,0:T(8,128)S(1)}`, `s32[33]{0:T(128)S(1)}`
  - Outputs (2): `s32[192,512]{1,0:T(8,128)}`, `s32[1,192]{1,0:T(1,128)}`
- **`rope.5.refs_1_`** (2.84 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=draft_kv (program_id=4736592489305908043, total_self_ms_2cores=0.07, occ_2cores=24) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[192]{0:T(256)S(1)}`, `bf16[192,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[192,512]{1,0:T(8,128)(2,1)}`
- **`rope.11`** (2.60 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=draft (program_id=12963010487565543447, total_self_ms_2cores=0.06, occ_2cores=22) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[160]{0:T(256)S(1)}`, `bf16[160,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[160,512]{1,0:T(8,128)(2,1)}`
- **`hc_split_sinkhorn_pallas.6`** (2.25 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, module=draft (program_id=12963010487565543447, total_self_ms_2cores=0.05, occ_2cores=22) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`write_packed_fp8_pages.7`** (3.44 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=0.01, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (6): `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[33,1024]{1,0:T(8,128)}`, `s32[4571,72,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[4571,72,128]{2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.159`** (2.88 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, module=extend512 (program_id=13959251238525248999, total_self_ms_2cores=0.01, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.113`** (2.81 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=0.01, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`write_packed_fp8_pages.7`** (2.12 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, module=extend512 (program_id=13959251238525248999, total_self_ms_2cores=0.01, occ_2cores=4) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (6): `s32[513]{0:T(1024)S(1)}`, `s32[513]{0:T(1024)S(1)}`, `s32[513]{0:T(1024)S(1)}`, `s32[512]{0:T(512)S(1)}`, `s32[33,512]{1,0:T(8,128)}`, `s32[4571,72,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[4571,72,128]{2,1,0:T(8,128)}`

### prefill_32k (`44` ops: Top 35 by `get_hlo_stats` self time + representative Pallas/Mosaic custom calls)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `distributed_all_gather_into_tensor.88` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 18049.59 | `null` | `[]` |
| #2 | `distributed_all_gather_into_tensor.94` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 17979.51 | `null` | `[]` |
| #3 | `distributed_all_gather_into_tensor.100` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 17138.38 | `null` | `[]` |
| #4 | `distributed_all_gather_into_tensor.114` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 15417.57 | `null` | `[]` |
| #5 | `distributed_all_gather_into_tensor.122` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 15329.79 | `null` | `[]` |
| #6 | `distributed_all_gather_into_tensor.118` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 14756.59 | `null` | `[]` |
| #7 | `distributed_all_gather_into_tensor.110` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 14381.31 | `null` | `[]` |
| #8 | `distributed_all_reduce.212` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 13351.93 | `null` | `[]` |
| #9 | `distributed_all_reduce.219` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10730.45 | `null` | `[]` |
| #10 | `distributed_all_reduce.247` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10158.12 | `null` | `[]` |
| #11 | `distributed_all_reduce.211` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10144.52 | `null` | `[]` |
| #12 | `distributed_all_reduce.253` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9851.30 | `null` | `[]` |
| #13 | `distributed_all_reduce.244` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9756.64 | `null` | `[]` |
| #14 | `distributed_all_reduce.226` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9624.35 | `null` | `[]` |
| #15 | `distributed_all_reduce.231` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9559.84 | `null` | `[]` |
| #16 | `distributed_all_reduce.268` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9501.52 | `null` | `[]` |
| #17 | `distributed_all_gather_into_tensor.106` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 9483.55 | `null` | `[]` |
| #18 | `distributed_all_reduce.267` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9435.42 | `null` | `[]` |
| #19 | `distributed_all_reduce.239` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9271.68 | `null` | `[]` |
| #20 | `distributed_all_reduce.238` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9259.62 | `null` | `[]` |
| #21 | `distributed_all_reduce.254` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9110.03 | `null` | `[]` |
| #22 | `distributed_all_reduce.216` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9098.47 | `null` | `[]` |
| #23 | `distributed_all_reduce.217` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8709.32 | `null` | `[]` |
| #24 | `distributed_all_reduce.230` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8623.81 | `null` | `[]` |
| #25 | `distributed_all_reduce.232` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8545.88 | `null` | `[]` |
| #26 | `distributed_all_reduce.273` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8512.33 | `null` | `[]` |
| #27 | `distributed_all_reduce.237` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8477.77 | `null` | `[]` |
| #28 | `distributed_all_reduce.210` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8861.33 | `null` | `[]` |
| #29 | `distributed_all_reduce.240` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7351.94 | `null` | `[]` |
| #30 | `distributed_all_reduce.258` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7140.67 | `null` | `[]` |
| #31 | `distributed_all_reduce.251` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6906.83 | `null` | `[]` |
| #32 | `distributed_all_reduce.274` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6822.80 | `null` | `[]` |
| #33 | `distributed_all_reduce.225` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6781.66 | `null` | `[]` |
| #34 | `distributed_all_reduce.252` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6690.15 | `null` | `[]` |
| #35 | `distributed_all_reduce.272` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6612.35 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.47.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 2407.92 | `null` | `[]` |
| CC | `csa2.121` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 1110.80 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.47` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 1032.97 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 55.56 | `null` | `[]` |
| CC | `rope.3` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 41.20 | `null` | `[]` |
| CC | `rope.175.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 19.21 | `null` | `[]` |
| CC | `rope.115` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 12.30 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.95` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.60 | `null` | `[]` |
| CC | `write_packed_fp8_pages.5` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 1.68 | `null` | `[]` |

**Verbatim HLO Custom-Call Shapes (`prefill_32k`):**

- **`gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.47.lhs_ref`** (2407.92 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=77.05, occ_2cores=32) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[98304,2560]{1,0:T(8,128)(2,1)}`
- **`csa2.121`** (1110.80 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=35.55, occ_2cores=32) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (11): `s32[65]{0:T(128)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[64,21]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[1024,512,128]{2,1,0:T(8,128)}`, `f32[1024,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[1024,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.47`** (1032.97 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=33.05, occ_2cores=32) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`gather_page_ids.8`** (55.56 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=1.78, occ_2cores=32) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (2): `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,512]{1,0:T(8,128)S(1)}`
  - Outputs (1): `s32[1024,512]{1,0:T(8,128)}`
- **`rope.3`** (41.20 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=draft_kv (program_id=16729624475952994844, total_self_ms_2cores=1.32, occ_2cores=32) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[1024,512]{1,0:T(8,128)(2,1)}`
- **`rope.175.q_hbm`** (19.21 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=0.61, occ_2cores=32) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`rope.115`** (12.30 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=0.39, occ_2cores=32) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,32,128]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[1024,32,128]{2,1,0:T(8,128)(2,1)}`
- **`hc_split_sinkhorn_pallas.95`** (2.60 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=0.08, occ_2cores=32) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`write_packed_fp8_pages.5`** (1.68 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, module=extend1k (program_id=15703358830005181218, total_self_ms_2cores=0.05, occ_2cores=32) source_file omitted (kernel path inside remote container image; offline trace analysis without live server).)
  - Operands (6): `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[33,1024]{1,0:T(8,128)}`, `s32[4571,40,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[4571,40,128]{2,1,0:T(8,128)}`


---

## 8. Saved Raw Tool Outputs (`<xprof-artifacts>/`)

Every number in this report is backed by raw XProf CLI JSON/text outputs saved under `<xprof-artifacts>/{decode_c16,decode_c256,prefill_32k}/` (including `get_kpi_metrics.json`, `get_overview.json`, `get_roofline_model.json`, `get_memory_profile.json`, `get_step_trace.json`, `get_top_hlo_ops.json`, `get_hlo_stats.json`, `get_hlo_stats_custom_call_all.json`, `get_kernel_stats.json`, `get_kernel_utilization.json`, `get_llo_analysis.json`, `create_events_db.json`, `events_db_info.json`, `analyze_async_overlap.json`, exported `hlo_*.txt` modules, and all DuckDB `query_events_db` `q_*.json` results).
