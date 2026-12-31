# DeepSeek-V4.1-Flash-1214 on SGLang-TorchTPU Optimized Champion (`v5p-16`, `DP16/EP16`): XProf Diagnostics & INT8+Pallas+DSpark Comparison Report

**Profiler:** `xprof 2.24.4` (run via `python3 -m xprof.cli.xprof_cli`)  
**Configuration Analyzed:** SGLang-TorchTPU Optimized Champion (`2x2x4` Cloud TPU `v5p-16`, `DP=16, EP=16, TP=1`, DSpark `k=5`, `INT8` dense + `INT8` MoE + VMEM Pallas `mHC` Sinkhorn-20 + 8-lane SparseCore Top-K with **ZERO-GATHER direct score output `SGLANG_TPU_V5P_SC_TOPK_ZEROGATHER=1`**, **`mem_fraction_static=0.64`**, **`tpu_compile_bs=[4,8,16,32,64]`**, Radix Cache ON; GSM8K `n=200` `94.0%`, Needle 32K–120K `4/4` `100%`)  
**Baseline Compared:** SGLang INT8+Pallas+DSpark (`results/v5p-16/tpu-agent-suite/diagnostics/sglang_v5p16_int8_pallas_sc_dspark_xprof.md` & `.json`), plus Pallas+SC (k=1) and Prefix Cache (Radix) progression context and measured end-to-end serving suites (`int8-pallas-sc-dspark` vs `optimized-champion`).  
**Run Namespace:** `<session-run-id>`  
**Artifact Note:** The requested `report_path` under `results/v5p-16/tpu-agent-suite/diagnostics/` escaped this session run's artifacts root (`<run-artifacts>/`, and the requested `run_id` `<session-run-id>` has no directory on disk). Per the artifact-root contract, this report (`sglang_v5p16_optimized_champion_xprof.md`), the matching `profiling-result` JSON (`sglang_v5p16_optimized_champion_xprof.md`), and all raw XProf tool outputs are written strictly under `<xprof-artifacts>/`.

---

## 1. Headline Summary & Direct Answers to All Four Questions

All three single-host XProf traces (`tpu-host0`, Chip 0 = `1/16` of the `v5p-16` slice) were read in full (`33.34 s` for `decode_c16`, `73.89 s` for `decode_c256`, and `40.63 s` for `prefill_32k`). Every section strictly separates **measured** XProf outputs from **inferred** root causes and recommendations.

### 1.1 Direct Comparison: INT8+Pallas+DSpark vs. Optimized Champion (Measured)

| Metric | `decode_c16` INT8+Pallas+DSpark (`bs=8`) | `decode_c16` **Optimized Champion (`bs=4`)** | Delta | `decode_c256` INT8+Pallas+DSpark (`bs=32`*) | `decode_c256` **Optimized Champion (`bs=32`*)** | Delta | `prefill_32k` INT8+Pallas+DSpark (1K**) | `prefill_32k` **Optimized Champion (1K**)** | Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Executed Bucket & Slice Tokens** | `DRAFT+VERIFY bs=8` (`40/48` tok/rank, `768`/slice) | **`DRAFT+VERIFY bs=4`** (`20/24` tok/rank, **`384`/slice**) | **2× less padding** | `DRAFT+VERIFY bs=32` (`160/192` tok/rank, `3,072`/slice) | **`DRAFT+VERIFY bs=32`** (`160/192` tok/rank, `3,072`/slice) | **Unchanged (still 2× padded)** | 15 steady `EXTEND1K` (`16,384`/slice) | **15 steady `EXTEND1K`** (`16,384`/slice) | Unchanged |
| **DSpark 3L Draft (`TPU:0` incl.)** | `4.487 ms` | **`3.604 ms`** steady (`3.873` all-15) | **`-19.7%`** | `7.827 ms` | **`7.581 ms`** | `-3.1%` | — | — | — |
| **Target 40L Verify / Extend (`TPU:0`)** | `53.341 ms` | **`43.072 ms`** steady (`43.317` all-15) | **`-19.3%`** (`-10.27 ms`) | `128.692 ms` | **`126.913 ms`** | **`-1.78 ms`** (`-1.4%`) | `719.215 ms` | **`677.086 ms`** steady (`675.43` all-16) | **`-42.13 ms`** (`-5.9%`) |
| **On-Device Verify Argmax (`as_strided`)** | in helpers | `0.068 ms` (in helpers) | — | in helpers | `0.347 ms` | — | — | — | — |
| **Draft KV Write (`TPU:0` incl.)** | `0.516 ms` | **`0.506 ms`** | `-0.01 ms` | `0.507 ms` | **`0.503 ms`** | `-0.00 ms` | `0.914 ms` | **`0.909 ms`** | `-0.01 ms` |
| **Host Sync Gaps / Cycle or Chunk** | `10.279 ms` (`7.33 + 2.95`) | **`9.883 ms`** steady (`6.96 + 2.92`) | `-0.40 ms` | `13.858 ms` (`10.40 + 3.46`) | **`13.776 ms`** (`10.12 + 3.65`) | `-0.08 ms` | `15.111 ms` (+`166 ms` gloo) | **`14.420 ms`** (**0 gloo stalls!**) | **`-0.69 ms`** (no stall) |
| **Steady Consecutive Wall Time** | `68.769 ms` | **`57.128 ms`** (`57.77` all-14) | **`-11.64 ms` (`-16.9%`)** | `150.938 ms` | **`149.066 ms`** (`149.14` sum) | **`-1.87 ms`** (`-1.2%`) | `735.260 ms` | **`692.310 ms`** (`692.44` sum) | **`-42.95 ms` (`-5.8%`)** |
| **Active `EXTEND1K` (`decode_c256`)** | — | — | — | `651.40 ms` (2 chunks) | **`598.31 ms`** (`603.15` / **`593.46`**) | **`-53.09 ms` (`-8.2%`)** | — | — | — |
| **Active `EXTEND512` (`decode_c256`)** | — | — | — | `388.75 ms` (2 chunks) | **`366.13 ms`** (`381.56` / `350.70`) | **`-22.62 ms` (`-5.8%`)** | — | — | — |
| **`sparsecore_topk.py:1467` (`take_along_axis`)** | `0.629 ms` | **`0.000 ms`** | **-100.0% ELIMINATED** | `2.378 ms` verify / **`52.93 ms`** `ext1k` | **`0.000 ms`** verify / **`0.000 ms`** `ext1k` | **-100.0% ELIMINATED** | `~52.9 ms` (inside AG) | **`0.000 ms`** (AG `-57.4 ms`!) | **-100.0% ELIMINATED** |
| **`selection.py:64` (sibling TC gather)** | `0.575 ms` | **`0.306 ms`** (`0.286` gather) | `-46.8%` (from `bs=8→4`) | `2.277 ms` verify / `12.09 ms` `ext1k` | **`2.306 ms`** verify / **`12.15 ms`** `ext1k#2` | **UNFIXED** | `~12.1 ms` (inside AG) | **`~12.1 ms`** (inside AG) | **UNFIXED** |
| **`duty_cycle_percent` (`get_kpi_metrics`)** | `"82.7%"` | **`"78.5%"`** | `-4.2 pp` (shorter compute) | `"88.3%"` (mixed) | **`"92.2%"`** (mixed) | **`+3.9 pp`** | `"96.7%"` | **`"97.7%"`** | **`+1.0 pp`** |
| **XLA `compute_efficiency_percent` (LB)** | `"32.68%"` | **`"19.45%"`** (`OI 88.7→28.7`) | `-13.2 pp` (`bs=8→4`) | `"60.24%"` (mixed) | **`"64.95%"`** (mixed) | **`+4.71 pp`** | `"61.85%"` | **`"66.56%"`** | **`+4.71 pp`** |
| **XLA `hbm_bw_utilization_percent` (LB)** | `"44.38%"` (`571.4 GiB/s`) | **`"64.07%"`** (`824.9 GiB/s`) | **`+19.69 pp`** | `"28.75%"` (`370.2 GiB/s`) | **`"40.09%"`** (`516.1 GiB/s`) | **`+11.34 pp`** | `"23.73%"` (`305.5 GiB/s`) | **`"34.62%"`** (`445.7 GiB/s`) | **`+10.89 pp`** |
| **`peak_hbm_gib` (`get_memory_profile`)** | `60.58 GiB` (`35.15` free) | **`70.29 GiB`** (`25.43` free) | **`+9.71 GiB`** | `60.72 GiB` (`35.00` free) | **`70.46 GiB`** (`25.26` free) | **`+9.74 GiB`** | `60.63 GiB` (`35.10` free) | **`70.37 GiB`** (`25.36` free) | **`+9.74 GiB`** |
| **CSA2+Indexer KV Pool (HLO ENTRY)** | `4,571` pages (`1.883 GiB`) | **`27,807` pages (`11.45 GiB`)** | **`6.08×` larger!** | `4,571` pages (`1.883 GiB`) | **`27,807` pages (`11.45 GiB`)** | **`6.08×` larger!** | `4,571` pages (`1.883 GiB`) | **`27,807` pages (`11.45 GiB`)** | **`6.08×` larger!** |
| **Live `PJRT_Client_Compile` events** | `0` | **`0`** | `0` | `1` (`28.31 ms`) | **`0`** | **Eliminated** | `0` | **`0`** | `0` |

*\*`decode_c256` is a **MIXED** trace in both INT8+Pallas+DSpark and Optimized Champion: 11 complete steady `DRAFT+VERIFY bs=32` cycles interrupted by two `~1.0 s` `EXTEND1K + EXTEND512` bursts (`1,958.7 ms` = `53.7%` of the 3.65 s trace). All per-cycle decode metrics isolate the 11 steady `bs=32` cycles via Events DB.*  
*\*\*In `prefill_32k` (`c=8` on `DP=16`), Chip 0 is an **IDLE DP rank** (`step[DECODE bs=0]`) executing dummy 1,024-token chunks in lockstep with the 8 active 32K prefill ranks, so active-rank indexer latency appears directly as excess barrier wait inside Chip 0's `distributed_all_gather` on the exact 8 indexer layers (`L02/L08/L14/L20/L24/L28/L32/L36`).*

### 1.2 Executive Answers to All Four Questions

1. **Is the `52.93 ms/chunk` post-SC-TopK `take_along_axis` gather bug (`sparsecore_topk.py:1467`) completely eliminated in `prefill_32k` and `target_verify`?**  
   - **YES — 100.0% ELIMINATED (`0.000 ms`) across every trace and phase.** Verified by four independent proofs (Section 4): (a) live active `EXTEND1K #2` (`toks=514 > 512`) inside `decode_c256` drops `sparsecore_topk.py:1467` from **`52.93 ms → 0.000 ms`** and cuts `EXTEND1K` wall time **`-53.09 ms/chunk`** (`651.40 → 598.31 ms`); (b) idle Chip-0 `prefill_32k` `distributed_all_gather` excess barrier wait on the exact 8 indexer layers drops **`-57.40 ms/chunk`** (`109.77 → 52.37 ms/chunk`, cutting total `AG` by `-60.34 ms` and steady chunk wall by **`-42.95 ms/chunk`**, with cold TTFT benchmarks independently dropping **`-54.5 / -49.9 / -49.5 ms/chunk`** on 32K/64K/128K `c=1`); (c) `target_verify` drops `sparsecore_topk.py:1467` from **`0.629 → 0.000 ms`** (`decode_c16`) and **`2.378 → 0.000 ms`** (`decode_c256`); and (d) HLO IR contains zero `sparsecore_topk.py:1467` ops.  
   - **Remaining sibling bug NOT fixed:** `models/deepseek_v41/kernels/index_candidates/selection.py:64` (`gather_fusion` using `GatherScatterIndicesBitpacked` on `s32[B, 2048] → s32[B, 512]` across the 4 sparse indexer layers `L24/L28/L32/L36`) remains untouched at **`12.15 ms/chunk`** in active `extend1k #2` (`12.07 ms` `gather_fusion` = `4 × 3.018 ms`, vs INT8+Pallas+DSpark's `12.09 ms`), **`2.306 ms/cycle`** in `decode_c256/verify` (vs `2.277 ms`), and **`0.306 ms/cycle`** in `decode_c16/verify` (halved from `0.575 ms` purely by `bs=8→4`).
2. **Step time, duty cycle, compute efficiency, HBM bandwidth, KV pool, and top ops:**  
   - **`decode_c16` (`bs=4`):** steady wall **`57.13 ms/cycle`** (`-16.9%` vs `68.77 ms`), `duty_cycle = "78.5%"`, `compute_efficiency = "19.45%"` (XLA cost-model LB, `OI = 28.72`), `hbm_bw_util = "64.07%"` (`824.9 GiB/s/core` LB, HBM-bound), `collective_time_ms = 11.274 ms`, `host_gap_ms = 9.883 ms` (`+1.95 ms` `barrier-cores`).  
   - **`decode_c256` (`bs=32` mixed):** steady decode wall **`149.07 ms/cycle`** (`-1.2%` vs `150.94 ms`), `duty_cycle = "92.2%"` (mixed), `compute_efficiency = "64.95%"` (LB, `+4.71 pp`), `hbm_bw_util = "40.09%"` (`516.1 GiB/s/core` LB, Compute-bound), `collective_time_ms = 55.783 ms`, `host_gap_ms = 13.776 ms` (`+0.96 ms` `barrier-cores`).  
   - **`prefill_32k` (`1K` chunk, Chip 0 idle):** steady wall **`692.31 ms/chunk`** (`-5.8%` vs `735.26 ms`, zero gloo stalls), `duty_cycle = "97.7%"`, `compute_efficiency = "66.56%"` (LB, `+4.71 pp`), `hbm_bw_util = "34.62%"` (`445.7 GiB/s/core` LB, Compute-bound), `collective_time_ms = 449.90 ms` steady (`328.19` AR + `121.71` AG), `host_gap_ms = 14.420 ms` (`+2.01 ms` `barrier-cores`).  
   - **Major win from `mem_fraction_static=0.64`:** Paged CSA2+Indexer KV cache expanded **`6.08×`**, from **`4,571` pages (`1.883 GiB`) → `27,807` pages (`11.45 GiB`)** (`peak_hbm_gib` `60.6 → 70.3–70.5 GiB`, still `25.3 GiB` free!), directly unlocking **`+38.7%` to `+40.6%`** throughput gains on 32K/64K prefix-cache benchmarks (`pc_isl32k_p30k4_hr100_c32`: `596.5 → 827.1 tok/s`; `pc_isl64k_p51k2_hr100_c16`: `176.1 → 247.6 tok/s`).
3. **Is batch over-padding eliminated in `decode_c16` and `decode_c256`?**  
   - **`decode_c16`:** **HALVED (`bs=8 → bs=4`).** Every cycle executes `step[DRAFT bs=4]` (`20` tok/rank = `320`/slice) + `step[VERIFY bs=4]` (`24` tok/rank = `384`/slice), slashing verify `-10.27 ms` (`53.34 → 43.07 ms`) and steady cycle `-11.64 ms` (`68.77 → 57.13 ms`). Because `tpu_compile_bs=[4,8,16,32,64]` starts at `4`, `c=16` (`1` req/rank) is still padded `4×` (while `c=64` = `4` reqs/rank hits `bs=4` with `0×` padding). Crucially, `bs=4` exposed a **new MoE permute regression**: `sc_ragged_gather_v2` pads `m=2,304` up to `bf16[4096, 5120]` and blocks TC for `2.27 ms` + `0.87 ms` `slice` (total permute/unpermute **`4.90 ms/cycle`**, **`2.07×` higher** than INT8+Pallas+DSpark `bs=8`'s `2.51 ms`!).  
   - **`decode_c256`:** **NOT ELIMINATED — STILL 2× OVER-PADDED AT `bs=32`!** Zero `bs=16` cycles appear in the trace; all 11 decode cycles run `step[DRAFT bs=32]` + `step[VERIFY bs=32]` (`192` verify tok/rank = `3,072` tok/slice), keeping steady cycle wall at `149.07 ms` (vs `150.94 ms` in INT8+Pallas+DSpark). *Inferred cause:* at `c=256 / 16 = 16.0` reqs/rank average, any transient 1-request DP load imbalance (`>=17` active reqs on even one rank, or mid-decode `EXTEND bs=1` arrivals visible on Chip 0) forces global DP bucket sync from `bs=16` up to `bs=32` (or `bs=16` verify selection rounds upward).
4. **Top Remaining Gaps:**  
   - **Low-concurrency decode (`decode_c16`):** #1 `host-critical-path` double host sync + `barrier-cores` (`11.83 ms` = **`20.7%`** wall), #2 local INT8 `gmm_v2` (`10.37 ms` = `18.2%`), #3 `bs=4` `sc_ragged_gather_v2` `4096`-row padding + replicated router (`7.20 ms` = `12.6%`), #4 EP `AR` skew (`5.72 ms` = `10.0%`), #5 EP ICI wire floor (`5.55 ms` = `9.7%`), and 4× redundant `256 MiB` `cos_sin_cache_hbm_ref` copies (`1.37 ms` = `2.4%`).  
   - **High-concurrency decode (`decode_c256`):** #1 EP ICI wire floor (`36.01 ms` = **`24.2%`**), #2 local `gmm_v2` (`20.60 ms` = `13.8%`), #3 EP `AR` skew (`19.77 ms` = `13.3%`), #4 double host sync (`14.73 ms` = `9.9%`), #5 replicated router + permute (`11.78 ms` = `7.9%`), #6 `csa2` 48 calls (`8.95 ms` = `6.0%`), #7 **`bs=16→32` over-padding + two `~1.0 s` interleaved `EXTEND` preemptions** (`53.7%` of mixed trace span), and #8 remaining `selection.py:64` TC gather (`2.31 ms` verify / `12.15 ms` active `extend1k`).  
   - **Long-context prefill (`prefill_32k`):** #1 EP `AR` straggler skew from idle DP ranks routing dummy tokens (`198.5–226.8 ms` = **`28.7%–32.8%`**), #2 40L vs 20L Causal Encoder + EP ICI wire floor (`169.52 ms` = `24.5%`; 20L skips L20–39 for ~2× speedup), #3 remaining 8-indexer-layer cost (`52.37 ms` = `7.6%`: `~40 ms` `fp8_*_mqa_logits` + `12.15 ms` `selection.py:64`), #4 replicated router + permute (`49.24 ms` = `7.1%`), #5 `csa2` (`44.38 ms` = `6.4%`).

---

## 2. What Ran, Device Coverage, Executed Shapes, KV Pool Expansion & Profiler Blind Spots

### 2.1 Sessions Read & Exact Captured Timeline

| Session | File Size | Stage-1 Read Time | Exact Captured Workload (`Events` DB `TPU:0` `XLA Modules` + `cpu:0` `sglang::schedul`) |
| :--- | ---: | ---: | :--- |
| `decode_c16` | 148 MiB | `33.34 s` | **15 complete steady-state `DRAFT bs=4 + VERIFY bs=4 + DRAFT_KV` cycles** (`0` `PJRT_Client_Compile` events). Cycle #1: draft `7.629 ms` + verify `46.748 ms`. **Steady `#2..#15` (`n=14`):** draft `3.604 ms` (mod `11963169236107736590`), gap `6.963 ms`, verify `43.072 ms` (mod `13431677502838405744`), gap `0.087 ms`, `draft_kv` `0.506 ms` (mod `1340502516736884325`), gap `2.920 ms` → **`57.128 ms` steady consecutive wall** (`56.09–58.57 ms`; all-14 consec = `57.767 ms`). |
| `decode_c256` | 401 MiB | `73.89 s` | **MIXED trace (`0` compiles):** **11 complete steady `DRAFT bs=32 + VERIFY bs=32 + ARGMAX + DRAFT_KV` cycles** (draft `7.581 ms` mod `17185060871756553211`, gap `10.122 ms`, verify `126.913 ms` mod `12772604054564080228`, verify argmax `as_strided` `0.347 ms` mod `1940239064976098249`, `draft_kv` `0.503 ms` mod `4736592489305908043`, consec `dkv→d` gap `3.654 ms` [`n=8`] → **`149.066 ms` consecutive wall** [`148.36–150.12 ms`]), **interrupted by TWO `~1.0 s` `EXTEND` bursts**: Burst #1 (`998.76 ms` device / `1,034.26 ms` interruption): `EXTEND1K #1` (`603.153 ms`, `step[EXTEND bs=1 toks=512]`, no local indexer) + `EXTEND512 #1` (`381.558 ms`); Burst #2 (`959.92 ms` device / `979.63 ms` interruption): `EXTEND1K #2` (`593.464 ms`, `step[EXTEND bs=1 toks=514]`, **active local indexer!**) + `EXTEND512 #2` (`350.698 ms`). |
| `prefill_32k` | 232 MiB | `40.63 s` | **16 `EXTEND1K` chunks + 16 `DRAFT_KV` writes** (mod `12543999549235474598` + `16729624475952994844`, `0` compiles, **`0` `gloo` outlier stalls**). Chip 0 is an **IDLE DP rank (`step[DECODE bs=0]`)** running dummy 1,024-token chunks in lockstep with the 8 active 32K prefill ranks. Chunk #1 = `650.511 ms`; **15 steady chunks `#2..#16`** = `677.086 ms` (`674.02–679.07 ms`) + `0.020 ms` + `0.909 ms` `draft_kv` + `14.420 ms` host gap (`13.42–15.45 ms`) = **`692.310 ms` steady consecutive wall** (`692.436 ms` sum). |

### 2.2 Device Coverage (Exact Non-Counter Op Occurrences)

All three captures contain a single host (`tpu-host0`) covering **Chip 0 only** (`1/16` of the `v5p-16` slice): both Megacore TensorCores (`/device:TPU:0`, `/device:TPU:1`) and all four SparseCores, plus `/host:CPU`. Zero hardware performance-counter rows (`VF_CHIP_*`, `*COUNTER*`) exist (`counter_rows = 0` verified across every plane via `q_device_coverage.json`).

| Trace | `/device:TPU:0` (`XLA Ops`) | `/device:TPU:1` (`XLA Ops`) | `/device:TPU:0 SC 0` (`SC Ops + TEC 0`) | `/device:TPU:0 SC 1` (`TEC 0`) | `/device:TPU:1 SC 0` (`TEC 0`) | `/device:TPU:1 SC 1` (`TEC 0`) | TC/SC Concurrency (`analyze_async_overlap`) | Slice Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `decode_c16` | 196,080 | 196,080 | 98,624 (4,440 + 94,184) | 93,974 | 93,533 | 94,227 | `99.65%` (`72.84 ms` SC busy) | **1 / 16 chips** (Chips 1–15 untraced) |
| `decode_c256` | 198,372 | 198,372 | 310,213 (4,828 + 305,385) | 301,187 | 305,717 | 308,557 | `99.77%` (`220.45 ms` SC busy) | **1 / 16 chips** (Chips 1–15 untraced) |
| `prefill_32k` | 216,935 | 216,935 | 503,436 (6,168 + 497,268) | 497,732 | 498,196 | 632,735 | `99.89%` (`389.54 ms` SC busy) | **1 / 16 chips** (Chip 0 idle `bs=0`; 8 active prefill chips untraced) |

> **Coverage Caveat:** Because Chips 1–15 are untraced, device-op rankings reflect Chip 0 alone. `distributed_all_reduce` durations include EP straggler wait for untraced remote chips, and in `prefill_32k` (where Chip 0 is idle `bs=0`), `distributed_all_gather` on the 8 indexer layers directly exposes the active ranks' indexer + post-TopK gather barrier latency.

### 2.3 Executed Module Shapes & `6.08×` KV Cache Pool Expansion (Verified from Exported HLO)

| Module / Phase | Executed Bucket | Tokens / Rank | Tokens / Slice (`EP16`) | `all-gather` / `all-reduce` Shape | `gmm_v2` Shape (`g, m`) | `csa2` Calls & Shape | Output Logits / Shape |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `decode_c16` **Draft** (`11963169236107736590`) | **`DRAFT bs=4`** (`k=5`) | **`20`** (`4×5`) | **`320`** | `3× bf16[16,20,5120]` / `bf16[320,5120]` | **`g=8, m=960`** | `3× bf16[20,64,512]` | `bf16[20,5120]` + `s64[4,5]` |
| `decode_c16` **Verify** (`13431677502838405744`) | **`VERIFY bs=4`** (`k+1=6`) | **`24`** (`4×6`) | **`384`** | `40× bf16[384,5120]` | **`g=24, m=2,304`** | `40×` single `bf16[24,64,512]` | `f32[24,129280]` |
| `decode_c256` **Draft** (`17185060871756553211`) | `DRAFT bs=32` (`k=5`) | `160` (`32×5`) | `2,560` | `3× bf16[2560,5120]` | `g=8, m=7,680` | `3× bf16[160,64,512]` | `bf16[160,5120]` + `s64[32,5]` |
| `decode_c256` **Verify** (`12772604054564080228`) | `VERIFY bs=32` (`k+1=6`) | `192` (`32×6`) | `3,072` | `40× bf16[3072,5120]` | `g=24, m=18,432` | **`48×`** (`32` single + `16` tuple) `bf16[192,64,512]` | `f32[192,129280]` |
| `decode_c256` **EXTEND512** (`8271359093187044275`) | `EXTEND 512` | `512` | `8,192` | `40× bf16[8192,5120]` | `g=24, m=49,152` | `40×` single `bf16[512,64,512]` | `f32[64,129280]` |
| `prefill_32k` & `c256` **EXTEND1K** (`12543999549235474598`) | `EXTEND 1024` | `1,024` | `16,384` | `40× bf16[16384,5120]` | `g=24, m=98,304` | **`96×`** (`32` single + `64` tuple) `bf16[1024,64,512]` | `f32[64,129280]` |

**Paged KV / Indexer / SWA Cache Footprint (HLO `entry_computation_layout` Verification):**
- **Main CSA2 + Indexer Paged Pool (`12` tensors):** `3× s32[27807, 40, 128]` + `3× s32[27807, 128, 128]` + `1× s32[27807, 72, 128]` + `1× s32[27807, 256, 128]` + `4× f32[27807, 8, 128]` = **`27,807` pages (`11.45 GiB/chip`)** — a **`6.08×` expansion over INT8+Pallas+DSpark's `4,571` pages (`1.883 GiB`)** and **`1.90×` larger than Pallas+SC (k=1)'s `14,598` pages (`6.01 GiB`)**!
- **Main SWA Paged Pool (`40` tensors):** `40× bf16[104, 256, 512]` = `1.016 GiB/chip` (`26,624` SWA slots, unchanged from INT8+Pallas+DSpark).
- **Draft SWA Paged Pool (`3` tensors):** `3× bf16[67, 256, 512]` = `0.050 GiB/chip` (`17,152` draft SWA slots, unchanged from INT8+Pallas+DSpark).
- **HBM Headroom Remaining (`get_memory_profile`):** `peak_memory_usage_gib` increased from `60.58–60.72 GiB` (`63.3%` util) in INT8+Pallas+DSpark to **`70.29–70.46 GiB`** (`73.4%–73.6%` util, `15.5%–16.0%` fragmentation, `7.23 GiB` stack + `63.06–63.23 GiB` heap), leaving **`25.26–25.43 GiB` free** out of `95.73 GiB`.

### 2.4 What XProf Could Not See (Profiler Blind Spots & Cost-Model Caveats)

1. **MXU Hardware Performance Counters Absent (`mxu_utilization_percent: null`):** Both `get_kpi_metrics` and `get_overview` return `mxu_utilization_status.status = "unavailable"` (`get_kernel_utilization` returned `devices: []`). Measured MXU utilization is **unknown (not measured)** — never read `null` as `0%`, and never treat XLA's `compute_efficiency_percent` as MXU utilization.
2. **LLO Debug Info Absent (`get_llo_analysis`: `status: "UNAVAILABLE"`, `reason: "LLO_DATA_ABSENT"`):** All Pallas custom calls (`gmm_v2`, `csa2`, `hc_split_sinkhorn_pallas`, `sc_topk_direct_*`, `block_topk`, `fp8_*_mqa_logits*`, `rope`, `write_swa_owned_pages`, `sc_ragged_gather*`) appear as opaque timing blocks. Re-capture with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` exported strictly before `import jax` (only that flag) if static LLO bundle/register inspection is needed.
3. **Opaque Custom Calls Make Cost-Model Roofline Metrics Lower Bounds (`flops_provenance: "mixed"`, `derived_flops_fraction: 0.0`):** `has_opaque_custom_calls: true` across all three traces, with opaque zero-FLOP/zero-byte custom calls comprising **`21.61%`** (`decode_c16`), **`15.81%`** (`decode_c256`), and **`10.90%`** (`prefill_32k`) of device self time.
4. **No XProf Step Markers (`step_time_ms = "0.00"` in `get_kpi_metrics`, `NO_DATA` in `get_step_trace`):** All per-cycle and per-chunk wall times, collective sums, and host gaps are measured directly from `Events` DB (`TPU:0` `XLA Modules`, `XLA Ops`, and `XLA TraceMe` `barrier-cores`).

---

## 3. Requested KPI Fields & Roofline / HBM Memory Profile

| Requested Field | `decode_c16` (`INT8+Pallas+DSpark` → **Optimized Champion**) | `decode_c256` (`INT8+Pallas+DSpark` → **Optimized Champion**) | `prefill_32k` (`INT8+Pallas+DSpark` → **Optimized Champion**) | Source Tool | Formula / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `step_time_ms` | `68.77` → **`57.13 ms`** steady (`57.77` all-14) | `150.94` → **`149.07 ms`** steady `bs=32` | `735.26` → **`692.31 ms`** steady 1K | `query_events_db` | `AVG(next_cycle_start - cycle_start)` on `TPU:0` `XLA Modules`; `get_kpi_metrics` = `"0.00"` (no step markers) |
| `duty_cycle` | `"82.7%"` → **`"78.5%"`** | `"88.3%"` → **`"92.2%"`** (mixed) | `"96.7%"` → **`"97.7%"`** | `get_kpi_metrics` | Verbatim `duty_cycle_percent` |
| `compute_efficiency` | `"32.68%"` → **`"19.45%"`** | `"60.24%"` → **`"64.95%"`** (mixed) | `"61.85%"` → **`"66.56%"`** | `get_kpi_metrics` | Verbatim XLA cost-model FLOP rate LB (`flops_provenance="mixed"`, NOT MXU) |
| `hbm_bandwidth_util` | `"44.38%"` → **`"64.07%"`** (`824.9 GiB/s`) | `"28.75%"` → **`"40.09%"`** (`516.1 GiB/s`) | `"23.73%"` → **`"34.62%"`** (`445.7 GiB/s`) | `get_roofline_model` | Verbatim `program.hbm_bw_utilization_percent` (LB vs `1,287.45 GiB/s/core` peak) |
| `collective_time_ms` | `16.589` → **`11.274 ms/cycle`** | `56.057` → **`55.783 ms/cycle`** (`bs=32`) | `488.494` → **`449.899 ms/chunk`** steady | `query_events_db` | `SUM(self_time_ns)/1e6 / n` over `AR + AG` on `TPU:0` `XLA Ops` |
| `host_gap_ms` | `10.279` → **`9.883 ms/cycle`** steady | `13.858` → **`13.776 ms/cycle`** steady | `15.111` → **`14.420 ms/chunk`** steady | `query_events_db` | Sum of steady `draft→verify` + `draft_kv→next` TPU idle gaps (excl. `barrier-cores`) |
| `top_ops` | Top 25 ops (`1,367.15 ms` total 2-core self) | Top 25 ops (`6,729.29 ms` total 2-core self) | Top 25 ops (`21,569.82 ms` total 2-core self) | `get_hlo_stats` | Full Top 25 + custom-call provenance, fusion & shapes in Section 8 |

**Roofline Context (`get_roofline_model`, TPU v5 `megacore=1.0`, `peak_flop_rate=236,700 GFLOP/s/core`, `peak_hbm_bw=1,287.45 GiB/s/core`, `hbm_ridge=171.225 FLOP/B`):**
- `decode_c16`: `bound_by = "HBM"`, `OI = 28.72 FLOP/B` (`bottleneck_OI = 51.97 < 171.23`), `hbm_bw = 824.93 GiB/s/core` (`64.07%`), `measured_flop_rate = 46,029 GFLOP/s/core` (`19.45%`). Dropping `bs=8 → bs=4` halved per-step tokens (`768 → 384`/slice), moving deeper into the HBM-bound regime and lifting cost-model HBM BW util from `44.38% → 64.07%`.
- `decode_c256` (mixed): `bound_by = "Compute"`, `OI = 160.99 FLOP/B`, `hbm_bw = 516.08 GiB/s/core` (`40.09%`), `measured_flop_rate = 153,747 GFLOP/s/core` (`64.95%`, `+4.71 pp` vs INT8+Pallas+DSpark after removing zero-FLOP `take_along_axis` gathers).
- `prefill_32k`: `bound_by = "Compute"`, `OI = 196.04 FLOP/B`, `hbm_bw = 445.71 GiB/s/core` (`34.62%`), `measured_flop_rate = 157,543 GFLOP/s/core` (`66.56%`, `+4.71 pp` vs INT8+Pallas+DSpark).

---

## 4. Deep Dive 1 — Four-Way Proof That `ZEROGATHER=1` Completely Eliminated the `52.93 ms/chunk` `sparsecore_topk.py:1467` Bug (And Remaining `12.15 ms/chunk` `selection.py:64` Sibling Bug)

### 4.1 Direct Active-Rank Proof (`decode_c256` `EXTEND1K #2`, `toks=514 > 512`, Same Module `12543999549235474598` as `prefill_32k`)

In `decode_c256`, Chip 0 executed two `EXTEND1K` chunks: Chunk #1 (`603.153 ms`, `step[EXTEND bs=1 toks=512]`, within the 512-token SWA window so Chip 0 ran 0 local indexer ops and waited `+21.95 ms` inside `AG` for active remote ranks) and **Chunk #2 (`593.464 ms`, `step[EXTEND bs=1 toks=514]`, exceeding SWA so Chip 0 ran the FULL active indexer locally)**:

| Indexer Component (`EXTEND1K` Active Rank on `TPU:0`) | INT8+Pallas+DSpark (`decode_c256/ext1k`) | **Optimized Champion (`decode_c256/ext1k #2`)** | Delta |
| :--- | ---: | ---: | ---: |
| **`sparsecore_topk.py:1467` (`take_along_axis` `gather_fusion`)** | **`52.93 ms`** (`4 × 13.12 ms`) | **`0.000 ms`** (`0` ops!) | **`-52.93 ms` (-100.0% ELIMINATED!)** |
| **`index_candidates/selection.py:64` (`gather_fusion`, 4 calls)** | **`12.09 ms`** (`4 × 3.02 ms`) | **`12.152 ms`** (`12.071 ms` `gather_fusion` = `4 × 3.018 ms` + `0.081 ms` helpers) | **`+0.06 ms` (UNFIXED!)** |
| `fp8_paged_mqa_logits_dense` + `fp8_gathered_mqa_logits` (`toks=514`) | `7.72 ms` | `6.197 ms` (`3.739` dense + `4 × 0.615` sparse) | `-1.52 ms` |
| `sc_topk_direct_b1024_n16384_k512_p1` + `block_topk` (exposed TC) | `0.14 ms` | `0.210 ms` (`4 × 0.021` SC Top-K + `block_topk`) | `+0.07 ms` |
| **Total `EXTEND1K` Module Wall Time (`decode_c256` 2-chunk avg)** | **`651.40 ms`** (`656.24 / 646.55 ms`) | **`598.31 ms`** (`603.15 / 593.46 ms`) | **`-53.09 ms/chunk` (`-8.2%`)!** |

### 4.2 Direct 8-Indexer-Layer Barrier Proof on `prefill_32k` (`Chip 0 idle bs=0`, Chunk #5)

Because Chip 0 is an idle `bs=0` rank in `prefill_32k`, it reaches `distributed_all_gather` immediately on every layer and waits at the barrier while the 8 active 32K prefill ranks finish their local indexer work. Comparing Chip 0's `distributed_all_gather` duration layer-by-layer between INT8+Pallas+DSpark and Optimized Champion provides a **microsecond-accurate remote thermometer of the 8 active 32K prefill ranks**:

| Indexer Layer | INT8+Pallas+DSpark `AG` (`ms`) | INT8+Pallas+DSpark Excess over `1.83 ms` Floor | **Optimized Champion `AG` (`ms`)** | **Optimized Champion Excess over `1.70 ms` Floor** | **Measured Savings on Active 32K Ranks** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `L02` (dense/sparse idx) | `18.26 ms` | `+16.43 ms` | **`10.19 ms`** | **`+8.49 ms`** | **`-8.07 ms`** |
| `L08` (dense/sparse idx) | `18.21 ms` | `+16.38 ms` | **`10.19 ms`** | **`+8.48 ms`** | **`-8.02 ms`** |
| `L14` (dense/sparse idx) | `17.34 ms` | `+15.51 ms` | **`10.23 ms`** | **`+8.53 ms`** | **`-7.11 ms`** |
| `L20` (dense indexer) | `9.44 ms` | `+7.61 ms` | **`8.97 ms`** | **`+7.27 ms`** | `-0.47 ms` |
| `L24` (sparse indexer) | `14.66 ms` | `+12.83 ms` | **`7.06 ms`** | **`+5.36 ms`** | **`-7.60 ms`** |
| `L28` (sparse indexer) | `15.86 ms` | `+14.03 ms` | **`6.47 ms`** | **`+4.76 ms`** | **`-9.39 ms`** |
| `L32` (sparse indexer) | `15.03 ms` | `+13.20 ms` | **`6.43 ms`** | **`+4.73 ms`** | **`-8.60 ms`** |
| `L36` (sparse indexer) | `15.57 ms` | `+13.74 ms` | **`6.46 ms`** | **`+4.75 ms`** | **`-9.11 ms`** |
| **All 32 non-indexer layers** | `1.83 ms/L` (`58.4 ms`) | `~0 ms` | **`1.70 ms/L` (`54.5 ms`)** | `~0 ms` | `-3.9 ms` wire floor |
| **TOTAL 40L `AG` (Chunk #5)** | **`183.82 ms`** | **`109.77 ms` excess** | **`120.92 ms`** | **`52.37 ms` excess** | **`-57.40 ms` excess (`-62.9 ms` total AG)!** |

Look at the exact reconciliation: the remaining `52.37 ms` of excess 8-layer indexer wait on the active 32K prefill ranks equals `~40.1 ms` (`fp8_*_mqa_logits` at 32K context) + **`12.15 ms` (the remaining unfixed `selection.py:64` TC `gather_fusion`)** = `~52.3 ms`! Meanwhile, end-to-end cold TTFT benchmarks independently confirm **`-49.5 to -54.5 ms/chunk`**: `isl32k_c1` dropped `24,638 → 22,894 ms` (`-1,744 ms` = **`-54.5 ms/chunk`**), `isl64k_c1` dropped `49,544 → 46,350 ms` (`-3,194 ms` = **`-49.9 ms/chunk`**), and `isl128k_c1` dropped `100,735 → 94,400 ms` (`-6,335 ms` = **`-49.5 ms/chunk`**).

### 4.3 Direct `target_verify` Proof & HLO IR Proof

- **`decode_c16` `target_verify` (`bs=4`):** `sparsecore_topk.py:1467` = **`0.000 ms`** (was `0.629 ms` in INT8+Pallas+DSpark); `sc_topk_direct_b24_n16384_k512_p1` exposed TC = `0.029 ms`; `selection.py:64` = **`0.306 ms/cycle`** (`0.286 ms` `gather_fusion`).
- **`decode_c256` `target_verify` (`bs=32`):** `sparsecore_topk.py:1467` = **`0.000 ms`** (was `2.378 ms` in INT8+Pallas+DSpark — matching the `-1.78 ms` total verify speedup from `128.69 → 126.91 ms`!); `sc_topk_direct_b192_n16384_k512_p1` exposed TC = `0.042 ms`; `selection.py:64` = **`2.306 ms/cycle`** (`2.267 ms` `gather_fusion`, unchanged vs INT8+Pallas+DSpark's `2.277 ms`).
- **HLO IR Proof (`hlo_extend1k.txt` L40579–40599, `hlo_verify_bs32.txt`, `hlo_verify_bs4.txt`):** `sc_topk_direct_b1024_n16384_k512_p1.call-done` (`s32[524288]{0:T(1024)}`) feeds directly into `compare_and_fusion` and `maximum_shift-right-logical_fusion` with **zero** `take_along_axis` gather on the `16,384`-wide score matrix (`sparsecore_topk.py:1467` has 0 lines in every exported HLO). Immediately downstream, however, `selection.py:64` executes `gather_fusion` (`fused_computation`..`fused_computation.3`) using `custom_call_target="GatherScatterIndicesBitpacked"` to perform a 2D scalar `gather` on `param_0: s32[1024, 2048] → s32[1024, 512]` (`3.018 ms × 4 = 12.071 ms/chunk` in `extend1k`; `2.267 ms/cycle` in `bs=32` verify). Offloading `selection.py:64` to SparseCore will capture the final `~12 ms/chunk` prefill and `~2.2 ms/cycle` `c=256` decode win.

---

## 5. Deep Dive 2 — Batch Over-Padding Status & 100%-Reconciled Component Breakdown (INT8+Pallas+DSpark vs. Optimized Champion)

### 5.1 Batch Over-Padding Verification (`tpu_compile_bs=[4,8,16,32,64]`)

| Trace & Concurrency | Expected Avg Reqs/Rank (`DP=16`) | INT8+Pallas+DSpark Executed Bucket | **Optimized Champion Executed Bucket** | Padding Status | Measured Cycle / Step Impact |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `decode_c16` (`c=16`) | `1.0` | `bs=8` (`40/48` tok/rank, 8× pad) | **`bs=4`** (`20/24` tok/rank, **4× pad**) | **HALVED (`bs=8→4`)**; still 4× padded at `c=16`, **0× padded at `c=64`** | Steady cycle **`68.77 → 57.13 ms` (`-16.9%`)**; verify `53.34 → 43.07 ms` (`-19.3%`); benchmark `isl512_c16` `tpot_p50` `14.8 → 12.0 ms`, `isl512_c64` `out` `1,705 → 1,868 tok/s` (`rep2: 2,282`). |
| `decode_c256` (`c=256`) | `16.0` | `bs=32` (`160/192` tok/rank, 2× pad) | **`bs=32`** (`160/192` tok/rank, **STILL 2× pad; `0` `bs=16` cycles!**) | **NOT ELIMINATED** | Steady cycle `150.94 → 149.07 ms` (`-1.2%`, purely from `ZEROGATHER` `-2.38 ms`); benchmark `isl512_c256` `itl_p50` stays `109.1 → 113.0 ms` (`rep2/3: 107.5 ms`). |

**Why `decode_c256` still ran `bs=32` (*inferred* from trace evidence):** Under `DP=16`, `c=256` sits right on the `16.0` reqs/rank bucket boundary. The `decode_c256` host trace (`q_host_markers.json`) directly shows mid-decode request arrivals (`step[EXTEND bs=1 toks=512]` and `step[EXTEND bs=1 toks=514]`) triggering `~1.0 s` prefill interruptions. Any 1-request transient load imbalance across the 16 DP ranks (`max_rank_bs >= 17`) forces global DP bucket synchronization (`gloo:all_gather`) to round `17` up to the next compiled bucket in `[4,8,16,32,64]` → **`bs=32`** (doubling slice verify tokens from `1,536 → 3,072` and pushing verify past the v5p compute ridge). Compiling intermediate buckets (`bs=20, 24`, plus `bs=1, 2` for `c=1/16`) and auditing `bs=16` verify selection eligibility is the clearest fix.

**New `bs=4` Regression Caught by XProf (`sc_ragged_gather_v2` `4,096`-Row Padding):** In `decode_c16`, shrinking `bs=8 → bs=4` cut `gmm_v2` (`11.46 → 10.24 ms`), `AG` (`3.80 → 2.10 ms`), `AR` (`11.66 → 8.53 ms`), and `csa2` (`2.45 → 1.81 ms`), **but `MoE permute / unpermute` DOUBLED from `2.51 ms` (INT8+Pallas+DSpark `bs=8`) to `4.90 ms/cycle` (`8.6%` of wall)!** Exported HLO (`hlo_verify_bs4.txt`) reveals why: `sc_ragged_gather_v2` pads `m = 2,304` (`384 × 6`) up to **`bf16[4096, 5120]`**, blocking TC for `2.269 ms` (`55–59 µs/layer` across 40 layers) followed by `0.865 ms` of `slice` (`ragged_gather_v2.py:267`) to cut `[4096, 5120]` back to `[2304, 5120]`, plus `sort`/`reduce` (`1.77 ms`). Right-sizing the `sc_ragged_gather_v2` output buffer for `m=2,304` can reclaim **`~2.5–3.0 ms/cycle`** at `bs=4`.

### 5.2 Complete 100%-Reconciled Component Breakdown (`TPU:0` `XLA Ops`, INT8+Pallas+DSpark vs. Optimized Champion)

| Component (`ms` per cycle or chunk on `TPU:0`) | `decode_c16` INT8+Pallas+DSpark (`bs=8`) | `decode_c16` **Optimized Champion** (`Verify` / `Draft+KV` / **Total `%`**) | `decode_c256` INT8+Pallas+DSpark (`bs=32`) | `decode_c256` **Optimized Champion** (`Verify` / `Draft+Arg+KV` / **Total `%`**) | `decode_c256` Optimized Champion `EXT1K #2 (act) / EXT512` | `prefill_32k` INT8+Pallas+DSpark (idle) | `prefill_32k` **Optimized Champion** (`all-16` / **steady `%`**) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Collectives: distributed_all_reduce | 12.546 | 8.53 / 0.48 / **9.013 (15.8%)** | 40.851 | 38.77 / 2.28 / **41.050 (27.5%)** | 253.63 / 174.69 | 306.476 | **327.617 (47.3%)** |
| Collectives: distributed_all_gather | 4.043 | 2.10 / 0.16 / **2.262 (4.0%)** | 15.206 | 13.88 / 0.86 / **14.733 (9.9%)** | 71.18 / 45.16 | 182.018 | **121.684 (17.6%)** |
| MoE gmm_v2 gate_up | 7.960 | 7.04 / 0.09 / **7.123 (12.5%)** | 13.808 | 14.11 / 0.20 / **14.305 (9.6%)** | 35.55 / 11.36 | 23.806 | **21.899 (3.2%)** |
| MoE gmm_v2 down | 3.604 | 3.20 / 0.05 / **3.248 (5.7%)** | 6.090 | 6.20 / 0.10 / **6.300 (4.2%)** | 15.39 / 5.02 | 10.351 | **9.539 (1.4%)** |
| MoE permute / unpermute | 3.070 | 4.90 / 0.30 / **5.199 (9.1%)** | 1.691 | 2.90 / 0.35 / **3.248 (2.2%)** | 7.75 / 6.74 | 5.576 | **7.231 (1.0%)** |
| MoE router top-k | 1.416 | 0.75 / 0.06 / **0.808 (1.4%)** | 4.224 | 3.51 / 0.19 / **3.703 (2.5%)** | 17.98 / 9.13 | 19.592 | **17.918 (2.6%)** |
| MoE router gather | 1.728 | 1.19 / 0.00 / **1.189 (2.1%)** | 4.822 | 4.83 / 0.00 / **4.830 (3.2%)** | 24.17 / 12.22 | 24.231 | **24.089 (3.5%)** |
| Dense INT8 matmul (fp8_linear:47) | 1.777 | 1.19 / 0.11 / **1.299 (2.3%)** | 5.810 | 5.39 / 0.37 / **5.759 (3.9%)** | 22.82 / 11.42 | 23.007 | **22.893 (3.3%)** |
| Dense INT8 dynamic quant (fp8_linear) | 0.978 | 0.63 / 0.06 / **0.689 (1.2%)** | 1.691 | 1.56 / 0.13 / **1.688 (1.1%)** | 10.62 / 8.47 | 10.613 | **10.556 (1.5%)** |
| mHC Sinkhorn-20 (kernel+wrap) | 0.562 | 0.47 / 0.07 / **0.537 (0.9%)** | 0.528 | 0.48 / 0.03 / **0.514 (0.3%)** | 0.48 / 0.55 | 0.465 | **0.470 (0.1%)** |
| mHC 4x residual + hc_fence | 2.098 | 1.05 / 0.10 / **1.153 (2.0%)** | 5.707 | 5.30 / 0.31 / **5.611 (3.8%)** | 22.79 / 10.64 | 22.145 | **21.617 (3.1%)** |
| CSA2 core attention Pallas | 2.510 | 1.81 / 0.03 / **1.845 (3.2%)** | 9.005 | 8.77 / 0.18 / **8.952 (6.0%)** | 44.55 / 23.05 | 44.477 | **44.345 (6.4%)** |
| Indexer SC Top-K exposed TC | 0.045 | 0.05 / 0.00 / **0.048 (0.1%)** | 0.037 | 0.08 / 0.00 / **0.078 (0.1%)** | 0.21 / 0.00 | 0.000 | **0.000 (0.0%)** |
| Indexer post-TopK gather (sparsecore_topk:1467) | 0.629 | 0.00 / 0.00 / **0.000 (0.0%)** | 2.378 | 0.00 / 0.00 / **0.000 (0.0%)** | 0.00 / 0.00 | 0.000 | **0.000 (0.0%)** |
| Indexer post-TopK gather (selection.py:64) | 0.575 | 0.31 / 0.00 / **0.306 (0.5%)** | 2.277 | 2.31 / 0.00 / **2.306 (1.5%)** | 12.15 / 0.00 | 0.000 | **0.000 (0.0%)** |
| Indexer Pallas logits (fp8_*_mqa_logits) | 0.293 | 0.24 / 0.00 / **0.235 (0.4%)** | 1.463 | 1.33 / 0.00 / **1.332 (0.9%)** | 6.20 / 0.00 | 0.000 | **0.000 (0.0%)** |
| Indexer misc | 0.245 | 0.19 / 0.00 / **0.187 (0.3%)** | 0.317 | 0.21 / 0.00 / **0.211 (0.1%)** | 0.75 / 0.43 | 0.545 | **0.698 (0.1%)** |
| KV cache & SWA ops | 1.102 | 0.72 / 0.13 / **0.854 (1.5%)** | 3.520 | 3.49 / 0.11 / **3.600 (2.4%)** | 6.84 / 8.33 | 7.217 | **6.900 (1.0%)** |
| RoPE Pallas kernel | 0.316 | 0.22 / 0.02 / **0.233 (0.4%)** | 0.460 | 0.44 / 0.03 / **0.472 (0.3%)** | 3.32 / 1.91 | 1.319 | **1.320 (0.2%)** |
| Redundant 256MiB copy.cos_sin_cache_hbm_ref | 1.380 | 0.69 / 0.68 / **1.372 (2.4%)** | 1.381 | 0.69 / 0.68 / **1.369 (0.9%)** | 0.69 / 0.71 | 1.037 | **0.986 (0.1%)** |
| LM Head & DSpark draft LM head | 1.072 | 0.54 / 0.53 / **1.068 (1.9%)** | 1.376 | 0.68 / 0.69 / **1.376 (0.9%)** | 0.54 / 0.54 | 0.543 | **0.541 (0.1%)** |
| DSpark spec misc | 0.366 | 0.00 / 0.34 / **0.338 (0.6%)** | 0.632 | 0.00 / 0.63 / **0.632 (0.4%)** | 0.00 / 0.00 | 0.002 | **0.002 (0.0%)** |
| wo_a grouped matmul (functional:372) | 1.706 | 1.51 / 0.12 / **1.629 (2.9%)** | 2.956 | 2.80 / 0.17 / **2.972 (2.0%)** | 12.12 / 6.08 | 12.103 | **12.053 (1.7%)** |
| Backbone misc | 2.998 | 2.70 / 0.13 / **2.824 (4.9%)** | 3.909 | 4.94 / 0.54 / **5.472 (3.7%)** | 15.56 / 8.63 | 12.966 | **15.229 (2.2%)** |
| Async copy-done + layout copies | 3.580 | 1.71 / 0.12 / **1.837 (3.2%)** | 5.454 | 3.02 / 0.12 / **3.146 (2.1%)** | 6.28 / 4.26 | 10.453 | **6.310 (0.9%)** |
| **Sum of `XLA Ops` Self-Time (`TPU:0`, all-calls avg)** | **56.599** | **41.73 / 3.57 / 45.296 (79.3%)** | **135.593** | **125.68 / 7.98 / 133.657 (89.7%)** | **594.38 / 349.33** | **718.943** | **673.897 (97.3%)** |
| Intra-module bubble (`barrier-cores` + dispatch) | 1.745 | **1.951** `barrier-cores` (`2.40` total bubble) | 1.433 | **0.955** `barrier-cores` (`1.69` total bubble) | 3.35 / 16.26 | 1.186 | **2.006** `barrier-cores` (`2.44` bubble) |
| **Major Modules Wall Time (all-calls / steady)** | **58.344** | **47.70 all-15 / 47.18 steady (82.6%)** | **137.026** | **135.344 (90.8%)** | **593.46 / 366.13** | **720.129** | **676.33 all-16 / 678.00 steady (97.9%)** |
| Host Sync Gap #1 (`draft → verify`) | 7.331 | **6.963 steady (`7.045` all-15; 12.2%)** | 10.398 | **10.122 (6.8%)** | — | — | — |
| Host Sync Gap #2 (`draft_kv → next`) | 2.948 | **2.920 (5.1%)** (+`0.087` `v→dkv`) | 3.460 | **3.654 consec (2.5%)** | — | 15.111 | **14.420 steady (2.1%)** (+`0.020` `e→dkv`) |
| **Total Measured Steady Consecutive Wall Time** | **68.769 ms** | **57.128 ms (`57.77` all-14)** | **150.938 ms** | **149.066 ms (`149.14` sum)** | — | **735.260 ms** | **692.310 ms (`692.44` sum)** |

**Component Highlights (Measured):**
- **mHC Sinkhorn-20 (`hc_split_sinkhorn_pallas`):** Rock-solid **`0.201 ms`** kernel (`0.466 ms` w/ wrap) in `decode_c16` verify (`+0.016 ms` kernel / `0.071 ms` w/ wrap in draft), **`0.194 ms`** (`0.482 ms` w/ wrap) in `decode_c256` verify, and **`0.181 ms`** (`0.470 ms` w/ wrap) in `prefill_32k` — completely solved; non-Sinkhorn FP32 mHC residual mixing + `hc_fence` takes `1.15 / 5.61 / 21.62 ms`.
- **4× Redundant `256 MiB` `copy.cos_sin_cache_hbm_ref` Copies:** Still untouched across all 3 traces (`2×` verify `0.689 ms` + `1×` draft `0.341 ms` + `1×` `draft_kv` `0.342 ms` = **`1.372 ms/cycle`** = `67.6%` of `draft_kv` alone!).
- **Double Host Sync Gap Becomes #1 Bottleneck at Low Concurrency:** In `decode_c16`, cutting `bs=8→4` removed `10.9 ms` of device time while `draft→verify` (`6.96 ms`) + `draft_kv→draft` (`2.92 ms`) + `barrier-cores` (`1.95 ms`) stayed at **`11.83 ms/cycle` (`20.7%` of steady wall)** — overtaking both `gmm_v2` (`18.2%`) and collectives (`19.7%` total).
- **EP Collective Pairing (`AR` wire floor vs straggler wait, representative Step #5):**
  - `decode_c16` (`bs=4`, `384` tok/slice): `AG = 2.13 ms` (`50.5 µs` floor), `AR = 9.00 ms` (`78.5 µs` min at L01 [`gmm=415.6 µs`] → `3.14 ms` wire floor + **`5.85 ms` remote EP skew**, max `337.2 µs` at L20 [`gmm=101.9 µs`]).
  - `decode_c256` (`bs=32`, `3,072` tok/slice): `AG = 13.92 ms` (`337.0 µs` floor), `AR = 39.04 ms` (`505.6 µs` min at L11 [`gmm=811.2 µs`] → `20.23 ms` wire floor + **`18.81 ms` remote EP skew**, max `1,588.1 µs` at L35 [`gmm=246.7 µs`]).
  - `prefill_32k` (`1K`, `16,384` tok/slice, Chip 0 idle): `AG = 120.92 ms` (`1,703.5 µs` floor = `68.14 ms` + **`52.37 ms` 8-indexer-layer barrier**), `AR = 328.40 ms` (`3,242.1 µs` min at L05 [`gmm=3,355 µs`] on Chip 0 vs `2,534.6 µs` active-rank wire floor in `decode_c256/extend1k` = **`198.7–226.8 ms` EP straggler wait**, max `14,302.8 µs` at L02!).

---

## 6. End-to-End Serving Benchmark Correlation (INT8+Pallas+DSpark vs. Optimized Champion)

Every shift in the measured serving suites (`results/v5p-16/sglang-torchtpu/optimized-champion/`) maps directly onto the three XProf mechanisms measured above (**`ZEROGATHER` `-53 ms/chunk` prefill**, **`bs=8→4` `-11.6 ms/cycle` low-batch decode**, **`6.08×` KV pool expansion**), while confirming the exact remaining blind spots (**`bs=16→32` at `c=256`** and **interleaved prefill preemption**):

| Scenario | INT8+Pallas+DSpark `out tok/s` | **Optimized Champion `out tok/s` (`rep2/3`)** | Ratio | INT8+Pallas+DSpark → **Optimized Champion `tpot_p50`** | INT8+Pallas+DSpark → **Optimized Champion `itl_p50`** | INT8+Pallas+DSpark → **Optimized Champion `ttft_p50`** | XProf Mechanism |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :--- |
| `isl512_osl256_c1` | `55.9` | **`58.8`** (`68.3 / 65.7`) | `1.05×` (`1.22×` rep2) | `13.3 → 12.1 ms` | `64.5 → 52.5 ms` | `1,024 → 961 ms` | `bs=4` cuts cycle `-12 ms` (`itl50` matches `~52 ms`) |
| `isl512_osl256_c16` | `723.1` | `697.9` | `0.97×` | **`14.8 → 12.0 ms`** | **`67.4 → 56.5 ms`** | **`1,422 → 1,241 ms`** | Matches `57.1 ms` `decode_c16` cycle (`-19%` TPOT!) |
| `isl512_osl256_c64` | `1,705.4` | **`1,867.7`** (`2,282 / 2,110`) | **`1.10×`** (`1.34×` rep2) | **`23.7 → 19.5 ms`** | **`70.9 → 58.1 ms`** | `1,713 → 1,698 ms` | `c=64` (`4` reqs/rank) hits `bs=4` with **0× padding**! |
| `isl512_osl256_c256` | `3,324.8` | `3,279.3` (`3,567 / 3,585`) | `0.99×` (`1.08×` rep3) | `55.2 → 56.1 ms` (`49.3`) | `109.1 → 113.0 ms` (`107.5`) | `2,466 → 2,279 ms` | **`bs=16→32` over-padding persists** + `~1.0 s` `EXTEND` stalls |
| `isl1k_osl960_c512` | `6,089.4` | **`6,637.9`** (`6,851 / 6,577`) | **`1.09×`** (`1.13×` rep2) | **`48.0 → 44.7 ms`** | **`172.1 → 162.5 ms`** | **`16.6 → 14.6 s`** | True `bs=32` (0× pad) + `6.08×` KV pool + `ZEROGATHER` TTFT |
| `isl32k_osl256_c1` | `8.6` | **`9.6`** (`9.5 / 9.7`) | **`1.11×`** | **`19.9 → 14.6 ms`** | **`64.9 → 52.1 ms`** | **`24.64 → 22.89 s`** | **`-1,744 ms` TTFT = `-54.5 ms/chunk` (`ZEROGATHER`!)** |
| `isl64k_osl256_c1` | `4.7` | **`5.1`** | **`1.08×`** | **`18.6 → 14.0 ms`** | **`65.2 → 51.6 ms`** | **`49.54 → 46.35 s`** | **`-3,194 ms` TTFT = `-49.9 ms/chunk` (`ZEROGATHER`!)** |
| `isl128k_osl256_c1` | `2.4` | **`2.6`** | **`1.07×`** | **`16.7 → 13.9 ms`** | **`65.7 → 52.3 ms`** | **`100.74 → 94.40 s`** | **`-6,335 ms` TTFT = `-49.5 ms/chunk` (`ZEROGATHER`!)** |
| `isl32k_osl256_c32` | `120.2` | **`133.2`** (`134.6 / 134.9`) | **`1.11×`** | **`112.3 → 101.1 ms`** | **`70.9 → 58.8 ms`** | **`26.42 → 24.43 s`** | `ZEROGATHER` `-2.0 s` prefill + `bs=4` decode (`itl99=21.4 s` stall) |
| `pc_isl32k_p30k4_hr100_c32` | `596.5` | **`827.1`** (`631.8 / 782.1`) | **`1.39×`** | **`28.4 → 22.0 ms`** | **`71.9 → 58.7 ms`** | **`3,944 → 3,375 ms`** | **`6.08×` KV/Radix pool (`27,807` pages) + `bs=4` + `ZEROGATHER`** |
| `pc_isl64k_p51k2_hr100_c16` | `176.1` | **`247.6`** (`246.8 / 188.0`) | **`1.41×`** | **`28.2 → 18.1 ms`** | **`70.1 → 56.9 ms`** | **`12.29 → 11.34 s`** | **`6.08×` KV/Radix pool + `bs=4` + `ZEROGATHER`** (`+26%` over Pallas+SC (k=1)!) |

*Note on `isl32k_osl256_c16` outlier (`128.2 → 82.6 tok/s`, `itl_p99 = 20,721.5 ms` vs INT8+Pallas+DSpark's `73.7 ms`):* cold TTFT improved (`25.95 → 23.70 s`) and median `itl_p50` improved (`68.6 → 57.5 ms`), but a wave-boundary uncached 32K prefill preemption stalled decoding for `20.7 s` in that single run — confirming that interleaved prefill-into-decode preemption remains a major scheduling lever.

---

## 7. Ranked Optimization Levers per Trace

### 7.1 `decode_c16` Priority Ranking

| Rank | Lever Kind | Phase | Share (`% wall`) | Source Tool | Summary & Next Step |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | `host-critical-path` | `decode` | **20.7%** | `query_events_db` | Double host-device sync gap in steady bs=4 DSpark cycle (6.963 ms draft->verify + 2.920 ms draft_kv->draft + 1.951 ms intra-module barrier-cores = 11.83 ms/cycle, 20.7% of 57.13 ms steady wall; now #1 bottleneck because bs=8->4 cut device compute by 10.9 ms while host gaps stayed ~flat vs INT8+Pallas+DSpark's 10.28 ms). **Next step:** Keep draft->verify handoff on-device without host CopyTpuToCpu sync (~7.0 ms/cycle savings) and overlap verify->draft host scheduler prep (~2.5 ms savings). |
| **2** | `kernel-block` | `decode` | **18.2%** | `query_events_db` | Local Chip-0 INT8 gmm_v2 in bs=4 verify+draft (40L verify g=24, m=2,304: 7.037 ms gate_up + 3.203 ms down = 10.240 ms; 3L draft g=8, m=960: 0.131 ms; total 10.37 ms/cycle = 18.2% wall; source_file omitted because kernel lives in remote container image and this is an offline trace). (`gmm_v2-g_24-m_2304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.40.lhs_ref`) **Next step:** Eliminate remaining bs=1->4 padding (compile bs=1/2 buckets) so fewer empty/dummy experts activate per chip, and optimize small-m INT8 gmm_v2 prefetch/tiling. |
| **3** | `sharding-overhead` | `decode` | **12.6%** | `query_events_db` | MoE permute/unpermute regression at bs=4 + replicated router: sc_ragged_gather_v2 pads m=2,304 up to bf16[4096,5120] and blocks TC for 2.27 ms + 0.87 ms slice + sort/unpermute = 5.20 ms (up 2.07x from INT8+Pallas+DSpark bs=8's 2.51 ms!), plus replicated vl_routing gather+topk (2.00 ms) = 7.20 ms/cycle (12.6% wall). **Next step:** Right-size sc_ragged_gather_v2 output buffer for m=2,304 (remove 4,096-row padding + slice), overlap SC permute with prior ops, and run vl_routing top-k on local 24 tokens before all-gather. |
| **4** | `load-imbalance` | `decode` | **10.0%** | `query_events_db` | Remote EP straggler wait inside distributed_all_reduce: verify AR 8.534 ms vs 3.140 ms ICI wire floor (78.5 us min-layer x 40) = 5.394 ms + draft AR ~0.33 ms excess = ~5.72 ms/cycle (10.0% wall). **Next step:** Mask dummy tokens from bs=1->4 padding out of MoE expert routing so padded slots do not trigger unbalanced remote experts, and compile bs=1/2 buckets. |
| **5** | `exposed-collective` | `decode` | **9.7%** | `query_events_db` | Exposed MoE EP ICI wire floor across 40L verify (bf16[384,5120]) + 3L draft (bf16[320,5120]): verify AG 2.099 ms + verify AR wire floor 3.140 ms + draft AG 0.163 ms + draft AR wire floor ~0.15 ms = ~5.55 ms/cycle (9.7% wall; down 45% from INT8+Pallas+DSpark bs=8's ~10.1 ms). **Next step:** Replace replicated all-reduce with reduce-scatter (~1.6 ms saved) and fuse/quantize AG dispatch to INT8/FP8. |
| **6** | `kernel-block` | `decode` | **3.2%** | `query_events_db` | CSA2 Pallas core attention across 40L verify (bf16[24,64,512]: 1.810 ms) + 3L draft (bf16[20,64,512]: 0.035 ms) = 1.845 ms/cycle (3.2% wall; down 26.5% from INT8+Pallas+DSpark's 2.51 ms; source_file omitted because offline trace). (`csa2.68`) **Next step:** Pipeline register/MXU accumulators in csa2 to accelerate both decode verify and long-context attention. |
| **7** | `other` | `decode` | **2.4%** | `query_events_db` | Four redundant 256 MiB HBM copies of cos_sin_cache_hbm_ref per cycle (2x verify 0.689 ms + 1x draft 0.341 ms + 1x draft_kv 0.342 ms = 1.372 ms/cycle, 2.4% wall; accounts for 67.6% of draft_kv runtime). **Next step:** Alias cos_sin_cache_hbm_ref as read-only input without HBM copy across verify, draft, and draft_kv (~1.37 ms/cycle free win). |
| **8** | `kernel-block` | `decode` | **0.5%** | `query_events_db` | Remaining sibling post-SC-TopK TC gather_fusion at selection.py:64 (0.306 ms/cycle = 0.5% wall; sparsecore_topk.py:1467 was 100% eliminated from 0.629 -> 0.000 ms; source_file omitted because offline trace). (`gather_fusion.3`) **Next step:** Offload index_candidates/selection.py:64 candidate gather to SparseCore (reclaims 0.31 ms/cycle at bs=4, 2.31 ms/cycle at bs=32, and 12.15 ms/chunk in active prefill). |

### 7.2 `decode_c256` Priority Ranking

| Rank | Lever Kind | Phase | Share (`% wall`) | Source Tool | Summary & Next Step |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | `exposed-collective` | `decode` | **24.2%** | `query_events_db` | Exposed MoE EP ICI wire floor in steady bs=32 verify+draft (bf16[3072,5120] 30 MiB verify + bf16[2560,5120] draft): verify AG 13.876 ms + verify AR wire floor 20.225 ms (505.6 us min-layer x 40) + draft AG 0.857 ms + draft AR floor ~1.05 ms = ~36.01 ms/cycle (24.2% of 149.07 ms steady wall; unchanged from INT8+Pallas+DSpark because bs=16->32 over-padding persists). **Next step:** Fix bs=16->32 over-padding (add bs=20/24 buckets and verify DP bs=16 routing), replace replicated all-reduce with reduce-scatter (~10 ms/cycle saved), and quantize AG dispatch to FP8/INT8. |
| **2** | `kernel-block` | `decode` | **13.8%** | `query_events_db` | Local Chip-0 INT8 gmm_v2 in steady bs=32 verify+draft (40L verify g=24, m=18,432: 14.108 ms gate_up + 6.204 ms down = 20.312 ms; 3L draft g=8, m=7,680: 0.292 ms; total 20.60 ms/cycle = 13.8% wall; source_file omitted because offline trace). (`gmm_v2-g_24-m_18432-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref`) **Next step:** Eliminate bs=16->32 2x over-padding (halving m=18,432->9,216) and upgrade gmm_v2 to true W8A8 (s8 LHS x s8 RHS) INT8 MXU. |
| **3** | `load-imbalance` | `decode` | **13.3%** | `query_events_db` | Remote EP straggler wait inside distributed_all_reduce in steady bs=32 verify+draft: verify AR excess 18.543 ms (38.768 ms measured vs 20.225 ms wire floor) + draft AR excess ~1.23 ms = ~19.77 ms/cycle (13.3% wall), amplified by bs=16->32 dummy slots. **Next step:** Eliminate bs=16->32 over-padding (add bs=20/24 intermediate buckets) and mask dummy tokens out of MoE routing. |
| **4** | `host-critical-path` | `decode` | **9.9%** | `query_events_db` | Double host-device sync gap in steady bs=32 DSpark cycle: 10.122 ms draft->verify + 3.654 ms draft_kv->draft + 0.955 ms intra-module barrier-cores = 14.73 ms/cycle (9.9% wall). **Next step:** Eliminate mid-cycle draft->verify host CopyTpuToCpu handoff (~10 ms/cycle savings) and overlap verify->draft scheduler prep. |
| **5** | `sharding-overhead` | `decode` | **7.9%** | `query_events_db` | MoE router top-k + gather on replicated 3,072 tokens (vl_routing.py:105 4.830 ms + :104 3.509 ms + draft 0.194 ms) + permute/unpermute (2.897 + 0.351 ms) = 11.78 ms/cycle (7.9% wall). **Next step:** Run MoE router top-k on local 192 tokens before all-gather (16x less routing work -> saves ~7-8 ms/cycle). |
| **6** | `kernel-block` | `decode` | **6.0%** | `query_events_db` | CSA2 Pallas attention across 48 verify calls (32 single-out + 16 tuple-out on bf16[192,64,512]: 8.770 ms) + 3 draft calls (0.181 ms) = 8.95 ms/cycle (6.0% wall; source_file omitted because offline trace). (`csa2.69`) **Next step:** Pipeline register/MXU accumulators in csa2 and investigate why bs=32 verify invokes 48 csa2 calls (16 extra tuple-out stages vs 40 in bs=4). |
| **7** | `recompilation-padding` | `mixed` | **5.5%** | `query_events_db` | bs=16->32 2x batch over-padding STILL NOT ELIMINATED in decode_c256 despite tpu_compile_bs=[4,8,16,32,64] (0 bs=16 cycles; all 11 cycles run bs=32 = 3,072 tok/slice, pushing verify over the v5p compute ridge), compounded by two ~1.0 s interleaved EXTEND1K+EXTEND512 preemption bursts (1,958.7 ms = 53.7% of 3.65 s trace span, driving isl512_c256 itl_p99=2.69 s). **Next step:** Add intermediate bs=20/24 verify buckets (prevents 1-req DP skew at c=256 from snapping 16->32), audit why bs=16 was bypassed, and separate/throttle prefill admission during active decode waves. |
| **8** | `kernel-block` | `decode` | **1.5%** | `query_events_db` | Remaining sibling post-SC-TopK TC gather_fusion at index_candidates/selection.py:64: 2.306 ms/cycle in bs=32 verify (1.5% wall; plus 12.15 ms/chunk in active extend1k #2!), while sparsecore_topk.py:1467 is 100% eliminated (2.378 -> 0.000 ms in verify; 52.93 -> 0.000 ms in extend1k; source_file omitted because offline trace). (`gather_fusion.3`) **Next step:** Offload selection.py:64 2D scalar gather (s32[B,2048]->s32[B,512]) to SparseCore (~2.2 ms/cycle in bs=32 verify and ~12 ms/chunk in active prefill). |
| **9** | `other` | `decode` | **0.9%** | `query_events_db` | Four redundant 256 MiB HBM copies of cos_sin_cache_hbm_ref per cycle (0.686 verify + 0.341 draft + 0.341 draft_kv = 1.368 ms/cycle, 0.9% wall). **Next step:** Alias cos_sin_cache_hbm_ref read-only to eliminate all 4 redundant copies. |

### 7.3 `prefill_32k` Priority Ranking

| Rank | Lever Kind | Phase | Share (`% wall`) | Source Tool | Summary & Next Step |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | `load-imbalance` | `prefill` | **32.8%** | `query_events_db` | EP straggler wait inside distributed_all_reduce on 40L 1K prefill (steady #2..#16 AR = 328.19 ms/chunk vs 101.38 ms active-rank ICI wire floor from decode_c256/extend1k = 226.81 ms excess [32.8% wall], or 198.51 ms [28.7%] vs Chip-0 min-layer AR 129.68 ms; amplified by 8 idle DP ranks routing 8,192 identical dummy tokens onto remote experts). **Next step:** Mask dummy tokens from idle DP ranks out of MoE expert routing/group sizes (~180-220 ms/chunk savings on c<16 long-context prefill). |
| **2** | `exposed-collective` | `prefill` | **24.5%** | `query_events_db` | Exposed MoE EP ICI wire floor across all 40 layers + 40L vs 20L Causal Encoder tax: 68.14 ms AG wire floor (1.704 ms/layer x 40 on 160 MiB) + 101.38 ms active-rank AR wire floor (2.535 ms/layer x 40) = 169.52 ms/chunk (24.5% of 692.31 ms steady wall; executing all 40L instead of 20L Causal Encoder doubles prompt prefill). **Next step:** Skip Decoder layers L20-39 during prompt prefill (20L Causal Encoder halves prefill time ~2x), replace replicated all-reduce with reduce-scatter (~50 ms saved), and quantize AG dispatch to FP8/INT8. |
| **3** | `kernel-block` | `prefill` | **7.6%** | `query_events_db` | Remaining active-rank indexer cost after ZEROGATHER=1 eliminated 52.93 ms/chunk: measured as 52.37 ms/chunk excess AG barrier wait on Chip 0's exact 8 indexer layers (L02/L08/L14/L20/L24/L28/L32/L36: AG=6.43-10.23 ms vs 1.704 ms wire floor, DOWN -57.40 ms from INT8+Pallas+DSpark's 109.77 ms!), comprising ~40 ms fp8_*_mqa_logits at 32K + 12.15 ms remaining selection.py:64 TC gather_fusion (confirmed live in decode_c256/extend1k #2; source_file omitted because offline trace). (`distributed_all_gather_into_tensor.94`) **Next step:** Offload remaining selection.py:64 TC gather_fusion to SparseCore (~12 ms/chunk immediate win) and skip L20-39 decoder indexers in 20L prompt prefill (~26 ms saved). |
| **4** | `sharding-overhead` | `prefill` | **7.1%** | `query_events_db` | MoE router top-k + gather on replicated 16,384 tokens across EP16 (vl_routing.py:105 24.089 ms + vl_routing.py:104 17.918 ms) + permute/unpermute (7.231 ms) = 49.24 ms/chunk (7.1% wall). **Next step:** Compute MoE router top-k on local 1,024 tokens before all-gather (16x less routing work -> saves ~40 ms/chunk). |
| **5** | `kernel-block` | `prefill` | **6.4%** | `query_events_db` | CSA2 Pallas core attention across 96 calls (32 single-out + 64 tuple-out on bf16[1024,64,512]): 44.38 ms/chunk steady (6.4% wall; unchanged vs INT8+Pallas+DSpark's 44.48 ms; source_file omitted because offline trace). (`csa2.121`) **Next step:** Pipeline register/MXU accumulators in csa2 and skip L20-39 in 20L prompt prefill. |
| **6** | `kernel-block` | `prefill` | **4.5%** | `query_events_db` | Local Chip-0 INT8 gmm_v2 (g=24, m=98,304, bf16 LHS x s8 RHS): 31.46 ms/chunk steady on idle Chip 0 (4.5% wall; 49.86-52.01 ms on active Chip 0 in decode_c256/extend1k = 7.5% active; source_file omitted because offline trace). (`gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref`) **Next step:** Upgrade gmm_v2 to true W8A8 (s8 LHS x s8 RHS) with tm=256/512 and skip L20-39 in 20L prompt prefill. |
| **7** | `other` | `prefill` | **3.1%** | `query_events_db` | Non-Sinkhorn FP32 mHC 4x residual stream mixing + 79 hc_fence copies = 21.62 ms/chunk (3.1% wall; hc_split_sinkhorn_pallas kernel itself is only 0.181 ms / 0.470 ms w/ wrapper). **Next step:** Keep 4x mHC residual stream in BF16 and eliminate redundant hc_fence copies (~12-15 ms/chunk saved). |
| **8** | `host-critical-path` | `prefill` | **2.4%** | `query_events_db` | Inter-chunk host gap (14.420 ms/chunk steady, down -0.69 ms from INT8+Pallas+DSpark's 15.11 ms with ZERO gloo outlier stalls vs INT8+Pallas+DSpark's 165.97 ms stall!) + barrier-cores (2.006 ms/chunk) = 16.43 ms/chunk (2.4% wall). **Next step:** Overlap host chunk scheduling and 8-10 ms gloo:broadcast DP sync with TPU chunk execution. |
| **9** | `other` | `prefill` | **0.2%** | `query_events_db` | DSpark prefill draft_kv write (0.909 ms/chunk, including 0.341 ms 3rd cos_sin_cache copy) + 2x main model redundant 256 MiB cos_sin_cache copies (0.645 ms) = 1.55 ms/chunk (0.2% wall). **Next step:** Alias cos_sin_cache_hbm_ref read-only and fuse draft_kv KV projection into the main prefill graph. |

---

## 8. Top 25 HLO Operations & Custom Call Provenance, Fusion & Verbatim Call Shapes

> **Provenance & Fusion Note:** Every `source` line comes verbatim from `get_hlo_stats` stack traces (zero `_internal/pallas.py` wrapper overrides were triggered). `per_call_us` is `total_self_time_us / occurrences` from `get_hlo_stats` (which sums both Megacore cores `TPU:0 + TPU:1`, yielding exact per-core per-call microseconds). `fusion`, `fused_with`, and verbatim `call_shapes` (`operands`, `outputs` with exact `{layout}` suffixes) are extracted directly from the exported HLO module texts (`hlo_*.txt`). `source_file` is omitted because all `/sgl-workspace/sglang/...` and `/dev/shm/hc_split_sinkhorn_pallas.py` paths live inside the remote container image and these are offline archived traces with no live server job to introspect.

### 8.1 `decode_c16` (`55` ops: Top 25 by `get_hlo_stats` self time + all distinct Pallas/SparseCore custom calls)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `convolution_convert_fusion.40` | `fusion` | `...orkspace/sglang/python/sglang/srt/layers/logits_processor.py:1759` | 539.45 | `convolution_convert_fusion.40` | `fusion, convolution, convert` |
| #2 | `convolution_convert_fusion.3` | `fusion` | `/sgl-workspace/sglang/python/sglang/srt/models/dspark.py:142` | 528.36 | `convolution_convert_fusion.3` | `fusion, convolution, convert` |
| #3 | `copy.3707.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 347.15 | `null` | `[]` |
| #4 | `copy.3678.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 342.32 | `null` | `[]` |
| #5 | `copy.9.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 341.83 | `null` | `[]` |
| #6 | `copy.158.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 341.09 | `null` | `[]` |
| #7 | `distributed_all_reduce.245` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 290.10 | `null` | `[]` |
| #8 | `distributed_all_reduce.265` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 282.90 | `null` | `[]` |
| #9 | `distributed_all_reduce.231` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 276.68 | `null` | `[]` |
| #10 | `gmm_v2-g_24-m_2304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.41.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 271.32 | `null` | `[]` |
| #11 | `distributed_all_reduce.224` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 268.66 | `null` | `[]` |
| #12 | `distributed_all_reduce.233` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 265.41 | `null` | `[]` |
| #13 | `distributed_all_reduce.267` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 264.84 | `null` | `[]` |
| #14 | `distributed_all_reduce.238` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 260.76 | `null` | `[]` |
| #15 | `distributed_all_reduce.216` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 258.64 | `null` | `[]` |
| #16 | `distributed_all_reduce.239` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 253.36 | `null` | `[]` |
| #17 | `distributed_all_reduce.210` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 250.90 | `null` | `[]` |
| #18 | `gmm_v2-g_24-m_2304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.61.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 249.67 | `null` | `[]` |
| #19 | `gmm_v2-g_24-m_2304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.66.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 248.16 | `null` | `[]` |
| #20 | `distributed_all_reduce.240` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 246.84 | `null` | `[]` |
| #21 | `gmm_v2-g_24-m_2304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.67.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 244.15 | `null` | `[]` |
| #22 | `distributed_all_reduce.268` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 243.01 | `null` | `[]` |
| #23 | `distributed_all_reduce.279` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 241.15 | `null` | `[]` |
| #24 | `distributed_all_reduce.252` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 240.05 | `null` | `[]` |
| #25 | `distributed_all_reduce.217` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 234.85 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_2304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.41` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 121.66 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...ng/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 83.43 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.32` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 59.06 | `null` | `[]` |
| CC | `csa2.68` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 47.90 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.7` | `custom-call` | `...ng_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 43.14 | `null` | `[]` |
| CC | `gmm_v2-g_8-m_960-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.4.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 41.09 | `null` | `[]` |
| CC | `gmm_v2-g_8-m_960-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.4` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 21.55 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done.1` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 18.00 | `null` | `[]` |
| CC | `block_topk.call-done` | `call-done` | `...space/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 16.60 | `null` | `[]` |
| CC | `sc_ragged_gather_reduce_v2.call-done.23` | `call-done` | `...ce/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52` | 14.68 | `null` | `[]` |
| CC | `csa2.5` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 11.78 | `null` | `[]` |
| CC | `sc_topk_direct_b24_n16384_k512_p1.call-done` | `call-done` | `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` | 7.56 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.80` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 5.04 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.9` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 3.43 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 3.06 | `null` | `[]` |
| CC | `rope.180` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 2.63 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done.31` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 2.33 | `null` | `[]` |
| CC | `rope.10.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 2.25 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 2.12 | `null` | `[]` |
| CC | `rope.5` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 1.82 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.2` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 0.21 | `null` | `[]` |
| CC | `csa2_banked_word_scale_gather.call-done.4` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387` | 0.19 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 0.19 | `null` | `[]` |
| CC | `csa2_publish_words_scales.call-done.2` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529` | 0.17 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-done` | `call-done` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.17 | `null` | `[]` |
| CC | `block_topk.call-update` | `async-update` | `empty in trace` | 0.12 | `null` | `[]` |
| CC | `sc_topk_direct_b24_n16384_k512_p1.call-update` | `async-update` | `empty in trace` | 0.12 | `null` | `[]` |
| CC | `sc_topk_direct_b24_n16384_k512_p1.call-start.1.update` | `async-update` | `empty in trace` | 0.12 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-start` | `call-start` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.09 | `null` | `[]` |
| CC | `block_topk.call-start` | `call-start` | `...space/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 0.09 | `null` | `[]` |

**Verbatim HLO Custom-Call Shapes (`decode_c16`):**

- **`gmm_v2-g_24-m_2304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.41.lhs_ref`** (271.32 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=10, module=verify (program_id=13431677502838405744, total_self_ms_2cores=8.14, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[2304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[2304,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_2304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.61.lhs_ref`** (249.67 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=18, module=verify (program_id=13431677502838405744, total_self_ms_2cores=7.49, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[2304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[2304,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_2304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.66.lhs_ref`** (248.16 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=19, module=verify (program_id=13431677502838405744, total_self_ms_2cores=7.44, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[2304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[2304,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_2304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.67.lhs_ref`** (244.15 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=21, module=verify (program_id=13431677502838405744, total_self_ms_2cores=7.32, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[2304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[2304,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_2304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.41`** (121.66 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=3.65, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[2304,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[2304,5120]{1,0:T(8,128)(2,1)}`
- **`fp8_paged_mqa_logits_dense.7`** (83.43 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=2.50, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (7): `s32[5]{0:T(128)}`, `s32[24]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[24,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[24,32]{1,0:T(8,128)}`, `s32[2002104,128]{1,0:T(8,128)}`, `s32[4,2,512]{2,1,0:T(2,128)}`
  - Outputs (1): `f32[24,131072]{1,0:T(8,128)}`
- **`sc_ragged_gather_v2.call-done.32`** (59.06 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=1.77, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[384,5120]{1,0:T(8,128)(2,1)}`, `s32[4096]{0:T(1024)}`
  - Outputs (1): `bf16[4096,5120]{1,0:T(8,128)(2,1)}`
- **`csa2.68`** (47.90 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=1.44, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (11): `s32[5]{0:T(128)S(1)}`, `s32[24]{0:T(128)S(1)}`, `s32[24]{0:T(128)S(1)}`, `s32[4,6]{1,0:T(4,128)S(1)}`, `s32[4,2]{1,0:T(4,128)S(1)}`, `bf16[24,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[24,512,128]{2,1,0:T(8,128)}`, `f32[24,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[24,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[24,64,512]{2,1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.7`** (43.14 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=1.29, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[25]{0:T(128)S(1)}`, `s32[96]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[24,32,128]{2,1,0:T(32,128)(4,1)S(1)}`, `f32[24,32]{1,0:T(8,128)S(1)}`, `s32[202752,128]{1,0:T(8,128)}`
  - Outputs (1): `f32[24,16384]{1,0:T(8,128)}`
- **`gmm_v2-g_8-m_960-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.4.lhs_ref`** (41.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=draft (program_id=11963169236107736590, total_self_ms_2cores=1.23, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[8]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[960,5120]{1,0:T(8,128)(2,1)}`, `s8[8,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[8,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[960,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_8-m_960-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.4`** (21.55 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=draft (program_id=11963169236107736590, total_self_ms_2cores=0.65, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[8]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[960,2560]{1,0:T(8,128)(2,1)}`, `s8[8,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[8,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[960,5120]{1,0:T(8,128)(2,1)}`
- **`write_swa_owned_pages.call-done.1`** (18.00 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=draft_kv (program_id=1340502516736884325, total_self_ms_2cores=0.54, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[512]{0:T(512)}`, `s32[512,512]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)}`, `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
- **`block_topk.call-done`** (16.60 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.50, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `f32[24,131072]{1,0:T(8,128)}`, `s32[128]{0:T(128)}`
  - Outputs (2): `s32[24,512]{1,0:T(8,128)}`, `s32[24,2048]{1,0:T(8,128)}`
- **`sc_ragged_gather_reduce_v2.call-done.23`** (14.68 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.44, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[8]{0:T(128)}`, `s32[2304]{0:T(1024)}`, `s32[2304]{0:T(1024)}`, `u32[2304]{0:T(1024)}`, `bf16[2304,5120]{1,0:T(8,128)(2,1)}`, `f32[448,5120]{1,0:T(8,128)}`
  - Outputs (1): `f32[448,5120]{1,0:T(8,128)}`
- **`csa2.5`** (11.78 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, rank=CC, module=draft (program_id=11963169236107736590, total_self_ms_2cores=0.35, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (9): `s32[5]{0:T(128)S(1)}`, `s32[20]{0:T(128)S(1)}`, `s32[20]{0:T(128)S(1)}`, `s32[4,6]{1,0:T(4,128)S(1)}`, `s32[4,2]{1,0:T(4,128)S(1)}`, `bf16[20,64,512]{2,1,0:T(8,128)(2,1)}`, `bf16[268,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[20,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[20,64,512]{2,1,0:T(8,128)(2,1)}`
- **`sc_topk_direct_b24_n16384_k512_p1.call-done`** (7.56 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.23, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[393216]{0:T(1024)}`, `s32[72]{0:T(128)}`
  - Outputs (1): `s32[32768]{0:T(1024)}`
- **`hc_split_sinkhorn_pallas.80`** (5.04 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.15, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.9`** (3.43 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, rank=CC, module=draft (program_id=11963169236107736590, total_self_ms_2cores=0.10, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`write_packed_fp8_pages.7`** (3.06 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.09, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[25]{0:T(128)}`, `s32[25]{0:T(128)}`, `s32[25]{0:T(128)}`, `s32[24]{0:T(128)}`, `s32[33,128]{1,0:T(8,128)}`, `s32[27807,72,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[27807,72,128]{2,1,0:T(8,128)}`
- **`rope.180`** (2.63 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.08, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[24]{0:T(128)S(1)}`, `bf16[24,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[24,512]{1,0:T(8,128)(2,1)}`
- **`write_swa_owned_pages.call-done.31`** (2.33 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.07, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1536]{0:T(1024)}`, `s32[1536,512]{1,0:T(8,128)}`, `s32[1536,512]{1,0:T(8,128)}`, `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
- **`rope.10.q_hbm`** (2.25 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=draft (program_id=11963169236107736590, total_self_ms_2cores=0.07, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[20]{0:T(128)S(1)}`, `bf16[20,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[20,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gather_page_ids.8`** (2.12 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.06, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[24,512]{1,0:T(8,128)}`, `s32[24,512]{1,0:T(8,128)S(1)}`
  - Outputs (1): `s32[24,512]{1,0:T(8,128)}`
- **`rope.5`** (1.82 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=draft_kv (program_id=1340502516736884325, total_self_ms_2cores=0.05, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[24]{0:T(128)S(1)}`, `bf16[24,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[24,512]{1,0:T(8,128)(2,1)}`
- **`sc_ragged_gather_v2.call-done.2`** (0.21 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=draft (program_id=11963169236107736590, total_self_ms_2cores=0.01, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[320,5120]{1,0:T(8,128)(2,1)}`, `s32[1024]{0:T(1024)}`
  - Outputs (1): `bf16[1024,5120]{1,0:T(8,128)(2,1)}`
- **`csa2_banked_word_scale_gather.call-done.4`** (0.19 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.01, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`, `s32[2048,128]{1,0:T(8)L(1024)}`, `f32[2048]{0:T(8)L(1024)}`, `s32[32768]{0:T(8)L(1024)}`
  - Outputs (2): `s32[32768,128]{1,0:T(8)L(1024)}`, `f32[32768]{0:T(8)L(1024)}`
- **`write_swa_owned_pages.call-done`** (0.19 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=draft (program_id=11963169236107736590, total_self_ms_2cores=0.01, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[512]{0:T(512)}`, `s32[512,512]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)}`, `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
- **`csa2_publish_words_scales.call-done.2`** (0.17 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.01, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[512]{0:T(8)L(512)}`, `s32[512,128]{1,0:T(8)L(1024)}`, `f32[512]{0:T(8)L(512)}`, `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
  - Outputs (2): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
- **`paged_mqa_candidate_gather_direct.call-done`** (0.17 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.01, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[768,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[202752,128]{1,0:T(8,128)}`
- **`block_topk.call-update`** (0.12 µs/call, source `empty in trace`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.00, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `f32[24,131072]{1,0:T(8,128)}`, `s32[128]{0:T(128)}`
  - Outputs (2): `s32[24,512]{1,0:T(8,128)}`, `s32[24,2048]{1,0:T(8,128)}`
- **`sc_topk_direct_b24_n16384_k512_p1.call-update`** (0.12 µs/call, source `empty in trace`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.00, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[393216]{0:T(1024)}`, `s32[72]{0:T(128)}`
  - Outputs (1): `s32[32768]{0:T(1024)}`
- **`sc_topk_direct_b24_n16384_k512_p1.call-start.1.update`** (0.12 µs/call, source `empty in trace`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.00, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[393216]{0:T(1024)}`, `s32[72]{0:T(128)}`
  - Outputs (1): `s32[32768]{0:T(1024)}`
- **`paged_mqa_candidate_gather_direct.call-start`** (0.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.00, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[768,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[202752,128]{1,0:T(8,128)}`
- **`block_topk.call-start`** (0.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499`, rank=CC, module=verify (program_id=13431677502838405744, total_self_ms_2cores=0.00, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `f32[24,131072]{1,0:T(8,128)}`, `s32[128]{0:T(128)}`
  - Outputs (2): `s32[24,512]{1,0:T(8,128)}`, `s32[24,2048]{1,0:T(8,128)}`

### 8.2 `decode_c256` (`99` ops: Top 25 by `get_hlo_stats` self time + all distinct Pallas/SparseCore custom calls)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `distributed_all_reduce.272` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9963.25 | `null` | `[]` |
| #2 | `distributed_all_reduce.219` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9370.68 | `null` | `[]` |
| #3 | `distributed_all_reduce.274` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9139.66 | `null` | `[]` |
| #4 | `distributed_all_reduce.259` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8516.45 | `null` | `[]` |
| #5 | `distributed_all_reduce.272` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1515.67 | `null` | `[]` |
| #6 | `distributed_all_reduce.247` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8331.92 | `null` | `[]` |
| #7 | `distributed_all_reduce.212` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8255.84 | `null` | `[]` |
| #8 | `distributed_all_reduce.211` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7792.56 | `null` | `[]` |
| #9 | `distributed_all_reduce.238` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7550.89 | `null` | `[]` |
| #10 | `distributed_all_reduce.212` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7491.27 | `null` | `[]` |
| #11 | `distributed_all_reduce.233` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7480.15 | `null` | `[]` |
| #12 | `distributed_all_reduce.253` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7435.44 | `null` | `[]` |
| #13 | `distributed_all_reduce.224` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1334.81 | `null` | `[]` |
| #14 | `distributed_all_reduce.252` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7327.56 | `null` | `[]` |
| #15 | `distributed_all_reduce.216` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7293.71 | `null` | `[]` |
| #16 | `distributed_all_reduce.268` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7200.00 | `null` | `[]` |
| #17 | `distributed_all_reduce.226` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1296.47 | `null` | `[]` |
| #18 | `distributed_all_reduce.238` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1289.95 | `null` | `[]` |
| #19 | `distributed_all_reduce.245` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1272.09 | `null` | `[]` |
| #20 | `distributed_all_reduce.244` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6972.76 | `null` | `[]` |
| #21 | `distributed_all_reduce.231` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6945.17 | `null` | `[]` |
| #22 | `distributed_all_reduce.240` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1260.73 | `null` | `[]` |
| #23 | `distributed_all_reduce.226` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6888.75 | `null` | `[]` |
| #24 | `distributed_all_reduce.251` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6706.28 | `null` | `[]` |
| #25 | `distributed_all_reduce.239` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 1195.47 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...ng/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 808.10 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_18432-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 709.99 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 3149.82 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...ng/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 3738.73 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_18432-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.69` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 308.03 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.69` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 1351.45 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_49152-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.47.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 1327.98 | `null` | `[]` |
| CC | `csa2.60` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 228.18 | `null` | `[]` |
| CC | `csa2.121` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 1115.16 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.6` | `custom-call` | `...ng_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 138.12 | `null` | `[]` |
| CC | `gmm_v2-g_8-m_7680-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.4.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 106.06 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_49152-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.47` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 571.23 | `null` | `[]` |
| CC | `csa2.68` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 570.51 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done.24` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 86.17 | `null` | `[]` |
| CC | `sc_ragged_gather_reduce_v2.call-done.29` | `call-done` | `...ce/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52` | 390.51 | `null` | `[]` |
| CC | `csa2.4` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 60.50 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.7` | `custom-call` | `...ng_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 619.69 | `null` | `[]` |
| CC | `gmm_v2-g_8-m_7680-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.4` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 49.44 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.23.lhs_ref` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 43.60 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done.8` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 202.14 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done.14` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 188.53 | `null` | `[]` |
| CC | `block_topk.call-done` | `call-done` | `...space/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 34.09 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.31.lhs_ref` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 168.83 | `null` | `[]` |
| CC | `csa2_banked_word_scale_gather.call-done.2` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387` | 143.28 | `null` | `[]` |
| CC | `sc_ragged_gather_reduce_v2.call-done.23` | `call-done` | `...ce/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52` | 18.80 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done.2` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 18.05 | `null` | `[]` |
| CC | `sc_ragged_gather_reduce_v2.call-done.9` | `call-done` | `...ce/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52` | 83.84 | `null` | `[]` |
| CC | `block_topk.call-done` | `call-done` | `...space/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 124.70 | `null` | `[]` |
| CC | `rope.119` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 61.01 | `null` | `[]` |
| CC | `sc_topk_direct_b192_n16384_k512_p1.call-done.1` | `call-done` | `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` | 10.73 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 55.60 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.lhs_ref` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 52.83 | `null` | `[]` |
| CC | `rope.147.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 44.18 | `null` | `[]` |
| CC | `rope.104` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 6.30 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 27.96 | `null` | `[]` |
| CC | `rope.10.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 4.98 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.23.lhs_ref` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 26.99 | `null` | `[]` |
| CC | `decode_swa_sort_pack.3` | `custom-call` | `.../sglang_tpu/models/deepseek_v41/kernels/decode_preparation.py:111` | 4.77 | `null` | `[]` |
| CC | `write_packed_fp8_pages.6` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 4.02 | `null` | `[]` |
| CC | `dsv41_main_records_matrix.14` | `custom-call` | `.../sglang_tpu/models/deepseek_v41/kernels/decode_preparation.py:111` | 3.25 | `null` | `[]` |
| CC | `sc_ragged_gather_reduce_v2.call-start.39` | `call-start` | `...ce/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52` | 3.02 | `null` | `[]` |
| CC | `rope.4.refs_1_` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 2.76 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.103` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.76 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.6` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.28 | `null` | `[]` |
| CC | `sc_topk_direct_b1024_n16384_k512_p1.call-done.1` | `call-done` | `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` | 22.01 | `null` | `[]` |
| CC | `add.40` | `custom-call` | `...kspace/sglang/sglang_tpu/experimental/speculative/spec_ops.py:867` | 1.03 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 3.20 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.133` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 3.03 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.142` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.33 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 2.20 | `null` | `[]` |
| CC | `csa2_publish_words_scales.call-done.3` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529` | 0.19 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 0.19 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-done` | `call-done` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.18 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.2` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 0.18 | `null` | `[]` |
| CC | `csa2_banked_word_scale_gather.call-done.10` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387` | 0.18 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.lhs_ref` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 0.17 | `null` | `[]` |
| CC | `sc_ragged_gather_reduce_v2.call-done.2` | `call-done` | `...ce/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52` | 0.17 | `null` | `[]` |
| CC | `block_topk.call-update` | `async-update` | `empty in trace` | 0.12 | `null` | `[]` |
| CC | `sc_topk_direct_b192_n16384_k512_p1.call-start.1.update` | `async-update` | `empty in trace` | 0.12 | `null` | `[]` |
| CC | `sc_topk_direct_b192_n16384_k512_p1.call-update` | `async-update` | `empty in trace` | 0.12 | `null` | `[]` |
| CC | `block_topk.call-start` | `call-start` | `...space/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 0.09 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-start` | `call-start` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.09 | `null` | `[]` |
| CC | `csa2_banked_word_scale_gather.call-done` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387` | 0.20 | `null` | `[]` |
| CC | `csa2_publish_words_scales.call-done` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529` | 0.20 | `null` | `[]` |
| CC | `csa2_publish_words_scales.call-done.2` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529` | 0.20 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-done` | `call-done` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.18 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.lhs_ref` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 0.17 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-done` | `call-done` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.17 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-start` | `call-start` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.09 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-start` | `call-start` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.09 | `null` | `[]` |
| CC | `sc_topk_direct_b1024_n16384_k512_p1.call-start.1.update` | `async-update` | `empty in trace` | 0.14 | `null` | `[]` |
| CC | `block_topk.call-update` | `async-update` | `empty in trace` | 0.13 | `null` | `[]` |
| CC | `sc_topk_direct_b1024_n16384_k512_p1.call-update` | `async-update` | `empty in trace` | 0.12 | `null` | `[]` |
| CC | `block_topk.call-start` | `call-start` | `...space/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 0.09 | `null` | `[]` |

**Verbatim HLO Custom-Call Shapes (`decode_c256`):**

- **`fp8_paged_mqa_logits_dense.7`** (808.10 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=17.78, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (7): `s32[33]{0:T(128)}`, `s32[192]{0:T(256)}`, `s32[]{:T(128)}`, `f8e4m3fn[192,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[192,32]{1,0:T(8,128)}`, `s32[2002104,128]{1,0:T(8,128)}`, `s32[32,2,512]{2,1,0:T(2,128)}`
  - Outputs (1): `f32[192,131072]{1,0:T(8,128)}`
- **`gmm_v2-g_24-m_18432-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref`** (709.99 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=15.62, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[18432,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[18432,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref`** (3149.82 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=12.60, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[98304,2560]{1,0:T(8,128)(2,1)}`
- **`fp8_paged_mqa_logits_dense.7`** (3738.73 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=7.48, occ_2cores=2); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (7): `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[2002104,128]{1,0:T(8,128)}`, `s32[64,2,512]{2,1,0:T(2,128)}`
  - Outputs (1): `f32[1024,131072]{1,0:T(8,128)}`
- **`gmm_v2-g_24-m_18432-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.69`** (308.03 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=6.78, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[18432,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[18432,5120]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.69`** (1351.45 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=5.41, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_49152-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.47.lhs_ref`** (1327.98 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=5.31, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[49152,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[49152,2560]{1,0:T(8,128)(2,1)}`
- **`csa2.60`** (228.18 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=5.02, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (11): `s32[33]{0:T(128)S(1)}`, `s32[192]{0:T(256)S(1)}`, `s32[192]{0:T(256)S(1)}`, `s32[32,8]{1,0:T(8,128)S(1)}`, `s32[32,2]{1,0:T(8,128)S(1)}`, `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[192,512,128]{2,1,0:T(8,128)}`, `f32[192,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[192,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[192,64,512]{2,1,0:T(8,128)(2,1)}`
- **`csa2.121`** (1115.16 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=4.46, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (11): `s32[65]{0:T(128)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[64,21]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[1024,512,128]{2,1,0:T(8,128)}`, `f32[1024,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[1024,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.6`** (138.12 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=3.04, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[193]{0:T(256)S(1)}`, `s32[768]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[192,32,128]{2,1,0:T(32,128)(4,1)S(1)}`, `f32[192,32]{1,0:T(8,128)S(1)}`, `s32[1622016,128]{1,0:T(8,128)}`
  - Outputs (1): `f32[192,16384]{1,0:T(8,128)}`
- **`gmm_v2-g_8-m_7680-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.4.lhs_ref`** (106.06 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=draft (program_id=17185060871756553211, total_self_ms_2cores=2.33, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[8]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[7680,5120]{1,0:T(8,128)(2,1)}`, `s8[8,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[8,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[7680,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_49152-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.47`** (571.23 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=2.28, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[49152,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[49152,5120]{1,0:T(8,128)(2,1)}`
- **`csa2.68`** (570.51 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=2.28, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (11): `s32[65]{0:T(128)S(1)}`, `s32[512]{0:T(512)S(1)}`, `s32[512]{0:T(512)S(1)}`, `s32[64,13]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[512,512,128]{2,1,0:T(8,128)}`, `f32[512,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[512,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`
- **`write_swa_owned_pages.call-done.24`** (86.17 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=1.90, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[8704]{0:T(1024)}`, `s32[8704,512]{1,0:T(8,128)}`, `s32[8704,512]{1,0:T(8,128)}`, `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
- **`sc_ragged_gather_reduce_v2.call-done.29`** (390.51 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=1.56, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[8]{0:T(128)}`, `s32[98304]{0:T(1024)}`, `s32[98304]{0:T(1024)}`, `u32[98304]{0:T(1024)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `f32[16448,5120]{1,0:T(8,128)}`
  - Outputs (1): `f32[16448,5120]{1,0:T(8,128)}`
- **`csa2.4`** (60.50 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, rank=CC, module=draft (program_id=17185060871756553211, total_self_ms_2cores=1.33, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (9): `s32[33]{0:T(128)S(1)}`, `s32[160]{0:T(256)S(1)}`, `s32[160]{0:T(256)S(1)}`, `s32[32,8]{1,0:T(8,128)S(1)}`, `s32[32,2]{1,0:T(8,128)S(1)}`, `bf16[160,64,512]{2,1,0:T(8,128)(2,1)}`, `bf16[268,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[160,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[160,64,512]{2,1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.7`** (619.69 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=1.24, occ_2cores=2); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[1025]{0:T(1024)S(1)}`, `s32[4096]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)S(1)}`, `s32[8650752,128]{1,0:T(8,128)}`
  - Outputs (1): `f32[1024,16384]{1,0:T(8,128)}`
- **`gmm_v2-g_8-m_7680-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.4`** (49.44 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=draft (program_id=17185060871756553211, total_self_ms_2cores=1.09, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[8]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[7680,2560]{1,0:T(8,128)(2,1)}`, `s8[8,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[8,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[7680,5120]{1,0:T(8,128)(2,1)}`
- **`sc_ragged_gather_v2.call-done.23.lhs_ref`** (43.60 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.96, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[3072,5120]{1,0:T(8,128)(2,1)}`, `s32[18432]{0:T(1024)}`
  - Outputs (1): `bf16[18432,5120]{1,0:T(8,128)(2,1)}`
- **`write_swa_owned_pages.call-done.8`** (202.14 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.81, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[17408]{0:T(1024)}`, `s32[17408,512]{1,0:T(8,128)}`, `s32[17408,512]{1,0:T(8,128)}`, `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
- **`write_swa_owned_pages.call-done.14`** (188.53 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.75, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[16896]{0:T(1024)}`, `s32[16896,512]{1,0:T(8,128)}`, `s32[16896,512]{1,0:T(8,128)}`, `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
- **`block_topk.call-done`** (34.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.75, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `f32[192,131072]{1,0:T(8,128)}`, `s32[256]{0:T(256)}`
  - Outputs (2): `s32[192,512]{1,0:T(8,128)}`, `s32[192,2048]{1,0:T(8,128)}`
- **`sc_ragged_gather_v2.call-done.31.lhs_ref`** (168.83 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.68, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[8192,5120]{1,0:T(8,128)(2,1)}`, `s32[49152]{0:T(1024)}`
  - Outputs (1): `bf16[49152,5120]{1,0:T(8,128)(2,1)}`
- **`csa2_banked_word_scale_gather.call-done.2`** (143.28 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.57, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`, `s32[2048,128]{1,0:T(8)L(1024)}`, `f32[2048]{0:T(8)L(1024)}`, `s32[262144]{0:T(8)L(1024)}`
  - Outputs (2): `s32[262144,128]{1,0:T(8)L(1024)}`, `f32[262144]{0:T(8)L(1024)}`
- **`sc_ragged_gather_reduce_v2.call-done.23`** (18.80 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.41, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[8]{0:T(128)}`, `s32[18432]{0:T(1024)}`, `s32[18432]{0:T(1024)}`, `u32[18432]{0:T(1024)}`, `bf16[18432,5120]{1,0:T(8,128)(2,1)}`, `f32[3136,5120]{1,0:T(8,128)}`
  - Outputs (1): `f32[3136,5120]{1,0:T(8,128)}`
- **`write_swa_owned_pages.call-done.2`** (18.05 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=draft_kv (program_id=4736592489305908043, total_self_ms_2cores=0.40, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[512]{0:T(512)}`, `s32[512,512]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)}`, `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
- **`sc_ragged_gather_reduce_v2.call-done.9`** (83.84 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.34, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[8]{0:T(128)}`, `s32[49152]{0:T(1024)}`, `s32[49152]{0:T(1024)}`, `u32[49152]{0:T(1024)}`, `bf16[49152,5120]{1,0:T(8,128)(2,1)}`, `f32[8256,5120]{1,0:T(8,128)}`
  - Outputs (1): `f32[8256,5120]{1,0:T(8,128)}`
- **`block_topk.call-done`** (124.70 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.25, occ_2cores=2); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `f32[1024,131072]{1,0:T(8,128)}`, `s32[1024]{0:T(1024)}`
  - Outputs (2): `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,2048]{1,0:T(8,128)}`
- **`rope.119`** (61.01 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.24, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[1024,512]{1,0:T(8,128)(2,1)}`
- **`sc_topk_direct_b192_n16384_k512_p1.call-done.1`** (10.73 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.24, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[3145728]{0:T(1024)}`, `s32[200]{0:T(256)}`
  - Outputs (1): `s32[98304]{0:T(1024)}`
- **`gather_page_ids.8`** (55.60 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.22, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,512]{1,0:T(8,128)S(1)}`
  - Outputs (1): `s32[1024,512]{1,0:T(8,128)}`
- **`sc_ragged_gather_v2.call-done.lhs_ref`** (52.83 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.21, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[8192,5120]{1,0:T(8,128)(2,1)}`, `s32[49152]{0:T(1024)}`
  - Outputs (1): `bf16[49152,5120]{1,0:T(8,128)(2,1)}`
- **`rope.147.q_hbm`** (44.18 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.18, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[512]{0:T(512)S(1)}`, `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`
- **`rope.104`** (6.30 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.14, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[192]{0:T(256)S(1)}`, `bf16[192,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[192,512]{1,0:T(8,128)(2,1)}`
- **`gather_page_ids.8`** (27.96 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.11, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[512,512]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)S(1)}`
  - Outputs (1): `s32[512,512]{1,0:T(8,128)}`
- **`rope.10.q_hbm`** (4.98 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=draft (program_id=17185060871756553211, total_self_ms_2cores=0.11, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[160]{0:T(256)S(1)}`, `bf16[160,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[160,64,512]{2,1,0:T(8,128)(2,1)}`
- **`sc_ragged_gather_v2.call-done.23.lhs_ref`** (26.99 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.11, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[16384,5120]{1,0:T(8,128)(2,1)}`, `s32[98304]{0:T(1024)}`
  - Outputs (1): `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`decode_swa_sort_pack.3`** (4.77 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/decode_preparation.py:111`, rank=CC, module=draft_kv (program_id=4736592489305908043, total_self_ms_2cores=0.10, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[1,192]{1,0:T(1,128)S(1)}`, `bf16[192,512]{1,0:T(8,128)(2,1)}`
  - Outputs (3): `s32[512,1]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)}`
- **`write_packed_fp8_pages.6`** (4.02 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.09, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[257]{0:T(512)S(1)}`, `s32[257]{0:T(512)S(1)}`, `s32[257]{0:T(512)S(1)}`, `s32[192]{0:T(256)S(1)}`, `s32[33,256]{1,0:T(8,128)}`, `s32[27807,40,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[27807,40,128]{2,1,0:T(8,128)}`
- **`dsv41_main_records_matrix.14`** (3.25 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/decode_preparation.py:111`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.07, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[192,512]{1,0:T(8,128)S(1)}`, `s32[32,512]{1,0:T(8,128)S(1)}`, `s32[33]{0:T(128)S(1)}`
  - Outputs (2): `s32[192,512]{1,0:T(8,128)}`, `s32[1,192]{1,0:T(1,128)}`
- **`sc_ragged_gather_reduce_v2.call-start.39`** (3.02 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.07, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[8]{0:T(128)}`, `s32[18432]{0:T(1024)}`, `s32[18432]{0:T(1024)}`, `u32[18432]{0:T(1024)}`, `bf16[18432,5120]{1,0:T(8,128)(2,1)}`, `f32[3136,5120]{1,0:T(8,128)}`
  - Outputs (1): `f32[3136,5120]{1,0:T(8,128)}`
- **`rope.4.refs_1_`** (2.76 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=draft_kv (program_id=4736592489305908043, total_self_ms_2cores=0.06, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[192]{0:T(256)S(1)}`, `bf16[192,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[192,512]{1,0:T(8,128)(2,1)}`
- **`hc_split_sinkhorn_pallas.103`** (2.76 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.06, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.6`** (2.28 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, rank=CC, module=draft (program_id=17185060871756553211, total_self_ms_2cores=0.05, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`sc_topk_direct_b1024_n16384_k512_p1.call-done.1`** (22.01 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.04, occ_2cores=2); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[16777216]{0:T(1024)}`, `s32[1032]{0:T(1024)}`
  - Outputs (1): `s32[524288]{0:T(1024)}`
- **`add.40`** (1.03 µs/call, source `/sgl-workspace/sglang/sglang_tpu/experimental/speculative/spec_ops.py:867`, rank=CC, module=argmax (program_id=1940239064976098249, total_self_ms_2cores=0.02, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (1): `s64[32]{0:T(128)}`
  - Outputs (1): `u32[32]{0:T(128)}`
- **`write_packed_fp8_pages.7`** (3.20 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.01, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[33,1024]{1,0:T(8,128)}`, `s32[27807,72,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[27807,72,128]{2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.133`** (3.03 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.01, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.142`** (2.33 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.01, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`write_packed_fp8_pages.7`** (2.20 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.01, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[513]{0:T(1024)}`, `s32[513]{0:T(1024)}`, `s32[513]{0:T(1024)}`, `s32[512]{0:T(512)}`, `s32[33,512]{1,0:T(8,128)}`, `s32[27807,72,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[27807,72,128]{2,1,0:T(8,128)}`
- **`csa2_publish_words_scales.call-done.3`** (0.19 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[512]{0:T(8)L(512)}`, `s32[512,128]{1,0:T(8)L(1024)}`, `f32[512]{0:T(8)L(512)}`, `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
  - Outputs (2): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
- **`write_swa_owned_pages.call-done`** (0.19 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=draft (program_id=17185060871756553211, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[512]{0:T(512)}`, `s32[512,512]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)}`, `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
- **`paged_mqa_candidate_gather_direct.call-done`** (0.18 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[6144,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[1622016,128]{1,0:T(8,128)}`
- **`sc_ragged_gather_v2.call-done.2`** (0.18 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=draft (program_id=17185060871756553211, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[2560,5120]{1,0:T(8,128)(2,1)}`, `s32[8192]{0:T(1024)}`
  - Outputs (1): `bf16[8192,5120]{1,0:T(8,128)(2,1)}`
- **`csa2_banked_word_scale_gather.call-done.10`** (0.18 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`, `s32[2048,128]{1,0:T(8)L(1024)}`, `f32[2048]{0:T(8)L(1024)}`, `s32[65536]{0:T(8)L(1024)}`
  - Outputs (2): `s32[65536,128]{1,0:T(8)L(1024)}`, `f32[65536]{0:T(8)L(1024)}`
- **`sc_ragged_gather_v2.call-done.lhs_ref`** (0.17 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[3072,5120]{1,0:T(8,128)(2,1)}`, `s32[18432]{0:T(1024)}`
  - Outputs (1): `bf16[18432,5120]{1,0:T(8,128)(2,1)}`
- **`sc_ragged_gather_reduce_v2.call-done.2`** (0.17 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52`, rank=CC, module=draft (program_id=17185060871756553211, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[8]{0:T(128)}`, `s32[7680]{0:T(1024)}`, `s32[7680]{0:T(1024)}`, `u32[7680]{0:T(1024)}`, `bf16[7680,5120]{1,0:T(8,128)(2,1)}`, `f32[2624,5120]{1,0:T(8,128)}`
  - Outputs (1): `f32[2624,5120]{1,0:T(8,128)}`
- **`block_topk.call-update`** (0.12 µs/call, source `empty in trace`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `f32[192,131072]{1,0:T(8,128)}`, `s32[256]{0:T(256)}`
  - Outputs (2): `s32[192,512]{1,0:T(8,128)}`, `s32[192,2048]{1,0:T(8,128)}`
- **`sc_topk_direct_b192_n16384_k512_p1.call-start.1.update`** (0.12 µs/call, source `empty in trace`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[3145728]{0:T(1024)}`, `s32[200]{0:T(256)}`
  - Outputs (1): `s32[98304]{0:T(1024)}`
- **`sc_topk_direct_b192_n16384_k512_p1.call-update`** (0.12 µs/call, source `empty in trace`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[3145728]{0:T(1024)}`, `s32[200]{0:T(256)}`
  - Outputs (1): `s32[98304]{0:T(1024)}`
- **`block_topk.call-start`** (0.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `f32[192,131072]{1,0:T(8,128)}`, `s32[256]{0:T(256)}`
  - Outputs (2): `s32[192,512]{1,0:T(8,128)}`, `s32[192,2048]{1,0:T(8,128)}`
- **`paged_mqa_candidate_gather_direct.call-start`** (0.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=verify (program_id=12772604054564080228, total_self_ms_2cores=0.00, occ_2cores=22); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[6144,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[1622016,128]{1,0:T(8,128)}`
- **`csa2_banked_word_scale_gather.call-done`** (0.20 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`, `s32[2048,128]{1,0:T(8)L(1024)}`, `f32[2048]{0:T(8)L(1024)}`, `s32[65536]{0:T(8)L(1024)}`
  - Outputs (2): `s32[65536,128]{1,0:T(8)L(1024)}`, `f32[65536]{0:T(8)L(1024)}`
- **`csa2_publish_words_scales.call-done`** (0.20 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.00, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[512]{0:T(8)L(512)}`, `s32[512,128]{1,0:T(8)L(1024)}`, `f32[512]{0:T(8)L(512)}`, `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
  - Outputs (2): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
- **`csa2_publish_words_scales.call-done.2`** (0.20 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[1024]{0:T(8)L(1024)}`, `s32[1024,128]{1,0:T(8)L(1024)}`, `f32[1024]{0:T(8)L(1024)}`, `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
  - Outputs (2): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
- **`paged_mqa_candidate_gather_direct.call-done`** (0.18 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[32768,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[8650752,128]{1,0:T(8,128)}`
- **`sc_ragged_gather_v2.call-done.lhs_ref`** (0.17 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[16384,5120]{1,0:T(8,128)(2,1)}`, `s32[98304]{0:T(1024)}`
  - Outputs (1): `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`paged_mqa_candidate_gather_direct.call-done`** (0.17 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.00, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[16384,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[4325376,128]{1,0:T(8,128)}`
- **`paged_mqa_candidate_gather_direct.call-start`** (0.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=extend512 (program_id=8271359093187044275, total_self_ms_2cores=0.00, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[16384,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[4325376,128]{1,0:T(8,128)}`
- **`paged_mqa_candidate_gather_direct.call-start`** (0.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=4); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[32768,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[8650752,128]{1,0:T(8,128)}`
- **`sc_topk_direct_b1024_n16384_k512_p1.call-start.1.update`** (0.14 µs/call, source `empty in trace`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=2); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[16777216]{0:T(1024)}`, `s32[1032]{0:T(1024)}`
  - Outputs (1): `s32[524288]{0:T(1024)}`
- **`block_topk.call-update`** (0.13 µs/call, source `empty in trace`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=2); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `f32[1024,131072]{1,0:T(8,128)}`, `s32[1024]{0:T(1024)}`
  - Outputs (2): `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,2048]{1,0:T(8,128)}`
- **`sc_topk_direct_b1024_n16384_k512_p1.call-update`** (0.12 µs/call, source `empty in trace`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=2); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[16777216]{0:T(1024)}`, `s32[1032]{0:T(1024)}`
  - Outputs (1): `s32[524288]{0:T(1024)}`
- **`block_topk.call-start`** (0.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=2); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `f32[1024,131072]{1,0:T(8,128)}`, `s32[1024]{0:T(1024)}`
  - Outputs (2): `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,2048]{1,0:T(8,128)}`

### 8.3 `prefill_32k` (`42` ops: Top 25 by `get_hlo_stats` self time + all distinct Pallas/SparseCore custom calls)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `distributed_all_reduce.212` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14283.59 | `null` | `[]` |
| #2 | `distributed_all_reduce.219` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10962.15 | `null` | `[]` |
| #3 | `distributed_all_reduce.211` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10580.68 | `null` | `[]` |
| #4 | `distributed_all_reduce.216` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10408.14 | `null` | `[]` |
| #5 | `distributed_all_reduce.247` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10317.56 | `null` | `[]` |
| #6 | `distributed_all_reduce.253` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10294.84 | `null` | `[]` |
| #7 | `distributed_all_reduce.244` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10250.93 | `null` | `[]` |
| #8 | `distributed_all_gather_into_tensor.94` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 10231.29 | `null` | `[]` |
| #9 | `distributed_all_gather_into_tensor.88` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 10223.56 | `null` | `[]` |
| #10 | `distributed_all_gather_into_tensor.100` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 10208.73 | `null` | `[]` |
| #11 | `distributed_all_reduce.231` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10192.39 | `null` | `[]` |
| #12 | `distributed_all_reduce.226` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10172.53 | `null` | `[]` |
| #13 | `distributed_all_reduce.268` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10148.00 | `null` | `[]` |
| #14 | `distributed_all_reduce.267` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10017.50 | `null` | `[]` |
| #15 | `distributed_all_reduce.239` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9972.25 | `null` | `[]` |
| #16 | `distributed_all_reduce.238` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9922.08 | `null` | `[]` |
| #17 | `distributed_all_reduce.254` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9897.71 | `null` | `[]` |
| #18 | `distributed_all_reduce.217` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9813.96 | `null` | `[]` |
| #19 | `distributed_all_reduce.273` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9684.93 | `null` | `[]` |
| #20 | `distributed_all_reduce.237` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9630.46 | `null` | `[]` |
| #21 | `distributed_all_reduce.230` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9562.79 | `null` | `[]` |
| #22 | `distributed_all_reduce.232` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9318.40 | `null` | `[]` |
| #23 | `distributed_all_gather_into_tensor.106` | `all-gather` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:4387` | 8962.99 | `null` | `[]` |
| #24 | `distributed_all_reduce.210` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9336.58 | `null` | `[]` |
| #25 | `distributed_all_reduce.240` | `all-reduce` | `...thon3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8224.34 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.47.lhs_ref` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 2465.13 | `null` | `[]` |
| CC | `csa2.121` | `custom-call` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 1110.70 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.47` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 1057.70 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done.8` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 201.02 | `null` | `[]` |
| CC | `sc_ragged_gather_reduce_v2.call-done.29` | `call-done` | `...ce/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52` | 141.73 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 55.51 | `null` | `[]` |
| CC | `rope.4` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 41.18 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.23.lhs_ref` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 28.84 | `null` | `[]` |
| CC | `write_swa_owned_pages.call-done.1` | `call-done` | `...ce/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176` | 26.15 | `null` | `[]` |
| CC | `rope.105.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 19.20 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.117` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.91 | `null` | `[]` |
| CC | `write_packed_fp8_pages.4` | `custom-call` | `...kspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 1.66 | `null` | `[]` |
| CC | `csa2_banked_word_scale_gather.call-done.32` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387` | 0.20 | `null` | `[]` |
| CC | `csa2_publish_words_scales.call-done.2` | `call-done` | `...e/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529` | 0.19 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-done` | `call-done` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.19 | `null` | `[]` |
| CC | `sc_ragged_gather_v2.call-done.lhs_ref` | `call-done` | `.../sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267` | 0.17 | `null` | `[]` |
| CC | `paged_mqa_candidate_gather_direct.call-start` | `call-start` | `...pu/models/deepseek_v41/kernels/index_candidates/candidates.py:829` | 0.09 | `null` | `[]` |

**Verbatim HLO Custom-Call Shapes (`prefill_32k`):**

- **`gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.47.lhs_ref`** (2465.13 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=78.88, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs (1): `bf16[98304,2560]{1,0:T(8,128)(2,1)}`
- **`csa2.121`** (1110.70 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=35.54, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (11): `s32[65]{0:T(128)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[64,21]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[1024,512,128]{2,1,0:T(8,128)}`, `f32[1024,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[1024,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs (1): `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.47`** (1057.70 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=33.85, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs (1): `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`write_swa_owned_pages.call-done.8`** (201.02 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=6.43, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[17408]{0:T(1024)}`, `s32[17408,512]{1,0:T(8,128)}`, `s32[17408,512]{1,0:T(8,128)}`, `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[104,256,512]{2,1,0:T(8,128)(2,1)}`
- **`sc_ragged_gather_reduce_v2.call-done.29`** (141.73 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/core_map_helper.py:52`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=4.54, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[8]{0:T(128)}`, `s32[98304]{0:T(1024)}`, `s32[98304]{0:T(1024)}`, `u32[98304]{0:T(1024)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `f32[16448,5120]{1,0:T(8,128)}`
  - Outputs (1): `f32[16448,5120]{1,0:T(8,128)}`
- **`gather_page_ids.8`** (55.51 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=1.78, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (2): `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,512]{1,0:T(8,128)S(1)}`
  - Outputs (1): `s32[1024,512]{1,0:T(8,128)}`
- **`rope.4`** (41.18 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=draft_kv (program_id=16729624475952994844, total_self_ms_2cores=1.32, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[1024,512]{1,0:T(8,128)(2,1)}`
- **`sc_ragged_gather_v2.call-done.23.lhs_ref`** (28.84 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.92, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[16384,5120]{1,0:T(8,128)(2,1)}`, `s32[98304]{0:T(1024)}`
  - Outputs (1): `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`write_swa_owned_pages.call-done.1`** (26.15 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/paged_swa.py:176`, rank=CC, module=draft_kv (program_id=16729624475952994844, total_self_ms_2cores=0.84, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1024]{0:T(1024)}`, `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,512]{1,0:T(8,128)}`, `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
  - Outputs (1): `bf16[67,256,512]{2,1,0:T(8,128)(2,1)}`
- **`rope.105.q_hbm`** (19.20 µs/call, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.61, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs (1): `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`hc_split_sinkhorn_pallas.117`** (2.91 µs/call, source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.09, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs (1): `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`write_packed_fp8_pages.4`** (1.66 µs/call, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.05, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (6): `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[33,1024]{1,0:T(8,128)}`, `s32[27807,40,128]{2,1,0:T(8,128)}`
  - Outputs (1): `s32[27807,40,128]{2,1,0:T(8,128)}`
- **`csa2_banked_word_scale_gather.call-done.32`** (0.20 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:387`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.01, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`, `s32[2048,128]{1,0:T(8)L(1024)}`, `f32[2048]{0:T(8)L(1024)}`, `s32[65536]{0:T(8)L(1024)}`
  - Outputs (2): `s32[65536,128]{1,0:T(8)L(1024)}`, `f32[65536]{0:T(8)L(1024)}`
- **`csa2_publish_words_scales.call-done.2`** (0.19 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/cache.py:529`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.01, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (5): `s32[1024]{0:T(8)L(1024)}`, `s32[1024,128]{1,0:T(8)L(1024)}`, `f32[1024]{0:T(8)L(1024)}`, `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
  - Outputs (2): `s32[3559296,128]{1,0:T(8)L(1024)}`, `f32[28474368]{0:T(8)L(1024)}`
- **`paged_mqa_candidate_gather_direct.call-done`** (0.19 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.01, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[32768,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[8650752,128]{1,0:T(8,128)}`
- **`sc_ragged_gather_v2.call-done.lhs_ref`** (0.17 µs/call, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/sparse_core/ragged_gather_v2.py:267`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.01, occ_2cores=30); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (4): `s32[1]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[16384,5120]{1,0:T(8,128)(2,1)}`, `s32[98304]{0:T(1024)}`
  - Outputs (1): `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`paged_mqa_candidate_gather_direct.call-start`** (0.09 µs/call, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/candidates.py:829`, rank=CC, module=extend1k (program_id=12543999549235474598, total_self_ms_2cores=0.00, occ_2cores=32); source_file omitted (remote container path; offline archived trace without live server))
  - Operands (3): `s32[2002104,128]{1,0:T(8,128)}`, `s32[32768,128]{1,0:T(8,128)}`, `s32[8]{0:T(128)}`
  - Outputs (1): `s32[8650752,128]{1,0:T(8,128)}`

---

## 9. Saved Tool Artifacts Inventory

All raw XProf CLI JSONs, DuckDB Events DB query results, exported HLO module texts, and the schema-validated `profiling-result` JSON are archived under `<xprof-artifacts>/`:
- `sglang_v5p16_optimized_champion_xprof.md` (this report)
- `sglang_v5p16_optimized_champion_xprof.md` (complete `profiling-result` JSON)
- `breakdown_reconciled.json`, `hot_ops_clean.json`
- `decode_c16/`, `decode_c256/`, `prefill_32k/`: `inspect_capture.json`, `get_kpi_metrics.json`, `get_overview.json`, `get_roofline_model.json`, `get_memory_profile.json`, `get_step_trace.json`, `get_kernel_utilization.json`, `get_llo_analysis.json`, `get_hlo_stats_full.json`, `get_top_hlo_ops.json`, `list_hlo_modules.json`, `events_db_info.json`, `analyze_async_overlap_xplane.json`, `analyze_async_overlap_edb.json`, `q_*.json`, and `hlo_*.txt`.

