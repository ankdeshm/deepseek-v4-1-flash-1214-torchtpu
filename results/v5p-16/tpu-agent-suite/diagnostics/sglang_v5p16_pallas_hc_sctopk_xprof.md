# DeepSeek-V4.1-Flash-1214 on sglang-torchtpu Pallas+SC (k=1) (`v5p-16`, `DP16/EP16`): Post-Optimization XProf Diagnostics & Before-vs-After Attribution Report

**Profiler:** `xprof 2.24.4` (run via `python3 -m xprof.cli.xprof_cli`)  
**Configuration Analyzed:** SGLang Pallas+SC (k=1) (`INT8_DENSE=1` + `INT8_MOE=1` + `HC_PALLAS=1` + `SC_TOPK=1`, non-speculative, Radix Cache ON, `2x2x4` Cloud TPU `v5p-16`, `DP=16, EP=16, TP=1`)  
**Baseline Compared:** SGLang Prefix Cache (Radix) (`sglang_v5p16_prefix_cache_xprof.md` / `.json`) & Analytic TPU v5p Roofline SoL (`deepseek_v41_flash_v5p_roofline.md`)  
**Run Namespace:** `<session-run-id>`  
**Artifact Note:** Both the requested `report_path` and companion JSON path under `results/v5p-16/tpu-agent-suite/diagnostics/` escaped this session run's artifacts root (`<run-artifacts>/`). Per the artifact-root contract, this report, the companion JSON (`sglang_v5p16_pallas_hc_sctopk_xprof.md`), and all raw XProf tool outputs are written under `<xprof-artifacts>/`.

---

## 1. Headline Summary: Measured Pallas+SC (k=1) vs. Baseline Prefix Cache (Radix) vs. Modelled Roofline SoL

All three existing single-host XProf traces (`tpu-host0`, Chip 0 = `1/16` of the `v5p-16` slice) were read in full (`42.43 s`, `105.75 s`, and `70.20 s` Stage-1 read durations). Every number below strictly separates **measured** XProf values from **modelled** TPU v5p Speed-of-Light (SoL) ceilings and **inferred** root causes.

### 1.1 End-to-End Before-vs-After Summary (`Prefix Cache (Radix)` → `Pallas+SC (k=1)`)

| Metric | `decode_c16` Prefix Cache (Radix) | `decode_c16` Pallas+SC (k=1) | Delta / Speedup | `decode_c256` Pallas+SC (k=1) (Steady DECODE*) | `prefill_32k` Prefix Cache (Radix) (1K chunk) | `prefill_32k` Pallas+SC (k=1) (1K chunk) | Delta / Speedup |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| **Captured Phase** | 15 `DECODE bs=1` | 15 `DECODE bs=1` | Same | **13 `DECODE bs=16`** (+2 tail EXTEND) | 8 steady `EXTEND 1K` | 14 steady `EXTEND 1K` | Same |
| **Forward XLA Module (`TPU:0`)** | `63.92 ms` | **`24.22 ms`** (`24.05 ms` `#2..15`) | **`-39.70 ms` (`2.64×`)** | **`35.16 ms`** (`35.06 ms` `#5..15`) | `1,343.75 ms` | **`690.77 ms`** | **`-652.98 ms` (`1.95×`)** |
| **Sum `XLA Ops` Self-Time (`TPU:0`)** | `62.93 ms` | **`23.44 ms`** | **`-39.49 ms` (`2.68×`)** | **`34.38 ms`** | `1,339.97 ms` | **`685.54 ms`** | **`-654.43 ms` (`1.95×`)** |
| **Intra-Forward Bubble (`barrier-cores`)** | `1.00 ms` (`0.47 ms`) | `0.78 ms` (`0.51 ms`; `0.33 ms` `#2..15`) | `-0.22 ms` | `0.77 ms` (`0.49 ms`; `0.38 ms` `#5..15`) | `3.77 ms` (`3.36 ms`) | `5.23 ms` (`4.78 ms`) | `+1.46 ms` |
| **Inter-Step Host Gap** | `6.15 ms` | `6.02 ms` | `-0.13 ms` (flat!) | `6.20 ms` (`#5..15`; `7.02 ms` all 13) | `12.77 ms` | `11.45 ms` | `-1.32 ms` |
| **Total Wall-Clock Step Time** | `70.09 ms` | **`30.24 ms`** (`30.07 ms` `#2..15`) | **`-39.85 ms` (`2.32×`)** | **`41.36 ms`** (`41.24 ms` `#5..15`) | `1,356.04 ms` | **`702.22 ms`** | **`-653.82 ms` (`1.93×`)** |
| **Effective Slice Throughput / 32K TTFT** | `228 tok/s` | **`529 tok/s`** | **`2.32×`** | **`6,208 tok/s`** (`388 tok/s/chip`)** | `43.4 s` / `6,041 tok/s` (8 active) | **`22.5 s` / `11,666 tok/s`** (`23,331` @ 16 active) | **`1.93×`** |
| **Roofline SoL Ceiling (Modelled)** | `3.94 ms` active / `9.84 ms` static | `3.94 ms` active / `9.84 ms` static | `7.7×` active (`3.1×` static) gap | `10.93 ms` FP8 KV / `11.01 ms` BF16 KV (`3.75×` gap) | `135.3 ms` 40L / `67.4 ms` 20L | `135.3 ms` 40L / `67.4 ms` 20L (INT8 20L: `50.3 ms`) | `5.2×` 40L (`10.4×` 20L) gap |
| **`duty_cycle_percent` (`get_kpi_metrics`)** | `"84.4%"` | `"77.3%"` | `-7.1 pp` (Amdahl host gap) | `"83.1%"` (whole mixed session) | `"95.4%"` | `"93.3%"` | `-2.1 pp` |
| **`mxu_utilization_percent` (HW counters)** | `null` (`unavailable`) | `null` (`unavailable`) | Counters absent | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | Counters absent |
| **XLA `compute_efficiency_percent` (lower bound)** | `"7.41%"` | **`"11.85%"`** | **`+4.44 pp` (`1.60×`)** | `"44.41%"` (mixed session) | `"49.25%"` | **`"62.62%"`** | **`+13.37 pp` (`1.27×`)** |
| **XLA `roofline_utilization` (lower bound)** | `"75.50%"` (HBM) | **`"87.31%"` (HBM)** | **`+11.81 pp`** | `"44.41%"` (Compute, mixed) | `"49.25%"` (Compute) | **`"62.62%"` (Compute)** | **`+13.37 pp`** |
| **XLA `hbm_bw_gibs` / Util (per core)** | `971.97` (`75.50%`) | **`1,124.10` (`87.31%`)** | **`+15.6%`** | `486.21` (`37.76%`, mixed) | `423.80` (`32.92%`) | `362.28` (`28.14%`) | Compute-bound |
| **`peak_hbm_gib` (`get_kpi_metrics`)** | `78.47 GiB` | **`62.66 GiB`** | `-15.81 GiB` | **`62.80 GiB`** | `78.62 GiB` | **`62.80 GiB`** | `-15.82 GiB` |

*\*Prefix Cache (Radix) `decode_c256` captured 6 EXTEND steps (`1,282.67 ms` fwd / `1,411.21 ms` wall) and **0 decode steps**. Pallas+SC (k=1) `decode_c256` captured **2 tail EXTEND steps + 13 genuine steady-state `DECODE bs=16` (`c=256`) steps** (`35.16 ms` fwd / `41.36 ms` wall; **`41.24 ms`** steady on `#5..#15`, **`2.36×` faster** than Prefix Cache (Radix)'s benchmarked `97.2 ms` decode step).*

### 1.2 Critical Findings on Each Requested Item

1. **`decode_c256` Phase Verdict — MIXED Capture with 13 Real Steady-State `DECODE bs=16` (`c=256`) Steps:**
   - **Step #1 (`105.24..781.54 ms`, `676.30 ms`):** `step[EXTEND bs=1 toks=516]` padded into the `1,024`-token bucket (`tt_jit_async_traverse_and_compile_compile_mlir_as_strided(9441092830140114386)`, identical HLO module to `prefill_32k`).
   - **Step #2 (`862.17..1216.57 ms`, `354.41 ms`, preceded by an `80.63 ms` host gap and `11.33 ms` `barrier-cores`):** Transition step running the `512`-token extend bucket (`tt_jit_async_traverse_and_compile_compile_mlir_as_strided(3960344208368601907)`, `m=49,152`, `bf16[8192, 5120]` collectives, `csa2` `bf16[512, 64, 512]`). Five live `PJRT_Client_Compile` events totaling **`164.35 ms`** occurred before steps #1–#2 (`34.4 ms`, `41.8 ms`, `806.6 ms`, `809.9 ms`, `814.1 ms` — down from `690.68 ms` across 21 compiles in Prefix Cache (Radix)).
   - **Steps #3..#15 (13 steps, `1238.56..1779.82 ms`):** **100% genuine steady-state `step[DECODE bs=16]` (`c=256` slice-wide)** running `tt_jit_logits_processor_L1494C0__get_logits_to_copy(12302844940552520130)` (`bf16[256, 5120]` collectives, `m=1,536` `gmm_v2`, `bf16[16, 64, 512]` `csa2`, **zero** `PJRT_Client_Compile` calls!). Averaging **`35.156 ms`** forward (`34.477–35.795 ms`), and on rock-steady steps `#5..#15` (`n=11`, after transition gaps on `#3`–`#4`), **`35.056 ms` fwd + `6.181 ms` host gap = `41.237 ms` wall (`6,208 tok/s` slice)**!
   - Because the 2 EXTEND steps (`1,030.7 ms`) make up 69% of `decode_c256`'s device span, whole-session XProf KPI/roofline tools (`roofline_utilization="44.41%"`, `bound_by="Compute"`) are prefill-weighted; all steady-state `c=256` decode attributions below are strictly isolated to the 13 `DECODE bs=16` steps via `Events` DB.

2. **Exact Before-vs-After Attribution of All Four Pallas+SC (k=1) Optimizations:**

| Optimization | Baseline Mechanism (`Prefix Cache (Radix)`) | Pallas+SC (k=1) Mechanism (Verified from HLO/Trace) | `decode_c16` (`Prefix Cache (Radix)` → `Pallas+SC (k=1)`) | `decode_c256` Steady DECODE (`Pallas+SC (k=1)`) | `prefill_32k` 1K chunk (`Prefix Cache (Radix)` → `Pallas+SC (k=1)`) | Forensic Hardware Efficiency & Caveat |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **`INT8_DENSE=1`** (210 dense linears: Attn + Shared + Engram) | `fp8_linear.py:410` software `f8e4m3fn→bf16` VPU convert (`~300 GB/s` decode, `~200 TF/s` prefill) | Native `s8×s8→s32` INT8 MXU (`fp8_linear.py:47`) + dynamic INT8 quant (`:435–437`) + XLA MSA VMEM weight prefetch (`S(1)`) | **`14.44 ms` → `1.43 ms`** explicit (`2.23 ms` incl. `0.80 ms` exposed `s8` `copy-done`; **`-12.21 ms`, `6.5×`**) | **`1.83 ms`** explicit (`2.40 ms` incl. `0.58 ms` `s8` `copy-done`) | **`92.07 ms` → `33.65 ms`** (`22.89` matmul + `10.76` quant; **`-58.42 ms`, `2.74×`**) | HBM-resident decode reaches **`2,202–2,487 GB/s` (`80%–90%` of HBM peak)**; Engram linear drops **`0.97 → 0.13 ms` (`7.6×`)**; prefill reaches **`608–849 TOP/s` (`66%–92.5%` of v5p's 918 TOP/s INT8 MXU)**. |
| **`INT8_MOE=1`** (`gmm_v2` + fused SwiGLU + remote AR wait) | FP4 E2M1FN 12-op VPU unpack (`128 µs/expert`, `5.6%` HBM) + unfused `act_None` SwiGLU (`24.8 ms` prefill) | `bf16` LHS × `s8` RHS `gmm_v2` + fused `act_silu_and_mul_clamp_10.0` (`tm=128`) | Local **`5.70 → 1.79 ms` (`3.18×`)**; AR **`14.36 → 4.94 ms` (`2.91×`)**; **Combined `20.06 → 6.73 ms` (`-13.33 ms`, `2.98×`)** | Local **`3.41 ms`**; AR **`7.13 ms`** (`2.70` wire + `4.43` wait); **Combined `10.54 ms`** | Local **`157.54 → 44.87 ms` (`3.51×`)**; SwiGLU **`24.8 → 0.0 ms`**; AR **`541.92 → 260.14 ms` (`-281.8 ms`)**; **Combined `724.3 → 305.0 ms` (`-419.3 ms`)** | Marginal active-expert latency dropped **`4.46×` (`128 → 28.7 µs/expert`, `49.5%` of HBM roofline)**. Note HLO operands are `bf16` LHS × `s8` RHS (`W8A16` interface), and **`~170 ms` EP skew** remains in `prefill_32k` AR from 8 idle DP ranks' dummy tokens. |
| **`HC_PALLAS=1`** (`mHC` Sinkhorn-20 + 4× residual) | `14,080` unfused `~0.9 µs` ops (`deepseek_v4.py:734–735`) incl. `6,080` `M=8` copies (`78×` SoL) | Fused Pallas VMEM kernel **`hc_split_sinkhorn_pallas`** (`/dev/shm/hc_split_sinkhorn_pallas.py:122`, `f32[1,24,8,128]`; *note: actual trace name is `hc_split_sinkhorn_pallas`, not `sglang_hc_sinkhorn_20`*) | Sinkhorn **`11.26 → 0.19 ms`** kernel (`0.73 ms` w/ pad+copy+slice); **All mHC `13.28 → 1.29 ms` (`-11.99 ms`, `10.3×`)** | Sinkhorn **`0.19 ms`** kernel (`0.73 ms` w/ wrapper); **All mHC `1.67 ms`** | Sinkhorn **`3.36 → 0.18 ms`** kernel (`0.47 ms` w/ wrapper); **All mHC `26.99 → 23.34 ms` (`-3.65 ms`)** | Kernel executes in **`2.2–2.6 µs/call` (`0.18–0.19 ms` total)** across all batch sizes. Decode pays `0.53 ms` wrapper padding (`8/16 → 1024`); prefill still spends **`22.87 ms`** in FP32 residual mixing + 79 `hc_fence` copies. |
| **`SC_TOPK=1`** (Indexer Top-K + candidate selection) | `_vpu_topk_exact` VPU bitonic sort (`4× 36.4 ms` `f32[1024,65536]` + `sort.1220` + transposes) | 8-lane SparseCore **`sc_topk_direct_b*_n{16384,65536}_k512_p1`** + **`block_topk`** (`1.73 ms` SC / `1.09 ms` exposed TC in prefill) | Total topk+sel **`0.70 → 0.30 ms`** (`sc_topk+block_topk = 0.06 ms`, TC gather `0.24 ms`) | Total topk+sel **`0.51 ms`** (`sc_topk+block_topk = 0.06 ms`, TC gather `0.45 ms`) | Sort itself **`196.97 → 1.09 ms` TC (`1.73 ms` SC, `>180×`!)**, **NET `~211 → 65.11 ms` (`-146 ms`, `3.24×`)** due to **`62.63 ms` TC post-gather bug!** | **Remaining bottleneck:** SparseCore Top-K itself takes `1.73 ms` SC (`1.09 ms` exposed TC), **but** `sparsecore_topk.py:1467` (`7 × gather_fusion = 50.56 ms`) + `selection.py:64` (`4 × gather_fusion = 12.07 ms`) run 2D scalar `GatherScatterIndicesBitpacked` on TensorCore to re-gather top-512 scores and IDs (`62.63 ms/chunk`). Removing those TC gathers reclaims `~60 ms/chunk`. |

---

## 2. What Ran, Trace Coverage & Profiler Blind Spots

### 2.1 Sessions Read & Exact Captured Steps

| Session | Path Read | File Size | Stage-1 Read Duration | Actual Steps Captured (`Events` DB `XLA Modules` + `sglang::schedul`) |
| :--- | :--- | ---: | ---: | :--- |
| `decode_c16` | `.../xprof/sglang_v5p16_pallas_hc_sctopk/decode_c16` | 112 MiB (`117,178,573 B`) | 42.43 s | 15 complete steady-state `step[DECODE bs=1]` steps (`tt_jit_logits_processor_L1494C0__get_logits_to_copy(3507953856619289196)`); step #1 had `2.98 ms` `barrier-cores` (`26.61 ms`), steps `#2..#15` rock-steady at `24.05 ms` fwd / `30.07 ms` wall |
| `decode_c256` | `.../xprof/sglang_v5p16_pallas_hc_sctopk/decode_c256` | 340 MiB (`356,816,573 B`) | 105.75 s | **MIXED:** 1 `EXTEND` 1,024-tok (`676.30 ms`, mod `9441092830140114386`) + 1 `EXTEND` 512-tok (`354.41 ms`, mod `3960344208368601907`, `11.33 ms` `barrier-cores`, `5` `PJRT_Client_Compile` = `164.35 ms`) + **13 steady-state `DECODE bs=16` (`c=256`) steps** (`35.16 ms` fwd / `41.36 ms` wall; `#5..#15` `35.06 ms` fwd / `41.24 ms` wall, mod `12302844940552520130`, 0 compiles) |
| `prefill_32k` | `.../xprof/sglang_v5p16_pallas_hc_sctopk/prefill_32k` | 254 MiB (`266,041,259 B`) | 70.20 s | 16 `step[EXTEND bs=1 toks=1024]` chunks (`tt_jit_async_traverse_and_compile_compile_mlir_as_strided(9441092830140114386)`): step #1 truncated (`127.18 ms`), step #2 post-gap (`685.69 ms` after `514.86 ms` gap), **14 rock-steady chunks `#3..#16`** (`690.77 ms` fwd / `702.22 ms` wall, `min=689.50, max=692.75 ms`, 0 compiles) |

### 2.2 Device Coverage (Exact Non-Counter Op Occurrences)

All three traces contain a single host (`tpu-host0`) covering **Chip 0 only** (`1/16` of the 16-chip `v5p-16` `DP16/EP16` slice): both Megacore TensorCores (`/device:TPU:0`, `/device:TPU:1`) and all 4 SparseCores (`/device:TPU:0 SparseCore 0/1`, `/device:TPU:1 SparseCore 0/1`), plus `/host:CPU`. Zero hardware performance-counter rows (`VF_CHIP_*`, `*COUNTER*`) exist (`counter_events = 0` verified via `q_device_coverage.json` across every plane and category).

| Trace | `/device:TPU:0` (`XLA Ops`) | `/device:TPU:1` (`XLA Ops`) | `/device:TPU:0 SparseCore 0` (`SC Ops` + `TEC 0`) | `/device:TPU:0 SC 1` (`TEC 0`) | `/device:TPU:1 SC 0` (`TEC 0`) | `/device:TPU:1 SC 1` (`TEC 0`) | Slice Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `decode_c16` | 156,365 | 156,365 | 28,096 (2,970 + 25,126) | 25,111 | 25,111 | 25,111 | **1 / 16 chips** (Chips 1–15 untraced) |
| `decode_c256` | 161,880 | 161,880 | 96,152 (3,242 + 92,910) | 99,782 | 102,072 | 96,735 | **1 / 16 chips** (Chips 1–15 untraced) |
| `prefill_32k` | 211,877 | 211,877 | 650,883 (6,022 + 644,861) | 770,811 | 644,288 | 516,476 | **1 / 16 chips** (Chips 1–15 untraced) |

> **Coverage Caveat:** Because Chips 1–15 are not traced, device-op rankings reflect Chip 0 alone. Collective durations inside `distributed_all_reduce` include barrier wait caused by untraced remote EP ranks whose local `gmm_v2` executes more active experts or receives more padding tokens (proven layer-by-layer in Section 4.3).

### 2.3 What XProf Could Not See (Cost-Model, Counter & Memory Caveats)

1. **MXU Hardware Counters Absent (`mxu_utilization_percent: null`):** Both `get_kpi_metrics` and `get_overview` return `mxu_utilization_status.status = "unavailable"` (`get_kernel_utilization` returned `devices: []`). Measured MXU utilization is **unknown (not measured)** — never read `null` as `0%`. XLA's `compute_efficiency_percent` (`11.85%` / `44.41%` / `62.62%`) is a **cost-model FLOP rate** (lower bound) that excludes opaque Pallas custom calls.
2. **LLO Debug Info Absent (`get_llo_analysis`: `status: "UNAVAILABLE"`, `reason: "LLO_DATA_ABSENT"`):** All three traces lack compile-time LLO debug info, so Pallas kernels (`gmm_v2`, `hc_split_sinkhorn_pallas`, `sc_topk_direct_*`, `block_topk`, `csa2`, `fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`, `rope`) appear as opaque timing blocks without bundle/register/spill schedules. Re-capture with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` (only that flag, exported before `import jax`) if inner LLO schedule analysis is needed.
3. **Opaque Custom Calls Make Cost-Model Roofline a Lower Bound (`flops_provenance: "mixed"`):** `get_roofline_model` flags `has_opaque_custom_calls: true` (`custom_call_share_pct` = `11.34%` in `decode_c16`, `13.21%` in `decode_c256`, `17.44%` in `prefill_32k`; `derived_flops_fraction` = `0.0` / `0.0001` / `0.0`).
4. **No XProf Step Markers (`steptime_ms_average = "0.00"`):** `get_step_trace` returned `NO_DATA` and `get_overview` reported `"0.00"` for `tc_idle_ms_average` and `tc_infeed_ms_average`. All per-step timings are measured directly from `Events` DB (`TPU:0` `XLA Modules` and `XLA Ops`).
5. **Why `peak_hbm_gib` Dropped by `15.8 GiB` (`78.62 → 62.80 GiB`):** Although `INT8_MOE=1` doubles routed expert weight storage from `15.85 GiB` (FP4) to `31.70 GiB` (INT8), HLO operand shapes prove that SGLang shrunk the allocated paged indexer/KV cache pool from `s32[94434, 72, 128]` (`3.48 GiB`) in Prefix Cache (Radix) to `s32[14598, 72, 128]` (`0.54 GiB`, `6.47×` fewer indexer pages) in Pallas+SC (k=1), while heap fragmentation fell from `27.9%` to `17.7%` (`55.57 GiB` heap + `7.23 GiB` stack = `62.80 GiB` out of `95.73 GiB`, `65.6%` util). **KV capacity check:** Verify that the reduced `14,598`-page cache pool still sustains target long-context concurrency under `INT8_MOE=1`.

---

## 3. Requested KPI Fields & Roofline / HBM Memory Profile (Exact Verbatim Tool Outputs)

| Requested Field | `decode_c16` (`Prefix Cache (Radix)` → `Pallas+SC (k=1)`) | `decode_c256` (`Pallas+SC (k=1)` mixed session) | `prefill_32k` (`Prefix Cache (Radix)` → `Pallas+SC (k=1)`) | Source Tool | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `duty_cycle_percent` | `"84.4%"` → **`"77.3%"`** | **`"83.1%"`** | `"95.4%"` → **`"93.3%"`** | `get_kpi_metrics` | Drop in `decode_c16` is Amdahl's law (fixed `6.02 ms` host gap over `2.64×` faster device forward) |
| `mxu_utilization_percent` | `null` → **`null`** (`unavailable`) | **`null`** (`unavailable`) | `null` → **`null`** (`unavailable`) | `get_kpi_metrics` | HW perf counters absent; unknown, not 0% |
| `roofline_utilization` | `"75.50%"` → **`"87.31%"`** | **`"44.41%"`** (mixed) | `"49.25%"` → **`"62.62%"`** | `get_kpi_metrics` | Lower bound (`flops_provenance="mixed"`, opaque custom calls) |
| `peak_hbm_gib` | `78.47` → **`62.66` GiB** | **`62.80` GiB** | `78.62` → **`62.80` GiB** | `get_kpi_metrics` | Out of `95.73 GiB` (`65.45%–65.60%` util, `17.7%–18.1%` frag) |
| `tc_idle_ms_average` | `"0.00"` → **`"0.00"` ms** | **`"0.00"` ms** | `"0.00"` → **`"0.00"` ms** | `get_overview` | No step markers; actual Events DB host gap + `barrier-cores` = `6.53 ms` / `6.69 ms` (steady decode) / `16.23 ms` |
| `sc_idle_ms_average` | `null` → **`null`** | **`null`** | `null` → **`null`** | `none` | Not emitted; SC0 busy `32.74 ms` / `77.79 ms` / `563.55 ms` (`99.4%–99.9%` concurrent with TC) |
| `tc_infeed_ms_average` | `"0.00"` → **`"0.00"` ms** | **`"0.00"` ms** | `"0.00"` → **`"0.00"` ms** | `get_overview` | No step markers; serving inputs use host H2D copies, not XLA infeed |

**XProf Roofline Model Context (`get_roofline_model`, per-core `TPU v5` `megacore=1.0`, `peak_flop_rate=236,700 GFLOP/s/core`, `peak_hbm_bw_gibs=1,287.45 GiB/s/core`, `hbm_ridge_point=171.225 FLOP/B`):**
- `decode_c16`: `bound_by = "HBM"`, `bottleneck_OI = 23.24 FLOP/B` (`OI = 14.61`), `hbm_bw = 1,124.10 GiB/s/core` (**`87.31%`** vs `75.50%` in Prefix Cache (Radix)), `measured_flop_rate = 28,053 GFLOP/s/core` (`compute_efficiency = 11.85%` vs `7.41%` in Prefix Cache (Radix)).
- `decode_c256` (whole mixed session): `bound_by = "Compute"`, `OI = 126.54 FLOP/B`, `hbm_bw = 486.21 GiB/s/core` (`37.76%`), `measured_flop_rate = 105,116 GFLOP/s/core` (`compute_efficiency = 44.41%`).
- `prefill_32k`: `bound_by = "Compute"`, `OI = 239.17 FLOP/B` (up from `138.80` in Prefix Cache (Radix) — decisively above the `171.23` ridge!), `hbm_bw = 362.28 GiB/s/core` (`28.14%`), `measured_flop_rate = 148,231 GFLOP/s/core` (**`compute_efficiency = 62.62%`** vs `49.25%` in Prefix Cache (Radix)).

---

## 4. Exact 100%-Reconciled Per-Step Millisecond Breakdown & Optimization Forensics

### 4.1 Complete 100%-Reconciled Per-Step Breakdown (`Events` DB on `TPU:0`, Prefix Cache (Radix) vs. Pallas+SC (k=1))

Steady-state averages strictly exclude truncated or transition outliers (`decode_c16`: `n=15` steps `#1..#15`; `decode_c256` steady decode: `n=13` `DECODE bs=16` steps `#3..#15` with steady host gap from `#5..#15`; `prefill_32k`: `n=14` clean `1,024`-tok chunks `#3..#16`):

| Component | `decode_c16` Prefix Cache (Radix) | `decode_c16` Pallas+SC (k=1) (`% wall`) | `decode_c256` Pallas+SC (k=1) Steady DECODE (`% wall`) | `decode_c256` Pallas+SC (k=1) EXTEND #1 / #2 (`1K` / `512`) | `prefill_32k` Prefix Cache (Radix) | `prefill_32k` Pallas+SC (k=1) (`% wall`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Collectives: `distributed_all_reduce` (wire + EP wait) | 14.36 ms | **4.938 ms (16.33%)** | **7.126 ms (17.23%)** | 283.31 / 161.62 ms | 541.92 ms | **260.135 ms (37.04%)** |
| Collectives: `distributed_all_gather` (EP dispatch) | 1.31 ms | **1.204 ms (3.98%)** | **1.662 ms (4.02%)** | 81.51 / 37.27 ms | 98.34 ms | **76.932 ms (10.96%)** |
| MoE `gmm_v2` gate_up (Prefix Cache (Radix) FP4 → Pallas+SC (k=1) INT8+SwiGLU) | 3.56 ms | **1.128 ms (3.73%)** | **2.268 ms (5.48%)** | 28.96 / 11.70 ms | 120.29 ms | **31.310 ms (4.46%)** |
| MoE `gmm_v2` down (Prefix Cache (Radix) FP4 → Pallas+SC (k=1) INT8) | 2.14 ms | **0.664 ms (2.20%)** | **1.142 ms (2.76%)** | 12.58 / 5.18 ms | 37.25 ms | **13.560 ms (1.93%)** |
| MoE permute / unpermute / SC gather (`ragged_gather*`; Prefix Cache (Radix) incl. `24.8 ms` SwiGLU) | 4.46 ms | **3.705 ms (12.25%)** | **4.966 ms (12.01%)** | 5.04 / 2.81 ms | 29.64 ms | **6.643 ms (0.95%)** |
| MoE router top-k & sort (`vl_routing:104`, `fused_moe_op:607`) | 0.47 ms | **0.616 ms (2.04%)** | **0.784 ms (1.90%)** | 20.16 / 10.20 ms | 20.57 ms | **20.202 ms (2.88%)** |
| MoE router gather (`vl_routing.py:105+`, replicated 16K toks in prefill) | *(in backbone)* | **0.579 ms (1.92%)** | **0.747 ms (1.81%)** | 24.23 / 12.33 ms | *(24.24 in bb)* | **24.259 ms (3.45%)** |
| Dense linear: Attention (`wq_a/wq_b/wkv_a/wo_b/idx`, INT8 `fp8_linear:47`) | 7.25 ms | **0.578 ms (1.91%)** | **0.718 ms (1.74%)** | 10.83 / 5.55 ms | 30.11 ms | **10.846 ms (1.54%)** |
| Dense linear: Shared expert (INT8 `fp8_linear:47`) | 6.22 ms | **0.154 ms (0.51%)** | **0.216 ms (0.52%)** | 11.15 / 5.46 ms | 58.90 ms* | **11.226 ms (1.60%)** |
| Dense linear: Engram L1/L14 (INT8 `fp8_linear:47`) | 0.97 ms | **0.127 ms (0.42%)** | **0.128 ms (0.31%)** | 0.81 / 0.41 ms | 3.05 ms | **0.816 ms (0.12%)** |
| Dense INT8 dynamic activation quant (`fp8_linear.py:435–437`) | *(incl. above)* | **0.571 ms (1.89%)** | **0.766 ms (1.85%)** | 10.50 / 8.26 ms | *(20.18 incl.)* | **10.758 ms (1.53%)** |
| Exposed INT8 weight VMEM prefetch `copy-done` (`s8[*]`) | — | **0.801 ms (2.65%)** | **0.576 ms (1.39%)** | 0.37 / 0.10 ms | — | **0.380 ms (0.05%)** |
| mHC Sinkhorn-20 (`hc_split_sinkhorn_pallas` kernel + pad/copy/slice wrapper) | 11.26 ms | **0.725 ms (2.40%)** (`0.192` kern) | **0.728 ms (1.76%)** (`0.189` kern) | 0.47 / 0.53 ms | 3.36 ms | **0.469 ms (0.07%)** (`0.178` kern) |
| mHC 4× residual mixing + `hc_fence` (`deepseek_v4_mhc/hooks/hc_fence`) | 2.02 ms | **0.568 ms (1.88%)** | **0.938 ms (2.27%)** | 23.10 / 11.67 ms | 23.63 ms | **22.873 ms (3.26%)** |
| CSA2 core attention Pallas kernel (VMEM-acc fallback) | 1.50 ms | **1.550 ms (5.13%)** | **4.771 ms (11.54%)** | 44.82 / 26.40 ms | 44.31 ms | **44.421 ms (6.33%)** |
| Indexer 8-lane SparseCore Top-K (`sc_topk_direct` + `block_topk`, exposed TC) | 0.70 ms (VPU) | **0.060 ms (0.20%)** | **0.061 ms (0.15%)** | 0.14 / 0.06 ms | 196.97 ms (VPU) | **1.094 ms (0.16%)** (`1.73` SC) |
| Indexer Top-K TC post-gather/sort (`sparsecore_topk.py:1467`) | — | **0.115 ms (0.38%)** | **0.224 ms (0.54%)** | 53.22 / 6.25 ms | — | **51.909 ms (7.39%)** |
| Indexer candidate ID TC gather (`selection.py:64`) | — | **0.120 ms (0.40%)** | **0.229 ms (0.55%)** | 12.11 / 6.08 ms | — | **12.109 ms (1.72%)** |
| Indexer Pallas logits (`fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`) | 0.16 ms | **0.153 ms (0.51%)** | **0.651 ms (1.58%)** | 6.44 / 1.94 ms | 37.43 ms | **40.132 ms (5.71%)** |
| Indexer projections, cache & misc | 0.37 ms | **0.155 ms (0.51%)** | **0.166 ms (0.40%)** | 0.52 / 0.35 ms | 12.28 ms | **0.732 ms (0.10%)** |
| Backbone misc (`wo_a` `torch/functional.py:372`, `deepseek_v2:606`, norms, `dp_attn`) | 2.77 ms | **2.126 ms (7.03%)** | **2.481 ms (6.00%)** | 26.06 / 14.11 ms | 25.18 ms* | **26.346 ms (3.75%)** |
| KV cache & SWA ops (`paged_swa`, `csa2` cache, `gather_page_ids`) | 0.63 ms | **0.517 ms (1.71%)** | **0.565 ms (1.37%)** | 7.11 / 5.68 ms | 7.40 ms | **7.101 ms (1.01%)** |
| RoPE Pallas kernel (`dsv4/rope.py`) | 0.19 ms | **0.200 ms (0.66%)** | **0.197 ms (0.48%)** | 3.25 / 2.75 ms | 1.18 ms | **1.216 ms (0.17%)** |
| Redundant 2×256 MiB HBM `copy.*cos_sin_cache_hbm_ref` | 0.69 ms | **0.689 ms (2.28%)** | **0.689 ms (1.66%)** | 0.69 / 0.69 ms | 0.69 ms | **0.690 ms (0.10%)** |
| LM Head & logits processor (`convolution_convert_fusion`) | 0.53 ms | **0.528 ms (1.75%)** | **0.543 ms (1.31%)** | 0.54 / 0.55 ms | 0.54 ms | **0.543 ms (0.08%)** |
| Engram device hooks (`engram_host.py`) | 0.06 ms | **0.042 ms (0.14%)** | **0.053 ms (0.13%)** | 0.16 / 0.08 ms | 0.80 ms | **0.156 ms (0.02%)** |
| Other async `copy-done` / layout copies / `empty` misc | 1.30 ms | **0.823 ms (2.72%)** | **0.989 ms (2.39%)** | 7.17 / 4.69 ms | 21.90 ms | **8.685 ms (1.24%)** |
| **Sum of `XLA Ops` Self-Time (`TPU:0`)** | **62.93 ms** | **23.436 ms (77.51%)** | **34.383 ms (83.14%)** | **675.24 / 342.72 ms** | **1,339.97 ms** | **685.543 ms (97.62%)** |
| Intra-forward bubble (`barrier-cores` + dispatch) | 1.00 ms | 0.784 ms (2.59%) | 0.773 ms (1.87%) | 1.06 / 11.69 ms | 3.77 ms | 5.228 ms (0.74%) |
| **Forward XLA Module Wall Time** | **63.92 ms** | **24.220 ms (80.10%)** | **35.156 ms (85.01%)** | **676.30 / 354.41 ms** | **1,343.75 ms** | **690.771 ms (98.37%)** |
| Inter-step host gap (steady-state) | 6.15 ms | 6.018 ms (19.90%) | 6.200 ms (14.99%) | — / 80.63 ms* | 12.77 ms | 11.452 ms (1.63%) |
| **Total Measured Wall-Clock Step Time** | **70.09 ms** | **30.238 ms (100%)** | **41.356 ms (100%)** | — | **1,356.04 ms** | **702.223 ms (100%)** |

*\*Note: In Prefix Cache (Radix) `prefill_32k`, `vl_routing.py:105` (`24.24 ms`) was grouped inside `Backbone misc` (`49.42 ms` total), and `20.18 ms` of dynamic FP8 quant was included inside `Dense FP8 linear: Shared expert & output proj` (`58.90 ms`). Separating them here yields exact apples-to-apples totals.*

### 4.2 Deep Dive 1 — `INT8_DENSE=1`: Native INT8 MXU + XLA MSA VMEM Weight Prefetch

Inspecting all 210 `fp8_linear.py:47` HLO computations in `main_module.hlo.txt` proves that `INT8_DENSE=1` truly executes **native `s8 × s8 → s32` W8A8 integer matmuls** on TPU v5p's INT8 MXU, delivering two distinct hardware wins:

1. **Decode (`decode_c16` & `decode_c256`) — `14.44 ms → 1.43 ms` explicit (`2.23 ms` incl. exposed `s8` `copy-done`, `6.5×` faster):**
   - **HBM-resident INT8 linears hit `80%–90%` of TPU v5p's `2,765 GB/s` HBM peak** (vs `10.8%–11.8%` under Prefix Cache (Radix)'s software FP8→BF16 VPU path):
     - Engram dense INT8 (`s8[6144, 25600]`, 2 layers, `157.8 MB/chip`): **`63.44 µs` each** (`0.127 ms` total vs `0.966 ms` in Prefix Cache (Radix) — **`7.61×` faster!**) = **`1,244 GB/s/core = 2,487 GB/s/chip` (`90.0%` of HBM peak!)**.
     - HBM-resident `wq_b` (`s8[1280, 32768]`, 1 layer `fusion.504`, `42.6 MB/chip`): **`19.35 µs`** = **`1,101 GB/s/core = 2,202 GB/s/chip` (`79.6%` of HBM peak!)**.
   - **XLA Memory Space Assignment (MSA) prefetches 198 of 210 INT8 weights asynchronously into VMEM (`S(1)`)** behind `all-reduce`, `csa2`, and `gmm_v2` (`analyze_async_overlap` confirms `89.7%` async copy overlap in `decode_c16`!):
     - 40 `wo_b` (`s8[8192, 5120] S(1)`): **`5.45 µs` ea** (`0.218 ms` total in `decode_c16`; `7.27 µs` / `0.291 ms` in `decode_c256`).
     - 39 `wq_b` (`s8[1280, 32768] S(1)`): **`4.73 µs` ea** (`0.185 ms` total in `decode_c16`; `5.31 µs` / `0.207 ms` in `decode_c256`).
     - 39 `wq_a/wkv_a` (`s8[5120, 1792] S(1)`): **`3.26 µs` ea** (`0.127 ms` total in `decode_c16`; `4.39 µs` / `0.171 ms` in `decode_c256`).
     - 80 shared expert linears (`s8[5120, 288]` + `s8[144, 5120]`, sharded across `EP=16`): **`0.154 ms`** (`decode_c16`) / **`0.216 ms`** (`decode_c256`).
   - Exposed `s8` weight VMEM prefetch waits (`copy-done` on `s8[*]`) add only `0.801 ms` (`decode_c16`) and `0.576 ms` (`decode_c256`), and dynamic activation INT8 quantization (`fp8_linear.py:435–437`) adds `0.571 ms` (`decode_c16`) / `0.766 ms` (`decode_c256`).

2. **Prefill (`prefill_32k`) — `92.07 ms → 33.65 ms` (`2.74×` faster; `608–849 TOP/s` achieved!):**
   - Computing exact chip-wide INT8 TOP/s (`2 × M × K × N / duration_s`) across `prefill_32k`'s 210 `fp8_linear.py:47` ops proves TPU v5p's **918 TOP/s INT8 MXU** is saturated:
     - `wq_b` (`1024×1280×32768`, `85.90 GOP`): `101.2 µs` (18 VMEM-prefetched layers) = **`848.8 TOP/s` (`92.5%` of 918 TOP/s peak!)**; `105.9 µs` (22 HBM layers) = **`811.1 TOP/s` (`88.4%`)**.
     - `wq_a/wkv_a` (`1024×5120×1792`, `18.79 GOP`, 40 layers): `23.2 µs` = **`810.0 TOP/s` (`88.2%`)**.
     - Engram (`1024×6144×25600`, `322.12 GOP`, 2 layers): `408.0 µs` (`0.816 ms` vs `3.05 ms` Prefix Cache (Radix) = **`3.74×`!**) = **`789.5 TOP/s` (`86.0%`)**.
     - `wo_b` (`1024×8192×5120`, `85.90 GOP`, 40 layers): `141.3 µs` = **`607.9 TOP/s` (`66.2%`)**.
     - Shared expert `down` (`fusion.392`, 40 layers, `8.557 ms`): fused with reading/accumulating `f32[16448, 5120]` routed-MoE output (`6.77 GB/step`), making it HBM-bound at `1,582 GB/s` chip-wide.
   - Dynamic INT8 quantization (`fp8_linear.py:436–437`) fell from `20.18 ms` (FP8 in Prefix Cache (Radix)) to **`10.76 ms`** (`1.88×` faster).

### 4.3 Deep Dive 2 — `INT8_MOE=1`: `4.46×` Faster Active-Expert `gmm_v2`, Zero Unfused SwiGLU, Remaining Prefill EP Skew

Layer-by-layer pairing of `distributed_all_gather` → `gmm_v2` (gate_up + down) → `distributed_all_reduce` proves:

1. **Exact Active-Expert Scaling in Decode (`decode_c16` Step #5 & `decode_c256` Step #7):**
   - `gmm_v2` now accepts **`bf16` activations (LHS)** and **`s8` INT8 weights (RHS)** with fused **`act_silu_and_mul_clamp_10.0`** on `gate_up` (halving output from `5120` to `2560` and eliminating Prefix Cache (Radix)'s `24.8 ms` unfused SwiGLU HBM round-trip in prefill!).
   - Active-expert latency quantizes cleanly across BOTH `decode_c16` (`m=768`) and `decode_c256` (`m=1536`):
     - **0 active experts:** `6.5–7.6 µs` (`1.2–1.7` up + `5.3–5.9` dn).
     - **1 active expert:** `45.0–47.1 µs` (`28.7–30.1` up + `16.3–17.3` dn).
     - **2 active experts:** `73.3–74.8 µs` (`48.5–49.3` up + `24.6–25.5` dn) → **exact marginal cost = `+28.7 µs` per active expert (`+20.0` up + `+8.7` dn)**, down **`4.46×`** from Prefix Cache (Radix)'s `128 µs/expert` FP4 VPU unpacker!
     - **6 active experts (`decode_c16` L27 / `decode_c256` L09):** `187.2–187.3 µs` (`128.0` up + `59.2–59.3` dn).
     - **8 active experts (`decode_c256` L15):** `243.9 µs` (`167.7` up + `76.2` dn).
   - **HBM Roofline Efficiency:** Reading one `s8` INT8 expert (`39.32 MB` padded `5120×5120 + 2560×5120`) at `2,765 GB/s` peak has an HBM floor of **`14.22 µs`**. Measured `28.7 µs/expert` achieves **`1,370 GB/s` = `49.5%` of v5p HBM peak** — an **`8.8×` jump in HBM efficiency** over Prefix Cache (Radix)'s `5.6%` (`128 µs` for `19.7 MB` FP4)!
   - **Decode Collective Floor vs. EP Straggler Wait:**
     - `decode_c16`: `AG` median = `29.8 µs` (`1.20 ms`); `AR` hits its ICI wire floor of **`31.0 µs`** on L27 (`1.24 ms` floor across 40L). Measured `AR` (`4.94 ms`) = **`1.24 ms` wire floor + `3.70 ms` remote EP straggler wait** (down **`3.53×`** from Prefix Cache (Radix)'s `13.05 ms`!).
     - `decode_c256` (`bs=16/rank`): `AG` median = `41.7 µs` (`1.66 ms`); `AR` hits its ICI wire floor of **`67.4 µs`** on L09/L15/L26 (`2.70 ms` floor across 40L). Measured `AR` (`7.13 ms`) = **`2.70 ms` wire floor + `4.43 ms` remote EP straggler wait**.
2. **Prefill (`prefill_32k` Step #5) — `3.51×` Faster Local `gmm_v2`, But `~170 ms/chunk` Remote EP Skew Persists!**
   - Local Chip-0 `gmm_v2` dropped from **`157.54 ms` → `44.87 ms`** (`31.31 ms` up + `13.56 ms` down, **`3.51×`** faster) and unfused SwiGLU (`24.8 ms`) vanished completely.
   - `distributed_all_gather` (`bf16[16384, 5120]`, 160 MiB) dropped from `98.34 ms` (`2.45 ms/layer`) to **`76.93 ms` (`1.88 ms/layer` median, `-21.4 ms`)**.
   - `distributed_all_reduce` (`bf16[16384, 5120]`, 160 MiB) dropped from `541.92 ms` to **`260.14 ms` (`-281.8 ms`)**, **YET remains the #1 prefill bottleneck (`37.0%` of wall!)**:
     - On Chip 0's heaviest layer (`L29`: `GMM = 3,610 µs`), `AR` drops to `3,151 µs` (`GMM+AR = 6,761 µs`). On Chip 0's empty layers (`L37`, `L14`: `GMM = 6.5–7.3 µs`), `AR` jumps to `6,788–7,595 µs`, and on `L06`/`L02` (`GMM = 245–272 µs`), `AR` spikes to **`10,198–10,481 µs`**!
     - Against an ICI wire floor of **`~2.25 ms/layer` (`~90 ms/chunk`)**, roughly **`~170 ms/chunk` (`24.2%` of wall!)** is pure **EP load-imbalance barrier wait** caused by running `c=8` on `DP=16` (8 idle DP ranks feed `8,192` identical dummy/padding tokens into `all-gather` that route deterministically to the same 6 experts on 1–2 chips, pushing remote `gmm_v2` to `~8.5 ms/layer` vs Chip 0's `1.12 ms/layer` average!).

### 4.4 Deep Dive 3 — `HC_PALLAS=1`: `10.3×` Faster Decode `mHC` via `hc_split_sinkhorn_pallas`

- **Exact Kernel Provenance:** The trace confirms the Pallas Sinkhorn-20 kernel executes under trace name **`hc_split_sinkhorn_pallas`** (source `/dev/shm/hc_split_sinkhorn_pallas.py:122`, NOT `sglang_hc_sinkhorn_20`), with identical tile shape **`f32[1,24,8,128]{3,2,1,0:T(8,128)}`** (`8 × 128 = 1,024` tokens packed into one VMEM tile) across all 3 captures (`80` calls/step = 2 per layer × 40L).
- **Decode (`decode_c16` & `decode_c256`):**
  - `hc_split_sinkhorn_pallas` kernel itself takes **`0.192 ms/step`** (`2.4 µs/call`) in `decode_c16` and **`0.189 ms/step`** in `decode_c256` — down **`59×`** from Prefix Cache (Radix)'s `11.26 ms` (`12,240` unfused ops)!
  - Wrapper padding/slicing in `/dev/shm/hc_split_sinkhorn_pallas.py` (`pad` `:114` `0.136 ms`, `copy` `:117` `0.144 ms`, `slice` `:145` `0.093 ms`, `fusion` `:144` `0.070 ms`, etc.) adds `0.533 ms` (`0.725 ms` total) to pad 8 or 16 decode tokens up to `1,024`.
  - Remaining 4× residual mixing (`deepseek_v4_mhc.py` + `hooks.py`) takes `0.568 ms` (`decode_c16`) / `0.938 ms` (`decode_c256`). Total `mHC` in `decode_c16`: **`13.28 ms` (`14,080` ops) → `1.293 ms` (`1,091` ops) — a `10.3×` speedup (`-11.99 ms/step`)!**
- **Prefill (`prefill_32k`):**
  - `hc_split_sinkhorn_pallas` takes **`0.178 ms/chunk`** (`0.469 ms` with wrapper), down from `3.36 ms` (`6,160` ops).
  - Remaining `22.87 ms/chunk` (`3.26%` wall) is unchanged FP32 residual stream mixing (`deepseek_v4_mhc.py` `9.91 ms` + `hooks.py` `8.46 ms`) and `79` `hc_fence.py:30` copies (`4.53 ms`).

### 4.5 Deep Dive 4 — `SC_TOPK=1`: `>180×` Faster Top-K on 8-Lane SparseCore, Exposing a `62.6 ms` TensorCore Post-Gather Bug!

- **SparseCore Top-K Kernels Work Brilliantly:** All 4 full `f32[1024, 65536]` VPU bitonic sorts (`145.7 ms`), `sort.1220` (`13.0 ms`), 3× `f32[131072, 512]` sorts (`14.0 ms`), 5× `f32[1024, 16384]` `top_k` ops (`23.4 ms`), and `~14 ms` of `(1,0)→(0,1)` layout transposes from Prefix Cache (Radix) (`~211 ms/chunk`) are **100% GONE!** In their place, 8-lane SparseCore executes:
  - **`sc_topk_direct_b1024_n65536_k512_p1`** (3 encoder layers L2/L8/L14): **`0.421 ms` total on SparseCore** (`131–147 µs` ea), **`0.00 ms` exposed on TensorCore** (100% hidden!). That is a **`346×` speedup** over Prefix Cache (Radix)'s `145.7 ms`!
  - **`sc_topk_direct_b1024_n16384_k512_p1`** (4 decoder reindex layers L24/L28/L32/L36): **`0.839 ms` on SparseCore** (`185–250 µs` ea), **`0.605 ms` exposed on TensorCore**.
  - **`block_topk`** (L20 `[1024, 131072]` → `512` + `2048` blocks): **`0.467 ms` on SparseCore**, **`0.469 ms` exposed on TensorCore**.
  - **Total 8-lane SparseCore Top-K time = `1.73 ms` on SparseCore (`1.09 ms` exposed on TensorCore)!**
- **THE #1 NEW PREFILL KERNEL BUG WE CAUGHT (`62.63 ms/chunk` = `8.9%` of prefill wall!):**
  - Inspecting `main_module.hlo.txt` reveals that immediately after `sc_topk_direct` returns the top-512 indices (`s32[524288]`), **11 TensorCore `gather_fusion` ops** run scalar element-by-element 2D random gathers (`custom_call_target="GatherScatterIndicesBitpacked"`, `gather(..., slice_sizes={1, 1})`) over `524,288` elements:
    1. **`sparsecore_topk.py:1467` (`7 × gather_fusion` = `50.56 ms/chunk`, `6.24–8.00 ms` each; `53.22 ms` in `decode_c256` extend #1):** Re-gathers the 512 winning scores from `f32[1024, 65536]` / `f32[1024, 16384]` on TensorCore just to sort the 512 winners (`sparsecore_topk.py:1471`, `0.24 ms`)!
    2. **`index_candidates/selection.py:64` (`4 × gather_fusion` = `12.07 ms/chunk`, `3.02 ms` each):** Re-gathers the 512 winning candidate IDs from `s32[1024, 16384]` on TensorCore!
  - Returning `(values, indices)` directly from `sc_topk_direct` (which already scanned those scores on SparseCore!) and offloading `selection.py:64` to SparseCore eliminates **`~60 ms/chunk`** (`~8.5%` of total prefill time) immediately.

---

## 5. Ranked Remaining Optimization Targets (Post-Pallas+SC (k=1))

### 5.1 Decode Priority Ranking (`decode_c16`: `30.24 ms` wall; `decode_c256`: `41.36 ms` wall → target `<18–22 ms`)

| Rank | Lever Kind | Component / Trace Name | `decode_c16` (`% wall` / `ms`) | `decode_c256` Steady DECODE (`% wall` / `ms`) | Root Cause & Concrete Next Step |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | `host-critical-path` | **Host inter-step gap + `barrier-cores`** (`CopyTpuToCpu`, `scheduler.get_next_batch_to_run`, `gloo:broadcast`; Engram staging only `~0.4–0.5 ms`) | **21.6% (`6.53 ms`)** | **16.2% (`6.69 ms`)** | Overlap next-step scheduling & Gloo DP broadcast with TPU execution and remove synchronous `CopyTpuToCpu` blocking between steps. Expected savings: **~4.5–5.0 ms/step**. |
| **2** | `sharding-overhead` | **MoE unpermute/permute staging** (`ragged_gather_reduce_v2.py:109` TC `gather_fusion` + `:112` `f32` `select_reduce_fusion` + `sc_ragged_gather_v2.call-done`) | **12.3% (`3.71 ms`)** | **12.0% (`4.97 ms`)** | Decode falls back to TensorCore HBM gather + `f32[B,6,5120]` reduce instead of SparseCore `sc_ragged_gather_reduce_v2` (used in prefill). Offload decode unpermute-reduce to SparseCore or fuse in VMEM. Expected savings: **~3.0–4.0 ms/step**. |
| **3** | `load-imbalance` | **EP straggler wait inside `distributed_all_reduce`** (remote chips hitting 3–10 active experts at `28.7 µs/expert` in INT8 `gmm_v2`; combines with #6 local `gmm_v2` for `5.49 ms` / `7.84 ms`) | **12.2% (`3.70 ms`)** | **10.7% (`4.43 ms`)** | Eliminate `bs=1→8` padding-token routing and cut `gmm_v2` active-expert latency via decode `tm=16/32` tiling or fast-LUT INT4/FP4 weights. |
| **4** | `kernel-block` | **`csa2` Pallas attention (VMEM-acc fallback)** (`csa2.42` / `csa2.68`, 40 calls) | **5.1% (`1.55 ms`)** | **11.5% (`4.77 ms`)** | Scales linearly with batch (`41 µs → 125 µs/layer` from `c=16` to `c=256`). Pipeline register/MXU accumulators (eliminate VMEM RMW) and evaluate FP8 KV cache. Expected savings at `c=256`: **~3.0–3.5 ms/step**. |
| **5** | `exposed-collective` | **Exposed AG + AR ICI wire floor** (`distributed_all_gather` + `distributed_all_reduce` wire floor) | **8.1% (`2.44 ms`)** | **10.5% (`4.36 ms`)** | Replace replicated `all-reduce` (`bf16[256,5120]`) with `reduce-scatter` (`bf16[16,5120]`) and compress AG to FP8/INT8. Expected savings at `c=256`: **~1.5–2.0 ms/step**. |
| **6** | `kernel-block` | **Local Chip-0 INT8 `gmm_v2`** (`gmm_v2-g_24-m_{768,1536}-...`, `49.5%` HBM roofline; drives #3 above) | **5.9% (`1.79 ms`)** | **8.2% (`3.41 ms`)** | Specialize decode `tm=16/32` tile schedule (removing `tm=128` padding) and test fast-LUT INT4/FP4 weights to halve per-expert HBM bytes toward the `6.16 ms` FP4 floor. |
| **7** | `other` | **`wo_a` grouped matmul + `abs_reduce`** (`torch/functional.py:372`, untouched by `INT8_DENSE`) | **4.7% (`1.43 ms`)** | **3.5% (`1.45 ms`)** | Quantize or fuse `wo_a` into the INT8 attention linear path to remove `bf16` HBM weight reads. |
| **8** | `other` | **Redundant `2×256 MiB` static RoPE table HBM copies** (`copy.*cos_sin_cache_hbm_ref`) | **2.3% (`0.69 ms`)** | **1.7% (`0.69 ms`)** | Use read-only buffer aliasing for `cos_sin_cache_hbm_ref` (`0.69 ms` free win every step). |
| **9** | `recompilation-padding` | **`hc_split_sinkhorn_pallas` `8/16→1024` pad/copy/slice wrapper (`0.53 ms`) & `decode_c256` transition JIT compiles (`5 × PJRT_Client_Compile = 164 ms` 1-time)** | **1.8% (`0.53 ms`)** | **1.7% (`0.53 ms` wrapper + `164 ms` 1-time)** | Avoid `8/16→1024` padding in `hc_split_sinkhorn_pallas` decode wrapper and pre-warm extend→decode transition helper JITs. |

### 5.2 Prefill Priority Ranking (`prefill_32k`: `702.22 ms/1K chunk` → target `<180–250 ms/1K chunk`)

| Rank | Lever Kind | Component / Trace Name | Measured Share (`% wall` / `ms`) | Root Cause & Concrete Next Step |
| :---: | :--- | :--- | :---: | :--- |
| **1** | `load-imbalance` | **EP straggler wait inside `distributed_all_reduce`** (`~170 ms` wait above `~90 ms` wire floor; `260.14 ms` total AR vs `44.87 ms` local `gmm_v2`) | **24.2% (`~170 ms`)** | At `c=8` on `DP=16`, 8 idle DP ranks feed `8,192` identical dummy tokens into `all-gather`, piling onto the same 6 experts on 1–2 remote chips (`~8.5 ms/layer` vs `1.12 ms` Chip-0 avg). Mask dummy/padding tokens out of expert routing/group counts. Expected savings: **~150–170 ms/chunk**. |
| **2** | `exposed-collective` | **Exposed MoE EP ICI wire floor + 40L vs. 20L Causal Encoder tax** (`76.93 ms` AG + `~90 ms` AR floor = `~167 ms` wire; 40L prefill doubles *all* prefill cost!) | **23.8% wire (`~167 ms`) / ~50% global** | Skip Decoder layers `L20–39` on prompt tokens (20L Causal Encoder halves total prefill time **~2×**!), replace replicated `all-reduce` with `reduce-scatter` (cuts combine ICI volume `2×`), and dispatch AG in FP8/INT8. |
| **3** | `kernel-block` | **Post-SC-TopK TensorCore 2D scalar `gather_fusion` bug** (`sparsecore_topk.py:1467` `50.56 ms` + `selection.py:64` `12.07 ms`) | **8.9% (`62.63 ms`)** | `sc_topk_direct` + `block_topk` run in `1.73 ms` SC (`1.09 ms` TC), then TensorCore runs 11 scalar `GatherScatterIndicesBitpacked` gathers to fetch the 512 scores & candidate IDs. Return `(values, indices)` directly from `sc_topk_direct` and offload `selection.py:64` to SparseCore. Expected savings: **~60 ms/chunk**. |
| **4** | `kernel-block` | **Local Chip-0 INT8 `gmm_v2`** (`44.87 ms`, `42.2%` of 40L INT8 MXU SoL; `gate_up` `31.31 ms` + `down` `13.56 ms`) | **6.4% (`44.87 ms`)** | Increase prefill `gmm_v2` `tm=256/512` vs `128`, pass `s8` LHS activations (true W8A8), and skip L20–39 in 20L prefill. |
| **5** | `kernel-block` | **`csa2` Pallas attention (VMEM-acc fallback)** (`96` calls, `44.42 ms`, `18.3%` of 40L SoL) | **6.3% (`44.42 ms`)** | Pipeline register/MXU accumulators (avoid explicit VMEM RMW) and skip L20–39 in prompt prefill. |
| **6** | `sharding-overhead` | **MoE router top-k + gather on replicated `16,384` tokens** (`vl_routing.py:105` `23.91 ms` + `:104` `18.12 ms` + `fused_moe_op:607` `1.28 ms`) | **6.3% (`44.46 ms`)** | Compute router top-k on local `1,024` tokens before `all-gather` instead of on replicated `16,384` tokens (`16×` less router work → saves **~40 ms/chunk**). |
| **7** | `kernel-block` | **Indexer Pallas MQA logits** (`4× fp8_paged_mqa_logits_dense = 32.22 ms` + `4× fp8_gathered_mqa_logits = 7.88 ms`) | **5.7% (`40.13 ms`)** | Skip L20–39 decoder indexer calls (`15.04 ms`) in 20L prefill and optimize VPU FP8 unpack. |
| **8** | `other` | **Non-Sinkhorn FP32 `mHC` 4× residual mixing + `79` `hc_fence` copies** (`Sinkhorn-20` itself is only `0.18 ms` kernel / `0.47 ms` wrapper) | **3.3% (`22.87 ms`)** | Keep 4× `mHC` residual stream in BF16 and eliminate redundant `hc_fence` copies (~12–15 ms saved). |
| **9** | `host-critical-path` | **Inter-step host gap (`11.45 ms`) + intra-forward `barrier-cores` (`4.78 ms`)** | **2.3% (`16.23 ms`)** | Overlap host chunk scheduling with TPU prefill execution. |

---

## 6. Top 35 HLO Operations & Custom Call Provenance, Fusion & Call Shapes

### 6.1 `decode_c16` (`tt_jit_logits_processor_L1494C0__get_logits_to_copy(3507953856619289196)`)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `convolution_convert_fusion.40` | `fusion` | `...space/sglang/python/sglang/srt/layers/logits_processor.py:1759` | 527.67 | `convolution_convert_fusion.40` | `fusion, convolution, convert` |
| #2 | `copy.2690.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 345.33 | `null` | `[]` |
| #3 | `copy.2665.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 343.82 | `null` | `[]` |
| #4 | `distributed_all_reduce.247` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 233.06 | `null` | `[]` |
| #5 | `distributed_all_reduce.212` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 211.20 | `null` | `[]` |
| #6 | `distributed_all_reduce.211` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 210.36 | `null` | `[]` |
| #7 | `distributed_all_reduce.238` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 204.12 | `null` | `[]` |
| #8 | `distributed_all_reduce.233` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 186.59 | `null` | `[]` |
| #9 | `distributed_all_reduce.239` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 181.35 | `null` | `[]` |
| #10 | `distributed_all_reduce.252` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 180.04 | `null` | `[]` |
| #11 | `distributed_all_reduce.253` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 172.14 | `null` | `[]` |
| #12 | `distributed_all_reduce.231` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 169.86 | `null` | `[]` |
| #13 | `distributed_all_reduce.272` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 167.56 | `null` | `[]` |
| #14 | `distributed_all_reduce.216` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 163.98 | `null` | `[]` |
| #15 | `distributed_all_reduce.261` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 163.71 | `null` | `[]` |
| #16 | `distributed_all_reduce.266` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 160.39 | `null` | `[]` |
| #17 | `distributed_all_reduce.226` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 155.94 | `null` | `[]` |
| #18 | `distributed_all_reduce.224` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 153.12 | `null` | `[]` |
| #19 | `distributed_all_reduce.274` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 146.52 | `null` | `[]` |
| #20 | `distributed_all_reduce.273` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 145.98 | `null` | `[]` |
| #21 | `distributed_all_reduce.245` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 129.92 | `null` | `[]` |
| #22 | `distributed_all_reduce.265` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 128.88 | `null` | `[]` |
| #23 | `distributed_all_reduce.240` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 124.93 | `null` | `[]` |
| #24 | `distributed_all_reduce.219` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 121.38 | `null` | `[]` |
| #25 | `gmm_v2-g_24-m_768-k_5120-act_silu_and_mul_clamp_10.0-n_25...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 104.38 | `null` | `[]` |
| #26 | `distributed_all_reduce.259` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 101.09 | `null` | `[]` |
| #27 | `distributed_all_reduce.267` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 96.87 | `null` | `[]` |
| #28 | `distributed_all_reduce.279` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 94.98 | `null` | `[]` |
| #29 | `distributed_all_reduce.210` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 92.08 | `null` | `[]` |
| #30 | `distributed_all_reduce.251` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 92.07 | `null` | `[]` |
| #31 | `distributed_all_reduce.218` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 90.36 | `null` | `[]` |
| #32 | `distributed_all_reduce.268` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 86.43 | `null` | `[]` |
| #33 | `distributed_all_reduce.244` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 80.17 | `null` | `[]` |
| #34 | `distributed_all_reduce.225` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 80.17 | `null` | `[]` |
| #35 | `distributed_all_reduce.223` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 79.96 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_768-k_2560-act_None-n_5120-tm_128-tk_2560-t...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 49.06 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 46.77 | `null` | `[]` |
| CC | `csa2.42` | `custom-call` | `...sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 40.97 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.4` | `custom-call` | `...tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 23.17 | `null` | `[]` |
| CC | `rope.174` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 4.59 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...ace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 3.01 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.112` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.64 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...kspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 1.39 | `null` | `[]` |
| SC-CC | `block_topk.call-done.1` | `call-done` | `...ce/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 16.43 | `null` | `[]` |
| SC-CC | `sc_topk_direct_b8_n16384_k512_p1.call-done.4` | `call-done` | `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` | 7.68 | `null` | `[]` |

#### Custom Call Shapes (`decode_c16`, verbatim from `get_hlo_text` with `{layout}`)

- **`gmm_v2-g_24-m_768-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.67.lhs_ref`** (`104.38 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[768,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs: `bf16[768,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_768-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.67`** (`49.06 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[768,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs: `bf16[768,5120]{1,0:T(8,128)(2,1)}`
- **`fp8_paged_mqa_logits_dense.7`** (`46.77 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[9]{0:T(128)}`, `s32[8]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[8,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[8,32]{1,0:T(8,128)}`, `s32[1051056,128]{1,0:T(8,128)}`, `s32[8,2,512]{2,1,0:T(2,128)}`
  - Outputs: `f32[8,131072]{1,0:T(8,128)}`
- **`csa2.42`** (`40.97 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[9]{0:T(128)S(1)}`, `s32[8]{0:T(128)S(1)}`, `s32[8]{0:T(128)S(1)}`, `s32[8,6]{1,0:T(8,128)S(1)}`, `s32[8,2]{1,0:T(8,128)S(1)}`, `bf16[8,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[8,512,128]{2,1,0:T(8,128)}`, `f32[8,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[8,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs: `bf16[8,64,512]{2,1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.4`** (`23.17 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[9]{0:T(128)S(1)}`, `s32[32]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[8,32,128]{2,1,0:T(32,128)(4,1)S(1)}`, `f32[8,32]{1,0:T(8,128)S(1)}`, `s32[67584,128]{1,0:T(8,128)}`
  - Outputs: `f32[8,16384]{1,0:T(8,128)}`
- **`rope.174`** (`4.59 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[8]{0:T(128)S(1)}`, `bf16[8,32,128]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs: `bf16[8,32,128]{2,1,0:T(8,128)(2,1)}`
- **`write_packed_fp8_pages.7`** (`3.01 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[9]{0:T(128)}`, `s32[9]{0:T(128)}`, `s32[9]{0:T(128)}`, `s32[8]{0:T(128)}`, `s32[33,128]{1,0:T(8,128)}`, `s32[14598,72,128]{2,1,0:T(8,128)}`
  - Outputs: `s32[14598,72,128]{2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.112`** (`2.64 µs/call`, source `/dev/shm/hc_split_sinkhorn_pallas.py:122` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`gather_page_ids.8`** (`1.39 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[8,512]{1,0:T(8,128)}`, `s32[8,512]{1,0:T(8,128)S(1)}`
  - Outputs: `s32[8,512]{1,0:T(8,128)}`
- **`block_topk.call-done.1`** (`16.43 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` — 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `f32[8,131072]{1,0:T(8,128)}`, `s32[128]{0:T(128)}`
  - Outputs: `s32[8,512]{1,0:T(8,128)}`, `s32[8,2048]{1,0:T(8,128)}`
- **`sc_topk_direct_b8_n16384_k512_p1.call-done.4`** (`7.68 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` — 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `s32[131072]{0:T(1024)}`, `s32[72]{0:T(128)}`
  - Outputs: `s32[32768]{0:T(1024)}`

### 6.2 `decode_c256` (Mixed Session: 2 Tail EXTEND Steps + 13 Steady-State `DECODE bs=16` Steps)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `gather_fusion.3` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 13212.16 | `gather_fusion.3` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #2 | `gather_fusion.7` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 13209.95 | `gather_fusion.7` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #3 | `gather_fusion.5` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 13206.66 | `gather_fusion.5` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #4 | `gather_fusion.9` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 13150.81 | `gather_fusion.9` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #5 | `distributed_all_reduce.212` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 11718.56 | `null` | `[]` |
| #6 | `distributed_all_reduce.219` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10217.32 | `null` | `[]` |
| #7 | `distributed_all_reduce.247` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9516.49 | `null` | `[]` |
| #8 | `distributed_all_reduce.211` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9236.88 | `null` | `[]` |
| #9 | `distributed_all_reduce.216` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 9050.88 | `null` | `[]` |
| #10 | `distributed_all_reduce.244` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8819.50 | `null` | `[]` |
| #11 | `distributed_all_reduce.226` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8708.18 | `null` | `[]` |
| #12 | `distributed_all_reduce.231` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8675.10 | `null` | `[]` |
| #13 | `distributed_all_reduce.253` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8594.34 | `null` | `[]` |
| #14 | `distributed_all_reduce.268` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8523.81 | `null` | `[]` |
| #15 | `distributed_all_reduce.267` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8423.28 | `null` | `[]` |
| #16 | `distributed_all_reduce.238` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8241.87 | `null` | `[]` |
| #17 | `distributed_all_reduce.239` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8060.02 | `null` | `[]` |
| #18 | `distributed_all_reduce.273` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7962.58 | `null` | `[]` |
| #19 | `distributed_all_reduce.210` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7905.88 | `null` | `[]` |
| #20 | `distributed_all_reduce.217` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7798.83 | `null` | `[]` |
| #21 | `distributed_all_reduce.232` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7604.77 | `null` | `[]` |
| #22 | `distributed_all_reduce.237` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7524.04 | `null` | `[]` |
| #23 | `distributed_all_reduce.254` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7463.47 | `null` | `[]` |
| #24 | `distributed_all_reduce.252` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7105.77 | `null` | `[]` |
| #25 | `convolution_convert_fusion.40` | `fusion` | `...space/sglang/python/sglang/srt/layers/logits_processor.py:1759` | 543.03 | `convolution_convert_fusion.40` | `fusion, convolution, convert` |
| #26 | `distributed_all_reduce.212` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7034.58 | `null` | `[]` |
| #27 | `distributed_all_reduce.251` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6927.05 | `null` | `[]` |
| #28 | `distributed_all_reduce.274` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6817.72 | `null` | `[]` |
| #29 | `distributed_all_reduce.240` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6809.37 | `null` | `[]` |
| #30 | `distributed_all_reduce.233` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6743.71 | `null` | `[]` |
| #31 | `distributed_all_reduce.272` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6713.47 | `null` | `[]` |
| #32 | `distributed_all_reduce.230` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6633.84 | `null` | `[]` |
| #33 | `distributed_all_reduce.225` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6545.11 | `null` | `[]` |
| #34 | `distributed_all_reduce.259` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6445.79 | `null` | `[]` |
| #35 | `distributed_all_reduce.261` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6250.96 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 466.63 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 3733.60 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_1536-k_5120-act_silu_and_mul_clamp_10.0-n_2...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 181.44 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 2129.12 | `null` | `[]` |
| CC | `csa2.68` | `custom-call` | `...sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 124.76 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_49152-k_5120-act_silu_and_mul_clamp_10.0-n_...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 1317.66 | `null` | `[]` |
| CC | `csa2.120` | `custom-call` | `...sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 1119.79 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_1536-k_2560-act_None-n_5120-tm_128-tk_2560-...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 82.11 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 915.36 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.7` | `custom-call` | `...tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 687.09 | `null` | `[]` |
| CC | `csa2.68` | `custom-call` | `...sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 685.90 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.7` | `custom-call` | `...tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 48.28 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 579.29 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_49152-k_2560-act_None-n_5120-tm_128-tk_2560...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 567.38 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.7` | `custom-call` | `...tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 338.35 | `null` | `[]` |
| CC | `rope.134` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 63.37 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...ace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 4.87 | `null` | `[]` |
| CC | `rope.119` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 57.07 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...kspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 55.16 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.87` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 3.18 | `null` | `[]` |
| CC | `rope.108` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 2.33 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...kspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 28.29 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...kspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 1.49 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...ace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 4.43 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...ace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 3.29 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.117` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.83 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.143` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.77 | `null` | `[]` |
| SC-CC | `block_topk.call-done.1` | `call-done` | `...ce/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 16.41 | `null` | `[]` |
| SC-CC | `block_topk.call-done.1` | `call-done` | `...ce/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 123.25 | `null` | `[]` |
| SC-CC | `sc_topk_direct_b16_n16384_k512_p1.call-done.7` | `call-done` | `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` | 7.09 | `null` | `[]` |
| SC-CC | `block_topk.call-done.1` | `call-done` | `...ce/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 54.41 | `null` | `[]` |
| SC-CC | `sc_topk_direct_b1024_n16384_k512_p1.call-done.5` | `call-done` | `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` | 28.01 | `null` | `[]` |
| SC-CC | `sc_topk_direct_b512_n16384_k512_p1.call-done.6` | `call-done` | `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` | 10.74 | `null` | `[]` |

#### Custom Call Shapes (`decode_c256`, verbatim per `program_id` from `get_hlo_text` with `{layout}`)

- **`fp8_paged_mqa_logits_dense.7`** (`466.63 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` — [DECODE bs=16 (c=256)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[17]{0:T(128)}`, `s32[16]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[16,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[16,32]{1,0:T(8,128)}`, `s32[1051056,128]{1,0:T(8,128)}`, `s32[16,2,512]{2,1,0:T(2,128)}`
  - Outputs: `f32[16,131072]{1,0:T(8,128)}`
- **`fp8_paged_mqa_logits_dense.7`** (`3733.60 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` — [EXTEND 1024-tok (step #1)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[1051056,128]{1,0:T(8,128)}`, `s32[64,2,512]{2,1,0:T(2,128)}`
  - Outputs: `f32[1024,131072]{1,0:T(8,128)}`
- **`gmm_v2-g_24-m_1536-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.55.lhs_ref`** (`181.44 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — [DECODE bs=16 (c=256)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[1536,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs: `bf16[1536,2560]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.49.lhs_ref`** (`2129.12 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — [EXTEND 1024-tok (step #1)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs: `bf16[98304,2560]{1,0:T(8,128)(2,1)}`
- **`csa2.68`** (`124.76 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` — [DECODE bs=16 (c=256)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[17]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16]{0:T(128)S(1)}`, `s32[16,6]{1,0:T(8,128)S(1)}`, `s32[16,2]{1,0:T(8,128)S(1)}`, `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[16,512,128]{2,1,0:T(8,128)}`, `f32[16,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[16,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs: `bf16[16,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_49152-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.47.lhs_ref`** (`1317.66 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — [EXTEND 512-tok (step #2)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[49152,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs: `bf16[49152,2560]{1,0:T(8,128)(2,1)}`
- **`csa2.120`** (`1119.79 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` — [EXTEND 1024-tok (step #1)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[65]{0:T(128)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[64,21]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[1024,512,128]{2,1,0:T(8,128)}`, `f32[1024,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[1024,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs: `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_1536-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.55`** (`82.11 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — [DECODE bs=16 (c=256)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[1536,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs: `bf16[1536,5120]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.49`** (`915.36 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — [EXTEND 1024-tok (step #1)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs: `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.7`** (`687.09 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` — [EXTEND 1024-tok (step #1)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[1025]{0:T(1024)S(1)}`, `s32[4096]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)S(1)}`, `s32[8650752,128]{1,0:T(8,128)}`
  - Outputs: `f32[1024,16384]{1,0:T(8,128)}`
- **`csa2.68`** (`685.90 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` — [EXTEND 512-tok (step #2)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[65]{0:T(128)S(1)}`, `s32[512]{0:T(512)S(1)}`, `s32[512]{0:T(512)S(1)}`, `s32[64,13]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[512,512,128]{2,1,0:T(8,128)}`, `f32[512,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[512,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs: `bf16[512,64,512]{2,1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.7`** (`48.28 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` — [DECODE bs=16 (c=256)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[17]{0:T(128)S(1)}`, `s32[64]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[16,32,128]{2,1,0:T(32,128)(4,1)S(1)}`, `f32[16,32]{1,0:T(8,128)S(1)}`, `s32[135168,128]{1,0:T(8,128)}`
  - Outputs: `f32[16,16384]{1,0:T(8,128)}`
- **`fp8_paged_mqa_logits_dense.7`** (`579.29 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` — [EXTEND 512-tok (step #2)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[65]{0:T(128)}`, `s32[512]{0:T(512)}`, `s32[]{:T(128)}`, `f8e4m3fn[512,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[512,32]{1,0:T(8,128)}`, `s32[1051056,128]{1,0:T(8,128)}`, `s32[64,2,512]{2,1,0:T(2,128)}`
  - Outputs: `f32[512,131072]{1,0:T(8,128)}`
- **`gmm_v2-g_24-m_49152-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.47`** (`567.38 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — [EXTEND 512-tok (step #2)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[49152,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs: `bf16[49152,5120]{1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.7`** (`338.35 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` — [EXTEND 512-tok (step #2)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[513]{0:T(1024)S(1)}`, `s32[2048]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[512,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[512,32]{1,0:T(8,128)S(1)}`, `s32[4325376,128]{1,0:T(8,128)}`
  - Outputs: `f32[512,16384]{1,0:T(8,128)}`
- **`rope.134`** (`63.37 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` — [EXTEND 512-tok (step #2)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[512]{0:T(512)S(1)}`, `bf16[512,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs: `bf16[512,512]{1,0:T(8,128)(2,1)}`
- **`write_packed_fp8_pages.7`** (`4.87 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` — [DECODE bs=16 (c=256)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[17]{0:T(128)}`, `s32[17]{0:T(128)}`, `s32[17]{0:T(128)}`, `s32[16]{0:T(128)}`, `s32[33,128]{1,0:T(8,128)}`, `s32[14598,72,128]{2,1,0:T(8,128)}`
  - Outputs: `s32[14598,72,128]{2,1,0:T(8,128)}`
- **`rope.119`** (`57.07 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` — [EXTEND 1024-tok (step #1)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs: `bf16[1024,512]{1,0:T(8,128)(2,1)}`
- **`gather_page_ids.8`** (`55.16 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` — [EXTEND 1024-tok (step #1)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,512]{1,0:T(8,128)S(1)}`
  - Outputs: `s32[1024,512]{1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.87`** (`3.18 µs/call`, source `/dev/shm/hc_split_sinkhorn_pallas.py:122` — [DECODE bs=16 (c=256)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`rope.108`** (`2.33 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` — [DECODE bs=16 (c=256)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[16]{0:T(128)S(1)}`, `bf16[16,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs: `bf16[16,512]{1,0:T(8,128)(2,1)}`
- **`gather_page_ids.8`** (`28.29 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` — [EXTEND 512-tok (step #2)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[512,512]{1,0:T(8,128)}`, `s32[512,512]{1,0:T(8,128)S(1)}`
  - Outputs: `s32[512,512]{1,0:T(8,128)}`
- **`gather_page_ids.8`** (`1.49 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` — [DECODE bs=16 (c=256)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[16,512]{1,0:T(8,128)}`, `s32[16,512]{1,0:T(8,128)S(1)}`
  - Outputs: `s32[16,512]{1,0:T(8,128)}`
- **`write_packed_fp8_pages.7`** (`4.43 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` — [EXTEND 512-tok (step #2)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[513]{0:T(1024)S(1)}`, `s32[513]{0:T(1024)S(1)}`, `s32[513]{0:T(1024)S(1)}`, `s32[512]{0:T(512)S(1)}`, `s32[33,512]{1,0:T(8,128)}`, `s32[14598,72,128]{2,1,0:T(8,128)}`
  - Outputs: `s32[14598,72,128]{2,1,0:T(8,128)}`
- **`write_packed_fp8_pages.7`** (`3.29 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` — [EXTEND 1024-tok (step #1)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[33,1024]{1,0:T(8,128)}`, `s32[14598,72,128]{2,1,0:T(8,128)}`
  - Outputs: `s32[14598,72,128]{2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.117`** (`2.83 µs/call`, source `/dev/shm/hc_split_sinkhorn_pallas.py:122` — [EXTEND 1024-tok (step #1)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.143`** (`2.77 µs/call`, source `/dev/shm/hc_split_sinkhorn_pallas.py:122` — [EXTEND 512-tok (step #2)] source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`block_topk.call-done.1`** (`16.41 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` — [DECODE bs=16 (c=256)] 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `f32[16,131072]{1,0:T(8,128)}`, `s32[128]{0:T(128)}`
  - Outputs: `s32[16,512]{1,0:T(8,128)}`, `s32[16,2048]{1,0:T(8,128)}`
- **`block_topk.call-done.1`** (`123.25 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` — [EXTEND 1024-tok (step #1)] 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `f32[1024,131072]{1,0:T(8,128)}`, `s32[1024]{0:T(1024)}`
  - Outputs: `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,2048]{1,0:T(8,128)}`
- **`sc_topk_direct_b16_n16384_k512_p1.call-done.7`** (`7.09 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` — [DECODE bs=16 (c=256)] 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `s32[262144]{0:T(1024)}`, `s32[72]{0:T(128)}`
  - Outputs: `s32[32768]{0:T(1024)}`
- **`block_topk.call-done.1`** (`54.41 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` — [EXTEND 512-tok (step #2)] 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `f32[512,131072]{1,0:T(8,128)}`, `s32[512]{0:T(512)}`
  - Outputs: `s32[512,512]{1,0:T(8,128)}`, `s32[512,2048]{1,0:T(8,128)}`
- **`sc_topk_direct_b1024_n16384_k512_p1.call-done.5`** (`28.01 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` — [EXTEND 1024-tok (step #1)] 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `s32[16777216]{0:T(1024)}`, `s32[1032]{0:T(1024)}`
  - Outputs: `s32[524288]{0:T(1024)}`
- **`sc_topk_direct_b512_n16384_k512_p1.call-done.6`** (`10.74 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` — [EXTEND 512-tok (step #2)] 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `s32[8388608]{0:T(1024)}`, `s32[520]{0:T(1024)}`
  - Outputs: `s32[262144]{0:T(1024)}`

### 6.3 `prefill_32k` (`tt_jit_async_traverse_and_compile_compile_mlir_as_strided(9441092830140114386)`)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `distributed_all_reduce.219` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10452.74 | `null` | `[]` |
| #2 | `distributed_all_reduce.212` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 10192.43 | `null` | `[]` |
| #3 | `distributed_all_reduce.247` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8774.49 | `null` | `[]` |
| #4 | `gather_fusion.9` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 8068.59 | `gather_fusion.9` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #5 | `distributed_all_reduce.272` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7992.12 | `null` | `[]` |
| #6 | `distributed_all_reduce.211` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 8490.11 | `null` | `[]` |
| #7 | `fp8_paged_mqa_logits_dense.5` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 8356.29 | `null` | `[]` |
| #8 | `fp8_paged_mqa_logits_dense.4` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 8353.60 | `null` | `[]` |
| #9 | `fp8_paged_mqa_logits_dense.6` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 8350.69 | `null` | `[]` |
| #10 | `gather_fusion.5` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 8015.42 | `gather_fusion.5` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #11 | `distributed_all_reduce.244` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7862.43 | `null` | `[]` |
| #12 | `distributed_all_reduce.253` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7725.38 | `null` | `[]` |
| #13 | `distributed_all_reduce.233` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7641.69 | `null` | `[]` |
| #14 | `distributed_all_reduce.268` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7127.19 | `null` | `[]` |
| #15 | `distributed_all_reduce.238` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7395.86 | `null` | `[]` |
| #16 | `distributed_all_reduce.267` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6916.31 | `null` | `[]` |
| #17 | `distributed_all_reduce.226` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7361.22 | `null` | `[]` |
| #18 | `gather_fusion.7` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 7338.15 | `gather_fusion.7` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #19 | `distributed_all_reduce.266` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6833.33 | `null` | `[]` |
| #20 | `distributed_all_reduce.274` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6805.94 | `null` | `[]` |
| #21 | `gather_fusion` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 7213.22 | `gather_fusion` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #22 | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 7159.89 | `null` | `[]` |
| #23 | `gather_fusion.1` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 7132.63 | `gather_fusion.1` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #24 | `distributed_all_reduce.259` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 7056.83 | `null` | `[]` |
| #25 | `distributed_all_reduce.231` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6923.78 | `null` | `[]` |
| #26 | `distributed_all_reduce.258` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6905.44 | `null` | `[]` |
| #27 | `gather_fusion.3` | `fusion` | `...ang/sglang_tpu/kernels/index_selection/sparsecore_topk.py:1467` | 6780.49 | `gather_fusion.3` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate` |
| #28 | `distributed_all_reduce.225` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6743.90 | `null` | `[]` |
| #29 | `distributed_all_reduce.252` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6652.54 | `null` | `[]` |
| #30 | `distributed_all_reduce.254` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6599.57 | `null` | `[]` |
| #31 | `distributed_all_reduce.239` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6563.78 | `null` | `[]` |
| #32 | `distributed_all_reduce.210` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6558.31 | `null` | `[]` |
| #33 | `distributed_all_reduce.224` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6463.53 | `null` | `[]` |
| #34 | `distributed_all_reduce.246` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6424.74 | `null` | `[]` |
| #35 | `distributed_all_reduce.216` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 6410.77 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 2528.52 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.7` | `custom-call` | `...tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 1873.40 | `null` | `[]` |
| CC | `csa2.189` | `custom-call` | `...sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 1110.46 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 1085.05 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...kspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 55.53 | `null` | `[]` |
| CC | `rope.184.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 19.16 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...ace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 3.90 | `null` | `[]` |
| CC | `hc_split_sinkhorn_pallas.153` | `custom-call` | `/dev/shm/hc_split_sinkhorn_pallas.py:122` | 2.51 | `null` | `[]` |
| SC-CC | `block_topk.call-done.1` | `call-done` | `...ce/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` | 463.67 | `null` | `[]` |
| SC-CC | `sc_topk_direct_b1024_n16384_k512_p1.call-done.4` | `call-done` | `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` | 243.44 | `null` | `[]` |
| SC-CC | `sc_topk_direct_b1024_n65536_k512_p1.call-done.4` | `call-done` | `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` | 143.11 | `null` | `[]` |

#### Custom Call Shapes (`prefill_32k`, verbatim from `get_hlo_text` with `{layout}`)

- **`fp8_paged_mqa_logits_dense.5`** (`8356.29 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[583920,128]{1,0:T(8,128)}`, `s32[64,1,512]{2,1,0:T(1,128)}`
  - Outputs: `f32[1024,65536]{1,0:T(8,128)}`
- **`fp8_paged_mqa_logits_dense.4`** (`8353.60 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[583920,128]{1,0:T(8,128)}`, `s32[64,1,512]{2,1,0:T(1,128)}`
  - Outputs: `f32[1024,65536]{1,0:T(8,128)}`
- **`fp8_paged_mqa_logits_dense.6`** (`8350.69 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[583920,128]{1,0:T(8,128)}`, `s32[64,1,512]{2,1,0:T(1,128)}`
  - Outputs: `f32[1024,65536]{1,0:T(8,128)}`
- **`fp8_paged_mqa_logits_dense.7`** (`7159.89 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[1051056,128]{1,0:T(8,128)}`, `s32[64,2,512]{2,1,0:T(2,128)}`
  - Outputs: `f32[1024,131072]{1,0:T(8,128)}`
- **`gmm_v2-g_24-m_98304-k_5120-act_silu_and_mul_clamp_10.0-n_2560-tm_128-tk_5120-tn_1280.69.lhs_ref`** (`2528.52 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `s8[24,5120,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs: `bf16[98304,2560]{1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.7`** (`1873.40 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[1025]{0:T(1024)S(1)}`, `s32[4096]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)S(1)}`, `s32[8650752,128]{1,0:T(8,128)}`
  - Outputs: `f32[1024,16384]{1,0:T(8,128)}`
- **`csa2.189`** (`1110.46 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[65]{0:T(128)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[64,21]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[1024,512,128]{2,1,0:T(8,128)}`, `f32[1024,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[1024,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs: `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_128-tk_2560-tn_5120.69`** (`1085.05 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,2560]{1,0:T(8,128)(2,1)}`, `s8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs: `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`gather_page_ids.8`** (`55.53 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,512]{1,0:T(8,128)S(1)}`
  - Outputs: `s32[1024,512]{1,0:T(8,128)}`
- **`rope.184.q_hbm`** (`19.16 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs: `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`write_packed_fp8_pages.7`** (`3.90 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[33,1024]{1,0:T(8,128)}`, `s32[14598,72,128]{2,1,0:T(8,128)}`
  - Outputs: `s32[14598,72,128]{2,1,0:T(8,128)}`
- **`hc_split_sinkhorn_pallas.153`** (`2.51 µs/call`, source `/dev/shm/hc_split_sinkhorn_pallas.py:122` — source_file omitted (image-only container path, no running server job to introspect).):
  - Operands: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`, `f32[8]{0:T(128)}`, `f32[32]{0:T(128)}`
  - Outputs: `f32[1,24,8,128]{3,2,1,0:T(8,128)}`
- **`block_topk.call-done.1`** (`463.67 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/block_topk.py:499` — 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `f32[1024,131072]{1,0:T(8,128)}`, `s32[1024]{0:T(1024)}`
  - Outputs: `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,2048]{1,0:T(8,128)}`
- **`sc_topk_direct_b1024_n16384_k512_p1.call-done.4`** (`243.44 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` — 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `s32[16777216]{0:T(1024)}`, `s32[1032]{0:T(1024)}`
  - Outputs: `s32[524288]{0:T(1024)}`
- **`sc_topk_direct_b1024_n65536_k512_p1.call-done.4`** (`143.11 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/sparsecore_topk.py:890` — 8-lane SparseCore Pallas Top-K kernel (SparseCore time; inner custom-call shapes from HLO). source_file omitted (image-only path).):
  - Operands: `s32[67108864]{0:T(1024)}`, `s32[1032]{0:T(1024)}`
  - Outputs: `s32[524288]{0:T(1024)}`

---

## 7. Saved Raw XProf Artifacts

All raw XProf JSON outputs, full spilled `get_top_hlo_ops_full.json` / `get_hlo_stats_full.json`, exported `main_module*.hlo.txt`, DuckDB `query_events_db` outputs, `reconciled_breakdowns.json`, this report (`sglang_v5p16_pallas_hc_sctopk_xprof.md`), and the schema-validated companion JSON (`sglang_v5p16_pallas_hc_sctopk_xprof.md`) are preserved under `<xprof-artifacts>/`.
