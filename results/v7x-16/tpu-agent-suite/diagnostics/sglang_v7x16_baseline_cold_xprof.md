# Full-Device XProf Analysis: DeepSeek-V4.1-Flash-1214 (SGLang-TorchTPU `baseline-cold`, Cloud TPU v7x-16)

- **Status:** `reported` (full TPU-device traces validated on all 3 phases; `xplane_files_with_tpu = 1` per phase)
- **Profiler version:** `xprof 2.24.4` (`python3 -m xprof.cli.xprof_cli`)
- **Workload config (from request):** DeepSeek-V4.1-Flash-1214 on Cloud TPU v7x-16 (Host 0 of 4 independent single-host `2x2x1` replicas; `--tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head --attention-backend dsv4 --kv-cache-dtype bfloat16 --disable-radix-cache`; `SGLANG_DSV4_FP4_EXPERTS=1`, `SGLANG_DSV4_FP4_DEQUANT=0`, `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`; `docker.io/lmsysorg/sglang:nightly-dev-tpu-20261230-9f14796`)
- **Artifacts directory:** `xprof_artifacts/full_device/`

---

## 1. Executive Summary (Measured vs. Inferred)

### Key Measured Results
1. **Per-phase TPU step times & inter-step host bubbles (TPU:0 `XLA Modules`):**
   - **`decode_c16` (pure `DECODE bs=2`/DP-rank, 15 steps):** TPU active forward **`16.40 ms` p50** (`16.46 ms` avg; `15.44 ms/step` XLA Ops self-time), plus **`6.00 ms` p50** inter-step host/launch gap = **`22.58 ms` p50** wall cadence (**`26.6%`** of steady-state wall step time is TPU-idle inter-step gap; whole-capture `device_duty_cycle_percent` is `46.4%` due to an additional `~170 ms` pre-step lead-in).
   - **`decode_c256` (mixed capture: 4 `EXTEND` prefill steps + 11 pure `DECODE bs=32`/DP-rank steps):**
     - **Pure `DECODE bs=32` (11 steps, module `7469625726587204013`):** TPU active forward **`26.18 ms` p50** (`25.97 ms` avg; `24.59 ms/step` XLA Ops self-time), plus **`7.43 ms` p50** inter-step host gap = **`33.05 ms` p50** wall cadence (**`22.5%`** inter-step gap).
     - **Mixed `EXTEND` steps inside capture (4 steps, module `16861237937107964847`):** `285.13 ms` p50 active + `28.64 ms` p50 gap = `314.34 ms` p50 cadence; these 4 prefill steps account for **`77.9%`** of whole-capture TPU active time (`951.3 ms` vs `270.4 ms` for the 11 decode steps), so whole-capture XProf tables on `decode_c256` are heavily skewed toward prefill unless filtered to module `7469625726587204013`.
   - **`prefill_32k` (`EXTEND toks=1024`/DP-rank, 15 steps + 1 tail `173.85 ms` step):** TPU active forward **`239.35 ms` p50** (`244.24 ms` avg; `229.68 ms/step` XLA Ops self-time; 11 steady chunks at `239.1–240.4 ms`, 2 chunks at `288.8–292.9 ms` with `50–58 ms` intra-step idle gaps), plus **`10.56 ms` p50** inter-step gap = **`250.15 ms` p50** wall cadence (**`4.2%`** median inter-step gap; whole-capture `device_duty_cycle_percent` is `89.9%`).
2. **Hardware utilization vs. TPU v7x ceilings (measured via `get_utilization_viewer` periodic hardware counters on TPU:0, and `get_roofline_model` `device_info`):**
   - **TPU v7x per-core ceilings (`get_roofline_model` `device_info`):** Peak BF16-normalized compute = **`1,028,750.0` GFLOP/s (`1,028.75` TFLOP/s)**, Peak HBM BW = **`3,433.0` GiB/s (`3,686.16` GB/s)**, HBM ridge point = **`279.085` FLOP/byte**, Peak VMEM read/write BW = `27,180.0` / `19,932.0` GiB/s, HBM capacity = **`94.74` GiB/core**.
   - **Measured whole-capture hardware counters (`get_utilization_viewer` device 0):**
     - **MXU:** `1.95%` (`decode_c16`), `7.68%` (`decode_c256`), `9.97%` (`prefill_32k`) — dominated by FP8 (`MXU E4M3 + E5M2`: `1.64%` / `5.20%` / `6.93%`) over BF16 (`0.31%` / `2.48%` / `3.04%`). Adjusted by whole-capture `device_duty_cycle_percent` (arithmetic proxy for active-window utilization): `~4.2%` / `~10.2%` / `~11.1%` of peak MXU.
     - **HBM BW:** `9.60%` (`decode_c16`), `18.35%` (`decode_c256`), `22.92%` (`prefill_32k`) — active-adjusted `~20.7%` / `~24.3%` / `~25.5%` of `3,433.0` GiB/s peak. *(Critical cost-model caveat below: XLA's static roofline reports `145.23%` / `89.63%` / `88.34%` HBM BW because it attributes `~2.98 TB` of KV-cache bytes to `0.11 ms` `csa2_publish_words_scales` `async-update` ops!)*
     - **ICI (Read / Write):** `0.30%` / `0.30%` (`decode_c16`), `3.73%` / `3.73%` (`decode_c256`), `5.35%` / `5.35%` (`prefill_32k`).
     - **SparseCore (`SC Vector Issue` / TC-SC concurrency):** `0.70%` (`decode_c16`), `2.38%` (`decode_c256`), `3.82%` (`prefill_32k`), running **`98.6%–99.9%` concurrent** with TensorCore `XLA Ops`.
     - **Peak HBM usage (`get_memory_profile`):** `88.25–88.32 GiB` / `94.74 GiB` (`93.15%–93.22%` utilization, `6.56 GiB` stack reservation, `81.68–81.76 GiB` heap, `6.42–6.49 GiB` free, `0.18%` fragmentation).
3. **LLO / VREG Spills:** **`UNAVAILABLE` (`reason: LLO_DATA_ABSENT`)** in all three traces because `--xla_xprof_register_llo_debug_info=true` was not exported in `LIBTPU_INIT_ARGS` at server startup. Pallas custom calls (`gmm_v2`, `csa2`, `fp8_*_mqa_logits`, `rope`) therefore read as opaque blocks to XLA's cost model and cannot be inspected for static VREG spills without re-capturing with that flag.

### Top Inferred Optimization Opportunities (Quantified)
1. **Eliminate inter-step host/sync bubbles in decode (`26.6%` of `decode_c16` wall step = `6.00 ms/step`; `22.5%` of `decode_c256` wall step = `7.43 ms/step`):** Host-side `tt_jit_where` semaphore waits, `CopyTpuToCpu`, and `gloo` sync leave TPU:0/TPU:1 idle between every forward graph.
2. **Replace full-replicated MoE `distributed_all_reduce` (`twolevel_allreduce.py:624`) with `reduce-scatter` or overlapped EP combine (`17.6%` active in `decode_c16`, `18.4%` active in `decode_c256` pure decode, `29.5%` active = `67.75 ms/step` in `prefill_32k`):** 40 synchronous blocking `all-reduce` calls per step operate on the full replicated `[8*B, 5120]` buffer (`80 MiB` in `prefill_32k`, taking `1.69–2.96 ms/call` despite `5.35%` ICI counter utilization — exposing redundant broadcast + cross-rank barrier skew across DP/EP=8).
3. **Fix scalar/unvectorized `gather_fusion` in `selection.py:64` (`13.88 ms/step` = `5.84%` active `prefill_32k`, `#1–#4` single hottest ops) and `vl_routing.py:104-105` (`23.29 ms/step` = `10.14%` active `prefill_32k`):** Four `selection.py:64` `gather_fusion` ops each take **`3.47 ms`** to gather just `2 MiB` (`s32[524288]` from `s32[1024,2048]` in VMEM) at `0.01%` HBM BW (`~0.6 GB/s`); `vl_routing.py:105` `gather_fusion` takes `324 us × 40 = 13.0 ms/step` to gather `192 KiB` per layer.
4. **Fix redundant full-table `cos_sin_cache_hbm_ref` layout transpose (`0.69 ms/step` = `4.45%` active `decode_c16`, `2.80%` active `decode_c256`):** Two `copy` ops transpose the entire `256 MiB` 1M-token RoPE cache `f32[1048576,64]{0,1} -> {1,0}` on **every single step** (`#2` and `#3` hottest ops in both decode phases). Pre-storing in `{1,0}` eliminates `1.0 GiB/step` of wasted HBM bandwidth immediately.
5. **Fuse mHC (`deepseek_v4_mhc.py`) (`10.75%` active `decode_c16`, `6.10%` active `decode_c256`, `8.54%` active `prefill_32k`):** Emits **12,240 tiny `copy` ops** at `deepseek_v4.py:734-735 <- deepseek_v4_mhc.py:465` in `decode_c16` and heavy `f32[1024,4,5120]` HBM round-trips (`19.62 ms/step`) in `prefill_32k`.
6. **Tune MoE FP4 `gmm_v2` (`15.97%` active `decode_c16`, `18.60%` active `decode_c256`, `13.82%` active `prefill_32k`) and CSA2 decode attention (`5.41%` -> `11.11%` active from `c16` to `c256`)** after re-capturing with `--xla_xprof_register_llo_debug_info=true` to inspect static MXU/VPU schedules and VREG spills.
7. **Engram (`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`) is NOT a bottleneck:** Device Engram ops account for `<1.0%` of active TPU time across all 3 phases (`0.15 ms/step` in `decode_c16`, `0.16 ms/step` in `decode_c256`, `1.09 ms/step` in `prefill_32k`), and host H2D transfer/wait (`engram::h2d_submit`/`h2d_wait`/`slot_consumer_wait`) is `<0.15 ms/step`.

---

## 2. Trace Coverage & Measurement Caveats

All three captures come from **Chip 0 (`TP-0-DP-0-EP-0`)** on Host 0 (`tpu-host0`), tracing both TensorCores of Chip 0 (`/device:TPU:0` and `/device:TPU:1`) plus all 4 SparseCores on Chip 0 (`TPU:0/1 SparseCore 0/1`) and `/host:CPU`. **Chips 1–3 (`TPU:2` through `TPU:7`, TP/DP/EP ranks 2–7) are not traced.**

| Phase | Trace File Size | `/device:TPU:0` XLA Ops (Excl. 94,039 Counters) | `/device:TPU:1` XLA Ops | Chip 0 SparseCore Ops (`SC Ops` + `TEC 0`) | Coverage Note |
|---|---:|---:|---:|---:|---|
| `decode_c16` | `247 MiB` (`259.1 MB`) | `350,259` (`234.35 ms`) | `350,250` (`234.30 ms`) | `TPU:0 SC0: 21,526`, `SC1: 17,941`; `TPU:1 SC0: 18,416`, `SC1: 18,401` | 2 of 8 cores (Chip 0) fully covered; periodic HW counters on TPU:0 only; ranks 2–7 untraced. |
| `decode_c256` | `387 MiB` (`405.8 MB`) | `267,591` (`1,225.04 ms`) | `267,468` (`1,225.00 ms`) | `TPU:0 SC0: 155,959`, `SC1: 149,217`; `TPU:1 SC0: 141,771`, `SC1: 136,072` | 2 of 8 cores (Chip 0) fully covered; capture spans **4 EXTEND + 11 DECODE** steps; ranks 2–7 untraced. |
| `prefill_32k` | `458 MiB` (`479.9 MB`) | `306,163` (`3,675.75 ms`) | `306,126` (`3,675.65 ms`) | `TPU:0 SC0: 498,253`, `SC1: 492,823`; `TPU:1 SC0: 453,950`, `SC1: 440,094` | 2 of 8 cores (Chip 0) fully covered; capture spans **15 EXTEND-1024 + 1 tail EXTEND** steps; ranks 2–7 untraced. |

### What the Cost Model Cannot See (Critical Caveats)
1. **Opaque custom calls (`11.34%` / `14.37%` / `14.07%` of device self-time):** `gmm_v2`, `csa2`, `fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`, `rope`, `gather_page_ids`, and `write_packed_fp8_pages` carry `0` FLOPs in XLA's static cost model (`flops_provenance: "mixed"`, `derived_flops_fraction: 0.0`, `has_opaque_custom_calls: true`). Thus `get_roofline_model` `compute_efficiency_percent` (`4.58%` / `43.05%` / `58.46%`) is NOT comparable to physical MXU utilization and excludes custom-call FLOPs.
2. **XLA Roofline HBM BW inflation (`145.23%` in `decode_c16`):** In `decode_c16`, `get_hlo_op_profile` attributes `2,977,459,441,920` bytes (`2.98 TB`) to 100 `async-update` ops (`csa2_publish_words_scales.call-start.*.update`, total time `0.108 ms`), inflating XLA's static `hbm_bw_gibs` to `4,985.82 GiB/s` (`145.23%` of peak `3,433.0 GiB/s`). **Always use `get_utilization_viewer` hardware performance counters (`9.60%` / `18.35%` / `22.92%` capture-wide) for physical HBM bandwidth utilization.**
3. **`get_utilization_viewer` counter denominator:** Periodic counters divide achieved cycles/bytes by the free-running TensorCore clock over the whole capture (including idle gaps). Active-window utilization proxies (`counter / duty_cycle`) are explicitly marked as derived arithmetic.
4. **Missing LLO debug info (`LLO_DATA_ABSENT`):** Static LLO bundle utilization, register pressure, and VREG spills cannot be extracted from these captures; re-capture with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` (without `--xla_xprof_enable_custom_call_tracing=true`).
5. **Cross-rank visibility:** Because only Chip 0 (`TPU:0–1`) is traced out of 8 TP/DP/EP ranks, collective wait time (`distributed_all_reduce`, `all-gather`) includes any compute/scheduling straggler wait from untraced ranks `TPU:2–7`.

---

## 3. Per-Phase Step Timing & Hardware Utilization vs. TPU v7x Ceilings

### 3.1 TPU v7x Hardware Ceilings (`get_roofline_model` `device_info` + `get_memory_profile`)
- **Peak BF16-normalized compute:** `1,028,750.0` GFLOP/s (`1,028.75` TFLOP/s per core)
- **Peak HBM bandwidth:** `3,433.0` GiB/s (`= 3,686.16` GB/s per core; `HBM ridge point = 1,028,750 / 3,686.16 = 279.085` FLOP/byte)
- **Peak VMEM read / write bandwidth:** `27,180.0` GiB/s / `19,932.0` GiB/s (ridge points `35.25` / `48.07` FLOP/byte)
- **HBM capacity per core:** `94.74` GiB

### 3.2 Consolidated Per-Phase Metrics Table

| Metric (Tool) | `decode_c16` (`DECODE bs=2`) | `decode_c256` (`4 EXTEND` + `11 DECODE bs=32`) | `prefill_32k` (`15 EXTEND-1024` + `1 tail`) |
|---|---:|---:|---:|
| **Pure-phase TPU Active Forward Time** (`query_events_db`, `XLA Modules` TPU:0) | **`16.40 ms` p50** (`16.46` avg; `15.92–17.41`) | **DECODE:** **`26.18 ms` p50** (`25.97` avg)<br>*(EXTEND: `285.13 ms` p50)* | **EXTEND-1024:** **`239.35 ms` p50** (`244.24` avg)<br>*(Tail: `173.85 ms`)* |
| **Inter-Step TPU Idle Gap** (`query_events_db`, `XLA Modules` TPU:0) | **`6.00 ms` p50** (`6.06` avg; `26.6%` of cadence) | **DECODE:** **`7.43 ms` p50** (`7.47` avg; `22.5%` of cadence) | **EXTEND-1024:** **`10.56 ms` p50** (`15.96` avg; `4.2%` p50) |
| **Steady-State Wall Step Cadence** (`query_events_db`, `XLA Modules` TPU:0) | **`22.58 ms` p50** (`22.54` avg) | **DECODE:** **`33.05 ms` p50** (`33.38` avg) | **EXTEND-1024:** **`250.15 ms` p50** (`260.63` avg) |
| **XProf `step_time_ms`** (`get_kpi_metrics`, no step markers) | `"0.00"` (`get_step_trace`: `NO_DATA`) | `"0.00"` (`get_step_trace`: `NO_DATA`) | `"0.00"` (`get_step_trace`: `NO_DATA`) |
| **Device Duty Cycle / Idle** (`get_overview`) | **`46.4%`** / `44.7%` idle | **`75.5%`** / `24.3%` idle | **`89.9%`** / `12.7%` idle |
| **HW MXU Utilization — Whole Capture** (`get_utilization_viewer` dev0) | **`1.95%`** (`BF16 0.31%`, `FP8 1.64%`, `matpush 5.59%`) | **`7.68%`** (`BF16 2.48%`, `FP8 5.20%`, `matpush 7.05%`) | **`9.97%`** (`BF16 3.04%`, `FP8 6.93%`, `matpush 7.27%`) |
| **Derived Active-Window MXU Proxy** (`MXU / duty_cycle`, arithmetic) | `~4.20%` of `1,028.75` TFLOP/s | `~10.17%` of `1,028.75` TFLOP/s *(mixed)* | `~11.09%` of `1,028.75` TFLOP/s |
| **HW HBM BW Utilization — Whole Capture** (`get_utilization_viewer` dev0) | **`9.60%`** (`Rd 87.8% / Wr 12.2%`) | **`18.35%`** (`Rd 69.75% / Wr 30.25%`) | **`22.92%`** (`Rd 66.16% / Wr 33.84%`) |
| **Derived Active-Window HBM BW Proxy** (`HBM / duty_cycle`, arithmetic) | `~20.69%` (`~710` GiB/s of `3,433` GiB/s) | `~24.30%` (`~834` GiB/s of `3,433` GiB/s) | `~25.50%` (`~875` GiB/s of `3,433` GiB/s) |
| **HW ICI Utilization (Read / Write)** (`get_utilization_viewer` dev0) | **`0.30%`** / **`0.30%`** | **`3.73%`** / **`3.73%`** | **`5.35%`** / **`5.35%`** |
| **HW Vector ALU / Scalar / XLU / VMEM Ld-St** (`get_utilization_viewer` dev0) | `3.13%` / `2.26%` / `0.27%` / `3.76%–2.24%` | `15.04%` / `9.57%` / `1.03%` / `9.65%–8.05%` (VPU `10.17%`) | `19.24%` / `12.50%` / `1.36%` / `11.40%–9.68%` (VPU `13.52%`) |
| **HW SparseCore (`SC Vector Issue`) / Clocks Skipped** (`get_utilization_viewer`) | `0.70%` / `0.34%` (LDIDT droop) | `2.38%` / `0.90%` | `3.82%` / `1.03%` |
| **TC–SC Concurrent Execution Ratio** (`analyze_async_overlap`) | **`98.58%`** (`31.59 ms` of `32.04 ms` SC busy) | **`99.69%`** (`209.16 ms` of `209.81 ms` SC busy) | **`99.87%`** (`679.44 ms` of `680.30 ms` SC busy) |
| **Async Op Overlap Ratio** (`analyze_async_overlap`) | **`85.68%`** (`317.8 ms` exposed / `2,218.8 ms` span) | **`73.27%`** (`1,545.7 ms` exposed / `5,781.8 ms` span) | **`73.29%`** (`4,313.4 ms` exposed / `16,149.4 ms` span) |
| **XLA Static Roofline (Cost-Model Caveat)** (`get_roofline_model`) | `bound_by=HBM`, `145.23%` HBM (corrupted by `async-update`), `4.58%` compute eff, `b_OI=8.80` | `bound_by=HBM`, `89.63%` HBM, `43.05%` compute eff, `b_OI=134.07` | `bound_by=HBM`, `88.34%` HBM, `58.46%` compute eff, `b_OI=184.69` |
| **Peak HBM Memory** (`get_memory_profile`) | `88.25 / 94.74 GiB` (`93.15%`, `6.56 GiB` stack) | `88.31 / 94.74 GiB` (`93.22%`, `6.56 GiB` stack) | `88.32 / 94.74 GiB` (`93.22%`, `6.56 GiB` stack) |
| **LLO Analysis / VREG Spills** (`get_llo_analysis`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) | `UNAVAILABLE` (`LLO_DATA_ABSENT`) |

---

## 4. Exact Per-Phase Architecture Block Breakdown (Pure Phase Modules, Stack-Attributed)

Computed from `get_hlo_stats --limit=0` filtered strictly to each phase's pure forward `program_id` (isolating `DECODE bs=32` module `7469625726587204013` from the 4 mixed `EXTEND` steps in `decode_c256`). Percentages are of **active TPU XLA Ops self-time** (`15.44 ms/step`, `24.59 ms/step`, and `229.68 ms/step` per core).

| Architecture Block | `decode_c16` (`bs=2`, 15 steps; `15.44 ms/step` active) | `decode_c256` (`bs=32`, 11 steps; `24.59 ms/step` active) | `prefill_32k` (`toks=1024`, 15 steps; `229.68 ms/step` active) |
|---|---:|---:|---:|
| **Collectives — MoE TP/EP `distributed_all_reduce`** (`twolevel_allreduce.py:624`) | `2.71 ms` (**`17.58%`**) | `4.52 ms` (**`18.39%`**) | **`67.75 ms` (`29.50%`)** |
| **Collectives — DP-Attn `all-gather` (SC `async-done`)** (`dp_attention.py:778`) | `0.66 ms` (`4.25%`) | `0.79 ms` (`3.22%`) | `14.94 ms` (`6.51%`) |
| **MoE — FP4 `gmm_v2` grouped matmul** (`gmm_v2.py:2497`) | `2.46 ms` (**`15.97%`**) | **`4.57 ms` (`18.60%`)** | `31.75 ms` (**`13.82%`**) |
| **MoE — Dispatch / Combine / Shared Expert** (`ragged_gather_reduce_v2.py`, `fused_moe_op.py`) | `1.74 ms` (**`11.27%`**) | `3.52 ms` (**`14.32%`**) | `12.81 ms` (`5.58%`) |
| **MoE — Routing & TopK** (`vl_routing.py:104-105`, `fused_moe_op.py:607`) | `0.54 ms` (`3.51%`) | `1.06 ms` (`4.31%`) | **`23.29 ms` (`10.14%`)** |
| **Attention — QKV / O FP8 Projections & Prep** (`fp8_linear.py:410`, `deepseek_v4.py:641`) | `2.76 ms` (**`17.89%`**) | `2.91 ms` (**`11.84%`**) | `16.86 ms` (`7.34%`) |
| **Attention — CSA2 Sparse Attention Kernel** (`csa2.py:929`) | `0.83 ms` (`5.41%`) | `2.73 ms` (**`11.11%`**) | `13.31 ms` (`5.79%`) |
| **Attention — Indexer (FP8 MQA logits + `selection.py:64` gather + `block_topk`)** | `0.30 ms` (`1.97%`) | `0.82 ms` (`3.34%`) | **`20.23 ms` (`8.81%`)** |
| **Attention — RoPE Custom-Call** (`rope.py:485`) | `0.22 ms` (`1.45%`) | `0.30 ms` (`1.21%`) | `1.48 ms` (`0.64%`) |
| **mHC (Manifold-Constrained Hyper-Connections)** (`deepseek_v4_mhc.py`, `deepseek_v4.py:722-735`) | `1.66 ms` (**`10.75%`**) | `1.50 ms` (`6.10%`) | `19.62 ms` (**`8.54%`**) |
| **DataFmt — `cos_sin_cache_hbm_ref` Full-Table Transpose Copy** | `0.69 ms` (**`4.45%`**) | `0.69 ms` (`2.80%`) | `0.67 ms` (`0.29%`) |
| **LM Head / Logits Processor** (`logits_processor.py:1759`) | `0.48 ms` (`3.08%`) | `0.51 ms` (`2.06%`) | `0.50 ms` (`0.22%`) |
| **Engram (Device Gating / Linear + Host-Table)** (`engram.py`, `engram_host.py`) | `0.15 ms` (`0.95%`) | `0.16 ms` (`0.66%`) | `1.09 ms` (`0.48%`) |
| **Dense Layer / RMSNorm / Other DataFmt & Misc** | `0.23 ms` (`1.47%`) | `0.50 ms` (`2.04%`) | `5.38 ms` (`2.34%`) |
| **Sum (Active TPU XLA Ops / step)** | **`15.44 ms` (`100.0%`)** | **`24.59 ms` (`100.0%`)** | **`229.68 ms` (`100.0%`)** |
| *Inter-step TPU Idle Gap (external to active XLA Ops)* | *`+6.00 ms` p50 (`26.6%` of `22.58 ms` wall)* | *`+7.43 ms` p50 (`22.5%` of `33.05 ms` wall)* | *`+10.56 ms` p50 (`4.2%` of `250.15 ms` wall)* |

---

## 5. Deep-Dive Diagnostics on Key Bottlenecks

### 5.1 MoE Collectives (`distributed_all_reduce` + DP-Attn `all-gather`)
- **`distributed_all_reduce`** (`layers/moe/utils.py:1038 -> twolevel_allreduce.py:624`, 40 calls/step across `replica_groups={{0,1,2,3,4,5,6,7}}`):
  - `decode_c16`: `bf16[64,5120]{1,0:T(8,128)(2,1)S(1)}` (`0.625 MiB`) — `68 us` avg, `134 us` max (`2.71 ms/step`, `17.58%` active).
  - `decode_c256`: `bf16[256,5120]{1,0:T(8,128)(2,1)S(1)}` (`2.5 MiB`) — `113 us` avg, `177 us` max (`4.52 ms/step`, `18.39%` active).
  - `prefill_32k`: `bf16[8192,5120]{1,0:T(8,128)(2,1)}` (**`80.0 MiB`**) — **`1.69 ms` avg, `2.96 ms` max** (`67.75 ms/step`, **`29.50%` active**).
- **Why this is severe:** (1) With `--attn-dp-size 8`, each rank only needs its own `[B, 5120]` slice (`[1024,5120]` in prefill) after MoE, yet `twolevel_allreduce` runs a full `all-reduce` over `[8*B, 5120]` instead of `reduce-scatter` (doubling ICI traffic). (2) The `all-reduce` is synchronous and unoverlapped with compute. (3) The wide per-layer spread (`1.69–2.96 ms` on identical `80 MiB` shapes) combined with `5.35%` ICI counter utilization indicates cross-rank barrier/straggler wait across the 8 EP/DP ranks.

### 5.2 Unvectorized VMEM `gather_fusion` in Indexer `selection.py:64` & MoE `vl_routing.py:105`
- **`selection.py:64:12`** (`gather_fusion.0..3`, 4 ops/step in `prefill_32k`): Gathers `s32[524288]{0:T(1024)S(1)}` (`2 MiB`) from `s32[1024,2048]{1,0:T(8,128)S(1)}` in VMEM, fused with `and, broadcast, concatenate, constant, custom-call, gather, reshape, shift-right-logical, transpose`. Takes **`3.47 ms` PER CALL (`13.88 ms/step`, `5.84%` active)** at `0.01%` HBM utilization (`~0.6 GB/s` effective).
- **`vl_routing.py:105:0`** (`gather_fusion.122` et al., 40 layers): Gathers `f32[49152]` (`192 KiB`) from `f32[8192,384]` in VMEM (`324 us/call` in `prefill_32k` = `13.0 ms/step`), paired with `vl_routing.py:104` `topk.180` (`~10 ms/step`), totaling `23.29 ms/step` (`10.14%` active).

### 5.3 Redundant `cos_sin_cache_hbm_ref` Layout Transpose (`0.69 ms/step` Every Step)
- Exact HLO instruction: `copy.24075.cos_sin_cache_hbm_ref = f32[1048576,64]{1,0:T(8,128)} copy(f32[1048576,64]{0,1:T(8,128)})` (and identical second copy `copy.24420` in `decode_c16`, `copy.9735`/`copy.9705` in `decode_c256`, `copy.3040` in `prefill_32k`).
- Every forward pass copies and transposes the full `256 MiB` 1M-position RoPE table twice (`1.0 GiB` HBM traffic/step, `~344 us × 2 = 688 us/step`, `4.45%` of `decode_c16` active time, `2.80%` of `decode_c256` active time) solely because the parameter arrives in `{0,1}` layout while `rope` expects `{1,0}`.

### 5.4 mHC (`deepseek_v4_mhc.py`) Overhead
- Accounts for **`10.75%`** (`1.66 ms/step`) of `decode_c16`, **`6.10%`** (`1.50 ms/step`) of `decode_c256`, and **`8.54%`** (`19.62 ms/step`) of `prefill_32k`.
- In `decode_c16`, `deepseek_v4.py:734-735 <- hooks.py:529 <- deepseek_v4_mhc.py:465` spawns **`12,240` separate `copy` ops** (`0.53 ms/step`), alongside Sinkhorn/residual mixing fusions (`fusion.4170`, `divide_multiply_fusion`). In `prefill_32k`, `deepseek_v4_mhc.py:655` (`multiply_reduce_fusion` over `f32[1024,4,5120]`) and `hooks.py:519-520` dominate (`19.62 ms/step`).

### 5.5 MoE FP4 `gmm_v2` & SparseCore Offload
- `gmm_v2` executes 80 calls/step (40 layers × up/gate `k=2560 -> n=5120` + down `k=5120 -> n=5120`, `48` local experts/rank in packed `u8` FP4 with `f32` block scales):
  - `decode_c16` (`m=384`): `73.6 us` up + `32.7 us` down (`2.46 ms/step`, `15.97%` active). Note `bs=2` per DP rank is padded 4× to 8 tokens/rank (`m=384`).
  - `decode_c256` (`m=1536`): `168.1 us` up + `63.8 us` down (`4.57 ms/step`, `18.60%` active).
  - `prefill_32k` (`m=49152`): `670.3 us` up + `441.4 us` down (`31.75 ms/step`, `13.82%` active).
- SparseCore offloads (`all-gather`, `sc_ragged_gather_v2`, `sc_ragged_gather_reduce_v2`, `block_topk`, `sparsecore_topk`) run `98.6%–99.9%` concurrently with TensorCore, with only `0.7%–3.8%` `SC Vector Issue` utilization — leaving abundant SparseCore headroom to offload `selection.py:64` and `vl_routing.py:105` gathers.

### 5.6 `prefill_32k` Step 13–14 Intra-Step Stalls & Tail JIT Compilation
- Steps 13 & 14 (`[2990–3278ms]` = `288.8 ms`, `[3300–3593ms]` = `292.9 ms`) carried identical `XLA Ops` self-time (`238.5 ms` / `234.8 ms`) to steady steps 2–12 (`239.2 ms`), but incurred **`50–58 ms` of intra-step TPU idle stall** (plus a `64.8 ms` gap between `gather_fusion` and `copy-start.565` at `t=3293.7 ms`) coinciding with 4 live `PJRT_Client_Compile` calls (`126.95 ms` total on `tt_jit_cat` and `tt_jit_new_zeros`) triggered by the uncached `toks=194` tail chunk.

---

## 6. Ranked Levers Table (Per Trace, Descending by Share of Steady-State Phase Wall Step Time)

### 6.1 `decode_c16` (`phase: decode`, baseline `22.58 ms` p50 wall cadence = `16.40 ms` TPU active + `6.00 ms` gap)
| Rank | Kind | Share (`wall` / `active`) | Source Tool | Cost Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `host-critical-path` | **`26.6%`** (`6.00 ms/step`) | `query_events_db` | Inter-step TPU idle gap between `16.40 ms` decode steps (`46.4%` capture duty cycle); host blocked on `tt_jit_where` semaphore & `CopyTpuToCpu`. | Overlap scheduler batch prep with async TPU execution and remove per-step host-TPU sync barriers. |
| 2 | `exposed-collective` | **`14.9%`** / `21.8%` (`3.37 ms`) | `get_hlo_stats, query_events_db` | 40 blocking MoE `distributed_all_reduce` (`bf16[64,5120]`, `2.71 ms/step`) + 40 DP-Attn `all-gather` (`0.66 ms/step`); HW ICI only `0.30%`. | Replace replicated MoE `all-reduce` with `reduce-scatter` to DP slices; tighten `bs=2 -> 8` padding. |
| 3 | `kernel-block` | **`10.9%`** / `16.0%` (`2.46 ms`) | `get_hlo_stats, query_events_db` | MoE FP4 `gmm_v2` (`gmm_v2-g_48-m_384-k_2560-...`, 80 calls/step; `source_file` omitted without image introspection). | Re-capture with `--xla_xprof_register_llo_debug_info=true` for LLO/VREG spill audit; shrink `m=384` padding bucket for low concurrency. |
| 4 | `sharding-overhead` | **`10.1%`** / `14.8%` (`2.28 ms`) | `get_hlo_stats, query_events_db` | MoE dispatch/combine (`ragged_gather_reduce_v2`, `ragged_gather_v2`: `1.74 ms`) + `vl_routing` (`0.54 ms`). | Fuse ragged gather-reduce and offload remaining TC gather/slice ops to SparseCore (`0.7%` busy). |
| 5 | `other` | **`7.4%`** / `10.8%` (`1.66 ms`) | `get_hlo_stats, query_events_db` | mHC (`deepseek_v4_mhc.py`) emits 12,240 tiny `copy` ops (`deepseek_v4.py:734-735`) + Sinkhorn/mixing fusions. | Fuse mHC stream-mixing and eliminate the 12k HBM/VMEM copies. |
| 6 | `kernel-block` | **`6.0%`** / `8.8%` (`1.35 ms`) | `get_hlo_stats, query_events_db` | Attention CSA2 (`csa2.63`, `0.83 ms`), FP8 MQA indexer (`0.30 ms`), RoPE (`0.22 ms`); `source_file` omitted without image introspection. | Re-capture with LLO debug info to inspect CSA2 decode schedule. |
| 7 | `sharding-overhead` | **`3.0%`** / `4.5%` (`0.69 ms`) | `get_hlo_stats, get_graph_viewer` | 2× full-table `256 MiB` HBM layout transpose of `cos_sin_cache_hbm_ref` (`{0,1} -> {1,0}`, `344 us` each). | Pre-store `cos_sin_cache` once in `{1,0}` layout matching `rope`. |

### 6.2 `decode_c256` (`phase: decode`, pure `DECODE bs=32` `33.05 ms` p50 wall cadence = `26.18 ms` TPU active + `7.43 ms` gap)
| Rank | Kind | Share (`wall` / `active`) | Source Tool | Cost Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `host-critical-path` | **`22.5%`** (`7.43 ms/step`) | `query_events_db` | Inter-step TPU idle gap between `26.18 ms` `DECODE bs=32` steps (plus `gloo` skew during mixed EXTEND→DECODE transition). | Overlap host batch preparation with async TPU step execution. |
| 2 | `exposed-collective` | **`16.1%`** / `21.6%` (`5.31 ms`) | `get_hlo_stats, query_events_db` | 40 blocking MoE `distributed_all_reduce` (`bf16[256,5120]`, `4.52 ms/step`) + 40 DP-Attn `all-gather` (`0.79 ms/step`); HW ICI `3.73%`. | Replace full-buffer MoE `all-reduce` with `reduce-scatter` back to `[32,5120]` DP slices; overlap with shared expert. |
| 3 | `sharding-overhead` | **`13.9%`** / `18.6%` (`4.58 ms`) | `get_hlo_stats, query_events_db` | MoE dispatch/combine (`ragged_gather_reduce_v2`: `3.52 ms`) + `vl_routing` (`1.06 ms`). | Fuse ragged gather-reduce and offload TC gathers to SparseCore (`2.38%` busy). |
| 4 | `kernel-block` | **`13.8%`** / `18.6%` (`4.57 ms`) | `get_hlo_stats, query_events_db` | MoE FP4 `gmm_v2` (`gmm_v2-g_48-m_1536-k_2560-...`, 80 calls/step; `168 us` up + `64 us` down; `source_file` omitted). | Re-capture with LLO debug info and autotune `tm/tk/tn` tiles for `m=1536`. |
| 5 | `kernel-block` | **`10.7%`** / `14.5%` (`3.55 ms`) | `get_hlo_stats, query_events_db` | Attention CSA2 (`csa2.74`, `2.73 ms/step`, `64.5 us/call`) + FP8 MQA indexer (`0.82 ms/step`; `source_file` omitted). | Tune CSA2 decode tiling and inspect LLO schedule after re-capture with LLO debug info. |
| 6 | `other` | **`4.5%`** / `6.1%` (`1.50 ms`) | `get_hlo_stats, query_events_db` | mHC stream mixing & copies (`deepseek_v4_mhc.py`). | Fuse mHC stream-mixing ops. |
| 7 | `sharding-overhead` | **`2.1%`** / `2.8%` (`0.69 ms`) | `get_hlo_stats, get_graph_viewer` | 2× full-table `256 MiB` `cos_sin_cache_hbm_ref` transpose (`345 us` each). | Pre-store `cos_sin_cache` in `{1,0}` layout. |

### 6.3 `prefill_32k` (`phase: prefill`, `EXTEND toks=1024` `250.15 ms` p50 wall cadence = `239.35 ms` TPU active + `10.56 ms` gap)
| Rank | Kind | Share (`wall` / `active`) | Source Tool | Cost Summary | Next Step |
|---:|---|---:|---|---|---|
| 1 | `exposed-collective` | **`33.1%`** / `36.0%` (`82.69 ms`) | `get_hlo_stats, query_events_db` | 40 blocking MoE `distributed_all_reduce` (`bf16[8192,5120]` = `80 MiB`, `67.75 ms/step`, `1.69–2.96 ms/call`) + 40 DP-Attn `all-gather` (`14.94 ms/step`); HW ICI only `5.35%`. | Replace full-buffer `[8192,5120]` MoE `all-reduce` with `reduce-scatter` (`[1024,5120]`) or overlapped EP `all-to-all`; balance token load across DP/EP=8 ranks. |
| 2 | `sharding-overhead` | **`14.4%`** / `15.7%` (`36.10 ms`) | `get_hlo_stats, query_events_db` | MoE `vl_routing.py:104-105` (`topk.180` + slow `gather_fusion` `324 us × 40`: `23.29 ms/step`) + dispatch/combine/shared (`12.81 ms/step`). | Vectorize or offload `vl_routing.py:104-105` gather & top-k to SparseCore (`3.82%` busy). |
| 3 | `kernel-block` | **`12.7%`** / `13.8%` (`31.75 ms`) | `get_hlo_stats, query_events_db` | MoE FP4 `gmm_v2` (`gmm_v2-g_48-m_49152-k_2560-...`, 80 calls/step; `670 us` up + `441 us` down; whole-capture HW MXU only `9.97%`; `source_file` omitted). | Re-capture with LLO debug info to check VREG spills and MXU pipeline utilization on `m=49152`. |
| 4 | `kernel-block` | **`8.1%`** / `8.8%` (`20.23 ms`) | `get_hlo_stats, get_roofline_model` | Indexer `selection.py:64` `gather_fusion.0..3` (`4 × 3.47 ms = 13.88 ms/step` gathering `2 MiB` at `0.01%` HBM BW!) + FP8 MQA logits & `block_topk` (`6.35 ms/step`; `source_file` omitted). | Rewrite `selection.py:64` `gather_fusion` as a vectorized Pallas/SparseCore gather (~13.5 ms/step immediate win). |
| 5 | `other` | **`7.8%`** / `8.5%` (`19.62 ms`) | `get_hlo_stats, query_events_db` | mHC (`deepseek_v4_mhc.py:655`, `f32[1024,4,5120]` reductions + `hooks.py:519-520`). | Fuse mHC stream-mixing in bf16/VMEM. |
| 6 | `kernel-block` | **`5.3%`** / `5.8%` (`13.31 ms`) | `get_hlo_stats, query_events_db` | Attention CSA2 (`csa2.136`, `270.9 us/call`; `source_file` omitted). | Re-capture with LLO debug info to audit CSA2 prefill schedule. |
| 7 | `host-critical-path` | **`4.2%`** (`10.56 ms` p50 gap) | `query_events_db` | Inter-step gap (`10.56 ms` p50, `75.1 ms` max) + `50–58 ms` intra-step stalls on steps 13–14 + 4 live `PJRT_Client_Compile` calls (`126.95 ms`) on tail chunk `toks=194`. | Pre-warm tail chunk shapes at startup to eliminate live JIT recompilation. |

---

## 7. Top Hot Ops & Custom Calls (Provenance, Fusion, and Exact Call Shapes)

Full machine-readable rows (including every custom-call family's exact operand and output shapes with `{layout}` suffixes verbatim from `get_graph_viewer --output_type=short_txt`) are returned in `traces[*].hot_ops` and saved in `full_device/{decode_c16,decode_c256,prefill_32k}/hot_ops_verified.json` and `extracted_hlo_shapes.json`.

### Key Custom-Call Shapes Summary Across Phases
| Custom Call | `decode_c16` (`bs=2`, padded `8`) | `decode_c256` (`bs=32`) | `prefill_32k` (`toks=1024`) |
|---|---|---|---|
| `gmm_v2` (up/gate, `k=2560->5120`) | `bf16[384,2560]` × `u8[48,1280,5120]` -> `bf16[384,5120]` (`73.6 us`) | `bf16[1536,2560]` × `u8[48,1280,5120]` -> `bf16[1536,5120]` (`168.1 us`) | `bf16[49152,2560]` × `u8[48,1280,5120]` -> `bf16[49152,5120]` (`670.3 us`) |
| `gmm_v2` (down, `k=5120->5120`) | `bf16[384,5120]` × `u8[48,2560,5120]` -> `bf16[384,5120]` (`32.7 us`) | `bf16[1536,5120]` × `u8[48,2560,5120]` -> `bf16[1536,5120]` (`63.8 us`) | `bf16[49152,5120]` × `u8[48,2560,5120]` -> `bf16[49152,5120]` (`441.4 us`) |
| `csa2` | `out: bf16[8,64,512]{2,1,0:T(8,128)(2,1)}` (`15.2 us`) | `out: bf16[32,64,512]{2,1,0:T(8,128)(2,1)}` (`64.5 us`) | `out: bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}` (`270.9 us`) |
| `fp8_paged_mqa_logits_dense` | `q: f8e4m3fn[8,32,128]` -> `f32[8,65536]` (`23.4 us`) | `q: f8e4m3fn[32,32,128]` -> `f32[32,65536]` (`108.5 us`) | `q: f8e4m3fn[1024,32,128]` -> `f32[1024,65536]` (`624.4 us`) |
| `fp8_gathered_mqa_logits` | `q: f8e4m3fn[8,32,128]` -> `f32[8,16384]` (`13.3 us`) | `q: f8e4m3fn[32,32,128]` -> `f32[32,16384]` (`25.3 us`) | `q: f8e4m3fn[1024,32,128]` -> `f32[1024,16384]` (`419.2 us`) |
| `rope` | `bf16[8,512]` + `f32[1048576,64]{1,0:T(8,128)}` (`2.9 us`) | `bf16[32,512]` + `f32[1048576,64]{1,0:T(8,128)}` (`4.8 us`) | `bf16[1024,512]` + `f32[1048576,64]{1,0:T(8,128)}` (`24.6 us`) |
| `distributed_all_reduce` (MoE) | `bf16[64,5120]{1,0:T(8,128)(2,1)S(1)}` (`68–134 us`) | `bf16[256,5120]{1,0:T(8,128)(2,1)S(1)}` (`113–177 us`) | `bf16[8192,5120]{1,0:T(8,128)(2,1)}` (`1,690–2,963 us`) |

---

## 8. Saved Raw Tool Outputs
All raw outputs are archived under `xprof_artifacts/full_device/{decode_c16,decode_c256,prefill_32k}/`:
- `validate_only.json`, `get_hosts.json`, `get_overview.json`, `get_kpi_metrics.json`, `get_step_trace.json`, `get_roofline_model.json`, `get_hlo_op_profile_category.json`, `get_hlo_stats.json`, `get_hlo_stats_nested.json`, `get_hlo_stats_custom_call.json`, `get_hlo_stats_all.json`, `get_top_hlo_ops.json`, `get_kernel_stats.json`, `get_kernel_stats_all.json`, `get_kernel_utilization.json`, `get_utilization_viewer_dev0.json`, `get_memory_profile.json`, `get_llo_analysis.json`, `analyze_async_overlap.json`, `events_db_info.json`, `aggregate_plane_line.json`, `xla_modules_summary.json`, `xla_major_modules_timeline.json`, `sparsecore_ops_summary.json`, `coverage_op_counts.json`, `tpu0_module_buckets.json`, `extracted_hlo_shapes.json`, `hot_ops_verified.json`, `hlo_nb/*.json`.
