# DeepSeek-V4.1-Flash-1214 on sglang-torchtpu (`v5p-16`, `DP16/EP16`): XProf Diagnostics Report

**Profiler:** `xprof 2.24.4` (run via `python3 -m xprof.cli.xprof_cli`)  
**Run Namespace:** `<session-run-id>`  
**Artifact Note:** The requested `report_path` escaped the session run's artifacts directory (`<run-artifacts>/`), so per the artifact-root contract this report and all raw XProf tool outputs are written under `<xprof-artifacts>/`.

---

## 1. Headline Summary (Measured vs. Modelled Roofline SoL)

Three existing single-host XProf traces from `sglang-torchtpu` running **DeepSeek-V4.1-Flash-1214** on **16-chip TPU v5p** (`2x2x4`, `DP16/EP16`, FP4 W4A16 MoE, bf16 KV, `per_node` CPU Engram) were read in full (`55.5 s`, `52.7 s`, and `57.3 s` Stage-1 read times). All numbers below strictly distinguish **measured** XProf values from **modelled** TPU v5p Speed-of-Light (SoL) ceilings (`deepseek_v41_flash_v5p_roofline.md`) and **inferred** root causes.

1. **Critical Trace-Phase Finding — `decode_c256` Captured Zero Decode Steps:** Host `sglang::schedul` markers and the executed HLO module ID prove that `decode_c256` (`isl=512, osl=192, c=256`) captured **6 chunked-prefill (`EXTEND`) steps** (`step[EXTEND bs=2 toks=524..779]`, padded into the `1,024`-token extend bucket, HLO module `tt_jit_async_traverse_and_compile_compile_mlir_as_strided(8641871139653273584)` — the **exact same HLO module** as `prefill_32k`) averaging **`1,282.67 ms` forward / `1,411.21 ms` wall-clock step**, plus **`690.68 ms` of live `PJRT_Client_Compile` recompilation** across 21 unbucketed small helper ops (`tt_jit_cat`, `tt_jit_constant_pad_nd`, `tt_jit_new_zeros`), which also induced **`34.03 ms/step`** of `barrier-cores` skew waiting on remote ranks. Steady-state `c=256` decode (`97.2 ms` measured vs `10.93 ms` SoL) was **not** present in this trace and requires a post-prefill capture.
2. **Decode (`decode_c16`, `step[DECODE bs=1]` per DP rank = `c=16`, 15 steady-state steps) — `63.93 ms` forward / `70.09 ms` wall-clock step vs `3.94 ms` active-expert SoL (`9.84 ms` static-read SoL), a `16.2×` (`7.1×` static) gap:** Three nearly equal root causes explain **72.7% of the forward step (`46.4 ms`)**:
   - **`gmm_v2` 12-op FP4 E2M1FN VPU unpacker + `gmm_v2`-induced EP straggler wait inside `distributed_all_reduce` = `18.7 ms/step` (`29.3%` fwd / `26.7%` wall):** Chip-0 `gmm_v2` runs in quantized multiples of **`128 µs` per active expert** (`80.5 µs` gate_up + `47.5 µs` down; `2.5 µs` when 0 experts hit) — **`18.0×` slower than `7.1 µs` HBM SoL (`~5.5%` HBM roofline)**! Because the slowest of the 16 EP chips hits 3–6 experts per layer (`384–650 µs`), Chip 0 (`5.70 ms` local `gmm_v2`) stalls **`~13.0 ms/step`** inside `distributed_all_reduce` (`14.36 ms` total vs `32.7 µs × 40 = 1.31 ms` ICI wire floor).
   - **Software `f8e4m3fn` VPU dequantization in `dense_fp8_linear` (`fp8_linear.py:410`) = `14.44 ms/step` (`22.6%` fwd / `20.6%` wall, incl. `0.97 ms` Engram FP8):** Every `f8e4m3fn` matmul on v5p (which has no native FP8 MXU path) runs at **`~299–327 GB/s` (`10.8%–11.8%` of 2,765 GB/s HBM peak)** — **`5.4×` slower** than roofline SoL (`~2.5 ms`).
   - **Unfused `mHC` Sinkhorn-20 micro-ops = `13.28 ms/step` (`20.8%` fwd / `19.0%` wall — `78×` above `0.17 ms` roofline SoL):** `deepseek_v4.py:734–735` emits **`12,240` separate `~0.92 µs` ops** (out of `14,080` total `mHC` ops/step, half of them `data formatting` layout copies triggered by `M=8` unaligned padding!) operating on 512-byte `f32[8,4,4]` tensors.
   - **Host inter-step gap = `6.15 ms/step` (`8.8%` wall, plus `0.47 ms` `barrier-cores`):** Driven by `scheduler.get_next_batch_to_run`, `gloo:broadcast` (`2.68 ms × 2`), and `CopyTpuToCpu`. **Engram host staging (`engram::h2d_*`) is negligible at `~0.18–0.36 ms/step`.**
   - **`csa2` VMEM-acc fallback is only `1.50 ms/step` (`2.3%` fwd / `2.1%` wall)** — far smaller than `gmm_v2`+EP-wait, `fp8_linear`, and `mHC`.
3. **Prefill (`prefill_32k`, `step[EXTEND bs=1 toks=1024]`, 8 steady-state chunks `#3..#10`) — `1,343.75 ms` forward / `1,356.04 ms` wall-clock per `1,024`-token chunk (`43.4 s` per 32K prompt; `~6,041 tok/s` across 8 active ranks / `~12,083 tok/s` if all 16 ranks active vs `121,060 tok/s` 40L SoL and `243,084 tok/s` 20L SoL — a `10×–20×` gap):**
   - **40L vs. 20L architecture tax (`2.0×` ceiling gap):** `sglang-torchtpu` executes **all 40 layers** during prompt prefill (`40` `gmm_v2` pairs, `40` `all-reduce`s, `40` `all-gather`s), halving the SoL ceiling from `243.1K tok/s` (20L Causal Encoder) to `121.1K tok/s` (40L).
   - **`gmm_v2` FP4 VPU unpacker + severe EP load-imbalance straggler wait inside `distributed_all_reduce` = `~598.5 ms/step` (`44.5%` fwd / `44.1%` wall):** Local Chip-0 `gmm_v2` (`120.29 ms` gate_up at `tm=128, tk=5120` + `37.25 ms` down at `tm=512, tk=512` = `157.54 ms`, **`4.16×` slower than `37.90 ms` 40L MXU SoL**) combines with 4×–5× cross-chip expert skew (amplified at `c=8` on `DP16`, where 8 idle ranks send identical padding tokens that pile onto the same experts!) to stall Chip 0 for **`~441 ms/step`** inside `distributed_all_reduce` (`541.92 ms` measured vs `~101 ms` ICI wire floor). In addition, `act_None` forces an unfused SwiGLU HBM round-trip (`fusion.*.lhs_ref`, `60.4 GB/step`, **`24.8 ms/step`**).
   - **`_vpu_topk_exact` VPU bitonic sort fallback (`sparsecore_topk.py`) = `196.97 ms/step` (`14.7%` fwd / `14.5%` wall, plus `~14 ms` `(1, 0)->(0, 1)` layout transposes = `~211 ms/step`):** Because TPU v5p has 8-lane SparseCores (`num_lanes != 16`), 4 full `f32[1024, 65536]` VPU sorts (`36.3–36.6 ms` each = `145.7 ms`), `sort.1220` (`13.0 ms`), 3 `f32[131072, 512]` sorts (`14.0 ms`), and 5 `f32[1024, 16384]` `top_k` ops (`23.4 ms`) run on TensorCore VPU. Including `fp8_*_mqa_logits` (`37.43 ms`) and indexer misc (`12.28 ms`), total indexer cost is **`246.7 ms/step`** (`18.4%` fwd vs `~0.7 ms` roofline SoL).
   - **Exposed EP collective wire time = `~199.3 ms/step` (`14.8%` fwd / `14.7%` wall):** `distributed_all_gather` (`98.34 ms`, `2.45 ms/layer` rock-solid on `160 MiB`) + `distributed_all_reduce` wire floor (`~101 ms`, `2.53 ms/layer` — using `all-reduce` instead of `reduce-scatter` doubles combine traffic).
   - **`dense_fp8_linear` = `92.07 ms/step` (`6.9%` fwd, incl. `3.05 ms` Engram FP8 & `20.18 ms` dynamic FP8 quant)** running at ~189–206 TFLOP/s (`~43%` of 459 TFLOP/s BF16 MXU, `~22%` of 918 TOP/s INT8 MXU).
   - **`csa2` VMEM-acc fallback = `44.31 ms/step` (`3.30%` fwd / `3.27%` wall)** (`~5.5×` above `~8.1 ms` 40L Attn Core SoL); **`vl_routing.py:104–105` MoE router top-k+gather = `42.67 ms/step` (`3.15%` wall)**; **`mHC` = `26.99 ms/step` (`2.0%` wall)**.

---

## 2. What Ran, Trace Coverage & Profiler Blind Spots

### 2.1 Sessions Read & Read Durations

| Session | Path Read | File Size | Stage-1 Read Duration | Actual Steps Captured (`Events` DB `XLA Modules` + `sglang::schedul`) |
| :--- | :--- | ---: | ---: | :--- |
| `decode_c16` | `.../sglang_v5p16_prefix_cache_tb/plugins/profile/decode_c16` | 236 MiB | 55.47 s | 15 complete steady-state `step[DECODE bs=1]` steps (`tt_jit_logits_processor_L1494C0__get_logits_to_copy(2445327469291548222)`) |
| `decode_c256` | `.../sglang_v5p16_prefix_cache_tb/plugins/profile/decode_c256` | 235 MiB | 52.70 s | **6 `step[EXTEND bs=2 toks=524..779]` prefill chunks** (`tt_jit_async_traverse_and_compile_compile_mlir_as_strided(8641871139653273584)`); **0 decode steps** |
| `prefill_32k` | `.../sglang_v5p16_prefix_cache_tb/plugins/profile/prefill_32k` | 268 MiB | 57.28 s | 10 `step[EXTEND bs=1 toks=1024]` chunks (step #1 truncated at `832.5 ms`; step #2 had `477.2 ms` `barrier-cores` stall = `1,810.7 ms`; **8 clean steady-state steps `#3..#10`**) |

### 2.2 Device Coverage (Exact Non-Counter Op Occurrences)

All three traces contain a single host (`tpu-host0`) covering **Chip 0 only** (`1/16` of the 16-chip `v5p-16` `DP16/EP16` slice): both Megacore TensorCores (`/device:TPU:0`, `/device:TPU:1`) and all 4 SparseCores (`/device:TPU:0 SparseCore 0/1`, `/device:TPU:1 SparseCore 0/1`), plus `/host:CPU`. Zero hardware performance-counter rows (`VF_CHIP_*`, `*COUNTER*`) are present (`counter_rows = 0` verified across all device planes).

| Trace | `/device:TPU:0` (`XLA Ops`) | `/device:TPU:1` (`XLA Ops`) | `/device:TPU:0 SparseCore 0` (`SC Ops` + `TEC 0`) | `/device:TPU:0 SC 1` (`TEC 0`) | `/device:TPU:1 SC 0` (`TEC 0`) | `/device:TPU:1 SC 1` (`TEC 0`) | Slice Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `decode_c16` | 344,645 | 344,645 | 29,832 (2,820 + 27,012) | 27,012 | 27,012 | 27,012 | **1 / 16 chips** (Chips 1–15 untraced) |
| `decode_c256` | 121,320 | 121,320 | 268,578 (2,280 + 266,298) | 273,321 | 272,707 | 276,840 | **1 / 16 chips** (Chips 1–15 untraced) |
| `prefill_32k` | 195,710 | 195,710 | 415,361 (3,680 + 411,681) | 490,622 | 416,785 | 334,918 | **1 / 16 chips** (Chips 1–15 untraced) |

> **Coverage Caveat:** Because Chips 1–15 (the other 15 EP/DP ranks) are not traced, device-op rankings reflect Chip 0 alone, and **collective wait inside `distributed_all_reduce` includes barrier stalls caused by remote ranks' slower `gmm_v2` executions** (directly proven in Section 4.2 by the exact inverse layer-by-layer correlation between Chip-0 `gmm_v2` and `distributed_all_reduce`).

### 2.3 What XProf Could Not See (Cost-Model & Instrumentation Caveats)

1. **MXU Hardware Counters Absent (`mxu_utilization_percent: null`):** Both `get_kpi_metrics` and `get_overview` return `mxu_utilization_status.status = "unavailable"` because TPU hardware performance counters were not captured (`get_kernel_utilization` returned `devices: []`). MXU utilization is **unknown (not measured)** — do not interpret `null` as `0%`.
2. **LLO Debug Info Absent (`get_llo_analysis`: `status: "UNAVAILABLE"`, `reason: "LLO_DATA_ABSENT"`):** All three traces lack compile-time LLO debug info, so Pallas kernels (`gmm_v2`, `csa2`, `fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`, `rope`) appear as opaque blocks without static bundle/register/spill schedules. To inspect inside `gmm_v2` or `csa2`, re-capture with `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` exported before `import jax` (without `--xla_xprof_enable_custom_call_tracing`).
3. **Opaque Custom Calls Distort Cost-Model Roofline (`flops_provenance: "mixed"`, `derived_flops_fraction: 0.0`):** `get_roofline_model` flags `has_opaque_custom_calls: true` (`custom_call_share_pct` = `10.27%` in `decode_c16`, `17.91%` in `decode_c256`, `16.93%` in `prefill_32k`). XLA assigns `0` FLOPs and `0` HBM bytes to Pallas custom calls (`gmm_v2`, `csa2`, etc.), so `compute_efficiency_percent` (`7.41%` / `48.91%` / `49.25%`) and `roofline_utilization` (`75.50%` / `48.91%` / `49.25%`) exclude custom-call work and are **lower bounds**.
4. **No XProf Step Markers (`steptime_ms_average = "0.00"`):** `get_step_trace` returned `NO_DATA` and `get_overview` reported `"0.00"` for `tc_idle_ms_average` and `tc_infeed_ms_average`. All per-step timings in this report are measured directly from `Events` DB (`XLA Modules` and `XLA Ops` on `TPU:0`).
5. **`get_hlo_op_profile` `IDLE` Bucket Includes SparseCore Overlay Wait:** `op_profile` attributes `55.24%` (`decode_c16`), `23.55%` (`decode_c256`), and `24.94%` (`prefill_32k`) to `IDLE` because XProf files SparseCore overlay waits under `async-start/csa2_banked_word_scale_gather.call-start.*/IDLE`. Actual TensorCore duty cycle (`get_kpi_metrics`) is **`84.4%` (`decode_c16`)**, **`88.6%` (`decode_c256`)**, and **`95.4%` (`prefill_32k`)**, and `analyze_async_overlap` confirms `99.5%–99.8%` TensorCore/SparseCore concurrency.

---

## 3. Requested KPI Fields & HBM Memory Profile (Exact Verbatim Tool Outputs)

| Requested Field | `decode_c16` | `decode_c256` (EXTEND*) | `prefill_32k` | Source Tool | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `duty_cycle_percent` | `"84.4%"` | `"88.6%"` | `"95.4%"` | `get_kpi_metrics` | Measured TC active fraction over capture span |
| `mxu_utilization_percent` | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `get_kpi_metrics` | Hardware perf counters absent; unknown, not 0% |
| `roofline_utilization` | `"75.50%"` | `"48.91%"` | `"49.25%"` | `get_kpi_metrics` | Lower bound (`flops_provenance="mixed"`, `derived_flops_fraction=0.0`, opaque Pallas custom calls) |
| `peak_hbm_gib` | `78.47` GiB | `78.62` GiB | `78.62` GiB | `get_kpi_metrics` | Out of `95.73 GiB` capacity (`82.0%–82.1%` util, `7.55 GiB` stack, `70.91–71.06 GiB` heap, `27.2%–27.9%` fragmentation per `get_memory_profile`) |
| `tc_idle_ms_average` | `"0.00"` ms | `"0.00"` ms | `"0.00"` ms | `get_overview` | No step markers; actual inter-step gap + `barrier-cores` via Events DB is `6.62 ms` / `159.60 ms` / `16.13 ms` |
| `sc_idle_ms_average` | `null` | `null` | `null` | `none` | Not emitted by XProf; SC0 busy `35.3 ms` / `193.5 ms` / `347.4 ms` across capture |
| `tc_infeed_ms_average` | `"0.00"` ms | `"0.00"` ms | `"0.00"` ms | `get_overview` | No step markers; serving inputs arrive via host H2D copies, not XLA infeed |

**Additional XProf Roofline Context (`get_roofline_model`, per-core `TPU v5` `megacore=1.0`, `peak_flop_rate=236,700 GFLOP/s/core`, `peak_hbm_bw_gibs=1,287.45 GiB/s/core`, `hbm_ridge_point=171.225 FLOP/B`):**
- `decode_c16`: `bound_by = "HBM"`, `bottleneck_OI = 16.81 FLOP/B` (`hbm_bw = 971.97 GiB/s/core = 75.50%`), `compute_efficiency = 7.41%`.
- `decode_c256`: `bound_by = "Compute"`, `bottleneck_OI = 142.14 FLOP/B`, `hbm_bw = 408.15 GiB/s/core = 31.70%`, `compute_efficiency = 48.91%` (confirms prefill/extend compute regime, not HBM-bound decode!).
- `prefill_32k`: `bound_by = "Compute"`, `bottleneck_OI = 138.80 FLOP/B`, `hbm_bw = 423.80 GiB/s/core = 32.92%`, `compute_efficiency = 49.25%`.

---

## 4. Exact 100%-Reconciled Per-Step Millisecond Breakdown & Root-Cause Attribution

### 4.1 Complete Steady-State Breakdown Across All Three Traces (`Events` DB on `TPU:0` + `get_hlo_stats`)

Averaged strictly over complete steady-state forward steps (`decode_c16`: steps `#1..#15`, `n=15`; `decode_c256`: steps `#1..#6`, `n=6`; `prefill_32k`: steps `#3..#10`, `n=8`, excluding truncated step `#1` and `477 ms` barrier-stalled step `#2`):

| Component | `decode_c16` (ms / % wall) | `decode_c256` EXTEND* (ms / % wall) | `prefill_32k` (ms / % wall) |
| :--- | ---: | ---: | ---: |
| Collectives: `distributed_all_reduce` (wire + EP straggler wait) | 14.36 ms (20.48%) | 567.74 ms (40.23%) | 541.92 ms (39.96%) |
| Collectives: `distributed_all_gather` (MoE EP dispatch) | 1.31 ms (1.87%) | 98.30 ms (6.97%) | 98.34 ms (7.25%) |
| MoE `gmm_v2` gate_up (12-op FP4 E2M1FN VPU unpack) | 3.56 ms (5.08%) | 144.48 ms (10.24%) | 120.29 ms (8.87%) |
| MoE `gmm_v2` down (12-op FP4 E2M1FN VPU unpack) | 2.14 ms (3.05%) | 54.71 ms (3.88%) | 37.25 ms (2.75%) |
| MoE permute / unpermute / SC gather / `act_None` SwiGLU (`gmm_v2.py:333`) | 4.46 ms (6.36%) | 29.62 ms (2.10%) | 29.64 ms (2.19%) |
| MoE router sort / top-k (`vl_routing.py:104`, `fused_moe_op.py:607`) | 0.47 ms (0.67%) | 20.58 ms (1.46%) | 20.57 ms (1.52%) |
| Dense FP8 linear: Attention (`wq_a/wq_b/wkv_a/wo_b`, `fp8_linear.py:410`) | 7.25 ms (10.35%) | 30.11 ms (2.13%) | 30.11 ms (2.22%) |
| Dense FP8 linear: Shared expert & output proj (`twolevel_allreduce.py:777`, `deepseek_v2.py:405`) | 6.22 ms (8.87%) | 58.82 ms (4.17%) | 58.90 ms (4.34%) |
| mHC (`hc_mult=4` Sinkhorn-20 + 4× residual mixing + `hc_fence`) | 13.28 ms (18.95%) | 27.67 ms (1.96%) | 26.99 ms (1.99%) |
| CSA2 core attention Pallas kernel (VMEM-acc fallback) | 1.50 ms (2.13%) | 44.76 ms (3.17%) | 44.31 ms (3.27%) |
| Indexer `_vpu_topk_exact` VPU sort & fine `top_k` (`sparsecore_topk.py`) | 0.70 ms (1.00%) | 73.51 ms (5.21%) | 196.97 ms (14.53%) |
| Indexer Pallas logits (`fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`) | 0.16 ms (0.23%) | 8.50 ms (0.60%) | 37.43 ms (2.76%) |
| Indexer projections, gathers & candidate misc | 0.37 ms (0.53%) | 8.68 ms (0.62%) | 12.28 ms (0.91%) |
| Backbone misc (`vl_routing.py:105` gather, `deepseek_v4.py:641` `wo_a`, router linear, norms) | 2.77 ms (3.95%) | 49.21 ms (3.49%) | 49.42 ms (3.64%) |
| Engram device ops (L1/L14 FP8 linears `fusion.480/482` or `685/687` + hooks) | 1.03 ms (1.47%) | 3.83 ms (0.27%) | 3.85 ms (0.28%) |
| KV cache ops (`write_swa_owned_pages`, `csa2_banked_word_scale_gather`, `gather_page_ids`, `write_packed_fp8_pages`) | 0.63 ms (0.90%) | 7.45 ms (0.53%) | 7.40 ms (0.55%) |
| RoPE Pallas kernel (`dsv4/rope.py`) | 0.19 ms (0.28%) | 2.37 ms (0.17%) | 1.18 ms (0.09%) |
| Redundant 2×256 MiB HBM `copy.*cos_sin_cache_hbm_ref` | 0.69 ms (0.98%) | 0.69 ms (0.05%) | 0.69 ms (0.05%) |
| LM Head & logits processor (`convolution_convert_fusion`) | 0.53 ms (0.75%) | 0.54 ms (0.04%) | 0.54 ms (0.04%) |
| Other layout copies (`copy-done`, `{1,0}->{0,1}` sort transposes, `reshape`, misc) | 1.30 ms (1.86%) | 16.64 ms (1.18%) | 21.90 ms (1.62%) |
| **Sum of `XLA Ops` self-time (`TPU:0`)** | **62.93 ms (89.78%)** | **1248.22 ms (88.45%)** | **1339.97 ms (98.82%)** |
| Intra-forward bubble (`barrier-cores` + dispatch) | 1.00 ms (1.43%) | 34.44 ms (2.44%) | 3.77 ms (0.28%) |
| **Forward XLA Module Wall Time** | **63.92 ms** | **1282.66 ms** | **1343.75 ms** |
| Inter-step host gap + small JITs (incl. PJRT compiles in `decode_c256`) | 6.15 ms (8.78%) | 125.58 ms (8.90%) | 12.77 ms (0.94%) |
| **Total Measured Wall-Clock Step Time** | **70.09 ms** | **1411.20 ms** | **1356.04 ms** |

**`decode_c256` captured 6 chunked-prefill (`EXTEND bs=2 toks=524..779`) steps padded to the `1,024`-token bucket, not steady-state decode.*

### 4.2 Proof of the #1 Combined Bottleneck: `gmm_v2` 12-Op FP4 VPU Unpacker + EP Straggler Wait Inside `distributed_all_reduce`

Layer-by-layer pairing of `distributed_all_gather` -> `gmm_v2` (gate_up + down) -> `distributed_all_reduce` on `TPU:0` (exact single steady-state step measurements from `Events` DB) proves beyond doubt that **the vast majority of `distributed_all_reduce` time is remote EP straggler wait for other chips' slow `gmm_v2`**, NOT ICI fabric bandwidth:

- **In `decode_c16` (Step #5, `bf16[128, 5120]` = `1.31 MB` payload):**
  - `distributed_all_gather` (before `gmm_v2`) is rock-solid **`32.4 µs`** (`min=29.4, max=36.9 µs`) across all 40 layers -> **`1.30 ms/step`**.
  - `gmm_v2` on Chip 0 skips 0-token experts cleanly and executes in **exact linear multiples of `~128 µs` per active expert** (`80.5 µs` gate_up + `47.5 µs` down):
    - 0 experts hit (e.g., L22, L24): `1.3 + 1.2 = 2.5 µs` -> `AR` spikes to **`433–697 µs`** (`GMM + AR = 436–699 µs`).
    - 1 expert hit (e.g., L1, L20, L23): `80.5 + 47.5 = 128 µs` -> `AR = 278–649 µs` (`GMM + AR = 406–777 µs`).
    - 2 experts hit (e.g., L6, L21): `156.9 + 93.0 = 250 µs` -> `AR = 154–285 µs` (`GMM + AR = 404–535 µs`).
    - 3 experts hit (e.g., L7): `233.7 + 142.8 = 377 µs` -> `AR` drops to **`161 µs`** (`GMM + AR = 538 µs`).
    - Minimum `AR` across all 40 layers (when Chip 0 is the slowest rank): **`32.7 µs`** (matching `all-gather`'s `32.4 µs`!).
  - **Root cause (`inferred` from measured `128 µs/expert` vs `7.1 µs` HBM SoL):** Reading 1 FP4 expert (`~19.7 MB` padded `k=5120, n=5120` + `k=2560, n=5120`) at `2,765 GB/s` HBM peak takes **`7.1 µs`**. Measured `128 µs/expert` is **`18.0×` slower than HBM SoL** (`~154 GB/s` effective = **`5.6%` of HBM peak**), caused by `_unpack_fp4_e2m1fn_vpu` executing ~12 `int32`/bitshift/double-`where`/cast VPU ops per weight element on v5p's 14 TFLOP/s VPU plus `tm=128` tile padding for 1-token experts. Across 16 EP ranks, the hottest chip hits 3–6 experts/layer (`384–650 µs`), stalling Chip 0 inside `distributed_all_reduce` for **`~13.0 ms/step`** (`14.36 ms` measured minus `1.31 ms` ICI wire floor). **Total `gmm_v2` + `gmm_v2`-induced EP wait = `5.70 + 13.05 = 18.75 ms/step` (`29.3%` fwd / `26.7%` wall).**
- **In `prefill_32k` (Step #5) and `decode_c256` (Step #3, `bf16[16384, 5120]` = `160 MiB` payload):**
  - `distributed_all_gather` is rock-solid **`2,447 µs`** (`min=2,350, max=2,515 µs`) across all 40 layers -> **`98.34 ms/step`**.
  - On `decode_c256` Step #3, when Chip 0 hits a heavy layer (`GMM_up = 16.13 ms, GMM_dn = 4.44 ms`), `distributed_all_reduce` drops to its true ICI wire floor of **`2,532 µs`** (`~101.3 ms/step` across 40 layers). On light layers (e.g., `prefill_32k` L20: Chip 0 `GMM = 0.24 ms`), `AR` jumps to **`15.18 ms`** (L6: Chip 0 `GMM = 1.22 ms`, `AR = 25.14 ms` -> `GMM+AR = 26.35 ms`; L7: Chip 0 `GMM = 9.72 ms`, `AR = 6.81 ms` -> `GMM+AR = 16.53 ms`).
  - **Two compounding causes:**
    1. **Slow `gmm_v2` kernel (`4.16×–5.26×` slower than `37.90 ms` 40L MXU SoL):** Chip-0 `gmm_v2` averages `157.54 ms/step` in `prefill_32k` (`120.29 ms` gate_up at `tm=128, tk=5120` vs `37.25 ms` down at `tm=512, tk=512` — note `gate_up` is `3.23×` slower than `down` for only `2×` FLOPs because `tm=128, tk=5120` re-unpacks weights 4× more frequently through the 12-op E2M1FN VPU unpacker!) and `199.19 ms/step` in `decode_c256`.
    2. **Severe 4×–5× EP routing skew across the 16 chips (`~441 ms/step` in `prefill_32k`, `~466 ms/step` in `decode_c256`):** At `c=8` on `DP16`, 8 idle DP ranks inject `8,192` identical dummy/padding tokens into the global `16,384`-token `all-gather`, which route deterministically to the same 6 experts and overload 1–2 chips up to `20–25 ms/layer`! Even at `decode_c256` (`toks=524..779` padded to `1,024`), 24%–49% padding tokens plus natural MoE routing skew create `~466 ms/step` of barrier wait.
    3. **Unfused `act_None` SwiGLU epilogue (`gmm_v2.py:333`, `fusion.*.lhs_ref`):** Materializing `bf16[98304, 5120]` (`1.007 GB`) to HBM and reading/writing `1.51 GB/layer × 40 = 60.4 GB/step` adds **`24.8 ms/step`** (`620 µs × 40 layers`) in `prefill_32k` and `decode_c256`.
    4. **`all-reduce` instead of `reduce-scatter` (`twolevel_allreduce.py:617`):** Reduces the full replicated `bf16[16384, 5120]` (`160 MiB`) on all 16 chips instead of scattering `[1024, 5120]` (`10 MiB`), doubling combine ICI traffic (~`50 ms/step` excess wire time on 40L).

### 4.3 Detailed Breakdown of Remaining Requested Components vs. Roofline SoL

| Component | `decode_c16` Measured | Roofline SoL (`DP16`, `b=16/1`) | `prefill_32k` Measured (per 1K chunk, 40L) | Roofline SoL (per 1K chunk, 40L / 20L) | Exact Forensic Cause |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`gmm_v2` (local + remote AR wait)** | **`18.75 ms`** (`5.70` + `13.05` wait) | `~1.5–6.16 ms` | **`598.5 ms`** (`157.5` + `441.0` wait) | `37.90 ms` / `18.95 ms` | 12-op E2M1FN VPU unpack (`18×` slow in decode; `4.2×` avg in prefill) + `tm=128, tk=5120` gate_up tiling + 4–5× EP skew from padding/dummy tokens |
| **Collectives wire time (`AG` + `AR` floor)** | **`2.62 ms`** (`1.31` + `1.31`) | `~1.31 ms` | **`199.3 ms`** (`98.3` + `101.0`) | `45.4 ms` / `22.7 ms` | Replicated `all-reduce` instead of `reduce-scatter` (`twolevel_allreduce.py:617`) + 40L prefill + non-wraparound `2x2x4` mesh |
| **Dense FP8 Linears (`fp8_linear.py:410`, incl. Engram FP8)** | **`14.44 ms`** (`13.47` + `0.97` Engram) | `~2.51 ms` | **`92.07 ms`** (`89.02` + `3.05` Engram) | `~34.2 ms` / `~17.1 ms` | v5p has no native `f8e4m3fn` MXU; XLA software FP8->BF16 VPU convert caps decode at **`~300–327 GB/s` (`11%` HBM)** and prefill at ~190–206 TFLOP/s (`43%` BF16 MXU), plus `20.18 ms` dynamic FP8 quant (`fp8_linear.py:336–345`) |
| **`mHC` (`hc_mult=4`, Sinkhorn-20)** | **`13.28 ms`** (`14,080` ops!) | `0.17 ms` | **`26.99 ms`** (`7,680` ops) | `7.62 ms` / `3.81 ms` | **Decode (`78×` SoL):** `deepseek_v4.py:734–735` emits `12,240` unfused `~0.92 µs` ops (incl. `6,080` `M=8` layout copies) on 512B `f32[8,4,4]` tensors (`11.26 ms`). **Prefill:** FP32 `f32[1024,4,5120]` residual stream (`6.74 ms` + `6.34 ms` hooks) + 79 `hc_fence` copies (`4.60 ms`) + 6,160 Sinkhorn ops (`3.36 ms`) |
| **`sparsecore_topk` (`_vpu_topk_exact`)** | **`0.70 ms`** | `~0.05 ms` | **`196.97 ms`** (+ `~14 ms` transposes) | `~0.70 ms` / `~0.35 ms` | v5p 8-lane SC triggers `_vpu_topk_exact`: 4× `f32[1024,65536]` VPU bitonic sorts (`36.4 ms` ea = `145.7 ms`) + `sort.1220` (`13.0 ms`) + 3× `f32[131072,512]` (`14.0 ms`) + 5× `f32[1024,16384]` `top_k` (`23.4 ms`) + `(1, 0)->(0, 1)` copy transposes (`copy.4960/4964/4965/4752`) |
| **`csa2` (VMEM-acc fallback)** | **`1.50 ms`** (`40` ops) | `~0.02–0.17 ms` | **`44.31 ms`** (`96` ops) | `~8.12 ms` / `~4.06 ms` | `lax.dot_general` + VMEM read-modify-write accumulator fallback (`num_accumulators == 0` on v5p); `5.5×` above SoL in prefill, but only `2.1%` of decode wall and `3.3%` of prefill wall |
| **KV Cache + RoPE + `cos_sin_cache` Copy** | **`1.52 ms`** (`0.69` copy + `0.63` KV + `0.19` RoPE) | `~0.1 ms` | **`9.26 ms`** (`7.40` KV + `1.18` RoPE + `0.69` copy) | `~0.5 ms` | Two redundant **256 MiB** copies of static `f32[1048576, 64]` RoPE table (`copy.*cos_sin_cache_hbm_ref`, `0.69 ms/step` in all phases!); SparseCore KV ops (`write_swa_owned_pages`, `csa2_banked_word_scale_gather`) are 99.5% overlapped |
| **MoE Permute/Unpermute & Router (`vl_routing`)** | **`4.93 ms`** (`4.46` + `0.47`) | `~0.2 ms` | **`50.21 ms`** (`29.64` + `20.57` + `24.24` `vl_routing:105`) | `~2.0 ms` | Unfused `act_None` SwiGLU (`24.8 ms` prefill) + `vl_routing.py:104–105` top-k (`18.4 ms`) & gather (`24.2 ms`) running over replicated `16,384` tokens |
| **Engram Host Staging (`cpu:0`)** | **`~0.18–0.36 ms`** (overlapped/minor) | `0.008 ms` | **`~0.30–0.60 ms`** (overlapped/minor) | `~1.05 ms` | `engram::h2d_submit` (`46–73 µs`), `engram::h2d_wait` (`23–33 µs`), `engram::slot_consumer_wait` (`22–45 µs`) — **NOT a bottleneck** (`per_node` CPU staging works efficiently!) |
| **Host Inter-Step Gap + `barrier-cores` + PJRT Compile** | **`6.62 ms`** (`6.15` gap + `0.47` barrier) | `0.00 ms` | **`16.13 ms`** (`12.77` gap + `3.36` barrier); **`159.60 ms`** in `decode_c256`! | `0.00 ms` | `decode_c16`: `gloo:broadcast` (`2.68 ms × 2`) + `scheduler.get_next_batch_to_run` + `CopyTpuToCpu`. **`decode_c256`: `690.7 ms` live `PJRT_Client_Compile` (21 unbucketed helper ops) + `34.0 ms/step` `barrier-cores` skew!** |

---

## 5. Ranked Optimization Targets (`tpu-code-arm` and `tpu-pallas`)

### 5.1 Decode Priority Ranking (`decode_c16` — `70.09 ms` wall -> target `<15–20 ms`)

| Rank | Lever Kind | Target Agent | Component / Trace Name | Measured Share (`%` wall / `ms`) | Root Cause & Concrete Next Step |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **1** | `kernel-block` | **`tpu-code-arm`** | **`dense_fp8_linear` (`fp8_linear.py:410`)** (`fusion.480/482`, `fusion.4695`, 210 FP8 matmuls incl. Engram) | **20.6% (`14.44 ms`)** (`11.4%` HBM roofline) | On v5p (no native `f8e4m3fn` MXU), XLA software FP8->BF16 conversion caps decode at ~300 GB/s (`5.4×` below HBM SoL). Load-time convert dense FP8 weights (`6.15 GiB` attn+shared + Engram) to **INT8 W8A8** (same 1 B/param HBM footprint + 2× MXU on prefill) or **BF16**. Expected savings: **~10–12 ms/step**. |
| **2** | `kernel-block` | **`tpu-pallas` / `tpu-code-arm`** | **`mHC` Sinkhorn-20** (`deepseek_v4.py:734–735`, `14,080` unfused `~0.9 µs` ops) | **19.0% (`13.28 ms`)** (`78×` above `0.17 ms` SoL) | Fuse the 20-iteration Sinkhorn-Knopp loop + residual apply into a single Pallas VMEM kernel (or single VMEM loop eliminating `6,080` `M=8` layout copies). Expected savings: **~12.5 ms/step**. |
| **3** | `load-imbalance` | **`tpu-pallas` + `tpu-code-arm`** | **EP straggler wait inside `distributed_all_reduce`** (remote chips' slow `gmm_v2`; **combines with #6 local `gmm_v2` = 26.7% / `18.75 ms`**!) | **18.6% (`13.05 ms`)** | Remote EP ranks hitting 3–6 experts at `128 µs/expert` stall Chip 0 inside `distributed_all_reduce` (`14.36 ms` minus `1.31 ms` wire floor). Fixing `gmm_v2` collapses both #3 (`13.05 ms`) and #6 (`5.70 ms`) for **~15–17 ms/step** combined savings. |
| **4** | `sharding-overhead` | **`tpu-code-arm`** | **MoE staging (`sc_ragged_gather_v2` / permute `4.46 ms`) + AG/AR wire floor (`2.62 ms`)** | **10.1% (`7.08 ms`)** | Replace `twolevel_allreduce` (`all-reduce` on `[128, 5120]`) with `reduce-scatter` to `[8, 5120]`; tighten decode token bucket padding (`bs=1` padded to `8` -> `m=768`). |
| **5** | `host-critical-path` | **`tpu-code-arm`** | **Inter-step host gap + `barrier-cores`** (`gloo:broadcast`, `scheduler.get_next_batch_to_run`, `CopyTpuToCpu`) | **9.4% (`6.62 ms`)** | Overlap next-step scheduling / Gloo metadata broadcast with device execution and eliminate synchronous `CopyTpuToCpu` blocking between steps. Expected savings: **~4–5 ms/step**. |
| **6** | `kernel-block` | **`tpu-pallas`** | **Local Chip-0 `gmm_v2` FP4 VPU unpacker** (`gmm_v2-g_24-m_768-k_5120-...`, `3.56 ms` up + `2.14 ms` down; **drives #3 above for `18.75 ms` / 26.7% total**) | **8.1% (`5.70 ms`)** (`5.6%` HBM roofline) | Replace the 12-op `int32` E2M1FN bit-unpacker in `gmm_v2.py` with a fast LUT/INT4->BF16 or load-time INT8 W8A8 path + decode-specialized `tm=8/16` tiling. |
| **7** | `kernel-block` | **`tpu-pallas`** | **`csa2` VMEM-acc fallback** (`csa2.44`, 40 calls, `12–41 µs/layer`) | **2.1% (`1.50 ms`)** | Lower priority for decode `c=16`; optimize VMEM accumulator pipelining after `gmm_v2`, `fp8_linear`, and `mHC`. |
| **8** | `other` | **`tpu-code-arm`** | **Redundant 512 MiB `copy.*cos_sin_cache_hbm_ref` (`0.69 ms`) + indexer VPU sort (`0.70 ms`)** | **2.0% (`1.39 ms`)** | Prevent HBM buffer copy of static `f32[1048576, 64]` RoPE table via read-only buffer aliasing in `rope.py` (`0.69 ms` free win). |

### 5.2 Prefill Priority Ranking (`prefill_32k` — `1,356.04 ms/1K chunk` -> target `<200 ms/1K chunk`)

| Priority | Lever Kind | Target Agent | Component / Trace Name | Measured Share (`%` wall / `ms`) | Root Cause & Concrete Next Step |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **1** | `load-imbalance` + `kernel-block` | **`tpu-pallas` + `tpu-code-arm`** | **`gmm_v2` FP4 VPU unpacker (`157.54 ms`) + `gmm_v2`-induced EP straggler wait (`~441 ms` in `all-reduce`) + unfused `act_None` SwiGLU (`24.8 ms`)** | **46.0% (`623.3 ms`)** (`24.1%` MXU roofline on Chip 0) | (a) **Pallas (`tpu-pallas`):** Replace 12-op E2M1FN unpacker with fast LUT / INT8 W8A8 or INT4->BF16 path, fix `gate_up` tiling (`tm=512, tk=512` matching `down` instead of `tm=128, tk=5120`), and fuse SwiGLU epilogue (`act_silu` instead of `act_None`, saving `24.8 ms` / `60.4 GB` HBM). (b) **Code (`tpu-code-arm`):** Stop routing dummy/padding tokens on idle DP ranks (`c=8` on `DP16`) or padded tails (`decode_c256`) to real experts (mask router logits / round-robin dummy tokens or set expert weights to 0 before `gmm_v2` group counting!). Expected savings: **~480–540 ms/chunk**. |
| **2** | `kernel-block` | **`tpu-pallas`** | **`_vpu_topk_exact` VPU bitonic sort (`sparsecore_topk.py`)** (`sort.1221/898/882/891/1220`, `top_k.33/49/61/69/83`, + `(1, 0)->(0, 1)` copies) | **15.6% (`~211 ms`)** (`197.0 ms` sorts + `~14 ms` transposes) | Port `sparsecore_topk.py` to TPU v5p's **8-lane SparseCore** (or implement a fused Pallas radix/bucketed top-512 kernel without full 65,536-element bitonic sort and without `(1, 0)->(0, 1)` transposes). Expected savings: **~185–200 ms/chunk**. |
| **3** | `other` (architecture) + `exposed-collective` | **`tpu-code-arm`** | **40L vs 20L Causal Encoder prefill + `all-reduce` instead of `reduce-scatter`** (`199.3 ms` wire collectives; `2×` all prefill compute) | **~50% global / `14.7%` wire (`199.3 ms`)** | (a) Skip Decoder layers `L20–39` on prompt tokens (run only 20L Causal Encoder + L20 boundary per DeepSeek-V4.1 architecture, cutting total prefill time **~2×**!). (b) Replace `distributed_all_reduce` (`twolevel_allreduce.py:617`) with `reduce_scatter` (cuts combine ICI traffic 2×, saving ~`50 ms/chunk` on 40L / `25 ms` on 20L). |
| **4** | `recompilation-padding` | **`tpu-code-arm`** | **Live PJRT recompilation of unbucketed helper ops (`decode_c256`!)** (`690.7 ms` compile + `34.0 ms/step` `barrier-cores`) | **11.3% in `decode_c256` (`159.6 ms/step`)** | Pad/bucket all small pre/post-forward TorchTPU helper tensors (`tt_jit_cat`, `tt_jit_constant_pad_nd`, `tt_jit_new_zeros`) to fixed shapes before JIT dispatch so varying extend lengths (`toks=524..779`) never trigger live `PJRT_Client_Compile`. |
| **5** | `kernel-block` | **`tpu-code-arm`** | **`dense_fp8_linear` (`92.07 ms`) + `vl_routing.py:104–105` MoE router top-k+gather (`42.67 ms`)** | **9.9% (`134.7 ms`)** | Load-time requantize dense FP8 weights to **INT8 W8A8** (unlocks v5p's **918 TOP/s** INT8 MXU = `~4×` speedup over current 200 TFLOP/s FP8 path + eliminates `20.2 ms` FP8 quant); compute MoE router top-k on local `1,024` tokens BEFORE `all-gather` instead of on replicated `16,384` tokens (`16×` less router top-k/gather work -> saves **~40 ms/chunk**!). |
| **6** | `kernel-block` | **`tpu-pallas`** | **`csa2` VMEM-acc fallback (`44.31 ms`) + `fp8_paged_mqa_logits_dense` (`32.06 ms`) + `mHC` (`26.99 ms`)** | **7.6% (`103.4 ms`)** | Keep `csa2` accumulators in register/MXU pipelined tiles (avoid explicit VMEM RMW per tile), fuse `mHC` Sinkhorn + keep 4× residual in BF16 (eliminating `hc_fence` copies and 2× FP32 traffic). |

---

## 6. Top 30 HLO Operations & Custom Call Provenance, Fusion & Call Shapes

### 6.1 `decode_c16` (`tt_jit_logits_processor_L1494C0__get_logits_to_copy(2445327469291548222)`)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `distributed_all_reduce.211` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 697.72 | `null` | `[]` |
| #2 | `distributed_all_reduce.247` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 676.50 | `null` | `[]` |
| #3 | `distributed_all_reduce.231` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 592.21 | `null` | `[]` |
| #4 | `distributed_all_reduce.272` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 579.95 | `null` | `[]` |
| #5 | `distributed_all_reduce.226` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 568.58 | `null` | `[]` |
| #6 | `distributed_all_reduce.233` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 566.11 | `null` | `[]` |
| #7 | `distributed_all_reduce.239` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 554.23 | `null` | `[]` |
| #8 | `distributed_all_reduce.238` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 527.75 | `null` | `[]` |
| #9 | `convolution_convert_fusion` | `fusion` | `...space/sglang/python/sglang/srt/layers/logits_processor.py:1759` | 527.00 | `convolution_convert_fusion` | `fusion, convolution, convert` |
| #10 | `fusion.480` | `fusion` | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:410` | 483.09 | `fusion.480` | `fusion, convolution, broadcast, multiply, convert` |
| #11 | `fusion.482` | `fusion` | `/sgl-workspace/sglang/sglang_tpu/fp8_linear.py:410` | 482.86 | `fusion.482` | `fusion, convolution, broadcast, multiply, convert` |
| #12 | `distributed_all_reduce.274` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 482.76 | `null` | `[]` |
| #13 | `distributed_all_reduce.252` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 465.51 | `null` | `[]` |
| #14 | `distributed_all_reduce.261` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 436.39 | `null` | `[]` |
| #15 | `distributed_all_reduce.251` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 434.81 | `null` | `[]` |
| #16 | `distributed_all_reduce.253` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 427.00 | `null` | `[]` |
| #17 | `distributed_all_reduce.268` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 403.69 | `null` | `[]` |
| #18 | `distributed_all_reduce.273` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 387.43 | `null` | `[]` |
| #19 | `distributed_all_reduce.216` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 386.30 | `null` | `[]` |
| #20 | `distributed_all_reduce.245` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 384.93 | `null` | `[]` |
| #21 | `distributed_all_reduce.210` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 384.66 | `null` | `[]` |
| #22 | `distributed_all_reduce.224` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 352.52 | `null` | `[]` |
| #23 | `distributed_all_reduce.266` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 351.48 | `null` | `[]` |
| #24 | `distributed_all_reduce.217` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 350.69 | `null` | `[]` |
| #25 | `copy.24057.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 344.07 | `null` | `[]` |
| #26 | `copy.24402.cos_sin_cache_hbm_ref` | `copy` | `empty in trace` | 343.73 | `null` | `[]` |
| #27 | `distributed_all_reduce.219` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 333.15 | `null` | `[]` |
| #28 | `distributed_all_reduce.259` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 328.40 | `null` | `[]` |
| #29 | `distributed_all_reduce.275` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 328.24 | `null` | `[]` |
| #30 | `distributed_all_reduce.265` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 311.25 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_768-k_5120-act_None-n_5120-tm_128-tk_5120...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 248.39 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_768-k_2560-act_None-n_5120-tm_128-tk_512-...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 147.70 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 51.04 | `null` | `[]` |
| CC | `csa2.44` | `custom-call` | `...sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 41.41 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.6` | `custom-call` | `...tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 28.97 | `null` | `[]` |
| CC | `rope.103` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 2.52 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...ace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 2.31 | `null` | `[]` |
| CC | `gather_page_ids.8` | `custom-call` | `...kspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 1.61 | `null` | `[]` |

#### Custom Call Shapes (`decode_c16`, verbatim from `get_hlo_text` with `{layout}`)

- **`gmm_v2-g_24-m_768-k_5120-act_None-n_5120-tm_128-tk_5120-tn_1280.67`** (`248.39 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[768,5120]{1,0:T(8,128)(2,1)}`, `u8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs: `bf16[768,5120]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_768-k_2560-act_None-n_5120-tm_128-tk_512-tn_1280.67`** (`147.70 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[768,2560]{1,0:T(8,128)(2,1)S(1)}`, `u8[24,1280,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs: `bf16[768,5120]{1,0:T(8,128)(2,1)}`
- **`fp8_paged_mqa_logits_dense.7`** (`51.04 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518`):
  - Operands: `s32[9]{0:T(128)}`, `s32[8]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[8,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[8,32]{1,0:T(8,128)}`, `s32[6799248,128]{1,0:T(8,128)}`, `s32[8,2,512]{2,1,0:T(2,128)}`
  - Outputs: `f32[8,131072]{1,0:T(8,128)}`
- **`csa2.44`** (`41.41 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`):
  - Operands: `s32[9]{0:T(128)S(1)}`, `s32[8]{0:T(128)S(1)}`, `s32[8]{0:T(128)S(1)}`, `s32[8,6]{1,0:T(8,128)S(1)}`, `s32[8,2]{1,0:T(8,128)S(1)}`, `bf16[8,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[8,512,128]{2,1,0:T(8,128)}`, `f32[8,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[8,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs: `bf16[8,64,512]{2,1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.6`** (`28.97 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402`):
  - Operands: `s32[9]{0:T(128)S(1)}`, `s32[32]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[8,32,128]{2,1,0:T(32,128)(4,1)S(1)}`, `f32[8,32]{1,0:T(8,128)S(1)}`, `s32[67584,128]{1,0:T(8,128)}`
  - Outputs: `f32[8,16384]{1,0:T(8,128)}`
- **`rope.103`** (`2.52 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`):
  - Operands: `s32[8]{0:T(128)S(1)}`, `bf16[8,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs: `bf16[8,512]{1,0:T(8,128)(2,1)}`
- **`write_packed_fp8_pages.7`** (`2.31 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`):
  - Operands: `s32[9]{0:T(128)}`, `s32[9]{0:T(128)}`, `s32[9]{0:T(128)}`, `s32[8]{0:T(128)}`, `s32[33,128]{1,0:T(8,128)}`, `s32[94434,72,128]{2,1,0:T(8,128)}`
  - Outputs: `s32[94434,72,128]{2,1,0:T(8,128)}`
- **`gather_page_ids.8`** (`1.61 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`):
  - Operands: `s32[8,512]{1,0:T(8,128)}`, `s32[8,512]{1,0:T(8,128)S(1)}`
  - Outputs: `s32[8,512]{1,0:T(8,128)}`

### 6.2 `decode_c256` (EXTEND Capture — `tt_jit_async_traverse_and_compile_compile_mlir_as_strided(8641871139653273584)`)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `sort.1221` | `sort` | `empty in trace` | 36502.57 | `null` | `[]` |
| #2 | `distributed_all_reduce.272` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 26696.30 | `null` | `[]` |
| #3 | `distributed_all_reduce.274` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 23386.05 | `null` | `[]` |
| #4 | `distributed_all_reduce.259` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 21383.79 | `null` | `[]` |
| #5 | `distributed_all_reduce.219` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 20897.29 | `null` | `[]` |
| #6 | `distributed_all_reduce.253` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 20556.93 | `null` | `[]` |
| #7 | `distributed_all_reduce.245` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 19676.75 | `null` | `[]` |
| #8 | `distributed_all_reduce.226` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 19218.67 | `null` | `[]` |
| #9 | `distributed_all_reduce.268` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 18877.81 | `null` | `[]` |
| #10 | `distributed_all_reduce.247` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 18663.86 | `null` | `[]` |
| #11 | `distributed_all_reduce.218` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 18071.83 | `null` | `[]` |
| #12 | `distributed_all_reduce.233` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 17661.41 | `null` | `[]` |
| #13 | `distributed_all_reduce.210` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 17327.26 | `null` | `[]` |
| #14 | `distributed_all_reduce.238` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 16936.47 | `null` | `[]` |
| #15 | `distributed_all_reduce.231` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 16269.47 | `null` | `[]` |
| #16 | `distributed_all_reduce.211` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 15222.63 | `null` | `[]` |
| #17 | `distributed_all_reduce.252` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 15013.52 | `null` | `[]` |
| #18 | `distributed_all_reduce.266` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14674.72 | `null` | `[]` |
| #19 | `distributed_all_reduce.239` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14638.24 | `null` | `[]` |
| #20 | `distributed_all_reduce.251` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14522.58 | `null` | `[]` |
| #21 | `distributed_all_reduce.216` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14102.68 | `null` | `[]` |
| #22 | `distributed_all_reduce.246` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14063.78 | `null` | `[]` |
| #23 | `distributed_all_reduce.212` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 13974.29 | `null` | `[]` |
| #24 | `gmm_v2-g_24-m_98304-k_5120-act_None-n_5120-tm_128-tk_51...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 13963.52 | `null` | `[]` |
| #25 | `distributed_all_reduce.224` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 13691.83 | `null` | `[]` |
| #26 | `distributed_all_reduce.225` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 13543.58 | `null` | `[]` |
| #27 | `distributed_all_reduce.267` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 13437.49 | `null` | `[]` |
| #28 | `distributed_all_reduce.258` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 13252.27 | `null` | `[]` |
| #29 | `sort.1220` | `sort` | `empty in trace` | 12974.62 | `null` | `[]` |
| #30 | `distributed_all_reduce.217` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 12952.08 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_5120-act_None-n_5120-tm_128-tk_51...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 12792.06 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.7` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 5194.83 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_512-tk_51...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 3936.86 | `null` | `[]` |
| CC | `csa2.106` | `custom-call` | `...sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 1123.14 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.7` | `custom-call` | `...tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 827.07 | `null` | `[]` |
| CC | `gather_page_ids.10` | `custom-call` | `...kspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 55.92 | `null` | `[]` |
| CC | `rope.134` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 38.70 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...ace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 4.36 | `null` | `[]` |

#### Custom Call Shapes (`decode_c256`, verbatim from `get_hlo_text` with `{layout}`)

- **`gmm_v2-g_24-m_98304-k_5120-act_None-n_5120-tm_128-tk_5120-tn_1280.69`** (`13963.52 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `u8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs: `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`gmm_v2-g_24-m_98304-k_5120-act_None-n_5120-tm_128-tk_5120-tn_1280.51`** (`12792.06 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `u8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs: `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`fp8_paged_mqa_logits_dense.7`** (`5194.83 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518`):
  - Operands: `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[6799248,128]{1,0:T(8,128)}`, `s32[64,2,512]{2,1,0:T(2,128)}`
  - Outputs: `f32[1024,131072]{1,0:T(8,128)}`
- **`gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_512-tk_512-tn_1280.69`** (`3936.86 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,2560]{1,0:T(8,128)(2,1)}`, `u8[24,1280,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs: `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`csa2.106`** (`1123.14 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`):
  - Operands: `s32[65]{0:T(128)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[64,21]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[1024,512,128]{2,1,0:T(8,128)}`, `f32[1024,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[1024,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs: `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.7`** (`827.07 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402`):
  - Operands: `s32[1025]{0:T(1024)S(1)}`, `s32[4096]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)S(1)}`, `s32[8650752,128]{1,0:T(8,128)}`
  - Outputs: `f32[1024,16384]{1,0:T(8,128)}`
- **`gather_page_ids.10`** (`55.92 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`):
  - Operands: `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,512]{1,0:T(8,128)S(1)}`
  - Outputs: `s32[1024,512]{1,0:T(8,128)}`
- **`rope.134`** (`38.70 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`):
  - Operands: `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs: `bf16[1024,512]{1,0:T(8,128)(2,1)}`
- **`write_packed_fp8_pages.7`** (`4.36 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`):
  - Operands: `s32[1025]{0:T(1024)}`, `s32[1025]{0:T(1024)}`, `s32[1025]{0:T(1024)}`, `s32[1024]{0:T(1024)}`, `s32[33,1024]{1,0:T(8,128)}`, `s32[94434,72,128]{2,1,0:T(8,128)}`
  - Outputs: `s32[94434,72,128]{2,1,0:T(8,128)}`

### 6.3 `prefill_32k` (`tt_jit_async_traverse_and_compile_compile_mlir_as_strided(8641871139653273584)`)

| Rank / Type | Trace Name | HLO Op | Source (`file:line`) | Avg µs/call | Fusion | Fused With |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| #1 | `sort.1221` | `sort` | `empty in trace` | 36508.37 | `null` | `[]` |
| #2 | `sort.898` | `sort` | `empty in trace` | 36307.00 | `null` | `[]` |
| #3 | `sort.882` | `sort` | `empty in trace` | 36620.50 | `null` | `[]` |
| #4 | `sort.891` | `sort` | `empty in trace` | 36296.62 | `null` | `[]` |
| #5 | `distributed_all_reduce.219` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 24927.47 | `null` | `[]` |
| #6 | `distributed_all_reduce.247` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 21017.69 | `null` | `[]` |
| #7 | `distributed_all_reduce.233` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 18667.18 | `null` | `[]` |
| #8 | `distributed_all_reduce.272` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 17591.07 | `null` | `[]` |
| #9 | `distributed_all_reduce.258` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 17202.53 | `null` | `[]` |
| #10 | `distributed_all_reduce.211` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 18987.96 | `null` | `[]` |
| #11 | `distributed_all_reduce.218` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 18769.11 | `null` | `[]` |
| #12 | `distributed_all_reduce.238` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 16272.20 | `null` | `[]` |
| #13 | `distributed_all_reduce.253` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 16202.18 | `null` | `[]` |
| #14 | `distributed_all_reduce.244` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 15862.32 | `null` | `[]` |
| #15 | `distributed_all_reduce.245` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 15131.87 | `null` | `[]` |
| #16 | `distributed_all_reduce.274` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14989.72 | `null` | `[]` |
| #17 | `distributed_all_reduce.252` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14913.18 | `null` | `[]` |
| #18 | `distributed_all_reduce.259` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14841.96 | `null` | `[]` |
| #19 | `distributed_all_reduce.266` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14584.26 | `null` | `[]` |
| #20 | `distributed_all_reduce.268` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14541.00 | `null` | `[]` |
| #21 | `distributed_all_reduce.246` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14298.84 | `null` | `[]` |
| #22 | `distributed_all_reduce.267` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14241.71 | `null` | `[]` |
| #23 | `distributed_all_reduce.239` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14088.46 | `null` | `[]` |
| #24 | `distributed_all_reduce.254` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14078.62 | `null` | `[]` |
| #25 | `distributed_all_reduce.210` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 15464.80 | `null` | `[]` |
| #26 | `distributed_all_reduce.226` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 15030.75 | `null` | `[]` |
| #27 | `distributed_all_reduce.251` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 13443.26 | `null` | `[]` |
| #28 | `sort.1220` | `sort` | `empty in trace` | 12987.54 | `null` | `[]` |
| #29 | `distributed_all_reduce.225` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 14222.76 | `null` | `[]` |
| #30 | `distributed_all_reduce.224` | `all-reduce` | `...n3.12/site-packages/torch/distributed/distributed_c10d.py:3245` | 13129.26 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_5120-act_None-n_5120-tm_128-tk_51...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 9726.23 | `null` | `[]` |
| CC | `fp8_paged_mqa_logits_dense.6` | `custom-call` | `...sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518` | 8322.70 | `null` | `[]` |
| CC | `gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_512-tk_51...` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517` | 2386.05 | `null` | `[]` |
| CC | `fp8_gathered_mqa_logits.4` | `custom-call` | `...tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402` | 1236.73 | `null` | `[]` |
| CC | `csa2.189` | `custom-call` | `...sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983` | 1112.92 | `null` | `[]` |
| CC | `gather_page_ids.11` | `custom-call` | `...kspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118` | 55.73 | `null` | `[]` |
| CC | `rope.188.q_hbm` | `custom-call` | `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485` | 19.01 | `null` | `[]` |
| CC | `write_packed_fp8_pages.7` | `custom-call` | `...ace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295` | 4.61 | `null` | `[]` |

#### Custom Call Shapes (`prefill_32k`, verbatim from `get_hlo_text` with `{layout}`)

- **`gmm_v2-g_24-m_98304-k_5120-act_None-n_5120-tm_128-tk_5120-tn_1280.69`** (`9726.23 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,5120]{1,0:T(8,128)(2,1)}`, `u8[24,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,10,1,5120]{3,2,1,0:T(1,128)}`
  - Outputs: `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`fp8_paged_mqa_logits_dense.6`** (`8322.70 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518`):
  - Operands: `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[3777360,128]{1,0:T(8,128)}`, `s32[64,1,512]{2,1,0:T(1,128)}`
  - Outputs: `f32[1024,65536]{1,0:T(8,128)}`
- **`gmm_v2-g_24-m_98304-k_2560-act_None-n_5120-tm_512-tk_512-tn_1280.69`** (`2386.05 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/moe/pallas/gmm_v2.py:2517`):
  - Operands: `s32[24]{0:T(128)S(1)}`, `s32[1]{0:T(128)}`, `bf16[98304,2560]{1,0:T(8,128)(2,1)}`, `u8[24,1280,5120]{2,1,0:T(32,128)(4,1)}`, `f32[24,5,1,5120]{3,2,1,0:T(1,128)S(1)}`
  - Outputs: `bf16[98304,5120]{1,0:T(8,128)(2,1)}`
- **`fp8_gathered_mqa_logits.4`** (`1236.73 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402`):
  - Operands: `s32[1025]{0:T(1024)S(1)}`, `s32[4096]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)S(1)}`, `s32[8650752,128]{1,0:T(8,128)}`
  - Outputs: `f32[1024,16384]{1,0:T(8,128)}`
- **`csa2.189`** (`1112.92 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:983`):
  - Operands: `s32[65]{0:T(128)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[64,21]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[1024,512,128]{2,1,0:T(8,128)}`, `f32[1024,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[416,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[1024,2,128]{2,1,0:T(2,128)S(1)}`
  - Outputs: `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`gather_page_ids.11`** (`55.73 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/core_attention/sparse_mla.py:118`):
  - Operands: `s32[1024,512]{1,0:T(8,128)}`, `s32[1024,512]{1,0:T(8,128)S(1)}`
  - Outputs: `s32[1024,512]{1,0:T(8,128)}`
- **`rope.188.q_hbm`** (`19.01 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/dsv4/rope.py:485`):
  - Operands: `s32[1024]{0:T(1024)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}`
  - Outputs: `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`
- **`write_packed_fp8_pages.7`** (`4.61 µs/call`, source `/sgl-workspace/sglang/sglang_tpu/kernels/index_selection/fp8/cache.py:295`):
  - Operands: `s32[1025]{0:T(1024)}`, `s32[1025]{0:T(1024)}`, `s32[1025]{0:T(1024)}`, `s32[1024]{0:T(1024)}`, `s32[33,1024]{1,0:T(8,128)}`, `s32[94434,72,128]{2,1,0:T(8,128)}`
  - Outputs: `s32[94434,72,128]{2,1,0:T(8,128)}`

---

## 7. Saved Raw XProf Artifacts

All raw XProf JSON outputs, full spilled `get_top_hlo_ops_full.json` / `get_hlo_stats_full.json`, exported `main_module.hlo.txt`, and DuckDB `query_events_db` outputs are preserved under `<xprof-artifacts>/{decode_c16,decode_c256,prefill_32k}/`.
