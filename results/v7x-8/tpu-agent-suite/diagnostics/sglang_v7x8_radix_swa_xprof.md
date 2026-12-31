# XProf Diagnostic Report: DeepSeek-V4.1-Flash-1214 (`iter1b_radix_swa_replay`) on TPU v7x-8

- **Profiler version:** `xprof 2.24.4` (`python3 -m xprof.cli.xprof_cli`)
- **Workload:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` on SGLang-TorchTPU (`nightly-dev-tpu-20261230-9f14796`), Host 0 of `2x(TP=8/attn_dp=8/EP=8)` on TPU v7x-8, native MXFP4 experts + FP8 dense, RadixAttention + `--enable-encoder-swa-bounded-replay` (`iter1b_radix_swa_replay`).
- **Overall status:** **`failed` (`trace_empty_or_partial`)** — 2 of 3 supplied traces (`decode_c16`, `prefill_32k`) are byte-exact against `capture_manifest.json` and fully analyzed below; **`decode_c256` is truncated on disk and unreadable by XProf**, so per diagnostic contract the request status is `failed` with `failure_reason: "trace_empty_or_partial"` rather than substituting or omitting it.

---

## 1. Trace Integrity & Coverage (Measured)

| Trace Label | On-Disk `.xplane.pb` Bytes | `capture_manifest.json` Bytes | Integrity | Read Wall Time | Traced Devices & XLA Op Event Counts (`aggregate_xplane_events` / `events_db_info`) |
|---|---:|---:|---|---:|---|
| `decode_c16` | `258,955,727` | `258,955,727` | **Intact** (exact match) | `91s` (`68s` Ph1 + `23s` Ph2) | `/device:TPU:0` (`350,227` XLA Ops), `/device:TPU:1` (`350,220` XLA Ops), `/device:TPU:0 SparseCore 0` (`3,570` SC Ops, `18,462` TEC 0), `/device:TPU:0 SparseCore 1` (`18,447` TEC 0), `/device:TPU:1 SparseCore 0` (`18,692` TEC 0), `/device:TPU:1 SparseCore 1` (`18,677` TEC 0), `/host:CPU` (`59,162` host events). Excludes `_counters_` (`34`/`32`) and `counters_0` (`94,039`). |
| `decode_c256` | `560,955,392` | `562,482,641` | **TRUNCATED** (`-1,527,249` bytes / `-1.46 MiB`, cut at a 16 KiB block boundary) | `27s` (failed) | Unreadable: `inspect_capture` / `get_kernel_stats` exit 4 with `INVALID_VALUE: Failed to parse XSpace protobuf data`; `get_kpi_metrics` / `get_overview` exit 3 with `E... profiler_plugin_impl.cc:206] Read less bytes than requested`; `create_events_db` exits 1 with `RuntimeError: OUT_OF_RANGE: Read less bytes than requested`. Re-fetch or re-capture `decode_c256` (checking `Content-Length` / byte count against `562,482,641`). |
| `prefill_32k` | `349,494,696` | `349,494,696` | **Intact** (exact match) | `133s` (`91s` Ph1 + `42s` Ph2) | `/device:TPU:0` (`320,022` XLA Ops), `/device:TPU:1` (`320,010` XLA Ops), `/device:TPU:0 SparseCore 0` (`10,093` SC Ops, `637,175` TEC 0), `/device:TPU:0 SparseCore 1` (`648,360` TEC 0), `/device:TPU:1 SparseCore 0` (`612,405` TEC 0), `/device:TPU:1 SparseCore 1` (`613,120` TEC 0), `/host:CPU` (`84,143` host events). Excludes `_counters_` (`50`/`46`) and `counters_0` (`94,039`). |

**Coverage caveat:** Each intact file (`tp0_gke-tpu-node.xplane.pb`) covers **1 TPU v7x chip (2 TensorCores: `TPU:0`, `TPU:1` and 4 SparseCores)** on Host 0 of the `TP=8 / attn_dp=8 / EP=8` deployment. The other 6 cores (`TPU:2..7` across the remaining 3 chips on Host 0) and Host 1's second replica are not traced in this file. Cross-rank load imbalance in EP MoE or DP attention can therefore appear on `TPU:0/1` as extended collective wait (`distributed_all_reduce` / `all-gather`) or host `gloo:gather` / `gloo:broadcast` synchronization stalls. Note also that `Sparse Core Ops` and `Async XLA Ops` timeline lines are populated on `/device:TPU:0` and `/device:TPU:0 SparseCore 0` only, while `XLA Ops` and `TEC 0` are populated symmetrically across both cores.

---

## 2. Requested KPI Fields & Measured Step Timings (Measured vs Tool Semantics)

### 2.1 Requested Fields (Verbatim XProf Tool Outputs)

| Requested Field | `decode_c16` | `prefill_32k` | Source Tool | Notes & Caveats |
|---|---:|---:|---|---|
| `duty_cycle_percent` | `47.1%` | `78.1%` | `get_kpi_metrics` | Whole-capture average. `decode_c16` includes a `174.8 ms` startup `gloo:gather` wait before step 1; steady-state decode duty cycle across 15 steps is **72.1%** (`16.205 / 22.463 ms`). `prefill_32k` includes two ~450 ms `gloo:broadcast` stalls + one `76.8 ms` tail recompile; steady-state chunk duty cycle is **96.5%** (`270.1 / 280.0 ms`). |
| `mxu_utilization_percent` | `2.23%` (`get_utilization_viewer`) / `null` (`get_kpi_metrics`) | `7.72%` (`get_utilization_viewer`) / `null` (`get_kpi_metrics`) | `get_utilization_viewer` (counters) / `get_kpi_metrics` (`unavailable`) | `get_kpi_metrics` returns `null` (`status: unavailable`). Periodic hardware counters in `get_utilization_viewer` (`counters_0`, 94,039 events) report whole-capture free-running averages: `decode_c16` `2.23%` (`MXU BF16: 0.30%`, `MXU E4M3+E5M2: 1.92%`, `idleness: 97.21%`); `prefill_32k` `7.72%` (`MXU BF16: 2.33%`, `MXU E4M3+E5M2: 5.39%`, `idleness: 91.07%`). XLA cost-model `compute_efficiency_percent` (lower bound due to opaque custom calls) is **`4.55%`** (`decode_c16`) and **`45.31%`** (`prefill_32k`). |
| `roofline_utilization` | `144.37%` (`provenance: mixed`) | `70.35%` (`provenance: mixed`) | `get_kpi_metrics`, `get_roofline_model` | **Lower bound for FLOPs** (`has_opaque_custom_calls: true`, `derived_flops_fraction: 0.0`). On `decode_c16`, XLA cost-model `hbm_bw_gibs = 4956.15 GiB/s` divided by single-core `peak_hbm_bw_gibs = 3433.0 GiB/s` yields `144.37%` (>100% artifact from 2-core/cost-model accounting; hardware-counter HBM BW in `get_utilization_viewer` is `9.8%` whole-capture, `HBM Read Ratio 88.19%`). On `prefill_32k`, `hbm_bw_gibs = 2415.19 GiB/s` (`70.35%` of `3433.0 GiB/s`), `bottleneck_OI = 179.73` vs TPU v7x `hbm_ridge_point = 279.085 FLOP/byte` (**HBM-bound**); hardware-counter HBM BW is `18.7%` whole-capture. |
| `peak_hbm_gib` | `88.4 GiB` | `88.47 GiB` | `get_kpi_metrics`, `get_memory_profile` | Out of `94.74 GiB` HBM capacity (`93.31%` / `93.38%` utilized): `stack = 6.62 GiB`, `heap = 81.78 / 81.85 GiB`, **`free = 6.34 / 6.27 GiB`**, `fragmentation = 92.12% / 92.03%`. |
| `tc_idle_ms_average` | `0.00 ms` | `0.00 ms` | `get_overview` | `get_overview` / `get_step_trace` (`NO_DATA`) read `0.00` because SGLang emits no step markers. True measured inter-step idle gaps from `XLA Modules` (`query_events_db`) are **`6.250 ms/step`** (`decode_c16`) and **`9.4–10.3 ms/chunk`** steady-state plus **`447.9 / 471.3 / 76.8 ms`** outlier stalls (`prefill_32k`). |
| `sc_idle_ms_average` | `null` (`N/A`) | `null` (`N/A`) | `none` | No XProf tool reports `sc_idle_ms_average` on step-markerless traces. From `analyze_async_overlap`, `TPU:0 SparseCore 0` `Sparse Core Ops` busy time is `32.76 ms` (`98.6%` concurrent with `TPU:0 XLA Ops`) in `decode_c16` and `862.05 ms` (`99.9%` concurrent) in `prefill_32k`. |
| `tc_infeed_ms_average` | `0.00 ms` | `0.00 ms` | `get_overview` | Serving trace emits no step markers and no XLA infeed ops. |

### 2.2 Step-Level Active vs Wall-Clock Timing (Measured from `query_events_db` `XLA Modules` on `TPU:0`)

| Metric | `decode_c16` (`step[DECODE bs=2]` per DP rank, `bs=8` padded) | `prefill_32k` (`step[EXTEND bs=1 toks=1024]` per DP rank, 1 tail `toks=165`) |
|---|---:|---:|
| Main forward steps captured | `15` steady-state steps (`213.29 – 543.88 ms`) | `16` chunks (`19.25 – 5475.91 ms`; 14 steady `270 ms` chunks, 1 initial `238.4 ms`, 1 outlier `320.9 ms`) |
| Active device forward time (`tt_jit_logits_processor...`) | **`16.205 ms` avg** (`min 15.752`, `max 16.589 ms`) | **`271.35 ms` avg** (`270.1 ms` steady-state median; `min 238.45`, `max 320.90 ms`) |
| Tiny post-step `tt_jit_*` modules on device | `~0.16 ms/step` across ~32 PJRT launches (`argmax`, `index_copy`, `cat`, `add`, `pad`, `where`, `embedding`, etc.) | `~0.20 ms/chunk` across ~33 PJRT launches |
| Steady-state inter-step device idle gap | **`6.250 ms` avg** (`min 6.029`, `max 6.560 ms`) = **27.82% of wall step** | **`9.89 ms` avg** (`9.41–10.26 ms`) across 12 normal chunk transitions (**3.5% of chunk wall time**) |
| Outlier host / synchronization / compile stalls | Initial `174.8 ms` `gloo:gather` stall (`29.4–204.2 ms`) before step 1 | Two `gloo:broadcast` stalls (`447.9 ms` gap after chunk 3, `471.3 ms` gap after chunk 8) + one `76.8 ms` gap after chunk 15 with **4 live PJRT compiles** (`tt_jit_new_zeros` ×2, `tt_jit_cat` ×2, `31–38 ms` each) for tail chunk `toks=165` |
| Steady-state wall step time (start-to-start) | **`22.463 ms`** (`44.52 tok/s/req`, `712 tok/s` at `c=16`) | **`280.1 ms` / steady chunk** (`3,656 tok/s/rank` steady; **`341.4 ms`/chunk** including capture-window stalls across `5,462.9 ms` span) |
| Total 2-core active HLO self-time (`get_hlo_stats --limit=0`) | `482.419 ms` (`241.209 ms`/core across `23,316` ops) | `8,293.571 ms` (`4,146.786 ms`/core across `20,146` ops) |
| `get_llo_analysis` status | `UNAVAILABLE` (`LLO_DATA_ABSENT`) — Pallas kernels are opaque blocks | `UNAVAILABLE` (`LLO_DATA_ABSENT`) — Pallas kernels are opaque blocks |
| `get_utilization_viewer` hardware counters (whole capture) | HBM `9.8%` (Rd `88.2%`), MXU `2.23%` (BF16 `0.30%`, FP8 `1.92%`), VPU ALU `3.45%`, Scalar `2.47%`, ICI Rd/Wr `0.29%` | HBM `18.7%` (Rd `86.2%`), MXU `7.72%` (BF16 `2.33%`, FP8 `5.39%`), VPU ALU `15.30%`, Scalar `10.95%`, ICI Rd/Wr `4.15%` |

### 2.3 What the Cost Model Cannot See

- **Opaque custom calls (`tpu_custom_call`):** Account for **`12.98%`** of profile time (**`24.1%`** of `TPU:0` active device time in `get_kernel_stats`, `58.11 ms / 241.09 ms`) in `decode_c16` and **`11.38%`** of profile time in `prefill_32k`. XLA assigns 0 FLOPs to `gmm_v2`, `csa2`, `fp8_paged_mqa_logits_dense`, `fp8_gathered_mqa_logits`, `rope`, `write_packed_fp8_pages`, and `gather_page_ids`. Therefore `compute_efficiency_percent` (`4.55%` / `45.31%`) and cost-model FLOP rates are strict lower bounds.
- **No LLO debug info (`LLO_DATA_ABSENT`):** Both traces were captured without `--xla_xprof_register_llo_debug_info=true`, so `get_llo_analysis` and `get_llo_static_analysis` cannot inspect inner VLIW bundle utilization or register spills inside Pallas kernels; each Pallas custom call is measured as an opaque wall-time block.
- **Hardware counters averaged over whole capture:** `get_utilization_viewer` reports cycle-weighted averages over the full capture including idle periods (`samples_per_metric: 2`), so it under-reports in-kernel HBM/MXU utilization relative to active device time.

---

## 3. Exact 100% Mutually Exclusive Architectural Attribution (Measured)

Classified leaf-first from full `get_hlo_stats --limit=0` Python call stacks (`23,316` ops in `decode_c16`, `20,146` ops in `prefill_32k`) with zero double-counting:

| Architectural Bucket | `decode_c16` 2-Core Active (ms) | `decode_c16` % Active | `decode_c16` % Wall (`22.46 ms`) | `decode_c16` ms/step | `prefill_32k` 2-Core Active (ms) | `prefill_32k` % Active | `prefill_32k` % Wall (`5,463 ms`) | `prefill_32k` ms/chunk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1a. EP/MoE Combine All-Reduce** (`twolevel_allreduce.py:624`, 40 ops) | `80.634` | **16.71%** | **12.05%** | `2.688` | `2,202.248` | **26.55%** | **21.12%** | `71.04` |
| **1b. EP/DP Dispatch All-Gather** (`dp_attention.py:778` / `moe_transport`, 81–84 ops) | `19.802` | **4.10%** | **2.96%** | `0.660` | `492.124` | **5.93%** | **4.72%** | `15.88` |
| **2a. MoE FP4 Grouped GEMMs** (`gmm_v2.py:2497` down + gate/up + `:333` act/quant) | `88.569` | **18.36%** | **13.24%** | `2.952` | `1,021.575` | **12.32%** | **9.80%** | `32.95` |
| **2b. MoE Dispatch/Combine SparseCore & Sort** (`ragged_gather*`, `fused_moe_op`) | `45.262` | **9.38%** | **6.76%** | `1.509` | `106.680` | **1.29%** | **1.02%** | `3.44` |
| **2c. MoE Router Gate & Top-K** (`vl_routing.py:104-105` + `deepseek_v2.py:606`) | `15.227` | **3.16%** | **2.28%** | `0.508` | `767.689` | **9.26%** | **7.36%** | `24.76` |
| **3a. Dense FP8 Linears** (`fp8_linear.py:410` matmuls + `:337/:345` dynamic quant) | `53.055` | **11.00%** | **7.93%** | `1.768` | `442.109` | **5.33%** | **4.24%** | `14.26` |
| **3b. Dense Attention/MLA Projections** (`deepseek_v4.py:641`) | `31.918` | **6.62%** | **4.77%** | `1.064` | `284.250` | **3.43%** | **2.73%** | `9.17` |
| **3c. Logits Processor / LM Head** (`logits_processor.py:1759`) | `14.013` | **2.90%** | **2.09%** | `0.467` | `15.908` | **0.19%** | **0.15%** | `0.51` |
| **4a. DSV4 Attention Core** (`csa2.py:929` + `csa2/cache.py`) | `19.699` | **4.08%** | **2.94%** | `0.657` | `408.702` | **4.93%** | **3.92%** | `13.18` |
| **4b. SWA Page Copy & Write** (`paged_swa.py:91/94/98/176`) | `4.931` | **1.02%** | **0.74%** | `0.164` | `248.387` | **2.99%** | **2.38%** | `8.01` |
| **4c. Attention Backend KV/SWA Gather & Prep** (`attention_backend.py:1088/1089/1122`) | `2.762` | **0.57%** | **0.41%** | `0.092` | `777.518` | **9.37%** | **7.46%** | `25.08` |
| **4d. RoPE Kernel + `cos_sin_cache` HBM Copy** (`rope.py:485` + 2 layout copies) | `27.350` | **5.67%** | **4.09%** | `0.912` | `69.161` | **0.83%** | **0.66%** | `2.23` |
| **5. SparseCore Top-K Indexer & Candidate Selection** (`selection.py:64`, `mqa_logits`, `sparsecore_topk`, `block_topk`) | `9.539` | **1.98%** | **1.43%** | `0.318` | `650.766` | **7.85%** | **6.24%** | `20.99` |
| **6. mHC Sinkhorn Loop & Residual Mixing** (`deepseek_v4_mhc.py` + `deepseek_v4.py:722-735` + `hooks.py:519-520`) | `49.871` | **10.34%** | **7.45%** | `1.662` | `584.070` | **7.04%** | **5.60%** | `18.84` |
| **7. Engram Device Ops** (`engram.py` FP8 linear + `engram_host.py` + `hooks.py:610-620`) | `4.387` | **0.91%** | **0.66%** | `0.146` | `35.177` | **0.42%** | **0.34%** | `1.14` |
| **8a. RMSNorm / LayerNorm** (non-mHC) | `2.540` | **0.53%** | **0.38%** | `0.085` | `6.805` | **0.08%** | **0.07%** | `0.22` |
| **8b. DP Attention Slice/Unpad/Prep** (`dp_attention.py:1175`) | `0.813` | **0.17%** | **0.12%** | `0.027` | `37.303` | **0.45%** | **0.36%** | `1.20` |
| **9. Compiler-Inserted Copies / Small `tt_jit_*` / Other** | `12.048` | **2.50%** | **1.80%** | `0.402` | `143.100` | **1.73%** | **1.37%** | `4.62` |
| **TOTAL ACTIVE DEVICE TIME** | **`482.419`** | **100.00%** | **72.14%** | **`16.08`** | **`8,293.571`** | **100.00%** | **79.53%** | **`267.53`** |
| **Host / Inter-Step Device Idle Gap (`cpu:0` critical path)** | *(inter-step)* | — | **27.82%** | **`6.250`** | *(gaps+stalls)* | — | **20.47%** | **`69.88` avg (`9.9` steady)** |

### 3.1 Targeted Deep-Dives Answering Every Caller Question

1. **MoE FP4 GEMMs + EP Dispatch/Combine + TP/EP Collectives (Total MoE = `51.71%` active in `decode_c16`, `55.35%` active in `prefill_32k`):**
   - **Zero `all-to-all` ops exist** in either trace. Instead, every one of the 40 MoE layers executes:
     1. `dp_attention.py:778` `all-gather` (`bf16[8,5120] -> bf16[64,5120]` in decode, `bf16[1024,5120] -> bf16[8192,5120]` in prefill): **`4.10%`** active decode / **`5.93%`** active prefill.
     2. Replicated MoE routing (`deepseek_v2.py:606` + `vl_routing.py:104-105` `topk` + `gather_fusion` over **all 8× gathered tokens** `f32[8192,384] -> 49,152`): **`3.16%`** active decode / **`9.26%`** active prefill (`702.3 ms` in `vl_routing.py` alone!).
     3. SparseCore `ragged_gather_v2` + `ragged_gather_reduce_v2` + `fused_moe_op` sort: **`9.38%`** active decode (`45.26 ms`) / **`1.29%`** active prefill (`106.68 ms`).
     4. Two `gmm_v2` MXFP4 grouped GEMMs (`48` local experts/rank) + `gmm_v2.py:333` activation/quantize: **`18.36%`** active decode / **`12.32%`** active prefill.
        - **Critical tiling anomaly:** In BOTH phases, the smaller down-projection `gmm_v2` (`k=2560, n=5120`, tiles `tk=512, tn=1280`) takes **`46.4 us/call`** (`55.66 ms = 11.54%`) in `decode_c16` and **`374.6 us/call`** (`462.61 ms = 5.58%`) in `prefill_32k` — **`2.04×` slower in decode and `1.70×` slower in prefill** than the twice-as-large gate+up `gmm_v2` (`k=5120, n=5120`, tiles `tk=5120, tn=5120`: `22.7 us/call` decode, `220.5 us/call` prefill)!
     5. Blocking `twolevel_allreduce.py:624` (`distributed_all_reduce` on `bf16[64,5120]` decode / `bf16[8192,5120]` prefill, 40 calls/step): **`16.71%`** active decode (`2.69 ms/step`) / **`26.55%`** active prefill (`71.04 ms/chunk`) — the single largest bottleneck in prefill and #1 on-device bottleneck in decode!
   - **Combined non-GEMM EP overhead addressable by fused EP MoE + local routing:** **`33.35%`** of active time in `decode_c16` (`24.06%` wall) and **`43.03%`** of active time in `prefill_32k` (`34.22%` wall).

2. **Dense FP8 Linears (`fp8_linear.py`) + MLA Projections (`deepseek_v4.py:641`):**
   - `fp8_linear.py` (excluding Engram): **`11.00%`** active decode (`53.06 ms`, `1.77 ms/step`) and **`5.33%`** active prefill (`442.11 ms`). Including Engram's 2 FP8 linears (`3.95 ms` decode / `14.33 ms` prefill): `11.69%` decode / `5.47%` prefill.
   - In `decode_c16`, **100% of `fp8_linear.py:410` matmuls run at tiny `M=16` or `M=64`**: `f8e4m3fn[16,1280]×[1280,32768]` (40 ops, `4.25%`), `f8e4m3fn[16,8192]×[8192,5120]` (40 ops, `3.78%`), `f8e4m3fn[16,6144]×[6144,25600]` (2 Engram ops, `0.82%`), `f8e4m3fn[16,5120]×[5120,1792]` (40 ops, `0.42%`), `f8e4m3fn[64,5120]×[5120,576]` (40 ops, `0.21%`), `f8e4m3fn[64,288]×[288,5120]` (40 ops, `0.11%`), plus **`2.06%`** (`9.93 ms`) in unfused dynamic per-token FP8 quantization (`abs_reduce_fusion` + `divide_convert_fusion`).
   - `deepseek_v4.py:641` (`fusion.1094`, batched `bf16[8,1024,4096]×bf16[8,8,4096]` MLA projection): **`6.62%`** active decode / **`3.43%`** active prefill.

3. **DSV4 Attention + SWA Page Copy + RoPE `cos_sin_cache` Copy:**
   - **CSA2 attention core (`csa2.py:929` + `csa2/cache.py`):** **`4.08%`** active decode (`13.7 us/call`) / **`4.93%`** active prefill (`131.8 us/call`).
   - **SWA KV gather & page copy (`attention_backend.py:1088/1089/1122` + `paged_swa.py`):** **`1.59%`** active decode (`7.69 ms`), exploding to **`12.36%`** active prefill (**`1,025.9 ms` = `33.1 ms/chunk`!**) — dominated by `attention_backend.py:1088` `gather_fusion.168` (`bf16[51200,512] -> bf16[8192,512]`, `639.6 ms = 7.71%` active!), `attention_backend.py:1089` (`1.01%`), `attention_backend.py:1122` (`0.64%`), and `paged_swa.py` (`write_swa_owned_pages` + gather/bitpack/slice, `248.4 ms = 2.99%` active).
   - **RoPE `cos_sin_cache` layout-mismatch bug (NEW FINDING caught by `detect_layout_mismatch_copies`):** `rope` requires `f32[1048576,64]{1,0}`, while input parameter `param.54` arrives in `{0,1:T(8,128)}`. XLA inserts **two full 1M-row HBM transpose copies (`copy.24075.cos_sin_cache_hbm_ref`, `copy.24420.cos_sin_cache_hbm_ref`, `268.4 MB` each = `1.074 GB` R+W per step)** costing **`20.63 ms` (`4.28%` of `decode_c16` active time, `688 us/step`!)** and `21.30 ms` (`0.26%` of `prefill_32k`).

4. **SparseCore Top-K Indexer & Candidate Selection:**
   - Total bucket: **`1.98%`** active decode (`9.54 ms`) / **`7.85%`** active prefill (**`650.77 ms` = `21.0 ms/chunk`**).
   - In `prefill_32k`, **`5.19%` active (`430.38 ms`, `#1`–`#4` individual HLO ops at `3.47 ms/call`!)** is VMEM-Read-bound TC `gather_fusion` (`index_candidates/selection.py:64`, gathering `s32[1024,2048]` via `s32[524288]`), followed by `fp8_paged_mqa_logits_dense` (`0.85%`, materializing a `536 MB` padded `f32[1024,131072]` score buffer), `fp8_gathered_mqa_logits` (`0.62%`, `f32[1024,16384]`), `sparsecore_topk.call-done` (`0.62%`), and `block_topk.call-done` (`0.27%`). Compact/flat scores + fusing or offloading the `selection.py:64` gather directly target this `7.85%` prefill block AND save ~536 MB peak activation HBM.

5. **mHC Sinkhorn Loop (`deepseek_v4_mhc.py` + `deepseek_v4.py:722-735` + `hooks.py:519-520`): YES — MATERIAL BOTTLENECK!**
   - **`decode_c16`:** **`49.871 ms` (`10.34%` of active device time, `1.662 ms/step`)** spanning **`14,080` HLO ops (`60.4%` of the entire graph's op count!)**. Over half (`29.30 ms = 6.07%` active) is the unrolled 4×4 Sinkhorn-Knopp loop (`deepseek_v4.py:734/735` = `12,240` tiny ops alone + `722/724/730`), with the rest in `deepseek_v4_mhc.py:457/458/655` (`1.94%`), `layernorm.py:1009/1015` (`1.37%`), and `hooks.py:519-520` (`0.69%`).
   - **`prefill_32k`:** **`584.070 ms` (`7.04%` of active device time, `18.84 ms/chunk`)** across `7,757` ops — dominated by `hooks.py:519-520` unfused `to_copy` (bf16→f32) + `multiply_reduce_fusion` (`3.20%` active) and `deepseek_v4_mhc.py:655/457/458` (`2.91%` active), plus `0.64%` in unrolled Sinkhorn (`deepseek_v4.py:722-735`).

6. **Engram Host Lookup & Device Staging: NO — NOT A BOTTLENECK!**
   - **Host (`cpu:0` `query_events_db`):**
     - `decode_c16`: `engram::h2d_submit` (`2.74 ms` across 60 calls, `45.6 us/call`), `engram::h2d_wait` (`1.94 ms`, `32.3 us/call`), `engram::slot_consumer_wait` (`1.35 ms`, `22.5 us/call`) -> **`~0.20 ms/step` (`<0.9%` of wall step)**.
     - `prefill_32k`: `engram::h2d_submit` (`3.21 ms` across 56 calls, `57.3 us/call`), `engram::slot_consumer_wait` (`1.95 ms`, `34.8 us/call`), `engram::h2d_wait` (`1.66 ms`, `27.6 us/call`) -> **`~0.22 ms/chunk` (`<0.08%` of chunk wall time)**.
   - **Device (`get_hlo_stats`):** **`4.387 ms` (`0.91%` active)** in `decode_c16` (of which `3.95 ms` is its 2 FP8 linears and only `0.44 ms` is `engram_host.py`/hooks) and **`35.177 ms` (`0.42%` active)** in `prefill_32k` (`14.33 ms` FP8 linears, `20.84 ms` hooks/`engram_host.py`).

7. **Logits Processor, Padded Logits Sampling & Host Critical Path:**
   - **On-device LM head (`convolution_convert_fusion`, `logits_processor.py:1759`):** **`#1` single HLO op in `decode_c16`** at **`467.1 us/step` (`2.90%` active)** — runs unsharded full vocab (`bf16[129280,5120]` = `1.324 GB` weight read per step!) for padded `bf16[8,5120]` (`bs=2` padded to 8), outputting `f32[8,129280]`.
   - **Host critical path (`decode_c16` `6.250 ms/step` = `27.82%` of steady-state wall step):** Immediately after the compiled forward ends, ~32 tiny separate `tt_jit_*` modules execute (`tt_jit_argmax`, `index_copy`, `add`, `cat`, `constant_pad_nd`, `full`, `index`, `clamp`, `where`, `sub`, `lt`, `ge`, `embedding`, `fill_`, `bitwise_or`, `new_zeros`), followed by synchronous `CopyTpuToCpu`, `gloo:gather`, `scheduler.get_next_batch_to_run`, and host dispatch for `step[DECODE bs=2]`. Folding post-forward sampling/metadata ops into the compiled graph / padded logits sampling + overlapping scheduler/D2H directly attacks this `6.25 ms` gap.

8. **Chunked Prefill Size (`1024` -> `2048` tokens/worker = `16,384` global):**
   - Currently `prefill_32k` runs `step[EXTEND bs=1 toks=1024]` per worker (`8,192` global) with `bottleneck_OI = 179.73` vs TPU v7x `hbm_ridge_point = 279.09` (**still HBM-bound**).
   - Doubling to `2048/worker` (`16,384` global) halves chunk count (32 → 16 chunks per 32K prompt), cutting steady-state inter-chunk host gaps (`9.89 ms × 16 = ~158 ms` saved per 32K prompt), halving per-chunk fixed HBM scans (`fp8_paged_mqa_logits_dense`, `cos_sin_cache` copies, MoE/dense weight loads), and pushing operational intensity toward the `279.1` ridge point.
   - **CRITICAL HBM CAPACITY WARNING:** Peak HBM is already **`88.47 / 94.74 GiB` (`93.38%`, only `6.27 GiB` free!)**. Doubling `toks=1024 -> 2048` doubles large peak activation tensors (`f32[1024,131072]` = `536 MB -> 1.07 GB`, `bf16[49152,5120]` = `503 MB -> 1.01 GB`, `bf16[8192,5120]` = `84 MB -> 168 MB`). **Land compact/flat indexer scores and fused EP MoE before or together with `chunked_prefill_size=16384` (2048/worker) to stay safely inside the `6.27 GiB` free HBM budget.**

---

## 4. Ranked Actionable Optimization Levers (Inferred Priority Grounded in Measured Shares)

### 4.1 `decode_c16` Levers (Ranked by % of `22.463 ms` Steady-State Wall Step; Active-Device % Shown Alongside)

| Rank | Kind | Target / Cost | Wall Share | Active Share | ms/step | Next Step for `iter3_fused_ep_xprof_opt` |
|---:|---|---|---:|---:|---:|---|
| 1 | `host-critical-path` | Inter-step device idle gap (`CopyTpuToCpu`, `gloo:gather`, `scheduler.get_next_batch_to_run`, 32 tiny `tt_jit_*` post-forward sampling/metadata launches) | **27.82%** | — | `6.250` | Fuse padded logits sampling + post-step metadata (`argmax`, `index_copy`, `embedding`, `cat`, `pad`) into compiled graph / overlap scheduler & D2H transfer with next decode step. |
| 2 | `exposed-collective` | Non-fused EP MoE collectives: 40 blocking `twolevel_allreduce` (`bf16[64,5120]`, `16.71%` act) + `dp_attention` `all-gather` (`4.10%` act); zero `all-to-all` ops | **15.02%** | **20.82%** | `3.348` | Replace `all-gather` + `twolevel_allreduce` with **fused EP MoE (`all-to-all` dispatch/combine)**; combined with Lever 4 (`12.54%` act), addresses `33.35%` of active decode time. |
| 3 | `kernel-block` | MoE FP4 grouped GEMMs (`gmm_v2` down-proj `k=2560,n=5120,tk=512,tn=1280` is `11.54%` act at `46.4 us` — 2.04× slower than twice-as-large gate+up `k=5120,tk=5120,tn=5120` at `22.7 us`) | **13.24%** | **18.36%** | `2.952` | Fix `gmm_v2` down-proj tiling (`tk=2560, tn=5120` instead of `tk=512, tn=1280`) and integrate into fused EP MXFP4 MoE kernel; also fuse `:333` act/quant (`1.18%` act). |
| 4 | `sharding-overhead` | Non-fused EP token prep (`ragged_gather_reduce_v2` `5.27%`, `ragged_gather_v2` `2.19%`, `fused_moe_op` sort `1.91%`) + replicated 8×-token `vl_routing` & gate (`3.16%`) | **9.04%** | **12.54%** | `2.017` | Route locally on local tokens BEFORE EP all-to-all and eliminate separate SparseCore ragged gather/reduce passes via fused EP MoE. |
| 5 | `kernel-block` | Small-M (`M=16/64`) dense FP8 linears (`fp8_linear.py`: 210 matmuls `9.61%` act + unfused dynamic quant `abs_reduce`/`divide_convert` `2.06%` act; `11.00%` excl. Engram) | **7.93%** | **11.00%** | `1.768` | Implement fused **FP8 small-M linear kernel** (fusing dynamic per-token FP8 quantization + MXU matmul for `M<=64`). |
| 6 | `kernel-block` | mHC Sinkhorn loop & residual mixing (`deepseek_v4.py:722-735` = `12,240+` tiny unrolled ops `6.07%` act + `deepseek_v4_mhc.py`/`layernorm`/`hooks` `4.27%` act) | **7.45%** | **10.34%** | `1.662` | Fuse 4×4 Sinkhorn-Knopp iterations + mHC residual mixing into a single Pallas kernel or fused XLA loop (eliminating ~14K micro-ops from the decode graph). |
| 7 | `recompilation-padding` | Two redundant layout-mismatch HBM copies of 1M-entry `cos_sin_cache` (`f32[1048576,64]{0,1} -> {1,0}`, `1.074 GB` R+W/step, `344 us × 2`) before `rope` | **3.09%** | **4.28%** | `0.688` | **Quick zero-risk win:** Pre-store `cos_sin_cache` in `{1,0}` layout (matching `rope`'s `operand_layout_constraints`) and trim row count from `1,048,576` to `max_model_len`. |
| 8 | `sharding-overhead` | Unsharded full-vocab LM head (`convolution_convert_fusion`, `bf16[129280,5120] × bf16[8,5120]`, `#1` single HLO op at `467.1 us/step`) streaming `1.324 GB` weights on every core | **2.09%** | **2.90%** | `0.467` | Vocab-shard `lm_head` across TP=8 (8× less HBM weight read) or fuse padded logits + top-k/argmax sampling and tighten decode padding buckets (`bs=2` vs `bs=8`). |

### 4.2 `prefill_32k` Levers (Ranked by % of `5,462.9 ms` Capture Wall Span; Active-Device % Shown Alongside)

| Rank | Kind | Target / Cost | Wall Share | Active Share | ms/chunk | Next Step for `iter3_fused_ep_xprof_opt` |
|---:|---|---|---:|---:|---:|---|
| 1 | `exposed-collective` | 40 blocking EP `twolevel_allreduce` (`bf16[8192,5120]`, `26.55%` act) + `dp_attention` `all-gather` (`5.93%` act); zero `all-to-all` ops | **25.84%** | **32.49%** | `86.92` | Replace `all-gather` + `twolevel_allreduce` with **fused EP MoE (`all-to-all`)**; with Lever 5 (`10.55%` act), addresses **`43.03%`** of active prefill time. |
| 2 | `host-critical-path` | Two `gloo:broadcast` / `scheduler.recv_requests` stalls (`447.9 + 471.3 ms` = `16.83%` wall) + 12 normal `9.89 ms` inter-chunk gaps (`2.17%`) + `76.8 ms` tail-chunk (`toks=165`) live PJRT recompile (`1.41%`) | **20.47%** | — | `69.88` avg (`9.89` steady) | Increase `chunked_prefill_size` from `1024` to `2048/worker` (`16384` global) to halve chunk boundaries/broadcasts, pad tail `toks=165` to precompiled bucket to eliminate 4 live compiles, and audit cross-DP `gloo:broadcast` imbalance. Watch `6.27 GiB` HBM headroom! |
| 3 | `kernel-block` | SWA KV-cache gather & page copy (`attention_backend.py:1088` `gather_fusion.168` `bf16[51200,512]->[8192,512]` `7.71%` act + `:1089/:1122` `1.65%` + `paged_swa.py` `2.99%`) | **9.83%** | **12.36%** | `33.09` | Implement **SWA VMEM page copy** to eliminate HBM-bound `gather_fusion.168` and `paged_swa` scatter/bitpack overhead. |
| 4 | `kernel-block` | MoE FP4 grouped GEMMs (`gmm_v2` `m=49152`: down-proj `k=2560,tk=512,tn=1280` `5.58%` at `374.6 us` — 1.70× slower than gate+up `k=5120,tk=5120,tn=5120` `3.28%` at `220.5 us` + `:333` act/quant `3.46%`) | **9.80%** | **12.32%** | `32.95` | Retile `gmm_v2` down-proj (`tk=2560, tn=5120`) and fuse `:333` SwiGLU/quantization into fused EP MoE. |
| 5 | `sharding-overhead` | Replicated 8×-token MoE routing (`vl_routing.py:104-105` `topk` `3.47%` + `gather_fusion` `4.98%` + gate `0.79%` = `9.26%` act on `f32[8192,384]`) + `ragged_gather`/sort (`1.29%`) | **8.39%** | **10.55%** | `28.20` | Perform MoE routing locally on `1024` (or `2048`) local tokens BEFORE EP all-to-all (cuts `vl_routing` + gate work by 8×, saving ~`8.1%` active prefill time). |
| 6 | `kernel-block` | SparseCore top-k indexer & candidate selection: 4 VMEM-Read-bound TC `gather_fusion` ops (`selection.py:64`, **`5.19%` act, `#1–#4` ops at `3.47 ms/call`**) + `fp8_paged_mqa_logits_dense` (`0.85%`, `536 MB` output) + `fp8_gathered_mqa_logits` (`0.62%`) + `sparsecore_topk` (`0.62%`) + `block_topk` (`0.27%`) | **6.24%** | **7.85%** | `20.99` | Deploy **SparseCore top-k compact/flat scores** and replace/fuse the `selection.py:64` `s32[1024,2048]` TC gather (`5.19%` act); also saves ~536 MB peak activation HBM. |
| 7 | `kernel-block` | mHC Sinkhorn loop & residual mixing (`hooks.py:519-520` unfused `to_copy` + `multiply_reduce_fusion` `3.20%` act + `deepseek_v4_mhc.py` `2.91%` + unrolled Sinkhorn `0.64%`) | **5.60%** | **7.04%** | `18.84` | Fuse `hooks.py:519-520` bf16→f32 cast + residual mix + Sinkhorn into a single fused kernel. |
| 8 | `kernel-block` | Dense FP8 linears (`fp8_linear.py`: matmuls `3.76%` + dynamic quant `1.70%`; `5.33%` act excl. Engram; plus `3.43%` act / `2.73%` wall in `deepseek_v4.py:641` dense MLA projections) | **4.24%** | **5.33%** | `14.26` | Increasing `chunked_prefill_size` to `2048/worker` amortizes HBM weight reads; fuse dynamic FP8 activation quantization (`1.70%` act). |

---

## 5. Top-30 HLO Operations with Provenance & Fusion (Measured)

### 5.1 `decode_c16` Top-30 HLO Ops (`total_self_time_ms_all_records = 482.419 ms` across 2 cores; `total_profile_time_ms = 853.084 ms`)

| Rank | Trace Name | HLO Op | Category | 2-Core Self (ms) | % Active | % Profile | Occ | Per-Call (us) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `convolution_convert_fusion` | `fusion` | `convolution fusion` | 14.013 | 2.90% | 1.64% | 30 | 467.10 | `python/sglang/srt/layers/logits_processor.py:1759:0` | `fused_computation.553` | `fusion, convolution, convert` |
| 2 | `copy.24075.cos_sin_cache_hbm_ref` | `copy` | `data formatting` | 10.319 | 2.14% | 1.21% | 30 | 343.96 | `empty in trace` | `null` | `[]` |
| 3 | `copy.24420.cos_sin_cache_hbm_ref` | `copy` | `data formatting` | 10.311 | 2.14% | 1.21% | 30 | 343.70 | `empty in trace` | `null` | `[]` |
| 4 | `distributed_all_reduce.247` | `all-reduce` | `all-reduce` | 4.399 | 0.91% | 0.52% | 30 | 146.63 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 5 | `distributed_all_reduce.239` | `all-reduce` | `all-reduce` | 2.947 | 0.61% | 0.35% | 30 | 98.24 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 6 | `distributed_all_reduce.219` | `all-reduce` | `all-reduce` | 2.888 | 0.60% | 0.34% | 30 | 96.26 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 7 | `distributed_all_reduce.218` | `all-reduce` | `all-reduce` | 2.814 | 0.58% | 0.33% | 30 | 93.81 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 8 | `distributed_all_reduce.212` | `all-reduce` | `all-reduce` | 2.668 | 0.55% | 0.31% | 30 | 88.92 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 9 | `distributed_all_reduce.272` | `all-reduce` | `all-reduce` | 2.634 | 0.55% | 0.31% | 30 | 87.79 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 10 | `distributed_all_reduce.265` | `all-reduce` | `all-reduce` | 2.555 | 0.53% | 0.30% | 30 | 85.15 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 11 | `gmm_v2-g_48-m_384-k_2560-act_None-n_5120-tm_128-tk_512-tn_1280.67` | `custom-call` | `custom-call` | 2.507 | 0.52% | 0.29% | 30 | 83.55 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | `[]` |
| 12 | `distributed_all_reduce.237` | `all-reduce` | `all-reduce` | 2.466 | 0.51% | 0.29% | 30 | 82.19 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 13 | `distributed_all_reduce.240` | `all-reduce` | `all-reduce` | 2.459 | 0.51% | 0.29% | 30 | 81.95 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 14 | `distributed_all_reduce.232` | `all-reduce` | `all-reduce` | 2.396 | 0.50% | 0.28% | 30 | 79.86 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 15 | `distributed_all_reduce.258` | `all-reduce` | `all-reduce` | 2.339 | 0.48% | 0.27% | 30 | 77.95 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 16 | `distributed_all_reduce.260` | `all-reduce` | `all-reduce` | 2.334 | 0.48% | 0.27% | 30 | 77.80 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 17 | `distributed_all_reduce.224` | `all-reduce` | `all-reduce` | 2.202 | 0.46% | 0.26% | 30 | 73.40 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 18 | `distributed_all_reduce.231` | `all-reduce` | `all-reduce` | 2.086 | 0.43% | 0.24% | 30 | 69.53 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 19 | `gmm_v2-g_48-m_384-k_2560-act_None-n_5120-tm_128-tk_512-tn_1280.76` | `custom-call` | `custom-call` | 2.081 | 0.43% | 0.24% | 30 | 69.36 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | `[]` |
| 20 | `gmm_v2-g_48-m_384-k_2560-act_None-n_5120-tm_128-tk_512-tn_1280.43` | `custom-call` | `custom-call` | 2.079 | 0.43% | 0.24% | 30 | 69.30 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | `[]` |
| 21 | `distributed_all_reduce.226` | `all-reduce` | `all-reduce` | 2.078 | 0.43% | 0.24% | 30 | 69.26 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 22 | `fusion.204` | `fusion` | `convolution fusion` | 2.077 | 0.43% | 0.24% | 30 | 69.25 | `sglang_tpu/fp8_linear.py:410:0` | `fused_computation.559` | `fusion, convolution, broadcast, multiply, convert` |
| 23 | `distributed_all_reduce.210` | `all-reduce` | `all-reduce` | 2.057 | 0.43% | 0.24% | 30 | 68.57 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 24 | `distributed_all_reduce.238` | `all-reduce` | `all-reduce` | 2.055 | 0.43% | 0.24% | 30 | 68.51 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 25 | `gmm_v2-g_48-m_384-k_2560-act_None-n_5120-tm_128-tk_512-tn_1280.59` | `custom-call` | `custom-call` | 2.052 | 0.43% | 0.24% | 30 | 68.41 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | `[]` |
| 26 | `gmm_v2-g_48-m_384-k_2560-act_None-n_5120-tm_128-tk_512-tn_1280.71` | `custom-call` | `custom-call` | 2.036 | 0.42% | 0.24% | 30 | 67.86 | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | `null` | `[]` |
| 27 | `distributed_all_reduce.253` | `all-reduce` | `all-reduce` | 2.029 | 0.42% | 0.24% | 30 | 67.63 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 28 | `distributed_all_reduce.268` | `all-reduce` | `all-reduce` | 2.003 | 0.42% | 0.23% | 30 | 66.75 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 29 | `distributed_all_reduce.216` | `all-reduce` | `all-reduce` | 1.990 | 0.41% | 0.23% | 30 | 66.34 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 30 | `distributed_all_reduce.211` | `all-reduce` | `all-reduce` | 1.988 | 0.41% | 0.23% | 30 | 66.26 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |

### 5.2 `decode_c16` All Pallas/Mosaic Custom-Call Families (`tpu_custom_call`) & Exact Call Shapes

| Trace Name (Representative) | Dispatcher Source (`file:line`) | Per-Call (us) | Operand Shapes & Layouts | Output Shapes & Layouts |
|---|---|---:|---|---|
| `gmm_v2-g_48-m_384-k_2560-act_None-n_5120-tm_128-tk_512-tn_1280.67` | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | 83.55 | `s32[48]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[384,2560]{1,0:T(8,128)(2,1)}`, `u8[48,1280,5120]{2,1,0:T(32,128)(4,1)}`, `f32[48,5,1,5120]{3,2,1,0:T(1,128)}` | `bf16[384,5120]{1,0:T(8,128)(2,1)}` |
| `gmm_v2-g_48-m_384-k_5120-act_None-n_5120-tm_128-tk_5120-tn_5120.67` | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | 36.89 | `s32[48]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[384,5120]{1,0:T(8,128)(2,1)}`, `u8[48,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[48,10,1,5120]{3,2,1,0:T(1,128)}` | `bf16[384,5120]{1,0:T(8,128)(2,1)}` |
| `fp8_paged_mqa_logits_dense.7` | `sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518:13` | 23.36 | `s32[9]{0:T(128)}`, `s32[8]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[8,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[8,32]{1,0:T(8,128)}`, `s32[5520816,128]{1,0:T(8,128)}`, `s32[8,2,512]{2,1,0:T(2,128)}` | `f32[8,131072]{1,0:T(8,128)}` |
| `csa2.63` | `sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:929:11` | 15.30 | `s32[9]{0:T(128)S(1)}`, `s32[8]{0:T(128)S(1)}`, `s32[8]{0:T(128)S(1)}`, `s32[8,6]{1,0:T(8,128)S(1)}`, `s32[8,2]{1,0:T(8,128)S(1)}`, `bf16[8,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[8,512,128]{2,1,0:T(8,128)}`, `f32[8,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[800,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[8,2,128]{2,1,0:T(2,128)S(1)}` | `bf16[8,64,512]{2,1,0:T(8,128)(2,1)}` |
| `fp8_gathered_mqa_logits.5` | `sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402:11` | 13.26 | `s32[9]{0:T(128)}`, `s32[32]{0:T(128)}`, `s32[]{:T(128)}`, `f8e4m3fn[8,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[8,32]{1,0:T(8,128)}`, `s32[67584,128]{1,0:T(8,128)}` | `f32[8,16384]{1,0:T(8,128)}` |
| `rope.118` | `sglang_tpu/dsv4/rope.py:485:11` | 2.84 | `s32[8]{0:T(128)}`, `bf16[8,512]{1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}` | `bf16[8,512]{1,0:T(8,128)(2,1)}` |
| `write_packed_fp8_pages.7` | `sglang_tpu/kernels/index_selection/fp8/cache.py:295:11` | 2.19 | `s32[9]{0:T(128)S(1)}`, `s32[9]{0:T(128)S(1)}`, `s32[9]{0:T(128)S(1)}`, `s32[8]{0:T(128)S(1)}`, `s32[33,128]{1,0:T(8,128)S(1)}`, `s32[76678,72,128]{2,1,0:T(8,128)}` | `s32[76678,72,128]{2,1,0:T(8,128)}` |
| `gather_page_ids.8` | `sglang_tpu/dsv4/core_attention/sparse_mla.py:118:10` | 1.36 | `s32[8,512]{1,0:T(8,128)S(1)}`, `s32[8,512]{1,0:T(8,128)S(1)}` | `s32[8,512]{1,0:T(8,128)S(1)}` |

*(Note: `source_file` is omitted for custom calls because `/sgl-workspace/sglang/...` resides inside the remote container image and no running `server` job ID was provided for `introspect_kernel.py`.)*

### 5.3 `prefill_32k` Top-30 HLO Ops (`total_self_time_ms_all_records = 8,293.571 ms` across 2 cores; `total_profile_time_ms = 10,923.829 ms`)

| Rank | Trace Name | HLO Op | Category | 2-Core Self (ms) | % Active | % Profile | Occ | Per-Call (us) | Source (`file:line`) | Fusion | Fused With |
|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | `gather_fusion` | `fusion` | `custom fusion` | 107.585 | 1.30% | 0.98% | 31 | 3470.49 | `sglang_tpu/models/deepseek_v41/kernels/index_candidates/selection.py:64:12` | `fused_computation` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate, custom-call, gather` |
| 2 | `gather_fusion.3` | `fusion` | `custom fusion` | 107.585 | 1.30% | 0.98% | 31 | 3470.48 | `sglang_tpu/models/deepseek_v41/kernels/index_candidates/selection.py:64:12` | `fused_computation.3` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate, custom-call, gather` |
| 3 | `gather_fusion.1` | `fusion` | `custom fusion` | 107.585 | 1.30% | 0.98% | 31 | 3470.48 | `sglang_tpu/models/deepseek_v41/kernels/index_candidates/selection.py:64:12` | `fused_computation.1` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate, custom-call, gather` |
| 4 | `gather_fusion.2` | `fusion` | `custom fusion` | 107.585 | 1.30% | 0.98% | 31 | 3470.48 | `sglang_tpu/models/deepseek_v41/kernels/index_candidates/selection.py:64:12` | `fused_computation.2` | `broadcast, reshape, transpose, and, shift-right-logical, concatenate, custom-call, gather` |
| 5 | `distributed_all_reduce.239` | `all-reduce` | `all-reduce` | 94.037 | 1.13% | 0.86% | 31 | 3033.45 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 6 | `distributed_all_reduce.218` | `all-reduce` | `all-reduce` | 89.767 | 1.08% | 0.82% | 31 | 2895.70 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 7 | `distributed_all_reduce.233` | `all-reduce` | `all-reduce` | 83.384 | 1.01% | 0.76% | 31 | 2689.82 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 8 | `distributed_all_reduce.272` | `all-reduce` | `all-reduce` | 76.657 | 0.92% | 0.70% | 31 | 2472.80 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 9 | `distributed_all_reduce.245` | `all-reduce` | `all-reduce` | 70.657 | 0.85% | 0.65% | 31 | 2279.26 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 10 | `distributed_all_reduce.253` | `all-reduce` | `all-reduce` | 68.137 | 0.82% | 0.62% | 31 | 2197.98 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 11 | `distributed_all_reduce.224` | `all-reduce` | `all-reduce` | 67.902 | 0.82% | 0.62% | 31 | 2190.39 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 12 | `distributed_all_reduce.226` | `all-reduce` | `all-reduce` | 66.288 | 0.80% | 0.61% | 31 | 2138.31 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 13 | `distributed_all_reduce.266` | `all-reduce` | `all-reduce` | 64.121 | 0.77% | 0.59% | 31 | 2068.42 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 14 | `distributed_all_reduce.259` | `all-reduce` | `all-reduce` | 64.034 | 0.77% | 0.59% | 31 | 2065.61 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 15 | `distributed_all_reduce.212` | `all-reduce` | `all-reduce` | 62.026 | 0.75% | 0.57% | 30 | 2067.54 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 16 | `distributed_all_reduce.219` | `all-reduce` | `all-reduce` | 61.655 | 0.74% | 0.56% | 31 | 1988.86 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 17 | `distributed_all_reduce.275` | `all-reduce` | `all-reduce` | 57.956 | 0.70% | 0.53% | 31 | 1869.54 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 18 | `distributed_all_reduce.238` | `all-reduce` | `all-reduce` | 56.856 | 0.69% | 0.52% | 31 | 1834.08 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 19 | `distributed_all_reduce.240` | `all-reduce` | `all-reduce` | 56.754 | 0.68% | 0.52% | 31 | 1830.76 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 20 | `distributed_all_reduce.254` | `all-reduce` | `all-reduce` | 55.596 | 0.67% | 0.51% | 31 | 1793.42 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 21 | `distributed_all_reduce.246` | `all-reduce` | `all-reduce` | 54.273 | 0.65% | 0.50% | 31 | 1750.74 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 22 | `distributed_all_reduce.260` | `all-reduce` | `all-reduce` | 54.258 | 0.65% | 0.50% | 31 | 1750.26 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 23 | `distributed_all_reduce.268` | `all-reduce` | `all-reduce` | 53.802 | 0.65% | 0.49% | 31 | 1735.56 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 24 | `distributed_all_reduce.274` | `all-reduce` | `all-reduce` | 52.225 | 0.63% | 0.48% | 31 | 1684.69 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 25 | `distributed_all_reduce.237` | `all-reduce` | `all-reduce` | 51.517 | 0.62% | 0.47% | 31 | 1661.82 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 26 | `distributed_all_reduce.251` | `all-reduce` | `all-reduce` | 51.375 | 0.62% | 0.47% | 31 | 1657.24 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 27 | `distributed_all_reduce.231` | `all-reduce` | `all-reduce` | 50.366 | 0.61% | 0.46% | 31 | 1624.71 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 28 | `distributed_all_reduce.247` | `all-reduce` | `all-reduce` | 50.029 | 0.60% | 0.46% | 31 | 1613.83 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 29 | `distributed_all_reduce.267` | `all-reduce` | `all-reduce` | 49.878 | 0.60% | 0.46% | 31 | 1608.96 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |
| 30 | `distributed_all_reduce.258` | `all-reduce` | `all-reduce` | 49.388 | 0.60% | 0.45% | 31 | 1593.17 | `python/sglang/srt/distributed/parallel_state.py:1154:0` | `null` | `[]` |

### 5.4 `prefill_32k` All Pallas/Mosaic Custom-Call Families (`tpu_custom_call`) & Exact Call Shapes

| Trace Name (Representative) | Dispatcher Source (`file:line`) | Per-Call (us) | Operand Shapes & Layouts | Output Shapes & Layouts |
|---|---|---:|---|---|
| `gmm_v2-g_48-m_49152-k_2560-act_None-n_5120-tm_512-tk_512-tn_1280.51` | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | 683.38 | `s32[48]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[49152,2560]{1,0:T(8,128)(2,1)}`, `u8[48,1280,5120]{2,1,0:T(32,128)(4,1)}`, `f32[48,5,1,5120]{3,2,1,0:T(1,128)}` | `bf16[49152,5120]{1,0:T(8,128)(2,1)}` |
| `fp8_paged_mqa_logits_dense.7` | `sglang_tpu/kernels/index_selection/fp8/mqa_logits/dense.py:518:13` | 633.39 | `s32[65]{0:T(128)}`, `s32[1024]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[5520816,128]{1,0:T(8,128)}`, `s32[64,2,512]{2,1,0:T(2,128)}` | `f32[1024,131072]{1,0:T(8,128)}` |
| `gmm_v2-g_48-m_49152-k_5120-act_None-n_5120-tm_128-tk_5120-tn_5120.60` | `sglang_tpu/moe/pallas/gmm_v2.py:2497:10` | 456.17 | `s32[48]{0:T(128)}`, `s32[1]{0:T(128)}`, `bf16[49152,5120]{1,0:T(8,128)(2,1)}`, `u8[48,2560,5120]{2,1,0:T(32,128)(4,1)}`, `f32[48,10,1,5120]{3,2,1,0:T(1,128)}` | `bf16[49152,5120]{1,0:T(8,128)(2,1)}` |
| `fp8_gathered_mqa_logits.4` | `sglang_tpu/models/deepseek_v41/kernels/index_candidates/sparse.py:402:11` | 416.12 | `s32[1025]{0:T(1024)}`, `s32[4096]{0:T(1024)}`, `s32[]{:T(128)}`, `f8e4m3fn[1024,32,128]{2,1,0:T(32,128)(4,1)}`, `f32[1024,32]{1,0:T(8,128)}`, `s32[8650752,128]{1,0:T(8,128)}` | `f32[1024,16384]{1,0:T(8,128)}` |
| `csa2.119` | `sglang_tpu/models/deepseek_v41/kernels/csa2/csa2.py:929:11` | 275.80 | `s32[65]{0:T(128)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[64,21]{1,0:T(8,128)S(1)}`, `s32[64,2]{1,0:T(8,128)S(1)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `s32[1024,512,128]{2,1,0:T(8,128)}`, `f32[1024,1,512]{2,1,0:T(1,128)S(1)}`, `bf16[800,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[64,1]{1,0:T(8,128)S(1)}`, `f32[1024,2,128]{2,1,0:T(2,128)S(1)}` | `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}` |
| `rope.117.q_hbm` | `sglang_tpu/dsv4/rope.py:485:11` | 25.10 | `s32[1024]{0:T(1024)}`, `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}`, `f32[1048576,64]{1,0:T(8,128)}` | `bf16[1024,64,512]{2,1,0:T(8,128)(2,1)}` |
| `gather_page_ids.12` | `sglang_tpu/dsv4/core_attention/sparse_mla.py:118:10` | 13.73 | `s32[1024,512]{1,0:T(8,128)S(1)}`, `s32[1024,512]{1,0:T(8,128)S(1)}` | `s32[1024,512]{1,0:T(8,128)S(1)}` |
| `write_packed_fp8_pages.7` | `sglang_tpu/kernels/index_selection/fp8/cache.py:295:11` | 3.96 | `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1025]{0:T(1024)S(1)}`, `s32[1024]{0:T(1024)S(1)}`, `s32[33,1024]{1,0:T(8,128)S(1)}`, `s32[76678,72,128]{2,1,0:T(8,128)}` | `s32[76678,72,128]{2,1,0:T(8,128)}` |

---

## 6. Saved Raw Tool Artifacts

All raw XProf JSON outputs, Events DB SQL results, and exported HLO texts are saved under `<xprof-tool-artifact>` (`decode_c16/`, `decode_c256/`, `prefill_32k/`), including `get_kpi_metrics.json`, `get_overview.json`, `get_roofline_model.json`, `get_memory_profile.json`, `get_hlo_op_profile_category.json`, `get_top_hlo_ops.json`, `get_hlo_stats.json`, `get_hlo_stats_all.json`, `get_kernel_stats.json`, `get_kernel_utilization.json`, `get_utilization_viewer.json`, `get_llo_analysis.json`, `analyze_async_overlap_xplane.json`, `analyze_async_overlap_events_db.json`, `aggregate_xplane_events_plane_line.json`, `detect_layout_mismatch_copies.json`, `main_module.hlo.txt`, `hot_ops_extracted.json`, and `sql_*.json`.
