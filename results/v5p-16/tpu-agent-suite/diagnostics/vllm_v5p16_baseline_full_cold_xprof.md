# XProf Diagnostic Analysis: DeepSeek-V4.1-Flash-1214 on TPU v5p-16 (`vllm_v5p16_baseline_full_cold`)

- **XProf Version:** `xprof 2.24.4` (`python3 -m xprof.cli.xprof_cli`)
- **Session Run ID:** `<session-run-id>`
- **Raw Tool Outputs Directory:** `<xprof-artifacts>/`
- **Traces Analyzed (offline captures, `captured=false`):**
  - `decode_c16`: `<raw-traces>/vllm_v5p16_baseline_full_cold/decode_c16` (4 rank files, 2.13 GB total; `isl=512, osl=192, c=16`; read duration: 234s)
  - `decode_c256`: `<raw-traces>/vllm_v5p16_baseline_full_cold/decode_c256` (4 rank files, 2.24 GB total; `isl=512, osl=192, c=256`; read duration: 236s)
  - `prefill_32k`: `<raw-traces>/vllm_v5p16_baseline_full_cold/prefill_32k` (4 rank files, 2.64 GB total; `isl=32768, osl=16, c=8`; read duration: 286s)
- **Workload Configuration (from request & `capture_manifest.json`):** `DeepSeek-V4.1-Flash-1214` on 16-chip TPU v5p (`2x2x4`, `DP=16/EP=16`, `compile_sizes=[64]`, `max_num_batched_tokens=64`, `sc_mode=tier4`, pure-XLA TPU v5p indexer enabled; verified accuracy `gsm8k=0.915`, Needle 32K–120K `4/4`).
- **Roofline Reference:** `results/v5p-16/tpu-agent-suite/roofline/deepseek_v41_flash_v5p_roofline.md`

> **Provenance Separation:** Every timing, op count, HBM footprint, bandwidth, and share in Sections 1–5 is **measured** directly from `xprof 2.24.4` CLI tools and DuckDB queries over the materialized Events DB. Roofline ceilings are **modeled** from `deepseek_v41_flash_v5p_roofline.md`. Root-cause attribution and optimization recommendations in Sections 6–7 are **inferred** from the measured evidence.

---

## 1. Executive Headline & Comparison Against TPU v5p Speed-of-Light Roofline

All three phases execute the **exact same compiled static-shape forward module** (`tt_jit_ir_ops_L70C0_rms_norm_to_copy_copy_(10228845792248009593)`, 40 full transformer layers, padded to `64` tokens/chip because `compile_sizes=[64]`, `max_num_batched_tokens=64`).

| Phase | Measured Wall Step (`rank0 TPU:0`) | Measured Main 40L Forward (`rank0 TPU:0`) | Active `XLA Ops` / Step | Duty Cycle (`get_kpi_metrics`) | Inter-Fwd Gap | `barrier-cores` (in-fwd) | Peak HBM (`rank0`) | Modeled v5p SoL (`DP16/EP16`) | Gap vs SoL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode_c16` | **101.52 ms** (p50 101.33) | 92.75 ms (80 steps) | 92.30 ms | 90.9% | 8.77 ms | 0.88 ms | 65.37 GiB | ~5.1 ms active / 9.89 ms static (`b=16`, `k=1`) | **19.9x** vs active / **10.3x** vs static |
| `decode_c256` | **117.35 ms** (p50 115.85) | 107.87 ms (88 steps) | 107.24 ms | 91.5% | 9.48 ms | 1.07 ms | 65.37 GiB | 10.93 ms FP8 KV / 11.01 ms BF16 KV (`b=256`, `k=1`) | **10.7x** vs FP8 KV SoL |
| `prefill_32k` | **118.51 ms** (p50 118.65) | 116.20 ms (121 steps) | 108.65 ms | 91.7% | 2.32 ms | 7.94 ms | 65.59 GiB | 2.16 s (20L) / 4.33 s (40L) @ `mnbt=2048` | **28.1x** vs 20L / **14.0x** vs 40L (`512 chunks x 118.51 ms = 60.68 s`) |

**Reconciliation with benchmark TPOT (~87–125 ms) & 32K TTFT (~55 s):**
- **Decode TPOT (`101.52 ms` at `c=16`, `117.35 ms` at `c=256`):** Matches the reported ~87–125 ms TPOT directly (`execute_model` host avg is `99.64 ms` at `c=16` and `114.92 ms` at `c=256`; max step hits `128.52 ms` at `c=256`).
- **32K TTFT (`~55–60 s`):** With `max_num_batched_tokens=64`, a 32,768-token prompt requires **`32,768 / 64 = 512` serial 40-layer forward passes**. At the measured `118.51 ms/chunk` (`min=104.22 ms` at shorter early KV prefix, `p50=118.65 ms` at KV length ~10K), `512` chunks take **53.4–60.7 s** (`540 tok/s/chip` vs `15,193 tok/s/chip` 20L roofline = **3.55% of 20L SoL**). Crucially, `prefill_32k` runs **all 40 layers** (`4,838 / 121 = 40.0` MoE/CSA2 calls/step) rather than the 20L Causal Encoder alone, AND triggers all 8 pure-XLA indexer sorts on every 64-token chunk.

---

## 2. Trace Coverage & Multi-Rank Imbalance (`rank0`–`rank3`)

### 2.1 Hardware Coverage
- **Captured scope:** Each phase directory holds 4 `.xplane.pb` files (`rank0`–`rank3` on host `tpu-host0`), covering **4 TPU v5p chips (8 TensorCores + 16 SparseCores + 4 host `cpu:0` timelines)** out of the 16-chip (`2x2x4`, 4-host, `DP=16/EP=16`) slice.
- **Uncaptured scope:** **Ranks 4–15 (Hosts 1–3, 12 TPU v5p chips) are NOT present in the traces.** Therefore, per-op rankings describe Host 0's 4 chips only, and collective synchronization wait (`all-gather` at `layer.py:1281` and `barrier-cores`) includes straggler wait caused by the 12 untraced EP ranks.
- **Within each chip:** `TPU:0` and `TPU:1` carry symmetric MegaCore XLA Ops timelines (identical op event counts and active self-time to within <0.01%). SparseCore planes carry offloaded KV-cache and EP TEC ops (`21k–45k` events/core; actual SC op busy time is only `0.98–1.26 ms/step`).

### 2.2 Cross-Rank Comparison (`rank0`–`rank3`, `TPU:0`)

| Phase | Rank | Steps | Main Fwd Avg (p50) | `fused_ep_moe_v2_fp4w` / step | EP `all-gather` / step | **`MoE + all-gather` Sum** | `sort` / step | `barrier-cores` / step | `TPU:0` XLA Op Events |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `decode_c16` | `rank0` | 80 | 92.760 ms (92.594) | 28.562 ms | 15.624 ms | **44.186 ms** | 13.696 ms | 0.878 ms | 1,825,550 |
| `decode_c16` | `rank1` | 80 | 91.969 ms (91.999) | 28.273 ms | 15.903 ms | **44.176 ms** | 13.696 ms | 0.087 ms | 1,825,538 |
| `decode_c16` | `rank2` | 80 | 92.646 ms (92.491) | 28.196 ms | 15.947 ms | **44.142 ms** | 13.696 ms | 0.763 ms | 1,825,550 |
| `decode_c16` | `rank3` | 80 | 92.808 ms (92.633) | 28.199 ms | 15.969 ms | **44.168 ms** | 13.697 ms | 0.926 ms | 1,825,550 |
| `decode_c256` | `rank0` | 88 | 107.875 ms (106.598) | 43.130 ms | 12.986 ms | **56.116 ms** | 13.695 ms | 1.073 ms | 2,006,063 |
| `decode_c256` | `rank1` | 88 | 106.764 ms (105.354) | 42.832 ms | 13.234 ms | **56.066 ms** | 13.695 ms | 0.005 ms | 2,005,067 |
| `decode_c256` | `rank2` | 88 | 108.101 ms (106.768) | 42.747 ms | 13.334 ms | **56.081 ms** | 13.695 ms | 1.333 ms | 2,005,368 |
| `decode_c256` | `rank3` | 88 | 107.735 ms (106.927) | 42.476 ms | 13.276 ms | **55.752 ms** | 13.635 ms | 1.549 ms | 1,994,610 |
| `prefill_32k` | `rank0` | 121 | 116.191 ms (116.394) | 37.997 ms | 15.191 ms | **53.187 ms** | 20.293 ms | 7.942 ms | 2,886,468 |
| `prefill_32k` | `rank1` | 121 | 115.934 ms (116.171) | 37.730 ms | 15.505 ms | **53.235 ms** | 20.280 ms | 7.707 ms | 2,885,963 |
| `prefill_32k` | `rank2` | 121 | 115.569 ms (116.273) | 37.483 ms | 15.561 ms | **53.044 ms** | 20.216 ms | 7.757 ms | 2,872,874 |
| `prefill_32k` | `rank3` | 121 | 115.791 ms (116.460) | 37.455 ms | 15.496 ms | **52.951 ms** | 20.216 ms | 7.977 ms | 2,876,477 |

**Key Measured Cross-Rank Findings:**
1. **Exact `MoE + all-gather` conservation proves EP load-imbalance wait:** Across ranks 0–3, `MoE + all-gather` is invariant to within `0.04 ms` in `decode_c16` (`44.14–44.19 ms`), `0.05 ms` across ranks 0–2 in `decode_c256` (`56.07–56.12 ms`), and `0.28 ms` in `prefill_32k` (`52.95–53.24 ms`). Whenever a rank's MoE kernel finishes faster, it absorbs the exact saved time waiting inside `all-gather` at `layer.py:1281`.
2. **`barrier-cores` at `t=0` of every forward pass reveals host launch skew:** In `decode_c16` and `decode_c256`, `rank1` is the host straggler (`barrier-cores = 0.087 ms` / `0.005 ms`), while `rank0/2/3` wait `0.76–1.55 ms`. In `prefill_32k`, **all 4 Host-0 ranks wait `7.71–7.98 ms` at `t=0`** (min `5.24 ms`, max `9.42 ms`), proving an untraced rank on **Hosts 1–3** is arriving ~7.9 ms late to the step launch barrier (compounded by `c=8` leaving half of the 16 DP ranks without active prompts and `torch._C._distributed_c10d wait` taking `3.67 ms/step`).

---

## 3. Requested KPI Fields & Cost-Model Blind Spots

| Requested Field | `decode_c16` | `decode_c256` | `prefill_32k` | Source Tool | Interpretation / Caveat |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `duty_cycle_percent` | `90.9%` | `91.5%` | `91.7%` | `get_kpi_metrics` | Matches Events DB active `XLA Ops` / wall ratio (`90.89%`, `91.46%`, `91.69%`). |
| `mxu_utilization_percent` | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `get_kpi_metrics` | Hardware perf counters absent (`get_kernel_utilization` returned 0 devices). Do NOT substitute `compute_efficiency_percent` (`0.88%–0.98%`). |
| `roofline_utilization` | `669.94%` | `579.45%` | `547.69%` | `get_kpi_metrics` | **Static cost-model artifact (not physical HBM BW):** see Section 3.1 below. |
| `peak_hbm_gib` | `65.37 GiB` | `65.37 GiB` | `65.59 GiB` | `get_kpi_metrics` | `68.3%–68.5%` of `95.73 GiB` capacity (`62.44 GiB` heap + `2.93 GiB` stack, `30.36 GiB` free, `24.38%` fragmentation on rank0). |
| `tc_idle_ms_average` | `"0.00" ms` | `"0.00" ms` | `"0.00" ms` | `get_overview` | No XLA step markers (`get_step_trace`=`NO_DATA`). True wall idle from Events DB: `9.22 ms` (`c16`), `10.11 ms` (`c256`), `9.86 ms` (`prefill_32k`). |
| `sc_idle_ms_average` | `null` | `null` | `null` | `none` | Not reported by any XProf tool on traces without step markers. SC ops take only `0.98–1.26 ms/step`. |
| `tc_infeed_ms_average` | `"0.00" ms` | `"0.00" ms` | `"0.00" ms` | `get_overview` | No step markers / no XLA infeed; host sync overhead is in inter-module gaps (`7.00–7.45 ms` decode) and `barrier-cores` (`7.94 ms` prefill). |

### 3.1 What XProf's Cost Model Cannot See (Measured Forensic Audit)
1. **Opaque Pallas Custom Calls (`35.19%`–`45.43%` of device self-time):** `get_kpi_metrics` and `get_roofline_model` report `flops_provenance: "mixed"`, `derived_flops_fraction: 0.002`, `has_opaque_custom_calls: true`. XLA assigns **0 FLOPs and 0 bytes** to `fused_ep_moe_v2_fp4w`, `csa2`, `wo_a_projection`, `qb_rope_t64_h16_s8`, `qa_rope_t64`, and `delayed_post_pre_flat_jax`. Consequently, `compute_efficiency_percent` (`0.88%–0.98%`) is strictly a lower bound over non-custom-call XLA ops.
2. **LLO Debug Info Absent (`LLO_DATA_ABSENT`):** `get_llo_analysis` returned `status: "UNAVAILABLE", reason: "LLO_DATA_ABSENT"` on all 3 traces (`required_flags: ["--xla_xprof_register_llo_debug_info=true"]`). All Pallas kernels are therefore analyzed as opaque timing blocks with exact HLO operand/output shapes and roofline bounds, not static VLIW bundle schedules.
3. **Why `roofline_utilization` reads `547.69%`–`669.94%`:** `get_hlo_stats --sort_by=bandwidth` directly isolates the cause: sub-microsecond SparseCore KV-pool `async-update` ops (`csa2_publish_words_scales.call-start.*.update` and `publish_swa_word_pool.call-start.*.update`, plus `conditional.177..185` in `decode_c256`) carry full KV-pool tensor shapes (`s32[33423360,128]` × 2 = **34.23 GB**), causing XLA's static cost model to compute **302,000,000–1,776,000,000 GB/s** on 150 ns bookends (`323–489 TB` phantom bytes in 8–14 s!) and inflate `hbm_bw_gibs` to `7,054–8,625 GiB/s` against `1,287.45 GiB/s` per-core peak.
4. **Why `get_hlo_op_profile --view=category` shows `IDLE: 42.8%–44.8%` while `duty_cycle_percent` is `90.9%–91.7%`:** Inspecting `get_hlo_op_profile --view=grouped` shows `by_program/IDLE` is **`5,920 ms / 64,994 ms = 9.11%`** (matching `device_idle_time_percent: 9.1%`), while the remaining ~34.8% in the `IDLE` category bucket comes from 93 nested SparseCore `async-start/publish_swa_word_pool.call-start.*/IDLE` sub-entries that execute concurrently with TensorCore compute (causing `category_summary` fractions to sum to `130.8%`).

---

## 4. Complete Mutually-Exclusive Step Breakdown (Measured on `rank0 TPU:0` Events DB)

Every millisecond below sums `self_time_ns` over disjoint `category = 'XLA Ops'` buckets on `rank0 TPU:0` (zero double-counting of nested ops or parent modules), reconciled against exact inter-step wall time (`LEAD(start_ns)` over the main 40L forward module).

### 4.1 Per-Step Latency & Wall-Time Share Across All 3 Phases

| Component | `decode_c16` ms/step (% wall) | `decode_c256` ms/step (% wall) | `prefill_32k` ms/chunk (% wall) | `prefill_32k` ×512 chunks | v5p SoL (`DP16 b=256 k=1`) | Measured / SoL (`b=256`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MoE `fused_ep_w4a8` Pallas kernel (`kernel.py:2394`, 40L) | 28.56 (28.13%) | 43.13 (36.75%) | 38.00 (32.06%) | 19.45 s | 6.09 ms (6.83 ms padded) | **7.1x** |
| Pure-XLA Indexer: VPU `sort` / `top_k` (`[64,65536]`, `[8192,1024]`) | 13.99 (13.78%) | 13.99 (11.92%) | 20.58 (17.37%) | 10.54 s | 0.12 ms (total idx) | **116.6x** |
| Pure-XLA Indexer: other XLA ops (`indexer_fp8.py`, `indexer_select.py`) | 0.92 (0.91%) | 0.88 (0.75%) | 2.12 (1.79%) | 1.09 s | (incl. above) | — |
| Dense FP8 Linears (`quantized_matmul/util.py:92`, 130 ops @ 144 GB/s/core) | 12.43 (12.25%) | 12.47 (10.63%) | 12.49 (10.54%) | 6.40 s | 2.51 ms (Attn+Shared) | **5.0x** |
| Collectives: EP sync/metadata `all-gather` (`layer.py:1281`, 3 KiB/shard) | 10.98 (10.81%) | 8.34 (7.11%) | 10.55 (8.90%) | 5.40 s | 1.30 ms (all EP) | **6.4x** |
| Collectives: EP token dispatch `all_gather` (`layer.py:1252`, 10.5 MB/L) | 4.71 (4.64%) | 4.70 (4.01%) | 4.70 (3.97%) | 2.41 s | (incl. above) | — |
| CSA2 / SWA Attention (`csa2.py:1093`, `paged_swa.py`, KV cache) | 4.50 (4.43%) | 7.43 (6.34%) | 3.79 (3.20%) | 1.94 s | 0.17 ms (Attn Core) | **43.7x** |
| mHC / Sinkhorn: Unfused XLA (`mhc.py:77-88`, ~11,048 tiny ops/step) | 5.43 (5.35%) | 5.43 (4.63%) | 5.45 (4.59%) | 2.79 s | 0.17 ms (total mHC) | **31.9x** |
| mHC / Sinkhorn: Pallas `delayed_post_pre_flat_jax` (`mhc.py:501`, 77 ops) | 0.73 (0.72%) | 0.73 (0.62%) | 0.73 (0.62%) | 0.37 s | (incl. above) | — |
| Attn Proj / RoPE Pallas (`wo_a`, `qb_rope`, `qa_rope`, 120 ops) | 2.86 (2.81%) | 2.88 (2.45%) | 2.93 (2.47%) | 1.50 s | (incl. in 1.93 ms Attn) | — |
| MoE Router / Dispatch / Combine Prep (`layer.py`, `host.py`, `router_ops.py`) | 2.90 (2.85%) | 2.89 (2.46%) | 2.89 (2.44%) | 1.48 s | (incl. in 0.58 ms Shared+Perm) | — |
| Data Formatting / Layout Copies (`copy`, `reshape`, `pad`, `broadcast`) | 2.39 (2.36%) | 2.39 (2.04%) | 2.48 (2.09%) | 1.27 s | unmodeled | — |
| Other Main Forward XLA ops | 0.90 (0.89%) | 0.93 (0.79%) | 0.94 (0.79%) | 0.48 s | — | — |
| LM Head & Unquantized GEMM (`utils.py:91`, BF16 @ 1,200 GB/s/core) | 0.64 (0.63%) | 0.66 (0.56%) | 0.64 (0.54%) | 0.33 s | 0.56 ms | **1.2x** |
| Aux Modules (`33x execute_as_strided`, `embedding`, `argmax` sampler) | 0.37 (0.36%) | 0.38 (0.32%) | 0.36 (0.30%) | 0.18 s | 0.00 ms | — |
| **Subtotal: Active `XLA Ops` (`TPU:0`)** | 92.30 (90.92%) | 107.24 (91.39%) | 108.65 (91.68%) | 55.63 s | — | — |
| Within-module `barrier-cores` (`XLA TraceMe` at `t=0`) | 0.88 (0.86%) | 1.07 (0.91%) | 7.94 (6.70%) | 4.07 s | — | — |
| Inter-module Host / Engram Idle Gap (`inter_fwd_gap - aux_modules`) | 7.01 (6.90%) | 7.46 (6.36%) | 1.13 (0.96%) | 0.58 s | — | — |
| Other in-module idle / aux scheduling slack | 1.34 (1.32%) | 1.58 (1.34%) | 0.79 (0.66%) | 0.40 s | — | — |
| **Total Measured Wall-Clock Step Time** | 101.52 (100.00%) | 117.35 (100.00%) | 118.51 (100.00%) | 60.68 s | **10.93 ms** | **10.7x** |

### 4.2 Deep-Dive Into Each Architectural Subsystem

1. **MoE `fused_ep_w4a8` (`fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2`, `kernel.py:2394`):**
   - Exact HLO operand shapes reveal weights `f4e2m1fn[24,5120,5120]{2,1,0}` (W1+W3, padded from `4608 -> 5120`) and `f4e2m1fn[24,2560,5120]{2,1,0}` (W2, padded from `2304 -> 2560`) with **block-512 FP32 scales** (`f32[24,10,5120]`, `f32[24,5,5120]`) and `62.72 MiB` scoped VMEM (`65,766,686 B` of v5p's `63.94 MiB` limit).
   - Streaming all 24 padded FP4 experts per layer is `471.86 MB/layer`, yielding an HBM SoL floor of `170.7 us/layer` (`6.83 ms` for 40L; `6.09–6.16 ms` unpadded). Measured latency is **`714 us/layer` (`c=16`, 28.56 ms)**, **`1,079 us/layer` (`c=256`, 43.13 ms, max `2,295 us`)**, and **`950 us/layer` (`prefill_32k`, 38.00 ms)** — achieving only **15.8%–23.9% of padded HBM bandwidth**.
   - Notice MoE scales +51% from `c=16` (`28.56 ms`, ~6 active local experts/layer) to `c=256` (`43.13 ms`, ~23.6 active local experts/layer), confirming active-expert skipping works, but per-active-expert execution inside the `c128_nb2` Pallas kernel is **~6x–7x slower than HBM speed-of-light** (inferred: software FP4->BF16 VPU unpacking on v5p's 14 TFLOP/s VPU + `c128` tile overhead + 11.1% K/N padding).

2. **Pure-XLA Indexer + VPU `top_k` (`sort.571..625`, `top_k.9`, `indexer_fp8.py`, `indexer_select.py`):**
   - In `decode_c16` and `decode_c256` (5 decoder indexers L20/24/28/32/36 active): **`5x sort(f32[64,65536])` @ `1,893 us` each = `9.46 ms`** + **`5x sort(f32[8192,1024])` @ `816 us` each = `4.08 ms`** + **`top_k.9(f32[64,16384])` @ `290 us`** + small sorts + other indexer XLA = **`14.87–14.91 ms/step`** — completely invariant to batch (`c=16` vs `c=256`) and context (`512` tokens) because `compile_sizes=[64]` statically sorts all `64 × 65,536` elements.
   - In `prefill_32k`, all **8** indexers (3 encoder L2/8/14 + 5 decoder L20/24/28/32/36) execute the slow branch: **`8x sort(f32[64,65536])` = `15.15 ms`** + **`5x sort(f32[8192,1024])` = `4.08 ms`** + **`3x sort(f32[8192,512])` = `0.89 ms`** + `top_k.9` (`0.29 ms`) + `2.12 ms` other indexer XLA = **`22.71 ms/chunk` (`11.63 s` across 512 chunks vs `11.14 ms` roofline -> 1,044x above SoL)**.
   - XProf `get_roofline_model` measures **`0.64%–0.96%` HBM roofline efficiency** on every `sort(f32[64,65536])`, confirming pure VPU compute saturation.

3. **Dense FP8 Linears (`quantized_matmul/util.py:92`) — Critical v5p Emulation Bottleneck:**
   - All 130 `quantized_matmul` ops (`40x _project_out` `wo_b` `5.56 ms` + `40x shared gate_up` + `40x shared down` + `2x fusion.145/147` `[64,6144]x[6144,25600]` `1.02 ms` + `8x` misc) total **`12.43–12.49 ms/step`** identically across all 3 phases.
   - Inspecting `fused_computation.774` (`fusion.145`), `fused_computation.1493` (`fusion.534.sub_x_ref`), `fused_computation.1653`, and `fused_computation.1980` proves XLA emits **direct `f8e4m3fn × f8e4m3fn -> f32` HLO `convolution`** after `bitcast_fusion` re-tiling `T(32,128)(4,1) -> T(8,128)(4,1)`. Because TPU v5p has **no native `f8e4m3fn` MXU path**, every single one of these 130 fusions collapses to **`141.6–147.5 GB/s/core` (`10.5%` of core HBM peak)**.
   - **Direct in-trace proof of the fix:** In the exact same trace, BF16 LM Head (`fusion`, `mm/mm`) achieves **`1,199.8 GB/s/core` (~87% of peak HBM BW)**, and Pallas FP8 kernels dequantizing in VMEM achieve **`1,403 GB/s/chip`** (`qb_rope_t64_h16_s8`: `41.94 MB` in `29.9 us`) and **`1,039 GB/s/chip`** (`wo_a_projection`: `33.55 MB` in `32.3 us`) — **4.65x faster than XLA's `util.py:92` on the exact same `41.94 MB` FP8 weight size (`_project_out` `wo_b` takes `139.2 us` vs `29.9 us`!)**.

4. **EP Collectives (`fused_moe/v2/layer.py:1252` & `:1281`) — Two Distinct Causes:**
   - **`layer.py:1252` (`40x all_gather.191.refs_11_`, `bf16[1024,40,128]`, `10.49 MB/layer`):** Rock-steady **`117.7 us/layer` = `4.70–4.71 ms/step`** across all 3 phases (`~83.5 GB/s` effective ICI BW on v5p `2x2x4` non-wraparound mesh, `0%` async overlap per `analyze_async_overlap`). Inflated **64x at `c=16`** and **4x at `c=256`** by `compile_sizes=[64]` padding (`16 × 64 = 1,024` tokens all-gathered).
   - **`layer.py:1281` (`40x all-gather.*`, `s32[16,1,768]`, ONLY `3,072 B/shard` = `48 KiB` total!):** Takes **`10.92 ms` (`c=16`, avg `272.9 us`)**, **`8.28 ms` (`c=256`, avg `207.2 us`)**, and **`10.49 ms` (`prefill_32k`, avg `262.4 us`)** despite a measured **minimum wire latency of `19.6 us`** (`0.78 ms` over 40L). Over **91%–93% of this time (`7.5–10.1 ms/step`) is pure 16-chip EP straggler synchronization wait** behind `fused_ep_moe_v2_fp4w`.

5. **mHC / Sinkhorn (`common/mhc.py`):**
   - **`6.16–6.20 ms/step`** (`5.43–5.45 ms` in **`~11,048` unfused XLA ops/step**: `1,840` `div` at `mhc.py:87`, `1,760` `div` at `mhc.py:84`, `3,040` `reduce_sum` at `mhc.py:85`, `3,040` `reduce_sum` at `mhc.py:88`, `480` `reduce_max` at `mhc.py:80`, `240` `mul` at `mhc.py:77`; plus `0.73 ms` in `77x delayed_post_pre_flat_jax` Pallas mix at `mhc.py:501`). That is **36x above the `0.17 ms` roofline**.

6. **CSA2 / SWA Attention (`csa2.py:1093`, `paged_swa.py`, `cache.py`):**
   - `40x csa2` Pallas kernel takes **`3.59 ms` (`c=16`)**, **`6.52 ms` (`c=256`, +1.82x scaling with 16 active seqs/chip)**, and **`2.86 ms` (`prefill_32k`)**; adding `paged_swa` + SparseCore KV publish/gather brings total CSA2/SWA to **`4.50 ms` (`c=16`)**, **`7.44 ms` (`c=256`)**, and **`3.79 ms` (`prefill_32k`)**.
   - SparseCore offload (`sc_mode=tier4`) works as intended: `analyze_async_overlap` confirms `98.8%` overlap ratio on async `copy`/`call`/`slice` ops, and `csa2_banked_word_scale_gather` / `publish_swa_word_pool` consume `<0.15 ms/step` on TensorCore.

7. **Host vs Device Split & Auxiliary Modules:**
   - **Decode (`c=16` / `c=256`):** Inter-forward gap is **`8.77 ms` / `9.48 ms`**: `0.52–0.53 ms` BF16 LM Head (`1,200 GB/s/core`), **`1.11–1.33 ms` across `33` separate `execute_as_strided` XLA module launches/step**, `0.01–0.03 ms` on-device `argmax` sampler (NOT a bottleneck), and **`7.00–7.45 ms` pure TPU idle** while `VLLM::Worker_DP` executes synchronous D2H token copy + CPU Host Engram (`host_engram.py:134 _async_source_tokens_cpu` -> `tpu_runner_async_output.py:217 wait_for_copy`).
   - **Prefill (`prefill_32k`):** Because prompt token IDs are known ahead of time, Host Engram prefetches asynchronously (`inter_fwd_gap` drops to **`2.32 ms`**: `1.18 ms` aux modules + **`1.13 ms` pure host gap**), but **`barrier-cores` jumps 9x to `7.94 ms/chunk`** (`6.70%` wall) waiting for untraced hosts.

---

## 5. Top-35 HLO Ops & All Custom-Call Provenance, Fusion & Call Shapes

### 5.1 Complete Pallas Custom-Call Inventory (Shared Compiled Module `10228845792248009593`)

| Custom-Call Family | Ops/Step | `c16` ms/step (`avg us`) | `c256` ms/step (`avg us`) | `prefill_32k` ms/step (`avg us`) | In-Pod Source Frame (`source`) | Fusion / Fused With | Verbatim HLO `call_shapes` (`operands -> outputs`) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2` | 40 | 28.562 (714.1) | 43.130 (1079.2) | 37.997 (950.3) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394` | `null` / `[]` | `in`: s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24]{0}, s32[24]{0}, s32[24]{0}, s32[8,16]{1,0}, s32[1,1]{1,0}, s32[6912]{0}, bf16[1024,40,128]{2,1,0}, f4e2m1fn[24,5120,5120]{2,1,0}, f4e2m1fn[24,2560,5120]{2,1,0}, f32[24,10,5120]{2,1,0}, f32[24,5,5120]{2,1,0} -> `out`: bf16[768,40,128]{2,1,0:T(8,128)(2,1)}, f32[776,128]{1,0:T(8,128)}, bf16[6656,40,128]{2,1,0:T(8,128)(2,1)}, f32[102,128]{1,0:T(8,128)} |
| `csa2` | 40 | 3.592 (89.8) | 6.521 (163.2) | 2.861 (71.6) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093` | `null` / `[]` | `in`: s32[65]{0}, s32[64]{0}, s32[64]{0}, s32[6,64]{1,0}, s32[128]{0}, bf16[64,64,512]{2,1,0}, s32[64,512,128]{2,1,0}, f32[64,1,512]{2,1,0}, s32[261120,128,128]{2,1,0}, s32[261120,128,128]{2,1,0}, f32[64,1]{1,0}, f32[64,2,128]{2,1,0} -> `out`: bf16[64,64,512]{2,1,0:T(8,128)(2,1)} |
| `wo_a_projection` | 40 | 1.290 (32.3) | 1.289 (32.3) | 1.290 (32.3) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/o_projection.py:444` | `null` / `[]` | `in`: bf16[64,64,512]{2,1,0}, f8e4m3fn[4096,8192]{1,0}, f32[1,8192]{1,0} -> `out`: bf16[64,8192]{1,0:T(8,128)(2,1)} |
| `qb_rope_t64_h16_s8` | 40 | 1.196 (29.9) | 1.219 (30.5) | 1.267 (31.7) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `null` / `[]` | `in`: bf16[64,1280]{1,0}, f8e4m3fn[1280,32768]{1,0}, f32[32768]{0}, f32[64,64]{1,0} -> `out`: bf16[64,64,512]{2,1,0:T(8,128)(2,1)} |
| `delayed_post_pre_flat_jax` | 77 | 0.732 (9.5) | 0.731 (9.5) | 0.732 (9.5) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:501` | `null` / `[]` | `in`: bf16[64,5120]{1,0}, bf16[64,20480]{1,0}, f32[64,4]{1,0}, f32[64,16]{1,0}, bf16[20480,128]{1,0}, f32[64,4]{1,0} -> `out`: bf16[64,20480]{1,0:T(8,128)(2,1)}, f32[64,24]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)}, bf16[64,5120]{1,0:T(8,128)(2,1)} |
| `qa_rope_t64` | 40 | 0.369 (9.2) | 0.369 (9.2) | 0.369 (9.2) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `null` / `[]` | `in`: bf16[64,5120]{1,0}, f8e4m3fn[5120,1792]{1,0}, f32[1792]{0}, bf16[1280]{0}, bf16[512]{0}, f32[64,64]{1,0} -> `out`: bf16[64,1280]{1,0:T(8,128)(2,1)}, bf16[64,512]{1,0:T(8,128)(2,1)} |
| `shard_map` | 40 | 0.115 (2.9) | 0.115 (2.9) | 0.115 (2.9) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/kernels/fused_moe/v2/router_ops.py:103` | `null` / `[]` | `in`: f32[64,384]{1,0}, f32[64,384]{1,0} -> `out`: f32[64,6]{1,0:T(8,128)}, s32[64,6]{1,0:T(8,128)} |
| `rope_quant` | 8 | 0.033 (4.1) | 0.033 (4.1) | 0.033 (4.1) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `null` / `[]` | `in`: s32[64]{0}, bf16[64,32,128]{2,1,0}, f32[131072,64]{1,0} -> `out`: f8e4m3fn[64,32,128]{2,1,0:T(8,128)(4,1)}, f32[64,32]{1,0:T(8,128)} |
| `compress_rope_ratio2_t64_c256` | 3 | 0.029 (9.5) | 0.033 (11.2) | 0.029 (9.7) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `null` / `[]` | `in`: s32[128]{0}, s32[2]{0}, s32[128]{0}, s32[2]{0}, bf16[64,5120]{1,0}, bf16[5120,1024]{1,0}, bf16[512]{0}, s32[64,1]{1,0}, s32[64,1]{1,0}, f32[64,64]{1,0}, s32[33423360,128]{1,0}, s32[33423360,128]{1,0} -> `out`: bf16[64,512]{1,0:T(8,128)(2,1)}, s32[64,128]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} |
| `gather_page_ids` | 8 | 0.027 (3.4) | 0.027 (3.4) | 0.028 (3.5) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/kernels/deepseek_v4/core_attention/sparse_mla.py:115` | `null` / `[]` | `in`: s32[64,512]{1,0}, s32[64,512]{1,0} -> `out`: s32[64,512]{1,0:T(8,128)} |
| `tpu_custom_call` | 3 | 0.023 (7.6) | 0.023 (7.7) | 0.023 (7.7) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/kernels/deepseek_v4/mhc/post_kernel.py:103` | `null` / `[]` | `in`: bf16[64,5120]{1,0}, bf16[64,20480]{1,0}, f32[64,4]{1,0}, f32[64,16]{1,0} -> `out`: bf16[64,20480]{1,0:T(8,128)(2,1)} |
| `delayed_pre_flat_jax` | 2 | 0.011 (5.4) | 0.011 (5.4) | 0.011 (5.4) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:254` | `null` / `[]` | `in`: bf16[64,20480]{1,0}, bf16[20480,128]{1,0}, f32[64,4]{1,0} -> `out`: f32[64,24]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)}, bf16[64,5120]{1,0:T(8,128)(2,1)} |
| `write_packed_fp8_pages` | 4 | 0.010 (2.5) | 0.036 (9.1) | 0.037 (9.3) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/cache.py:383` | `null` / `[]` | `in`: s32[65]{0}, s32[64]{0}, s32[33,128]{1,0}, s32[33423360,128]{1,0}, s32[33423360,128]{1,0} -> `out`: s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} |
| `rope` | 4 | 0.007 (1.9) | 0.007 (1.9) | 0.007 (1.9) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `null` / `[]` | `in`: s32[64]{0}, bf16[64,128]{1,0}, f32[131072,64]{1,0} -> `out`: bf16[64,128]{1,0:T(8,128)(2,1)} |
| `compress_rope_ratio1_t64_c256` | 1 | 0.004 (4.4) | 0.004 (4.4) | 0.004 (4.4) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `null` / `[]` | `in`: bf16[64,5120]{1,0}, bf16[5120,512]{1,0}, bf16[512]{0}, s32[64,1]{1,0}, s32[64,1]{1,0}, f32[64,64]{1,0} -> `out`: bf16[64,512]{1,0:T(8,128)(2,1)}, s32[64,128]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)} |
| `extract_packed_suffix` | 2 | 0.002 (1.2) | 0.002 (1.2) | 0.002 (1.2) | `/dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/packed_suffix.py:34` | `null` / `[]` | `in`: s32[1,3072]{1,0} -> `out`: s32[1,3072]{1,0:T(1,128)} |

### 5.2 Representative Top Dense FP8 Fusions & EP Collectives (Provenance & Fusion Context)

| Trace Name | HLO Op | `source` | Per-Call (`us`) | Measured Core HBM BW | `fusion` | `fused_with` |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `fusion` (LM Head) | `convolution fusion` | `vllm/model_executor/layers/utils.py:91` | 514.6 | **1,199.8 GB/s** | `fused_computation.2` | `dot/convolution` (BF16 `[8,5120]x[129280,5120]`) |
| `fusion.145` / `.147` (2L) | `convolution fusion` | `quantized_matmul/util.py:92:10` | 508.3 | **147.5 GB/s** | `fused_computation.774` / `.777` | `broadcast, convert, convolution, fusion, multiply` (`f8e4m3fn[64,6144]x[6144,25600]`) |
| `fusion.534.sub_x_ref` (40L `_project_out`) | `convolution fusion` | `quantized_matmul/util.py:92:10` | 141.9 | **141.6 GB/s** | `fused_computation.1493` | `broadcast, convert, convolution, fusion, multiply` (`f8e4m3fn[64,8192]x[8192,5120]`) |
| `fusion.677.sub_x_ref` (40L shared down) | `convolution fusion` | `quantized_matmul/util.py:92:10` | ~40.0 | ~144 GB/s | `fused_computation.1980` | `add, bitcast, broadcast, convert, convolution, copy, fusion, multiply, reduce-precision, select` (`f8e4m3fn[64,2304]x[2304,5120]` + MoE residual epilogue) |
| `all-gather.2` / `.15` (40L) | `all-gather` | `fused_moe/v2/layer.py:1281` | 207–273 (min 19.6) | sync-bound | `null` | `[]` (`s32[16,1,768]`, 3,072 B/shard) |
| `all_gather.191.refs_11_` (40L) | `all-gather` | `fused_moe/v2/layer.py:1252` | 117.7 | 83.5 GB/s ICI | `null` | `[]` (`bf16[1024,40,128]`, 655,360 B/shard) |

### 5.3 Top-35 HLO Ops Per Trace (`get_hlo_stats`, Combined 4-Rank View)

#### `decode_c16` Top 35 Ops (`total_self_time_ms_all_records = 59074.01 ms`, `top_level_records = 22,697`)

| Rank | Trace Name | HLO Op | `source` | Self Time % | Per-Call (`us`) | Occurrences (8 cores) | Fusion / Fused With |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `sort.593` | `sort` | `empty in trace` | 1.87% | 1894.3 | 640 | `null` / `[]` |
| 2 | `sort.602` | `sort` | `empty in trace` | 1.86% | 1892.9 | 640 | `null` / `[]` |
| 3 | `sort.617` | `sort` | `empty in trace` | 1.86% | 1892.9 | 640 | `null` / `[]` |
| 4 | `sort.625` | `sort` | `empty in trace` | 1.86% | 1892.7 | 640 | `null` / `[]` |
| 5 | `sort.613` | `sort` | `empty in trace` | 1.86% | 1892.3 | 640 | `null` / `[]` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.41` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.09% | 1110.3 | 640 | `null` / `[]` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.62` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.04% | 1057.7 | 640 | `null` / `[]` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.54` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.93% | 949.1 | 640 | `null` / `[]` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.56` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.92% | 931.5 | 640 | `null` / `[]` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.57` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.87% | 883.9 | 640 | `null` / `[]` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.46` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.87% | 881.4 | 640 | `null` / `[]` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.43` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.81% | 825.4 | 640 | `null` / `[]` |
| 13 | `sort.623` | `sort` | `empty in trace` | 0.80% | 816.2 | 640 | `null` / `[]` |
| 14 | `sort.611` | `sort` | `empty in trace` | 0.80% | 816.2 | 640 | `null` / `[]` |
| 15 | `sort.601` | `sort` | `empty in trace` | 0.80% | 816.1 | 640 | `null` / `[]` |
| 16 | `sort.616` | `sort` | `empty in trace` | 0.80% | 816.1 | 640 | `null` / `[]` |
| 17 | `sort.592` | `sort` | `empty in trace` | 0.80% | 815.4 | 640 | `null` / `[]` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.53` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.80% | 815.2 | 640 | `null` / `[]` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.67` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.78% | 788.4 | 640 | `null` / `[]` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.50` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.78% | 788.2 | 640 | `null` / `[]` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.66` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.75% | 765.7 | 640 | `null` / `[]` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.47` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.74% | 753.1 | 640 | `null` / `[]` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.52` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.72% | 735.3 | 640 | `null` / `[]` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.59` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.72% | 731.3 | 640 | `null` / `[]` |
| 25 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.74` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.72% | 728.5 | 640 | `null` / `[]` |
| 26 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.40` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.72% | 728.3 | 640 | `null` / `[]` |
| 27 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.48` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.71% | 723.9 | 640 | `null` / `[]` |
| 28 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.44` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.71% | 723.8 | 640 | `null` / `[]` |
| 29 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.55` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.69% | 703.2 | 640 | `null` / `[]` |
| 30 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.71` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.67% | 678.6 | 640 | `null` / `[]` |
| 31 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.42` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.66% | 672.4 | 640 | `null` / `[]` |
| 32 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.60` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.64% | 652.1 | 640 | `null` / `[]` |
| 33 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.65` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.64% | 645.7 | 640 | `null` / `[]` |
| 34 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.63` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.63% | 639.3 | 640 | `null` / `[]` |
| 35 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.73` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.62% | 632.5 | 640 | `null` / `[]` |

#### `decode_c256` Top 35 Ops (`total_self_time_ms_all_records = 75376.59 ms`, `top_level_records = 22,705`)

| Rank | Trace Name | HLO Op | `source` | Self Time % | Per-Call (`us`) | Occurrences (8 cores) | Fusion / Fused With |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `sort.617` | `sort` | `empty in trace` | 1.62% | 1892.7 | 704 | `null` / `[]` |
| 2 | `sort.625` | `sort` | `empty in trace` | 1.62% | 1892.6 | 704 | `null` / `[]` |
| 3 | `sort.613` | `sort` | `empty in trace` | 1.62% | 1892.4 | 704 | `null` / `[]` |
| 4 | `sort.593` | `sort` | `empty in trace` | 1.61% | 1894.2 | 702 | `null` / `[]` |
| 5 | `sort.602` | `sort` | `empty in trace` | 1.61% | 1892.9 | 702 | `null` / `[]` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.41` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.57% | 1854.9 | 696 | `null` / `[]` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.55` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.21% | 1424.3 | 702 | `null` / `[]` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.59` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.21% | 1422.8 | 702 | `null` / `[]` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.45` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.18% | 1381.8 | 702 | `null` / `[]` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.47` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.17% | 1376.8 | 702 | `null` / `[]` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.67` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.15% | 1352.1 | 704 | `null` / `[]` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.44` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.15% | 1361.5 | 698 | `null` / `[]` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.43` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.12% | 1317.1 | 698 | `null` / `[]` |
| 14 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.63` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.08% | 1262.2 | 702 | `null` / `[]` |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.75` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.07% | 1250.9 | 704 | `null` / `[]` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.68` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.01% | 1179.4 | 704 | `null` / `[]` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.65` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.99% | 1160.9 | 704 | `null` / `[]` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.71` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.97% | 1135.8 | 704 | `null` / `[]` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.46` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.95% | 1114.3 | 702 | `null` / `[]` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.49` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.94% | 1102.5 | 702 | `null` / `[]` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.56` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.94% | 1101.4 | 702 | `null` / `[]` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.57` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.92% | 1082.4 | 702 | `null` / `[]` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.40` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.92% | 1089.8 | 696 | `null` / `[]` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.50` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.92% | 1075.1 | 702 | `null` / `[]` |
| 25 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.69` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.91% | 1068.8 | 704 | `null` / `[]` |
| 26 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.48` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.91% | 1063.4 | 702 | `null` / `[]` |
| 27 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.77` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.85% | 997.7 | 704 | `null` / `[]` |
| 28 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.64` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.84% | 982.4 | 704 | `null` / `[]` |
| 29 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.73` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.84% | 978.9 | 704 | `null` / `[]` |
| 30 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.62` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.83% | 974.9 | 702 | `null` / `[]` |
| 31 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.60` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.83% | 970.3 | 702 | `null` / `[]` |
| 32 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.61` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.82% | 960.1 | 702 | `null` / `[]` |
| 33 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.52` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.81% | 951.3 | 702 | `null` / `[]` |
| 34 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.53` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.81% | 950.9 | 702 | `null` / `[]` |
| 35 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.79` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.76% | 893.7 | 704 | `null` / `[]` |

#### `prefill_32k` Top 35 Ops (`total_self_time_ms_all_records = 104883.69 ms`, `top_level_records = 22,778`)

| Rank | Trace Name | HLO Op | `source` | Self Time % | Per-Call (`us`) | Occurrences (8 cores) | Fusion / Fused With |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.41` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.65% | 1973.3 | 960 | `null` / `[]` |
| 2 | `sort.617` | `sort` | `empty in trace` | 1.60% | 1892.9 | 968 | `null` / `[]` |
| 3 | `sort.625` | `sort` | `empty in trace` | 1.60% | 1892.9 | 968 | `null` / `[]` |
| 4 | `sort.602` | `sort` | `empty in trace` | 1.60% | 1892.8 | 968 | `null` / `[]` |
| 5 | `sort.613` | `sort` | `empty in trace` | 1.60% | 1892.4 | 968 | `null` / `[]` |
| 6 | `sort.580` | `sort` | `empty in trace` | 1.60% | 1894.5 | 964 | `null` / `[]` |
| 7 | `sort.593` | `sort` | `empty in trace` | 1.59% | 1894.2 | 964 | `null` / `[]` |
| 8 | `sort.589` | `sort` | `empty in trace` | 1.59% | 1893.5 | 964 | `null` / `[]` |
| 9 | `sort.571` | `sort` | `empty in trace` | 1.59% | 1894.5 | 962 | `null` / `[]` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.45` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.41% | 1669.2 | 964 | `null` / `[]` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.55` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.26% | 1494.0 | 964 | `null` / `[]` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.59` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.15% | 1364.2 | 964 | `null` / `[]` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.63` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.11% | 1309.4 | 968 | `null` / `[]` |
| 14 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.44` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.09% | 1293.2 | 964 | `null` / `[]` |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.43` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.03% | 1219.1 | 964 | `null` / `[]` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.48` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.02% | 1209.7 | 964 | `null` / `[]` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.40` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.95% | 1131.7 | 960 | `null` / `[]` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.47` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.95% | 1125.7 | 964 | `null` / `[]` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.49` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.90% | 1064.7 | 964 | `null` / `[]` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.46` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.88% | 1047.0 | 964 | `null` / `[]` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.65` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.86% | 1019.4 | 968 | `null` / `[]` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.61` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.81% | 959.3 | 968 | `null` / `[]` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.51` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.79% | 941.3 | 964 | `null` / `[]` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.64` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.78% | 916.6 | 968 | `null` / `[]` |
| 25 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.68` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.77% | 909.1 | 968 | `null` / `[]` |
| 26 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.75` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.74% | 879.9 | 968 | `null` / `[]` |
| 27 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.57` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.74% | 875.4 | 964 | `null` / `[]` |
| 28 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.56` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.72% | 860.2 | 964 | `null` / `[]` |
| 29 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.72` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.72% | 848.9 | 968 | `null` / `[]` |
| 30 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.69` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.71% | 841.6 | 968 | `null` / `[]` |
| 31 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.42` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.69% | 824.5 | 964 | `null` / `[]` |
| 32 | `sort.623` | `sort` | `empty in trace` | 0.69% | 816.3 | 968 | `null` / `[]` |
| 33 | `sort.601` | `sort` | `empty in trace` | 0.69% | 816.3 | 968 | `null` / `[]` |
| 34 | `sort.611` | `sort` | `empty in trace` | 0.69% | 816.1 | 968 | `null` / `[]` |
| 35 | `sort.616` | `sort` | `empty in trace` | 0.69% | 816.0 | 968 | `null` / `[]` |

---

## 6. Ranked Optimization Levers (Inferred Root Causes & Quantified Headroom)

> **Macro Prefill Multiplier (`prefill_32k` 55–60 s TTFT):** Before per-kernel tuning, note that `max_num_batched_tokens=64` (`compile_sizes=[64]`) + full **40-layer** prefill forces **512 serial 64-token 40L passes** per 32K prompt, repeating every weight read (`38.0 ms` MoE + `12.5 ms` dense FP8), every VPU sort (`22.7 ms`), every collective (`15.2 ms`), and every `barrier-cores` (`7.9 ms`) **32x more times** than at `mnbt=2048` and **2x more layers** than the 20L Causal Encoder architecture (`40L -> 20L` also eliminates all 5 decoder indexers `L20/24/28/32/36`, saving `13.5 ms/chunk` immediately). Raising `max_num_batched_tokens` to `512–2048` + enabling 20L Causal Encoder prefill is the single largest end-to-end 32K TTFT multiplier alongside the ranked step-share levers below.

### 6.1 Ranked Levers — `decode_c16` (Wall Step = `101.52 ms`)

| Rank | Kind | Share of Step Wall | % of Roofline | Target Op / Trace Name | Summary | Next Step |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | `kernel-block` | **28.13%** | 23.9% | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.41` | 40-layer Pallas FP4 MoE kernel (fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2) takes 28.56 ms/step (714 us/layer avg), 4.7x slower than the 6.09 ms unpadded HBM SoL floor (11.1% K/N padding to 2560/5120 + VPU FP4 unpack/tiling overhead). Offline trace without server object; in-pod path /dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394 not introspected on-host. | Profile LLO (--xla_xprof_register_llo_debug_info=true) and optimize FP4->BF16 VPU unpack/pipelining, eliminate 2304->2560 padding, and for prefill_32k raise max_num_batched_tokens from 64 to 512-2048 + enable 20L Causal Encoder prefill. |
| 2 | `kernel-block` | **14.69%** | 0.64% | `sort.593` | Pure-XLA Indexer + VPU top_k sort takes 14.91 ms/step (13.99 ms sort/top_k + 0.92 ms other): 5x full XLA sort on f32[64,65536] (1,893 us each at 0.64% HBM util) + 5x f32[8192,1024] (816 us each), amplified by compile_sizes=[64] static padding. | Replace full XLA bitonic sort over static 65,536-entry buffers with a v5p-compatible streaming/block-top-k or SparseCore top-k kernel, add smaller decode compile buckets (e.g. [4, 16, 64]), and bound sort length to actual seq_len. |
| 3 | `kernel-block` | **12.25%** | 10.5% | `fusion.534.sub_x_ref` | 130 dense FP8 quantized_matmul/util.py:92 XLA f8e4m3fn x f8e4m3fn convolution fusions take 12.43 ms/step (40x _project_out wo_b 5.56 ms + 90x _quantized_matmul_jax 6.55 ms + 0.36 ms quant), running at only 141-148 GB/s/core (10.5% of peak HBM BW) because TPU v5p lacks native FP8 MXU instructions (vs 1,200 GB/s/core BF16 LM Head and 1,403 GB/s/chip Pallas qb_rope). | Replace emulated XLA f8e4m3fn dot_general in quantized_matmul/util.py:92 with W8A16 Pallas FP8 matmul (dequant-in-VMEM -> BF16 MXU, matching qb_rope's 1,403 GB/s) or native INT8 W8A8 (918 TOP/s) to reclaim ~9-10 ms/step. |
| 4 | `load-imbalance` | **10.75%** | N/A | — | 40x synchronous EP metadata/sync all-gather ops at fused_moe/v2/layer.py:1281 (s32[16,1,768], 3 KiB/shard) take 10.91 ms/step (avg 272.9 us vs 19.6 us min wire time -> ~10.13 ms pure 16-chip EP straggler sync wait; verified cross-rank moe+ag invariance across ranks 0-3). | Reduce MoE kernel per-layer variance across EP ranks (optimize slow tail experts / dynamic capacity balance) and overlap or coalesce post-MoE EP synchronization. |
| 5 | `host-critical-path` | **6.90%** | N/A | — | Inter-module TPU idle gap of 7.01 ms/step (plus 0.37 ms across 33x execute_as_strided host-glue launches) caused by synchronous D2H token copy + CPU Host Engram lookup (host_engram.py:134 _async_source_tokens_cpu -> wait_for_copy) between decode steps. | Pipeline/overlap CPU Engram lookup with layer-0 execution (layer-0 has no Engram; first Engram is layer-1), fuse/eliminate the 33x per-step execute_as_strided launches, and keep sampling async. |
| 6 | `kernel-block` | **6.07%** | N/A | `delayed_post_pre_flat_jax.104` | mHC/Sinkhorn takes 6.16 ms/step (5.43 ms across ~11,048 unfused XLA div/reduce ops in mhc.py:84/87/85/88/80 + 0.73 ms in 77x delayed_post_pre_flat_jax Pallas calls), 36x above the 0.17 ms roofline. Offline trace without server object; in-pod path /dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:501. | Fuse the 20-iteration Sinkhorn loop (mhc.py:77-88) into a single Pallas VMEM kernel (eliminating ~11,000 tiny HLO ops/step to save ~5.0+ ms/step). |
| 7 | `exposed-collective` | **4.64%** | 83.5% | — | 40x synchronous EP token-dispatch all_gather ops at fused_moe/v2/layer.py:1252 (bf16[1024,40,128], 10.49 MB/layer, 0% async overlap) take 4.71 ms/step (rock-steady 117.7 us/layer at ~83.5 GB/s ICI BW), inflated by compile_sizes=[64] padding (64x at c16, 4x at c256). | Add smaller decode compile buckets ([4, 16, 64]) to shrink padded EP dispatch payload, use FP8 dispatch all-gather (halves ICI bytes), and overlap dispatch with shared-expert compute. |
| 8 | `kernel-block` | **4.43%** | N/A | `csa2.55.x_ref` | CSA2/SWA Attention takes 4.50 ms/step (3.59 ms in 40x csa2 Pallas kernel + remaining paged_swa/KV ops). Offline trace without server object; in-pod path /dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093. | Tune CSA2 Pallas tiling/KV-read layout for decode concurrency (scales from 3.59 ms at c16 to 6.52 ms at c256) and inspect with LLO debug info enabled. |

### 6.2 Ranked Levers — `decode_c256` (Wall Step = `117.35 ms`)

| Rank | Kind | Share of Step Wall | % of Roofline | Target Op / Trace Name | Summary | Next Step |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | `kernel-block` | **36.75%** | 15.8% | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.41` | 40-layer Pallas FP4 MoE kernel (fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2) takes 43.13 ms/step (1078 us/layer avg), 7.1x slower than the 6.09 ms unpadded HBM SoL floor (11.1% K/N padding to 2560/5120 + VPU FP4 unpack/tiling overhead). Offline trace without server object; in-pod path /dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394 not introspected on-host. | Profile LLO (--xla_xprof_register_llo_debug_info=true) and optimize FP4->BF16 VPU unpack/pipelining, eliminate 2304->2560 padding, and for prefill_32k raise max_num_batched_tokens from 64 to 512-2048 + enable 20L Causal Encoder prefill. |
| 2 | `kernel-block` | **12.67%** | 0.64% | `sort.593` | Pure-XLA Indexer + VPU top_k sort takes 14.87 ms/step (13.99 ms sort/top_k + 0.88 ms other): 5x full XLA sort on f32[64,65536] (1,893 us each at 0.64% HBM util) + 5x f32[8192,1024] (816 us each), amplified by compile_sizes=[64] static padding. | Replace full XLA bitonic sort over static 65,536-entry buffers with a v5p-compatible streaming/block-top-k or SparseCore top-k kernel, add smaller decode compile buckets (e.g. [4, 16, 64]), and bound sort length to actual seq_len. |
| 3 | `kernel-block` | **10.63%** | 10.5% | `fusion.534.sub_x_ref` | 130 dense FP8 quantized_matmul/util.py:92 XLA f8e4m3fn x f8e4m3fn convolution fusions take 12.47 ms/step (40x _project_out wo_b 5.56 ms + 90x _quantized_matmul_jax 6.55 ms + 0.36 ms quant), running at only 141-148 GB/s/core (10.5% of peak HBM BW) because TPU v5p lacks native FP8 MXU instructions (vs 1,200 GB/s/core BF16 LM Head and 1,403 GB/s/chip Pallas qb_rope). | Replace emulated XLA f8e4m3fn dot_general in quantized_matmul/util.py:92 with W8A16 Pallas FP8 matmul (dequant-in-VMEM -> BF16 MXU, matching qb_rope's 1,403 GB/s) or native INT8 W8A8 (918 TOP/s) to reclaim ~9-10 ms/step. |
| 4 | `load-imbalance` | **7.06%** | N/A | — | 40x synchronous EP metadata/sync all-gather ops at fused_moe/v2/layer.py:1281 (s32[16,1,768], 3 KiB/shard) take 8.28 ms/step (avg 207.1 us vs 19.6 us min wire time -> ~7.50 ms pure 16-chip EP straggler sync wait; verified cross-rank moe+ag invariance across ranks 0-3). | Reduce MoE kernel per-layer variance across EP ranks (optimize slow tail experts / dynamic capacity balance) and overlap or coalesce post-MoE EP synchronization. |
| 5 | `host-critical-path` | **6.36%** | N/A | — | Inter-module TPU idle gap of 7.46 ms/step (plus 0.38 ms across 33x execute_as_strided host-glue launches) caused by synchronous D2H token copy + CPU Host Engram lookup (host_engram.py:134 _async_source_tokens_cpu -> wait_for_copy) between decode steps. | Pipeline/overlap CPU Engram lookup with layer-0 execution (layer-0 has no Engram; first Engram is layer-1), fuse/eliminate the 33x per-step execute_as_strided launches, and keep sampling async. |
| 6 | `kernel-block` | **6.34%** | N/A | `csa2.55.x_ref` | CSA2/SWA Attention takes 7.43 ms/step (6.52 ms in 40x csa2 Pallas kernel + remaining paged_swa/KV ops). Offline trace without server object; in-pod path /dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093. | Tune CSA2 Pallas tiling/KV-read layout for decode concurrency (scales from 3.59 ms at c16 to 6.52 ms at c256) and inspect with LLO debug info enabled. |
| 7 | `kernel-block` | **5.25%** | N/A | `delayed_post_pre_flat_jax.104` | mHC/Sinkhorn takes 6.16 ms/step (5.43 ms across ~11,048 unfused XLA div/reduce ops in mhc.py:84/87/85/88/80 + 0.73 ms in 77x delayed_post_pre_flat_jax Pallas calls), 36x above the 0.17 ms roofline. Offline trace without server object; in-pod path /dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:501. | Fuse the 20-iteration Sinkhorn loop (mhc.py:77-88) into a single Pallas VMEM kernel (eliminating ~11,000 tiny HLO ops/step to save ~5.0+ ms/step). |
| 8 | `exposed-collective` | **4.01%** | 83.5% | — | 40x synchronous EP token-dispatch all_gather ops at fused_moe/v2/layer.py:1252 (bf16[1024,40,128], 10.49 MB/layer, 0% async overlap) take 4.70 ms/step (rock-steady 117.7 us/layer at ~83.5 GB/s ICI BW), inflated by compile_sizes=[64] padding (64x at c16, 4x at c256). | Add smaller decode compile buckets ([4, 16, 64]) to shrink padded EP dispatch payload, use FP8 dispatch all-gather (halves ICI bytes), and overlap dispatch with shared-expert compute. |

### 6.3 Ranked Levers — `prefill_32k` (Wall Step = `118.51 ms`)

| Rank | Kind | Share of Step Wall | % of Roofline | Target Op / Trace Name | Summary | Next Step |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | `kernel-block` | **32.06%** | 18.0% | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.41` | 40-layer Pallas FP4 MoE kernel (fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2) takes 38.00 ms/step (950 us/layer avg), 6.2x slower than the 6.09 ms unpadded HBM SoL floor (11.1% K/N padding to 2560/5120 + VPU FP4 unpack/tiling overhead). Offline trace without server object; in-pod path /dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394 not introspected on-host. | Profile LLO (--xla_xprof_register_llo_debug_info=true) and optimize FP4->BF16 VPU unpack/pipelining, eliminate 2304->2560 padding, and for prefill_32k raise max_num_batched_tokens from 64 to 512-2048 + enable 20L Causal Encoder prefill. |
| 2 | `kernel-block` | **19.16%** | 0.64% | `sort.593` | Pure-XLA Indexer + VPU top_k sort takes 22.71 ms/step (20.58 ms sort/top_k + 2.12 ms other): 8x full XLA sort on f32[64,65536] (1,893 us each at 0.64% HBM util) + 5x f32[8192,1024] (816 us each) + 3x f32[8192,512] (298 us each), amplified by compile_sizes=[64] static padding. | Replace full XLA bitonic sort over static 65,536-entry buffers with a v5p-compatible streaming/block-top-k or SparseCore top-k kernel, add smaller decode compile buckets (e.g. [4, 16, 64]), and bound sort length to actual seq_len. |
| 3 | `kernel-block` | **10.54%** | 10.5% | `fusion.534.sub_x_ref` | 130 dense FP8 quantized_matmul/util.py:92 XLA f8e4m3fn x f8e4m3fn convolution fusions take 12.49 ms/step (40x _project_out wo_b 5.56 ms + 90x _quantized_matmul_jax 6.55 ms + 0.36 ms quant), running at only 141-148 GB/s/core (10.5% of peak HBM BW) because TPU v5p lacks native FP8 MXU instructions (vs 1,200 GB/s/core BF16 LM Head and 1,403 GB/s/chip Pallas qb_rope). | Replace emulated XLA f8e4m3fn dot_general in quantized_matmul/util.py:92 with W8A16 Pallas FP8 matmul (dequant-in-VMEM -> BF16 MXU, matching qb_rope's 1,403 GB/s) or native INT8 W8A8 (918 TOP/s) to reclaim ~9-10 ms/step. |
| 4 | `load-imbalance` | **8.85%** | N/A | — | 40x synchronous EP metadata/sync all-gather ops at fused_moe/v2/layer.py:1281 (s32[16,1,768], 3 KiB/shard) take 10.49 ms/step (avg 262.2 us vs 19.6 us min wire time -> ~9.71 ms pure 16-chip EP straggler sync wait; verified cross-rank moe+ag invariance across ranks 0-3). | Reduce MoE kernel per-layer variance across EP ranks (optimize slow tail experts / dynamic capacity balance) and overlap or coalesce post-MoE EP synchronization. |
| 5 | `load-imbalance` | **6.70%** | N/A | — | barrier-cores at t=0 of every forward step stalls ALL 4 Host-0 ranks for 7.94 ms/chunk (7.71-7.98 ms across ranks 0-3, 4.07 s over 512 chunks) waiting on untraced Hosts 1-3 (c=8 on DP16 leaves 8 ranks without prompts + host c10d/Engram launch skew). | Balance concurrency across all 16 DP ranks (c>=16 or TP/SP prefill), eliminate host c10d/Engram launch skew across hosts, and raise max_num_batched_tokens from 64 to 512-2048 so 32K prefill runs in 16-64 chunks instead of 512. |
| 6 | `kernel-block` | **5.21%** | N/A | `delayed_post_pre_flat_jax.104` | mHC/Sinkhorn takes 6.18 ms/step (5.45 ms across ~11,048 unfused XLA div/reduce ops in mhc.py:84/87/85/88/80 + 0.73 ms in 77x delayed_post_pre_flat_jax Pallas calls), 36x above the 0.17 ms roofline. Offline trace without server object; in-pod path /dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:501. | Fuse the 20-iteration Sinkhorn loop (mhc.py:77-88) into a single Pallas VMEM kernel (eliminating ~11,000 tiny HLO ops/step to save ~5.0+ ms/step). |
| 7 | `exposed-collective` | **3.97%** | 83.5% | — | 40x synchronous EP token-dispatch all_gather ops at fused_moe/v2/layer.py:1252 (bf16[1024,40,128], 10.49 MB/layer, 0% async overlap) take 4.70 ms/step (rock-steady 117.7 us/layer at ~83.5 GB/s ICI BW), inflated by compile_sizes=[64] padding (64x at c16, 4x at c256). | Add smaller decode compile buckets ([4, 16, 64]) to shrink padded EP dispatch payload, use FP8 dispatch all-gather (halves ICI bytes), and overlap dispatch with shared-expert compute. |
| 8 | `kernel-block` | **3.20%** | N/A | `csa2.55.x_ref` | CSA2/SWA Attention takes 3.79 ms/step (2.86 ms in 40x csa2 Pallas kernel + remaining paged_swa/KV ops). Offline trace without server object; in-pod path /dev/shm/vllm-torchtpu-dsv41/src/vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093. | Tune CSA2 Pallas tiling/KV-read layout for decode concurrency (scales from 3.59 ms at c16 to 6.52 ms at c256) and inspect with LLO debug info enabled. |

---

## 7. Saved Raw Tool Outputs & Re-Capture Guidance

All raw JSON outputs (`get_overview`, `get_kpi_metrics`, `get_roofline_model`, `get_hlo_op_profile`, `get_top_hlo_ops`, `get_hlo_stats`, `get_kernel_stats`, `get_memory_profile`, `get_peak_allocations`, `get_kernel_utilization`, `get_llo_analysis`, `analyze_async_overlap`, `events_db_info`, and DuckDB SQL breakdowns across `rank0`–`rank3`) are saved under:
- `<xprof-artifacts>/decode_c16/`
- `<xprof-artifacts>/decode_c256/`
- `<xprof-artifacts>/prefill_32k/`
- `<xprof-artifacts>/hlo_details/` (verbatim `get_hlo_neighborhood` custom-call signatures & parsed call shapes)

**To inspect inside Pallas kernels (`fused_ep_moe_v2_fp4w`, `csa2`) on the next capture:** set `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` strictly before `import jax` (do NOT enable `--xla_xprof_enable_custom_call_tracing`), and capture with `tpu_perf_counters=True` if measured hardware MXU utilization is desired.
