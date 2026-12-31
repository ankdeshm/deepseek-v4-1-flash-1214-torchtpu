# XProf Diagnostic Analysis: DeepSeek-V4.1-Flash-1214 on TPU v5p-16 (`vllm_v5p16_optimized_champion` vs `vllm_v5p16_baseline_full_cold` & v5p Roofline)

- **XProf Version:** `xprof 2.24.4` (`<tpu-agent-suite-tool> -m xprof.cli.xprof_cli`)
- **Session Run ID:** `<session-run-id>` *(Note: request passed `<session-run-id>`, which had no initialized directory under `<tpu-agent-suite-tool>`; all artifacts and journal records are stored under the active session run namespace `<session-run-id>`.)*
- **Raw Tool Outputs Directory:** `<run-artifacts>/tpu-diagnostics`
- **Traces Analyzed (offline captures, `captured=false`):**
  - `vllm_v5p16_champion decode_c16`: `<raw-traces>/vllm_v5p16_optimized_champion/decode_c16/tpu-host0.xplane.pb` (`779 MiB` / `816,876,432 B`, `rank0`, read duration: **239.9 s**)
  - `vllm_v5p16_champion decode_c256`: `<raw-traces>/vllm_v5p16_optimized_champion/decode_c256/rank0_tpu-host0.xplane.pb` (`779 MiB` / `816,876,432 B`, `rank0`, read duration: **246.2 s**) — **SEE CRITICAL CAPTURE PROVENANCE ALERT BELOW**
  - `vllm_v5p16_champion prefill_32k`: `<raw-traces>/vllm_v5p16_optimized_champion/prefill_32k/tpu-host0.xplane.pb` (`594 MiB` / `623,086,281 B`, `rank3`, read duration: **183.6 s**)
- **Champion Configuration (from request & `capture_manifest.json`):** `DeepSeek-V4.1-Flash-1214` on Cloud TPU `v5p-16` (`2x2x4`, `DP=16/EP=16`), 20-layer Causal Encoder Prefill (`_forward_split_encoder`, `mnbt=512`, `compile_sizes=[64, 512]`), DSpark `K=5` speculative decoding (`3L` draft), prefix caching, Tier-4 SparseCore offload, and 4 v5p flags: `VLLM_TPU_V5P_HOIST_MOE_SCALES=1`, `VLLM_TPU_V5P_BUCKETED_TOPK=1`, `VLLM_TPU_V5P_SWA_DIRECT_DMA=1`, `VLLM_TPU_V5P_FAST_DP_DUMMY=1`.
- **Archived Baseline & Roofline References:**
  - Baseline XProf report (`vllm_v5p16_baseline_full_cold`): `results/v5p-16/tpu-agent-suite/diagnostics/vllm_v5p16_baseline_full_cold_xprof.md`
  - Analytic TPU v5p Roofline: `results/v5p-16/tpu-agent-suite/roofline/deepseek_v41_flash_v5p_roofline.md`

> **Provenance Separation:** Every timing, op count, SHA-256 hash, HLO signature, HBM footprint, bandwidth, and share in Sections 1–6 is **measured** directly from `xprof 2.24.4` CLI tools and DuckDB SQL queries over the materialized Events DB. Speed-of-Light (SoL) ceilings are **modeled** from `deepseek_v41_flash_v5p_roofline.md`. Root-cause attribution and ranked optimization levers in Section 7 are **inferred** from the measured evidence.

---

## Critical Capture Provenance Alert (`decode_c256`)

SHA-256 verification and `capture_manifest.json` inspection uncovered a critical capture provenance issue in `decode_c256/`:

| File in `vllm_v5p16_optimized_champion/` | Bytes | SHA-256 Prefix | Manifest Source Timestamp | What Is Actually Inside |
| :--- | ---: | :--- | :--- | :--- |
| `decode_c16/tpu-host0.xplane.pb` | `816,876,432` | `07b53c0bede9b652` | `rank_0/.../2026_12_31_11_49_37` (`start_http=200`, `completed_reqs=17`) | 47 steps (`34x` 64-tok DSpark decode + `13x` 512-tok mixed), `1–2 reqs/rank` (`c=16`). |
| `decode_c256/rank0_tpu-host0.xplane.pb` *(requested)* | **`816,876,432`** | **`07b53c0bede9b652`** | `plugins/profile/2026_12_31_11_49_08/rank0_...` (`start_http=0`, `completed_reqs=0`) | **BYTE-FOR-BYTE IDENTICAL to `decode_c16`** (100% identical XProf outputs across every metric and op). |
| `decode_c256/rank1..rank3_tpu-host0.xplane.pb` | `810–815 MB` | distinct per rank | `plugins/profile/2026_12_31_11_49_08/rank1..3` | Companion Host-0 ranks from the **same `11:49` `decode_c16` capture** (`1–3 reqs/rank`, identical 34×64-tok + 13×512-tok steps). Used below for cross-rank EP imbalance checks. |
| `decode_c256/tpu-host0.xplane.pb` *(supplementary)* | `307,518,762` | `fcb398af5ce1af10` | `rank_3/.../2026_12_31_11_52_56` | **1 partial 512-tok step** (`311.35 ms` TPU span, `host_idle=100%`, 0 `ModelForward` annotations) captured 3 min later during `c=256`: **Decoder L20–L39 MoE jumps `2.94x` (`712 -> 2,096.5 us/layer`)**, confirming true high-concurrency `c=256` traffic (~16 seqs/chip × 6 tokens = ~96 tokens/chip hitting all 24 local experts), while Encoder L1–L19 remains bloated at `7,305–8,089 us/layer`. |
| `prefill_32k/tpu-host0.xplane.pb` | `623,086,281` | `55f8564d24c1fe7c` | `rank_3/.../2026_12_31_11_54_04` (`start_http=200`, `completed_reqs=2`) | 52 steps: 1× `4,805.3 ms` inter-request idle wait (`t=0.23–5.03s`), **36 pure 20L CED prefill chunks** (`kv_len 14,336 -> 32,768`), then **15 mixed prefill+decode steps** (`kv_len 32,984 -> 33,003`). |

Per protocol, the requested file `decode_c256/rank0_tpu-host0.xplane.pb` was read as supplied without substitution, and `decode_c256/tpu-host0.xplane.pb` (`293 MiB`) + `rank1..rank3` are reported strictly as supplementary forensic evidence. A clean multi-step `decode_c256` capture (`start_http=200`) is required for steady-state `c=256` TPOT / host-gap attribution.

---

## 1. Executive Headline & Direct Comparison Against `vllm_v5p16_baseline_full_cold` Baseline and TPU v5p SoL Roofline

### 1.1 Headline Measured Phase-by-Phase Comparison (`optimized-v5p-champion` vs `baseline-full-cold` vs v5p SoL)

| Phase / Step Regime | Metric | `baseline-full-cold` Baseline (`k=1`, 40L, `mnbt=64`) | `optimized-v5p-champion` (`K=5` DSpark, 20L CED, `mnbt=512`) | Delta (`optimized-arm` vs `baseline-cold`) | Modeled v5p SoL (`DP16/EP16`) | Gap vs SoL (`optimized-arm`) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| **`decode_c16`** *(64-tok DSpark decode, n=33)* | Wall Cadence / Active Time | `101.52 ms` / `92.75 ms` | **`107.21 ms`** (p50 `107.03`) / **`106.52 ms`** (`105.87 ms` XLA Ops) | `+5.6%` raw step, now verifying **up to 6 tok/step** (eff. TPOT **`17.87 ms`** @ `tau=6` / **`37.49 ms`** @ `tau_avg=2.86` -> **2.71x–5.68x faster TPOT**) | `5.1–9.89 ms` (`k=1`), `~8–10 ms` (`k=5` total -> `~2.3–2.9 ms` TPOT) | **~11–13x** raw step / **~12–15x** eff. TPOT |
| **`decode_c16`** | Host Idle Gap / Duty Cycle | `7.01 ms` (`8.77 ms` inter-fwd) / `90.9%` | **`0.68 ms`** (`barrier-cores=0.28 ms`) / **`99.0%`** | **`-90.3%` host idle gap** (`+8.1 pp` duty cycle) | `0.00 ms` / `100%` | Near-zero (`0.68 ms`) |
| **`decode_c16`** *(512-tok mixed, n=13)* | Wall Cadence / Active Time | N/A (`compile_sizes=[64]`) | **`355.71 ms`** (p50 `355.96`) / **`354.59 ms`** (`1.12 ms` gap) | New 512-tok mixed bucket (192.6 ms bloated in Enc512 MoE!) | — | — |
| **`decode_c256`** *(requested `rank0` = dup of `c16`)* | Wall Cadence / Active Time | `117.35 ms` / `107.87 ms` | **`107.21 ms`** / **`106.52 ms`** *(duplicate `c16` capture!)* | **Invalid comparison on `rank0`**; see `unranked_293mb` below | `10.93 ms` (`k=1`), `16.95 ms` (`k=5`, `4.84 ms` eff. TPOT @ `tau=3.5`) | Re-capture needed |
| **`decode_c256`** *(supp. `293 MB`, 1 partial 512-tok step)* | Active Step (`37/40L` + 3L DSpark) | `117.35 ms` (`k=1`, 40L) | **`311.23 ms`** partial (`~335 ms` full 40L; Dec20L MoE `41.93 ms` vs Enc20L MoE `~157 ms`) | Dec20L MoE scales `2.94x` (`712 -> 2,097 us/L`); Enc20L still bloated `3.8x` by missing `pred[512]` | `16.95 ms` (`k=5` `b=256`, `4.84 ms` TPOT @ `tau=3.5`) | **~19.8x** raw step |
| **`prefill_32k`** *(pure 20L CED, n=36 chunks)* | Chunk Wall / Active Time | `118.51 ms` (64 tok, 40L) | **`236.33 ms`** (p50 `236.71`) / **`236.24 ms`** (512 tok, **20L CED**) | **`4.01x` faster per token** (`0.462 ms/tok` vs `1.852 ms/tok`) | `33.7 ms/512-tok` (`2.16 s` / 64 chunks @ 20L) | **7.01x** vs 20L SoL |
| **`prefill_32k`** *(32,768-tok TTFT)* | Projected Full 32K TTFT | `60.68 s` (`512 × 118.51 ms`) | **`15.13 s`** (`64 × 236.33 ms`) | **`4.01x` TTFT speedup (`-45.55 s`)** | **`2.16 s`** (20L CED @ `mnbt=2048`) | **7.01x** vs 20L SoL |
| **`prefill_32k`** *(streaming)* | Host Idle Gap / `barrier-cores` / Duty Cycle | `1.13 ms` / `7.94 ms` / `91.7%` | **`0.09 ms`** / **`0.11 ms`** / **`99.96%`** streaming (`75.2%` overall incl. `4.81 s` gap) | **`-92.0%` host gap, `-98.6%` `barrier-cores`** | `0.00 ms` / `100%` | Near-zero streaming gap |
| **`prefill_32k`** *(mixed steps, n=15)* | Wall Cadence (`512enc+64dec` / `512enc+512dec`) | N/A | **`363.17 ms`** (n=13) / **`437.25 ms`** (n=2) | `64.0–66.0 ms` EP sync stall at L2/L8/L14 + `18.5–42.3 ms` 32K indexer | — | — |
| **Peak HBM** (`decode_c16` / `prefill_32k`) | Peak Usage (`95.73 GiB` cap) | `65.37 GiB` / `65.59 GiB` | **`69.84 GiB`** (`72.96%`) / **`69.82 GiB`** (`72.93%`) | `+4.47 GiB` / `+4.23 GiB` (DSpark 3L + 512-tok buffers); frag improved `24.4% -> 13.7%` | `26.28 GiB` weights + KV | `25.9 GiB` free headroom |

### 1.2 Measured DSpark `K=5` Acceptance Progression (`decode_c16` Host `ModelForward` Audit)
Direct inspection of chronological `VLLM::Worker_DP` `ModelForward:` TraceMe annotations on `rank0` reveals **bimodal DSpark acceptance**:
- **High-acceptance sequence (`t=5,305..7,085 ms`, `kv_len: 654 -> 660 -> 666 -> 672 -> 678 -> 684 -> 690 -> 696 -> 702`):** **48 tokens accepted in 8 consecutive steps (`tau = 6.00 tok/step`, 100% draft acceptance)**. At `107.21 ms/step`, effective TPOT is **`17.87 ms/tok`** (`5.68x` faster than `baseline-cold`'s `101.52 ms`).
- **Low-acceptance sequence (`t=11,648..13,136 ms`, `kv_len: 512 -> 513 -> 514 -> 515 -> 517 -> ... -> 527`):** **15 tokens accepted in 14 steps (`tau = 1.07 tok/step`)**. Effective TPOT degrades to **`~100 ms/tok`**, because the verify+draft step costs `107.21 ms` regardless of acceptance.
- **Combined trace decode mean:** `63 tokens / 22 decode steps` = **`tau_avg = 2.86 tok/step`** (`~37.5 ms` eff. TPOT on pure 64-tok steps; higher when interrupted by 512-tok mixed steps).
- **DSpark 3L draft overhead itself is tiny:** `tt_jit_dspark_L620C0__dflash_forward_and_sample_stack(9622774363198845179)` takes only **`4.78 ms/step`** (`4.46%` of 64-tok decode wall, `4.72 ms` XLA Ops: `1.18 ms` 3L FP4 MoE `g8`, `0.88 ms` mHC, `0.80 ms` Dense FP8, `0.73 ms` sampling/other, `0.35 ms` EP collectives).

---

## 2. Trace Coverage, Multi-Rank Conservation (`rank0`–`rank3`) & SparseCore / Async Overlap

### 2.1 Hardware Coverage & `op_event_counts` (Excluding Hardware Perf Counters)

| Trace | Chip Traced | `TPU:0` XLA Ops | `TPU:1` XLA Ops | `TPU:0 SparseCore 0` Ops | `TEC 0` Ops (per SC ×4) | Untraced Ranks |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `decode_c16` | Rank 0 (`1 / 16` chips) | `1,141,041` (`8,188.18 ms`) | `1,141,041` (`8,188.15 ms`) | `13,130` (`88.41 ms`) | `29,559–33,366` (`68.3–78.1 ms`) | Ranks `1–15` (`15 / 16` chips) |
| `decode_c256` (`rank0`, dup) | Rank 0 (`1 / 16` chips) | `1,141,041` (`8,188.18 ms`) | `1,141,041` (`8,188.15 ms`) | `13,130` (`88.41 ms`) | `29,559–33,366` (`68.3–78.1 ms`) | Ranks `1–15` (`15 / 16` chips) |
| `prefill_32k` | Rank 3 (`1 / 16` chips) | `928,378` (`14,655.94 ms`) | `928,378` (`14,656.16 ms`) | `17,974` (`237.06 ms`) | `45,971–48,635` (`216.2–225.0 ms`) | Ranks `0–2, 4–15` (`15 / 16` chips) |

*Every trace covers 1 of 16 chips (symmetric MegaCore `TPU:0` and `TPU:1` with identical op counts and active times within `<0.01%`). Rankings apply to the traced chip alone; `all-gather` sync wait (`layer.py:1283`) includes straggler delay from the 15 untraced EP ranks.*

### 2.2 Cross-Rank EP Conservation (`rank0`–`rank3` from `11:49:08` Host-0 Capture in `decode_c256/`)

| Rank | `Enc64_L1_13` MoE / `all-gather` (**Sum**) | `Dec64_L20_39` MoE / `all-gather` (**Sum**) | `Enc512_L1_13` MoE / `all-gather` (**Sum**) | `Dec512_L20_39` MoE / `all-gather` (**Sum**) |
| :--- | ---: | ---: | ---: | ---: |
| `rank0` | `30.58` / `0.46` (**`31.04 ms`**) | `14.69` / `1.56` (**`16.25 ms`**) | `125.37` / `0.77` (**`126.13 ms`**) | `14.24` / `8.36` (**`22.61 ms`**) |
| `rank1` | `30.60` / `0.38` (**`30.98 ms`**) | `14.72` / `1.85` (**`16.58 ms`**) | `134.39` / `0.82` (**`135.22 ms`**) | `15.54` / `9.09` (**`24.64 ms`**) |
| `rank2` | `30.67` / `0.39` (**`31.07 ms`**) | `14.83` / `1.52` (**`16.35 ms`**) | `125.45` / `0.77` (**`126.22 ms`**) | `14.40` / `5.33` (**`19.73 ms`**) |
| `rank3` | `30.69` / `0.40` (**`31.09 ms`**) | `14.87` / `1.12` (**`15.99 ms`**) | `125.46` / `0.75` (**`126.21 ms`**) | `14.42` / `7.16` (**`21.58 ms`**) |

Notice **why `Enc64` `all-gather` sync wait is tiny (`0.38–0.46 ms`) while `Enc64` MoE is massive (`30.58–30.69 ms`, invariant within `0.11 ms` across all 4 ranks!):** because ALL 16 ranks lack `pred[64]` masking in Encoder L0–L19 and uniformly saturate nearly all 24 local experts (`~2.35 ms/L`) with minimal cross-rank skew! In contrast, `Dec64` (`pred[64]` active) skips padded tokens, drops MoE to `14.69–14.87 ms`, and exposes normal sparse routing skew (`1.12–1.85 ms` `all-gather` sync wait).

### 2.3 Tier-4 SparseCore Utilization & Async Overlap (`analyze_async_overlap`)

| Trace | Async Ops Count | Hidden / Partial / Exposed | **Async Overlap Ratio** | `SC 0` Busy / Span (**SC Util %**) | **TC / SC Concurrency Ratio** | Per-Step `SC 0` Busy |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| `decode_c16` (`rank0`) | `266,041` | `216,183` / `35,974` / `13,884` | **`98.83%`** | `88.41 ms / 8,274.97 ms` (**`1.07%`**) | **`99.36%`** (`87.85 / 88.42 ms`) | `1.00 ms` (`64-tok`), `4.20 ms` (`512-tok`) |
| `prefill_32k` (`rank3`) | `212,969` | `170,461` / `26,024` / `16,484` | **`99.23%`** | `237.06 ms / 19,479.57 ms` (**`1.22%`**) | **`99.78%`** (`236.54 / 237.07 ms`) | `3.31 ms` (CED20), `6.16–14.23 ms` (32K mixed) |

Tier-4 SparseCore offloading hides **98.8%–99.2%** of async DMA/KV/gather work behind TensorCore compute (`99.4%–99.8%` TC/SC concurrency) while using only **1.07%–1.22%** of SparseCore capacity — leaving ~98.8% SparseCore headroom available for further offload (such as 32K indexer top-k or router/combine prep).

---

## 3. Requested KPI Fields & Cost-Model Blind Spots

| Requested Field | `decode_c16` (`rank0`) | `decode_c256` (`rank0`, dup) | `prefill_32k` (`rank3`) | Source Tool | Interpretation / Caveat |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `step_active_time_ms` | `106.52 ms` (`354.59` mixed) | `106.52 ms` *(supp. 293MB: `311.23` partial)* | `236.24 ms` CED20 (`362.62` / `437.07` mixed) | `query_events_db` | Sum of active `XLA Modules` per clean step (`XLA Ops` active: `105.87 ms` / `236.08 ms`). |
| `wall_cadence_ms` | `107.21 ms` (p50 `107.03`) | `107.21 ms` *(duplicate of `c16`)* | `236.33 ms` (p50 `236.71`) | `query_events_db` | Inter-step wall cadence (`LEAD(start_ns)` on `enc*_L0`). |
| `host_idle_gap_ms` | `0.68 ms` (`1.12` mixed) | `0.68 ms` *(duplicate of `c16`)* | `0.09 ms` streaming (`4,805.3 ms` 1-time gap) | `query_events_db` | `wall_cadence_ms - step_active_time_ms`; down `-90.3%` decode / `-92.0%` prefill vs `baseline-cold`. |
| `duty_cycle_percent` | `99.0%` | `99.0%` | `75.2%` (`99.96%` streaming) | `get_kpi_metrics` | `prefill_32k` whole-trace duty cycle lowered strictly by 1× `4.81 s` inter-request wait. |
| `mxu_utilization_percent` | `null` (`unavailable`) | `null` (`unavailable`) | `null` (`unavailable`) | `get_kpi_metrics, get_kernel_utilization` | Hardware perf counters absent (`0` devices); `compute_efficiency_percent` (`1.50%–1.91%`) is NOT MXU util. |
| `hbm_bw_utilization_percent` | `413.15%` *(artifact)* | `413.15%` *(artifact)* | `132.22%` *(artifact)* | `get_roofline_model` | Static cost-model phantom bytes (see Section 3.1). Real BF16 LM Head: `91%–93%`; Dense FP8: `6.5%–12%`. |
| `ici_bw_utilization_percent` | `82.6%` (`92.1%` 512-tok) | `82.6%` (`92.1%` 512-tok) | `92.1%` (`92.08 GB/s`) | `query_events_db` | `(15/16 * payload) / all_gather_us` vs v5p `100 GB/s` one-way link peak (`82.61` / `92.08 GB/s`). |
| `sparsecore_utilization_percent` | `1.07%` | `1.07%` | `1.22%` | `events_db_info, analyze_async_overlap` | `TPU:0 SparseCore 0` `Sparse Core Ops` busy time / `TPU:0` trace span. |
| `async_overlap_percent` | `98.83%` (`99.36%` TC/SC) | `98.83%` (`99.36%` TC/SC) | `99.23%` (`99.78%` TC/SC) | `analyze_async_overlap` | Overall async overlap ratio (`266k` / `213k` ops). |
| `peak_hbm_gib` | `69.84 GiB` (`72.96%`) | `69.84 GiB` (`72.96%`) | `69.82 GiB` (`72.93%`) | `get_kpi_metrics, get_memory_profile` | `95.73 GiB` capacity (`25.9 GiB` free; `13.73%` / `17.13%` frag). |

### 3.1 Cost-Model Blind Spots & Anomalies (Forensic Audit)
1. **Opaque Pallas Custom Calls (`67.72%` of `decode_c16`, `52.74%` of `prefill_32k`):** `get_kpi_metrics` and `get_roofline_model` report `flops_provenance: "mixed"`, `derived_flops_fraction: 0.0013` (`decode_c16`) / `0.0076` (`prefill_32k`), `has_opaque_custom_calls: true`. XLA assigns 0 FLOPs and 0 bytes to `fused_ep_moe_v2_fp4w`, `csa2`, `wo_a_projection`, `qb_rope`, `qa_rope`, `delayed_post_pre_flat_jax`, and `moe_v2_combine`. `compute_efficiency_percent` (`1.50%–1.91%`) is strictly a lower bound over non-custom-call XLA ops.
2. **LLO Debug Info Absent (`LLO_DATA_ABSENT`):** `get_llo_analysis` returned `status: "UNAVAILABLE", reason: "LLO_DATA_ABSENT"` on all 3 traces (`required_flags: ["--xla_xprof_register_llo_debug_info=true"]`). All Pallas kernels are measured as opaque timing blocks with verbatim HLO `call_shapes`.
3. **Why `hbm_bw_utilization_percent` / `roofline_utilization` reads `413.15%` (`decode_c16`) and `132.22%` (`prefill_32k`):** `get_hlo_stats --sort_by=bandwidth` isolates exact phantom-byte bookends:
   - In `decode_c16`: `conditional.125..131` (`0.02–0.08 us` each) report **`1,219,829,741–1,369,414,641 GB/s`** (`~1.37 EB/s`!) due to full KV-pool tensor shapes attached to branch headers, inflating `hbm_bw_gibs` to `5,319.04 GiB/s` vs `1,287.45 GiB/s` per-core peak (`413.15%`).
   - In `prefill_32k`: `csa2_publish_words_scales.call-update` and `publish_swa_word_pool.call-update` (`~0.13 us/call`) report **`366,043,719–379,229,372 GB/s`**, inflating `hbm_bw_gibs` to `1,702.25 GiB/s` (`132.22%`).
   - Real HBM bandwidth on compute ops is verified directly from Events DB: BF16 LM Head (`utils.py:91`) achieves **`1,254–1,285 GB/s/core` (`91%–93%` of `1,382 GB/s/core` peak)**, while emulated Dense FP8 `quantized_matmul/util.py:92` achieves only **`89–169 GB/s/core` (`6.5%–12.2%` of peak)**.

---

## 4. Complete Mutually-Exclusive Step Breakdown & Audit of All Optimizations

Every millisecond below sums `self_time_ns` over disjoint `category = 'XLA Ops'` buckets on `TPU:0` (zero double-counting), reconciled against exact inter-step wall cadence.

### 4.1 Per-Step Latency & Wall-Time Share Across All Step Types (`optimized-v5p-champion` vs `baseline-cold`)

| Subsystem (`TPU:0` Disjoint `XLA Ops`) | `baseline-cold` `decode_c16` (`k=1`, 40L) | `optimized-arm` `decode_c16` 64-tok DSpark (n=33) | `optimized-arm` `decode_c16` 512-tok Mixed (n=13) | `optimized-arm` `prefill_32k` **20L CED** (n=36) | `optimized-arm` `prefill_32k` 512e+64d Mixed (n=13) | `optimized-arm` `prefill_32k` 512e+512d Mixed (n=2) | Supp. `c256` 293MB (1 partial 37L) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main 40L/20L FP4 MoE (`fused_ep_moe_v2_fp4w_g24`) | 28.56 (28.1%) | **61.54 (57.40%)** *(46.89 Enc + 14.69 Dec)* | **206.86 (58.16%)** *(192.62 Enc + 14.24 Dec)* | **163.25 (69.08%)** *(20L Enc only)* | **187.67 (51.67%)** *(177.4 Enc + 10.3 Dec)* | **192.12 (43.94%)** *(176.7 Enc + 15.4 Dec)* | **174.73** *(132.8 17L Enc + 41.9 20L Dec)* |
| DSpark 3L FP4 MoE (`fused_ep_moe_v2_fp4w_g8`) | — | 1.16 (1.08%) | 1.24 (0.35%) | 0.00 (0.00%) | 1.33 (0.37%) | 1.24 (0.28%) | 1.27 |
| Dense FP8 `quantized_matmul/util.py:92` (emulated) | 12.43 (12.3%) | **13.11 (12.23%)** | **32.80 (9.22%)** | **17.04 (7.21%)** | **23.35 (6.43%)** | **32.80 (7.50%)** | **30.13** |
| EP Token Dispatch `all_gather` (`layer.py:1254`) | 4.71 (4.6%) | 5.03 (4.69%) | **34.55 (9.71%)** | **17.13 (7.25%)** | 19.75 (5.44%) | 34.46 (7.88%) | 31.82 |
| EP Sync Wait `all-gather` (`layer.py:1283`) | 10.98 (10.8%) | 2.36 (2.20%) | 9.66 (2.72%) | **0.84 (0.35%)** | **66.02 (18.18%)** | **63.97 (14.63%)** | 1.22 |
| CSA2 / SWA Attention (`csa2.py`, `paged_swa.py`) | 4.50 (4.4%) | 4.61 (4.30%) | 24.53 (6.90%) | 11.77 (4.98%) | 14.20 (3.91%) | 24.43 (5.59%) | 23.76 |
| Attn Proj / RoPE Pallas (`wo_a`, `qb_rope`, `qa_rope`) | 2.86 (2.8%) | 3.24 (3.02%) | 21.44 (6.03%) | 10.70 (4.53%) | 12.39 (3.41%) | 21.44 (4.90%) | 19.79 |
| mHC / Sinkhorn (`mhc.py` unfused + `delayed_*`) | 6.16 (6.1%) | **6.96 (6.49%)** | 7.26 (2.04%) | 3.26 (1.38%) | 7.17 (1.97%) | 7.27 (1.66%) | 6.77 |
| Indexer / Bucketed Top-K (`indexer_*.py`, `sort`) | **14.91 (14.7%)** | **0.57 (0.53%)** | **1.64 (0.46%)** | **5.46 (2.31%)** | **18.48 (5.09%)** | **42.29 (9.67%)** | 7.68 |
| MoE Router / Dispatch / Combine Prep (`layer.py`, `host.py`) | 2.90 (2.9%) | 3.42 (3.19%) | 5.40 (1.52%) | 2.58 (1.09%) | 4.42 (1.22%) | 5.40 (1.23%) | 5.02 |
| Data Formatting / Layout Copies | 2.39 (2.4%) | 1.48 (1.38%) | 2.98 (0.84%) | 1.76 (0.75%) | 3.31 (0.91%) | 5.32 (1.22%) | 4.12 |
| BF16 LM Head & Router MM (`utils.py:91`, 1,265 GB/s/core) | 0.64 (0.6%) | 1.30 (1.21%) | 1.53 (0.43%) | 0.69 (0.29%) | 1.41 (0.39%) | 1.52 (0.35%) | 1.50 |
| Engram Device Ops + Other XLA Ops | 1.27 (1.3%) | 1.09 (1.02%) | 2.95 (0.83%) | 1.60 (0.68%) | 2.82 (0.78%) | 5.04 (1.15%) | 3.03 |
| **Subtotal: Active `XLA Ops` (`TPU:0`)** | 92.30 (90.9%) | **105.87 (98.75%)** | **352.85 (99.20%)** | **236.08 (99.89%)** | **362.30 (99.76%)** | **437.31 (100.0%)** | **310.84** |
| Within-module `barrier-cores` (`XLA TraceMe`) | 0.88 (0.9%) | **0.28 (0.26%)** | 1.35 (0.38%) | **0.11 (0.05%)** | 0.45 (0.12%) | 0.16 (0.04%) | 0.10 |
| Inter-module Host / Engram Idle Gap | **7.01 (6.9%)** | **0.68 (0.63%)** | **1.12 (0.31%)** | **0.09 (0.04%)** | **0.54 (0.15%)** | **0.18 (0.04%)** | — |
| Other in-module scheduling slack | 1.34 (1.3%) | 0.38 (0.35%) | 0.39 (0.11%) | 0.05 (0.02%) | — | — | — |
| **Total Measured Wall-Clock Cadence** | **101.52 ms** | **107.21 ms** | **355.71 ms** | **236.33 ms** | **363.17 ms** | **437.25 ms** | **311.35 ms** *(partial)* |

### 4.2 Forensic Verdict on Each `optimized-v5p-champion` Feature & Flag

1. **20-Layer CED Prefill (`_forward_split_encoder`, `mnbt=512`):** **WORKING (`4.01x` 32K TTFT speedup: `60.68 s -> 15.13 s`)** — 36 consecutive pure 20L CED chunks execute `Enc512 L0 (11.32 ms) -> L1-13 (150.78 ms) -> L14-19 (72.68 ms)` with **zero Decoder L20–L39 execution**, `0.09 ms` host gap, and `0.11 ms` `barrier-cores`.
2. **`VLLM_TPU_V5P_BUCKETED_TOPK=1`:** **MASSIVE WIN AT SHORT CONTEXT (`-96.2%`: `14.91 -> 0.57 ms/step` in `decode_c16`; `sort` category fell from `13.70 ms/step -> <0.10 ms/step`), PARTIAL AT 32K DECODER:**
   - In `prefill_32k` pure 20L CED (`14K–32K` KV), indexer takes `5.46 ms/chunk` (`2.31%` wall, **`33.3x` less time per prompt token** than `baseline-cold`'s `22.71 ms` per 64-tok chunk!).
   - **HOWEVER, at 32K context in Decoder L20–L39 (`prefill_32k` mixed steps):** indexer resurfaces at **`8.19 ms` (`dec64_L20_39`, `22.1%` of Decoder)** and **`32.18 ms` (`dec512_L20_39`, `28.2%` of Decoder)** — no longer in `sort`, but in `convert_reduce_fusion` (`indexer_select.py:68`, `8.64 ms` on `u32[512,65536]`), `gather_offload_async_done` (`indexer_select.py:78`, `1.30 ms` / `7.73 ms`), `multiply_reduce_fusion` (`indexer_fp8.py:528`, `0.56 ms` / `2.78 ms`), and `gather_fusion` (`indexer_fp8.py:494`, `1.97 ms` / `1.98 ms`). Worse, in mixed 32K steps, active 32K prefill ranks stall decoding DP ranks for **`~21–22 ms` at each of the 3 encoder indexer layers (`L2`, `L8`, `L14`: `all-gather.1`, `all-gather.7`, `all-gather`) = `63.97–66.02 ms/step` (`14.6%–18.2%` of mixed wall)!**
3. **`VLLM_TPU_V5P_FAST_DP_DUMMY=1`:** **WORKS IN DECODER L20–L39 ONLY — MISSING IN ALL 6 SPLIT-ENCODER MODULES (SEE SECTION 5 BELOW)!**
4. **`VLLM_TPU_V5P_HOIST_MOE_SCALES=1`:** Scale inputs (`f32[24,10,5120]` / `f32[24,5,5120]`) copy overhead is minimal (`9.0 us/layer` = `0.36 ms/40L`); inside Decoder L20–L39 (where `pred[T]` works), `fused_ep_moe_v2_fp4w` handles **6× more real DSpark tokens/req** at virtually flat latency (`735 us/L` in `decode_c16` vs `714 us/L` in `baseline-cold` `k=1`, and **`515 us/L`** in `prefill_32k` `dec64_L20_39`, `-28%` vs `baseline-cold`). LLO debug info is absent so internal VMEM loop hoisting cannot be directly verified at bundle level.
5. **`VLLM_TPU_V5P_SWA_DIRECT_DMA=1`:** **WORKING** — `publish_swa_word_pool` TensorCore cost is only **`0.03 ms/step`** (`1.46 ms` across 47 steps), total `paged_swa` ops take `0.91 ms/step`, and total CSA2+SWA handles 6× more DSpark tokens/req at `4.61 ms/step` (vs `4.50 ms` `k=1` in `baseline-cold`) and `11.77 ms` per 512-tok CED chunk (`2.57x` less per token than `baseline-cold`).
6. **Pipelined Host Engram (`_forward_split_encoder`):** **WORKING (`-90.3%` decode host idle gap: `7.01 -> 0.68 ms/step`; duty cycle `90.9% -> 99.0%`)** — splitting Encoder at L0 / L1–13 / L14–19 hides `host_engram` (`engram::gather_raw` `0.93 ms`, `gather_weight_scale` `0.83 ms`, `copy_to_host`) almost completely behind TPU compute!
7. **Dense FP8 `quantized_matmul/util.py:92` (UNOPTIMIZED):** **STILL EMULATED ON TPU v5p** — `13.11 ms/step` (`12.23%` of 64-tok decode), `17.04 ms/chunk` (`7.21%` of 20L CED), `32.80 ms/step` (`9.22%` of 512-tok mixed), stuck at **`89–169 GB/s/core` (`6.5%–12.2%` of peak HBM BW)** vs **`1,254–1,285 GB/s/core` (`91%–93%`)** on BF16 LM Head (`utils.py:91`).
8. **mHC / Sinkhorn (`common/mhc.py`, UNOPTIMIZED):** **STILL ~12,125 UNFUSED XLA OPS/STEP** — **`6.96 ms/step`** (`6.49%` of 64-tok decode: `6.08 ms` main 40L + `0.88 ms` DSpark 3L), **~41x above the `0.17 ms` roofline**.

---

## 5. Smoking-Gun #1 Discovery: HLO Proof of Missing `pred[T]` Valid-Token Mask in All 6 Split-Encoder Modules

Comparing `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2` across all compiled modules in `decode_c16` and `prefill_32k` exposes an unmistakable **3.19×–13.5× Encoder MoE regression** caused by a missing `valid_token_mask` (`pred[T]`) in `_forward_split_encoder`:

| Module Role (Program ID) | Layers | `fused_ep_moe` MLIR Binary SHA-256 | `layer.py:122` (`reduce_or`) Input Tensors | `decode_c16` MoE `avg us/L` (`ms/mod`) | `prefill_32k` MoE `avg us/L` (`ms/mod`) | Supp. `c256` 293MB `avg us/L` |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: |
| `enc64_L0` (`955084942923574859`) | 1 | `3280dc225314265c` | `['bf16[64,384]']` — **NO `pred[64]`!** | **2,611.8** (`2.61 ms`) | — | — |
| `enc64_L1_13` (`359030110420883974`) | 13 | `3280dc225314265c` | `['bf16[64,384]']` — **NO `pred[64]`!** | **2,352.6** (`30.58 ms`) | — | — |
| `enc64_L14_19` (`6602177630299698624`) | 6 | `3280dc225314265c` | `['bf16[64,384]']` — **NO `pred[64]`!** | **2,282.5** (`13.70 ms`) | — | — |
| **`dec64_L20_39` (`15217698973625527418`)** | **20** | **`3280dc225314265c`** *(identical!)* | **`['bf16[64,384]', 'pred[64]']`** | **734.7** (`14.69 ms`) | **514.7** (`10.29 ms`) | — |
| `enc512_L0` (`17698330204967054788`) | 1 | `81ed30c7bc9ee20c` | `['bf16[512,384]']` — **NO `pred[512]`!** | **10,781.5** (`10.78 ms`) | **8,712.3** (`8.71 ms`) | — |
| `enc512_L1_13` (`4789410190713119350`) | 13 | `81ed30c7bc9ee20c` | `['bf16[512,384]']` — **NO `pred[512]`!** | **9,643.7** (`125.37 ms`) | **8,261.2** (`107.40 ms`) | **8,088.5** (`88.97 ms`, 11L) |
| `enc512_L14_19` (`3364643144112416117`) | 6 | `81ed30c7bc9ee20c` | `['bf16[512,384]']` — **NO `pred[512]`!** | **9,412.0** (`56.47 ms`) | **8,536.6** (`51.22 ms`) | **7,304.7** (`43.83 ms`, 6L) |
| **`dec512_L20_39` (`6284963599746534663`)** | **20** | **`81ed30c7bc9ee20c`** *(identical!)* | **`['bf16[512,384]', 'pred[512]']`** | **712.1** (`14.24 ms`) | **770.1** (`15.40 ms`) | **2,096.5** (`41.93 ms`, 20L) |
| `dspark_3L` (`9622774363198845179`) | 3 | `6015bee5a9a34569` | `['bf16[40,128]']` — **NO `pred[40]`!** | 393.8 (`1.18 ms`) | 438.6 (`1.32 ms`) | 422.7 (`1.27 ms`) |

**Direct HLO Mechanism (`get_hlo_neighborhood` on `decode_c16`):**
- In **`dec64_L20_39`**, module input `%param.291 = pred[64]` feeds every layer's router matmul (`fusion.1872`) AND router mask check (`fusion.1912` at `fused_moe/v2/layer.py:122`: `inputs=['bf16[64,384]', 'pred[64]']`), masking padded slots BEFORE `broadcast_select_fusion.60` (`layer.py:1100`). Thus `fused_ep_moe` only executes the `~5–6` active experts (`~128 us/expert` -> **`734.7 us/layer`**; **`712.1 us/layer`** even in `dec512_L20_39`!).
- In **ALL SIX split-encoder modules** (`enc64_L0/L1-13/L14-19`, `enc512_L0/L1-13/L14-19`), `%param = pred[T]` is **never passed** to `fusion.770` or `fusion.785` (`layer.py:122`: `inputs=['bf16[T,384]']` ONLY). Non-zero padded/dummy hidden states therefore route ALL `64` (or `512`) padded slots per chip across all 16 DP ranks into all 24 local experts (`~20–24` active experts in 64-tok = `2,345 us/layer`; `~80–90` `c=128` blocks in 512-tok = `8,261–10,782 us/layer`)!
- **Quantified Immediate Recovery from Fixing `pred[T]` in `_forward_split_encoder`:**
  - **`decode_c16` (64-tok):** Cuts Encoder L0–L19 MoE from `46.89 ms` -> `~14.7 ms`, **saving `~32.2 ms/step` (`-30.0%` wall: `107.21 -> ~75.0 ms`!)**.
  - **`decode_c16` (512-tok mixed):** Cuts Encoder L0–L19 MoE from `192.62 ms` -> `~14–25 ms`, **saving `~168–178 ms/step` (`-49%` wall!)**.
  - **`decode_c256` (512-tok, per supp. 293MB):** Cuts Encoder L0–L19 MoE from `~157 ms` (`7.3–8.1 ms/L`) -> `~42 ms` (`2.1 ms/L`, matching `dec512_L20_39`), **saving `~115 ms/step` (`-34%` wall!)**.
  - **`prefill_32k` (20L CED at `c=8` on `DP=16`):** Halves routed EP token load (8 idle DP ranks stop routing 512 dummy tokens each -> `8,192 -> 4,096` EP tokens), **saving `~70–80 ms/chunk` (`-30%` to `-34%` 32K TTFT: `15.13 s -> ~10 s`!)**.

---

## 6. Top-30 HLO Ops & Complete Custom-Call Provenance, Fusion & Verbatim Call Shapes

*(All `/dev/shm/vllm-torchtpu-dsv41/src/` prefixes abbreviated in tables below; full in-pod paths are preserved verbatim in `profiling_result.json`. Offline traces have no live `server` object so on-host `source_file` copies were not introspected.)*

### 6.1 Complete Pallas / Mosaic Custom-Call Inventory (Verbatim HLO `call_shapes` with `{layout}`)

| Custom-Call Family (`@bucket`) | In-Pod Source (`source`) | Fusion / Fused With | Verbatim HLO `call_shapes` (`operands -> outputs`) |
| :--- | :--- | :--- | :--- |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2@512` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394` | `null` / `[]` | `in`: s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24]{0}, s32[24]{0}, s32[24]{0}, s32[8,16]{1,0}, s32[1,1]{1,0}, s32[49920]{0}, bf16[8192,40,128]{2,1,0}, f4e2m1fn[24,5120,5120]{2,1,0}, f4e2m1fn[24,2560,5120]{2,1,0}, f32[24,10,5120]{2,1,0}, f32[24,5,5120]{2,1,0} -> `out`: bf16[3456,40,128]{2,1,0:T(8,128)(2,1)}, f32[797,128]{1,0:T(8,128)}, bf16[49664,40,128]{2,1,0:T(8,128)(2,1)}, f32[438,128]{1,0:T(8,128)} |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2@64` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394` | `null` / `[]` | `in`: s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24,16]{1,0}, s32[24]{0}, s32[24]{0}, s32[24]{0}, s32[8,16]{1,0}, s32[1,1]{1,0}, s32[6912]{0}, bf16[1024,40,128]{2,1,0}, f4e2m1fn[24,5120,5120]{2,1,0}, f4e2m1fn[24,2560,5120]{2,1,0}, f32[24,10,5120]{2,1,0}, f32[24,5,5120]{2,1,0} -> `out`: bf16[768,40,128]{2,1,0:T(8,128)(2,1)}, f32[776,128]{1,0:T(8,128)}, bf16[6656,40,128]{2,1,0:T(8,128)(2,1)}, f32[102,128]{1,0:T(8,128)} |
| `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g8_c128_nb2@dspark` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394` | `null` / `[]` | `in`: s32[8,16]{1,0}, s32[8,16]{1,0}, s32[8,16]{1,0}, s32[8,16]{1,0}, s32[8,16]{1,0}, s32[8]{0}, s32[8]{0}, s32[8]{0}, s32[8,16]{1,0}, s32[1,1]{1,0}, s32[2432]{0}, bf16[640,40,128]{2,1,0}, f4e2m1fn[8,5120,5120]{2,1,0}, f4e2m1fn[8,2560,5120]{2,1,0}, f32[8,10,5120]{2,1,0}, f32[8,5,5120]{2,1,0} -> `out`: bf16[248,40,128]{2,1,0:T(8,128)(2,1)}, f32[259,128]{1,0:T(8,128)}, bf16[2176,40,128]{2,1,0:T(8,128)(2,1)}, f32[35,128]{1,0:T(8,128)} |
| `csa2@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093` | `null` / `[]` | `in`: s32[65]{0}, s32[512]{0}, s32[512]{0}, s32[13,64]{1,0}, s32[128]{0}, bf16[512,64,512]{2,1,0}, s32[512,512,128]{2,1,0}, f32[512,1,512]{2,1,0}, s32[261120,128,128]{2,1,0}, s32[261120,128,128]{2,1,0}, f32[64,1]{1,0}, f32[512,2,128]{2,1,0} -> `out`: bf16[512,64,512]{2,1,0:T(8,128)(2,1)} |
| `csa2@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093` | `null` / `[]` | `in`: s32[65]{0}, s32[64]{0}, s32[64]{0}, s32[6,64]{1,0}, s32[128]{0}, bf16[64,64,512]{2,1,0}, s32[64,512,128]{2,1,0}, f32[64,1,512]{2,1,0}, s32[261120,128,128]{2,1,0}, s32[261120,128,128]{2,1,0}, f32[64,1]{1,0}, f32[64,2,128]{2,1,0} -> `out`: bf16[64,64,512]{2,1,0:T(8,128)(2,1)} |
| `wo_a_projection@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/o_projection.py:444` | `null` / `[]` | `in`: bf16[512,64,512]{2,1,0}, f8e4m3fn[4096,8192]{1,0}, f32[1,8192]{1,0} -> `out`: bf16[512,8192]{1,0:T(8,128)(2,1)} |
| `qb_rope_t512_h16_s8@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `null` / `[]` | `in`: bf16[512,1280]{1,0}, f8e4m3fn[1280,32768]{1,0}, f32[32768]{0}, f32[512,64]{1,0} -> `out`: bf16[512,64,512]{2,1,0:T(8,128)(2,1)} |
| `qb_rope_t64_h16_s8@dspark` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `null` / `[]` | `in`: bf16[64,1280]{1,0}, f8e4m3fn[1280,32768]{1,0}, f32[32768]{0}, f32[64,64]{1,0} -> `out`: bf16[40,64,512]{2,1,0:T(8,128)(2,1)} |
| `qb_rope_t64_h16_s8@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qb_rope.py:411` | `null` / `[]` | `in`: bf16[64,1280]{1,0}, f8e4m3fn[1280,32768]{1,0}, f32[32768]{0}, f32[64,64]{1,0} -> `out`: bf16[64,64,512]{2,1,0:T(8,128)(2,1)} |
| `wo_a_projection@dspark` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/o_projection.py:444` | `null` / `[]` | `in`: bf16[40,64,512]{2,1,0}, f8e4m3fn[4096,8192]{1,0}, f32[1,8192]{1,0} -> `out`: bf16[40,8192]{1,0:T(8,128)(2,1)} |
| `qa_rope_t256@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `null` / `[]` | `in`: bf16[512,5120]{1,0}, f8e4m3fn[5120,1792]{1,0}, f32[1792]{0}, bf16[1280]{0}, bf16[512]{0}, f32[512,64]{1,0} -> `out`: bf16[512,1280]{1,0:T(8,128)(2,1)}, bf16[512,512]{1,0:T(8,128)(2,1)} |
| `wo_a_projection@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/o_projection.py:444` | `null` / `[]` | `in`: bf16[64,64,512]{2,1,0}, f8e4m3fn[4096,8192]{1,0}, f32[1,8192]{1,0} -> `out`: bf16[64,8192]{1,0:T(8,128)(2,1)} |
| `csa2@dspark` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/csa2/csa2.py:1093` | `null` / `[]` | `in`: s32[9]{0}, s32[40]{0}, s32[40]{0}, s32[6,8]{1,0}, s32[16]{0}, bf16[40,64,512]{2,1,0}, s32[261120,128,128]{2,1,0}, s32[261120,128,128]{2,1,0}, f32[64,1]{1,0}, f32[40,2,128]{2,1,0} -> `out`: bf16[40,64,512]{2,1,0:T(8,128)(2,1)} |
| `qa_rope_t48@dspark` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `null` / `[]` | `in`: bf16[48,5120]{1,0}, f8e4m3fn[5120,1792]{1,0}, f32[1792]{0}, bf16[1280]{0}, bf16[512]{0}, f32[48,64]{1,0} -> `out`: bf16[48,1280]{1,0:T(8,128)(2,1)}, bf16[48,512]{1,0:T(8,128)(2,1)} |
| `compress_rope_ratio2_t256_c256@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `null` / `[]` | `in`: s32[1024]{0}, s32[3]{0}, s32[1024]{0}, s32[3]{0}, bf16[512,5120]{1,0}, bf16[5120,1024]{1,0}, bf16[512]{0}, s32[512,1]{1,0}, s32[512,1]{1,0}, f32[512,64]{1,0}, s32[33423360,128]{1,0}, s32[33423360,128]{1,0} -> `out`: bf16[512,512]{1,0:T(8,128)(2,1)}, s32[512,128]{1,0:T(8,128)}, f32[512,1]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} |
| `gather_page_ids@512` | `vllm_torchtpu/kernels/deepseek_v4/core_attention/sparse_mla.py:115` | `null` / `[]` | `in`: s32[512,512]{1,0}, s32[512,512]{1,0} -> `out`: s32[512,512]{1,0:T(8,128)} |
| `delayed_post_pre_flat_jax@64` | `vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:501` | `null` / `[]` | `in`: bf16[64,5120]{1,0}, bf16[64,20480]{1,0}, f32[64,4]{1,0}, f32[64,16]{1,0}, bf16[20480,128]{1,0}, f32[64,4]{1,0} -> `out`: bf16[64,20480]{1,0:T(8,128)(2,1)}, f32[64,24]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)}, bf16[64,5120]{1,0:T(8,128)(2,1)} |
| `rope_quant@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `null` / `[]` | `in`: s32[512]{0}, bf16[512,32,128]{2,1,0}, f32[131072,64]{1,0} -> `out`: f8e4m3fn[512,32,128]{2,1,0:T(8,128)(4,1)}, f32[512,32]{1,0:T(8,128)} |
| `tpu_custom_call@512` | `vllm_torchtpu/kernels/deepseek_v4/mhc/post_kernel.py:103` | `null` / `[]` | `in`: bf16[512,5120]{1,0}, bf16[512,20480]{1,0}, f32[512,4]{1,0}, f32[512,16]{1,0} -> `out`: bf16[512,20480]{1,0:T(8,128)(2,1)} |
| `compress_rope_ratio2_t64_c256@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `null` / `[]` | `in`: s32[128]{0}, s32[2]{0}, s32[128]{0}, s32[2]{0}, bf16[64,5120]{1,0}, bf16[5120,1024]{1,0}, bf16[512]{0}, s32[64,1]{1,0}, s32[64,1]{1,0}, f32[64,64]{1,0}, s32[33423360,128]{1,0}, s32[33423360,128]{1,0} -> `out`: bf16[64,512]{1,0:T(8,128)(2,1)}, s32[64,128]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} |
| `qa_rope_t64@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `null` / `[]` | `in`: bf16[64,5120]{1,0}, f8e4m3fn[5120,1792]{1,0}, f32[1792]{0}, bf16[1280]{0}, bf16[512]{0}, f32[64,64]{1,0} -> `out`: bf16[64,1280]{1,0:T(8,128)(2,1)}, bf16[64,512]{1,0:T(8,128)(2,1)} |
| `tpu_custom_call@dspark` | `vllm_torchtpu/kernels/deepseek_v4/mhc/post_kernel.py:103` | `null` / `[]` | `in`: bf16[48,5120]{1,0}, bf16[48,20480]{1,0}, f32[48,4]{1,0}, f32[48,16]{1,0} -> `out`: bf16[48,20480]{1,0:T(8,128)(2,1)} |
| `moe_v2_combine_t512_k6_b64@512` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:3008` | `null` / `[]` | `in`: s32[3072]{0}, f32[3072]{0}, bf16[3456,40,128]{2,1,0} -> `out`: bf16[512,5120]{1,0:T(8,128)(2,1)} |
| `delayed_pre_flat_jax@64` | `vllm_torchtpu/models/deepseek_v41/experimental/common/mhc.py:254` | `null` / `[]` | `in`: bf16[64,20480]{1,0}, bf16[20480,128]{1,0}, f32[64,4]{1,0} -> `out`: f32[64,24]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)}, bf16[64,5120]{1,0:T(8,128)(2,1)} |
| `tpu_custom_call@64` | `vllm_torchtpu/kernels/deepseek_v4/mhc/post_kernel.py:103` | `null` / `[]` | `in`: bf16[64,5120]{1,0}, bf16[64,20480]{1,0}, f32[64,4]{1,0}, f32[64,16]{1,0} -> `out`: bf16[64,20480]{1,0:T(8,128)(2,1)} |
| `rope_quant@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `null` / `[]` | `in`: s32[64]{0}, bf16[64,32,128]{2,1,0}, f32[131072,64]{1,0} -> `out`: f8e4m3fn[64,32,128]{2,1,0:T(8,128)(4,1)}, f32[64,32]{1,0:T(8,128)} |
| `compress_rope_ratio1_t256_c256@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `null` / `[]` | `in`: bf16[512,5120]{1,0}, bf16[5120,512]{1,0}, bf16[512]{0}, s32[512,1]{1,0}, s32[512,1]{1,0}, f32[512,64]{1,0} -> `out`: bf16[512,512]{1,0:T(8,128)(2,1)}, s32[512,128]{1,0:T(8,128)}, f32[512,1]{1,0:T(8,128)} |
| `shard_map@dspark` | `vllm_torchtpu/kernels/fused_moe/v2/router_ops.py:103` | `null` / `[]` | `in`: f32[40,128]{1,0}, f32[40,128]{1,0} -> `out`: f32[40,3]{1,0:T(8,128)}, s32[40,3]{1,0:T(8,128)} |
| `qa_rope_t256_kv@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `null` / `[]` | `in`: bf16[512,5120]{1,0}, f8e4m3fn[5120,1792]{1,0}, f32[512]{0}, bf16[512]{0}, f32[512,64]{1,0} -> `out`: bf16[512,512]{1,0:T(8,128)(2,1)} |
| `rope@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `null` / `[]` | `in`: s32[512]{0}, bf16[512,128]{1,0}, f32[131072,64]{1,0} -> `out`: bf16[512,128]{1,0:T(8,128)(2,1)} |
| `write_packed_fp8_pages@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/cache.py:383` | `null` / `[]` | `in`: s32[513]{0}, s32[512]{0}, s32[33,512]{1,0}, s32[33423360,128]{1,0}, s32[33423360,128]{1,0} -> `out`: s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} |
| `compress_rope_ratio1_t64_c256@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/compress_rope.py:512` | `null` / `[]` | `in`: bf16[64,5120]{1,0}, bf16[5120,512]{1,0}, bf16[512]{0}, s32[64,1]{1,0}, s32[64,1]{1,0}, f32[64,64]{1,0} -> `out`: bf16[64,512]{1,0:T(8,128)(2,1)}, s32[64,128]{1,0:T(8,128)}, f32[64,1]{1,0:T(8,128)} |
| `qa_rope_t256_kv@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `null` / `[]` | `in`: bf16[512,5120]{1,0}, f8e4m3fn[5120,1792]{1,0}, f32[512]{0}, bf16[512]{0}, f32[512,64]{1,0} -> `out`: bf16[512,512]{1,0:T(8,128)(2,1)} |
| `tile_scatter@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/tile_scatter.py:148` | `null` / `[]` | `in`: s32[512]{0}, s32[512]{0}, s32[4177920]{0} -> `out`: s32[4177920]{0:T(1024)} |
| `rope@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/deepseek_v4/rope.py:491` | `null` / `[]` | `in`: s32[64]{0}, bf16[64,128]{1,0}, f32[131072,64]{1,0} -> `out`: bf16[64,128]{1,0:T(8,128)(2,1)} |
| `shard_map@64` | `vllm_torchtpu/kernels/fused_moe/v2/router_ops.py:103` | `null` / `[]` | `in`: f32[64,384]{1,0}, f32[64,384]{1,0} -> `out`: f32[64,6]{1,0:T(8,128)}, s32[64,6]{1,0:T(8,128)} |
| `qa_rope_t64_kv@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/attention_preprocessing/qa_rope.py:266` | `null` / `[]` | `in`: bf16[64,5120]{1,0}, f8e4m3fn[5120,1792]{1,0}, f32[512]{0}, bf16[512]{0}, f32[64,64]{1,0} -> `out`: bf16[64,512]{1,0:T(8,128)(2,1)} |
| `write_packed_fp8_pages@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/cache.py:383` | `null` / `[]` | `in`: s32[65]{0}, s32[64]{0}, s32[33,128]{1,0}, s32[33423360,128]{1,0}, s32[33423360,128]{1,0} -> `out`: s32[33423360,128]{1,0:T(8,128)}, s32[33423360,128]{1,0:T(8,128)} |
| `gather_page_ids@64` | `vllm_torchtpu/kernels/deepseek_v4/core_attention/sparse_mla.py:115` | `null` / `[]` | `in`: s32[64,512]{1,0}, s32[64,512]{1,0} -> `out`: s32[64,512]{1,0:T(8,128)} |
| `shard_map@512` | `vllm_torchtpu/kernels/fused_moe/v2/router_ops.py:103` | `null` / `[]` | `in`: f32[512,384]{1,0}, f32[512,384]{1,0} -> `out`: f32[512,6]{1,0:T(8,128)}, s32[512,6]{1,0:T(8,128)} |
| `extract_packed_suffix@64` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/packed_suffix.py:34` | `null` / `[]` | `in`: s32[1,3072]{1,0} -> `out`: s32[1,3072]{1,0:T(1,128)} |
| `indexer_sorted_fp8_prepare@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/index_selection/fp8/prepare.py:96` | `null` / `[]` | `in`: bf16[512,128]{1,0}, s32[512]{0}, s32[512]{0}, f32[512]{0} -> `out`: s32[512]{0:T(512)}, s32[33,512]{1,0:T(8,128)} |
| `extract_packed_suffix@512` | `vllm_torchtpu/models/deepseek_v41/experimental/kernels/packed_suffix.py:34` | `null` / `[]` | `in`: s32[1,24576]{1,0} -> `out`: s32[1,24576]{1,0:T(1,128)} |

### 6.2 Representative Top Fused Ops (`quantized_matmul` Dense FP8 & BF16 LM Head)

| Trace Name | HLO Op | `source` | Per-Call (`us`) | Measured Core HBM BW | `fusion` | `fused_with` |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `fusion.1800` (`dec64_L20_39`) | `convolution fusion` | `vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `81.9` | **154.9 GB/s** (`11.2%`) | `fused_computation.3520` | `broadcast, convert, convolution, multiply` |
| `add_convert_fusion.45` (`enc512_L1_13`) | `convolution fusion` | `vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `290.8` | **137.5 GB/s** (`9.9%`) | `fused_computation.45` | `add, broadcast, convert, convolution, multiply` |
| `fusion.250` (`enc512_L14_19`) | `convolution fusion` | `vllm_torchtpu/kernels/quantized_matmul/util.py:92` | `194.9` | **115.8 GB/s** (`8.4%`) | `fused_computation.474` | `broadcast, convert, convolution, multiply` |
| `fusion.156` (`dspark_3L` LM Head) | `convolution fusion` | `vllm/model_executor/layers/utils.py:91` | `527.6` | **1,264.8 GB/s** (`91.5%`) | `fused_computation.351` | `convert, convolution, multiply, rsqrt` |
| `fusion` (Main 64-tok LM Head) | `convolution fusion` | `vllm/model_executor/layers/utils.py:91` | `534.7` | **1,253.9 GB/s** (`90.7%`) | `fused_computation.2` | `convolution` (`bf16[64,5120]x[129280,5120]`) |

### 6.3 Top-30 HLO Ops — `decode_c16` (and identical `decode_c256/rank0`) (`total_self_time_ms_all_records = 16376.21 ms`, `top_level_records = 46,417`)

| Rank | Trace Name | HLO Op | `source` | Self Time % | Per-Call (`us`) | Occurrences (2 cores) | Program ID | Fusion / Fused With |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| 1 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.25` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.26% | 14365.9 | 26 | `4789410190713119350` | `null` / `[]` |
| 2 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.15` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.77% | 11272.3 | 26 | `4789410190713119350` | `null` / `[]` |
| 3 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.18` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.77% | 11261.3 | 26 | `4789410190713119350` | `null` / `[]` |
| 4 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.11` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.72% | 10961.0 | 26 | `3364643144112416117` | `null` / `[]` |
| 5 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.8` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.71% | 10888.6 | 26 | `3364643144112416117` | `null` / `[]` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.9` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.71% | 10860.4 | 26 | `3364643144112416117` | `null` / `[]` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.24` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.70% | 10852.3 | 26 | `4789410190713119350` | `null` / `[]` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.16` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.70% | 10790.1 | 26 | `4789410190713119350` | `null` / `[]` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.22` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.69% | 10788.3 | 26 | `4789410190713119350` | `null` / `[]` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.1` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.69% | 10777.7 | 26 | `17698330204967054788` | `null` / `[]` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.17` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.69% | 10774.8 | 26 | `4789410190713119350` | `null` / `[]` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.10` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.68% | 10673.1 | 26 | `3364643144112416117` | `null` / `[]` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.23` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.66% | 10588.5 | 26 | `4789410190713119350` | `null` / `[]` |
| 14 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.25` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.39% | 3373.5 | 68 | `359030110420883974` | `null` / `[]` |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.14` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.36% | 8680.0 | 26 | `4789410190713119350` | `null` / `[]` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.13` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.17% | 7475.6 | 26 | `4789410190713119350` | `null` / `[]` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.8` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.15% | 2803.0 | 68 | `6602177630299698624` | `null` / `[]` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.9` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.12% | 2719.1 | 68 | `6602177630299698624` | `null` / `[]` |
| 19 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.7` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.11% | 7095.1 | 26 | `3364643144112416117` | `null` / `[]` |
| 20 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.16` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.10% | 2668.0 | 68 | `359030110420883974` | `null` / `[]` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.1` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.07% | 2611.8 | 68 | `955084942923574859` | `null` / `[]` |
| 22 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.18` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.07% | 2595.9 | 68 | `359030110420883974` | `null` / `[]` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.24` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.06% | 2575.5 | 68 | `359030110420883974` | `null` / `[]` |
| 24 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.15` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.04% | 2523.7 | 68 | `359030110420883974` | `null` / `[]` |
| 25 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.22` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.03% | 2507.0 | 68 | `359030110420883974` | `null` / `[]` |
| 26 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.11` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.01% | 2467.0 | 68 | `6602177630299698624` | `null` / `[]` |
| 27 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.10` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.00% | 2421.8 | 68 | `6602177630299698624` | `null` / `[]` |
| 28 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.19` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.99% | 6332.9 | 26 | `4789410190713119350` | `null` / `[]` |
| 29 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.17` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.97% | 2368.8 | 68 | `359030110420883974` | `null` / `[]` |
| 30 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.13` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 0.97% | 2366.0 | 68 | `359030110420883974` | `null` / `[]` |

### 6.4 Top-30 HLO Ops — `prefill_32k` (`total_self_time_ms_all_records = 29283.12 ms`, `top_level_records = 34,951`)

| Rank | Trace Name | HLO Op | `source` | Self Time % | Per-Call (`us`) | Occurrences (2 cores) | Program ID | Fusion / Fused With |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| 1 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.18` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 3.04% | 11172.4 | 106 | `4789410190713119350` | `null` / `[]` |
| 2 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.25` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.83% | 10406.1 | 106 | `4789410190713119350` | `null` / `[]` |
| 3 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.8` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.59% | 9506.7 | 106 | `3364643144112416117` | `null` / `[]` |
| 4 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.11` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.49% | 9134.2 | 106 | `3364643144112416117` | `null` / `[]` |
| 5 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.24` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.46% | 9058.6 | 106 | `4789410190713119350` | `null` / `[]` |
| 6 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.7` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.40% | 8805.1 | 106 | `3364643144112416117` | `null` / `[]` |
| 7 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.23` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.38% | 8743.6 | 106 | `4789410190713119350` | `null` / `[]` |
| 8 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.15` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.38% | 8739.8 | 106 | `4789410190713119350` | `null` / `[]` |
| 9 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.1` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.33% | 8712.3 | 104 | `17698330204967054788` | `null` / `[]` |
| 10 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.9` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.30% | 8464.3 | 106 | `3364643144112416117` | `null` / `[]` |
| 11 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.16` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.27% | 8340.5 | 106 | `4789410190713119350` | `null` / `[]` |
| 12 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.10` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.27% | 8332.0 | 106 | `3364643144112416117` | `null` / `[]` |
| 13 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.13` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.22% | 8166.6 | 106 | `4789410190713119350` | `null` / `[]` |
| 14 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.22` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.16% | 7950.6 | 106 | `4789410190713119350` | `null` / `[]` |
| 15 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.17` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.11% | 7742.0 | 106 | `4789410190713119350` | `null` / `[]` |
| 16 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.14` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.10% | 7736.0 | 106 | `4789410190713119350` | `null` / `[]` |
| 17 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.19` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 2.01% | 7384.6 | 106 | `4789410190713119350` | `null` / `[]` |
| 18 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.6` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.90% | 6975.5 | 106 | `3364643144112416117` | `null` / `[]` |
| 19 | `all-gather.7` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1283:19` | 1.81% | 6665.0 | 106 | `4789410190713119350` | `null` / `[]` |
| 20 | `all-gather.1` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1283:19` | 1.81% | 6642.4 | 106 | `4789410190713119350` | `null` / `[]` |
| 21 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.21` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.73% | 6352.3 | 106 | `4789410190713119350` | `null` / `[]` |
| 22 | `all-gather` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1283:19` | 1.70% | 6231.1 | 106 | `3364643144112416117` | `null` / `[]` |
| 23 | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.20` | `custom-call` | `vllm_torchtpu/kernels/fused_moe/v2/kernel.py:2394:14` | 1.52% | 5598.4 | 106 | `4789410190713119350` | `null` / `[]` |
| 24 | `all_gather.5.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.24% | 901.9 | 104 | `17698330204967054788` | `null` / `[]` |
| 25 | `all_gather.67.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.23% | 857.1 | 106 | `4789410190713119350` | `null` / `[]` |
| 26 | `all_gather.25.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.23% | 856.9 | 106 | `3364643144112416117` | `null` / `[]` |
| 27 | `all_gather.55.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.23% | 856.4 | 106 | `4789410190713119350` | `null` / `[]` |
| 28 | `all_gather.53.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.23% | 854.5 | 106 | `4789410190713119350` | `null` / `[]` |
| 29 | `all_gather.59.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.23% | 853.9 | 106 | `4789410190713119350` | `null` / `[]` |
| 30 | `all_gather.77.refs_11_` | `all-gather` | `vllm_torchtpu/kernels/fused_moe/v2/layer.py:1254:14` | 0.23% | 853.8 | 106 | `4789410190713119350` | `null` / `[]` |

---

## 7. Ranked Remaining Headroom Levers (Inferred Root Causes & Actionable Next Steps)

### 7.1 `decode_c16` (and duplicate `decode_c256/rank0`; Ranked by 64-tok Decode Wall = `107.21 ms`)

| Rank | Kind | Share of Wall | % of Roofline | Target Op / Trace Name | Summary | Next Step |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | `recompilation-padding` | **30.03%** | N/A | — | Split-encoder L0–L19 omits `pred[64]` valid-token mask at `fused_moe/v2/layer.py:122`, routing all 64 padded tokens to ~20–24 experts (`46.89 ms` = `2,345 us/L` vs Dec64 `14.69 ms` = `735 us/L` on identical MLIR binary), wasting `~32.2 ms/step` (and `~178 ms` on 512-tok mixed; `~115 ms` on supp. `c256`). | Wire `valid_token_mask` (`pred[64]`/`pred[512]`) into all 3 split-encoder modules (`_forward_split_encoder -> fused_moe/v2/layer.py:122`) to match Decoder L20–L39. |
| 2 | `kernel-block` | **27.41%** | 23.2% | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.25` | Baseline active-token FP4 MoE (at Decoder's `735 us/L` = `29.39 ms` projected across 40L; `61.54 ms` = `57.4%` total incl. encoder padding bloat) sits `~4.8x` above v5p `6.09 ms` HBM SoL floor. Offline trace (`kernel.py:2394` not introspected). | Re-profile with `--xla_xprof_register_llo_debug_info=true`, optimize FP4->BF16 VPU unpack, remove `2304->2560`/`4608->5120` K/N padding, and tune `c128` tile size. |
| 3 | `kernel-block` | **12.23%** | 11.2% | `fusion.1800` | Emulated XLA `f8e4m3fn × f8e4m3fn` dense linears (`quantized_matmul/util.py:92`) take `13.11 ms/step` (`32.80 ms` on 512-tok mixed) at `116–169 GB/s/core` (`8%–12%` peak HBM BW vs `1,265 GB/s/core` BF16 LM Head). | Replace XLA `f8e4m3fn` matmuls with W8A16 Pallas FP8 (dequant-in-VMEM -> BF16 MXU, matching `qb_rope` `~1,330 GB/s/chip`) or native INT8 W8A8 (`918 TOP/s`) to reclaim `~9–10 ms/step`. |
| 4 | `kernel-block` | **6.49%** | N/A | `delayed_post_pre_flat_jax.46` | mHC/Sinkhorn takes `6.96 ms/step` (`6.08 ms` main 40L + `0.88 ms` DSpark 3L across `12,125` unfused XLA ops + `76x` Pallas calls), `~41x` above `0.17 ms` roofline. | Fuse the 20-iteration Sinkhorn loop (`mhc.py:77–88`) into a single Pallas VMEM kernel (`~5.5–6.0 ms/step` saved). |
| 5 | `exposed-collective` | **4.69%** | 82.6% | — | `43x` synchronous EP dispatch `all_gather` ops (`layer.py:1254`, `bf16[1024,40,128]`, `82.6 GB/s` ICI, `0%` overlap) take `5.03 ms/step` (`34.55 ms` on 512-tok mixed), inflated by 64-tok bucket padding. | Add smaller decode compile buckets (`[8, 16, 32, 64]`), switch EP dispatch `all_gather` to FP8 (halves ICI bytes), and overlap with shared expert. |
| 6 | `kernel-block` | **4.30%** | N/A | `csa2.8.x_ref` | CSA2/SWA Attention takes `4.61 ms/step` (`24.53 ms` on 512-tok mixed); `SWA_DIRECT_DMA` already keeps `publish_swa` `<0.03 ms/step`. | Profile `csa2` with LLO debug info and tune decode/512-tok KV-read tiling. |
| 7 | `load-imbalance` | **2.20%** | N/A | — | `43x` EP sync `all-gather` (`layer.py:1283`) takes `2.36 ms/step` (`9.66 ms` on 512-tok mixed) in cross-rank straggler wait. | Re-measure cross-rank EP imbalance after wiring `pred[T]` into split-encoder. |

### 7.2 `prefill_32k` (Ranked by Pure 20L CED Chunk Wall = `236.33 ms`, plus Mixed-Step 32K Stalls)

| Rank | Kind | Share of Wall | % of Roofline | Target Op / Trace Name | Summary | Next Step |
| ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| 1 | `kernel-block` | **69.08%** | 5.8% | `fused_ep_moe_v2_fp4w_silu_and_mul_with_clamp_g24_c128_nb2.18` | 20L Encoder FP4 MoE accounts for `163.25 ms/chunk` (`8,163 us/L`, `~17x` above v5p MXU SoL for 512 tok/chip), doubled by missing `pred[512]` masking on the 8 idle DP ranks (`c=8` on `DP=16`). | First wire `pred[512]` into split-encoder (`-70 to -80 ms/chunk` immediately at `c=8`); then capture LLO debug info, optimize FP4->BF16 unpack / tile size (`c128` -> larger prefill block / INT8 W8A8), and raise `mnbt` to `1024–2048`. |
| 2 | `exposed-collective` | **7.25%** | 92.1% | — | `20x` synchronous EP dispatch `all_gather` (`layer.py:1254`, `bf16[8192,40,128]`, `854.1 us/L` @ `92.1 GB/s` ICI) takes `17.13 ms/chunk` (`34.46 ms` in 40L mixed). | Quantize EP dispatch `all_gather` to FP8 (halves ICI bytes -> saves `~8.5 ms/chunk`) and overlap with shared expert. |
| 3 | `kernel-block` | **7.21%** | 9.8% | `fusion.250` | 20L emulated XLA Dense FP8 `quantized_matmul/util.py:92` takes `17.04 ms/chunk` (`32.80 ms` in 40L mixed) at `89–138 GB/s/core` (`6.5%–10%` peak HBM BW). | Replace with W8A16 Pallas FP8 or INT8 W8A8 (`918 TOP/s` on v5p) to save `~13–14 ms/chunk`. |
| 4 | `kernel-block` | **4.98%** | N/A | `csa2.19.x_ref` | 20L 512-tok CSA2/SWA Attention takes `11.77 ms/chunk` (`24.43 ms` in 40L mixed). | Profile with LLO debug info and tune 512-tok prefill KV-tile pipelining. |
| 5 | `load-imbalance` | **4.50%** *(18.2% mixed)* | N/A | — | On the 15 mixed prefill+decode steps, 32K encoder indexer latency (`~21–22 ms/L` at L2/L8/L14 on active 32K prefill ranks) stalls decoding ranks for `63.97–66.02 ms/step` (`14.6%–18.2%` of mixed wall) inside `all-gather.1`/`.7`/`` at `layer.py:1283`. | Accelerate 32K bucketed-topk gather/select ops (`indexer_select.py:68/78`, `indexer_fp8.py:494`) and avoid mixing 32K prefill with short decode across DP=16 ranks. |
| 6 | `kernel-block` | **2.31%** *(9.7% mixed)* | N/A | `convert_reduce_fusion.100` | 32K Bucketed Top-K Indexer takes `5.46 ms/chunk` in 20L CED, but jumps to `8.19 ms` in `dec64_L20_39` (`22.1%` of Decoder) and `32.18 ms` in `dec512_L20_39` (`28.2%` of Decoder; `42.29 ms` = `9.67%` of mixed wall) via `convert_reduce_fusion` + `gather_offload_async_done` + `gather_fusion`. | Fuse / Pallas-accelerate 32K score-gather + bucketed top-k selection (or offload more of the 32K top-k reduction to the 98.8%-idle SparseCores). |

---

## 8. Saved Raw Tool Outputs & Next-Capture Recommendations

All raw `xprof 2.24.4` JSON tool outputs (`get_overview`, `get_kpi_metrics`, `get_roofline_model`, `get_hlo_op_profile`, `get_top_hlo_ops`, `get_hlo_stats`, `get_kernel_stats`, `get_kernel_utilization`, `get_memory_profile`, `get_peak_allocations`, `get_step_trace`, `get_llo_analysis`, `create_events_db`, `events_db_info`, `events_db_top_ops`, `analyze_async_overlap`, plus `get_hlo_neighborhood` custom-call shapes and supplementary `decode_c256` rank inspections) are saved under:
- `xprof_artifacts/decode_c16/`
- `xprof_artifacts/decode_c256/`
- `xprof_artifacts/prefill_32k/`
- `xprof_artifacts/decode_c256_extra/`
- `xprof_artifacts/hlo_details/custom_call_shapes.json`
- `xprof_artifacts/profiling_result.json`

**Next-Capture Recommendations:**
1. **Re-capture `decode_c256` cleanly** (confirm `POST /start_profile` returns HTTP 200 and `completed_reqs > 0` before downloading, so `decode_c256/` does not carry stale `decode_c16` files).
2. **Register compile-time LLO debug info** by setting `LIBTPU_INIT_ARGS="--xla_xprof_register_llo_debug_info=true"` strictly before `import jax` (and **do NOT** enable `--xla_xprof_enable_custom_call_tracing`), plus `tpu_perf_counters=True` if measured hardware MXU utilization is desired on the next run after fixing split-encoder `pred[T]` masking.
