# Engineering Appendix: DeepSeek-V4.1-Flash-1214 on Cloud TPU

Complete optimization progression, analytic roofline floors, XProf profiling breakdowns, what worked vs. what did not, methodological caveats, and replicate variance for `deepseek-ai/DeepSeek-V4.1-Flash-1214` on Cloud TPU `v7x-8`.

---

## 1. Analytic Roofline Speed-of-Light (TPU v7x-8)

Full modeled report: [results/v7x-8/tpu-agent-suite/roofline/deepseek_v41_flash_v7x8_roofline.md](results/v7x-8/tpu-agent-suite/roofline/deepseek_v41_flash_v7x8_roofline.md)

| Hardware / Model Constant (`tpu7x-8`, `2x2x2`) | Per Logical Device (`1` TensorCore) | Per Physical Chip (`2` TensorCores) | Full Slice (`8` Chips / `16` Devices) |
|---|---:|---:|---:|
| Peak FP8 MXU (`F8E4M3FN × F8E4M3FN`) | `2,307.0 TFLOP/s` | `4,614.0 TFLOP/s` | `36,912 TFLOP/s` |
| Peak BF16 MXU | `1,153.5 TFLOP/s` | `2,307.0 TFLOP/s` | `18,456 TFLOP/s` |
| HBM Capacity / Bandwidth | `96 GiB` / `3,690 GB/s` | `192 GiB` / `7,380 GB/s` | `1,536 GiB` / `59,040 GB/s` |
| Inter-Chip ICI / Intra-Chip D2D | `100 GB/s` 1-way/link (`50 GB/s` eff./dev); `600 GB/s` D2D | `1,200 GB/s` bidi (6 copper links, no OCS wraparound) | 3D copper mesh |
| Weight Footprint (`DP=16/EP=16`, MXFP4 MoE + FP8 dense) | `26.20 GiB` (24 local experts) | `52.40 GiB` | `419.2 GiB` (`929.9 GiB` KV pool @ 92%) |
| FP4 W4A8 MoE Critical Group Size (`T_ep_crit`) | `625.2 tok/dev` | — | `10,003 tokens` |

**Key Roofline Findings (Modeled SoL vs. Measured):**
- **Decode (`b=1..512`, FP8 KV):** Strictly HBM+ICI bound across all batch sizes because TPU `v7x`'s native `2,307 TFLOP/s` FP8 MXU raises the W4A8 MoE ridge to `10,003` tokens (`625.2` tok/device). Modeled SoL floor for `1K/960` is `31,283 tok/s` (`k=1`, `b=256`), `55,769 tok/s` (`k=1`, `b=512`), and `102,780 tok/s` (`k=5, tau=3.5`, `b=512`; scaling to `126,275 tok/s` at the measured synthetic-prompt `tau=4.30`). Measured `vllm-torchtpu` single-wave `c=512` throughput (`29,719.8 tok/s` single, `30,613.1 tok/s` peak) reaches **`53.3%`** single (`54.9%` peak) of `k=1` SoL, **`28.9%–29.8%`** of `tau=3.5` `k=5` SoL, and **`23.5%`** of matched `tau=4.30` `k=5` SoL.
- **Long-Context Prefill (`mnbt=2048`):** Native FP8 MXU flips prefill to **collective-bound (`58.3%–59.3%` ICI/D2D, `26.1%–27.3%` MXU, `13.5%–13.8%` HBM)**. Modeled 20L CED SoL TTFT is `1,057.6 ms` (`32K`), `2,126.4 ms` (`64K`), and `4,304.1 ms` (`128K`). Measured `vllm-torchtpu` Optimized achieves `2,400 ms` active chunk time at `32K` (`2.27×` of idealized SoL) and end-to-end median TTFT of `3,483 ms` (`32K`, **`3.29×`** SoL), `5,250 ms` (`64K`, **`2.47×`** SoL), and `9,880 ms` (`128K`, **`2.30×`** SoL).

---

## 2. `vllm-torchtpu` Optimization Progression (TPU v7x-8)

All runs used `docker.io/vllm/vllm-torchtpu:nightly-20261217-3931756-v0.34.0` with `vllm-torchtpu` branch `forge/n7ppbnvn/dsv41-28-register` on `PYTHONPATH`, `DP=16/EP=16`, `--kv-cache-dtype fp8`, `0` failed requests.

| Configuration | Configuration Delta | `512/256 c=1` | `1K/960 c=64` | `1K/960 c=256` | `1K/960 c=512` (1-wave) | `32K c=1` TTFT | `128K c=1` TTFT | `32K p30.4k c=32` | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (40L Cold)** (`baseline-full-cold`) | `--execution full` (40L), no PC, `k=1`, Gloo L14 Engram, buckets `[16,64,512,2048]` | `58.0` (`15.95ms`) | `3,061.4` | `9,768.6` | `14,845.7` | `5,060 ms` | `19,473 ms` | `281.2` *(cold)* | Baseline (`gsm8k 93.5%`, Needle `4/4`) |
| **CED + DSpark `K=5` (no PC)** (`ced-dspark-k5`) | + `--execution ced` (20L encoder) + DSpark `K=5` + host-local `/dev/shm` Engram (no PC) | **`259.7`** (`3.15ms`) | `4,725.3` | `7,944.7` | `26,081.3` | **`3,426 ms`** | `9,980 ms` | — *(no PC)* | **Win:** `4.48×` `c=1`, `1.76×` `c=512`, `1.95×` lower `128K` TTFT *(no separate accuracy run)* |
| **Optimized (CED + DSpark + PC)** (`optimized-ced-dspark-pc`) | + `--enable-prefix-caching --swa-bounded-replay` + `TPU_FP8_LINEAR_W8A16_MAX_ROWS=64` + buckets `[16,32,96,192,288,2048]` | `235.4` (`3.27ms`) | `5,250.3` | `7,400.9` | **`29,719.8`** (`10.54ms`) | `3,483 ms` | **`9,880 ms`** | **`1,508.7`** (`532ms`) | **Selected Champion:** `2.00×` `c=512` (`1.92×` `n=3`), `3.21×` pure PC (`5.37×` vs. baseline cold), `gsm8k 91.5%`, Needle `4/4` |
| **Ablation: Bucket-128 + SC Offload** (`ablation-sc-offload-b128`) | + bucket `128` + `TPU_FP8_LINEAR_W8A16_MAX_ROWS=128` + SparseCore decode collective offload | `234.8` (`3.48ms`) | **`6,780.6`** (`8.75ms`) | `8,241.3` (`29.76ms`) | `25,703.6` (`10.36ms`) | `3,480 ms` | **`9,780 ms`** | `1,458.8` (`520ms`) | **Mixed (within noise at `c=512`):** `+29.1%` at `c=64` & `+11.4%` at `c=256`; `c=512` is `-1.03 SD` vs. Optimized `n=3` mean (`28,573.6 ± 2,794.8`) with faster median TTFT/TPOT *(no separate accuracy run)* |

### What Worked vs. What Did Not Work in `vllm-torchtpu` (XProf Verified)

Full XProf reports (against full-slice 16/16 baseline):
- Baseline (40L Cold): [vllm_v7x8_baseline_full_cold_xprof.md](results/v7x-8/tpu-agent-suite/diagnostics/vllm_v7x8_baseline_full_cold_xprof.md)
- Optimized (CED + DSpark + PC): [vllm_v7x8_optimized_ced_dspark_xprof.md](results/v7x-8/tpu-agent-suite/diagnostics/vllm_v7x8_optimized_ced_dspark_xprof.md)

- **Worked — Host-local `/dev/shm` Engram + Split-Encoder Async Overlap:** Eliminated `gloo:all_gather` / `gloo:all_to_all` completely (`0` calls across all 3 phases vs. `4.72–26.79 ms` TPU stalls in Baseline). Active host/idle gap fell **`-99.7%`** in `prefill_32k` (`28.98 → 0.083 ms`, `99.95%` active duty cycle) and **`-71.1%`** in `decode_c256` (`6.72 → 1.94 ms`), while freeing **`8.2 GiB/device`** of HBM (`85.2 → 77.0 GiB`).
- **Worked — 20L CED Prefill & DSpark `K=5`:** Cut pure 2048-token prefill chunk time **`2.20×`** (`329.43 → 150.02 ms/chunk`) by skipping L20–39 during prefill (`0` 2048-token Decoder runs). In `decode_c16`, DSpark `K=5` reached `tau = 3.574` tokens/step, improving effective per-token decode time **`3.28×`** wall (`20.085 → 6.12 ms/tok`) and **`2.90×`** active (`17.773 → 6.12 ms/tok`).
- **Did NOT Help — `TPU_FP8_LINEAR_W8A16_MAX_ROWS=64`:** Against the archived 16/16 full-slice baseline, bucket-16 dynamic activation quantization (`quantized_matmul/util.py`) was already only `0.028 ms/step` and edged to `0.039 ms/step` in Optimized (total dense FP8 `0.801 → 0.859 ms/step`). This flag was neutral on `v7x-8`; the measured gains came from host-local Engram, 20L CED, DSpark `K=5`, and bucket tuning.
- **Diagnosed Multi-Wave DSpark Collapse (`c=256` & `c=64`):** XProf `ModelForward` traces showed that in multi-wave `decode_c256`, DSpark acceptance collapsed to `tau = 1.000` (`0%` accept across `177–179` steps on traced ranks; `0.11–0.13` across the full `c=256` benchmark) AND `--swa-bounded-replay` inflated Encoder L0–19 `fused_ep_moe_v2` **`2.10×`** relative to Decoder L20–39 (`7.83 vs. 3.74 ms`, `+4.09 ms/step`) while `14–16 reqs/rank` overflowed bucket `96` into bucket `192`. Adding bucket `128` + SC offload recovered `+29.1%` at `c=64` and `+11.4%` at `c=256`.

---

## 3. `sglang-torchtpu` Optimization Progression (TPU v7x-8)

All runs used `docker.io/lmsysorg/sglang:nightly-dev-tpu-20261230-9f14796`, `2 × (TP=8/attn_dp=8/EP=8)` replicas across the 2 hosts (`8` chips / `16` TensorCores total), `--kv-cache-dtype bfloat16`, fronted by `prefix_router.py --mode least_inflight` (`host0 / host1` generated-token ratio `1.005–1.013` across all suites), `0` failed requests.

| Configuration | Configuration Delta | `512/256 c=1` | `1K/960 c=64` | `1K/960 c=256` | `1K/960 c=512` (1-wave) | `32K c=1` TTFT | `128K c=1` TTFT | `32K p30.4k c=32` | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (Cold)** (`baseline-cold`) | Radix off, `k=1`, non-fused EP MoE (`gmm_v2` + two-level all-reduce) | `47.1` (`19.58ms`) | `2,554.6` | `7,637.5` | `10,881.4` | `8,163 ms` | `32,303 ms` | `352.1` *(cold)* | Baseline (`gsm8k 91.5%`, Needle `4/4`) |
| **Radix + SWA Replay** (`radix-swa-replay`) | + RadixAttention + `--enable-encoder-swa-bounded-replay` | `47.3` (`19.51ms`) | `2,532.3` | `7,517.9` | `10,943.0` | `9,140 ms` | `35,978 ms` | `1,047.5` (`1,559ms`) | **Win on PC:** `3.17×` tok/s & `9.10×` lower TTFT within-config (`2.98×` / `8.19×` vs. Baseline cold); pre-opt XProf |
| **DSpark `K=5`** (`dspark-k5`) | + `--speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enable-prefill-delayer` | `80.7` (`10.24ms`) | `4,522.4` | `10,759.5` | `11,627.3` | `9,229 ms` | `36,253 ms` | `1,146.5` (`1,612ms`) | **Win:** `1.71×` `c=1`, `1.79×` `c=64`, `1.43×` `c=256` *(no separate accuracy run)* |
| **Optimized (Fused EP + DSpark)** (`optimized-fused-ep-dspark`) | + `push_fused_moe` FP4 (`SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=auto` + `SGLANG_SHARED_EXPERT_TP1=1` + SC/RDMA `LIBTPU_INIT_ARGS`) + VMEM/SC/DSA/FP8/logits flags | **`126.0`** (`6.00ms`) | **`6,475.0`** (`7.00ms`) | **`16,124.1`** (`11.96ms`) | **`21,936.1`** (`14.73ms`) | **`4,823 ms`** | **`18,725 ms`** | **`1,817.0`** (`1,058ms`) | **Selected Champion:** `2.67×` `c=1`, `2.02×` `c=512`, `3.96×` pure PC (`5.16×` vs. Baseline cold), `gsm8k 90.5%`, Needle `4/4` |

### XProf Root Cause & Verified Optimization Impact (`sglang-torchtpu`)

Full XProf reports:
- Pre-optimization (Radix + SWA Replay): [sglang_v7x8_radix_swa_xprof.md](results/v7x-8/tpu-agent-suite/diagnostics/sglang_v7x8_radix_swa_xprof.md)
- Post-optimization (Fused EP + DSpark): [sglang_v7x8_optimized_fused_ep_xprof.md](results/v7x-8/tpu-agent-suite/diagnostics/sglang_v7x8_optimized_fused_ep_xprof.md)

**Pre-optimization XProf diagnosed:**
- Non-fused EP MoE (`twolevel_allreduce` + `all-gather` + `gmm_v2` + SparseCore gather/sort + replicated routing) accounted for **`51.7%`** (`8.32 ms` of `16.21 ms/step`) of active decode time and **`55.35%`** (`148.07 ms` of `270.1 ms/chunk`) of active 32K prefill time (`86.92 ms/chunk` in blocking collectives alone).
- Note on pre-opt `decode_c256` trace: that file was truncated by `1.46 MiB` during transfer (`decode_c16` and `prefill_32k` were byte-exact); all three post-opt device traces (`decode_c16`, `decode_c256`, `prefill_32k`, `447–675 MiB` each) were transferred with full byte integrity.

**Post-optimization XProf verified:**
- **Target blocking collectives eliminated (`0.00 ms`):** `push_fused_moe` + `SGLANG_SHARED_EXPERT_TP1=1` + `multicore_remote_dma` eliminated 100% of the target model's 40 blocking `twolevel_allreduce` and 40 `all-gather` ops, cutting prefill MoE+EP **`2.46×`** (`148.07 → 60.25 ms/chunk`) and steady 1024-token prefill chunk time **`1.58×`** (`270.1 → 171.34 ms` avg; `175.14 ms` steady chunks 2–8).
- **Duty cycle, MXU, and HBM gains:** Whole-capture TPU duty cycle rose **`47.1% → 71.9%`** (`decode_c16`), **`84.7%`** (`decode_c256`), and **`78.1% → 85.7%`** (`prefill_32k`); hardware-counter MXU rose **`2.23% → 4.91%`** (`decode_c16`), **`9.48%`** (`decode_c256`), and **`7.72% → 9.83%`** (`prefill_32k`); peak HBM dropped **`88.4 → 85.12 GiB`** with heap fragmentation falling **`92.1% → 20.0%`** (`18.14%` in `decode_c256`).
- **Which flags did NOT fire / remaining bottlenecks:**
  1. Speculative host-critical-path sync gaps (`9.81 ms/cycle` = `30.2%` of `32.46 ms` wall cycle in `decode_c16`; `15.44 ms/cycle` = `19.1%` in `decode_c256` plus two `54.8/64.8 ms` `tf_tt_compile` cache misses on `bs=48` entry).
  2. `SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM=1` did not remove TensorCore HBM random gathers (`attention_backend.py:1088` + `paged_swa.py`), which became the #1 on-device cost in `bs=48` verify (`28.87%` active; `16.97%` in `bs=8` verify; `17.66%` in prefill).
  3. `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1` did not fire on any op (`M=40/48/288`), leaving `6.1%–11.7%` in XLA FP8 dense linears; `selection.py:64` TC `gather_fusion` (`8.11%` prefill, `6.70%` `bs=48` verify); mHC Sinkhorn (`7.9%–10.6%` active); `4×` redundant `cos_sin_cache` layout-mismatch copies (`1.38 ms/cycle`); and dual unsharded 129K LM heads (`0.99–1.11 ms/cycle`).

---

## 4. Complete Replicate Variance (`n=3`) & Methodology Notes

All 8 archived `vllm-torchtpu` `n=3` replicates (`rep1` = suite run + `rep2/rep3` on the same server, matching `num_requests`) and all 3 archived `sglang-torchtpu` `n=3` replicates (standalone runs on the same server):

| Engine & Configuration | Case (`num_requests` in reps) | Replicate Values (`output tok/s`) | Mean ± SD (`tok/s`) | CV | Mean TTFT p50 | Mean TPOT p50 |
|---|---|---|---:|---:|---:|---:|
| `vllm-torchtpu` Optimized | `512/256 c=1` (`n=8`) | `235.4`, `254.0`, `245.2` | **`244.9 ± 9.3`** | `3.8%` | `186.1 ms` | `3.23 ms` |
| `vllm-torchtpu` Optimized | `512/256 c=64` (`n=192`) | `2,736.2`, `2,717.7`, `1,987.5` | `2,480.5 ± 427.0` | `17.2%` | `489.9 ms` | `22.49 ms` |
| `vllm-torchtpu` Optimized | `512/256 c=256` (`n=512`) | `3,573.3`, `4,515.0`, `4,422.9` | `4,170.4 ± 519.1` | `12.4%` | `592.1 ms` | `57.60 ms` |
| `vllm-torchtpu` Optimized | `1K/960 c=512` (`n=512`, 1-wave) | `29,719.8`, `25,387.9`, `30,613.1` | **`28,573.6 ± 2,794.8`** | `9.8%` | `2,346.4 ms` | `10.58 ms` |
| `vllm-torchtpu` Optimized | `32K/256 c=1` (`n=8`) | `39.9`, `68.7`, `67.7` | `58.8 ± 16.3` | `27.8%` | `2,993.3 ms` | `4.06 ms` |
| `vllm-torchtpu` Optimized | `32K/256 c=32` (`n=64`, cold) | `444.7`, `555.8`, `524.1` | `508.2 ± 57.2` | `11.3%` | `3,807.6 ms` | `44.73 ms` |
| `vllm-torchtpu` Optimized | `32K p30.4k hr100 c=32` (`n=64`) | `1,508.7`, `1,338.6`, `1,655.8` | **`1,501.0 ± 158.7`** | `10.6%` | `527.5 ms` | `16.34 ms` |
| `vllm-torchtpu` Optimized | `64K p51.2k hr100 c=16` (`n=32`) | `547.8`, `733.3`, `651.7` | `644.3 ± 93.0` | `14.4%` | `1,414.5 ms` | `16.53 ms` |
| `sglang-torchtpu` Optimized | `512/256 c=1` *(separate `n=16` vs. suite `n=8`)* | `119.9`, `116.9`, `132.8` | `123.2 ± 8.4` | `6.8%` | `253.5 ms` | `6.70 ms` |
| `sglang-torchtpu` Optimized | `1K/960 c=512` *(separate `n=1024` 2-wave vs. suite `n=512`)* | `21,384.3`, `21,211.8`, `21,943.3` | **`21,513.1 ± 382.4`** | `1.8%` | `1,232.8 ms` | `18.20 ms` |
| `sglang-torchtpu` Optimized | `32K p30.4k hr100 c=32` *(4-req warmup vs. suite 16-req)* | `1,114.7`, `1,170.5`, `1,170.0` | `1,151.7 ± 32.1` | `2.8%` | `1,369.7 ms` | `10.48 ms` |

**Methodological Notes:**
- **vLLM multi-wave variance:** On `512/256 c=64` (`n=192`, 3 waves), vLLM's DSpark acceptance varied stochastically across replicates (`0.668`, `0.215`, `0.096`), driving `17.2%` CV. On `32K/256 c=1`, `rep1` included an `18.04s` cold outlier (`27.8%` CV). On `32K/256 c=32` cold, vLLM's `n=3` mean (`508.2 ± 57.2 tok/s`) exceeds SGLang's single run (`466.2 tok/s`) by `+9.0%`, reversing the single-run `+4.8%` SGLang edge.
- **SGLang replicate protocol differences:** SGLang's standalone replicate runs used `2×` `num_requests` on `c=1` (`16` vs. `8`) and `c=512` (`1024` 2-wave vs. `512` 1-wave), and `warmup_requests=4` (vs. `warmup_requests=16` in `scripts/run_dsv41_suite.py` for `prefix_sweep`, which warmed all `16` DP ranks across the 2 hosts and reached `1,817.0 tok/s`).
- **Synthetic-prompt DSpark caveat:** `scripts/benchmark_serving.py` generates prompts from a 128-word vocabulary with `temperature=0.0` and `--ignore-eos`, causing repetitive output loops that elevate DSpark acceptance above natural-language workloads. `sglang-torchtpu`'s `server_spec_accept_rate` was not exported in Prometheus scrape output (`null` in raw JSONs).
- **Accuracy harness notes:** `gsm8k` (`n=200`, 5-shot) ran `lm_eval 0.5.0.dev1` with `max_gen_toks=512` on `vllm-torchtpu` vs. `lm_eval 0.4.13` with `max_gen_toks=1024` on `sglang-torchtpu`. `scripts/run_needle_eval.py` ran `32K`, `64K`, `96K`, and `120K` (`30.9K–116.0K` actual tokens) sequentially with shared filler text and no prefix-cache flush between lengths, so optimized `vllm-torchtpu`'s `120K` probe (`5.56s`) completed faster than its `96K` probe (`7.88s`).

---

## 5. Raw Artifacts & Reproducibility Index

- **vLLM raw JSONs, accuracy & replicates:** [results/v7x-8/vllm-torchtpu/](results/v7x-8/vllm-torchtpu/)
- **SGLang raw JSONs, accuracy & replicates:** [results/v7x-8/sglang-torchtpu/](results/v7x-8/sglang-torchtpu/)
- **Analytic roofline model:** [results/v7x-8/tpu-agent-suite/roofline/](results/v7x-8/tpu-agent-suite/roofline/)
- **XProf diagnostic reports:** [results/v7x-8/tpu-agent-suite/diagnostics/](results/v7x-8/tpu-agent-suite/diagnostics/)
- **Sanitized GKE manifests:** [manifests/v7x-8/](manifests/v7x-8/)
- **Benchmark, table & chart scripts:** [scripts/](scripts/)
