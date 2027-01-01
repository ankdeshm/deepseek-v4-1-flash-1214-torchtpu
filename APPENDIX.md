# Engineering Appendix: DeepSeek-V4.1-Flash-1214 on Cloud TPU

Complete optimization progression, analytic roofline floors, XProf profiling breakdowns, what worked vs. what did not, methodological caveats, and replicate variance for `deepseek-ai/DeepSeek-V4.1-Flash-1214` across Cloud TPU `v7x-8`, `v5p-16`, and `v7x-16`.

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

**Key Roofline Findings (Modeled SoL vs. Measured on `v7x-8`):**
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

### What Worked vs. What Did Not Work in `vllm-torchtpu` (TPU v7x-8, XProf Verified)

Full XProf reports:
- Baseline (40L Cold): [vllm_v7x8_baseline_full_cold_xprof.md](results/v7x-8/tpu-agent-suite/diagnostics/vllm_v7x8_baseline_full_cold_xprof.md)
- Optimized (CED + DSpark + PC): [vllm_v7x8_optimized_ced_dspark_xprof.md](results/v7x-8/tpu-agent-suite/diagnostics/vllm_v7x8_optimized_ced_dspark_xprof.md)

- **Worked — Host-local `/dev/shm` Engram + Split-Encoder Async Overlap:** Eliminated `gloo:all_gather` / `gloo:all_to_all` completely (`0` calls across all 3 phases vs. `4.72–26.79 ms` TPU stalls in Baseline). Active host/idle gap fell **`-99.7%`** in `prefill_32k` (`28.98 → 0.083 ms`, `99.95%` active duty cycle) and **`-71.1%`** in `decode_c256` (`6.72 → 1.94 ms`), while freeing **`8.2 GiB/device`** of HBM (`85.2 → 77.0 GiB`).
- **Worked — 20L CED Prefill & DSpark `K=5`:** Cut pure 2048-token prefill chunk time **`2.20×`** (`329.43 → 150.02 ms/chunk`) by skipping L20–39 during prefill (`0` 2048-token Decoder runs). In `decode_c16`, DSpark `K=5` reached `tau = 3.574` tokens/step, improving effective per-token decode time **`3.28×`** wall (`20.085 → 6.12 ms/tok`) and **`2.90×`** active (`17.773 → 6.12 ms/tok`).
- **Did NOT Help — `TPU_FP8_LINEAR_W8A16_MAX_ROWS=64`:** Dynamic activation quantization was already only `0.028 ms/step` and edged to `0.039 ms/step` in Optimized (total dense FP8 `0.801 → 0.859 ms/step`). This flag was neutral on `v7x-8`.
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

### XProf Root Cause & Verified Optimization Impact (`sglang-torchtpu`, TPU v7x-8)

Full XProf reports:
- Pre-optimization (Radix + SWA Replay): [sglang_v7x8_radix_swa_xprof.md](results/v7x-8/tpu-agent-suite/diagnostics/sglang_v7x8_radix_swa_xprof.md)
- Post-optimization (Fused EP + DSpark): [sglang_v7x8_optimized_fused_ep_xprof.md](results/v7x-8/tpu-agent-suite/diagnostics/sglang_v7x8_optimized_fused_ep_xprof.md)

- **Target blocking collectives eliminated (`0.00 ms`):** `push_fused_moe` + `SGLANG_SHARED_EXPERT_TP1=1` + `multicore_remote_dma` eliminated 100% of the target model's 40 blocking `twolevel_allreduce` and 40 `all-gather` ops, cutting prefill MoE+EP **`2.46×`** (`148.07 → 60.25 ms/chunk`) and steady 1024-token prefill chunk time **`1.58×`** (`270.1 → 171.34 ms` avg; `175.14 ms` steady chunks 2–8). Note: pre-opt `decode_c256` was truncated by `1.46 MiB` during transfer; all three post-opt device traces were byte-complete.
- **Duty cycle, MXU, and HBM gains:** Whole-capture TPU duty cycle rose **`47.1% → 71.9%`** (`decode_c16`), **`84.7%`** (`decode_c256`), and **`78.1% → 85.7%`** (`prefill_32k`); hardware MXU rose **`2.23% → 4.91%`** (`decode_c16`), **`9.48%`** (`decode_c256`), and **`7.72% → 9.83%`** (`prefill_32k`); peak HBM dropped **`88.4 → 85.12 GiB`** with heap fragmentation falling **`92.1% → 20.0%`**.
- **Flags that did NOT fire / remaining headroom:** `SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM=1` did not remove TensorCore HBM random gathers (`28.87%` active in `bs=48` verify); `SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1` did not fire on any op (`M=40/48/288`); speculative host sync gaps consumed `9.81 ms/cycle` (`30.2%`) in `decode_c16` and `15.44 ms/cycle` (`19.1%`) in `decode_c256`.

---

## 4. TPU v7x-8 Replicate Variance (`n=3`) & Methodology Notes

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

- **vLLM multi-wave variance:** On `512/256 c=64`, DSpark acceptance varied stochastically across replicates (`0.668`, `0.215`, `0.096`, CV `17.2%`). On `32K/256 c=1`, `rep1` included an `18.04s` cold outlier (CV `27.8%`). On `32K/256 c=32` cold, vLLM's `n=3` mean (`508.2 ± 57.2 tok/s`) exceeds SGLang's single run (`466.2 tok/s`) by `+9.0%`.
- **SGLang replicate protocol differences:** Standalone replicates used `2×` `num_requests` on `c=1` (`16` vs. `8`) and `c=512` (`1024` 2-wave vs. `512` 1-wave), and `warmup_requests=4` (vs. `16` in `prefix_sweep`, which warmed all `16` DP ranks and reached `1,817.0 tok/s`).

---

## 5. Analytic Roofline Speed-of-Light (TPU v5p-16)

Full modeled report: [results/v5p-16/tpu-agent-suite/roofline/deepseek_v41_flash_v5p_roofline.md](results/v5p-16/tpu-agent-suite/roofline/deepseek_v41_flash_v5p_roofline.md)

| Hardware / Model Constant (`v5p-16`, `2x2x4`, Megacore) | Per Physical Chip (`1` Logical Device) | Full Slice (`16` Chips / `4` Hosts) |
|---|---:|---:|
| Peak BF16 / FP8 MXU Compute | `459.0 TFLOP/s` (no 2× FP8/FP4 MXU) | `7,344 TFLOP/s` |
| Peak INT8 MXU Compute | **`918.0 TOP/s`** (`2×` BF16/FP8) | **`14,688 TOP/s`** |
| User-Allocatable HBM Capacity / Bandwidth | `95 GiB` / `2,765 GB/s` | `1,520 GiB` / `44,240 GB/s` |
| Inter-Chip ICI Mesh (`2x2x4` sub-cube, no wraparound) | `1,200 GB/s` bidi (`100 GB/s` 1-way/link) | 3D non-wraparound mesh (`lanes = 1`) |
| Weight Footprint (`DP=16/EP=16`, MXFP4 MoE + FP8 dense) | `26.28 GiB` (`15.85 GiB` MoE + `10.03 GiB` non-MoE + `0.40 GiB` DSpark) | `420.5 GiB` (`883.5 GiB` eff. KV @ 90%) |
| FP4 MoE Critical Group Size (`T_ep_crit`, 459 TFLOP/s) | `166.0 tok/chip` | `2,656 tokens` |

**Key Roofline Findings (Modeled SoL vs. Measured on `v5p-16` `DP=16/EP=16`):**
- **Why INT8 W8A8 doubles effective MXU headroom on `v5p`:** Unlike TPU `v7x`, TPU `v5p` provides **no native 2× FP8 or FP4 MXU acceleration** (`459 TFLOP/s`), whereas native INT8 runs at **`918 TOP/s`** (`2×`). Load-time requantizing FP8 dense and MXFP4 MoE weights to `torch.int8` removes software VPU FP4/FP8 dequantization overhead and unlocks `918 TOP/s` MXU compute while fitting inside 95 GiB/chip HBM.
- **Decode SoL (`DP=16/EP=16`, FP8 KV):** Strictly HBM-bound through `b=256` (`10.83–10.93 ms` step = `23,427–23,636 tok/s` at `k=1`; `16.62–16.95 ms` step = `52,859–53,897 tok/s` at `k=5, tau=3.5`). At `b=512`, `k=1` SoL is `12.30 ms` (`41,625 tok/s`) and `k=5, tau=3.5` SoL is `25.15 ms` (`71,256 tok/s`). Measured `sglang-torchtpu` Optimized (`6,637.9 tok/s` single, `6,688.8` `n=3` at `1K/960 c=512`) reaches **`16.0%–16.1%`** of idealized `k=1` SoL (`9.4%` of `k=5, tau=3.5` SoL); `vllm-torchtpu` Optimized (`3,497.0` single, `3,718.4` `n=3`) reaches **`8.4%–8.9%`** of `k=1` SoL (`5.2%` of `k=5` SoL), with XProf proving the remaining gap stems from exposed `2x2x4` non-wraparound EP collectives, host sync gaps, and (in vLLM) unmasked split-encoder MoE padding.
- **Prefill SoL (`DP=16/EP=16`, `mnbt=2048`):** Modeled 20L CED SoL is `2,156.8 ms` (`32K`) and `4,326.0 ms` (`64K`) — `57%` MXU + `34%` collective + `9%` HBM (40L full-stack SoL is `4,330.8 ms` at `32K` and `8,702.7 ms` at `64K`). Measured `vllm-torchtpu` 20L CED cold TTFT (`18.50s` `32K`, `35.78s` `64K`, `71.20s` `128K`) is `8.3×–8.6×` above idealized SoL (largely due to the `11.5×–13.5×` split-encoder `pred[T]` MoE padding bug diagnosed below).

---

## 6. `sglang-torchtpu` Optimization Progression (TPU v5p-16)

All 7 configurations ran on `docker.io/lmsysorg/sglang:nightly-dev-tpu-20261225-b502d91`, `DP=16/EP=16`, `--kv-cache-dtype bfloat16`, `0` failed requests, starting with [patches/apply_sglang_dsv41_v5p_compat.py](patches/apply_sglang_dsv41_v5p_compat.py) (clamping `vmem_limit_bytes` to TPU v5p's 64 MiB VMEM and adding a VPU Top-K fallback where v7x 16-lane SparseCore was hardcoded) and iteratively enabling env-gated optimizations in [patches/apply_sglang_dsv41_v5p_opt.py](patches/apply_sglang_dsv41_v5p_opt.py) and [patches/hc_split_sinkhorn_pallas.py](patches/hc_split_sinkhorn_pallas.py).

| Configuration | Configuration Delta | `512/256 c=1` | `1K/960 c=64` | `1K/960 c=256` | `1K/960 c=512` (1-wave) | `32K c=1` TTFT | `128K c=1` TTFT | `32K p30.4k c=32` | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (Cold)** (`baseline-dp16-ep16-cold`) | VMEM compat patch only, Radix off, `k=1` (non-speculative), FP8 dense + MXFP4 MoE (`gmm_v2` + AG/AR), VPU Top-K | `14.2` (`64.62ms`) | `708.7` | `1,959.6` | `2,681.6` | `50,755 ms` | `204,756 ms` | `67.8` *(cold)* | Baseline (`gsm8k 93.0%`, Needle `4/4`) |
| **Prefix Cache (Radix)** (`prefix-cache-radix`) | + RadixAttention ON (`prefix_sweep` only, `k=1`) | — | — | — | — | — | — | `275.2` (`7,782ms`) | **Win:** `4.08×` tok/s & `9.78×` lower TTFT within-config; baseline XProf |
| **DSpark `K=5` (FP4/FP8)** (`dspark-k5`) | + `--speculative-algorithm DSPARK --speculative-dspark-block-size 5` (`itl/tpot=4.61×`) on FP8 dense + MXFP4 MoE | `24.5` (`30.54ms`) | `1,245.7` | `2,647.5` | `2,745.6` | `51,302 ms` | `206,317 ms` | `273.2` (`7,654ms`) | **Win on low/mid batch:** `1.73×` `c=1`, `1.76×` `c=64`, `1.35×` `c=256` |
| **INT8 Dense + MoE (`k=1`)** (`int8-dense-moe-code-arm`) | Non-speculative (`k=1`, `itl/tpot=1.00×`, DSpark OFF) + `SGLANG_TPU_V5P_INT8_DENSE=1` + `SGLANG_TPU_V5P_INT8_MOE=1` (load-time W8A8 INT8 dense + block-512 INT8 `gmm_v2` → `918 TOP/s` MXU) | `22.9` (`40.26ms`) | `1,235.7` | `3,233.3` | `4,752.6` | `29,446 ms` | `120,791 ms` | `470.2` (`4,696ms`) | **Major Win vs. `k=1` Baseline:** `+77.2%` `c=512`, `1.72×` lower `32K` TTFT (`-21.3s`), `+70.9%` `32K` PC vs. Radix |
| **Pallas mHC + 8-Lane SC Top-K (`k=1`)** (`pallas-hc-sctopk`) | Non-speculative (`k=1`, `itl/tpot=1.00×`) INT8 Dense + INT8 MoE + `SGLANG_TPU_V5P_HC_PALLAS=1` (VMEM `(8,128)` VREG Sinkhorn-20) + `SGLANG_TPU_V5P_SC_TOPK=1` (4-core 8-lane SC Top-K) | `32.1` (`27.83ms`) | `1,683.4` | `4,199.2` | `5,424.0` | `24,466 ms` | `100,383 ms` | `629.8` (`3,919ms`) | **Major Win vs. INT8 `k=1`:** `+40.1%` `c=1`, `+36.2%` `c=64`, `+29.9%` `c=256`, `+33.9%` `32K` PC |
| **INT8 + Pallas + SC + DSpark `K=5`** (`int8-pallas-sc-dspark`) | Re-enabled DSpark `K=5` (`itl/tpot 1.00× → 4.83×`) on top of the INT8 Dense+MoE + Pallas mHC + 8-lane SC Top-K stack (`gmm_v2` + AG/AR; no fused-EP kernel on v5p) | `55.9` (`13.35ms`) | `2,610.7` | `5,368.4` | `6,089.4` | `24,638 ms` | `100,735 ms` | `596.5` (`3,944ms`) | **Major Win from DSpark on INT8 stack:** `+74.0%` `c=1`, `+55.1%` `c=64`, `+27.8%` `c=256`; `gsm8k 95.0%`, Needle `4/4` |
| **Optimized Champion** (`optimized-champion`) | + `SGLANG_TPU_V5P_SC_TOPK_ZEROGATHER=1` (direct score output, eliminating `52.93 ms/chunk` `take_along_axis`) + `mem_fraction_static=0.64` (`6.08×` KV pool) + `tpu_compile_bs=[4,8,16,32,64]` | **`58.8`** (`12.07ms`) | **`2,974.9`** (`17.06ms`) | **`5,797.2`** (`34.62ms`) | **`6,637.9`** (`44.69ms`) | **`22,894 ms`** | **`94,400 ms`** | **`827.1`** (`3,375ms`; `747.0` `n=3`) | **Selected Champion:** `4.14×` single (`4.53×` `n=3`) `c=1`, `2.48×` (`2.49×` `n=3`) `c=512`, `12.21×` single (`11.02×` `n=3`) `32K` PC vs. cold baseline; `gsm8k 94.0%`, Needle `4/4` |

### XProf Verified Progression (`sglang-torchtpu`, TPU v5p-16)

Archived XProf reports:
1. Pre-optimization (Radix): [sglang_v5p16_prefix_cache_xprof.md](results/v5p-16/tpu-agent-suite/diagnostics/sglang_v5p16_prefix_cache_xprof.md)
2. Pallas mHC + 8-lane SC Top-K (`k=1` INT8 stack): [sglang_v5p16_pallas_hc_sctopk_xprof.md](results/v5p-16/tpu-agent-suite/diagnostics/sglang_v5p16_pallas_hc_sctopk_xprof.md)
3. INT8 + Pallas + SC + DSpark `K=5`: [sglang_v5p16_int8_pallas_sc_dspark_xprof.md](results/v5p-16/tpu-agent-suite/diagnostics/sglang_v5p16_int8_pallas_sc_dspark_xprof.md)
4. Optimized Champion: [sglang_v5p16_optimized_champion_xprof.md](results/v5p-16/tpu-agent-suite/diagnostics/sglang_v5p16_optimized_champion_xprof.md)

- **Every single optimization was directly motivated and verified in XProf:**
  - Pre-opt XProf pinned 4 bottlenecks: (i) dense FP8 VPU conversion (`14.44 ms/step`, `20.6%` decode), (ii) unfused 20-step mHC Sinkhorn loop (`13.28 ms/step`, `14,080` micro-ops), (iii) VPU bitonic Top-K fallback (`211 ms/chunk` in `32K` prefill), and (iv) MXFP4 VPU unpacker in `gmm_v2` (`26.7%` decode / `46.0%` prefill).
  - Post-Pallas/SC XProf verified mHC Sinkhorn collapsed from `13.28 ms → <0.5 ms` and VPU bitonic sort disappeared, while exposing a residual `52.93 ms/chunk` post-Top-K `take_along_axis` gather (`sparsecore_topk.py:1467`) and small KV pool (`4,571` pages).
  - Final Champion XProf verified `sparsecore_topk.py:1467` dropped **`52.93 ms → 0.000 ms` (`-100%`)**, steady `decode_c16` wall dropped **`68.77 → 57.13 ms`** (`-16.9%` via `bs=8→4`), steady `prefill_32k` chunk dropped **`735.26 → 692.31 ms`** (`-5.8%`), and paged CSA2+Indexer KV expanded **`6.08×`** (`4,571 → 27,807` pages = `11.45 GiB/chip`, `peak_hbm = 70.3–70.5 GiB` with `25.3 GiB` free), directly unlocking the `+38.7%–40.6%` `32K/64K` prefix-cache jump (`596.5 → 827.1 tok/s`).
  - **Remaining headroom:** `decode_c256` stayed padded at `bs=32` (`149.07 ms/cycle`), `selection.py:64` TC `gather_fusion` (`12.15 ms/chunk` active prefill, `2.31 ms` `c=256` verify), double host sync gaps (`9.88–13.78 ms/cycle`), and 40-layer prefill (no 20L CED path in SGLang `b502d91`).

---

## 7. `vllm-torchtpu` Optimization Progression & XProf Root Causes (TPU v5p-16)

All 7 retained configurations ran on `docker.io/vllm/vllm-torchtpu:nightly-20261217-3931756-v0.34.0` + `vllm-torchtpu` (`forge/n7ppbnvn/dsv41-28-register`) + [patches/vllm_dsv41_v5p_compat.patch](patches/vllm_dsv41_v5p_compat.patch) (`DP=16/EP=16`, `--kv-cache-dtype fp8`, `0` failed requests). Note that `_route_padded_rows_nowhere()` (`experimental/adapter/fused_moe_ep.py:332`) and `TokenPaddingState` (`runner/tpu_runner.py:7435`) are built directly into the upstream `forge/n7ppbnvn/dsv41-28-register` branch but remain inactive for `fused_ep_w4a8` unless `TPU_MOE_SKIP_PADDED_TOKENS=1` is exported; `patches/vllm_dsv41_v5p_compat.patch` supplies only the TPU v5p VMEM/kernel compatibility hunks.

| Configuration | Configuration Delta | `512/256 c=1` | `1K/960 c=64` | `1K/960 c=256` | `1K/960 c=512` (1-wave) | `32K c=1` TTFT | `128K c=1` TTFT | `32K p30.4k c=32` | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (40L Cold)** (`baseline-full-cold`) | `--execution full` (40L), no PC, `k=1`, `mnbt=64`, `sc_mode=tier4` already active (`98.8%` SC overlap; six `VLLM_TPU_DISABLE_*` flags off) | `11.2` (`86.64ms`) | `460.2` | `813.3` | `815.5` | `55,459 ms` | `243,060 ms` | `14.0` *(cold)* | Baseline (`gsm8k 91.5%`, Needle `4/4`) |
| **Prefix Cache (40L SWA)** (`prefix-cache-swa`) | + `--enable-prefix-caching --swa-bounded-replay` + `mnbt=512`, `compile_sizes=[16,64,512]` (`prefix_sweep` only) | — | — | — | — | — | — | `112.7` (`8,601ms`) | **Win:** `4.30×` tok/s & `12.17×` lower TTFT within-config (`26.2 → 112.7 tok/s`) |
| **CED + DSpark `K=5`** (`ced-dspark-k5`) | + `--execution ced` (20L encoder) + DSpark `K=5` + PC, `compile_sizes=[64,512]` | **`47.5`** (`19.40ms`) | `1,158.2` | `1,833.9` | `2,735.9` | `20,786 ms` | `81,568 ms` | `172.1` (`4,302ms`) | **Major Win:** `4.26×` `c=1`, `3.35×` `c=512`, `2.98×` lower `128K` TTFT *(no separate accuracy run)* |
| **Prior Optimized Champion** (`optimized-v5p-champion`) | Same `compile_sizes=[64,512]` + 4 opt-in v5p flags (`VLLM_TPU_V5P_HOIST_MOE_SCALES=1`, `VLLM_TPU_V5P_BUCKETED_TOPK=1`, `VLLM_TPU_V5P_SWA_DIRECT_DMA=1`, `VLLM_TPU_V5P_FAST_DP_DUMMY=1`) | `28.1` (`23.79ms`; `36.0` `n=3`) | `1,469.6` (`36.10ms`) | `2,472.7` (`73.79ms`) | `3,497.0` (`76.71ms`; `3,718.4` `n=3`) | `18,496 ms` | `71,203 ms` | `193.9` (`5,075ms`; `201.8` `n=3`) | Prior unmasked champion (`4.29×` `c=512`, `gsm8k 92.0%`, Needle `4/4`) |
| **Split-Encoder Masked `mnbt=512`** (`fused-ep-pred-mask-mnbt512`) | + `TPU_MOE_SKIP_PADDED_TOKENS=1` enabling upstream `pred[T]` valid-token mask across all 10 MoE modules (`compile_sizes=[64,512]`, `mnbt=512`) | `47.5` (`14.87ms`) | **`2,004.0`** (`25.87ms`) | `3,658.0` (`50.28ms`; `3,780` `n=3`) | `5,263.4` (`62.53ms`; `4,880` `n=3`) | **`6,325 ms`** (`6,315` `n=3`) | `26,902 ms` | **`288.7`** (`3,071ms`) | **Major Win:** `+50.5%` `c=512` (`+31.2%` `n=3`), **`-65.8%`** `32K` TTFT, `29/29` improved, custom `gsm8k_100q 97/100`, Needle `4/4` |
| **Masked `[64,128,1024]`** (`fused-ep-pred-mask-b1024`) | + `mnbt=1024`, `compile_sizes=[64,128,1024]` *(targeted `11/29`-case `n=1` bucket-gap ablation omitting `256`)* | `68.7` (`13.65ms`) | — | `4,352.9` (`49.13ms`) | `4,315.6` (`90.20ms`) | `6,456 ms` | **`23,662 ms`** | — | **Bucket-Gap Ablation (`n=1`):** improves `c=1`/`c=256` (`+19.0%`) & `128K` TTFT, but `c=512` (`192` real tok/chip) pads into `1024` (`-18.0%`); Needle `4/4` |
| **Masked `[64,128,256,1024]`** (`fused-ep-pred-mask-b256-1024`) | + `256` bucket (`compile_sizes=[64,128,256,1024]`, `mnbt=1024`, `--safetensors-load-strategy=prefetch`; `11/29` targeted cases, `n=1`, zero replicates/GSM8K/XProf) | **`68.8`** (`13.65ms`) | — | **`4,615.6`** (`45.13ms`) | **`5,594.8`** (`67.58ms`) | `6,448 ms` | `24,508 ms` | — | **Highest Measured `v5p-16` `vllm` Peak (`n=1`):** **`6.86×`** vs. baseline, `+50.5%` vs. prior `n=3` mean (`+60.0%` vs. `rep1`), `+29.6%` vs. `[64,128,1024]`, `+14.6%` vs. `m512` `n=3` mean; Needle `4/4` (`6.07s–21.22s`) |

### What Worked vs. What Did Not Work in `vllm-torchtpu` (TPU v5p-16, XProf Verified)

Full XProf reports:
- Baseline (40L Cold): [vllm_v5p16_baseline_full_cold_xprof.md](results/v5p-16/tpu-agent-suite/diagnostics/vllm_v5p16_baseline_full_cold_xprof.md)
- Prior Unmasked Champion: [vllm_v5p16_optimized_champion_xprof.md](results/v5p-16/tpu-agent-suite/diagnostics/vllm_v5p16_optimized_champion_xprof.md)
- Split-Encoder Masked Fused-EP (`fused-ep-pred-mask-mnbt512`): [dsv41_vllm_v5p16_fused_ep_pred_mask_xprof_report.md](results/v5p-16/tpu-agent-suite/diagnostics/dsv41_vllm_v5p16_fused_ep_pred_mask_xprof_report.md)

- **Worked — TPU v5p Bring-Up Patch (`vllm_dsv41_v5p_compat.patch`):** Clamped VMEM allocations to TPU v5p's `64 MiB` scoped cap, adapted FP8/MXFP4 kernels and `shape_variants.py` for v5p's `128×128` MXU and 8-lane SparseCore (`sc_mode=tier4`, `98.8%–99.2%` SC async overlap already active in baseline and preserved in optimized), and enabled host-local `/dev/shm` Engram.
- **Worked — 20L CED + Opt-In `VLLM_TPU_V5P_*` Flags + Pipelined Engram:** Cut `32K` TTFT **`3.00×`** (`55.46s → 18.50s`, XProf `99.96%` duty cycle), cut short-context decode indexer+sort **`26.2×`** (`14.91 → 0.57 ms/step` via `VLLM_TPU_V5P_BUCKETED_TOPK=1`), reduced decode host idle gap **`-90.3%`** (`7.01 → 0.68 ms/step`, `99.0%` duty cycle), and lifted `1K/960 c=256/512` throughput `+34.8%` / `+27.8%` over `ced-dspark-k5` (`1,833.9 → 2,472.7` and `2,735.9 → 3,497.0 tok/s`).
- **Measured Trade-Off at `512/256 c=1`:** While `optimized-v5p-champion` beat `ced-dspark-k5` across every batched concurrency (`c=16..512`) and cold long-context length (`32K–128K`), its `512/256 c=1` throughput regressed relative to `ced-dspark-k5` (`47.5 tok/s`, `itl50=82.7 ms`, `spec_acc=0.666`): `rep1` suffered a cold-start outlier (`28.1 tok/s`, `ttft_max=7.53s`, `spec_acc=0.523`), and even clean `rep2`/`rep3` (`38.5`/`41.3 tok/s`, `itl50=94.6–95.4 ms`) ran `13%–19%` slower at `c=1` (`+12 ms` per 64-token step) than `ced-dspark-k5`.
- **Did NOT Work — Experimental vLLM INT8 Dense & Tile-Override Prototypes (Dropped Early):** Intermediate vLLM code-arm prototypes attempting ad-hoc INT8 dense overrides without fused dequantization or unvalidated tile overrides regressed below baseline on initial single-case smoke checks due to XLA requantization layout overhead and were dropped prior to full suite runs (not archived under `results/v5p-16/`).
- **Smoking-Gun HLO Bug Diagnosed AND Fixed (`fused_moe/v2/layer.py:122` & `:1100`):** XProf on `optimized-v5p-champion` discovered that all 6 split-encoder modules (`enc64_L0/L1-13/L14-19` and `enc512_L0/L1-13/L14-19`) omitted the `pred[T]` valid-token mask, routing padded/dummy tokens across all 24 local experts and inflating Encoder MoE **`3.19×`** in 64-token decode and **`11.5×–13.5×`** in 512-token steps. Wiring `pred[T]` via `local_padding_rows()` and `_route_padded_rows_nowhere()` (`TPU_MOE_SKIP_PADDED_TOKENS=1`) was verified by follow-up 3-phase XProf ([dsv41_vllm_v5p16_fused_ep_pred_mask_xprof_report.md](results/v5p-16/tpu-agent-suite/diagnostics/dsv41_vllm_v5p16_fused_ep_pred_mask_xprof_report.md)) across **10/10** compiled MoE modules (all 6 split-encoder modules, both decoder modules, and both DSpark 3L draft modules):
  - `decode_c16` (`64`-tok): Encoder L0–19 MoE dropped **`-74.3%`** (`46.89 → 12.05 ms`, `3.89×` faster, achieving 1:1 parity with Decoder L20–39 `12.91 ms`); clean 64-tok active `XLA Ops` fell **`-34.8%`** (`105.87 → 69.02 ms`).
  - `decode_c256` (`512`-tok steady decode, `12` clean consecutive steps, `99.88%` duty): Encoder L0–19 MoE fell **`-74.2%`** (`~157 → 40.48 ms`, matching Decoder `41.61 ms` within `2.7%`), and exposed a **`5.33×` non-MoE bucket padding penalty** (`96` real tokens/chip padded into `512`, spending `135.2 ms/step` on non-MoE ops at `512`-tok width).
  - `prefill_32k` (`c=8`, `61` consecutive 20L CED chunks, `99.92%` duty): Encoder MoE dropped **`-45.0%`** (`163.25 → 89.81 ms/chunk`), cutting chunk cadence **`-30.5%`** (`236.33 → 164.13 ms/chunk`) and single-user `32K` TTFT **`-65.8%`** (`18,496 → 6,325 ms`).
- **Worked — Closing the `128→1024` Compile-Bucket Gap (`[64, 128, 256, 1024]`):** Raising `mnbt=1024` with `[64, 128, 1024]` boosted `1K/960 c=256` (`3,658 → 4,353 tok/s`) via the `128` bucket (avoiding `5.33×` padding of `96` real tokens/chip into `512`), while on `512/256 c=1` (`6` decode tokens/step, always running in the `T=64` bucket with `itl50` shifting only `61.1 → 59.3 ms`) the `47.5 → 68.7 tok/s` jump came from eliminating `m512`'s `6.88 s` first-request cold-compile spike (`steady_est = 62.4 tok/s`), single-chunk `mnbt=1024` prefill for `516.5` tokens (`ttft_p50 308.4 → 234.9 ms`), and higher DSpark acceptance (`0.574 → 0.675`). Omitting `256` regressed `1K/960 c=512` (`5,263 → 4,316 tok/s`, `-18.0%`) because `32 seqs/chip × 6 DSpark = 192` tokens/chip spilled past `128` into `1024`. Inserting `256` (`--compile-sizes [64, 128, 256, 1024]`, targeted `11/29`-case `n=1` sweep) recovered `+29.6%` to **`5,594.8 tok/s`** (`349.7 tok/s/chip`, `+14.6%` above `m512` `n=3` mean `4,880.3 ± 332.5`) while lifting `1K/960 c=256` to **`4,615.6 tok/s`** and `512/256 c=64` to **`1,490.1 tok/s`**. Empirically, `mnbt=1024` measured `6.45 s` on `32K c=1` TTFT (`+1.9%` vs. `m512` `6.32 s`, while improving `64K–128K` TTFT `-8.5%` to `-8.9%`), falling short of the earlier XProf report's `3.9–4.3 s` projection because single-user `T=1024` non-MoE overhead and chunked compile costs did not amortize linearly at `32K`. Remaining peak gap to `sglang-torchtpu` (`6,637.9 tok/s`) is explained by XProf: emulated Dense FP8 (`89–163 GB/s/core`, `6.5%–11.8%` HBM peak vs. `918 TOP/s` native INT8 MXU in SGLang) and FP4 VPU microscale dequantization inside `fused_ep_moe_v2`.
- **XProf Capture Provenance Disclosure (`vllm_v5p16_optimized_champion_xprof.md`):** During `optimized-v5p-champion` XProf capture, `decode_c256/rank0` timed out on `/start_profile` (`start_http=0`) and copied a file byte-identical to `decode_c16`; a separate `293 MiB` `decode_c256` trace captured 3 minutes later held 1 partial 512-token step (`Decoder` L20–39 MoE scaling `2.94×` from `712 → 2,097 µs/layer` while `Encoder` L1–19 remained bloated at `7,305–8,089 µs/layer`). Both `decode_c16` (`47` steps) and `prefill_32k` (`52` steps) were clean full captures (`start_http=200`).

---

## 8. TPU v5p-16 Complete Replicate Variance (`n=3`, 8 Matched Workloads)

All `v5p-16` replicates ran `rep1` (suite run) + `rep2` + `rep3` back-to-back on the **same live server deployment (`effective deployment n=1`)** with identical `num_requests` across all three repetitions (`0` failed requests; baselines and intermediate ablations are `n=1`, and `fused-ep-pred-mask-mnbt512` `32K/256 c=1` ran `num_requests=[8, 4, 4]` as noted below):

| Engine & Configuration | Case (`num_requests`) | Replicate Values (`output tok/s`) | Mean ± SD (`tok/s`) | CV | Mean TTFT p50 | Mean TPOT p50 |
|---|---|---|---:|---:|---:|---:|
| `sglang-torchtpu` Optimized | `512/256 c=1` (`n=8`) | `58.8`, `68.3`, `65.7` | **`64.2 ± 4.9`** | `7.6%` | `881.1 ms` | `12.07 ms` |
| `sglang-torchtpu` Optimized | `512/256 c=64` (`n=192`) | `1,867.7`, `2,282.3`, `2,110.0` | **`2,086.7 ± 208.3`** | `10.0%` | `1,455.1 ms` | `18.92 ms` |
| `sglang-torchtpu` Optimized | `512/256 c=256` (`n=512`) | `3,279.3`, `3,567.4`, `3,584.5` | **`3,477.1 ± 171.5`** | `4.9%` | `2,124.8 ms` | `51.72 ms` |
| `sglang-torchtpu` Optimized | `1K/960 c=512` (`n=512`, 1-wave) | `6,637.9`, `6,851.4`, `6,577.1` | **`6,688.8 ± 144.1`** | `2.2%` | `14,455.5 ms` | `44.43 ms` |
| `sglang-torchtpu` Optimized | `32K/256 c=1` (`n=8`) | `9.6`, `9.5`, `9.7` | `9.6 ± 0.1` | `0.6%` | `22,920.3 ms` | `14.83 ms` |
| `sglang-torchtpu` Optimized | `32K/256 c=32` (`n=64`, cold) | `133.2`, `134.6`, `134.9` | **`134.2 ± 0.9`** | `0.7%` | `24,400.3 ms` | `100.92 ms` |
| `sglang-torchtpu` Optimized | `32K p30.4k hr100 c=32` (`n=64`) | `827.1`, `631.8`, `782.1` | **`747.0 ± 102.2`** | `13.7%` | `3,460.9 ms` | `22.73 ms` |
| `sglang-torchtpu` Optimized | `64K p51.2k hr100 c=16` (`n=32`) | `247.6`, `246.8`, `188.0` | **`227.5 ± 34.2`** | `15.0%` | `11,392.3 ms` | `24.79 ms` |
| `sglang-torchtpu` INT8+Pallas+DSpark (`int8-pallas-sc-dspark`) | `512/256 c=1` (`n=8`) | `55.9`, `55.4`, `56.1` | `55.8 ± 0.4` | `0.6%` | `946.9 ms` | `14.03 ms` |
| `sglang-torchtpu` INT8+Pallas+DSpark (`int8-pallas-sc-dspark`) | `512/256 c=64` (`n=192`) | `1,705.4`, `1,777.2`, `1,796.8` | `1,759.8 ± 48.2` | `2.7%` | `1,475.0 ms` | `22.97 ms` |
| `sglang-torchtpu` INT8+Pallas+DSpark (`int8-pallas-sc-dspark`) | `512/256 c=256` (`n=512`) | `3,324.8`, `3,234.7`, `3,259.5` | `3,273.0 ± 46.6` | `1.4%` | `2,305.8 ms` | `54.36 ms` |
| `sglang-torchtpu` INT8+Pallas+DSpark (`int8-pallas-sc-dspark`) | `1K/960 c=512` (`n=512`, 1-wave) | `6,089.4`, `5,841.9`, `5,889.3` | `5,940.2 ± 131.4` | `2.2%` | `16,441.2 ms` | `47.88 ms` |
| `sglang-torchtpu` INT8+Pallas+DSpark (`int8-pallas-sc-dspark`) | `32K/256 c=1` (`n=8`) | `8.6`, `8.7`, `8.8` | `8.7 ± 0.1` | `0.8%` | `24,614.1 ms` | `18.64 ms` |
| `sglang-torchtpu` INT8+Pallas+DSpark (`int8-pallas-sc-dspark`) | `32K/256 c=32` (`n=64`, cold) | `120.2`, `104.8`, `120.9` | `115.3 ± 9.1` | `7.9%` | `26,393.0 ms` | `127.08 ms` |
| `sglang-torchtpu` INT8+Pallas+DSpark (`int8-pallas-sc-dspark`) | `32K p30.4k hr100 c=32` (`n=64`) | `596.5`, `593.5`, `667.4` | `619.1 ± 41.8` | `6.8%` | `3,942.5 ms` | `27.85 ms` |
| `sglang-torchtpu` INT8+Pallas+DSpark (`int8-pallas-sc-dspark`) | `64K p51.2k hr100 c=16` (`n=32`) | `176.1`, `223.7`, `223.7` | `207.8 ± 27.5` | `13.2%` | `12,273.2 ms` | `23.90 ms` |
| `vllm-torchtpu` Optimized (Prior Unmasked) | `512/256 c=1` (`n=8`) | `28.1`, `38.5`, `41.3` | `36.0 ± 6.9` | `19.3%` | `534.3 ms` | `23.41 ms` |
| `vllm-torchtpu` Optimized (Prior Unmasked) | `512/256 c=64` (`n=192`) | `1,089.8`, `915.7`, `928.2` | `977.9 ± 97.1` | `9.9%` | `1,453.9 ms` | `49.27 ms` |
| `vllm-torchtpu` Optimized (Prior Unmasked) | `512/256 c=256` (`n=512`) | `1,923.4`, `2,083.8`, `2,121.2` | `2,042.8 ± 105.1` | `5.1%` | `2,172.3 ms` | `87.57 ms` |
| `vllm-torchtpu` Optimized (Prior Unmasked) | `1K/960 c=512` (`n=512`, 1-wave) | `3,497.0`, `3,723.0`, `3,935.0` | **`3,718.4 ± 219.0`** | `5.9%` | `16,702.2 ms` | `76.77 ms` |
| `vllm-torchtpu` Optimized (Prior Unmasked) | `32K/256 c=1` (`n=8`) | `10.1`, `10.3`, `10.3` | **`10.2 ± 0.2`** | `1.6%` | `18,017.5 ms` | `26.32 ms` |
| `vllm-torchtpu` Optimized (Prior Unmasked) | `32K/256 c=32` (`n=64`, cold) | `106.8`, `61.8`, `97.9` | `88.8 ± 23.8` | `26.8%` | `26,671.1 ms` | `100.15 ms` |
| `vllm-torchtpu` Optimized (Prior Unmasked) | `32K p30.4k hr100 c=32` (`n=64`) | `193.9`, `203.5`, `207.9` | `201.8 ± 7.1` | `3.5%` | `3,957.9 ms` | `114.11 ms` |
| `vllm-torchtpu` Optimized (Prior Unmasked) | `64K p51.2k hr100 c=16` (`n=32`) | `64.5`, `70.7`, `89.7` | `75.0 ± 13.2` | `17.5%` | `13,169.2 ms` | `103.33 ms` |
| `vllm-torchtpu` Masked `mnbt=512` (`fused-ep-pred-mask-mnbt512`) | `32K/256 c=1` (`n=[8,4,4]`)* | `6,324.8`, `6,311.3`, `6,307.5` *(TTFT ms)* | **`6,314.5 ± 9.1 ms`** *(TTFT)* | `0.1%` | `6,314.5 ms` | `20.23 ms` |
| `vllm-torchtpu` Masked `mnbt=512` (`fused-ep-pred-mask-mnbt512`) | `512/256 c=256` (`n=512`) | `2,754.1`, `2,797.1`, `2,769.2` | **`2,773.4 ± 21.8`** | `0.8%` | `1,851.0 ms` | `62.66 ms` |
| `vllm-torchtpu` Masked `mnbt=512` (`fused-ep-pred-mask-mnbt512`) | `1K/960 c=256` (`n=512`) | `3,658.0`, `3,694.7`, `3,986.6` | **`3,779.8 ± 180.1`** | `4.8%` | `2,594.4 ms` | `50.95 ms` |
| `vllm-torchtpu` Masked `mnbt=512` (`fused-ep-pred-mask-mnbt512`) | `1K/960 c=512` (`n=512`, 1-wave) | `5,263.4`, `4,665.8`, `4,711.7` | **`4,880.3 ± 332.5`** | `6.8%` | `12,912.0 ms` | `62.89 ms` |

*\*Note: `fused-ep-pred-mask-mnbt512` `32K/256 c=1` ran `num_requests=8` in `rep1` and `num_requests=4` in `rep2`/`rep3`; `fused-ep-pred-mask-b1024` and `fused-ep-pred-mask-b256-1024` ran `n=1` (zero replicates).*

**Methodological Notes (`v5p-16`):**
- **Cold warmup (`warmup=0`) & single-run extremes:** Cold suites ran with `warmup=0`, injecting `rep1` cold-start outliers on `vllm-torchtpu` (`512/256 c=1`: `ttft_max=7.53s`, `28.1` vs. `38.5`/`41.3 tok/s` in `rep2`/`rep3`; `1K/256 c=1`: `ttft_p50=4.81s`; `1K/960 c=512`: `ttft_p50=21.64s` vs. `14.23s` in `rep2`/`rep3`). Conversely, on `sglang-torchtpu` `32K p30.4k hr100 c=32`, `rep1` (`827.1 tok/s`) was the highest of `n=3` (CV `13.7%`); the `n=3` mean (`747.0 ± 102.2 tok/s`) corresponds to `5.55×` pure PC, `11.02×` vs. cold baseline, and `3.70×` vs. `vllm-torchtpu` (`201.8 tok/s`).
- `gsm8k` (`n=200`, 5-shot) matched `temperature=0.0` and `max_gen_toks=512` across all five `v5p-16` evaluations (`lm_eval 0.4.13` on `sglang-torchtpu`, `lm_eval 0.5.0.dev1` on `vllm-torchtpu`). `run_needle_eval.py` ran `32K–120K` sequentially without flushing prefix cache between lengths, so `vllm-torchtpu` Optimized's `96K` (`45.10s`) and `120K` (`50.05s`) probes benefited from cached filler reuse.

---

## 9. Analytic Roofline Speed-of-Light (TPU v7x-16)

Full modeled report: [results/v7x-16/tpu-agent-suite/roofline/deepseek_v41_flash_v7x16_roofline.md](results/v7x-16/tpu-agent-suite/roofline/deepseek_v41_flash_v7x16_roofline.md)

| Hardware / Sharding Constant (`tpu7x-16`, `2x2x4`, no OCS wraparound) | `DP=32/EP=32` (`1 × 2x2x4`) | `2 × DP=16/EP=16` (`2 × 2x2x2`) | `4 × DP=8/EP=8` (`4 × 2x2x1`) |
|---|---:|---:|---:|
| Local Routed MoE Experts / TensorCore (`E=384`, `K=6`) | `12` (`4` DSpark) | `24` (`8` DSpark) | `48` (`16` DSpark) |
| Inter-Host ICI Collectives | Yes (`z=4` non-wraparound line) | Yes (intra-pair `z=2`) | **Zero** (single-host `2x2x1`) |
| Resident Weight Footprint / TC (`/ Physical Chip`) | `18.06 GiB` (`36.12`) | `26.18 GiB` (`52.36`) | `42.43 GiB` (`84.86`) |
| Effective Slice KV Pool (@ `92%` util; max `128K` FP8-KV seqs) | `2,120.3 GiB` (`9,850` seqs) | `1,860.4 GiB` (`8,642` seqs) | `1,340.5 GiB` (`6,227` seqs) |
| FP4 W4A8 MoE Critical Group Size (`T_ep_crit` / `B_slice_crit`) | `10,003` / `10,003` | `10,003` / `20,007` | `10,003` / `40,013` |
| Modeled `1K/960` Decode SoL (`k=5, tau=3.5`): `b=256` / `b=512` / `b=1024` / `b=2048` | `88.4K` / `124.8K` / `157.1K` / `180.4K tok/s` | `86.8K` / `141.9K` / `207.9K` / `271.0K tok/s` | `63.3K` / `113.2K` / `188.1K` / **`281.2K tok/s`** |
| Modeled 20L CED Prefill SoL (`32K` / `128K`, `mnbt=2048`) | `1,789.9 ms` / `7,237.6 ms` (`75–76%` ICI) | `1,052.9 ms` / `4,289.5 ms` | **`786.1 ms` / `3,222.3 ms`** (`49.13 ms/2048-tok chunk`) |

**Key Roofline Findings (`v7x-16`):**
- **Sharp 3-way sharding crossover on `2x2x4` copper mesh (no OCS wraparound):** Under exposed collectives, `DP=32/EP=32` hits the `z=4` non-wraparound ICI wall early (`54.8%` ICI at `b=512, k=5`, `75.4%–76.2%` ICI in 32K–128K prefill). `4 × DP=8/EP=8` eliminates all inter-host ICI, making it **`2.25×–2.28×` faster** in idealized long-context prefill SoL and the highest-throughput layout at ultra-high saturation (`b >= 2048`, `281.2K tok/s` SoL), while still holding `6,227` concurrent `128K` FP8-KV sequences (`3,424` in BF16 KV).
- **Measured efficiency vs. idealized SoL (`vllm-torchtpu` `4 × DP=8/EP=8`):** At `decode_c256` (`b=256, k=5`), pure K=5 active+gap cadence (`20.67 ms` p50, assisted by `dvfs_p_state=7`'s `+15.8%` clock boost) reaches **`68.5%`** of the `14.16 ms` `4 × DP=8/EP=8` `b=256, k=5` SoL; at `prefill_32k`, steady `T=2048` 20L CED chunk cadence (`106.00 ms` p50) reaches **`46.4%`** of the `49.13 ms/chunk` 20L CED SoL.

---

## 10. `vllm-torchtpu` Controlled Topology Progression & XProf Findings (TPU v7x-16)

All 3 retained `v7x-16` configurations ran on `docker.io/vllm/vllm-torchtpu:nightly-20261217-3931756-v0.34.0` + `vllm-torchtpu` branch `forge/n7ppbnvn/dsv41-28-register`, `--kv-cache-dtype fp8`, `0` failed requests across all `36` primary cases and `12` replicate runs (`fleet-4x-dp8-ep8-ced-dspark-opt` and `dp32-ep32-ced-dspark-opt` shared **100% identical** flags, buckets `[16,64,96,192,384,2048]`, `agentx-dp8-ep-dspark`, host-local `/dev/shm` Engram, `execution=ced`, DSpark `K=5`, and `dvfs_p_state=7`, isolating pure topology):

| Configuration | Topology & Key Delta | `512/256 c=1` | `1K/960 c=64` | `1K/960 c=512` (1-wave) | `1K/960 c=1024` (2-wave) | `1K/960 c=2048` | `128K c=1` TTFT | `32K c=64` Cold | `32K p30.4K c=64` | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (40L Cold)** (`dp32-ep32-baseline-cold`) | `1 × DP=32/EP=32`, 40L Full, no PC, `k=1`, Gloo Engram, nominal DVFS (`1.0×`), buckets `[16,64,512,2048]` | `49.8` (`18.00ms`) | `2,279.2` | `13,455.7` | `23,328.2` | `33,852.8` | `33,522 ms` | `305.8` | `306.5` *(cold)* | Baseline (`24/24`, `0` fails; baseline XProf) |
| **Tuned Full-Slice** (`dp32-ep32-ced-dspark-opt`) | `1 × DP=32/EP=32` + 20L CED + DSpark `K=5` + PC/SWA + `/dev/shm` Engram + `agentx-dp8-ep-dspark` + DVFS P7 (`1.158×`) + `[16,64,96,192,384,2048]` | `174.3` (`4.69ms`) | `4,843.4` (`11.94ms`) | `9,879.8` (`spec=0.0003`) | `23,443.8` (`23,758` `n=3`) | `37,767.6` (`26.91ms`) | `15,759 ms` | `696.8` (`735` `n=3`) | `1,718.2` (`1,738` `n=3`) | **Topology Control:** `2.13×` lower `128K` TTFT, `gsm8k 93.0%`, Needle `4/4`; loses **36/36** cases to `4 × DP=8/EP=8` |
| **Optimized Fleet** (`fleet-4x-dp8-ep8-ced-dspark-opt`) | **`4 × DP=8/EP=8`** (4 single-host `2x2x1` replicas behind `prefix_router.py --mode least_inflight`, **zero inter-host ICI**; identical flags to above) | **`255.1`** (`3.48ms`) | **`12,582.7`** (`4.38ms`) | **`49,978.6`** (`5.47ms`; `20,526` 2-wave `n=3`) | **`47,255.0`** (`45,849` `n=3`, `14.66ms`) | **`48,797.0`** (`14.27ms`) | **`6,262 ms`** | **`1,611.2`** (`1,751` `n=3`) | **`4,633.5`** (`4,578` `n=3`) | **Selected Champion:** sweeps **36/36 (`1.29×–5.06×`)** vs. `DP=32/EP=32` and leads **32/36** vs. SGLang; `gsm8k 94.5%`, Needle `4/4` |

### What Worked vs. What Did Not Work in `vllm-torchtpu` (TPU v7x-16, XProf Verified)

Full archived XProf reports:
- Baseline (`dp32-ep32-baseline-cold`): [vllm_v7x16_dp32_baseline_cold_xprof.md](results/v7x-16/tpu-agent-suite/diagnostics/vllm_v7x16_dp32_baseline_cold_xprof.md)
- Optimized Fleet (`fleet-4x-dp8-ep8-ced-dspark-opt`): [vllm_v7x16_fleet_4x_dp8_opt_xprof.md](results/v7x-16/tpu-agent-suite/diagnostics/vllm_v7x16_fleet_4x_dp8_opt_xprof.md)
- Tuned Full-Slice (`dp32-ep32-ced-dspark-opt`): [vllm_v7x16_dp32_opt_xprof.md](results/v7x-16/tpu-agent-suite/diagnostics/vllm_v7x16_dp32_opt_xprof.md)

- **Worked — Eliminating Inter-Host ICI (`4 × DP=8/EP=8`) + Host-Local `/dev/shm` Engram + `agentx-dp8-ep-dspark` + DVFS P7:**
  - Verified `dvfs_p_state=7` (`time_scale_multiplier=1.15789` on both optimized arms vs. nominal `1.0` on `dp32-ep32-baseline-cold`, so baseline-vs-optimized ratios include `+15.8%` TPU clock scaling alongside topology and software changes, whereas the controlled `4 × DP=8/EP=8` vs. tuned `DP=32/EP=32` comparison is 100% DVFS-matched), `0` XLA recompiles, and `0` cross-host Gloo `all_gather`/`all_to_all` (`_prepare_engram` fell `7×–15×` to `0.68–1.71 ms`).
  - Even at **matched DSpark acceptance**, `4 × DP=8/EP=8` beat identical-flag `1 × DP=32/EP=32` by **`2.60×`** at `1K/960 c=64` (`spec=0.847` vs. `0.831`), **`1.93×`** on `1K/960 c=1024` `n=3` (`spec=0.494` vs. `0.509`), and **`2.38×`** on `32K c=64` `n=3` (`spec=0.493` vs. `0.499`).
  - Pure `T=64` K=5 decode cadence reached **`19.85 ms` (`decode_c16`, `86.7%` duty)** — **`1.63×` faster per K=5 cycle** than SGLang optimized at matched per-host load (`c=16`/host = `2 seqs/DP-rank`, `32.35 ms`) with **zero draft↔verify sync bubble (`~0.03 ms` vs. SGLang `7.2–9.0 ms`)**. At `decode_c256`, `vllm 4 × DP=8/EP=8` measured **`20.67 ms`** (`91.8%` duty) at **`c=64`/host (`8 seqs/DP-rank`, fleet `c=256`)**, whereas SGLang's `decode_c256` trace (`61.32 ms`) ran at **`c=256`/host (`32 seqs/DP-rank`, `192` verify tokens = fleet `c=1024`, `4×` higher per-rank batch load)**, so those two `decode_c256` traces are not load-matched and are not directly divided.
  - Pure `T=2048` 20L CED prefill chunk cadence fell **`5.08×`** vs. `DP=32` 40L baseline (`538.92 → 106.00 ms`, `97.1%` duty cycle, `16.21%–18.23%` HW MXU) and ran **`3.53×` faster per token** than SGLang 40L optimized (`373.76 ms / 2048 tok`), with EP=8 token activation `all-gather` shrinking **`14.63×`** (`52.69 → 3.60 ms`) and `fused_ep_moe_v2` shrinking **`8.25×`** (`308.24 → 37.34 ms`).
- **Did NOT Work — Full-Slice `DP=32/EP=32` & Unpatched `DP=32` Early Prototype:**
  - An early unpatched `dp32-ep32` launch omitting `agentx-dp8-ep-dspark`, `/dev/shm` Engram, DVFS P7, and intermediate decode buckets (`[16,64,512,2048]`) collapsed to `5,057 tok/s` (`TPOT=99.13 ms`, `spec=0.0005`) at `1K/960 c=512` and was aborted and replaced with the fully tuned `dp32-ep32-ced-dspark-opt` run above.
  - Even with all tuned flags applied, `DP=32/EP=32` still lost all `36/36` workloads to `4 × DP=8/EP=8`, suffering severe DSpark acceptance collapse (`0.0003–0.039`) across `c=256–512` (`9,879.8` vs. `49,978.6 tok/s` at 1-wave `c=512`).
- **Forensic XProf Diagnosis of `vllm`'s Wave-2 Mixed Prefill+Decode DSpark Drop (`c=256` & 2-wave `c=512`):**
  - On `fleet-4x-dp8-ep8-ced-dspark-opt`, 1-wave `1K/960 c=512` (`n=512`) held `spec=0.723` (`49,978.6 tok/s`) and 2-wave `1K/960 c=1024` (`n=2048`) held `spec=0.47–0.52` (`45,849 ± 1,725 tok/s`), whereas mid-concurrency 2-wave mixed runs (`c=256 n=512`, `c=512 n=1024`) dropped to `spec=0.054–0.147` (`20,526 ± 3,354 tok/s` on `c=512 n=1024`, trailing SGLang `29,514 ± 1,911`).
  - XProf (`vllm_v7x16_fleet_4x_dp8_opt_xprof.md` Section 7) ruled out XLA recompiles (`0`), skipped DSpark (`95/95` ran), and sync bubbles (`~0.03 ms`), and pinpointed the mechanism: during Wave-2 mixed `T=2048` steps (`32/62` Wave-2 steps = `74.4%` of TPU time), `execution=ced + swa_bounded_replay` runs `DEC_L20_39` on only `192`/`384` tokens and scatters them into **three zero-filled `bf16[2049,5120]` buffers (`broadcast.10`)** fed directly into `dflash.py:846` to populate DSpark's 3-layer paged KV pool, accompanied by an `8.0×/step` surge in `speculative_decoding_manager.py:428 upload` (`6 → 90`), `14` `compiled_shift_lookback_token_ids` calls, `8` `block_table.swap_row` events, and `33` `T=64↔T=2048` bucket toggles.
- **XProf Capture Provenance Disclosures (`v7x-16`):**
  - On `dp32-ep32-baseline-cold`, `prefill_32k` returned `start_http=0` and duplicated `decode_c256` (with a `97.44 s` open tail diluting whole-capture counters `7.3×`); embedded `PREFILL-2048` chunks inside both traces yielded exact chunk metrics (`507.12 ms` active + `32.55 ms` host gap).
  - On `fleet-4x-dp8-ep8-ced-dspark-opt`, all 3 phases (`decode_c16`, `decode_c256`, `prefill_32k`) captured cleanly (`start_http=200`, distinct timestamps, 100% of Host 0's 8 TensorCores via even chip-owning ranks `0,2,4,6`); hardware trace buffers filled cleanly after `3.43 / 4.68 / 8.92 s` (`94 / 95 / 81` complete steps) and Hosts 1–3 were untraced.
  - On `prefill_32k` (`c=4`/host across 8 DP ranks), uneven DP rank loading (`rank4` `97` real vs. `rank0` `33` real) created a conserved `1,680–1,703 ms` (`16.52 ms/chunk` = `15.6%`) 3-layer indexer `all-gather` barrier across all 8 TCs; peak HBM reached `94.43–94.61 / 94.74 GiB` (`0.13–0.32 GiB` free).
  - **Tuned `DP=32/EP=32` Controlled Topology XProf Proof (`vllm_v7x16_dp32_opt_xprof.md`):** Non-MoE/non-EP XLA Ops matched `4 × DP=8/EP=8` to `0.007 ms` in pure `T=64` decode (`8.505` vs. `8.498 ms`), isolating 100% of the device slowdown to `2x2x4` non-wraparound `EP=32` inter-host ICI: pure `T=64` decode slowed `1.28×` wall / `1.48×` XLA Ops (`26.40` vs. `20.67 ms`; mixed avg `76.07` vs. `49.27 ms`) as `fused_ep_moe_v2 g12` ran `1.71×` slower than `g48` (`8.18` vs. `4.78 ms`) and token `all-gather` ran `4.63×` slower (`3.13` vs. `0.68 ms`); `prefill_32k` 20L CED slowed `2.44×` (`258.46` vs. `106.00 ms`, though `2.08×` faster than 40L cold baseline `538.92 ms`) as `g12` slowed `4.03×` (`150.51` vs. `37.34 ms`) and token `all-gather` slowed `7.83×` (`28.21` vs. `3.60 ms`); `decode_c16` slowed `1.64×` pure / `2.00×` mixed avg (`32.61 / 73.28 ms` vs. `19.85 / 36.73 ms`) due to `5.66×` slower 4-host `_dp_coordinated_step` `gloo:all_reduce` (`10.54–12.70 ms` p50 vs. `1.98 ms` → `12.09 ms` idle gap = `37.1%` wall) + `6.24 ms` cross-host PJRT launch-barrier skew. Peak HBM (`68.98–69.14 GiB`, `25.6–25.8 GiB` free, `<0.6%` frag vs. `94.5 GiB` on `4 × DP=8/EP=8`) was `DP=32/EP=32`'s sole advantage. Moreover, inside `DSPARK_DRAFT(T80)` of `decode_c256`, final draft MoE layer `g4.5` (byte-identical `backend_config` to `g4.3`/`g4.4`, `78.64 MB` FP4 weights = `21.3 µs` HBM floor) collapsed to `20.1 µs` p50 across all 8 Host-0 TCs on steps `0..95` (vs. `110.3 / 100.9 µs` on `g4.3`/`g4.4`) before jumping `2.5×–3.0×` at steps `96..98` as active seqs/rank drained `7 → 3`, compounded by 15 CED zero-filled aux-hidden scatter steps feeding `dflash.py:846` — explaining `DP=32/EP=32`'s `0.0003–0.039` DSpark collapse at `c=256–512`. (Host 0 ranks `0..7` = `8/32` TCs traced; Hosts 1–3 untraced.)

### Stage-3 Raiden Prefill/Decode Disaggregation (`1P3D`, `2P2D`, `3P1D` on TPU `v7x-16`)

Full ratio table: [comparisons/v7x-16-raiden-pd-disaggregation.md](comparisons/v7x-16-raiden-pd-disaggregation.md) · Simultaneous Prefill/Decode XProf: [dsv41_v7x16_raiden_pd_1p3d_xprof_report.md](results/v7x-16/tpu-agent-suite/diagnostics/dsv41_v7x16_raiden_pd_1p3d_xprof_report.md)

All three PD ratios partitioned the 4 hosts (`16` chips / `32` TCs) into independent single-host `DP=8/EP=8` `kv_producer` (Prefill) and `kv_consumer` (Decode) pools connected over intra-slice ICI via Stage-3 `TPURaidenConnector` (`execution=ced`, MXFP4 W4A8 `fused_ep_moe_v2`, FP8 KV cache, `--no-enable-prefix-caching`, DVFS P7, non-speculative `k=1` decode, `n=1` per case).

- **Protocol & Confound Disclosures (`raiden-pd-{1p3d,2p2d,3p1d}`):**
  - **Failed requests:** `2P2D`, `3P1D`, and `22/24` `1P3D` cases recorded `0` failed requests; `1P3D` `c=1024` recorded **`9` failed chunked HTTP responses** (`8/2048` on `512/256 c=1024` and `1/2048` on `1K/960 c=1024`, `TransferEncodingError: 400`).
  - **Decode compile-bucket confound (`1P3D` vs. `2P2D`/`3P1D`):** `1P3D` Decode workers omitted `--compilation-config` (retaining fine-grained decode buckets `<= 32`, `c=1` TPOT `15.53–15.88 ms`, `system_fingerprint: vllm-0.34.0-dp8-ep-8869193e`), whereas `2P2D` and `3P1D` Decode workers passed `--compilation-config '{"compile_sizes": [64, 512, 2048]}'` (padding `c=1` decode into `T=64`, raising `c=1` TPOT `+14.9%–16.4%` to `17.81–18.28 ms`, `system_fingerprint: vllm-0.34.0-dp8-ep-21ea00a4`; all three ratios used identical `--xla_tpu_dvfs_p_state=7`). Thus `1P3D`'s `+14.7%` lead on `1K/960 c=256` is confounded by this Decode bucket difference, whereas `2P2D`/`3P1D`'s `+12.0%–15.5%` long-context wins held *despite* carrying a `+2.3 ms` Decode bucket handicap.
  - **`num_requests` & prefix-cache notes:** Three shared cells ran different wave counts across arms (`1K/960 c=64`: `1P3D n=192` vs. `2P2D/3P1D n=128`; `32K c=1`: `n=8` vs. `n=4`; `128K c=1`: `n=4` vs. `n=2`). Because Stage-3 Raiden PD launches with `--no-enable-prefix-caching`, `pc_isl32k_p30k4_hr100_c64` on `1P3D` (`971.8 tok/s`, `10,060 ms` TTFT) matched cold `isl32k_osl256_c64` (`964.4 tok/s`, `10,127 ms` TTFT, `1.008×`) with zero prefix-caching speedup.

- **Simultaneous Prefill/Decode XProf Root Causes (`1P3D`, `1K/256 c=256` burst):**
  - **Zero TPU-side Raiden DMA stalls:** Neither Prefill Host 0 nor Decode Host 1 showed any Raiden resharding or KV-transfer ops on TensorCore timelines (`ICI` active utilization `<5.1%` Prefill, `<0.33%` Decode; TC–SC concurrency `99.89%` / `99.21%`; HBM headroom `14.28 / 13.60 GiB` free).
  - **Why Decode holds flat `15.5–19.1 ms` TPOT (`1P3D`) while lagging collocated DSpark:** Decode Host 1 executed pure `T=16` 40L compute in **`10.12 ms/step`** (`4.46%` active MXU), paced by **`7.65–7.83 ms/step` (`43.8%`) exposed host/Gloo idle** (`_dp_coordinated_step` `gloo:all_reduce` `6.69 ms` mean / `7.83 ms` max = `3.2×` slower than non-PD `DP=8`, plus `1.39 ms` `coordinate_decoder_replay` Gloo sync and `1.88 ms` host Engram), yielding **`17.87 ms` p50** cadence (matching `18.53 ms` measured TPOT). Because Stage-3 Raiden PD currently disables DSpark (`k=1`), Decode cannot amortize that `17.9 ms` step across `3–5` speculative tokens/cycle.
  - **Why `1P` queues at short ISL (`512–1K`) while saturating cleanly at `32K–128K`:** Packed `1P` (`T=2048` 20L Enc + `T=512` 20L CED Dec) runs at **`125.7 ms/step`** (`107.79 ms` pure TPU Ops, `130,342 input tok/s` ceiling — matching measured `128K/256 c=16` `130,428 tok/s` to `0.1%`). At short `512–1K` ISL, lockstep `EP=8` dummy-rank padding, `11.25 ms/step` DSA straggler `all-gather` stalls (`306×` slower than non-DSA layers), `max_num_seqs=16` producer slot limits, and `3,596` `kv_connector_no_forward` empty host polls cap `1P` intake at `19.7–39.2 req/s` (`12.4%–25.4%` of packed ceiling), starving `3D` (`9.9%–44.0%` slot occupancy) and queueing TTFT at `c=512..2048`.
- **Empirical Ratio Crossover (`1P3D` vs. `2P2D` vs. `3P1D`):**
  - **Decode-heavy short contexts (`512/256`, `1K/256`, `1K/960`):** **`1P3D`** delivers the highest output throughput (`1K/960 c=256`: **`11,470.7`** vs. `2P2D 9,998.2` vs. `3P1D 8,806.5 tok/s`) and lowest TPOT (`15.88–19.06 ms`), while **`3P1D`** cuts `512/256 c=256` TTFT `-22.9%` (`1,870 → 1,442 ms`) at the cost of higher Decode TPOT (`26.37 ms`).
  - **Prefill-heavy long contexts (`32K–64K`):** Moving to **`2P2D`** or **`3P1D`** eliminates `1P` saturation *despite* the `T=64` Decode compile-bucket penalty on `2P2D`/`3P1D`, lifting `32K/256 c=32` **`+15.4%`** (`848.2 → 979.0 tok/s`, `-17.7%` TTFT `2,958 → 2,434 ms`) on `2P2D` and **`+15.5%`** (`980.0 tok/s`, `-16.7%` TTFT `2,463 ms`) on `3P1D` (exceeding collocated `4×DP=8` `954.1 tok/s`), and lifting `64K/256 c=16` **`+12.0%`** (`394.3 → 441.6 tok/s` on `2P2D`). All three ratios passed `4/4` (`100%`) Needle-in-a-Haystack up to `120K`, and `1P3D` scored `96/100` (`96.0% ± 2.0%`, custom 100q script) on GSM8K (`2P2D`/`3P1D` GSM8K not run).
  - **Next-step path to beat collocated serving:** Pair **`2P2D`** with **DSpark `K=5` enabled on pure-Decode `2D` workers** (where absence of mixed prefill chunks also eliminates collocated CED Context-KV aux-hidden contamination) plus background `TPURaidenConnector` polling off the `_dp_coordinated_step` critical path.

---

## 11. `sglang-torchtpu` Optimization Progression & XProf Findings (TPU v7x-16)

Both configurations ran on `docker.io/lmsysorg/sglang:nightly-dev-tpu-20261230-9f14796` as **`4 × (TP=8/attn_dp=8/EP=8)`** single-host replicas across 4 hosts (`16` chips / `32` TensorCores, zero inter-host ICI, `--kv-cache-dtype bfloat16`), routed by `prefix_router.py --mode least_inflight` (`0` failed requests):

| Configuration | Configuration Delta | `512/256 c=1` | `1K/960 c=256` | `1K/960 c=512` (1-wave) | `1K/960 c=1024` | `1K/960 c=2048` | `128K c=1` TTFT | `32K c=64` Cold | `32K p30.4K c=64` | Outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (Cold)** (`baseline-cold`) | Radix off, `k=1`, legacy `gmm_v2` + two-level AR + DP-Attn AG, DVFS P7 | `47.5` (`19.44ms`) | `9,311.6` | `14,397.4` | `22,380.9` | `27,776.3` | `32,366 ms` | `714.4` | `719.0` *(cold)* | Baseline (`24/24`, `0` fails; baseline XProf) |
| **Optimized (Fused EP + DSpark)** (`optimized-fused-ep-dspark`) | + `push_fused_moe` FP4 (`SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=auto`) + `SGLANG_SHARED_EXPERT_TP1=1` + Radix + SWA replay + DSpark `K=5` + prefill delayer + SC/RDMA flags | **`113.1`** (`6.86ms`) | **`20,386.3`** (`8.08ms`) | **`30,983.3`** (`29,514` 2-wave `n=3`) | **`38,699.8`** (`41,985` `n=3`) | **`45,923.2`** (`25.46ms`) | **`18,917 ms`** | **`917.8`** (`921` `n=3`) | **`3,240.9`** (`3,705` `n=3`) | **Selected Champion:** `2.15×` `c=512`, `1.65×` `c=2048`, `4.51×` (`5.15×` `n=3`) `32K` PC vs. cold baseline; `gsm8k 90.5%`, Needle `4/4` |

**XProf Verified Findings (`sglang-torchtpu`, TPU v7x-16):**
- Baseline: [sglang_v7x16_baseline_cold_xprof.md](results/v7x-16/tpu-agent-suite/diagnostics/sglang_v7x16_baseline_cold_xprof.md) · Optimized: [sglang_v7x16_optimized_fused_ep_dspark_xprof.md](results/v7x-16/tpu-agent-suite/diagnostics/sglang_v7x16_optimized_fused_ep_dspark_xprof.md)
- **Target blocking collectives eliminated (`-100%`):** `push_fused_moe` + `SGLANG_SHARED_EXPERT_TP1=1` dropped target `distributed_all_reduce` + DP-Attn `all-gather` from `3.37 / 5.31 / 82.69 ms` to **`0.00 ms`** across all 3 phases, cutting `prefill_32k` MoE+collectives **`2.34×`** (`150.54 → 64.39 ms/1024-tok chunk`) and steady chunk cadence `-25.3%` (`250.15 → 186.88 ms`), while lifting async overlap to `90.2%–96.2%` and reducing peak HBM by `-3.1 GiB` (`88.3 → 85.2 GiB`).
- **Remaining headroom vs. `vllm-torchtpu`:** (i) dual host↔TPU sync gaps in DSpark (`10.08 ms/cycle` = `31.2%` wall in `decode_c16`; `12.73 ms/cycle` = `20.8%` in `decode_c256`), (ii) SWA bounded-replay unvectorized TensorCore `gather_fusion` (`attention_backend.py:1088-1089` + `paged_swa`: `28.56 ms/chunk` = `15.3%` prefill wall; `9.12 ms` = `14.9%` `decode_c256` wall), (iii) `selection.py:64` `gather_fusion` (`13.88 ms/chunk` prefill), (iv) `3×/cycle` `cos_sin_cache_hbm_ref` full-table transpose (`1.04 ms/cycle`), (v) 40-layer prefill (no 20L CED path), and (vi) legacy collectives in the 3L DSpark draft (`0.36 / 1.19 ms`).

---

## 12. TPU v7x-16 Complete Replicate Variance (`n=3`, 4 Matched 16-Chip Workloads)

All `v7x-16` replicates ran `r1`, `r2`, `r3` back-to-back with cache flush on one live deployment (`effective deployment n=1`, `0` failed requests):

| Engine & Configuration | Case (`num_requests`) | Replicate Values (`output tok/s`) | Mean ± SD (`tok/s`) | CV | Mean TTFT p50 | Mean TPOT p50 |
|---|---|---|---:|---:|---:|---:|
| `vllm-torchtpu` Opt (`4 × DP=8/EP=8`) | `1K/960 c=512` (`n=1024`, 2-wave) | `22,203.0`, `22,710.3`, `16,663.7` | `20,525.7 ± 3,354.2` | `16.3%` | `582.9 ms` | `24.17 ms` |
| `vllm-torchtpu` Opt (`4 × DP=8/EP=8`) | `1K/960 c=1024` (`n=2048`, 2-wave) | `47,830.4`, `45,038.8`, `44,679.0` | **`45,849.4 ± 1,725.0`** | `3.8%` | `692.9 ms` | `15.05 ms` |
| `vllm-torchtpu` Opt (`4 × DP=8/EP=8`) | `32K/256 c=64` (`n=128`, cold) | `1,636.8`, `1,695.7`, `1,920.3` | **`1,750.9 ± 149.6`** | `8.5%` | `2,112.5 ms` | `20.46 ms` |
| `vllm-torchtpu` Opt (`4 × DP=8/EP=8`) | `32K p30.4K hr100 c=64` (`n=128`) | `4,590.9`, `4,467.3`, `4,676.3` | **`4,578.2 ± 105.1`** | `2.3%` | `333.8 ms` | `9.29 ms` |
| `vllm-torchtpu` Tuned (`DP=32/EP=32`) | `1K/960 c=512` (`n=1024`, 2-wave) | `9,961.1`, `9,897.6`, `9,450.8` | `9,769.9 ± 278.1` | `2.8%` | `1,766.3 ms` | `48.97 ms` |
| `vllm-torchtpu` Tuned (`DP=32/EP=32`) | `1K/960 c=1024` (`n=2048`, 2-wave) | `24,719.3`, `23,420.3`, `23,134.0` | `23,757.9 ± 844.8` | `3.6%` | `1,355.5 ms` | `33.60 ms` |
| `vllm-torchtpu` Tuned (`DP=32/EP=32`) | `32K/256 c=64` (`n=128`, cold) | `701.5`, `724.0`, `778.6` | `734.7 ± 39.6` | `5.4%` | `4,819.5 ms` | `60.68 ms` |
| `vllm-torchtpu` Tuned (`DP=32/EP=32`) | `32K p30.4K hr100 c=64` (`n=128`) | `1,754.9`, `1,571.9`, `1,887.8` | `1,738.2 ± 158.6` | `9.1%` | `810.9 ms` | `29.02 ms` |
| `sglang-torchtpu` Opt (`4 × TP=8/DP=8/EP=8`) | `1K/960 c=512` (`n=1024`, 2-wave) | `27,664.5`, `29,396.2`, `31,481.3` | **`29,514.0 ± 1,911.1`** | `6.5%` | `951.0 ms` | `11.66 ms` |
| `sglang-torchtpu` Opt (`4 × TP=8/DP=8/EP=8`) | `1K/960 c=1024` (`n=2048`, 2-wave) | `42,750.5`, `40,600.0`, `42,603.9` | `41,984.8 ± 1,201.5` | `2.9%` | `1,320.8 ms` | `18.02 ms` |
| `sglang-torchtpu` Opt (`4 × TP=8/DP=8/EP=8`) | `32K/256 c=64` (`n=128`, cold) | `925.2`, `911.7`, `925.6` | `920.9 ± 7.9` | `0.9%` | `6,829.5 ms` | `30.82 ms` |
| `sglang-torchtpu` Opt (`4 × TP=8/DP=8/EP=8`) | `32K p30.4K hr100 c=64` (`n=128`) | `3,763.4`, `3,816.4`, `3,535.8` | `3,705.2 ± 149.1` | `4.0%` | `1,121.8 ms` | `10.10 ms` |

---

## 13. Raw Artifacts & Reproducibility Index

- **Cloud TPU `v7x-16`:** [results/v7x-16/vllm-torchtpu/](results/v7x-16/vllm-torchtpu/) · [results/v7x-16/sglang-torchtpu/](results/v7x-16/sglang-torchtpu/) · [results/v7x-16/tpu-agent-suite/](results/v7x-16/tpu-agent-suite/) · [manifests/v7x-16/](manifests/v7x-16/)
- **Cloud TPU `v7x-8`:** [results/v7x-8/vllm-torchtpu/](results/v7x-8/vllm-torchtpu/) · [results/v7x-8/sglang-torchtpu/](results/v7x-8/sglang-torchtpu/) · [results/v7x-8/tpu-agent-suite/](results/v7x-8/tpu-agent-suite/) · [manifests/v7x-8/](manifests/v7x-8/)
- **Cloud TPU `v5p-16`:** [results/v5p-16/vllm-torchtpu/](results/v5p-16/vllm-torchtpu/) · [results/v5p-16/sglang-torchtpu/](results/v5p-16/sglang-torchtpu/) · [results/v5p-16/tpu-agent-suite/](results/v5p-16/tpu-agent-suite/) · [manifests/v5p-16/](manifests/v5p-16/)
- **TPU `v5p` compatibility & optimization patches:** [patches/](patches/)
- **Benchmark, table & chart scripts:** [scripts/](scripts/)
