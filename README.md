# DeepSeek-V4.1-Flash-1214 on Cloud TPU (PyTorch/TPU)

End-to-end **PyTorch/TPU (`torch_tpu`)** serving benchmarks, analytic roofline modeling, XProf profiling, and runtime/kernel optimizations for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** using **`vllm-torchtpu`** and **`sglang-torchtpu`** across Cloud TPU **`v7x-16`**, **`v7x-8`**, and **`v5p-16`**.

- **Cloud TPU `v7x-16` (16 chips / 32 TensorCores, `2x2x4`):**
  - **`vllm-torchtpu` Optimized (`4 × DP=8/EP=8` single-host replicas, zero inter-host ICI, FP8 KV):** Moving from full-slice `DP=32/EP=32` to `4 × DP=8/EP=8` with 20-layer CED prefill, `agentx-dp8-ep-dspark`, host-local `/dev/shm` Engram, DSpark `K=5`, prefix caching + SWA bounded replay, and DVFS P7 leads **`32/36`** shared workloads against optimized `sglang-torchtpu` and sweeps **`36/36`** workloads (**`1.29×–5.06×`**) against identical-flag full-slice `DP=32/EP=32` (matched DVFS P7). Reaches **`45,849.4 ± 1,725.0 tok/s`** (`2,866 tok/s/chip`, within-server `n=3`, `+9.2%` vs. `sglang-torchtpu`) on steady-state 2-wave `1K/960 c=1024`, **`48,797.0 tok/s`** (`3,050/chip`, `n=1`) on `1K/960 c=2048`, **`49,978.6 tok/s`** (`3,124/chip`) on synchronized 1-wave `1K/960 c=512` *(2-wave `n=3`: `20,525.7 ± 3,354.2 tok/s`)*, cuts `128K` cold TTFT **`5.35×`** vs. cold `DP=32` baseline (`33.52s → 6.26s`, **`3.02×`** lower than `sglang-torchtpu`), and hits **`4,633.5 tok/s`** (`n=3` **`4,578.2 ± 105.1`**) on `32K` `95%`-prefix-hit `c=64`. Accuracy: **`94.5%`** `gsm8k` (`n=200`), **`4/4`** Needle (`~116K` actual tokens).
  - **`sglang-torchtpu` Optimized (`4 × TP=8/attn_dp=8/EP=8` single-host replicas, zero inter-host ICI, BF16 KV):** Fused-EP FP4 MoE (`push_fused_moe` + `SGLANG_SHARED_EXPERT_TP1=1`) + DSpark `K=5` + RadixAttention reaches **`45,923.2 tok/s`** (`2,870/chip`, `1.65×` vs. cold baseline) on `1K/960 c=2048`, **`41,984.8 ± 1,201.5 tok/s`** (`n=3`) on `1K/960 c=1024`, achieves **`2.05×` lower decode TPOT p50** on `64K/256 c=32` (`8.90` vs. `18.23 ms`) and **`1.29×` lower TPOT p50** on `128K/256 c=16` (`9.68` vs. `12.53 ms`), and leads **`4/36`** 2-wave mixed prefill+decode workloads including `1K/960 c=256` (`20,386.3` vs. `15,959.5 tok/s`, `+27.7%`), `512/256 c=1024` (`26,035.8` vs. `21,628.7 tok/s`, `+20.4%`), and 2-wave `1K/960 c=512` `n=3` replicates (**`29,514.0 ± 1,911.1`** vs. `20,525.7 ± 3,354.2 tok/s`, **`1.44×`**). Accuracy: **`90.5%`** `gsm8k` (`n=200`), **`4/4`** Needle.
  - **`vllm-torchtpu` Stage-3 Raiden Prefill/Decode Disaggregation (`1P3D`, `2P2D`, `3P1D`, `k=1` decode, `n=1`):** Intra-slice multi-host PD disaggregation over 4 single-host `DP=8/EP=8` replicas holds isolated decode TPOT p50 at **`15.53–16.59 ms`** for low-concurrency short (`c<=16`) and long (`32K–128K c<=64`) traffic on `1P3D` (rising to `16.87–22.07 ms` at short `c=64..1024` and `34.55 ms` at `1K/960 c=2048`), reaching **`21,945.6 tok/s`** on `1K/960 c=2048` (`0.45×` collocated `4 × DP=8` with DSpark `K=5`, because Raiden PD currently runs non-speculative `k=1` decode; `9` failed chunked HTTP responses occurred at `1P3D c=1024`, `0` elsewhere). Ratio crossover: **`1P3D`** leads short decode-heavy traffic (`1K/960 c=256`: `11,470.7` vs. `2P2D 9,998.2` vs. `3P1D 8,806.5 tok/s`, though confounded by a `T=64` Decode compile-bucket floor on `2P2D`/`3P1D`), while **`2P2D`** and **`3P1D`** lead long prefill-heavy traffic *despite* that Decode bucket penalty (`32K/256 c=32`: `2P2D 979.0 tok/s` [`+15.4%`, `-17.7%` TTFT] and `3P1D 980.0 tok/s` [`+15.5%`, `-16.7%` TTFT] vs. `1P3D 848.2 tok/s`; `64K/256 c=16`: `2P2D 441.6` vs. `1P3D 394.3 tok/s`, **`+12.0%`**). Accuracy: `96/100` (`96.0% ± 2.0%`, custom 100q script) on `1P3D`, **`4/4`** Needle across all three ratios.
- **Cloud TPU `v7x-8` (8 chips / 16 TensorCores, `2x2x2`):**
  - **`vllm-torchtpu` (`DP=16/EP=16`, FP8 KV):** Improves 1-wave `1K/960 c=512` **`2.00×`** vs. cold 40L baseline (**`29,719.8 tok/s`** / `3,715 tok/s/chip`; `n=3` **`28,573.6 ± 2,794.8`**), boosts `512/256 c=1` **`4.06×`** (`58.0 → 235.4 tok/s`), cuts `128K` cold TTFT **`1.97×`** (`19.47s → 9.88s`), and reaches `1,508.7 tok/s` on `32K` `95%`-prefix-hit `c=32`. Accuracy: **`91.5%`** `gsm8k` (`n=200`), **`4/4`** Needle.
  - **`sglang-torchtpu` (`2 × TP=8/attn_dp=8/EP=8`, BF16 KV):** Improves `1K/960 c=512` **`2.02×`** vs. cold baseline (**`21,936.1 tok/s`** / `2,742/chip`; 2-wave `n=3` `21,513.1 ± 382.4`), leads `1K/960 c=256` (**`16,124.1 tok/s`**, `2.18×` vs. `vllm-torchtpu`), and leads `32K` `95%`-prefix-hit `c=32` (**`1,817.0 tok/s`**, `+20.4%` vs. `vllm-torchtpu`). Accuracy: **`90.5%`** `gsm8k` (`n=200`), **`4/4`** Needle.
- **Cloud TPU `v5p-16` (16 chips, `2x2x4`):**
  - **`sglang-torchtpu` (`DP=16/EP=16`, INT8 W8A8 dense + block-512 INT8 MoE, BF16 KV):** Load-time INT8 requantization (`918 TOP/s` INT8 MXU), VMEM Pallas mHC Sinkhorn-20, 8-lane SparseCore Top-K zero-gather, DSpark `K=5`, and `6.08×` KV-pool expansion improves `1K/960 c=512` **`2.48×`** vs. cold baseline (**`6,637.9 tok/s`** / `415/chip`; `n=3` **`6,688.8 ± 144.1`**) and lifts `32K` `95%`-prefix-hit `c=32` to **`827.1 tok/s`** single-run (`12.21×` vs. baseline cold) / **`747.0 ± 102.2`** `n=3` (`11.02×`). Accuracy: **`94.0%`** `gsm8k` (`n=200`), **`4/4`** Needle.
  - **`vllm-torchtpu` (`DP=16/EP=16`, MXFP4 MoE + FP8 dense, FP8 KV):** Enabling upstream split-encoder `pred[T]` padded-token masking (`TPU_MOE_SKIP_PADDED_TOKENS=1`, cutting Encoder MoE `-74.3%`, improving `29/29` workloads on `mnbt=512` with `1K/960 c=512` `n=3` `4,880.3 ± 332.5 tok/s`) and closing the `128→1024` compile-bucket gap (`mnbt=1024`, `compile_sizes=[64, 128, 256, 1024]`, targeted `11/29`-case `n=1` sweep) lifts `1K/960 c=512` to **`5,594.8 tok/s`** (`350/chip`, `n=1`, **`6.86×`** vs. cold 40L baseline `815.5 tok/s`, **`+50.5%`** vs. prior unmasked champion `n=3` mean `3,718.4 ± 219.0` / `+60.0%` vs. `rep1` `3,497.0`, closing the peak gap to `sglang-torchtpu` from `1.90×` to `1.19×` with `-24.7%` lower TTFT), reaches **`68.8 tok/s`** warm `n=1` on `512/256 c=1` (`+7.1%` / `<1 SD` vs. `sglang-torchtpu` `n=3` mean `64.2 ± 4.9`, `+17.0%` vs. `rep1` `58.8`, `4.13×` lower TTFT; `1.91×` vs. prior vLLM `n=3` mean `36.0 ± 6.9`), and cuts `32K–128K` cold TTFT **`8.60×–9.92×`** vs. cold 40L baseline (`32K`: `6.45s`, `64K`: `11.77s`, `128K`: `24.51s` — **`3.55×–3.94×`** lower TTFT and **`2.38×–3.04×`** higher tok/s than `sglang-torchtpu`). Accuracy: `97/100` (`97.0% ± 1.7%`, custom 100q script on masked `mnbt=512`), **`4/4`** Needle across all 3 masked configs (`6.07s–21.22s`).

---

## Model, Framework & Hardware

| Component | Details |
|---|---|
| **Model & License** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` — **MIT License** (permissive commercial use, modification, and redistribution; no territorial, revenue, or user-count restrictions; full text in [docs/MODEL_LICENSE](docs/MODEL_LICENSE)) |
| **Architecture & Precision** | `552.28B` backbone (`~552B` per model card; `40` layers: L0–1 SWA, L2–19 Causal Encoder, L20–39 Decoder; `384` routed MoE experts top-6 + `1` shared expert; CSA2 sparse attention with hierarchical FP8 indexer; `4`-stream mHC Sinkhorn) + `14.10B` 3-layer DSpark speculative head + `196.61B` CPU-offloaded Engram tables (`7.63B` active prefill / `15.92B` active decode; exact `config.json` accounting in [deepseek_v41_flash_v7x16_roofline.json](results/v7x-16/tpu-agent-suite/roofline/deepseek_v41_flash_v7x16_roofline.json)). Checkpoint weights: **MXFP4** routed MoE + **FP8** dense (retained natively on `v7x-16`, `v7x-8`, and `v5p-16` `vllm-torchtpu`; load-time requantized to **INT8 W8A8** dense + block-512 **INT8** MoE on `v5p-16` `sglang-torchtpu`). KV cache flags: **`fp8`** on `vllm-torchtpu` vs. **`bfloat16`** on `sglang-torchtpu`. |
| **Engines (PyTorch/TPU only)** | `vllm-torchtpu` (`nightly-20261217-3931756-v0.34.0` + `vllm-torchtpu` branch `forge/n7ppbnvn/dsv41-28-register`; `v5p` adds [patches/vllm_dsv41_v5p_compat.patch](patches/vllm_dsv41_v5p_compat.patch)) and `sglang-torchtpu` (`nightly-dev-tpu-20261230-9f14796` on `v7x-16`/`v7x-8`; `nightly-dev-tpu-20261225-b502d91` + [patches/apply_sglang_dsv41_v5p_compat.py](patches/apply_sglang_dsv41_v5p_compat.py) & [patches/apply_sglang_dsv41_v5p_opt.py](patches/apply_sglang_dsv41_v5p_opt.py) on `v5p-16`) |
| **Cloud TPU `v7x-16`**[^v7x] | `2x2x4` copper sub-cube (no optical wraparound) = `16` physical chips / `32` logical TensorCores across `4` hosts × `4` chips/host; `96 GiB` HBM/TC (`192 GiB`/chip = `3,072 GiB`/slice); `3,690 GB/s` HBM BW/TC (`7,380 GB/s`/chip); `2,307 TFLOP/s` FP8 MXU/TC (`4,614 TFLOP/s`/chip); `960 GB` host RAM/host (`3,840 GB`/slice) |
| **Cloud TPU `v7x-8`**[^v7x] | `2x2x2` = `8` physical chips / `16` logical TensorCores across `2` hosts × `4` chips/host; `1,536 GiB` HBM/slice; `1,920 GB` host RAM/slice |
| **Cloud TPU `v5p-16`**[^v5p] | `2x2x4` = `16` physical chips (Megacore, `1` logical device/chip) across `4` hosts × `4` chips/host; `95 GiB` user-allocatable HBM/chip (`1,520 GiB`/slice); `2,765 GB/s` HBM BW/chip; `459 TFLOP/s` BF16/FP8 MXU & `918 TOP/s` INT8 MXU/chip; `1,200 GB/s` bidi ICI/chip; `448 GB` host RAM/host |

[^v7x]: Cloud TPU 7x (Ironwood) public hardware specifications: [Google Cloud TPU 7x documentation](https://docs.cloud.google.com/tpu/docs/tpu7x).
[^v5p]: Cloud TPU v5p public hardware specifications: [Google Cloud TPU v5p documentation](https://docs.cloud.google.com/tpu/docs/v5p).

---

## Shared Benchmark Protocol & Caveats

All collocated benchmark suites across `v7x-16`, `v7x-8`, and `v5p-16` recorded **`0` failed requests** (`36`-case matrix on `v7x-16` including 7 high-concurrency `scale_16chip` cases up to `c=2048` and `128K c=16`; `29`-case matrix on `v7x-8` and `v5p-16`). In the Stage-3 Raiden PD disaggregation sweep on `v7x-16`, `2P2D`, `3P1D`, and `22/24` `1P3D` cases recorded `0` failed requests, while `1P3D` `c=1024` recorded **`9` failed chunked HTTP responses** (`8/2048` on `512/256 c=1024` and `1/2048` on `1K/960 c=1024`, `TransferEncodingError: 400`). Cell format: `output tok/s` \| `TTFT p50` \| `TPOT p50` (`n=1` per cell unless labeled `n=3`).

> **Important Protocol Disclosures:**
> - **Synthetic prompts & DSpark acceptance:** Throughput suites used [scripts/benchmark_serving.py](scripts/benchmark_serving.py) with synthetic 128-word prompts, `temperature=0.0`, and `--ignore-eos`, which can induce repetitive token loops and elevate DSpark speculative acceptance above natural-language traffic.
> - **Precision & KV cache differences:** Across all three topologies, `vllm-torchtpu` used `--kv-cache-dtype fp8` and 20-layer CED prefill (`execution=ced`), whereas `sglang-torchtpu` used `--kv-cache-dtype bfloat16` and 40-layer prefill (and additionally load-time requantized weights to native `torch.int8` on `v5p-16`).
> - **Replicate structure, wave count, clock state & accuracy harnesses:** `1K/960 c=512` single-run cases used `num_requests=512` (1 synchronized wave), whereas `v7x-16` `c=512` replicates used `num_requests=1024` (2 waves, exposing `vllm`'s mixed prefill+decode CED DSpark drop documented in [APPENDIX.md](APPENDIX.md)). All `n=3` replicates are within-server repeated runs on one live deployment (`effective deployment n=1`), baselines are `n=1`, and cold suites run with `warmup=0`. On `v7x-16`, `vllm-torchtpu`'s cold baseline (`dp32-ep32-baseline-cold`) ran at nominal DVFS (`time_scale_multiplier=1.0`), `DP=32/EP=32`, and cross-host Gloo Engram, whereas `vllm-torchtpu` optimized arms (`4 × DP=8/EP=8` and tuned `DP=32/EP=32`) ran with `--xla_tpu_dvfs_p_state=7` (`+15.8%` TPU clock boost, `time_scale_multiplier=1.15789`) and host-local `/dev/shm` Engram (and `sglang-torchtpu` baseline already ran `4 × DP=8` with `dvfs_p_state=7`); therefore Table 2's `vllm` baseline-to-optimized ratios reflect the combined effect of topology, software optimizations, and `+15.8%` DVFS P7 clock scaling, whereas Table 1's `4 × DP=8/EP=8` vs. tuned `DP=32/EP=32` comparison is 100% matched on DVFS P7 and all flags. On `v7x-16` and `v7x-8`, `gsm8k` ran `lm_eval 0.5.0.dev1` (`max_gen_toks=512`) on vLLM vs. `lm_eval 0.4.13` (`max_gen_toks=1024`) on SGLang; on `v5p-16`, both matched `max_gen_toks=512`. Needle `32K–120K` (`~30.9K–116.0K` actual tokens) ran sequentially without flushing prefix cache between lengths.

---

## Main Results: Cloud TPU `v7x-16` (16 Chips / 32 TensorCores, `2x2x4`)

Raw JSONs: [results/v7x-16/](results/v7x-16/) · Full 36-case comparison: [comparisons/v7x-16-vllm-vs-sglang.md](comparisons/v7x-16-vllm-vs-sglang.md)

### 1. Matched 16-Chip Engine & Controlled Topology Comparison (TPU `v7x-16`)

| Workload (`ISL/OSL`, conc.) | `vllm-torchtpu` Opt (`4 × DP=8/EP=8`) | `vllm-torchtpu` Tuned (`DP=32/EP=32`) | `sglang-torchtpu` Opt (`4 × TP=8/DP=8/EP=8`) | Direct Comparison (`vLLM 4×DP8` vs. `SGLang` \| vs. `DP=32`) |
|---|---:|---:|---:|---|
| `512/256 c=1` (cold) | **`255.1 tok/s`** \| **`149.9 ms`** \| `3.48 ms` | `174.3` \| `305.7 ms` \| `4.69 ms` | `113.1` \| `371.6 ms` \| `6.86 ms` | **vLLM `2.26×`** vs. SGLang \| **`1.46×`** vs. DP32 |
| `1K/960 c=64` (cold) | **`12,582.7 tok/s`** \| **`278.1 ms`** \| `4.38 ms` | `4,843.4` \| `591.1 ms` \| `11.94 ms` | `7,672.8` \| `656.9 ms` \| `6.33 ms` | **vLLM `+64.0%`** vs. SGLang \| **`2.60×`** vs. DP32 |
| `1K/960 c=256` (2-wave) | `15,959.5 tok/s` \| **`395.1 ms`** \| `15.13 ms` | `6,946.9` \| `1,261 ms` \| `32.73 ms` | **`20,386.3`** \| `889.8 ms` \| **`8.08 ms`** | **SGLang `+27.7%`** vs. vLLM \| **`2.30×`** vs. DP32 |
| `1K/960 c=512` (1-wave) | **`49,978.6 tok/s`** (`3,124/ch`) \| **`1,042 ms`** \| `5.47 ms` | `9,879.8` \| `1,985 ms` \| `49.65 ms` | `30,983.3` (`1,936/ch`) \| `2,594 ms` \| `9.24 ms` | **vLLM `+61.3%`** 1-wave; **SGLang `1.44×`** 2-wave `n=3` \| **`5.06×`** vs. DP32 |
| `1K/960 c=1024` (2-wave) | **`47,255.0 tok/s`** (`2,953/ch`) \| **`720.6 ms`** \| `14.66 ms` | `23,443.8` \| `1,434 ms` \| `32.78 ms` | `38,699.8` (`2,419/ch`) \| `1,293 ms` \| `18.39 ms` | **vLLM `+22.1%`** (`n=3`: **`45,849`** vs. `41,985`, `+9.2%`) \| **`2.02×`** vs. DP32 |
| `1K/960 c=2048` (1-wave) | **`48,797.0 tok/s`** (`3,050/ch`) \| **`3,313 ms`** \| `14.27 ms` | `37,767.6` \| `5,866 ms` \| `26.91 ms` | `45,923.2` (`2,870/ch`) \| `7,836 ms` \| `25.46 ms` | vLLM `+6.3%` *(n=1)*, **`2.36×` lower TTFT** \| **`1.29×`** vs. DP32 |
| `32K/256 c=64` (cold) | **`1,611.2 tok/s`** \| **`2,209 ms`** \| `24.76 ms` | `696.8` \| `4,778 ms` \| `61.24 ms` | `917.8` \| `6,846 ms` \| `30.92 ms` | **vLLM `+75.6%`** (`n=3`: **`1,751`** vs. `921`, **`1.90×`**) \| **`2.31×`** vs. DP32 |
| `64K/256 c=32` (cold) | **`797.5 tok/s`** \| **`3,618 ms`** \| `18.23 ms` | `376.5` \| `7,886 ms` \| `43.86 ms` | `528.6` \| `12,801 ms` \| **`8.90 ms`** | **vLLM `+50.9%`**, **`3.54×` lower TTFT**; **SGLang `2.05×` lower TPOT** \| **`2.12×`** vs. DP32 |
| `128K/256 c=1` (cold) | **`35.6 tok/s`** \| **`6,262 ms`** \| `3.61 ms` | `14.8` \| `15,759 ms` \| `4.96 ms` | `12.3` \| `18,917 ms` \| `7.48 ms` | **vLLM `2.90×` tok/s**, **`3.02×` lower TTFT** \| **`2.41×`** vs. DP32 |
| `128K/256 c=16` (cold) | **`301.2 tok/s`** \| **`6,445 ms`** \| `12.53 ms` | `106.5` \| `14,843 ms` \| `72.00 ms` | `144.1` \| `25,573 ms` \| **`9.68 ms`** | **vLLM `2.09×` tok/s**, **`3.97×` lower TTFT**; **SGLang `1.29×` lower TPOT** \| **`2.83×`** vs. DP32 |
| `32K/256 c=32` (`30.4K` PC) | **`4,096.6 tok/s`** \| **`279.3 ms`** \| `5.29 ms` | `961.3` \| `781.9 ms` \| `28.33 ms` | `1,831.9` \| `938.7 ms` \| `9.29 ms` | **vLLM `2.24×` tok/s**, **`3.36×` lower TTFT** \| **`4.26×`** vs. DP32 |
| `32K/256 c=64` (`30.4K` PC) | **`4,633.5 tok/s`** \| **`317.7 ms`** \| `9.45 ms` | `1,718.2` \| `819.5 ms` \| `30.01 ms` | `3,240.9` \| `1,118 ms` \| `10.48 ms` | **vLLM `+43.0%`** (`n=3`: **`4,578`** vs. `3,705`, `+23.6%`) \| **`2.70×`** vs. DP32 |

![TPU v7x-16 Short-Context Throughput Scaling](assets/v7x-16/01_vllm_vs_sglang_throughput_scaling.png)

### 2. Optimization Gains vs. Own Cold Baseline (TPU `v7x-16`)

> *Baseline parity note:* `vllm-torchtpu` Cold Baseline (`dp32-ep32-baseline-cold`) ran on `DP=32/EP=32` with nominal DVFS (`time_scale_multiplier=1.0`) and cross-host Gloo Engram, whereas `vllm-torchtpu` Optimized (`4 × DP=8/EP=8`) added `--xla_tpu_dvfs_p_state=7` (`+15.8%` TPU clock), host-local `/dev/shm` Engram, single-host `4 × DP=8` topology, 20L CED, DSpark `K=5`, and prefix caching. `sglang-torchtpu` Cold Baseline already ran on `4 × DP=8/EP=8` with `dvfs_p_state=7` and host-local Engram.

| Engine & Workload | Cold Baseline | Optimized | Improvement vs. Own Baseline |
|---|---:|---:|---|
| **`vllm-torchtpu`** `512/256 c=1` | `49.8 tok/s` (`551.2 ms` TTFT, `DP=32`, DVFS `1.0×`) | **`255.1 tok/s`** (`149.9 ms`, `4× DP=8`, DVFS `1.16×`) | **`5.13×` tok/s**, **`3.68×` lower TTFT** *(incl. topo + DVFS P7)* |
| **`vllm-torchtpu`** `1K/960 c=512` (1-wave) | `13,455.7 tok/s` (`34.44 ms` TPOT) | **`49,978.6 tok/s`** (`5.47 ms` TPOT) | **`3.71×` tok/s** *(2-wave `n=3`: `20,525.7 ± 3,354.2`; incl. topo + DVFS P7)* |
| **`vllm-torchtpu`** `1K/960 c=1024` (2-wave) | `23,328.2 tok/s` (`41.18 ms` TPOT) | **`47,255.0 tok/s`** (`45,849.4 ± 1,725.0` `n=3`) | **`2.03×` tok/s** (`1.97×` `n=3`; incl. topo + DVFS P7) |
| **`vllm-torchtpu`** `1K/960 c=2048` (1-wave) | `33,852.8 tok/s` (`49.41 ms` TPOT) | **`48,797.0 tok/s`** (`14.27 ms` TPOT) | **`1.44×` tok/s** *(incl. topo + DVFS P7)* |
| **`vllm-torchtpu`** `128K/256 c=1` TTFT | `33,522 ms` (`40L DP=32`) | **`6,262 ms`** (`20L CED 4× DP=8`) | **`5.35×` lower TTFT** (`5.30×` tok/s; incl. topo + DVFS P7) |
| **`vllm-torchtpu`** `32K/256 c=64` (`30.4K` PC) | `306.5` (base cold) / `1,611.2` (opt cold) | **`4,633.5 tok/s`** (`4,578.2 ± 105.1` `n=3`) | **`2.88×` pure PC**; **`15.12×` combined** vs. base cold |
| **`sglang-torchtpu`** `512/256 c=1` | `47.5 tok/s` (`19.44 ms` TPOT, `4× DP=8`, DVFS P7) | **`113.1 tok/s`** (`6.86 ms` TPOT, `4× DP=8`, DVFS P7) | **`2.38×` tok/s** |
| **`sglang-torchtpu`** `1K/960 c=512` (1-wave) | `14,397.4 tok/s` (`31.36 ms`) | **`30,983.3 tok/s`** (`29,514.0 ± 1,911.1` 2-wave `n=3`) | **`2.15×` tok/s** |
| **`sglang-torchtpu`** `1K/960 c=2048` (1-wave) | `27,776.3 tok/s` (`60.11 ms`) | **`45,923.2 tok/s`** (`25.46 ms`) | **`1.65×` tok/s** |
| **`sglang-torchtpu`** `128K/256 c=1` TTFT | `32,366 ms` | **`18,917 ms`** | **`1.71×` lower TTFT** |
| **`sglang-torchtpu`** `32K/256 c=64` (`30.4K` PC) | `719.0` (base cold) / `917.8` (opt cold) | **`3,240.9 tok/s`** (`3,705.2 ± 149.1` `n=3`) | **`3.53×` pure PC**; **`4.51×` single / `5.15×` `n=3`** vs. base cold |

![TPU v7x-16 Controlled Topology Comparison & Replicates](assets/v7x-16/02_topology_ablation_and_replicates.png)

![TPU v7x-16 Long Context TTFT and Prefix Caching](assets/v7x-16/03_long_context_ttft_and_prefix_cache.png)

![TPU v7x-16 Efficiency Frontier and 3-Topology Scaling](assets/v7x-16/04_tpot_pareto_and_3topology_scaling.png)

### 3. Stage-3 Raiden Prefill/Decode Disaggregation (`1P3D`, `2P2D`, `3P1D` on TPU `v7x-16`)

Full ratio table & accuracy: [comparisons/v7x-16-raiden-pd-disaggregation.md](comparisons/v7x-16-raiden-pd-disaggregation.md) · Simultaneous Prefill/Decode XProf: [dsv41_v7x16_raiden_pd_1p3d_xprof_report.md](results/v7x-16/tpu-agent-suite/diagnostics/dsv41_v7x16_raiden_pd_1p3d_xprof_report.md)

> *Disclosures:* (1) Stage-3 Raiden PD (`TPURaidenConnector`) runs with non-speculative `k=1` decode and `--no-enable-prefix-caching` across four single-host `DP=8/EP=8` replicas (DVFS P7), whereas collocated `4 × DP=8/EP=8` enables DSpark `K=5` and prefix caching. (2) `1P3D` Decode workers kept default fine-grained decode buckets (`c=1` TPOT `15.53–15.88 ms`, `system_fingerprint` `vllm-0.34.0-dp8-ep-8869193e`), whereas `2P2D`/`3P1D` Decode workers set `--compilation-config '{"compile_sizes": [64, 512, 2048]}'` (`c=1` padded to `T=64`, `+14.9%–16.4%` TPOT to `17.81–18.28 ms`, `system_fingerprint` `vllm-0.34.0-dp8-ep-21ea00a4`), confounding `1P3D`'s `+14.7%` short-context lead over `2P2D` while making `2P2D`/`3P1D`'s long-context wins conservative. (3) All PD runs are `n=1`; `1P3D c=1024` recorded `9` failed responses (`8/2048` on `512/256 c=1024`, `1/2048` on `1K/960 c=1024`, `0` elsewhere); and `num_requests` differed on `1K/960 c=64` (`1P3D n=192` vs. `2P2D/3P1D n=128`), `32K c=1` (`n=8` vs. `n=4`), and `128K c=1` (`n=4` vs. `n=2`).

| Workload (`ISL/OSL`, conc.) | Raiden `1P3D` (`k=1`) | Raiden `2P2D` (`k=1`) | Raiden `3P1D` (`k=1`) | Collocated `4 × DP=8` + DSpark `K=5` | Key PD Takeaway |
|---|---:|---:|---:|---:|---|
| `512/256 c=256` | **`8,028.6`** \| `1,870 ms` \| **`18.88 ms`** | `7,444.3` \| `1,621 ms` \| `22.69 ms` | `6,487.6` \| **`1,442 ms`** \| `26.37 ms` | `9,557.4` \| `423.6 ms` \| `23.78 ms` | **`1P3D` leads short tok/s** & lower TPOT than colloc |
| `1K/960 c=256` | **`11,470.7`** \| **`1,461 ms`** \| **`19.06 ms`** | `9,998.2` \| `1,598 ms` \| `22.36 ms` | `8,806.5` \| `1,555 ms` \| `25.45 ms` | `15,959.5` \| `395.1 ms` \| `15.13 ms` | **`1P3D` `+14.7%` vs. `2P2D`**, **`+30.3%` vs. `3P1D`** |
| `1K/960 c=2048` | **`21,945.6`** \| `28,228 ms` \| `34.55 ms` | — | — | `48,797.0` \| `3,313 ms` \| `14.27 ms` | `0.45×` colloc (`1P` queues short ISL; no DSpark) |
| `32K/256 c=32` | `848.2` \| `2,958 ms` \| **`16.54 ms`** | `979.0` \| **`2,434 ms`** \| `19.15 ms` | **`980.0`** \| `2,463 ms` \| `20.06 ms` | `954.1` \| `2,119 ms` \| `18.51 ms` | **`2P2D` `+15.4%` / `3P1D` `+15.5%` vs. `1P3D`** & beat colloc tok/s |
| `64K/256 c=16` | `394.3` \| `4,257 ms` \| **`16.13 ms`** | **`441.6`** \| `4,107 ms` \| `18.95 ms` | `435.3` \| **`3,954 ms`** \| `19.49 ms` | `498.2` \| `3,412 ms` \| `9.34 ms` | **`2P2D` `+12.0%` vs. `1P3D`**; `3P1D` lowest TTFT |
| `128K/256 c=8` | **`173.0`** \| `7,198 ms` \| **`16.24 ms`** | `172.1` \| **`6,726 ms`** \| `19.15 ms` | `166.3` \| `6,985 ms` \| `19.40 ms` | `191.9` \| `6,257 ms` \| `3.80 ms` | Flat `16.2 ms` TPOT on `1P3D`; `2P2D` lowest TTFT |

![TPU v7x-16 Stage-3 Raiden PD Disaggregation Ratios](assets/v7x-16/05_raiden_pd_disaggregation_ratios.png)

---

## Main Results: Cloud TPU `v7x-8` (8 Chips / 16 TensorCores, `2x2x2`)

Raw JSONs: [results/v7x-8/](results/v7x-8/) · Full 29-case table: [comparisons/v7x-8-vllm-vs-sglang.md](comparisons/v7x-8-vllm-vs-sglang.md)

| Workload (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized (`DP=16/EP=16`) | `sglang-torchtpu` Optimized (`2 × TP=8/DP=8/EP=8`) | Direct Comparison (Single Run) |
|---|---:|---:|---|
| `512/256 c=1` (cold) | **`235.4 tok/s`** \| **`206.3 ms`** \| `3.27 ms` | `126.0 tok/s` \| `375.4 ms` \| `6.00 ms` | **vLLM `1.87×` tok/s** (`n=3`: `244.9` vs. `123.2`) |
| `512/256 c=256` (cold) | `3,573.3 tok/s` \| **`658.7 ms`** \| `65.98 ms` | **`8,921.1 tok/s`** \| `918.4 ms` \| `19.08 ms` | **SGLang `2.50×` tok/s** (vLLM `n=3`: `4,170.4 ± 519.1`) |
| `1K/960 c=256` (cold) | `7,400.9 tok/s` \| **`602.9 ms`** \| `33.51 ms` | **`16,124.1 tok/s`** \| `963.6 ms` \| `11.96 ms` | **SGLang `2.18×` tok/s** |
| `1K/960 c=512` (1-wave peak) | **`29,719.8 tok/s`** (`3,715/ch`) \| **`2,384 ms`** \| `10.54 ms` | `21,936.1 tok/s` (`2,742/ch`) \| `4,338 ms` \| `14.73 ms` | **vLLM `+35.5%` tok/s** (`n=3`: `28,574` vs. SGLang 2-wave `21,513`) |
| `128K/256 c=1` (cold) | **`23.4 tok/s`** \| **`9,880 ms`** \| `4.21 ms` | `12.3 tok/s` \| `18,725 ms` \| `8.35 ms` | **vLLM `1.91×` tok/s**, **`-47.2%` TTFT** |
| `32K/256 c=32` (`30.4K` PC) | `1,508.7 tok/s` \| **`531.7 ms`** \| `16.13 ms` | **`1,817.0 tok/s`** \| `1,058 ms` \| `10.09 ms` | **SGLang `+20.4%` tok/s**; **vLLM `1.99×` lower TTFT** |
| `64K/256 c=16` (`51.2K` PC) | `547.8 tok/s` \| **`1,422 ms`** \| `19.97 ms` | **`680.3 tok/s`** \| `3,342 ms` \| `8.83 ms` | **SGLang `+24.2%` tok/s**; **vLLM `2.35×` lower TTFT** |

![TPU v7x-8 Short-Context Throughput Scaling](assets/v7x-8/01_vllm_vs_sglang_throughput_scaling.png)

![TPU v7x-8 Long Context TTFT and Prefix Caching](assets/v7x-8/03_long_context_ttft_and_prefix_cache.png)

*(Full `v7x-8` optimization progression and latency–throughput frontier charts are in [assets/v7x-8/](assets/v7x-8/) and [APPENDIX.md](APPENDIX.md).)*

---

## Main Results: Cloud TPU `v5p-16` (16 Chips, `2x2x4`)

Raw JSONs: [results/v5p-16/](results/v5p-16/) · Split-encoder mask & bucket-ladder table (new masked champion): [comparisons/v5p-16-vllm-split-encoder-mask-tuning.md](comparisons/v5p-16-vllm-split-encoder-mask-tuning.md) · Prior unmasked `vllm` champion (`3,497 tok/s`) vs. `sglang` 29-case comparison: [comparisons/v5p-16-vllm-vs-sglang.md](comparisons/v5p-16-vllm-vs-sglang.md)

| Workload (`ISL/OSL`, conc.) | `vllm-torchtpu` Masked `[64,128,256,1024]` (`mnbt=1024`, `n=1`) | `sglang-torchtpu` Optimized (`INT8 W8A8`) | Direct Comparison (Single Run & `n=3` Context) |
|---|---:|---:|---|
| `512/256 c=1` (cold) | **`68.8 tok/s`** \| **`232.7 ms`** \| `13.65 ms` | `58.8 tok/s` (`64.2 ± 4.9` `n=3`) \| `961.2 ms` \| **`12.07 ms`** | **vLLM `+7.1%` (`<1 SD`)** vs. SGLang `n=3` (`+17.0%` vs. `rep1`), **`4.13×` lower TTFT** (`1.91×` vs. prior vLLM `n=3` `36.0`) |
| `1K/960 c=256` (cold) | `4,615.6 tok/s` \| **`2,261 ms`** \| `45.13 ms` | **`5,797.2 tok/s`** \| `2,645 ms` \| **`34.62 ms`** | **SGLang `1.26×` tok/s**; **vLLM `-14.5%` TTFT** (`1.87×` vs. prior vLLM) |
| `1K/960 c=512` (1-wave peak) | `5,594.8 tok/s` (`350/ch`, `n=1`) \| **`11,024 ms`** \| `67.58 ms` | **`6,637.9 tok/s`** (`6,689` `n=3`) \| `14,638 ms` \| **`44.69 ms`** | **SGLang `1.19×` tok/s**; **vLLM `-24.7%` TTFT** (`+50.5%` vs. prior vLLM `n=3` `3,718`; `+60.0%` vs. `rep1`) |
| `32K/256 c=1` (cold) | **`22.9 tok/s`** \| **`6,448 ms`** \| `17.90 ms` | `9.6 tok/s` \| `22,894 ms` \| **`14.55 ms`** | **vLLM `2.38×` tok/s**, **`3.55×` lower TTFT** (`2.27×` vs. prior vLLM) |
| `32K/256 c=32` (cold) | **`150.7 tok/s`** \| **`23,232 ms`** \| `115.40 ms` | `133.2 tok/s` \| `24,426 ms` \| **`101.08 ms`** | **vLLM `+13.1%` tok/s**, `-4.9%` TTFT (`1.41×` vs. prior vLLM) |
| `128K/256 c=1` (cold) | **`8.0 tok/s`** \| **`24,508 ms`** \| `27.75 ms` | `2.6 tok/s` \| `94,400 ms` \| **`13.89 ms`** | **vLLM `3.04×` tok/s**, **`3.85×` lower TTFT** (`64K`: `3.94×`; `2.50×` vs. prior vLLM) |
| `32K/256 c=32` (`30.4K` PC)* | `288.7 tok/s` \| **`3,071 ms`** \| `79.17 ms` | **`827.1 tok/s`** (`747` `n=3`) \| `3,375 ms` \| **`21.97 ms`** | **SGLang `2.86×` tok/s**; **vLLM `-9.0%` TTFT** (`+48.9%` vs. prior vLLM) |
| `64K/256 c=16` (`51.2K` PC)* | `86.5 tok/s` \| `11,901 ms` \| `95.92 ms` | **`247.6 tok/s`** (`228` `n=3`) \| **`11,335 ms`** \| **`18.10 ms`** | **SGLang `2.86×` tok/s** (`+34.1%` vs. prior vLLM) |

*\*`fused-ep-pred-mask-b256-1024` ran `11/29` targeted workloads (`n=1`, zero replicates/GSM8K/XProf); prefix-caching rows (`30.4K` and `51.2K` PC) are from the full 29-case `fused-ep-pred-mask-mnbt512` sweep (`1K/960 c=512` `n=3` mean `4,880.3 ± 332.5 tok/s`).*

![TPU v5p-16 Split-Encoder Mask and Compile-Bucket Tuning](assets/v5p-16/05_vllm_split_encoder_mask_and_bucket_tuning.png)

*(Baseline scaling chart comparing the earlier unmasked `optimized-v5p-champion` [`3,497 tok/s`] against `sglang-torchtpu` across `c=1..512`:)*

![TPU v5p-16 Prior Unmasked Champion vs SGLang Throughput Scaling](assets/v5p-16/01_vllm_vs_sglang_throughput_scaling.png)

*(Full `v5p-16` optimization progression, long-context, prefix-caching, and Pareto charts are in [assets/v5p-16/](assets/v5p-16/) and [APPENDIX.md](APPENDIX.md).)*

---

## Accuracy Verification (GSM8K & Needle-in-a-Haystack `32K–120K`)

> *Harness note:* All rows marked `lm_eval` used `lm-evaluation-harness` 5-shot `gsm8k` (`n=200`, strict & flexible exact match). The two rows marked `custom 100q` (`raiden-pd-1p3d` and `fused-ep-pred-mask-mnbt512`) used a lightweight 100-question GSM8K evaluation script (`gsm8k_100q.json`, binomial SE shown) and are not directly comparable to 5-shot `lm_eval` `n=200`. GSM8K was not run on `raiden-pd-{2p2d,3p1d}` or `fused-ep-pred-mask-{b1024,b256-1024}` (Needle `4/4` verified on all of them).

| Topology | Engine & Configuration | GSM8K Accuracy *(Harness & `n`)* | Needle `32K–120K` Pass Rate (`~31K–116K` actual) | Needle Latency Range *(sequential)* |
|---|---|---:|---:|---:|
| **`v7x-16`** | `vllm-torchtpu` Optimized (`4 × DP=8/EP=8`, CED + DSpark + PC) | **`94.5% ± 1.6%`** *(`lm_eval` 5-shot, `n=200`, max_gen=512)* | **`4/4` (`100%`)** | `2.92s – 5.22s` *(prefix-cached)* |
| **`v7x-16`** | `vllm-torchtpu` Stage-3 Raiden PD (`1P3D`; `2P2D`/`3P1D` Needle only) | `96.0% ± 2.0%` *(`custom 100q`, `96/100` on `1P3D`; `2P2D/3P1D` not run)* | **`4/4` (`100%`)** *(all 3 ratios)* | `2.40s – 6.64s` |
| **`v7x-16`** | `vllm-torchtpu` Tuned (`1 × DP=32/EP=32`, CED + DSpark + PC) | `93.0% ± 1.8%` *(`lm_eval` 5-shot, `n=200`, max_gen=512)* | **`4/4` (`100%`)** | `4.59s – 14.85s` *(prefix-cached)* |
| **`v7x-16`** | `sglang-torchtpu` Optimized (`4 × TP=8/DP=8/EP=8`, Fused EP + DSpark) | `90.5% ± 2.1%` *(`lm_eval` 5-shot, `n=200`, max_gen=1024)* | **`4/4` (`100%`)** | `4.60s – 16.16s` |
| **`v7x-8`** | `vllm-torchtpu` Baseline (40L Cold) | `93.5% ± 1.7%` *(`lm_eval` 5-shot, `n=200`, max_gen=512)* | **`4/4` (`100%`)** | `5.32s – 17.61s` |
| **`v7x-8`** | `vllm-torchtpu` Optimized (CED + DSpark + PC) | `91.5% ± 2.0%` *(`lm_eval` 5-shot, `n=200`, max_gen=512)* | **`4/4` (`100%`)** | `3.97s – 7.88s` *(prefix-cached)* |
| **`v7x-8`** | `sglang-torchtpu` Baseline (Cold) | `91.5% ± 2.0%` *(`lm_eval` 5-shot, `n=200`, max_gen=1024)* | **`4/4` (`100%`)** | `7.95s – 28.91s` |
| **`v7x-8`** | `sglang-torchtpu` Optimized (Fused EP + DSpark) | `90.5% ± 2.1%` *(`lm_eval` 5-shot, `n=200`, max_gen=1024)* | **`4/4` (`100%`)** | `4.57s – 16.40s` |
| **`v5p-16`** | `sglang-torchtpu` Baseline (Cold) | `93.0% ± 1.8%` *(`lm_eval` 5-shot, `n=200`, max_gen=512)* | **`4/4` (`100%`)** | `48.65s – 182.24s` |
| **`v5p-16`** | `sglang-torchtpu` INT8 + Pallas + DSpark (`int8-pallas-sc-dspark`) | **`95.0% ± 1.5%`** *(`lm_eval` 5-shot, `n=200`, max_gen=512)* | **`4/4` (`100%`)** | `23.38s – 88.78s` |
| **`v5p-16`** | `sglang-torchtpu` Optimized (`optimized-champion`) | `94.0% ± 1.7%` *(`lm_eval` 5-shot, `n=200`, max_gen=512)* | **`4/4` (`100%`)** | `21.75s – 83.38s` |
| **`v5p-16`** | `vllm-torchtpu` Baseline (40L Cold) | `91.5% ± 2.0%` *(`lm_eval` 5-shot, `n=200`, max_gen=512)* | **`4/4` (`100%`)** | `62.16s – 238.42s` |
| **`v5p-16`** | `vllm-torchtpu` Prior Unmasked (`optimized-v5p-champion`) | `92.0% ± 1.9%` *(`lm_eval` 5-shot, `n=200`, max_gen=512)* | **`4/4` (`100%`)** | `18.44s – 50.05s` *(prefix-cached)* |
| **`v5p-16`** | `vllm-torchtpu` Split-Encoder Masked (`mnbt=512`; `b1024`/`b256-1024` Needle only) | `97.0% ± 1.7%` *(`custom 100q`, `97/100` on `mnbt=512`; `b1024`/`b256-1024` not run)* | **`4/4` (`100%`)** *(all 3 configs)* | `6.07s – 21.22s` *(`[64,128,256,1024]`)* |

---

## How to Reproduce

### 1. Deploy Pods via LeaderWorkerSet

Replace `<YOUR_*_NODEPOOL>` and `<YOUR_MODELS_PVC>` in the sanitized manifests under [manifests/v7x-16/](manifests/v7x-16/), [manifests/v7x-8/](manifests/v7x-8/), or [manifests/v5p-16/](manifests/v5p-16/), then apply:

```bash
# Cloud TPU v7x-16 (4 hosts x 4 chips)
kubectl apply -f manifests/v7x-16/vllm-torchtpu/lws-deepseek-v41-vllm-v7x16.yaml
kubectl apply -f manifests/v7x-16/sglang-torchtpu/lws-deepseek-v41-sglang-v7x16.yaml

# Cloud TPU v7x-8 (2 hosts x 4 chips)
kubectl apply -f manifests/v7x-8/vllm-torchtpu/lws-deepseek-v41-vllm-v7x8.yaml
kubectl apply -f manifests/v7x-8/sglang-torchtpu/lws-deepseek-v41-sglang-v7x8.yaml

# Cloud TPU v5p-16 (4 hosts x 4 chips)
kubectl apply -f manifests/v5p-16/vllm-torchtpu/lws-deepseek-v41-vllm-v5p16.yaml
kubectl apply -f manifests/v5p-16/sglang-torchtpu/lws-deepseek-v41-sglang-v5p16.yaml
```

### 2. Cloud TPU `v7x-16` Optimized Launch Commands

**`vllm-torchtpu` Optimized (`4 × DP=8/EP=8`, zero inter-host ICI):** On each of the 4 hosts, clone `vllm-project/vllm-torchtpu` branch `forge/n7ppbnvn/dsv41-28-register` into `/dev/shm/vllm-torchtpu-dsv41`, launch one independent replica per host, and route across all 4 hosts via [scripts/prefix_router.py](scripts/prefix_router.py):

```bash
unset MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_NUM_SLICES MEGASCALE_PORT MEGASCALE_SLICE_ID \
      TPU_PROCESS_ADDRESSES TPU_PROCESS_PORT TORCH_TPU_SLICEBUILDER_ADDRESSES TPU_VISIBLE_CHIPS TPU_VISIBLE_DEVICES
export PYTHONPATH="/dev/shm/vllm-torchtpu-dsv41/src"
export TPU_HOST_BOUNDS="1,1,1" TPU_CHIPS_PER_HOST_BOUNDS="2,2,1" TPU_TOPOLOGY="2x2x1"
export TORCH_TPU_TOPOLOGY="2,2,1,2" TPU_WORKER_HOSTNAMES="localhost" TPU_WORKER_ID="0"
export VLLM_PLUGINS="torchtpu,torchtpu_layers" VLLM_SERVER_DEV_MODE=1
export LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"

vllm serve /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --trust-remote-code --load-format auto \
  --safetensors-load-strategy=prefetch --language-model-only \
  --tensor-parallel-size 1 --host 0.0.0.0 --port 8000 \
  --data-parallel-size 8 --data-parallel-size-local 8 \
  --data-parallel-address 127.0.0.1 --data-parallel-rpc-port 13345 \
  --enable-expert-parallel --kv-cache-dtype fp8 --block-size 256 \
  --gpu-memory-utilization 0.85 --max-model-len 131072 \
  --max-num-batched-tokens 2048 --max-num-seqs 64 \
  --enable-prefix-caching --swa-bounded-replay \
  --compilation-config '{"compile_sizes": [16, 64, 96, 192, 384, 2048]}' \
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false, "dp_shared_memory": true}' \
  --additional-config '{"deepseek_v41": {"execution": "ced", "moe": "fused_ep_w4a8"}, "model_plan": {"profile": "agentx-dp8-ep-dspark"}}' \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 5}'

python3 scripts/prefix_router.py --host 127.0.0.1 --port 8080 \
  --backends "http://${HOST0_IP}:8000,http://${HOST1_IP}:8000,http://${HOST2_IP}:8000,http://${HOST3_IP}:8000" \
  --mode least_inflight --prefix-chars 4096
```

**`vllm-torchtpu` Stage-3 Raiden PD Disaggregation (`1P3D`, `2P2D`, `3P1D` on `v7x-16`):** On each host, clear the multi-host LWS TPU/Megascale env vars as above and configure `TPURaidenConnector` with `kv_role=kv_producer` (Prefill hosts, port `8400`, `TPU_RAIDEN_JOB_NAME=prefill`, `TPU_KV_TRANSFER_PORT=9100`, `TPU_RAIDEN_RESHARD_PORT_BASE=27000`, `TPU_RAIDEN_STORE_DISPATCH_PORT_BASE=27100`, `--kv-cache-memory-bytes 15000000000`) or `kv_role=kv_consumer` (Decode hosts, port `9400`, `TPU_RAIDEN_JOB_NAME=decode`, `TPU_KV_TRANSFER_PORT=9200`, `TPU_RAIDEN_RESHARD_PORT_BASE=28000`, `TPU_RAIDEN_STORE_DISPATCH_PORT_BASE=28100`, `--kv-cache-memory-bytes 17000000000`), then run `examples/disagg/toy_proxy_server.py`:

```bash
# Common Raiden Stage-3 env on each Prefill or Decode host (set ROLE_JOB, ENGINE_ID, HOST_IP, ports per role)
export PYTHONPATH="/dev/shm/vllm-torchtpu-dsv41/src"
export TPU_HOST_BOUNDS="1,1,1" TPU_CHIPS_PER_HOST_BOUNDS="2,2,1" TPU_TOPOLOGY="2x2x1" TORCH_TPU_TOPOLOGY="2,2,1,2"
export TPU_WORKER_HOSTNAMES="localhost" TPU_WORKER_ID="0" VLLM_PLUGINS="torchtpu,torchtpu_layers"
export LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"
export TPU_USE_RAIDEN_KV_CACHE_MANAGER=1 TPU_RAIDEN_DSV4_ADMISSION=1 TPU_RAIDEN_TRANSFER_PARALLELISM=1
export TPU_RAIDEN_RESHARD_IMPL=store TPU_ENABLE_D2H_TRANSFER=1 TPU_HMA_D2H_COPY_IMPL=device_put
export TPU_HMA_MIN_DONE_RECVING_BATCH=1 TPU_HMA_MAX_DONE_RECVING_BATCH=1 TPU_HMA_MAX_INFLIGHT_D2H_SENDS=1
export TPU_HMA_MAX_INFLIGHT_PULLS=8 TPU_MAX_HOST_KV_BUFFER_SIZE=64 TPU_P2P_WAIT_PULL_TIMEOUT=300
export TPU_RAIDEN_JOB_NAME="${ROLE_JOB}" TPU_RAIDEN_ENGINE_ID="${ENGINE_ID}" TPU_RAIDEN_ADVERTISE_HOST="${HOST_IP}"

# Prefill host (kv_producer on :8400; 1P3D used --max-num-seqs 16, 2P2D/3P1D used --max-num-seqs 64)
vllm serve /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --trust-remote-code --load-format auto \
  --safetensors-load-strategy=prefetch --language-model-only --tensor-parallel-size 1 \
  --host 0.0.0.0 --port 8400 --data-parallel-size 8 --data-parallel-size-local 8 \
  --data-parallel-address 127.0.0.1 --data-parallel-rpc-port 13345 --enable-expert-parallel \
  --kv-cache-dtype fp8 --block-size 256 --no-disable-hybrid-kv-cache-manager \
  --no-enable-prefix-caching --no-async-scheduling --swa-bounded-replay \
  --gpu-memory-utilization 0.85 --kv-cache-memory-bytes 15000000000 --max-model-len 131072 \
  --max-num-batched-tokens 2048 --compilation-config '{"compile_sizes": [64, 512, 2048]}' --max-num-seqs 64 \
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false, "dp_shared_memory": true}' \
  --additional-config '{"deepseek_v41": {"execution": "ced", "moe": "fused_ep_w4a8"}}' \
  --kv-transfer-config '{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_producer","kv_port":14579}'

# Decode host (kv_consumer on :9400; omit --compilation-config to retain fine decode buckets <=32 as in 1P3D)
vllm serve /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 --trust-remote-code --load-format auto \
  --safetensors-load-strategy=prefetch --language-model-only --tensor-parallel-size 1 \
  --host 0.0.0.0 --port 9400 --data-parallel-size 8 --data-parallel-size-local 8 \
  --data-parallel-address 127.0.0.1 --data-parallel-rpc-port 13345 --enable-expert-parallel \
  --kv-cache-dtype fp8 --block-size 256 --no-disable-hybrid-kv-cache-manager \
  --no-enable-prefix-caching --no-async-scheduling --swa-bounded-replay \
  --gpu-memory-utilization 0.85 --kv-cache-memory-bytes 17000000000 --max-model-len 131072 \
  --max-num-batched-tokens 2048 --max-num-seqs 64 \
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false, "dp_shared_memory": true}' \
  --additional-config '{"deepseek_v41": {"execution": "ced", "moe": "fused_ep_w4a8"}}' \
  --kv-transfer-config '{"kv_connector":"TPURaidenConnector","kv_connector_module_path":"vllm_torchtpu.distributed.kv_transfer.tpu_connector","kv_role":"kv_consumer","kv_port":14579}'

# Proxy across Prefill and Decode hosts (example: 1P3D; pass 2P/2D or 3P/1D host lists for other ratios)
python3 /dev/shm/vllm-torchtpu-dsv41/examples/disagg/toy_proxy_server.py \
  --host 0.0.0.0 --port 8000 \
  --prefiller-hosts "${HOST0_IP}" --prefiller-ports 8400 \
  --decoder-hosts "${HOST1_IP}" "${HOST2_IP}" "${HOST3_IP}" --decoder-ports 9400 9400 9400 \
  --decode-routing least_loaded
```

**`sglang-torchtpu` Optimized (`4 × TP=8/attn_dp=8/EP=8`, zero inter-host ICI):** Run on each of the 4 hosts (clearing multi-host LWS TPU/Megascale env vars so each host forms an isolated `2x2x1` replica), then route across all 4 hosts via [scripts/prefix_router.py](scripts/prefix_router.py):

```bash
unset TPU_WORKER_ID TPU_WORKER_HOSTNAMES TPU_PROCESS_ADDRESSES TPU_PROCESS_PORT \
      TORCH_TPU_SLICEBUILDER_ADDRESSES TORCH_TPU_TOPOLOGY TPU_VISIBLE_CHIPS TPU_VISIBLE_DEVICES \
      MEGASCALE_COORDINATOR_ADDRESS MEGASCALE_NUM_SLICES MEGASCALE_PORT MEGASCALE_SLICE_ID
export SGLANG_PLATFORM=tpu_oot TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=2,2,1 TPU_TOPOLOGY=2x2x1 TPU_SKIP_MDS_QUERY=true
export RUNAI_STREAMER_CONCURRENCY=32 RUNAI_STREAMER_MEMORY_LIMIT=34359738368
export SGLANG_DSV4_FP4_EXPERTS=1 SGLANG_DSV4_FP4_DEQUANT=0 SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S=1800
export TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false SGLANG_TPU_OVERLAP_PROFILE=1 SGLANG_TPU_CHECK_RECOMPILATION=1
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared
export SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=1 SGLANG_SHARED_EXPERT_TP1=1
export SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=auto SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM=1
export SGLANG_TPU_SCTOPK_COMPACT=1 SGLANG_TPU_SCTOPK_FLAT_SCORES=1
export SGLANG_TPU_DSA_INDEX_MXU_KEY_SCALES=1 SGLANG_TPU_DSA_INDEX_TC_BLOCK_MAXIMA=1
export SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1 SGLANG_TPU_PADDED_LOGITS_SAMPLING=1
export LIBTPU_INIT_ARGS="--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7 --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0 --xla_mosaic_unsafe_allow_multicore_remote_dma=true"

python3 -m sglang.launch_server \
  --model-path /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --device tpu --dtype bfloat16 --trust-remote-code --no-enable-multimodal \
  --load-format runai_streamer --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head \
  --host 0.0.0.0 --port 30001 --attention-backend dsv4 --page-size 256 --kv-cache-dtype bfloat16 \
  --context-length 131072 --max-running-requests 512 --chunked-prefill-size 8192 --max-prefill-tokens 8192 \
  --mem-fraction-static 0.83 --enable-encoder-swa-bounded-replay --enable-prefill-delayer \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
  --enable-torch-compile --tpu-compile-tracer direct --use-spmd-compile \
  --tpu-compile-tokens 512 1024 2048 --tpu-compile-bs 8 16 32 48 64 --torch-compile-max-bs 64 \
  --grammar-backend none --random-seed 1234 --watchdog-timeout 3600 \
  --enable-metrics --admin-api-key sglang-bench-admin

python3 scripts/prefix_router.py --host 127.0.0.1 --port 30000 \
  --backends "http://${HOST0_IP}:30001,http://${HOST1_IP}:30001,http://${HOST2_IP}:30001,http://${HOST3_IP}:30001" \
  --mode least_inflight --prefix-chars 4096
```

### 3. Cloud TPU `v7x-8` Optimized Launch Commands

**`vllm-torchtpu` (`DP=16/EP=16` across 2 Hosts):** Clone `forge/n7ppbnvn/dsv41-28-register` into `/dev/shm/vllm-torchtpu-dsv41` on both hosts. Run on Host 0 (master IP `$MASTER_IP`) and Host 1 (`--headless --data-parallel-start-rank 8`, omitting `--host`/`--port`):

```bash
export PYTHONPATH="/dev/shm/vllm-torchtpu-dsv41/src"
export TORCH_TPU_TOPOLOGY="2,2,2,2" VLLM_PLUGINS="torchtpu,torchtpu_layers" VLLM_SERVER_DEV_MODE=1
export TPU_FP8_LINEAR_W8A16_MAX_ROWS=64 LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"

vllm serve /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --trust-remote-code --load-format auto --safetensors-load-strategy=prefetch --language-model-only \
  --tensor-parallel-size 1 --host 0.0.0.0 --port 8000 \
  --data-parallel-size 16 --data-parallel-size-local 8 \
  --data-parallel-address "$MASTER_IP" --data-parallel-rpc-port 13345 \
  --enable-expert-parallel --kv-cache-dtype fp8 --block-size 256 \
  --gpu-memory-utilization 0.85 --max-model-len 131072 \
  --max-num-batched-tokens 2048 --max-num-seqs 48 \
  --enable-prefix-caching --swa-bounded-replay \
  --compilation-config '{"compile_sizes": [16, 32, 96, 192, 288, 2048]}' \
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false, "dp_shared_memory": true}' \
  --additional-config '{"deepseek_v41": {"execution": "ced", "moe": "fused_ep_w4a8"}, "model_plan": {"profile": "agentx-dp8-ep-dspark"}}' \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 5}'
```

**`sglang-torchtpu` (`2 × TP=8/attn_dp=8/EP=8` on `v7x-8`):** Run the same per-host `sglang.launch_server` command as `v7x-16` above on each of the 2 hosts (`HOST0_IP`, `HOST1_IP`), then route across both hosts via [scripts/prefix_router.py](scripts/prefix_router.py):

```bash
python3 scripts/prefix_router.py --host 127.0.0.1 --port 30000 \
  --backends "http://${HOST0_IP}:30001,http://${HOST1_IP}:30001" \
  --mode least_inflight --prefix-chars 4096
```

### 4. Cloud TPU `v5p-16` Optimized Launch Commands

**`sglang-torchtpu` Optimized (`DP=16/EP=16` across 4 Hosts):** On all 4 hosts, copy [patches/hc_split_sinkhorn_pallas.py](patches/hc_split_sinkhorn_pallas.py) to `/dev/shm/hc_split_sinkhorn_pallas.py`, apply [patches/apply_sglang_dsv41_v5p_compat.py](patches/apply_sglang_dsv41_v5p_compat.py) and [patches/apply_sglang_dsv41_v5p_opt.py](patches/apply_sglang_dsv41_v5p_opt.py), then launch (`--node-rank 0..3`, `--nnodes 4`, `--dist-init-addr "${MASTER_IP}:20000"`):

```bash
export SGLANG_PLATFORM=tpu_oot TPU_SKIP_MDS_QUERY=true TORCH_TPU_DEVICES_PER_HOST=4
export SGLANG_DSV4_FP4_EXPERTS=1 SGLANG_DSV4_FP4_DEQUANT=0
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_node
export SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=1
export SGLANG_TPU_V5P_INT8_DENSE=1 SGLANG_TPU_V5P_INT8_MOE=1
export SGLANG_TPU_V5P_HC_PALLAS=1 SGLANG_TPU_V5P_SC_TOPK=1 SGLANG_TPU_V5P_SC_TOPK_ZEROGATHER=1

python3 -m sglang.launch_server \
  --model-path /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --device tpu --dtype bfloat16 --trust-remote-code --no-enable-multimodal \
  --tp-size 1 --dp-size 16 --ep-size 16 --nnodes 4 --node-rank "${NODE_RANK}" \
  --dist-init-addr "${MASTER_IP}:20000" --host 0.0.0.0 --port 30000 \
  --attention-backend dsv4 --page-size 256 --kv-cache-dtype bfloat16 \
  --context-length 131072 --max-running-requests 512 --chunked-prefill-size 1024 --max-prefill-tokens 1024 \
  --mem-fraction-static 0.64 --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
  --enable-torch-compile --tpu-compile-tracer direct --use-spmd-compile \
  --tpu-compile-tokens 512 1024 --tpu-compile-bs 4 8 16 32 64 --torch-compile-max-bs 64 \
  --grammar-backend none --random-seed 1234 --enable-metrics
```

**`vllm-torchtpu` Optimized (`DP=16/EP=16` across 4 Hosts):** On all 4 hosts, clone `forge/n7ppbnvn/dsv41-28-register` (which already contains `_route_padded_rows_nowhere()` in `experimental/adapter/fused_moe_ep.py:332` and `TokenPaddingState` in `runner/tpu_runner.py:7435` — dormant for `fused_ep_w4a8` unless `TPU_MOE_SKIP_PADDED_TOKENS=1` is set) and apply [patches/vllm_dsv41_v5p_compat.patch](patches/vllm_dsv41_v5p_compat.patch) for TPU v5p VMEM/kernel compatibility, then launch on Host 0 (and Hosts 1–3 with `--headless --data-parallel-start-rank $((NODE_RANK*4))`):

```bash
export PYTHONPATH="/dev/shm/vllm-torchtpu-dsv41/src" TORCH_TPU_TOPOLOGY="2,2,4"
export VLLM_PLUGINS="torchtpu,torchtpu_layers" VLLM_SERVER_DEV_MODE=1
export VLLM_TPU_DISABLE_BLOCK_TOPK=1 VLLM_TPU_DISABLE_STREAMING_TOPK=1
export VLLM_TPU_DISABLE_CANDIDATES_SC=1 VLLM_TPU_DISABLE_ROPE_SC=1
export VLLM_TPU_DISABLE_CACHE_WRITE_SC=1 VLLM_TPU_DISABLE_V4_SC_TOPK=1
export VLLM_TPU_RETRACE_EACH_BUCKET=1
export VLLM_TPU_V5P_HOIST_MOE_SCALES=1 VLLM_TPU_V5P_BUCKETED_TOPK=1
export VLLM_TPU_V5P_SWA_DIRECT_DMA=1 VLLM_TPU_V5P_FAST_DP_DUMMY=1
export TPU_MOE_SKIP_PADDED_TOKENS=1

vllm serve /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --trust-remote-code --load-format auto --safetensors-load-strategy=prefetch --language-model-only \
  --host 0.0.0.0 --port 8000 --data-parallel-size 16 --data-parallel-size-local 4 \
  --data-parallel-address "$MASTER_IP" --data-parallel-rpc-port 13345 \
  --enable-expert-parallel --kv-cache-dtype fp8 --block-size 256 \
  --gpu-memory-utilization 0.68 --max-model-len 131072 \
  --max-num-batched-tokens 1024 --max-num-seqs 64 \
  --enable-prefix-caching --swa-bounded-replay \
  --compilation-config '{"compile_sizes": [64, 128, 256, 1024]}' \
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false, "dp_shared_memory": true}' \
  --additional-config '{"deepseek_v41": {"execution": "ced", "moe": "fused_ep_w4a8"}}' \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 5}'
```

### 5. Run Suites & Regenerate Tables/Charts

```bash
# Run benchmark suite (set --num-chips 8 for v7x-8, 16 for v7x-16 or v5p-16)
python3 scripts/run_dsv41_suite.py \
  --suite scale_16chip --base-url http://127.0.0.1:8080 \
  --engine vllm-torchtpu --label deepseek_v7x16_opt \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tokenizer /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --num-chips 16 --out-dir results/v7x-16/vllm-torchtpu/fleet-4x-dp8-ep8-ced-dspark-opt/scale_16chip

# Regenerate all comparison tables and PNG charts directly from raw JSONs
python3 scripts/generate_comparison_v7x16.py
python3 scripts/generate_comparison_v7x8.py
python3 scripts/generate_comparison_v5p16.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts_v7x16.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts_v7x8.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts_v5p16.py
uv run --with matplotlib --with numpy python3 scripts/generate_pd_and_v5p_mask_reports.py
```

---

## Detailed Comparisons, Optimization Appendix & Raw Artifacts

- **Full side-by-side comparisons (`vLLM` vs. `SGLang`, Raiden PD ratios, and `v5p-16` split-encoder mask tuning):** [comparisons/v7x-16-vllm-vs-sglang.md](comparisons/v7x-16-vllm-vs-sglang.md) · [comparisons/v7x-16-raiden-pd-disaggregation.md](comparisons/v7x-16-raiden-pd-disaggregation.md) · [comparisons/v7x-8-vllm-vs-sglang.md](comparisons/v7x-8-vllm-vs-sglang.md) · [comparisons/v5p-16-vllm-vs-sglang.md](comparisons/v5p-16-vllm-vs-sglang.md) · [comparisons/v5p-16-vllm-split-encoder-mask-tuning.md](comparisons/v5p-16-vllm-split-encoder-mask-tuning.md)
- **Complete optimization log, XProf breakdowns, roofline SoL analysis, what worked vs. what didn't, and full replicate variance:** [APPENDIX.md](APPENDIX.md)
- **Raw benchmark JSONs, rooflines & XProf diagnostic reports:** [results/v7x-16/](results/v7x-16/) · [results/v7x-8/](results/v7x-8/) · [results/v5p-16/](results/v5p-16/)
- **Sanitized GKE manifests & TPU v5p compatibility/optimization patches:** [manifests/](manifests/) · [patches/](patches/)
