# DeepSeek-V4.1-Flash-1214 on Cloud TPU (PyTorch/TPU)

End-to-end **PyTorch/TPU (`torch_tpu`)** serving benchmarks, analytic roofline modeling, XProf profiling, and runtime/kernel optimizations for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** using **`vllm-torchtpu`** and **`sglang-torchtpu`** across Cloud TPU **`v7x-8`** and Cloud TPU **`v5p-16`**.

- **Cloud TPU `v7x-8` (8 chips / 16 TensorCores):**
  - **`vllm-torchtpu` (`DP=16/EP=16`, FP8 KV):** 20-layer CED prefill + DSpark `K=5` + prefix caching with SWA bounded replay + host-local `/dev/shm` Engram improves single-wave `1K/960 c=512` peak throughput **`2.00×`** vs. cold 40L baseline (**`29,719.8 tok/s`** / `3,715 tok/s/chip`; `n=3` mean **`28,573.6 ± 2,794.8 tok/s`**), boosts `512/256 c=1` **`4.06×`** (`58.0 → 235.4 tok/s`; `244.9 ± 9.3` `n=3`), cuts `128K` cold TTFT **`1.97×`** (`19.47s → 9.88s`), and reaches `1,508.7 tok/s` on `32K` `95%`-prefix-hit `c=32` (`3.21×` pure PC, `5.37×` vs. baseline cold). Accuracy: **`91.5%`** `gsm8k` (`n=200`), **`4/4`** Needle (`~116K` actual tokens).
  - **`sglang-torchtpu` (`2 × TP=8/attn_dp=8/EP=8`, BF16 KV):** Fused-EP FP4 MoE (`push_fused_moe` + `SGLANG_SHARED_EXPERT_TP1=1`) + DSpark `K=5` + RadixAttention improves `1K/960 c=512` **`2.02×`** vs. cold baseline (**`21,936.1 tok/s`** / `2,742 tok/s/chip`; 2-wave `n=1024` `n=3` mean `21,513.1 ± 382.4`), leads mid-concurrency `1K/960 c=256` at **`16,124.1 tok/s`** (**`2.18×`** vs. optimized `vllm-torchtpu`), and leads `32K` `95%`-prefix-hit `c=32` at **`1,817.0 tok/s`** (`+20.4%` vs. `vllm-torchtpu`, `5.16×` vs. baseline cold). Accuracy: **`90.5%`** `gsm8k` (`n=200`), **`4/4`** Needle.
- **Cloud TPU `v5p-16` (16 chips, `2x2x4`):**
  - **`sglang-torchtpu` (`DP=16/EP=16`, INT8 W8A8 dense + block-512 INT8 MoE, BF16 KV):** Load-time INT8 requantization (unlocking TPU v5p's native `918 TOP/s` INT8 MXU), a VMEM Pallas mHC Sinkhorn-20 kernel, 8-lane SparseCore Top-K with zero-gather score output, DSpark `K=5`, and `6.08×` KV-pool expansion improves `1K/960 c=512` **`2.48×`** vs. cold baseline (**`6,637.9 tok/s`** / `415 tok/s/chip`; within-server `n=3` mean **`6,688.8 ± 144.1 tok/s`**, `2.49×`), boosts `512/256 c=1` **`4.14×`** (`14.2 → 58.8 tok/s`; `64.2 ± 4.9` `n=3`, `4.53×`), cuts `128K` cold TTFT **`2.17×`** (`204.76s → 94.40s`), and reaches **`827.1 tok/s`** single-run (`12.21×` vs. baseline cold `67.8`, `6.14×` pure PC) / **`747.0 ± 102.2 tok/s`** `n=3` mean (**`11.02×`** vs. baseline cold, **`5.55×`** pure PC) on `32K` `95%`-prefix-hit `c=32`. Accuracy: **`94.0%`** `gsm8k` (`n=200`), **`4/4`** Needle.
  - **`vllm-torchtpu` (`DP=16/EP=16`, MXFP4 MoE + FP8 dense, FP8 KV):** Porting `deepseek_v41` to TPU `v5p` via [patches/vllm_dsv41_v5p_compat.patch](patches/vllm_dsv41_v5p_compat.patch) with 20-layer CED prefill, DSpark `K=5`, pipelined host Engram, `compile_sizes=[64, 512]`, and the four opt-in `VLLM_TPU_V5P_*` flags (`HOIST_MOE_SCALES`, `BUCKETED_TOPK`, `SWA_DIRECT_DMA`, `FAST_DP_DUMMY`) improves `1K/960 c=512` **`4.29×`** vs. cold 40L baseline (**`3,497.0 tok/s`** / `219 tok/s/chip`; within-server `n=3` mean **`3,718.4 ± 219.0 tok/s`**, **`4.56×`**), cuts `32K–128K` cold TTFT **`3.00×–3.41×`** (`32K`: `55.46s → 18.50s`, `128K`: `243.06s → 71.20s`, beating optimized `sglang-torchtpu` cold TTFT by **`19.2%–24.6%`**), and lifts `32K` `95%`-prefix-hit `c=32` **`13.89×`** single-run / **`14.45×`** `n=3` vs. cold baseline (`14.0 → 193.9 tok/s`; `201.8 ± 7.1` `n=3`). Accuracy: **`92.0%`** `gsm8k` (`n=200`), **`4/4`** Needle.

---

## Model, Framework & Hardware

| Component | Details |
|---|---|
| **Model & License** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` — **MIT License** (permissive commercial use, modification, and redistribution; no territorial, revenue, or user-count restrictions; full text in [docs/MODEL_LICENSE](docs/MODEL_LICENSE)) |
| **Architecture & Precision** | `552.15B` backbone (`40` layers: L0–1 SWA, L2–19 Causal Encoder, L20–39 Decoder; `384` routed MoE experts top-6 + `1` shared expert; CSA2 sparse attention with hierarchical FP8 indexer; `4`-stream mHC Sinkhorn) + `14.26B` 3-layer DSpark speculative head + `196.61B` CPU-offloaded Engram tables (`7.63B` active prefill / `15.92B` active decode). Checkpoint weights: **MXFP4** routed MoE experts + **FP8** dense linears (retained natively on `v7x-8` both engines and `v5p-16` `vllm-torchtpu`; load-time requantized to **INT8 W8A8** dense + block-512 **INT8** MoE on `v5p-16` `sglang-torchtpu` to use TPU v5p's `918 TOP/s` INT8 MXU). KV cache flags: **`fp8`** on `vllm-torchtpu` vs. **`bfloat16`** on `sglang-torchtpu`. |
| **Engines (PyTorch/TPU only)** | `vllm-torchtpu` (`nightly-20261217-3931756-v0.34.0` + `vllm-torchtpu` branch `forge/n7ppbnvn/dsv41-28-register`; `v5p` adds [patches/vllm_dsv41_v5p_compat.patch](patches/vllm_dsv41_v5p_compat.patch)) and `sglang-torchtpu` (`nightly-dev-tpu-20261230-9f14796` on `v7x-8`; `nightly-dev-tpu-20261225-b502d91` + [patches/apply_sglang_dsv41_v5p_compat.py](patches/apply_sglang_dsv41_v5p_compat.py) & [patches/apply_sglang_dsv41_v5p_opt.py](patches/apply_sglang_dsv41_v5p_opt.py) on `v5p-16`) |
| **Cloud TPU `v7x-8`** | `2x2x2` = `8` physical chips / `16` logical TensorCores across `2` hosts × `4` chips/host; `96 GiB` HBM/device (`192 GiB`/chip = `1,536 GiB`/slice); `3,690 GB/s` HBM BW/device (`7,380 GB/s`/chip); `2,307 TFLOP/s` native FP8 MXU/device (`4,614 TFLOP/s`/chip); `960 GB` host RAM/host |
| **Cloud TPU `v5p-16`**[^v5p] | `2x2x4` = `16` physical chips (Megacore, `1` logical device/chip) across `4` hosts × `4` chips/host; `95 GiB` user-allocatable HBM/chip (`1,520 GiB`/slice); `2,765 GB/s` HBM BW/chip; `459 TFLOP/s` BF16/FP8 MXU & `918 TOP/s` INT8 MXU/chip; `1,200 GB/s` bidi ICI/chip; `448 GB` host RAM/host |

[^v5p]: Cloud TPU v5p public hardware specifications: [Google Cloud TPU v5p documentation](https://docs.cloud.google.com/tpu/docs/v5p).

---

## Shared Benchmark Protocol & Caveats

All benchmark suites across both `v7x-8` and `v5p-16` recorded **`0` failed requests** across the 29-case matrix (`10` short cold, `7` long cold `32K–128K`, `12` prefix-caching sweeps; on `v5p-16`, `261` primary suite JSONs + `48` replicate JSONs = `309` benchmark JSONs, all `0` failed). Cell format: `output tok/s` \| `TTFT p50` \| `TPOT p50` (`n=1` per cell unless labeled `n=3`; TPOT is reported alongside throughput as per-token decode latency at that concurrency).

> **Important Protocol Disclosures:**
> - **Synthetic prompts & DSpark acceptance:** Throughput suites used [scripts/benchmark_serving.py](scripts/benchmark_serving.py) with synthetic prompts from a 128-word vocabulary, `temperature=0.0`, and `--ignore-eos`, which can induce repetitive token loops and elevate DSpark speculative acceptance above natural-language traffic.
> - **Precision & KV cache differences:** On `v7x-8`, `vllm-torchtpu` used `--kv-cache-dtype fp8` while `sglang-torchtpu` used `--kv-cache-dtype bfloat16`. On `v5p-16`, `sglang-torchtpu` additionally requantized dense and routed-MoE weights at load time to native `torch.int8` (`918 TOP/s` INT8 MXU) while `vllm-torchtpu` kept MXFP4 MoE + FP8 dense (`459 TFLOP/s` MXU) with FP8 KV.
> - **Replicate structure, cold warmup & accuracy harnesses:** `1K/960 c=512` single-run cases used `num_requests=512` (1 synchronized wave). All `n=3` replicates are within-server repeated runs on one live server deployment (`effective deployment n=1`), baselines and intermediate ablations are `n=1`, and cold suites run with `warmup=0` (producing `rep1` cold-start outliers on `vllm-torchtpu` documented in [APPENDIX.md](APPENDIX.md)). On `v7x-8`, `gsm8k` ran `lm_eval 0.5.0.dev1` (`max_gen_toks=512`) on vLLM vs. `lm_eval 0.4.13` (`max_gen_toks=1024`) on SGLang; on `v5p-16`, both engines matched `max_gen_toks=512`. Needle `32K–120K` (`~30.9K–116.0K` actual tokens) ran sequentially without flushing prefix cache between lengths, so prefix-cached configurations reuse cached filler on later lengths.

---

## Main Results: Cloud TPU `v7x-8` (8 Chips / 16 TensorCores)

Raw JSONs: [results/v7x-8/](results/v7x-8/) · Full 29-case table: [comparisons/v7x-8-vllm-vs-sglang.md](comparisons/v7x-8-vllm-vs-sglang.md)

### 1. Matched 8-Chip Engine Comparison (`vllm-torchtpu` vs. `sglang-torchtpu`, TPU `v7x-8`)

| Workload (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized (`DP=16/EP=16`) | `sglang-torchtpu` Optimized (`2 × TP=8/DP=8/EP=8`) | Direct Comparison (Single Run) |
|---|---:|---:|---|
| `512/256 c=1` (cold) | **`235.4 tok/s`** \| **`206.3 ms`** \| `3.27 ms` | `126.0 tok/s` \| `375.4 ms` \| `6.00 ms` | **vLLM `1.87×` tok/s** (`n=3`: `244.9` vs. `123.2`) |
| `512/256 c=64` (cold) | `2,736.2 tok/s` \| **`571.0 ms`** \| `19.02 ms` | **`3,937.5 tok/s`** \| `602.5 ms` \| `9.60 ms` | **SGLang `+43.9%` tok/s** (vLLM `n=3`: `2,480.5 ± 427.0`) |
| `512/256 c=256` (cold) | `3,573.3 tok/s` \| **`658.7 ms`** \| `65.98 ms` | **`8,921.1 tok/s`** \| `918.4 ms` \| `19.08 ms` | **SGLang `2.50×` tok/s** (vLLM `n=3`: `4,170.4 ± 519.1`) |
| `1K/960 c=64` (cold) | `5,250.3 tok/s` \| **`418.5 ms`** \| `10.85 ms` | **`6,475.0 tok/s`** \| `715.7 ms` \| `7.00 ms` | **SGLang `+23.3%` tok/s** |
| `1K/960 c=256` (cold) | `7,400.9 tok/s` \| **`602.9 ms`** \| `33.51 ms` | **`16,124.1 tok/s`** \| `963.6 ms` \| `11.96 ms` | **SGLang `2.18×` tok/s** |
| `1K/960 c=512` (1-wave peak) | **`29,719.8 tok/s`** (`3,715/ch`) \| **`2,384 ms`** \| `10.54 ms` | `21,936.1 tok/s` (`2,742/ch`) \| `4,338 ms` \| `14.73 ms` | **vLLM `+35.5%` tok/s** (`n=3`: `28,574` vs. SGLang 2-wave `21,513`) |
| `32K/256 c=1` (cold) | `39.9 tok/s` \| **`3,483 ms`** \| `4.17 ms` | `36.4 tok/s` \| `4,823 ms` \| `9.07 ms` | **vLLM `-27.8%` TTFT** (vLLM `n=3`: `58.8 ± 16.3 tok/s`) |
| `64K/256 c=1` (cold) | **`40.4 tok/s`** \| **`5,250 ms`** \| `4.13 ms` | `22.1 tok/s` \| `9,497 ms` \| `8.46 ms` | **vLLM `1.83×` tok/s**, **`-44.7%` TTFT** |
| `128K/256 c=1` (cold) | **`23.4 tok/s`** \| **`9,880 ms`** \| `4.21 ms` | `12.3 tok/s` \| `18,725 ms` \| `8.35 ms` | **vLLM `1.91×` tok/s**, **`-47.2%` TTFT** |
| `32K/256 c=32` (`30.4K` pfx, `100%` hit) | `1,508.7 tok/s` \| **`531.7 ms`** \| `16.13 ms` | **`1,817.0 tok/s`** \| `1,058 ms` \| `10.09 ms` | **SGLang `+20.4%` tok/s**; **vLLM `1.99×` lower TTFT** |
| `64K/256 c=16` (`51.2K` pfx, `100%` hit) | `547.8 tok/s` \| **`1,422 ms`** \| `19.97 ms` | **`680.3 tok/s`** \| `3,342 ms` \| `8.83 ms` | **SGLang `+24.2%` tok/s**; **vLLM `2.35×` lower TTFT** |

![TPU v7x-8 Short-Context Throughput Scaling](assets/v7x-8/01_vllm_vs_sglang_throughput_scaling.png)

### 2. Optimization Gains vs. Own Cold Baseline & Accuracy (TPU `v7x-8`)

| Engine & Workload | Cold Baseline | Optimized | Improvement vs. Own Baseline |
|---|---:|---:|---|
| **`vllm-torchtpu`** `512/256 c=1` | `58.0 tok/s` (`15.95 ms` TPOT) | **`235.4 tok/s`** (`3.27 ms`; `244.9 ± 9.3` `n=3`) | **`4.06×` tok/s** (`4.22×` `n=3`) |
| **`vllm-torchtpu`** `1K/960 c=512` (1-wave) | `14,845.7 tok/s` (`30.56 ms`) | **`29,719.8 tok/s`** (`28,573.6 ± 2,794.8` `n=3`) | **`2.00×` tok/s** (`1.92×` `n=3`) |
| **`vllm-torchtpu`** `128K/256 c=1` TTFT | `19,473 ms` | **`9,880 ms`** | **`1.97×` lower TTFT** (20L CED) |
| **`vllm-torchtpu`** `32K/256 c=32` (`30.4K` PC) | `281.2` (base cold) / `470.6` (opt cold) | **`1,508.7 tok/s`** (`531.7 ms` TTFT) | **`3.21×` pure PC**; **`5.37×` combined** vs. base cold |
| **`sglang-torchtpu`** `512/256 c=1` | `47.1 tok/s` (`19.58 ms`) | **`126.0 tok/s`** (`6.00 ms` TPOT) | **`2.67×` tok/s** |
| **`sglang-torchtpu`** `1K/960 c=512` (1-wave) | `10,881.4 tok/s` (`40.76 ms`) | **`21,936.1 tok/s`** (`21,513.1 ± 382.4` `n=1024`) | **`2.02×` tok/s** |
| **`sglang-torchtpu`** `128K/256 c=1` TTFT | `32,303 ms` | **`18,725 ms`** | **`1.73×` lower TTFT** |
| **`sglang-torchtpu`** `32K/256 c=32` (`30.4K` PC) | `352.1` (base cold) / `459.3` (opt cold) | **`1,817.0 tok/s`** (`1,058 ms` TTFT) | **`3.96×` pure PC**; **`5.16×` combined** vs. base cold |

![TPU v7x-8 Optimization Progression](assets/v7x-8/02_optimization_progression.png)

![TPU v7x-8 Long Context TTFT and Prefix Caching](assets/v7x-8/03_long_context_ttft_and_prefix_cache.png)

![TPU v7x-8 Latency Throughput Frontier](assets/v7x-8/04_tpot_vs_throughput_pareto.png)

---

## Main Results: Cloud TPU `v5p-16` (16 Chips, `2x2x4`)

Raw JSONs: [results/v5p-16/](results/v5p-16/) · Full 29-case table: [comparisons/v5p-16-vllm-vs-sglang.md](comparisons/v5p-16-vllm-vs-sglang.md)

### 1. Matched 16-Chip Engine Comparison (`vllm-torchtpu` vs. `sglang-torchtpu`, TPU `v5p-16`)

Both engines ran `DP=16/EP=16` across the 16-chip `2x2x4` slice (`vLLM`: MXFP4 MoE + FP8 dense, FP8 KV, 20L CED, DSpark `K=5`; `SGLang`: load-time INT8 W8A8 dense + block-512 INT8 MoE, BF16 KV, Pallas VMEM mHC Sinkhorn-20, 8-lane SC Top-K zero-gather, DSpark `K=5`).

| Workload (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Direct Comparison (Single Run) |
|---|---:|---:|---|
| `512/256 c=1` (cold) | `28.1 tok/s` \| **`544.2 ms`** \| `23.79 ms` | **`58.8 tok/s`** \| `961.2 ms` \| `12.07 ms` | **SGLang `2.09×` tok/s** (`n=3`: `64.2` vs. `36.0`) |
| `512/256 c=64` (cold) | `1,089.8 tok/s` \| **`1,458 ms`** \| `47.16 ms` | **`1,867.7 tok/s`** \| `1,698 ms` \| `19.46 ms` | **SGLang `+71.4%` tok/s** (`n=3`: `2,086.7` vs. `977.9`) |
| `512/256 c=256` (cold) | `1,923.4 tok/s` \| **`2,175 ms`** \| `88.87 ms` | **`3,279.3 tok/s`** \| `2,279 ms` \| `56.10 ms` | **SGLang `+70.5%` tok/s** (`n=3`: `3,477.1` vs. `2,042.8`) |
| `1K/960 c=64` (cold) | `1,469.6 tok/s` \| **`1,858 ms`** \| `36.10 ms` | **`2,974.9 tok/s`** \| `2,141 ms` \| `17.06 ms` | **SGLang `2.02×` tok/s** |
| `1K/960 c=256` (cold) | `2,472.7 tok/s` \| `3,016 ms` \| `73.79 ms` | **`5,797.2 tok/s`** \| **`2,645 ms`** \| `34.62 ms` | **SGLang `2.34×` tok/s** |
| `1K/960 c=512` (1-wave peak) | `3,497.0 tok/s` (`219/ch`) \| `21,639 ms` \| `76.71 ms` | **`6,637.9 tok/s`** (`415/ch`) \| **`14,638 ms`** \| `44.69 ms` | **SGLang `1.90×` tok/s** (`n=3`: `6,688.8` [`418/ch`] vs. `3,718.4` [`232/ch`]) |
| `32K/256 c=1` (cold) | `10.1 tok/s` \| **`18,496 ms`** \| `26.29 ms` | `9.6 tok/s` \| `22,894 ms` \| `14.55 ms` | **vLLM `-19.2%` TTFT** (`n=3`: `10.2` vs. `9.6 tok/s`) |
| `64K/256 c=1` (cold) | **`5.9 tok/s`** \| **`35,783 ms`** \| `30.09 ms` | `5.1 tok/s` \| `46,350 ms` \| `14.03 ms` | **vLLM `+14.2%` tok/s**, **`-22.8%` TTFT** |
| `128K/256 c=1` (cold) | **`3.2 tok/s`** \| **`71,203 ms`** \| `36.95 ms` | `2.6 tok/s` \| `94,400 ms` \| `13.89 ms` | **vLLM `+21.4%` tok/s**, **`-24.6%` TTFT** |
| `32K/256 c=32` (`30.4K` pfx, `100%` hit) | `193.9 tok/s` \| `5,075 ms` \| `113.90 ms` | **`827.1 tok/s`** \| **`3,375 ms`** \| `21.97 ms` | **SGLang `4.26×` single / `3.70×` `n=3`** (`747.0` vs. `201.8`) |
| `64K/256 c=16` (`51.2K` pfx, `100%` hit) | `64.5 tok/s` \| `13,734 ms` \| `117.40 ms` | **`247.6 tok/s`** \| **`11,335 ms`** \| `18.10 ms` | **SGLang `3.84×` tok/s** (`n=3`: `227.5` vs. `75.0`) |

![TPU v5p-16 Short-Context Throughput Scaling](assets/v5p-16/01_vllm_vs_sglang_throughput_scaling.png)

### 2. Optimization Gains vs. Own Cold Baseline (TPU `v5p-16`)

| Engine & Workload | Cold Baseline | Optimized | Improvement vs. Own Baseline |
|---|---:|---:|---|
| **`sglang-torchtpu`** `512/256 c=1` | `14.2 tok/s` (`64.62 ms` TPOT) | **`58.8 tok/s`** (`12.07 ms`; `64.2 ± 4.9` `n=3`) | **`4.14×` tok/s** (`4.53×` `n=3`) |
| **`sglang-torchtpu`** `1K/960 c=512` (1-wave) | `2,681.6 tok/s` (`156.25 ms`) | **`6,637.9 tok/s`** (`6,688.8 ± 144.1` `n=3`) | **`2.48×` tok/s** (`2.49×` `n=3`) |
| **`sglang-torchtpu`** `128K/256 c=1` TTFT | `204,756 ms` | **`94,400 ms`** | **`2.17×` lower TTFT** (INT8 + Pallas + SC Top-K) |
| **`sglang-torchtpu`** `32K/256 c=32` (`30.4K` PC) | `67.8` (base cold) / `134.6` (opt cold) | **`827.1 tok/s`** (`3,375 ms`; `747.0 ± 102.2` `n=3`) | **`6.14×` single / `5.55×` `n=3` pure PC**; **`12.21×` single / `11.02×` `n=3`** vs. base cold |
| **`vllm-torchtpu`** `512/256 c=1` | `11.2 tok/s` (`86.64 ms` TPOT) | **`28.1 tok/s`** (`23.79 ms`; `36.0 ± 6.9` `n=3`) | **`2.52×` tok/s** (`3.22×` `n=3`) |
| **`vllm-torchtpu`** `1K/960 c=512` (1-wave) | `815.5 tok/s` (`131.27 ms`) | **`3,497.0 tok/s`** (`3,718.4 ± 219.0` `n=3`) | **`4.29×` tok/s** (`4.56×` `n=3`) |
| **`vllm-torchtpu`** `128K/256 c=1` TTFT | `243,060 ms` | **`71,203 ms`** | **`3.41×` lower TTFT** (20L CED) |
| **`vllm-torchtpu`** `32K/256 c=32` (`30.4K` PC) | `14.0` (base cold) / `85.3` (opt cold) | **`193.9 tok/s`** (`5,075 ms`; `201.8 ± 7.1` `n=3`) | **`2.27×` single / `2.36×` `n=3` pure PC**; **`13.89×` single / `14.45×` `n=3`** vs. base cold |

![TPU v5p-16 Optimization Progression](assets/v5p-16/02_optimization_progression.png)

![TPU v5p-16 Long Context TTFT and Prefix Caching](assets/v5p-16/03_long_context_ttft_and_prefix_cache.png)

![TPU v5p-16 Latency Throughput Frontier and Cross-Gen Scaling](assets/v5p-16/04_tpot_vs_throughput_pareto_and_cross_gen.png)

---

## Accuracy Verification (`gsm8k` 5-Shot `n=200` & Needle-in-a-Haystack `32K–120K`)

| Topology | Engine & Configuration | `gsm8k` Strict & Flexible (`n=200`) | Needle `32K–120K` Pass Rate (`~31K–116K` actual) | Needle Latency Range *(sequential)* |
|---|---|---:|---:|---:|
| **`v7x-8`** | `vllm-torchtpu` Baseline (40L Cold) | `93.5% ± 1.7%` *(max_gen=512)* | **`4/4` (`100%`)** | `5.32s – 17.61s` |
| **`v7x-8`** | `vllm-torchtpu` Optimized (CED + DSpark + PC) | `91.5% ± 2.0%` *(max_gen=512)* | **`4/4` (`100%`)** | `3.97s – 7.88s` *(prefix-cached at 120K)* |
| **`v7x-8`** | `sglang-torchtpu` Baseline (Cold) | `91.5% ± 2.0%` *(max_gen=1024)* | **`4/4` (`100%`)** | `7.95s – 28.91s` |
| **`v7x-8`** | `sglang-torchtpu` Optimized (Fused EP + DSpark) | `90.5% ± 2.1%` *(max_gen=1024)* | **`4/4` (`100%`)** | `4.57s – 16.40s` |
| **`v5p-16`** | `sglang-torchtpu` Baseline (Cold) | `93.0% ± 1.8%` *(max_gen=512)* | **`4/4` (`100%`)** | `48.65s – 182.24s` |
| **`v5p-16`** | `sglang-torchtpu` INT8 + Pallas + DSpark (`int8-pallas-sc-dspark`) | `95.0% ± 1.5%` *(max_gen=512)* | **`4/4` (`100%`)** | `23.38s – 88.78s` |
| **`v5p-16`** | `sglang-torchtpu` Optimized (`optimized-champion`) | `94.0% ± 1.7%` *(max_gen=512)* | **`4/4` (`100%`)** | `21.75s – 83.38s` |
| **`v5p-16`** | `vllm-torchtpu` Baseline (40L Cold) | `91.5% ± 2.0%` *(max_gen=512)* | **`4/4` (`100%`)** | `62.16s – 238.42s` |
| **`v5p-16`** | `vllm-torchtpu` Optimized (`optimized-v5p-champion`) | `92.0% ± 1.9%` *(max_gen=512)* | **`4/4` (`100%`)** | `18.44s – 50.05s` *(prefix-cached at 96K–120K)* |

*(Intermediate ablations in [APPENDIX.md](APPENDIX.md) did not run separate accuracy sweeps.)*

---

## How to Reproduce

### 1. Deploy Pods via LeaderWorkerSet

Replace `<YOUR_*_NODEPOOL>` and `<YOUR_MODELS_PVC>` in the sanitized manifests under [manifests/v7x-8/](manifests/v7x-8/) or [manifests/v5p-16/](manifests/v5p-16/), then apply:

```bash
# Cloud TPU v7x-8 (2 hosts x 4 chips)
kubectl apply -f manifests/v7x-8/vllm-torchtpu/lws-deepseek-v41-vllm-v7x8.yaml
kubectl apply -f manifests/v7x-8/sglang-torchtpu/lws-deepseek-v41-sglang-v7x8.yaml

# Cloud TPU v5p-16 (4 hosts x 4 chips)
kubectl apply -f manifests/v5p-16/vllm-torchtpu/lws-deepseek-v41-vllm-v5p16.yaml
kubectl apply -f manifests/v5p-16/sglang-torchtpu/lws-deepseek-v41-sglang-v5p16.yaml
```

### 2. Cloud TPU `v7x-8` Optimized Launch Commands

**`vllm-torchtpu` (`DP=16/EP=16` across 2 Hosts):** Clone `vllm-project/vllm-torchtpu` branch `forge/n7ppbnvn/dsv41-28-register` into `/dev/shm/vllm-torchtpu-dsv41` on both hosts. Run on Host 0 (master IP `$MASTER_IP`) and Host 1 (`--headless --data-parallel-start-rank 8`, omitting `--host`/`--port`):

```bash
export PYTHONPATH="/dev/shm/vllm-torchtpu-dsv41/src"
export TORCH_TPU_TOPOLOGY="2,2,2,2"
export VLLM_PLUGINS="torchtpu,torchtpu_layers"
export VLLM_SERVER_DEV_MODE=1
export TPU_FP8_LINEAR_W8A16_MAX_ROWS=64
export LIBTPU_INIT_ARGS="--xla_tpu_dvfs_p_state=7"

vllm serve /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --trust-remote-code --load-format auto \
  --safetensors-load-strategy=prefetch --language-model-only \
  --tensor-parallel-size 1 \
  --host 0.0.0.0 --port 8000 \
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

**`sglang-torchtpu` (`2 × TP=8/attn_dp=8/EP=8`):** Run on each 4-chip host, then route via [scripts/prefix_router.py](scripts/prefix_router.py) (`--mode least_inflight`):

```bash
export SGLANG_PLATFORM=tpu_oot TPU_HOST_BOUNDS=1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=2,2,1 TPU_TOPOLOGY=2x2x1 TPU_SKIP_MDS_QUERY=true
export SGLANG_DSV4_FP4_EXPERTS=1 SGLANG_DSV4_FP4_DEQUANT=0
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
  --grammar-backend none --random-seed 1234 --enable-metrics

python3 scripts/prefix_router.py --host 127.0.0.1 --port 30000 \
  --backends "http://${HOST0_IP}:30001,http://${HOST1_IP}:30001" --mode least_inflight --prefix-chars 4096
```

### 3. Cloud TPU `v5p-16` Optimized Launch Commands

**`sglang-torchtpu` Optimized (`DP=16/EP=16` across 4 Hosts):** On all 4 hosts, copy [patches/hc_split_sinkhorn_pallas.py](patches/hc_split_sinkhorn_pallas.py) to `/dev/shm/hc_split_sinkhorn_pallas.py`, apply [patches/apply_sglang_dsv41_v5p_compat.py](patches/apply_sglang_dsv41_v5p_compat.py) and [patches/apply_sglang_dsv41_v5p_opt.py](patches/apply_sglang_dsv41_v5p_opt.py), then launch on each host (`--node-rank 0..3`, `--nnodes 4`, `--dist-init-addr "${MASTER_IP}:20000"`):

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

**`vllm-torchtpu` Optimized (`DP=16/EP=16` across 4 Hosts):** On all 4 hosts, clone `vllm-project/vllm-torchtpu` (`forge/n7ppbnvn/dsv41-28-register`), apply [patches/vllm_dsv41_v5p_compat.patch](patches/vllm_dsv41_v5p_compat.patch), then launch on Host 0 (and Hosts 1–3 with `--headless --data-parallel-start-rank $((NODE_RANK*4))`):

```bash
export PYTHONPATH="/dev/shm/vllm-torchtpu-dsv41/src"
export TORCH_TPU_TOPOLOGY="2,2,4"
export VLLM_PLUGINS="torchtpu,torchtpu_layers"
export VLLM_SERVER_DEV_MODE=1
export VLLM_TPU_DISABLE_BLOCK_TOPK=1 VLLM_TPU_DISABLE_STREAMING_TOPK=1
export VLLM_TPU_DISABLE_CANDIDATES_SC=1 VLLM_TPU_DISABLE_ROPE_SC=1
export VLLM_TPU_DISABLE_CACHE_WRITE_SC=1 VLLM_TPU_DISABLE_V4_SC_TOPK=1
export VLLM_TPU_RETRACE_EACH_BUCKET=1
export VLLM_TPU_V5P_HOIST_MOE_SCALES=1 VLLM_TPU_V5P_BUCKETED_TOPK=1
export VLLM_TPU_V5P_SWA_DIRECT_DMA=1 VLLM_TPU_V5P_FAST_DP_DUMMY=1

vllm serve /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --trust-remote-code --load-format auto --language-model-only \
  --host 0.0.0.0 --port 8000 \
  --data-parallel-size 16 --data-parallel-size-local 4 \
  --data-parallel-address "$MASTER_IP" --data-parallel-rpc-port 13345 \
  --enable-expert-parallel --kv-cache-dtype fp8 --block-size 256 \
  --gpu-memory-utilization 0.68 --max-model-len 131072 \
  --max-num-batched-tokens 512 --max-num-seqs 64 \
  --enable-prefix-caching --swa-bounded-replay \
  --compilation-config '{"compile_sizes": [64, 512]}' \
  --engram-config '{"cpu_offload": true, "embedding_across_dp": false, "dp_shared_memory": true}' \
  --additional-config '{"deepseek_v41": {"execution": "ced", "moe": "fused_ep_w4a8"}}' \
  --speculative-config '{"method": "dspark", "num_speculative_tokens": 5}'
```

### 4. Run Suites & Regenerate Tables/Charts

```bash
# Run benchmark suite (set --num-chips 8 for v7x-8 or 16 for v5p-16)
python3 scripts/run_dsv41_suite.py \
  --suite short_cold --base-url http://127.0.0.1:8000 \
  --engine vllm-torchtpu --label deepseek_v5p16_opt \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tokenizer /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --num-chips 16 --out-dir results/v5p-16/vllm-torchtpu/optimized-v5p-champion/short_cold

# Regenerate comparison tables and PNG charts directly from raw JSONs
python3 scripts/generate_comparison_v7x8.py
python3 scripts/generate_comparison_v5p16.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts_v7x8.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts_v5p16.py
```

---

## Detailed Comparisons, Optimization Appendix & Raw Artifacts

- **Full 29-case comparisons (`vLLM` vs. `SGLang`):** [comparisons/v7x-8-vllm-vs-sglang.md](comparisons/v7x-8-vllm-vs-sglang.md) · [comparisons/v5p-16-vllm-vs-sglang.md](comparisons/v5p-16-vllm-vs-sglang.md)
- **Complete optimization log, XProf breakdowns, roofline SoL analysis, what worked vs. what didn't, and full replicate variance:** [APPENDIX.md](APPENDIX.md)
- **Raw benchmark JSONs, rooflines & XProf diagnostic reports:** [results/v7x-8/](results/v7x-8/) · [results/v5p-16/](results/v5p-16/)
- **Sanitized GKE manifests & TPU v5p compatibility/optimization patches:** [manifests/](manifests/) · [patches/](patches/)
