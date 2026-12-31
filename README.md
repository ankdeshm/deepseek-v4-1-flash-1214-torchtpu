# DeepSeek-V4.1-Flash-1214 on Cloud TPU (PyTorch/TPU)

End-to-end **PyTorch/TPU (`torch_tpu`)** serving benchmarks, analytic roofline modeling, XProf profiling, and runtime/kernel optimizations for **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** using **`vllm-torchtpu`** and **`sglang-torchtpu`**.

- **`vllm-torchtpu` (Cloud TPU `v7x-8`, `DP=16/EP=16`, FP8 KV cache, up to `128K` context):** Enabling 20-layer Causal Encoder-Decoder prefill (`execution=ced`), DSpark `K=5` speculative decoding, prefix caching with SWA bounded replay, host-local `/dev/shm` Engram offload, and compile-bucket tuning improves single-wave `1K/960 c=512` peak output throughput **`2.00×`** vs. the cold 40-layer baseline (**`29,719.8 tok/s`** single-run / `3,715 tok/s/chip`; **`28,573.6 ± 2,794.8 tok/s`** `n=3` mean / `3,572 tok/s/chip`, peak `30,613.1 tok/s`), boosts single-request `512/256 c=1` throughput **`4.06×`** (`58.0 → 235.4 tok/s`; `244.9 ± 9.3 tok/s` `n=3`, `3.23 ms` TPOT), cuts `32K`–`128K` cold TTFT **`1.45×–1.97×`** (`128K`: `19.47s → 9.88s`), and accelerates `32K c=32` throughput **`3.21×`** via prefix caching alone (`470.6 → 1,508.7 tok/s`, `6.13×` lower TTFT; `5.37×` combined vs. cold baseline `281.2 tok/s`). Accuracy passes **`91.5%`** on 5-shot `gsm8k` (`n=200`) and **`4/4` (`100%`)** Needle-in-a-Haystack retrieval up to `~116K` actual tokens (`120K` target).
- **`sglang-torchtpu` (Cloud TPU `v7x-8`, `2 × TP=8/attn_dp=8/EP=8`, `--kv-cache-dtype bfloat16`, up to `128K` context):** Enabling the fused EP MoE kernel (`push_fused_moe` FP4 + `SGLANG_SHARED_EXPERT_TP1=1`), DSpark `K=5`, RadixAttention with SWA bounded replay, and SparseCore/VMEM flags improves `1K/960 c=512` throughput **`2.02×`** vs. its cold baseline (**`21,936.1 tok/s`** single-run / `2,742 tok/s/chip`; separate 2-wave `n=1024` `n=3` mean **`21,513.1 ± 382.4 tok/s`** / `2,689 tok/s/chip`), boosts `512/256 c=1` throughput **`2.67×`** (`47.1 → 126.0 tok/s`, `6.00 ms` TPOT), reaches **`16,124.1 tok/s`** at `1K/960 c=256` (**`2.18×`** vs. optimized `vllm-torchtpu`), and accelerates `32K c=32` throughput **`3.96×`** via prefix caching alone (`459.3 → 1,817.0 tok/s`, `6.47×` lower TTFT; `+20.4%` vs. optimized `vllm-torchtpu`, `5.16×` combined vs. cold baseline `352.1 tok/s`). Accuracy passes **`90.5%`** on 5-shot `gsm8k` (`n=200`) and **`4/4` (`100%`)** Needle-in-a-Haystack retrieval up to `~116K` actual tokens.

---

## Model, Framework & Hardware

| Component | Details |
|---|---|
| **Model & License** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` — **MIT License** (permissive commercial use, modification, and redistribution; no territorial, revenue, or user-count restrictions; full text in [docs/MODEL_LICENSE](docs/MODEL_LICENSE)) |
| **Architecture & Precision** | `552.15B` backbone (`40` layers: L0–1 SWA, L2–19 Causal Encoder, L20–39 Decoder; `384` routed MoE experts top-6 + `1` shared expert; CSA2 sparse attention with hierarchical FP8 indexer; `4`-stream mHC Sinkhorn) + `14.26B` 3-layer DSpark speculative head + `196.61B` CPU-offloaded Engram tables (`7.63B` active prefill / `15.92B` active decode); **MXFP4** routed MoE experts, **FP8** dense linears; KV cache flags: **`--kv-cache-dtype fp8`** (`vllm-torchtpu`) vs. **`--kv-cache-dtype bfloat16`** (`sglang-torchtpu`) |
| **Engines (PyTorch/TPU only)** | `vllm-torchtpu` (`nightly-20261217-3931756-v0.34.0` image with `vllm-torchtpu` plugin checkout from branch `forge/n7ppbnvn/dsv41-28-register` via `PYTHONPATH`) and `sglang-torchtpu` (`nightly-dev-tpu-20261230-9f14796`) |
| **Measured Hardware Topology** | Cloud TPU **v7x** (`2x2x2` = `8` physical chips / `16` logical TensorCore devices across `2` hosts × `4` chips/host; `96 GiB` HBM/device = `192 GiB`/chip = `1,536 GiB`/slice; `3,690 GB/s` HBM BW/device = `7,380 GB/s`/chip; `2,307 TFLOP/s` native FP8 MXU/device; `960 GB` host RAM/host for Engram offload) |

---

## Main Results (TPU v7x-8, 8 Physical Chips / 16 TensorCores)

All benchmark runs recorded `0` failed requests across the 29-case matrix (`10` short cold, `7` long cold `32K–128K`, `12` prefix-caching sweeps). Raw JSON outputs are archived under [results/v7x-8/](results/v7x-8/). Cell format: `output tok/s` \| `TTFT p50` \| `TPOT p50` (`n=1` per cell unless labeled `n=3`; TPOT is reported alongside throughput as the corresponding per-token decode latency at that concurrency).

> **Benchmark Protocol & Caveats:**
> - **Synthetic prompts & DSpark acceptance:** Throughput benchmarks used `scripts/benchmark_serving.py` with synthetic prompts sampled from a 128-word vocabulary, `temperature=0.0`, and `--ignore-eos`, which can induce repetitive loops and elevate DSpark acceptance (`tau ≈ 4.30–5.14` on `vllm-torchtpu`) relative to natural-language traffic.
> - **Single-wave peak vs. multi-wave batching:** The `1K/960 c=512` single-run case ran `num_requests=512` (1 synchronized wave); on `vllm-torchtpu`, multi-wave `c=256` (`n=512`) saw DSpark acceptance drop to `0.11–0.13` (`tau ≈ 1.55–1.65`), and `n=3` CV across batched vLLM workloads was `9.8%–17.2%` (vs. `1.8%–6.8%` on SGLang). Single-run deltas `≤ 15%` involving vLLM fall within run-to-run variance.
> - **KV cache & accuracy harness notes:** `vllm-torchtpu` passed `--kv-cache-dtype fp8` while `sglang-torchtpu` passed `--kv-cache-dtype bfloat16`. `gsm8k` ran `lm_eval 0.5.0.dev1` (`max_gen_toks=512`) on vLLM vs. `lm_eval 0.4.13` (`max_gen_toks=1024`) on SGLang. Needle `32K–120K` (`30.9K–116.0K` actual tokens) ran sequentially without flushing prefix cache between lengths (so optimized vLLM's `120K` probe reused cached filler).

### 1. Matched 8-Chip Engine Comparison (`vllm-torchtpu` vs. `sglang-torchtpu`)

Both engines ran on the same 8-chip TPU `v7x-8` (`2x2x2`) slice (`vLLM`: single-slice `DP=16/EP=16` with 20L CED + DSpark `K=5`; `SGLang`: `2 × TP=8/attn_dp=8/EP=8` replicas with `push_fused_moe` FP4 + DSpark `K=5`, fronted by `prefix_router.py --mode least_inflight`).

| Workload (`ISL/OSL`, conc.) | `vllm-torchtpu` Optimized | `sglang-torchtpu` Optimized | Direct Comparison (Single Run) |
|---|---:|---:|---|
| `512/256 c=1` (cold) | **`235.4 tok/s`** \| **`206.3 ms`** \| `3.27 ms` | `126.0 tok/s` \| `375.4 ms` \| `6.00 ms` | **vLLM `1.87×` tok/s** (`n=3`: `244.9` vs. `123.2`) |
| `512/256 c=64` (cold) | `2,736.2 tok/s` \| **`571.0 ms`** \| `19.02 ms` | **`3,937.5 tok/s`** \| `602.5 ms` \| `9.60 ms` | **SGLang `+43.9%` tok/s** (vLLM `n=3`: `2,480.5 ± 427.0`) |
| `512/256 c=256` (cold) | `3,573.3 tok/s` \| **`658.7 ms`** \| `65.98 ms` | **`8,921.1 tok/s`** \| `918.4 ms` \| `19.08 ms` | **SGLang `2.50×` tok/s** (vLLM `n=3`: `4,170.4 ± 519.1`) |
| `1K/960 c=64` (cold) | `5,250.3 tok/s` \| **`418.5 ms`** \| `10.85 ms` | **`6,475.0 tok/s`** \| `715.7 ms` \| `7.00 ms` | **SGLang `+23.3%` tok/s** |
| `1K/960 c=256` (cold) | `7,400.9 tok/s` \| **`602.9 ms`** \| `33.51 ms` | **`16,124.1 tok/s`** \| `963.6 ms` \| `11.96 ms` | **SGLang `2.18×` tok/s** |
| `1K/960 c=512` (1-wave peak) | **`29,719.8 tok/s`** (`3,715/ch` single) \| **`2,384 ms`** \| `10.54 ms` | `21,936.1 tok/s` (`2,742/ch` single) \| `4,338 ms` \| `14.73 ms` | **vLLM `+35.5%` tok/s** (`n=3` mean: `28,574` [`3,572/ch`] vs. SGLang 2-wave `n=1024` `21,513` [`2,689/ch`]) |
| `32K/256 c=1` (cold) | `39.9 tok/s` \| **`3,483 ms`** \| `4.17 ms` | `36.4 tok/s` \| `4,823 ms` \| `9.07 ms` | **vLLM `-27.8%` TTFT** (vLLM `n=3` mean: `58.8 ± 16.3 tok/s`) |
| `64K/256 c=1` (cold) | **`40.4 tok/s`** \| **`5,250 ms`** \| `4.13 ms` | `22.1 tok/s` \| `9,497 ms` \| `8.46 ms` | **vLLM `1.83×` tok/s**, **`-44.7%` TTFT** |
| `128K/256 c=1` (cold) | **`23.4 tok/s`** \| **`9,880 ms`** \| `4.21 ms` | `12.3 tok/s` \| `18,725 ms` \| `8.35 ms` | **vLLM `1.91×` tok/s**, **`-47.2%` TTFT** |
| `32K/256 c=32` (`30.4K` pfx, `100%` hit) | `1,508.7 tok/s` \| **`531.7 ms`** \| `16.13 ms` | **`1,817.0 tok/s`** \| `1,058 ms` \| `10.09 ms` | **SGLang `+20.4%` tok/s**; **vLLM `1.99×` lower TTFT** |
| `64K/256 c=16` (`51.2K` pfx, `100%` hit) | `547.8 tok/s` \| **`1,422 ms`** \| `19.97 ms` | **`680.3 tok/s`** \| `3,342 ms` \| `8.83 ms` | **SGLang `+24.2%` tok/s**; **vLLM `2.35×` lower TTFT** |

![Short-Context Throughput Scaling](assets/v7x-8/01_vllm_vs_sglang_throughput_scaling.png)

### 2. Optimization Gains vs. Each Engine's Cold Baseline

| Engine & Workload | Cold Baseline | Optimized | Improvement vs. Own Baseline |
|---|---:|---:|---|
| **`vllm-torchtpu`** `512/256 c=1` | `58.0 tok/s` (`15.95 ms` TPOT) | **`235.4 tok/s`** (`3.27 ms` TPOT; `244.9 ± 9.3` `n=3`) | **`4.06×` tok/s** (`4.22×` `n=3` mean) |
| **`vllm-torchtpu`** `1K/960 c=512` (1-wave) | `14,845.7 tok/s` (`30.56 ms` TPOT) | **`29,719.8 tok/s`** (`28,573.6 ± 2,794.8` `n=3`) | **`2.00×` tok/s** (`1.92×` `n=3` mean) |
| **`vllm-torchtpu`** `128K/256 c=1` TTFT | `19,473 ms` | **`9,880 ms`** | **`1.97×` lower TTFT** (20L CED) |
| **`vllm-torchtpu`** `32K/256 c=32` (`30.4K` PC) | `281.2 tok/s` (baseline cold) / `470.6` (opt. cold) | **`1,508.7 tok/s`** (`531.7 ms` TTFT) | **`3.21×` pure PC** (`6.13×` TTFT); **`5.37×` combined** vs. baseline cold |
| **`sglang-torchtpu`** `512/256 c=1` | `47.1 tok/s` (`19.58 ms` TPOT) | **`126.0 tok/s`** (`6.00 ms` TPOT) | **`2.67×` tok/s** |
| **`sglang-torchtpu`** `1K/960 c=512` (1-wave) | `10,881.4 tok/s` (`40.76 ms` TPOT) | **`21,936.1 tok/s`** (`21,513.1 ± 382.4` `n=1024` `n=3`) | **`2.02×` tok/s** |
| **`sglang-torchtpu`** `128K/256 c=1` TTFT | `32,303 ms` | **`18,725 ms`** | **`1.73×` lower TTFT** |
| **`sglang-torchtpu`** `32K/256 c=32` (`30.4K` PC) | `352.1 tok/s` (baseline cold) / `459.3` (opt. cold) | **`1,817.0 tok/s`** (`1,058 ms` TTFT) | **`3.96×` pure PC** (`6.47×` TTFT); **`5.16×` combined** vs. baseline cold |

![Optimization Progression](assets/v7x-8/02_optimization_progression.png)

![Long Context TTFT and Prefix Caching](assets/v7x-8/03_long_context_ttft_and_prefix_cache.png)

![Latency Throughput Frontier](assets/v7x-8/04_tpot_vs_throughput_pareto.png)

### 3. Accuracy Verification (`gsm8k` 5-Shot `n=200` & Needle-in-a-Haystack `32K–120K`)

| Engine & Configuration | `gsm8k` Strict Match (`n=200`) | `gsm8k` Flexible Extract | Needle `32K–120K` Pass Rate (`~31K–116K` actual) | Needle Latency Range *(sequential)* |
|---|---:|---:|---:|---:|
| `vllm-torchtpu` Baseline (40L Cold) | `93.5% ± 1.7%` *(max_gen=512)* | `93.5% ± 1.7%` | **`4/4` (`100%`)** | `5.32s – 17.61s` |
| `vllm-torchtpu` Optimized (CED + DSpark + PC) | `91.5% ± 2.0%` *(max_gen=512)* | `91.5% ± 2.0%` | **`4/4` (`100%`)** | `3.97s – 7.88s` *(prefix-cached at 120K)* |
| `sglang-torchtpu` Baseline (Cold) | `91.5% ± 2.0%` *(max_gen=1024)* | `91.5% ± 2.0%` | **`4/4` (`100%`)** | `7.95s – 28.91s` |
| `sglang-torchtpu` Optimized (Fused EP + DSpark) | `90.5% ± 2.1%` *(max_gen=1024)* | `90.5% ± 2.1%` | **`4/4` (`100%`)** | `4.57s – 16.40s` |

*(Intermediate ablations in [APPENDIX.md](APPENDIX.md) — vLLM CED+DSpark without prefix caching, vLLM bucket-128 + SC offload, SGLang Radix+SWA, and SGLang DSpark — did not run separate accuracy sweeps.)*

---

## How to Reproduce

### 1. Deploy TPU `v7x-8` Pods via LeaderWorkerSet

Replace `<YOUR_V7X_8_NODEPOOL>` and `<YOUR_MODELS_PVC>` in the sanitized manifests under [manifests/v7x-8/](manifests/v7x-8/), then apply:

```bash
kubectl apply -f manifests/v7x-8/vllm-torchtpu/lws-deepseek-v41-vllm-v7x8.yaml
# or for SGLang-TorchTPU:
kubectl apply -f manifests/v7x-8/sglang-torchtpu/lws-deepseek-v41-sglang-v7x8.yaml
```

### 2. Launch `vllm-torchtpu` Optimized (`DP=16/EP=16` across 2 Hosts)

Inside the `vllm/vllm-torchtpu:nightly-20261217-3931756-v0.34.0` container, clone `vllm-project/vllm-torchtpu` branch `forge/n7ppbnvn/dsv41-28-register` into `/dev/shm/vllm-torchtpu-dsv41` and place `src` on `PYTHONPATH`. Run on Host 0 (master IP `$MASTER_IP`) and Host 1 (`--headless --data-parallel-start-rank 8`, omitting `--host`/`--port`):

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

### 3. Launch `sglang-torchtpu` Optimized (`2 × TP=8/attn_dp=8/EP=8`)

Run on each of the two 4-chip hosts (`lmsysorg/sglang:nightly-dev-tpu-20261230-9f14796`), then route traffic across both hosts via [scripts/prefix_router.py](scripts/prefix_router.py) using **`--mode least_inflight`** (required so single-group prefix sweeps balance across both hosts):

```bash
export SGLANG_PLATFORM=tpu_oot
export TPU_HOST_BOUNDS=1,1,1
export TPU_CHIPS_PER_HOST_BOUNDS=2,2,1
export TPU_TOPOLOGY=2x2x1
export TPU_SKIP_MDS_QUERY=true
export SGLANG_DSV4_FP4_EXPERTS=1
export SGLANG_DSV4_FP4_DEQUANT=0
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared
export SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=1
export SGLANG_SHARED_EXPERT_TP1=1
export SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=auto
export SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM=1
export SGLANG_TPU_SCTOPK_COMPACT=1
export SGLANG_TPU_SCTOPK_FLAT_SCORES=1
export SGLANG_TPU_DSA_INDEX_MXU_KEY_SCALES=1
export SGLANG_TPU_DSA_INDEX_TC_BLOCK_MAXIMA=1
export SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL=1
export SGLANG_TPU_PADDED_LOGITS_SAMPLING=1
export LIBTPU_INIT_ARGS="--xla_tpu_offload_gather_to_sparsecore=false --xla_tpu_dvfs_p_state=7 --xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0 --xla_mosaic_unsafe_allow_multicore_remote_dma=true"

python3 -m sglang.launch_server \
  --model-path /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --device tpu --dtype bfloat16 --trust-remote-code --no-enable-multimodal \
  --load-format runai_streamer \
  --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head \
  --host 0.0.0.0 --port 30001 \
  --attention-backend dsv4 --page-size 256 --kv-cache-dtype bfloat16 \
  --context-length 131072 --max-running-requests 512 \
  --chunked-prefill-size 8192 --max-prefill-tokens 8192 \
  --mem-fraction-static 0.83 \
  --enable-encoder-swa-bounded-replay --enable-prefill-delayer \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 \
  --enable-torch-compile --tpu-compile-tracer direct --use-spmd-compile \
  --tpu-compile-tokens 512 1024 2048 --tpu-compile-bs 8 16 32 48 64 \
  --torch-compile-max-bs 64 --grammar-backend none --random-seed 1234 --enable-metrics

# On Host 0, balance traffic across both 4-chip replicas:
python3 scripts/prefix_router.py \
  --host 127.0.0.1 --port 30000 \
  --backends "http://${HOST0_IP}:30001,http://${HOST1_IP}:30001" \
  --mode least_inflight --prefix-chars 4096
```

### 4. Run Benchmark Suites & Regenerate Tables/Charts

```bash
# Run short_cold, long_cold, or prefix_sweep
python3 scripts/run_dsv41_suite.py \
  --suite short_cold --base-url http://127.0.0.1:8000 \
  --engine vllm-torchtpu --label v7x8_vllm_opt \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tokenizer /models/models/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --num-chips 8 --out-dir results/v7x-8/vllm-torchtpu/optimized-ced-dspark-pc/short_cold

# Regenerate the 29-case comparison table and all PNG charts from raw JSONs
python3 scripts/generate_comparison_v7x8.py
uv run --with matplotlib --with numpy python3 scripts/generate_charts_v7x8.py
```

---

## Detailed Comparisons, Optimization Appendix & Raw Artifacts

- **Full 29-case engine comparison (`v7x-8` `vLLM` vs. `SGLang`):** [comparisons/v7x-8-vllm-vs-sglang.md](comparisons/v7x-8-vllm-vs-sglang.md)
- **Complete optimization log, XProf breakdowns, roofline SoL analysis, what worked vs. what didn't, and full replicate variance:** [APPENDIX.md](APPENDIX.md)
- **Raw benchmark JSONs & diagnostic/roofline reports:** [results/v7x-8/](results/v7x-8/)
- **Sanitized GKE manifests:** [manifests/v7x-8/](manifests/v7x-8/)
