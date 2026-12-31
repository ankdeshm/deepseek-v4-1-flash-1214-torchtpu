# DeepSeek-V4.1-Flash-1214 Analytic TPU v5p Roofline Speed-of-Light (SoL) Report

**Provenance:** `modeled` (analytic Speed-of-Light floor; zero accelerator execution; 100% kernel efficiency, fully exposed collectives).

**Headline Summary:** On Cloud TPU `v5p-16` (`2x2x4`, 95 GiB user-allocatable HBM/chip, 2,765 GB/s HBM, 459 TFLOP/s BF16/FP8 MXU), `DeepSeek-V4.1-Flash-1214` (552.15B backbone + 14.26B DSpark 3L in FP8 + FP4 routed experts, 196.61B Engram CPU-offloaded) requires **42.53 GiB/chip** on 8-chip `DP=8/EP=8`, **34.74 GiB/chip** on `TP=8/EP=8`, **26.28 GiB/chip** on 16-chip `DP=16/EP=16`, and **17.94 GiB/chip** on `TP=16/EP=16`. Because TPU v5p provides no native 2× FP8 or FP4 MXU acceleration (MXU stays at 459 TFLOP/s), FP4/FP8 quantization cuts HBM weight traffic by 2×–4× and keeps decode strictly **HBM-bound** up to `b = 256` (`10.93 ms` step / `23,427 tok/s` slice on `DP=16/EP=16` at 32K FP8 KV; `16.95 ms` step / `4.84 ms` effective TPOT at `tau = 3.5` with DSpark `k=5`), while `TP=16/EP=16` leads low-latency decode (`b <= 64`, `1.48 ms` active-expert SoL / `7.38 ms` static-read floor at `b=1`) and single-prompt prefill (`340.3 ms` at 32K 20L Causal Encoder, or `226.2 ms` with Sequence Parallelism), and `DP=16/EP=16` leads aggregate prefill throughput (**243,084 tok/s** slice / 15,193 tok/s/chip at 32K 20L, MXU + 3D-mesh ICI bound).

## Reproduce

```bash
# 1. Verify bundled roofline.py arithmetic (50 unit tests)
python3 <tpu-agent-suite-tool> --selftest

# 2. Run exact DeepSeek-V4.1-Flash-1214 v5p analytic roofline model (with 5 hand-recompute assertions)
python3 deepseek_v41_v5p_roofline_model_v2.py \
  --config docs/deepseek-v4.1-flash-1214-config.json \
  --json-out deepseek_v41_flash_v5p_roofline.json

# 3. Run roofline.py + roofline_data.py shared-op reference cross-check
python3 <tpu-agent-suite-tool> \
  v5p_dsv41_moe_ref_v2.json --layer-csv v5p_dsv41_moe_ref_v2.layers.csv > v5p_dsv41_moe_ref_v2.raw.txt
python3 <tpu-agent-suite-tool> \
  --run v5p_dsv41_moe_ref_v2.json v5p_dsv41_moe_ref_v2.layers.csv -o roofline_data.json
```

## 1. Inputs & Provenance

### 1.1 Model Configuration (`deepseek-v4.1-flash-1214-config.json`)

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Model / Architecture | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`DeepseekV41ForCausalLM`) | Exact `config.json` |
| Backbone Parameters | **552.15B** (40L routed MoE 543.58B + shared 1.42B + attn 5.19B + embed/LM 1.32B + vision 0.411B) | Derived from `config.json` (HF card: 552B) |
| Auxiliary Modules | DSpark 3L: **14.26B** (128 FP4 experts/L, top-3); Engram CPU tables: **196.61B** (2 layers) | `config.json` (HF card: 196B Engram) |
| Active Parameters / Token | **7.63B** prefill (20L Causal Encoder) / **15.92B** decode (40L full stack) | Derived (HF card: 8B prefill / 16B decode) |
| Layer Stack (`compress_ratios`) | 40 main layers (L0–1 `cr=0` SWA; L2–19 `cr=2` Causal Encoder; L20–39 `cr=1` Decoder) + 3 DSpark layers (`cr=0`) | `config.json` (43 entries) |
| CSA2 Attention | $H_q=64$, $H_{kv}=1$, $D_h=512$, $D_r=64$, $D_{c,q}=1280$, $G_o=8 \times D_o=1024$ (8192 bottleneck), $W=128$ | `config.json` + V4 family calibration |
| KV & Indexer Sharing | `kv_source_layer_ids=[2, 8, 14, 20]`; `index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36]`; $H_{idx}=32, D_{idx}=128, K_{idx}=512$; L20 candidate blocks $2048 \times 8 = 16,384$ | `config.json` |
| MoE | 384 routed experts ($K=6$) + 1 shared expert, $F=2304$ (SwiGLU, fused epilogue) | `config.json` |
| mHC / Engram / DSpark | `hc_mult=4` (Sinkhorn 20 iters); Engram at L1, L14 ($8 \times 256 = 2048$ dim, CPU-offloaded); DSpark `block_size=5` targeting L37–39 | `config.json` |
| Checkpoint Precision | FP8 weights (`32x32` `ue8m0` scales), **FP4 routed experts** (`0.5 + 1/1024 = 0.5010 B/param`), BF16 Embed/LM Head/Router, **BF16 and FP8 KV cache** modelled (native FP4 KV shown in occupancy) | `config.json` + prompt |

### 1.2 Cloud TPU v5p Hardware Specifications (`v5p-16`, `2x2x4`)

| Hardware Field | Per-Chip Value (Megacore) | Basis & Source |
| :--- | :--- | :--- |
| Chip Organization | 2 TensorCores / chip, Megacore unified HBM (`d2d = false`, 1 logical device/chip) | [Cloud TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py) |
| Peak MXU Compute (BF16) | **459 TFLOP/s** per chip (8 MXUs of 128×128) | [Cloud TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py) |
| Peak MXU Compute (FP8 / FP4) | **459 TFLOP/s** (FP8 = 1× BF16 on v5p; no native FP4 MXU; INT8 = 918 TOP/s tested in sensitivity) | [Cloud TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p), `quantization.md`, `precision_ladder.md` |
| MXU Contracting Min Dim | **128** (`mxu_column_size = 128`; $D_r=64 \to 128$ is 2× pad; $D_{idx}=128$ is 1× no pad) | [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py), `mxu.md` |
| Peak VPU Compute (FP32) | **14.0 TFLOP/s** per chip (`~7.0 TFLOP/s/core` at 1.75 GHz est.; FP32-only pre-v6e) | Assumed from `vpu.md` / [Scaling Book](https://jax-ml.github.io/scaling-book/tpus/) (clock undisclosed) |
| HBM Capacity | **95 GiB** user-allocatable per chip (96 GiB physical; **85.5 GiB** at `gpu_memory_utilization=0.90`) | [Cloud TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p) |
| HBM Bandwidth | **2,765 GB/s** per chip (sensitivity: 2,460 GB/s from `jax/_src/tpu_info.py`) | [Cloud TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p) |
| On-Chip VMEM / SparseCore | 64 MiB VMEM/core (128 MiB/chip; 63.94 MiB usable scoped E1001); 4 SparseCores × 16 subcores × 512 KiB SPMEM | [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py), [OpenXLA E1001](https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md) |
| ICI Bandwidth & Mesh | **1,200 GB/s** bidi/chip = **100 GB/s** one-way/link (sensitivity: 90 GB/s Scaling Book); `2x2x2` & `2x2x4` are **3D sub-cube meshes without wraparound** (`lanes = 1`) | [Cloud TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p), [Scaling Book](https://jax-ml.github.io/scaling-book/tpus/) |
| Host VM (`ct5p-hightpu-4t`) | 4 chips/host, 208 vCPUs, **448 GB RAM** (224 GB/NUMA), PCIe ~16 GB/s/chip, DCN 50 Gbps/chip | [Cloud TPU v5p](https://docs.cloud.google.com/tpu/docs/v5p), [Scaling Book](https://jax-ml.github.io/scaling-book/tpus/) |
| Modelling Constants (Assumed) | `hop_latency=1e-6`, `launch_overhead=0.0` (13.5 µs in sensitivity), `memory_utilization=0.90`, `resident_overhead_gb=4.0`, `kernel_efficiency=1.0` | Package starting config (`COLLECTIVE.md`, `roofline.py`) |

### 1.3 TPU v5p Arithmetic Intensity Ridge Points (459 TFLOP/s / 2,765 GB/s)

- **Raw BF16 ridge point:** **166.0 FLOPs/byte** (`B_crit = 166.0` tokens for BF16 dense GEMMs).
- **FP8 dense/attention weights (1 B/param, 459 TFLOP/s MXU):** **`B_crit = 83.0` tokens**.
- **FP4 routed MoE experts (0.5 B/param, 459 TFLOP/s MXU):** **`B_crit = 41.5` tokens per expert** $\implies$ across $E=384, K=6$, the EP group reaches the MXU ridge only at **$T_{\text{ep,crit}} = 2656$ tokens** (`332` tokens/chip on EP=8, `166` tokens/chip on EP=16). Consequently, **all slice-wide decode sweeps (`b = 1..256`, and even `b = 256` with DSpark `k=5` at `T_ep = 1,280`) stay HBM-bound on routed MoE weights.**

## 2. Per-Chip HBM Footprint, KV Capacity Gate & Host RAM (Engram)

### 2.1 Per-Chip HBM Weight Residency (`32x32` `ue8m0` scales, including DSpark 3L & Vision Tower)

| Topology | Chips / Hosts | Routed MoE 40L (FP4) | DSpark 3L (FP4) | Attn + Shared (FP8) | Embed + LM (BF16) | Other (Idx/Router/mHC/DSpark/Vis) | **Total Weights / Chip** | **Avail. KV Pool / Chip** (90% util − 4 GiB) | **Slice Eff. KV Pool** |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8chip_dp8_ep8` | 8 / 2 | 31.70 GiB | 0.79 GiB | 6.15 GiB | 2.47 GiB | 1.41 GiB | **42.53 GiB** (+2.18 if 1×32) | **38.97 GiB** | **311.8 GiB** |
| `8chip_tp8_ep8` | 8 / 2 | 31.70 GiB | 0.79 GiB | 0.99 GiB | 0.31 GiB | 0.93 GiB | **34.74 GiB** (+2.01 if 1×32) | **46.76 GiB** | **46.8 GiB** |
| `16chip_dp16_ep16` | 16 / 4 | 15.85 GiB | 0.40 GiB | 6.15 GiB | 2.47 GiB | 1.41 GiB | **26.28 GiB** (+1.20 if 1×32) | **55.22 GiB** | **883.5 GiB** |
| `16chip_tp16_ep16` | 16 / 4 | 15.85 GiB | 0.40 GiB | 0.63 GiB | 0.15 GiB | 0.91 GiB | **17.94 GiB** (+1.02 if 1×32) | **63.56 GiB** | **63.6 GiB** |

Key memory takeaways:
- **FP4 routed experts are mandatory for 8-chip v5p:** All 4 topologies fit comfortably inside 95 GiB/chip HBM (19%–45% weight occupancy). In contrast, storing the 543.6B routed experts in FP8 would take 63.3 GiB/chip on 8 chips (+10.5 GiB replicated = 73.8 GiB, tight), and BF16 would take 126.6 GiB/chip (OOM on 8 chips).
- **Replicated non-expert tax on `DP/EP` (`TP=1`):** Under `DP=16/EP=16`, replicated Attention (`4.83 GiB`), Shared Expert (`1.32 GiB`), Embed/LM Head (`2.47 GiB`), and DSpark/Vision/mHC (`1.41 GiB`) add **10.03 GiB/chip** (38% of per-chip weights). `TP=16/EP=16` shards those down to **1.69 GiB/chip**, explaining why `TP` outperforms `DP` at low batch (`b <= 32–64`).
- **`H_kv = 1` KV replication penalty on `TP`:** Because CSA2 has `num_key_value_heads = 1`, `TP` provides **zero KV sharding** (`46.8 GiB` slice-wide KV on `TP=8` vs `311.8 GiB` on `DP=8`; `63.6 GiB` on `TP=16` vs `883.5 GiB` on `DP=16` — a **13.9×** effective capacity advantage for `DP=16`).

### 2.2 CSA2 KV Cache Occupancy & Maximum Concurrent Sequences

Cross-layer KV sharing (`kv_source_layer_ids = [2, 8, 14, 20]`) with ratio-2 compression on L2/L8/L14 and ratio-1 on L20 yields `3 × 0.5 + 1.0 = 2.5` effective global KV layers per token (plus `128`-token sliding-window ring buffers and FP8 indexer K cache), reducing KV footprint by ~16× vs a non-shared 40-layer model. Below shows both the primary single-`wkv` (`576` dims/entry) footprint and a conservative separate-K/V (`1088` dims, 8 indexer caches) upper bound:

| Context | KV Dtype | Single-`wkv` Per Seq | Separate-KV Bound | Max Seqs `DP8` | Max Seqs `TP8` | Max Seqs `DP16` | Max Seqs `TP16` |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | `bf16` | 4.0 MiB | 11.4 MiB | 80,438 (27,911) | 12,064 (4,186) | 227,950 (79,097) | 16,400 (5,690) |
| 1K | `fp8` | 2.1 MiB | 6.1 MiB | 149,133 (52,120) | 22,368 (7,817) | 422,623 (147,702) | 30,406 (10,626) |
| 1K | `fp4` | 1.2 MiB | 3.5 MiB | 260,271 (92,032) | 39,037 (13,803) | 737,571 (260,808) | 53,066 (18,764) |
| 32K | `bf16` | 100.8 MiB | 201.3 MiB | 3,165 (1,585) | 474 (237) | 8,971 (4,493) | 645 (323) |
| 32K | `fp8` | 55.4 MiB | 113.7 MiB | 5,760 (2,808) | 863 (421) | 16,323 (7,959) | 1,174 (572) |
| 32K | `fp4` | 32.7 MiB | 69.8 MiB | 9,759 (4,571) | 1,463 (685) | 27,656 (12,955) | 1,989 (932) |
| 64K | `bf16` | 200.8 MiB | 397.3 MiB | 1,589 (803) | 238 (120) | 4,504 (2,276) | 324 (163) |
| 64K | `fp8` | 110.4 MiB | 224.7 MiB | 2,891 (1,421) | 433 (213) | 8,192 (4,026) | 589 (289) |
| 64K | `fp4` | 65.2 MiB | 138.3 MiB | 4,895 (2,307) | 734 (346) | 13,873 (6,540) | 998 (470) |

*Parentheses show the conservative separate-K/V upper bound. Note that on `TP=8/EP=8` at 32K BF16 KV, the separate-K/V bound admits 237 sequences (`< 256`), whereas single-`wkv` BF16 admits 474 sequences and FP8 KV admits 863 (421 conservative).*

### 2.3 CPU-Offloaded Engram Host RAM Sizing (`ct5p-hightpu-4t`)

- **Engram table size:** `(384,006,168 + 384,016,682) × 256 = 196.61B` params $\implies$ **393.2 GB in BF16** or **196.6 GB in FP8/INT8**.
- **Per-host RAM (`ct5p-hightpu-4t`):** 448 GB/host (224 GB per NUMA node). Replicating full BF16 Engram tables on every host consumes **87.8%** of host RAM (crossing the 224 GB NUMA boundary and leaving only ~55 GB for OS/vLLM). Storing Engram in **FP8/INT8 (196.6 GB = 43.9% of 1 host, fits inside 1 NUMA node)** or sharding tables across hosts (**43.9%** of 896 GB on 8 chips; **21.9%** of 1,792 GB on 16 chips) avoids host OOM and cross-NUMA penalties.
- **PCIe transfer cost (16 GB/s/chip):** `2 layers × 2048 dim × 2 B = 8 KiB/token`. At decode `b=256` (16 tok/chip on DP16), transfer is only `128 KiB` (`0.008 ms`, or `2 MiB / 0.13 ms` on TP16); at 64K prefill, `512 MiB` (`33.6 ms` across 32 chunks) is cleanly prefetchable/overlapped with L0 and L2–13 because token IDs are known before layer 0.

## 3. Headline Speed-of-Light (SoL) Floors

### 3.1 Decode SoL at Identical Slice-Wide Concurrency (`b = 1, 32, 64, 128, 256`)

Every decode row reports:
- **Active-Expert SoL (`k=1`):** Ideal sparse-read floor assuming Pallas GMM skips 0-token experts (coupon-collector expected active experts per chip, floored at 1 expert on critical path).
- **Static-Read Floor (`k=1`):** Upper bound if a static-loop grouped GEMM streams all `E/EP` local experts unconditionally (converges with active-expert SoL by `b = 256`, where 98.2% of experts are touched).
- **DSpark `k=5` Verify + 3L Draft:** One 40L target verify pass of `5 × b` tokens plus one parallel 3-layer DSpark block-5 draft pass. Effective TPOT is shown at **`tau = 3.5`** (mid-range acceptance) and **`tau = 5.0`** (100%-acceptance theoretical floor).

#### Decode — 1K Context (FP8 KV Cache; BF16 KV Delta Noted)

| Topology | Slice Batch `b` | `k=1` Step / TPOT (FP8 KV) | `k=1` Slice tok/s | `k=1` BF16 KV Step | `k=1` Static All-Read | `k=5` Total Step (40L+3L) | `k=5` Eff. TPOT (`tau=3.5` / `5.0`) | `k=5` Slice tok/s (`tau=3.5`) | Dominant Bound (`k=1` / `k=5`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `8chip_dp8_ep8` | 1 | **3.68 ms** | 272 | 3.68 ms | 15.74 ms | 5.25 ms | **1.50** / 1.05 ms | 667 | HBM / HBM |
| `8chip_dp8_ep8` | 32 | **8.45 ms** | 3,788 | 8.47 ms | 15.88 ms | 16.68 ms | **4.77** / 3.34 ms | 6,713 | HBM / HBM |
| `8chip_dp8_ep8` | 64 | **11.59 ms** | 5,522 | 11.63 ms | 16.08 ms | 18.60 ms | **5.31** / 3.72 ms | 12,046 | HBM / HBM |
| `8chip_dp8_ep8` | 128 | **14.84 ms** | 8,625 | 14.92 ms | 16.48 ms | 20.66 ms | **5.90** / 4.13 ms | 21,682 | HBM / HBM |
| `8chip_dp8_ep8` | 256 | **17.05 ms** | 15,011 | 17.22 ms | 17.27 ms | 26.47 ms | **7.56** / 5.29 ms | 33,851 | HBM / HBM |
| `8chip_tp8_ep8` | 1 | **1.33 ms** | 754 | 1.33 ms | 13.38 ms | 2.24 ms | **0.64** / 0.45 ms | 1,563 | HBM / HBM |
| `8chip_tp8_ep8` | 32 | **6.58 ms** | 4,862 | 6.75 ms | 14.02 ms | 15.86 ms | **4.53** / 3.17 ms | 7,062 | HBM / HBM |
| `8chip_tp8_ep8` | 64 | **10.18 ms** | 6,284 | 10.51 ms | 14.68 ms | 20.40 ms | **5.83** / 4.08 ms | 10,979 | HBM / HBM |
| `8chip_tp8_ep8` | 128 | **14.45 ms** | 8,861 | 15.10 ms | 16.09 ms | 27.82 ms | **7.95** / 5.56 ms | 16,102 | HBM / HBM |
| `8chip_tp8_ep8` | 256 | **19.04 ms** | 13,449 | 20.35 ms | 19.25 ms | 42.50 ms | **12.14** / 8.50 ms | 21,080 | HBM / HBM |
| `16chip_dp16_ep16` | 1 | **3.94 ms** | 254 | 3.94 ms | 9.84 ms | 5.14 ms | **1.47** / 1.03 ms | 681 | HBM / HBM |
| `16chip_dp16_ep16` | 32 | **6.20 ms** | 5,162 | 6.21 ms | 9.92 ms | 10.89 ms | **3.11** / 2.18 ms | 10,287 | HBM / HBM |
| `16chip_dp16_ep16` | 64 | **7.82 ms** | 8,187 | 7.84 ms | 10.06 ms | 12.09 ms | **3.46** / 2.42 ms | 18,521 | HBM / HBM |
| `16chip_dp16_ep16` | 128 | **9.54 ms** | 13,423 | 9.58 ms | 10.36 ms | 13.63 ms | **3.90** / 2.73 ms | 32,867 | HBM / HBM |
| `16chip_dp16_ep16` | 256 | **10.83 ms** | 23,636 | 10.91 ms | 10.94 ms | 16.62 ms | **4.75** / 3.33 ms | 53,897 | HBM / HBM |
| `16chip_tp16_ep16` | 1 | **1.47 ms** | 679 | 1.48 ms | 7.37 ms | 1.89 ms | **0.54** / 0.38 ms | 1,857 | collective / HBM |
| `16chip_tp16_ep16` | 32 | **4.27 ms** | 7,490 | 4.44 ms | 7.99 ms | 9.95 ms | **2.84** / 1.99 ms | 11,252 | HBM / HBM |
| `16chip_tp16_ep16` | 64 | **6.38 ms** | 10,025 | 6.71 ms | 8.63 ms | 13.57 ms | **3.88** / 2.71 ms | 16,508 | HBM / HBM |
| `16chip_tp16_ep16` | 128 | **9.13 ms** | 14,024 | 9.78 ms | 9.95 ms | 20.04 ms | **5.72** / 4.01 ms | 22,359 | HBM / HBM |
| `16chip_tp16_ep16` | 256 | **12.67 ms** | 20,209 | 13.98 ms | 12.78 ms | 32.90 ms | **9.40** / 6.58 ms | 27,236 | HBM / HBM |

#### Decode — 32K Context (FP8 KV Cache; BF16 KV Delta Noted)

| Topology | Slice Batch `b` | `k=1` Step / TPOT (FP8 KV) | `k=1` Slice tok/s | `k=1` BF16 KV Step | `k=1` Static All-Read | `k=5` Total Step (40L+3L) | `k=5` Eff. TPOT (`tau=3.5` / `5.0`) | `k=5` Slice tok/s (`tau=3.5`) | Dominant Bound (`k=1` / `k=5`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `8chip_dp8_ep8` | 1 | **3.68 ms** | 272 | 3.69 ms | 15.74 ms | 5.27 ms | **1.51** / 1.05 ms | 664 | HBM / HBM |
| `8chip_dp8_ep8` | 32 | **8.47 ms** | 3,777 | 8.49 ms | 15.91 ms | 16.77 ms | **4.79** / 3.35 ms | 6,680 | HBM / HBM |
| `8chip_dp8_ep8` | 64 | **11.64 ms** | 5,499 | 11.68 ms | 16.13 ms | 18.76 ms | **5.36** / 3.75 ms | 11,941 | HBM / HBM |
| `8chip_dp8_ep8` | 128 | **14.94 ms** | 8,570 | 15.02 ms | 16.58 ms | 20.99 ms | **6.00** / 4.20 ms | 21,345 | HBM / HBM |
| `8chip_dp8_ep8` | 256 | **17.25 ms** | 14,842 | 17.41 ms | 17.47 ms | 27.12 ms | **7.75** / 5.42 ms | 33,036 | HBM / HBM |
| `8chip_tp8_ep8` | 1 | **1.33 ms** | 750 | 1.34 ms | 13.39 ms | 2.26 ms | **0.65** / 0.45 ms | 1,549 | HBM / HBM |
| `8chip_tp8_ep8` | 32 | **6.78 ms** | 4,723 | 6.94 ms | 14.21 ms | 16.53 ms | **4.72** / 3.31 ms | 6,774 | HBM / HBM |
| `8chip_tp8_ep8` | 64 | **10.57 ms** | 6,054 | 10.90 ms | 15.06 ms | 21.75 ms | **6.21** / 4.35 ms | 10,298 | HBM / HBM |
| `8chip_tp8_ep8` | 128 | **15.22 ms** | 8,410 | 15.88 ms | 16.86 ms | 30.52 ms | **8.72** / 6.10 ms | 14,679 | HBM / HBM |
| `8chip_tp8_ep8` | 256 | **20.58 ms** | 12,437 | 21.89 ms | 20.80 ms | 47.90 ms | **13.69** / 9.58 ms | 18,706 | HBM / HBM |
| `16chip_dp16_ep16` | 1 | **3.94 ms** | 254 | 3.95 ms | 9.85 ms | 5.16 ms | **1.48** / 1.03 ms | 678 | HBM / HBM |
| `16chip_dp16_ep16` | 32 | **6.21 ms** | 5,152 | 6.22 ms | 9.93 ms | 10.93 ms | **3.12** / 2.19 ms | 10,249 | HBM / HBM |
| `16chip_dp16_ep16` | 64 | **7.84 ms** | 8,162 | 7.86 ms | 10.09 ms | 12.18 ms | **3.48** / 2.44 ms | 18,397 | HBM / HBM |
| `16chip_dp16_ep16` | 128 | **9.58 ms** | 13,355 | 9.62 ms | 10.40 ms | 13.79 ms | **3.94** / 2.76 ms | 32,478 | HBM / HBM |
| `16chip_dp16_ep16` | 256 | **10.93 ms** | 23,427 | 11.01 ms | 11.04 ms | 16.95 ms | **4.84** / 3.39 ms | 52,859 | HBM / HBM |
| `16chip_tp16_ep16` | 1 | **1.48 ms** | 676 | 1.48 ms | 7.38 ms | 1.91 ms | **0.55** / 0.38 ms | 1,836 | collective / HBM |
| `16chip_tp16_ep16` | 32 | **4.47 ms** | 7,165 | 4.63 ms | 8.19 ms | 10.63 ms | **3.04** / 2.13 ms | 10,538 | HBM / HBM |
| `16chip_tp16_ep16` | 64 | **6.77 ms** | 9,452 | 7.10 ms | 9.02 ms | 14.92 ms | **4.26** / 2.98 ms | 15,016 | HBM / HBM |
| `16chip_tp16_ep16` | 128 | **9.90 ms** | 12,928 | 10.56 ms | 10.72 ms | 22.73 ms | **6.50** / 4.55 ms | 19,706 | HBM / HBM |
| `16chip_tp16_ep16` | 256 | **14.22 ms** | 18,008 | 15.53 ms | 14.32 ms | 38.29 ms | **10.94** / 7.66 ms | 23,398 | HBM / HBM |

#### BF16 KV vs FP8 KV Cache Impact (32K Context, `b = 256`)

| Topology | `k=1` BF16 KV Step | `k=1` FP8 KV Step | `k=1` FP8 Speedup | `k=5` BF16 KV Step | `k=5` FP8 KV Step | `k=5` FP8 Speedup | Per-Chip KV Read (`k=5` BF16 → FP8) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8chip_dp8_ep8` | 17.41 ms | 17.25 ms | 1.01× | 27.81 ms | 27.12 ms | **1.03×** | 4,344 → 2,449 MB |
| `8chip_tp8_ep8` | 21.89 ms | 20.58 ms | 1.06× | 53.38 ms | 47.90 ms | **1.11×** | 34,747 → 19,588 MB |
| `16chip_dp16_ep16` | 11.01 ms | 10.93 ms | 1.01× | 17.29 ms | 16.95 ms | **1.02×** | 2,172 → 1,224 MB |
| `16chip_tp16_ep16` | 15.53 ms | 14.22 ms | 1.09× | 43.78 ms | 38.29 ms | **1.14×** | 34,747 → 19,588 MB |

Because CSA2 attends to $\le 640$ sparse+SWA tokens per query, `DP` replicas read very little KV per chip (`b=256` on `DP16` is only 16 sequences/chip $\implies$ FP8 KV saves just 1%–3%). On `TP8`/`TP16`, however, all 256 sequences are replicated on every chip, so with DSpark `k=5` verify FP8 KV cuts KV traffic by ~15 GB/chip (`1.11×–1.14×` faster step) in addition to doubling KV capacity.

### 3.2 High-Concurrency Per-Replica DP Saturation (`b_per_chip = 32..256`, 32K Context, FP8 KV)

To locate the MXU ridge crossing (`T_ep_crit = 2,656` tokens) and maximum steady-state throughput on `DP/EP` topologies, we also sweep per-replica batch `b_local = 32, 64, 128, 256` (`B_slice` up to 2,048 on 8 chips and 4,096 on 16 chips):

| Topology | `b` / Chip | Slice `B` | `k=1` Step (ms) | `k=1` Slice tok/s (per chip) | `k=1` Bound Split | `k=5` Step (ms) | `k=5` Eff. TPOT (`tau=3.5`) | `k=5` Slice tok/s (`tau=3.5`) | `k=5` Bound Split |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `8chip_dp8_ep8` | 32 | 256 | 17.25 | **14,842** (1,855) | HBM 93%, collective 6% | 27.12 | 7.75 ms | 33,036 | HBM 63%, MXU 22%, collective 14% |
| `8chip_dp8_ep8` | 64 | 512 | 19.24 | **26,608** (3,326) | HBM 90%, collective 9%, MXU 2% | 41.14 | 11.75 ms | 43,561 | HBM 46%, MXU 36%, collective 18% |
| `8chip_dp8_ep8` | 128 | 1,024 | 23.68 | **43,235** (5,404) | HBM 69%, MXU 18%, collective 13% | 79.30 | 22.66 ms | 45,198 | MXU 68%, collective 18%, HBM 14% |
| `8chip_dp8_ep8` | 256 | 2,048 | 34.36 | **59,600** (7,450) | HBM 56%, MXU 28%, collective 16% | 158.20 | 45.20 ms | 45,310 | MXU 68%, collective 18%, HBM 14% |
| `16chip_dp16_ep16` | 32 | 512 | 12.30 | **41,625** (2,602) | HBM 82%, collective 16%, MXU 1% | 25.15 | 7.18 ms | 71,256 | HBM 42%, collective 33%, MXU 25% |
| `16chip_dp16_ep16` | 64 | 1,024 | 14.83 | **69,034** (4,315) | HBM 75%, collective 23%, MXU 2% | 48.16 | 13.76 ms | 74,427 | MXU 55%, collective 33%, HBM 12% |
| `16chip_dp16_ep16` | 128 | 2,048 | 20.77 | **98,580** (6,161) | HBM 49%, collective 30%, MXU 21% | 95.66 | 27.33 ms | 74,934 | MXU 56%, collective 32%, HBM 12% |
| `16chip_dp16_ep16` | 256 | 4,096 | 37.12 | **110,352** (6,897) | MXU 51%, collective 32%, HBM 16% | 190.67 | 54.48 ms | 75,189 | MXU 56%, collective 32%, HBM 12% |

Notice a critical DSpark saturation crossover: at low-to-moderate batch (`B_slice <= 512`), DSpark `k=5` (`tau = 3.5`) delivers **1.7×–2.5× higher throughput and lower TPOT** by amortizing HBM MoE weight reads across 5 tokens. Once `B_slice >= 2,048` on `DP=16/EP=16`, `k=1` crosses into the MXU+ICI regime (**110,352 tok/s** slice = **6,897 tok/s/chip** at `B_slice = 4,096`), where `k=5` becomes compute+collective saturated (**75,189 tok/s** at `tau = 3.5` due to 30% rejected tokens + 3L draft cost) and should be dynamically disabled at extreme batch.

### 3.3 Prefill SoL (`2K`, `32K`, `64K` Prompts; Chunk Budget `mnbt = 2048`, FP8 KV)

Because all global KV-producing layers (`kv_source_layer_ids = [2, 8, 14, 20]`) lie within the 20-layer Causal Encoder + L20 boundary (matching the HF card's **8B active prefill / 16B active decode**), we report both **20L Causal Encoder Prefill** (primary architecture floor) and **40L Full-Stack Prefill** (upper bound if an unoptimized engine runs all 40 layers on prompt tokens):

| Topology | Prompt | **20L Encoder TTFT** | 20L Slice tok/s (per chip) | 20L Bound Split | 40L Full TTFT | 40L Slice tok/s | 20L BF16 KV TTFT |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `8chip_dp8_ep8` | 2K | **112.7 ms** | **145,382** (18,173) | MXU 68%, collective 19%, HBM 12% | 220.8 ms | 74,189 | 112.7 ms |
| `8chip_dp8_ep8` | 32K | **1,770.0 ms** | **148,099** (18,512) | MXU 70%, collective 19%, HBM 11% | 3,557.4 ms | 73,689 | 1,770.1 ms |
| `8chip_dp8_ep8` | 64K | **3,552.5 ms** | **147,581** (18,448) | MXU 70%, collective 19%, HBM 10% | 7,156.0 ms | 73,266 | 3,552.6 ms |
| `8chip_tp8_ep8` | 2K | **27.4 ms** | **74,890** (9,361) | HBM 54%, MXU 26%, collective 20% | 53.2 ms | 38,468 | 27.4 ms |
| `8chip_tp8_ep8` | 32K | **428.3 ms** | **76,509** (9,564) | HBM 53%, MXU 27%, collective 19% | 856.0 ms | 38,279 | 428.3 ms |
| `8chip_tp8_ep8` | 64K | **858.4 ms** | **76,345** (9,543) | HBM 53%, MXU 28%, collective 19% | 1,720.3 ms | 38,096 | 858.5 ms |
| `16chip_dp16_ep16` | 2K | **136.9 ms** | **239,266** (14,954) | MXU 56%, collective 33%, HBM 10% | 269.2 ms | 121,735 | 137.0 ms |
| `16chip_dp16_ep16` | 32K | **2,156.8 ms** | **243,084** (15,193) | MXU 57%, collective 34%, HBM 9% | 4,330.8 ms | 121,060 | 2,156.8 ms |
| `16chip_dp16_ep16` | 64K | **4,326.0 ms** | **242,390** (15,149) | MXU 58%, collective 34%, HBM 9% | 8,702.7 ms | 120,489 | 4,326.0 ms |
| `16chip_tp16_ep16` | 2K | **21.9 ms** | **93,377** (5,836) | HBM 50%, collective 28%, MXU 22% | 42.2 ms | 48,495 | 21.9 ms |
| `16chip_tp16_ep16` | 32K | **340.3 ms** | **96,279** (6,017) | HBM 50%, collective 27%, MXU 23% | 678.5 ms | 48,298 | 340.4 ms |
| `16chip_tp16_ep16` | 64K | **681.6 ms** | **96,155** (6,010) | HBM 50%, collective 27%, MXU 23% | 1,362.8 ms | 48,090 | 681.6 ms |

Prefill scales **nearly linearly** from 2K to 64K (within 2% constant tok/s) because CSA2 caps core attention at $\le 640$ keys/query and L20's hierarchical candidate indexer caps decoder reindexing at $\le 16,384$ keys. `TP=16/EP=16` minimizes single-prompt TTFT (**21.9 ms** @ 2K, **340.3 ms** @ 32K, **681.6 ms** @ 64K; dropping to **226.2 ms** @ 32K with TP+SP), while `DP=16/EP=16` maximizes aggregate slice prefill throughput (**243,084 tok/s** = 15,193 tok/s/chip — **2.52×** higher than `TP=16`).

## 4. Where the Time Goes & Dominant Bottlenecks

### 4.1 Block-Level Breakdown Across Representative Cells (`v5p-16`, 32K Context, FP8 KV)

| Cell | Total (ms) | Routed MoE | Collectives | mHC (4×) | Attn Proj+Out | Attn Core | Indexer | Shared+Perm | Head/DSpark/Other | Bound Split |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Decode `DP16/EP16` `b=256` `k=1` | **10.93** | 6.09 | 1.30 | 0.17 | 1.93 | 0.17 | 0.12 | 0.58 | 0.56 | HBM 87%, collective 12% |
| Decode `TP16/EP16` `b=256` `k=1` | **14.22** | 6.09 | 2.12 | 1.90 | 0.71 | 1.40 | 1.65 | 0.19 | 0.16 | HBM 78%, collective 15%, MXU 7% |
| Decode `DP16/EP16` `b=256` `k=5` | **16.95** | 6.36 | 4.12 | 0.63 | 2.16 | 0.80 | 0.22 | 0.85 | 1.81 | HBM 70%, collective 26%, MXU 3% |
| Decode `TP16/EP16` `b=256` `k=5` | **38.29** | 6.36 | 7.36 | 9.52 | 3.54 | 5.92 | 1.82 | 0.93 | 2.84 | HBM 62%, collective 21%, MXU 17% |
| Prefill `DP16/EP16` 32K (20L) | **2,156.82** | 607.04 | 726.54 | 121.91 | 382.61 | 129.99 | 11.14 | 164.42 | 13.17 | MXU 57%, collective 34%, HBM 9% |
| Prefill `TP16/EP16` 32K (20L) | **340.34** | 52.01 | 90.69 | 121.91 | 46.70 | 8.14 | 1.86 | 11.91 | 7.12 | HBM 50%, collective 27%, MXU 23% |

### 4.2 Five Structural Bottlenecks Specific to DeepSeek-V4.1-Flash on TPU v5p

1. **Decode (`b = 1..256`) is dominated by HBM weight reads (62%–95% of step time):** Even with FP4 routed experts, reading 31.7 GiB/chip (8-chip) or 15.85 GiB/chip (16-chip) across 40 layers sets an unavoidable HBM floor of **12.31 ms (EP=8)** and **6.16 ms (EP=16)** once all experts are hit (`b >= 128`). On `DP/EP`, replicated FP8 Attention + Shared + BF16 LM Head add another ~3.1 ms/step.
2. **Exact `TP/EP` vs `DP/EP` crossover:** At `b = 1..32`, `TP/EP` wins by **1.4×–2.7×** because it shards the ~10 GiB of non-expert weights (`wq_b`, `wo_a`, `wo_b`, shared expert, LM Head). Above **`b >= 64` (with DSpark `k=5`)** or **`b >= 128` (`k=1`)**, `DP/EP` wins because `TP` suffers triple replication: (i) `H_kv = 1` replicates all KV and indexer K reads on every chip, (ii) without SP, `mHC`'s 4× residual stream (`[T, 4, 5120]`) is replicated on every chip, and (iii) `TP` pays `2×` All-Reduce per layer vs `DP/EP`'s `1×` AG+RS.
3. **3D sub-cube non-wraparound ICI mesh (`2x2x4`, `lanes = 1`):** Because `v5p-16` (`2x2x4`) is smaller than one `4x4x4` OCS cube, all 3 ICI axes lack wraparound links, doubling collective bandwidth time vs a full 3D torus. Under `DP=16/EP=16`, exposed EP collectives consume **33.7% of 32K prefill** (`726.54 ms`) and **26.1% of `b=256, k=5` decode** (`4.42 ms` including DSpark 3L).
4. **Replicated 4× `mHC` residual traffic on plain `TP` (`SP = false`):** In `TP=16/EP=16` 32K prefill (20L), `mHC` alone takes **121.91 ms (35.8% of TTFT)** — the single largest block — because every chip streams `[2048, 4, 5120]` BF16 tensors across HBM twice per layer. Enabling Sequence Parallelism (`TP+SP`) shards `mHC` across 16 chips and cuts `TP=16` 32K TTFT from **340.3 ms to 226.2 ms (-33.5%)**.
5. **TPU v5p MXU FP8 = BF16 (459 TFLOP/s) & 128×128 padding:** Unlike TPU7x (where FP8 is 2× BF16 and MXU is 256×256), v5p runs FP8/dequantized-FP4 at 459 TFLOP/s, making `DP16` prefill 57% MXU-bound (reducible by 1.34× only via load-time INT8 W8A8 requantization to 918 TOP/s). Positively, v5p's 128×128 MXU avoids padding on `D_idx = 128` (1× vs 2× on v7x) and halves `QK Rope` padding (`D_r = 64 -> 128`, 2× vs 4× on v7x).

## 5. Layer Taxonomy & Shared-Op Parity with `roofline.py`

### 5.1 Layer Class Distribution

| Layer Class Key | Layer Count | Layer IDs | Attention / Indexer Role |
| :--- | ---: | :--- | :--- |
| `enc_swa` | 2 | [0, 1] | Causal Encoder local SWA (`W=128`, owns `wkv`; L1 runs Engram) |
| `enc_csa2_src` | 3 | [2, 8, 14] | Causal Encoder ratio-2 KV + Indexer source (`S/2` scan -> top-512; L14 runs Engram) |
| `enc_csa2_reuse` | 15 | [3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19] | Causal Encoder ratio-2 KV + Index reuse |
| `dec_csa2_src` | 1 | [20] | Decoder boundary KV (`S`) + L20 coarse-block candidate (2048×8) + fine Indexer source |
| `dec_csa2_reindex` | 4 | [24, 28, 32, 36] | Decoder KV reuse + fine Reindex over L20's <=16,384 candidates -> top-512 |
| `dec_csa2_reuse` | 15 | [21, 22, 23, 25, 26, 27, 29, 30, 31, 33, 34, 35, 37, 38, 39] | Decoder KV + Index reuse (L37–39 supply hidden states to DSpark) |
| `dspark_nextn` | 3 | [40, 41, 42] | DSpark speculative draft layers (`W=128`, 128 FP4 experts top-3, Markov rank 256) |

### 5.2 Exact Cross-Check Against Bundled `roofline.py` (`v5p_dsv41_moe_ref_v2.json`)

Running `roofline.py --selftest` passed all **50/50** unit tests. Running `roofline.py` on `v5p_dsv41_moe_ref_v2.json` (`v5p-16` `2x2x4`, `DP=16/EP=16`, `d2d=false`, `40L`) verifies exact agreement on all shared MoE and `collective.py` operators:

| Shared Operator (40L Total, `DP16/EP16`, 32K) | Phase | `roofline.py` (ms) | DeepSeek-V4.1 Model (ms) | Delta & Explanation |
| :--- | :--- | ---: | ---: | :--- |
| `MoE: FFi + FFg` (FP4 routed) | Prefill 32K | 808.464 | 808.46 | ~0.00 ms (exact MXU match) |
| `MoE: FFo` (FP4 routed) | Prefill 32K | 404.232 | 404.23 | ~0.00 ms (exact MXU match) |
| `EP: Dispatch (all-gather, bf16)` | Prefill 32K | 674.289 | 674.29 | 0.00 ms (identical `collective.py` call) |
| `EP: Collect (reduce-scatter, bf16)` | Prefill 32K | 674.289 | 674.29 | 0.00 ms (identical `collective.py` call) |
| `MoE: FFi + FFg` (FP4 static full read) | Decode `b=256` | 4.116 | 4.124 | +0.008 ms (+0.20% `32x32` `ue8m0` scale bytes) |
| `MoE: FFo` (FP4 static full read) | Decode `b=256` | 2.068 | 2.072 | +0.004 ms (+0.20% `32x32` `ue8m0` scale bytes) |
| `EP: Dispatch` + `Collect` + `Router AG` | Decode `b=256` | 1.305 | 1.305 | 0.000 ms (exact `collective.py` match) |

## 6. Hand Recomputes & Sensitivity Analysis

### 6.1 Independent Python Hand Recomputes (5/5 Passed)

| Check | Formula | Hand Value | Model Value | Status |
| :--- | :--- | :--- | :--- | :---: |
| Decode 40L Routed MoE FP4 Weight Read (16-chip EP16, full read) | `40 * (384/16) * 3 * 5120 * 2304 * (0.5 + 1/1024) / 2765 GB/s` | 15.851 GiB -> 6.156 ms | 15.851 GiB -> 6.156 ms | PASS |
| Prefill MoE Routed FFi+FFg Compute (DP16/EP16, 2048 chunk, 20L x 32 chunks) | `2 * (2048*6) * 5120 * 2304 * 2 / 459e12 * 20 * 32` | 579.82 GFLOP/layer-pass -> 808.46 ms | 579.82 GFLOP/layer-pass -> 808.46 ms | PASS |
| MXU Padding: CSA2 QK Rope (Dr=64 -> 128 on v5p 128x128 MXU) | `2 * (2048*64) * pad128(64) * 640` | 21.47 GFLOP charged (10.74 useful, 2.0x pad) | 21.47 GFLOP charged (10.74 useful, 2.0x pad) | PASS |
| ICI Collective: 2x2x4 Non-Wraparound Mesh Reduce-Scatter (335.5 MB) | `collective.reduce_scatter(v5p 2x2x4 line mesh, 100 GB/s one-way, 1 us/hop)` | 1.054 ms (concurrent(k=3), bw=1.049, lat=0.005) | 1.054 ms (bw=1.049, lat=0.005) | PASS |
| Throughput & FP4 MoE Critical Batch Size (B_crit) | `slice_tok_s = B_slice / (step_ms * 1e-3); B_crit_ep = (459T/2765G)*(0.5/2)*(384/6)` | 23635.9 tok/s (B_crit_ep=2656 tok) | 23636.2 tok/s (step=10.831 ms) | PASS |

### 6.2 Hardware & Execution-Path Sensitivity Sweep (`v5p-16`, 32K Context, FP8 KV)

| Sensitivity Scenario | `DP16` Decode `b=64` `k=1` | `DP16` Decode `b=256` `k=5` | `TP16` Decode `b=1` `k=1` | `TP16` Prefill 32K (20L) | `DP16` Prefill 32K (20L) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline (2765 GB/s HBM, 100 GB/s ICI, 0 us launch, BF16/FP8 459T) | 7.84 ms | 16.95 ms | 1.48 ms | 340.3 ms | 2156.8 ms |
| tpu_info.py HBM BW (2460 GB/s, -11.0%) | 8.71 ms | 18.43 ms | 1.56 ms | 361.6 ms | 2180.1 ms |
| Scaling Book ICI BW (90 GB/s one-way, -10.0%) | 7.86 ms | 17.37 ms | 1.48 ms | 349.7 ms | 2237.0 ms |
| Measured Collective Launch Overhead (13.5 us/call) | 9.46 ms | 18.69 ms | 3.65 ms | 358.7 ms | 2170.6 ms |
| EP Variant A (All-to-All sequential vs Replicated AG+RS) | 7.84 ms | 20.80 ms | 1.48 ms | 340.3 ms | 2981.2 ms |
| EP FP8 Dispatch Leg (AG in FP8 vs BF16) | 7.80 ms | 16.07 ms | 1.48 ms | 340.3 ms | 1989.0 ms |
| INT8 W8A8 Requantized MXU (918 TOP/s, 2x BF16) | 7.83 ms | 16.73 ms | 1.48 ms | 315.6 ms | 1609.1 ms |
| TP+SP Sequence Parallelism (shards 4x mHC residual on TP16) | 7.84 ms | 16.95 ms | 1.47 ms | 226.2 ms | 2156.8 ms |
| Engram PCIe Exposed (un-overlapped 16 GB/s/chip) | 7.84 ms | 16.99 ms | 1.48 ms | 357.0 ms | 2173.5 ms |

Key takeaways from sensitivities:
- **Measured collective launch overhead (`13.5 µs`/call):** Adds **+2.17 ms** to `TP16` `b=1` (`1.48 -> 3.65 ms`, erasing most of `TP16`'s low-batch edge under sparse reads) and **+1.62 ms** to `DP16` `b=64` (`7.84 -> 9.46 ms`).
- **EP Variant B (Replicated AG+RS) beats Variant A (All-to-All sequential) by 1.38× on prefill and 1.23× on `b=256, k=5` decode:** On a `2x2x4` non-wraparound mesh, bisection-bound All-to-All with $K=6$ expanded tokens is slower than unexpanded AG+RS.
- **INT8 W8A8 requantization (918 TOP/s):** Cuts `DP16` 32K prefill by **1.34×** (`2,156.8 -> 1,609.1 ms`) while having negligible effect on HBM-bound decode at `b <= 256`.
- **Sequence Parallelism (`TP+SP`):** Cuts `TP16` 32K prefill by **1.50×** (`340.3 -> 226.2 ms`) by sharding `mHC`'s 4× residual stream across all 16 chips.

## 7. Caveats & Unmodelled Terms

- **Upper-bound Speed-of-Light ceiling:** Assumes `kernel_efficiency = 1.0`, perfectly overlapped compute and HBM within each op, and zero host/scheduler/compilation overhead. Collectives are charged fully exposed (serial on top of `max(HBM, compute)`), whereas async SparseCore dispatch can hide part of EP collectives in practice.
- **FP4 / FP8 `32×32` `ue8m0` VPU microscaling dequantization (HIGH RISK on v5p):** Cloud TPU v5p has no native FP4 MXU path and no 2× FP8 MXU path (`jax/_src/tpu_info.py` omits `F8E4M3FN` from native v5p matmul dtypes). Dequantizing FP4 + `32×32` `ue8m0` block scales executes on v5p's **14 TFLOP/s FP32-only VPU** (32.8:1 MXU:VPU ratio). Per `precision_ladder.md`, fine-grained block-32 VPU scaling measured **+24.3% overhead** on TPU v7 (reduced to **+8.1%** via load-time requantization to per-channel or `MOE_REQUANTIZE_BLOCK_SIZE=512`). Expect achieved v5p throughput on un-requantized `32×32` FP4/FP8 to sit well below the ideal SoL floor unless weights are load-time requantized to coarser K-blocks (`512` / per-channel) or INT8 W8A8.
- **XLA layout/relayout copies & 8-bit conversion passes:** Not modelled here (~7% of prefill in profiled TPU workloads, and historically larger on un-fused 8-bit XLA paths on pre-v7x chips per `quantization.md`).
- **MoE routing imbalance & low-batch stragglers:** Uniform expert routing is assumed across chips. At `b = 1` (`K = 6` experts across `EP = 8` or `16` chips), multinomial max-bin skew puts an expected `~1.95` experts on the slowest chip for `EP=8` (`~1.54` for `EP=16`) vs `1.0` uniform floor (+0.14–0.24 ms), and skewed real-world routing at higher batches adds straggler wait across EP barriers.
- **Components absent from bundled `roofline.py`:** `roofline.py` natively models MLA+DSA+MoE only and has no built-in ops for CSA2 (20L causal encoder + 20L decoder cross-layer KV sharing + grouped `wo_a/wo_b` + L20 hierarchical candidate indexer), `mHC` (`hc_mult=4` Sinkhorn-20), CPU-offloaded Engram, DSpark 3L block-5 verify/draft, or the 32L vision tower. All of these are explicitly modelled in `deepseek_v41_v5p_roofline_model_v2.py` (with vision excluded from text forward compute while its 0.41B weights are included in HBM residency) and recorded in the result's `unmodelled` field relative to `roofline.py`.
