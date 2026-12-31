# DeepSeek-V4.1-Flash-1214 Analytic TPU v7x-8 (Ironwood) Roofline Speed-of-Light (SoL) Report

**Provenance:** `modeled` (analytic Speed-of-Light floor; zero accelerator execution; `kernel_efficiency = 1.0`, fully exposed collectives).

**Headline Summary:** On an 8-chip Cloud TPU `tpu7x-8` (`2x2x2` = 8 physical chips / **16 logical chiplet devices**, 96 GiB HBM and 3,690 GB/s HBM BW per device, 1,153.5 TFLOP/s BF16 and **2,307 TFLOP/s native FP8 MXU per device**, 600 GB/s one-way intra-chip D2D, 1,200 GB/s bidi ICI/chip over 6 copper links without OCS wraparound), serving `DeepSeek-V4.1-Flash-1214` (552.15B backbone + 14.26B DSpark 3L in FP8 + FP4 routed experts, 196.61B CPU-offloaded Engram) under **`DP=16/EP=16`** (24 local FP4 experts/device) requires **26.20 GiB/device** (**52.40 GiB/physical chip**), leaving **929.9 GiB** effective slice KV pool at 92% util (**899.2 GiB** at 90% util — admitting **4,319** concurrent 128K FP8-KV sequences). Using **half the physical chips and half the hosts** of `v5p-16` (`2x2x4`, 16 chips), `tpu7x-8` delivers **1.31×–1.37× faster slice decode (`2.62×–2.75×` per physical chip)** and **2.04× faster slice prefill (`4.08×` per physical chip)**:
- **Decode (`DP=16/EP=16`, FP8 KV):** Strictly **HBM-bound** across all requested batches `b = 1..512` because native FP8 W4A8 MXU raises the FP4 routed MoE critical batch size to **`T_ep_crit = 10,003` tokens (`625.2` tok/device)** — `3.77×` higher than v5p's `2,656`. At `ISL=1024/OSL=960` (`kv_mid = 1504`), `k=1` achieves **2.99 ms** (`b=1`) to **8.18 ms** / **31,283 tok/s** (`b=256`) and **9.18 ms** / **55,769 tok/s** (`b=512`); DSpark `k=5` (`tau = 3.5`) reaches **12.73 ms** step (**3.64 ms** eff. TPOT / **70,380 tok/s** slice, **8,797 tok/s/chip**) at `b=256` and **17.44 ms** step (**4.98 ms** eff. TPOT / **102,780 tok/s** slice, **12,848 tok/s/chip**) at `b=512`.
- **Long-Context Prefill (`DP=16/EP=16`, `mnbt = 2048`):** Native 5.03× FP8 MXU acceleration flips prefill from MXU-bound on `v5p-16` (57.4% MXU / 33.7% ICI) to **strongly collective-bound on `tpu7x-8` (`58.3%–59.3%` ICI/D2D, `26.1%–27.3%` MXU, `13.5%–13.8%` HBM)**. At `mnbt = 2048`, 20L CED Causal Encoder TTFT is **1,057.6 ms** at 32K (**495,736 tok/s** slice / **61,967 tok/s/chip**), **2,126.4 ms** at 64K, and **4,304.1 ms** at 128K (**487,242 tok/s** slice); 40L full-stack prefill is **2,125.0 ms** (32K), **4,269.6 ms** (64K), and **8,602.1 ms** (128K). `mnbt = 512` drops below `T_ep_crit` (`8,192 < 10,003`) and slows prefill by +6.5%; `mnbt = 4096` gains only +0.2% while doubling indexer score spill (`504 MiB` at 128K). Moving these floors requires **SparseCore async EP collective overlap** (`USE_MOE_FUSED_EP_KERNEL=1`, `MOE_FUSED_EP_ENABLE_W4A8=1` — worth up to **1.42×** at 50% overlap and **2.46×** at 100% overlap on 32K–128K prefill) and **load-time coarse/per-channel requantization** to avoid TPU v7's measured +24.3% block-32 VPU dequant overhead.

## Reproduce

```bash
# 1. Verify bundled roofline.py arithmetic (50/50 unit tests)
python3 <tpu-agent-suite-cache> --selftest

# 2. Run bundled roofline.py, roofline_data.py, and serving.py shared-op reference cross-check
OUT=<xprof-tool-artifact>
SCRIPTS=<tpu-agent-suite-cache>
python3 "$SCRIPTS/roofline.py" "$OUT/v7x_dsv41_moe_ref_v2.json" --layer-csv "$OUT/v7x_dsv41_moe_ref_v2.layers.csv" > "$OUT/v7x_dsv41_moe_ref_v2.raw.txt"
python3 "$SCRIPTS/roofline_data.py" --run "$OUT/v7x_dsv41_moe_ref_v2.json" "$OUT/v7x_dsv41_moe_ref_v2.layers.csv" -o "$OUT/roofline_data.json"
python3 "$SCRIPTS/serving.py" "$OUT/v7x_dsv41_moe_ref_v2.json" --concurrency 256 --both > "$OUT/v7x_dsv41_serving_v2.txt"

# 3. Run full DeepSeek-V4.1-Flash-1214 TPU v7x-8 analytic roofline model (with 6 asserted hand recomputes)
python3 "$OUT/deepseek_v41_v7x8_roofline_model.py" \
  --config docs/deepseek-v4.1-flash-1214-config.json \
  --v5p-json results/v5p-16/tpu-agent-suite/roofline/deepseek_v41_flash_v5p_roofline.json \
  --json-out "$OUT/deepseek_v41_flash_v7x8_roofline.json"
```

## 1. Inputs & Provenance

Reference `roofline.py` numerics notice (verbatim):
```text
! numerics defaulted to bf16 at: dcp_lse, dcp_combine
```
*(Neither site fires because `dcp = 1`.)*

### 1.1 Model Configuration (`deepseek-v4.1-flash-1214-config.json`)

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Model / Architecture | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`DeepseekV41ForCausalLM`) | Exact `config.json`; `arch-spec-deepseek-v4-1-flash-1214.md`; [HF Card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (retrieved 2026-12-08) |
| Backbone Parameters | **552.15B** (40L routed MoE 543.58B + shared 1.42B + attn 5.19B + embed/LM 1.32B + vision 0.411B) | Derived from `config.json` (HF card: 552B) |
| Auxiliary Modules | DSpark 3L: **14.26B** (128 FP4 experts/L, top-3, Markov rank 256); Engram CPU tables: **196.61B** (2 layers) | `config.json` (HF card: 196B Engram) |
| Active Parameters / Token | **7.63B** prefill (20L Causal Encoder) / **15.92B** decode (40L full stack) | Derived from `config.json` (HF card: 8B prefill / 16B decode) |
| Layer Stack (`compress_ratios`) | 40 main layers (L0–1 `cr=0` SWA; L2–19 `cr=2` Causal Encoder; L20–39 `cr=1` Decoder) + 3 DSpark layers (`cr=0`) | `config.json` (43 entries) |
| CSA2 Attention | $H_q=64, H_{kv}=1, D_h=512, D_{\text{rope}}=64, D_{c,q}=1280, G_o=8 \times D_o=1024$ (8192 bottleneck), $W=128$ | `config.json` |
| KV & Hierarchical Indexer | `kv_source_layer_ids=[2, 8, 14, 20]`; `index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36]`; $H_{\text{idx}}=32, D_{\text{idx}}=128, K_{\text{idx}}=512$; L20 coarse $S/8 \to 2048 \times 8 = 16,384$ candidates | `config.json` |
| MoE | $E=384$ routed experts ($K=6$) + 1 shared expert, $F_{\text{expert}}=F_{\text{shared}}=2304$ (fused SwiGLU epilogue) | `config.json` |
| mHC / Engram / DSpark | `hc_mult=4` (Sinkhorn 20 iters); Engram at L1, L14 ($8 \times 256 = 2048$ dim, CPU-offloaded); DSpark `block_size=5` targeting L37–39 | `config.json` |
| Numerics (TPU v7x W4A8/W8A8) | FP8 weights (`32×32` `ue8m0` = `1.0010 B/param`), **FP4 routed experts** (`0.5010 B/param`), dynamic **FP8 activations** (`act_in=fp8`, `act_out=bf16`), **FP8 main KV cache** (`indexer_cache=fp8`), BF16 Attn QK/AV, BF16 Embed/LM Head/Router/Index Head Weights (`w16a16`), FP8 EP Dispatch + BF16 EP Collect + FP32 Router AG | `config.json` + prompt + [vllm-torchtpu quantization](https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/user_guide/quantization.md) (retrieved 2026-12-26) |

### 1.2 Cloud TPU v7x Hardware Specifications (`tpu7x-8`, `2x2x2`)

| Hardware Field | Per Logical Chiplet Device | Per Physical Chip | Basis & Source (via `tpu-knowledge-base`) |
| :--- | :--- | :--- | :--- |
| Chip Organization (`d2d`) | 1 TensorCore, 2 SparseCores, dedicated 96 GiB HBM (`d2d = true`) | 2 TensorCores, 4 SparseCores, 2 chiplets (not MegaCore; 16 logical devices on `2x2x2`) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (retrieved 2026-12-30), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py) (retrieved 2026-12-25) |
| Peak MXU BF16 (`peak_bf16`) | **1,153.5 TFLOP/s** (derived `/ 2`) | **2,307 TFLOP/s** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (retrieved 2026-12-30) |
| Peak MXU FP8 (`peak_fp8`) | **2,307.0 TFLOP/s** (derived `/ 2`; native `F8E4M3FN` × `F8E4M3FN`) | **4,614 TFLOP/s** (FP4 peak not stated; W4A8 unpacks FP4→FP8 on MXU) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Ironwood Performance](https://docs.cloud.google.com/tpu/docs/ironwood-performance) (checked 2026-10-25), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py) |
| MXU Geometry (`mxu_min_dim`) | **256** (2 MXUs of `256×256` per TC; $D_r=64 \to 4\times$ pad, $D_{\text{idx}}=128 \to 2\times$, $H_{\text{idx}}=32 \to 8\times$) | 4 MXUs of `256×256` | [TPU System Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) (checked 2026-10-25), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py) |
| Peak VPU (`peak_vpu_bf16` / `fp32`) | **18.0 TFLOP/s** packed BF16 / **9.0 TFLOP/s** FP32 (est. ~2.2 GHz) | 36.0 TFLOP/s BF16 / 18.0 TFLOP/s FP32 | [Scaling Book — TPUs](https://jax-ml.github.io/scaling-book/tpus/) (retrieved 2026-12-25), `hw/v7x/overview.md` |
| HBM Capacity (`hbm_capacity`) | **96 GiB** physical (**1,536 GiB** slice total; slightly lower user-allocatable per `libtpu` reserve) | **192 GiB** physical | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [tpu_info device.py](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/blob/main/tpu_info/tpu_info/device.py) |
| HBM Bandwidth (`hbm_bw`) | **3,690 GB/s** (derived `/ 2`; `jax tpu_info.py`: 3,700 GB/s) | **7,380 GB/s** (~7.37 TB/s) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (retrieved 2026-12-30) |
| On-Chip VMEM / SparseCore | 64 MiB VMEM (65,472 KiB usable scoped E1001); 2 SparseCores × 16 subcores × 512 KiB = **8 MiB** SPMEM/SC | 128 MiB VMEM; 4 SparseCores | [Ironwood Performance](https://docs.cloud.google.com/tpu/docs/ironwood-performance), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py), [OpenXLA E1001](https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md) |
| Intra-Chip D2D (`d2d_bw`) | **600 GB/s** one-way (`6×` 1D ICI link) | Intra-package bridge between chiplets 0 & 1 | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), `hw/v7x/overview.md` |
| Inter-Chip ICI (`ici_bw`, `slice_dims`) | **100 GB/s** one-way/link shared across 2 chiplets (`ici_contention = 2.0` → 50 GB/s eff./dev/link); `2x2x2` is **3D copper mesh without OCS wraparound (`lanes = 1`)** | **1,200 GB/s** bidi over 6 links (200 GB/s bidi/link, 400 GB/s/axis; sensitivity: 90 GB/s one-way) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Scaling Book — TPUs](https://jax-ml.github.io/scaling-book/tpus/) |
| Host VM (`tpu7x-standard-4t`) | 2 hosts for `2x2x2`; **960 GB RAM/host** (**480 GB/NUMA**, **1,920 GB slice total**), 224 vCPUs/host, 100 Gbps DCN/chip | 4 chips/host; PCIe BW not stated on vendor page (16 GB/s/chip Scaling Book typical in sensitivity only) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Scaling Book — TPUs](https://jax-ml.github.io/scaling-book/tpus/) |
| Sharding & Workload | `TP=1, DP=16, EP=16, PP=1, PCP=1, DCP=1, SP=false` (24 local FP4 experts/device); Decode `b ∈ {1,16,64,256,512}` (`ISL=512/1024, OSL=256/960` + 1K/32K/128K), `k=1` & `k=5`; Prefill 32K/64K/128K (`20L` CED & `40L` full, `mnbt ∈ {512,2048,4096}`) | — | Request prompt |
| Modelling Constants (Assumed) | `hop_latency=1e-06`, `d2d_hop_latency=1e-06`, `ici_contention=2.0`, `memory_utilization=0.92` (`0.90` also shown for v5p parity), `resident_overhead_gb=4.0`, `kernel_efficiency=1.0`, `launch_overhead=0.0` (`13.5 µs` in sensitivity) | — | Package starting config `glm-5.2-fp8-8k1k-2x2x2.json` |

### 1.3 TPU v7x Arithmetic Intensity Ridge Points (vs TPU v5p)

| Precision / Op Class | TPU v7x (per logical device) | TPU v5p (per Megacore chip) | Ratio (`v7x / v5p`) | Implication for DeepSeek-V4.1-Flash |
| :--- | ---: | ---: | ---: | :--- |
| BF16 Dense Ridge (`B_crit`) | **312.6** FLOPs/B (312.6 tok) | 166.0 FLOPs/B (166.0 tok) | 1.88× | Higher HBM-bound ceiling on BF16 ops (LM Head, Attn Core) |
| FP8 W8A8 Dense Ridge (`B_crit`) | **625.2** FLOPs/B (**312.6** tok) | 166.0 FLOPs/B (83.0 tok) | 3.77× | Attention & shared MoE stay HBM-bound up to 313 tok/device |
| FP4 W4A8 MoE Ridge (`B_crit` / expert) | **156.3** tok/expert | 41.5 tok/expert | 3.77× | Native FP8 MXU doubles compute without doubling HBM bytes |
| **FP4 W4A8 MoE EP Group Ridge (`T_ep_crit`)** | **10,003 tokens** (**625.2** tok/device) | 2,656 tokens (166.0 tok/chip) | **3.77×** | All decode sweeps (`b=1..512`, even `k=5` at `T_ep=2,560`) stay HBM+ICI bound; **`mnbt=512` prefill (`T_ep=8,192`) drops below the MXU ridge!** |
| FP4 W4A16 Fallback Ridge (`T_ep_crit`) | **5,002 tokens** (312.6 tok/device) | 2,656 tokens | 1.88× | If FP4 experts unpack to BF16 instead of FP8 |
| FP8 MXU : FP32 VPU Ratio | **256.3 : 1** (`2,307T / 9T`) | 32.8 : 1 (`459T / 14T`) | **7.81×** | VPU sub-channel block-32 dequant is an acute bottleneck (measured +24.3% on v7 silicon) |

## 2. Per-Device HBM Footprint, KV Capacity Gate & Host RAM (Engram)

### 2.1 HBM Weight Residency (`DP=16/EP=16`, `32×32` `ue8m0` Scales)

| Weight Component | Per Logical Device (`96 GiB`) | Per Physical Chip (`192 GiB`) | Share of Weights | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Routed MoE 40L (`24` local FP4 experts/dev) | **15.85 GiB** | 31.70 GiB | 60.5% | `16.81 GiB/dev` under `1×32` MXFP4 scales (+0.96 GiB) |
| DSpark 3L Routed (`8` local FP4 experts/dev) | **0.40 GiB** | 0.80 GiB | 1.5% | `128 / 16 = 8` local experts/device |
| Attention Sharded (`wq_b`, `wo_a`, `wo_b`, FP8) | **4.57 GiB** | 9.14 GiB | 17.4% | Replicated per DP rank (`TP=1`) |
| Embed + LM Head (BF16, untied) | **2.47 GiB** | 4.94 GiB | 9.4% | Replicated per DP rank |
| Shared Expert 40L (FP8) | **1.32 GiB** | 2.64 GiB | 5.0% | Replicated per DP rank |
| DSpark 3L Non-Expert (Attn + Shared + Markov) | **0.55 GiB** | 1.10 GiB | 2.1% | Replicated per DP rank |
| Vision Tower (0.411B) + Engram Proj (2L) | **0.44 GiB** | 0.88 GiB | 1.7% | Vision HBM-resident, excluded from text compute |
| Indexer (8L) + Router (40L) + mHC (40L) | **0.34 GiB** | 0.68 GiB | 1.3% | Replicated per DP rank |
| Attention Replicated (`wq_a`, 6× `wkv`, FP8) | **0.26 GiB** | 0.52 GiB | 1.0% | Replicated per DP rank |
| **Total Resident Weights** | **26.20 GiB** (+1.20 if `1×32`) | **52.40 GiB** | **100.0%** | **27.3%** of 96 GiB physical HBM |
| Resident Overhead (compiled graphs + workspace) | **4.00 GiB** | 8.00 GiB | — | Assumed from starting config |
| **Available KV Pool (`92%` util / `90%` util)** | **58.12 GiB** / **56.20 GiB** | **116.24 GiB** / **112.40 GiB** | — | **Slice effective KV pool: `929.9 GiB` (`92%`) / `899.2 GiB` (`90%`)** (vs `883.5 GiB` on `v5p-16` at 90%) |

### 2.2 CSA2 KV Cache Occupancy & Maximum Concurrent Sequences (`DP=16/EP=16`)

| Context | KV Dtype | Single-`wkv` Per Seq | Separate-KV Bound | Max Seqs (`92%` util = 929.9 GiB) | Max Seqs (`90%` util = 899.2 GiB) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1K | `fp8` | 2.14 MiB | 8.78 MiB | **444,831** (108,437) | 430,136 (104,855) |
| 2K | `fp8` | 3.86 MiB | 12.25 MiB | **246,728** (77,732) | 238,577 (75,164) |
| 32K | `bf16` | 100.84 MiB | 206.62 MiB | **9,442** (4,608) | 9,130 (4,456) |
| 32K | `fp8` | 55.42 MiB | 116.31 MiB | **17,181** (8,186) | 16,613 (7,916) |
| 32K | `fp4` | 32.71 MiB | 71.16 MiB | **29,110** (13,382) | 28,148 (12,939) |
| 64K | `fp8` | 110.42 MiB | 227.31 MiB | **8,623** (4,189) | 8,338 (4,050) |
| 128K | `bf16` | 400.84 MiB | 794.62 MiB | **2,375** (1,198) | 2,297 (1,158) |
| 128K | `fp8` | 220.42 MiB | 449.31 MiB | **4,319** (2,119) | 4,177 (2,049) |
| 128K | `fp4` | 130.21 MiB | 276.66 MiB | **7,312** (3,441) | 7,071 (3,328) |

*Parentheses show the conservative separate-K/V upper bound (1,088 dims/entry + 6.5 eff. indexer caches + 40 SWA rings). Even at 128K context in FP8 KV, `DP=16/EP=16` admits **4,319 sequences** (2,119 conservative) — over 4×–8× headroom above `b = 512`, so KV capacity never gates concurrency on `tpu7x-8`.*

### 2.3 CPU-Offloaded Engram Host RAM Sizing (`tpu7x-standard-4t` vs `ct5p-hightpu-4t`)

- **Engram table footprint:** `(384,006,168 + 384,016,682) × 256 = 196.61B` params $\implies$ **393.2 GB in BF16** or **196.6 GB in FP8/INT8**.
- **Major host-RAM advantage over `v5p-16`:** Each `tpu7x-standard-4t` VM provides **960 GB RAM** (**480 GB per NUMA node**; **1,920 GB across 2 hosts**), vs only 448 GB/host (224 GB/NUMA; 1,792 GB across 4 hosts) on `v5p-16`. Consequently, **full replicated BF16 Engram (393.2 GB) fits cleanly inside a single NUMA node (81.9% of 480 GB, 41.0% of 1 host)** on `tpu7x-8`, eliminating `v5p-16`'s 87.8%-RAM cross-NUMA pressure! In FP8/INT8 (196.6 GB) or sharded across the 2 hosts, Engram uses just **20.5%** of host RAM.
- **PCIe prefetching:** Transfer volume is `2 layers × 2,048 × 2 B = 8 KiB/token`. At `b = 512` decode (32 tok/dev), that is `256 KiB/device` (`0.03 ms` at 8 GB/s/device); at 128K prefill (`1 GiB/device`), even fully exposed PCIe adds only `134 ms` (+3.1%), and because token IDs are known before L0, host prefetch cleanly overlaps with L0 and L2–13.

## 3. Headline Speed-of-Light (SoL) Floors on `tpu7x-8` (`DP=16/EP=16`, FP8 Main KV)

### 3.1 Decode SoL Across Requested `(ISL, OSL)` Workloads (`b = 1, 16, 64, 256, 512`, `k = 1` and DSpark `k = 5`)

Decode latency is evaluated at steady-state midpoint `kv_len = ISL + OSL/2` (with end-of-generation `ISL + OSL` differing by `< 0.01 ms` due to CSA2's $\le 640$-token attention cap). E2E latency uses `TTFT_20L + (OSL - 1) * TPOT` (`TTFT_20L = 19.03 ms` @ `ISL=512`, `34.62 ms` @ `ISL=1024`; `TTFT_40L = 34.25 ms` @ `ISL=512`, `65.51 ms` @ `ISL=1024`), and slice QPS follows `b / E2E`.

#### Workload A: `ISL = 512, OSL = 256` (`kv_mid = 640`; `TTFT_20L = 19.03 ms`)

| Slice `b` (`b`/dev) | `k=1` Step / TPOT | `k=1` Static Floor | `k=1` Slice tok/s (per chip) | `k=1` E2E (20L) | `k=1` QPS | `k=5` Step (40L+3L) | `k=5` Eff. TPOT (`tau=3.5` / `5.0`) | `k=5` Slice tok/s (`tau=3.5`, /chip) | `k=5` E2E (`tau=3.5`) | `k=5` QPS | Bound (`k=1` / `k=5`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 (0.06) | **2.99 ms** | 7.41 ms | 335 (42) | 0.781 s | 1.28 | 3.95 ms | **1.13** / 0.79 ms | 886 (111) | 0.307 s | 3.26 | HBM / HBM |
| 16 (1.0) | **3.82 ms** | 7.41 ms | 4,190 (524) | 0.993 s | 16.12 | 6.98 ms | **1.99** / 1.40 ms | 8,024 (1,003) | 0.527 s | 30.33 | HBM / HBM |
| 64 (4.0) | **5.89 ms** | 7.58 ms | 10,874 (1,359) | 1.520 s | 42.11 | 9.15 ms | **2.62** / 1.83 ms | 24,472 (3,059) | 0.686 s | 93.31 | HBM / HBM |
| 256 (16.0) | **8.18 ms** | 8.26 ms | **31,295** (3,912) | 2.105 s | 121.62 | 12.66 ms | **3.62** / 2.53 ms | **70,789** (8,849) | 0.941 s | 272.02 | HBM / HBM |
| 512 (32.0) | **9.17 ms** | 9.18 ms | **55,808** (6,976) | 2.358 s | 217.10 | 17.29 ms | **4.94** / 3.46 ms | **103,657** (12,957) | 1.278 s | 400.48 | HBM / HBM |

#### Workload B: `ISL = 1024, OSL = 256` (`kv_mid = 1152`; `TTFT_20L = 34.62 ms`)

| Slice `b` (`b`/dev) | `k=1` Step / TPOT | `k=1` Static Floor | `k=1` Slice tok/s (per chip) | `k=1` E2E (20L) | `k=1` QPS | `k=5` Step (40L+3L) | `k=5` Eff. TPOT (`tau=3.5` / `5.0`) | `k=5` Slice tok/s (`tau=3.5`, /chip) | `k=5` E2E (`tau=3.5`) | `k=5` QPS | Bound (`k=1` / `k=5`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 (0.06) | **2.99 ms** | 7.41 ms | 335 (42) | 0.797 s | 1.25 | 3.95 ms | **1.13** / 0.79 ms | 886 (111) | 0.323 s | 3.10 | HBM / HBM |
| 16 (1.0) | **3.82 ms** | 7.41 ms | 4,190 (524) | 1.008 s | 15.87 | 6.98 ms | **2.00** / 1.40 ms | 8,021 (1,003) | 0.543 s | 29.45 | HBM / HBM |
| 64 (4.0) | **5.89 ms** | 7.58 ms | 10,873 (1,359) | 1.536 s | 41.68 | 9.16 ms | **2.62** / 1.83 ms | 24,443 (3,055) | 0.702 s | 91.14 | HBM / HBM |
| 256 (16.0) | **8.18 ms** | 8.27 ms | **31,288** (3,911) | 2.121 s | 120.70 | 12.70 ms | **3.63** / 2.54 ms | **70,552** (8,819) | 0.960 s | 266.66 | HBM / HBM |
| 512 (32.0) | **9.18 ms** | 9.18 ms | **55,785** (6,973) | 2.375 s | 215.58 | 17.37 ms | **4.96** / 3.48 ms | **103,148** (12,894) | 1.300 s | 393.71 | HBM / HBM |

#### Workload C: `ISL = 512, OSL = 960` (`kv_mid = 992`; `TTFT_20L = 19.03 ms`)

| Slice `b` (`b`/dev) | `k=1` Step / TPOT | `k=1` Static Floor | `k=1` Slice tok/s (per chip) | `k=1` E2E (20L) | `k=1` QPS | `k=5` Step (40L+3L) | `k=5` Eff. TPOT (`tau=3.5` / `5.0`) | `k=5` Slice tok/s (`tau=3.5`, /chip) | `k=5` E2E (`tau=3.5`) | `k=5` QPS | Bound (`k=1` / `k=5`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 (0.06) | **2.99 ms** | 7.41 ms | 335 (42) | 2.885 s | 0.35 | 3.95 ms | **1.13** / 0.79 ms | 886 (111) | 1.102 s | 0.91 | HBM / HBM |
| 16 (1.0) | **3.82 ms** | 7.41 ms | 4,190 (524) | 3.681 s | 4.35 | 6.98 ms | **2.00** / 1.40 ms | 8,022 (1,003) | 1.932 s | 8.28 | HBM / HBM |
| 64 (4.0) | **5.89 ms** | 7.58 ms | 10,873 (1,359) | 5.664 s | 11.30 | 9.16 ms | **2.62** / 1.83 ms | 24,453 (3,057) | 2.529 s | 25.31 | HBM / HBM |
| 256 (16.0) | **8.18 ms** | 8.27 ms | **31,290** (3,911) | 7.865 s | 32.55 | 12.69 ms | **3.63** / 2.54 ms | **70,630** (8,829) | 3.495 s | 73.24 | HBM / HBM |
| 512 (32.0) | **9.18 ms** | 9.18 ms | **55,792** (6,974) | 8.820 s | 58.05 | 17.35 ms | **4.96** / 3.47 ms | **103,316** (12,915) | 4.772 s | 107.30 | HBM / HBM |

#### Workload D: `ISL = 1024, OSL = 960` (`kv_mid = 1504`; `TTFT_20L = 34.62 ms`)

| Slice `b` (`b`/dev) | `k=1` Step / TPOT | `k=1` Static Floor | `k=1` Slice tok/s (per chip) | `k=1` E2E (20L) | `k=1` QPS | `k=5` Step (40L+3L) | `k=5` Eff. TPOT (`tau=3.5` / `5.0`) | `k=5` Slice tok/s (`tau=3.5`, /chip) | `k=5` E2E (`tau=3.5`) | `k=5` QPS | Bound (`k=1` / `k=5`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 (0.06) | **2.99 ms** | 7.41 ms | 335 (42) | 2.901 s | 0.34 | 3.95 ms | **1.13** / 0.79 ms | 885 (111) | 1.118 s | 0.89 | HBM / HBM |
| 16 (1.0) | **3.82 ms** | 7.41 ms | 4,190 (524) | 3.697 s | 4.33 | 6.98 ms | **2.00** / 1.40 ms | 8,019 (1,002) | 1.948 s | 8.21 | HBM / HBM |
| 64 (4.0) | **5.89 ms** | 7.58 ms | 10,872 (1,359) | 5.680 s | 11.27 | 9.17 ms | **2.62** / 1.83 ms | 24,423 (3,053) | 2.548 s | 25.12 | HBM / HBM |
| 256 (16.0) | **8.18 ms** | 8.27 ms | **31,283** (3,910) | 7.882 s | 32.48 | 12.73 ms | **3.64** / 2.55 ms | **70,380** (8,797) | 3.523 s | 72.68 | HBM / HBM |
| 512 (32.0) | **9.18 ms** | 9.18 ms | **55,769** (6,971) | 8.839 s | 57.92 | 17.44 ms | **4.98** / 3.49 ms | **102,780** (12,848) | 4.812 s | 106.39 | HBM / HBM |

#### Long-Context Decode Stability (`1K` vs `32K` vs `128K` Context, FP8 KV)

| Context | `b = 64` `k=1` / `k=5` (`tau=3.5`) | `b = 256` `k=1` / `k=5` (`tau=3.5`) | `b = 512` `k=1` / `k=5` (`tau=3.5`) | `b = 512` `k=5` Slice tok/s (`tau=3.5`) |
| ---: | :--- | :--- | :--- | ---: |
| 1K | 5.89 ms / 2.62 ms (9.16 ms step) | 8.18 ms / 3.63 ms (12.69 ms step) | 9.18 ms / 4.96 ms (17.35 ms step) | 103,282 tok/s |
| 32K | 5.90 ms / 2.64 ms (9.23 ms step) | 8.25 ms / 3.70 ms (12.95 ms step) | 9.32 ms / 5.11 ms (17.87 ms step) | 100,263 tok/s |
| 128K | 5.93 ms / 2.64 ms (9.25 ms step) | 8.34 ms / 3.73 ms (13.06 ms step) | 9.50 ms / 5.17 ms (18.09 ms step) | 99,086 tok/s |

*Because CSA2 caps core attention at $\le 640$ keys and L20 caps decoder reindexing at $\le 16,384$ keys, decode step time degrades by only **+3.5%–4.2%** from 1K to 128K even at `b = 512`.*

### 3.2 High-Concurrency DP Saturation & DSpark Crossover (`ctx = 32K`, FP8 KV)

| `b`/dev | Slice `B` | `k=1` Step | `k=1` Slice tok/s (per chip) | `k=1` Bound Split | `k=5` Step | `k=5` Eff. TPOT (`tau=3.5`) | `k=5` Slice tok/s (`tau=3.5`) | `k=5` Bound Split |
| ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| 32 | 512 | 9.32 ms | **54,925** (6,866) | HBM 80.9%, ICI 18.2%, MXU 0.7% | 17.87 ms | 5.11 ms | **100,263** | HBM 57.4%, ICI 39.4%, MXU 2.7% |
| 64 | 1,024 | 11.29 ms | **90,667** (11,333) | HBM 72.7%, ICI 25.8%, MXU 1.2% | 27.74 ms | 7.93 ms | **129,186** | ICI 48.9%, HBM 47.1%, MXU 3.5% |
| 128 | 2,048 | 15.24 ms | **134,421** (16,803) | HBM 62.6%, ICI 35.1%, MXU 1.8% | 48.89 ms | 13.97 ms | **146,627** | ICI 54.4%, HBM 29.4%, MXU 15.5% |
| 256 | 4,096 | 23.12 ms | **177,170** (22,146) | HBM 52.8%, ICI 44.2%, MXU 2.4% | 95.51 ms | 27.29 ms | **150,105** | ICI 55.1%, MXU 25.8%, HBM 18.4% |
| 512 | 8,192 | 39.43 ms | **207,779** (25,972) | ICI 50.6%, HBM 40.7%, MXU 8.0% | 190.41 ms | 54.40 ms | **150,584** | ICI 55.0%, MXU 26.1%, HBM 18.2% |
| 1,024 | 16,384 | 74.84 ms | **218,911** (27,364) | ICI 52.7%, HBM 24.2%, MXU 22.4% | 380.25 ms | 108.64 ms | **150,807** | ICI 55.0%, MXU 26.1%, HBM 18.2% |

*Unlike `v5p-16` (where `k=5` saturated MXU at `B ≈ 1,024`), TPU v7x-8's 5.03× FP8 MXU keeps DSpark `k=5` (`tau=3.5`) ahead of `k=1` all the way past `B = 2,048` (**146.6K vs 134.4K tok/s**), crossing over around **`B ≈ 2,500–3,000`**, where **exposed ICI collectives (55%)** — not MXU — cap `k=5` at ~151K tok/s while `k=1` climbs to **218.9K tok/s** (27,364 tok/s/chip).*

### 3.3 Long-Context Prefill SoL (`32K`, `64K`, `128K` × `mnbt = 512, 2048, 4096`, `20L` CED & `40L` Full)

| Mode | Prompt | `mnbt` (Chunks) | **TTFT (ms)** | **Slice tok/s** (per physical chip) | Bound Split (ICI / MXU / HBM / VPU) | Indexer Time (% TTFT) | Peak Idx Score Matrix |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| **20L CED** | 32K | 512 (64) | 1,125.9 ms | 465,668 (58,208) | **ICI 56.8%**, HBM 32.9%, MXU 9.6%, VPU 0.7% | 7.53 ms (0.7%) | 15.9 MiB |
| **20L CED** | 32K | **2048 (16)** | **1,057.6 ms** | **495,736** (**61,967**) | **ICI 59.3%**, MXU 26.1%, HBM 13.8%, VPU 0.8% | 7.53 ms (0.7%) | 62.0 MiB |
| **20L CED** | 32K | 4096 (8) | 1,055.4 ms | 496,767 (62,096) | **ICI 59.3%**, MXU 26.3%, HBM 13.6%, VPU 0.8% | 7.52 ms (0.7%) | 120.0 MiB |
| **20L CED** | 64K | 512 (128) | 2,264.1 ms | 463,129 (57,891) | **ICI 56.4%**, HBM 32.8%, MXU 10.0%, VPU 0.7% | 28.36 ms (1.3%) | 31.9 MiB |
| **20L CED** | 64K | **2048 (32)** | **2,126.4 ms** | **493,113** (**61,639**) | **ICI 59.0%**, MXU 26.5%, HBM 13.7%, VPU 0.8% | 28.24 ms (1.3%) | 126.0 MiB |
| **20L CED** | 64K | 4096 (16) | 2,122.0 ms | 494,150 (61,769) | **ICI 59.0%**, MXU 26.7%, HBM 13.5%, VPU 0.8% | 28.23 ms (1.3%) | 248.0 MiB |
| **20L CED** | 128K | 512 (256) | 4,590.3 ms | 456,868 (57,109) | **ICI 55.7%**, HBM 33.6%, MXU 10.0%, VPU 0.7% | 109.56 ms (2.4%) | 63.9 MiB |
| **20L CED** | 128K | **2048 (64)** | **4,304.1 ms** | **487,242** (**60,905**) | **ICI 58.3%**, MXU 27.2%, HBM 13.7%, VPU 0.8% | 109.21 ms (2.5%) | 254.0 MiB |
| **20L CED** | 128K | 4096 (32) | 4,294.9 ms | 488,288 (61,036) | **ICI 58.3%**, MXU 27.5%, HBM 13.5%, VPU 0.8% | 109.19 ms (2.5%) | 504.0 MiB |
| **40L Full** | 32K | 512 (64) | 2,261.3 ms | 231,854 (28,982) | **ICI 56.5%**, HBM 32.6%, MXU 10.1%, VPU 0.8% | 26.22 ms (1.2%) | 16.0 MiB |
| **40L Full** | 32K | **2048 (16)** | **2,125.0 ms** | **246,723** (**30,840**) | **ICI 59.0%**, MXU 26.6%, HBM 13.6%, VPU 0.8% | 26.16 ms (1.2%) | 64.0 MiB |
| **40L Full** | 32K | 4096 (8) | 2,120.7 ms | 247,228 (30,904) | **ICI 59.0%**, MXU 26.9%, HBM 13.3%, VPU 0.8% | 26.16 ms (1.2%) | 128.0 MiB |
| **40L Full** | 64K | 512 (128) | 4,543.8 ms | 230,769 (28,846) | **ICI 56.2%**, HBM 32.5%, MXU 10.5%, VPU 0.8% | 72.37 ms (1.6%) | 31.9 MiB |
| **40L Full** | 64K | **2048 (32)** | **4,269.6 ms** | **245,591** (**30,699**) | **ICI 58.8%**, MXU 26.9%, HBM 13.5%, VPU 0.8% | 72.12 ms (1.7%) | 126.0 MiB |
| **40L Full** | 64K | 4096 (16) | 4,260.8 ms | 246,097 (30,762) | **ICI 58.7%**, MXU 27.1%, HBM 13.3%, VPU 0.8% | 72.10 ms (1.7%) | 248.0 MiB |
| **40L Full** | 128K | 512 (256) | 9,172.7 ms | 228,629 (28,579) | **ICI 55.7%**, HBM 33.5%, MXU 10.1%, VPU 0.7% | 207.76 ms (2.3%) | 63.9 MiB |
| **40L Full** | 128K | **2048 (64)** | **8,602.1 ms** | **243,796** (**30,475**) | **ICI 58.3%**, MXU 27.3%, HBM 13.5%, VPU 0.8% | 206.89 ms (2.4%) | 254.0 MiB |
| **40L Full** | 128K | 4096 (32) | 8,584.2 ms | 244,303 (30,538) | **ICI 58.3%**, MXU 27.6%, HBM 13.3%, VPU 0.8% | 206.84 ms (2.4%) | 504.0 MiB |

Key chunk-size (`mnbt`) takeaways:
1. **`mnbt = 512` incurs a +6.5%–6.6% TTFT penalty:** At `mnbt = 512`, `T_ep = 512 × 16 = 8,192 < T_ep_crit (10,003)`, forcing FP4 routed MoE GEMMs below the W4A8 ridge point (HBM jumps from `13.8%` to `32.9%–33.6%`) while quadrupling per-chunk weight reads.
2. **`mnbt = 2048` is the optimal sweet spot:** Jumping from `2048` to `4096` recovers only `0.21%` TTFT (because exposed ICI bandwidth scales linearly with tokens) while doubling peak indexer score-matrix spill from `254 MiB` to `504 MiB` at 128K (far above `8 MiB` SparseCore VMEM).
3. **Near-linear 32K → 128K scaling (-1.7% throughput drop):** Throughput holds at `495.7K → 487.2K tok/s` (20L CED) across a 4× context expansion because CSA2 caps core attention at 640 keys and L20's hierarchical candidate indexer caps L24/28/32/36 at 16,384 keys; only the 3 encoder ratio-2 indexers (`L2, L8, L14`) scale quadratically (`7.53 ms → 109.21 ms` = 0.7% → 2.5% of TTFT).

## 4. Direct Comparison: TPU `v7x-8` (8 Chips / 16 Devices) vs TPU `v5p-16` (16 Chips / 16 Devices)

Both configurations run identical **`DP=16/EP=16`** (16 logical ranks, 24 local FP4 experts/rank, ~95–96 GiB HBM/rank), but **`tpu7x-8` uses HALF the physical chips (8 vs 16) and HALF the hosts (2 vs 4)**. Consequently, per-physical-chip throughput speedup is exactly **2×** the per-slice speedup.

### 4.1 Decode Comparison (`DP=16/EP=16`, 32K Context, FP8 KV)

| Slice `b` | Mode | `v5p-16` Step (ms) | **`tpu7x-8` Step (ms)** | `v5p-16` Slice tok/s (/chip) | **`tpu7x-8` Slice tok/s (/chip)** | **Slice Speedup** | **Per-Chip Speedup** | Bound (`v5p` → `v7x`) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `k=1` | 3.94 | **2.99** | 254 (16) | **334** (**42**) | **1.32×** | **2.65×** | HBM → HBM |
| 32 | `k=1` | 6.21 | **4.68** | 5,152 (322) | **6,838** (**855**) | **1.33×** | **2.65×** | HBM → HBM |
| 64 | `k=1` | 7.84 | **5.90** | 8,162 (510) | **10,840** (**1,355**) | **1.33×** | **2.66×** | HBM → HBM |
| 128 | `k=1` | 9.58 | **7.22** | 13,355 (835) | **17,722** (**2,215**) | **1.33×** | **2.65×** | HBM → HBM |
| 256 | `k=1` | 10.93 | **8.25** | 23,427 (1,464) | **31,016** (**3,877**) | **1.32×** | **2.65×** | HBM → HBM |
| 512 | `k=1` | 12.27 | **9.32** | 41,729 (2,608) | **54,925** (**6,866**) | **1.32×** | **2.63×** | HBM → HBM |
| 64 | `k=5` (`tau=3.5`) | 12.18 | **9.23** | 18,397 (1,150) | **24,278** (**3,035**) | **1.32×** | **2.64×** | HBM → HBM |
| 256 | `k=5` (`tau=3.5`) | 16.95 | **12.95** | 52,859 (3,304) | **69,190** (**8,649**) | **1.31×** | **2.62×** | HBM → HBM |
| 512 | `k=5` (`tau=3.5`) | 24.56 | **17.87** | 72,960 (4,560) | **100,263** (**12,533**) | **1.37×** | **2.75×** | HBM → HBM |

*Why decode scales cleanly by ~1.32×–1.37× slice (`2.65×–2.75×` per physical chip):* Per-device HBM BW increases by `3,690 / 2,765 = 1.335×`. At `b = 512, k = 5`, `v5p-16` starts hitting its `459T` MXU ceiling (`25%` MXU), whereas `tpu7x-8` stays off the MXU wall (`2.7%` MXU), expanding the slice gain to **1.37×** (**2.75×** per physical chip).

### 4.2 Prefill Comparison (`DP=16/EP=16`, `mnbt = 2048`, FP8 KV)

| Mode | Prompt | `v5p-16` TTFT | **`tpu7x-8` TTFT (FP8 AG)** | `tpu7x-8` (BF16 AG parity) | `v5p-16` Slice tok/s (/chip) | **`tpu7x-8` Slice tok/s (/chip)** | **Slice Speedup** (BF16 AG) | **Per-Chip Speedup** | Bound Shift (`v5p-16` → `tpu7x-8`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **20L CED** | 2K | 136.9 ms | **67.7 ms** | 80.2 ms | 239,266 (14,954) | **484,264** (**60,533**) | **2.02×** (1.71×) | **4.05×** | MXU 56% / ICI 33% → **ICI 59% / MXU 26%** |
| **20L CED** | 32K | 2,156.8 ms | **1,057.6 ms** | 1,258.9 ms | 243,084 (15,193) | **495,736** (**61,967**) | **2.04×** (1.71×) | **4.08×** | MXU 57% / ICI 34% → **ICI 59% / MXU 26%** |
| **20L CED** | 64K | 4,326.0 ms | **2,126.4 ms** | 2,529.1 ms | 242,390 (15,149) | **493,113** (**61,639**) | **2.03×** (1.71×) | **4.07×** | MXU 58% / ICI 34% → **ICI 59% / MXU 27%** |
| **40L Full** | 2K | 269.2 ms | **131.8 ms** | 156.9 ms | 121,735 (7,608) | **248,663** (**31,083**) | **2.04×** (1.72×) | **4.08×** | MXU 57% / ICI 34% → **ICI 59% / MXU 27%** |
| **40L Full** | 32K | 4,330.8 ms | **2,125.0 ms** | 2,527.7 ms | 121,060 (7,566) | **246,723** (**30,840**) | **2.04×** (1.71×) | **4.08×** | MXU 58% / ICI 34% → **ICI 59% / MXU 27%** |
| **40L Full** | 64K | 8,702.7 ms | **4,269.6 ms** | 5,074.9 ms | 120,489 (7,531) | **245,591** (**30,699**) | **2.04×** (1.71×) | **4.08×** | MXU 58% / ICI 33% → **ICI 59% / MXU 27%** |

*Why prefill gains 2.04× slice (`4.08×` per chip) rather than 5.03×:* Native FP8 MXU slashes MoE+Attention compute by **4.5×–5.0×** (e.g., 20L 32K `moe_routed` drops from `607.0 ms` to `121.2 ms`), but the `2x2x2` non-wraparound ICI mesh (`ici_contention = 2.0`) keeps exposed EP collectives at **`627.6 ms`** (down only `14%` from `v5p-16`'s `726.5 ms` thanks to FP8 dispatch + `600 GB/s` D2D). With fully overlapped SparseCore EP collectives, `tpu7x-8` 32K 20L prefill drops to **`430.0 ms`** (**5.02×** faster than `v5p-16` slice / **10.0×** per chip!).

## 5. Where the Time Goes & Per-Layer Breakdown

### 5.1 Block-Level Breakdown Across Representative `tpu7x-8` Cells (FP8 KV)

| Cell | Total (ms) | Collectives | Routed MoE | mHC (4×) | Attn Out | Attn Proj | Attn Core | MoE Perm | Shared | Indexer | Head / DSpark / Other | Bound Split |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Decode 1K/960 `b=64` `k=1` | **5.89** | 0.63 | 2.92 | 0.06 | 0.82 | 0.59 | 0.03 | 0.01 | 0.39 | 0.02 | 0.41 | HBM 89.1%, ICI 10.7% |
| Decode 32K `b=256` `k=1` | **8.25** | 1.09 | 4.55 | 0.13 | 0.83 | 0.60 | 0.11 | 0.05 | 0.39 | 0.09 | 0.42 | HBM 86.3%, ICI 13.2% |
| Decode 32K `b=256` `k=5` | **12.95** | 3.78 | 4.73 | 0.47 | 0.88 | 0.66 | 0.56 | 0.23 | 0.40 | 0.10 | 1.15 | HBM 68.6%, ICI 29.2%, MXU 1.9% |
| Decode 1K/960 `b=512` `k=5` | **17.44** | 7.04 | 4.84 | 0.90 | 0.94 | 0.73 | 0.82 | 0.46 | 0.42 | 0.04 | 1.25 | HBM 57.3%, ICI 40.3%, MXU 1.9% |
| Prefill 32K 20L `mnbt=512` | **1,125.88** | 639.10 | 171.85 | 88.68 | 44.62 | 34.26 | 67.10 | 47.29 | 20.30 | 7.53 | 5.16 | **ICI 56.8%**, HBM 32.9%, MXU 9.6% |
| Prefill 32K 20L `mnbt=2048` | **1,057.60** | 627.58 | 121.15 | 87.66 | 43.30 | 31.24 | 67.40 | 47.29 | 20.30 | 7.53 | 4.14 | **ICI 59.3%**, MXU 26.1%, HBM 13.8% |
| Prefill 128K 20L `mnbt=2048` | **4,304.13** | 2,509.54 | 483.07 | 350.57 | 171.99 | 124.10 | 270.47 | 189.14 | 80.62 | 109.21 | 15.42 | **ICI 58.3%**, MXU 27.2%, HBM 13.7% |
| Prefill 128K 40L `mnbt=2048` | **8,602.09** | 5,018.57 | 965.11 | 701.10 | 343.15 | 246.27 | 556.20 | 378.28 | 160.85 | 206.89 | 25.68 | **ICI 58.3%**, MXU 27.3%, HBM 13.5% |

*(Note: For `k=5`, the `Collectives` column sums `collective + dspark_collective`, and `Head / DSpark / Other` sums LM Head, DSpark 3L non-collective blocks, Router, and Engram. Every row sums exactly to `Total (ms)`.)*

### 5.2 Per-Layer Latency Taxonomy (Decode 32K `b = 256`, `k = 1`)

| Layer Kind Name & Key | Layer IDs | Count | ms / Layer | All-Layer ms | % of Step | What Differs vs `enc_csa2_reuse` |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Causal Encoder CSA2 Reuse (`enc_csa2_reuse`) | 3–7, 9–13, 15–19 | 15 | 0.1948 | 2.921 | 35.4% | Baseline reuse layer (MoE routed 0.114 ms, EP coll 0.027 ms, Attn out/proj 0.036 ms) |
| Decoder CSA2 Reuse (`dec_csa2_reuse`) | 21–23, 25–27, 29–31, 33–35, 37–39 | 15 | 0.1948 | 2.921 | 35.4% | Identical decode cost to `enc_csa2_reuse` |
| Decoder CSA2 Reindex (`dec_csa2_reindex`) | 24, 28, 32, 36 | 4 | 0.2058 | 0.823 | 10.0% | +0.0110 ms/L for fine DSA2 reindex over L20's 16,384 candidates |
| Causal Encoder CSA2 Source (`enc_csa2_src`) | 2, 8 | 2 | 0.2066 | 0.413 | 5.0% | +0.0118 ms/L for `wkv` + ratio-2 indexer over 16,384 compressed keys |
| Causal Encoder CSA2 Source + Engram (`enc_csa2_src_engram`) | 14 | 1 | 0.2124 | 0.212 | 2.6% | +0.0058 ms for Engram FP8 `wk/wv` projections |
| Decoder Boundary Source (`dec_csa2_src`) | 20 | 1 | 0.2090 | 0.209 | 2.5% | +0.0142 ms for `wkv` + hierarchical coarse (S/8) + fine (16K) indexer |
| Causal Encoder SWA + Engram (`enc_swa_engram`) | 1 | 1 | 0.1995 | 0.200 | 2.4% | SWA `W=128` + `wkv` + Engram `wk/wv` |
| Causal Encoder SWA (`enc_swa`) | 0 | 1 | 0.1938 | 0.194 | 2.3% | SWA `W=128` + `wkv` (no indexer) |
| Target LM Head (`head_embed`) | — | 1 | 0.3600 | 0.360 | 4.4% | BF16 `[5120, 129280]` HBM read (1.32 GB / 3,690 GB/s) |
| **Total (40 Layers + LM Head)** | **0–39** | **40** | — | **8.254** | **100.0%** | Matches `decode_context_sweep` step time exactly |

### 5.3 Shared-Op Cross-Check Against Bundled `roofline.py` (`v7x_dsv41_moe_ref_v2.json`)

Running `roofline.py --selftest` passed **50/50** unit tests. Running `roofline.py` on `v7x_dsv41_moe_ref_v2.json` (`v7x` `2x2x2`, `d2d=true`, `DP=16/EP=16`, 40L) confirms exact parity on every shared MoE and `collective.py` operator:

| Shared Operator (40L Total, `DP=16/EP=16`, 32K) | Phase | `roofline.py` (ms) | DeepSeek-V4.1 Model (ms) | Delta & Explanation |
| :--- | :--- | ---: | ---: | :--- |
| `MoE: FFi + FFg (FP4 W4A8)` | Prefill 32K 40L (`mnbt=2048`) | 160.852 | 160.852 | **0.000 ms** (exact FP8 MXU `2,307T/dev` match) |
| `MoE: FFo (FP4 W4A8)` | Prefill 32K 40L (`mnbt=2048`) | 80.426 | 80.426 | **0.000 ms** (exact FP8 MXU `2,307T/dev` match) |
| `EP: Dispatch (hierarchical AG, fp8)` | Prefill 32K 40L (`mnbt=2048`) | 405.213 | 405.213 | **0.000 ms** (exact `collective.py` ICI→D2D match) |
| `EP: Collect (reduce-scatter, bf16)` | Prefill 32K 40L (`mnbt=2048`) | 736.742 | 736.742 | **0.000 ms** (exact `collective.py` `concurrent(k=4)` match) |
| `EP: Router logits (all-gather, fp32)` | Prefill 32K 40L (`mnbt=2048`) | 112.687 | 112.687 | **0.000 ms** (exact `collective.py` match) |
| `MoE: Permute + Unpermute + Combine` | Prefill 32K 40L (`mnbt=2048`) | 94.571 | 94.571 | **0.000 ms** (exact 4.25U HBM pass: `25.46+43.65+25.46`) |
| `MoE: FFi + FFg (FP4 static full read)` | Decode `b=256` (32K, 40L) | 3.079 | 3.085 | `+0.006 ms` (+0.20% `32×32` `ue8m0` scale bytes) |
| `MoE: FFo (FP4 static full read)` | Decode `b=256` (32K, 40L) | 1.548 | 1.551 | `+0.003 ms` (+0.20% `32×32` `ue8m0` scale bytes) |
| `EP: Dispatch + Collect + Router AG` | Decode `b=256` (32K, 40L) | 1.089 | 1.089 | **0.000 ms** (exact `collective.py` match: `0.357+0.518+0.214`) |

## 6. Hand Recomputes & TPU v7x Sensitivity Analysis

### 6.1 Independent Python Hand Recomputes (6/6 Passed)

| Check | Formula | Hand Value | Model Value | Status |
| :--- | :--- | :--- | :--- | :---: |
| Decode 40L Routed MoE FP4 Weight Read (`16` dev, `3690 GB/s`) | `40 * (384/16) * 3 * 5120 * 2304 * (0.5 + 1/1024) / 3690 GB/s` | `15.851 GiB → 4.612 ms` | `15.85 GiB → 4.613 ms` (incl. act: `4.636 ms`) | **PASS** |
| Prefill MoE Routed FFi+FFg W4A8 Compute (`40L`, `32K`, `mnbt=2048`) | `2 * (2048*6) * 5120 * 2304 * 2 / 2307e12 * 40 * 16` | `579.82 GFLOP/L-c → 160.852 ms` | `160.852 ms` (`roofline.py`: `160.852 ms`) | **PASS** |
| TPU v7x `256×256` MXU Padding (`QK Rope` 4× & `Idx WS` 8×) | `pad256(64)/64 = 4×` (42.95 vs 10.74 GFLOP); `pad256(32)/32 = 8×` (34.36 vs 4.29 GFLOP) | 4.0× (75% pad) & 8.0× (87.5% pad) | 4.0× & 8.0× | **PASS** |
| v7x `2x2x2` Dual-Die Collectives (`d2d=True`, `ici_contention=2.0`) | `HierAG(ICI 83.9MB -> D2D 167.8MB, fp8)` & `RS(concurrent k=4, 335.5MB, bf16)` × 640 | `HierAG=405.21 ms`, `RS=736.74 ms` | `HierAG=405.21 ms`, `RS=736.74 ms` | **PASS** |
| Decode Throughput (`b=256`, 32K) & FP4 W4A8 Ridge (`B_crit_ep`) | `256 / (8.254e-3)`; `(2307T/3690G)*(0.5/2)*(384/6)` | `31,015.3 tok/s`; `B_crit_ep = 10,003.3` | `31,015.7 tok/s`; `B_crit_ep = 10,003.3` | **PASS** |
| E2E Latency & QPS Identity (`ISL=1024, OSL=960, b=256, k=1`) | `(34.62 + 959 * 8.183) / 1000`; `256 / E2E` | `E2E = 7.882 s`, `QPS = 32.48 req/s` | `E2E = 7.882 s`, `QPS = 32.48 req/s` | **PASS** |

### 6.2 TPU v7x-8 Execution & Hardware Sensitivity Sweep (`DP=16/EP=16`)

| Sensitivity Scenario | Decode `b=64` `k=1` (1K) | Decode `b=256` `k=1` (32K) | Decode `b=256` `k=5` (32K) | Decode `b=512` `k=5` (1K) | Prefill 32K 20L (`mnbt=2048`) | Prefill 128K 20L (`mnbt=2048`) | Prefill 128K 40L (`mnbt=2048`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline (FP8 W4A8/W8A8, HierAG FP8, 3690G HBM, 100G ICI cont=2)** | **5.89 ms** | **8.25 ms** | **12.95 ms** | **17.43 ms** | **1,057.6 ms** | **4,304.1 ms** | **8,602.1 ms** |
| EP Flat All-Gather FP8 Dispatch (vs Hierarchical AG FP8) | 5.88 ms | 8.24 ms | 12.86 ms | 17.25 ms | 1,039.8 ms | 4,233.0 ms | 8,459.8 ms |
| EP BF16 Dispatch Leg (Hierarchical AG BF16 — v5p parity) | 5.94 ms | 8.45 ms | 14.01 ms | 19.55 ms | 1,258.9 ms | 5,109.4 ms | 10,212.7 ms |
| EP Variant A: All-to-All Sequential (FP8 dispatch + BF16 collect) | 5.99 ms | 8.66 ms | 15.04 ms | 21.61 ms | 1,477.0 ms | 5,981.9 ms | 11,957.5 ms |
| W4A16 MoE Fallback (FP4 experts @ BF16 MXU 1,153.5T/dev) | 5.89 ms | 8.25 ms | 12.95 ms | 17.43 ms | 1,178.2 ms | 4,786.7 ms | 9,567.2 ms |
| Full BF16 Activations W8A16/W4A16 (all GEMMs @ 1,153.5T/dev) | 5.89 ms | 8.27 ms | 13.04 ms | 17.62 ms | 1,274.0 ms | 5,169.6 ms | 10,328.5 ms |
| VPU Block-32 Dequant Overhead (+24.3% measured v7 silicon) | 5.89 ms | 8.25 ms | 12.95 ms | 17.43 ms | 1,110.1 ms | 4,514.3 ms | 9,021.2 ms |
| Load-Time Requant Per-Channel / 512-Block (+8.1% measured v7) | 5.89 ms | 8.25 ms | 12.95 ms | 17.43 ms | 1,075.1 ms | 4,374.2 ms | 8,741.8 ms |
| Measured Collective Launch Overhead (`13.5 µs`/call) | 8.05 ms | 10.41 ms | 15.27 ms | 19.76 ms | 1,076.0 ms | 4,374.3 ms | 8,740.3 ms |
| Scaling Book ICI BW (`90 GB/s` one-way/link, -10%) | 5.90 ms | 8.31 ms | 13.28 ms | 18.09 ms | 1,119.9 ms | 4,553.5 ms | 9,100.8 ms |
| **SparseCore Async EP Overlap (50% hidden collectives)** | **5.57 ms** | **7.71 ms** | **11.06 ms** | **13.92 ms** | **743.8 ms** | **3,049.4 ms** | **6,092.8 ms** |
| **Ideal Fully Overlapped EP Collectives (100% hidden floor)** | **5.25 ms** | **7.17 ms** | **9.18 ms** | **10.40 ms** | **430.0 ms** | **1,794.6 ms** | **3,583.5 ms** |
| BF16 Main KV Cache (vs FP8 Main KV Cache) | 5.90 ms | 8.31 ms | 13.25 ms | 17.70 ms | 1,057.7 ms | 4,305.3 ms | 8,603.3 ms |
| Engram PCIe Exposed (un-overlapped 16 GB/s/chip = 8 GB/s/dev) | 5.89 ms | 8.27 ms | 13.03 ms | 17.60 ms | 1,091.2 ms | 4,438.4 ms | 8,736.3 ms |
| `1×32` MXFP4 Scale Overhead (`0.53125` vs `0.5010 B/param`) | 6.12 ms | 8.58 ms | 13.29 ms | 17.78 ms | 1,057.7 ms | 4,304.2 ms | 8,602.1 ms |

Key optimization leverage on `tpu7x-8`:
1. **SparseCore async EP overlap (`USE_MOE_FUSED_EP_KERNEL=1`) is #1 by far:** Hiding 50% of EP collectives accelerates 32K–128K prefill by **1.42×** (`4,304 → 3,049 ms` at 128K 20L) and `b=512, k=5` decode by **1.25×** (`17.43 → 13.92 ms`); 100% overlap reaches **2.46×** prefill (`1,795 ms`) and **1.68×** `b=512, k=5` decode (`10.40 ms`).
2. **Keeping EP Dispatch in FP8 saves 19% on prefill and 12% on `b=512, k=5` decode** (`1,259 → 1,058 ms` at 32K 20L; `19.55 → 17.43 ms` at `b=512, k=5`), while avoiding All-to-All sequential (`1,477 ms` = 1.40× slower on `2x2x2` non-wraparound mesh!).
3. **W4A8 vs W4A16:** On `b <= 512` decode, W4A16 costs **0.00 ms** (strictly HBM-bound!), whereas on prefill W4A16 slows TTFT by **+11.4%** (`1,058 → 1,178 ms`), and full W8A16/W4A16 slows TTFT by **+20.5%** (`1,274 ms`).
4. **Measured collective launch overhead (`13.5 µs`/call):** Adds `+2.16 ms` to `b=64..256, k=1` decode (`5.89 → 8.05 ms`, `8.25 → 10.41 ms`) across 120 EP collective calls per 40L step — making fused EP dispatch/collect (fewer collective launches) critical at low-to-mid decode batch.

## 7. Caveats, `serving.py` Model Delta & Unmodelled Terms

- **Hardware provenance & ceiling nature:** Every hardware specification is sourced from `tpu-knowledge-base` ([Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Ironwood Performance](https://docs.cloud.google.com/tpu/docs/ironwood-performance), [TPU System Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py), [Scaling Book — TPUs](https://jax-ml.github.io/scaling-book/tpus/), [OpenXLA E1001](https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md)). Assumes `kernel_efficiency = 1.0`, fully exposed collectives (58.3%–59.3% of prefill, 10.7%–40.3% of decode), and uniform expert routing (at `b = 1`, multinomial max-bin skew across 16 devices raises the slowest device's active experts from 1.0 to ~1.54).
- **TPU v7x `32×32` `ue8m0` VPU microscaling risk:** Per `precision_ladder.md`, sub-channel block-32 scale expansion executes on the `9.0 TFLOP/s` FP32 VPU (`256:1` FP8-MXU:FP32-VPU ratio) and measured **+24.3% overhead** on TPU v7 silicon (`+8.1%` with per-channel scaling). Load-time requantization (`MOE_REQUANTIZE_BLOCK_SIZE=512` or per-channel, `REQUANTIZE_WEIGHT_DTYPE=float8_e4m3fn`) is essential to stay near the analytic ceiling.
- **`256×256` MXU padding tax:** `CSA2 QK Rope` (`D_r=64 → 256`, 4× pad = 75% wasted FLOPs), `DSA2 Indexer QK` (`D_idx=128 → 256`, 2× pad), `DSA2 Indexer Weighted Sum` (`H_idx=32 → 256`, 8× pad = 87.5% wasted FLOPs), and `SWA AV` (`W=128 → 256`, 2× pad) pay twice the padding factor of `v5p` (`128×128`).
- **`serving.py --both` Model 1 vs Model 2 delta (`v7x_dsv41_moe_ref_v2.json`, `ISL=32K, OSL=960, C=256`):** Model 1 (separate prefill & decode passes) yields `TTFT = 2,146.7 ms`, `TPOT = 9.304 ms` (HBM-bound, 11.7% ICI), `5,679 out tok/s` fleet. Model 2 (vLLM chunked-prefill fused steps of `15.7 decode + 537.1 prefill` tokens) yields `T_step = TPOT = 38.281 ms` (ICI-bound, 56.2%), `TTFT = 650.8 ms`, `6,577 out tok/s` fleet (**+15.8% higher throughput** by amortizing decode weight reads across prefill tokens, at **4.11× higher TPOT**). Model 2 matches single-slice chunked-prefill vLLM serving; Model 1 matches disaggregated prefill/decode serving (which preserves `< 9 ms` TPOT on `tpu7x-8`).
- **Unmodelled runtime terms:** XLA layout/relayout copies (~7% of prefill in profiled TPU runs), the BF16→FP8 KV/activation quantize pass after BF16 staging writes, host Python/scheduler/compilation overhead, and vision encoder forward compute (vision weights are included in HBM occupancy).
- **Components absent from bundled `roofline.py` (reported in `unmodelled`):** Bundled `roofline.py` has no built-in op for `CSA2` (20L causal encoder + 20L decoder cross-layer KV sharing, grouped `wo_a/wo_b`, L20 hierarchical coarse+fine candidate indexer), `SWA` (`W=128`), `mHC` (`hc_mult=4` Sinkhorn-20 residual stream), CPU-offloaded `Engram` (`L1, L14`), `DSpark` 3L block-5 speculative verify/draft (`128` experts top-3, Markov rank 256), or the 32L `Vision Tower`. All text-path components above are explicitly modelled in `deepseek_v41_v7x8_roofline_model.py` and verified against `roofline.py` on all shared MoE and collective ops.
