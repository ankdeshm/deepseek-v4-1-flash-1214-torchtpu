# DeepSeek-V4.1-Flash-1214 Analytic TPU v7x-16 (Ironwood) Roofline Speed-of-Light (SoL) Report

**Provenance:** `modeled` (analytic Speed-of-Light ceiling; zero accelerator execution; `kernel_efficiency = 1.0`, fully exposed collectives).

**Headline Summary:** On a 16-chip Cloud TPU **`tpu7x-16`** (`2x2x4` sub-cube 3D copper mesh **without optical OCS wraparound**, 16 physical chips / **32 TensorCores**, 4 `tpu7x-standard-4t` hosts × 4 chips, `3,840 GB` slice host RAM), serving `deepseek-ai/DeepSeek-V4.1-Flash-1214` (552.28B backbone + 14.10B DSpark 3L in FP8 dense + FP4 routed MoE + FP8 KV cache, 196.61B CPU-offloaded Engram, `E=384` routed experts with `K=6` per `config.json` + 1 shared expert; `K=8` sensitivity included) exhibits a **sharp three-way sharding crossover** driven by the `z=4` non-wraparound ICI line and TPU v7x's `3.77×` higher W4A8 ridge (`T_ep_crit = 10,003` tokens per EP group):

- **Full-Slice `DP=32/EP=32` (`1× 2x2x4`, 12 local experts/TC, `18.06 GiB/TC` weights, `2,120.3 GiB` slice KV pool):** Wins **low-to-mid batch `k=1` decode (`b = 64–1024`)** (`6.07 ms` / **42,147 tok/s** at `b=256`; `6.93 ms` / **73,851 tok/s** at `b=512`; `8.57 ms` / **119,501 tok/s** at `b=1024`) and **`b = 64–256` DSpark `k=5`** (**88,383 tok/s** at `b=256`) because holding 12 experts cuts HBM weight reads `2×` vs `EP=16` and `4×` vs `EP=8`. However, under exposed Replicated-Input EP (`HierAG + RS`), `EP=32` hits the `2x2x4` ICI wall early — flipping **collective-bound at `b=512, k=5` (`54.8%` ICI)** and paying **75.4%–76.2% ICI in long-context prefill** (`1,789.9 ms` 32K 20L / `7,237.6 ms` 128K 20L, **`2.25×–2.28×` slower** than `4× DP=8/EP=8`).
- **`2× Sub-Slices DP=16/EP=16` (`2× 2x2x2`, 24 local experts/TC, `26.18 GiB/TC` weights, `1,860.4 GiB` slice KV pool):** Wins **mid-to-high batch DSpark `k=5` decode (`b = 512–1024`)** (**141,918 tok/s** / `3.61 ms` eff. TPOT at `b=512`, **+13.8%** vs `EP=32` and **+25.4%** vs `EP=8`; **207,936 tok/s** / `4.92 ms` eff. TPOT at `b=1024`, **+32.4%** vs `EP=32`) and **`b = 2048` `k=1` decode** (**185,601 tok/s** / `11.03 ms`), while speeding up 32K–128K prefill **`1.69×–1.70×`** over `EP=32` (`1,052.9 ms` 32K 20L / `4,289.5 ms` 128K 20L = **978K–996K tok/s** slice). Best unified-serving Pareto layout for **`vllm-torchtpu`** without requiring fused-EP overlap.
- **`4× Per-Host Replicas` (`4× 2x2x1`, zero inter-host collectives, 48 local experts/TC, `42.43 GiB/TC` weights, `1,340.5 GiB` slice KV pool = 6,227 128K FP8-KV seqs):** Under DP-Attention (`vllm: TP=1/DP=8/EP=8` == `sglang: --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head`), **leads long-context prefill** (**786.1 ms** 32K 20L / **1,333,968 tok/s** slice; **3,222.3 ms** 128K 20L / **1,301,665 tok/s**; **6,443.9 ms** 128K 40L Full / **650,895 tok/s** — **`1.33×` faster than `2× EP=16` and `2.25×` faster than `EP=32`**) AND **wins ultra-high-batch DSpark `k=5` decode (`b >= 2048`)** (**281,152 tok/s** / `7.28 ms` eff. TPOT at `b=2048`, **1.56×** vs `EP=32`; **360,373 tok/s** at `b=4096`). Best unified layout for **`sglang-torchtpu`** (`push_fused_moe` FP4, zero inter-host ICI) and the ideal **Prefill tier** in disaggregated serving on `tpu7x-16`.
- **Diagnostic Pure `4× (TP=8/DP=1/EP=8)` (`2x2x1`):** Shards attention + LM head 8× for lowest single-user latency (`1.15 ms` `k=1` / `0.53 ms` `k=5` at `b=1`; `313.1 ms` single-stream 32K 20L TTFT), but replicates `H_kv=1` KV cache 8× (`198.4 GiB` effective slice KV pool = only 921 128K FP8-KV seqs) and drops prefill below `T_ep_crit` (`2,048 < 10,003`), cutting aggregate throughput `2.0×–3.2×`.
- **What moves these ceilings:** **SparseCore async EP collective overlap (`USE_MOE_FUSED_EP_KERNEL=1` / `push_fused_moe`)** is the #1 lever — hiding 50% of EP collectives pushes `DP=32/EP=32` back to #1 at `b=512, k=5` (`171.9K tok/s`) and `2× DP=16/EP=16` to `364.3K tok/s` at `b=2048, k=5`, while 100% overlap collapses all three prefill layouts to the identical **`1,780 ms` 128K 20L compute+HBM floor (`2.35M tok/s`)** and lets `DP=32/EP=32` reach **`679.4K tok/s`** at `b=2048, k=5`. Without ideal overlap, **disaggregating `tpu7x-16`** into `2 hosts` of `2× DP=8/EP=8` Prefill + `2 hosts` of `1× DP=16/EP=16` Decode captures both floors simultaneously.

---

## Reproduce

```bash
OUT=results/v7x-16/tpu-agent-suite/roofline
SCRIPTS="${TPU_ROOFLINE_SCRIPTS:-./tpu_roofline_scripts}"
CFG=docs/deepseek-v4.1-flash-1214-config.json
V7X8_REF=results/v7x-8/tpu-agent-suite/roofline/deepseek_v41_flash_v7x8_roofline.json

# 1. Verify bundled roofline.py arithmetic (50/50 unit tests)
python3 "$SCRIPTS/roofline.py" --selftest

# 2. Run bundled roofline.py, serving.py --both, and roofline_data.py across all 4 sharding configs
for name in v7x16_dsv41_dp32_ep32 v7x16_dsv41_2x_dp16_ep16 v7x16_dsv41_4x_dp8_ep8 v7x16_dsv41_4x_tp8_dp1_ep8; do
  python3 "$SCRIPTS/roofline.py" "$OUT/${name}.json" --layer-csv "$OUT/${name}.layers.csv" > "$OUT/${name}.raw.txt"
done
python3 "$SCRIPTS/serving.py" "$OUT/v7x16_dsv41_dp32_ep32.json" --concurrency 512 --both > "$OUT/v7x16_dsv41_dp32_ep32.serving.txt"
python3 "$SCRIPTS/serving.py" "$OUT/v7x16_dsv41_2x_dp16_ep16.json" --concurrency 256 --both > "$OUT/v7x16_dsv41_2x_dp16_ep16.serving.txt"
python3 "$SCRIPTS/serving.py" "$OUT/v7x16_dsv41_4x_dp8_ep8.json" --concurrency 128 --both > "$OUT/v7x16_dsv41_4x_dp8_ep8.serving.txt"
python3 "$SCRIPTS/serving.py" "$OUT/v7x16_dsv41_4x_tp8_dp1_ep8.json" --concurrency 128 --both > "$OUT/v7x16_dsv41_4x_tp8_dp1_ep8.serving.txt"
python3 "$SCRIPTS/roofline_data.py" \
  --run "$OUT/v7x16_dsv41_dp32_ep32.json" "$OUT/v7x16_dsv41_dp32_ep32.layers.csv" \
  --run "$OUT/v7x16_dsv41_2x_dp16_ep16.json" "$OUT/v7x16_dsv41_2x_dp16_ep16.layers.csv" \
  --run "$OUT/v7x16_dsv41_4x_dp8_ep8.json" "$OUT/v7x16_dsv41_4x_dp8_ep8.layers.csv" \
  --run "$OUT/v7x16_dsv41_4x_tp8_dp1_ep8.json" "$OUT/v7x16_dsv41_4x_tp8_dp1_ep8.layers.csv" \
  -o "$OUT/roofline_data.json"

# 3. Run full DeepSeek-V4.1-Flash-1214 TPU v7x-16 roofline model (12 v7x-8 parity + 21 roofline.py + 8 hand recomputes)
python3 "$OUT/deepseek_v41_v7x16_roofline_model.py" \
  --config "$CFG" --v7x8-json "$V7X8_REF" --out-dir "$OUT" \
  --json-out "$OUT/deepseek_v41_flash_v7x16_roofline.json"
```

---

## 1. Inputs & Provenance

Bundled `roofline.py` numerics notice (verbatim):
```text
  ! numerics defaulted to bf16 at: dcp_lse, dcp_combine
```
*(Neither site fires because `dcp = 1` across all layouts.)*

### 1.1 Model Shapes & Numerics (`deepseek-v4.1-flash-1214-config.json`)

> **Important `top-k` Reconciliation:** The request prompt wrote `"384 routed experts top-8 + 1 shared expert"`, whereas both the authoritative checkpoint `docs/deepseek-v4.1-flash-1214-config.json` (`"num_experts_per_tok": 6`) and the Hugging Face card / KB entry `golden-config-deepseek-v4-1-flash` (`per_token: 6`) specify **`K = 6` routed experts per token**. Primary tables below model the exact checkpoint **`K = 6`** (matching the `v7x-8` reference roofline); **`K = 8` is priced explicitly** in Section 1.4 (`T_ep_crit`) and Section 5.2 (Sensitivity Matrix).

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Model / Architecture | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`DeepseekV41ForCausalLM`) | `docs/deepseek-v4.1-flash-1214-config.json`; `arch-spec-deepseek-v4-1-flash-1214.md`; [HF Card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (`golden-config-deepseek-v4-1-flash`, retrieved 2026-12-08) |
| Backbone & Aux Parameters | **552.28B** backbone (`543.58B` routed MoE + `1.42B` shared + `5.19B` attn + `1.32B` embed/LM + `0.432B` vision + `0.33B` idx/rtr/mHC/engram proj); **14.10B** DSpark 3L; **196.61B** CPU-offloaded Engram tables | Derived from `config.json` (HF card: 552B backbone, 196B Engram) |
| Layer Stack | **40** main layers (`L0–1` SWA `W=128`; `L2–19` Causal Encoder CSA2 `cr=2`; `L20–39` Decoder CSA2 `cr=1`) + **3** DSpark layers (`L40–42`) | `config.json` (`compress_ratios`, 43 entries) |
| CSA2 & Hierarchical Indexer | `H_q=64, H_kv=1, D_h=512, D_rope=64, D_c_q=1280, G_o=8 × D_o=1024 (8192), W=128`; KV sources `[2,8,14,20]`; Index sources `[2,8,14,20,24,28,32,36]`; `H_idx=32, D_idx=128, K_idx=512`; L20 coarse `S/8 → 2048×8 = 16,384` candidates | `config.json` |
| MoE / mHC / Engram / DSpark | `E=384` routed (`K=6` checkpoint; `K=8` sensitivity) + `1` shared, `F_expert=F_shared=2304` (fused SwiGLU); `hc_mult=4` (Sinkhorn 20); Engram at `L1, L14` (`2048` dim); DSpark `block_size=5` (`128` FP4 experts top-3, Markov rank 256) | `config.json` |
| Numerics (TPU v7x W4A8/W8A8) | FP8 dense weights (`32×32` `ue8m0` = `1.0010 B/param`), **FP4 routed experts** (`0.5010 B/param`; `1×32` MXFP4 `0.53125 B/param` in sensitivity), dynamic FP8 `act_in`, BF16 `act_out`, **FP8 main KV cache** (`BF16` SGLang recipe in sensitivity), BF16 Embed/LM/Router/Attn Core/Index W-proj, FP8 EP Dispatch AG + BF16 EP Collect RS + FP32 Router AG | `config.json` + prompt + [vllm-torchtpu quantization](https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/user_guide/quantization.md) (retrieved 2026-12-26) |

### 1.2 Cloud TPU `tpu7x-16` Hardware Specifications (`2x2x4`, via `tpu-knowledge-base`)

| Field | Per TensorCore (Chiplet) | Per Physical Chip | Full `tpu7x-16` Slice (`2x2x4`) | Source & Retrieval Date (`tpu-knowledge-base`) |
| :--- | :--- | :--- | :--- | :--- |
| Chip / Slice Organization (`d2d`) | 1 TensorCore, 2 SparseCores (`d2d = true`, separate device) | 2 TensorCores, 4 SparseCores, 2 chiplets (not MegaCore) | **16 physical chips / 32 TensorCores / 64 SparseCores / 4 hosts** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (retrieved 2026-12-30), `hw/v7x/overview.md` |
| Peak MXU BF16 (`peak_bf16`) | **1,153.5 TFLOP/s** (`/ 2`) | **2,307 TFLOP/s** | 36.91 PFLOP/s | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (retrieved 2026-12-30) |
| Peak MXU FP8 (`peak_fp8`) | **2,307.0 TFLOP/s** (`/ 2`; native `F8E4M3FN`, W4A8 unpacks FP4→FP8) | **4,614 TFLOP/s** (`peak_fp4` not stated) | **73.82 PFLOP/s** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Ironwood Performance](https://docs.cloud.google.com/tpu/docs/ironwood-performance) (checked 2026-10-25) |
| Peak VPU (`peak_vpu_bf16 / fp32`) | **18.0 TFLOP/s** BF16 / **9.0 TFLOP/s** FP32 (~2.2 GHz est.) | 36.0 / 18.0 TFLOP/s | 576 / 288 TFLOP/s | `hw/v7x/overview.md`, [Scaling Book — TPUs](https://jax-ml.github.io/scaling-book/tpus/) (checked 2026-10-25) |
| MXU Geometry (`mxu_min_dim`) | **256** (2 MXUs of `256×256` per TC) | 4 MXUs of `256×256` | 64 MXUs | [TPU System Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py) |
| HBM Capacity (`hbm_capacity`) | **96 GiB** physical (less `libtpu` reserve) | **192 GiB** physical | **3,072 GiB (3.0 TiB)** physical | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), `tpu_info device.py` |
| HBM Bandwidth (`hbm_bw`) | **3,690 GB/s** (`/ 2`) | **7,380 GB/s** (~7.37 TB/s) | **118.08 TB/s** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (retrieved 2026-12-30) |
| On-Chip VMEM / SparseCore | 64 MiB VMEM (65,472 KiB usable E1001); **8 MiB** SPMEM/SC (`16 × 512 KiB`) | 128 MiB VMEM; 4 SCs | 2 GiB VMEM | [Ironwood Performance](https://docs.cloud.google.com/tpu/docs/ironwood-performance), [OpenXLA E1001](https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py) |
| D2D / ICI Topology & BW | **600 GB/s** one-way D2D (`6× 1D ICI`); **100 GB/s** one-way/link ICI (`ici_contention=2.0` → 50 GB/s eff./dev/link) | **1,200 GB/s** bidi ICI over 6 links (200 GB/s bidi/link) | **`2x2x4` sub-cube 3D copper mesh — NO OCS wraparound (`lanes = 1` on all 3 ICI axes)** | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Scaling Book — TPUs](https://jax-ml.github.io/scaling-book/tpus/), `ici.md` |
| Host VM (`tpu7x-standard-4t`) | 8 TCs / host | 4 chips / host | **4 hosts × 960 GB RAM = 3,840 GB** (`480 GB/NUMA`, 896 vCPUs, 100 Gbps DCN/chip) | [Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (retrieved 2026-12-30) |
| Assumed Modelling Constants | `hop_latency=1e-06`, `d2d_hop_latency=1e-06`, `ici_contention=2.0`, `memory_utilization=0.92` (`0.90`/`0.85` also shown), `resident_overhead_gb=4.0`, `kernel_efficiency=1.0`, `launch_overhead=0.0` (`13.5 µs` in sensitivity) | — | — | Starting config `glm-5.2-fp8-8k1k-2x2x2.json` |

### 1.3 Sharding Candidates & Engine Flag Equivalence (`vllm-torchtpu` vs `sglang-torchtpu`)

> **Resolving `"TP=8/DP=8/EP=8"` on a 4-Chip / 8-TensorCore Host:** On a `tpu7x` host (`2x2x1` = 8 TensorCores), `sglang-torchtpu` expresses single-host DP-attention + EP=8 as `--tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head` (`TP_world = 8` partitioned into `8` independent attention DP ranks, so **`TP_attn = 1, DP_attn = 8, EP = 8`** — zero TP AllReduce, 48 local experts/TC). In `vllm-torchtpu`, the **exact same physical layout** is `--tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel` (documented in [vllm-torchtpu parallelism.md](https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/user_guide/parallelism.md)). We also model pure **`4× (TP=8/DP=1/EP=8)`** (TP-sharded attention + EP=8, 2× AllReduce/layer) as a 4th diagnostic layout so both interpretations are priced completely.

| Layout Key | Physical Sub-Mesh | Replicas × (TP, DP, EP) | Local Experts / TC | Inter-Host ICI? | `vllm-torchtpu` Flags | `sglang-torchtpu` Flags |
| :--- | :--- | :--- | ---: | :---: | :--- | :--- |
| **`DP32_EP32_full_slice`** | `1 × (2x2x4)` (4 hosts) | `1 × (1, 32, 32)` | **12** (4 DSpark) | Yes (3 axes, `z=4` line) | `--tp 1 --dp 32 --enable-expert-parallel` | `--nnodes 4 --tp-size 32 --attn-dp-size 32 --ep-size 32 --enable-dp-lm-head` |
| **`2x_DP16_EP16`** | `2 × (2x2x2)` (2 hosts/rep) | `2 × (1, 16, 16)` | **24** (8 DSpark) | Yes (intra-pair `z=2`) | `2× [--tp 1 --dp 16 --enable-expert-parallel]` | `2× [--nnodes 2 --tp-size 16 --attn-dp-size 16 --ep-size 16 --enable-dp-lm-head]` |
| **`4x_DP8_EP8_per_host`** | `4 × (2x2x1)` (1 host/rep) | `4 × (1, 8, 8)` | **48** (16 DSpark) | **Zero** (host-local) | `4× [--tp 1 --dp 8 --enable-expert-parallel]` | `4× [--nnodes 1 --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head]` |
| **`4x_TP8_DP1_EP8_per_host`** *(diag)* | `4 × (2x2x1)` (1 host/rep) | `4 × (8, 1, 8)` | **48** (16 DSpark) | **Zero** (host-local) | `4× [--tp 8 --dp 1 --enable-expert-parallel]` | `4× [--nnodes 1 --tp-size 8 --attn-dp-size 1 --ep-size 8]` |

### 1.4 Arithmetic Intensity & `T_ep_crit` Ridge Points Across Sharding Layouts

Per-TensorCore ridge points on TPU v7x: BF16 dense `B_crit = 2307T/2 / 3690G = 312.6` FLOPs/B (`312.6` tok); FP8 W8A8 dense `625.2` FLOPs/B (`312.6` tok); **FP4 W4A8 MoE per-expert `B_crit = (2307T / 3690G) × (0.5 / 2) = 156.3` tok/expert** (`78.2` under W4A16). Because every EP group holds all `E = 384` experts, the EP-group critical batch **`T_ep_crit = B_crit_exp × (E / K)`** is **invariant per EP group** (**`10,003.3` tokens for `K=6`**; **`7,502.4` tokens for `K=8`**), while the **slice-wide** critical batch **`B_slice_crit = replicas × T_ep_crit`** scales linearly with replica count:

| Layout | Local Experts/TC | `T_ep_crit` per EP Group (`K=6` / `K=8`) | Per-TC Ridge (`K=6`) | **Slice `B_slice_crit` (`K=6` / `K=8`)** | Prefill `T_ep` @ `mnbt=2048` | Prefill Above W4A8 Ridge? |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`DP32_EP32_full_slice`** | 12 | **10,003** / 7,502 | **312.6** tok/TC | **10,003** / 7,502 | 65,536 | **Yes (`6.55×`)** |
| **`2x_DP16_EP16`** | 24 | **10,003** / 7,502 | **625.2** tok/TC | **20,007** / 15,005 | 32,768 | **Yes (`3.28×`)** |
| **`4x_DP8_EP8_per_host`** | 48 | **10,003** / 7,502 | **1,250.4** tok/TC | **40,013** / 30,010 | 16,384 | **Yes (`1.64×`)** |
| **`4x_TP8_DP1_EP8_per_host`** | 48 | **10,003** / 7,502 | 1,250.4 tok/TC | **40,013** / 30,010 | 2,048 | **NO (`0.20×`, HBM-bound!)** |

*Takeaway:* All three DP+EP layouts saturate the W4A8 FP8 MXU cleanly at `mnbt = 2048` prefill (even `4× DP=8/EP=8` sits `1.64×` above `T_ep_crit`), whereas during decode (`b = 1..2048`, `k = 1` or `k = 5`), **only `DP=32/EP=32` at `b = 2048, k = 5` (`T_ep = 10,240`) reaches `T_ep_crit`** — every other decode cell sits strictly below the MXU ridge (HBM-bound or ICI-bound)!

---

## 2. Headline Floors: Memory, KV Headroom, Decode (`1K/960`) & Long-Context Prefill (`32K–128K`)

### 2.1 Per-Device Weight Residency, Slice KV Pool & Engram Host RAM

| Memory Metric (`32×32` `ue8m0` scales; 96 GiB HBM/TC, 4.0 GiB overhead) | `DP32_EP32_full_slice` | `2x_DP16_EP16` | `4x_DP8_EP8_per_host` | `4x_TP8_DP1_EP8_per_host` |
| :--- | ---: | ---: | ---: | ---: |
| Routed MoE 40L (FP4) per TC | **7.93 GiB** (12 exp) | **15.85 GiB** (24 exp) | **31.70 GiB** (48 exp) | 31.70 GiB (48 exp) |
| DSpark 3L Routed (FP4) per TC | 0.20 GiB (4 exp) | 0.40 GiB (8 exp) | 0.79 GiB (16 exp) | 0.79 GiB (16 exp) |
| Attention Sharded (`wq_b, wo_a, wo_b`, FP8) | 4.57 GiB | 4.57 GiB | 4.57 GiB | 0.57 GiB |
| Embed + LM Head (BF16, untied) | 2.47 GiB | 2.47 GiB | 2.47 GiB | 0.31 GiB |
| Shared MoE 40L (FP8) | 1.32 GiB | 1.32 GiB | 1.32 GiB | 0.16 GiB |
| Replicated Attn (`wq_a, wkv`) + Idx/Rtr/mHC + DSpark Non-Exp + Vis/Eng | 1.58 GiB | 1.58 GiB | 1.58 GiB | 1.19 GiB |
| **Total Resident Weights / TC (`/ Physical Chip`)** | **18.06 GiB** (`36.12`) | **26.18 GiB** (`52.36`) | **42.43 GiB** (`84.86`) | **34.73 GiB** (`69.46`) |
| *Sensitivity:* `1×32` MXFP4 / No-Vision (`sglang`) / `TPU_DP_VOCAB_PARALLEL` | `18.77` / `17.66` / `15.67` | `27.38` / `25.78` / `23.87` | `44.61` / `42.03` / `40.27` | `36.74` / `34.33` / `34.73` |
| **Available KV Pool / TC (`92%` / `90%` / `85%` util)** | **66.26** / 64.34 / 59.54 GiB | **58.14** / 56.22 / 51.42 GiB | **41.89** / 39.97 / 35.17 GiB | **49.59** / 47.67 / 42.87 GiB |
| Independent KV Shards Across Slice (`replicas × dp`) | **32** | **32** | **32** | **4** *(8× KV replication!)* |
| **Effective Slice KV Pool (`92%` / `90%` / `85%` util)** | **2,120.3** / 2,058.9 / 1,905.3 GiB | **1,860.4** / 1,799.0 / 1,645.4 GiB | **1,340.5** / 1,279.1 / 1,125.5 GiB | **198.4** / 190.7 / 171.5 GiB |
| **Max Concurrent 32K Seqs (FP8 KV @ `92%`, single-`wkv`)** | **39,176** | **34,373** | **24,766** | 3,665 |
| **Max Concurrent 128K Seqs (FP8 KV @ `92%`, single / separate)** | **9,850** (4,832) | **8,642** (4,239) | **6,227** (3,054) | 921 (452) |
| **Max Concurrent 128K Seqs (BF16 KV @ `92%` — SGLang parity)** | **5,416** | **4,752** | **3,424** | 506 |
| **Engram 196.6B Host RAM (BF16 `393.2 GB` / FP8 `196.6 GB`)** | `10.2%` of 3,840 GB slice (`41.0%` of 1 host) | `20.5%` of 1,920 GB rep (`41.0%` of 1 host) | **`41.0%` of 960 GB host (`81.9%` of 1 NUMA)** | `41.0%` of 960 GB host |

*KV Gate Verdict:* All three DP+EP layouts hold **> 6,200 concurrent 128K FP8-KV sequences** (**> 3,400** even in BF16 KV on SGLang, and **> 3,050** under the conservative separate-KV upper bound), so **KV capacity never gates concurrency** up to `b = 2048` on `tpu7x-16` for any DP+EP layout. By contrast, pure `4× TP=8/DP=1/EP=8` loses `8×` KV capacity because `H_kv = 1` replicates across TP=8 (gating 128K concurrency at `921` FP8 / `506` BF16 sequences).

### 2.2 Decode SoL (`ISL = 1024, OSL = 960`, `kv_mid = 1504`, FP8 KV) Across `b = 1..2048` (+ `4096` Saturation)

Formulas: `TPOT_k1 = T_step`, `TPOT_k5 = T_step / 3.5`, `Slice tok/s = b / TPOT`, `Per-Chip tok/s = Slice tok/s / 16`, `E2E_20L = (TTFT_1K_20L + 959 × TPOT) / 1000`, `QPS = b / E2E`. Short `ISL = 1024` 20L CED TTFT (`40L Full`): `DP32 = 55.56 ms (111.60)`, `2× DP16 = 32.47 ms (65.42)`, `4× DP8 = 25.68 ms (51.85)`, `4× TP8 = 11.98 ms (24.04)`.

#### A. Standard Autoregressive Decode (`k = 1`, Dynamic Coupon-Collector & Static All-Experts Floor)

| Slice `b` (`b`/TC) | `DP=32/EP=32` Step (Static) \| Slice tok/s (`/chip`) \| Bound | `2× DP=16/EP=16` Step (Static) \| Slice tok/s (`/chip`) \| Bound | `4× DP=8/EP=8` Step (Static) \| Slice tok/s (`/chip`) \| Bound | `4× TP=8/DP=1/EP=8` Step \| Slice tok/s | **Best DP+EP Layout** |
| ---: | :--- | :--- | :--- | :--- | :--- |
| **1** (0.03) | 3.29 ms (5.40) \| 304 (19) \| HBM 76% / ICI 24% | 3.00 ms (7.42) \| 333 (21) \| HBM 83% / ICI 17% | **2.87 ms** (11.90) \| **349** (22) \| HBM 87% / ICI 13% | **1.15 ms** \| **872** *(TP8 wins `b=1`)* | `4× DP=8/EP=8` *(lowest ICI lat)* |
| **64** (2.0) | **4.66 ms** (5.50) \| **13,747** (859) \| HBM 81% / ICI 19% | 4.68 ms (7.48) \| 13,665 (854) \| HBM 88% / ICI 12% | 4.76 ms (11.94) \| 13,453 (841) \| HBM 91% / ICI 8% | **3.26 ms** \| **19,631** | `DP=32/EP=32` *(tie w/ `2× EP=16`)* |
| **256** (8.0) | **6.07 ms** (6.12) \| **42,147** (2,634) \| HBM 77% / ICI 23% | 7.20 ms (7.82) \| 35,552 (2,222) \| HBM 89% / ICI 11% | 8.80 ms (12.19) \| 29,102 (1,819) \| HBM 94% / ICI 6% | 7.89 ms \| 32,436 | **`DP=32/EP=32` (`+18.6%` vs `EP16`)** |
| **512** (16.0) | **6.93 ms** (6.93) \| **73,851** (4,616) \| HBM 70% / ICI 30% | 8.20 ms (8.28) \| 62,454 (3,903) \| HBM 86% / ICI 13% | 11.27 ms (12.52) \| 45,431 (2,840) \| HBM 93% / ICI 6% | 11.16 ms \| 45,894 | **`DP=32/EP=32` (`+18.2%` vs `EP16`)** |
| **1024** (32.0) | **8.57 ms** (8.57) \| **119,501** (7,469) \| HBM 60% / ICI 39% | 9.20 ms (9.20) \| 111,329 (6,958) \| HBM 81% / ICI 18% | 13.01 ms (13.17) \| 78,741 (4,921) \| HBM 91% / ICI 8% | 14.47 ms \| 70,757 | **`DP=32/EP=32` (`+7.3%` vs `EP16`)** |
| **2048** (64.0) | 11.84 ms (11.84) \| 172,978 (10,811) \| **ICI 51%** / HBM 48% | **11.03 ms** (11.03) \| **185,601** (11,600) \| HBM 72% / ICI 26% | 14.48 ms (14.49) \| 141,384 (8,836) \| HBM 87% / ICI 12% | 19.16 ms \| 106,914 | **`2× DP=16/EP=16` (`+7.3%` vs `EP32`)** |
| *4096* (128) | 18.38 ms \| 222,840 (13,928) \| **ICI 62%** / HBM 37% | **14.70 ms** \| **278,560** (17,410) \| HBM 62% / ICI 36% | 17.12 ms \| 239,256 (14,954) \| HBM 80% / ICI 18% | 28.41 ms \| 144,159 | **`2× DP=16/EP=16` (`+25.0%` vs `EP32`)** |

#### B. DSpark `K = 5` Speculative Decode (`tau = 3.5` Accepted Tokens/Step, 40L Verify + 3L Draft)

| Slice `b` (`T_dev`) | `DP=32/EP=32` Step / TPOT \| Slice tok/s (`/chip`) \| E2E / QPS \| Bound | `2× DP=16/EP=16` Step / TPOT \| Slice tok/s (`/chip`) \| E2E / QPS \| Bound | `4× DP=8/EP=8` Step / TPOT \| Slice tok/s (`/chip`) \| E2E / QPS \| Bound | `4× TP=8/DP=1/EP=8` TPOT \| Slice tok/s | **Best DP+EP Layout** |
| ---: | :--- | :--- | :--- | :--- | :--- |
| **1** (5) | 4.28 / 1.22 ms \| 817 (51) \| 1.23s / 0.8 \| HBM 71% / ICI 28% | **3.94 / 1.13 ms** \| **888** (56) \| 1.11s / 0.9 \| HBM 81% / ICI 18% | 4.08 / 1.17 ms \| 857 (54) \| 1.14s / 0.9 \| HBM 87% / ICI 12% | **0.53 ms** \| **1,898** *(TP8 wins `b=1`)* | `2× DP=16/EP=16` |
| **64** (10) | **6.95 / 1.99 ms** \| **32,216** (2,014) \| 1.96s / 32.6 \| HBM 76% / ICI 24% | 8.21 / 2.35 ms \| 27,270 (1,704) \| 2.28s / 28.0 \| HBM 89% / ICI 11% | 10.35 / 2.96 ms \| 21,652 (1,353) \| 2.86s / 22.4 \| HBM 94% / ICI 6% | 2.58 ms \| 24,775 | **`DP=32/EP=32` (`+18.1%` vs `EP16`)** |
| **256** (40) | **10.14 / 2.90 ms** \| **88,383** (5,524) \| 2.83s / 90.4 \| HBM 56% / ICI 43% | 10.32 / 2.95 ms \| 86,802 (5,425) \| 2.86s / 89.5 \| HBM 78% / ICI 21% | 14.16 / 4.05 ms \| 63,256 (3,954) \| 3.91s / 65.5 \| HBM 90% / ICI 9% | 4.37 ms \| 58,618 | **`DP=32/EP=32` (`+1.8%` vs `EP16`)** |
| **512** (80) | 14.36 / 4.10 ms \| 124,762 (7,798) \| 3.99s / 128.3 \| **ICI 55%** / HBM 44% | **12.63 / 3.61 ms** \| **141,918** (8,870) \| 3.49s / 146.6 \| HBM 69% / ICI 30% | 15.84 / 4.53 ms \| 113,160 (7,072) \| 4.37s / 117.3 \| HBM 85% / ICI 14% | 5.81 ms \| 88,165 | **`2× DP=16/EP=16` (`+13.8%` vs `EP32`)** |
| **1024** (160) | 22.82 / 6.52 ms \| 157,092 (9,818) \| 6.31s / 162.4 \| **ICI 66%** / HBM 33% | **17.24 / 4.92 ms** \| **207,936** (12,996) \| 4.76s / 215.3 \| HBM 57% / ICI 41% | 19.06 / 5.45 ms \| 188,078 (11,755) \| 5.25s / 195.1 \| HBM 76% / ICI 22% | 8.72 ms \| 117,414 | **`2× DP=16/EP=16` (`+32.4%` vs `EP32`)** |
| **2048** (320) | 39.73 / 11.35 ms \| 180,415 (11,276) \| 10.94s / 187.2 \| **ICI 73%** / HBM 24% | 26.45 / 7.56 ms \| 270,959 (16,935) \| 7.28s / 281.3 \| **ICI 51%** / HBM 46% | **25.50 / 7.28 ms** \| **281,152** (17,572) \| 7.01s / 292.1 \| HBM 66% / ICI 31% | 14.57 ms \| 140,568 | **`4× DP=8/EP=8` (`+55.8%` vs `EP32`)** |
| *4096* (640) | 76.49 / 21.86 ms \| 187,415 (11,713) \| **ICI 75%** / MXU 16% / HBM 9% | 46.33 / 13.24 ms \| 309,468 (19,342) \| **ICI 57%** / HBM 27% / MXU 16% | **39.78 / 11.37 ms** \| **360,373** (22,523) \| HBM 44% / ICI 39% / MXU 18% | 26.28 ms \| 155,874 | **`4× DP=8/EP=8` (`1.92×` vs `EP32`)** |

*Key Decode Crossover Insight:* Notice that on **`DP=32/EP=32`**, exposed `2x2x4` ICI collectives cap `k=5` throughput at **~187K tok/s** (barely above `k=1`'s `173K` at `b=2048` and *already below* `k=1`'s `223K` at `b=4096`!). Meanwhile, **`4× DP=8/EP=8`** eliminates inter-host collectives and scales DSpark `k=5` cleanly to **281K tok/s (`b=2048`)** and **360K tok/s (`b=4096`, `22,523 tok/s/chip`)**!

### 2.3 Long-Context Prefill SoL (`32K, 64K, 128K` at `mnbt = 2048`, `20L CED` & `40L Full`)

In DP-attention (`DP32`, `2× DP16`, `4× DP8`), all **32 TensorCores** execute 32 prompts in parallel (`Slice tok/s = 32 × prompt_len / TTFT`); in `4× TP=8/DP=1/EP=8`, 4 hosts execute 4 prompts in parallel (`4 × prompt_len / TTFT`).

| Mode | Prompt (`Chunks`) | `DP=32/EP=32` TTFT \| Slice tok/s (`/chip`) \| Bound | `2× DP=16/EP=16` TTFT \| Slice tok/s (`/chip`) \| Bound | **`4× DP=8/EP=8` TTFT \| Slice tok/s (`/chip`) \| Bound** | `4× TP=8/DP=1/EP=8` TTFT \| Slice tok/s | **Speedup (`4× DP8` vs `EP32` / `EP16`)** |
| :--- | ---: | :--- | :--- | :--- | :--- | :---: |
| **20L CED** (`vllm`) | **32K** (16) | 1,789.9 ms \| 585,836 (36,615) \| **ICI 76.2%** / MXU 15.5% / HBM 8.1% | 1,052.9 ms \| 995,925 (62,245) \| **ICI 59.6%** / MXU 26.3% / HBM 13.7% | **786.1 ms \| 1,333,968 (83,373)** \| **ICI 45.9%** / MXU 35.3% / HBM 18.4% | 313.1 ms \| 418,635 | **`2.28×` / `1.34×`** |
| **20L CED** (`vllm`) | **64K** (32) | 3,592.6 ms \| 583,744 (36,484) \| **ICI 76.0%** / MXU 15.7% / HBM 8.1% | 2,118.6 ms \| 989,895 (61,868) \| **ICI 59.2%** / MXU 26.7% / HBM 13.7% | **1,584.9 ms \| 1,323,173 (82,698)** \| **ICI 45.5%** / MXU 35.7% / HBM 18.3% | 639.3 ms \| 410,026 | **`2.27×` / `1.34×`** |
| **20L CED** (`vllm`) | **128K** (64) | 7,237.6 ms \| 579,520 (36,220) \| **ICI 75.4%** / MXU 16.3% / HBM 8.1% | 4,289.5 ms \| 977,808 (61,113) \| **ICI 58.5%** / MXU 27.4% / HBM 13.7% | **3,222.3 ms \| 1,301,665 (81,354)** \| **ICI 44.8%** / MXU 36.5% / HBM 18.2% | 1,333.0 ms \| 393,302 | **`2.25×` / `1.33×`** |
| **40L Full** (`sglang`) | **32K** (16) | 3,593.2 ms \| 291,819 (18,239) \| **ICI 75.9%** / MXU 15.8% / HBM 8.0% | 2,119.2 ms \| 494,796 (30,925) \| **ICI 59.2%** / MXU 26.8% / HBM 13.6% | **1,585.6 ms \| 661,316 (41,332)** \| **ICI 45.5%** / MXU 35.9% / HBM 18.1% | 636.7 ms \| 205,862 | **`2.27×` / `1.34×`** |
| **40L Full** (`sglang`) | **64K** (32) | 7,206.0 ms \| 291,027 (18,189) \| **ICI 75.7%** / MXU 16.0% / HBM 8.0% | 4,258.0 ms \| 492,523 (30,783) \| **ICI 58.9%** / MXU 27.1% / HBM 13.6% | **3,190.8 ms \| 657,261 (41,079)** \| **ICI 45.2%** / MXU 36.2% / HBM 18.1% | 1,294.2 ms \| 202,550 | **`2.26×` / `1.33×`** |
| **40L Full** (`sglang`) | **128K** (64) | 14,474.5 ms \| 289,772 (18,111) \| **ICI 75.4%** / MXU 16.3% / HBM 8.0% | 8,578.4 ms \| 488,939 (30,559) \| **ICI 58.5%** / MXU 27.6% / HBM 13.5% | **6,443.9 ms \| 650,895 (40,681)** \| **ICI 44.8%** / MXU 36.7% / HBM 18.0% | 2,658.7 ms \| 197,198 | **`2.25×` / `1.33×`** |

*Peak Indexer Score Matrix (`mnbt = 2048`):* `64.0 MiB` at 32K, `128.0 MiB` at 64K, `256.0 MiB` at 128K (identical across all DP+EP layouts; exceeds 8 MiB SparseCore SPMEM, so streamed from HBM). Notice **near-linear 32K → 128K scaling (`-2.4%` throughput drop)** thanks to CSA2's `640`-key attention cap and L20's `16,384`-key hierarchical candidate cap.

### 2.4 Engine-Specific Sharding Recommendation (`vllm-torchtpu` vs `sglang-torchtpu`)

| Serving Goal on `tpu7x-16` (`2x2x4`, 4 Hosts) | Recommended Layout | Why |
| :--- | :--- | :--- |
| **Unified Serving (`vllm-torchtpu`, 20L CED + DSpark `k=5`)** | **`2× (DP=16/EP=16)`** (`2× 2x2x2`) | Best `b=512–1024 k=5` (`142K–208K tok/s`, `3.6–4.9 ms` eff. TPOT) and `b=2048 k=1` (`186K tok/s`), `1.70×` faster prefill than `DP=32/EP=32`, `8,642` 128K FP8-KV seqs, zero changes from proven `v7x-8` recipe. Switch to `DP=32/EP=32` only if SparseCore EP overlap reaches `>= 50%` OR workload is `k=1` decode-dominated at `b <= 512`. |
| **Unified Serving (`sglang-torchtpu`, 40L Full + `push_fused_moe` FP4 + DSpark `k=5`)** | **`4× (TP=8/attn_dp=8/EP=8)`** (`4× 2x2x1`) | Zero inter-host ICI, fastest 40L Full prefill (`651K–661K tok/s`), highest `b >= 2048 k=5` decode (`281K–360K tok/s`), `3,424` 128K BF16-KV seqs (`6,227` FP8-KV), local memfd Engram in 1 NUMA node per host. Also the **only** layout on which `vllm-torchtpu`'s `TPU_MOE_EP_HIER_RS` (`hierrs_tc`) arms. |
| **Disaggregated Prefill / Decode (`tpu7x-16`, 4 Hosts)** | **`2 hosts` Prefill (`2× DP=8/EP=8`) + `2 hosts` Decode (`1× DP=16/EP=16`)** | Captures `786 ms` 32K 20L TTFT (`667K tok/s` prefill on 2 hosts) + `3.6–4.9 ms` eff. TPOT (`71K–104K tok/s` decode on 2 hosts) with zero chunked-prefill TPOT inflation. |

---

## 3. Where the Time Goes: Block-Level & Compute / HBM / ICI Breakdown

Every row below sums its constituent blocks (`Role in {op, fused}`) to the exact phase total (within `0.01 ms` rounding).

### 3.1 Decode & Prefill Block Rollups Across the 3 Primary DP+EP Layouts

| Cell | Layout | **Total (ms)** | Collectives | Routed MoE | mHC (4×) | Attn Out | Attn Proj | Attn Core | MoE Perm | Shared | Indexer | Head / DSpark / Other | Compute / HBM / ICI Split |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Dec `b=512` `k=1` | `DP32/EP32` | **6.93** | **2.05** | 2.33 | 0.11 | 0.83 | 0.60 | 0.11 | 0.05 | 0.39 | 0.05 | 0.42 | C `0.6%` / **H `69.9%`** / I `29.5%` |
| Dec `b=512` `k=1` | `2× DP16/EP16` | **8.20** | 1.09 | **4.55** | 0.11 | 0.83 | 0.60 | 0.11 | 0.05 | 0.39 | 0.05 | 0.42 | C `0.5%` / **H `86.2%`** / I `13.3%` |
| Dec `b=512` `k=1` | `4× DP8/EP8` | **11.27** | 0.71 | **8.00** | 0.11 | 0.83 | 0.60 | 0.11 | 0.05 | 0.39 | 0.05 | 0.42 | C `0.4%` / **H `93.3%`** / I `6.3%` |
| Dec `b=512` `k=5` | `DP32/EP32` | **14.36** | **7.88** | 2.42 | 0.45 | 0.88 | 0.66 | 0.32 | 0.23 | 0.40 | 0.06 | 1.06 | C `1.3%` / H `43.9%` / **I `54.8%`** |
| Dec `b=512` `k=5` | `2× DP16/EP16` | **12.63** | 3.77 | **4.73** | 0.45 | 0.88 | 0.66 | 0.32 | 0.23 | 0.40 | 0.06 | 1.12 | C `1.5%` / **H `68.6%`** / I `29.9%` |
| Dec `b=512` `k=5` | `4× DP8/EP8` | **15.84** | 2.26 | **9.34** | 0.45 | 0.88 | 0.66 | 0.32 | 0.23 | 0.40 | 0.06 | 1.24 | C `1.2%` / **H `84.6%`** / I `14.3%` |
| Dec `b=2048` `k=5` | `DP32/EP32` | **39.73** | **29.18** | 2.77 | 1.73 | 1.05 | 0.88 | 1.29 | 0.92 | 0.46 | 0.10 | 1.35 | C `2.1%` / H `24.4%` / **I `73.4%`** |
| Dec `b=2048` `k=5` | `2× DP16/EP16` | **26.45** | **13.55** | 5.08 | 1.73 | 1.05 | 0.88 | 1.29 | 0.92 | 0.46 | 0.10 | 1.40 | C `2.8%` / H `45.9%` / **I `51.2%`** |
| Dec `b=2048` `k=5` | `4× DP8/EP8` | **25.50** | 7.87 | **9.69** | 1.73 | 1.05 | 0.88 | 1.29 | 0.92 | 0.46 | 0.10 | 1.51 | C `2.9%` / **H `66.2%`** / I `30.9%` |
| PF 128K 20L | `DP32/EP32` | **7,237.6** | **5,457.3** | 482.6 | 349.9 | 171.6 | 123.8 | 252.9 | 189.1 | 80.4 | 114.6 | 15.4 | C `16.5%` / H `8.1%` / **I `75.4%`** |
| PF 128K 20L | `2× DP16/EP16` | **4,289.5** | **2,509.3** | 482.6 | 349.9 | 171.6 | 123.8 | 252.9 | 189.1 | 80.4 | 114.6 | 15.4 | C `27.8%` / H `13.7%` / **I `58.5%`** |
| PF 128K 20L | `4× DP8/EP8` | **3,222.3** | **1,442.0** | 482.6 | 349.9 | 171.6 | 123.8 | 252.9 | 189.1 | 80.4 | 114.6 | 15.4 | C `37.0%` / H `18.2%` / **I `44.8%`** |
| PF 128K 40L | `DP32/EP32` | **14,474.5** | **10,914.7** | 965.1 | 699.7 | 343.2 | 246.3 | 520.7 | 378.3 | 160.9 | 220.0 | 25.7 | C `16.6%` / H `8.0%` / **I `75.4%`** |
| PF 128K 40L | `2× DP16/EP16` | **8,578.4** | **5,018.6** | 965.1 | 699.7 | 343.2 | 246.3 | 520.7 | 378.3 | 160.9 | 220.0 | 25.7 | C `28.0%` / H `13.5%` / **I `58.5%`** |
| PF 128K 40L | `4× DP8/EP8` | **6,443.9** | **2,884.1** | 965.1 | 699.7 | 343.2 | 246.3 | 520.7 | 378.3 | 160.9 | 220.0 | 25.7 | C `37.2%` / H `18.0%` / **I `44.8%`** |

*Bundled `roofline.py` CSV Rollup Check (`Role in {op, fused}`, exact match to `.raw.txt` E2E totals):*
- `v7x16_dsv41_dp32_ep32`: Prefill 32K 40L = `3,620.740 ms` (`ICI 2,728.67 ms = 75.4%`); Decode `b=512` = `7.812 ms`.
- `v7x16_dsv41_2x_dp16_ep16`: Prefill 32K 40L = `2,146.711 ms` (`ICI 1,254.64 ms = 58.4%`); Decode `b=512` = `9.156 ms`.
- `v7x16_dsv41_4x_dp8_ep8`: Prefill 32K 40L = `1,613.094 ms` (`ICI 721.03 ms = 44.7%`); Decode `b=512` = `13.380 ms`.

---

## 4. Per-Layer Latency Taxonomy & Shared-Op Cross-Check

### 4.1 Per-Layer Breakdown (Decode `1K/960`, `b = 512`, `k = 1`, `16 tok/TC`)

| Layer Kind Name & Key | Layer IDs | Count | `DP32/EP32` ms/L (All ms, %) | `2× DP16/EP16` ms/L (All ms, %) | `4× DP8/EP8` ms/L (All ms, %) | Difference vs `enc_csa2_reuse` |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| Causal Encoder CSA2 Reuse (`enc_csa2_reuse`) | 3–7, 9–13, 15–19 | 15 | 0.1627 (`2.440`, 35.2%) | 0.1943 (`2.914`, 35.5%) | 0.2711 (`4.066`, 36.1%) | Baseline reuse layer |
| Decoder CSA2 Reuse (`dec_csa2_reuse`) | 21–23, 25–27, 29–31, 33–35, 37–39 | 15 | 0.1627 (`2.440`, 35.2%) | 0.1943 (`2.914`, 35.5%) | 0.2711 (`4.066`, 36.1%) | Identical decode cost |
| Decoder CSA2 Reindex (`dec_csa2_reindex`) | 24, 28, 32, 36 | 4 | 0.1694 (`0.678`, 9.8%) | 0.2011 (`0.804`, 9.8%) | 0.2779 (`1.111`, 9.9%) | `+0.0068 ms/L` fine DSA2 reindex |
| Causal Encoder CSA2 Source (`enc_csa2_src`) | 2, 8 | 2 | 0.1700 (`0.340`, 4.9%) | 0.2017 (`0.403`, 4.9%) | 0.2785 (`0.557`, 4.9%) | `+0.0073 ms/L` `wkv` + enc `cr=2` indexer |
| Causal Encoder CSA2 Src + Engram (`enc_csa2_src_engram`) | 14 | 1 | 0.1758 (`0.176`, 2.5%) | 0.2074 (`0.207`, 2.5%) | 0.2842 (`0.284`, 2.5%) | `+0.0058 ms` Engram FP8 `wk/wv` |
| Decoder Boundary Source (`dec_csa2_src`) | 20 | 1 | 0.1705 (`0.170`, 2.5%) | 0.2021 (`0.202`, 2.5%) | 0.2789 (`0.279`, 2.5%) | `+0.0078 ms` `wkv` + L20 indexer |
| Causal Encoder SWA + Engram (`enc_swa_engram`) | 1 | 1 | 0.1674 (`0.167`, 2.4%) | 0.1990 (`0.199`, 2.4%) | 0.2758 (`0.276`, 2.4%) | SWA `W=128` + `wkv` + Engram |
| Causal Encoder SWA (`enc_swa`) | 0 | 1 | 0.1616 (`0.162`, 2.3%) | 0.1932 (`0.193`, 2.4%) | 0.2700 (`0.270`, 2.4%) | SWA `W=128` + `wkv` (no indexer) |
| Target LM Head (`head_embed`) | — | 1 | 0.3599 (`0.360`, 5.2%) | 0.3599 (`0.360`, 4.4%) | 0.3599 (`0.360`, 3.2%) | BF16 `[5120, 129280]` HBM read |
| **Total (40 Layers + LM Head)** | **0–39** | **40** | **6.933 ms (100%)** | **8.198 ms (100%)** | **11.270 ms (100%)** | Exact match to Section 2.2 |

### 4.2 Shared-Op Cross-Check vs Bundled `roofline.py` (21/21 Exact Match)

`roofline.py --selftest` passed **50/50** unit tests. Every shared MoE and `collective.py` operator across all three DP+EP topologies (`2x2x4`, `2x2x2`, `2x2x1`) matches bundled `roofline.py` to **`0.0000 ms`**:

| Shared Operator (40L Total) | Phase | `DP32/EP32` (`rpy` / model) | `2× DP16/EP16` (`rpy` / model) | `4× DP8/EP8` (`rpy` / model) | Delta |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `MoE: FFi + FFg (FP4 W4A8)` | Prefill 32K 40L (`mnbt=2048`) | `160.852` / `160.852 ms` | `160.852` / `160.852 ms` | `160.852` / `160.852 ms` | `0.0000 ms` |
| `MoE: FFo (FP4 W4A8)` | Prefill 32K 40L (`mnbt=2048`) | `80.426` / `80.426 ms` | `80.426` / `80.426 ms` | `80.426` / `80.426 ms` | `0.0000 ms` |
| `EP: Dispatch (hierarchical AG, fp8)` | Prefill 32K 40L (`mnbt=2048`) | **`853.886`** / `853.886 ms` | **`405.213`** / `405.213 ms` | **`247.986`** / `247.986 ms` | `0.0000 ms` |
| `EP: Collect (reduce-scatter, bf16)` | Prefill 32K 40L (`mnbt=2048`) | **`1,627.410`** / `1,627.410 ms` | **`736.742`** / `736.742 ms` | **`409.919`** / `409.919 ms` | `0.0000 ms` |
| `EP: Router logits (all-gather, fp32)` | Prefill 32K 40L (`mnbt=2048`) | **`247.375`** / `247.375 ms` | **`112.687`** / `112.687 ms` | **`63.120`** / `63.120 ms` | `0.0000 ms` |
| `MoE: permute + unpermute + combine` | Prefill 32K 40L (`mnbt=2048`) | `94.571` / `94.571 ms` | `94.571` / `94.571 ms` | `94.571` / `94.571 ms` | `0.0000 ms` |
| `EP: Dispatch + Collect + Router AG` | Decode `b=512` (`16 tok/TC`, 40L) | **`2.047`** / `2.047 ms` | **`1.089`** / `1.089 ms` | **`0.709`** / `0.709 ms` | `0.0000 ms` |

*(Additionally, 12/12 `v7x-8` reference parity checks on `1× (2x2x2, DP=16/EP=16)` passed within `0.18%–1.14%`.)*

---

## 5. Hand Recomputes & Hardware/Engine Sensitivity Matrix

### 5.1 Independent Executed Python Hand Recomputes (8/8 Passed)

| Check | Formula | Hand Value | Model Value | Status |
| :--- | :--- | :--- | :--- | :---: |
| Routed MoE 40L FP4 Read (`DP32/EP32`, 12 exp/TC) | `40 × 12 × 3 × 5120 × 2304 × (0.5 + 1/1024) / 3690 GB/s` | `7.93 GiB → 2.306 ms` | `7.93 GiB` | **PASS** |
| Routed MoE 40L FP4 Read (`2× DP16/EP16`, 24 exp/TC) | `40 × 24 × 3 × 5120 × 2304 × (0.5 + 1/1024) / 3690 GB/s` | `15.85 GiB → 4.612 ms` | `15.85 GiB` | **PASS** |
| Routed MoE 40L FP4 Read (`4× DP8/EP8`, 48 exp/TC) | `40 × 48 × 3 × 5120 × 2304 × (0.5 + 1/1024) / 3690 GB/s` | `31.70 GiB → 9.225 ms` | `31.70 GiB` | **PASS** |
| Largest Prefill Compute (`MoE FFi+FFg`, 40L 32K, `mnbt=2048`) | `2 × (2048×6) × 5120 × 2304 × 2 / 2307e12 × 1e3 × 40 × 16` | `160.852 ms` | `160.852 ms` (`rpy`: `160.852`) | **PASS** |
| MXU `256×256` Padding (`CSA2 QK Rope` & `DSA2 Idx WS`) | `pad256(64)/64 = 4.0×` (`42.95 vs 10.74 GFLOP/L-c`); `pad256(32)/32 = 8.0×` | `4.0×` (75% pad) & `8.0×` (87.5% pad) | `4.0×` & `8.0×` exact | **PASS** |
| W4A8 MoE Ridge `T_ep_crit` (`K=6` vs `K=8`) & `B_slice_crit` | `(2307T / 3690G) × (0.5/2) × (384/K)`; `replicas × T_ep_crit` | `K=6: 10,003.3` (`10K/20K/40K`); `K=8: 7,502.4` | `10,003.3` (`10,003/20,007/40,013`) | **PASS** |
| Inter-Topology EP Collective Scaling (40L 32K `mnbt=2048`) | `collective.py` (`HierAG FP8 + RS BF16 + RtrAG FP32`) × 640 | `EP32=2,728.7` vs `EP16=1,254.6` (`2.17×`) vs `EP8=721.0` (`3.78×`) | `2,728.7 / 1,254.6 / 721.0 ms` | **PASS** |
| Throughput Identity (`DP32/EP32`, `1K/960 b=512`, `k=5 tau=3.5`) | `tpot = 14.363 / 3.5 = 4.104 ms`; `512 / (4.104e-3)` | `124,762 tok/s` (`7,798 /chip`) | `124,762 tok/s` | **PASS** |

### 5.2 Execution, Quantization & Collective Sensitivity Sweep Across All 3 DP+EP Layouts

| Sensitivity Scenario | Dec `b=512 k=5` Slice tok/s (`EP32` / `EP16` / `EP8`) | Dec `b=2048 k=5` Slice tok/s (`EP32` / `EP16` / `EP8`) | PF 128K 20L CED TTFT ms (`EP32` / `EP16` / `EP8`) | Key Architectural Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline (`K=6`, FP8 W4A8, HierAG FP8, 3690G HBM, 100G ICI)** | `124.8K` / **`141.9K`** / `113.2K` | `180.4K` / `271.0K` / **`281.2K`** | `7,238` / `4,290` / **`3,222`** | `EP16` wins `b=512–1024 k=5`; `EP8` wins prefill & `b>=2048` |
| **Prompt `K=8` Sensitivity** (`T_ep_crit = 7,502`) | `123.8K` / **`140.7K`** / `112.4K` | `177.2K` / `266.5K` / **`276.4K`** | `7,457` / `4,509` / **`3,441`** | `-0.7% to -1.8%` decode; `+219 ms` (`+3–7%`) prefill; rankings unchanged |
| **SparseCore Async EP Overlap (50% hidden)** | **`171.9K`** / `166.9K` / `121.8K` | `285.1K` / **`364.3K`** / `332.4K` | `4,509` / `3,035` / **`2,501`** | **#1 lever:** `EP32` reclaims `b=512 k=5`; `EP16` hits `364K tok/s` |
| **Ideal Fully Overlapped EP (100% hidden floor)** | **`276.2K`** / `202.4K` / `132.0K` | **`679.4K`** / `555.6K` / `406.6K` | **`1,780`** / **`1,780`** / **`1,780`** | `EP32` sweeps every decode batch; all prefill layouts tie at `2.35M tok/s` |
| **EP Variant A: All-to-All Concurrent** *(bisection floor)* | `136.6K` / **`146.2K`** / `106.1K` | `201.7K` / **`281.3K`** / `237.9K` | `6,627` / `4,206` / **`4,204`** | **Beats HierAG+RS at `EP=32` (`+9–12%`)** where `EP/K = 5.33×`! |
| EP Variant A: All-to-All Sequential | `91.9K` / **`96.2K`** / `88.7K` | `117.4K` / `140.6K` / **`165.2K`** | `11,661` / `9,240` / **`6,821`** | `1.6×–2.1×` slower on non-wraparound 3D mesh |
| EP Flat All-Gather (FP8) | `125.6K` / **`143.0K`** / `114.0K` | `182.3K` / `274.8K` / **`286.1K`** | `7,161` / `4,218` / **`3,138`** | `+1–2%` vs HierAG (no overlap credit in analytic floor) |
| EP BF16 Dispatch Leg (vs FP8 dispatch) | `108.0K` / **`131.0K`** / `108.7K` | `147.3K` / `233.6K` / **`255.3K`** | `8,938` / `5,095` / **`3,714`** | Costs `-15–19%` on `EP32` prefill & `b=2048 k=5` |
| W4A16 MoE Fallback (BF16 MXU `1,153.5T/TC`) | `124.4K` / **`141.5K`** / `112.9K` | `171.6K` / `268.9K` / **`279.4K`** | `7,720` / `4,772` / **`3,705`** | Free at `b=512`; costs `+483 ms` (`+7–15%`) in prefill |
| VPU Block-32 Dequant (+24.3% measured v7) | `124.8K` / **`141.9K`** / `113.2K` | `178.9K` / `269.9K` / **`280.0K`** | `7,449` / `4,501` / **`3,434`** | `+211 ms` prefill; per-channel requant (+8.1%) cuts to `+70 ms` |
| Collective Launch Overhead (`13.5 µs`/call) | `107.4K` / **`119.9K`** / `98.7K` | `170.5K` / `249.1K` / **`257.7K`** | `7,307` / `4,359` / **`3,291`** | `-14–16%` at `b=512` across 129 EP calls/step |
| `1×32` MXFP4 Scales (`0.53125` vs `0.5010 B/p`) | `123.0K` / **`138.1K`** / `108.8K` | `179.5K` / `267.5K` / **`274.4K`** | `7,238` / `4,290` / **`3,222`** | `-2.4% to -3.8%` on HBM-bound `EP8` decode |
| BF16 Main KV Cache (`sglang` recipe parity) | `124.2K` / **`141.2K`** / `112.7K` | `179.3K` / `268.4K` / **`278.4K`** | `7,238` / `4,290` / **`3,222`** | `< 1%` latency delta (CSA2 caps keys at `<= 640`), halves KV pool |
| Scaling Book ICI BW (`90 GB/s` one-way, `-10%`) | `118.8K` / **`138.3K`** / `111.8K` | `168.3K` / `258.2K` / **`273.2K`** | `7,787` / `4,539` / **`3,365`** | `-7.0%` on `EP32` vs `-2.9%` on `EP8` |

---

## 6. Caveats, `serving.py --both` Model Delta & Unmodelled Terms

- **Hardware provenance & ceiling nature:** Every hardware specification is taken directly from `tpu-knowledge-base` ([Cloud TPU 7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [Ironwood Performance](https://docs.cloud.google.com/tpu/docs/ironwood-performance), [TPU System Architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm), [JAX tpu_info.py](https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py), [Scaling Book — TPUs](https://jax-ml.github.io/scaling-book/tpus/), [OpenXLA E1001](https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md)). `kernel_efficiency = 1.0`, uniform expert routing (no straggler skew), and 100% exposed collectives (which account for **44.8%–76.2%** of prefill and **6.0%–73.4%** of decode) make every baseline number an analytic upper-bound ceiling on compute/HBM and conservative upper bound on exposed ICI wait.
- **TPU v7x `32×32` `ue8m0` VPU microscaling & Tokamax FP4 constraint:** Per `precision_ladder.md` and `tokamax-fused-moe`, sub-channel block-32 scale expansion executes on the `9.0 TFLOP/s` FP32 VPU (`256.3:1` FP8-MXU:FP32-VPU ratio, measured `+24.3%` overhead on v7 silicon), and Tokamax `fused_ep_moe_v2` requires contraction blocks to be multiples of 64 rows (`default QB4 = 512`). Load-time requantization (`MOE_REQUANTIZE_BLOCK_SIZE=512` or per-channel) is mandatory to approach the W4A8 ceiling.
- **`serving.py --both` Model 1 vs Model 2 Delta (`ISL = 1024, OSL = 960`, `b = 512` slice-wide = `16 req/TC` across the 3 bundled reference configs):**
  - **`DP32_EP32` (`C=512`, 1 slice):** Model 1 (disaggregated prefill/decode) gives `TPOT = 7.814 ms` (`26.2%` ICI), `TTFT = 112.7 ms`, `52,826 out tok/s`; Model 2 (chunked-prefill fused step: `16.0 dec + 17.0 pref` tokens) gives `TPOT = 9.433 ms` (`+20.7%` TPOT, `36.6%` ICI), `TTFT = 9.4 ms`, `54,222 out tok/s` (**+2.6% throughput**).
  - **`2× DP16_EP16` (`C=256/rep`, ×2 replicas):** Model 1 gives `TPOT = 9.158 ms` (`11.9%` ICI), `TTFT = 66.5 ms`, `24,936 × 2 = 49,872 out tok/s`; Model 2 gives `TPOT = 10.014 ms` (`+9.3%` TPOT, `17.3%` ICI), `25,538 × 2 = 51,076 out tok/s` (**+2.4% throughput**).
  - **`4× DP8_EP8` (`C=128/rep`, ×4 replicas):** Model 1 gives `TPOT = 13.382 ms` (`5.3%` ICI), `TTFT = 52.9 ms`, `8,974 × 4 = 35,896 out tok/s`; Model 2 gives `TPOT = 13.962 ms` (`+4.3%` TPOT, `7.7%` ICI), `9,158 × 4 = 36,632 out tok/s` (**+2.0% throughput**).
  - *Why Model 1 vs Model 2 fits:* At `1K/960` (`ISL ≈ OSL`), chunked-prefill fusion (`Model 2`) adds only `4%–21%` TPOT inflation, whereas on `32K–128K` long-context workloads (`ISL >> OSL`), Model 2 inflates TPOT `3×–4×` — making disaggregated serving (`Model 1`, `2× DP8/EP8` prefill + `1× DP16/EP16` decode) much cleaner for latency SLOs.
- **Unmodelled runtime terms:** XLA layout/relayout copies (~7% of prefill in real TPU profiles), BF16→FP8 KV/activation quantize pass after BF16 staging writes, host Python/scheduler/prefix-router overhead, and vision encoder forward compute (vision weights are included in HBM residency; `--no-enable-multimodal` savings shown).
- **Components absent from bundled `roofline.py` (listed in `unmodelled`):** Bundled `roofline.py` has no built-in op for `CSA2` (20L causal encoder + 20L decoder cross-layer KV sharing, grouped `wo_a/wo_b`, L20 hierarchical coarse+fine candidate indexer), `SWA` (`W=128`), `mHC` (`hc_mult=4` Sinkhorn-20 4-stream residual mixing), CPU-offloaded `Engram` (`L1, L14`), `DSpark` 3L block-5 speculative verify/draft (`128` experts top-3, Markov rank 256), or the 32L `Vision Tower`. All text-path components above are explicitly modelled in `deepseek_v41_v7x16_roofline_model.py` and verified to `0.0000 ms` against bundled `roofline.py` on every shared MoE and collective op.
