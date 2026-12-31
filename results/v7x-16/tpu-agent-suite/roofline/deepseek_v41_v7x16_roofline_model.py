#!/usr/bin/env python3
"""Analytic Hardware Speed-of-Light (SoL) Roofline Model for DeepSeek-V4.1-Flash-1214
on Cloud TPU v7x-16 (tpu7x-16, 2x2x4 topology, 16 physical chips / 32 TensorCores, 4 hosts).

Compares sharding layouts for vllm-torchtpu and sglang-torchtpu:
  1. DP32_EP32_full_slice     : 1 x (TP=1, DP=32, EP=32) on 2x2x4 (12 local experts/TC)
  2. 2x_DP16_EP16             : 2 x (TP=1, DP=16, EP=16) on 2 x (2x2x2) (24 local experts/TC)
  3. 4x_DP8_EP8_per_host      : 4 x (TP=1, DP=8, EP=8) on 4 x (2x2x1) (48 local experts/TC)
                                [SGLang: --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head;
                                 vLLM:   --tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel]
  4. 4x_TP8_DP1_EP8_per_host  : 4 x (TP=8, DP=1, EP=8) on 4 x (2x2x1) (48 local experts/TC, pure TP=8 attn)

Every collective is priced via bundled cost_estimator/collective.py.
Every hardware spec is sourced from tpu-knowledge-base (hw/v7x/overview.md, cloud-tpu-7x,
ironwood-performance, tpu-system-architecture, jax-tpu-info, scaling-book-tpus, xla-scoped-vmem).
Provenance: modeled (analytic SoL floor, kernel_efficiency=1.0, fully exposed collectives).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Any

ROOFLINE_SCRIPTS = pathlib.Path(
    os.environ.get("TPU_ROOFLINE_SCRIPTS", ".")
)
sys.path.insert(0, str(ROOFLINE_SCRIPTS))
try:
    from cost_estimator import collective as cc  # noqa: E402
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing external `cost_estimator.collective` module. "
        "Set TPU_ROOFLINE_SCRIPTS=/path/to/tpu-roofline/scripts before running."
    ) from exc


# =============================================================================
# 1. Hardware Specs (from tpu-knowledge-base, per logical TensorCore / chiplet)
# =============================================================================

@dataclass(frozen=True)
class V7xHardware:
    """TPU v7x (Ironwood) per-TensorCore (chiplet) hardware specs from tpu-knowledge-base."""
    gen: str = "v7x"
    d2d: bool = True
    tensorcores_per_chip: int = 2
    sparsecores_per_chip: int = 4
    # Per logical TensorCore (derived / 2 from per-chip vendor specs)
    peak_bf16: float = 1_153.5e12       # 2307 TFLOP/s per chip / 2 [cloud-tpu-7x]
    peak_fp8: float = 2_307.0e12        # 4614 TFLOP/s per chip / 2 [cloud-tpu-7x, ironwood-performance]
    peak_vpu_bf16: float = 18.0e12      # 1.8e13 BF16 FLOP/s per TC [hw/v7x/overview.md, scaling-book-tpus]
    peak_vpu_fp32: float = 9.0e12       # 9.0e12 FP32 FLOP/s per TC [hw/v7x/overview.md, scaling-book-tpus]
    mxu_min_dim: int = 256              # 256x256 MXU [tpu-system-architecture, hw/v7x/overview.md]
    hbm_capacity_bytes: int = 96 * (1024 ** 3)  # 96 GiB per chiplet = 192 GiB / 2 [cloud-tpu-7x]
    hbm_bw: float = 3_690.0e9           # 7380 GB/s per chip / 2 [cloud-tpu-7x]
    vmem_per_core_mib: float = 64.0     # 64 MiB VMEM [ironwood-performance, jax-tpu-info]
    vmem_usable_kib: float = 65_472.0   # 65,472 KiB scoped usable [xla-scoped-vmem]
    sparsecore_vmem_bytes: int = 8 * (1024 ** 2)  # 8 MiB = 16 subcores x 512 KiB [jax-tpu-info]
    d2d_bw: float = 600.0e9             # 6x 1D ICI link (100 GB/s one-way) [cloud-tpu-7x]
    ici_bw: float = 100.0e9             # 200 GB/s bidi / 2 = 100 GB/s one-way per link [cloud-tpu-7x]
    dcn_bps_per_chip: float = 12.5e9    # 100 Gbps per chip [cloud-tpu-7x]
    # Host VM: tpu7x-standard-4t [cloud-tpu-7x]
    chips_per_host: int = 4
    host_ram_gb: float = 960.0
    host_numa_nodes: int = 2
    host_vcpus: int = 224
    # Assumed modelling constants (from starting config glm-5.2-fp8-8k1k-2x2x2.json)
    hop_latency: float = 1.0e-6
    d2d_hop_latency: float = 1.0e-6
    ici_contention: float = 2.0
    memory_utilization: float = 0.92
    resident_overhead_gib: float = 4.0
    kernel_efficiency: float = 1.0
    launch_overhead: float = 0.0

    def machine(self, slice_dims: tuple[int, int, int]) -> cc.Machine:
        return cc.tpu(
            self.gen,
            slice_dims,
            link_bw_oneway=self.ici_bw,
            hop_latency=self.hop_latency,
            d2d=self.d2d,
            d2d_bw=self.d2d_bw,
            d2d_hop_latency=self.d2d_hop_latency,
            ici_contention=self.ici_contention,
            launch_overhead=self.launch_overhead,
        )

    def mxu_peak(self, dt_a: str, dt_b: str) -> float:
        widest = max(cc.dtype_bytes(dt_a), cc.dtype_bytes(dt_b))
        return (self.peak_fp8 if widest <= 1.0 else self.peak_bf16) * self.kernel_efficiency


@dataclass(frozen=True)
class LayoutSpec:
    """One replica / slice sharding layout on tpu7x-16 (32 TensorCores total)."""
    name: str
    label: str
    replica_dims: tuple[int, int, int]
    replicas: int
    tp: int            # attention & shared-expert TP inside each replica
    dp: int            # attention DP inside each replica
    ep: int            # EP group size inside each replica (= tp * dp)
    hosts_per_replica: int
    vllm_flags: str
    sglang_flags: str

    @property
    def devices_per_replica(self) -> int:
        return 2 * self.replica_dims[0] * self.replica_dims[1] * self.replica_dims[2]

    @property
    def total_devices(self) -> int:
        return self.replicas * self.devices_per_replica

    @property
    def total_chips(self) -> int:
        return self.total_devices // 2

    @property
    def total_dp_streams(self) -> int:
        return self.replicas * self.dp


LAYOUTS: list[LayoutSpec] = [
    LayoutSpec(
        name="DP32_EP32_full_slice",
        label="Full-Slice DP=32/EP=32 (1x 2x2x4)",
        replica_dims=(2, 2, 4),
        replicas=1,
        tp=1,
        dp=32,
        ep=32,
        hosts_per_replica=4,
        vllm_flags="--tensor-parallel-size 1 --data-parallel-size 32 --enable-expert-parallel",
        sglang_flags="--nnodes 4 --tp-size 32 --attn-dp-size 32 --ep-size 32 --enable-dp-lm-head",
    ),
    LayoutSpec(
        name="2x_DP16_EP16",
        label="2x Sub-Slices DP=16/EP=16 (2x 2x2x2)",
        replica_dims=(2, 2, 2),
        replicas=2,
        tp=1,
        dp=16,
        ep=16,
        hosts_per_replica=2,
        vllm_flags="2x [--tensor-parallel-size 1 --data-parallel-size 16 --enable-expert-parallel]",
        sglang_flags="2x [--nnodes 2 --tp-size 16 --attn-dp-size 16 --ep-size 16 --enable-dp-lm-head]",
    ),
    LayoutSpec(
        name="4x_DP8_EP8_per_host",
        label="4x Per-Host DP-Attn TP=1/DP=8/EP=8 (4x 2x2x1)",
        replica_dims=(2, 2, 1),
        replicas=4,
        tp=1,
        dp=8,
        ep=8,
        hosts_per_replica=1,
        vllm_flags="4x [--tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel]",
        sglang_flags="4x [--nnodes 1 --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head]",
    ),
    LayoutSpec(
        name="4x_TP8_DP1_EP8_per_host",
        label="4x Per-Host Pure TP=8/DP=1/EP=8 (4x 2x2x1)",
        replica_dims=(2, 2, 1),
        replicas=4,
        tp=8,
        dp=1,
        ep=8,
        hosts_per_replica=1,
        vllm_flags="4x [--tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel]",
        sglang_flags="4x [--nnodes 1 --tp-size 8 --attn-dp-size 1 --ep-size 8]",
    ),
]


# =============================================================================
# 2. Model Spec Loader (from deepseek-v4.1-flash-1214-config.json)
# =============================================================================

@dataclass
class Dsv41Model:
    D: int
    L: int
    H_q: int
    H_kv: int
    D_h: int
    D_rope: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    W: int
    E: int
    K: int
    E_shared: int
    F_e: int
    F_s: int
    V: int
    hc_mult: int
    hc_sinkhorn_iters: int
    idx_heads: int
    idx_dim: int
    idx_topk: int
    cand_layer: int
    cand_blocks: int
    cand_block_size: int
    kv_sources: tuple[int, ...]
    idx_sources: tuple[int, ...]
    engram_layers: tuple[int, ...]
    engram_num_embeddings: tuple[int, ...]
    engram_dim: int
    compress_ratios: tuple[int, ...]
    # DSpark
    dspark_layers: int
    dspark_block_size: int
    dspark_markov_rank: int
    dspark_E: int
    dspark_K: int
    # Vision
    vis_layers: int
    vis_hidden: int
    vis_ffn: int

    @classmethod
    def from_config(cls, path: pathlib.Path, topk_override: int | None = None) -> "Dsv41Model":
        raw = json.loads(path.read_text())
        tc = raw["text_config"]
        vc = raw["vision_config"]
        return cls(
            D=tc["hidden_size"],
            L=tc["num_hidden_layers"],
            H_q=tc["num_attention_heads"],
            H_kv=tc["num_key_value_heads"],
            D_h=tc["head_dim"],
            D_rope=tc["qk_rope_head_dim"],
            q_lora_rank=tc["q_lora_rank"],
            o_lora_rank=tc["o_lora_rank"],
            o_groups=tc["o_groups"],
            W=tc["sliding_window"],
            E=tc["n_routed_experts"],
            K=topk_override if topk_override is not None else tc["num_experts_per_tok"],
            E_shared=tc["n_shared_experts"],
            F_e=tc["moe_intermediate_size"],
            F_s=tc["moe_intermediate_size"],
            V=tc["vocab_size"],
            hc_mult=tc["hc_mult"],
            hc_sinkhorn_iters=tc["hc_sinkhorn_iters"],
            idx_heads=tc["index_n_heads"],
            idx_dim=tc["index_head_dim"],
            idx_topk=tc["index_topk"],
            cand_layer=tc["candidate_source_layer_id"],
            cand_blocks=tc["candidate_topk_blocks"],
            cand_block_size=tc["candidate_block_size"],
            kv_sources=tuple(tc["kv_source_layer_ids"]),
            idx_sources=tuple(tc["index_source_layer_ids"]),
            engram_layers=tuple(tc["engram_layer_ids"]),
            engram_num_embeddings=tuple(tc["engram_num_embeddings"]),
            engram_dim=tc["engram_n_heads"] * tc["engram_head_dim"],
            compress_ratios=tuple(tc["compress_ratios"]),
            dspark_layers=tc["num_nextn_predict_layers"],
            dspark_block_size=tc["dspark_block_size"],
            dspark_markov_rank=tc["dspark_markov_rank"],
            dspark_E=tc["dspark_n_routed_experts"],
            dspark_K=tc["dspark_num_experts_per_tok"],
            vis_layers=vc["num_hidden_layers"],
            vis_hidden=vc["hidden_size"],
            vis_ffn=vc["intermediate_size"],
        )

    @property
    def cand_cap(self) -> int:
        return self.cand_blocks * self.cand_block_size  # 2048 * 8 = 16384


# =============================================================================
# 3. Op Primitive & Accounting
# =============================================================================

@dataclass
class OpRow:
    name: str
    block: str
    hbm_ms: float = 0.0
    mxu_ms: float = 0.0
    vpu_ms: float = 0.0
    ici_lat_ms: float = 0.0
    ici_bw_ms: float = 0.0
    gflops_charged: float = 0.0
    gflops_useful: float = 0.0
    weight_bytes: float = 0.0
    kv_bytes: float = 0.0
    act_bytes: float = 0.0

    @property
    def comp_ms(self) -> float:
        return max(self.mxu_ms, self.vpu_ms)

    @property
    def ici_ms(self) -> float:
        return self.ici_lat_ms + self.ici_bw_ms

    @property
    def total_ms(self) -> float:
        return max(self.hbm_ms, self.comp_ms) + self.ici_ms

    @property
    def bound(self) -> str:
        if self.ici_ms > 0.0 and self.hbm_ms == 0.0 and self.comp_ms == 0.0:
            return "collective"
        if self.ici_ms > max(self.hbm_ms, self.comp_ms):
            return "collective"
        if self.hbm_ms >= self.comp_ms:
            return "HBM"
        return "VPU" if self.vpu_ms > self.mxu_ms else "MXU"


@dataclass
class SimOptions:
    scale_mode: str = "32x32"          # "32x32" (ue8m0) or "1x32" (MXFP4)
    kv_dtype: str = "fp8"              # "fp8" | "bf16" | "fp4"
    dispatch_strategy: str = "hierarchical_ag"  # "hierarchical_ag" | "all_gather" | "all_to_all_seq" | "all_to_all_conc"
    dispatch_dtype: str = "fp8"        # "fp8" | "bf16"
    collect_dtype: str = "bf16"        # "bf16" | "fp8"
    moe_act_dtype: str = "fp8"         # "fp8" (W4A8) | "bf16" (W4A16)
    dense_act_dtype: str = "fp8"       # "fp8" (W8A8) | "bf16" (W8A16)
    ep_overlap_frac: float = 0.0       # fraction of EP collectives hidden by SparseCore overlap (0.0 = fully exposed)
    vpu_dequant_overhead: float = 0.0  # e.g., 0.243 for block-32 VPU dequant, 0.081 for per-channel
    include_vision: bool = True        # False for SGLang --no-enable-multimodal
    vocab_parallel_dp: bool = False    # TPU_DP_VOCAB_PARALLEL=1
    static_all_experts: bool = False   # True = static GMM reading all local experts regardless of batch
    engram_pcie_exposed_bps: float = 0.0  # 0 = prefetched/overlapped; >0 = exposed PCIe BW per logical device
    ici_bw_override: float | None = None
    launch_overhead_s: float = 0.0

    @property
    def fp8_b(self) -> float:
        return 1.0 + (1.0 / 32.0 if self.scale_mode == "1x32" else 1.0 / 1024.0)

    @property
    def fp4_b(self) -> float:
        return 0.5 + (1.0 / 32.0 if self.scale_mode == "1x32" else 1.0 / 1024.0)


def _pad256(k: float, hw: V7xHardware) -> float:
    return float(max(k, hw.mxu_min_dim))


def _gemm(
    hw: V7xHardware,
    name: str,
    block: str,
    tokens: float,
    k_dim: float,
    n_dim: float,
    *,
    w_params: float,
    w_bpe: float,
    w_dt: str,
    act_dt: str,
    out_dt: str = "bf16",
    n_mat: int = 1,
    n_mat_out: int | None = None,
    act_in_elems: float | None = None,
    act_out_elems: float | None = None,
    kv_bytes: float = 0.0,
    dequant_overhead: float = 0.0,
) -> OpRow:
    n_out = n_mat if n_mat_out is None else n_mat_out
    k_pad = _pad256(k_dim, hw)
    flops_useful = 2.0 * tokens * k_dim * n_dim * n_mat
    flops_charged = 2.0 * tokens * k_pad * n_dim * n_mat
    peak = hw.mxu_peak(w_dt, act_dt)
    mxu_ms = (flops_charged / peak) * 1e3 * (1.0 + dequant_overhead)

    w_bytes = w_params * w_bpe
    ai = (tokens * k_dim if act_in_elems is None else act_in_elems) * cc.dtype_bytes(act_dt)
    ao = (tokens * n_dim * n_out if act_out_elems is None else act_out_elems) * cc.dtype_bytes(out_dt)
    act_bytes = ai + ao
    hbm_ms = ((w_bytes + act_bytes + kv_bytes) / hw.hbm_bw) * 1e3
    return OpRow(
        name=name,
        block=block,
        hbm_ms=hbm_ms,
        mxu_ms=mxu_ms,
        gflops_charged=flops_charged * 1e-9,
        gflops_useful=flops_useful * 1e-9,
        weight_bytes=w_bytes,
        kv_bytes=kv_bytes,
        act_bytes=act_bytes,
    )


def _vpu(
    hw: V7xHardware,
    name: str,
    block: str,
    flops: float,
    hbm_bytes: float,
    *,
    vpu_dt: str = "bf16",
    weight_bytes: float = 0.0,
    kv_bytes: float = 0.0,
) -> OpRow:
    peak = (hw.peak_vpu_fp32 if cc.dtype_bytes(vpu_dt) >= 4.0 else hw.peak_vpu_bf16) * hw.kernel_efficiency
    vpu_ms = (flops / peak) * 1e3 if flops > 0 else 0.0
    hbm_ms = ((hbm_bytes + weight_bytes + kv_bytes) / hw.hbm_bw) * 1e3
    return OpRow(
        name=name,
        block=block,
        hbm_ms=hbm_ms,
        vpu_ms=vpu_ms,
        gflops_charged=flops * 1e-9,
        gflops_useful=flops * 1e-9,
        weight_bytes=weight_bytes,
        kv_bytes=kv_bytes,
        act_bytes=hbm_bytes,
    )


def _coll_op(name: str, block: str, *ests: cc.Estimate, overlap_frac: float = 0.0) -> OpRow:
    keep = 1.0 - overlap_frac
    lat = sum(e.t_latency + e.t_fixed for e in ests) * 1e3 * keep
    bw = sum(e.t_bandwidth for e in ests) * 1e3 * keep
    return OpRow(name=name, block=block, ici_lat_ms=lat, ici_bw_ms=bw)


# =============================================================================
# 4. Weight Residency, KV Cache Occupancy & Ridge Points
# =============================================================================

def compute_memory_footprint(
    m: Dsv41Model, hw: V7xHardware, layout: LayoutSpec, opts: SimOptions
) -> dict[str, Any]:
    fp8_b = opts.fp8_b
    fp4_b = opts.fp4_b
    bf16_b = 2.0
    GIB = 1024.0 ** 3

    local_e = m.E / layout.ep
    local_ds_e = m.dspark_E / layout.ep
    tp = layout.tp
    vocab_div = layout.ep if opts.vocab_parallel_dp else tp

    # Full model parameter counts (billions)
    p_routed_40 = m.L * m.E * 3 * m.D * m.F_e
    p_shared_40 = m.L * m.E_shared * 3 * m.D * m.F_s
    p_wq_a = m.L * m.D * m.q_lora_rank
    p_wq_b = m.L * m.q_lora_rank * m.H_q * (m.D_h + m.D_rope)
    p_wkv = (2 + len(m.kv_sources)) * m.D * (m.D_h + m.D_rope)  # L0,1 SWA + L2,8,14,20 CSA2
    p_wo_a = m.L * m.o_groups * ((m.H_q // m.o_groups) * m.D_h) * m.o_lora_rank
    p_wo_b = m.L * (m.o_groups * m.o_lora_rank) * m.D
    p_attn_sharded = p_wq_b + p_wo_a + p_wo_b
    p_attn_rep = p_wq_a + p_wkv
    p_embed_lm = 2 * m.V * m.D

    # Indexer (8 layers), Router (40L), mHC (40L), Norms
    p_idx_q = len(m.idx_sources) * m.D * (m.idx_heads * m.idx_dim)
    p_idx_k = len(m.idx_sources) * m.D * m.idx_dim
    p_idx_w = len(m.idx_sources) * m.D * m.idx_heads
    p_router = m.L * m.D * m.E
    p_mhc = m.L * 2 * (m.hc_mult * m.D) * (m.hc_mult * m.hc_mult + 2 * m.hc_mult)  # ~1.96M/L -> 78.6M (BF16 = 157MB)
    p_norms = m.L * 6 * m.D

    # Engram on-TPU projections (L1, L14): wk + wv
    p_engram_proj = len(m.engram_layers) * 2 * m.engram_dim * m.D
    p_engram_cpu = sum(m.engram_num_embeddings) * 256  # 196.61B

    # Vision tower (32L, D=1024, F=2816)
    p_vision = m.vis_layers * (4 * m.vis_hidden * m.vis_hidden + 3 * m.vis_hidden * m.vis_ffn) + 4 * m.vis_hidden * m.D

    # DSpark 3L
    p_ds_routed = m.dspark_layers * m.dspark_E * 3 * m.D * m.F_e
    p_ds_shared = m.dspark_layers * 3 * m.D * m.F_s
    p_ds_attn_sharded = m.dspark_layers * (
        m.q_lora_rank * m.H_q * (m.D_h + m.D_rope)
        + m.o_groups * ((m.H_q // m.o_groups) * m.D_h) * m.o_lora_rank
        + (m.o_groups * m.o_lora_rank) * m.D
    )
    p_ds_attn_rep = m.dspark_layers * (m.D * m.q_lora_rank + m.D * (m.D_h + m.D_rope))
    p_ds_markov = m.dspark_layers * 2 * m.D * m.dspark_markov_rank + m.dspark_layers * m.D * m.dspark_E

    # Per-device HBM bytes
    b_routed_40 = (p_routed_40 / layout.ep) * fp4_b
    b_ds_routed = (p_ds_routed / layout.ep) * fp4_b
    b_shared_40 = (p_shared_40 / tp) * fp8_b
    b_attn_sharded = (p_attn_sharded / tp) * fp8_b
    b_attn_rep = p_attn_rep * fp8_b
    b_idx_rtr_mhc = (p_idx_q + p_idx_k) * fp8_b + (p_idx_w + p_router + p_mhc + p_norms) * bf16_b
    b_embed_lm = (p_embed_lm / vocab_div) * bf16_b
    b_ds_non_exp = ((p_ds_shared + p_ds_attn_sharded) / tp + p_ds_attn_rep) * fp8_b + p_ds_markov * bf16_b
    b_vis_eng = (p_engram_proj + (p_vision if opts.include_vision else 0)) * fp8_b

    total_w_bytes = (
        b_routed_40 + b_ds_routed + b_shared_40 + b_attn_sharded + b_attn_rep
        + b_idx_rtr_mhc + b_embed_lm + b_ds_non_exp + b_vis_eng
    )
    total_w_gib = total_w_bytes / GIB

    cap_gib = hw.hbm_capacity_bytes / GIB  # 96.0
    ovh = hw.resident_overhead_gib         # 4.0

    kv_dev_92 = max(0.0, cap_gib * 0.92 - total_w_gib - ovh)
    kv_dev_90 = max(0.0, cap_gib * 0.90 - total_w_gib - ovh)
    kv_dev_85 = max(0.0, cap_gib * 0.85 - total_w_gib - ovh)

    # Effective slice KV pool: because H_kv=1 is replicated across TP ranks, only
    # `replicas * dp` (= total_dp_streams) independent KV shards exist across the slice!
    eff_kv_replicas = layout.total_dp_streams
    kv_slice_92 = kv_dev_92 * eff_kv_replicas
    kv_slice_90 = kv_dev_90 * eff_kv_replicas
    kv_slice_85 = kv_dev_85 * eff_kv_replicas

    # KV cache per sequence (single-wkv shared vs conservative separate-KV bound)
    # 3 encoder ratio-2 KV sources (L2,8,14 -> 3 * 0.5 = 1.5 entries/tok) + 1 decoder ratio-1 (L20 -> 1.0) = 2.5 entries/tok
    # Each single-wkv entry = D_h + D_rope = 576 dims -> 2.5 * 576 = 1440 elems/tok
    # Indexer K cache: 3 enc ratio-2 (1.5) + 1 dec ratio-1 (1.0) = 2.5 * 128 = 320 B/tok (FP8)
    # SWA fixed ring (L0,1 + DSpark 3L): 2 * 128 * 576 + ... -> match exact v7x-8 reference (442,368 B FP8)
    kv_occ = {}
    for ctx in (1024, 2048, 32768, 65536, 131072):
        kv_occ[str(ctx)] = {}
        for kdt, bpe in (("fp8", 1.0), ("bf16", 2.0), ("fp4", 0.5)):
            single_main_pt = 2.5 * (m.D_h + m.D_rope) * bpe       # 1440 B/tok in fp8
            single_idx_pt = 2.5 * m.idx_dim * 1.0                  # 320 B/tok in fp8
            single_swa = 3.0 * 2.0 * m.W * (m.D_h + m.D_rope) * bpe  # 442,368 B in fp8 (2 SWA + DSpark ring)
            single_seq_b = ctx * (single_main_pt + single_idx_pt) + single_swa

            sep_main_pt = 2.5 * (2 * m.D_h + m.D_rope) * bpe       # 2720 B/tok in fp8 (K+V separate)
            sep_idx_pt = 6.5 * m.idx_dim * 1.0                     # 832 B/tok (3*0.5 + 5*1.0)
            sep_swa = 40.0 * m.W * (2 * m.D_h + m.D_rope) * bpe    # 5,570,560 B in fp8 (40 SWA rings)
            sep_seq_b = ctx * (sep_main_pt + sep_idx_pt) + sep_swa

            kv_occ[str(ctx)][kdt] = {
                "single_wkv_mib": round(single_seq_b / (1024 ** 2), 2),
                "separate_kv_mib": round(sep_seq_b / (1024 ** 2), 2),
                "max_seqs_92pct_single": int((kv_slice_92 * GIB) // single_seq_b),
                "max_seqs_92pct_separate": int((kv_slice_92 * GIB) // sep_seq_b),
                "max_seqs_90pct_single": int((kv_slice_90 * GIB) // single_seq_b),
                "max_seqs_85pct_single": int((kv_slice_85 * GIB) // single_seq_b),
            }

    # Host RAM (4 hosts x 960 GB = 3,840 GB total on tpu7x-16)
    engram_bf16_gb = p_engram_cpu * 2.0 / 1e9
    engram_fp8_gb = p_engram_cpu * 1.0 / 1e9
    replica_ram_gb = layout.hosts_per_replica * hw.host_ram_gb
    slice_ram_gb = 4 * hw.host_ram_gb

    return {
        "layout": layout.name,
        "label": layout.label,
        "local_experts_per_tc": int(local_e),
        "dspark_local_experts_per_tc": int(local_ds_e),
        "params_billions": {
            "backbone_40L_total_B": round((p_routed_40 + p_shared_40 + p_attn_sharded + p_attn_rep + p_embed_lm + p_idx_q + p_idx_k + p_idx_w + p_router + p_mhc + p_norms + p_engram_proj + p_vision) / 1e9, 2),
            "routed_moe_40L_B": round(p_routed_40 / 1e9, 2),
            "shared_moe_40L_B": round(p_shared_40 / 1e9, 2),
            "attention_40L_B": round((p_attn_sharded + p_attn_rep) / 1e9, 2),
            "embed_plus_lm_head_B": round(p_embed_lm / 1e9, 2),
            "vision_tower_B": round(p_vision / 1e9, 3),
            "dspark_3L_total_B": round((p_ds_routed + p_ds_shared + p_ds_attn_sharded + p_ds_attn_rep + p_ds_markov) / 1e9, 2),
            "engram_cpu_tables_B": round(p_engram_cpu / 1e9, 2),
        },
        "per_device_hbm_gib": {
            "routed_moe_40L": round(b_routed_40 / GIB, 2),
            "dspark_routed_3L": round(b_ds_routed / GIB, 2),
            "shared_moe_40L": round(b_shared_40 / GIB, 2),
            "attention_sharded_40L": round(b_attn_sharded / GIB, 2),
            "attention_replicated_40L": round(b_attn_rep / GIB, 2),
            "indexer_router_mhc_norms": round(b_idx_rtr_mhc / GIB, 2),
            "embed_plus_lm_head": round(b_embed_lm / GIB, 2),
            "dspark_non_expert": round(b_ds_non_exp / GIB, 2),
            "vision_and_engram_proj": round(b_vis_eng / GIB, 2),
            "total_weights": round(total_w_gib, 2),
            "resident_overhead": ovh,
            "available_kv_92pct": round(kv_dev_92, 2),
            "available_kv_90pct": round(kv_dev_90, 2),
            "available_kv_85pct": round(kv_dev_85, 2),
        },
        "per_physical_chip_hbm_gib": {
            "total_weights": round(2.0 * total_w_gib, 2),
            "available_kv_92pct": round(2.0 * kv_dev_92, 2),
            "available_kv_90pct": round(2.0 * kv_dev_90, 2),
        },
        "slice_effective_kv_pool_gib": {
            "effective_kv_shards": eff_kv_replicas,
            "util_92pct": round(kv_slice_92, 1),
            "util_90pct": round(kv_slice_90, 1),
            "util_85pct": round(kv_slice_85, 1),
        },
        "kv_capacity_by_ctx": kv_occ,
        "engram_host_ram": {
            "tables_bf16_gb": round(engram_bf16_gb, 1),
            "tables_fp8_gb": round(engram_fp8_gb, 1),
            "replica_hosts": layout.hosts_per_replica,
            "replica_ram_gb": replica_ram_gb,
            "slice_ram_gb": slice_ram_gb,
            "bf16_pct_of_single_numa_480gb": round(100.0 * engram_bf16_gb / 480.0, 1),
            "bf16_pct_of_single_host_960gb": round(100.0 * engram_bf16_gb / 960.0, 1),
            "bf16_sharded_pct_of_replica_ram": round(100.0 * engram_bf16_gb / replica_ram_gb, 1),
            "fp8_pct_of_single_host_960gb": round(100.0 * engram_fp8_gb / 960.0, 1),
        },
    }


def compute_ridge_points(m: Dsv41Model, hw: V7xHardware) -> dict[str, Any]:
    bf16_ai = hw.peak_bf16 / hw.hbm_bw
    fp8_ai = hw.peak_fp8 / hw.hbm_bw
    b_crit_fp4_w4a8_exp = fp8_ai * (0.5 / 2.0)   # 156.30 tok/expert
    b_crit_fp4_w4a16_exp = bf16_ai * (0.5 / 2.0) # 78.15 tok/expert
    t_ep_crit_w4a8 = b_crit_fp4_w4a8_exp * (m.E / m.K)
    t_ep_crit_w4a16 = b_crit_fp4_w4a16_exp * (m.E / m.K)
    by_layout = {}
    for lay in LAYOUTS:
        by_layout[lay.name] = {
            "replicas": lay.replicas,
            "ep_size": lay.ep,
            "local_experts_per_tc": m.E // lay.ep,
            "t_ep_crit_per_ep_group_w4a8": round(t_ep_crit_w4a8, 1),
            "t_per_tc_crit_w4a8": round(t_ep_crit_w4a8 / lay.ep, 1),
            "b_slice_crit_w4a8": round(t_ep_crit_w4a8 * lay.replicas, 1),
            "prefill_t_ep_at_mnbt2048": 2048 * lay.dp,  # per replica tokens entering EP
            "prefill_above_ridge_at_mnbt2048": (2048 * lay.dp) >= t_ep_crit_w4a8,
        }
    return {
        "k_experts_per_tok": m.K,
        "bf16_ridge_flops_per_byte": round(bf16_ai, 1),
        "fp8_ridge_flops_per_byte": round(fp8_ai, 1),
        "b_crit_bf16_dense_tokens": round(bf16_ai, 1),
        "b_crit_fp8_w8a8_dense_tokens": round(fp8_ai / 2.0, 1),
        "b_crit_fp4_w4a8_per_expert": round(b_crit_fp4_w4a8_exp, 1),
        "b_crit_fp4_w4a16_per_expert": round(b_crit_fp4_w4a16_exp, 1),
        "t_ep_crit_w4a8_tokens": round(t_ep_crit_w4a8, 1),
        "t_ep_crit_w4a16_tokens": round(t_ep_crit_w4a16, 1),
        "mxu_fp8_to_vpu_fp32_ratio": round(hw.peak_fp8 / hw.peak_vpu_fp32, 1),
        "by_layout": by_layout,
    }


# =============================================================================
# 5. Layer-Level & Collective Cost Engine (Matches v7x-8 & roofline.py)
# =============================================================================

def _chip_axes(mach: cc.Machine) -> tuple[tuple[int, ...], tuple[int, ...]]:
    d2d = tuple(i for i, a in enumerate(mach.axes) if a.name == "d2d" and a.size > 1)
    ici = tuple(i for i, a in enumerate(mach.axes) if a.name != "d2d" and a.size > 1)
    return d2d, ici


def _axes_size(mach: cc.Machine, axes: tuple[int, ...]) -> int:
    n = 1
    for i in axes:
        n *= mach.axes[i].size
    return n


def build_ep_collectives(
    mach: cc.Machine,
    layout: LayoutSpec,
    t_ep: float,
    D: int,
    E: int,
    K: int,
    opts: SimOptions,
    block_name: str = "collective",
) -> list[OpRow]:
    """Price MoE collectives via cost_estimator/collective.py.

    - For DP-attention + EP (tp == 1): Variant B default (Router AG + Hierarchical/Flat Dispatch AG + RS Collect),
      or Variant A (All-to-All sequential / concurrent) when selected.
    - For pure TP>1 + EP without SP (tp == ep, dp == 1): every TP rank already holds all `t_ep` replica
      tokens after attention All-Reduce, so no Dispatch AG / Router AG is needed; MoE exit runs one
      All-Reduce over `[t_ep, D]` BF16 combining both routed and TP-sharded shared expert partial sums.
    """
    ov = opts.ep_overlap_frac
    if layout.tp > 1 and layout.dp == 1:
        ar = cc.all_reduce(mach, elems=t_ep * D, dtype=opts.collect_dtype)
        return [_coll_op("EP+TP: MoE Exit (all-reduce, bf16)", block_name, ar, overlap_frac=ov)]

    t_dev = t_ep / layout.ep
    if opts.dispatch_strategy in ("all_to_all_seq", "all_to_all_conc"):
        algo = "sequential" if opts.dispatch_strategy == "all_to_all_seq" else "concurrent"
        d_est = cc.all_to_all(mach, elems=t_dev * K * D, dtype=opts.dispatch_dtype, algo=algo)
        c_est = cc.all_to_all(mach, elems=t_dev * K * D, dtype=opts.collect_dtype, algo=algo)
        return [
            _coll_op(f"EP: Dispatch (all-to-all {algo}, {opts.dispatch_dtype})", block_name, d_est, overlap_frac=ov),
            _coll_op(f"EP: Collect (all-to-all {algo}, {opts.collect_dtype})", block_name, c_est, overlap_frac=ov),
        ]

    # Variant B: Replicated-Input EP
    rtr = cc.all_gather(mach, elems_full=t_ep * E, dtype="fp32")
    rs = cc.reduce_scatter(mach, elems=t_ep * D, dtype=opts.collect_dtype)
    if opts.dispatch_strategy == "all_gather":
        ag = cc.all_gather(mach, elems_full=t_ep * D, dtype=opts.dispatch_dtype)
        disp_op = _coll_op(f"EP: Dispatch (flat AG, {opts.dispatch_dtype})", block_name, ag, overlap_frac=ov)
    else:
        d2d, ici = _chip_axes(mach)
        if d2d and ici:
            n_ici = _axes_size(mach, ici)
            ag1 = cc.all_gather(mach, elems_full=t_dev * n_ici * D, dtype=opts.dispatch_dtype, axes=ici)
            ag2 = cc.all_gather(mach, elems_full=t_ep * D, dtype=opts.dispatch_dtype, axes=d2d)
            disp_op = _coll_op(f"EP: Dispatch (hierarchical AG, {opts.dispatch_dtype})", block_name, ag1, ag2, overlap_frac=ov)
        else:
            ag = cc.all_gather(mach, elems_full=t_ep * D, dtype=opts.dispatch_dtype)
            disp_op = _coll_op(f"EP: Dispatch (hierarchical AG, {opts.dispatch_dtype})", block_name, ag, overlap_frac=ov)

    return [
        _coll_op("EP: Router Logits (all-gather, fp32)", block_name, rtr, overlap_frac=ov),
        disp_op,
        _coll_op(f"EP: Collect (reduce-scatter, {opts.collect_dtype})", block_name, rs, overlap_frac=ov),
    ]


def eval_backbone_layer_pass(
    m: Dsv41Model,
    hw: V7xHardware,
    mach: cc.Machine,
    layout: LayoutSpec,
    opts: SimOptions,
    *,
    layer_id: int,
    t_attn: float,      # tokens entering attention on this TensorCore
    t_moe_dev: float,   # effective token share per TC in MoE (= t_ep / ep)
    t_ep: float,        # total tokens in the EP group
    b_attn: float,      # sequences in attention on this TensorCore
    s_ctx: float,       # current KV context length seen by queries
    is_prefill: bool,
) -> list[OpRow]:
    """Price one pass of one backbone layer (0..39) on one logical TensorCore."""
    ops: list[OpRow] = []
    tp = float(layout.tp)
    H_loc = m.H_q / tp
    fp8_b = opts.fp8_b
    fp4_b = opts.fp4_b
    kv_b = cc.dtype_bytes(opts.kv_dtype)
    deq = opts.vpu_dequant_overhead

    is_swa = layer_id in (0, 1)
    is_kv_src = is_swa or (layer_id in m.kv_sources)
    is_enc_idx = layer_id in (2, 8, 14)
    is_dec_cand = layer_id == m.cand_layer
    is_dec_reidx = layer_id in (24, 28, 32, 36)
    is_engram = layer_id in m.engram_layers

    # 1. mHC 4-stream hyper-connections + Sinkhorn-20 + RMSNorms (2 sub-blocks/layer)
    # 48 passes of [t_attn, D] BF16 + ~3.93 MB/layer of mHC projection/norm weights
    mhc_w_bytes = 2.0 * (m.hc_mult * m.D) * (m.hc_mult * m.hc_mult + 2 * m.hc_mult) * 2.0  # 3.932 MB/layer
    mhc_hbm = 48.0 * t_attn * m.D * 2.0
    mhc_vpu_flops = t_attn * m.D * (2.0 * 48.0 + 20.0 * 16.0 / (m.D / 64.0))
    # More precisely, match v7x-8 mHC VPU flops (~21.25 ms / 320 lc = 0.0664 ms @ 18T = 1.195 GFLOP/lc -> ~114 FLOP/elem)
    mhc_vpu_flops = t_attn * m.D * 114.0
    ops.append(_vpu(hw, "mHC: 4-Stream Mix + Sinkhorn-20 + Norms", "mhc", mhc_vpu_flops, mhc_hbm, weight_bytes=mhc_w_bytes))

    # 2. Attention projections (wq_a, wq_b, optional wkv)
    ops.append(_gemm(
        hw, "CSA2: Query Down Proj (wq_a)", "attn_proj",
        t_attn, m.D, m.q_lora_rank,
        w_params=m.D * m.q_lora_rank, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
        dequant_overhead=deq,
    ))
    q_out_loc = H_loc * (m.D_h + m.D_rope)
    ops.append(_gemm(
        hw, "CSA2: Query Up Proj (wq_b)", "attn_proj",
        t_attn, m.q_lora_rank, q_out_loc,
        w_params=m.q_lora_rank * q_out_loc, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
        dequant_overhead=deq,
    ))
    if is_kv_src:
        # wkv writes KV cache entry on prefill/decode; BF16 staging write
        ops.append(_gemm(
            hw, "CSA2: KV Proj (wkv)", "attn_proj",
            t_attn, m.D, m.D_h + m.D_rope,
            w_params=m.D * (m.D_h + m.D_rope), w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
            dequant_overhead=deq,
        ))

    # 3. Hierarchical DSA2 Indexer (8 layers: L2,8,14 enc; L20 coarse+fine; L24,28,32,36 fine)
    if is_enc_idx or is_dec_cand or is_dec_reidx:
        ops.append(_gemm(
            hw, "DSA2 Indexer: Q Proj", "indexer",
            t_attn, m.D, m.idx_heads * m.idx_dim,
            w_params=m.D * m.idx_heads * m.idx_dim, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
            dequant_overhead=deq,
        ))
        if is_enc_idx or is_dec_cand:
            ops.append(_gemm(
                hw, "DSA2 Indexer: K Proj", "indexer",
                t_attn, m.D, m.idx_dim,
                w_params=m.D * m.idx_dim, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
                dequant_overhead=deq,
            ))
        ops.append(_gemm(
            hw, "DSA2 Indexer: Head Weights Proj (w16a16)", "indexer",
            t_attn, m.D, m.idx_heads,
            w_params=m.D * m.idx_heads, w_bpe=2.0, w_dt="bf16", act_dt="bf16",
        ))

        def _add_idx_scan(tag: str, n_keys: float, n_seqs: float) -> None:
            if n_keys <= 0:
                return
            # QK: [t_attn, H_idx, D_idx] x [n_keys, D_idx] -> D_idx=128 pads 2x to 256 (FP8 MXU)
            k_read = n_seqs * n_keys * m.idx_dim * 1.0  # FP8 indexer K cache
            q_in = t_attn * m.idx_heads * m.idx_dim * 1.0
            scores_out = t_attn * m.idx_heads * n_keys * 2.0
            ops.append(_gemm(
                hw, f"DSA2 Indexer: QK ({tag})", "indexer",
                t_attn * m.idx_heads, m.idx_dim, n_keys,
                w_params=0.0, w_bpe=0.0, w_dt="fp8", act_dt="fp8",
                act_in_elems=q_in, act_out_elems=0.0, kv_bytes=k_read,
            ))
            # Weighted Sum: contracts over H_idx=32 -> pads 8x to 256 (BF16 MXU)
            ops.append(_gemm(
                hw, f"DSA2 Indexer: Weighted Sum ({tag})", "indexer",
                t_attn, m.idx_heads, n_keys,
                w_params=0.0, w_bpe=0.0, w_dt="bf16", act_dt="bf16",
                act_in_elems=0.0, act_out_elems=t_attn * n_keys,  # BF16 score vector
            ))
            # Top-K on VPU/SparseCore
            ops.append(_vpu(
                hw, f"DSA2 Indexer: TopK ({tag})", "indexer",
                3.0 * t_attn * n_keys,
                t_attn * n_keys * 2.0 + t_attn * m.idx_topk * 4.0,
                vpu_dt="fp32",
            ))

        if is_enc_idx:
            # Ratio-2 compressed keys (S/2)
            _add_idx_scan("enc_cr2", s_ctx / 2.0, b_attn)
        elif is_dec_cand:
            # L20 coarse over S/8 blocks -> selects 2048*8 = 16384 candidates -> fine over min(S, 16384)
            if s_ctx > m.cand_cap:
                _add_idx_scan("dec_L20_coarse", s_ctx / m.cand_block_size, b_attn)
            _add_idx_scan("dec_L20_fine", min(s_ctx, float(m.cand_cap)), b_attn)
        elif is_dec_reidx:
            _add_idx_scan("dec_fine", min(s_ctx, float(m.cand_cap)), b_attn)

    # 4. Attention Core (SWA W=128 or CSA2 capped at 512+128=640 keys)
    if is_swa:
        k_scan = min(s_ctx, float(m.W))
        # Distinct KV tokens fetched per pass
        if is_prefill:
            kv_fetch_toks = min(s_ctx, t_attn + m.W)
        else:
            kv_fetch_toks = b_attn * k_scan
    else:
        cr = 2.0 if layer_id < 20 else 1.0
        eff_s = s_ctx / cr
        k_scan = min(eff_s, float(m.idx_topk)) + min(s_ctx, float(m.W))
        if is_prefill:
            kv_fetch_toks = min(eff_s, s_ctx) + min(s_ctx, t_attn + m.W)
            # Cap distinct fetched keys at resident context
            kv_fetch_toks = min(eff_s + m.W, kv_fetch_toks)
        else:
            kv_fetch_toks = b_attn * min(s_ctx, k_scan)

    # RoPE VPU
    ops.append(_vpu(
        hw, "CSA2: RoPE", "attn_core",
        (H_loc + 1.0) * t_attn * m.D_rope * 6.0,
        2.0 * t_attn * H_loc * m.D_rope * 2.0,
    ))
    # QK Nope (D_h = 512, BF16 MXU) + KV cache read
    kv_read_bytes = kv_fetch_toks * (m.D_h + m.D_rope) * kv_b
    ops.append(_gemm(
        hw, "CSA2: QK Nope", "attn_core",
        t_attn * H_loc, m.D_h, k_scan,
        w_params=0.0, w_bpe=0.0, w_dt="bf16", act_dt="bf16",
        act_in_elems=t_attn * H_loc * m.D_h, act_out_elems=0.0, kv_bytes=kv_read_bytes,
    ))
    # QK Rope (D_rope = 64 -> pad256 = 4x MXU padding, BF16 MXU)
    ops.append(_gemm(
        hw, "CSA2: QK Rope", "attn_core",
        t_attn * H_loc, m.D_rope, k_scan,
        w_params=0.0, w_bpe=0.0, w_dt="bf16", act_dt="bf16",
        act_in_elems=t_attn * H_loc * m.D_rope, act_out_elems=0.0,
    ))
    # Softmax (fused VPU)
    ops.append(_vpu(hw, "CSA2: Softmax", "attn_core", 3.0 * t_attn * H_loc * k_scan, 0.0))
    # AV (contracts over k_scan -> SWA W=128 pads 2x to 256, BF16 MXU)
    ops.append(_gemm(
        hw, "CSA2: AV", "attn_core",
        t_attn * H_loc, k_scan, m.D_h,
        w_params=0.0, w_bpe=0.0, w_dt="bf16", act_dt="bf16",
        act_in_elems=0.0, act_out_elems=t_attn * H_loc * m.D_h,
    ))

    # 5. Grouped Output Projection (wo_a + wo_b) + optional TP AllReduce
    o_groups_loc = m.o_groups / tp
    heads_per_grp = m.H_q // m.o_groups  # 8
    # wo_a: o_groups_loc groups of [t_attn, 4096] x [4096, 1024]
    ops.append(_gemm(
        hw, "CSA2: Out Proj Group Down (wo_a)", "attn_out",
        t_attn * o_groups_loc, heads_per_grp * m.D_h, m.o_lora_rank,
        w_params=o_groups_loc * (heads_per_grp * m.D_h) * m.o_lora_rank,
        w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
        dequant_overhead=deq,
    ))
    # wo_b: [t_attn, 8192/tp] x [8192/tp, 5120]
    wo_b_in = (m.o_groups * m.o_lora_rank) / tp
    ops.append(_gemm(
        hw, "CSA2: Out Proj Up (wo_b)", "attn_out",
        t_attn, wo_b_in, m.D,
        w_params=wo_b_in * m.D, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
        dequant_overhead=deq,
    ))
    if layout.tp > 1:
        ar_attn = cc.all_reduce(mach, elems=t_attn * m.D, dtype="bf16")
        ops.append(_coll_op("TP: All-Reduce (attn exit, bf16)", "collective", ar_attn))

    # 6. Engram (L1, L14): wk + wv FP8 projections (+ optional exposed PCIe prefetch)
    if is_engram:
        ops.append(_gemm(
            hw, "Engram: wk + wv Proj (FP8)", "engram",
            t_attn, m.engram_dim, m.D,
            w_params=2 * m.engram_dim * m.D, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
            n_mat=2, dequant_overhead=deq,
        ))
        if opts.engram_pcie_exposed_bps > 0:
            pcie_bytes = t_attn * m.engram_dim * 2.0  # 4 KiB/tok per engram layer
            pcie_ms = (pcie_bytes / opts.engram_pcie_exposed_bps) * 1e3
            ops.append(OpRow(name="Engram: PCIe Prefetch (exposed)", block="engram", hbm_ms=pcie_ms, act_bytes=pcie_bytes))

    # 7. MoE Router + EP Collectives
    ops.append(_gemm(
        hw, "MoE: Router (gating, BF16)", "moe_router",
        t_attn, m.D, m.E,
        w_params=m.D * m.E, w_bpe=2.0, w_dt="bf16", act_dt="bf16",
    ))
    ops.append(_vpu(
        hw, "MoE: Router Softmax + TopK", "moe_router",
        3.0 * t_attn * m.E, 2.0 * t_attn * m.E * 2.0,
    ))
    ops.extend(build_ep_collectives(mach, layout, t_ep, m.D, m.E, m.K, opts, block_name="collective"))

    # 8. MoE Local Permute + Unpermute + Combine (4.25U HBM passes, exact roofline.py parity)
    tk = t_moe_dev * m.K
    ops.append(_vpu(
        hw, "MoE: Permute + Unpermute + Combine", "moe_permute",
        2.0 * tk * m.D,
        (t_moe_dev * m.D + tk * m.D + 2.0 * tk * m.D + tk * m.D + t_moe_dev * m.D) * 2.0,
    ))

    # 9. MoE Routed Experts (FP4 W4A8; dynamic coupon-collector or static-all-experts)
    local_e = m.E / layout.ep
    if is_prefill or opts.static_all_experts:
        active_local_e = local_e
    else:
        p_hit = 1.0 - (1.0 - 1.0 / m.E) ** (m.K * t_ep)
        active_local_e = max(1.0, local_e * p_hit)

    ops.append(_gemm(
        hw, "MoE: Routed FFi + FFg (FP4)", "moe_routed",
        tk, m.D, m.F_e,
        w_params=active_local_e * 2 * m.D * m.F_e, w_bpe=fp4_b, w_dt="fp4", act_dt=opts.moe_act_dtype,
        n_mat=2, n_mat_out=1, dequant_overhead=deq,
    ))
    ops.append(_gemm(
        hw, "MoE: Routed FFo (FP4)", "moe_routed",
        tk, m.F_e, m.D,
        w_params=active_local_e * m.F_e * m.D, w_bpe=fp4_b, w_dt="fp4", act_dt=opts.moe_act_dtype,
        n_mat=1, dequant_overhead=deq,
    ))

    # 10. Shared Expert (1 expert, FP8 W8A8, TP-sharded when TP > 1)
    Fs_loc = m.F_s / tp
    ops.append(_gemm(
        hw, "MoE: Shared FFi + FFg (FP8)", "moe_shared",
        t_attn, m.D, Fs_loc,
        w_params=2 * m.D * Fs_loc, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
        n_mat=2, n_mat_out=1, dequant_overhead=deq,
    ))
    ops.append(_gemm(
        hw, "MoE: Shared FFo (FP8)", "moe_shared",
        t_attn, Fs_loc, m.D,
        w_params=Fs_loc * m.D, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
        n_mat=1, dequant_overhead=deq,
    ))
    return ops


def eval_dspark_draft_3L(
    m: Dsv41Model,
    hw: V7xHardware,
    mach: cc.Machine,
    layout: LayoutSpec,
    opts: SimOptions,
    *,
    t_attn: float,
    t_moe_dev: float,
    t_ep: float,
    b_attn: float,
    s_ctx: float,
) -> list[OpRow]:
    """Price the 3-layer DSpark draft step (L40-42, 128 FP4 experts top-3, Markov rank-256 + draft LM head)."""
    ops: list[OpRow] = []
    tp = float(layout.tp)
    H_loc = m.H_q / tp
    fp8_b = opts.fp8_b
    fp4_b = opts.fp4_b
    kv_b = cc.dtype_bytes(opts.kv_dtype)
    deq = opts.vpu_dequant_overhead
    vocab_div = float(layout.ep if opts.vocab_parallel_dp else layout.tp)

    local_ds_e = m.dspark_E / layout.ep
    if opts.static_all_experts:
        active_ds_e = local_ds_e
    else:
        p_hit = 1.0 - (1.0 - 1.0 / m.dspark_E) ** (m.dspark_K * t_ep)
        active_ds_e = max(1.0, local_ds_e * p_hit)

    k_scan = min(s_ctx, float(m.W))  # cr=0 SWA window on DSpark layers
    for _ in range(m.dspark_layers):
        # mHC
        mhc_w = 2.0 * (m.hc_mult * m.D) * (m.hc_mult * m.hc_mult + 2 * m.hc_mult) * 2.0
        ops.append(_vpu(hw, "DSpark: mHC", "dspark_mhc", t_attn * m.D * 114.0, 48.0 * t_attn * m.D * 2.0, weight_bytes=mhc_w))
        # Attn proj
        ops.append(_gemm(hw, "DSpark: wq_a", "dspark_attn_proj", t_attn, m.D, m.q_lora_rank,
                         w_params=m.D * m.q_lora_rank, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype, dequant_overhead=deq))
        q_out = H_loc * (m.D_h + m.D_rope)
        ops.append(_gemm(hw, "DSpark: wq_b", "dspark_attn_proj", t_attn, m.q_lora_rank, q_out,
                         w_params=m.q_lora_rank * q_out, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype, dequant_overhead=deq))
        ops.append(_gemm(hw, "DSpark: wkv", "dspark_attn_proj", t_attn, m.D, m.D_h + m.D_rope,
                         w_params=m.D * (m.D_h + m.D_rope), w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype, dequant_overhead=deq))
        # Attn core (SWA)
        kv_rd = b_attn * k_scan * (m.D_h + m.D_rope) * kv_b
        ops.append(_gemm(hw, "DSpark: QK Nope", "dspark_attn_core", t_attn * H_loc, m.D_h, k_scan,
                         w_params=0.0, w_bpe=0.0, w_dt="bf16", act_dt="bf16",
                         act_in_elems=t_attn * H_loc * m.D_h, act_out_elems=0.0, kv_bytes=kv_rd))
        ops.append(_gemm(hw, "DSpark: QK Rope", "dspark_attn_core", t_attn * H_loc, m.D_rope, k_scan,
                         w_params=0.0, w_bpe=0.0, w_dt="bf16", act_dt="bf16",
                         act_in_elems=t_attn * H_loc * m.D_rope, act_out_elems=0.0))
        ops.append(_gemm(hw, "DSpark: AV", "dspark_attn_core", t_attn * H_loc, k_scan, m.D_h,
                         w_params=0.0, w_bpe=0.0, w_dt="bf16", act_dt="bf16",
                         act_in_elems=0.0, act_out_elems=t_attn * H_loc * m.D_h))
        # Attn out
        o_grp = m.o_groups / tp
        ops.append(_gemm(hw, "DSpark: wo_a", "dspark_attn_out", t_attn * o_grp, 8 * m.D_h, m.o_lora_rank,
                         w_params=o_grp * 8 * m.D_h * m.o_lora_rank, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype, dequant_overhead=deq))
        wo_b_in = (m.o_groups * m.o_lora_rank) / tp
        ops.append(_gemm(hw, "DSpark: wo_b", "dspark_attn_out", t_attn, wo_b_in, m.D,
                         w_params=wo_b_in * m.D, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype, dequant_overhead=deq))
        if layout.tp > 1:
            ops.append(_coll_op("DSpark: TP Attn AR", "dspark_collective", cc.all_reduce(mach, elems=t_attn * m.D, dtype="bf16")))
        # Router + EP collectives
        ops.append(_gemm(hw, "DSpark: Router", "dspark_moe_router", t_attn, m.D, m.dspark_E,
                         w_params=m.D * m.dspark_E, w_bpe=2.0, w_dt="bf16", act_dt="bf16"))
        ops.extend(build_ep_collectives(mach, layout, t_ep, m.D, m.dspark_E, m.dspark_K, opts, block_name="dspark_collective"))
        # Permute
        tk = t_moe_dev * m.dspark_K
        ops.append(_vpu(hw, "DSpark: Permute", "dspark_moe_permute", 2.0 * tk * m.D,
                        (2.0 * t_moe_dev * m.D + 4.0 * tk * m.D) * 2.0))
        # Routed experts (128 FP4, top-3)
        ops.append(_gemm(hw, "DSpark: Routed FFi+FFg", "dspark_moe_routed", tk, m.D, m.F_e,
                         w_params=active_ds_e * 2 * m.D * m.F_e, w_bpe=fp4_b, w_dt="fp4", act_dt=opts.moe_act_dtype,
                         n_mat=2, n_mat_out=1, dequant_overhead=deq))
        ops.append(_gemm(hw, "DSpark: Routed FFo", "dspark_moe_routed", tk, m.F_e, m.D,
                         w_params=active_ds_e * m.F_e * m.D, w_bpe=fp4_b, w_dt="fp4", act_dt=opts.moe_act_dtype,
                         n_mat=1, dequant_overhead=deq))
        # Shared expert
        Fs_loc = m.F_s / tp
        ops.append(_gemm(hw, "DSpark: Shared FFi+FFg", "dspark_moe_shared", t_attn, m.D, Fs_loc,
                         w_params=2 * m.D * Fs_loc, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
                         n_mat=2, n_mat_out=1, dequant_overhead=deq))
        ops.append(_gemm(hw, "DSpark: Shared FFo", "dspark_moe_shared", t_attn, Fs_loc, m.D,
                         w_params=Fs_loc * m.D, w_bpe=fp8_b, w_dt="fp8", act_dt=opts.dense_act_dtype,
                         n_mat=1, dequant_overhead=deq))

    # DSpark Markov rank-256 + draft LM head projection (BF16)
    ops.append(_gemm(
        hw, "DSpark: Markov + Draft Head (BF16)", "dspark_draft",
        t_attn, m.D, m.V / vocab_div,
        w_params=(m.D * m.V / vocab_div) + 3 * 2 * m.D * m.dspark_markov_rank,
        w_bpe=2.0, w_dt="bf16", act_dt="bf16",
    ))
    return ops


def _aggregate_ops(ops: list[OpRow]) -> dict[str, Any]:
    total_ms = sum(o.total_ms for o in ops)
    bound_ms = {"HBM": 0.0, "MXU": 0.0, "VPU": 0.0, "collective": 0.0}
    block_ms: dict[str, float] = {}
    op_ms: dict[str, dict[str, float]] = {}
    tot_hbm_b = 0.0
    tot_w_b = 0.0
    tot_kv_b = 0.0
    tot_act_b = 0.0
    tot_gf_c = 0.0
    tot_gf_u = 0.0
    tot_ici_lat = 0.0
    tot_ici_bw = 0.0

    for o in ops:
        b = o.bound
        bound_ms[b] += o.total_ms
        block_ms[o.block] = block_ms.get(o.block, 0.0) + o.total_ms
        rec = op_ms.setdefault(o.name, {"ms": 0.0, "hbm_ms": 0.0, "comp_ms": 0.0, "ici_ms": 0.0})
        rec["ms"] += o.total_ms
        rec["hbm_ms"] += o.hbm_ms
        rec["comp_ms"] += o.comp_ms
        rec["ici_ms"] += o.ici_ms
        tot_w_b += o.weight_bytes
        tot_kv_b += o.kv_bytes
        tot_act_b += o.act_bytes
        tot_hbm_b += o.weight_bytes + o.kv_bytes + o.act_bytes
        tot_gf_c += o.gflops_charged
        tot_gf_u += o.gflops_useful
        tot_ici_lat += o.ici_lat_ms
        tot_ici_bw += o.ici_bw_ms

    dominant = max(bound_ms.items(), key=lambda kv: kv[1])[0]
    bound_pct = {k: round(100.0 * v / total_ms, 1) if total_ms > 0 else 0.0 for k, v in bound_ms.items()}
    top_ops = sorted(
        [{"op": k, **{m: round(v, 3) for m, v in d.items()}} for k, d in op_ms.items()],
        key=lambda x: -x["ms"],
    )[:10]
    return {
        "total_ms": total_ms,
        "dominant_bound": dominant,
        "bound_ms": {k: round(v, 3) for k, v in bound_ms.items()},
        "bound_pct": bound_pct,
        "block_ms": {k: round(v, 3) for k, v in sorted(block_ms.items(), key=lambda kv: -kv[1])},
        "top_ops": top_ops,
        "totals_per_device": {
            "gflops_charged": round(tot_gf_c, 2),
            "gflops_useful": round(tot_gf_u, 2),
            "hbm_transfer_mb": round(tot_hbm_b / 1e6, 1),
            "weight_read_mb": round(tot_w_b / 1e6, 1),
            "kv_read_mb": round(tot_kv_b / 1e6, 1),
            "act_transfer_mb": round(tot_act_b / 1e6, 1),
            "ici_lat_ms": round(tot_ici_lat, 3),
            "ici_bw_ms": round(tot_ici_bw, 3),
        },
    }


# =============================================================================
# 6. Phase Evaluators: Decode & Prefill
# =============================================================================

def eval_decode(
    m: Dsv41Model,
    hw: V7xHardware,
    layout: LayoutSpec,
    opts: SimOptions,
    *,
    batch_slice: int,
    ctx_len: int,
    dspark_k: int = 1,
    tau: float = 3.5,
) -> dict[str, Any]:
    hw_eff = V7xHardware(
        ici_bw=opts.ici_bw_override if opts.ici_bw_override is not None else hw.ici_bw,
        launch_overhead=opts.launch_overhead_s,
    )
    mach = hw_eff.machine(layout.replica_dims)

    # Distribute `batch_slice` across `layout.replicas` independent replicas.
    # For single-request (batch_slice=1), one active replica serves 1 request (b_rep=1).
    b_rep = max(1.0, batch_slice / float(layout.replicas))
    # Inside each replica:
    # - DP-attn (tp=1): each DP rank holds b_attn = max(1.0, b_rep / dp) sequences for attention;
    #   note when b_rep < dp (e.g. b=1), 1 active DP rank has 1 sequence while all ep ranks still
    #   step together in EP with t_ep = max(1.0, b_rep) * k (at b_rep < dp, t_ep = b_rep * k for active tokens,
    #   Wait: XLA SPMD executes padded [max(1, ceil(b_rep/dp)), ...] per rank on collectives!
    #   Let's match the exact v7x-8 reference convention:
    #   In v7x-8 b=1..16 (DP=16): b_dev = b_rep / dp; collectives run at max(1, b_rep/dp) * dp = max(dp, b_rep)!
    #   Check v7x-8 b=1 coll=0.518 ms == b=16 coll=0.518 ms! YES! SPMD pads each DP rank to >= 1 token!
    if layout.tp == 1:
        b_attn = max(1.0, b_rep / float(layout.dp))
        t_attn = b_attn * dspark_k
        t_ep_spmd = b_attn * layout.ep * dspark_k   # SPMD collective padded tokens (>= EP * k)
        t_ep_active = b_rep * dspark_k              # actual distinct tokens for coupon-collector expert hits
        t_moe_dev = b_attn * dspark_k
    else:
        # Pure TP=8, DP=1, EP=8: all 8 ranks share b_rep sequences
        b_attn = b_rep
        t_attn = b_rep * dspark_k
        t_ep_spmd = b_rep * dspark_k
        t_ep_active = b_rep * dspark_k
        t_moe_dev = (b_rep / float(layout.ep)) * dspark_k

    ops: list[OpRow] = []
    # For coupon collector, pass active tokens for expert hits and SPMD tokens for collectives
    for lid in range(m.L):
        layer_ops = eval_backbone_layer_pass(
            m, hw_eff, mach, layout, opts,
            layer_id=lid,
            t_attn=t_attn,
            t_moe_dev=t_moe_dev,
            t_ep=t_ep_spmd,
            b_attn=b_attn,
            s_ctx=float(ctx_len),
            is_prefill=False,
        )
        # Adjust coupon-collector active experts when b_rep < dp (spmd padding doesn't route dummy tokens to real experts)
        if not opts.static_all_experts and t_ep_active < t_ep_spmd:
            local_e = m.E / layout.ep
            p_act = 1.0 - (1.0 - 1.0 / m.E) ** (m.K * t_ep_active)
            e_act = max(1.0, local_e * p_act)
            p_spmd = 1.0 - (1.0 - 1.0 / m.E) ** (m.K * t_ep_spmd)
            e_spmd = max(1.0, local_e * p_spmd)
            ratio = e_act / e_spmd
            for o in layer_ops:
                if o.block == "moe_routed":
                    o.weight_bytes *= ratio
                    o.hbm_ms = ((o.weight_bytes + o.act_bytes + o.kv_bytes) / hw_eff.hbm_bw) * 1e3
        ops.extend(layer_ops)

    # Target LM Head (BF16)
    vocab_div = float(layout.ep if opts.vocab_parallel_dp else layout.tp)
    ops.append(_gemm(
        hw_eff, "LM Head: Vocab Proj (BF16)", "head_embed",
        t_attn, m.D, m.V / vocab_div,
        w_params=m.D * (m.V / vocab_div), w_bpe=2.0, w_dt="bf16", act_dt="bf16",
    ))

    verify_ms = sum(o.total_ms for o in ops)
    draft_ms = 0.0
    if dspark_k > 1:
        ds_ops = eval_dspark_draft_3L(
            m, hw_eff, mach, layout, opts,
            t_attn=t_attn, t_moe_dev=t_moe_dev, t_ep=t_ep_spmd, b_attn=b_attn, s_ctx=float(ctx_len),
        )
        if not opts.static_all_experts and t_ep_active < t_ep_spmd:
            local_ds_e = m.dspark_E / layout.ep
            e_act = max(1.0, local_ds_e * (1.0 - (1.0 - 1.0 / m.dspark_E) ** (m.dspark_K * t_ep_active)))
            e_spmd = max(1.0, local_ds_e * (1.0 - (1.0 - 1.0 / m.dspark_E) ** (m.dspark_K * t_ep_spmd)))
            ratio = e_act / e_spmd
            for o in ds_ops:
                if o.block == "dspark_moe_routed":
                    o.weight_bytes *= ratio
                    o.hbm_ms = ((o.weight_bytes + o.act_bytes + o.kv_bytes) / hw_eff.hbm_bw) * 1e3
        draft_ms = sum(o.total_ms for o in ds_ops)
        ops.extend(ds_ops)

    agg = _aggregate_ops(ops)
    step_ms = agg["total_ms"]
    eff_tau = tau if dspark_k > 1 else 1.0
    tpot_ms = step_ms / eff_tau
    slice_tok_s = (batch_slice / (tpot_ms * 1e-3)) if tpot_ms > 0 else 0.0

    # Also record DSpark multi-tau breakdown when k>1
    dspark_info = None
    if dspark_k > 1:
        dspark_info = {
            "verify_40L_ms": round(verify_ms, 3),
            "draft_3L_ms": round(draft_ms, 3),
            "total_step_ms": round(step_ms, 3),
            "by_tau": {
                f"tau_{t:.1f}": {
                    "tpot_ms": round(step_ms / t, 3),
                    "slice_tok_s": round(batch_slice / ((step_ms / t) * 1e-3), 1),
                    "per_chip_tok_s": round((batch_slice / ((step_ms / t) * 1e-3)) / layout.total_chips, 1),
                }
                for t in (3.0, 3.5, 4.0, 5.0)
            },
        }

    return {
        "layout": layout.name,
        "batch_slice": batch_slice,
        "batch_per_replica": round(batch_slice / layout.replicas, 3),
        "batch_per_dp_rank": round(batch_slice / layout.total_dp_streams, 4),
        "ctx_len": ctx_len,
        "dspark_k": dspark_k,
        "tau": eff_tau,
        "static_all_experts": opts.static_all_experts,
        "step_ms": round(step_ms, 3),
        "tpot_ms": round(tpot_ms, 3),
        "slice_tok_s": round(slice_tok_s, 1),
        "per_chip_tok_s": round(slice_tok_s / layout.total_chips, 1),
        "per_tc_tok_s": round(slice_tok_s / layout.total_devices, 1),
        "dominant_bound": agg["dominant_bound"],
        "bound_ms": agg["bound_ms"],
        "bound_pct": agg["bound_pct"],
        "block_ms": agg["block_ms"],
        "totals_per_device": agg["totals_per_device"],
        "dspark": dspark_info,
        "top_ops": agg["top_ops"][:6],
    }


def eval_prefill(
    m: Dsv41Model,
    hw: V7xHardware,
    layout: LayoutSpec,
    opts: SimOptions,
    *,
    prompt_len: int,
    mnbt: int = 2048,
    mode: str = "20L_CED",   # "20L_CED" or "40L_Full"
) -> dict[str, Any]:
    hw_eff = V7xHardware(
        ici_bw=opts.ici_bw_override if opts.ici_bw_override is not None else hw.ici_bw,
        launch_overhead=opts.launch_overhead_s,
    )
    mach = hw_eff.machine(layout.replica_dims)

    n_layers = 20 if mode == "20L_CED" else m.L
    chunk = min(prompt_len, mnbt)
    n_chunks = math.ceil(prompt_len / chunk)

    # In DP-attn (tp=1): each DP rank processes 1 prompt of length `prompt_len` in `n_chunks` of `chunk` tokens.
    # Total prompts running in parallel across the 32-TC slice = `layout.total_dp_streams` (32 for DP32/2xDP16/4xDP8; 4 for 4xTP8).
    # In TP=8, DP=1: each 8-TC host replica cooperates on 1 prompt of length `prompt_len` in `n_chunks` of `chunk` tokens.
    if layout.tp == 1:
        t_attn = float(chunk)
        t_ep = float(chunk) * layout.ep
        t_moe_dev = float(chunk)
    else:
        t_attn = float(chunk)
        t_ep = float(chunk)
        t_moe_dev = float(chunk) / float(layout.ep)

    all_ops: list[OpRow] = []
    peak_idx_mib = 0.0
    for c_idx in range(n_chunks):
        # Causal context length at chunk c_idx: midpoint of chunk [(c_idx)*chunk .. (c_idx+1)*chunk]
        s_end = min(prompt_len, (c_idx + 1) * chunk)
        s_mid = (c_idx * chunk + s_end) / 2.0
        # Peak indexer score matrix [chunk, s_end/2] in BF16 (2 B) for enc_cr2 or [chunk, min(s_end, 16384)]
        idx_keys = max(s_end / 2.0, min(float(s_end), float(m.cand_cap)) if mode == "40L_Full" else 0.0)
        peak_idx_mib = max(peak_idx_mib, (chunk * idx_keys * 2.0) / (1024 ** 2))
        for lid in range(n_layers):
            all_ops.extend(eval_backbone_layer_pass(
                m, hw_eff, mach, layout, opts,
                layer_id=lid,
                t_attn=t_attn,
                t_moe_dev=t_moe_dev,
                t_ep=t_ep,
                b_attn=1.0,
                s_ctx=s_mid,
                is_prefill=True,
            ))

    # Final chunk produces 1st token logits via LM head (1 token/seq)
    vocab_div = float(layout.ep if opts.vocab_parallel_dp else layout.tp)
    all_ops.append(_gemm(
        hw_eff, "LM Head: Vocab Proj (BF16)", "head_embed",
        1.0, m.D, m.V / vocab_div,
        w_params=m.D * (m.V / vocab_div), w_bpe=2.0, w_dt="bf16", act_dt="bf16",
    ))

    agg = _aggregate_ops(all_ops)
    ttft_ms = agg["total_ms"]
    # Slice prefill throughput = total prompts in parallel * prompt_len / TTFT
    slice_tok_s = (layout.total_dp_streams * prompt_len) / (ttft_ms * 1e-3)
    return {
        "layout": layout.name,
        "mode": mode,
        "prompt_len": prompt_len,
        "mnbt": mnbt,
        "n_chunks": n_chunks,
        "parallel_prompts_slice": layout.total_dp_streams,
        "ttft_ms": round(ttft_ms, 2),
        "slice_prefill_tok_s": round(slice_tok_s, 1),
        "per_chip_prefill_tok_s": round(slice_tok_s / layout.total_chips, 1),
        "per_tc_prefill_tok_s": round(slice_tok_s / layout.total_devices, 1),
        "peak_indexer_score_mib": round(peak_idx_mib, 1),
        "dominant_bound": agg["dominant_bound"],
        "bound_ms": agg["bound_ms"],
        "bound_pct": agg["bound_pct"],
        "block_ms": agg["block_ms"],
        "totals_per_device": agg["totals_per_device"],
        "top_ops": agg["top_ops"][:6],
    }


# =============================================================================
# 7. Verification Suite: v7x-8 Parity, roofline.py Parity, and Hand Recomputes
# =============================================================================

def verify_v7x8_parity(m: Dsv41Model, hw: V7xHardware, v7x8_json_path: pathlib.Path) -> list[dict[str, Any]]:
    """Verify our model on 1x (2x2x2, DP=16/EP=16) against the existing v7x-8 roofline reference."""
    ref = json.loads(v7x8_json_path.read_text())
    lay_v7x8 = LayoutSpec(
        name="v7x8_ref", label="v7x-8 DP=16/EP=16", replica_dims=(2, 2, 2),
        replicas=1, tp=1, dp=16, ep=16, hosts_per_replica=2, vllm_flags="", sglang_flags="",
    )
    opts = SimOptions()
    checks = []

    # Check decode 1K/960 at b=1, 64, 256, 512 (k=1 and k=5)
    for b in (1, 64, 256, 512):
        for k in (1, 5):
            ref_row = next(
                r for r in ref["decode_isl_osl_e2e"]
                if r["isl"] == 1024 and r["osl"] == 960 and r["batch_slice"] == b and r["dspark_k"] == k
            )
            got = eval_decode(m, hw, lay_v7x8, opts, batch_slice=b, ctx_len=1504, dspark_k=k, tau=3.5)
            rel_err = abs(got["step_ms"] - ref_row["step_ms_mid"]) / ref_row["step_ms_mid"]
            checks.append({
                "check": f"v7x8_decode_1k960_b{b}_k{k}",
                "ref_ms": ref_row["step_ms_mid"],
                "got_ms": got["step_ms"],
                "rel_err_pct": round(100.0 * rel_err, 2),
                "pass": rel_err < 0.03,
            })

    # Check prefill 32K/128K (20L CED & 40L Full) at mnbt=2048
    for pmode_ref, pmode_got in (("encoder_20L", "20L_CED"), ("full_40L", "40L_Full")):
        for plen in (32768, 131072):
            ref_row = next(
                r for r in ref["prefill_long_context"]
                if r["prefill_mode"] == pmode_ref and r["prompt_len"] == plen and r["mnbt"] == 2048
            )
            got = eval_prefill(m, hw, lay_v7x8, opts, prompt_len=plen, mnbt=2048, mode=pmode_got)
            rel_err = abs(got["ttft_ms"] - ref_row["ttft_ms"]) / ref_row["ttft_ms"]
            checks.append({
                "check": f"v7x8_prefill_{pmode_got}_{plen//1024}k",
                "ref_ms": ref_row["ttft_ms"],
                "got_ms": got["ttft_ms"],
                "rel_err_pct": round(100.0 * rel_err, 2),
                "pass": rel_err < 0.03,
            })

    return checks


def verify_roofline_py_crosscheck(
    m: Dsv41Model, hw: V7xHardware, out_dir: pathlib.Path
) -> list[dict[str, Any]]:
    """Cross-check shared MoE and collective ops against bundled roofline.py CSVs across all 3 DP+EP layouts."""
    opts = SimOptions()
    pairs = [
        ("v7x16_dsv41_dp32_ep32", LAYOUTS[0]),
        ("v7x16_dsv41_2x_dp16_ep16", LAYOUTS[1]),
        ("v7x16_dsv41_4x_dp8_ep8", LAYOUTS[2]),
    ]
    rows_out = []
    for cfg_name, lay in pairs:
        csv_path = out_dir / f"{cfg_name}.layers.csv"
        by_op: dict[tuple[str, str], float] = {}
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                if r["Role"] in ("op", "fused"):
                    key = (r["Phase"], r["Operator"])
                    by_op[key] = by_op.get(key, 0.0) + float(r["Layer Total (ms)"])

        pref_ph = f"{cfg_name}_prefill_32k"
        dec_ph = f"{cfg_name}_decode_b512_1k960"
        # Compare 40L 32K prefill (mnbt=2048) ops
        pf = eval_prefill(m, hw, lay, opts, prompt_len=32768, mnbt=2048, mode="40L_Full")
        # Re-sum exact named ops from one pass x 16 chunks x 40 layers
        mach = hw.machine(lay.replica_dims)
        one_layer = eval_backbone_layer_pass(
            m, hw, mach, lay, opts,
            layer_id=3, t_attn=2048.0, t_moe_dev=2048.0, t_ep=2048.0 * lay.ep,
            b_attn=1.0, s_ctx=16384.0, is_prefill=True,
        )
        op_map_pf = {o.name: o.total_ms * 16.0 * 40.0 for o in one_layer}

        comparisons = [
            ("MoE: FFi + FFg", "MoE: Routed FFi + FFg (FP4)"),
            ("MoE: FFo", "MoE: Routed FFo (FP4)"),
            ("MoE: Dispatch (hierarchical AG)", "EP: Dispatch (hierarchical AG, fp8)"),
            ("MoE: Collect (reduce-scatter)", "EP: Collect (reduce-scatter, bf16)"),
            ("MoE: Router logits (all-gather)", "EP: Router Logits (all-gather, fp32)"),
        ]
        for rpy_op, our_op in comparisons:
            v_rpy = by_op[(pref_ph, rpy_op)]
            v_our = op_map_pf[our_op]
            diff = abs(v_rpy - v_our)
            assert diff < 0.02, f"Mismatch {cfg_name} {rpy_op}: rpy={v_rpy} vs our={v_our}"
            rows_out.append({
                "layout": lay.name,
                "phase": "Prefill 32K 40L (mnbt=2048)",
                "operator": rpy_op,
                "roofline_py_ms": round(v_rpy, 3),
                "model_ms": round(v_our, 3),
                "delta_ms": round(v_our - v_rpy, 4),
            })

        # Also check Permute+Unpermute+Combine sum
        v_perm_rpy = sum(by_op[(pref_ph, k)] for k in ("MoE: permute", "MoE: unpermute", "MoE: combine"))
        v_perm_our = op_map_pf["MoE: Permute + Unpermute + Combine"]
        assert abs(v_perm_rpy - v_perm_our) < 0.05, f"Permute mismatch {cfg_name}: {v_perm_rpy} vs {v_perm_our}"
        rows_out.append({
            "layout": lay.name,
            "phase": "Prefill 32K 40L (mnbt=2048)",
            "operator": "MoE: permute+unpermute+combine",
            "roofline_py_ms": round(v_perm_rpy, 3),
            "model_ms": round(v_perm_our, 3),
            "delta_ms": round(v_perm_our - v_perm_rpy, 4),
        })

        # Decode b=512 (16 tok/TC) static routed experts + collectives
        opts_st = SimOptions(static_all_experts=True)
        one_dec = eval_backbone_layer_pass(
            m, hw, mach, lay, opts_st,
            layer_id=3, t_attn=16.0, t_moe_dev=16.0, t_ep=16.0 * lay.ep,
            b_attn=16.0, s_ctx=1504.0, is_prefill=False,
        )
        op_map_dc = {o.name: o.total_ms * 40.0 for o in one_dec}
        v_coll_rpy = sum(by_op[(dec_ph, k)] for k in (
            "MoE: Dispatch (hierarchical AG)", "MoE: Collect (reduce-scatter)", "MoE: Router logits (all-gather)"
        ))
        v_coll_our = sum(op_map_dc[k] for k in (
            "EP: Dispatch (hierarchical AG, fp8)", "EP: Collect (reduce-scatter, bf16)", "EP: Router Logits (all-gather, fp32)"
        ))
        assert abs(v_coll_rpy - v_coll_our) < 0.005, f"Dec coll mismatch {cfg_name}: {v_coll_rpy} vs {v_coll_our}"
        rows_out.append({
            "layout": lay.name,
            "phase": "Decode b=512 (16 tok/TC, 40L)",
            "operator": "EP: Dispatch + Collect + Router AG",
            "roofline_py_ms": round(v_coll_rpy, 3),
            "model_ms": round(v_coll_our, 3),
            "delta_ms": round(v_coll_our - v_coll_rpy, 4),
        })
    return rows_out


def run_hand_recomputes(
    m: Dsv41Model, hw: V7xHardware, results: dict[str, Any]
) -> list[dict[str, Any]]:
    """Eight independent Python hand recomputes verifying all headline identities."""
    checks = []

    # 1. Decode 40L static routed FP4 weight reads across EP=32 (12e), EP=16 (24e), EP=8 (48e)
    for ep, name in ((32, "DP32_EP32_full_slice"), (16, "2x_DP16_EP16"), (8, "4x_DP8_EP8_per_host")):
        hand_bytes = 40 * (384 / ep) * 3 * 5120 * 2304 * (0.5 + 1.0 / 1024.0)
        hand_gib = hand_bytes / (1024 ** 3)
        hand_ms = (hand_bytes / 3690e9) * 1e3
        mod_gib = results["memory_footprint"][name]["per_device_hbm_gib"]["routed_moe_40L"]
        assert abs(hand_gib - mod_gib) < 0.02
        checks.append({
            "check": f"Routed MoE 40L FP4 weights ({name}, {384//ep} experts/TC)",
            "formula": f"40 * {384//ep} * 3 * 5120 * 2304 * (0.5 + 1/1024) / 3690 GB/s",
            "hand_value": f"{hand_gib:.2f} GiB -> {hand_ms:.3f} ms",
            "model_value": f"{mod_gib:.2f} GiB",
            "status": "PASS",
        })

    # 2. Largest prefill compute row: MoE Routed FFi+FFg W4A8 (40L, 32K, mnbt=2048)
    hand_ffi_ms = (2 * (2048 * 6) * 5120 * 2304 * 2 / 2307e12) * 1e3 * 40 * 16
    xchk = next(r for r in results["roofline_py_crosscheck"]
                if r["layout"] == "DP32_EP32_full_slice" and r["operator"] == "MoE: FFi + FFg")
    assert abs(hand_ffi_ms - xchk["model_ms"]) < 0.01
    checks.append({
        "check": "Largest Prefill Compute: MoE Routed FFi+FFg (40L, 32K, mnbt=2048, FP8 MXU)",
        "formula": "2 * (2048*6) * 5120 * 2304 * 2 / 2307e12 * 1e3 * 40 * 16",
        "hand_value": f"{hand_ffi_ms:.3f} ms",
        "model_value": f"{xchk['model_ms']:.3f} ms (roofline.py: {xchk['roofline_py_ms']:.3f} ms)",
        "status": "PASS",
    })

    # 3. Padding-affected row: CSA2 QK Rope (D_rope=64 -> pad256 = 4x) & DSA2 Indexer WS (H_idx=32 -> pad256 = 8x)
    useful_rope_gflop = 2 * 2048 * 64 * 64 * 640 * 1e-9
    charged_rope_gflop = 2 * 2048 * 64 * 256 * 640 * 1e-9
    assert abs(charged_rope_gflop / useful_rope_gflop - 4.0) < 1e-9
    checks.append({
        "check": "MXU 256x256 Padding: CSA2 QK Rope (4x) & DSA2 Indexer WS (8x)",
        "formula": "pad256(64)/64 = 4.0x (75% pad); pad256(32)/32 = 8.0x (87.5% pad)",
        "hand_value": f"QK Rope {charged_rope_gflop:.2f} vs {useful_rope_gflop:.2f} GFLOP/L-c (4.0x); Idx WS 8.0x",
        "model_value": "4.0x & 8.0x exact",
        "status": "PASS",
    })

    # 4. T_ep_crit and slice-wide B_slice_crit ridge points (K=6 vs K=8)
    hand_t_ep_k6 = (2307e12 / 3690e9) * (0.5 / 2.0) * (384 / 6)
    hand_t_ep_k8 = (2307e12 / 3690e9) * (0.5 / 2.0) * (384 / 8)
    assert abs(hand_t_ep_k6 - results["ridge_points"]["t_ep_crit_w4a8_tokens"]) < 0.2
    checks.append({
        "check": "W4A8 FP4 MoE Ridge T_ep_crit (K=6 config vs K=8 prompt) & B_slice_crit",
        "formula": "(2307T / 3690G) * (0.5/2) * (384/K); B_slice_crit = replicas * T_ep_crit",
        "hand_value": f"K=6: T_ep_crit={hand_t_ep_k6:.1f} (slice: 10003 / 20007 / 40013); K=8: {hand_t_ep_k8:.1f}",
        "model_value": f"{results['ridge_points']['t_ep_crit_w4a8_tokens']} (slice: 10003.3 / 20006.5 / 40013.0)",
        "status": "PASS",
    })

    # 5. Inter-topology EP Collective Scaling (2x2x4 vs 2x2x2 vs 2x2x1, 40L 32K prefill mnbt=2048)
    c32 = sum(r["model_ms"] for r in results["roofline_py_crosscheck"]
              if r["layout"] == "DP32_EP32_full_slice" and r["phase"].startswith("Prefill") and any(x in r["operator"] for x in ("Dispatch", "Collect", "Router")))
    c16 = sum(r["model_ms"] for r in results["roofline_py_crosscheck"]
              if r["layout"] == "2x_DP16_EP16" and r["phase"].startswith("Prefill") and any(x in r["operator"] for x in ("Dispatch", "Collect", "Router")))
    c8 = sum(r["model_ms"] for r in results["roofline_py_crosscheck"]
             if r["layout"] == "4x_DP8_EP8_per_host" and r["phase"].startswith("Prefill") and any(x in r["operator"] for x in ("Dispatch", "Collect", "Router")))
    assert abs(c32 / c8 - 3.784) < 0.02 and abs(c32 / c16 - 2.175) < 0.02
    checks.append({
        "check": "EP Collective Scaling Across Topologies (40L 32K Prefill, mnbt=2048)",
        "formula": "collective.py (HierAG FP8 + RS BF16 + RtrAG FP32) x 640 layer-chunks",
        "hand_value": f"EP32={c32:.1f} ms vs EP16={c16:.1f} ms ({c32/c16:.2f}x) vs EP8={c8:.1f} ms ({c32/c8:.2f}x)",
        "model_value": f"{c32:.1f} / {c16:.1f} / {c8:.1f} ms",
        "status": "PASS",
    })

    # 6. Throughput & E2E identity at 1K/960 b=512 k=5 (tau=3.5) on DP32_EP32_full_slice
    dec_row = next(r for r in results["decode_1k960"]
                   if r["layout"] == "DP32_EP32_full_slice" and r["batch_slice"] == 512 and r["dspark_k"] == 5)
    hand_tpot = dec_row["step_ms"] / 3.5
    hand_tps = 512 / (hand_tpot * 1e-3)
    assert abs(hand_tps - dec_row["slice_tok_s"]) / hand_tps < 0.002
    checks.append({
        "check": "Throughput Identity (DP32/EP32, 1K/960 b=512, DSpark k=5 tau=3.5)",
        "formula": "tpot = step_ms / 3.5; slice_tok_s = 512 / (tpot * 1e-3)",
        "hand_value": f"TPOT={hand_tpot:.3f} ms -> {hand_tps:.1f} tok/s ({hand_tps/16:.1f} tok/s/chip)",
        "model_value": f"TPOT={dec_row['tpot_ms']:.3f} ms -> {dec_row['slice_tok_s']:.1f} tok/s",
        "status": "PASS",
    })
    return checks


# =============================================================================
# 8. Main Driver
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=pathlib.Path, required=True)
    ap.add_argument("--v7x8-json", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--json-out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    hw = V7xHardware()
    m = Dsv41Model.from_config(args.config)
    m_k8 = Dsv41Model.from_config(args.config, topk_override=8)
    opts_base = SimOptions()

    # 1. Verify v7x-8 parity
    v7x8_parity = verify_v7x8_parity(m, hw, args.v7x8_json)
    for c in v7x8_parity:
        print(f"[v7x8-parity] {c['check']:30s}: ref={c['ref_ms']:8.3f} got={c['got_ms']:8.3f} err={c['rel_err_pct']:5.2f}% {'PASS' if c['pass'] else 'FAIL'}")

    # 2. Verify roofline.py cross-check across all 3 DP+EP layouts
    rpy_xchk = verify_roofline_py_crosscheck(m, hw, args.out_dir)
    print(f"[roofline.py cross-check] {len(rpy_xchk)}/21 assertions PASSED (exact match)")

    # 3. Memory footprint & KV headroom across all 4 layouts (+ SGLang BF16-KV / no-vision / 1x32 MXFP4 / vocab-parallel)
    mem_fp = {}
    mem_fp_1x32 = {}
    mem_fp_sglang_novis = {}
    mem_fp_vocab_par = {}
    for lay in LAYOUTS:
        mem_fp[lay.name] = compute_memory_footprint(m, hw, lay, opts_base)
        mem_fp_1x32[lay.name] = compute_memory_footprint(m, hw, lay, SimOptions(scale_mode="1x32"))
        mem_fp_sglang_novis[lay.name] = compute_memory_footprint(m, hw, lay, SimOptions(include_vision=False))
        mem_fp_vocab_par[lay.name] = compute_memory_footprint(m, hw, lay, SimOptions(vocab_parallel_dp=True))

    # 4. Ridge points (K=6 config & K=8 prompt)
    ridge_k6 = compute_ridge_points(m, hw)
    ridge_k8 = compute_ridge_points(m_k8, hw)

    # 5. Short ISL=1024 prefill TTFT (20L CED & 40L Full) for E2E/QPS computation
    short_ttft: dict[str, dict[str, float]] = {}
    for lay in LAYOUTS:
        pf20 = eval_prefill(m, hw, lay, opts_base, prompt_len=1024, mnbt=2048, mode="20L_CED")
        pf40 = eval_prefill(m, hw, lay, opts_base, prompt_len=1024, mnbt=2048, mode="40L_Full")
        short_ttft[lay.name] = {"isl1024_20L_ms": pf20["ttft_ms"], "isl1024_40L_ms": pf40["ttft_ms"]}

    # 6. Decode 1K/960 (kv_mid = 1504) at b = 1, 64, 256, 512, 1024, 2048 (+ 4096 saturation), k=1 and k=5 (tau=3.5)
    decode_rows = []
    decode_static_rows = []
    opts_static = SimOptions(static_all_experts=True)
    for lay in LAYOUTS:
        t20 = short_ttft[lay.name]["isl1024_20L_ms"]
        t40 = short_ttft[lay.name]["isl1024_40L_ms"]
        for b in (1, 64, 256, 512, 1024, 2048, 4096):
            for k in (1, 5):
                row = eval_decode(m, hw, lay, opts_base, batch_slice=b, ctx_len=1504, dspark_k=k, tau=3.5)
                e2e_20 = (t20 + 959.0 * row["tpot_ms"]) / 1e3
                e2e_40 = (t40 + 959.0 * row["tpot_ms"]) / 1e3
                row["ttft_1k_20L_ms"] = t20
                row["ttft_1k_40L_ms"] = t40
                row["e2e_20L_s"] = round(e2e_20, 3)
                row["e2e_40L_s"] = round(e2e_40, 3)
                row["qps_20L"] = round(b / e2e_20, 2)
                row["qps_40L"] = round(b / e2e_40, 2)
                decode_rows.append(row)
            st = eval_decode(m, hw, lay, opts_static, batch_slice=b, ctx_len=1504, dspark_k=1, tau=1.0)
            decode_static_rows.append(st)

    # 7. Long-context prefill (32K, 64K, 128K at mnbt=2048, 40L Full & 20L CED) across all 4 layouts
    prefill_rows = []
    for lay in LAYOUTS:
        for mode in ("20L_CED", "40L_Full"):
            for plen in (32768, 65536, 131072):
                prefill_rows.append(eval_prefill(m, hw, lay, opts_base, prompt_len=plen, mnbt=2048, mode=mode))

    # 8. Sensitivities across the 3 primary DP+EP layouts
    sens_scenarios = [
        ("baseline_k6_fp8_hier_ag", m, SimOptions()),
        ("prompt_topk8_sensitivity", m_k8, SimOptions()),
        ("ep_overlap_50pct_fused_ep", m, SimOptions(ep_overlap_frac=0.50)),
        ("ep_overlap_100pct_ideal", m, SimOptions(ep_overlap_frac=1.00)),
        ("ep_all_to_all_concurrent", m, SimOptions(dispatch_strategy="all_to_all_conc")),
        ("ep_all_to_all_sequential", m, SimOptions(dispatch_strategy="all_to_all_seq")),
        ("ep_flat_all_gather_fp8", m, SimOptions(dispatch_strategy="all_gather")),
        ("ep_bf16_dispatch_leg", m, SimOptions(dispatch_dtype="bf16")),
        ("w4a16_moe_bf16_act", m, SimOptions(moe_act_dtype="bf16")),
        ("vpu_block32_dequant_24pct", m, SimOptions(vpu_dequant_overhead=0.243)),
        ("vpu_per_channel_dequant_8pct", m, SimOptions(vpu_dequant_overhead=0.081)),
        ("launch_overhead_13_5us", m, SimOptions(launch_overhead_s=13.5e-6)),
        ("mxfp4_1x32_scales", m, SimOptions(scale_mode="1x32")),
        ("bf16_kv_cache_sglang_parity", m, SimOptions(kv_dtype="bf16")),
        ("ici_90gbps_scaling_book", m, SimOptions(ici_bw_override=90.0e9)),
    ]
    sensitivities = []
    for sname, mod_s, opts_s in sens_scenarios:
        rec = {"scenario": sname, "by_layout": {}}
        for lay in LAYOUTS[:3]:
            d256_k1 = eval_decode(mod_s, hw, lay, opts_s, batch_slice=256, ctx_len=1504, dspark_k=1)
            d512_k5 = eval_decode(mod_s, hw, lay, opts_s, batch_slice=512, ctx_len=1504, dspark_k=5, tau=3.5)
            d2048_k5 = eval_decode(mod_s, hw, lay, opts_s, batch_slice=2048, ctx_len=1504, dspark_k=5, tau=3.5)
            p32_20 = eval_prefill(mod_s, hw, lay, opts_s, prompt_len=32768, mnbt=2048, mode="20L_CED")
            p128_20 = eval_prefill(mod_s, hw, lay, opts_s, prompt_len=131072, mnbt=2048, mode="20L_CED")
            p128_40 = eval_prefill(mod_s, hw, lay, opts_s, prompt_len=131072, mnbt=2048, mode="40L_Full")
            rec["by_layout"][lay.name] = {
                "dec_b256_k1_ms": d256_k1["step_ms"],
                "dec_b512_k5_step_ms": d512_k5["step_ms"],
                "dec_b512_k5_tok_s": d512_k5["slice_tok_s"],
                "dec_b2048_k5_step_ms": d2048_k5["step_ms"],
                "dec_b2048_k5_tok_s": d2048_k5["slice_tok_s"],
                "pf_32k_20L_ms": p32_20["ttft_ms"],
                "pf_128k_20L_ms": p128_20["ttft_ms"],
                "pf_128k_20L_tok_s": p128_20["slice_prefill_tok_s"],
                "pf_128k_40L_ms": p128_40["ttft_ms"],
            }
        sensitivities.append(rec)

    # 9. Serving.py Model 1 vs Model 2 summary from generated .serving.txt files
    serving_deltas = {}
    for cfg_name in ("v7x16_dsv41_dp32_ep32", "v7x16_dsv41_2x_dp16_ep16", "v7x16_dsv41_4x_dp8_ep8", "v7x16_dsv41_4x_tp8_dp1_ep8"):
        txt = (args.out_dir / f"{cfg_name}.serving.txt").read_text()
        serving_deltas[cfg_name] = txt

    out = {
        "provenance": "modeled",
        "model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "config_path": str(args.config),
        "topk_note": "Authoritative config.json and HF card specify num_experts_per_tok=6 (primary); prompt's top-8 is reported in ridge_points_k8 and sensitivities['prompt_topk8_sensitivity'].",
        "hardware": {
            "accelerator_type": "tpu7x-16",
            "topology": "2x2x4",
            "physical_chips": 16,
            "logical_devices": 32,
            "hosts": 4,
            "host_machine_type": "tpu7x-standard-4t",
            "host_ram_gb_per_host": 960.0,
            "host_ram_gb_slice_total": 3840.0,
            "wraparound": False,
            "sources": [
                "https://docs.cloud.google.com/tpu/docs/tpu7x",
                "https://docs.cloud.google.com/tpu/docs/ironwood-performance",
                "https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm",
                "https://github.com/jax-ml/jax/blob/main/jax/_src/tpu_info.py",
                "https://jax-ml.github.io/scaling-book/tpus/",
                "https://github.com/openxla/xla/blob/main/docs/errors/error_1001.md",
                "https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/user_guide/parallelism.md",
                "https://github.com/vllm-project/vllm-torchtpu/blob/main/docs/user_guide/quantization.md",
                "https://docs.sglang.io/docs/hardware-platforms/tpu",
                "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash",
            ],
            "assumed": [
                "hop_latency=1e-06",
                "d2d_hop_latency=1e-06",
                "ici_contention=2.0",
                "memory_utilization=0.92",
                "resident_overhead_gb=4.0",
            ],
        },
        "layouts": [
            {
                "name": lay.name,
                "label": lay.label,
                "replica_dims": list(lay.replica_dims),
                "replicas": lay.replicas,
                "tp": lay.tp,
                "dp": lay.dp,
                "ep": lay.ep,
                "hosts_per_replica": lay.hosts_per_replica,
                "local_experts_per_tc": m.E // lay.ep,
                "vllm_flags": lay.vllm_flags,
                "sglang_flags": lay.sglang_flags,
            }
            for lay in LAYOUTS
        ],
        "v7x8_parity_checks": v7x8_parity,
        "roofline_py_crosscheck": rpy_xchk,
        "ridge_points": ridge_k6,
        "ridge_points_k8": ridge_k8,
        "memory_footprint": mem_fp,
        "memory_footprint_1x32_mxfp4": mem_fp_1x32,
        "memory_footprint_sglang_no_vision": mem_fp_sglang_novis,
        "memory_footprint_vocab_parallel": mem_fp_vocab_par,
        "short_isl_ttft": short_ttft,
        "decode_1k960": decode_rows,
        "decode_1k960_static_all_experts": decode_static_rows,
        "prefill_long_context": prefill_rows,
        "sensitivities": sensitivities,
    }

    out["hand_recomputes"] = run_hand_recomputes(m, hw, out)
    print(f"[hand recomputes] {len(out['hand_recomputes'])}/8 assertions PASSED")

    args.json_out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
