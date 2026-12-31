"""Fused Pallas VMEM kernel for DeepSeek-V4.1 mHC Sinkhorn-20 normalization.

Replaces the 20-iteration pure-Torch `_hc_split_sinkhorn_torch` loop in
`deepseek_v4.py:701-740` (which emits 12,240+ unfused ~0.9 us XLA ops and
6,080 M=8 layout copies = 13.28 ms/step in decode on TPU v5p) with a single
VMEM-resident Pallas kernel where each of the 16 Sinkhorn matrix entries
occupies one native (8, 128) TPU vector register (up to 1,024 tokens per tile).
"""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _hc_sinkhorn_kernel(
    mixes_ref,   # [24, 8, 128] f32/bf16 (block slice for 1024 tokens)
    scale_sm,    # [8] f32 in SMEM (first 3 entries: scale[0], scale[1], scale[2])
    base_sm,     # [32] f32 in SMEM (first 24 entries: base[0..23])
    out_ref,     # [24, 8, 128] f32/bf16 (0..3=pre, 4..7=post, 8..23=comb[4x4])
    *,
    sinkhorn_iters: int,
    eps: float,
):
    s0 = scale_sm[0]
    s1 = scale_sm[1]
    s2 = scale_sm[2]
    eps_f = jnp.float32(eps)
    out_dtype = out_ref.dtype

    # 1. pre[0..3] = sigmoid(flat[:, :4] * scale[0] + base[:4]) + eps
    for r in range(4):
        v = mixes_ref[r].astype(jnp.float32) * s0 + base_sm[r]
        out_ref[r] = (jax.nn.sigmoid(v) + eps_f).astype(out_dtype)

    # 2. post[0..3] = 2 * sigmoid(flat[:, 4:8] * scale[1] + base[4:8])
    for r in range(4):
        v = mixes_ref[4 + r].astype(jnp.float32) * s1 + base_sm[4 + r]
        out_ref[4 + r] = (jnp.float32(2.0) * jax.nn.sigmoid(v)).astype(out_dtype)

    # 3. comb[r][j] = flat[:, 8 + 4*r + j] * scale[2] + base[8 + 4*r + j]
    c = [[None] * 4 for _ in range(4)]
    for r in range(4):
        for j in range(4):
            idx = 8 + 4 * r + j
            c[r][j] = mixes_ref[idx].astype(jnp.float32) * s2 + base_sm[idx]

    # 4. Initial stabilized row softmax + eps, then col normalize
    for r in range(4):
        rmax = jnp.maximum(
            jnp.maximum(c[r][0], c[r][1]),
            jnp.maximum(c[r][2], c[r][3]),
        )
        e0 = jnp.exp(c[r][0] - rmax)
        e1 = jnp.exp(c[r][1] - rmax)
        e2 = jnp.exp(c[r][2] - rmax)
        e3 = jnp.exp(c[r][3] - rmax)
        inv_rsum = jnp.float32(1.0) / (e0 + e1 + e2 + e3)
        c[r][0] = e0 * inv_rsum + eps_f
        c[r][1] = e1 * inv_rsum + eps_f
        c[r][2] = e2 * inv_rsum + eps_f
        c[r][3] = e3 * inv_rsum + eps_f

    for j in range(4):
        inv_csum = jnp.float32(1.0) / (c[0][j] + c[1][j] + c[2][j] + c[3][j] + eps_f)
        c[0][j] = c[0][j] * inv_csum
        c[1][j] = c[1][j] * inv_csum
        c[2][j] = c[2][j] * inv_csum
        c[3][j] = c[3][j] * inv_csum

    # 5. Remaining (sinkhorn_iters - 1) iterations 100% resident in VPU registers
    for _ in range(sinkhorn_iters - 1):
        for r in range(4):
            inv_rsum = jnp.float32(1.0) / (c[r][0] + c[r][1] + c[r][2] + c[r][3] + eps_f)
            c[r][0] = c[r][0] * inv_rsum
            c[r][1] = c[r][1] * inv_rsum
            c[r][2] = c[r][2] * inv_rsum
            c[r][3] = c[r][3] * inv_rsum
        for j in range(4):
            inv_csum = jnp.float32(1.0) / (c[0][j] + c[1][j] + c[2][j] + c[3][j] + eps_f)
            c[0][j] = c[0][j] * inv_csum
            c[1][j] = c[1][j] * inv_csum
            c[2][j] = c[2][j] * inv_csum
            c[3][j] = c[3][j] * inv_csum

    # 6. Store comb[4, 4] back to out_ref[8..23]
    for r in range(4):
        for j in range(4):
            out_ref[8 + 4 * r + j] = c[r][j].astype(out_dtype)


def hc_split_sinkhorn_pallas(
    mixes: jax.Array,       # [M, 24]
    hc_scale: jax.Array,    # [3]
    hc_base: jax.Array,     # [24]
    *,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fused Pallas VMEM replacement for _hc_split_sinkhorn_torch (hc_mult=4)."""
    orig_dtype = mixes.dtype
    m, d = mixes.shape
    assert d == 24, f"Expected mixes last dim 24 (hc_mult=4), got {d}"

    tile_tokens = 1024  # 8 sublanes * 128 lanes = 1 native TPU v5p VREG
    num_tiles = (m + tile_tokens - 1) // tile_tokens
    m_pad = num_tiles * tile_tokens

    # Pack [M, 24] -> [num_tiles, 24, 8, 128] so every entry is (8, 128) VREG-aligned
    if m_pad > m:
        mixes_pad = jnp.pad(mixes, ((0, m_pad - m), (0, 0)))
    else:
        mixes_pad = mixes
    mixes_packed = jnp.transpose(mixes_pad.reshape(num_tiles, 8, 128, 24), (0, 3, 1, 2))

    scale_sm = jnp.pad(hc_scale.astype(jnp.float32).reshape(-1), (0, 5))
    base_sm = jnp.pad(hc_base.astype(jnp.float32).reshape(-1), (0, 8))

    out_packed = pl.pallas_call(
        functools.partial(_hc_sinkhorn_kernel, sinkhorn_iters=sinkhorn_iters, eps=eps),
        out_shape=jax.ShapeDtypeStruct(mixes_packed.shape, orig_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((None, 24, 8, 128), lambda i: (i, 0, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
            ],
            out_specs=pl.BlockSpec((None, 24, 8, 128), lambda i: (i, 0, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
        ),
        name="hc_split_sinkhorn_pallas",
    )(mixes_packed, scale_sm, base_sm)

    # Unpack [num_tiles, 24, 8, 128] -> [M, 24]
    out_flat = jnp.transpose(out_packed, (0, 2, 3, 1)).reshape(m_pad, 24)[:m]
    pre = out_flat[:, :4]
    post = out_flat[:, 4:8]
    comb = out_flat[:, 8:].reshape(m, 4, 4)
    return pre, post, comb
