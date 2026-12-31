import os
import sglang_tpu

pkg = os.path.dirname(sglang_tpu.__file__)

CLAMP_EXPR = "min(vmem_limit_bytes, max(32 * 1024 * 1024, pltpu.get_tpu_info().vmem_capacity_bytes - 4 * 1024 * 1024))"

# 1. Clamp vmem_limit_bytes in dsv4 attention & topk kernels for TPU v5p (64 MiB VMEM, 65,472 KiB scoped cap)
for rel in [
    "dsv4/core_attention/mla.py",
    "dsv4/core_attention/mla_swa.py",
    "dsv4/core_attention/sparse_mla.py",
    "dsv4/streamindex_topk/streamindex_topk.py",
]:
    p = os.path.join(pkg, rel)
    txt = open(p).read()
    if CLAMP_EXPR not in txt:
        cnt = txt.count("vmem_limit_bytes=vmem_limit_bytes,")
        new_txt = txt.replace(
            "vmem_limit_bytes=vmem_limit_bytes,",
            f"vmem_limit_bytes={CLAMP_EXPR},",
        )
        assert cnt > 0 and new_txt != txt, f"No replacement in {rel}"
        open(p, "w").write(new_txt)
        print(f"Patched {rel} ({cnt} sites)")

# 2. Clamp DEFAULT_VMEM_LIMIT_BYTES usage in dsv4/rope.py
p_rope = os.path.join(pkg, "dsv4/rope.py")
txt = open(p_rope).read()
ROPE_CLAMP = "min(DEFAULT_VMEM_LIMIT_BYTES, max(32 * 1024 * 1024, pltpu.get_tpu_info().vmem_capacity_bytes - 4 * 1024 * 1024))"
if ROPE_CLAMP not in txt:
    cnt = txt.count("vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,")
    new_txt = txt.replace(
        "vmem_limit_bytes=DEFAULT_VMEM_LIMIT_BYTES,",
        f"vmem_limit_bytes={ROPE_CLAMP},",
    )
    assert cnt > 0 and new_txt != txt, "No replacement in dsv4/rope.py"
    open(p_rope, "w").write(new_txt)
    print(f"Patched dsv4/rope.py ({cnt} sites)")

# 3. Clamp _PREFILL_VMEM_LIMIT_BYTES in kernels/mhc.py
p_mhc = os.path.join(pkg, "kernels/mhc.py")
txt = open(p_mhc).read()
MHC_CLAMP = 'params["vmem_limit_bytes"] = min(_PREFILL_VMEM_LIMIT_BYTES, max(32 * 1024 * 1024, pltpu.get_tpu_info().vmem_capacity_bytes - 4 * 1024 * 1024))'
if MHC_CLAMP not in txt:
    new_txt = txt.replace(
        'params["vmem_limit_bytes"] = _PREFILL_VMEM_LIMIT_BYTES',
        MHC_CLAMP,
    )
    assert new_txt != txt, "No replacement in kernels/mhc.py"
    open(p_mhc, "w").write(new_txt)
    print("Patched kernels/mhc.py")

# 4. Clamp vmem_limit_bytes=info.vmem_capacity_bytes in models/deepseek_v41/kernels/index_candidates/sparse.py
p_sp = os.path.join(pkg, "models/deepseek_v41/kernels/index_candidates/sparse.py")
txt = open(p_sp).read()
SP_CLAMP = "vmem_limit_bytes=max(32 * 1024 * 1024, info.vmem_capacity_bytes - 4 * 1024 * 1024),"
if SP_CLAMP not in txt:
    assert "vmem_limit_bytes=info.vmem_capacity_bytes," in txt
    open(p_sp, "w").write(txt.replace("vmem_limit_bytes=info.vmem_capacity_bytes,", SP_CLAMP))
    print("Patched models/deepseek_v41/kernels/index_candidates/sparse.py")

# 5. Add exact VPU/XLA fallback in dsv4/sparsecore_topk.py when sc.num_lanes != LANES (TPU v5p has 8 lanes)
p_sc = os.path.join(pkg, "dsv4/sparsecore_topk.py")
txt = open(p_sc).read()
if "def _vpu_topk_exact(" not in txt:
    fallback_code = '''
def _vpu_topk_exact(
    scores: jax.Array,
    k: int,
    row_lengths: jax.Array,
    *,
    return_scores: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Exact VPU/XLA top-k fallback when SparseCore lane count != LANES (e.g. TPU v5p)."""
    b, n = scores.shape
    scores_f32 = (
        scores
        if scores.dtype == jnp.float32
        else jax.lax.bitcast_convert_type(scores, jnp.float32)
    )
    col_idx = jnp.arange(n, dtype=jnp.int32)[None, :]
    valid_col = col_idx < row_lengths[:, None]
    masked_scores = jnp.where(
        valid_col,
        jnp.maximum(scores_f32, jnp.float32(-3.4e38)),
        jnp.float32(-jnp.inf),
    )
    _, top_idxs = jax.lax.top_k(masked_scores, k)
    valid_pick = (top_idxs < row_lengths[:, None]) & (
        jnp.arange(k, dtype=jnp.int32)[None, :] < row_lengths[:, None]
    )
    sort_key = jnp.where(valid_pick, top_idxs.astype(jnp.int32), jnp.int32(n))
    if return_scores:
        raw_bits = (
            scores
            if scores.dtype == jnp.int32
            else jax.lax.bitcast_convert_type(scores, jnp.int32)
        )
        picked_bits = jnp.take_along_axis(raw_bits, top_idxs, axis=-1)
        sorted_idxs, sorted_bits = jax.lax.sort_key_val(
            sort_key, picked_bits, dimension=-1
        )
        is_valid = sorted_idxs < n
        out_idxs = jnp.where(is_valid, sorted_idxs, jnp.int32(-1))
        out_bits = jnp.where(is_valid, sorted_bits, jnp.int32(BITS_NEG_INF))
        return out_idxs, out_bits
    sorted_idxs = jnp.sort(sort_key, axis=-1)
    return jnp.where(sorted_idxs < n, sorted_idxs, jnp.int32(-1))


'''
    target = "    p = _pick_partition(b, n, k)"
    replacement = """    sc = pltpu.get_tpu_info().sparse_core
    if sc is None or sc.num_lanes != LANES:
        return _vpu_topk_exact(scores, k, row_lengths, return_scores=return_scores)

    p = _pick_partition(b, n, k)"""
    assert target in txt
    idx = txt.index("def sparsecore_topk(")
    dec_idx = txt.rindex("@functools.partial(", 0, idx)
    new_txt = txt[:dec_idx] + fallback_code + txt[dec_idx:]
    new_txt = new_txt.replace(target, replacement, 1)
    open(p_sc, "w").write(new_txt)
    print("Patched dsv4/sparsecore_topk.py")

# 6. Port models/deepseek_v41/kernels/csa2/csa2.py to TPU v5p (VMEM accumulators + lax.dot_general when num_accumulators == 0)
p_csa2 = os.path.join(pkg, "models/deepseek_v41/kernels/csa2/csa2.py")
txt = open(p_csa2).read()
if "_use_hw_acc" not in txt:
    old_alloc = """    accumulators = tuple(
        tuple(
            jax.empty_ref(
                jax.ShapeDtypeStruct((mxu_heads, 256), jnp.float32),
                memory_space=pltpu.ACC(mxu),
            )
            for _ in range(2 * bq)
        )
        for mxu in range(2)
    )"""
    new_alloc = """    _use_hw_acc = pltpu.get_tpu_info().num_accumulators > 0
    if _use_hw_acc:
        accumulators = tuple(
            tuple(
                jax.empty_ref(
                    jax.ShapeDtypeStruct((mxu_heads, 256), jnp.float32),
                    memory_space=pltpu.ACC(mxu),
                )
                for _ in range(2 * bq)
            )
            for mxu in range(2)
        )
        def _mm_push_rhs(rhs, slot, mxu, transpose=False):
            pltpu.matmul_push_rhs(rhs, slot, mxu, transpose=transpose)
        def _mm_acc_lhs(mxu, acc_idx, lhs, load_staged_rhs=None):
            pltpu.matmul_acc_lhs(
                accumulators[mxu][acc_idx], lhs, load_staged_rhs=load_staged_rhs
            )
        def _mm_pop(mxu, acc_idx):
            return pltpu.matmul_pop(accumulators[mxu][acc_idx])
    else:
        accumulators = tuple(
            tuple(
                jax.empty_ref(
                    jax.ShapeDtypeStruct((mxu_heads, 256), jnp.float32),
                    memory_space=pltpu.VMEM,
                )
                for _ in range(2 * bq)
            )
            for _ in range(2)
        )
        _staged_rhs = tuple(
            tuple(
                jax.empty_ref(
                    jax.ShapeDtypeStruct((256, 256), jnp.bfloat16),
                    memory_space=pltpu.VMEM,
                )
                for _ in range(2)
            )
            for _ in range(2)
        )
        _active_slot = [0, 0]
        _zeros_acc = jnp.zeros((mxu_heads, 256), jnp.float32)
        for _m in range(2):
            for _i in range(2 * bq):
                accumulators[_m][_i][...] = _zeros_acc
        def _mm_push_rhs(rhs, slot, mxu, transpose=False):
            _staged_rhs[mxu][slot][...] = rhs.T if transpose else rhs
        def _mm_acc_lhs(mxu, acc_idx, lhs, load_staged_rhs=None):
            if load_staged_rhs is not None:
                _active_slot[mxu] = load_staged_rhs
            rhs = _staged_rhs[mxu][_active_slot[mxu]][...]
            prod = lax.dot_general(
                lhs, rhs, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            accumulators[mxu][acc_idx][...] = accumulators[mxu][acc_idx][...] + prod
        def _mm_pop(mxu, acc_idx):
            val = accumulators[mxu][acc_idx][...]
            accumulators[mxu][acc_idx][...] = jnp.zeros((mxu_heads, 256), jnp.float32)
            return val"""
    assert old_alloc in txt, "old_alloc not found in csa2.py"
    txt = txt.replace(old_alloc, new_alloc, 1)

    # Replace all pltpu.matmul_push_rhs / acc_lhs / pop sites cleanly
    sites = [
        ("pltpu.matmul_pop(accumulators[mxu][bq + i])[:heads]", "_mm_pop(mxu, bq + i)[:heads]"),
        ("pltpu.matmul_pop(accumulators[mxu][r])[:heads]", "_mm_pop(mxu, r)[:heads]"),
        (
            """pltpu.matmul_push_rhs(
                    (swa_work[1 - bank])[:, pl.ds(mxu * 256, 256)],
                    1,
                    mxu,
                    transpose=True,
                )""",
            """_mm_push_rhs(
                    (swa_work[1 - bank])[:, pl.ds(mxu * 256, 256)],
                    1,
                    mxu,
                    transpose=True,
                )""",
        ),
        (
            "pltpu.matmul_push_rhs(swa_ref[:, ks], 0, mxu, transpose=True)",
            "_mm_push_rhs(swa_ref[:, ks], 0, mxu, transpose=True)",
        ),
        (
            """pltpu.matmul_acc_lhs(
                        accumulators[mxu][r],
                        lhs,
                        load_staged_rhs=(0 if first_tile else 1) if r == 0 else None,
                    )""",
            """_mm_acc_lhs(
                        mxu,
                        r,
                        lhs,
                        load_staged_rhs=(0 if first_tile else 1) if r == 0 else None,
                    )""",
        ),
        (
            """pltpu.matmul_push_rhs(
                        main_kv_ref[i, ns, ks], tile_index % 2, mxu, transpose=True
                    )""",
            """_mm_push_rhs(
                        main_kv_ref[i, ns, ks], tile_index % 2, mxu, transpose=True
                    )""",
        ),
        (
            """pltpu.matmul_acc_lhs(
                        accumulators[mxu][r],
                        lhs,
                        load_staged_rhs=tile_index % 2,
                    )""",
            """_mm_acc_lhs(
                        mxu,
                        r,
                        lhs,
                        load_staged_rhs=tile_index % 2,
                    )""",
        ),
        (
            """pltpu.matmul_push_rhs(
                        main_kv_ref[i, ks, ns], tile_index % 2, mxu, transpose=False
                    )""",
            """_mm_push_rhs(
                        main_kv_ref[i, ks, ns], tile_index % 2, mxu, transpose=False
                    )""",
        ),
        (
            """pltpu.matmul_acc_lhs(
                        accumulators[mxu][bq + r],
                        lhs,
                        load_staged_rhs=tile_index % 2,
                    )""",
            """_mm_acc_lhs(
                        mxu,
                        bq + r,
                        lhs,
                        load_staged_rhs=tile_index % 2,
                    )""",
        ),
        (
            "pltpu.matmul_push_rhs(swa_ref[:, pl.ds(mxu * 256, 256)], 0, mxu)",
            "_mm_push_rhs(swa_ref[:, pl.ds(mxu * 256, 256)], 0, mxu)",
        ),
        (
            """pltpu.matmul_acc_lhs(
                        accumulators[mxu][bq + r],
                        lhs,
                        load_staged_rhs=0 if r == 0 else None,
                    )""",
            """_mm_acc_lhs(
                        mxu,
                        bq + r,
                        lhs,
                        load_staged_rhs=0 if r == 0 else None,
                    )""",
        ),
        (
            """        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),""",
            """        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
            vmem_limit_bytes=max(32 * 1024 * 1024, pltpu.get_tpu_info().vmem_capacity_bytes - 4 * 1024 * 1024),
        ),""",
        ),
    ]
    for old, new in sites:
        assert old in txt, f"csa2.py site not found:\n{old}"
        txt = txt.replace(old, new)
    assert "pltpu.ACC" not in txt and "pltpu.matmul_" not in txt or "_use_hw_acc" in txt
    # Verify no stray unguarded pltpu.matmul_ calls remain outside the _use_hw_acc branch
    rest = txt.split("def _mm_pop(mxu, acc_idx):", 2)[-1]
    assert "pltpu.matmul_" not in rest and "pltpu.ACC" not in rest, "Stray pltpu.matmul_/ACC found in csa2.py!"
    open(p_csa2, "w").write(txt)
    print("Patched models/deepseek_v41/kernels/csa2/csa2.py (TPU v5p VMEM accumulator port)")

# 7. Enable bit-exact packed FP4 (E2M1FN) W4A16 VMEM dequantization in gmm_v2.py on TPUs without FP8 MXU (v5p)
p_gmm = os.path.join(pkg, "moe/pallas/gmm_v2.py")
txt = open(p_gmm).read()
if "def _unpack_fp4_e2m1fn_vpu(" not in txt:
    old_w4a16 = "    fp4_w4a16 = packed_fp4 and block_size <= 128"
    new_w4a16 = "    fp4_w4a16 = packed_fp4 and (block_size <= 128 or pltpu.get_tpu_info().fp8_ops_per_second <= 0)"
    if new_w4a16 not in txt:
        assert old_w4a16 in txt
        txt = txt.replace(old_w4a16, new_w4a16, 1)
    helper = """def _unpack_fp4_e2m1fn_vpu(w):
    # Bit-exact E2M1FN unpack via hardware int4 sub-element unpack on TPUs without native f4E2M1FN (e.g. v5p).
    nib = pltpu.bitcast(w, jnp.int4).astype(jnp.int32) & jnp.int32(0xF)
    sign = jnp.left_shift(nib & jnp.int32(8), 28)
    mag = nib & jnp.int32(7)
    exp_mant = jnp.where(
        mag == 0,
        jnp.int32(0),
        jnp.where(mag == 1, jnp.int32(0x3F000000), jnp.left_shift(mag + 252, 22)),
    )
    return lax.bitcast_convert_type(sign | exp_mant, jnp.float32).astype(jnp.bfloat16)


"""
    old1 = """    def get_weight(self, packing_dtype: jnp.dtype | None = None):
        w = self.weight[...]
        if packing_dtype is not None:
            w = pltpu.bitcast(w, packing_dtype)
        return w"""
    new1 = """    def get_weight(self, packing_dtype: jnp.dtype | None = None):
        w = self.weight[...]
        if packing_dtype is not None:
            if packing_dtype == jnp.float4_e2m1fn.dtype and pltpu.get_tpu_info().fp8_ops_per_second <= 0:
                w = _unpack_fp4_e2m1fn_vpu(w)
            else:
                w = pltpu.bitcast(w, packing_dtype)
        return w"""
    old2 = """    def get_weight(self, packing_dtype: jnp.dtype | None = None):
        w = self.gate.weight[...]
        w_up = self.up.weight[...]
        if packing_dtype is not None:
            w = pltpu.bitcast(w, packing_dtype)
            w_up = pltpu.bitcast(w_up, packing_dtype)"""
    new2 = """    def get_weight(self, packing_dtype: jnp.dtype | None = None):
        w = self.gate.weight[...]
        w_up = self.up.weight[...]
        if packing_dtype is not None:
            if packing_dtype == jnp.float4_e2m1fn.dtype and pltpu.get_tpu_info().fp8_ops_per_second <= 0:
                w = _unpack_fp4_e2m1fn_vpu(w)
                w_up = _unpack_fp4_e2m1fn_vpu(w_up)
            else:
                w = pltpu.bitcast(w, packing_dtype)
                w_up = pltpu.bitcast(w_up, packing_dtype)"""
    assert old1 in txt and old2 in txt
    pos = txt.index("class WeightsRef")
    dec = txt.rindex("@", 0, pos)
    dec = txt.rindex("@", 0, dec - 1)
    txt = txt[:dec] + helper + txt[dec:]
    txt = txt.replace(old1, new1, 1).replace(old2, new2, 1)
    open(p_gmm, "w").write(txt)
    print("Patched moe/pallas/gmm_v2.py (bit-exact FP4 E2M1FN W4A16 VMEM unpacker)")

# 8. Enable multi-node per_node shared host Engram tables on TPU v5p (nnodes=4, 4 local ranks/host)
srt_root = "/sgl-workspace/sglang/python/sglang/srt"

# 8a. Allow replication='per_node' with nnodes > 1 in deepseek_v4_hook.py
p_hook = f"{srt_root}/arg_groups/deepseek_v4_hook.py"
txt = open(p_hook).read()
old_chk = "    if config.replication == EngramReplication.PER_NODE and cfg.nnodes > 1:"
new_chk = "    if False and config.replication == EngramReplication.PER_NODE and cfg.nnodes > 1:"
if new_chk not in txt:
    assert old_chk in txt, "old_chk not found in deepseek_v4_hook.py"
    open(p_hook, "w").write(txt.replace(old_chk, new_chk, 1))
    print("Patched deepseek_v4_hook.py (allow multi-node per_node Engram)")

# 8b. Make _HostTable._open_shared_fd and EngramEmbedding row_start node-local when nnodes > 1
p_eng = f"{srt_root}/layers/engram.py"
txt = open(p_eng).read()
if "_engram_local_tp(" not in txt:
    old_fd = """    def _open_shared_fd(self, nbytes: int, name: str) -> int:
        owner = None
        if self.group.rank_in_group == 0:
            fd = os.memfd_create(name, 0)
            os.ftruncate(fd, nbytes)
            owner = (os.getpid(), fd)
        pid, owner_fd = self.group.broadcast_object(owner, src=0)
        if self.group.rank_in_group == 0:
            return fd
        try:
            return os.open(f"/proc/{pid}/fd/{owner_fd}", os.O_RDWR)
        except OSError as e:
            raise RuntimeError(
                "engram host table: cannot open rank 0's memfd through /proc; the "
                "TP ranks must share a PID namespace"
            ) from e"""
    new_fd = """    def _open_shared_fd(self, nbytes: int, name: str) -> int:
        local_size = int(os.environ.get("TORCH_TPU_DEVICES_PER_HOST", self.group.world_size))
        if local_size >= self.group.world_size:
            owner = None
            if self.group.rank_in_group == 0:
                fd = os.memfd_create(name, 0)
                os.ftruncate(fd, nbytes)
                owner = (os.getpid(), fd)
            pid, owner_fd = self.group.broadcast_object(owner, src=0)
            if self.group.rank_in_group == 0:
                return fd
            try:
                return os.open(f"/proc/{pid}/fd/{owner_fd}", os.O_RDWR)
            except OSError as e:
                raise RuntimeError(
                    "engram host table: cannot open rank 0's memfd through /proc; the "
                    "TP ranks must share a PID namespace"
                ) from e
        # Multi-node per_node: one shared memfd per physical host (local_rank 0..local_size-1).
        local_rank = self.group.rank_in_group % local_size
        info_path = f"/tmp/sglang_engram_fd_{name}.info"
        fd = -1
        if local_rank == 0:
            fd = os.memfd_create(name, 0)
            os.ftruncate(fd, nbytes)
            with open(info_path, "w") as f:
                f.write(f"{os.getpid()} {fd}")
        self.group.barrier()
        if local_rank != 0:
            pid_s, fd_s = open(info_path).read().strip().split()
            fd = os.open(f"/proc/{pid_s}/fd/{fd_s}", os.O_RDWR)
        self.group.barrier()
        if local_rank == 0:
            try:
                os.unlink(info_path)
            except OSError:
                pass
        return fd"""
    assert old_fd in txt, "old_fd not found in engram.py"
    txt = txt.replace(old_fd, new_fd, 1)

    old_shard = """        config = resolve_engram_config(len(column_bounds) - 1)
        self.lookup = config.lookup"""
    new_shard = """        config = resolve_engram_config(len(column_bounds) - 1)
        self.lookup = config.lookup
        if config.replication == EngramReplication.PER_NODE:
            _local_sz = int(os.environ.get("TORCH_TPU_DEVICES_PER_HOST", self.tp_size))
            if 0 < _local_sz < self.tp_size:
                self.row_start, row_end = shard_range(
                    num_embeddings, column_bounds, tp_rank % _local_sz, _local_sz
                )
                self.rows = row_end - self.row_start"""
    assert old_shard in txt, "old_shard not found in engram.py"
    txt = txt.replace(old_shard, new_shard, 1)
    # Marker comment
    txt += "\n# _engram_local_tp()\n"
    open(p_eng, "w").write(txt)
    print("Patched layers/engram.py (multi-node per_node shared memfd + local row range)")

# 8c. Match node-local row range in sglang_tpu/models/deepseek_v41/loader.py
p_ldr = os.path.join(pkg, "models/deepseek_v41/loader.py")
txt = open(p_ldr).read()
old_ldr = """        row_ranges = (
            engram_row_ranges(
                tables,
                layout=layout,
                tp_rank=parallel.tp_rank,
                tp_size=parallel.tp_size,
            )
            if tables
            else {}
        )"""
new_ldr = """        import os as _os
        from sglang.srt.layers.engram import EngramReplication, resolve_engram_config
        _eng_cfg = resolve_engram_config(len(layout.column_bounds(0)) - 1)
        _tp_rank, _tp_size = parallel.tp_rank, parallel.tp_size
        if _eng_cfg.replication == EngramReplication.PER_NODE:
            _local_sz = int(_os.environ.get("TORCH_TPU_DEVICES_PER_HOST", _tp_size))
            if 0 < _local_sz < _tp_size:
                _tp_rank, _tp_size = _tp_rank % _local_sz, _local_sz
        row_ranges = (
            engram_row_ranges(
                tables,
                layout=layout,
                tp_rank=_tp_rank,
                tp_size=_tp_size,
            )
            if tables
            else {}
        )"""
if "_eng_cfg.replication == EngramReplication.PER_NODE" not in txt:
    assert old_ldr in txt, "old_ldr not found in loader.py"
    open(p_ldr, "w").write(txt.replace(old_ldr, new_ldr, 1))
    print("Patched models/deepseek_v41/loader.py (node-local Engram row ranges for per_node)")


