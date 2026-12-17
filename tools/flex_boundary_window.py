"""Single-window BF16 packed causal forward for a prevalidated B1 layout.

Use prepare_packed before timing. Keep its callable and metadata together.
A layout that cannot fit the requested window uses the upstream CSR kernel.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

if __package__:
    from .flex_boundary import window_fits
else:
    from flex_boundary import window_fits


def _window_call(q, k, v, starts, *, rows, window, interpret):
    heads, size, dim = q.shape[1:]

    def offset(i):
        return 128 * jnp.maximum((i + 1) * (rows // 128) - window // 128, 0)

    def kernel(q_ref, k_ref, v_ref, start_ref, out_ref):
        i = pl.program_id(1)
        scale = jnp.float32(math.log2(math.e) / math.sqrt(dim))
        query = (q_ref[0, 0].astype(jnp.float32) * scale).astype(jnp.bfloat16)
        scores = lax.dot_general(
            query, k_ref[0, 0], (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        col = lax.broadcasted_iota(jnp.int32, (rows, window), 1) + offset(i)
        row = lax.broadcasted_iota(jnp.int32, (rows, window), 0) + i * rows
        mask = (col >= start_ref[...][:, None]) & (col <= row)
        scores = jnp.where(mask, scores, -jnp.inf)
        # Coverage is checked before dispatch. Each row includes its own key.
        prob = jnp.exp2(scores - jnp.max(scores, axis=1)[:, None])
        denom = jnp.sum(prob, axis=1)
        numerator = lax.dot(
            prob.astype(jnp.bfloat16), v_ref[0, 0], preferred_element_type=jnp.float32
        )
        out_ref[0, 0] = (numerator * (1.0 / denom)[:, None]).astype(jnp.bfloat16)

    q_spec = pl.BlockSpec((1, 1, rows, dim), lambda h, i: (0, h, i, 0))
    kv_spec = pl.BlockSpec(
        tuple(pl.Element(n) for n in (1, 1, window, dim)),
        lambda h, i: (0, h, offset(i), 0),
    )
    start_spec = pl.BlockSpec((rows,), lambda h, i: (i,))
    return pl.pallas_call(
        kernel, grid=(heads, size // rows),
        in_specs=[q_spec, kv_spec, kv_spec, start_spec], out_specs=q_spec,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=('parallel', 'parallel')),
        name='flex_attention_fwd', interpret=interpret,
    )(q, k, v, starts)


def prepare_packed(ids, *, rows, window, interpret=False):
    """Return (call, metadata, route) for shared B1 int32 contiguous IDs.

    Use jax.jit(call)(q, k, v, metadata). Rebuild for each new packing.
    Expects equal head counts, D128, no bias, and BF16 inputs scaled in-kernel.
    The fallback uses the original P08 packed tiles for lengths divisible by 2048.
    """
    raw = np.asarray(ids)
    if raw.ndim != 2 or raw.shape[0] != 1 or raw.dtype != np.int32:
        raise ValueError('expected B1 int32 IDs')
    size = raw.shape[1]
    if not size or size % 2048:
        raise ValueError('expected a positive sequence length divisible by 2048')
    changes = np.flatnonzero(raw[0, 1:] != raw[0, :-1]) + 1
    edges = np.r_[0, changes, size]
    lengths = np.diff(edges).tolist()
    if np.unique(raw[0, edges[:-1]]).size != len(lengths):
        raise ValueError('repeated disjoint ids require the generic ID path')
    if min(rows, window) <= 0 or rows % 128 or window % 128:
        raise ValueError('expected positive multiples of 128')
    fits = window_fits(lengths, rows, window)
    if fits:
        metadata = np.repeat(edges[:-1], lengths).astype(np.int32)
        metadata = jnp.asarray(metadata)
    else:
        from pallas_kernels.kernels.attention_common import SegmentIds
        from pallas_kernels.kernels.flash_attention import BlockSizes
        from pallas_kernels.kernels.flex_attention import build_flex_tile_schedule, flex_attention
        shared = jnp.asarray(raw)
        tiles = BlockSizes(block_q=512, block_k_major=2048, block_k=512)
        metadata = build_flex_tile_schedule(
            SegmentIds(shared, shared), batch_size=1, q_seq_len=size, kv_seq_len=size,
            block_q=512, block_k_major=2048, block_k=512, causal=True,
            contiguous_segments=True,
        )

    def public_call(q, k, v, schedule):
        if (q.ndim != 4 or q.shape != k.shape or q.shape != v.shape
                or q.shape[0] != 1 or q.shape[2:] != (size, 128)
                or not q.dtype == k.dtype == v.dtype == jnp.bfloat16):
            raise ValueError('expected equal BF16 [1,H,S,128] tensors for this plan')
        if fits:
            return _window_call(q, k, v, schedule, rows=rows, window=window, interpret=interpret)
        return flex_attention(q, k, v, block_sizes=tiles, schedule=schedule, causal=True,
                              contiguous_segments=True, interpret_mode=interpret)

    return public_call, metadata, 'window' if fits else 'p08'
