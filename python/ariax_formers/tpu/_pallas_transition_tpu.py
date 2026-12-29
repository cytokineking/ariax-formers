# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Fused Pallas Mosaic TPU BF16 PairTransition kernel (zero ``[N, N, 512]`` HBM).

Replaces AlphaFold 2 / Evoformer ``PairTransition``:
    LayerNorm(x [N, N, C]) -> Linear1(C -> H) -> ReLU -> Linear2(H -> C) (+ x)
with a single tiled Mosaic TPU kernel (100% BF16xBF16->FP32 accumulation):

- **Forward**: ``BlockSpec((bi, N, C))``, FP32 centered LayerNorm (or fast
  variance), sub-chunked ``M = bi * N`` in ``m_tile`` strips so the intermediate
  ``[N, N, H]`` tensor (419 MiB at ``N=640, H=512``) NEVER touches HBM.
  Total forward HBM traffic: ``2x pair_bytes`` (+ tiny weights/biases).
- **Backward** (exact ``custom_vjp``): reads ONLY ``x`` and ``dy``, recomputes
  ``x_ln`` and ``h = relu(x_ln @ w1 + b1)`` in VMEM, writes ``dx``, and
  FP32-VMEM-accumulates ``dW1, db1, dW2, db2, dLN_s, dLN_o`` across tiles.
  On ``v5p`` Megacore, splits rows across both TensorCores via
  ``grid=(2, nb // 2)`` with ``dimension_semantics=("parallel", "arbitrary")``
  and sums the 2 partial parameter gradients outside Pallas (~1 MiB).
  Total backward HBM traffic: ``3x pair_bytes`` (``5x`` total vs ``14x`` stock).
"""
from __future__ import annotations

import contextlib
import functools
import os
import threading
import warnings

import jax
from jax._src.interpreters import batching, partial_eval as pe
from jax.ad_checkpoint import checkpoint_name
from jax.extend import core as jec
from jax.interpreters import mlir
import jax.numpy as jnp
import numpy as np

from ariax_formers.tpu import _env as _tpu_env, _tpu
from ariax_formers.tpu._pallas_tpu import (
    _cos_sim_np,
    _device_identity,
    _disk_qual_key,
    _in_non_eval_trace,
    _is_tpu,
    _is_v5p_chip,
    _pkg_version,
    _round_pair_delta,
    _top_level_eval_ctx,
)
from ariax_formers.tpu._pallas_tpu_ops import (
    _has_pltpu,
    _ln_stats,
    resolve_interpret_mode,
)

# Conservative VMEM budgets leaving margin for compiler temporaries/double buffering.
_TRANS_VMEM_LIMIT_V5P_MIB: int = 48
_TRANS_VMEM_LIMIT_DEFAULT_MIB: int = 95
_DEFAULT_M_TILE: int = 2048
PAIR_TRANS_RELU_MASK_ENV: str = "AFM_TPU_PAIR_TRANS_RELU_MASK"
PAIR_TRANS_RELU_MASK_CKPT_NAME: str = "tpu_pair_trans_relu_mask"

_TRANS_SELFTEST_LOCK = threading.Lock()
_TRANS_SELFTEST_CACHE: dict[tuple, bool] = {}

_is_tpu_backend = _is_tpu


def resolve_pair_trans_relu_mask(
    save_relu_mask: bool | str = "auto",
    *,
    is_v5p: bool | None = None,
) -> bool:
    """Resolve 1-bit ReLU predicate tape policy (``BC2_TPU_PAIR_TRANS_RELU_MASK``).

    Live Stage-1 TPU calibration measured +335..817 ms regressions from VPU
    bit-pack/unpack overhead on v6e and v5e, so ``'auto'`` defaults to ``False``
    across all TPU SKUs (strictly opt-in via ``BC2_TPU_PAIR_TRANS_RELU_MASK=1``).
    """
    _ = is_v5p
    if isinstance(save_relu_mask, (bool, np.bool_)):
        return bool(save_relu_mask)
    mode = str(save_relu_mask).strip().lower()
    if mode in ("auto", ""):
        env_raw = _tpu_env.get_tpu_env(PAIR_TRANS_RELU_MASK_ENV, "auto").strip().lower()
        if env_raw in ("1", "true", "yes", "on"):
            return True
        if env_raw in ("0", "false", "no", "off", "auto", ""):
            return False
        raise ValueError(
            f"Unsupported {PAIR_TRANS_RELU_MASK_ENV}={env_raw!r}; expected auto, 0, or 1"
        )
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Unsupported save_relu_mask={save_relu_mask!r}; expected bool or 'auto'/'0'/'1'"
    )


def _pack_relu_mask_u32(mask_bool: jax.Array, m: int, w: int) -> jax.Array:
    """Pack ``bool[M, 32*W]`` into ``uint32[M, W]`` (bit-plane layout, zero strided extracts).

    Bit ``b`` (0..31) of word ``w_i`` stores predicate ``mask_bool[m_i, b * W + w_i]``.
    Preserves exact ``> 0.0`` semantics for ``+0.0``, ``-0.0``, subnormals, and ``NaN``.
    """
    acc = jnp.zeros((m, w), dtype=jnp.uint32)
    for b in range(32):
        bit = jnp.full((m, w), jnp.uint32(1 << b), dtype=jnp.uint32)
        acc = jnp.where(mask_bool[:, b * w : (b + 1) * w], jax.lax.bitwise_or(acc, bit), acc)
    return acc


def _apply_packed_relu_mask_u32(dh_pre: jax.Array, mask_u32: jax.Array, m: int, w: int) -> jax.Array:
    """Mask ``float32[M, 32*W]`` with bit-plane-packed ``uint32[M, W]`` predicate."""
    zeros = jnp.zeros((m, w), dtype=dh_pre.dtype)
    parts = [
        jnp.where(
            jax.lax.bitwise_and(mask_u32, jnp.uint32(1 << b)) != jnp.uint32(0),
            dh_pre[:, b * w : (b + 1) * w],
            zeros,
        )
        for b in range(32)
    ]
    return jnp.concatenate(parts, axis=-1)


def _tpu_hw_caps() -> tuple[float, bool, bool]:
    """Return ``(vmem_mib_per_core, is_v5p, is_megacore)``."""
    if not _is_tpu_backend():
        return 128.0, False, False
    try:
        from ariax_formers.tpu import _accel_tpu

        ti = _accel_tpu.tpu_info()
        if ti is not None:
            cv = getattr(ti, "chip_version", None)
            chip_label = getattr(cv, "value", str(cv)) if cv is not None else ""
            is_v5p = _is_v5p_chip(chip_label)
            is_mc = bool(getattr(ti, "is_megacore", False)) or is_v5p
            vmem_b = getattr(ti, "vmem_capacity_bytes", None)
            vmem_mib = float(vmem_b) / (1024.0 ** 2) if (vmem_b and int(vmem_b) > 0) else (64.0 if is_v5p else 128.0)
            if is_v5p:
                vmem_mib = min(vmem_mib, 64.0)
            return vmem_mib, is_v5p, is_mc
    except Exception:
        pass
    return 64.0, False, False


def _effective_m_chunk(bi: int, n: int, m_tile: int) -> int:
    """Return actual worst-case row-aligned chunk size used by PairTransition kernels."""
    m_total = int(bi) * int(n)
    if int(m_tile) >= m_total:
        return m_total
    rows_per_chunk = max(1, int(m_tile) // int(n))
    return min(int(bi), rows_per_chunk) * int(n)


def _est_transition_bwd_vmem_bytes(
    bi: int,
    n: int,
    c: int,
    h: int,
    m_tile: int,
    *,
    ds_kind: str = "none",
    ds_item_bytes: int = 0,
    act_only: bool = False,
    save_relu_mask: bool = False,
) -> int:
    """Conservative VMEM peak estimate for PairTransition backward tile."""
    bi_i, n_i, c_i, h_i = int(bi), int(n), int(c), int(h)
    pair_tile_b = bi_i * n_i * c_i * 2
    io_dbl_b = pair_tile_b * 6  # double-buffered x, dy, dx (BF16)
    mask_io_b = 0
    if save_relu_mask and h_i >= 32 and h_i % 32 == 0:
        h_words = h_i // 32
        w_pad = ((h_words + 127) // 128) * 128
        mask_io_b = bi_i * n_i * w_pad * 4 * 2  # conservative padded double-buffered uint32 mask tile
    ds_io_b = 0
    ds_work_b = 0
    mt = _effective_m_chunk(bi_i, n_i, int(m_tile))
    if ds_kind == "ij":
        n_pad = ((n_i + 127) // 128) * 128
        ds_io_b = bi_i * n_pad * (int(ds_item_bytes) + 4) * 2
        ds_work_b = mt * (c_i * (4 if act_only else 8) + 4)
    elif ds_kind == "ijc":
        ds_io_b = bi_i * n_i * c_i * (int(ds_item_bytes) + 4) * 2
        ds_work_b = mt * (c_i * (4 if act_only else 8))
    elif ds_kind == "scalar":
        ds_io_b = (int(ds_item_bytes) + 4) * 2 + 4
        ds_work_b = mt * (c_i * 4)
    weights_b = (c_i * h_i * 2) * 2 + (c_i + h_i) * 16
    acc_b = 0 if act_only else (c_i * h_i * 2 + h_i + 3 * c_i) * 4 * 2
    # Full: x_f32, xhat_f32, x_ln_bf, h_pre_bf, h_bf, dy_f32, dh_f32, dh_bf, dx_ln_f32, dx_f32
    # Act-only: drops h_bf and param-grad accumulators.
    work_b = mt * (c_i * 22 + h_i * (8 if act_only else 12)) + ds_work_b
    return io_dbl_b + mask_io_b + ds_io_b + weights_b + acc_b + work_b


def _select_transition_tiles(
    n: int,
    c: int,
    h: int,
    *,
    vmem_mib_available: float = 128.0,
    is_v5p: bool = False,
    bi_override: int | None = None,
    m_tile_override: int | None = None,
    ds_kind: str = "none",
    ds_item_bytes: int = 0,
    act_only: bool = False,
    save_relu_mask: bool = False,
) -> tuple[int, int, int]:
    """Select Mosaic-valid ``(bi, m_tile, vmem_limit_mib)`` for ``[N, N, C] -> H -> C``."""
    n_i = int(n)
    c_i = int(c)
    h_i = int(h)
    vmem_cap = _TRANS_VMEM_LIMIT_V5P_MIB if (is_v5p or vmem_mib_available <= 64.0) else _TRANS_VMEM_LIMIT_DEFAULT_MIB
    vmem_lim = max(8, min(vmem_cap, int(float(vmem_mib_available) * 0.78)))
    budget_b = int(vmem_lim * 1024 * 1024 * 0.90)

    def _est(bi_v: int, mt_v: int) -> int:
        return _est_transition_bwd_vmem_bytes(
            bi_v, n_i, c_i, h_i, mt_v, ds_kind=ds_kind, ds_item_bytes=ds_item_bytes,
            act_only=act_only, save_relu_mask=save_relu_mask,
        )

    if bi_override is not None:
        bi = max(1, min(int(bi_override), n_i))
    elif n_i < 8:
        bi = n_i
    elif n_i <= 256:
        bi = 32 if n_i >= 32 else max(8, (n_i // 8) * 8)
    else:
        bi = 16

    # Ensure even grid count on v5p Megacore when splitting rows cleanly.
    if is_v5p and bi_override is None and bi >= 16:
        nb = (n_i + bi - 1) // bi
        if nb % 2 == 1:
            bi = bi // 2

    if m_tile_override is not None:
        m_tile = max(8, int(m_tile_override))
    else:
        m_tile = _DEFAULT_M_TILE

    min_mt = min(n_i, 512)
    while _est(bi, m_tile) > budget_b and m_tile > min_mt:
        m_tile = max(min_mt, m_tile // 2)
    while _est(bi, m_tile) > budget_b and bi >= 16:
        bi = bi // 2
    min_mt_small = min(n_i, 128)
    while _est(bi, m_tile) > budget_b and m_tile > min_mt_small:
        m_tile = max(min_mt_small, m_tile // 2)

    m_total = bi * n_i
    if m_total <= 4096 and m_tile_override is None:
        if _est(bi, m_total) <= budget_b:
            m_tile = m_total

    return int(bi), int(max(1, min(m_tile, m_total))), int(vmem_lim)


def _chunk_bounds(total: int, tile: int) -> tuple[tuple[int, int], ...]:
    if tile >= total:
        return ((0, total),)
    out: list[tuple[int, int]] = []
    start = 0
    while start < total:
        end = min(total, start + tile)
        out.append((start, end))
        start = end
    return tuple(out)


def _normalize_drop_scale(drop_scale: jax.Array | None, n: int, c: int) -> tuple[jax.Array | None, str]:
    """Classify optional ``drop_scale`` as ``('none'|'scalar'|'ij'|'ijc', array)``."""
    if drop_scale is None:
        return None, "none"
    ds = jnp.asarray(drop_scale)
    if ds.dtype == jnp.bool_:
        ds = ds.astype(jnp.float32)
    if ds.size == 1:
        return ds.reshape((1, 1)).astype(jnp.float32), "scalar"
    if ds.shape == (n, n):
        return ds, "ij"
    if ds.shape == (n, n, 1):
        return ds.reshape((n, n)), "ij"
    if ds.shape == (n, n, c):
        return ds, "ijc"
    raise ValueError(
        f"Unsupported drop_scale shape {ds.shape} for PairTransition input ({n}, {n}, {c}); "
        f"expected scalar, ({n}, {n}), ({n}, {n}, 1), or ({n}, {n}, {c})."
    )


def _pair_trans_aligned_chunks(bi: int, n: int, m_tile: int) -> tuple[tuple[int, int], ...]:
    m_total = bi * n
    chunks = _chunk_bounds(m_total, m_tile)
    if len(chunks) > 1 and any((st % n != 0 or en % n != 0) for st, en in chunks):
        rows_per_chunk = max(1, m_tile // n)
        chunks = tuple((r * n, min(bi, r + rows_per_chunk) * n) for r in range(0, bi, rows_per_chunk))
    return chunks


def _pair_trans_fwd_chunk(
    x_chunk: jax.Array,
    s_1c: jax.Array,
    o_1c: jax.Array,
    w1: jax.Array,
    b1_1h: jax.Array,
    w2: jax.Array,
    b2_1c: jax.Array,
    ds_chunk: jax.Array | None,
    *,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    out_dtype,
    return_relu_mask: bool = False,
):
    xf = x_chunk.astype(jnp.float32)
    diff, var, _ = _ln_stats(xf, fast_var)
    rstd = jax.lax.rsqrt(var + eps32)
    x_ln = (diff * rstd * s_1c + o_1c).astype(jnp.bfloat16)

    h_pre_bf = (
        jnp.dot(x_ln, w1, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        + b1_1h.astype(jnp.bfloat16)
    )
    mask_bool = h_pre_bf > 0.0
    h = jnp.where(mask_bool, h_pre_bf, jnp.zeros_like(h_pre_bf))

    delta = jnp.dot(h, w2, preferred_element_type=jnp.float32) + b2_1c
    if residual_add:
        delta = _round_pair_delta(delta, out_dtype)
    if ds_chunk is not None:
        delta = delta * ds_chunk.astype(jnp.float32)
    y = (delta + xf) if residual_add else delta
    y_out = y.astype(out_dtype)
    if return_relu_mask:
        h_dim = int(h_pre_bf.shape[1])
        m_dim = int(h_pre_bf.shape[0])
        return y_out, _pack_relu_mask_u32(mask_bool, m_dim, h_dim // 32)
    return y_out


def _pair_trans_bwd_dx_mask_chunk(
    x_chunk: jax.Array,
    mask_u32_chunk: jax.Array,
    dy_chunk: jax.Array,
    s_1c: jax.Array,
    o_1c: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    ds_chunk: jax.Array | None,
    *,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    out_dtype,
) -> jax.Array:
    """Activation-only PairTransition backward chunk using 1-bit ReLU mask (2 GEMMs)."""
    xf = x_chunk.astype(jnp.float32)
    dyf = dy_chunk.astype(jnp.float32)

    diff, var, dv_mask = _ln_stats(xf, fast_var)
    rstd = jax.lax.rsqrt(var + eps32)
    xhat = diff * rstd

    d_delta = (dyf * ds_chunk.astype(jnp.float32)) if ds_chunk is not None else dyf
    d_delta_bf = d_delta.astype(jnp.bfloat16)

    dh_pre = jnp.dot(d_delta_bf, w2.T, preferred_element_type=jnp.float32)
    m_dim = int(dh_pre.shape[0])
    h_words = int(mask_u32_chunk.shape[1])
    dh = _apply_packed_relu_mask_u32(dh_pre, mask_u32_chunk, m_dim, h_words)
    dh_bf = dh.astype(jnp.bfloat16)

    dx_ln = jnp.dot(dh_bf, w1.T, preferred_element_type=jnp.float32)
    g = dx_ln * s_1c
    c1 = jnp.mean(g, axis=-1, keepdims=True)
    c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
    if dv_mask is not None:
        c2 = c2 * dv_mask
    dx_in = (g - c1 - xhat * c2) * rstd
    dx = (dx_in + dyf) if residual_add else dx_in
    return dx.astype(out_dtype)


def _pair_trans_bwd_dx_chunk(
    x_chunk: jax.Array,
    dy_chunk: jax.Array,
    s_1c: jax.Array,
    o_1c: jax.Array,
    w1: jax.Array,
    b1_1h: jax.Array,
    w2: jax.Array,
    ds_chunk: jax.Array | None,
    *,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    out_dtype,
) -> jax.Array:
    """Activation-only PairTransition backward chunk (3 GEMMs, recomputes ReLU mask in VMEM)."""
    xf = x_chunk.astype(jnp.float32)
    dyf = dy_chunk.astype(jnp.float32)

    diff, var, dv_mask = _ln_stats(xf, fast_var)
    rstd = jax.lax.rsqrt(var + eps32)
    xhat = diff * rstd

    x_ln = (xhat * s_1c + o_1c).astype(jnp.bfloat16)
    h_pre_bf = (
        jnp.dot(x_ln, w1, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        + b1_1h.astype(jnp.bfloat16)
    )
    mask_cond = h_pre_bf > 0.0

    d_delta = (dyf * ds_chunk.astype(jnp.float32)) if ds_chunk is not None else dyf
    d_delta_bf = d_delta.astype(jnp.bfloat16)

    dh_pre = jnp.dot(d_delta_bf, w2.T, preferred_element_type=jnp.float32)
    dh = jnp.where(mask_cond, dh_pre, jnp.zeros_like(dh_pre))
    dh_bf = dh.astype(jnp.bfloat16)

    dx_ln = jnp.dot(dh_bf, w1.T, preferred_element_type=jnp.float32)
    g = dx_ln * s_1c
    c1 = jnp.mean(g, axis=-1, keepdims=True)
    c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
    if dv_mask is not None:
        c2 = c2 * dv_mask
    dx_in = (g - c1 - xhat * c2) * rstd
    dx = (dx_in + dyf) if residual_add else dx_in
    return dx.astype(out_dtype)


def _pair_trans_param_grads_jax(
    xi: jax.Array,
    si: jax.Array,
    oi: jax.Array,
    w1i: jax.Array,
    b1i: jax.Array,
    w2i: jax.Array,
    b2i: jax.Array,
    dsi: jax.Array,
    dy_bf: jax.Array,
    *,
    ds_kind: str,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
):
    """Pure-JAX parameter and drop_scale cotangents (100% DCE'd when weights are frozen)."""
    xf = xi.astype(jnp.float32)
    dyf = dy_bf.astype(jnp.float32)
    diff, var, _ = _ln_stats(xf, fast_var)
    rstd = jax.lax.rsqrt(var + eps32)
    xhat = diff * rstd
    x_ln = (xhat * si.astype(jnp.float32) + oi.astype(jnp.float32)).astype(jnp.bfloat16)

    w1_bf = w1i.astype(jnp.bfloat16)
    w2_bf = w2i.astype(jnp.bfloat16)
    h_pre_bf = (
        jnp.dot(x_ln, w1_bf, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        + b1i.astype(jnp.bfloat16)
    )
    mask = h_pre_bf > 0.0
    h = jnp.where(mask, h_pre_bf, jnp.zeros_like(h_pre_bf))

    if ds_kind == "none":
        d_delta = dyf
        dds = jnp.zeros_like(dsi)
    else:
        if ds_kind == "scalar":
            ds_b = dsi.reshape((1, 1, 1)).astype(jnp.float32)
        elif ds_kind == "ij":
            ds_b = dsi[:, :, None].astype(jnp.float32)
        else:
            ds_b = dsi.astype(jnp.float32)
        d_delta = dyf * ds_b
        delta_f = jnp.dot(h, w2_bf, preferred_element_type=jnp.float32) + b2i.astype(jnp.float32)
        if residual_add:
            delta_f = _round_pair_delta(delta_f, xi.dtype)
        d_ds_full = delta_f * dyf
        if ds_kind == "scalar":
            dds = jnp.sum(d_ds_full).reshape(dsi.shape).astype(dsi.dtype)
        elif ds_kind == "ij":
            dds = jnp.sum(d_ds_full, axis=-1).reshape(dsi.shape).astype(dsi.dtype)
        else:
            dds = d_ds_full.reshape(dsi.shape).astype(dsi.dtype)

    d_delta_bf = d_delta.astype(jnp.bfloat16)
    dw2 = jnp.einsum("ijh,ijc->hc", h, d_delta_bf, preferred_element_type=jnp.float32)
    db2 = jnp.sum(d_delta, axis=(0, 1))

    dh_pre = jnp.einsum("ijc,hc->ijh", d_delta_bf, w2_bf, preferred_element_type=jnp.float32)
    dh = jnp.where(mask, dh_pre, jnp.zeros_like(dh_pre))
    dh_bf = dh.astype(jnp.bfloat16)

    dw1 = jnp.einsum("ijc,ijh->ch", x_ln, dh_bf, preferred_element_type=jnp.float32)
    db1 = jnp.sum(dh, axis=(0, 1))

    dx_ln = jnp.einsum("ijh,ch->ijc", dh_bf, w1_bf, preferred_element_type=jnp.float32)
    dlns = jnp.sum(dx_ln * xhat, axis=(0, 1))
    dlno = jnp.sum(dx_ln, axis=(0, 1))
    return dlns, dlno, dw1, db1, dw2, db2, dds


def _pair_trans_bwd_chunk(
    x_chunk: jax.Array,
    dy_chunk: jax.Array,
    s_1c: jax.Array,
    o_1c: jax.Array,
    w1: jax.Array,
    b1_1h: jax.Array,
    w2: jax.Array,
    b2_1c: jax.Array,
    ds_chunk: jax.Array | None,
    *,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    out_dtype,
):
    xf = x_chunk.astype(jnp.float32)
    dyf = dy_chunk.astype(jnp.float32)

    diff, var, dv_mask = _ln_stats(xf, fast_var)
    rstd = jax.lax.rsqrt(var + eps32)
    xhat = diff * rstd
    x_ln = (xhat * s_1c + o_1c).astype(jnp.bfloat16)

    h_pre_bf = (
        jnp.dot(x_ln, w1, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        + b1_1h.astype(jnp.bfloat16)
    )
    mask = h_pre_bf > 0.0
    h = jnp.where(mask, h_pre_bf, jnp.zeros_like(h_pre_bf))

    if ds_chunk is not None:
        ds_f = ds_chunk.astype(jnp.float32)
        d_delta = dyf * ds_f
        delta_f = jnp.dot(h, w2, preferred_element_type=jnp.float32) + b2_1c
        if residual_add:
            delta_f = _round_pair_delta(delta_f, out_dtype)
        d_ds = delta_f * dyf
    else:
        d_delta = dyf
        d_ds = None

    d_delta_bf = d_delta.astype(jnp.bfloat16)
    dw2_c = jnp.dot(h.T, d_delta_bf, preferred_element_type=jnp.float32)
    db2_c = jnp.sum(d_delta, axis=0, keepdims=True)

    dh_pre = jnp.dot(d_delta_bf, w2.T, preferred_element_type=jnp.float32)
    dh = jnp.where(mask, dh_pre, jnp.zeros_like(dh_pre))
    dh_bf = dh.astype(jnp.bfloat16)

    dw1_c = jnp.dot(x_ln.T, dh_bf, preferred_element_type=jnp.float32)
    db1_c = jnp.sum(dh, axis=0, keepdims=True)

    dx_ln = jnp.dot(dh_bf, w1.T, preferred_element_type=jnp.float32)
    dlns_c = jnp.sum(dx_ln * xhat, axis=0, keepdims=True)
    dlno_c = jnp.sum(dx_ln, axis=0, keepdims=True)

    g = dx_ln * s_1c
    c1 = jnp.mean(g, axis=-1, keepdims=True)
    c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
    if dv_mask is not None:
        c2 = c2 * dv_mask
    dx_in = (g - c1 - xhat * c2) * rstd
    dx = (dx_in + dyf) if residual_add else dx_in
    return dx.astype(out_dtype), dw1_c, db1_c, dw2_c, db2_c, dlns_c, dlno_c, d_ds


@functools.lru_cache(maxsize=64)
def _cached_pair_trans_fwd_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    m_tile: int,
    vmem_mib: int,
    ds_kind: str,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    interpret: bool,
    save_relu_mask: bool = False,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_total = bi * n
    chunks = _pair_trans_aligned_chunks(bi, n, m_tile)
    nb = (n + bi - 1) // bi
    has_ds = ds_kind != "none"
    h_words = h // 32

    def fwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        s_ref = refs[idx + 1]
        o_ref = refs[idx + 2]
        w1_ref = refs[idx + 3]
        b1_ref = refs[idx + 4]
        w2_ref = refs[idx + 5]
        b2_ref = refs[idx + 6]
        idx += 7
        ds_ref = refs[idx] if has_ds else None
        idx += 1 if has_ds else 0
        y_ref = refs[idx]
        mask_ref = refs[idx + 1] if save_relu_mask else None

        x_2d = x_ref[...].reshape((m_total, c))
        s_1c = s_ref[...]
        o_1c = o_ref[...]
        w1 = w1_ref[...]
        b1_1h = b1_ref[...]
        w2 = w2_ref[...]
        b2_1c = b2_ref[...]

        ds_2d = None
        if ds_kind == "scalar" and ds_ref is not None:
            ds_2d = ds_ref[...]
        elif ds_kind == "ij" and ds_ref is not None:
            ds_2d = ds_ref[...].reshape((m_total, 1))
        elif ds_kind == "ijc" and ds_ref is not None:
            ds_2d = ds_ref[...].reshape((m_total, c))

        if len(chunks) == 1:
            out_ch = _pair_trans_fwd_chunk(
                x_2d, s_1c, o_1c, w1, b1_1h, w2, b2_1c, ds_2d,
                eps32=eps32, fast_var=fast_var, residual_add=residual_add,
                out_dtype=jnp.bfloat16, return_relu_mask=save_relu_mask,
            )
            if save_relu_mask and mask_ref is not None:
                y_2d, m_2d = out_ch
                y_ref[...] = y_2d.reshape((bi, n, c))
                mask_ref[...] = m_2d.reshape((bi, n, h_words))
            else:
                y_ref[...] = out_ch.reshape((bi, n, c))
        else:
            for start, end in chunks:
                if ds_kind == "scalar" or ds_2d is None:
                    ds_ch = ds_2d
                else:
                    ds_ch = ds_2d[start:end]
                out_ch = _pair_trans_fwd_chunk(
                    x_2d[start:end], s_1c, o_1c, w1, b1_1h, w2, b2_1c, ds_ch,
                    eps32=eps32, fast_var=fast_var, residual_add=residual_add,
                    out_dtype=jnp.bfloat16, return_relu_mask=save_relu_mask,
                )
                r0, r1 = start // n, end // n
                if start % n == 0 and end % n == 0:
                    if save_relu_mask and mask_ref is not None:
                        y_ch, m_ch = out_ch
                        y_ref[r0:r1, :, :] = y_ch.reshape((r1 - r0, n, c))
                        mask_ref[r0:r1, :, :] = m_ch.reshape((r1 - r0, n, h_words))
                    else:
                        y_ref[r0:r1, :, :] = out_ch.reshape((r1 - r0, n, c))
                else:
                    raise ValueError("m_tile must align to N rows when storing partial chunks directly")

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((c, h), lambda ii: (0, 0)),
        pl.BlockSpec((1, h), lambda ii: (0, 0)),
        pl.BlockSpec((h, c), lambda ii: (0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
    ]
    if ds_kind == "scalar":
        in_specs.append(pl.BlockSpec((1, 1), lambda ii: (0, 0)))
    elif ds_kind == "ij":
        in_specs.append(pl.BlockSpec((bi, n), lambda ii: (ii, 0)))
    elif ds_kind == "ijc":
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))

    kname = f"tc2_tpu_pairtrans_fwd_n{n}_c{c}_h{h}_bi{bi}_mt{m_tile}"
    if save_relu_mask:
        kname += "_mask"
    if fast_var:
        kname += "_fv"
    if residual_add:
        kname += "_res"
    y_shape = jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16)
    y_spec = pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0))
    if save_relu_mask:
        out_shape = (y_shape, jax.ShapeDtypeStruct((n, n, h_words), jnp.uint32))
        out_specs = [y_spec, pl.BlockSpec((bi, n, h_words), lambda ii: (ii, 0, 0))]
    else:
        out_shape = y_shape
        out_specs = y_spec
    return pl.pallas_call(
        fwd_k,
        out_shape=out_shape,
        grid=(nb,),
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=(n % bi == 0),
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_pair_trans_bwd_dx_mask_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    m_tile: int,
    vmem_mib: int,
    ds_kind: str,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    interpret: bool,
):
    """Activation-only Mosaic backward using saved 1-bit ReLU mask (2 GEMMs, zero scratch)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_total = bi * n
    nb = (n + bi - 1) // bi
    chunks = _pair_trans_aligned_chunks(bi, n, m_tile)
    need_mask = (n % bi) != 0
    has_ds = ds_kind != "none"
    h_words = h // 32

    def bwd_dx_mask_k(*refs):
        idx = 0
        x_ref = refs[idx]
        mask_ref = refs[idx + 1]
        dy_ref = refs[idx + 2]
        s_ref = refs[idx + 3]
        o_ref = refs[idx + 4]
        w1_ref = refs[idx + 5]
        w2_ref = refs[idx + 6]
        idx += 7
        ds_ref = refs[idx] if has_ds else None
        idx += 1 if has_ds else 0
        dx_ref = refs[idx]

        ii_grid = pl.program_id(0)
        x_3d = x_ref[...]
        mask_3d = mask_ref[...]
        dy_3d = dy_ref[...]
        if need_mask:
            rm3 = (ii_grid * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n, c), 0)) < n
            rm3_m = (ii_grid * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n, h_words), 0)) < n
            x_3d = jnp.where(rm3, x_3d, jnp.zeros_like(x_3d))
            mask_3d = jnp.where(rm3_m, mask_3d, jnp.zeros_like(mask_3d))
            dy_3d = jnp.where(rm3, dy_3d, jnp.zeros_like(dy_3d))
        else:
            rm3 = None
        x_2d = x_3d.reshape((m_total, c))
        mask_2d = mask_3d.reshape((m_total, h_words))
        dy_2d = dy_3d.reshape((m_total, c))
        s_1c = s_ref[...]
        o_1c = o_ref[...]
        w1 = w1_ref[...]
        w2 = w2_ref[...]

        ds_2d = None
        if ds_kind == "scalar" and ds_ref is not None:
            ds_2d = ds_ref[...]
        elif ds_kind == "ij" and ds_ref is not None:
            ds_ij = ds_ref[...]
            if need_mask:
                ds_mask = (ii_grid * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n), 0)) < n
                ds_ij = jnp.where(ds_mask, ds_ij, jnp.zeros_like(ds_ij))
            ds_2d = ds_ij.reshape((m_total, 1))
        elif ds_kind == "ijc" and ds_ref is not None:
            ds_ijc = ds_ref[...]
            if need_mask and rm3 is not None:
                ds_ijc = jnp.where(rm3, ds_ijc, jnp.zeros_like(ds_ijc))
            ds_2d = ds_ijc.reshape((m_total, c))

        for start, end in chunks:
            ds_ch = ds_2d if (ds_kind == "scalar" or ds_2d is None) else ds_2d[start:end]
            dx_ch = _pair_trans_bwd_dx_mask_chunk(
                x_2d[start:end], mask_2d[start:end], dy_2d[start:end],
                s_1c, o_1c, w1, w2, ds_ch,
                eps32=eps32, fast_var=fast_var, residual_add=residual_add, out_dtype=jnp.bfloat16,
            )
            r0, r1 = start // n, end // n
            if len(chunks) == 1:
                dx_ref[...] = dx_ch.reshape((bi, n, c))
            else:
                dx_ref[r0:r1, :, :] = dx_ch.reshape((r1 - r0, n, c))

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((bi, n, h_words), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((c, h), lambda ii: (0, 0)),
        pl.BlockSpec((h, c), lambda ii: (0, 0)),
    ]
    if ds_kind == "scalar":
        in_specs.append(pl.BlockSpec((1, 1), lambda ii: (0, 0)))
    elif ds_kind == "ij":
        in_specs.append(pl.BlockSpec((bi, n), lambda ii: (ii, 0)))
    elif ds_kind == "ijc":
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))

    kname = f"tc2_tpu_pairtrans_bwd_dx_mask_n{n}_c{c}_h{h}_bi{bi}_mt{m_tile}"
    if fast_var:
        kname += "_fv"
    if residual_add:
        kname += "_res"
    return pl.pallas_call(
        bwd_dx_mask_k,
        out_shape=jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
        grid=(nb,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=(n % bi == 0),
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_pair_trans_fwd_mask_jaxpr(
    cfg_key: tuple,
    avals_key: tuple[tuple[tuple[int, ...], jnp.dtype], ...],
):
    call = _cached_pair_trans_fwd_call(*cfg_key, save_relu_mask=True)
    specs = [jax.ShapeDtypeStruct(sh, dt) for sh, dt in avals_key]
    return jax.make_jaxpr(call)(*specs)


_pair_trans_fwd_mask_p = jec.Primitive("tc2_tpu_pairtrans_fwd_mask")
_pair_trans_fwd_mask_p.multiple_results = True


def _pt_fwd_mask_impl(*args, call_jaxpr, cfg_key):
    return jax.core.eval_jaxpr(call_jaxpr.jaxpr, call_jaxpr.consts, *args)


def _pt_fwd_mask_abstract(*args, call_jaxpr, cfg_key):
    return [v.aval for v in call_jaxpr.jaxpr.outvars]


def _pt_fwd_mask_lowering(ctx, *args, call_jaxpr, cfg_key):
    if call_jaxpr.consts:
        raise ValueError("Unexpected closed-over constants in _pair_trans_fwd_mask_p jaxpr")
    out, tokens = mlir.jaxpr_subcomp(
        ctx.module_context,
        call_jaxpr.jaxpr,
        ctx.name_stack,
        ctx.tokens_in,
        (),
        *args,
        dim_var_values=ctx.dim_var_values,
        const_lowering=ctx.const_lowering,
        outer_traceback=None,
    )
    ctx.set_tokens_out(tokens)
    return out


def _pt_fwd_mask_batch(args, bdims, *, call_jaxpr, cfg_key):
    axis_size = next(int(a.shape[d]) for a, d in zip(args, bdims) if d is not None and not isinstance(d, batching.NotMapped))
    moved = [
        batching.moveaxis(a, d, 0) if (d is not None and not isinstance(d, batching.NotMapped)) else a
        for a, d in zip(args, bdims)
    ]
    in_axes = tuple(0 if (d is not None and not isinstance(d, batching.NotMapped)) else None for d in bdims)
    v_fn = jax.vmap(lambda *xs: jax.core.eval_jaxpr(call_jaxpr.jaxpr, call_jaxpr.consts, *xs), in_axes=in_axes)
    if axis_size == 1:
        sq = [a[0] if ax == 0 else a for a, ax in zip(moved, in_axes)]
        out = _pair_trans_fwd_mask_p.bind(*sq, call_jaxpr=call_jaxpr, cfg_key=cfg_key)
        return [o[None] for o in out], [0] * len(out)
    avals_key = tuple((tuple(int(s) for s in a.shape), a.dtype) for a in moved)
    b_jaxpr = jax.make_jaxpr(v_fn)(*[jax.ShapeDtypeStruct(sh, dt) for sh, dt in avals_key])
    out = _pair_trans_fwd_mask_p.bind(*moved, call_jaxpr=b_jaxpr, cfg_key=cfg_key)
    return out, [0] * len(out)


def _pt_fwd_mask_dce_rule(used_outs, eqn):
    # Allow jax.checkpoint(policy=save_only_these_names('tpu_pair_trans_relu_mask')) to
    # drop unused replay calls instead of retaining them under JAX 0.11.2 _pallas_call_dce_rule.
    if not any(used_outs):
        return [False] * len(eqn.invars), None
    return [True] * len(eqn.invars), eqn


_pair_trans_fwd_mask_p.def_impl(_pt_fwd_mask_impl)
_pair_trans_fwd_mask_p.def_abstract_eval(_pt_fwd_mask_abstract)
mlir.register_lowering(_pair_trans_fwd_mask_p, _pt_fwd_mask_lowering)
batching.primitive_batchers[_pair_trans_fwd_mask_p] = _pt_fwd_mask_batch
pe.dce_rules[_pair_trans_fwd_mask_p] = _pt_fwd_mask_dce_rule


@functools.lru_cache(maxsize=64)
def _cached_pair_trans_bwd_dx_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    m_tile: int,
    vmem_mib: int,
    ds_kind: str,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    interpret: bool,
):
    """Activation-only Mosaic backward: returns ONLY ``dx`` (3 GEMMs, fully parallel, zero scratch)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_total = bi * n
    nb = (n + bi - 1) // bi
    chunks = _pair_trans_aligned_chunks(bi, n, m_tile)
    need_mask = (n % bi) != 0
    has_ds = ds_kind != "none"

    def bwd_dx_k(*refs):
        idx = 0
        x_ref = refs[idx]
        dy_ref = refs[idx + 1]
        s_ref = refs[idx + 2]
        o_ref = refs[idx + 3]
        w1_ref = refs[idx + 4]
        b1_ref = refs[idx + 5]
        w2_ref = refs[idx + 6]
        idx += 7
        ds_ref = refs[idx] if has_ds else None
        idx += 1 if has_ds else 0
        dx_ref = refs[idx]

        ii_grid = pl.program_id(0)
        x_3d = x_ref[...]
        dy_3d = dy_ref[...]
        if need_mask:
            rm3 = (ii_grid * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n, c), 0)) < n
            x_3d = jnp.where(rm3, x_3d, jnp.zeros_like(x_3d))
            dy_3d = jnp.where(rm3, dy_3d, jnp.zeros_like(dy_3d))
        else:
            rm3 = None
        x_2d = x_3d.reshape((m_total, c))
        dy_2d = dy_3d.reshape((m_total, c))
        s_1c = s_ref[...]
        o_1c = o_ref[...]
        w1 = w1_ref[...]
        b1_1h = b1_ref[...]
        w2 = w2_ref[...]

        ds_2d = None
        if ds_kind == "scalar" and ds_ref is not None:
            ds_2d = ds_ref[...]
        elif ds_kind == "ij" and ds_ref is not None:
            ds_ij = ds_ref[...]
            if need_mask:
                ds_mask = (ii_grid * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n), 0)) < n
                ds_ij = jnp.where(ds_mask, ds_ij, jnp.zeros_like(ds_ij))
            ds_2d = ds_ij.reshape((m_total, 1))
        elif ds_kind == "ijc" and ds_ref is not None:
            ds_ijc = ds_ref[...]
            if need_mask and rm3 is not None:
                ds_ijc = jnp.where(rm3, ds_ijc, jnp.zeros_like(ds_ijc))
            ds_2d = ds_ijc.reshape((m_total, c))

        for start, end in chunks:
            ds_ch = ds_2d if (ds_kind == "scalar" or ds_2d is None) else ds_2d[start:end]
            dx_ch = _pair_trans_bwd_dx_chunk(
                x_2d[start:end], dy_2d[start:end], s_1c, o_1c, w1, b1_1h, w2, ds_ch,
                eps32=eps32, fast_var=fast_var, residual_add=residual_add, out_dtype=jnp.bfloat16,
            )
            r0, r1 = start // n, end // n
            if len(chunks) == 1:
                dx_ref[...] = dx_ch.reshape((bi, n, c))
            else:
                dx_ref[r0:r1, :, :] = dx_ch.reshape((r1 - r0, n, c))

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((c, h), lambda ii: (0, 0)),
        pl.BlockSpec((1, h), lambda ii: (0, 0)),
        pl.BlockSpec((h, c), lambda ii: (0, 0)),
    ]
    if ds_kind == "scalar":
        in_specs.append(pl.BlockSpec((1, 1), lambda ii: (0, 0)))
    elif ds_kind == "ij":
        in_specs.append(pl.BlockSpec((bi, n), lambda ii: (ii, 0)))
    elif ds_kind == "ijc":
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))

    kname = f"tc2_tpu_pairtrans_bwd_dx_n{n}_c{c}_h{h}_bi{bi}_mt{m_tile}"
    if fast_var:
        kname += "_fv"
    if residual_add:
        kname += "_res"
    return pl.pallas_call(
        bwd_dx_k,
        out_shape=jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
        grid=(nb,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=(n % bi == 0),
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_pair_trans_bwd_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    m_tile: int,
    vmem_mib: int,
    ds_kind: str,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    megacore: bool,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_total = bi * n
    nb = (n + bi - 1) // bi
    use_mc = bool(megacore and nb >= 2 and (nb % 2 == 0))
    k_steps = (nb // 2) if use_mc else nb
    chunks = _chunk_bounds(m_total, m_tile)
    if len(chunks) > 1 and any((st % n != 0 or en % n != 0) for st, en in chunks):
        rows_per_chunk = max(1, m_tile // n)
        chunks = tuple((r * n, min(bi, r + rows_per_chunk) * n) for r in range(0, bi, rows_per_chunk))

    need_mask = (n % bi) != 0
    has_ds = ds_kind != "none"

    def bwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        dy_ref = refs[idx + 1]
        s_ref = refs[idx + 2]
        o_ref = refs[idx + 3]
        w1_ref = refs[idx + 4]
        b1_ref = refs[idx + 5]
        w2_ref = refs[idx + 6]
        b2_ref = refs[idx + 7]
        idx += 8
        ds_ref = refs[idx] if has_ds else None
        idx += 1 if has_ds else 0

        dx_ref = refs[idx]
        dw1_out_ref = refs[idx + 1]
        db1_out_ref = refs[idx + 2]
        dw2_out_ref = refs[idx + 3]
        db2_out_ref = refs[idx + 4]
        dlns_out_ref = refs[idx + 5]
        dlno_out_ref = refs[idx + 6]
        idx += 7
        dds_out_ref = refs[idx] if has_ds else None
        idx += 1 if has_ds else 0

        dw1_acc, db1_acc, dw2_acc, db2_acc, dlns_acc, dlno_acc = refs[idx : idx + 6]
        dds_acc = refs[idx + 6] if ds_kind == "scalar" else None

        if use_mc:
            k_idx = pl.program_id(1)
            ii_grid = pl.program_id(0) * k_steps + k_idx
        else:
            k_idx = pl.program_id(0)
            ii_grid = k_idx

        @pl.when(k_idx == 0)
        def _zero_acc():
            dw1_acc[...] = jnp.zeros((c, h), dtype=jnp.float32)
            db1_acc[...] = jnp.zeros((1, h), dtype=jnp.float32)
            dw2_acc[...] = jnp.zeros((h, c), dtype=jnp.float32)
            db2_acc[...] = jnp.zeros((1, c), dtype=jnp.float32)
            dlns_acc[...] = jnp.zeros((1, c), dtype=jnp.float32)
            dlno_acc[...] = jnp.zeros((1, c), dtype=jnp.float32)
            if ds_kind == "scalar" and dds_acc is not None:
                dds_acc[...] = jnp.zeros((1, 1), dtype=jnp.float32)

        x_3d = x_ref[...]
        dy_3d = dy_ref[...]
        if need_mask:
            rm3 = (ii_grid * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n, c), 0)) < n
            x_3d = jnp.where(rm3, x_3d, jnp.zeros_like(x_3d))
            dy_3d = jnp.where(rm3, dy_3d, jnp.zeros_like(dy_3d))
        else:
            rm3 = None
        x_2d = x_3d.reshape((m_total, c))
        dy_2d = dy_3d.reshape((m_total, c))
        s_1c = s_ref[...]
        o_1c = o_ref[...]
        w1 = w1_ref[...]
        b1_1h = b1_ref[...]
        w2 = w2_ref[...]
        b2_1c = b2_ref[...]

        ds_2d = None
        if ds_kind == "scalar" and ds_ref is not None:
            ds_2d = ds_ref[...]
        elif ds_kind == "ij" and ds_ref is not None:
            ds_ij = ds_ref[...]
            if need_mask:
                ds_mask = (ii_grid * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n), 0)) < n
                ds_ij = jnp.where(ds_mask, ds_ij, jnp.zeros_like(ds_ij))
            ds_2d = ds_ij.reshape((m_total, 1))
        elif ds_kind == "ijc" and ds_ref is not None:
            ds_ijc = ds_ref[...]
            if need_mask and rm3 is not None:
                ds_ijc = jnp.where(rm3, ds_ijc, jnp.zeros_like(ds_ijc))
            ds_2d = ds_ijc.reshape((m_total, c))

        for start, end in chunks:
            if ds_kind == "scalar" or ds_2d is None:
                ds_ch = ds_2d
            else:
                ds_ch = ds_2d[start:end]
            dx_ch, dw1_c, db1_c, dw2_c, db2_c, dlns_c, dlno_c, d_ds_ch = _pair_trans_bwd_chunk(
                x_2d[start:end], dy_2d[start:end], s_1c, o_1c, w1, b1_1h, w2, b2_1c,
                ds_ch,
                eps32=eps32, fast_var=fast_var, residual_add=residual_add, out_dtype=jnp.bfloat16,
            )
            dw1_acc[...] = dw1_acc[...] + dw1_c
            db1_acc[...] = db1_acc[...] + db1_c
            dw2_acc[...] = dw2_acc[...] + dw2_c
            db2_acc[...] = db2_acc[...] + db2_c
            dlns_acc[...] = dlns_acc[...] + dlns_c
            dlno_acc[...] = dlno_acc[...] + dlno_c

            r0, r1 = start // n, end // n
            if len(chunks) == 1:
                dx_ref[...] = dx_ch.reshape((bi, n, c))
            else:
                dx_ref[r0:r1, :, :] = dx_ch.reshape((r1 - r0, n, c))

            if has_ds and d_ds_ch is not None:
                if ds_kind == "scalar" and dds_acc is not None:
                    dds_acc[...] = dds_acc[...] + jnp.sum(d_ds_ch, keepdims=True)
                elif ds_kind == "ij" and dds_out_ref is not None:
                    d_ds_ij = jnp.sum(d_ds_ch, axis=-1).reshape((r1 - r0, n))
                    if len(chunks) == 1:
                        dds_out_ref[...] = d_ds_ij
                    else:
                        dds_out_ref[r0:r1, :] = d_ds_ij
                elif ds_kind == "ijc" and dds_out_ref is not None:
                    d_ds_ijc = d_ds_ch.reshape((r1 - r0, n, c))
                    if len(chunks) == 1:
                        dds_out_ref[...] = d_ds_ijc
                    else:
                        dds_out_ref[r0:r1, :, :] = d_ds_ijc

        @pl.when(k_idx == (k_steps - 1))
        def _flush():
            if use_mc:
                dw1_out_ref[0] = dw1_acc[...]
                db1_out_ref[0] = db1_acc[...]
                dw2_out_ref[0] = dw2_acc[...]
                db2_out_ref[0] = db2_acc[...]
                dlns_out_ref[0] = dlns_acc[...]
                dlno_out_ref[0] = dlno_acc[...]
                if ds_kind == "scalar" and dds_out_ref is not None and dds_acc is not None:
                    dds_out_ref[0] = dds_acc[...]
            else:
                dw1_out_ref[...] = dw1_acc[...]
                db1_out_ref[...] = db1_acc[...]
                dw2_out_ref[...] = dw2_acc[...]
                db2_out_ref[...] = db2_acc[...]
                dlns_out_ref[...] = dlns_acc[...]
                dlno_out_ref[...] = dlno_acc[...]
                if ds_kind == "scalar" and dds_out_ref is not None and dds_acc is not None:
                    dds_out_ref[...] = dds_acc[...]

    if use_mc:
        grid = (2, k_steps)
        sem = ("parallel", "arbitrary")
        row_imap = lambda p, k: (p * k_steps + k, 0, 0)
        row_ij_imap = lambda p, k: (p * k_steps + k, 0)
        c0_imap = lambda p, k: (0, 0)
        p0_imap = lambda p, k: (p, 0, 0)
        grad_lead = (2,)
    else:
        grid = (nb,)
        sem = ("arbitrary",)
        row_imap = lambda k: (k, 0, 0)
        row_ij_imap = lambda k: (k, 0)
        c0_imap = lambda k: (0, 0)
        p0_imap = lambda k: (0, 0)
        grad_lead = ()

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, n, c), row_imap),
        pl.BlockSpec((bi, n, c), row_imap),
        pl.BlockSpec((1, c), c0_imap),
        pl.BlockSpec((1, c), c0_imap),
        pl.BlockSpec((c, h), c0_imap),
        pl.BlockSpec((1, h), c0_imap),
        pl.BlockSpec((h, c), c0_imap),
        pl.BlockSpec((1, c), c0_imap),
    ]
    if ds_kind == "scalar":
        in_specs.append(pl.BlockSpec((1, 1), c0_imap))
    elif ds_kind == "ij":
        in_specs.append(pl.BlockSpec((bi, n), row_ij_imap))
    elif ds_kind == "ijc":
        in_specs.append(pl.BlockSpec((bi, n, c), row_imap))

    out_shapes: list[jax.ShapeDtypeStruct] = [
        jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
        jax.ShapeDtypeStruct(grad_lead + (c, h), jnp.float32),
        jax.ShapeDtypeStruct(grad_lead + (1, h), jnp.float32),
        jax.ShapeDtypeStruct(grad_lead + (h, c), jnp.float32),
        jax.ShapeDtypeStruct(grad_lead + (1, c), jnp.float32),
        jax.ShapeDtypeStruct(grad_lead + (1, c), jnp.float32),
        jax.ShapeDtypeStruct(grad_lead + (1, c), jnp.float32),
    ]
    grad_bshape = (1,) if use_mc else ()
    out_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, n, c), row_imap),
        pl.BlockSpec(grad_bshape + (c, h), p0_imap),
        pl.BlockSpec(grad_bshape + (1, h), p0_imap),
        pl.BlockSpec(grad_bshape + (h, c), p0_imap),
        pl.BlockSpec(grad_bshape + (1, c), p0_imap),
        pl.BlockSpec(grad_bshape + (1, c), p0_imap),
        pl.BlockSpec(grad_bshape + (1, c), p0_imap),
    ]
    if ds_kind == "scalar":
        out_shapes.append(jax.ShapeDtypeStruct(grad_lead + (1, 1), jnp.float32))
        out_specs.append(pl.BlockSpec(grad_bshape + (1, 1), p0_imap))
    elif ds_kind == "ij":
        out_shapes.append(jax.ShapeDtypeStruct((n, n), jnp.float32))
        out_specs.append(pl.BlockSpec((bi, n), row_ij_imap))
    elif ds_kind == "ijc":
        out_shapes.append(jax.ShapeDtypeStruct((n, n, c), jnp.float32))
        out_specs.append(pl.BlockSpec((bi, n, c), row_imap))

    scratch = [
        pltpu.VMEM((c, h), jnp.float32),
        pltpu.VMEM((1, h), jnp.float32),
        pltpu.VMEM((h, c), jnp.float32),
        pltpu.VMEM((1, c), jnp.float32),
        pltpu.VMEM((1, c), jnp.float32),
        pltpu.VMEM((1, c), jnp.float32),
    ]
    if ds_kind == "scalar":
        scratch.append(pltpu.VMEM((1, 1), jnp.float32))

    kname = f"tc2_tpu_pairtrans_bwd_n{n}_c{c}_h{h}_bi{bi}_mt{m_tile}"
    if use_mc:
        kname += "_mc2"
    if fast_var:
        kname += "_fv"
    if residual_add:
        kname += "_res"
    return (
        pl.pallas_call(
            bwd_k,
            out_shape=tuple(out_shapes),
            grid=grid,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=sem,
                vmem_limit_bytes=vmem_mib * 1024 * 1024,
            ),
            interpret=interpret,
            name=kname,
        ),
        use_mc,
    )


def pallas_pair_transition_bf16(
    x: jax.Array,
    ln_scale: jax.Array,
    ln_offset: jax.Array,
    w1: jax.Array,
    b1: jax.Array,
    w2: jax.Array,
    b2: jax.Array,
    *,
    residual_add: bool = True,
    eps: float = 1e-5,
    drop_scale: jax.Array | None = None,
    use_fast_variance: bool = False,
    bi: int | None = None,
    m_tile: int | None = None,
    use_megacore: bool | None = None,
    interpret: bool | None = None,
    act_only_bwd: bool = True,
    save_relu_mask: bool | str = "auto",
) -> jax.Array:
    """Fused Mosaic TPU BF16 PairTransition with zero ``[N, N, H]`` HBM materialization.

    Computes::

        x_ln = LayerNorm(x, ln_scale, ln_offset, eps=eps)
        delta = relu(x_ln @ w1 + b1) @ w2 + b2
        if drop_scale is not None:
            delta = delta * drop_scale
        return (x + delta) if residual_add else delta

    All matrix multiplies execute in BF16xBF16->FP32 accumulation. By default
    (``act_only_bwd=True``), the Mosaic backward kernel computes ONLY ``dx`` in
    fully parallel mode (zero scratch accumulators, zero dead weight-grad GEMMs),
    and parameter gradients are emitted in pure JAX so JAX/XLA 100% DCEs them
    when differentiating with respect to sequence inputs only.

    When ``save_relu_mask`` resolves to ``True`` (default ``'auto'``: enabled on
    ``v5p``, disabled on ``v6e``/``v5e``; override via ``BC2_TPU_PAIR_TRANS_RELU_MASK``)
    and only ``x`` is perturbed, forward packs the exact ``h_pre_bf > 0.0`` predicate
    into ``uint32[N, N, H // 32]`` (tagged ``'tpu_pair_trans_relu_mask'``) and backward
    executes only 2 GEMMs (eliminating ``x_ln @ w1``).
    """
    if x.ndim != 3 or int(x.shape[0]) != int(x.shape[1]):
        raise ValueError(f"Expected square 3D pair tensor (N, N, C), got {x.shape}")
    n, c = int(x.shape[0]), int(x.shape[2])
    h = int(w1.shape[1])
    if w1.shape != (c, h) or w2.shape != (h, c):
        raise ValueError(f"Incompatible weights w1={w1.shape}, w2={w2.shape} for C={c}, H={h}")
    if ln_scale.shape != (c,) or ln_offset.shape != (c,):
        raise ValueError(f"Expected ln_scale/ln_offset shape ({c},), got {ln_scale.shape}, {ln_offset.shape}")
    if b1.shape != (h,) or b2.shape != (c,):
        raise ValueError(f"Expected b1=({h},), b2=({c},), got {b1.shape}, {b2.shape}")

    use_interp = resolve_interpret_mode(interpret)
    vmem_mib_avail, is_v5p_hw, is_mc_hw = _tpu_hw_caps()
    # Resolve Megacore / v5p target BEFORE tile selection and auto relu-mask policy so
    # explicit use_megacore=True exports strictly enforce the v5p VMEM budget (<= 48 MiB <= 52 MiB).
    eff_is_v5p = bool(is_v5p_hw or (use_megacore is True))
    eff_vmem_mib_avail = min(vmem_mib_avail, 64.0) if eff_is_v5p else vmem_mib_avail
    want_mc = bool(use_megacore) if use_megacore is not None else is_mc_hw
    eps32 = float(eps)
    fast_var = bool(use_fast_variance)
    res_add = bool(residual_add)
    use_act_only = bool(act_only_bwd)
    want_relu_mask = (
        resolve_pair_trans_relu_mask(save_relu_mask, is_v5p=eff_is_v5p)
        and use_act_only
        and h >= 32
        and (h % 32 == 0)
    )
    ds_norm, ds_kind = _normalize_drop_scale(drop_scale, n, c)
    has_ds = ds_kind != "none"
    ds_item_b = int(ds_norm.dtype.itemsize) if (has_ds and ds_norm is not None) else 0
    eff_bi, eff_mt, vmem_lim = _select_transition_tiles(
        n, c, h,
        vmem_mib_available=eff_vmem_mib_avail,
        is_v5p=eff_is_v5p,
        bi_override=bi,
        m_tile_override=m_tile,
        ds_kind=ds_kind,
        ds_item_bytes=ds_item_b,
        act_only=use_act_only,
        save_relu_mask=want_relu_mask,
    )
    est_b = _est_transition_bwd_vmem_bytes(
        eff_bi, n, c, h, eff_mt,
        ds_kind=ds_kind,
        ds_item_bytes=ds_item_b,
        act_only=use_act_only,
        save_relu_mask=want_relu_mask,
    )
    use_relu_mask = want_relu_mask
    if est_b > int(vmem_lim * 1024 * 1024 * 0.90) and use_relu_mask:
        # Fall back cleanly without mask tape if mask buffer would exceed VMEM cap.
        use_relu_mask = False
        eff_bi, eff_mt, vmem_lim = _select_transition_tiles(
            n, c, h,
            vmem_mib_available=eff_vmem_mib_avail,
            is_v5p=eff_is_v5p,
            bi_override=bi,
            m_tile_override=m_tile,
            ds_kind=ds_kind,
            ds_item_bytes=ds_item_b,
            act_only=use_act_only,
            save_relu_mask=False,
        )
        est_b = _est_transition_bwd_vmem_bytes(
            eff_bi, n, c, h, eff_mt,
            ds_kind=ds_kind,
            ds_item_bytes=ds_item_b,
            act_only=use_act_only,
            save_relu_mask=False,
        )
    if est_b > int(vmem_lim * 1024 * 1024 * 0.90):
        return reference_pair_transition(
            x, ln_scale, ln_offset, w1, b1, w2, b2,
            residual_add=res_add,
            eps=eps32,
            drop_scale=ds_norm,
            use_fast_variance=fast_var,
        )
    nb = (n + eff_bi - 1) // eff_bi
    eff_mc = want_mc and nb >= 2 and (nb % 2 == 0)

    fwd_cfg = (n, c, h, eff_bi, eff_mt, vmem_lim, ds_kind, eps32, fast_var, res_add, use_interp)
    fwd_call = _cached_pair_trans_fwd_call(*fwd_cfg, save_relu_mask=False)
    if use_act_only:
        bwd_dx_call = _cached_pair_trans_bwd_dx_call(
            n, c, h, eff_bi, eff_mt, vmem_lim, ds_kind, eps32, fast_var, res_add, use_interp
        )
        bwd_dx_mask_call = (
            _cached_pair_trans_bwd_dx_mask_call(
                n, c, h, eff_bi, eff_mt, vmem_lim, ds_kind, eps32, fast_var, res_add, use_interp
            )
            if use_relu_mask
            else None
        )
        bwd_call = None
        bwd_mc = False
    else:
        bwd_dx_call = None
        bwd_dx_mask_call = None
        bwd_call, bwd_mc = _cached_pair_trans_bwd_call(
            n, c, h, eff_bi, eff_mt, vmem_lim, ds_kind, eps32, fast_var, res_add, eff_mc, use_interp
        )

    x_bf = x.astype(jnp.bfloat16)
    s_dt, o_dt = ln_scale.dtype, ln_offset.dtype
    w1_dt, b1_dt, w2_dt, b2_dt = w1.dtype, b1.dtype, w2.dtype, b2.dtype
    out_dt = x.dtype

    def _is_sym_zero(val) -> bool:
        return isinstance(val, jax.custom_derivatives.SymbolicZero)

    def _sym_zero_for(arr, dtype=None):
        eff_dt = arr.dtype if dtype is None else dtype
        if eff_dt == jnp.bool_:
            return jnp.zeros(arr.shape, dtype=jax.dtypes.float0)
        return jax.custom_derivatives.SymbolicZero(jax.core.ShapedArray(arr.shape, eff_dt))

    def _pack_fwd_args(xi, si, oi, w1i, b1i, w2i, b2i, dsi):
        args = [
            xi,
            si.astype(jnp.float32)[None, :],
            oi.astype(jnp.float32)[None, :],
            w1i.astype(jnp.bfloat16),
            b1i.astype(jnp.float32)[None, :],
            w2i.astype(jnp.bfloat16),
            b2i.astype(jnp.float32)[None, :],
        ]
        if has_ds:
            args.append(dsi)
        return args

    @jax.custom_vjp
    def _op(xi, si, oi, w1i, b1i, w2i, b2i, dsi):
        # Forward-only path never allocates or writes the ReLU predicate tape.
        return fwd_call(*_pack_fwd_args(xi, si, oi, w1i, b1i, w2i, b2i, dsi))

    def _fwd(xi_p, si_p, oi_p, w1i_p, b1i_p, w2i_p, b2i_p, dsi_p):
        xi, si, oi = xi_p.value, si_p.value, oi_p.value
        w1i, b1i, w2i, b2i, dsi = w1i_p.value, b1i_p.value, w2i_p.value, b2i_p.value, dsi_p.value
        pert = (
            xi_p.perturbed, si_p.perturbed, oi_p.perturbed,
            w1i_p.perturbed, b1i_p.perturbed, w2i_p.perturbed, b2i_p.perturbed, dsi_p.perturbed,
        )
        px, ps, po, pw1, pb1, pw2, pb2, pds = pert
        need_param_grads = ps or po or pw1 or pb1 or pw2 or pb2 or (has_ds and pds)
        use_saved_mask = bool(use_relu_mask and use_act_only and px and not need_param_grads)
        if use_saved_mask:
            fwd_args = _pack_fwd_args(xi, si, oi, w1i, b1i, w2i, b2i, dsi)
            avals_key = tuple((tuple(int(s) for s in a.shape), a.dtype) for a in fwd_args)
            cj = _cached_pair_trans_fwd_mask_jaxpr(fwd_cfg, avals_key)
            y_out, relu_mask_u32 = _pair_trans_fwd_mask_p.bind(*fwd_args, call_jaxpr=cj, cfg_key=fwd_cfg)
            relu_mask_u32 = checkpoint_name(relu_mask_u32, PAIR_TRANS_RELU_MASK_CKPT_NAME)
            return y_out, (xi, relu_mask_u32, si, oi, w1i, b1i, w2i, b2i, dsi, pert)
        return _op(xi, si, oi, w1i, b1i, w2i, b2i, dsi), (xi, None, si, oi, w1i, b1i, w2i, b2i, dsi, pert)

    def _bwd(res, dy):
        xi, relu_mask_u32, si, oi, w1i, b1i, w2i, b2i, dsi, pert = res
        px, ps, po, pw1, pb1, pw2, pb2, pds = pert
        if _is_sym_zero(dy):
            return (
                _sym_zero_for(xi, out_dt) if px else None,
                _sym_zero_for(si, s_dt) if ps else None,
                _sym_zero_for(oi, o_dt) if po else None,
                _sym_zero_for(w1i, w1_dt) if pw1 else None,
                _sym_zero_for(b1i, b1_dt) if pb1 else None,
                _sym_zero_for(w2i, w2_dt) if pw2 else None,
                _sym_zero_for(b2i, b2_dt) if pb2 else None,
                _sym_zero_for(dsi) if (has_ds and pds) else None,
            )
        dy_bf = dy.astype(jnp.bfloat16)
        need_param_grads = ps or po or pw1 or pb1 or pw2 or pb2 or (has_ds and pds)
        if use_act_only and bwd_dx_call is not None:
            if px:
                if relu_mask_u32 is not None and bwd_dx_mask_call is not None:
                    args = [
                        xi,
                        relu_mask_u32,
                        dy_bf,
                        si.astype(jnp.float32)[None, :],
                        oi.astype(jnp.float32)[None, :],
                        w1i.astype(jnp.bfloat16),
                        w2i.astype(jnp.bfloat16),
                    ]
                    if has_ds:
                        args.append(dsi)
                    dx_out = bwd_dx_mask_call(*args).astype(out_dt)
                else:
                    args = [
                        xi,
                        dy_bf,
                        si.astype(jnp.float32)[None, :],
                        oi.astype(jnp.float32)[None, :],
                        w1i.astype(jnp.bfloat16),
                        b1i.astype(jnp.float32)[None, :],
                        w2i.astype(jnp.bfloat16),
                    ]
                    if has_ds:
                        args.append(dsi)
                    dx_out = bwd_dx_call(*args).astype(out_dt)
            else:
                dx_out = None
            if need_param_grads:
                # Pure-JAX param/drop_scale grads: skipped at trace time when weights are unperturbed.
                dlns, dlno, dw1, db1, dw2, db2, dds = _pair_trans_param_grads_jax(
                    xi, si, oi, w1i, b1i, w2i, b2i, dsi, dy_bf,
                    ds_kind=ds_kind, eps32=eps32, fast_var=fast_var, residual_add=res_add,
                )
                return (
                    dx_out,
                    dlns.astype(s_dt) if ps else None,
                    dlno.astype(o_dt) if po else None,
                    dw1.astype(w1_dt) if pw1 else None,
                    db1.astype(b1_dt) if pb1 else None,
                    dw2.astype(w2_dt) if pw2 else None,
                    db2.astype(b2_dt) if pb2 else None,
                    dds if (has_ds and pds) else None,
                )
            return (dx_out, None, None, None, None, None, None, None)

        if not (px or need_param_grads):
            return (None, None, None, None, None, None, None, None)
        assert bwd_call is not None
        args = [
            xi,
            dy_bf,
            si.astype(jnp.float32)[None, :],
            oi.astype(jnp.float32)[None, :],
            w1i.astype(jnp.bfloat16),
            b1i.astype(jnp.float32)[None, :],
            w2i.astype(jnp.bfloat16),
            b2i.astype(jnp.float32)[None, :],
        ]
        if has_ds:
            args.append(dsi)
        outs = bwd_call(*args)
        dx, dw1, db1, dw2, db2, dlns, dlno = outs[:7]
        if bwd_mc:
            if pw1:
                dw1 = jnp.sum(dw1, axis=0)
            if pb1:
                db1 = jnp.sum(db1, axis=0)
            if pw2:
                dw2 = jnp.sum(dw2, axis=0)
            if pb2:
                db2 = jnp.sum(db2, axis=0)
            if ps:
                dlns = jnp.sum(dlns, axis=0)
            if po:
                dlno = jnp.sum(dlno, axis=0)
        if has_ds and pds:
            dds = outs[7]
            if ds_kind == "scalar" and bwd_mc:
                dds = jnp.sum(dds, axis=0)
            dds = dds.reshape(dsi.shape).astype(dsi.dtype)
        else:
            dds = None
        return (
            dx.astype(out_dt) if px else None,
            dlns[0].astype(s_dt) if ps else None,
            dlno[0].astype(o_dt) if po else None,
            dw1.astype(w1_dt) if pw1 else None,
            db1[0].astype(b1_dt) if pb1 else None,
            dw2.astype(w2_dt) if pw2 else None,
            db2[0].astype(b2_dt) if pb2 else None,
            dds,
        )

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    ds_arg = ds_norm if has_ds else jnp.zeros((), dtype=jnp.float32)
    return _op(x_bf, ln_scale, ln_offset, w1, b1, w2, b2, ds_arg).astype(out_dt)


def reference_pair_transition(
    x: jax.Array,
    ln_scale: jax.Array,
    ln_offset: jax.Array,
    w1: jax.Array,
    b1: jax.Array,
    w2: jax.Array,
    b2: jax.Array,
    *,
    residual_add: bool = True,
    eps: float = 1e-5,
    drop_scale: jax.Array | None = None,
    use_fast_variance: bool = False,
) -> jax.Array:
    """Exact AF2 BF16 PairTransition reference (FP32 LN stats + BF16xBF16->FP32 dots)."""
    xf = x.astype(jnp.float32)
    diff, var, _ = _ln_stats(xf, bool(use_fast_variance))
    x_ln = (diff * jax.lax.rsqrt(var + float(eps)) * ln_scale.astype(jnp.float32) + ln_offset.astype(jnp.float32)).astype(jnp.bfloat16)
    dot1_bf = jnp.dot(x_ln, w1.astype(jnp.bfloat16), preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    h_pre_bf = dot1_bf + b1.astype(jnp.bfloat16)
    h_val = jnp.where(h_pre_bf > 0.0, h_pre_bf, jnp.zeros_like(h_pre_bf))
    # Match exact stock BF16 dot+b1 rounding and strict >0 ReLU mask while accumulating db1 in FP32.
    h_f = (dot1_bf.astype(jnp.float32) + b1.astype(jnp.float32)) * (h_pre_bf > 0.0).astype(jnp.float32)
    h = (h_f + jax.lax.stop_gradient(h_val.astype(jnp.float32) - h_f)).astype(jnp.bfloat16)
    delta = jnp.dot(h, w2.astype(jnp.bfloat16), preferred_element_type=jnp.float32) + b2.astype(jnp.float32)
    if residual_add:
        delta = _round_pair_delta(delta, x.dtype)
    if drop_scale is not None:
        ds_f = jnp.asarray(drop_scale, dtype=jnp.float32)
        if ds_f.ndim == 2 and ds_f.shape == x.shape[:2]:
            ds_f = ds_f[:, :, None]
        delta = delta * ds_f
    y = (delta + xf) if residual_add else delta
    return y.astype(x.dtype)


def _qualify_pair_transition_once(
    *,
    n: int = 32,
    c: int = 128,
    h: int = 512,
    residual_add: bool = True,
    use_fast_variance: bool = False,
    use_megacore: bool | None = None,
    interpret: bool = False,
) -> bool:
    rng = np.random.default_rng(137 + n + int(residual_add))
    x = jnp.asarray(rng.standard_normal((n, n, c)) * 0.5, jnp.bfloat16)
    s = jnp.asarray(rng.standard_normal((c,)) * 0.2 + 1.0, jnp.float32)
    o = jnp.asarray(rng.standard_normal((c,)) * 0.1, jnp.float32)
    w1 = jnp.asarray(rng.standard_normal((c, h)) * (1.0 / np.sqrt(c)), jnp.bfloat16)
    b1 = jnp.asarray(rng.standard_normal((h,)) * 0.05, jnp.bfloat16)
    w2 = jnp.asarray(rng.standard_normal((h, c)) * (1.0 / np.sqrt(h)), jnp.bfloat16)
    b2 = jnp.asarray(rng.standard_normal((c,)) * 0.05, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((n, n, c)) * 0.3, jnp.bfloat16)

    def _pl(xi, si, oi, w1i, b1i, w2i, b2i):
        return pallas_pair_transition_bf16(
            xi, si, oi, w1i, b1i, w2i, b2i,
            residual_add=residual_add,
            use_fast_variance=use_fast_variance,
            use_megacore=use_megacore,
            interpret=interpret,
        )

    def _rf(xi, si, oi, w1i, b1i, w2i, b2i):
        return reference_pair_transition(
            xi, si, oi, w1i, b1i, w2i, b2i,
            residual_add=residual_add,
            use_fast_variance=use_fast_variance,
        )

    run_pl = jax.jit(lambda *xs: (lambda y, vjp: (y,) + vjp(cot))(*jax.vjp(_pl, *xs)))
    run_rf = jax.jit(lambda *xs: (lambda y, vjp: (y,) + vjp(cot))(*jax.vjp(_rf, *xs)))
    res_pl = run_pl(x, s, o, w1, b1, w2, b2)
    res_rf = run_rf(x, s, o, w1, b1, w2, b2)

    y_pl_np = np.asarray(res_pl[0].astype(jnp.float32))
    y_rf_np = np.asarray(res_rf[0].astype(jnp.float32))
    if not bool(np.all(np.isfinite(y_pl_np))):
        return False
    if float(np.max(np.abs(y_pl_np - y_rf_np))) > 5e-2:
        return False
    for g_pl, g_rf in zip(res_pl[1:], res_rf[1:]):
        if not bool(np.all(np.isfinite(np.asarray(g_pl.astype(jnp.float32))))):
            return False
        if _cos_sim_np(g_pl.astype(jnp.float32), g_rf.astype(jnp.float32)) <= 0.999:
            return False
    return True


def qualify_tpu_pair_transition(
    *,
    use_fast_variance: bool = False,
    residual_add: bool = True,
    interpret: bool | None = None,
    shapes: tuple[tuple[int, int, int], ...] = ((32, 128, 512), (192, 128, 512)),
) -> bool:
    """Cached parity self-test (with disk qualification cache on live TPU)."""
    eff_interp = resolve_interpret_mode(interpret)
    if not eff_interp and (not _is_tpu_backend() or not _has_pltpu()):
        return False
    subkey = (bool(use_fast_variance), bool(residual_add), tuple(shapes))
    mem_key = (
        subkey,
        _device_identity(),
        str(getattr(jax, "__version__", "unknown")),
        _pkg_version("libtpu"),
        eff_interp,
    )
    with _TRANS_SELFTEST_LOCK:
        if mem_key in _TRANS_SELFTEST_CACHE:
            return _TRANS_SELFTEST_CACHE[mem_key]
        disk_key = None if eff_interp else _disk_qual_key("pair_transition", subkey)
        if disk_key is not None:
            cached = _tpu.read_tpu_qual_cache(disk_key)
            if cached is not None:
                _TRANS_SELFTEST_CACHE[mem_key] = cached
                return cached
        try:
            ctx = _top_level_eval_ctx() if _in_non_eval_trace() else contextlib.nullcontext()
            with ctx:
                ok = all(
                    _qualify_pair_transition_once(
                        n=n, c=c, h=h,
                        residual_add=residual_add,
                        use_fast_variance=use_fast_variance,
                        interpret=eff_interp,
                    )
                    for (n, c, h) in shapes
                )
        except Exception as exc:
            warnings.warn(f"Pallas TPU PairTransition self-test failed: {exc}", RuntimeWarning)
            _TRANS_SELFTEST_CACHE[mem_key] = False
            return False
        if disk_key is not None:
            _tpu.write_tpu_qual_cache(disk_key, ok)
        _TRANS_SELFTEST_CACHE[mem_key] = ok
        return ok


def _est_swiglu_bwd_vmem_bytes(
    bi: int,
    n: int,
    c: int,
    h: int,
    m_tile: int,
    *,
    ds_kind: str = "none",
    ds_item_bytes: int = 0,
    has_ab_bias: bool = False,
    has_out_bias: bool = False,
) -> int:
    """Conservative VMEM peak estimate for Pairformer SwiGLU activation-only backward tile."""
    bi_i, n_i, c_i, h_i = int(bi), int(n), int(c), int(h)
    pair_tile_b = bi_i * n_i * c_i * 2
    io_dbl_b = pair_tile_b * 6  # double-buffered x, dy, dx (BF16)
    mt = _effective_m_chunk(bi_i, n_i, int(m_tile))
    ds_io_b = 0
    ds_work_b = 0
    if ds_kind == "ij":
        n_pad = ((n_i + 127) // 128) * 128
        ds_io_b = bi_i * n_pad * (int(ds_item_bytes) + 4) * 2
        ds_work_b = mt * (c_i * 4 + 4)
    elif ds_kind == "ijc":
        ds_io_b = bi_i * n_i * c_i * (int(ds_item_bytes) + 4) * 2
        ds_work_b = mt * (c_i * 4)
    elif ds_kind == "scalar":
        ds_io_b = (int(ds_item_bytes) + 4) * 2 + 4
        ds_work_b = mt * (c_i * 4)
    weights_b = (c_i * h_i * 3) * 2 + c_i * 16
    if has_ab_bias:
        weights_b += h_i * 16
    if has_out_bias:
        weights_b += c_i * 8
    # x_f32, xhat, x_ln, dy_f32, dx_ln, dx + a, b, sig_a, silu_a, dh, da_bf, db_bf in VMEM
    work_b = mt * (c_i * 24 + h_i * 24) + ds_work_b
    return io_dbl_b + ds_io_b + weights_b + work_b


def _select_swiglu_tiles(
    n: int,
    c: int,
    h: int,
    *,
    vmem_mib_available: float = 128.0,
    is_v5p: bool = False,
    bi_override: int | None = None,
    m_tile_override: int | None = None,
    ds_kind: str = "none",
    ds_item_bytes: int = 0,
    has_ab_bias: bool = False,
    has_out_bias: bool = False,
) -> tuple[int, int, int]:
    """Select Mosaic-valid ``(bi, m_tile, vmem_limit_mib)`` for SwiGLU ``[N, N, C] -> 2H -> C``."""
    n_i, c_i, h_i = int(n), int(c), int(h)
    vmem_cap = _TRANS_VMEM_LIMIT_V5P_MIB if (is_v5p or vmem_mib_available <= 64.0) else _TRANS_VMEM_LIMIT_DEFAULT_MIB
    vmem_lim = max(8, min(vmem_cap, int(float(vmem_mib_available) * 0.78)))
    budget_b = int(vmem_lim * 1024 * 1024 * 0.90)

    def _est(bi_v: int, mt_v: int) -> int:
        return _est_swiglu_bwd_vmem_bytes(
            bi_v, n_i, c_i, h_i, mt_v,
            ds_kind=ds_kind, ds_item_bytes=ds_item_bytes,
            has_ab_bias=has_ab_bias, has_out_bias=has_out_bias,
        )

    if bi_override is not None:
        bi = max(1, min(int(bi_override), n_i))
    elif n_i < 8:
        bi = n_i
    elif n_i <= 256:
        bi = 32 if n_i >= 32 else max(8, (n_i // 8) * 8)
    else:
        bi = 16

    m_tile = max(8, int(m_tile_override)) if m_tile_override is not None else _DEFAULT_M_TILE
    min_mt = min(n_i, 512)
    while _est(bi, m_tile) > budget_b and m_tile > min_mt:
        m_tile = max(min_mt, m_tile // 2)
    while _est(bi, m_tile) > budget_b and bi >= 16:
        bi = bi // 2
    min_mt_small = min(n_i, 128)
    while _est(bi, m_tile) > budget_b and m_tile > min_mt_small:
        m_tile = max(min_mt_small, m_tile // 2)
    m_total = bi * n_i
    if m_total <= 4096 and m_tile_override is None and _est(bi, m_total) <= budget_b:
        m_tile = m_total
    return int(bi), int(max(1, min(m_tile, m_total))), int(vmem_lim)


def _pair_swiglu_fwd_chunk(
    x_chunk: jax.Array,
    s_1c: jax.Array,
    o_1c: jax.Array | None,
    w_a: jax.Array,
    w_b: jax.Array,
    w_out: jax.Array,
    b_a_1h: jax.Array | None,
    b_b_1h: jax.Array | None,
    b_out_1c: jax.Array | None,
    ds_chunk: jax.Array | None,
    *,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    out_dtype,
) -> jax.Array:
    xf = x_chunk.astype(jnp.float32)
    diff, var, _ = _ln_stats(xf, fast_var)
    rstd = jax.lax.rsqrt(var + eps32)
    x_ln_f = diff * rstd * s_1c
    if o_1c is not None:
        x_ln_f = x_ln_f + o_1c
    x_ln = x_ln_f.astype(jnp.bfloat16)

    a = jnp.dot(x_ln, w_a, preferred_element_type=jnp.float32)
    if b_a_1h is not None:
        a = a + b_a_1h
    b = jnp.dot(x_ln, w_b, preferred_element_type=jnp.float32)
    if b_b_1h is not None:
        b = b + b_b_1h
    h = ((a * jax.nn.sigmoid(a)) * b).astype(jnp.bfloat16)

    delta = jnp.dot(h, w_out, preferred_element_type=jnp.float32)
    if b_out_1c is not None:
        delta = delta + b_out_1c
    if residual_add:
        delta = _round_pair_delta(delta, out_dtype)
    if ds_chunk is not None:
        delta = delta * ds_chunk.astype(jnp.float32)
    y = (delta + xf) if residual_add else delta
    return y.astype(out_dtype)


def _pair_swiglu_bwd_dx_chunk(
    x_chunk: jax.Array,
    dy_chunk: jax.Array,
    s_1c: jax.Array,
    o_1c: jax.Array | None,
    w_a: jax.Array,
    w_b: jax.Array,
    w_out: jax.Array,
    b_a_1h: jax.Array | None,
    b_b_1h: jax.Array | None,
    ds_chunk: jax.Array | None,
    *,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    out_dtype,
) -> jax.Array:
    xf = x_chunk.astype(jnp.float32)
    dyf = dy_chunk.astype(jnp.float32)
    diff, var, dv_mask = _ln_stats(xf, fast_var)
    rstd = jax.lax.rsqrt(var + eps32)
    xhat = diff * rstd
    x_ln_f = xhat * s_1c
    if o_1c is not None:
        x_ln_f = x_ln_f + o_1c
    x_ln = x_ln_f.astype(jnp.bfloat16)

    a = jnp.dot(x_ln, w_a, preferred_element_type=jnp.float32)
    if b_a_1h is not None:
        a = a + b_a_1h
    b = jnp.dot(x_ln, w_b, preferred_element_type=jnp.float32)
    if b_b_1h is not None:
        b = b + b_b_1h
    sig_a = jax.nn.sigmoid(a)
    silu_a = a * sig_a
    dsilu_da = sig_a * (1.0 + a * (1.0 - sig_a))

    d_delta = (dyf * ds_chunk.astype(jnp.float32)) if ds_chunk is not None else dyf
    dh = jnp.dot(d_delta.astype(jnp.bfloat16), w_out.T, preferred_element_type=jnp.float32)
    da_bf = (dh * b * dsilu_da).astype(jnp.bfloat16)
    db_bf = (dh * silu_a).astype(jnp.bfloat16)

    dx_ln = (
        jnp.dot(da_bf, w_a.T, preferred_element_type=jnp.float32)
        + jnp.dot(db_bf, w_b.T, preferred_element_type=jnp.float32)
    )
    g = dx_ln * s_1c
    c1 = jnp.mean(g, axis=-1, keepdims=True)
    c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
    if dv_mask is not None:
        c2 = c2 * dv_mask
    dx_in = (g - c1 - xhat * c2) * rstd
    dx = (dx_in + dyf) if residual_add else dx_in
    return dx.astype(out_dtype)


def _pair_swiglu_param_grads_jax(
    xi: jax.Array,
    si: jax.Array,
    oi: jax.Array | None,
    wai: jax.Array,
    wbi: jax.Array,
    woi: jax.Array,
    bai: jax.Array | None,
    bbi: jax.Array | None,
    boi: jax.Array | None,
    dsi: jax.Array,
    dy_bf: jax.Array,
    *,
    has_ln_offset: bool,
    has_ab_bias: bool,
    has_out_bias: bool,
    ds_kind: str,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
):
    """Pure-JAX SwiGLU parameter & drop_scale cotangents (100% DCE'd when weights are frozen)."""
    xf = xi.astype(jnp.float32)
    dyf = dy_bf.astype(jnp.float32)
    diff, var, _ = _ln_stats(xf, fast_var)
    rstd = jax.lax.rsqrt(var + eps32)
    xhat = diff * rstd
    x_ln_f = xhat * si.astype(jnp.float32)
    if has_ln_offset and oi is not None:
        x_ln_f = x_ln_f + oi.astype(jnp.float32)
    x_ln = x_ln_f.astype(jnp.bfloat16)

    wa_bf = wai.astype(jnp.bfloat16)
    wb_bf = wbi.astype(jnp.bfloat16)
    wo_bf = woi.astype(jnp.bfloat16)
    a = jnp.dot(x_ln, wa_bf, preferred_element_type=jnp.float32)
    b = jnp.dot(x_ln, wb_bf, preferred_element_type=jnp.float32)
    if has_ab_bias and bai is not None:
        a = a + bai.astype(jnp.float32)
    if has_ab_bias and bbi is not None:
        b = b + bbi.astype(jnp.float32)
    sig_a = jax.nn.sigmoid(a)
    silu_a = a * sig_a
    dsilu_da = sig_a * (1.0 + a * (1.0 - sig_a))
    h = (silu_a * b).astype(jnp.bfloat16)

    if ds_kind == "none":
        d_delta = dyf
        dds = jnp.zeros_like(dsi)
    else:
        if ds_kind == "scalar":
            ds_b = dsi.reshape((1, 1, 1)).astype(jnp.float32)
        elif ds_kind == "ij":
            ds_b = dsi[:, :, None].astype(jnp.float32)
        else:
            ds_b = dsi.astype(jnp.float32)
        d_delta = dyf * ds_b
        delta_f = jnp.dot(h, wo_bf, preferred_element_type=jnp.float32)
        if has_out_bias and boi is not None:
            delta_f = delta_f + boi.astype(jnp.float32)
        if residual_add:
            delta_f = _round_pair_delta(delta_f, xi.dtype)
        d_ds_full = delta_f * dyf
        if ds_kind == "scalar":
            dds = jnp.sum(d_ds_full).reshape(dsi.shape).astype(dsi.dtype)
        elif ds_kind == "ij":
            dds = jnp.sum(d_ds_full, axis=-1).reshape(dsi.shape).astype(dsi.dtype)
        else:
            dds = d_ds_full.reshape(dsi.shape).astype(dsi.dtype)

    d_delta_bf = d_delta.astype(jnp.bfloat16)
    dwo = jnp.einsum("ijh,ijc->hc", h, d_delta_bf, preferred_element_type=jnp.float32)
    dbo = jnp.sum(d_delta, axis=(0, 1)) if has_out_bias else None

    dh = jnp.einsum("ijc,hc->ijh", d_delta_bf, wo_bf, preferred_element_type=jnp.float32)
    da_f = dh * b * dsilu_da
    db_f = dh * silu_a
    da_bf = da_f.astype(jnp.bfloat16)
    db_bf = db_f.astype(jnp.bfloat16)

    dwa = jnp.einsum("ijc,ijh->ch", x_ln, da_bf, preferred_element_type=jnp.float32)
    dwb = jnp.einsum("ijc,ijh->ch", x_ln, db_bf, preferred_element_type=jnp.float32)
    dba = jnp.sum(da_f, axis=(0, 1)) if has_ab_bias else None
    dbb = jnp.sum(db_f, axis=(0, 1)) if has_ab_bias else None

    dx_ln = (
        jnp.einsum("ijh,ch->ijc", da_bf, wa_bf, preferred_element_type=jnp.float32)
        + jnp.einsum("ijh,ch->ijc", db_bf, wb_bf, preferred_element_type=jnp.float32)
    )
    dlns = jnp.sum(dx_ln * xhat, axis=(0, 1))
    dlno = jnp.sum(dx_ln, axis=(0, 1)) if has_ln_offset else None
    return dlns, dlno, dwa, dwb, dwo, dba, dbb, dbo, dds


@functools.lru_cache(maxsize=64)
def _cached_pair_swiglu_fwd_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    m_tile: int,
    vmem_mib: int,
    has_ln_offset: bool,
    has_ab_bias: bool,
    has_out_bias: bool,
    ds_kind: str,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_total = bi * n
    chunks = _pair_trans_aligned_chunks(bi, n, m_tile)
    nb = (n + bi - 1) // bi
    has_ds = ds_kind != "none"

    def fwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        s_ref = refs[idx + 1]
        idx += 2
        o_ref = refs[idx] if has_ln_offset else None
        idx += 1 if has_ln_offset else 0
        wa_ref = refs[idx]
        wb_ref = refs[idx + 1]
        wo_ref = refs[idx + 2]
        idx += 3
        ba_ref = refs[idx] if has_ab_bias else None
        bb_ref = refs[idx + 1] if has_ab_bias else None
        idx += 2 if has_ab_bias else 0
        bo_ref = refs[idx] if has_out_bias else None
        idx += 1 if has_out_bias else 0
        ds_ref = refs[idx] if has_ds else None
        idx += 1 if has_ds else 0
        y_ref = refs[idx]

        x_2d = x_ref[...].reshape((m_total, c))
        s_1c = s_ref[...]
        o_1c = o_ref[...] if o_ref is not None else None
        w_a = wa_ref[...]
        w_b = wb_ref[...]
        w_out = wo_ref[...]
        b_a_1h = ba_ref[...] if ba_ref is not None else None
        b_b_1h = bb_ref[...] if bb_ref is not None else None
        b_out_1c = bo_ref[...] if bo_ref is not None else None

        ds_2d = None
        if ds_kind == "scalar" and ds_ref is not None:
            ds_2d = ds_ref[...]
        elif ds_kind == "ij" and ds_ref is not None:
            ds_2d = ds_ref[...].reshape((m_total, 1))
        elif ds_kind == "ijc" and ds_ref is not None:
            ds_2d = ds_ref[...].reshape((m_total, c))

        if len(chunks) == 1:
            y_2d = _pair_swiglu_fwd_chunk(
                x_2d, s_1c, o_1c, w_a, w_b, w_out, b_a_1h, b_b_1h, b_out_1c, ds_2d,
                eps32=eps32, fast_var=fast_var, residual_add=residual_add, out_dtype=jnp.bfloat16,
            )
            y_ref[...] = y_2d.reshape((bi, n, c))
        else:
            for start, end in chunks:
                ds_ch = ds_2d if (ds_kind == "scalar" or ds_2d is None) else ds_2d[start:end]
                y_ch = _pair_swiglu_fwd_chunk(
                    x_2d[start:end], s_1c, o_1c, w_a, w_b, w_out, b_a_1h, b_b_1h, b_out_1c, ds_ch,
                    eps32=eps32, fast_var=fast_var, residual_add=residual_add, out_dtype=jnp.bfloat16,
                )
                r0, r1 = start // n, end // n
                y_ref[r0:r1, :, :] = y_ch.reshape((r1 - r0, n, c))

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
    ]
    if has_ln_offset:
        in_specs.append(pl.BlockSpec((1, c), lambda ii: (0, 0)))
    in_specs.extend([
        pl.BlockSpec((c, h), lambda ii: (0, 0)),
        pl.BlockSpec((c, h), lambda ii: (0, 0)),
        pl.BlockSpec((h, c), lambda ii: (0, 0)),
    ])
    if has_ab_bias:
        in_specs.append(pl.BlockSpec((1, h), lambda ii: (0, 0)))
        in_specs.append(pl.BlockSpec((1, h), lambda ii: (0, 0)))
    if has_out_bias:
        in_specs.append(pl.BlockSpec((1, c), lambda ii: (0, 0)))
    if ds_kind == "scalar":
        in_specs.append(pl.BlockSpec((1, 1), lambda ii: (0, 0)))
    elif ds_kind == "ij":
        in_specs.append(pl.BlockSpec((bi, n), lambda ii: (ii, 0)))
    elif ds_kind == "ijc":
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))

    kname = f"afm_tpu_pairswiglu_fwd_n{n}_c{c}_h{h}_bi{bi}_mt{m_tile}"
    if has_ln_offset:
        kname += "_lno"
    if fast_var:
        kname += "_fv"
    if residual_add:
        kname += "_res"
    return pl.pallas_call(
        fwd_k,
        out_shape=jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
        grid=(nb,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=(n % bi == 0),
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_pair_swiglu_bwd_dx_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    m_tile: int,
    vmem_mib: int,
    has_ln_offset: bool,
    has_ab_bias: bool,
    ds_kind: str,
    eps32: float,
    fast_var: bool,
    residual_add: bool,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    m_total = bi * n
    nb = (n + bi - 1) // bi
    chunks = _pair_trans_aligned_chunks(bi, n, m_tile)
    need_mask = (n % bi) != 0
    has_ds = ds_kind != "none"

    def bwd_dx_k(*refs):
        idx = 0
        x_ref = refs[idx]
        dy_ref = refs[idx + 1]
        s_ref = refs[idx + 2]
        idx += 3
        o_ref = refs[idx] if has_ln_offset else None
        idx += 1 if has_ln_offset else 0
        wa_ref = refs[idx]
        wb_ref = refs[idx + 1]
        wo_ref = refs[idx + 2]
        idx += 3
        ba_ref = refs[idx] if has_ab_bias else None
        bb_ref = refs[idx + 1] if has_ab_bias else None
        idx += 2 if has_ab_bias else 0
        ds_ref = refs[idx] if has_ds else None
        idx += 1 if has_ds else 0
        dx_ref = refs[idx]

        ii_grid = pl.program_id(0)
        x_3d = x_ref[...]
        dy_3d = dy_ref[...]
        if need_mask:
            rm3 = (ii_grid * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n, c), 0)) < n
            x_3d = jnp.where(rm3, x_3d, jnp.zeros_like(x_3d))
            dy_3d = jnp.where(rm3, dy_3d, jnp.zeros_like(dy_3d))
        else:
            rm3 = None
        x_2d = x_3d.reshape((m_total, c))
        dy_2d = dy_3d.reshape((m_total, c))
        s_1c = s_ref[...]
        o_1c = o_ref[...] if o_ref is not None else None
        w_a = wa_ref[...]
        w_b = wb_ref[...]
        w_out = wo_ref[...]
        b_a_1h = ba_ref[...] if ba_ref is not None else None
        b_b_1h = bb_ref[...] if bb_ref is not None else None

        ds_2d = None
        if ds_kind == "scalar" and ds_ref is not None:
            ds_2d = ds_ref[...]
        elif ds_kind == "ij" and ds_ref is not None:
            ds_ij = ds_ref[...]
            if need_mask:
                ds_mask = (ii_grid * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n), 0)) < n
                ds_ij = jnp.where(ds_mask, ds_ij, jnp.zeros_like(ds_ij))
            ds_2d = ds_ij.reshape((m_total, 1))
        elif ds_kind == "ijc" and ds_ref is not None:
            ds_ijc = ds_ref[...]
            if need_mask and rm3 is not None:
                ds_ijc = jnp.where(rm3, ds_ijc, jnp.zeros_like(ds_ijc))
            ds_2d = ds_ijc.reshape((m_total, c))

        for start, end in chunks:
            ds_ch = ds_2d if (ds_kind == "scalar" or ds_2d is None) else ds_2d[start:end]
            dx_ch = _pair_swiglu_bwd_dx_chunk(
                x_2d[start:end], dy_2d[start:end], s_1c, o_1c, w_a, w_b, w_out, b_a_1h, b_b_1h, ds_ch,
                eps32=eps32, fast_var=fast_var, residual_add=residual_add, out_dtype=jnp.bfloat16,
            )
            r0, r1 = start // n, end // n
            if len(chunks) == 1:
                dx_ref[...] = dx_ch.reshape((bi, n, c))
            else:
                dx_ref[r0:r1, :, :] = dx_ch.reshape((r1 - r0, n, c))

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
    ]
    if has_ln_offset:
        in_specs.append(pl.BlockSpec((1, c), lambda ii: (0, 0)))
    in_specs.extend([
        pl.BlockSpec((c, h), lambda ii: (0, 0)),
        pl.BlockSpec((c, h), lambda ii: (0, 0)),
        pl.BlockSpec((h, c), lambda ii: (0, 0)),
    ])
    if has_ab_bias:
        in_specs.append(pl.BlockSpec((1, h), lambda ii: (0, 0)))
        in_specs.append(pl.BlockSpec((1, h), lambda ii: (0, 0)))
    if ds_kind == "scalar":
        in_specs.append(pl.BlockSpec((1, 1), lambda ii: (0, 0)))
    elif ds_kind == "ij":
        in_specs.append(pl.BlockSpec((bi, n), lambda ii: (ii, 0)))
    elif ds_kind == "ijc":
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))

    kname = f"afm_tpu_pairswiglu_bwd_dx_n{n}_c{c}_h{h}_bi{bi}_mt{m_tile}"
    if has_ln_offset:
        kname += "_lno"
    if fast_var:
        kname += "_fv"
    if residual_add:
        kname += "_res"
    return pl.pallas_call(
        bwd_dx_k,
        out_shape=jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
        grid=(nb,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=(n % bi == 0),
        ),
        interpret=interpret,
        name=kname,
    )


def reference_pair_swiglu(
    x: jax.Array,
    ln_scale: jax.Array,
    w_a: jax.Array,
    w_b: jax.Array,
    w_out: jax.Array,
    *,
    ln_offset: jax.Array | None = None,
    b_a: jax.Array | None = None,
    b_b: jax.Array | None = None,
    b_out: jax.Array | None = None,
    residual_add: bool = True,
    eps: float = 1e-5,
    drop_scale: jax.Array | None = None,
    use_fast_variance: bool = False,
) -> jax.Array:
    """Exact AF3 / Pairformer BF16 SwiGLU transition reference (FP32 LN + BF16xBF16->FP32 dots)."""
    xf = x.astype(jnp.float32)
    diff, var, _ = _ln_stats(xf, bool(use_fast_variance))
    x_ln_f = diff * jax.lax.rsqrt(var + float(eps)) * ln_scale.astype(jnp.float32)
    if ln_offset is not None:
        x_ln_f = x_ln_f + ln_offset.astype(jnp.float32)
    x_ln = x_ln_f.astype(jnp.bfloat16)
    a = jnp.dot(x_ln, w_a.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    if b_a is not None:
        a = a + b_a.astype(jnp.float32)
    b = jnp.dot(x_ln, w_b.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    if b_b is not None:
        b = b + b_b.astype(jnp.float32)
    h = ((a * jax.nn.sigmoid(a)) * b).astype(jnp.bfloat16)
    delta = jnp.dot(h, w_out.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
    if b_out is not None:
        delta = delta + b_out.astype(jnp.float32)
    if residual_add:
        delta = _round_pair_delta(delta, x.dtype)
    if drop_scale is not None:
        ds_f = jnp.asarray(drop_scale, dtype=jnp.float32)
        if ds_f.ndim == 2 and ds_f.shape == x.shape[:2]:
            ds_f = ds_f[:, :, None]
        delta = delta * ds_f
    y = (delta + xf) if residual_add else delta
    return y.astype(x.dtype)


def pallas_pair_swiglu_bf16(
    x: jax.Array,
    ln_scale: jax.Array,
    w_a: jax.Array,
    w_b: jax.Array,
    w_out: jax.Array,
    *,
    ln_offset: jax.Array | None = None,
    b_a: jax.Array | None = None,
    b_b: jax.Array | None = None,
    b_out: jax.Array | None = None,
    residual_add: bool = True,
    eps: float = 1e-5,
    drop_scale: jax.Array | None = None,
    use_fast_variance: bool = False,
    bi: int | None = None,
    m_tile: int | None = None,
    interpret: bool | None = None,
) -> jax.Array:
    """Fused Mosaic TPU BF16 Pairformer SwiGLU transition (zero ``[N, N, 2H]`` HBM).

    Computes::

        x_ln = LayerNorm(x, ln_scale, ln_offset, eps=eps)
        a = x_ln @ w_a (+ b_a)
        b = x_ln @ w_b (+ b_b)
        h = (a * sigmoid(a)) * b
        delta = h @ w_out (+ b_out)
        if drop_scale is not None:
            delta = delta * drop_scale
        return (x + delta) if residual_add else delta

    Keeps the entire ``[N, N, 2H]`` gated intermediate in VMEM sub-chunks (saving
    ``839 MiB`` at ``N=640, H=512`` BF16) with both bias-free (AF3) and biased
    LayerNorm support and a ``symbolic_zeros=True`` ``custom_vjp`` that skips
    all parameter-gradient GEMMs in frozen-weight design mode (``argnums=0``).
    """
    if x.ndim != 3 or int(x.shape[0]) != int(x.shape[1]):
        raise ValueError(f"Expected square 3D pair tensor (N, N, C), got {x.shape}")
    n, c = int(x.shape[0]), int(x.shape[2])
    h = int(w_a.shape[1])
    if w_a.shape != (c, h) or w_b.shape != (c, h) or w_out.shape != (h, c):
        raise ValueError(
            f"Incompatible SwiGLU weights w_a={w_a.shape}, w_b={w_b.shape}, w_out={w_out.shape} for C={c}, H={h}"
        )
    if ln_scale.shape != (c,):
        raise ValueError(f"Expected ln_scale shape ({c},), got {ln_scale.shape}")
    if ln_offset is not None and ln_offset.shape != (c,):
        raise ValueError(f"Expected ln_offset shape ({c},), got {ln_offset.shape}")
    if b_a is not None and b_a.shape != (h,):
        raise ValueError(f"Expected b_a shape ({h},), got {b_a.shape}")
    if b_b is not None and b_b.shape != (h,):
        raise ValueError(f"Expected b_b shape ({h},), got {b_b.shape}")
    if b_out is not None and b_out.shape != (c,):
        raise ValueError(f"Expected b_out shape ({c},), got {b_out.shape}")

    use_interp = resolve_interpret_mode(interpret)
    vmem_mib_avail, is_v5p_hw, _ = _tpu_hw_caps()
    eff_vmem_mib_avail = min(vmem_mib_avail, 64.0) if is_v5p_hw else vmem_mib_avail
    eps32 = float(eps)
    fast_var = bool(use_fast_variance)
    res_add = bool(residual_add)
    has_ln_offset = ln_offset is not None
    has_ab_bias = (b_a is not None) or (b_b is not None)
    has_out_bias = b_out is not None
    ds_norm, ds_kind = _normalize_drop_scale(drop_scale, n, c)
    has_ds = ds_kind != "none"
    ds_item_b = int(ds_norm.dtype.itemsize) if (has_ds and ds_norm is not None) else 0

    eff_bi, eff_mt, vmem_lim = _select_swiglu_tiles(
        n, c, h,
        vmem_mib_available=eff_vmem_mib_avail,
        is_v5p=is_v5p_hw,
        bi_override=bi,
        m_tile_override=m_tile,
        ds_kind=ds_kind,
        ds_item_bytes=ds_item_b,
        has_ab_bias=has_ab_bias,
        has_out_bias=has_out_bias,
    )
    est_b = _est_swiglu_bwd_vmem_bytes(
        eff_bi, n, c, h, eff_mt,
        ds_kind=ds_kind, ds_item_bytes=ds_item_b,
        has_ab_bias=has_ab_bias, has_out_bias=has_out_bias,
    )
    if est_b > int(vmem_lim * 1024 * 1024 * 0.90):
        return reference_pair_swiglu(
            x, ln_scale, w_a, w_b, w_out,
            ln_offset=ln_offset, b_a=b_a, b_b=b_b, b_out=b_out,
            residual_add=res_add, eps=eps32, drop_scale=ds_norm, use_fast_variance=fast_var,
        )

    fwd_call = _cached_pair_swiglu_fwd_call(
        n, c, h, eff_bi, eff_mt, vmem_lim,
        has_ln_offset, has_ab_bias, has_out_bias, ds_kind, eps32, fast_var, res_add, use_interp,
    )
    bwd_dx_call = _cached_pair_swiglu_bwd_dx_call(
        n, c, h, eff_bi, eff_mt, vmem_lim,
        has_ln_offset, has_ab_bias, ds_kind, eps32, fast_var, res_add, use_interp,
    )

    x_bf = x.astype(jnp.bfloat16)
    s_dt = ln_scale.dtype
    o_dt = ln_offset.dtype if ln_offset is not None else jnp.float32
    wa_dt, wb_dt, wo_dt = w_a.dtype, w_b.dtype, w_out.dtype
    ba_dt = b_a.dtype if b_a is not None else jnp.float32
    bb_dt = b_b.dtype if b_b is not None else jnp.float32
    bo_dt = b_out.dtype if b_out is not None else jnp.float32
    out_dt = x.dtype

    def _is_sym_zero(val) -> bool:
        return isinstance(val, jax.custom_derivatives.SymbolicZero)

    def _sym_zero_for(arr, dtype=None):
        eff_dt = arr.dtype if dtype is None else dtype
        if eff_dt == jnp.bool_:
            return jnp.zeros(arr.shape, dtype=jax.dtypes.float0)
        return jax.custom_derivatives.SymbolicZero(jax.core.ShapedArray(arr.shape, eff_dt))

    def _pack_fwd(xi, si, oi, wai, wbi, woi, bai, bbi, boi, dsi):
        args = [xi, si.astype(jnp.float32)[None, :]]
        if has_ln_offset:
            args.append(oi.astype(jnp.float32)[None, :])
        args.extend([wai.astype(jnp.bfloat16), wbi.astype(jnp.bfloat16), woi.astype(jnp.bfloat16)])
        if has_ab_bias:
            args.append(bai.astype(jnp.float32)[None, :])
            args.append(bbi.astype(jnp.float32)[None, :])
        if has_out_bias:
            args.append(boi.astype(jnp.float32)[None, :])
        if has_ds:
            args.append(dsi)
        return args

    @jax.custom_vjp
    def _op(xi, si, oi, wai, wbi, woi, bai, bbi, boi, dsi):
        return fwd_call(*_pack_fwd(xi, si, oi, wai, wbi, woi, bai, bbi, boi, dsi))

    def _fwd(xi_p, si_p, oi_p, wai_p, wbi_p, woi_p, bai_p, bbi_p, boi_p, dsi_p):
        vals = (
            xi_p.value, si_p.value, oi_p.value,
            wai_p.value, wbi_p.value, woi_p.value,
            bai_p.value, bbi_p.value, boi_p.value, dsi_p.value,
        )
        pert = (
            xi_p.perturbed, si_p.perturbed, oi_p.perturbed,
            wai_p.perturbed, wbi_p.perturbed, woi_p.perturbed,
            bai_p.perturbed, bbi_p.perturbed, boi_p.perturbed, dsi_p.perturbed,
        )
        return _op(*vals), (*vals, pert)

    def _bwd(res, dy):
        xi, si, oi, wai, wbi, woi, bai, bbi, boi, dsi, pert = res
        px, ps, po, pwa, pwb, pwo, pba, pbb, pbo, pds = pert
        if _is_sym_zero(dy):
            return (
                _sym_zero_for(xi, out_dt) if px else None,
                _sym_zero_for(si, s_dt) if ps else None,
                _sym_zero_for(oi, o_dt) if (has_ln_offset and po) else None,
                _sym_zero_for(wai, wa_dt) if pwa else None,
                _sym_zero_for(wbi, wb_dt) if pwb else None,
                _sym_zero_for(woi, wo_dt) if pwo else None,
                _sym_zero_for(bai, ba_dt) if (has_ab_bias and pba) else None,
                _sym_zero_for(bbi, bb_dt) if (has_ab_bias and pbb) else None,
                _sym_zero_for(boi, bo_dt) if (has_out_bias and pbo) else None,
                _sym_zero_for(dsi) if (has_ds and pds) else None,
            )
        dy_bf = dy.astype(jnp.bfloat16)
        if px:
            bwd_args = [xi, dy_bf, si.astype(jnp.float32)[None, :]]
            if has_ln_offset:
                bwd_args.append(oi.astype(jnp.float32)[None, :])
            bwd_args.extend([wai.astype(jnp.bfloat16), wbi.astype(jnp.bfloat16), woi.astype(jnp.bfloat16)])
            if has_ab_bias:
                bwd_args.append(bai.astype(jnp.float32)[None, :])
                bwd_args.append(bbi.astype(jnp.float32)[None, :])
            if has_ds:
                bwd_args.append(dsi)
            dx_out = bwd_dx_call(*bwd_args).astype(out_dt)
        else:
            dx_out = None
        need_param_grads = (
            ps or (has_ln_offset and po) or pwa or pwb or pwo
            or (has_ab_bias and (pba or pbb))
            or (has_out_bias and pbo)
            or (has_ds and pds)
        )
        if not need_param_grads:
            # Frozen-weight design mode (argnums=0): zero parameter-grad GEMMs emitted.
            return (dx_out, None, None, None, None, None, None, None, None, None)
        dlns, dlno, dwa, dwb, dwo, dba, dbb, dbo, dds = _pair_swiglu_param_grads_jax(
            xi, si, oi if has_ln_offset else None, wai, wbi, woi,
            bai if has_ab_bias else None, bbi if has_ab_bias else None,
            boi if has_out_bias else None, dsi, dy_bf,
            has_ln_offset=has_ln_offset, has_ab_bias=has_ab_bias, has_out_bias=has_out_bias,
            ds_kind=ds_kind, eps32=eps32, fast_var=fast_var, residual_add=res_add,
        )
        return (
            dx_out,
            dlns.astype(s_dt) if ps else None,
            dlno.astype(o_dt) if (has_ln_offset and po and dlno is not None) else None,
            dwa.astype(wa_dt) if pwa else None,
            dwb.astype(wb_dt) if pwb else None,
            dwo.astype(wo_dt) if pwo else None,
            dba.astype(ba_dt) if (has_ab_bias and pba and dba is not None) else None,
            dbb.astype(bb_dt) if (has_ab_bias and pbb and dbb is not None) else None,
            dbo.astype(bo_dt) if (has_out_bias and pbo and dbo is not None) else None,
            dds if (has_ds and pds) else None,
        )

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    o_arg = ln_offset if ln_offset is not None else jnp.zeros((c,), dtype=jnp.float32)
    ba_arg = b_a if b_a is not None else jnp.zeros((h,), dtype=jnp.float32)
    bb_arg = b_b if b_b is not None else jnp.zeros((h,), dtype=jnp.float32)
    bo_arg = b_out if b_out is not None else jnp.zeros((c,), dtype=jnp.float32)
    ds_arg = ds_norm if has_ds else jnp.zeros((), dtype=jnp.float32)
    return _op(x_bf, ln_scale, o_arg, w_a, w_b, w_out, ba_arg, bb_arg, bo_arg, ds_arg).astype(out_dt)


def clear_transition_caches() -> None:
    """Clear cached Pallas PairTransition & SwiGLU call wrappers and self-test cache."""
    _cached_pair_trans_fwd_call.cache_clear()
    _cached_pair_trans_fwd_mask_jaxpr.cache_clear()
    _cached_pair_trans_bwd_call.cache_clear()
    _cached_pair_trans_bwd_dx_call.cache_clear()
    _cached_pair_trans_bwd_dx_mask_call.cache_clear()
    _cached_pair_swiglu_fwd_call.cache_clear()
    _cached_pair_swiglu_bwd_dx_call.cache_clear()
    with _TRANS_SELFTEST_LOCK:
        _TRANS_SELFTEST_CACHE.clear()
