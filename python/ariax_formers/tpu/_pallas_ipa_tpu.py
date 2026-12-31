# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Exact IEEE-FP32 Cloud TPU ``InvariantPointAttention`` point-distance kernels and policy.

Stock AF2 IPA computes ``squared_difference(qx[:, :, None, :], kx[:, None, :, :])``,
materializing ``f32[1, N, N, H, P]`` (e.g. ``f32[1, 640, 640, 12, 4]``). On TPU
``T(8, 128)`` layouts, minor dim ``P=4`` pads 32x to ``128`` (~116-209 ms and
1.5-4 GiB HBM at ``L=617``).

This module provides two exact IEEE-FP32 (``Precision.HIGHEST``) paths in
padding-free ``[H, N, N]`` layout, controlled by ``BC2_TPU_FAST_IPA``:
  - ``'auto'`` (default): resolves to ``'centered'`` on TPU when ``fast_kernels=True``.
  - ``'centered'`` (Tier 1): subtracts the ``stop_gradient`` per-coordinate key centroid
    before expanding ``||q_i - k_j||^2 = ||q_i||^2 + ||k_j||^2 - 2 <q_i, k_j>`` with
    ``Precision.HIGHEST`` dots, eliminating both ``T(8, 128)`` padding and catastrophic
    cancellation under large coordinate shifts.
  - ``'mosaic'`` (Tier 2): FP32 Pallas Mosaic TPU kernel computing
    ``-0.5 * w_h * sum_p ((qx_i - kx_j)^2 + (qy_i - ky_j)^2 + (qz_i - kz_j)^2)``
    directly in ``[128, 128]`` tiles (< 2 MiB VMEM, zero norm expansion) with an exact
    ``custom_vjp`` backward pass.
  - ``'0'`` / ``'off'`` / ``'stock'``: disable TPU fast IPA.
"""
from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp

from ariax_formers.tpu import _env as _tpu_env

TPU_FAST_IPA_ENV = 'AFM_TPU_FAST_IPA'

_FALSE_VALUES: frozenset[str] = frozenset({'0', 'false', 'f', 'no', 'n', 'off', 'stock'})
_CENTERED_VALUES: frozenset[str] = frozenset({'auto', '1', 'true', 't', 'yes', 'y', 'on', 'centered'})
_MOSAIC_VALUES: frozenset[str] = frozenset({'mosaic'})

# Default Mosaic tile sizes (aligned to TPU VPU (8, 128) vector register geometry).
DEFAULT_MOSAIC_BLOCK_Q = 128
DEFAULT_MOSAIC_BLOCK_K = 128
_MOSAIC_VMEM_LIMIT_BYTES = 16 * 1024 * 1024


def _is_tpu_backend() -> bool:
  """Return True when JAX's active default backend is TPU."""
  return jax.default_backend() == 'tpu'


def _has_pltpu() -> bool:
  try:
    from jax.experimental.pallas import tpu as pltpu  # noqa: F401
    return True
  except Exception:
    return False


def _gc_get(global_config, key: str, default=None):
  if global_config is None:
    return default
  getter = getattr(global_config, 'get', None)
  if callable(getter):
    return getter(key, default)
  return getattr(global_config, key, default)


def _normalize_ipa_mode(raw: str | None) -> str:
  val = str('auto' if raw is None else raw).strip().lower()
  if not val or val in _CENTERED_VALUES:
    return 'centered'
  if val in _MOSAIC_VALUES:
    return 'mosaic'
  if val in _FALSE_VALUES:
    return 'off'
  return 'off'


def tpu_ipa_mode(global_config=None) -> str:
  """Resolve active TPU fast-IPA mode (``'off'``, ``'centered'``, or ``'mosaic'``)."""
  if global_config is not None and not bool(_gc_get(global_config, 'fast_kernels', True)):
    return 'off'
  if not _is_tpu_backend():
    return 'off'
  from ariax_formers.tpu import _accel_tpu
  policy = _accel_tpu.active_tpu_runtime_policy()
  if policy is not None:
    if not policy.fast_kernels:
      return 'off'
  elif not _tpu_env.afm_fast_kernels_enabled():
    return 'off'
  cfg_val = _gc_get(global_config, 'tpu_fast_ipa', None)
  if cfg_val is not None and str(cfg_val).strip():
    return _normalize_ipa_mode(str(cfg_val))
  return policy.fast_ipa if policy is not None else _normalize_ipa_mode(_tpu_env.get_tpu_env(TPU_FAST_IPA_ENV, 'auto'))


def tpu_fast_ipa_enabled(global_config=None) -> bool:
  """Return True when exact IEEE-FP32 TPU fast IPA is enabled."""
  return tpu_ipa_mode(global_config) != 'off'


# Optional test hook to force interpret=True or interpret=False explicitly.
_PALLAS_INTERPRET_OVERRIDE: bool | None = None


def resolve_interpret_mode(interpret: bool | None = None) -> bool:
  """Resolve whether Mosaic ``pallas_call`` runs in CPU interpret mode.

  Checks the real ``jax.default_backend() == 'tpu'`` (not the policy test hook
  ``_is_tpu_backend``) so monkeypatching TPU policy selection on CPU never
  accidentally disables interpret mode.
  """
  if interpret is not None:
    return bool(interpret)
  if _PALLAS_INTERPRET_OVERRIDE is not None:
    return bool(_PALLAS_INTERPRET_OVERRIDE)
  return not (jax.default_backend() == 'tpu' and _has_pltpu())


def ipa_point_dist2_weighted_hqk_centered(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    kx: jax.Array,
    ky: jax.Array,
    kz: jax.Array,
    point_weights: jax.Array,
    *,
    mask: jax.Array | None = None,
) -> jax.Array:
  """Exact IEEE-FP32 centered ``-0.5 * w_h * sum_p ||q_{i,h,p} - k_{j,h,p}||^2`` -> ``[H, N, N]``.

  Subtracts the ``stop_gradient`` per-coordinate key centroid (masked over active
  residues when ``mask`` is given) before expanding the squared Euclidean norm so
  ``(q_i - c) - (k_j - c) == q_i - k_j`` holds exactly even under large global
  translations (e.g. ``+1e5 A``), with zero effect on gradients.
  """
  qx_f = qx.astype(jnp.float32)
  qy_f = qy.astype(jnp.float32)
  qz_f = qz.astype(jnp.float32)
  kx_f = kx.astype(jnp.float32)
  ky_f = ky.astype(jnp.float32)
  kz_f = kz.astype(jnp.float32)
  pw = point_weights.astype(jnp.float32)

  if mask is not None:
    m = jnp.reshape(mask.astype(jnp.float32), (kx_f.shape[0], 1, 1))
    denom = jnp.maximum(jnp.sum(m, axis=0, keepdims=True), 1.0)
    cx = jax.lax.stop_gradient(jnp.sum(kx_f * m, axis=0, keepdims=True) / denom)
    cy = jax.lax.stop_gradient(jnp.sum(ky_f * m, axis=0, keepdims=True) / denom)
    cz = jax.lax.stop_gradient(jnp.sum(kz_f * m, axis=0, keepdims=True) / denom)
  else:
    cx = jax.lax.stop_gradient(jnp.mean(kx_f, axis=0, keepdims=True))
    cy = jax.lax.stop_gradient(jnp.mean(ky_f, axis=0, keepdims=True))
    cz = jax.lax.stop_gradient(jnp.mean(kz_f, axis=0, keepdims=True))

  qx_c, qy_c, qz_c = qx_f - cx, qy_f - cy, qz_f - cz
  kx_c, ky_c, kz_c = kx_f - cx, ky_f - cy, kz_f - cz

  q_norm2 = jnp.sum(qx_c * qx_c + qy_c * qy_c + qz_c * qz_c, axis=-1)  # [N, H]
  k_norm2 = jnp.sum(kx_c * kx_c + ky_c * ky_c + kz_c * kz_c, axis=-1)  # [N, H]

  pw_b = pw[None, :, None]
  q_pt = jnp.concatenate([qx_c, qy_c, qz_c], axis=-1) * pw_b  # [N, H, 3*P]
  k_pt = jnp.concatenate([kx_c, ky_c, kz_c], axis=-1)         # [N, H, 3*P]

  dot_hqk = jnp.matmul(
      jnp.swapaxes(q_pt, 0, 1),          # [H, N, 3*P]
      jnp.transpose(k_pt, (1, 2, 0)),    # [H, 3*P, N]
      precision=jax.lax.Precision.HIGHEST,
  )
  q_bias = (-0.5 * pw[:, None] * jnp.swapaxes(q_norm2, 0, 1))[:, :, None]  # [H, N, 1]
  k_bias = (-0.5 * pw[:, None] * jnp.swapaxes(k_norm2, 0, 1))[:, None, :]  # [H, 1, N]
  return dot_hqk + q_bias + k_bias


@functools.lru_cache(maxsize=64)
def _cached_ipa_dist2_fwd_call(
    n_pad: int,
    h: int,
    p_orig: int,
    p_pad: int,
    block_q: int,
    block_k: int,
    interpret: bool,
):
  from jax.experimental import pallas as pl
  from jax.experimental.pallas import tpu as pltpu

  def fwd_k(qx_ref, qy_ref, qz_ref, kx_ref, ky_ref, kz_ref, w_ref, out_ref):
    hi = pl.program_id(0)
    wh = -0.5 * w_ref[hi]
    acc = jnp.zeros((block_q, block_k), dtype=jnp.float32)
    for p in range(p_orig):
      dx = jnp.transpose(qx_ref[0, p:p + 1, :], (1, 0)) - kx_ref[0, p:p + 1, :]
      dy = jnp.transpose(qy_ref[0, p:p + 1, :], (1, 0)) - ky_ref[0, p:p + 1, :]
      dz = jnp.transpose(qz_ref[0, p:p + 1, :], (1, 0)) - kz_ref[0, p:p + 1, :]
      acc = acc + dx * dx + dy * dy + dz * dz
    out_ref[0, :, :] = acc * wh

  q_spec = pl.BlockSpec((1, p_pad, block_q), lambda hi, qi, kj: (hi, 0, qi))
  k_spec = pl.BlockSpec((1, p_pad, block_k), lambda hi, qi, kj: (hi, 0, kj))
  w_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
  out_spec = pl.BlockSpec((1, block_q, block_k), lambda hi, qi, kj: (hi, qi, kj))
  return pl.pallas_call(
      fwd_k,
      out_shape=jax.ShapeDtypeStruct((h, n_pad, n_pad), jnp.float32),
      grid=(h, n_pad // block_q, n_pad // block_k),
      in_specs=[q_spec, q_spec, q_spec, k_spec, k_spec, k_spec, w_spec],
      out_specs=out_spec,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel', 'parallel', 'parallel'),
          vmem_limit_bytes=_MOSAIC_VMEM_LIMIT_BYTES,
      ),
      interpret=interpret,
      name=f'tc2_tpu_ipa_dist2_fwd_n{n_pad}_h{h}_p{p_orig}_t{block_q}x{block_k}',
  )


@functools.lru_cache(maxsize=64)
def _cached_ipa_dist2_bwd_dq_dw_call(
    n_pad: int,
    h: int,
    p_orig: int,
    p_pad: int,
    block_q: int,
    block_k: int,
    interpret: bool,
):
  from jax.experimental import pallas as pl
  from jax.experimental.pallas import tpu as pltpu

  def bwd_k(qx_ref, qy_ref, qz_ref, kx_ref, ky_ref, kz_ref, w_ref, g_ref,
            dqx_ref, dqy_ref, dqz_ref, dw_ref):
    hi = pl.program_id(0)
    kj = pl.program_id(2)
    wh = w_ref[hi]
    g = g_ref[0, :, :]

    @pl.when(kj == 0)
    def _init():
      dqx_ref[...] = jnp.zeros((1, p_pad, block_q), dtype=jnp.float32)
      dqy_ref[...] = jnp.zeros((1, p_pad, block_q), dtype=jnp.float32)
      dqz_ref[...] = jnp.zeros((1, p_pad, block_q), dtype=jnp.float32)
      dw_ref[...] = jnp.zeros((1, 8, block_q), dtype=jnp.float32)

    d2_acc = jnp.zeros((block_q, block_k), dtype=jnp.float32)
    dqx_rows = []
    dqy_rows = []
    dqz_rows = []
    for p in range(p_orig):
      dx = jnp.transpose(qx_ref[0, p:p + 1, :], (1, 0)) - kx_ref[0, p:p + 1, :]
      dy = jnp.transpose(qy_ref[0, p:p + 1, :], (1, 0)) - ky_ref[0, p:p + 1, :]
      dz = jnp.transpose(qz_ref[0, p:p + 1, :], (1, 0)) - kz_ref[0, p:p + 1, :]
      d2_acc = d2_acc + dx * dx + dy * dy + dz * dz
      dqx_rows.append((-wh) * jnp.transpose(jnp.sum(g * dx, axis=1, keepdims=True), (1, 0)))
      dqy_rows.append((-wh) * jnp.transpose(jnp.sum(g * dy, axis=1, keepdims=True), (1, 0)))
      dqz_rows.append((-wh) * jnp.transpose(jnp.sum(g * dz, axis=1, keepdims=True), (1, 0)))

    zero_row = jnp.zeros((1, block_q), dtype=jnp.float32)
    for _ in range(p_pad - p_orig):
      dqx_rows.append(zero_row)
      dqy_rows.append(zero_row)
      dqz_rows.append(zero_row)

    dqx_ref[...] = dqx_ref[...] + jnp.concatenate(dqx_rows, axis=0)[None, :, :]
    dqy_ref[...] = dqy_ref[...] + jnp.concatenate(dqy_rows, axis=0)[None, :, :]
    dqz_ref[...] = dqz_ref[...] + jnp.concatenate(dqz_rows, axis=0)[None, :, :]
    dw_row = (-0.5) * jnp.transpose(jnp.sum(g * d2_acc, axis=1, keepdims=True), (1, 0))
    dw_ref[...] = dw_ref[...] + jnp.broadcast_to(dw_row[None, :, :], (1, 8, block_q))

  q_spec = pl.BlockSpec((1, p_pad, block_q), lambda hi, qi, kj: (hi, 0, qi))
  k_spec = pl.BlockSpec((1, p_pad, block_k), lambda hi, qi, kj: (hi, 0, kj))
  w_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
  g_spec = pl.BlockSpec((1, block_q, block_k), lambda hi, qi, kj: (hi, qi, kj))
  dw_spec = pl.BlockSpec((1, 8, block_q), lambda hi, qi, kj: (hi, 0, qi))
  return pl.pallas_call(
      bwd_k,
      out_shape=(
          jax.ShapeDtypeStruct((h, p_pad, n_pad), jnp.float32),
          jax.ShapeDtypeStruct((h, p_pad, n_pad), jnp.float32),
          jax.ShapeDtypeStruct((h, p_pad, n_pad), jnp.float32),
          jax.ShapeDtypeStruct((h, 8, n_pad), jnp.float32),
      ),
      grid=(h, n_pad // block_q, n_pad // block_k),
      in_specs=[q_spec, q_spec, q_spec, k_spec, k_spec, k_spec, w_spec, g_spec],
      out_specs=[q_spec, q_spec, q_spec, dw_spec],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel', 'parallel', 'arbitrary'),
          vmem_limit_bytes=_MOSAIC_VMEM_LIMIT_BYTES,
      ),
      interpret=interpret,
      name=f'tc2_tpu_ipa_dist2_bwd_dqdw_n{n_pad}_h{h}_p{p_orig}_t{block_q}x{block_k}',
  )


@functools.lru_cache(maxsize=64)
def _cached_ipa_dist2_bwd_dk_call(
    n_pad: int,
    h: int,
    p_orig: int,
    p_pad: int,
    block_q: int,
    block_k: int,
    interpret: bool,
):
  from jax.experimental import pallas as pl
  from jax.experimental.pallas import tpu as pltpu

  def bwd_k(qx_ref, qy_ref, qz_ref, kx_ref, ky_ref, kz_ref, w_ref, g_ref,
            dkx_ref, dky_ref, dkz_ref):
    hi = pl.program_id(0)
    qi = pl.program_id(2)
    wh = w_ref[hi]
    g = g_ref[0, :, :]

    @pl.when(qi == 0)
    def _init():
      dkx_ref[...] = jnp.zeros((1, p_pad, block_k), dtype=jnp.float32)
      dky_ref[...] = jnp.zeros((1, p_pad, block_k), dtype=jnp.float32)
      dkz_ref[...] = jnp.zeros((1, p_pad, block_k), dtype=jnp.float32)

    dkx_rows = []
    dky_rows = []
    dkz_rows = []
    for p in range(p_orig):
      dx = jnp.transpose(qx_ref[0, p:p + 1, :], (1, 0)) - kx_ref[0, p:p + 1, :]
      dy = jnp.transpose(qy_ref[0, p:p + 1, :], (1, 0)) - ky_ref[0, p:p + 1, :]
      dz = jnp.transpose(qz_ref[0, p:p + 1, :], (1, 0)) - kz_ref[0, p:p + 1, :]
      dkx_rows.append(wh * jnp.sum(g * dx, axis=0, keepdims=True))
      dky_rows.append(wh * jnp.sum(g * dy, axis=0, keepdims=True))
      dkz_rows.append(wh * jnp.sum(g * dz, axis=0, keepdims=True))

    zero_row = jnp.zeros((1, block_k), dtype=jnp.float32)
    for _ in range(p_pad - p_orig):
      dkx_rows.append(zero_row)
      dky_rows.append(zero_row)
      dkz_rows.append(zero_row)

    dkx_ref[...] = dkx_ref[...] + jnp.concatenate(dkx_rows, axis=0)[None, :, :]
    dky_ref[...] = dky_ref[...] + jnp.concatenate(dky_rows, axis=0)[None, :, :]
    dkz_ref[...] = dkz_ref[...] + jnp.concatenate(dkz_rows, axis=0)[None, :, :]

  q_spec = pl.BlockSpec((1, p_pad, block_q), lambda hi, kj, qi: (hi, 0, qi))
  k_spec = pl.BlockSpec((1, p_pad, block_k), lambda hi, kj, qi: (hi, 0, kj))
  w_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
  g_spec = pl.BlockSpec((1, block_q, block_k), lambda hi, kj, qi: (hi, qi, kj))
  return pl.pallas_call(
      bwd_k,
      out_shape=(
          jax.ShapeDtypeStruct((h, p_pad, n_pad), jnp.float32),
          jax.ShapeDtypeStruct((h, p_pad, n_pad), jnp.float32),
          jax.ShapeDtypeStruct((h, p_pad, n_pad), jnp.float32),
      ),
      grid=(h, n_pad // block_k, n_pad // block_q),
      in_specs=[q_spec, q_spec, q_spec, k_spec, k_spec, k_spec, w_spec, g_spec],
      out_specs=[k_spec, k_spec, k_spec],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=('parallel', 'parallel', 'arbitrary'),
          vmem_limit_bytes=_MOSAIC_VMEM_LIMIT_BYTES,
      ),
      interpret=interpret,
      name=f'tc2_tpu_ipa_dist2_bwd_dk_n{n_pad}_h{h}_p{p_orig}_t{block_q}x{block_k}',
  )


def _pad_to_hpn(x: jax.Array, p_pad: int, n_pad: int) -> jax.Array:
  # [N, H, P] -> [H, P_pad, N_pad]
  hpn = jnp.transpose(x.astype(jnp.float32), (1, 2, 0))
  dp = p_pad - int(hpn.shape[1])
  dn = n_pad - int(hpn.shape[2])
  if dp or dn:
    hpn = jnp.pad(hpn, ((0, 0), (0, dp), (0, dn)))
  return hpn


def _unpad_from_hpn(x: jax.Array, p_orig: int, n_orig: int) -> jax.Array:
  # [H, P_pad, N_pad] -> [N, H, P]
  return jnp.transpose(x[:, :p_orig, :n_orig], (2, 0, 1))


@functools.lru_cache(maxsize=16)
def _make_mosaic_dist2_fn(interpret: bool, block_q: int, block_k: int):
  import math

  tile_lcm = math.lcm(block_q, block_k)

  @jax.custom_vjp
  def _apply(qx, qy, qz, kx, ky, kz, point_weights):
    n, h, p_orig = int(qx.shape[0]), int(qx.shape[1]), int(qx.shape[2])
    p_pad = max(8, ((p_orig + 7) // 8) * 8)
    n_pad = max(tile_lcm, ((n + tile_lcm - 1) // tile_lcm) * tile_lcm)
    qx_p = _pad_to_hpn(qx, p_pad, n_pad)
    qy_p = _pad_to_hpn(qy, p_pad, n_pad)
    qz_p = _pad_to_hpn(qz, p_pad, n_pad)
    kx_p = _pad_to_hpn(kx, p_pad, n_pad)
    ky_p = _pad_to_hpn(ky, p_pad, n_pad)
    kz_p = _pad_to_hpn(kz, p_pad, n_pad)
    w_f = point_weights.astype(jnp.float32)
    fwd = _cached_ipa_dist2_fwd_call(n_pad, h, p_orig, p_pad, block_q, block_k, interpret)
    return fwd(qx_p, qy_p, qz_p, kx_p, ky_p, kz_p, w_f)[:, :n, :n]

  def _fwd(qx, qy, qz, kx, ky, kz, point_weights):
    n, h, p_orig = int(qx.shape[0]), int(qx.shape[1]), int(qx.shape[2])
    p_pad = max(8, ((p_orig + 7) // 8) * 8)
    n_pad = max(tile_lcm, ((n + tile_lcm - 1) // tile_lcm) * tile_lcm)
    qx_p = _pad_to_hpn(qx, p_pad, n_pad)
    qy_p = _pad_to_hpn(qy, p_pad, n_pad)
    qz_p = _pad_to_hpn(qz, p_pad, n_pad)
    kx_p = _pad_to_hpn(kx, p_pad, n_pad)
    ky_p = _pad_to_hpn(ky, p_pad, n_pad)
    kz_p = _pad_to_hpn(kz, p_pad, n_pad)
    w_f = point_weights.astype(jnp.float32)
    fwd = _cached_ipa_dist2_fwd_call(n_pad, h, p_orig, p_pad, block_q, block_k, interpret)
    out = fwd(qx_p, qy_p, qz_p, kx_p, ky_p, kz_p, w_f)[:, :n, :n]
    return out, (qx_p, qy_p, qz_p, kx_p, ky_p, kz_p, w_f, n, h, p_orig, p_pad, n_pad)

  def _bwd(res, g):
    qx_p, qy_p, qz_p, kx_p, ky_p, kz_p, w_f, n, h, p_orig, p_pad, n_pad = res
    g_p = g.astype(jnp.float32)
    dn = n_pad - n
    if dn:
      g_p = jnp.pad(g_p, ((0, 0), (0, dn), (0, dn)))
    bwd_dq_dw = _cached_ipa_dist2_bwd_dq_dw_call(n_pad, h, p_orig, p_pad, block_q, block_k, interpret)
    bwd_dk = _cached_ipa_dist2_bwd_dk_call(n_pad, h, p_orig, p_pad, block_q, block_k, interpret)
    dqx_p, dqy_p, dqz_p, dw_buf = bwd_dq_dw(qx_p, qy_p, qz_p, kx_p, ky_p, kz_p, w_f, g_p)
    dkx_p, dky_p, dkz_p = bwd_dk(qx_p, qy_p, qz_p, kx_p, ky_p, kz_p, w_f, g_p)
    dw = jnp.sum(dw_buf[:, 0, :n], axis=-1)
    return (
        _unpad_from_hpn(dqx_p, p_orig, n),
        _unpad_from_hpn(dqy_p, p_orig, n),
        _unpad_from_hpn(dqz_p, p_orig, n),
        _unpad_from_hpn(dkx_p, p_orig, n),
        _unpad_from_hpn(dky_p, p_orig, n),
        _unpad_from_hpn(dkz_p, p_orig, n),
        dw,
    )

  _apply.defvjp(_fwd, _bwd)
  return _apply


def ipa_point_dist2_weighted_hqk_mosaic(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    kx: jax.Array,
    ky: jax.Array,
    kz: jax.Array,
    point_weights: jax.Array,
    *,
    interpret: bool | None = None,
    block_q: int = DEFAULT_MOSAIC_BLOCK_Q,
    block_k: int = DEFAULT_MOSAIC_BLOCK_K,
) -> jax.Array:
  """Tier 2 FP32 Mosaic tiled exact ``-0.5 * w_h * sum_p ||q_i - k_j||^2`` -> ``[H, N, N]``."""
  use_interpret = resolve_interpret_mode(interpret)
  fn = _make_mosaic_dist2_fn(use_interpret, int(block_q), int(block_k))
  return fn(qx, qy, qz, kx, ky, kz, point_weights)


def compute_ipa_attn_qk_point_hqk(
    qx: jax.Array,
    qy: jax.Array,
    qz: jax.Array,
    kx: jax.Array,
    ky: jax.Array,
    kz: jax.Array,
    point_weights: jax.Array,
    *,
    mask: jax.Array | None = None,
    mode: str = 'centered',
    interpret: bool | None = None,
) -> jax.Array:
  """Dispatch exact IEEE-FP32 IPA point logit term in ``[H, N, N]`` layout."""
  if mode == 'mosaic':
    return ipa_point_dist2_weighted_hqk_mosaic(
        qx, qy, qz, kx, ky, kz, point_weights, interpret=interpret)
  return ipa_point_dist2_weighted_hqk_centered(
      qx, qy, qz, kx, ky, kz, point_weights, mask=mask)
