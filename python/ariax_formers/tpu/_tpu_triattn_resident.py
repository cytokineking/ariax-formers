# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""VMEM-resident Pallas Mosaic TPU ``TriangleAttention`` mega-kernel for ``128 <= N <= 192``.

Implements the zero-transpose rank-3 batched (``zx2``) Mosaic TPU architecture
fusing the full AlphaFold 2 ``TriangleAttention`` block (``LayerNorm ->
[per_column swap] -> MXU Bias -> QKVG -> Core v2 Attention -> Sigmoid Gate ->
OutProj -> Dropout -> Residual``) inside one Pallas ``pallas_call`` per
orientation:

1. Zero ``Q, K, V, Gate, AttnOut, dQ, dK, dV, dGate, dAttnOut`` HBM round-trips.
2. Zero ``per_column`` HBM transposes: ``LayerNorm`` commutes with ``(1, 0, 2)``,
   ``pair_mask`` is transposed once inside VMEM (``m_t_s``), ``db_s`` is
   transposed once inside VMEM before the final ``LayerNorm`` backward pass,
   and all strip reads/writes use tile-aligned ``[:, sl, :]`` slices.
3. Zero 3D ``(1, 0, 2)`` transposes across ``Q, K, V, O, dQ, dK, dV, dG`` and
   zero ``x_t`` / ``dy_t`` input transposes via rank-3 ``dot_general`` on
   ``[D, bt, N]`` / ``[bt, D, N]`` tiles; ``(mu, rstd)`` are cached in VMEM
   across backward passes so LayerNorm stats are never recomputed a third time.
4. Two training save modes:
   - ``save_p=False`` (default, ultra-low HBM): saves only ``stat [N, 2*H, N]``
     FP32 (``1.5 MiB`` at ``N=192``, ``~0.14 GiB`` across 48 blocks × 2).
   - ``save_p=True`` (opt-in fast path on ``v6e``): additionally streams
     ``p [N, H, N, N]`` BF16 via compiler-pipelined ``grid=(N // bt,)`` DMA
     (no manual ``async_copy``/semaphores), skipping ``bias``, ``Q@K^T``, and
     ``exp2`` recomputation in backward.
   Forward-only fast path (``need_lse=False``) skips writing ``stat``/``p``.
5. Remat safety: emits BOTH ``checkpoint_name(y, "tpu_triattn_out")``
   AND ``checkpoint_name(stat, "tpu_triattn_stat")`` (plus ``p`` tagged
   ``"tpu_triattn_stat"`` when ``save_p=True``), and names forward ``pallas_call``s
   ``tc2_tpu_tri_..._fwd...`` so ``_tpu_remat`` policies never replay forward
   even behind nonlinear consumers (e.g. ``tanh(y + x)``).
6. Activation-only ``custom_vjp`` backward: Mosaic returns ONLY ``dx`` while
   all parameter gradients are computed in pure JAX via ``jax.vjp`` of the
   reference forward helper inside ``_bwd``, so ``jax.grad(..., argnums=0)``
   100% DCEs every parameter-gradient op.
7. Production eligibility and SKU VMEM caps: ``can_use_tpu_triattn_resident``
   with ``interpret=False`` is gated strictly on ``chip == "v6e"`` and
   ``128 <= N <= 192`` (``v5e``, ``v5p``, non-TPU, and ``N < 128`` stay on
   existing paths; ``interpret=True`` permits CPU testing down to ``N = 8``),
   enforcing ``52 / 95 / 104 MiB`` VMEM caps for ``v5p / v5e / v6e``.
   Exact centered FP32 LayerNorm (``use_fast_variance=False``) is the default.
"""
from __future__ import annotations

import dataclasses
import functools
import os

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp

from ariax_formers.tpu import _env as _tpu_env

from ariax_formers.tpu._pallas_tpu import _LOG2E, _align_up
from ariax_formers.tpu._pallas_tpu_ops import _has_pltpu, resolve_interpret_mode
from ariax_formers.tpu._pallas_trimul_mosaic import (
    _VMEM_LIMIT_FRAC,
    _canonicalize_drop_scale,
    _canonicalize_mask,
    _dot_prec,
    _get_tpu_hw_info,
    _is_broadcastable_to,
    _ln_bwd_act_core_f32,
    _ln_stats_f32,
)

MIN_RESIDENT_TRIATTN_N: int = 128
MAX_RESIDENT_TRIATTN_N: int = 192
RESIDENT_TRIATTN_CHANNELS: int = 128
RESIDENT_TRIATTN_HEADS: int = 4
RESIDENT_TRIATTN_HEAD_DIM: int = 32
RESIDENT_TRIATTN_VMEM_CAP_V6E_BYTES: int = 104 * 1024 * 1024
RESIDENT_TRIATTN_VMEM_CAP_V5E_BYTES: int = 95 * 1024 * 1024
RESIDENT_TRIATTN_VMEM_CAP_V5P_BYTES: int = 52 * 1024 * 1024
RESIDENT_TRIATTN_VMEM_CAP_BYTES: int = RESIDENT_TRIATTN_VMEM_CAP_V5E_BYTES
_SUPPORTED_ORIENTATIONS = frozenset({"per_row", "per_column"})
_SUPPORTED_BWD_DELTA_MODES = frozenset({"d32", "n_score"})
ENV_FWD_MICRO_B = "AFM_TPU_TRIATTN_RES_FWD_MICRO_B"
ENV_BWD_MICRO_B = "AFM_TPU_TRIATTN_RES_BWD_MICRO_B"
ENV_BWD_DELTA_MODE = "AFM_TPU_TRIATTN_RES_BWD_DELTA_MODE"
DEFAULT_FWD_MICRO_B: int | None = None
DEFAULT_BWD_MICRO_B: int | None = None
DEFAULT_BWD_DELTA_MODE: str = "d32"
_DEFAULT_BIAS_HPAD: int = 8
_FWD_BT_CANDIDATES: tuple[int, ...] = (32, 24, 16, 8)
_BWD_BT_CANDIDATES_PG0: tuple[int, ...] = (24, 16, 8)
_BWD_BT_CANDIDATES_PG1: tuple[int, ...] = (16, 24, 8)


def _resolve_bwd_delta_mode(mode: str | None) -> str:
    raw = _tpu_env.get_tpu_env(ENV_BWD_DELTA_MODE, "") if mode is None else mode
    norm = str(raw).strip().lower() or DEFAULT_BWD_DELTA_MODE
    if norm not in _SUPPORTED_BWD_DELTA_MODES:
        raise ValueError(
            f"Unsupported bwd_delta_mode={raw!r}; expected one of {sorted(_SUPPORTED_BWD_DELTA_MODES)}"
        )
    return norm


def _resolve_micro_b(value: int | None, bt: int, *, env_var: str, default_cap: int | None) -> int:
    if value is None:
        raw = _tpu_env.get_tpu_env(env_var, "").strip().lower()
        if not raw:
            if default_cap is None:
                return bt
            mb = min(int(default_cap), bt)
            return mb if (bt % mb == 0) else bt
        if raw == "bt":
            return bt
        try:
            mb = int(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid {env_var}={raw!r}; expected positive divisor of {bt} or 'bt'") from exc
    else:
        mb = int(value)
    if mb < 1 or mb > bt or (bt % mb) != 0:
        raise ValueError(f"micro_b={mb} must satisfy 1 <= micro_b <= bt ({bt}) and divide bt evenly")
    return mb


def _sku_vmem_cap_bytes(chip: str, eff_vmem: int) -> int:
    chip_low = str(chip or "").strip().lower()
    if "v5p" in chip_low or eff_vmem <= 64 * 1024 * 1024:
        return RESIDENT_TRIATTN_VMEM_CAP_V5P_BYTES
    if "v6e" in chip_low:
        return RESIDENT_TRIATTN_VMEM_CAP_V6E_BYTES
    return RESIDENT_TRIATTN_VMEM_CAP_V5E_BYTES


@dataclasses.dataclass(frozen=True)
class TriAttnResidentPlan:
    """Chip-aware tiling and VMEM budget plan for resident ``TriangleAttention``."""

    chip: str
    vmem_bytes: int
    vmem_limit_bytes: int
    n: int
    c: int
    h: int
    d: int
    bb_fwd: int
    bb_bwd: int
    save_p: bool
    need_lse: bool
    est_fwd_vmem_bytes: int
    est_bwd_vmem_bytes: int


def _padded_pair_n(n: int) -> int:
    return _align_up(n, 128)


def _full_drop_bytes(drop: jax.Array | None, n: int, c: int) -> int:
    if drop is None:
        return 0
    arr_dtype = jnp.float32 if drop.dtype == jnp.bool_ else drop.dtype
    eb = int(jnp.dtype(arr_dtype).itemsize)
    shape = tuple(int(s) for s in drop.shape)
    if len(shape) < 3:
        shape = (1,) * (3 - len(shape)) + shape
    if shape[0] == n and shape[1] == n:
        return n * n * c * eb
    return 0


def _padded_mb_ws_bytes(
    bt: int,
    h: int,
    d: int,
    n_c: int,
    elem_bytes: int,
    *,
    has_mask: bool = True,
) -> int:
    """Return TPU-padded VMEM bytes for ``micro_b < bt`` scratch refs."""
    hd = int(h) * int(d)
    # qkt_s (bt, 2*hd, n), vgt_s (bt, 2*hd, n), o_s/dog_s (bt, hd, n)
    hd_pad = _align_up(hd, 8)
    two_hd_pad = _align_up(2 * hd, 8)
    total = int(bt) * (2 * two_hd_pad + hd_pad) * int(n_c) * int(elem_bytes)
    if has_mask:
        # (1, n) -> (8, n_c) and (1, 1) -> (8, 128) Mosaic TPU tile padding
        total += int(bt) * 8 * (int(n_c) + 128) * int(elem_bytes)
    return total


def _est_single_fwd_vmem_bytes(
    n: int,
    c: int,
    h: int,
    bb: int,
    *,
    need_lse: bool = True,
    save_p: bool = False,
    extra_drop_bytes: int = 0,
    elem_bytes: int = 2,
    micro_b: int | None = None,
    d: int = RESIDENT_TRIATTN_HEAD_DIM,
    has_mask: bool = True,
) -> int:
    n_r = _align_up(n, 8)
    n_c = _padded_pair_n(n)
    pair = int(n) * int(n_r) * int(c) * elem_bytes
    bias_buf = int(h) * n_r * n_c * 4
    mask_t_buf = n_r * n_c * elem_bytes
    stat_buf = (int(n) * _align_up(2 * int(h), 8) * n_c * 4) if need_lse else 0
    # grid=(n//bb,) double-buffers p_ref tile (bt, H, N, N) in VMEM.
    p_tile_buf = (2 * int(bb) * int(h) * n_r * n_c * elem_bytes) if (need_lse and save_p) else 0
    eff_mb = int(bb) if micro_b is None else int(micro_b)
    if eff_mb < int(bb):
        strip_ws = (
            eff_mb * int(h) * n_r * n_c * 4
            + int(bb) * 6 * n_r * int(c) * elem_bytes
            + _padded_mb_ws_bytes(bb, h, d, n_c, elem_bytes, has_mask=has_mask)
        )
    else:
        strip_ws = int(bb) * (int(h) * n_r * n_c * 4 + 6 * n_r * int(c) * elem_bytes)
    weights = (5 * int(c) * int(c) + 8 * int(c) * 2) * elem_bytes + 8 * int(c) * 4
    return 3 * pair + bias_buf + mask_t_buf + stat_buf + p_tile_buf + strip_ws + weights + int(extra_drop_bytes) + 2 * 1024 * 1024


def _est_single_bwd_vmem_bytes(
    n: int,
    c: int,
    h: int,
    bb: int,
    *,
    save_p: bool = False,
    extra_drop_bytes: int = 0,
    elem_bytes: int = 2,
    micro_b: int | None = None,
    d: int = RESIDENT_TRIATTN_HEAD_DIM,
    has_mask: bool = True,
) -> int:
    n_r = _align_up(n, 8)
    n_c = _padded_pair_n(n)
    pair = int(n) * int(n_r) * int(c) * elem_bytes
    bias_buf = (1 if save_p else 2) * int(h) * n_r * n_c * 4
    mask_t_buf = n_r * n_c * elem_bytes
    ln_stat_buf = 2 * n_r * n_c * 4
    stat_buf = int(n) * _align_up(2 * int(h), 8) * n_c * 4
    p_tile_buf = (2 * int(bb) * int(h) * n_r * n_c * elem_bytes) if save_p else 0
    eff_mb = int(bb) if micro_b is None else int(micro_b)
    if eff_mb < int(bb):
        strip_ws = (
            eff_mb * int(h) * n_r * n_c * 4
            + int(bb) * 8 * n_r * int(c) * elem_bytes
            + _padded_mb_ws_bytes(bb, h, d, n_c, elem_bytes, has_mask=has_mask)
        )
    else:
        strip_ws = int(bb) * (int(h) * n_r * n_c * 4 + 8 * n_r * int(c) * elem_bytes)
    weights = (5 * int(c) * int(c) + 8 * int(c) * 2) * elem_bytes + 8 * int(c) * 4
    return 4 * pair + bias_buf + mask_t_buf + ln_stat_buf + stat_buf + p_tile_buf + strip_ws + weights + int(extra_drop_bytes) + 3 * 1024 * 1024


def select_triattn_resident_plan(
    n: int,
    c: int = RESIDENT_TRIATTN_CHANNELS,
    h: int = RESIDENT_TRIATTN_HEADS,
    d: int = RESIDENT_TRIATTN_HEAD_DIM,
    *,
    save_p: bool = False,
    need_lse: bool = True,
    vmem_bytes: int | None = None,
    elem_bytes: int = 2,
    extra_drop_bytes: int = 0,
) -> TriAttnResidentPlan:
    """Compute a SKU-capped VMEM plan (``v6e`` 104 / ``v5e`` 95 / ``v5p`` 52 MiB)."""
    hw_vmem, _hw_cores, _hw_mxu, hw_chip = _get_tpu_hw_info()
    eff_vmem = int(hw_vmem if vmem_bytes is None else vmem_bytes)
    vmem_limit = min(int(eff_vmem * _VMEM_LIMIT_FRAC), _sku_vmem_cap_bytes(hw_chip, eff_vmem))
    n_i, c_i, h_i, d_i, eb = int(n), int(c), int(h), int(d), int(elem_bytes)
    eff_lse = bool(need_lse)
    eff_sp = bool(save_p) and eff_lse

    bb_fwd, est_fwd = 0, 0
    fwd_cands = _BWD_BT_CANDIDATES_PG1 if eff_sp else _FWD_BT_CANDIDATES
    for bb_try in fwd_cands:
        if bb_try <= n_i and n_i % bb_try == 0:
            est = _est_single_fwd_vmem_bytes(
                n_i, c_i, h_i, bb_try, need_lse=eff_lse, save_p=eff_sp,
                extra_drop_bytes=extra_drop_bytes, elem_bytes=eb,
            )
            if est <= vmem_limit:
                bb_fwd, est_fwd = bb_try, est
                break

    bb_bwd, est_bwd = 0, 0
    if eff_lse:
        bwd_cands = _BWD_BT_CANDIDATES_PG1 if eff_sp else _BWD_BT_CANDIDATES_PG0
        for bb_try in bwd_cands:
            if bb_try <= n_i and n_i % bb_try == 0:
                est = _est_single_bwd_vmem_bytes(
                    n_i, c_i, h_i, bb_try, save_p=eff_sp,
                    extra_drop_bytes=extra_drop_bytes, elem_bytes=eb,
                )
                if est <= vmem_limit:
                    bb_bwd, est_bwd = bb_try, est
                    break

    return TriAttnResidentPlan(
        chip=hw_chip,
        vmem_bytes=eff_vmem,
        vmem_limit_bytes=vmem_limit,
        n=n_i,
        c=c_i,
        h=h_i,
        d=d_i,
        bb_fwd=bb_fwd,
        bb_bwd=bb_bwd,
        save_p=eff_sp,
        need_lse=eff_lse,
        est_fwd_vmem_bytes=est_fwd,
        est_bwd_vmem_bytes=est_bwd,
    )


def _valid_bt(bt: int, n: int) -> bool:
    return bt >= 8 and (bt % 8) == 0 and (n % bt) == 0


def can_use_tpu_triattn_resident(
    x: jax.Array,
    *,
    orientation: str = "per_row",
    h: int = RESIDENT_TRIATTN_HEADS,
    d: int = RESIDENT_TRIATTN_HEAD_DIM,
    pair_mask: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    save_p: bool = False,
    need_lse: bool = True,
    bb_fwd: int | None = None,
    bb_bwd: int | None = None,
    fwd_bt: int | None = None,
    bwd_bt: int | None = None,
    fwd_micro_b: int | None = None,
    bwd_micro_b: int | None = None,
    bwd_delta_mode: str | None = None,
    vmem_bytes: int | None = None,
    interpret: bool | None = None,
) -> bool:
    """Return True if ``x`` and options are eligible for resident ``TriangleAttention``.

    In production (``interpret=False``), strictly gated to ``chip == "v6e"`` and
    ``128 <= N <= 192`` (``bchunk`` beats ``zx2`` on ``v5e`` and at ``N=64``).
    CPU ``interpret=True`` allows ``8 <= N <= 192`` for unit testing.
    """
    if x.ndim != 3 or int(x.shape[0]) != int(x.shape[1]):
        return False
    n, c = int(x.shape[0]), int(x.shape[2])
    use_interp = resolve_interpret_mode(interpret)
    min_n = 8 if use_interp else MIN_RESIDENT_TRIATTN_N
    if n > MAX_RESIDENT_TRIATTN_N or n < min_n or (n % 8) != 0:
        return False
    if c != RESIDENT_TRIATTN_CHANNELS or int(h) != RESIDENT_TRIATTN_HEADS or int(d) != RESIDENT_TRIATTN_HEAD_DIM:
        return False
    if orientation not in _SUPPORTED_ORIENTATIONS:
        return False
    if not use_interp and x.dtype != jnp.bfloat16:
        return False
    if x.dtype not in (jnp.bfloat16, jnp.float32):
        return False
    if pair_mask is not None and (pair_mask.ndim != 2 or tuple(pair_mask.shape) != (n, n)):
        return False
    if drop_scale is not None and not _is_broadcastable_to(tuple(drop_scale.shape), (n, n, c)):
        return False
    if not use_interp and not _has_pltpu():
        return False

    eff_lse = bool(need_lse)
    eff_sp = bool(save_p) and eff_lse
    extra_drop = _full_drop_bytes(drop_scale, n, c)
    eb = 2 if x.dtype == jnp.bfloat16 else 4
    plan = select_triattn_resident_plan(
        n, c, int(h), int(d), save_p=eff_sp, need_lse=eff_lse,
        vmem_bytes=vmem_bytes, elem_bytes=eb, extra_drop_bytes=extra_drop,
    )
    if not use_interp and str(plan.chip or "").strip().lower() != "v6e":
        return False
    raw_bf = fwd_bt if fwd_bt is not None else bb_fwd
    eff_bf = int(plan.bb_fwd if raw_bf is None else raw_bf)
    if not _valid_bt(eff_bf, n):
        return False
    try:
        eff_fwd_mb = _resolve_micro_b(fwd_micro_b, eff_bf, env_var=ENV_FWD_MICRO_B, default_cap=DEFAULT_FWD_MICRO_B)
        _resolve_bwd_delta_mode(bwd_delta_mode)
    except ValueError:
        return False
    est_f = _est_single_fwd_vmem_bytes(
        n, c, int(h), eff_bf, need_lse=eff_lse, save_p=eff_sp,
        extra_drop_bytes=extra_drop, elem_bytes=eb,
        micro_b=eff_fwd_mb, d=int(d), has_mask=pair_mask is not None,
    )
    if est_f > plan.vmem_limit_bytes:
        return False
    if not eff_lse:
        return True
    raw_bb = bwd_bt if bwd_bt is not None else bb_bwd
    eff_bb = int(plan.bb_bwd if raw_bb is None else raw_bb)
    if not _valid_bt(eff_bb, n):
        return False
    try:
        eff_bwd_mb = _resolve_micro_b(bwd_micro_b, eff_bb, env_var=ENV_BWD_MICRO_B, default_cap=DEFAULT_BWD_MICRO_B)
    except ValueError:
        return False
    est_b = _est_single_bwd_vmem_bytes(
        n, c, int(h), eff_bb, save_p=eff_sp,
        extra_drop_bytes=extra_drop, elem_bytes=eb,
        micro_b=eff_bwd_mb, d=int(d), has_mask=pair_mask is not None,
    )
    return est_b <= plan.vmem_limit_bytes


# ---------------------------------------------------------------------------
# Packing, masking, dropout, and bias helpers
# ---------------------------------------------------------------------------


def _unpack_full_drop(arr: jax.Array, drop_kind: str) -> jax.Array:
    """Expand canonicalized ``drop_scale`` array to broadcast against ``[N, N, C]``."""
    if drop_kind == "chan":
        return arr[None, :, :]
    if drop_kind == "col":
        return arr[:, None, :]
    return arr


def _drop_spec(pl, drop_kind: str, n: int, c: int):
    if drop_kind == "full":
        # Single-buffer mapped full dropout so vmap(B>1) never double-buffers 18 MiB FP32 tiles.
        return pl.BlockSpec(
            (n, n, c),
            lambda *_: (0, 0, 0),
            pipeline_mode=pl.Buffered(buffer_count=1),
        )
    if drop_kind == "row":
        return pl.BlockSpec((1, n, c), lambda *_: (0, 0, 0))
    if drop_kind == "col":
        return pl.BlockSpec((n, c), lambda *_: (0, 0))
    return pl.BlockSpec((1, c), lambda *_: (0, 0))


def _drop_slice_row(d_ref, drop_kind: str, sl):
    """Return dropout tile matching ``[bt, N, C]`` in canonical ``(row, col, c)`` frame."""
    arr = d_ref[sl].astype(jnp.float32) if drop_kind in ("full", "col") else d_ref[...].astype(jnp.float32)
    if drop_kind == "chan":
        return arr[None, :, :]
    if drop_kind == "col":
        return arr[:, None, :]
    return arr


def _drop_slice_col(d_ref, drop_kind: str, sl):
    """Return dropout tile matching ``[N, bt, C]`` in canonical ``(row, col, c)`` frame."""
    if drop_kind in ("full", "row"):
        return d_ref[:, sl, :].astype(jnp.float32)
    arr = d_ref[...].astype(jnp.float32)
    if drop_kind == "chan":
        return arr[None, :, :]
    if drop_kind == "col":
        return arr[:, None, :]
    return arr


def _pack_triattn_params(
    ln_scale: jax.Array,
    ln_offset: jax.Array,
    w_bias: jax.Array,
    w_q: jax.Array,
    w_k: jax.Array,
    w_v: jax.Array,
    w_g: jax.Array,
    b_g: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    act_dtype: jnp.dtype,
):
    """Pack AF2 TriangleAttention weights into transposed ``zx2`` rank-3 layouts."""
    c, h, d = int(w_q.shape[0]), int(w_q.shape[1]), int(w_q.shape[2])
    hd = h * d
    w_qk_t = jnp.concatenate(
        [w_q.reshape((c, hd)).T, w_k.reshape((c, hd)).T], axis=0
    ).astype(act_dtype)  # [2*HD, C]
    w_vg_t = jnp.concatenate(
        [w_v.reshape((c, hd)).T, w_g.reshape((c, hd)).T], axis=0
    ).astype(act_dtype)  # [2*HD, C]
    w_o_t = w_o.reshape((hd, c)).T.astype(act_dtype)  # [C, HD]
    h_pad = max(_DEFAULT_BIAS_HPAD, _align_up(h, 8))
    if h_pad > h:
        w_bias_pad = jnp.pad(w_bias.astype(act_dtype), ((0, 0), (0, h_pad - h)))
    else:
        w_bias_pad = w_bias.astype(act_dtype)
    z = jnp.zeros((c,), dtype=jnp.float32)
    vecs = jnp.stack(
        [
            ln_scale.astype(jnp.float32),
            ln_offset.astype(jnp.float32),
            b_g.reshape((hd,)).astype(jnp.float32),
            b_o.astype(jnp.float32),
            z,
            z,
            z,
            z,
        ],
        axis=0,
    )
    return (w_qk_t, w_vg_t, w_o_t, w_bias_pad, vecs)


def _center_and_scale_bias_qk_log2(b_qk: jax.Array) -> jax.Array:
    """Center ``[S_q, S_k]`` FP32 bias per query (axis 1) with stop_gradient shift and scale by ``log2(e)``."""
    bf = b_qk.astype(jnp.float32)
    finite = jnp.isfinite(bf)
    b_max = jax.lax.stop_gradient(jnp.max(jnp.where(finite, bf, -jnp.inf), axis=1, keepdims=True))
    b_shift = jnp.where(jnp.isfinite(b_max), b_max, 0.0)
    b_centered = jnp.where(finite, bf - b_shift, -jnp.inf)
    return jnp.where(finite, b_centered * _LOG2E, bf)


# ---------------------------------------------------------------------------
# Pure-JAX reference (used for exact argnums!=0 param grads & testing)
# ---------------------------------------------------------------------------


def _triattn_single_fwd_jax(
    x: jax.Array,
    ln_scale: jax.Array,
    ln_offset: jax.Array,
    w_bias: jax.Array,
    w_q: jax.Array,
    w_k: jax.Array,
    w_v: jax.Array,
    w_g: jax.Array,
    b_g: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    pair_mask: jax.Array | None,
    drop_scale: jax.Array | None,
    *,
    orientation: str,
    residual_add: bool,
    eps32: float,
    fast_var: bool,
    has_mask: bool,
    has_drop: bool,
) -> jax.Array:
    n, c = int(x.shape[0]), int(x.shape[2])
    h, d = int(w_q.shape[1]), int(w_q.shape[2])
    act_dtype = x.dtype
    dot_prec = _dot_prec(act_dtype)
    sc = float(d) ** (-0.5)
    q_scale = sc * _LOG2E

    x_f = x.astype(jnp.float32)
    xhat, _, _ = _ln_stats_f32(x_f, eps32, fast_var)
    x_ln = (
        xhat * ln_scale.astype(jnp.float32)[None, None, :]
        + ln_offset.astype(jnp.float32)[None, None, :]
    ).astype(act_dtype)

    if orientation == "per_column":
        x_ln_o = jnp.swapaxes(x_ln, 0, 1)
        m_o = jnp.swapaxes(pair_mask, 0, 1) if (has_mask and pair_mask is not None) else None
    else:
        x_ln_o = x_ln
        m_o = pair_mask if has_mask else None

    b_raw = jnp.dot(
        x_ln_o.reshape((n * n, c)), w_bias.astype(act_dtype),
        precision=dot_prec, preferred_element_type=jnp.float32,
    ).reshape((n, n, h))
    # [H, Q, K]
    b_qk = jnp.transpose(b_raw, (2, 0, 1))
    b_log2 = jax.vmap(_center_and_scale_bias_qk_log2)(b_qk)

    x_flat = x_ln_o.reshape((n * n, c))
    q = jnp.dot(x_flat, w_q.reshape((c, h * d)).astype(act_dtype), precision=dot_prec, preferred_element_type=jnp.float32).astype(act_dtype).reshape((n, n, h, d))
    k = jnp.dot(x_flat, w_k.reshape((c, h * d)).astype(act_dtype), precision=dot_prec, preferred_element_type=jnp.float32).astype(act_dtype).reshape((n, n, h, d))
    v = jnp.dot(x_flat, w_v.reshape((c, h * d)).astype(act_dtype), precision=dot_prec, preferred_element_type=jnp.float32).astype(act_dtype).reshape((n, n, h, d))
    g_pre = (
        jnp.dot(x_flat, w_g.reshape((c, h * d)).astype(act_dtype), precision=dot_prec, preferred_element_type=jnp.float32)
        .astype(act_dtype).astype(jnp.float32).reshape((n, n, h, d))
        + b_g.astype(jnp.float32)[None, None, :, :]
    )

    if has_mask and m_o is not None:
        m_b = m_o.astype(jnp.float32) > 0.5
        has_v = jnp.sum(m_b.astype(jnp.float32), axis=-1) > 0.5
    else:
        m_b = jnp.ones((n, n), dtype=jnp.bool_)
        has_v = jnp.ones((n,), dtype=jnp.bool_)

    # FP32 batched einsums avoid the macOS XLA:CPU BF16xBF16=F32 DotThunk bug;
    # 100% DCE'd under jax.grad(..., argnums=0) on TPU.
    q_log2 = (q.astype(jnp.float32) * q_scale).astype(act_dtype)
    s_qk = (
        jnp.einsum("bqhd,bkhd->bhqk", q_log2.astype(jnp.float32), k.astype(jnp.float32), precision=dot_prec)
        + b_log2[None, :, :, :]
    )
    km = m_b[:, None, None, :]
    hv = has_v[:, None, None, None]
    logits_m = jnp.where(km, s_qk, -jnp.inf)
    m_raw = jax.lax.stop_gradient(jnp.max(logits_m, axis=-1, keepdims=True))
    m_q = jnp.where(hv & jnp.isfinite(m_raw), m_raw, 0.0)
    u_qk = jnp.exp2(logits_m - m_q)
    u_bf = u_qk.astype(act_dtype)
    l_q = jnp.sum(u_bf.astype(jnp.float32), axis=-1, keepdims=True)
    valid_l = hv & (l_q > 0.0)
    inv_l_q = jnp.where(valid_l, 1.0 / jnp.where(valid_l, l_q, 1.0), 0.0)
    o = jnp.einsum("bkhd,bhqk->bqhd", v.astype(jnp.float32), u_bf.astype(jnp.float32), precision=dot_prec)
    o = (o * jnp.transpose(inv_l_q, (0, 2, 1, 3))).astype(act_dtype)
    o = jnp.where(has_v[:, None, None, None], o, jnp.zeros((), dtype=act_dtype))

    o_gated = (o.astype(jnp.float32) * jax.nn.sigmoid(g_pre)).astype(act_dtype)
    delta_o = (
        jnp.dot(
            o_gated.reshape((n * n, h * d)), w_o.reshape((h * d, c)).astype(act_dtype),
            precision=dot_prec, preferred_element_type=jnp.float32,
        ).astype(act_dtype).astype(jnp.float32)
        + b_o.astype(jnp.float32)[None, :]
    ).reshape((n, n, c))
    if orientation == "per_column":
        delta_o = jnp.swapaxes(delta_o, 0, 1)
    delta_f = delta_o.astype(act_dtype).astype(jnp.float32)
    if has_drop and drop_scale is not None:
        ds = drop_scale.astype(jnp.float32)
        if ds.ndim < 3:
            ds = ds.reshape((1,) * (3 - ds.ndim) + tuple(ds.shape))
        delta_f = delta_f * ds
    y_f = (x_f + delta_f) if residual_add else delta_f
    return y_f.astype(act_dtype)


# ---------------------------------------------------------------------------
# Reusable zx2 rank-3 batched VMEM-resident forward & bwd_act stage bodies
# ---------------------------------------------------------------------------


def _prep_ln_bias_vmem(
    x_ref, m_ref, w_b, ln_s, ln_o, x_ln_s, b_s, m_t_s,
    *, n: int, c: int, h: int, bt: int,
    is_per_col: bool, eps32: float, fast_var: bool, has_mask: bool,
    act_dtype: jnp.dtype, dot_prec, pl,
    mu_s=None, rstd_s=None, compute_bias: bool = True,
):
    """Pass 1: centered FP32 LayerNorm -> ``x_ln_s`` + optional MXU bias -> ``b_s`` + optional ``m_t_s``."""
    n_strips = n // bt
    h_pad = int(w_b.shape[1])

    def _p1(s_idx, _):
        sl = pl.ds(s_idx * bt, bt)
        xf = x_ref[sl].astype(jnp.float32)
        if mu_s is not None and rstd_s is not None:
            mean = jnp.mean(xf, axis=-1, keepdims=True)
            diff = xf - mean
            if fast_var:
                var = jnp.maximum(jnp.mean(xf * xf, axis=-1, keepdims=True) - mean * mean, 0.0)
            else:
                var = jnp.mean(diff * diff, axis=-1, keepdims=True)
            rstd = jax.lax.rsqrt(var + eps32)
            xhat = diff * rstd
            mu_s[sl] = mean.reshape((bt, n))
            rstd_s[sl] = rstd.reshape((bt, n))
        else:
            xhat, _, _ = _ln_stats_f32(xf, eps32, fast_var)
        xln = (xhat * ln_s[None, :, :] + ln_o[None, :, :]).astype(act_dtype)
        x_ln_s[sl] = xln
        if compute_bias:
            bs = jnp.dot(
                xln.reshape((bt * n, c)), w_b,
                precision=dot_prec, preferred_element_type=jnp.float32,
            ).reshape((bt, n, h_pad))
            b_s[:, sl, :] = jnp.transpose(bs[:, :, :h], (2, 0, 1))
        return None

    jax.lax.fori_loop(0, n_strips, _p1, None)
    if compute_bias:
        for hh in range(h):
            bh = b_s[hh].T if is_per_col else b_s[hh]
            b_s[hh] = _center_and_scale_bias_qk_log2(bh)
    if has_mask and is_per_col:
        # Evoformer can supply an FP32 binary mask for BF16 activations.
        m_t_s[...] = m_ref[...].T.astype(act_dtype)


def _zx2_fwd_strip(
    s_idx, x_ref, m_src, d_ref, y_ref, p_ref, stat_ref,
    x_ln_s, b_heads, wqkt, wvgt, wot, bgt, bot,
    *, n: int, h: int, d: int, bt: int, micro_b: int,
    is_per_col: bool, residual_add: bool,
    has_mask: bool, has_drop: bool, drop_kind: str,
    need_lse: bool, save_p: bool,
    act_dtype: jnp.dtype, dot_prec, q_scale: float, pl,
    mb_ws: tuple = (),
):
    """Process one tile-aligned strip ``bt`` of rank-3 zero-transpose forward.

    When ``micro_b < bt``, ``QKVG`` and ``OutProj`` stay batched at ``bt`` while
    the attention score/softmax block runs inside a ``fori_loop`` at ``micro_b``
    using VMEM scratch refs (zero ``dynamic_slice`` / ``dynamic_update_slice``
    on registers, zero sublane padding, and small ``[micro_b, N, N]`` scores).
    """
    hd = h * d
    zero_act = jnp.zeros((), dtype=act_dtype)
    sl = pl.ds(s_idx * bt, bt)
    x_sl = jnp.swapaxes(x_ln_s[:, sl, :], 0, 1) if is_per_col else x_ln_s[sl]

    # [2*HD, C] x [bt, N, C] -> [2*HD, bt, N] (zero x_t transpose!).
    qkt = jax.lax.dot_general(
        wqkt, x_sl, (((1,), (2,)), ((), ())),
        precision=dot_prec, preferred_element_type=jnp.float32,
    ).astype(act_dtype)
    vgt = jax.lax.dot_general(
        wvgt, x_sl, (((1,), (2,)), ((), ())),
        precision=dot_prec, preferred_element_type=jnp.float32,
    ).astype(act_dtype)

    if has_mask:
        ms = m_src[sl, pl.ds(0, n)].astype(jnp.float32)
        km_cmp_all = (ms > 0.5)[:, None, :]
        hv_3d_all = jnp.broadcast_to((jnp.sum(ms, axis=-1) > 0.5)[:, None, None], (bt, 1, 1))
    else:
        km_cmp_all = jnp.ones((bt, 1, n), dtype=jnp.bool_)
        hv_3d_all = jnp.ones((bt, 1, 1), dtype=jnp.bool_)

    if micro_b == bt:
        o_heads = []
        mq_l = []
        il_l = []
        p_l = []
        for hh in range(h):
            qh = (qkt[hh * d:(hh + 1) * d].astype(jnp.float32) * q_scale).astype(act_dtype)
            kh = qkt[hd + hh * d:hd + (hh + 1) * d]
            vh = vgt[hh * d:(hh + 1) * d]
            s = (
                jax.lax.dot_general(
                    qh, kh, (((0,), (0,)), ((1,), (1,))),
                    precision=dot_prec, preferred_element_type=jnp.float32,
                )
                + b_heads[hh][None]
            )
            lm = jnp.where(km_cmp_all, s, -jnp.inf) if has_mask else s
            mr = jnp.max(lm, axis=2, keepdims=True)
            mq = jnp.where(hv_3d_all & jnp.isfinite(mr), mr, 0.0) if has_mask else jnp.where(jnp.isfinite(mr), mr, 0.0)
            ub = jnp.exp2(lm - mq).astype(act_dtype)
            lq = jnp.sum(ub.astype(jnp.float32), axis=2, keepdims=True)
            vl = (hv_3d_all & (lq > 0.0)) if has_mask else (lq > 0.0)
            il = jnp.where(vl, 1.0 / jnp.where(vl, lq, 1.0), 0.0)
            o_bdq = jax.lax.dot_general(
                vh, ub, (((2,), (2,)), ((1,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
            o_bdq = (o_bdq * jnp.transpose(il, (0, 2, 1))).astype(act_dtype)
            if has_mask:
                o_bdq = jnp.where(hv_3d_all, o_bdq, zero_act)
            o_heads.append(o_bdq)
            if need_lse:
                mq_l.append(mq.reshape((bt, 1, n)))
                il_l.append(il.reshape((bt, 1, n)))
                if save_p:
                    p_l.append(ub)

        if need_lse:
            stat_ref[sl] = jnp.concatenate(mq_l + il_l, axis=1)
            if save_p:
                p_ref[...] = jnp.stack(p_l, axis=1)

        o_cat = jnp.concatenate(o_heads, axis=1)  # [bt, HD, N]
        g_cat = jnp.transpose(vgt[hd:], (1, 0, 2))  # 1 transpose total (not 4)
    else:
        mb = micro_b
        qkt_s, vgt_s, o_s, km_s, hv_s = mb_ws
        # Swap outer dims (2*HD, bt) leaving minor lane dim N untouched.
        qkt_s[...] = jnp.transpose(qkt, (1, 0, 2))
        vgt_s[...] = jnp.transpose(vgt, (1, 0, 2))
        if has_mask:
            km_s[...] = km_cmp_all.astype(act_dtype)
            hv_s[...] = hv_3d_all.astype(act_dtype)

        def _micro_fwd(m_idx, _):
            m_start = m_idx * mb
            m_sl = pl.ds(m_start, mb)
            qkt_m = qkt_s[m_sl]
            vgt_m = vgt_s[m_sl]
            if has_mask:
                km_m = km_s[m_sl] > 0.5
                hv_m = hv_s[m_sl] > 0.5
            o_heads_m = []
            mq_m_l = []
            il_m_l = []
            p_m_l = []
            for hh in range(h):
                qh = (qkt_m[:, hh * d:(hh + 1) * d, :].astype(jnp.float32) * q_scale).astype(act_dtype)
                kh = qkt_m[:, hd + hh * d:hd + (hh + 1) * d, :]
                vh = vgt_m[:, hh * d:(hh + 1) * d, :]
                s = (
                    jax.lax.dot_general(
                        qh, kh, (((1,), (1,)), ((0,), (0,))),
                        precision=dot_prec, preferred_element_type=jnp.float32,
                    )
                    + b_heads[hh][None]
                )
                lm = jnp.where(km_m, s, -jnp.inf) if has_mask else s
                mr = jnp.max(lm, axis=2, keepdims=True)
                mq = jnp.where(hv_m & jnp.isfinite(mr), mr, 0.0) if has_mask else jnp.where(jnp.isfinite(mr), mr, 0.0)
                ub = jnp.exp2(lm - mq).astype(act_dtype)
                lq = jnp.sum(ub.astype(jnp.float32), axis=2, keepdims=True)
                vl = (hv_m & (lq > 0.0)) if has_mask else (lq > 0.0)
                il = jnp.where(vl, 1.0 / jnp.where(vl, lq, 1.0), 0.0)
                o_bdq = jax.lax.dot_general(
                    vh, ub, (((2,), (2,)), ((0,), (0,))),
                    precision=dot_prec, preferred_element_type=jnp.float32,
                )
                o_bdq = (o_bdq * jnp.transpose(il, (0, 2, 1))).astype(act_dtype)
                if has_mask:
                    o_bdq = jnp.where(hv_m, o_bdq, zero_act)
                o_heads_m.append(o_bdq)
                if need_lse:
                    mq_m_l.append(mq.reshape((mb, 1, n)))
                    il_m_l.append(il.reshape((mb, 1, n)))
                    if save_p:
                        p_m_l.append(ub)

            if need_lse:
                stat_ref[pl.ds(s_idx * bt + m_start, mb)] = jnp.concatenate(mq_m_l + il_m_l, axis=1)
                if save_p:
                    p_ref[m_sl] = jnp.stack(p_m_l, axis=1)

            o_s[m_sl] = jnp.concatenate(o_heads_m, axis=1)
            return None

        jax.lax.fori_loop(0, bt // mb, _micro_fwd, None)
        o_cat = o_s[...]
        g_cat = vgt_s[:, hd:, :]

    og = (o_cat.astype(jnp.float32) * jax.nn.sigmoid(g_cat.astype(jnp.float32) + bgt[None, :, :])).astype(act_dtype)
    dt = (
        jax.lax.dot_general(
            og, wot, (((1,), (1,)), ((), ())),
            precision=dot_prec, preferred_element_type=jnp.float32,
        ).astype(act_dtype).astype(jnp.float32)
        + bot.T[None, :, :]
    ).astype(act_dtype)

    if is_per_col:
        delta_f = jnp.swapaxes(dt, 0, 1).astype(jnp.float32)
        if has_drop:
            delta_f = delta_f * _drop_slice_col(d_ref, drop_kind, sl)
        y_tile = (delta_f + x_ref[:, sl, :].astype(jnp.float32)) if residual_add else delta_f
        y_ref[:, sl, :] = y_tile.astype(act_dtype)
    else:
        delta_f = dt.astype(jnp.float32)
        if has_drop:
            delta_f = delta_f * _drop_slice_row(d_ref, drop_kind, sl)
        y_tile = (delta_f + x_ref[sl].astype(jnp.float32)) if residual_add else delta_f
        y_ref[sl] = y_tile.astype(act_dtype)


def _zx2_bwd_strip(
    s_idx, m_src, d_ref, dy_ref, p_ref, stat_ref, dx_ref,
    x_ln_s, b_heads, wqkt, wvgt, wo_k, wq_k, wv_k, bgt,
    *, n: int, h: int, d: int, bt: int, micro_b: int, bwd_delta_mode: str,
    is_per_col: bool, has_mask: bool, has_drop: bool, drop_kind: str,
    save_p: bool, act_dtype: jnp.dtype, dot_prec, sc: float, q_scale: float, pl,
    mb_ws: tuple = (),
):
    """Process one tile-aligned strip ``bt`` of rank-3 zero-transpose activation backward.

    Supports ``bwd_delta_mode="d32"`` (default, 6x narrower ``D=32`` softmax
    delta reusing ``o_unnorm = u @ v``) vs ``"n_score"`` (score-sized ``N``
    reduction) and ``micro_b`` sub-tiling around the attention score/softmax block.
    """
    hd = h * d
    use_d32 = bwd_delta_mode == "d32"
    zero_act = jnp.zeros((), dtype=act_dtype)
    sl = pl.ds(s_idx * bt, bt)
    if is_per_col:
        x_sl = jnp.swapaxes(x_ln_s[:, sl, :], 0, 1)
        dy_f = dy_ref[:, sl, :].astype(jnp.float32)
        if has_drop:
            dy_f = dy_f * _drop_slice_col(d_ref, drop_kind, sl)
        dy_d = jnp.swapaxes(dy_f.astype(act_dtype), 0, 1)
    else:
        x_sl = x_ln_s[sl]
        dy_f = dy_ref[sl].astype(jnp.float32)
        if has_drop:
            dy_f = dy_f * _drop_slice_row(d_ref, drop_kind, sl)
        dy_d = dy_f.astype(act_dtype)

    qkt = jax.lax.dot_general(
        wqkt, x_sl, (((1,), (2,)), ((), ())),
        precision=dot_prec, preferred_element_type=jnp.float32,
    ).astype(act_dtype)
    vgt = jax.lax.dot_general(
        wvgt, x_sl, (((1,), (2,)), ((), ())),
        precision=dot_prec, preferred_element_type=jnp.float32,
    ).astype(act_dtype)
    dog = jax.lax.dot_general(
        wo_k, dy_d, (((1,), (2,)), ((), ())),
        precision=dot_prec, preferred_element_type=jnp.float32,
    ).astype(act_dtype)

    if has_mask:
        ms = m_src[sl, pl.ds(0, n)].astype(jnp.float32)
        km_cmp_all = (ms > 0.5)[:, None, :]
        has_v_bt = jnp.sum(ms, axis=-1) > 0.5
        hv_3d_all = jnp.broadcast_to(has_v_bt[:, None, None], (bt, 1, 1))
        hv_dbn_all = jnp.broadcast_to(has_v_bt[None, :, None], (1, bt, 1))
    else:
        km_cmp_all = jnp.ones((bt, 1, n), dtype=jnp.bool_)
        hv_3d_all = jnp.ones((bt, 1, 1), dtype=jnp.bool_)
        hv_dbn_all = jnp.ones((1, bt, 1), dtype=jnp.bool_)

    if micro_b == bt:
        st = stat_ref[sl]
        p_strip = p_ref[...] if save_p else None
        dq_l, dk_l, dv_l, dg_l, ds_sums = [], [], [], [], []
        for hh in range(h):
            qh = (qkt[hh * d:(hh + 1) * d].astype(jnp.float32) * q_scale).astype(act_dtype)
            kh = qkt[hd + hh * d:hd + (hh + 1) * d]
            vh = vgt[hh * d:(hh + 1) * d]
            gh = vgt[hd + hh * d:hd + (hh + 1) * d].astype(jnp.float32) + bgt[hh * d:(hh + 1) * d][:, None, :]
            gs = jax.nn.sigmoid(gh)
            dog_h = dog[hh * d:(hh + 1) * d].astype(jnp.float32)
            il_q = st[:, h + hh:h + hh + 1, :]  # [bt, 1, N]
            il_dbn = jnp.transpose(il_q, (1, 0, 2))  # [1, bt, N]
            if save_p:
                ub = p_strip[:, hh, :, :]
            else:
                mq = jnp.transpose(st[:, hh:hh + 1, :], (0, 2, 1))
                s = (
                    jax.lax.dot_general(
                        qh, kh, (((0,), (0,)), ((1,), (1,))),
                        precision=dot_prec, preferred_element_type=jnp.float32,
                    )
                    + b_heads[hh][None]
                )
                ub = jnp.exp2((jnp.where(km_cmp_all, s, -jnp.inf) if has_mask else s) - mq).astype(act_dtype)
            o_unnorm = jax.lax.dot_general(
                vh, ub, (((2,), (2,)), ((1,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )  # [bt, D, N] FP32
            o_bdq = (o_unnorm * il_q).astype(act_dtype)
            if has_mask:
                o_bdq = jnp.where(hv_3d_all, o_bdq, zero_act)
            dog_b = dog_h * gs
            dg_bdn = (o_bdq.astype(jnp.float32) * jnp.transpose(dog_b * (1.0 - gs), (1, 0, 2))).astype(act_dtype)
            dov = (dog_b * il_dbn).astype(act_dtype)
            if has_mask:
                dov = jnp.where(hv_dbn_all, dov, zero_act)
            dv_bdk = jax.lax.dot_general(
                dov, ub, (((2,), (1,)), ((1,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            ).astype(act_dtype)
            dp = jax.lax.dot_general(
                dov, vh, (((0,), (0,)), ((1,), (1,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
            if use_d32:
                delta_q = jnp.sum(
                    o_unnorm * jnp.transpose(dov.astype(jnp.float32), (1, 0, 2)),
                    axis=1, keepdims=True,
                )
                delq = jnp.transpose(delta_q * il_q, (0, 2, 1))
                ds = ub.astype(jnp.float32) * (dp - delq)
            else:
                uf = ub.astype(jnp.float32)
                il_bt = jnp.transpose(il_q, (0, 2, 1))
                delq = jnp.sum(uf * dp, axis=2, keepdims=True) * il_bt
                ds = uf * (dp - delq)
            if has_mask:
                ds = jnp.where(km_cmp_all, ds, 0.0)
            dsb = ds.astype(act_dtype)
            dq_bdq = (
                jax.lax.dot_general(
                    kh, dsb, (((2,), (2,)), ((1,), (0,))),
                    precision=dot_prec, preferred_element_type=jnp.float32,
                )
                * sc
            ).astype(act_dtype)
            dk_bdk = (
                jax.lax.dot_general(
                    qh, dsb, (((2,), (1,)), ((1,), (0,))),
                    precision=dot_prec, preferred_element_type=jnp.float32,
                )
                * (1.0 / _LOG2E)
            ).astype(act_dtype)
            dq_l.append(dq_bdq)
            dk_l.append(dk_bdk)
            dv_l.append(dv_bdk)
            dg_l.append(dg_bdn)
            ds_sums.append(jnp.sum(ds, axis=0))
        dqk = jnp.concatenate(dq_l + dk_l, axis=1)
        dvg = jnp.concatenate(dv_l + dg_l, axis=1)
        ds_out = tuple(ds_sums)
    else:
        mb = micro_b
        qkt_s, vgt_s, dog_s, km_s, hv_s = mb_ws
        # Swap outer dims (channels, bt) leaving minor lane dim N untouched.
        qkt_s[...] = jnp.transpose(qkt, (1, 0, 2))
        vgt_s[...] = jnp.transpose(vgt, (1, 0, 2))
        dog_s[...] = jnp.transpose(dog, (1, 0, 2))
        if has_mask:
            km_s[...] = km_cmp_all.astype(act_dtype)
            hv_s[...] = hv_3d_all.astype(act_dtype)
        ds_init = tuple(jnp.zeros((n, n), dtype=jnp.float32) for _ in range(h))

        def _micro_bwd(m_idx, ds_acc):
            m_start = m_idx * mb
            m_sl = pl.ds(m_start, mb)
            qkt_m = qkt_s[m_sl]
            vgt_m = vgt_s[m_sl]
            dog_m = dog_s[m_sl]
            st_m = stat_ref[pl.ds(s_idx * bt + m_start, mb)]
            p_m = p_ref[m_sl] if save_p else None
            if has_mask:
                km_m = km_s[m_sl] > 0.5
                hv_m = hv_s[m_sl] > 0.5
            dq_m_l, dk_m_l, dv_m_l, dg_m_l, ds_m_next = [], [], [], [], []
            for hh in range(h):
                qh = (qkt_m[:, hh * d:(hh + 1) * d, :].astype(jnp.float32) * q_scale).astype(act_dtype)
                kh = qkt_m[:, hd + hh * d:hd + (hh + 1) * d, :]
                vh = vgt_m[:, hh * d:(hh + 1) * d, :]
                gh = (
                    vgt_m[:, hd + hh * d:hd + (hh + 1) * d, :].astype(jnp.float32)
                    + bgt[hh * d:(hh + 1) * d][None, :, :]
                )
                gs = jax.nn.sigmoid(gh)
                dog_h = dog_m[:, hh * d:(hh + 1) * d, :].astype(jnp.float32)
                il_q = st_m[:, h + hh:h + hh + 1, :]  # [mb, 1, N]
                if save_p:
                    ub = p_m[:, hh, :, :]
                else:
                    mq = jnp.transpose(st_m[:, hh:hh + 1, :], (0, 2, 1))
                    s = (
                        jax.lax.dot_general(
                            qh, kh, (((1,), (1,)), ((0,), (0,))),
                            precision=dot_prec, preferred_element_type=jnp.float32,
                        )
                        + b_heads[hh][None]
                    )
                    ub = jnp.exp2((jnp.where(km_m, s, -jnp.inf) if has_mask else s) - mq).astype(act_dtype)
                o_unnorm = jax.lax.dot_general(
                    vh, ub, (((2,), (2,)), ((0,), (0,))),
                    precision=dot_prec, preferred_element_type=jnp.float32,
                )  # [mb, D, N] FP32
                o_bdq = (o_unnorm * il_q).astype(act_dtype)
                if has_mask:
                    o_bdq = jnp.where(hv_m, o_bdq, zero_act)
                dog_b = dog_h * gs
                dg_bdn = (o_bdq.astype(jnp.float32) * dog_b * (1.0 - gs)).astype(act_dtype)
                dov = (dog_b * il_q).astype(act_dtype)
                if has_mask:
                    dov = jnp.where(hv_m, dov, zero_act)
                dv_bdk = jax.lax.dot_general(
                    dov, ub, (((2,), (1,)), ((0,), (0,))),
                    precision=dot_prec, preferred_element_type=jnp.float32,
                ).astype(act_dtype)
                dp = jax.lax.dot_general(
                    dov, vh, (((1,), (1,)), ((0,), (0,))),
                    precision=dot_prec, preferred_element_type=jnp.float32,
                )
                if use_d32:
                    delta_q = jnp.sum(o_unnorm * dov.astype(jnp.float32), axis=1, keepdims=True)
                    delq = jnp.transpose(delta_q * il_q, (0, 2, 1))
                    ds = ub.astype(jnp.float32) * (dp - delq)
                else:
                    uf = ub.astype(jnp.float32)
                    il_bt = jnp.transpose(il_q, (0, 2, 1))
                    delq = jnp.sum(uf * dp, axis=2, keepdims=True) * il_bt
                    ds = uf * (dp - delq)
                if has_mask:
                    ds = jnp.where(km_m, ds, 0.0)
                dsb = ds.astype(act_dtype)
                dq_bdq = (
                    jax.lax.dot_general(
                        kh, dsb, (((2,), (2,)), ((0,), (0,))),
                        precision=dot_prec, preferred_element_type=jnp.float32,
                    )
                    * sc
                ).astype(act_dtype)
                dk_bdk = (
                    jax.lax.dot_general(
                        qh, dsb, (((2,), (1,)), ((0,), (0,))),
                        precision=dot_prec, preferred_element_type=jnp.float32,
                    )
                    * (1.0 / _LOG2E)
                ).astype(act_dtype)
                dq_m_l.append(dq_bdq)
                dk_m_l.append(dk_bdk)
                dv_m_l.append(dv_bdk)
                dg_m_l.append(dg_bdn)
                ds_m_next.append(ds_acc[hh] + jnp.sum(ds, axis=0))
            # Safe in-place reuse: slice m_sl of qkt_s/vgt_s is never read again.
            qkt_s[m_sl] = jnp.concatenate(dq_m_l + dk_m_l, axis=1)
            vgt_s[m_sl] = jnp.concatenate(dv_m_l + dg_m_l, axis=1)
            return tuple(ds_m_next)

        ds_out = jax.lax.fori_loop(0, bt // mb, _micro_bwd, ds_init)
        dqk = qkt_s[...]
        dvg = vgt_s[...]

    dxln = (
        jax.lax.dot_general(
            dqk, wq_k, (((1,), (1,)), ((), ())),
            precision=dot_prec, preferred_element_type=jnp.float32,
        )
        + jax.lax.dot_general(
            dvg, wv_k, (((1,), (1,)), ((), ())),
            precision=dot_prec, preferred_element_type=jnp.float32,
        )
    ).astype(act_dtype)
    if is_per_col:
        dx_ref[:, sl, :] = jnp.swapaxes(dxln, 0, 1)
    else:
        dx_ref[sl] = dxln
    return ds_out


def _zx2_bwd_p3_ln(
    x_ref, dy_ref, dx_ref, db_s, mu_s, rstd_s, wb_t, ln_s,
    *, n: int, c: int, h: int, bt: int, h_pad: int,
    is_per_col: bool, residual_add: bool, eps32: float, fast_var: bool,
    act_dtype: jnp.dtype, dot_prec, pl,
):
    """Pass 3: transpose ``db_s`` once in VMEM if ``per_column``, then run cached-stat LN backward."""
    n_strips = n // bt
    if is_per_col:
        # bias_col[q, k] = dot(x_ln[k, q], w_b) => dL/dx_ln[k, q] uses db_col^T[k, q].
        for hh in range(h):
            db_s[hh] = db_s[hh].T
    pad_zeros = [jnp.zeros((bt, n), dtype=jnp.float32)] * (h_pad - h)

    def _p3(s_idx, _):
        sl = pl.ds(s_idx * bt, bt)
        db_rows = [db_s[hh, sl, :] for hh in range(h)] + pad_zeros
        db_s2 = jnp.stack(db_rows, axis=-1).reshape((bt * n, h_pad)).astype(act_dtype)
        dxb = jnp.dot(
            db_s2, wb_t, precision=dot_prec, preferred_element_type=jnp.float32,
        ).reshape((bt, n, c))
        dxt = dx_ref[sl].astype(jnp.float32) + dxb
        xf = x_ref[sl].astype(jnp.float32)
        if fast_var:
            dx_f = _ln_bwd_act_core_f32(dxt, xf, ln_s[None, :, :], eps32, True)
        else:
            mu = mu_s[sl][:, :, None]
            rstd = rstd_s[sl][:, :, None]
            xhat = (xf - mu) * rstd
            g = dxt * ln_s[None, :, :]
            c1 = jnp.mean(g, axis=-1, keepdims=True)
            c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
            dx_f = (g - c1 - xhat * c2) * rstd
        if residual_add:
            dx_f = dx_f + dy_ref[sl].astype(jnp.float32)
        dx_ref[sl] = dx_f.astype(act_dtype)
        return None

    jax.lax.fori_loop(0, n_strips, _p3, None)


# ---------------------------------------------------------------------------
# Cached single-orientation Pallas calls (stat-only grid=1 & save_p grid=N//bt)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _cached_single_fwd_call(
    n: int, c: int, h: int, d: int, bt: int, micro_b: int, vmem_limit_bytes: int,
    act_dtype: jnp.dtype, is_per_col: bool, residual_add: bool,
    eps32: float, fast_var: bool, has_mask: bool, has_drop: bool,
    drop_kind: str, need_lse: bool, save_p: bool, h_pad: int, interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    hd = h * d
    n_strips = n // bt
    dot_prec = _dot_prec(act_dtype)
    sc = float(d) ** (-0.5)
    q_scale = sc * _LOG2E
    eff_sp = bool(need_lse and save_p)

    single_buf = pl.Buffered(buffer_count=1)
    param_specs = [
        pl.BlockSpec((n, n, c), lambda *_: (0, 0, 0), pipeline_mode=single_buf),
        pl.BlockSpec((n, n), lambda *_: (0, 0)),
        _drop_spec(pl, drop_kind, n, c),
        pl.BlockSpec((2 * hd, c), lambda *_: (0, 0)),
        pl.BlockSpec((2 * hd, c), lambda *_: (0, 0)),
        pl.BlockSpec((c, hd), lambda *_: (0, 0)),
        pl.BlockSpec((c, h_pad), lambda *_: (0, 0)),
        pl.BlockSpec((8, c), lambda *_: (0, 0)),
    ]
    scratch = [
        pltpu.VMEM((n, n, c), act_dtype),
        pltpu.VMEM((h, n, n), jnp.float32),
        pltpu.VMEM((n, n) if (has_mask and is_per_col) else (1, 1), act_dtype),
    ]
    use_mb_ws = micro_b < bt
    if use_mb_ws:
        scratch.extend([
            pltpu.VMEM((bt, 2 * hd, n), act_dtype),
            pltpu.VMEM((bt, 2 * hd, n), act_dtype),
            pltpu.VMEM((bt, hd, n), act_dtype),
            pltpu.VMEM((bt, 1, n) if has_mask else (1, 1, 1), act_dtype),
            pltpu.VMEM((bt, 1, 1) if has_mask else (1, 1, 1), act_dtype),
        ])
    tag_o = "c" if is_per_col else "r"
    tag_l = ("lsep" if eff_sp else "lse") if need_lse else ""
    tag_mb = f"_mb{micro_b}" if micro_b != bt else ""
    kname = f"tc2_tpu_tri_res_fwd{tag_l}_n{n}_{tag_o}_bt{bt}{tag_mb}"

    if eff_sp:
        def _k_grid(x_ref, m_ref, d_ref, wqkt_ref, wvgt_ref, wot_ref, wb_ref, vec_ref, y_ref, p_ref, stat_ref, x_ln_s, b_s, m_t_s, *mb_ws):
            s_idx = pl.program_id(0)
            wqkt, wvgt, wot, wb_p = wqkt_ref[...], wvgt_ref[...], wot_ref[...], wb_ref[...]
            vc = vec_ref[...]
            ln_s, ln_o, bgt, bot = vc[0:1], vc[1:2], vc[2:3].T, vc[3:4].T

            @pl.when(s_idx == 0)
            def _do_p1():
                _prep_ln_bias_vmem(
                    x_ref, m_ref, wb_p, ln_s, ln_o, x_ln_s, b_s, m_t_s,
                    n=n, c=c, h=h, bt=bt, is_per_col=is_per_col,
                    eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    act_dtype=act_dtype, dot_prec=dot_prec, pl=pl,
                )

            b_heads = [b_s[hh] for hh in range(h)]
            m_src = m_t_s if (has_mask and is_per_col) else m_ref
            _zx2_fwd_strip(
                s_idx, x_ref, m_src, d_ref, y_ref, p_ref, stat_ref,
                x_ln_s, b_heads, wqkt, wvgt, wot, bgt, bot,
                n=n, h=h, d=d, bt=bt, micro_b=micro_b,
                is_per_col=is_per_col, residual_add=residual_add,
                has_mask=has_mask, has_drop=has_drop, drop_kind=drop_kind,
                need_lse=True, save_p=True, act_dtype=act_dtype, dot_prec=dot_prec, q_scale=q_scale, pl=pl,
                mb_ws=mb_ws,
            )

        return pl.pallas_call(
            _k_grid,
            out_shape=[
                jax.ShapeDtypeStruct((n, n, c), act_dtype),
                jax.ShapeDtypeStruct((n, h, n, n), act_dtype),
                jax.ShapeDtypeStruct((n, 2 * h, n), jnp.float32),
            ],
            grid=(n_strips,),
            in_specs=param_specs,
            out_specs=[
                pl.BlockSpec((n, n, c), lambda *_: (0, 0, 0), pipeline_mode=single_buf),
                pl.BlockSpec((bt, h, n, n), lambda s_idx: (s_idx, 0, 0, 0)),
                pl.BlockSpec((n, 2 * h, n), lambda *_: (0, 0, 0), pipeline_mode=single_buf),
            ],
            scratch_shapes=scratch,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            interpret=interpret,
            name=kname,
        )

    def _k_one(x_ref, m_ref, d_ref, wqkt_ref, wvgt_ref, wot_ref, wb_ref, vec_ref, y_ref, *rest):
        if need_lse:
            stat_ref, x_ln_s, b_s, m_t_s, *mb_ws = rest
        else:
            stat_ref = None
            x_ln_s, b_s, m_t_s, *mb_ws = rest
        wqkt, wvgt, wot, wb_p = wqkt_ref[...], wvgt_ref[...], wot_ref[...], wb_ref[...]
        vc = vec_ref[...]
        ln_s, ln_o, bgt, bot = vc[0:1], vc[1:2], vc[2:3].T, vc[3:4].T
        _prep_ln_bias_vmem(
            x_ref, m_ref, wb_p, ln_s, ln_o, x_ln_s, b_s, m_t_s,
            n=n, c=c, h=h, bt=bt, is_per_col=is_per_col,
            eps32=eps32, fast_var=fast_var, has_mask=has_mask,
            act_dtype=act_dtype, dot_prec=dot_prec, pl=pl,
        )
        b_heads = [b_s[hh] for hh in range(h)]
        m_src = m_t_s if (has_mask and is_per_col) else m_ref

        def _loop(s_idx, _):
            _zx2_fwd_strip(
                s_idx, x_ref, m_src, d_ref, y_ref, None, stat_ref,
                x_ln_s, b_heads, wqkt, wvgt, wot, bgt, bot,
                n=n, h=h, d=d, bt=bt, micro_b=micro_b,
                is_per_col=is_per_col, residual_add=residual_add,
                has_mask=has_mask, has_drop=has_drop, drop_kind=drop_kind,
                need_lse=need_lse, save_p=False, act_dtype=act_dtype, dot_prec=dot_prec, q_scale=q_scale, pl=pl,
                mb_ws=tuple(mb_ws),
            )
            return None

        jax.lax.fori_loop(0, n_strips, _loop, None)

    out_shape = (
        [jax.ShapeDtypeStruct((n, n, c), act_dtype), jax.ShapeDtypeStruct((n, 2 * h, n), jnp.float32)]
        if need_lse
        else jax.ShapeDtypeStruct((n, n, c), act_dtype)
    )
    out_specs = (
        [
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0), pipeline_mode=single_buf),
            pl.BlockSpec((n, 2 * h, n), lambda _: (0, 0, 0), pipeline_mode=single_buf),
        ]
        if need_lse
        else pl.BlockSpec((n, n, c), lambda _: (0, 0, 0), pipeline_mode=single_buf)
    )
    return pl.pallas_call(
        _k_one,
        out_shape=out_shape,
        grid=(1,),
        in_specs=param_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=None)
def _cached_single_bwd_call(
    n: int, c: int, h: int, d: int, bt: int, micro_b: int, bwd_delta_mode: str,
    vmem_limit_bytes: int, act_dtype: jnp.dtype, is_per_col: bool, residual_add: bool,
    eps32: float, fast_var: bool, has_mask: bool, has_drop: bool,
    drop_kind: str, save_p: bool, h_pad: int, interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    hd = h * d
    n_strips = n // bt
    dot_prec = _dot_prec(act_dtype)
    sc = float(d) ** (-0.5)
    q_scale = sc * _LOG2E
    tag_o = "c" if is_per_col else "r"
    tag_p = "p" if save_p else ""
    tag_mb = f"_mb{micro_b}" if micro_b != bt else ""
    tag_dm = f"_{bwd_delta_mode}"
    kname = f"tc2_tpu_tri_res_bwd_act{tag_p}_n{n}_{tag_o}_bt{bt}{tag_mb}{tag_dm}"

    single_buf = pl.Buffered(buffer_count=1)
    in_specs = [
        pl.BlockSpec((n, n, c), lambda *_: (0, 0, 0), pipeline_mode=single_buf),
        pl.BlockSpec((n, n), lambda *_: (0, 0)),
        _drop_spec(pl, drop_kind, n, c),
        pl.BlockSpec((n, n, c), lambda *_: (0, 0, 0), pipeline_mode=single_buf),
        *([pl.BlockSpec((bt, h, n, n), lambda s_idx: (s_idx, 0, 0, 0))] if save_p else []),
        pl.BlockSpec((n, 2 * h, n), lambda *_: (0, 0, 0), pipeline_mode=single_buf),
        pl.BlockSpec((2 * hd, c), lambda *_: (0, 0)),
        pl.BlockSpec((2 * hd, c), lambda *_: (0, 0)),
        pl.BlockSpec((c, hd), lambda *_: (0, 0)),
        pl.BlockSpec((c, h_pad), lambda *_: (0, 0)),
        pl.BlockSpec((8, c), lambda *_: (0, 0)),
    ]

    bwd_mb_scratch = (
        [
            pltpu.VMEM((bt, 2 * hd, n), act_dtype),
            pltpu.VMEM((bt, 2 * hd, n), act_dtype),
            pltpu.VMEM((bt, hd, n), act_dtype),
            pltpu.VMEM((bt, 1, n) if has_mask else (1, 1, 1), act_dtype),
            pltpu.VMEM((bt, 1, 1) if has_mask else (1, 1, 1), act_dtype),
        ]
        if micro_b < bt
        else []
    )

    if save_p:
        def _kb_grid(
            x_ref, m_ref, d_ref, dy_ref, p_ref, stat_ref,
            wqkt_ref, wvgt_ref, wot_ref, wb_ref, vec_ref,
            dx_ref, x_ln_s, db_s, mu_s, rstd_s, m_t_s, *mb_ws,
        ):
            s_idx = pl.program_id(0)
            wqkt, wvgt, wot, wb_p = wqkt_ref[...], wvgt_ref[...], wot_ref[...], wb_ref[...]
            wq_k, wv_k, wo_k, wb_t = wqkt.T, wvgt.T, wot.T, wb_p.T
            vc = vec_ref[...]
            ln_s, ln_o, bgt = vc[0:1], vc[1:2], vc[2:3].T

            @pl.when(s_idx == 0)
            def _do_p1():
                _prep_ln_bias_vmem(
                    x_ref, m_ref, wb_p, ln_s, ln_o, x_ln_s, db_s, m_t_s,
                    n=n, c=c, h=h, bt=bt, is_per_col=is_per_col,
                    eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    act_dtype=act_dtype, dot_prec=dot_prec, pl=pl,
                    mu_s=mu_s, rstd_s=rstd_s, compute_bias=False,
                )
                for hh in range(h):
                    db_s[hh] = jnp.zeros((n, n), dtype=jnp.float32)

            m_src = m_t_s if (has_mask and is_per_col) else m_ref
            ds_sums = _zx2_bwd_strip(
                s_idx, m_src, d_ref, dy_ref, p_ref, stat_ref, dx_ref,
                x_ln_s, None, wqkt, wvgt, wo_k, wq_k, wv_k, bgt,
                n=n, h=h, d=d, bt=bt, micro_b=micro_b, bwd_delta_mode=bwd_delta_mode,
                is_per_col=is_per_col, has_mask=has_mask, has_drop=has_drop, drop_kind=drop_kind,
                save_p=True, act_dtype=act_dtype, dot_prec=dot_prec, sc=sc, q_scale=q_scale, pl=pl,
                mb_ws=tuple(mb_ws),
            )
            for hh in range(h):
                db_s[hh] = db_s[hh] + ds_sums[hh]

            @pl.when(s_idx == n_strips - 1)
            def _do_p3():
                _zx2_bwd_p3_ln(
                    x_ref, dy_ref, dx_ref, db_s, mu_s, rstd_s, wb_t, ln_s,
                    n=n, c=c, h=h, bt=bt, h_pad=h_pad,
                    is_per_col=is_per_col, residual_add=residual_add,
                    eps32=eps32, fast_var=fast_var,
                    act_dtype=act_dtype, dot_prec=dot_prec, pl=pl,
                )

        return pl.pallas_call(
            _kb_grid,
            out_shape=jax.ShapeDtypeStruct((n, n, c), act_dtype),
            grid=(n_strips,),
            in_specs=in_specs,
            out_specs=pl.BlockSpec((n, n, c), lambda *_: (0, 0, 0), pipeline_mode=single_buf),
            scratch_shapes=[
                pltpu.VMEM((n, n, c), act_dtype),
                pltpu.VMEM((h, n, n), jnp.float32),
                pltpu.VMEM((n, n), jnp.float32),
                pltpu.VMEM((n, n), jnp.float32),
                pltpu.VMEM((n, n) if (has_mask and is_per_col) else (1, 1), act_dtype),
                *bwd_mb_scratch,
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            interpret=interpret,
            name=kname,
        )

    def _kb_one(
        x_ref, m_ref, d_ref, dy_ref, stat_ref,
        wqkt_ref, wvgt_ref, wot_ref, wb_ref, vec_ref,
        dx_ref, x_ln_s, b_s, db_s, mu_s, rstd_s, m_t_s, *mb_ws,
    ):
        wqkt, wvgt, wot, wb_p = wqkt_ref[...], wvgt_ref[...], wot_ref[...], wb_ref[...]
        wq_k, wv_k, wo_k, wb_t = wqkt.T, wvgt.T, wot.T, wb_p.T
        vc = vec_ref[...]
        ln_s, ln_o, bgt = vc[0:1], vc[1:2], vc[2:3].T
        _prep_ln_bias_vmem(
            x_ref, m_ref, wb_p, ln_s, ln_o, x_ln_s, b_s, m_t_s,
            n=n, c=c, h=h, bt=bt, is_per_col=is_per_col,
            eps32=eps32, fast_var=fast_var, has_mask=has_mask,
            act_dtype=act_dtype, dot_prec=dot_prec, pl=pl,
            mu_s=mu_s, rstd_s=rstd_s, compute_bias=True,
        )
        b_heads = [b_s[hh] for hh in range(h)]
        m_src = m_t_s if (has_mask and is_per_col) else m_ref

        def _p2(s_idx, db_acc):
            ds_sums = _zx2_bwd_strip(
                s_idx, m_src, d_ref, dy_ref, None, stat_ref, dx_ref,
                x_ln_s, b_heads, wqkt, wvgt, wo_k, wq_k, wv_k, bgt,
                n=n, h=h, d=d, bt=bt, micro_b=micro_b, bwd_delta_mode=bwd_delta_mode,
                is_per_col=is_per_col, has_mask=has_mask, has_drop=has_drop, drop_kind=drop_kind,
                save_p=False, act_dtype=act_dtype, dot_prec=dot_prec, sc=sc, q_scale=q_scale, pl=pl,
                mb_ws=tuple(mb_ws),
            )
            return tuple(db_acc[hh] + ds_sums[hh] for hh in range(h))

        db_zero = tuple(jnp.zeros((n, n), dtype=jnp.float32) for _ in range(h))
        db_tot = jax.lax.fori_loop(0, n_strips, _p2, db_zero)
        for hh in range(h):
            db_s[hh] = db_tot[hh]
        _zx2_bwd_p3_ln(
            x_ref, dy_ref, dx_ref, db_s, mu_s, rstd_s, wb_t, ln_s,
            n=n, c=c, h=h, bt=bt, h_pad=h_pad,
            is_per_col=is_per_col, residual_add=residual_add,
            eps32=eps32, fast_var=fast_var,
            act_dtype=act_dtype, dot_prec=dot_prec, pl=pl,
        )

    return pl.pallas_call(
        _kb_one,
        out_shape=jax.ShapeDtypeStruct((n, n, c), act_dtype),
        grid=(1,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((n, n, c), lambda _: (0, 0, 0), pipeline_mode=single_buf),
        scratch_shapes=[
            pltpu.VMEM((n, n, c), act_dtype),
            pltpu.VMEM((h, n, n), jnp.float32),
            pltpu.VMEM((h, n, n), jnp.float32),
            pltpu.VMEM((n, n), jnp.float32),
            pltpu.VMEM((n, n), jnp.float32),
            pltpu.VMEM((n, n) if (has_mask and is_per_col) else (1, 1), act_dtype),
            *bwd_mb_scratch,
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=kname,
    )


# ---------------------------------------------------------------------------
# Public single-orientation API
# ---------------------------------------------------------------------------


def pallas_triattn_resident_n192(
    x: jax.Array,
    ln_scale: jax.Array,
    ln_offset: jax.Array,
    w_bias: jax.Array,
    w_q: jax.Array,
    w_k: jax.Array,
    w_v: jax.Array,
    w_g: jax.Array,
    b_g: jax.Array,
    w_o: jax.Array,
    b_o: jax.Array,
    *,
    pair_mask: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    orientation: str = "per_row",
    residual_add: bool = True,
    save_p: bool = False,
    eps: float = 1e-5,
    use_fast_variance: bool = False,
    need_lse: bool = True,
    bb_fwd: int | None = None,
    bb_bwd: int | None = None,
    fwd_bt: int | None = None,
    bwd_bt: int | None = None,
    fwd_micro_b: int | None = None,
    bwd_micro_b: int | None = None,
    bwd_delta_mode: str | None = None,
    vmem_bytes: int | None = None,
    interpret: bool | None = None,
) -> jax.Array:
    """Single-launch VMEM-resident fused AF2 ``TriangleAttention`` for ``N <= 192``."""
    if orientation not in _SUPPORTED_ORIENTATIONS:
        raise ValueError(f"Unsupported orientation={orientation!r}; expected 'per_row' or 'per_column'")
    if x.ndim != 3 or int(x.shape[0]) != int(x.shape[1]):
        raise ValueError(f"Resident TriAttn requires square rank-3 input (N, N, C), got shape={tuple(x.shape)}")
    n, c = int(x.shape[0]), int(x.shape[2])
    h, d = int(w_q.shape[1]), int(w_q.shape[2])
    if n > MAX_RESIDENT_TRIATTN_N or n < 8 or n % 8 != 0:
        raise ValueError(f"Resident TriAttn supports 8 <= N <= {MAX_RESIDENT_TRIATTN_N} (mult of 8), got N={n}")
    if c != RESIDENT_TRIATTN_CHANNELS or h != RESIDENT_TRIATTN_HEADS or d != RESIDENT_TRIATTN_HEAD_DIM:
        raise ValueError(f"Resident TriAttn requires C=128, H=4, D=32; got C={c}, H={h}, D={d}")
    if pair_mask is not None and (pair_mask.ndim != 2 or tuple(pair_mask.shape) != (n, n)):
        raise ValueError(f"Resident TriAttn pair_mask must have shape ({n}, {n}), got {tuple(pair_mask.shape)}")
    if drop_scale is not None and not _is_broadcastable_to(tuple(drop_scale.shape), (n, n, c)):
        raise ValueError(f"Resident TriAttn drop_scale shape {tuple(drop_scale.shape)} not broadcastable to ({n}, {n}, {c})")

    use_interp = resolve_interpret_mode(interpret)
    act_dtype = x.dtype
    is_per_col = orientation == "per_column"
    res_add = bool(residual_add)
    eff_lse = bool(need_lse)
    sv_p = bool(save_p) and eff_lse
    eps32 = float(eps)
    fast_var = bool(use_fast_variance)
    extra_drop = _full_drop_bytes(drop_scale, n, c)
    eb = 2 if act_dtype == jnp.bfloat16 else 4

    plan = select_triattn_resident_plan(
        n, c, h, d, save_p=sv_p, need_lse=eff_lse,
        vmem_bytes=vmem_bytes, elem_bytes=eb, extra_drop_bytes=extra_drop,
    )
    vlim = int(plan.vmem_limit_bytes)
    raw_bf = fwd_bt if fwd_bt is not None else bb_fwd
    eff_bf = int(plan.bb_fwd if raw_bf is None else raw_bf)
    if not _valid_bt(eff_bf, n):
        raise ValueError(f"Resident TriAttn bb_fwd={eff_bf} must be a multiple of 8 (>= 8) dividing N={n}")
    eff_fwd_mb = _resolve_micro_b(
        fwd_micro_b, eff_bf, env_var=ENV_FWD_MICRO_B, default_cap=DEFAULT_FWD_MICRO_B
    )
    eff_delta_mode = _resolve_bwd_delta_mode(bwd_delta_mode)
    est_f = _est_single_fwd_vmem_bytes(
        n, c, h, eff_bf, need_lse=eff_lse, save_p=sv_p, extra_drop_bytes=extra_drop, elem_bytes=eb,
        micro_b=eff_fwd_mb, d=d, has_mask=pair_mask is not None,
    )
    if est_f > vlim:
        raise ValueError(
            f"Resident TriAttn N={n} (bb_fwd={eff_bf}, save_p={sv_p}) "
            f"exceeds vmem_limit={vlim / (1024 ** 2):.1f} MiB (est fwd={est_f / (1024 ** 2):.1f} MiB)"
        )
    if eff_lse:
        raw_bb = bwd_bt if bwd_bt is not None else bb_bwd
        eff_bb = int(plan.bb_bwd if raw_bb is None else raw_bb)
        if not _valid_bt(eff_bb, n):
            raise ValueError(f"Resident TriAttn bb_bwd={eff_bb} must be a multiple of 8 (>= 8) dividing N={n}")
        eff_bwd_mb = _resolve_micro_b(
            bwd_micro_b, eff_bb, env_var=ENV_BWD_MICRO_B, default_cap=DEFAULT_BWD_MICRO_B
        )
        est_b = _est_single_bwd_vmem_bytes(
            n, c, h, eff_bb, save_p=sv_p, extra_drop_bytes=extra_drop, elem_bytes=eb,
            micro_b=eff_bwd_mb, d=d, has_mask=pair_mask is not None,
        )
        if est_b > vlim:
            raise ValueError(
                f"Resident TriAttn N={n} (bb_fwd={eff_bf}, bb_bwd={eff_bb}, save_p={sv_p}) "
                f"exceeds vmem_limit={vlim / (1024 ** 2):.1f} MiB "
                f"(est fwd={est_f / (1024 ** 2):.1f} MiB, bwd={est_b / (1024 ** 2):.1f} MiB)"
            )

    mask_arg, has_mask, mask_is_bool = _canonicalize_mask(pair_mask, n, act_dtype)
    drop_arg, drop_kind = _canonicalize_drop_scale(drop_scale, n, c)
    has_drop = drop_kind != "none"
    h_pad = max(_DEFAULT_BIAS_HPAD, _align_up(h, 8))

    if not need_lse:
        fwd_nolse = _cached_single_fwd_call(
            n, c, h, d, eff_bf, eff_fwd_mb, vlim, act_dtype, is_per_col, res_add,
            eps32, fast_var, has_mask, has_drop, drop_kind, False, False, h_pad, use_interp,
        )
        packed = _pack_triattn_params(
            ln_scale, ln_offset, w_bias, w_q, w_k, w_v, w_g, b_g, w_o, b_o, act_dtype
        )
        return checkpoint_name(fwd_nolse(x, mask_arg, drop_arg, *packed), "tpu_triattn_out")

    fwd_nolse = _cached_single_fwd_call(
        n, c, h, d, eff_bf, eff_fwd_mb, vlim, act_dtype, is_per_col, res_add,
        eps32, fast_var, has_mask, has_drop, drop_kind, False, False, h_pad, use_interp,
    )
    fwd_lse = _cached_single_fwd_call(
        n, c, h, d, eff_bf, eff_fwd_mb, vlim, act_dtype, is_per_col, res_add,
        eps32, fast_var, has_mask, has_drop, drop_kind, True, sv_p, h_pad, use_interp,
    )
    bwd_call = _cached_single_bwd_call(
        n, c, h, d, eff_bb, eff_bwd_mb, eff_delta_mode, vlim, act_dtype, is_per_col, res_add,
        eps32, fast_var, has_mask, has_drop, drop_kind, sv_p, h_pad, use_interp,
    )

    @functools.partial(jax.custom_vjp, nondiff_argnums=())
    def _op(xx, lns, lno, wb, wq, wk, wv, wg, bg, wo, bo, mk, dr):
        packed = _pack_triattn_params(lns, lno, wb, wq, wk, wv, wg, bg, wo, bo, act_dtype)
        return fwd_nolse(xx, mk, dr, *packed)

    def _fwd(xx_p, lns_p, lno_p, wb_p, wq_p, wk_p, wv_p, wg_p, bg_p, wo_p, bo_p, mk_p, dr_p):
        xx = xx_p.value
        mk = mk_p.value
        dr = dr_p.value
        raw_p_primals = (lns_p, lno_p, wb_p, wq_p, wk_p, wv_p, wg_p, bg_p, wo_p, bo_p)
        raw_p = tuple(p.value for p in raw_p_primals)
        param_perturbed = tuple(bool(p.perturbed) for p in raw_p_primals)
        res_raw_p = raw_p if any(param_perturbed) else None
        dx_flag = () if bool(xx_p.perturbed) else None
        packed = _pack_triattn_params(*raw_p, act_dtype)
        out = fwd_lse(xx, mk, dr, *packed)
        if sv_p:
            y, p_all, stat = out
            y_s = checkpoint_name(y, "tpu_triattn_out")
            p_s = checkpoint_name(p_all, "tpu_triattn_stat")
            st_s = checkpoint_name(stat, "tpu_triattn_stat")
            return y_s, (xx, p_s, st_s, mk, dr, packed, res_raw_p, dx_flag)
        y, stat = out
        y_s = checkpoint_name(y, "tpu_triattn_out")
        st_s = checkpoint_name(stat, "tpu_triattn_stat")
        return y_s, (xx, None, st_s, mk, dr, packed, res_raw_p, dx_flag)

    def _bwd(res, dy):
        xx, p_saved, st_s, mk, dr, packed, res_raw_p, dx_flag = res
        sz = jax.custom_derivatives.SymbolicZero
        dmask = sz(mk.aval.to_tangent_aval()) if mask_is_bool else None
        zero_p = (None,) * 10
        if isinstance(dy, sz):
            return (sz(xx.aval.to_tangent_aval()), *zero_p, dmask, None)
        dy_a = dy.astype(act_dtype)
        if dx_flag is not None:
            if sv_p:
                dx = bwd_call(xx, mk, dr, dy_a, p_saved, st_s, *packed)
            else:
                dx = bwd_call(xx, mk, dr, dy_a, st_s, *packed)
        else:
            dx = None

        if res_raw_p is not None:
            _, vjp_p = jax.vjp(
                lambda lns_, lno_, wb_, wq_, wk_, wv_, wg_, bg_, wo_, bo_: _triattn_single_fwd_jax(
                    xx, lns_, lno_, wb_, wq_, wk_, wv_, wg_, bg_, wo_, bo_,
                    mk if has_mask else None,
                    _unpack_full_drop(dr, drop_kind) if has_drop else None,
                    orientation=orientation, residual_add=res_add,
                    eps32=eps32, fast_var=fast_var,
                    has_mask=has_mask, has_drop=has_drop,
                ),
                *res_raw_p,
            )
            d_params = vjp_p(dy_a)
        else:
            # Frozen weights: skip tracing pure-JAX param-grad VJP branch completely.
            d_params = zero_p
        return (dx, *d_params, dmask, None)

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    return _op(
        x, ln_scale, ln_offset, w_bias, w_q, w_k, w_v, w_g, b_g, w_o, b_o,
        mask_arg, drop_arg,
    )


def _extract_ta_haiku_params(ta_module, c_in: int, dtype):
    import haiku as hk
    from ariax_formers.tpu._af2_compat import glorot_uniform

    cfg = ta_module.config
    gc = ta_module.global_config
    num_head = int(cfg.num_head)
    kd = int(cfg.get("key_dim", c_in)) // num_head
    vd = int(cfg.get("value_dim", c_in)) // num_head
    with hk.experimental.name_scope(hk.experimental.force_name(ta_module.module_name)):
        with hk.experimental.name_scope("query_norm"):
            ln_scale = hk.get_parameter("scale", (c_in,), jnp.float32, init=hk.initializers.Constant(1.0))
            ln_offset = hk.get_parameter("offset", (c_in,), jnp.float32, init=hk.initializers.Constant(0.0))
        init_factor = 1.0 / float(c_in) ** 0.5
        w_bias = hk.get_parameter(
            "feat_2d_weights", (c_in, num_head), dtype, init=hk.initializers.RandomNormal(stddev=init_factor)
        )
        with hk.experimental.name_scope("attention"):
            w_q = hk.get_parameter("query_w", (c_in, num_head, kd), dtype, init=glorot_uniform())
            w_k = hk.get_parameter("key_w", (c_in, num_head, kd), dtype, init=glorot_uniform())
            w_v = hk.get_parameter("value_w", (c_in, num_head, vd), dtype, init=glorot_uniform())
            w_g = hk.get_parameter("gating_w", (c_in, num_head, vd), dtype, init=hk.initializers.Constant(0.0))
            b_g = hk.get_parameter("gating_b", (num_head, vd), dtype, init=hk.initializers.Constant(1.0))
            o_init = hk.initializers.Constant(0.0) if gc.zero_init else glorot_uniform()
            w_o = hk.get_parameter("output_w", (num_head, vd, c_in), dtype, init=o_init)
            b_o = hk.get_parameter("output_b", (c_in,), dtype, init=hk.initializers.Constant(0.0))
    return (ln_scale, ln_offset, w_bias, w_q, w_k, w_v, w_g, b_g, w_o, b_o)


def tpu_triattn_resident_forward(
    ta_module,
    pair_act: jax.Array,
    pair_mask: jax.Array | None,
    *,
    drop_scale: jax.Array | None = None,
    residual_add: bool = True,
    save_p: bool = False,
    need_lse: bool = True,
    use_fast_variance: bool = False,
    bb_fwd: int | None = None,
    bb_bwd: int | None = None,
    fwd_bt: int | None = None,
    bwd_bt: int | None = None,
    fwd_micro_b: int | None = None,
    bwd_micro_b: int | None = None,
    bwd_delta_mode: str | None = None,
    interpret: bool | None = None,
):
    """Haiku-compatible wrapper for single-orientation resident ``TriangleAttention``."""
    cfg = ta_module.config
    orientation = str(cfg.orientation)
    num_head = int(cfg.num_head)
    c_in = int(pair_act.shape[-1])
    kd = int(cfg.get("key_dim", c_in)) // num_head
    vd = int(cfg.get("value_dim", c_in)) // num_head
    if kd != vd or not cfg.gating:
        return None
    if not can_use_tpu_triattn_resident(
        pair_act, orientation=orientation, h=num_head, d=kd,
        pair_mask=pair_mask, drop_scale=drop_scale, save_p=save_p,
        need_lse=need_lse, bb_fwd=bb_fwd, bb_bwd=bb_bwd,
        fwd_bt=fwd_bt, bwd_bt=bwd_bt,
        fwd_micro_b=fwd_micro_b, bwd_micro_b=bwd_micro_b,
        bwd_delta_mode=bwd_delta_mode, interpret=interpret,
    ):
        return None
    params = _extract_ta_haiku_params(ta_module, c_in, pair_act.dtype)
    return pallas_triattn_resident_n192(
        pair_act, *params,
        pair_mask=pair_mask, drop_scale=drop_scale,
        orientation=orientation, residual_add=residual_add,
        save_p=save_p, need_lse=need_lse,
        use_fast_variance=use_fast_variance,
        bb_fwd=bb_fwd, bb_bwd=bb_bwd,
        fwd_bt=fwd_bt, bwd_bt=bwd_bt,
        fwd_micro_b=fwd_micro_b, bwd_micro_b=bwd_micro_b,
        bwd_delta_mode=bwd_delta_mode, interpret=interpret,
    )


def clear_triattn_resident_caches() -> None:
    """Clear compiled resident TriAttn Pallas call caches."""
    _cached_single_fwd_call.cache_clear()
    _cached_single_bwd_call.cache_clear()
