# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Layout-native fused Pallas Mosaic TPU TriangleMultiplication kernels.

Provides two complementary 16-bit BF16xBF16->FP32 (and FP32-exact for FP32 inputs)
Mosaic TPU implementations of AlphaFold 2 ``TriangleMultiplication`` supporting
outgoing (``'ikc,jkc->ijc'``) and incoming (``'kjc,kic->ijc'`` and
``'kic,kjc->ijc'``) equations, optional ``pair_mask[N, N]``, optional
pre-generated ``drop_scale`` broadcastable to ``[N, N, C]``, and optional
``residual_add``:

1. ``pallas_trimul_3stage`` (all ``N``, especially ``N >= 256``):
   - Stage 1 (Mosaic): ``pair[N, N, 128] -> a[128, N, N], b[128, N, N]``.
     Fuses FP32 ``LN_in``, split-256 ``PG4`` projections/gates (hitting 100% of
     ``v6e`` 256-col MXU width at half the peak VMEM of ``[bi*N, 512]``), mask,
     and BF16 XLU transpose ``(bi, N, 128) -> (128, bi, N)``. Never writes
     ``x_ln`` to HBM.
   - Stage 2 (XLA ``lax.dot_general``): native ``[128, N, N]`` contraction
     emitting ``z[128, N, N]`` with zero transposes.
   - Stage 3 (Mosaic): ``z[128, N, N], x[N, N, 128], drop_scale -> y[N, N, 128]``.
     Fuses BF16 XLU transpose ``(128, bi, N) -> (bi, N, 128)``, FP32
     ``CenterLN``, ``OutProj``, recomputed ``LN_in + Gate``, ``drop_scale``,
     and optional ``residual_add``.
   - Exact ``jax.custom_vjp`` backward with FP32 VMEM-accumulated parameter
     gradients, ``dimension_semantics=("arbitrary",)`` on 1-core chips
     (``v5e``/``v6e``) and Megacore ``grid=(2, nb // 2)`` with
     ``dimension_semantics=("parallel", "arbitrary")`` on 2-core ``v5p``.

2. ``pallas_trimul_monolithic`` (``N <= 192``, optimal at ``N = 192``):
   - Single-launch VMEM-resident kernel keeping ``pair[N, N, 128]`` in VMEM,
     running ``LN_in -> PG4 -> [C, N, N] contraction -> CenterLN -> OutProj ->
     Gate -> drop_scale -> residual_add`` without writing ``a, b, z`` to HBM
     (``2x pair_bytes`` total forward HBM vs ``~33x`` stock).
   - Exact ``custom_vjp`` backward with two VMEM tiers:
     * ``full_abz`` (zero redundant recompute, full FP32 ``d_xln``, ``~60 MiB``
       at ``N=192`` on ``v5e/v6e``).
     * ``streaming_c16`` (``c_blk=16`` channel-blocked streaming for tighter
       VMEM budgets: ``~42 MiB`` at ``N=192`` on ``v5p``, ``~74 MiB`` at
       ``N=256`` on ``v5e/v6e``).
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import os
import threading
import warnings

import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np

from ariax_formers.tpu import _env as _tpu_env, _tpu
from ariax_formers.tpu._pallas_tpu import (
    _cos_sim_np,
    _device_identity,
    _in_non_eval_trace,
    _is_tpu,
    _pkg_version,
    _round_pair_delta,
    _top_level_eval_ctx,
)
from ariax_formers.tpu._pallas_tpu_ops import _has_pltpu, resolve_interpret_mode

TRIMUL_MOSAIC_CHANNELS: int = 128
TRIMUL_MOSAIC_ALLOWED_CHANNELS: frozenset[int] = frozenset({64, 128, 256})
MAX_MONOLITHIC_N: int = 192
DEFAULT_MONO_C_BLK: int = 16
TRIMUL_S2_VMEM_PAD_ENV: str = "AFM_TPU_TRIMUL_S2_VMEM_PAD"
TRIMUL_S2_MXU256_ENV: str = "AFM_TPU_TRIMUL_S2_MXU256"
TRIMUL_REUSE_LN_STATS_ENV: str = "AFM_TPU_TRIMUL_REUSE_LN_STATS"
TRIMUL_S2_VMEM_PAD_MAX_RATIO: float = 1.06
_FALSE_ENV_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TRUE_ENV_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})

_SUPPORTED_EQUATIONS = frozenset({"ikc,jkc->ijc", "kjc,kic->ijc", "kic,kjc->ijc"})
_DEFAULT_VMEM_BYTES = 128 * 1024 * 1024
_VMEM_LIMIT_FRAC = 0.8125  # 104 MiB on 128 MiB v6e, 52 MiB on 64 MiB/core v5p
_V5P_VMEM_LIMIT_BYTES = 52 * 1024 * 1024
_V5E_VMEM_LIMIT_BYTES = 95 * 1024 * 1024
_V6E_VMEM_LIMIT_BYTES = 104 * 1024 * 1024
_V6E_MXU256_VMEM_BUDGET_BYTES = 96 * 1024 * 1024
_V6E_MXU256_MIN_N = 512
DEFAULT_S2_MOSAIC_BC: int = 4
_BI_CANDIDATES = (64, 32, 16, 8)

_SELFTEST_LOCK = threading.Lock()
_SELFTEST_CACHE: dict[tuple, bool] = {}

_TRIMUL_STATS_LOCK = threading.Lock()
_TRIMUL_MOSAIC_STATS: dict[str, int] = {
    "stage13_mosaic_calls": 0,
    "stage13_mosaic_c256_calls": 0,
    "stage2_mosaic_calls": 0,
    "stage2_xla_calls": 0,
    "bwd_act_mosaic_calls": 0,
    "bwd_xla_route_calls": 0,
}


def _bump_trimul_mosaic_stat(key: str, count: int = 1) -> None:
    with _TRIMUL_STATS_LOCK:
        _TRIMUL_MOSAIC_STATS[key] = _TRIMUL_MOSAIC_STATS.get(key, 0) + int(count)


def get_trimul_mosaic_stats() -> dict[str, int]:
    """Return a snapshot of ``pallas_trimul_3stage`` Python trace/dispatch counters.

    Counters increment during Python tracing/dispatch (not post-compile XLA runtime
    invocations) so tests and diagnostics can verify which kernel path was traced:
    - ``stage13_mosaic_calls``: ``_run_fwd`` dispatches using Stage 1/3 Mosaic kernels.
    - ``stage13_mosaic_c256_calls``: subset of ``stage13_mosaic_calls`` with ``C == 256``.
    - ``stage2_mosaic_calls``: ``_run_fwd`` dispatches using Stage 2 Mosaic forward.
    - ``stage2_xla_calls``: ``_run_fwd`` dispatches using Stage 2 XLA ``lax.dot_general``.
    - ``bwd_act_mosaic_calls``: ``_bwd`` dispatches using frozen-weight activation-only
      Mosaic ``s3_bwd``/``s1_bwd`` (when ``need_dx`` and no param/mask grads).
    - ``bwd_xla_route_calls``: ``_fwd`` dispatches routed to single-pass XLA full-param VJP.
    """
    with _TRIMUL_STATS_LOCK:
        return dict(_TRIMUL_MOSAIC_STATS)


def reset_trimul_mosaic_stats() -> None:
    """Zero all ``pallas_trimul_3stage`` Python trace/dispatch counters."""
    with _TRIMUL_STATS_LOCK:
        for k in _TRIMUL_MOSAIC_STATS:
            _TRIMUL_MOSAIC_STATS[k] = 0

_is_tpu_backend = _is_tpu


@dataclasses.dataclass(frozen=True)
class TriMulMosaicPlan:
    """Chip-aware tiling and VMEM execution plan for Mosaic TPU TriMul."""

    chip: str
    vmem_bytes: int
    vmem_limit_bytes: int
    num_cores: int
    mxu_size: int
    n: int
    c: int
    bi_fwd: int
    bi_bwd: int
    cores_fwd: int
    cores_bwd: int
    mono_mode: str  # "full_abz" | "streaming_c16" | "none"
    mono_bi: int
    mono_c_blk: int
    mxu_tile_m: int = 128
    mxu_tile_n: int = 128
    mxu_tile_k: int = 128
    use_mxu256: bool = False


def _get_tpu_hw_info() -> tuple[int, int, int, str]:
    """Return ``(vmem_capacity_bytes, num_cores, mxu_column_size, chip_label)``."""
    if not _is_tpu_backend():
        return _DEFAULT_VMEM_BYTES, 1, 128, "non_tpu"
    return _tpu.query_tpu_hw_info(jax_mod=jax)


def _normalize_equation(equation: str) -> str:
    eq = str(equation).replace(" ", "")
    if eq not in _SUPPORTED_EQUATIONS:
        raise ValueError(f"Unsupported TriMul equation: {equation!r}")
    return eq


def _padded_tile_n(n: int) -> int:
    return ((int(n) + 127) // 128) * 128


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = _tpu_env.get_tpu_env(name, "").strip().lower()
    if raw in _TRUE_ENV_VALUES:
        return True
    if raw in _FALSE_ENV_VALUES:
        return False
    return default


def _trimul_s2_vmem_pad_enabled() -> bool:
    return _parse_bool_env(TRIMUL_S2_VMEM_PAD_ENV, default=False)


def _trimul_s2_mxu256_enabled() -> bool:
    return _parse_bool_env(TRIMUL_S2_MXU256_ENV, default=False)


def _trimul_reuse_ln_stats_enabled() -> bool:
    return _parse_bool_env(TRIMUL_REUSE_LN_STATS_ENV, default=False)


def _est_s2_tiled_vmem_bytes(
    bc: int, bm: int, bn: int, bk: int, elem_bytes: int = 2
) -> int:
    # Double-buffered (a, b, z) tiles + FP32 accumulator scratch + 2 MiB compiler slack.
    bc_i, bm_i, bn_i, bk_i, eb = max(1, int(bc)), int(bm), int(bn), int(bk), int(elem_bytes)
    in_bytes = 2 * bc_i * (bm_i * bk_i + bk_i * bn_i) * eb
    out_bytes = 2 * bc_i * bm_i * bn_i * eb
    acc_bytes = bc_i * bm_i * bn_i * 4
    return in_bytes + out_bytes + acc_bytes + 2 * 1024 * 1024


def select_mxu_tile_config(
    n: int,
    c: int = TRIMUL_MOSAIC_CHANNELS,
    *,
    chip_version: str | None = None,
    mxu_column_size: int | None = None,
    vmem_bytes: int | None = None,
    elem_bytes: int = 2,
    s2_bc: int = DEFAULT_S2_MOSAIC_BC,
) -> dict[str, int | str | bool]:
    """Select chip-aware MXU ``(bm, bn, bk)`` tiling with strict VMEM safety.

    On Cloud TPU ``v6e`` (native ``256x256`` MXU, ``128 MiB`` VMEM) for ``L >= 512``,
    prefers ``256``-aligned ``(bm, bn, bk)`` tiles whenever they evenly divide ``L``
    and pass the strict ``<= 96 MiB`` static VMEM budget check. Preserves ``128``-tile
    fallback strictly on ``v5e``/``v5p``, odd ``L``, or tight VMEM budgets.
    """
    if chip_version is None and mxu_column_size is None and vmem_bytes is None:
        hw_vmem, hw_cores, hw_mxu, hw_chip = _get_tpu_hw_info()
    else:
        hw_vmem, hw_cores, hw_mxu, hw_chip = _DEFAULT_VMEM_BYTES, 1, 128, "other"
    eff_chip = _normalize_s2_chip(hw_chip if chip_version is None else chip_version)
    eff_mxu = int(hw_mxu if mxu_column_size is None else mxu_column_size)
    if eff_chip == "v6e" and mxu_column_size is None:
        eff_mxu = max(eff_mxu, 256)
    is_v6e = eff_chip == "v6e" or eff_mxu >= 256
    eff_vmem = int(hw_vmem if vmem_bytes is None else vmem_bytes)
    n_i, c_i, eb = int(n), int(c), int(elem_bytes)
    bc_i = max(1, int(s2_bc))

    if is_v6e:
        vmem_budget = min(int(eff_vmem * _VMEM_LIMIT_FRAC), _V6E_MXU256_VMEM_BUDGET_BYTES)
    elif eff_chip == "v5p" or (eff_chip == "other" and hw_cores > 1 and eff_vmem <= 64 * 1024 * 1024):
        vmem_budget = min(int(eff_vmem * _VMEM_LIMIT_FRAC), _V5P_VMEM_LIMIT_BYTES)
    else:
        vmem_budget = min(int(eff_vmem * _VMEM_LIMIT_FRAC), _V5E_VMEM_LIMIT_BYTES)

    if is_v6e and n_i >= _V6E_MXU256_MIN_N and c_i > 0:
        for bm, bn, bk in ((256, 256, 256), (256, 256, 128), (128, 256, 128)):
            if n_i % bm != 0 or n_i % bn != 0 or n_i % bk != 0:
                continue
            est = _est_s2_tiled_vmem_bytes(bc_i, bm, bn, bk, elem_bytes=eb)
            if est <= vmem_budget and est <= _V6E_MXU256_VMEM_BUDGET_BYTES:
                return {
                    "chip": "v6e" if eff_chip == "v6e" else eff_chip,
                    "mxu_size": max(256, eff_mxu),
                    "mxu_align": 256,
                    "bm": bm,
                    "bn": bn,
                    "bk": bk,
                    "use_mxu256": True,
                    "est_tile_bytes": est,
                    "vmem_budget_bytes": vmem_budget,
                }

    est_128 = _est_s2_tiled_vmem_bytes(bc_i, 128, 128, 128, elem_bytes=eb)
    return {
        "chip": eff_chip,
        "mxu_size": eff_mxu,
        "mxu_align": 128,
        "bm": 128,
        "bn": 128,
        "bk": 128,
        "use_mxu256": False,
        "est_tile_bytes": est_128,
        "vmem_budget_bytes": vmem_budget,
    }


def _select_trimul_s2_pad_n(
    n: int,
    *,
    enabled: bool | None = None,
    max_ratio: float = TRIMUL_S2_VMEM_PAD_MAX_RATIO,
    chip_version: str | None = None,
    mxu_column_size: int | None = None,
) -> int:
    """Return zero-copy in-VMEM padded ``N_pad`` for Stage 2 when beneficial.

    On ``v6e+`` at ``N >= 512``, prefers ``256``-aligned padding when
    ``ceil_256(N) / N <= max_ratio`` (e.g. ``736->768``, ``992->1024``) before
    falling back to ``128``-aligned padding (``608->640``, ``864->896``).
    """
    n_i = int(n)
    if enabled is None:
        enabled = _trimul_s2_vmem_pad_enabled()
    if not enabled or n_i <= 0:
        return n_i
    sku = _normalize_s2_chip(chip_version) if chip_version is not None else "other"
    is_v6e = sku == "v6e" or (mxu_column_size is not None and int(mxu_column_size) >= 256)
    if is_v6e and n_i >= _V6E_MXU256_MIN_N and n_i % 256 != 0:
        n_pad256 = ((n_i + 255) // 256) * 256
        if n_pad256 / float(n_i) <= float(max_ratio):
            return n_pad256
    if n_i % 128 == 0:
        return n_i
    n_pad = _padded_tile_n(n_i)
    if n_pad / float(n_i) <= float(max_ratio):
        return n_pad
    return n_i


def _ln_stats_tile_bytes(bi: int, n: int, reuse_ln_stats: bool) -> int:
    # Double-buffered compact FP32 [2, bi, n] (mean, signed-rstd) tile.
    return (2 * 2 * int(bi) * int(n) * 4) if reuse_ln_stats else 0


def _c_pad_mxu(c: int) -> int:
    """Round channel width up to TPU ``T(8, 128)`` MXU/lane alignment."""
    return ((int(c) + 127) // 128) * 128


def _pad_last_axis(x: jax.Array, target: int) -> jax.Array:
    cur = int(x.shape[-1])
    if cur >= target:
        return x
    return jnp.concatenate([x, jnp.zeros(x.shape[:-1] + (target - cur,), dtype=x.dtype)], axis=-1)


def _pad_axis0(x: jax.Array, target: int) -> jax.Array:
    cur = int(x.shape[0])
    if cur >= target:
        return x
    return jnp.concatenate([x, jnp.zeros((target - cur,) + x.shape[1:], dtype=x.dtype)], axis=0)


def _pad_mat_mxu(w: jax.Array, rows_pad: int, cols_pad: int) -> jax.Array:
    out = w
    if int(out.shape[0]) < rows_pad:
        out = jnp.concatenate(
            [out, jnp.zeros((rows_pad - int(out.shape[0]), int(out.shape[1])), dtype=out.dtype)],
            axis=0,
        )
    if int(out.shape[1]) < cols_pad:
        out = jnp.concatenate(
            [out, jnp.zeros((int(out.shape[0]), cols_pad - int(out.shape[1])), dtype=out.dtype)],
            axis=1,
        )
    return out


def _est_stage1_fwd_vmem_bytes(
    bi: int, n: int, c: int, elem_bytes: int = 2,
    *, s2_n: int | None = None, reuse_ln_stats: bool = False,
) -> int:
    # Double-buffered x, a, b (6 * T * elem) + x_ln + pg_half + transpose/spill slack.
    # Pad c to TPU T(8, 128) lane width so C=64 never underestimates VMEM.
    eff_n = max(int(n), int(n if s2_n is None else s2_n))
    tile = int(bi) * eff_n * _c_pad_mxu(c)
    return (
        tile * (12 * elem_bytes + 4 * 4)
        + _ln_stats_tile_bytes(bi, n, reuse_ln_stats)
        + 1 * 1024 * 1024
    )


def _est_stage3_fwd_vmem_bytes(
    bi: int, n: int, c: int, elem_bytes: int = 2,
    *, s2_n: int | None = None, reuse_ln_stats: bool = False,
) -> int:
    # Double-buffered z, x, y (+ optional drop_scale) + FP32 LN/proj/gate working buffers.
    eff_n = max(int(n), int(n if s2_n is None else s2_n))
    tile = int(bi) * eff_n * _c_pad_mxu(c)
    return (
        tile * (16 * elem_bytes + 4 * 4)
        + _ln_stats_tile_bytes(bi, n, reuse_ln_stats)
        + 1 * 1024 * 1024
    )


def _est_stage1_bwd_vmem_bytes(
    bi: int, n: int, c: int, elem_bytes: int = 2,
    *, sub_bi: int | None = None, s2_n: int | None = None, reuse_ln_stats: bool = False,
) -> int:
    # Activation-only bwd with sub_bi inner loop (default 8-row TPU tile):
    # double-buffered I/O (x, da, db, dx_p1, dx) scales with bi; FP32 temps scale with sub_bi.
    eff_n = max(int(n), int(n if s2_n is None else s2_n))
    eff_sub = _resolve_bwd_sub_bi(int(bi), sub_bi)
    c_mem = _c_pad_mxu(c)
    io_bytes = int(bi) * eff_n * c_mem * (10 * elem_bytes)
    work_bytes = eff_sub * eff_n * c_mem * (4 * elem_bytes + 8 * 4)
    return io_bytes + work_bytes + _ln_stats_tile_bytes(bi, n, reuse_ln_stats) + 4 * 1024 * 1024


def _est_stage3_bwd_vmem_bytes(
    bi: int, n: int, c: int, elem_bytes: int = 2,
    *, sub_bi: int | None = None, s2_n: int | None = None, reuse_ln_stats: bool = False,
) -> int:
    # Activation-only bwd with split live ranges and sub_bi=8 inner loop:
    # double-buffered I/O (dy, z, x, dz, dx_p1) scales with bi; FP32 temps scale with sub_bi.
    # Live-verified on v6e-1: N=480,bi=32 and N=640,bi=32 fit cleanly under 104 MiB with sub_bi=8.
    eff_n = max(int(n), int(n if s2_n is None else s2_n))
    eff_sub = _resolve_bwd_sub_bi(int(bi), sub_bi)
    c_mem = _c_pad_mxu(c)
    io_bytes = int(bi) * eff_n * c_mem * (10 * elem_bytes)
    work_bytes = eff_sub * eff_n * c_mem * (4 * elem_bytes + 8 * 4)
    return io_bytes + work_bytes + _ln_stats_tile_bytes(bi, n, reuse_ln_stats) + 4 * 1024 * 1024


def _est_mono_fwd_vmem_bytes(
    n: int, c: int, bi: int, elem_bytes: int = 2,
    *, has_pre_delta: bool = False, extra_drop_bytes: int = 0,
) -> int:
    # Account for (8, 128) TPU padding of a_s/b_s [C, N, N] (e.g. N=192 -> 256 minor dim = 12 MiB).
    # Fused input PairBoundary adds pd_ref + xmid_ref (2 extra pair tensors).
    pair = int(n) * int(n) * int(c) * elem_bytes
    pair_cf = int(c) * int(n) * _padded_tile_n(n) * elem_bytes
    strip = int(bi) * int(n) * int(c) * (4 * elem_bytes + 8 * 4)
    n_pairs = 4 if has_pre_delta else 2
    return n_pairs * pair + 2 * pair_cf + strip + int(extra_drop_bytes) + 2 * 1024 * 1024


def _est_mono_bwd_full_vmem_bytes(
    n: int, c: int, bi: int, elem_bytes: int = 2,
    *, extra_drop_bytes: int = 0,
) -> int:
    pair = int(n) * int(n) * int(c) * elem_bytes
    pair_cf = int(c) * int(n) * _padded_tile_n(n) * elem_bytes
    # Activation-only removes dw_*/dvec/dmask outputs and live ranges.
    strip = int(bi) * int(n) * int(c) * (6 * elem_bytes + 8 * 4)
    return 3 * pair + 3 * pair_cf + strip + int(extra_drop_bytes) + 2 * 1024 * 1024


def _canonical_full_drop_bytes(drop: jax.Array | None, n: int, c: int) -> int:
    """Exact VMEM footprint of canonicalized full ``(N, N, C)`` drop masks (0 for broadcasts)."""
    if drop is None:
        return 0
    arr_dtype = jnp.float32 if drop.dtype == jnp.bool_ else drop.dtype
    eb = int(jnp.dtype(arr_dtype).itemsize)
    shape = tuple(int(d) for d in drop.shape)
    if len(shape) < 3:
        shape = (1,) * (3 - len(shape)) + shape
    if shape[0] == n and shape[1] == n:
        return n * n * c * eb
    return 0


def _est_mono_bwd_streaming_vmem_bytes(n: int, c: int, bi: int, c_blk: int, elem_bytes: int = 2) -> int:
    pair = int(n) * int(n) * int(c) * elem_bytes
    cslice = int(c_blk) * int(n) * _padded_tile_n(n) * elem_bytes
    aux_f32 = 4 * int(n) * int(n) * 4
    strip = int(bi) * int(n) * int(c) * (2 * elem_bytes + 2 * 4)
    return 4 * pair + 5 * cslice + aux_f32 + strip + 2 * 1024 * 1024


def _pick_bi(
    n: int,
    c: int,
    *,
    vmem_limit_bytes: int,
    num_cores: int,
    est_fn,
) -> int:
    """Pick largest exact-divisor ``bi`` fitting VMEM and preferring XLU & Megacore alignment."""
    n_i = int(n)
    cands = [b for b in _BI_CANDIDATES if b <= n_i and n_i % b == 0]
    if not cands:
        for b in range(min(64, n_i), 7, -8):
            if n_i % b == 0:
                cands.append(b)
    if not cands:
        return 0

    def _valid(bi: int, *, require_even_cores: bool, require_xlu: bool) -> bool:
        if est_fn(bi, n_i, c) > vmem_limit_bytes:
            return False
        if require_xlu and (bi * n_i) % 128 != 0:
            return False
        if require_even_cores and num_cores > 1:
            nb = n_i // bi
            if nb < num_cores or nb % num_cores != 0:
                return False
        return True

    for req_even in (True, False):
        for req_xlu in (True, False):
            for bi in cands:
                if _valid(bi, require_even_cores=req_even, require_xlu=req_xlu):
                    return bi
    return 0


def _pick_mono_bi(n: int) -> int:
    for bi in (32, 16, 8):
        if bi <= n and n % bi == 0:
            return bi
    return 0


def _trimul_bwd_bi_cap(n: int, num_cores: int) -> int:
    """Chip-aware backward ``bi`` ceiling (keeps v5p 2-core <= 16 and N >= 768 <= 8)."""
    if int(n) >= 768:
        return 8
    return 16 if int(num_cores) > 1 else 32


def _stage3_full_drop_tile_bytes(
    drop_scale: jax.Array | None, n: int, c: int, bi: int
) -> int:
    """Double-buffered tile bytes for a full ``(N, N, C)`` drop mask in Stage 3."""
    if drop_scale is None:
        return 0
    _, d_kind = _canonicalize_drop_scale(drop_scale, n, c)
    if d_kind != "full":
        return 0
    d_dt = jnp.float32 if drop_scale.dtype == jnp.bool_ else drop_scale.dtype
    return 2 * int(bi) * int(n) * int(c) * int(jnp.dtype(d_dt).itemsize)


def _trimul_3stage_vmem_bytes(
    n: int,
    c: int,
    bi_fwd: int,
    bi_bwd: int,
    sub_bi_bwd: int,
    elem_bytes: int,
    drop_scale: jax.Array | None = None,
    *,
    s2_n: int | None = None,
    reuse_ln_stats: bool = False,
) -> tuple[int, int]:
    drop_fwd_tile = _stage3_full_drop_tile_bytes(drop_scale, n, c, bi_fwd)
    drop_bwd_tile = _stage3_full_drop_tile_bytes(drop_scale, n, c, bi_bwd)
    est_fwd = max(
        _est_stage1_fwd_vmem_bytes(bi_fwd, n, c, elem_bytes, s2_n=s2_n, reuse_ln_stats=reuse_ln_stats),
        _est_stage3_fwd_vmem_bytes(bi_fwd, n, c, elem_bytes, s2_n=s2_n, reuse_ln_stats=reuse_ln_stats) + drop_fwd_tile,
    )
    est_bwd = max(
        _est_stage1_bwd_vmem_bytes(bi_bwd, n, c, elem_bytes, sub_bi=sub_bi_bwd, s2_n=s2_n, reuse_ln_stats=reuse_ln_stats),
        _est_stage3_bwd_vmem_bytes(bi_bwd, n, c, elem_bytes, sub_bi=sub_bi_bwd, s2_n=s2_n, reuse_ln_stats=reuse_ln_stats) + drop_bwd_tile,
    )
    return est_fwd, est_bwd


def _trimul_vmem_limit_bytes(vmem_bytes: int, chip: str, num_cores: int) -> int:
    """Return consistent SKU-aware VMEM limit (52 MiB v5p, 95 MiB v5e, 104 MiB v6e)."""
    frac_limit = int(int(vmem_bytes) * _VMEM_LIMIT_FRAC)
    sku = _normalize_s2_chip(chip)
    if sku == "v5p" or (sku == "other" and int(num_cores) > 1 and int(vmem_bytes) <= 64 * 1024 * 1024):
        return min(frac_limit, _V5P_VMEM_LIMIT_BYTES)
    if sku == "v5e":
        return min(frac_limit, _V5E_VMEM_LIMIT_BYTES)
    if sku == "v6e":
        return min(frac_limit, _V6E_VMEM_LIMIT_BYTES)
    return frac_limit


def _resolve_s2_pad_n(
    n: int,
    bi_fwd: int,
    bi_bwd: int,
    num_cores: int,
    s2_pad_n: int | None,
    *,
    vlim: int,
    c: int,
    elem_bytes: int,
    sub_bi_bwd: int,
    drop_scale: jax.Array | None,
    reuse_ln_stats: bool,
) -> int:
    """Resolve safe zero-copy in-VMEM Stage-2 padded width ``s2_n >= n``."""
    del num_cores  # Disjoint output windows remove all cross-core Megacore clamping races.
    n_i = int(n)
    explicit = s2_pad_n is not None
    cand = _select_trimul_s2_pad_n(n_i) if not explicit else int(s2_pad_n)
    if cand < n_i:
        if explicit:
            raise ValueError(f"s2_pad_n={cand} must be >= N={n_i}")
        return n_i
    if cand == n_i:
        return n_i
    if cand % 8 != 0 or cand % bi_fwd != 0 or cand % bi_bwd != 0 or (not explicit and cand % 128 != 0):
        if explicit:
            raise ValueError(
                f"s2_pad_n={cand} must be divisible by 8, bi_fwd={bi_fwd}, and bi_bwd={bi_bwd}"
            )
        return n_i
    if not explicit:
        est_fwd, est_bwd = _trimul_3stage_vmem_bytes(
            n_i, c, bi_fwd, bi_bwd, sub_bi_bwd, elem_bytes,
            drop_scale=drop_scale, s2_n=cand, reuse_ln_stats=reuse_ln_stats,
        )
        if est_fwd > vlim or est_bwd > vlim:
            return n_i
    return cand


def _3stage_bwd_sub_bi_candidates(bi_bwd: int, sub_bi_bwd: int | None) -> tuple[int, ...]:
    if sub_bi_bwd is not None:
        return (_resolve_bwd_sub_bi(bi_bwd, sub_bi_bwd),)
    eff = _resolve_bwd_sub_bi(bi_bwd, None)
    return (eff,)


def _plan_3stage_config(
    n: int,
    c: int,
    elem_bytes: int,
    *,
    bi_fwd: int | None,
    bi_bwd: int | None,
    sub_bi_bwd: int | None,
    num_cores: int | None,
    vmem_bytes: int | None,
    drop_scale: jax.Array | None,
    s2_pad_n: int | None,
    reuse_ln_stats: bool,
) -> tuple[int, int, int, int, int, int, int, int, int, int, str]:
    """Single source of truth for 3-stage tiling, SKU VMEM caps, LN stats, and S2 padding.

    Returns ``(eff_bf, eff_bb, eff_sub_bwd, eff_s2_n, est_fwd, est_bwd,
    eff_vmem, vlim, eff_cores, hw_mxu, hw_chip)``.
    Steps ``bi_fwd`` / ``bi_bwd`` down to fit ``vlim`` (52/95/104 MiB) before falling back
    from ``s2_pad_n`` to ``n`` or raising ``ValueError`` (when caller overrides don't fit).
    """
    hw_vmem, hw_cores, hw_mxu, hw_chip = _get_tpu_hw_info()
    eff_vmem = int(hw_vmem if vmem_bytes is None else vmem_bytes)
    eff_cores = max(1, int(hw_cores if num_cores is None else num_cores))
    vlim = _trimul_vmem_limit_bytes(eff_vmem, hw_chip, eff_cores)
    n_i, c_i, eb = int(n), int(c), int(elem_bytes)

    explicit_s2 = s2_pad_n is not None
    if explicit_s2:
        s2_req = int(s2_pad_n)
        if s2_req < n_i or s2_req % 8 != 0:
            raise ValueError(f"s2_pad_n={s2_req} must be >= N={n_i} and divisible by 8")
        s2_cands: tuple[int, ...] = (s2_req,)
    else:
        auto_s2 = _select_trimul_s2_pad_n(
            n_i, chip_version=hw_chip, mxu_column_size=hw_mxu
        )
        s2_cands = (auto_s2, n_i) if (auto_s2 > n_i and auto_s2 % 128 == 0) else (n_i,)

    fwd_cap = 32 if n_i >= 256 else 64
    bwd_hard_cap = _trimul_bwd_bi_cap(n_i, eff_cores)
    bwd_default_cap = 8 if n_i >= 768 else (16 if (eff_cores > 1 or n_i >= 480) else 32)
    last_err: str | None = None
    fallback_tuple = None

    for cand_s2 in s2_cands:
        def _fwd_est(b: int, nn: int, cc: int, _s2: int = cand_s2) -> int:
            if _s2 % b != 0 or b > fwd_cap:
                return vlim + 1
            drop_ft = _stage3_full_drop_tile_bytes(drop_scale, nn, cc, b)
            return max(
                _est_stage1_fwd_vmem_bytes(b, nn, cc, eb, s2_n=_s2, reuse_ln_stats=reuse_ln_stats),
                _est_stage3_fwd_vmem_bytes(b, nn, cc, eb, s2_n=_s2, reuse_ln_stats=reuse_ln_stats) + drop_ft,
            )

        def _bwd_est(b: int, nn: int, cc: int, _s2: int = cand_s2) -> int:
            if _s2 % b != 0 or b > bwd_default_cap:
                return vlim + 1
            try:
                sb = _resolve_bwd_sub_bi(b, sub_bi_bwd)
            except ValueError:
                return vlim + 1
            drop_bt = _stage3_full_drop_tile_bytes(drop_scale, nn, cc, b)
            return max(
                _est_stage1_bwd_vmem_bytes(b, nn, cc, eb, sub_bi=sb, s2_n=_s2, reuse_ln_stats=reuse_ln_stats),
                _est_stage3_bwd_vmem_bytes(b, nn, cc, eb, sub_bi=sb, s2_n=_s2, reuse_ln_stats=reuse_ln_stats) + drop_bt,
            )

        if bi_fwd is None:
            cand_bf = _pick_bi(n_i, c_i, vmem_limit_bytes=vlim, num_cores=eff_cores, est_fn=_fwd_est)
        else:
            cand_bf = int(bi_fwd)
            if cand_bf <= 0 or n_i % cand_bf != 0:
                raise ValueError(f"Invalid bi_fwd={cand_bf} for N={n_i}")
            if cand_s2 % cand_bf != 0:
                if explicit_s2:
                    raise ValueError(f"s2_pad_n={cand_s2} must be divisible by bi_fwd={cand_bf}")
                continue

        if bi_bwd is None:
            cand_bb = _pick_bi(n_i, c_i, vmem_limit_bytes=vlim, num_cores=eff_cores, est_fn=_bwd_est)
        else:
            cand_bb = int(bi_bwd)
            if cand_bb <= 0 or n_i % cand_bb != 0:
                raise ValueError(f"Invalid bi_bwd={cand_bb} for N={n_i}")
            if cand_bb > bwd_hard_cap:
                raise ValueError(
                    f"bi_bwd={cand_bb} exceeds backward tile ceiling {bwd_hard_cap} "
                    f"for N={n_i}, num_cores={eff_cores}"
                )
            if cand_s2 % cand_bb != 0:
                if explicit_s2:
                    raise ValueError(f"s2_pad_n={cand_s2} must be divisible by bi_bwd={cand_bb}")
                continue

        if cand_bf <= 0 or cand_bb <= 0:
            last_err = (
                f"3stage TriMul N={n_i} (s2_n={cand_s2}, reuse_ln_stats={reuse_ln_stats}) "
                f"cannot fit vmem_limit={vlim / (1024 ** 2):.1f} MiB (bi_fwd={cand_bf}, bi_bwd={cand_bb})"
            )
            continue

        cand_sub = _resolve_bwd_sub_bi(cand_bb, sub_bi_bwd)
        est_fwd, est_bwd = _trimul_3stage_vmem_bytes(
            n_i, c_i, cand_bf, cand_bb, cand_sub, eb,
            drop_scale=drop_scale, s2_n=cand_s2, reuse_ln_stats=reuse_ln_stats,
        )
        if est_fwd <= vlim and est_bwd <= vlim:
            return (
                cand_bf, cand_bb, cand_sub, cand_s2, est_fwd, est_bwd,
                eff_vmem, vlim, eff_cores, hw_mxu, hw_chip,
            )
        fallback_tuple = (
            cand_bf, cand_bb, cand_sub, cand_s2, est_fwd, est_bwd,
            eff_vmem, vlim, eff_cores, hw_mxu, hw_chip,
        )
        last_err = (
            f"3stage TriMul N={n_i} (s2_n={cand_s2}, bi_fwd={cand_bf}, bi_bwd={cand_bb}, "
            f"sub_bi_bwd={cand_sub}, reuse_ln_stats={reuse_ln_stats}) exceeds "
            f"vmem_limit={vlim / (1024 ** 2):.1f} MiB "
            f"(est fwd={est_fwd / (1024 ** 2):.2f} MiB, bwd={est_bwd / (1024 ** 2):.2f} MiB)"
        )

    if fallback_tuple is not None:
        return fallback_tuple
    raise ValueError(last_err or f"3stage TriMul N={n_i} cannot fit vmem_limit={vlim / (1024 ** 2):.1f} MiB")


def select_trimul_mosaic_tiles(
    n: int,
    c: int = TRIMUL_MOSAIC_CHANNELS,
    *,
    vmem_bytes: int | None = None,
    num_cores: int | None = None,
    c_blk: int = DEFAULT_MONO_C_BLK,
    elem_bytes: int = 2,
    has_pre_delta: bool = False,
    extra_drop_fwd_bytes: int = 0,
    extra_drop_bwd_bytes: int = 0,
    reuse_ln_stats: bool | None = None,
    s2_pad_n: int | None = None,
    drop_scale: jax.Array | None = None,
) -> TriMulMosaicPlan:
    """Compute chip-aware ``TriMulMosaicPlan`` for ``(N, N, C)`` pair tensors."""
    hw_vmem, hw_cores, hw_mxu, hw_chip = _get_tpu_hw_info()
    eff_vmem = int(hw_vmem if vmem_bytes is None else vmem_bytes)
    eff_cores = max(1, int(hw_cores if num_cores is None else num_cores))
    vmem_limit = _trimul_vmem_limit_bytes(eff_vmem, hw_chip, eff_cores)
    eb = int(elem_bytes)
    use_ln = _trimul_reuse_ln_stats_enabled() if reuse_ln_stats is None else bool(reuse_ln_stats)

    n_i, c_i = int(n), int(c)
    bi_fwd = 0
    bi_bwd = 0
    try:
        bf, bb, _, _, est_fwd, est_bwd, *_ = _plan_3stage_config(
            n_i, c_i, eb,
            bi_fwd=None, bi_bwd=None, sub_bi_bwd=None,
            num_cores=eff_cores, vmem_bytes=eff_vmem,
            drop_scale=drop_scale, s2_pad_n=s2_pad_n, reuse_ln_stats=use_ln,
        )
        if est_fwd <= vmem_limit and est_bwd <= vmem_limit:
            bi_fwd, bi_bwd = bf, bb
    except ValueError:
        bi_fwd, bi_bwd = 0, 0

    cores_fwd = eff_cores if (bi_fwd > 0 and eff_cores > 1 and (n_i // bi_fwd) % eff_cores == 0) else 1
    cores_bwd = eff_cores if (bi_bwd > 0 and eff_cores > 1 and (n_i // bi_bwd) % eff_cores == 0) else 1

    mono_mode = "none"
    mono_bi = _pick_mono_bi(n_i)
    eff_c_blk = int(c_blk)
    if (
        n_i <= MAX_MONOLITHIC_N
        and c_i == TRIMUL_MOSAIC_CHANNELS
        and mono_bi > 0
        and c_i % eff_c_blk == 0
    ):
        # Prefer bi=16 (halves strip spills vs bi=32 so v5e-1 fits comfortably under 104 MiB).
        # Automatic streaming_c16 fallback is disabled due to BF16 zw_raw cancellation; chips that
        # cannot fit full_abz (e.g. v5p N=192) report mono_mode="none" and fall back to 3stage.
        for bi_try in (16, 8):
            if bi_try <= n_i and n_i % bi_try == 0:
                if (
                    _est_mono_fwd_vmem_bytes(
                        n_i, c_i, bi_try, eb,
                        has_pre_delta=has_pre_delta,
                        extra_drop_bytes=extra_drop_fwd_bytes,
                    ) <= vmem_limit
                    and _est_mono_bwd_full_vmem_bytes(
                        n_i, c_i, bi_try, eb,
                        extra_drop_bytes=extra_drop_bwd_bytes,
                    ) <= vmem_limit
                ):
                    mono_bi = bi_try
                    mono_mode = "full_abz"
                    break

    mxu_cfg = select_mxu_tile_config(
        n_i,
        c_i,
        chip_version=hw_chip,
        mxu_column_size=hw_mxu,
        vmem_bytes=eff_vmem,
        elem_bytes=eb,
    )
    return TriMulMosaicPlan(
        chip=hw_chip,
        vmem_bytes=eff_vmem,
        vmem_limit_bytes=vmem_limit,
        num_cores=eff_cores,
        mxu_size=hw_mxu,
        n=n_i,
        c=c_i,
        bi_fwd=bi_fwd,
        bi_bwd=bi_bwd,
        cores_fwd=cores_fwd,
        cores_bwd=cores_bwd,
        mono_mode=mono_mode,
        mono_bi=mono_bi,
        mono_c_blk=eff_c_blk,
        mxu_tile_m=int(mxu_cfg["bm"]),
        mxu_tile_n=int(mxu_cfg["bn"]),
        mxu_tile_k=int(mxu_cfg["bk"]),
        use_mxu256=bool(mxu_cfg["use_mxu256"]),
    )


def _is_broadcastable_to(src_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> bool:
    try:
        return jnp.broadcast_shapes(src_shape, target_shape) == target_shape
    except ValueError:
        return False


def can_use_pallas_trimul_mosaic(
    x: jax.Array,
    *,
    equation: str = "ikc,jkc->ijc",
    pair_mask: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    pre_delta: jax.Array | None = None,
    pre_drop_scale: jax.Array | None = None,
    return_updated_act: bool = False,
    c_mid: int | None = None,
    variant: str = "3stage",
    bi_fwd: int | None = None,
    bi_bwd: int | None = None,
    sub_bi_bwd: int | None = None,
    bi: int | None = None,
    vmem_bytes: int | None = None,
    num_cores: int | None = None,
    interpret: bool | None = None,
    s2_pad_n: int | None = None,
    reuse_ln_stats: bool | None = None,
) -> bool:
    """Return True if ``x`` and options are eligible for the requested Mosaic TriMul variant."""
    if x.ndim != 3 or int(x.shape[0]) != int(x.shape[1]):
        return False
    n, c = int(x.shape[0]), int(x.shape[2])
    if c not in TRIMUL_MOSAIC_ALLOWED_CHANNELS:
        return False
    if variant == "monolithic" and c != TRIMUL_MOSAIC_CHANNELS:
        return False
    if c_mid is not None and int(c_mid) != c:
        return False
    use_interp = resolve_interpret_mode(interpret)
    if not use_interp:
        has_gti: bool | None = None
        if _is_tpu_backend():
            try:
                from jax.experimental.pallas import tpu as pltpu

                has_gti = hasattr(pltpu, "get_tpu_info")
            except Exception:
                has_gti = False
        jax_ok, _ = _tpu.tpu_jax_version_supported(
            jax_version=getattr(jax, "__version__", None),
            has_get_tpu_info=has_gti,
        )
        if not jax_ok:
            return False
    if not use_interp and x.dtype != jnp.bfloat16:
        return False
    if x.dtype not in (jnp.bfloat16, jnp.float32):
        return False
    eq = str(equation).replace(" ", "")
    if eq not in _SUPPORTED_EQUATIONS:
        return False
    if n < 8 or (n % 8) != 0:
        return False
    if not use_interp and variant == "3stage" and n < 16:
        return False
    if pair_mask is not None and (pair_mask.ndim != 2 or tuple(pair_mask.shape) != (n, n)):
        return False
    if drop_scale is not None and not _is_broadcastable_to(tuple(drop_scale.shape), (n, n, c)):
        return False
    if pre_delta is not None and (pre_delta.ndim != 3 or tuple(pre_delta.shape) != (n, n, c)):
        return False
    if pre_drop_scale is not None and not _is_broadcastable_to(tuple(pre_drop_scale.shape), (n, n, c)):
        return False
    if return_updated_act and pre_delta is None:
        return False
    if variant == "3stage" and (pre_delta is not None or pre_drop_scale is not None or return_updated_act):
        return False
    if not use_interp and not _has_pltpu():
        return False

    elem_bytes = 2 if x.dtype == jnp.bfloat16 else 4
    has_pd = pre_delta is not None
    drop_b = _canonical_full_drop_bytes(drop_scale, n, c)
    pre_drop_b = _canonical_full_drop_bytes(pre_drop_scale, n, c) if has_pd else 0
    use_ln = _trimul_reuse_ln_stats_enabled() if reuse_ln_stats is None else bool(reuse_ln_stats)
    if variant == "3stage":
        try:
            eff_bf, eff_bb, eff_sub_bwd, eff_s2_n, est_fwd, est_bwd, _, vlim, *_ = (
                _plan_3stage_config(
                    n, c, elem_bytes,
                    bi_fwd=bi_fwd, bi_bwd=bi_bwd, sub_bi_bwd=sub_bi_bwd,
                    num_cores=num_cores, vmem_bytes=vmem_bytes,
                    drop_scale=drop_scale, s2_pad_n=s2_pad_n, reuse_ln_stats=use_ln,
                )
            )
        except ValueError:
            return False
        return eff_bf > 0 and eff_bb > 0 and est_fwd <= vlim and est_bwd <= vlim
    plan = select_trimul_mosaic_tiles(
        n, c, vmem_bytes=vmem_bytes, num_cores=num_cores, elem_bytes=elem_bytes,
        has_pre_delta=has_pd,
        extra_drop_fwd_bytes=drop_b + pre_drop_b,
        extra_drop_bwd_bytes=drop_b,
        reuse_ln_stats=use_ln,
        s2_pad_n=s2_pad_n,
        drop_scale=drop_scale,
    )
    if variant == "monolithic":
        if n > MAX_MONOLITHIC_N or plan.mono_mode != "full_abz":
            return False
        eff_bi = int(plan.mono_bi if bi is None else bi)
        if eff_bi <= 0 or n % eff_bi != 0:
            return False
        return (
            _est_mono_fwd_vmem_bytes(n, c, eff_bi, elem_bytes, has_pre_delta=has_pd, extra_drop_bytes=drop_b + pre_drop_b) <= plan.vmem_limit_bytes
            and _est_mono_bwd_full_vmem_bytes(n, c, eff_bi, elem_bytes, extra_drop_bytes=drop_b) <= plan.vmem_limit_bytes
        )
    return False


# ---------------------------------------------------------------------------
# Pure elementwise / LayerNorm helpers (shared by Stage 1/3 & Monolithic)
# ---------------------------------------------------------------------------

def _ln_stats_f32(xv: jax.Array, eps32: float, fast_var: bool):
    """Compute FP32 LayerNorm moments (``xhat, rstd, dv_mask``) on axis ``-1``."""
    mean = jnp.mean(xv, axis=-1, keepdims=True)
    diff = xv - mean
    if fast_var:
        raw_var = jnp.mean(xv * xv, axis=-1, keepdims=True) - mean * mean
        var = jnp.maximum(raw_var, 0.0)
        dv_mask = (raw_var > 0.0).astype(jnp.float32)
    else:
        var = jnp.mean(diff * diff, axis=-1, keepdims=True)
        dv_mask = None
    rstd = jax.lax.rsqrt(var + eps32)
    xhat = diff * rstd
    return xhat, rstd, dv_mask


def _ln_stats_pack_f32(xv: jax.Array, eps32: float, fast_var: bool):
    """Compute FP32 LN moments and pack ``[2, bi, n]`` ``(mean, signed_rstd)``.

    For ``fast_var=True``, encodes ``dv_mask == 0`` (``raw_var <= 0``) in the sign bit
    of ``rstd`` (strictly positive otherwise), preserving exact variance gradients with
    zero extra HBM bytes.
    """
    mean = jnp.mean(xv, axis=-1, keepdims=True)
    diff = xv - mean
    if fast_var:
        raw_var = jnp.mean(xv * xv, axis=-1, keepdims=True) - mean * mean
        var = jnp.maximum(raw_var, 0.0)
        dv_mask = (raw_var > 0.0).astype(jnp.float32)
        rstd = jax.lax.rsqrt(var + eps32)
        rstd_enc = jnp.where(raw_var > 0.0, rstd, -rstd)
    else:
        var = jnp.mean(diff * diff, axis=-1, keepdims=True)
        dv_mask = None
        rstd = jax.lax.rsqrt(var + eps32)
        rstd_enc = rstd
    xhat = diff * rstd
    ln_stats = jnp.stack([mean[..., 0], rstd_enc[..., 0]], axis=0).astype(jnp.float32)
    return xhat, rstd, dv_mask, ln_stats


def _ln_stats_unpack_f32(xv: jax.Array, ln_stats_2d: jax.Array, fast_var: bool):
    """Reconstruct ``(xhat, rstd, dv_mask)`` from packed ``[2, bi, n]`` FP32 stats."""
    mean = ln_stats_2d[0, :, :][..., None].astype(jnp.float32)
    rstd_raw = ln_stats_2d[1, :, :][..., None].astype(jnp.float32)
    if fast_var:
        rstd = jnp.abs(rstd_raw)
        dv_mask = (rstd_raw > 0.0).astype(jnp.float32)
    else:
        rstd = rstd_raw
        dv_mask = None
    xhat = (xv - mean) * rstd
    return xhat, rstd, dv_mask


def _pad_pair_to_s2_t(
    t_3d: jax.Array, act_dtype: jnp.dtype, pad_cols: int, *, pad_rows: bool = False
) -> jax.Array:
    """Pad ``(rows, n, c)`` on sublane/row axes before XLU transpose to ``(c, rows_p, n+pad_cols)``."""
    t_a = t_3d.astype(act_dtype)
    if pad_cols > 0:
        if pad_rows:
            z_rows = jnp.zeros((int(pad_cols), int(t_a.shape[1]), int(t_a.shape[2])), dtype=act_dtype)
            t_a = jnp.concatenate([t_a, z_rows], axis=0)
        z_tail = jnp.zeros((int(t_a.shape[0]), int(pad_cols), int(t_a.shape[2])), dtype=act_dtype)
        t_a = jnp.concatenate([t_a, z_tail], axis=1)
    return jnp.transpose(t_a, (2, 0, 1))


def _unpad_s2_to_pair_3d(z_t_in: jax.Array, n: int, *, crop_rows: bool = False) -> jax.Array:
    """XLU-transpose ``(c, rows, s2_n) -> (rows, s2_n, c)`` and crop padded axes to ``n``."""
    z_3d = jnp.transpose(z_t_in, (1, 2, 0))
    n_i = int(n)
    if crop_rows and int(z_3d.shape[0]) > n_i:
        z_3d = z_3d[:n_i, :, :]
    if int(z_3d.shape[1]) > n_i:
        z_3d = z_3d[:, :n_i, :]
    return z_3d


def _sym_zero(arr) -> jax.Array:
    return jax.custom_derivatives.SymbolicZero(
        jax.core.ShapedArray(arr.shape, arr.dtype).to_tangent_aval()
    )


def _ln_bwd_act_core_f32(
    dy_3d: jax.Array,
    xhat_3d: jax.Array,
    rstd_3d: jax.Array,
    dv_mask_3d: jax.Array | None,
    scale_1xc: jax.Array,
) -> jax.Array:
    """Compute activation cotangent ``dx_3d`` only in FP32 (no param reductions)."""
    g = dy_3d * scale_1xc[None, :, :]
    c1 = jnp.mean(g, axis=-1, keepdims=True)
    c2 = jnp.mean(g * xhat_3d, axis=-1, keepdims=True)
    if dv_mask_3d is not None:
        c2 = c2 * dv_mask_3d
    return (g - c1 - xhat_3d * c2) * rstd_3d


def _ln_bwd_core_f32(
    dy_3d: jax.Array,
    xhat_3d: jax.Array,
    rstd_3d: jax.Array,
    dv_mask_3d: jax.Array | None,
    scale_1xc: jax.Array,
):
    """Compute ``(dx_3d, dscale_1xc, doffset_1xc)`` in FP32 for ``(..., C)``."""
    g = dy_3d * scale_1xc[None, :, :]
    c1 = jnp.mean(g, axis=-1, keepdims=True)
    c2 = jnp.mean(g * xhat_3d, axis=-1, keepdims=True)
    if dv_mask_3d is not None:
        c2 = c2 * dv_mask_3d
    dx_3d = (g - c1 - xhat_3d * c2) * rstd_3d
    c_dim = int(dy_3d.shape[-1])
    flat_n = int(dy_3d.shape[0]) * int(dy_3d.shape[1])
    dscale = jnp.sum((dy_3d * xhat_3d).reshape((flat_n, c_dim)), axis=0, keepdims=True)
    doffset = jnp.sum(dy_3d.reshape((flat_n, c_dim)), axis=0, keepdims=True)
    return dx_3d, dscale, doffset


def _dot_prec(act_dtype: jnp.dtype):
    return jax.lax.Precision.HIGHEST if jnp.dtype(act_dtype) == jnp.float32 else None


def _pack_vec(r0, r1, r2, r3, r4, r5) -> jax.Array:
    """Pack six ``(C,)`` vectors into a Mosaic-tile-aligned ``(8, C)`` FP32 array."""
    c = int(r0.shape[0])
    z = jnp.zeros((c,), dtype=jnp.float32)
    return jnp.stack(
        [
            r0.astype(jnp.float32),
            r1.astype(jnp.float32),
            r2.astype(jnp.float32),
            r3.astype(jnp.float32),
            r4.astype(jnp.float32),
            r5.astype(jnp.float32),
            z,
            z,
        ],
        axis=0,
    )


def _split_w_pg4(w_pg4: jax.Array, act_dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
    """Reorder ``[w_ap, w_bp, w_ag, w_bg]`` -> ``w_a=[w_ap, w_ag]``, ``w_b=[w_bp, w_bg]``."""
    c = int(w_pg4.shape[0])
    w_a = jnp.concatenate([w_pg4[:, :c], w_pg4[:, 2 * c : 3 * c]], axis=1).astype(act_dtype)
    w_b = jnp.concatenate([w_pg4[:, c : 2 * c], w_pg4[:, 3 * c : 4 * c]], axis=1).astype(act_dtype)
    return w_a, w_b


def _canonicalize_drop_scale(
    drop_scale: jax.Array | None, n: int, c: int
) -> tuple[jax.Array, str]:
    """Normalize ``drop_scale`` to a Mosaic-aligned shape and return ``(arr, kind)``.

    Kinds: ``'none'``, ``'full'`` ``(N,N,C)``, ``'row'`` ``(1,N,C)``,
    ``'col'`` ``(N,C)`` (from ``(N,1,C)``), ``'chan'`` ``(1,C)`` (from ``(1,1,C)``).
    Boolean masks are promoted to ``float32`` to avoid ``i1`` Mosaic BlockSpecs.
    """
    if drop_scale is None:
        return jnp.zeros((1, c), dtype=jnp.float32), "none"
    arr = drop_scale.astype(jnp.float32) if drop_scale.dtype == jnp.bool_ else drop_scale
    if arr.ndim < 3:
        arr = arr.reshape((1,) * (3 - arr.ndim) + tuple(arr.shape))
    s0, s1, s2 = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    if s2 == 1:
        arr = jnp.broadcast_to(arr, (s0, s1, c))
    if (s0, s1) == (1, 1):
        return arr.reshape((1, c)), "chan"
    if (s0, s1) == (1, n):
        return arr.reshape((1, n, c)), "row"
    if (s0, s1) == (n, 1):
        return arr.reshape((n, c)), "col"
    return arr.reshape((n, n, c)), "full"


def _unpack_drop_tile(ds_tile: jax.Array, drop_kind: str) -> jax.Array:
    """Expand a loaded ``drop_scale`` tile to broadcast cleanly against ``(bi, N, C)``."""
    arr = ds_tile.astype(jnp.float32)
    if drop_kind == "chan":
        return arr[None, :, :]
    if drop_kind == "col":
        return arr[:, None, :]
    return arr


def _drop_block_spec(pl, drop_kind: str, bi: int, n: int, c: int, idx_map):
    if drop_kind == "full":
        return pl.BlockSpec((bi, n, c), idx_map)
    if drop_kind == "row":
        return pl.BlockSpec((1, n, c), lambda *args: (0, 0, 0))
    if drop_kind == "col":
        return pl.BlockSpec((bi, c), lambda *args: (idx_map(*args)[0], 0))
    return pl.BlockSpec((1, c), lambda *args: (0, 0))


def _canonicalize_mask(pair_mask: jax.Array | None, n: int, act_dtype: jnp.dtype) -> tuple[jax.Array, bool, bool]:
    """Return ``(mask_arr, has_mask, mask_is_bool)`` avoiding ``i1`` Mosaic BlockSpecs."""
    if pair_mask is None:
        return jnp.ones((n, n), dtype=act_dtype), False, False
    is_bool = pair_mask.dtype == jnp.bool_
    if is_bool:
        return pair_mask.astype(act_dtype), True, True
    if pair_mask.dtype in (jnp.bfloat16, jnp.float32):
        return pair_mask, True, False
    return pair_mask.astype(jnp.float32), True, False


# ---------------------------------------------------------------------------
# Stage 2: Native [C, N, N] batched contractions via jax.lax.dot_general
# ---------------------------------------------------------------------------

def _contract_cf_fwd(a_t: jax.Array, b_t: jax.Array, eq: str, precision) -> jax.Array:
    """Batched ``[C, N, N]`` contraction returning ``z[C, N, N]`` with indices ``(c, i, j)``."""
    act_dtype = a_t.dtype
    if eq == "ikc,jkc->ijc":
        z = jax.lax.dot_general(
            a_t, b_t, (((2,), (2,)), ((0,), (0,))),
            precision=precision, preferred_element_type=jnp.float32,
        )
    elif eq == "kjc,kic->ijc":
        # AF2 incoming: z[c, i, j] = sum_k b_t[c, k, i] * a_t[c, k, j]
        z = jax.lax.dot_general(
            b_t, a_t, (((1,), (1,)), ((0,), (0,))),
            precision=precision, preferred_element_type=jnp.float32,
        )
    elif eq == "kic,kjc->ijc":
        z = jax.lax.dot_general(
            a_t, b_t, (((1,), (1,)), ((0,), (0,))),
            precision=precision, preferred_element_type=jnp.float32,
        )
    else:
        raise ValueError(f"Unsupported TriMul equation: {eq!r}")
    return z.astype(act_dtype)


def _contract_cf_bwd(
    dz_t: jax.Array, a_t: jax.Array, b_t: jax.Array, eq: str, precision
) -> tuple[jax.Array, jax.Array]:
    """Exact cotangents ``(da_t, db_t)`` in ``[C, N, N]`` matching ``_contract_cf_fwd``."""
    act_dtype = a_t.dtype
    if eq == "ikc,jkc->ijc":
        da = jax.lax.dot_general(
            dz_t, b_t, (((2,), (1,)), ((0,), (0,))),
            precision=precision, preferred_element_type=jnp.float32,
        )
        db = jax.lax.dot_general(
            dz_t, a_t, (((1,), (1,)), ((0,), (0,))),
            precision=precision, preferred_element_type=jnp.float32,
        )
    elif eq == "kjc,kic->ijc":
        da = jax.lax.dot_general(
            b_t, dz_t, (((2,), (1,)), ((0,), (0,))),
            precision=precision, preferred_element_type=jnp.float32,
        )
        db = jax.lax.dot_general(
            a_t, dz_t, (((2,), (2,)), ((0,), (0,))),
            precision=precision, preferred_element_type=jnp.float32,
        )
    elif eq == "kic,kjc->ijc":
        da = jax.lax.dot_general(
            b_t, dz_t, (((2,), (2,)), ((0,), (0,))),
            precision=precision, preferred_element_type=jnp.float32,
        )
        db = jax.lax.dot_general(
            a_t, dz_t, (((2,), (1,)), ((0,), (0,))),
            precision=precision, preferred_element_type=jnp.float32,
        )
    else:
        raise ValueError(f"Unsupported TriMul equation: {eq!r}")
    return da.astype(act_dtype), db.astype(act_dtype)


def _normalize_s2_chip(chip_version: str | None) -> str:
    low = str(chip_version or "").strip().lower()
    if "v6" in low or "trillium" in low or low == "6e":
        return "v6e"
    if "v5p" in low or low == "5p" or low == "tpu v5":
        return "v5p"
    if "v5" in low or "lite" in low:
        return "v5e"
    return "other"


def _est_s2_bwd_vmem_bytes(bc: int, n: int, elem_bytes: int = 2) -> int:
    # Double-buffered (dz, a, b, da, db) [bc, N, N_pad] + 2 MiB compiler slack.
    return 2 * 5 * int(bc) * int(n) * _padded_tile_n(n) * int(elem_bytes) + 2 * 1024 * 1024


def pallas_trimul_s2_is_eligible(
    n: int,
    c: int = TRIMUL_MOSAIC_CHANNELS,
    eq: str = "ikc,jkc->ijc",
    *,
    bc: int = DEFAULT_S2_MOSAIC_BC,
    chip_version: str | None = None,
    vmem_bytes: int | None = None,
) -> tuple[bool, bool]:
    """Return ``(use_mosaic_fwd, use_mosaic_bwd)`` from live-calibrated per-SKU gates.

    Empirically verified on live Spot TPU (Wave T5-2 Stage 1 R2, ``bc=4``, ``batched_dg``):
      - ``v6e`` at ``N >= 640`` (``N % 128 == 0``): Mosaic fwd + fused bwd beats XLA
        by ``1.14x`` F+B (``1.16x-1.21x`` bwd, ``cos=1.000000``).
      - ``v5e`` at ``N == 512``: XLA fwd + Mosaic fused bwd beats XLA by ``1.11x-1.12x``
        F+B (``1.18x-1.19x`` bwd, ``cos=1.000000``).
      - All other shapes (e.g. ``N=480``, ``v5p``, ``v5e N=640``) stay on XLA.
    """
    n_i, c_i, bc_i = int(n), int(c), int(bc)
    if c_i != TRIMUL_MOSAIC_CHANNELS or bc_i <= 0 or c_i % bc_i != 0 or n_i < 512 or n_i % 8 != 0:
        return False, False
    if str(eq).replace(" ", "") not in _SUPPORTED_EQUATIONS:
        return False, False
    hw_vmem, _, _, hw_chip = _get_tpu_hw_info()
    eff_vmem = int(hw_vmem if vmem_bytes is None else vmem_bytes)
    chip = _normalize_s2_chip(hw_chip if chip_version is None else chip_version)
    if _est_s2_bwd_vmem_bytes(bc_i, n_i, elem_bytes=2) > int(eff_vmem * _VMEM_LIMIT_FRAC):
        return False, False
    if chip == "v6e" and n_i >= 640 and n_i % 128 == 0:
        return True, True
    if chip == "v5e" and n_i == 512:
        return False, True
    return False, False


@functools.lru_cache(maxsize=64)
def _cached_stage2_fwd_mosaic_call(
    n: int, c: int, bc: int, vmem_limit_bytes: int, act_dtype: jnp.dtype, eq: str, interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    nb = c // bc
    dot_prec = _dot_prec(act_dtype)

    def kernel(a_ref, b_ref, z_ref):
        a, b = a_ref[...], b_ref[...]
        if eq == "ikc,jkc->ijc":
            z = jax.lax.dot_general(
                a, b, (((2,), (2,)), ((0,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
        elif eq == "kjc,kic->ijc":
            z = jax.lax.dot_general(
                b, a, (((1,), (1,)), ((0,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
        else:
            z = jax.lax.dot_general(
                a, b, (((1,), (1,)), ((0,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
        z_ref[...] = z.astype(act_dtype)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((c, n, n), act_dtype),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((bc, n, n), lambda cc: (cc, 0, 0)),
            pl.BlockSpec((bc, n, n), lambda cc: (cc, 0, 0)),
        ],
        out_specs=pl.BlockSpec((bc, n, n), lambda cc: (cc, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_s2_fwd_n{n}_bc{bc}",
    )


@functools.lru_cache(maxsize=64)
def _cached_stage2_fwd_tiled_mosaic_call(
    n: int,
    c: int,
    bc: int,
    bm: int,
    bn: int,
    bk: int,
    vmem_limit_bytes: int,
    act_dtype: jnp.dtype,
    eq: str,
    interpret: bool,
):
    """256x256x256 MXU-tiled Mosaic TPU Stage-2 forward for ``v6e`` ``L >= 512``.

    Accumulates FP32 partials inside VMEM scratch across ``tk in [0, n // bk)``
    and casts once to ``act_dtype`` when storing the final ``(bc, bm, bn)`` tile.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    nb = c // bc
    ni = n // bm
    nj = n // bn
    nk = n // bk
    dot_prec = _dot_prec(act_dtype)

    if eq == "ikc,jkc->ijc":
        in_specs = [
            pl.BlockSpec((bc, bm, bk), lambda cc, ti, tj, tk: (cc, ti, tk)),
            pl.BlockSpec((bc, bn, bk), lambda cc, ti, tj, tk: (cc, tj, tk)),
        ]
        contract_dims = (((2,), (2,)), ((0,), (0,)))
        swap_ab = False
    elif eq == "kjc,kic->ijc":
        in_specs = [
            pl.BlockSpec((bc, bk, bn), lambda cc, ti, tj, tk: (cc, tk, tj)),
            pl.BlockSpec((bc, bk, bm), lambda cc, ti, tj, tk: (cc, tk, ti)),
        ]
        contract_dims = (((1,), (1,)), ((0,), (0,)))
        swap_ab = True
    else:
        in_specs = [
            pl.BlockSpec((bc, bk, bm), lambda cc, ti, tj, tk: (cc, tk, ti)),
            pl.BlockSpec((bc, bk, bn), lambda cc, ti, tj, tk: (cc, tk, tj)),
        ]
        contract_dims = (((1,), (1,)), ((0,), (0,)))
        swap_ab = False

    def kernel(a_ref, b_ref, z_ref, acc_ref):
        tk = pl.program_id(3)

        @pl.when(tk == 0)
        def _init_acc():
            acc_ref[...] = jnp.zeros((bc, bm, bn), dtype=jnp.float32)

        lhs = b_ref[...] if swap_ab else a_ref[...]
        rhs = a_ref[...] if swap_ab else b_ref[...]
        acc_ref[...] = acc_ref[...] + jax.lax.dot_general(
            lhs, rhs, contract_dims,
            precision=dot_prec, preferred_element_type=jnp.float32,
        )

        @pl.when(tk == nk - 1)
        def _flush():
            z_ref[...] = acc_ref[...].astype(act_dtype)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((c, n, n), act_dtype),
        grid=(nb, ni, nj, nk),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bc, bm, bn), lambda cc, ti, tj, tk: (cc, ti, tj)),
        scratch_shapes=[pltpu.VMEM((bc, bm, bn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"afm_trimul_s2_fwd_t{bm}x{bn}x{bk}_n{n}_bc{bc}",
    )


@functools.lru_cache(maxsize=64)
def _cached_stage2_bwd_mosaic_call(
    n: int, c: int, bc: int, vmem_limit_bytes: int, act_dtype: jnp.dtype, eq: str, interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    nb = c // bc
    dot_prec = _dot_prec(act_dtype)

    def kernel(dz_ref, a_ref, b_ref, da_ref, db_ref):
        dz, a, b = dz_ref[...], a_ref[...], b_ref[...]
        if eq == "ikc,jkc->ijc":
            da = jax.lax.dot_general(
                dz, b, (((2,), (1,)), ((0,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
            db = jax.lax.dot_general(
                dz, a, (((1,), (1,)), ((0,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
        elif eq == "kjc,kic->ijc":
            da = jax.lax.dot_general(
                b, dz, (((2,), (1,)), ((0,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
            db = jax.lax.dot_general(
                a, dz, (((2,), (2,)), ((0,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
        else:
            da = jax.lax.dot_general(
                b, dz, (((2,), (2,)), ((0,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
            db = jax.lax.dot_general(
                a, dz, (((2,), (1,)), ((0,), (0,))),
                precision=dot_prec, preferred_element_type=jnp.float32,
            )
        da_ref[...] = da.astype(act_dtype)
        db_ref[...] = db.astype(act_dtype)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((c, n, n), act_dtype),
            jax.ShapeDtypeStruct((c, n, n), act_dtype),
        ),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((bc, n, n), lambda cc: (cc, 0, 0)),
            pl.BlockSpec((bc, n, n), lambda cc: (cc, 0, 0)),
            pl.BlockSpec((bc, n, n), lambda cc: (cc, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bc, n, n), lambda cc: (cc, 0, 0)),
            pl.BlockSpec((bc, n, n), lambda cc: (cc, 0, 0)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_s2_bwd_n{n}_bc{bc}",
    )


def pallas_trimul_s2_mosaic(
    a_t: jax.Array,
    b_t: jax.Array,
    *,
    equation: str = "ikc,jkc->ijc",
    bc: int = DEFAULT_S2_MOSAIC_BC,
    use_mosaic_fwd: bool = True,
    vmem_bytes: int | None = None,
    interpret: bool | None = None,
) -> jax.Array:
    """Channel-tiled Mosaic TPU TriMul Stage 2 fusing ``(da, db)`` to read ``dz`` once."""
    eq = _normalize_equation(equation)
    if a_t.ndim != 3 or b_t.shape != a_t.shape or int(a_t.shape[1]) != int(a_t.shape[2]):
        raise ValueError(f"Expected matching (C, N, N) tensors, got {a_t.shape}, {b_t.shape}")
    c, n = int(a_t.shape[0]), int(a_t.shape[1])
    bc_i = int(bc)
    if bc_i <= 0 or c % bc_i != 0:
        raise ValueError(f"bc={bc} must evenly divide C={c}")
    act_dtype = a_t.dtype
    dot_prec = _dot_prec(act_dtype)
    use_interp = resolve_interpret_mode(interpret)
    hw_vmem, _, _, hw_chip = _get_tpu_hw_info()
    vlim = _trimul_vmem_limit_bytes(int(hw_vmem if vmem_bytes is None else vmem_bytes), hw_chip, 1)
    itemsize = int(jnp.dtype(act_dtype).itemsize)
    if _est_s2_bwd_vmem_bytes(bc_i, n, elem_bytes=itemsize) > vlim or (
        not use_interp and n % 8 != 0
    ):
        return _contract_cf_fwd(a_t, b_t, eq, dot_prec)

    s2_fwd = (
        _cached_stage2_fwd_mosaic_call(n, c, bc_i, vlim, act_dtype, eq, use_interp)
        if use_mosaic_fwd
        else None
    )
    s2_bwd = _cached_stage2_bwd_mosaic_call(n, c, bc_i, vlim, act_dtype, eq, use_interp)

    @jax.custom_vjp
    def _op(a_in, b_in):
        if s2_fwd is not None:
            return s2_fwd(a_in, b_in)
        return _contract_cf_fwd(a_in, b_in, eq, dot_prec)

    def _fwd(a_in, b_in):
        return _op(a_in, b_in), (a_in, b_in)

    def _bwd(res, dz):
        a_in, b_in = res
        return s2_bwd(dz.astype(act_dtype), a_in, b_in)

    _op.defvjp(_fwd, _bwd)
    return _op(a_t, b_t)


def _contract_2d_fwd(ac: jax.Array, bc: jax.Array, eq: str, precision) -> jax.Array:
    """Single-channel ``[N, N]`` forward contraction for monolithic VMEM kernels."""
    if eq == "ikc,jkc->ijc":
        return jnp.dot(ac, bc.T, precision=precision, preferred_element_type=jnp.float32)
    if eq == "kjc,kic->ijc":
        return jnp.dot(bc.T, ac, precision=precision, preferred_element_type=jnp.float32)
    if eq == "kic,kjc->ijc":
        return jnp.dot(ac.T, bc, precision=precision, preferred_element_type=jnp.float32)
    raise ValueError(f"Unsupported TriMul equation: {eq!r}")


def _contract_2d_bwd(
    dzc: jax.Array, ac: jax.Array, bc: jax.Array, eq: str, precision
) -> tuple[jax.Array, jax.Array]:
    """Single-channel ``[N, N]`` backward contraction returning ``(dac, dbc)``."""
    if eq == "ikc,jkc->ijc":
        dac = jnp.dot(dzc, bc, precision=precision, preferred_element_type=jnp.float32)
        dbc = jnp.dot(dzc.T, ac, precision=precision, preferred_element_type=jnp.float32)
        return dac, dbc
    if eq == "kjc,kic->ijc":
        dac = jnp.dot(bc, dzc, precision=precision, preferred_element_type=jnp.float32)
        dbc = jnp.dot(ac, dzc.T, precision=precision, preferred_element_type=jnp.float32)
        return dac, dbc
    if eq == "kic,kjc->ijc":
        dac = jnp.dot(bc, dzc.T, precision=precision, preferred_element_type=jnp.float32)
        dbc = jnp.dot(ac, dzc, precision=precision, preferred_element_type=jnp.float32)
        return dac, dbc
    raise ValueError(f"Unsupported TriMul equation: {eq!r}")


# ---------------------------------------------------------------------------
# Stage 1 & Stage 3 Mosaic TPU kernels (3-stage layout-native TriMul)
# ---------------------------------------------------------------------------

def _stage1_fwd_tile(
    x_3d_in, mask_2d, w_a, w_b, vec_in,
    *, act_dtype, eps32: float, fast_var: bool, has_mask: bool, dot_prec, c: int, bi: int, n: int,
    pad_cols: int = 0, return_ln_stats: bool = False,
):
    c_mxu = _c_pad_mxu(c)
    x_3d = x_3d_in.astype(jnp.float32)
    if return_ln_stats:
        xhat, _, _, ln_stats = _ln_stats_pack_f32(x_3d, eps32, fast_var)
    else:
        xhat, _, _ = _ln_stats_f32(x_3d, eps32, fast_var)
        ln_stats = None
    x_ln_3d = xhat * vec_in[4:5][None, :, :] + vec_in[5:6][None, :, :]
    x_ln_2d = _pad_last_axis(x_ln_3d.astype(act_dtype).reshape((bi * n, c)), c_mxu)

    m_3d = mask_2d.astype(jnp.float32)[..., None] if has_mask else None

    pg_a = jnp.dot(x_ln_2d, w_a, precision=dot_prec, preferred_element_type=jnp.float32)
    p_a_3d = (pg_a[:, :c] + vec_in[0:1]).reshape((bi, n, c))
    s_a_3d = jax.nn.sigmoid((pg_a[:, c:] + vec_in[2:3]).reshape((bi, n, c)))
    a_3d = p_a_3d * s_a_3d
    if m_3d is not None:
        a_3d = a_3d * m_3d
    if c < c_mxu:
        a_t = _pad_pair_to_s2_t(_pad_last_axis(a_3d, c_mxu), act_dtype, pad_cols)[:c]
    else:
        a_t = _pad_pair_to_s2_t(a_3d, act_dtype, pad_cols)

    pg_b = jnp.dot(x_ln_2d, w_b, precision=dot_prec, preferred_element_type=jnp.float32)
    p_b_3d = (pg_b[:, :c] + vec_in[1:2]).reshape((bi, n, c))
    s_b_3d = jax.nn.sigmoid((pg_b[:, c:] + vec_in[3:4]).reshape((bi, n, c)))
    b_3d = p_b_3d * s_b_3d
    if m_3d is not None:
        b_3d = b_3d * m_3d
    if c < c_mxu:
        b_t = _pad_pair_to_s2_t(_pad_last_axis(b_3d, c_mxu), act_dtype, pad_cols)[:c]
    else:
        b_t = _pad_pair_to_s2_t(b_3d, act_dtype, pad_cols)
    if return_ln_stats:
        return a_t, b_t, ln_stats
    return a_t, b_t


def _stage1_bwd_act_tile(
    x_3d_in, mask_2d, da_t_in, db_t_in, dx_part1_3d, w_a, w_b, vec_in,
    *, act_dtype, eps32: float, fast_var: bool, has_mask: bool, dot_prec, c: int, bi: int, n: int,
    ln_stats_in=None,
):
    """Activation-only Stage 1 backward tile (zero weight/bias/LN/mask reductions)."""
    c_mxu = _c_pad_mxu(c)
    x_3d = x_3d_in.astype(jnp.float32)
    if ln_stats_in is not None:
        xhat, rstd, dv_mask = _ln_stats_unpack_f32(x_3d, ln_stats_in, fast_var)
    else:
        xhat, rstd, dv_mask = _ln_stats_f32(x_3d, eps32, fast_var)
    ln_s = vec_in[4:5]
    ln_o = vec_in[5:6]
    x_ln_2d = _pad_last_axis(
        (xhat * ln_s[None, :, :] + ln_o[None, :, :]).astype(act_dtype).reshape((bi * n, c)), c_mxu
    )

    m_3d = mask_2d.astype(jnp.float32)[..., None] if has_mask else None
    bn = bi * n

    # Half A: [w_ap, w_ag]
    pg_a = jnp.dot(x_ln_2d, w_a, precision=dot_prec, preferred_element_type=jnp.float32)
    p_a_3d = (pg_a[:, :c] + vec_in[0:1]).reshape((bi, n, c))
    s_a_3d = jax.nn.sigmoid((pg_a[:, c:] + vec_in[2:3]).reshape((bi, n, c)))
    if c < c_mxu:
        da_3d = _unpad_s2_to_pair_3d(_pad_axis0(da_t_in, c_mxu), n, crop_rows=True)[:, :, :c].astype(jnp.float32)
    else:
        da_3d = _unpad_s2_to_pair_3d(da_t_in, n, crop_rows=True).astype(jnp.float32)
    if m_3d is not None:
        dp_a_3d = da_3d * s_a_3d * m_3d
        dg_a_3d = da_3d * p_a_3d * m_3d * s_a_3d * (1.0 - s_a_3d)
    else:
        dp_a_3d = da_3d * s_a_3d
        dg_a_3d = da_3d * p_a_3d * s_a_3d * (1.0 - s_a_3d)
    dpg_a_act = jnp.concatenate([dp_a_3d.reshape((bn, c)), dg_a_3d.reshape((bn, c))], axis=1).astype(act_dtype)
    d_xln_2d = jnp.dot(dpg_a_act, w_a.T, precision=dot_prec, preferred_element_type=jnp.float32)[:, :c]

    # Half B: [w_bp, w_bg]
    pg_b = jnp.dot(x_ln_2d, w_b, precision=dot_prec, preferred_element_type=jnp.float32)
    p_b_3d = (pg_b[:, :c] + vec_in[1:2]).reshape((bi, n, c))
    s_b_3d = jax.nn.sigmoid((pg_b[:, c:] + vec_in[3:4]).reshape((bi, n, c)))
    if c < c_mxu:
        db_3d = _unpad_s2_to_pair_3d(_pad_axis0(db_t_in, c_mxu), n, crop_rows=True)[:, :, :c].astype(jnp.float32)
    else:
        db_3d = _unpad_s2_to_pair_3d(db_t_in, n, crop_rows=True).astype(jnp.float32)
    if m_3d is not None:
        dp_b_3d = db_3d * s_b_3d * m_3d
        dg_b_3d = db_3d * p_b_3d * m_3d * s_b_3d * (1.0 - s_b_3d)
    else:
        dp_b_3d = db_3d * s_b_3d
        dg_b_3d = db_3d * p_b_3d * s_b_3d * (1.0 - s_b_3d)
    dpg_b_act = jnp.concatenate([dp_b_3d.reshape((bn, c)), dg_b_3d.reshape((bn, c))], axis=1).astype(act_dtype)
    d_xln_2d = d_xln_2d + jnp.dot(dpg_b_act, w_b.T, precision=dot_prec, preferred_element_type=jnp.float32)[:, :c]

    dx_from_pg = _ln_bwd_act_core_f32(d_xln_2d.reshape((bi, n, c)), xhat, rstd, dv_mask, ln_s)
    return (dx_from_pg + dx_part1_3d.astype(jnp.float32)).astype(act_dtype)


def _stage3_bwd_act_tile(
    dy_3d_in, z_t_in, x_3d_in, ds_tile, w_out, w_g, vec_in,
    *, act_dtype, eps32: float, fast_var: bool, has_drop: bool, drop_kind: str,
    residual_add: bool, dot_prec, c: int, bi: int, n: int,
    pad_cols: int = 0, ln_stats_in=None,
):
    """Activation-only Stage 3 backward tile with split live ranges to prevent VMEM spills."""
    bn = bi * n
    c_mxu = _c_pad_mxu(c)

    # 1. CenterLN + OutProj -> release z_ln_2d immediately; keep zhat/z_rstd/z_dvmask to avoid
    # a second XLU transpose + FP32 LayerNorm pass in step 5 (only ~1.9-2.5 MiB inside sub_bi=8).
    ln_c_s = vec_in[2:3]
    ln_c_o = vec_in[3:4]
    if c < c_mxu:
        z_raw_3d = _unpad_s2_to_pair_3d(_pad_axis0(z_t_in, c_mxu), n, crop_rows=True)[:, :, :c].astype(jnp.float32)
    else:
        z_raw_3d = _unpad_s2_to_pair_3d(z_t_in, n, crop_rows=True).astype(jnp.float32)
    zhat, z_rstd, z_dvmask = _ln_stats_f32(z_raw_3d, eps32, fast_var)
    z_ln_2d = _pad_last_axis(
        (zhat * ln_c_s[None, :, :] + ln_c_o[None, :, :]).astype(act_dtype).reshape((bn, c)), c_mxu
    )
    proj_out_3d = (
        jnp.dot(z_ln_2d, w_out, precision=dot_prec, preferred_element_type=jnp.float32)[:, :c] + vec_in[0:1]
    ).reshape((bi, n, c))
    del z_ln_2d

    # 2. LN_in + Gate -> release x_ln_2d immediately; cast dy_3d_in on demand instead of holding FP32 dy.
    ln_i_s = vec_in[4:5]
    ln_i_o = vec_in[5:6]
    x_3d = x_3d_in.astype(jnp.float32)
    if ln_stats_in is not None:
        xhat, x_rstd, x_dvmask = _ln_stats_unpack_f32(x_3d, ln_stats_in, fast_var)
    else:
        xhat, x_rstd, x_dvmask = _ln_stats_f32(x_3d, eps32, fast_var)
    x_ln_2d = _pad_last_axis(
        (xhat * ln_i_s[None, :, :] + ln_i_o[None, :, :]).astype(act_dtype).reshape((bn, c)), c_mxu
    )
    g_out_3d = jax.nn.sigmoid(
        (jnp.dot(x_ln_2d, w_g, precision=dot_prec, preferred_element_type=jnp.float32)[:, :c] + vec_in[1:2]).reshape((bi, n, c))
    )
    del x_ln_2d

    # 3. Upstream cotangents (dy_s3 = dy * drop_scale); immediately free proj_out_3d, g_out_3d, dy_s3.
    dy_s3 = dy_3d_in.astype(jnp.float32)
    if has_drop:
        dy_s3 = dy_s3 * _unpack_drop_tile(ds_tile, drop_kind)
    d_proj_out_act = _pad_last_axis((dy_s3 * g_out_3d).reshape((bn, c)).astype(act_dtype), c_mxu)
    d_gate_pre_act = _pad_last_axis(
        (dy_s3 * proj_out_3d * g_out_3d * (1.0 - g_out_3d)).reshape((bn, c)).astype(act_dtype), c_mxu
    )
    del dy_s3, proj_out_3d, g_out_3d

    # 4. Finish x-side (Gate bwd + LN_in bwd + unscaled residual dx_res = dy) before z-side temps.
    d_xln_3d = jnp.dot(d_gate_pre_act, w_g.T, precision=dot_prec, preferred_element_type=jnp.float32)[:, :c].reshape((bi, n, c))
    del d_gate_pre_act
    dx_from_g = _ln_bwd_act_core_f32(d_xln_3d, xhat, x_rstd, x_dvmask, ln_i_s)
    del d_xln_3d, xhat, x_rstd, x_dvmask
    dx_part1_act = ((dx_from_g + dy_3d_in.astype(jnp.float32)) if residual_add else dx_from_g).astype(act_dtype)
    del dx_from_g

    # 5. Finish z-side (OutProj bwd + CenterLN bwd reusing zhat, z_rstd, z_dvmask).
    d_zln_3d = jnp.dot(d_proj_out_act, w_out.T, precision=dot_prec, preferred_element_type=jnp.float32)[:, :c].reshape((bi, n, c))
    del d_proj_out_act
    dz_3d = _ln_bwd_act_core_f32(d_zln_3d, zhat, z_rstd, z_dvmask, ln_c_s)
    if c < c_mxu:
        dz_t = _pad_pair_to_s2_t(_pad_last_axis(dz_3d, c_mxu), act_dtype, pad_cols)[:c]
    else:
        dz_t = _pad_pair_to_s2_t(dz_3d, act_dtype, pad_cols)
    return dz_t, dx_part1_act


def _stage3_param_grads_jax(
    dy_3d_in, z_t_in, x_3d_in, ds_arr, w_out, w_g, vec3,
    *, act_dtype, eps32: float, fast_var: bool, has_drop: bool, drop_kind: str,
    dot_prec, c: int, n: int, ln_stats_in=None,
):
    """Pure-JAX Stage 3 parameter gradients matching Mosaic rounding; 100% DCE'd when unused."""
    nn = n * n
    dy_3d = dy_3d_in.astype(jnp.float32)
    d_delta_3d = dy_3d * _unpack_drop_tile(ds_arr, drop_kind) if has_drop else dy_3d

    ln_c_s, ln_c_o = vec3[2:3], vec3[3:4]
    zhat, z_rstd, z_dvmask = _ln_stats_f32(
        _unpad_s2_to_pair_3d(z_t_in, n, crop_rows=True).astype(jnp.float32), eps32, fast_var
    )
    z_ln_2d = (zhat * ln_c_s[None, :, :] + ln_c_o[None, :, :]).astype(act_dtype).reshape((nn, c))
    proj_out_3d = (
        jnp.dot(z_ln_2d, w_out, precision=dot_prec, preferred_element_type=jnp.float32) + vec3[0:1]
    ).reshape((n, n, c))

    ln_i_s, ln_i_o = vec3[4:5], vec3[5:6]
    x_3d = x_3d_in.astype(jnp.float32)
    if ln_stats_in is not None:
        xhat, x_rstd, x_dvmask = _ln_stats_unpack_f32(x_3d, ln_stats_in, fast_var)
    else:
        xhat, x_rstd, x_dvmask = _ln_stats_f32(x_3d, eps32, fast_var)
    x_ln_2d = (xhat * ln_i_s[None, :, :] + ln_i_o[None, :, :]).astype(act_dtype).reshape((nn, c))
    g_out_3d = jax.nn.sigmoid(
        (jnp.dot(x_ln_2d, w_g, precision=dot_prec, preferred_element_type=jnp.float32) + vec3[1:2]).reshape((n, n, c))
    )

    d_proj_out_2d = (d_delta_3d * g_out_3d).reshape((nn, c))
    d_gate_pre_2d = (d_delta_3d * proj_out_3d * g_out_3d * (1.0 - g_out_3d)).reshape((nn, c))
    d_proj_out_act = d_proj_out_2d.astype(act_dtype)
    d_gate_pre_act = d_gate_pre_2d.astype(act_dtype)

    db_out = jnp.sum(d_proj_out_2d, axis=0)
    db_g = jnp.sum(d_gate_pre_2d, axis=0)
    dw_g = jnp.dot(x_ln_2d.T, d_gate_pre_act, precision=dot_prec, preferred_element_type=jnp.float32)
    d_xln_3d = jnp.dot(d_gate_pre_act, w_g.T, precision=dot_prec, preferred_element_type=jnp.float32).reshape((n, n, c))
    dx_from_g, dln_i_s, dln_i_o = _ln_bwd_core_f32(d_xln_3d, xhat, x_rstd, x_dvmask, ln_i_s)

    dw_out = jnp.dot(z_ln_2d.T, d_proj_out_act, precision=dot_prec, preferred_element_type=jnp.float32)
    d_zln_3d = jnp.dot(d_proj_out_act, w_out.T, precision=dot_prec, preferred_element_type=jnp.float32).reshape((n, n, c))
    dz_3d, dln_c_s, dln_c_o = _ln_bwd_core_f32(d_zln_3d, zhat, z_rstd, z_dvmask, ln_c_s)
    return (
        dw_out, dw_g, db_out, db_g,
        dln_c_s[0], dln_c_o[0], dln_i_s[0], dln_i_o[0],
        dz_3d, dx_from_g,
    )


def _stage1_param_and_mask_grads_jax(
    x_3d_in, mask_2d, da_t_in, db_t_in, w_a, w_b, vec1,
    *, act_dtype, eps32: float, fast_var: bool, has_mask: bool, compute_dmask: bool,
    dot_prec, c: int, n: int, ln_stats_in=None,
):
    """Pure-JAX Stage 1 parameter and mask gradients matching Mosaic rounding; 100% DCE'd when unused."""
    nn = n * n
    x_3d = x_3d_in.astype(jnp.float32)
    if ln_stats_in is not None:
        xhat, rstd, dv_mask = _ln_stats_unpack_f32(x_3d, ln_stats_in, fast_var)
    else:
        xhat, rstd, dv_mask = _ln_stats_f32(x_3d, eps32, fast_var)
    ln_s, ln_o = vec1[4:5], vec1[5:6]
    x_ln_2d = (xhat * ln_s[None, :, :] + ln_o[None, :, :]).astype(act_dtype).reshape((nn, c))
    m_3d = mask_2d.astype(jnp.float32)[..., None] if has_mask else None

    pg_a = jnp.dot(x_ln_2d, w_a, precision=dot_prec, preferred_element_type=jnp.float32)
    p_a_3d = (pg_a[:, :c] + vec1[0:1]).reshape((n, n, c))
    s_a_3d = jax.nn.sigmoid((pg_a[:, c:] + vec1[2:3]).reshape((n, n, c)))
    da_3d = _unpad_s2_to_pair_3d(da_t_in, n, crop_rows=True).astype(jnp.float32)
    if m_3d is not None:
        dp_a_3d = da_3d * s_a_3d * m_3d
        dg_a_3d = da_3d * p_a_3d * m_3d * s_a_3d * (1.0 - s_a_3d)
    else:
        dp_a_3d = da_3d * s_a_3d
        dg_a_3d = da_3d * p_a_3d * s_a_3d * (1.0 - s_a_3d)
    dp_a_2d, dg_a_2d = dp_a_3d.reshape((nn, c)), dg_a_3d.reshape((nn, c))
    dpg_a_act = jnp.concatenate([dp_a_2d, dg_a_2d], axis=1).astype(act_dtype)
    dw_a = jnp.dot(x_ln_2d.T, dpg_a_act, precision=dot_prec, preferred_element_type=jnp.float32)
    d_xln_2d = jnp.dot(dpg_a_act, w_a.T, precision=dot_prec, preferred_element_type=jnp.float32)
    db_ap, db_ag = jnp.sum(dp_a_2d, axis=0), jnp.sum(dg_a_2d, axis=0)
    dmask = jnp.sum(da_3d * p_a_3d * s_a_3d, axis=-1) if compute_dmask else None

    pg_b = jnp.dot(x_ln_2d, w_b, precision=dot_prec, preferred_element_type=jnp.float32)
    p_b_3d = (pg_b[:, :c] + vec1[1:2]).reshape((n, n, c))
    s_b_3d = jax.nn.sigmoid((pg_b[:, c:] + vec1[3:4]).reshape((n, n, c)))
    db_3d = _unpad_s2_to_pair_3d(db_t_in, n, crop_rows=True).astype(jnp.float32)
    if m_3d is not None:
        dp_b_3d = db_3d * s_b_3d * m_3d
        dg_b_3d = db_3d * p_b_3d * m_3d * s_b_3d * (1.0 - s_b_3d)
    else:
        dp_b_3d = db_3d * s_b_3d
        dg_b_3d = db_3d * p_b_3d * s_b_3d * (1.0 - s_b_3d)
    dp_b_2d, dg_b_2d = dp_b_3d.reshape((nn, c)), dg_b_3d.reshape((nn, c))
    dpg_b_act = jnp.concatenate([dp_b_2d, dg_b_2d], axis=1).astype(act_dtype)
    dw_b = jnp.dot(x_ln_2d.T, dpg_b_act, precision=dot_prec, preferred_element_type=jnp.float32)
    d_xln_2d = d_xln_2d + jnp.dot(dpg_b_act, w_b.T, precision=dot_prec, preferred_element_type=jnp.float32)
    db_bp, db_bg = jnp.sum(dp_b_2d, axis=0), jnp.sum(dg_b_2d, axis=0)
    if compute_dmask and dmask is not None:
        dmask = (dmask + jnp.sum(db_3d * p_b_3d * s_b_3d, axis=-1)).astype(mask_2d.dtype)

    dx_from_pg, dln_i_s, dln_i_o = _ln_bwd_core_f32(
        d_xln_2d.reshape((n, n, c)), xhat, rstd, dv_mask, ln_s
    )
    return (
        dw_a, dw_b, db_ap, db_bp, db_ag, db_bg,
        dln_i_s[0], dln_i_o[0], dmask, dx_from_pg,
    )


def _trimul_param_and_mask_grads_jax(
    x, mask_arg, ds_arg, dy_a, a_t, b_t, z_t, w_a, w_b, wo_a, wg_a, vec1, vec3,
    *, eq: str, act_dtype, eps32: float, fast_var: bool, has_mask: bool, compute_dmask: bool,
    mask_is_bool: bool, has_drop: bool, drop_kind: str, residual_add: bool,
    dot_prec, c: int, n: int,
    w_pg4_dtype, b_pg4_dtype, lis_dtype, lio_dtype, lcs_dtype, lco_dtype,
    wo_dtype, bo_dtype, wg_dtype, bg_dtype,
):
    """Compute exact pure-JAX TriMul parameter/mask grads (+ dx_tot for chaining).

    Every expression here is pure JAX so ``jax.grad(..., argnums=0)`` DCEs it to zero HLO ops.
    """
    dwo, dwg, dbo, dbg, dlcs, dlco, dlis_3, dlio_3, dz_3d, dx_from_g = _stage3_param_grads_jax(
        dy_a, z_t, x, ds_arg, wo_a, wg_a, vec3,
        act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
        has_drop=has_drop, drop_kind=drop_kind, dot_prec=dot_prec, c=c, n=n,
    )
    dz_t = jnp.transpose(dz_3d.astype(act_dtype), (2, 0, 1))
    da_t, db_t = _contract_cf_bwd(dz_t, a_t, b_t, eq, dot_prec)
    dwa, dwb, db_ap, db_bp, db_ag, db_bg, dlis_1, dlio_1, dmask_raw, dx_from_pg = (
        _stage1_param_and_mask_grads_jax(
            x, mask_arg, da_t, db_t, w_a, w_b, vec1,
            act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
            has_mask=has_mask, compute_dmask=compute_dmask, dot_prec=dot_prec, c=c, n=n,
        )
    )
    dw_pg4 = jnp.concatenate([dwa[:, :c], dwb[:, :c], dwa[:, c:], dwb[:, c:]], axis=1).astype(w_pg4_dtype)
    db_pg4 = jnp.concatenate([db_ap, db_bp, db_ag, db_bg], axis=0).astype(b_pg4_dtype)
    dlis = (dlis_3 + dlis_1).astype(lis_dtype)
    dlio = (dlio_3 + dlio_1).astype(lio_dtype)
    if compute_dmask:
        dmask = dmask_raw
    elif mask_is_bool:
        dmask = jnp.zeros(mask_arg.shape, dtype=jax.dtypes.float0)
    else:
        dmask = None
    dx_p1 = ((dx_from_g + dy_a.astype(jnp.float32)) if residual_add else dx_from_g).astype(act_dtype)
    dx_ref = (dx_from_pg + dx_p1.astype(jnp.float32)).astype(act_dtype)
    return (
        dw_pg4, db_pg4, dlis, dlio,
        dlcs.astype(lcs_dtype), dlco.astype(lco_dtype),
        dwo.astype(wo_dtype), dbo.astype(bo_dtype),
        dwg.astype(wg_dtype), dbg.astype(bg_dtype),
        dmask, dx_ref,
    )


def _stage1_bwd_tile(
    x_3d_in, mask_2d, da_t_in, db_t_in, dx_part1_3d, w_a, w_b, vec_in,
    *, act_dtype, eps32: float, fast_var: bool, has_mask: bool, compute_dmask: bool,
    dot_prec, c: int, bi: int, n: int,
):
    x_3d = x_3d_in.astype(jnp.float32)
    xhat, rstd, dv_mask = _ln_stats_f32(x_3d, eps32, fast_var)
    ln_s = vec_in[4:5]
    ln_o = vec_in[5:6]
    x_ln_3d = xhat * ln_s[None, :, :] + ln_o[None, :, :]
    x_ln_2d = x_ln_3d.astype(act_dtype).reshape((bi * n, c))

    m_3d = mask_2d.astype(jnp.float32)[..., None] if has_mask else None
    bn = bi * n

    # Half A: [w_ap, w_ag]
    pg_a = jnp.dot(x_ln_2d, w_a, precision=dot_prec, preferred_element_type=jnp.float32)
    p_a_3d = (pg_a[:, :c] + vec_in[0:1]).reshape((bi, n, c))
    s_a_3d = jax.nn.sigmoid((pg_a[:, c:] + vec_in[2:3]).reshape((bi, n, c)))
    da_3d = jnp.transpose(da_t_in, (1, 2, 0)).astype(jnp.float32)
    if m_3d is not None:
        dp_a_3d = da_3d * s_a_3d * m_3d
        dg_a_3d = da_3d * p_a_3d * m_3d * s_a_3d * (1.0 - s_a_3d)
    else:
        dp_a_3d = da_3d * s_a_3d
        dg_a_3d = da_3d * p_a_3d * s_a_3d * (1.0 - s_a_3d)
    dp_a_2d = dp_a_3d.reshape((bn, c))
    dg_a_2d = dg_a_3d.reshape((bn, c))
    dpg_a_act = jnp.concatenate([dp_a_2d, dg_a_2d], axis=1).astype(act_dtype)
    dw_a = jnp.dot(x_ln_2d.T, dpg_a_act, precision=dot_prec, preferred_element_type=jnp.float32)
    d_xln_2d = jnp.dot(dpg_a_act, w_a.T, precision=dot_prec, preferred_element_type=jnp.float32)
    db_ap = jnp.sum(dp_a_2d, axis=0, keepdims=True)
    db_ag = jnp.sum(dg_a_2d, axis=0, keepdims=True)
    dmask_tile = jnp.sum(da_3d * p_a_3d * s_a_3d, axis=-1) if compute_dmask else None

    # Half B: [w_bp, w_bg]
    pg_b = jnp.dot(x_ln_2d, w_b, precision=dot_prec, preferred_element_type=jnp.float32)
    p_b_3d = (pg_b[:, :c] + vec_in[1:2]).reshape((bi, n, c))
    s_b_3d = jax.nn.sigmoid((pg_b[:, c:] + vec_in[3:4]).reshape((bi, n, c)))
    db_3d = jnp.transpose(db_t_in, (1, 2, 0)).astype(jnp.float32)
    if m_3d is not None:
        dp_b_3d = db_3d * s_b_3d * m_3d
        dg_b_3d = db_3d * p_b_3d * m_3d * s_b_3d * (1.0 - s_b_3d)
    else:
        dp_b_3d = db_3d * s_b_3d
        dg_b_3d = db_3d * p_b_3d * s_b_3d * (1.0 - s_b_3d)
    dp_b_2d = dp_b_3d.reshape((bn, c))
    dg_b_2d = dg_b_3d.reshape((bn, c))
    dpg_b_act = jnp.concatenate([dp_b_2d, dg_b_2d], axis=1).astype(act_dtype)
    dw_b = jnp.dot(x_ln_2d.T, dpg_b_act, precision=dot_prec, preferred_element_type=jnp.float32)
    d_xln_2d = d_xln_2d + jnp.dot(dpg_b_act, w_b.T, precision=dot_prec, preferred_element_type=jnp.float32)
    db_bp = jnp.sum(dp_b_2d, axis=0, keepdims=True)
    db_bg = jnp.sum(dg_b_2d, axis=0, keepdims=True)
    if compute_dmask and dmask_tile is not None:
        dmask_tile = dmask_tile + jnp.sum(db_3d * p_b_3d * s_b_3d, axis=-1)

    dx_from_pg, dln_i_s, dln_i_o = _ln_bwd_core_f32(
        d_xln_2d.reshape((bi, n, c)), xhat, rstd, dv_mask, ln_s
    )
    dx_total = (dx_from_pg + dx_part1_3d.astype(jnp.float32)).astype(act_dtype)
    z_row = jnp.zeros((1, c), dtype=jnp.float32)
    dvec = jnp.concatenate([db_ap, db_bp, db_ag, db_bg, dln_i_s, dln_i_o, z_row, z_row], axis=0)
    return dx_total, dmask_tile, dw_a, dw_b, dvec


def _stage3_fwd_tile(
    z_t_in, x_3d_in, ds_tile, w_out, w_g, vec_in,
    *, act_dtype, eps32: float, fast_var: bool, has_drop: bool, drop_kind: str,
    residual_add: bool, dot_prec, c: int, bi: int, n: int, ln_stats_in=None,
):
    bn = bi * n
    c_mxu = _c_pad_mxu(c)
    if c < c_mxu:
        z_3d = _unpad_s2_to_pair_3d(_pad_axis0(z_t_in, c_mxu), n)[:, :, :c].astype(jnp.float32)
    else:
        z_3d = _unpad_s2_to_pair_3d(z_t_in, n).astype(jnp.float32)
    zhat, _, _ = _ln_stats_f32(z_3d, eps32, fast_var)
    z_ln_2d = _pad_last_axis(
        (zhat * vec_in[2:3][None, :, :] + vec_in[3:4][None, :, :]).astype(act_dtype).reshape((bn, c)), c_mxu
    )
    proj_out_3d = (
        jnp.dot(z_ln_2d, w_out, precision=dot_prec, preferred_element_type=jnp.float32)[:, :c] + vec_in[0:1]
    ).reshape((bi, n, c))

    x_3d = x_3d_in.astype(jnp.float32)
    if ln_stats_in is not None:
        xhat, _, _ = _ln_stats_unpack_f32(x_3d, ln_stats_in, fast_var)
    else:
        xhat, _, _ = _ln_stats_f32(x_3d, eps32, fast_var)
    x_ln_2d = _pad_last_axis(
        (xhat * vec_in[4:5][None, :, :] + vec_in[5:6][None, :, :]).astype(act_dtype).reshape((bn, c)), c_mxu
    )
    g_out_3d = jax.nn.sigmoid(
        (jnp.dot(x_ln_2d, w_g, precision=dot_prec, preferred_element_type=jnp.float32)[:, :c] + vec_in[1:2]).reshape((bi, n, c))
    )

    # Match upstream AF2 TriangleMultiplication boundary: round delta to act_dtype before dropout/+x.
    delta_3d = _round_pair_delta(proj_out_3d * g_out_3d, act_dtype)
    if has_drop:
        delta_3d = delta_3d * _unpack_drop_tile(ds_tile, drop_kind)
    y_3d = (delta_3d + x_3d) if residual_add else delta_3d
    return y_3d.astype(act_dtype)


def _stage3_bwd_tile(
    dy_3d_in, z_t_in, x_3d_in, ds_tile, w_out, w_g, vec_in,
    *, act_dtype, eps32: float, fast_var: bool, has_drop: bool, drop_kind: str,
    residual_add: bool, dot_prec, c: int, bi: int, n: int,
):
    # Finish x-side (LN_in + Gate + dx_part1) before allocating z-side d_zln/dz
    # to shrink simultaneous FP32 live ranges and Mosaic register-allocator spills.
    bn = bi * n
    dy_3d = dy_3d_in.astype(jnp.float32)
    d_delta_3d = dy_3d * _unpack_drop_tile(ds_tile, drop_kind) if has_drop else dy_3d

    ln_c_s = vec_in[2:3]
    ln_c_o = vec_in[3:4]
    zhat, _, _ = _ln_stats_f32(jnp.transpose(z_t_in, (1, 2, 0)).astype(jnp.float32), eps32, fast_var)
    z_ln_2d = (zhat * ln_c_s[None, :, :] + ln_c_o[None, :, :]).astype(act_dtype).reshape((bn, c))
    proj_out_3d = (
        jnp.dot(z_ln_2d, w_out, precision=dot_prec, preferred_element_type=jnp.float32) + vec_in[0:1]
    ).reshape((bi, n, c))

    x_3d = x_3d_in.astype(jnp.float32)
    xhat, x_rstd, x_dvmask = _ln_stats_f32(x_3d, eps32, fast_var)
    ln_i_s = vec_in[4:5]
    ln_i_o = vec_in[5:6]
    x_ln_2d = (xhat * ln_i_s[None, :, :] + ln_i_o[None, :, :]).astype(act_dtype).reshape((bn, c))
    g_out_3d = jax.nn.sigmoid(
        (jnp.dot(x_ln_2d, w_g, precision=dot_prec, preferred_element_type=jnp.float32) + vec_in[1:2]).reshape((bi, n, c))
    )

    d_proj_out_2d = (d_delta_3d * g_out_3d).reshape((bn, c))
    d_gate_pre_2d = (d_delta_3d * proj_out_3d * g_out_3d * (1.0 - g_out_3d)).reshape((bn, c))
    d_proj_out_act = d_proj_out_2d.astype(act_dtype)
    d_gate_pre_act = d_gate_pre_2d.astype(act_dtype)
    db_out = jnp.sum(d_proj_out_2d, axis=0, keepdims=True)
    db_g = jnp.sum(d_gate_pre_2d, axis=0, keepdims=True)

    dw_g = jnp.dot(x_ln_2d.T, d_gate_pre_act, precision=dot_prec, preferred_element_type=jnp.float32)
    d_xln_3d = jnp.dot(d_gate_pre_act, w_g.T, precision=dot_prec, preferred_element_type=jnp.float32).reshape((bi, n, c))
    dx_from_g, dln_i_s, dln_i_o = _ln_bwd_core_f32(d_xln_3d, xhat, x_rstd, x_dvmask, ln_i_s)
    dx_part1_act = ((dx_from_g + dy_3d) if residual_add else dx_from_g).astype(act_dtype)

    dw_out = jnp.dot(z_ln_2d.T, d_proj_out_act, precision=dot_prec, preferred_element_type=jnp.float32)
    d_zln_3d = jnp.dot(d_proj_out_act, w_out.T, precision=dot_prec, preferred_element_type=jnp.float32).reshape((bi, n, c))
    zhat2, z_rstd, z_dvmask = _ln_stats_f32(jnp.transpose(z_t_in, (1, 2, 0)).astype(jnp.float32), eps32, fast_var)
    dz_3d, dln_c_s, dln_c_o = _ln_bwd_core_f32(d_zln_3d, zhat2, z_rstd, z_dvmask, ln_c_s)
    dz_t = jnp.transpose(dz_3d.astype(act_dtype), (2, 0, 1))

    z_row = jnp.zeros((1, c), dtype=jnp.float32)
    dvec = jnp.concatenate([db_out, db_g, dln_c_s, dln_c_o, dln_i_s, dln_i_o, z_row, z_row], axis=0)
    return dz_t, dx_part1_act, dw_out, dw_g, dvec


@functools.lru_cache(maxsize=64)
def _cached_stage1_fwd_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eps32: float, fast_var: bool, has_mask: bool, interpret: bool,
    s2_n: int | None = None, reuse_ln_stats: bool = False,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    eff_s2_n = int(n if s2_n is None else s2_n)
    pad_cols = eff_s2_n - int(n)
    nb = n // bi
    nb_pad = eff_s2_n // bi
    dot_prec = _dot_prec(act_dtype)
    use_ln = bool(reuse_ln_stats)

    if pad_cols == 0 and not use_ln:
        def kernel(x_ref, m_ref, wa_ref, wb_ref, vec_ref, a_ref, b_ref):
            a_t, b_t = _stage1_fwd_tile(
                x_ref[...], m_ref[...], wa_ref[...], wb_ref[...], vec_ref[...],
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            a_ref[...] = a_t
            b_ref[...] = b_t
    elif pad_cols == 0:
        def kernel(x_ref, m_ref, wa_ref, wb_ref, vec_ref, a_ref, b_ref, ln_ref):
            a_t, b_t, ln_stats = _stage1_fwd_tile(
                x_ref[...], m_ref[...], wa_ref[...], wb_ref[...], vec_ref[...],
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                dot_prec=dot_prec, c=c, bi=bi, n=n, return_ln_stats=True,
            )
            a_ref[...] = a_t
            b_ref[...] = b_t
            ln_ref[...] = ln_stats
    elif not use_ln:
        def kernel(x_ref, m_ref, wa_ref, wb_ref, vec_ref, a_ref, b_ref):
            ii = pl.program_id(0)

            @pl.when(ii < nb)
            def _valid():
                a_t, b_t = _stage1_fwd_tile(
                    x_ref[...], m_ref[...], wa_ref[...], wb_ref[...], vec_ref[...],
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    dot_prec=dot_prec, c=c, bi=bi, n=n, pad_cols=pad_cols,
                )
                a_ref[...] = a_t
                b_ref[...] = b_t

            @pl.when(ii >= nb)
            def _zero():
                z_blk = jnp.zeros((c, bi, eff_s2_n), dtype=act_dtype)
                a_ref[...] = z_blk
                b_ref[...] = z_blk
    else:
        def kernel(x_ref, m_ref, wa_ref, wb_ref, vec_ref, a_ref, b_ref, ln_ref):
            ii = pl.program_id(0)

            @pl.when(ii < nb)
            def _valid():
                a_t, b_t, ln_stats = _stage1_fwd_tile(
                    x_ref[...], m_ref[...], wa_ref[...], wb_ref[...], vec_ref[...],
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                    dot_prec=dot_prec, c=c, bi=bi, n=n, pad_cols=pad_cols, return_ln_stats=True,
                )
                a_ref[...] = a_t
                b_ref[...] = b_t
                ln_ref[...] = ln_stats

            @pl.when(ii >= nb)
            def _zero():
                z_blk = jnp.zeros((c, bi, eff_s2_n), dtype=act_dtype)
                a_ref[...] = z_blk
                b_ref[...] = z_blk
                ln_ref[...] = jnp.zeros((2, bi, n), dtype=jnp.float32)

    row_idx = (lambda ii: jnp.minimum(ii, nb - 1)) if pad_cols > 0 else (lambda ii: ii)
    out_shape = (
        jax.ShapeDtypeStruct((c, eff_s2_n, eff_s2_n), act_dtype),
        jax.ShapeDtypeStruct((c, eff_s2_n, eff_s2_n), act_dtype),
    )
    out_specs = [
        pl.BlockSpec((c, bi, eff_s2_n), lambda ii: (0, ii, 0)),
        pl.BlockSpec((c, bi, eff_s2_n), lambda ii: (0, ii, 0)),
    ]
    if use_ln:
        # Disjoint output window per program ii (sliced to [:, :n, :] outside pallas_call)
        # prevents cross-core Megacore races under dimension_semantics=("parallel",).
        out_shape = out_shape + (jax.ShapeDtypeStruct((2, eff_s2_n, n), jnp.float32),)
        out_specs.append(pl.BlockSpec((2, bi, n), lambda ii: (0, ii, 0)))

    c_mxu = _c_pad_mxu(c)
    name_sfx = (
        (f"_c{c}" if c != TRIMUL_MOSAIC_CHANNELS else "")
        + (f"_p{eff_s2_n}" if pad_cols > 0 else "")
        + ("_ln" if use_ln else "")
    )
    return pl.pallas_call(
        kernel,
        out_shape=out_shape,
        grid=(nb_pad,),
        in_specs=[
            pl.BlockSpec((bi, n, c), lambda ii: (row_idx(ii), 0, 0)),
            pl.BlockSpec((bi, n), lambda ii: (row_idx(ii), 0)),
            pl.BlockSpec((c_mxu, 2 * c), lambda ii: (0, 0)),
            pl.BlockSpec((c_mxu, 2 * c), lambda ii: (0, 0)),
            pl.BlockSpec((8, c), lambda ii: (0, 0)),
        ],
        out_specs=out_specs,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_s1_fwd_n{n}_bi{bi}{name_sfx}",
    )


@functools.lru_cache(maxsize=64)
def _cached_stage3_fwd_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eps32: float, fast_var: bool, has_drop: bool, drop_kind: str,
    residual_add: bool, interpret: bool,
    s2_n: int | None = None, reuse_ln_stats: bool = False,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    eff_s2_n = int(n if s2_n is None else s2_n)
    nb = n // bi
    dot_prec = _dot_prec(act_dtype)
    use_ln = bool(reuse_ln_stats)

    if use_ln:
        def kernel(z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, ln_ref, y_ref):
            y_ref[...] = _stage3_fwd_tile(
                z_ref[...], x_ref[...], ds_ref[...], wo_ref[...], wg_ref[...], vec_ref[...],
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop, drop_kind=drop_kind, residual_add=residual_add,
                dot_prec=dot_prec, c=c, bi=bi, n=n, ln_stats_in=ln_ref[...],
            )
    else:
        def kernel(z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, y_ref):
            y_ref[...] = _stage3_fwd_tile(
                z_ref[...], x_ref[...], ds_ref[...], wo_ref[...], wg_ref[...], vec_ref[...],
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop, drop_kind=drop_kind, residual_add=residual_add,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )

    c_mxu = _c_pad_mxu(c)
    in_specs = [
        pl.BlockSpec((c, bi, eff_s2_n), lambda ii: (0, ii, 0)),
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        _drop_block_spec(pl, drop_kind, bi, n, c, lambda ii: (ii, 0, 0)),
        pl.BlockSpec((c_mxu, c_mxu), lambda ii: (0, 0)),
        pl.BlockSpec((c_mxu, c_mxu), lambda ii: (0, 0)),
        pl.BlockSpec((8, c), lambda ii: (0, 0)),
    ]
    if use_ln:
        in_specs.append(pl.BlockSpec((2, bi, n), lambda ii: (0, ii, 0)))

    name_sfx = (
        (f"_c{c}" if c != TRIMUL_MOSAIC_CHANNELS else "")
        + (f"_p{eff_s2_n}" if eff_s2_n > n else "")
        + ("_ln" if use_ln else "")
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n, n, c), act_dtype),
        grid=(nb,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_s3_fwd_n{n}_bi{bi}{name_sfx}",
    )


def _resolve_bwd_sub_bi(bi: int, sub_bi: int | None) -> int:
    if sub_bi is not None:
        sb = int(sub_bi)
        if sb <= 0 or int(bi) % sb != 0:
            raise ValueError(f"Invalid sub_bi={sub_bi} for bi={bi}")
        return sb
    # 8-row sub-tile matches TPU (8, 128) sublane alignment and shrinks peak FP32
    # temporaries 4x at bi=32 (killing the 95 MiB register-allocator spill on N=640).
    if int(bi) > 8 and int(bi) % 8 == 0:
        return 8
    return int(bi)


@functools.lru_cache(maxsize=64)
def _cached_stage3_bwd_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eps32: float, fast_var: bool, has_drop: bool, drop_kind: str,
    residual_add: bool, num_cores: int, interpret: bool,
    sub_bi: int | None = None, s2_n: int | None = None, reuse_ln_stats: bool = False,
):
    """Activation-only Stage 3 Mosaic backward (returns ``(dz_t, dx_p1)`` only)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _ = num_cores  # parallel grid lets Mosaic shard natively across Megacore chips.
    eff_s2_n = int(n if s2_n is None else s2_n)
    pad_cols = eff_s2_n - int(n)
    nb = n // bi
    nb_pad = eff_s2_n // bi
    eff_sub = _resolve_bwd_sub_bi(bi, sub_bi)
    n_sub = bi // eff_sub
    dot_prec = _dot_prec(act_dtype)
    use_ln = bool(reuse_ln_stats)

    def _run_valid(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, ln_ref, dz_ref, dx_p1_ref):
        wo = wo_ref[...]
        wg = wg_ref[...]
        vec = vec_ref[...]
        if n_sub == 1:
            ln_in = ln_ref[...] if ln_ref is not None else None
            dz_t, dx_p1 = _stage3_bwd_act_tile(
                dy_ref[...], z_ref[...], x_ref[...], ds_ref[...], wo, wg, vec,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop, drop_kind=drop_kind, residual_add=residual_add,
                dot_prec=dot_prec, c=c, bi=bi, n=n, pad_cols=pad_cols, ln_stats_in=ln_in,
            )
            dz_ref[...] = dz_t
            dx_p1_ref[...] = dx_p1
        else:
            def _sub_body(s_idx, _):
                sl = pl.ds(s_idx * eff_sub, eff_sub)
                ds_s = ds_ref[sl] if drop_kind in ("full", "col") else ds_ref[...]
                ln_s = ln_ref[:, sl, :] if ln_ref is not None else None
                dz_t, dx_p1 = _stage3_bwd_act_tile(
                    dy_ref[sl], z_ref[:, sl, :], x_ref[sl], ds_s, wo, wg, vec,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                    has_drop=has_drop, drop_kind=drop_kind, residual_add=residual_add,
                    dot_prec=dot_prec, c=c, bi=eff_sub, n=n, pad_cols=pad_cols, ln_stats_in=ln_s,
                )
                dz_ref[:, sl, :] = dz_t
                dx_p1_ref[sl] = dx_p1
                return None

            jax.lax.fori_loop(0, n_sub, _sub_body, None)

    if pad_cols == 0 and not use_ln:
        def kernel(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, dz_ref, dx_p1_ref):
            _run_valid(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, None, dz_ref, dx_p1_ref)
    elif pad_cols == 0:
        def kernel(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, ln_ref, dz_ref, dx_p1_ref):
            _run_valid(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, ln_ref, dz_ref, dx_p1_ref)
    elif not use_ln:
        def kernel(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, dz_ref, dx_p1_ref):
            ii = pl.program_id(0)

            @pl.when(ii < nb)
            def _valid():
                _run_valid(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, None, dz_ref, dx_p1_ref)

            @pl.when(ii >= nb)
            def _zero():
                dz_ref[...] = jnp.zeros((c, bi, eff_s2_n), dtype=act_dtype)
                dx_p1_ref[...] = jnp.zeros((bi, n, c), dtype=act_dtype)
    else:
        def kernel(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, ln_ref, dz_ref, dx_p1_ref):
            ii = pl.program_id(0)

            @pl.when(ii < nb)
            def _valid():
                _run_valid(dy_ref, z_ref, x_ref, ds_ref, wo_ref, wg_ref, vec_ref, ln_ref, dz_ref, dx_p1_ref)

            @pl.when(ii >= nb)
            def _zero():
                dz_ref[...] = jnp.zeros((c, bi, eff_s2_n), dtype=act_dtype)
                dx_p1_ref[...] = jnp.zeros((bi, n, c), dtype=act_dtype)

    c_mxu = _c_pad_mxu(c)
    row_idx = (lambda ii: jnp.minimum(ii, nb - 1)) if pad_cols > 0 else (lambda ii: ii)
    in_specs = [
        pl.BlockSpec((bi, n, c), lambda ii: (row_idx(ii), 0, 0)),
        pl.BlockSpec((c, bi, eff_s2_n), lambda ii: (0, ii, 0)),
        pl.BlockSpec((bi, n, c), lambda ii: (row_idx(ii), 0, 0)),
        _drop_block_spec(pl, drop_kind, bi, n, c, lambda ii: (row_idx(ii), 0, 0)),
        pl.BlockSpec((c_mxu, c_mxu), lambda ii: (0, 0)),
        pl.BlockSpec((c_mxu, c_mxu), lambda ii: (0, 0)),
        pl.BlockSpec((8, c), lambda ii: (0, 0)),
    ]
    if use_ln:
        in_specs.append(pl.BlockSpec((2, bi, n), lambda ii: (0, row_idx(ii), 0)))

    name_sfx = (
        (f"_c{c}" if c != TRIMUL_MOSAIC_CHANNELS else "")
        + (f"_p{eff_s2_n}" if pad_cols > 0 else "")
        + ("_ln" if use_ln else "")
    )
    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((c, eff_s2_n, eff_s2_n), act_dtype),
            jax.ShapeDtypeStruct((eff_s2_n, n, c), act_dtype),
        ),
        grid=(nb_pad,),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec((c, bi, eff_s2_n), lambda ii: (0, ii, 0)),
            # Disjoint major-axis output window per ii (sliced [:n] outside pallas_call)
            # eliminates cross-core Megacore races under dimension_semantics=("parallel",).
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_s3_bwd_act_n{n}_bi{bi}{name_sfx}",
    )


@functools.lru_cache(maxsize=64)
def _cached_stage1_bwd_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eps32: float, fast_var: bool, has_mask: bool, num_cores: int, interpret: bool,
    sub_bi: int | None = None, s2_n: int | None = None, reuse_ln_stats: bool = False,
):
    """Activation-only Stage 1 Mosaic backward (returns ``dx_tot`` only)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    _ = num_cores  # parallel grid lets Mosaic shard natively across Megacore chips.
    eff_s2_n = int(n if s2_n is None else s2_n)
    nb = n // bi
    eff_sub = _resolve_bwd_sub_bi(bi, sub_bi)
    n_sub = bi // eff_sub
    dot_prec = _dot_prec(act_dtype)
    use_ln = bool(reuse_ln_stats)

    def _run(x_ref, m_ref, da_ref, db_ref, dx_p1_ref, wa_ref, wb_ref, vec_ref, ln_ref, dx_ref):
        wa = wa_ref[...]
        wb = wb_ref[...]
        vec = vec_ref[...]
        if n_sub == 1:
            ln_in = ln_ref[...] if ln_ref is not None else None
            dx_ref[...] = _stage1_bwd_act_tile(
                x_ref[...], m_ref[...], da_ref[...], db_ref[...], dx_p1_ref[...],
                wa, wb, vec,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_mask=has_mask, dot_prec=dot_prec, c=c, bi=bi, n=n, ln_stats_in=ln_in,
            )
        else:
            def _sub_body(s_idx, _):
                sl = pl.ds(s_idx * eff_sub, eff_sub)
                ln_s = ln_ref[:, sl, :] if ln_ref is not None else None
                dx_ref[sl] = _stage1_bwd_act_tile(
                    x_ref[sl], m_ref[sl], da_ref[:, sl, :], db_ref[:, sl, :], dx_p1_ref[sl],
                    wa, wb, vec,
                    act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                    has_mask=has_mask, dot_prec=dot_prec, c=c, bi=eff_sub, n=n, ln_stats_in=ln_s,
                )
                return None

            jax.lax.fori_loop(0, n_sub, _sub_body, None)

    if use_ln:
        def kernel(x_ref, m_ref, da_ref, db_ref, dx_p1_ref, wa_ref, wb_ref, vec_ref, ln_ref, dx_ref):
            _run(x_ref, m_ref, da_ref, db_ref, dx_p1_ref, wa_ref, wb_ref, vec_ref, ln_ref, dx_ref)
    else:
        def kernel(x_ref, m_ref, da_ref, db_ref, dx_p1_ref, wa_ref, wb_ref, vec_ref, dx_ref):
            _run(x_ref, m_ref, da_ref, db_ref, dx_p1_ref, wa_ref, wb_ref, vec_ref, None, dx_ref)

    c_mxu = _c_pad_mxu(c)
    in_specs = [
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((bi, n), lambda ii: (ii, 0)),
        pl.BlockSpec((c, bi, eff_s2_n), lambda ii: (0, ii, 0)),
        pl.BlockSpec((c, bi, eff_s2_n), lambda ii: (0, ii, 0)),
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((c_mxu, 2 * c), lambda ii: (0, 0)),
        pl.BlockSpec((c_mxu, 2 * c), lambda ii: (0, 0)),
        pl.BlockSpec((8, c), lambda ii: (0, 0)),
    ]
    if use_ln:
        in_specs.append(pl.BlockSpec((2, bi, n), lambda ii: (0, ii, 0)))

    name_sfx = (
        (f"_c{c}" if c != TRIMUL_MOSAIC_CHANNELS else "")
        + (f"_p{eff_s2_n}" if eff_s2_n > n else "")
        + ("_ln" if use_ln else "")
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n, n, c), act_dtype),
        grid=(nb,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_s1_bwd_act_n{n}_bi{bi}{name_sfx}",
    )


def pallas_trimul_3stage(
    x: jax.Array,
    w_pg4: jax.Array,
    b_pg4: jax.Array,
    ln_in_scale: jax.Array,
    ln_in_offset: jax.Array,
    ln_center_scale: jax.Array,
    ln_center_offset: jax.Array,
    w_out: jax.Array,
    b_out: jax.Array,
    w_g: jax.Array,
    b_g: jax.Array,
    *,
    pair_mask: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    equation: str = "ikc,jkc->ijc",
    residual_add: bool = False,
    eps: float = 1e-5,
    use_fast_variance: bool = False,
    interpret: bool | None = None,
    bi_fwd: int | None = None,
    bi_bwd: int | None = None,
    sub_bi_bwd: int | None = None,
    num_cores: int | None = None,
    vmem_bytes: int | None = None,
    s2_pad_n: int | None = None,
    reuse_ln_stats: bool | None = None,
    full_param_xla_max_n: int | None = None,
) -> jax.Array:
    """3-stage layout-native fused Mosaic TPU ``TriangleMultiplication``."""
    eq = _normalize_equation(equation)
    use_interp = resolve_interpret_mode(interpret)
    if not use_interp and not _tpu.tpu_jax_version_supported(jax_mod=jax)[0]:
        return _ref_trimul(
            x,
            w_pg4,
            b_pg4,
            ln_in_scale,
            ln_in_offset,
            ln_center_scale,
            ln_center_offset,
            w_out,
            b_out,
            w_g,
            b_g,
            pair_mask=pair_mask,
            drop_scale=drop_scale,
            equation=eq,
            residual_add=bool(residual_add),
            eps=float(eps),
            fast_var=bool(use_fast_variance),
        )
    n, c = int(x.shape[0]), int(x.shape[2])
    act_dtype = x.dtype
    eps32 = float(eps)
    fast_var = bool(use_fast_variance)
    res_add = bool(residual_add)
    use_ln = _trimul_reuse_ln_stats_enabled() if reuse_ln_stats is None else bool(reuse_ln_stats)

    elem_bytes = 2 if act_dtype == jnp.bfloat16 else 4
    (
        eff_bi_fwd, eff_bi_bwd, eff_sub_bwd, eff_s2_n, est_fwd, est_bwd,
        _, vlim, eff_cores, hw_mxu, hw_chip,
    ) = _plan_3stage_config(
        n, c, elem_bytes,
        bi_fwd=bi_fwd, bi_bwd=bi_bwd, sub_bi_bwd=sub_bi_bwd,
        num_cores=num_cores, vmem_bytes=vmem_bytes,
        drop_scale=drop_scale, s2_pad_n=s2_pad_n, reuse_ln_stats=use_ln,
    )
    if full_param_xla_max_n is None:
        from ariax_formers.tpu import _tpu_tuning

        eff_xla_max_n = _tpu_tuning.recommended_trimul_full_param_xla_max_n(
            chip_version=hw_chip, mxu_column_size=hw_mxu
        )
    else:
        eff_xla_max_n = int(full_param_xla_max_n)
    if est_fwd > vlim or est_bwd > vlim:
        raise ValueError(
            f"3stage TriMul N={n} (s2_n={eff_s2_n}, bi_fwd={eff_bi_fwd}, bi_bwd={eff_bi_bwd}, "
            f"sub_bi_bwd={eff_sub_bwd}, reuse_ln_stats={use_ln}) exceeds "
            f"vmem_limit={vlim / (1024 ** 2):.1f} MiB "
            f"(est fwd={est_fwd / (1024 ** 2):.2f} MiB, bwd={est_bwd / (1024 ** 2):.2f} MiB)"
        )

    mask_arg, has_mask, mask_is_bool = _canonicalize_mask(pair_mask, n, act_dtype)
    drop_arg, drop_kind = _canonicalize_drop_scale(drop_scale, n, c)
    has_drop = drop_kind != "none"
    compute_dmask = has_mask and not mask_is_bool
    dot_prec = _dot_prec(act_dtype)

    s1_fwd = _cached_stage1_fwd_call(
        n, c, eff_bi_fwd, vlim, act_dtype, eps32, fast_var, has_mask, use_interp,
        eff_s2_n, use_ln,
    )
    s3_fwd = _cached_stage3_fwd_call(
        n, c, eff_bi_fwd, vlim, act_dtype, eps32, fast_var, has_drop, drop_kind, res_add, use_interp,
        eff_s2_n, use_ln,
    )
    s3_bwd = _cached_stage3_bwd_call(
        n, c, eff_bi_bwd, vlim, act_dtype, eps32, fast_var, has_drop, drop_kind, res_add, eff_cores, use_interp,
        eff_sub_bwd, eff_s2_n, use_ln,
    )
    s1_bwd = _cached_stage1_bwd_call(
        n, c, eff_bi_bwd, vlim, act_dtype, eps32, fast_var, has_mask, eff_cores, use_interp,
        eff_sub_bwd, eff_s2_n, use_ln,
    )

    s2_use_fwd, s2_use_bwd = (
        pallas_trimul_s2_is_eligible(eff_s2_n, c, eq, vmem_bytes=vmem_bytes)
        if act_dtype == jnp.bfloat16
        else (False, False)
    )
    s2_bwd_m = (
        _cached_stage2_bwd_mosaic_call(
            eff_s2_n, c, DEFAULT_S2_MOSAIC_BC, vlim, act_dtype, eq, use_interp
        )
        if s2_use_bwd
        else None
    )
    s2_mxu_cfg = select_mxu_tile_config(
        eff_s2_n,
        c,
        chip_version=hw_chip,
        mxu_column_size=hw_mxu,
        vmem_bytes=vmem_bytes,
        elem_bytes=elem_bytes,
        s2_bc=DEFAULT_S2_MOSAIC_BC,
    )
    use_s2_mxu256 = (
        _trimul_s2_mxu256_enabled()
        and act_dtype == jnp.bfloat16
        and c == TRIMUL_MOSAIC_CHANNELS
        and bool(s2_mxu_cfg["use_mxu256"])
        and int(s2_mxu_cfg["est_tile_bytes"]) <= min(vlim, _V6E_MXU256_VMEM_BUDGET_BYTES)
    )
    if use_s2_mxu256:
        s2_fwd_m = _cached_stage2_fwd_tiled_mosaic_call(
            eff_s2_n,
            c,
            DEFAULT_S2_MOSAIC_BC,
            int(s2_mxu_cfg["bm"]),
            int(s2_mxu_cfg["bn"]),
            int(s2_mxu_cfg["bk"]),
            min(vlim, _V6E_MXU256_VMEM_BUDGET_BYTES),
            act_dtype,
            eq,
            use_interp,
        )
    else:
        s2_fwd_m = (
            _cached_stage2_fwd_mosaic_call(
                eff_s2_n, c, DEFAULT_S2_MOSAIC_BC, vlim, act_dtype, eq, use_interp
            )
            if s2_use_fwd
            else None
        )

    c_mxu = _c_pad_mxu(c)

    def _run_fwd(xx, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds):
        _bump_trimul_mosaic_stat("stage13_mosaic_calls")
        if c == 256:
            _bump_trimul_mosaic_stat("stage13_mosaic_c256_calls")
        if s2_fwd_m is not None:
            _bump_trimul_mosaic_stat("stage2_mosaic_calls")
        else:
            _bump_trimul_mosaic_stat("stage2_xla_calls")
        w_a, w_b = _split_w_pg4(wpg, act_dtype)
        w_a_k = _pad_mat_mxu(w_a, c_mxu, 2 * c) if c < c_mxu else w_a
        w_b_k = _pad_mat_mxu(w_b, c_mxu, 2 * c) if c < c_mxu else w_b
        wo_k = _pad_mat_mxu(wo.astype(act_dtype), c_mxu, c_mxu) if c < c_mxu else wo.astype(act_dtype)
        wg_k = _pad_mat_mxu(wg.astype(act_dtype), c_mxu, c_mxu) if c < c_mxu else wg.astype(act_dtype)
        vec1 = _pack_vec(bpg[:c], bpg[c : 2 * c], bpg[2 * c : 3 * c], bpg[3 * c : 4 * c], lis, lio)
        if use_ln:
            a_t, b_t, ln_stats = s1_fwd(xx, mk, w_a_k, w_b_k, vec1)
            if eff_s2_n > n:
                ln_stats = ln_stats[:, :n, :]
        else:
            a_t, b_t = s1_fwd(xx, mk, w_a_k, w_b_k, vec1)
            ln_stats = None
        z_raw = s2_fwd_m(a_t, b_t) if s2_fwd_m is not None else _contract_cf_fwd(a_t, b_t, eq, dot_prec)
        z_t = checkpoint_name(z_raw, "tpu_trimul_z")
        vec3 = _pack_vec(bo, bg, lcs, lco, lis, lio)
        if use_ln:
            y = s3_fwd(z_t, xx, ds, wo_k, wg_k, vec3, ln_stats)
        else:
            y = s3_fwd(z_t, xx, ds, wo_k, wg_k, vec3)
        return y, a_t, b_t, z_t, ln_stats, w_a, w_b, vec1, vec3

    def _run_xla_fwd(xx, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds):
        x_3d = xx.astype(jnp.float32)
        xhat, _, _ = _ln_stats_f32(x_3d, eps32, fast_var)
        x_ln = (xhat * lis.astype(jnp.float32) + lio.astype(jnp.float32)).astype(act_dtype)
        pg = (
            jnp.dot(x_ln, wpg.astype(act_dtype), precision=dot_prec, preferred_element_type=jnp.float32)
            + bpg.astype(jnp.float32)
        )
        p, g = pg[..., : 2 * c], pg[..., 2 * c :]
        ab = p * jax.nn.sigmoid(g)
        if has_mask:
            ab = ab * mk.astype(jnp.float32)[..., None]
        ab = ab.astype(act_dtype)
        a, b = ab[..., :c], ab[..., c:]
        z = jnp.einsum(eq, a, b, precision=dot_prec, preferred_element_type=jnp.float32).astype(act_dtype)
        zhat, _, _ = _ln_stats_f32(z.astype(jnp.float32), eps32, fast_var)
        z_ln = (zhat * lcs.astype(jnp.float32) + lco.astype(jnp.float32)).astype(act_dtype)
        proj_out = (
            jnp.dot(z_ln, wo.astype(act_dtype), precision=dot_prec, preferred_element_type=jnp.float32)
            + bo.astype(jnp.float32)
        )
        g_out = jax.nn.sigmoid(
            jnp.dot(x_ln, wg.astype(act_dtype), precision=dot_prec, preferred_element_type=jnp.float32)
            + bg.astype(jnp.float32)
        )
        delta = _round_pair_delta(proj_out * g_out, act_dtype)
        if has_drop:
            delta = delta * _unpack_drop_tile(ds, drop_kind)
        y_x = (delta + x_3d) if res_add else delta
        return y_x.astype(act_dtype)

    @functools.partial(jax.custom_vjp, nondiff_argnums=())
    def _op(xx, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds):
        y, *_ = _run_fwd(xx, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds)
        return y

    def _fwd(xx, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds):
        need_dx = bool(xx.perturbed)
        need_params = any(
            bool(p.perturbed) for p in (wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg)
        )
        need_dmask = bool(compute_dmask and mk.perturbed)
        perturbed_flags = tuple(
            bool(p.perturbed)
            for p in (xx, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds)
        )
        # When full-param dW is active at L <= 384 on v6e+, route directly to single-pass
        # XLA VJP (avoiding Mosaic Stage 1/3 launch overhead and duplicate dW recompute).
        # Inference and frozen-weight design (argnums=0) remain 100% on Pallas Mosaic.
        if (need_params or need_dmask) and n <= eff_xla_max_n:
            _bump_trimul_mosaic_stat("bwd_xla_route_calls")
            def _xla_diff(xx_, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_, mk_):
                return _run_xla_fwd(xx_, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_, mk_, ds.value)

            y, xla_vjp_fn = jax.vjp(
                _xla_diff, xx.value, wpg.value, bpg.value, lis.value, lio.value,
                lcs.value, lco.value, wo.value, bo.value, wg.value, bg.value, mk.value,
            )
            return y, (
                xx.value, mk.value, ds.value, None, None, None, None,
                None, None, wo.value, wg.value, None, None,
                bpg.value, lis.value, lio.value, lcs.value, lco.value, bo.value, bg.value,
                need_dx, need_params, need_dmask, perturbed_flags, xla_vjp_fn, True,
            )
        y, a_t, b_t, z_t, ln_stats, w_a, w_b, vec1, vec3 = _run_fwd(
            xx.value, wpg.value, bpg.value, lis.value, lio.value, lcs.value, lco.value,
            wo.value, bo.value, wg.value, bg.value, mk.value, ds.value,
        )
        return y, (
            xx.value, mk.value, ds.value, a_t, b_t, z_t, ln_stats,
            w_a, w_b, wo.value, wg.value, vec1, vec3,
            bpg.value, lis.value, lio.value, lcs.value, lco.value, bo.value, bg.value,
            need_dx, need_params, need_dmask, perturbed_flags, None, False,
        )

    w_pg4_aval = jax.core.ShapedArray(w_pg4.shape, w_pg4.dtype).to_tangent_aval()

    def _bwd(res, dy):
        (
            xx, mk, ds, a_t, b_t, z_t, ln_stats,
            w_a, w_b, wo, wg, vec1, vec3,
            bpg_v, lis_v, lio_v, lcs_v, lco_v, bo_v, bg_v,
            need_dx, need_params, need_dmask, pflags, xla_vjp_fn, use_xla_route,
        ) = res
        z_wpg = jax.custom_derivatives.SymbolicZero(w_pg4_aval)
        if isinstance(dy, jax.custom_derivatives.SymbolicZero):
            return (
                _sym_zero(xx), z_wpg, _sym_zero(bpg_v),
                _sym_zero(lis_v), _sym_zero(lio_v), _sym_zero(lcs_v), _sym_zero(lco_v),
                _sym_zero(wo), _sym_zero(bo_v), _sym_zero(wg), _sym_zero(bg_v),
                _sym_zero(mk), _sym_zero(ds),
            )
        if use_xla_route and xla_vjp_fn is not None:
            g_xx, g_wpg, g_bpg, g_lis, g_lio, g_lcs, g_lco, g_wo, g_bo, g_wg, g_bg, g_mk = xla_vjp_fn(
                dy.astype(act_dtype)
            )
            return (
                g_xx.astype(xx.dtype) if pflags[0] else _sym_zero(xx),
                g_wpg.astype(w_pg4.dtype) if pflags[1] else z_wpg,
                g_bpg.astype(b_pg4.dtype) if pflags[2] else _sym_zero(bpg_v),
                g_lis.astype(ln_in_scale.dtype) if pflags[3] else _sym_zero(lis_v),
                g_lio.astype(ln_in_offset.dtype) if pflags[4] else _sym_zero(lio_v),
                g_lcs.astype(ln_center_scale.dtype) if pflags[5] else _sym_zero(lcs_v),
                g_lco.astype(ln_center_offset.dtype) if pflags[6] else _sym_zero(lco_v),
                g_wo.astype(w_out.dtype) if pflags[7] else _sym_zero(wo),
                g_bo.astype(b_out.dtype) if pflags[8] else _sym_zero(bo_v),
                g_wg.astype(w_g.dtype) if pflags[9] else _sym_zero(wg),
                g_bg.astype(b_g.dtype) if pflags[10] else _sym_zero(bg_v),
                g_mk.astype(mk.dtype) if (need_dmask and not isinstance(g_mk, jax.custom_derivatives.SymbolicZero)) else _sym_zero(mk),
                _sym_zero(ds),
            )
        dy_a = dy.astype(act_dtype)
        wo_a = wo.astype(act_dtype)
        wg_a = wg.astype(act_dtype)

        # Frozen-weight design mode (argnums=0): strictly via activation-only Mosaic kernels.
        if not need_params and not need_dmask:
            if need_dx:
                _bump_trimul_mosaic_stat("bwd_act_mosaic_calls")
                w_a_k = _pad_mat_mxu(w_a, c_mxu, 2 * c) if c < c_mxu else w_a
                w_b_k = _pad_mat_mxu(w_b, c_mxu, 2 * c) if c < c_mxu else w_b
                wo_k = _pad_mat_mxu(wo_a, c_mxu, c_mxu) if c < c_mxu else wo_a
                wg_k = _pad_mat_mxu(wg_a, c_mxu, c_mxu) if c < c_mxu else wg_a
                if use_ln:
                    dz_t, dx_p1 = s3_bwd(dy_a, z_t, xx, ds, wo_k, wg_k, vec3, ln_stats)
                    if eff_s2_n > n:
                        dx_p1 = dx_p1[:n, :, :]
                    da_t, db_t = (
                        s2_bwd_m(dz_t, a_t, b_t)
                        if s2_bwd_m is not None
                        else _contract_cf_bwd(dz_t, a_t, b_t, eq, dot_prec)
                    )
                    dx_tot = s1_bwd(xx, mk, da_t, db_t, dx_p1, w_a_k, w_b_k, vec1, ln_stats)
                else:
                    dz_t, dx_p1 = s3_bwd(dy_a, z_t, xx, ds, wo_k, wg_k, vec3)
                    if eff_s2_n > n:
                        dx_p1 = dx_p1[:n, :, :]
                    da_t, db_t = (
                        s2_bwd_m(dz_t, a_t, b_t)
                        if s2_bwd_m is not None
                        else _contract_cf_bwd(dz_t, a_t, b_t, eq, dot_prec)
                    )
                    dx_tot = s1_bwd(xx, mk, da_t, db_t, dx_p1, w_a_k, w_b_k, vec1)
            else:
                dx_tot = _sym_zero(xx)
            return (
                dx_tot, z_wpg, _sym_zero(bpg_v),
                _sym_zero(lis_v), _sym_zero(lio_v), _sym_zero(lcs_v), _sym_zero(lco_v),
                _sym_zero(wo), _sym_zero(bo_v), _sym_zero(wg), _sym_zero(bg_v),
                _sym_zero(mk), _sym_zero(ds),
            )

        # Full-param / mask grad path for L > eff_xla_max_n: compute dx_from_g & dx_from_pg
        # from the same single-pass Stage 3 / Stage 1 contractions (no redundant s3_bwd/s1_bwd).
        dwo, dwg, dbo, dbg, dlcs, dlco, dlis_3, dlio_3, dz_3d, dx_from_g = _stage3_param_grads_jax(
            dy_a, z_t, xx, ds, wo_a, wg_a, vec3,
            act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
            has_drop=has_drop, drop_kind=drop_kind, dot_prec=dot_prec, c=c, n=n,
            ln_stats_in=ln_stats,
        )
        pad_cols = eff_s2_n - n
        dz_t_p = _pad_pair_to_s2_t(dz_3d, act_dtype, pad_cols, pad_rows=True)
        da_t, db_t = (
            s2_bwd_m(dz_t_p, a_t, b_t)
            if s2_bwd_m is not None
            else _contract_cf_bwd(dz_t_p, a_t, b_t, eq, dot_prec)
        )
        dwa, dwb, db_ap, db_bp, db_ag, db_bg, dlis_1, dlio_1, dmask_raw, dx_from_pg = (
            _stage1_param_and_mask_grads_jax(
                xx, mk, da_t, db_t, w_a, w_b, vec1,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_mask=has_mask, compute_dmask=need_dmask, dot_prec=dot_prec, c=c, n=n,
                ln_stats_in=ln_stats,
            )
        )
        if need_dx:
            dx_p1 = ((dx_from_g + dy_a.astype(jnp.float32)) if res_add else dx_from_g).astype(act_dtype)
            dx_tot = (dx_from_pg + dx_p1.astype(jnp.float32)).astype(xx.dtype)
        else:
            dx_tot = _sym_zero(xx)
        dw_pg4 = jnp.concatenate(
            [dwa[:, :c], dwb[:, :c], dwa[:, c:], dwb[:, c:]], axis=1
        ).astype(w_pg4.dtype)
        db_pg4 = jnp.concatenate([db_ap, db_bp, db_ag, db_bg], axis=0).astype(b_pg4.dtype)
        dlis = (dlis_3 + dlis_1).astype(ln_in_scale.dtype)
        dlio = (dlio_3 + dlio_1).astype(ln_in_offset.dtype)
        if need_dmask:
            dmask = dmask_raw
        else:
            dmask = _sym_zero(mk)
        return (
            dx_tot if pflags[0] else _sym_zero(xx),
            dw_pg4 if pflags[1] else z_wpg,
            db_pg4 if pflags[2] else _sym_zero(bpg_v),
            dlis if pflags[3] else _sym_zero(lis_v),
            dlio if pflags[4] else _sym_zero(lio_v),
            dlcs.astype(ln_center_scale.dtype) if pflags[5] else _sym_zero(lcs_v),
            dlco.astype(ln_center_offset.dtype) if pflags[6] else _sym_zero(lco_v),
            dwo.astype(w_out.dtype) if pflags[7] else _sym_zero(wo),
            dbo.astype(b_out.dtype) if pflags[8] else _sym_zero(bo_v),
            dwg.astype(w_g.dtype) if pflags[9] else _sym_zero(wg),
            dbg.astype(b_g.dtype) if pflags[10] else _sym_zero(bg_v),
            dmask,
            _sym_zero(ds),
        )

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    return _op(
        x, w_pg4, b_pg4, ln_in_scale, ln_in_offset,
        ln_center_scale, ln_center_offset, w_out, b_out, w_g, b_g,
        mask_arg, drop_arg,
    )


# ---------------------------------------------------------------------------
# Monolithic VMEM-resident TriMul (N <= 256, 2x pair_bytes forward HBM)
# ---------------------------------------------------------------------------

def _drop_slice_for_strip(ds_ref, drop_kind: str, i0: int, i1: int):
    if drop_kind == "full":
        return ds_ref[i0:i1]
    if drop_kind == "col":
        return ds_ref[i0:i1]
    return ds_ref[...]


@functools.lru_cache(maxsize=32)
def _cached_mono_fwd_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eq: str, eps32: float, fast_var: bool, has_mask: bool,
    has_drop: bool, drop_kind: str, residual_add: bool, interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_strips = n // bi
    dot_prec = _dot_prec(act_dtype)

    def kernel(x_ref, m_ref, ds_ref, wa_ref, wb_ref, wo_ref, wg_ref, vec1_ref, vec3_ref, y_ref, a_s, b_s):
        wa = wa_ref[...]
        wb = wb_ref[...]
        wo = wo_ref[...]
        wg = wg_ref[...]
        v1 = vec1_ref[...]
        v3 = vec3_ref[...]

        # Step 1: LN_in + split-256 PG4 + mask + XLU transpose -> resident a_s, b_s [C, N, N].
        # Use lax.fori_loop so Mosaic never overlaps unrolled strip live ranges / spills VMEM.
        def _step1_body(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            a_t, b_t = _stage1_fwd_tile(
                x_ref[sl], m_ref[sl], wa, wb, v1,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            a_s[:, sl, :] = a_t
            b_s[:, sl, :] = b_t
            return None

        jax.lax.fori_loop(0, n_strips, _step1_body, None)

        # Step 2: 100% VMEM-resident [C, N, N] contraction, 4-way unrolled per loop step
        # to keep both v6e 256x256 MXUs (and all 4 v5e/v5p MXUs) fed concurrently.
        if c % 4 == 0:
            def _contract_body4(grp, _):
                ch = grp * 4
                a0, b0 = a_s[ch], b_s[ch]
                a1, b1 = a_s[ch + 1], b_s[ch + 1]
                a2, b2 = a_s[ch + 2], b_s[ch + 2]
                a3, b3 = a_s[ch + 3], b_s[ch + 3]
                z0 = _contract_2d_fwd(a0, b0, eq, dot_prec).astype(act_dtype)
                z1 = _contract_2d_fwd(a1, b1, eq, dot_prec).astype(act_dtype)
                z2 = _contract_2d_fwd(a2, b2, eq, dot_prec).astype(act_dtype)
                z3 = _contract_2d_fwd(a3, b3, eq, dot_prec).astype(act_dtype)
                a_s[ch] = z0
                a_s[ch + 1] = z1
                a_s[ch + 2] = z2
                a_s[ch + 3] = z3
                return None

            jax.lax.fori_loop(0, c // 4, _contract_body4, None)
        else:
            def _contract_body(ch, _):
                zc = _contract_2d_fwd(a_s[ch], b_s[ch], eq, dot_prec).astype(act_dtype)
                a_s[ch] = zc
                return None

            jax.lax.fori_loop(0, c, _contract_body, None)

        # Step 3: XLU transpose + CenterLN + OutProj + recomputed LN_in/Gate + drop + residual -> y_ref.
        def _step3_body(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            ds_strip = ds_ref[sl] if drop_kind in ("full", "col") else ds_ref[...]
            y_ref[sl] = _stage3_fwd_tile(
                a_s[:, sl, :], x_ref[sl], ds_strip, wo, wg, v3,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop, drop_kind=drop_kind, residual_add=residual_add,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            return None

        jax.lax.fori_loop(0, n_strips, _step3_body, None)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n, n, c), act_dtype),
        grid=(1,),
        in_specs=[
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            pl.BlockSpec((n, n), lambda _: (0, 0)),
            _drop_block_spec(pl, drop_kind, n, n, c, lambda _: (0, 0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
        ],
        out_specs=pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
        scratch_shapes=[
            pltpu.VMEM((c, n, n), act_dtype),
            pltpu.VMEM((c, n, n), act_dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_mono_fwd_n{n}_bi{bi}",
    )


def _trimul_fwd_interm_jax(
    xx, mk, w_a, w_b, vec1,
    *, eq: str, act_dtype, eps32: float, fast_var: bool, has_mask: bool, dot_prec, c: int, n: int,
):
    """Pure-JAX forward intermediates ``(a_t, b_t, z_t)`` for DCE-able param grads."""
    nn = n * n
    xhat, _, _ = _ln_stats_f32(xx.astype(jnp.float32), eps32, fast_var)
    x_ln_2d = (xhat * vec1[4:5][None, :, :] + vec1[5:6][None, :, :]).astype(act_dtype).reshape((nn, c))
    m_3d = mk.astype(jnp.float32)[..., None] if has_mask else None

    pg_a = jnp.dot(x_ln_2d, w_a, precision=dot_prec, preferred_element_type=jnp.float32)
    a_3d = (pg_a[:, :c] + vec1[0:1]).reshape((n, n, c)) * jax.nn.sigmoid((pg_a[:, c:] + vec1[2:3]).reshape((n, n, c)))
    if m_3d is not None:
        a_3d = a_3d * m_3d
    a_t = jnp.transpose(a_3d.astype(act_dtype), (2, 0, 1))

    pg_b = jnp.dot(x_ln_2d, w_b, precision=dot_prec, preferred_element_type=jnp.float32)
    b_3d = (pg_b[:, :c] + vec1[1:2]).reshape((n, n, c)) * jax.nn.sigmoid((pg_b[:, c:] + vec1[3:4]).reshape((n, n, c)))
    if m_3d is not None:
        b_3d = b_3d * m_3d
    b_t = jnp.transpose(b_3d.astype(act_dtype), (2, 0, 1))

    z_t = _contract_cf_fwd(a_t, b_t, eq, dot_prec)
    return a_t, b_t, z_t


def _unpack_drop_full_jax(ds_arr: jax.Array, drop_kind: str) -> jax.Array:
    """Broadcast canonicalized ``drop_scale`` to ``(N, N, C)`` in pure JAX."""
    arr = ds_arr.astype(jnp.float32)
    if drop_kind == "chan":
        return arr[None, :, :]
    if drop_kind == "col":
        return arr[:, None, :]
    return arr


@functools.lru_cache(maxsize=32)
def _cached_mono_fwd_pb_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eq: str, eps32: float, fast_var: bool, has_mask: bool,
    has_pre_drop: bool, pre_drop_kind: str,
    has_drop: bool, drop_kind: str, residual_add: bool, interpret: bool,
):
    """Monolithic forward with fused input ``PairBoundary`` (``x_mid = x + pre_drop * pre_delta``)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_strips = n // bi
    dot_prec = _dot_prec(act_dtype)

    def kernel(
        x_ref, pd_ref, pds_ref, m_ref, ds_ref,
        wa_ref, wb_ref, wo_ref, wg_ref, vec1_ref, vec3_ref,
        y_ref, xmid_ref, a_s, b_s,
    ):
        wa = wa_ref[...]
        wb = wb_ref[...]
        wo = wo_ref[...]
        wg = wg_ref[...]
        v1 = vec1_ref[...]
        v3 = vec3_ref[...]

        def _step1_body(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            x_s = x_ref[sl].astype(jnp.float32)
            pd_s = pd_ref[sl].astype(act_dtype).astype(jnp.float32)
            if has_pre_drop:
                pds_s = pds_ref[sl] if pre_drop_kind in ("full", "col") else pds_ref[...]
                pd_s = pd_s * _unpack_drop_tile(pds_s, pre_drop_kind)
            x_mid = (x_s + pd_s).astype(act_dtype)
            xmid_ref[sl] = x_mid
            a_t, b_t = _stage1_fwd_tile(
                x_mid, m_ref[sl], wa, wb, v1,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            a_s[:, sl, :] = a_t
            b_s[:, sl, :] = b_t
            return None

        jax.lax.fori_loop(0, n_strips, _step1_body, None)

        if c % 4 == 0:
            def _contract_body4(grp, _):
                ch = grp * 4
                z0 = _contract_2d_fwd(a_s[ch], b_s[ch], eq, dot_prec).astype(act_dtype)
                z1 = _contract_2d_fwd(a_s[ch + 1], b_s[ch + 1], eq, dot_prec).astype(act_dtype)
                z2 = _contract_2d_fwd(a_s[ch + 2], b_s[ch + 2], eq, dot_prec).astype(act_dtype)
                z3 = _contract_2d_fwd(a_s[ch + 3], b_s[ch + 3], eq, dot_prec).astype(act_dtype)
                a_s[ch] = z0
                a_s[ch + 1] = z1
                a_s[ch + 2] = z2
                a_s[ch + 3] = z3
                return None

            jax.lax.fori_loop(0, c // 4, _contract_body4, None)
        else:
            def _contract_body(ch, _):
                a_s[ch] = _contract_2d_fwd(a_s[ch], b_s[ch], eq, dot_prec).astype(act_dtype)
                return None

            jax.lax.fori_loop(0, c, _contract_body, None)

        def _step3_body(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            ds_strip = ds_ref[sl] if drop_kind in ("full", "col") else ds_ref[...]
            y_ref[sl] = _stage3_fwd_tile(
                a_s[:, sl, :], xmid_ref[sl], ds_strip, wo, wg, v3,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop, drop_kind=drop_kind, residual_add=residual_add,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            return None

        jax.lax.fori_loop(0, n_strips, _step3_body, None)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n, n, c), act_dtype),
            jax.ShapeDtypeStruct((n, n, c), act_dtype),
        ),
        grid=(1,),
        in_specs=[
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            _drop_block_spec(pl, pre_drop_kind, n, n, c, lambda _: (0, 0, 0)),
            pl.BlockSpec((n, n), lambda _: (0, 0)),
            _drop_block_spec(pl, drop_kind, n, n, c, lambda _: (0, 0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((c, n, n), act_dtype),
            pltpu.VMEM((c, n, n), act_dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_mono_fwd_pb_n{n}_bi{bi}",
    )


@functools.lru_cache(maxsize=32)
def _cached_mono_bwd_full_call(
    n: int, c: int, bi: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eq: str, eps32: float, fast_var: bool,
    has_mask: bool, has_drop: bool, drop_kind: str,
    residual_add: bool, interpret: bool,
):
    """Activation-only zero-recompute VMEM-resident backward holding ``a_s, b_s, z_s``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_strips = n // bi
    dot_prec = _dot_prec(act_dtype)

    def kernel(
        x_ref, m_ref, dy_ref, ds_ref, wa_ref, wb_ref, wo_ref, wg_ref, vec1_ref, vec3_ref,
        dx_ref, a_s, b_s, z_s,
    ):
        wa = wa_ref[...]
        wb = wb_ref[...]
        wo = wo_ref[...]
        wg = wg_ref[...]
        v1 = vec1_ref[...]
        v3 = vec3_ref[...]

        # Step 1: recompute a_s, b_s in VMEM (lax.fori_loop prevents cross-strip VMEM spills).
        def _bwd_step1(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            a_t, b_t = _stage1_fwd_tile(
                x_ref[sl], m_ref[sl], wa, wb, v1,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var, has_mask=has_mask,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            a_s[:, sl, :] = a_t
            b_s[:, sl, :] = b_t
            return None

        jax.lax.fori_loop(0, n_strips, _bwd_step1, None)

        # Step 2: compute z_s = contract(a_s, b_s), 4-way unrolled to saturate dual MXUs.
        if c % 4 == 0:
            def _fwd_contract4(grp, _):
                ch = grp * 4
                z0 = _contract_2d_fwd(a_s[ch], b_s[ch], eq, dot_prec).astype(act_dtype)
                z1 = _contract_2d_fwd(a_s[ch + 1], b_s[ch + 1], eq, dot_prec).astype(act_dtype)
                z2 = _contract_2d_fwd(a_s[ch + 2], b_s[ch + 2], eq, dot_prec).astype(act_dtype)
                z3 = _contract_2d_fwd(a_s[ch + 3], b_s[ch + 3], eq, dot_prec).astype(act_dtype)
                z_s[ch] = z0
                z_s[ch + 1] = z1
                z_s[ch + 2] = z2
                z_s[ch + 3] = z3
                return None

            jax.lax.fori_loop(0, c // 4, _fwd_contract4, None)
        else:
            def _fwd_contract(ch, _):
                z_s[ch] = _contract_2d_fwd(a_s[ch], b_s[ch], eq, dot_prec).astype(act_dtype)
                return None

            jax.lax.fori_loop(0, c, _fwd_contract, None)

        # Step 3: activation-only Stage 3 bwd; overwrite z_s with dz and store dx_part1 into dx_ref.
        def _bwd_step3(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            ds_strip = ds_ref[sl] if drop_kind in ("full", "col") else ds_ref[...]
            dz_t, dx_p1 = _stage3_bwd_act_tile(
                dy_ref[sl], z_s[:, sl, :], x_ref[sl], ds_strip, wo, wg, v3,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_drop=has_drop, drop_kind=drop_kind, residual_add=residual_add,
                dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            z_s[:, sl, :] = dz_t
            dx_ref[sl] = dx_p1
            return None

        jax.lax.fori_loop(0, n_strips, _bwd_step3, None)

        # Step 4: Stage 2 bwd; overwrite a_s, b_s in-place with da, db (4-way unrolled).
        if c % 4 == 0:
            def _bwd_contract4(grp, _):
                ch = grp * 4
                da0, db0 = _contract_2d_bwd(z_s[ch], a_s[ch], b_s[ch], eq, dot_prec)
                da1, db1 = _contract_2d_bwd(z_s[ch + 1], a_s[ch + 1], b_s[ch + 1], eq, dot_prec)
                da2, db2 = _contract_2d_bwd(z_s[ch + 2], a_s[ch + 2], b_s[ch + 2], eq, dot_prec)
                da3, db3 = _contract_2d_bwd(z_s[ch + 3], a_s[ch + 3], b_s[ch + 3], eq, dot_prec)
                a_s[ch] = da0.astype(act_dtype)
                b_s[ch] = db0.astype(act_dtype)
                a_s[ch + 1] = da1.astype(act_dtype)
                b_s[ch + 1] = db1.astype(act_dtype)
                a_s[ch + 2] = da2.astype(act_dtype)
                b_s[ch + 2] = db2.astype(act_dtype)
                a_s[ch + 3] = da3.astype(act_dtype)
                b_s[ch + 3] = db3.astype(act_dtype)
                return None

            jax.lax.fori_loop(0, c // 4, _bwd_contract4, None)
        else:
            def _bwd_contract(ch, _):
                dac, dbc = _contract_2d_bwd(z_s[ch], a_s[ch], b_s[ch], eq, dot_prec)
                a_s[ch] = dac.astype(act_dtype)
                b_s[ch] = dbc.astype(act_dtype)
                return None

            jax.lax.fori_loop(0, c, _bwd_contract, None)

        # Step 5: activation-only Stage 1 bwd; add dx_from_pg into dx_ref.
        def _bwd_step5(s_idx, _):
            sl = pl.ds(s_idx * bi, bi)
            dx_ref[sl] = _stage1_bwd_act_tile(
                x_ref[sl], m_ref[sl], a_s[:, sl, :], b_s[:, sl, :],
                dx_ref[sl], wa, wb, v1,
                act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_mask=has_mask, dot_prec=dot_prec, c=c, bi=bi, n=n,
            )
            return None

        jax.lax.fori_loop(0, n_strips, _bwd_step5, None)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n, n, c), act_dtype),
        grid=(1,),
        in_specs=[
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            pl.BlockSpec((n, n), lambda _: (0, 0)),
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            _drop_block_spec(pl, drop_kind, n, n, c, lambda _: (0, 0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
        ],
        out_specs=pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
        scratch_shapes=[
            pltpu.VMEM((c, n, n), act_dtype),
            pltpu.VMEM((c, n, n), act_dtype),
            pltpu.VMEM((c, n, n), act_dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_mono_bwd_act_full_n{n}_bi{bi}",
    )


@functools.lru_cache(maxsize=32)
def _cached_mono_bwd_streaming_call(
    n: int, c: int, bi: int, c_blk: int, vmem_limit_bytes: int, act_dtype: jnp.dtype,
    eq: str, eps32: float, fast_var: bool,
    has_mask: bool, has_drop: bool, drop_kind: str,
    residual_add: bool, interpret: bool,
):
    """Activation-only channel-blocked (``c_blk=16``) VMEM-resident backward."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n_strips = n // bi
    n_cb = c // c_blk
    dot_prec = _dot_prec(act_dtype)
    inv_c = 1.0 / float(c)

    def _compute_abz_cb(x_ref, m_ref, wa, wb, v1, cs, ce, a_cb, b_cb, z_cb):
        for s_idx in range(n_strips):
            i0 = s_idx * bi
            i1 = i0 + bi
            x_3d = x_ref[i0:i1].astype(jnp.float32)
            xhat, _, _ = _ln_stats_f32(x_3d, eps32, fast_var)
            x_ln_2d = (
                xhat * v1[4:5][None, :, :] + v1[5:6][None, :, :]
            ).astype(act_dtype).reshape((bi * n, c))
            m_3d = m_ref[i0:i1].astype(jnp.float32)[..., None] if has_mask else None

            pa = (jnp.dot(x_ln_2d, wa[:, cs:ce], precision=dot_prec, preferred_element_type=jnp.float32) + v1[0:1, cs:ce]).reshape((bi, n, c_blk))
            sa = jax.nn.sigmoid((jnp.dot(x_ln_2d, wa[:, c + cs : c + ce], precision=dot_prec, preferred_element_type=jnp.float32) + v1[2:3, cs:ce]).reshape((bi, n, c_blk)))
            ac = pa * sa * m_3d if m_3d is not None else pa * sa
            a_cb[:, i0:i1, :] = jnp.transpose(ac.astype(act_dtype), (2, 0, 1))

            pb = (jnp.dot(x_ln_2d, wb[:, cs:ce], precision=dot_prec, preferred_element_type=jnp.float32) + v1[1:2, cs:ce]).reshape((bi, n, c_blk))
            sb = jax.nn.sigmoid((jnp.dot(x_ln_2d, wb[:, c + cs : c + ce], precision=dot_prec, preferred_element_type=jnp.float32) + v1[3:4, cs:ce]).reshape((bi, n, c_blk)))
            bc = pb * sb * m_3d if m_3d is not None else pb * sb
            b_cb[:, i0:i1, :] = jnp.transpose(bc.astype(act_dtype), (2, 0, 1))

        def _c_body(lc, _):
            z_cb[lc] = _contract_2d_fwd(a_cb[lc], b_cb[lc], eq, dot_prec).astype(act_dtype)
            return None

        jax.lax.fori_loop(0, c_blk, _c_body, None)

    def kernel(
        x_ref, m_ref, dy_ref, ds_ref, wa_ref, wb_ref, wo_ref, wg_ref, vec1_ref, vec3_ref,
        dx_ref, a_cb, b_cb, z_cb, da_cb, db_cb, dpo_s, sum_z_ref, sum_z2_ref, c1_ref, c2_ref,
    ):
        wa = wa_ref[...]
        wb = wb_ref[...]
        wo = wo_ref[...]
        wg = wg_ref[...]
        v1 = vec1_ref[...]
        v3 = vec3_ref[...]
        ln_c_s = v3[2:3]
        ln_c_o = v3[3:4]
        ln_i_s = v3[4:5]
        ln_i_o = v3[5:6]

        wo_f = wo.astype(jnp.float32)
        wo_s_f = ln_c_s.T * wo_f
        w_s_sum = jnp.sum(wo_s_f, axis=0, keepdims=True)
        b_eff = jnp.dot(ln_c_o, wo_f, precision=jax.lax.Precision.HIGHEST) + v3[0:1]

        # Pass 1: accumulate sum_z, sum_z2 (for fast_var), and zw_raw into dx_ref.
        sum_z_ref[...] = jnp.zeros((n, n), dtype=jnp.float32)
        sum_z2_ref[...] = jnp.zeros((n, n), dtype=jnp.float32)
        dx_ref[...] = jnp.zeros((n, n, c), dtype=act_dtype)
        for cb in range(n_cb):
            cs = cb * c_blk
            ce = cs + c_blk
            _compute_abz_cb(x_ref, m_ref, wa, wb, v1, cs, ce, a_cb, b_cb, z_cb)
            wo_sc = wo_s_f[cs:ce, :].astype(act_dtype)
            for s_idx in range(n_strips):
                i0 = s_idx * bi
                i1 = i0 + bi
                z_strip = jnp.transpose(z_cb[:, i0:i1, :], (1, 2, 0))
                zf = z_strip.astype(jnp.float32)
                sum_z_ref[i0:i1] = sum_z_ref[i0:i1] + jnp.sum(zf, axis=-1)
                if fast_var:
                    sum_z2_ref[i0:i1] = sum_z2_ref[i0:i1] + jnp.sum(zf * zf, axis=-1)
                zw_add = jnp.dot(
                    z_strip.reshape((bi * n, c_blk)), wo_sc,
                    precision=dot_prec, preferred_element_type=jnp.float32,
                ).reshape((bi, n, c))
                dx_ref[i0:i1] = (dx_ref[i0:i1].astype(jnp.float32) + zw_add).astype(act_dtype)

        mean_z_all = sum_z_ref[...] * inv_c
        if fast_var:
            raw_var_z = sum_z2_ref[...] * inv_c - mean_z_all * mean_z_all
            var_z = jnp.maximum(raw_var_z, 0.0)
            dv_mask_z = (raw_var_z > 0.0).astype(jnp.float32)
            sum_z_ref[...] = mean_z_all
            sum_z2_ref[...] = jax.lax.rsqrt(var_z + eps32)
            c1_ref[...] = dv_mask_z
        else:
            sum_z_ref[...] = mean_z_all
            sum_z2_ref[...] = jnp.zeros((n, n), dtype=jnp.float32)
            for cb in range(n_cb):
                cs = cb * c_blk
                ce = cs + c_blk
                _compute_abz_cb(x_ref, m_ref, wa, wb, v1, cs, ce, a_cb, b_cb, z_cb)
                for s_idx in range(n_strips):
                    i0 = s_idx * bi
                    i1 = i0 + bi
                    diff_s = jnp.transpose(z_cb[:, i0:i1, :], (1, 2, 0)).astype(jnp.float32) - sum_z_ref[i0:i1][:, :, None]
                    sum_z2_ref[i0:i1] = sum_z2_ref[i0:i1] + jnp.sum(diff_s * diff_s, axis=-1)
            sum_z2_ref[...] = jax.lax.rsqrt(sum_z2_ref[...] * inv_c + eps32)
            c1_ref[...] = jnp.ones((n, n), dtype=jnp.float32)

        # Compute proj_out, g_out, d_proj_out (saved in dpo_s), and d_xln_1 (in dx_ref).
        for s_idx in range(n_strips):
            i0 = s_idx * bi
            i1 = i0 + bi
            mz_s = sum_z_ref[i0:i1][:, :, None]
            rz_s = sum_z2_ref[i0:i1][:, :, None]
            zw_s = dx_ref[i0:i1].astype(jnp.float32)
            proj_out = (zw_s - mz_s * w_s_sum[None, :, :]) * rz_s + b_eff[None, :, :]

            x_3d = x_ref[i0:i1].astype(jnp.float32)
            xhat, _, _ = _ln_stats_f32(x_3d, eps32, fast_var)
            x_ln_2d = (xhat * ln_i_s[None, :, :] + ln_i_o[None, :, :]).astype(act_dtype).reshape((bi * n, c))
            g_out = jax.nn.sigmoid(
                (jnp.dot(x_ln_2d, wg, precision=dot_prec, preferred_element_type=jnp.float32) + v3[1:2]).reshape((bi, n, c))
            )

            dy_s = dy_ref[i0:i1].astype(jnp.float32)
            ds_strip = _drop_slice_for_strip(ds_ref, drop_kind, i0, i1)
            d_delta = dy_s * _unpack_drop_tile(ds_strip, drop_kind) if has_drop else dy_s
            dpo_act = (d_delta * g_out).reshape((bi * n, c)).astype(act_dtype)
            dgp_act = (d_delta * proj_out * g_out * (1.0 - g_out)).reshape((bi * n, c)).astype(act_dtype)

            dpo_s[i0:i1] = dpo_act.reshape((bi, n, c))
            d_xln_1 = jnp.dot(dgp_act, wg.T, precision=dot_prec, preferred_element_type=jnp.float32).reshape((bi, n, c))
            dx_ref[i0:i1] = d_xln_1.astype(act_dtype)

        dv_mask_saved = c1_ref[...] if fast_var else None
        c1_ref[...] = jnp.zeros((n, n), dtype=jnp.float32)
        c2_ref[...] = jnp.zeros((n, n), dtype=jnp.float32)

        # Pass 2: compute CenterLN moments c1, c2 (no dW_out/dLN_c reductions).
        for cb in range(n_cb):
            cs = cb * c_blk
            ce = cs + c_blk
            _compute_abz_cb(x_ref, m_ref, wa, wb, v1, cs, ce, a_cb, b_cb, z_cb)
            wo_cb = wo[cs:ce, :]
            s_cb = ln_c_s[:, cs:ce]
            for s_idx in range(n_strips):
                i0 = s_idx * bi
                i1 = i0 + bi
                z_s = jnp.transpose(z_cb[:, i0:i1, :], (1, 2, 0)).astype(jnp.float32)
                zhat_s = (z_s - sum_z_ref[i0:i1][:, :, None]) * sum_z2_ref[i0:i1][:, :, None]
                dpo_s_2d = dpo_s[i0:i1].reshape((bi * n, c))
                d_zln_s = jnp.dot(dpo_s_2d, wo_cb.T, precision=dot_prec, preferred_element_type=jnp.float32).reshape((bi, n, c_blk))
                g_cb = d_zln_s * s_cb[None, :, :]
                c1_ref[i0:i1] = c1_ref[i0:i1] + jnp.sum(g_cb, axis=-1) * inv_c
                c2_ref[i0:i1] = c2_ref[i0:i1] + jnp.sum(g_cb * zhat_s, axis=-1) * inv_c
        if fast_var and dv_mask_saved is not None:
            c2_ref[...] = c2_ref[...] * dv_mask_saved

        # Pass 3: compute dz_cb, da_cb, db_cb, and accumulate d_xln_2 into dx_ref (no param/mask grads).
        for cb in range(n_cb):
            cs = cb * c_blk
            ce = cs + c_blk
            _compute_abz_cb(x_ref, m_ref, wa, wb, v1, cs, ce, a_cb, b_cb, z_cb)
            wo_cb = wo[cs:ce, :]
            s_cb = ln_c_s[:, cs:ce]
            for s_idx in range(n_strips):
                i0 = s_idx * bi
                i1 = i0 + bi
                z_s = jnp.transpose(z_cb[:, i0:i1, :], (1, 2, 0)).astype(jnp.float32)
                rz_s = sum_z2_ref[i0:i1][:, :, None]
                zhat_s = (z_s - sum_z_ref[i0:i1][:, :, None]) * rz_s
                dpo_s_2d = dpo_s[i0:i1].reshape((bi * n, c))
                d_zln_s = jnp.dot(dpo_s_2d, wo_cb.T, precision=dot_prec, preferred_element_type=jnp.float32).reshape((bi, n, c_blk))
                dz_s = (d_zln_s * s_cb[None, :, :] - c1_ref[i0:i1][:, :, None] - zhat_s * c2_ref[i0:i1][:, :, None]) * rz_s
                z_cb[:, i0:i1, :] = jnp.transpose(dz_s.astype(act_dtype), (2, 0, 1))

            def _bwd_c_body(lc, _):
                dac, dbc = _contract_2d_bwd(z_cb[lc], a_cb[lc], b_cb[lc], eq, dot_prec)
                da_cb[lc] = dac.astype(act_dtype)
                db_cb[lc] = dbc.astype(act_dtype)
                return None

            jax.lax.fori_loop(0, c_blk, _bwd_c_body, None)

            w_ap_cb = wa[:, cs:ce]
            w_ag_cb = wa[:, c + cs : c + ce]
            w_bp_cb = wb[:, cs:ce]
            w_bg_cb = wb[:, c + cs : c + ce]
            for s_idx in range(n_strips):
                i0 = s_idx * bi
                i1 = i0 + bi
                x_3d = x_ref[i0:i1].astype(jnp.float32)
                xhat, _, _ = _ln_stats_f32(x_3d, eps32, fast_var)
                x_ln_2d = (xhat * v1[4:5][None, :, :] + v1[5:6][None, :, :]).astype(act_dtype).reshape((bi * n, c))
                m_3d = m_ref[i0:i1].astype(jnp.float32)[..., None] if has_mask else None

                pa = (jnp.dot(x_ln_2d, w_ap_cb, precision=dot_prec, preferred_element_type=jnp.float32) + v1[0:1, cs:ce]).reshape((bi, n, c_blk))
                sa = jax.nn.sigmoid((jnp.dot(x_ln_2d, w_ag_cb, precision=dot_prec, preferred_element_type=jnp.float32) + v1[2:3, cs:ce]).reshape((bi, n, c_blk)))
                da_s = jnp.transpose(da_cb[:, i0:i1, :], (1, 2, 0)).astype(jnp.float32)
                dpa = da_s * sa * m_3d if m_3d is not None else da_s * sa
                dga = da_s * pa * (m_3d if m_3d is not None else 1.0) * sa * (1.0 - sa)
                dpa_act = dpa.reshape((bi * n, c_blk)).astype(act_dtype)
                dga_act = dga.reshape((bi * n, c_blk)).astype(act_dtype)
                dxln_add = (
                    jnp.dot(dpa_act, w_ap_cb.T, precision=dot_prec, preferred_element_type=jnp.float32)
                    + jnp.dot(dga_act, w_ag_cb.T, precision=dot_prec, preferred_element_type=jnp.float32)
                )

                pb = (jnp.dot(x_ln_2d, w_bp_cb, precision=dot_prec, preferred_element_type=jnp.float32) + v1[1:2, cs:ce]).reshape((bi, n, c_blk))
                sb = jax.nn.sigmoid((jnp.dot(x_ln_2d, w_bg_cb, precision=dot_prec, preferred_element_type=jnp.float32) + v1[3:4, cs:ce]).reshape((bi, n, c_blk)))
                db_s = jnp.transpose(db_cb[:, i0:i1, :], (1, 2, 0)).astype(jnp.float32)
                dpb = db_s * sb * m_3d if m_3d is not None else db_s * sb
                dgb = db_s * pb * (m_3d if m_3d is not None else 1.0) * sb * (1.0 - sb)
                dpb_act = dpb.reshape((bi * n, c_blk)).astype(act_dtype)
                dgb_act = dgb.reshape((bi * n, c_blk)).astype(act_dtype)
                dxln_add = dxln_add + (
                    jnp.dot(dpb_act, w_bp_cb.T, precision=dot_prec, preferred_element_type=jnp.float32)
                    + jnp.dot(dgb_act, w_bg_cb.T, precision=dot_prec, preferred_element_type=jnp.float32)
                )
                dx_ref[i0:i1] = (dx_ref[i0:i1].astype(jnp.float32) + dxln_add.reshape((bi, n, c))).astype(act_dtype)

        # Final strip pass: LN_in_bwd(d_xln_1 + d_xln_2) + optional dy residual.
        for s_idx in range(n_strips):
            i0 = s_idx * bi
            i1 = i0 + bi
            x_3d = x_ref[i0:i1].astype(jnp.float32)
            xhat, x_rstd, x_dvmask = _ln_stats_f32(x_3d, eps32, fast_var)
            d_xln_tot = dx_ref[i0:i1].astype(jnp.float32)
            dx_from_ln = _ln_bwd_act_core_f32(d_xln_tot, xhat, x_rstd, x_dvmask, ln_i_s)
            if residual_add:
                dx_from_ln = dx_from_ln + dy_ref[i0:i1].astype(jnp.float32)
            dx_ref[i0:i1] = dx_from_ln.astype(act_dtype)

    scratch = [
        pltpu.VMEM((c_blk, n, n), act_dtype),
        pltpu.VMEM((c_blk, n, n), act_dtype),
        pltpu.VMEM((c_blk, n, n), act_dtype),
        pltpu.VMEM((c_blk, n, n), act_dtype),
        pltpu.VMEM((c_blk, n, n), act_dtype),
        pltpu.VMEM((n, n, c), act_dtype),
        pltpu.VMEM((n, n), jnp.float32),
        pltpu.VMEM((n, n), jnp.float32),
        pltpu.VMEM((n, n), jnp.float32),
        pltpu.VMEM((n, n), jnp.float32),
    ]

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n, n, c), act_dtype),
        grid=(1,),
        in_specs=[
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            pl.BlockSpec((n, n), lambda _: (0, 0)),
            pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
            _drop_block_spec(pl, drop_kind, n, n, c, lambda _: (0, 0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, 2 * c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((c, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
            pl.BlockSpec((8, c), lambda _: (0, 0)),
        ],
        out_specs=pl.BlockSpec((n, n, c), lambda _: (0, 0, 0)),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=f"tc2_trimul_mono_bwd_act_c{c_blk}_n{n}_bi{bi}",
    )


def pallas_trimul_monolithic(
    x: jax.Array,
    w_pg4: jax.Array,
    b_pg4: jax.Array,
    ln_in_scale: jax.Array,
    ln_in_offset: jax.Array,
    ln_center_scale: jax.Array,
    ln_center_offset: jax.Array,
    w_out: jax.Array,
    b_out: jax.Array,
    w_g: jax.Array,
    b_g: jax.Array,
    *,
    pair_mask: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    pre_delta: jax.Array | None = None,
    pre_drop_scale: jax.Array | None = None,
    return_updated_act: bool = False,
    equation: str = "ikc,jkc->ijc",
    residual_add: bool = False,
    eps: float = 1e-5,
    use_fast_variance: bool = False,
    interpret: bool | None = None,
    bi: int | None = None,
    c_blk: int = DEFAULT_MONO_C_BLK,
    vmem_bytes: int | None = None,
    force_streaming: bool = False,
):
    """Monolithic VMEM-resident Mosaic TPU ``TriangleMultiplication`` (``N <= 192``).

    Supports activation-only Mosaic backward with pure-JAX DCE-able param/mask grads,
    configurable strip width ``bi`` (e.g. ``16`` or ``32``), and optional fused input
    ``PairBoundary`` (``x_mid = (x + pre_drop_scale * pre_delta.astype(x.dtype)).astype(x.dtype)``)
    saving only ``x_mid`` as the single pair-activation VJP residual. When
    ``return_updated_act=True``, returns ``(x_mid, y)`` matching ``TriangleMultiplication``.
    """
    eq = _normalize_equation(equation)
    use_interp = resolve_interpret_mode(interpret)
    if not use_interp and not _tpu.tpu_jax_version_supported(jax_mod=jax)[0]:
        if return_updated_act and pre_delta is None:
            raise ValueError("return_updated_act=True requires pre_delta")
        x_in = x
        if pre_delta is not None:
            pd_f32 = pre_delta.astype(x.dtype).astype(jnp.float32)
            if pre_drop_scale is not None:
                pd_f32 = pd_f32 * pre_drop_scale.astype(jnp.float32)
            x_in = (x.astype(jnp.float32) + pd_f32).astype(x.dtype)
        y = _ref_trimul(
            x_in,
            w_pg4,
            b_pg4,
            ln_in_scale,
            ln_in_offset,
            ln_center_scale,
            ln_center_offset,
            w_out,
            b_out,
            w_g,
            b_g,
            pair_mask=pair_mask,
            drop_scale=drop_scale,
            equation=eq,
            residual_add=bool(residual_add),
            eps=float(eps),
            fast_var=bool(use_fast_variance),
        )
        return (x_in, y) if return_updated_act else y
    n, c = int(x.shape[0]), int(x.shape[2])
    if n > MAX_MONOLITHIC_N and not force_streaming:
        raise ValueError(f"Monolithic TriMul supports N <= {MAX_MONOLITHIC_N}, got N={n}")
    if return_updated_act and pre_delta is None:
        raise ValueError("return_updated_act=True requires pre_delta")
    act_dtype = x.dtype
    eps32 = float(eps)
    fast_var = bool(use_fast_variance)
    res_add = bool(residual_add)
    dot_prec = _dot_prec(act_dtype)
    elem_bytes = 2 if act_dtype == jnp.bfloat16 else 4
    has_pd = pre_delta is not None
    drop_b = _canonical_full_drop_bytes(drop_scale, n, c)
    pre_drop_b = _canonical_full_drop_bytes(pre_drop_scale, n, c) if has_pd else 0

    plan = select_trimul_mosaic_tiles(
        n, c, vmem_bytes=vmem_bytes, c_blk=c_blk, elem_bytes=elem_bytes,
        has_pre_delta=has_pd,
        extra_drop_fwd_bytes=drop_b + pre_drop_b,
        extra_drop_bwd_bytes=drop_b,
    )
    eff_bi = int(plan.mono_bi if bi is None else bi)
    if eff_bi <= 0 or n % eff_bi != 0:
        raise ValueError(f"Invalid mono bi={eff_bi} for N={n}")
    vlim = int(plan.vmem_limit_bytes)
    use_streaming = bool(force_streaming)
    if use_streaming:
        if act_dtype == jnp.bfloat16:
            warnings.warn(
                "force_streaming=True with BF16 can lose precision via zw_raw cancellation; "
                "prefer full_abz monolithic or 3stage.",
                RuntimeWarning,
                stacklevel=2,
            )
        est_fwd = _est_mono_fwd_vmem_bytes(
            n, c, eff_bi, elem_bytes, has_pre_delta=has_pd, extra_drop_bytes=drop_b + pre_drop_b
        )
        est_bwd = _est_mono_bwd_streaming_vmem_bytes(n, c, eff_bi, int(c_blk), elem_bytes) + drop_b
    else:
        if plan.mono_mode != "full_abz":
            raise ValueError(
                f"Full monolithic TriMul does not fit VMEM for N={n}, vmem_limit={vlim / (1024 ** 2):.1f} MiB; "
                "use pallas_trimul_3stage."
            )
        est_fwd = _est_mono_fwd_vmem_bytes(
            n, c, eff_bi, elem_bytes, has_pre_delta=has_pd, extra_drop_bytes=drop_b + pre_drop_b
        )
        est_bwd = _est_mono_bwd_full_vmem_bytes(n, c, eff_bi, elem_bytes, extra_drop_bytes=drop_b)
    if est_fwd > vlim or est_bwd > vlim:
        raise ValueError(
            f"Monolithic TriMul N={n}, bi={eff_bi} exceeds vmem_limit={vlim / (1024 ** 2):.1f} MiB "
            f"(est fwd={est_fwd / (1024 ** 2):.1f} MiB, bwd={est_bwd / (1024 ** 2):.1f} MiB)"
        )

    mask_arg, has_mask, mask_is_bool = _canonicalize_mask(pair_mask, n, act_dtype)
    drop_arg, drop_kind = _canonicalize_drop_scale(drop_scale, n, c)
    has_drop = drop_kind != "none"
    compute_dmask = has_mask and not mask_is_bool

    if use_streaming:
        bwd_call = _cached_mono_bwd_streaming_call(
            n, c, eff_bi, int(c_blk), vlim, act_dtype, eq, eps32, fast_var,
            has_mask, has_drop, drop_kind, res_add, use_interp,
        )
    else:
        bwd_call = _cached_mono_bwd_full_call(
            n, c, eff_bi, vlim, act_dtype, eq, eps32, fast_var,
            has_mask, has_drop, drop_kind, res_add, use_interp,
        )

    if pre_delta is None:
        fwd_call = _cached_mono_fwd_call(
            n, c, eff_bi, vlim, act_dtype, eq, eps32, fast_var,
            has_mask, has_drop, drop_kind, res_add, use_interp,
        )

        @functools.partial(jax.custom_vjp, nondiff_argnums=())
        def _op(xx, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds):
            w_a, w_b = _split_w_pg4(wpg, act_dtype)
            vec1 = _pack_vec(bpg[:c], bpg[c : 2 * c], bpg[2 * c : 3 * c], bpg[3 * c : 4 * c], lis, lio)
            vec3 = _pack_vec(bo, bg, lcs, lco, lis, lio)
            return fwd_call(xx, mk, ds, w_a, w_b, wo.astype(act_dtype), wg.astype(act_dtype), vec1, vec3)

        def _fwd(xx, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds):
            w_a, w_b = _split_w_pg4(wpg.value, act_dtype)
            bpg_v = bpg.value
            vec1 = _pack_vec(bpg_v[:c], bpg_v[c : 2 * c], bpg_v[2 * c : 3 * c], bpg_v[3 * c : 4 * c], lis.value, lio.value)
            vec3 = _pack_vec(bo.value, bg.value, lcs.value, lco.value, lis.value, lio.value)
            y = fwd_call(xx.value, mk.value, ds.value, w_a, w_b, wo.value.astype(act_dtype), wg.value.astype(act_dtype), vec1, vec3)
            need_dx = bool(xx.perturbed)
            need_params = any(
                bool(p.perturbed) for p in (wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg)
            )
            need_dmask = bool(compute_dmask and mk.perturbed)
            pflags = tuple(
                bool(p.perturbed)
                for p in (xx, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds)
            )
            # Save only xx (9 MiB pair tensor @ N=192) as activation residual for remat/checkpoint.
            return y, (
                xx.value, mk.value, ds.value, w_a, w_b, wo.value, wg.value, vec1, vec3,
                bpg_v, lis.value, lio.value, lcs.value, lco.value, bo.value, bg.value,
                need_dx, need_params, need_dmask, pflags,
            )

        w_pg4_aval = jax.core.ShapedArray(w_pg4.shape, w_pg4.dtype).to_tangent_aval()

        def _bwd(res, dy):
            (
                xx, mk, ds, w_a, w_b, wo, wg, vec1, vec3,
                bpg_v, lis_v, lio_v, lcs_v, lco_v, bo_v, bg_v,
                need_dx, need_params, need_dmask, pflags,
            ) = res
            z_wpg = jax.custom_derivatives.SymbolicZero(w_pg4_aval)
            if isinstance(dy, jax.custom_derivatives.SymbolicZero):
                return (
                    _sym_zero(xx), z_wpg, _sym_zero(bpg_v),
                    _sym_zero(lis_v), _sym_zero(lio_v), _sym_zero(lcs_v), _sym_zero(lco_v),
                    _sym_zero(wo), _sym_zero(bo_v), _sym_zero(wg), _sym_zero(bg_v),
                    _sym_zero(mk), _sym_zero(ds),
                )
            dy_a = dy.astype(act_dtype)
            wo_a = wo.astype(act_dtype)
            wg_a = wg.astype(act_dtype)
            dx_tot = bwd_call(xx, mk, dy_a, ds, w_a, w_b, wo_a, wg_a, vec1, vec3) if need_dx else _sym_zero(xx)

            if not need_params and not need_dmask:
                return (
                    dx_tot, z_wpg, _sym_zero(bpg_v),
                    _sym_zero(lis_v), _sym_zero(lio_v), _sym_zero(lcs_v), _sym_zero(lco_v),
                    _sym_zero(wo), _sym_zero(bo_v), _sym_zero(wg), _sym_zero(bg_v),
                    _sym_zero(mk), _sym_zero(ds),
                )

            # Pure-JAX param & mask grads: skipped when frozen (stop_gradient / argnums=0).
            a_t, b_t, z_t = _trimul_fwd_interm_jax(
                xx, mk, w_a, w_b, vec1,
                eq=eq, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_mask=has_mask, dot_prec=dot_prec, c=c, n=n,
            )
            dw_pg4, db_pg4, dlis, dlio, dlcs, dlco, dwo, dbo, dwg, dbg, dmask, _ = (
                _trimul_param_and_mask_grads_jax(
                    xx, mk, ds, dy_a, a_t, b_t, z_t, w_a, w_b, wo_a, wg_a, vec1, vec3,
                    eq=eq, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                    has_mask=has_mask, compute_dmask=need_dmask, mask_is_bool=mask_is_bool,
                    has_drop=has_drop, drop_kind=drop_kind, residual_add=res_add,
                    dot_prec=dot_prec, c=c, n=n,
                    w_pg4_dtype=w_pg4.dtype, b_pg4_dtype=b_pg4.dtype,
                    lis_dtype=ln_in_scale.dtype, lio_dtype=ln_in_offset.dtype,
                    lcs_dtype=ln_center_scale.dtype, lco_dtype=ln_center_offset.dtype,
                    wo_dtype=w_out.dtype, bo_dtype=b_out.dtype,
                    wg_dtype=w_g.dtype, bg_dtype=b_g.dtype,
                )
            )
            return (
                dx_tot if pflags[0] else _sym_zero(xx),
                dw_pg4 if pflags[1] else z_wpg,
                db_pg4 if pflags[2] else _sym_zero(bpg_v),
                dlis if pflags[3] else _sym_zero(lis_v),
                dlio if pflags[4] else _sym_zero(lio_v),
                dlcs if pflags[5] else _sym_zero(lcs_v),
                dlco if pflags[6] else _sym_zero(lco_v),
                dwo if pflags[7] else _sym_zero(wo),
                dbo if pflags[8] else _sym_zero(bo_v),
                dwg if pflags[9] else _sym_zero(wg),
                dbg if pflags[10] else _sym_zero(bg_v),
                dmask if (need_dmask and dmask is not None) else _sym_zero(mk),
                _sym_zero(ds),
            )

        _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
        return _op(
            x, w_pg4, b_pg4, ln_in_scale, ln_in_offset,
            ln_center_scale, ln_center_offset, w_out, b_out, w_g, b_g,
            mask_arg, drop_arg,
        )

    # Fused input PairBoundary path: x_mid = (x + pre_drop_scale * pre_delta).astype(act_dtype).
    pds_arg, pds_kind = _canonicalize_drop_scale(pre_drop_scale, n, c)
    has_pre_drop = pds_kind != "none"
    fwd_pb_call = _cached_mono_fwd_pb_call(
        n, c, eff_bi, vlim, act_dtype, eq, eps32, fast_var,
        has_mask, has_pre_drop, pds_kind, has_drop, drop_kind, res_add, use_interp,
    )

    @functools.partial(jax.custom_vjp, nondiff_argnums=())
    def _op_pb(xx, pd, pds, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds):
        w_a, w_b = _split_w_pg4(wpg, act_dtype)
        vec1 = _pack_vec(bpg[:c], bpg[c : 2 * c], bpg[2 * c : 3 * c], bpg[3 * c : 4 * c], lis, lio)
        vec3 = _pack_vec(bo, bg, lcs, lco, lis, lio)
        y, x_mid = fwd_pb_call(
            xx, pd.astype(act_dtype), pds, mk, ds,
            w_a, w_b, wo.astype(act_dtype), wg.astype(act_dtype), vec1, vec3,
        )
        return (x_mid, y) if return_updated_act else y

    def _fwd_pb(xx, pd, pds, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds):
        w_a, w_b = _split_w_pg4(wpg.value, act_dtype)
        bpg_v = bpg.value
        vec1 = _pack_vec(bpg_v[:c], bpg_v[c : 2 * c], bpg_v[2 * c : 3 * c], bpg_v[3 * c : 4 * c], lis.value, lio.value)
        vec3 = _pack_vec(bo.value, bg.value, lcs.value, lco.value, lis.value, lio.value)
        y, x_mid = fwd_pb_call(
            xx.value, pd.value.astype(act_dtype), pds.value, mk.value, ds.value,
            w_a, w_b, wo.value.astype(act_dtype), wg.value.astype(act_dtype), vec1, vec3,
        )
        out = (x_mid, y) if return_updated_act else y
        need_dx_mid = bool(xx.perturbed or pd.perturbed)
        need_params = any(
            bool(p.perturbed) for p in (wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg)
        )
        need_dmask = bool(compute_dmask and mk.perturbed)
        pflags = tuple(
            bool(p.perturbed)
            for p in (xx, pd, pds, wpg, bpg, lis, lio, lcs, lco, wo, bo, wg, bg, mk, ds)
        )
        # Save only x_mid (single 9 MiB pair tensor @ N=192), never both x and pre_delta.
        return out, (
            x_mid, pds.value, mk.value, ds.value, w_a, w_b, wo.value, wg.value, vec1, vec3,
            xx.value, pd.value, bpg_v, lis.value, lio.value, lcs.value, lco.value, bo.value, bg.value,
            need_dx_mid, need_params, need_dmask, pflags,
        )

    w_pg4_aval = jax.core.ShapedArray(w_pg4.shape, w_pg4.dtype).to_tangent_aval()

    def _bwd_pb(res, dy):
        (
            x_mid, pds, mk, ds, w_a, w_b, wo, wg, vec1, vec3,
            xx_v, pd_v, bpg_v, lis_v, lio_v, lcs_v, lco_v, bo_v, bg_v,
            need_dx_mid, need_params, need_dmask, pflags,
        ) = res
        z_wpg = jax.custom_derivatives.SymbolicZero(w_pg4_aval)
        if return_updated_act:
            dy_upd, dy_y = dy
            dy_upd_is_zero = isinstance(dy_upd, jax.custom_derivatives.SymbolicZero)
            dy_y_is_zero = isinstance(dy_y, jax.custom_derivatives.SymbolicZero)
        else:
            dy_y, dy_upd = dy, None
            dy_upd_is_zero = True
            dy_y_is_zero = isinstance(dy_y, jax.custom_derivatives.SymbolicZero)

        if dy_y_is_zero and dy_upd_is_zero:
            return (
                _sym_zero(xx_v), _sym_zero(pd_v), _sym_zero(pds),
                z_wpg, _sym_zero(bpg_v),
                _sym_zero(lis_v), _sym_zero(lio_v), _sym_zero(lcs_v), _sym_zero(lco_v),
                _sym_zero(wo), _sym_zero(bo_v), _sym_zero(wg), _sym_zero(bg_v),
                _sym_zero(mk), _sym_zero(ds),
            )

        wo_a = wo.astype(act_dtype)
        wg_a = wg.astype(act_dtype)
        if dy_y_is_zero:
            dx_mid = dy_upd.astype(act_dtype) if need_dx_mid else None
        else:
            dy_a = dy_y.astype(act_dtype)
            dx_mid = bwd_call(x_mid, mk, dy_a, ds, w_a, w_b, wo_a, wg_a, vec1, vec3) if need_dx_mid else None
            if dx_mid is not None and dy_upd is not None and not dy_upd_is_zero:
                dx_mid = (dx_mid.astype(jnp.float32) + dy_upd.astype(jnp.float32)).astype(act_dtype)

        if dx_mid is not None:
            dx_in = dx_mid.astype(x.dtype) if pflags[0] else _sym_zero(xx_v)
            if pflags[1]:
                if has_pre_drop:
                    d_pd = (dx_mid.astype(jnp.float32) * _unpack_drop_full_jax(pds, pds_kind)).astype(pre_delta.dtype)
                else:
                    d_pd = dx_mid.astype(pre_delta.dtype)
            else:
                d_pd = _sym_zero(pd_v)
        else:
            dx_in = _sym_zero(xx_v)
            d_pd = _sym_zero(pd_v)

        if dy_y_is_zero or (not need_params and not need_dmask):
            return (
                dx_in, d_pd, _sym_zero(pds),
                z_wpg, _sym_zero(bpg_v),
                _sym_zero(lis_v), _sym_zero(lio_v), _sym_zero(lcs_v), _sym_zero(lco_v),
                _sym_zero(wo), _sym_zero(bo_v), _sym_zero(wg), _sym_zero(bg_v),
                _sym_zero(mk), _sym_zero(ds),
            )

        # Pure-JAX param & mask grads: skipped when frozen (stop_gradient / argnums=0).
        a_t, b_t, z_t = _trimul_fwd_interm_jax(
            x_mid, mk, w_a, w_b, vec1,
            eq=eq, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
            has_mask=has_mask, dot_prec=dot_prec, c=c, n=n,
        )
        dw_pg4, db_pg4, dlis, dlio, dlcs, dlco, dwo, dbo, dwg, dbg, dmask, _ = (
            _trimul_param_and_mask_grads_jax(
                x_mid, mk, ds, dy_a, a_t, b_t, z_t, w_a, w_b, wo_a, wg_a, vec1, vec3,
                eq=eq, act_dtype=act_dtype, eps32=eps32, fast_var=fast_var,
                has_mask=has_mask, compute_dmask=need_dmask, mask_is_bool=mask_is_bool,
                has_drop=has_drop, drop_kind=drop_kind, residual_add=res_add,
                dot_prec=dot_prec, c=c, n=n,
                w_pg4_dtype=w_pg4.dtype, b_pg4_dtype=b_pg4.dtype,
                lis_dtype=ln_in_scale.dtype, lio_dtype=ln_in_offset.dtype,
                lcs_dtype=ln_center_scale.dtype, lco_dtype=ln_center_offset.dtype,
                wo_dtype=w_out.dtype, bo_dtype=b_out.dtype,
                wg_dtype=w_g.dtype, bg_dtype=b_g.dtype,
            )
        )
        return (
            dx_in, d_pd, _sym_zero(pds),
            dw_pg4 if pflags[3] else z_wpg,
            db_pg4 if pflags[4] else _sym_zero(bpg_v),
            dlis if pflags[5] else _sym_zero(lis_v),
            dlio if pflags[6] else _sym_zero(lio_v),
            dlcs if pflags[7] else _sym_zero(lcs_v),
            dlco if pflags[8] else _sym_zero(lco_v),
            dwo if pflags[9] else _sym_zero(wo),
            dbo if pflags[10] else _sym_zero(bo_v),
            dwg if pflags[11] else _sym_zero(wg),
            dbg if pflags[12] else _sym_zero(bg_v),
            dmask if (need_dmask and dmask is not None) else _sym_zero(mk),
            _sym_zero(ds),
        )

    _op_pb.defvjp(_fwd_pb, _bwd_pb, symbolic_zeros=True)
    return _op_pb(
        x, pre_delta, pds_arg, w_pg4, b_pg4, ln_in_scale, ln_in_offset,
        ln_center_scale, ln_center_offset, w_out, b_out, w_g, b_g,
        mask_arg, drop_arg,
    )


# ---------------------------------------------------------------------------
# Haiku integration helper (ready for post-Stage-1 wiring)
# ---------------------------------------------------------------------------

def _get_ln_params(name: str, c: int, eps: float = 1e-5):
    import haiku as hk

    with hk.experimental.name_scope(name):
        s = hk.get_parameter("scale", (c,), jnp.float32, init=hk.initializers.Constant(1.0))
        o = hk.get_parameter("offset", (c,), jnp.float32, init=hk.initializers.Constant(0.0))
    return s, o, eps


def _get_linear_params(name: str, in_dim: int, out_dim: int, dtype, initializer: str = "linear", bias_init: float = 0.0):
    import haiku as hk
    from ariax_formers.tpu._af2_compat import load_common_modules
    common_modules = load_common_modules()

    with hk.experimental.name_scope(name):
        w_init = common_modules.get_initializer_scale(initializer, (in_dim,))
        w = hk.get_parameter("weights", (in_dim, out_dim), dtype, w_init)
        b = hk.get_parameter("bias", (out_dim,), dtype, hk.initializers.Constant(bias_init))
    return w, b


def tpu_tri_mul_mosaic_forward(
    tm_module,
    left_act: jax.Array,
    left_mask: jax.Array | None,
    *,
    variant: str = "3stage",
    min_n: int | None = None,
    drop_scale: jax.Array | None = None,
    residual_add: bool = False,
    use_fast_variance: bool | None = None,
    bi_fwd: int | None = None,
    bi_bwd: int | None = None,
    sub_bi_bwd: int | None = None,
    bi: int | None = None,
    pre_delta: jax.Array | None = None,
    pre_drop_scale: jax.Array | None = None,
    return_updated_act: bool = False,
    interpret: bool | None = None,
    s2_pad_n: int | None = None,
    reuse_ln_stats: bool | None = None,
):
    """Haiku-compatible wrapper matching AF2 ``TriangleMultiplication`` parameter names.

    On native TPU (or when ``variant='auto'``), gates dispatch to ``N >= 256`` by default
    unless ``min_n`` is passed explicitly; ``pallas_trimul_3stage`` remains directly
    callable for all ``N >= 16``. Supports ``drop_scale`` + ``residual_add=True`` so
    Stage 3 fuses ``y = (delta * drop_scale + pair_act).astype(dtype)`` and its
    activation-only backward computes ``dx_res = dy`` and ``dy_s3 = dy * drop_scale``
    with zero parameter-grad matmuls under ``argnums=0``.
    """
    c_cfg = tm_module.config
    gc = tm_module.global_config
    eq = str(c_cfg.equation).replace(" ", "")
    c_mid = int(c_cfg.num_intermediate_channel)
    use_interp = resolve_interpret_mode(interpret)
    eff_variant = "3stage" if variant == "auto" else variant
    if left_act.ndim != 3:
        return None
    n = int(left_act.shape[0])
    if min_n is not None:
        if n < int(min_n):
            return None
    elif (variant == "auto" or (not use_interp and eff_variant == "3stage")) and n < 256:
        return None
    if not can_use_pallas_trimul_mosaic(
        left_act,
        equation=eq,
        pair_mask=left_mask,
        drop_scale=drop_scale,
        pre_delta=pre_delta,
        pre_drop_scale=pre_drop_scale,
        return_updated_act=return_updated_act,
        c_mid=c_mid,
        variant=eff_variant,
        bi_fwd=bi_fwd,
        bi_bwd=bi_bwd,
        sub_bi_bwd=sub_bi_bwd,
        bi=bi,
        interpret=interpret,
        s2_pad_n=s2_pad_n,
        reuse_ln_stats=reuse_ln_stats,
    ):
        return None

    from ariax_formers.tpu._af2_compat import load_utils
    utils = load_utils()

    c_in = int(left_act.shape[-1])
    dtype = left_act.dtype
    if c_cfg.fuse_projection_weights:
        ln_is, ln_io, eps_in = _get_ln_params("left_norm_input", c_in)
        w_p, b_p = _get_linear_params("projection", c_in, 2 * c_mid, dtype, "linear", 0.0)
        w_g_in, b_g_in = _get_linear_params("gate", c_in, 2 * c_mid, dtype, utils.final_init(gc), 1.0)
        ln_cs, ln_co, _ = _get_ln_params("center_norm", c_mid)
        default_fv = True
    else:
        ln_is, ln_io, eps_in = _get_ln_params("layer_norm_input", c_in)
        w_lp, b_lp = _get_linear_params("left_projection", c_in, c_mid, dtype, "linear", 0.0)
        w_rp, b_rp = _get_linear_params("right_projection", c_in, c_mid, dtype, "linear", 0.0)
        w_lg, b_lg = _get_linear_params("left_gate", c_in, c_mid, dtype, utils.final_init(gc), 1.0)
        w_rg, b_rg = _get_linear_params("right_gate", c_in, c_mid, dtype, utils.final_init(gc), 1.0)
        w_p = jnp.concatenate([w_lp, w_rp], axis=1)
        w_g_in = jnp.concatenate([w_lg, w_rg], axis=1)
        b_p = jnp.concatenate([b_lp, b_rp], axis=0)
        b_g_in = jnp.concatenate([b_lg, b_rg], axis=0)
        ln_cs, ln_co, _ = _get_ln_params("center_layer_norm", c_mid)
        default_fv = False

    w_pg4 = jnp.concatenate([w_p, w_g_in], axis=1)
    b_pg4 = jnp.concatenate([b_p, b_g_in], axis=0)
    w_out, b_out = _get_linear_params("output_projection", c_mid, c_in, dtype, utils.final_init(gc), 0.0)
    w_g, b_g = _get_linear_params("gating_linear", c_in, c_in, dtype, utils.final_init(gc), 1.0)
    eff_fv = default_fv if use_fast_variance is None else bool(use_fast_variance)

    if eff_variant == "monolithic":
        return pallas_trimul_monolithic(
            left_act, w_pg4, b_pg4, ln_is, ln_io, ln_cs, ln_co, w_out, b_out, w_g, b_g,
            pair_mask=left_mask,
            drop_scale=drop_scale,
            pre_delta=pre_delta,
            pre_drop_scale=pre_drop_scale,
            return_updated_act=return_updated_act,
            equation=eq,
            residual_add=residual_add,
            eps=eps_in,
            use_fast_variance=eff_fv,
            interpret=interpret,
            bi=bi,
        )
    return pallas_trimul_3stage(
        left_act, w_pg4, b_pg4, ln_is, ln_io, ln_cs, ln_co, w_out, b_out, w_g, b_g,
        pair_mask=left_mask,
        drop_scale=drop_scale,
        equation=eq,
        residual_add=residual_add,
        eps=eps_in,
        use_fast_variance=eff_fv,
        interpret=interpret,
        bi_fwd=bi_fwd,
        bi_bwd=bi_bwd,
        sub_bi_bwd=sub_bi_bwd,
        s2_pad_n=s2_pad_n,
        reuse_ln_stats=reuse_ln_stats,
    )


# ---------------------------------------------------------------------------
# Runtime qualification with persistent disk cache
# ---------------------------------------------------------------------------

def _ref_trimul(
    x, w_pg4, b_pg4, ln_is, ln_io, ln_cs, ln_co, w_out, b_out, w_g, b_g,
    *, pair_mask, drop_scale, equation: str, residual_add: bool, eps: float, fast_var: bool,
):
    c = int(x.shape[-1])
    xf = x.astype(jnp.float32)
    xhat, _, _ = _ln_stats_f32(xf, float(eps), fast_var)
    x_ln = (xhat * ln_is.astype(jnp.float32) + ln_io.astype(jnp.float32)).astype(x.dtype)
    prec = _dot_prec(x.dtype)
    pg = jnp.dot(x_ln, w_pg4.astype(x.dtype), precision=prec, preferred_element_type=jnp.float32) + b_pg4.astype(jnp.float32)
    p, g = pg[..., : 2 * c], pg[..., 2 * c :]
    ab = p * jax.nn.sigmoid(g)
    if pair_mask is not None:
        ab = ab * pair_mask.astype(jnp.float32)[..., None]
    ab = ab.astype(x.dtype)
    a, b = ab[..., :c], ab[..., c:]
    z = jnp.einsum(equation, a, b, precision=prec, preferred_element_type=jnp.float32).astype(x.dtype)
    zhat, _, _ = _ln_stats_f32(z.astype(jnp.float32), float(eps), fast_var)
    z_ln = (zhat * ln_cs.astype(jnp.float32) + ln_co.astype(jnp.float32)).astype(x.dtype)
    out = jnp.dot(z_ln, w_out.astype(x.dtype), precision=prec, preferred_element_type=jnp.float32) + b_out.astype(jnp.float32)
    gate = jax.nn.sigmoid(
        jnp.dot(x_ln, w_g.astype(x.dtype), precision=prec, preferred_element_type=jnp.float32) + b_g.astype(jnp.float32)
    )
    # Match upstream AF2 TriangleMultiplication boundary: round delta to x.dtype before dropout/+x.
    delta = (out * gate).astype(x.dtype).astype(jnp.float32)
    if drop_scale is not None:
        delta = delta * drop_scale.astype(jnp.float32)
    return ((delta + xf) if residual_add else delta).astype(x.dtype)


def _trimul_disk_qual_key(variant: str, equations: tuple[str, ...], fast_var: bool) -> str | None:
    if not _tpu.tpu_disk_qual_cache_enabled():
        return None
    try:
        if jax.default_backend() != "tpu" or jax.devices()[0].platform != "tpu":
            return None
    except Exception:
        return None
    chip = _get_tpu_hw_info()[3]
    libtpu = _pkg_version("libtpu", default=None)
    if not libtpu or chip in ("non_tpu", "tpu", "unknown"):
        return None
    return _tpu.tpu_qual_cache_key(
        namespace=f"trimul_mosaic_{variant}",
        subkey=repr((tuple(equations), bool(fast_var))),
        libtpu_version=libtpu,
        jax_version=jax.__version__,
        chip_version=chip,
        kernel_version_hash=_tpu.tpu_kernel_version_hash(paths=(__file__,)),
    )


def qualify_tpu_trimul_mosaic(
    *,
    variant: str = "3stage",
    equations: tuple[str, ...] = ("ikc,jkc->ijc", "kjc,kic->ijc"),
    use_fast_variance: bool = False,
    interpret: bool | None = None,
) -> bool:
    """Cached fwd + full-VJP parity self-test for Mosaic TPU TriMul."""
    eff_interp = resolve_interpret_mode(interpret)
    if not eff_interp and (not _is_tpu_backend() or not _has_pltpu()):
        return False

    eq_key = tuple(_normalize_equation(e) for e in equations)
    fast_var = bool(use_fast_variance)
    mem_key = (variant, eq_key, fast_var, _device_identity(), str(jax.__version__), _pkg_version("libtpu"), eff_interp)

    with _SELFTEST_LOCK:
        if mem_key in _SELFTEST_CACHE:
            return _SELFTEST_CACHE[mem_key]
        disk_key = None if eff_interp else _trimul_disk_qual_key(variant, eq_key, fast_var)
        if disk_key is not None:
            cached = _tpu.read_tpu_qual_cache(disk_key)
            if cached is not None:
                _SELFTEST_CACHE[mem_key] = cached
                return cached

        ok = True
        try:
            ctx = _top_level_eval_ctx() if _in_non_eval_trace() else contextlib.nullcontext()
            with ctx:
                rng = np.random.default_rng(701)
                n, c = 32, TRIMUL_MOSAIC_CHANNELS
                x = jnp.asarray(rng.standard_normal((n, n, c)) * 0.4, jnp.bfloat16)
                w_pg4 = jnp.asarray(rng.standard_normal((c, 4 * c)) * 0.08, jnp.bfloat16)
                b_pg4 = jnp.asarray(rng.standard_normal((4 * c,)) * 0.1, jnp.bfloat16)
                lis = jnp.asarray(1.0 + 0.1 * rng.standard_normal((c,)), jnp.float32)
                lio = jnp.asarray(0.05 * rng.standard_normal((c,)), jnp.float32)
                lcs = jnp.asarray(1.0 + 0.1 * rng.standard_normal((c,)), jnp.float32)
                lco = jnp.asarray(0.05 * rng.standard_normal((c,)), jnp.float32)
                wo = jnp.asarray(rng.standard_normal((c, c)) * 0.08, jnp.bfloat16)
                bo = jnp.asarray(rng.standard_normal((c,)) * 0.05, jnp.bfloat16)
                wg = jnp.asarray(rng.standard_normal((c, c)) * 0.08, jnp.bfloat16)
                bg = jnp.asarray(rng.standard_normal((c,)) * 0.1 + 0.5, jnp.bfloat16)
                mask = np.ones((n, n), np.float32)
                mask[n - 4 :, :] = 0.0
                mask[:, n - 4 :] = 0.0
                m = jnp.asarray(mask, jnp.bfloat16)
                cot = jnp.asarray(rng.standard_normal((n, n, c)) * 0.3, jnp.bfloat16)
                args = (x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg)
                fn = pallas_trimul_monolithic if variant == "monolithic" else pallas_trimul_3stage

                for eq in eq_key:
                    def _run_pl(*a):
                        y = fn(*a, pair_mask=m, equation=eq, residual_add=True, use_fast_variance=fast_var, interpret=eff_interp)
                        return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32)), y

                    def _run_rf(*a):
                        y = _ref_trimul(*a, pair_mask=m, drop_scale=None, equation=eq, residual_add=True, eps=1e-5, fast_var=fast_var)
                        return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32)), y

                    (_, y_pl), g_pl = jax.jit(jax.value_and_grad(_run_pl, argnums=tuple(range(len(args))), has_aux=True))(*args)
                    (_, y_rf), g_rf = jax.jit(jax.value_and_grad(_run_rf, argnums=tuple(range(len(args))), has_aux=True))(*args)
                    if not (
                        bool(np.all(np.isfinite(np.asarray(y_pl, np.float32))))
                        and _cos_sim_np(y_pl.astype(jnp.float32), y_rf.astype(jnp.float32)) > 0.999
                        and all(
                            bool(np.all(np.isfinite(np.asarray(gp, np.float32))))
                            and _cos_sim_np(gp.astype(jnp.float32), gr.astype(jnp.float32)) > 0.995
                            for gp, gr in zip(g_pl, g_rf)
                        )
                    ):
                        ok = False
                        break
        except Exception as exc:
            warnings.warn(f"Pallas TPU TriMul Mosaic ({variant}) self-test failed: {exc}", RuntimeWarning)
            _SELFTEST_CACHE[mem_key] = False
            return False

        if disk_key is not None:
            _tpu.write_tpu_qual_cache(disk_key, ok)
        _SELFTEST_CACHE[mem_key] = ok
        return ok


def clear_trimul_mosaic_caches() -> None:
    """Clear compiled Pallas call wrappers and qualification caches."""
    _cached_stage1_fwd_call.cache_clear()
    _cached_stage2_fwd_mosaic_call.cache_clear()
    _cached_stage2_bwd_mosaic_call.cache_clear()
    _cached_stage3_fwd_call.cache_clear()
    _cached_stage3_bwd_call.cache_clear()
    _cached_stage1_bwd_call.cache_clear()
    _cached_mono_fwd_call.cache_clear()
    _cached_mono_fwd_pb_call.cache_clear()
    _cached_mono_bwd_full_call.cache_clear()
    _cached_mono_bwd_streaming_call.cache_clear()
    with _SELFTEST_LOCK:
        _SELFTEST_CACHE.clear()
