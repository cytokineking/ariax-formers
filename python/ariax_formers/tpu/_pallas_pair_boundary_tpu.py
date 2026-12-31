# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Single-pass Pallas Mosaic TPU fused pair-boundary kernels for ``ariax-formers``.

Eliminates intermediate HBM round-trips and orientation-swap formatting copies
at Evoformer pair boundaries (``OPM``, ``TriMulOut``, ``TriMulIn``,
``TriAttnStart``, ``TriAttnEnd``, ``PairTransition``):

  1. ``pallas_residual_dropout_ln_bf16``:
     Fuses ``pair_new = (pair + drop_scale * delta(^T)).astype(pair.dtype)``
     with exact centered FP32 ``LayerNorm(pair_new)`` (with optional transposed
     ``pair_normed`` emission) in ONE tiled Mosaic sweep. Its ``custom_vjp``
     backward saves only ``pair_new`` (already live in the Evoformer residual
     stream — zero extra ``mean``/``rstd`` tape), recomputes FP32 LN moments
     in VMEM, and fuses ``d_pair``, ``d_delta(^T)``, ``d_gamma``, and
     ``d_beta`` into ONE Mosaic sweep using native ``(8, C)`` VREG scratch
     accumulators packed into ``(num_cores, 8, C)`` output buffers.

  2. ``pallas_residual_dropout_add_bf16``:
     Fuses ``pair_new = (pair + drop_scale * delta(^T)).astype(pair.dtype)``
     for end-of-block pair boundaries without a trailing LayerNorm, using
     square ``(b, b, C)`` DMA-transposing tiles when ``transpose_delta=True``.

Zero RNG runs inside Pallas: callers pass precomputed ``drop_scale``
(``keep / (1 - rate)``) in the output ``(i, j, c)`` frame, preserving exact
upstream PRNG advancement. Supports both 1-core TPUs (``v5e``/``v6e``) and
2-core Megacore TPUs (``v5p``, ``dimension_semantics=("parallel", "arbitrary")``).
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import threading
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from ariax_formers.tpu import _tpu
from ariax_formers.tpu._pallas_tpu import (
    _cos_sim_np,
    _device_identity,
    _in_non_eval_trace,
    _is_tpu,
    _pkg_version,
    _top_level_eval_ctx,
)

# Conservative per-element VMEM byte budgets (double-buffered I/O + FP32 working tiles).
_BWD_BYTES_PER_ELEM_BF16: int = 44
_BWD_BYTES_PER_ELEM_FP32: int = 64
_FWD_BYTES_PER_ELEM_BF16: int = 24
_FWD_BYTES_PER_ELEM_FP32: int = 40
_VMEM_BUDGET_FRAC: float = 0.75

# Candidate square tile sizes ordered largest-first for burst DMA efficiency.
# Includes 48 (exact divisor of 480 with 10 even tiles) and 40 (exact divisor of 800 with 20 even tiles).
_SQUARE_TILE_CANDIDATES: tuple[int, ...] = (64, 48, 40, 32, 24, 16, 8)
_SUPPORTED_DTYPES = (jnp.bfloat16, jnp.float32)

_PALLAS_INTERPRET_OVERRIDE: bool | None = None
_QUAL_LOCK = threading.Lock()
_QUAL_CACHE: dict[tuple, bool] = {}

# Indirection so unit tests can monkeypatch backend checks locally.
_is_tpu_backend = _is_tpu


@dataclasses.dataclass(frozen=True)
class PairBoundaryPlan:
    """Immutable Mosaic TPU tile plan for pair boundary kernels."""

    chip: str
    num_cores: int
    layout: str  # "square" | "stripe"
    n: int
    c: int
    bi: int
    bj: int
    vmem_mib: int
    est_vmem_bytes: int
    transpose_delta: bool
    transpose_norm_out: bool
    dtype_name: str
    is_add_only: bool = False

    @property
    def ni(self) -> int:
        return self.n // self.bi

    @property
    def nj(self) -> int:
        return self.n // self.bj

    @property
    def ni_per_core(self) -> int:
        return self.ni // self.num_cores


def _has_pltpu() -> bool:
    try:
        from jax.experimental.pallas import tpu as pltpu  # noqa: F401
        return True
    except Exception:
        return False


def resolve_interpret_mode(interpret: bool | None = None) -> bool:
    """Fail closed to CPU interpret mode unless an active TPU with Mosaic is present."""
    if interpret is not None:
        return bool(interpret)
    if _PALLAS_INTERPRET_OVERRIDE is not None:
        return bool(_PALLAS_INTERPRET_OVERRIDE)
    return not (_is_tpu_backend() and _has_pltpu())


def _tpu_vmem_mib() -> float:
    if not _is_tpu_backend():
        return 128.0
    try:
        from ariax_formers.tpu import _accel_tpu

        ti = _accel_tpu.tpu_info()
        vmem_b = getattr(ti, "vmem_capacity_bytes", None)
        if vmem_b and int(vmem_b) > 0:
            return float(vmem_b) / (1024.0 ** 2)
    except Exception:
        pass
    return 64.0


def _tpu_num_cores() -> int:
    if not _is_tpu_backend():
        return 1
    try:
        from ariax_formers.tpu import _accel_tpu

        if _accel_tpu.is_tpu_v5p():
            return 2
    except Exception:
        pass
    return 1


def _chip_label() -> str:
    if not _is_tpu_backend():
        return "cpu"
    return _device_identity()


def _dtype_key(dtype) -> str:
    return "bf16" if jnp.dtype(dtype) == jnp.bfloat16 else "fp32"


def _est_tile_vmem_bytes(bi: int, bj: int, c: int, dtype, *, is_add_only: bool = False) -> int:
    is_bf16 = jnp.dtype(dtype) == jnp.bfloat16
    if is_add_only:
        bpe = _FWD_BYTES_PER_ELEM_BF16 if is_bf16 else _FWD_BYTES_PER_ELEM_FP32
    else:
        bpe = _BWD_BYTES_PER_ELEM_BF16 if is_bf16 else _BWD_BYTES_PER_ELEM_FP32
    return int(bi) * int(bj) * int(c) * bpe


def _vmem_limit_mib(vmem_mib_available: float) -> int:
    avail = float(vmem_mib_available)
    cap = max(1, int(avail * _VMEM_BUDGET_FRAC))
    if avail >= 128.0:
        return min(64, cap)
    if avail >= 64.0:
        return min(32, cap)
    return min(16, cap)


def select_pair_boundary_tiles(
    n: int,
    c: int,
    *,
    transpose: bool = False,
    transpose_delta: bool | None = None,
    transpose_norm_out: bool | None = None,
    dtype=jnp.bfloat16,
    vmem_mib_available: float | None = None,
    num_cores: int | None = None,
    is_add_only: bool = False,
) -> PairBoundaryPlan | None:
    """Select chip-aware, Mosaic-valid, zero-pad ``(bi, bj)`` tiles for ``[N, N, C]``.

    Uses contiguous ``(bi, bj_stripe)`` striping when neither operand is
    transposed, and exact-divisor square ``(b, b)`` tiles when
    ``transpose_delta=True`` or ``transpose_norm_out=True`` so DMA tile
    swapping replaces HBM transposes. Returns ``None`` if no exact-divisor
    Mosaic-valid tile fits the target VMEM budget.
    """
    n_i = int(n)
    c_i = int(c)
    if n_i < 8 or n_i % 8 != 0 or c_i < 128 or c_i % 128 != 0:
        return None
    dt = jnp.dtype(dtype)
    if dt not in _SUPPORTED_DTYPES:
        return None

    t_delta = bool(transpose if transpose_delta is None else transpose_delta)
    t_norm = bool(False if transpose_norm_out is None else transpose_norm_out)
    use_square = t_delta or t_norm

    avail = _tpu_vmem_mib() if vmem_mib_available is None else float(vmem_mib_available)
    req_cores = _tpu_num_cores() if num_cores is None else max(1, int(num_cores))
    vmem_lim_mib = _vmem_limit_mib(avail)
    vmem_lim_bytes = vmem_lim_mib * 1024 * 1024
    chip = _chip_label()

    if use_square:
        chosen_b = 0
        chosen_cores = 1
        # First pass: prefer largest exact divisor whose grid row count splits evenly across cores.
        if req_cores > 1:
            for b in _SQUARE_TILE_CANDIDATES:
                if (
                    b <= n_i
                    and n_i % b == 0
                    and (n_i // b) % req_cores == 0
                    and _est_tile_vmem_bytes(b, b, c_i, dt, is_add_only=is_add_only) <= vmem_lim_bytes
                ):
                    chosen_b = b
                    chosen_cores = req_cores
                    break
        # Second pass: largest exact divisor fitting VMEM (1-core if grid isn't divisible by req_cores).
        if chosen_b == 0:
            for b in _SQUARE_TILE_CANDIDATES:
                if (
                    b <= n_i
                    and n_i % b == 0
                    and _est_tile_vmem_bytes(b, b, c_i, dt, is_add_only=is_add_only) <= vmem_lim_bytes
                ):
                    chosen_b = b
                    chosen_cores = req_cores if (n_i // b) % req_cores == 0 else 1
                    break
        if chosen_b == 0:
            return None
        return PairBoundaryPlan(
            chip=chip,
            num_cores=chosen_cores,
            layout="square",
            n=n_i,
            c=c_i,
            bi=chosen_b,
            bj=chosen_b,
            vmem_mib=vmem_lim_mib,
            est_vmem_bytes=_est_tile_vmem_bytes(chosen_b, chosen_b, c_i, dt, is_add_only=is_add_only),
            transpose_delta=t_delta,
            transpose_norm_out=t_norm,
            dtype_name=_dtype_key(dt),
            is_add_only=bool(is_add_only),
        )

    # Stripe layout: prefer bi=16 (falls back to bi=8 for small N or odd row counts under Megacore).
    bi_cands: list[int] = []
    for cand in (16, 8):
        if cand <= n_i and n_i % cand == 0:
            bi_cands.append(cand)
    if not bi_cands:
        return None

    chosen = None
    for prefer_full_cores in ((True, False) if req_cores > 1 else (False,)):
        for bi in bi_cands:
            ni = n_i // bi
            if prefer_full_cores and ni % req_cores != 0:
                continue
            # Prefer full N-wide contiguous DMA first, then largest Mosaic-valid exact divisor of N.
            bj_cands: list[int] = [n_i]
            for d in range(n_i - 8, 7, -8):
                if n_i % d == 0:
                    bj_cands.append(d)
            for bj in bj_cands:
                est = _est_tile_vmem_bytes(bi, bj, c_i, dt, is_add_only=is_add_only)
                if est <= vmem_lim_bytes:
                    eff_cores = req_cores if (ni % req_cores == 0) else 1
                    chosen = (bi, bj, eff_cores, est)
                    break
            if chosen is not None:
                break
        if chosen is not None:
            break

    if chosen is None:
        return None
    bi, bj, eff_cores, est = chosen
    return PairBoundaryPlan(
        chip=chip,
        num_cores=eff_cores,
        layout="stripe",
        n=n_i,
        c=c_i,
        bi=bi,
        bj=bj,
        vmem_mib=vmem_lim_mib,
        est_vmem_bytes=est,
        transpose_delta=False,
        transpose_norm_out=False,
        dtype_name=_dtype_key(dt),
        is_add_only=bool(is_add_only),
    )


def _classify_drop_scale(ds: jax.Array | None, n: int, c: int) -> tuple[str, int] | None:
    """Return ``(mode, last_dim)`` for supported ``drop_scale`` shapes, or ``None``."""
    if ds is None:
        return ("none", 0)
    if ds.dtype not in (jnp.bool_, jnp.bfloat16, jnp.float32):
        return None
    sh = tuple(int(d) for d in ds.shape)
    if sh in ((), (1,), (1, 1), (1, 1, 1)):
        return ("scalar", c)
    if len(sh) == 3:
        if sh[0] == 1 and sh[1] == n and sh[2] in (1, c):
            return ("row", sh[2])
        if sh[0] == n and sh[1] == 1 and sh[2] in (1, c):
            return ("col", sh[2])
        if sh[0] == n and sh[1] == n and sh[2] in (1, c):
            return ("full", sh[2])
    return None


def _prepare_drop_scale_arg(
    ds: jax.Array | None,
    mode: str,
    n: int,
    c: int,
    promote_dtype,
) -> jax.Array | None:
    """Promote bool masks and reshape ``drop_scale`` into Mosaic-valid 2D/3D layout."""
    if mode == "none" or ds is None:
        return None
    arr = ds.astype(promote_dtype) if ds.dtype == jnp.bool_ else ds
    if mode == "scalar":
        # Broadcast scalar to (1, C) so BlockSpec obeys Mosaic (8, 128) / full-dim rule.
        return jnp.broadcast_to(arr.reshape((1, 1)), (1, c))
    if mode == "row":
        return arr.reshape((n, int(arr.shape[-1])))
    if mode == "col":
        return arr.reshape((n, int(arr.shape[-1])))
    if mode == "full":
        return arr
    raise ValueError(f"Unsupported drop_scale mode: {mode!r}")


def _reduce_d_drop_scale(
    d_total_f32: jax.Array,
    delta_aligned_f32: jax.Array,
    ds_orig_shape: tuple[int, ...],
    ds_orig_dtype,
    mode: str,
) -> jax.Array:
    """Compute exact cotangent w.r.t. ``drop_scale`` (DCE'd by XLA when unused)."""
    if ds_orig_dtype == jnp.bool_:
        return jnp.zeros(ds_orig_shape, dtype=jax.dtypes.float0)
    prod = d_total_f32 * delta_aligned_f32
    if mode == "scalar":
        val = jnp.sum(prod, dtype=jnp.float32)
        return val.reshape(ds_orig_shape).astype(ds_orig_dtype)
    if mode == "row":
        axes = (0, 2) if ds_orig_shape[-1] == 1 else (0,)
        return jnp.sum(prod, axis=axes, keepdims=True, dtype=jnp.float32).astype(ds_orig_dtype)
    if mode == "col":
        axes = (1, 2) if ds_orig_shape[-1] == 1 else (1,)
        return jnp.sum(prod, axis=axes, keepdims=True, dtype=jnp.float32).astype(ds_orig_dtype)
    if mode == "full":
        if ds_orig_shape[-1] == 1:
            return jnp.sum(prod, axis=-1, keepdims=True, dtype=jnp.float32).astype(ds_orig_dtype)
        return prod.astype(ds_orig_dtype)
    raise ValueError(f"Unsupported drop_scale mode: {mode!r}")


def _drop_scale_block_spec(
    pl,
    mode: str,
    ds_c: int,
    bi: int,
    bj: int,
    index_fn_2d,
):
    if mode == "scalar":
        return pl.BlockSpec((1, ds_c), lambda *idx: (0, 0))
    if mode == "row":
        return pl.BlockSpec((bj, ds_c), lambda *idx: (index_fn_2d(*idx)[1], 0))
    if mode == "col":
        return pl.BlockSpec((bi, ds_c), lambda *idx: (index_fn_2d(*idx)[0], 0))
    if mode == "full":
        return pl.BlockSpec((bi, bj, ds_c), lambda *idx: (*index_fn_2d(*idx), 0))
    raise ValueError(f"Unsupported drop_scale mode: {mode!r}")


def _unpack_drop_scale_vmem(ds_val: jax.Array, mode: str) -> jax.Array:
    ds_f = ds_val.astype(jnp.float32)
    if mode == "scalar":
        return ds_f[None, :, :]
    if mode == "row":
        return ds_f[None, :, :]
    if mode == "col":
        return ds_f[:, None, :]
    return ds_f


def can_use_pair_boundary(
    pair: jax.Array,
    delta: jax.Array,
    *,
    gamma: jax.Array | None = None,
    beta: jax.Array | None = None,
    drop_scale: jax.Array | None = None,
    transpose_delta: bool = False,
    transpose_norm_out: bool = False,
    vmem_mib_available: float | None = None,
    num_cores: int | None = None,
    is_add_only: bool = False,
) -> bool:
    """Return True when inputs qualify for the Pallas Mosaic pair boundary kernel."""
    if pair.ndim != 3 or delta.ndim != 3:
        return False
    if pair.shape != delta.shape or pair.shape[0] != pair.shape[1]:
        return False
    if pair.dtype not in _SUPPORTED_DTYPES or delta.dtype not in _SUPPORTED_DTYPES:
        return False
    n, c = int(pair.shape[0]), int(pair.shape[2])
    if gamma is not None and (gamma.ndim != 1 or int(gamma.shape[0]) != c or gamma.dtype not in _SUPPORTED_DTYPES):
        return False
    if beta is not None and (beta.ndim != 1 or int(beta.shape[0]) != c or beta.dtype not in _SUPPORTED_DTYPES):
        return False
    if _classify_drop_scale(drop_scale, n, c) is None:
        return False
    return (
        select_pair_boundary_tiles(
            n,
            c,
            transpose_delta=transpose_delta,
            transpose_norm_out=transpose_norm_out,
            dtype=pair.dtype,
            vmem_mib_available=vmem_mib_available,
            num_cores=num_cores,
            is_add_only=is_add_only,
        )
        is not None
    )


def _centered_ln_moments(x_f32: jax.Array, eps32: float):
    mean = jnp.mean(x_f32, axis=-1, keepdims=True)
    xc = x_f32 - mean
    var = jnp.mean(xc * xc, axis=-1, keepdims=True)
    rstd = jax.lax.rsqrt(var + eps32)
    return xc, rstd


@functools.lru_cache(maxsize=128)
def _cached_res_drop_ln_fwd(
    n: int,
    c: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    pair_dtype,
    delta_dtype,
    ds_mode: str,
    ds_c: int,
    eps32: float,
    transpose_delta: bool,
    transpose_norm_out: bool,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    has_ds = ds_mode != "none"
    idx_2d = lambda ti, tj: (ti, tj)

    def fwd_k(*refs):
        i = 0
        pair_ref = refs[i]
        delta_ref = refs[i + 1]
        gamma_ref = refs[i + 2]
        beta_ref = refs[i + 3]
        i += 4
        ds_ref = refs[i] if has_ds else None
        i += 1 if has_ds else 0
        pair_new_ref = refs[i]
        pair_norm_ref = refs[i + 1]

        d_raw = delta_ref[...]
        if transpose_delta:
            d_raw = jnp.swapaxes(d_raw, 0, 1)
        d_f = d_raw.astype(jnp.float32)
        if has_ds and ds_ref is not None:
            d_f = d_f * _unpack_drop_scale_vmem(ds_ref[...], ds_mode)
        pair_new = (pair_ref[...].astype(jnp.float32) + d_f).astype(pair_dtype)
        pair_new_ref[...] = pair_new

        xc, rstd = _centered_ln_moments(pair_new.astype(jnp.float32), eps32)
        g = gamma_ref[...].astype(jnp.float32)[None, :, :]
        b = beta_ref[...].astype(jnp.float32)[None, :, :]
        normed = (xc * rstd * g + b).astype(pair_dtype)
        if transpose_norm_out:
            normed = jnp.swapaxes(normed, 0, 1)
        pair_norm_ref[...] = normed

    delta_spec = (
        pl.BlockSpec((bi, bj, c), lambda ti, tj: (tj, ti, 0))
        if transpose_delta
        else pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0))
    )
    norm_spec = (
        pl.BlockSpec((bi, bj, c), lambda ti, tj: (tj, ti, 0))
        if transpose_norm_out
        else pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0))
    )
    in_specs = [
        pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
        delta_spec,
        pl.BlockSpec((1, c), lambda ti, tj: (0, 0)),
        pl.BlockSpec((1, c), lambda ti, tj: (0, 0)),
    ]
    if has_ds:
        in_specs.append(_drop_scale_block_spec(pl, ds_mode, ds_c, bi, bj, idx_2d))

    kname = (
        f"tc2_tpu_pb_ln_fwd_n{n}_c{c}_t{bi}x{bj}_{ds_mode}"
        f"_td{int(transpose_delta)}_tn{int(transpose_norm_out)}"
    )
    return pl.pallas_call(
        fwd_k,
        out_shape=(
            jax.ShapeDtypeStruct((n, n, c), pair_dtype),
            jax.ShapeDtypeStruct((n, n, c), pair_dtype),
        ),
        grid=(n // bi, n // bj),
        in_specs=in_specs,
        out_specs=(
            pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
            norm_spec,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=128)
def _cached_res_drop_ln_bwd(
    n: int,
    c: int,
    bi: int,
    bj: int,
    num_cores: int,
    vmem_mib: int,
    pair_dtype,
    delta_dtype,
    ds_mode: str,
    ds_c: int,
    eps32: float,
    transpose_delta: bool,
    transpose_norm_out: bool,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    has_ds = ds_mode != "none"
    ni = n // bi
    nj = n // bj
    eff_cores = num_cores if (num_cores > 1 and ni % num_cores == 0) else 1
    ni_per_core = ni // eff_cores
    steps = ni_per_core * nj

    if eff_cores > 1:
        grid = (eff_cores, steps)
        dim_sem = ("parallel", "arbitrary")
        idx_2d = lambda core_id, step: (core_id * ni_per_core + step // nj, step % nj)
        part_index = lambda core_id, step: (core_id, 0, 0)
        step_id = lambda: pl.program_id(1)
    else:
        grid = (steps,)
        dim_sem = ("arbitrary",)
        idx_2d = lambda step: (step // nj, step % nj)
        part_index = lambda step: (0, 0, 0)
        step_id = lambda: pl.program_id(0)

    def bwd_k(*refs):
        i = 0
        pair_new_ref = refs[i]
        d_pair_new_ref = refs[i + 1]
        d_norm_ref = refs[i + 2]
        gamma_ref = refs[i + 3]
        i += 4
        ds_ref = refs[i] if has_ds else None
        i += 1 if has_ds else 0
        d_pair_ref = refs[i]
        d_delta_ref = refs[i + 1]
        dg_part_ref = refs[i + 2]
        db_part_ref = refs[i + 3]
        dg_acc_ref = refs[i + 4]
        db_acc_ref = refs[i + 5]

        s = step_id()

        @pl.when(s == 0)
        def _zero_acc():
            dg_acc_ref[...] = jnp.zeros((8, c), dtype=jnp.float32)
            db_acc_ref[...] = jnp.zeros((8, c), dtype=jnp.float32)

        x_f = pair_new_ref[...].astype(jnp.float32)
        xc, rstd = _centered_ln_moments(x_f, eps32)
        xhat = xc * rstd

        dy_raw = d_norm_ref[...]
        if transpose_norm_out:
            dy_raw = jnp.swapaxes(dy_raw, 0, 1)
        dy_f = dy_raw.astype(jnp.float32)

        # Reduce tile [bi, bj, c] -> native TPU VREG [8, c] with zero scatter/pad.
        dg_tile = dy_f * xhat
        dg_row8 = jnp.sum(jnp.sum(dg_tile, axis=1).reshape((bi // 8, 8, c)), axis=0)
        db_row8 = jnp.sum(jnp.sum(dy_f, axis=1).reshape((bi // 8, 8, c)), axis=0)
        dg_acc_ref[...] = dg_acc_ref[...] + dg_row8
        db_acc_ref[...] = db_acc_ref[...] + db_row8

        g = gamma_ref[...].astype(jnp.float32)[None, :, :]
        dy_g = dy_f * g
        c2 = jnp.mean(dy_g * xhat, axis=-1, keepdims=True)
        q = (dy_g - xhat * c2) * rstd
        dx_ln = q - jnp.mean(q, axis=-1, keepdims=True)

        d_total = (
            d_pair_new_ref[...].astype(jnp.float32)
            + dx_ln.astype(pair_dtype).astype(jnp.float32)
        ).astype(pair_dtype)
        d_pair_ref[...] = d_total

        d_del = d_total.astype(jnp.float32)
        if has_ds and ds_ref is not None:
            d_del = d_del * _unpack_drop_scale_vmem(ds_ref[...], ds_mode)
        if transpose_delta:
            d_del = jnp.swapaxes(d_del, 0, 1)
        d_delta_ref[...] = d_del.astype(delta_dtype)

        @pl.when(s == (steps - 1))
        def _flush_acc():
            dg_part_ref[0] = dg_acc_ref[...]
            db_part_ref[0] = db_acc_ref[...]

    in_specs = [
        pl.BlockSpec((bi, bj, c), lambda *idx: (*idx_2d(*idx), 0)),
        pl.BlockSpec((bi, bj, c), lambda *idx: (*idx_2d(*idx), 0)),
        pl.BlockSpec(
            (bi, bj, c),
            (lambda *idx: (idx_2d(*idx)[1], idx_2d(*idx)[0], 0))
            if transpose_norm_out
            else (lambda *idx: (*idx_2d(*idx), 0)),
        ),
        pl.BlockSpec((1, c), lambda *idx: (0, 0)),
    ]
    if has_ds:
        in_specs.append(_drop_scale_block_spec(pl, ds_mode, ds_c, bi, bj, idx_2d))

    out_specs = (
        pl.BlockSpec((bi, bj, c), lambda *idx: (*idx_2d(*idx), 0)),
        pl.BlockSpec(
            (bi, bj, c),
            (lambda *idx: (idx_2d(*idx)[1], idx_2d(*idx)[0], 0))
            if transpose_delta
            else (lambda *idx: (*idx_2d(*idx), 0)),
        ),
        pl.BlockSpec((1, 8, c), part_index),
        pl.BlockSpec((1, 8, c), part_index),
    )

    kname = (
        f"tc2_tpu_pb_ln_bwd_n{n}_c{c}_t{bi}x{bj}_k{eff_cores}_{ds_mode}"
        f"_td{int(transpose_delta)}_tn{int(transpose_norm_out)}"
    )
    return pl.pallas_call(
        bwd_k,
        out_shape=(
            jax.ShapeDtypeStruct((n, n, c), pair_dtype),
            jax.ShapeDtypeStruct((n, n, c), delta_dtype),
            jax.ShapeDtypeStruct((eff_cores, 8, c), jnp.float32),
            jax.ShapeDtypeStruct((eff_cores, 8, c), jnp.float32),
        ),
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=(
            pltpu.VMEM((8, c), jnp.float32),
            pltpu.VMEM((8, c), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=128)
def _cached_res_drop_ln_bwd_act(
    n: int,
    c: int,
    bi: int,
    bj: int,
    num_cores: int,
    vmem_mib: int,
    pair_dtype,
    delta_dtype,
    ds_mode: str,
    ds_c: int,
    eps32: float,
    transpose_delta: bool,
    transpose_norm_out: bool,
    interpret: bool,
):
    """Activation-only Mosaic backward returning ONLY ``(d_pair, d_delta)``.

    Uses W2's flat 1D ``grid=(ni * nj,)`` ``("arbitrary",)`` schedule on 1-core
    TPUs (avoiding 2D grid overhead at ``N=192``) and 2D ``("parallel", "parallel")``
    on Megacore (``num_cores > 1``), with zero scratch buffers and zero
    ``d_gamma``/``d_beta`` reduction.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    has_ds = ds_mode != "none"
    ni = n // bi
    nj = n // bj
    if num_cores > 1:
        grid = (ni, nj)
        dim_sem = ("parallel", "parallel")
        idx_2d = lambda ti, tj: (ti, tj)
    else:
        grid = (ni * nj,)
        dim_sem = ("arbitrary",)
        idx_2d = lambda step: (step // nj, step % nj)

    def bwd_k(*refs):
        i = 0
        pair_new_ref = refs[i]
        d_pair_new_ref = refs[i + 1]
        d_norm_ref = refs[i + 2]
        gamma_ref = refs[i + 3]
        i += 4
        ds_ref = refs[i] if has_ds else None
        i += 1 if has_ds else 0
        d_pair_ref = refs[i]
        d_delta_ref = refs[i + 1]

        x_f = pair_new_ref[...].astype(jnp.float32)
        xc, rstd = _centered_ln_moments(x_f, eps32)
        xhat = xc * rstd

        dy_raw = d_norm_ref[...]
        if transpose_norm_out:
            dy_raw = jnp.swapaxes(dy_raw, 0, 1)
        dy_f = dy_raw.astype(jnp.float32)

        g = gamma_ref[...].astype(jnp.float32)[None, :, :]
        dy_g = dy_f * g
        c2 = jnp.mean(dy_g * xhat, axis=-1, keepdims=True)
        q = (dy_g - xhat * c2) * rstd
        dx_ln = q - jnp.mean(q, axis=-1, keepdims=True)

        d_total = (
            d_pair_new_ref[...].astype(jnp.float32)
            + dx_ln.astype(pair_dtype).astype(jnp.float32)
        ).astype(pair_dtype)
        d_pair_ref[...] = d_total

        d_del = d_total.astype(jnp.float32)
        if has_ds and ds_ref is not None:
            d_del = d_del * _unpack_drop_scale_vmem(ds_ref[...], ds_mode)
        if transpose_delta:
            d_del = jnp.swapaxes(d_del, 0, 1)
        d_delta_ref[...] = d_del.astype(delta_dtype)

    in_specs = [
        pl.BlockSpec((bi, bj, c), lambda *idx: (*idx_2d(*idx), 0)),
        pl.BlockSpec((bi, bj, c), lambda *idx: (*idx_2d(*idx), 0)),
        pl.BlockSpec(
            (bi, bj, c),
            (lambda *idx: (idx_2d(*idx)[1], idx_2d(*idx)[0], 0))
            if transpose_norm_out
            else (lambda *idx: (*idx_2d(*idx), 0)),
        ),
        pl.BlockSpec((1, c), lambda *idx: (0, 0)),
    ]
    if has_ds:
        in_specs.append(_drop_scale_block_spec(pl, ds_mode, ds_c, bi, bj, idx_2d))

    out_specs = (
        pl.BlockSpec((bi, bj, c), lambda *idx: (*idx_2d(*idx), 0)),
        pl.BlockSpec(
            (bi, bj, c),
            (lambda *idx: (idx_2d(*idx)[1], idx_2d(*idx)[0], 0))
            if transpose_delta
            else (lambda *idx: (*idx_2d(*idx), 0)),
        ),
    )

    kname = (
        f"tc2_tpu_pb_ln_bwd_act_n{n}_c{c}_t{bi}x{bj}_k{num_cores}_{ds_mode}"
        f"_td{int(transpose_delta)}_tn{int(transpose_norm_out)}"
    )
    return pl.pallas_call(
        bwd_k,
        out_shape=(
            jax.ShapeDtypeStruct((n, n, c), pair_dtype),
            jax.ShapeDtypeStruct((n, n, c), delta_dtype),
        ),
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=dim_sem,
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=kname,
    )


def _ref_res_drop_ln(
    pair: jax.Array,
    delta: jax.Array,
    gamma: jax.Array,
    beta: jax.Array,
    drop_scale: jax.Array | None,
    *,
    eps: float,
    transpose_delta: bool,
    transpose_norm_out: bool,
) -> tuple[jax.Array, jax.Array]:
    d = jnp.swapaxes(delta, 0, 1) if transpose_delta else delta
    d_f = d.astype(jnp.float32)
    if drop_scale is not None:
        d_f = d_f * drop_scale.astype(jnp.float32)
    pair_new = (pair.astype(jnp.float32) + d_f).astype(pair.dtype)
    xc, rstd = _centered_ln_moments(pair_new.astype(jnp.float32), float(eps))
    normed = (
        xc * rstd * gamma.astype(jnp.float32) + beta.astype(jnp.float32)
    ).astype(pair.dtype)
    if transpose_norm_out:
        normed = jnp.swapaxes(normed, 0, 1)
    return pair_new, normed


def pallas_residual_dropout_ln_bf16(
    pair: jax.Array,
    delta: jax.Array,
    gamma: jax.Array,
    beta: jax.Array,
    *,
    drop_scale: jax.Array | None = None,
    eps: float = 1e-5,
    transpose_delta: bool = False,
    transpose_norm_out: bool = False,
    num_cores: int | None = None,
    interpret: bool | None = None,
    act_only_bwd: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Single-pass fused residual + dropout + centered FP32 LayerNorm on ``[N, N, C]``.

    Semantics (with ``drop_scale`` in the output ``(i, j, c)`` frame):
      - ``delta_aligned = delta.swapaxes(0, 1) if transpose_delta else delta``
      - ``pair_new = (pair + drop_scale * delta_aligned).astype(pair.dtype)``
      - ``pair_normed = LN_centered_f32(pair_new, gamma, beta, eps).astype(pair.dtype)``
      - ``if transpose_norm_out: pair_normed = pair_normed.swapaxes(0, 1)``

    Backward saves only ``pair_new`` (zero extra ``mean``/``rstd`` HBM tape).
    By default (``act_only_bwd=True``), the Mosaic backward kernel runs fully
    parallel and emits ONLY ``(d_pair, d_delta)``; ``d_gamma`` and ``d_beta``
    are computed in pure JAX so JAX/XLA 100% DCEs them when weights are frozen.
    """
    use_interp = resolve_interpret_mode(interpret)
    plan = (
        select_pair_boundary_tiles(
            int(pair.shape[0]),
            int(pair.shape[2]),
            transpose_delta=transpose_delta,
            transpose_norm_out=transpose_norm_out,
            dtype=pair.dtype,
            num_cores=num_cores,
            is_add_only=False,
        )
        if can_use_pair_boundary(
            pair,
            delta,
            gamma=gamma,
            beta=beta,
            drop_scale=drop_scale,
            transpose_delta=transpose_delta,
            transpose_norm_out=transpose_norm_out,
            num_cores=num_cores,
            is_add_only=False,
        )
        else None
    )
    if plan is None:
        return _ref_res_drop_ln(
            pair,
            delta,
            gamma,
            beta,
            drop_scale,
            eps=eps,
            transpose_delta=transpose_delta,
            transpose_norm_out=transpose_norm_out,
        )

    n, c = plan.n, plan.c
    ds_info = _classify_drop_scale(drop_scale, n, c)
    assert ds_info is not None
    ds_mode, ds_c = ds_info
    has_ds = ds_mode != "none"
    eps32 = float(eps)
    pair_dtype = jnp.dtype(pair.dtype)
    delta_dtype = jnp.dtype(delta.dtype)
    t_delta = bool(transpose_delta)
    t_norm = bool(transpose_norm_out)
    ds_orig_shape = tuple(int(d) for d in drop_scale.shape) if drop_scale is not None else ()
    ds_orig_dtype = drop_scale.dtype if drop_scale is not None else None
    promote_dt = jnp.bfloat16 if pair_dtype == jnp.bfloat16 else jnp.float32
    ds_arg = (
        _prepare_drop_scale_arg(drop_scale, ds_mode, n, c, promote_dt)
        if has_ds
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    fwd_call = _cached_res_drop_ln_fwd(
        n, c, plan.bi, plan.bj, plan.vmem_mib,
        pair_dtype, delta_dtype, ds_mode, ds_c, eps32,
        t_delta, t_norm, use_interp,
    )
    use_act_only = bool(act_only_bwd)
    if use_act_only:
        bwd_act_call = _cached_res_drop_ln_bwd_act(
            n, c, plan.bi, plan.bj, plan.num_cores, plan.vmem_mib,
            pair_dtype, delta_dtype, ds_mode, ds_c, eps32,
            t_delta, t_norm, use_interp,
        )
        bwd_call = None
    else:
        bwd_act_call = None
        bwd_call = _cached_res_drop_ln_bwd(
            n, c, plan.bi, plan.bj, plan.num_cores, plan.vmem_mib,
            pair_dtype, delta_dtype, ds_mode, ds_c, eps32,
            t_delta, t_norm, use_interp,
        )

    @functools.partial(jax.custom_vjp, nondiff_argnums=())
    def _op(p, d, g, b, ds_in):
        args = [p, d, g.astype(jnp.float32)[None, :], b.astype(jnp.float32)[None, :]]
        if has_ds:
            args.append(ds_in)
        return fwd_call(*args)

    save_d_orig = has_ds and ds_orig_dtype != jnp.bool_

    def _fwd(p, d, g, b, ds_in):
        pair_new, pair_normed = _op(p, d, g, b, ds_in)
        # Save ONLY pair_new (already live in Evoformer pair carry), never mean/rstd.
        return (pair_new, pair_normed), (pair_new, d if save_d_orig else None, g, b, ds_in)

    def _bwd(res, cotangents):
        pair_new, d_orig, g, b, ds_in = res
        d_pair_new, d_pair_normed = cotangents
        dp_in = d_pair_new.astype(pair_dtype)
        dn_in = d_pair_normed.astype(pair_dtype)
        args = [
            pair_new,
            dp_in,
            dn_in,
            g.astype(jnp.float32)[None, :],
        ]
        if has_ds:
            args.append(ds_in)
        if use_act_only and bwd_act_call is not None:
            d_pair, d_delta = bwd_act_call(*args)
            # Pure-JAX param grads: 100% DCE'd by JAX when differentiating wrt (pair, delta) only.
            xc, rstd = _centered_ln_moments(pair_new.astype(jnp.float32), eps32)
            xhat = xc * rstd
            dy_f = (jnp.swapaxes(dn_in, 0, 1) if t_norm else dn_in).astype(jnp.float32)
            d_gamma = jnp.sum(dy_f * xhat, axis=(0, 1), dtype=jnp.float32).astype(g.dtype)
            d_beta = jnp.sum(dy_f, axis=(0, 1), dtype=jnp.float32).astype(b.dtype)
        else:
            assert bwd_call is not None
            d_pair, d_delta, dg_part, db_part = bwd_call(*args)
            d_gamma = jnp.sum(dg_part, axis=(0, 1), dtype=jnp.float32).astype(g.dtype)
            d_beta = jnp.sum(db_part, axis=(0, 1), dtype=jnp.float32).astype(b.dtype)
        if save_d_orig and d_orig is not None:
            # Reuse d_pair (already rounded to pair_dtype); XLA DCEs this when unused.
            d_total_f32 = d_pair.astype(jnp.float32)
            d_al_f32 = (jnp.swapaxes(d_orig, 0, 1) if t_delta else d_orig).astype(jnp.float32)
            d_ds = _reduce_d_drop_scale(
                d_total_f32, d_al_f32, ds_orig_shape, ds_orig_dtype, ds_mode
            )
            if ds_mode == "scalar":
                # Adjoint of broadcast_to((1, 1), (1, c)) must sum to d_ds (avoid c* factor).
                d_ds = jnp.concatenate(
                    [
                        d_ds.reshape((1, 1)).astype(ds_in.dtype),
                        jnp.zeros((1, c - 1), dtype=ds_in.dtype),
                    ],
                    axis=1,
                )
            elif ds_mode in ("row", "col"):
                d_ds = d_ds.reshape((n, ds_c)).astype(ds_in.dtype)
            else:
                d_ds = d_ds.astype(ds_in.dtype)
        else:
            d_ds = jnp.zeros_like(ds_in)
        return d_pair, d_delta, d_gamma, d_beta, d_ds

    _op.defvjp(_fwd, _bwd)
    return _op(pair, delta, gamma, beta, ds_arg)


@functools.lru_cache(maxsize=128)
def _cached_res_drop_add_fwd(
    n: int,
    c: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    pair_dtype,
    delta_dtype,
    ds_mode: str,
    ds_c: int,
    transpose_delta: bool,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    has_ds = ds_mode != "none"
    idx_2d = lambda ti, tj: (ti, tj)

    def fwd_k(*refs):
        i = 0
        pair_ref = refs[i]
        delta_ref = refs[i + 1]
        i += 2
        ds_ref = refs[i] if has_ds else None
        i += 1 if has_ds else 0
        out_ref = refs[i]

        d_raw = delta_ref[...]
        if transpose_delta:
            d_raw = jnp.swapaxes(d_raw, 0, 1)
        d_f = d_raw.astype(jnp.float32)
        if has_ds and ds_ref is not None:
            d_f = d_f * _unpack_drop_scale_vmem(ds_ref[...], ds_mode)
        out_ref[...] = (pair_ref[...].astype(jnp.float32) + d_f).astype(pair_dtype)

    in_specs = [
        pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
        pl.BlockSpec(
            (bi, bj, c),
            (lambda ti, tj: (tj, ti, 0))
            if transpose_delta
            else (lambda ti, tj: (ti, tj, 0)),
        ),
    ]
    if has_ds:
        in_specs.append(_drop_scale_block_spec(pl, ds_mode, ds_c, bi, bj, idx_2d))

    kname = (
        f"tc2_tpu_pb_add_fwd_n{n}_c{c}_t{bi}x{bj}_{ds_mode}_td{int(transpose_delta)}"
    )
    return pl.pallas_call(
        fwd_k,
        out_shape=jax.ShapeDtypeStruct((n, n, c), pair_dtype),
        grid=(n // bi, n // bj),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=128)
def _cached_res_drop_add_bwd_ddelta(
    n: int,
    c: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    pair_dtype,
    delta_dtype,
    ds_mode: str,
    ds_c: int,
    transpose_delta: bool,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    has_ds = ds_mode != "none"
    idx_2d = lambda ti, tj: (ti, tj)

    def bwd_k(*refs):
        i = 0
        dout_ref = refs[i]
        i += 1
        ds_ref = refs[i] if has_ds else None
        i += 1 if has_ds else 0
        dd_ref = refs[i]

        d_del = dout_ref[...].astype(jnp.float32)
        if has_ds and ds_ref is not None:
            d_del = d_del * _unpack_drop_scale_vmem(ds_ref[...], ds_mode)
        if transpose_delta:
            d_del = jnp.swapaxes(d_del, 0, 1)
        dd_ref[...] = d_del.astype(delta_dtype)

    in_specs = [pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0))]
    if has_ds:
        in_specs.append(_drop_scale_block_spec(pl, ds_mode, ds_c, bi, bj, idx_2d))

    out_spec = (
        pl.BlockSpec((bi, bj, c), lambda ti, tj: (tj, ti, 0))
        if transpose_delta
        else pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0))
    )
    kname = (
        f"tc2_tpu_pb_add_bwd_n{n}_c{c}_t{bi}x{bj}_{ds_mode}_td{int(transpose_delta)}"
    )
    return pl.pallas_call(
        bwd_k,
        out_shape=jax.ShapeDtypeStruct((n, n, c), delta_dtype),
        grid=(n // bi, n // bj),
        in_specs=in_specs,
        out_specs=out_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
            disable_bounds_checks=True,
        ),
        interpret=interpret,
        name=kname,
    )


def _ref_res_drop_add(
    pair: jax.Array,
    delta: jax.Array,
    drop_scale: jax.Array | None,
    *,
    transpose_delta: bool,
) -> jax.Array:
    d = jnp.swapaxes(delta, 0, 1) if transpose_delta else delta
    d_f = d.astype(jnp.float32)
    if drop_scale is not None:
        d_f = d_f * drop_scale.astype(jnp.float32)
    return (pair.astype(jnp.float32) + d_f).astype(pair.dtype)


def pallas_residual_dropout_add_bf16(
    pair: jax.Array,
    delta: jax.Array,
    *,
    drop_scale: jax.Array | None = None,
    transpose_delta: bool = False,
    num_cores: int | None = None,
    interpret: bool | None = None,
) -> jax.Array:
    """Single-pass tiled orientation-aware ``pair + drop_scale * delta(^T)``.

    Backward emits ``d_pair`` as a zero-copy pass-through (when dtypes match)
    and computes ``d_delta`` in one Mosaic DMA-transposing sweep.
    """
    use_interp = resolve_interpret_mode(interpret)
    plan = (
        select_pair_boundary_tiles(
            int(pair.shape[0]),
            int(pair.shape[2]),
            transpose_delta=transpose_delta,
            transpose_norm_out=False,
            dtype=pair.dtype,
            num_cores=num_cores,
            is_add_only=True,
        )
        if can_use_pair_boundary(
            pair,
            delta,
            drop_scale=drop_scale,
            transpose_delta=transpose_delta,
            transpose_norm_out=False,
            num_cores=num_cores,
            is_add_only=True,
        )
        else None
    )
    if plan is None:
        return _ref_res_drop_add(pair, delta, drop_scale, transpose_delta=transpose_delta)

    n, c = plan.n, plan.c
    ds_info = _classify_drop_scale(drop_scale, n, c)
    assert ds_info is not None
    ds_mode, ds_c = ds_info
    has_ds = ds_mode != "none"
    pair_dtype = jnp.dtype(pair.dtype)
    delta_dtype = jnp.dtype(delta.dtype)
    t_delta = bool(transpose_delta)
    ds_orig_shape = tuple(int(d) for d in drop_scale.shape) if drop_scale is not None else ()
    ds_orig_dtype = drop_scale.dtype if drop_scale is not None else None
    promote_dt = jnp.bfloat16 if pair_dtype == jnp.bfloat16 else jnp.float32
    ds_arg = (
        _prepare_drop_scale_arg(drop_scale, ds_mode, n, c, promote_dt)
        if has_ds
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    fwd_call = _cached_res_drop_add_fwd(
        n, c, plan.bi, plan.bj, plan.vmem_mib,
        pair_dtype, delta_dtype, ds_mode, ds_c, t_delta, use_interp,
    )
    bwd_dd_call = _cached_res_drop_add_bwd_ddelta(
        n, c, plan.bi, plan.bj, plan.vmem_mib,
        pair_dtype, delta_dtype, ds_mode, ds_c, t_delta, use_interp,
    )

    @functools.partial(jax.custom_vjp, nondiff_argnums=())
    def _op(p, d, ds_in):
        args = [p, d]
        if has_ds:
            args.append(ds_in)
        return fwd_call(*args)

    save_d_orig = has_ds and ds_orig_dtype != jnp.bool_

    def _fwd(p, d, ds_in):
        return _op(p, d, ds_in), (d if save_d_orig else None, ds_in)

    def _bwd(res, dout):
        d_orig, ds_in = res
        dout_p = dout.astype(pair_dtype)
        # Zero-copy pass-through for d_pair (no extra HBM rewrite).
        d_pair = dout_p
        args = [dout_p]
        if has_ds:
            args.append(ds_in)
        d_delta = bwd_dd_call(*args)
        if save_d_orig and d_orig is not None:
            d_al_f32 = (jnp.swapaxes(d_orig, 0, 1) if t_delta else d_orig).astype(jnp.float32)
            d_ds = _reduce_d_drop_scale(
                dout_p.astype(jnp.float32), d_al_f32, ds_orig_shape, ds_orig_dtype, ds_mode
            )
            if ds_mode == "scalar":
                d_ds = jnp.concatenate(
                    [
                        d_ds.reshape((1, 1)).astype(ds_in.dtype),
                        jnp.zeros((1, c - 1), dtype=ds_in.dtype),
                    ],
                    axis=1,
                )
            elif ds_mode in ("row", "col"):
                d_ds = d_ds.reshape((n, ds_c)).astype(ds_in.dtype)
            else:
                d_ds = d_ds.astype(ds_in.dtype)
        else:
            d_ds = jnp.zeros_like(ds_in)
        return d_pair, d_delta, d_ds

    _op.defvjp(_fwd, _bwd)
    return _op(pair, delta, ds_arg)


def _qual_cache_key(num_cores: int | None) -> str | None:
    if not _tpu.tpu_disk_qual_cache_enabled():
        return None
    try:
        if jax.default_backend() != "tpu" or jax.devices()[0].platform != "tpu":
            return None
    except Exception:
        return None
    chip = _device_identity()
    libtpu = _pkg_version("libtpu", default=None)
    if not libtpu or chip in ("non_tpu", "tpu", "unknown"):
        return None
    eff_cores = _tpu_num_cores() if num_cores is None else max(1, int(num_cores))
    return _tpu.tpu_qual_cache_key(
        namespace="pair_boundary",
        subkey=repr((eff_cores,)),
        libtpu_version=libtpu,
        jax_version=str(getattr(jax, "__version__", "unknown")),
        chip_version=chip,
        kernel_version_hash=_tpu.tpu_kernel_version_hash(paths=(__file__,)),
    )


def _run_pair_boundary_parity(*, interpret: bool, num_cores: int | None) -> bool:
    n, c = 32, 128
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(2801), 5)
    pair = jax.random.normal(k1, (n, n, c), jnp.float32).astype(jnp.bfloat16)
    delta = jax.random.normal(k2, (n, n, c), jnp.float32).astype(jnp.bfloat16)
    gamma = jnp.ones((c,), jnp.float32) * 1.1
    beta = jnp.zeros((c,), jnp.float32) - 0.1
    cot_p = jax.random.normal(k3, (n, n, c), jnp.float32).astype(jnp.bfloat16)
    cot_n = jax.random.normal(k4, (n, n, c), jnp.float32).astype(jnp.bfloat16)
    ds_row = (jax.random.bernoulli(k5, 0.85, (1, n, 1)).astype(jnp.float32) / 0.85).astype(jnp.bfloat16)

    cases = (
        (None, False, False),
        (ds_row, True, False),
        (ds_row, True, True),
    )
    for ds, td, tn in cases:
        def _pl(p, d, g, b):
            return pallas_residual_dropout_ln_bf16(
                p, d, g, b,
                drop_scale=ds,
                transpose_delta=td,
                transpose_norm_out=tn,
                num_cores=num_cores,
                interpret=interpret,
            )

        def _rf(p, d, g, b):
            return _ref_res_drop_ln(
                p, d, g, b, ds, eps=1e-5, transpose_delta=td, transpose_norm_out=tn
            )

        (pn_pl, yn_pl), vjp_pl = jax.vjp(_pl, pair, delta, gamma, beta)
        (pn_rf, yn_rf), vjp_rf = jax.vjp(_rf, pair, delta, gamma, beta)
        dp_pl, dd_pl, dg_pl, db_pl = vjp_pl((cot_p, cot_n))
        dp_rf, dd_rf, dg_rf, db_rf = vjp_rf((cot_p, cot_n))
        for a, b in (
            (pn_pl, pn_rf),
            (yn_pl, yn_rf),
            (dp_pl, dp_rf),
            (dd_pl, dd_rf),
            (dg_pl, dg_rf),
            (db_pl, db_rf),
        ):
            a_np = np.asarray(a.astype(jnp.float32))
            if not bool(np.all(np.isfinite(a_np))):
                return False
            if _cos_sim_np(a.astype(jnp.float32), b.astype(jnp.float32)) <= 0.999:
                return False

    # Also qualify add-only orientation-swap kernel.
    def _add_pl(p, d):
        return pallas_residual_dropout_add_bf16(
            p, d, drop_scale=ds_row, transpose_delta=True, num_cores=num_cores, interpret=interpret
        )

    def _add_rf(p, d):
        return _ref_res_drop_add(p, d, ds_row, transpose_delta=True)

    y_pl, vjp_apl = jax.vjp(_add_pl, pair, delta)
    y_rf, vjp_arf = jax.vjp(_add_rf, pair, delta)
    dp_apl, dd_apl = vjp_apl(cot_p)
    dp_arf, dd_arf = vjp_arf(cot_p)
    for a, b in ((y_pl, y_rf), (dp_apl, dp_arf), (dd_apl, dd_arf)):
        a_np = np.asarray(a.astype(jnp.float32))
        if not bool(np.all(np.isfinite(a_np))):
            return False
        if _cos_sim_np(a.astype(jnp.float32), b.astype(jnp.float32)) <= 0.999:
            return False
    return True


def qualify_tpu_pair_boundary(
    *,
    interpret: bool | None = None,
    force: bool = False,
    num_cores: int | None = None,
) -> bool:
    """Cached fwd+bwd parity qualification for pair boundary Pallas TPU kernels."""
    use_interp = resolve_interpret_mode(interpret)
    if not use_interp and (not _is_tpu_backend() or not _has_pltpu()):
        return False
    eff_cores = _tpu_num_cores() if num_cores is None else max(1, int(num_cores))
    mem_key = (
        use_interp,
        eff_cores,
        _device_identity(),
        str(getattr(jax, "__version__", "unknown")),
        _pkg_version("libtpu"),
    )
    with _QUAL_LOCK:
        if not force and mem_key in _QUAL_CACHE:
            return _QUAL_CACHE[mem_key]
        disk_key = None if use_interp else _qual_cache_key(eff_cores)
        if not force and disk_key is not None:
            cached = _tpu.read_tpu_qual_cache(disk_key)
            if cached is not None:
                _QUAL_CACHE[mem_key] = cached
                return cached
        try:
            ctx = _top_level_eval_ctx() if _in_non_eval_trace() else contextlib.nullcontext()
            with ctx:
                ok = _run_pair_boundary_parity(interpret=use_interp, num_cores=eff_cores)
        except Exception as exc:
            warnings.warn(f"Pallas TPU pair boundary self-test failed: {exc}", RuntimeWarning)
            _QUAL_CACHE[mem_key] = False
            return False
        if disk_key is not None:
            _tpu.write_tpu_qual_cache(disk_key, ok)
        _QUAL_CACHE[mem_key] = ok
        return ok


def clear_pair_boundary_caches() -> None:
    """Clear cached Pallas pair-boundary wrappers and qualification verdicts."""
    _cached_res_drop_ln_fwd.cache_clear()
    _cached_res_drop_ln_bwd.cache_clear()
    _cached_res_drop_ln_bwd_act.cache_clear()
    _cached_res_drop_add_fwd.cache_clear()
    _cached_res_drop_add_bwd_ddelta.cache_clear()
    with _QUAL_LOCK:
        _QUAL_CACHE.clear()
