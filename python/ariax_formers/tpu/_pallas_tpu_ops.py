# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Opt-in Pallas Mosaic TPU BF16 LayerNorm kernel for ``ariax-formers``.

Empirically measured on TPU v5e-1 (v5litepod-1, 16 GiB HBM, 128 MiB VMEM, jax 0.11.2):
  - ``pallas_layernorm_bf16`` (3D ``(B, N, C)`` Mosaic TPU kernel with FP32 stats,
    BF16 I/O, recomputed stats in backward, and DCE-clean ``custom_vjp``):
    1.16x-1.73x faster fwd and 1.49x-2.31x faster bwd_x than stock centered XLA
    LayerNorm on pair tensors ``(N, N, 128)`` (0.0 MiB temp).
  - Default-on when ``fast_kernels=True`` (opt out via ``BC2_TPU_LN_IMPL=stock``;
    excluded at padded ``N=256``).
  - ``BC2_TPU_LN_TILE_MODE=v2|legacy`` (default ``v2``): selects exact-divisor
    Mosaic-valid ``bj`` tiles (e.g., ``192->(16,192)``, ``480->(16,240)``,
    ``640->(16,320)``) and enforces per-core ``<= 64 MiB`` VMEM headroom on v5p.
  - ``BC2_TPU_LN_ALLOW_C64=1|0`` (default ``0`` after live ``v6e-1`` Stage 1
    showed ``C=64`` half-filling 128-lane VPU at ``0.46x-0.90x`` vs stock XLA):
    opt-in full-extent ``C=64`` Template PairStack LayerNorm with an isolated
    self-test so a ``C=64`` fallback never disables ``C=128``/``C=384`` kernels.
"""
from __future__ import annotations

import contextlib
import functools
import os
import threading
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from ariax_formers.tpu import _env as _tpu_env, _tpu
from ariax_formers.tpu._pallas_tpu import (
    _cos_sim_np,
    _device_identity,
    _disk_qual_key,
    _in_non_eval_trace,
    _is_tpu,
    _pkg_version,
    _round_pair_delta,
    _top_level_eval_ctx,
)

# Minimum leading batch dim where Mosaic TPU 3D LayerNorm beats launch-bound XLA
# (MSA [1, N, 256] and single [1, N, 384] are launch-bound at ~0.13-0.14 ms on v5e-1).
MIN_PALLAS_LN_BATCH: int = 16
# Conservative VMEM ceiling fraction for LayerNorm tile buffers (double-buffered I/O + FP32 stats).
_LN_VMEM_BUDGET_FRAC: float = 0.75
MAX_PALLAS_LN_CHANNELS: int = 4096
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

# Optional test hook to force interpret=True or interpret=False explicitly.
_PALLAS_INTERPRET_OVERRIDE: bool | None = None

_LN_SELFTEST_LOCK = threading.Lock()
_LN_SELFTEST_CACHE: dict[tuple, bool] = {}
_LN_C64_SELFTEST_CACHE: dict[tuple, bool] = {}

# Preserved indirection so unit tests can monkeypatch backend checks locally.
_is_tpu_backend = _is_tpu


def _has_pltpu() -> bool:
    try:
        from jax.experimental.pallas import tpu as pltpu  # noqa: F401
        return True
    except Exception:
        return False


def resolve_interpret_mode(interpret: bool | None = None) -> bool:
    """Resolve whether ``pl.pallas_call`` should run in CPU interpret mode.

    Fails closed (returns True / interpret mode) unless an explicit override is
    passed or JAX's active default backend is TPU with Mosaic TPU available.
    """
    if interpret is not None:
        return bool(interpret)
    if _PALLAS_INTERPRET_OVERRIDE is not None:
        return bool(_PALLAS_INTERPRET_OVERRIDE)
    return not (_is_tpu_backend() and _has_pltpu())


def allow_pallas_ln_c64() -> bool:
    """Return True when opt-in Template PairStack ``C=64`` Pallas LN is enabled (default False)."""
    from ariax_formers.tpu import _accel_tpu

    policy = _accel_tpu.active_tpu_runtime_policy()
    if policy is not None:
        return bool(policy.ln_allow_c64)
    return _tpu_env.get_tpu_env("BC2_TPU_LN_ALLOW_C64", "0").strip().lower() not in _FALSE_VALUES


def resolve_ln_tile_mode(tile_mode: str | None = None) -> str:
    """Resolve ``BC2_TPU_LN_TILE_MODE`` (``'v2'`` default or ``'legacy'``)."""
    if tile_mode is not None:
        raw = str(tile_mode).strip().lower()
    else:
        from ariax_formers.tpu import _accel_tpu

        policy = _accel_tpu.active_tpu_runtime_policy()
        if policy is not None:
            raw = str(policy.ln_tile_mode).strip().lower()
        else:
            raw = _tpu_env.get_tpu_env("BC2_TPU_LN_TILE_MODE", "v2").strip().lower()
    return "legacy" if raw == "legacy" else "v2"


def _est_ln_tile_vmem_bytes(bi: int, bj: int, c: int) -> int:
    # Conservative bwd estimate: double-buffered BF16 (x, dy, dx) + FP32 working (xv, dyv).
    return int(bi) * int(bj) * int(c) * (2 * 2 * 3 + 4 * 2)


def _pick_v2_ln_bj(n: int, c: int, bi: int, *, max_bj: int, max_vmem_bytes: int) -> int:
    """Choose a Mosaic-valid ``bj`` tile minimizing pad waste for ``(N, C)``.

    Mosaic TPU requires the 2nd-to-last block dimension ``bj`` to either equal
    ``N`` or be a multiple of 8. Prefers exact divisors of ``N`` (zero pad waste)
    and falls back to the largest multiple of 8 minimizing ``ceil(N / bj) * bj``.
    """
    n_i = int(n)
    if n_i <= max_bj and _est_ln_tile_vmem_bytes(bi, n_i, c) <= max_vmem_bytes:
        return n_i

    best_div = 0
    for d in range(min(max_bj, n_i), 7, -8):
        if n_i % d == 0 and _est_ln_tile_vmem_bytes(bi, d, c) <= max_vmem_bytes:
            best_div = d
            break
    if best_div > 0:
        return best_div

    best_bj = 8
    best_pad = n_i * 8
    for cand in range(min(max_bj, max(8, (n_i + 7) // 8 * 8)), 7, -8):
        if _est_ln_tile_vmem_bytes(bi, cand, c) > max_vmem_bytes:
            continue
        pad = ((n_i + cand - 1) // cand) * cand - n_i
        if pad < best_pad:
            best_pad = pad
            best_bj = cand
    return best_bj


def _select_ln_tiles(
    n: int,
    c: int,
    *,
    vmem_mib_available: float = 128.0,
    tile_mode: str | None = None,
) -> tuple[int, int, int]:
    """Select ``(bi, bj, vmem_limit_mib)`` Mosaic TPU tile shape for ``(B, N, C)`` pair LayerNorm.

    Always caps ``vmem_limit_mib`` safely below ``vmem_mib_available * 0.75``,
    including ``v5p`` Megacore cores where ``vmem_mib_available == 64.0`` MiB.
    """
    mode = resolve_ln_tile_mode(tile_mode)
    vmem_avail = float(vmem_mib_available)
    vmem_cap = max(1, int(vmem_avail * _LN_VMEM_BUDGET_FRAC))

    if vmem_avail <= 64.0:
        vmem_lim = min(32 if vmem_avail >= 64.0 else 16, vmem_cap)
        if mode == "legacy" or vmem_avail < 64.0 or c > 128:
            if c > 128:
                bj = 128 if n > 320 else 64
                bi = max(8, min(16, 2048 // max(1, (bj * c) // 128)))
                while bi > 1 and _est_ln_tile_vmem_bytes(bi, bj, c) > vmem_lim * 1024 * 1024:
                    bi = max(1, bi // 2)
                return (bi, bj, vmem_lim)
            bj_leg = 128 if c in (64, 128) else 64
            if mode == "v2":
                bi = 16
                bj = _pick_v2_ln_bj(
                    n, c, bi, max_bj=bj_leg, max_vmem_bytes=vmem_lim * 1024 * 1024
                )
                return (bi, bj, vmem_lim)
            return (16, bj_leg, vmem_lim)
        # v5p (64 MiB per core), v2 mode, c <= 128: exact divisors under 32 MiB limit.
        bi = 16
        bj = _pick_v2_ln_bj(n, c, bi, max_bj=320, max_vmem_bytes=vmem_lim * 1024 * 1024)
        return (bi, bj, vmem_lim)

    if c > 128:
        bj = 128 if n > 320 else 64
        bi = max(8, min(16, 2048 // max(1, (bj * c) // 128)))
        return (bi, bj, min(32, vmem_cap))

    if mode == "legacy":
        if n <= 320:
            return (32, 64, min(32, vmem_cap))
        if n <= 384:
            return (16, 384, min(64, vmem_cap))
        if n <= 512:
            return (16, 512, min(64, vmem_cap))
        return (16, 256, min(64, vmem_cap))

    # v2 mode on >= 128 MiB chips (v5e / v6e): exact-divisor Mosaic-valid tiles.
    # Examples (C=128/64): 192->(16,192), 384->(16,384), 480->(16,240), 640->(16,320), 800->(16,200).
    bi = 16
    if n <= 384:
        vmem_lim = min(32 if n <= 320 else 64, vmem_cap)
        bj = _pick_v2_ln_bj(n, c, bi, max_bj=384, max_vmem_bytes=vmem_lim * 1024 * 1024)
        return (bi, bj, vmem_lim)
    vmem_lim = min(64 if n <= 512 else 32, vmem_cap)
    max_bj = 512 if (n <= 512 and n % 240 != 0 and n % 320 != 0) else 320
    # Prefer 240/320 exact divisors for 480/640/800; allow full prime length <= 512 (e.g. 457).
    bj = _pick_v2_ln_bj(n, c, bi, max_bj=max_bj, max_vmem_bytes=vmem_lim * 1024 * 1024)
    return (bi, bj, vmem_lim)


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


def _is_last_axis_spec(spec, ndim: int, *, allow_empty: bool = False) -> bool:
    if spec is None:
        return allow_empty
    if isinstance(spec, int):
        vals = (spec,)
    else:
        try:
            vals = tuple(spec)
        except TypeError:
            return False
    if not vals:
        return allow_empty
    if len(vals) != 1:
        return False
    ax = int(vals[0])
    return ax == -1 or ax == ndim - 1


def _ln_stats(xv: jax.Array, fast_var: bool):
    """Compute FP32 LayerNorm moments and optional fast-variance clamp mask."""
    mean = jnp.mean(xv, axis=-1, keepdims=True)
    diff = xv - mean
    if fast_var:
        raw_var = jnp.mean(xv * xv, axis=-1, keepdims=True) - mean * mean
        var = jnp.maximum(raw_var, 0.0)
        dv_mask = (raw_var > 0.0).astype(jnp.float32)
    else:
        var = jnp.mean(diff * diff, axis=-1, keepdims=True)
        dv_mask = None
    return diff, var, dv_mask


@functools.lru_cache(maxsize=64)
def _cached_ln_fwd_call(
    b: int,
    n: int,
    c: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    has_s: bool,
    has_o: bool,
    eps32: float,
    fast_var: bool,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def fwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        idx += 1
        s_ref = refs[idx] if has_s else None
        idx += 1 if has_s else 0
        o_ref = refs[idx] if has_o else None
        idx += 1 if has_o else 0
        y_ref = refs[idx]

        diff, var, _ = _ln_stats(x_ref[...].astype(jnp.float32), fast_var)
        y = diff * jax.lax.rsqrt(var + eps32)
        if has_s and s_ref is not None:
            y = y * s_ref[...][None, :, :]
        if has_o and o_ref is not None:
            y = y + o_ref[...][None, :, :]
        y_ref[...] = y.astype(jnp.bfloat16)

    in_specs: list[pl.BlockSpec] = [pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0))]
    if has_s:
        in_specs.append(pl.BlockSpec((1, c), lambda ii, jj: (0, 0)))
    if has_o:
        in_specs.append(pl.BlockSpec((1, c), lambda ii, jj: (0, 0)))

    kname = f"tc2_tpu_ln_fwd_b{b}_n{n}_c{c}_t{bi}x{bj}"
    if fast_var:
        kname += "_fv"
    return pl.pallas_call(
        fwd_k,
        out_shape=jax.ShapeDtypeStruct((b, n, c), jnp.bfloat16),
        grid=((b + bi - 1) // bi, (n + bj - 1) // bj),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_ln_bwd_dx_call(
    b: int,
    n: int,
    c: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    has_s: bool,
    eps32: float,
    fast_var: bool,
    interpret: bool,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    def bwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        dy_ref = refs[idx + 1]
        idx += 2
        s_ref = refs[idx] if has_s else None
        idx += 1 if has_s else 0
        dx_ref = refs[idx]

        xv = x_ref[...].astype(jnp.float32)
        dyv = dy_ref[...].astype(jnp.float32)
        diff, var, dv_mask = _ln_stats(xv, fast_var)
        rstd = jax.lax.rsqrt(var + eps32)
        xhat = diff * rstd
        g = dyv * s_ref[...][None, :, :] if (has_s and s_ref is not None) else dyv
        c1 = jnp.mean(g, axis=-1, keepdims=True)
        c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
        if dv_mask is not None:
            # Zero the dvar/dx term whenever max(raw_var, 0) clamps; keep dmean/dx (c1) intact.
            c2 = c2 * dv_mask
        dx_ref[...] = ((g - c1 - xhat * c2) * rstd).astype(jnp.bfloat16)

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0)),
        pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0)),
    ]
    if has_s:
        in_specs.append(pl.BlockSpec((1, c), lambda ii, jj: (0, 0)))

    kname = f"tc2_tpu_ln_bwd_b{b}_n{n}_c{c}_t{bi}x{bj}"
    if fast_var:
        kname += "_fv"
    return pl.pallas_call(
        bwd_k,
        out_shape=jax.ShapeDtypeStruct((b, n, c), jnp.bfloat16),
        grid=((b + bi - 1) // bi, (n + bj - 1) // bj),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, bj, c), lambda ii, jj: (ii, jj, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


def _pallas_ln_fwd_3d(
    x: jax.Array,
    scale: jax.Array | None,
    offset: jax.Array | None,
    *,
    eps: float,
    bi: int,
    bj: int,
    vmem_mib: int,
    interpret: bool,
    use_fast_variance: bool = False,
) -> jax.Array:
    b, n, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    has_s = scale is not None
    has_o = offset is not None
    args: list[jax.Array] = [x]
    if has_s:
        args.append(scale.astype(jnp.float32)[None, :])
    if has_o:
        args.append(offset.astype(jnp.float32)[None, :])
    call = _cached_ln_fwd_call(
        b, n, c, int(bi), int(bj), int(vmem_mib),
        has_s, has_o, float(eps), bool(use_fast_variance), bool(interpret),
    )
    return call(*args)


def _pallas_ln_bwd_dx_3d(
    x: jax.Array,
    dy: jax.Array,
    scale: jax.Array | None,
    *,
    eps: float,
    bi: int,
    bj: int,
    vmem_mib: int,
    interpret: bool,
    use_fast_variance: bool = False,
) -> jax.Array:
    b, n, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    has_s = scale is not None
    args: list[jax.Array] = [x, dy]
    if has_s:
        args.append(scale.astype(jnp.float32)[None, :])
    call = _cached_ln_bwd_dx_call(
        b, n, c, int(bi), int(bj), int(vmem_mib),
        has_s, float(eps), bool(use_fast_variance), bool(interpret),
    )
    return call(*args)


def pallas_layernorm_bf16(
    x: jax.Array,
    scale: jax.Array | None,
    offset: jax.Array | None,
    *,
    eps: float = 1e-5,
    interpret: bool | None = None,
    use_fast_variance: bool = False,
    tile_mode: str | None = None,
) -> jax.Array:
    """Single-pass Mosaic TPU BF16 LayerNorm (3D ``(B, N, C)``, FP32 stats).

    Defaults to centered variance (``use_fast_variance=False``); pass
    ``use_fast_variance=True`` to match Haiku's ``E[x^2] - E[x]^2`` formula.
    Recomputes mean/rstd in VMEM during backward (zero saved stat buffers in HBM)
    and computes ``dscale``/``doffset`` outside the ``dx`` Pallas call so JAX/XLA
    dead-code-eliminates parameter gradients completely when weights are frozen.
    """
    use_interp = resolve_interpret_mode(interpret)
    n, c = int(x.shape[1]), int(x.shape[2])
    bi, bj, vmem_mib = _select_ln_tiles(
        n, c, vmem_mib_available=_tpu_vmem_mib(), tile_mode=tile_mode
    )
    if use_interp:
        bi = min(bi, max(1, int(x.shape[0])))
        bj = min(bj, max(1, n))
    has_s = scale is not None
    has_o = offset is not None
    fast_var = bool(use_fast_variance)

    @functools.partial(jax.custom_vjp, nondiff_argnums=())
    def _op(inp, sc, of):
        return _pallas_ln_fwd_3d(
            inp,
            sc if has_s else None,
            of if has_o else None,
            eps=eps,
            bi=bi,
            bj=bj,
            vmem_mib=vmem_mib,
            interpret=use_interp,
            use_fast_variance=fast_var,
        )

    def _fwd(inp_p, sc_p, of_p):
        inp, sc, of = inp_p.value, sc_p.value, of_p.value
        pert = (inp_p.perturbed, sc_p.perturbed, of_p.perturbed)
        return _op(inp, sc, of), (inp, sc, of, pert)

    def _bwd(res, dy):
        inp, sc, of, (px, ps, po) = res
        if _is_sym_zero(dy):
            return (
                _sym_zero_like(inp.shape, inp.dtype) if px else None,
                _sym_zero_like(sc.shape, sc.dtype) if (has_s and ps) else None,
                _sym_zero_like(of.shape, of.dtype) if (has_o and po) else None,
            )
        dy_bf16 = dy.astype(jnp.bfloat16)
        if px:
            dx = _pallas_ln_bwd_dx_3d(
                inp,
                dy_bf16,
                sc if has_s else None,
                eps=eps,
                bi=bi,
                bj=bj,
                vmem_mib=vmem_mib,
                interpret=use_interp,
                use_fast_variance=fast_var,
            )
        else:
            dx = None
        # Separate param grads skipped at trace time when weights are unperturbed/frozen.
        need_s = has_s and ps
        need_o = has_o and po
        if need_s or need_o:
            dyf = dy_bf16.astype(jnp.float32)
            if need_s:
                xf = inp.astype(jnp.float32)
                diff, var, _ = _ln_stats(xf, fast_var)
                rstd = jax.lax.rsqrt(var + float(eps))
                dscale = jnp.sum(dyf * diff * rstd, axis=(0, 1)).astype(sc.dtype)
            else:
                dscale = None
            doffset = jnp.sum(dyf, axis=(0, 1)).astype(of.dtype) if need_o else None
        else:
            dscale = None
            doffset = None
        return dx, dscale, doffset

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    sc_arg = scale if has_s else jnp.zeros((), dtype=jnp.float32)
    of_arg = offset if has_o else jnp.zeros((), dtype=jnp.float32)
    return _op(x, sc_arg, of_arg)


def _ln_device_cache_key(use_fast_variance: bool = False, tile_mode: str | None = None) -> tuple:
    return (
        bool(use_fast_variance),
        resolve_ln_tile_mode(tile_mode),
        _device_identity(),
        str(getattr(jax, "__version__", "unknown")),
        _pkg_version("libtpu"),
    )


def _check_ln_shapes(
    shapes: tuple[tuple[int, int, int], ...],
    fast_var: bool,
    *,
    interpret: bool = False,
    tile_mode: str | None = None,
    seed_offset: int = 101,
) -> bool:
    def _ref(z, sc, of):
        diff, var, _ = _ln_stats(z.astype(jnp.float32), fast_var)
        return (diff * jax.lax.rsqrt(var + 1e-5) * sc + of).astype(jnp.bfloat16)

    def _run_vjp(fn, z, sc, of, ct):
        y, vjp = jax.vjp(fn, z, sc, of)
        return (y,) + vjp(ct)

    def _pallas_fn(zz, ss, oo):
        return pallas_layernorm_bf16(
            zz, ss, oo, eps=1e-5, interpret=interpret, use_fast_variance=fast_var, tile_mode=tile_mode
        )

    run_pl = jax.jit(lambda z, sc, of, ct: _run_vjp(_pallas_fn, z, sc, of, ct))
    run_rf = jax.jit(lambda z, sc, of, ct: _run_vjp(_ref, z, sc, of, ct))

    for idx, (b, n, c) in enumerate(shapes):
        k1, k2 = jax.random.split(jax.random.PRNGKey(seed_offset + idx), 2)
        x = jax.random.normal(k1, (b, n, c), jnp.float32).astype(jnp.bfloat16)
        s = jnp.ones((c,), jnp.float32) * 1.1
        o = jnp.zeros((c,), jnp.float32) - 0.1
        cot = jax.random.normal(k2, (b, n, c), jnp.float32).astype(jnp.bfloat16)
        y_pl, dx_pl, ds_pl, do_pl = run_pl(x, s, o, cot)
        y_rf, dx_rf, ds_rf, do_rf = run_rf(x, s, o, cot)
        y_pl_np = np.asarray(y_pl.astype(jnp.float32))
        y_rf_np = np.asarray(y_rf.astype(jnp.float32))
        if not (
            bool(np.all(np.isfinite(y_pl_np)))
            and float(np.max(np.abs(y_pl_np - y_rf_np))) <= 5e-2
            and _cos_sim_np(dx_pl.astype(jnp.float32), dx_rf.astype(jnp.float32)) > 0.999
            and _cos_sim_np(ds_pl.astype(jnp.float32), ds_rf.astype(jnp.float32)) > 0.999
            and _cos_sim_np(do_pl.astype(jnp.float32), do_rf.astype(jnp.float32)) > 0.999
        ):
            return False
    return True


def _qualify_ln_mode(fast_var: bool, *, interpret: bool = False, tile_mode: str | None = None) -> bool:
    """Run forward + VJP parity checks for one LN variance mode across core tile families."""
    shapes = (
        (16, 32, 128),   # c==128, n<=320
        (16, 384, 128),  # c==128, 320<n<=384
        (16, 64, 384),   # c>128
    )
    if not _check_ln_shapes(shapes, fast_var, interpret=interpret, tile_mode=tile_mode, seed_offset=101):
        return False

    if fast_var:
        def _ref(z, sc, of):
            diff, var, _ = _ln_stats(z.astype(jnp.float32), True)
            return (diff * jax.lax.rsqrt(var + 1e-5) * sc + of).astype(jnp.bfloat16)

        def _pallas_fn(zz, ss, oo):
            return pallas_layernorm_bf16(
                zz, ss, oo, eps=1e-5, interpret=interpret, use_fast_variance=True, tile_mode=tile_mode
            )

        run_pl = jax.jit(lambda z, sc, of, ct: (lambda y, vjp: (y,) + vjp(ct))(*jax.vjp(_pallas_fn, z, sc, of)))
        run_rf = jax.jit(lambda z, sc, of, ct: (lambda y, vjp: (y,) + vjp(ct))(*jax.vjp(_ref, z, sc, of)))

        # Negative-raw-variance clamp case (counterexample + /16 variant).
        for scale_fac in (1.0, 1.0 / 16.0):
            row = np.full((16, 64, 384), 210.0 * scale_fac, dtype=np.float32)
            row[:, :, 0] = 209.0 * scale_fac
            x_c = jnp.asarray(row, dtype=jnp.bfloat16)
            s_c = jnp.ones((384,), jnp.float32)
            o_c = jnp.zeros((384,), jnp.float32)
            cot_np = np.zeros((16, 64, 384), dtype=np.float32)
            cot_np[:, :, 0] = 1.0
            cot_c = jnp.asarray(cot_np, dtype=jnp.bfloat16)
            y_pl, dx_pl, _, _ = run_pl(x_c, s_c, o_c, cot_c)
            y_rf, dx_rf, _, _ = run_rf(x_c, s_c, o_c, cot_c)
            y_pl_np = np.asarray(y_pl.astype(jnp.float32))
            y_rf_np = np.asarray(y_rf.astype(jnp.float32))
            dx_pl_np = np.asarray(dx_pl.astype(jnp.float32))
            dx_rf_np = np.asarray(dx_rf.astype(jnp.float32))
            if not (
                bool(np.all(np.isfinite(y_pl_np)))
                and bool(np.all(np.isfinite(dx_pl_np)))
                and np.allclose(y_pl_np, y_rf_np, rtol=2e-2, atol=2e-2)
                and np.allclose(dx_pl_np, dx_rf_np, rtol=2e-2, atol=2e-2)
            ):
                return False
    return True


def _qualify_ln_c64(fast_var: bool, *, interpret: bool = False, tile_mode: str | None = None) -> bool:
    """Run isolated forward + VJP parity check for Template PairStack ``C=64``."""
    return _check_ln_shapes(
        ((16, 32, 64), (16, 192, 64)),
        fast_var,
        interpret=interpret,
        tile_mode=tile_mode,
        seed_offset=211,
    )


def _ln_selftest_unlocked(fast_var: bool, *, tile_mode: str | None, c64: bool = False) -> bool:
    cache = _LN_C64_SELFTEST_CACHE if c64 else _LN_SELFTEST_CACHE
    interpret = resolve_interpret_mode()
    tile_mode = resolve_ln_tile_mode(tile_mode)
    key = _ln_device_cache_key(fast_var, tile_mode) + (interpret,)
    if key in cache:
        return cache[key]
    namespace = "layernorm_c64" if c64 else "layernorm"
    disk_key = None if interpret else _disk_qual_key(namespace, (fast_var, tile_mode))
    if disk_key is not None:
        cached = _tpu.read_tpu_qual_cache(disk_key)
        if cached is not None:
            cache[key] = cached
            return cached
    qualify = _qualify_ln_c64 if c64 else _qualify_ln_mode
    try:
        ctx = _top_level_eval_ctx() if _in_non_eval_trace() else contextlib.nullcontext()
        with ctx:
            ok = qualify(fast_var, interpret=interpret, tile_mode=tile_mode)
    except Exception as exc:
        label = "C=64 LayerNorm" if c64 else "LayerNorm"
        warnings.warn(
            f"Pallas TPU {label} self-test failed (fast_variance={fast_var}): {exc}",
            RuntimeWarning,
        )
        cache[key] = False
        return False
    if disk_key is not None:
        _tpu.write_tpu_qual_cache(disk_key, ok)
    cache[key] = ok
    return ok


def tpu_layernorm_c64_selftest_ok(
    use_fast_variance: bool | None = None,
    *,
    tile_mode: str | None = None,
) -> bool:
    """Cached isolated parity self-test for Template PairStack ``C=64`` Mosaic LN."""
    if not allow_pallas_ln_c64() or not _is_tpu_backend() or not _has_pltpu():
        return False
    modes = (False, True) if use_fast_variance is None else (bool(use_fast_variance),)
    with _LN_SELFTEST_LOCK:
        return all(_ln_selftest_unlocked(fv, tile_mode=tile_mode, c64=True) for fv in modes)


def tpu_layernorm_selftest_ok(
    use_fast_variance: bool | None = None,
    *,
    tile_mode: str | None = None,
) -> bool:
    """Cached runtime parity self-test for Mosaic TPU BF16 LayerNorm.

    When ``use_fast_variance`` is ``None``, qualifies BOTH centered (``False``)
    and fast-variance (``True``, including negative-raw-variance clamp) modes.
    Also warms the isolated ``C=64`` self-test when ``BC2_TPU_LN_ALLOW_C64=1``
    without allowing a ``C=64`` Mosaic failure to disable ``C=128``/``C=384``.
    """
    if not _is_tpu_backend() or not _has_pltpu():
        return False
    modes = (False, True) if use_fast_variance is None else (bool(use_fast_variance),)
    check_c64 = allow_pallas_ln_c64()
    with _LN_SELFTEST_LOCK:
        for fast_var in modes:
            if not _ln_selftest_unlocked(fast_var, tile_mode=tile_mode):
                return False
            if check_c64:
                _ln_selftest_unlocked(fast_var, tile_mode=tile_mode, c64=True)
        return True


def resolve_ln_use_fast_variance(ln_module) -> bool:
    """Resolve whether Pallas LayerNorm should use fast variance (E[x^2] - E[x]^2)."""
    from ariax_formers.tpu import _accel_tpu

    policy = _accel_tpu.active_tpu_runtime_policy()
    if policy is not None:
        mode = _accel_tpu._normalize_ln_fast_variance(policy.ln_fast_variance)
    else:
        mode = _accel_tpu._normalize_ln_fast_variance(_tpu_env.get_tpu_env("BC2_TPU_LN_FAST_VARIANCE", "centered"))
    if mode == "fast":
        return True
    if mode == "centered":
        return False
    return bool(getattr(ln_module, "use_fast_variance", False))


def tpu_layernorm_eligible(
    ln_module,
    x: jax.Array,
    *,
    tile_mode: str | None = None,
) -> bool:
    """Return True if ``ln_module(x)`` is eligible for Mosaic TPU BF16 LayerNorm."""
    if x.dtype != jnp.bfloat16 or x.ndim != 3:
        return False
    b, n, c = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    c_ok = (c % 128) == 0 or (c == 64 and allow_pallas_ln_c64())
    if b < MIN_PALLAS_LN_BATCH or n < 1 or c <= 0 or (not c_ok) or c > MAX_PALLAS_LN_CHANNELS:
        return False
    # At padded N=256, Pallas LN regresses end-to-end vs stock XLA LN across chips.
    if n == 256:
        return False
    vmem_avail = _tpu_vmem_mib()
    bi, bj, vmem_mib = _select_ln_tiles(n, c, vmem_mib_available=vmem_avail, tile_mode=tile_mode)
    est_bytes = _est_ln_tile_vmem_bytes(bi, bj, c)
    max_bytes = int(min(float(vmem_mib), vmem_avail * _LN_VMEM_BUDGET_FRAC) * 1024 * 1024)
    if est_bytes > max_bytes:
        return False
    if not _is_last_axis_spec(getattr(ln_module, "axis", None), x.ndim):
        return False
    return _is_last_axis_spec(getattr(ln_module, "param_axis", None), x.ndim, allow_empty=True)


def tpu_layernorm_forward(ln_module, x: jax.Array):
    """Haiku-compatible Mosaic TPU BF16 LayerNorm forward (returns None if ineligible)."""
    if not tpu_layernorm_eligible(ln_module, x):
        return None
    if not _has_pltpu():
        return None
    use_fast_variance = resolve_ln_use_fast_variance(ln_module)
    if _is_tpu_backend():
        if not tpu_layernorm_selftest_ok(use_fast_variance=use_fast_variance):
            return None
        if int(x.shape[-1]) == 64 and not tpu_layernorm_c64_selftest_ok(use_fast_variance=use_fast_variance):
            return None

    import haiku as hk

    c = int(x.shape[-1])
    scale = (
        hk.get_parameter("scale", (c,), jnp.float32, init=ln_module.scale_init)
        if bool(getattr(ln_module, "_temp_create_scale", False))
        else None
    )
    offset = (
        hk.get_parameter("offset", (c,), jnp.float32, init=ln_module.offset_init)
        if bool(getattr(ln_module, "_temp_create_offset", False))
        else None
    )
    eps = float(getattr(ln_module, "eps", 1e-5))
    return pallas_layernorm_bf16(x, scale, offset, eps=eps, use_fast_variance=use_fast_variance)


def clear_ln_caches() -> None:
    """Clear cached Pallas LN call wrappers and self-test caches (intended for tests)."""
    _cached_ln_fwd_call.cache_clear()
    _cached_ln_bwd_dx_call.cache_clear()
    with _LN_SELFTEST_LOCK:
        _LN_SELFTEST_CACHE.clear()
        _LN_C64_SELFTEST_CACHE.clear()


# ---------------------------------------------------------------------------
# Fused Mosaic TPU Pair LayerNorm + Projection + Transpose (MSARow / TriAttn)
# ---------------------------------------------------------------------------

_BIAS_SELFTEST_LOCK = threading.Lock()
_BIAS_SELFTEST_CACHE: dict[tuple, bool] = {}
_OPM_SELFTEST_LOCK = threading.Lock()
_OPM_SELFTEST_CACHE: dict[tuple, bool] = {}


def _is_v5p_hw() -> tuple[float, bool]:
    """Return ``(vmem_mib_per_core, is_v5p)`` for fused pair-bias / OPM tile selection."""
    if not _is_tpu_backend():
        return 128.0, False
    try:
        from ariax_formers.tpu import _accel_tpu
        from ariax_formers.tpu._pallas_tpu import _is_v5p_chip

        ti = _accel_tpu.tpu_info()
        if ti is not None:
            cv = getattr(ti, "chip_version", None)
            chip_label = getattr(cv, "value", str(cv)) if cv is not None else ""
            is_v5p = _is_v5p_chip(chip_label) or bool(getattr(ti, "is_megacore", False))
            vmem_b = getattr(ti, "vmem_capacity_bytes", None)
            vmem_mib = float(vmem_b) / (1024.0 ** 2) if (vmem_b and int(vmem_b) > 0) else (64.0 if is_v5p else 128.0)
            if is_v5p:
                vmem_mib = min(vmem_mib, 64.0)
            return vmem_mib, is_v5p
    except Exception:
        pass
    return 64.0, False


def _ln_proj_bias_h_pad(h: int) -> int:
    """Pad head dim ``H`` up to a multiple of 128 for full-width MXU matmuls."""
    h_i = int(h)
    return 128 if h_i <= 128 else ((h_i + 127) // 128) * 128


def _ln_proj_bias_vmem_cap_mib(
    vmem_mib_available: float,
    is_v5p: bool,
    chip_version: str | None = None,
) -> int:
    """SKU-specific VMEM ceiling (52 MiB v5p, 95 MiB v5e, 104 MiB v6e)."""
    if is_v5p or vmem_mib_available <= 64.0:
        return 52
    chip = _normalize_bias_chip_kind(chip_version)
    if chip == "v5p":
        return 52
    if chip == "v6e":
        return 104
    return 95


def _is_sym_zero(val) -> bool:
    return isinstance(val, jax.custom_derivatives.SymbolicZero)


def _sym_zero_like(shape: tuple[int, ...], dtype):
    return jax.custom_derivatives.SymbolicZero(jax.core.ShapedArray(shape, dtype))


@jax.custom_batching.custom_vmap
def _pair_passthrough(p: jax.Array, ref_mapped: jax.Array) -> jax.Array:
    """Pass ``pair`` straight through with zero HBM copy, broadcasting under mixed ``vmap``."""
    del ref_mapped
    return p


@_pair_passthrough.def_vmap
def _pair_passthrough_vmap(axis_size, in_batched, p, ref_mapped):
    del ref_mapped
    p_batched, ref_batched = in_batched
    if p_batched or not ref_batched:
        return p, p_batched
    # Broadcast shared pair across the mapped batch axis so grad(vmap(...))
    # delivers a per-lane cotangent instead of B * cotangent into each mapped lane.
    return jnp.broadcast_to(p[None], (axis_size, *p.shape)), True


def _select_ln_proj_bias_tiles(
    n: int,
    c: int,
    h: int,
    *,
    has_pd: bool,
    has_norm: bool = False,
    has_res_add: bool = False,
    extra_out_pair: bool = False,
    vmem_mib_available: float = 128.0,
    is_v5p: bool = False,
    bi_override: int | None = None,
    chip_version: str | None = None,
) -> tuple[int, int]:
    """Select Mosaic-valid ``(bi, vmem_limit_mib)`` for ``[N, N, C] -> [H, N, N]``.

    Guarantees ``bi == n`` (for ``n < 8``) or ``bi >= 8 and bi % 8 == 0``; returns
    ``(0, vmem_lim)`` if even ``bi = 8`` exceeds the VMEM budget so callers fall
    back cleanly to ``reference_ln_proj_bias``.
    """
    vmem_cap = _ln_proj_bias_vmem_cap_mib(vmem_mib_available, is_v5p, chip_version)
    vmem_lim = max(8, min(vmem_cap, int(float(vmem_mib_available) * 0.85)))
    budget_b = int(vmem_lim * 1024 * 1024 * 0.85)
    h_pad = _ln_proj_bias_h_pad(h)
    n_i = int(n)
    if bi_override is not None:
        raw_bi = max(1, min(int(bi_override), n_i))
        bi = n_i if (raw_bi == n_i or n_i < 8) else max(8, (raw_bi // 8) * 8)
    elif n_i < 8:
        bi = n_i
    elif n_i <= 256:
        bi = 32 if n_i >= 32 else max(8, (n_i // 8) * 8)
    else:
        bi = 16

    def _est(bi_v: int) -> int:
        pair_b = bi_v * n_i * c * 2
        bias_b = h * bi_v * n_i * 2
        # Account for double-buffered I/O (including optional norm/dx_add/d_pnew), FP32 LN stats/grads, and MXU tile.
        pair_mult = (
            4
            + (2 if has_pd else 0)
            + (2 if has_norm else 0)
            + (2 if has_res_add else 0)
            + (2 if extra_out_pair else 0)
        )
        io_b = pair_b * pair_mult + bias_b * 2
        work_b = bi_v * n_i * c * 12 + bi_v * n_i * h_pad * 4 + h * bi_v * n_i * 4
        param_b = (h_pad * c * 8) + c * 32
        return io_b + work_b + param_b

    if n_i < 8:
        return (int(n_i) if _est(n_i) <= budget_b else 0), int(vmem_lim)

    if _est(bi) > budget_b:
        # Step down strictly across Mosaic-valid multiples of 8 (preferring exact divisors of N).
        cands = [cand for cand in range((bi // 8) * 8, 7, -8)]
        div_cands = [cand for cand in cands if n_i % cand == 0]
        ordered = div_cands + [cand for cand in cands if cand not in div_cands]
        picked = 0
        for cand in ordered:
            if _est(cand) <= budget_b:
                picked = cand
                break
        return int(picked), int(vmem_lim)

    if bi != n_i and (bi < 8 or bi % 8 != 0):
        return 0, int(vmem_lim)
    return int(bi), int(vmem_lim)


def _pad_w_bias_mxu(w_bias: jax.Array, h_pad: int) -> jax.Array:
    """Cast ``w_bias [C, H]`` to BF16 and zero-pad columns to ``[C, h_pad]``."""
    w_bf = w_bias.astype(jnp.bfloat16)
    h = int(w_bf.shape[1])
    if h == h_pad:
        return w_bf
    return jnp.pad(w_bf, ((0, 0), (0, h_pad - h)))


@functools.lru_cache(maxsize=64)
def _cached_ln_proj_bias_fwd_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    vmem_mib: int,
    has_pd: bool,
    eps32: float,
    fast_var: bool,
    interpret: bool,
    return_norm: bool = False,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    nb = (n + bi - 1) // bi
    h_pad = _ln_proj_bias_h_pad(h)

    def fwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        idx += 1
        pd_ref = refs[idx] if has_pd else None
        idx += 1 if has_pd else 0
        s_ref = refs[idx]
        o_ref = refs[idx + 1]
        w_pad_ref = refs[idx + 2]
        idx += 3
        if has_pd and return_norm:
            pnew_ref = refs[idx]
            norm_ref = refs[idx + 1]
            bias_ref = refs[idx + 2]
        elif has_pd:
            pnew_ref = refs[idx]
            norm_ref = None
            bias_ref = refs[idx + 1]
        elif return_norm:
            pnew_ref = None
            norm_ref = refs[idx]
            bias_ref = refs[idx + 1]
        else:
            pnew_ref = None
            norm_ref = None
            bias_ref = refs[idx]

        if has_pd and pd_ref is not None and pnew_ref is not None:
            pnew_bf = (x_ref[...].astype(jnp.float32) + pd_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
            pnew_ref[...] = pnew_bf
            xf = pnew_bf.astype(jnp.float32)
        else:
            xf = x_ref[...].astype(jnp.float32)

        diff, var, _ = _ln_stats(xf, fast_var)
        rstd = jax.lax.rsqrt(var + eps32)
        x_ln_bf = (diff * rstd * s_ref[...][None, :, :] + o_ref[...][None, :, :]).astype(jnp.bfloat16)

        if return_norm and norm_ref is not None:
            norm_ref[...] = x_ln_bf

        # Single MXU systolic pass: [bi*N, C] @ [C, h_pad] -> [bi*N, h_pad] (FP32 accum).
        x_ln_2d = x_ln_bf.reshape((bi * n, c))
        bias_2d = jnp.dot(x_ln_2d, w_pad_ref[...], preferred_element_type=jnp.float32)
        bias_bnh = bias_2d[:, :h].astype(jnp.bfloat16).reshape((bi, n, h))
        bias_ref[...] = jnp.transpose(bias_bnh, (2, 0, 1))

    in_specs: list[pl.BlockSpec] = [pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0))]
    if has_pd:
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))
    in_specs.extend([
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((c, h_pad), lambda ii: (0, 0)),
    ])
    if has_pd and return_norm:
        out_shape = (
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((h, n, n), jnp.bfloat16),
        )
        out_specs = (
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
            pl.BlockSpec((h, bi, n), lambda ii: (0, ii, 0)),
        )
    elif has_pd or return_norm:
        out_shape = (
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((h, n, n), jnp.bfloat16),
        )
        out_specs = (
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
            pl.BlockSpec((h, bi, n), lambda ii: (0, ii, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((h, n, n), jnp.bfloat16)
        out_specs = pl.BlockSpec((h, bi, n), lambda ii: (0, ii, 0))

    kname = f"tc2_tpu_ln_proj_bias_fwd_n{n}_c{c}_h{h}_bi{bi}"
    if has_pd:
        kname += "_pd"
    if return_norm:
        kname += "_norm"
    if fast_var:
        kname += "_fv"
    return pl.pallas_call(
        fwd_k,
        out_shape=out_shape,
        grid=(nb,),
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_ln_proj_bias_bwd_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    vmem_mib: int,
    has_pd: bool,
    eps32: float,
    fast_var: bool,
    interpret: bool,
    has_res_add: bool = False,
    return_norm: bool = False,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    nb = (n + bi - 1) // bi
    need_mask = (n % bi) != 0
    h_pad = _ln_proj_bias_h_pad(h)
    emit_dpd = has_pd and has_res_add

    def bwd_k(*refs):
        idx = 0
        x_ref = refs[idx]  # pair_new (reused from fwd!)
        dy_bias_ref = refs[idx + 1]
        idx += 2
        dy_norm_ref = refs[idx] if return_norm else None
        idx += 1 if return_norm else 0
        dy_pnew_ref = refs[idx] if has_pd else None
        idx += 1 if has_pd else 0
        dx_add_ref = refs[idx] if has_res_add else None
        idx += 1 if has_res_add else 0
        s_ref = refs[idx]
        o_ref = refs[idx + 1]
        wt_pad_ref = refs[idx + 2]
        idx += 3

        dx_ref = refs[idx]
        idx += 1
        dpd_ref = refs[idx] if emit_dpd else None
        idx += 1 if emit_dpd else 0
        ds_out_ref = refs[idx]
        do_out_ref = refs[idx + 1]
        dwt_out_ref = refs[idx + 2]
        ds_acc, do_acc, dwt_acc = refs[idx + 3 : idx + 6]

        k_idx = pl.program_id(0)

        @pl.when(k_idx == 0)
        def _zero_acc():
            ds_acc[...] = jnp.zeros((1, c), dtype=jnp.float32)
            do_acc[...] = jnp.zeros((1, c), dtype=jnp.float32)
            dwt_acc[...] = jnp.zeros((h_pad, c), dtype=jnp.float32)

        xf = x_ref[...].astype(jnp.float32)
        dy_bias_bf = dy_bias_ref[...]
        dy_norm_bf = dy_norm_ref[...] if (return_norm and dy_norm_ref is not None) else None
        if need_mask:
            xf_mask = (k_idx * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, n, c), 0)) < n
            dy_mask = (k_idx * bi + jax.lax.broadcasted_iota(jnp.int32, (h, bi, n), 1)) < n
            xf = jnp.where(xf_mask, xf, 0.0)
            dy_bias_bf = jnp.where(dy_mask, dy_bias_bf, jnp.zeros_like(dy_bias_bf))
            if dy_norm_bf is not None:
                dy_norm_bf = jnp.where(xf_mask, dy_norm_bf, jnp.zeros_like(dy_norm_bf))

        diff, var, dv_mask = _ln_stats(xf, fast_var)
        rstd = jax.lax.rsqrt(var + eps32)
        xhat = diff * rstd
        s_bc = s_ref[...][None, :, :]
        o_bc = o_ref[...][None, :, :]
        x_ln_bf = (xhat * s_bc + o_bc).astype(jnp.bfloat16)

        # Single MXU systolic pass for dx_ln and single MXU pass for dwt_acc.
        dy_2d = jnp.transpose(dy_bias_bf, (1, 2, 0)).reshape((bi * n, h))
        if h < h_pad:
            dy_2d = jnp.pad(dy_2d, ((0, 0), (0, h_pad - h)))
        dx_ln = jnp.dot(dy_2d, wt_pad_ref[...], preferred_element_type=jnp.float32).reshape((bi, n, c))
        if dy_norm_bf is not None:
            dx_ln = _round_pair_delta(
                _round_pair_delta(dx_ln, jnp.bfloat16) + dy_norm_bf.astype(jnp.float32),
                jnp.bfloat16,
            )
        else:
            dx_ln = _round_pair_delta(dx_ln, jnp.bfloat16)
        x_ln_2d = x_ln_bf.reshape((bi * n, c))
        dwt_acc[...] = dwt_acc[...] + jnp.dot(dy_2d.T, x_ln_2d, preferred_element_type=jnp.float32)

        ds_acc[...] = ds_acc[...] + jnp.sum(dx_ln * xhat, axis=(0, 1), keepdims=True)[0]
        do_acc[...] = do_acc[...] + jnp.sum(dx_ln, axis=(0, 1), keepdims=True)[0]

        g = dx_ln * s_bc
        c1 = jnp.mean(g, axis=-1, keepdims=True)
        c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
        if dv_mask is not None:
            c2 = c2 * dv_mask
        dx = (g - c1 - xhat * c2) * rstd
        dx_bf = dx.astype(jnp.bfloat16)
        dx_r = None
        if has_pd and dy_pnew_ref is not None:
            dx_sum = _round_pair_delta(dx, jnp.bfloat16) + dy_pnew_ref[...].astype(jnp.float32)
            dx_bf = dx_sum.astype(jnp.bfloat16)
            if has_res_add and dx_add_ref is not None:
                dx_r = _round_pair_delta(dx_sum, jnp.bfloat16)
        if emit_dpd and dpd_ref is not None:
            dpd_ref[...] = dx_bf
        if has_res_add and dx_add_ref is not None:
            # Bit-exact BF16 boundary: round dx_ln_proj_bias (+ dy_pnew) to BF16 before adding d_pair_pass
            # without letting CPU XLA elide the f32->bf16->f32 round-trip.
            if dx_r is None:
                dx_r = _round_pair_delta(dx, jnp.bfloat16)
            dx_bf = (dx_r + dx_add_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        dx_ref[...] = dx_bf

        @pl.when(k_idx == (nb - 1))
        def _flush():
            ds_out_ref[...] = ds_acc[...]
            do_out_ref[...] = do_acc[...]
            dwt_out_ref[...] = dwt_acc[...][:h, :][:, None, :]

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((h, bi, n), lambda ii: (0, ii, 0)),
    ]
    if return_norm:
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))
    if has_pd:
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))
    if has_res_add:
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))
    in_specs.extend([
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((h_pad, c), lambda ii: (0, 0)),
    ])

    out_shapes = [jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16)]
    out_specs = [pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0))]
    if emit_dpd:
        out_shapes.append(jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))
    out_shapes.extend([
        jax.ShapeDtypeStruct((1, c), jnp.float32),
        jax.ShapeDtypeStruct((1, c), jnp.float32),
        jax.ShapeDtypeStruct((h, 1, c), jnp.float32),
    ])
    out_specs.extend([
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((h, 1, c), lambda ii: (0, 0, 0)),
    ])

    kname = f"tc2_tpu_ln_proj_bias_bwd_n{n}_c{c}_h{h}_bi{bi}"
    if has_pd:
        kname += "_pd"
    if return_norm:
        kname += "_norm"
    if has_res_add:
        kname += "_ra"
    if fast_var:
        kname += "_fv"
    return pl.pallas_call(
        bwd_k,
        out_shape=tuple(out_shapes),
        grid=(nb,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=(
            pltpu.VMEM((1, c), jnp.float32),
            pltpu.VMEM((1, c), jnp.float32),
            pltpu.VMEM((h_pad, c), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


def _select_ln_proj_bias_transpose_tiles(
    n: int,
    c: int,
    h: int,
    *,
    has_pd: bool,
    has_res_add: bool = False,
    extra_out_pair: bool = False,
    vmem_mib_available: float = 128.0,
    is_v5p: bool = False,
    bi_override: int | None = None,
    bj_override: int | None = None,
    chip_version: str | None = None,
) -> tuple[int, int, int]:
    """Select Mosaic-valid ``(bi, bj, vmem_limit_mib)`` for ``transpose_in=True``.

    BlockSpec alignment requires:
      - ``x_ref``/``pnew_ref``: ``(bi, bj, c)`` -> ``bj % 8 == 0`` (or ``bj == n``)
      - ``norm_t_ref``: ``(bj, bi, c)`` -> ``bi % 8 == 0`` (or ``bi == n``)
      - ``bias_ref``: ``(h, bj, bi)`` -> ``bi % 128 == 0`` (or ``bi == n``) and ``bj % 8 == 0`` (or ``bj == n``).
    """
    vmem_cap = _ln_proj_bias_vmem_cap_mib(vmem_mib_available, is_v5p, chip_version)
    vmem_lim = max(8, min(vmem_cap, int(float(vmem_mib_available) * 0.85)))
    budget_b = int(vmem_lim * 1024 * 1024 * 0.85)
    h_pad = _ln_proj_bias_h_pad(h)
    def _est(bi_v: int, bj_v: int) -> int:
        pair_b = bi_v * bj_v * c * 2
        bias_b = h * bj_v * bi_v * 2
        # Account for double-buffered I/O (including optional dx_add/d_pnew), FP32 LN stats/grads, and MXU tile.
        pair_mult = (8 if has_pd else 6) + (2 if has_res_add else 0) + (2 if extra_out_pair else 0)
        io_b = pair_b * pair_mult + bias_b * 2
        work_b = bi_v * bj_v * c * 12 + bi_v * bj_v * h_pad * 4 + h * bj_v * bi_v * 4
        param_b = (h_pad * c * 8) + c * 32
        return io_b + work_b + param_b

    n_i = int(n)
    if bi_override is None and bj_override is None and n_i >= 8 and _est(n_i, 8) <= budget_b:
        # Live-calibrated winner on both v6e-1 and v5e-1 (N=480/640, pd=0/1):
        # bi=N eliminates i-padding/ni>1 loops and bj=8 maximizes DMA pipelining.
        return int(n_i), 8, int(vmem_lim)

    if bi_override is not None:
        bi = max(1, min(int(bi_override), n_i))
    elif n_i <= 192:
        bi = n_i
    else:
        bi = 128

    if bj_override is not None:
        bj = max(1, min(int(bj_override), n_i))
    elif n_i <= 32:
        bj = n_i
    else:
        bj = 32
        for cand in (64, 48, 32, 24, 16, 8):
            if cand <= n_i and n_i % cand == 0:
                bj = cand
                break

    while _est(bi, bj) > budget_b and bj >= 16 and bj % 16 == 0:
        bj = bj // 2
    if _est(bi, bj) > budget_b and n_i >= 8 and bj != n_i:
        for cand in (32, 24, 16, 8):
            if cand <= n_i and _est(bi, cand) <= budget_b:
                bj = cand
                break
    if _est(bi, bj) > budget_b and bi > 128 and n_i > 128:
        bi = 128
        for cand in (64, 48, 32, 24, 16, 8):
            if cand <= n_i and (n_i % cand == 0 or cand == 8) and _est(bi, cand) <= budget_b:
                bj = cand
                break
    if _est(bi, bj) > budget_b:
        return 0, 0, int(vmem_lim)
    return int(bi), int(bj), int(vmem_lim)


@functools.lru_cache(maxsize=64)
def _cached_ln_proj_bias_bwd_act_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    vmem_mib: int,
    has_pd: bool,
    eps32: float,
    fast_var: bool,
    interpret: bool,
    return_norm: bool = False,
    has_res_add: bool = False,
):
    """Activation-only Mosaic backward returning ``dx`` (or ``(dx_tot, d_pnew)`` when ``has_pd & has_res_add``)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    nb = (n + bi - 1) // bi
    h_pad = _ln_proj_bias_h_pad(h)
    emit_dpd = has_pd and has_res_add

    def bwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        dy_bias_ref = refs[idx + 1]
        idx += 2
        dy_norm_ref = refs[idx] if return_norm else None
        idx += 1 if return_norm else 0
        dy_pnew_ref = refs[idx] if has_pd else None
        idx += 1 if has_pd else 0
        dx_add_ref = refs[idx] if has_res_add else None
        idx += 1 if has_res_add else 0
        s_ref = refs[idx]
        wt_pad_ref = refs[idx + 1]
        dx_ref = refs[idx + 2]
        dpd_ref = refs[idx + 3] if emit_dpd else None

        xf = x_ref[...].astype(jnp.float32)
        diff, var, dv_mask = _ln_stats(xf, fast_var)
        rstd = jax.lax.rsqrt(var + eps32)
        xhat = diff * rstd
        s_bc = s_ref[...][None, :, :]

        # Single MXU systolic pass: [bi*N, h_pad] @ [h_pad, C] -> [bi*N, C] (FP32 accum).
        dy_2d = jnp.transpose(dy_bias_ref[...], (1, 2, 0)).reshape((bi * n, h))
        if h < h_pad:
            dy_2d = jnp.pad(dy_2d, ((0, 0), (0, h_pad - h)))
        dx_ln = jnp.dot(dy_2d, wt_pad_ref[...], preferred_element_type=jnp.float32).reshape((bi, n, c))

        if return_norm and dy_norm_ref is not None:
            dx_ln = _round_pair_delta(
                _round_pair_delta(dx_ln, jnp.bfloat16) + dy_norm_ref[...].astype(jnp.float32),
                jnp.bfloat16,
            )
        else:
            dx_ln = _round_pair_delta(dx_ln, jnp.bfloat16)
        g = dx_ln * s_bc
        c1 = jnp.mean(g, axis=-1, keepdims=True)
        c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
        if dv_mask is not None:
            c2 = c2 * dv_mask
        dx = (g - c1 - xhat * c2) * rstd
        dx_bf = dx.astype(jnp.bfloat16)
        dx_r = None
        if has_pd and dy_pnew_ref is not None:
            dx_sum = _round_pair_delta(dx, jnp.bfloat16) + dy_pnew_ref[...].astype(jnp.float32)
            dx_bf = dx_sum.astype(jnp.bfloat16)
            if has_res_add and dx_add_ref is not None:
                dx_r = _round_pair_delta(dx_sum, jnp.bfloat16)
        if emit_dpd and dpd_ref is not None:
            dpd_ref[...] = dx_bf
        if has_res_add and dx_add_ref is not None:
            # Bit-exact BF16 boundary: round dx_ln_proj_bias (+ dy_pnew) to BF16 before adding d_pair_pass
            # without letting CPU XLA elide the f32->bf16->f32 round-trip.
            if dx_r is None:
                dx_r = _round_pair_delta(dx, jnp.bfloat16)
            dx_bf = (dx_r + dx_add_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        dx_ref[...] = dx_bf

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        pl.BlockSpec((h, bi, n), lambda ii: (0, ii, 0)),
    ]
    if return_norm:
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))
    if has_pd:
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))
    if has_res_add:
        in_specs.append(pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)))
    in_specs.extend([
        pl.BlockSpec((1, c), lambda ii: (0, 0)),
        pl.BlockSpec((h_pad, c), lambda ii: (0, 0)),
    ])

    if emit_dpd:
        out_shape = (
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
        )
        out_specs = (
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
            pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16)
        out_specs = pl.BlockSpec((bi, n, c), lambda ii: (ii, 0, 0))

    kname = f"tc2_tpu_ln_proj_bias_bwd_dx_n{n}_c{c}_h{h}_bi{bi}"
    if has_pd:
        kname += "_pd"
    if return_norm:
        kname += "_norm"
    if has_res_add:
        kname += "_ra"
    if fast_var:
        kname += "_fv"
    return pl.pallas_call(
        bwd_k,
        out_shape=out_shape,
        grid=(nb,),
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_ln_proj_bias_transpose_fwd_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    has_pd: bool,
    eps32: float,
    fast_var: bool,
    interpret: bool,
):
    """Ending-node fused transpose + LN + bias projection in one parallel Mosaic pass."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    ni = (n + bi - 1) // bi
    nj = (n + bj - 1) // bj
    h_pad = _ln_proj_bias_h_pad(h)

    def fwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        idx += 1
        pd_ref = refs[idx] if has_pd else None
        idx += 1 if has_pd else 0
        s_ref = refs[idx]
        o_ref = refs[idx + 1]
        w_pad_ref = refs[idx + 2]
        idx += 3
        if has_pd:
            pnew_ref = refs[idx]
            norm_t_ref = refs[idx + 1]
            bias_ref = refs[idx + 2]
        else:
            pnew_ref = None
            norm_t_ref = refs[idx]
            bias_ref = refs[idx + 1]

        if has_pd and pd_ref is not None and pnew_ref is not None:
            pnew_bf = (x_ref[...].astype(jnp.float32) + pd_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
            pnew_ref[...] = pnew_bf
            # Swap outer dims in BF16 before FP32 LN so bias_ref writes directly with zero [bi, bj] XLU transpose.
            xt_f = jnp.swapaxes(pnew_bf, 0, 1).astype(jnp.float32)
        else:
            xt_f = jnp.swapaxes(x_ref[...], 0, 1).astype(jnp.float32)

        diff, var, _ = _ln_stats(xt_f, fast_var)
        rstd = jax.lax.rsqrt(var + eps32)
        x_ln_t_bf = (diff * rstd * s_ref[...][None, :, :] + o_ref[...][None, :, :]).astype(jnp.bfloat16)
        norm_t_ref[...] = x_ln_t_bf

        # Single MXU systolic pass: [bj*bi, C] @ [C, h_pad] -> [bj*bi, h_pad] (FP32 accum).
        x_ln_t_2d = x_ln_t_bf.reshape((bj * bi, c))
        bias_2d = jnp.dot(x_ln_t_2d, w_pad_ref[...], preferred_element_type=jnp.float32)
        bias_bnh = bias_2d[:, :h].astype(jnp.bfloat16).reshape((bj, bi, h))
        bias_ref[...] = jnp.transpose(bias_bnh, (2, 0, 1))

    in_specs: list[pl.BlockSpec] = [pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0))]
    if has_pd:
        in_specs.append(pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)))
    in_specs.extend([
        pl.BlockSpec((1, c), lambda ti, tj: (0, 0)),
        pl.BlockSpec((1, c), lambda ti, tj: (0, 0)),
        pl.BlockSpec((c, h_pad), lambda ti, tj: (0, 0)),
    ])
    if has_pd:
        out_shape = (
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((h, n, n), jnp.bfloat16),
        )
        out_specs = (
            pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
            pl.BlockSpec((bj, bi, c), lambda ti, tj: (tj, ti, 0)),
            pl.BlockSpec((h, bj, bi), lambda ti, tj: (0, tj, ti)),
        )
    else:
        out_shape = (
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((h, n, n), jnp.bfloat16),
        )
        out_specs = (
            pl.BlockSpec((bj, bi, c), lambda ti, tj: (tj, ti, 0)),
            pl.BlockSpec((h, bj, bi), lambda ti, tj: (0, tj, ti)),
        )

    kname = f"tc2_tpu_ln_proj_bias_tr_fwd_n{n}_c{c}_h{h}_t{bi}x{bj}"
    if has_pd:
        kname += "_pd"
    if fast_var:
        kname += "_fv"
    return pl.pallas_call(
        fwd_k,
        out_shape=out_shape,
        grid=(ni, nj),
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_ln_proj_bias_transpose_bwd_act_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    has_pd: bool,
    eps32: float,
    fast_var: bool,
    interpret: bool,
    has_res_add: bool = False,
):
    """Activation-only Mosaic backward for ``transpose_in=True`` returning ``dx`` (or ``(dx_tot, d_pnew)``)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    ni = (n + bi - 1) // bi
    nj = (n + bj - 1) // bj
    h_pad = _ln_proj_bias_h_pad(h)
    emit_dpd = has_pd and has_res_add

    def bwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        dy_norm_t_ref = refs[idx + 1]
        dy_bias_ref = refs[idx + 2]
        idx += 3
        dy_pnew_ref = refs[idx] if has_pd else None
        idx += 1 if has_pd else 0
        dx_add_ref = refs[idx] if has_res_add else None
        idx += 1 if has_res_add else 0
        s_ref = refs[idx]
        wt_pad_ref = refs[idx + 1]
        dx_ref = refs[idx + 2]
        dpd_ref = refs[idx + 3] if emit_dpd else None

        xt_f = jnp.swapaxes(x_ref[...], 0, 1).astype(jnp.float32)
        diff, var, dv_mask = _ln_stats(xt_f, fast_var)
        rstd = jax.lax.rsqrt(var + eps32)
        xhat = diff * rstd
        s_bc = s_ref[...][None, :, :]

        # Single MXU systolic pass: [bj*bi, h_pad] @ [h_pad, C] -> [bj*bi, C] (FP32 accum).
        # Mirror upstream BF16 rounding: round projection cotangent to BF16 before merging dy_norm.
        dy_2d = jnp.transpose(dy_bias_ref[...], (1, 2, 0)).reshape((bj * bi, h))
        if h < h_pad:
            dy_2d = jnp.pad(dy_2d, ((0, 0), (0, h_pad - h)))
        d_proj_t = jnp.dot(dy_2d, wt_pad_ref[...], preferred_element_type=jnp.float32).reshape((bj, bi, c))
        dx_ln_t = (dy_norm_t_ref[...] + d_proj_t.astype(jnp.bfloat16)).astype(jnp.float32)

        g = dx_ln_t * s_bc
        c1 = jnp.mean(g, axis=-1, keepdims=True)
        c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
        if dv_mask is not None:
            c2 = c2 * dv_mask
        dx_t = (g - c1 - xhat * c2) * rstd
        dx_ij = jnp.swapaxes(dx_t.astype(jnp.bfloat16), 0, 1)
        dx_ij_r = None
        if has_pd and dy_pnew_ref is not None:
            dx_sum = jnp.swapaxes(_round_pair_delta(dx_t, jnp.bfloat16), 0, 1) + dy_pnew_ref[...].astype(jnp.float32)
            dx_ij = dx_sum.astype(jnp.bfloat16)
            if has_res_add and dx_add_ref is not None:
                dx_ij_r = _round_pair_delta(dx_sum, jnp.bfloat16)
        if emit_dpd and dpd_ref is not None:
            dpd_ref[...] = dx_ij
        if has_res_add and dx_add_ref is not None:
            # Bit-exact BF16 boundary: preserve BF16 rounding before adding d_pair_pass.
            if dx_ij_r is None:
                dx_ij_r = jnp.swapaxes(_round_pair_delta(dx_t, jnp.bfloat16), 0, 1)
            dx_ij = (dx_ij_r + dx_add_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        dx_ref[...] = dx_ij

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
        pl.BlockSpec((bj, bi, c), lambda ti, tj: (tj, ti, 0)),
        pl.BlockSpec((h, bj, bi), lambda ti, tj: (0, tj, ti)),
    ]
    if has_pd:
        in_specs.append(pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)))
    if has_res_add:
        in_specs.append(pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)))
    in_specs.extend([
        pl.BlockSpec((1, c), lambda ti, tj: (0, 0)),
        pl.BlockSpec((h_pad, c), lambda ti, tj: (0, 0)),
    ])

    if emit_dpd:
        out_shape = (
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
        )
        out_specs = (
            pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
            pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16)
        out_specs = pl.BlockSpec((bi, bj, c), lambda ti, tj: (ti, tj, 0))

    kname = f"tc2_tpu_ln_proj_bias_tr_bwd_dx_n{n}_c{c}_h{h}_t{bi}x{bj}"
    if has_pd:
        kname += "_pd"
    if has_res_add:
        kname += "_ra"
    if fast_var:
        kname += "_fv"
    return pl.pallas_call(
        bwd_k,
        out_shape=out_shape,
        grid=(ni, nj),
        in_specs=in_specs,
        out_specs=out_specs,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_ln_proj_bias_transpose_bwd_call(
    n: int,
    c: int,
    h: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    has_pd: bool,
    eps32: float,
    fast_var: bool,
    interpret: bool,
    has_res_add: bool = False,
):
    """Full Mosaic backward for ``transpose_in=True`` (used when ``act_only_bwd=False``)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    ni = (n + bi - 1) // bi
    nj = (n + bj - 1) // bj
    steps = ni * nj
    need_i_mask = (n % bi) != 0
    need_j_mask = (n % bj) != 0
    h_pad = _ln_proj_bias_h_pad(h)
    emit_dpd = has_pd and has_res_add

    def bwd_k(*refs):
        idx = 0
        x_ref = refs[idx]
        dy_norm_t_ref = refs[idx + 1]
        dy_bias_ref = refs[idx + 2]
        idx += 3
        dy_pnew_ref = refs[idx] if has_pd else None
        idx += 1 if has_pd else 0
        dx_add_ref = refs[idx] if has_res_add else None
        idx += 1 if has_res_add else 0
        s_ref = refs[idx]
        o_ref = refs[idx + 1]
        wt_pad_ref = refs[idx + 2]
        idx += 3
        dx_ref = refs[idx]
        idx += 1
        dpd_ref = refs[idx] if emit_dpd else None
        idx += 1 if emit_dpd else 0
        ds_out_ref = refs[idx]
        do_out_ref = refs[idx + 1]
        dwt_out_ref = refs[idx + 2]
        ds_acc, do_acc, dwt_acc = refs[idx + 3 : idx + 6]

        k_idx = pl.program_id(0)
        ti = k_idx // nj
        tj = k_idx % nj

        @pl.when(k_idx == 0)
        def _zero_acc():
            ds_acc[...] = jnp.zeros((1, c), dtype=jnp.float32)
            do_acc[...] = jnp.zeros((1, c), dtype=jnp.float32)
            dwt_acc[...] = jnp.zeros((h_pad, c), dtype=jnp.float32)

        xt_f = jnp.swapaxes(x_ref[...], 0, 1).astype(jnp.float32)
        dy_norm_t = dy_norm_t_ref[...]
        dy_bias_bf = dy_bias_ref[...]
        if need_i_mask or need_j_mask:
            # Build float masks cleanly (no bool reshape/broadcast).
            m_t = jnp.ones((bj, bi), dtype=jnp.float32)
            if need_i_mask:
                m_i = ((ti * bi + jax.lax.broadcasted_iota(jnp.int32, (bj, bi), 1)) < n).astype(jnp.float32)
                m_t = m_t * m_i
            if need_j_mask:
                m_j = ((tj * bj + jax.lax.broadcasted_iota(jnp.int32, (bj, bi), 0)) < n).astype(jnp.float32)
                m_t = m_t * m_j
            m_t3 = m_t[:, :, None]
            xt_f = jnp.where(m_t3 > 0.5, xt_f, 0.0)
            dy_norm_t = jnp.where(m_t3 > 0.5, dy_norm_t, jnp.zeros_like(dy_norm_t))
            dy_bias_bf = jnp.where(
                jnp.broadcast_to(m_t[None, :, :] > 0.5, (h, bj, bi)),
                dy_bias_bf,
                jnp.zeros_like(dy_bias_bf),
            )

        diff, var, dv_mask = _ln_stats(xt_f, fast_var)
        rstd = jax.lax.rsqrt(var + eps32)
        xhat = diff * rstd
        s_bc = s_ref[...][None, :, :]
        o_bc = o_ref[...][None, :, :]
        x_ln_t_bf = (xhat * s_bc + o_bc).astype(jnp.bfloat16)

        # Single MXU systolic pass for d_proj_t and single MXU pass for dwt_acc.
        dy_2d = jnp.transpose(dy_bias_bf, (1, 2, 0)).reshape((bj * bi, h))
        if h < h_pad:
            dy_2d = jnp.pad(dy_2d, ((0, 0), (0, h_pad - h)))
        d_proj_t = jnp.dot(dy_2d, wt_pad_ref[...], preferred_element_type=jnp.float32).reshape((bj, bi, c))
        x_ln_t_2d = x_ln_t_bf.reshape((bj * bi, c))
        dwt_acc[...] = dwt_acc[...] + jnp.dot(dy_2d.T, x_ln_t_2d, preferred_element_type=jnp.float32)

        # Mirror upstream BF16 rounding before merging dy_norm_t.
        dx_ln_t = (dy_norm_t + d_proj_t.astype(jnp.bfloat16)).astype(jnp.float32)
        ds_acc[...] = ds_acc[...] + jnp.sum(dx_ln_t * xhat, axis=(0, 1), keepdims=True)[0]
        do_acc[...] = do_acc[...] + jnp.sum(dx_ln_t, axis=(0, 1), keepdims=True)[0]

        g = dx_ln_t * s_bc
        c1 = jnp.mean(g, axis=-1, keepdims=True)
        c2 = jnp.mean(g * xhat, axis=-1, keepdims=True)
        if dv_mask is not None:
            c2 = c2 * dv_mask
        dx_t = (g - c1 - xhat * c2) * rstd
        dx_ij = jnp.swapaxes(dx_t.astype(jnp.bfloat16), 0, 1)
        dx_ij_r = None
        if has_pd and dy_pnew_ref is not None:
            dx_sum = jnp.swapaxes(_round_pair_delta(dx_t, jnp.bfloat16), 0, 1) + dy_pnew_ref[...].astype(jnp.float32)
            dx_ij = dx_sum.astype(jnp.bfloat16)
            if has_res_add and dx_add_ref is not None:
                dx_ij_r = _round_pair_delta(dx_sum, jnp.bfloat16)
        if emit_dpd and dpd_ref is not None:
            dpd_ref[...] = dx_ij
        if has_res_add and dx_add_ref is not None:
            if dx_ij_r is None:
                dx_ij_r = jnp.swapaxes(_round_pair_delta(dx_t, jnp.bfloat16), 0, 1)
            dx_ij = (dx_ij_r + dx_add_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        dx_ref[...] = dx_ij

        @pl.when(k_idx == (steps - 1))
        def _flush():
            ds_out_ref[...] = ds_acc[...]
            do_out_ref[...] = do_acc[...]
            dwt_out_ref[...] = dwt_acc[...][:h, :][:, None, :]

    idx_2d = lambda k: (k // nj, k % nj)
    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bi, bj, c), lambda k: (*idx_2d(k), 0)),
        pl.BlockSpec((bj, bi, c), lambda k: (idx_2d(k)[1], idx_2d(k)[0], 0)),
        pl.BlockSpec((h, bj, bi), lambda k: (0, idx_2d(k)[1], idx_2d(k)[0])),
    ]
    if has_pd:
        in_specs.append(pl.BlockSpec((bi, bj, c), lambda k: (*idx_2d(k), 0)))
    if has_res_add:
        in_specs.append(pl.BlockSpec((bi, bj, c), lambda k: (*idx_2d(k), 0)))
    in_specs.extend([
        pl.BlockSpec((1, c), lambda k: (0, 0)),
        pl.BlockSpec((1, c), lambda k: (0, 0)),
        pl.BlockSpec((h_pad, c), lambda k: (0, 0)),
    ])

    out_shapes = [jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16)]
    out_specs = [pl.BlockSpec((bi, bj, c), lambda k: (*idx_2d(k), 0))]
    if emit_dpd:
        out_shapes.append(jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((bi, bj, c), lambda k: (*idx_2d(k), 0)))
    out_shapes.extend([
        jax.ShapeDtypeStruct((1, c), jnp.float32),
        jax.ShapeDtypeStruct((1, c), jnp.float32),
        jax.ShapeDtypeStruct((h, 1, c), jnp.float32),
    ])
    out_specs.extend([
        pl.BlockSpec((1, c), lambda k: (0, 0)),
        pl.BlockSpec((1, c), lambda k: (0, 0)),
        pl.BlockSpec((h, 1, c), lambda k: (0, 0, 0)),
    ])

    kname = f"tc2_tpu_ln_proj_bias_tr_bwd_n{n}_c{c}_h{h}_t{bi}x{bj}"
    if has_pd:
        kname += "_pd"
    if has_res_add:
        kname += "_ra"
    if fast_var:
        kname += "_fv"
    return pl.pallas_call(
        bwd_k,
        out_shape=tuple(out_shapes),
        grid=(steps,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=(
            pltpu.VMEM((1, c), jnp.float32),
            pltpu.VMEM((1, c), jnp.float32),
            pltpu.VMEM((h_pad, c), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


def _normalize_bias_chip_kind(chip_version: str | None) -> str:
    if chip_version is None:
        raw = _device_identity()
    else:
        raw = str(chip_version)
    low = raw.strip().lower()
    if "v6" in low or "trillium" in low or low == "6e":
        return "v6e"
    if "v5p" in low or low == "5p" or low == "tpu v5":
        return "v5p"
    return "v5e"


def pallas_ln_proj_bias_is_eligible(
    n: int,
    num_heads: int,
    *,
    transpose_in: bool = False,
    chip_version: str | None = None,
) -> bool:
    """Return True when ``pallas_ln_proj_bias_bf16`` passes live-calibrated per-SKU gates.

    Both four-head orientations and the eight-head MSA-row projection are
    eligible for N >= 64 whenever their MXU tiles fit the SKU's VMEM limit.
    """
    n_i = int(n)
    h_i = int(num_heads)
    if n_i < 64:
        return False
    chip = _normalize_bias_chip_kind(chip_version)
    vmem_avail = 64.0 if chip == "v5p" else 128.0
    is_v5p = chip == "v5p"
    if h_i == 4:
        if not transpose_in:
            bi, _ = _select_ln_proj_bias_tiles(
                n_i, 128, h_i, has_pd=False, chip_version=chip,
                vmem_mib_available=vmem_avail, is_v5p=is_v5p,
            )
            return bi > 0
        bi, bj, _ = _select_ln_proj_bias_transpose_tiles(
            n_i, 128, h_i, has_pd=False, chip_version=chip,
            vmem_mib_available=vmem_avail, is_v5p=is_v5p,
        )
        return bi > 0 and bj > 0
    if h_i == 8 and not transpose_in:
        bi, _ = _select_ln_proj_bias_tiles(
            n_i, 128, h_i, has_pd=False, chip_version=chip,
            vmem_mib_available=vmem_avail, is_v5p=is_v5p,
        )
        return bi > 0
    return False


def pallas_ln_proj_bias_bwd_dx(
    x: jax.Array,
    dy_bias: jax.Array,
    ln_scale: jax.Array,
    w_bias: jax.Array,
    *,
    dy_pair: jax.Array | None = None,
    dy_norm: jax.Array | None = None,
    dx_add: jax.Array | None = None,
    has_pd: bool = False,
    return_norm: bool = False,
    eps: float = 1e-5,
    use_fast_variance: bool = False,
    bi: int | None = None,
    interpret: bool | None = None,
):
    """Run activation-only ``ln_proj_bias`` Mosaic backward with optional fused ``dx_add``."""
    n, c = int(x.shape[0]), int(x.shape[2])
    h = int(w_bias.shape[1])
    if dx_add is not None and (dx_add.shape != x.shape):
        raise ValueError(f"Expected dx_add shape {x.shape}, got {dx_add.shape}")
    eff_dy_norm = dy_norm if dy_norm is not None else (dy_pair if (return_norm and not has_pd) else None)
    if has_pd and dy_pair is None:
        raise ValueError("dy_pair is required when has_pd=True")
    if return_norm and eff_dy_norm is None:
        raise ValueError("dy_norm (or dy_pair when has_pd=False) is required when return_norm=True")
    use_interp = resolve_interpret_mode(interpret)
    vmem_mib_avail, is_v5p = _is_v5p_hw()
    has_res_add = dx_add is not None
    eff_bi, vmem_lim = _select_ln_proj_bias_tiles(
        n, c, h,
        has_pd=has_pd,
        has_norm=return_norm,
        has_res_add=has_res_add,
        extra_out_pair=has_pd and has_res_add,
        vmem_mib_available=vmem_mib_avail,
        is_v5p=is_v5p,
        bi_override=bi,
    )
    if eff_bi <= 0 or (eff_bi != n and (eff_bi < 8 or eff_bi % 8 != 0)):
        raise ValueError(f"No valid Mosaic tile for ln_proj_bias_bwd_dx at N={n}, C={c}, H={h}")
    h_pad = _ln_proj_bias_h_pad(h)
    call = _cached_ln_proj_bias_bwd_act_call(
        n, c, h, eff_bi, vmem_lim, bool(has_pd), float(eps), bool(use_fast_variance),
        use_interp, bool(return_norm), has_res_add,
    )
    args: list[jax.Array] = [x.astype(jnp.bfloat16), dy_bias.astype(jnp.bfloat16)]
    if return_norm:
        assert eff_dy_norm is not None
        args.append(eff_dy_norm.astype(jnp.bfloat16))
    if has_pd:
        assert dy_pair is not None
        args.append(dy_pair.astype(jnp.bfloat16))
    if has_res_add:
        assert dx_add is not None
        args.append(dx_add.astype(jnp.bfloat16))
    args.extend([ln_scale.astype(jnp.float32)[None, :], _pad_w_bias_mxu(w_bias, h_pad).T])
    return call(*args)


def pallas_ln_proj_bias_transpose_bwd_dx(
    x: jax.Array,
    dy_norm_t: jax.Array,
    dy_bias: jax.Array,
    ln_scale: jax.Array,
    w_bias: jax.Array,
    *,
    dy_pnew: jax.Array | None = None,
    dx_add: jax.Array | None = None,
    eps: float = 1e-5,
    use_fast_variance: bool = False,
    bi: int | None = None,
    bj: int | None = None,
    interpret: bool | None = None,
):
    """Run activation-only transposed ``ln_proj_bias`` Mosaic backward with optional fused ``dx_add``."""
    n, c = int(x.shape[0]), int(x.shape[2])
    h = int(w_bias.shape[1])
    if dx_add is not None and (dx_add.shape != x.shape):
        raise ValueError(f"Expected dx_add shape {x.shape}, got {dx_add.shape}")
    has_pd = dy_pnew is not None
    has_res_add = dx_add is not None
    use_interp = resolve_interpret_mode(interpret)
    vmem_mib_avail, is_v5p = _is_v5p_hw()
    eff_bi, eff_bj, vmem_lim = _select_ln_proj_bias_transpose_tiles(
        n, c, h,
        has_pd=has_pd,
        has_res_add=has_res_add,
        extra_out_pair=has_pd and has_res_add,
        vmem_mib_available=vmem_mib_avail,
        is_v5p=is_v5p,
        bi_override=bi,
        bj_override=bj,
    )
    if (
        eff_bi <= 0
        or eff_bj <= 0
        or (eff_bi != n and eff_bi % 128 != 0)
        or (eff_bj != n and eff_bj % 8 != 0)
    ):
        raise ValueError(f"No valid Mosaic tile for ln_proj_bias_transpose_bwd_dx at N={n}, C={c}, H={h}")
    h_pad = _ln_proj_bias_h_pad(h)
    call = _cached_ln_proj_bias_transpose_bwd_act_call(
        n, c, h, eff_bi, eff_bj, vmem_lim, has_pd, float(eps), bool(use_fast_variance),
        use_interp, has_res_add,
    )
    args: list[jax.Array] = [
        x.astype(jnp.bfloat16), dy_norm_t.astype(jnp.bfloat16), dy_bias.astype(jnp.bfloat16)
    ]
    if has_pd:
        assert dy_pnew is not None
        args.append(dy_pnew.astype(jnp.bfloat16))
    if has_res_add:
        assert dx_add is not None
        args.append(dx_add.astype(jnp.bfloat16))
    args.extend([ln_scale.astype(jnp.float32)[None, :], _pad_w_bias_mxu(w_bias, h_pad).T])
    return call(*args)


def pallas_ln_proj_bias_bf16(
    pair: jax.Array,
    ln_scale: jax.Array,
    ln_offset: jax.Array,
    w_bias: jax.Array,
    *,
    pending_delta: jax.Array | None = None,
    eps: float = 1e-5,
    use_fast_variance: bool = False,
    transpose_in: bool = False,
    bi: int | None = None,
    bj: int | None = None,
    interpret: bool | None = None,
    act_only_bwd: bool = True,
    return_norm: bool = False,
    return_pair_passthrough: bool = False,
):
    """Fused Mosaic TPU ``LayerNorm(pair [+ pending_delta]) @ W_bias`` -> ``[H, N, N]``.

    Eliminates both the ``[N, N, C]`` normalized-pair HBM roundtrip and the
    ``[N, N, H] -> [H, N, N]`` HBM transpose by writing ``[H, bi, N]`` directly
    from VMEM (zero ``T(8, 128)`` padding on small ``H in {4, 8}``).

    When ``transpose_in=True`` (for ``TriangleAttentionEndingNode``), reads
    canonical ``pair`` ``[N, N, C]`` and emits the transposed normalized pair
    ``[N, N, C]`` plus ``[H, N, N]`` bias in ONE parallel Mosaic pass:
      - ``pending_delta is None`` -> ``(pair_normed_t, bias_t)``
      - ``pending_delta is not None`` -> ``(pair_new, pair_normed_t, bias_t)``

    When ``transpose_in=False`` (default):
      - ``pending_delta is None`` -> ``bias``, or ``(pair_normed, bias)`` with ``return_norm=True``
      - ``pending_delta is not None`` -> ``(pair_new, bias)``, or ``(pair_new, pair_normed, bias)`` with ``return_norm=True``

    When ``return_pair_passthrough=True``, prepends ``pair`` unchanged (zero HBM
    copy in forward) to the return tuple and fuses ``d_pair_pass`` directly into
    the backward Mosaic kernel as ``(dx_ln_bf16.astype(f32) + d_pair_pass.astype(f32)).astype(bf16)``
    to eliminate the standalone attention-boundary ``add_any`` pass.

    By default (``act_only_bwd=True``), backward emits ONLY activation
    cotangents from Mosaic TPU and computes ``dscale``, ``doffset``, and
    ``dw_bias`` in pure JAX so JAX/XLA 100% DCEs them when weights are frozen.
    ``defvjp(..., symbolic_zeros=True)`` skips dead ``d_pair_pass`` DMAs and
    dead parameter-gradient tracing automatically.
    """
    if pair.ndim != 3 or int(pair.shape[0]) != int(pair.shape[1]):
        raise ValueError(f"Expected square 3D pair tensor (N, N, C), got {pair.shape}")
    n, c = int(pair.shape[0]), int(pair.shape[2])
    if w_bias.ndim != 2 or int(w_bias.shape[0]) != c:
        raise ValueError(f"Expected w_bias shape ({c}, H), got {w_bias.shape}")
    h = int(w_bias.shape[1])
    if ln_scale.shape != (c,) or ln_offset.shape != (c,):
        raise ValueError(f"Expected ln_scale/ln_offset shape ({c},), got {ln_scale.shape}, {ln_offset.shape}")
    has_pd = pending_delta is not None
    if has_pd and pending_delta.shape != pair.shape:
        raise ValueError(f"Expected pending_delta shape {pair.shape}, got {pending_delta.shape}")

    use_interp = resolve_interpret_mode(interpret)
    vmem_mib_avail, is_v5p = _is_v5p_hw()
    eps32 = float(eps)
    fast_var = bool(use_fast_variance)
    tr_in = bool(transpose_in)
    pass_pair = bool(return_pair_passthrough)
    out_dt = pair.dtype
    s_dt, o_dt, w_dt = ln_scale.dtype, ln_offset.dtype, w_bias.dtype

    if tr_in:
        eff_bi, eff_bj, vmem_lim = _select_ln_proj_bias_transpose_tiles(
            n, c, h,
            has_pd=has_pd,
            has_res_add=pass_pair,
            extra_out_pair=has_pd and pass_pair,
            vmem_mib_available=vmem_mib_avail,
            is_v5p=is_v5p,
            bi_override=bi,
            bj_override=bj,
        )
        # Ensure Mosaic BlockSpec alignment rules hold even for unusual caller overrides.
        if (
            eff_bi <= 0
            or eff_bj <= 0
            or (eff_bi != n and eff_bi % 128 != 0)
            or (eff_bj != n and eff_bj % 8 != 0)
        ):
            return reference_ln_proj_bias(
                pair, ln_scale, ln_offset, w_bias,
                pending_delta=pending_delta,
                eps=eps32,
                use_fast_variance=fast_var,
                transpose_in=True,
                return_pair_passthrough=pass_pair,
            )
        use_act_only = bool(act_only_bwd)
        h_pad = _ln_proj_bias_h_pad(h)
        fwd_call = _cached_ln_proj_bias_transpose_fwd_call(
            n, c, h, eff_bi, eff_bj, vmem_lim, has_pd, eps32, fast_var, use_interp
        )

        @jax.custom_vjp
        def _op_tr(pi, si, oi, wi, pdi):
            s_1c = si.astype(jnp.float32)[None, :]
            o_1c = oi.astype(jnp.float32)[None, :]
            w_pad = _pad_w_bias_mxu(wi, h_pad)
            if has_pd:
                out_t = fwd_call(pi.astype(jnp.bfloat16), pdi.astype(jnp.bfloat16), s_1c, o_1c, w_pad)
            else:
                out_t = fwd_call(pi.astype(jnp.bfloat16), s_1c, o_1c, w_pad)
            return (_pair_passthrough(pi, out_t[-1]), *out_t) if pass_pair else out_t

        def _fwd_tr(pi, si, oi, wi, pdi):
            piv, siv, oiv, wiv, pdiv = pi.value, si.value, oi.value, wi.value, pdi.value
            pert = (pi.perturbed, si.perturbed, oi.perturbed, wi.perturbed, pdi.perturbed)
            out = _op_tr(piv, siv, oiv, wiv, pdiv)
            saved_x = (out[1] if pass_pair else out[0]) if has_pd else piv.astype(jnp.bfloat16)
            return out, (saved_x, siv, oiv, wiv, pert)

        def _bwd_tr(res, ct):
            saved_x, si, oi, wi, (px, ps, po, pw, ppd) = res
            if pass_pair:
                dy_pass, *ct_rest = ct
                use_res_add = not _is_sym_zero(dy_pass)
            else:
                dy_pass = None
                ct_rest = ct
                use_res_add = False
            if has_pd:
                dy_pnew, dy_norm_t, dy_bias = ct_rest
                pnew_zero = _is_sym_zero(dy_pnew)
            else:
                dy_pnew = None
                dy_norm_t, dy_bias = ct_rest
                pnew_zero = True
            norm_zero = _is_sym_zero(dy_norm_t)
            bias_zero = _is_sym_zero(dy_bias)

            if norm_zero and bias_zero and pnew_zero:
                if not px:
                    dx_ret = None
                elif use_res_add:
                    dx_ret = dy_pass.astype(out_dt)
                else:
                    dx_ret = _sym_zero_like(saved_x.shape, out_dt)
                ds_ret = _sym_zero_like(si.shape, s_dt) if ps else None
                do_ret = _sym_zero_like(oi.shape, o_dt) if po else None
                dw_ret = _sym_zero_like(wi.shape, w_dt) if pw else None
                dpd_ret = _sym_zero_like(saved_x.shape, pending_delta.dtype) if (has_pd and ppd) else None
                return dx_ret, ds_ret, do_ret, dw_ret, dpd_ret

            dy_norm_bf = (
                jnp.zeros(saved_x.shape, jnp.bfloat16) if norm_zero else dy_norm_t.astype(jnp.bfloat16)
            )
            dy_bias_bf = (
                jnp.zeros((h, n, n), jnp.bfloat16) if bias_zero else dy_bias.astype(jnp.bfloat16)
            )
            dy_pnew_bf = (
                None if not has_pd else (
                    jnp.zeros(saved_x.shape, jnp.bfloat16) if pnew_zero else dy_pnew.astype(jnp.bfloat16)
                )
            )
            s_1c = si.astype(jnp.float32)[None, :]
            o_1c = oi.astype(jnp.float32)[None, :]
            wt_pad = _pad_w_bias_mxu(wi, h_pad).T

            if use_act_only:
                if px or (has_pd and ppd):
                    bwd_dx_call = _cached_ln_proj_bias_transpose_bwd_act_call(
                        n, c, h, eff_bi, eff_bj, vmem_lim, has_pd, eps32, fast_var, use_interp, use_res_add
                    )
                    bwd_args: list[jax.Array] = [saved_x, dy_norm_bf, dy_bias_bf]
                    if has_pd:
                        bwd_args.append(dy_pnew_bf)
                    if use_res_add:
                        bwd_args.append(dy_pass.astype(jnp.bfloat16))
                    bwd_args.extend([s_1c, wt_pad])
                    bwd_out = bwd_dx_call(*bwd_args)
                    if has_pd and use_res_add:
                        dx_tot, d_pnew = bwd_out
                        dx_out = dx_tot.astype(out_dt) if px else None
                        dpd_out = d_pnew.astype(pending_delta.dtype) if ppd else None
                    else:
                        dx_out = bwd_out.astype(out_dt) if px else None
                        dpd_out = bwd_out.astype(pending_delta.dtype) if (has_pd and ppd) else None
                else:
                    dx_out = None
                    dpd_out = None

                if ps or po or pw:
                    # Pure-JAX param grads: skipped completely when weights are unperturbed/frozen.
                    # Mirror BF16 weight & projection-cotangent rounding before merging dy_norm_bf.
                    xt_f = jnp.swapaxes(saved_x, 0, 1).astype(jnp.float32)
                    diff, var, _ = _ln_stats(xt_f, fast_var)
                    rstd = jax.lax.rsqrt(var + eps32)
                    xhat = diff * rstd
                    x_ln_t_f = (xhat * s_1c[None, :, :] + o_1c[None, :, :]).astype(jnp.bfloat16).astype(jnp.float32)
                    dy_bias_f = dy_bias_bf.astype(jnp.float32)
                    w_f = wi.astype(jnp.bfloat16).astype(jnp.float32)
                    dw = jnp.einsum("hqk,qkc->ch", dy_bias_f, x_ln_t_f).astype(w_dt) if pw else None
                    if ps or po:
                        d_proj_t_bf = jnp.einsum("hqk,ch->qkc", dy_bias_f, w_f).astype(jnp.bfloat16)
                        dx_ln_t = (dy_norm_bf + d_proj_t_bf).astype(jnp.float32)
                        ds = jnp.sum(dx_ln_t * xhat, axis=(0, 1)).astype(s_dt) if ps else None
                        do = jnp.sum(dx_ln_t, axis=(0, 1)).astype(o_dt) if po else None
                    else:
                        ds = do = None
                else:
                    ds = do = dw = None
                return dx_out, ds, do, dw, dpd_out

            bwd_tr_full_call = _cached_ln_proj_bias_transpose_bwd_call(
                n, c, h, eff_bi, eff_bj, vmem_lim, has_pd, eps32, fast_var, use_interp, use_res_add
            )
            full_args: list[jax.Array] = [saved_x, dy_norm_bf, dy_bias_bf]
            if has_pd:
                full_args.append(dy_pnew_bf)
            if use_res_add:
                full_args.append(dy_pass.astype(jnp.bfloat16))
            full_args.extend([s_1c, o_1c, wt_pad])
            full_out = bwd_tr_full_call(*full_args)
            if has_pd and use_res_add:
                dx, d_pnew, ds, do, dwt = full_out
                dx_out = dx.astype(out_dt) if px else None
                dpd_out = d_pnew.astype(pending_delta.dtype) if ppd else None
            else:
                dx, ds, do, dwt = full_out
                dx_out = dx.astype(out_dt) if px else None
                dpd_out = dx.astype(pending_delta.dtype) if (has_pd and ppd) else None
            dw = dwt[:, 0, :].T.astype(w_dt) if pw else None
            return dx_out, (ds[0].astype(s_dt) if ps else None), (do[0].astype(o_dt) if po else None), dw, dpd_out

        _op_tr.defvjp(_fwd_tr, _bwd_tr, symbolic_zeros=True)
        pd_arg = pending_delta if has_pd else jnp.zeros((), dtype=jnp.float32)
        out = _op_tr(pair, ln_scale, ln_offset, w_bias, pd_arg)
        if pass_pair:
            return (out[0], *(t.astype(out_dt) for t in out[1:]))
        if has_pd:
            return out[0].astype(out_dt), out[1].astype(out_dt), out[2].astype(out_dt)
        return out[0].astype(out_dt), out[1].astype(out_dt)

    eff_bi, vmem_lim = _select_ln_proj_bias_tiles(
        n, c, h,
        has_pd=has_pd,
        has_norm=return_norm,
        has_res_add=pass_pair,
        extra_out_pair=has_pd and pass_pair,
        vmem_mib_available=vmem_mib_avail,
        is_v5p=is_v5p,
        bi_override=bi,
    )
    if eff_bi <= 0 or (eff_bi != n and (eff_bi < 8 or eff_bi % 8 != 0)):
        return reference_ln_proj_bias(
            pair, ln_scale, ln_offset, w_bias,
            pending_delta=pending_delta,
            eps=eps32,
            use_fast_variance=fast_var,
            transpose_in=False,
            return_norm=return_norm,
            return_pair_passthrough=pass_pair,
        )
    use_act_only = bool(act_only_bwd)
    fwd_call = _cached_ln_proj_bias_fwd_call(n, c, h, eff_bi, vmem_lim, has_pd, eps32, fast_var, use_interp, return_norm)
    h_pad = _ln_proj_bias_h_pad(h)

    @jax.custom_vjp
    def _op(pi, si, oi, wi, pdi):
        s_1c = si.astype(jnp.float32)[None, :]
        o_1c = oi.astype(jnp.float32)[None, :]
        w_pad = _pad_w_bias_mxu(wi, h_pad)
        if has_pd:
            out_f = fwd_call(pi.astype(jnp.bfloat16), pdi.astype(jnp.bfloat16), s_1c, o_1c, w_pad)
        else:
            out_f = fwd_call(pi.astype(jnp.bfloat16), s_1c, o_1c, w_pad)
        if pass_pair:
            if has_pd or return_norm:
                return (_pair_passthrough(pi, out_f[-1]), *out_f)
            return (_pair_passthrough(pi, out_f), out_f)
        return out_f

    def _fwd(pi, si, oi, wi, pdi):
        piv, siv, oiv, wiv, pdiv = pi.value, si.value, oi.value, wi.value, pdi.value
        pert = (pi.perturbed, si.perturbed, oi.perturbed, wi.perturbed, pdi.perturbed)
        out = _op(piv, siv, oiv, wiv, pdiv)
        saved_x = (out[1] if pass_pair else out[0]) if has_pd else piv.astype(jnp.bfloat16)
        return out, (saved_x, siv, oiv, wiv, pert)

    def _bwd(res, ct):
        saved_x, si, oi, wi, (px, ps, po, pw, ppd) = res
        if pass_pair:
            dy_pass, *ct_rest = ct
            use_res_add = not _is_sym_zero(dy_pass)
        else:
            dy_pass = None
            ct_rest = ct
            use_res_add = False
        if has_pd and return_norm:
            dy_pnew, dy_norm, dy_bias = ct_rest
        elif has_pd:
            dy_pnew, dy_bias = ct_rest
            dy_norm = None
        elif return_norm:
            dy_pnew = None
            dy_norm, dy_bias = ct_rest
        else:
            dy_pnew = None
            dy_norm = None
            dy_bias = ct_rest[0] if pass_pair else ct_rest
        pnew_zero = True if not has_pd else _is_sym_zero(dy_pnew)
        norm_zero = True if not return_norm else _is_sym_zero(dy_norm)
        bias_zero = _is_sym_zero(dy_bias)

        if pnew_zero and norm_zero and bias_zero:
            if not px:
                dx_ret = None
            elif use_res_add:
                dx_ret = dy_pass.astype(out_dt)
            else:
                dx_ret = _sym_zero_like(saved_x.shape, out_dt)
            ds_ret = _sym_zero_like(si.shape, s_dt) if ps else None
            do_ret = _sym_zero_like(oi.shape, o_dt) if po else None
            dw_ret = _sym_zero_like(wi.shape, w_dt) if pw else None
            dpd_ret = _sym_zero_like(saved_x.shape, pending_delta.dtype) if (has_pd and ppd) else None
            return dx_ret, ds_ret, do_ret, dw_ret, dpd_ret

        dy_bias_bf = jnp.zeros((h, n, n), jnp.bfloat16) if bias_zero else dy_bias.astype(jnp.bfloat16)
        dy_norm_bf = (
            None if not return_norm else (
                jnp.zeros(saved_x.shape, jnp.bfloat16) if norm_zero else dy_norm.astype(jnp.bfloat16)
            )
        )
        dy_pnew_bf = (
            None if not has_pd else (
                jnp.zeros(saved_x.shape, jnp.bfloat16) if pnew_zero else dy_pnew.astype(jnp.bfloat16)
            )
        )
        s_1c = si.astype(jnp.float32)[None, :]
        o_1c = oi.astype(jnp.float32)[None, :]
        wt_pad = _pad_w_bias_mxu(wi, h_pad).T
        # Skip dy_norm DMA completely when return_norm=True and dy_norm is SymbolicZero.
        eff_ret_norm = bool(return_norm and not norm_zero)

        if use_act_only:
            if px or (has_pd and ppd):
                bwd_dx_call = _cached_ln_proj_bias_bwd_act_call(
                    n, c, h, eff_bi, vmem_lim, has_pd, eps32, fast_var, use_interp, eff_ret_norm, use_res_add
                )
                bwd_args: list[jax.Array] = [saved_x, dy_bias_bf]
                if eff_ret_norm:
                    bwd_args.append(dy_norm_bf)
                if has_pd:
                    bwd_args.append(dy_pnew_bf)
                if use_res_add:
                    bwd_args.append(dy_pass.astype(jnp.bfloat16))
                bwd_args.extend([s_1c, wt_pad])
                bwd_out = bwd_dx_call(*bwd_args)
                if has_pd and use_res_add:
                    dx_tot, d_pnew = bwd_out
                    dx_out = dx_tot.astype(out_dt) if px else None
                    dpd_out = d_pnew.astype(pending_delta.dtype) if ppd else None
                else:
                    dx_out = bwd_out.astype(out_dt) if px else None
                    dpd_out = bwd_out.astype(pending_delta.dtype) if (has_pd and ppd) else None
            else:
                dx_out = None
                dpd_out = None

            if ps or po or pw:
                # Pure-JAX param grads: skipped completely when weights are unperturbed/frozen.
                xf = saved_x.astype(jnp.float32)
                diff, var, _ = _ln_stats(xf, fast_var)
                rstd = jax.lax.rsqrt(var + eps32)
                xhat = diff * rstd
                x_ln_f = (xhat * s_1c[None, :, :] + o_1c[None, :, :]).astype(jnp.bfloat16).astype(jnp.float32)
                dy_bias_f = dy_bias_bf.astype(jnp.float32)
                w_f = wi.astype(jnp.bfloat16).astype(jnp.float32)
                dw = jnp.einsum("hqk,qkc->ch", dy_bias_f, x_ln_f).astype(w_dt) if pw else None
                if ps or po:
                    dx_ln = jnp.einsum("hqk,ch->qkc", dy_bias_f, w_f)
                    if eff_ret_norm:
                        dx_ln = _round_pair_delta(
                            _round_pair_delta(dx_ln, jnp.bfloat16) + dy_norm_bf.astype(jnp.float32),
                            jnp.bfloat16,
                        )
                    else:
                        dx_ln = _round_pair_delta(dx_ln, jnp.bfloat16)
                    ds = jnp.sum(dx_ln * xhat, axis=(0, 1)).astype(s_dt) if ps else None
                    do = jnp.sum(dx_ln, axis=(0, 1)).astype(o_dt) if po else None
                else:
                    ds = do = None
            else:
                ds = do = dw = None
            return dx_out, ds, do, dw, dpd_out

        bwd_call = _cached_ln_proj_bias_bwd_call(
            n, c, h, eff_bi, vmem_lim, has_pd, eps32, fast_var, use_interp, use_res_add, eff_ret_norm
        )
        full_args: list[jax.Array] = [saved_x, dy_bias_bf]
        if eff_ret_norm:
            full_args.append(dy_norm_bf)
        if has_pd:
            full_args.append(dy_pnew_bf)
        if use_res_add:
            full_args.append(dy_pass.astype(jnp.bfloat16))
        full_args.extend([s_1c, o_1c, wt_pad])
        full_out = bwd_call(*full_args)
        if has_pd and use_res_add:
            dx, d_pnew, ds, do, dwt = full_out
            dx_out = dx.astype(out_dt) if px else None
            dpd_out = d_pnew.astype(pending_delta.dtype) if ppd else None
        else:
            dx, ds, do, dwt = full_out
            dx_out = dx.astype(out_dt) if px else None
            dpd_out = dx.astype(pending_delta.dtype) if (has_pd and ppd) else None
        dw = dwt[:, 0, :].T.astype(w_dt) if pw else None
        return dx_out, (ds[0].astype(s_dt) if ps else None), (do[0].astype(o_dt) if po else None), dw, dpd_out

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    pd_arg = pending_delta if has_pd else jnp.zeros((), dtype=jnp.float32)
    out = _op(pair, ln_scale, ln_offset, w_bias, pd_arg)
    if pass_pair:
        return (out[0], *(t.astype(out_dt) for t in out[1:]))
    if has_pd and return_norm:
        return out[0].astype(out_dt), out[1].astype(out_dt), out[2].astype(out_dt)
    if has_pd or return_norm:
        return out[0].astype(out_dt), out[1].astype(out_dt)
    return out.astype(out_dt)


def reference_ln_proj_bias(
    pair: jax.Array,
    ln_scale: jax.Array,
    ln_offset: jax.Array,
    w_bias: jax.Array,
    *,
    pending_delta: jax.Array | None = None,
    eps: float = 1e-5,
    use_fast_variance: bool = False,
    transpose_in: bool = False,
    return_norm: bool = False,
    return_pair_passthrough: bool = False,
):
    """Exact AF2 BF16 reference for ``einsum('qkc,ch->hqk', LN(pair [+ pd]), w_bias)``."""
    pnew = pair if pending_delta is None else (pair.astype(jnp.float32) + pending_delta.astype(jnp.float32)).astype(pair.dtype)
    x_in = jnp.swapaxes(pnew, 0, 1) if transpose_in else pnew
    diff, var, _ = _ln_stats(x_in.astype(jnp.float32), bool(use_fast_variance))
    x_ln = (
        diff * jax.lax.rsqrt(var + float(eps)) * ln_scale.astype(jnp.float32)
        + ln_offset.astype(jnp.float32)
    ).astype(jnp.bfloat16)
    bias = jnp.einsum(
        "qkc,ch->hqk",
        x_ln.astype(jnp.float32),
        w_bias.astype(jnp.bfloat16).astype(jnp.float32),
    ).astype(pair.dtype)
    if transpose_in:
        base = (pnew, x_ln.astype(pair.dtype), bias) if pending_delta is not None else (x_ln.astype(pair.dtype), bias)
        return (pair, *base) if return_pair_passthrough else base
    if pending_delta is not None:
        base = (pnew, x_ln.astype(pair.dtype), bias) if return_norm else (pnew, bias)
        return (pair, *base) if return_pair_passthrough else base
    if return_norm:
        base = (x_ln.astype(pair.dtype), bias)
        return (pair, *base) if return_pair_passthrough else base
    return (pair, bias) if return_pair_passthrough else bias


# ---------------------------------------------------------------------------
# Fused Mosaic TPU OuterProductMean Epilogue (zero [N, N, 1024] HBM)
# ---------------------------------------------------------------------------


def _opm_canonicalize_drop_scale(
    drop_scale: jax.Array | None, n: int, z: int
) -> tuple[jax.Array, str]:
    """Canonicalize ``drop_scale`` broadcastable to ``(N, N, Z)`` without ``i1`` BlockSpecs."""
    if drop_scale is None:
        return jnp.zeros((1, z), dtype=jnp.float32), "none"
    arr = drop_scale.astype(jnp.float32) if drop_scale.dtype == jnp.bool_ else drop_scale
    if arr.ndim < 3:
        arr = arr.reshape((1,) * (3 - arr.ndim) + tuple(arr.shape))
    s0, s1, s2 = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    if s2 == 1:
        arr = jnp.broadcast_to(arr, (s0, s1, z))
    if (s0, s1) == (1, 1):
        return arr.reshape((1, z)), "chan"
    if (s0, s1) == (1, n):
        return arr.reshape((1, n, z)), "row"
    if (s0, s1) == (n, 1):
        return arr.reshape((n, z)), "col"
    return arr.reshape((n, n, z)), "full"


def _opm_unpack_drop_tile(ds_tile: jax.Array, drop_kind: str) -> jax.Array:
    arr = ds_tile.astype(jnp.float32)
    if drop_kind == "chan":
        return arr[None, :, :]
    if drop_kind == "col":
        return arr[:, None, :]
    return arr


def _opm_drop_block_spec(pl, drop_kind: str, bi: int, bj: int, z: int):
    if drop_kind == "full":
        return pl.BlockSpec((bi, bj, z), lambda jj, ii: (ii, jj, 0))
    if drop_kind == "row":
        return pl.BlockSpec((1, bj, z), lambda jj, ii: (0, jj, 0))
    if drop_kind == "col":
        return pl.BlockSpec((bi, z), lambda jj, ii: (ii, 0))
    return pl.BlockSpec((1, z), lambda jj, ii: (0, 0))


def _opm_drop_tile_bytes(drop_kind: str, bi: int, bj: int, z: int, elem_bytes: int) -> int:
    if drop_kind == "full":
        return 2 * bi * bj * z * elem_bytes
    if drop_kind == "row":
        return 2 * bj * z * elem_bytes
    if drop_kind == "col":
        return 2 * bi * z * elem_bytes
    if drop_kind == "chan":
        return 2 * z * elem_bytes
    return 0


def _select_opm_tiles(
    s: int,
    n: int,
    c: int,
    z: int,
    *,
    vmem_mib_available: float = 128.0,
    is_v5p: bool = False,
    bi_override: int | None = None,
    bj_override: int | None = None,
    has_res: bool = False,
    drop_kind: str = "none",
    drop_itemsize: int = 4,
    chip_version: str | None = None,
) -> tuple[int, int, int]:
    """Select Mosaic-valid ``(bi, bj, vmem_limit_mib)`` for factorized OPM epilogue.

    ``inv_norm`` is 2D ``[N, N]``, so Mosaic TPU requires ``bj == N`` or ``bj % 128 == 0``.
    """
    vmem_cap = _ln_proj_bias_vmem_cap_mib(vmem_mib_available, is_v5p, chip_version)
    vmem_lim = max(8, min(vmem_cap, int(float(vmem_mib_available) * 0.82)))
    if bj_override is not None:
        bj = max(1, min(int(bj_override), n))
    elif n <= 192 and (not is_v5p or n <= 128):
        bj = n
    else:
        bj = 128

    if bi_override is not None:
        bi = max(1, min(int(bi_override), n))
    elif n < 8:
        bi = n
    elif n <= 64:
        bi = min(32, max(8, (n // 8) * 8))
    else:
        bi = 32 if (not is_v5p and s <= 2 and bj <= 128) else 16

    budget_b = int(vmem_lim * 1024 * 1024 * 0.80)

    def _est_bwd(bi_v: int, bj_v: int) -> int:
        # m_scratch[S,C,bj*Z] bf16 + g_acc[S,C,bj*Z] f32 + dp/proj/d_proj + dW[C,C*Z] + drop_scale
        m_b = s * c * bj_v * z * 2
        g_b = s * c * bj_v * z * 4
        tile_b = bi_v * bj_v * z * 10
        dw_b = c * c * z * 8
        drop_b = _opm_drop_tile_bytes(drop_kind, bi_v, bj_v, z, int(drop_itemsize))
        return m_b + g_b + tile_b + dw_b + drop_b

    def _est_fwd(bi_v: int, bj_v: int) -> int:
        m_b = s * c * bj_v * z * 2
        tile_b = bi_v * bj_v * z * (8 if has_res else 4)
        w_b = c * c * z * 4
        drop_b = _opm_drop_tile_bytes(drop_kind, bi_v, bj_v, z, int(drop_itemsize))
        return m_b + tile_b + w_b + drop_b

    def _est(bi_v: int, bj_v: int) -> int:
        return max(_est_fwd(bi_v, bj_v), _est_bwd(bi_v, bj_v))

    def _shrink_bi(cur_bi: int, cur_bj: int) -> int:
        if _est(cur_bi, cur_bj) <= budget_b:
            return cur_bi
        # Shrink strictly through Mosaic-valid multiples of 8 (preferring exact divisors of N).
        cands = [cand for cand in range((cur_bi // 8) * 8, 7, -8) if cand <= cur_bi]
        if not cands:
            return 0
        div_cands = [cand for cand in cands if n % cand == 0]
        for cand in div_cands + [cand for cand in cands if cand not in div_cands]:
            if _est(cand, cur_bj) <= budget_b:
                return cand
        return 0

    if n < 8:
        if _est(bi, bj) > budget_b:
            return 0, 0, int(vmem_lim)
        return int(bi), int(bj), int(vmem_lim)

    picked_bi = _shrink_bi(bi, bj)
    if picked_bi == 0 and bj > 128 and n > 128:
        bj = 128
        picked_bi = _shrink_bi(bi, bj)
    if picked_bi == 0:
        return 0, 0, int(vmem_lim)
    return int(picked_bi), int(bj), int(vmem_lim)


@functools.lru_cache(maxsize=64)
def _cached_opm_fwd_call(
    s: int,
    n: int,
    c: int,
    z: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    has_pair_act: bool,
    has_bias: bool,
    interpret: bool,
    drop_kind: str = "none",
    round_delta: bool = False,
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    ni = (n + bi - 1) // bi
    nj = (n + bj - 1) // bj
    need_j_mask = (n % bj) != 0
    cz = c * z
    has_drop = drop_kind != "none"

    def fwd_k(*refs):
        idx = 0
        l_ref = refs[idx]
        r_ref = refs[idx + 1]
        wdcz_ref = refs[idx + 2]
        inv_ref = refs[idx + 3]
        idx += 4
        b_ref = refs[idx] if has_bias else None
        idx += 1 if has_bias else 0
        pa_ref = refs[idx] if has_pair_act else None
        idx += 1 if has_pair_act else 0
        ds_ref = refs[idx] if has_drop else None
        idx += 1 if has_drop else 0
        out_ref = refs[idx]
        m_scratch = refs[idx + 1]

        jj = pl.program_id(0)
        ii = pl.program_id(1)

        @pl.when(ii == 0)
        def _build_m():
            wdcz = wdcz_ref[...]  # [C, C*Z] bf16
            if need_j_mask:
                jm = (jj * bj + jax.lax.broadcasted_iota(jnp.int32, (bj, c), 0)) < n
            else:
                jm = None
            for ss in range(s):
                r_s = r_ref[ss].astype(jnp.bfloat16)  # [bj, C]
                if jm is not None:
                    r_s = jnp.where(jm, r_s, 0.0)
                m_jcz = jnp.dot(r_s, wdcz, preferred_element_type=jnp.float32)  # [bj, C*Z]
                m_cjz = jnp.transpose(m_jcz.reshape((bj, c, z)), (1, 0, 2)).reshape((c, bj * z))
                m_scratch[ss] = m_cjz.astype(jnp.bfloat16)

        proj = jnp.zeros((bi, bj * z), dtype=jnp.float32)
        for ss in range(s):
            l_s = l_ref[ss].astype(jnp.bfloat16)  # [bi, C]
            proj = proj + jnp.dot(l_s, m_scratch[ss], preferred_element_type=jnp.float32)
        proj3 = proj.reshape((bi, bj, z))
        if has_bias and b_ref is not None:
            proj3 = proj3 + b_ref[...][None, :, :]
        proj3 = proj3 * inv_ref[...][:, :, None].astype(jnp.float32)
        if round_delta or has_drop:
            # Consistent AF2 BF16 OPM delta boundary (independent of drop_scale being None vs 1).
            proj3 = proj3.astype(jnp.bfloat16).astype(jnp.float32)
        if has_drop and ds_ref is not None:
            proj3 = proj3 * _opm_unpack_drop_tile(ds_ref[...], drop_kind)
        if has_pair_act and pa_ref is not None:
            proj3 = proj3 + pa_ref[...].astype(jnp.float32)
        out_ref[...] = proj3.astype(jnp.bfloat16)

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((s, bi, c), lambda jj, ii: (0, ii, 0)),
        pl.BlockSpec((s, bj, c), lambda jj, ii: (0, jj, 0)),
        pl.BlockSpec((c, cz), lambda jj, ii: (0, 0)),
        pl.BlockSpec((bi, bj), lambda jj, ii: (ii, jj)),
    ]
    if has_bias:
        in_specs.append(pl.BlockSpec((1, z), lambda jj, ii: (0, 0)))
    if has_pair_act:
        in_specs.append(pl.BlockSpec((bi, bj, z), lambda jj, ii: (ii, jj, 0)))
    if has_drop:
        in_specs.append(_opm_drop_block_spec(pl, drop_kind, bi, bj, z))

    kname = f"tc2_tpu_opm_epi_fwd_s{s}_n{n}_c{c}_z{z}_t{bi}x{bj}"
    if has_pair_act:
        kname += "_pa"
    if has_drop:
        kname += f"_dr_{drop_kind}"
    elif round_delta:
        kname += "_rd"
    return pl.pallas_call(
        fwd_k,
        out_shape=jax.ShapeDtypeStruct((n, n, z), jnp.bfloat16),
        grid=(nj, ni),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((bi, bj, z), lambda jj, ii: (ii, jj, 0)),
        scratch_shapes=(pltpu.VMEM((s, c, bj * z), jnp.bfloat16),),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_opm_bwd_call(
    s: int,
    n: int,
    c: int,
    z: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    has_bias: bool,
    interpret: bool,
    drop_kind: str = "none",
):
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    ni = (n + bi - 1) // bi
    nj = (n + bj - 1) // bj
    need_i_mask = (n % bi) != 0
    need_j_mask = (n % bj) != 0
    cz = c * z
    has_drop = drop_kind != "none"

    def bwd_k(*refs):
        idx = 0
        l_ref = refs[idx]
        r_ref = refs[idx + 1]
        wdcz_ref = refs[idx + 2]
        inv_ref = refs[idx + 3]
        dp_ref = refs[idx + 4]
        idx += 5
        b_ref = refs[idx] if has_bias else None
        idx += 1 if has_bias else 0
        ds_ref = refs[idx] if has_drop else None
        idx += 1 if has_drop else 0

        dl_part_ref = refs[idx]
        dr_ref = refs[idx + 1]
        dw_part_ref = refs[idx + 2]
        dinv_ref = refs[idx + 3]
        idx += 4
        db_part_ref = refs[idx] if has_bias else None
        idx += 1 if has_bias else 0

        m_scratch = refs[idx]
        g_acc = refs[idx + 1]
        db_acc = refs[idx + 2] if has_bias else None

        jj = pl.program_id(0)
        ii = pl.program_id(1)

        if need_j_mask:
            jm_bjc = (jj * bj + jax.lax.broadcasted_iota(jnp.int32, (bj, c), 0)) < n
            jm_bibj = (jj * bj + jax.lax.broadcasted_iota(jnp.int32, (bi, bj), 1)) < n
            jm_bibjz = (jj * bj + jax.lax.broadcasted_iota(jnp.int32, (bi, bj, z), 1)) < n
        else:
            jm_bjc = None
            jm_bibj = None
            jm_bibjz = None
        if need_i_mask:
            im_bic = (ii * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, c), 0)) < n
            im_bibj = (ii * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, bj), 0)) < n
            im_bibjz = (ii * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, bj, z), 0)) < n
        else:
            im_bic = None
            im_bibj = None
            im_bibjz = None

        @pl.when(ii == 0)
        def _init_col():
            wdcz = wdcz_ref[...]  # [C, C*Z] bf16
            for ss in range(s):
                r_s = r_ref[ss].astype(jnp.bfloat16)
                if jm_bjc is not None:
                    r_s = jnp.where(jm_bjc, r_s, 0.0)
                m_jcz = jnp.dot(r_s, wdcz, preferred_element_type=jnp.float32)
                m_cjz = jnp.transpose(m_jcz.reshape((bj, c, z)), (1, 0, 2)).reshape((c, bj * z))
                m_scratch[ss] = m_cjz.astype(jnp.bfloat16)
                g_acc[ss] = jnp.zeros((c, bj * z), dtype=jnp.float32)
            if has_bias and db_acc is not None:
                db_acc[...] = jnp.zeros((1, z), dtype=jnp.float32)

        dp_f = dp_ref[...].astype(jnp.float32)  # [bi, bj, Z]
        if has_drop and ds_ref is not None:
            dp_f = (dp_f * _opm_unpack_drop_tile(ds_ref[...], drop_kind)).astype(jnp.bfloat16).astype(jnp.float32)
        inv_f = inv_ref[...].astype(jnp.float32)  # [bi, bj]
        if im_bibjz is not None and im_bibj is not None:
            dp_f = jnp.where(im_bibjz, dp_f, 0.0)
            inv_f = jnp.where(im_bibj, inv_f, 0.0)
        if jm_bibjz is not None and jm_bibj is not None:
            dp_f = jnp.where(jm_bibjz, dp_f, 0.0)
            inv_f = jnp.where(jm_bibj, inv_f, 0.0)

        d_proj_f = dp_f * inv_f[:, :, None]
        d_proj_bf = d_proj_f.reshape((bi, bj * z)).astype(jnp.bfloat16)

        if has_bias and db_acc is not None:
            db_acc[...] = db_acc[...] + jnp.sum(d_proj_f, axis=(0, 1), keepdims=True)[0]

        # Recompute proj in VMEM (zero [N, N, Z] HBM save) for exact d_inv_norm.
        proj = jnp.zeros((bi, bj * z), dtype=jnp.float32)
        for ss in range(s):
            l_s = l_ref[ss].astype(jnp.bfloat16)
            if im_bic is not None:
                l_s = jnp.where(im_bic, l_s, 0.0)
            m_s = m_scratch[ss]  # [C, bj*Z] bf16
            proj = proj + jnp.dot(l_s, m_s, preferred_element_type=jnp.float32)
            dl_part_ref[0, ss] = jnp.dot(d_proj_bf, m_s.T, preferred_element_type=jnp.float32)
            g_acc[ss] = g_acc[ss] + jnp.dot(l_s.T, d_proj_bf, preferred_element_type=jnp.float32)

        proj3 = proj.reshape((bi, bj, z))
        if has_bias and b_ref is not None:
            proj3 = proj3 + b_ref[...][None, :, :]
        dinv_ref[...] = jnp.sum(dp_f * proj3, axis=-1)

        @pl.when(ii == (ni - 1))
        def _flush_col():
            wdcz = wdcz_ref[...]  # [C, C*Z] bf16
            dw_acc = jnp.zeros((c, cz), dtype=jnp.float32)
            for ss in range(s):
                r_s = r_ref[ss].astype(jnp.bfloat16)
                if jm_bjc is not None:
                    r_s = jnp.where(jm_bjc, r_s, 0.0)
                g_s_bf = g_acc[ss].astype(jnp.bfloat16)  # [C, bj*Z]
                g_jcz = jnp.transpose(g_s_bf.reshape((c, bj, z)), (1, 0, 2)).reshape((bj, cz))
                dw_acc = dw_acc + jnp.dot(r_s.T, g_jcz, preferred_element_type=jnp.float32)
                dr_ref[ss] = jnp.dot(g_jcz, wdcz.T, preferred_element_type=jnp.float32)
            dw_part_ref[0] = dw_acc
            if has_bias and db_part_ref is not None and db_acc is not None:
                db_part_ref[0] = db_acc[...]

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((s, bi, c), lambda jj, ii: (0, ii, 0)),
        pl.BlockSpec((s, bj, c), lambda jj, ii: (0, jj, 0)),
        pl.BlockSpec((c, cz), lambda jj, ii: (0, 0)),
        pl.BlockSpec((bi, bj), lambda jj, ii: (ii, jj)),
        pl.BlockSpec((bi, bj, z), lambda jj, ii: (ii, jj, 0)),
    ]
    if has_bias:
        in_specs.append(pl.BlockSpec((1, z), lambda jj, ii: (0, 0)))
    if has_drop:
        in_specs.append(_opm_drop_block_spec(pl, drop_kind, bi, bj, z))

    out_shapes: list[jax.ShapeDtypeStruct] = [
        jax.ShapeDtypeStruct((nj, s, n, c), jnp.float32),
        jax.ShapeDtypeStruct((s, n, c), jnp.float32),
        jax.ShapeDtypeStruct((nj, c, cz), jnp.float32),
        jax.ShapeDtypeStruct((n, n), jnp.float32),
    ]
    out_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((1, s, bi, c), lambda jj, ii: (jj, 0, ii, 0)),
        pl.BlockSpec((s, bj, c), lambda jj, ii: (0, jj, 0)),
        pl.BlockSpec((1, c, cz), lambda jj, ii: (jj, 0, 0)),
        pl.BlockSpec((bi, bj), lambda jj, ii: (ii, jj)),
    ]
    scratch: list[pltpu.VMEM] = [
        pltpu.VMEM((s, c, bj * z), jnp.bfloat16),
        pltpu.VMEM((s, c, bj * z), jnp.float32),
    ]
    if has_bias:
        out_shapes.append(jax.ShapeDtypeStruct((nj, 1, z), jnp.float32))
        out_specs.append(pl.BlockSpec((1, 1, z), lambda jj, ii: (jj, 0, 0)))
        scratch.append(pltpu.VMEM((1, z), jnp.float32))

    kname = f"tc2_tpu_opm_epi_bwd_s{s}_n{n}_c{c}_z{z}_t{bi}x{bj}"
    if has_drop:
        kname += f"_dr_{drop_kind}"
    return pl.pallas_call(
        bwd_k,
        out_shape=tuple(out_shapes),
        grid=(nj, ni),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=tuple(scratch),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


@functools.lru_cache(maxsize=64)
def _cached_opm_bwd_act_call(
    s: int,
    n: int,
    c: int,
    z: int,
    bi: int,
    bj: int,
    vmem_mib: int,
    interpret: bool,
    drop_kind: str = "none",
):
    """Activation-only OPM Mosaic backward returning ONLY ``(dl_part, dr)``.

    Drops ``proj`` recomputation (S GEMMs/tile), ``dw_acc`` (S GEMMs/col),
    ``db_acc`` scratch, ``b_out`` input, and ``dw_part``/``dinv``/``db_part``
    outputs (141 MiB saved @ L457).
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    ni = (n + bi - 1) // bi
    nj = (n + bj - 1) // bj
    need_i_mask = (n % bi) != 0
    need_j_mask = (n % bj) != 0
    cz = c * z
    has_drop = drop_kind != "none"

    def bwd_k(*refs):
        l_ref, r_ref, wdcz_ref, inv_ref, dp_ref = refs[:5]
        idx = 5
        ds_ref = refs[idx] if has_drop else None
        idx += 1 if has_drop else 0
        dl_part_ref, dr_ref, m_scratch, g_acc = refs[idx : idx + 4]

        jj = pl.program_id(0)
        ii = pl.program_id(1)

        if need_j_mask:
            jm_bjc = (jj * bj + jax.lax.broadcasted_iota(jnp.int32, (bj, c), 0)) < n
            jm_bibj = (jj * bj + jax.lax.broadcasted_iota(jnp.int32, (bi, bj), 1)) < n
            jm_bibjz = (jj * bj + jax.lax.broadcasted_iota(jnp.int32, (bi, bj, z), 1)) < n
        else:
            jm_bjc = None
            jm_bibj = None
            jm_bibjz = None
        if need_i_mask:
            im_bic = (ii * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, c), 0)) < n
            im_bibj = (ii * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, bj), 0)) < n
            im_bibjz = (ii * bi + jax.lax.broadcasted_iota(jnp.int32, (bi, bj, z), 0)) < n
        else:
            im_bic = None
            im_bibj = None
            im_bibjz = None

        @pl.when(ii == 0)
        def _init_col():
            wdcz = wdcz_ref[...]
            for ss in range(s):
                r_s = r_ref[ss].astype(jnp.bfloat16)
                if jm_bjc is not None:
                    r_s = jnp.where(jm_bjc, r_s, 0.0)
                m_jcz = jnp.dot(r_s, wdcz, preferred_element_type=jnp.float32)
                m_cjz = jnp.transpose(m_jcz.reshape((bj, c, z)), (1, 0, 2)).reshape((c, bj * z))
                m_scratch[ss] = m_cjz.astype(jnp.bfloat16)
                g_acc[ss] = jnp.zeros((c, bj * z), dtype=jnp.float32)

        dp_f = dp_ref[...].astype(jnp.float32)
        if has_drop and ds_ref is not None:
            dp_f = (dp_f * _opm_unpack_drop_tile(ds_ref[...], drop_kind)).astype(jnp.bfloat16).astype(jnp.float32)
        inv_f = inv_ref[...].astype(jnp.float32)
        if im_bibjz is not None and im_bibj is not None:
            dp_f = jnp.where(im_bibjz, dp_f, 0.0)
            inv_f = jnp.where(im_bibj, inv_f, 0.0)
        if jm_bibjz is not None and jm_bibj is not None:
            dp_f = jnp.where(jm_bibjz, dp_f, 0.0)
            inv_f = jnp.where(jm_bibj, inv_f, 0.0)

        d_proj_bf = (dp_f * inv_f[:, :, None]).reshape((bi, bj * z)).astype(jnp.bfloat16)

        for ss in range(s):
            l_s = l_ref[ss].astype(jnp.bfloat16)
            if im_bic is not None:
                l_s = jnp.where(im_bic, l_s, 0.0)
            m_s = m_scratch[ss]
            dl_part_ref[0, ss] = jnp.dot(d_proj_bf, m_s.T, preferred_element_type=jnp.float32)
            g_acc[ss] = g_acc[ss] + jnp.dot(l_s.T, d_proj_bf, preferred_element_type=jnp.float32)

        @pl.when(ii == (ni - 1))
        def _flush_col():
            wdcz = wdcz_ref[...]
            for ss in range(s):
                g_s_bf = g_acc[ss].astype(jnp.bfloat16)
                g_jcz = jnp.transpose(g_s_bf.reshape((c, bj, z)), (1, 0, 2)).reshape((bj, cz))
                dr_ref[ss] = jnp.dot(g_jcz, wdcz.T, preferred_element_type=jnp.float32)

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((s, bi, c), lambda jj, ii: (0, ii, 0)),
        pl.BlockSpec((s, bj, c), lambda jj, ii: (0, jj, 0)),
        pl.BlockSpec((c, cz), lambda jj, ii: (0, 0)),
        pl.BlockSpec((bi, bj), lambda jj, ii: (ii, jj)),
        pl.BlockSpec((bi, bj, z), lambda jj, ii: (ii, jj, 0)),
    ]
    if has_drop:
        in_specs.append(_opm_drop_block_spec(pl, drop_kind, bi, bj, z))

    kname = f"tc2_tpu_opm_epi_bwd_dx_s{s}_n{n}_c{c}_z{z}_t{bi}x{bj}"
    if has_drop:
        kname += f"_dr_{drop_kind}"
    return pl.pallas_call(
        bwd_k,
        out_shape=(
            jax.ShapeDtypeStruct((nj, s, n, c), jnp.float32),
            jax.ShapeDtypeStruct((s, n, c), jnp.float32),
        ),
        grid=(nj, ni),
        in_specs=in_specs,
        out_specs=(
            pl.BlockSpec((1, s, bi, c), lambda jj, ii: (jj, 0, ii, 0)),
            pl.BlockSpec((s, bj, c), lambda jj, ii: (0, jj, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((s, c, bj * z), jnp.bfloat16),
            pltpu.VMEM((s, c, bj * z), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=vmem_mib * 1024 * 1024,
        ),
        interpret=interpret,
        name=kname,
    )


def _opm_chunked_factorized_fallback(
    left: jax.Array,
    right: jax.Array,
    w_out: jax.Array,
    b_out: jax.Array | None,
    inv_norm_2d: jax.Array,
    pair_act: jax.Array | None,
    *,
    drop_scale: jax.Array | None = None,
    round_delta: bool = False,
    out_dtype,
) -> jax.Array:
    """Zero-``[N, N, C*C]``-HBM pure-JAX factorized OPM for large ``S`` exceeding VMEM."""
    s, n, c = int(left.shape[0]), int(left.shape[1]), int(left.shape[2])
    z = int(w_out.shape[-1])
    w_cdz = w_out.reshape((c, c, z)).astype(jnp.bfloat16)

    def _step(acc, xs):
        l_s, r_s = xs
        m_cjz = jnp.einsum("jd,cdz->cjz", r_s, w_cdz, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        return acc + jnp.einsum("ic,cjz->ijz", l_s, m_cjz, preferred_element_type=jnp.float32), None

    proj, _ = jax.lax.scan(
        _step,
        jnp.zeros((n, n, z), dtype=jnp.float32),
        (left.astype(jnp.bfloat16), right.astype(jnp.bfloat16)),
    )
    if b_out is not None:
        proj = proj + b_out.astype(jnp.float32)[None, None, :]
    out = proj * inv_norm_2d.astype(jnp.float32)[:, :, None]
    if round_delta or drop_scale is not None:
        out = out.astype(jnp.bfloat16).astype(jnp.float32)
    if drop_scale is not None:
        ds = drop_scale.astype(jnp.float32)
        out = out * jnp.broadcast_to(ds, (n, n, z))
    if pair_act is not None:
        out = out + pair_act.astype(jnp.float32)
    return out.astype(out_dtype)


def pallas_opm_epilogue_bf16(
    left: jax.Array,
    right: jax.Array,
    w_out: jax.Array,
    b_out: jax.Array | None,
    inv_norm: jax.Array,
    pair_act: jax.Array | None = None,
    *,
    x_res: jax.Array | None = None,
    residual_add: bool = False,
    drop_scale: jax.Array | None = None,
    bi: int | None = None,
    bj: int | None = None,
    interpret: bool | None = None,
    act_only_bwd: bool = True,
) -> jax.Array:
    """Fused Mosaic TPU OPM contraction + projection + ``inv_norm`` + optional dropout & residual add.

    Eliminates the ``[N, N, C*C]`` (839 MiB at ``N=640, C=32``) outer-product
    intermediate in HBM and reduces FLOPs by ``C / S`` (16x at ``S=2, C=32``) via
    exact associative factorization inside VMEM.

    Args:
        left: ``[S, N, C]`` left OPM projection (e.g. ``C=32``, ``S=2..16``).
        right: ``[S, N, C]`` right OPM projection.
        w_out: ``[C*C, Z]`` or ``[C, C, Z]`` output projection weights.
        b_out: Optional ``[Z]`` output projection bias.
        inv_norm: ``[N, N]`` (or ``[N, N, 1]``) reciprocal norm ``1 / (eps + norm)``.
        pair_act: Optional ``[N, N, Z]`` residual pair tensor added in-register.
        x_res: Optional ``[N, N, Z]`` residual pair tensor fused when ``residual_add=True``.
        residual_add: If True, fuse ``x_res + drop(opm(msa))`` in-register (``dx_res == dy``).
        drop_scale: Optional dropout scale/mask broadcastable to ``[N, N, Z]``.
    """
    if left.ndim != 3 or right.shape != left.shape:
        raise ValueError(f"Expected matching 3D left/right (S, N, C), got {left.shape}, {right.shape}")
    s, n, c = int(left.shape[0]), int(left.shape[1]), int(left.shape[2])
    if w_out.ndim == 2:
        if int(w_out.shape[0]) != c * c:
            raise ValueError(f"Expected w_out ({c * c}, Z) or ({c}, {c}, Z), got {w_out.shape}")
        z = int(w_out.shape[1])
        w_is_2d = True
    elif w_out.ndim == 3 and int(w_out.shape[0]) == c and int(w_out.shape[1]) == c:
        z = int(w_out.shape[2])
        w_is_2d = False
    else:
        raise ValueError(f"Expected w_out ({c * c}, Z) or ({c}, {c}, Z), got {w_out.shape}")
    if b_out is not None and b_out.shape != (z,):
        raise ValueError(f"Expected b_out shape ({z},), got {b_out.shape}")
    if inv_norm.shape not in ((n, n), (n, n, 1)):
        raise ValueError(f"Expected inv_norm ({n}, {n}) or ({n}, {n}, 1), got {inv_norm.shape}")
    inv_2d = inv_norm if inv_norm.shape == (n, n) else inv_norm.reshape((n, n))
    if pair_act is not None and x_res is not None:
        raise ValueError("Pass either pair_act or x_res, not both")
    if residual_add and x_res is None:
        raise ValueError("residual_add=True requires x_res")
    if x_res is not None and x_res.shape != (n, n, z):
        raise ValueError(f"Expected x_res ({n}, {n}, {z}), got {x_res.shape}")
    if pair_act is not None and pair_act.shape != (n, n, z):
        raise ValueError(f"Expected pair_act ({n}, {n}, {z}), got {pair_act.shape}")
    if drop_scale is not None:
        try:
            bshape = jnp.broadcast_shapes(tuple(int(d) for d in drop_scale.shape), (n, n, z))
        except ValueError as exc:
            raise ValueError(f"drop_scale shape {drop_scale.shape} not broadcastable to {(n, n, z)}") from exc
        if bshape != (n, n, z):
            raise ValueError(f"drop_scale shape {drop_scale.shape} not broadcastable to {(n, n, z)}")

    res_tensor = x_res if residual_add else pair_act
    has_pa = res_tensor is not None
    drop_arr, drop_kind = _opm_canonicalize_drop_scale(drop_scale, n, z)
    has_drop = drop_kind != "none"
    drop_eb = int(jnp.dtype(drop_arr.dtype).itemsize) if has_drop else 4

    out_dt = res_tensor.dtype if has_pa else left.dtype
    round_delta = bool(residual_add or has_drop)
    # Preserve full FP32 residuals / outputs instead of truncating inside BF16 Mosaic OPM.
    if jnp.dtype(out_dt) == jnp.float32 or (has_pa and jnp.dtype(res_tensor.dtype) == jnp.float32):
        return _opm_chunked_factorized_fallback(
            left, right, w_out, b_out, inv_2d, res_tensor,
            drop_scale=drop_scale, round_delta=round_delta, out_dtype=out_dt,
        )
    has_b = b_out is not None
    use_interp = resolve_interpret_mode(interpret)
    vmem_mib_avail, is_v5p = _is_v5p_hw()
    eff_bi, eff_bj, vmem_lim = _select_opm_tiles(
        s, n, c, z,
        vmem_mib_available=vmem_mib_avail,
        is_v5p=is_v5p,
        bi_override=bi,
        bj_override=bj,
        has_res=has_pa,
        drop_kind=drop_kind,
        drop_itemsize=drop_eb,
    )
    # If S, tile alignment, or full drop_scale exceeds VMEM budget, fall back to factorized scan.
    drop_b = _opm_drop_tile_bytes(drop_kind, eff_bi, eff_bj, z, drop_eb)
    est_fwd_b = s * c * eff_bj * z * 2 + eff_bi * eff_bj * z * (8 if has_pa else 4) + c * c * z * 4 + drop_b
    est_bwd_b = s * c * eff_bj * z * 6 + eff_bi * eff_bj * z * 10 + c * c * z * 8 + drop_b
    if (
        eff_bi <= 0
        or eff_bj <= 0
        or (eff_bi != n and eff_bi % 8 != 0)
        or (eff_bj != n and eff_bj % 128 != 0)
        or s > 16
        or max(est_fwd_b, est_bwd_b) > int(vmem_lim * 1024 * 1024 * 0.90)
    ):
        return _opm_chunked_factorized_fallback(
            left, right, w_out, b_out, inv_2d, res_tensor,
            drop_scale=drop_scale, round_delta=round_delta, out_dtype=out_dt,
        )

    use_act_only = bool(act_only_bwd)
    fwd_call = _cached_opm_fwd_call(
        s, n, c, z, eff_bi, eff_bj, vmem_lim, has_pa, has_b, use_interp, drop_kind, round_delta
    )
    if use_act_only:
        bwd_act_call = _cached_opm_bwd_act_call(
            s, n, c, z, eff_bi, eff_bj, vmem_lim, use_interp, drop_kind
        )
        bwd_call = None
    else:
        bwd_act_call = None
        bwd_call = _cached_opm_bwd_call(
            s, n, c, z, eff_bi, eff_bj, vmem_lim, has_b, use_interp, drop_kind
        )
    l_dt, r_dt, w_dt = left.dtype, right.dtype, w_out.dtype
    b_dt = b_out.dtype if has_b else jnp.float32
    pa_dt = res_tensor.dtype if has_pa else jnp.float32

    def _to_wdcz(wi: jax.Array) -> jax.Array:
        return jnp.transpose(wi.reshape((c, c, z)), (1, 0, 2)).reshape((c, c * z)).astype(jnp.bfloat16)

    def _from_dwdcz(dw_dcz: jax.Array) -> jax.Array:
        dw_cdz = jnp.transpose(dw_dcz.reshape((c, c, z)), (1, 0, 2))
        return dw_cdz.reshape((c * c, z)) if w_is_2d else dw_cdz

    @jax.custom_vjp
    def _op(li, ri, wi, bi_arg, invi, pai, dsi):
        args = [
            li.astype(jnp.bfloat16),
            ri.astype(jnp.bfloat16),
            _to_wdcz(wi),
            invi.astype(jnp.float32),
        ]
        if has_b:
            args.append(bi_arg.astype(jnp.float32)[None, :])
        if has_pa:
            args.append(pai.astype(jnp.bfloat16))
        if has_drop:
            args.append(dsi)
        return fwd_call(*args)

    def _fwd(li_p, ri_p, wi_p, bi_p, invi_p, pai_p, dsi_p):
        li, ri, wi, bi_arg, invi, pai, dsi = (
            li_p.value, ri_p.value, wi_p.value, bi_p.value, invi_p.value, pai_p.value, dsi_p.value
        )
        pert = (
            li_p.perturbed, ri_p.perturbed, wi_p.perturbed,
            bi_p.perturbed, invi_p.perturbed, pai_p.perturbed, dsi_p.perturbed,
        )
        y = _op(li, ri, wi, bi_arg, invi, pai, dsi)
        return y, (li, ri, wi, bi_arg, invi, dsi, pert)

    def _bwd(res, dp):
        li, ri, wi, bi_arg, invi, dsi, pert = res
        pl, pr, pw, pb, pinv, ppa, pds = pert
        if _is_sym_zero(dp):
            dds_z = (
                (jnp.zeros(dsi.shape, dtype=jax.dtypes.float0) if dsi.dtype == jnp.bool_ else _sym_zero_like(dsi.shape, dsi.dtype))
                if (has_drop and pds) else None
            )
            return (
                _sym_zero_like(li.shape, l_dt) if pl else None,
                _sym_zero_like(ri.shape, r_dt) if pr else None,
                _sym_zero_like(wi.shape, w_dt) if pw else None,
                _sym_zero_like(bi_arg.shape, b_dt) if (has_b and pb) else None,
                _sym_zero_like(invi.shape, invi.dtype) if pinv else None,
                _sym_zero_like(dp.shape, pa_dt) if (has_pa and ppa) else None,
                dds_z,
            )
        dp_bf = dp.astype(jnp.bfloat16)
        l_bf = li.astype(jnp.bfloat16)
        r_bf = ri.astype(jnp.bfloat16)
        inv_f = invi.astype(jnp.float32)
        need_b = has_b and pb
        need_param_grads = pw or need_b or pinv
        # dx_res == dp directly (zero HBM copy alias!)
        dpa = dp.astype(pa_dt) if (has_pa and ppa) else None
        dds = (
            (jnp.zeros(dsi.shape, dtype=jax.dtypes.float0) if dsi.dtype == jnp.bool_ else _sym_zero_like(dsi.shape, dsi.dtype))
            if (has_drop and pds) else None
        )
        if use_act_only and bwd_act_call is not None:
            if pl or pr:
                bwd_args = [l_bf, r_bf, _to_wdcz(wi), inv_f, dp_bf]
                if has_drop:
                    bwd_args.append(dsi)
                dl_part, dr = bwd_act_call(*bwd_args)
                dl = jnp.sum(dl_part, axis=0).astype(l_dt) if pl else None
                dr_out = dr.astype(r_dt) if pr else None
            else:
                dl = None
                dr_out = None
            if need_param_grads:
                # Pure-JAX param/inv_norm cotangents: skipped at trace time when weights are unperturbed.
                # Use saved dsi (never captured drop_scale) so grad(vmap(...), argnums=0) stays tracer-clean.
                dp_f = dp_bf.astype(jnp.float32)
                if has_drop:
                    dp_f = (dp_f * _opm_unpack_drop_tile(dsi, drop_kind)).astype(jnp.bfloat16).astype(jnp.float32)
                d_proj_f = dp_f * inv_f[:, :, None]
                d_proj_bf = d_proj_f.astype(jnp.bfloat16)
                # Cast BF16-rounded operands to FP32 so CPU XLA DotThunk matches TPU FP32 accumulation.
                w_cdz_f = wi.reshape((c, c, z)).astype(jnp.bfloat16).astype(jnp.float32)
                d_proj_f32 = d_proj_bf.astype(jnp.float32)

                def _param_step(acc_pair, xs):
                    dw_a, proj_a = acc_pair
                    l_s, r_s = xs
                    l_sf = l_s.astype(jnp.float32)
                    r_sf = r_s.astype(jnp.float32)
                    m_cjz = jnp.einsum("jd,cdz->cjz", r_sf, w_cdz_f).astype(jnp.bfloat16).astype(jnp.float32)
                    proj_a = proj_a + jnp.einsum("ic,cjz->ijz", l_sf, m_cjz)
                    g_cjz = jnp.einsum("ic,ijz->cjz", l_sf, d_proj_f32).astype(jnp.bfloat16).astype(jnp.float32)
                    dw_s = jnp.einsum("jd,cjz->cdz", r_sf, g_cjz)
                    return (dw_a + dw_s, proj_a), None

                (dw_cdz, proj), _ = jax.lax.scan(
                    _param_step,
                    (jnp.zeros((c, c, z), jnp.float32), jnp.zeros((n, n, z), jnp.float32)),
                    (l_bf, r_bf),
                )
                dw = ((dw_cdz.reshape((c * c, z)) if w_is_2d else dw_cdz).astype(w_dt)) if pw else None
                if has_b:
                    proj = proj + bi_arg.astype(jnp.float32)[None, None, :]
                db = jnp.sum(d_proj_f, axis=(0, 1)).astype(b_dt) if need_b else None
                dinv_out = jnp.sum(dp_f * proj, axis=-1).astype(invi.dtype) if pinv else None
            else:
                dw = None
                db = None
                dinv_out = None
            return dl, dr_out, dw, db, dinv_out, dpa, dds

        if not (pl or pr or need_param_grads):
            return None, None, None, None, None, dpa, dds
        assert bwd_call is not None
        args = [
            l_bf,
            r_bf,
            _to_wdcz(wi),
            inv_f,
            dp_bf,
        ]
        if has_b:
            args.append(bi_arg.astype(jnp.float32)[None, :])
        if has_drop:
            args.append(dsi)
        outs = bwd_call(*args)
        dl_part, dr, dw_part, dinv = outs[:4]
        dl = jnp.sum(dl_part, axis=0).astype(l_dt) if pl else None
        dr_out = dr.astype(r_dt) if pr else None
        dw = _from_dwdcz(jnp.sum(dw_part, axis=0)).astype(w_dt) if pw else None
        dinv_out = dinv.astype(invi.dtype) if pinv else None
        db = jnp.sum(outs[4], axis=0)[0].astype(b_dt) if need_b else None
        return dl, dr_out, dw, db, dinv_out, dpa, dds

    _op.defvjp(_fwd, _bwd, symbolic_zeros=True)
    b_arg = b_out if has_b else jnp.zeros((), dtype=jnp.float32)
    pa_arg = res_tensor if has_pa else jnp.zeros((1, 1, 1), dtype=jnp.float32)
    ds_arg = drop_arr if has_drop else jnp.zeros((1, z), dtype=jnp.float32)
    return _op(left, right, w_out, b_arg, inv_2d, pa_arg, ds_arg).astype(out_dt)


def reference_opm_epilogue(
    left: jax.Array,
    right: jax.Array,
    w_out: jax.Array,
    b_out: jax.Array | None,
    inv_norm: jax.Array,
    pair_act: jax.Array | None = None,
    *,
    x_res: jax.Array | None = None,
    residual_add: bool = False,
    drop_scale: jax.Array | None = None,
) -> jax.Array:
    """Exact AF2 BF16 OuterProductMean epilogue reference."""
    c = int(left.shape[2])
    z = int(w_out.shape[-1])
    n = int(left.shape[1])
    w_cdz = w_out.reshape((c, c, z)).astype(jnp.bfloat16)
    outer = jnp.einsum(
        "sic,sjd->ijcd",
        left.astype(jnp.bfloat16),
        right.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    proj = jnp.einsum("ijcd,cdz->ijz", outer, w_cdz, preferred_element_type=jnp.float32)
    if b_out is not None:
        proj = proj + b_out.astype(jnp.float32)[None, None, :]
    inv_2d = inv_norm.reshape((n, n))
    out = proj * inv_2d.astype(jnp.float32)[:, :, None]
    if residual_add or drop_scale is not None:
        out = out.astype(jnp.bfloat16).astype(jnp.float32)
    if drop_scale is not None:
        ds = drop_scale.astype(jnp.float32)
        out = out * jnp.broadcast_to(ds, (n, n, z))
    res_tensor = x_res if residual_add else pair_act
    if res_tensor is not None:
        out = out + res_tensor.astype(jnp.float32)
    return out.astype(res_tensor.dtype if res_tensor is not None else left.dtype)


def qualify_tpu_ln_proj_bias(
    *,
    heads: tuple[int, ...] = (4, 8),
    n: int = 32,
    c: int = 128,
    with_pending_delta: bool = True,
    interpret: bool | None = None,
) -> bool:
    """Cached parity self-test for ``pallas_ln_proj_bias_bf16``."""
    eff_interp = resolve_interpret_mode(interpret)
    if not eff_interp and (not _is_tpu_backend() or not _has_pltpu()):
        return False
    subkey = (tuple(heads), int(n), int(c), bool(with_pending_delta))
    mem_key = (
        subkey, _device_identity(), str(getattr(jax, "__version__", "unknown")), _pkg_version("libtpu"), eff_interp
    )
    with _BIAS_SELFTEST_LOCK:
        if mem_key in _BIAS_SELFTEST_CACHE:
            return _BIAS_SELFTEST_CACHE[mem_key]
        disk_key = None if eff_interp else _disk_qual_key("ln_proj_bias", subkey)
        if disk_key is not None:
            cached = _tpu.read_tpu_qual_cache(disk_key)
            if cached is not None:
                _BIAS_SELFTEST_CACHE[mem_key] = cached
                return cached
        try:
            ctx = _top_level_eval_ctx() if _in_non_eval_trace() else contextlib.nullcontext()
            ok = True
            with ctx:
                rng = np.random.default_rng(223)
                for h in heads:
                    pair = jnp.asarray(rng.standard_normal((n, n, c)) * 0.5, jnp.bfloat16)
                    sc = jnp.asarray(rng.standard_normal((c,)) * 0.2 + 1.0, jnp.float32)
                    of = jnp.asarray(rng.standard_normal((c,)) * 0.1, jnp.float32)
                    wb = jnp.asarray(rng.standard_normal((c, h)) * (1.0 / np.sqrt(c)), jnp.bfloat16)
                    pd = jnp.asarray(rng.standard_normal((n, n, c)) * 0.2, jnp.bfloat16) if with_pending_delta else None
                    ct_b = jnp.asarray(rng.standard_normal((h, n, n)) * 0.3, jnp.bfloat16)
                    ct_p = jnp.asarray(rng.standard_normal((n, n, c)) * 0.2, jnp.bfloat16) if with_pending_delta else None
                    if with_pending_delta:
                        y_pl, vjp_pl = jax.vjp(lambda p, s, o, w, d: pallas_ln_proj_bias_bf16(p, s, o, w, pending_delta=d, interpret=eff_interp), pair, sc, of, wb, pd)
                        y_rf, vjp_rf = jax.vjp(lambda p, s, o, w, d: reference_ln_proj_bias(p, s, o, w, pending_delta=d), pair, sc, of, wb, pd)
                        g_pl = vjp_pl((ct_p, ct_b))
                        g_rf = vjp_rf((ct_p, ct_b))
                        ok = ok and float(np.max(np.abs(np.asarray(y_pl[1], np.float32) - np.asarray(y_rf[1], np.float32)))) <= 5e-2
                    else:
                        y_pl, vjp_pl = jax.vjp(lambda p, s, o, w: pallas_ln_proj_bias_bf16(p, s, o, w, interpret=eff_interp), pair, sc, of, wb)
                        y_rf, vjp_rf = jax.vjp(lambda p, s, o, w: reference_ln_proj_bias(p, s, o, w), pair, sc, of, wb)
                        g_pl = vjp_pl(ct_b)
                        g_rf = vjp_rf(ct_b)
                        ok = ok and float(np.max(np.abs(np.asarray(y_pl, np.float32) - np.asarray(y_rf, np.float32)))) <= 5e-2
                    ok = ok and all(_cos_sim_np(a.astype(jnp.float32), b.astype(jnp.float32)) > 0.999 for a, b in zip(g_pl, g_rf))
        except Exception as exc:
            warnings.warn(f"Pallas TPU ln_proj_bias self-test failed: {exc}", RuntimeWarning)
            _BIAS_SELFTEST_CACHE[mem_key] = False
            return False
        if disk_key is not None:
            _tpu.write_tpu_qual_cache(disk_key, ok)
        _BIAS_SELFTEST_CACHE[mem_key] = ok
        return ok


def qualify_tpu_opm_epilogue(
    *,
    s_values: tuple[int, ...] = (2, 4),
    n: int = 32,
    c: int = 32,
    z: int = 128,
    interpret: bool | None = None,
) -> bool:
    """Cached parity self-test for ``pallas_opm_epilogue_bf16``."""
    eff_interp = resolve_interpret_mode(interpret)
    if not eff_interp and (not _is_tpu_backend() or not _has_pltpu()):
        return False
    subkey = (tuple(s_values), int(n), int(c), int(z))
    mem_key = (
        subkey, _device_identity(), str(getattr(jax, "__version__", "unknown")), _pkg_version("libtpu"), eff_interp
    )
    with _OPM_SELFTEST_LOCK:
        if mem_key in _OPM_SELFTEST_CACHE:
            return _OPM_SELFTEST_CACHE[mem_key]
        disk_key = None if eff_interp else _disk_qual_key("opm_epilogue", subkey)
        if disk_key is not None:
            cached = _tpu.read_tpu_qual_cache(disk_key)
            if cached is not None:
                _OPM_SELFTEST_CACHE[mem_key] = cached
                return cached
        try:
            ctx = _top_level_eval_ctx() if _in_non_eval_trace() else contextlib.nullcontext()
            ok = True
            with ctx:
                rng = np.random.default_rng(311)
                for s in s_values:
                    left = jnp.asarray(rng.standard_normal((s, n, c)) * 0.4, jnp.bfloat16)
                    right = jnp.asarray(rng.standard_normal((s, n, c)) * 0.4, jnp.bfloat16)
                    w_out = jnp.asarray(rng.standard_normal((c * c, z)) * (1.0 / np.sqrt(c * c)), jnp.bfloat16)
                    b_out = jnp.asarray(rng.standard_normal((z,)) * 0.05, jnp.bfloat16)
                    inv_norm = jnp.asarray(1.0 / (1e-3 + rng.uniform(0.5, float(s), size=(n, n))), jnp.float32)
                    pair_act = jnp.asarray(rng.standard_normal((n, n, z)) * 0.3, jnp.bfloat16)
                    ct = jnp.asarray(rng.standard_normal((n, n, z)) * 0.3, jnp.bfloat16)
                    y_pl, vjp_pl = jax.vjp(lambda l, r, w, b, inv, pa: pallas_opm_epilogue_bf16(l, r, w, b, inv, pa, interpret=eff_interp), left, right, w_out, b_out, inv_norm, pair_act)
                    y_rf, vjp_rf = jax.vjp(reference_opm_epilogue, left, right, w_out, b_out, inv_norm, pair_act)
                    g_pl = vjp_pl(ct)
                    g_rf = vjp_rf(ct)
                    ok = ok and float(np.max(np.abs(np.asarray(y_pl, np.float32) - np.asarray(y_rf, np.float32)))) <= 5e-2
                    ok = ok and all(_cos_sim_np(a.astype(jnp.float32), b.astype(jnp.float32)) > 0.999 for a, b in zip(g_pl, g_rf))
        except Exception as exc:
            warnings.warn(f"Pallas TPU opm_epilogue self-test failed: {exc}", RuntimeWarning)
            _OPM_SELFTEST_CACHE[mem_key] = False
            return False
        if disk_key is not None:
            _tpu.write_tpu_qual_cache(disk_key, ok)
        _OPM_SELFTEST_CACHE[mem_key] = ok
        return ok


def clear_fused_pair_caches() -> None:
    """Clear cached Pallas pair-bias and OPM call wrappers and self-test caches."""
    _cached_ln_proj_bias_fwd_call.cache_clear()
    _cached_ln_proj_bias_bwd_call.cache_clear()
    _cached_ln_proj_bias_bwd_act_call.cache_clear()
    _cached_ln_proj_bias_transpose_fwd_call.cache_clear()
    _cached_ln_proj_bias_transpose_bwd_call.cache_clear()
    _cached_ln_proj_bias_transpose_bwd_act_call.cache_clear()
    _cached_opm_fwd_call.cache_clear()
    _cached_opm_bwd_call.cache_clear()
    _cached_opm_bwd_act_call.cache_clear()
    with _BIAS_SELFTEST_LOCK:
        _BIAS_SELFTEST_CACHE.clear()
    with _OPM_SELFTEST_LOCK:
        _OPM_SELFTEST_CACHE.clear()
