# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Pure-JAX Cloud TPU PG4 TriangleMultiplication (``pg4_autodiff`` & ``pg4_b7_alg``).

Matches AlphaFold 2 ``TriangleMultiplication`` (both ``fuse_projection_weights=True``
and ``False`` layouts) across outgoing (``'ikc,jkc->ijc'``) and incoming
(AF2 ``'kjc,kic->ijc'`` as well as ``'kic,kjc->ijc'``) equations without changing
any Haiku parameter names.

Controls:
  - ``BC2_TPU_TRIMUL_MODE`` (default ``'stock'`` after live ``v6e-1`` Stage 1
    showed stock ``fuse_projection_weights=True`` outperforms pure-JAX PG4 by
    ``1.14x-1.75x``; ``'pg4_autodiff'`` and ``'pg4_b7_alg'`` remain opt-in):
      * ``'stock'``: return ``None`` and fall through to stock ``modules.py``.
      * ``'pg4_autodiff'``: fuses all 4 input projections into a single flat-2D
        GEMM (``[N^2, C] @ [C, 4*C]``, doubling v6e ``256x256`` MXU utilization
        and cutting ``norm_x`` HBM reads by 4x) with standard JAX autodiff.
      * ``'pg4_b7_alg'``: custom-VJP algebraic backward saving only gated
        ``ab`` (``[2*C, N^2]``) and recomputing only ``g = x_ln @ W_g``
        (``-25%`` linear backward FLOPs with zero extra tape). Always applies an
        explicit ``mask`` multiply in ``dp = dab * mask * sigmoid(g)`` so zeroed
        inputs with ``mask == 1`` never lose their gradient.
  - ``BC2_TPU_TRIMUL_CHANNEL_FIRST`` (default ``'1'``):
      * ``'1'``: computes ``w_pg.T @ norm_2d.T`` -> ``[4*C, N, N]`` and runs
        batched ``lax.dot_general`` directly on ``[C, N, N]`` operands without
        ``[N, N, C] <-> [C, N, N]`` transposes on ``a``, ``b``, ``da``, ``db``.
      * ``'0'``: computes ``norm_2d @ w_pg`` -> ``[N, N, 4*C]``.
"""
from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp

from ariax_formers.tpu import _env as _tpu_env

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_VALID_TRIMUL_MODES = frozenset({"pg4_autodiff", "pg4_b7_alg", "stock"})
_SUPPORTED_EQUATIONS = frozenset({"ikc,jkc->ijc", "kjc,kic->ijc", "kic,kjc->ijc"})


def _normalize_trimul_mode(raw: str | None) -> str:
    val = str(raw or "stock").strip().lower()
    if val in _VALID_TRIMUL_MODES:
        return val
    if val in ("0", "false", "off", "no"):
        return "stock"
    return "stock"


def active_tpu_trimul_mode(fast_kernels: bool = True) -> str:
    """Resolve effective TPU TriangleMultiplication mode (default ``'stock'``)."""
    if not fast_kernels:
        return "stock"
    from ariax_formers.tpu import _accel_tpu

    policy = _accel_tpu.active_tpu_runtime_policy()
    if policy is not None:
        if not policy.fast_kernels:
            return "stock"
        return _normalize_trimul_mode(policy.trimul_mode)
    if _accel_tpu._env_disabled("BC2_FAST_KERNELS"):
        return "stock"
    return _normalize_trimul_mode(_tpu_env.get_tpu_env("BC2_TPU_TRIMUL_MODE", "stock"))


def active_tpu_trimul_channel_first() -> bool:
    """Resolve ``BC2_TPU_TRIMUL_CHANNEL_FIRST`` (default True)."""
    from ariax_formers.tpu import _accel_tpu

    policy = _accel_tpu.active_tpu_runtime_policy()
    if policy is not None:
        return bool(policy.trimul_channel_first)
    return _tpu_env.get_tpu_env("BC2_TPU_TRIMUL_CHANNEL_FIRST", "1").strip().lower() not in _FALSE_VALUES


def _linear_params(
    name: str,
    in_dim: int,
    out_dim: int,
    dtype,
    initializer: str = "linear",
    bias_init: float = 0.0,
):
    import haiku as hk
    from ariax_formers.tpu._af2_compat import load_common_modules
    common_modules = load_common_modules()

    with hk.experimental.name_scope(name):
        w_init = common_modules.get_initializer_scale(initializer, (in_dim,))
        w = hk.get_parameter("weights", (in_dim, out_dim), dtype, w_init)
        b = hk.get_parameter("bias", (out_dim,), dtype, hk.initializers.Constant(bias_init))
    return w, b


def _contract_trimul_cf(a_t: jax.Array, b_t: jax.Array, eq: str) -> jax.Array:
    """Batched ``[C, N, N]`` TriMul contraction returning ``[C, N, N]``."""
    if eq == "ikc,jkc->ijc":
        return jax.lax.dot_general(a_t, b_t, (((2,), (2,)), ((0,), (0,))))
    if eq == "kjc,kic->ijc":
        # AF2 incoming: out[c, i, j] = sum_k b_t[c, k, i] * a_t[c, k, j]
        return jax.lax.dot_general(b_t, a_t, (((1,), (1,)), ((0,), (0,))))
    if eq == "kic,kjc->ijc":
        # Swapped incoming: out[c, i, j] = sum_k a_t[c, k, i] * b_t[c, k, j]
        return jax.lax.dot_general(a_t, b_t, (((1,), (1,)), ((0,), (0,))))
    raise ValueError(f"Unsupported TriMul equation: {eq!r}")


def _contract_trimul_cf_bwd(
    dact_t: jax.Array, a_t: jax.Array, b_t: jax.Array, eq: str
) -> tuple[jax.Array, jax.Array]:
    """Exact cotangents ``(da_t, db_t)`` for ``_contract_trimul_cf`` in ``[C, N, N]``."""
    if eq == "ikc,jkc->ijc":
        # act[c,i,j] = sum_k a[c,i,k] * b[c,j,k]
        da_t = jax.lax.dot_general(dact_t, b_t, (((2,), (1,)), ((0,), (0,))))
        db_t = jax.lax.dot_general(dact_t, a_t, (((1,), (1,)), ((0,), (0,))))
        return da_t, db_t
    if eq == "kjc,kic->ijc":
        # act[c,i,j] = sum_k b[c,k,i] * a[c,k,j]
        da_t = jax.lax.dot_general(b_t, dact_t, (((2,), (1,)), ((0,), (0,))))
        db_t = jax.lax.dot_general(a_t, dact_t, (((2,), (2,)), ((0,), (0,))))
        return da_t, db_t
    if eq == "kic,kjc->ijc":
        # act[c,i,j] = sum_k a[c,k,i] * b[c,k,j]
        da_t = jax.lax.dot_general(b_t, dact_t, (((2,), (2,)), ((0,), (0,))))
        db_t = jax.lax.dot_general(a_t, dact_t, (((2,), (1,)), ((0,), (0,))))
        return da_t, db_t
    raise ValueError(f"Unsupported TriMul equation: {eq!r}")


def _contract_trimul_nhwc(a: jax.Array, b: jax.Array, eq: str) -> jax.Array:
    """``[N, N, C]`` TriMul contraction returning ``[N, N, C]``."""
    if eq == "ikc,jkc->ijc":
        act_t = jax.lax.dot_general(a, b, (((1,), (1,)), ((2,), (2,))))
    elif eq == "kjc,kic->ijc":
        act_t = jax.lax.dot_general(b, a, (((0,), (0,)), ((2,), (2,))))
    elif eq == "kic,kjc->ijc":
        act_t = jax.lax.dot_general(a, b, (((0,), (0,)), ((2,), (2,))))
    else:
        raise ValueError(f"Unsupported TriMul equation: {eq!r}")
    return jnp.transpose(act_t, (1, 2, 0))


def _contract_trimul_nhwc_bwd(
    dact: jax.Array, a: jax.Array, b: jax.Array, eq: str
) -> tuple[jax.Array, jax.Array]:
    """Exact cotangents ``(da, db)`` for ``_contract_trimul_nhwc`` in ``[N, N, C]``."""
    if eq == "ikc,jkc->ijc":
        # act[i,j,c] = sum_k a[i,k,c] * b[j,k,c]
        da_t = jax.lax.dot_general(dact, b, (((1,), (0,)), ((2,), (2,))))
        db_t = jax.lax.dot_general(dact, a, (((0,), (0,)), ((2,), (2,))))
        return jnp.transpose(da_t, (1, 2, 0)), jnp.transpose(db_t, (1, 2, 0))
    if eq == "kjc,kic->ijc":
        # act[i,j,c] = sum_k b[k,i,c] * a[k,j,c]
        da_t = jax.lax.dot_general(b, dact, (((1,), (0,)), ((2,), (2,))))
        db_t = jax.lax.dot_general(a, dact, (((1,), (1,)), ((2,), (2,))))
        return jnp.transpose(da_t, (1, 2, 0)), jnp.transpose(db_t, (1, 2, 0))
    if eq == "kic,kjc->ijc":
        # act[i,j,c] = sum_k a[k,i,c] * b[k,j,c]
        da_t = jax.lax.dot_general(b, dact, (((1,), (1,)), ((2,), (2,))))
        db_t = jax.lax.dot_general(a, dact, (((1,), (0,)), ((2,), (2,))))
        return jnp.transpose(da_t, (1, 2, 0)), jnp.transpose(db_t, (1, 2, 0))
    raise ValueError(f"Unsupported TriMul equation: {eq!r}")


def _trimul_pg4_autodiff(
    norm_2d: jax.Array,
    w_p: jax.Array,
    b_p: jax.Array,
    w_g: jax.Array,
    b_g: jax.Array,
    mask: jax.Array,
    *,
    equation: str,
    channel_first: bool,
) -> jax.Array:
    n = int(mask.shape[0])
    c_mid = int(b_p.shape[0]) // 2
    dtype = norm_2d.dtype
    w_pg = jnp.concatenate([w_p, w_g], axis=1)

    if channel_first:
        pg_t = jnp.dot(w_pg.T, norm_2d.T).reshape((4 * c_mid, n, n))
        p_t, g_t = jnp.split(pg_t, 2, axis=0)
        p_f = p_t.astype(jnp.float32) + b_p.astype(jnp.float32)[:, None, None]
        s_f = jax.nn.sigmoid(g_t.astype(jnp.float32) + b_g.astype(jnp.float32)[:, None, None])
        ab_t = (p_f * mask.astype(jnp.float32)[None, :, :] * s_f).astype(dtype)
        a_t, b_t = jnp.split(ab_t, 2, axis=0)
        return jnp.transpose(_contract_trimul_cf(a_t, b_t, equation), (1, 2, 0))

    pg = jnp.dot(norm_2d, w_pg).reshape((n, n, 4 * c_mid))
    p, g = jnp.split(pg, 2, axis=-1)
    p_f = p.astype(jnp.float32) + b_p.astype(jnp.float32)
    s_f = jax.nn.sigmoid(g.astype(jnp.float32) + b_g.astype(jnp.float32))
    ab = (p_f * mask.astype(jnp.float32)[..., None] * s_f).astype(dtype)
    a, b = jnp.split(ab, 2, axis=-1)
    return _contract_trimul_nhwc(a, b, equation)


@functools.lru_cache(maxsize=16)
def _make_b7_alg_op(equation: str, channel_first: bool):
    """Build cached ``custom_vjp`` B7_alg TriMul core for ``(equation, channel_first)``.

    Backward recomputes ONLY ``g = x_ln @ W_g + b_g`` (saving ``-25%`` linear
    backward FLOPs vs full remat with zero extra tape beyond ``ab``) and uses
    an explicit ``mask`` multiply for ``dp = dab * mask * sigmoid(g)``.
    ``dw_p``, ``dw_g``, ``db_p``, ``db_g``, and ``d_mask`` (including its ``p``
    recompute) are computed cleanly so general ``value_and_grad`` tests match
    100%, while XLA DCE removes every unused cotangent in sequence-only design
    gradients.
    """

    @jax.custom_vjp
    def _op(norm_2d, w_p, b_p, w_g, b_g, mask):
        n = int(mask.shape[0])
        c_mid = int(b_p.shape[0]) // 2
        dtype = norm_2d.dtype
        w_pg = jnp.concatenate([w_p, w_g], axis=1)
        if channel_first:
            pg_t = jnp.dot(w_pg.T, norm_2d.T).reshape((4 * c_mid, n, n))
            p_t, g_t = jnp.split(pg_t, 2, axis=0)
            p_f = p_t.astype(jnp.float32) + b_p.astype(jnp.float32)[:, None, None]
            s_f = jax.nn.sigmoid(g_t.astype(jnp.float32) + b_g.astype(jnp.float32)[:, None, None])
            ab_t = (p_f * mask.astype(jnp.float32)[None, :, :] * s_f).astype(dtype)
            a_t, b_t = jnp.split(ab_t, 2, axis=0)
            return jnp.transpose(_contract_trimul_cf(a_t, b_t, equation), (1, 2, 0))
        pg = jnp.dot(norm_2d, w_pg).reshape((n, n, 4 * c_mid))
        p, g = jnp.split(pg, 2, axis=-1)
        p_f = p.astype(jnp.float32) + b_p.astype(jnp.float32)
        s_f = jax.nn.sigmoid(g.astype(jnp.float32) + b_g.astype(jnp.float32))
        ab = (p_f * mask.astype(jnp.float32)[..., None] * s_f).astype(dtype)
        a, b = jnp.split(ab, 2, axis=-1)
        return _contract_trimul_nhwc(a, b, equation)

    def _fwd(norm_2d, w_p, b_p, w_g, b_g, mask):
        n = int(mask.shape[0])
        c_mid = int(b_p.shape[0]) // 2
        dtype = norm_2d.dtype
        w_pg = jnp.concatenate([w_p, w_g], axis=1)
        if channel_first:
            pg_t = jnp.dot(w_pg.T, norm_2d.T).reshape((4 * c_mid, n, n))
            p_t, g_t = jnp.split(pg_t, 2, axis=0)
            p_f = p_t.astype(jnp.float32) + b_p.astype(jnp.float32)[:, None, None]
            s_f = jax.nn.sigmoid(g_t.astype(jnp.float32) + b_g.astype(jnp.float32)[:, None, None])
            ab_t = (p_f * mask.astype(jnp.float32)[None, :, :] * s_f).astype(dtype)
            a_t, b_t = jnp.split(ab_t, 2, axis=0)
            out = jnp.transpose(_contract_trimul_cf(a_t, b_t, equation), (1, 2, 0))
            return out, (ab_t, norm_2d, w_p, b_p, w_g, b_g, mask)
        pg = jnp.dot(norm_2d, w_pg).reshape((n, n, 4 * c_mid))
        p, g = jnp.split(pg, 2, axis=-1)
        p_f = p.astype(jnp.float32) + b_p.astype(jnp.float32)
        s_f = jax.nn.sigmoid(g.astype(jnp.float32) + b_g.astype(jnp.float32))
        ab = (p_f * mask.astype(jnp.float32)[..., None] * s_f).astype(dtype)
        a, b = jnp.split(ab, 2, axis=-1)
        out = _contract_trimul_nhwc(a, b, equation)
        return out, (ab, norm_2d, w_p, b_p, w_g, b_g, mask)

    def _bwd(res, dact):
        ab_saved, norm_2d, w_p, b_p, w_g, b_g, mask = res
        n = int(mask.shape[0])
        c_mid = int(b_p.shape[0]) // 2
        c2 = 2 * c_mid
        dtype = norm_2d.dtype
        dact_d = dact.astype(dtype)
        mask_f = mask.astype(jnp.float32)

        if channel_first:
            a_t, b_t = jnp.split(ab_saved, 2, axis=0)
            dact_t = jnp.transpose(dact_d, (2, 0, 1))
            da_t, db_t = _contract_trimul_cf_bwd(dact_t, a_t, b_t, equation)
            dab_f = jnp.concatenate([da_t, db_t], axis=0).astype(jnp.float32)

            # Recompute ONLY gate g = x_ln @ W_g + b_g (half the width of [p, g]).
            g_t = jnp.dot(w_g.T, norm_2d.T).reshape((c2, n, n))
            s_f = jax.nn.sigmoid(g_t.astype(jnp.float32) + b_g.astype(jnp.float32)[:, None, None])

            # Explicit mask multiply (never infer mask from ab == 0!).
            dp_f = dab_f * mask_f[None, :, :] * s_f
            dg_f = dab_f * ab_saved.astype(jnp.float32) * (1.0 - s_f)

            dp_2d = dp_f.reshape((c2, n * n)).astype(dtype)
            dg_2d = dg_f.reshape((c2, n * n)).astype(dtype)
            dpg_t = jnp.concatenate([dp_2d, dg_2d], axis=0)
            w_pg = jnp.concatenate([w_p, w_g], axis=1)
            d_norm_2d = jnp.dot(w_pg, dpg_t).T

            dw_p = jnp.dot(norm_2d.T, dp_2d.T).astype(w_p.dtype)
            dw_g = jnp.dot(norm_2d.T, dg_2d.T).astype(w_g.dtype)
            db_p = jnp.sum(dp_f, axis=(1, 2), dtype=jnp.float32).astype(b_p.dtype)
            db_g = jnp.sum(dg_f, axis=(1, 2), dtype=jnp.float32).astype(b_g.dtype)
            if mask.dtype == jnp.bool_:
                d_mask = jnp.zeros(mask.shape, dtype=jax.dtypes.float0)
            else:
                # Recompute p only for d_mask; XLA DCEs this completely when mask is frozen.
                p_re_t = jnp.dot(w_p.T, norm_2d.T).reshape((c2, n, n))
                p_re_f = p_re_t.astype(jnp.float32) + b_p.astype(jnp.float32)[:, None, None]
                d_mask = jnp.sum(dab_f * p_re_f * s_f, axis=0, dtype=jnp.float32).astype(mask.dtype)
            return d_norm_2d, dw_p, db_p, dw_g, db_g, d_mask

        a, b = jnp.split(ab_saved, 2, axis=-1)
        da, db = _contract_trimul_nhwc_bwd(dact_d, a, b, equation)
        dab_f = jnp.concatenate([da, db], axis=-1).astype(jnp.float32)

        # Recompute ONLY gate g = x_ln @ W_g + b_g (half the width of [p, g]).
        g = jnp.dot(norm_2d, w_g).reshape((n, n, c2))
        s_f = jax.nn.sigmoid(g.astype(jnp.float32) + b_g.astype(jnp.float32))

        # Explicit mask multiply (never infer mask from ab == 0!).
        dp_f = dab_f * mask_f[..., None] * s_f
        dg_f = dab_f * ab_saved.astype(jnp.float32) * (1.0 - s_f)

        dp_2d = dp_f.reshape((n * n, c2)).astype(dtype)
        dg_2d = dg_f.reshape((n * n, c2)).astype(dtype)
        dpg = jnp.concatenate([dp_2d, dg_2d], axis=1)
        w_pg = jnp.concatenate([w_p, w_g], axis=1)
        d_norm_2d = jnp.dot(dpg, w_pg.T)

        dw_p = jnp.dot(norm_2d.T, dp_2d).astype(w_p.dtype)
        dw_g = jnp.dot(norm_2d.T, dg_2d).astype(w_g.dtype)
        db_p = jnp.sum(dp_f, axis=(0, 1), dtype=jnp.float32).astype(b_p.dtype)
        db_g = jnp.sum(dg_f, axis=(0, 1), dtype=jnp.float32).astype(b_g.dtype)
        if mask.dtype == jnp.bool_:
            d_mask = jnp.zeros(mask.shape, dtype=jax.dtypes.float0)
        else:
            p_re = jnp.dot(norm_2d, w_p).reshape((n, n, c2))
            p_re_f = p_re.astype(jnp.float32) + b_p.astype(jnp.float32)
            d_mask = jnp.sum(dab_f * p_re_f * s_f, axis=-1, dtype=jnp.float32).astype(mask.dtype)
        return d_norm_2d, dw_p, db_p, dw_g, db_g, d_mask

    _op.defvjp(_fwd, _bwd)
    return _op


def tpu_trimul_core(
    norm_2d: jax.Array,
    w_p: jax.Array,
    b_p: jax.Array,
    w_g: jax.Array,
    b_g: jax.Array,
    mask: jax.Array,
    *,
    equation: str = "ikc,jkc->ijc",
    mode: str | None = None,
    channel_first: bool | None = None,
) -> jax.Array:
    """Pure-JAX TPU TriMul projection+gate+contraction core returning ``[N, N, C_mid]``."""
    eq = str(equation).replace(" ", "")
    if eq not in _SUPPORTED_EQUATIONS:
        raise ValueError(f"Unsupported TriMul equation: {equation!r}")
    eff_mode = active_tpu_trimul_mode(True) if mode is None else _normalize_trimul_mode(mode)
    if eff_mode == "stock":
        eff_mode = "pg4_autodiff"
    cf = active_tpu_trimul_channel_first() if channel_first is None else bool(channel_first)
    if eff_mode == "pg4_b7_alg":
        return _make_b7_alg_op(eq, cf)(norm_2d, w_p, b_p, w_g, b_g, mask)
    return _trimul_pg4_autodiff(norm_2d, w_p, b_p, w_g, b_g, mask, equation=eq, channel_first=cf)


def tpu_tri_mul_forward(
    tm_module,
    left_act: jax.Array,
    left_mask: jax.Array,
    *,
    mode: str | None = None,
    channel_first: bool | None = None,
):
    """Haiku-compatible Cloud TPU TriMul forward matching ``accel.fast_tri_mul_forward``.

    Returns ``None`` when the call should fall through to stock ``TriangleMultiplication``.
    """
    from ariax_formers.tpu import _accel_tpu

    if not _accel_tpu.is_tpu_backend():
        return None
    gc = tm_module.global_config
    c = tm_module.config
    fk = bool(gc.get("fast_kernels", True))
    eff_mode = active_tpu_trimul_mode(fk) if mode is None else _normalize_trimul_mode(mode)
    if eff_mode == "stock":
        return None
    eq = str(c.equation).replace(" ", "")
    if (
        left_act.dtype not in (jnp.bfloat16, jnp.float16)
        or left_act.ndim != 3
        or left_act.shape[0] != left_act.shape[1]
        or left_mask.ndim != 2
        or left_mask.shape != left_act.shape[:2]
        or eq not in _SUPPORTED_EQUATIONS
    ):
        return None

    from ariax_formers.tpu import _af2_compat as _af2c
    common_modules, modules, utils = _af2c.load_common_modules(), _af2c.load_modules(), _af2c.load_utils()

    n = int(left_act.shape[0])
    c_in = int(left_act.shape[-1])
    c_mid = int(c.num_intermediate_channel)

    if c.fuse_projection_weights:
        norm_act = modules._layer_norm(axis=-1, name="left_norm_input")(left_act)
        w_p, b_p = _linear_params("projection", c_in, 2 * c_mid, norm_act.dtype, "linear", 0.0)
        w_g, b_g = _linear_params("gate", c_in, 2 * c_mid, norm_act.dtype, utils.final_init(gc), 1.0)
    else:
        norm_act = common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True, name="layer_norm_input"
        )(left_act)
        w_lp, b_lp = _linear_params("left_projection", c_in, c_mid, norm_act.dtype, "linear", 0.0)
        w_rp, b_rp = _linear_params("right_projection", c_in, c_mid, norm_act.dtype, "linear", 0.0)
        w_lg, b_lg = _linear_params("left_gate", c_in, c_mid, norm_act.dtype, utils.final_init(gc), 1.0)
        w_rg, b_rg = _linear_params("right_gate", c_in, c_mid, norm_act.dtype, utils.final_init(gc), 1.0)
        w_p = jnp.concatenate([w_lp, w_rp], axis=1)
        w_g = jnp.concatenate([w_lg, w_rg], axis=1)
        b_p = jnp.concatenate([b_lp, b_rp], axis=0)
        b_g = jnp.concatenate([b_lg, b_rg], axis=0)

    norm_2d = norm_act.reshape((n * n, c_in))
    act = tpu_trimul_core(
        norm_2d,
        w_p,
        b_p,
        w_g,
        b_g,
        left_mask,
        equation=eq,
        mode=eff_mode,
        channel_first=channel_first,
    )

    if c.fuse_projection_weights:
        act = modules._layer_norm(axis=-1, name="center_norm")(act)
    else:
        act = common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True, name="center_layer_norm"
        )(act)

    w_o, b_o = _linear_params("output_projection", c_mid, c_in, act.dtype, utils.final_init(gc), 0.0)
    w_go, b_go = _linear_params("gating_linear", c_in, c_in, norm_act.dtype, utils.final_init(gc), 1.0)
    out_2d = jnp.dot(act.reshape((n * n, c_mid)), w_o) + b_o
    go_2d = jax.nn.sigmoid(jnp.dot(norm_2d, w_go) + b_go)
    return (out_2d * go_2d).reshape((n, n, c_in))
