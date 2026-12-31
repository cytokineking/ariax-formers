# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave M2-1 fused Metal post-op + pre-norm PairTransition+Res FFI wrappers.

Provides `custom_vjp` + `custom_vmap` bindings for:
  - `metaljax_fused_drop_res_add_ln_{fwd,bwd}` (`caps & 0x800`, opt-out `TC2_METAL_DROP_RES_LN=0`)
  - `metaljax_fused_gate_drop_res_add_ln_{fwd,bwd}` (`caps & 0x800`, opt-out `TC2_METAL_DROP_RES_LN=0`)
  - `metaljax_pair_transition_addres_{fwd,bwd}` (`caps & 0x2000`, opt-out `TC2_METAL_PT_ADDRES=0`)

Kept separate from `ariax_formers/metal/_accel_metal.py` so M2-1 and M2-2 remain strictly
file-disjoint while preserving 100% compatibility with older fbc7/fbc8 wheels (`0x3ff`).
"""
from __future__ import annotations

from functools import partial
import math
import os
from types import SimpleNamespace
from typing import Any

import importlib
import sys

from . import _apple
from . import _metal_dispatch_policy as policy

jax: Any = None
jnp: Any = None
_JAX_READY = False
_LAZY_OPS_READY = False


def _ensure_jax() -> None:
    global jax, jnp, _JAX_READY
    if _JAX_READY:
        return
    import jax as _jax
    import jax.numpy as _jnp

    jax = _jax
    jnp = _jnp
    _JAX_READY = True


_ALLOWED_MODEL_NAMESPACE_PREFIXES: tuple[str, ...] = (
    "alphafold.",
    "colabfold.",
    "colabdesign.",
    "alphafold3.",
    "ariax_formers.",
)
_ALLOWED_MODEL_LEAVES: frozenset[str] = frozenset({"mapping", "modules"})


def _is_allowed_model_module(mod_name: str) -> bool:
    return any(mod_name.startswith(prefix) for prefix in _ALLOWED_MODEL_NAMESPACE_PREFIXES)


def _is_allowed_import_module(mod_name: str) -> bool:
    """Allow dynamic import of sibling AF2 forks without importing proprietary ``bindcraft.*``."""
    return bool(mod_name) and mod_name != "bindcraft" and not mod_name.startswith("bindcraft.")


def _resolve_af2_model_module(owner_module, leaf: str):
    """Resolve sibling AlphaFold ``mapping`` or ``modules`` dynamically from *owner_module*.

    Prefers the already-loaded sibling module matching ``owner_module.__class__.__module__``
    in ``sys.modules`` (covering ``colabdesign.*``, ``alphafold.*``, ``bindcraft.*``, and
    any vendored fork without grabbing a mismatched package). Never invokes
    ``importlib.import_module`` on ``bindcraft.*``.
    """
    if leaf not in _ALLOWED_MODEL_LEAVES:
        raise ImportError(f"Disallowed AlphaFold module leaf {leaf!r}.")
    owner_pkg = str(getattr(owner_module.__class__, "__module__", "") or "")
    candidates: list[str] = []
    if "." in owner_pkg:
        derived = owner_pkg.rsplit(".", 1)[0] + f".{leaf}"
        candidates.append(derived)
    fallback = f"alphafold.model.{leaf}"
    if fallback not in candidates:
        candidates.append(fallback)
    for mod_name in candidates:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            return mod
    for mod_name in candidates:
        if not _is_allowed_import_module(mod_name):
            continue
        try:
            return importlib.import_module(mod_name)
        except Exception:
            continue
    raise ImportError(
        f"Could not resolve AlphaFold module {leaf!r} for fallback path (tried {candidates})."
    )

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

ENV_DROP_RES_LN = "TC2_METAL_DROP_RES_LN"
ENV_PT_ADDRES = "TC2_METAL_PT_ADDRES"


def _env_disabled(name: str, default: str = "1") -> bool:
    return policy.is_metal_disabled() or policy.get_metal_env(name, default=default).strip().lower() in _FALSE_VALUES


def drop_res_add_ln_enabled(*, caps: int | None = None) -> bool:
    """Enable fused drop_res_add_ln / gate_drop_res_add_ln when plugin advertises caps & 0x800."""
    if not _apple.is_metal_backend() or _env_disabled("BC2_FAST_KERNELS"):
        return False
    if _env_disabled(policy.ENV_EVO_POST_OP) or _env_disabled(ENV_DROP_RES_LN):
        return False
    if caps is None:
        from . import _accel_metal

        eff = _accel_metal.metal_plugin_capabilities()
    else:
        eff = int(caps)
    return policy.caps_has_drop_res_add_ln(eff)


def pair_trans_addres_enabled(*, caps: int | None = None) -> bool:
    """Enable fused pre-norm PairTransitionAddRes when plugin advertises caps & 0x2000."""
    if not _apple.is_metal_backend() or _env_disabled("BC2_FAST_KERNELS"):
        return False
    if _env_disabled(policy.ENV_PAIR_TRANS_NAX) or _env_disabled(ENV_PT_ADDRES):
        return False
    if caps is None:
        from . import _accel_metal

        eff = _accel_metal.metal_plugin_capabilities()
    else:
        eff = int(caps)
    return policy.caps_has_pair_trans_addres(eff)


def _expand_batch_dim(arr: jnp.ndarray, batched: bool, axis_size: int) -> jnp.ndarray:
    _ensure_jax()
    if batched:
        return arr
    return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)


def _expand_rng_key_for_vmap(
    rng_key: jnp.ndarray, k_batched: bool, axis_size: int, expanded_act: jnp.ndarray
) -> jnp.ndarray:
    """Expand RNG keys for vmap, flattening [T, 2] -> [T * B, 2] when act is [T, B, N, N, C]."""
    _ensure_jax()
    k_exp = _expand_batch_dim(rng_key, k_batched, axis_size)
    if expanded_act.ndim >= 5 and k_exp.ndim == 2 and k_exp.shape == (axis_size, 2):
        inner_b = math.prod(int(d) for d in expanded_act.shape[1:-3])
        if inner_b > 1:
            return jnp.repeat(k_exp, inner_b, axis=0)
    return k_exp


def _raw_rng_key_u32(rng_key) -> jnp.ndarray:
    _ensure_jax()
    if hasattr(rng_key, "dtype") and jax.dtypes.issubdtype(rng_key.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(rng_key).astype(jnp.uint32)
    return jnp.asarray(rng_key, dtype=jnp.uint32)


def _normalize_scalar_f32(val) -> jnp.ndarray:
    _ensure_jax()
    arr = jnp.asarray(val, dtype=jnp.float32)
    if arr.ndim == 0:
        return arr.reshape((1,))
    return arr.reshape((1,)) if arr.size == 1 else arr


def _unpack_relu_mask_lsb(relu_mask: jnp.ndarray, hidden_dim: int) -> jnp.ndarray:
    _ensure_jax()
    shifts = jnp.arange(32, dtype=jnp.uint32)
    bits = ((relu_mask[..., None] >> shifts) & jnp.uint32(1)).astype(jnp.bool_)
    return bits.reshape(relu_mask.shape[:-1] + (relu_mask.shape[-1] * 32,))[..., :hidden_dim]


def _ln_param_grads(res_out: jnp.ndarray, d_ln_out: jnp.ndarray, eps_f32: jnp.ndarray, gamma, beta, has_ln_offset: bool):
    """Compute Haiku LN parameter grads in Python so frozen AF2 weights DCE them completely."""
    _ensure_jax()
    s_f = res_out.astype(jnp.float32)
    mean = jnp.mean(s_f, axis=-1, keepdims=True)
    rstd = jax.lax.rsqrt(jnp.var(s_f, axis=-1, keepdims=True) + eps_f32)
    xhat = (s_f - mean) * rstd
    d_ln_f = d_ln_out.astype(jnp.float32)
    reduce_axes = tuple(range(res_out.ndim - 1))
    d_gamma = jnp.sum(d_ln_f * xhat, axis=reduce_axes, dtype=jnp.float32).astype(gamma.dtype)
    d_beta = (
        jnp.sum(d_ln_f, axis=reduce_axes, dtype=jnp.float32).astype(beta.dtype)
        if has_ln_offset
        else None
    )
    return d_gamma, d_beta


def _pair_trans_addres_ffi_kwargs(need_mask: int | None) -> dict[str, Any]:
    if need_mask is None:
        return {}
    return {
        "custom_call_api_version": 2,
        "legacy_backend_config": f"need_mask={int(bool(need_mask))}",
    }


# ---------------------------------------------------------------------------
# 1. Fused drop_res_add_ln (custom_vjp + custom_vmap, caps & 0x800)
# ---------------------------------------------------------------------------


def make_fused_drop_res_add_ln_op(*, fwd_fn=None, bwd_fn=None):
    _ensure_jax()
    """Build custom_vjp + custom_vmap wrapper for `metaljax_fused_drop_res_add_ln_{fwd,bwd}`."""

    def _call_fwd(residual, x, bias, gamma, beta, rng_key, drop_rate, eps, bcast_mode, has_bias, has_ln_offset):
        if fwd_fn is not None:
            return fwd_fn(residual, x, bias, gamma, beta, rng_key, drop_rate, eps, bcast_mode, has_bias, has_ln_offset)
        return jax.ffi.ffi_call(
            "metaljax_fused_drop_res_add_ln_fwd",
            (
                jax.ShapeDtypeStruct(residual.shape, residual.dtype),
                jax.ShapeDtypeStruct(residual.shape, residual.dtype),
            ),
            vmap_method="sequential",
        )(
            residual,
            x,
            bias,
            gamma,
            beta,
            rng_key,
            drop_rate,
            eps,
            bcast_mode=int(bcast_mode),
            has_bias=int(bool(has_bias)),
            has_ln_offset=int(bool(has_ln_offset)),
        )

    def _call_bwd(d_res_out, d_ln_out, res_out, gamma, rng_key, drop_rate, eps, bcast_mode, has_bias):
        if bwd_fn is not None:
            return bwd_fn(d_res_out, d_ln_out, res_out, gamma, rng_key, drop_rate, eps, bcast_mode, has_bias)
        return jax.ffi.ffi_call(
            "metaljax_fused_drop_res_add_ln_bwd",
            (
                jax.ShapeDtypeStruct(res_out.shape, res_out.dtype),
                jax.ShapeDtypeStruct(res_out.shape, res_out.dtype),
            ),
            vmap_method="sequential",
        )(
            d_res_out,
            d_ln_out,
            res_out,
            gamma,
            rng_key,
            drop_rate,
            eps,
            bcast_mode=int(bcast_mode),
            has_bias=int(bool(has_bias)),
            need_param_grads=0,
        )

    def _make_prims(bcast_mode: int, has_bias: int, has_ln_offset: int):
        @jax.custom_batching.custom_vmap
        def _fwd_prim(residual, x, bias, gamma, beta, rng_key, drop_rate, eps):
            return _call_fwd(
                residual, x, bias, gamma, beta, rng_key, drop_rate, eps, bcast_mode, has_bias, has_ln_offset
            )

        @_fwd_prim.def_vmap
        def _fwd_prim_vmap(axis_size, in_batched, residual, x, bias, gamma, beta, rng_key, drop_rate, eps):
            r_b, x_b, b_b, g_b, bt_b, k_b, dr_b, e_b = in_batched
            if not any((b_b, g_b, bt_b, dr_b, e_b)):
                res_exp = _expand_batch_dim(residual, r_b, axis_size)
                return (
                    _call_fwd(
                        res_exp,
                        _expand_batch_dim(x, x_b, axis_size),
                        bias,
                        gamma,
                        beta,
                        _expand_rng_key_for_vmap(rng_key, k_b, axis_size, res_exp),
                        drop_rate,
                        eps,
                        bcast_mode,
                        has_bias,
                        has_ln_offset,
                    ),
                    (True, True),
                )
            out = jax.vmap(
                lambda rr, xx, bb, gg, bt, kk, dr, ep: _call_fwd(
                    rr, xx, bb, gg, bt, kk, dr, ep, bcast_mode, has_bias, has_ln_offset
                ),
                in_axes=tuple(0 if flg else None for flg in in_batched),
            )(residual, x, bias, gamma, beta, rng_key, drop_rate, eps)
            return out, (True, True)

        @jax.custom_batching.custom_vmap
        def _bwd_prim(d_res_out, d_ln_out, res_out, gamma, rng_key, drop_rate, eps):
            return _call_bwd(d_res_out, d_ln_out, res_out, gamma, rng_key, drop_rate, eps, bcast_mode, has_bias)

        @_bwd_prim.def_vmap
        def _bwd_prim_vmap(axis_size, in_batched, d_res_out, d_ln_out, res_out, gamma, rng_key, drop_rate, eps):
            dro_b, dlo_b, ro_b, g_b, k_b, dr_b, e_b = in_batched
            if not any((g_b, dr_b, e_b)):
                ro_exp = _expand_batch_dim(res_out, ro_b, axis_size)
                return (
                    _call_bwd(
                        _expand_batch_dim(d_res_out, dro_b, axis_size),
                        _expand_batch_dim(d_ln_out, dlo_b, axis_size),
                        ro_exp,
                        gamma,
                        _expand_rng_key_for_vmap(rng_key, k_b, axis_size, ro_exp),
                        drop_rate,
                        eps,
                        bcast_mode,
                        has_bias,
                    ),
                    (True, True),
                )
            out = jax.vmap(
                lambda dro, dlo, ro, gg, kk, dr, ep: _call_bwd(
                    dro, dlo, ro, gg, kk, dr, ep, bcast_mode, has_bias
                ),
                in_axes=tuple(0 if flg else None for flg in in_batched),
            )(d_res_out, d_ln_out, res_out, gamma, rng_key, drop_rate, eps)
            return out, (True, True)

        return _fwd_prim, _bwd_prim

    @partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10))
    def _op(residual, x, bias, gamma, beta, rng_key, drop_rate, eps, bcast_mode, has_bias, has_ln_offset):
        fwd_prim, _ = _make_prims(int(bcast_mode), int(bool(has_bias)), int(bool(has_ln_offset)))
        return fwd_prim(
            residual,
            x,
            bias,
            gamma.astype(jnp.float32),
            beta.astype(jnp.float32),
            rng_key,
            drop_rate,
            eps.astype(jnp.float32),
        )

    def _op_fwd(residual, x, bias, gamma, beta, rng_key, drop_rate, eps, bcast_mode, has_bias, has_ln_offset):
        gf = gamma.astype(jnp.float32)
        btf = beta.astype(jnp.float32)
        ef = eps.astype(jnp.float32)
        fwd_prim, _ = _make_prims(int(bcast_mode), int(bool(has_bias)), int(bool(has_ln_offset)))
        res_out, ln_out = fwd_prim(residual, x, bias, gf, btf, rng_key, drop_rate, ef)
        return (res_out, ln_out), (res_out, bias, gf, gamma, beta, rng_key, drop_rate, ef)

    def _op_bwd(bcast_mode, has_bias, has_ln_offset, res, cot):
        res_out, bias, gf, gamma, beta, rng_key, drop_rate, ef = res
        d_res_out, d_ln_out = cot
        d_res_c = d_res_out.astype(res_out.dtype)
        d_ln_c = d_ln_out.astype(res_out.dtype)
        _, bwd_prim = _make_prims(int(bcast_mode), int(bool(has_bias)), int(bool(has_ln_offset)))
        d_residual, dx = bwd_prim(d_res_c, d_ln_c, res_out, gf, rng_key, drop_rate, ef)
        reduce_axes = tuple(range(res_out.ndim - 1))
        d_bias = (
            jnp.sum(dx, axis=reduce_axes, dtype=jnp.float32).astype(bias.dtype)
            if has_bias
            else None
        )
        d_gamma, d_beta = _ln_param_grads(res_out, d_ln_c, ef, gamma, beta, bool(has_ln_offset))
        return d_residual, dx, d_bias, d_gamma, d_beta, None, None, None

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


# Lazy-initialized in _ensure_lazy_ops(): _fused_drop_res_add_ln_op


def metal_fused_drop_res_add_ln(
    residual: jnp.ndarray,
    x: jnp.ndarray,
    bias: jnp.ndarray | None,
    gamma: jnp.ndarray,
    beta: jnp.ndarray | None,
    rng_key,
    drop_rate,
    eps: float | jnp.ndarray = 1e-5,
    *,
    bcast_mode: int = 0,
    has_bias: bool | int = True,
    has_ln_offset: bool | int = True,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fused bias + broadcast dropout + residual add + Haiku LN (caps & 0x800)."""
    _ensure_jax()
    eff_has_bias = int(bool(has_bias) and bias is not None)
    eff_has_ln_offset = int(bool(has_ln_offset) and beta is not None)
    c_dim = int(x.shape[-1])
    b_arr = jnp.zeros((c_dim,), dtype=residual.dtype) if bias is None else bias.astype(residual.dtype)
    bt_arr = jnp.zeros((c_dim,), dtype=jnp.float32) if beta is None else beta
    key_u32 = _raw_rng_key_u32(rng_key)
    dr_arr = _normalize_scalar_f32(drop_rate)
    eps_arr = _normalize_scalar_f32(eps)
    _ensure_lazy_ops()
    return _fused_drop_res_add_ln_op(
        residual,
        x.astype(residual.dtype),
        b_arr,
        gamma,
        bt_arr,
        key_u32,
        dr_arr,
        eps_arr,
        int(bcast_mode),
        eff_has_bias,
        eff_has_ln_offset,
    )


# ---------------------------------------------------------------------------
# 2. Fused gate_drop_res_add_ln (custom_vjp + custom_vmap, caps & 0x800)
# ---------------------------------------------------------------------------


def make_fused_gate_drop_res_add_ln_op(*, fwd_fn=None, bwd_fn=None):
    _ensure_jax()
    """Build custom_vjp + custom_vmap wrapper for `metaljax_fused_gate_drop_res_add_ln_{fwd,bwd}`."""

    def _call_fwd(
        residual,
        x,
        bias,
        gate,
        gate_bias,
        gamma,
        beta,
        rng_key,
        drop_rate,
        eps,
        bcast_mode,
        has_bias,
        has_gate_bias,
        has_ln_offset,
    ):
        if fwd_fn is not None:
            return fwd_fn(
                residual,
                x,
                bias,
                gate,
                gate_bias,
                gamma,
                beta,
                rng_key,
                drop_rate,
                eps,
                bcast_mode,
                has_bias,
                has_gate_bias,
                has_ln_offset,
            )
        return jax.ffi.ffi_call(
            "metaljax_fused_gate_drop_res_add_ln_fwd",
            (
                jax.ShapeDtypeStruct(residual.shape, residual.dtype),
                jax.ShapeDtypeStruct(residual.shape, residual.dtype),
            ),
            vmap_method="sequential",
        )(
            residual,
            x,
            bias,
            gate,
            gate_bias,
            gamma,
            beta,
            rng_key,
            drop_rate,
            eps,
            bcast_mode=int(bcast_mode),
            has_bias=int(bool(has_bias)),
            has_gate_bias=int(bool(has_gate_bias)),
            has_ln_offset=int(bool(has_ln_offset)),
        )

    def _call_bwd(
        d_res_out,
        d_ln_out,
        res_out,
        x,
        bias,
        gate,
        gate_bias,
        gamma,
        rng_key,
        drop_rate,
        eps,
        bcast_mode,
        has_bias,
        has_gate_bias,
    ):
        if bwd_fn is not None:
            return bwd_fn(
                d_res_out,
                d_ln_out,
                res_out,
                x,
                bias,
                gate,
                gate_bias,
                gamma,
                rng_key,
                drop_rate,
                eps,
                bcast_mode,
                has_bias,
                has_gate_bias,
            )
        return jax.ffi.ffi_call(
            "metaljax_fused_gate_drop_res_add_ln_bwd",
            (
                jax.ShapeDtypeStruct(res_out.shape, res_out.dtype),
                jax.ShapeDtypeStruct(x.shape, x.dtype),
                jax.ShapeDtypeStruct(gate.shape, gate.dtype),
            ),
            vmap_method="sequential",
        )(
            d_res_out,
            d_ln_out,
            res_out,
            x,
            bias,
            gate,
            gate_bias,
            gamma,
            rng_key,
            drop_rate,
            eps,
            bcast_mode=int(bcast_mode),
            has_bias=int(bool(has_bias)),
            has_gate_bias=int(bool(has_gate_bias)),
            need_param_grads=0,
        )

    def _make_prims(bcast_mode: int, has_bias: int, has_gate_bias: int, has_ln_offset: int):
        @jax.custom_batching.custom_vmap
        def _fwd_prim(residual, x, bias, gate, gate_bias, gamma, beta, rng_key, drop_rate, eps):
            return _call_fwd(
                residual,
                x,
                bias,
                gate,
                gate_bias,
                gamma,
                beta,
                rng_key,
                drop_rate,
                eps,
                bcast_mode,
                has_bias,
                has_gate_bias,
                has_ln_offset,
            )

        @_fwd_prim.def_vmap
        def _fwd_prim_vmap(
            axis_size, in_batched, residual, x, bias, gate, gate_bias, gamma, beta, rng_key, drop_rate, eps
        ):
            r_b, x_b, b_b, g_b, gb_b, gm_b, bt_b, k_b, dr_b, e_b = in_batched
            if not any((b_b, gb_b, gm_b, bt_b, dr_b, e_b)):
                res_exp = _expand_batch_dim(residual, r_b, axis_size)
                return (
                    _call_fwd(
                        res_exp,
                        _expand_batch_dim(x, x_b, axis_size),
                        bias,
                        _expand_batch_dim(gate, g_b, axis_size),
                        gate_bias,
                        gamma,
                        beta,
                        _expand_rng_key_for_vmap(rng_key, k_b, axis_size, res_exp),
                        drop_rate,
                        eps,
                        bcast_mode,
                        has_bias,
                        has_gate_bias,
                        has_ln_offset,
                    ),
                    (True, True),
                )
            out = jax.vmap(
                lambda rr, xx, bb, gg, gbb, gm, bt, kk, dr, ep: _call_fwd(
                    rr,
                    xx,
                    bb,
                    gg,
                    gbb,
                    gm,
                    bt,
                    kk,
                    dr,
                    ep,
                    bcast_mode,
                    has_bias,
                    has_gate_bias,
                    has_ln_offset,
                ),
                in_axes=tuple(0 if flg else None for flg in in_batched),
            )(residual, x, bias, gate, gate_bias, gamma, beta, rng_key, drop_rate, eps)
            return out, (True, True)

        @jax.custom_batching.custom_vmap
        def _bwd_prim(d_res_out, d_ln_out, res_out, x, bias, gate, gate_bias, gamma, rng_key, drop_rate, eps):
            return _call_bwd(
                d_res_out,
                d_ln_out,
                res_out,
                x,
                bias,
                gate,
                gate_bias,
                gamma,
                rng_key,
                drop_rate,
                eps,
                bcast_mode,
                has_bias,
                has_gate_bias,
            )

        @_bwd_prim.def_vmap
        def _bwd_prim_vmap(
            axis_size, in_batched, d_res_out, d_ln_out, res_out, x, bias, gate, gate_bias, gamma, rng_key, drop_rate, eps
        ):
            dro_b, dlo_b, ro_b, x_b, b_b, g_b, gb_b, gm_b, k_b, dr_b, e_b = in_batched
            if not any((b_b, gb_b, gm_b, dr_b, e_b)):
                ro_exp = _expand_batch_dim(res_out, ro_b, axis_size)
                return (
                    _call_bwd(
                        _expand_batch_dim(d_res_out, dro_b, axis_size),
                        _expand_batch_dim(d_ln_out, dlo_b, axis_size),
                        ro_exp,
                        _expand_batch_dim(x, x_b, axis_size),
                        bias,
                        _expand_batch_dim(gate, g_b, axis_size),
                        gate_bias,
                        gamma,
                        _expand_rng_key_for_vmap(rng_key, k_b, axis_size, ro_exp),
                        drop_rate,
                        eps,
                        bcast_mode,
                        has_bias,
                        has_gate_bias,
                    ),
                    (True, True, True),
                )
            out = jax.vmap(
                lambda dro, dlo, ro, xx, bb, gg, gbb, gm, kk, dr, ep: _call_bwd(
                    dro,
                    dlo,
                    ro,
                    xx,
                    bb,
                    gg,
                    gbb,
                    gm,
                    kk,
                    dr,
                    ep,
                    bcast_mode,
                    has_bias,
                    has_gate_bias,
                ),
                in_axes=tuple(0 if flg else None for flg in in_batched),
            )(d_res_out, d_ln_out, res_out, x, bias, gate, gate_bias, gamma, rng_key, drop_rate, eps)
            return out, (True, True, True)

        return _fwd_prim, _bwd_prim

    @partial(jax.custom_vjp, nondiff_argnums=(10, 11, 12, 13))
    def _op(
        residual,
        x,
        bias,
        gate,
        gate_bias,
        gamma,
        beta,
        rng_key,
        drop_rate,
        eps,
        bcast_mode,
        has_bias,
        has_gate_bias,
        has_ln_offset,
    ):
        fwd_prim, _ = _make_prims(
            int(bcast_mode), int(bool(has_bias)), int(bool(has_gate_bias)), int(bool(has_ln_offset))
        )
        return fwd_prim(
            residual,
            x,
            bias,
            gate,
            gate_bias,
            gamma.astype(jnp.float32),
            beta.astype(jnp.float32),
            rng_key,
            drop_rate,
            eps.astype(jnp.float32),
        )

    def _op_fwd(
        residual,
        x,
        bias,
        gate,
        gate_bias,
        gamma,
        beta,
        rng_key,
        drop_rate,
        eps,
        bcast_mode,
        has_bias,
        has_gate_bias,
        has_ln_offset,
    ):
        gf = gamma.astype(jnp.float32)
        btf = beta.astype(jnp.float32)
        ef = eps.astype(jnp.float32)
        fwd_prim, _ = _make_prims(
            int(bcast_mode), int(bool(has_bias)), int(bool(has_gate_bias)), int(bool(has_ln_offset))
        )
        res_out, ln_out = fwd_prim(residual, x, bias, gate, gate_bias, gf, btf, rng_key, drop_rate, ef)
        return (res_out, ln_out), (res_out, x, bias, gate, gate_bias, gf, gamma, beta, rng_key, drop_rate, ef)

    def _op_bwd(bcast_mode, has_bias, has_gate_bias, has_ln_offset, res, cot):
        res_out, x, bias, gate, gate_bias, gf, gamma, beta, rng_key, drop_rate, ef = res
        d_res_out, d_ln_out = cot
        d_res_c = d_res_out.astype(res_out.dtype)
        d_ln_c = d_ln_out.astype(res_out.dtype)
        _, bwd_prim = _make_prims(
            int(bcast_mode), int(bool(has_bias)), int(bool(has_gate_bias)), int(bool(has_ln_offset))
        )
        d_residual, dx, dgate = bwd_prim(
            d_res_c, d_ln_c, res_out, x, bias, gate, gate_bias, gf, rng_key, drop_rate, ef
        )
        reduce_axes = tuple(range(res_out.ndim - 1))
        d_bias = (
            jnp.sum(dx, axis=reduce_axes, dtype=jnp.float32).astype(bias.dtype)
            if has_bias
            else None
        )
        d_gate_bias = (
            jnp.sum(dgate, axis=reduce_axes, dtype=jnp.float32).astype(gate_bias.dtype)
            if has_gate_bias
            else None
        )
        d_gamma, d_beta = _ln_param_grads(res_out, d_ln_c, ef, gamma, beta, bool(has_ln_offset))
        return d_residual, dx, d_bias, dgate, d_gate_bias, d_gamma, d_beta, None, None, None

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


# Lazy-initialized in _ensure_lazy_ops(): _fused_gate_drop_res_add_ln_op


def metal_fused_gate_drop_res_add_ln(
    residual: jnp.ndarray,
    x: jnp.ndarray,
    bias: jnp.ndarray | None,
    gate: jnp.ndarray,
    gate_bias: jnp.ndarray | None,
    gamma: jnp.ndarray,
    beta: jnp.ndarray | None,
    rng_key,
    drop_rate,
    eps: float | jnp.ndarray = 1e-5,
    *,
    bcast_mode: int = 0,
    has_bias: bool | int = True,
    has_gate_bias: bool | int = True,
    has_ln_offset: bool | int = True,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fused sigmoid(gate + gate_bias) * (x + bias) + dropout + residual + Haiku LN (caps & 0x800)."""
    _ensure_jax()
    eff_has_bias = int(bool(has_bias) and bias is not None)
    eff_has_gate_bias = int(bool(has_gate_bias) and gate_bias is not None)
    eff_has_ln_offset = int(bool(has_ln_offset) and beta is not None)
    c_dim = int(x.shape[-1])
    b_arr = jnp.zeros((c_dim,), dtype=residual.dtype) if bias is None else bias.astype(residual.dtype)
    gb_arr = jnp.zeros((c_dim,), dtype=residual.dtype) if gate_bias is None else gate_bias.astype(residual.dtype)
    bt_arr = jnp.zeros((c_dim,), dtype=jnp.float32) if beta is None else beta
    key_u32 = _raw_rng_key_u32(rng_key)
    dr_arr = _normalize_scalar_f32(drop_rate)
    eps_arr = _normalize_scalar_f32(eps)
    _ensure_lazy_ops()
    return _fused_gate_drop_res_add_ln_op(
        residual,
        x.astype(residual.dtype),
        b_arr,
        gate.astype(residual.dtype),
        gb_arr,
        gamma,
        bt_arr,
        key_u32,
        dr_arr,
        eps_arr,
        int(bcast_mode),
        eff_has_bias,
        eff_has_gate_bias,
        eff_has_ln_offset,
    )


# ---------------------------------------------------------------------------
# 3. Pre-norm PairTransitionAddRes (custom_vjp + custom_vmap, caps & 0x2000)
# ---------------------------------------------------------------------------


def make_pair_transition_addres_op(*, fwd_fn=None, bwd_fn=None, need_mask: int | None = None):
    _ensure_jax()
    """Build custom_vjp + custom_vmap wrapper for pre-norm `metaljax_pair_transition_addres_{fwd,bwd}`.

    Computes `out = residual + relu(x_normed @ w1 + b1) @ w2 + b2` directly in the
    NAX fc2 epilogue (zero extra `[M, C]` DRAM pass). `d_residual == dy` identically.
    """

    def _call_fwd(x_normed, w1, b1, w2, b2, residual, *, req_mask: bool):
        if fwd_fn is not None:
            return fwd_fn(x_normed, w1, b1, w2, b2, residual)
        hidden = int(w1.shape[1])
        mask_shape = x_normed.shape[:-1] + ((hidden + 31) // 32,)
        eff_mask = 1 if req_mask else (0 if need_mask is None else int(bool(need_mask)))
        extra = _pair_trans_addres_ffi_kwargs(eff_mask)
        return jax.ffi.ffi_call(
            "metaljax_pair_transition_addres_fwd",
            (
                jax.ShapeDtypeStruct(x_normed.shape, x_normed.dtype),
                jax.ShapeDtypeStruct(mask_shape, jnp.uint32),
            ),
            vmap_method="sequential",
            **extra,
        )(x_normed, w1, b1, w2, b2, residual)

    def _call_bwd(dy, x_normed, w1, w2, relu_mask):
        if bwd_fn is not None:
            res = bwd_fn(dy, x_normed, w1, w2, relu_mask)
            return res[0] if isinstance(res, tuple) else res
        return jax.ffi.ffi_call(
            "metaljax_pair_transition_addres_bwd",
            jax.ShapeDtypeStruct(x_normed.shape, x_normed.dtype),
            vmap_method="sequential",
        )(dy, x_normed, w1, w2, relu_mask)

    def _make_fwd_prim(*, req_mask: bool):
        @jax.custom_batching.custom_vmap
        def _prim(x_normed, w1, b1, w2, b2, residual):
            return _call_fwd(x_normed, w1, b1, w2, b2, residual, req_mask=req_mask)

        @_prim.def_vmap
        def _prim_vmap(axis_size, in_batched, x_normed, w1, b1, w2, b2, residual):
            x_b, w1_b, b1_b, w2_b, b2_b, r_b = in_batched
            if not any((w1_b, b1_b, w2_b, b2_b)):
                return (
                    _call_fwd(
                        _expand_batch_dim(x_normed, x_b, axis_size),
                        w1,
                        b1,
                        w2,
                        b2,
                        _expand_batch_dim(residual, r_b, axis_size),
                        req_mask=req_mask,
                    ),
                    (True, True),
                )
            out = jax.vmap(
                lambda xx, a, b, c, d, rr: _call_fwd(xx, a, b, c, d, rr, req_mask=req_mask),
                in_axes=tuple(0 if flg else None for flg in in_batched),
            )(x_normed, w1, b1, w2, b2, residual)
            return out, (True, True)

        return _prim

    _fwd_prim_nomask = _make_fwd_prim(req_mask=False)
    _fwd_prim_mask = _make_fwd_prim(req_mask=True)

    @jax.custom_batching.custom_vmap
    def _bwd_prim(dy, x_normed, w1, w2, relu_mask):
        return _call_bwd(dy, x_normed, w1, w2, relu_mask)

    @_bwd_prim.def_vmap
    def _bwd_prim_vmap(axis_size, in_batched, dy, x_normed, w1, w2, relu_mask):
        dy_b, x_b, w1_b, w2_b, m_b = in_batched
        if not any((w1_b, w2_b)):
            dx = _call_bwd(
                _expand_batch_dim(dy, dy_b, axis_size),
                _expand_batch_dim(x_normed, x_b, axis_size),
                w1,
                w2,
                _expand_batch_dim(relu_mask, m_b, axis_size),
            )
            return dx, True
        out = jax.vmap(
            _call_bwd,
            in_axes=tuple(0 if flg else None for flg in in_batched),
        )(dy, x_normed, w1, w2, relu_mask)
        return out, True

    @jax.custom_vjp
    def _op(x_normed, w1, b1, w2, b2, residual):
        dt = x_normed.dtype
        out, _ = _fwd_prim_nomask(
            x_normed,
            w1.astype(dt),
            b1.astype(dt),
            w2.astype(dt),
            b2.astype(dt),
            residual.astype(dt),
        )
        return out

    def _op_fwd(x_normed, w1, b1, w2, b2, residual):
        dt = x_normed.dtype
        w1_c = w1.astype(dt)
        b1_c = b1.astype(dt)
        w2_c = w2.astype(dt)
        b2_c = b2.astype(dt)
        res_c = residual.astype(dt)
        out, relu_mask = _fwd_prim_mask(x_normed, w1_c, b1_c, w2_c, b2_c, res_c)
        return out, (x_normed, w1, b1, w2, b2, residual, w1_c, b1_c, w2_c, b2_c, relu_mask)

    def _op_bwd(res, dy):
        x_normed, w1, b1, w2, b2, residual, w1_c, b1_c, w2_c, b2_c, relu_mask = res
        dy_c = dy.astype(x_normed.dtype)
        dx_normed = _bwd_prim(dy_c, x_normed, w1_c, w2_c, relu_mask)
        # Weight/bias grads computed in Python so XLA DCEs them 100% on frozen AF2 weights.
        c_in = int(x_normed.shape[-1])
        c_hid = int(w1_c.shape[1])
        x_2d = x_normed.reshape((-1, c_in)).astype(jnp.float32)
        dy_2d = dy_c.reshape((-1, c_in)).astype(jnp.float32)
        active = _unpack_relu_mask_lsb(relu_mask, c_hid).reshape((-1, c_hid))
        h_2d = jnp.where(
            active, jnp.matmul(x_2d, w1_c.astype(jnp.float32)) + b1_c.astype(jnp.float32), 0.0
        )
        dw2 = jnp.matmul(h_2d.T, dy_2d).astype(w2.dtype)
        db2 = jnp.sum(dy_2d, axis=0, dtype=jnp.float32).astype(b2.dtype)
        dh_2d = jnp.where(active, jnp.matmul(dy_2d, w2_c.astype(jnp.float32).T), 0.0)
        dw1 = jnp.matmul(x_2d.T, dh_2d).astype(w1.dtype)
        db1 = jnp.sum(dh_2d, axis=0, dtype=jnp.float32).astype(b1.dtype)
        d_residual = dy.astype(residual.dtype)
        return dx_normed, dw1, db1, dw2, db2, d_residual

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


# Lazy-initialized in _ensure_lazy_ops(): metal_pair_transition_addres


# ---------------------------------------------------------------------------
# 4. Pair-stack seam token constructors & orchestrators
# ---------------------------------------------------------------------------


def make_res_seam(delta: jnp.ndarray):
    _ensure_jax()
    return ("res", delta)


def make_drop_seam(
    x: jnp.ndarray,
    bias: jnp.ndarray | None,
    has_bias: bool,
    safe_key,
    drop_rate,
    use_dropout,
    *,
    skip_drop: bool,
    orientation: str,
    shared_dropout: bool,
):
    _ensure_jax()
    if skip_drop:
        raw_key = jnp.zeros((2,), dtype=jnp.uint32)
        eff_rate = jnp.zeros((1,), dtype=jnp.float32)
        bcast_mode = 0
    else:
        from . import _accel_metal

        bdim = (0 if orientation == "per_row" else 1) if shared_dropout else None
        bcast_mode = _accel_metal.dropout_bcast_mode(bdim)
        raw_key = _raw_rng_key_u32(safe_key.get() if hasattr(safe_key, "get") else safe_key)
        eff_rate = jnp.where(use_dropout, drop_rate, 0.0).astype(jnp.float32).reshape((1,))
    return ("drop", x, bias, bool(has_bias and bias is not None), raw_key, eff_rate, int(bcast_mode))


def make_gate_drop_seam(
    x: jnp.ndarray,
    bias: jnp.ndarray | None,
    gate: jnp.ndarray,
    gate_bias: jnp.ndarray | None,
    has_bias: bool,
    has_gate_bias: bool,
    safe_key,
    drop_rate,
    use_dropout,
    *,
    skip_drop: bool,
    orientation: str,
    shared_dropout: bool,
):
    _ensure_jax()
    if skip_drop:
        raw_key = jnp.zeros((2,), dtype=jnp.uint32)
        eff_rate = jnp.zeros((1,), dtype=jnp.float32)
        bcast_mode = 0
    else:
        from . import _accel_metal

        bdim = (0 if orientation == "per_row" else 1) if shared_dropout else None
        bcast_mode = _accel_metal.dropout_bcast_mode(bdim)
        raw_key = _raw_rng_key_u32(safe_key.get() if hasattr(safe_key, "get") else safe_key)
        eff_rate = jnp.where(use_dropout, drop_rate, 0.0).astype(jnp.float32).reshape((1,))
    return (
        "gate_drop",
        x,
        bias,
        gate,
        gate_bias,
        bool(has_bias and bias is not None),
        bool(has_gate_bias and gate_bias is not None),
        raw_key,
        eff_rate,
        int(bcast_mode),
    )


def materialize_pair_seam(pair_act: jnp.ndarray, pending) -> jnp.ndarray:
    """Flush a pending pair seam token without fusing LayerNorm."""
    _ensure_jax()
    if pending is None:
        return pair_act
    kind = pending[0]
    if kind == "res":
        return pair_act + pending[1]
    from . import _accel_metal

    if kind == "drop":
        _, x, bias, has_bias, raw_key, eff_rate, bcast_mode = pending
        _accel_metal.record_kernel_dispatch("evo_fused_drop_res_add")
        return _accel_metal.metal_fused_drop_res_add(
            pair_act, x, bias, raw_key, eff_rate, bcast_mode=bcast_mode, has_bias=has_bias
        )
    if kind == "gate_drop":
        _, x, bias, gate, gate_bias, has_bias, has_gbias, raw_key, eff_rate, bcast_mode = pending
        _accel_metal.record_kernel_dispatch("evo_fused_gate_drop_res_add")
        return _accel_metal.metal_fused_gate_drop_res_add(
            pair_act,
            x,
            bias,
            gate,
            gate_bias,
            raw_key,
            eff_rate,
            bcast_mode=bcast_mode,
            has_bias=has_bias,
            has_gate_bias=has_gbias,
        )
    raise ValueError(f"Unknown pair seam kind: {kind!r}")


def consume_pair_seam_ln(
    pair_act: jnp.ndarray,
    pending,
    ln_scale: jnp.ndarray,
    ln_offset: jnp.ndarray,
    eps: float | jnp.ndarray = 1e-5,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Consume a pending seam token fused directly with Haiku two-pass FP32 LayerNorm."""
    _ensure_lazy_ops()
    from . import _accel_metal

    eps_arr = _normalize_scalar_f32(eps)
    if pending is None:
        if _accel_metal.select_layernorm_policy(caps=_accel_metal.metal_plugin_capabilities()).enabled:
            normed = _accel_metal._metal_haiku_layernorm_batched(pair_act, ln_scale, ln_offset, eps_arr)
            _accel_metal.record_kernel_dispatch("haiku_ln_ffi")
            return pair_act, normed
        xf = pair_act.astype(jnp.float32)
        mean = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.var(xf, axis=-1, keepdims=True)
        normed = ((xf - mean) * jax.lax.rsqrt(var + eps_arr) * ln_scale + ln_offset).astype(pair_act.dtype)
        return pair_act, normed

    kind = pending[0]
    if kind == "res":
        _accel_metal.record_kernel_dispatch("evo_fused_res_ln")
        return _accel_metal.metal_fused_res_ln(pair_act, pending[1], ln_scale, ln_offset, eps_arr)
    if kind == "drop":
        _, x, bias, has_bias, raw_key, eff_rate, bcast_mode = pending
        _accel_metal.record_kernel_dispatch("evo_fused_drop_res_add_ln")
        return metal_fused_drop_res_add_ln(
            pair_act,
            x,
            bias,
            ln_scale,
            ln_offset,
            raw_key,
            eff_rate,
            eps_arr,
            bcast_mode=bcast_mode,
            has_bias=has_bias,
            has_ln_offset=True,
        )
    if kind == "gate_drop":
        _, x, bias, gate, gate_bias, has_bias, has_gbias, raw_key, eff_rate, bcast_mode = pending
        _accel_metal.record_kernel_dispatch("evo_fused_gate_drop_res_add_ln")
        return metal_fused_gate_drop_res_add_ln(
            pair_act,
            x,
            bias,
            gate,
            gate_bias,
            ln_scale,
            ln_offset,
            raw_key,
            eff_rate,
            eps_arr,
            bcast_mode=bcast_mode,
            has_bias=has_bias,
            has_gate_bias=has_gbias,
            has_ln_offset=True,
        )
    raise ValueError(f"Unknown pair seam kind: {kind!r}")


def _can_use_tri_mul_seam(tm_module, left_act, left_mask) -> bool:
    _ensure_jax()
    c = tm_module.config
    eq = str(c.equation).replace(" ", "")
    return (
        _apple.is_metal_backend()
        and left_act.dtype == jnp.bfloat16
        and left_act.ndim == 3
        and left_act.shape[0] == left_act.shape[1]
        and left_mask.ndim == 2
        and left_mask.shape == left_act.shape[:2]
        and eq in ("ikc,jkc->ijc", "kjc,kic->ijc")
    )


def metal_tri_mul_seam(
    tm_module,
    left_act: jnp.ndarray,
    left_mask: jnp.ndarray,
    pending,
    safe_key,
    use_dropout,
    *,
    skip_drop: bool,
):
    """Run TriangleMultiplication consuming `pending` via fused seam LN and emitting a `gate_drop` seam."""
    _ensure_lazy_ops()
    if not _can_use_tri_mul_seam(tm_module, left_act, left_mask):
        return None
    from . import _accel_metal

    c = tm_module.config
    gc = tm_module.global_config
    n = int(left_act.shape[0])
    c_in = int(left_act.shape[-1])
    c_mid = int(c.num_intermediate_channel)
    caps = _accel_metal.metal_plugin_capabilities()
    tm_decision = policy.select_tri_mul_policy(
        caps=caps,
        seq_len=n,
        c_in=c_in,
        c_mid=c_mid,
        fuse_projection_weights=bool(c.fuse_projection_weights),
        dtype_is_bf16=(left_act.dtype == jnp.bfloat16),
    )
    if tm_decision.impl == "stock":
        policy.record_kernel_fallback(tm_decision.reason)
        return None

    import haiku as hk
    _linear_params = _accel_metal._linear_params
    _final_init = _accel_metal._final_init
    _layer_norm = _accel_metal._layer_norm

    eq = str(c.equation).replace(" ", "")
    incoming = eq == "kjc,kic->ijc"
    use_pg4_ln = tm_decision.impl == "metal_pg4_ln"
    use_r2 = tm_decision.impl in ("metal_pg4", "metal_pg4_ln")
    use_v2 = _accel_metal.tri_mul_v2_enabled(
        caps=caps,
        seq_len=n,
        c_in=c_in,
        c_mid=c_mid,
        dtype_is_bf16=(left_act.dtype == jnp.bfloat16),
        tm_impl=tm_decision.impl,
    )
    norm_name = "left_norm_input" if c.fuse_projection_weights else "layer_norm_input"
    center_name = "center_norm" if c.fuse_projection_weights else "center_layer_norm"
    eps = jnp.asarray([1e-5], dtype=jnp.float32)

    with hk.experimental.name_scope(tm_module.name):
        with hk.experimental.name_scope(norm_name):
            in_scale = hk.get_parameter("scale", (c_in,), jnp.float32, init=hk.initializers.Constant(1.0))
            in_offset = hk.get_parameter("offset", (c_in,), jnp.float32, init=hk.initializers.Constant(0.0))
        updated_left_act, norm_act = consume_pair_seam_ln(left_act, pending, in_scale, in_offset, eps)

        if c.fuse_projection_weights:
            w_p, b_p = _linear_params("projection", c_in, 2 * c_mid, norm_act.dtype, "linear", 0.0)
            w_g, b_g = _linear_params("gate", c_in, 2 * c_mid, norm_act.dtype, _final_init(gc), 1.0)
            w_pg4 = jnp.concatenate([w_p, w_g], axis=1)
            b_pg4 = jnp.concatenate([b_p, b_g], axis=0)
        else:
            w_lp, b_lp = _linear_params("left_projection", c_in, c_mid, norm_act.dtype, "linear", 0.0)
            w_rp, b_rp = _linear_params("right_projection", c_in, c_mid, norm_act.dtype, "linear", 0.0)
            w_lg, b_lg = _linear_params("left_gate", c_in, c_mid, norm_act.dtype, _final_init(gc), 1.0)
            w_rg, b_rg = _linear_params("right_gate", c_in, c_mid, norm_act.dtype, _final_init(gc), 1.0)
            w_pg4 = jnp.concatenate([w_lp, w_rp, w_lg, w_rg], axis=1)
            b_pg4 = jnp.concatenate([b_lp, b_rp, b_lg, b_rg], axis=0)

        left_2d = norm_act.reshape((n * n, c_in))
        if not use_v2:
            pg4_2d = jnp.matmul(left_2d, w_pg4)

        if use_v2 or use_pg4_ln:
            with hk.experimental.name_scope(center_name):
                ln_scale = hk.get_parameter("scale", (c_mid,), jnp.float32, init=hk.initializers.Constant(1.0))
                ln_offset = hk.get_parameter("offset", (c_mid,), jnp.float32, init=hk.initializers.Constant(0.0))

        if use_v2:
            op_v2 = _accel_metal._metal_tri_mul_v2_in_batched if incoming else _accel_metal._metal_tri_mul_v2_out_batched
            act = op_v2(norm_act, left_mask.astype(jnp.bfloat16), w_pg4, b_pg4, ln_scale, ln_offset)
            policy.record_kernel_dispatch("tri_mul_v2")
        elif use_pg4_ln:
            pg4 = pg4_2d.reshape((n, n, 4 * c_mid))
            op_key = "tri_mul_pg4_ln_in" if incoming else "tri_mul_pg4_ln_out"
            if _accel_metal.native_batched_ffi_available(op_key):
                op_ln = _accel_metal._metal_tri_mul_pg4_ln_in_batched if incoming else _accel_metal._metal_tri_mul_pg4_ln_out_batched
            else:
                op_ln = _accel_metal._metal_tri_mul_pg4_ln_in if incoming else _accel_metal._metal_tri_mul_pg4_ln_out
            act = op_ln(pg4, b_pg4, left_mask.astype(jnp.bfloat16), ln_scale, ln_offset, eps)
            policy.record_kernel_dispatch("tri_mul_pg4_ln")
        elif use_r2:
            pg4 = pg4_2d.reshape((n, n, 4 * c_mid))
            op_key = "tri_mul_pg4_in" if incoming else "tri_mul_pg4_out"
            if _accel_metal.native_batched_ffi_available(op_key):
                op4 = _accel_metal._metal_tri_mul_pg4_in_batched if incoming else _accel_metal._metal_tri_mul_pg4_out_batched
            else:
                op4 = _accel_metal._metal_tri_mul_pg4_in if incoming else _accel_metal._metal_tri_mul_pg4_out
            act = op4(pg4, b_pg4, left_mask.astype(jnp.float32))
            policy.record_kernel_dispatch("tri_mul_pg4")
        else:
            pg4 = (pg4_2d + b_pg4).reshape((n, n, 4 * c_mid))
            proj, gate = jnp.split(pg4, 2, axis=-1)
            op = _accel_metal._metal_tri_mul_in if incoming else _accel_metal._metal_tri_mul_out
            act = op(proj, gate, left_mask.astype(jnp.float32))
            policy.record_kernel_dispatch("tri_mul_v1")

        if not (use_v2 or use_pg4_ln):
            if c.fuse_projection_weights:
                act = _layer_norm(axis=-1, name="center_norm")(act)
            else:
                act = _layer_norm(axis=[-1], name="center_layer_norm")(act)

        w_out, b_out = _linear_params("output_projection", c_mid, c_in, act.dtype, _final_init(gc), 0.0)
        w_go, b_go = _linear_params("gating_linear", c_in, c_in, norm_act.dtype, _final_init(gc), 1.0)
    out_pre = jnp.matmul(act.reshape((n * n, c_mid)), w_out).reshape((n, n, c_in))
    gate_pre = jnp.matmul(left_2d, w_go).reshape((n, n, c_in))
    next_pending = make_gate_drop_seam(
        out_pre,
        b_out,
        gate_pre,
        b_go,
        True,
        True,
        safe_key,
        getattr(c, "dropout_rate", 0.0),
        use_dropout,
        skip_drop=skip_drop,
        orientation=str(c.orientation),
        shared_dropout=bool(c.shared_dropout),
    )
    return updated_left_act, next_pending


def _flash_attn_pre_bias_eligibility(attn_module, q_data, m_data, bias, nonbatched_bias, *, role: str = "tri_attn"):
    """Pure eligibility + selftest check with zero Haiku name-scope side effects."""
    _ensure_jax()
    if not _apple.is_metal_backend():
        return None
    if attn_module.global_config.get("attention_backend") == "stock":
        policy.record_kernel_fallback("attention_backend_stock")
        return None
    from . import _accel_metal

    key_dim = attn_module.config.get("key_dim", int(q_data.shape[-1]))
    value_dim = attn_module.config.get("value_dim", int(m_data.shape[-1]))
    num_head = attn_module.config.num_head
    if key_dim % num_head != 0 or value_dim % num_head != 0:
        return None
    kd = key_dim // num_head
    vd = value_dim // num_head
    if not (
        nonbatched_bias is not None
        and q_data.dtype == jnp.bfloat16
        and m_data.dtype == jnp.bfloat16
        and kd == vd
        and q_data.ndim == 3
        and m_data.ndim == 3
        and int(q_data.shape[0]) > 0
        and q_data.shape[0] == m_data.shape[0]
        and q_data.shape[1] == m_data.shape[1]
        and int(q_data.shape[1]) >= 16
        and bias.ndim == 4
        and bias.shape[1] == 1
        and bias.shape[2] == 1
        and bias.shape[3] == m_data.shape[1]
        and (bias.shape[0] == q_data.shape[0] or bias.shape[0] == 1)
        and nonbatched_bias.ndim == 3
        and nonbatched_bias.shape == (num_head, q_data.shape[1], m_data.shape[1])
    ):
        return None

    bsz, nlen, c_in = int(q_data.shape[0]), int(q_data.shape[1]), int(q_data.shape[2])
    decision = policy.select_flash_attention_policy(
        caps=_accel_metal.metal_plugin_capabilities(),
        batch_size=bsz,
        seq_len=nlen,
        num_head=num_head,
        head_dim=kd,
        gating=bool(attn_module.config.gating),
        self_attn=(q_data is m_data),
        role=role,
    )
    if not decision.enabled or decision.family is None:
        policy.record_kernel_fallback(decision.reason)
        return None

    use_qkvg = decision.use_qkvg
    if not _accel_metal._verify_flash_attn(decision.family, kd, use_qkvg):
        if use_qkvg and _accel_metal._verify_flash_attn(decision.family, kd, False):
            policy.record_kernel_fallback(f"{decision.family}_qkvg_selftest_failed_using_base_d{kd}")
            use_qkvg = False
        else:
            policy.record_kernel_fallback(f"{decision.family}_selftest_failed_d{kd}")
            return None
    return bsz, nlen, c_in, num_head, kd, vd, decision, use_qkvg


def _metal_attention_pre_bias(attn_module, q_data, m_data, bias, nonbatched_bias, *, role: str = "tri_attn"):
    """Run Metal Flash Triangle Attention and stop right before `+ o_bias` so the next seam fuses it."""
    _ensure_jax()
    elig = _flash_attn_pre_bias_eligibility(attn_module, q_data, m_data, bias, nonbatched_bias, role=role)
    if elig is None:
        return None
    from . import _accel_metal

    bsz, nlen, c_in, num_head, kd, vd, decision, use_qkvg = elig

    import haiku as hk
    glorot_uniform = _accel_metal._glorot_uniform

    q_weights = hk.get_parameter("query_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    k_weights = hk.get_parameter(
        "key_w", shape=(int(m_data.shape[-1]), num_head, kd), dtype=q_data.dtype, init=glorot_uniform()
    )
    v_weights = hk.get_parameter(
        "value_w", shape=(int(m_data.shape[-1]), num_head, vd), dtype=q_data.dtype, init=glorot_uniform()
    )
    init = hk.initializers.Constant(0.0) if attn_module.global_config.zero_init else glorot_uniform()
    q_scale = jnp.asarray(kd ** (-0.5), dtype=q_data.dtype)
    has_valid = jnp.any(bias > -1e4, axis=-1, keepdims=True)
    fallback_col0 = jnp.full((1, 1, 1, nlen), -1e9, dtype=bias.dtype).at[..., 0].set(0.0)
    safe_bias = jnp.where(has_valid, bias, fallback_col0)
    row_valid_out = has_valid.reshape((-1, 1, 1, 1))

    if use_qkvg and attn_module.config.gating and (q_data is m_data):
        gating_weights = hk.get_parameter(
            "gating_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
        )
        gating_bias = hk.get_parameter(
            "gating_b", shape=(num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
        )
        kv_mode = _accel_metal.flash_kv_only_mode()
        if _accel_metal.flash_kv_only_enabled(
            caps=_accel_metal.metal_plugin_capabilities(),
            seq_len=nlen,
            c_in=c_in,
            num_head=num_head,
            head_dim=kd,
            gating=True,
            self_attn=True,
            dtype_is_bf16=(q_data.dtype == jnp.bfloat16),
            family=decision.family,
            mode=kv_mode,
        ):
            kv_op = _accel_metal._get_cached_flash_tri_attn_kv_only_op(
                num_head, kd, bwd_mode="qkv_fg" if kv_mode == "1" else "qkvg"
            )
            weighted_avg = kv_op(
                q_data, q_weights * q_scale, k_weights, v_weights, gating_weights,
                gating_bias, safe_bias, nonbatched_bias,
            )
            route = f"{decision.family}_kv_only_d{kd}"
        else:
            w_qkvg = jnp.concatenate([q_weights * q_scale, k_weights, v_weights, gating_weights], axis=1).reshape(
                (c_in, 4 * num_head * kd)
            )
            qkvg = jnp.matmul(q_data.reshape((bsz * nlen, c_in)), w_qkvg).reshape((bsz, nlen, 4, num_head, kd))
            qkvg_op = (
                _accel_metal._metal_flash_tri_attn_qkvg_batched
                if _accel_metal.native_batched_ffi_available("flash_tri_attn_qkvg")
                else _accel_metal._metal_flash_tri_attn_qkvg
            )
            weighted_avg = qkvg_op(qkvg, gating_bias, safe_bias, nonbatched_bias)
            route = f"{decision.family}_qkvg_d{kd}"
        weighted_avg = jnp.where(row_valid_out, weighted_avg, jnp.zeros((), dtype=weighted_avg.dtype))
    else:
        q = jnp.einsum("bqa,ahc->bqhc", q_data, q_weights * q_scale)
        k = jnp.einsum("bka,ahc->bkhc", m_data, k_weights)
        v = jnp.einsum("bka,ahc->bkhc", m_data, v_weights)
        flash_op = (
            _accel_metal._metal_flash_tri_attn_batched
            if _accel_metal.native_batched_ffi_available("flash_tri_attn")
            else _accel_metal._metal_flash_tri_attn
        )
        weighted_avg = flash_op(q, k, v, safe_bias, nonbatched_bias)
        weighted_avg = jnp.where(row_valid_out, weighted_avg, jnp.zeros((), dtype=weighted_avg.dtype))
        if attn_module.config.gating:
            gating_weights = hk.get_parameter(
                "gating_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
            )
            gating_bias = hk.get_parameter(
                "gating_b", shape=(num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
            )
            gate_values = jax.nn.sigmoid(jnp.einsum("bqc,chv->bqhv", q_data, gating_weights) + gating_bias)
            weighted_avg = weighted_avg * gate_values
        route = f"{decision.family}_base_d{kd}"

    policy.record_kernel_dispatch(route, role=role)
    o_weights = hk.get_parameter(
        "output_w", shape=(num_head, vd, attn_module.output_dim), dtype=q_data.dtype, init=init
    )
    o_bias = hk.get_parameter(
        "output_b", shape=(attn_module.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    out_pre = jnp.matmul(
        weighted_avg.reshape((bsz * nlen, num_head * vd)),
        o_weights.reshape((num_head * vd, attn_module.output_dim)),
    ).reshape((bsz, nlen, attn_module.output_dim))
    return out_pre, o_bias


def metal_tri_attn_seam(
    ta_module,
    pair_act: jnp.ndarray,
    pair_mask: jnp.ndarray,
    pending,
    safe_key,
    use_dropout,
    *,
    skip_drop: bool,
    kv_perm=None,
):
    """Run TriangleAttention consuming `pending` via fused seam LN and fusing `o_bias` into the next seam."""
    import haiku as hk
    mapping = _resolve_af2_model_module(ta_module, "mapping")
    modules = _resolve_af2_model_module(ta_module, "modules")

    _ensure_jax()
    c = ta_module.config
    gc = ta_module.global_config
    c_in = int(pair_act.shape[-1])
    attn_spec = SimpleNamespace(config=c, global_config=gc, output_dim=c_in, role="tri_attn")
    pre_bias = None
    with hk.experimental.name_scope(ta_module.name):
        with hk.experimental.name_scope("query_norm"):
            ln_scale = hk.get_parameter("scale", (c_in,), jnp.float32, init=hk.initializers.Constant(1.0))
            ln_offset = hk.get_parameter("offset", (c_in,), jnp.float32, init=hk.initializers.Constant(0.0))
        # Consume pending seam in canonical [N, N, C] layout so dropout bcast_mode matches AF2 identically.
        updated_pair_act, normed_pair_act = consume_pair_seam_ln(
            pair_act, pending, ln_scale, ln_offset, jnp.asarray([1e-5], dtype=jnp.float32)
        )

        work_act = normed_pair_act
        work_mask = pair_mask
        if c.orientation == "per_column":
            work_act = jnp.swapaxes(work_act, -2, -3)
            work_mask = jnp.swapaxes(work_mask, -1, -2)

        bias = (1e9 * (work_mask - 1.0))[:, None, None, :]
        init_factor = 1.0 / jnp.sqrt(c_in)
        weights = hk.get_parameter(
            "feat_2d_weights",
            shape=(c_in, c.num_head),
            dtype=work_act.dtype,
            init=hk.initializers.RandomNormal(stddev=init_factor),
        )
        nonbatched_bias = jnp.einsum("qkc,ch->hqk", work_act, weights)

        if gc.subbatch_size is None:
            # Check eligibility before entering Haiku name_scope("attention") so a declined
            # Flash call cannot consume the module name and cause Attention to become attention_1.
            elig = _flash_attn_pre_bias_eligibility(
                attn_spec, work_act, work_act, bias, nonbatched_bias, role="tri_attn"
            )
            if elig is not None:
                with hk.experimental.name_scope("attention"):
                    pre_bias = _metal_attention_pre_bias(
                        attn_spec, work_act, work_act, bias, nonbatched_bias, role="tri_attn"
                    )

        if pre_bias is not None:
            out_pre, o_bias = pre_bias
            if c.orientation == "per_column":
                out_pre = jnp.swapaxes(out_pre, -2, -3)
            next_pending = make_drop_seam(
                out_pre,
                o_bias,
                True,
                safe_key,
                getattr(c, "dropout_rate", 0.0),
                use_dropout,
                skip_drop=skip_drop,
                orientation=str(c.orientation),
                shared_dropout=bool(c.shared_dropout),
            )
            return updated_pair_act, next_pending

        attn_mod = modules.Attention(c, gc, c_in, role="tri_attn")
        nonbatched_args = [nonbatched_bias] if kv_perm is None else [nonbatched_bias, kv_perm]
        out = mapping.inference_subbatch(
            attn_mod,
            gc.subbatch_size,
            batched_args=[work_act, work_act, bias],
            nonbatched_args=nonbatched_args,
            low_memory=gc.subbatch_size is not None,
        )
    if c.orientation == "per_column":
        out = jnp.swapaxes(out, -2, -3)
    next_pending = make_drop_seam(
        out,
        None,
        False,
        safe_key,
        getattr(c, "dropout_rate", 0.0),
        use_dropout,
        skip_drop=skip_drop,
        orientation=str(c.orientation),
        shared_dropout=bool(c.shared_dropout),
    )
    return updated_pair_act, next_pending


def metal_pair_transition_seam(
    pt_module,
    pair_act: jnp.ndarray,
    pair_mask: jnp.ndarray,
    pending,
) -> jnp.ndarray:
    """Consume `pending` via fused seam LN -> pre-norm `metal_pair_transition_addres`."""
    del pair_mask
    import haiku as hk
    from . import _accel_metal
    _linear_params = _accel_metal._linear_params
    _final_init = _accel_metal._final_init

    _ensure_jax()
    c_in = int(pair_act.shape[-1])
    c_hidden = int(c_in * pt_module.config.num_intermediate_factor)
    num_rows = math.prod(int(d) for d in pair_act.shape[:-1])
    caps = _accel_metal.metal_plugin_capabilities()

    with hk.experimental.name_scope(pt_module.name):
        with hk.experimental.name_scope("input_layer_norm"):
            ln_scale = hk.get_parameter("scale", (c_in,), jnp.float32, init=hk.initializers.Constant(1.0))
            ln_offset = hk.get_parameter("offset", (c_in,), jnp.float32, init=hk.initializers.Constant(0.0))
        updated_pair_act, normed_pair_act = consume_pair_seam_ln(
            pair_act, pending, ln_scale, ln_offset, jnp.asarray([1e-5], dtype=jnp.float32)
        )

        pt_decision = policy.select_pair_transition_policy(
            caps=caps,
            c_in=c_in,
            c_hidden=c_hidden,
            num_rows=num_rows,
            dtype_is_bf16=(normed_pair_act.dtype == jnp.bfloat16),
            subbatch_size=pt_module.global_config.subbatch_size,
        )
        if pt_decision.enabled:
            w1, b1 = _linear_params("transition1", c_in, c_hidden, normed_pair_act.dtype, "relu", 0.0)
            w2, b2 = _linear_params(
                "transition2", c_hidden, c_in, normed_pair_act.dtype, _final_init(pt_module.global_config), 0.0
            )
            if pair_trans_addres_enabled(caps=caps):
                policy.record_kernel_dispatch("pair_transition_addres_nax")
                _ensure_lazy_ops()
                return metal_pair_transition_addres(normed_pair_act, w1, b1, w2, b2, updated_pair_act)
            pt_op = (
                _accel_metal._metal_pair_transition_batched
                if _accel_metal.native_batched_ffi_available("pair_transition")
                else _accel_metal._metal_pair_transition_seq
            )
            policy.record_kernel_dispatch("pair_transition_nax")
            return updated_pair_act + pt_op(normed_pair_act, w1, b1, w2, b2)

        policy.record_kernel_fallback(pt_decision.reason)
        mapping = _resolve_af2_model_module(pt_module, "mapping")
        transition_module = hk.Sequential([
            hk.Linear(c_hidden, w_init=_accel_metal._get_initializer_scale("relu", (c_in,)), name="transition1"),
            jax.nn.relu,
            hk.Linear(c_in, w_init=_accel_metal._get_initializer_scale(_final_init(pt_module.global_config), (c_hidden,)), name="transition2"),
        ])
        sb = pt_module.global_config.subbatch_size
        delta = mapping.inference_subbatch(
            transition_module,
            sb,
            batched_args=[normed_pair_act],
            nonbatched_args=[],
            low_memory=sb is not None,
        )
        return updated_pair_act + delta


_LAZY_OP_NAMES = (
    "_fused_drop_res_add_ln_op",
    "_fused_gate_drop_res_add_ln_op",
    "metal_pair_transition_addres",
)


def _ensure_lazy_ops() -> None:
    global _LAZY_OPS_READY
    global _fused_drop_res_add_ln_op, _fused_gate_drop_res_add_ln_op, metal_pair_transition_addres
    if _LAZY_OPS_READY:
        return
    _ensure_jax()
    _fused_drop_res_add_ln_op = make_fused_drop_res_add_ln_op()
    _fused_gate_drop_res_add_ln_op = make_fused_gate_drop_res_add_ln_op()
    metal_pair_transition_addres = make_pair_transition_addres_op()
    _LAZY_OPS_READY = True


def __getattr__(name: str):
    if name in _LAZY_OP_NAMES:
        _ensure_lazy_ops()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
