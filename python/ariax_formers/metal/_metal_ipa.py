# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave M3-3 exact IEEE-FP32 native Metal Flash-IPA wrapper.

Provides `custom_vjp` + `custom_vmap` bindings for:
  - `metaljax_flash_ipa_fwd` / `metaljax_flash_ipa_bwd` (`caps & 0x10000`)

Strict precision invariant:
  - All scalar, point, logit, softmax, and value math runs in strict IEEE-FP32
    (`MathMode::Safe`, `MLX_ENABLE_TF32=0`, no fast-math approximations).
  - Only `pair_act` may arrive as `bfloat16` (promoted immediately to IEEE-FP32
    in registers before accumulation; `out_pair` is always `float32`, and
    `d_pair_act` matches `pair_act.dtype`).

Default-ON when the active Metal plugin advertises `kCapFbc10FlashIpa`
(`caps & 0x10000`); opt-out via `TC2_METAL_FLASH_IPA=0`.
"""
from __future__ import annotations

from functools import partial
import math
import os
from typing import Any

import numpy as np

from . import _apple
from . import _metal_dispatch_policy as policy

jax: Any = None
jnp: Any = None
_JAX_READY = False
_LAZY_OPS: dict[str, Any] = {}


def _ensure_jax() -> None:
    global jax, jnp, _JAX_READY
    if _JAX_READY:
        return
    import jax as _jax
    import jax.numpy as _jnp

    jax = _jax
    jnp = _jnp
    _JAX_READY = True

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})


def _env_disabled(name: str, default: str = "1") -> bool:
    return policy.is_metal_disabled() or policy.get_metal_env(name, default=default).strip().lower() in _FALSE_VALUES


def _f32_bits(val: float) -> int:
    return int(np.float32(val).view(np.uint32))


def flash_ipa_enabled(*, caps: int | None = None) -> bool:
    """Return True when native Metal Flash-IPA should be used."""
    if not _apple.is_metal_backend() or _env_disabled("BC2_FAST_KERNELS"):
        return False
    mode = policy.parse_mode_env(policy.ENV_FLASH_IPA, default="auto")
    if mode == "0":
        return False
    if caps is None:
        from . import _accel_metal

        eff = int(_accel_metal.metal_plugin_capabilities())
    else:
        eff = int(caps)
    return policy.caps_has_flash_ipa(eff)


def flash_ipa_fused_ln_enabled(*, caps: int | None = None) -> bool:
    """Return True when raw-BF16 fused IEEE-FP32 pair_layer_norm Flash-IPA should be used."""
    if not _apple.is_metal_backend() or _env_disabled("BC2_FAST_KERNELS"):
        return False
    if policy.parse_mode_env(policy.ENV_FLASH_IPA, default="auto") == "0":
        return False
    if policy.parse_mode_env(policy.ENV_FLASH_IPA_FUSED_LN, default="auto") == "0":
        return False
    if caps is None:
        from . import _accel_metal

        eff = int(_accel_metal.metal_plugin_capabilities())
    else:
        eff = int(caps)
    return policy.caps_has_flash_ipa_fused_ln(eff)


def ipa_pair_ln_bias_enabled(*, caps: int | None = None) -> bool:
    """Return True when fused IEEE-FP32 pair_layer_norm + bias projection should be used."""
    if not _apple.is_metal_backend() or _env_disabled("BC2_FAST_KERNELS"):
        return False
    if policy.parse_mode_env(policy.ENV_FLASH_IPA, default="auto") == "0":
        return False
    if policy.parse_mode_env(policy.ENV_FLASH_IPA_FUSED_LN, default="auto") == "0":
        return False
    if policy.parse_mode_env(policy.ENV_IPA_PAIR_LN_BIAS, default="auto") == "0":
        return False
    if caps is None:
        from . import _accel_metal

        eff = int(_accel_metal.metal_plugin_capabilities())
    else:
        eff = int(caps)
    return policy.caps_has_ipa_pair_ln_bias(eff)


def _dtype_name(arr: Any) -> str:
    dt = getattr(arr, "dtype", None)
    if dt is None:
        return ""
    name = getattr(dt, "name", None)
    return str(name if name is not None else dt).strip().lower()


def _is_fp32_dtype(arr: Any) -> bool:
    return _dtype_name(arr) == "float32"


def _is_bf16_dtype(arr: Any) -> bool:
    return "bfloat16" in _dtype_name(arr)


def _is_finite_real_scalar(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    if isinstance(val, np.generic) and not isinstance(val, np.bool_):
        try:
            return math.isfinite(float(val))
        except (TypeError, ValueError):
            return False
    return False


def validate_preprojected_flash_ipa_inputs(
    q_scalar: Any,
    k_scalar: Any,
    v_scalar: Any,
    q_point: Any,
    k_point: Any,
    v_point: Any,
    pair_act: Any,
    pair_bias: Any,
    mask_2d: Any,
    point_weights: Any,
    *,
    w_c: Any,
    w_l: Any,
    fused_ln: bool = False,
    pair_ln_mean: Any = None,
    pair_ln_rstd: Any = None,
    pair_ln_scale: Any = None,
    pair_ln_offset: Any = None,
) -> tuple[bool, str]:
    """Validate IEEE-FP32 shapes/dtypes for preprojected Metal Flash-IPA F+B (zero JAX import)."""
    if not (_is_finite_real_scalar(w_c) and _is_finite_real_scalar(w_l)):
        return False, "invalid_scalar_weights"
    tensors = (
        ("q_scalar", q_scalar),
        ("k_scalar", k_scalar),
        ("v_scalar", v_scalar),
        ("q_point", q_point),
        ("k_point", k_point),
        ("v_point", v_point),
        ("pair_act", pair_act),
        ("pair_bias", pair_bias),
        ("mask_2d", mask_2d),
        ("point_weights", point_weights),
    )
    for name, arr in tensors:
        if arr is None or not hasattr(arr, "shape") or not hasattr(arr, "dtype"):
            return False, f"missing_{name}"
    for name in ("q_scalar", "k_scalar", "v_scalar", "q_point", "k_point", "v_point", "pair_bias", "mask_2d", "point_weights"):
        arr = dict(tensors)[name]
        if not _is_fp32_dtype(arr):
            return False, f"{name}_not_fp32:{_dtype_name(arr)}"
    if fused_ln:
        if not _is_bf16_dtype(pair_act):
            return False, f"pair_act_not_bf16_for_fused_ln:{_dtype_name(pair_act)}"
    else:
        if not (_is_fp32_dtype(pair_act) or _is_bf16_dtype(pair_act)):
            return False, f"pair_act_unsupported_dtype:{_dtype_name(pair_act)}"

    qs_shape = tuple(int(d) for d in q_scalar.shape)
    ks_shape = tuple(int(d) for d in k_scalar.shape)
    vs_shape = tuple(int(d) for d in v_scalar.shape)
    qp_shape = tuple(int(d) for d in q_point.shape)
    kp_shape = tuple(int(d) for d in k_point.shape)
    vp_shape = tuple(int(d) for d in v_point.shape)
    z_shape = tuple(int(d) for d in pair_act.shape)
    b_shape = tuple(int(d) for d in pair_bias.shape)
    m_shape = tuple(int(d) for d in mask_2d.shape)
    pw_shape = tuple(int(d) for d in point_weights.shape)

    if len(qs_shape) < 3:
        return False, f"q_scalar_rank={len(qs_shape)}"
    prefix = qs_shape[:-3]
    seq_len, num_heads, c_scalar = qs_shape[-3:]
    if seq_len < 1 or num_heads < 1 or c_scalar < 1:
        return False, f"q_scalar_dims={qs_shape[-3:]}"
    if ks_shape != qs_shape:
        return False, f"k_scalar_shape_mismatch={ks_shape}!={qs_shape}"
    if len(vs_shape) != len(qs_shape) or vs_shape[:-1] != qs_shape[:-1] or vs_shape[-1] < 1:
        return False, f"v_scalar_shape_mismatch={vs_shape}"
    if len(qp_shape) != len(qs_shape) + 1 or qp_shape[:-2] != prefix + (seq_len, num_heads) or qp_shape[-1] != 3 or qp_shape[-2] < 1:
        return False, f"q_point_shape_mismatch={qp_shape}"
    if kp_shape != qp_shape:
        return False, f"k_point_shape_mismatch={kp_shape}!={qp_shape}"
    if len(vp_shape) != len(qs_shape) + 1 or vp_shape[:-2] != prefix + (seq_len, num_heads) or vp_shape[-1] != 3 or vp_shape[-2] < 1:
        return False, f"v_point_shape_mismatch={vp_shape}"
    if len(z_shape) != len(qs_shape) or z_shape[:-1] != prefix + (seq_len, seq_len) or z_shape[-1] < 1:
        return False, f"pair_act_shape_mismatch={z_shape}"
    if b_shape != prefix + (seq_len, seq_len, num_heads):
        return False, f"pair_bias_shape_mismatch={b_shape}"
    if m_shape != prefix + (seq_len, seq_len):
        return False, f"mask_2d_shape_mismatch={m_shape}"
    if len(pw_shape) < 1 or pw_shape[-1] != num_heads or (len(pw_shape) > 1 and pw_shape[:-1] != prefix):
        return False, f"point_weights_shape_mismatch={pw_shape}"

    if fused_ln:
        c_pair = z_shape[-1]
        for lname, larr in (
            ("pair_ln_mean", pair_ln_mean),
            ("pair_ln_rstd", pair_ln_rstd),
            ("pair_ln_scale", pair_ln_scale),
            ("pair_ln_offset", pair_ln_offset),
        ):
            if larr is None or not hasattr(larr, "shape") or not hasattr(larr, "dtype"):
                return False, f"missing_{lname}"
            if not _is_fp32_dtype(larr):
                return False, f"{lname}_not_fp32:{_dtype_name(larr)}"
        mean_shape = tuple(int(d) for d in pair_ln_mean.shape)
        rstd_shape = tuple(int(d) for d in pair_ln_rstd.shape)
        sc_shape = tuple(int(d) for d in pair_ln_scale.shape)
        off_shape = tuple(int(d) for d in pair_ln_offset.shape)
        exp_stat = prefix + (seq_len, seq_len)
        if mean_shape not in (exp_stat, exp_stat + (1,)) or rstd_shape not in (exp_stat, exp_stat + (1,)):
            return False, f"pair_ln_stat_shape_mismatch={mean_shape}/{rstd_shape}"
        if sc_shape not in ((c_pair,), prefix + (c_pair,)) or off_shape != sc_shape:
            return False, f"pair_ln_param_shape_mismatch={sc_shape}/{off_shape}"
    return True, "ok"


def compute_pair_ln_stats(
    raw_pair_bf16: jnp.ndarray,
    eps: float = 1e-5,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact IEEE-FP32 LayerNorm (mean, rstd) matching Haiku LayerNorm(use_fast_variance=False)."""
    _ensure_jax()
    x = raw_pair_bf16.astype(jnp.float32)
    mean = jnp.mean(x, axis=-1)
    var = jnp.var(x, axis=-1)
    rstd = jax.lax.rsqrt(var + np.float32(eps))
    return mean, rstd


def remat_pair_ln_linear(
    raw_pair_bf16: jnp.ndarray,
    scale: jnp.ndarray,
    offset: jnp.ndarray,
    weights: jnp.ndarray,
    bias: jnp.ndarray,
    eps: float = 1e-5,
) -> jnp.ndarray:
    """Checkpointed exact IEEE-FP32 LayerNorm + Linear for hoisted attention_2d_bias.

    Avoids pinning the materialized FP32 [N, N, C_z] post-LN tensor across all 8 IPA layers.
    """
    _ensure_jax()
    def _fn(rp, sc, off, w, b):
        xf = rp.astype(jnp.float32)
        mu = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.mean(jnp.square(xf - mu), axis=-1, keepdims=True)
        inv = sc * jax.lax.rsqrt(var + np.float32(eps))
        y = inv * (xf - mu) + off
        return jnp.einsum("...c,ch->...h", y, w) + b

    return jax.checkpoint(_fn)(
        raw_pair_bf16,
        scale.astype(jnp.float32),
        offset.astype(jnp.float32),
        weights.astype(jnp.float32),
        bias.astype(jnp.float32),
    )


def _expand_batch(arr: jnp.ndarray, batched: bool, axis_size: int) -> jnp.ndarray:
    _ensure_jax()
    if batched:
        return arr
    return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)


def _maybe_flatten_pair_batch(arr: jnp.ndarray, target_rank: int) -> jnp.ndarray:
    _ensure_jax()
    if arr.ndim == target_rank + 1:
        return arr.reshape((arr.shape[0] * arr.shape[1],) + arr.shape[2:])
    return arr


def _maybe_unflatten_pair_batch(
    arr: jnp.ndarray, lead_shape: tuple[int, int]
) -> jnp.ndarray:
    _ensure_jax()
    return arr.reshape(lead_shape + arr.shape[1:])


def _flatten_to_pair_batch(
    arr: jnp.ndarray,
    is_batched: bool,
    unbatched_rank: int,
    lead: tuple[int, int],
) -> tuple[jnp.ndarray, bool]:
    """Broadcast & flatten `arr` to `[T*B, *tail]` from original rank and `is_batched`.

    Returns `(flat_arr, inner_shared)` where `inner_shared=True` means the input
    lacked an inner `B` batch axis (so backward must sum over axis 1 after unflattening).
    """
    _ensure_jax()
    t_dim, b_dim = lead
    tail = arr.shape[arr.ndim - unbatched_rank:]
    if is_batched:
        if arr.ndim == unbatched_rank + 1:
            return (
                jnp.broadcast_to(
                    jnp.expand_dims(arr, 1), (t_dim, b_dim) + tail
                ).reshape((t_dim * b_dim,) + tail),
                True,
            )
        if arr.ndim == unbatched_rank + 2:
            return arr.reshape((t_dim * b_dim,) + tail), False
    else:
        if arr.ndim == unbatched_rank:
            return (
                jnp.broadcast_to(
                    arr.reshape((1, 1) + tail), (t_dim, b_dim) + tail
                ).reshape((t_dim * b_dim,) + tail),
                True,
            )
        if arr.ndim == unbatched_rank + 1:
            return (
                jnp.broadcast_to(
                    jnp.expand_dims(arr, 0), (t_dim, b_dim) + tail
                ).reshape((t_dim * b_dim,) + tail),
                False,
            )
    raise ValueError(
        f"Unexpected rank {arr.ndim} (shape {arr.shape}) for "
        f"is_batched={is_batched}, unbatched_rank={unbatched_rank}"
    )


def _flatten_pw_for_pair_batch(
    pw: jnp.ndarray, pw_b: bool, lead: tuple[int, int], *, force_batched: bool
) -> jnp.ndarray:
    """Broadcast & flatten `point_weights` for nested [T, B, ...] vmap calls."""
    _ensure_jax()
    t_dim, b_dim = lead
    h_dim = int(pw.shape[-1])
    if pw.ndim == 1:
        if pw_b:
            # [T, H] shouldn't arrive as ndim==1, defensive fallback.
            return jnp.broadcast_to(pw[None, None, :], (t_dim, b_dim, h_dim)).reshape(
                (t_dim * b_dim, h_dim)
            )
        if force_batched:
            return jnp.broadcast_to(pw[None, None, :], (t_dim, b_dim, h_dim)).reshape(
                (t_dim * b_dim, h_dim)
            )
        return pw
    if pw.ndim == 2:
        if pw_b:
            # Outer batched, inner shared: [T, H] -> [T, B, H] -> [T*B, H].
            return jnp.broadcast_to(pw[:, None, :], (t_dim, b_dim, h_dim)).reshape(
                (t_dim * b_dim, h_dim)
            )
        # Outer shared, inner batched: [B, H] -> [T, B, H] -> [T*B, H].
        return jnp.broadcast_to(pw[None, :, :], (t_dim, b_dim, h_dim)).reshape(
            (t_dim * b_dim, h_dim)
        )
    if pw.ndim == 3:
        # Both batched: [T, B, H] -> [T*B, H].
        return pw.reshape((t_dim * b_dim, h_dim))
    raise ValueError(f"Unsupported point_weights rank {pw.ndim} for nested vmap")


def _ffi_flash_ipa_fwd(
    q_scalar: jnp.ndarray,
    k_scalar: jnp.ndarray,
    v_scalar: jnp.ndarray,
    q_point: jnp.ndarray,
    k_point: jnp.ndarray,
    v_point: jnp.ndarray,
    pair_act: jnp.ndarray,
    pair_bias: jnp.ndarray,
    mask_2d: jnp.ndarray,
    point_weights: jnp.ndarray,
    *,
    w_c: float,
    w_l: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    _ensure_jax()
    num_heads = int(q_scalar.shape[-2])
    c_scalar = int(q_scalar.shape[-1])
    num_qk_points = int(q_point.shape[-2])
    num_v_points = int(v_point.shape[-2])
    prefix = q_scalar.shape[:-3]
    seq_len = int(q_scalar.shape[-3])
    c_scalar_v = int(v_scalar.shape[-1])
    c_pair = int(pair_act.shape[-1])

    out_specs = (
        jax.ShapeDtypeStruct(prefix + (seq_len, num_heads, c_scalar_v), jnp.float32),
        jax.ShapeDtypeStruct(prefix + (seq_len, num_heads, num_v_points, 3), jnp.float32),
        jax.ShapeDtypeStruct(prefix + (seq_len, num_heads, c_pair), jnp.float32),
        jax.ShapeDtypeStruct(prefix + (seq_len, num_heads), jnp.float32),
    )
    policy.record_kernel_dispatch("flash_ipa_fwd", role="ipa")
    return jax.ffi.ffi_call(
        "metaljax_flash_ipa_fwd",
        out_specs,
        vmap_method="sequential",
    )(
        q_scalar,
        k_scalar,
        v_scalar,
        q_point,
        k_point,
        v_point,
        pair_act,
        pair_bias,
        mask_2d,
        point_weights,
        num_heads=num_heads,
        c_scalar=c_scalar,
        num_qk_points=num_qk_points,
        num_v_points=num_v_points,
        w_c_bits=_f32_bits(w_c),
        w_l_bits=_f32_bits(w_l),
    )


def _ffi_flash_ipa_bwd(
    d_out_scalar: jnp.ndarray,
    d_out_point: jnp.ndarray,
    d_out_pair: jnp.ndarray,
    q_scalar: jnp.ndarray,
    k_scalar: jnp.ndarray,
    v_scalar: jnp.ndarray,
    q_point: jnp.ndarray,
    k_point: jnp.ndarray,
    v_point: jnp.ndarray,
    pair_act: jnp.ndarray,
    pair_bias: jnp.ndarray,
    mask_2d: jnp.ndarray,
    point_weights: jnp.ndarray,
    lse: jnp.ndarray,
    *,
    w_c: float,
    w_l: float,
) -> tuple[jnp.ndarray, ...]:
    _ensure_jax()
    num_heads = int(q_scalar.shape[-2])
    c_scalar = int(q_scalar.shape[-1])
    num_qk_points = int(q_point.shape[-2])
    num_v_points = int(v_point.shape[-2])

    out_specs = (
        jax.ShapeDtypeStruct(q_scalar.shape, q_scalar.dtype),
        jax.ShapeDtypeStruct(k_scalar.shape, k_scalar.dtype),
        jax.ShapeDtypeStruct(v_scalar.shape, v_scalar.dtype),
        jax.ShapeDtypeStruct(q_point.shape, q_point.dtype),
        jax.ShapeDtypeStruct(k_point.shape, k_point.dtype),
        jax.ShapeDtypeStruct(v_point.shape, v_point.dtype),
        jax.ShapeDtypeStruct(pair_act.shape, pair_act.dtype),
        jax.ShapeDtypeStruct(pair_bias.shape, pair_bias.dtype),
        jax.ShapeDtypeStruct(point_weights.shape, point_weights.dtype),
    )
    policy.record_kernel_dispatch("flash_ipa_bwd", role="ipa")
    return jax.ffi.ffi_call(
        "metaljax_flash_ipa_bwd",
        out_specs,
        vmap_method="sequential",
    )(
        d_out_scalar,
        d_out_point,
        d_out_pair,
        q_scalar,
        k_scalar,
        v_scalar,
        q_point,
        k_point,
        v_point,
        pair_act,
        pair_bias,
        mask_2d,
        point_weights,
        lse,
        num_heads=num_heads,
        c_scalar=c_scalar,
        num_qk_points=num_qk_points,
        num_v_points=num_v_points,
        w_c_bits=_f32_bits(w_c),
        w_l_bits=_f32_bits(w_l),
    )


def make_flash_ipa_op(*, fwd_fn=None, bwd_fn=None):
    """Build custom_vjp + custom_vmap wrapper for native Metal Flash-IPA.

    Optional `fwd_fn`/`bwd_fn` hooks allow CPU unit tests to verify vmap and
    autodiff wiring without requiring a Metal plugin.
    """
    _ensure_jax()
    call_fwd = fwd_fn if fwd_fn is not None else _ffi_flash_ipa_fwd
    call_bwd = bwd_fn if bwd_fn is not None else _ffi_flash_ipa_bwd

    def _make_prims(w_c_bits: int, w_l_bits: int):
        w_c = float(np.uint32(w_c_bits).view(np.float32))
        w_l = float(np.uint32(w_l_bits).view(np.float32))

        @jax.custom_batching.custom_vmap
        def _fwd_prim(
            q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw
        ):
            return call_fwd(
                q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw,
                w_c=w_c, w_l=w_l,
            )

        @_fwd_prim.def_vmap
        def _fwd_prim_vmap(
            axis_size,
            in_batched,
            q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw,
        ):
            qs_b, ks_b, vs_b, qp_b, kp_b, vp_b, z_b, b_b, m_b, pw_b = in_batched
            xs = [
                _expand_batch(arr, flg, axis_size)
                for arr, flg in zip(
                    (q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d),
                    (qs_b, ks_b, vs_b, qp_b, kp_b, vp_b, z_b, b_b, m_b),
                )
            ]
            pw_exp = _expand_batch(pw, pw_b, axis_size) if pw_b else pw
            if xs[0].ndim == 5:
                # Flatten nested vmap [T, B, N, ...] -> [T*B, N, ...].
                lead = (int(xs[0].shape[0]), int(xs[0].shape[1]))
                target_ranks = (4, 4, 4, 5, 5, 5, 4, 4, 3)
                xs = [
                    _maybe_flatten_pair_batch(arr, r)
                    for arr, r in zip(xs, target_ranks)
                ]
                pw_flat = _flatten_pw_for_pair_batch(
                    pw_exp, bool(pw_b), lead, force_batched=False
                )
                outs = call_fwd(
                    *xs, pw_flat, w_c=w_c, w_l=w_l,
                )
                outs = tuple(_maybe_unflatten_pair_batch(o, lead) for o in outs)
            else:
                outs = call_fwd(
                    *xs, pw_exp, w_c=w_c, w_l=w_l,
                )
            return outs, (True, True, True, True)

        @jax.custom_batching.custom_vmap
        def _bwd_prim(
            d_os, d_op, d_oz,
            q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw, lse,
        ):
            return call_bwd(
                d_os, d_op, d_oz,
                q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw, lse,
                w_c=w_c, w_l=w_l,
            )

        @_bwd_prim.def_vmap
        def _bwd_prim_vmap(
            axis_size,
            in_batched,
            d_os, d_op, d_oz,
            q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw, lse,
        ):
            args = (
                d_os, d_op, d_oz,
                q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d,
            )
            flags = in_batched[:12]
            pw_b = bool(in_batched[12])
            lse_b = bool(in_batched[13])
            xs = [
                _expand_batch(arr, flg, axis_size)
                for arr, flg in zip(args, flags)
            ]
            lse_exp = _expand_batch(lse, lse_b, axis_size)
            # Always broadcast unbatched point_weights so native backward returns
            # per-trajectory d_pw with out_batched=True (prevents cross-trajectory
            # contamination under vmap(grad(...)); JAX sums over B for grad(sum(vmap))).
            pw_exp = _expand_batch(pw, pw_b, axis_size)
            if xs[3].ndim == 5:
                lead = (int(xs[3].shape[0]), int(xs[3].shape[1]))
                target_ranks = (4, 5, 4, 4, 4, 4, 5, 5, 5, 4, 4, 3)
                xs = [
                    _maybe_flatten_pair_batch(arr, r)
                    for arr, r in zip(xs, target_ranks)
                ]
                lse_exp = _maybe_flatten_pair_batch(lse_exp, 3)
                pw_flat = _flatten_pw_for_pair_batch(
                    pw_exp, bool(pw_b), lead, force_batched=True
                )
                grads = call_bwd(*xs, pw_flat, lse_exp, w_c=w_c, w_l=w_l)
                grads = tuple(_maybe_unflatten_pair_batch(g, lead) for g in grads)
            else:
                grads = call_bwd(*xs, pw_exp, lse_exp, w_c=w_c, w_l=w_l)
            out_batched = (True, True, True, True, True, True, True, True, True)
            return grads, out_batched

        return _fwd_prim, _bwd_prim

    @partial(jax.custom_vjp, nondiff_argnums=(10, 11))
    def _op(
        q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw,
        w_c_bits, w_l_bits,
    ):
        fwd_prim, _ = _make_prims(int(w_c_bits), int(w_l_bits))
        os_, op_, oz_, _ = fwd_prim(
            q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw
        )
        return os_, op_, oz_

    def _op_fwd(
        q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw,
        w_c_bits, w_l_bits,
    ):
        fwd_prim, _ = _make_prims(int(w_c_bits), int(w_l_bits))
        os_, op_, oz_, lse = fwd_prim(
            q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw
        )
        return (os_, op_, oz_), (
            q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw, lse
        )

    def _op_bwd(w_c_bits, w_l_bits, res, cotangents):
        q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw, lse = res
        d_os, d_op, d_oz = cotangents
        _, bwd_prim = _make_prims(int(w_c_bits), int(w_l_bits))
        d_qs, d_ks, d_vs, d_qp, d_kp, d_vp, d_z, d_bias, d_pw = bwd_prim(
            d_os.astype(jnp.float32),
            d_op.astype(jnp.float32),
            d_oz.astype(jnp.float32),
            q_s, k_s, v_s, q_p, k_p, v_p, pair_act, pair_bias, mask_2d, pw, lse,
        )
        return (
            d_qs,
            d_ks,
            d_vs,
            d_qp,
            d_kp,
            d_vp,
            d_z,
            d_bias,
            jnp.zeros_like(mask_2d),
            d_pw,
        )

    _op.defvjp(_op_fwd, _op_bwd)

    def _wrapper(
        q_scalar: jnp.ndarray,
        k_scalar: jnp.ndarray,
        v_scalar: jnp.ndarray,
        q_point: jnp.ndarray,
        k_point: jnp.ndarray,
        v_point: jnp.ndarray,
        pair_act: jnp.ndarray,
        pair_bias: jnp.ndarray,
        mask_2d: jnp.ndarray,
        point_weights: jnp.ndarray,
        *,
        w_c: float,
        w_l: float,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        if pair_act.dtype not in (jnp.float32, jnp.bfloat16):
            pair_act_in = pair_act.astype(jnp.float32)
        else:
            pair_act_in = pair_act
        return _op(
            q_scalar.astype(jnp.float32),
            k_scalar.astype(jnp.float32),
            v_scalar.astype(jnp.float32),
            q_point.astype(jnp.float32),
            k_point.astype(jnp.float32),
            v_point.astype(jnp.float32),
            pair_act_in,
            pair_bias.astype(jnp.float32),
            mask_2d.astype(jnp.float32),
            point_weights.astype(jnp.float32),
            _f32_bits(w_c),
            _f32_bits(w_l),
        )

    return _wrapper


# Lazy-initialized via __getattr__: metal_flash_ipa


def _ffi_flash_ipa_fused_ln_fwd(
    q_scalar: jnp.ndarray,
    k_scalar: jnp.ndarray,
    v_scalar: jnp.ndarray,
    q_point: jnp.ndarray,
    k_point: jnp.ndarray,
    v_point: jnp.ndarray,
    raw_pair_bf16: jnp.ndarray,
    pair_ln_mean: jnp.ndarray,
    pair_ln_rstd: jnp.ndarray,
    pair_ln_scale: jnp.ndarray,
    pair_ln_offset: jnp.ndarray,
    pair_bias: jnp.ndarray,
    mask_2d: jnp.ndarray,
    point_weights: jnp.ndarray,
    *,
    w_c: float,
    w_l: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    _ensure_jax()
    num_heads = int(q_scalar.shape[-2])
    c_scalar = int(q_scalar.shape[-1])
    num_qk_points = int(q_point.shape[-2])
    num_v_points = int(v_point.shape[-2])
    prefix = q_scalar.shape[:-3]
    seq_len = int(q_scalar.shape[-3])
    c_scalar_v = int(v_scalar.shape[-1])
    c_pair = int(raw_pair_bf16.shape[-1])

    out_specs = (
        jax.ShapeDtypeStruct(prefix + (seq_len, num_heads, c_scalar_v), jnp.float32),
        jax.ShapeDtypeStruct(prefix + (seq_len, num_heads, num_v_points, 3), jnp.float32),
        jax.ShapeDtypeStruct(prefix + (seq_len, num_heads, c_pair), jnp.float32),
        jax.ShapeDtypeStruct(prefix + (seq_len, num_heads), jnp.float32),
    )
    policy.record_kernel_dispatch("flash_ipa_fused_ln_fwd", role="ipa")
    return jax.ffi.ffi_call(
        "metaljax_flash_ipa_fused_ln_fwd",
        out_specs,
        vmap_method="sequential",
    )(
        q_scalar,
        k_scalar,
        v_scalar,
        q_point,
        k_point,
        v_point,
        raw_pair_bf16,
        pair_ln_mean,
        pair_ln_rstd,
        pair_ln_scale,
        pair_ln_offset,
        pair_bias,
        mask_2d,
        point_weights,
        num_heads=num_heads,
        c_scalar=c_scalar,
        num_qk_points=num_qk_points,
        num_v_points=num_v_points,
        w_c_bits=_f32_bits(w_c),
        w_l_bits=_f32_bits(w_l),
    )


def _ffi_flash_ipa_fused_ln_bwd(
    d_out_scalar: jnp.ndarray,
    d_out_point: jnp.ndarray,
    d_out_pair: jnp.ndarray,
    q_scalar: jnp.ndarray,
    k_scalar: jnp.ndarray,
    v_scalar: jnp.ndarray,
    q_point: jnp.ndarray,
    k_point: jnp.ndarray,
    v_point: jnp.ndarray,
    raw_pair_bf16: jnp.ndarray,
    pair_ln_mean: jnp.ndarray,
    pair_ln_rstd: jnp.ndarray,
    pair_ln_scale: jnp.ndarray,
    pair_ln_offset: jnp.ndarray,
    pair_bias: jnp.ndarray,
    mask_2d: jnp.ndarray,
    point_weights: jnp.ndarray,
    lse: jnp.ndarray,
    *,
    w_c: float,
    w_l: float,
) -> tuple[jnp.ndarray, ...]:
    _ensure_jax()
    num_heads = int(q_scalar.shape[-2])
    c_scalar = int(q_scalar.shape[-1])
    num_qk_points = int(q_point.shape[-2])
    num_v_points = int(v_point.shape[-2])

    out_specs = (
        jax.ShapeDtypeStruct(q_scalar.shape, q_scalar.dtype),
        jax.ShapeDtypeStruct(k_scalar.shape, k_scalar.dtype),
        jax.ShapeDtypeStruct(v_scalar.shape, v_scalar.dtype),
        jax.ShapeDtypeStruct(q_point.shape, q_point.dtype),
        jax.ShapeDtypeStruct(k_point.shape, k_point.dtype),
        jax.ShapeDtypeStruct(v_point.shape, v_point.dtype),
        jax.ShapeDtypeStruct(raw_pair_bf16.shape, raw_pair_bf16.dtype),
        jax.ShapeDtypeStruct(pair_ln_scale.shape, pair_ln_scale.dtype),
        jax.ShapeDtypeStruct(pair_ln_offset.shape, pair_ln_offset.dtype),
        jax.ShapeDtypeStruct(pair_bias.shape, pair_bias.dtype),
        jax.ShapeDtypeStruct(point_weights.shape, point_weights.dtype),
    )
    policy.record_kernel_dispatch("flash_ipa_fused_ln_bwd", role="ipa")
    return jax.ffi.ffi_call(
        "metaljax_flash_ipa_fused_ln_bwd",
        out_specs,
        vmap_method="sequential",
    )(
        d_out_scalar,
        d_out_point,
        d_out_pair,
        q_scalar,
        k_scalar,
        v_scalar,
        q_point,
        k_point,
        v_point,
        raw_pair_bf16,
        pair_ln_mean,
        pair_ln_rstd,
        pair_ln_scale,
        pair_ln_offset,
        pair_bias,
        mask_2d,
        point_weights,
        lse,
        num_heads=num_heads,
        c_scalar=c_scalar,
        num_qk_points=num_qk_points,
        num_v_points=num_v_points,
        w_c_bits=_f32_bits(w_c),
        w_l_bits=_f32_bits(w_l),
    )


def make_flash_ipa_fused_ln_op(*, fwd_fn=None, bwd_fn=None):
    """Build custom_vjp + custom_vmap wrapper for raw-BF16 fused-LN Flash-IPA."""
    _ensure_jax()
    call_fwd = fwd_fn if fwd_fn is not None else _ffi_flash_ipa_fused_ln_fwd
    call_bwd = bwd_fn if bwd_fn is not None else _ffi_flash_ipa_fused_ln_bwd

    def _make_prims(w_c_bits: int, w_l_bits: int):
        w_c = float(np.uint32(w_c_bits).view(np.float32))
        w_l = float(np.uint32(w_l_bits).view(np.float32))

        @jax.custom_batching.custom_vmap
        def _fwd_prim(
            q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
            ln_scale, ln_offset, pair_bias, mask_2d, pw,
        ):
            return call_fwd(
                q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
                ln_scale, ln_offset, pair_bias, mask_2d, pw,
                w_c=w_c, w_l=w_l,
            )

        @_fwd_prim.def_vmap
        def _fwd_prim_vmap(
            axis_size,
            in_batched,
            q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
            ln_scale, ln_offset, pair_bias, mask_2d, pw,
        ):
            (
                qs_b, ks_b, vs_b, qp_b, kp_b, vp_b, z_b, mu_b, rs_b,
                sc_b, off_b, b_b, m_b, pw_b,
            ) = (bool(x) for x in in_batched)
            is_nested = (qs_b and q_s.ndim == 5) or ((not qs_b) and q_s.ndim == 4)
            if is_nested:
                b_dim = int(q_s.shape[1] if qs_b else q_s.shape[0])
                lead = (int(axis_size), b_dim)
                pair_args = (q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd, pair_bias, mask_2d)
                pair_flags = (qs_b, ks_b, vs_b, qp_b, kp_b, vp_b, z_b, mu_b, rs_b, b_b, m_b)
                pair_ranks = (3, 3, 3, 4, 4, 4, 3, 2, 2, 3, 2)
                xs_pair = [
                    _flatten_to_pair_batch(arr, flg, r, lead)[0]
                    for arr, flg, r in zip(pair_args, pair_flags, pair_ranks)
                ]
                ln_need_batch = sc_b or off_b or (ln_scale.ndim >= 2) or (ln_offset.ndim >= 2)
                if ln_need_batch:
                    sc_flat = _flatten_to_pair_batch(ln_scale, sc_b, 1, lead)[0]
                    off_flat = _flatten_to_pair_batch(ln_offset, off_b, 1, lead)[0]
                else:
                    sc_flat, off_flat = ln_scale, ln_offset
                pw_flat = (
                    _flatten_to_pair_batch(pw, pw_b, 1, lead)[0]
                    if (pw_b or pw.ndim >= 2)
                    else pw
                )
                outs = call_fwd(
                    *xs_pair[:9], sc_flat, off_flat, xs_pair[9], xs_pair[10], pw_flat,
                    w_c=w_c, w_l=w_l,
                )
                outs = tuple(_maybe_unflatten_pair_batch(o, lead) for o in outs)
            else:
                xs_pair = [
                    _expand_batch(arr, flg, axis_size)
                    for arr, flg in zip(
                        (q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd, pair_bias, mask_2d),
                        (qs_b, ks_b, vs_b, qp_b, kp_b, vp_b, z_b, mu_b, rs_b, b_b, m_b),
                    )
                ]
                if sc_b or off_b:
                    sc_exp = _expand_batch(ln_scale, sc_b, axis_size)
                    off_exp = _expand_batch(ln_offset, off_b, axis_size)
                else:
                    sc_exp, off_exp = ln_scale, ln_offset
                pw_exp = _expand_batch(pw, pw_b, axis_size) if pw_b else pw
                outs = call_fwd(
                    *xs_pair[:9], sc_exp, off_exp, xs_pair[9], xs_pair[10], pw_exp,
                    w_c=w_c, w_l=w_l,
                )
            return outs, (True, True, True, True)

        @jax.custom_batching.custom_vmap
        def _bwd_prim(
            d_os, d_op, d_oz,
            q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
            ln_scale, ln_offset, pair_bias, mask_2d, pw, lse,
        ):
            return call_bwd(
                d_os, d_op, d_oz,
                q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
                ln_scale, ln_offset, pair_bias, mask_2d, pw, lse,
                w_c=w_c, w_l=w_l,
            )

        @_bwd_prim.def_vmap
        def _bwd_prim_vmap(
            axis_size,
            in_batched,
            d_os, d_op, d_oz,
            q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
            ln_scale, ln_offset, pair_bias, mask_2d, pw, lse,
        ):
            all_args = (
                d_os, d_op, d_oz,
                q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
                ln_scale, ln_offset, pair_bias, mask_2d, pw, lse,
            )
            all_flags = tuple(bool(x) for x in in_batched)
            qs_b = all_flags[3]
            is_nested = (qs_b and q_s.ndim == 5) or ((not qs_b) and q_s.ndim == 4)
            if is_nested:
                b_dim = int(q_s.shape[1] if qs_b else q_s.shape[0])
                lead = (int(axis_size), b_dim)
                unbatched_ranks = (
                    3, 4, 3,
                    3, 3, 3, 4, 4, 4, 3, 2, 2,
                    1, 1, 3, 2, 1, 2,
                )
                flat_args = []
                inner_shared = []
                for arr, flg, r in zip(all_args, all_flags, unbatched_ranks):
                    fa, ish = _flatten_to_pair_batch(arr, flg, r, lead)
                    flat_args.append(fa)
                    inner_shared.append(ish)
                grads = call_bwd(*flat_args, w_c=w_c, w_l=w_l)
                grad_src_idx = (3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 16)
                out_grads = []
                for g, si in zip(grads, grad_src_idx):
                    ug = _maybe_unflatten_pair_batch(g, lead)
                    if inner_shared[si]:
                        ug = jnp.sum(ug, axis=1)
                    out_grads.append(ug)
                grads = tuple(out_grads)
            else:
                args_pair = all_args[:12] + (all_args[14], all_args[15])
                flags_pair = all_flags[:12] + (all_flags[14], all_flags[15])
                xs = [
                    _expand_batch(arr, flg, axis_size)
                    for arr, flg in zip(args_pair, flags_pair)
                ]
                # Always broadcast unbatched scale/offset/point_weights so native backward
                # returns per-trajectory gradients with out_batched=True (prevents cross-
                # trajectory contamination under vmap(grad(...))).
                sc_exp = _expand_batch(ln_scale, all_flags[12], axis_size)
                off_exp = _expand_batch(ln_offset, all_flags[13], axis_size)
                pw_exp = _expand_batch(pw, all_flags[16], axis_size)
                lse_exp = _expand_batch(lse, all_flags[17], axis_size)
                grads = call_bwd(
                    *xs[:12], sc_exp, off_exp, xs[12], xs[13], pw_exp, lse_exp,
                    w_c=w_c, w_l=w_l,
                )
            return grads, (True,) * 11

        return _fwd_prim, _bwd_prim

    @partial(jax.custom_vjp, nondiff_argnums=(14, 15))
    def _op(
        q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
        ln_scale, ln_offset, pair_bias, mask_2d, pw,
        w_c_bits, w_l_bits,
    ):
        fwd_prim, _ = _make_prims(int(w_c_bits), int(w_l_bits))
        os_, op_, oz_, _ = fwd_prim(
            q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
            ln_scale, ln_offset, pair_bias, mask_2d, pw,
        )
        return os_, op_, oz_

    def _op_fwd(
        q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
        ln_scale, ln_offset, pair_bias, mask_2d, pw,
        w_c_bits, w_l_bits,
    ):
        fwd_prim, _ = _make_prims(int(w_c_bits), int(w_l_bits))
        os_, op_, oz_, lse = fwd_prim(
            q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
            ln_scale, ln_offset, pair_bias, mask_2d, pw,
        )
        return (os_, op_, oz_), (
            q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
            ln_scale, ln_offset, pair_bias, mask_2d, pw, lse,
        )

    def _op_bwd(w_c_bits, w_l_bits, res, cotangents):
        (
            q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
            ln_scale, ln_offset, pair_bias, mask_2d, pw, lse,
        ) = res
        d_os, d_op, d_oz = cotangents
        _, bwd_prim = _make_prims(int(w_c_bits), int(w_l_bits))
        (
            d_qs, d_ks, d_vs, d_qp, d_kp, d_vp,
            d_raw_pair, d_scale, d_offset, d_bias, d_pw,
        ) = bwd_prim(
            d_os.astype(jnp.float32),
            d_op.astype(jnp.float32),
            d_oz.astype(jnp.float32),
            q_s, k_s, v_s, q_p, k_p, v_p, raw_pair, ln_mean, ln_rstd,
            ln_scale, ln_offset, pair_bias, mask_2d, pw, lse,
        )
        return (
            d_qs,
            d_ks,
            d_vs,
            d_qp,
            d_kp,
            d_vp,
            d_raw_pair,
            jnp.zeros_like(ln_mean),
            jnp.zeros_like(ln_rstd),
            d_scale,
            d_offset,
            d_bias,
            jnp.zeros_like(mask_2d),
            d_pw,
        )

    _op.defvjp(_op_fwd, _op_bwd)

    def _wrapper(
        q_scalar: jnp.ndarray,
        k_scalar: jnp.ndarray,
        v_scalar: jnp.ndarray,
        q_point: jnp.ndarray,
        k_point: jnp.ndarray,
        v_point: jnp.ndarray,
        raw_pair_bf16: jnp.ndarray,
        pair_ln_mean: jnp.ndarray,
        pair_ln_rstd: jnp.ndarray,
        pair_ln_scale: jnp.ndarray,
        pair_ln_offset: jnp.ndarray,
        pair_bias: jnp.ndarray,
        mask_2d: jnp.ndarray,
        point_weights: jnp.ndarray,
        *,
        w_c: float,
        w_l: float,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        if raw_pair_bf16.dtype != jnp.bfloat16:
            raise TypeError(
                f"metal_flash_ipa_fused_ln requires bfloat16 raw_pair_bf16, got {raw_pair_bf16.dtype}"
            )
        mean_in = (
            jnp.squeeze(pair_ln_mean, axis=-1)
            if pair_ln_mean.ndim == raw_pair_bf16.ndim and int(pair_ln_mean.shape[-1]) == 1
            else pair_ln_mean
        )
        rstd_in = (
            jnp.squeeze(pair_ln_rstd, axis=-1)
            if pair_ln_rstd.ndim == raw_pair_bf16.ndim and int(pair_ln_rstd.shape[-1]) == 1
            else pair_ln_rstd
        )
        return _op(
            q_scalar.astype(jnp.float32),
            k_scalar.astype(jnp.float32),
            v_scalar.astype(jnp.float32),
            q_point.astype(jnp.float32),
            k_point.astype(jnp.float32),
            v_point.astype(jnp.float32),
            raw_pair_bf16,
            mean_in.astype(jnp.float32),
            rstd_in.astype(jnp.float32),
            pair_ln_scale.astype(jnp.float32),
            pair_ln_offset.astype(jnp.float32),
            pair_bias.astype(jnp.float32),
            mask_2d.astype(jnp.float32),
            point_weights.astype(jnp.float32),
            _f32_bits(w_c),
            _f32_bits(w_l),
        )

    return _wrapper


# Lazy-initialized via __getattr__: metal_flash_ipa_fused_ln


def _ffi_flash_ipa_pair_ln_bias_fwd(
    raw_pair_bf16: jnp.ndarray,
    scale: jnp.ndarray,
    offset: jnp.ndarray,
    w_bias: jnp.ndarray,
    b_bias: jnp.ndarray,
    *,
    eps: float = 1e-5,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    _ensure_jax()
    prefix = raw_pair_bf16.shape[:-3]
    n_dim = int(raw_pair_bf16.shape[-3])
    h_dim = int(w_bias.shape[-1])
    out_specs = (
        jax.ShapeDtypeStruct(prefix + (n_dim, n_dim, 1), jnp.float32),
        jax.ShapeDtypeStruct(prefix + (n_dim, n_dim, 1), jnp.float32),
        jax.ShapeDtypeStruct(prefix + (n_dim, n_dim, h_dim), jnp.float32),
    )
    policy.record_kernel_dispatch("flash_ipa_pair_ln_bias_fwd", role="ipa")
    return jax.ffi.ffi_call(
        "metaljax_flash_ipa_pair_ln_bias_fwd",
        out_specs,
        vmap_method="sequential",
    )(
        raw_pair_bf16,
        scale,
        offset,
        w_bias,
        b_bias,
        eps_bits=_f32_bits(eps),
    )


def _ffi_flash_ipa_pair_ln_bias_bwd(
    raw_pair_bf16: jnp.ndarray,
    scale: jnp.ndarray,
    offset: jnp.ndarray,
    w_bias: jnp.ndarray,
    mean: jnp.ndarray,
    rstd: jnp.ndarray,
    d_bias_2d: jnp.ndarray,
    *,
    eps: float = 1e-5,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    _ensure_jax()
    d_b_shape = w_bias.shape[:-2] + (int(w_bias.shape[-1]),)
    out_specs = (
        jax.ShapeDtypeStruct(raw_pair_bf16.shape, raw_pair_bf16.dtype),
        jax.ShapeDtypeStruct(scale.shape, scale.dtype),
        jax.ShapeDtypeStruct(offset.shape, offset.dtype),
        jax.ShapeDtypeStruct(w_bias.shape, w_bias.dtype),
        jax.ShapeDtypeStruct(d_b_shape, jnp.float32),
    )
    policy.record_kernel_dispatch("flash_ipa_pair_ln_bias_bwd", role="ipa")
    return jax.ffi.ffi_call(
        "metaljax_flash_ipa_pair_ln_bias_bwd",
        out_specs,
        vmap_method="sequential",
    )(
        raw_pair_bf16,
        scale,
        offset,
        w_bias,
        mean,
        rstd,
        d_bias_2d,
        eps_bits=_f32_bits(eps),
    )


def make_flash_ipa_pair_ln_bias_op(*, fwd_fn=None, bwd_fn=None):
    """Build custom_vjp + custom_vmap wrapper for fused IEEE-FP32 pair LN + bias projection."""
    _ensure_jax()
    call_fwd = fwd_fn if fwd_fn is not None else _ffi_flash_ipa_pair_ln_bias_fwd
    call_bwd = bwd_fn if bwd_fn is not None else _ffi_flash_ipa_pair_ln_bias_bwd

    def _make_prims(eps_bits: int):
        eps = float(np.uint32(eps_bits).view(np.float32))

        @jax.custom_batching.custom_vmap
        def _fwd_prim(rp, sc, off, w, b):
            return call_fwd(rp, sc, off, w, b, eps=eps)

        @_fwd_prim.def_vmap
        def _fwd_prim_vmap(axis_size, in_batched, rp, sc, off, w, b):
            rp_b, sc_b, off_b, w_b, b_b = (bool(x) for x in in_batched)
            is_nested = (rp_b and rp.ndim == 5) or ((not rp_b) and rp.ndim == 4)
            if is_nested:
                b_dim = int(rp.shape[1] if rp_b else rp.shape[0])
                lead = (int(axis_size), b_dim)
                rp_flat = _flatten_to_pair_batch(rp, rp_b, 3, lead)[0]
                if sc_b or off_b or (sc.ndim >= 2) or (off.ndim >= 2):
                    sc_flat = _flatten_to_pair_batch(sc, sc_b, 1, lead)[0]
                    off_flat = _flatten_to_pair_batch(off, off_b, 1, lead)[0]
                else:
                    sc_flat, off_flat = sc, off
                if w_b or b_b or (w.ndim >= 3) or (b.ndim >= 2):
                    w_flat = _flatten_to_pair_batch(w, w_b, 2, lead)[0]
                    b_flat = _flatten_to_pair_batch(b, b_b, 1, lead)[0]
                else:
                    w_flat, b_flat = w, b
                outs = call_fwd(rp_flat, sc_flat, off_flat, w_flat, b_flat, eps=eps)
                outs = tuple(_maybe_unflatten_pair_batch(o, lead) for o in outs)
            else:
                rp_exp = _expand_batch(rp, rp_b, axis_size)
                # Always broadcast both scale/offset if either is mapped.
                if sc_b or off_b:
                    sc_exp = _expand_batch(sc, sc_b, axis_size)
                    off_exp = _expand_batch(off, off_b, axis_size)
                else:
                    sc_exp, off_exp = sc, off
                # Always broadcast both w_bias/b_bias if either is mapped.
                if w_b or b_b:
                    w_exp = _expand_batch(w, w_b, axis_size)
                    b_exp = _expand_batch(b, b_b, axis_size)
                else:
                    w_exp, b_exp = w, b
                outs = call_fwd(rp_exp, sc_exp, off_exp, w_exp, b_exp, eps=eps)
            return outs, (True, True, True)

        @jax.custom_batching.custom_vmap
        def _bwd_prim(rp, sc, off, w, mu, rs, d_bias):
            return call_bwd(rp, sc, off, w, mu, rs, d_bias, eps=eps)

        @_bwd_prim.def_vmap
        def _bwd_prim_vmap(axis_size, in_batched, rp, sc, off, w, mu, rs, d_bias):
            all_args = (rp, sc, off, w, mu, rs, d_bias)
            all_flags = tuple(bool(x) for x in in_batched)
            rp_b = all_flags[0]
            is_nested = (rp_b and rp.ndim == 5) or ((not rp_b) and rp.ndim == 4)
            if is_nested:
                b_dim = int(rp.shape[1] if rp_b else rp.shape[0])
                lead = (int(axis_size), b_dim)
                unbatched_ranks = (3, 1, 1, 2, 3, 3, 3)
                flat_args = []
                inner_shared = []
                for arr, flg, r in zip(all_args, all_flags, unbatched_ranks):
                    fa, ish = _flatten_to_pair_batch(arr, flg, r, lead)
                    flat_args.append(fa)
                    inner_shared.append(ish)
                grads = call_bwd(*flat_args, eps=eps)
                grad_src_idx = (0, 1, 2, 3, 3)
                out_grads = []
                for g, si in zip(grads, grad_src_idx):
                    ug = _maybe_unflatten_pair_batch(g, lead)
                    if inner_shared[si]:
                        ug = jnp.sum(ug, axis=1)
                    out_grads.append(ug)
                grads = tuple(out_grads)
            else:
                # Always broadcast all operands so native backward returns per-trajectory
                # gradients with out_batched=True (zero cross-trajectory contamination).
                exp_args = [
                    _expand_batch(arr, flg, axis_size)
                    for arr, flg in zip(all_args, all_flags)
                ]
                grads = call_bwd(*exp_args, eps=eps)
            return grads, (True, True, True, True, True)

        return _fwd_prim, _bwd_prim

    @partial(jax.custom_vjp, nondiff_argnums=(5,))
    def _op(rp, sc, off, w, b, eps_bits):
        fwd_prim, _ = _make_prims(int(eps_bits))
        return fwd_prim(rp, sc, off, w, b)

    def _op_fwd(rp, sc, off, w, b, eps_bits):
        fwd_prim, _ = _make_prims(int(eps_bits))
        mu, rs, bias_2d = fwd_prim(rp, sc, off, w, b)
        return (mu, rs, bias_2d), (rp, sc, off, w, mu, rs)

    def _op_bwd(eps_bits, res, cotangents):
        rp, sc, off, w, mu, rs = res
        _d_mu, _d_rs, d_bias_2d = cotangents
        _, bwd_prim = _make_prims(int(eps_bits))
        return bwd_prim(rp, sc, off, w, mu, rs, d_bias_2d.astype(jnp.float32))

    _op.defvjp(_op_fwd, _op_bwd)

    def _wrapper(
        raw_pair_bf16: jnp.ndarray,
        scale: jnp.ndarray,
        offset: jnp.ndarray,
        w_bias: jnp.ndarray,
        b_bias: jnp.ndarray,
        *,
        eps: float = 1e-5,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        if raw_pair_bf16.dtype != jnp.bfloat16:
            raise TypeError(
                f"metal_flash_ipa_pair_ln_bias requires bfloat16 raw_pair_bf16, got {raw_pair_bf16.dtype}"
            )
        return _op(
            raw_pair_bf16,
            scale.astype(jnp.float32),
            offset.astype(jnp.float32),
            w_bias.astype(jnp.float32),
            b_bias.astype(jnp.float32),
            _f32_bits(eps),
        )

    return _wrapper


# Lazy-initialized via __getattr__: metal_flash_ipa_pair_ln_bias


def reference_flash_ipa_pair_ln_bias(
    raw_pair_bf16: jnp.ndarray,
    scale: jnp.ndarray,
    offset: jnp.ndarray,
    w_bias: jnp.ndarray,
    b_bias: jnp.ndarray,
    *,
    eps: float = 1e-5,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact IEEE-FP32 JAX reference for `compute_pair_ln_stats + remat_pair_ln_linear`."""
    _ensure_jax()
    xf = raw_pair_bf16.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(xf - mu), axis=-1, keepdims=True)
    rstd = jax.lax.rsqrt(var + np.float32(eps))
    sc = scale.astype(jnp.float32)
    off = offset.astype(jnp.float32)
    if sc.ndim == 2:
        sc = sc[:, None, None, :]
        off = off[:, None, None, :]
    y = (sc * rstd) * (xf - mu) + off
    w = w_bias.astype(jnp.float32)
    b = b_bias.astype(jnp.float32)
    if w.ndim == 3:
        bias_2d = jnp.einsum("bijc,bch->bijh", y, w, precision=jax.lax.Precision.HIGHEST) + b[:, None, None, :]
    else:
        bias_2d = jnp.einsum("...c,ch->...h", y, w, precision=jax.lax.Precision.HIGHEST) + b
    return mu, rstd, bias_2d


def reference_flash_ipa_fused_ln(
    q_scalar: jnp.ndarray,
    k_scalar: jnp.ndarray,
    v_scalar: jnp.ndarray,
    q_point: jnp.ndarray,
    k_point: jnp.ndarray,
    v_point: jnp.ndarray,
    raw_pair_bf16: jnp.ndarray,
    pair_ln_mean: jnp.ndarray,
    pair_ln_rstd: jnp.ndarray,
    pair_ln_scale: jnp.ndarray,
    pair_ln_offset: jnp.ndarray,
    pair_bias: jnp.ndarray,
    mask_2d: jnp.ndarray,
    point_weights: jnp.ndarray,
    *,
    w_c: float,
    w_l: float,
    eps: float = 1e-5,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact IEEE-FP32 JAX reference for `LayerNorm(raw_pair_bf16.astype(fp32)) + IPA`."""
    _ensure_jax()
    del pair_ln_mean, pair_ln_rstd
    xf = raw_pair_bf16.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(xf - mu), axis=-1, keepdims=True)
    rstd = jax.lax.rsqrt(var + np.float32(eps))
    sc = pair_ln_scale.astype(jnp.float32)
    off = pair_ln_offset.astype(jnp.float32)
    if sc.ndim == 2:
        sc = sc[:, None, None, :]
        off = off[:, None, None, :]
    pair_ln = (sc * rstd) * (xf - mu) + off
    return reference_flash_ipa(
        q_scalar, k_scalar, v_scalar, q_point, k_point, v_point,
        pair_ln, pair_bias, mask_2d, point_weights, w_c=w_c, w_l=w_l,
    )


def reference_flash_ipa(
    q_scalar: jnp.ndarray,
    k_scalar: jnp.ndarray,
    v_scalar: jnp.ndarray,
    q_point: jnp.ndarray,
    k_point: jnp.ndarray,
    v_point: jnp.ndarray,
    pair_act: jnp.ndarray,
    pair_bias: jnp.ndarray,
    mask_2d: jnp.ndarray,
    point_weights: jnp.ndarray,
    *,
    w_c: float,
    w_l: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact IEEE-FP32 JAX reference matching `metal_flash_ipa` semantics."""
    _ensure_jax()
    q_s = q_scalar.astype(jnp.float32)
    k_s = k_scalar.astype(jnp.float32)
    v_s = v_scalar.astype(jnp.float32)
    q_p = q_point.astype(jnp.float32)
    k_p = k_point.astype(jnp.float32)
    v_p = v_point.astype(jnp.float32)
    z = pair_act.astype(jnp.float32)
    bias = pair_bias.astype(jnp.float32)
    mask = mask_2d.astype(jnp.float32)
    pw = point_weights.astype(jnp.float32)

    dot_s = jnp.einsum("...qhc,...khc->...qkh", q_s, k_s, precision=jax.lax.Precision.HIGHEST)
    diff = q_p[..., :, None, :, :, :] - k_p[..., None, :, :, :, :]
    dist2 = jnp.sum(diff * diff, axis=(-2, -1))
    if pw.ndim == 1:
        pw_b = pw
    else:
        pw_b = pw[..., None, None, :]
    logits = dot_s - 0.5 * np.float32(w_c) * pw_b * dist2 + bias
    logits = logits - np.float32(1e5) * (1.0 - mask[..., None])
    logits = logits * np.float32(w_l)
    attn = jax.nn.softmax(logits, axis=-2)

    out_s = jnp.einsum("...qkh,...khc->...qhc", attn, v_s, precision=jax.lax.Precision.HIGHEST)
    out_p = jnp.einsum("...qkh,...khpc->...qhpc", attn, v_p, precision=jax.lax.Precision.HIGHEST)
    out_z = jnp.einsum("...qkh,...qkc->...qhc", attn, z, precision=jax.lax.Precision.HIGHEST)
    return out_s, out_p, out_z


def _get_lazy_op(name: str):
    if name not in _LAZY_OPS:
        if name == "metal_flash_ipa":
            _LAZY_OPS[name] = make_flash_ipa_op()
        elif name == "metal_flash_ipa_fused_ln":
            _LAZY_OPS[name] = make_flash_ipa_fused_ln_op()
        elif name == "metal_flash_ipa_pair_ln_bias":
            _LAZY_OPS[name] = make_flash_ipa_pair_ln_bias_op()
        else:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return _LAZY_OPS[name]


def __getattr__(name: str):
    if name in ("metal_flash_ipa", "metal_flash_ipa_fused_ln", "metal_flash_ipa_pair_ln_bias"):
        return _get_lazy_op(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
