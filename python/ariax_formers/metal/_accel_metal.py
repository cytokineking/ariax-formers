# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Accelerated Apple Silicon Metal kernels for ``ariax-formers``."""
from __future__ import annotations

import ctypes
from functools import partial
import hashlib
import importlib.metadata
import math
import os
import struct
import warnings

from typing import Any

from . import _apple
from ._apple import is_metal_backend, memory_budget_bytes, system_memory_ceiling_bytes
from ._metal_dispatch_policy import (
    get_metal_env,
    is_metal_disabled,
    CAP_ABI_V2_EXT,
    CAP_FBC10_FLASH_KV_ONLY,
    CAP_FBC12_IPA_PAIR_LN_BIAS,
    CAP_FBC12_TRIATTN_OUT_POST,
    CAP_M6_MSA_S2_FUSED,
    CAP_M6_T25_YT_TAPE,
    CAP_M6_TRIATTN_MW,
    CAP_M6_TRIMUL_V3_STATIC,
    CAP_M7_DIRECT_ARENA,
    CAP_M7_LOWERCACHE,
    CAP_M7_MONOMER_EPILOGUE,
    CAP_M7_NREAL_COMPACT,
    CAP_M7_STRUCT_MODULE,
    CAP_M7_TEMPLATE_STACK,
    CAP_M8_POOL_RNG,
    CAP_M8_PREP_TAPE,
    CAP_M8_TRIATTN_V2,
    CAP_M8_TRIMUL_POST_V3,
    CAP_M9_COMPACT_TPL_BUDGET,
    CAP_M9_PAIR_TRANS_MPP_V2,
    CAP_M9_TRIATTN_STRIDED_DKV_SRAM,
    CAP_M9_UNIVERSAL_GOV,
    CAP_M10_DESYNC_SLIM_TAPE,
    CAP_M10_KV_COOP_EXACT_MPP,
    CAP_M10_POSTOPS_V4_MPP,
    CAP_M10_TRIATTN_BWD_MPP,
    CAP_M10_TRIMUL_SLC_MPP,
    CAP_M11_WAVE,
    CAP_WAVE5_KERNELS_BIT,
    ENV_EVO_POST_OP,
    ENV_FLASH,
    ENV_FLASH_KV_ONLY,
    ENV_NATIVE_BATCHED_FFI,
    ENV_QKVG,
    LEGACY_FLASH,
    LEGACY_QKVG,
    active_metal_kernels,
    caps_has_flash_kv_only,
    caps_has_ipa_pair_ln_bias,
    caps_has_nax,
    caps_has_native_batched_ffi,
    caps_has_o2_dbias,
    caps_has_portable,
    caps_has_r2_nax,
    caps_has_r2_portable,
    caps_has_r2_simdgroup_flash,
    caps_has_simdgroup_flash,
    caps_has_super_kernels,
    caps_has_tri_mul_v2,
    caps_has_triattn_out_post,
    caps_has_wave5_kernels,
    current_dispatch_policy,
    decode_metal_caps,
    jax_metal_tier_summary,
    load_cached_selftest,
    parse_mode_env,
    record_kernel_dispatch,
    record_kernel_fallback,
    reset_active_metal_kernels,
    select_flash_attention_policy,
    select_layernorm_policy,
    select_pair_transition_policy,
    select_tri_mul_policy,
    store_cached_selftest,
)

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})

_SELFTEST_SCHEMA_TAG = "v2_n132"
_SELFTEST_KERNEL_ENV_VARS: tuple[str, ...] = (
    "METALJAX_FLASH_DB_MODE",
    "METALJAX_FLASH_DB_SLABS",
    "METALJAX_FLASH_TILE_VARIANT",
    "METALJAX_TRIMUL_VEC4",
    "METALJAX_HAIKU_LN_VEC4",
)
_FLASH_SELFTEST_SHAPES: tuple[tuple[int, int, int], ...] = (
    (2, 19, 1),    # Odd tail length + dead-row dBias guard.
    (4, 132, 2),   # Production V3 forward tile (N > 128, N % 4 == 0) + multi-slab dBslab backward.
)

# 64-bit capability bits (0..47, Waves M6-M11) are sourced from _metal_dispatch_policy.

_PLUGIN_FBC_CAPS: int | None = None
_PLUGIN_FBC_CAPS_V2: int | None = None
_FLASH_SELFTEST_CACHE: dict[tuple, bool] = {}
_COLLECTIVE_SOFTNESS_CACHE: dict[str, bool] = {}
_THREEFRY_REGISTERED = False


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


def _glorot_uniform():
    import haiku as hk

    return hk.initializers.VarianceScaling(1.0, "fan_avg", "uniform")


def _final_init(global_config):
    return "zeros" if bool(getattr(global_config, "zero_init", False)) else "linear"


_AF2_LAYERNORM_CLS: Any = None


def _get_af2_layer_norm_cls():
    """Lazily define AF2-faithful LayerNorm matching ``common_modules.LayerNorm``.

    Casts ``bfloat16`` inputs to ``float32`` before creating/reading FP32
    ``scale``/``offset`` parameters, computes mean/variance/normalization in
    ``float32``, and casts the result back to ``inputs.dtype`` so real FP32 AF2
    checkpoints never promote ``bfloat16`` activations to ``float32``.
    """
    global _AF2_LAYERNORM_CLS
    if _AF2_LAYERNORM_CLS is not None:
        return _AF2_LAYERNORM_CLS
    _ensure_jax()
    import haiku as hk

    class _Af2LayerNorm(hk.Module):
        def __init__(
            self,
            axis=-1,
            create_scale: bool = True,
            create_offset: bool = True,
            eps: float = 1e-5,
            scale_init=None,
            offset_init=None,
            name: str = "layer_norm",
            *,
            param_axis=None,
        ):
            super().__init__(name=name)
            if not create_scale and scale_init is not None:
                raise ValueError("Cannot set `scale_init` if `create_scale=False`.")
            if not create_offset and offset_init is not None:
                raise ValueError("Cannot set `offset_init` if `create_offset=False`.")
            self.axis = (axis,) if isinstance(axis, int) else tuple(axis)
            self.param_axis = (-1,) if param_axis is None else (
                (param_axis,) if isinstance(param_axis, int) else tuple(param_axis)
            )
            self.create_scale = bool(create_scale)
            self.create_offset = bool(create_offset)
            self.eps = float(eps)
            self.scale_init = scale_init if scale_init is not None else jnp.ones
            self.offset_init = offset_init if offset_init is not None else jnp.zeros

        def __call__(self, inputs, scale=None, offset=None):
            inputs = jnp.asarray(inputs)
            if self.create_scale and scale is not None:
                raise ValueError("Cannot pass `scale` at call time if `create_scale=True`.")
            if self.create_offset and offset is not None:
                raise ValueError("Cannot pass `offset` at call time if `create_offset=True`.")
            orig_dtype = inputs.dtype
            x = inputs.astype(jnp.float32) if orig_dtype == jnp.bfloat16 else inputs
            ndim = x.ndim
            axis = tuple(a if a >= 0 else a + ndim for a in self.axis)
            param_axis = tuple(a if a >= 0 else a + ndim for a in self.param_axis)
            if param_axis == (ndim - 1,):
                param_shape = (x.shape[-1],)
            else:
                param_shape = tuple(x.shape[i] if i in param_axis else 1 for i in range(ndim))
            mean = jnp.mean(x, axis=axis, keepdims=True)
            variance = jnp.var(x, axis=axis, keepdims=True)
            if self.create_scale:
                scale = hk.get_parameter("scale", param_shape, x.dtype, init=self.scale_init)
            elif scale is None:
                scale = jnp.ones((), dtype=x.dtype)
            if self.create_offset:
                offset = hk.get_parameter("offset", param_shape, x.dtype, init=self.offset_init)
            elif offset is None:
                offset = jnp.zeros((), dtype=x.dtype)
            eps = jax.lax.convert_element_type(self.eps, variance.dtype)
            inv = scale.astype(x.dtype) * jax.lax.rsqrt(variance + eps)
            out = inv * (x - mean) + offset.astype(x.dtype)
            return out.astype(orig_dtype)

    _AF2_LAYERNORM_CLS = _Af2LayerNorm
    return _AF2_LAYERNORM_CLS


def _layer_norm(axis=-1, name: str = "layer_norm"):
    ln_cls = _get_af2_layer_norm_cls()
    return ln_cls(axis=axis, create_scale=True, create_offset=True, name=name, eps=1e-5)


def _get_initializer_scale(initializer_name: str, input_shape):
    import haiku as hk

    scale = 1.0
    for channel_dim in input_shape:
        scale /= float(channel_dim)
    if initializer_name == "relu":
        scale *= 2.0
    elif initializer_name == "zeros":
        return hk.initializers.Constant(0.0)
    elif initializer_name not in ("linear",):
        return hk.initializers.VarianceScaling(1.0, "fan_in", "truncated_normal")
    stddev = math.sqrt(scale) / 0.87962566103423978
    return hk.initializers.TruncatedNormal(mean=0.0, stddev=stddev)


def _linear_params(name: str, in_dim: int, out_dim: int, dtype, initializer: str = "linear", bias_init: float = 0.0):
    import haiku as hk

    with hk.experimental.name_scope(name):
        w_init = _get_initializer_scale(initializer, (in_dim,))
        w = hk.get_parameter("weights", (in_dim, out_dim), dtype, w_init)
        b = hk.get_parameter("bias", (out_dim,), dtype, hk.initializers.Constant(bias_init))
    return w, b


def _env_disabled(name: str) -> bool:
    return is_metal_disabled() or get_metal_env(name, default="1").strip().lower() in _FALSE_VALUES


def _find_loaded_dylib(substring: bytes, env_override: str | None = None) -> str | None:
    """Return the path of a dyld-loaded library matching `env_override` or `substring`."""
    override_real = None
    if env_override:
        override = os.environ.get(env_override, "").strip()
        if override and os.path.isfile(override):
            override_real = os.path.realpath(override)
    try:
        proc = ctypes.CDLL(None)
        img_count = proc._dyld_image_count
        img_count.restype = ctypes.c_uint32
        img_name = proc._dyld_get_image_name
        img_name.argtypes = [ctypes.c_uint32]
        img_name.restype = ctypes.c_char_p
        fallback = None
        for i in range(img_count()):
            raw = img_name(i)
            if not raw:
                continue
            decoded = os.fsdecode(raw)
            if override_real is not None and os.path.realpath(decoded) == override_real:
                return decoded
            if fallback is None and substring in raw:
                fallback = decoded
        return fallback
    except (AttributeError, OSError):
        return None


def metal_plugin_capabilities() -> int:
    """Return FBC kernel capability bitmask from the loaded MetalJAX plugin."""
    global _PLUGIN_FBC_CAPS
    if _PLUGIN_FBC_CAPS is not None:
        return _PLUGIN_FBC_CAPS
    if not is_metal_backend():
        _PLUGIN_FBC_CAPS = 0
        return 0
    _ensure_jax()
    # Ensure Metal PJRT client is initialized so libmetal_pjrt_native.dylib is loaded.
    try:
        jax.devices()
    except Exception:
        _PLUGIN_FBC_CAPS = 0
        return 0
    plugin_path = _find_loaded_dylib(b"libmetal_pjrt_native.dylib", env_override="METALJAX_PLUGIN_PATH")
    if plugin_path and os.path.isfile(plugin_path):
        try:
            lib = ctypes.CDLL(plugin_path)
            abi_fn = getattr(lib, "metaljax_fbc_kernels_abi", None)
            if abi_fn is not None:
                abi_fn.argtypes = []
                abi_fn.restype = ctypes.c_uint32
                _PLUGIN_FBC_CAPS = int(abi_fn())
                return _PLUGIN_FBC_CAPS
        except OSError:
            pass
    _PLUGIN_FBC_CAPS = 0
    return 0


def metal_plugin_capabilities_v2() -> int:
    """Return 64-bit FBC kernel capability bitmask from metaljax_fbc_kernels_abi_v2().

    Falls back to ``metal_plugin_capabilities()`` when the v2 symbol is absent.
    """
    global _PLUGIN_FBC_CAPS_V2
    if _PLUGIN_FBC_CAPS_V2 is not None:
        return _PLUGIN_FBC_CAPS_V2
    if not is_metal_backend():
        _PLUGIN_FBC_CAPS_V2 = 0
        return 0
    _ensure_jax()
    try:
        jax.devices()
    except Exception:
        _PLUGIN_FBC_CAPS_V2 = 0
        return 0
    plugin_path = _find_loaded_dylib(b"libmetal_pjrt_native.dylib", env_override="METALJAX_PLUGIN_PATH")
    if plugin_path and os.path.isfile(plugin_path):
        try:
            lib = ctypes.CDLL(plugin_path)
            abi_v2_fn = getattr(lib, "metaljax_fbc_kernels_abi_v2", None)
            if abi_v2_fn is not None:
                abi_v2_fn.argtypes = []
                abi_v2_fn.restype = ctypes.c_uint64
                _PLUGIN_FBC_CAPS_V2 = int(abi_v2_fn())
                return _PLUGIN_FBC_CAPS_V2
        except OSError:
            pass
    _PLUGIN_FBC_CAPS_V2 = int(metal_plugin_capabilities())
    return _PLUGIN_FBC_CAPS_V2


def enable_metal_jax_persistent_cache() -> bool:
    """Allow JAX persistent compilation cache on Metal when ``CAP_M7_LOWERCACHE`` is set.

    JAX 0.11.2 hardcodes ``supported_platforms = ["tpu", "gpu", "cpu", "neuron"]``
    in ``jax._src.compilation_cache.is_cache_used`` and omits ``"metal"``, so the
    persistent cache silently writes 0 files even when the plugin implements
    ``SerializeExecutable`` / ``LoadSerializedExecutable``.

    Idempotent, gated on Metal + ``CAP_M7_LOWERCACHE`` + ``TC2_METAL_LOWERCACHE != "0"``,
    and delegates all non-Metal backends untouched to the original function.
    """
    if _env_disabled("TC2_METAL_LOWERCACHE"):
        return False
    if not is_metal_backend():
        return False
    if not (metal_plugin_capabilities_v2() & CAP_M7_LOWERCACHE):
        return False
    try:
        from jax._src import compilation_cache as _cc
    except Exception:
        return False
    orig = getattr(_cc, "_tc2_orig_is_cache_used", None)
    if orig is None:
        orig = _cc.is_cache_used
        _cc._tc2_orig_is_cache_used = orig
    # Clear a premature False decision cached before this wrapper was installed.
    mutex = getattr(_cc, "_cache_initialized_mutex", None)
    if getattr(_cc, "_cache_checked", False) and not getattr(_cc, "_cache_used", False):
        if mutex is not None:
            with mutex:
                if getattr(_cc, "_cache_checked", False) and not getattr(_cc, "_cache_used", False):
                    _cc._cache_checked = False
                    _cc._cache_used = False
        else:
            _cc._cache_checked = False
            _cc._cache_used = False
    if not getattr(_cc.is_cache_used, "_tc2_metal_cache_wrapper", False):
        def _tc2_is_cache_used(backend) -> bool:
            plat = str(getattr(backend, "platform", "") or "").lower()
            if plat != "metal":
                return orig(backend)
            if _env_disabled("TC2_METAL_LOWERCACHE"):
                return False
            is_enabled_fn = getattr(_cc, "_is_cache_enabled", None)
            if callable(is_enabled_fn) and not is_enabled_fn():
                return False
            if not getattr(backend, "supports_executable_serialization", True):
                return False
            return True

        _tc2_is_cache_used._tc2_metal_cache_wrapper = True
        _cc.is_cache_used = _tc2_is_cache_used
    return True


def _maybe_auto_enable_metal_persistent_cache() -> None:
    if not os.environ.get("JAX_COMPILATION_CACHE_DIR", "").strip():
        return
    if _env_disabled("TC2_METAL_LOWERCACHE"):
        return
    if not _apple.metal_requested():
        return
    enable_metal_jax_persistent_cache()


def metal_plugin_identity() -> dict:
    """Return provenance metadata for the active MetalJAX native plugin."""
    _ensure_jax()
    try:
        version = importlib.metadata.version("metaljax")
    except Exception:
        version = "unknown"
    path = _find_loaded_dylib(b"libmetal_pjrt_native.dylib", env_override="METALJAX_PLUGIN_PATH")
    digest = None
    if path and os.path.isfile(path):
        try:
            with open(path, "rb") as fh:
                digest = hashlib.file_digest(fh, "sha256").hexdigest()
        except OSError:
            pass
    device_kind = None
    if is_metal_backend():
        try:
            device_kind = getattr(jax.devices()[0], "device_kind", None)
        except Exception:
            pass
    return {
        "version": version,
        "device_kind": device_kind,
        "path": path,
        "sha256": digest,
        "caps": hex(metal_plugin_capabilities()),
    }


def metal_plugin_has_portable() -> bool:
    return caps_has_portable(metal_plugin_capabilities())


def metal_plugin_has_r2_portable() -> bool:
    return caps_has_r2_portable(metal_plugin_capabilities())


def metal_plugin_has_nax() -> bool:
    return caps_has_nax(metal_plugin_capabilities())


def metal_plugin_has_r2_nax() -> bool:
    return caps_has_r2_nax(metal_plugin_capabilities())


def metal_plugin_has_simdgroup_flash() -> bool:
    return caps_has_simdgroup_flash(metal_plugin_capabilities())


def metal_plugin_has_r2_simdgroup_flash() -> bool:
    return caps_has_r2_simdgroup_flash(metal_plugin_capabilities())


def metal_plugin_has_o2_dbias() -> bool:
    return caps_has_o2_dbias(metal_plugin_capabilities())


def metal_plugin_has_native_batched_ffi() -> bool:
    return caps_has_native_batched_ffi(metal_plugin_capabilities())


def metal_plugin_has_super_kernels() -> bool:
    return caps_has_super_kernels(metal_plugin_capabilities())


def metal_plugin_has_wave5_kernels() -> bool:
    return caps_has_wave5_kernels(metal_plugin_capabilities())


def metal_plugin_has_tri_mul_v2() -> bool:
    return caps_has_tri_mul_v2(metal_plugin_capabilities())


def metal_plugin_has_flash_kv_only() -> bool:
    return caps_has_flash_kv_only(metal_plugin_capabilities())


def has_triattn_out_post() -> bool:
    return caps_has_triattn_out_post(metal_plugin_capabilities())


def has_ipa_pair_ln_bias() -> bool:
    return caps_has_ipa_pair_ln_bias(metal_plugin_capabilities())


ENV_TRIMUL_V2 = "TC2_METAL_TRIMUL_V2"
_FLASH_KV_ONLY_AUTO_MIN_N = 320


def flash_kv_only_mode() -> str:
    """Return tri-state TC2_METAL_FLASH_KV_ONLY setting: 'auto' (default), '1', or '0'."""
    return parse_mode_env(ENV_FLASH_KV_ONLY, default="auto")


def flash_kv_only_enabled(
    *,
    caps: int | None = None,
    seq_len: int = _FLASH_KV_ONLY_AUTO_MIN_N,
    c_in: int = 128,
    num_head: int = 4,
    head_dim: int = 32,
    gating: bool = True,
    self_attn: bool = True,
    dtype_is_bf16: bool = True,
    family: str | None = "nax",
    mode: str | None = None,
    fast_kernels: bool = True,
) -> bool:
    """Enable hybrid KV-only Flash TriAttn fwd-only nosave when caps & 0x20000.

    On M5 Max (D=32, H=4, C=128), KV-only nosave wins +7.7% to +9.7% on N >= 320
    (and saves 50% QKVG projection DRAM). In 'auto' mode, differentiated fwd+bwd
    stays on QKVG (zero regression); explicit TC2_METAL_FLASH_KV_ONLY=1 also
    routes differentiated grad steps through KvOnlyFwd + QkvFusedGateBwd.
    """
    if not is_metal_backend() or not fast_kernels or _env_disabled("BC2_FAST_KERNELS"):
        return False
    eff_mode = flash_kv_only_mode() if mode is None else mode
    if eff_mode == "0":
        return False
    eff_caps = metal_plugin_capabilities() if caps is None else int(caps)
    if not (
        caps_has_flash_kv_only(eff_caps)
        and family == "nax"
        and bool(dtype_is_bf16)
        and bool(gating)
        and bool(self_attn)
        and int(head_dim) in (16, 32)
        and int(num_head) > 0
        and int(c_in) > 0
    ):
        return False
    min_n = _FLASH_KV_ONLY_AUTO_MIN_N if eff_mode == "auto" else 16
    return int(seq_len) >= min_n


def tri_mul_v2_mode() -> str:
    """Return tri-state TC2_METAL_TRIMUL_V2 setting: 'auto' (default), '1', or '0'."""
    return parse_mode_env(ENV_TRIMUL_V2, default="auto")


def tri_mul_v2_enabled(
    *,
    caps: int | None = None,
    seq_len: int = 64,
    c_in: int = 128,
    c_mid: int = 128,
    dtype_is_bf16: bool = True,
    tm_impl: str | None = None,
) -> bool:
    """Enable zero-pg/dpg TriMulV2 (C in {64,128}, C_in in {64,128}, nosave) when caps & 0x1000."""
    if not is_metal_backend() or _env_disabled("BC2_FAST_KERNELS"):
        return False
    if tri_mul_v2_mode() == "0":
        return False
    if parse_mode_env("TC2_METAL_TRIMUL_FUSED_LN", default="auto") == "0":
        return False
    if tm_impl is not None and tm_impl not in ("metal_pg4_ln", "metal_pg4"):
        return False
    eff = metal_plugin_capabilities() if caps is None else int(caps)
    return (
        caps_has_tri_mul_v2(eff)
        and bool(dtype_is_bf16)
        and int(seq_len) >= 64
        and int(c_in) in (64, 128)
        and int(c_mid) in (64, 128)
    )


def evo_post_op_mode() -> str:
    """Return tri-state TC2_METAL_EVO_POST_OP setting: 'auto' (default), '1', or '0'."""
    return parse_mode_env(ENV_EVO_POST_OP, default="auto")


def evo_post_op_enabled(*, caps: int | None = None) -> bool:
    """Enable fused EvoPostOp (drop_res_add, gate_drop_res_add, fused_res_ln) when caps & 0x200."""
    if not is_metal_backend() or _env_disabled("BC2_FAST_KERNELS"):
        return False
    if evo_post_op_mode() == "0":
        return False
    eff = metal_plugin_capabilities() if caps is None else int(caps)
    return caps_has_wave5_kernels(eff)


def clear_metal_cache() -> None:
    """Release unreferenced freed MLX allocator pool buffers without touching live arrays."""
    if not is_metal_backend():
        return
    from . import _metal_memory_policy as mem_policy

    mem_policy.clear_metal_cache()


def _active_metal_device_key() -> str:
    _ensure_jax()
    try:
        d0 = jax.devices()[0]
        return f"{getattr(d0, 'device_kind', 'metal')}:{getattr(d0, 'id', 0)}"
    except Exception:
        return "metal:0"


def _is_threefry_registered() -> bool:
    if _THREEFRY_REGISTERED:
        return True
    try:
        from jax._src.random import threefry2x32 as tf
        return bool(getattr(tf, "_tc2_metal_threefry_registered", False))
    except Exception:
        return False


def enable_metal_threefry(fast_kernels: bool = True) -> bool:
    """Register bit-exact 1-dispatch metal_threefry2x32_ffi lowering on Metal.

    Evaluated against the master `fast_kernels` switch BEFORE first RNG lowering.
    """
    global _THREEFRY_REGISTERED
    enable_metal_jax_persistent_cache()
    _ensure_jax()
    if not fast_kernels or _env_disabled("BC2_FAST_KERNELS") or _env_disabled("BC2_METAL_THREEFRY"):
        return False
    if not metal_plugin_has_portable():
        return False
    try:
        from jax._src.interpreters import mlir
        from jax._src.random import threefry2x32 as tf

        if getattr(tf, "_tc2_metal_threefry_registered", False):
            _THREEFRY_REGISTERED = True
            return True
        jax.config.update("jax_threefry_gpu_kernel_lowering", True)
        mlir.register_lowering(
            tf.threefry2x32_p,
            partial(tf._threefry2x32_gpu_lowering_rule, target_name_prefix="metal"),
            platform="metal",
            inline=False,
        )
        tf._tc2_metal_threefry_registered = True
        _THREEFRY_REGISTERED = True
        return True
    except Exception as exc:
        warnings.warn(
            f"Metal 1-dispatch Threefry registration unavailable ({exc!r}); using stock JAX Threefry.",
            RuntimeWarning,
        )
        return False


def metal_collective_softness_supported() -> bool:
    """Probe whether `collective_softness` QR/inv + grad executes on the active Metal plugin."""
    if not is_metal_backend():
        return True
    _ensure_jax()
    dev_key = _active_metal_device_key()
    if dev_key in _COLLECTIVE_SOFTNESS_CACHE:
        return _COLLECTIVE_SOFTNESS_CACHE[dev_key]
    try:
        def elastic_network_covariance(coords, mask, cutoff, ridge):
            diff = coords[:, None, :] - coords[None, :, :]
            d2 = jnp.sum(jnp.square(diff), axis=-1)
            pair_m = mask[:, None] * mask[None, :]
            adj = jnp.where((d2 <= cutoff * cutoff) & (d2 > 0.0), pair_m, 0.0)
            lap = jnp.diag(jnp.sum(adj, axis=-1)) - adj + ridge * jnp.eye(coords.shape[0], dtype=coords.dtype)
            return jnp.linalg.inv(lap)

        with jax.ensure_compile_time_eval():
            coords = jax.random.normal(jax.random.PRNGKey(0), (6, 3), dtype=jnp.float32) * 3.0
            mask = jnp.ones((6,), dtype=jnp.float32)

            def _probe(x):
                cov = elastic_network_covariance(x, mask, 8.0, 0.01)
                return jnp.sum(jnp.square(cov))

            val, grad = jax.jit(jax.value_and_grad(_probe))(coords)
            val.block_until_ready()
            grad.block_until_ready()
            ok = bool(jnp.isfinite(val) and jnp.all(jnp.isfinite(grad)))
    except Exception:
        ok = False
    _COLLECTIVE_SOFTNESS_CACHE[dev_key] = ok
    return ok


def nax_flash_attn_available() -> bool:
    """Return True only when Metal NAX flash attention is enabled, supported, and verified."""
    if not is_metal_backend() or _env_disabled("BC2_FAST_KERNELS"):
        return False
    if parse_mode_env(ENV_FLASH, legacy_disable_env=LEGACY_FLASH) == "0":
        return False
    if not metal_plugin_has_nax():
        return False
    use_qkvg = (
        metal_plugin_has_r2_nax()
        and parse_mode_env(ENV_QKVG, legacy_disable_env=LEGACY_QKVG) != "0"
    )
    if _verify_flash_attn("nax", 32, use_qkvg):
        return True
    return use_qkvg and _verify_flash_attn("nax", 32, False)


_SUBBATCH_RESIDUE_THRESHOLD = 384
_BYTES_PER_GIB = 1 << 30

# Calibrated from Apple Silicon unified-memory ceilings (total RAM - governor reserve)
# and empirical M5 Max fbc4 flash footprints (remat=True).
# Reserve: 8 GiB (<64 GB RAM) or 16 GiB (>=64 GB RAM).
METAL_GRAD_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (28.0, 448),   # 36 GB Mac (N=406 ~19 GiB)
    (40.0, 512),   # 48 GB Mac (N=512 ~28 GiB)
    (48.0, 640),   # 64 GB Mac (N=640 ~39 GiB)
    (68.0, 768),   # 84-96 GB Mac (N=768 ~52 GiB)
    (96.0, 1024),  # 128 GB Mac (N=1024 ~82 GiB on fbc4)
    (144.0, 1280), # 192+ GB Mac (128 GB grad=1280 via TC2_METAL_UNCHUNKED_GRAD_MAX=1280)
)
# fbc6+ (caps & 0x40, O(N^2) dBias) live-budget tiers calibrated from M5 Max ri_phys peaks
# (640: 23.8 GiB, 768: 27.5 GiB, 896: 36.5 GiB, 1024: 38.5 GiB, 1280: 61.0 GiB).
METAL_GRAD_UNCHUNKED_TIERS_FBC6_GIB: tuple[tuple[float, int], ...] = (
    (0.0, 384),
    (18.0, 448),
    (24.0, 512),
    (32.0, 640),
    (40.0, 768),
    (48.0, 896),
    (52.0, 1024),
    (72.0, 1280),
)
# Forward-only validation has no backward tape or dBpart buffer (e.g. N=192 is 2.1 GiB).
METAL_VAL_UNCHUNKED_TIERS_GIB: tuple[tuple[float, int], ...] = (
    (16.0, 512),   # 24 GB Mac (16 GiB ceiling)
    (24.0, 640),   # 32 GB Mac (24 GiB ceiling)
    (40.0, 768),   # 48 GB Mac (40 GiB ceiling)
    (48.0, 1024),  # 64 GB Mac (48 GiB ceiling)
    (72.0, 1152),  # 96 GB Mac (80 GiB ceiling)
    (96.0, 1280),  # 128+ GB Mac (112+ GiB ceiling)
)
# fbc6+ forward-only val peaks: 640: 8.8 GiB, 1024: 10.9 GiB, 1280: 12.8 GiB.
METAL_VAL_UNCHUNKED_TIERS_FBC6_GIB: tuple[tuple[float, int], ...] = (
    (0.0, 512),
    (12.0, 640),
    (16.0, 896),
    (20.0, 1024),
    (24.0, 1280),
)


def metal_unchunked_max_len(
    fast_kernels: bool = True,
    *,
    is_inference: bool = False,
    ceiling_gib: float | None = None,
) -> int:
    """Return unchunked residue ceiling on Metal (single source of truth for grad vs. val tiers)."""
    role_env = "TC2_METAL_UNCHUNKED_VAL_MAX" if is_inference else "TC2_METAL_UNCHUNKED_GRAD_MAX"
    for env_name in (role_env, "BC2_METAL_MAX_UNCHUNKED_LEN"):
        override = os.environ.get(env_name, "").strip()
        if override:
            try:
                return max(_SUBBATCH_RESIDUE_THRESHOLD, int(override))
            except ValueError:
                pass
    if not (fast_kernels and nax_flash_attn_available()):
        return _SUBBATCH_RESIDUE_THRESHOLD
    if ceiling_gib is None:
        candidates = [b for b in (_apple.system_memory_ceiling_bytes(), _apple.memory_budget_bytes()) if b]
        if not candidates:
            return _SUBBATCH_RESIDUE_THRESHOLD
        budget_gib = float(min(candidates)) / float(_BYTES_PER_GIB)
    else:
        budget_gib = float(ceiling_gib)
    if budget_gib <= 0.0:
        return _SUBBATCH_RESIDUE_THRESHOLD
    has_o2_dbias = metal_plugin_has_o2_dbias()
    if is_inference:
        tiers = METAL_VAL_UNCHUNKED_TIERS_FBC6_GIB if has_o2_dbias else METAL_VAL_UNCHUNKED_TIERS_GIB
    elif has_o2_dbias:
        tiers = METAL_GRAD_UNCHUNKED_TIERS_FBC6_GIB
    else:
        tiers = METAL_GRAD_UNCHUNKED_TIERS_GIB
    cap = _SUBBATCH_RESIDUE_THRESHOLD
    for min_gib, max_len in tiers:
        if budget_gib >= min_gib:
            cap = max_len
    return cap


# ---------------------------------------------------------------------------
# FFI custom-VJP primitives (matching metaljax 0.11.9+fbc4 ABI)
# ---------------------------------------------------------------------------

def _metal_flash_tri_attn_impl(q, k, v, mask, nonbatched_bias):
    _ensure_jax()
    m = mask.astype(q.dtype)
    b = nonbatched_bias.astype(q.dtype)
    y, _ = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_fwd",
        (
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct((q.shape[0], q.shape[2], q.shape[1], 2), jnp.float32),
        ),
        vmap_method="sequential",
    )(q, k, v, m, b)
    return y


def _flash_tri_attn_fwd(q, k, v, mask, nonbatched_bias):
    _ensure_jax()
    m = mask.astype(q.dtype)
    b = nonbatched_bias.astype(q.dtype)
    y, lse = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_fwd",
        (
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct((q.shape[0], q.shape[2], q.shape[1], 2), jnp.float32),
        ),
        vmap_method="sequential",
    )(q, k, v, m, b)
    return y, (q, k, v, y, lse, mask, nonbatched_bias)


def _flash_tri_attn_bwd(res, g):
    _ensure_jax()
    q, k, v, y, lse, mask, nonbatched_bias = res
    m = mask.astype(q.dtype)
    b = nonbatched_bias.astype(q.dtype)
    dq, dk, dv, db = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_bwd",
        (
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(k.shape, k.dtype),
            jax.ShapeDtypeStruct(v.shape, v.dtype),
            jax.ShapeDtypeStruct(b.shape, b.dtype),
        ),
        vmap_method="sequential",
    )(q, k, v, y, lse, g.astype(q.dtype), m, b)
    return dq, dk, dv, jnp.zeros_like(mask), db.astype(nonbatched_bias.dtype)


# Lazy-registered via _ensure_lazy_ops(): _metal_flash_tri_attn


def _metal_flash_tri_attn_qkvg_impl(qkvg, gb, mask, nonbatched_bias):
    _ensure_jax()
    m = mask.astype(qkvg.dtype)
    b = nonbatched_bias.astype(qkvg.dtype)
    gb_b = gb.astype(qkvg.dtype)
    bsz, nlen, _, nhead, hd = qkvg.shape
    y, _ = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_qkvg_fwd",
        (
            jax.ShapeDtypeStruct((bsz, nlen, nhead, hd), qkvg.dtype),
            jax.ShapeDtypeStruct((bsz, nhead, nlen, 2), jnp.float32),
        ),
        vmap_method="sequential",
    )(qkvg, gb_b, m, b)
    return y


def _flash_tri_attn_qkvg_fwd(qkvg, gb, mask, nonbatched_bias):
    _ensure_jax()
    m = mask.astype(qkvg.dtype)
    b = nonbatched_bias.astype(qkvg.dtype)
    gb_b = gb.astype(qkvg.dtype)
    bsz, nlen, _, nhead, hd = qkvg.shape
    y, lse = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_qkvg_fwd",
        (
            jax.ShapeDtypeStruct((bsz, nlen, nhead, hd), qkvg.dtype),
            jax.ShapeDtypeStruct((bsz, nhead, nlen, 2), jnp.float32),
        ),
        vmap_method="sequential",
    )(qkvg, gb_b, m, b)
    return y, (qkvg, gb, gb_b, y, lse, mask, nonbatched_bias)


def _flash_tri_attn_qkvg_bwd(res, g_out):
    _ensure_jax()
    qkvg, gb, gb_b, y, lse, mask, nonbatched_bias = res
    m = mask.astype(qkvg.dtype)
    b = nonbatched_bias.astype(qkvg.dtype)
    dqkvg, db = jax.ffi.ffi_call(
        "metaljax_flash_tri_attn_qkvg_bwd",
        (
            jax.ShapeDtypeStruct(qkvg.shape, qkvg.dtype),
            jax.ShapeDtypeStruct(b.shape, b.dtype),
        ),
        vmap_method="sequential",
    )(qkvg, gb_b, y, lse, g_out.astype(qkvg.dtype), m, b)
    dgb = jnp.sum(dqkvg[:, :, 3, :, :], axis=(0, 1), dtype=jnp.float32).astype(gb.dtype)
    return dqkvg, dgb, jnp.zeros_like(mask), db.astype(nonbatched_bias.dtype)


# Lazy-registered via _ensure_lazy_ops(): _metal_flash_tri_attn_qkvg


def _find_mlx_dylib_path() -> str | None:
    """Locate vendored libmlx_metaljax.dylib (loaded or sibling to libmetal_pjrt_native.dylib)."""
    loaded = _find_loaded_dylib(b"libmlx_metaljax.dylib")
    if loaded and os.path.isfile(loaded):
        return loaded
    plugin_path = _find_loaded_dylib(b"libmetal_pjrt_native.dylib", env_override="METALJAX_PLUGIN_PATH")
    if not plugin_path:
        try:
            from . import _metal_memory_policy as mem_policy

            plugin_path = mem_policy.find_metal_plugin_dylib()
        except Exception:
            plugin_path = None
    if plugin_path:
        plugin_dir = os.path.dirname(plugin_path)
        for cand in (
            os.path.join(plugin_dir, "libmlx_metaljax.dylib"),
            os.path.join(plugin_dir, "lib", "libmlx_metaljax.dylib"),
            os.path.join(os.path.dirname(plugin_dir), "libmlx_metaljax.dylib"),
        ):
            if os.path.isfile(cand):
                return cand
    return None


def _mlx_dylib_sha256() -> str:
    """Return SHA-256 hex digest for libmlx_metaljax.dylib, or empty string if absent."""
    mlx_path = _find_mlx_dylib_path()
    if not mlx_path or not os.path.isfile(mlx_path):
        return ""
    try:
        from . import _metal_memory_policy as mem_policy

        cached = getattr(mem_policy, "_file_sha256_cached", None)
        if callable(cached):
            digest = cached(mlx_path)
            if digest:
                return str(digest)
    except Exception:
        pass
    try:
        with open(mlx_path, "rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    except OSError:
        return ""


def _selftest_kernel_env_fingerprint() -> str:
    parts = [f"{name}={os.environ.get(name, '').strip().lower()}" for name in _SELFTEST_KERNEL_ENV_VARS]
    return "|".join(parts)


def _selftest_disk_key(dev_key: str, family: str, d_head: int, use_qkvg: bool) -> dict[str, str]:
    from . import _metal_memory_policy as mem_policy

    ident = metal_plugin_identity()
    pol_ident = mem_policy.metal_plugin_identity(caps=ident.get("caps"))
    plugin_sha = ident.get("sha256") or pol_ident.get("dylib_sha256")
    caps_hex = ident.get("caps") if ident.get("caps") is not None else pol_ident.get("caps")
    chip = pol_ident.get("chip") or ident.get("device_kind") or dev_key
    macos_version = pol_ident.get("macos_version")
    mlx_sha = _mlx_dylib_sha256()
    env_fp = _selftest_kernel_env_fingerprint()
    variant = (
        f"{family}:d{int(d_head)}:qkvg{int(bool(use_qkvg))}"
        f":st={_SELFTEST_SCHEMA_TAG}:mlx={mlx_sha}:{env_fp}"
    )
    return mem_policy.make_metal_selftest_cache_key(
        plugin_dylib_sha256=plugin_sha,
        caps_hex=caps_hex,
        chip_name=chip,
        macos_version=macos_version,
        variant=variant,
    )


def _run_flash_selftest_case(
    bsz: int,
    nlen: int,
    nhead: int,
    d_head: int,
    use_qkvg: bool,
    *,
    cos_fn,
) -> bool:
    """Run one Flash Attention fwd+bwd parity & dead-row leakage check."""
    _ensure_jax()
    mask = jnp.zeros((bsz, 1, 1, nlen), jnp.float32).at[bsz - 1, :, :, :].set(-1e9)
    bias = jax.random.normal(jax.random.PRNGKey(3 + nlen), (nhead, nlen, nlen), jnp.bfloat16) * 0.1
    live = bsz - 1
    if not use_qkvg:
        seed = (0 if d_head == 32 else 6) + nlen
        q = jax.random.normal(jax.random.PRNGKey(seed), (bsz, nlen, nhead, d_head), jnp.bfloat16) * 0.2
        k = jax.random.normal(jax.random.PRNGKey(seed + 1), (bsz, nlen, nhead, d_head), jnp.bfloat16) * 0.2
        v = jax.random.normal(jax.random.PRNGKey(seed + 2), (bsz, nlen, nhead, d_head), jnp.bfloat16) * 0.2
        cot_base = jax.random.normal(jax.random.PRNGKey(seed + 9), (bsz, nlen, nhead, d_head), jnp.float32) * 0.5

        def _guarded_base(qq, bb):
            has_valid = jnp.any(mask > -1e4, axis=-1, keepdims=True)
            safe_mask = jnp.where(has_valid, mask, jnp.full_like(mask, -1e9).at[..., 0].set(0.0))
            out = _metal_flash_tri_attn(qq, k, v, safe_mask, bb)
            out = jnp.where(has_valid.reshape((-1, 1, 1, 1)), out, jnp.zeros((), dtype=out.dtype))
            return jnp.sum(out.astype(jnp.float32) * cot_base)

        def _ref_base(qq, bb):
            logits = jnp.clip(
                jnp.einsum("bqhc,bkhc->bhqk", qq[:live].astype(jnp.float32), k[:live].astype(jnp.float32))
                + bb.astype(jnp.float32),
                -1e8,
                1e8,
            )
            ref_out = jnp.einsum("bhqk,bkhc->bqhc", jax.nn.softmax(logits, axis=-1), v[:live].astype(jnp.float32))
            return jnp.sum(ref_out * cot_base[:live])

        y, (gq, gb_grad) = jax.jit(jax.value_and_grad(_guarded_base, argnums=(0, 1)))(q, bias)
        ref_y, (ref_gq, ref_gb) = jax.jit(jax.value_and_grad(_ref_base, argnums=(0, 1)))(q, bias)
        y_val, ref_val = float(y), float(ref_y)
        return (
            bool(jnp.isfinite(y))
            and bool(jnp.all(jnp.isfinite(gq)))
            and bool(jnp.all(jnp.isfinite(gb_grad)))
            and float(jnp.max(jnp.abs(gq[live:]))) == 0.0
            and abs(y_val - ref_val) <= max(1e-2, 5e-2 * abs(ref_val))
            and cos_fn(gq[:live], ref_gq[:live]) > 0.995
            and cos_fn(gb_grad, ref_gb) > 0.995
        )

    seed = (4 if d_head == 16 else 5) + nlen
    qkvg = jax.random.normal(jax.random.PRNGKey(seed), (bsz, nlen, 4, nhead, d_head), jnp.bfloat16) * 0.2
    gb = jnp.ones((nhead, d_head), jnp.bfloat16)
    cot_q = jax.random.normal(jax.random.PRNGKey(seed + 20), (bsz, nlen, nhead, d_head), jnp.float32) * 0.5

    def _guarded_qkvg(x, bb):
        has_valid = jnp.any(mask > -1e4, axis=-1, keepdims=True)
        safe_mask = jnp.where(has_valid, mask, jnp.full_like(mask, -1e9).at[..., 0].set(0.0))
        out = _metal_flash_tri_attn_qkvg(x, gb, safe_mask, bb)
        out = jnp.where(has_valid.reshape((-1, 1, 1, 1)), out, jnp.zeros((), dtype=out.dtype))
        return jnp.sum(out.astype(jnp.float32) * cot_q)

    def _ref_qkvg_loss(x, bb):
        xf = x[:live].astype(jnp.float32)
        qf, kf, vf, gf = xf[:, :, 0], xf[:, :, 1], xf[:, :, 2], xf[:, :, 3]
        lg = jnp.clip(jnp.einsum("bqhc,bkhc->bhqk", qf, kf) + bb.astype(jnp.float32), -1e8, 1e8)
        ao = jnp.einsum("bhqk,bkhc->bqhc", jax.nn.softmax(lg, axis=-1), vf)
        yg = ao * jax.nn.sigmoid(gf + gb.astype(jnp.float32))
        return jnp.sum(yg * cot_q[:live])

    y2, (g2, gb2) = jax.jit(jax.value_and_grad(_guarded_qkvg, argnums=(0, 1)))(qkvg, bias)
    ref_y2, (ref_g2, ref_gb2) = jax.jit(jax.value_and_grad(_ref_qkvg_loss, argnums=(0, 1)))(qkvg, bias)
    y2_val, ref_y2_val = float(y2), float(ref_y2)
    return (
        bool(jnp.isfinite(y2))
        and bool(jnp.all(jnp.isfinite(g2)))
        and bool(jnp.all(jnp.isfinite(gb2)))
        and float(jnp.max(jnp.abs(g2[live:]))) == 0.0
        and abs(y2_val - ref_y2_val) <= max(1e-2, 5e-2 * abs(ref_y2_val))
        and cos_fn(g2[:live], ref_g2[:live]) > 0.995
        and cos_fn(gb2, ref_gb2) > 0.995
    )


def _verify_flash_attn(family: str, d_head: int, use_qkvg: bool) -> bool:
    """Synchronous Flash Attention self-test per (device, family, head_dim, qkvg, variant)."""
    _ensure_jax()
    _ensure_lazy_ops()
    dev_key = _active_metal_device_key()
    env_fp = _selftest_kernel_env_fingerprint()
    cache_key = (dev_key, str(family), int(d_head), bool(use_qkvg), _SELFTEST_SCHEMA_TAG, env_fp)
    if cache_key in _FLASH_SELFTEST_CACHE:
        return _FLASH_SELFTEST_CACHE[cache_key]

    disk_key = _selftest_disk_key(dev_key, str(family), int(d_head), bool(use_qkvg))
    cached = load_cached_selftest(disk_key)
    if cached is True:
        _FLASH_SELFTEST_CACHE[cache_key] = True
        return True

    def _cos(a, b):
        af = a.astype(jnp.float32).ravel()
        bf = b.astype(jnp.float32).ravel()
        return float(jnp.dot(af, bf) / (jnp.linalg.norm(af) * jnp.linalg.norm(bf) + 1e-12))

    try:
        with jax.ensure_compile_time_eval():
            ok = all(
                _run_flash_selftest_case(bsz, nlen, nhead, int(d_head), bool(use_qkvg), cos_fn=_cos)
                for bsz, nlen, nhead in _FLASH_SELFTEST_SHAPES
            )

        passed = bool(ok)
        _FLASH_SELFTEST_CACHE[cache_key] = passed
        if passed:
            store_cached_selftest(disk_key, True)
        else:
            warnings.warn(
                f"Metal Flash Attention self-test failed (family={family}, d_head={d_head}, qkvg={use_qkvg}); "
                "falling back for this variant (process-local).",
                RuntimeWarning,
            )
    except Exception as exc:
        warnings.warn(
            f"Metal Flash Attention self-test raised {exc!r} (family={family}, d_head={d_head}, qkvg={use_qkvg}); "
            "falling back for this variant (process-local).",
            RuntimeWarning,
        )
        _FLASH_SELFTEST_CACHE[cache_key] = False
    return _FLASH_SELFTEST_CACHE[cache_key]


def metal_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None, *, role: str | None = None):
    """Metal Flash Triangle Attention (NAX on M5+ or optional fbc5 simdgroup on M1-M4)."""
    if not is_metal_backend():
        return None
    _ensure_lazy_ops()
    if attn_module.global_config.get("attention_backend") == "stock":
        record_kernel_fallback("attention_backend_stock")
        return None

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
    eff_role = role if role is not None else getattr(attn_module, "role", None)
    if eff_role is None:
        eff_role = "msa_row" if bsz == 1 else "tri_attn"
    decision = select_flash_attention_policy(
        caps=metal_plugin_capabilities(),
        batch_size=bsz,
        seq_len=nlen,
        num_head=num_head,
        head_dim=kd,
        gating=bool(attn_module.config.gating),
        self_attn=(q_data is m_data),
        role=eff_role,
    )
    if not decision.enabled or decision.family is None:
        record_kernel_fallback(decision.reason)
        return None

    use_qkvg = decision.use_qkvg
    if not _verify_flash_attn(decision.family, kd, use_qkvg):
        if use_qkvg and _verify_flash_attn(decision.family, kd, False):
            record_kernel_fallback(f"{decision.family}_qkvg_selftest_failed_using_base_d{kd}")
            use_qkvg = False
        else:
            record_kernel_fallback(f"{decision.family}_selftest_failed_d{kd}")
            return None

    import haiku as hk
    glorot_uniform = _glorot_uniform

    q_weights = hk.get_parameter("query_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    k_weights = hk.get_parameter(
        "key_w", shape=(int(m_data.shape[-1]), num_head, kd), dtype=q_data.dtype, init=glorot_uniform()
    )
    v_weights = hk.get_parameter(
        "value_w", shape=(int(m_data.shape[-1]), num_head, vd), dtype=q_data.dtype, init=glorot_uniform()
    )
    init = hk.initializers.Constant(0.0) if attn_module.global_config.zero_init else glorot_uniform()
    # Keep single pre-scaling of q (metaljax NAX kernel assumes q is already scaled).
    q_scale = jnp.asarray(kd ** (-0.5), dtype=q_data.dtype)

    # Guard all-masked rows (e.g. 32-aa padded rows) so LSE is finite and dead rows cannot leak dBias.
    has_valid = jnp.any(bias > -1e4, axis=-1, keepdims=True)  # [B_or_1, 1, 1, 1]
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
        caps = metal_plugin_capabilities()
        kv_mode = flash_kv_only_mode()
        if flash_kv_only_enabled(
            caps=caps,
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
            bwd_mode = "qkv_fg" if kv_mode == "1" else "qkvg"
            kv_op = _get_cached_flash_tri_attn_kv_only_op(num_head, kd, bwd_mode=bwd_mode)
            weighted_avg = kv_op(
                q_data,
                q_weights * q_scale,
                k_weights,
                v_weights,
                gating_weights,
                gating_bias,
                safe_bias,
                nonbatched_bias,
            )
            weighted_avg = jnp.where(row_valid_out, weighted_avg, jnp.zeros((), dtype=weighted_avg.dtype))
            route = f"{decision.family}_kv_only_d{kd}"
        else:
            w_qkvg = jnp.concatenate([q_weights * q_scale, k_weights, v_weights, gating_weights], axis=1).reshape(
                (c_in, 4 * num_head * kd)
            )
            qkvg = jnp.matmul(q_data.reshape((bsz * nlen, c_in)), w_qkvg).reshape((bsz, nlen, 4, num_head, kd))
            qkvg_op = (
                _metal_flash_tri_attn_qkvg_batched
                if native_batched_ffi_available("flash_tri_attn_qkvg")
                else _metal_flash_tri_attn_qkvg
            )
            weighted_avg = qkvg_op(qkvg, gating_bias, safe_bias, nonbatched_bias)
            weighted_avg = jnp.where(row_valid_out, weighted_avg, jnp.zeros((), dtype=weighted_avg.dtype))
            route = f"{decision.family}_qkvg_d{kd}"
    else:
        q = jnp.einsum("bqa,ahc->bqhc", q_data, q_weights * q_scale)
        k = jnp.einsum("bka,ahc->bkhc", m_data, k_weights)
        v = jnp.einsum("bka,ahc->bkhc", m_data, v_weights)
        flash_op = (
            _metal_flash_tri_attn_batched
            if native_batched_ffi_available("flash_tri_attn")
            else _metal_flash_tri_attn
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

    record_kernel_dispatch(route, role=eff_role)

    o_weights = hk.get_parameter(
        "output_w", shape=(num_head, vd, attn_module.output_dim), dtype=q_data.dtype, init=init
    )
    o_bias = hk.get_parameter(
        "output_b", shape=(attn_module.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    return (
        jnp.matmul(
            weighted_avg.reshape((bsz * nlen, num_head * vd)),
            o_weights.reshape((num_head * vd, attn_module.output_dim)),
        )
        + o_bias
    ).reshape((bsz, nlen, attn_module.output_dim))


def _metal_haiku_layernorm_impl(x, scale, offset, eps):
    _ensure_jax()
    y, _ = jax.ffi.ffi_call(
        "metaljax_haiku_ln_fwd",
        (
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(x.shape[:-1] + (2,), jnp.float32),
        ),
        vmap_method="sequential",
    )(x, scale.astype(jnp.float32), offset.astype(jnp.float32), eps.astype(jnp.float32))
    return y


def _haiku_ln_fwd(x, scale, offset, eps):
    _ensure_jax()
    sf = scale.astype(jnp.float32)
    of = offset.astype(jnp.float32)
    ef = eps.astype(jnp.float32)
    y, stats = jax.ffi.ffi_call(
        "metaljax_haiku_ln_fwd",
        (
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(x.shape[:-1] + (2,), jnp.float32),
        ),
        vmap_method="sequential",
    )(x, sf, of, ef)
    return y, (x, sf, scale, offset, eps, stats)


def _haiku_ln_bwd(res, dy):
    _ensure_jax()
    x, sf, scale, offset, eps, stats = res
    dx, dscale, doffset = jax.ffi.ffi_call(
        "metaljax_haiku_ln_bwd",
        (
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(sf.shape, jnp.float32),
            jax.ShapeDtypeStruct(sf.shape, jnp.float32),
        ),
        vmap_method="sequential",
    )(x, sf, stats, dy.astype(x.dtype))
    return dx, dscale.astype(scale.dtype), doffset.astype(offset.dtype), jnp.zeros_like(eps)


# Lazy-registered via _ensure_lazy_ops(): _metal_haiku_layernorm


def _haiku_ln_flag(mod, temp_attr: str, std_attr: str) -> bool:
    """Resolve LayerNorm create_scale/create_offset across AF2 subclasses and stock hk.LayerNorm."""
    if hasattr(mod, temp_attr):
        return bool(getattr(mod, temp_attr))
    return bool(getattr(mod, std_attr, False))


def metal_layernorm_forward(ln_module, x):
    """1-dispatch Metal Haiku LayerNorm fwd+bwd (returns None to fall back to stock)."""
    _ensure_lazy_ops()
    if not is_metal_backend():
        return None
    ln_decision = select_layernorm_policy(caps=metal_plugin_capabilities())
    if not ln_decision.enabled:
        record_kernel_fallback(ln_decision.reason)
        return None
    axis = ln_module.axis
    if isinstance(axis, int):
        axis_ok = axis == -1 or axis == x.ndim - 1
    elif isinstance(axis, (tuple, list)):
        axis_ok = len(axis) == 1 and (axis[0] == -1 or axis[0] == x.ndim - 1)
    else:
        axis_ok = False
    param_axis = getattr(ln_module, "param_axis", None)
    if param_axis is None:
        param_axis_ok = True
    elif isinstance(param_axis, int):
        param_axis_ok = param_axis == -1 or param_axis == x.ndim - 1
    elif isinstance(param_axis, (tuple, list)):
        param_axis_ok = len(param_axis) == 0 or (
            len(param_axis) == 1 and (param_axis[0] == -1 or param_axis[0] == x.ndim - 1)
        )
    else:
        param_axis_ok = False
    create_scale = _haiku_ln_flag(ln_module, "_temp_create_scale", "create_scale")
    create_offset = _haiku_ln_flag(ln_module, "_temp_create_offset", "create_offset")
    if not (
        axis_ok
        and param_axis_ok
        and create_scale
        and create_offset
        and x.ndim >= 1
        and x.dtype in (jnp.bfloat16, jnp.float32)
    ):
        return None

    import haiku as hk

    param_dtype = jnp.float32 if x.dtype == jnp.bfloat16 else x.dtype
    param_shape = (x.shape[-1],)
    scale = hk.get_parameter("scale", param_shape, param_dtype, init=ln_module.scale_init)
    offset = hk.get_parameter("offset", param_shape, param_dtype, init=ln_module.offset_init)
    eps = jnp.asarray([ln_module.eps], dtype=jnp.float32)
    record_kernel_dispatch("haiku_ln")
    ln_op = (
        _metal_haiku_layernorm_batched
        if native_batched_ffi_available("haiku_ln")
        else _metal_haiku_layernorm
    )
    return ln_op(x, scale, offset, eps)


def _make_tri_mul_op(incoming: bool):
    _ensure_jax()
    fwd_name = "metaljax_tri_mul_in_fwd" if incoming else "metaljax_tri_mul_out_fwd"
    bwd_name = "metaljax_tri_mul_in_bwd" if incoming else "metaljax_tri_mul_out_bwd"

    @jax.custom_vjp
    def _op(proj, gate, mask):
        n, _, c2 = proj.shape
        c = c2 // 2
        y, _, _ = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(proj, gate, mask.astype(jnp.bfloat16))
        return y

    def _fwd(proj, gate, mask):
        n, _, c2 = proj.shape
        c = c2 // 2
        mb = mask.astype(jnp.bfloat16)
        y, at, bt = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(proj, gate, mb)
        return y, (proj, gate, mask, at, bt)

    def _bwd(res, dy):
        proj, gate, mask, at, bt = res
        dproj, dgate = jax.ffi.ffi_call(
            bwd_name,
            (
                jax.ShapeDtypeStruct(proj.shape, jnp.bfloat16),
                jax.ShapeDtypeStruct(gate.shape, jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(proj, gate, mask.astype(jnp.bfloat16), at, bt, dy.astype(jnp.bfloat16))
        return dproj, dgate, jnp.zeros_like(mask)

    _op.defvjp(_fwd, _bwd)
    return _op


def _make_tri_mul_pg4_op(incoming: bool):
    _ensure_jax()
    fwd_name = "metaljax_tri_mul_pg4_in_fwd" if incoming else "metaljax_tri_mul_pg4_out_fwd"
    bwd_name = "metaljax_tri_mul_pg4_in_bwd" if incoming else "metaljax_tri_mul_pg4_out_bwd"

    @jax.custom_vjp
    def _op(pg, bias, mask):
        n, _, c4 = pg.shape
        c = c4 // 4
        y, _, _ = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(pg, bias.astype(jnp.bfloat16), mask.astype(jnp.bfloat16))
        return y

    def _fwd(pg, bias, mask):
        n, _, c4 = pg.shape
        c = c4 // 4
        bb = bias.astype(jnp.bfloat16)
        mb = mask.astype(jnp.bfloat16)
        y, at, bt = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(pg, bb, mb)
        return y, (pg, bias, bb, mask, at, bt)

    def _bwd(res, dy):
        pg, bias, bb, mask, at, bt = res
        dpg = jax.ffi.ffi_call(
            bwd_name,
            jax.ShapeDtypeStruct(pg.shape, jnp.bfloat16),
            vmap_method="sequential",
        )(pg, bb, mask.astype(jnp.bfloat16), at, bt, dy.astype(jnp.bfloat16))
        db = jnp.sum(dpg, axis=(0, 1), dtype=jnp.float32).astype(bias.dtype)
        return dpg, db, jnp.zeros_like(mask)

    _op.defvjp(_fwd, _bwd)
    return _op


# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_out
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_in
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_pg4_out
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_pg4_in


def metal_tri_mul_forward(
    tm_module,
    left_act,
    left_mask,
    *,
    pre_delta=None,
    return_updated_act: bool = False,
    fused_gate_post_op=None,
):
    """Zero-copy PG4 Metal TriangleMultiplication supporting fused & unfused layouts.

    Wave 5.1 optional hooks:
      - ``pre_delta``: fuse ``left_act = left_act + pre_delta`` into input LayerNorm
        via ``metal_fused_res_ln`` when ``caps & 0x200`` and ``TC2_METAL_EVO_POST_OP != 0``.
      - ``return_updated_act``: return ``(updated_left_act, delta)`` for chaining
        ``metal_fused_res_ln`` into the next Evoformer pair sub-block.
      - ``fused_gate_post_op``: tuple ``(residual, safe_key, drop_rate, bcast_mode)``
        to fuse ``sigmoid(gate + gate_bias) * (out + out_bias) + dropout + residual``
        in ONE ``metal_fused_gate_drop_res_add`` call (consuming ``safe_key`` ONLY if
        the fused path actually executes).
    """
    if not is_metal_backend():
        return None
    _ensure_lazy_ops()
    c = tm_module.config
    gc = tm_module.global_config
    eq = str(c.equation).replace(" ", "")
    if (
        left_act.dtype != jnp.bfloat16
        or left_act.ndim != 3
        or left_act.shape[0] != left_act.shape[1]
        or left_mask.ndim != 2
        or left_mask.shape != left_act.shape[:2]
        or eq not in ("ikc,jkc->ijc", "kjc,kic->ijc")
    ):
        return None

    n = int(left_act.shape[0])
    c_in = int(left_act.shape[-1])
    c_mid = int(c.num_intermediate_channel)
    caps = metal_plugin_capabilities()
    tm_decision = select_tri_mul_policy(
        caps=caps,
        seq_len=n,
        c_in=c_in,
        c_mid=c_mid,
        fuse_projection_weights=bool(c.fuse_projection_weights),
        dtype_is_bf16=(left_act.dtype == jnp.bfloat16),
    )
    if tm_decision.impl == "stock":
        record_kernel_fallback(tm_decision.reason)
        return None

    import haiku as hk
    # Standalone Haiku helpers replace external AF2/CUDA module imports.

    incoming = eq == "kjc,kic->ijc"
    use_evo_post = evo_post_op_enabled(caps=caps)
    use_pg4_ln = tm_decision.impl == "metal_pg4_ln"
    use_r2 = tm_decision.impl in ("metal_pg4", "metal_pg4_ln")
    use_v2 = tri_mul_v2_enabled(
        caps=caps,
        seq_len=n,
        c_in=c_in,
        c_mid=c_mid,
        dtype_is_bf16=(left_act.dtype == jnp.bfloat16),
        tm_impl=tm_decision.impl,
    )
    updated_left_act = left_act
    norm_name = "left_norm_input" if c.fuse_projection_weights else "layer_norm_input"
    center_name = "center_norm" if c.fuse_projection_weights else "center_layer_norm"
    eps = jnp.asarray([1e-5], dtype=jnp.float32)

    if pre_delta is not None and use_evo_post:
        with hk.experimental.name_scope(norm_name):
            in_scale = hk.get_parameter("scale", (c_in,), jnp.float32, init=hk.initializers.Constant(1.0))
            in_offset = hk.get_parameter("offset", (c_in,), jnp.float32, init=hk.initializers.Constant(0.0))
        updated_left_act, norm_act = metal_fused_res_ln(left_act, pre_delta, in_scale, in_offset, eps)
        record_kernel_dispatch("evo_fused_res_ln")
    else:
        if pre_delta is not None:
            updated_left_act = left_act + pre_delta
        if c.fuse_projection_weights:
            norm_act = _layer_norm(axis=-1, name="left_norm_input")(updated_left_act)
        else:
            norm_act = _layer_norm(axis=[-1], name="layer_norm_input")(updated_left_act)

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
    center_ln_applied = False
    if use_v2:
        with hk.experimental.name_scope(center_name):
            ln_scale = hk.get_parameter(
                "scale", (c_mid,), jnp.float32, init=hk.initializers.Constant(1.0)
            )
            ln_offset = hk.get_parameter(
                "offset", (c_mid,), jnp.float32, init=hk.initializers.Constant(0.0)
            )
        op_v2 = _metal_tri_mul_v2_in_batched if incoming else _metal_tri_mul_v2_out_batched
        act = op_v2(norm_act, left_mask.astype(jnp.bfloat16), w_pg4, b_pg4, ln_scale, ln_offset)
        center_ln_applied = True
        record_kernel_dispatch("tri_mul_v2")
    else:
        pg4_2d = jnp.matmul(left_2d, w_pg4)

        if use_pg4_ln:
            pg4 = pg4_2d.reshape((n, n, 4 * c_mid))
            with hk.experimental.name_scope(center_name):
                ln_scale = hk.get_parameter(
                    "scale", (c_mid,), jnp.float32, init=hk.initializers.Constant(1.0)
                )
                ln_offset = hk.get_parameter(
                    "offset", (c_mid,), jnp.float32, init=hk.initializers.Constant(0.0)
                )
            op_key = "tri_mul_pg4_ln_in" if incoming else "tri_mul_pg4_ln_out"
            if native_batched_ffi_available(op_key):
                op_ln = _metal_tri_mul_pg4_ln_in_batched if incoming else _metal_tri_mul_pg4_ln_out_batched
            else:
                op_ln = _metal_tri_mul_pg4_ln_in if incoming else _metal_tri_mul_pg4_ln_out
            act = op_ln(pg4, b_pg4, left_mask.astype(jnp.bfloat16), ln_scale, ln_offset, eps)
            center_ln_applied = True
            record_kernel_dispatch("tri_mul_pg4_ln")
        elif use_r2:
            pg4 = pg4_2d.reshape((n, n, 4 * c_mid))
            op_key = "tri_mul_pg4_in" if incoming else "tri_mul_pg4_out"
            if native_batched_ffi_available(op_key):
                op4 = _metal_tri_mul_pg4_in_batched if incoming else _metal_tri_mul_pg4_out_batched
            else:
                op4 = _metal_tri_mul_pg4_in if incoming else _metal_tri_mul_pg4_out
            act = op4(pg4, b_pg4, left_mask.astype(jnp.float32))
            record_kernel_dispatch("tri_mul_pg4")
        else:
            pg4 = (pg4_2d + b_pg4).reshape((n, n, 4 * c_mid))
            proj, gate = jnp.split(pg4, 2, axis=-1)
            op = _metal_tri_mul_in if incoming else _metal_tri_mul_out
            act = op(proj, gate, left_mask.astype(jnp.float32))
            record_kernel_dispatch("tri_mul_v1")

    if not center_ln_applied:
        if c.fuse_projection_weights:
            act = _layer_norm(axis=-1, name="center_norm")(act)
        else:
            act = _layer_norm(axis=[-1], name="center_layer_norm")(act)

    w_out, b_out = _linear_params("output_projection", c_mid, c_in, act.dtype, _final_init(gc), 0.0)
    w_go, b_go = _linear_params("gating_linear", c_in, c_in, norm_act.dtype, _final_init(gc), 1.0)
    gate_pre_2d = jnp.matmul(left_2d, w_go)

    if fused_gate_post_op is not None and use_evo_post:
        residual, safe_key, drop_rate, bcast_mode = fused_gate_post_op
        out_pre = jnp.matmul(act.reshape((n * n, c_mid)), w_out).reshape((n, n, c_in))
        raw_key = raw_rng_key_u32(safe_key.get())
        record_kernel_dispatch("evo_fused_gate_drop_res_add")
        return metal_fused_gate_drop_res_add(
            residual,
            out_pre,
            b_out,
            gate_pre_2d.reshape((n, n, c_in)),
            b_go,
            raw_key,
            drop_rate,
            bcast_mode=bcast_mode,
            has_bias=True,
            has_gate_bias=True,
        )

    out_2d = jnp.matmul(act.reshape((n * n, c_mid)), w_out) + b_out
    gate_2d = gate_pre_2d + b_go
    delta = (out_2d * jax.nn.sigmoid(gate_2d)).reshape((n, n, c_in))
    return (updated_left_act, delta) if return_updated_act else delta


# ---------------------------------------------------------------------------
# Native T-batched FFI hooks (ready for W4-K1/K2 batched MetalJAX targets)
# ---------------------------------------------------------------------------

NATIVE_BATCHED_FFI_TARGETS: dict[str, tuple[str, str]] = {
    "flash_tri_attn": (
        "metaljax_flash_tri_attn_batched_fwd",
        "metaljax_flash_tri_attn_batched_bwd",
    ),
    "flash_tri_attn_qkvg": (
        "metaljax_flash_tri_attn_qkvg_batched_fwd",
        "metaljax_flash_tri_attn_qkvg_batched_bwd",
    ),
    "tri_mul_pg4_out": (
        "metaljax_tri_mul_pg4_out_fwd",
        "metaljax_tri_mul_pg4_out_bwd",
    ),
    "tri_mul_pg4_in": (
        "metaljax_tri_mul_pg4_in_fwd",
        "metaljax_tri_mul_pg4_in_bwd",
    ),
    "tri_mul_pg4_ln_out": (
        "metaljax_tri_mul_pg4_ln_out_fwd",
        "metaljax_tri_mul_pg4_ln_out_bwd",
    ),
    "tri_mul_pg4_ln_in": (
        "metaljax_tri_mul_pg4_ln_in_fwd",
        "metaljax_tri_mul_pg4_ln_in_bwd",
    ),
    "haiku_ln": (
        "metaljax_haiku_ln_fwd",
        "metaljax_haiku_ln_bwd",
    ),
    "pair_transition": (
        "metaljax_pair_transition_fwd",
        "metaljax_pair_transition_bwd",
    ),
}


def native_batched_ffi_mode() -> str:
    """Return tri-state TC2_METAL_NATIVE_BATCHED_FFI setting: 'auto', '1', or '0'."""
    return parse_mode_env(ENV_NATIVE_BATCHED_FFI, default="auto")


def native_batched_ffi_available(op_name: str | None = None) -> bool:
    """Return True iff native T-batched Metal FFI dispatch is enabled AND supported by plugin caps.

    Always requires ``caps & 0x80`` (and ``caps & 0x100`` for super-kernel ops),
    even when ``TC2_METAL_NATIVE_BATCHED_FFI=1``, so legacy fbc4/fbc6 plugins
    safely fall back to sequential lowering without emitting unsupported targets.
    """
    mode = native_batched_ffi_mode()
    if mode == "0":
        return False
    caps = metal_plugin_capabilities()
    if not caps_has_native_batched_ffi(caps):
        return False
    if op_name is None:
        return True
    if op_name in ("tri_mul_pg4_ln_out", "tri_mul_pg4_ln_in", "pair_transition"):
        return caps_has_super_kernels(caps)
    return op_name in NATIVE_BATCHED_FFI_TARGETS


def make_batched_flash_tri_attn_op(
    *,
    fwd_name: str = "metaljax_flash_tri_attn_fwd",
    bwd_name: str = "metaljax_flash_tri_attn_bwd",
    batched_fwd_name: str = "metaljax_flash_tri_attn_batched_fwd",
    batched_bwd_name: str = "metaljax_flash_tri_attn_batched_bwd",
    fwd_fn=None,
    bwd_fn=None,
    batched_fwd_fn=None,
    batched_bwd_fn=None,
):
    _ensure_jax()
    """Build a custom_vjp + custom_vmap Flash Triangle Attention op for T-batched vmap."""

    def _call_unbatched_fwd(q, k, v, m, b):
        if fwd_fn is not None:
            return fwd_fn(q, k, v, m, b)
        return jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct(q.shape, q.dtype),
                jax.ShapeDtypeStruct((q.shape[0], q.shape[2], q.shape[1], 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(q, k, v, m, b)

    def _call_batched_fwd(q, k, v, m, b):
        if batched_fwd_fn is not None:
            return batched_fwd_fn(q, k, v, m, b)
        t, bsz, nlen, nhead, hd = q.shape
        return jax.ffi.ffi_call(
            batched_fwd_name,
            (
                jax.ShapeDtypeStruct(q.shape, q.dtype),
                jax.ShapeDtypeStruct((t, bsz, nhead, nlen, 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(q, k, v, m, b)

    def _call_unbatched_bwd(q, k, v, y, lse, dy, m, b):
        if bwd_fn is not None:
            return bwd_fn(q, k, v, y, lse, dy, m, b)
        return jax.ffi.ffi_call(
            bwd_name,
            (
                jax.ShapeDtypeStruct(q.shape, q.dtype),
                jax.ShapeDtypeStruct(k.shape, k.dtype),
                jax.ShapeDtypeStruct(v.shape, v.dtype),
                jax.ShapeDtypeStruct(b.shape, b.dtype),
            ),
            vmap_method="sequential",
        )(q, k, v, y, lse, dy, m, b)

    def _call_batched_bwd(q, k, v, y, lse, dy, m, b):
        if batched_bwd_fn is not None:
            return batched_bwd_fn(q, k, v, y, lse, dy, m, b)
        t = q.shape[0]
        db_shape = (t,) + b.shape if b.ndim == 3 else (t,) + b.shape[1:]
        return jax.ffi.ffi_call(
            batched_bwd_name,
            (
                jax.ShapeDtypeStruct(q.shape, q.dtype),
                jax.ShapeDtypeStruct(k.shape, k.dtype),
                jax.ShapeDtypeStruct(v.shape, v.dtype),
                jax.ShapeDtypeStruct(db_shape, b.dtype),
            ),
            vmap_method="sequential",
        )(q, k, v, y, lse, dy, m, b)

    @jax.custom_batching.custom_vmap
    def _fwd_prim(q, k, v, m, b):
        return _call_unbatched_fwd(q, k, v, m, b)

    @_fwd_prim.def_vmap
    def _fwd_prim_vmap(axis_size, in_batched, q, k, v, m, b):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        if batched_fwd_fn is None and in_batched[0]:
            qb = q
            kb = _expand(k, in_batched[1])
            vb = _expand(v, in_batched[2])
            mb, bb = m, b
        else:
            qb, kb, vb, mb, bb = (_expand(a, flg) for a, flg in zip((q, k, v, m, b), in_batched))
        return _call_batched_fwd(qb, kb, vb, mb, bb), (True, True)

    @jax.custom_batching.custom_vmap
    def _bwd_prim(q, k, v, y, lse, dy, m, b):
        return _call_unbatched_bwd(q, k, v, y, lse, dy, m, b)

    @_bwd_prim.def_vmap
    def _bwd_prim_vmap(axis_size, in_batched, q, k, v, y, lse, dy, m, b):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        if batched_bwd_fn is None and in_batched[0]:
            args = (
                q,
                _expand(k, in_batched[1]),
                _expand(v, in_batched[2]),
                _expand(y, in_batched[3]),
                _expand(lse, in_batched[4]),
                _expand(dy, in_batched[5]),
                m,
                b,
            )
        else:
            args = tuple(_expand(a, flg) for a, flg in zip((q, k, v, y, lse, dy, m, b), in_batched))
        return _call_batched_bwd(*args), (True, True, True, True)

    @jax.custom_vjp
    def _op(q, k, v, mask, nonbatched_bias):
        y, _ = _fwd_prim(q, k, v, mask.astype(q.dtype), nonbatched_bias.astype(q.dtype))
        return y

    def _op_fwd(q, k, v, mask, nonbatched_bias):
        m = mask.astype(q.dtype)
        b = nonbatched_bias.astype(q.dtype)
        y, lse = _fwd_prim(q, k, v, m, b)
        return y, (q, k, v, y, lse, mask, nonbatched_bias)

    def _op_bwd(res, g):
        q, k, v, y, lse, mask, nonbatched_bias = res
        dq, dk, dv, db = _bwd_prim(
            q, k, v, y, lse, g.astype(q.dtype), mask.astype(q.dtype), nonbatched_bias.astype(q.dtype)
        )
        return dq, dk, dv, jnp.zeros_like(mask), db.astype(nonbatched_bias.dtype)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


def make_batched_flash_tri_attn_qkvg_op(
    *,
    fwd_name: str = "metaljax_flash_tri_attn_qkvg_fwd",
    bwd_name: str = "metaljax_flash_tri_attn_qkvg_bwd",
    batched_fwd_name: str = "metaljax_flash_tri_attn_qkvg_batched_fwd",
    batched_bwd_name: str = "metaljax_flash_tri_attn_qkvg_batched_bwd",
    fwd_fn=None,
    bwd_fn=None,
    batched_fwd_fn=None,
    batched_bwd_fn=None,
):
    _ensure_jax()
    """Build a custom_vjp + custom_vmap Flash QKVG Triangle Attention op for T-batched vmap."""

    def _call_unbatched_fwd(qkvg, gb_b, m, b):
        if fwd_fn is not None:
            return fwd_fn(qkvg, gb_b, m, b)
        bsz, nlen, _, nhead, hd = qkvg.shape
        return jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((bsz, nlen, nhead, hd), qkvg.dtype),
                jax.ShapeDtypeStruct((bsz, nhead, nlen, 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(qkvg, gb_b, m, b)

    def _call_batched_fwd(qkvg, gb_b, m, b):
        if batched_fwd_fn is not None:
            return batched_fwd_fn(qkvg, gb_b, m, b)
        t, bsz, nlen, _, nhead, hd = qkvg.shape
        return jax.ffi.ffi_call(
            batched_fwd_name,
            (
                jax.ShapeDtypeStruct((t, bsz, nlen, nhead, hd), qkvg.dtype),
                jax.ShapeDtypeStruct((t, bsz, nhead, nlen, 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(qkvg, gb_b, m, b)

    def _call_unbatched_bwd(qkvg, gb_b, y, lse, dy, m, b):
        if bwd_fn is not None:
            return bwd_fn(qkvg, gb_b, y, lse, dy, m, b)
        return jax.ffi.ffi_call(
            bwd_name,
            (
                jax.ShapeDtypeStruct(qkvg.shape, qkvg.dtype),
                jax.ShapeDtypeStruct(b.shape, b.dtype),
            ),
            vmap_method="sequential",
        )(qkvg, gb_b, y, lse, dy, m, b)

    def _call_batched_bwd(qkvg, gb_b, y, lse, dy, m, b):
        if batched_bwd_fn is not None:
            return batched_bwd_fn(qkvg, gb_b, y, lse, dy, m, b)
        t = qkvg.shape[0]
        db_shape = (t,) + b.shape if b.ndim == 3 else (t,) + b.shape[1:]
        return jax.ffi.ffi_call(
            batched_bwd_name,
            (
                jax.ShapeDtypeStruct(qkvg.shape, qkvg.dtype),
                jax.ShapeDtypeStruct(db_shape, b.dtype),
            ),
            vmap_method="sequential",
        )(qkvg, gb_b, y, lse, dy, m, b)

    @jax.custom_batching.custom_vmap
    def _fwd_prim(qkvg, gb_b, m, b):
        return _call_unbatched_fwd(qkvg, gb_b, m, b)

    @_fwd_prim.def_vmap
    def _fwd_prim_vmap(axis_size, in_batched, qkvg, gb_b, m, b):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        if batched_fwd_fn is None and in_batched[0]:
            args = (qkvg, gb_b, m, b)
        else:
            args = tuple(_expand(a, flg) for a, flg in zip((qkvg, gb_b, m, b), in_batched))
        return _call_batched_fwd(*args), (True, True)

    @jax.custom_batching.custom_vmap
    def _bwd_prim(qkvg, gb_b, y, lse, dy, m, b):
        return _call_unbatched_bwd(qkvg, gb_b, y, lse, dy, m, b)

    @_bwd_prim.def_vmap
    def _bwd_prim_vmap(axis_size, in_batched, qkvg, gb_b, y, lse, dy, m, b):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        if batched_bwd_fn is None and in_batched[0]:
            args = (
                qkvg,
                gb_b,
                _expand(y, in_batched[2]),
                _expand(lse, in_batched[3]),
                _expand(dy, in_batched[4]),
                m,
                b,
            )
        else:
            args = tuple(_expand(a, flg) for a, flg in zip((qkvg, gb_b, y, lse, dy, m, b), in_batched))
        return _call_batched_bwd(*args), (True, True)

    @jax.custom_vjp
    def _op(qkvg, gb, mask, nonbatched_bias):
        y, _ = _fwd_prim(
            qkvg, gb.astype(qkvg.dtype), mask.astype(qkvg.dtype), nonbatched_bias.astype(qkvg.dtype)
        )
        return y

    def _op_fwd(qkvg, gb, mask, nonbatched_bias):
        gb_b = gb.astype(qkvg.dtype)
        m = mask.astype(qkvg.dtype)
        b = nonbatched_bias.astype(qkvg.dtype)
        y, lse = _fwd_prim(qkvg, gb_b, m, b)
        return y, (qkvg, gb, gb_b, y, lse, mask, nonbatched_bias)

    def _op_bwd(res, g_out):
        qkvg, gb, gb_b, y, lse, mask, nonbatched_bias = res
        dqkvg, db = _bwd_prim(
            qkvg, gb_b, y, lse, g_out.astype(qkvg.dtype), mask.astype(qkvg.dtype), nonbatched_bias.astype(qkvg.dtype)
        )
        dgb = jnp.sum(dqkvg[:, :, 3, :, :], axis=(0, 1), dtype=jnp.float32).astype(gb.dtype)
        return dqkvg, dgb, jnp.zeros_like(mask), db.astype(nonbatched_bias.dtype)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


def _weight_to_2d(w: jnp.ndarray, num_heads: int, head_dim: int) -> jnp.ndarray:
    _ensure_jax()
    hd = num_heads * head_dim
    if w.ndim == 2:
        return w
    return w.reshape((int(w.shape[0]), hd))


_FLASH_KV_ONLY_OP_CACHE: dict[tuple[int, int, str], object] = {}


def make_batched_flash_tri_attn_kv_only_op(
    *,
    num_heads: int,
    head_dim: int,
    scale: float = 1.0,
    bwd_mode: str = "qkvg",
    bwd_save_mode: str = "qkv",
    kv_fwd_fn=None,
    kv_fwd_nosave_fn=None,
    qkv_fg_bwd_fn=None,
    qkvg_fwd_fn=None,
    qkvg_bwd_fn=None,
    batched_qkvg_fwd_fn=None,
    batched_qkvg_bwd_fn=None,
):
    _ensure_jax()
    """Build custom_vjp + custom_vmap hybrid KV-only Flash TriAttn op (Wave M3-4).

    Primal forward-only calls (``_op``, e.g. ``rec0``, ``val``, and the untracked
    forward pass of ``jax.checkpoint``) project only ``KV`` (``[2, H, D]``, -50%
    projection DRAM) and dispatch ``metaljax_flash_tri_attn_kv_only_fwd_nosave``.

    Differentiated calls (``_op_fwd`` / ``_op_bwd``):
      - ``bwd_mode='qkvg'`` (default, ``TC2_METAL_FLASH_KV_ONLY=auto``): uses the
        proven-faster ``metaljax_flash_tri_attn_qkvg[_batched]_{fwd,bwd}`` path
        so differentiated steps incur zero regression.
      - ``bwd_mode='qkv_fg'`` (opt-in, ``TC2_METAL_FLASH_KV_ONLY=1``): dispatches
        ``metaljax_flash_tri_attn_kv_only_fwd`` (save LSE) and
        ``metaljax_flash_tri_attn_qkv_fg_bwd`` (``need_w_grads=1``).
    """
    h = int(num_heads)
    d = int(head_dim)
    hd = h * d
    scale_f = float(scale)
    scale_bits = _float32_bits(scale_f)
    if bwd_mode not in ("qkvg", "qkv_fg"):
        raise ValueError(f"Unsupported bwd_mode={bwd_mode!r}; expected 'qkvg' or 'qkv_fg'.")
    if bwd_save_mode not in ("qkv", "kv"):
        raise ValueError(f"Unsupported bwd_save_mode={bwd_save_mode!r}; expected 'qkv' or 'kv'.")

    def _call_kv_fwd_nosave(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b):
        if kv_fwd_nosave_fn is not None:
            return kv_fwd_nosave_fn(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b)
        out_shape = normed.shape[:-1] + (h, d)
        return jax.ffi.ffi_call(
            "metaljax_flash_tri_attn_kv_only_fwd_nosave",
            jax.ShapeDtypeStruct(out_shape, normed.dtype),
            vmap_method="sequential",
        )(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b, num_heads=h, head_dim=d, scale_bits=scale_bits)

    def _call_kv_fwd_save(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b):
        if kv_fwd_fn is not None:
            return kv_fwd_fn(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b)
        lead = normed.shape[:-1]
        out_shape = lead + (h, d)
        lse_shape = lead[:-1] + (h, lead[-1], 2)
        return jax.ffi.ffi_call(
            "metaljax_flash_tri_attn_kv_only_fwd",
            (
                jax.ShapeDtypeStruct(out_shape, normed.dtype),
                jax.ShapeDtypeStruct(lse_shape, jnp.float32),
            ),
            vmap_method="sequential",
        )(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b, num_heads=h, head_dim=d, scale_bits=scale_bits)

    def _call_qkv_fg_bwd(d_out, normed, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse):
        if qkv_fg_bwd_fn is not None:
            return qkv_fg_bwd_fn(d_out, normed, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse)
        return jax.ffi.ffi_call(
            "metaljax_flash_tri_attn_qkv_fg_bwd",
            (
                jax.ShapeDtypeStruct(normed.shape, normed.dtype),
                jax.ShapeDtypeStruct(qkv.shape, qkv.dtype),
                jax.ShapeDtypeStruct(bias_b.shape, bias_b.dtype),
                jax.ShapeDtypeStruct(w_g_2d.shape, w_g_2d.dtype),
                jax.ShapeDtypeStruct(gb_b.shape, gb_b.dtype),
            ),
            vmap_method="sequential",
        )(
            d_out, normed, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse,
            num_heads=h, head_dim=d, scale_bits=scale_bits, need_w_grads=1,
        )

    @jax.custom_batching.custom_vmap
    def _kv_nosave_prim(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b):
        return _call_kv_fwd_nosave(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b)

    @_kv_nosave_prim.def_vmap
    def _kv_nosave_prim_vmap(axis_size, in_batched, normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b):
        if not in_batched[2] and not in_batched[3]:
            nb = _expand_batch_dim(normed, in_batched[0], axis_size)
            kvb = _expand_batch_dim(kv, in_batched[1], axis_size)
            return _call_kv_fwd_nosave(nb, kvb, w_q_2d, w_g_2d, gb_b, mask_b, bias_b), True
        out = jax.vmap(
            _call_kv_fwd_nosave,
            in_axes=tuple(0 if flg else None for flg in in_batched),
        )(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b)
        return out, True

    @jax.custom_batching.custom_vmap
    def _kv_save_prim(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b):
        return _call_kv_fwd_save(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b)

    @_kv_save_prim.def_vmap
    def _kv_save_prim_vmap(axis_size, in_batched, normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b):
        if not in_batched[2] and not in_batched[3]:
            nb = _expand_batch_dim(normed, in_batched[0], axis_size)
            kvb = _expand_batch_dim(kv, in_batched[1], axis_size)
            return _call_kv_fwd_save(nb, kvb, w_q_2d, w_g_2d, gb_b, mask_b, bias_b), (True, True)
        out = jax.vmap(
            _call_kv_fwd_save,
            in_axes=tuple(0 if flg else None for flg in in_batched),
        )(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b)
        return out, (True, True)

    @jax.custom_batching.custom_vmap
    def _qkv_fg_bwd_prim(d_out, normed, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse):
        return _call_qkv_fg_bwd(d_out, normed, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse)

    @_qkv_fg_bwd_prim.def_vmap
    def _qkv_fg_bwd_prim_vmap(
        axis_size, in_batched, d_out, normed, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse
    ):
        del axis_size
        # Always compute per-trajectory gradients when w_g, gb, or pair_bias are
        # unbatched (or when w_g is batched, since the C++ kernel takes 2D w_g),
        # preventing summed T-axis gradients from broadcasting across vmap(grad).
        res = jax.vmap(
            _call_qkv_fg_bwd,
            in_axes=tuple(0 if flg else None for flg in in_batched),
        )(d_out, normed, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse)
        return res, (True, True, True, True, True)

    qkvg_custom_op = (
        make_batched_flash_tri_attn_qkvg_op(
            fwd_fn=qkvg_fwd_fn,
            bwd_fn=qkvg_bwd_fn,
            batched_fwd_fn=batched_qkvg_fwd_fn,
            batched_bwd_fn=batched_qkvg_bwd_fn,
        )
        if (qkvg_fwd_fn is not None or qkvg_bwd_fn is not None or batched_qkvg_fwd_fn is not None or batched_qkvg_bwd_fn is not None)
        else None
    )

    @jax.custom_vjp
    def _op(normed, w_q, w_k, w_v, w_g, gb, mask_bias, pair_bias):
        c_in = int(normed.shape[-1])
        w_q_2d = _weight_to_2d(w_q, h, d).astype(normed.dtype)
        w_k_2d = _weight_to_2d(w_k, h, d).astype(normed.dtype)
        w_v_2d = _weight_to_2d(w_v, h, d).astype(normed.dtype)
        w_g_2d = _weight_to_2d(w_g, h, d).astype(normed.dtype)
        w_kv = jnp.concatenate([w_k_2d, w_v_2d], axis=1)
        kv = jnp.matmul(normed.reshape((-1, c_in)), w_kv).reshape(normed.shape[:-1] + (2, h, d))
        return _kv_nosave_prim(
            normed,
            kv,
            w_q_2d,
            w_g_2d,
            gb.astype(normed.dtype),
            mask_bias.astype(normed.dtype),
            pair_bias.astype(normed.dtype),
        )

    def _op_fwd(normed, w_q, w_k, w_v, w_g, gb, mask_bias, pair_bias):
        c_in = int(normed.shape[-1])
        w_q_2d = _weight_to_2d(w_q, h, d).astype(normed.dtype)
        w_k_2d = _weight_to_2d(w_k, h, d).astype(normed.dtype)
        w_v_2d = _weight_to_2d(w_v, h, d).astype(normed.dtype)
        w_g_2d = _weight_to_2d(w_g, h, d).astype(normed.dtype)
        gb_b = gb.astype(normed.dtype)
        mask_b = mask_bias.astype(normed.dtype)
        bias_b = pair_bias.astype(normed.dtype)
        if bwd_mode == "qkvg":
            q_scale = jnp.asarray(scale_f, dtype=normed.dtype)
            w_qkvg = jnp.concatenate([w_q_2d * q_scale, w_k_2d, w_v_2d, w_g_2d], axis=1)
            qkvg = jnp.matmul(normed.reshape((-1, c_in)), w_qkvg).reshape(normed.shape[:-1] + (4, h, d))
            if qkvg_custom_op is not None:
                op_qkvg = qkvg_custom_op
            elif native_batched_ffi_available("flash_tri_attn_qkvg"):
                op_qkvg = _metal_flash_tri_attn_qkvg_batched
            else:
                op_qkvg = _metal_flash_tri_attn_qkvg
            out, qkvg_res = jax.vjp(op_qkvg, qkvg, gb_b, mask_b, bias_b)
            return out, (normed, w_q, w_k, w_v, w_g, gb, mask_bias, pair_bias, w_qkvg, qkvg_res)
        if bwd_save_mode == "qkv":
            w_qkv = jnp.concatenate([w_q_2d, w_k_2d, w_v_2d], axis=1)
            qkv = jnp.matmul(normed.reshape((-1, c_in)), w_qkv).reshape(normed.shape[:-1] + (3, h, d))
            kv = qkv[..., 1:3, :, :]
            out, lse = _kv_save_prim(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b)
            return out, (normed, w_q, w_k, w_v, w_g, gb, mask_bias, pair_bias, w_qkv, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse)
        w_kv = jnp.concatenate([w_k_2d, w_v_2d], axis=1)
        kv = jnp.matmul(normed.reshape((-1, c_in)), w_kv).reshape(normed.shape[:-1] + (2, h, d))
        out, lse = _kv_save_prim(normed, kv, w_q_2d, w_g_2d, gb_b, mask_b, bias_b)
        return out, (normed, w_q, w_k, w_v, w_g, gb, mask_bias, pair_bias, w_q_2d, w_k_2d, w_v_2d, kv, w_g_2d, gb_b, mask_b, bias_b, out, lse)

    def _op_bwd(res, d_out):
        if bwd_mode == "qkvg":
            normed, w_q, w_k, w_v, w_g, gb, mask_bias, pair_bias, w_qkvg, qkvg_res = res
            c_in = int(normed.shape[-1])
            dqkvg, dgb_b, _, db_b = qkvg_res(d_out.astype(normed.dtype))
            dqkvg_2d = dqkvg.reshape((-1, 4 * hd))
            n_2d = normed.reshape((-1, c_in))
            d_normed = jnp.matmul(dqkvg_2d, w_qkvg.T).reshape(normed.shape).astype(normed.dtype)
            dw_qkvg = jnp.matmul(n_2d.T, dqkvg_2d)
            dw_q = (dw_qkvg[:, :hd].astype(jnp.float32) * scale_f).reshape(w_q.shape).astype(w_q.dtype)
            dw_k = dw_qkvg[:, hd : 2 * hd].reshape(w_k.shape).astype(w_k.dtype)
            dw_v = dw_qkvg[:, 2 * hd : 3 * hd].reshape(w_v.shape).astype(w_v.dtype)
            dw_g = dw_qkvg[:, 3 * hd :].reshape(w_g.shape).astype(w_g.dtype)
            return d_normed, dw_q, dw_k, dw_v, dw_g, dgb_b.astype(gb.dtype), jnp.zeros_like(mask_bias), db_b.astype(pair_bias.dtype)
        if bwd_save_mode == "qkv":
            normed, w_q, w_k, w_v, w_g, gb, mask_bias, pair_bias, w_qkv, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse = res
            c_in = int(normed.shape[-1])
        else:
            normed, w_q, w_k, w_v, w_g, gb, mask_bias, pair_bias, w_q_2d, w_k_2d, w_v_2d, kv, w_g_2d, gb_b, mask_b, bias_b, out, lse = res
            c_in = int(normed.shape[-1])
            q = jnp.matmul(normed.reshape((-1, c_in)), w_q_2d).reshape(normed.shape[:-1] + (1, h, d))
            qkv = jnp.concatenate([q, kv], axis=-3)
            w_qkv = jnp.concatenate([w_q_2d, w_k_2d, w_v_2d], axis=1)
        dn_g, dqkv, db_b, dw_g_2d, dgb_b = _qkv_fg_bwd_prim(
            d_out.astype(normed.dtype), normed, qkv, w_g_2d, gb_b, mask_b, bias_b, out, lse
        )
        dqkv_2d = dqkv.reshape((-1, 3 * hd))
        n_2d = normed.reshape((-1, c_in))
        d_normed = (dn_g + jnp.matmul(dqkv_2d, w_qkv.T).reshape(normed.shape)).astype(normed.dtype)
        dw_qkv = jnp.matmul(n_2d.T, dqkv_2d)
        dw_q = dw_qkv[:, :hd].reshape(w_q.shape).astype(w_q.dtype)
        dw_k = dw_qkv[:, hd : 2 * hd].reshape(w_k.shape).astype(w_k.dtype)
        dw_v = dw_qkv[:, 2 * hd :].reshape(w_v.shape).astype(w_v.dtype)
        dw_g = dw_g_2d.reshape(w_g.shape).astype(w_g.dtype)
        return d_normed, dw_q, dw_k, dw_v, dw_g, dgb_b.astype(gb.dtype), jnp.zeros_like(mask_bias), db_b.astype(pair_bias.dtype)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


def _get_cached_flash_tri_attn_kv_only_op(num_heads: int, head_dim: int, *, bwd_mode: str):
    key = (int(num_heads), int(head_dim), str(bwd_mode))
    op = _FLASH_KV_ONLY_OP_CACHE.get(key)
    if op is None:
        op = make_batched_flash_tri_attn_kv_only_op(
            num_heads=int(num_heads),
            head_dim=int(head_dim),
            scale=1.0,
            bwd_mode=bwd_mode,
        )
        _FLASH_KV_ONLY_OP_CACHE[key] = op
    return op


def make_batched_tri_mul_pg4_op(
    incoming: bool,
    *,
    fwd_fn=None,
    bwd_fn=None,
    batched_fwd_fn=None,
    batched_bwd_fn=None,
):
    _ensure_jax()
    """Build a custom_vjp + custom_vmap rank-polymorphic TriMul PG4 op for T-batched vmap."""
    suffix = "in" if incoming else "out"
    fwd_name = f"metaljax_tri_mul_pg4_{suffix}_fwd"
    bwd_name = f"metaljax_tri_mul_pg4_{suffix}_bwd"

    def _call_unbatched_fwd(pg, bb, mb):
        if fwd_fn is not None:
            return fwd_fn(pg, bb, mb)
        n, _, c4 = pg.shape
        c = c4 // 4
        return jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(pg, bb, mb)

    def _call_batched_fwd(pg, bb, mb):
        if batched_fwd_fn is not None:
            return batched_fwd_fn(pg, bb, mb)
        t, n, _, c4 = pg.shape
        c = c4 // 4
        return jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((t, n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, c, n, n), jnp.bfloat16),
            ),
            vmap_method="sequential",
        )(pg, bb, mb)

    def _call_unbatched_bwd(pg, bb, mb, at, bt, dy):
        if bwd_fn is not None:
            return bwd_fn(pg, bb, mb, at, bt, dy)
        return jax.ffi.ffi_call(
            bwd_name,
            jax.ShapeDtypeStruct(pg.shape, jnp.bfloat16),
            vmap_method="sequential",
        )(pg, bb, mb, at, bt, dy)

    def _call_batched_bwd(pg, bb, mb, at, bt, dy):
        if batched_bwd_fn is not None:
            return batched_bwd_fn(pg, bb, mb, at, bt, dy)
        return jax.ffi.ffi_call(
            bwd_name,
            jax.ShapeDtypeStruct(pg.shape, jnp.bfloat16),
            vmap_method="sequential",
        )(pg, bb, mb, at, bt, dy)

    @jax.custom_batching.custom_vmap
    def _fwd_prim(pg, bb, mb):
        return _call_unbatched_fwd(pg, bb, mb)

    @_fwd_prim.def_vmap
    def _fwd_prim_vmap(axis_size, in_batched, pg, bb, mb):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        # fbc7 metaljax_tri_mul_pg4_{out,in}_fwd is rank-polymorphic on pg/mask and requires 1D bias.
        if batched_fwd_fn is None and not in_batched[1]:
            pg_b = _expand(pg, in_batched[0])
            return _call_batched_fwd(pg_b, bb, mb), (True, True, True)
        if batched_fwd_fn is not None:
            args = tuple(_expand(a, flg) for a, flg in zip((pg, bb, mb), in_batched))
            return _call_batched_fwd(*args), (True, True, True)
        out = jax.vmap(_call_unbatched_fwd, in_axes=tuple(0 if b else None for b in in_batched))(pg, bb, mb)
        return out, (True, True, True)

    @jax.custom_batching.custom_vmap
    def _bwd_prim(pg, bb, mb, at, bt, dy):
        return _call_unbatched_bwd(pg, bb, mb, at, bt, dy)

    @_bwd_prim.def_vmap
    def _bwd_prim_vmap(axis_size, in_batched, pg, bb, mb, at, bt, dy):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        if batched_bwd_fn is None and not in_batched[1]:
            args = (
                _expand(pg, in_batched[0]),
                bb,
                mb,
                _expand(at, in_batched[3]),
                _expand(bt, in_batched[4]),
                _expand(dy, in_batched[5]),
            )
            return _call_batched_bwd(*args), True
        if batched_bwd_fn is not None:
            args = tuple(_expand(a, flg) for a, flg in zip((pg, bb, mb, at, bt, dy), in_batched))
            return _call_batched_bwd(*args), True
        out = jax.vmap(_call_unbatched_bwd, in_axes=tuple(0 if b else None for b in in_batched))(
            pg, bb, mb, at, bt, dy
        )
        return out, True

    @jax.custom_vjp
    def _op(pg, bias, mask):
        y, _, _ = _fwd_prim(pg, bias.astype(jnp.bfloat16), mask.astype(jnp.bfloat16))
        return y

    def _op_fwd(pg, bias, mask):
        bb = bias.astype(jnp.bfloat16)
        mb = mask.astype(jnp.bfloat16)
        y, at, bt = _fwd_prim(pg, bb, mb)
        return y, (pg, bias, bb, mask, at, bt)

    def _op_bwd(res, dy):
        pg, bias, bb, mask, at, bt = res
        dpg = _bwd_prim(pg, bb, mask.astype(jnp.bfloat16), at, bt, dy.astype(jnp.bfloat16))
        db = jnp.sum(dpg, axis=(0, 1), dtype=jnp.float32).astype(bias.dtype)
        return dpg, db, jnp.zeros_like(mask)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


def make_batched_haiku_layernorm_op(*, fwd_fn=None, bwd_fn=None):
    _ensure_jax()
    """Build a custom_vjp + custom_vmap Haiku LayerNorm op expanding leading dims to 1 dispatch."""

    def _call_fwd(x, sf, of, ef):
        if fwd_fn is not None:
            return fwd_fn(x, sf, of, ef)
        return jax.ffi.ffi_call(
            "metaljax_haiku_ln_fwd",
            (
                jax.ShapeDtypeStruct(x.shape, x.dtype),
                jax.ShapeDtypeStruct(x.shape[:-1] + (2,), jnp.float32),
            ),
            vmap_method="sequential",
        )(x, sf, of, ef)

    def _call_bwd(x, sf, stats, dy):
        if bwd_fn is not None:
            return bwd_fn(x, sf, stats, dy)
        return jax.ffi.ffi_call(
            "metaljax_haiku_ln_bwd",
            (
                jax.ShapeDtypeStruct(x.shape, x.dtype),
                jax.ShapeDtypeStruct(sf.shape, jnp.float32),
                jax.ShapeDtypeStruct(sf.shape, jnp.float32),
            ),
            vmap_method="sequential",
        )(x, sf, stats, dy)

    def _call_dx_bwd(x, sf, stats, dy):
        if bwd_fn is not None:
            return bwd_fn(x, sf, stats, dy)[0]
        dx, _, _ = jax.ffi.ffi_call(
            "metaljax_haiku_ln_bwd",
            (
                jax.ShapeDtypeStruct(x.shape, x.dtype),
                jax.ShapeDtypeStruct(sf.shape, jnp.float32),
                jax.ShapeDtypeStruct(sf.shape, jnp.float32),
            ),
            vmap_method="sequential",
        )(x, sf, stats, dy)
        return dx

    @jax.custom_batching.custom_vmap
    def _fwd_prim(x, sf, of, ef):
        return _call_fwd(x, sf, of, ef)

    @_fwd_prim.def_vmap
    def _fwd_prim_vmap(axis_size, in_batched, x, sf, of, ef):
        x_b, sf_b, of_b, ef_b = in_batched
        if not sf_b and not of_b and not ef_b:
            xe = x if x_b else jnp.broadcast_to(jnp.expand_dims(x, 0), (axis_size,) + x.shape)
            return _call_fwd(xe, sf, of, ef), (True, True)
        # Fallback if scale/offset/eps themselves vary per trajectory.
        y, stats = jax.vmap(_call_fwd, in_axes=tuple(0 if b else None for b in in_batched))(x, sf, of, ef)
        return (y, stats), (True, True)

    @jax.custom_batching.custom_vmap
    def _bwd_dx_prim(x, sf, stats, dy):
        return _call_dx_bwd(x, sf, stats, dy)

    @_bwd_dx_prim.def_vmap
    def _bwd_dx_prim_vmap(axis_size, in_batched, x, sf, stats, dy):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        x_b, sf_b, st_b, dy_b = in_batched
        if not sf_b:
            # Handle unbatched dy (e.g. jnp.sum(y) under vmap(value_and_grad)) in ONE batched FFI call.
            dx = _call_dx_bwd(_expand(x, x_b), sf, _expand(stats, st_b), _expand(dy, dy_b))
            return dx, True
        out = jax.vmap(_call_dx_bwd, in_axes=tuple(0 if b else None for b in in_batched))(x, sf, stats, dy)
        return out, True

    @jax.custom_vjp
    def _op(x, scale, offset, eps):
        y, _ = _fwd_prim(x, scale.astype(jnp.float32), offset.astype(jnp.float32), eps.astype(jnp.float32))
        return y

    def _op_fwd(x, scale, offset, eps):
        sf = scale.astype(jnp.float32)
        of = offset.astype(jnp.float32)
        ef = eps.astype(jnp.float32)
        y, stats = _fwd_prim(x, sf, of, ef)
        return y, (x, sf, scale, offset, eps, stats)

    def _op_bwd(res, dy):
        x, sf, scale, offset, eps, stats = res
        dy_c = dy.astype(x.dtype)
        dx = _bwd_dx_prim(x, sf, stats, dy_c)
        # Compute param grads in Python on logical unbatched shapes so JAX DCE drops them
        # when AF2 weights are frozen (causing fbc7 to set need_param_grads=0), while giving
        # exact per-trajectory grads under vmap(value_and_grad) and summed grads under grad(sum(vmap)).
        dy_f = dy_c.astype(jnp.float32)
        xhat = (x.astype(jnp.float32) - stats[..., 0:1]) * stats[..., 1:2]
        reduce_axes = tuple(range(x.ndim - 1))
        dscale = jnp.sum(dy_f * xhat, axis=reduce_axes, dtype=jnp.float32).astype(scale.dtype)
        doffset = jnp.sum(dy_f, axis=reduce_axes, dtype=jnp.float32).astype(offset.dtype)
        return dx, dscale, doffset, jnp.zeros_like(eps)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


def _make_tri_mul_pg4_ln_op(incoming: bool):
    _ensure_jax()
    suffix = "in" if incoming else "out"
    fwd_name = f"metaljax_tri_mul_pg4_ln_{suffix}_fwd"
    bwd_name = f"metaljax_tri_mul_pg4_ln_{suffix}_bwd"

    @jax.custom_vjp
    def _op(pg, bias, mask, ln_scale, ln_offset, eps):
        n, _, c4 = pg.shape
        c = c4 // 4
        y_ln, _, _, _, _ = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((n, n, 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(
            pg,
            bias.astype(jnp.bfloat16),
            mask.astype(jnp.bfloat16),
            ln_scale.astype(jnp.float32),
            ln_offset.astype(jnp.float32),
            eps.astype(jnp.float32),
        )
        return y_ln

    def _fwd(pg, bias, mask, ln_scale, ln_offset, eps):
        n, _, c4 = pg.shape
        c = c4 // 4
        bb = bias.astype(jnp.bfloat16)
        mb = mask.astype(jnp.bfloat16)
        sf = ln_scale.astype(jnp.float32)
        of = ln_offset.astype(jnp.float32)
        ef = eps.astype(jnp.float32)
        y_ln, at, bt, yt, stats = jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((n, n, 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(pg, bb, mb, sf, of, ef)
        return y_ln, (pg, bias, bb, mask, ln_scale, sf, ln_offset, eps, at, bt, yt, stats)

    def _bwd(res, dy_ln):
        pg, bias, bb, mask, ln_scale, sf, ln_offset, eps, at, bt, yt, stats = res
        dy_b = dy_ln.astype(jnp.bfloat16)
        dpg = jax.ffi.ffi_call(
            bwd_name,
            jax.ShapeDtypeStruct(pg.shape, jnp.bfloat16),
            vmap_method="sequential",
        )(pg, bb, mask.astype(jnp.bfloat16), at, bt, yt, stats, sf, dy_b)
        db = jnp.sum(dpg, axis=(0, 1), dtype=jnp.float32).astype(bias.dtype)
        y_mc = jnp.transpose(yt, (1, 2, 0)).astype(jnp.float32)
        xhat = (y_mc - stats[..., 0:1]) * stats[..., 1:2]
        dy_f = dy_b.astype(jnp.float32)
        d_scale = jnp.sum(dy_f * xhat, axis=(0, 1), dtype=jnp.float32).astype(ln_scale.dtype)
        d_offset = jnp.sum(dy_f, axis=(0, 1), dtype=jnp.float32).astype(ln_offset.dtype)
        return dpg, db, jnp.zeros_like(mask), d_scale, d_offset, jnp.zeros_like(eps)

    _op.defvjp(_fwd, _bwd)
    return _op


def make_batched_tri_mul_pg4_ln_op(
    incoming: bool,
    *,
    fwd_fn=None,
    bwd_fn=None,
    batched_fwd_fn=None,
    batched_bwd_fn=None,
):
    _ensure_jax()
    """Build a custom_vjp + custom_vmap fused TriMul-PG4-CenterLN op (fbc7 caps & 0x100)."""
    suffix = "in" if incoming else "out"
    fwd_name = f"metaljax_tri_mul_pg4_ln_{suffix}_fwd"
    bwd_name = f"metaljax_tri_mul_pg4_ln_{suffix}_bwd"

    def _call_unbatched_fwd(pg, bb, mb, sf, of, ef):
        if fwd_fn is not None:
            return fwd_fn(pg, bb, mb, sf, of, ef)
        n, _, c4 = pg.shape
        c = c4 // 4
        return jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((n, n, 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(pg, bb, mb, sf, of, ef)

    def _call_batched_fwd(pg, bb, mb, sf, of, ef):
        if batched_fwd_fn is not None:
            return batched_fwd_fn(pg, bb, mb, sf, of, ef)
        t, n, _, c4 = pg.shape
        c = c4 // 4
        return jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((t, n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, n, n, 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(pg, bb, mb, sf, of, ef)

    def _call_unbatched_bwd(pg, bb, mb, at, bt, yt, stats, sf, dy_ln):
        if bwd_fn is not None:
            return bwd_fn(pg, bb, mb, at, bt, yt, stats, sf, dy_ln)
        return jax.ffi.ffi_call(
            bwd_name,
            jax.ShapeDtypeStruct(pg.shape, jnp.bfloat16),
            vmap_method="sequential",
        )(pg, bb, mb, at, bt, yt, stats, sf, dy_ln)

    def _call_batched_bwd(pg, bb, mb, at, bt, yt, stats, sf, dy_ln):
        if batched_bwd_fn is not None:
            return batched_bwd_fn(pg, bb, mb, at, bt, yt, stats, sf, dy_ln)
        return jax.ffi.ffi_call(
            bwd_name,
            jax.ShapeDtypeStruct(pg.shape, jnp.bfloat16),
            vmap_method="sequential",
        )(pg, bb, mb, at, bt, yt, stats, sf, dy_ln)

    @jax.custom_batching.custom_vmap
    def _fwd_prim(pg, bb, mb, sf, of, ef):
        return _call_unbatched_fwd(pg, bb, mb, sf, of, ef)

    @_fwd_prim.def_vmap
    def _fwd_prim_vmap(axis_size, in_batched, pg, bb, mb, sf, of, ef):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        if batched_fwd_fn is None and not any((in_batched[1], in_batched[3], in_batched[4], in_batched[5])):
            pg_b = _expand(pg, in_batched[0])
            return _call_batched_fwd(pg_b, bb, mb, sf, of, ef), (True, True, True, True, True)
        if batched_fwd_fn is not None:
            args = tuple(_expand(a, flg) for a, flg in zip((pg, bb, mb, sf, of, ef), in_batched))
            return _call_batched_fwd(*args), (True, True, True, True, True)
        out = jax.vmap(_call_unbatched_fwd, in_axes=tuple(0 if b else None for b in in_batched))(
            pg, bb, mb, sf, of, ef
        )
        return out, (True, True, True, True, True)

    @jax.custom_batching.custom_vmap
    def _bwd_prim(pg, bb, mb, at, bt, yt, stats, sf, dy_ln):
        return _call_unbatched_bwd(pg, bb, mb, at, bt, yt, stats, sf, dy_ln)

    @_bwd_prim.def_vmap
    def _bwd_prim_vmap(axis_size, in_batched, pg, bb, mb, at, bt, yt, stats, sf, dy_ln):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        if batched_bwd_fn is None and not in_batched[1] and not in_batched[7]:
            args = (
                _expand(pg, in_batched[0]),
                bb,
                mb,
                _expand(at, in_batched[3]),
                _expand(bt, in_batched[4]),
                _expand(yt, in_batched[5]),
                _expand(stats, in_batched[6]),
                sf,
                _expand(dy_ln, in_batched[8]),
            )
            return _call_batched_bwd(*args), True
        if batched_bwd_fn is not None:
            args = tuple(
                _expand(a, flg)
                for a, flg in zip((pg, bb, mb, at, bt, yt, stats, sf, dy_ln), in_batched)
            )
            return _call_batched_bwd(*args), True
        out = jax.vmap(_call_unbatched_bwd, in_axes=tuple(0 if b else None for b in in_batched))(
            pg, bb, mb, at, bt, yt, stats, sf, dy_ln
        )
        return out, True

    @jax.custom_vjp
    def _op(pg, bias, mask, ln_scale, ln_offset, eps):
        y_ln, _, _, _, _ = _fwd_prim(
            pg,
            bias.astype(jnp.bfloat16),
            mask.astype(jnp.bfloat16),
            ln_scale.astype(jnp.float32),
            ln_offset.astype(jnp.float32),
            eps.astype(jnp.float32),
        )
        return y_ln

    def _op_fwd(pg, bias, mask, ln_scale, ln_offset, eps):
        bb = bias.astype(jnp.bfloat16)
        mb = mask.astype(jnp.bfloat16)
        sf = ln_scale.astype(jnp.float32)
        of = ln_offset.astype(jnp.float32)
        ef = eps.astype(jnp.float32)
        y_ln, at, bt, yt, stats = _fwd_prim(pg, bb, mb, sf, of, ef)
        return y_ln, (pg, bias, bb, mask, ln_scale, sf, ln_offset, eps, at, bt, yt, stats)

    def _op_bwd(res, dy_ln):
        pg, bias, bb, mask, ln_scale, sf, ln_offset, eps, at, bt, yt, stats = res
        dy_b = dy_ln.astype(jnp.bfloat16)
        dpg = _bwd_prim(pg, bb, mask.astype(jnp.bfloat16), at, bt, yt, stats, sf, dy_b)
        # Python param grads ensure exact per-trajectory grads in tests and 100% DCE when weights are frozen.
        db = jnp.sum(dpg, axis=(0, 1), dtype=jnp.float32).astype(bias.dtype)
        y_mc = jnp.transpose(yt, (1, 2, 0)).astype(jnp.float32)
        xhat = (y_mc - stats[..., 0:1]) * stats[..., 1:2]
        dy_f = dy_b.astype(jnp.float32)
        d_scale = jnp.sum(dy_f * xhat, axis=(0, 1), dtype=jnp.float32).astype(ln_scale.dtype)
        d_offset = jnp.sum(dy_f, axis=(0, 1), dtype=jnp.float32).astype(ln_offset.dtype)
        return dpg, db, jnp.zeros_like(mask), d_scale, d_offset, jnp.zeros_like(eps)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


def _unpack_relu_mask_lsb(relu_mask: jnp.ndarray, hidden_dim: int) -> jnp.ndarray:
    """Unpack uint32 LSB-first bitmask [..., ceil(H/32)] to bool [..., H]."""
    _ensure_jax()
    shifts = jnp.arange(32, dtype=jnp.uint32)
    bits = ((relu_mask[..., None] >> shifts) & jnp.uint32(1)).astype(jnp.bool_)
    return bits.reshape(relu_mask.shape[:-1] + (relu_mask.shape[-1] * 32,))[..., :hidden_dim]


def _pair_trans_ffi_kwargs(need_mask: int | None) -> dict:
    """Attach Wave 5 legacy backend_config need_mask hint only on caps & 0x200 (or explicit)."""
    if need_mask is None:
        return {}
    return {
        "custom_call_api_version": 2,
        "legacy_backend_config": f"need_mask={int(bool(need_mask))}",
    }


def _metal_pair_transition_seq_impl(x, w1, b1, w2, b2):
    _ensure_jax()
    hidden = w1.shape[1]
    mask_shape = x.shape[:-1] + ((hidden + 31) // 32,)
    extra = _pair_trans_ffi_kwargs(0 if metal_plugin_has_wave5_kernels() else None)
    out, _ = jax.ffi.ffi_call(
        "metaljax_pair_transition_fwd",
        (
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(mask_shape, jnp.uint32),
        ),
        vmap_method="sequential",
        **extra,
    )(x, w1.astype(x.dtype), b1.astype(x.dtype), w2.astype(x.dtype), b2.astype(x.dtype))
    return out


def _pair_trans_seq_fwd(x, w1, b1, w2, b2):
    _ensure_jax()
    hidden = w1.shape[1]
    mask_shape = x.shape[:-1] + ((hidden + 31) // 32,)
    w1_c, b1_c, w2_c, b2_c = w1.astype(x.dtype), b1.astype(x.dtype), w2.astype(x.dtype), b2.astype(x.dtype)
    extra = _pair_trans_ffi_kwargs(1 if metal_plugin_has_wave5_kernels() else None)
    out, relu_mask = jax.ffi.ffi_call(
        "metaljax_pair_transition_fwd",
        (
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(mask_shape, jnp.uint32),
        ),
        vmap_method="sequential",
        **extra,
    )(x, w1_c, b1_c, w2_c, b2_c)
    return out, (x, w1, b1, w2, b2, w1_c, b1_c, w2_c, b2_c, relu_mask)


def _pair_trans_seq_bwd(res, dy):
    _ensure_jax()
    x, w1, b1, w2, b2, w1_c, b1_c, w2_c, b2_c, relu_mask = res
    dx, dw1, db1, dw2, db2 = jax.ffi.ffi_call(
        "metaljax_pair_transition_bwd",
        (
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(w1_c.shape, w1_c.dtype),
            jax.ShapeDtypeStruct(b1_c.shape, b1_c.dtype),
            jax.ShapeDtypeStruct(w2_c.shape, w2_c.dtype),
            jax.ShapeDtypeStruct(b2_c.shape, b2_c.dtype),
        ),
        vmap_method="sequential",
    )(x, w1_c, b1_c, w2_c, b2_c, relu_mask, dy.astype(x.dtype))
    return dx, dw1.astype(w1.dtype), db1.astype(b1.dtype), dw2.astype(w2.dtype), db2.astype(b2.dtype)


# Lazy-registered via _ensure_lazy_ops(): _metal_pair_transition_seq


def make_batched_pair_transition_op(*, fwd_fn=None, bwd_fn=None, need_mask: int | None = None):
    _ensure_jax()
    """Build a rank-polymorphic custom_vjp + custom_vmap NAX PairTransition op (fbc7 caps & 0x100).

    On Wave 5 (``caps & 0x200``), forward-only calls (primal ``_op``, e.g. validation or
    ``jax.lax.stop_gradient`` recycles) emit ``need_mask=0`` so W5-K3 skips writing the
    1-bit ReLU mask, while differentiated calls (``_op_fwd``) emit ``need_mask=1``.
    """

    def _call_fwd(x, w1, b1, w2, b2, *, req_mask: bool):
        if fwd_fn is not None:
            return fwd_fn(x, w1, b1, w2, b2)
        hidden = w1.shape[1]
        mask_shape = x.shape[:-1] + ((hidden + 31) // 32,)
        eff_mask = (1 if req_mask else 0) if need_mask is None else int(bool(need_mask))
        extra = _pair_trans_ffi_kwargs(eff_mask if (need_mask is not None or metal_plugin_has_wave5_kernels()) else None)
        return jax.ffi.ffi_call(
            "metaljax_pair_transition_fwd",
            (
                jax.ShapeDtypeStruct(x.shape, x.dtype),
                jax.ShapeDtypeStruct(mask_shape, jnp.uint32),
            ),
            vmap_method="sequential",
            **extra,
        )(x, w1, b1, w2, b2)

    def _call_dx_bwd(x, w1, b1, w2, b2, relu_mask, dy):
        if bwd_fn is not None:
            return bwd_fn(x, w1, b1, w2, b2, relu_mask, dy)[0]
        dx, _, _, _, _ = jax.ffi.ffi_call(
            "metaljax_pair_transition_bwd",
            (
                jax.ShapeDtypeStruct(x.shape, x.dtype),
                jax.ShapeDtypeStruct(w1.shape, w1.dtype),
                jax.ShapeDtypeStruct(b1.shape, b1.dtype),
                jax.ShapeDtypeStruct(w2.shape, w2.dtype),
                jax.ShapeDtypeStruct(b2.shape, b2.dtype),
            ),
            vmap_method="sequential",
        )(x, w1, b1, w2, b2, relu_mask, dy)
        return dx

    def _make_fwd_prim(*, req_mask: bool):
        @jax.custom_batching.custom_vmap
        def _prim(x, w1, b1, w2, b2):
            return _call_fwd(x, w1, b1, w2, b2, req_mask=req_mask)

        @_prim.def_vmap
        def _prim_vmap(axis_size, in_batched, x, w1, b1, w2, b2):
            x_b, w1_b, b1_b, w2_b, b2_b = in_batched
            if not any((w1_b, b1_b, w2_b, b2_b)):
                xe = x if x_b else jnp.broadcast_to(jnp.expand_dims(x, 0), (axis_size,) + x.shape)
                return _call_fwd(xe, w1, b1, w2, b2, req_mask=req_mask), (True, True)
            out = jax.vmap(
                lambda xx, a, b, c, d: _call_fwd(xx, a, b, c, d, req_mask=req_mask),
                in_axes=tuple(0 if b else None for b in in_batched),
            )(x, w1, b1, w2, b2)
            return out, (True, True)

        return _prim

    _fwd_prim_nomask = _make_fwd_prim(req_mask=False)
    _fwd_prim_mask = _make_fwd_prim(req_mask=True)

    @jax.custom_batching.custom_vmap
    def _bwd_dx_prim(x, w1, b1, w2, b2, relu_mask, dy):
        return _call_dx_bwd(x, w1, b1, w2, b2, relu_mask, dy)

    @_bwd_dx_prim.def_vmap
    def _bwd_dx_prim_vmap(axis_size, in_batched, x, w1, b1, w2, b2, relu_mask, dy):
        def _expand(arr, batched):
            if batched:
                return arr
            return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)

        x_b, w1_b, b1_b, w2_b, b2_b, m_b, dy_b = in_batched
        if not any((w1_b, b1_b, w2_b, b2_b)):
            dx = _call_dx_bwd(_expand(x, x_b), w1, b1, w2, b2, _expand(relu_mask, m_b), _expand(dy, dy_b))
            return dx, True
        out = jax.vmap(_call_dx_bwd, in_axes=tuple(0 if b else None for b in in_batched))(
            x, w1, b1, w2, b2, relu_mask, dy
        )
        return out, True

    @jax.custom_vjp
    def _op(x, w1, b1, w2, b2):
        out, _ = _fwd_prim_nomask(
            x, w1.astype(x.dtype), b1.astype(x.dtype), w2.astype(x.dtype), b2.astype(x.dtype)
        )
        return out

    def _op_fwd(x, w1, b1, w2, b2):
        w1_c = w1.astype(x.dtype)
        b1_c = b1.astype(x.dtype)
        w2_c = w2.astype(x.dtype)
        b2_c = b2.astype(x.dtype)
        out, relu_mask = _fwd_prim_mask(x, w1_c, b1_c, w2_c, b2_c)
        return out, (x, w1, b1, w2, b2, w1_c, b1_c, w2_c, b2_c, relu_mask)

    def _op_bwd(res, dy):
        x, w1, b1, w2, b2, w1_c, b1_c, w2_c, b2_c, relu_mask = res
        dy_c = dy.astype(x.dtype)
        dx = _bwd_dx_prim(x, w1_c, b1_c, w2_c, b2_c, relu_mask, dy_c)
        # Weight/bias grads computed in Python on logical unbatched shapes so frozen AF2 weights
        # DCE 100% of them (causing fbc7 to set need_weight_grads=0), while guaranteeing exact
        # per-trajectory grads under vmap(value_and_grad) and summed grads under grad(sum(vmap)).
        c_in = x.shape[-1]
        c_hid = w1_c.shape[1]
        x_2d = x.reshape((-1, c_in)).astype(jnp.float32)
        dy_2d = dy_c.reshape((-1, c_in)).astype(jnp.float32)
        active = _unpack_relu_mask_lsb(relu_mask, c_hid).reshape((-1, c_hid))
        h_2d = jnp.where(active, jnp.matmul(x_2d, w1_c.astype(jnp.float32)) + b1_c.astype(jnp.float32), 0.0)
        dw2 = jnp.matmul(h_2d.T, dy_2d).astype(w2.dtype)
        db2 = jnp.sum(dy_2d, axis=0, dtype=jnp.float32).astype(b2.dtype)
        dh_2d = jnp.where(active, jnp.matmul(dy_2d, w2_c.astype(jnp.float32).T), 0.0)
        dw1 = jnp.matmul(x_2d.T, dh_2d).astype(w1.dtype)
        db1 = jnp.sum(dh_2d, axis=0, dtype=jnp.float32).astype(b1.dtype)
        return dx, dw1, db1, dw2, db2

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


# Lazy-initialized in _ensure_lazy_ops(): _metal_flash_tri_attn_batched
# Lazy-initialized in _ensure_lazy_ops(): _metal_flash_tri_attn_qkvg_batched
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_pg4_out_batched
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_pg4_in_batched
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_pg4_ln_out
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_pg4_ln_in
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_pg4_ln_out_batched
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_pg4_ln_in_batched


def _float32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def make_batched_tri_mul_v2_op(
    incoming: bool,
    *,
    has_b_pg4: bool = True,
    has_ln_offset: bool = True,
    eps: float = 1e-5,
    fwd_fn=None,
    fwd_nosave_fn=None,
    bwd_fn=None,
    batched_fwd_fn=None,
    batched_fwd_nosave_fn=None,
    batched_bwd_fn=None,
):
    _ensure_jax()
    """Build custom_vjp + custom_vmap TriMulV2 op (Wave M2-2, caps & 0x1000).

    Forward-only calls (primal ``_op``, e.g. ``rec0`` / validation) dispatch
    ``metaljax_tri_mul_v2_{out,in}_fwd_nosave`` (1 output ``y_ln``, internal temp
    ``at/bt/yt``). Differentiated calls (``_op_fwd``) dispatch ``_fwd`` (5 outputs)
    and ``_op_bwd`` dispatches ``_bwd`` (1 output ``d_normed``) while computing
    optional parameter gradients (``dw_pg4, db_pg4, d_ln_scale, d_ln_offset``) in
    Python so XLA DCE drops 100% of them for frozen AF2 weights.
    """
    suffix = "in" if incoming else "out"
    fwd_name = f"metaljax_tri_mul_v2_{suffix}_fwd"
    fwd_nosave_name = f"metaljax_tri_mul_v2_{suffix}_fwd_nosave"
    bwd_name = f"metaljax_tri_mul_v2_{suffix}_bwd"
    hb = int(bool(has_b_pg4))
    ho = int(bool(has_ln_offset))
    eps_f = float(eps)
    eps_bits = _float32_bits(eps_f)

    def _call_unbatched_fwd(normed, mb, w_pg4, bb, sf, of):
        if fwd_fn is not None:
            return fwd_fn(normed, mb, w_pg4, bb, sf, of)
        n = int(normed.shape[0])
        c = int(w_pg4.shape[1]) // 4
        return jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((n, n, 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(normed, mb, w_pg4, bb, sf, of, has_b_pg4=hb, has_ln_offset=ho, eps_bits=eps_bits)

    def _call_batched_fwd(normed, mb, w_pg4, bb, sf, of):
        if batched_fwd_fn is not None:
            return batched_fwd_fn(normed, mb, w_pg4, bb, sf, of)
        t, n = int(normed.shape[0]), int(normed.shape[1])
        c = int(w_pg4.shape[1]) // 4
        return jax.ffi.ffi_call(
            fwd_name,
            (
                jax.ShapeDtypeStruct((t, n, n, c), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, c, n, n), jnp.bfloat16),
                jax.ShapeDtypeStruct((t, n, n, 2), jnp.float32),
            ),
            vmap_method="sequential",
        )(normed, mb, w_pg4, bb, sf, of, has_b_pg4=hb, has_ln_offset=ho, eps_bits=eps_bits)

    def _call_unbatched_fwd_nosave(normed, mb, w_pg4, bb, sf, of):
        if fwd_nosave_fn is not None:
            return fwd_nosave_fn(normed, mb, w_pg4, bb, sf, of)
        n = int(normed.shape[0])
        c = int(w_pg4.shape[1]) // 4
        return jax.ffi.ffi_call(
            fwd_nosave_name,
            jax.ShapeDtypeStruct((n, n, c), jnp.bfloat16),
            vmap_method="sequential",
        )(normed, mb, w_pg4, bb, sf, of, has_b_pg4=hb, has_ln_offset=ho, eps_bits=eps_bits)

    def _call_batched_fwd_nosave(normed, mb, w_pg4, bb, sf, of):
        if batched_fwd_nosave_fn is not None:
            return batched_fwd_nosave_fn(normed, mb, w_pg4, bb, sf, of)
        t, n = int(normed.shape[0]), int(normed.shape[1])
        c = int(w_pg4.shape[1]) // 4
        return jax.ffi.ffi_call(
            fwd_nosave_name,
            jax.ShapeDtypeStruct((t, n, n, c), jnp.bfloat16),
            vmap_method="sequential",
        )(normed, mb, w_pg4, bb, sf, of, has_b_pg4=hb, has_ln_offset=ho, eps_bits=eps_bits)

    def _call_unbatched_bwd(dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats):
        if bwd_fn is not None:
            return bwd_fn(dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats)
        return jax.ffi.ffi_call(
            bwd_name,
            jax.ShapeDtypeStruct(normed.shape, jnp.bfloat16),
            vmap_method="sequential",
        )(dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats, has_b_pg4=hb, eps_bits=eps_bits)

    def _call_batched_bwd(dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats):
        if batched_bwd_fn is not None:
            return batched_bwd_fn(dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats)
        return jax.ffi.ffi_call(
            bwd_name,
            jax.ShapeDtypeStruct(normed.shape, jnp.bfloat16),
            vmap_method="sequential",
        )(dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats, has_b_pg4=hb, eps_bits=eps_bits)

    @jax.custom_batching.custom_vmap
    def _fwd_prim_save(normed, mb, w_pg4, bb, sf, of):
        return _call_unbatched_fwd(normed, mb, w_pg4, bb, sf, of)

    @_fwd_prim_save.def_vmap
    def _fwd_prim_save_vmap(axis_size, in_batched, normed, mb, w_pg4, bb, sf, of):
        if batched_fwd_fn is None and not any((in_batched[2], in_batched[3], in_batched[4], in_batched[5])):
            nb = _expand_batch_dim(normed, in_batched[0], axis_size)
            return _call_batched_fwd(nb, mb, w_pg4, bb, sf, of), (True, True, True, True, True)
        if batched_fwd_fn is not None:
            args = tuple(_expand_batch_dim(a, flg, axis_size) for a, flg in zip((normed, mb, w_pg4, bb, sf, of), in_batched))
            return _call_batched_fwd(*args), (True, True, True, True, True)
        out = jax.vmap(_call_unbatched_fwd, in_axes=tuple(0 if flg else None for flg in in_batched))(
            normed, mb, w_pg4, bb, sf, of
        )
        return out, (True, True, True, True, True)

    @jax.custom_batching.custom_vmap
    def _fwd_prim_nosave(normed, mb, w_pg4, bb, sf, of):
        return _call_unbatched_fwd_nosave(normed, mb, w_pg4, bb, sf, of)

    @_fwd_prim_nosave.def_vmap
    def _fwd_prim_nosave_vmap(axis_size, in_batched, normed, mb, w_pg4, bb, sf, of):
        if batched_fwd_nosave_fn is None and not any((in_batched[2], in_batched[3], in_batched[4], in_batched[5])):
            nb = _expand_batch_dim(normed, in_batched[0], axis_size)
            return _call_batched_fwd_nosave(nb, mb, w_pg4, bb, sf, of), True
        if batched_fwd_nosave_fn is not None:
            args = tuple(_expand_batch_dim(a, flg, axis_size) for a, flg in zip((normed, mb, w_pg4, bb, sf, of), in_batched))
            return _call_batched_fwd_nosave(*args), True
        out = jax.vmap(_call_unbatched_fwd_nosave, in_axes=tuple(0 if flg else None for flg in in_batched))(
            normed, mb, w_pg4, bb, sf, of
        )
        return out, True

    @jax.custom_batching.custom_vmap
    def _bwd_prim(dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats):
        return _call_unbatched_bwd(dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats)

    @_bwd_prim.def_vmap
    def _bwd_prim_vmap(axis_size, in_batched, dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats):
        if batched_bwd_fn is None and not any((in_batched[3], in_batched[4], in_batched[8])):
            args = (
                _expand_batch_dim(dy_ln, in_batched[0], axis_size),
                _expand_batch_dim(normed, in_batched[1], axis_size),
                mb,
                w_pg4,
                bb,
                _expand_batch_dim(at, in_batched[5], axis_size),
                _expand_batch_dim(bt, in_batched[6], axis_size),
                _expand_batch_dim(yt, in_batched[7], axis_size),
                sf,
                _expand_batch_dim(stats, in_batched[9], axis_size),
            )
            return _call_batched_bwd(*args), True
        if batched_bwd_fn is not None:
            args = tuple(
                _expand_batch_dim(a, flg, axis_size)
                for a, flg in zip((dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats), in_batched)
            )
            return _call_batched_bwd(*args), True
        out = jax.vmap(_call_unbatched_bwd, in_axes=tuple(0 if flg else None for flg in in_batched))(
            dy_ln, normed, mb, w_pg4, bb, at, bt, yt, sf, stats
        )
        return out, True

    @jax.custom_vjp
    def _op(normed, mask, w_pg4, b_pg4, ln_scale, ln_offset):
        return _fwd_prim_nosave(
            normed.astype(jnp.bfloat16),
            mask.astype(jnp.bfloat16),
            w_pg4.astype(jnp.bfloat16),
            b_pg4.astype(jnp.bfloat16),
            ln_scale.astype(jnp.float32),
            ln_offset.astype(jnp.float32),
        )

    def _op_fwd(normed, mask, w_pg4, b_pg4, ln_scale, ln_offset):
        nb = normed.astype(jnp.bfloat16)
        mb = mask.astype(jnp.bfloat16)
        wb = w_pg4.astype(jnp.bfloat16)
        bb = b_pg4.astype(jnp.bfloat16)
        sf = ln_scale.astype(jnp.float32)
        of = ln_offset.astype(jnp.float32)
        y_ln, at, bt, yt, stats = _fwd_prim_save(nb, mb, wb, bb, sf, of)
        return y_ln, (normed, nb, mask, mb, w_pg4, wb, b_pg4, bb, ln_scale, sf, ln_offset, at, bt, yt, stats)

    def _op_bwd(res, dy_ln):
        normed, nb, mask, mb, w_pg4, wb, b_pg4, bb, ln_scale, sf, ln_offset, at, bt, yt, stats = res
        dy_b = dy_ln.astype(jnp.bfloat16)
        d_normed = _bwd_prim(dy_b, nb, mb, wb, bb, at, bt, yt, sf, stats)

        # Optional param grads on logical unbatched shapes (100% XLA-DCE'd when weights are frozen).
        y_mc = jnp.transpose(yt, (1, 2, 0)).astype(jnp.float32)
        mean = stats[..., 0:1]
        rstd = stats[..., 1:2]
        xhat = (y_mc - mean) * rstd
        dy_f = dy_b.astype(jnp.float32)
        d_ln_scale = jnp.sum(dy_f * xhat, axis=(0, 1), dtype=jnp.float32).astype(ln_scale.dtype)
        d_ln_offset = (
            jnp.sum(dy_f, axis=(0, 1), dtype=jnp.float32).astype(ln_offset.dtype)
            if has_ln_offset
            else jnp.zeros_like(ln_offset)
        )

        gs = dy_f * sf
        c1 = jnp.mean(gs, axis=-1, keepdims=True)
        c2 = jnp.mean(gs * xhat, axis=-1, keepdims=True)
        d_y = rstd * (gs - c1 - xhat * c2)
        d_yt = jnp.transpose(d_y, (2, 0, 1))
        at_f = at.astype(jnp.float32)
        bt_f = bt.astype(jnp.float32)
        if incoming:
            d_at = jnp.matmul(bt_f, d_yt)
            d_bt = jnp.matmul(at_f, jnp.swapaxes(d_yt, -1, -2))
        else:
            d_at = jnp.matmul(d_yt, bt_f)
            d_bt = jnp.matmul(jnp.swapaxes(d_yt, -1, -2), at_f)
        m_f = mb.astype(jnp.float32)
        n_res = int(nb.shape[-2])
        if m_f.ndim == 4 and m_f.shape[0] == 1:
            m_f = m_f[0]
        elif m_f.ndim == 3 and m_f.shape[0] == 1:
            m_f = jnp.reshape(m_f, (n_res, n_res, 1))
        elif m_f.ndim == 2:
            m_f = m_f[..., None]
        d_a = jnp.transpose(d_at, (1, 2, 0)) * m_f
        d_b = jnp.transpose(d_bt, (1, 2, 0)) * m_f

        c_in = int(nb.shape[-1])
        c_mid = int(wb.shape[1]) // 4
        n_2d = nb.reshape((-1, c_in)).astype(jnp.float32)
        pg_2d = jnp.matmul(n_2d, wb.astype(jnp.float32))
        if has_b_pg4:
            pg_2d = pg_2d + bb.astype(jnp.float32)
        pl, pr, gl, gr = jnp.split(pg_2d, 4, axis=-1)
        sl = jax.nn.sigmoid(gl)
        sr = jax.nn.sigmoid(gr)
        da_2d = d_a.reshape((-1, c_mid))
        db_2d = d_b.reshape((-1, c_mid))
        dpl = da_2d * sl
        dpr = db_2d * sr
        dgl = dpl * pl * (1.0 - sl)
        dgr = dpr * pr * (1.0 - sr)
        dpg_2d = jnp.concatenate([dpl, dpr, dgl, dgr], axis=-1)
        dw_pg4 = jnp.matmul(n_2d.T, dpg_2d).astype(w_pg4.dtype)
        db_pg4 = (
            jnp.sum(dpg_2d, axis=0, dtype=jnp.float32).astype(b_pg4.dtype)
            if has_b_pg4
            else jnp.zeros_like(b_pg4)
        )
        return d_normed.astype(normed.dtype), jnp.zeros_like(mask), dw_pg4, db_pg4, d_ln_scale, d_ln_offset

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_v2_out_batched
# Lazy-initialized in _ensure_lazy_ops(): _metal_tri_mul_v2_in_batched
# Lazy-initialized in _ensure_lazy_ops(): metal_tri_mul_v2_out
# Lazy-initialized in _ensure_lazy_ops(): metal_tri_mul_v2_in
# Lazy-initialized in _ensure_lazy_ops(): _metal_haiku_layernorm_batched
# Lazy-initialized in _ensure_lazy_ops(): _metal_pair_transition_batched
# Lazy-initialized in _ensure_lazy_ops(): metal_pair_transition_nax


def _expand_batch_dim(arr: jnp.ndarray, batched: bool, axis_size: int) -> jnp.ndarray:
    _ensure_jax()
    if batched:
        return arr
    return jnp.broadcast_to(jnp.expand_dims(arr, 0), (axis_size,) + arr.shape)


def dropout_bcast_mode(broadcast_dim: int | None) -> int:
    """Map AF2 apply_dropout broadcast_dim to W5-K1 EvoPostOp bcast_mode.

    AF2 pair/MSA tensors are [N_row, N_col, C] (or [T, N_row, N_col, C]):
      - broadcast_dim=None -> bcast_mode=0 (full independent mask [..., N_row, N_col, C])
      - broadcast_dim=1    -> bcast_mode=1 (per_column, shared across col axis: [..., N_row, 1, C])
      - broadcast_dim=0    -> bcast_mode=2 (per_row, shared across row axis: [..., 1, N_col, C])
    """
    if broadcast_dim is None:
        return 0
    if int(broadcast_dim) == 1:
        return 1
    if int(broadcast_dim) == 0:
        return 2
    raise ValueError(f"Unsupported EvoPostOp dropout broadcast_dim={broadcast_dim!r}; expected None, 0, or 1.")


def raw_rng_key_u32(rng_key) -> jnp.ndarray:
    """Unwrap a typed or legacy JAX PRNG key into raw uint32[2] (or [T, 2]) key bits."""
    _ensure_jax()
    if hasattr(rng_key, "dtype") and jax.dtypes.issubdtype(rng_key.dtype, jax.dtypes.prng_key):
        return jax.random.key_data(rng_key).astype(jnp.uint32)
    return jnp.asarray(rng_key, dtype=jnp.uint32)


def _normalize_drop_rate(drop_rate) -> jnp.ndarray:
    _ensure_jax()
    arr = jnp.asarray(drop_rate, dtype=jnp.float32)
    if arr.ndim == 0:
        return arr.reshape((1,))
    return arr


# ---------------------------------------------------------------------------
# Fused post-op FFI custom-VJP + custom-vmap primitives
# ---------------------------------------------------------------------------


def make_fused_drop_res_add_op(*, fwd_fn=None, bwd_fn=None):
    _ensure_jax()
    """Build custom_vjp + custom_vmap wrapper for metaljax_fused_drop_res_add_{fwd,bwd}.

    Canonical FFI ABI (trailing float32[1] drop_rate, zero kCase/host-sync):
      - fwd(residual, x, bias, rng_key[uint32], drop_rate[f32,1], *, bcast_mode:int, has_bias:int) -> y
      - bwd(dy, rng_key[uint32], drop_rate[f32,1], *, bcast_mode:int, has_bias:int) -> dx
    Python VJP sets d_residual = dy directly, d_bias = None, d_rng_key = None.
    """

    def _call_fwd(residual, x, bias, rng_key, drop_rate, bcast_mode: int, has_bias: int):
        if fwd_fn is not None:
            return fwd_fn(residual, x, bias, rng_key, drop_rate, bcast_mode, has_bias)
        return jax.ffi.ffi_call(
            "metaljax_fused_drop_res_add_fwd",
            jax.ShapeDtypeStruct(residual.shape, residual.dtype),
            vmap_method="sequential",
        )(
            residual,
            x,
            bias,
            rng_key,
            drop_rate,
            bcast_mode=int(bcast_mode),
            has_bias=int(bool(has_bias)),
        )

    def _call_bwd(dy, rng_key, drop_rate, bcast_mode: int, has_bias: int):
        if bwd_fn is not None:
            return bwd_fn(dy, rng_key, drop_rate, bcast_mode, has_bias)
        return jax.ffi.ffi_call(
            "metaljax_fused_drop_res_add_bwd",
            jax.ShapeDtypeStruct(dy.shape, dy.dtype),
            vmap_method="sequential",
        )(
            dy,
            rng_key,
            drop_rate,
            bcast_mode=int(bcast_mode),
            has_bias=int(bool(has_bias)),
        )

    def _make_prims(bcast_mode: int, has_bias: int):
        @jax.custom_batching.custom_vmap
        def _fwd_prim(residual, x, bias, rng_key, drop_rate):
            return _call_fwd(residual, x, bias, rng_key, drop_rate, bcast_mode, has_bias)

        @_fwd_prim.def_vmap
        def _fwd_prim_vmap(axis_size, in_batched, residual, x, bias, rng_key, drop_rate):
            r_b, x_b, b_b, k_b, dr_b = in_batched
            if not b_b and not dr_b:
                return (
                    _call_fwd(
                        _expand_batch_dim(residual, r_b, axis_size),
                        _expand_batch_dim(x, x_b, axis_size),
                        bias,
                        _expand_batch_dim(rng_key, k_b, axis_size),
                        drop_rate,
                        bcast_mode,
                        has_bias,
                    ),
                    True,
                )
            out = jax.vmap(
                lambda rr, xx, bb, kk, dd: _call_fwd(rr, xx, bb, kk, dd, bcast_mode, has_bias),
                in_axes=tuple(0 if flg else None for flg in in_batched),
            )(residual, x, bias, rng_key, drop_rate)
            return out, True

        @jax.custom_batching.custom_vmap
        def _bwd_prim(dy, rng_key, drop_rate):
            return _call_bwd(dy, rng_key, drop_rate, bcast_mode, has_bias)

        @_bwd_prim.def_vmap
        def _bwd_prim_vmap(axis_size, in_batched, dy, rng_key, drop_rate):
            dy_b, k_b, dr_b = in_batched
            if not dr_b:
                return (
                    _call_bwd(
                        _expand_batch_dim(dy, dy_b, axis_size),
                        _expand_batch_dim(rng_key, k_b, axis_size),
                        drop_rate,
                        bcast_mode,
                        has_bias,
                    ),
                    True,
                )
            out = jax.vmap(
                lambda dd, kk, dr: _call_bwd(dd, kk, dr, bcast_mode, has_bias),
                in_axes=tuple(0 if flg else None for flg in in_batched),
            )(dy, rng_key, drop_rate)
            return out, True

        return _fwd_prim, _bwd_prim

    @partial(jax.custom_vjp, nondiff_argnums=(5, 6))
    def _op(residual, x, bias, rng_key, drop_rate, bcast_mode, has_bias):
        fwd_prim, _ = _make_prims(int(bcast_mode), int(bool(has_bias)))
        return fwd_prim(residual, x, bias, rng_key, drop_rate)

    def _op_fwd(residual, x, bias, rng_key, drop_rate, bcast_mode, has_bias):
        fwd_prim, _ = _make_prims(int(bcast_mode), int(bool(has_bias)))
        y = fwd_prim(residual, x, bias, rng_key, drop_rate)
        return y, (rng_key, drop_rate)

    def _op_bwd(bcast_mode, has_bias, res, dy):
        rng_key, drop_rate = res
        _, bwd_prim = _make_prims(int(bcast_mode), int(bool(has_bias)))
        dx = bwd_prim(dy, rng_key, drop_rate)
        return dy, dx, None, None, None

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


# Lazy-initialized in _ensure_lazy_ops(): _fused_drop_res_add_op


def metal_fused_drop_res_add(
    residual: jnp.ndarray,
    x: jnp.ndarray,
    bias: jnp.ndarray | None,
    rng_key,
    drop_rate,
    bcast_mode: int = 0,
    has_bias: bool | int = True,
) -> jnp.ndarray:
    """Fused bias + broadcast dropout + residual add (fbc7.2 caps & 0x200)."""
    _ensure_jax()
    eff_has_bias = int(bool(has_bias) and bias is not None)
    b_arr = (
        jnp.zeros((int(x.shape[-1]),), dtype=x.dtype)
        if bias is None
        else bias.astype(x.dtype)
    )
    key_u32 = raw_rng_key_u32(rng_key)
    dr_arr = _normalize_drop_rate(drop_rate)
    _ensure_lazy_ops()
    return _fused_drop_res_add_op(
        residual, x.astype(residual.dtype), b_arr, key_u32, dr_arr, int(bcast_mode), eff_has_bias
    )


def make_fused_gate_drop_res_add_op(*, fwd_fn=None, bwd_fn=None):
    _ensure_jax()
    """Build custom_vjp + custom_vmap wrapper for metaljax_fused_gate_drop_res_add_{fwd,bwd}.

    Canonical FFI ABI (trailing float32[1] drop_rate, zero kCase/host-sync):
      - fwd(residual, x, bias, gate, gate_bias, rng_key[uint32], drop_rate[f32,1],
            *, bcast_mode:int, has_bias:int, has_gate_bias:int) -> y
      - bwd(dy, x, bias, gate, gate_bias, rng_key[uint32], drop_rate[f32,1],
            *, bcast_mode:int, has_bias:int, has_gate_bias:int) -> (dx, dgate)
    Python VJP sets d_residual = dy directly; d_bias/d_gate_bias DCE when frozen.
    """

    def _call_fwd(
        residual,
        x,
        bias,
        gate,
        gate_bias,
        rng_key,
        drop_rate,
        bcast_mode: int,
        has_bias: int,
        has_gate_bias: int,
    ):
        if fwd_fn is not None:
            return fwd_fn(
                residual, x, bias, gate, gate_bias, rng_key, drop_rate, bcast_mode, has_bias, has_gate_bias
            )
        return jax.ffi.ffi_call(
            "metaljax_fused_gate_drop_res_add_fwd",
            jax.ShapeDtypeStruct(residual.shape, residual.dtype),
            vmap_method="sequential",
        )(
            residual,
            x,
            bias,
            gate,
            gate_bias,
            rng_key,
            drop_rate,
            bcast_mode=int(bcast_mode),
            has_bias=int(bool(has_bias)),
            has_gate_bias=int(bool(has_gate_bias)),
        )

    def _call_bwd(
        dy,
        x,
        bias,
        gate,
        gate_bias,
        rng_key,
        drop_rate,
        bcast_mode: int,
        has_bias: int,
        has_gate_bias: int,
    ):
        if bwd_fn is not None:
            return bwd_fn(
                dy, x, bias, gate, gate_bias, rng_key, drop_rate, bcast_mode, has_bias, has_gate_bias
            )
        return jax.ffi.ffi_call(
            "metaljax_fused_gate_drop_res_add_bwd",
            (
                jax.ShapeDtypeStruct(x.shape, x.dtype),
                jax.ShapeDtypeStruct(gate.shape, gate.dtype),
            ),
            vmap_method="sequential",
        )(
            dy,
            x,
            bias,
            gate,
            gate_bias,
            rng_key,
            drop_rate,
            bcast_mode=int(bcast_mode),
            has_bias=int(bool(has_bias)),
            has_gate_bias=int(bool(has_gate_bias)),
        )

    def _make_prims(bcast_mode: int, has_bias: int, has_gate_bias: int):
        @jax.custom_batching.custom_vmap
        def _fwd_prim(residual, x, bias, gate, gate_bias, rng_key, drop_rate):
            return _call_fwd(
                residual, x, bias, gate, gate_bias, rng_key, drop_rate, bcast_mode, has_bias, has_gate_bias
            )

        @_fwd_prim.def_vmap
        def _fwd_prim_vmap(axis_size, in_batched, residual, x, bias, gate, gate_bias, rng_key, drop_rate):
            r_b, x_b, b_b, g_b, gb_b, k_b, dr_b = in_batched
            if not b_b and not gb_b and not dr_b:
                return (
                    _call_fwd(
                        _expand_batch_dim(residual, r_b, axis_size),
                        _expand_batch_dim(x, x_b, axis_size),
                        bias,
                        _expand_batch_dim(gate, g_b, axis_size),
                        gate_bias,
                        _expand_batch_dim(rng_key, k_b, axis_size),
                        drop_rate,
                        bcast_mode,
                        has_bias,
                        has_gate_bias,
                    ),
                    True,
                )
            out = jax.vmap(
                lambda rr, xx, bb, gg, gbb, kk, dr: _call_fwd(
                    rr, xx, bb, gg, gbb, kk, dr, bcast_mode, has_bias, has_gate_bias
                ),
                in_axes=tuple(0 if flg else None for flg in in_batched),
            )(residual, x, bias, gate, gate_bias, rng_key, drop_rate)
            return out, True

        @jax.custom_batching.custom_vmap
        def _bwd_prim(dy, x, bias, gate, gate_bias, rng_key, drop_rate):
            return _call_bwd(
                dy, x, bias, gate, gate_bias, rng_key, drop_rate, bcast_mode, has_bias, has_gate_bias
            )

        @_bwd_prim.def_vmap
        def _bwd_prim_vmap(axis_size, in_batched, dy, x, bias, gate, gate_bias, rng_key, drop_rate):
            dy_b, x_b, b_b, g_b, gb_b, k_b, dr_b = in_batched
            if not b_b and not gb_b and not dr_b:
                return (
                    _call_bwd(
                        _expand_batch_dim(dy, dy_b, axis_size),
                        _expand_batch_dim(x, x_b, axis_size),
                        bias,
                        _expand_batch_dim(gate, g_b, axis_size),
                        gate_bias,
                        _expand_batch_dim(rng_key, k_b, axis_size),
                        drop_rate,
                        bcast_mode,
                        has_bias,
                        has_gate_bias,
                    ),
                    (True, True),
                )
            out = jax.vmap(
                lambda dd, xx, bb, gg, gbb, kk, dr: _call_bwd(
                    dd, xx, bb, gg, gbb, kk, dr, bcast_mode, has_bias, has_gate_bias
                ),
                in_axes=tuple(0 if flg else None for flg in in_batched),
            )(dy, x, bias, gate, gate_bias, rng_key, drop_rate)
            return out, (True, True)

        return _fwd_prim, _bwd_prim

    @partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9))
    def _op(residual, x, bias, gate, gate_bias, rng_key, drop_rate, bcast_mode, has_bias, has_gate_bias):
        fwd_prim, _ = _make_prims(int(bcast_mode), int(bool(has_bias)), int(bool(has_gate_bias)))
        return fwd_prim(residual, x, bias, gate, gate_bias, rng_key, drop_rate)

    def _op_fwd(residual, x, bias, gate, gate_bias, rng_key, drop_rate, bcast_mode, has_bias, has_gate_bias):
        fwd_prim, _ = _make_prims(int(bcast_mode), int(bool(has_bias)), int(bool(has_gate_bias)))
        y = fwd_prim(residual, x, bias, gate, gate_bias, rng_key, drop_rate)
        return y, (x, bias, gate, gate_bias, rng_key, drop_rate)

    def _op_bwd(bcast_mode, has_bias, has_gate_bias, res, dy):
        x, bias, gate, gate_bias, rng_key, drop_rate = res
        _, bwd_prim = _make_prims(int(bcast_mode), int(bool(has_bias)), int(bool(has_gate_bias)))
        dy_c = dy.astype(x.dtype)
        dx, dgate = bwd_prim(dy_c, x, bias, gate, gate_bias, rng_key, drop_rate)
        reduce_axes = tuple(range(x.ndim - 1))
        dbias = (
            jnp.sum(dx, axis=reduce_axes, dtype=jnp.float32).astype(bias.dtype) if has_bias else None
        )
        dgate_bias = (
            jnp.sum(dgate, axis=reduce_axes, dtype=jnp.float32).astype(gate_bias.dtype)
            if has_gate_bias
            else None
        )
        return dy, dx, dbias, dgate, dgate_bias, None, None

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


# Lazy-initialized in _ensure_lazy_ops(): _fused_gate_drop_res_add_op


def metal_fused_gate_drop_res_add(
    residual: jnp.ndarray,
    x: jnp.ndarray,
    bias: jnp.ndarray | None,
    gate: jnp.ndarray,
    gate_bias: jnp.ndarray | None,
    rng_key,
    drop_rate,
    bcast_mode: int = 0,
    has_bias: bool | int = True,
    has_gate_bias: bool | int = True,
) -> jnp.ndarray:
    """Fused sigmoid(gate + gate_bias) * (x + bias) + dropout + residual add (fbc7.2)."""
    _ensure_jax()
    eff_has_bias = int(bool(has_bias) and bias is not None)
    eff_has_gate_bias = int(bool(has_gate_bias) and gate_bias is not None)
    b_arr = (
        jnp.zeros((int(x.shape[-1]),), dtype=x.dtype)
        if bias is None
        else bias.astype(x.dtype)
    )
    gb_arr = (
        jnp.zeros((int(gate.shape[-1]),), dtype=gate.dtype)
        if gate_bias is None
        else gate_bias.astype(gate.dtype)
    )
    key_u32 = raw_rng_key_u32(rng_key)
    dr_arr = _normalize_drop_rate(drop_rate)
    _ensure_lazy_ops()
    return _fused_gate_drop_res_add_op(
        residual,
        x.astype(residual.dtype),
        b_arr,
        gate.astype(residual.dtype),
        gb_arr,
        key_u32,
        dr_arr,
        int(bcast_mode),
        eff_has_bias,
        eff_has_gate_bias,
    )


def make_fused_res_ln_op(*, fwd_fn=None, bwd_fn=None):
    _ensure_jax()
    """Build custom_vjp + custom_vmap wrapper for metaljax_fused_res_ln_{fwd,bwd}.

    Canonical fbc7.2 @ 824d86d FFI ABI (trailing float32[1] eps operand):
      - fwd(residual, delta, gamma, beta, eps[f32,1]) -> (res_out, ln_out)
      - bwd(d_res_out, d_ln_out, res_out, gamma, eps[f32,1]) -> d_in
    C++ recomputes mean/rstd in registers and returns d_in = d_res_out + ln_bwd_dx.
    """

    def _call_fwd(residual, delta, gamma, beta, eps):
        if fwd_fn is not None:
            return fwd_fn(residual, delta, gamma, beta, eps)
        return jax.ffi.ffi_call(
            "metaljax_fused_res_ln_fwd",
            (
                jax.ShapeDtypeStruct(residual.shape, residual.dtype),
                jax.ShapeDtypeStruct(residual.shape, residual.dtype),
            ),
            vmap_method="sequential",
        )(residual, delta, gamma, beta, eps)

    def _call_bwd(d_res_out, d_ln_out, res_out, gamma, eps):
        if bwd_fn is not None:
            return bwd_fn(d_res_out, d_ln_out, res_out, gamma, eps)
        return jax.ffi.ffi_call(
            "metaljax_fused_res_ln_bwd",
            jax.ShapeDtypeStruct(res_out.shape, res_out.dtype),
            vmap_method="sequential",
        )(d_res_out, d_ln_out, res_out, gamma, eps)

    @jax.custom_batching.custom_vmap
    def _fwd_prim(residual, delta, gamma, beta, eps):
        return _call_fwd(residual, delta, gamma, beta, eps)

    @_fwd_prim.def_vmap
    def _fwd_prim_vmap(axis_size, in_batched, residual, delta, gamma, beta, eps):
        r_b, d_b, g_b, b_b, e_b = in_batched
        if not g_b and not b_b and not e_b:
            return (
                _call_fwd(
                    _expand_batch_dim(residual, r_b, axis_size),
                    _expand_batch_dim(delta, d_b, axis_size),
                    gamma,
                    beta,
                    eps,
                ),
                (True, True),
            )
        out = jax.vmap(_call_fwd, in_axes=tuple(0 if flg else None for flg in in_batched))(
            residual, delta, gamma, beta, eps
        )
        return out, (True, True)

    @jax.custom_batching.custom_vmap
    def _bwd_prim(d_res_out, d_ln_out, res_out, gamma, eps):
        return _call_bwd(d_res_out, d_ln_out, res_out, gamma, eps)

    @_bwd_prim.def_vmap
    def _bwd_prim_vmap(axis_size, in_batched, d_res_out, d_ln_out, res_out, gamma, eps):
        dr_b, dl_b, s_b, g_b, e_b = in_batched
        if not g_b and not e_b:
            return (
                _call_bwd(
                    _expand_batch_dim(d_res_out, dr_b, axis_size),
                    _expand_batch_dim(d_ln_out, dl_b, axis_size),
                    _expand_batch_dim(res_out, s_b, axis_size),
                    gamma,
                    eps,
                ),
                True,
            )
        out = jax.vmap(_call_bwd, in_axes=tuple(0 if flg else None for flg in in_batched))(
            d_res_out, d_ln_out, res_out, gamma, eps
        )
        return out, True

    @jax.custom_vjp
    def _op(residual, delta, gamma, beta, eps):
        res_out, ln_out = _fwd_prim(
            residual,
            delta.astype(residual.dtype),
            gamma.astype(jnp.float32),
            beta.astype(jnp.float32),
            eps.astype(jnp.float32),
        )
        return res_out, ln_out

    def _op_fwd(residual, delta, gamma, beta, eps):
        gf = gamma.astype(jnp.float32)
        bf = beta.astype(jnp.float32)
        ef = eps.astype(jnp.float32)
        res_out, ln_out = _fwd_prim(residual, delta.astype(residual.dtype), gf, bf, ef)
        return (res_out, ln_out), (res_out, gf, gamma, beta, ef, eps)

    def _op_bwd(res, cot):
        res_out, gf, gamma, beta, ef, eps = res
        d_res_out, d_ln_out = cot
        d_res_c = d_res_out.astype(res_out.dtype)
        d_ln_c = d_ln_out.astype(res_out.dtype)
        d_in = _bwd_prim(d_res_c, d_ln_c, res_out, gf, ef)
        # Compute param grads in Python so XLA DCEs them completely when AF2 weights are frozen,
        # while giving exact gradients when gamma/beta are differentiated.
        s_f = res_out.astype(jnp.float32)
        mean = jnp.mean(s_f, axis=-1, keepdims=True)
        rstd = jax.lax.rsqrt(jnp.var(s_f, axis=-1, keepdims=True) + ef)
        xhat = (s_f - mean) * rstd
        d_ln_f = d_ln_c.astype(jnp.float32)
        reduce_axes = tuple(range(res_out.ndim - 1))
        d_gamma = jnp.sum(d_ln_f * xhat, axis=reduce_axes, dtype=jnp.float32).astype(gamma.dtype)
        d_beta = jnp.sum(d_ln_f, axis=reduce_axes, dtype=jnp.float32).astype(beta.dtype)
        return d_in, d_in, d_gamma, d_beta, jnp.zeros_like(eps)

    _op.defvjp(_op_fwd, _op_bwd)
    return _op


# Lazy-initialized in _ensure_lazy_ops(): _fused_res_ln_op


def metal_fused_res_ln(
    residual: jnp.ndarray,
    delta: jnp.ndarray,
    gamma: jnp.ndarray,
    beta: jnp.ndarray,
    eps: float | jnp.ndarray = 1e-5,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fused residual add + Haiku LayerNorm returning ``(residual + delta, ln(residual + delta))``."""
    _ensure_jax()
    eps_arr = jnp.asarray(eps, dtype=jnp.float32).reshape((1,))
    _ensure_lazy_ops()
    return _fused_res_ln_op(residual, delta, gamma, beta, eps_arr)


def metal_transition_forward(
    trans_module,
    act,
    mask,
    *,
    pre_delta=None,
    return_updated_act: bool = False,
):
    """Fused fbc7+ NAX BF16 PairTransition forward+backward."""
    del mask
    if not is_metal_backend() or act.ndim < 2:
        return None
    caps = metal_plugin_capabilities()
    _ensure_lazy_ops()
    c_in = int(act.shape[-1])
    c_hidden = int(c_in * trans_module.config.num_intermediate_factor)
    num_rows = math.prod(int(d) for d in act.shape[:-1])
    pt_decision = select_pair_transition_policy(
        caps=caps,
        c_in=c_in,
        c_hidden=c_hidden,
        num_rows=num_rows,
        dtype_is_bf16=(act.dtype == jnp.bfloat16),
        subbatch_size=trans_module.global_config.subbatch_size,
    )
    if not pt_decision.enabled:
        record_kernel_fallback(pt_decision.reason)
        return None

    import haiku as hk
    # Standalone Haiku helpers replace external AF2/CUDA module imports.

    updated_act = act
    use_evo_post = evo_post_op_enabled(caps=caps)
    if pre_delta is not None and use_evo_post:
        with hk.experimental.name_scope("input_layer_norm"):
            ln_scale = hk.get_parameter("scale", (c_in,), jnp.float32, init=hk.initializers.Constant(1.0))
            ln_offset = hk.get_parameter("offset", (c_in,), jnp.float32, init=hk.initializers.Constant(0.0))
        updated_act, normed = metal_fused_res_ln(
            act, pre_delta, ln_scale, ln_offset, jnp.asarray([1e-5], dtype=jnp.float32)
        )
        record_kernel_dispatch("evo_fused_res_ln")
    else:
        if pre_delta is not None:
            updated_act = act + pre_delta
        normed = _layer_norm(axis=[-1], name="input_layer_norm")(updated_act)
    w1, b1 = _linear_params("transition1", c_in, c_hidden, normed.dtype, "relu", 0.0)
    w2, b2 = _linear_params(
        "transition2", c_hidden, c_in, normed.dtype, _final_init(trans_module.global_config), 0.0
    )
    pt_op = (
        _metal_pair_transition_batched
        if native_batched_ffi_available("pair_transition")
        else _metal_pair_transition_seq
    )
    record_kernel_dispatch("pair_transition_nax")
    out = pt_op(normed, w1, b1, w2, b2)
    return (updated_act, out) if return_updated_act else out


def metal_runtime_summary(fast_kernels: bool = True) -> dict:
    """Return structured Metal plugin/kernel metadata for campaign_metadata.json."""
    if not is_metal_backend():
        return {"backend": "non_metal"}
    ident = metal_plugin_identity()
    caps = metal_plugin_capabilities()
    caps_v2 = metal_plugin_capabilities_v2()
    fk = bool(fast_kernels) and not _env_disabled("BC2_FAST_KERNELS")
    policy = current_dispatch_policy(caps=caps, caps_v2=caps_v2, fast_kernels=fk)
    tier_summary = jax_metal_tier_summary(caps, caps_v2)
    nax_ok = fk and nax_flash_attn_available()
    family = policy["selected_flash_family"]
    qkvg_ok = (
        policy["qkvg_mode"] != "0"
        and ((family == "nax" and policy["has_r2_nax"]) or (family == "simdgroup" and policy["has_r2_simdgroup_flash"]))
    )
    d16_ok = policy["flash_d16_mode"] != "0" and family is not None
    if family == "nax" and nax_ok:
        flash_label = f"nax{'_qkvg' if qkvg_ok else ''}{'_d16_32' if d16_ok else '_d32'}"
    elif family == "simdgroup" and policy["flash_mode"] != "0":
        flash_label = f"simdgroup{'_qkvg' if qkvg_ok else ''}{'_d16_32' if d16_ok else '_d32'}"
    else:
        flash_label = "portable"
    ln_decision = select_layernorm_policy(caps=caps, fast_kernels=fk)
    tm_decision = select_tri_mul_policy(caps=caps, c_mid=128, fast_kernels=fk)
    tm_v2_ok = bool(
        fk
        and caps_has_tri_mul_v2(caps)
        and tri_mul_v2_mode() != "0"
        and policy["trimul_fused_ln_mode"] != "0"
        and tm_decision.impl in ("metal_pg4_ln", "metal_pg4")
    )
    tm_impl_label = "metal_tri_mul_v2" if tm_v2_ok else tm_decision.impl
    budget_bytes = memory_budget_bytes()
    ceiling_bytes = system_memory_ceiling_bytes()
    return {
        "backend": "metal",
        "plugin": ident,
        "fast_kernels": fk,
        "threefry_ffi": bool(_is_threefry_registered()),
        "flash_triangle_attention": flash_label,
        "simdgroup_flash_available": bool(policy["has_simdgroup_flash"]),
        "haiku_layernorm_ffi": bool(ln_decision.enabled),
        "tri_mul_impl": tm_impl_label,
        "tri_mul_v2": tm_v2_ok,
        "flash_kv_only": bool(fk and family == "nax" and caps_has_flash_kv_only(caps) and flash_kv_only_mode() != "0"),
        "native_batched_ffi": bool(native_batched_ffi_available()),
        "trimul_fused_ln": bool(policy["has_super_kernels"] and policy["trimul_fused_ln_mode"] != "0"),
        "pair_transition_nax": bool(policy["has_super_kernels"] and policy["pair_trans_nax_mode"] != "0"),
        "wave5_kernels": bool(caps_has_wave5_kernels(caps)),
        "evo_post_op": bool(fk and evo_post_op_enabled(caps=caps)),
        "flat_transition": fk,
        "bilinear_opm": fk,
        "align_impl": get_metal_env("TC2_METAL_ALIGN_IMPL", default="eigh").strip().lower() or "eigh",
        "unchunked_max_len": metal_unchunked_max_len(fk),
        "governor_budget_gib": round(budget_bytes / float(1 << 30), 2) if budget_bytes else None,
        "system_ceiling_gib": round(ceiling_bytes / float(1 << 30), 2) if ceiling_bytes else None,
        "dispatch_policy": policy,
        "decoded_caps": decode_metal_caps(caps, caps_v2),
        "jax_metal_tier": tier_summary,
        "active_kernels": active_metal_kernels(),
    }


# Note: persistent cache activation is triggered lazily (never at import time).


_LAZY_OP_NAMES = ('_metal_flash_tri_attn', '_metal_flash_tri_attn_qkvg', '_metal_haiku_layernorm', '_metal_pair_transition_seq', '_metal_tri_mul_out', '_metal_tri_mul_in', '_metal_tri_mul_pg4_out', '_metal_tri_mul_pg4_in', '_metal_flash_tri_attn_batched', '_metal_flash_tri_attn_qkvg_batched', '_metal_tri_mul_pg4_out_batched', '_metal_tri_mul_pg4_in_batched', '_metal_tri_mul_pg4_ln_out', '_metal_tri_mul_pg4_ln_in', '_metal_tri_mul_pg4_ln_out_batched', '_metal_tri_mul_pg4_ln_in_batched', '_metal_tri_mul_v2_out_batched', '_metal_tri_mul_v2_in_batched', 'metal_tri_mul_v2_out', 'metal_tri_mul_v2_in', '_metal_haiku_layernorm_batched', '_metal_pair_transition_batched', 'metal_pair_transition_nax', '_fused_drop_res_add_op', '_fused_gate_drop_res_add_op', '_fused_res_ln_op')


def _ensure_lazy_ops() -> None:
    global _LAZY_OPS_READY
    global _metal_flash_tri_attn, _metal_flash_tri_attn_qkvg
    global _metal_haiku_layernorm, _metal_pair_transition_seq
    global _metal_tri_mul_out, _metal_tri_mul_in
    global _metal_tri_mul_pg4_out, _metal_tri_mul_pg4_in
    global _metal_flash_tri_attn_batched, _metal_flash_tri_attn_qkvg_batched
    global _metal_tri_mul_pg4_out_batched, _metal_tri_mul_pg4_in_batched
    global _metal_tri_mul_pg4_ln_out, _metal_tri_mul_pg4_ln_in
    global _metal_tri_mul_pg4_ln_out_batched, _metal_tri_mul_pg4_ln_in_batched
    global _metal_tri_mul_v2_out_batched, _metal_tri_mul_v2_in_batched
    global metal_tri_mul_v2_out, metal_tri_mul_v2_in
    global _metal_haiku_layernorm_batched, _metal_pair_transition_batched, metal_pair_transition_nax
    global _fused_drop_res_add_op, _fused_gate_drop_res_add_op, _fused_res_ln_op
    if _LAZY_OPS_READY:
        return
    _ensure_jax()
    _metal_flash_tri_attn = jax.custom_vjp(_metal_flash_tri_attn_impl)
    _metal_flash_tri_attn.defvjp(_flash_tri_attn_fwd, _flash_tri_attn_bwd)
    _metal_flash_tri_attn_qkvg = jax.custom_vjp(_metal_flash_tri_attn_qkvg_impl)
    _metal_flash_tri_attn_qkvg.defvjp(_flash_tri_attn_qkvg_fwd, _flash_tri_attn_qkvg_bwd)
    _metal_haiku_layernorm = jax.custom_vjp(_metal_haiku_layernorm_impl)
    _metal_haiku_layernorm.defvjp(_haiku_ln_fwd, _haiku_ln_bwd)
    _metal_pair_transition_seq = jax.custom_vjp(_metal_pair_transition_seq_impl)
    _metal_pair_transition_seq.defvjp(_pair_trans_seq_fwd, _pair_trans_seq_bwd)
    _metal_tri_mul_out = _make_tri_mul_op(incoming=False)
    _metal_tri_mul_in = _make_tri_mul_op(incoming=True)
    _metal_tri_mul_pg4_out = _make_tri_mul_pg4_op(incoming=False)
    _metal_tri_mul_pg4_in = _make_tri_mul_pg4_op(incoming=True)
    _metal_flash_tri_attn_batched = make_batched_flash_tri_attn_op()
    _metal_flash_tri_attn_qkvg_batched = make_batched_flash_tri_attn_qkvg_op()
    _metal_tri_mul_pg4_out_batched = make_batched_tri_mul_pg4_op(incoming=False)
    _metal_tri_mul_pg4_in_batched = make_batched_tri_mul_pg4_op(incoming=True)
    _metal_tri_mul_pg4_ln_out = _make_tri_mul_pg4_ln_op(incoming=False)
    _metal_tri_mul_pg4_ln_in = _make_tri_mul_pg4_ln_op(incoming=True)
    _metal_tri_mul_pg4_ln_out_batched = make_batched_tri_mul_pg4_ln_op(incoming=False)
    _metal_tri_mul_pg4_ln_in_batched = make_batched_tri_mul_pg4_ln_op(incoming=True)
    _metal_tri_mul_v2_out_batched = make_batched_tri_mul_v2_op(incoming=False)
    _metal_tri_mul_v2_in_batched = make_batched_tri_mul_v2_op(incoming=True)
    metal_tri_mul_v2_out = _metal_tri_mul_v2_out_batched
    metal_tri_mul_v2_in = _metal_tri_mul_v2_in_batched
    _metal_haiku_layernorm_batched = make_batched_haiku_layernorm_op()
    _metal_pair_transition_batched = make_batched_pair_transition_op()
    metal_pair_transition_nax = _metal_pair_transition_batched
    _fused_drop_res_add_op = make_fused_drop_res_add_op()
    _fused_gate_drop_res_add_op = make_fused_gate_drop_res_add_op()
    _fused_res_ln_op = make_fused_res_ln_op()
    _LAZY_OPS_READY = True


def __getattr__(name: str):
    if name in _LAZY_OP_NAMES:
        _ensure_lazy_ops()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
