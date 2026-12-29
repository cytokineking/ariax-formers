# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Accelerated Google Cloud TPU kernels and runtime setup for ``ariax-formers``."""
from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ariax_formers.tpu import _pallas_tpu
from ariax_formers.tpu._tpu_tuning import (
    recommended_tpu_attention_route,
    recommended_tpu_unchunked_max_len,  # noqa: F401 - re-exported for callers
)

_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})
_TPU_INFO_CACHE: dict[str, object] = {}


class TpuRuntimePolicy(NamedTuple):
    """Immutable, hashable snapshot of resolved TPU kernel & dispatch controls."""

    tri_attn_impl: str
    tri_attn_block_size: int | None
    tri_attn_bchunk_block_b: int | None
    tri_attn_small_threshold: int | None
    ln_impl: str
    ln_fast_variance: str
    role: str
    chip_version: str
    fast_kernels: bool = True
    flash_attn_enabled: bool = True
    attention_backend: str = "auto"
    role_policy_enabled: bool = True
    fused_qkvg: bool = False
    flat_pair_trans: bool = True
    trimul_mode: str = "stock"
    trimul_channel_first: bool = True
    ln_tile_mode: str = "v2"
    ln_allow_c64: bool = False
    trimul_mosaic: bool = True
    trimul_mosaic_variant: str = "3stage"
    pair_transition_mosaic: bool = True
    opm_mosaic: bool = True
    pair_boundary_mosaic: bool = True
    fast_ipa: str = "centered"
    v5e_save_pallas_max_len: int = 256
    v5e_save_pallas_stride2_max_len: int = 512
    triattn_core: str = "v1.5"
    tpu_remat_w3_tiers: bool = True
    tpu_trimul_resident_n192: bool = True
    tpu_val_template_opt: bool = True
    tpu_val_complex_vmap_b: int | None = None
    tpu_ln_proj_bias: bool = True
    tpu_triattn_fused_v2: bool = True
    tpu_msa_row_bias_pallas: bool = True
    tpu_trimul_resident_save_mode: str = "mid"
    tpu_triattn_resident_n192: bool = True
    tpu_triattn_resident_save_p: bool = False
    design_batch_size: int = 1
    trimul_mosaic_c64: bool = False
    tpu_triattn_fused_v2_c64: bool = False
    triattn_fused_v2_min_n: int = 256
    ln_proj_bias_passthrough: bool = True

    def compiler_key_tuple(self) -> tuple:
        """Return hashable policy tuple omitting ``design_batch_size`` only when serial (``1``)."""
        if self.design_batch_size == 1:
            return tuple(v for f, v in zip(self._fields, self) if f != "design_batch_size")
        return tuple(self)

    @property
    def tri_attn_core_v2(self) -> bool:
        """Both environment selectors describe the same one-pass core."""
        return self.triattn_core == "v1.5"


_TPU_POLICY_CTX: contextvars.ContextVar[TpuRuntimePolicy | None] = contextvars.ContextVar(
    "tc2_tpu_runtime_policy", default=None
)


def active_tpu_runtime_policy() -> TpuRuntimePolicy | None:
    """Return the currently bound immutable ``TpuRuntimePolicy``, if any."""
    return _TPU_POLICY_CTX.get()


@contextlib.contextmanager
def tpu_runtime_policy_context(policy: TpuRuntimePolicy | tuple | None):
    """Bind a frozen ``TpuRuntimePolicy`` so tracing ignores mutable ``os.environ``."""
    token = _TPU_POLICY_CTX.set(policy)  # type: ignore[arg-type]
    try:
        yield
    finally:
        _TPU_POLICY_CTX.reset(token)


from ariax_formers.tpu import _env as _tpu_env


def _get_env(env: Mapping[str, str] | None, name: str, default: str = "") -> str:
    if name == "BC2_FAST_KERNELS":
        return "1" if _tpu_env.afm_fast_kernels_enabled(env=env) else "0"
    return _tpu_env.get_tpu_env(name, default=default, env=env)


def _env_disabled(name: str, env: Mapping[str, str] | None = None) -> bool:
    return _get_env(env, name, "1").strip().lower() in _FALSE_VALUES


_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on"})


def _env_opt_in_enabled(name: str, env: Mapping[str, str] | None = None) -> bool:
    """Require an explicit truthy token for opt-in experimental toggles (blank/garbage -> False)."""
    return _get_env(env, name, "").strip().lower() in _TRUE_VALUES


def _env_enabled(name: str, default: str = "0", env: Mapping[str, str] | None = None) -> bool:
    return _get_env(env, name, default).strip().lower() not in _FALSE_VALUES


def _parse_opt_int(env: Mapping[str, str] | None, name: str, *, min_val: int = 0) -> int | None:
    raw = _get_env(env, name, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
        return val if val >= min_val else None
    except ValueError:
        return None


def _normalize_ln_fast_variance(raw: str) -> str:
    val = str(raw or "match").strip().lower()
    if val in ("1", "true", "yes", "on", "fast"):
        return "fast"
    if val in ("0", "false", "no", "off", "centered"):
        return "centered"
    return "match"


def _normalize_role(role: str | None) -> str:
    r = str(role or "grad").strip().lower()
    return "val" if r in ("val", "eval", "predict", "inference") else "grad"


def _resolve_chip_kind() -> str:
    if not is_tpu_backend():
        return "non_tpu"
    return _pallas_tpu._device_identity()


def _normalize_trimul_mode(raw: str) -> str:
    val = str(raw or "stock").strip().lower()
    if val in ("pg4_autodiff", "pg4_b7_alg", "stock"):
        return val
    if val in _FALSE_VALUES:
        return "stock"
    return "stock"


def _normalize_ln_tile_mode(raw: str) -> str:
    return "legacy" if str(raw or "v2").strip().lower() == "legacy" else "v2"


def resolve_tpu_runtime_policy(
    fast_kernels: bool = True,
    attention_backend: str = "auto",
    *,
    role: str = "grad",
    env: Mapping[str, str] | None = None,
) -> TpuRuntimePolicy:
    """Resolve an immutable, hashable TPU runtime policy capturing all kernel controls."""
    fk = bool(fast_kernels) and not _env_disabled("BC2_FAST_KERNELS", env)
    flash_on = fk and not _env_disabled("BC2_TPU_FLASH_ATTN", env)
    tri_attn_impl = _get_env(env, "BC2_TPU_TRI_ATTN_IMPL", "auto").strip().lower() or "auto"
    raw_bs = _parse_opt_int(env, "BC2_TPU_TRI_ATTN_BLOCK_SIZE", min_val=1)
    tri_attn_block_size = raw_bs if raw_bs in (128, 256) else None
    tri_attn_bchunk_block_b = _parse_opt_int(env, "BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B", min_val=1)
    tri_attn_small_threshold = _parse_opt_int(env, "BC2_TPU_TRI_ATTN_SMALL_THRESHOLD", min_val=0)
    ln_raw = _get_env(env, "BC2_TPU_LN_IMPL", "pallas").strip().lower() or "pallas"
    # Default-on ("pallas" / "auto") when fast_kernels=True; opt out with "stock"/"0"/"off"/"false".
    ln_impl = "pallas" if (fk and ln_raw in ("pallas", "auto", "1", "true", "on")) else "stock"
    ln_fast_var = _normalize_ln_fast_variance(_get_env(env, "BC2_TPU_LN_FAST_VARIANCE", "centered"))
    role_policy_enabled = _env_enabled("BC2_TPU_ROLE_POLICY", default="1", env=env)
    fused_qkvg = fk and _env_enabled("BC2_TPU_FUSED_QKVG", default="0", env=env)
    flat_pair_trans = fk and _env_enabled("BC2_TPU_FLAT_PAIR_TRANS", default="1", env=env)
    trimul_mode = _normalize_trimul_mode(_get_env(env, "BC2_TPU_TRIMUL_MODE", "stock")) if fk else "stock"
    trimul_channel_first = _env_enabled("BC2_TPU_TRIMUL_CHANNEL_FIRST", default="1", env=env)
    ln_tile_mode = _normalize_ln_tile_mode(_get_env(env, "BC2_TPU_LN_TILE_MODE", "v2"))
    ln_allow_c64 = _env_enabled("BC2_TPU_LN_ALLOW_C64", default="0", env=env)
    from ariax_formers.tpu import _hbm_budget as _tpu_val_batch, _pallas_ipa_tpu, _tpu_trimul_resident

    save_mode = _get_env(env, _tpu_trimul_resident.RESIDENT_SAVE_MODE_ENV, "").strip().lower()
    if save_mode not in _tpu_trimul_resident.RESIDENT_SAVE_MODES:
        save_mode = _tpu_trimul_resident.DEFAULT_RESIDENT_SAVE_MODE
    variant = _get_env(env, "BC2_TPU_TRIMUL_MOSAIC_VARIANT", "3stage").strip().lower()
    ipa = _pallas_ipa_tpu._normalize_ipa_mode(_get_env(env, "BC2_TPU_FAST_IPA", "auto"))
    v5e_sp = _parse_opt_int(env, "BC2_TPU_V5E_SAVE_PALLAS_MAX_LEN")
    v5e_sp2 = _parse_opt_int(env, "BC2_TPU_V5E_SAVE_PALLAS_STRIDE2_MAX_LEN")
    chip_version = _resolve_chip_kind()
    triattn_fused_v2_min_n = _triattn_fused_v2_min_n(env, chip_version=chip_version)
    ln_proj_bias_passthrough = _env_enabled("BC2_TPU_LN_PROJ_BIAS_PASSTHROUGH", default="1", env=env)
    return TpuRuntimePolicy(
        tri_attn_impl=tri_attn_impl,
        triattn_core=_pallas_tpu._core_version_from_env(os.environ if env is None else env),
        tpu_remat_w3_tiers=_env_enabled("BC2_TPU_REMAT_W3_TIERS", default="1", env=env),
        tpu_trimul_resident_n192=fk and _env_enabled("BC2_TPU_TRIMUL_RESIDENT_N192", default="1", env=env),
        tpu_ln_proj_bias=fk and _env_enabled("BC2_TPU_LN_PROJ_BIAS", default="1", env=env),
        tpu_triattn_resident_n192=fk and _env_enabled("BC2_TPU_TRIATTN_RESIDENT_N192", default="1", env=env),
        tpu_triattn_resident_save_p=fk and _env_enabled("BC2_TPU_TRIATTN_RESIDENT_SAVE_P", default="0", env=env),
        tpu_triattn_fused_v2=fk and _env_enabled("BC2_TPU_TRIATTN_FUSED_V2", default="1", env=env),
        tpu_msa_row_bias_pallas=fk and _env_enabled("BC2_TPU_MSA_ROW_BIAS_PALLAS", default="1", env=env),
        tpu_trimul_resident_save_mode=save_mode,
        tpu_val_template_opt=fk and _env_enabled("BC2_TPU_VAL_TEMPLATE_OPT", default="1", env=env),
        tpu_val_complex_vmap_b=_tpu_val_batch.parse_tpu_complex_vmap_b(
            _get_env(env, "BC2_TPU_VAL_COMPLEX_VMAP_B", "auto")
        ) if fk else 1,
        tri_attn_block_size=tri_attn_block_size,
        tri_attn_bchunk_block_b=tri_attn_bchunk_block_b,
        tri_attn_small_threshold=tri_attn_small_threshold,
        ln_impl=ln_impl,
        ln_fast_variance=ln_fast_var,
        role=_normalize_role(role),
        chip_version=chip_version,
        fast_kernels=fk,
        flash_attn_enabled=flash_on,
        attention_backend=str(attention_backend or "auto").strip().lower() or "auto",
        role_policy_enabled=role_policy_enabled,
        fused_qkvg=fused_qkvg,
        flat_pair_trans=flat_pair_trans,
        trimul_mode=trimul_mode,
        trimul_channel_first=trimul_channel_first,
        ln_tile_mode=ln_tile_mode,
        ln_allow_c64=ln_allow_c64,
        trimul_mosaic=fk and _env_enabled("BC2_TPU_TRIMUL_MOSAIC", default="1", env=env),
        trimul_mosaic_variant="monolithic" if variant == "monolithic" else "3stage",
        trimul_mosaic_c64=fk and _env_opt_in_enabled("BC2_TPU_TRIMUL_MOSAIC_C64", env=env),
        tpu_triattn_fused_v2_c64=fk and _env_opt_in_enabled("BC2_TPU_TRIATTN_FUSED_V2_C64", env=env),
        triattn_fused_v2_min_n=triattn_fused_v2_min_n,
        ln_proj_bias_passthrough=ln_proj_bias_passthrough,
        pair_transition_mosaic=fk and _env_enabled("BC2_TPU_PAIR_TRANSITION_MOSAIC", default="1", env=env),
        opm_mosaic=fk and _env_enabled("BC2_TPU_OPM_MOSAIC", default="1", env=env),
        pair_boundary_mosaic=fk and _env_enabled("BC2_TPU_PAIR_BOUNDARY_MOSAIC", default="1", env=env),
        fast_ipa=ipa if fk else "off",
        v5e_save_pallas_max_len=256 if v5e_sp is None else v5e_sp,
        v5e_save_pallas_stride2_max_len=512 if v5e_sp2 is None else v5e_sp2,
    )


def is_tpu_backend() -> bool:
    """Return True when JAX's active default backend is TPU."""
    return _pallas_tpu._is_tpu()


def tpu_info():
    """Return cached jax.experimental.pallas.tpu.TpuInfo or fallback metadata."""
    if not is_tpu_backend():
        return None
    if "info" not in _TPU_INFO_CACHE:
        try:
            from jax.experimental.pallas import tpu as pltpu
            _TPU_INFO_CACHE["info"] = pltpu.get_tpu_info()
        except Exception:
            _TPU_INFO_CACHE["info"] = None
    ti = _TPU_INFO_CACHE["info"]
    if ti is not None:
        return ti
    from ariax_formers.tpu import _tpu
    import types

    device_kind = None
    try:
        device_kind = getattr(jax.devices()[0], "device_kind", None)
    except Exception:
        pass
    vmem, cores, mxu, chip = _tpu.resolve_tpu_hw_fallback(device_kind=device_kind)
    if chip == "tpu":
        return None
    return types.SimpleNamespace(
        chip_version=chip,
        num_cores=cores,
        mxu_column_size=mxu,
        vmem_capacity_bytes=vmem,
        is_megacore=(cores >= 2),
        generation=None,
        hbm_capacity_bytes=None,
    )


def tpu_device_info() -> dict:
    """Return structured metadata for the active Cloud TPU device and runtime."""
    info = {
        "is_tpu": is_tpu_backend(),
        "device_kind": None,
        "chip_version": None,
        "generation": None,
        "mxu_column_size": None,
        "vmem_mib": None,
        "hbm_gib": None,
        "jax_version": _pallas_tpu._pkg_version("jax", default=None),
        "jaxlib_version": _pallas_tpu._pkg_version("jaxlib", default=None),
        "libtpu_version": _pallas_tpu._pkg_version("libtpu", default=None),
        "accelerator_type_env": os.environ.get("TPU_ACCELERATOR_TYPE") or None,
        "libtpu_init_args": os.environ.get("LIBTPU_INIT_ARGS", "").strip() or None,
    }
    if not info["is_tpu"]:
        return info
    try:
        info["device_kind"] = getattr(jax.devices()[0], "device_kind", None)
    except Exception:
        pass
    ti = tpu_info()
    if ti is not None:
        cv = getattr(ti, "chip_version", None)
        info["chip_version"] = getattr(cv, "value", str(cv)) if cv is not None else None
        info["generation"] = getattr(ti, "generation", None)
        info["mxu_column_size"] = getattr(ti, "mxu_column_size", None)
        vmem_b = getattr(ti, "vmem_capacity_bytes", None)
        if vmem_b:
            info["vmem_mib"] = round(float(vmem_b) / (1024.0 ** 2), 1)
        hbm_b = getattr(ti, "hbm_capacity_bytes", None)
        if hbm_b:
            info["hbm_gib"] = round(float(hbm_b) / (1024.0 ** 3), 2)
    else:
        from ariax_formers.tpu import _tpu

        vmem_b, _cores, mxu, chip = _tpu.query_tpu_hw_info(jax_mod=jax)
        info["chip_version"] = chip if chip != "tpu" else None
        info["mxu_column_size"] = mxu
        info["vmem_mib"] = round(float(vmem_b) / (1024.0 ** 2), 1)
    return info


def is_tpu_v5p() -> bool:
    """Return True when running on Cloud TPU v5p (Megacore dual-TensorCore)."""
    if not is_tpu_backend():
        return False
    ti = tpu_info()
    if ti is not None:
        cv = getattr(ti, "chip_version", None)
        label = str(getattr(cv, "value", cv) or "").strip().lower()
        if "v5p" in label or label == "5p":
            return True
    try:
        dk = str(getattr(jax.devices()[0], "device_kind", "") or "").strip().lower()
        if "v5p" in dk or dk == "tpu v5":
            return True
    except Exception:
        pass
    ck = _resolve_chip_kind().strip().lower()
    return "v5p" in ck or ck == "tpu v5"


def tpu_needs_prev_layernorm_barrier() -> bool:
    """Return True on TPU v5p Megacore where ``prev_*`` LayerNorm needs an input barrier.

    On libtpu 0.0.40..0.0.48.1 (TPU v5p Megacore), fusing recycle ``prev_pair``
    directly into ``prev_pair_norm`` triggers a fatal ``fusion_emitter.cc:431``
    ``MegacoreTransformWindow`` check failure. A zero-cost
    ``jax.lax.optimization_barrier`` on the input of ``prev_*`` recycling LayerNorms
    prevents the cross-recycle fusion without altering numerics or non-v5p graphs.
    """
    if not is_tpu_v5p():
        return False
    return not _env_disabled("BC2_TPU_V5P_PREV_LN_BARRIER")


def effective_tpu_hbm_gib() -> float:
    """Return usable per-device TPU HBM budget in GiB (0.0 if unknown)."""
    if not is_tpu_backend():
        return 0.0
    try:
        stats = jax.devices()[0].memory_stats() or {}
        b_lim = stats.get("bytes_limit")
        if b_lim and int(b_lim) > 0:
            return float(b_lim) / (1024.0 ** 3)
    except Exception:
        pass
    ti = tpu_info()
    if ti is not None:
        hbm_b = getattr(ti, "hbm_capacity_bytes", None)
        if hbm_b and int(hbm_b) > 0:
            est_gib = float(hbm_b) * 0.92 / (1024.0 ** 3)
            # On v5p Megacore, tpu_info().hbm_capacity_bytes reports per-core HBM
            # (~47.96 GiB) while each logical JAX device spans 2 cores (~95.73 GiB).
            if is_tpu_v5p() and est_gib < 64.0:
                est_gib *= 2.0
            return est_gib
    return 0.0


def _tpu_tri_attn_impl_env() -> str:
    policy = active_tpu_runtime_policy()
    if policy is not None:
        return str(policy.tri_attn_impl).strip().lower() or "auto"
    return _tpu_env.get_tpu_env("BC2_TPU_TRI_ATTN_IMPL", "auto").strip().lower() or "auto"


def tpu_tri_attn_available(plan=None, *, bias_dtype=None, require_all: bool = True) -> bool:
    """Return True if Pallas Mosaic TPU Flash Triangle Attention is present and qualified."""
    policy = active_tpu_runtime_policy()
    flash_allowed = bool(policy.flash_attn_enabled) if policy is not None else (not _env_disabled("BC2_TPU_FLASH_ATTN"))
    if not flash_allowed or not is_tpu_backend():
        return False
    if _tpu_tri_attn_impl_env() in ("xla", "chunked", "stock"):
        return False
    if plan is not None:
        tb_dt = jnp.bfloat16 if bias_dtype is None else jnp.dtype(bias_dtype)
        return bool(_pallas_tpu.qualify_tpu_tri_attn_for_plan(plan, bias_dtype=tb_dt))
    if not require_all:
        return bool(_pallas_tpu.qualify_tpu_tri_attn(require_all=False))
    return bool(_pallas_tpu.tpu_tri_attn_selftest_ok())


def active_tpu_role_policy_enabled() -> bool:
    """Return True when role- and chip-aware small-shape attention dispatch is enabled."""
    policy = active_tpu_runtime_policy()
    if policy is not None:
        return bool(policy.role_policy_enabled)
    return _env_enabled("BC2_TPU_ROLE_POLICY", default="1")


def fused_qkvg_enabled() -> bool:
    """Return True when opt-in fused flat-2D self-attention QKVG/QKV projection is enabled (default False)."""
    policy = active_tpu_runtime_policy()
    if policy is not None:
        return bool(policy.fast_kernels and policy.fused_qkvg)
    return (not _env_disabled("BC2_FAST_KERNELS")) and _env_enabled("BC2_TPU_FUSED_QKVG", default="0")


def flat_pair_trans_enabled() -> bool:
    """Return True when flat-2D TPU PairTransition GEMMs are enabled (default True)."""
    policy = active_tpu_runtime_policy()
    if policy is not None:
        return bool(policy.fast_kernels and policy.flat_pair_trans)
    return (not _env_disabled("BC2_FAST_KERNELS")) and _env_enabled("BC2_TPU_FLAT_PAIR_TRANS", default="1")


def project_self_attn_qkvg(
    q_data: jax.Array,
    q_weights: jax.Array,
    k_weights: jax.Array,
    v_weights: jax.Array,
    gating_weights: jax.Array | None = None,
    gating_bias: jax.Array | None = None,
    *,
    fused: bool | None = None,
):
    """Project self-attention ``(Q, K, V[, G])`` using one flat-2D GEMM on TPU.

    Fuses ``[w_q, w_k, w_v, w_g]`` into ``[C, 4*H*D]`` (or ``[C, 3*H*D]`` when
    ``gating_weights is None``), reading ``q_data`` once and doubling v6e
    ``256x256`` MXU utilization for ``C=128, H=4, D=32`` (``[128, 512]``) and
    ``C=64, H=4, D=16`` (``[64, 256]``). Does not modify any Haiku parameter names.
    """
    use_fused = fused_qkvg_enabled() if fused is None else bool(fused)
    gated = gating_weights is not None
    if not use_fused:
        q_raw = jnp.einsum("bqa,ahc->bqhc", q_data, q_weights)
        k_raw = jnp.einsum("bka,ahc->bkhc", q_data, k_weights)
        v_raw = jnp.einsum("bka,ahc->bkhc", q_data, v_weights)
        if not gated:
            return q_raw, k_raw, v_raw, None
        gate_pre = jnp.einsum("bqc,chv->bqhv", q_data, gating_weights)
        if gating_bias is not None:
            gate_pre = gate_pre + gating_bias
        return q_raw, k_raw, v_raw, gate_pre

    bsz, n_qo, c_in = int(q_data.shape[0]), int(q_data.shape[1]), int(q_data.shape[2])
    num_head, kd = int(q_weights.shape[1]), int(q_weights.shape[2])
    hd = num_head * kd
    q_2d = q_data.reshape((bsz * n_qo, c_in))
    mats = [
        q_weights.reshape((c_in, hd)),
        k_weights.reshape((c_in, hd)),
        v_weights.reshape((c_in, hd)),
    ]
    if gated:
        mats.append(gating_weights.reshape((c_in, hd)))
    w_cat = jnp.concatenate(mats, axis=1)
    proj = jnp.dot(q_2d, w_cat)
    parts = jnp.split(proj, 4 if gated else 3, axis=-1)
    q_raw = parts[0].reshape((bsz, n_qo, num_head, kd))
    k_raw = parts[1].reshape((bsz, n_qo, num_head, kd))
    v_raw = parts[2].reshape((bsz, n_qo, num_head, kd))
    if not gated:
        return q_raw, k_raw, v_raw, None
    gate_pre = parts[3].reshape((bsz, n_qo, num_head, kd))
    if gating_bias is not None:
        gate_pre = gate_pre + gating_bias
    return q_raw, k_raw, v_raw, gate_pre


def _classify_tpu_attention_op(attn_module) -> str:
    """Classify an Attention module call site as triangle, MSA-row, or generic."""
    parts: list[str] = []
    mod_name = str(getattr(attn_module, "name", "") or "")
    if mod_name:
        parts.append(mod_name)
    try:
        import haiku as hk
        cur = hk.experimental.current_name()
        if cur:
            parts.append(str(cur))
    except Exception:
        pass
    joined = "/".join(parts).lower()
    if "triangle_attention" in joined:
        return "triangle_attention"
    if "msa_row_attention" in joined:
        return "msa_row_attention"
    return "generic_attention"


def _bias_is_hard_mask(bias, op_kind: str, attn_module) -> bool:
    """Return True only when converting additive ``bias`` to a boolean mask is safe."""
    bias_dtype = getattr(bias, "dtype", None)
    if bias_dtype is not None and jnp.issubdtype(bias_dtype, jnp.bool_):
        return True
    if not isinstance(bias, jax.core.Tracer):
        try:
            return bool(jnp.all((bias == 0.0) | (bias <= -1e4)))
        except Exception:
            return False
    # Inside JAX tracing, AF2 TriangleAttention and MSARowAttentionWithPairBias
    # construct hard {0, -1e9} masks.
    return op_kind in ("triangle_attention", "msa_row_attention") or bool(
        getattr(attn_module, "_tpu_hard_mask_bias", False)
    )


def tpu_attention_forward(attn_module, q_data, m_data, bias, nonbatched_bias=None):
    """TPU Attention dispatch with Pallas Mosaic TPU Triangle Attention.

    Returns None when the call should fall through to stock Attention.__call__
    (e.g., cross-attention, gating=False, explicit non-Pallas backend, soft biases).
    """
    if not is_tpu_backend():
        return None
    if not (q_data is m_data and attn_module.config.gating):
        return None
    if q_data.ndim != 3 or q_data.dtype != jnp.bfloat16:
        return None

    key_dim = attn_module.config.get("key_dim", int(q_data.shape[-1]))
    value_dim = attn_module.config.get("value_dim", int(m_data.shape[-1]))
    num_head = attn_module.config.num_head
    if key_dim % num_head != 0 or value_dim % num_head != 0:
        return None
    kd, vd = key_dim // num_head, value_dim // num_head
    if kd != vd:
        return None

    bsz, n_qo, c_in = int(q_data.shape[0]), int(q_data.shape[1]), int(q_data.shape[2])
    n_kv = int(m_data.shape[1])

    policy = active_tpu_runtime_policy()
    fk = bool(attn_module.global_config.get("fast_kernels", True))
    configured_backend = attn_module.global_config.get("attention_backend", "stock")
    requested_backend = attn_module.global_config.get("requested_attention_backend", configured_backend)
    impl_env = _tpu_tri_attn_impl_env()
    role = (
        "val"
        if bool(attn_module.global_config.get("validation_mode", False))
        else (policy.role if policy is not None else "grad")
    )
    role_impl_override: str | None = None
    role_route_override: str | None = None
    override_mode = _pallas_tpu._active_mode_override()

    if configured_backend in ("xla", "stock", "chunked"):
        effective_backend = configured_backend
        allow_native_tri = False
    elif impl_env in ("xla", "chunked", "stock"):
        effective_backend = impl_env
        allow_native_tri = False
    else:
        effective_backend = configured_backend
        allow_native_tri = configured_backend in ("pallas", "auto")
        if requested_backend == "auto" and impl_env == "auto" and override_mode is None:
            if active_tpu_role_policy_enabled():
                ti = tpu_info()
                chip_version = policy.chip_version if policy is not None else _resolve_chip_kind()
                mxu_size = getattr(ti, "mxu_column_size", None) if ti is not None else None
                from ariax_formers.tpu import _pallas_tpu_ops

                class _LnProbe:
                    axis = (-1,)
                    param_axis = None
                    use_fast_variance = False

                query_ln_fv = _pallas_tpu_ops.resolve_ln_use_fast_variance(_LnProbe())
                ln_mode = active_tpu_layernorm_mode(fk, use_fast_variance=query_ln_fv)
                if ln_mode == "pallas":
                    if c_in == 64:
                        # Decoupled from BC2_TPU_LN_ALLOW_C64 (default 0 on v6e-1): Template C=64
                        # TriAttn stays on Pallas at val N=192 while C=64 LN stays on stock XLA.
                        if n_qo == 256 or bsz < _pallas_tpu_ops.MIN_PALLAS_LN_BATCH:
                            ln_mode = "stock"
                        elif (
                            _pallas_tpu_ops.allow_pallas_ln_c64()
                            and _pallas_tpu_ops._is_tpu_backend()
                            and not _pallas_tpu_ops.tpu_layernorm_c64_selftest_ok(
                                use_fast_variance=query_ln_fv
                            )
                        ):
                            ln_mode = "stock"
                    elif not _pallas_tpu_ops.tpu_layernorm_eligible(_LnProbe(), q_data):
                        ln_mode = "stock"
                role_route = recommended_tpu_attention_route(
                    chip_kind=chip_version,
                    mxu_column_size=mxu_size,
                    role=role,
                    seq_len=n_qo,
                    heads=num_head,
                    head_dim=kd,
                    ln_mode=ln_mode,
                    channels=c_in,
                )
                if role_route in ("stock", "chunked", "xla"):
                    effective_backend = role_route
                    role_route_override = role_route
                    allow_native_tri = False
                elif role_route == "bchunk":
                    role_impl_override = "bchunk"
        if (
            allow_native_tri
            and impl_env == "auto"
            and override_mode is None
            and role_impl_override is None
            and policy is not None
            and policy.tri_attn_small_threshold is not None
            and n_qo < int(policy.tri_attn_small_threshold)
        ):
            role_impl_override = "bchunk"

    op_kind = _classify_tpu_attention_op(attn_module)
    tri_shape_ok = (
        allow_native_tri
        and nonbatched_bias is not None
        and bsz >= 16
        and n_qo == n_kv
        and n_qo >= 16
        and kd in (16, 32)
        and bias.ndim == 4
        and bias.shape[1] == 1
        and bias.shape[2] == 1
        and bias.shape[3] == n_kv
        and (bias.shape[0] == bsz or bias.shape[0] == 1)
        and nonbatched_bias.ndim == 3
        and nonbatched_bias.shape == (num_head, n_qo, n_kv)
        and _bias_is_hard_mask(bias, op_kind, attn_module)
    )

    resolved_plan = None
    use_pallas_tri = False
    if tri_shape_ok:
        override_impl = (
            _pallas_tpu._MODE_TO_IMPL.get(override_mode, override_mode)
            if override_mode is not None
            else None
        )
        eff_impl = override_impl or role_impl_override or impl_env
        bs = policy.tri_attn_block_size if policy is not None else None
        bb = (
            policy.tri_attn_bchunk_block_b
            if policy is not None
            else _parse_opt_int(None, "BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B", min_val=1)
        )
        resolved_plan = _pallas_tpu.select_tpu_tri_attn_plan(
            bsz,
            num_head,
            kd,
            n_qo,
            bias_dtype_bytes=int(jnp.dtype(nonbatched_bias.dtype).itemsize),
            impl=eff_impl,
            role=role,
            block_size=bs,
            bchunk_block_b=bb,
        )
        use_pallas_tri = bool(tpu_tri_attn_available(resolved_plan, bias_dtype=nonbatched_bias.dtype))

    role_redirect = role_route_override is not None and effective_backend != configured_backend
    if not use_pallas_tri and not role_redirect:
        return None

    import haiku as hk
    from ariax_formers.tpu._af2_compat import accel
    from ariax_formers.tpu._af2_compat import glorot_uniform

    q_weights = hk.get_parameter("query_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    k_weights = hk.get_parameter("key_w", shape=(c_in, num_head, kd), dtype=q_data.dtype, init=glorot_uniform())
    v_weights = hk.get_parameter("value_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=glorot_uniform())
    gating_weights = hk.get_parameter(
        "gating_w", shape=(c_in, num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    gating_bias = hk.get_parameter(
        "gating_b", shape=(num_head, vd), dtype=q_data.dtype, init=hk.initializers.Constant(1.0)
    )

    q_raw, k_raw, v_raw, gate_pre = project_self_attn_qkvg(
        q_data,
        q_weights,
        k_weights,
        v_weights,
        gating_weights,
        gating_bias,
    )
    scale = float(kd) ** (-0.5)

    if use_pallas_tri:
        tri_mask = bias[:, 0, 0, :] if jnp.issubdtype(bias.dtype, jnp.bool_) else (bias[:, 0, 0, :] > -1e4)
        if tri_mask.shape[0] == 1 and bsz > 1:
            tri_mask = jnp.broadcast_to(tri_mask, (bsz, n_kv))
        _pallas_tpu._record_dispatch_event(
            {
                "via": "tpu_attention_forward",
                "op_kind": op_kind,
                "role": role,
                "requested_backend": requested_backend,
                "shape": (bsz, num_head, kd, n_qo),
            }
        )
        plan_mode = resolved_plan["mode"] if resolved_plan is not None else role_impl_override
        block_size = (
            int(resolved_plan["block_q"])
            if (resolved_plan is not None and plan_mode == "tiled_3pass")
            else (policy.tri_attn_block_size if policy is not None else None)
        )
        bchunk_block_b = (
            int(resolved_plan["block_b"])
            if (resolved_plan is not None and plan_mode == "bchunk")
            else (
                policy.tri_attn_bchunk_block_b
                if policy is not None
                else _parse_opt_int(None, "BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B", min_val=1)
            )
        )
        out = _pallas_tpu.tpu_triangle_attention_bhds(
            jnp.transpose(q_raw, (0, 2, 3, 1)),
            jnp.transpose(k_raw, (0, 2, 3, 1)),
            jnp.transpose(v_raw, (0, 2, 3, 1)),
            nonbatched_bias,
            tri_mask,
            scale=scale,
            impl=str(plan_mode) if plan_mode else None,
            block_size=block_size,
            bchunk_block_b=bchunk_block_b,
        )
        weighted_avg = jnp.transpose(out, (0, 3, 1, 2))
    else:
        attend_backend = "chunked" if effective_backend in ("auto", "pallas") else effective_backend
        weighted_avg = accel.attend(
            q_raw * jnp.asarray(scale, dtype=q_data.dtype),
            k_raw,
            v_raw,
            bias,
            nonbatched_bias,
            backend=attend_backend,
            chunk_size=attn_module.global_config.get("attention_chunk_size", 256),
        )

    weighted_avg = weighted_avg * jax.nn.sigmoid(gate_pre)
    init = hk.initializers.Constant(0.0) if attn_module.global_config.zero_init else glorot_uniform()
    o_weights = hk.get_parameter(
        "output_w", shape=(num_head, vd, attn_module.output_dim), dtype=q_data.dtype, init=init
    )
    o_bias = hk.get_parameter(
        "output_b", shape=(attn_module.output_dim,), dtype=q_data.dtype, init=hk.initializers.Constant(0.0)
    )
    return jnp.einsum("bqhc,hco->bqo", weighted_avg, o_weights) + o_bias


_UNSET = object()


def _active_ln_fast_variance_arg() -> bool | None:
    policy = active_tpu_runtime_policy()
    raw = policy.ln_fast_variance if policy is not None else _tpu_env.get_tpu_env("BC2_TPU_LN_FAST_VARIANCE", "centered")
    ln_fv = _normalize_ln_fast_variance(raw)
    return True if ln_fv == "fast" else (False if ln_fv == "centered" else None)


def active_tpu_layernorm_mode(
    fast_kernels: bool = True,
    *,
    use_fast_variance: bool | None | object = _UNSET,
) -> str:
    """Resolve effective TPU LayerNorm backend (default: 'pallas' when fast_kernels=True; opt-out 'stock')."""
    if not fast_kernels or not is_tpu_backend():
        return "stock"
    policy = active_tpu_runtime_policy()
    if policy is not None:
        if not policy.fast_kernels:
            return "stock"
        req = str(policy.ln_impl).strip().lower()
    else:
        if _env_disabled("BC2_FAST_KERNELS"):
            return "stock"
        req = _tpu_env.get_tpu_env("BC2_TPU_LN_IMPL", "pallas").strip().lower() or "pallas"
    if req not in ("pallas", "auto", "1", "true", "on"):
        return "stock"
    from ariax_formers.tpu import _pallas_tpu_ops

    if _pallas_tpu_ops._is_tpu_backend():
        fv_arg = _active_ln_fast_variance_arg() if use_fast_variance is _UNSET else use_fast_variance
        if not _pallas_tpu_ops.tpu_layernorm_selftest_ok(use_fast_variance=fv_arg):
            return "stock"
    return "pallas"


def tpu_layernorm_forward(ln_module, x):
    """Optional opt-in Pallas Mosaic TPU BF16 LayerNorm hook (default: stock XLA VPU)."""
    from ariax_formers.tpu import _pallas_tpu_ops

    ln_fv = _pallas_tpu_ops.resolve_ln_use_fast_variance(ln_module)
    if active_tpu_layernorm_mode(fast_kernels=True, use_fast_variance=ln_fv) != "pallas":
        return None
    return _pallas_tpu_ops.tpu_layernorm_forward(ln_module, x)


def _mosaic_policy(gc) -> TpuRuntimePolicy | None:
    from ariax_formers.tpu._af2_compat import accel

    if not is_tpu_backend() or not gc.get("fast_kernels", True) or not accel.fast_kernels_enabled():
        return None
    policy = active_tpu_runtime_policy() or resolve_tpu_runtime_policy()
    return policy if policy.fast_kernels else None


def _bf16_square_pair(x, *, allow_c64: bool = False) -> bool:
    if x.ndim != 3 or x.dtype != jnp.bfloat16 or x.shape[1] != x.shape[0]:
        return False
    return x.shape[2] == 128 or (allow_c64 and x.shape[2] == 64)


def _bf16_pair(x) -> bool:
    return _bf16_square_pair(x, allow_c64=False)


def _tpu_ln_params(name, channels):
    import haiku as hk

    with hk.experimental.name_scope(name):
        scale = hk.get_parameter("scale", (channels,), jnp.float32, init=hk.initializers.Constant(1.0))
        offset = hk.get_parameter("offset", (channels,), jnp.float32, init=hk.initializers.Constant(0.0))
    return scale, offset


def _trimul_variant(policy, pair):
    if not policy.trimul_mosaic:
        return None
    c = int(pair.shape[-1])
    if c < 128 and not (c == 64 and policy.trimul_mosaic_c64):
        return None
    if pair.shape[0] >= 256:
        return "3stage"
    if c == 128 and policy.trimul_mosaic_variant == "monolithic":
        from ariax_formers.tpu import _pallas_trimul_mosaic

        if _pallas_trimul_mosaic.can_use_pallas_trimul_mosaic(pair, variant="monolithic"):
            return "monolithic"
    return None


def tpu_tri_mul_mosaic_forward(tm_module, left_act, left_mask, *, drop_scale=None, residual_add=False):
    """Default to three stages for large pairs. Monolithic is a small-pair opt-in."""
    policy = _mosaic_policy(tm_module.global_config)
    if policy is None or not _bf16_square_pair(left_act, allow_c64=policy.trimul_mosaic_c64):
        return None
    variant = _trimul_variant(policy, left_act)
    if variant is None or (left_act.shape[-1] == 64 and variant != "3stage"):
        return None
    from ariax_formers.tpu import _pallas_trimul_mosaic

    return _pallas_trimul_mosaic.tpu_tri_mul_mosaic_forward(
        tm_module, left_act, left_mask, variant=variant,
        drop_scale=drop_scale, residual_add=residual_add,
        use_fast_variance=False if residual_add else _active_ln_fast_variance_arg(),
    )


def _opm_mosaic_max_n_msa(*, needs_backward: bool, env: Mapping[str, str] | None = None) -> int:
    """Overridable OPM Mosaic MSA-depth cap (v6e: S=16 F+B 0.73x, S=128 0.39x/0.18x)."""
    if needs_backward:
        raw = _parse_opt_int(env, "AFM_TPU_OPM_MOSAIC_MAX_N_MSA_FB", min_val=1)
        return int(raw) if raw is not None else 8
    raw = _parse_opt_int(env, "AFM_TPU_OPM_MOSAIC_MAX_N_MSA_FWD", min_val=1)
    return int(raw) if raw is not None else 16


def can_use_pallas_opm_epilogue(
    gc,
    act,
    mask,
    outer_channels,
    output_channels,
    *,
    needs_backward: bool | None = None,
) -> bool:
    if (act.ndim != 3 or act.dtype != jnp.bfloat16 or int(act.shape[0]) < 1
            or mask.shape != act.shape[:2] or outer_channels != 32 or output_channels != 128):
        return False
    policy = _mosaic_policy(gc)
    if policy is None or not policy.opm_mosaic:
        return False
    eff_need_bwd = _needs_backward(gc, policy) if needs_backward is None else bool(needs_backward)
    return int(act.shape[0]) <= _opm_mosaic_max_n_msa(needs_backward=eff_need_bwd)


def tpu_outer_product_mean_forward(module, msa, mask, pair, safe_key, use_dropout, **kwargs):
    """Fuse only an immediate OPM residual. Deferred updates bypass dropout_wrapper."""
    gc, cfg = module.global_config, module.config
    if (not _bf16_pair(pair) or pair.shape[0] != msa.shape[1]
            or not can_use_pallas_opm_epilogue(gc, msa, mask, cfg.num_outer_channel, module.num_output_channel)):
        return None
    ones = _pair_dropout_input(pair, cfg, gc, use_dropout)
    return module(msa, mask, tpu_residual=pair,
                  tpu_drop_scale=_pair_dropout(ones, cfg, safe_key, use_dropout), **kwargs)


def tpu_opm_epilogue_forward(
    left,
    right,
    output_w,
    output_b,
    mask,
    opm_inv_norm,
    *,
    x_res=None,
    drop_scale=None,
    needs_backward: bool | None = None,
):
    """Apply the reciprocal once to the complete projection, including its bias."""
    from ariax_formers.tpu import _pallas_tpu_ops

    if opm_inv_norm is None:
        norm = jnp.einsum("abc,adc->bdc", mask, mask)
        opm_inv_norm = jnp.reciprocal((1e-3 + norm).astype(jnp.float32))
    policy = active_tpu_runtime_policy()
    eff_need_bwd = (
        (policy.role != "val" if policy is not None else True)
        if needs_backward is None
        else bool(needs_backward)
    )
    if int(left.shape[0]) > _opm_mosaic_max_n_msa(needs_backward=eff_need_bwd):
        n = int(left.shape[1])
        inv_2d = opm_inv_norm if opm_inv_norm.shape == (n, n) else opm_inv_norm.reshape((n, n))
        out_dt = x_res.dtype if x_res is not None else left.dtype
        return _pallas_tpu_ops._opm_chunked_factorized_fallback(
            left, right, output_w, output_b, inv_2d, x_res,
            drop_scale=drop_scale, round_delta=bool(x_res is not None or drop_scale is not None),
            out_dtype=out_dt,
        )
    return _pallas_tpu_ops.pallas_opm_epilogue_bf16(
        left, right, output_w, output_b, opm_inv_norm,
        x_res=x_res, residual_add=x_res is not None, drop_scale=drop_scale,
    )


def _pair_dropout_input(pair, cfg, gc, use_dropout):
    """Broadcast-sized input for applying stock dropout to obtain a scale."""
    from ariax_formers.tpu._af2_compat import load_prng
    prng = load_prng()

    if prng.should_skip_dropout(getattr(cfg, "dropout_rate", 0.0), gc, use_dropout):
        return None
    shape = list(pair.shape)
    if cfg.shared_dropout:
        shape[0 if cfg.orientation == "per_row" else 1] = 1
    return jnp.ones(shape, jnp.float32)


def _pair_dropout(x, cfg, safe_key, use_dropout):
    if x is None:
        return None
    from ariax_formers.tpu._af2_compat import load_modules
    modules = load_modules()

    dim = (0 if cfg.orientation == "per_row" else 1) if cfg.shared_dropout else None
    return modules.apply_dropout(
        tensor=x, safe_key=safe_key, rate=jnp.where(use_dropout, cfg.dropout_rate, 0), broadcast_dim=dim
    )


def _needs_backward(gc, policy):
    return (policy.role != "val" and gc.get("is_training", True)
            and not gc.get("validation_mode", False) and not gc.get("intermediate_recycle", False)
            and not gc.get("rec0", False))


def resident_trimul_save_mode(policy, n):
    mode = policy.tpu_trimul_resident_save_mode
    if policy.design_batch_size < 2:
        return mode
    from ariax_formers.tpu import _hbm_budget as _tpu_batched_design

    return _tpu_batched_design.select_batched_resident_trimul_save_mode(
        mode, padded_len=n, batch_size=policy.design_batch_size, usable_hbm_gib=effective_tpu_hbm_gib(),
    )


def _trimul_resident_min_align(env: Mapping[str, str] | None = None) -> int:
    """Default 32-aligned length gate for trimul_resident (overrideable to 8/16)."""
    raw = _parse_opt_int(env, "AFM_TPU_TRIMUL_RESIDENT_ALIGN", min_val=8)
    return int(raw) if raw is not None and raw in (8, 16, 32) else 32


def tpu_resident_trimul_inputs(gc, pair, mask, config, use_dropout):
    """Check the full VMEM plan, including masks, before consuming either key."""
    n = int(pair.shape[0]) if getattr(pair, "ndim", 0) == 3 else 0
    align = _trimul_resident_min_align()
    if not _bf16_pair(pair) or n > 192 or n < align or (n % align) != 0 or gc.get("use_cueq", False):
        return None
    policy = _mosaic_policy(gc)
    if (policy is None or not policy.tpu_trimul_resident_n192 or policy.trimul_mode != "stock"
            or policy.trimul_mosaic_variant == "monolithic"):
        return None
    from ariax_formers.tpu import _tpu_trimul_resident

    out, inc = config.triangle_multiplication_outgoing, config.triangle_multiplication_incoming
    if out.num_intermediate_channel != inc.num_intermediate_channel:
        return None
    drops = tuple(_pair_dropout_input(pair, cfg, gc, use_dropout) for cfg in (out, inc))
    save_mode = resident_trimul_save_mode(policy, n)
    need_saved = save_mode != "none" and _needs_backward(gc, policy)
    if _tpu_trimul_resident.can_use_trimul_out_in_resident_n192(
        pair, pair_mask=mask, eq_out=out.equation, eq_in=inc.equation,
        c_mid=out.num_intermediate_channel, drop_out=drops[0], drop_in=drops[1],
        save_mid=None, save_mode=save_mode, need_saved=need_saved,
    ):
        return drops, save_mode, need_saved
    return None


def tpu_resident_trimul_forward(gc, pair, mask, config, inputs, sub_keys, use_dropout):
    n = int(pair.shape[0]) if getattr(pair, "ndim", 0) == 3 else 0
    align = _trimul_resident_min_align()
    if n > 192 or n < align or (n % align) != 0:
        return None
    from ariax_formers.tpu import _tpu_trimul_resident

    drops, save_mode, need_saved = inputs
    plan = _tpu_trimul_resident.select_trimul_resident_plan(n, int(pair.shape[-1]), save_mode=save_mode)
    if plan.bi_fwd <= 0 or plan.bi_bwd <= 0 or (n % plan.bi_fwd) != 0 or (n % plan.bi_bwd) != 0:
        return None
    from ariax_formers.tpu._af2_compat import load_modules
    modules = load_modules()

    out, inc = config.triangle_multiplication_outgoing, config.triangle_multiplication_incoming
    return _tpu_trimul_resident.tpu_trimul_out_in_resident_forward(
        modules.TriangleMultiplication(out, gc, name="triangle_multiplication_outgoing"),
        modules.TriangleMultiplication(inc, gc, name="triangle_multiplication_incoming"),
        pair, mask,
        drop_out=_pair_dropout(drops[0], out, next(sub_keys), use_dropout),
        drop_in=_pair_dropout(drops[1], inc, next(sub_keys), use_dropout),
        residual_in=True, save_mid=None, save_mode=save_mode, need_saved=need_saved,
        use_fast_variance=False,
    )


def tpu_deferred_pair_updates(gc, pair, config, use_dropout):
    """Only defer a residual when the next module can consume it in a centered LN."""
    if not _bf16_pair(pair) or pair.shape[0] < 8 or pair.shape[0] % 8 or gc.get("use_cueq", False):
        return ()
    policy = _mosaic_policy(gc)
    if policy is None or not policy.pair_boundary_mosaic or policy.ln_fast_variance == "fast":
        return ()
    from ariax_formers.tpu._af2_compat import load_prng
    prng = load_prng()

    updates = ["triangle_multiplication_incoming", "triangle_attention_starting_node"]
    if pair.shape[0] >= 256 or policy.trimul_mode != "stock" or _trimul_variant(policy, pair):
        return updates  # Mosaic and explicitly selected PG4 paths own their input LN.

    def centered(cfg):
        return policy.ln_fast_variance == "centered" or not cfg.fuse_projection_weights

    if centered(config.triangle_multiplication_incoming):
        updates.append("triangle_multiplication_outgoing")
    if centered(config.triangle_multiplication_outgoing) and prng.should_skip_dropout(
        config.outer_product_mean.dropout_rate, gc, use_dropout
    ):
        updates.append("outer_product_mean")
    return updates


def _triattn_enabled(module, policy, c):
    cfg = module.config
    k = cfg.get("key_dim", c)
    return (policy.flash_attn_enabled and policy.tri_attn_impl in ("auto", "pallas")
            and module.global_config.get("attention_backend", "stock") in ("auto", "pallas")
            and not _pallas_tpu._active_mode_override() and cfg.gating
            and k == cfg.get("value_dim", c) and k % cfg.num_head == 0)


def _apply_pending_pair(pair, pending):
    if pending is None:
        return pair
    delta, scale = pending
    if scale is not None:
        delta = delta.astype(jnp.float32) * scale
    return (pair.astype(jnp.float32) + delta).astype(pair.dtype)


def _triattn_fused_v2_min_n(
    env: Mapping[str, str] | None = None,
    *,
    chip_version: str | None = None,
) -> int:
    """Minimum pair length N for TriAttn FusedV2 / ln_proj_bias (192 on v6e, 128 on v5p, 256 on v5e).

    Live TPU calibration showed 1-core v5e regresses at N=192 (so v5e uses 256),
    v6e regresses at L=128 (0.95x fwd, 0.74-0.79x F+B; wins 2.15-5.01x at L>=256,
    so v6e defaults to 192), and v5p wins at N=192 (so v5p defaults to 128).
    """
    raw = _parse_opt_int(env, "BC2_TPU_TRIATTN_FUSED_V2_MIN_N", min_val=128)
    if raw is not None:
        return raw
    from ariax_formers.tpu import _pallas_tpu_ops

    if chip_version is not None:
        ck_norm = _pallas_tpu_ops._normalize_bias_chip_kind(chip_version)
        if ck_norm == "v6e":
            return 192
        return 128 if ck_norm == "v5p" else 256
    if is_tpu_v5p():
        return 128
    ck = _resolve_chip_kind()
    ck_norm = _pallas_tpu_ops._normalize_bias_chip_kind(ck)
    if ck_norm == "v6e":
        return 192
    return 128 if ck_norm == "v5p" else 256


def tpu_ln_proj_bias_passthrough_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when attention-boundary ``add_any`` passthrough fusion is enabled (default True)."""
    if env is None:
        policy = active_tpu_runtime_policy()
        if policy is not None:
            return bool(policy.ln_proj_bias_passthrough)
    return _env_enabled("BC2_TPU_LN_PROJ_BIAS_PASSTHROUGH", default="1", env=env)


def _can_fuse_triattn(module, pair, policy, *, residual_add=False, drop_scale=None):
    cfg = module.config
    n, _, c = pair.shape
    h = cfg.num_head
    k = cfg.get("key_dim", c)
    if (
        n < int(policy.triattn_fused_v2_min_n)
        or not policy.tpu_triattn_fused_v2
        or not _triattn_enabled(module, policy, c)
    ):
        return False
    _, mxu, chip = _pallas_tpu._get_tpu_hw()
    cap = 640 if mxu < 256 and _pallas_tpu._get_tpu_num_cores(chip) == 1 else 1280
    if n > cap:
        return False
    if drop_scale is not None and cfg.orientation == "per_column":
        drop_scale = drop_scale.swapaxes(0, 1)
    d = k // h
    ds_kind = _pallas_tpu._classify_drop_scale(drop_scale, n, c)
    ds_bytes = 4 if drop_scale is not None else 2
    if c == 64:
        if not policy.tpu_triattn_fused_v2_c64 or (c, h, d) != (64, 4, 16):
            return False
        return bool(
            _pallas_tpu.select_triattn_fused_v2_c64_plan(
                n, c, h, d,
                residual_add=residual_add,
                drop_scale_kind=ds_kind,
                drop_scale_bytes=ds_bytes,
            )["eligible"]
        )
    return _pallas_tpu.can_use_triattn_fused_v2(
        n, c, h, d,
        residual_add=residual_add,
        drop_scale_kind=ds_kind,
        drop_scale_bytes=ds_bytes,
    )


def tpu_triattn_fused_forward(module, x_ln, bias, mask, *, x_res=None, drop_scale=None, policy=None):
    """The query norm, mask and bias already have the attention orientation."""
    import haiku as hk

    if policy is None:
        policy = _mosaic_policy(module.global_config)
    if x_res is None:  # Direct delta-only call. Residual calls were admitted before drawing dropout.
        if policy is None or not _can_fuse_triattn(module, x_ln, policy):
            return None
    elif module.config.orientation == "per_column":
        x_res = x_res.swapaxes(0, 1)
        if drop_scale is not None:
            drop_scale = drop_scale.swapaxes(0, 1)
    c, h = x_ln.shape[-1], module.config.num_head
    d = module.config.get("key_dim", c) // h
    with hk.experimental.name_scope("attention"):
        wq, wk, wv, wg = (
            hk.get_parameter(name, (c, h, d), x_ln.dtype)
            for name in ("query_w", "key_w", "value_w", "gating_w")
        )
        bg = hk.get_parameter("gating_b", (h, d), x_ln.dtype)
        wo = hk.get_parameter("output_w", (h, d, c), x_ln.dtype)
        bo = hk.get_parameter("output_b", (c,), x_ln.dtype)
    c64_enabled = (
        bool(policy.tpu_triattn_fused_v2_c64)
        if policy is not None
        else _pallas_tpu._triattn_fused_v2_c64_enabled()
    )
    if (c, h, d) == (64, 4, 16) and c64_enabled:
        return _pallas_tpu.pallas_triattn_fused_v2_c64(
            x_ln, bias, mask, wq, wk, wv, wg, wo, bo, b_g=bg,
            x_res=x_res, drop_scale=drop_scale, residual_add=x_res is not None,
        )
    return _pallas_tpu.pallas_triattn_fused_v2(
        x_ln, bias, mask, wq, wk, wv, wg, wo, bo, b_g=bg,
        x_res=x_res, drop_scale=drop_scale, residual_add=x_res is not None,
    )


def tpu_fused_pair_residual(module, pair, mask, safe_key, use_dropout, pending=None, **kwargs):
    """Return the complete updated pair or decline before consuming the dropout key."""
    import haiku as hk
    from ariax_formers.tpu._af2_compat import load_modules
    modules = load_modules()

    if hk.running_init():
        return None
    gc, cfg = module.global_config, module.config
    policy = _mosaic_policy(gc)
    if policy is None or gc.get("use_cueq", False):
        return None
    allow_c64 = (
        (isinstance(module, modules.TriangleAttention) and policy.tpu_triattn_fused_v2_c64)
        or (isinstance(module, modules.TriangleMultiplication) and policy.trimul_mosaic_c64)
    )
    if not _bf16_square_pair(pair, allow_c64=allow_c64):
        return None
    if isinstance(module, modules.TriangleAttention):
        ones = _pair_dropout_input(pair, cfg, gc, use_dropout)
        if (pair.shape[-1] == 128 and 128 <= pair.shape[0] <= 192 and policy.tpu_triattn_resident_n192
                and _triattn_enabled(module, policy, pair.shape[-1])):
            from ariax_formers.tpu import _pallas_tpu_ops, _tpu_triattn_resident as resident

            need_lse = _needs_backward(gc, policy)
            save_p = need_lse and policy.tpu_triattn_resident_save_p
            if (_pallas_tpu_ops._normalize_bias_chip_kind(policy.chip_version) == "v6e"
                    and resident.can_use_tpu_triattn_resident(
                        pair, orientation=cfg.orientation, h=cfg.num_head,
                        d=cfg.get("key_dim", pair.shape[-1]) // cfg.num_head,
                        pair_mask=mask, drop_scale=ones, need_lse=need_lse, save_p=save_p)):
                # The resident kernel owns query_norm and this node's dropout and residual.
                return resident.tpu_triattn_resident_forward(
                    module, _apply_pending_pair(pair, pending), mask,
                    drop_scale=_pair_dropout(ones, cfg, safe_key, use_dropout), residual_add=True,
                    use_fast_variance=False, need_lse=need_lse, save_p=save_p,
                )
        if not _can_fuse_triattn(module, pair, policy, residual_add=True, drop_scale=ones):
            return None
        return module(pair, mask, tpu_update=pending, tpu_residual_add=True,
                      tpu_drop_scale=_pair_dropout(ones, cfg, safe_key, use_dropout), **kwargs)
    if pending is not None or kwargs:
        return None
    if isinstance(module, modules.TriangleMultiplication):
        if policy.trimul_mode != "stock" or _trimul_variant(policy, pair) != "3stage":
            return None
        from ariax_formers.tpu import _pallas_trimul_mosaic

        ones = _pair_dropout_input(pair, cfg, gc, use_dropout)
        if not _pallas_trimul_mosaic.can_use_pallas_trimul_mosaic(
            pair, equation=cfg.equation, pair_mask=mask, c_mid=cfg.num_intermediate_channel,
            drop_scale=ones, variant="3stage",
        ):
            return None
        forward = tpu_tri_mul_mosaic_forward
    elif (isinstance(module, modules.Transition) and module.name == "pair_transition"
          and policy.pair_transition_mosaic and cfg.num_intermediate_factor == 4):
        ones = _pair_dropout_input(pair, cfg, gc, use_dropout)
        if ones is not None and ones.shape != pair.shape:
            return None  # Transition supports dense scales only for channel-wise dropout.
        forward = tpu_transition_forward
    else:
        return None
    drop = _pair_dropout(ones, cfg, safe_key, use_dropout)
    with hk.experimental.name_scope(hk.experimental.force_name(module.module_name)):
        return forward(module, pair, mask, drop_scale=drop, residual_add=True)


def tpu_pair_step(module, pair, mask, safe_key, use_dropout, pending, defer, **kwargs):
    """Consume the previous residual and keep this module's original dropout key."""
    from ariax_formers.tpu._af2_compat import load_prng
    prng = load_prng()

    fused = tpu_fused_pair_residual(module, pair, mask, safe_key, use_dropout, pending, **kwargs)
    if fused is not None:
        return fused, None  # Nothing remains for the next PairBoundary to add.
    if pending is None:
        delta = module(pair, mask, **kwargs)
    else:
        pair, delta = module(pair, mask, tpu_update=pending, return_updated_act=True, **kwargs)
    cfg = module.config
    if defer:
        ones = _pair_dropout_input(delta, cfg, module.global_config, use_dropout)
        return pair, (delta, _pair_dropout(ones, cfg, safe_key, use_dropout))
    if not prng.should_skip_dropout(getattr(cfg, "dropout_rate", 0.0), module.global_config, use_dropout):
        delta = _pair_dropout(delta, cfg, safe_key, use_dropout)
    return pair + delta, None


def tpu_pair_boundary(pair, update, name, *, transpose_norm_out=False):
    """Use the receiving module's own LN weights and return its normalized input."""
    from ariax_formers.tpu import _pallas_pair_boundary_tpu

    delta, drop_scale = update
    return _pallas_pair_boundary_tpu.pallas_residual_dropout_ln_bf16(
        pair, delta, *_tpu_ln_params(name, pair.shape[-1]), drop_scale=drop_scale,
        transpose_norm_out=transpose_norm_out,
    )


def tpu_ln_proj_bias_enabled(gc, pair, heads, *, transpose_in=False, msa_row=False):
    if not _bf16_pair(pair):
        return False
    policy = _mosaic_policy(gc)
    if policy is None or policy.ln_impl != "pallas":
        return False
    if msa_row:
        if not policy.tpu_msa_row_bias_pallas or heads != 8 or transpose_in:
            return False
    elif not policy.tpu_ln_proj_bias or heads != 4 or pair.shape[0] < int(policy.triattn_fused_v2_min_n):
        return False
    from ariax_formers.tpu import _pallas_tpu_ops

    return _pallas_tpu_ops.pallas_ln_proj_bias_is_eligible(
        pair.shape[0], heads, transpose_in=transpose_in, chip_version=policy.chip_version
    )


def tpu_triangle_ln_bias(gc, pair, weights, update, transpose_in):
    """Use one query norm for both the attention input and its projected bias."""
    if not tpu_ln_proj_bias_enabled(gc, pair, weights.shape[-1], transpose_in=transpose_in):
        return None
    from ariax_formers.tpu import _pallas_tpu_ops

    policy = _mosaic_policy(gc)
    use_passthrough = (
        bool(policy.ln_proj_bias_passthrough)
        if policy is not None
        else tpu_ln_proj_bias_passthrough_enabled()
    )
    ln_params = _tpu_ln_params("query_norm", pair.shape[-1])
    fast_var = bool(_active_ln_fast_variance_arg())
    if use_passthrough and (update is None or update[1] is None):
        if update is None:
            return _pallas_tpu_ops.pallas_ln_proj_bias_bf16(
                pair, *ln_params, weights,
                transpose_in=transpose_in, return_norm=True,
                return_pair_passthrough=True, use_fast_variance=fast_var,
            )
        if update[0].dtype == pair.dtype:
            return _pallas_tpu_ops.pallas_ln_proj_bias_bf16(
                pair, *ln_params, weights, pending_delta=update[0],
                transpose_in=transpose_in, return_norm=True,
                return_pair_passthrough=False, use_fast_variance=fast_var,
            )
        pair = _apply_pending_pair(pair, update)
        return _pallas_tpu_ops.pallas_ln_proj_bias_bf16(
            pair, *ln_params, weights,
            transpose_in=transpose_in, return_norm=True,
            return_pair_passthrough=True, use_fast_variance=fast_var,
        )
    pair = _apply_pending_pair(pair, update)
    out = _pallas_tpu_ops.pallas_ln_proj_bias_bf16(
        pair, *ln_params, weights,
        transpose_in=transpose_in, return_norm=True,
        use_fast_variance=fast_var,
    )
    return pair, *out


def _resolve_pair_trans_save_relu_mask(
    *,
    save_relu_mask: bool | str | None,
    needs_backward: bool,
    env: Mapping[str, str] | None = None,
) -> bool | str:
    """Decline PairTransition 1-bit ReLU mask on F+B (v6e regressed 0.30x)."""
    allow_fb = _env_opt_in_enabled("AFM_TPU_PAIR_TRANS_RELU_MASK_ALLOW_FB", env=env)
    if needs_backward and not allow_fb:
        return False
    return "auto" if save_relu_mask is None else save_relu_mask


def tpu_pair_transition_forward(
    pair_act: jax.Array,
    mask,
    w1: jax.Array,
    b1: jax.Array,
    w2: jax.Array,
    b2: jax.Array,
    *,
    precision=None,
    ln_params=None,
    use_fast_variance=False,
    drop_scale=None,
    residual_add=False,
    save_relu_mask: bool | str | None = None,
    needs_backward: bool | None = None,
) -> jax.Array:
    """Mosaic consumes raw activations. Flat GEMMs consume normalized activations."""
    _ = mask
    if ln_params is not None:
        from ariax_formers.tpu import _pallas_transition_tpu

        policy = active_tpu_runtime_policy()
        eff_need_bwd = (
            (policy.role != "val" if policy is not None else True)
            if needs_backward is None
            else bool(needs_backward)
        )
        eff_relu_mask = _resolve_pair_trans_save_relu_mask(
            save_relu_mask=save_relu_mask,
            needs_backward=eff_need_bwd,
        )
        return _pallas_transition_tpu.pallas_pair_transition_bf16(
            pair_act, *ln_params, w1, b1, w2, b2, residual_add=residual_add, drop_scale=drop_scale,
            use_fast_variance=use_fast_variance,
            save_relu_mask=eff_relu_mask,
        )
    b, n, c = int(pair_act.shape[0]), int(pair_act.shape[1]), int(pair_act.shape[2])
    x_2d = pair_act.reshape((b * n, c))
    h = jax.nn.relu(jnp.dot(x_2d, w1, precision=precision) + b1)
    return (jnp.dot(h, w2, precision=precision) + b2).reshape((b, n, c))


def _tpu_linear_params(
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


def tpu_transition_forward(trans_module, act: jax.Array, mask, *, drop_scale=None, residual_add=False):
    """Prefer tiled Mosaic for square BF16 pairs, retaining the flat-2D fallback."""
    if not is_tpu_backend() or act.dtype not in (jnp.bfloat16, jnp.float16) or act.ndim != 3:
        return None
    from ariax_formers.tpu import _af2_compat as _af2c
    common_modules, utils = _af2c.load_common_modules(), _af2c.load_utils()

    nc = int(act.shape[2])
    num_intermediate = int(nc * trans_module.config.num_intermediate_factor)
    policy = _mosaic_policy(trans_module.global_config)
    ln_params = None
    if (policy is not None and policy.pair_transition_mosaic and _bf16_pair(act)
            and trans_module.config.num_intermediate_factor == 4):
        ln_params = _tpu_ln_params("input_layer_norm", nc)
    else:
        if not flat_pair_trans_enabled() or trans_module.global_config.subbatch_size is not None:
            return None
        act = common_modules.LayerNorm(
            axis=[-1], create_scale=True, create_offset=True, name="input_layer_norm"
        )(act)
    w1, b1 = _tpu_linear_params("transition1", nc, num_intermediate, act.dtype, "relu", 0.0)
    w2, b2 = _tpu_linear_params(
        "transition2", num_intermediate, nc, act.dtype, utils.final_init(trans_module.global_config), 0.0
    )
    need_bwd = _needs_backward(trans_module.global_config, policy) if policy is not None else True
    return tpu_pair_transition_forward(
        act, mask, w1, b1, w2, b2, ln_params=ln_params,
        drop_scale=drop_scale, residual_add=residual_add,
        use_fast_variance=policy is not None and policy.ln_fast_variance == "fast",
        needs_backward=need_bwd,
    )


def tpu_tri_mul_forward(tm_module, left_act: jax.Array, left_mask: jax.Array):
    """Haiku-compatible TPU TriMul entrypoint matching ``accel.fast_tri_mul_forward``."""
    from ariax_formers.tpu import _pallas_trimul_tpu

    return _pallas_trimul_tpu.tpu_tri_mul_forward(tm_module, left_act, left_mask)


def tpu_runtime_summary(
    fast_kernels: bool = True,
    attention_backend: str | None = None,
    *,
    seq_len: int | None = None,
    role: str = "grad",
) -> dict:
    """Return structured TPU kernel/fallback/device metadata for campaign_metadata.json."""
    info = tpu_device_info()
    if not info["is_tpu"]:
        return {"backend": "non_tpu"}
    policy = active_tpu_runtime_policy()
    fk = (
        bool(fast_kernels) and bool(policy.fast_kernels)
        if policy is not None
        else (bool(fast_kernels) and not _env_disabled("BC2_FAST_KERNELS"))
    )
    resolved = policy or resolve_tpu_runtime_policy(fast_kernels=fk, role=role)
    impl_env = _tpu_tri_attn_impl_env()
    explicit_non_pallas = attention_backend in ("stock", "chunked", "xla")
    pallas_tri_ok = fk and (not explicit_non_pallas) and tpu_tri_attn_available(require_all=False)
    small_thr = None
    tri_attn_small_mode = None
    if pallas_tri_ok:
        mxu = int(info.get("mxu_column_size") or 128)
        chip_version = info.get("chip_version")
        small_thr = (
            int(policy.tri_attn_small_threshold)
            if (policy is not None and policy.tri_attn_small_threshold is not None)
            else int(_pallas_tpu._small_s_threshold(mxu, chip=chip_version))
        )
        if impl_env == "bchunk" or (
            seq_len is not None and impl_env == "auto" and int(seq_len) < small_thr
        ):
            flash_attn_label = "bchunk_xla"
            tri_attn_small_mode = "bchunk_xla"
        else:
            flash_attn_label = "pallas_tpu_tri_attn"
            tri_attn_small_mode = "bchunk_xla" if (small_thr and impl_env == "auto") else "pallas"
    elif explicit_non_pallas:
        flash_attn_label = str(attention_backend)
    elif impl_env in ("xla", "chunked", "stock"):
        flash_attn_label = impl_env
    else:
        flash_attn_label = "fallback"
    return {
        **info,
        "fast_kernels": fk,
        "role": _normalize_role(policy.role if policy is not None else role),
        "flash_triangle_attention": flash_attn_label,
        "tri_attn_impl_env": impl_env,
        "tri_attn_core_v2": resolved.tri_attn_core_v2,
        "triattn_core": resolved.triattn_core,
        "tpu_remat_w3_tiers": resolved.tpu_remat_w3_tiers,
        "tpu_trimul_resident_n192": fk and resolved.tpu_trimul_resident_n192,
        "tpu_ln_proj_bias": fk and resolved.tpu_ln_proj_bias,
        "tpu_triattn_resident_n192": fk and resolved.tpu_triattn_resident_n192,
        "tpu_triattn_resident_save_p": fk and resolved.tpu_triattn_resident_save_p,
        "design_batch_size": resolved.design_batch_size if fk else 1,
        "tpu_triattn_fused_v2": fk and resolved.tpu_triattn_fused_v2,
        "tpu_msa_row_bias_pallas": fk and resolved.tpu_msa_row_bias_pallas,
        "tpu_trimul_resident_save_mode": resolved.tpu_trimul_resident_save_mode,
        "tpu_val_template_opt": fk and resolved.tpu_val_template_opt,
        "tpu_val_complex_vmap_b": resolved.tpu_val_complex_vmap_b if fk else 1,
        "tri_attn_small_threshold": small_thr,
        "tri_attn_small_shape_mode": tri_attn_small_mode,
        "tri_attn_block_size": (
            policy.tri_attn_block_size
            if policy is not None
            else _parse_opt_int(None, "BC2_TPU_TRI_ATTN_BLOCK_SIZE", min_val=1)
        ),
        "tri_attn_bchunk_block_b": (
            policy.tri_attn_bchunk_block_b
            if policy is not None
            else _parse_opt_int(None, "BC2_TPU_TRI_ATTN_BCHUNK_BLOCK_B", min_val=1)
        ),
        "role_policy_enabled": active_tpu_role_policy_enabled(),
        "fused_layernorm": active_tpu_layernorm_mode(fk),
        "ln_fast_variance": (
            policy.ln_fast_variance
            if policy is not None
            else _normalize_ln_fast_variance(_tpu_env.get_tpu_env("BC2_TPU_LN_FAST_VARIANCE", "centered"))
        ),
        "ln_tile_mode": (
            policy.ln_tile_mode
            if policy is not None
            else _normalize_ln_tile_mode(_tpu_env.get_tpu_env("BC2_TPU_LN_TILE_MODE", "v2"))
        ),
        "ln_allow_c64": (
            bool(policy.ln_allow_c64)
            if policy is not None
            else _env_enabled("BC2_TPU_LN_ALLOW_C64", default="0")
        ),
        "fused_qkvg": fused_qkvg_enabled() if fk else False,
        "flat_pair_trans": flat_pair_trans_enabled() if fk else False,
        "trimul_mode": (
            policy.trimul_mode
            if policy is not None
            else (_normalize_trimul_mode(_tpu_env.get_tpu_env("BC2_TPU_TRIMUL_MODE", "stock")) if fk else "stock")
        ),
        "trimul_channel_first": (
            bool(policy.trimul_channel_first)
            if policy is not None
            else _env_enabled("BC2_TPU_TRIMUL_CHANNEL_FIRST", default="1")
        ),
        "bilinear_opm": fk,
        "trimul_mosaic": fk and resolved.trimul_mosaic,
        "trimul_mosaic_variant": resolved.trimul_mosaic_variant,
        "trimul_mosaic_c64": fk and resolved.trimul_mosaic_c64,
        "tpu_triattn_fused_v2_c64": fk and resolved.tpu_triattn_fused_v2_c64,
        "triattn_fused_v2_min_n": resolved.triattn_fused_v2_min_n,
        "ln_proj_bias_passthrough": resolved.ln_proj_bias_passthrough,
        "pair_transition_mosaic": fk and resolved.pair_transition_mosaic,
        "opm_mosaic": fk and resolved.opm_mosaic,
        "pair_boundary_mosaic": fk and resolved.pair_boundary_mosaic,
        "fast_ipa": resolved.fast_ipa if fk else "off",
        "v5e_save_pallas_max_len": resolved.v5e_save_pallas_max_len,
        "v5e_save_pallas_stride2_max_len": resolved.v5e_save_pallas_stride2_max_len,
        "unchunked_max_len": recommended_tpu_unchunked_max_len(flash_attn=True) if pallas_tri_ok else 384,
        "effective_hbm_gib": round(effective_tpu_hbm_gib(), 2),
        "v5p_prev_ln_barrier": tpu_needs_prev_layernorm_barrier(),
    }
