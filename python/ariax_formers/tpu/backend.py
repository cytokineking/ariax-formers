# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Multi-backend TPU adapter exposing Pallas Mosaic kernels and SKU policies.

Implements the ``ariax-formers`` backend protocol (``TpuAf2Backend`` +
``get_tpu_af2_backend()``) with strictly lazy JAX/Pallas imports so importing
``ariax_formers.tpu`` never initializes PJRT, libtpu, or JAX on non-TPU or
PyTorch-only hosts.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import importlib
import importlib.util
import inspect
import math
import os
import re
import sys
import threading
from typing import Any

from ariax_formers.core import contract as afm_contract
from ariax_formers.tpu import _env, _tpu, _tpu_tuning

TPU_INSTALL_HINT = 'pip install "ariax-formers[tpu]"'
TPU_LEGACY_JAX_INSTALL_HINT = _tpu.TPU_LEGACY_JAX_INSTALL_HINT


def _check_tpu_jax_supported(
    *,
    env: Mapping[str, str] | None = None,
    jax_mod: Any = None,
    check_pltpu: bool = False,
) -> tuple[bool, str | None]:
    jax_ver = getattr(jax_mod, "__version__", None) if jax_mod is not None else None
    has_gti: bool | None = None
    if check_pltpu:
        try:
            from jax.experimental.pallas import tpu as pltpu  # noqa: PLC0415

            has_gti = hasattr(pltpu, "get_tpu_info")
        except Exception:
            has_gti = False
    return _tpu.tpu_jax_version_supported(
        env=env,
        jax_version=jax_ver,
        has_get_tpu_info=has_gti,
    )

_SKU_RE = re.compile(r"(v\d+[a-z]*)", re.IGNORECASE)

_DEFAULT_HBM_BY_SKU_GIB: dict[str, float] = {
    "v5e": 15.75,
    "v6e": 31.24,
    "v5p": 95.73,
    "v4": 32.0,
}

_DEFAULT_VMEM_BY_SKU_MIB: dict[str, float] = {
    "v5e": 128.0,
    "v6e": 128.0,
    "v5p": 128.0,
    "v4": 16.0,
}

_DEFAULT_MXU_BY_SKU: dict[str, int] = {
    "v5e": 128,
    "v6e": 256,
    "v5p": 128,
    "v4": 128,
}


def _normalize_sku(raw: str | None) -> str | None:
    """Extract normalized TPU generation/SKU label such as ``v5e``, ``v5p``, or ``v6e``."""
    if not raw:
        return None
    text = str(raw).strip().lower()
    if not text or text in ("non_tpu", "tpu", "unknown"):
        return None
    if "lite" in text and "v5" in text:
        return "v5e"
    if "lite" in text and "v6" in text:
        return "v6e"
    if text == "tpu v5":
        return "v5p"
    m = _SKU_RE.search(text)
    if not m:
        return None
    sku = m.group(1).lower()
    if sku == "v5":
        return "v5p"
    return sku


def _is_megacore_sku(sku: str | None, accelerator_type: str | None = None) -> bool:
    """Return True for dual-TensorCore Megacore TPU generations (``v4``, ``v5p``)."""
    if sku in ("v5p", "v4"):
        return True
    if accelerator_type:
        low = accelerator_type.strip().lower()
        return low.startswith(("v5p-", "v4-"))
    return False


def _core_count_from_env(sku: str | None, env: Mapping[str, str]) -> int:
    accel = str(env.get("TPU_ACCELERATOR_TYPE", "") or "").strip()
    if accel:
        m = re.match(r"^v(\d+)([a-z]*)-(\d+)$", accel, re.IGNORECASE)
        if m:
            return max(1, int(m.group(3)))
    chips = _tpu.discover_tpu_chips(env)
    per_chip = 2 if _is_megacore_sku(sku, accel) else 1
    return max(1, len(chips) * per_chip)


def _jax_spec_present() -> bool:
    try:
        return importlib.util.find_spec("jax") is not None
    except Exception:
        return False


def _build_hbm_policy(
    sku: str | None,
    effective_hbm_gib: float | None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    gib = effective_hbm_gib if (effective_hbm_gib and effective_hbm_gib > 0.0) else _DEFAULT_HBM_BY_SKU_GIB.get(sku or "", 0.0)
    return {
        "unchunked_max_len_grad": _tpu_tuning.recommended_tpu_unchunked_max_len(gib, is_inference=False, flash_attn=False),
        "unchunked_max_len_val": _tpu_tuning.recommended_tpu_unchunked_max_len(gib, is_inference=True, flash_attn=False),
        "unchunked_max_len_flash_grad": _tpu_tuning.recommended_tpu_unchunked_max_len(gib, is_inference=False, flash_attn=True),
        "unchunked_max_len_flash_val": _tpu_tuning.recommended_tpu_unchunked_max_len(gib, is_inference=True, flash_attn=True),
        "remat_policy_env": _env.get_tpu_env("AFM_TPU_REMAT_POLICY", "auto", env=env),
        "remat_w3_tiers": _env.tpu_env_enabled("AFM_TPU_REMAT_W3_TIERS", default="1", env=env),
        "remat_joint_extra": _env.tpu_parse_bool("AFM_TPU_REMAT_JOINT_EXTRA", default=True, env=env),
        "remat_mr_bias": _env.tpu_parse_bool("AFM_TPU_REMAT_MR_BIAS", default=True, env=env),
        "remat_s3_z_long": _env.tpu_parse_bool("AFM_TPU_REMAT_S3_Z_LONG", default=False, env=env),
        "v5e_save_pallas_max_len": _env.tpu_parse_int("AFM_TPU_V5E_SAVE_PALLAS_MAX_LEN", default=256, env=env),
        "v5e_save_pallas_stride2_max_len": _env.tpu_parse_int("AFM_TPU_V5E_SAVE_PALLAS_STRIDE2_MAX_LEN", default=512, env=env),
        "v6e_save_pallas_max_len": _env.tpu_parse_int("AFM_TPU_V6E_SAVE_PALLAS_MAX_LEN", default=640, env=env),
    }


def _build_vmem_policy(sku: str | None, env: Mapping[str, str]) -> dict[str, Any]:
    min_n_override = _env.tpu_opt_int("AFM_TPU_TRIATTN_FUSED_V2_MIN_N", env=env, min_val=128)
    default_fused_v2_min_n = 192 if sku == "v6e" else (128 if sku == "v5p" else 256)
    return {
        "vmem_mib_default": _DEFAULT_VMEM_BY_SKU_MIB.get(sku or "", None),
        "mxu_column_size_default": _DEFAULT_MXU_BY_SKU.get(sku or "", None),
        "trimul_s2_vmem_pad": _env.tpu_env_enabled("AFM_TPU_TRIMUL_S2_VMEM_PAD", default="0", env=env),
        "trimul_mosaic_c64": _env.tpu_parse_bool("AFM_TPU_TRIMUL_MOSAIC_C64", default=False, env=env),
        "trimul_resident_save_mode": _env.get_tpu_env("AFM_TPU_TRIMUL_RESIDENT_SAVE_MODE", "mid", env=env).strip().lower() or "mid",
        "trimul_resident_n192": _env.tpu_env_enabled("AFM_TPU_TRIMUL_RESIDENT_N192", default="1", env=env),
        "trimul_resident_align": _env.tpu_parse_int("AFM_TPU_TRIMUL_RESIDENT_ALIGN", default=32, env=env),
        "trimul_resident_b7_alg": _env.tpu_parse_bool("AFM_TPU_TRIMUL_RESIDENT_B7_ALG", default=False, env=env),
        "trimul_resident_b7_alg_e2003_guard": True,
        "triattn_resident_n192": _env.tpu_env_enabled("AFM_TPU_TRIATTN_RESIDENT_N192", default="1", env=env),
        "triattn_fused_v2": _env.tpu_env_enabled("AFM_TPU_TRIATTN_FUSED_V2", default="1", env=env),
        "triattn_fused_v2_c64": _env.tpu_parse_bool("AFM_TPU_TRIATTN_FUSED_V2_C64", default=False, env=env),
        "triattn_fused_v2_min_n": default_fused_v2_min_n if min_n_override is None else min_n_override,
        "ln_proj_bias_passthrough": _env.tpu_env_enabled("AFM_TPU_LN_PROJ_BIAS_PASSTHROUGH", default="1", env=env),
        "opm_mosaic_max_n_msa_fb": _env.tpu_parse_int("AFM_TPU_OPM_MOSAIC_MAX_N_MSA_FB", default=8, env=env),
        "opm_mosaic_max_n_msa_fwd": _env.tpu_parse_int("AFM_TPU_OPM_MOSAIC_MAX_N_MSA_FWD", default=16, env=env),
        "pair_transition_relu_mask": _env.tpu_parse_bool("AFM_TPU_PAIR_TRANS_RELU_MASK", default=False, env=env),
        "pair_transition_relu_mask_allow_fb": _env.tpu_parse_bool("AFM_TPU_PAIR_TRANS_RELU_MASK_ALLOW_FB", default=False, env=env),
        "ln_tile_mode": _env.get_tpu_env("AFM_TPU_LN_TILE_MODE", "v2", env=env).strip().lower() or "v2",
        "symbolic_zero_dw_pruning": True,
        "megacore_enabled": _is_megacore_sku(sku, env.get("TPU_ACCELERATOR_TYPE")),
    }


class _LazyTpuOp:
    """Callable lazy handle to a TPU Pallas Mosaic module entrypoint.

    Zero ``jax`` import occurs when creating or inspecting the op dict; the
    underlying module loads only on call or explicit attribute lookup.
    """

    def __init__(
        self,
        name: str,
        module_name: str,
        primary_attr: str,
        aliases: Mapping[str, tuple[str, str]] | None = None,
    ) -> None:
        self._op_name = name
        self._module_name = module_name
        self._primary_attr = primary_attr
        self._aliases = dict(aliases or {})

    @property
    def name(self) -> str:
        return self._op_name

    @property
    def module_name(self) -> str:
        return self._module_name

    def _load_module(self, mod_name: str | None = None) -> Any:
        return importlib.import_module(mod_name or self._module_name)

    def resolve(self) -> Callable[..., Any]:
        return getattr(self._load_module(), self._primary_attr)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.resolve()(*args, **kwargs)

    def __getattr__(self, attr: str) -> Any:
        if attr == "module":
            return self._load_module()
        if attr in self._aliases:
            mod_name, target_attr = self._aliases[attr]
            return getattr(self._load_module(mod_name), target_attr)
        return getattr(self._load_module(), attr)

    def __repr__(self) -> str:
        return f"<LazyTpuOp {self._op_name!r} -> {self._module_name}.{self._primary_attr}>"


def _make_trimul_op() -> _LazyTpuOp:
    return _LazyTpuOp(
        "trimul",
        "ariax_formers.tpu._pallas_trimul_mosaic",
        "pallas_trimul_3stage",
        aliases={
            "forward_3stage": ("ariax_formers.tpu._pallas_trimul_mosaic", "pallas_trimul_3stage"),
            "forward_monolithic": ("ariax_formers.tpu._pallas_trimul_mosaic", "pallas_trimul_monolithic"),
            "forward_resident": ("ariax_formers.tpu._tpu_trimul_resident", "pallas_trimul_out_in_resident_n192"),
            "forward_haiku": ("ariax_formers.tpu._pallas_trimul_tpu", "tpu_tri_mul_forward"),
            "forward_mosaic_haiku": ("ariax_formers.tpu._pallas_trimul_mosaic", "tpu_tri_mul_mosaic_forward"),
            "forward_resident_haiku": ("ariax_formers.tpu._tpu_trimul_resident", "tpu_trimul_out_in_resident_forward"),
            "can_use": ("ariax_formers.tpu._pallas_trimul_mosaic", "can_use_pallas_trimul_mosaic"),
            "can_use_resident": ("ariax_formers.tpu._tpu_trimul_resident", "can_use_trimul_out_in_resident_n192"),
            "s2_pad_n": ("ariax_formers.tpu._pallas_trimul_mosaic", "_select_trimul_s2_pad_n"),
            "s2_mosaic": ("ariax_formers.tpu._pallas_trimul_mosaic", "pallas_trimul_s2_mosaic"),
            "select_tiles": ("ariax_formers.tpu._pallas_trimul_mosaic", "select_trimul_mosaic_tiles"),
            "allowed_channels": ("ariax_formers.tpu._pallas_trimul_mosaic", "TRIMUL_MOSAIC_ALLOWED_CHANNELS"),
            "resolve_b7_alg": ("ariax_formers.tpu._tpu_trimul_resident", "_resolve_resident_b7_alg"),
            "select_resident_plan": ("ariax_formers.tpu._tpu_trimul_resident", "select_trimul_resident_plan"),
        },
    )


def _make_triattn_op() -> _LazyTpuOp:
    return _LazyTpuOp(
        "triattn",
        "ariax_formers.tpu._pallas_tpu",
        "pallas_triattn_fused_v2",
        aliases={
            "fused_v2": ("ariax_formers.tpu._pallas_tpu", "pallas_triattn_fused_v2"),
            "fused_v2_c64": ("ariax_formers.tpu._pallas_tpu", "pallas_triattn_fused_v2_c64"),
            "bhds": ("ariax_formers.tpu._pallas_tpu", "tpu_triangle_attention_bhds"),
            "resident": ("ariax_formers.tpu._tpu_triattn_resident", "pallas_triattn_resident_n192"),
            "forward_resident_haiku": ("ariax_formers.tpu._tpu_triattn_resident", "tpu_triattn_resident_forward"),
            "can_use_fused_v2": ("ariax_formers.tpu._pallas_tpu", "can_use_triattn_fused_v2"),
            "can_use_resident": ("ariax_formers.tpu._tpu_triattn_resident", "can_use_tpu_triattn_resident"),
            "c64_enabled": ("ariax_formers.tpu._pallas_tpu", "_triattn_fused_v2_c64_enabled"),
            "select_plan": ("ariax_formers.tpu._pallas_tpu", "select_tpu_tri_attn_plan"),
            "select_fused_v2_plan": ("ariax_formers.tpu._pallas_tpu", "select_triattn_fused_v2_plan"),
            "select_fused_v2_c64_plan": ("ariax_formers.tpu._pallas_tpu", "select_triattn_fused_v2_c64_plan"),
            "reference": ("ariax_formers.tpu._pallas_tpu", "reference_triattn_fused_v2"),
        },
    )


def _make_transition_op() -> _LazyTpuOp:
    return _LazyTpuOp(
        "transition",
        "ariax_formers.tpu._pallas_transition_tpu",
        "pallas_pair_transition_bf16",
        aliases={
            "swiglu": ("ariax_formers.tpu._pallas_transition_tpu", "pallas_pair_swiglu_bf16"),
            "reference_swiglu": ("ariax_formers.tpu._pallas_transition_tpu", "reference_pair_swiglu"),
            "forward_haiku": ("ariax_formers.tpu._accel_tpu", "tpu_transition_forward"),
            "resolve_relu_mask": ("ariax_formers.tpu._pallas_transition_tpu", "resolve_pair_trans_relu_mask"),
            "pack_relu_mask": ("ariax_formers.tpu._pallas_transition_tpu", "_pack_relu_mask_u32"),
            "apply_relu_mask": ("ariax_formers.tpu._pallas_transition_tpu", "_apply_packed_relu_mask_u32"),
            "reference": ("ariax_formers.tpu._pallas_transition_tpu", "reference_pair_transition"),
            "qualify": ("ariax_formers.tpu._pallas_transition_tpu", "qualify_tpu_pair_transition"),
        },
    )


def _make_opm_op() -> _LazyTpuOp:
    return _LazyTpuOp(
        "opm",
        "ariax_formers.tpu._pallas_tpu_ops",
        "pallas_opm_epilogue_bf16",
        aliases={
            "epilogue": ("ariax_formers.tpu._pallas_tpu_ops", "pallas_opm_epilogue_bf16"),
            "forward_haiku": ("ariax_formers.tpu._accel_tpu", "tpu_outer_product_mean_forward"),
            "can_use": ("ariax_formers.tpu._accel_tpu", "can_use_pallas_opm_epilogue"),
            "reference": ("ariax_formers.tpu._pallas_tpu_ops", "reference_opm_epilogue"),
            "qualify": ("ariax_formers.tpu._pallas_tpu_ops", "qualify_tpu_opm_epilogue"),
        },
    )


def _make_pair_boundary_op() -> _LazyTpuOp:
    return _LazyTpuOp(
        "pair_boundary",
        "ariax_formers.tpu._pallas_pair_boundary_tpu",
        "pallas_residual_dropout_ln_bf16",
        aliases={
            "residual_dropout_ln": ("ariax_formers.tpu._pallas_pair_boundary_tpu", "pallas_residual_dropout_ln_bf16"),
            "residual_dropout_add": ("ariax_formers.tpu._pallas_pair_boundary_tpu", "pallas_residual_dropout_add_bf16"),
            "can_use": ("ariax_formers.tpu._pallas_pair_boundary_tpu", "can_use_pair_boundary"),
            "select_tiles": ("ariax_formers.tpu._pallas_pair_boundary_tpu", "select_pair_boundary_tiles"),
            "qualify": ("ariax_formers.tpu._pallas_pair_boundary_tpu", "qualify_tpu_pair_boundary"),
        },
    )


def _make_ipa_op() -> _LazyTpuOp:
    return _LazyTpuOp(
        "ipa",
        "ariax_formers.tpu._pallas_ipa_tpu",
        "compute_ipa_attn_qk_point_hqk",
        aliases={
            "point_dist2_centered": ("ariax_formers.tpu._pallas_ipa_tpu", "ipa_point_dist2_weighted_hqk_centered"),
            "point_dist2_mosaic": ("ariax_formers.tpu._pallas_ipa_tpu", "ipa_point_dist2_weighted_hqk_mosaic"),
            "mode": ("ariax_formers.tpu._pallas_ipa_tpu", "tpu_ipa_mode"),
            "enabled": ("ariax_formers.tpu._pallas_ipa_tpu", "tpu_fast_ipa_enabled"),
        },
    )


def _make_remat_op() -> _LazyTpuOp:
    return _LazyTpuOp(
        "remat",
        "ariax_formers.tpu._tpu_remat",
        "resolve_tpu_remat_policy",
        aliases={
            "auto_select": ("ariax_formers.tpu._tpu_remat", "auto_select_tpu_remat_policy"),
            "resolve": ("ariax_formers.tpu._tpu_remat", "resolve_tpu_remat_policy"),
            "fallback_ladder": ("ariax_formers.tpu._tpu_remat", "tpu_remat_fallback_ladder"),
            "estimate_residual_gib": ("ariax_formers.tpu._tpu_remat", "estimate_tpu_remat_residual_gib"),
            "wrap": ("ariax_formers.tpu._tpu_remat", "wrap_tpu_remat"),
            "run_layer_stack": ("ariax_formers.tpu._tpu_remat", "run_tpu_layer_stack"),
            "joint_extra_enabled": ("ariax_formers.tpu._tpu_remat", "tpu_remat_joint_extra_enabled"),
            "mr_bias_enabled": ("ariax_formers.tpu._tpu_remat", "tpu_remat_mr_bias_enabled"),
            "s3_z_long_enabled": ("ariax_formers.tpu._tpu_remat", "tpu_remat_s3_z_long_enabled"),
            "policies": ("ariax_formers.tpu._tpu_remat", "TPU_REMAT_POLICIES"),
            "w3_policies": ("ariax_formers.tpu._tpu_remat", "TPU_REMAT_W3_POLICIES"),
        },
    )


def _tpu_precision_ok_for_bf16() -> bool:
    ok, _ = _env.is_tpu_precision_supported()
    if not ok:
        return False
    return _env.resolve_tpu_precision() != "fp32"


def _extract_tpu_act_mask_training(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    act_keys: tuple[str, ...] = ("act", "left_act", "pair_act"),
    mask_keys: tuple[str, ...] = ("mask", "left_mask", "pair_mask"),
) -> tuple[Any, Any, bool, bool]:
    act = args[0] if len(args) >= 1 else None
    mask = args[1] if len(args) >= 2 else None
    is_training = bool(args[2]) if len(args) >= 3 else bool(kwargs.get("is_training", False))
    if act is None:
        for key in act_keys:
            if key in kwargs:
                act = kwargs[key]
                break
    if mask is None:
        for key in mask_keys:
            if key in kwargs:
                mask = kwargs[key]
                break
    if "is_training" in kwargs:
        is_training = bool(kwargs["is_training"])
    return act, mask, is_training, (act is not None and mask is not None)


def _tpu_backend_env_eligible() -> bool:
    if _env.is_disabled():
        return False
    selected = _env.get_afm_backend()
    if selected and selected not in ("auto", "tpu"):
        return False
    if not _tpu_precision_ok_for_bf16():
        return False
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return False
    jax_ok, _ = _check_tpu_jax_supported(jax_mod=jax_mod, check_pltpu=False)
    return jax_ok


_TPU_TRIMUL_CONTRACT = afm_contract.CallContract(
    name="af2.trimul",
    accepted_params={
        "act": ("act", "left_act", "pair_act"),
        "mask": ("mask", "left_mask", "pair_mask"),
        "is_training": ("is_training",),
    },
    allow_unknown_kwargs=False,
    max_positional=3,
)
_TPU_TRIATTN_CONTRACT = afm_contract.CallContract(
    name="af2.triattn",
    accepted_params={
        "pair_act": ("pair_act", "act"),
        "pair_mask": ("pair_mask", "mask"),
        "is_training": ("is_training",),
    },
    allow_unknown_kwargs=False,
    max_positional=3,
)
_TPU_TRIATTN_PRENORM_CONTRACT = afm_contract.CallContract(
    name="af2.triattn_prenorm",
    accepted_params={
        "pair_act": ("pair_act", "act"),
        "pair_mask": ("pair_mask", "mask"),
        "x_ln": ("x_ln",),
        "bias": ("bias",),
        "is_training": ("is_training",),
    },
    allow_unknown_kwargs=False,
    max_positional=3,
)
_TPU_TRANSITION_CONTRACT = afm_contract.CallContract(
    name="af2.transition",
    accepted_params={
        "act": ("act", "left_act", "pair_act"),
        "mask": ("mask", "left_mask", "pair_mask"),
        "is_training": ("is_training",),
    },
    allow_unknown_kwargs=False,
    max_positional=3,
)
_TPU_OPM_CONTRACT = afm_contract.CallContract(
    name="af2.opm",
    accepted_params={
        "msa": ("msa", "act"),
        "mask": ("mask",),
        "pair": ("pair",),
        "safe_key": ("safe_key",),
        "use_dropout": ("use_dropout",),
        "is_training": ("is_training",),
    },
    allow_unknown_kwargs=False,
    max_positional=3,
)


def _bind_tpu_act_mask_training(
    orig_fn: Callable[..., Any],
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    contract: afm_contract.CallContract,
    act_key: str = "act",
    mask_key: str = "mask",
) -> tuple[Any, Any, bool, bool]:
    bound = afm_contract.bind_strict(orig_fn, inst, args, kwargs, contract=contract)
    if bound is None:
        return None, None, False, False
    act = bound.values.get(act_key)
    mask = bound.values.get(mask_key)
    if act is None or mask is None:
        return None, None, False, False
    is_training = afm_contract.static_bool_or_none(bound.values.get("is_training", False))
    if is_training is None:
        return None, None, False, False
    return act, mask, is_training, True


def _tpu_sublayer_trimul(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible TriangleMultiplication adapter for ``_af2_common``."""
    if not _tpu_backend_env_eligible():
        return None
    if not (hasattr(inst, "config") and hasattr(inst, "global_config")):
        return None
    act, mask, is_training, ok = _bind_tpu_act_mask_training(
        orig_fn, inst, args, kwargs, contract=_TPU_TRIMUL_CONTRACT, act_key="act", mask_key="mask"
    )
    if not ok or is_training:
        return None
    from ariax_formers.tpu import _accel_tpu  # noqa: PLC0415

    if not _accel_tpu.is_tpu_backend():
        return None
    return _accel_tpu.tpu_tri_mul_mosaic_forward(inst, act, mask)


def _tpu_sublayer_triattn(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible TriangleAttention adapter for ``_af2_common``."""
    if not _tpu_backend_env_eligible():
        return None
    if not (hasattr(inst, "config") and hasattr(inst, "global_config")):
        return None
    # Phase 1: Pure-Admit binding & eligibility BEFORE any Haiku name_scope/get_parameter or jax import.
    # Direct pre-normalized call when caller explicitly supplies x_ln and bias (pair_act optional).
    if "x_ln" in kwargs and "bias" in kwargs:
        bound_pre = afm_contract.bind_strict(
            orig_fn, inst, args, kwargs, contract=_TPU_TRIATTN_PRENORM_CONTRACT
        )
        if bound_pre is None:
            return None
        is_tr_pre = afm_contract.static_bool_or_none(bound_pre.values.get("is_training", False))
        pair_mask_pre = bound_pre.values.get("pair_mask")
        x_ln_pre = bound_pre.values.get("x_ln")
        bias_pre = bound_pre.values.get("bias")
        if is_tr_pre is None or is_tr_pre or x_ln_pre is None or bias_pre is None or pair_mask_pre is None:
            return None
        from ariax_formers.tpu import _accel_tpu  # noqa: PLC0415

        if not _accel_tpu.is_tpu_backend():
            return None
        policy_pre = _accel_tpu._mosaic_policy(inst.global_config)
        if policy_pre is None or not _accel_tpu._can_fuse_triattn(inst, x_ln_pre, policy_pre):
            return None
        return _accel_tpu.tpu_triattn_fused_forward(
            inst, x_ln_pre, bias_pre, pair_mask_pre, policy=policy_pre
        )

    pair_act, pair_mask, is_training, ok = _bind_tpu_act_mask_training(
        orig_fn,
        inst,
        args,
        kwargs,
        contract=_TPU_TRIATTN_CONTRACT,
        act_key="pair_act",
        mask_key="pair_mask",
    )
    if not ok or is_training:
        return None
    from ariax_formers.tpu import _accel_tpu  # noqa: PLC0415

    if not _accel_tpu.is_tpu_backend():
        return None
    cfg = inst.config
    gc = inst.global_config
    orientation = str(getattr(cfg, "orientation", ""))
    if orientation not in ("per_row", "per_column"):
        return None
    import jax.numpy as jnp  # noqa: PLC0415

    if getattr(pair_act, "dtype", None) != jnp.bfloat16 or getattr(pair_act, "ndim", 0) != 3:
        return None
    if int(pair_act.shape[0]) != int(pair_act.shape[1]):
        return None
    c_in = int(pair_act.shape[-1])
    num_head = int(cfg.num_head)
    key_dim = int(cfg.get("key_dim", c_in))
    if num_head <= 0 or key_dim % num_head != 0:
        return None
    policy = _accel_tpu._mosaic_policy(gc)
    if policy is None or not _accel_tpu._can_fuse_triattn(inst, pair_act, policy):
        return None

    # Phase 2: Commit (Haiku scopes entered strictly after full admission succeeded).
    import haiku as hk  # noqa: PLC0415

    work_act = pair_act if orientation == "per_row" else jnp.swapaxes(pair_act, -2, -3)
    work_mask = pair_mask if orientation == "per_row" else jnp.swapaxes(pair_mask, -1, -2)
    with hk.experimental.name_scope("query_norm"):
        ln_s = hk.get_parameter("scale", (c_in,), jnp.float32, init=hk.initializers.Constant(1.0))
        ln_o = hk.get_parameter("offset", (c_in,), jnp.float32, init=hk.initializers.Constant(0.0))
    xf = work_act.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.var(xf, axis=-1, keepdims=True)
    x_ln = ((xf - mean) * jnp.reciprocal(jnp.sqrt(var + 1e-5)) * ln_s + ln_o).astype(work_act.dtype)
    weights = hk.get_parameter(
        "feat_2d_weights",
        shape=(c_in, num_head),
        dtype=x_ln.dtype,
        init=hk.initializers.RandomNormal(stddev=1.0 / (c_in ** 0.5)),
    )
    bias = jnp.einsum("qkc,ch->hqk", x_ln, weights)
    out = _accel_tpu.tpu_triattn_fused_forward(inst, x_ln, bias, work_mask, policy=policy)
    if out is not None and orientation == "per_column":
        out = jnp.swapaxes(out, -2, -3)
    return out


def _tpu_sublayer_transition(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible Transition adapter for ``_af2_common``."""
    if not _tpu_backend_env_eligible():
        return None
    if not (hasattr(inst, "config") and hasattr(inst, "global_config")):
        return None
    act, mask, is_training, ok = _bind_tpu_act_mask_training(
        orig_fn, inst, args, kwargs, contract=_TPU_TRANSITION_CONTRACT, act_key="act", mask_key="mask"
    )
    if not ok or is_training:
        return None
    from ariax_formers.tpu import _accel_tpu  # noqa: PLC0415

    if not _accel_tpu.is_tpu_backend():
        return None
    return _accel_tpu.tpu_transition_forward(inst, act, mask)


def _tpu_sublayer_opm(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible OuterProductMean adapter for ``_af2_common``.

    Delegates only when ``orig_fn`` explicitly accepts ``tpu_residual`` and
    ``tpu_drop_scale`` AND the fused residual context (``pair``, ``safe_key``,
    ``use_dropout``) is supplied; otherwise declines cleanly BEFORE touching
    ``safe_key``.
    """
    if not _tpu_backend_env_eligible():
        return None
    if not (hasattr(inst, "config") and hasattr(inst, "global_config")):
        return None
    # Strictly verify orig_fn supports fused residual kwargs BEFORE touching safe_key!
    try:
        orig_sig = inspect.signature(orig_fn)
    except (TypeError, ValueError):
        return None
    if "tpu_residual" not in orig_sig.parameters or "tpu_drop_scale" not in orig_sig.parameters:
        return None
    bound = afm_contract.bind_strict(orig_fn, inst, args, kwargs, contract=_TPU_OPM_CONTRACT)
    if bound is None:
        return None
    pair = bound.values.get("pair")
    safe_key = bound.values.get("safe_key")
    use_dropout = bound.values.get("use_dropout")
    act = bound.values.get("msa")
    mask = bound.values.get("mask")
    if act is None or mask is None or pair is None or safe_key is None or use_dropout is None:
        return None
    is_training = afm_contract.static_bool_or_none(bound.values.get("is_training", False))
    if is_training is None or is_training:
        return None
    use_drop_static = afm_contract.static_bool_or_none(use_dropout)
    if use_drop_static is None:
        return None
    from ariax_formers.tpu import _accel_tpu  # noqa: PLC0415

    if not _accel_tpu.is_tpu_backend():
        return None
    return _accel_tpu.tpu_outer_product_mean_forward(
        inst,
        act,
        mask,
        pair,
        safe_key,
        use_drop_static,
    )


def _tpu_sublayer_ipa(inst: Any, orig_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any | None:
    """Haiku-compatible InvariantPointAttention adapter.

    Declines raw ``(inputs_1d, inputs_2d, mask, affine, is_training=False)`` calls
    so ``_af2_common`` falls back cleanly without signature mismatch.
    """
    del inst, orig_fn, args, kwargs
    return None


_AF3_SUPPORTED_CLASSES: frozenset[str] = frozenset({
    "PairformerStack",
    "PairformerIteration",
    "MsaModule",
    "DiffusionTransformer",
})

_AF3_DISPATCH_LOCK = threading.Lock()
_AF3_DISPATCH_STATS: dict[str, int] = {
    "triattn": 0,
    "trimul": 0,
    "pair_transition_swiglu": 0,
    "opm": 0,
    "declined": 0,
}


def _bump_af3_stat(key: str, count: int = 1) -> None:
    with _AF3_DISPATCH_LOCK:
        _AF3_DISPATCH_STATS[key] = _AF3_DISPATCH_STATS.get(key, 0) + int(count)


def get_af3_dispatch_stats() -> dict[str, int]:
    """Return snapshot of per-op TPU AF3 Mosaic dispatch counters."""
    with _AF3_DISPATCH_LOCK:
        return dict(_AF3_DISPATCH_STATS)


def reset_af3_dispatch_stats() -> None:
    """Zero all per-op TPU AF3 Mosaic dispatch counters."""
    with _AF3_DISPATCH_LOCK:
        for k in _AF3_DISPATCH_STATS:
            _AF3_DISPATCH_STATS[k] = 0


def _af3_ops_enabled(env: Mapping[str, str] | None = None) -> bool:
    if _env.is_disabled(env=env):
        return False
    selected = _env.get_afm_backend(env=env)
    if selected and selected not in ("auto", "tpu"):
        return False
    prec_ok, _ = _env.is_tpu_precision_supported(env=env)
    if not prec_ok:
        return False
    jax_ok, _ = _check_tpu_jax_supported(env=env, jax_mod=sys.modules.get("jax"), check_pltpu=False)
    if not jax_ok:
        return False
    return _env.tpu_env_enabled("AFM_TPU_AF3_OPS", default="1", env=env)


def _af3_run_norm_bf16(
    jnp: Any,
    x: Any,
    scale: Any,
    offset: Any | None,
    eps: float,
) -> Any:
    xf = x.astype(jnp.float32)
    mean = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    h = (xf - mean) * (1.0 / jnp.sqrt(var + eps)) * scale.astype(jnp.float32)
    if offset is not None:
        h = h + offset.astype(jnp.float32)
    return h.astype(jnp.bfloat16)


def _af3_dispatch_trimul_block(
    jnp: Any,
    jax: Any,
    pf_ops: Any,
    trimul_mod: Any,
    z: Any,
    eff_2d: Any,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    outgoing: bool,
    c_z: int,
    l_dim: int,
    is_v6e: bool,
) -> tuple[Any, bool]:
    op_flags = int(cfg["op_flags"])
    nk = int(cfg["norm_kind"])
    eps = float(cfg["ln_eps_f32"])
    has_offset = bool(cfg["norm_has_offset"])
    has_bias = bool(op_flags & pf_ops.AFM_PF_OP_TRIMUL_HAS_BIAS)
    swap_ab = (not outgoing) and bool(op_flags & pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB)
    c_mid = int(cfg.get("C_z_mid") or c_z)
    eq = "ikc,jkc->ijc" if outgoing else ("kjc,kic->ijc" if swap_ab else "kic,kjc->ijc")

    shape_ok = (
        nk == pf_ops.AFM_PF_NORM_LN
        and c_z >= _tpu_tuning.TPU_V6E_AF3_TRIMUL_MIN_C
        and c_mid == c_z
        and (l_dim >= _tpu_tuning.TPU_V6E_AF3_TRIMUL_MIN_N or not is_v6e)
        and trimul_mod.can_use_pallas_trimul_mosaic(
            z, equation=eq, pair_mask=eff_2d, c_mid=c_mid, variant="3stage"
        )
    )
    if not shape_ok:
        delta = pf_ops._trimul_jax(jax, jnp, z, eff_2d, w, cfg, outgoing=outgoing)
        return (z.astype(jnp.float32) + delta).astype(z.dtype), False

    lp_w = w["left_p_w"].T
    rp_w = w["right_p_w"].T
    lg_w = w["left_g_w"].T
    rg_w = w["right_g_w"].T
    w_pg4 = jnp.concatenate([lp_w, rp_w, lg_w, rg_w], axis=1).astype(jnp.bfloat16)
    if has_bias:
        b_pg4 = jnp.concatenate(
            [w["left_p_b"], w["right_p_b"], w["left_g_b"], w["right_g_b"]], axis=0
        ).astype(jnp.float32)
        b_out = w["out_p_b"].astype(jnp.float32)
        b_g = w["out_g_b"].astype(jnp.float32)
    else:
        b_pg4 = jnp.zeros((4 * c_mid,), dtype=jnp.float32)
        b_out = jnp.zeros((c_z,), dtype=jnp.float32)
        b_g = jnp.zeros((c_z,), dtype=jnp.float32)
    lis = w["ln_in_scale"].astype(jnp.float32)
    lio = (
        w["ln_in_offset"].astype(jnp.float32)
        if has_offset and w.get("ln_in_offset") is not None
        else jnp.zeros((c_z,), dtype=jnp.float32)
    )
    lcs = w["ln_out_scale"].astype(jnp.float32)
    lco = (
        w["ln_out_offset"].astype(jnp.float32)
        if has_offset and w.get("ln_out_offset") is not None
        else jnp.zeros((c_mid,), dtype=jnp.float32)
    )
    out = trimul_mod.pallas_trimul_3stage(
        z, w_pg4, b_pg4, lis, lio, lcs, lco,
        w["out_p_w"].T.astype(jnp.bfloat16), b_out,
        w["out_g_w"].T.astype(jnp.bfloat16), b_g,
        pair_mask=eff_2d,
        equation=eq,
        residual_add=True,
        eps=eps,
    )
    return out.astype(z.dtype), True


def _static_mask_is_all_valid(jax: Any, jnp: Any, mask: Any | None) -> bool | None:
    """Return True/False only when ``mask`` and its reduction are concrete (never a Tracer)."""
    if mask is None:
        return True
    if isinstance(mask, jax.core.Tracer):
        return None
    res = jnp.all(mask > 0)
    if isinstance(res, jax.core.Tracer):
        return None
    return bool(res)


def _static_triattn_mask_semantics_ok(
    jax: Any,
    jnp: Any,
    eff_2d: Any | None,
    *,
    op_flags: int,
    mask_bias: float,
    ending: bool,
    pf_ops: Any,
    mask_all_valid: bool | None = None,
) -> bool | None:
    """Resolve static TriAttn hard-mask compatibility without calling ``bool()`` on a Tracer.

    Returns ``True`` when hard-masking agrees with additive ``attn_mask_bias`` for
    this orientation, ``False`` when concrete padding violates hard-mask parity,
    or ``None`` when the mask or reduction is traced inside ``jax.jit`` / ``lax.scan``.
    """
    if (
        mask_all_valid is True
        or eff_2d is None
        or (op_flags & pf_ops.AFM_PF_OP_MASK_ALL_VALID)
    ):
        return True
    if isinstance(eff_2d, jax.core.Tracer):
        return None
    pm_check = jnp.swapaxes(eff_2d, 0, 1) if ending else eff_2d
    all_valid_res = jnp.all(pm_check > 0)
    if isinstance(all_valid_res, jax.core.Tracer):
        return None
    if bool(all_valid_res):
        return True
    hard_bias = (math.isinf(mask_bias) and mask_bias < 0.0) or (
        math.isfinite(mask_bias) and mask_bias <= -1e8
    )
    if not hard_bias:
        return False
    dead_row_res = jnp.any(jnp.all(pm_check <= 0, axis=-1))
    if isinstance(dead_row_res, jax.core.Tracer):
        return None
    return not bool(dead_row_res)


def _af3_dispatch_triattn_block(
    jnp: Any,
    jax: Any,
    pf_ops: Any,
    pallas_tpu: Any,
    z: Any,
    eff_2d: Any | None,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    ending: bool,
    c_z: int,
    l_dim: int,
    mask_all_valid: bool | None = None,
    mask_semantics_ok: bool | None = None,
    use_zero_transpose_end: bool | None = None,
    interpret: bool | None = None,
) -> tuple[Any, bool]:
    op_flags = int(cfg["op_flags"])
    nk = int(cfg["norm_kind"])
    eps = float(cfg["ln_eps_f32"])
    has_offset = bool(cfg["norm_has_offset"])
    has_bias = bool(op_flags & pf_ops.AFM_PF_OP_TRIATTN_HAS_BIAS)
    no_tr = ending and bool(op_flags & pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE)
    h_tri = int(cfg["H_tri"])
    d_tri = int(cfg["D_tri"])
    mask_bias = float(cfg.get("attn_mask_bias", -1e9))

    # pallas_triattn_fused_v2 hard-masks invalid keys (-inf) and returns zero delta on
    # fully-masked key rows, whereas _triattn_jax adds finite `attn_mask_bias` and
    # produces softmax(logits + mask_bias) @ V on fully-masked rows. Only dispatch to
    # fused hard-masking when additive masking and hard masking agree identically.
    if mask_semantics_ok is not None:
        eff_mask_ok = bool(mask_semantics_ok)
    elif (
        mask_all_valid is True
        or eff_2d is None
        or (op_flags & pf_ops.AFM_PF_OP_MASK_ALL_VALID)
    ):
        eff_mask_ok = True
    else:
        eff_mask_ok = (
            _static_triattn_mask_semantics_ok(
                jax,
                jnp,
                eff_2d,
                op_flags=op_flags,
                mask_bias=mask_bias,
                ending=ending,
                pf_ops=pf_ops,
                mask_all_valid=mask_all_valid,
            )
            is True
        )

    shape_ok = (
        nk == pf_ops.AFM_PF_NORM_LN
        and l_dim >= _tpu_tuning.TPU_V6E_AF3_TRIATTN_MIN_N
        and eff_mask_ok
        and pallas_tpu.can_use_triattn_fused_v2(
            l_dim, c_z, h_tri, d_tri, residual_add=True
        )
    )
    if not shape_ok:
        eff_2d_ref = jnp.ones((l_dim, l_dim), dtype=jnp.uint8) if eff_2d is None else eff_2d
        delta = pf_ops._triattn_jax(jax, jnp, z, eff_2d_ref, w, cfg, ending=ending)
        return (z.astype(jnp.float32) + delta).astype(z.dtype), False

    ln_off = w.get("ln_offset") if has_offset else None
    b_w_t = w["b_w"].T.astype(jnp.bfloat16)
    w_q = w["q_w"].T.reshape((c_z, h_tri, d_tri)).astype(jnp.bfloat16)
    w_k = w["k_w"].T.reshape((c_z, h_tri, d_tri)).astype(jnp.bfloat16)
    w_v = w["v_w"].T.reshape((c_z, h_tri, d_tri)).astype(jnp.bfloat16)
    w_g = w["g_w"].T.reshape((c_z, h_tri, d_tri)).astype(jnp.bfloat16)
    w_o = w["o_w"].T.reshape((h_tri, d_tri, c_z)).astype(jnp.bfloat16)
    b_o = w["o_b"].astype(jnp.float32) if has_bias else jnp.zeros((c_z,), dtype=jnp.float32)
    b_g = w["g_b"].reshape((h_tri, d_tri)).astype(jnp.float32) if has_bias else None

    if ending:
        from ariax_formers.tpu import _af3_pallas  # noqa: PLC0415

        eff_zero_tr = (
            _af3_pallas.af3_zero_transpose_end_enabled()
            if use_zero_transpose_end is None
            else bool(use_zero_transpose_end)
        )
        if eff_zero_tr:
            out = _af3_pallas.pallas_af3_triattn_end_bf16(
                z,
                eff_2d,
                w["ln_scale"],
                b_w_t,
                w_q,
                w_k,
                w_v,
                w_g,
                w_o,
                ln_offset=ln_off,
                b_g=b_g,
                b_o=b_o,
                end_bias_no_transpose=no_tr,
                eps=eps,
                residual_add=True,
                use_zero_transpose=True,
                interpret=interpret,
                mask_all_valid=mask_all_valid,
            )
            return out.astype(z.dtype), True

    z_work = jnp.swapaxes(z, 0, 1) if ending else z
    pm_work = (
        jnp.ones((l_dim, l_dim), dtype=jnp.uint8)
        if eff_2d is None
        else (jnp.swapaxes(eff_2d, 0, 1) if ending else eff_2d)
    )
    x_ln = _af3_run_norm_bf16(jnp, z_work, w["ln_scale"], ln_off, eps)
    bias = (
        jnp.einsum("ijc,ch->hji", x_ln, b_w_t, preferred_element_type=jnp.float32)
        if no_tr
        else jnp.einsum("ijc,ch->hij", x_ln, b_w_t, preferred_element_type=jnp.float32)
    ).astype(jnp.bfloat16)

    out = pallas_tpu.pallas_triattn_fused_v2(
        x_ln, bias, pm_work, w_q, w_k, w_v, w_g, w_o, b_o,
        b_g=b_g, x_res=z_work, residual_add=True,
    )
    if ending:
        out = jnp.swapaxes(out, 0, 1)
    return out.astype(z.dtype), True


def _af3_dispatch_pair_transition(
    jnp: Any,
    jax: Any,
    pf_ops: Any,
    trans_mod: Any,
    z: Any,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    l_dim: int,
) -> tuple[Any, bool]:
    op_flags = int(cfg["op_flags"])
    is_swiglu = bool(op_flags & pf_ops.AFM_PF_OP_TRANS_SWIGLU)
    nk = int(cfg["norm_kind"])
    eps = float(cfg["ln_eps_f32"])
    has_offset = bool(cfg["norm_has_offset"])
    if (
        is_swiglu
        and nk == pf_ops.AFM_PF_NORM_LN
        and l_dim >= _tpu_tuning.TPU_V6E_AF3_PAIR_SWIGLU_MIN_N
    ):
        ln_off = w.get("ln_offset") if has_offset else None
        out = trans_mod.pallas_pair_swiglu_bf16(
            z,
            w["ln_scale"],
            w["w_a"].T,
            w["w_b"].T,
            w["w_out"].T,
            ln_offset=ln_off,
            residual_add=True,
            eps=eps,
        )
        return out.astype(z.dtype), True
    delta = pf_ops._transition_jax(jax, jnp, z, w, cfg)
    return (z.astype(jnp.float32) + delta).astype(z.dtype), False


def _af3_dispatch_opm(
    jnp: Any,
    pf_ops: Any,
    ops_mod: Any,
    m: Any,
    z: Any,
    mm_eff: Any | None,
    sw_eff: Any | None,
    eff_sm: Any | None,
    w: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    n_msa: int,
) -> tuple[Any, bool]:
    op_flags = int(cfg["op_flags"])
    nk = int(cfg["norm_kind"])
    eps = float(cfg["ln_eps_f32"])
    opm_eps = float(cfg.get("opm_eps", 1e-3))
    has_offset = bool(cfg["norm_has_offset"])
    bias_after_mean = bool(op_flags & pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN)
    has_lr_bias = bool(op_flags & pf_ops.AFM_PF_OP_OPM_HAS_LR_BIAS)
    has_out_bias = bool(op_flags & pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS)

    if n_msa > _tpu_tuning.TPU_V6E_AF3_OPM_MAX_S or nk != pf_ops.AFM_PF_NORM_LN:
        delta = pf_ops._opm_jax(jnp, m, mm_eff, sw_eff, w, cfg, seq_mask=eff_sm)
        return (z.astype(jnp.float32) + delta).astype(z.dtype), False

    import jax  # noqa: PLC0415

    m_valid = (
        jnp.ones((m.shape[0], m.shape[1]), dtype=jnp.bool_)
        if mm_eff is None
        else (mm_eff > 0)
    )
    if eff_sm is not None:
        sm_b = eff_sm > 0
        m_valid = m_valid & jax.lax.broadcast_in_dim(sm_b, m_valid.shape, (1,))
    else:
        sm_b = None
    if sw_eff is not None:
        sw_f32 = sw_eff.astype(jnp.float32)
        sw_pos = jnp.isfinite(sw_f32) & (sw_f32 > 0.0)
        sw_safe = jnp.where(sw_pos, sw_f32, 0.0)
        sw_sqrt = jnp.where(sw_pos, jnp.sqrt(jnp.where(sw_pos, sw_f32, 1.0)), 0.0)
        m_valid = m_valid & jax.lax.broadcast_in_dim(sw_pos, m_valid.shape, (0,))
    else:
        sw_safe = None
        sw_sqrt = None

    m_valid_m = jax.lax.broadcast_in_dim(m_valid, m.shape, (0, 1))
    m_safe = jnp.where(m_valid_m, m, jnp.zeros((), dtype=m.dtype))
    h = pf_ops._apply_norm_jax(
        jnp, m_safe, w["ln_scale"], w.get("ln_offset") if has_offset else None, nk, eps
    )
    mm_bin = m_valid.astype(jnp.float32)
    left = pf_ops._linear_jax(jnp, h, w["left_w"], w.get("left_b") if has_lr_bias else None)
    right = pf_ops._linear_jax(jnp, h, w["right_w"], w.get("right_b") if has_lr_bias else None)
    m_valid_opm = jax.lax.broadcast_in_dim(m_valid, left.shape, (0, 1))
    if sw_safe is not None and sw_sqrt is not None:
        left = jnp.einsum("sl,slc->slc", mm_bin, jnp.einsum("s,slc->slc", sw_sqrt, left))
        right = jnp.einsum("sl,slc->slc", mm_bin, jnp.einsum("s,slc->slc", sw_sqrt, right))
        mm_denom = jnp.einsum("s,sl->sl", sw_safe, mm_bin)
    else:
        left = jnp.einsum("sl,slc->slc", mm_bin, left)
        right = jnp.einsum("sl,slc->slc", mm_bin, right)
        mm_denom = mm_bin
    left = jnp.where(m_valid_opm, left, 0.0).astype(jnp.bfloat16)
    right = jnp.where(m_valid_opm, right, 0.0).astype(jnp.bfloat16)

    if sm_b is not None:
        z_valid_2d = jax.lax.broadcast_in_dim(sm_b, (z.shape[0], z.shape[1]), (0,)) & jax.lax.broadcast_in_dim(
            sm_b, (z.shape[0], z.shape[1]), (1,)
        )
        z_res = jnp.where(
            jax.lax.broadcast_in_dim(z_valid_2d, z.shape, (0, 1)),
            z,
            jnp.zeros((), dtype=z.dtype),
        )
    else:
        z_res = z

    inv_norm = jnp.reciprocal(opm_eps + jnp.einsum("si,sj->ij", mm_denom, mm_bin))
    out_b = w.get("out_b") if has_out_bias else None
    epilogue_b = None if bias_after_mean else out_b
    out = ops_mod.pallas_opm_epilogue_bf16(
        left, right, w["out_w"].T.astype(jnp.bfloat16), epilogue_b, inv_norm,
        x_res=z_res, residual_add=True,
    )
    if bias_after_mean and out_b is not None:
        out = (out.astype(jnp.float32) + out_b.astype(jnp.float32)).astype(z.dtype)
    return out.astype(z.dtype), True


def _resolve_static_bool_flag(val: Any, *, default: bool = False) -> bool | None:
    """Return concrete bool or ``None`` if *val* is a JAX Tracer or non-boolean."""
    if val is None:
        return default
    return afm_contract.static_bool_or_none(val)


def _extract_af3_masks(
    cname: str,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[Any, Any, Any, Any]:
    """Resolve ``(seq_mask, pair_mask, msa_mask, seq_weights)`` positionally or by alias."""
    seq_mask = kwargs.get("seq_mask")
    if seq_mask is None:
        seq_mask = kwargs.get("single_mask")
    if seq_mask is None:
        seq_mask = kwargs.get("s_mask")
    pair_mask = kwargs.get("pair_mask")
    if pair_mask is None:
        pair_mask = kwargs.get("z_mask")
    if pair_mask is None:
        pair_mask = kwargs.get("mask")
    msa_mask = kwargs.get("msa_mask")
    seq_weights = kwargs.get("seq_weights")

    # Inspect inst.__call__ when present so reordered positional signatures bind accurately.
    call_fn = getattr(inst, "__call__", None)
    raw_call = getattr(call_fn, "__wrapped__", call_fn) if callable(call_fn) else None
    if callable(raw_call):
        try:
            sig = inspect.signature(raw_call)
            params = list(sig.parameters.values())
            has_varpos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            if not has_varpos and len(args) >= 3:
                ba = sig.bind_partial(*args, **kwargs)
                for k, v in ba.arguments.items():
                    if k in ("seq_mask", "single_mask", "s_mask") and seq_mask is None:
                        seq_mask = v
                    elif k in ("pair_mask", "z_mask", "mask") and pair_mask is None:
                        pair_mask = v
                    elif k == "msa_mask" and msa_mask is None:
                        msa_mask = v
                    elif k == "seq_weights" and seq_weights is None:
                        seq_weights = v
        except (TypeError, ValueError):
            pass

    if cname in ("PairformerStack", "PairformerIteration"):
        if seq_mask is None and len(args) >= 3:
            seq_mask = args[2]
        if pair_mask is None and len(args) >= 4:
            pair_mask = args[3]
    elif cname == "MsaModule":
        if msa_mask is None and len(args) >= 3:
            msa_mask = args[2]
        if seq_mask is None and len(args) >= 4:
            seq_mask = args[3]
        if pair_mask is None and len(args) >= 5:
            pair_mask = args[4]
        if seq_weights is None and len(args) >= 6:
            seq_weights = args[5]
    return seq_mask, pair_mask, msa_mask, seq_weights


def _record_af3_scan_stats(
    jax: Any,
    jnp: Any,
    pf_ops: Any,
    pallas_tpu: Any,
    trimul_mod: Any,
    *,
    n_blk: int,
    z_in: Any,
    eff_2d: Any | None,
    eff_cfg: Mapping[str, Any],
    l_dim: int,
    c_z: int,
    will_opm: bool,
    will_tm: bool,
    will_ta: bool,
    will_sw: bool,
    mask_all_valid: bool | None,
) -> None:
    op_flags = int(eff_cfg["op_flags"])
    if will_opm:
        _bump_af3_stat("opm", n_blk)
    if will_tm:
        c_mid = int(eff_cfg.get("C_z_mid") or c_z)
        swap_ab = bool(op_flags & pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB)
        eq_out = "ikc,jkc->ijc"
        eq_in = "kjc,kic->ijc" if swap_ab else "kic,kjc->ijc"
        tm_out_ok = c_mid == c_z and trimul_mod.can_use_pallas_trimul_mosaic(
            z_in, equation=eq_out, pair_mask=eff_2d, c_mid=c_mid, variant="3stage"
        )
        tm_in_ok = c_mid == c_z and trimul_mod.can_use_pallas_trimul_mosaic(
            z_in, equation=eq_in, pair_mask=eff_2d, c_mid=c_mid, variant="3stage"
        )
        _bump_af3_stat("trimul" if tm_out_ok else "declined", n_blk)
        _bump_af3_stat("trimul" if tm_in_ok else "declined", n_blk)
    if will_ta:
        h_tri = int(eff_cfg["H_tri"])
        d_tri = int(eff_cfg["D_tri"])
        mask_bias = float(eff_cfg.get("attn_mask_bias", -1e9))
        ta_shape_ok = pallas_tpu.can_use_triattn_fused_v2(
            l_dim, c_z, h_tri, d_tri, residual_add=True
        )
        ok_start = ta_shape_ok and (
            _static_triattn_mask_semantics_ok(
                jax, jnp, eff_2d,
                op_flags=op_flags, mask_bias=mask_bias, ending=False,
                pf_ops=pf_ops, mask_all_valid=mask_all_valid,
            ) is True
        )
        ok_end = ta_shape_ok and (
            _static_triattn_mask_semantics_ok(
                jax, jnp, eff_2d,
                op_flags=op_flags, mask_bias=mask_bias, ending=True,
                pf_ops=pf_ops, mask_all_valid=mask_all_valid,
            ) is True
        )
        _bump_af3_stat("triattn" if ok_start else "declined", n_blk)
        _bump_af3_stat("triattn" if ok_end else "declined", n_blk)
    if will_sw:
        _bump_af3_stat("pair_transition_swiglu", n_blk)


def _af3_blocks_scan_compatible(jax: Any, blocks: Any) -> bool:
    if len(blocks) < 2:
        return False
    leaves0, treedef0 = jax.tree_util.tree_flatten(blocks[0])
    sig0 = [(getattr(x, "shape", None), getattr(x, "dtype", None)) for x in leaves0]
    if any(sh is None or dt is None for sh, dt in sig0):
        return False
    for blk in blocks[1:]:
        leaves, treedef = jax.tree_util.tree_flatten(blk)
        if treedef != treedef0:
            return False
        sig = [(getattr(x, "shape", None), getattr(x, "dtype", None)) for x in leaves]
        if sig != sig0:
            return False
    return True


def _tpu_af3_dispatch(cname: str, inst: Any, *args: Any, **kwargs: Any) -> Any | None:
    """AF3-JAX forward-only / frozen-weight design TPU Mosaic dispatcher.

    Matches ``(cname, inst, *args, **kwargs) -> Any | None`` required by
    ``ariax_formers.plugins.alphafold3``. Routes eligible shapes to Pallas
    Mosaic (``TriAttn L>=256``, ``TriMul C>=128 & L>=256``, ``SwiGLU PairTransition
    L>=64``, ``OPM S<=16``) and fails open to XLA on small/unsupported shapes or
    when ``is_training=True``.
    """
    if not _af3_ops_enabled():
        _bump_af3_stat("declined")
        return None
    eff_is_training = _resolve_static_bool_flag(kwargs.get("is_training", False), default=False)
    if eff_is_training is None or eff_is_training:
        _bump_af3_stat("declined")
        return None
    eff_is_inference = _resolve_static_bool_flag(kwargs.get("is_inference", False), default=False)
    if eff_is_inference is None:
        _bump_af3_stat("declined")
        return None
    if cname not in ("PairformerStack", "PairformerIteration", "MsaModule", "DiffusionTransformer"):
        _bump_af3_stat("declined")
        return None
    if sys.modules.get("jax") is None or len(args) < 2:
        _bump_af3_stat("declined")
        return None

    from ariax_formers.tpu import _accel_tpu  # noqa: PLC0415

    if not _accel_tpu.is_tpu_backend():
        _bump_af3_stat("declined")
        return None

    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    from ariax_formers.jax import pairformer_ops as pf_ops  # noqa: PLC0415
    from ariax_formers.tpu import (  # noqa: PLC0415
        _pallas_tpu,
        _pallas_tpu_ops,
        _pallas_transition_tpu,
        _pallas_trimul_mosaic,
    )

    extracted = pf_ops._extract_af3_blocks_and_cfg(cname, inst, args, kwargs)
    if extracted is None:
        _bump_af3_stat("declined")
        return None
    blocks, eff_cfg = extracted
    op_flags = int(eff_cfg["op_flags"])
    skip_tm = bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIMUL)
    skip_ta = bool(op_flags & pf_ops.AFM_PF_OP_SKIP_TRIATTN)
    is_swiglu = bool(op_flags & pf_ops.AFM_PF_OP_TRANS_SWIGLU)
    nk = int(eff_cfg["norm_kind"])

    if cname in ("PairformerStack", "PairformerIteration"):
        s_in, z_in = args[0], args[1]
        if getattr(z_in, "ndim", 0) != 3 or int(z_in.shape[0]) != int(z_in.shape[1]):
            _bump_af3_stat("declined")
            return None
        if getattr(z_in, "dtype", None) != jnp.bfloat16:
            _bump_af3_stat("declined")
            return None
        l_dim, c_z = int(z_in.shape[0]), int(z_in.shape[2])
        _, hw_mxu, hw_chip = _pallas_tpu._get_tpu_hw()
        is_v6e = _tpu_tuning.is_v6e_or_newer(chip_version=hw_chip, mxu_column_size=hw_mxu)

        will_tm = (not skip_tm) and nk == pf_ops.AFM_PF_NORM_LN and c_z >= _tpu_tuning.TPU_V6E_AF3_TRIMUL_MIN_C and (l_dim >= _tpu_tuning.TPU_V6E_AF3_TRIMUL_MIN_N or not is_v6e)
        will_ta = (not skip_ta) and nk == pf_ops.AFM_PF_NORM_LN and l_dim >= _tpu_tuning.TPU_V6E_AF3_TRIATTN_MIN_N
        will_sw = is_swiglu and nk == pf_ops.AFM_PF_NORM_LN and l_dim >= _tpu_tuning.TPU_V6E_AF3_PAIR_SWIGLU_MIN_N
        if not (will_tm or will_ta or will_sw):
            _bump_af3_stat("declined")
            return None

        seq_mask_in, pair_mask_in, _unused_mm, _unused_sw = _extract_af3_masks(cname, inst, args, kwargs)
        mask_flags = op_flags & ~pf_ops.AFM_PF_OP_MASK_ALL_VALID if (
            seq_mask_in is not None or pair_mask_in is not None
        ) else op_flags
        eff_sm, eff_pm, eff_2d = pf_ops._resolve_pair_masks_ref(
            jnp, mask_flags, l_dim, seq_mask_in, pair_mask_in
        )
        if seq_mask_in is None and pair_mask_in is None:
            mask_all_valid: bool | None = True
        else:
            mask_all_valid = _static_mask_is_all_valid(jax, jnp, eff_2d)
        has_single = s_in is not None and bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_APB)
        if cname == "PairformerStack" and _af3_blocks_scan_compatible(jax, blocks):
            from ariax_formers.tpu import _af3_pallas  # noqa: PLC0415

            scan_cfg = dict(eff_cfg)
            scan_cfg["op_flags"] = mask_flags
            stacked = _af3_pallas.stack_af3_block_weights(blocks)
            s_out, z_out = _af3_pallas.af3_pairformer_scan_tpu(
                s_in if has_single else None,
                z_in,
                stacked,
                scan_cfg,
                seq_mask=seq_mask_in,
                pair_mask=pair_mask_in,
                is_inference=eff_is_inference,
                chip_version=hw_chip,
                mask_all_valid=mask_all_valid,
            )
            _record_af3_scan_stats(
                jax, jnp, pf_ops, _pallas_tpu, _pallas_trimul_mosaic,
                n_blk=len(blocks), z_in=z_in, eff_2d=eff_2d, eff_cfg=scan_cfg,
                l_dim=l_dim, c_z=c_z,
                will_opm=False, will_tm=will_tm, will_ta=will_ta, will_sw=will_sw,
                mask_all_valid=mask_all_valid,
            )
            return s_out, z_out
        z = z_in
        s = s_in.astype(jnp.float32) if has_single else None
        eff_2d_3d = (
            jax.lax.broadcast_in_dim(eff_2d > 0, z.shape, (0, 1))
            if (seq_mask_in is not None or pair_mask_in is not None)
            else None
        )
        sm_2d = (
            jax.lax.broadcast_in_dim(eff_sm > 0, s.shape, (0,))
            if (has_single and s is not None and eff_sm is not None)
            else None
        )
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
        if sm_2d is not None and s is not None:
            s = jnp.where(sm_2d, s, jnp.zeros((), dtype=s.dtype))
        any_hit = False
        for bw in blocks:
            if not skip_tm:
                z, h1 = _af3_dispatch_trimul_block(
                    jnp, jax, pf_ops, _pallas_trimul_mosaic, z, eff_2d, bw["tm_out"], eff_cfg,
                    outgoing=True, c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
                )
                if h1:
                    _bump_af3_stat("trimul")
                    any_hit = True
                elif will_tm:
                    _bump_af3_stat("declined")
                z, h2 = _af3_dispatch_trimul_block(
                    jnp, jax, pf_ops, _pallas_trimul_mosaic, z, eff_2d, bw["tm_in"], eff_cfg,
                    outgoing=False, c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
                )
                if h2:
                    _bump_af3_stat("trimul")
                    any_hit = True
                elif will_tm:
                    _bump_af3_stat("declined")
            if not skip_ta:
                if eff_2d_3d is not None:
                    z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
                z, h3 = _af3_dispatch_triattn_block(
                    jnp, jax, pf_ops, _pallas_tpu, z, eff_2d, bw["ta_start"], eff_cfg,
                    ending=False, c_z=c_z, l_dim=l_dim, mask_all_valid=mask_all_valid,
                )
                if h3:
                    _bump_af3_stat("triattn")
                    any_hit = True
                elif will_ta:
                    _bump_af3_stat("declined")
                z, h4 = _af3_dispatch_triattn_block(
                    jnp, jax, pf_ops, _pallas_tpu, z, eff_2d, bw["ta_end"], eff_cfg,
                    ending=True, c_z=c_z, l_dim=l_dim, mask_all_valid=mask_all_valid,
                )
                if h4:
                    _bump_af3_stat("triattn")
                    any_hit = True
                elif will_ta:
                    _bump_af3_stat("declined")
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
            z, h5 = _af3_dispatch_pair_transition(
                jnp, jax, pf_ops, _pallas_transition_tpu, z, bw["pair_trans"], eff_cfg, l_dim=l_dim,
            )
            if h5:
                _bump_af3_stat("pair_transition_swiglu")
                any_hit = True
            elif will_sw:
                _bump_af3_stat("declined")
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
            if has_single and s is not None:
                s = s + pf_ops._single_apb_jax(jax, jnp, s, z, None, eff_sm, eff_pm, bw["single_apb"], eff_cfg)
                if sm_2d is not None:
                    s = jnp.where(sm_2d, s, jnp.zeros((), dtype=s.dtype))
                if is_swiglu and nk == pf_ops.AFM_PF_NORM_LN:
                    from ariax_formers.tpu import _af3_pallas  # noqa: PLC0415

                    st = bw["single_trans"]
                    ln_off_s = st.get("ln_offset") if bool(eff_cfg["norm_has_offset"]) else None
                    s = _af3_pallas.af3_single_transition_bf16(
                        s,
                        st["ln_scale"],
                        st["w_a"].T,
                        st["w_b"].T,
                        st["w_out"].T,
                        ln_offset=ln_off_s,
                        residual_add=True,
                        eps=float(eff_cfg["ln_eps_f32"]),
                    )
                else:
                    s = s + pf_ops._transition_jax(jax, jnp, s, bw["single_trans"], eff_cfg)
                if sm_2d is not None:
                    s = jnp.where(sm_2d, s, jnp.zeros((), dtype=s.dtype))
        if not any_hit:
            _bump_af3_stat("declined")
            return None
        s_out = s.astype(s_in.dtype) if (has_single and s is not None and s_in is not None) else None
        return s_out, z.astype(z_in.dtype)

    if cname == "DiffusionTransformer":
        a_in, s_cond = args[0], args[1]
        if (
            a_in is None
            or s_cond is None
            or getattr(a_in, "ndim", 0) != 3
            or getattr(s_cond, "ndim", 0) not in (2, 3)
            or getattr(a_in, "dtype", None) != jnp.bfloat16
        ):
            _bump_af3_stat("declined")
            return None
        if s_cond.ndim == 3 and int(s_cond.shape[0]) not in (1, int(a_in.shape[0])):
            _bump_af3_stat("declined")
            return None
        if (
            nk != pf_ops.AFM_PF_NORM_LN
            or not bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_ADALN)
            or bool(op_flags & pf_ops.AFM_PF_OP_BOLTZGEN_DOUBLE_GATE)
            or bool(op_flags & pf_ops.AFM_PF_OP_DIFF_WINDOWED_COND)
        ):
            _bump_af3_stat("declined")
            return None
        if not blocks:
            _bump_af3_stat("declined")
            return None
        precomp = bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS)
        per_blk_bias = bool(op_flags & pf_ops.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS)
        for blk in blocks:
            apb_b = blk.get("single_apb")
            tr_b = blk.get("single_trans")
            if (
                not isinstance(apb_b, Mapping)
                or not isinstance(tr_b, Mapping)
                or "adaln_s_ln_scale" not in apb_b
                or "og_w" not in apb_b
                or "adaln_s_ln_scale" not in tr_b
                or "og_w" not in tr_b
                or (not precomp and ("ln_z_scale" not in apb_b or "z_proj_w" not in apb_b))
            ):
                _bump_af3_stat("declined")
                return None
        z_in_diff = kwargs.get("z_in") if "z_in" in kwargs else kwargs.get("z")
        bias_in_diff = kwargs.get("pair_bias_in")
        if bias_in_diff is None:
            bias_in_diff = kwargs.get("pair_bias") if "pair_bias" in kwargs else kwargs.get("bias")
        diff_sm, diff_pm, _, _ = _extract_af3_masks(cname, inst, args, kwargs)
        if precomp:
            if bias_in_diff is None:
                _bump_af3_stat("declined")
                return None
            if per_blk_bias and (
                getattr(bias_in_diff, "ndim", 0) != 4
                or int(bias_in_diff.shape[0]) != len(blocks)
            ):
                _bump_af3_stat("declined")
                return None
        elif z_in_diff is None:
            _bump_af3_stat("declined")
            return None
        from ariax_formers.tpu import _af3_pallas  # noqa: PLC0415

        if len(blocks) == 1:
            return _af3_pallas.af3_diffusion_block_tpu(
                a_in,
                s_cond,
                blocks[0],
                eff_cfg,
                z_in=z_in_diff,
                pair_bias_in=(
                    bias_in_diff[0]
                    if (precomp and per_blk_bias and bias_in_diff is not None)
                    else bias_in_diff
                ),
                seq_mask=diff_sm,
                pair_mask=diff_pm,
            )
        if _af3_blocks_scan_compatible(jax, blocks):
            stacked = _af3_pallas.stack_af3_block_weights(blocks)
            return _af3_pallas.af3_diffusion_transformer_scan_tpu(
                a_in,
                s_cond,
                stacked,
                eff_cfg,
                z_in=z_in_diff,
                pair_bias_in=bias_in_diff,
                seq_mask=diff_sm,
                pair_mask=diff_pm,
                is_inference=eff_is_inference,
            )
        # Heterogeneous multi-block stack: execute every block sequentially (never drop 1..N-1).
        a_cur = a_in.astype(jnp.float32)
        for idx, blk in enumerate(blocks):
            blk_bias = (
                bias_in_diff[idx]
                if (precomp and per_blk_bias and bias_in_diff is not None)
                else bias_in_diff
            )
            a_cur = _af3_pallas.af3_diffusion_block_tpu(
                a_cur,
                s_cond,
                blk,
                eff_cfg,
                z_in=z_in_diff,
                pair_bias_in=blk_bias,
                seq_mask=diff_sm,
                pair_mask=diff_pm,
            )
        return a_cur.astype(a_in.dtype)

    # MsaModule
    m_in, z_in = args[0], args[1]
    if (
        getattr(m_in, "ndim", 0) != 3
        or getattr(z_in, "ndim", 0) != 3
        or int(z_in.shape[0]) != int(z_in.shape[1])
        or getattr(z_in, "dtype", None) != jnp.bfloat16
    ):
        _bump_af3_stat("declined")
        return None
    n_msa = int(m_in.shape[0])
    l_dim, c_z = int(z_in.shape[0]), int(z_in.shape[2])
    _, hw_mxu, hw_chip = _pallas_tpu._get_tpu_hw()
    is_v6e = _tpu_tuning.is_v6e_or_newer(chip_version=hw_chip, mxu_column_size=hw_mxu)

    will_opm = n_msa <= _tpu_tuning.TPU_V6E_AF3_OPM_MAX_S and nk == pf_ops.AFM_PF_NORM_LN
    will_tm = (not skip_tm) and nk == pf_ops.AFM_PF_NORM_LN and c_z >= _tpu_tuning.TPU_V6E_AF3_TRIMUL_MIN_C and (l_dim >= _tpu_tuning.TPU_V6E_AF3_TRIMUL_MIN_N or not is_v6e)
    will_ta = (not skip_ta) and nk == pf_ops.AFM_PF_NORM_LN and l_dim >= _tpu_tuning.TPU_V6E_AF3_TRIATTN_MIN_N
    will_sw = is_swiglu and nk == pf_ops.AFM_PF_NORM_LN and l_dim >= _tpu_tuning.TPU_V6E_AF3_PAIR_SWIGLU_MIN_N
    if not (will_opm or will_tm or will_ta or will_sw):
        _bump_af3_stat("declined")
        return None

    skip_last_m = bool(op_flags & pf_ops.AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE)
    opm_after_pwa = bool(op_flags & pf_ops.AFM_PF_OP_MSA_OPM_AFTER_PWA)
    seq_mask_in, pair_mask_in, msa_mask, seq_weights = _extract_af3_masks(cname, inst, args, kwargs)
    mask_flags = op_flags & ~pf_ops.AFM_PF_OP_MASK_ALL_VALID if (
        seq_mask_in is not None or pair_mask_in is not None
    ) else op_flags
    eff_sm, eff_pm, eff_2d = pf_ops._resolve_pair_masks_ref(
        jnp, mask_flags, l_dim, seq_mask_in, pair_mask_in
    )
    if seq_mask_in is None and pair_mask_in is None:
        mask_all_valid: bool | None = True
    else:
        mask_all_valid = _static_mask_is_all_valid(jax, jnp, eff_2d)
    mm_eff = None if msa_mask is None else jnp.asarray(msa_mask, dtype=jnp.uint8)
    sw_eff = None if seq_weights is None else jnp.asarray(seq_weights, dtype=jnp.float32)

    m = m_in.astype(jnp.float32)
    z = z_in
    n_blk = len(blocks)
    if _af3_blocks_scan_compatible(jax, blocks):
        from ariax_formers.tpu import _af3_pallas  # noqa: PLC0415

        scan_cfg = dict(eff_cfg)
        scan_cfg["op_flags"] = mask_flags
        stacked = _af3_pallas.stack_af3_block_weights(blocks)
        m_out, z_out = _af3_pallas.af3_msa_module_scan_tpu(
            m_in,
            z_in,
            stacked,
            scan_cfg,
            seq_mask=seq_mask_in,
            msa_mask=msa_mask,
            pair_mask=pair_mask_in,
            seq_weights=seq_weights,
            opm_after_pwa=opm_after_pwa,
            skip_last_m=skip_last_m,
            is_inference=eff_is_inference,
            chip_version=hw_chip,
            mask_all_valid=mask_all_valid,
        )
        _record_af3_scan_stats(
            jax, jnp, pf_ops, _pallas_tpu, _pallas_trimul_mosaic,
            n_blk=n_blk, z_in=z_in, eff_2d=eff_2d, eff_cfg=scan_cfg,
            l_dim=l_dim, c_z=c_z,
            will_opm=will_opm, will_tm=will_tm, will_ta=will_ta, will_sw=will_sw,
            mask_all_valid=mask_all_valid,
        )
        return m_out, z_out
    has_m_mask = (mm_eff is not None) or (eff_sm is not None)
    if has_m_mask:
        m_valid = jnp.ones((n_msa, l_dim), dtype=jnp.bool_)
        if mm_eff is not None:
            m_valid = m_valid & (mm_eff > 0)
        if eff_sm is not None:
            m_valid = m_valid & jax.lax.broadcast_in_dim(eff_sm > 0, m_valid.shape, (1,))
        m_valid_3d: Any | None = jax.lax.broadcast_in_dim(m_valid, m.shape, (0, 1))
        m = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
    else:
        m_valid_3d = None
    has_z_mask = (eff_sm is not None) or (eff_pm is not None)
    eff_2d_3d = (
        jax.lax.broadcast_in_dim(eff_2d > 0, z.shape, (0, 1)) if has_z_mask else None
    )
    if eff_2d_3d is not None:
        z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))

    any_hit = False
    for idx, bw in enumerate(blocks):
        update_m = not (skip_last_m and idx == n_blk - 1)
        if opm_after_pwa:
            if update_m:
                if m_valid_3d is not None:
                    m = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
                if eff_2d_3d is not None:
                    z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
                m = m + pf_ops._msa_pwa_jax(
                    jax, jnp, m, z, eff_sm, bw["msa_pwa"], eff_cfg, pair_mask=eff_pm, msa_mask=mm_eff
                )
                if m_valid_3d is not None:
                    m = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
                m_tr = pf_ops._transition_jax(jax, jnp, m, bw["msa_trans"], eff_cfg)
                m = m + (jnp.where(m_valid_3d, m_tr, 0.0) if m_valid_3d is not None else m_tr)
            if m_valid_3d is not None:
                m = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
            z, ho = _af3_dispatch_opm(
                jnp, pf_ops, _pallas_tpu_ops, m, z, mm_eff, sw_eff, eff_sm, bw["msa_opm"], eff_cfg, n_msa=n_msa
            )
            if ho:
                _bump_af3_stat("opm")
                any_hit = True
            elif will_opm:
                _bump_af3_stat("declined")
        else:
            if m_valid_3d is not None:
                m = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
            z, ho = _af3_dispatch_opm(
                jnp, pf_ops, _pallas_tpu_ops, m, z, mm_eff, sw_eff, eff_sm, bw["msa_opm"], eff_cfg, n_msa=n_msa
            )
            if ho:
                _bump_af3_stat("opm")
                any_hit = True
            elif will_opm:
                _bump_af3_stat("declined")
            if update_m:
                if eff_2d_3d is not None:
                    z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
                m = m + pf_ops._msa_pwa_jax(
                    jax, jnp, m, z, eff_sm, bw["msa_pwa"], eff_cfg, pair_mask=eff_pm, msa_mask=mm_eff
                )
                if m_valid_3d is not None:
                    m = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
                m_tr = pf_ops._transition_jax(jax, jnp, m, bw["msa_trans"], eff_cfg)
                m = m + (jnp.where(m_valid_3d, m_tr, 0.0) if m_valid_3d is not None else m_tr)
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
        if not skip_tm:
            z, h1 = _af3_dispatch_trimul_block(
                jnp, jax, pf_ops, _pallas_trimul_mosaic, z, eff_2d, bw["tm_out"], eff_cfg,
                outgoing=True, c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
            )
            if h1:
                _bump_af3_stat("trimul")
                any_hit = True
            elif will_tm:
                _bump_af3_stat("declined")
            z, h2 = _af3_dispatch_trimul_block(
                jnp, jax, pf_ops, _pallas_trimul_mosaic, z, eff_2d, bw["tm_in"], eff_cfg,
                outgoing=False, c_z=c_z, l_dim=l_dim, is_v6e=is_v6e,
            )
            if h2:
                _bump_af3_stat("trimul")
                any_hit = True
            elif will_tm:
                _bump_af3_stat("declined")
        if not skip_ta:
            if eff_2d_3d is not None:
                z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
            z, h3 = _af3_dispatch_triattn_block(
                jnp, jax, pf_ops, _pallas_tpu, z, eff_2d, bw["ta_start"], eff_cfg,
                ending=False, c_z=c_z, l_dim=l_dim, mask_all_valid=mask_all_valid,
            )
            if h3:
                _bump_af3_stat("triattn")
                any_hit = True
            elif will_ta:
                _bump_af3_stat("declined")
            z, h4 = _af3_dispatch_triattn_block(
                jnp, jax, pf_ops, _pallas_tpu, z, eff_2d, bw["ta_end"], eff_cfg,
                ending=True, c_z=c_z, l_dim=l_dim, mask_all_valid=mask_all_valid,
            )
            if h4:
                _bump_af3_stat("triattn")
                any_hit = True
            elif will_ta:
                _bump_af3_stat("declined")
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
        z, h5 = _af3_dispatch_pair_transition(
            jnp, jax, pf_ops, _pallas_transition_tpu, z, bw["pair_trans"], eff_cfg, l_dim=l_dim,
        )
        if h5:
            _bump_af3_stat("pair_transition_swiglu")
            any_hit = True
        elif will_sw:
            _bump_af3_stat("declined")
        if eff_2d_3d is not None:
            z = jnp.where(eff_2d_3d, z, jnp.zeros((), dtype=z.dtype))
        if m_valid_3d is not None:
            m = jnp.where(m_valid_3d, m, jnp.zeros((), dtype=m.dtype))
    if not any_hit:
        _bump_af3_stat("declined")
        return None
    return m.astype(m_in.dtype), z.astype(z_in.dtype)


class TpuAf2Backend:
    """Google Cloud TPU Pallas Mosaic backend conforming to the ``ariax-formers`` router protocol."""

    name: str = "tpu"
    backend_name: str = "tpu"
    supports_coarse_trunk: bool = False
    supports_fine_ops: bool = True
    supports_af3_ops: bool = True
    supported_precisions: tuple[str, ...] = _env.SUPPORTED_TPU_PRECISIONS

    def is_available(self, *, env: Mapping[str, str] | None = None) -> bool:
        """Lazily check whether a live TPU JAX backend is available without crashing."""
        if _env.is_disabled(env=env):
            return False
        selected = _env.get_afm_backend(env=env)
        if selected and selected not in ("auto", "tpu"):
            return False
        try:
            import jax  # noqa: PLC0415

            if str(jax.default_backend()).strip().lower() != "tpu":
                return False
            jax_ok, _ = _check_tpu_jax_supported(env=env, jax_mod=jax, check_pltpu=True)
            return jax_ok
        except Exception:
            return False

    def is_device_supported(self, *, env: Mapping[str, str] | None = None) -> tuple[bool, str]:
        """Return ``(supported, reason)`` checking TPU availability, env flags, and precision."""
        mapping = os.environ if env is None else env
        if _env.is_disabled(env=mapping):
            return False, "disabled_by_env"
        selected = _env.get_afm_backend(env=mapping)
        if selected and selected not in ("auto", "tpu"):
            return False, f"backend_selected_{selected}"
        prec_ok, raw_precision = _env.is_tpu_precision_supported(env=mapping)
        if not prec_ok:
            return False, f"unsupported_precision:{raw_precision}"
        if not _jax_spec_present():
            return False, "jax_not_installed"
        jax_ok, jax_reason = _check_tpu_jax_supported(env=mapping, jax_mod=sys.modules.get("jax"), check_pltpu=False)
        if not jax_ok:
            return False, jax_reason or "unsupported_jax_version"
        try:
            import jax  # noqa: PLC0415

            if str(jax.default_backend()).strip().lower() != "tpu":
                return False, "no_tpu_device"
            live_ok, live_reason = _check_tpu_jax_supported(env=mapping, jax_mod=jax, check_pltpu=True)
            if not live_ok:
                return False, live_reason or "unsupported_jax_version"
        except Exception:
            return False, "no_tpu_device"
        return True, "ok"

    def is_native_enabled(self, *, env: Mapping[str, str] | None = None) -> bool:
        if _env.is_disabled(env=env):
            return False
        selected = _env.get_afm_backend(env=env)
        if selected and selected not in ("auto", "tpu"):
            return False
        prec_ok, _ = _env.is_tpu_precision_supported(env=env)
        return prec_ok

    def is_aux_enabled(self) -> bool:
        return False

    def is_sm_enabled(self) -> bool:
        return False

    def arch_id(self) -> int:
        return 0

    def is_extra_mask_proven_empty(self, extra_msa_mask: Any, *, proven_empty: bool = False) -> bool:
        if proven_empty:
            return True
        shape = getattr(extra_msa_mask, "shape", None)
        if shape is not None and len(shape) >= 1:
            try:
                if any(int(d) == 0 for d in shape):
                    return True
            except (TypeError, ValueError):
                pass
        return False

    def device_summary(self, *, env: Mapping[str, str] | None = None) -> str:
        """Return concise Cloud TPU SKU label (e.g. ``v6e``, ``v5p``, ``v5e``)."""
        mapping = os.environ if env is None else env
        if sys.modules.get("jax") is not None:
            try:
                import jax  # noqa: PLC0415

                if str(jax.default_backend()).strip().lower() == "tpu":
                    devs = jax.devices()
                    if devs:
                        kind = str(getattr(devs[0], "device_kind", "") or "").strip()
                        sku = _normalize_sku(kind)
                        if sku:
                            return sku
                        if kind:
                            return kind[4:].strip() if kind.upper().startswith("TPU ") else kind
            except Exception:
                pass
        accel_type = _tpu.tpu_accelerator_name(env=mapping)
        sku = _normalize_sku(accel_type)
        if sku:
            return sku
        if accel_type:
            raw = str(accel_type).strip()
            return raw[4:].strip() if raw.upper().startswith("TPU ") else raw
        return "Cloud TPU"

    def describe_hardware(self, *, env: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Return structured Cloud TPU hardware and policy diagnostics for ``ariax-formers doctor``."""
        mapping = os.environ if env is None else env
        disabled = _env.is_disabled(env=mapping)
        jax_installed = False if disabled else _jax_spec_present()
        prec_ok, raw_precision = _env.is_tpu_precision_supported(env=mapping)
        accel_type = _tpu.tpu_accelerator_name(env=mapping)
        sku = _normalize_sku(accel_type)
        core_count = _core_count_from_env(sku, mapping) if _tpu.tpu_present(env=mapping) else 0
        megacore = _is_megacore_sku(sku, accel_type) if _tpu.tpu_present(env=mapping) else False

        device_kind: str | None = None
        chip_version: str | None = None
        hbm_gib: float | None = _DEFAULT_HBM_BY_SKU_GIB.get(sku or "", None)
        effective_hbm_gib: float | None = hbm_gib
        vmem_mib: float | None = _DEFAULT_VMEM_BY_SKU_MIB.get(sku or "", None)
        mxu_column_size: int | None = _DEFAULT_MXU_BY_SKU.get(sku or "", None)
        jax_version: str | None = None
        jaxlib_version: str | None = None
        libtpu_version: str | None = None

        available = False
        reason = "ok"
        if disabled:
            reason = "disabled_by_env"
        elif not jax_installed:
            reason = "jax_not_installed"
        else:
            selected = _env.get_afm_backend(env=mapping)
            if selected and selected not in ("auto", "tpu"):
                reason = f"backend_selected_{selected}"
            else:
                try:
                    import jax  # noqa: PLC0415

                    if str(jax.default_backend()).strip().lower() == "tpu":
                        jax_version = getattr(jax, "__version__", None)
                        live_ok, live_reason = _check_tpu_jax_supported(
                            env=mapping, jax_mod=jax, check_pltpu=True
                        )
                        try:
                            devs = jax.devices()
                            if devs:
                                device_kind = getattr(devs[0], "device_kind", None)
                        except Exception:
                            device_kind = None
                        if not live_ok:
                            available = False
                            reason = live_reason or "unsupported_jax_version"
                            fb_vmem, fb_cores, fb_mxu, fb_chip = _tpu.resolve_tpu_hw_fallback(
                                device_kind=device_kind, env=mapping
                            )
                            chip_version = fb_chip if fb_chip != "tpu" else None
                            sku = _normalize_sku(chip_version) or _normalize_sku(device_kind) or sku
                            vmem_mib = round(float(fb_vmem) / (1024.0 ** 2), 1)
                            mxu_column_size = fb_mxu
                            megacore = bool(fb_cores >= 2 or _is_megacore_sku(sku, accel_type))
                            core_count = max(1, len(jax.devices()) * (2 if megacore else 1))
                        else:
                            from ariax_formers.tpu import _accel_tpu  # noqa: PLC0415

                            available = True
                            dev_info = _accel_tpu.tpu_device_info()
                            device_kind = dev_info.get("device_kind") or device_kind
                            chip_version = dev_info.get("chip_version")
                            sku = _normalize_sku(chip_version) or _normalize_sku(device_kind) or sku
                            hbm_gib = dev_info.get("hbm_gib") or _DEFAULT_HBM_BY_SKU_GIB.get(sku or "", None)
                            eff = _accel_tpu.effective_tpu_hbm_gib()
                            effective_hbm_gib = round(eff, 2) if eff > 0.0 else hbm_gib
                            vmem_mib = dev_info.get("vmem_mib") or _DEFAULT_VMEM_BY_SKU_MIB.get(sku or "", None)
                            mxu_column_size = dev_info.get("mxu_column_size") or _DEFAULT_MXU_BY_SKU.get(sku or "", None)
                            jax_version = dev_info.get("jax_version") or jax_version
                            jaxlib_version = dev_info.get("jaxlib_version")
                            libtpu_version = dev_info.get("libtpu_version")
                            core_count = max(1, len(jax.devices()) * (2 if _is_megacore_sku(sku, accel_type) else 1))
                            megacore = bool(_accel_tpu.is_tpu_v5p() or _is_megacore_sku(sku, accel_type))
                    else:
                        reason = "no_tpu_device"
                except Exception as exc:
                    reason = f"tpu_probe_failed:{type(exc).__name__}"

        if reason == "ok" and not prec_ok:
            reason = f"unsupported_precision:{raw_precision}"
        eligible = bool(available and prec_ok)
        device = str(device_kind or chip_version or accel_type or "non_tpu")
        if eligible:
            parts = [device]
            if sku:
                parts.append(sku)
            if libtpu_version:
                parts.append(f"libtpu {libtpu_version}")
            details = ", ".join(parts)
        else:
            details = reason
        missing_extras: list[str] = []
        if not jax_installed and not disabled:
            missing_extras.append("jax[tpu]")
        if not available and not disabled:
            missing_extras.append("ariax-formers[tpu]")
        capabilities: dict[str, Any] = {
            "supports_coarse_trunk": self.supports_coarse_trunk,
            "supports_fine_ops": self.supports_fine_ops,
            "supports_af3_ops": self.supports_af3_ops,
            "megacore": megacore,
            "sku": sku,
            "mxu_column_size": mxu_column_size,
            "vmem_mib": vmem_mib,
            # Wave T7 kernel/policy flags (synced model-level TPU modules @ ae5146e / T7-CAL2).
            "template_pair_stack_c64_mosaic": True,
            "trimul_resident_b7_alg": True,
            "trimul_resident_b7_alg_e2003_guard": True,
            "pair_transition_relu_mask": True,
            "joint_extra_msa_remat": True,
            "mr_bias_remat_toggle": True,
            "ln_proj_bias_pending_delta_norm": True,
            "v6e_fused_v2_min_n_128": False,
            "v6e_fused_v2_min_n_192": True,
            "af3_zero_transpose_triattn_end": _env.tpu_env_enabled(
                "AFM_TPU_AF3_ZERO_TRANSPOSE_END", default="1", env=mapping
            ),
            "af3_pairformer_scan": True,
            "af3_msa_module_scan": True,
            "af3_diffusion_transformer_scan": True,
            # T7-1 monomer StructureModule lives in upstream af/alphafold/model/folding.py
            # (outside the 14 synced standalone TPU kernel modules; is_sm_enabled() stays False).
            "fast_monomer_sm_fp32": False,
            "fast_monomer_sm_fp32_status": "upstream_folding_py_not_synced",
        }

        return {
            "backend": self.backend_name,
            "available": available,
            "eligible": eligible,
            "device": device,
            "details": details,
            "missing_extras": missing_extras,
            "capabilities": capabilities,
            "supported_precisions": list(self.supported_precisions),
            "disabled": disabled,
            "jax_installed": jax_installed,
            "sku": sku,
            "device_kind": device_kind,
            "chip_version": chip_version,
            "accelerator_type": accel_type,
            "core_count": core_count,
            "megacore": megacore,
            "hbm_gib": hbm_gib,
            "effective_hbm_gib": effective_hbm_gib,
            "vmem_mib": vmem_mib,
            "mxu_column_size": mxu_column_size,
            "hbm_policy": _build_hbm_policy(sku, effective_hbm_gib, env=mapping),
            "vmem_policy": _build_vmem_policy(sku, mapping),
            "precision": raw_precision,
            "precision_supported": prec_ok,
            "jax_version": jax_version,
            "jaxlib_version": jaxlib_version,
            "libtpu_version": libtpu_version,
            "install_hint": (
                None
                if available
                else (
                    TPU_LEGACY_JAX_INSTALL_HINT
                    if str(reason).startswith("unsupported_jax_version")
                    else TPU_INSTALL_HINT
                )
            ),
            "reason": reason,
        }

    def get_sublayer_ops(self) -> dict[str, Callable[..., Any]]:
        """Return canonical Haiku-compatible TPU sublayer adapters for ``_af2_common``.

        Every op except ``"remat"`` obeys ``op_fn(inst, orig_fn, *args, **kwargs) -> Any | None``.
        Zero eager ``jax`` import occurs when calling this method.
        """
        return {
            "triangle_multiplication": _tpu_sublayer_trimul,
            "triangle_attention": _tpu_sublayer_triattn,
            "transition": _tpu_sublayer_transition,
            "outer_product_mean": _tpu_sublayer_opm,
            "invariant_point_attention": _tpu_sublayer_ipa,
            "remat": _make_remat_op(),
        }

    def get_kernel_ops(self) -> dict[str, _LazyTpuOp]:
        """Return low-level lazy Pallas Mosaic kernel handles for direct/planner callers."""
        return {
            "trimul": _make_trimul_op(),
            "triattn": _make_triattn_op(),
            "transition": _make_transition_op(),
            "opm": _make_opm_op(),
            "pair_boundary": _make_pair_boundary_op(),
            "ipa": _make_ipa_op(),
            "remat": _make_remat_op(),
        }

    def get_af3_ops(self) -> dict[str, Callable[..., Any]]:
        """Return gated forward-only / frozen-weight design AF3-JAX TPU Mosaic adapters.

        Controlled via ``AFM_TPU_AF3_OPS`` (default ``"1"``). Zero eager ``jax``
        import occurs when calling this method. Unsupported shapes or
        ``is_training=True`` calls fail open cleanly to XLA.
        """
        if not _af3_ops_enabled():
            return {}
        ops = {cls_name: _tpu_af3_dispatch for cls_name in _AF3_SUPPORTED_CLASSES}
        ops["dispatch"] = _tpu_af3_dispatch
        return ops

    def get_af3_sublayer_ops(self) -> dict[str, Callable[..., Any]]:
        """Return AF3 sublayer TPU kernel entrypoints without eager JAX imports.

        Exposes ``triattn_start``, ``triattn_end`` (zero-transpose Pallas Mosaic),
        ``trimul_out``, ``trimul_in``, ``pair_transition``, ``single_transition``,
        ``msa_opm``, ``pairformer_scan`` (full 48-block ``lax.scan`` + remat),
        ``msa_module_scan`` (full 4-block AF3/Boltz-2 ``MSAModule`` ``lax.scan``),
        and ``diffusion_transformer_scan`` (full 24-block ``DiffusionTransformer``
        ``lax.scan``). Controlled via ``AFM_TPU_AF3_OPS`` (default ``"1"``).
        """
        if not _af3_ops_enabled():
            return {}
        from ariax_formers.tpu import _af3_pallas  # noqa: PLC0415

        return _af3_pallas.make_af3_sublayer_ops()

    def get_af3_dispatch_stats(self) -> dict[str, int]:
        """Return snapshot of per-op TPU AF3 Mosaic dispatch hit counters."""
        return get_af3_dispatch_stats()

    def reset_af3_dispatch_stats(self) -> None:
        """Reset all per-op TPU AF3 Mosaic dispatch hit counters."""
        reset_af3_dispatch_stats()

    def select_remat_policy(
        self,
        seq_len: int | None,
        *,
        effective_hbm_gib: float | None = None,
        stack_kind: str = "evoformer",
        global_config: Any = None,
        w3_tiers_enabled: bool | None = None,
    ) -> str:
        """Resolve TPU S123/W3 rematerialization tier without requiring live TPU hardware."""
        from ariax_formers.tpu import _tpu_remat  # noqa: PLC0415

        return _tpu_remat.resolve_tpu_remat_policy(
            global_config,
            seq_len=seq_len,
            stack_kind=stack_kind,
            w3_tiers_enabled=w3_tiers_enabled,
            effective_hbm_gib=effective_hbm_gib,
        )

    def resolve_policy(self, **kwargs: Any) -> Any:
        """Lazily resolve the immutable ``TpuRuntimePolicy``."""
        from ariax_formers.tpu import _accel_tpu  # noqa: PLC0415

        return _accel_tpu.resolve_tpu_runtime_policy(**kwargs)

    def runtime_summary(self, **kwargs: Any) -> dict[str, Any]:
        """Lazily return structured TPU kernel/dispatch metadata."""
        from ariax_formers.tpu import _accel_tpu  # noqa: PLC0415

        return _accel_tpu.tpu_runtime_summary(**kwargs)


_DEFAULT_BACKEND: TpuAf2Backend | None = None


def get_tpu_af2_backend() -> TpuAf2Backend:
    """Return the singleton :class:`TpuAf2Backend` instance."""
    global _DEFAULT_BACKEND
    if _DEFAULT_BACKEND is None:
        _DEFAULT_BACKEND = TpuAf2Backend()
    return _DEFAULT_BACKEND
