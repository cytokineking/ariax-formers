# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""Pure-Python Google Cloud TPU Pallas Mosaic backend for ``ariax-formers``.

Intentionally performs ZERO eager ``jax``, ``haiku``, ``torch``, ``numpy``, or
TPU device imports at package import time. All JAX/Pallas modules load lazily
inside backend hooks or on explicit attribute access.
"""
from __future__ import annotations

import importlib
from typing import Any

from ariax_formers.core._lazy_ns import LazyOpsNamespace
from ariax_formers.tpu._af2_compat import (
    Af2ModelBindings,
    af2_model_bindings,
    set_af2_model_bindings,
)
from ariax_formers.tpu._hbm_budget import (
    compute_per_lane_tpu_hbm_gib,
    parse_tpu_complex_vmap_b,
)
from ariax_formers.tpu.backend import (
    TpuAf2Backend,
    get_tpu_af2_backend,
)

_TPU_OPS_MODULES: dict[str, str] = {
    "compile": "ariax_formers.tpu._tpu_compile",
    "remat": "ariax_formers.tpu._tpu_remat",
    "tpu": "ariax_formers.tpu._tpu",
    "tuning": "ariax_formers.tpu._tpu_tuning",
}

_TPU_OPS_ATTRS: dict[str, tuple[str, str]] = {
    # Discovery, hardware & HBM helpers
    "compute_per_lane_tpu_hbm_gib": ("ariax_formers.tpu._hbm_budget", "compute_per_lane_tpu_hbm_gib"),
    "discover_tpu_chips": ("ariax_formers.tpu._tpu", "discover_tpu_chips"),
    "get_tpu_hw": ("ariax_formers.tpu._pallas_tpu", "_get_tpu_hw"),
    "is_tpu": ("ariax_formers.tpu._pallas_tpu", "_is_tpu"),
    "is_v6e_or_newer": ("ariax_formers.tpu._tpu_tuning", "is_v6e_or_newer"),
    "parse_tpu_complex_vmap_b": ("ariax_formers.tpu._hbm_budget", "parse_tpu_complex_vmap_b"),
    "platform_selector_tokens": ("ariax_formers.tpu._tpu", "_platform_selector_tokens"),
    "recommended_tpu_attention_route": ("ariax_formers.tpu._tpu_tuning", "recommended_tpu_attention_route"),
    "resolve_tpu_chip_selection": ("ariax_formers.tpu._tpu", "resolve_tpu_chip_selection"),
    "tpu_accelerator_name": ("ariax_formers.tpu._tpu", "tpu_accelerator_name"),
    "tpu_present": ("ariax_formers.tpu._tpu", "tpu_present"),
    "tpu_requested": ("ariax_formers.tpu._tpu", "tpu_requested"),
    "visible_tpu_chips": ("ariax_formers.tpu._tpu", "visible_tpu_chips"),
    # Runtime policy & metadata
    "TpuRuntimePolicy": ("ariax_formers.tpu._accel_tpu", "TpuRuntimePolicy"),
    "active_ln_fast_variance_arg": ("ariax_formers.tpu._accel_tpu", "_active_ln_fast_variance_arg"),
    "active_tpu_runtime_policy": ("ariax_formers.tpu._accel_tpu", "active_tpu_runtime_policy"),
    "apply_pending_pair": ("ariax_formers.tpu._accel_tpu", "_apply_pending_pair"),
    "effective_tpu_hbm_gib": ("ariax_formers.tpu._accel_tpu", "effective_tpu_hbm_gib"),
    "is_tpu_v5p": ("ariax_formers.tpu._accel_tpu", "is_tpu_v5p"),
    "mosaic_policy": ("ariax_formers.tpu._accel_tpu", "_mosaic_policy"),
    "recommended_tpu_unchunked_max_len": ("ariax_formers.tpu._accel_tpu", "recommended_tpu_unchunked_max_len"),
    "resolve_chip_kind": ("ariax_formers.tpu._accel_tpu", "_resolve_chip_kind"),
    "resolve_tpu_runtime_policy": ("ariax_formers.tpu._accel_tpu", "resolve_tpu_runtime_policy"),
    "tpu_info": ("ariax_formers.tpu._accel_tpu", "tpu_info"),
    "tpu_runtime_policy_context": ("ariax_formers.tpu._accel_tpu", "tpu_runtime_policy_context"),
    "tpu_runtime_summary": ("ariax_formers.tpu._accel_tpu", "tpu_runtime_summary"),
    "tpu_tri_attn_impl_env": ("ariax_formers.tpu._accel_tpu", "_tpu_tri_attn_impl_env"),
    # Evoformer / pair-stack / LN / OPM / attention hooks
    "can_use_pallas_opm_epilogue": ("ariax_formers.tpu._accel_tpu", "can_use_pallas_opm_epilogue"),
    "pallas_ln_proj_bias_bf16": ("ariax_formers.tpu._pallas_tpu_ops", "pallas_ln_proj_bias_bf16"),
    "tpu_attention_forward": ("ariax_formers.tpu._accel_tpu", "tpu_attention_forward"),
    "tpu_deferred_pair_updates": ("ariax_formers.tpu._accel_tpu", "tpu_deferred_pair_updates"),
    "tpu_fused_pair_residual": ("ariax_formers.tpu._accel_tpu", "tpu_fused_pair_residual"),
    "tpu_layernorm_forward": ("ariax_formers.tpu._accel_tpu", "tpu_layernorm_forward"),
    "tpu_ln_proj_bias_enabled": ("ariax_formers.tpu._accel_tpu", "tpu_ln_proj_bias_enabled"),
    "tpu_ln_proj_bias_passthrough_enabled": ("ariax_formers.tpu._accel_tpu", "tpu_ln_proj_bias_passthrough_enabled"),
    "tpu_needs_prev_layernorm_barrier": ("ariax_formers.tpu._accel_tpu", "tpu_needs_prev_layernorm_barrier"),
    "tpu_opm_epilogue_forward": ("ariax_formers.tpu._accel_tpu", "tpu_opm_epilogue_forward"),
    "tpu_outer_product_mean_forward": ("ariax_formers.tpu._accel_tpu", "tpu_outer_product_mean_forward"),
    "tpu_pair_boundary": ("ariax_formers.tpu._accel_tpu", "tpu_pair_boundary"),
    "tpu_pair_step": ("ariax_formers.tpu._accel_tpu", "tpu_pair_step"),
    "tpu_resident_trimul_forward": ("ariax_formers.tpu._accel_tpu", "tpu_resident_trimul_forward"),
    "tpu_resident_trimul_inputs": ("ariax_formers.tpu._accel_tpu", "tpu_resident_trimul_inputs"),
    "tpu_transition_forward": ("ariax_formers.tpu._accel_tpu", "tpu_transition_forward"),
    "tpu_tri_attn_available": ("ariax_formers.tpu._accel_tpu", "tpu_tri_attn_available"),
    "tpu_tri_mul_forward": ("ariax_formers.tpu._accel_tpu", "tpu_tri_mul_forward"),
    "tpu_tri_mul_mosaic_forward": ("ariax_formers.tpu._accel_tpu", "tpu_tri_mul_mosaic_forward"),
    "tpu_triangle_attention_bhds": ("ariax_formers.tpu._pallas_tpu", "tpu_triangle_attention_bhds"),
    "tpu_triangle_ln_bias": ("ariax_formers.tpu._accel_tpu", "tpu_triangle_ln_bias"),
    "tpu_triattn_fused_forward": ("ariax_formers.tpu._accel_tpu", "tpu_triattn_fused_forward"),
    # IPA, compile, persistent cache, remat & VMEM fallback controls
    "capture_tri_attn_events": ("ariax_formers.tpu._pallas_tpu", "capture_tri_attn_events"),
    "compute_ipa_attn_qk_point_hqk": ("ariax_formers.tpu._pallas_ipa_tpu", "compute_ipa_attn_qk_point_hqk"),
    "configure_tpu_persistent_cache": ("ariax_formers.tpu._tpu_compile", "configure_tpu_persistent_cache"),
    "is_vmem_compile_error": ("ariax_formers.tpu._pallas_tpu", "is_vmem_compile_error"),
    "run_tpu_layer_stack": ("ariax_formers.tpu._tpu_remat", "run_tpu_layer_stack"),
    "stop_grad_params_enabled": ("ariax_formers.tpu._tpu_compile", "stop_grad_params_enabled"),
    "strided_layer_stack": ("ariax_formers.tpu._tpu_remat", "_strided_layer_stack"),
    "tpu_ipa_mode": ("ariax_formers.tpu._pallas_ipa_tpu", "tpu_ipa_mode"),
    "tpu_remat_fallback_ladder": ("ariax_formers.tpu._tpu_remat", "tpu_remat_fallback_ladder"),
    "tri_attn_fallback_ladder": ("ariax_formers.tpu._pallas_tpu", "tri_attn_fallback_ladder"),
    "tri_attn_mode_override_context": ("ariax_formers.tpu._pallas_tpu", "tri_attn_mode_override_context"),
}

tpu_ops = LazyOpsNamespace(
    "ariax_formers.tpu.tpu_ops",
    attrs=_TPU_OPS_ATTRS,
    modules=_TPU_OPS_MODULES,
)


def __getattr__(name: str) -> Any:
    target = _TPU_OPS_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "Af2ModelBindings",
    "TpuAf2Backend",
    "af2_model_bindings",
    "get_tpu_af2_backend",
    "set_af2_model_bindings",
    "tpu_ops",
    *sorted(_TPU_OPS_ATTRS),
]
