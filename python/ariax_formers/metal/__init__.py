# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Apple Silicon Metal backend package for ``ariax-formers``.

Importing ``ariax_formers.metal`` NEVER imports ``jax``, ``metaljax``,
``torch``, ``numpy``, or ``ml_dtypes``, and NEVER initializes a Metal device.
Submodules and kernel ops load strictly inside functions or via lazy attribute
access.
"""
from __future__ import annotations

import importlib
from typing import Any

from ariax_formers.core._lazy_ns import LazyOpsNamespace
from . import _apple
from . import _metal_dispatch_policy
from . import _metal_memory_policy
from .backend import MetalAf2Backend, get_metal_af2_backend

_LAZY_SUBMODULES = frozenset(
    {
        "_accel_metal",
        "_metal_ipa",
        "_metal_post_op",
        "_metal_template_stack",
        "_metal_trunk",
        "_mps_dispatch",
        "mps_build",
    }
)

_METAL_OPS_MODULES: dict[str, str] = {
    "apple": "ariax_formers.metal._apple",
    "dispatch_policy": "ariax_formers.metal._metal_dispatch_policy",
    "memory": "ariax_formers.metal._metal_memory_policy",
}

_METAL_OPS_ATTRS: dict[str, tuple[str, str]] = {
    # Apple runtime & pre-JAX controls
    "configure_before_jax": ("ariax_formers.metal._apple", "configure_before_jax"),
    "is_metal_backend": ("ariax_formers.metal._apple", "is_metal_backend"),
    "is_metal_device_active": ("ariax_formers.metal._apple", "is_metal_device_active"),
    "maybe_clear_metal_cache": ("ariax_formers.metal._apple", "maybe_clear_metal_cache"),
    "memory_budget_bytes": ("ariax_formers.metal._apple", "memory_budget_bytes"),
    "metal_requested": ("ariax_formers.metal._apple", "metal_requested"),
    "system_memory_ceiling_bytes": ("ariax_formers.metal._apple", "system_memory_ceiling_bytes"),
    "verify_metal_backend": ("ariax_formers.metal._apple", "verify_metal_backend"),
    # Unified memory governor
    "AUTO_MLX_CBUF_ENV": ("ariax_formers.metal._metal_memory_policy", "AUTO_MLX_CBUF_ENV"),
    "AUTO_MLX_CBUF_KEYS_ENV": ("ariax_formers.metal._metal_memory_policy", "AUTO_MLX_CBUF_KEYS_ENV"),
    "DEFAULT_CBUF_PROFILE": ("ariax_formers.metal._metal_memory_policy", "DEFAULT_CBUF_PROFILE"),
    "UnifiedMemorySnapshot": ("ariax_formers.metal._metal_memory_policy", "UnifiedMemorySnapshot"),
    "compute_memory_budget": ("ariax_formers.metal._metal_memory_policy", "compute_memory_budget"),
    "metal_plugin_identity": ("ariax_formers.metal._metal_memory_policy", "metal_plugin_identity"),
    "query_unified_memory": ("ariax_formers.metal._metal_memory_policy", "query_unified_memory"),
    "resolve_cbuf_env": ("ariax_formers.metal._metal_memory_policy", "resolve_cbuf_env"),
    "strip_auto_mlx_cbuf_env": ("ariax_formers.metal._metal_memory_policy", "strip_auto_mlx_cbuf_env"),
    # Dispatch policy
    "ENV_DESIGN_SLOT_COMPACT": ("ariax_formers.metal._metal_dispatch_policy", "ENV_DESIGN_SLOT_COMPACT"),
    "ENV_NATIVE_BATCHED_FFI": ("ariax_formers.metal._metal_dispatch_policy", "ENV_NATIVE_BATCHED_FFI"),
    "ENV_TRUNK_TIER": ("ariax_formers.metal._metal_dispatch_policy", "ENV_TRUNK_TIER"),
    "caps_has_evo_trunk_grad": ("ariax_formers.metal._metal_dispatch_policy", "caps_has_evo_trunk_grad"),
    "caps_has_governor_trunk": ("ariax_formers.metal._metal_dispatch_policy", "caps_has_governor_trunk"),
    "record_kernel_dispatch": ("ariax_formers.metal._metal_dispatch_policy", "record_kernel_dispatch"),
    "record_kernel_fallback": ("ariax_formers.metal._metal_dispatch_policy", "record_kernel_fallback"),
    "select_pair_transition_policy": ("ariax_formers.metal._metal_dispatch_policy", "select_pair_transition_policy"),
    # Capabilities, persistent cache & sublayer kernels
    "CAP_M7_LOWERCACHE": ("ariax_formers.metal._accel_metal", "CAP_M7_LOWERCACHE"),
    "CAP_M8_POOL_RNG": ("ariax_formers.metal._accel_metal", "CAP_M8_POOL_RNG"),
    "dropout_bcast_mode": ("ariax_formers.metal._accel_metal", "dropout_bcast_mode"),
    "enable_metal_jax_persistent_cache": ("ariax_formers.metal._accel_metal", "enable_metal_jax_persistent_cache"),
    "enable_metal_threefry": ("ariax_formers.metal._accel_metal", "enable_metal_threefry"),
    "evo_post_op_enabled": ("ariax_formers.metal._accel_metal", "evo_post_op_enabled"),
    "metal_attention_forward": ("ariax_formers.metal._accel_metal", "metal_attention_forward"),
    "metal_fused_drop_res_add": ("ariax_formers.metal._accel_metal", "metal_fused_drop_res_add"),
    "metal_fused_res_ln": ("ariax_formers.metal._accel_metal", "metal_fused_res_ln"),
    "metal_layernorm_forward": ("ariax_formers.metal._accel_metal", "metal_layernorm_forward"),
    "metal_plugin_capabilities": ("ariax_formers.metal._accel_metal", "metal_plugin_capabilities"),
    "metal_plugin_capabilities_v2": ("ariax_formers.metal._accel_metal", "metal_plugin_capabilities_v2"),
    "metal_runtime_summary": ("ariax_formers.metal._accel_metal", "metal_runtime_summary"),
    "metal_transition_forward": ("ariax_formers.metal._accel_metal", "metal_transition_forward"),
    "metal_tri_mul_forward": ("ariax_formers.metal._accel_metal", "metal_tri_mul_forward"),
    "metal_unchunked_max_len": ("ariax_formers.metal._accel_metal", "metal_unchunked_max_len"),
    "raw_rng_key_u32": ("ariax_formers.metal._accel_metal", "raw_rng_key_u32"),
    # Trunk ops & slab packers
    "DEFAULT_EVO_PREFIX": ("ariax_formers.metal._metal_trunk", "DEFAULT_EVO_PREFIX"),
    "DEFAULT_EXTRA_MSA_PREFIX": ("ariax_formers.metal._metal_trunk", "DEFAULT_EXTRA_MSA_PREFIX"),
    "collect_evoformer_param_leaves": ("ariax_formers.metal._metal_trunk", "collect_evoformer_param_leaves"),
    "flatten_evoformer_params": ("ariax_formers.metal._metal_trunk", "_flatten_evoformer_params"),
    "infer_stack_num_blocks": ("ariax_formers.metal._metal_trunk", "infer_stack_num_blocks"),
    "is_extra_mask_proven_empty": ("ariax_formers.metal._metal_trunk", "is_extra_mask_proven_empty"),
    "metal_evo_trunk_grad": ("ariax_formers.metal._metal_trunk", "metal_evo_trunk_grad"),
    "metal_evo_trunk_t0": ("ariax_formers.metal._metal_trunk", "metal_evo_trunk_t0"),
    "metal_evo_trunk_t0_fwd": ("ariax_formers.metal._metal_trunk", "metal_evo_trunk_t0_fwd"),
    "native_trunk_grad_available": ("ariax_formers.metal._metal_trunk", "native_trunk_grad_available"),
    "native_trunk_t0_available": ("ariax_formers.metal._metal_trunk", "native_trunk_t0_available"),
    "pack_evoformer_rng_keys": ("ariax_formers.metal._metal_trunk", "pack_evoformer_rng_keys"),
    "pack_evoformer_weights": ("ariax_formers.metal._metal_trunk", "pack_evoformer_weights"),
    "pack_extra_msa_weights": ("ariax_formers.metal._metal_trunk", "pack_extra_msa_weights"),
    "trunk_grad_enabled": ("ariax_formers.metal._metal_trunk", "trunk_grad_enabled"),
    "trunk_t0_enabled": ("ariax_formers.metal._metal_trunk", "trunk_t0_enabled"),
    "validate_empty_extra_msa_mask": ("ariax_formers.metal._metal_trunk", "validate_empty_extra_msa_mask"),
    # Flash-IPA
    "compute_pair_ln_stats": ("ariax_formers.metal._metal_ipa", "compute_pair_ln_stats"),
    "flash_ipa_enabled": ("ariax_formers.metal._metal_ipa", "flash_ipa_enabled"),
    "flash_ipa_fused_ln_enabled": ("ariax_formers.metal._metal_ipa", "flash_ipa_fused_ln_enabled"),
    "ipa_pair_ln_bias_enabled": ("ariax_formers.metal._metal_ipa", "ipa_pair_ln_bias_enabled"),
    "make_flash_ipa_fused_ln_op": ("ariax_formers.metal._metal_ipa", "make_flash_ipa_fused_ln_op"),
    "make_flash_ipa_op": ("ariax_formers.metal._metal_ipa", "make_flash_ipa_op"),
    "make_flash_ipa_pair_ln_bias_op": ("ariax_formers.metal._metal_ipa", "make_flash_ipa_pair_ln_bias_op"),
    "metal_flash_ipa": ("ariax_formers.metal._metal_ipa", "metal_flash_ipa"),
    "metal_flash_ipa_fused_ln": ("ariax_formers.metal._metal_ipa", "metal_flash_ipa_fused_ln"),
    "metal_flash_ipa_pair_ln_bias": ("ariax_formers.metal._metal_ipa", "metal_flash_ipa_pair_ln_bias"),
    "remat_pair_ln_linear": ("ariax_formers.metal._metal_ipa", "remat_pair_ln_linear"),
    # Post-op & sublayer seams
    "drop_res_add_ln_enabled": ("ariax_formers.metal._metal_post_op", "drop_res_add_ln_enabled"),
    "make_drop_seam": ("ariax_formers.metal._metal_post_op", "make_drop_seam"),
    "make_res_seam": ("ariax_formers.metal._metal_post_op", "make_res_seam"),
    "materialize_pair_seam": ("ariax_formers.metal._metal_post_op", "materialize_pair_seam"),
    "metal_pair_transition_seam": ("ariax_formers.metal._metal_post_op", "metal_pair_transition_seam"),
    "metal_tri_mul_seam": ("ariax_formers.metal._metal_post_op", "metal_tri_mul_seam"),
    "pair_trans_addres_enabled": ("ariax_formers.metal._metal_post_op", "pair_trans_addres_enabled"),
    # Template stack
    "DEFAULT_TMPL_PREFIX": ("ariax_formers.metal._metal_template_stack", "DEFAULT_TMPL_PREFIX"),
    "RNG_SPLIT_COUNT": ("ariax_formers.metal._metal_template_stack", "RNG_SPLIT_COUNT"),
    "can_use_native_template_stack": ("ariax_formers.metal._metal_template_stack", "can_use_native_template_stack"),
    "flatten_template_params": ("ariax_formers.metal._metal_template_stack", "_flatten_template_params"),
    "metal_template_pair_stack": ("ariax_formers.metal._metal_template_stack", "metal_template_pair_stack"),
    "pack_template_rng_keys": ("ariax_formers.metal._metal_template_stack", "pack_template_rng_keys"),
    "pack_template_stack_weights": ("ariax_formers.metal._metal_template_stack", "pack_template_stack_weights"),
    "pack_template_stack_weights_from_haiku": ("ariax_formers.metal._metal_template_stack", "pack_template_stack_weights_from_haiku"),
    "template_stack_enabled": ("ariax_formers.metal._metal_template_stack", "template_stack_enabled"),
    # Native Apple Silicon PyTorch MPS backend (zero eager torch import)
    "check_memory_fit": ("ariax_formers.metal._mps_dispatch", "check_memory_fit"),
    "is_mps_native_available": ("ariax_formers.metal._mps_dispatch", "is_mps_native_available"),
    "mps_enabled": ("ariax_formers.metal._mps_dispatch", "mps_enabled"),
    "mps_experimental_enabled": ("ariax_formers.metal._mps_dispatch", "mps_experimental_enabled"),
}

metal_ops = LazyOpsNamespace(
    "ariax_formers.metal.metal_ops",
    attrs=_METAL_OPS_ATTRS,
    modules=_METAL_OPS_MODULES,
)

__all__ = [
    "MetalAf2Backend",
    "_apple",
    "_metal_dispatch_policy",
    "_metal_memory_policy",
    "get_metal_af2_backend",
    "metal_ops",
    *sorted(_METAL_OPS_ATTRS),
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", package=__name__)
    spec = _METAL_OPS_ATTRS.get(name)
    if spec is not None:
        mod_name, sym_name = spec
        mod = importlib.import_module(mod_name)
        value = getattr(mod, sym_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
