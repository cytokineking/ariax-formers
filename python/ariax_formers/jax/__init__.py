# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""JAX XLA FFI bindings and Option-1 dual-DSO runtime bridge for ``ariax-formers``."""
from __future__ import annotations

from typing import Any

_BUILD_EXPORTS = (
    "build_core_lib",
    "build_jax_ffi_lib",
    "build_planner_library",
    "build_trunk_extension",
    "build_trunk_lib",
    "build_trunk_libs",
    "core_cuda_link_command",
    "core_source_digest",
    "jax_ffi_link_command",
    "jax_ffi_source_digest",
    "load_trunk_library",
    "load_trunk_libs",
    "plan_trunk_tape",
    "verify_tape_plan",
)

_TRUNK_OPS_EXPORTS = (
    "ensure_trunk_registered",
    "trunk_meta",
    "try_run_native_extra_msa_stack",
    "try_run_native_structure_module",
    "try_run_native_template_stack",
)

_MONOMER_TRUNK_EXPORTS = (
    "monomer_native_trunk_eligible",
    "monomer_native_trunk_enabled",
    "pack_monomer_evoformer_slab",
    "pack_monomer_extra_msa_slab",
    "try_run_native_monomer_evoformer_stack",
    "try_run_native_monomer_extra_msa_stack",
)

_MPNN_OPS_EXPORTS = (
    "AFM_MPNN_API_VERSION",
    "MPNN_FFI_TARGETS",
    "MpnnFlags",
    "SampleMode",
    "build_tied_csr",
    "compute_mpnn_slab_offsets",
    "compute_mpnn_ws_bytes",
    "ensure_mpnn_ffi_registered",
    "is_jax_mpnn_available",
    "mpnn_decode_sample_numpy",
    "mpnn_encode_numpy",
    "mpnn_sample_fwd",
    "mpnn_sample_numpy",
    "pack_mpnn_weights",
    "query_mpnn_sizes",
    "register_mpnn_ffi_capsules",
)

__all__ = [*_BUILD_EXPORTS, *_TRUNK_OPS_EXPORTS, *_MONOMER_TRUNK_EXPORTS, *_MPNN_OPS_EXPORTS]


def __getattr__(name: str) -> Any:
    if name in _BUILD_EXPORTS:
        from ariax_formers.jax import build as _build

        return getattr(_build, name)
    if name in _TRUNK_OPS_EXPORTS:
        from ariax_formers.jax import trunk_ops as _trunk_ops

        return getattr(_trunk_ops, name)
    if name in _MONOMER_TRUNK_EXPORTS:
        from ariax_formers.jax import monomer_trunk as _monomer_trunk

        return getattr(_monomer_trunk, name)
    if name in _MPNN_OPS_EXPORTS:
        from ariax_formers.jax import mpnn_ops as _mpnn_ops

        return getattr(_mpnn_ops, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
