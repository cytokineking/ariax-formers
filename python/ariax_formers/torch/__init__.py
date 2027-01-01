# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""PyTorch runtime package for ``ariax-formers`` (C-ABI v2.1 thin bridge & custom ops)."""
from __future__ import annotations

from ariax_formers.torch.build import (
    build_torch_ext,
    detect_cuda_arch_id,
    detect_cuda_arch_tag,
    find_core_library,
    load_torch_ext,
    torch_ext_source_digest,
)
from ariax_formers.torch.convert import (
    ArchitectureDescriptor,
    ConvertReport,
    ConvertedModuleDescriptor,
    conversion_stats,
    convert,
    inspect_model,
    unconvert,
)
from ariax_formers.torch.graphs import (
    CapturedGraph,
    DEFAULT_CUBLAS_WS_BYTES,
    allocate_cublas_workspace,
    capture_guard,
    capture_pairformer_graph,
)
from ariax_formers.torch.ops import (
    AFM_PF_API_VERSION,
    EsmcFlag,
    ESM2_OP_FLAGS,
    ModelKind,
    NormKind,
    OpFlag,
    SLAB_ALIGNMENT_BYTES,
    diff_transformer_fwd,
    esm2_forward,
    esmc_bwd,
    get_native_pf_hit_counts,
    msa_module_fwd,
    pack_pairformer_slab,
    pack_ref_slab,
    pair_only_fwd,
    pairformer_bwd,
    pairformer_fwd,
    reset_native_pf_hit_counts,
    unpack_ref_slab,
)
from ariax_formers.torch.ipa_ops import (
    invariant_point_attention,
    ipa_fwd,
    is_native_ipa_available,
)
from ariax_formers.torch.sparse_edge_ops import (
    edge_attention,
    edge_knn_build,
    edge_message_reduce,
    is_native_sparse_edge_available,
)
from ariax_formers.torch.weight_cache import (
    GLOBAL_TORCH_SLAB_CACHE,
    PackedSlabEntry,
    TorchWeightSlabCache,
    is_in_graph_capture,
)

MPS_AUTOGRAD_SUPPORTED: bool = True

__all__ = [
    "AFM_PF_API_VERSION",
    "ArchitectureDescriptor",
    "CapturedGraph",
    "ConvertReport",
    "ConvertedModuleDescriptor",
    "DEFAULT_CUBLAS_WS_BYTES",
    "ESM2_OP_FLAGS",
    "EsmcFlag",
    "GLOBAL_TORCH_SLAB_CACHE",
    "MPS_AUTOGRAD_SUPPORTED",
    "ModelKind",
    "NormKind",
    "OpFlag",
    "PackedSlabEntry",
    "SLAB_ALIGNMENT_BYTES",
    "TorchWeightSlabCache",
    "allocate_cublas_workspace",
    "build_torch_ext",
    "capture_guard",
    "capture_pairformer_graph",
    "conversion_stats",
    "convert",
    "detect_cuda_arch_id",
    "detect_cuda_arch_tag",
    "diff_transformer_fwd",
    "edge_attention",
    "edge_knn_build",
    "edge_message_reduce",
    "esm2_forward",
    "esmc_bwd",
    "find_core_library",
    "get_native_pf_hit_counts",
    "inspect_model",
    "invariant_point_attention",
    "ipa_fwd",
    "is_in_graph_capture",
    "is_native_ipa_available",
    "is_native_sparse_edge_available",
    "load_torch_ext",
    "msa_module_fwd",
    "pack_pairformer_slab",
    "pack_ref_slab",
    "pair_only_fwd",
    "pairformer_bwd",
    "pairformer_fwd",
    "reset_native_pf_hit_counts",
    "torch_ext_source_digest",
    "unconvert",
    "unpack_ref_slab",
]
