// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Internal C++20 engine header for the generalized Sparse Neighborhood /
// Edge-Attention / Segmented-Reduction engine (`ariax_formers::sparse_edge`).
// ZERO Torch, JAX, pybind11, or CUDA headers permitted.
#pragma once

#include <cstdint>

#include "../abi/afm_sparse_edge_api.h"

#if !defined(AFM_EDGE_HAS_CUDA)
#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#define AFM_EDGE_HAS_CUDA 1
#else
#define AFM_EDGE_HAS_CUDA 0
#endif
#endif

namespace ariax_formers::sparse_edge {

// Wave 16-E ABI-compatible extension flag for broadcast scalar gates
// (`gate` shape [B, N_q, K] or [B, N_q, K, 1] instead of [B, N_q, K, C]).
inline constexpr uint32_t kEdgeFlagGateScalar = (1u << 6);
inline constexpr uint32_t kEdgeReduceValidMaskExt =
    AFM_EDGE_REDUCE_VALID_MASK | kEdgeFlagGateScalar;

inline constexpr uint64_t edge_align_up_256(uint64_t value) noexcept {
  return (value + (AFM_EDGE_ALIGN - 1ULL)) & ~(static_cast<uint64_t>(AFM_EDGE_ALIGN) - 1ULL);
}

int32_t edge_compute_scratch_bytes(
    const AfmEdgeQueryArgsV1& args,
    uint64_t* out_bytes) noexcept;

#if AFM_EDGE_HAS_CUDA
int32_t edge_knn_build_cuda(
    const AfmEdgeKnnArgsV1* args,
    void* stream) noexcept;

int32_t edge_attn_fwd_cuda(
    const AfmEdgeAttnFwdArgsV1* args,
    void* stream) noexcept;

int32_t edge_attn_bwd_cuda(
    const AfmEdgeAttnBwdArgsV1* args,
    uint64_t dk_f32_off,
    uint64_t dv_f32_off,
    void* stream) noexcept;

int32_t edge_reduce_fwd_cuda(
    const AfmEdgeReduceFwdArgsV1* args,
    void* stream) noexcept;

int32_t edge_reduce_bwd_cuda(
    const AfmEdgeReduceBwdArgsV1* args,
    uint64_t dsrc_f32_off,
    void* stream) noexcept;
#endif

}  // namespace ariax_formers::sparse_edge
