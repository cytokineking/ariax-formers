// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Fused in-register W8A16 dequantize-and-GEMM CUDA kernels (INT8 group-128 &
// FP8 E4M3FN group-32) targeting mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// across sm_80..120a with ZERO global DRAM dequantization buffer and LOCAL:0 spills.
#pragma once

#include <cstdint>

#include "../../abi/afm_w8_v1.h"

#if (defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) || defined(__CUDACC__)
#include <cuda_runtime.h>

namespace ariax_formers::w8 {

int32_t w8_pack_cuda(
    const AfmW8PlanV1& plan,
    const AfmW8RowV1& row,
    uint8_t* out_slab,
    int dev,
    cudaStream_t stream) noexcept;

int32_t w8_fwd_cuda(
    const AfmW8PlanV1& plan,
    const AfmW8RowV1& row,
    const uint8_t* slab,
    int dev,
    cudaStream_t stream) noexcept;

}  // namespace ariax_formers::w8

#endif  // (TC2_HAS_CUDA != 0) || __CUDACC__
