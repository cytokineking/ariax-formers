// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
#pragma once

#include <cuda_runtime.h>

namespace tc2::sm90a_trimul {

// Each group of four adjacent lanes owns one row. Sum neighbors first
// to preserve the FP32 reduction order across all TriMul variants.
__device__ __forceinline__ float quad_sum(float value) {
  constexpr unsigned kFullWarp = 0xffffffffu;
  const float pair = value + __shfl_xor_sync(kFullWarp, value, 1);
  return pair + __shfl_xor_sync(kFullWarp, pair, 2);
}

__device__ __forceinline__ float sigmoid_f32(float value) {
  const float half_input = 0.5f * value;
  float activation;
  asm("tanh.approx.f32 %0, %1;" : "=f"(activation) : "f"(half_input));
  return fmaf(0.5f, activation, 0.5f);
}

}  // namespace tc2::sm90a_trimul
