// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Internal C++20 planner, precision-firewall validator, and portable host
// reference quantize/dequantize/GEMM helpers for opt-in W8A16 (INT8 group-128
// and FP8 E4M3FN group-32).
// ZERO XLA, JAX, PyTorch, pybind11, or CUDA headers permitted.
#pragma once

#include <cstdint>

#include "../abi/afm_w8_v1.h"

namespace ariax_formers::w8 {

// Portable FP32 <-> BF16 (round-to-nearest-even) & OCP E4M3FN / UE8M0 helpers.
uint16_t f32_to_bf16_rn(float x) noexcept;
float bf16_to_f32(uint16_t b) noexcept;
uint8_t f32_to_e4m3fn_rn(float x) noexcept;
float e4m3fn_to_f32(uint8_t c) noexcept;
uint8_t amax_to_ue8m0(float amax, float* out_inv_scale) noexcept;
float ue8m0_to_f32(uint8_t e) noexcept;

// Core C++ engine entrypoints invoked by afm_w8_api.cpp.
int32_t w8_query_v1(AfmW8PlanV1* plan) noexcept;
int32_t w8_pack_v1(const AfmW8PlanV1* plan, void* stream) noexcept;
int32_t w8_fwd_v1(const AfmW8PlanV1* plan, void* stream) noexcept;

// Host reference quantization/dequantization & GEMM (used by CPU tests and validation).
// Strictly enforces non-finite scale rejection, zero-group -> 1.0 scale,
// round-to-nearest-even, ±127 clamp (INT8), max=448 saturation (E4M3FN),
// and precision firewall flags.
int32_t w8_quantize_host(
    const AfmW8PlanV1* plan,
    const float* src_w,
    const float* src_bias_opt,
    uint8_t* dst_slab,
    uint64_t dst_slab_bytes) noexcept;

int32_t w8_fwd_host_ref(
    const AfmW8PlanV1* plan,
    const float* x_in,
    const uint8_t* src_slab,
    uint64_t src_slab_bytes,
    float* out_f32) noexcept;

}  // namespace ariax_formers::w8
