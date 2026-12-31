// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Thin C-ABI v1 export wrapper for opt-in W8A16 engine entrypoints
// (afm_core_w8_query_v1, afm_core_w8_pack_v1, afm_core_w8_fwd_v1).
// ZERO XLA, JAX, PyTorch, pybind11, or CUDA headers permitted in this TU.

#include "../abi/afm_w8_v1.h"
#include "../engine/w8_v1.hpp"

#include <type_traits>

static_assert(std::is_standard_layout_v<AfmW8RowV1>);
static_assert(std::is_standard_layout_v<AfmW8PlanV1>);

extern "C" {

AFM_W8_EXPORT int32_t afm_core_w8_query_v1(AfmW8PlanV1* plan) {
  return ariax_formers::w8::w8_query_v1(plan);
}

AFM_W8_EXPORT int32_t afm_core_w8_pack_v1(const AfmW8PlanV1* plan, void* stream) {
  return ariax_formers::w8::w8_pack_v1(plan, stream);
}

AFM_W8_EXPORT int32_t afm_core_w8_fwd_v1(const AfmW8PlanV1* plan, void* stream) {
  return ariax_formers::w8::w8_fwd_v1(plan, stream);
}

}  // extern "C"
