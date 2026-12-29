// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Thin C-ABI v1 export wrapper for libariax_formers_core_*.so (afm_pf_grad_*).
// ZERO XLA, JAX, PyTorch, pybind11, or CUDA headers permitted in this TU.

#include "../abi/afm_pf_grad_v1.h"
#include "../engine/pf_grad_v1.hpp"

#include <type_traits>

static_assert(std::is_standard_layout_v<AfmBufV1>);
static_assert(std::is_standard_layout_v<AfmPfGradSpecV1>);
static_assert(std::is_standard_layout_v<AfmPfGradSizesV1>);
static_assert(std::is_standard_layout_v<AfmPfLoraAdapterDescV1>);
static_assert(std::is_standard_layout_v<AfmPfGradCallV1>);
static_assert(std::is_standard_layout_v<AfmPfGradRouteStatsV1>);

static_assert(sizeof(AfmBufV1) == 16u, "AfmBufV1 must be 16 bytes");
static_assert(alignof(AfmBufV1) == 8u, "AfmBufV1 must be 8-byte aligned");
static_assert(sizeof(AfmPfGradSpecV1) == 56u, "AfmPfGradSpecV1 must be 56 bytes");
static_assert(alignof(AfmPfGradSpecV1) == 8u, "AfmPfGradSpecV1 must be 8-byte aligned");
static_assert(sizeof(AfmPfGradSizesV1) == 96u, "AfmPfGradSizesV1 must be 96 bytes");
static_assert(alignof(AfmPfGradSizesV1) == 8u, "AfmPfGradSizesV1 must be 8-byte aligned");
static_assert(sizeof(AfmPfLoraAdapterDescV1) == 80u, "AfmPfLoraAdapterDescV1 must be 80 bytes");
static_assert(alignof(AfmPfLoraAdapterDescV1) == 8u, "AfmPfLoraAdapterDescV1 must be 8-byte aligned");
static_assert(sizeof(AfmPfGradCallV1) == 208u, "AfmPfGradCallV1 must be 208 bytes");
static_assert(alignof(AfmPfGradCallV1) == 8u, "AfmPfGradCallV1 must be 8-byte aligned");
static_assert(sizeof(AfmPfGradRouteStatsV1) == 64u, "AfmPfGradRouteStatsV1 must be 64 bytes");
static_assert(alignof(AfmPfGradRouteStatsV1) == 8u, "AfmPfGradRouteStatsV1 must be 8-byte aligned");

extern "C" {

AFM_PF_EXPORT uint32_t afm_pf_grad_version_v1(void) {
  return ariax_formers::pf::pf_grad_version_v1();
}

AFM_PF_EXPORT int32_t afm_pf_grad_query_v1(
    const AfmPfGradSpecV1* spec,
    const AfmPfConfig* cfg,
    AfmPfGradSizesV1* out_sizes) {
  return ariax_formers::pf::pf_grad_query_v1(spec, cfg, out_sizes);
}

AFM_PF_EXPORT int32_t afm_pf_grad_save_v1(const AfmPfGradCallV1* call, void* stream) {
  return ariax_formers::pf::pf_grad_save_v1(call, stream);
}

AFM_PF_EXPORT int32_t afm_pf_grad_bwd_v1(const AfmPfGradCallV1* call, void* stream) {
  return ariax_formers::pf::pf_grad_bwd_v1(call, stream);
}

AFM_PF_EXPORT int32_t afm_pf_grad_route_stats_v1(
    AfmPfGradRouteStatsV1* out_stats, uint32_t reset) {
  return ariax_formers::pf::pf_grad_route_stats_v1(out_stats, reset);
}

}  // extern "C"
