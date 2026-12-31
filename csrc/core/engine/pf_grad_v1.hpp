// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Internal engine declarations for the additive frozen-weight all-atom backward
// ABI (afm_pf_grad_v1). Zero XLA, JAX, PyTorch, or pybind11 headers permitted.
#pragma once

#include <cstdint>

#include "../abi/afm_pf_grad_v1.h"

namespace ariax_formers::pf {

uint32_t pf_grad_version_v1() noexcept;
int32_t pf_grad_query_v1(
    const AfmPfGradSpecV1* spec,
    const AfmPfConfig* cfg,
    AfmPfGradSizesV1* out_sizes) noexcept;
int32_t pf_grad_save_v1(const AfmPfGradCallV1* call, void* stream) noexcept;
int32_t pf_grad_bwd_v1(const AfmPfGradCallV1* call, void* stream) noexcept;
int32_t pf_grad_route_stats_v1(AfmPfGradRouteStatsV1* out_stats, uint32_t reset) noexcept;

}  // namespace ariax_formers::pf
