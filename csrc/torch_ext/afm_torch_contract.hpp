/* Copyright (c) 2026 Ariax Bio, LLC. All rights reserved. */
/* SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 */
/*
 * Phase 3A PyTorch Adapter Contract (C-ABI v2.1 bridge header).
 *
 * Strictly thin bridge: delegates 100% of compute, tape planning, weight
 * packing, and kernel dispatch to libariax_formers_core (abi/afm_pairformer_v2_api.h).
 * Contains ZERO XLA, JAX, PyTorch, or CUDA headers.
 */
#ifndef ARIAX_FORMERS_TORCH_CONTRACT_HPP_
#define ARIAX_FORMERS_TORCH_CONTRACT_HPP_

#include "abi/afm_pairformer_v2_api.h"

#ifdef __cplusplus
namespace ariax_formers::torch_ext {

inline constexpr uint32_t kTorchExtContractVersion = AFM_PF_API_VERSION;
inline constexpr uint64_t kSlabAlignmentBytes = AFM_PF_ALIGN;
inline constexpr uint64_t kCublasWsBytes = AFM_PF_CUBLAS_WS_BYTES;

}  /* namespace ariax_formers::torch_ext */
#endif

#endif  /* ARIAX_FORMERS_TORCH_CONTRACT_HPP_ */
