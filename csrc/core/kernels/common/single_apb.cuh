// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Standalone 1D AttentionPairBias supporting:
//   - AF3 / Boltz-2 / Protenix / OF3 Pairformer: C_s=384, H_s=16, D_s=24 (exact 1/sqrt(24))
//   - DiffusionTransformer: C_a=768, H_s=16, D_s=48 (AdaLN + B_samples >= 1 + shared precomputed_bias)
//   - ESMFold v1: C_s=1024, H_s=32, D_s=32
#pragma once

#include <cstdint>

#include "pair_swiglu.cuh"

namespace ariax_formers::pf {

struct PfSingleApbParams {
  uint32_t B = 1;
  uint32_t L = 0;
  uint32_t C_s = 0;
  uint32_t C_z = 0;
  uint32_t H_s = 0;
  uint32_t D_s = 0;
  uint8_t norm_s_kind = AFM_PF_NORM_LN;
  uint8_t norm_s_scale = 1;
  uint8_t norm_s_offset = 0;
  uint8_t norm_z_kind = AFM_PF_NORM_LN;
  uint8_t norm_z_scale = 1;
  uint8_t norm_z_offset = 0;
  uint8_t has_adaln = 0;
  uint8_t has_q_bias = 0;
  uint8_t has_go_bias = 0;
  uint8_t use_precomputed_bias = 0;
  uint8_t _pad[6] = {};
  float eps_s = 1e-5f;
  float eps_z = 1e-5f;
  float mask_bias = -1e9f;
  const float* ln_s_s = nullptr;
  const float* ln_s_b = nullptr;
  const float* ln_z_s = nullptr;
  const float* ln_z_b = nullptr;
  const void* z_proj_w = nullptr;   // [H_s, C_z] BF16.
  const void* w_qkvg = nullptr;     // [4*H_s*D_s, C_s] BF16 (Q, K, V, G).
  const float* q_b = nullptr;       // [H_s*D_s] FP32.
  const float* g_b = nullptr;       // [H_s*D_s] FP32.
  const void* o_w = nullptr;        // [C_s, H_s*D_s] BF16.
  const float* o_b = nullptr;       // [C_s] FP32.
  const float* adaln_s_ln_s = nullptr;
  const void* adaln_g_w = nullptr;
  const float* adaln_g_b = nullptr;
  const void* adaln_b_w = nullptr;
  const void* og_w = nullptr;
  const float* og_b = nullptr;
};

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

int32_t pf_single_apb_fwd_launch(
    const PfSingleApbParams& p,
    const void* s_in,             // [B, L, C_s] BF16
    const void* s_cond,           // [B, L, C_s] BF16 (nullable when !has_adaln)
    const void* z_in,             // [L, L, C_z] BF16 (nullable when use_precomputed_bias)
    const void* pair_bias_in,     // [H_s, L, L] BF16 (nullable when !use_precomputed_bias)
    void* s_out,                  // [B, L, C_s] BF16 (may alias s_in)
    const uint8_t* seq_mask_u8,   // [L] U8 (nullable)
    const uint8_t* pair_mask_2d,  // [L, L] U8 (nullable)
    float* ln_stats_out,          // optional [B*L, 2] FP32
    void* save_bias_out,          // optional [H_s, L, L] BF16
    void* save_qkvg_out,          // optional [B*L, 4*H_s*D_s] BF16
    void* save_o_out,             // optional [B*L, H_s*D_s] BF16
    float* save_lse_out,          // optional [B*H_s*L] FP32
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace ariax_formers::pf
