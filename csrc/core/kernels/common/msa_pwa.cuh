// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Standalone AF3 Alg. 9 OuterProductMean (explicit bias-after-mean W(P/n)+b
// vs (WP+b)/n, optional seq_weights_f32, 2D-tiled Factorization-B for N_msa<=5120)
// and AF3 Alg. 10 MSAPairWeightedAveraging (single row-softmax per block +
// strided-batched cublasGemmStridedBatchedEx over H_m heads).
#pragma once

#include <algorithm>
#include <cstdint>

#include "pair_swiglu.cuh"

namespace ariax_formers::pf {

inline constexpr uint32_t kOpmFactBCuBlasMinL = 256u;

struct PfOpmFactBPlan {
  uint32_t i_c = 0;
  uint32_t j_c = 0;
  uint8_t direct_beta1 = 0;  // 1 when j_c == L and caller allows beta=1.0 directly into z_out.
  uint8_t _pad[7] = {};
  uint64_t p_raw_bytes = 0;    // [i_c*C_opm, j_c*C_opm] BF16 (256B-aligned)
  uint64_t p_bf16_bytes = 0;   // [i_c*j_c, C_opm*C_opm] BF16 (256B-aligned)
  uint64_t delta_z_bytes = 0;  // [i_c*j_c, C_z] BF16 (0 iff direct_beta1 == 1, else 256B-aligned)
  uint64_t total_bytes = 0;
};

inline bool opm_plan_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0ULL && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}

inline bool opm_plan_align256_u64(uint64_t n, uint64_t* out) noexcept {
  constexpr uint64_t kAlign = static_cast<uint64_t>(AFM_PF_ALIGN);
  if (n > UINT64_MAX - (kAlign - 1ULL)) return false;
  *out = (n + (kAlign - 1ULL)) & ~(kAlign - 1ULL);
  return true;
}

inline bool opm_plan_try_factb_tile(
    uint32_t i_c, uint32_t j_c, uint32_t C_opm, uint32_t C_z,
    uint64_t pool_bytes, bool direct_beta1, PfOpmFactBPlan* out) noexcept {
  uint64_t pairs = 0, cc = 0, p_raw = 0, dz_raw = 0;
  uint64_t p_raw_a = 0, p_bf_a = 0, dz_a = 0, tot = 0;
  if (!opm_plan_mul_u64(i_c, j_c, &pairs) ||
      !opm_plan_mul_u64(C_opm, C_opm, &cc) ||
      !opm_plan_mul_u64(pairs, cc * 2ULL, &p_raw) ||
      !opm_plan_align256_u64(p_raw, &p_raw_a)) {
    return false;
  }
  p_bf_a = p_raw_a;
  if (!direct_beta1) {
    if (!opm_plan_mul_u64(pairs, static_cast<uint64_t>(C_z) * 2ULL, &dz_raw) ||
        !opm_plan_align256_u64(dz_raw, &dz_a)) {
      return false;
    }
  }
  if (p_raw_a > UINT64_MAX - p_bf_a) return false;
  tot = p_raw_a + p_bf_a;
  if (dz_a > UINT64_MAX - tot) return false;
  tot += dz_a;
  if (tot > pool_bytes) return false;
  out->i_c = i_c;
  out->j_c = j_c;
  out->direct_beta1 = direct_beta1 ? 1u : 0u;
  out->p_raw_bytes = p_raw_a;
  out->p_bf16_bytes = p_bf_a;
  out->delta_z_bytes = dz_a;
  out->total_bytes = tot;
  return true;
}

// Pure-host chunk planner for Factorization-B BF16 cuBLAS OPM inside caller pool_bytes.
// Prefers full-row j_c == L (zero delta_z, beta=1.0) when L <= 512 and allow_direct_beta1,
// else (64, 256) so R_proj (16 MiB) + P_raw (32 MiB) + P_bf16 (32 MiB) + delta_z (4 MiB)
// stay L2-resident while maximizing W_out reuse (16,384 pairs/GEMM = 1024x TI=4x4!).
inline bool pf_opm_plan_factb_bf16_chunk(
    uint32_t L, uint32_t C_opm, uint32_t C_z,
    uint64_t pool_bytes, bool allow_direct_beta1,
    PfOpmFactBPlan* out) noexcept {
  if (!out || L == 0u || C_opm == 0u || C_z == 0u) return false;
  if (allow_direct_beta1 && L <= 512u) {
    const uint32_t full_i[] = {64u, 32u, 16u, 8u};
    for (uint32_t ic_req : full_i) {
      const uint32_t ic = std::min<uint32_t>(L, ic_req);
      if (opm_plan_try_factb_tile(ic, L, C_opm, C_z, pool_bytes, true, out)) {
        return true;
      }
    }
  }
  struct Tile {
    uint32_t ic;
    uint32_t jc;
  };
  constexpr Tile kTiles[] = {
      {64u, 256u}, {32u, 256u}, {32u, 128u}, {16u, 128u},
      {16u, 64u},  {8u, 64u},   {4u, 64u},   {1u, 64u},
      {1u, 16u},   {1u, 1u},
  };
  for (const Tile& t : kTiles) {
    const uint32_t ic = std::min<uint32_t>(L, t.ic);
    const uint32_t jc = std::min<uint32_t>(L, t.jc);
    const bool direct_b1 = allow_direct_beta1 && (jc == L);
    if (opm_plan_try_factb_tile(ic, jc, C_opm, C_z, pool_bytes, direct_b1, out)) {
      return true;
    }
  }
  return false;
}

struct PfOpmParams {
  uint32_t L = 0;
  uint32_t N_msa = 0;
  uint32_t C_m = 0;
  uint32_t C_z = 0;
  uint32_t C_opm = 32;
  uint8_t bias_after_mean = 1;  // 1 = AF3 Alg. 9 W(P/n)+b; 0 = (WP+b)/n.
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1;
  uint8_t has_offset = 0;
  uint8_t preserve_invalid = 0;  // 1 = preserve z_in residual on masked-out pairs.
  float eps_norm = 1e-5f;
  float eps_denom = 1e-3f;
  const float* ln_s = nullptr;
  const float* ln_b = nullptr;
  const void* w_lr = nullptr;    // [2*C_opm, C_m] BF16 (left then right).
  const float* b_l = nullptr;    // [C_opm] FP32 (nullable).
  const float* b_r = nullptr;    // [C_opm] FP32 (nullable).
  const void* w_out = nullptr;   // [C_z, C_opm*C_opm] BF16.
  const float* b_out = nullptr;  // [C_z] FP32 (nullable).
};

struct PfMsaPwaParams {
  uint32_t L = 0;
  uint32_t N_msa = 0;
  uint32_t C_m = 0;
  uint32_t C_z = 0;
  uint32_t H_m = 0;
  uint32_t D_m = 0;
  uint8_t norm_m_kind = AFM_PF_NORM_LN;
  uint8_t norm_m_scale = 1;
  uint8_t norm_m_offset = 0;
  uint8_t norm_z_kind = AFM_PF_NORM_LN;
  uint8_t norm_z_scale = 1;
  uint8_t norm_z_offset = 0;
  uint8_t _pad[2] = {};
  float eps_m = 1e-5f;
  float eps_z = 1e-5f;
  float mask_bias = -1e9f;
  const float* ln_m_s = nullptr;
  const float* ln_m_b = nullptr;
  const float* ln_z_s = nullptr;
  const float* ln_z_b = nullptr;
  const void* z_proj_w = nullptr;  // [H_m, C_z] BF16.
  const void* w_vg = nullptr;      // [2*H_m*D_m, C_m] BF16 (V then G).
  const void* w_o = nullptr;       // [C_m, H_m*D_m] BF16.
  const float* b_o = nullptr;      // [C_m] FP32 (nullable).
};

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

int32_t pf_opm_fwd_launch(
    const PfOpmParams& p,
    const void* m_in,
    const void* z_in,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    const uint8_t* pair_mask_2d,
    const float* seq_weights_f32,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

int32_t pf_msa_pwa_fwd_launch(
    const PfMsaPwaParams& p,
    const void* m_in,
    const void* z_in,
    void* m_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace ariax_formers::pf
