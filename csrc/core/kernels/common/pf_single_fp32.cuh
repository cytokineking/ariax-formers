// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Native fused FP32 single-sequence track for afm_pf_pairformer_fwd:
//   - AFM_PF_OP_SINGLE_SEQ_FP32 (bit 38): BF16 pair track (z) + IEEE FP32
//     single-sequence track (s_in/s_out/ping-pong, single_apb & single_trans
//     weights packed as FP32, CUBLAS_COMPUTE_32F_PEDANTIC GEMMs, exact 2-pass
//     FP32 LN/RMSNorm, exact IEEE expf softmax/sigmoid/SiLU).
//   - AFM_PF_OP_SINGLE_TRANS_FP32 (bit 25): BF16 s boundary with FP32
//     single_trans weights, LN/RMSNorm, SwiGLU/ReLU, and residual accumulation.
//   - pf_transpose_mask_lm_to_cll_launch: helper for sm_90a wide_trimul_proj.
//
// Portability & Capture Safety:
//   - Zero wgmma/tcgen05 intrinsics; builds across sm_80/86/89/90a/120a.
//   - Zero cudaMalloc/cudaFree/sync/getenv; 100% CUDA Graph capture safe.
//   - Host-safe when TC2_HAS_CUDA is undefined or 0.
#pragma once

#include <cstdint>

#include "../../abi/afm_pairformer_v2_api.h"

#if (defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) || defined(__CUDACC__)
#include "pair_swiglu.cuh"
#include "single_apb.cuh"
#endif

namespace ariax_formers::pf {

inline constexpr uint64_t pf_fp32_align256_const(uint64_t n) noexcept {
  constexpr uint64_t kMask = static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL;
  return (n + kMask) & ~kMask;
}

inline constexpr bool pf_fp32_checked_mul(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0ULL && b > (UINT64_MAX / a)) return false;
  *out = a * b;
  return true;
}

inline constexpr bool pf_fp32_checked_add(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (b > (UINT64_MAX - a)) return false;
  *out = a + b;
  return true;
}

inline constexpr bool pf_fp32_checked_align256(uint64_t n, uint64_t* out) noexcept {
  constexpr uint64_t kMask = static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL;
  if (n > (UINT64_MAX - kMask)) return false;
  *out = (n + kMask) & ~kMask;
  return true;
}

// Exact 256B-aligned transient scratch required by pf_single_apb_fp32_fwd_launch.
// Includes minimum fallback room for chunked z_proj (1 row of L pairs) when C_z > 512 or H_s > 32.
inline constexpr bool pf_single_apb_fp32_scratch_bytes(
    uint32_t B,
    uint32_t L,
    uint32_t C_s,
    uint32_t C_z,
    uint32_t H_s,
    uint32_t D_s,
    uint64_t* out_bytes) noexcept {
  if (!out_bytes) return false;
  *out_bytes = 0ULL;
  if (B == 0u || L == 0u || C_s == 0u || H_s == 0u || D_s == 0u) return true;
  uint64_t BL = 0ULL, L2 = 0ULL, HD = 0ULL;
  if (!pf_fp32_checked_mul(B, L, &BL) ||
      !pf_fp32_checked_mul(L, L, &L2) ||
      !pf_fp32_checked_mul(H_s, D_s, &HD)) {
    return false;
  }
  uint64_t bias_b = 0ULL, sn_b = 0ULL, qkvg_b = 0ULL, o_b = 0ULL;
  uint64_t tmp = 0ULL;
  if (!pf_fp32_checked_mul(H_s, L2, &tmp) || !pf_fp32_checked_mul(tmp, 4ULL, &tmp) ||
      !pf_fp32_checked_align256(tmp, &bias_b) ||
      !pf_fp32_checked_mul(BL, C_s, &tmp) || !pf_fp32_checked_mul(tmp, 4ULL, &tmp) ||
      !pf_fp32_checked_align256(tmp, &sn_b) ||
      !pf_fp32_checked_mul(BL, 4ULL, &tmp) || !pf_fp32_checked_mul(tmp, HD, &tmp) ||
      !pf_fp32_checked_mul(tmp, 4ULL, &tmp) || !pf_fp32_checked_align256(tmp, &qkvg_b) ||
      !pf_fp32_checked_mul(BL, HD, &tmp) || !pf_fp32_checked_mul(tmp, 4ULL, &tmp) ||
      !pf_fp32_checked_align256(tmp, &o_b)) {
    return false;
  }
  uint64_t fb_zn_b = 0ULL, fb_proj_b = 0ULL, fb_sum = 0ULL;
  if (C_z > 0u) {
    if (!pf_fp32_checked_mul(L, C_z, &tmp) || !pf_fp32_checked_mul(tmp, 4ULL, &tmp) ||
        !pf_fp32_checked_align256(tmp, &fb_zn_b) ||
        !pf_fp32_checked_mul(L, H_s, &tmp) || !pf_fp32_checked_mul(tmp, 4ULL, &tmp) ||
        !pf_fp32_checked_align256(tmp, &fb_proj_b) ||
        !pf_fp32_checked_add(fb_zn_b, fb_proj_b, &fb_sum)) {
      return false;
    }
  }
  uint64_t core_tail = 0ULL;
  if (!pf_fp32_checked_add(sn_b, qkvg_b, &core_tail) ||
      !pf_fp32_checked_add(core_tail, o_b, &core_tail)) {
    return false;
  }
  const uint64_t eff_tail = (core_tail > fb_sum) ? core_tail : fb_sum;
  return pf_fp32_checked_add(bias_b, eff_tail, out_bytes);
}

// Exact 256B-aligned transient scratch required by pf_single_trans_fp32_fwd_launch
// (covers both FP32 s boundary and BF16 cast-in/cast-out s boundary).
inline constexpr bool pf_single_trans_fp32_scratch_bytes(
    uint64_t max_tokens,
    uint32_t C,
    uint32_t H,
    uint8_t is_swiglu,
    uint64_t* out_bytes) noexcept {
  if (!out_bytes) return false;
  *out_bytes = 0ULL;
  if (max_tokens == 0ULL || C == 0u || H == 0u) return true;
  const uint64_t T = (max_tokens < 32768ULL) ? max_tokens : 32768ULL;
  const uint64_t ab_mult = is_swiglu ? 2ULL : 1ULL;
  uint64_t tmp = 0ULL, xn_b = 0ULL, ab_b = 0ULL, two_xn = 0ULL;
  if (!pf_fp32_checked_mul(T, C, &tmp) || !pf_fp32_checked_mul(tmp, 4ULL, &tmp) ||
      !pf_fp32_checked_align256(tmp, &xn_b) ||
      !pf_fp32_checked_mul(T, ab_mult, &tmp) || !pf_fp32_checked_mul(tmp, H, &tmp) ||
      !pf_fp32_checked_mul(tmp, 4ULL, &tmp) || !pf_fp32_checked_align256(tmp, &ab_b) ||
      !pf_fp32_checked_mul(xn_b, 2ULL, &two_xn) ||
      !pf_fp32_checked_add(two_xn, ab_b, out_bytes)) {
    return false;
  }
  return true;
}

#if (defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) || defined(__CUDACC__)

// Fused FP32 AttentionPairBias (non-AdaLN Pairformer):
//   - z_in is BF16 [L, L, C_z]; all single-track weights in p (z_proj_w, w_qkvg, o_w) are FP32.
//   - s_in / s_out are FP32 [B, L, C_s] (alias-safe for s_out == s_in).
//   - Optional extra_single_attn_bias [L, L] (FP32 or BF16) is folded directly in FP32.
int32_t pf_single_apb_fp32_fwd_launch(
    const PfSingleApbParams& p,
    const float* s_in,
    const void* z_in,
    const void* pair_bias_in,         // Optional [H_s, L, L] FP32 when use_precomputed_bias != 0.
    const void* extra_single_bias,    // Optional [L, L] FP32 or BF16 broadcast across H_s heads.
    uint8_t extra_single_bias_is_bf16,
    float* s_out,
    const uint8_t* seq_mask_u8,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Exact FP32 SingleTransition (SwiGLU or ReLU, non-AdaLN):
//   - Weights in p (w_ab, w_out) are FP32; norms/biases (ln_s, ln_b, b_1, b_2) are FP32.
//   - s_is_fp32 == 1: s_in / s_out are FP32 [num_tokens, C] (AFM_PF_OP_SINGLE_SEQ_FP32).
//   - s_is_fp32 == 0: s_in / s_out are BF16 [num_tokens, C] (AFM_PF_OP_SINGLE_TRANS_FP32).
//   - Alias-safe for s_out == s_in.
int32_t pf_single_trans_fp32_fwd_launch(
    const PfTransParams& p,
    const void* s_in,
    void* s_out,
    uint8_t s_is_fp32,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Tiled 32x32 transpose + mask helper for sm_90a wide_trimul_proj output:
//   in_lm [L*L, C_mid] BF16 -> out_cll [C_mid, L, L] BF16.
int32_t pf_transpose_mask_lm_to_cll_launch(
    const void* in_lm,
    void* out_cll,
    uint32_t L,
    uint32_t C_mid,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    cudaStream_t stream) noexcept;

#endif  // TC2_HAS_CUDA || __CUDACC__

}  // namespace ariax_formers::pf
