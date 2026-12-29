// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Internal parameterized Flash-IPA (F+B) engine API and single-source-of-truth
// 256B-aligned O(N) workspace layout planner.
// ZERO XLA, JAX, PyTorch, pybind11, or CUDA headers permitted.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#include "../abi/afm_ipa_api.h"

namespace ariax_formers::ipa {

constexpr uint32_t kIpaRowTile = 4u;   // 4 warps = 4 query (or key) rows per CTA.
constexpr uint32_t kIpaKeyTile = 32u;  // 1 warp = 32 keys (or queries) per SMEM tile.
constexpr uint32_t kIpaDzKeyTile = 16u;

struct IpaResolvedScales {
  float scalar = 0.0f;
  float point = 0.0f;
  float pair = 0.0f;
};

struct IpaWorkspaceLayout {
  // Forward workspace offsets (256B aligned; [B, H, N, ...] FP32 global points).
  uint64_t q_pts_g_off = 0;   // [B, H, N, N_qp * 3] FP32
  uint64_t k_pts_g_off = 0;   // [B, H, N, N_qp * 3] FP32
  uint64_t v_pts_g_off = 0;   // [B, H, N, N_vp * 3] FP32
  uint64_t fwd_ws_bytes = 0;

  // Backward workspace offsets (256B aligned; strictly O(N) HBM).
  uint64_t bwd_q_pts_g_off = 0;  // [B, H, N, N_qp * 3] FP32
  uint64_t bwd_k_pts_g_off = 0;  // [B, H, N, N_qp * 3] FP32
  uint64_t bwd_v_pts_g_off = 0;  // [B, H, N, N_vp * 3] FP32
  uint64_t bwd_g_g_off = 0;      // [B, H, N, N_vp * 3] FP32 (R_i @ g_l)
  uint64_t bwd_o_g_off = 0;      // [B, H, N, N_vp * 3] FP32 (sum_j P_ij v_g[j])
  uint64_t bwd_d_i_off = 0;      // [B, H, N] FP32 (softmax backward shift D_i)
  uint64_t bwd_d_q_g_off = 0;    // [B, H, N, N_qp * 3] FP32
  uint64_t bwd_d_k_g_off = 0;    // [B, H, N, N_qp * 3] FP32
  uint64_t bwd_d_v_g_off = 0;    // [B, H, N, N_vp * 3] FP32
  uint64_t bwd_d_hw_part_off = 0;  // [B, H, ceil(N / kIpaRowTile)] FP32
  uint64_t bwd_ws_bytes = 0;
  uint32_t grid_i = 0;           // ceil(N / kIpaRowTile)
};

inline bool ipa_checked_add(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out || b > std::numeric_limits<uint64_t>::max() - a) return false;
  *out = a + b;
  return true;
}

inline bool ipa_checked_mul(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out) return false;
  if (a == 0ULL || b == 0ULL) {
    *out = 0ULL;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) return false;
  *out = a * b;
  return true;
}

inline bool ipa_checked_align_up(uint64_t val, uint64_t align, uint64_t* out) noexcept {
  if (!out || align == 0ULL || (align & (align - 1ULL)) != 0ULL) return false;
  const uint64_t rem = val & (align - 1ULL);
  if (rem == 0ULL) {
    *out = val;
    return true;
  }
  return ipa_checked_add(val, align - rem, out);
}

inline IpaResolvedScales ipa_resolve_scales(const AfmIpaConfigV1& cfg) noexcept {
  IpaResolvedScales out{};
  if (cfg.logit_scale_scalar != 0.0f || cfg.logit_scale_point != 0.0f ||
      cfg.logit_scale_pair != 0.0f) {
    out.scalar = cfg.logit_scale_scalar;
    out.point = cfg.logit_scale_point;
    out.pair = ((cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u) ? cfg.logit_scale_pair : 0.0f;
    return out;
  }
  const bool has_bias = (cfg.flags & AFM_IPA_FLAG_HAS_PAIR_BIAS) != 0u;
  const bool no_w_l = (cfg.flags & AFM_IPA_FLAG_NO_PAIR_TERM_SCALE) != 0u;
  const float w_l = no_w_l
                        ? 1.0f
                        : (has_bias ? 0.57735026918962576451f : 0.70710678118654752440f);
  out.scalar = w_l / std::sqrt(static_cast<float>(cfg.C_h));
  out.point = (cfg.N_qp > 0u)
                  ? (w_l * std::sqrt(2.0f / (9.0f * static_cast<float>(cfg.N_qp))))
                  : 0.0f;
  out.pair = has_bias ? w_l : 0.0f;
  return out;
}

int32_t ipa_validate_config(const AfmIpaConfigV1& cfg) noexcept;
int32_t ipa_compute_workspace_layout(
    const AfmIpaConfigV1& cfg,
    IpaWorkspaceLayout* out_layout) noexcept;

int32_t ipa_fwd_dispatch(const AfmIpaFwdArgsV1* args, void* stream) noexcept;
int32_t ipa_bwd_dispatch(const AfmIpaBwdArgsV1* args, void* stream) noexcept;

#if (defined(AFM_IPA_HAS_CUDA) && (AFM_IPA_HAS_CUDA != 0)) || \
    (!defined(AFM_IPA_HAS_CUDA) && defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0))
int32_t ipa_fwd_cuda(
    const AfmIpaFwdArgsV1* args,
    const IpaWorkspaceLayout& layout,
    const IpaResolvedScales& scales,
    void* stream) noexcept;

int32_t ipa_bwd_cuda(
    const AfmIpaBwdArgsV1* args,
    const IpaWorkspaceLayout& layout,
    const IpaResolvedScales& scales,
    void* stream) noexcept;
#endif

}  // namespace ariax_formers::ipa
