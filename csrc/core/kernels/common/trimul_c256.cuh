// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Standalone TriMul Out/In (C_z, C_z_mid % 64 == 0 in [64, 512], asymmetric C_mid,
// explicit SWAP_AB, odd-L>=127 zero-padded contraction grid, optional in-place E4M3 t2
// gate under COMP_HBM_STORAGE, fused or separate raw projections, pair_mask_2d_u8),
// exact TriAttn Start/End (C_z % 64 == 0 in [64, 512], H_tri in [4, 16], D_tri in
// {16, 32, 64}, head-major [H, L, align8(L)] 16B cp.async bias, transpose-free ending=1,
// explicit OpenFold3 v0.4.5 non-transposed ending bias), and v2-safe C_z=128 slab packers
// for Wave 14-15 TriMulSm80/Sm90 & TriAttnSm80/Sm90.
#pragma once

#include <cstdint>

#include "../../engine/pairformer_engine.hpp"
#include "pair_swiglu.cuh"

namespace ariax_formers::pf {

struct PfTriMulParams {
  uint32_t L = 0;
  uint32_t C_z = 0;
  uint32_t C_mid = 0;
  uint8_t outgoing = 1;
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1;
  uint8_t has_offset = 0;
  uint8_t has_bias = 0;
  uint8_t comp_hbm_storage = 0;  // 1 = in-place E4M3+UE8M0 output gate t2 (zero extra scratch).
  uint8_t _pad[2] = {};
  float eps = 1e-5f;
  const float* ln_in_s = nullptr;
  const float* ln_in_b = nullptr;
  const float* ln_out_s = nullptr;
  const float* ln_out_b = nullptr;
  const void* w_lp = nullptr;
  const void* w_lg = nullptr;
  const void* w_rp = nullptr;
  const void* w_rg = nullptr;
  const float* b_lp = nullptr;
  const float* b_lg = nullptr;
  const float* b_rp = nullptr;
  const float* b_rg = nullptr;
  const void* w_op = nullptr;
  const void* w_og = nullptr;
  const float* b_op = nullptr;
  const float* b_og = nullptr;
};

struct PfTriAttnParams {
  uint32_t L = 0;
  uint32_t C_z = 0;
  uint32_t H_tri = 0;
  uint32_t D_tri = 0;
  uint8_t ending = 0;
  uint8_t end_bias_no_transpose = 0;  // 1 = OpenFold3 v0.4.5 preview-2 b[h, i, k].
  uint8_t norm_kind = AFM_PF_NORM_LN;
  uint8_t has_scale = 1;
  uint8_t has_offset = 0;
  uint8_t has_bias = 0;
  uint8_t _pad[2] = {};
  float eps = 1e-5f;
  float mask_bias = -1e9f;
  const float* ln_s = nullptr;
  const float* ln_b = nullptr;
  const void* w_q = nullptr;
  const void* w_k = nullptr;
  const void* w_v = nullptr;
  const void* w_g = nullptr;
  const void* w_b = nullptr;
  const void* w_o = nullptr;
  const float* b_g = nullptr;
  const float* b_o = nullptr;
};

// Odd-L >= 127 contraction padding: eliminates Volta align1 fallback in cuBLASLt
// without wasting FLOPs padding even L to multiples of 8.
inline uint32_t pf_trimul_padded_l(uint32_t L) noexcept {
  return ((L & 1u) != 0u && L >= 127u) ? (L + 1u) : L;
}

// 16-byte aligned (8-BF16) row stride for head-major [H, L, bias_ld] TriAttn bias.
inline uint32_t pf_triattn_bias_ld(uint32_t L) noexcept {
  return (L + 7u) & ~7u;
}

// Wide-pair channel contract: multiples of 64 in [64, 512] (e.g., 64, 128, 256, 320, 384, 448, 512).
inline bool pf_is_valid_wide_c(uint32_t C) noexcept {
  return C >= 64u && C <= 512u && (C & 63u) == 0u;
}

// Scratch sizing helpers for wide-pair forward paths (exact 256B-aligned bounds).
// Note: in-place E4M3 t2 output gate requires ZERO extra scratch bytes.
inline uint64_t pf_trimul_fwd_scratch_bytes(uint32_t L, uint32_t C_z, uint32_t C_mid) noexcept {
  if (L == 0u || C_z == 0u || C_mid == 0u) return 0ULL;
  auto a256 = [](uint64_t n) noexcept {
    constexpr uint64_t m = static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL;
    return (n + m) & ~m;
  };
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t np = pf_trimul_padded_l(L);
  const uint64_t np2 = np * np;
  const uint64_t z_b = a256(L2 * C_z * 2ULL);
  const uint64_t m_b = a256(np2 * C_mid * 2ULL);
  const uint64_t row_b = a256(2ULL * static_cast<uint64_t>(L) * C_mid);
  const uint64_t g_b = (z_b > row_b) ? z_b : row_b;
  return z_b + g_b + 3ULL * m_b;
}

inline uint64_t pf_triattn_fwd_scratch_bytes(
    uint32_t L, uint32_t C_z, uint32_t H_tri, uint32_t D_tri) noexcept {
  if (L == 0u || C_z == 0u || H_tri == 0u || D_tri == 0u) return 0ULL;
  auto a256 = [](uint64_t n) noexcept {
    constexpr uint64_t m = static_cast<uint64_t>(AFM_PF_ALIGN) - 1ULL;
    return (n + m) & ~m;
  };
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t HD = static_cast<uint64_t>(H_tri) * D_tri;
  const uint64_t b_ld = pf_triattn_bias_ld(L);
  const uint64_t z_b = a256(L2 * C_z * 2ULL);
  const uint64_t qkvg_b = a256(L2 * 4ULL * HD * 2ULL);
  const uint64_t bias_b = a256(static_cast<uint64_t>(H_tri) * L * b_ld * 2ULL);
  return 2ULL * z_b + qkvg_b + bias_b;
}

#if defined(TC2_HAS_CUDA) || defined(__CUDACC__)

int32_t pf_trimul_pack_launch(
    uint32_t C_z, uint32_t C_mid, uint8_t has_bias, uint8_t swap_ab,
    const AfmPfTriMulRaw& r, uint8_t* blk_base, const PfTriMulOffsets& o,
    cudaStream_t stream) noexcept;

int32_t pf_triattn_pack_launch(
    uint32_t C_z, uint32_t H_tri, uint32_t D_tri, uint8_t has_bias,
    const AfmPfTriAttnRaw& r, uint8_t* blk_base, const PfTriAttnOffsets& o,
    cudaStream_t stream) noexcept;

int32_t pf_pack_v1_pair_c128_launch(
    uint32_t arch_id, uint8_t swap_in_ab,
    const AfmPfTriMulRaw& tm_out, const AfmPfTriMulRaw& tm_in,
    const AfmPfTriAttnRaw& ta_start, const AfmPfTriAttnRaw& ta_end,
    uint8_t* dst_v1_blk, uint64_t dst_bytes, cudaStream_t stream) noexcept;

int32_t pf_trimul_fwd_launch(
    const PfTriMulParams& p,
    const void* z_in,
    void* z_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Same as pf_trimul_fwd_launch, plus saves [C_mid, L, L] BF16 T_cll (np == L) for Tier-1B BWD.
int32_t pf_trimul_fwd_save_tcll_launch(
    const PfTriMulParams& p,
    const void* z_in,
    void* z_out,
    void* save_t_cll_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Split TriMul helpers enabling zero-roundtrip Seam 1 (TM_out K3 -> TM_in K1 on sm_120a).
// pf_trimul_fwd_ctr_only_launch writes [C_mid, np, np] BF16 contraction output to ctr_out_cll
// (and reports padded stride in *out_np).
int32_t pf_trimul_fwd_ctr_only_launch(
    const PfTriMulParams& p,
    const void* z_in,
    void* ctr_out_cll,
    uint32_t* out_np,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// pf_trimul_fwd_from_ab_launch consumes precomputed [C_mid, np, np] BF16 planes (a_cll, b_cll)
// produced by Seam 1, running contraction + norm_out + output gate/proj + residual.
int32_t pf_trimul_fwd_from_ab_launch(
    const PfTriMulParams& p,
    const void* z_in,
    const void* a_cll_in,
    const void* b_cll_in,
    uint32_t np,
    void* z_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

int32_t pf_triattn_fwd_launch(
    const PfTriAttnParams& p,
    const void* z_in,
    void* z_out,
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
