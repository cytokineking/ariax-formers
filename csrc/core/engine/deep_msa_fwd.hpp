// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Phase 2A bounded-scratch T0 forward engine for Deep-MSA Evoformer (9 <= S <= 512,
// C_m=256, C_z=128, L <= 2048). Pure C++20 header (zero CUDA/XLA/JAX/PyTorch deps)
// so tc2_tape_planner.cpp and tc2_host_selftest compile cleanly without linking CUDA.
#pragma once

#include <algorithm>
#include <cstdint>

#include "../abi/tc2_arch_ops.h"
#include "../abi/tc2_tape_abi.h"
#include "../abi/tc2_trunk_abi.h"
#include "../abi/tc2_weights_abi.h"
#include "../core/tc2_raii.hpp"

namespace tc2::trunk {

inline constexpr uint32_t kDeepMsaMinS = 9u;
inline constexpr uint32_t kDeepMsaMaxS = 512u;
inline constexpr uint32_t kDeepMsaMaxL = 2048u;
inline constexpr uint32_t kDeepMsaCm = 256u;
inline constexpr uint32_t kDeepMsaCz = 128u;
inline constexpr uint32_t kDeepMsaCo = 32u;
inline constexpr uint32_t kDeepMsaHeads = 8u;
inline constexpr uint32_t kDeepMsaDh = 32u;
inline constexpr uint32_t kDeepMsaHidden = 1024u;
inline constexpr uint32_t kDeepMsaChunkTokens = 32768u;

inline constexpr bool is_deep_msa_t0_shape(uint32_t L, uint32_t N_msa) noexcept {
  return L >= 1u && L <= kDeepMsaMaxL && N_msa >= kDeepMsaMinS && N_msa <= kDeepMsaMaxS;
}

inline constexpr bool is_deep_msa_sm90_family(uint32_t arch_id) noexcept {
  return arch_id == TC2_ARCH_SM90A || arch_id == TC2_ARCH_SM100A;
}

inline bool deep_msa_mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t ab = 0;
  return CheckedOffset::checked_mul(a, b, &ab) && CheckedOffset::checked_mul(ab, c, out);
}

inline bool deep_msa_mul4(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t* out) noexcept {
  uint64_t abc = 0;
  return deep_msa_mul3(a, b, c, &abc) && CheckedOffset::checked_mul(abc, d, out);
}

inline bool deep_msa_align256(uint64_t raw, uint64_t* out) noexcept {
  return CheckedOffset::checked_align_up(raw, TC2_CACHE_ALIGN, out);
}

// Extra pair-adapter scratch beyond core T0 pair_peak_t0_bytes (excludes 2Z, F, 2M already owned).
inline bool compute_deep_msa_pair_extra_bytes(
    uint32_t arch_id, uint32_t L, uint64_t* out_bytes) noexcept {
  if (!out_bytes || L == 0u || L > kDeepMsaMaxL) return false;
  const bool sm90 = is_deep_msa_sm90_family(arch_id);
  uint64_t extra = 0ULL;
  uint64_t t_elems = 0ULL, pair_raw = 0ULL, pair_b = 0ULL;
  if (!CheckedOffset::checked_mul(L, L, &t_elems) ||
      !deep_msa_mul3(t_elems, kDeepMsaCz, 2ULL, &pair_raw) ||
      !deep_msa_align256(pair_raw, &pair_b)) {
    return false;
  }
  if (sm90 && (L < 128u || L > 256u)) {
    if (!CheckedOffset::checked_add(extra, pair_b, &extra)) return false;
  }
  const uint64_t pad_align = (sm90 && L <= 256u) ? 8ULL : 64ULL;
  const uint64_t rem = static_cast<uint64_t>(L) % pad_align;
  const uint64_t lp_round = (rem == 0ULL) ? static_cast<uint64_t>(L) : (static_cast<uint64_t>(L) + (pad_align - rem));
  const uint64_t min_pad = (sm90 && L < 128u) ? 128ULL : 64ULL;
  const uint64_t lp = std::max<uint64_t>(min_pad, lp_round);
  if (lp != static_cast<uint64_t>(L)) {
    uint64_t lp_t = 0ULL, pad_pair_raw = 0ULL, pad_pair_b = 0ULL, pad3 = 0ULL;
    uint64_t pad_k_raw = 0ULL, pad_k = 0ULL, pad_m = 0ULL;
    if (!CheckedOffset::checked_mul(lp, lp, &lp_t) ||
        !deep_msa_mul3(lp_t, kDeepMsaCz, 2ULL, &pad_pair_raw) ||
        !deep_msa_align256(pad_pair_raw, &pad_pair_b) ||
        !CheckedOffset::checked_mul(pad_pair_b, 3ULL, &pad3) ||
        !CheckedOffset::checked_mul(lp, kDeepMsaCz, &pad_k_raw) ||
        !deep_msa_align256(pad_k_raw, &pad_k) ||
        !deep_msa_align256(lp, &pad_m) ||
        !CheckedOffset::checked_add(extra, pad3, &extra) ||
        !CheckedOffset::checked_add(extra, pad_k, &extra) ||
        !CheckedOffset::checked_add(extra, pad_m, &extra)) {
      return false;
    }
  }
  *out_bytes = extra;
  return true;
}

struct DeepMsaT0Layout {
  uint32_t arch_id = 0u;
  uint32_t L = 0u;
  uint32_t S = 0u;
  uint32_t N16 = 0u;
  uint32_t L8 = 0u;
  uint32_t R = 0u;       // MSARow chunk rows: max(1, min(64, S, P/L))
  uint32_t U = 0u;       // MSACol chunk cols: max(1, min(128, L, P/S))
  uint32_t T_tok = 0u;   // MSATrans chunk tokens: min(P, S*L)
  uint32_t I_tile = 0u;  // OPM i-tile: min(32, L)
  uint32_t J_tile = 0u;  // OPM j-tile: min(512, L)
  uint32_t R_opm = 0u;   // OPM projection chunk rows: max(1, min(64, S, T_tok/L))

  // Persistent allocations (all 256B-aligned offsets from scratch base 0).
  uint64_t m_work_off = 0ULL;
  uint64_t m_work_bytes = 0ULL;
  uint64_t z_ping_off = 0ULL;
  uint64_t z_ping_bytes = 0ULL;
  uint64_t z_pong_off = 0ULL;
  uint64_t z_pong_bytes = 0ULL;
  uint64_t ln_stats_off = 0ULL;
  uint64_t ln_stats_bytes = 0ULL;
  uint64_t opm_inv_norm_off = 0ULL;
  uint64_t opm_inv_norm_bytes = 0ULL;

  // Shared transient union (starts immediately after persistent allocations).
  uint64_t union_off = 0ULL;
  uint64_t w_pair_bytes = 0ULL;
  uint64_t w_row_bytes = 0ULL;
  uint64_t w_col_bytes = 0ULL;
  uint64_t w_trans_bytes = 0ULL;
  uint64_t w_opm_bytes = 0ULL;
  uint64_t union_bytes = 0ULL;

  // Sub-arena sizes inside union_off (all 256B-aligned).
  uint64_t pair_bias_bytes = 0ULL;
  uint64_t row_act_bytes = 0ULL;
  uint64_t col_act_bytes = 0ULL;
  uint64_t trans_act_bytes = 0ULL;
  uint64_t opm_l_bytes = 0ULL;
  uint64_t opm_r_bytes = 0ULL;
  uint64_t opm_o_raw_bytes = 0ULL;
  uint64_t opm_o_flat_bytes = 0ULL;
  uint64_t opm_mn_tmp_bytes = 0ULL;
  uint64_t opm_lr_tmp_bytes = 0ULL;
  uint64_t opm_tile_bytes = 0ULL;

  uint64_t total_scratch_bytes = 0ULL;
};

inline bool compute_deep_msa_t0_layout(
    uint32_t arch_id,
    uint32_t L,
    uint32_t S,
    uint64_t pair_peak_t0_bytes,
    uint64_t pair_extra_bytes,
    DeepMsaT0Layout* out) noexcept {
  if (!out || !is_deep_msa_t0_shape(L, S)) return false;
  DeepMsaT0Layout l{};
  l.arch_id = arch_id;
  l.L = L;
  l.S = S;
  l.N16 = (S + 15u) & ~15u;
  l.L8 = (L + 7u) & ~7u;
  const uint32_t P = kDeepMsaChunkTokens;
  l.R = std::max(1u, std::min({64u, S, P / L}));
  l.U = std::max(1u, std::min({128u, L, P / S}));
  const uint64_t sl = static_cast<uint64_t>(S) * static_cast<uint64_t>(L);
  l.T_tok = static_cast<uint32_t>(std::min<uint64_t>(P, sl));
  l.I_tile = std::min(32u, L);
  l.J_tile = std::min(512u, L);
  l.R_opm = std::max(1u, std::min({64u, S, l.T_tok / L}));

  // Persistent allocations: M + 2*Z + F + D (single mutable M, zero M ping-pong).
  uint64_t raw = 0ULL, cur = 0ULL;
  if (!deep_msa_mul4(2ULL, S, L, kDeepMsaCm, &raw) || !deep_msa_align256(raw, &l.m_work_bytes)) {
    return false;
  }
  uint64_t t_elems = 0ULL;
  if (!CheckedOffset::checked_mul(L, L, &t_elems) ||
      !deep_msa_mul3(2ULL, t_elems, kDeepMsaCz, &raw) ||
      !deep_msa_align256(raw, &l.z_ping_bytes) ||
      !deep_msa_mul3(8ULL, t_elems, 1ULL, &raw) ||
      !deep_msa_align256(raw, &l.ln_stats_bytes) ||
      !deep_msa_mul3(4ULL, t_elems, 1ULL, &raw) ||
      !deep_msa_align256(raw, &l.opm_inv_norm_bytes)) {
    return false;
  }
  l.z_pong_bytes = l.z_ping_bytes;

  l.m_work_off = cur;
  if (!CheckedOffset::checked_add(cur, l.m_work_bytes, &cur)) return false;
  l.z_ping_off = cur;
  if (!CheckedOffset::checked_add(cur, l.z_ping_bytes, &cur)) return false;
  l.z_pong_off = cur;
  if (!CheckedOffset::checked_add(cur, l.z_pong_bytes, &cur)) return false;
  l.ln_stats_off = cur;
  if (!CheckedOffset::checked_add(cur, l.ln_stats_bytes, &cur)) return false;
  l.opm_inv_norm_off = cur;
  if (!CheckedOffset::checked_add(cur, l.opm_inv_norm_bytes, &cur)) return false;
  l.union_off = cur;

  // W_row = B + 6 * A(2 * R * L * 256)
  uint64_t six_act = 0ULL;
  if (!deep_msa_mul3(16ULL, L, l.L8, &raw) || !deep_msa_align256(raw, &l.pair_bias_bytes) ||
      !deep_msa_mul4(2ULL, l.R, L, kDeepMsaCm, &raw) || !deep_msa_align256(raw, &l.row_act_bytes) ||
      !CheckedOffset::checked_mul(6ULL, l.row_act_bytes, &six_act) ||
      !CheckedOffset::checked_add(l.pair_bias_bytes, six_act, &l.w_row_bytes)) {
    return false;
  }

  // W_col = 6 * A(2 * U * S * 256)
  if (!deep_msa_mul4(2ULL, l.U, S, kDeepMsaCm, &raw) || !deep_msa_align256(raw, &l.col_act_bytes) ||
      !CheckedOffset::checked_mul(6ULL, l.col_act_bytes, &l.w_col_bytes)) {
    return false;
  }

  // W_trans = 6 * A(2 * T_tok * 256)
  if (!deep_msa_mul3(2ULL, l.T_tok, kDeepMsaCm, &raw) || !deep_msa_align256(raw, &l.trans_act_bytes) ||
      !CheckedOffset::checked_mul(6ULL, l.trans_act_bytes, &l.w_trans_bytes)) {
    return false;
  }

  // W_opm = 2 * A(64 * N16 * L) + max(A(4096 * I * J) + A(2048 * I * J), mn_tmp + 2*lr_tmp)
  uint64_t ij = 0ULL, two_lr = 0ULL, lr_sum = 0ULL, proj_tmp = 0ULL, o_pair = 0ULL, lr_bufs = 0ULL;
  if (!deep_msa_mul3(64ULL, l.N16, L, &raw) || !deep_msa_align256(raw, &l.opm_l_bytes) ||
      !CheckedOffset::checked_mul(l.I_tile, l.J_tile, &ij) ||
      !CheckedOffset::checked_mul(4096ULL, ij, &raw) || !deep_msa_align256(raw, &l.opm_o_raw_bytes) ||
      !CheckedOffset::checked_mul(2048ULL, ij, &raw) || !deep_msa_align256(raw, &l.opm_o_flat_bytes) ||
      !deep_msa_mul3(2ULL, l.T_tok, kDeepMsaCm, &raw) || !deep_msa_align256(raw, &l.opm_mn_tmp_bytes) ||
      !deep_msa_mul3(2ULL, l.T_tok, kDeepMsaCo, &raw) || !deep_msa_align256(raw, &l.opm_lr_tmp_bytes) ||
      !CheckedOffset::checked_mul(2ULL, l.opm_lr_tmp_bytes, &two_lr) ||
      !CheckedOffset::checked_add(l.opm_mn_tmp_bytes, two_lr, &proj_tmp) ||
      !CheckedOffset::checked_add(l.opm_o_raw_bytes, l.opm_o_flat_bytes, &o_pair) ||
      !CheckedOffset::checked_mul(2ULL, l.opm_l_bytes, &lr_bufs)) {
    return false;
  }
  l.opm_r_bytes = l.opm_l_bytes;
  l.opm_tile_bytes = std::max(o_pair, proj_tmp);
  if (!CheckedOffset::checked_add(lr_bufs, l.opm_tile_bytes, &l.w_opm_bytes)) return false;

  // W_pair = A(pair_peak_t0_bytes) + A(pair_extra_bytes)
  if (!deep_msa_align256(pair_peak_t0_bytes, &raw) ||
      !deep_msa_align256(pair_extra_bytes, &lr_sum) ||
      !CheckedOffset::checked_add(raw, lr_sum, &l.w_pair_bytes)) {
    return false;
  }

  l.union_bytes = std::max({l.w_pair_bytes, l.w_row_bytes, l.w_col_bytes, l.w_trans_bytes, l.w_opm_bytes});
  if (!CheckedOffset::checked_add(l.union_off, l.union_bytes, &l.total_scratch_bytes)) return false;
  *out = l;
  return true;
}

using DeepMsaPairStepFn = Tc2Status (*)(
    void* user_data,
    uint32_t block_idx,
    const Tc2BlockWeightOffsets& bw,
    const Tc2BlockTapeDesc& bt,
    Tc2ExecContext& pair_ctx,
    float* ln_stats_buf,
    const void* z_in_ptr,
    void* z_other_ptr,
    void* z_out_ptr);

struct DeepMsaFwdParams {
  float eps_msa = 1e-5f;
  int32_t block_tap_idx = -1;
  uint8_t opm_first = 1u;
  uint8_t use_dropout = 0u;
};

Tc2Status run_deep_msa_t0_fwd(
    const Tc2ExecContext& ctx,
    const Tc2Dims& dims,
    const Tc2MaskViews& masks,
    const Tc2TapePlan& plan,
    const DeepMsaFwdParams& params,
    Tc2ConstTensorView m_in,
    Tc2ConstTensorView z_in,
    Tc2TensorView m_out,
    Tc2TensorView z_out,
    void* tap_out_ptr,
    float* block_summary_ptr,
    DeepMsaPairStepFn pair_step_fn,
    void* pair_step_user_data);

}  // namespace tc2::trunk
