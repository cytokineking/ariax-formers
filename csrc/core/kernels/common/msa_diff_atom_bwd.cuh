// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave 16-A differentiable frozen-weight backward kernels & sizing helpers for:
//   - DiffusionTransformer (C_s vs C_s_cond, B_samples broadcast, shared/per-block/proj Z,
//     D=48 & general D<=64, QK-Norm, SwiGLU / swapped UG / double-gate, post-LN, AdaLN-Zero)
//   - MSAModule (AF3 & Boltz-2/OF3 orderings, tiled 32x256 OPM VJP, matrix-free PWA VJP,
//     MSATransition SwiGLU/ReLU VJP, reusing pf_pair_block_bwd_internal)
//   - AtomWindowAttn (32x128 local window, clamped/masked starts, dual-AdaLN KV,
//     query-owned dQ/dBias + ascending key-owned dK/dV)
//   - AtomSWA (+/-half_window SWA, inverse 3D RoPE transpose, QK-RMSNorm VJP,
//     6-way DiT modulation gradient)
//   - Optional LoRA adapter backward hook (dA = scale*(dY@B)^T@X, dB = scale*dY^T@(X@A))
//
// Invariants:
//   - Pure C++20 host-includable sizing math when TC2_HAS_CUDA == 0.
//   - Zero floating-point atomics, zero cudaMalloc/cudaFree/sync/getenv in exec paths.
//   - Strict ascending reduction order -> bitwise-deterministic outputs.
//   - Zero masked-NaN leakage; 0 B local register-spill design.
#pragma once

#include <cstdint>

#include "../../abi/afm_pf_grad_v1.h"
#include "pairformer_bwd.cuh"

#if AFM_PF_BWD_HAS_CUDA
#include "atom_window_attn.cuh"
#include "msa_pwa.cuh"
#endif

namespace ariax_formers::pf {

namespace mda_detail {
inline constexpr uint32_t kOpmBwdTileI = 32u;
inline constexpr uint32_t kOpmBwdTileJ = 256u;
inline constexpr uint32_t kAtomWinQ = 32u;
inline constexpr uint32_t kAtomWinK = 128u;
inline constexpr uint32_t kAtomWinDefaultOffset = 48u;

inline constexpr int32_t atom_win_k_start(
    uint32_t w, uint32_t n_atoms, uint8_t clamp_k_window) noexcept {
  int32_t s = static_cast<int32_t>(w * kAtomWinQ) - static_cast<int32_t>(kAtomWinDefaultOffset);
  if (clamp_k_window != 0u) {
    const int32_t max_start =
        (n_atoms > kAtomWinK) ? static_cast<int32_t>(n_atoms - kAtomWinK) : 0;
    if (s < 0) s = 0;
    if (s > max_start) s = max_start;
  }
  return s;
}
}  // namespace mda_detail

// Pure C++20 overflow-checked 256B-aligned scratch calculators (return 0 on overflow).

inline uint64_t pf_lora_bwd_scratch_bytes(
    uint32_t M, uint32_t K, uint32_t N, uint32_t r) noexcept {
  if (M == 0u || K == 0u || N == 0u || r == 0u) return 0ULL;
  uint64_t mr = 0ULL, rk = 0ULL, out = 0ULL;
  if (!bwd_detail::chk_mul3(M, r, 2ULL, &mr) || !bwd_detail::chk_align256(mr, &mr) ||
      !bwd_detail::chk_mul3(r, K, 2ULL, &rk) || !bwd_detail::chk_align256(rk, &rk) ||
      !bwd_detail::chk_mul(mr, 2ULL, &out) ||
      !bwd_detail::chk_add(out, rk, &out) ||
      !bwd_detail::chk_align256(out, &out)) {
    return 0ULL;
  }
  return out;
}

inline uint64_t pf_opm_bwd_scratch_bytes(
    uint32_t L, uint32_t N_msa, uint32_t C_m, uint32_t C_z, uint32_t C_opm = 32u) noexcept {
  if (L == 0u || N_msa == 0u || C_m == 0u || C_z == 0u || C_opm == 0u) return 0ULL;
  const uint64_t SL = static_cast<uint64_t>(N_msa) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t ti = (L < mda_detail::kOpmBwdTileI) ? L : mda_detail::kOpmBwdTileI;
  const uint64_t tj = (L < mda_detail::kOpmBwdTileJ) ? L : mda_detail::kOpmBwdTileJ;
  const uint64_t t_pairs = ti * tj;
  uint64_t mn_b = 0ULL, lr_b = 0ULL, dlr_f32_b = 0ULL, cc = 0ULL;
  uint64_t dp_b = 0ULL, dz_tile_b = 0ULL, st_b = 0ULL, denom_b = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul3(SL, C_m, 2ULL, &mn_b) || !bwd_detail::chk_align256(mn_b, &mn_b) ||
      !bwd_detail::chk_mul3(SL, C_opm, 2ULL, &lr_b) || !bwd_detail::chk_align256(lr_b, &lr_b) ||
      !bwd_detail::chk_mul3(SL, C_opm, 4ULL, &dlr_f32_b) || !bwd_detail::chk_align256(dlr_f32_b, &dlr_f32_b) ||
      !bwd_detail::chk_mul(C_opm, C_opm, &cc) ||
      !bwd_detail::chk_mul3(t_pairs, cc, 2ULL, &dp_b) || !bwd_detail::chk_align256(dp_b, &dp_b) ||
      !bwd_detail::chk_mul3(t_pairs, C_z, 2ULL, &dz_tile_b) || !bwd_detail::chk_align256(dz_tile_b, &dz_tile_b) ||
      !bwd_detail::chk_mul(SL, 8ULL, &st_b) || !bwd_detail::chk_align256(st_b, &st_b) ||
      !bwd_detail::chk_mul(L2, 4ULL, &denom_b) || !bwd_detail::chk_align256(denom_b, &denom_b)) {
    return 0ULL;
  }
  // m_n, dm_n, L_proj, R_proj, dL_f32, dR_f32, dL_bf16 (lr_b), dR_bf16 (lr_b),
  // dP_tile, dZ_tile, m_stats, denom_f32.
  if (!bwd_detail::chk_mul(mn_b, 2ULL, &total) ||
      !bwd_detail::chk_add(total, lr_b, &total) ||
      !bwd_detail::chk_add(total, lr_b, &total) ||
      !bwd_detail::chk_add(total, lr_b, &total) ||
      !bwd_detail::chk_add(total, lr_b, &total) ||
      !bwd_detail::chk_add(total, dlr_f32_b, &total) ||
      !bwd_detail::chk_add(total, dlr_f32_b, &total) ||
      !bwd_detail::chk_add(total, dp_b, &total) ||
      !bwd_detail::chk_add(total, dz_tile_b, &total) ||
      !bwd_detail::chk_add(total, st_b, &total) ||
      !bwd_detail::chk_add(total, denom_b, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

inline uint64_t pf_msa_pwa_bwd_scratch_bytes(
    uint32_t L, uint32_t N_msa, uint32_t C_m, uint32_t C_z,
    uint32_t H_m, uint32_t D_m) noexcept {
  if (L == 0u || N_msa == 0u || C_m == 0u || C_z == 0u || H_m == 0u || D_m == 0u) return 0ULL;
  const uint64_t SL = static_cast<uint64_t>(N_msa) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t HD = static_cast<uint64_t>(H_m) * D_m;
  uint64_t mn_b = 0ULL, vg_b = 0ULL, hd_b = 0ULL, z_b = 0ULL;
  uint64_t p_b = 0ULL, st_m_b = 0ULL, st_z_b = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul3(SL, C_m, 2ULL, &mn_b) || !bwd_detail::chk_align256(mn_b, &mn_b) ||
      !bwd_detail::chk_mul4(SL, 2ULL, HD, 2ULL, &vg_b) || !bwd_detail::chk_align256(vg_b, &vg_b) ||
      !bwd_detail::chk_mul3(SL, HD, 2ULL, &hd_b) || !bwd_detail::chk_align256(hd_b, &hd_b) ||
      !bwd_detail::chk_mul3(L2, C_z, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b) ||
      !bwd_detail::chk_mul3(H_m, L2, 4ULL, &p_b) || !bwd_detail::chk_align256(p_b, &p_b) ||
      !bwd_detail::chk_mul(SL, 8ULL, &st_m_b) || !bwd_detail::chk_align256(st_m_b, &st_m_b) ||
      !bwd_detail::chk_mul(L2, 8ULL, &st_z_b) || !bwd_detail::chk_align256(st_z_b, &st_z_b)) {
    return 0ULL;
  }
  uint64_t db_b = 0ULL;
  if (!bwd_detail::chk_mul3(H_m, L2, 2ULL, &db_b) || !bwd_detail::chk_align256(db_b, &db_b)) {
    return 0ULL;
  }
  // m_n, dm_n, vg, dvg, dy_buf, do_buf, z_n, dz_tmp (z_b), P_f32, dP_f32, bias_bf16, db_bf16, db_llh, st_m, st_z.
  if (!bwd_detail::chk_mul(mn_b, 2ULL, &total) ||
      !bwd_detail::chk_add(total, vg_b, &total) ||
      !bwd_detail::chk_add(total, vg_b, &total) ||
      !bwd_detail::chk_add(total, hd_b, &total) ||
      !bwd_detail::chk_add(total, hd_b, &total) ||
      !bwd_detail::chk_add(total, z_b, &total) ||
      !bwd_detail::chk_add(total, z_b, &total) ||
      !bwd_detail::chk_add(total, p_b, &total) ||
      !bwd_detail::chk_add(total, p_b, &total) ||
      !bwd_detail::chk_add(total, db_b, &total) ||
      !bwd_detail::chk_add(total, db_b, &total) ||
      !bwd_detail::chk_add(total, db_b, &total) ||
      !bwd_detail::chk_add(total, st_m_b, &total) ||
      !bwd_detail::chk_add(total, st_z_b, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

inline uint64_t pf_diff_block_bwd_scratch_bytes(
    uint32_t B, uint32_t L, uint32_t C_s, uint32_t C_s_cond,
    uint32_t C_z, uint32_t H_s, uint32_t D_s, uint32_t H_ffn,
    uint8_t is_double_gate, uint8_t precomp_bias) noexcept {
  if (B == 0u || L == 0u || C_s == 0u || H_s == 0u || D_s == 0u || H_ffn == 0u) return 0ULL;
  const uint32_t Cc = (C_s_cond > 0u) ? C_s_cond : C_s;
  const uint64_t BL = static_cast<uint64_t>(B) * L;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t HD = static_cast<uint64_t>(H_s) * D_s;
  const uint64_t ab_mult = (is_double_gate != 0u) ? 3ULL : 2ULL;
  uint64_t a_b = 0ULL, c_b = 0ULL, qkvg_b = 0ULL, hd_b = 0ULL, bias_b = 0ULL;
  uint64_t lse_b = 0ULL, qkn_st_b = 0ULL, st_b = 0ULL, ab_b = 0ULL, h_b = 0ULL;
  uint64_t z_b = 0ULL, z_st_b = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul3(BL, C_s, 2ULL, &a_b) || !bwd_detail::chk_align256(a_b, &a_b) ||
      !bwd_detail::chk_mul3(BL, Cc, 2ULL, &c_b) || !bwd_detail::chk_align256(c_b, &c_b) ||
      !bwd_detail::chk_mul4(BL, 4ULL, HD, 2ULL, &qkvg_b) || !bwd_detail::chk_align256(qkvg_b, &qkvg_b) ||
      !bwd_detail::chk_mul3(BL, HD, 2ULL, &hd_b) || !bwd_detail::chk_align256(hd_b, &hd_b) ||
      !bwd_detail::chk_mul3(H_s, L2, 2ULL, &bias_b) || !bwd_detail::chk_align256(bias_b, &bias_b) ||
      !bwd_detail::chk_mul3(BL, H_s, 4ULL, &lse_b) || !bwd_detail::chk_align256(lse_b, &lse_b) ||
      !bwd_detail::chk_mul4(BL, 2ULL, H_s, 8ULL, &qkn_st_b) || !bwd_detail::chk_align256(qkn_st_b, &qkn_st_b) ||
      !bwd_detail::chk_mul(BL, 8ULL, &st_b) || !bwd_detail::chk_align256(st_b, &st_b) ||
      !bwd_detail::chk_mul4(BL, ab_mult, H_ffn, 2ULL, &ab_b) || !bwd_detail::chk_align256(ab_b, &ab_b) ||
      !bwd_detail::chk_mul3(BL, H_ffn, 2ULL, &h_b) || !bwd_detail::chk_align256(h_b, &h_b)) {
    return 0ULL;
  }
  if (precomp_bias == 0u && C_z > 0u) {
    if (!bwd_detail::chk_mul3(L2, C_z, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b) ||
        !bwd_detail::chk_mul(L2, 8ULL, &z_st_b) || !bwd_detail::chk_align256(z_st_b, &z_st_b)) {
      return 0ULL;
    }
  }
  // Base live buffers across block replay + backward:
  // a_mid (a_b), a0 (a_b), a_mod (a_b), s_hat (c_b), g_a (a_b), beta (a_b),
  // og_logits (a_b), y_tmp (a_b), d_a0 (a_b), d_tmp (a_b), d_s_hat (c_b),
  // d_s_cond_f32 (2*c_b), d_a_mid (a_b), post_pre (a_b), ffn_og (a_b), ffn_beta (a_b),
  // qkvg_raw (qkvg_b), qkvg (qkvg_b), dqkvg (qkvg_b), dqkvg_raw (qkvg_b),
  // o_f32 (2*hd_b), do_f32 (2*hd_b), dy_hd (hd_b),
  // bias_hll (bias_b), db_hll (bias_b), db_llh (bias_b),
  // lse (lse_b), delta (lse_b), qkn_st (qkn_st_b),
  // st_a (st_b), st_s (st_b), st_post (st_b), st_post_ffn (st_b),
  // ab (ab_b), dab (ab_b), h_tmp (h_b),
  // optional z_n (z_b) + dz_tmp (z_b) + st_z (z_st_b).
  uint64_t a13 = 0ULL, c4 = 0ULL, q4 = 0ULL, o5 = 0ULL, b3 = 0ULL, l2 = 0ULL;
  uint64_t ab2 = 0ULL, st4 = 0ULL, z2 = 0ULL;
  if (!bwd_detail::chk_mul(a_b, 13ULL, &a13) ||
      !bwd_detail::chk_mul(c_b, 4ULL, &c4) ||
      !bwd_detail::chk_mul(qkvg_b, 4ULL, &q4) ||
      !bwd_detail::chk_mul(hd_b, 5ULL, &o5) ||
      !bwd_detail::chk_mul(bias_b, 3ULL, &b3) ||
      !bwd_detail::chk_mul(lse_b, 2ULL, &l2) ||
      !bwd_detail::chk_mul(ab_b, 2ULL, &ab2) ||
      !bwd_detail::chk_mul(st_b, 4ULL, &st4) ||
      !bwd_detail::chk_mul(z_b, 2ULL, &z2) ||
      !bwd_detail::chk_add(a13, c4, &total) ||
      !bwd_detail::chk_add(total, q4, &total) ||
      !bwd_detail::chk_add(total, o5, &total) ||
      !bwd_detail::chk_add(total, b3, &total) ||
      !bwd_detail::chk_add(total, l2, &total) ||
      !bwd_detail::chk_add(total, qkn_st_b, &total) ||
      !bwd_detail::chk_add(total, ab2, &total) ||
      !bwd_detail::chk_add(total, h_b, &total) ||
      !bwd_detail::chk_add(total, st4, &total) ||
      !bwd_detail::chk_add(total, z2, &total) ||
      !bwd_detail::chk_add(total, z_st_b, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

inline uint64_t pf_atom_window_block_bwd_scratch_bytes(
    uint32_t B, uint32_t N_atoms, uint32_t W,
    uint32_t C_atom, uint32_t C_s_cond, uint32_t C_atompair,
    uint32_t H_a, uint32_t D_a, uint32_t H_ffn,
    uint32_t kv_mode, uint32_t ffn_mode, uint8_t precomp_bias) noexcept {
  if (B == 0u || N_atoms == 0u || C_atom == 0u || H_a == 0u || D_a == 0u) return 0ULL;
  const uint32_t W_eff = (W > 0u) ? W : ((N_atoms + mda_detail::kAtomWinQ - 1u) / mda_detail::kAtomWinQ);
  const uint32_t Cc = (C_s_cond > 0u) ? C_s_cond : C_atom;
  const uint32_t Hf = (H_ffn > 0u) ? H_ffn : (2u * C_atom);
  const uint64_t BN = static_cast<uint64_t>(B) * N_atoms;
  const uint64_t HD = static_cast<uint64_t>(H_a) * D_a;
  const uint64_t win_elems = static_cast<uint64_t>(W_eff) * mda_detail::kAtomWinQ * mda_detail::kAtomWinK;
  const uint64_t ab_mult = (ffn_mode == 1u) ? 3ULL : 2ULL;
  const uint64_t kv_extra = (kv_mode != 0u) ? 4ULL : 0ULL;

  uint64_t a_b = 0ULL, c_b = 0ULL, qkvg_b = 0ULL, hd_b = 0ULL, bias_b = 0ULL;
  uint64_t lse_b = 0ULL, qkn_st_b = 0ULL, st_b = 0ULL, ab_b = 0ULL, h_b = 0ULL;
  uint64_t z_b = 0ULL, z_st_b = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul3(BN, C_atom, 2ULL, &a_b) || !bwd_detail::chk_align256(a_b, &a_b) ||
      !bwd_detail::chk_mul3(BN, Cc, 2ULL, &c_b) || !bwd_detail::chk_align256(c_b, &c_b) ||
      !bwd_detail::chk_mul4(BN, 4ULL, HD, 2ULL, &qkvg_b) || !bwd_detail::chk_align256(qkvg_b, &qkvg_b) ||
      !bwd_detail::chk_mul3(BN, HD, 2ULL, &hd_b) || !bwd_detail::chk_align256(hd_b, &hd_b) ||
      !bwd_detail::chk_mul3(win_elems, H_a, 2ULL, &bias_b) || !bwd_detail::chk_align256(bias_b, &bias_b) ||
      !bwd_detail::chk_mul3(BN, H_a, 4ULL, &lse_b) || !bwd_detail::chk_align256(lse_b, &lse_b) ||
      !bwd_detail::chk_mul4(BN, 2ULL, H_a, 8ULL, &qkn_st_b) || !bwd_detail::chk_align256(qkn_st_b, &qkn_st_b) ||
      !bwd_detail::chk_mul(BN, 8ULL, &st_b) || !bwd_detail::chk_align256(st_b, &st_b) ||
      !bwd_detail::chk_mul4(BN, ab_mult, Hf, 2ULL, &ab_b) || !bwd_detail::chk_align256(ab_b, &ab_b) ||
      !bwd_detail::chk_mul3(BN, Hf, 2ULL, &h_b) || !bwd_detail::chk_align256(h_b, &h_b)) {
    return 0ULL;
  }
  if (precomp_bias == 0u && C_atompair > 0u) {
    if (!bwd_detail::chk_mul3(win_elems, C_atompair, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b) ||
        !bwd_detail::chk_mul(win_elems, 8ULL, &z_st_b) || !bwd_detail::chk_align256(z_st_b, &z_st_b)) {
      return 0ULL;
    }
  }
  uint64_t a_tot = 0ULL, c4 = 0ULL, q4 = 0ULL, o5 = 0ULL, b3 = 0ULL, l2 = 0ULL;
  uint64_t ab2 = 0ULL, st4 = 0ULL, z2 = 0ULL;
  if (!bwd_detail::chk_mul(a_b, 13ULL + kv_extra, &a_tot) ||
      !bwd_detail::chk_mul(c_b, 4ULL, &c4) ||
      !bwd_detail::chk_mul(qkvg_b, 4ULL, &q4) ||
      !bwd_detail::chk_mul(hd_b, 5ULL, &o5) ||
      !bwd_detail::chk_mul(bias_b, 3ULL, &b3) ||
      !bwd_detail::chk_mul(lse_b, 2ULL, &l2) ||
      !bwd_detail::chk_mul(ab_b, 2ULL, &ab2) ||
      !bwd_detail::chk_mul(st_b, 4ULL, &st4) ||
      !bwd_detail::chk_mul(z_b, 2ULL, &z2) ||
      !bwd_detail::chk_add(a_tot, c4, &total) ||
      !bwd_detail::chk_add(total, q4, &total) ||
      !bwd_detail::chk_add(total, o5, &total) ||
      !bwd_detail::chk_add(total, b3, &total) ||
      !bwd_detail::chk_add(total, l2, &total) ||
      !bwd_detail::chk_add(total, qkn_st_b, &total) ||
      !bwd_detail::chk_add(total, ab2, &total) ||
      !bwd_detail::chk_add(total, h_b, &total) ||
      !bwd_detail::chk_add(total, st4, &total) ||
      !bwd_detail::chk_add(total, z2, &total) ||
      !bwd_detail::chk_add(total, z_st_b, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

inline uint64_t pf_atom_swa_block_bwd_scratch_bytes(
    uint32_t B, uint32_t N_atoms, uint32_t C_atom, uint32_t C_cond,
    uint32_t H_a, uint32_t D_a, uint32_t H_ffn,
    uint8_t has_gate, uint8_t mod_is_precomputed, uint8_t mod_broadcast_b) noexcept {
  if (B == 0u || N_atoms == 0u || C_atom == 0u || H_a == 0u || D_a == 0u) return 0ULL;
  const uint32_t Cc = (C_cond > 0u) ? C_cond : C_atom;
  const uint32_t Hf = (H_ffn > 0u) ? H_ffn : (2u * C_atom);
  const uint64_t BN = static_cast<uint64_t>(B) * N_atoms;
  const uint64_t U = (mod_broadcast_b != 0u) ? static_cast<uint64_t>(N_atoms) : BN;
  const uint64_t HD = static_cast<uint64_t>(H_a) * D_a;
  const uint64_t qkv_mult = (has_gate != 0u) ? 4ULL : 3ULL;
  uint64_t a_b = 0ULL, mod_b = 0ULL, c_b = 0ULL, qkv_b = 0ULL, hd_b = 0ULL;
  uint64_t lse_b = 0ULL, qkn_st_b = 0ULL, st_b = 0ULL, ab_b = 0ULL, h_b = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul3(BN, C_atom, 2ULL, &a_b) || !bwd_detail::chk_align256(a_b, &a_b) ||
      !bwd_detail::chk_mul4(U, 6ULL, C_atom, 2ULL, &mod_b) || !bwd_detail::chk_align256(mod_b, &mod_b) ||
      !bwd_detail::chk_mul3(U, Cc, 2ULL, &c_b) || !bwd_detail::chk_align256(c_b, &c_b) ||
      !bwd_detail::chk_mul4(BN, qkv_mult, HD, 2ULL, &qkv_b) || !bwd_detail::chk_align256(qkv_b, &qkv_b) ||
      !bwd_detail::chk_mul3(BN, HD, 2ULL, &hd_b) || !bwd_detail::chk_align256(hd_b, &hd_b) ||
      !bwd_detail::chk_mul3(BN, H_a, 4ULL, &lse_b) || !bwd_detail::chk_align256(lse_b, &lse_b) ||
      !bwd_detail::chk_mul4(BN, 2ULL, H_a, 8ULL, &qkn_st_b) || !bwd_detail::chk_align256(qkn_st_b, &qkn_st_b) ||
      !bwd_detail::chk_mul(BN, 8ULL, &st_b) || !bwd_detail::chk_align256(st_b, &st_b) ||
      !bwd_detail::chk_mul4(BN, 2ULL, Hf, 2ULL, &ab_b) || !bwd_detail::chk_align256(ab_b, &ab_b) ||
      !bwd_detail::chk_mul3(BN, Hf, 2ULL, &h_b) || !bwd_detail::chk_align256(h_b, &h_b)) {
    return 0ULL;
  }
  const uint64_t mod_tot = (mod_is_precomputed != 0u) ? mod_b : (2ULL * mod_b + c_b);
  uint64_t a6 = 0ULL, q4 = 0ULL, o5 = 0ULL, l2 = 0ULL, ab2 = 0ULL, st2 = 0ULL;
  if (!bwd_detail::chk_mul(a_b, 6ULL, &a6) ||
      !bwd_detail::chk_mul(qkv_b, 4ULL, &q4) ||
      !bwd_detail::chk_mul(hd_b, 5ULL, &o5) ||
      !bwd_detail::chk_mul(lse_b, 2ULL, &l2) ||
      !bwd_detail::chk_mul(ab_b, 2ULL, &ab2) ||
      !bwd_detail::chk_mul(st_b, 2ULL, &st2) ||
      !bwd_detail::chk_add(a6, mod_tot, &total) ||
      !bwd_detail::chk_add(total, q4, &total) ||
      !bwd_detail::chk_add(total, o5, &total) ||
      !bwd_detail::chk_add(total, l2, &total) ||
      !bwd_detail::chk_add(total, qkn_st_b, &total) ||
      !bwd_detail::chk_add(total, ab2, &total) ||
      !bwd_detail::chk_add(total, h_b, &total) ||
      !bwd_detail::chk_add(total, st2, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

#if AFM_PF_BWD_HAS_CUDA

// Optional LoRA adapter backward hook:
//   dA = scale * (dY @ B)^T @ X  ([r, K], or [K, r] iff AFM_PF_LORA_FLAG_DA_KR)
//   dB = scale * dY^T @ (X @ A)  ([N, r])
int32_t pf_lora_bwd_launch(
    const AfmPfLoraAdapterDescV1& desc,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// DiffusionTransformer single-block frozen-weight backward params.
struct PfDiffBlockBwdParams {
  uint32_t B = 1u;
  uint32_t L = 0u;
  uint32_t C_s = 0u;
  uint32_t C_s_cond = 0u;
  uint32_t C_z = 0u;
  uint32_t H_s = 0u;
  uint32_t D_s = 0u;
  uint32_t H_ffn = 0u;
  uint8_t norm_z_kind = AFM_PF_NORM_LN;
  uint8_t norm_z_scale = 1u;
  uint8_t norm_z_offset = 0u;
  uint8_t has_q_bias = 0u;
  uint8_t has_go_bias = 0u;
  uint8_t has_qk_norm = 0u;
  uint8_t has_post_ln = 0u;
  uint8_t has_gate = 1u;
  uint8_t s_cond_broadcast_b = 0u;
  uint8_t precomp_bias = 1u;
  uint8_t ffn_mode = 0u;  // 0=SWIGLU, 1=DOUBLE_GATE, 2=SWIGLU_UG
  uint8_t accum_dz = 0u;
  uint8_t accum_dbias = 0u;
  uint8_t accum_ds_cond = 0u;
  uint8_t _pad[2] = {};
  float eps_s = 1e-5f;
  float eps_z = 1e-5f;
  float eps_qk = 1e-5f;
  float eps_post = 1e-5f;
  float mask_bias = -1e9f;
  // Attention weights
  const float* attn_s_ln_s = nullptr;
  const void* attn_g_w = nullptr;
  const float* attn_g_b = nullptr;
  const void* attn_b_w = nullptr;
  const void* attn_og_w = nullptr;
  const float* attn_og_b = nullptr;
  const float* ln_z_s = nullptr;
  const float* ln_z_b = nullptr;
  const void* z_proj_w = nullptr;
  const void* w_qkvg = nullptr;
  const float* q_b = nullptr;
  const float* g_b = nullptr;
  const void* o_w = nullptr;
  const float* o_b = nullptr;
  const float* q_norm_s = nullptr;
  const float* q_norm_b = nullptr;
  const float* k_norm_s = nullptr;
  const float* k_norm_b = nullptr;
  // FFN weights
  const float* ffn_s_ln_s = nullptr;
  const void* ffn_g_w = nullptr;
  const float* ffn_g_b = nullptr;
  const void* ffn_b_w = nullptr;
  const void* ffn_og_w = nullptr;
  const float* ffn_og_b = nullptr;
  const void* ffn_w_ab = nullptr;   // [2*H_ffn, C_s] or [3*H_ffn, C_s] for DOUBLE_GATE
  const void* ffn_w_out = nullptr;  // [C_s, H_ffn]
  const float* post_ln_s = nullptr;
  const float* post_ln_b = nullptr;
};

int32_t pf_diff_block_fwd_replay_launch(
    const PfDiffBlockBwdParams& p,
    const void* a_in,
    const void* s_cond,
    const void* z_in,
    const void* pair_bias_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* a_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

int32_t pf_diff_block_bwd_launch(
    const PfDiffBlockBwdParams& p,
    const void* a_in,
    const void* s_cond,
    const void* z_in,
    const void* pair_bias_in,
    const void* da_out,
    void* da_in,
    void* ds_cond_out,
    void* dz_in,
    void* d_pair_bias_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// MSAModule frozen-weight backward (OPM 32x256 VJP, matrix-free PWA VJP, MSATrans, Pair).
int32_t pf_opm_bwd_launch(
    const PfOpmParams& p,
    const void* m_in,
    const void* dz_out,
    void* dm_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    const uint8_t* pair_mask_2d,
    const float* seq_weights_f32,
    uint8_t accum_dm,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

int32_t pf_msa_pwa_bwd_launch(
    const PfMsaPwaParams& p,
    const void* m_in,
    const void* z_in,
    const void* dm_out,
    void* dm_in,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    uint8_t accum_dz,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

struct PfMsaBlockBwdParams {
  uint8_t opm_after_pwa = 0u;
  uint8_t skip_m_update = 0u;
  uint8_t _pad[6] = {};
  PfOpmParams opm{};
  PfMsaPwaParams pwa{};
  PfTransParams msa_trans{};
  PfPairBlockBwdParams pair{};
};

int32_t pf_msa_block_fwd_replay_launch(
    const PfMsaBlockBwdParams& p,
    const void* m_in,
    const void* z_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* msa_mask_u8,
    const uint8_t* pair_mask_2d,
    const float* seq_weights_f32,
    void* m_out,
    void* z_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

int32_t pf_msa_block_bwd_launch(
    const PfMsaBlockBwdParams& p,
    const void* m_in,
    const void* z_in,
    const void* dm_out,
    const void* dz_out,
    void* dm_in,
    void* dz_in,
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

// AtomWindowAttn (32x128 local window) single-block frozen-weight forward replay & backward.
struct PfAtomWindowBlockBwdParams {
  uint32_t B = 1u;
  uint32_t N_atoms = 0u;
  uint32_t W = 0u;
  uint32_t C_atom = 0u;
  uint32_t C_s_cond = 0u;
  uint32_t C_atompair = 0u;
  uint32_t H_a = 0u;
  uint32_t D_a = 0u;
  uint32_t H_ffn = 0u;
  uint32_t kv_mode = 0u;   // 0=NONE, 1=CHAINED, 2=PARALLEL
  uint32_t ffn_mode = 0u;  // 0=SWIGLU, 1=DOUBLE_GATE, 2=SWIGLU_UG
  uint8_t norm_z_kind = AFM_PF_NORM_LN;
  uint8_t norm_z_scale = 1u;
  uint8_t norm_z_offset = 0u;
  uint8_t clamp_k_window = 0u;
  uint8_t has_gate = 1u;
  uint8_t has_qk_norm = 0u;
  uint8_t has_post_ln = 0u;
  uint8_t s_cond_broadcast_b = 0u;
  uint8_t precomp_bias = 1u;
  uint8_t zero_invalid_queries = 0u;
  uint8_t accum_ds_cond = 0u;
  uint8_t accum_dbias = 0u;
  uint8_t accum_dz_atom = 0u;
  uint8_t _pad[3] = {};
  uint64_t mask_batch_stride = 0ULL;
  float eps_a = 1e-5f;
  float eps_s = 1e-5f;
  float eps_z = 1e-5f;
  float eps_qk = 1e-5f;
  float eps_post = 1e-5f;
  float mask_bias = -1e9f;
  const float* attn_s_ln_s = nullptr;
  const void* attn_g_w = nullptr;
  const float* attn_g_b = nullptr;
  const void* attn_b_w = nullptr;
  const float* kv_s_ln_s = nullptr;
  const void* kv_g_w = nullptr;
  const float* kv_g_b = nullptr;
  const void* kv_b_w = nullptr;
  const void* attn_og_w = nullptr;
  const float* attn_og_b = nullptr;
  const float* ln_z_s = nullptr;
  const float* ln_z_b = nullptr;
  const void* z_proj_w = nullptr;
  const void* w_qkvg = nullptr;
  const float* q_b = nullptr;
  const float* g_b = nullptr;
  const void* o_w = nullptr;
  const float* o_b = nullptr;
  const float* q_norm_s = nullptr;
  const float* q_norm_b = nullptr;
  const float* k_norm_s = nullptr;
  const float* k_norm_b = nullptr;
  const float* ffn_s_ln_s = nullptr;
  const void* ffn_g_w = nullptr;
  const float* ffn_g_b = nullptr;
  const void* ffn_b_w = nullptr;
  const void* ffn_og_w = nullptr;
  const float* ffn_og_b = nullptr;
  const void* ffn_w_ab = nullptr;
  const void* ffn_w_out = nullptr;
  const float* post_ln_s = nullptr;
  const float* post_ln_b = nullptr;
};

int32_t pf_atom_window_block_fwd_replay_launch(
    const PfAtomWindowBlockBwdParams& p,
    const void* a_in,
    const void* s_cond,
    const void* z_atom_in,
    const void* atom_pair_bias_in,
    const int32_t* q_window_start,
    const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    void* a_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

int32_t pf_atom_window_block_bwd_launch(
    const PfAtomWindowBlockBwdParams& p,
    const void* a_in,
    const void* s_cond,
    const void* z_atom_in,
    const void* atom_pair_bias_in,
    const int32_t* q_window_start,
    const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    const void* da_out,
    void* da_in,
    void* ds_cond_out,
    void* dz_atom_out,
    void* d_atom_pair_bias_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// AtomSWA (+/-half_window) single-block frozen-weight forward replay & backward.
struct PfAtomSwaBlockBwdParams {
  uint32_t B = 1u;
  uint32_t N_atoms = 0u;
  uint32_t C_atom = 0u;
  uint32_t C_cond = 0u;
  uint32_t H_a = 0u;
  uint32_t D_a = 0u;
  uint32_t H_ffn = 0u;
  uint32_t half_window = 64u;
  uint32_t ffn_mode = 0u;  // 0=SWIGLU, 2=SWIGLU_UG
  uint32_t rope_width = 0u;
  uint8_t rope_layout = 0u;  // 0=half_rot_half, 1=full_rot_half, 2=interleaved
  uint8_t rope_is_bf16 = 0u;
  uint8_t rope_broadcast_b = 1u;
  uint8_t has_gate = 0u;
  uint8_t qk_norm = 1u;
  uint8_t mod_is_precomputed = 1u;
  uint8_t mod_silu = 0u;
  uint8_t mod_broadcast_b = 1u;
  uint8_t zero_invalid_queries = 0u;
  uint8_t accum_dc_cond = 0u;
  uint8_t _pad[2] = {};
  uint64_t mask_batch_stride = 0ULL;
  float eps = 1e-6f;
  float eps_qk = 1e-6f;
  const void* w_qkv = nullptr;  // [3*HD, C] or [4*HD, C] if has_gate
  const float* q_b = nullptr;
  const float* g_b = nullptr;
  const void* o_w = nullptr;
  const float* o_b = nullptr;
  const float* q_norm_s = nullptr;
  const float* k_norm_s = nullptr;
  const void* ffn_w_gate_up = nullptr;
  const void* ffn_w_down = nullptr;
  const void* mod_w = nullptr;
  const float* mod_b = nullptr;
};

int32_t pf_atom_swa_block_fwd_replay_launch(
    const PfAtomSwaBlockBwdParams& p,
    const void* a_in,
    const void* mod_or_ccond,
    const void* rope_cos,
    const void* rope_sin,
    const uint8_t* atom_mask_u8,
    void* a_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

int32_t pf_atom_swa_block_bwd_launch(
    const PfAtomSwaBlockBwdParams& p,
    const void* a_in,
    const void* mod_or_ccond,
    const void* rope_cos,
    const void* rope_sin,
    const uint8_t* atom_mask_u8,
    const void* da_out,
    void* da_in,
    void* dmod_or_dccond_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

#endif  // AFM_PF_BWD_HAS_CUDA

}  // namespace ariax_formers::pf
