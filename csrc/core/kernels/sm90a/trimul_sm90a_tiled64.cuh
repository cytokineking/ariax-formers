// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
//
// Wave 14A Track W14-2: Independent physical-pitch geometry & TMA helper for
// Hopper sm_90a TriMul contractions.
//
// Stage-1 findings on 700 W H100 SXM5 (recorded here; zero dead 4D kernels shipped):
//   1. [mt,nt,C,64,64] & [C,mt,nt,64,64] 4D tiled64: strictly dominated/neutral vs 3D
//      while adding +5.2%..+21.8% storage (SCHED=7 tile-outer was 2x slower).
//   2. Single-CTA 3-WG 1-pass shared-sDT B2: 5.5-13x slower than V2 (FP32 L2 RMW).
//   3. Padding K1/K3/B1/B1r/B7 planes to round_up_64(L): +3%..+11% SLOWER.
//   4. Independent-pitch 8-combo matrix (dT, A/B, dA/dB in {r8, r64}):
//      - L=600 (r8=600, r64=640): A/B pitch ALONE drives K2 206.2->132.3 us (-35.9%)
//        and B2 346.4->272.7 us (-21.3%); full 640/640/640 B2 is 257.6 us (-25.6%).
//      - L=624 (r8=624, r64=640): A/B pitch gives K2 138.4->130.3 (-5.9%, already matched
//        by zero-padding V3 p256_s4d1_sc5_HMN at 129.9 us!), B2 266.1->254.5 (-4.4%).
//      - L=800 (r8=800, r64=832): A/B pitch gives K2 297.9->273.5 (-8.2%), B2 542.4->524.1
//        (-3.4%); padding dA/dB to 832 alone slightly regressed B2 (542.4->553.0 us).
//
// This header provides zero-overhead validation & descriptor-encoding helpers so a
// future merger (e.g., W14-4 planner/engine integration) can decouple A/B physical
// pitch (e.g. round_up_64(L) at L=500/600) from dT/dA/dB/tri without touching V3 K2/B2.
#pragma once

#include "trimul_sm90a_k2_tma.cuh"

namespace tc2_tm_k2_tma_sm90 {

inline int tm_round_up_8(int x) noexcept { return (x + 7) & ~7; }
inline int tm_round_up_64(int x) noexcept { return (x + 63) & ~63; }

struct TmIndepPitchSpec {
  int L = 0;
  int ls_dt = 0;
  int ls_ab = 0;
  int ls_out = 0;

  bool valid(uint64_t* ts_dt = nullptr, uint64_t* ts_ab = nullptr, uint64_t* ts_out = nullptr) const noexcept {
    return check_shape_and_stride(L, ls_dt, ts_dt) &&
           check_shape_and_stride(L, ls_ab, ts_ab) &&
           check_shape_and_stride(L, ls_out, ts_out);
  }
};

// Returns true when aligning A/B plane pitch to round_up_64(L) is expected to pay off
// (non-64-aligned odd-half-sector lengths such as L=500->504 or L=600->600, where row
// byte stride % 64 == 16 or 48). Callers must allocate >= 256 * L * ls_ab * 2 bytes.
inline bool tm_recommend_ab_pitch64(int L) noexcept {
  if (L < 257 || L > kMaxL) return false;
  const int ls8 = tm_round_up_8(L);
  return ((ls8 & 63) != 0) && (((ls8 & 31) == 8) || ((ls8 & 31) == 24));
}

inline CUtensorMapL2promotion tm_l2_promo_for_pitch(int ls) noexcept {
  return ((ls & 63) != 0) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                          : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
}

inline bool encode_b2_indep_pitch_maps(
    int dev, const TmIndepPitchSpec& sp,
    const void* dT, const void* A, const void* B, void* dA, void* dB,
    CUtensorMap* mdt, CUtensorMap* ma, CUtensorMap* mb, CUtensorMap* mda, CUtensorMap* mdb) noexcept {
  uint64_t t_dt = 0, t_ab = 0, t_out = 0;
  if (!sp.valid(&t_dt, &t_ab, &t_out)) return false;
  return get_plane_map_64x64(mdt, dev, dT, sp.L, sp.ls_dt,  t_dt,  false, "b2ip_dt", tm_l2_promo_for_pitch(sp.ls_dt)) &&
         get_plane_map_64x64(ma,  dev, A,  sp.L, sp.ls_ab,  t_ab,  false, "b2ip_a",  tm_l2_promo_for_pitch(sp.ls_ab)) &&
         get_plane_map_64x64(mb,  dev, B,  sp.L, sp.ls_ab,  t_ab,  false, "b2ip_b",  tm_l2_promo_for_pitch(sp.ls_ab)) &&
         get_plane_map_64x64(mda, dev, dA, sp.L, sp.ls_out, t_out, true,  "b2ip_da") &&
         get_plane_map_64x64(mdb, dev, dB, sp.L, sp.ls_out, t_out, true,  "b2ip_db");
}

}  // namespace tc2_tm_k2_tma_sm90
