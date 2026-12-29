// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
//
// Wave 14A Track W14-2: Hopper sm_90a TriMul K2/B2 V3 TMA-3D WGMMA kernels.
//
// Key improvements over V4/V2 (0 B spills, 0 C7511/12/15/18/19/20, exact BF16->FP32 math,
// ZERO planner changes, ZERO extra VRAM, Ls == round_up_8(L)):
//   - HALF_M (skip dead second 64-row M panel when m0 + 64 >= L) on both BN=128 & BN=256.
//   - HALF_N (skip dead second 128-col N half when n0 + 128 >= L) on BN=256 (NO QN on BN=256
//     because 4-way accumulator branching caused 2156-4456 B spills + C7512!).
//   - QN_128 (m64n64k16 tail when n0 + 64 >= L) on BN=128 ST=5 DB_EPI=2 (0 B spills!).
//   - Zero-reinterpret_cast per-shape K-loops (kloop_v3_npb{1,2,4}) with full NaN-proof
//     dead-k sanitization (dead-safe across HALF_M wg_id==1 via matched named_sync(1,256))
//     and register bitwise output masking (dead=0.0, cos >= 0.999997 even on 100%-NaN pad).
//   - SCHED=4 (col-major), SCHED=5 (snaked col-major), SCHED=6 (dB-innermost col-major).
//   - L2_128B TMA promotion on unaligned Ls % 64 != 0 shapes.
//
// Opt-out via TC2_TRUNK_SM90_TM_K2B2_V3=0 (default ON; TC2_TRUNK_SM90_TM_B2_V2=0 also
// disables V3 so prior rollback switches continue to restore exact Turn 89 dispatch).
//
// NOTE on killed Stage-1 hypotheses (do not resurrect):
//   - Single-CTA 3-WG 1-pass shared-sDT B2: 5.5-13x slower than V2 (FP32 L2 RMW + m64n64).
//   - cluster=(2,1,1)/(2,2,1) TMA multicast: W13B-2 prior dead-end (-3% to -310%).
//   - [mt,nt,C,64,64] / [C,mt,nt,64,64] 4D tiled64: neutral/slower vs 3D at +5..22% VRAM.
#pragma once

#include "trimul_sm90a_k2_tma.cuh"
#include <type_traits>

namespace tc2_tm_k2_tma_sm90 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

#define TCK2V3_O8(b) "=f"(d[b]), "=f"(d[b+1]), "=f"(d[b+2]), "=f"(d[b+3]), "=f"(d[b+4]), "=f"(d[b+5]), "=f"(d[b+6]), "=f"(d[b+7])
#define TCK2V3_O32(b) TCK2V3_O8(b), TCK2V3_O8(b+8), TCK2V3_O8(b+16), TCK2V3_O8(b+24)
#define TCK2V3_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define TCK2V3_D32(b) TCK2V3_D8(b), TCK2V3_D8(b+8), TCK2V3_D8(b+16), TCK2V3_D8(b+24)
#define TCK2V3_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"

template <int TA, int TB>
__device__ __forceinline__ void v3_mma_ss_n64_init(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nmov.pred p, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TCK2V3_L32 ", %32, %33, p, 1, 1, %34, %35;\n}\n"
      : TCK2V3_O32(0) : "l"(a), "l"(b), "n"(TA), "n"(TB));
}

template <int TA, int TB>
__device__ __forceinline__ void v3_mma_ss_n64_acc(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nmov.pred p, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TCK2V3_L32 ", %32, %33, p, 1, 1, %34, %35;\n}\n"
      : TCK2V3_D32(0) : "l"(a), "l"(b), "n"(TA), "n"(TB));
}

template <int TA, int TB>
__device__ __forceinline__ void v3_issue_wgmma_n64_k64(
    float (&acc)[32], uint32_t sa_wg, uint32_t sb_p, bool zero_acc) {
  if (zero_acc) {
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t da = (TA == 0) ? desc_k128(sa_wg + static_cast<uint32_t>(kk * 32))
                                    : desc_mn128(sa_wg + static_cast<uint32_t>(kk * 2048), 16u);
      const uint64_t db = (TB == 0) ? desc_k128(sb_p + static_cast<uint32_t>(kk * 32))
                                    : desc_mn128(sb_p + static_cast<uint32_t>(kk * 2048), 8192u);
      if (kk == 0) v3_mma_ss_n64_init<TA, TB>(acc, da, db);
      else v3_mma_ss_n64_acc<TA, TB>(acc, da, db);
    }
    wg_commit();
  } else {
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t da = (TA == 0) ? desc_k128(sa_wg + static_cast<uint32_t>(kk * 32))
                                    : desc_mn128(sa_wg + static_cast<uint32_t>(kk * 2048), 16u);
      const uint64_t db = (TB == 0) ? desc_k128(sb_p + static_cast<uint32_t>(kk * 32))
                                    : desc_mn128(sb_p + static_cast<uint32_t>(kk * 2048), 8192u);
      v3_mma_ss_n64_acc<TA, TB>(acc, da, db);
    }
    wg_commit();
  }
}

// Sanitize dead k indices in a loaded SMEM stage. Both consumer WGs MUST enter
// when km != ~0ULL (even when hm && wg_id == 1) so named_sync(1, 256) matches!
template <int TA, int TB>
__device__ __forceinline__ void v3_sanitize_stage(
    uint8_t* stg_ptr, uint64_t km, int wg_id, int w_tid, bool hm, int npb) {
  fence_proxy_async();
  if (!hm || wg_id == 0) {
    sanitize_k_panel_swz128<TA == 1>(stg_ptr + static_cast<uint32_t>(wg_id * 8192), km, w_tid);
  }
  if (npb == 1) {
    if (wg_id == 0) sanitize_k_panel_swz128<TB == 1>(stg_ptr + 16384u, km, w_tid);
  } else if (npb == 2) {
    sanitize_k_panel_swz128<TB == 1>(stg_ptr + 16384u + static_cast<uint32_t>(wg_id * 8192), km, w_tid);
  } else {
    sanitize_k_panel_swz128<TB == 1>(stg_ptr + 16384u + static_cast<uint32_t>(wg_id * 16384), km, w_tid);
    sanitize_k_panel_swz128<TB == 1>(stg_ptr + 24576u + static_cast<uint32_t>(wg_id * 16384), km, w_tid);
  }
  fence_proxy_async();
  named_sync(1, 256);
}

template <bool HAS_MASK, bool HAS_SCALE, bool STORE_EF, int WAIT_N>
__device__ __forceinline__ void v3_store_epi_64x64_wg(
    const CUtensorMap* map_out, uint32_t s_epi_wg,
    float (&acc)[32], float out_scale, const uint32_t* sM, int L,
    int wg_id, int w_tid, int m0, int n0, int ch, bool need_wait_prev, bool any_dead_rt) {
  const int wiw = (w_tid >> 5) & 3;
  const int lane = w_tid & 31;
  const int g8 = lane >> 2;
  const int t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int lcol8 = lane >> 4;
  if (need_wait_prev) {
    if (w_tid == 0) bulk_wait_read<WAIT_N>();
    named_sync(2 + wg_id, 128);
  }
  uint64_t rmask = ~0ULL, cm0 = ~0ULL;
  uint32_t r0_all = 0xFFFFFFFFu, r1_all = 0xFFFFFFFFu;
  if constexpr (HAS_MASK) {
    if (any_dead_rt) {
      rmask = mask64_at(sM, m0 + wg_id * 64);
      cm0 = mask64_at(sM, n0);
      const int rl0 = 16 * wiw + g8;
      r0_all = ((rmask >> rl0) & 1ULL) ? 0xFFFFFFFFu : 0u;
      r1_all = ((rmask >> (rl0 + 8)) & 1ULL) ? 0xFFFFFFFFu : 0u;
    }
  }
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    float v0 = acc[8 * kq + 0], v1 = acc[8 * kq + 1], v2 = acc[8 * kq + 2], v3 = acc[8 * kq + 3];
    float v4 = acc[8 * kq + 4], v5 = acc[8 * kq + 5], v6 = acc[8 * kq + 6], v7 = acc[8 * kq + 7];
    if constexpr (HAS_SCALE) {
      v0 *= out_scale; v1 *= out_scale; v2 *= out_scale; v3 *= out_scale;
      v4 *= out_scale; v5 *= out_scale; v6 *= out_scale; v7 *= out_scale;
    }
    uint32_t p0 = pack2(v0, v1);
    uint32_t p1 = pack2(v2, v3);
    uint32_t p2 = pack2(v4, v5);
    uint32_t p3 = pack2(v6, v7);
    if constexpr (HAS_MASK) {
      if (any_dead_rt) {
        const int cb = 16 * kq + 2 * t4;
        const uint32_t cl0 = (((cm0 >> cb) & 1ULL) ? 0x0000FFFFu : 0u) |
                             (((cm0 >> (cb + 1)) & 1ULL) ? 0xFFFF0000u : 0u);
        const uint32_t cl1 = (((cm0 >> (cb + 8)) & 1ULL) ? 0x0000FFFFu : 0u) |
                             (((cm0 >> (cb + 9)) & 1ULL) ? 0xFFFF0000u : 0u);
        p0 &= (r0_all & cl0);
        p1 &= (r1_all & cl0);
        p2 &= (r0_all & cl1);
        p3 &= (r1_all & cl1);
      }
    }
    stsm_x4(s_epi_wg + swz128(static_cast<uint32_t>(lrow), static_cast<uint32_t>((2 * kq + lcol8) * 16)),
            p0, p1, p2, p3);
  }
  fence_proxy_async();
  named_sync(2 + wg_id, 128);
  if (w_tid == 0) {
    const int row0 = m0 + wg_id * 64;
    if (row0 < L && n0 < L) {
      store_3d_pol<STORE_EF>(map_out, s_epi_wg, n0, row0, ch);
    }
    bulk_commit();
  }
}

template <bool STORE_EF, int WAIT_N>
__device__ __forceinline__ void v3_store_zero_64x64_wg(
    const CUtensorMap* map_out, uint8_t* raw, uint32_t s_base, uint32_t s_epi_wg,
    int L, int wg_id, int w_tid, int m0, int n0, int ch, bool need_wait_prev) {
  if (need_wait_prev) {
    if (w_tid == 0) bulk_wait_read<WAIT_N>();
    named_sync(2 + wg_id, 128);
  }
  uint4* p = reinterpret_cast<uint4*>(raw + (s_epi_wg - s_base));
#pragma unroll
  for (int i = w_tid; i < 512; i += 128) p[i] = make_uint4(0u, 0u, 0u, 0u);
  fence_proxy_async();
  named_sync(2 + wg_id, 128);
  if (w_tid == 0) {
    const int row0 = m0 + wg_id * 64;
    if (row0 < L && n0 < L) {
      store_3d_pol<STORE_EF>(map_out, s_epi_wg, n0, row0, ch);
    }
    bulk_commit();
  }
}

template <int TA, int TB, int BN, int ST, int DB_EPI, bool HAS_MASK, bool HAS_SCALE, bool STORE_EF,
          bool HALF_M, bool HALF_N, bool QN_128>
__device__ __forceinline__ void v3_consumer_tile(
    const CUtensorMap* map_out, uint8_t* raw, uint32_t s_base, uint32_t meta_off,
    const uint32_t* sM, uint32_t k_dead_mask, bool any_dead_rt,
    int L, int ks_tot, float out_scale, int wg_id, int w_tid, int m0, int n0, int ch,
    PipeState& cons, int& epi_idx, bool& epi_primed) {
  static_assert(!(BN == 256 && QN_128), "No QN on BN=256 to guarantee 0 B spills / 0 C7512");
  using Cfg = WsCfg<BN, ST, DB_EPI>;
  constexpr int NP_B = BN / 64;
  constexpr uint32_t STG = static_cast<uint32_t>((2 + NP_B) * 8192);
  constexpr int WAIT_N = (DB_EPI > 1) ? 1 : 0;
  const uint32_t s_ab = s_base;
  const uint32_t s_epi_base = s_base + Cfg::AB_BYTES;
  const uint32_t bar_full = s_base + meta_off;
  const uint32_t bar_empty = bar_full + 8u * ST;
  const bool hm = HALF_M && (m0 + 64 >= L);
  const bool half_n = HALF_N && (BN == 256) && (n0 + 128 >= L);
  const bool qn1 = QN_128 && (BN == 128) && (n0 + 64 >= L);
  const int npb = (BN == 256) ? (half_n ? 2 : 4) : (qn1 ? 1 : 2);
  const uint32_t ep0 = s_epi_base +
      static_cast<uint32_t>((BN == 128 && DB_EPI > 1 ? epi_idx : 0) * 32768 + wg_id * 16384);

  if constexpr (HAS_MASK) {
    if (any_dead_rt) {
      const bool row_live = any_live_real_64(sM, m0, L) || (!hm && any_live_real_64(sM, m0 + 64, L));
      bool col_live = any_live_real_64(sM, n0, L);
      if (npb >= 2) col_live = col_live || any_live_real_64(sM, n0 + 64, L);
      if (npb == 4) col_live = col_live || any_live_real_64(sM, n0 + 128, L) || any_live_real_64(sM, n0 + 192, L);
      if (!row_live || !col_live) {
        if (hm && wg_id == 1) {
          if constexpr (DB_EPI > 1) {
            if (w_tid == 0) { bulk_commit(); if constexpr (BN == 256) bulk_commit(); }
          }
        } else if (qn1) {
          v3_store_zero_64x64_wg<STORE_EF, WAIT_N>(map_out, raw, s_base, ep0, L, wg_id, w_tid, m0, n0, ch, epi_primed);
        } else {
          store_zero_64x128_wg<STORE_EF, WAIT_N>(map_out, raw, s_base, ep0, L, wg_id, w_tid, m0, n0, ch, epi_primed);
          if constexpr (BN == 256) {
            if (!half_n && n0 + 128 < L) {
              const uint32_t ep1 = (DB_EPI > 1) ? (ep0 + 32768u) : ep0;
              store_zero_64x128_wg<STORE_EF, WAIT_N>(map_out, raw, s_base, ep1, L, wg_id, w_tid, m0, n0 + 128, ch, (DB_EPI == 1) ? true : epi_primed);
            } else if constexpr (DB_EPI > 1) {
              if (w_tid == 0) bulk_commit();
            }
          }
        }
        if constexpr (BN == 128 && DB_EPI > 1) epi_idx ^= 1;
        epi_primed = true;
        return;
      }
    }
  }

  // Idle second M warpgroup on tail row tiles: must still drain bar_full, participate in
  // dead-k named_sync(1, 256), arrive on bar_empty, and keep DB_EPI>1 bulk_commit balanced.
  if (hm && wg_id == 1) {
    int prev_s = -1;
#pragma unroll 1
    for (int k = 0; k < ks_tot; ++k) {
      const int k0 = k * 64;
      if constexpr (HAS_MASK) {
        if (any_dead_rt && !any_live_real_64(sM, k0, L)) continue;
      }
      const int s = cons.stage;
      wait_bar(bar_full + 8u * static_cast<uint32_t>(s), cons.phase);
      // Ensure all 4 idle warps observe bar_full completion before w_tid==0 releases
      // bar_empty (avoids mbarrier parity wraparound deadlock when a warp is delayed).
      named_sync(2 + wg_id, 128);
      if constexpr (HAS_MASK) {
        if (any_dead_rt && ((k_dead_mask & (1u << k)) != 0u)) {
          const uint64_t km = mask64_at(sM, k0);
          if (km != ~0ULL) {
            v3_sanitize_stage<TA, TB>(raw + static_cast<uint32_t>(s) * STG, km, wg_id, w_tid, true, npb);
          }
        }
      }
      if (prev_s >= 0 && w_tid == 0) arrive(bar_empty + 8u * static_cast<uint32_t>(prev_s));
      prev_s = s;
      cons.template advance<ST>();
    }
    if (prev_s >= 0 && w_tid == 0) arrive(bar_empty + 8u * static_cast<uint32_t>(prev_s));
    if constexpr (DB_EPI > 1) {
      if (w_tid == 0) { bulk_commit(); if constexpr (BN == 256) bulk_commit(); }
    }
    if constexpr (BN == 128 && DB_EPI > 1) epi_idx ^= 1;
    epi_primed = true;
    return;
  }

  // Exact mirror of trimul_sm90a_k2_tma.cuh consumer_run_tile (0 B spills, 0 C7518!).
  float acc0[64];
  float acc1[BN == 256 ? 64 : 1];
  bool first_acc = true;
  int prev_s = -1;

  auto run_k_body = [&](bool check_k_dead) {
#pragma unroll 1
    for (int k = 0; k < ks_tot; ++k) {
      const int k0 = k * 64;
      if (check_k_dead && !any_live_real_64(sM, k0, L)) continue;
      const int s = cons.stage;
      const uint32_t p = cons.phase;
      wait_bar(bar_full + 8u * static_cast<uint32_t>(s), p);
      const uint32_t stg_off = s_ab + static_cast<uint32_t>(s) * STG;
      if (check_k_dead && ((k_dead_mask & (1u << k)) != 0u)) {
        const uint64_t km = mask64_at(sM, k0);
        if (km != ~0ULL) {
          v3_sanitize_stage<TA, TB>(raw + static_cast<uint32_t>(s) * STG, km, wg_id, w_tid, hm, npb);
        }
      }
      if constexpr (BN == 128) {
        issue_wgmma_128_k64<TA, TB>(acc0, stg_off + static_cast<uint32_t>(wg_id * 8192), stg_off + 16384u, first_acc);
      } else if (half_n) {
        issue_wgmma_128_k64<TA, TB>(acc0, stg_off + static_cast<uint32_t>(wg_id * 8192), stg_off + 16384u, first_acc);
      } else {
        issue_wgmma_256_k64<TA, TB>(acc0, acc1, stg_off + static_cast<uint32_t>(wg_id * 8192), stg_off + 16384u, first_acc);
      }
      first_acc = false;
      wg_wait<1>();
      if (prev_s >= 0 && w_tid == 0) arrive(bar_empty + 8u * static_cast<uint32_t>(prev_s));
      prev_s = s;
      cons.template advance<ST>();
    }
  };

  if constexpr (BN == 128 && QN_128) {
    if (qn1) {
      float accq[32];
      auto run_q_body = [&](bool check_k_dead) {
#pragma unroll 1
        for (int k = 0; k < ks_tot; ++k) {
          const int k0 = k * 64;
          if (check_k_dead && !any_live_real_64(sM, k0, L)) continue;
          const int s = cons.stage;
          wait_bar(bar_full + 8u * static_cast<uint32_t>(s), cons.phase);
          const uint32_t stg_off = s_ab + static_cast<uint32_t>(s) * STG;
          if (check_k_dead && ((k_dead_mask & (1u << k)) != 0u)) {
            const uint64_t km = mask64_at(sM, k0);
            if (km != ~0ULL) {
              v3_sanitize_stage<TA, TB>(raw + static_cast<uint32_t>(s) * STG, km, wg_id, w_tid, hm, 1);
            }
          }
          v3_issue_wgmma_n64_k64<TA, TB>(accq, stg_off + static_cast<uint32_t>(wg_id * 8192), stg_off + 16384u, first_acc);
          first_acc = false;
          wg_wait<1>();
          if (prev_s >= 0 && w_tid == 0) arrive(bar_empty + 8u * static_cast<uint32_t>(prev_s));
          prev_s = s;
          cons.template advance<ST>();
        }
      };
      if constexpr (HAS_MASK) { if (any_dead_rt) run_q_body(true); else run_q_body(false); }
      else { run_q_body(false); }
      if (prev_s >= 0) {
        wg_wait<0>();
        if (w_tid == 0) arrive(bar_empty + 8u * static_cast<uint32_t>(prev_s));
        fence_regs(accq);
        v3_store_epi_64x64_wg<HAS_MASK, HAS_SCALE, STORE_EF, WAIT_N>(
            map_out, ep0, accq, out_scale, sM, L, wg_id, w_tid, m0, n0, ch, epi_primed, any_dead_rt);
      } else {
        v3_store_zero_64x64_wg<STORE_EF, WAIT_N>(map_out, raw, s_base, ep0, L, wg_id, w_tid, m0, n0, ch, epi_primed);
      }
      if constexpr (DB_EPI > 1) epi_idx ^= 1;
      epi_primed = true;
      return;
    }
  }

  if constexpr (HAS_MASK) {
    if (any_dead_rt) run_k_body(true);
    else run_k_body(false);
  } else {
    run_k_body(false);
  }

  if (prev_s >= 0) {
    wg_wait<0>();
    if (w_tid == 0) arrive(bar_empty + 8u * static_cast<uint32_t>(prev_s));
    fence_regs(acc0);
    store_epi_64x128_wg<HAS_MASK, HAS_SCALE, STORE_EF, WAIT_N>(
        map_out, ep0, acc0, out_scale, sM, L, wg_id, w_tid, m0, n0, ch, epi_primed, any_dead_rt);
    if constexpr (BN == 256) {
      if (!half_n && n0 + 128 < L) {
        fence_regs(acc1);
        const uint32_t ep1 = (DB_EPI > 1) ? (ep0 + 32768u) : ep0;
        store_epi_64x128_wg<HAS_MASK, HAS_SCALE, STORE_EF, WAIT_N>(
            map_out, ep1, acc1, out_scale, sM, L, wg_id, w_tid, m0, n0 + 128, ch, (DB_EPI == 1) ? true : epi_primed, any_dead_rt);
      } else if constexpr (DB_EPI > 1) {
        if (w_tid == 0) bulk_commit();
      }
    }
  } else {
    store_zero_64x128_wg<STORE_EF, WAIT_N>(map_out, raw, s_base, ep0, L, wg_id, w_tid, m0, n0, ch, epi_primed);
    if constexpr (BN == 256) {
      if (!half_n && n0 + 128 < L) {
        const uint32_t ep1 = (DB_EPI > 1) ? (ep0 + 32768u) : ep0;
        store_zero_64x128_wg<STORE_EF, WAIT_N>(map_out, raw, s_base, ep1, L, wg_id, w_tid, m0, n0 + 128, ch, (DB_EPI == 1) ? true : epi_primed);
      } else if constexpr (DB_EPI > 1) {
        if (w_tid == 0) bulk_commit();
      }
    }
  }
  if constexpr (BN == 128 && DB_EPI > 1) epi_idx ^= 1;
  epi_primed = true;
}

template <int TA, int TB, int BN, int ST, int POL_A, int POL_B, bool HAS_MASK,
          bool HALF_M, bool HALF_N, bool QN_128>
__device__ __forceinline__ void v3_producer_tile(
    const CUtensorMap* map_a, const CUtensorMap* map_b,
    uint32_t s_ab, uint32_t bar_full, uint32_t bar_empty,
    const uint32_t* sM, bool any_dead_rt, int L, int ks_tot, int m0, int n0, int ch,
    PipeState& prod) {
  constexpr int NP_B = BN / 64;
  constexpr uint32_t STG = static_cast<uint32_t>((2 + NP_B) * 8192);
  const bool hm = HALF_M && (m0 + 64 >= L);
  const int npb = (BN == 256)
      ? ((HALF_N && (n0 + 128 >= L)) ? 2 : 4)
      : ((QN_128 && (n0 + 64 >= L)) ? 1 : 2);
  if constexpr (HAS_MASK) {
    if (any_dead_rt) {
      const bool row_live = any_live_real_64(sM, m0, L) || (!hm && any_live_real_64(sM, m0 + 64, L));
      bool col_live = any_live_real_64(sM, n0, L);
      if (npb >= 2) col_live = col_live || any_live_real_64(sM, n0 + 64, L);
      if (npb == 4) col_live = col_live || any_live_real_64(sM, n0 + 128, L) || any_live_real_64(sM, n0 + 192, L);
      if (!row_live || !col_live) return;
    }
  }
#pragma unroll 1
  for (int k = 0; k < ks_tot; ++k) {
    const int k0 = k * 64;
    if constexpr (HAS_MASK) {
      if (any_dead_rt && !any_live_real_64(sM, k0, L)) continue;
    }
    const int s = prod.stage;
    wait_bar(bar_empty + 8u * static_cast<uint32_t>(s), prod.phase);
    const uint32_t sb = s_ab + static_cast<uint32_t>(s) * STG;
    const uint32_t bf = bar_full + 8u * static_cast<uint32_t>(s);
    expect_tx(bf, static_cast<uint32_t>((hm ? 1 : 2) + npb) * 8192u);
    if constexpr (TA == 0) {
      load_3d_pol<POL_A>(map_a, sb, bf, k0, m0, ch);
      if (!hm) load_3d_pol<POL_A>(map_a, sb + 8192u, bf, k0, m0 + 64, ch);
    } else {
      load_3d_pol<POL_A>(map_a, sb, bf, m0, k0, ch);
      if (!hm) load_3d_pol<POL_A>(map_a, sb + 8192u, bf, m0 + 64, k0, ch);
    }
    for (int p = 0; p < npb; ++p) {
      const uint32_t dst = sb + 16384u + static_cast<uint32_t>(p * 8192);
      if constexpr (TB == 0) load_3d_pol<POL_B>(map_b, dst, bf, k0, n0 + p * 64, ch);
      else load_3d_pol<POL_B>(map_b, dst, bf, n0 + p * 64, k0, ch);
    }
    prod.template advance<ST>();
  }
}

#endif  // __CUDA_ARCH__ == 900

// ---------------------------------------------------------------------------
// Kernel 1 (V3): K2 Forward with HALF_M + HALF_N (BN=256) / QN_128 (BN=128)
// ---------------------------------------------------------------------------
template <int TA, int TB, int BN, int ST, int DB_EPI, bool HAS_MASK, bool HAS_SCALE, bool STORE_EF,
          int SCHED, bool HALF_M, bool HALF_N, bool QN_128>
__global__ void __launch_bounds__(384)
tm_k2_tma_ws_fwd_v3(
    int L, int mt, int nt, int ntiles, float out_scale,
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b,
    const __grid_constant__ CUtensorMap map_out,
    const uint8_t* __restrict__ mask_u8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using Cfg = WsCfg<BN, ST, DB_EPI>;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t s_base = sa(raw), s_ab = s_base, s_epi = s_base + Cfg::AB_BYTES;
  const uint32_t bar_full = s_base + Cfg::META_OFF, bar_empty = bar_full + 8u * ST;
  uint32_t* sM = reinterpret_cast<uint32_t*>(raw + Cfg::MASK_OFF);
  uint32_t* sKDead = sM + 64, *sAnyDead = sM + 65;
  const int tid = static_cast<int>(threadIdx.x), wg = tid >> 7, w_tid = tid & 127;
  const int ks_tot = (L + 63) >> 6, mn = mt * nt;

  if (tid == 0) {
    uint64_t* bf_p = reinterpret_cast<uint64_t*>(raw + Cfg::META_OFF);
    uint64_t* be_p = bf_p + ST;
#pragma unroll
    for (int s = 0; s < ST; ++s) { bar_init(bf_p + s, 1u); bar_init(be_p + s, 2u); }
    bar_init_fence();
  }
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (HAS_MASK) {
    if (mask_u8 != nullptr) init_mask_2048_pad1(sM, sKDead, sAnyDead, L, mask_u8, tid);
    else if (tid == 0) { *sKDead = 0u; *sAnyDead = 0u; }
  }
  __syncthreads();
  const uint32_t k_dead_mask = HAS_MASK ? *sKDead : 0u;
  const bool any_dead_rt = HAS_MASK && (*sAnyDead != 0u);

  auto decode = [&](int idx, int& ch, int& m0, int& n0) {
    ch = idx / mn;
    const int slot = idx - ch * mn;
    int ti = 0, tj = 0;
    if constexpr (SCHED == 4) {
      tj = slot / mt;
      ti = slot - tj * mt;
    } else if constexpr (SCHED == 5) {
      tj = slot / mt;
      const int ri = slot - tj * mt;
      ti = ((tj & 1) != 0) ? (mt - 1 - ri) : ri;
    } else {
      ti = slot / nt;
      tj = slot - ti * nt;
    }
    m0 = ti * 128;
    n0 = tj * BN;
  };

  if (wg == 0) {
    reg_dealloc<40>();
    if (w_tid == 0) {
      prefetch_map(&map_a); prefetch_map(&map_b);
      PipeState prod{0, 1u};
#pragma unroll 1
      for (int idx = static_cast<int>(blockIdx.x); idx < ntiles; idx += static_cast<int>(gridDim.x)) {
        int ch = 0, m0 = 0, n0 = 0;
        decode(idx, ch, m0, n0);
        v3_producer_tile<TA, TB, BN, ST, 0, 0, HAS_MASK, HALF_M, HALF_N, QN_128>(
            &map_a, &map_b, s_ab, bar_full, bar_empty, sM, any_dead_rt, L, ks_tot, m0, n0, ch, prod);
      }
    }
    return;
  }

  reg_alloc<232>();
  const int wg_id = wg - 1;
  PipeState cons{0, 0u};
  int epi_idx = 0;
  bool epi_primed = false;
#pragma unroll 1
  for (int idx = static_cast<int>(blockIdx.x); idx < ntiles; idx += static_cast<int>(gridDim.x)) {
    int ch = 0, m0 = 0, n0 = 0;
    decode(idx, ch, m0, n0);
    v3_consumer_tile<TA, TB, BN, ST, DB_EPI, HAS_MASK, HAS_SCALE, STORE_EF, HALF_M, HALF_N, QN_128>(
        &map_out, raw, s_base, Cfg::META_OFF,
        sM, k_dead_mask, any_dead_rt, L, ks_tot, out_scale, wg_id, w_tid, m0, n0, ch, cons, epi_idx, epi_primed);
  }
  if (epi_primed && w_tid == 0) bulk_wait_read<0>();
  if (tid == 128) tc2::trunk::l2_pdl::pdl_launch_dependents();
#else
  (void)L; (void)mt; (void)nt; (void)ntiles; (void)out_scale;
  (void)map_a; (void)map_b; (void)map_out; (void)mask_u8;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2 (V3): B2 Joint dA+dB with HALF_M + HALF_N (BN=256) / QN_128 (BN=128)
//   SCHED == 4: ch outer, is_db mid, col-major
//   SCHED == 5: ch outer, is_db mid, snaked col-major
//   SCHED == 6: ch outer, col-major tile, is_db innermost (dA/dB of same tile)
// ---------------------------------------------------------------------------
template <bool OUTGOING, int BN, int ST, int DB_EPI, bool HAS_MASK, bool HAS_SCALE, bool STORE_EF,
          int SCHED, bool HALF_M, bool HALF_N, bool QN_128>
__global__ void __launch_bounds__(384)
tm_b2_tma_ws_joint_dadb_v3(
    int L, int mt, int nt, int ntotal, float out_scale,
    const __grid_constant__ CUtensorMap map_dt,
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b,
    const __grid_constant__ CUtensorMap map_da,
    const __grid_constant__ CUtensorMap map_db,
    const uint8_t* __restrict__ mask_u8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using Cfg = WsCfg<BN, ST, DB_EPI>;
  constexpr int TA0 = 0, TB0 = OUTGOING ? 1 : 0;
  constexpr int TA1 = OUTGOING ? 1 : 0, TB1 = 1;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t s_base = sa(raw), s_ab = s_base, s_epi = s_base + Cfg::AB_BYTES;
  const uint32_t bar_full = s_base + Cfg::META_OFF, bar_empty = bar_full + 8u * ST;
  uint32_t* sM = reinterpret_cast<uint32_t*>(raw + Cfg::MASK_OFF);
  uint32_t* sKDead = sM + 64, *sAnyDead = sM + 65;
  const int tid = static_cast<int>(threadIdx.x), wg = tid >> 7, w_tid = tid & 127;
  const int ks_tot = (L + 63) >> 6, mn = mt * nt;

  if (tid == 0) {
    uint64_t* bf_p = reinterpret_cast<uint64_t*>(raw + Cfg::META_OFF);
    uint64_t* be_p = bf_p + ST;
#pragma unroll
    for (int s = 0; s < ST; ++s) { bar_init(bf_p + s, 1u); bar_init(be_p + s, 2u); }
    bar_init_fence();
  }
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (HAS_MASK) {
    if (mask_u8 != nullptr) init_mask_2048_pad1(sM, sKDead, sAnyDead, L, mask_u8, tid);
    else if (tid == 0) { *sKDead = 0u; *sAnyDead = 0u; }
  }
  __syncthreads();
  const uint32_t k_dead_mask = HAS_MASK ? *sKDead : 0u;
  const bool any_dead_rt = HAS_MASK && (*sAnyDead != 0u);

  auto decode = [&](int idx, int& ch, int& is_db, int& m0, int& n0) {
    if constexpr (SCHED == 6) {
      const int tp = idx >> 1;
      is_db = idx & 1;
      ch = tp / mn;
      const int slot = tp - ch * mn;
      const int tj = slot / mt;
      const int ti = slot - tj * mt;
      m0 = ti * 128;
      n0 = tj * BN;
    } else {
      const int cp = idx / mn;
      const int slot = idx - cp * mn;
      ch = cp >> 1;
      is_db = cp & 1;
      const int tj = slot / mt;
      const int ri = slot - tj * mt;
      const int ti = (SCHED == 5 && (tj & 1) != 0) ? (mt - 1 - ri) : ri;
      m0 = ti * 128;
      n0 = tj * BN;
    }
  };

  if (wg == 0) {
    reg_dealloc<40>();
    if (w_tid == 0) {
      prefetch_map(&map_dt); prefetch_map(&map_a); prefetch_map(&map_b);
      PipeState prod{0, 1u};
#pragma unroll 1
      for (int idx = static_cast<int>(blockIdx.x); idx < ntotal; idx += static_cast<int>(gridDim.x)) {
        int ch = 0, is_db = 0, m0 = 0, n0 = 0;
        decode(idx, ch, is_db, m0, n0);
        if (ch >= kC) continue;
        if (!is_db) {
          if constexpr (OUTGOING) {
            v3_producer_tile<TA0, TB0, BN, ST, 0, 0, HAS_MASK, HALF_M, HALF_N, QN_128>(
                &map_dt, &map_b, s_ab, bar_full, bar_empty, sM, any_dead_rt, L, ks_tot, m0, n0, ch, prod);
          } else {
            v3_producer_tile<TA0, TB0, BN, ST, 0, 0, HAS_MASK, HALF_M, HALF_N, QN_128>(
                &map_b, &map_dt, s_ab, bar_full, bar_empty, sM, any_dead_rt, L, ks_tot, m0, n0, ch, prod);
          }
        } else {
          if constexpr (OUTGOING) {
            v3_producer_tile<TA1, TB1, BN, ST, 0, 0, HAS_MASK, HALF_M, HALF_N, QN_128>(
                &map_dt, &map_a, s_ab, bar_full, bar_empty, sM, any_dead_rt, L, ks_tot, m0, n0, ch, prod);
          } else {
            v3_producer_tile<TA1, TB1, BN, ST, 0, 0, HAS_MASK, HALF_M, HALF_N, QN_128>(
                &map_a, &map_dt, s_ab, bar_full, bar_empty, sM, any_dead_rt, L, ks_tot, m0, n0, ch, prod);
          }
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int wg_id = wg - 1;
  PipeState cons{0, 0u};
  int epi_idx = 0;
  bool epi_primed = false;
#pragma unroll 1
  for (int idx = static_cast<int>(blockIdx.x); idx < ntotal; idx += static_cast<int>(gridDim.x)) {
    int ch = 0, is_db = 0, m0 = 0, n0 = 0;
    decode(idx, ch, is_db, m0, n0);
    if (ch >= kC) continue;
    if (!is_db) {
      v3_consumer_tile<TA0, TB0, BN, ST, DB_EPI, HAS_MASK, HAS_SCALE, STORE_EF, HALF_M, HALF_N, QN_128>(
          &map_da, raw, s_base, Cfg::META_OFF,
          sM, k_dead_mask, any_dead_rt, L, ks_tot, out_scale, wg_id, w_tid, m0, n0, ch, cons, epi_idx, epi_primed);
    } else {
      v3_consumer_tile<TA1, TB1, BN, ST, DB_EPI, HAS_MASK, HAS_SCALE, STORE_EF, HALF_M, HALF_N, QN_128>(
          &map_db, raw, s_base, Cfg::META_OFF,
          sM, k_dead_mask, any_dead_rt, L, ks_tot, out_scale, wg_id, w_tid, m0, n0, ch, cons, epi_idx, epi_primed);
    }
  }
  if (epi_primed && w_tid == 0) bulk_wait_read<0>();
  if (tid == 128) tc2::trunk::l2_pdl::pdl_launch_dependents();
#else
  (void)L; (void)mt; (void)nt; (void)ntotal; (void)out_scale;
  (void)map_dt; (void)map_a; (void)map_b; (void)map_da; (void)map_db; (void)mask_u8;
#endif
}

}  // namespace tc2_tm_k2_tma_sm90
