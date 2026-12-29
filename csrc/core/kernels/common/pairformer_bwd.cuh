// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Differentiable frozen-weight Pairformer backward API (Wave 3):
//   - Graded boundary-only (T0_BOUNDARY) & selective checkpoint (T1_SELECTIVE)
//     256B-aligned tape planner (compatible with Wave 14-4 CUDA VMM external tape pool)
//   - Frozen-weight sublayer adjoints (dS_in, dZ_in only; zero weight gradients):
//       1) pf_trimul_bwd_launch            (C_z, C_mid in {64,128,256}, Out/In, SWAP_AB, LN/RMS)
//       2) pf_trans_swiglu_bwd_launch      (C in {64,128,256,384,768,1024}, SwiGLU/ReLU, AdaLN)
//       3) pf_triattn_bwd_zero_atomic_launch (zero floating-point atomics, deterministic, O_res)
//       4) pf_single_apb_bwd_launch        (dS_in + dZ_in pair-bias gradient, B >= 1, AdaLN)
//
// Zero device heap allocation, zero host device sync, zero environment lookups,
// zero floating-point atomics anywhere in execution paths.
#pragma once

#include <atomic>
#include <cstdint>
#include <limits>

#if defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)
#define AFM_PF_BWD_HAS_CUDA 1
#elif defined(__CUDACC__)
#define AFM_PF_BWD_HAS_CUDA 1
#else
#define AFM_PF_BWD_HAS_CUDA 0
#undef TC2_HAS_CUDA
#endif

#include "../../abi/afm_pairformer_v2_api.h"
#include "../../abi/afm_pf_grad_v1.h"

#if AFM_PF_BWD_HAS_CUDA
#include "pair_swiglu.cuh"
#include "single_apb.cuh"
#include "trimul_c256.cuh"
#endif

namespace ariax_formers::pf {

// Graded backward tape tier selector.
enum PfBwdTapeGrade : uint32_t {
  PF_BWD_TAPE_T0_BOUNDARY = 0u,  // Minimal VRAM: z_in[block] + optional s_in[block] only.
  PF_BWD_TAPE_T1_SELECTIVE = 1u  // Zero/partial recompute: adds sublayer boundaries + LSE (+ O_res).
};

// Stateless VRAM-budgeted graded-keep tier bitmask (increasing cost / decreasing ms-per-GiB).
enum PfBwdTapeTierFlags : uint32_t {
  PF_BWD_TAPE_TIER_NONE = 0u,
  PF_BWD_TAPE_T1_OLSE   = 1u << 0,  // Tier 1A: SingleAPB (O+LSE+bias) + TriAttn (O+LSE) all N blocks.
  PF_BWD_TAPE_T1_TCLL   = 1u << 1,  // Tier 1B: TriMul T_cll (out+in) all N blocks.
  PF_BWD_TAPE_T2_FULL   = 1u << 2   // Tier 2: Trailing k_full_blocks [N-k, N) full sublayer save.
};

// Pure C++ overflow-checked 64-bit arithmetic helpers (zero CUDA dependency).
namespace bwd_detail {

inline constexpr uint64_t kAlign = static_cast<uint64_t>(AFM_PF_ALIGN);
inline constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
inline constexpr uint64_t kTransChunkTokens = 32768ULL;

inline constexpr bool chk_add(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out || b > kMaxU64 - a) return false;
  *out = a + b;
  return true;
}

inline constexpr bool chk_mul(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (!out) return false;
  if (a == 0ULL || b == 0ULL) {
    *out = 0ULL;
    return true;
  }
  if (a > kMaxU64 / b) return false;
  *out = a * b;
  return true;
}

inline constexpr bool chk_mul3(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) noexcept {
  uint64_t tmp = 0ULL;
  return chk_mul(a, b, &tmp) && chk_mul(tmp, c, out);
}

inline constexpr bool chk_mul4(
    uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t* out) noexcept {
  uint64_t tmp = 0ULL;
  return chk_mul3(a, b, c, &tmp) && chk_mul(tmp, d, out);
}

inline constexpr bool chk_align256(uint64_t v, uint64_t* out) noexcept {
  if (!out) return false;
  const uint64_t rem = v & (kAlign - 1ULL);
  return rem == 0ULL ? ((*out = v), true) : chk_add(v, kAlign - rem, out);
}

inline constexpr bool chk_alloc(uint64_t* cur, uint64_t bytes, uint64_t* out_off) noexcept {
  if (!cur || !out_off) return false;
  if (bytes == 0ULL) {
    *out_off = 0ULL;
    return true;
  }
  uint64_t aligned = 0ULL;
  if (!chk_align256(*cur, &aligned)) return false;
  *out_off = aligned;
  uint64_t next = 0ULL;
  if (!chk_add(aligned, bytes, &next) || !chk_align256(next, cur)) return false;
  return true;
}

inline constexpr uint64_t fnv1a_step(uint64_t h, uint64_t v) noexcept {
  for (int i = 0; i < 8; ++i) {
    h ^= (v >> (i * 8)) & 0xffULL;
    h *= 1099511628211ULL;
  }
  return h;
}

inline constexpr uint64_t align256_or_zero(uint64_t v) noexcept {
  uint64_t out = 0ULL;
  return chk_align256(v, &out) ? out : 0ULL;
}

}  // namespace bwd_detail

// Caller specification for pf_bwd_plan_tape.
struct PfBwdTapeConfig {
  uint32_t num_blocks = 0u;
  uint32_t L = 0u;
  uint32_t C_z = 0u;
  uint32_t C_z_mid = 0u;
  uint32_t C_s = 0u;
  uint32_t H_tri = 0u;
  uint32_t D_tri = 0u;
  uint32_t H_s = 0u;
  uint8_t has_tm = 0u;
  uint8_t has_ta = 0u;
  uint8_t has_single = 0u;
  uint8_t save_s_in = 0u;   // Save s_in[block] (BF16 [L, C_s]) when has_single && C_s > 0.
  uint8_t save_o_res = 0u;  // In T1, also save BF16 O_res = bf16(O_fp32 - O_bf16) for TriAttn.
  uint8_t save_apb_bias = 1u;  // Graded T1A: allocate SingleAPB cached pair bias [H_s, L, L].
  uint8_t _pad[2] = {};
  uint64_t vram_budget_bytes = 0ULL;  // 0 = minimal T0_BOUNDARY; >0 = selective T1 up to budget.
  uint32_t D_s = 0u;        // Optional SingleAPB head dim (enables apb_o sizing in graded mode).
  uint8_t graded_tiers = 0u;   // 0 = legacy T0/T1 planner; 1 = stateless T0->T1A->T1B->T2 planner.
  uint8_t save_ta_olse = 1u;   // Graded T1A: allocate TriAttn O+LSE[+O_res] iff producer/consumer wired.
  uint8_t save_apb_olse = 1u;  // Graded T1A: allocate SingleAPB pre-gate O+LSE iff producer wired.
  uint8_t save_tm_tcll = 1u;   // Graded T1B: allocate TriMul T_cll iff route saves & consumes T_cll.
};

// Per-block 256B-aligned offsets relative to tape_base (0 means absent/recomputed).
struct PfBwdBlockTapeOffsets {
  uint8_t is_t1 = 0u;
  uint8_t _pad[7] = {};
  uint64_t base_off = 0ULL;
  uint64_t total_bytes = 0ULL;
  uint64_t z_in = 0ULL;            // [L, L, C_z] BF16 (always saved in T0 and T1).
  uint64_t s_in = 0ULL;            // [L, C_s] BF16 (saved iff save_s_in && has_single && C_s > 0).
  uint64_t z_post_tm_out = 0ULL;   // [L, L, C_z] BF16 (T1/T2 && has_tm).
  uint64_t z_post_tm_in = 0ULL;    // [L, L, C_z] BF16 (T1/T2 && has_tm).
  uint64_t z_post_ta_start = 0ULL; // [L, L, C_z] BF16 (T1/T2 && has_ta).
  uint64_t z_post_ta_end = 0ULL;   // [L, L, C_z] BF16 (T1/T2 && has_ta).
  uint64_t ta_lse[2] = {};         // [L, L, H_tri] FP32 (T1/T1A/T2 && has_ta; start=0, end=1).
  uint64_t ta_o_res[2] = {};       // [L, L, H_tri*D_tri] BF16 (T1/T1A/T2 && has_ta && save_o_res).
  uint64_t s_post_apb = 0ULL;      // [L, C_s] BF16 (T1/T2 && has_single && save_s_in).
  uint64_t apb_lse = 0ULL;         // [H_s, L] FP32 (T1/T1A/T2 && has_single && save_s_in).
  uint64_t tm_t_cll[2] = {};       // [C_mid, L, L] BF16 (T1B/T2 && has_tm; out=0, in=1).
  uint64_t ta_o[2] = {};           // [L, L, H_tri*D_tri] BF16 (T1A/T2 && has_ta; start=0, end=1).
  uint64_t apb_o = 0ULL;           // [L, H_s*D_s] BF16 (T1A/T2 && has_single && save_s_in && D_s>0).
  uint64_t apb_bias = 0ULL;        // [H_s, L, L] BF16 (T1A/T2 && has_single && save_s_in).
};

// Complete graded tape layout for 1..AFM_PF_MAX_BLOCKS blocks.
// Compatible with tc2::trunk::ext_tape_reserve(dev, slot, total_bytes, plan_hash_u64, ...).
struct PfBwdTapePlan {
  uint32_t grade = PF_BWD_TAPE_T0_BOUNDARY;
  uint32_t num_blocks = 0u;
  uint32_t num_t1_blocks = 0u;
  uint32_t num_t0_blocks = 0u;
  uint32_t tier_mask = PF_BWD_TAPE_TIER_NONE;
  uint32_t k_full_blocks = 0u;
  uint64_t align_bytes = static_cast<uint64_t>(AFM_PF_ALIGN);
  uint64_t vram_budget_bytes = 0ULL;
  uint64_t z_bytes = 0ULL;
  uint64_t s_bytes = 0ULL;
  uint64_t ta_lse_bytes = 0ULL;
  uint64_t ta_o_res_bytes = 0ULL;
  uint64_t apb_lse_bytes = 0ULL;
  uint64_t tm_cll_bytes = 0ULL;
  uint64_t ta_o_bytes = 0ULL;
  uint64_t apb_o_bytes = 0ULL;
  uint64_t apb_bias_bytes = 0ULL;
  uint64_t t1a_block_extra_bytes = 0ULL;
  uint64_t t1b_block_extra_bytes = 0ULL;
  uint64_t t0_block_stride_bytes = 0ULL;
  uint64_t t1_block_stride_bytes = 0ULL;
  uint64_t t0_total_bytes = 0ULL;
  uint64_t t1_full_total_bytes = 0ULL;
  uint64_t total_bytes = 0ULL;
  uint64_t plan_hash_u64 = 0ULL;
  PfBwdBlockTapeOffsets blocks[AFM_PF_MAX_BLOCKS] = {};
};

inline int32_t pf_bwd_plan_tape(
    const PfBwdTapeConfig& tc, PfBwdTapePlan* out) noexcept {
  if (!out) return AFM_PF_ERR_INVALID_ARG;
  *out = PfBwdTapePlan{};
  if (tc.num_blocks == 0u || tc.num_blocks > AFM_PF_MAX_BLOCKS) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (tc.L == 0u || tc.L > AFM_PF_MAX_L || tc.C_z == 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (tc.has_tm > 1u || tc.has_ta > 1u || tc.has_single > 1u ||
      tc.save_s_in > 1u || tc.save_o_res > 1u || tc.save_apb_bias > 1u ||
      tc.graded_tiers > 1u || tc.save_ta_olse > 1u || tc.save_apb_olse > 1u ||
      tc.save_tm_tcll > 1u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (tc.has_ta && (tc.H_tri == 0u || tc.D_tri == 0u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (tc.has_single && tc.save_s_in && (tc.C_s == 0u || tc.H_s == 0u)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  const uint64_t L = tc.L;
  uint64_t L2 = 0ULL;
  uint64_t z_bytes = 0ULL;
  uint64_t s_bytes = 0ULL;
  uint64_t ta_lse_bytes = 0ULL;
  uint64_t ta_o_bytes = 0ULL;
  uint64_t ta_o_res_bytes = 0ULL;
  uint64_t apb_lse_bytes = 0ULL;
  uint64_t apb_o_bytes = 0ULL;
  uint64_t apb_bias_bytes = 0ULL;
  uint64_t tm_cll_bytes = 0ULL;

  if (!bwd_detail::chk_mul(L, L, &L2) ||
      !bwd_detail::chk_mul3(L2, tc.C_z, 2ULL, &z_bytes)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  if (tc.has_tm != 0u) {
    const uint32_t c_mid_eff = (tc.C_z_mid > 0u) ? tc.C_z_mid : tc.C_z;
    if (!bwd_detail::chk_mul3(L2, c_mid_eff, 2ULL, &tm_cll_bytes)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }
  const bool want_s = (tc.has_single != 0u) && (tc.save_s_in != 0u) && (tc.C_s > 0u);
  if (want_s) {
    if (!bwd_detail::chk_mul3(L, tc.C_s, 2ULL, &s_bytes) ||
        !bwd_detail::chk_mul3(tc.H_s, L, 4ULL, &apb_lse_bytes) ||
        !bwd_detail::chk_mul3(tc.H_s, L2, 2ULL, &apb_bias_bytes)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    if (tc.D_s > 0u) {
      const uint64_t hds = static_cast<uint64_t>(tc.H_s) * tc.D_s;
      if (!bwd_detail::chk_mul3(L, hds, 2ULL, &apb_o_bytes)) {
        return AFM_PF_ERR_OVERFLOW;
      }
    }
  }
  if (tc.has_ta != 0u) {
    const uint64_t hd = static_cast<uint64_t>(tc.H_tri) * tc.D_tri;
    if (!bwd_detail::chk_mul3(tc.H_tri, L2, 4ULL, &ta_lse_bytes) ||
        !bwd_detail::chk_mul3(L2, hd, 2ULL, &ta_o_bytes)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    if (tc.save_o_res != 0u) {
      ta_o_res_bytes = ta_o_bytes;
    }
  }

  auto build_block_tiered = [&](uint64_t base_off, bool inc_t1a, bool inc_t1b, bool inc_t2,
                                bool legacy_t1, PfBwdBlockTapeOffsets* bo) -> bool {
    *bo = PfBwdBlockTapeOffsets{};
    bo->is_t1 = (inc_t1a || inc_t1b || inc_t2 || legacy_t1) ? 1u : 0u;
    bo->base_off = base_off;
    uint64_t cur = 0ULL;
    if (!bwd_detail::chk_alloc(&cur, z_bytes, &bo->z_in) ||
        !bwd_detail::chk_alloc(&cur, want_s ? s_bytes : 0ULL, &bo->s_in)) {
      return false;
    }
    if (legacy_t1) {
      if (tc.has_tm != 0u) {
        if (!bwd_detail::chk_alloc(&cur, z_bytes, &bo->z_post_tm_out) ||
            !bwd_detail::chk_alloc(&cur, z_bytes, &bo->z_post_tm_in)) {
          return false;
        }
      }
      if (tc.has_ta != 0u) {
        if (!bwd_detail::chk_alloc(&cur, z_bytes, &bo->z_post_ta_start) ||
            !bwd_detail::chk_alloc(&cur, z_bytes, &bo->z_post_ta_end) ||
            !bwd_detail::chk_alloc(&cur, ta_lse_bytes, &bo->ta_lse[0]) ||
            !bwd_detail::chk_alloc(&cur, ta_lse_bytes, &bo->ta_lse[1])) {
          return false;
        }
        if (tc.save_o_res != 0u) {
          if (!bwd_detail::chk_alloc(&cur, ta_o_res_bytes, &bo->ta_o_res[0]) ||
              !bwd_detail::chk_alloc(&cur, ta_o_res_bytes, &bo->ta_o_res[1])) {
            return false;
          }
        }
      }
      if (want_s) {
        if (!bwd_detail::chk_alloc(&cur, s_bytes, &bo->s_post_apb) ||
            !bwd_detail::chk_alloc(&cur, apb_lse_bytes, &bo->apb_lse)) {
          return false;
        }
      }
    } else {
      // Tier 1A (highest ROI: 11.4 ms/GiB): SingleAPB (O+LSE+bias) + TriAttn (O+LSE[+O_res]),
      // strictly gated on producer/consumer support flags.
      if (inc_t1a) {
        if (tc.has_ta != 0u && tc.save_ta_olse != 0u) {
          if (!bwd_detail::chk_alloc(&cur, ta_o_bytes, &bo->ta_o[0]) ||
              !bwd_detail::chk_alloc(&cur, ta_o_bytes, &bo->ta_o[1]) ||
              !bwd_detail::chk_alloc(&cur, ta_lse_bytes, &bo->ta_lse[0]) ||
              !bwd_detail::chk_alloc(&cur, ta_lse_bytes, &bo->ta_lse[1])) {
            return false;
          }
          if (tc.save_o_res != 0u) {
            if (!bwd_detail::chk_alloc(&cur, ta_o_res_bytes, &bo->ta_o_res[0]) ||
                !bwd_detail::chk_alloc(&cur, ta_o_res_bytes, &bo->ta_o_res[1])) {
              return false;
            }
          }
        }
        if (want_s) {
          if (tc.save_apb_olse != 0u) {
            if (apb_o_bytes > 0ULL && !bwd_detail::chk_alloc(&cur, apb_o_bytes, &bo->apb_o)) {
              return false;
            }
            if (!bwd_detail::chk_alloc(&cur, apb_lse_bytes, &bo->apb_lse)) {
              return false;
            }
          }
          if (tc.save_apb_bias != 0u) {
            if (!bwd_detail::chk_alloc(&cur, apb_bias_bytes, &bo->apb_bias)) {
              return false;
            }
          }
          // Save tiny post-APB s [L, C_s] BF16 in T1A when APB caching is active
          // so backward skips SingleAPB forward recompute across all N blocks.
          if (tc.save_apb_olse != 0u || tc.save_apb_bias != 0u) {
            if (!bwd_detail::chk_alloc(&cur, s_bytes, &bo->s_post_apb)) {
              return false;
            }
          }
        }
      }
      // Tier 1B (403 GF/GiB): TriMul T_cll (out + in), gated on route producer/consumer support.
      if (inc_t1b && tc.has_tm != 0u && tc.save_tm_tcll != 0u) {
        if (!bwd_detail::chk_alloc(&cur, tm_cll_bytes, &bo->tm_t_cll[0]) ||
            !bwd_detail::chk_alloc(&cur, tm_cll_bytes, &bo->tm_t_cll[1])) {
          return false;
        }
      }
      // Tier 2: Full sublayer boundaries for trailing k_full_blocks [N - k, N).
      if (inc_t2) {
        if (tc.has_tm != 0u) {
          if (!bwd_detail::chk_alloc(&cur, z_bytes, &bo->z_post_tm_out) ||
              !bwd_detail::chk_alloc(&cur, z_bytes, &bo->z_post_tm_in)) {
            return false;
          }
        }
        if (tc.has_ta != 0u) {
          if (!bwd_detail::chk_alloc(&cur, z_bytes, &bo->z_post_ta_start) ||
              !bwd_detail::chk_alloc(&cur, z_bytes, &bo->z_post_ta_end)) {
            return false;
          }
        }
        if (want_s && bo->s_post_apb == 0ULL) {
          if (!bwd_detail::chk_alloc(&cur, s_bytes, &bo->s_post_apb)) {
            return false;
          }
        }
      }
    }
    if (!bwd_detail::chk_align256(cur, &bo->total_bytes)) return false;
    return true;
  };

  PfBwdBlockTapeOffsets sample_t0{};
  PfBwdBlockTapeOffsets sample_full{};
  if (!build_block_tiered(0ULL, false, false, false, false, &sample_t0)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  const bool use_graded = (tc.graded_tiers != 0u);
  if (use_graded) {
    if (!build_block_tiered(0ULL, true, true, true, false, &sample_full)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  } else {
    if (!build_block_tiered(0ULL, false, false, false, true, &sample_full)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }

  uint64_t t0_total = 0ULL;
  uint64_t t1_full_total = 0ULL;
  if (!bwd_detail::chk_mul(sample_t0.total_bytes, tc.num_blocks, &t0_total) ||
      !bwd_detail::chk_align256(t0_total, &t0_total) ||
      !bwd_detail::chk_mul(sample_full.total_bytes, tc.num_blocks, &t1_full_total) ||
      !bwd_detail::chk_align256(t1_full_total, &t1_full_total)) {
    return AFM_PF_ERR_OVERFLOW;
  }

  uint32_t tier_mask = PF_BWD_TAPE_TIER_NONE;
  uint32_t k_full = 0u;
  uint32_t num_t1 = 0u;
  uint64_t t1a_extra = 0ULL;
  uint64_t t1b_extra = 0ULL;
  bool global_t1a = false;
  bool global_t1b = false;

  if (tc.vram_budget_bytes > 0ULL) {
    if (tc.vram_budget_bytes < t0_total) {
      return AFM_PF_ERR_OOM;
    }
    if (!use_graded) {
      const uint64_t extra_per_blk =
          (sample_full.total_bytes > sample_t0.total_bytes)
              ? (sample_full.total_bytes - sample_t0.total_bytes)
              : 0ULL;
      if (extra_per_blk > 0ULL) {
        const uint64_t avail = tc.vram_budget_bytes - t0_total;
        const uint64_t fit = avail / extra_per_blk;
        num_t1 = (fit >= static_cast<uint64_t>(tc.num_blocks))
                     ? tc.num_blocks
                     : static_cast<uint32_t>(fit);
        k_full = num_t1;
        if (k_full > 0u) tier_mask = PF_BWD_TAPE_T2_FULL;
      }
    } else {
      // Stateless analytical tier selection in strictly decreasing ms/GiB order:
      //   T0 (all N) -> T1A OLSE (all N) -> T1B T_cll (all N) -> T2 full (trailing k).
      PfBwdBlockTapeOffsets sample_t1a{};
      PfBwdBlockTapeOffsets sample_t1b{};
      if (!build_block_tiered(0ULL, true, false, false, false, &sample_t1a) ||
          !build_block_tiered(0ULL, false, true, false, false, &sample_t1b)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      t1a_extra = (sample_t1a.total_bytes > sample_t0.total_bytes)
                      ? (sample_t1a.total_bytes - sample_t0.total_bytes)
                      : 0ULL;
      t1b_extra = (sample_t1b.total_bytes > sample_t0.total_bytes)
                      ? (sample_t1b.total_bytes - sample_t0.total_bytes)
                      : 0ULL;
      uint64_t t1a_all = 0ULL;
      uint64_t t1b_all = 0ULL;
      if (!bwd_detail::chk_mul(t1a_extra, tc.num_blocks, &t1a_all) ||
          !bwd_detail::chk_mul(t1b_extra, tc.num_blocks, &t1b_all)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      uint64_t rem = tc.vram_budget_bytes - t0_total;
      if (t1a_extra > 0ULL && rem >= t1a_all) {
        global_t1a = true;
        tier_mask |= PF_BWD_TAPE_T1_OLSE;
        rem -= t1a_all;
      }
      if (t1b_extra > 0ULL && rem >= t1b_all) {
        global_t1b = true;
        tier_mask |= PF_BWD_TAPE_T1_TCLL;
        rem -= t1b_all;
      }
      PfBwdBlockTapeOffsets sample_base{};
      if (!build_block_tiered(0ULL, global_t1a, global_t1b, false, false, &sample_base)) {
        return AFM_PF_ERR_OVERFLOW;
      }
      const uint64_t t2_extra =
          (sample_full.total_bytes > sample_base.total_bytes)
              ? (sample_full.total_bytes - sample_base.total_bytes)
              : 0ULL;
      if (t2_extra > 0ULL) {
        const uint64_t fit = rem / t2_extra;
        k_full = (fit >= static_cast<uint64_t>(tc.num_blocks))
                     ? tc.num_blocks
                     : static_cast<uint32_t>(fit);
        if (k_full > 0u) tier_mask |= PF_BWD_TAPE_T2_FULL;
      }
      num_t1 = (global_t1a || global_t1b) ? tc.num_blocks : k_full;
    }
  }

  out->grade = (num_t1 > 0u) ? PF_BWD_TAPE_T1_SELECTIVE : PF_BWD_TAPE_T0_BOUNDARY;
  out->num_blocks = tc.num_blocks;
  out->num_t1_blocks = num_t1;
  out->num_t0_blocks = tc.num_blocks - num_t1;
  out->tier_mask = tier_mask;
  out->k_full_blocks = k_full;
  out->align_bytes = bwd_detail::kAlign;
  out->vram_budget_bytes = tc.vram_budget_bytes;
  out->z_bytes = z_bytes;
  out->s_bytes = s_bytes;
  out->ta_lse_bytes = ta_lse_bytes;
  out->ta_o_res_bytes = ta_o_res_bytes;
  out->apb_lse_bytes = apb_lse_bytes;
  out->tm_cll_bytes = tm_cll_bytes;
  out->ta_o_bytes = ta_o_bytes;
  out->apb_o_bytes = apb_o_bytes;
  out->apb_bias_bytes = apb_bias_bytes;
  out->t1a_block_extra_bytes = t1a_extra;
  out->t1b_block_extra_bytes = t1b_extra;
  out->t0_block_stride_bytes = sample_t0.total_bytes;
  out->t1_block_stride_bytes = sample_full.total_bytes;
  out->t0_total_bytes = t0_total;
  out->t1_full_total_bytes = t1_full_total;

  // Assign T2 full-save (or legacy T1) blocks to the trailing [num_blocks - k_full, num_blocks)
  // range so backward consumes zero-recompute cached boundaries first.
  const uint32_t t2_start = tc.num_blocks - k_full;
  uint64_t cursor = 0ULL;
  for (uint32_t b = 0u; b < tc.num_blocks; ++b) {
    const bool in_tail = (b >= t2_start);
    const bool ok = use_graded
                        ? build_block_tiered(
                              cursor, global_t1a || in_tail, global_t1b || in_tail, in_tail,
                              false, &out->blocks[b])
                        : build_block_tiered(
                              cursor, false, false, false, in_tail, &out->blocks[b]);
    if (!bwd_detail::chk_align256(cursor, &cursor) || !ok) {
      return AFM_PF_ERR_OVERFLOW;
    }
    uint64_t next = 0ULL;
    if (!bwd_detail::chk_add(cursor, out->blocks[b].total_bytes, &next)) {
      return AFM_PF_ERR_OVERFLOW;
    }
    cursor = next;
  }
  if (!bwd_detail::chk_align256(cursor, &out->total_bytes)) {
    return AFM_PF_ERR_OVERFLOW;
  }

  // Deterministic FNV-1a 64-bit plan hash for external VMM tape pool epoch matching.
  uint64_t h = 14695981039346656037ULL;
  h = bwd_detail::fnv1a_step(h, out->grade);
  h = bwd_detail::fnv1a_step(h, out->tier_mask);
  h = bwd_detail::fnv1a_step(h, out->k_full_blocks);
  h = bwd_detail::fnv1a_step(h, tc.num_blocks);
  h = bwd_detail::fnv1a_step(h, out->num_t1_blocks);
  h = bwd_detail::fnv1a_step(h, tc.L);
  h = bwd_detail::fnv1a_step(h, tc.C_z);
  h = bwd_detail::fnv1a_step(h, tc.C_z_mid);
  h = bwd_detail::fnv1a_step(h, tc.C_s);
  h = bwd_detail::fnv1a_step(h, tc.D_s);
  h = bwd_detail::fnv1a_step(h, tc.H_tri);
  h = bwd_detail::fnv1a_step(h, tc.D_tri);
  h = bwd_detail::fnv1a_step(h, tc.H_s);
  const uint64_t flags = static_cast<uint64_t>(tc.has_tm) |
                         (static_cast<uint64_t>(tc.has_ta) << 1) |
                         (static_cast<uint64_t>(tc.has_single) << 2) |
                         (static_cast<uint64_t>(tc.save_s_in) << 3) |
                         (static_cast<uint64_t>(tc.save_o_res) << 4) |
                         (static_cast<uint64_t>(tc.graded_tiers) << 5) |
                         (static_cast<uint64_t>(tc.save_ta_olse) << 6) |
                         (static_cast<uint64_t>(tc.save_apb_olse) << 7) |
                         (static_cast<uint64_t>(tc.save_apb_bias) << 8) |
                         (static_cast<uint64_t>(tc.save_tm_tcll) << 9);
  h = bwd_detail::fnv1a_step(h, flags);
  h = bwd_detail::fnv1a_step(h, out->total_bytes);
  out->plan_hash_u64 = h;
  return AFM_PF_OK;
}

inline bool bwd_cfg_uses_v1_skip_tcll(const AfmPfConfig& cfg) noexcept {
  const bool is_diff = (cfg.model_kind == AFM_PF_MODEL_DIFFUSION);
  const bool has_tm = !is_diff && cfg.C_z > 0u && (cfg.op_flags & AFM_PF_OP_SKIP_TRIMUL) == 0ULL;
  const bool has_ta = !is_diff && cfg.C_z > 0u && (cfg.op_flags & AFM_PF_OP_SKIP_TRIATTN) == 0ULL;
  if (!(has_tm && has_ta && cfg.C_z == 128u && cfg.C_z_mid == 128u &&
        cfg.H_tri == 4u && cfg.D_tri == 32u && cfg.norm_pair.kind == AFM_PF_NORM_LN)) {
    return false;
  }
  if ((cfg.op_flags & AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL) != 0ULL) {
    return false;
  }
  if ((cfg.op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0ULL &&
      (cfg.arch_id != 120u || cfg.L > 1920u)) {
    return false;
  }
  if (cfg.arch_id == 90u) {
    return cfg.L >= 128u && cfg.L <= 512u && (cfg.L & 7u) == 0u;
  }
  if (cfg.arch_id == 80u || cfg.arch_id == 86u || cfg.arch_id == 89u || cfg.arch_id == 120u) {
    return cfg.L >= 64u && (cfg.L <= 1920u || (cfg.L & 7u) == 0u);
  }
  return false;
}

inline int32_t pf_bwd_plan_tape_from_cfg(
    const AfmPfConfig& cfg,
    uint64_t vram_budget_bytes,
    bool save_s_in,
    bool save_o_res,
    PfBwdTapePlan* out,
    bool allow_t1_ta_olse,
    bool allow_t1_apb_olse,
    bool allow_t1_apb_bias,
    bool allow_t1_tm_tcll) noexcept {
  PfBwdTapeConfig tc{};
  tc.num_blocks = cfg.num_blocks;
  tc.L = cfg.L;
  tc.C_z = cfg.C_z;
  tc.C_z_mid = cfg.C_z_mid;
  tc.C_s = cfg.C_s;
  tc.D_s = cfg.D_s;
  tc.H_tri = cfg.H_tri;
  tc.D_tri = cfg.D_tri;
  tc.H_s = cfg.H_s;
  const bool is_diff = (cfg.model_kind == AFM_PF_MODEL_DIFFUSION);
  tc.has_tm = (!is_diff && cfg.C_z > 0u && (cfg.op_flags & AFM_PF_OP_SKIP_TRIMUL) == 0ULL) ? 1u : 0u;
  tc.has_ta = (!is_diff && cfg.C_z > 0u && (cfg.op_flags & AFM_PF_OP_SKIP_TRIATTN) == 0ULL) ? 1u : 0u;
  tc.has_single = ((cfg.op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL && cfg.C_s > 0u) ? 1u : 0u;
  tc.save_s_in = (save_s_in && tc.has_single) ? 1u : 0u;
  tc.save_o_res = (save_o_res && allow_t1_ta_olse) ? 1u : 0u;
  tc.save_ta_olse = allow_t1_ta_olse ? 1u : 0u;
  tc.save_apb_olse = allow_t1_apb_olse ? 1u : 0u;
  tc.save_apb_bias = allow_t1_apb_bias ? 1u : 0u;
  tc.save_tm_tcll = allow_t1_tm_tcll ? 1u : 0u;
  tc.vram_budget_bytes = vram_budget_bytes;
  tc.graded_tiers = (vram_budget_bytes > 0ULL) ? 1u : 0u;
  return pf_bwd_plan_tape(tc, out);
}

inline int32_t pf_bwd_plan_tape_from_cfg(
    const AfmPfConfig& cfg,
    uint64_t vram_budget_bytes,
    bool save_s_in,
    bool save_o_res,
    PfBwdTapePlan* out) noexcept {
  // Default to supported producer/consumer caches:
  // - TriAttn T1_OLSE: disabled until forward/backward wire saved O+LSE.
  // - SingleAPB T1_OLSE: enabled (single_apb_tu.cu emits ungated pre-gate O + natural-log LSE).
  // - SingleAPB cached pair bias: enabled (consumed in pf_single_apb_bwd_launch).
  // - TriMul T1_TCLL: disabled on V1 route where v1_ops skips saving T_cll.
  return pf_bwd_plan_tape_from_cfg(
      cfg, vram_budget_bytes, save_s_in, save_o_res, out,
      /*allow_t1_ta_olse=*/false,
      /*allow_t1_apb_olse=*/true,
      /*allow_t1_apb_bias=*/true,
      /*allow_t1_tm_tcll=*/!bwd_cfg_uses_v1_skip_tcll(cfg));
}

// Pure C++ 256B-aligned backward scratch-byte calculators (return 0 on overflow).
inline uint64_t pf_trimul_bwd_scratch_bytes(
    uint32_t L, uint32_t C_z, uint32_t C_mid) noexcept {
  if (L == 0u || C_z == 0u || C_mid == 0u) return 0ULL;
  uint64_t L2 = 0ULL, z_b = 0ULL, m_b = 0ULL, s_b = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul(L, L, &L2) ||
      !bwd_detail::chk_mul3(L2, C_z, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b) ||
      !bwd_detail::chk_mul3(L2, C_mid, 2ULL, &m_b) || !bwd_detail::chk_align256(m_b, &m_b) ||
      !bwd_detail::chk_mul(L2, 8ULL, &s_b) || !bwd_detail::chk_align256(s_b, &s_b)) {
    return 0ULL;
  }
  uint64_t z5 = 0ULL, m5 = 0ULL, s2 = 0ULL, zm = 0ULL;
  if (!bwd_detail::chk_mul(z_b, 5ULL, &z5) ||
      !bwd_detail::chk_mul(m_b, 5ULL, &m5) ||
      !bwd_detail::chk_mul(s_b, 2ULL, &s2) ||
      !bwd_detail::chk_add(z5, m5, &zm) ||
      !bwd_detail::chk_add(zm, s2, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

// Pure C++ 256B-aligned scratch-byte calculator for pf_trimul_bwd_from_saved_launch.
// Strictly <= pf_trimul_bwd_scratch_bytes whenever C_mid <= 3 * C_z.
inline uint64_t pf_trimul_bwd_from_saved_scratch_bytes(
    uint32_t L, uint32_t C_z, uint32_t C_mid) noexcept {
  if (L == 0u || C_z == 0u || C_mid == 0u) return 0ULL;
  uint64_t L2 = 0ULL, z_b = 0ULL, m_b = 0ULL, s_b = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul(L, L, &L2) ||
      !bwd_detail::chk_mul3(L2, C_z, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b) ||
      !bwd_detail::chk_mul3(L2, C_mid, 2ULL, &m_b) || !bwd_detail::chk_align256(m_b, &m_b) ||
      !bwd_detail::chk_mul(L2, 8ULL, &s_b) || !bwd_detail::chk_align256(s_b, &s_b)) {
    return 0ULL;
  }
  // packed_dg (4*m_b + z_b) + dA_cll (m_b) + dB_cll (m_b) + dx_n (z_b) + 2*stats (2*s_b).
  uint64_t m6 = 0ULL, z2 = 0ULL, s2 = 0ULL, mz = 0ULL;
  if (!bwd_detail::chk_mul(m_b, 6ULL, &m6) ||
      !bwd_detail::chk_mul(z_b, 2ULL, &z2) ||
      !bwd_detail::chk_mul(s_b, 2ULL, &s2) ||
      !bwd_detail::chk_add(m6, z2, &mz) ||
      !bwd_detail::chk_add(mz, s2, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

inline uint64_t pf_trans_swiglu_bwd_scratch_bytes(
    uint64_t num_tokens, uint32_t C, uint32_t H,
    uint8_t is_swiglu, uint8_t has_adaln) noexcept {
  if (num_tokens == 0ULL || C == 0u || H == 0u) return 0ULL;
  const uint64_t T = (num_tokens < bwd_detail::kTransChunkTokens)
                         ? num_tokens
                         : bwd_detail::kTransChunkTokens;
  uint64_t xn_b = 0ULL, ab_b = 0ULL, h_b = 0ULL, st_b = 0ULL;
  const uint64_t ab_mult = is_swiglu ? 2ULL : 1ULL;
  if (!bwd_detail::chk_mul3(T, C, 2ULL, &xn_b) || !bwd_detail::chk_align256(xn_b, &xn_b) ||
      !bwd_detail::chk_mul4(T, ab_mult, H, 2ULL, &ab_b) || !bwd_detail::chk_align256(ab_b, &ab_b) ||
      !bwd_detail::chk_mul3(T, H, 2ULL, &h_b) || !bwd_detail::chk_align256(h_b, &h_b) ||
      !bwd_detail::chk_mul(T, 8ULL, &st_b) || !bwd_detail::chk_align256(st_b, &st_b)) {
    return 0ULL;
  }
  // Base: x_n, dx_n, ab, dab, dy, stats_recompute.
  // AdaLN extra: a0, s_hat, g_a, tmp_b, og_logits, ds_cond_f32 (2*xn_b), stats_s.
  const uint64_t n_xn = has_adaln ? 9ULL : 2ULL;
  const uint64_t n_st = has_adaln ? 2ULL : 1ULL;
  uint64_t xn_tot = 0ULL, ab_tot = 0ULL, st_tot = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul(xn_b, n_xn, &xn_tot) ||
      !bwd_detail::chk_mul(ab_b, 2ULL, &ab_tot) ||
      !bwd_detail::chk_mul(st_b, n_st, &st_tot) ||
      !bwd_detail::chk_add(xn_tot, ab_tot, &total) ||
      !bwd_detail::chk_add(total, h_b, &total) ||
      !bwd_detail::chk_add(total, st_tot, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

inline uint64_t pf_triattn_bwd_scratch_bytes(
    uint32_t L, uint32_t C_z, uint32_t H_tri, uint32_t D_tri) noexcept {
  if (L == 0u || C_z == 0u || H_tri == 0u || D_tri == 0u) return 0ULL;
  const uint64_t HD = static_cast<uint64_t>(H_tri) * D_tri;
  uint64_t L2 = 0ULL, z_b = 0ULL, hd_b = 0ULL, qkvg_b = 0ULL;
  uint64_t bias_b = 0ULL, lse_b = 0ULL, st_b = 0ULL;
  if (!bwd_detail::chk_mul(L, L, &L2) ||
      !bwd_detail::chk_mul3(L2, C_z, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b) ||
      !bwd_detail::chk_mul3(L2, HD, 2ULL, &hd_b) || !bwd_detail::chk_align256(hd_b, &hd_b) ||
      !bwd_detail::chk_mul4(L2, 4ULL, HD, 2ULL, &qkvg_b) || !bwd_detail::chk_align256(qkvg_b, &qkvg_b) ||
      !bwd_detail::chk_mul3(L2, H_tri, 2ULL, &bias_b) || !bwd_detail::chk_align256(bias_b, &bias_b) ||
      !bwd_detail::chk_mul3(L2, H_tri, 4ULL, &lse_b) || !bwd_detail::chk_align256(lse_b, &lse_b) ||
      !bwd_detail::chk_mul(L2, 8ULL, &st_b) || !bwd_detail::chk_align256(st_b, &st_b)) {
    return 0ULL;
  }
  // Buffers: x_n (z_b), z_tmp (z_b), dx_n_f32 (2*z_b), dy_buf (hd_b),
  // qkvg (qkvg_b), dqkvg (qkvg_b), o_f32 (2*hd_b), do_f32 (2*hd_b),
  // b_llh (bias_b), db_llh (bias_b), lse_f32 (lse_b), delta_f32 (lse_b), ln_stats (st_b).
  uint64_t z4 = 0ULL, q2 = 0ULL, o5 = 0ULL, b2 = 0ULL, l2 = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul(z_b, 4ULL, &z4) ||
      !bwd_detail::chk_mul(qkvg_b, 2ULL, &q2) ||
      !bwd_detail::chk_mul(hd_b, 5ULL, &o5) ||
      !bwd_detail::chk_mul(bias_b, 2ULL, &b2) ||
      !bwd_detail::chk_mul(lse_b, 2ULL, &l2) ||
      !bwd_detail::chk_add(z4, q2, &total) ||
      !bwd_detail::chk_add(total, o5, &total) ||
      !bwd_detail::chk_add(total, b2, &total) ||
      !bwd_detail::chk_add(total, l2, &total) ||
      !bwd_detail::chk_add(total, st_b, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

// Pure C++ transient single-block replay scratch bytes for V1 sm_80/86/89/120a
// TriAttn O+LSE reuse: 2 * (L*L*H*D*2 + L*L*H*4) = 76.5 MiB at Boltz-2 L=384.
// (The ephemeral L*L*2*4 stats buffer is carved from idle sublayer scratch during replay only.)
inline uint64_t pf_ta_replay_olse_scratch_bytes(const AfmPfConfig& cfg) noexcept {
  const bool is_diff = (cfg.model_kind == AFM_PF_MODEL_DIFFUSION);
  const bool is_msa = (cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER);
  const bool has_tm = !is_diff && (cfg.op_flags & AFM_PF_OP_SKIP_TRIMUL) == 0ULL;
  const bool has_ta = !is_diff && (cfg.op_flags & AFM_PF_OP_SKIP_TRIATTN) == 0ULL;
  const bool has_quant_fwd =
      (cfg.op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_FAST_FP8_F16)) != 0ULL;
  const bool has_comp_tm_fwd =
      has_tm && ((cfg.op_flags & AFM_PF_OP_COMP_HBM_STORAGE) != 0ULL);
  // Mirror exact V1 C_z=128 routing + bwd_supported eligibility in pairformer_engine.cpp.
  if (!has_tm || !has_ta || is_msa || has_quant_fwd || has_comp_tm_fwd ||
      cfg.C_z != 128u || cfg.C_z_mid != 128u || cfg.H_tri != 4u || cfg.D_tri != 32u ||
      cfg.L < 320u || cfg.L > 1920u || cfg.norm_pair.kind != AFM_PF_NORM_LN ||
      ((cfg.op_flags & AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE) != 0ULL && cfg.arch_id != 120u) ||
      (cfg.arch_id != 80u && cfg.arch_id != 86u &&
       cfg.arch_id != 89u && cfg.arch_id != 120u)) {
    return 0ULL;
  }
  uint64_t L2 = 0ULL, o_b = 0ULL, lse_b = 0ULL, two_ol = 0ULL;
  if (!bwd_detail::chk_mul(cfg.L, cfg.L, &L2) ||
      !bwd_detail::chk_mul3(L2, 128ULL, 2ULL, &o_b) || !bwd_detail::chk_align256(o_b, &o_b) ||
      !bwd_detail::chk_mul3(L2, 4ULL, 4ULL, &lse_b) || !bwd_detail::chk_align256(lse_b, &lse_b) ||
      !bwd_detail::chk_add(o_b, lse_b, &two_ol) ||
      !bwd_detail::chk_mul(two_ol, 2ULL, &two_ol) ||
      !bwd_detail::chk_align256(two_ol, &two_ol)) {
    return 0ULL;
  }
  return two_ol;
}

// Pure C++ register-resident TriAttn dQ+dB SMEM sizing helper (portable sm_80..120a).
// Returns total SMEM bytes (static + dynamic s_dbias) and strip layout for L.
struct PfTaRegDqPlan {
  uint32_t k_strip_kt = 0u;
  uint32_t n_strips = 0u;
  uint32_t k_strip = 0u;
  uint32_t k_strip_ld = 0u;
  uint32_t static_smem_bytes = 0u;
  uint32_t dynamic_smem_bytes = 0u;
  uint32_t total_smem_bytes = 0u;
  uint8_t fits_48k = 0u;
  uint8_t _pad[3] = {};
};

inline PfTaRegDqPlan pf_triattn_reg_dq_plan(uint32_t L, uint32_t D_tri) noexcept {
  PfTaRegDqPlan out{};
  if (L == 0u || (D_tri != 16u && D_tri != 32u && D_tri != 64u)) return out;
  constexpr uint32_t kBq = 16u;
  const uint32_t kBk = (D_tri == 64u) ? 32u : 64u;
  const uint32_t kMaxKt = (D_tri == 64u) ? 12u : 6u;
  const uint32_t n_kt = (L + kBk - 1u) / kBk;
  const uint32_t n_strips_init = (n_kt + kMaxKt - 1u) / kMaxKt;
  const uint32_t k_strip_kt = (n_kt + n_strips_init - 1u) / n_strips_init;
  const uint32_t n_strips = (n_kt + k_strip_kt - 1u) / k_strip_kt;
  const uint32_t k_strip = k_strip_kt * kBk;
  const uint32_t k_strip_raw = (k_strip < L) ? k_strip : L;
  uint32_t k_strip_ld = (k_strip_raw + 7u) & ~7u;
  // Pad multiples of 32 floats by +8 floats to avoid SMEM bank conflicts across rows.
  if ((k_strip_ld & 31u) == 0u && k_strip_ld + 8u <= 392u) k_strip_ld += 8u;
  // sQ[16][D] + sdO[16][D] + sK[2][BK][D] + sV[2][BK][D] + sBias[2][16][BK]
  // + sLse[16] + sDelta[16] + sValidK[2][BK].
  // For D=32, BK=64: 22,784 B; for D=64, BK=32: 22,784 B (identical!).
  const uint32_t static_b =
      (2u * kBq * D_tri + 4u * kBk * D_tri + 2u * kBq * kBk) * 2u + 256u;
  const uint32_t dyn_b = kBq * k_strip_ld * 4u;
  const uint32_t total_b = static_b + dyn_b;
  out.k_strip_kt = k_strip_kt;
  out.n_strips = n_strips;
  out.k_strip = k_strip;
  out.k_strip_ld = k_strip_ld;
  out.static_smem_bytes = static_b;
  out.dynamic_smem_bytes = dyn_b;
  out.total_smem_bytes = total_b;
  out.fits_48k = (total_b <= 49152u) ? 1u : 0u;
  return out;
}

// Pure C++ 256B-aligned scratch-byte calculator for pf_single_apb_bwd_launch.
inline uint64_t pf_single_apb_bwd_scratch_bytes(
    uint32_t B, uint32_t L, uint32_t C_s, uint32_t C_z,
    uint32_t H_s, uint32_t D_s,
    uint8_t has_adaln, uint8_t use_precomputed_bias) noexcept {
  if (B == 0u || L == 0u || C_s == 0u || H_s == 0u || D_s == 0u) return 0ULL;
  const uint64_t BL = static_cast<uint64_t>(B) * L;
  const uint64_t HD = static_cast<uint64_t>(H_s) * D_s;
  uint64_t L2 = 0ULL, sn_b = 0ULL, hd_b = 0ULL, qkvg_b = 0ULL;
  uint64_t bias_b = 0ULL, lse_b = 0ULL, st_b = 0ULL, z_row_b = 0ULL, z_st_b = 0ULL;
  if (!bwd_detail::chk_mul(L, L, &L2) ||
      !bwd_detail::chk_mul3(BL, C_s, 2ULL, &sn_b) || !bwd_detail::chk_align256(sn_b, &sn_b) ||
      !bwd_detail::chk_mul3(BL, HD, 2ULL, &hd_b) || !bwd_detail::chk_align256(hd_b, &hd_b) ||
      !bwd_detail::chk_mul4(BL, 4ULL, HD, 2ULL, &qkvg_b) || !bwd_detail::chk_align256(qkvg_b, &qkvg_b) ||
      !bwd_detail::chk_mul3(H_s, L2, 2ULL, &bias_b) || !bwd_detail::chk_align256(bias_b, &bias_b) ||
      !bwd_detail::chk_mul3(BL, H_s, 4ULL, &lse_b) || !bwd_detail::chk_align256(lse_b, &lse_b) ||
      !bwd_detail::chk_mul(BL, 8ULL, &st_b) || !bwd_detail::chk_align256(st_b, &st_b)) {
    return 0ULL;
  }
  if (!use_precomputed_bias && C_z > 0u) {
    // At least one row of L pairs for chunked z_proj forward/backward recompute.
    if (!bwd_detail::chk_mul3(L, C_z, 2ULL, &z_row_b) ||
        !bwd_detail::chk_align256(z_row_b, &z_row_b) ||
        !bwd_detail::chk_mul(L, 8ULL, &z_st_b) ||
        !bwd_detail::chk_align256(z_st_b, &z_st_b)) {
      return 0ULL;
    }
  }
  // s_n, ds_n, (AdaLN: a0, s_hat, g_a, tmp_b, og_logits, ds_cond_f32 (2), y_out),
  // dy_buf (hd_b), qkvg, dqkvg, o_f32 (2*hd_b), do_f32 (2*hd_b), bias_hll, dbias_hll, dbias_llh,
  // lse_f32, delta_f32, st_s, (AdaLN: st_cond), (z_proj: 2*z_row_b + z_st_b).
  const uint64_t n_sn = has_adaln ? 10ULL : 2ULL;
  const uint64_t n_st = has_adaln ? 2ULL : 1ULL;
  const uint64_t n_b = use_precomputed_bias ? 2ULL : 3ULL;
  uint64_t sn_tot = 0ULL, q2 = 0ULL, o5 = 0ULL, b_tot = 0ULL, l2 = 0ULL;
  uint64_t st_tot = 0ULL, z_tot = 0ULL, total = 0ULL;
  if (!bwd_detail::chk_mul(sn_b, n_sn, &sn_tot) ||
      !bwd_detail::chk_mul(qkvg_b, 2ULL, &q2) ||
      !bwd_detail::chk_mul(hd_b, 5ULL, &o5) ||
      !bwd_detail::chk_mul(bias_b, n_b, &b_tot) ||
      !bwd_detail::chk_mul(lse_b, 2ULL, &l2) ||
      !bwd_detail::chk_mul(st_b, n_st, &st_tot) ||
      !bwd_detail::chk_mul(z_row_b, 2ULL, &z_tot) ||
      !bwd_detail::chk_add(z_tot, z_st_b, &z_tot) ||
      !bwd_detail::chk_add(sn_tot, q2, &total) ||
      !bwd_detail::chk_add(total, o5, &total) ||
      !bwd_detail::chk_add(total, b_tot, &total) ||
      !bwd_detail::chk_add(total, l2, &total) ||
      !bwd_detail::chk_add(total, st_tot, &total) ||
      !bwd_detail::chk_add(total, z_tot, &total) ||
      !bwd_detail::chk_align256(total, &total)) {
    return 0ULL;
  }
  return total;
}

// Pure C++ peak VRAM estimator combining planned tape + max sublayer scratch + cuBLAS workspace.
inline uint64_t pf_bwd_plan_peak_vram_bytes(
    const PfBwdTapePlan& plan, const AfmPfConfig& cfg,
    uint32_t pair_trans_H = 0u, uint32_t single_trans_H = 0u) noexcept {
  if (cfg.L == 0u || cfg.C_z == 0u) return 0ULL;
  uint64_t L2 = 0ULL;
  if (!bwd_detail::chk_mul(cfg.L, cfg.L, &L2)) return 0ULL;
  const bool is_diff = (cfg.model_kind == AFM_PF_MODEL_DIFFUSION);
  const bool has_tm = !is_diff && (cfg.op_flags & AFM_PF_OP_SKIP_TRIMUL) == 0ULL;
  const bool has_ta = !is_diff && (cfg.op_flags & AFM_PF_OP_SKIP_TRIATTN) == 0ULL;
  const bool has_single = (cfg.op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL && cfg.C_s > 0u;
  const bool is_swiglu = (cfg.op_flags & AFM_PF_OP_TRANS_SWIGLU) != 0ULL;
  const bool has_adaln = (cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL;
  const bool precomp_bias = (cfg.op_flags & AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS) != 0ULL;
  const uint32_t pt_h = pair_trans_H ? pair_trans_H : (cfg.C_z * (cfg.trans_factor ? cfg.trans_factor : 4u));
  const uint32_t st_tf = afm_pf_get_single_trans_factor(&cfg);
  const uint32_t st_h = single_trans_H ? single_trans_H : (cfg.C_s * (st_tf ? st_tf : 4u));

  uint64_t sub = 0ULL;
  auto upd = [&](uint64_t v) noexcept { if (v > sub) sub = v; };
  if (has_tm) {
    const uint32_t cm = cfg.C_z_mid ? cfg.C_z_mid : cfg.C_z;
    upd(pf_trimul_bwd_scratch_bytes(cfg.L, cfg.C_z, cm));
    upd(pf_trimul_bwd_from_saved_scratch_bytes(cfg.L, cfg.C_z, cm));
  }
  if (has_ta && cfg.H_tri > 0u && cfg.D_tri > 0u) {
    upd(pf_triattn_bwd_scratch_bytes(cfg.L, cfg.C_z, cfg.H_tri, cfg.D_tri));
  }
  if (pt_h > 0u) {
    upd(pf_trans_swiglu_bwd_scratch_bytes(L2, cfg.C_z, pt_h, is_swiglu ? 1u : 0u, 0u));
  }
  if (has_single && cfg.H_s > 0u && cfg.D_s > 0u) {
    if (st_h > 0u) {
      upd(pf_trans_swiglu_bwd_scratch_bytes(cfg.L, cfg.C_s, st_h, is_swiglu ? 1u : 0u, has_adaln ? 1u : 0u));
    }
    upd(pf_single_apb_bwd_scratch_bytes(
        1u, cfg.L, cfg.C_s, cfg.C_z, cfg.H_s, cfg.D_s,
        has_adaln ? 1u : 0u, precomp_bias ? 1u : 0u));
  }
  uint64_t z_b = 0ULL, s_b = 0ULL;
  if (!bwd_detail::chk_mul3(L2, cfg.C_z, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b)) {
    return 0ULL;
  }
  if (has_single) {
    if (!bwd_detail::chk_mul3(cfg.L, cfg.C_s, 2ULL, &s_b) || !bwd_detail::chk_align256(s_b, &s_b)) {
      return 0ULL;
    }
  }
  // Match pairformer_engine.cpp:1451-1801 forward-workspace floor inside bwd_sub.
  const bool has_pair_trans = !is_diff && (cfg.C_z > 0u);
  const bool has_v1_pair_c128 =
      has_tm && has_ta && cfg.C_z == 128u && cfg.C_z_mid == 128u &&
      cfg.H_tri == 4u && cfg.D_tri == 32u && cfg.norm_pair.kind == AFM_PF_NORM_LN;
  const bool v1_geom_ok =
      (cfg.arch_id == 90u)
          ? (cfg.L >= 128u && cfg.L <= 512u && (cfg.L & 7u) == 0u)
          : ((cfg.arch_id == 80u || cfg.arch_id == 86u || cfg.arch_id == 89u || cfg.arch_id == 120u)
                 ? (cfg.L >= 64u && (cfg.L <= 1920u || (cfg.L & 7u) == 0u))
                 : false);
  const bool v1_pair_ok = has_v1_pair_c128 && v1_geom_ok;
  const bool align_np32 =
      (cfg.arch_id == 120u) &&
      ((cfg.op_flags & (AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_COMP_HBM_STORAGE)) != 0ULL);
  const bool align_np8 =
      !align_np32 &&
      (cfg.arch_id == 120u) &&
      (cfg.C_z >= 128u && cfg.C_z <= 512u && (cfg.C_z & 63u) == 0u);
  const uint64_t L_u64 = cfg.L;
  const uint64_t B_u64 = cfg.B_samples ? static_cast<uint64_t>(cfg.B_samples) : 1ULL;
  const uint64_t np_tm =
      align_np32 ? ((L_u64 + 31ULL) & ~31ULL)
                 : (align_np8 ? ((L_u64 + 7ULL) & ~7ULL)
                              : (((L_u64 & 1ULL) != 0ULL && L_u64 >= 127ULL) ? (L_u64 + 1ULL) : L_u64));

  uint64_t fwd_base = 0ULL, ping_pair = 0ULL, ping_single = 0ULL, v1_ones_ws = 0ULL;
  uint64_t z_live_extra = 0ULL, max_fwd_sub = 0ULL, fwd_ws_floor = 0ULL;
  if (!bwd_detail::chk_mul(z_b, 2ULL, &ping_pair) ||
      !bwd_detail::chk_add(fwd_base, ping_pair, &fwd_base)) {
    return 0ULL;
  }
  if (has_single) {
    uint64_t sb_b = 0ULL;
    if (!bwd_detail::chk_mul4(B_u64, L_u64, cfg.C_s, 2ULL, &sb_b) ||
        !bwd_detail::chk_align256(sb_b, &sb_b) ||
        !bwd_detail::chk_mul(sb_b, 2ULL, &ping_single) ||
        !bwd_detail::chk_add(fwd_base, ping_single, &fwd_base)) {
      return 0ULL;
    }
  }
  if (has_tm || has_ta || has_pair_trans) {
    z_live_extra = ping_pair;
  }
  if (v1_pair_ok) {
    if (!bwd_detail::chk_align256(L_u64, &v1_ones_ws) ||
        !bwd_detail::chk_add(fwd_base, v1_ones_ws, &fwd_base)) {
      return 0ULL;
    }
  }
  auto upd_fwd = [&](uint64_t v) noexcept { if (v > max_fwd_sub) max_fwd_sub = v; };
  if (has_tm) {
    const uint32_t cm = cfg.C_z_mid ? cfg.C_z_mid : cfg.C_z;
    uint64_t np2 = 0ULL, m_b = 0ULL, row_b = 0ULL, m3_b = 0ULL, tm_ws = 0ULL;
    if (!bwd_detail::chk_mul(np_tm, np_tm, &np2) ||
        !bwd_detail::chk_mul3(np2, cm, 2ULL, &m_b) || !bwd_detail::chk_align256(m_b, &m_b) ||
        !bwd_detail::chk_mul3(L_u64, cm, 2ULL, &row_b) || !bwd_detail::chk_align256(row_b, &row_b) ||
        !bwd_detail::chk_mul(m_b, 3ULL, &m3_b) ||
        !bwd_detail::chk_add(z_b, row_b > z_b ? row_b : z_b, &tm_ws) ||
        !bwd_detail::chk_add(tm_ws, z_live_extra, &tm_ws) ||
        !bwd_detail::chk_add(tm_ws, m3_b, &tm_ws)) {
      return 0ULL;
    }
    if (v1_pair_ok) {
      const uint64_t Lp = align_np32 ? ((L_u64 + 31ULL) & ~31ULL) : ((L_u64 + 15ULL) & ~15ULL);
      uint64_t Lp2 = 0ULL, z_p = 0ULL, st_p = 0ULL, lp_a = 0ULL, v1_tm_ws = 0ULL;
      if (!bwd_detail::chk_mul(Lp, Lp, &Lp2) ||
          !bwd_detail::chk_mul3(Lp2, 128ULL, 2ULL, &z_p) || !bwd_detail::chk_align256(z_p, &z_p) ||
          !bwd_detail::chk_mul(Lp2, 8ULL, &st_p) || !bwd_detail::chk_align256(st_p, &st_p) ||
          !bwd_detail::chk_align256(Lp, &lp_a) ||
          !bwd_detail::chk_mul(z_p, 5ULL, &v1_tm_ws) ||
          !bwd_detail::chk_add(v1_tm_ws, st_p, &v1_tm_ws) ||
          !bwd_detail::chk_add(v1_tm_ws, lp_a, &v1_tm_ws) ||
          !bwd_detail::chk_add(v1_tm_ws, z_live_extra, &v1_tm_ws)) {
        return 0ULL;
      }
      if (v1_tm_ws > tm_ws) tm_ws = v1_tm_ws;
    }
    upd_fwd(tm_ws);
  }
  if (has_ta && cfg.H_tri > 0u && cfg.D_tri > 0u) {
    const uint64_t bias_ld_ta = (L_u64 + 7ULL) & ~7ULL;
    uint64_t hd_tri = 0ULL, qkvg_c = 0ULL, qkvg_c4 = 0ULL;
    uint64_t o_b = 0ULL, qkvg_b = 0ULL, b_rows = 0ULL, bias_b = 0ULL, ta_ws = 0ULL;
    if (!bwd_detail::chk_mul(cfg.H_tri, cfg.D_tri, &hd_tri) ||
        !bwd_detail::chk_mul(4ULL, (hd_tri > cfg.C_z ? hd_tri : static_cast<uint64_t>(cfg.C_z)), &qkvg_c4) ||
        !bwd_detail::chk_mul(L_u64, bias_ld_ta, &b_rows)) {
      return 0ULL;
    }
    qkvg_c = hd_tri > cfg.C_z ? hd_tri : static_cast<uint64_t>(cfg.C_z);
    if (!bwd_detail::chk_mul3(L2, qkvg_c, 2ULL, &o_b) || !bwd_detail::chk_align256(o_b, &o_b) ||
        !bwd_detail::chk_mul3(L2, qkvg_c4, 2ULL, &qkvg_b) || !bwd_detail::chk_align256(qkvg_b, &qkvg_b) ||
        !bwd_detail::chk_mul3(cfg.H_tri, b_rows, 2ULL, &bias_b) || !bwd_detail::chk_align256(bias_b, &bias_b) ||
        !bwd_detail::chk_add(z_b, o_b, &ta_ws) ||
        !bwd_detail::chk_add(ta_ws, z_live_extra, &ta_ws) ||
        !bwd_detail::chk_add(ta_ws, qkvg_b, &ta_ws) ||
        !bwd_detail::chk_add(ta_ws, bias_b, &ta_ws)) {
      return 0ULL;
    }
    if (v1_pair_ok) {
      uint64_t b_pad = 0ULL, b_pad2 = 0ULL, st_b = 0ULL, v1_ta_ws = 0ULL;
      if (!bwd_detail::chk_mul3(4ULL, b_rows, 2ULL, &b_pad) || !bwd_detail::chk_align256(b_pad, &b_pad) ||
          !bwd_detail::chk_mul(b_pad, 2ULL, &b_pad2) ||
          !bwd_detail::chk_mul(L2, 8ULL, &st_b) || !bwd_detail::chk_align256(st_b, &st_b) ||
          !bwd_detail::chk_mul(z_b, 5ULL, &v1_ta_ws) ||
          !bwd_detail::chk_add(v1_ta_ws, b_pad2, &v1_ta_ws) ||
          !bwd_detail::chk_add(v1_ta_ws, st_b, &v1_ta_ws) ||
          !bwd_detail::chk_add(v1_ta_ws, z_live_extra, &v1_ta_ws)) {
        return 0ULL;
      }
      if (v1_ta_ws > ta_ws) ta_ws = v1_ta_ws;
    }
    upd_fwd(ta_ws);
  }
  auto add_fwd_trans_ws = [&](uint32_t C, uint32_t H, uint64_t max_tokens, bool adaln, uint64_t extra_live) noexcept -> bool {
    const uint64_t T = max_tokens < bwd_detail::kTransChunkTokens ? max_tokens : bwd_detail::kTransChunkTokens;
    uint64_t H2 = 0ULL, xn_b = 0ULL, xn_tot = 0ULL, ab_b = 0ULL, h_b = 0ULL, ws = 0ULL;
    if (!bwd_detail::chk_mul(H, 2ULL, &H2) ||
        !bwd_detail::chk_mul3(T, C, 2ULL, &xn_b) || !bwd_detail::chk_align256(xn_b, &xn_b) ||
        !bwd_detail::chk_mul(xn_b, adaln ? 4ULL : 2ULL, &xn_tot) ||
        !bwd_detail::chk_mul3(T, H2, 2ULL, &ab_b) || !bwd_detail::chk_align256(ab_b, &ab_b) ||
        !bwd_detail::chk_mul3(T, H, 2ULL, &h_b) || !bwd_detail::chk_align256(h_b, &h_b) ||
        !bwd_detail::chk_add(xn_tot, ab_b, &ws) ||
        !bwd_detail::chk_add(ws, h_b, &ws) ||
        !bwd_detail::chk_add(ws, extra_live, &ws)) {
      return false;
    }
    upd_fwd(ws);
    return true;
  };
  if (has_pair_trans && pt_h > 0u && !add_fwd_trans_ws(cfg.C_z, pt_h, L2, false, z_live_extra)) {
    return 0ULL;
  }
  if (has_single && cfg.H_s > 0u && cfg.D_s > 0u) {
    uint64_t bl = 0ULL, bias_b = 0ULL, sn_b = 0ULL, sn_tot = 0ULL, cs4 = 0ULL, qkvg_b = 0ULL, ws = 0ULL;
    if (!bwd_detail::chk_mul(B_u64, L_u64, &bl) ||
        (st_h > 0u && !add_fwd_trans_ws(cfg.C_s, st_h, bl, has_adaln, 0ULL)) ||
        !bwd_detail::chk_mul(cfg.C_s, 4ULL, &cs4) ||
        !bwd_detail::chk_mul3(cfg.H_s, L2, 2ULL, &bias_b) || !bwd_detail::chk_align256(bias_b, &bias_b) ||
        !bwd_detail::chk_mul3(bl, cfg.C_s, 2ULL, &sn_b) || !bwd_detail::chk_align256(sn_b, &sn_b) ||
        !bwd_detail::chk_mul(sn_b, has_adaln ? 3ULL : 1ULL, &sn_tot) ||
        !bwd_detail::chk_mul3(bl, cs4, 2ULL, &qkvg_b) || !bwd_detail::chk_align256(qkvg_b, &qkvg_b) ||
        !bwd_detail::chk_add(bias_b, sn_tot, &ws) ||
        !bwd_detail::chk_add(ws, qkvg_b, &ws) ||
        !bwd_detail::chk_add(ws, sn_b, &ws)) {
      return 0ULL;
    }
    upd_fwd(ws);
  }
  if (!bwd_detail::chk_add(fwd_base, max_fwd_sub, &fwd_ws_floor) ||
      !bwd_detail::chk_align256(fwd_ws_floor, &fwd_ws_floor)) {
    return 0ULL;
  }
  if (fwd_ws_floor > sub) sub = fwd_ws_floor;

  // Match pairformer_engine.cpp:1758-1799: (4 + 2*has_tm + 2*has_ta + has_single) Z slots
  // + (4*has_single) S slots + max(sublayer_scratch, fwd_ws_floor) + tape + 32 MiB cuBLAS ws.
  const uint64_t n_z_slots =
      4ULL + (has_tm ? 2ULL : 0ULL) + (has_ta ? 2ULL : 0ULL) + (has_single ? 1ULL : 0ULL);
  const uint64_t n_s_slots = has_single ? 4ULL : 0ULL;
  const uint64_t ta_olse_b = pf_ta_replay_olse_scratch_bytes(cfg);
  uint64_t fixed = 0ULL, s_slots = 0ULL, bwd_scratch = 0ULL, peak = 0ULL;
  if (!bwd_detail::chk_mul(z_b, n_z_slots, &fixed) ||
      !bwd_detail::chk_mul(s_b, n_s_slots, &s_slots) ||
      !bwd_detail::chk_add(fixed, s_slots, &fixed) ||
      !bwd_detail::chk_add(fixed, sub, &bwd_scratch) ||
      !bwd_detail::chk_add(bwd_scratch, ta_olse_b, &bwd_scratch) ||
      !bwd_detail::chk_align256(bwd_scratch, &bwd_scratch) ||
      !bwd_detail::chk_add(plan.total_bytes, bwd_scratch, &peak) ||
      !bwd_detail::chk_add(peak, static_cast<uint64_t>(AFM_PF_CUBLAS_WS_BYTES), &peak) ||
      !bwd_detail::chk_align256(peak, &peak)) {
    return 0ULL;
  }
  return peak;
}

// =============================================================================
// Wave 16-A: Wide TriAttn TC route classification, alias validation, route
// counters, wide TriMul geometry check, and segmented k-block checkpoint plan.
// =============================================================================

struct PfTriAttnBwdRouteStats {
  uint64_t tc_path_hits = 0ULL;
  uint64_t scalar_fallback_hits = 0ULL;
  uint64_t fast_f1_hits = 0ULL;
  uint64_t wide_f1_hits = 0ULL;
  uint64_t scalar_f1_hits = 0ULL;
  uint64_t fused_dbwb_hits = 0ULL;
  uint32_t last_route_reason = AFM_PF_GRAD_TA_FB_NONE;
  uint32_t _pad = 0u;
};

struct PfTriAttnBwdAliasPlan {
  uint8_t valid = 0u;
  uint8_t mode = 0u;  // 0=four_in_o (HD>=C_z), 1=split_oq (2*HD>=C_z), 2=seq_accum (2*HD<C_z)
  uint8_t _pad[6] = {};
  uint64_t z_b = 0ULL;
  uint64_t hd_b = 0ULL;
  uint64_t qkvg_b = 0ULL;
  uint64_t db_plane_bytes = 0ULL;
  uint64_t db_avail_bytes = 0ULL;
  uint32_t max_splits = 0u;
  uint32_t n_split_eff = 0u;
};

namespace bwd_detail {
inline std::atomic<uint64_t> g_ta_bwd_tc_hits{0ULL};
inline std::atomic<uint64_t> g_ta_bwd_scalar_hits{0ULL};
inline std::atomic<uint64_t> g_ta_bwd_fast_f1_hits{0ULL};
inline std::atomic<uint64_t> g_ta_bwd_wide_f1_hits{0ULL};
inline std::atomic<uint64_t> g_ta_bwd_scalar_f1_hits{0ULL};
inline std::atomic<uint64_t> g_ta_bwd_fused_dbwb_hits{0ULL};
inline std::atomic<uint32_t> g_ta_bwd_last_reason{AFM_PF_GRAD_TA_FB_NONE};
}  // namespace bwd_detail

inline void pf_triattn_bwd_get_route_stats(
    PfTriAttnBwdRouteStats* out, bool reset = false) noexcept {
  if (!out) return;
  if (reset) {
    out->tc_path_hits = bwd_detail::g_ta_bwd_tc_hits.exchange(0ULL, std::memory_order_relaxed);
    out->scalar_fallback_hits =
        bwd_detail::g_ta_bwd_scalar_hits.exchange(0ULL, std::memory_order_relaxed);
    out->fast_f1_hits =
        bwd_detail::g_ta_bwd_fast_f1_hits.exchange(0ULL, std::memory_order_relaxed);
    out->wide_f1_hits =
        bwd_detail::g_ta_bwd_wide_f1_hits.exchange(0ULL, std::memory_order_relaxed);
    out->scalar_f1_hits =
        bwd_detail::g_ta_bwd_scalar_f1_hits.exchange(0ULL, std::memory_order_relaxed);
    out->fused_dbwb_hits =
        bwd_detail::g_ta_bwd_fused_dbwb_hits.exchange(0ULL, std::memory_order_relaxed);
    out->last_route_reason = bwd_detail::g_ta_bwd_last_reason.exchange(
        AFM_PF_GRAD_TA_FB_NONE, std::memory_order_relaxed);
  } else {
    out->tc_path_hits = bwd_detail::g_ta_bwd_tc_hits.load(std::memory_order_relaxed);
    out->scalar_fallback_hits = bwd_detail::g_ta_bwd_scalar_hits.load(std::memory_order_relaxed);
    out->fast_f1_hits = bwd_detail::g_ta_bwd_fast_f1_hits.load(std::memory_order_relaxed);
    out->wide_f1_hits = bwd_detail::g_ta_bwd_wide_f1_hits.load(std::memory_order_relaxed);
    out->scalar_f1_hits = bwd_detail::g_ta_bwd_scalar_f1_hits.load(std::memory_order_relaxed);
    out->fused_dbwb_hits = bwd_detail::g_ta_bwd_fused_dbwb_hits.load(std::memory_order_relaxed);
    out->last_route_reason = bwd_detail::g_ta_bwd_last_reason.load(std::memory_order_relaxed);
  }
  out->_pad = 0u;
}

inline bool pf_triattn_bwd_validate_aliases(
    uint32_t L, uint32_t C_z, uint32_t H_tri, uint32_t D_tri,
    PfTriAttnBwdAliasPlan* out) noexcept {
  if (!out) return false;
  *out = PfTriAttnBwdAliasPlan{};
  if (L == 0u || C_z == 0u || H_tri == 0u || D_tri == 0u) return false;
  uint64_t L2 = 0ULL, HD = 0ULL, z_b = 0ULL, hd_b = 0ULL, qkvg_b = 0ULL;
  uint64_t db_plane = 0ULL, db_avail = 0ULL;
  if (!bwd_detail::chk_mul(L, L, &L2) ||
      !bwd_detail::chk_mul(H_tri, D_tri, &HD) ||
      !bwd_detail::chk_mul3(L2, C_z, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b) ||
      !bwd_detail::chk_mul3(L2, HD, 2ULL, &hd_b) || !bwd_detail::chk_align256(hd_b, &hd_b) ||
      !bwd_detail::chk_mul4(L2, 4ULL, HD, 2ULL, &qkvg_b) || !bwd_detail::chk_align256(qkvg_b, &qkvg_b) ||
      !bwd_detail::chk_mul3(L2, H_tri, 4ULL, &db_plane) ||
      !bwd_detail::chk_mul(z_b, 2ULL, &db_avail)) {
    return false;
  }
  if (db_plane == 0ULL || db_plane > db_avail) return false;
  uint32_t max_splits = static_cast<uint32_t>(db_avail / db_plane);
  if (max_splits == 0u) return false;
  constexpr uint64_t kTargetDbBytes = 40ULL << 20;
  uint32_t target_splits = static_cast<uint32_t>(kTargetDbBytes / db_plane);
  if (target_splits == 0u) target_splits = 1u;
  if (target_splits > 24u) target_splits = 24u;
  uint32_t n_split = max_splits;
  if (target_splits < n_split) n_split = target_splits;
  if (L < n_split) n_split = L;
  if (n_split == 0u) n_split = 1u;
  const uint32_t o_chunk = (L + n_split - 1u) / n_split;
  const uint32_t n_split_eff = (L + o_chunk - 1u) / o_chunk;
  uint64_t db_used = 0ULL;
  if (!bwd_detail::chk_mul(n_split_eff, db_plane, &db_used) || db_used > db_avail) {
    return false;
  }
  out->z_b = z_b;
  out->hd_b = hd_b;
  out->qkvg_b = qkvg_b;
  out->db_plane_bytes = db_plane;
  out->db_avail_bytes = db_avail;
  out->max_splits = max_splits;
  out->n_split_eff = n_split_eff;
  // Verify exact non-overlapping buffer aliasing across o_f32+do_f32 (4*hd_b) and qkvg (qkvg_b).
  if (hd_b >= z_b) {
    // 4 * hd_b >= 4 * z_b: t_out[0..3] all reside in o_f32 + do_f32.
    out->mode = 0u;
  } else if ((4ULL * hd_b >= 2ULL * z_b) && (qkvg_b >= 2ULL * z_b)) {
    // t_out[0..1] in o_f32 + do_f32; t_out[2..3] in qkvg.
    out->mode = 1u;
  } else {
    // Wide C_z with narrow 2*HD < C_z: sequential GEMM -> z_tmp -> FP32 dx_n_f32 (2*z_b).
    out->mode = 2u;
  }
  out->valid = 1u;
  return true;
}

// Pure C++ TriAttn backward route classifier (mirrors runtime tc_ok verbatim).
// Unlocks aligned D_tri in {16, 32, 64} with HD > C_z (e.g. C_z=256, H_tri=10/16, D_tri=32)
// and 2*HD < C_z (e.g. C_z=512, H_tri=4, D_tri=32) onto the planar Tensor-Core path.
inline uint32_t pf_triattn_bwd_classify_route(
    uint32_t L, uint32_t C_z, uint32_t H_tri, uint32_t D_tri,
    bool ptrs_aligned16 = true) noexcept {
  uint32_t reason = AFM_PF_GRAD_TA_FB_NONE;
  if (D_tri != 16u && D_tri != 32u && D_tri != 64u) {
    reason |= AFM_PF_GRAD_TA_FB_UNSUPPORTED_D;
  }
  const uint64_t HD = static_cast<uint64_t>(H_tri) * D_tri;
  if ((HD & 7ULL) != 0ULL || (C_z & 7u) != 0u || C_z == 0u || HD == 0ULL) {
    reason |= AFM_PF_GRAD_TA_FB_UNALIGNED_DIM;
  }
  if (H_tri < 1u || H_tri > 16u) {
    reason |= AFM_PF_GRAD_TA_FB_HEAD_RANGE;
  }
  if (L == 0u || L > 65535u) {
    reason |= AFM_PF_GRAD_TA_FB_L_RANGE;
  }
  if (!ptrs_aligned16) {
    reason |= AFM_PF_GRAD_TA_FB_UNALIGNED_PTR;
  }
  if (reason == AFM_PF_GRAD_TA_FB_NONE) {
    PfTriAttnBwdAliasPlan ap{};
    if (!pf_triattn_bwd_validate_aliases(L, C_z, H_tri, D_tri, &ap)) {
      reason |= AFM_PF_GRAD_TA_FB_DB_SCRATCH;
    }
  }
  return reason;
}

inline constexpr bool pf_triattn_bwd_can_fuse_dbwb(uint32_t C_z, uint32_t H_tri) noexcept {
  return (H_tri >= 1u && H_tri <= 16u) &&
         (C_z == 64u || C_z == 128u || C_z == 192u || C_z == 256u ||
          C_z == 320u || C_z == 384u || C_z == 448u || C_z == 512u);
}

inline constexpr bool pf_trimul_bwd_supported_geom(uint32_t C_z, uint32_t C_mid) noexcept {
  const bool cz_ok = (C_z == 64u || C_z == 128u || C_z == 192u || C_z == 256u ||
                      C_z == 320u || C_z == 384u || C_z == 448u || C_z == 512u);
  const bool cm_ok = (C_mid >= 64u && C_mid <= 512u && (C_mid & 63u) == 0u);
  return cz_ok && cm_ok;
}

// Segmented k-block checkpoint replay plan (exact BF16, ceil(N/k) + min(k,N) slots).
// Cuts 48-block C_z=256 L=768..1024 T0 tape from 48 slots down to e.g. 14 slots (k=8).
struct PfBwdSegmentedPlanV1 {
  uint32_t num_blocks = 0u;
  uint32_t segment_blocks = 0u;
  uint32_t num_segments = 0u;
  uint32_t num_boundary_slots = 0u;
  uint32_t num_intra_slots = 0u;
  uint32_t total_slots = 0u;
  uint64_t z_bytes = 0ULL;
  uint64_t s_bytes = 0ULL;
  uint64_t o_res_slot_bytes = 0ULL;
  uint64_t slot_bytes = 0ULL;
  uint64_t boundary_tape_bytes = 0ULL;
  uint64_t intra_tape_bytes = 0ULL;
  uint64_t total_tape_bytes = 0ULL;
  uint64_t full_t0_tape_bytes = 0ULL;
  uint64_t plan_hash_u64 = 0ULL;
  uint64_t boundary_offs[AFM_PF_MAX_BLOCKS] = {};
  uint64_t intra_offs[AFM_PF_MAX_BLOCKS] = {};
};

inline void pf_bwd_segment_range(
    const PfBwdSegmentedPlanV1& plan, uint32_t seg_idx,
    uint32_t* out_start, uint32_t* out_end) noexcept {
  if (!out_start || !out_end) return;
  const uint32_t start = seg_idx * plan.segment_blocks;
  uint32_t end = start + plan.segment_blocks;
  if (end > plan.num_blocks) end = plan.num_blocks;
  *out_start = start;
  *out_end = end;
}

inline int32_t pf_bwd_segmented_plan_v1(
    uint32_t num_blocks,
    uint32_t segment_blocks,
    uint32_t L,
    uint32_t C_z,
    uint32_t C_s,
    uint8_t has_single,
    PfBwdSegmentedPlanV1* out,
    uint32_t o_res_hd = 0u,
    uint8_t save_o_res = 0u) noexcept {
  if (!out) return AFM_PF_ERR_INVALID_ARG;
  *out = PfBwdSegmentedPlanV1{};
  if (num_blocks == 0u || num_blocks > AFM_PF_MAX_BLOCKS ||
      L == 0u || L > AFM_PF_MAX_L || C_z == 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  uint32_t k = segment_blocks;
  if (k == 0u) {
    // Default sqrt(N) balancing checkpoint storage and replay overhead.
    k = 1u;
    while (k * k < num_blocks) ++k;
  }
  if (k > num_blocks) k = num_blocks;
  const uint32_t n_seg = (num_blocks + k - 1u) / k;

  uint64_t L2 = 0ULL, z_b = 0ULL, s_b = 0ULL, o_res_b = 0ULL;
  if (!bwd_detail::chk_mul(L, L, &L2) ||
      !bwd_detail::chk_mul3(L2, C_z, 2ULL, &z_b) || !bwd_detail::chk_align256(z_b, &z_b)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  if (has_single != 0u && C_s > 0u) {
    if (!bwd_detail::chk_mul3(L, C_s, 2ULL, &s_b) || !bwd_detail::chk_align256(s_b, &s_b)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }
  if (save_o_res != 0u && o_res_hd > 0u) {
    uint64_t one_ores = 0ULL;
    if (!bwd_detail::chk_mul3(L2, o_res_hd, 2ULL, &one_ores) ||
        !bwd_detail::chk_align256(one_ores, &one_ores) ||
        !bwd_detail::chk_mul(one_ores, 2ULL, &o_res_b)) {
      return AFM_PF_ERR_OVERFLOW;
    }
  }
  uint64_t slot_b = 0ULL;
  if (!bwd_detail::chk_add(z_b, s_b, &slot_b) ||
      !bwd_detail::chk_align256(slot_b, &slot_b)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  uint64_t intra_slot_b = 0ULL;
  if (!bwd_detail::chk_add(slot_b, o_res_b, &intra_slot_b) ||
      !bwd_detail::chk_align256(intra_slot_b, &intra_slot_b)) {
    return AFM_PF_ERR_OVERFLOW;
  }
  uint64_t boundary_tot = 0ULL, intra_tot = 0ULL, total = 0ULL, full_t0 = 0ULL;
  if (!bwd_detail::chk_mul(slot_b, n_seg, &boundary_tot) ||
      !bwd_detail::chk_mul(intra_slot_b, k, &intra_tot) ||
      !bwd_detail::chk_add(boundary_tot, intra_tot, &total) ||
      !bwd_detail::chk_align256(total, &total) ||
      !bwd_detail::chk_mul(slot_b, num_blocks, &full_t0)) {
    return AFM_PF_ERR_OVERFLOW;
  }

  out->num_blocks = num_blocks;
  out->segment_blocks = k;
  out->num_segments = n_seg;
  out->num_boundary_slots = n_seg;
  out->num_intra_slots = k;
  out->total_slots = n_seg + k;
  out->z_bytes = z_b;
  out->s_bytes = s_b;
  out->o_res_slot_bytes = o_res_b;
  out->slot_bytes = slot_b;
  out->boundary_tape_bytes = boundary_tot;
  out->intra_tape_bytes = intra_tot;
  out->total_tape_bytes = total;
  out->full_t0_tape_bytes = full_t0;
  for (uint32_t s = 0u; s < n_seg; ++s) {
    out->boundary_offs[s] = static_cast<uint64_t>(s) * slot_b;
  }
  for (uint32_t j = 0u; j < k; ++j) {
    out->intra_offs[j] = boundary_tot + static_cast<uint64_t>(j) * intra_slot_b;
  }
  uint64_t h = 14695981039346656037ULL;
  h = bwd_detail::fnv1a_step(h, 0x53454731ULL);
  h = bwd_detail::fnv1a_step(h, num_blocks);
  h = bwd_detail::fnv1a_step(h, k);
  h = bwd_detail::fnv1a_step(h, L);
  h = bwd_detail::fnv1a_step(h, C_z);
  h = bwd_detail::fnv1a_step(h, C_s);
  h = bwd_detail::fnv1a_step(h, has_single);
  h = bwd_detail::fnv1a_step(h, o_res_b);
  h = bwd_detail::fnv1a_step(h, total);
  out->plan_hash_u64 = h;
  return AFM_PF_OK;
}

#if AFM_PF_BWD_HAS_CUDA

// Adjoint 1: Frozen-weight TriMul Out/In backward (LN/RMSNorm/Identity, optional biases & masks).
// swap_ab == 1 swaps (w_lp, w_lg, b_lp, b_lg) <-> (w_rp, w_rg, b_rp, b_rg) for unswapped raw weights.
int32_t pf_trimul_bwd_launch(
    const PfTriMulParams& p,
    const void* z_in,
    const void* dz_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    uint8_t swap_ab,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Same as pf_trimul_bwd_launch, exploiting a Tier-1B cached [C_mid, L, L] BF16 T_cll
// to skip the forward batched contraction GEMM.
int32_t pf_trimul_bwd_with_saved_tcll_launch(
    const PfTriMulParams& p,
    const void* z_in,
    const void* saved_t_cll_in,
    const void* dz_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    uint8_t swap_ab,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Adjoint 1b: Fused TriMul backward from saved forward intermediates (4-8 GEMMs total;
// zero branch forward recompute, division-free algebraic gate BWD, direct BF16 dx_n).
// - a_cll_in, b_cll_in: [C_mid, L, L] BF16 gated operands.
// - g_l_in, g_r_in: [L, L, C_mid] BF16 gate values (pre-sigmoid logits if gates_are_sigmoid==0,
//   post-sigmoid [0,1] values if gates_are_sigmoid!=0).
// - t_llc_in ([L, L, C_mid]) or t_cll_in ([C_mid, L, L]) are nullable (if both null, T_cll is
//   contracted from a_cll_in, b_cll_in with +1 GEMM).
// - p_o_in, g_o_in: [L, L, C_z] BF16 output gate terms (if po_is_gated_y!=0, p_o_in is y=p_o*g_o).
// - ln_in_stats_in, ln_out_stats_in: nullable [L^2, 2] FP32 (recomputed if null).
int32_t pf_trimul_bwd_from_saved_launch(
    const PfTriMulParams& p,
    const void* z_in,
    const void* a_cll_in,
    const void* b_cll_in,
    const void* g_l_in,
    const void* g_r_in,
    const void* t_llc_in,
    const void* t_cll_in,
    const void* p_o_in,
    const void* g_o_in,
    const float* ln_in_stats_in,
    const float* ln_out_stats_in,
    const void* dz_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    uint8_t swap_ab,
    uint8_t gates_are_sigmoid,
    uint8_t po_is_gated_y,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Adjoint 2: Frozen-weight SwiGLU / ReLU Transition backward (zero H-hidden tape!).
// ln_stats_in is nullable: when null (T0_BOUNDARY), (mean, rstd) are recomputed in FP32.
// ds_cond_out is optional when p.has_adaln == 1 (writes dL/ds_cond [num_tokens, C] BF16).
int32_t pf_trans_swiglu_bwd_launch(
    const PfTransParams& p,
    const void* x_in,
    const void* s_cond,
    const float* ln_stats_in,
    const void* dx_out,
    void* dx_in,
    void* ds_cond_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Adjoint 3: Zero-atomic bitwise-deterministic TriAttn Start/End backward (D_tri in {16,32,64}).
// Supports END_BIAS_NO_TRANSPOSE, pair_mask_2d, and opt-in BF16 Output-Residual Compensation
// (saved_o_res_in = bf16(O_fp32 - O_bf16), reducing dQ/dK/dB RMSE when saved_o_in is BF16).
// Saved-O/LSE contract (skips triattn_o_lse_tc_kernel when both non-null):
//   - saved_o_in, saved_o_res_in: [L, L, H_tri * D_tri] BF16 row-major [i, j, h*D + d].
//   - saved_lse_in: [L, L, H_tri] FP32 row-major [i, j, h] (NOT [H_tri, L, L]!).
//   - planar override (lse_is_log2 & 0x40 != 0): saved_o_in [H_tri, L, L, D_tri] BF16 and
//     saved_lse_in [H_tri, L, L] FP32 already in [outer, qi] orientation (e.g. ta_v6 replay).
//   - lse_is_log2 & 1: 1 = base-2 logsumexp, 0 = natural log; invalid rows <= -1e37 / >= 1e37 / non-finite.
//   - lse_is_log2 & 0x80: V1 padding-zero semantics when seq_mask_u8 != nullptr.
int32_t pf_triattn_bwd_zero_atomic_launch(
    const PfTriAttnParams& p,
    const void* z_in,
    const void* dz_out,
    void* dz_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    const void* saved_o_in,
    const void* saved_o_res_in,
    const float* saved_lse_in,
    uint8_t lse_is_log2,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Adjoint 4: Zero-atomic bitwise-deterministic Single AttentionPairBias backward.
// Computes BOTH ds_in ([B, L, C_s] BF16) AND dz_in ([L, L, C_z] BF16, via d_bias -> z_proj_w^T
// -> LN_z_bwd). When accum_dz_in != 0, adds into existing dz_in; otherwise overwrites dz_in.
int32_t pf_single_apb_bwd_launch(
    const PfSingleApbParams& p,
    const void* s_in,
    const void* s_cond,
    const void* z_in,
    const void* pair_bias_in,
    const void* ds_out,
    void* ds_in,
    void* ds_cond_out,
    void* dz_in,
    void* d_pair_bias_out,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    const void* saved_o_in,
    const void* saved_o_res_in,
    const float* saved_lse_in,
    uint8_t lse_is_log2,
    uint8_t accum_dz_in,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Internal single-block pair-stack backward helper (zero weight duplication).
// Replays TriMulOut -> TriMulIn -> [TriAttnStart -> TriAttnEnd] -> PairTrans
// [-> SingleAPB -> SingleTrans] from (z_in, s_in), then executes exact reverse
// frozen-weight backward. Reusable by Pairformer segmented replay & MSAModule.
struct PfPairBlockBwdParams {
  uint8_t has_tm = 0u;
  uint8_t has_ta = 0u;
  uint8_t has_pair_trans = 0u;
  uint8_t has_single = 0u;
  uint8_t swap_tm_in_ab = 0u;
  uint8_t save_o_res = 0u;
  uint8_t skip_fwd_replay = 0u;
  uint8_t _pad = 0u;
  PfTriMulParams tm_out{};
  PfTriMulParams tm_in{};
  PfTriAttnParams ta_start{};
  PfTriAttnParams ta_end{};
  PfTransParams pair_trans{};
  PfSingleApbParams single_apb{};
  PfTransParams single_trans{};
};

int32_t pf_pair_block_bwd_internal(
    const PfPairBlockBwdParams& bp,
    const void* z_in,
    const void* s_in,
    const void* dz_out,
    const void* ds_out,
    void* dz_in,
    void* ds_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* sub_z1,
    void* sub_z2,
    void* sub_z3,
    void* sub_z4,
    void* sub_z5,
    void* sub_s1,
    void* dz_tmp,
    void* ds_tmp,
    void* ta_o_res_slot,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept;

// Deterministic BF16 output residual compensation helper:
//   o_bf16 = bf16(o_fp32),  o_res = bf16(o_fp32 - float(o_bf16)).
int32_t pf_triattn_emit_o_and_ores_launch(
    const float* o_fp32,
    void* o_bf16_out,
    void* o_res_bf16_out,
    uint64_t elems,
    cudaStream_t stream) noexcept;

// Fused dY_proj[M, C] @ W_out[C, H] + dSwiGLU epilogue writing dAB[M, 2*H] directly
// (eliminates full [M, H] dY intermediate HBM write/read round-trip).
int32_t pf_trans_wout_dswiglu_fused_launch(
    const void* dy_proj,
    const void* w_out,
    const void* ab_in,
    void* dab_out,
    uint64_t M,
    uint32_t C,
    uint32_t H,
    cudaStream_t stream) noexcept;

#endif  // AFM_PF_BWD_HAS_CUDA

}  // namespace ariax_formers::pf
