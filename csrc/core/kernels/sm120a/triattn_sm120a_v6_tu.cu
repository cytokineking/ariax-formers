// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
//
// Wave 5-BW-TA: Exact 16-bit BF16 Blackwell sm_120a TriAttn v6 translation unit.
//
// Exports (all auto-exported by bindcraft/cuda_trunk/abi/tc2_trunk.ver):
//   - tc2_trunk_sm120a_ta_v6_warmup(int dev)
//   - tc2_trunk_sm120a_ta_v6_fwd(const Tc2TriAttnFwdArgs* args)
//   - tc2_trunk_sm120a_ta_v6_bwd(const Tc2TriAttnBwdArgs* args)
//   - tc2_trunk_sm120a_ta_v6_fwd_scratch_bytes(int L, int save_for_bwd, int has_bias_in)
//   - tc2_trunk_sm120a_ta_v6_bwd_scratch_bytes(int L, int tape_mode, int db_atomic)
//   - tc2_trunk_sm120a_ta_v6_fwd_cabi(...)
//   - tc2_trunk_sm120a_ta_v6_bwd_cabi(...)
//
// Compatible with W4-1B TAPE_KVO layout inside Tc2BlockTapeDesc::ta_qkvg[idx]:
//   [K(align256(T*128*2)), V(align256(T*128*2))] + ta_o + ta_bias + ta_lse + ta_st_in.
// Supports L in [64, 1920] (incl. non-%8 odd L via padded bias/db scratch), ending in {0,1},
// add_residual in {0,1}, save_for_bwd in {0,1}, add_dz in {0,1}, exact keep_u8 (L*128),
// masked-NaN + all-dead rows. Zero cudaMalloc / zero ScratchPool; CMDBUF=1 CUDA-Graph safe.

#include "afm_env.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "../../abi/tc2_arch_ops.h"
#include "triattn_sm120a_v6.cuh"

namespace {

using tc2_ta_v6_sm120::B1Params;
using tc2_ta_v6_sm120::B3Mxfp8Params;
using tc2_ta_v6_sm120::B3Params;
using tc2_ta_v6_sm120::BiasStatsParams;
using tc2_ta_v6_sm120::F3Mxfp8Params;
using tc2_ta_v6_sm120::F3Params;
using tc2_ta_v6_sm120::FastDiv;
using tc2_ta_v6_sm120::KvbParams;
using tc2_ta_v6_sm120::RuntimeCache;
using tc2_ta_v6_sm120::Sm120TriAttnWeights;
using tc2_ta_v6_sm120::bf;
using tc2_ta_v6_sm120::kB1Smem;
using tc2_ta_v6_sm120::kB3Smem;
using tc2_ta_v6_sm120::kD;
using tc2_ta_v6_sm120::kDkvSmem;
using tc2_ta_v6_sm120::kDqR3Smem;
using tc2_ta_v6_sm120::kDqSmem;
using tc2_ta_v6_sm120::kF2Smem;
using tc2_ta_v6_sm120::kF3Smem;
using tc2_ta_v6_sm120::kH;
using tc2_ta_v6_sm120::kKvbSmem;
using tc2_ta_v6_sm120::kKvbW64Smem;
using tc2_ta_v6_sm120::kKvbW64TrSmem;
using tc2_ta_v6_sm120::unpack_sm120_ta_weights;
using tc2_ta_v6_sm120::v6_b1_compact_kernel;
using tc2_ta_v6_sm120::v6_b1_db_ln_end_kernel;
using tc2_ta_v6_sm120::v6_b3_chunk_kernel;
using tc2_ta_v6_sm120::v6_b3_chunk_mxfp8_kernel;
using tc2_ta_v6_sm120::v6_bias_stats_kernel;
using tc2_ta_v6_sm120::v6_bias_stats_tiled_kernel;
using tc2_ta_v6_sm120::v6_bias_transpose_kernel;
using tc2_ta_v6_sm120::resolve_end_bias_no_transpose;
using tc2_ta_v6_sm120::v6_dkv_chunk_sw2_kernel;
using tc2_ta_v6_sm120::v6_dq_chunk_kernel;
using tc2_ta_v6_sm120::v6_dq_chunk_ld_kernel;
using tc2_ta_v6_sm120::v6_dq_r3_kernel;
using tc2_ta_v6_sm120::v6_f2_chunk_kernel;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
using tc2_ta_v6_sm120::kF2TmaSmem;
using tc2_ta_v6_sm120::make_tma_bf16_map;
using tc2_ta_v6_sm120::tma_encoder;
using tc2_ta_v6_sm120::v6_f2_tma_kernel;
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
using tc2_ta_v6_sm120::kKvbTmaSmem;
using tc2_ta_v6_sm120::v6_kvb_w32_tma_kernel;
#endif
#endif
using tc2_ta_v6_sm120::v6_f3_chunk_kernel;
using tc2_ta_v6_sm120::v6_f3_chunk_mxfp8_kernel;
using tc2_ta_v6_sm120::v6_kvb_chunk_kernel;
using tc2_ta_v6_sm120::v6_kvb_w64_512t_kernel;
using tc2_ta_v6_sm120::v6_mark_fallback_done_kernel;
using tc2_ta_v6_sm120::v6_pack_wo_t_kernel;
using tc2_ta_v6_sm120::v6_pad_bias_kernel;
using tc2_ta_v6_sm120::v6_scan_nonfin_u4_kernel;
using tc2_ta_v6_sm120::v6_unpack_dbias_v4_32x64_kernel;
using tc2_ta_v6_sm120::kBwd1pCpSmem;
using tc2_ta_v6_sm120::kF2F3CpSmem;
using tc2_ta_v6_sm120::v6_f2f3_cp_kernel;
using tc2_ta_v6_sm120::v6_ta_bwd_1pass_bq32_r2_cp_kernel;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
using tc2_ta_v6_sm120::kBwd1pSmem;
using tc2_ta_v6_sm120::kF2TmaSmem3;
using tc2_ta_v6_sm120::kF2Tma128Smem;
using tc2_ta_v6_sm120::kF2Tma128Smem3;
using tc2_ta_v6_sm120::kF2Tma128Bn64Smem;
using tc2_ta_v6_sm120::kMaxDynSmem99K;
using tc2_ta_v6_sm120::make_tma_typed_map;
using tc2_ta_v6_sm120::v6_f2_tma_bn64_kernel;
using tc2_ta_v6_sm120::v6_ta_bwd_1pass_bq32_r2_tma_kernel;
#endif

static constexpr int kMinL = 64;
static constexpr int kMaxL = 1920;
// W8-BW-2 + W10C L2-tuned chunk budgets (empirically swept on PRO 6000 128 MiB & 5090 96 MiB L2):
//   L=320 -> C=160 (-2.7% vs 320), L=464 -> C=94 (-15.2% rec0 / -9.8% rec1 vs 232; 2.00 exact f2 waves!),
//   L=512 -> C=86 (-7.2% vs 172), L=624 -> C=104 (6 exact chunks, global optimum on PRO 6000).
static constexpr uint64_t kL2FwdMidBudgetBytes = 64ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kL2FwdLongBudgetBytes = 88ULL * 1024ULL * 1024ULL;
static constexpr uint64_t kL2BwdBudgetBytes = 104ULL * 1024ULL * 1024ULL;

static inline uint64_t fwd_mid_l2_budget_bytes() noexcept {
  static const uint64_t val = []() noexcept -> uint64_t {
    const char* v = std::getenv("TC2_TRUNK_BW_TA_FWD_MID_MB");
    if (!v || !v[0]) return kL2FwdMidBudgetBytes;
    const long mb = std::strtol(v, nullptr, 10);
    if (mb >= 32 && mb <= 256) return (uint64_t)mb * 1024ULL * 1024ULL;
    return kL2FwdMidBudgetBytes;
  }();
  return val;
}

static inline uint64_t align256_u64(uint64_t x) noexcept {
  return (x + 255ULL) & ~255ULL;
}

static inline bool is_aligned_ptr(const void* p, uintptr_t align) noexcept {
  return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

static inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0 && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}

static inline bool ranges_overlap(
    const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return pa < pb + b_bytes && pb < pa + a_bytes;
}

static inline bool slice_valid(
    const void* base, uint64_t total_bytes, const Tc2TapeSlice& s,
    uint64_t min_bytes, bool required) noexcept {
  if (s.bytes == 0) return !required;
  if (!base) return false;
  if ((s.offset & 15ULL) != 0ULL) return false;
  if (s.bytes < min_bytes) return false;
  if (s.offset > total_bytes || s.bytes > total_bytes - s.offset) return false;
  return true;
}

static inline bool tape_slices_disjoint(
    const void* base, const Tc2TapeSlice* slices, int count) noexcept {
  if (!base) return true;
  const uint8_t* b = static_cast<const uint8_t*>(base);
  for (int i = 0; i < count; ++i) {
    if (slices[i].bytes == 0) continue;
    for (int j = i + 1; j < count; ++j) {
      if (slices[j].bytes == 0) continue;
      if (ranges_overlap(b + slices[i].offset, slices[i].bytes,
                         b + slices[j].offset, slices[j].bytes)) {
        return false;
      }
    }
  }
  return true;
}

struct BumpAlloc {
  uint8_t* base = nullptr;
  uint64_t cap = 0;
  uint64_t off = 0;

  template <typename T>
  T* take(uint64_t count, bool* ok) noexcept {
    if (count == 0) return nullptr;
    if (!base) { *ok = false; return nullptr; }
    uint64_t bytes = 0;
    if (!checked_mul_u64(count, sizeof(T), &bytes)) { *ok = false; return nullptr; }
    const uint64_t aligned = align256_u64(bytes);
    if (aligned < bytes || off > cap || aligned > cap - off) { *ok = false; return nullptr; }
    T* ptr = reinterpret_cast<T*>(base + off);
    off += aligned;
    return ptr;
  }
};

static inline int balance_chunk(int L, int c_max, int gran) noexcept {
  if (c_max >= L) return L;
  if (c_max < gran) c_max = gran;
  const int nch = (L + c_max - 1) / c_max;
  int c = (L + nch - 1) / nch;
  c = ((c + gran - 1) / gran) * gran;
  if (c > c_max) c = (c_max / gran) * gran;
  if (c < gran) c = gran;
  if (c > L) c = L;
  return c;
}

static inline int resolve_v6_tape_mode(uint8_t rsv) noexcept {
  // Matches W4-1B immutable per-call flag convention in Tc2TriAttn{Fwd,Bwd}Args::reserved:
  // bit 0: explicit flag set; bits 1..2: requested tape_mode (0=KVO, >=1=QKVG).
  // Default (reserved == 0): 1 (auto-enable QKVG whenever ta_qkvg slice holds 4x pair).
  if ((rsv & 0x01u) != 0u) {
    return (((rsv >> 1) & 0x03u) != 0u) ? 1 : 0;
  }
  return 1;
}

static inline bool resolve_v6_inline_bt(uint8_t rsv) noexcept {
  // Explicit producer+consumer opt-in via reserved bit 0x08 (matching ta_args_flags in
  // evoformer_48.cpp:1073). Never infer bias_t validity solely from TC2_SAVE_LN_STATS +
  // slice size, since bias-seam / legacy fwd paths leave ln_stats[2..3] uninitialized.
  return ((rsv & 0x01u) != 0u) && ((rsv & 0x08u) != 0u);
}

// Compute optimal fwd chunk row count fitting both 128 MiB L2 and caller scratch_bytes.
// Returns 0 if even C=2 cannot fit inside scratch_bytes.
static inline int round_up_8(int L) noexcept {
  return (L + 7) & ~7;
}

static inline int round_up_32(int L) noexcept {
  return (L + 31) & ~31;
}

static inline int round_up_64(int L) noexcept {
  return (L + 63) & ~63;
}

static inline int choose_fwd_chunk_rows(
    int L, bool need_qg_ring, bool need_kr_vr, bool need_or, bool alloc_bias, bool alloc_stats,
    uint64_t scratch_bytes) noexcept {
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  const int bias_ld = round_up_8(L);
  const bool pad_bias = (bias_ld != L);
  const uint64_t fixed =
      (alloc_bias ? align256_u64((uint64_t)kH * T * sizeof(bf)) : 0ULL) +
      (pad_bias ? align256_u64((uint64_t)kH * (uint64_t)L * (uint64_t)bias_ld * sizeof(bf)) : 0ULL) +
      (alloc_stats ? align256_u64(2ULL * T * sizeof(float)) : 0ULL);
  if (scratch_bytes < fixed) return 0;
  const uint64_t avail = scratch_bytes - fixed;

  const int n_ring = (need_qg_ring ? 2 : 0) + (need_kr_vr ? 2 : 0) + (need_or ? 1 : 0);
  const uint64_t full_need = (uint64_t)n_ring * align256_u64(T * (uint64_t)kD * sizeof(bf));
  if (L <= 256 && avail >= full_need) {
    return L;
  }

  // L2 target: mid-L (<=512) fits 5-ring + x/out inside 96/128 MiB L2 (64 MiB default -> C=160@320,
  // C=94@464, C=86@512); long-L (>512) keeps 88 MiB (C=104 exact x6 @ L=624).
  const uint64_t l2_per_row = 5ULL * (uint64_t)L * (uint64_t)kD * sizeof(bf);
  const uint64_t l2_budget = (L <= 512) ? fwd_mid_l2_budget_bytes() : kL2FwdLongBudgetBytes;
  const int c_cap = (L <= 512) ? 320 : 128;
  int c_l2 = (int)(l2_budget / l2_per_row);
  if (c_l2 > c_cap) c_l2 = c_cap;
  c_l2 = (c_l2 / 2) * 2;
  if (c_l2 < 2) c_l2 = 2;

  if (n_ring == 0) {
    return (L <= 256) ? L : balance_chunk(L, c_l2, 2);
  }

  // Exact fit check before worst-case sc_pad subtraction so calc_fwd_scratch_bytes yields exact C (e.g. C=94 @ L=464).
  const int c_bal_l2 = balance_chunk(L, c_l2, 2);
  const uint64_t need_l2 =
      (uint64_t)n_ring * align256_u64((uint64_t)c_bal_l2 * (uint64_t)L * (uint64_t)kD * sizeof(bf));
  if (L > 256 && avail >= need_l2) {
    return c_bal_l2;
  }

  // Scratch cap: match BumpAlloc exact aligned sum (no pessimistic blanket pad rejection).
  const uint64_t row_bytes = (uint64_t)n_ring * (uint64_t)L * (uint64_t)kD * sizeof(bf);
  int c_sc = (int)std::min<uint64_t>((uint64_t)L, avail / row_bytes);
  c_sc = (c_sc / 2) * 2;
  while (c_sc >= 2 &&
         (uint64_t)n_ring * align256_u64((uint64_t)c_sc * (uint64_t)L * (uint64_t)kD * sizeof(bf)) > avail) {
    c_sc -= 2;
  }
  if (c_sc < 2) return 0;

  if (L <= 256) {
    return std::min(L, c_sc);
  }
  const int c_lim = std::min(c_l2, c_sc);
  return balance_chunk(L, c_lim, 2);
}

// Compute optimal bwd chunk row count fitting both 128 MiB L2 and caller scratch_bytes.
// For L <= 640, prefers single-chunk C = L when caller scratch fits (eliminates b1_db_ln_end
// 300 MB HBM pass and chunk boundary waves -> -188 us @ L=624, fits inside planner's 713 MB!).
// Returns 0 if even C=4 cannot fit inside scratch_bytes.
static inline int choose_bwd_chunk_rows(
    int L, bool recomp_qg, bool alloc_bias_t, uint64_t scratch_bytes,
    bool extra_dq_f32 = false) noexcept {
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  const int bias_ld = round_up_8(L);
  const bool pad_bias = (bias_ld != L);
  const uint64_t b_pad_bytes = (uint64_t)kH * (uint64_t)L * (uint64_t)bias_ld;
  const uint64_t fixed =
      align256_u64(b_pad_bytes * sizeof(float)) +                                 // db_f32 (db_ld = round_up_8(L))
      align256_u64((uint64_t)kD * (uint64_t)kD * sizeof(bf)) +                    // wo_t (32 KiB)
      256ULL +                                                                    // g_info[4] (invocation-owned)
      (pad_bias ? align256_u64(b_pad_bytes * sizeof(bf)) : 0ULL) +                // bias_pad
      (alloc_bias_t ? align256_u64(b_pad_bytes * sizeof(bf)) : 0ULL) +            // bias_t (padded ld)
      ((!alloc_bias_t && pad_bias) ? align256_u64(b_pad_bytes * sizeof(bf)) : 0ULL);  // bt_pad if caller passes bias_t_in
  if (scratch_bytes < fixed) return 0;
  const uint64_t avail = scratch_bytes - fixed;

  const int n_bf_ring = 5 + (recomp_qg ? 1 : 0) + (extra_dq_f32 ? 1 : 0);  // [q], dov, dxg, dq(+f32), dk, dv
  const uint64_t full_need =
      (uint64_t)n_bf_ring * align256_u64(T * (uint64_t)kD * sizeof(bf)) +
      align256_u64((uint64_t)kH * T * sizeof(float));
  if (L <= 640 && avail >= full_need) {
    return L;
  }

  // L2 target: ring (n_bf_ring) + K/V tape chunks (2) + delta fit inside ~104 MiB.
  const uint64_t l2_per_row =
      (uint64_t)(n_bf_ring + 2) * (uint64_t)L * (uint64_t)kD * sizeof(bf) +
      (uint64_t)kH * (uint64_t)L * sizeof(float);
  int c_l2 = (int)(kL2BwdBudgetBytes / l2_per_row);
  if (c_l2 > 128) c_l2 = 128;
  c_l2 = (c_l2 / 4) * 4;
  if (c_l2 < 4) c_l2 = 4;

  const uint64_t row_bytes =
      (uint64_t)n_bf_ring * (uint64_t)L * (uint64_t)kD * sizeof(bf) +
      (uint64_t)kH * (uint64_t)L * sizeof(float);
  int c_sc = (int)std::min<uint64_t>((uint64_t)L, avail / row_bytes);
  c_sc = (c_sc / 4) * 4;
  auto bwd_ring_bytes = [&](int c) noexcept -> uint64_t {
    const uint64_t Tc = (uint64_t)c * (uint64_t)L;
    return (uint64_t)n_bf_ring * align256_u64(Tc * (uint64_t)kD * sizeof(bf)) +
           align256_u64((uint64_t)kH * Tc * sizeof(float));
  };
  while (c_sc >= 4 && bwd_ring_bytes(c_sc) > avail) {
    c_sc -= 4;
  }
  if (c_sc < 4) return 0;

  if (L <= 256) {
    return std::min(L, c_sc);
  }
  const int c_lim = std::min(c_l2, c_sc);
  return balance_chunk(L, c_lim, 4);
}

static inline uint64_t calc_fwd_scratch_bytes(int L, bool save_for_bwd, bool has_bias_in) noexcept {
  if (L < kMinL || L > kMaxL) return 0;
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  const int bias_ld = round_up_8(L);
  const uint64_t b_pad = (bias_ld != L) ? align256_u64((uint64_t)kH * (uint64_t)L * (uint64_t)bias_ld * sizeof(bf)) : 0ULL;
  if (L <= 256) {
    const uint64_t n_ring = save_for_bwd ? 2ULL : 5ULL;  // Q,G (+ K,V,O when !save)
    return n_ring * align256_u64(T * (uint64_t)kD * sizeof(bf)) +
           (has_bias_in ? 0ULL : align256_u64((uint64_t)kH * T * sizeof(bf))) +
           b_pad;
  }
  const uint64_t l2_budget = (L <= 512) ? fwd_mid_l2_budget_bytes() : kL2FwdLongBudgetBytes;
  const int c_cap = (L <= 512) ? 320 : 128;
  const int c = balance_chunk(
      L, std::min(c_cap, std::max(2, (int)((l2_budget / (5ULL * (uint64_t)L * kD * sizeof(bf))) & ~1ULL))), 2);
  const uint64_t Tc = (uint64_t)c * (uint64_t)L;
  const uint64_t n_ring = save_for_bwd ? 3ULL : 5ULL;  // Q,G,O (+ K,V when !save)
  return n_ring * align256_u64(Tc * (uint64_t)kD * sizeof(bf)) +
         (has_bias_in ? 0ULL : align256_u64((uint64_t)kH * T * sizeof(bf))) +
         b_pad +
         align256_u64(2ULL * T * sizeof(float));
}

static inline uint64_t calc_bwd_scratch_bytes(int L, int tape_mode) noexcept {
  if (L < kMinL || L > kMaxL) return 0;
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  const int bias_ld = round_up_8(L);
  const uint64_t b_pad_elems = (uint64_t)kH * (uint64_t)L * (uint64_t)bias_ld;
  const uint64_t b_pad_extra = (bias_ld != L) ? align256_u64(b_pad_elems * sizeof(bf)) : 0ULL;
  const uint64_t g_info_b = 256ULL;
  const bool recomp_qg = (tape_mode == 0);
  const uint64_t n_bf = recomp_qg ? 6ULL : 5ULL;
  const uint64_t wo_t_b = align256_u64((uint64_t)kD * (uint64_t)kD * sizeof(bf));
  if (L <= 640) {
    return n_bf * align256_u64(T * (uint64_t)kD * sizeof(bf)) +
           align256_u64((uint64_t)kH * T * sizeof(float)) +        // delta
           align256_u64(b_pad_elems * sizeof(bf)) +                // bias_t
           align256_u64(b_pad_elems * sizeof(float)) +             // db_f32
           b_pad_extra +
           wo_t_b +
           g_info_b;
  }
  const uint64_t per_row = (n_bf + 2ULL) * (uint64_t)L * kD * sizeof(bf) + (uint64_t)kH * (uint64_t)L * sizeof(float);
  const int c = balance_chunk(L, std::min(128, std::max(4, (int)((kL2BwdBudgetBytes / per_row) & ~3ULL))), 4);
  const uint64_t Tc = (uint64_t)c * (uint64_t)L;
  return n_bf * align256_u64(Tc * (uint64_t)kD * sizeof(bf)) +
         align256_u64((uint64_t)kH * Tc * sizeof(float)) +
         align256_u64(b_pad_elems * sizeof(bf)) +
         align256_u64(b_pad_elems * sizeof(float)) +
         b_pad_extra +
         wo_t_b +
         g_info_b;
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
extern "C" __attribute__((weak)) int tc2_sm120a_bw_tma_enabled() noexcept;

static inline bool bw_tma_enabled() noexcept {
  static const bool on = []() noexcept {
    if (&tc2_sm120a_bw_tma_enabled != nullptr) return tc2_sm120a_bw_tma_enabled() != 0;
    const char* v = std::getenv("BC2_CUDA_BW_TMA");
    return (!v || !v[0]) ? true : (v[0] != '0');
  }();
  return on;
}

static inline bool is_sm120_plus(int dev) noexcept {
  static std::atomic<int> cached[64] = {};
  if (dev >= 0 && dev < 64) {
    const int c = cached[dev].load(std::memory_order_relaxed);
    if (c > 0) return c == 2;
  }
  int maj = 0;
  const bool ok = (dev >= 0 &&
                   cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   maj >= 12);
  if (dev >= 0 && dev < 64) cached[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
  return ok;
}

static inline bool bwd_1pass_enabled() noexcept {
  static const bool on = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_BW_TA_1PASS", "TC2_TRUNK_BW_TA_1PASS");
    return (!v || !v[0]) ? true : (v[0] != '0');
  }();
  return on;
}

// Default OFF (opt-in =1): under cold-L2 128 MiB full-C-ABI Fwd on RTX 5090, NKV=3 regressed
// -0.1%..-2.0% vs NKV=2 across L=195..640 (L=195 0.980x, L=256 0.989x, L=320 0.993x).
// Intentionally cached in a static const bool (zero getenv in hot/CUDA-graph capture paths):
// cert/benchmark scripts testing AFM_BW_TA_F2_K3=1 MUST invoke a fresh subprocess.
static inline bool f2_k3_enabled() noexcept {
  static const bool on = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_BW_TA_F2_K3", "TC2_TRUNK_BW_TA_F2_K3");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
  }();
  return on;
}

// Orthogonal 2x2 ablation overrides for F2 TMA on Blackwell (cached once, zero getenv in hot/capture paths):
//   AFM_BW_TA_F2_BM:       "64" or "128" (unset = auto: BM=128 when L>=800 & >=2 waves)
//   AFM_BW_TA_F2_K3:       "2"/"0" = NKV=2, "3"/"1" = NKV=3 (unset = auto)
//   AFM_BW_TA_F2_BM128_K3: "0" = force K2, "1" = force K3 (unset = auto: K2; W9.5 live Blackwell win)
static inline int f2_bm_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_BW_TA_F2_BM", "TC2_TRUNK_BW_TA_F2_BM");
    if (!v || !v[0]) return 0;
    if (v[0] == '6' && v[1] == '4' && v[2] == '\0') return 64;
    if (v[0] == '1' && v[1] == '2' && v[2] == '8' && v[3] == '\0') return 128;
    return 0;
  }();
  return mode;
}

static inline int f2_k3_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_BW_TA_F2_K3", "TC2_TRUNK_BW_TA_F2_K3");
    if (!v || !v[0] || v[1] != '\0') return 0;
    if (v[0] == '0' || v[0] == '2') return 2;
    if (v[0] == '1' || v[0] == '3') return 3;
    return 0;
  }();
  return mode;
}

static inline int f2_bm128_k3_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_BW_TA_F2_BM128_K3", "TC2_TRUNK_BW_TA_F2_BM128_K3");
    if (!v || !v[0] || v[1] != '\0') return -1;
    if (v[0] == '0') return 0;
    if (v[0] == '1') return 1;
    return -1;
  }();
  return mode;
}

struct F2TmaCfg {
  int bm;
  int nkv;
};

static inline F2TmaCfg resolve_f2_tma_cfg(
    int L, int rc, int nsm, int bm_env, int k3_env, int bm128_k3_env) noexcept {
  const uint64_t g128 =
      static_cast<uint64_t>(kH) *
      static_cast<uint64_t>((L + 127) / 128) *
      static_cast<uint64_t>((rc + 1) / 2);
  const bool auto_bm128 =
      (L >= 800) && (rc >= 2) && (g128 >= static_cast<uint64_t>(4 * nsm));
  const bool use_bm128 = (bm_env == 64) ? false : ((bm_env == 128) ? true : auto_bm128);
  if (use_bm128) {
    int nkv = 2;
    if (bm128_k3_env == 0) nkv = 2;
    else if (bm128_k3_env == 1) nkv = 3;
    else if (k3_env == 2) nkv = 2;
    else if (k3_env == 3) nkv = 3;
    // W9.5 live Blackwell A/B: BM=128, NKV=2 (1,505.34 ms) beats NKV=3 (1,520.92 ms)
    // by -15.59 ms (cos = 1.0); AFM_BW_TA_F2_BM128_K3=1 still opts back into NKV=3.
    else nkv = 2;
    return F2TmaCfg{128, nkv};
  }
  return F2TmaCfg{64, (k3_env == 3) ? 3 : 2};
}

// W10-D cached env selector for BN=64 F2 TMA kernel (zero getenv in hot/capture paths):
//   AFM_BW_TA_F2_BN: "32" = W9.5 baseline bm128_nkv2, "64" = BM=128 BN=64 NKV=2,
//                    unset = auto (64 when bm==128 && L>=800 && rc>=2 && >=2 waves).
static inline int f2_bn_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_BW_TA_F2_BN", "TC2_TRUNK_BW_TA_F2_BN");
    if (!v || !v[0]) return 0;
    if (v[0] == '3' && v[1] == '2' && v[2] == '\0') return 32;
    if (v[0] == '6' && v[1] == '4' && v[2] == '\0') return 64;
    return 0;
  }();
  return mode;
}

static inline int resolve_f2_tma_bn(
    int bm, int L, int rc, int nsm, int bn_env) noexcept {
  if (bm != 128) return 32;
  if (bn_env == 32) return 32;
  if (bn_env == 64) return 64;
  const uint64_t g128 =
      static_cast<uint64_t>(kH) *
      static_cast<uint64_t>((L + 127) / 128) *
      static_cast<uint64_t>((rc + 1) / 2);
  return ((L >= 800) && (rc >= 2) && (g128 >= static_cast<uint64_t>(4 * nsm))) ? 64 : 32;
}
#endif

// W10-D cached env selector for v6_kvb dispatch (zero getenv in hot/capture paths):
//   AFM_BW_TA_KVB_MODE: "0" = W9 baseline (w32_tma L<=256, chunk L>256),
//                       "1" = W10 v6_kvb_w64_512t (when !stats_in && !emit_b && !emit_bt),
//                       "2" = force v6_kvb_w32_tma_kernel on sm_120+,
//                       unset = auto (1 for L>256 when !stats_in && !emit_b && !emit_bt, else 0).
static inline int kvb_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_BW_TA_KVB_MODE", "TC2_TRUNK_BW_TA_KVB_MODE");
    if (!v || !v[0] || v[1] != '\0') return -1;
    if (v[0] == '0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    return -1;
  }();
  return mode;
}

static inline int resolve_kvb_route(
    int L, bool sm120_tma_ok, bool can_w64, int mode_env) noexcept {
  // Returns: 0 = v6_kvb_chunk_kernel, 1 = v6_kvb_w64_512t_kernel, 2 = v6_kvb_w32_tma_kernel.
  if (mode_env == 0) return (L <= 256 && sm120_tma_ok) ? 2 : 0;
  if (mode_env == 1) return can_w64 ? 1 : ((L <= 256 && sm120_tma_ok) ? 2 : 0);
  if (mode_env == 2) return sm120_tma_ok ? 2 : 0;
  if (L > 256 && can_w64) return 1;
  return (L <= 256 && sm120_tma_ok) ? 2 : 0;
}

// W9-A: Default ON (1): fuse stats out of Pass 0 bias_stats (skip Pass 0 entirely when !emit_b;
// skip stats HBM write/read when emit_b by computing exact two-pass FP32 mean/rstd in registers
// inside v6_kvb; use 32x32 SMEM-tiled coalesced bias_stats with .cs x loads for ending==1).
// Set AFM_BW_TA_FUSE_BIAS_STATS=0 for legacy 2-kernel Pass 0 path (live A/B).
static inline bool fuse_bias_stats_enabled() noexcept {
  static const bool on = []() noexcept {
    const char* v = ariax_formers::afm_getenv(
        "AFM_BW_TA_FUSE_BIAS_STATS", "TC2_TRUNK_BW_TA_FUSE_BIAS_STATS");
    return (!v || !v[0]) ? true : (v[0] != '0');
  }();
  return on;
}

// W16-2 Sub-Win A: portable cp.async 1-pass TriAttn Bwd for sm_80/86/89.
// Default/auto (unset or =1): ON for L in [320, 512] (V16-QUAL-L40S wins -26.83 ms @ 457_p480,
// -5.87 ms @ 500_b1; L in [600, 640] falls back to 2-pass to cure +139..+236 ms L2 thrash).
// =0 forces OFF; =2 forces ON without the 512 upper cap (diagnostic override).
static inline int sm89_ta_1pass_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM89_TA_1PASS", "TC2_TRUNK_SM89_TA_1PASS");
    if (!v || !v[0]) return 1;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == '2' && v[1] == '\0') return 2;
    return 1;
  }();
  return mode;
}

static inline bool sm89_ta_1pass_enabled() noexcept {
  return sm89_ta_1pass_mode() != 0;
}

// W16-2 Sub-Win B: sm_120a sB(qt+1) reuse + fused scan_nonfin in v6_b3_chunk_kernel (opt-out =0).
static inline bool sm120_ta_1pass_v2_enabled() noexcept {
  static const bool on = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM120_TA_1PASS_V2", "TC2_TRUNK_SM120_TA_1PASS_V2");
    return (!v || !v[0]) ? true : (v[0] != '0');
  }();
  return on;
}

// W16-2 Sub-Win C: sWo-pinned cp.async F2+F3 fusion (0.0 ULP bit-exact).
// Default auto (-1): ON for non-sm_120a where L in [576, 768] (L40S 1.086-1.192x, 0 B spills);
// OFF on sm_120a (lost 0.87-0.94x vs 4 CTAs/SM F2 + L2-hot F3). Override with =0 or =1.
static inline int sm120_ta_f2f3_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = ariax_formers::afm_getenv("AFM_SM120_TA_F2F3", "TC2_TRUNK_SM120_TA_F2F3");
    if (!v || !v[0]) return -1;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    return -1;
  }();
  return mode;
}

// 0 = force R=4, 1 = force R=3, 2 = auto (R=3 on PRO 6000 winners: K-tail L%32!=0 && L<=512 && rc>=3).
static inline int dq_r3_mode() noexcept {
  static const int mode = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_BW_TA_DQ_R3");
    if (!v || !v[0]) return 2;
    if (v[0] == '0' && v[1] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    return 2;
  }();
  return mode;
}

// Default OFF (opt-in =1): v6_f2_tma lazy8 is numerically sound (o_cos=0.99999945, lse_md=4e-6),
// saves -3.4 ms GPU (-4.1 ms E2E) at L=617, but shifts 1 ULP in BF16 (dL=0.080, gcos=0.35 on chaotic
// 48-block L=457 nr=1). Keeping default 0 guarantees dL=0.000000, kabCA=0.0000 A, gcos>=0.9998 vs T55.
static inline bool lazy_sm_enabled() noexcept {
  static const bool on = []() noexcept {
    const char* v = std::getenv("TC2_TRUNK_BW_TA_LAZY_SM");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
  }();
  return on;
}

// Clean, NaN-safe 2D pair_mask_2d-aware Flash-TriAttn F2 fallback kernel for V1_SM120A.
// Zero overhead when pair_mask_2d == nullptr (never launched on the standard path).
// Exact layout parity with v6_f2_chunk_kernel: o[h, row_loc, aq, 32], lse = m + log2f(l).
// Masks key pair (transposed ? (k*L + outer) : (outer*L + k)), zeroing masked K/V rows
// before MMA so masked NaN/Inf values never leak; all-masked rows emit exact 0.0f.
// Static SMEM: 16,448 B (<= 48 KiB, >= 4 CTAs/SM, 0 B spills).
template <bool SAVE_O>
__global__ void __launch_bounds__(128, 2)
v6_f2_pairmask2d_kernel(
    const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
    const bf* __restrict__ b, const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ o, float* __restrict__ lse,
    uint32_t q_head_stride, uint32_t q_off,
    uint32_t kv_head_stride, uint32_t kv_off,
    int L, int row_off, int row_cnt, int bias_ld, int transposed) {
  constexpr int BM = 64, BN = 32;
  __shared__ __align__(128) bf sK[2][BN][32];
  __shared__ __align__(128) bf sV[2][BN][32];
  __shared__ __align__(128) bf sB[2][BM][BN];
  __shared__ uint8_t sValid[2][BN];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g8 = lane >> 2;
  const int q4 = lane & 3;
  const int h = blockIdx.x;
  const int q0 = blockIdx.y * BM;
  const int row_loc = blockIdx.z;
  if (h >= kH || q0 >= L || row_loc >= row_cnt) return;

  const int outer = row_off + row_loc;
  const int bld = (bias_ld > 0) ? bias_ld : L;
  const uint32_t Tc = static_cast<uint32_t>(row_cnt) * static_cast<uint32_t>(L);
  const bf* qh = q + (static_cast<size_t>(h) * q_head_stride + q_off + static_cast<size_t>(row_loc) * L) * 32u;
  const bf* kh = k + (static_cast<size_t>(h) * kv_head_stride + kv_off + static_cast<size_t>(row_loc) * L) * 32u;
  const bf* vh = v + (static_cast<size_t>(h) * kv_head_stride + kv_off + static_cast<size_t>(row_loc) * L) * 32u;
  const bf* bh = b + static_cast<size_t>(h) * static_cast<size_t>(L) * static_cast<size_t>(bld) +
                 static_cast<size_t>(q0) * static_cast<size_t>(bld);
  o += (static_cast<size_t>(h) * Tc + static_cast<size_t>(row_loc) * L) * 32u;
  if constexpr (SAVE_O) {
    lse += (static_cast<size_t>(h) * L + static_cast<size_t>(outer)) * L;
  }

  // Stage Q[64, 32] through sK[0..1] into persistent registers.
  for (int idx = tid; idx < BM * 4; idx += 128) {
    const int r = idx >> 2;
    const int g = idx & 3;
    const int st = r >> 5;
    const int rr = r & 31;
    const bool lv = (q0 + r < L);
    const uint32_t dst = tc2_ta_v6_sm120::smem_u32(reinterpret_cast<bf*>(sK[st]) + (tc2_ta_v6_sm120::swz32(rr, g) >> 1));
    tc2_ta_v6_sm120::cp16_z(dst, lv ? (qh + static_cast<size_t>(q0 + r) * 32u + g * 8) : qh, lv ? 16u : 0u);
  }
  tc2_ta_v6_sm120::cp_commit();
  tc2_ta_v6_sm120::cp_wait<0>();
  __syncthreads();

  uint32_t qa[2][4];
  {
    const int qrow = warp * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int st_q = qrow >> 5;
    const int rr_q = qrow & 31;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t addr = tc2_ta_v6_sm120::smem_u32(reinterpret_cast<bf*>(sK[st_q]) +
          (tc2_ta_v6_sm120::swz32(rr_q, 2 * ks + (lane >> 4)) >> 1));
      tc2_ta_v6_sm120::ldsm_x4(qa[ks], addr);
    }
  }
  __syncthreads();

  auto stage_kvb = [&](int st, int k0) {
    if (tid < BN) {
      const int kk = k0 + tid;
      bool ok = (kk < L);
      if (ok && pair_mask_2d) {
        const uint64_t pm_ij = transposed
                                   ? (static_cast<uint64_t>(kk) * L + outer)
                                   : (static_cast<uint64_t>(outer) * L + kk);
        ok = (__ldg(pair_mask_2d + pm_ij) != 0u);
      }
      sValid[st][tid] = ok ? 1u : 0u;
    }
    for (int idx = tid; idx < BN * 4; idx += 128) {
      const int rr = idx >> 2;
      const int g = idx & 3;
      const int kk = k0 + rr;
      bool kv_ok = (kk < L);
      if (kv_ok && pair_mask_2d) {
        const uint64_t pm_ij = transposed
                                   ? (static_cast<uint64_t>(kk) * L + outer)
                                   : (static_cast<uint64_t>(outer) * L + kk);
        kv_ok = (__ldg(pair_mask_2d + pm_ij) != 0u);
      }
      const uint32_t boff = tc2_ta_v6_sm120::swz32(rr, g) >> 1;
      tc2_ta_v6_sm120::cp16_z(
          tc2_ta_v6_sm120::smem_u32(reinterpret_cast<bf*>(sK[st]) + boff),
          kv_ok ? (kh + static_cast<size_t>(kk) * 32u + g * 8) : kh,
          kv_ok ? 16u : 0u);
      tc2_ta_v6_sm120::cp16_z(
          tc2_ta_v6_sm120::smem_u32(reinterpret_cast<bf*>(sV[st]) + boff),
          kv_ok ? (vh + static_cast<size_t>(kk) * 32u + g * 8) : vh,
          kv_ok ? 16u : 0u);
    }
    for (int idx = tid; idx < BM * 4; idx += 128) {
      const int br = idx >> 2;
      const int g = idx & 3;
      const bool lv = (q0 + br < L) && (k0 + g * 8 < L);
      tc2_ta_v6_sm120::cp16_z(
          tc2_ta_v6_sm120::smem_u32(reinterpret_cast<bf*>(sB[st]) + (tc2_ta_v6_sm120::swz32(br, g) >> 1)),
          lv ? (bh + static_cast<size_t>(br) * static_cast<size_t>(bld) + k0 + g * 8) : bh,
          lv ? 16u : 0u);
    }
    tc2_ta_v6_sm120::cp_commit();
  };

  float acc[4][4] = {};
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {0.0f, 0.0f};
  const int n_tiles = (L + BN - 1) / BN;

  if (n_tiles > 0) stage_kvb(0, 0);
  for (int step = 0; step < n_tiles; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < n_tiles) {
      stage_kvb(nxt, (step + 1) * BN);
      tc2_ta_v6_sm120::cp_wait<1>();
    } else {
      tc2_ta_v6_sm120::cp_wait<0>();
    }
    __syncthreads();

    float sc[4][4] = {};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t kb[4];
        const uint32_t kaddr = tc2_ta_v6_sm120::smem_u32(reinterpret_cast<bf*>(sK[cur]) +
            (tc2_ta_v6_sm120::swz32(16 * pp + 8 * ((lane >> 4) & 1) + (lane & 7), 2 * ks + ((lane >> 3) & 1)) >> 1));
        tc2_ta_v6_sm120::ldsm_x4(kb, kaddr);
        tc2_ta_v6_sm120::mma(sc[2 * pp], qa[ks], kb[0], kb[1]);
        tc2_ta_v6_sm120::mma(sc[2 * pp + 1], qa[ks], kb[2], kb[3]);
      }
    }

    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c0 = nt * 8 + 2 * q4;
      const uint32_t b0 = tc2_ta_v6_sm120::lds32_v(
          tc2_ta_v6_sm120::smem_u32(reinterpret_cast<bf*>(sB[cur]) + (tc2_ta_v6_sm120::swz32(warp * 16 + g8, nt) >> 1)) + q4 * 4);
      const uint32_t b1 = tc2_ta_v6_sm120::lds32_v(
          tc2_ta_v6_sm120::smem_u32(reinterpret_cast<bf*>(sB[cur]) + (tc2_ta_v6_sm120::swz32(warp * 16 + g8 + 8, nt) >> 1)) + q4 * 4);
      const bool v0 = (sValid[cur][c0] != 0u);
      const bool v1 = (sValid[cur][c0 + 1] != 0u);
      sc[nt][0] = v0 ? fmaf(sc[nt][0], tc2_ta_v6_sm120::kScl32, tc2_ta_v6_sm120::bf16lo(b0) * tc2_ta_v6_sm120::kLog2E) : -INFINITY;
      sc[nt][1] = v1 ? fmaf(sc[nt][1], tc2_ta_v6_sm120::kScl32, tc2_ta_v6_sm120::bf16hi(b0) * tc2_ta_v6_sm120::kLog2E) : -INFINITY;
      sc[nt][2] = v0 ? fmaf(sc[nt][2], tc2_ta_v6_sm120::kScl32, tc2_ta_v6_sm120::bf16lo(b1) * tc2_ta_v6_sm120::kLog2E) : -INFINITY;
      sc[nt][3] = v1 ? fmaf(sc[nt][3], tc2_ta_v6_sm120::kScl32, tc2_ta_v6_sm120::bf16hi(b1) * tc2_ta_v6_sm120::kLog2E) : -INFINITY;
      mx[0] = fmaxf(mx[0], fmaxf(sc[nt][0], sc[nt][1]));
      mx[1] = fmaxf(mx[1], fmaxf(sc[nt][2], sc[nt][3]));
    }
    float mu[2], al[2];
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 1));
      mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(0xffffffffu, mx[hh], 2));
      const float mn = fmaxf(m[hh], mx[hh]);
      mu[hh] = (mn == -INFINITY) ? 0.f : mn;
      al[hh] = (m[hh] == -INFINITY || mn == -INFINITY) ? 0.f : tc2_ta_v6_sm120::ex2f2(m[hh] - mu[hh]);
      m[hh] = mn;
    }
    uint32_t pa[2][4];
    float rs[2] = {};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float p0 = (sc[nt][0] > -INFINITY) ? tc2_ta_v6_sm120::ex2f2(sc[nt][0] - mu[0]) : 0.f;
      const float p1 = (sc[nt][1] > -INFINITY) ? tc2_ta_v6_sm120::ex2f2(sc[nt][1] - mu[0]) : 0.f;
      const float p2 = (sc[nt][2] > -INFINITY) ? tc2_ta_v6_sm120::ex2f2(sc[nt][2] - mu[1]) : 0.f;
      const float p3 = (sc[nt][3] > -INFINITY) ? tc2_ta_v6_sm120::ex2f2(sc[nt][3] - mu[1]) : 0.f;
      rs[0] += p0 + p1;
      rs[1] += p2 + p3;
      pa[nt >> 1][(nt & 1) * 2] = tc2_ta_v6_sm120::pack_bf16(p0, p1);
      pa[nt >> 1][(nt & 1) * 2 + 1] = tc2_ta_v6_sm120::pack_bf16(p2, p3);
    }
    l[0] = fmaf(l[0], al[0], rs[0]);
    l[1] = fmaf(l[1], al[1], rs[1]);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      acc[nt][0] *= al[0];
      acc[nt][1] *= al[0];
      acc[nt][2] *= al[1];
      acc[nt][3] *= al[1];
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t vb[4];
        const uint32_t vaddr = tc2_ta_v6_sm120::smem_u32(reinterpret_cast<bf*>(sV[cur]) +
            (tc2_ta_v6_sm120::swz32(16 * c + 8 * ((lane >> 3) & 1) + (lane & 7), 2 * np + (lane >> 4)) >> 1));
        tc2_ta_v6_sm120::ldsm_x4_t(vb, vaddr);
        tc2_ta_v6_sm120::mma(acc[2 * np], pa[c], vb[0], vb[1]);
        tc2_ta_v6_sm120::mma(acc[2 * np + 1], pa[c], vb[2], vb[3]);
      }
    }
    __syncthreads();
  }

  const unsigned qm = 0xfu << (threadIdx.x & 28u);
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    float lt = l[hh];
    lt += __shfl_xor_sync(qm, lt, 1);
    lt += __shfl_xor_sync(qm, lt, 2);
    const int aq = q0 + warp * 16 + g8 + 8 * hh;
    if (aq < L) {
      const float inv = (lt > 0.f) ? (1.f / lt) : 0.f;
      bf* orow = o + static_cast<size_t>(aq) * 32u;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        tc2_ta_v6_sm120::stg32(
            orow + 8 * nt + 2 * q4,
            tc2_ta_v6_sm120::pack_bf16(acc[nt][2 * hh] * inv, acc[nt][2 * hh + 1] * inv));
      }
      if constexpr (SAVE_O) {
        if (q4 == 0) {
          const float lv = ((m[hh] == -INFINITY) ? 1e38f : m[hh]) + log2f((lt > 0.f) ? lt : 1.f);
          lse[aq] = lv;
        }
      }
    }
  }
}

static inline cudaError_t launch_f2(
    const bf* q, const bf* k, const bf* v, const bf* bias, bf* o, float* lse,
    uint32_t q_head_stride, uint32_t q_off,
    uint32_t kv_head_stride, uint32_t kv_off, int L, int ro, int rc,
    int bias_ld, bool save_o, int dev, cudaStream_t s,
    const uint8_t* pair_mask_2d = nullptr, int transposed = 0) {
  if (pair_mask_2d != nullptr) {
    const dim3 pm_grid((unsigned)kH, (unsigned)((L + 63) / 64), (unsigned)rc);
    if (save_o) {
      v6_f2_pairmask2d_kernel<true><<<pm_grid, 128, 0, s>>>(
          q, k, v, bias, pair_mask_2d, o, lse,
          q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld, transposed);
    } else {
      v6_f2_pairmask2d_kernel<false><<<pm_grid, 128, 0, s>>>(
          q, k, v, bias, pair_mask_2d, o, nullptr,
          q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld, transposed);
    }
    return cudaGetLastError();
  }
  const dim3 grid((unsigned)kH, (unsigned)((L + 63) / 64), (unsigned)((rc + 1) / 2));
  const bool lazy = lazy_sm_enabled();
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  // W9B-BW-B1B3 (Strike B1) + W10C lazy softmax + W15-2 NKV=3 (L<=640, +6..13% L<=320) / NKV=2 (L>640).
  if (bw_tma_enabled() && is_sm120_plus(dev) && rc > 0) {
    const uint64_t qd[4] = {32ULL, (uint64_t)L, (uint64_t)rc, (uint64_t)kH};
    const uint64_t qs[3] = {64ULL, (uint64_t)L * 64ULL, (uint64_t)q_head_stride * 64ULL};
    const uint64_t kvs[3] = {64ULL, (uint64_t)L * 64ULL, (uint64_t)kv_head_stride * 64ULL};
    const uint64_t bd[3] = {(uint64_t)L, (uint64_t)L, (uint64_t)kH};
    const uint64_t bs[2] = {(uint64_t)bias_ld * 2ULL, (uint64_t)L * (uint64_t)bias_ld * 2ULL};
    const uint32_t box_qkv[4] = {32u, 64u, 1u, 1u};
    const uint32_t box_kv[4] = {32u, 32u, 1u, 1u};
    const uint32_t box_b[3] = {32u, 64u, 1u};
    CUtensorMap mq{}, mk{}, mv{}, mb{};
    const bool ok =
        make_tma_bf16_map(&mq, q + (size_t)q_off * 32u, qd, qs, box_qkv) &&
        make_tma_bf16_map(&mk, k + (size_t)kv_off * 32u, qd, kvs, box_kv) &&
        make_tma_bf16_map(&mv, v + (size_t)kv_off * 32u, qd, kvs, box_kv) &&
        make_tma_bf16_map(&mb, bias, bd, bs, box_b);
    if (ok) {
      // W8-B/W8.5/W9-A: Decoupled BM={64,128} x NKV={2,3} dispatch with orthogonal env overrides:
      // AFM_BW_TA_F2_BM={64,128}, AFM_BW_TA_F2_K3={2/0,3/1}, AFM_BW_TA_F2_BM128_K3={0,1}.
      // Auto selects BM=128, NKV=2 for L>=800 (>=2 waves; W9.5 live Blackwell A/B proved
      // BM=128, NKV=2 beats NKV=3 by -15.59 ms at L=1400). AFM_BW_TA_F2_BM128_K3=1 opts into NKV=3.
      const dim3 grid128((unsigned)kH, (unsigned)((L + 127) / 128), (unsigned)((rc + 1) / 2));
      const int nsm_f2 = RuntimeCache::sm_count(dev);
      const bool use_k3 = f2_k3_enabled();
      const int k3_eff = use_k3 ? 3 : f2_k3_mode();
      const F2TmaCfg f2cfg = resolve_f2_tma_cfg(
          L, rc, nsm_f2, f2_bm_mode(), k3_eff, f2_bm128_k3_mode());
      if (f2cfg.bm == 128) {
        if (f2cfg.nkv == 3) {
          if (save_o) {
            if (lazy) v6_f2_tma_kernel<128, 2, 3, 2, 2, true, true><<<grid128, 256, kF2Tma128Smem3, s>>>(mq, mk, mv, mb, o, lse, L, ro, rc);
            else      v6_f2_tma_kernel<128, 2, 3, 2, 2, true, false><<<grid128, 256, kF2Tma128Smem3, s>>>(mq, mk, mv, mb, o, lse, L, ro, rc);
          } else {
            if (lazy) v6_f2_tma_kernel<128, 2, 3, 2, 2, false, true><<<grid128, 256, kF2Tma128Smem3, s>>>(mq, mk, mv, mb, o, nullptr, L, ro, rc);
            else      v6_f2_tma_kernel<128, 2, 3, 2, 2, false, false><<<grid128, 256, kF2Tma128Smem3, s>>>(mq, mk, mv, mb, o, nullptr, L, ro, rc);
          }
        } else {
          const int f2_bn = resolve_f2_tma_bn(f2cfg.bm, L, rc, nsm_f2, f2_bn_mode());
          bool launched_bn64 = false;
          if (f2_bn == 64) {
            const uint32_t box_kv64[4] = {32u, 64u, 1u, 1u};
            CUtensorMap mk64{}, mv64{};
            if (make_tma_bf16_map(&mk64, k + (size_t)kv_off * 32u, qd, kvs, box_kv64) &&
                make_tma_bf16_map(&mv64, v + (size_t)kv_off * 32u, qd, kvs, box_kv64)) {
              auto try_bn64 = [&](auto fn, float* lse_arg, bool* did_launch) -> cudaError_t {
                const cudaError_t se = RuntimeCache::set_smem((const void*)fn, kF2Tma128Bn64Smem, s);
                if (se == cudaErrorStreamCaptureUnsupported) {
                  *did_launch = false;
                  return cudaSuccess;
                }
                if (se != cudaSuccess) return se;
                fn<<<grid128, 256, kF2Tma128Bn64Smem, s>>>(mq, mk64, mv64, mb, o, lse_arg, L, ro, rc);
                *did_launch = true;
                return cudaGetLastError();
              };
              cudaError_t bn64_e = cudaSuccess;
              if (save_o) {
                bn64_e = lazy
                    ? try_bn64(v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, true, true>, lse, &launched_bn64)
                    : try_bn64(v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, true, false>, lse, &launched_bn64);
              } else {
                bn64_e = lazy
                    ? try_bn64(v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, false, true>, nullptr, &launched_bn64)
                    : try_bn64(v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, false, false>, nullptr, &launched_bn64);
              }
              if (bn64_e != cudaSuccess) return bn64_e;
            }
          }
          if (!launched_bn64) {
            if (save_o) {
              if (lazy) v6_f2_tma_kernel<128, 2, 2, 2, 2, true, true><<<grid128, 256, kF2Tma128Smem, s>>>(mq, mk, mv, mb, o, lse, L, ro, rc);
              else      v6_f2_tma_kernel<128, 2, 2, 2, 2, true, false><<<grid128, 256, kF2Tma128Smem, s>>>(mq, mk, mv, mb, o, lse, L, ro, rc);
            } else {
              if (lazy) v6_f2_tma_kernel<128, 2, 2, 2, 2, false, true><<<grid128, 256, kF2Tma128Smem, s>>>(mq, mk, mv, mb, o, nullptr, L, ro, rc);
              else      v6_f2_tma_kernel<128, 2, 2, 2, 2, false, false><<<grid128, 256, kF2Tma128Smem, s>>>(mq, mk, mv, mb, o, nullptr, L, ro, rc);
            }
          }
        }
      } else if (f2cfg.nkv == 3) {
        if (save_o) {
          if (lazy) v6_f2_tma_kernel<64, 2, 3, 2, 4, true, true><<<grid, 128, kF2TmaSmem3, s>>>(mq, mk, mv, mb, o, lse, L, ro, rc);
          else      v6_f2_tma_kernel<64, 2, 3, 2, 4, true, false><<<grid, 128, kF2TmaSmem3, s>>>(mq, mk, mv, mb, o, lse, L, ro, rc);
        } else {
          if (lazy) v6_f2_tma_kernel<64, 2, 3, 2, 4, false, true><<<grid, 128, kF2TmaSmem3, s>>>(mq, mk, mv, mb, o, nullptr, L, ro, rc);
          else      v6_f2_tma_kernel<64, 2, 3, 2, 4, false, false><<<grid, 128, kF2TmaSmem3, s>>>(mq, mk, mv, mb, o, nullptr, L, ro, rc);
        }
      } else if (save_o) {
        if (lazy) v6_f2_tma_kernel<64, 2, 2, 2, 4, true, true><<<grid, 128, kF2TmaSmem, s>>>(mq, mk, mv, mb, o, lse, L, ro, rc);
        else      v6_f2_tma_kernel<64, 2, 2, 2, 4, true, false><<<grid, 128, kF2TmaSmem, s>>>(mq, mk, mv, mb, o, lse, L, ro, rc);
      } else {
        if (lazy) v6_f2_tma_kernel<64, 2, 2, 2, 4, false, true><<<grid, 128, kF2TmaSmem, s>>>(mq, mk, mv, mb, o, nullptr, L, ro, rc);
        else      v6_f2_tma_kernel<64, 2, 2, 2, 4, false, false><<<grid, 128, kF2TmaSmem, s>>>(mq, mk, mv, mb, o, nullptr, L, ro, rc);
      }
      return cudaGetLastError();
    }
  }
#else
  (void)dev;
#endif
  const bool qt = ((L % 64) != 0) || ((rc & 1) != 0);
  const bool kt = (L % 32) != 0;
  if (lazy) {
    if (save_o) {
      if (!qt && !kt) v6_f2_chunk_kernel<true, false, false, true><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, lse, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
      else if (!kt)   v6_f2_chunk_kernel<true, true, false, true><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, lse, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
      else            v6_f2_chunk_kernel<true, true, true, true><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, lse, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
    } else {
      if (!qt && !kt) v6_f2_chunk_kernel<false, false, false, true><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, nullptr, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
      else            v6_f2_chunk_kernel<false, true, true, true><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, nullptr, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
    }
  } else {
    if (save_o) {
      if (!qt && !kt) v6_f2_chunk_kernel<true, false, false, false><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, lse, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
      else if (!kt)   v6_f2_chunk_kernel<true, true, false, false><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, lse, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
      else            v6_f2_chunk_kernel<true, true, true, false><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, lse, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
    } else {
      if (!qt && !kt) v6_f2_chunk_kernel<false, false, false, false><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, nullptr, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
      else            v6_f2_chunk_kernel<false, true, true, false><<<grid, 128, kF2Smem, s>>>(q, k, v, bias, o, nullptr, q_head_stride, q_off, kv_head_stride, kv_off, L, ro, rc, bias_ld);
    }
  }
  return cudaGetLastError();
}

static inline cudaError_t launch_dq(
    const bf* q, const bf* k, const bf* v, const bf* dov, const bf* bias,
    const float* lse, const float* delta, bf* dq, float* dbf,
    size_t q_head_stride, size_t q_off, int L, int ro, int rc,
    int bias_ld, int db_ld, const uint32_t* g_info, cudaStream_t s,
    int db_head_rows = 0) {
  const bool kt = (L % 32) != 0;
  const int r3m = dq_r3_mode();
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  int dev = 0;
  const bool sm120_ok = (cudaGetDevice(&dev) == cudaSuccess) && is_sm120_plus(dev);
  const bool use_r3 = sm120_ok && ((r3m == 1) || (r3m == 2 && kt && L <= 512 && rc >= 3));
#else
  (void)r3m;
  const bool use_r3 = false;
#endif
  if (use_r3) {
    const dim3 grid3((unsigned)kH, (unsigned)((L + 63) / 64), (unsigned)((rc + 2) / 3));
    if (!kt) {
      v6_dq_r3_kernel<true, false><<<grid3, 128, kDqR3Smem, s>>>(q, k, v, dov, bias, lse, delta, dq, dbf, q_head_stride, q_off, L, ro, rc, bias_ld, db_ld, g_info, db_head_rows);
    } else {
      v6_dq_r3_kernel<true, true><<<grid3, 128, kDqR3Smem, s>>>(q, k, v, dov, bias, lse, delta, dq, dbf, q_head_stride, q_off, L, ro, rc, bias_ld, db_ld, g_info, db_head_rows);
    }
    return cudaGetLastError();
  }
  const dim3 grid((unsigned)kH, (unsigned)((L + 63) / 64), (unsigned)((rc + 3) / 4));
  // Both <true, false> and <true, true> run the full_q cp16_nb fast path on all full tiles
  // with 0 B stack / 0 B spills across sm_80/86/89/120a (drops redundant <false, false>).
  if (!kt) {
    auto e = RuntimeCache::set_smem((const void*)v6_dq_chunk_ld_kernel<true, false>, kDqSmem, s);
    if (e != cudaSuccess) return e;
    v6_dq_chunk_ld_kernel<true, false><<<grid, 128, kDqSmem, s>>>(q, k, v, dov, bias, lse, delta, dq, dbf, q_head_stride, q_off, L, ro, rc, bias_ld, db_ld, g_info, db_head_rows);
  } else {
    auto e = RuntimeCache::set_smem((const void*)v6_dq_chunk_ld_kernel<true, true>, kDqSmem, s);
    if (e != cudaSuccess) return e;
    v6_dq_chunk_ld_kernel<true, true><<<grid, 128, kDqSmem, s>>>(q, k, v, dov, bias, lse, delta, dq, dbf, q_head_stride, q_off, L, ro, rc, bias_ld, db_ld, g_info, db_head_rows);
  }
  return cudaGetLastError();
}

static inline cudaError_t launch_dkv_sw2(
    const bf* q, const bf* k, const bf* v, const bf* dov, const bf* bt,
    const float* lse, const float* delta, bf* dk, bf* dv,
    size_t q_head_stride, size_t q_off, int L, int ro, int rc,
    int bt_ld, const uint32_t* g_info, cudaStream_t s) {
  const bool qt = (L % 32) != 0;
  const bool kt = (L % 64) != 0;
  const dim3 grid((unsigned)((L + 63) / 64), (unsigned)rc, (unsigned)kH);
  if (!qt && !kt)      v6_dkv_chunk_sw2_kernel<false, false><<<grid, 128, kDkvSmem, s>>>(q, k, v, dov, bt, lse, delta, dk, dv, q_head_stride, q_off, L, ro, rc, bt_ld, g_info);
  else if (!qt && kt)  v6_dkv_chunk_sw2_kernel<false, true><<<grid, 128, kDkvSmem, s>>>(q, k, v, dov, bt, lse, delta, dk, dv, q_head_stride, q_off, L, ro, rc, bt_ld, g_info);
  else                 v6_dkv_chunk_sw2_kernel<true, true><<<grid, 128, kDkvSmem, s>>>(q, k, v, dov, bt, lse, delta, dk, dv, q_head_stride, q_off, L, ro, rc, bt_ld, g_info);
  return cudaGetLastError();
}

static cudaError_t launch_full_fwd(
    const bf* x, const uint8_t* seq_mask,
    const bf* wp_f1, const float* bvec_f1, const bf* wo, const bf* bo_bf16,
    const bf* bias_in_opt, bf* out, float* stats_out,
    bf* q_buf, bf* k_buf, bf* v_buf, bf* g_buf,
    bf* bias_buf, bf* bias_t_buf, bf* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* scratch_ptr, uint64_t scratch_bytes,
    int L, int transposed, float eps, bool save_for_bwd, bool add_res,
    int dev, cudaStream_t s, bool prefer_single_chunk = false,
    const uint8_t* pair_mask_2d = nullptr, bool end_bias_no_transpose = false) {
  if (L < kMinL || L > kMaxL) return cudaErrorInvalidValue;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return cudaErrorInvalidValue;
  if (!x || !wp_f1 || !bvec_f1 || !wo || !out) return cudaErrorInvalidValue;
  if (save_for_bwd && (!k_buf || !v_buf || !o_buf || !lse_buf || !bias_buf || !stats_out)) {
    return cudaErrorInvalidValue;
  }
  if (scratch_bytes > 0 && !scratch_ptr) return cudaErrorInvalidValue;
  if (!is_aligned_ptr(x, 16) || !is_aligned_ptr(out, 16) || !is_aligned_ptr(wp_f1, 16) ||
      !is_aligned_ptr(bvec_f1, 16) || !is_aligned_ptr(wo, 16) || !is_aligned_ptr(bias_in_opt, 16) ||
      !is_aligned_ptr(q_buf, 16) || !is_aligned_ptr(k_buf, 16) || !is_aligned_ptr(v_buf, 16) ||
      !is_aligned_ptr(g_buf, 16) || !is_aligned_ptr(o_buf, 16) || !is_aligned_ptr(bias_buf, 16) ||
      !is_aligned_ptr(bias_t_buf, 16) || !is_aligned_ptr(scratch_ptr, 16) ||
      !is_aligned_ptr(stats_out, 8) || !is_aligned_ptr(lse_buf, 16) ||
      !is_aligned_ptr(keep_u8, 8) || !is_aligned_ptr(kr_ptr, 4)) {
    return cudaErrorInvalidValue;
  }

  const uint64_t T = (uint64_t)L * (uint64_t)L;
  const uint64_t pair_bytes = T * (uint64_t)kD * sizeof(bf);
  const uint64_t b_bytes = (uint64_t)kH * T * sizeof(bf);
  const uint64_t lse_bytes = (uint64_t)kH * T * sizeof(float);
  const uint64_t st_bytes = 2ULL * T * sizeof(float);
  const uint64_t keep_bytes = (uint64_t)L * (uint64_t)kD;
  if (ranges_overlap(x, pair_bytes, out, pair_bytes)) return cudaErrorInvalidValue;
  if (ranges_overlap(x, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(out, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(q_buf, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(k_buf, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(v_buf, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(g_buf, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(o_buf, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(bias_buf, b_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(bias_t_buf, b_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(bias_in_opt, b_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(lse_buf, lse_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(stats_out, st_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(keep_u8, keep_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(kr_ptr, sizeof(float), scratch_ptr, scratch_bytes) ||
      ranges_overlap(seq_mask, (uint64_t)L, scratch_ptr, scratch_bytes) ||
      (pair_mask_2d && (ranges_overlap(pair_mask_2d, T, scratch_ptr, scratch_bytes) ||
                        ranges_overlap(pair_mask_2d, T, out, pair_bytes))) ||
      ranges_overlap(wp_f1, 520ULL * kD * sizeof(bf), out, pair_bytes) ||
      ranges_overlap(bvec_f1, 520ULL * sizeof(float), out, pair_bytes) ||
      ranges_overlap(wo, (uint64_t)kD * kD * sizeof(bf), out, pair_bytes) ||
      ranges_overlap(bo_bf16, (uint64_t)kD * sizeof(bf), out, pair_bytes) ||
      ranges_overlap(wp_f1, 520ULL * kD * sizeof(bf), scratch_ptr, scratch_bytes) ||
      ranges_overlap(bvec_f1, 520ULL * sizeof(float), scratch_ptr, scratch_bytes) ||
      ranges_overlap(wo, (uint64_t)kD * kD * sizeof(bf), scratch_ptr, scratch_bytes) ||
      ranges_overlap(bo_bf16, (uint64_t)kD * sizeof(bf), scratch_ptr, scratch_bytes)) {
    return cudaErrorInvalidValue;
  }
  if (ranges_overlap(out, pair_bytes, q_buf, pair_bytes) ||
      ranges_overlap(out, pair_bytes, k_buf, pair_bytes) ||
      ranges_overlap(out, pair_bytes, v_buf, pair_bytes) ||
      ranges_overlap(out, pair_bytes, g_buf, pair_bytes) ||
      ranges_overlap(out, pair_bytes, o_buf, pair_bytes) ||
      ranges_overlap(out, pair_bytes, bias_buf, b_bytes) ||
      ranges_overlap(out, pair_bytes, bias_t_buf, b_bytes) ||
      ranges_overlap(out, pair_bytes, bias_in_opt, b_bytes) ||
      ranges_overlap(out, pair_bytes, lse_buf, lse_bytes) ||
      ranges_overlap(out, pair_bytes, stats_out, st_bytes)) {
    return cudaErrorInvalidValue;
  }
  if (save_for_bwd && bias_in_opt && bias_t_buf &&
      ranges_overlap(bias_in_opt, b_bytes, bias_t_buf, b_bytes)) {
    return cudaErrorInvalidValue;
  }
  if (save_for_bwd && bias_in_opt && bias_buf && bias_buf != bias_in_opt &&
      ranges_overlap(bias_in_opt, b_bytes, bias_buf, b_bytes)) {
    return cudaErrorInvalidValue;
  }
  if (bias_in_opt && (ranges_overlap(bias_in_opt, b_bytes, q_buf, pair_bytes) ||
                      ranges_overlap(bias_in_opt, b_bytes, k_buf, pair_bytes) ||
                      ranges_overlap(bias_in_opt, b_bytes, v_buf, pair_bytes) ||
                      ranges_overlap(bias_in_opt, b_bytes, g_buf, pair_bytes) ||
                      ranges_overlap(bias_in_opt, b_bytes, o_buf, pair_bytes) ||
                      ranges_overlap(bias_in_opt, b_bytes, bias_t_buf, b_bytes) ||
                      ranges_overlap(bias_in_opt, b_bytes, lse_buf, lse_bytes) ||
                      ranges_overlap(bias_in_opt, b_bytes, stats_out, st_bytes))) {
    return cudaErrorInvalidValue;
  }
  if (save_for_bwd && (ranges_overlap(x, pair_bytes, k_buf, pair_bytes) ||
                       ranges_overlap(x, pair_bytes, v_buf, pair_bytes) ||
                       ranges_overlap(x, pair_bytes, o_buf, pair_bytes) ||
                       ranges_overlap(x, pair_bytes, q_buf, pair_bytes) ||
                       ranges_overlap(x, pair_bytes, g_buf, pair_bytes) ||
                       ranges_overlap(x, pair_bytes, bias_buf, b_bytes) ||
                       ranges_overlap(x, pair_bytes, bias_t_buf, b_bytes) ||
                       ranges_overlap(x, pair_bytes, lse_buf, lse_bytes) ||
                       ranges_overlap(x, pair_bytes, stats_out, st_bytes))) {
    return cudaErrorInvalidValue;
  }

  const bool save_qg = (q_buf != nullptr || g_buf != nullptr);
  if (save_qg && (q_buf == nullptr || g_buf == nullptr)) return cudaErrorInvalidValue;
  // Reject pairwise overlaps across all mutable output buffers (raw C ABI guard).
  {
    struct BufRange { const void* ptr; uint64_t bytes; };
    const bool mut_bias = (bias_in_opt == nullptr) || (bias_buf != bias_in_opt);
    const BufRange outs[9] = {
        {q_buf, q_buf ? pair_bytes : 0ULL},
        {k_buf, k_buf ? pair_bytes : 0ULL},
        {v_buf, v_buf ? pair_bytes : 0ULL},
        {g_buf, g_buf ? pair_bytes : 0ULL},
        {o_buf, o_buf ? pair_bytes : 0ULL},
        {mut_bias ? bias_buf : nullptr, (mut_bias && bias_buf) ? b_bytes : 0ULL},
        {bias_t_buf, bias_t_buf ? b_bytes : 0ULL},
        {lse_buf, lse_buf ? lse_bytes : 0ULL},
        {stats_out, stats_out ? st_bytes : 0ULL},
    };
    for (int i = 0; i < 9; ++i) {
      for (int j = i + 1; j < 9; ++j) {
        if (ranges_overlap(outs[i].ptr, outs[i].bytes, outs[j].ptr, outs[j].bytes)) {
          return cudaErrorInvalidValue;
        }
      }
    }
  }
  const bool need_qg_ring = !save_qg;
  const bool need_kr_vr = (k_buf == nullptr || v_buf == nullptr);
  const bool need_alloc_bias = (bias_in_opt == nullptr && bias_buf == nullptr);
  const bool need_or_full = (o_buf == nullptr);
  // O+LSE replay at L=320 emits bias in KVB (MMA), whereas chunked forward
  // uses a separate FP32 reduction. The planner leaves three pairs after
  // K/V/bias, and a single chunk needs only Q and G. Respect tighter C callers.
  const bool fuse_bs = fuse_bias_stats_enabled();
  const bool ebnt_split = (transposed != 0) && end_bias_no_transpose;
  int C = (prefer_single_chunk && scratch_bytes >= 2ULL * align256_u64(pair_bytes))
              ? L
              : choose_fwd_chunk_rows(
                    L, need_qg_ring, need_kr_vr, need_or_full, need_alloc_bias, false, scratch_bytes);
  bool chunked = (C < L);
  if (chunked) {
    // Legacy (!fuse_bs) needs stats_in (caller stats_out when save_for_bwd, else scratch).
    // Fused (fuse_bs) computes mean/rstd in registers inside v6_kvb -> zero eff_stats scratch!
    const bool alloc_stats = !fuse_bs && (stats_out == nullptr);
    C = choose_fwd_chunk_rows(
        L, need_qg_ring, need_kr_vr, true, need_alloc_bias, alloc_stats, scratch_bytes);
  }
  if (C <= 0) return cudaErrorMemoryAllocation;

  BumpAlloc sc{static_cast<uint8_t*>(scratch_ptr), scratch_bytes, 0};
  bool ok = true;
  const int bias_ld = round_up_8(L);
  const bool pad_bias = (bias_ld != L);
  bf* eff_bias = const_cast<bf*>(bias_in_opt);
  if (!eff_bias) eff_bias = bias_buf ? bias_buf : sc.take<bf>((uint64_t)kH * T, &ok);
  bf* bias_pad = pad_bias ? sc.take<bf>((uint64_t)kH * (uint64_t)L * (uint64_t)bias_ld, &ok) : nullptr;
  float* eff_stats = stats_out;
  if (chunked && !fuse_bs && !eff_stats) eff_stats = sc.take<float>(2ULL * T, &ok);

  const uint64_t Tc_max = (uint64_t)C * (uint64_t)L;
  bf* q_ring = need_qg_ring ? sc.take<bf>(Tc_max * (uint64_t)kD, &ok) : nullptr;
  bf* g_ring = need_qg_ring ? sc.take<bf>(Tc_max * (uint64_t)kD, &ok) : nullptr;
  bf* k_ring = need_kr_vr ? sc.take<bf>(Tc_max * (uint64_t)kD, &ok) : nullptr;
  bf* v_ring = need_kr_vr ? sc.take<bf>(Tc_max * (uint64_t)kD, &ok) : nullptr;
  bf* o_ring = (chunked || need_or_full) ? sc.take<bf>(Tc_max * (uint64_t)kD, &ok) : o_buf;
  if (!ok || !eff_bias || (pad_bias && !bias_pad) || (need_qg_ring && (!q_ring || !g_ring)) ||
      (need_kr_vr && (!k_ring || !v_ring)) || !o_ring) {
    return cudaErrorMemoryAllocation;
  }

  const bool emit_b = (bias_in_opt == nullptr);
  const bool emit_bt = save_for_bwd && emit_b && (bias_t_buf != nullptr);
  const bool drop = (keep_u8 != nullptr);
  const int nsm = RuntimeCache::sm_count(dev);
  const bf* bias_f2 = pad_bias ? bias_pad : eff_bias;
  const unsigned g_pad = pad_bias ? (unsigned)(((size_t)kH * (size_t)L * (size_t)bias_ld + 255u) / 256u) : 0u;

  if (save_for_bwd && bias_in_opt != nullptr && bias_buf != nullptr && bias_buf != bias_in_opt) {
    auto e = cudaMemcpyAsync(bias_buf, bias_in_opt, (size_t)b_bytes, cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
  }

  const bool kvb_uses_stats = chunked && !fuse_bs;
  const bool kvb_emits_bias = !chunked && !ebnt_split && emit_b;
  const bool kvb_emits_bt = !chunked && !ebnt_split && emit_bt;
  if (fuse_bs) {
    // W9-A fused path:
    // - When !emit_b (caller provided bias_in_opt): skip Pass 0 completely; v6_kvb computes
    //   exact two-pass FP32 mean/rstd in registers (and emits stats_out if save_for_bwd).
    // - When emit_b && (chunked || ebnt_split): launch coalesced 32x32 SMEM-tiled bias_stats
    //   with EMIT_STATS=false (.cs x loads, 15.8x fewer CTAs, no stats write); v6_kvb computes
    //   mean/rstd in registers (zero stats_in read, saves 31.36 MB HBM @ L=1400!).
    if ((chunked || ebnt_split) && emit_b) {
      BiasStatsParams bp{};
      bp.x = x; bp.mask = seq_mask; bp.wp_f1 = wp_f1; bp.bvec_f1 = bvec_f1;
      bp.bias = eff_bias;
      bp.bias_t = emit_bt ? bias_t_buf : nullptr;
      bp.stats = nullptr;
      bp.eps = eps; bp.L = L; bp.transposed = ebnt_split ? 0 : transposed;
      const dim3 bs_grid((unsigned)((L + 31) / 32), (unsigned)((L + 31) / 32));
      if (bp.transposed) {
        if (emit_bt) v6_bias_stats_tiled_kernel<true, true, false, true><<<bs_grid, 256, 0, s>>>(bp);
        else         v6_bias_stats_tiled_kernel<true, false, false, true><<<bs_grid, 256, 0, s>>>(bp);
      } else {
        if (emit_bt) v6_bias_stats_tiled_kernel<true, true, false, false><<<bs_grid, 256, 0, s>>>(bp);
        else         v6_bias_stats_tiled_kernel<true, false, false, false><<<bs_grid, 256, 0, s>>>(bp);
      }
      auto e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }
  } else {
    if (ebnt_split && emit_b) {
      BiasStatsParams bp{};
      bp.x = x; bp.mask = seq_mask; bp.wp_f1 = wp_f1; bp.bvec_f1 = bvec_f1;
      bp.bias = eff_bias;
      bp.bias_t = emit_bt ? bias_t_buf : nullptr;
      bp.stats = nullptr;
      bp.eps = eps; bp.L = L; bp.transposed = 0;
      const unsigned g_bs = (unsigned)((T + 63ULL) / 64ULL);
      if (emit_bt) v6_bias_stats_kernel<true, true><<<g_bs, 256, 0, s>>>(bp);
      else         v6_bias_stats_kernel<true, false><<<g_bs, 256, 0, s>>>(bp);
      auto e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }
    if (chunked) {
      // Legacy Pass 0 (AFM_BW_TA_FUSE_BIAS_STATS=0): [bias + bias_t] + stats once over full [L, L]
      BiasStatsParams bp{};
      bp.x = x; bp.mask = seq_mask; bp.wp_f1 = wp_f1; bp.bvec_f1 = bvec_f1;
      bp.bias = (!ebnt_split && emit_b) ? eff_bias : nullptr;
      bp.bias_t = (!ebnt_split && emit_bt) ? bias_t_buf : nullptr;
      bp.stats = eff_stats;
      bp.eps = eps; bp.L = L; bp.transposed = transposed;
      const unsigned g_bs = (unsigned)((T + 63ULL) / 64ULL);
      if (!ebnt_split && emit_b && emit_bt) v6_bias_stats_kernel<true, true><<<g_bs, 256, 0, s>>>(bp);
      else if (!ebnt_split && emit_b)       v6_bias_stats_kernel<true, false><<<g_bs, 256, 0, s>>>(bp);
      else                                  v6_bias_stats_kernel<false, false><<<g_bs, 256, 0, s>>>(bp);
      auto e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }
  }
  if (pad_bias && (chunked || !emit_b || ebnt_split)) {
    v6_pad_bias_kernel<<<g_pad, 256, 0, s>>>(eff_bias, bias_pad, L, bias_ld);
    auto e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }

  if (save_for_bwd && bias_in_opt != nullptr && bias_t_buf != nullptr) {
    const dim3 bt_grid((unsigned)((L + 31) / 32), (unsigned)((L + 31) / 32), (unsigned)kH);
    if ((L % 32) == 0) v6_bias_transpose_kernel<true><<<bt_grid, 256, 0, s>>>(bias_in_opt, bias_t_buf, L);
    else               v6_bias_transpose_kernel<false><<<bt_grid, 256, 0, s>>>(bias_in_opt, bias_t_buf, L);
    auto e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }

  const size_t LL = (size_t)T;
  for (int ro = 0; ro < L; ro += C) {
    const int rc = std::min(C, L - ro);
    const size_t Tc = (size_t)rc * (size_t)L;
    const uint32_t q_stride = save_qg ? (uint32_t)LL : (uint32_t)Tc;
    const uint32_t q_off = save_qg ? (uint32_t)((size_t)ro * (size_t)L) : 0u;
    const uint32_t g_off = save_qg ? (uint32_t)((size_t)ro * (size_t)L) : 0u;
    const uint32_t kv_stride = need_kr_vr ? (uint32_t)Tc : (uint32_t)LL;
    const uint32_t kv_off = need_kr_vr ? 0u : (uint32_t)((size_t)ro * (size_t)L);
    bf* eff_q = save_qg ? q_buf : q_ring;
    bf* eff_g = save_qg ? g_buf : g_ring;
    bf* eff_k = need_kr_vr ? k_ring : k_buf;
    bf* eff_v = need_kr_vr ? v_ring : v_buf;

    // Stage 1: LN + QKVG (+ bias/bias_t when single-chunk & !ebnt_split; + stats_out when !kvb_uses_stats)
    KvbParams kp{};
    kp.x = x; kp.mask = seq_mask; kp.wp_f1 = wp_f1; kp.bvec_f1 = bvec_f1;
    kp.stats_in = kvb_uses_stats ? eff_stats : nullptr;
    kp.q_out = eff_q;
    kp.k_out = eff_k;
    kp.v_out = eff_v;
    kp.g_out = eff_g;
    kp.bias_out = kvb_emits_bias ? eff_bias : nullptr;
    kp.bias_t_out = kvb_emits_bt ? bias_t_buf : nullptr;
    kp.stats_out = (!kvb_uses_stats && save_for_bwd) ? stats_out : nullptr;
    kp.q_head_stride = q_stride;
    kp.q_off = q_off;
    kp.g_off = g_off;
    kp.kv_head_stride = kv_stride;
    kp.kv_off = kv_off;
    kp.eps = eps; kp.L = L; kp.row_off = ro; kp.row_cnt = rc; kp.transposed = transposed;
    const unsigned g_kvb = (unsigned)((Tc + 127u) / 128u);
    const FastDiv fd_L((uint32_t)L);
    bool kvb_launched = false;
    bool kvb_sm120_tma = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
    kvb_sm120_tma = bw_tma_enabled() && is_sm120_plus(dev);
#endif
    const bool can_kvb_w64 = !kvb_uses_stats && !kvb_emits_bias && !kvb_emits_bt;
    const int kvb_route = resolve_kvb_route(L, kvb_sm120_tma, can_kvb_w64, kvb_mode());
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
    if (kvb_route == 2) {
      const uint64_t wd[2] = {128ULL, 520ULL}, ws[1] = {256ULL};
      const uint32_t wb[2] = {64u, 32u};
      CUtensorMap mw{};
      if (make_tma_bf16_map(&mw, wp_f1, wd, ws, wb, CU_TENSOR_MAP_SWIZZLE_128B)) {
        if (kvb_uses_stats) {
          v6_kvb_w32_tma_kernel<true, false, false><<<g_kvb, 256, kKvbTmaSmem, s>>>(kp, fd_L, mw);
        } else if (kvb_emits_bias && kvb_emits_bt) {
          v6_kvb_w32_tma_kernel<false, true, true><<<g_kvb, 256, kKvbTmaSmem, s>>>(kp, fd_L, mw);
        } else if (kvb_emits_bias) {
          v6_kvb_w32_tma_kernel<false, true, false><<<g_kvb, 256, kKvbTmaSmem, s>>>(kp, fd_L, mw);
        } else {
          v6_kvb_w32_tma_kernel<false, false, false><<<g_kvb, 256, kKvbTmaSmem, s>>>(kp, fd_L, mw);
        }
        kvb_launched = true;
      }
    }
#endif
    if (!kvb_launched && kvb_route == 1) {
      if (transposed) {
        const cudaError_t se = RuntimeCache::set_smem(
            (const void*)v6_kvb_w64_512t_kernel<true>, kKvbW64TrSmem, s);
        if (se == cudaSuccess) {
          const dim3 g_kvb_tr(static_cast<unsigned>((L + 15) / 16), static_cast<unsigned>((rc + 15) / 16));
          v6_kvb_w64_512t_kernel<true><<<g_kvb_tr, 512, kKvbW64TrSmem, s>>>(kp, fd_L);
          kvb_launched = true;
        } else if (se != cudaErrorStreamCaptureUnsupported) {
          return se;
        }
      } else {
        const unsigned g_kvb512 = static_cast<unsigned>((Tc + 255u) / 256u);
        v6_kvb_w64_512t_kernel<false><<<g_kvb512, 512, kKvbW64Smem, s>>>(kp, fd_L);
        kvb_launched = true;
      }
    }
    if (!kvb_launched) {
      if (kvb_uses_stats) {
        v6_kvb_chunk_kernel<true, false, false><<<g_kvb, 256, kKvbSmem, s>>>(kp, fd_L);
      } else if (kvb_emits_bias && kvb_emits_bt) {
        v6_kvb_chunk_kernel<false, true, true><<<g_kvb, 256, kKvbSmem, s>>>(kp, fd_L);
      } else if (kvb_emits_bias) {
        v6_kvb_chunk_kernel<false, true, false><<<g_kvb, 256, kKvbSmem, s>>>(kp, fd_L);
      } else {
        v6_kvb_chunk_kernel<false, false, false><<<g_kvb, 256, kKvbSmem, s>>>(kp, fd_L);
      }
    }
    auto e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    if (pad_bias && kvb_emits_bias) {
      v6_pad_bias_kernel<<<g_pad, 256, 0, s>>>(eff_bias, bias_pad, L, bias_ld);
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }

    // Stage 2+3: W16-2 Sub-Win C sWo-pinned cp.async F2+F3 fusion (0.0 ULP bit-exact, eliminates O_ring!)
    const bool save_ot = (chunked && save_for_bwd);
    const int f2f3_m = sm120_ta_f2f3_mode();
    bool is_sm120_fwd = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
    is_sm120_fwd = is_sm120_plus(dev);
#endif
    const bool use_f2f3 = (rc > 0) && (pair_mask_2d == nullptr) &&
                          ((f2f3_m == 1) || (f2f3_m < 0 && !is_sm120_fwd && L >= 576 && L <= 768));
    bool f2f3_launched = false;
    if (use_f2f3) {
      const int ntasks_f23 = ((L + 63) / 64) * ((rc + 1) / 2);
      const unsigned g_f23 = (unsigned)std::min(ntasks_f23, nsm);
      const bool lazy = lazy_sm_enabled();
      bf* ot_arg = save_for_bwd ? o_buf : nullptr;
      const bf* res_arg = add_res ? x : nullptr;
      const int zero_dead_ot = chunked ? 1 : 0;
      const bool qt = ((L % 64) != 0) || ((rc & 1) != 0);
      const bool kt = (L % 32) != 0;
      const bool tail = qt || kt;
      auto run_cp = [&](auto fn) -> cudaError_t {
        auto ce = RuntimeCache::set_smem((const void*)fn, kF2F3CpSmem, s);
        if (ce != cudaSuccess) return ce;
        fn<<<g_f23, 512, kF2F3CpSmem, s>>>(
            eff_q, eff_k, eff_v, bias_f2, eff_g, wo, bo_bf16, res_arg, seq_mask, keep_u8, kr_ptr,
            out, ot_arg, save_for_bwd ? lse_buf : nullptr,
            q_stride, q_off, kv_stride, kv_off, g_off,
            L, ro, rc, bias_ld, transposed, zero_dead_ot);
        return cudaGetLastError();
      };
      if (save_for_bwd) {
        if (drop) e = tail ? (lazy ? run_cp(v6_f2f3_cp_kernel<true, true, true, true, true>)   : run_cp(v6_f2f3_cp_kernel<true, true, true, true, false>))
                           : (lazy ? run_cp(v6_f2f3_cp_kernel<true, true, false, false, true>) : run_cp(v6_f2f3_cp_kernel<true, true, false, false, false>));
        else      e = tail ? (lazy ? run_cp(v6_f2f3_cp_kernel<true, false, true, true, true>)   : run_cp(v6_f2f3_cp_kernel<true, false, true, true, false>))
                           : (lazy ? run_cp(v6_f2f3_cp_kernel<true, false, false, false, true>) : run_cp(v6_f2f3_cp_kernel<true, false, false, false, false>));
      } else {
        if (drop) e = tail ? (lazy ? run_cp(v6_f2f3_cp_kernel<false, true, true, true, true>)   : run_cp(v6_f2f3_cp_kernel<false, true, true, true, false>))
                           : (lazy ? run_cp(v6_f2f3_cp_kernel<false, true, false, false, true>) : run_cp(v6_f2f3_cp_kernel<false, true, false, false, false>));
        else      e = tail ? (lazy ? run_cp(v6_f2f3_cp_kernel<false, false, true, true, true>)   : run_cp(v6_f2f3_cp_kernel<false, false, true, true, false>))
                           : (lazy ? run_cp(v6_f2f3_cp_kernel<false, false, false, false, true>) : run_cp(v6_f2f3_cp_kernel<false, false, false, false, false>));
      }
      if (e != cudaSuccess) return e;
      f2f3_launched = true;
    }
    if (!f2f3_launched) {
      // Stage 2: FlashAttention F2 (sm_120a Hardware TMA 64xR2 NKV=3/2 NB=2 4 CTAs/SM, or legacy cp.async)
      e = launch_f2(eff_q, eff_k, eff_v, bias_f2, o_ring, save_for_bwd ? lse_buf : nullptr,
                    q_stride, q_off, kv_stride, kv_off, L, ro, rc, bias_ld, save_for_bwd, dev, s,
                    pair_mask_2d, transposed);
      if (e != cudaSuccess) return e;

      // Stage 3: Gate + Wo + bo + keep_u8 drop + residual + optional .cs o_tape write
      F3Params fp{};
      fp.o = o_ring; fp.g = eff_g; fp.wo = wo; fp.bo_bf16 = bo_bf16;
      fp.res = add_res ? x : nullptr;
      fp.seq_mask = seq_mask; fp.keep_u8 = keep_u8; fp.kr_ptr = kr_ptr;
      fp.out = out;
      fp.o_tape = save_ot ? o_buf : nullptr;
      fp.g_off = g_off;
      fp.L = L; fp.row_off = ro; fp.row_cnt = rc; fp.transposed = transposed;
      const size_t ntile = (Tc + 15u) / 16u;
      const unsigned g_f3 = (unsigned)std::min<size_t>((ntile + 3u) / 4u, (size_t)nsm * 16u);
      if (!drop && !save_ot)      v6_f3_chunk_kernel<false, false><<<g_f3, 256, kF3Smem, s>>>(fp, fd_L);
      else if (!drop && save_ot)  v6_f3_chunk_kernel<false, true><<<g_f3, 256, kF3Smem, s>>>(fp, fd_L);
      else if (drop && !save_ot)  v6_f3_chunk_kernel<true, false><<<g_f3, 256, kF3Smem, s>>>(fp, fd_L);
      else                        v6_f3_chunk_kernel<true, true><<<g_f3, 256, kF3Smem, s>>>(fp, fd_L);
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }
  }
  return cudaSuccess;
}

static cudaError_t launch_full_bwd(
    const bf* x, const bf* dout, const uint8_t* seq_mask,
    const bf* wp_f1, const float* bvec_f1,
    const bf* wp_b1, const bf* wb, const bf* wo, const float* gamma,
    const bf* q_tape, const bf* k_tape, const bf* v_tape, const bf* g_tape,
    const bf* bias, const bf* bias_t_in, const bf* o_tape,
    const float* lse, const float* stats,
    bf* dpair, void* scratch_ptr, uint64_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, bool add_res, bool add_dz,
    int tape_mode, cudaStream_t s,
    bool end_bias_no_transpose = false, float eps = 1e-5f) {
  if (L < kMinL || L > kMaxL) return cudaErrorInvalidValue;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return cudaErrorInvalidValue;
  if (!x || !dout || !wp_b1 || !wb || !wo || !gamma || !k_tape || !v_tape ||
      !bias || !o_tape || !lse || !stats || !dpair || !scratch_ptr || scratch_bytes == 0) {
    return cudaErrorInvalidValue;
  }
  if (tape_mode != 0 && tape_mode != 1) return cudaErrorInvalidValue;
  const bool recomp_qg = (tape_mode == 0);
  if (recomp_qg && (!wp_f1 || !bvec_f1)) return cudaErrorInvalidValue;
  if (!recomp_qg && (!q_tape || !g_tape)) return cudaErrorInvalidValue;
  if (!is_aligned_ptr(x, 16) || !is_aligned_ptr(dout, 16) || !is_aligned_ptr(dpair, 16) ||
      !is_aligned_ptr(wp_f1, 16) || !is_aligned_ptr(bvec_f1, 16) || !is_aligned_ptr(wp_b1, 16) ||
      !is_aligned_ptr(wb, 16) || !is_aligned_ptr(wo, 16) || !is_aligned_ptr(gamma, 16) ||
      !is_aligned_ptr(q_tape, 16) || !is_aligned_ptr(k_tape, 16) || !is_aligned_ptr(v_tape, 16) ||
      !is_aligned_ptr(g_tape, 16) || !is_aligned_ptr(o_tape, 16) || !is_aligned_ptr(bias, 16) ||
      !is_aligned_ptr(bias_t_in, 16) || !is_aligned_ptr(scratch_ptr, 16) ||
      !is_aligned_ptr(stats, 8) || !is_aligned_ptr(lse, 16) ||
      !is_aligned_ptr(keep_u8, 8) || !is_aligned_ptr(kr_ptr, 4)) {
    return cudaErrorInvalidValue;
  }

  const uint64_t T = (uint64_t)L * (uint64_t)L;
  const uint64_t pair_bytes = T * (uint64_t)kD * sizeof(bf);
  const uint64_t b_bytes = (uint64_t)kH * T * sizeof(bf);
  const uint64_t lse_bytes = (uint64_t)kH * T * sizeof(float);
  const uint64_t st_bytes = 2ULL * T * sizeof(float);
  const uint64_t keep_bytes = (uint64_t)L * (uint64_t)kD;
  if (ranges_overlap(dpair, pair_bytes, x, pair_bytes) ||
      ranges_overlap(dpair, pair_bytes, dout, pair_bytes) ||
      ranges_overlap(dpair, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(dpair, pair_bytes, k_tape, pair_bytes) ||
      ranges_overlap(dpair, pair_bytes, v_tape, pair_bytes) ||
      ranges_overlap(dpair, pair_bytes, o_tape, pair_bytes) ||
      ranges_overlap(dpair, pair_bytes, bias, b_bytes) ||
      (bias_t_in && ranges_overlap(dpair, pair_bytes, bias_t_in, b_bytes)) ||
      ranges_overlap(dpair, pair_bytes, lse, lse_bytes) ||
      ranges_overlap(dpair, pair_bytes, stats, st_bytes) ||
      (!recomp_qg && (ranges_overlap(dpair, pair_bytes, q_tape, pair_bytes) ||
                      ranges_overlap(dpair, pair_bytes, g_tape, pair_bytes))) ||
      ranges_overlap(x, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(dout, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(k_tape, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(v_tape, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(o_tape, pair_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(bias, b_bytes, scratch_ptr, scratch_bytes) ||
      (bias_t_in && ranges_overlap(bias_t_in, b_bytes, scratch_ptr, scratch_bytes)) ||
      ranges_overlap(lse, lse_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(stats, st_bytes, scratch_ptr, scratch_bytes) ||
      (!recomp_qg && (ranges_overlap(q_tape, pair_bytes, scratch_ptr, scratch_bytes) ||
                      ranges_overlap(g_tape, pair_bytes, scratch_ptr, scratch_bytes))) ||
      ranges_overlap(keep_u8, keep_bytes, scratch_ptr, scratch_bytes) ||
      ranges_overlap(kr_ptr, sizeof(float), scratch_ptr, scratch_bytes) ||
      ranges_overlap(seq_mask, (uint64_t)L, scratch_ptr, scratch_bytes) ||
      ranges_overlap(seq_mask, (uint64_t)L, dpair, pair_bytes) ||
      ranges_overlap(wp_f1, 520ULL * kD * sizeof(bf), dpair, pair_bytes) ||
      ranges_overlap(bvec_f1, 520ULL * sizeof(float), dpair, pair_bytes) ||
      ranges_overlap(wp_b1, 1024ULL * 64ULL * sizeof(bf), dpair, pair_bytes) ||
      ranges_overlap(wb, 4ULL * kD * sizeof(bf), dpair, pair_bytes) ||
      ranges_overlap(wo, (uint64_t)kD * kD * sizeof(bf), dpair, pair_bytes) ||
      ranges_overlap(gamma, (uint64_t)kD * sizeof(float), dpair, pair_bytes) ||
      ranges_overlap(wp_f1, 520ULL * kD * sizeof(bf), scratch_ptr, scratch_bytes) ||
      ranges_overlap(bvec_f1, 520ULL * sizeof(float), scratch_ptr, scratch_bytes) ||
      ranges_overlap(wp_b1, 1024ULL * 64ULL * sizeof(bf), scratch_ptr, scratch_bytes) ||
      ranges_overlap(wb, 4ULL * kD * sizeof(bf), scratch_ptr, scratch_bytes) ||
      ranges_overlap(wo, (uint64_t)kD * kD * sizeof(bf), scratch_ptr, scratch_bytes) ||
      ranges_overlap(gamma, (uint64_t)kD * sizeof(float), scratch_ptr, scratch_bytes)) {
    return cudaErrorInvalidValue;
  }

  int dev = 0;
  (void)cudaGetDevice(&dev);
  const int nsm = RuntimeCache::sm_count(dev);
  const bool want_v2 = sm120_ta_1pass_v2_enabled();
  bool is_sm120_dev = false;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  is_sm120_dev = bw_tma_enabled() && is_sm120_plus(dev);
#endif

  int C = choose_bwd_chunk_rows(L, recomp_qg, bias_t_in == nullptr, scratch_bytes, false);
  if (C <= 0) return cudaErrorMemoryAllocation;

  const int bias_ld = round_up_8(L);
  const bool pad_bias = (bias_ld != L);
  const uint64_t b_pad_elems = (uint64_t)kH * (uint64_t)L * (uint64_t)bias_ld;
  const int n_bf_ring = 5 + (recomp_qg ? 1 : 0);

  // Sub-Win B: on sm_120a, pack ALL dB tiles (incl. tail tiles) into padded [db_rows_pad, db_ld_pad]
  // when scratch fits the extra ~324-460 KB (eliminates bank-conflicted scalar tail branch!).
  const int db_ld_pad = round_up_64(L);
  const int db_rows_pad = round_up_32(L);
  const bool need_db_pack_pad = (db_ld_pad != bias_ld || db_rows_pad != L);
  const uint64_t db_pack_elems = (uint64_t)kH * (uint64_t)db_rows_pad * (uint64_t)db_ld_pad;
  const uint64_t fixed_base_no_db =
      align256_u64((uint64_t)kD * (uint64_t)kD * sizeof(bf)) +
      256ULL +
      (pad_bias ? align256_u64(b_pad_elems * sizeof(bf)) : 0ULL) +
      ((bias_t_in == nullptr) ? align256_u64(b_pad_elems * sizeof(bf)) : 0ULL) +
      ((bias_t_in != nullptr && pad_bias) ? align256_u64(b_pad_elems * sizeof(bf)) : 0ULL);
  const uint64_t ring_bytes_for_C =
      (uint64_t)n_bf_ring * align256_u64((uint64_t)C * (uint64_t)L * (uint64_t)kD * sizeof(bf)) +
      align256_u64((uint64_t)kH * (uint64_t)C * (uint64_t)L * sizeof(float));
  bool packed_all_db = false;
  if (is_sm120_dev && want_v2 && L >= 256) {
    const uint64_t fixed_pack = fixed_base_no_db + align256_u64(db_pack_elems * sizeof(float));
    if (scratch_bytes >= fixed_pack + ring_bytes_for_C) {
      packed_all_db = true;
    }
  }
  const int db_ld = packed_all_db ? db_ld_pad : bias_ld;
  const int db_head_rows = packed_all_db ? db_rows_pad : L;
  const uint64_t db_elems = packed_all_db ? db_pack_elems : b_pad_elems;
  const uint64_t fixed_bwd = fixed_base_no_db + align256_u64(db_elems * sizeof(float));
  const uint64_t avail_bwd = (scratch_bytes >= fixed_bwd) ? (scratch_bytes - fixed_bwd) : 0ULL;

  // Sub-Win A: portable cp.async 1-pass TriAttn Bwd (single-pass exact FP32 dK/dV + private FP32 dQ,
  // 0 dQ atomics!) for sm_80/86/89 when TMA 1-pass is inactive.
  const int nqt = (L + 31) >> 5;
  const int nkt = (L + 63) >> 6;
  const int occ_mult = (nsm <= 108) ? 3 : 2;  // 3 CTAs/SM on A100 (sm_80), 2 CTAs/SM on sm_86/89
  bool use_1pass_cp = false;
  int cp_g_max = 0;
  uint64_t cp_dq_tmp_bytes = 0ULL;
  const int cp1p_mode = sm89_ta_1pass_mode();
  const bool cp1p_len_ok = (L >= 320) && (cp1p_mode == 2 || L <= 512);
  if (!is_sm120_dev && cp1p_mode != 0 && cp1p_len_ok && C == L && nqt > 0 && nkt > 0) {
    const uint64_t Tc_c = (uint64_t)C * (uint64_t)L;
    const uint64_t need_rings =
        (uint64_t)n_bf_ring * align256_u64(Tc_c * (uint64_t)kD * sizeof(bf)) +
        align256_u64((uint64_t)kH * Tc_c * sizeof(float));
    const int ntasks_c = ((C + 1) >> 1) * kH;
    const uint64_t spare = (avail_bwd > need_rings) ? (avail_bwd - need_rings) : 0ULL;
    const uint64_t per_cta_dqt = 2ULL * (uint64_t)nqt * 32ULL * 32ULL * sizeof(float);
    const int max_by_spare = (per_cta_dqt > 0ULL)
                                 ? (int)std::min<uint64_t>(spare / per_cta_dqt, (uint64_t)INT32_MAX)
                                 : 0;
    const int min_g = std::min(ntasks_c, nsm);
    const int g_c = std::min({ntasks_c, nsm * occ_mult, max_by_spare});
    if (min_g > 0 && g_c >= min_g) {
      use_1pass_cp = true;
      cp_g_max = g_c;
      cp_dq_tmp_bytes = align256_u64((uint64_t)g_c * per_cta_dqt);
    }
  }
  const bool chunked = (C < L);
  const uint64_t Tc_max = (uint64_t)C * (uint64_t)L;

  BumpAlloc sc{static_cast<uint8_t*>(scratch_ptr), scratch_bytes, 0};
  bool ok = true;
  const bool inline_wo_t = false;  // W8-BW-2: 1-CTA v6_pack_wo_t_kernel + cudaMemsetAsync beat inline by 0.2-0.9 ms (96x) across L=320..624
  bf* wo_t = sc.take<bf>((uint64_t)kD * (uint64_t)kD, &ok);
  uint32_t* g_info_slot = sc.take<uint32_t>(4u, &ok);  // Invocation-owned 256B-aligned control block.
  float* db_f32 = sc.take<float>(db_elems, &ok);
  bf* bias_t = (bias_t_in && !pad_bias) ? const_cast<bf*>(bias_t_in) : sc.take<bf>(b_pad_elems, &ok);
  bf* bias_pad = pad_bias ? sc.take<bf>(b_pad_elems, &ok) : nullptr;
  bf* q_ring = recomp_qg ? sc.take<bf>(Tc_max * (uint64_t)kD, &ok) : nullptr;
  bf* dov_ring = sc.take<bf>(Tc_max * (uint64_t)kD, &ok);
  bf* dxg_ring = sc.take<bf>(Tc_max * (uint64_t)kD, &ok);
  bf* dq_ring = sc.take<bf>(Tc_max * (uint64_t)kD, &ok);
  bf* dk_ring = sc.take<bf>(Tc_max * (uint64_t)kD, &ok);
  bf* dv_ring = sc.take<bf>(Tc_max * (uint64_t)kD, &ok);
  float* delta_ring = sc.take<float>((uint64_t)kH * Tc_max, &ok);
  float* dq_tmp = use_1pass_cp ? sc.take<float>(cp_dq_tmp_bytes / sizeof(float), &ok) : nullptr;
  (void)cp_g_max; (void)need_db_pack_pad;
  if (!ok || !wo_t || !g_info_slot || !db_f32 || !bias_t || (pad_bias && !bias_pad) || !dov_ring || !dxg_ring ||
      !dq_ring || !dk_ring || !dv_ring || !delta_ring || (use_1pass_cp && !dq_tmp)) {
    return cudaErrorMemoryAllocation;
  }

  const bf* bias_eff = pad_bias ? bias_pad : bias;
  const bf* bt_eff = bias_t;
  const unsigned g_pad = pad_bias ? (unsigned)((b_pad_elems + 255ULL) / 256ULL) : 0u;

  cudaError_t e = cudaMemsetAsync(db_f32, 0, (size_t)db_elems * sizeof(float), s);
  if (e != cudaSuccess) return e;
  v6_pack_wo_t_kernel<<<1, 256, 0, s>>>(wo, wo_t);
  e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  (void)inline_wo_t;

  if (pad_bias) {
    v6_pad_bias_kernel<<<g_pad, 256, 0, s>>>(bias, bias_pad, L, bias_ld);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    if (bias_t_in != nullptr) {
      v6_pad_bias_kernel<<<g_pad, 256, 0, s>>>(bias_t_in, bias_t, L, bias_ld);
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }
  }

  uint32_t* g_info = nullptr;
  bool use_1pass = false;
  const int qt_full = L >> 5;
  const int kt_full = L >> 6;
  const dim3 bt_grid((unsigned)((L + 31) / 32), (unsigned)((L + 31) / 32), (unsigned)kH);
  const dim3 unp_grid((unsigned)(nqt * nkt), (unsigned)kH);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  // Fixed launch overhead (~12 us for nonfin scans + fallback guards) outweighs 1-pass compute gain
  // below L=256 on RTX 5090; keep L < 256 on 2-pass (still benefits from odd-L + pre-scaled dsv).
  if (L >= 256 && bwd_1pass_enabled() && is_sm120_dev && nqt > 0 && nkt > 0) {
    g_info = g_info_slot;
    use_1pass = true;
    use_1pass_cp = false;
  }
#endif
  if (use_1pass_cp) {
    g_info = g_info_slot;
  }
  const bool fuse_scan = want_v2 && (use_1pass || use_1pass_cp);

  if (!use_1pass && !use_1pass_cp && bias_t_in == nullptr) {
    if ((L % 32) == 0) v6_bias_transpose_kernel<true><<<bt_grid, 256, 0, s>>>(bias_eff, bias_t, L, bias_ld, bias_ld);
    else               v6_bias_transpose_kernel<false><<<bt_grid, 256, 0, s>>>(bias_eff, bias_t, L, bias_ld, bias_ld);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  CUtensorMap mk_1p{}, mv_1p{}, mb_1p{}, mdb_1p{};
  CUtensorMap mq_full{}, md_full{}, mdq_full{}, mq_last{}, md_last{}, mdq_last{};
  const int rc_first = std::min(C, L);
  const int rc_last = ((L - 1) % C) + 1;
  if (use_1pass) {
    const uint64_t kd[4] = {32ULL, (uint64_t)L, (uint64_t)L, (uint64_t)kH};
    const uint64_t ks[3] = {64ULL, (uint64_t)L * 64ULL, (uint64_t)L * (uint64_t)L * 64ULL};
    const uint32_t kb[4] = {32u, 64u, 1u, 1u};
    const uint64_t bd[3] = {(uint64_t)L, (uint64_t)L, (uint64_t)kH};
    const uint64_t bs[2] = {(uint64_t)bias_ld * 2ULL, (uint64_t)L * (uint64_t)bias_ld * 2ULL};
    const uint32_t bb[3] = {64u, 32u, 1u};
    const uint64_t dbd[3] = {packed_all_db ? (uint64_t)db_ld : (uint64_t)L,
                             (uint64_t)db_head_rows, (uint64_t)kH};
    const uint64_t dbs[2] = {(uint64_t)db_ld * 4ULL, (uint64_t)db_head_rows * (uint64_t)db_ld * 4ULL};
    const uint32_t qb[4] = {32u, 32u, 1u, 1u};
    const uint32_t dqb[3] = {32u, 32u, 1u};
    auto encode_chunk = [&](int rc_e, CUtensorMap* mqo, CUtensorMap* mdo, CUtensorMap* mdqo) -> bool {
      const bf* qe = recomp_qg ? q_ring : q_tape;
      const uint64_t qrows = recomp_qg ? (uint64_t)rc_e : (uint64_t)L;
      const uint64_t qd[4] = {32ULL, (uint64_t)L, qrows, (uint64_t)kH};
      const uint64_t qs[3] = {64ULL, (uint64_t)L * 64ULL, qrows * (uint64_t)L * 64ULL};
      const uint64_t dd[4] = {32ULL, (uint64_t)L, (uint64_t)rc_e, (uint64_t)kH};
      const uint64_t ds[3] = {64ULL, (uint64_t)L * 64ULL, (uint64_t)rc_e * (uint64_t)L * 64ULL};
      const uint64_t dqd[3] = {32ULL, (uint64_t)L, (uint64_t)kH * (uint64_t)rc_e};
      const uint64_t dqs[2] = {64ULL, (uint64_t)L * 64ULL};
      return make_tma_typed_map(mqo, qe, qd, qs, qb, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_64B) &&
             make_tma_typed_map(mdo, dov_ring, dd, ds, qb, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_64B) &&
             make_tma_typed_map(mdqo, dq_ring, dqd, dqs, dqb, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_64B);
    };
    const bool maps_ok =
        make_tma_typed_map(&mk_1p, k_tape, kd, ks, kb, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_64B) &&
        make_tma_typed_map(&mv_1p, v_tape, kd, ks, kb, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_64B) &&
        make_tma_typed_map(&mb_1p, bias_eff, bd, bs, bb, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_128B) &&
        make_tma_typed_map(&mdb_1p, db_f32, dbd, dbs, bb, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, CU_TENSOR_MAP_SWIZZLE_NONE) &&
        encode_chunk(rc_first, &mq_full, &md_full, &mdq_full) &&
        ((rc_last == rc_first) || encode_chunk(rc_last, &mq_last, &md_last, &mdq_last));
    if (!maps_ok) {
      use_1pass = false;
      g_info = nullptr;
      if (bias_t_in == nullptr) {
        if ((L % 32) == 0) v6_bias_transpose_kernel<true><<<bt_grid, 256, 0, s>>>(bias_eff, bias_t, L, bias_ld, bias_ld);
        else               v6_bias_transpose_kernel<false><<<bt_grid, 256, 0, s>>>(bias_eff, bias_t, L, bias_ld, bias_ld);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
      }
    } else {
      e = cudaMemsetAsync(g_info, 0, 16u, s);
      if (e != cudaSuccess) return e;
      if (!fuse_scan) {
        const size_t lse_v4 = ((size_t)kH * (size_t)T) >> 2;
        const unsigned g_sc = (unsigned)std::min<size_t>((lse_v4 + 255u) / 256u, (size_t)nsm * 8u);
        v6_scan_nonfin_u4_kernel<<<g_sc, 256, 0, s>>>(lse, lse_v4, g_info);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
      }
    }
  }
#endif
  if (use_1pass_cp) {
    e = cudaMemsetAsync(g_info, 0, 16u, s);
    if (e != cudaSuccess) return e;
    if (!fuse_scan) {
      const size_t lse_v4 = ((size_t)kH * (size_t)T) >> 2;
      const unsigned g_sc = (unsigned)std::min<size_t>((lse_v4 + 255u) / 256u, (size_t)nsm * 8u);
      v6_scan_nonfin_u4_kernel<<<g_sc, 256, 0, s>>>(lse, lse_v4, g_info);
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }
  }

  const bool ebnt_split = (transposed != 0) && end_bias_no_transpose;
  const bool b1_inline_db = !chunked && !ebnt_split;
  const bool run_db_end = chunked || ebnt_split;
  const bool drop = (keep_u8 != nullptr);
  const size_t LL = (size_t)T;
  const bool direct_dq = (nkt == 1);
  const bool swz2 = (L <= 256);
  (void)direct_dq; (void)swz2;
  for (int ro = 0; ro < L; ro += C) {
    const int rc = std::min(C, L - ro);
    const size_t Tc = (size_t)rc * (size_t)L;

    // Stage 1: B3 (recompute Q/G or read G tape, Wo^T, dO_v, dG, delta, dXg)
    B3Params b3p{};
    b3p.x = x; b3p.dout = dout; b3p.o_tape = o_tape;
    // v6_b3_chunk_kernel indexes g_tape by gt_h = row_off * L + tk; pass base pointer (no double-offset!).
    b3p.g_tape = recomp_qg ? nullptr : g_tape;
    b3p.stats = stats; b3p.wp_f1 = wp_f1; b3p.bvec_f1 = bvec_f1;
    b3p.wo_t = wo_t;
    b3p.wp_b1 = wp_b1;
    b3p.seq_mask = seq_mask; b3p.keep_u8 = keep_u8; b3p.kr_ptr = kr_ptr;
    b3p.q_out = recomp_qg ? q_ring : nullptr;
    b3p.dov_out = dov_ring; b3p.dxg_out = dxg_ring; b3p.delta_out = delta_ring;
    b3p.lse = fuse_scan ? lse : nullptr;
    b3p.g_info = fuse_scan ? g_info : nullptr;
    b3p.L = L; b3p.row_off = ro; b3p.row_cnt = rc; b3p.transposed = transposed;
    const unsigned g_b3 = (unsigned)((Tc + 63u) / 64u);
    if (fuse_scan) {
      if (recomp_qg) {
        if (drop) v6_b3_chunk_kernel<true, true, true><<<g_b3, 256, kB3Smem, s>>>(b3p);
        else      v6_b3_chunk_kernel<true, false, true><<<g_b3, 256, kB3Smem, s>>>(b3p);
      } else {
        if (drop) v6_b3_chunk_kernel<false, true, true><<<g_b3, 256, kB3Smem, s>>>(b3p);
        else      v6_b3_chunk_kernel<false, false, true><<<g_b3, 256, kB3Smem, s>>>(b3p);
      }
    } else {
      if (recomp_qg) {
        if (drop) v6_b3_chunk_kernel<true, true, false><<<g_b3, 256, kB3Smem, s>>>(b3p);
        else      v6_b3_chunk_kernel<true, false, false><<<g_b3, 256, kB3Smem, s>>>(b3p);
      } else {
        if (drop) v6_b3_chunk_kernel<false, true, false><<<g_b3, 256, kB3Smem, s>>>(b3p);
        else      v6_b3_chunk_kernel<false, false, false><<<g_b3, 256, kB3Smem, s>>>(b3p);
      }
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;

    const bf* q_eff = recomp_qg ? q_ring : q_tape;
    const size_t q_stride = recomp_qg ? Tc : LL;
    const size_t q_off = recomp_qg ? 0u : ((size_t)ro * (size_t)L);

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
    if (use_1pass) {
      const bool is_full_rc = (rc == rc_first);
      const CUtensorMap& mq_1p = is_full_rc ? mq_full : mq_last;
      const CUtensorMap& md_1p = is_full_rc ? md_full : md_last;
      const CUtensorMap& mdq_1p = is_full_rc ? mdq_full : mdq_last;
      if (!fuse_scan) {
        const size_t dlt_v4 = ((size_t)kH * Tc) >> 2;
        const unsigned g_sc = (unsigned)std::min<size_t>((dlt_v4 + 255u) / 256u, (size_t)nsm * 8u);
        v6_scan_nonfin_u4_kernel<<<g_sc, 256, 0, s>>>(delta_ring, dlt_v4, g_info);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
      }
      if (!direct_dq) {
        e = cudaMemsetAsync(dq_ring, 0, Tc * (size_t)kD * sizeof(bf), s);
        if (e != cudaSuccess) return e;
      }
      const int ntasks = ((rc + 1) >> 1) * kH * nkt;
      const unsigned g_1p = (unsigned)std::min(ntasks, nsm * 2);
      const int q_ro = recomp_qg ? 0 : ro;
      if (want_v2) {
        if (packed_all_db) {
          if (direct_dq) {
            if (swz2) v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, true, true, true><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
            else      v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, true, true, true><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
          } else {
            if (swz2) v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, false, true, true><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
            else      v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, false, true, true><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
          }
        } else {
          if (direct_dq) {
            if (swz2) v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, true, true, false><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
            else      v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, true, true, false><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
          } else {
            if (swz2) v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, false, true, false><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
            else      v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, false, true, false><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
          }
        }
      } else {
        if (direct_dq) {
          if (swz2) v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, true, false, false><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
          else      v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, true, false, false><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
        } else {
          if (swz2) v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, false, false, false><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
          else      v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, false, false, false><<<g_1p, 256, kBwd1pSmem, s>>>(L, ro, rc, q_ro, nqt, nkt, mq_1p, md_1p, mk_1p, mv_1p, mb_1p, mdb_1p, mdq_1p, lse, delta_ring, dk_ring, dv_ring, g_info);
        }
      }
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
      // Transition state machine (no-op unless g_info[0]!=0): when chunked, unpack prior packed dB
      // and finalize g_info[2..3]. Single-chunk (!chunked) has no prior chunk, so skip both launches.
      if (chunked) {
        v6_unpack_dbias_v4_32x64_kernel<<<unp_grid, 128, 0, s>>>(db_f32, L, db_ld, nkt, qt_full, kt_full, g_info, true, db_head_rows, packed_all_db);
      }
      if (bias_t_in == nullptr) {
        if ((L % 32) == 0) v6_bias_transpose_kernel<true><<<bt_grid, 256, 0, s>>>(bias_eff, bias_t, L, bias_ld, bias_ld, g_info, chunked);
        else               v6_bias_transpose_kernel<false><<<bt_grid, 256, 0, s>>>(bias_eff, bias_t, L, bias_ld, bias_ld, g_info, chunked);
      }
      if (chunked) {
        v6_mark_fallback_done_kernel<<<1, 1, 0, s>>>(g_info);
      }
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }
#endif
    if (use_1pass_cp) {
      if (!fuse_scan) {
        const size_t dlt_v4 = ((size_t)kH * Tc) >> 2;
        const unsigned g_sc = (unsigned)std::min<size_t>((dlt_v4 + 255u) / 256u, (size_t)nsm * 8u);
        v6_scan_nonfin_u4_kernel<<<g_sc, 256, 0, s>>>(delta_ring, dlt_v4, g_info);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
      }
      const int ntasks = ((rc + 1) >> 1) * kH;
      const unsigned g_1p = (unsigned)std::min(ntasks, cp_g_max);
      if ((L % 64) == 0 && !pad_bias && db_ld == L) {
        v6_ta_bwd_1pass_bq32_r2_cp_kernel<0, false><<<g_1p, 256, kBwd1pCpSmem, s>>>(
            q_eff, dov_ring, k_tape, v_tape, bias_eff, lse, delta_ring,
            dq_tmp, dq_ring, db_f32, dk_ring, dv_ring, L, L, g_info);
      } else {
        v6_ta_bwd_1pass_bq32_r2_cp_kernel<0, true><<<g_1p, 256, kBwd1pCpSmem, s>>>(
            q_eff, dov_ring, k_tape, v_tape, bias_eff, lse, delta_ring,
            dq_tmp, dq_ring, db_f32, dk_ring, dv_ring, L, bias_ld, g_info);
      }
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
      if (bias_t_in == nullptr) {
        if ((L % 32) == 0) v6_bias_transpose_kernel<true><<<bt_grid, 256, 0, s>>>(bias_eff, bias_t, L, bias_ld, bias_ld, g_info, chunked);
        else               v6_bias_transpose_kernel<false><<<bt_grid, 256, 0, s>>>(bias_eff, bias_t, L, bias_ld, bias_ld, g_info, chunked);
      }
      if (chunked) {
        v6_mark_fallback_done_kernel<<<1, 1, 0, s>>>(g_info);
      }
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }

    // Stage 2: dQ + exact FP32 dB atomics (early-exits immediately if g_info[0] == 0)
    e = launch_dq(q_eff, k_tape, v_tape, dov_ring, bias_eff, lse, delta_ring, dq_ring, db_f32,
                  q_stride, q_off, L, ro, rc, bias_ld, db_ld, (use_1pass || use_1pass_cp) ? g_info : nullptr, s,
                  db_head_rows);
    if (e != cudaSuccess) return e;

    // Stage 3: dKV (sw2 grid, VOL=0, 4 CTAs/SM; early-exits immediately if g_info[0] == 0)
    e = launch_dkv_sw2(q_eff, k_tape, v_tape, dov_ring, bt_eff, lse, delta_ring, dk_ring, dv_ring,
                       q_stride, q_off, L, ro, rc, bias_ld, (use_1pass || use_1pass_cp) ? g_info : nullptr, s);
    if (e != cudaSuccess) return e;

    if (use_1pass && !chunked) {
      // Unpack packed-v4 dB -> canonical row-major before single-chunk v6_b1_compact_kernel reads db_f32.
      v6_unpack_dbias_v4_32x64_kernel<<<unp_grid, 128, 0, s>>>(db_f32, L, db_ld, nkt, qt_full, kt_full, g_info, false, db_head_rows, packed_all_db);
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }

    // Stage 4: B1 (+ LN_bwd + dout_res + ADD_DZ; + dB@Wb inline when b1_inline_db)
    B1Params b1p{};
    b1p.seq_mask = seq_mask;
    b1p.dq = dq_ring; b1p.dk = dk_ring; b1p.dv = dv_ring; b1p.dxg = dxg_ring;
    b1p.wp_b1 = wp_b1;
    b1p.db_f32 = b1_inline_db ? db_f32 : nullptr;
    b1p.wb = wb; b1p.x = x; b1p.stats = stats;
    b1p.dout_res = add_res ? dout : nullptr;
    b1p.gamma = gamma; b1p.dpair = dpair;
    b1p.L = L; b1p.row_off = ro; b1p.row_cnt = rc; b1p.transposed = transposed;
    b1p.db_ld = db_ld;
    b1p.db_head_rows = db_head_rows;
    const size_t ntile = (Tc + 15u) / 16u;
    const unsigned g_b1 = (unsigned)((ntile + 7u) / 8u);
    if (b1_inline_db) {
      if (add_dz) v6_b1_compact_kernel<true, true><<<g_b1, 256, kB1Smem, s>>>(b1p);
      else        v6_b1_compact_kernel<true, false><<<g_b1, 256, kB1Smem, s>>>(b1p);
    } else {
      if (add_dz) v6_b1_compact_kernel<false, true><<<g_b1, 256, kB1Smem, s>>>(b1p);
      else        v6_b1_compact_kernel<false, false><<<g_b1, 256, kB1Smem, s>>>(b1p);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }

  if (run_db_end) {
    if (chunked && use_1pass) {
      v6_unpack_dbias_v4_32x64_kernel<<<unp_grid, 128, 0, s>>>(db_f32, L, db_ld, nkt, qt_full, kt_full, g_info, false, db_head_rows, packed_all_db);
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
    }
    // Stage 5: Add ONLY LN_bwd(dB @ W_B) onto dpair in-place (zero dout HBM read!)
    // When ebnt_split (ending==1 && end_bias_no_transpose==1), recompute untransposed
    // LN stats directly from x[arow, bcol] and accumulate onto dpair[tk].
    const unsigned g_end = (unsigned)((T + 63ULL) / 64ULL);
    if (ebnt_split) {
      v6_b1_db_ln_end_kernel<true><<<g_end, 256, 0, s>>>(db_f32, wb, x, stats, gamma, seq_mask, dpair, L, 0, db_ld, db_head_rows, eps);
    } else {
      v6_b1_db_ln_end_kernel<false><<<g_end, 256, 0, s>>>(db_f32, wb, x, stats, gamma, seq_mask, dpair, L, transposed, db_ld, db_head_rows, eps);
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }
  return cudaSuccess;
}

static cudaError_t preload_w10c_v6_kernels(int dev) {
  cudaFuncAttributes fa{};
  cudaError_t e = cudaSuccess;
#if !defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120)
  if (is_sm120_plus(dev)) {
    e = cudaFuncGetAttributes(&fa, (const void*)v6_dq_r3_kernel<true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_dq_r3_kernel<true, true>);
  }
#endif
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_chunk_kernel<true, false, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_chunk_kernel<false, true, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_chunk_kernel<false, true, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_chunk_kernel<false, false, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_w64_512t_kernel<false>);
  if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_kvb_w64_512t_kernel<true>, kKvbW64TrSmem, nullptr);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_w64_512t_kernel<true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_kernel<true, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_kernel<true, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_kernel<false, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_tiled_kernel<true, true, false, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_tiled_kernel<true, true, false, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_tiled_kernel<true, false, false, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_bias_stats_tiled_kernel<true, false, false, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b1_db_ln_end_kernel<false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b1_db_ln_end_kernel<true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_kernel<false, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_kernel<false, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_kernel<true, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_kernel<true, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<true, false, false, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<true, true, false, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<true, true, true, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<false, false, false, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<false, true, true, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_pad_bias_kernel);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_scan_nonfin_u4_kernel);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_mark_fallback_done_kernel);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_unpack_dbias_v4_32x64_kernel);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_cp_kernel<0, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_cp_kernel<0, true>);
  if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_b3_chunk_kernel<true, false, true>, kB3Smem, nullptr);
  if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_b3_chunk_kernel<true, true, true>, kB3Smem, nullptr);
  if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_b3_chunk_kernel<false, false, true>, kB3Smem, nullptr);
  if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_b3_chunk_kernel<false, true, true>, kB3Smem, nullptr);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_kernel<true, false, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_kernel<true, true, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_kernel<false, false, true>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_kernel<false, true, true>);
  auto warm_f2f3 = [&](const void* fn) -> cudaError_t {
    cudaError_t ce = RuntimeCache::set_smem(fn, kF2F3CpSmem, nullptr);
    if (ce == cudaSuccess) ce = cudaFuncGetAttributes(&fa, fn);
    return ce;
  };
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<false, false, false, false, false>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<false, false, true, true, false>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<true, false, false, false, false>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<true, false, true, true, false>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<true, true, false, false, false>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<true, true, true, true, false>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<false, true, false, false, false>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<false, true, true, true, false>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<false, false, false, false, true>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<false, false, true, true, true>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<true, false, false, false, true>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<true, false, true, true, true>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<true, true, false, false, true>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<true, true, true, true, true>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<false, true, false, false, true>);
  if (e == cudaSuccess) e = warm_f2f3((const void*)v6_f2f3_cp_kernel<false, true, true, true, true>);
  if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_dq_chunk_ld_kernel<true, false>, kDqSmem, nullptr);
  if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_dq_chunk_ld_kernel<true, true>, kDqSmem, nullptr);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_dq_chunk_ld_kernel<true, false>);
  if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_dq_chunk_ld_kernel<true, true>);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  if (e == cudaSuccess && is_sm120_plus(dev)) {
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_f2_tma_kernel<64, 2, 3, 2, 4, true>, kF2TmaSmem3, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_f2_tma_kernel<64, 2, 3, 2, 4, false>, kF2TmaSmem3, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, false>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, false>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, true>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, true>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, false, true, false>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, false, true, false>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, true, true, false>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, true, true, false>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, false, true, true>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, false, true, true>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, true, true, true>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, true, true, true>, kBwd1pSmem, nullptr);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_w32_tma_kernel<true, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_w32_tma_kernel<false, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_w32_tma_kernel<false, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_kvb_w32_tma_kernel<false, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<64, 2, 2, 2, 4, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<64, 2, 2, 2, 4, false, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<64, 2, 3, 2, 4, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<64, 2, 3, 2, 4, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<64, 2, 3, 2, 4, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<64, 2, 3, 2, 4, false, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<128, 2, 2, 2, 2, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<128, 2, 2, 2, 2, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<128, 2, 2, 2, 2, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<128, 2, 2, 2, 2, false, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<128, 2, 3, 2, 2, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<128, 2, 3, 2, 2, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<128, 2, 3, 2, 2, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<128, 2, 3, 2, 2, false, true>);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, true, false>, kF2Tma128Bn64Smem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, false, false>, kF2Tma128Bn64Smem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, true, true>, kF2Tma128Bn64Smem, nullptr);
    if (e == cudaSuccess) e = RuntimeCache::set_smem((const void*)v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, false, true>, kF2Tma128Bn64Smem, nullptr);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, false, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, false, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, false, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, true, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, true, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, false, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, false, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<0, true, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_ta_bwd_1pass_bq32_r2_tma_kernel<2, true, true, true>);
    (void)bwd_1pass_enabled();
    (void)f2_k3_enabled();
    (void)f2_bm_mode();
    (void)f2_k3_mode();
    (void)f2_bm128_k3_mode();
    (void)f2_bn_mode();
  }
#else
  (void)dev;
#endif
  (void)kvb_mode();
  (void)sm89_ta_1pass_enabled();
  (void)sm120_ta_1pass_v2_enabled();
  (void)sm120_ta_f2f3_mode();
  (void)dq_r3_mode();
  (void)fwd_mid_l2_budget_bytes();
  (void)lazy_sm_enabled();
  (void)fuse_bias_stats_enabled();
  return e;
}

static inline Tc2Status map_cuda_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  return TC2_ERR_CUDA;
}

}  // namespace

extern "C" {

TC2_EXPORT Tc2Status tc2_trunk_sm120a_ta_v6_warmup(int dev) {
  int prev = 0;
  bool switched = false;
  if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
    if (cudaSetDevice(dev) != cudaSuccess) return TC2_ERR_CUDA;
    switched = true;
  }
  if (auto pe = preload_w10c_v6_kernels(dev); pe != cudaSuccess) {
    if (switched) (void)cudaSetDevice(prev);
    return map_cuda_err(pe);
  }
  auto ck = [&](const void* fn, int bytes) -> cudaError_t {
    return RuntimeCache::set_smem(fn, bytes, nullptr);
  };
  cudaError_t e = cudaSuccess;
  if ((e = ck((const void*)v6_b3_chunk_kernel<true, false>, kB3Smem)) == cudaSuccess)
    e = ck((const void*)v6_b3_chunk_kernel<true, true>, kB3Smem);
  if (e == cudaSuccess) e = ck((const void*)v6_b3_chunk_kernel<false, false>, kB3Smem);
  if (e == cudaSuccess) e = ck((const void*)v6_b3_chunk_kernel<false, true>, kB3Smem);
  if (e == cudaSuccess) e = ck((const void*)v6_dq_chunk_kernel<true, false>, kDqSmem);
  if (e == cudaSuccess) e = ck((const void*)v6_dq_chunk_kernel<true, true>, kDqSmem);
  {
    cudaFuncAttributes fa{};
    // Preload v6 dQ, dKV, and all 5 reachable f2_chunk specializations for cold CMDBUF=1 capture
    // on all arches (RuntimeCache::set_smem skips cudaFuncSetAttribute when SMEM <= 48 KiB).
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_kernel<true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_kernel<true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_kernel<false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_kernel<false, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_dq_chunk_kernel<true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_dq_chunk_kernel<true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_dkv_chunk_sw2_kernel<false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_dkv_chunk_sw2_kernel<false, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_dkv_chunk_sw2_kernel<true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<true, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<true, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<true, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<false, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_chunk_kernel<false, true, true>);
    // W18-3: Preload all 4 MXFP8 B3 (>48 KiB SMEM) and all 6 MXFP8 F3 specializations
    // before cold CUDA Graph capture so RuntimeCache::set_smem never hits
    // cudaErrorStreamCaptureUnsupported inside capture.
    if (e == cudaSuccess) e = ck((const void*)v6_b3_chunk_mxfp8_kernel<true, false, false>, kB3Smem);
    if (e == cudaSuccess) e = ck((const void*)v6_b3_chunk_mxfp8_kernel<true, true, false>, kB3Smem);
    if (e == cudaSuccess) e = ck((const void*)v6_b3_chunk_mxfp8_kernel<false, false, false>, kB3Smem);
    if (e == cudaSuccess) e = ck((const void*)v6_b3_chunk_mxfp8_kernel<false, true, false>, kB3Smem);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_mxfp8_kernel<true, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_mxfp8_kernel<true, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_mxfp8_kernel<false, false, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_b3_chunk_mxfp8_kernel<false, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_mxfp8_kernel<false, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_mxfp8_kernel<false, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_mxfp8_kernel<false, false, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_mxfp8_kernel<true, true, false>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_mxfp8_kernel<true, true, true>);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f3_chunk_mxfp8_kernel<true, false, true>);
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
    if (e == cudaSuccess && is_sm120_plus(dev)) {
      if (e == cudaSuccess) e = ck((const void*)v6_f2_tma_kernel<64, 2, 2, 2, 4, true>, kF2TmaSmem);
      if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<64, 2, 2, 2, 4, true>);
      if (e == cudaSuccess) e = ck((const void*)v6_f2_tma_kernel<64, 2, 2, 2, 4, false>, kF2TmaSmem);
      if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, (const void*)v6_f2_tma_kernel<64, 2, 2, 2, 4, false>);
      (void)tma_encoder();
      (void)bw_tma_enabled();
    }
#endif
  }
  (void)RuntimeCache::sm_count(dev);
  if (switched) (void)cudaSetDevice(prev);
  return map_cuda_err(e);
}

TC2_EXPORT size_t tc2_trunk_sm120a_ta_v6_fwd_scratch_bytes(
    int L, int save_for_bwd, int has_bias_in) {
  return (size_t)calc_fwd_scratch_bytes(L, save_for_bwd != 0, has_bias_in != 0);
}

TC2_EXPORT size_t tc2_trunk_sm120a_ta_v6_bwd_scratch_bytes(
    int L, int tape_mode, int /*db_atomic*/) {
  return (size_t)calc_bwd_scratch_bytes(L, tape_mode);
}

TC2_EXPORT int tc2_trunk_sm120a_ta_v6_fwd_cabi(
    const void* x, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    const void* bias_in_opt, void* out, float* stats,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* bias_buf, void* bias_t_buf, void* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int transposed, float eps, int save_for_bwd, int add_res,
    int dev, void* stream) {
  return (int)launch_full_fwd(
      static_cast<const bf*>(x), seq_mask,
      static_cast<const bf*>(wp_f1), bvec_f1,
      static_cast<const bf*>(wo), static_cast<const bf*>(bo_bf16),
      static_cast<const bf*>(bias_in_opt), static_cast<bf*>(out), stats,
      static_cast<bf*>(q_buf), static_cast<bf*>(k_buf),
      static_cast<bf*>(v_buf), static_cast<bf*>(g_buf),
      static_cast<bf*>(bias_buf), static_cast<bf*>(bias_t_buf),
      static_cast<bf*>(o_buf), lse_buf,
      keep_u8, kr_ptr, scratch_ptr, (uint64_t)scratch_bytes,
      L, transposed, eps, save_for_bwd != 0, add_res != 0,
      dev, static_cast<cudaStream_t>(stream),
      /*prefer_single_chunk=*/L == 320 && save_for_bwd && !q_buf && !g_buf && !bias_in_opt && !bias_t_buf);
}

// Backward-compatible v2 C-ABI wrapper supporting optional non-separable 2D pair_mask_2d [L, L] U8.
// When pair_mask_2d == nullptr, executes the exact zero-overhead standard V1_SM120A fast path.
TC2_EXPORT int tc2_trunk_sm120a_ta_v6_fwd_cabi_v2(
    const void* x, const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    const void* bias_in_opt, void* out, float* stats,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* bias_buf, void* bias_t_buf, void* o_buf, float* lse_buf,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int transposed, float eps, int save_for_bwd, int add_res,
    int dev, void* stream) {
  return (int)launch_full_fwd(
      static_cast<const bf*>(x), seq_mask,
      static_cast<const bf*>(wp_f1), bvec_f1,
      static_cast<const bf*>(wo), static_cast<const bf*>(bo_bf16),
      static_cast<const bf*>(bias_in_opt), static_cast<bf*>(out), stats,
      static_cast<bf*>(q_buf), static_cast<bf*>(k_buf),
      static_cast<bf*>(v_buf), static_cast<bf*>(g_buf),
      static_cast<bf*>(bias_buf), static_cast<bf*>(bias_t_buf),
      static_cast<bf*>(o_buf), lse_buf,
      keep_u8, kr_ptr, scratch_ptr, (uint64_t)scratch_bytes,
      L, transposed, eps, save_for_bwd != 0, add_res != 0,
      dev, static_cast<cudaStream_t>(stream),
      /*prefer_single_chunk=*/L == 320 && save_for_bwd && !q_buf && !g_buf && !bias_in_opt && !bias_t_buf,
      pair_mask_2d);
}

TC2_EXPORT int tc2_trunk_sm120a_ta_v6_bwd_cabi(
    const void* x, const void* dout, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* bias_t_in, const void* o_tape,
    const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, int add_res, int add_dz,
    int tape_mode, void* stream) {
  return (int)launch_full_bwd(
      static_cast<const bf*>(x), static_cast<const bf*>(dout), seq_mask,
      static_cast<const bf*>(wp_f1), bvec_f1,
      static_cast<const bf*>(wp_b1), static_cast<const bf*>(wb),
      static_cast<const bf*>(wo), gamma,
      static_cast<const bf*>(q_tape), static_cast<const bf*>(k_tape),
      static_cast<const bf*>(v_tape), static_cast<const bf*>(g_tape),
      static_cast<const bf*>(bias), static_cast<const bf*>(bias_t_in),
      static_cast<const bf*>(o_tape), lse, stats,
      static_cast<bf*>(dpair), scratch_ptr, (uint64_t)scratch_bytes,
      keep_u8, kr_ptr, L, transposed, add_res != 0, add_dz != 0,
      tape_mode, static_cast<cudaStream_t>(stream));
}

// Internal (hidden visibility) C-ABI helper for triattn_sm120a_v6_olse_tu.cu to forward
// end_bias_no_transpose + eps without changing exported tc2_trunk_sm120a_ta_v6_bwd_cabi.
__attribute__((visibility("hidden"))) int tc2_trunk_sm120a_ta_v6_bwd_cabi_ebnt(
    const void* x, const void* dout, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* bias_t_in, const void* o_tape,
    const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, int add_res, int add_dz,
    int tape_mode, int end_bias_no_transpose, float eps, void* stream) {
  return (int)launch_full_bwd(
      static_cast<const bf*>(x), static_cast<const bf*>(dout), seq_mask,
      static_cast<const bf*>(wp_f1), bvec_f1,
      static_cast<const bf*>(wp_b1), static_cast<const bf*>(wb),
      static_cast<const bf*>(wo), gamma,
      static_cast<const bf*>(q_tape), static_cast<const bf*>(k_tape),
      static_cast<const bf*>(v_tape), static_cast<const bf*>(g_tape),
      static_cast<const bf*>(bias), static_cast<const bf*>(bias_t_in),
      static_cast<const bf*>(o_tape), lse, stats,
      static_cast<bf*>(dpair), scratch_ptr, (uint64_t)scratch_bytes,
      keep_u8, kr_ptr, L, transposed, add_res != 0, add_dz != 0,
      tape_mode, static_cast<cudaStream_t>(stream),
      end_bias_no_transpose != 0, eps);
}

TC2_EXPORT Tc2Status tc2_trunk_sm120a_ta_v6_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != kD) return TC2_ERR_INVALID_ARG;
  const int L = (int)args->dims->L;
  if (L < kMinL || L > kMaxL) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->z_out.dtype != TC2_DTYPE_BF16) return TC2_ERR_INVALID_ARG;
  if (args->z_in.cols != kD || args->z_out.cols != kD) return TC2_ERR_INVALID_ARG;
  if (args->z_in.ld != kD || args->z_out.ld != kD) return TC2_ERR_INVALID_ARG;
  if (!args->z_in.ptr || !args->z_out.ptr) return TC2_ERR_INVALID_ARG;
  if (args->ln_stats_out.valid != 0) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes > 0 && !args->ctx->scratch_ptr) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_ptr(args->z_in.ptr, 16) || !is_aligned_ptr(args->z_out.ptr, 16) ||
      !is_aligned_ptr(args->ctx->scratch_ptr, 16) || !is_aligned_ptr(args->ctx->tape_base, 16)) {
    return TC2_ERR_INVALID_ARG;
  }

  Sm120TriAttnWeights w{};
  if (!unpack_sm120_ta_weights(args->ctx->weight_slab_base, args->weights, &w)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  if (args->z_in.rows < T || args->z_out.rows < T) return TC2_ERR_INVALID_ARG;
  const int idx = args->ending ? 1 : 0;
  const bool save = args->save_for_bwd != 0;
  bf *q_buf = nullptr, *k_buf = nullptr, *v_buf = nullptr, *g_buf = nullptr;
  bf *bias_buf = nullptr, *bias_t_buf = nullptr, *o_buf = nullptr;
  float *lse_buf = nullptr, *stats = nullptr;
  if (save) {
    if (!args->tape || !args->ctx->tape_base || args->ctx->tape_bytes == 0) return TC2_ERR_INVALID_ARG;
    const uint64_t p_step = align256_u64(T * (uint64_t)kD * sizeof(bf));
    const uint64_t kv_bytes = 2ULL * p_step;
    const uint64_t b_bytes = (uint64_t)kH * T * sizeof(bf);
    const uint64_t o_bytes = T * (uint64_t)kD * sizeof(bf);
    const uint64_t lse_bytes = (uint64_t)kH * T * sizeof(float);
    const uint64_t st_bytes = 2ULL * T * sizeof(float);
    const auto& sq = args->tape->ta_qkvg[idx];
    const auto& sb = args->tape->ta_bias[idx];
    const auto& so = args->tape->ta_o[idx];
    const auto& sl = args->tape->ta_lse[idx];
    const auto& ss = args->tape->ta_st_in[idx];
    const int req_tm = resolve_v6_tape_mode(args->reserved);
    const int eff_tape_mode = (req_tm > 0 && sq.bytes >= 4ULL * p_step) ? 1 : 0;
    const uint64_t req_qkvg_bytes = (eff_tape_mode > 0) ? (4ULL * p_step) : kv_bytes;
    void* tb_v = args->ctx->tape_base;
    const uint64_t tbytes = args->ctx->tape_bytes;
    if (!slice_valid(tb_v, tbytes, sq, req_qkvg_bytes, true) ||
        !slice_valid(tb_v, tbytes, sb, b_bytes, true) ||
        !slice_valid(tb_v, tbytes, so, o_bytes, true) ||
        !slice_valid(tb_v, tbytes, sl, lse_bytes, true) ||
        !slice_valid(tb_v, tbytes, ss, st_bytes, true)) {
      return TC2_ERR_INVALID_ARG;
    }
    const auto& sbt = args->tape->ln_stats[2 + idx];
    const bool want_inline_bt =
        resolve_v6_inline_bt(args->reserved) &&
        ((args->tape->save_mask & TC2_SAVE_LN_STATS) != 0u) &&
        sbt.bytes >= b_bytes;
    if (want_inline_bt && !slice_valid(tb_v, tbytes, sbt, b_bytes, true)) {
      return TC2_ERR_INVALID_ARG;
    }
    const Tc2TapeSlice all_s[6] = {
        sq, sb, so, sl, ss, want_inline_bt ? sbt : Tc2TapeSlice{0ULL, 0ULL}};
    if (!tape_slices_disjoint(tb_v, all_s, 6)) return TC2_ERR_INVALID_ARG;
    const uint64_t pair_bytes = T * (uint64_t)kD * sizeof(bf);
    uint8_t* tb = static_cast<uint8_t*>(tb_v);
    for (int i = 0; i < 6; ++i) {
      if (ranges_overlap(args->z_out.ptr, pair_bytes, tb + all_s[i].offset, all_s[i].bytes) ||
          ranges_overlap(args->z_in.ptr, pair_bytes, tb + all_s[i].offset, all_s[i].bytes)) {
        return TC2_ERR_INVALID_ARG;
      }
    }
    k_buf = reinterpret_cast<bf*>(tb + sq.offset);
    v_buf = reinterpret_cast<bf*>(tb + sq.offset + p_step);
    if (eff_tape_mode > 0) {
      q_buf = reinterpret_cast<bf*>(tb + sq.offset + 2ULL * p_step);
      g_buf = reinterpret_cast<bf*>(tb + sq.offset + 3ULL * p_step);
    }
    bias_buf = reinterpret_cast<bf*>(tb + sb.offset);
    if (want_inline_bt) bias_t_buf = reinterpret_cast<bf*>(tb + sbt.offset);
    o_buf = reinterpret_cast<bf*>(tb + so.offset);
    lse_buf = reinterpret_cast<float*>(tb + sl.offset);
    stats = reinterpret_cast<float*>(tb + ss.offset);
  }
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
  auto e = launch_full_fwd(
      static_cast<const bf*>(args->z_in.ptr), seq_mask,
      w.wp_f1, w.bvec_f1, w.wo, w.bo_bf16, nullptr,
      static_cast<bf*>(args->z_out.ptr), stats,
      q_buf, k_buf, v_buf, g_buf, bias_buf, bias_t_buf, o_buf, lse_buf,
      args->keep_u8, args->keep_rate_ptr,
      args->ctx->scratch_ptr, args->ctx->scratch_bytes,
      L, args->ending ? 1 : 0, args->eps, save, args->add_residual != 0,
      (int)args->ctx->device_ordinal, static_cast<cudaStream_t>(args->ctx->stream),
      /*prefer_single_chunk=*/false, /*pair_mask_2d=*/nullptr,
      /*end_bias_no_transpose=*/resolve_end_bias_no_transpose(args->reserved));
  return map_cuda_err(e);
}

TC2_EXPORT Tc2Status tc2_trunk_sm120a_ta_v6_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != kD) return TC2_ERR_INVALID_ARG;
  const int L = (int)args->dims->L;
  if (L < kMinL || L > kMaxL) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->dz_out.dtype != TC2_DTYPE_BF16 ||
      args->dz_in.dtype != TC2_DTYPE_BF16) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->z_in.cols != kD || args->dz_out.cols != kD || args->dz_in.cols != kD) return TC2_ERR_INVALID_ARG;
  if (args->z_in.ld != kD || args->dz_out.ld != kD || args->dz_in.ld != kD) return TC2_ERR_INVALID_ARG;
  if (!args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!args->ctx->scratch_ptr || args->ctx->scratch_bytes == 0 ||
      !args->ctx->tape_base || args->ctx->tape_bytes == 0) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned_ptr(args->z_in.ptr, 16) || !is_aligned_ptr(args->dz_out.ptr, 16) ||
      !is_aligned_ptr(args->dz_in.ptr, 16) || !is_aligned_ptr(args->ctx->scratch_ptr, 16) ||
      !is_aligned_ptr(args->ctx->tape_base, 16)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  if (args->z_in.rows < T || args->dz_out.rows < T || args->dz_in.rows < T) return TC2_ERR_INVALID_ARG;
  const uint64_t pair_bytes = T * (uint64_t)kD * sizeof(bf);
  if (ranges_overlap(args->dz_in.ptr, pair_bytes, args->z_in.ptr, pair_bytes) ||
      ranges_overlap(args->dz_in.ptr, pair_bytes, args->dz_out.ptr, pair_bytes)) {
    return TC2_ERR_INVALID_ARG;
  }
  Sm120TriAttnWeights w{};
  if (!unpack_sm120_ta_weights(args->ctx->weight_slab_base, args->weights, &w)) {
    return TC2_ERR_INVALID_ARG;
  }
  const int idx = args->ending ? 1 : 0;
  void* tb_v = args->ctx->tape_base;
  const uint64_t tbytes = args->ctx->tape_bytes;
  const auto& sq = args->tape->ta_qkvg[idx];
  const auto& sb = args->tape->ta_bias[idx];
  const auto& so = args->tape->ta_o[idx];
  const auto& sl = args->tape->ta_lse[idx];
  const auto& ss = args->tape->ta_st_in[idx];
  const uint64_t p_step = align256_u64(T * (uint64_t)kD * sizeof(bf));
  const uint64_t b_bytes = (uint64_t)kH * T * sizeof(bf);
  const int req_tm = resolve_v6_tape_mode(args->reserved[0]);
  const int eff_tape_mode = (req_tm > 0 && sq.bytes >= 4ULL * p_step) ? 1 : 0;
  const uint64_t req_qkvg_bytes = (eff_tape_mode > 0) ? (4ULL * p_step) : (2ULL * p_step);
  if (!slice_valid(tb_v, tbytes, sq, req_qkvg_bytes, true) ||
      !slice_valid(tb_v, tbytes, sb, b_bytes, true) ||
      !slice_valid(tb_v, tbytes, so, T * (uint64_t)kD * sizeof(bf), true) ||
      !slice_valid(tb_v, tbytes, sl, (uint64_t)kH * T * sizeof(float), true) ||
      !slice_valid(tb_v, tbytes, ss, 2ULL * T * sizeof(float), true)) {
    return TC2_ERR_INVALID_ARG;
  }
  const auto& sbt = args->tape->ln_stats[2 + idx];
  const bool want_inline_bt =
      resolve_v6_inline_bt(args->reserved[0]) &&
      ((args->tape->save_mask & TC2_SAVE_LN_STATS) != 0u) &&
      sbt.bytes >= b_bytes;
  if (want_inline_bt && !slice_valid(tb_v, tbytes, sbt, b_bytes, true)) {
    return TC2_ERR_INVALID_ARG;
  }
  const Tc2TapeSlice all_s[6] = {
      sq, sb, so, sl, ss, want_inline_bt ? sbt : Tc2TapeSlice{0ULL, 0ULL}};
  if (!tape_slices_disjoint(tb_v, all_s, 6)) return TC2_ERR_INVALID_ARG;
  uint8_t* tb = static_cast<uint8_t*>(tb_v);
  for (int i = 0; i < 6; ++i) {
    if (ranges_overlap(args->dz_in.ptr, pair_bytes, tb + all_s[i].offset, all_s[i].bytes)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  const bf* q_tape = (eff_tape_mode > 0) ? reinterpret_cast<const bf*>(tb + sq.offset + 2ULL * p_step) : nullptr;
  const bf* g_tape = (eff_tape_mode > 0) ? reinterpret_cast<const bf*>(tb + sq.offset + 3ULL * p_step) : nullptr;
  const bf* bias_t_in = want_inline_bt ? reinterpret_cast<const bf*>(tb + sbt.offset) : nullptr;
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
  auto e = launch_full_bwd(
      static_cast<const bf*>(args->z_in.ptr), static_cast<const bf*>(args->dz_out.ptr), seq_mask,
      w.wp_f1, w.bvec_f1, w.wp_b1, w.wb, w.wo, w.gamma,
      q_tape,
      reinterpret_cast<const bf*>(tb + sq.offset),
      reinterpret_cast<const bf*>(tb + sq.offset + p_step),
      g_tape,
      reinterpret_cast<const bf*>(tb + sb.offset),
      bias_t_in,
      reinterpret_cast<const bf*>(tb + so.offset),
      reinterpret_cast<const float*>(tb + sl.offset),
      reinterpret_cast<const float*>(tb + ss.offset),
      static_cast<bf*>(args->dz_in.ptr),
      args->ctx->scratch_ptr, args->ctx->scratch_bytes,
      args->keep_u8, args->keep_rate_ptr,
      L, args->ending ? 1 : 0, args->add_residual != 0,
      args->cotangent.add_dz != 0,
      eff_tape_mode, static_cast<cudaStream_t>(args->ctx->stream),
      /*end_bias_no_transpose=*/resolve_end_bias_no_transpose(args->reserved[0]),
      args->eps);
  return map_cuda_err(e);
}

// BEGIN_W18_3_MXFP8_VALIDATORS
static constexpr int kW183MaxL = 2048;

static inline bool w183_chunk_bounds_ok(int L, int row_off, int row_cnt) noexcept {
  if (L < 1 || L > kW183MaxL || row_off < 0 || row_cnt <= 0) return false;
  return static_cast<int64_t>(row_off) + static_cast<int64_t>(row_cnt) <= static_cast<int64_t>(L);
}

static inline bool w183_aligned_ok(const void* p, uintptr_t align) noexcept {
  return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

static inline bool w183_validate_f3_mxfp8_args(
    const void* o_in, const void* g_in, const void* wo, const void* bo_bf16,
    const void* res_opt, const uint8_t* keep_u8, const float* kr_ptr,
    const void* out_bf16_opt, const void* o_tape_slice_opt, const void* z_tape_slice_opt,
    int L, int row_off, int row_cnt) noexcept {
  if (!o_in || !g_in || !wo) return false;
  if (!o_tape_slice_opt && !z_tape_slice_opt) return false;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return false;
  if (!w183_chunk_bounds_ok(L, row_off, row_cnt)) return false;
  if (!w183_aligned_ok(o_in, 16) || !w183_aligned_ok(g_in, 16) || !w183_aligned_ok(wo, 16) ||
      !w183_aligned_ok(bo_bf16, 16) || !w183_aligned_ok(res_opt, 16) ||
      !w183_aligned_ok(out_bf16_opt, 16) || !w183_aligned_ok(keep_u8, 8) ||
      !w183_aligned_ok(kr_ptr, 4) || !w183_aligned_ok(o_tape_slice_opt, 256) ||
      !w183_aligned_ok(z_tape_slice_opt, 256)) {
    return false;
  }
  return true;
}

static inline bool w183_validate_b3_mxfp8_args(
    const void* x_in, const void* dout_in, const void* o_tape_slice,
    const void* g_tape_opt, const float* stats_opt,
    const void* wp_f1_opt, const float* bvec_f1_opt,
    const void* wo_t, const void* wp_b1,
    const uint8_t* keep_u8, const float* kr_ptr,
    const void* q_out_opt, const void* dov_out, const void* dxg_out, const float* delta_out,
    int L, int row_off, int row_cnt, int recomp_qg) noexcept {
  if (!dout_in || !o_tape_slice || !wo_t || !wp_b1 || !dov_out || !dxg_out || !delta_out) {
    return false;
  }
  if (!w183_chunk_bounds_ok(L, row_off, row_cnt)) return false;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return false;
  if (recomp_qg && (!x_in || !stats_opt || !wp_f1_opt || !bvec_f1_opt || !q_out_opt)) {
    return false;
  }
  if (!recomp_qg && !g_tape_opt) return false;
  if (!w183_aligned_ok(x_in, 16) || !w183_aligned_ok(dout_in, 16) ||
      !w183_aligned_ok(o_tape_slice, 256) || !w183_aligned_ok(g_tape_opt, 16) ||
      !w183_aligned_ok(stats_opt, 8) || !w183_aligned_ok(wp_f1_opt, 16) ||
      !w183_aligned_ok(bvec_f1_opt, 16) || !w183_aligned_ok(wo_t, 16) ||
      !w183_aligned_ok(wp_b1, 16) || !w183_aligned_ok(keep_u8, 8) ||
      !w183_aligned_ok(kr_ptr, 4) || !w183_aligned_ok(q_out_opt, 16) ||
      !w183_aligned_ok(dov_out, 16) || !w183_aligned_ok(dxg_out, 16) ||
      !w183_aligned_ok(delta_out, 4)) {
    return false;
  }
  return true;
}
// END_W18_3_MXFP8_VALIDATORS

// W18-3 Opt-in Fused MXFP8 UE8M0 TA v6 F3 epilogue & B3 prologue entrypoints.
// Saves o_tape [4, LL, 32] (and optional z_out [LL, 128]) directly from registers in F3
// and unpacks o_tape directly into FP32 registers in B3 (-48% HBM traffic vs BF16).
TC2_EXPORT Tc2Status tc2_trunk_sm120a_ta_v6_f3_mxfp8_cabi(
    const void* o_in, const void* g_in, const void* wo, const void* bo_bf16,
    const void* res_opt, const uint8_t* seq_mask,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* out_bf16_opt,
    void* o_tape_slice_opt,
    void* z_tape_slice_opt,
    uint32_t g_off, int L, int row_off, int row_cnt, int transposed,
    int dev, void* stream_v) {
  if (!w183_validate_f3_mxfp8_args(
          o_in, g_in, wo, bo_bf16, res_opt, keep_u8, kr_ptr,
          out_bf16_opt, o_tape_slice_opt, z_tape_slice_opt, L, row_off, row_cnt)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t LL = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t n_elems = LL * 128ULL;
  const uint64_t soff = ::tc2::fp8_tape::align_up_256(n_elems);
  F3Mxfp8Params fp{};
  fp.o = static_cast<const bf*>(o_in);
  fp.g = static_cast<const bf*>(g_in);
  fp.wo = static_cast<const bf*>(wo);
  fp.bo_bf16 = static_cast<const bf*>(bo_bf16);
  fp.res = static_cast<const bf*>(res_opt);
  fp.seq_mask = seq_mask;
  fp.keep_u8 = keep_u8;
  fp.kr_ptr = kr_ptr;
  fp.out = static_cast<bf*>(out_bf16_opt);
  if (o_tape_slice_opt) {
    fp.o_tape_q = static_cast<uint8_t*>(o_tape_slice_opt);
    fp.o_tape_s = fp.o_tape_q + soff;
  }
  if (z_tape_slice_opt) {
    fp.z_tape_q = static_cast<uint8_t*>(z_tape_slice_opt);
    fp.z_tape_s = fp.z_tape_q + soff;
  }
  fp.g_off = g_off;
  fp.L = L;
  fp.row_off = row_off;
  fp.row_cnt = row_cnt;
  fp.transposed = transposed ? 1 : 0;

  const uint64_t Tc = static_cast<uint64_t>(row_cnt) * static_cast<uint64_t>(L);
  const uint64_t ntile = (Tc + 15ULL) >> 4;
  const unsigned sm = static_cast<unsigned>(RuntimeCache::sm_count(dev));
  const unsigned max_g = (sm > 0u) ? (sm * 4u) : 512u;
  const unsigned g_f3 = static_cast<unsigned>((ntile + 3ULL) >> 2);
  const unsigned grid = (g_f3 < max_g) ? g_f3 : max_g;
  const FastDiv fd_L = FastDiv(static_cast<uint32_t>(L));
  const cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool drop = (keep_u8 != nullptr);
  const bool sot = (o_tape_slice_opt != nullptr);
  const bool sz = (z_tape_slice_opt != nullptr);

  if (!drop && sot && !sz)      v6_f3_chunk_mxfp8_kernel<false, true, false><<<grid, 256, kF3Smem, s>>>(fp, fd_L);
  else if (!drop && sot && sz)  v6_f3_chunk_mxfp8_kernel<false, true, true><<<grid, 256, kF3Smem, s>>>(fp, fd_L);
  else if (!drop && !sot && sz) v6_f3_chunk_mxfp8_kernel<false, false, true><<<grid, 256, kF3Smem, s>>>(fp, fd_L);
  else if (drop && sot && !sz)  v6_f3_chunk_mxfp8_kernel<true, true, false><<<grid, 256, kF3Smem, s>>>(fp, fd_L);
  else if (drop && sot && sz)   v6_f3_chunk_mxfp8_kernel<true, true, true><<<grid, 256, kF3Smem, s>>>(fp, fd_L);
  else                          v6_f3_chunk_mxfp8_kernel<true, false, true><<<grid, 256, kF3Smem, s>>>(fp, fd_L);
  return map_cuda_err(cudaGetLastError());
}

TC2_EXPORT Tc2Status tc2_trunk_sm120a_ta_v6_b3_mxfp8_cabi(
    const void* x_in, const void* dout_in, const void* o_tape_slice,
    const void* g_tape_opt, const float* stats_opt,
    const void* wp_f1_opt, const float* bvec_f1_opt,
    const void* wo_t, const void* wp_b1,
    const uint8_t* seq_mask, const uint8_t* keep_u8, const float* kr_ptr,
    void* q_out_opt, void* dov_out, void* dxg_out, float* delta_out,
    int L, int row_off, int row_cnt, int transposed, int recomp_qg,
    void* stream_v) {
  if (!w183_validate_b3_mxfp8_args(
          x_in, dout_in, o_tape_slice, g_tape_opt, stats_opt,
          wp_f1_opt, bvec_f1_opt, wo_t, wp_b1, keep_u8, kr_ptr,
          q_out_opt, dov_out, dxg_out, delta_out, L, row_off, row_cnt, recomp_qg)) {
    return TC2_ERR_INVALID_ARG;
  }

  const uint64_t LL = static_cast<uint64_t>(L) * static_cast<uint64_t>(L);
  const uint64_t soff = ::tc2::fp8_tape::align_up_256(LL * 128ULL);
  B3Mxfp8Params b3p{};
  b3p.x = static_cast<const bf*>(x_in);
  b3p.dout = static_cast<const bf*>(dout_in);
  b3p.o_tape_q = static_cast<const uint8_t*>(o_tape_slice);
  b3p.o_tape_s = b3p.o_tape_q + soff;
  b3p.g_tape = static_cast<const bf*>(g_tape_opt);
  b3p.stats = stats_opt;
  b3p.wp_f1 = static_cast<const bf*>(wp_f1_opt);
  b3p.bvec_f1 = bvec_f1_opt;
  b3p.wo_t = static_cast<const bf*>(wo_t);
  b3p.wp_b1 = static_cast<const bf*>(wp_b1);
  b3p.seq_mask = seq_mask;
  b3p.keep_u8 = keep_u8;
  b3p.kr_ptr = kr_ptr;
  b3p.q_out = static_cast<bf*>(q_out_opt);
  b3p.dov_out = static_cast<bf*>(dov_out);
  b3p.dxg_out = static_cast<bf*>(dxg_out);
  b3p.delta_out = delta_out;
  b3p.L = L;
  b3p.row_off = row_off;
  b3p.row_cnt = row_cnt;
  b3p.transposed = transposed ? 1 : 0;

  const unsigned Tc = static_cast<unsigned>(row_cnt) * static_cast<unsigned>(L);
  const unsigned grid = (Tc + 63u) >> 6;
  const cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  const bool drop = (keep_u8 != nullptr);
  cudaError_t e = cudaSuccess;
  if (recomp_qg) {
    if (drop) {
      e = RuntimeCache::set_smem((const void*)v6_b3_chunk_mxfp8_kernel<true, true, false>, kB3Smem, s);
      if (e == cudaSuccess) v6_b3_chunk_mxfp8_kernel<true, true, false><<<grid, 256, kB3Smem, s>>>(b3p);
    } else {
      e = RuntimeCache::set_smem((const void*)v6_b3_chunk_mxfp8_kernel<true, false, false>, kB3Smem, s);
      if (e == cudaSuccess) v6_b3_chunk_mxfp8_kernel<true, false, false><<<grid, 256, kB3Smem, s>>>(b3p);
    }
  } else {
    if (drop) {
      e = RuntimeCache::set_smem((const void*)v6_b3_chunk_mxfp8_kernel<false, true, false>, kB3Smem, s);
      if (e == cudaSuccess) v6_b3_chunk_mxfp8_kernel<false, true, false><<<grid, 256, kB3Smem, s>>>(b3p);
    } else {
      e = RuntimeCache::set_smem((const void*)v6_b3_chunk_mxfp8_kernel<false, false, false>, kB3Smem, s);
      if (e == cudaSuccess) v6_b3_chunk_mxfp8_kernel<false, false, false><<<grid, 256, kB3Smem, s>>>(b3p);
    }
  }
  return map_cuda_err(e == cudaSuccess ? cudaGetLastError() : e);
}

}  // extern "C"
