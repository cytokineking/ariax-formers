// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Wave 4-1B Blackwell sm_120a 42 KiB On-Chip TriangleAttention translation unit.
//
// Exports:
//   - tc2_sm120a_triattn_onchip_warmup(void* stream)
//   - tc2_sm120a_triattn_onchip_fwd_scratch_bytes(int L, int save_mode)
//   - tc2_sm120a_triattn_onchip_bwd_scratch_bytes(int L, int tape_mode, int db_atomic)
//   - tc2_sm120a_triattn_onchip_fwd_cabi(...)      [exposes bias_in_opt, bias_out_opt, fwd_mode, tape_mode]
//   - tc2_sm120a_triattn_onchip_bwd_cabi(...)      [exposes tape_mode, dq_mode, dkv_mode]
//   - tc2_sm120a_triattn_onchip_fwd(const Tc2TriAttnFwdArgs* args)
//   - tc2_sm120a_triattn_onchip_bwd(const Tc2TriAttnBwdArgs* args)
//
// tape_mode:
//   0 = TAPE_KVO  (save compact K[H,L,L,32], V[H,L,L,32], O[H,L,L,32], bias, bias_t, lse, stats;
//                  NO Q/G tape — recomputes Q & G on-chip inside B3_fused!)
//   1 = TAPE_QKVG (save compact Q, K, V, G, O, bias, bias_t, lse, stats; zero recompute)
//
// fwd_mode:
//   0 = auto (R=2 fused42 for L<=256, compact BM=64 + f3_compact for L>256 — tuned on live GPU)
//   1 = fused42 R=1 (1,456 CTAs @ L=208, 42 KiB, 2 CTAs/SM, Z_in resident in SMEM)
//   2 = fused42 R=2 (728 CTAs @ L=208, 42 KiB, 2 CTAs/SM, 2x W_Q/W_G/W_O & bias reuse)
//   3 = compact QKVG proj + BM=64 fwd + 0-spill f3_compact (zero Q/G recompute)
//
// dq_mode:
//   0 = auto (matches tuned RTX 5090 / PRO 6000 winner)
//   1 = R=4, NW=4, NKV=2, 228r (W3A-2 ownership + compact [H,L,L,32] layout)
//   2 = R=4, NW=4, NKV=2, SPLIT_SDP+P_BF16+B2_SMEM+QDO_REG (low-reg <=128r 4 CTAs/SM!)
//   3 = R=4, NW=8, NKV=2, SPLIT_SDP+B2_SMEM+QDO_REG+DB_SMEM_RED (2 CTAs/SM, 2x fewer atomics)
//   4 = R=4, NW=4, NKV=2, 228r + skinny BM=16 fringe for rem64 in (0, 16]
//
// dkv_mode:
//   0 = auto
//   1 = BM=64, NST=2, ALIAS_KV=true, MINB=4 (W3A-2 config + compact [H,L,L,32])
//   2 = BM=64, NST=3, ALIAS_KV=true, MINB=4 (exact 99 KiB 3-stage ring!)
//   3 = BM=128, NST=2, MINB=2 (2x Q/dO reuse)
//
// Guarantees:
//   - ZERO cudaMalloc / ZERO ScratchPool.
//   - 100% stream-ordered & CUDA-Graph capture safe (CMDBUF=1) after warmup().
//   - Strictly NaN-safe across dead/padding rows & all-masked edge cases.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "../../abi/tc2_arch_ops.h"
#include "../../core/tc2_l2_pdl.cuh"
#include "triattn_sm120a_onchip.cuh"

namespace {

using tc2_ta_oc::B1CompactParams;
using tc2_ta_oc::B3FusedParams;
using tc2_ta_oc::FastDiv;
using tc2_ta_oc::F2F3FusedParams;
using tc2_ta_oc::F3CompactParams;
using tc2_ta_oc::FusedFwd42Params;
using tc2_ta_oc::KvbProjParams;
using tc2_ta_oc::bf;
using tc2_ta_oc::kB1CompactSmem;
using tc2_ta_oc::kB3FusedSmem;
using tc2_ta_oc::kB3PersistSmem;
using tc2_ta_oc::kB64SmemBytes;
using tc2_ta_oc::kD;
using tc2_ta_oc::kF23SmemBytes;
using tc2_ta_oc::kF3CompactSmem;
using tc2_ta_oc::kFused42SmemBytes;
using tc2_ta_oc::kH;
using tc2_ta_oc::kHD;
using tc2_ta_oc::kKvbFastSmem;
using tc2_ta_oc::kKvbSmemBytes;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
using tc2_ta_oc::kKvbFastTmaSmem;
using tc2_ta_oc::tc2_ta_oc_kvb_w32_tma_kernel;
using tc2_ta_oc_core::make_tma_2d_bf16_oc;
using tc2_ta_oc_core::tma_encoder_oc;
#endif
using tc2_ta_oc::kScl32;
using tc2_ta_oc::kSmScale32;
using tc2_ta_oc::tc2_ta_oc_b1_compact_kernel;
using tc2_ta_oc::tc2_ta_oc_b3_fused_kernel;
using tc2_ta_oc::tc2_ta_oc_b3_persist_kernel;
using tc2_ta_oc::tc2_ta_oc_bm64_f2f3_fringe16_kernel;
using tc2_ta_oc::tc2_ta_oc_bm64_f2f3_het_kernel;
using tc2_ta_oc::tc2_ta_oc_bm64_f2f3_kernel;
using tc2_ta_oc::tc2_ta_oc_f2f3_fused_kernel;
using tc2_ta_oc::tc2_ta_oc_f3_compact_kernel;
using tc2_ta_oc::tc2_ta_oc_fwd_bm64_compact_kernel;
using tc2_ta_oc::tc2_ta_oc_fwd_bm64_het_kernel;
using tc2_ta_oc::tc2_ta_oc_fwd_fused42_kernel;
using tc2_ta_oc::tc2_ta_oc_kvb_fast_kernel;
using tc2_ta_oc::tc2_ta_oc_kvb_proj_kernel;

using tc2_ta_oc_core::DkvCoreParams;
using tc2_ta_oc_core::DkvOptCfg;
using tc2_ta_oc_core::DqCoreParams;
using tc2_ta_oc_core::DqOptCfg;
using tc2_ta_oc_core::Lay;
using tc2_ta_oc_core::RuntimeCache;
using tc2_ta_oc_core::Sm120TriAttnWeightPtrs;
using tc2_ta_oc_core::tc2_ta_oc_core_bias_transpose_kernel;
using tc2_ta_oc_core::tc2_ta_oc_core_db_reduce_kernel;
using tc2_ta_oc_core::tc2_ta_oc_core_dkv_het_kernel;
using tc2_ta_oc_core::tc2_ta_oc_core_dkv_kernel;
using tc2_ta_oc_core::tc2_ta_oc_core_dq_het_kernel;
using tc2_ta_oc_core::tc2_ta_oc_core_dq_fringe16_kernel;
using tc2_ta_oc_core::tc2_ta_oc_core_pad_bias_kernel;
using tc2_ta_oc_core::tc2_ta_oc_core_pad_bwd_aux_kernel;
using tc2_ta_oc_core::tc2_ta_oc_core_dq_kernel;
using tc2_ta_oc_core::unpack_sm120_ta_weights;

static constexpr int kRowsDq = 4;
static constexpr int kDqFringe16Smem = 2 * 4 * 4096 + 2 * 1024 + 4 * 16 * 32 * 4;  // 43,008 B
static constexpr int kBm64CompactSmem = 3 * 4096 + 3 * 4096;                       // 24,576 B
static constexpr int kBm64HetSmem     = 24576;                                     // exact 4 CTAs/SM!
static constexpr int kDqHetSmem       = 49152;                                     // exact 2 CTAs/SM!
static constexpr int kDkvHetSmem      = 18432;                                     // <= 24,576 B (4 CTAs/SM!)
static constexpr int kB64Fringe16Smem = 46080;                                     // <= 50,176 B (2 CTAs/SM!)

static inline uint64_t align256_u64(uint64_t x) noexcept {
  return (x + 255ULL) & ~255ULL;
}

static inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0 && b > UINT64_MAX / a) return false;
  *out = a * b;
  return true;
}

struct BumpAlloc {
  uint8_t* base = nullptr;
  uint64_t cap = 0;
  uint64_t off = 0;

  template <typename T>
  T* take(uint64_t count, bool* ok) noexcept {
    if (count == 0) return nullptr;
    if (base == nullptr) { *ok = false; return nullptr; }
    uint64_t bytes = 0;
    if (!checked_mul_u64(count, sizeof(T), &bytes)) { *ok = false; return nullptr; }
    const uint64_t aligned = align256_u64(bytes);
    if (aligned < bytes || off > cap || aligned > cap - off) { *ok = false; return nullptr; }
    T* ptr = reinterpret_cast<T*>(base + off);
    off += aligned;
    return ptr;
  }
};

static inline int onchip_ta_tape_mode_env() noexcept {
  // Default 1 (TAPE_QKVG for L<=256 with pre-allocated 4x-pair ta_qkvg; opt out via =0).
  const char* v = std::getenv("TC2_TRUNK_SM120_TA_TAPE_MODE");
  if (!v || v[1] != '\0') return 1;
  if (v[0] == '0') return 0;
  if (v[0] == '1') return 1;
  if (v[0] == '2') return 2;
  return 1;
}

static inline bool onchip_ta_inline_bt_env() noexcept {
  // Default ON (verified -0.48/-0.24/-7.32 ms on sm_120a, dL=0.00000, CMDBUF drift=0.000 MiB).
  const char* v = std::getenv("TC2_TRUNK_SM120_TA_INLINE_BT");
  return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

// W11-4 env switches for kill-gate ablations (all host-read, graph-capture safe):
static inline bool oc_is_sm120_plus_rt(int dev) noexcept {
  int maj = 0;
  return cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 12;
}

static inline bool onchip_ta_concur_bwd_enabled(int dev) noexcept {
  static const int mode = []() -> int {
    const char* v = std::getenv("TC2_TRUNK_SM120_TA_CONCUR_BWD");
    if (!v || v[0] == '\0' || v[1] != '\0') return -1;  // auto: sm_120+
    if (v[0] == '0') return 0;
    if (v[0] == '1') return 1;
    return -1;
  }();
  if (mode == 0) return false;
  if (mode == 1) return true;
  return oc_is_sm120_plus_rt(dev);
}

static inline bool onchip_ta_dq_fringe_smem_red_env() noexcept {
  // Default ON (verified -1.97 us bt1 / -3.08 us bt0 @ L=208 under CONCUR_BWD=1, -6.77 us @ CB=0).
  static const bool en = []() -> bool {
    const char* v = std::getenv("TC2_TRUNK_SM120_TA_DQ_FRINGE_DB_RED");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return en;
}

// 0 = fm=3 (fwd_bm64 + f3_compact), 1 = fm=7 (rem64 in 1..16) & fm=5 (rem64==0), 2 = fm=7 only.
static inline int onchip_ta_rec0_f2f3_mode_env() noexcept {
  static const int mode = []() -> int {
    const char* v = std::getenv("TC2_TRUNK_SM120_TA_REC0_F2F3");
    if (!v || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    return 0;
  }();
  return mode;
}

// Per-device persistent sibling-stream fork/join slot for concurrent dQ + dKV backward.
// Never destroyed during process lifetime (matches triattn_sm90a_w8_tu.cu).
struct DqDkvSyncSlot {
  std::mutex mu;
  std::atomic<bool> poisoned{false};
  cudaStream_t side_stream = nullptr;
  cudaEvent_t ev_fork = nullptr;
  cudaEvent_t ev_join = nullptr;
};

static inline DqDkvSyncSlot* get_dq_dkv_slot(int dev, cudaStream_t cur_stream, bool allow_create) noexcept {
  static constexpr int kMaxDevs = 64;
  static std::mutex g_mu;
  static std::atomic<DqDkvSyncSlot*> g_slots[kMaxDevs]{};
  if (dev < 0 || dev >= kMaxDevs) return nullptr;
  DqDkvSyncSlot* existing = g_slots[dev].load(std::memory_order_acquire);
  if (existing != nullptr) return existing;
  if (!allow_create) return nullptr;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cur_stream != nullptr &&
      (cudaStreamIsCapturing(cur_stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lk(g_mu);
  existing = g_slots[dev].load(std::memory_order_relaxed);
  if (existing != nullptr) return existing;
  auto* fresh = new DqDkvSyncSlot();
  if (cudaStreamCreateWithFlags(&fresh->side_stream, cudaStreamNonBlocking) != cudaSuccess) {
    delete fresh;
    return nullptr;
  }
  if (cudaEventCreateWithFlags(&fresh->ev_fork, cudaEventDisableTiming) != cudaSuccess) {
    cudaStreamDestroy(fresh->side_stream);
    delete fresh;
    return nullptr;
  }
  if (cudaEventCreateWithFlags(&fresh->ev_join, cudaEventDisableTiming) != cudaSuccess) {
    cudaEventDestroy(fresh->ev_fork);
    cudaStreamDestroy(fresh->side_stream);
    delete fresh;
    return nullptr;
  }
  g_slots[dev].store(fresh, std::memory_order_release);
  return fresh;
}

// Immutable per-call TriAttn flags carried in Tc2TriAttn{Fwd,Bwd}Args::reserved:
// bit 0: explicit flag set; bits 1..2: tape_mode (0..2); bit 3: inline_bt (0..1).
static inline void resolve_onchip_ta_flags(uint8_t rsv, int* out_tm, bool* out_bt) noexcept {
  if ((rsv & 0x01u) != 0u) {
    *out_tm = static_cast<int>((rsv >> 1) & 0x03u);
    *out_bt = ((rsv & 0x08u) != 0u);
  } else {
    *out_tm = onchip_ta_tape_mode_env();
    *out_bt = onchip_ta_inline_bt_env();
  }
}

static inline bool is_aligned_ptr(const void* p, uintptr_t align) noexcept {
  return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

static inline bool slice_valid(const void* base, uint64_t total_bytes, const Tc2TapeSlice& s,
                               uint64_t min_bytes, bool required) noexcept {
  if (s.bytes == 0) return !required;
  if (base == nullptr) return false;
  if ((s.offset & 15ULL) != 0ULL) return false;
  if (s.bytes < min_bytes) return false;
  if (s.offset > total_bytes || s.bytes > total_bytes - s.offset) return false;
  return true;
}

static inline bool ranges_overlap(
    const void* a, uint64_t a_bytes, const void* b, uint64_t b_bytes) noexcept {
  if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return true;
  return pa < pb + b_bytes && pb < pa + a_bytes;
}

static inline bool tape_slices_disjoint(
    const void* base, const Tc2TapeSlice* slices, int count) noexcept {
  if (base == nullptr) return true;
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

static inline int resolve_fwd_mode(int L, int fwd_mode) noexcept {
  if (fwd_mode == 0) {
    if (L <= 256) return 3;  // F2_bm64 (+ 1-pass fold16 when 0 < rem64 <= 16!) + F3_compact beats fm=4/5 on 5090!
    if (L <= 512) return 5;
    return 3;
  }
  // fused42 (fm=1/2) issues 16B cp.async on unpadded bias row stride L;
  // redirect non-8-aligned L to fm=3 before scratch sizing and dispatch.
  if ((fwd_mode == 1 || fwd_mode == 2) && (L & 7) != 0) {
    return 3;
  }
  if (fwd_mode == 7) {
    const int rem64 = L & 63;
    return (rem64 > 0 && rem64 <= 16) ? 7 : 5;
  }
  return fwd_mode;
}

static inline uint64_t calc_fwd_scratch_bytes(int L, int fwd_mode, bool has_bias_in) noexcept {
  if (L < 64) return 0;
  const int eff_mode = resolve_fwd_mode(L, fwd_mode);
  if (eff_mode < 1 || eff_mode > 7) return 0;
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  uint64_t need = 0;
  const bool is_mode3 = (eff_mode == 3);
  const bool is_mode456 = (eff_mode >= 4 && eff_mode <= 7);
  // Compact K and V (each [H, L, L, 32] = T * 128 BF16)
  need += 2ULL * align256_u64(T * 128ULL * sizeof(bf));
  if (is_mode3) {
    // Also temp Q, G, O for unfused compact path
    need += 3ULL * align256_u64(T * 128ULL * sizeof(bf));
  } else if (is_mode456) {
    // Temp Q, G only (O is fused on-chip; o_buf only passed by caller when save_for_bwd=1)
    need += 2ULL * align256_u64(T * 128ULL * sizeof(bf));
  }
  if (!has_bias_in) {
    need += align256_u64((uint64_t)kH * T * sizeof(bf));
  }
  const int L_pad = (L + 7) & ~7;
  if (L_pad != L) {
    need += align256_u64((uint64_t)kH * (uint64_t)L * (uint64_t)L_pad * sizeof(bf));  // bias_pad
  }
  return need;
}

static inline uint64_t calc_bwd_scratch_bytes(int L, int tape_mode, bool db_atomic) noexcept {
  if (L < 64) return 0;
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  const uint64_t groups = (uint64_t)((L + kRowsDq - 1) / kRowsDq);
  uint64_t need = 0;
  if (tape_mode == 0) need += align256_u64(T * 128ULL * sizeof(bf));   // recomputed Q
  need += align256_u64(T * 128ULL * sizeof(bf));                       // dov
  need += align256_u64(T * 128ULL * sizeof(bf));                       // dxg
  need += align256_u64(T * 128ULL * sizeof(bf));                       // dq
  need += align256_u64(T * 128ULL * sizeof(bf));                       // dk
  need += align256_u64(T * 128ULL * sizeof(bf));                       // dv
  const int L_pad = (L + 7) & ~7;
  const uint64_t Tp = (uint64_t)L * (uint64_t)L_pad;
  need += align256_u64((uint64_t)kH * Tp * sizeof(float));             // delta (padded when L_pad != L)
  need += align256_u64((uint64_t)kH * Tp * sizeof(bf));                // bias_t / bias_t_pad
  if (L_pad != L) {
    need += align256_u64((uint64_t)kH * Tp * sizeof(bf));              // bias_pad
    need += align256_u64((uint64_t)kH * Tp * sizeof(float));           // lse_pad
  }
  if (db_atomic) {
    need += align256_u64((uint64_t)kH * Tp * sizeof(float));           // db_f32 / db_f32_pad
  } else {
    need += align256_u64(groups * (uint64_t)kH * Tp * sizeof(bf));     // dbp (padded when L_pad != L)
    need += align256_u64((uint64_t)kH * T * sizeof(bf));               // db (compact)
  }
  return need;
}

// -----------------------------------------------------------------------------
// Compact dQ / dKV launchers (reusing W3A-2 cores with compact [H, L, L, 32] Lay!)
// -----------------------------------------------------------------------------
template <class G, bool ALIGNED_L = true>
static cudaError_t launch_dq_cfg(const DqCoreParams& dp, int nq, int ng, cudaStream_t stream, bool use_pdl) {
  auto e = RuntimeCache::set_smem((const void*)tc2_ta_oc_core_dq_kernel<G, ALIGNED_L>, G::SMEM, stream);
  if (e != cudaSuccess) return e;
  dim3 grid = (G::SWIZZLE == 1) ? dim3((unsigned)dp.H, (unsigned)nq, (unsigned)ng)
                                : dim3((unsigned)nq, (unsigned)ng, (unsigned)dp.H);
  return tc2::trunk::l2_pdl::launch_kernel_pdl(
      grid, dim3(G::NTHR), G::SMEM, stream, use_pdl,
      tc2_ta_oc_core_dq_kernel<G, ALIGNED_L>, dp);
}

template <bool DB_ATOMIC, bool Q_TAIL, bool K_TAIL, bool ALIGNED_L = true>
static cudaError_t launch_dq_r4_228r(const DqCoreParams& dp, int nq, int ng, cudaStream_t s, bool use_pdl) {
  constexpr int SWZ = DB_ATOMIC ? 1 : 0;
  using G = DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, DB_ATOMIC, DB_ATOMIC, false, Q_TAIL, K_TAIL, SWZ>;
  return launch_dq_cfg<G, ALIGNED_L>(dp, nq, ng, s, use_pdl);
}

template <bool Q_TAIL, bool K_TAIL>
static cudaError_t launch_dq_r4_lowreg(const DqCoreParams& dp, int nq, int ng, cudaStream_t s, bool use_pdl) {
  // QDO_REG=false, B2_SMEM=true, SPLIT_SDP=true, P_BF16=true, MINB=2 (0 B spills across all tail combos!).
  using G = DqOptCfg<64, 4, 4, 2, 2, false, true, true, true, true, true, false, Q_TAIL, K_TAIL, 1>;
  return launch_dq_cfg<G, true>(dp, nq, ng, s, use_pdl);
}

template <bool Q_TAIL, bool K_TAIL>
static cudaError_t launch_dq_r4_nw8_dbr(const DqCoreParams& dp, int nq, int ng, cudaStream_t s, bool use_pdl) {
  // MINB=1 allows 223r, 0 B spills (vs MINB=2 128r cap spilling 20-88 B).
  using G = DqOptCfg<64, 4, 8, 2, 1, true, true, true, false, true, true, true, Q_TAIL, K_TAIL, 1>;
  return launch_dq_cfg<G, true>(dp, nq, ng, s, use_pdl);
}

template <bool Q_TAIL, bool K_TAIL, bool ALIGNED_L = true>
static cudaError_t launch_dq_bm32_r4q(const DqCoreParams& dp, int L, int ng, cudaStream_t s, bool use_pdl) {
  using G = DqOptCfg<32, 4, 2, 2, 4, true, false, false, false, true, true, false, Q_TAIL, K_TAIL, 1>;
  return launch_dq_cfg<G, ALIGNED_L>(dp, (L + 31) / 32, ng, s, use_pdl);
}

static cudaError_t dispatch_oc_dq(const DqCoreParams& dp, bool db_atomic, int dq_mode, cudaStream_t s, bool use_pdl) {
  const int L = dp.L;
  const int Lb = (dp.L_b > 0) ? dp.L_b : L;
  const bool aligned = ((Lb & 7) == 0) && is_aligned_ptr(dp.lse, 16) &&
                       is_aligned_ptr(dp.bias, 16) && is_aligned_ptr(dp.delta, 16);
  const int rem64 = L % 64;
  const bool qt = rem64 != 0;
  const bool kt = (L % 32) != 0;
  const int nq = (L + 63) / 64;
  const int ng = (L + kRowsDq - 1) / kRowsDq;

  if (!db_atomic) {
    if (!aligned) return launch_dq_r4_228r<false, true, true, false>(dp, nq, ng, s, use_pdl);
    if (!qt && !kt) return launch_dq_r4_228r<false, false, false, true>(dp, nq, ng, s, use_pdl);
    if (!kt) return launch_dq_r4_228r<false, true, false, true>(dp, nq, ng, s, use_pdl);
    return launch_dq_r4_228r<false, true, true, true>(dp, nq, ng, s, use_pdl);
  }

  int eff = dq_mode;
  if (eff == 0) {
    eff = (rem64 > 0 && rem64 <= 16 && L <= 256) ? 6 : 1;
  }
  if ((eff == 4 || eff == 6) && !(rem64 > 0 && rem64 <= 16)) {
    eff = 1;
  }
  if (eff == 6 && rem64 > 0 && rem64 <= 16) {
    const int nfull = L / 64;
    dim3 grid((unsigned)dp.H, (unsigned)ng, (unsigned)(nfull + 1));
    const bool smem_red = onchip_ta_dq_fringe_smem_red_env();
    if (aligned) {
      auto fn = smem_red ? tc2_ta_oc_core_dq_het_kernel<true, true> : tc2_ta_oc_core_dq_het_kernel<true, false>;
      auto e = RuntimeCache::set_smem((const void*)fn, kDqHetSmem, s);
      if (e != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(grid, dim3(128), kDqHetSmem, s, use_pdl, fn, dp);
    } else {
      auto fn = smem_red ? tc2_ta_oc_core_dq_het_kernel<false, true> : tc2_ta_oc_core_dq_het_kernel<false, false>;
      auto e = RuntimeCache::set_smem((const void*)fn, kDqHetSmem, s);
      if (e != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(grid, dim3(128), kDqHetSmem, s, use_pdl, fn, dp);
    }
  }
  if (eff == 5) {
    if (!aligned) return launch_dq_bm32_r4q<true, true, false>(dp, L, ng, s, use_pdl);
    if ((L % 32) != 0) return launch_dq_bm32_r4q<true, true, true>(dp, L, ng, s, use_pdl);
    return qt ? launch_dq_r4_228r<true, true, false, true>(dp, nq, ng, s, use_pdl)
              : launch_dq_r4_228r<true, false, false, true>(dp, nq, ng, s, use_pdl);
  }
  if (eff == 1 || !aligned) {
    if (!aligned) return launch_dq_r4_228r<true, true, true, false>(dp, nq, ng, s, use_pdl);
    if (!qt && !kt) return launch_dq_r4_228r<true, false, false, true>(dp, nq, ng, s, use_pdl);
    if (!kt) return launch_dq_r4_228r<true, true, false, true>(dp, nq, ng, s, use_pdl);
    return launch_dq_r4_228r<true, true, true, true>(dp, nq, ng, s, use_pdl);
  }
  if (eff == 2) {
    if (!qt && !kt) return launch_dq_r4_lowreg<false, false>(dp, nq, ng, s, use_pdl);
    if (!kt) return launch_dq_r4_lowreg<true, false>(dp, nq, ng, s, use_pdl);
    return launch_dq_r4_lowreg<true, true>(dp, nq, ng, s, use_pdl);
  }
  if (eff == 3) {
    if (!qt && !kt) return launch_dq_r4_nw8_dbr<false, false>(dp, nq, ng, s, use_pdl);
    if (!kt) return launch_dq_r4_nw8_dbr<true, false>(dp, nq, ng, s, use_pdl);
    return launch_dq_r4_nw8_dbr<true, true>(dp, nq, ng, s, use_pdl);
  }
  if (eff == 4 && rem64 > 0 && rem64 <= 16) {
    const int nfull = L / 64;
    const bool r_tail = (L & 3) != 0;
    auto e = r_tail
        ? (kt ? launch_dq_r4_228r<true, true, true, true>(dp, nfull, ng, s, use_pdl)
              : launch_dq_r4_228r<true, true, false, true>(dp, nfull, ng, s, use_pdl))
        : (kt ? launch_dq_r4_228r<true, false, true, true>(dp, nfull, ng, s, use_pdl)
              : launch_dq_r4_228r<true, false, false, true>(dp, nfull, ng, s, use_pdl));
    if (e != cudaSuccess) return e;
    DqCoreParams df = dp;
    df.qt_off = nfull * 64;
    if (kt) {
      e = RuntimeCache::set_smem((const void*)tc2_ta_oc_core_dq_fringe16_kernel<true, true, true, 2, true>, kDqFringe16Smem, s);
      if (e != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(1u, (unsigned)ng, (unsigned)dp.H), dim3(128), kDqFringe16Smem, s, use_pdl,
          tc2_ta_oc_core_dq_fringe16_kernel<true, true, true, 2, true>, df);
    } else {
      e = RuntimeCache::set_smem((const void*)tc2_ta_oc_core_dq_fringe16_kernel<false, true, true, 2, true>, kDqFringe16Smem, s);
      if (e != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(
          dim3(1u, (unsigned)ng, (unsigned)dp.H), dim3(128), kDqFringe16Smem, s, use_pdl,
          tc2_ta_oc_core_dq_fringe16_kernel<false, true, true, 2, true>, df);
    }
  }
  return cudaErrorInvalidValue;
}

template <class G, bool ALIGNED_L = true>
static cudaError_t launch_dkv_cfg(const DkvCoreParams& kp, int nk, cudaStream_t s, bool use_pdl) {
  auto e = RuntimeCache::set_smem((const void*)tc2_ta_oc_core_dkv_kernel<G, ALIGNED_L>, G::SMEM, s);
  if (e != cudaSuccess) return e;
  return tc2::trunk::l2_pdl::launch_kernel_pdl(
      dim3((unsigned)kp.H, (unsigned)nk, (unsigned)kp.L), dim3(G::NTHR), G::SMEM, s,
      use_pdl, tc2_ta_oc_core_dkv_kernel<G, ALIGNED_L>, kp);
}

static cudaError_t dispatch_oc_dkv(const DkvCoreParams& kp, int dkv_mode, cudaStream_t s, bool use_pdl) {
  const int L = kp.L;
  const int Lb = (kp.L_b > 0) ? kp.L_b : L;
  const bool aligned = ((Lb & 7) == 0) && is_aligned_ptr(kp.lse, 16) &&
                       is_aligned_ptr(kp.bias_t, 16) && is_aligned_ptr(kp.delta, 16);
  const bool qt = (L % 64) != 0;
  const bool kt = (L % 32) != 0;
  const int nk32 = (L + 31) / 32;
  const int nk64 = (L + 63) / 64;
  const int nk128 = (L + 127) / 128;
  const int rem64 = L % 64;
  int eff = dkv_mode;
  if (eff == 0) {
    eff = (rem64 > 0 && rem64 <= 16 && L <= 256) ? 7 : 1;
  }
  if (eff == 7 && !(rem64 > 0 && rem64 <= 16)) {
    eff = 1;
  }
  if (eff == 7 && rem64 > 0 && rem64 <= 16) {
    const int nfull = L / 64;
    dim3 grid((unsigned)kp.H, (unsigned)kp.L, (unsigned)(nfull + 1));
    if (aligned) {
      auto e = RuntimeCache::set_smem((const void*)tc2_ta_oc_core_dkv_het_kernel<true>, kDkvHetSmem, s);
      if (e != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(
          grid, dim3(128), kDkvHetSmem, s, use_pdl,
          tc2_ta_oc_core_dkv_het_kernel<true>, kp);
    } else {
      auto e = RuntimeCache::set_smem((const void*)tc2_ta_oc_core_dkv_het_kernel<false>, kDkvHetSmem, s);
      if (e != cudaSuccess) return e;
      return tc2::trunk::l2_pdl::launch_kernel_pdl(
          grid, dim3(128), kDkvHetSmem, s, use_pdl,
          tc2_ta_oc_core_dkv_het_kernel<false>, kp);
    }
  }
  if (!aligned) {
    if (eff == 5) return launch_dkv_cfg<DkvOptCfg<32, 2, 7, true, false, true, true, true, 1>, false>(kp, nk32, s, use_pdl);
    if (eff == 4) return launch_dkv_cfg<DkvOptCfg<64, 2, 4, true, false, true, true, true, 1>, false>(kp, nk64, s, use_pdl);
    return launch_dkv_cfg<DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>, false>(kp, nk64, s, use_pdl);
  }

  if (eff == 1) {
    if (!qt && !kt) return launch_dkv_cfg<DkvOptCfg<64, 2, 4, true, false, false, false, false, 1>>(kp, nk64, s, use_pdl);
    if (!kt) return launch_dkv_cfg<DkvOptCfg<64, 2, 4, true, false, false, true, false, 1>>(kp, nk64, s, use_pdl);
    return launch_dkv_cfg<DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>>(kp, nk64, s, use_pdl);
  }
  if (eff == 2) {
    if (!qt && !kt) return launch_dkv_cfg<DkvOptCfg<64, 3, 4, true, false, false, false, false, 1>>(kp, nk64, s, use_pdl);
    if (!kt) return launch_dkv_cfg<DkvOptCfg<64, 3, 4, true, false, false, true, false, 1>>(kp, nk64, s, use_pdl);
    return launch_dkv_cfg<DkvOptCfg<64, 3, 4, true, false, false, true, true, 1>>(kp, nk64, s, use_pdl);
  }
  if (eff == 3) {
    const bool qt128 = (L % 128) != 0;
    if (!qt128 && !kt) return launch_dkv_cfg<DkvOptCfg<128, 2, 2, false, false, false, false, false, 1>>(kp, nk128, s, use_pdl);
    if (!kt) return launch_dkv_cfg<DkvOptCfg<128, 2, 2, false, false, false, true, false, 1>>(kp, nk128, s, use_pdl);
    return launch_dkv_cfg<DkvOptCfg<128, 2, 2, false, false, false, true, true, 1>>(kp, nk128, s, use_pdl);
  }
  if (eff == 4) {
    if (!qt && !kt) return launch_dkv_cfg<DkvOptCfg<64, 2, 4, true, false, true, false, false, 1>>(kp, nk64, s, use_pdl);
    if (!kt) return launch_dkv_cfg<DkvOptCfg<64, 2, 4, true, false, true, true, false, 1>>(kp, nk64, s, use_pdl);
    return launch_dkv_cfg<DkvOptCfg<64, 2, 4, true, false, true, true, true, 1>>(kp, nk64, s, use_pdl);
  }
  if (eff == 5) {
    if (!kt) return launch_dkv_cfg<DkvOptCfg<32, 2, 7, true, false, true, false, false, 1>>(kp, nk32, s, use_pdl);
    return launch_dkv_cfg<DkvOptCfg<32, 2, 7, true, false, true, true, true, 1>>(kp, nk32, s, use_pdl);
  }
  if (eff == 6) {
    if (!kt) return launch_dkv_cfg<DkvOptCfg<32, 2, 6, true, false, true, false, false, 1>>(kp, nk32, s, use_pdl);
    return launch_dkv_cfg<DkvOptCfg<32, 2, 6, true, false, true, true, true, 1>>(kp, nk32, s, use_pdl);
  }
  return cudaErrorInvalidValue;
}

static cudaError_t launch_kvb_proj(
    const KvbProjParams& kp, bool emit_qg, bool emit_b, bool emit_bt, cudaStream_t s) {
  const unsigned grid = (unsigned)((kp.T + 127u) / 128u);
  auto run = [&](auto fn) -> cudaError_t {
    auto e = RuntimeCache::set_smem((const void*)fn, kKvbSmemBytes, s);
    if (e != cudaSuccess) return e;
    fn<<<grid, 256, kKvbSmemBytes, s>>>(kp);
    return cudaGetLastError();
  };
  if (!emit_qg) {
    if (!emit_b && !emit_bt) return run(tc2_ta_oc_kvb_proj_kernel<false, false, false>);
    if (emit_b && !emit_bt)  return run(tc2_ta_oc_kvb_proj_kernel<false, true, false>);
    if (emit_b && emit_bt)   return run(tc2_ta_oc_kvb_proj_kernel<false, true, true>);
    return run(tc2_ta_oc_kvb_proj_kernel<false, false, true>);
  }
  if (emit_b && emit_bt)  return run(tc2_ta_oc_kvb_proj_kernel<true, true, true>);
  if (emit_b && !emit_bt) return run(tc2_ta_oc_kvb_proj_kernel<true, true, false>);
  return run(tc2_ta_oc_kvb_proj_kernel<true, false, false>);
}

template <int R, bool DROP, bool Q_TAIL, bool K_TAIL>
static cudaError_t launch_fused42_t(const FusedFwd42Params& fp, cudaStream_t s) {
  const dim3 grid((unsigned)((fp.L + 31) / 32), (unsigned)((fp.L + R - 1) / R), 1u);
  tc2_ta_oc_fwd_fused42_kernel<R, DROP, Q_TAIL, K_TAIL><<<grid, 256, kFused42SmemBytes, s>>>(fp);
  return cudaGetLastError();
}

template <int R>
static cudaError_t dispatch_fused42(const FusedFwd42Params& fp, bool drop, cudaStream_t s) {
  const bool qt = (R == 1) ? ((fp.L % 32) != 0) : ((fp.L % 32) != 0 || (fp.L % 2) != 0);
  const bool kt = (fp.L % 16) != 0;
  if (!drop) {
    if (!qt && !kt) return launch_fused42_t<R, false, false, false>(fp, s);
    if (!kt) return launch_fused42_t<R, false, true, false>(fp, s);
    return launch_fused42_t<R, false, true, true>(fp, s);
  }
  if (!qt && !kt) return launch_fused42_t<R, true, false, false>(fp, s);
  if (!kt) return launch_fused42_t<R, true, true, false>(fp, s);
  return launch_fused42_t<R, true, true, true>(fp, s);
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
extern "C" __attribute__((weak)) int tc2_sm120a_bw_tma_enabled() noexcept;

static inline bool oc_bw_tma_enabled() noexcept {
  if (&tc2_sm120a_bw_tma_enabled != nullptr) return tc2_sm120a_bw_tma_enabled() != 0;
  const char* v = std::getenv("BC2_CUDA_BW_TMA");
  return (!v || !v[0]) ? true : (v[0] != '0');
}

static inline bool oc_is_sm120_plus(int dev) noexcept {
  int maj = 0;
  return cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 12;
}
#endif

static cudaError_t launch_kvb_fast(
    const KvbProjParams& kp, bool emit_b, bool emit_bt, cudaStream_t s) {
  const unsigned grid = (unsigned)((kp.T + 127u) / 128u);
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_onchip_cached();
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  int dev = 0;
  if (oc_bw_tma_enabled() && cudaGetDevice(&dev) == cudaSuccess && oc_is_sm120_plus(dev)) {
    CUtensorMap mw{};
    if (make_tma_2d_bf16_oc(&mw, kp.wp_f1, 128ULL, 520ULL, 256ULL, 64u, 32u)) {
      const FastDiv fd_L((uint32_t)kp.L);
      auto run_tma = [&](auto fn) -> cudaError_t {
        auto e = RuntimeCache::set_smem((const void*)fn, kKvbFastTmaSmem, s);
        if (e != cudaSuccess) return e;
        return tc2::trunk::l2_pdl::launch_kernel_pdl(
            dim3(grid), dim3(256), kKvbFastTmaSmem, s, pdl, fn, kp, fd_L, mw);
      };
      if (emit_b && emit_bt)  return run_tma(tc2_ta_oc_kvb_w32_tma_kernel<true, true>);
      if (emit_b && !emit_bt) return run_tma(tc2_ta_oc_kvb_w32_tma_kernel<true, false>);
      if (!emit_b && emit_bt) return run_tma(tc2_ta_oc_kvb_w32_tma_kernel<false, true>);
      return run_tma(tc2_ta_oc_kvb_w32_tma_kernel<false, false>);
    }
  }
#endif
  auto run = [&](auto fn) -> cudaError_t {
    auto e = RuntimeCache::set_smem((const void*)fn, kKvbFastSmem, s);
    if (e != cudaSuccess) return e;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid), dim3(256), kKvbFastSmem, s, pdl, fn, kp);
  };
  if (emit_b && emit_bt)  return run(tc2_ta_oc_kvb_fast_kernel<true, true>);
  if (emit_b && !emit_bt) return run(tc2_ta_oc_kvb_fast_kernel<true, false>);
  if (!emit_b && emit_bt) return run(tc2_ta_oc_kvb_fast_kernel<false, true>);
  return run(tc2_ta_oc_kvb_fast_kernel<false, false>);
}

template <bool DROP, bool TAIL, bool EMIT_BO, bool ALIGNED_L = true>
static cudaError_t launch_f2f3_t(const F2F3FusedParams& fp, cudaStream_t s) {
  auto e = RuntimeCache::set_smem(
      (const void*)tc2_ta_oc_f2f3_fused_kernel<DROP, TAIL, TAIL, EMIT_BO, ALIGNED_L>, kF23SmemBytes, s);
  if (e != cudaSuccess) return e;
  const dim3 grid((unsigned)((fp.L + 31) / 32), (unsigned)((fp.L + 1) / 2), 1u);
  tc2_ta_oc_f2f3_fused_kernel<DROP, TAIL, TAIL, EMIT_BO, ALIGNED_L><<<grid, 256, kF23SmemBytes, s>>>(fp);
  return cudaGetLastError();
}

static cudaError_t dispatch_f2f3(const F2F3FusedParams& fp, bool drop, bool emit_bo, cudaStream_t s) {
  const int Lb = (fp.L_b > 0) ? fp.L_b : fp.L;
  const bool aligned = (Lb & 7) == 0;
  const bool tail = (fp.L % 32) != 0;
  if (!aligned) {
    if (!drop && !emit_bo) return launch_f2f3_t<false, true, false, false>(fp, s);
    if (!drop && emit_bo)  return launch_f2f3_t<false, true, true, false>(fp, s);
    if (drop && !emit_bo)  return launch_f2f3_t<true, true, false, false>(fp, s);
    return launch_f2f3_t<true, true, true, false>(fp, s);
  }
  if (!drop) {
    if (!emit_bo) return tail ? launch_f2f3_t<false, true, false, true>(fp, s) : launch_f2f3_t<false, false, false, true>(fp, s);
    return tail ? launch_f2f3_t<false, true, true, true>(fp, s) : launch_f2f3_t<false, false, true, true>(fp, s);
  }
  if (!emit_bo) return tail ? launch_f2f3_t<true, true, false, true>(fp, s) : launch_f2f3_t<true, false, false, true>(fp, s);
  return tail ? launch_f2f3_t<true, true, true, true>(fp, s) : launch_f2f3_t<true, false, true, true>(fp, s);
}

template <bool DROP, bool QT, bool KT, bool EMIT_BO, bool ALIGNED_L = true>
static cudaError_t launch_bm64_f2f3_t(const F2F3FusedParams& fp, cudaStream_t s) {
  auto e = RuntimeCache::set_smem(
      (const void*)tc2_ta_oc_bm64_f2f3_kernel<DROP, QT, KT, EMIT_BO, ALIGNED_L>, kB64SmemBytes, s);
  if (e != cudaSuccess) return e;
  const dim3 grid((unsigned)((fp.L + 63) / 64), (unsigned)fp.L, 1u);
  return tc2::trunk::l2_pdl::launch_kernel_pdl(
      grid, dim3(256), kB64SmemBytes, s, tc2::trunk::l2_pdl::pdl_enabled_onchip_cached(),
      tc2_ta_oc_bm64_f2f3_kernel<DROP, QT, KT, EMIT_BO, ALIGNED_L>, fp);
}

static cudaError_t dispatch_bm64_f2f3(const F2F3FusedParams& fp, bool drop, bool emit_bo, cudaStream_t s) {
  const int Lb = (fp.L_b > 0) ? fp.L_b : fp.L;
  const bool aligned = (Lb & 7) == 0;
  const bool qt = (fp.L % 64) != 0;
  const bool kt = (fp.L % 32) != 0;
  if (!aligned) {
    if (!drop && !emit_bo) return launch_bm64_f2f3_t<false, true, true, false, false>(fp, s);
    if (!drop && emit_bo)  return launch_bm64_f2f3_t<false, true, true, true, false>(fp, s);
    if (drop && !emit_bo)  return launch_bm64_f2f3_t<true, true, true, false, false>(fp, s);
    return launch_bm64_f2f3_t<true, true, true, true, false>(fp, s);
  }
  if (!drop && !emit_bo) {
    if (!qt && !kt) return launch_bm64_f2f3_t<false, false, false, false, true>(fp, s);
    if (!kt) return launch_bm64_f2f3_t<false, true, false, false, true>(fp, s);
    return launch_bm64_f2f3_t<false, true, true, false, true>(fp, s);
  }
  if (!drop && emit_bo) {
    if (!qt && !kt) return launch_bm64_f2f3_t<false, false, false, true, true>(fp, s);
    if (!kt) return launch_bm64_f2f3_t<false, true, false, true, true>(fp, s);
    return launch_bm64_f2f3_t<false, true, true, true, true>(fp, s);
  }
  if (drop && !emit_bo) {
    if (!qt && !kt) return launch_bm64_f2f3_t<true, false, false, false, true>(fp, s);
    if (!kt) return launch_bm64_f2f3_t<true, true, false, false, true>(fp, s);
    return launch_bm64_f2f3_t<true, true, true, false, true>(fp, s);
  }
  if (!qt && !kt) return launch_bm64_f2f3_t<true, false, false, true, true>(fp, s);
  if (!kt) return launch_bm64_f2f3_t<true, true, false, true, true>(fp, s);
  return launch_bm64_f2f3_t<true, true, true, true, true>(fp, s);
}

template <bool DROP, bool EMIT_BO, bool ALIGNED_L>
static cudaError_t launch_bm64_f2f3_fold16_t(const F2F3FusedParams& fp, cudaStream_t s) {
  const bool kt = (fp.L % 32) != 0;
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_onchip_cached();
  const dim3 grid_main((unsigned)(fp.L / 64), (unsigned)fp.L, 1u);
  cudaError_t e = cudaSuccess;
  if (ALIGNED_L) {
    if (!kt) {
      e = RuntimeCache::set_smem((const void*)tc2_ta_oc_bm64_f2f3_kernel<DROP, false, false, EMIT_BO, true>, kB64SmemBytes, s);
      if (e != cudaSuccess) return e;
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(grid_main, dim3(256), kB64SmemBytes, s, pdl,
          tc2_ta_oc_bm64_f2f3_kernel<DROP, false, false, EMIT_BO, true>, fp);
    } else {
      e = RuntimeCache::set_smem((const void*)tc2_ta_oc_bm64_f2f3_kernel<DROP, false, true, EMIT_BO, true>, kB64SmemBytes, s);
      if (e != cudaSuccess) return e;
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(grid_main, dim3(256), kB64SmemBytes, s, pdl,
          tc2_ta_oc_bm64_f2f3_kernel<DROP, false, true, EMIT_BO, true>, fp);
    }
  } else {
    e = RuntimeCache::set_smem((const void*)tc2_ta_oc_bm64_f2f3_kernel<DROP, true, true, EMIT_BO, false>, kB64SmemBytes, s);
    if (e != cudaSuccess) return e;
    e = tc2::trunk::l2_pdl::launch_kernel_pdl(grid_main, dim3(256), kB64SmemBytes, s, pdl,
        tc2_ta_oc_bm64_f2f3_kernel<DROP, true, true, EMIT_BO, false>, fp);
  }
  if (e != cudaSuccess) return e;
  e = RuntimeCache::set_smem(
      (const void*)tc2_ta_oc_bm64_f2f3_fringe16_kernel<DROP, EMIT_BO, ALIGNED_L>, kB64Fringe16Smem, s);
  if (e != cudaSuccess) return e;
  const dim3 grid_f(1u, (unsigned)fp.L, 1u);
  return tc2::trunk::l2_pdl::launch_kernel_pdl(
      grid_f, dim3(256), kB64Fringe16Smem, s, pdl,
      tc2_ta_oc_bm64_f2f3_fringe16_kernel<DROP, EMIT_BO, ALIGNED_L>, fp);
}

static cudaError_t dispatch_bm64_f2f3_fold16(const F2F3FusedParams& fp, bool drop, bool emit_bo, cudaStream_t s) {
  const int rem64 = fp.L & 63;
  if (!(rem64 > 0 && rem64 <= 16 && fp.L >= 64)) {
    return dispatch_bm64_f2f3(fp, drop, emit_bo, s);
  }
  const int Lb = (fp.L_b > 0) ? fp.L_b : fp.L;
  const bool aligned = (Lb & 7) == 0;
  if (aligned) {
    if (!drop && !emit_bo) return launch_bm64_f2f3_fold16_t<false, false, true>(fp, s);
    if (!drop && emit_bo)  return launch_bm64_f2f3_fold16_t<false, true, true>(fp, s);
    if (drop && !emit_bo)  return launch_bm64_f2f3_fold16_t<true, false, true>(fp, s);
    return launch_bm64_f2f3_fold16_t<true, true, true>(fp, s);
  }
  if (!drop && !emit_bo) return launch_bm64_f2f3_fold16_t<false, false, false>(fp, s);
  if (!drop && emit_bo)  return launch_bm64_f2f3_fold16_t<false, true, false>(fp, s);
  if (drop && !emit_bo)  return launch_bm64_f2f3_fold16_t<true, false, false>(fp, s);
  return launch_bm64_f2f3_fold16_t<true, true, false>(fp, s);
}

static cudaError_t dispatch_bm64_f2f3_het(const F2F3FusedParams& fp, bool drop, cudaStream_t s) {
  const int rem64 = fp.L & 63;
  if (!(rem64 > 0 && rem64 <= 16 && fp.L >= 64)) {
    return dispatch_bm64_f2f3(fp, drop, false, s);
  }
  if (fp.bias_out_opt != nullptr || fp.o_save != nullptr || fp.lse_save != nullptr) {
    return dispatch_bm64_f2f3_fold16(fp, drop, fp.bias_out_opt != nullptr, s);
  }
  const int Lb = (fp.L_b > 0) ? fp.L_b : fp.L;
  const bool aligned = (Lb & 7) == 0;
  const dim3 grid((unsigned)(fp.L / 64 + 1), (unsigned)fp.L, 1u);
  const bool pdl = tc2::trunk::l2_pdl::pdl_enabled_onchip_cached();
  auto run = [&](auto fn) -> cudaError_t {
    auto e = RuntimeCache::set_smem((const void*)fn, kB64SmemBytes, s);
    if (e != cudaSuccess) return e;
    return tc2::trunk::l2_pdl::launch_kernel_pdl(grid, dim3(256), kB64SmemBytes, s, pdl, fn, fp);
  };
  if (aligned) {
    return drop ? run(tc2_ta_oc_bm64_f2f3_het_kernel<true, true>)
                : run(tc2_ta_oc_bm64_f2f3_het_kernel<false, true>);
  }
  return drop ? run(tc2_ta_oc_bm64_f2f3_het_kernel<true, false>)
              : run(tc2_ta_oc_bm64_f2f3_het_kernel<false, false>);
}

static cudaError_t launch_full_fwd(
    const bf* x, const uint8_t* seq_mask,
    const bf* wp_f1, const float* bvec_f1, const bf* wo, const bf* bo_bf16,
    const bf* bias_in_opt,
    bf* out, float* stats,
    bf* q_buf, bf* k_buf, bf* v_buf, bf* g_buf, bf* bias_buf, bf* bias_t_buf,
    bf* o_buf, float* lse_buf,
    bf* bias_out_opt, const float* ln_gamma_next, const float* ln_beta_next,
    const bf* w_bias_next, float eps_next, int bias_out_transposed,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* scratch_ptr, uint64_t scratch_bytes,
    int L, int transposed, float eps, bool save_for_bwd, bool add_res,
    int fwd_mode, int tape_mode, cudaStream_t s) {
  if (L < 64) return cudaErrorInvalidValue;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return cudaErrorInvalidValue;
  if (bias_out_opt != nullptr && (!ln_gamma_next || !ln_beta_next || !w_bias_next)) {
    return cudaErrorInvalidValue;
  }
  if (!x || !wp_f1 || !bvec_f1 || !wo || !out) return cudaErrorInvalidValue;
  if (scratch_bytes > 0 && scratch_ptr == nullptr) return cudaErrorInvalidValue;
  if (!is_aligned_ptr(x, 16) || !is_aligned_ptr(out, 16) || !is_aligned_ptr(wp_f1, 16) ||
      !is_aligned_ptr(bvec_f1, 16) || !is_aligned_ptr(wo, 16) || !is_aligned_ptr(bias_in_opt, 16) ||
      !is_aligned_ptr(q_buf, 16) || !is_aligned_ptr(k_buf, 16) || !is_aligned_ptr(v_buf, 16) ||
      !is_aligned_ptr(g_buf, 16) || !is_aligned_ptr(o_buf, 16) || !is_aligned_ptr(bias_buf, 16) ||
      !is_aligned_ptr(bias_t_buf, 16) || !is_aligned_ptr(bias_out_opt, 16) ||
      !is_aligned_ptr(scratch_ptr, 16) || !is_aligned_ptr(stats, 8) || !is_aligned_ptr(lse_buf, 4) ||
      !is_aligned_ptr(keep_u8, 8) || !is_aligned_ptr(kr_ptr, 4)) {
    return cudaErrorInvalidValue;
  }

  const size_t T = (size_t)L * (size_t)L;
  const uint64_t b_bytes = (uint64_t)kH * (uint64_t)T * sizeof(bf);
  const uint64_t pair_bytes = (uint64_t)T * 128ULL * sizeof(bf);
  if (bias_out_opt != nullptr && ranges_overlap(out, pair_bytes, bias_out_opt, b_bytes)) {
    return cudaErrorInvalidValue;
  }
  if (save_for_bwd && bias_in_opt != nullptr && bias_t_buf != nullptr &&
      ranges_overlap(bias_in_opt, b_bytes, bias_t_buf, b_bytes)) {
    return cudaErrorInvalidValue;
  }
  int eff_mode = resolve_fwd_mode(L, fwd_mode);
  if (eff_mode < 1 || eff_mode > 7) return cudaErrorInvalidValue;
  if (fwd_mode == 0 && !save_for_bwd && bias_out_opt == nullptr && L <= 256) {
    const int rm = onchip_ta_rec0_f2f3_mode_env();
    const int rem64 = L & 63;
    if (rm == 1) eff_mode = (rem64 > 0 && rem64 <= 16) ? 7 : 5;
    else if (rm == 2 && rem64 > 0 && rem64 <= 16) eff_mode = 7;
  }
  if (eff_mode >= 4 && eff_mode <= 7 &&
      (ranges_overlap(bias_in_opt, b_bytes, out, pair_bytes) ||
       ranges_overlap(bias_buf, b_bytes, out, pair_bytes))) {
    return cudaErrorInvalidValue;
  }
  // TAPE_QKVG (tape_mode>=1), mode 3, 4, 5, 6, or 7 emit Q, K, V, G.
  const bool need_qkvg = (eff_mode >= 3 && eff_mode <= 7) || (save_for_bwd && tape_mode >= 1);

  BumpAlloc sc{static_cast<uint8_t*>(scratch_ptr), scratch_bytes, 0};
  bool ok = true;
  if (k_buf == nullptr) k_buf = sc.take<bf>(T * 128ULL, &ok);
  if (v_buf == nullptr) v_buf = sc.take<bf>(T * 128ULL, &ok);
  if (need_qkvg) {
    if (q_buf == nullptr) q_buf = sc.take<bf>(T * 128ULL, &ok);
    if (g_buf == nullptr) g_buf = sc.take<bf>(T * 128ULL, &ok);
    if (eff_mode < 4 && o_buf == nullptr) o_buf = sc.take<bf>(T * 128ULL, &ok);
  }
  const bool emit_b = (bias_in_opt == nullptr);
  const bool emit_bt = save_for_bwd && emit_b && (bias_t_buf != nullptr);
  bf* eff_bias = const_cast<bf*>(bias_in_opt);
  if (eff_bias == nullptr) {
    eff_bias = (bias_buf != nullptr) ? bias_buf : sc.take<bf>((uint64_t)kH * T, &ok);
  }
  if (!ok || !k_buf || !v_buf || !eff_bias) return cudaErrorMemoryAllocation;

  const int L_pad = (L + 7) & ~7;
  bf* bias_pad = nullptr;
  int eff_Lb = L;
  if (L_pad != L) {
    bool pad_ok = true;
    bf* bp_try = sc.take<bf>((uint64_t)kH * (uint64_t)L * (uint64_t)L_pad, &pad_ok);
    if (pad_ok && bp_try != nullptr) {
      bias_pad = bp_try;
      eff_Lb = L_pad;
    }
  }
  const bool inline_bpad = (bias_pad != nullptr) && emit_b && (eff_mode >= 3 && eff_mode <= 7);

  // Stage 1: Flattened L^2 projection (64 tok/CTA -> 625 CTAs @ L=200!)
  KvbProjParams kp{};
  kp.x = x; kp.wp_f1 = wp_f1; kp.bvec_f1 = bvec_f1; kp.mask = seq_mask;
  kp.q_out = need_qkvg ? q_buf : nullptr;
  kp.k_out = k_buf; kp.v_out = v_buf;
  kp.g_out = need_qkvg ? g_buf : nullptr;
  kp.bias_out = emit_b ? eff_bias : nullptr;
  kp.bias_t_out = emit_bt ? bias_t_buf : nullptr;
  kp.bias_pad_out = inline_bpad ? bias_pad : nullptr;
  kp.stats = save_for_bwd ? stats : nullptr;
  kp.T = T; kp.L = L; kp.transposed = transposed; kp.L_b = eff_Lb; kp.eps = eps;
  cudaError_t e = (eff_mode >= 3 && eff_mode <= 7)
      ? launch_kvb_fast(kp, emit_b, emit_bt, s)
      : launch_kvb_proj(kp, need_qkvg, emit_b, emit_bt, s);
  if (e != cudaSuccess) return e;

  if (bias_pad != nullptr && !inline_bpad) {
    const long long total_p = (long long)kH * (long long)L * (long long)eff_Lb;
    tc2_ta_oc_core_pad_bias_kernel<<<(unsigned)((total_p + 255) / 256), 256, 0, s>>>(eff_bias, bias_pad, L, eff_Lb);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }
  const bf* attn_bias = (bias_pad != nullptr) ? bias_pad : eff_bias;

  // Populate bias_t_buf from caller-supplied bias_in_opt when saving for backward so it is never stale/poisoned.
  if (save_for_bwd && bias_in_opt != nullptr && bias_t_buf != nullptr) {
    const dim3 bt_grid((unsigned)((L + 31) / 32), (unsigned)((L + 31) / 32), (unsigned)kH);
    if ((L % 32) == 0) tc2_ta_oc_core_bias_transpose_kernel<true><<<bt_grid, 256, 0, s>>>(bias_in_opt, bias_t_buf, L);
    else               tc2_ta_oc_core_bias_transpose_kernel<false><<<bt_grid, 256, 0, s>>>(bias_in_opt, bias_t_buf, L);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }

  if (eff_mode == 4 || eff_mode == 5 || eff_mode == 6 || eff_mode == 7) {
    F2F3FusedParams fp{};
    fp.q = q_buf; fp.k = k_buf; fp.v = v_buf; fp.g = g_buf;
    fp.bias = attn_bias; fp.wo = wo; fp.bo_bf16 = bo_bf16;
    fp.res = add_res ? x : nullptr;
    fp.seq_mask = seq_mask; fp.keep_u8 = keep_u8; fp.kr_ptr = kr_ptr;
    fp.out = out;
    fp.o_save = save_for_bwd ? o_buf : nullptr;
    fp.lse_save = save_for_bwd ? lse_buf : nullptr;
    fp.bias_out_opt = bias_out_opt;
    fp.ln_gamma_next = ln_gamma_next;
    fp.ln_beta_next = ln_beta_next;
    fp.w_bias_next = w_bias_next;
    fp.eps_next = eps_next;
    fp.L = L; fp.transposed = transposed; fp.L_b = eff_Lb;
    fp.bias_out_transposed = bias_out_transposed ? 1 : 0;
    fp.any_live = -1;
    if (eff_mode == 7) return dispatch_bm64_f2f3_het(fp, keep_u8 != nullptr, s);
    if (eff_mode == 6) return dispatch_bm64_f2f3_fold16(fp, keep_u8 != nullptr, bias_out_opt != nullptr, s);
    return (eff_mode == 5)
        ? dispatch_bm64_f2f3(fp, keep_u8 != nullptr, bias_out_opt != nullptr, s)
        : dispatch_f2f3(fp, keep_u8 != nullptr, bias_out_opt != nullptr, s);
  }

  if (!need_qkvg) {
    // Stage 2: Blackwell 42 KiB 2 CTA/SM fused Q/G -> FlashAttn -> Gate -> Wo -> Drop -> Res -> [bias_out]
    FusedFwd42Params fp{};
    fp.x = x; fp.k = k_buf; fp.v = v_buf; fp.bias = eff_bias;
    fp.wp_f1 = wp_f1; fp.bvec_f1 = bvec_f1; fp.wo = wo; fp.bo_bf16 = bo_bf16;
    fp.seq_mask = seq_mask; fp.keep_u8 = keep_u8; fp.kr_ptr = kr_ptr;
    fp.out = out;
    fp.o_save = save_for_bwd ? o_buf : nullptr;
    fp.lse_save = save_for_bwd ? lse_buf : nullptr;
    fp.bias_out_opt = bias_out_opt;
    fp.ln_gamma_next = ln_gamma_next;
    fp.ln_beta_next = ln_beta_next;
    fp.w_bias_next = w_bias_next;
    fp.eps = eps; fp.eps_next = eps_next;
    fp.L = L; fp.transposed = transposed; fp.add_res = add_res ? 1 : 0;
    fp.bias_out_transposed = bias_out_transposed ? 1 : 0;
    fp.any_live = -1;
    const bool drop = (keep_u8 != nullptr);
    return (eff_mode == 1) ? dispatch_fused42<1>(fp, drop, s)
                           : dispatch_fused42<2>(fp, drop, s);
  }

  // Stage 2 (unfused compact path; uses 1-pass fold16 for 0 < rem64 <= 16 && L <= 256!)
  const bool aligned = (eff_Lb & 7) == 0;
  const int rem64 = L & 63;
  const bool qt = rem64 != 0;
  const bool kt = (L % 32) != 0;
  float* eff_lse = save_for_bwd ? lse_buf : nullptr;
  const bool pdl_f = tc2::trunk::l2_pdl::pdl_enabled_onchip_cached();
  if (L <= 256 && rem64 > 0 && rem64 <= 16) {
    const dim3 fg_f((unsigned)kH, (unsigned)((L + 1) / 2), (unsigned)(L / 64 + 1));
    if (aligned) e = tc2::trunk::l2_pdl::launch_kernel_pdl(fg_f, dim3(128), kBm64HetSmem, s, pdl_f, tc2_ta_oc_fwd_bm64_het_kernel<true>, q_buf, k_buf, v_buf, attn_bias, o_buf, eff_lse, L, eff_Lb);
    else         e = tc2::trunk::l2_pdl::launch_kernel_pdl(fg_f, dim3(128), kBm64HetSmem, s, pdl_f, tc2_ta_oc_fwd_bm64_het_kernel<false>, q_buf, k_buf, v_buf, attn_bias, o_buf, eff_lse, L, eff_Lb);
  } else {
    const dim3 fg((unsigned)kH, (unsigned)((L + 63) / 64), (unsigned)((L + 1) / 2));
    if (!aligned) {
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(fg, dim3(128), kBm64CompactSmem, s, pdl_f, tc2_ta_oc_fwd_bm64_compact_kernel<true, true, 3, false>, q_buf, k_buf, v_buf, attn_bias, o_buf, eff_lse, L, eff_Lb);
    } else if (!qt && !kt) {
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(fg, dim3(128), kBm64CompactSmem, s, pdl_f, tc2_ta_oc_fwd_bm64_compact_kernel<false, false, 3, true>, q_buf, k_buf, v_buf, attn_bias, o_buf, eff_lse, L, eff_Lb);
    } else if (!kt) {
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(fg, dim3(128), kBm64CompactSmem, s, pdl_f, tc2_ta_oc_fwd_bm64_compact_kernel<true, false, 3, true>, q_buf, k_buf, v_buf, attn_bias, o_buf, eff_lse, L, eff_Lb);
    } else {
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(fg, dim3(128), kBm64CompactSmem, s, pdl_f, tc2_ta_oc_fwd_bm64_compact_kernel<true, true, 3, true>, q_buf, k_buf, v_buf, attn_bias, o_buf, eff_lse, L, eff_Lb);
    }
  }
  if (e != cudaSuccess) return e;

  F3CompactParams f3p{};
  f3p.o = o_buf; f3p.g = g_buf; f3p.wo = wo; f3p.bo_bf16 = bo_bf16;
  f3p.res = add_res ? x : nullptr;
  f3p.seq_mask = seq_mask; f3p.keep_u8 = keep_u8; f3p.kr_ptr = kr_ptr;
  f3p.out = out;
  f3p.bias_out_opt = bias_out_opt;
  f3p.ln_gamma_next = ln_gamma_next;
  f3p.ln_beta_next = ln_beta_next;
  f3p.w_bias_next = w_bias_next;
  f3p.eps_next = eps_next;
  f3p.T = T; f3p.L = L; f3p.transposed = transposed;
  f3p.bias_out_transposed = bias_out_transposed ? 1 : 0;
  f3p.any_live = -1;
  int dev = 0; cudaGetDevice(&dev);
  const int nsm = RuntimeCache::sm_count(dev);
  const size_t ntile = (T + 15u) / 16u;
  const unsigned grid_f3 = (unsigned)std::min<size_t>((ntile + 3u) / 4u, (size_t)nsm * 16u);
  if (keep_u8 != nullptr) {
    if (bias_out_opt != nullptr) return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_f3), dim3(256), kF3CompactSmem, s, pdl_f, tc2_ta_oc_f3_compact_kernel<true, true>, f3p);
    else                         return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_f3), dim3(256), kF3CompactSmem, s, pdl_f, tc2_ta_oc_f3_compact_kernel<true, false>, f3p);
  } else {
    if (bias_out_opt != nullptr) return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_f3), dim3(256), kF3CompactSmem, s, pdl_f, tc2_ta_oc_f3_compact_kernel<false, true>, f3p);
    else                         return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_f3), dim3(256), kF3CompactSmem, s, pdl_f, tc2_ta_oc_f3_compact_kernel<false, false>, f3p);
  }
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
    int L, int transposed, bool add_res, bool add_dz, bool db_atomic,
    int tape_mode, int dq_mode, int dkv_mode, cudaStream_t s) {
  if (L < 64) return cudaErrorInvalidValue;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return cudaErrorInvalidValue;
  if (!x || !dout || !wp_b1 || !wb || !wo || !gamma || !k_tape || !v_tape || !bias || !o_tape || !lse || !stats || !dpair || !scratch_ptr || scratch_bytes == 0) {
    return cudaErrorInvalidValue;
  }
  const bool recomp_qg = (tape_mode == 0);
  if (recomp_qg && (!wp_f1 || !bvec_f1)) return cudaErrorInvalidValue;
  if (!recomp_qg && (!q_tape || !g_tape)) return cudaErrorInvalidValue;
  if (!is_aligned_ptr(x, 16) || !is_aligned_ptr(dout, 16) || !is_aligned_ptr(dpair, 16) ||
      !is_aligned_ptr(wp_f1, 16) || !is_aligned_ptr(bvec_f1, 16) || !is_aligned_ptr(wp_b1, 16) ||
      !is_aligned_ptr(wb, 16) || !is_aligned_ptr(wo, 16) || !is_aligned_ptr(gamma, 16) ||
      !is_aligned_ptr(q_tape, 16) || !is_aligned_ptr(k_tape, 16) || !is_aligned_ptr(v_tape, 16) ||
      !is_aligned_ptr(g_tape, 16) || !is_aligned_ptr(o_tape, 16) || !is_aligned_ptr(bias, 16) ||
      !is_aligned_ptr(bias_t_in, 16) || !is_aligned_ptr(scratch_ptr, 16) ||
      !is_aligned_ptr(stats, 8) || !is_aligned_ptr(lse, 4) ||
      !is_aligned_ptr(keep_u8, 8) || !is_aligned_ptr(kr_ptr, 4)) {
    return cudaErrorInvalidValue;
  }
  const size_t T_chk = (size_t)L * (size_t)L;
  const uint64_t pair_bytes = (uint64_t)T_chk * 128ULL * sizeof(bf);
  const uint64_t b_bytes = (uint64_t)kH * (uint64_t)T_chk * sizeof(bf);
  if (ranges_overlap(dpair, pair_bytes, scratch_ptr, scratch_bytes) ||
      (bias_t_in != nullptr && ranges_overlap(bias_t_in, b_bytes, scratch_ptr, scratch_bytes))) {
    return cudaErrorInvalidValue;
  }

  const size_t T = (size_t)L * (size_t)L;
  const size_t groups = (size_t)((L + kRowsDq - 1) / kRowsDq);
  BumpAlloc arena{static_cast<uint8_t*>(scratch_ptr), scratch_bytes, 0};
  bool ok = true;
  bf* q_eff = recomp_qg ? arena.take<bf>(T * 128ULL, &ok) : const_cast<bf*>(q_tape);
  bf* dov = arena.take<bf>(T * 128ULL, &ok);
  bf* dxg = arena.take<bf>(T * 128ULL, &ok);
  bf* dq = arena.take<bf>(T * 128ULL, &ok);
  bf* dk = arena.take<bf>(T * 128ULL, &ok);
  bf* dv = arena.take<bf>(T * 128ULL, &ok);
  const int L_pad = (L + 7) & ~7;
  const uint64_t Tp = (uint64_t)L * (uint64_t)L_pad;
  bool use_pad = false;
  if (L_pad != L) {
    // Check if arena has room for padded aux buffers (gracefully fall back if caller passed tight scratch!).
    const uint64_t need_pad =
        align256_u64((uint64_t)kH * Tp * sizeof(float)) +                    // delta_pad
        align256_u64((uint64_t)kH * Tp * sizeof(bf)) +                       // bias_t_pad
        align256_u64((uint64_t)kH * Tp * sizeof(bf)) +                       // bias_pad
        align256_u64((uint64_t)kH * Tp * sizeof(float)) +                    // lse_pad
        (db_atomic ? align256_u64((uint64_t)kH * Tp * sizeof(float))
                   : (align256_u64(groups * (uint64_t)kH * Tp * sizeof(bf)) +
                      align256_u64((uint64_t)kH * T * sizeof(bf))));
    if (arena.off <= arena.cap && need_pad <= arena.cap - arena.off) use_pad = true;
  }
  const int eff_Lb = use_pad ? L_pad : L;
  const uint64_t eff_Tp = use_pad ? Tp : T;

  float* delta = arena.take<float>((uint64_t)kH * eff_Tp, &ok);
  bf* bias_t_pad = use_pad ? arena.take<bf>((uint64_t)kH * eff_Tp, &ok) : nullptr;
  bf* bias_t = use_pad ? bias_t_pad
             : ((bias_t_in != nullptr) ? const_cast<bf*>(bias_t_in) : arena.take<bf>((uint64_t)kH * T, &ok));
  bf* bias_pad = use_pad ? arena.take<bf>((uint64_t)kH * eff_Tp, &ok) : nullptr;
  float* lse_pad = use_pad ? arena.take<float>((uint64_t)kH * eff_Tp, &ok) : nullptr;
  float* db_f32 = db_atomic ? arena.take<float>((uint64_t)kH * eff_Tp, &ok) : nullptr;
  bf* dbp = db_atomic ? nullptr : arena.take<bf>((uint64_t)groups * (uint64_t)kH * eff_Tp, &ok);
  bf* db = db_atomic ? nullptr : arena.take<bf>((uint64_t)kH * T, &ok);
  if (!ok) return cudaErrorMemoryAllocation;

  const bf* eff_bias = use_pad ? bias_pad : bias;
  const float* eff_lse = use_pad ? lse_pad : lse;

  // 1) Fused B3 front (+ inline db_f32 zero + inline L_b padding copies!)
  B3FusedParams b3p{};
  b3p.x = x; b3p.dout = dout; b3p.o = o_tape;
  b3p.g = recomp_qg ? nullptr : g_tape;
  b3p.stats = stats; b3p.wp_f1 = wp_f1; b3p.bvec_f1 = bvec_f1;
  b3p.wo = wo; b3p.wp_b1 = wp_b1;
  b3p.seq_mask = seq_mask; b3p.keep_u8 = keep_u8; b3p.kr_ptr = kr_ptr;
  b3p.q_out = recomp_qg ? q_eff : nullptr;
  b3p.dov = dov; b3p.dxg = dxg; b3p.delta = delta;
  b3p.db_f32 = db_atomic ? db_f32 : nullptr;
  b3p.bias_in = use_pad ? bias : nullptr;
  b3p.bias_t_in = (use_pad && bias_t_in != nullptr) ? bias_t_in : nullptr;
  b3p.lse_in = use_pad ? lse : nullptr;
  b3p.bias_pad = bias_pad;
  b3p.bias_t_pad = (use_pad && bias_t_in != nullptr) ? bias_t_pad : nullptr;
  b3p.lse_pad = lse_pad;
  b3p.T = T; b3p.L = L; b3p.transposed = transposed; b3p.L_b = eff_Lb;
  const unsigned grid_b3 = (unsigned)((T + 63u) / 64u);
  const bool pdl_b = tc2::trunk::l2_pdl::pdl_enabled_onchip_cached();
  cudaError_t e = cudaSuccess;
  if (recomp_qg) {
    if (keep_u8 != nullptr) e = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_b3), dim3(256), kB3FusedSmem, s, pdl_b, tc2_ta_oc_b3_fused_kernel<true, true>, b3p);
    else                    e = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_b3), dim3(256), kB3FusedSmem, s, pdl_b, tc2_ta_oc_b3_fused_kernel<true, false>, b3p);
  } else if (tape_mode == 2) {
    int dev = 0; cudaGetDevice(&dev);
    const unsigned nsm = (unsigned)RuntimeCache::sm_count(dev);
    const unsigned g_pers = std::min(grid_b3, nsm);
    if (keep_u8 != nullptr) {
      auto er = RuntimeCache::set_smem((const void*)tc2_ta_oc_b3_persist_kernel<true>, kB3PersistSmem, s);
      if (er != cudaSuccess) return er;
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(g_pers), dim3(256), kB3PersistSmem, s, pdl_b, tc2_ta_oc_b3_persist_kernel<true>, b3p);
    } else {
      auto er = RuntimeCache::set_smem((const void*)tc2_ta_oc_b3_persist_kernel<false>, kB3PersistSmem, s);
      if (er != cudaSuccess) return er;
      e = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(g_pers), dim3(256), kB3PersistSmem, s, pdl_b, tc2_ta_oc_b3_persist_kernel<false>, b3p);
    }
  } else {
    if (keep_u8 != nullptr) e = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_b3), dim3(256), kB3FusedSmem, s, pdl_b, tc2_ta_oc_b3_fused_kernel<false, true>, b3p);
    else                    e = tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_b3), dim3(256), kB3FusedSmem, s, pdl_b, tc2_ta_oc_b3_fused_kernel<false, false>, b3p);
  }
  if (e != cudaSuccess) return e;

  if (use_pad) {
    const dim3 pg((unsigned)kH, (unsigned)((L + 3) / 4), 1u);
    tc2_ta_oc_core_pad_bwd_aux_kernel<<<pg, 128, 0, s>>>(
        bias, bias_t_in, lse, bias_pad, (bias_t_in != nullptr) ? bias_t_pad : nullptr,
        lse_pad, db_atomic ? db_f32 : nullptr, delta, L, eff_Lb);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }

  // Compact [H, L, L, 32] strides (4x fewer cache lines touched per head vs [T, 512]!)
  Lay l_cmp{kHD, (long long)L * kHD, (long long)((uint64_t)kH * T * (uint64_t)kHD), (long long)(T * (uint64_t)kHD)};

  // 2) Concurrent diamond for independent dQ (+ db_reduce) and (bias_transpose +) dKV!
  //    dQ and dKV read immutable post-B3 buffers and write disjoint buffers.
  //    On Blackwell (100 KiB SMEM/SM), 1 dQ CTA (48 KiB) + 2 dKV CTAs (18 KiB ea) = 84 KiB co-reside!
  DqCoreParams dqp{};
  dqp.q = q_eff; dqp.k = k_tape; dqp.v = v_tape;
  dqp.dov = dov; dqp.bias = eff_bias;
  dqp.lse = eff_lse; dqp.delta = delta;
  dqp.dq = dq; dqp.dbp = dbp; dqp.db_f32 = db_f32;
  dqp.lq = l_cmp; dqp.lk = l_cmp; dqp.lv = l_cmp; dqp.ld = l_cmp; dqp.ldq = l_cmp;
  dqp.L = L; dqp.H = kH; dqp.ZH = kH;
  dqp.scl = kScl32; dqp.sm_scale = kSmScale32; dqp.qt_off = 0; dqp.L_b = eff_Lb;

  DkvCoreParams kp{};
  kp.q = q_eff; kp.k = k_tape; kp.v = v_tape;
  kp.dov = dov; kp.bias_t = bias_t;
  kp.lse = eff_lse; kp.delta = delta;
  kp.dk = dk; kp.dv = dv;
  kp.lq = l_cmp; kp.lk = l_cmp; kp.lv = l_cmp; kp.ld = l_cmp; kp.ldk = l_cmp; kp.ldv = l_cmp;
  kp.L = L; kp.H = kH;
  kp.scl = kScl32; kp.sm_scale = kSmScale32; kp.kt_off = 0; kp.L_b = eff_Lb;

  auto run_dq_branch = [&](cudaStream_t st, bool use_pdl_dq) -> cudaError_t {
    if (use_pad && !db_atomic) {
      cudaError_t em = cudaMemsetAsync(dbp, 0, (size_t)groups * (size_t)kH * (size_t)eff_Tp * sizeof(bf), st);
      if (em != cudaSuccess) return em;
    }
    cudaError_t ed = dispatch_oc_dq(dqp, db_atomic, dq_mode, st, use_pdl_dq);
    if (ed != cudaSuccess) return ed;
    if (!db_atomic) {
      const long long n_vec = (eff_Lb > L)
          ? ((long long)kH * (long long)L * (long long)(eff_Lb >> 3))
          : (((long long)kH * (long long)T + 7LL) / 8LL);
      tc2_ta_oc_core_db_reduce_kernel<<<(unsigned)((n_vec + 255) / 256), 256, 0, st>>>(dbp, db, (int)groups, L, eff_Lb);
      ed = cudaGetLastError();
    }
    return ed;
  };

  auto run_dkv_branch = [&](cudaStream_t st, bool use_pdl_dkv) -> cudaError_t {
    if (bias_t_in == nullptr) {
      const dim3 bt_grid((unsigned)((L + 31) / 32), (unsigned)((L + 31) / 32), (unsigned)kH);
      if ((L % 32) == 0 && eff_Lb == L) tc2_ta_oc_core_bias_transpose_kernel<true><<<bt_grid, 256, 0, st>>>(bias, bias_t, L, eff_Lb);
      else                              tc2_ta_oc_core_bias_transpose_kernel<false><<<bt_grid, 256, 0, st>>>(bias, bias_t, L, eff_Lb);
      cudaError_t eb = cudaGetLastError();
      if (eb != cudaSuccess) return eb;
    }
    return dispatch_oc_dkv(kp, dkv_mode, st, use_pdl_dkv);
  };

  bool did_fork = false;
  if (s != nullptr) {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && onchip_ta_concur_bwd_enabled(dev)) {
      DqDkvSyncSlot* slot = get_dq_dkv_slot(dev, s, /*allow_create=*/true);
      if (slot != nullptr && slot->side_stream != nullptr &&
          slot->ev_fork != nullptr && slot->ev_join != nullptr) {
        std::unique_lock<std::mutex> slk(slot->mu, std::try_to_lock);
        if (slk.owns_lock() && !slot->poisoned.load(std::memory_order_acquire)) {
          cudaStreamCaptureStatus cap_s = cudaStreamCaptureStatusNone;
          cudaStreamCaptureStatus cap_side = cudaStreamCaptureStatusNone;
          unsigned long long id_s = 0ULL;
          unsigned long long id_side = 0ULL;
          const bool cap_ok =
              (cudaStreamGetCaptureInfo(s, &cap_s, &id_s) == cudaSuccess) &&
              (cudaStreamGetCaptureInfo(slot->side_stream, &cap_side, &id_side) == cudaSuccess) &&
              (cap_s != cudaStreamCaptureStatusInvalidated) &&
              (cap_side != cudaStreamCaptureStatusInvalidated) &&
              ((cap_side == cudaStreamCaptureStatusNone) ||
               (cap_s == cudaStreamCaptureStatusActive &&
                cap_side == cudaStreamCaptureStatusActive &&
                id_s == id_side));
          if (cap_ok) {
            cudaError_t ef = cudaEventRecord(slot->ev_fork, s);
            if (ef != cudaSuccess) return ef;
            ef = cudaStreamWaitEvent(slot->side_stream, slot->ev_fork, 0);
            if (ef != cudaSuccess) return ef;
            did_fork = true;
            cudaError_t e_dq = run_dq_branch(s, pdl_b);
            cudaError_t e_dkv = run_dkv_branch(slot->side_stream, false);
            cudaError_t ej = cudaEventRecord(slot->ev_join, slot->side_stream);
            cudaError_t ew = (ej == cudaSuccess) ? cudaStreamWaitEvent(s, slot->ev_join, 0) : ej;
            if (ew != cudaSuccess) {
              slot->poisoned.store(true, std::memory_order_release);
              if (cap_s == cudaStreamCaptureStatusNone) {
                (void)cudaStreamSynchronize(slot->side_stream);
              }
            }
            if (e_dq != cudaSuccess) return e_dq;
            if (e_dkv != cudaSuccess) return e_dkv;
            if (ew != cudaSuccess) return ew;
          }
        }
      }
    }
  }
  if (!did_fork) {
    e = run_dq_branch(s, pdl_b);
    if (e != cudaSuccess) return e;
    e = run_dkv_branch(s, pdl_b);
    if (e != cudaSuccess) return e;
  }

  // 5) Compact 6-block B1 epilogue (dQ,dK,dV -> 6 blocks + dX_g + dB @ W_B + LN_bwd + res + ADD_DZ)
  B1CompactParams b1p{};
  b1p.seq_mask = seq_mask;
  b1p.dq = dq; b1p.dk = dk; b1p.dv = dv; b1p.dxg = dxg;
  b1p.wp_b1 = wp_b1;
  b1p.db_bf16 = db; b1p.db_f32 = db_f32;
  b1p.wb = wb; b1p.x = x; b1p.stats = stats;
  b1p.dout_res = add_res ? dout : nullptr;
  b1p.gamma = gamma; b1p.dpair = dpair;
  b1p.T = T; b1p.L = L; b1p.transposed = transposed; b1p.L_b = eff_Lb;
  const size_t ntile = (T + 15u) / 16u;
  const unsigned grid_b1 = (unsigned)((ntile + 7u) / 8u);
  if (db_atomic) {
    if (add_dz) return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_b1), dim3(256), kB1CompactSmem, s, pdl_b, tc2_ta_oc_b1_compact_kernel<8, true, true>, b1p);
    else        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_b1), dim3(256), kB1CompactSmem, s, pdl_b, tc2_ta_oc_b1_compact_kernel<8, true, false>, b1p);
  } else {
    if (add_dz) return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_b1), dim3(256), kB1CompactSmem, s, pdl_b, tc2_ta_oc_b1_compact_kernel<8, false, true>, b1p);
    else        return tc2::trunk::l2_pdl::launch_kernel_pdl(dim3(grid_b1), dim3(256), kB1CompactSmem, s, pdl_b, tc2_ta_oc_b1_compact_kernel<8, false, false>, b1p);
  }
  return cudaGetLastError();
}

static inline Tc2Status map_cuda_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  return TC2_ERR_CUDA;
}

}  // namespace

extern "C" {

TC2_EXPORT int tc2_sm120a_triattn_onchip_warmup(void* stream_v) {
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  auto ck = [&](const void* fn, int bytes) -> cudaError_t {
    return RuntimeCache::set_smem(fn, bytes, s);
  };
  cudaError_t e = cudaSuccess;
  if ((e = ck((const void*)tc2_ta_oc_kvb_proj_kernel<false, false, false>, kKvbSmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_kvb_proj_kernel<false, true, false>, kKvbSmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_kvb_proj_kernel<false, true, true>, kKvbSmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_kvb_proj_kernel<false, false, true>, kKvbSmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_kvb_proj_kernel<true, false, false>, kKvbSmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_kvb_proj_kernel<true, true, false>, kKvbSmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_kvb_proj_kernel<true, true, true>, kKvbSmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_b3_fused_kernel<true, false>, kB3FusedSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_b3_fused_kernel<true, true>, kB3FusedSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_b3_fused_kernel<false, false>, kB3FusedSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_b3_fused_kernel<false, true>, kB3FusedSmem)) != cudaSuccess) return (int)e;
  // Round 2 kernels: kvb_fast, f2f3_fused (50,176 B), b3_persist (81,920 B)
  if ((e = ck((const void*)tc2_ta_oc_kvb_fast_kernel<false, false>, kKvbFastSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_kvb_fast_kernel<true, false>, kKvbFastSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_kvb_fast_kernel<false, true>, kKvbFastSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_kvb_fast_kernel<true, true>, kKvbFastSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<false, false, false, false>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<false, true, true, false>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<false, false, false, true>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<false, true, true, true>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<true, false, false, false>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<true, true, true, false>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<true, false, false, true>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<true, true, true, true>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_b3_persist_kernel<false>, kB3PersistSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_b3_persist_kernel<true>, kB3PersistSmem)) != cudaSuccess) return (int)e;
  // bm64_f2f3 (50,176 B) + unaligned (ALIGNED_L=false)
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, false, false, false, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, true, false, false, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, true, true, false, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, false, false, true, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, true, false, true, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, true, true, true, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, false, false, false, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, true, false, false, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, true, true, false, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, false, false, true, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, true, false, true, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, true, true, true, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, true, true, false, false>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, true, true, true, false>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, true, true, false, false>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, true, true, true, false>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  // fm=6 (launch_bm64_f2f3_fold16_t) uses Q_TAIL=false, K_TAIL=true when (L % 32) != 0
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, false, true, false, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<false, false, true, true, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, false, true, false, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_kernel<true, false, true, true, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  // f2f3_fused unaligned (ALIGNED_L=false)
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<false, true, true, false, false>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<false, true, true, true, false>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<true, true, true, false, false>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_f2f3_fused_kernel<true, true, true, true, false>, kF23SmemBytes)) != cudaSuccess) return (int)e;
  // bm64_f2f3_fringe16 (46,080 B)
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_fringe16_kernel<false, false, true>, kB64Fringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_fringe16_kernel<false, true, true>, kB64Fringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_fringe16_kernel<true, false, true>, kB64Fringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_fringe16_kernel<true, true, true>, kB64Fringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_fringe16_kernel<false, false, false>, kB64Fringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_fringe16_kernel<false, true, false>, kB64Fringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_fringe16_kernel<true, false, false>, kB64Fringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_fringe16_kernel<true, true, false>, kB64Fringe16Smem)) != cudaSuccess) return (int)e;
  // bm64_f2f3_het (50,176 B)
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_het_kernel<false, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_het_kernel<true, true>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_het_kernel<false, false>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_bm64_f2f3_het_kernel<true, false>, kB64SmemBytes)) != cudaSuccess) return (int)e;
  // dq_het (49,152 B) & dq unaligned
  if ((e = ck((const void*)tc2_ta_oc_core_dq_het_kernel<true, false>, kDqHetSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_het_kernel<false, false>, kDqHetSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_het_kernel<true, true>, kDqHetSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_het_kernel<false, true>, kDqHetSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, true, 1>, false>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, true, 0>, false>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, true, 0>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<32, 4, 2, 2, 4, true, false, false, false, true, true, false, true, true, 1>, false>, DqOptCfg<32, 4, 2, 2, 4, true, false, false, false, true, true, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  // dkv_het (18,432 B) & dkv unaligned
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_het_kernel<true>, kDkvHetSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_het_kernel<false>, kDkvHetSmem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>, false>, DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, true, true, true, 1>, false>, DkvOptCfg<64, 2, 4, true, false, true, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<32, 2, 7, true, false, true, true, true, 1>, false>, DkvOptCfg<32, 2, 7, true, false, true, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  // dkv P_BF16=true
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, true, false, false, 1>>, DkvOptCfg<64, 2, 4, true, false, true, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, true, true, false, 1>>, DkvOptCfg<64, 2, 4, true, false, true, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, true, true, true, 1>>, DkvOptCfg<64, 2, 4, true, false, true, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  // Round 2 BM=32 dQ (dq_mode=5, tail-only 0/0/0) & BM=32 dKV (dkv_mode=5/6)
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<32, 4, 2, 2, 4, true, false, false, false, true, true, false, true, true, 1>>, DqOptCfg<32, 4, 2, 2, 4, true, false, false, false, true, true, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<32, 2, 7, true, false, true, false, false, 1>>, DkvOptCfg<32, 2, 7, true, false, true, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<32, 2, 7, true, false, true, true, true, 1>>, DkvOptCfg<32, 2, 7, true, false, true, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<32, 2, 6, true, false, true, false, false, 1>>, DkvOptCfg<32, 2, 6, true, false, true, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<32, 2, 6, true, false, true, true, true, 1>>, DkvOptCfg<32, 2, 6, true, false, true, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  // fused42 is 42 KiB <= 48 KiB (no attribute needed), warm dQ/dKV >48 KiB if any:
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 8, 2, 1, true, true, true, false, true, true, true, false, false, 1>>, DqOptCfg<64, 4, 8, 2, 1, true, true, true, false, true, true, true, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 8, 2, 1, true, true, true, false, true, true, true, true, false, 1>>, DqOptCfg<64, 4, 8, 2, 1, true, true, true, false, true, true, true, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 8, 2, 1, true, true, true, false, true, true, true, true, true, 1>>, DqOptCfg<64, 4, 8, 2, 1, true, true, true, false, true, true, true, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, false, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, false, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, true, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, true, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, false, false, 0>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, false, false, 0>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, false, 0>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, false, 0>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, true, 0>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, true, 0>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, true, true, true, true, true, false, false, false, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, true, true, true, true, true, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, true, true, true, true, true, false, true, false, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, true, true, true, true, true, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, true, true, true, true, true, false, true, true, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, true, true, true, true, true, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_fringe16_kernel<false, true, true, 2>, kDqFringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dq_fringe16_kernel<true, true, true, 2>, kDqFringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, false, false, false, 1>>, DkvOptCfg<64, 2, 4, true, false, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, false, true, false, 1>>, DkvOptCfg<64, 2, 4, true, false, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>>, DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 3, 4, true, false, false, false, false, 1>>, DkvOptCfg<64, 3, 4, true, false, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 3, 4, true, false, false, true, false, 1>>, DkvOptCfg<64, 3, 4, true, false, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<64, 3, 4, true, false, false, true, true, 1>>, DkvOptCfg<64, 3, 4, true, false, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<128, 2, 2, false, false, false, false, false, 1>>, DkvOptCfg<128, 2, 2, false, false, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<128, 2, 2, false, false, false, true, false, 1>>, DkvOptCfg<128, 2, 2, false, false, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = ck((const void*)tc2_ta_oc_core_dkv_kernel<DkvOptCfg<128, 2, 2, false, false, false, true, true, 1>>, DkvOptCfg<128, 2, 2, false, false, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (!defined(TC2_ARCH_ID) || (TC2_ARCH_ID >= 120))
  {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && oc_is_sm120_plus(dev)) {
      cudaFuncAttributes fa{};
      if ((e = ck((const void*)tc2_ta_oc_kvb_w32_tma_kernel<false, false>, kKvbFastTmaSmem)) != cudaSuccess) return (int)e;
      if ((e = ck((const void*)tc2_ta_oc_kvb_w32_tma_kernel<true, false>, kKvbFastTmaSmem)) != cudaSuccess) return (int)e;
      if ((e = ck((const void*)tc2_ta_oc_kvb_w32_tma_kernel<false, true>, kKvbFastTmaSmem)) != cudaSuccess) return (int)e;
      if ((e = ck((const void*)tc2_ta_oc_kvb_w32_tma_kernel<true, true>, kKvbFastTmaSmem)) != cudaSuccess) return (int)e;
      if ((e = cudaFuncGetAttributes(&fa, (const void*)tc2_ta_oc_kvb_w32_tma_kernel<false, false>)) != cudaSuccess) return (int)e;
      if ((e = cudaFuncGetAttributes(&fa, (const void*)tc2_ta_oc_kvb_w32_tma_kernel<true, false>)) != cudaSuccess) return (int)e;
      if ((e = cudaFuncGetAttributes(&fa, (const void*)tc2_ta_oc_kvb_w32_tma_kernel<false, true>)) != cudaSuccess) return (int)e;
      if ((e = cudaFuncGetAttributes(&fa, (const void*)tc2_ta_oc_kvb_w32_tma_kernel<true, true>)) != cudaSuccess) return (int)e;
      (void)tma_encoder_oc();
      (void)oc_bw_tma_enabled();
    }
  }
#endif
  // Pre-create per-device sibling stream & events outside CUDA Graph capture.
  {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      (void)get_dq_dkv_slot(dev, s, /*allow_create=*/true);
    }
  }
  return 0;
}

TC2_EXPORT size_t tc2_sm120a_triattn_onchip_fwd_scratch_bytes(int L, int fwd_mode, int has_bias_in) {
  return (size_t)calc_fwd_scratch_bytes(L, fwd_mode, has_bias_in != 0);
}

TC2_EXPORT size_t tc2_sm120a_triattn_onchip_bwd_scratch_bytes(int L, int tape_mode, int db_atomic) {
  return (size_t)calc_bwd_scratch_bytes(L, tape_mode, db_atomic != 0);
}

TC2_EXPORT int tc2_sm120a_triattn_onchip_fwd_cabi(
    const void* x, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1, const void* wo, const void* bo_bf16,
    const void* bias_in_opt,
    void* out, float* stats,
    void* q_buf, void* k_buf, void* v_buf, void* g_buf,
    void* bias_buf, void* bias_t_buf, void* o_buf, float* lse_buf,
    void* bias_out_opt, const float* ln_gamma_next, const float* ln_beta_next,
    const void* w_bias_next, float eps_next, int bias_out_transposed,
    const uint8_t* keep_u8, const float* kr_ptr,
    void* scratch_ptr, size_t scratch_bytes,
    int L, int transposed, float eps, int save_for_bwd, int add_res,
    int fwd_mode, int tape_mode, void* stream) {
  return (int)launch_full_fwd(
      static_cast<const bf*>(x), seq_mask,
      static_cast<const bf*>(wp_f1), bvec_f1,
      static_cast<const bf*>(wo), static_cast<const bf*>(bo_bf16),
      static_cast<const bf*>(bias_in_opt),
      static_cast<bf*>(out), stats,
      static_cast<bf*>(q_buf), static_cast<bf*>(k_buf), static_cast<bf*>(v_buf), static_cast<bf*>(g_buf),
      static_cast<bf*>(bias_buf), static_cast<bf*>(bias_t_buf),
      static_cast<bf*>(o_buf), lse_buf,
      static_cast<bf*>(bias_out_opt), ln_gamma_next, ln_beta_next,
      static_cast<const bf*>(w_bias_next), eps_next, bias_out_transposed,
      keep_u8, kr_ptr,
      scratch_ptr, (uint64_t)scratch_bytes,
      L, transposed, eps, save_for_bwd != 0, add_res != 0,
      fwd_mode, tape_mode, static_cast<cudaStream_t>(stream));
}

TC2_EXPORT int tc2_sm120a_triattn_onchip_bwd_cabi(
    const void* x, const void* dout, const uint8_t* seq_mask,
    const void* wp_f1, const float* bvec_f1,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* q_tape, const void* k_tape, const void* v_tape, const void* g_tape,
    const void* bias, const void* bias_t_in, const void* o_tape,
    const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, int add_res, int add_dz, int db_atomic,
    int tape_mode, int dq_mode, int dkv_mode, void* stream) {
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
      keep_u8, kr_ptr,
      L, transposed, add_res != 0, add_dz != 0, db_atomic != 0,
      tape_mode, dq_mode, dkv_mode, static_cast<cudaStream_t>(stream));
}

// ABI-compatible Tc2TriAttnFwdArgs / BwdArgs wrappers (uses TAPE_KVO inside ta_qkvg slice:
// [K(T*128), V(T*128)] + ta_o + ta_bias + ta_lse + ta_st_in).
TC2_EXPORT Tc2Status tc2_sm120a_triattn_onchip_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != kD) return TC2_ERR_INVALID_ARG;
  const int L = (int)args->dims->L;
  if (L < 64) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->z_out.dtype != TC2_DTYPE_BF16) return TC2_ERR_INVALID_ARG;
  if (args->z_in.ld != kD || args->z_out.ld != kD) return TC2_ERR_INVALID_ARG;
  if (!args->z_in.ptr || !args->z_out.ptr) return TC2_ERR_INVALID_ARG;
  if (args->ln_stats_out.valid != 0) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (args->ctx->scratch_bytes > 0 && !args->ctx->scratch_ptr) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_ptr(args->z_in.ptr, 16) || !is_aligned_ptr(args->z_out.ptr, 16) ||
      !is_aligned_ptr(args->ctx->scratch_ptr, 16) || !is_aligned_ptr(args->ctx->tape_base, 16)) {
    return TC2_ERR_INVALID_ARG;
  }

  Sm120TriAttnWeightPtrs w{};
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
  int eff_tape_mode = 0;
  if (save) {
    if (!args->tape || !args->ctx->tape_base || args->ctx->tape_bytes == 0) return TC2_ERR_INVALID_ARG;
    const uint64_t p_step = align256_u64(T * 128ULL * sizeof(bf));
    const uint64_t kv_bytes = 2ULL * p_step;
    const uint64_t b_bytes = (uint64_t)kH * T * sizeof(bf);
    const uint64_t o_bytes = T * 128ULL * sizeof(bf);
    const uint64_t lse_bytes = (uint64_t)kH * T * sizeof(float);
    const uint64_t st_bytes = T * 2ULL * sizeof(float);
    const auto& sq = args->tape->ta_qkvg[idx];
    const auto& sb = args->tape->ta_bias[idx];
    const auto& so = args->tape->ta_o[idx];
    const auto& sl = args->tape->ta_lse[idx];
    const auto& ss = args->tape->ta_st_in[idx];
    int req_tm = 0;
    bool req_inline_bt = false;
    resolve_onchip_ta_flags(args->reserved, &req_tm, &req_inline_bt);
    // Only enable tape_mode=1/2 (Q+G saved) inside W4-1B (L<=256, ta_qkvg sized for 4x pair).
    if (L <= 256 && req_tm > 0 && sq.bytes >= 4ULL * p_step) {
      eff_tape_mode = req_tm;
    }
    const uint64_t req_qkvg_bytes = (eff_tape_mode > 0) ? (4ULL * p_step) : kv_bytes;
    void* tb_v = args->ctx->tape_base;
    const uint64_t tbytes = args->ctx->tape_bytes;
    if (!slice_valid(tb_v, tbytes, sq, req_qkvg_bytes, true) ||
        !slice_valid(tb_v, tbytes, sb, b_bytes, true) ||
        !slice_valid(tb_v, tbytes, so, o_bytes, true) ||
        !slice_valid(tb_v, tbytes, sl, lse_bytes, true) ||
        !slice_valid(tb_v, tbytes, ss, st_bytes, true)) return TC2_ERR_INVALID_ARG;
    const auto& sbt = args->tape->ln_stats[2 + idx];
    const bool want_inline_bt =
        (L <= 256) && req_inline_bt &&
        ((args->tape->save_mask & TC2_SAVE_LN_STATS) != 0u) &&
        sbt.bytes >= b_bytes;
    if (want_inline_bt && !slice_valid(tb_v, tbytes, sbt, b_bytes, true)) return TC2_ERR_INVALID_ARG;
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
      w.wp_f1, w.bvec_f1, w.wo, w.bo_bf16, /*bias_in_opt=*/nullptr,
      static_cast<bf*>(args->z_out.ptr), stats,
      q_buf, k_buf, v_buf, g_buf, bias_buf, bias_t_buf, o_buf, lse_buf,
      nullptr, nullptr, nullptr, nullptr, args->eps, 0,
      args->keep_u8, args->keep_rate_ptr,
      args->ctx->scratch_ptr, args->ctx->scratch_bytes,
      L, args->ending ? 1 : 0, args->eps, save, args->add_residual != 0,
      /*fwd_mode=*/0, eff_tape_mode,
      static_cast<cudaStream_t>(args->ctx->stream));
  return map_cuda_err(e);
}

TC2_EXPORT Tc2Status tc2_sm120a_triattn_onchip_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != kD) return TC2_ERR_INVALID_ARG;
  const int L = (int)args->dims->L;
  if (L < 64) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->dz_out.dtype != TC2_DTYPE_BF16 ||
      args->dz_in.dtype != TC2_DTYPE_BF16) return TC2_ERR_INVALID_ARG;
  if (args->z_in.ld != kD || args->dz_out.ld != kD || args->dz_in.ld != kD) return TC2_ERR_INVALID_ARG;
  if (!args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr) return TC2_ERR_INVALID_ARG;
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!args->ctx->scratch_ptr || args->ctx->scratch_bytes == 0 || !args->ctx->tape_base || args->ctx->tape_bytes == 0) {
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
  Sm120TriAttnWeightPtrs w{};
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
  const uint64_t p_step = align256_u64(T * 128ULL * sizeof(bf));
  const uint64_t b_bytes = (uint64_t)kH * T * sizeof(bf);
  int req_tm = 0;
  bool req_inline_bt = false;
  resolve_onchip_ta_flags(args->reserved[0], &req_tm, &req_inline_bt);
  const int eff_tape_mode = (L <= 256 && req_tm > 0 && sq.bytes >= 4ULL * p_step) ? req_tm : 0;
  const uint64_t req_qkvg_bytes = (eff_tape_mode > 0) ? (4ULL * p_step) : (2ULL * p_step);
  if (!slice_valid(tb_v, tbytes, sq, req_qkvg_bytes, true) ||
      !slice_valid(tb_v, tbytes, sb, b_bytes, true) ||
      !slice_valid(tb_v, tbytes, so, T * 128ULL * sizeof(bf), true) ||
      !slice_valid(tb_v, tbytes, sl, (uint64_t)kH * T * sizeof(float), true) ||
      !slice_valid(tb_v, tbytes, ss, T * 2ULL * sizeof(float), true)) {
    return TC2_ERR_INVALID_ARG;
  }
  const auto& sbt = args->tape->ln_stats[2 + idx];
  const bool want_inline_bt =
      (L <= 256) && req_inline_bt &&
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
      args->cotangent.add_dz != 0, args->tape->db_atomic != 0,
      eff_tape_mode, /*dq_mode=*/0, /*dkv_mode=*/0,
      static_cast<cudaStream_t>(args->ctx->stream));
  return map_cuda_err(e);
}

}  // extern "C"
