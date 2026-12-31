// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
// Wave 3A-2 Blackwell sm_120a (and sm_80/86/89) TriangleAttention translation unit.
//
// Exports:
//   - tc2_sm120a_triattn_opt_fwd(const Tc2TriAttnFwdArgs* args)
//   - tc2_sm120a_triattn_opt_bwd(const Tc2TriAttnBwdArgs* args)
//   - tc2_sm120a_triattn_opt_warmup(void* stream)
//   - Standalone C-ABI bench/parity entrypoints.
//
// Contract guarantees:
//   - ZERO cudaMalloc / ZERO internal ScratchPool; 100% caller/XLA-owned buffers.
//   - 100% stream-ordered & CUDA-graph capture safe (CMDBUF=1) after warmup().
//   - <= 48 KiB dynamic SMEM per CTA (well within 99 KiB cap on sm_86/89/120a).
//   - Both starting (ending=0) and ending (ending=1), add_residual=0/1,
//     T15 exact keep_u8 fused dropout (0 ULP), SAVE=false (rec0 nosave),
//     optional 8B (mean, rstd) ln_stats_out, ADD_DZ opt-in with alias guard,
//     strict select-based NaN-safe masking, and all-masked zero output.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../../abi/tc2_arch_ops.h"
#include "../../core/afm_cuda_runtime.cuh"
#include "../../core/tc2_trunk_internal.hpp"
#include "../../core/tc2_weight_layout.hpp"
#include "triattn_sm120a_opt.cuh"

namespace {

using tc2_ta_opt::B1OptParams;
using tc2_ta_opt::B3OptParams;
using tc2_ta_opt::DkvCoreParams;
using tc2_ta_opt::DkvOptCfg;
using tc2_ta_opt::DqCoreParams;
using tc2_ta_opt::DqOptCfg;
using tc2_ta_opt::F1OptParams;
using tc2_ta_opt::F3OptParams;
using tc2_ta_opt::FwdCoreParams;
using tc2_ta_opt::FwdOptCfg;
using tc2_ta_opt::Lay;
using tc2_ta_opt::RuntimeCache;
using tc2_ta_opt::Sm120TriAttnWeightPtrs;
using tc2_ta_opt::bf;
using tc2_ta_opt::kB1SmemBytes;
using tc2_ta_opt::kF1SmemBytes;
using tc2_ta_opt::kScl32;
using tc2_ta_opt::kSmScale32;
using tc2_ta_opt::tc2_ta_opt_b1_kernel;
using tc2_ta_opt::tc2_ta_opt_b3_kernel;
using tc2_ta_opt::tc2_ta_opt_bias_transpose_kernel;
using tc2_ta_opt::tc2_ta_opt_db_reduce_kernel;
using tc2_ta_opt::tc2_ta_opt_dkv_fringe16_kernel;
using tc2_ta_opt::tc2_ta_opt_dkv_kernel;
using tc2_ta_opt::tc2_ta_opt_dq_fringe16_kernel;
using tc2_ta_opt::tc2_ta_opt_dq_kernel;
using tc2_ta_opt::tc2_ta_opt_f1_kernel;
using tc2_ta_opt::tc2_ta_opt_f3_kernel;
using tc2_ta_opt::tc2_ta_opt_fwd_fringe16_kernel;
using tc2_ta_opt::tc2_ta_opt_fwd_kernel;
using tc2_ta_opt::unpack_sm120_ta_weights;

static constexpr int kD = 128;
static constexpr int kH = 4;
static constexpr int kDHp = 128;
static constexpr int kRowsDq = 4;
static constexpr int kF3SmemBytes = 128 * 256 + 128 * 4;
static constexpr int kB3SmemBytes = 128 * 256;
static constexpr int kFwdFringe16Smem = 2 * 4 * 4096 + 2 * 1024;              // 34,816 B
static constexpr int kDqFringe16Smem  = 2 * 4 * 4096 + 2 * 1024 + 4 * 16 * 32 * 4;  // 43,008 B
static constexpr int kDkvFringe16Smem = 2 * (4 * (2 * 2048 + 256) + 1024);    // 36,864 B

static inline uint64_t align256_u64(uint64_t x) noexcept {
  return (x + 255ULL) & ~255ULL;
}

static inline bool checked_add_u64(uint64_t* acc, uint64_t add) noexcept {
  if (*acc > UINT64_MAX - add) return false;
  *acc += add;
  return true;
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
    uint64_t bytes = 0;
    if (!checked_mul_u64(count, sizeof(T), &bytes)) {
      *ok = false;
      return nullptr;
    }
    const uint64_t aligned = align256_u64(bytes);
    if (aligned < bytes || off > cap || aligned > cap - off) {
      *ok = false;
      return nullptr;
    }
    T* ptr = reinterpret_cast<T*>(base + off);
    off += aligned;
    return ptr;
  }
};

static inline uint64_t calc_fwd_scratch_bytes(int L, bool need_y, bool need_bias, bool need_o) noexcept {
  if (L < 64 || (L % 8) != 0) return 0;
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  uint64_t need = 0;
  if (need_y) need += align256_u64(T * (uint64_t)(4 * kDHp) * sizeof(bf));
  if (need_bias) need += align256_u64((uint64_t)kH * T * sizeof(bf));
  if (need_o) need += align256_u64(T * (uint64_t)kDHp * sizeof(bf));
  return need;
}

static inline uint64_t calc_bwd_scratch_bytes(int L, bool db_atomic) noexcept {
  if (L < 64 || (L % 8) != 0) return 0;
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  const uint64_t groups = (uint64_t)((L + kRowsDq - 1) / kRowsDq);
  uint64_t need = 0;
  need += align256_u64(T * (uint64_t)(4 * kDHp) * sizeof(bf));   // dqkvg
  need += align256_u64(T * (uint64_t)kDHp * sizeof(bf));         // dov
  need += align256_u64((uint64_t)kH * T * sizeof(float));        // delta
  need += align256_u64((uint64_t)kH * T * sizeof(bf));           // bias_t
  if (db_atomic) {
    need += align256_u64((uint64_t)kH * T * sizeof(float));      // db_f32
  } else {
    need += align256_u64(groups * (uint64_t)kH * T * sizeof(bf));  // dbp
    need += align256_u64((uint64_t)kH * T * sizeof(bf));           // db
  }
  return need;
}

static inline bool slice_valid(const void* base, uint64_t total_bytes, const Tc2TapeSlice& s,
                               uint64_t min_bytes, bool required) noexcept {
  if (s.bytes == 0) return !required;
  if (base == nullptr) return false;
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

template <typename T>
static inline T* slice_ptr(void* base, const Tc2TapeSlice& s) noexcept {
  return (s.bytes == 0 || base == nullptr)
             ? nullptr
             : reinterpret_cast<T*>(static_cast<uint8_t*>(base) + s.offset);
}

static inline int query_sm_count(cudaStream_t stream) noexcept {
  int dev = 0;
  cudaGetDevice(&dev);
  (void)stream;
  return RuntimeCache::sm_count(dev);
}

// -----------------------------------------------------------------------------
// Dispatch helpers (mode=0 auto uses empirically locked PRO 6000 winners!)
// -----------------------------------------------------------------------------

template <bool Q_TAIL, bool K_TAIL>
static cudaError_t launch_fwd_bm64_n2(const FwdCoreParams& fp, int nq, cudaStream_t stream) {
  using G = FwdOptCfg<64, 2, 2, 4, true, false, Q_TAIL, K_TAIL, 1>;
  auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_fwd_kernel<G>, G::SMEM, stream);
  if (e != cudaSuccess) return e;
  tc2_ta_opt_fwd_kernel<G><<<dim3((unsigned)fp.H, (unsigned)nq, (unsigned)((fp.L + 1) / 2)),
                             G::NTHR, G::SMEM, stream>>>(fp);
  return cudaGetLastError();
}

template <bool Q_TAIL, bool K_TAIL>
static cudaError_t launch_fwd_bm64_n3(const FwdCoreParams& fp, int nq, cudaStream_t stream) {
  using G = FwdOptCfg<64, 2, 3, 4, true, false, Q_TAIL, K_TAIL, 1>;
  auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_fwd_kernel<G>, G::SMEM, stream);
  if (e != cudaSuccess) return e;
  tc2_ta_opt_fwd_kernel<G><<<dim3((unsigned)fp.H, (unsigned)nq, (unsigned)((fp.L + 1) / 2)),
                             G::NTHR, G::SMEM, stream>>>(fp);
  return cudaGetLastError();
}

template <bool Q_TAIL, bool K_TAIL>
static cudaError_t launch_fwd_bm128_n4(const FwdCoreParams& fp, int nq128, cudaStream_t stream) {
  using G = FwdOptCfg<128, 2, 4, 2, false, false, Q_TAIL, K_TAIL, 1>;
  auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_fwd_kernel<G>, G::SMEM, stream);
  if (e != cudaSuccess) return e;
  tc2_ta_opt_fwd_kernel<G><<<dim3((unsigned)fp.H, (unsigned)nq128, (unsigned)((fp.L + 1) / 2)),
                             G::NTHR, G::SMEM, stream>>>(fp);
  return cudaGetLastError();
}

// fwd_mode: 0=auto, 1=bm64_n2_no_fringe, 2=bm64_n2_fringe16, 3=bm64_n3_no_fringe, 4=bm128_n4_sw1
static cudaError_t dispatch_opt_fwd_core(const FwdCoreParams& fp, int fwd_mode, cudaStream_t stream) {
  const int L = fp.L;
  const int rem64 = L % 64;
  const bool kt = (L % 32) != 0;
  const int nq64 = (L + 63) / 64;
  const int nq128 = (L + 127) / 128;

  if (fwd_mode == 0) {
    if (rem64 == 0) {
      return (L <= 384) ? launch_fwd_bm64_n2<false, false>(fp, nq64, stream)
                        : launch_fwd_bm64_n3<false, false>(fp, nq64, stream);
    }
    // Single-launch 0-spill BM=64 N=3 MINB=4 QREG=true SWZ=1 (4 CTAs/SM = 33.3% occ,
    // 4x L2 y reuse across heads; beats BM=128 N=4 by up to 9.8% at L=624, and beats/ties
    // fringe16<true> on L=200/208 with 0 B spills; fringe16<true> stays in fwd_mode=2).
    return kt ? launch_fwd_bm64_n3<true, true>(fp, nq64, stream)
              : launch_fwd_bm64_n3<true, false>(fp, nq64, stream);
  }
  if (fwd_mode == 1) {
    if (rem64 == 0 && !kt) return launch_fwd_bm64_n2<false, false>(fp, nq64, stream);
    if (!kt) return launch_fwd_bm64_n2<true, false>(fp, nq64, stream);
    return launch_fwd_bm64_n2<true, true>(fp, nq64, stream);
  }
  if (fwd_mode == 2 && rem64 > 0 && rem64 <= 16) {
    const int nfull = L / 64;
    auto e = kt ? launch_fwd_bm64_n3<false, true>(fp, nfull, stream)
                : launch_fwd_bm64_n2<false, false>(fp, nfull, stream);
    if (e != cudaSuccess) return e;
    FwdCoreParams ff = fp;
    ff.qt_off = nfull * 64;
    if (kt) {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_fwd_fringe16_kernel<true, 2, 4>,
                                 kFwdFringe16Smem, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_fwd_fringe16_kernel<true, 2, 4><<<
          dim3(1u, (unsigned)((L + 3) / 4), (unsigned)fp.H), 128, kFwdFringe16Smem, stream>>>(ff);
    } else {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_fwd_fringe16_kernel<false, 2, 4>,
                                 kFwdFringe16Smem, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_fwd_fringe16_kernel<false, 2, 4><<<
          dim3(1u, (unsigned)((L + 3) / 4), (unsigned)fp.H), 128, kFwdFringe16Smem, stream>>>(ff);
    }
    return cudaGetLastError();
  }
  if (fwd_mode == 3) {
    if (rem64 == 0 && !kt) return launch_fwd_bm64_n3<false, false>(fp, nq64, stream);
    if (!kt) return launch_fwd_bm64_n3<true, false>(fp, nq64, stream);
    return launch_fwd_bm64_n3<true, true>(fp, nq64, stream);
  }
  if (fwd_mode == 4) {
    const bool qt128 = (L % 128) != 0;
    if (!qt128 && !kt) return launch_fwd_bm128_n4<false, false>(fp, nq128, stream);
    if (!kt) return launch_fwd_bm128_n4<true, false>(fp, nq128, stream);
    return launch_fwd_bm128_n4<true, true>(fp, nq128, stream);
  }
  return cudaErrorInvalidValue;
}

template <bool DB_ATOMIC, bool Q_TAIL, bool K_TAIL>
static cudaError_t launch_dq_r4_redv2_sw1(const DqCoreParams& dp, int nq, cudaStream_t stream) {
  constexpr bool USE_RED = DB_ATOMIC;
  constexpr int SWZ = DB_ATOMIC ? 1 : 0;
  using G = DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, DB_ATOMIC, USE_RED, false, Q_TAIL, K_TAIL, SWZ>;
  auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dq_kernel<G>, G::SMEM, stream);
  if (e != cudaSuccess) return e;
  const int ng = (dp.L + kRowsDq - 1) / kRowsDq;
  dim3 grid = (SWZ == 1) ? dim3((unsigned)dp.H, (unsigned)nq, (unsigned)ng)
                         : dim3((unsigned)nq, (unsigned)ng, (unsigned)dp.H);
  tc2_ta_opt_dq_kernel<G><<<grid, G::NTHR, G::SMEM, stream>>>(dp);
  return cudaGetLastError();
}

// dq_mode: 0=auto, 1=r4_nw4_no_fringe, 2=r4_nw4_fringe16, 3=r4_nw8_qdr_dbr
static cudaError_t dispatch_opt_dq_core(
    const DqCoreParams& dp, bool db_atomic, int dq_mode, cudaStream_t stream) {
  const int L = dp.L;
  const int rem64 = L % 64;
  const bool qt = rem64 != 0;
  const bool kt = (L % 32) != 0;
  const int nq = (L + 63) / 64;
  const int ng = (L + kRowsDq - 1) / kRowsDq;

  if (!db_atomic) {
    if (!qt && !kt) return launch_dq_r4_redv2_sw1<false, false, false>(dp, nq, stream);
    if (!kt) return launch_dq_r4_redv2_sw1<false, true, false>(dp, nq, stream);
    return launch_dq_r4_redv2_sw1<false, true, true>(dp, nq, stream);
  }

  if (dq_mode == 0) {
    if (!qt && !kt) return launch_dq_r4_redv2_sw1<true, false, false>(dp, nq, stream);
    if (rem64 > 8 && rem64 <= 16 && L <= 256) {
      // e.g. L=208: predicate-free Q interior + skinny BM=16 4-row SMEM-reduced fringe
      // (-1.06 us vs no-fringe, 0 B spills; L=200 rem64=8 stays on single-launch path).
      const int nfull = L / 64;
      auto e = kt ? launch_dq_r4_redv2_sw1<true, false, true>(dp, nfull, stream)
                  : launch_dq_r4_redv2_sw1<true, false, false>(dp, nfull, stream);
      if (e != cudaSuccess) return e;
      DqCoreParams df = dp;
      df.qt_off = nfull * 64;
      if (kt) {
        e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dq_fringe16_kernel<true, true, true, 2>,
                                   kDqFringe16Smem, stream);
        if (e != cudaSuccess) return e;
        tc2_ta_opt_dq_fringe16_kernel<true, true, true, 2><<<
            dim3(1u, (unsigned)ng, (unsigned)dp.H), 128, kDqFringe16Smem, stream>>>(df);
      } else {
        e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dq_fringe16_kernel<false, true, true, 2>,
                                   kDqFringe16Smem, stream);
        if (e != cudaSuccess) return e;
        tc2_ta_opt_dq_fringe16_kernel<false, true, true, 2><<<
            dim3(1u, (unsigned)ng, (unsigned)dp.H), 128, kDqFringe16Smem, stream>>>(df);
      }
      return cudaGetLastError();
    }
    return kt ? launch_dq_r4_redv2_sw1<true, true, true>(dp, nq, stream)
              : launch_dq_r4_redv2_sw1<true, true, false>(dp, nq, stream);
  }
  if (dq_mode == 1) {
    if (!qt && !kt) return launch_dq_r4_redv2_sw1<true, false, false>(dp, nq, stream);
    if (!kt) return launch_dq_r4_redv2_sw1<true, true, false>(dp, nq, stream);
    return launch_dq_r4_redv2_sw1<true, true, true>(dp, nq, stream);
  }
  if (dq_mode == 2 && qt && rem64 <= 16) {
    const int nfull = L / 64;
    auto e = kt ? launch_dq_r4_redv2_sw1<true, false, true>(dp, nfull, stream)
                : launch_dq_r4_redv2_sw1<true, false, false>(dp, nfull, stream);
    if (e != cudaSuccess) return e;
    DqCoreParams df = dp;
    df.qt_off = nfull * 64;
    if (kt) {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dq_fringe16_kernel<true, true, true, 2>,
                                 kDqFringe16Smem, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_dq_fringe16_kernel<true, true, true, 2><<<
          dim3(1u, (unsigned)ng, (unsigned)dp.H), 128, kDqFringe16Smem, stream>>>(df);
    } else {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dq_fringe16_kernel<false, true, true, 2>,
                                 kDqFringe16Smem, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_dq_fringe16_kernel<false, true, true, 2><<<
          dim3(1u, (unsigned)ng, (unsigned)dp.H), 128, kDqFringe16Smem, stream>>>(df);
    }
    return cudaGetLastError();
  }
  if (dq_mode == 3) {
    if (!qt && !kt) {
      using G = DqOptCfg<64, 4, 8, 2, 2, true, true, true, false, true, true, true, false, false, 1>;
      auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dq_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_dq_kernel<G><<<dim3((unsigned)dp.H, (unsigned)nq, (unsigned)ng), G::NTHR, G::SMEM, stream>>>(dp);
      return cudaGetLastError();
    }
    if (!kt) {
      using G = DqOptCfg<64, 4, 8, 2, 2, true, true, true, false, true, true, true, true, false, 1>;
      auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dq_kernel<G>, G::SMEM, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_dq_kernel<G><<<dim3((unsigned)dp.H, (unsigned)nq, (unsigned)ng), G::NTHR, G::SMEM, stream>>>(dp);
      return cudaGetLastError();
    }
    using G = DqOptCfg<64, 4, 8, 2, 2, true, true, true, false, true, true, true, true, true, 1>;
    auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dq_kernel<G>, G::SMEM, stream);
    if (e != cudaSuccess) return e;
    tc2_ta_opt_dq_kernel<G><<<dim3((unsigned)dp.H, (unsigned)nq, (unsigned)ng), G::NTHR, G::SMEM, stream>>>(dp);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

template <bool Q_TAIL, bool K_TAIL>
static cudaError_t launch_dkv_bm64_alias_sw1(const DkvCoreParams& kp, int nk, cudaStream_t stream) {
  using G = DkvOptCfg<64, 2, 4, true, false, false, Q_TAIL, K_TAIL, 1>;
  auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dkv_kernel<G>, G::SMEM, stream);
  if (e != cudaSuccess) return e;
  tc2_ta_opt_dkv_kernel<G><<<dim3((unsigned)kp.H, (unsigned)nk, (unsigned)kp.L), G::NTHR, G::SMEM, stream>>>(kp);
  return cudaGetLastError();
}

template <bool Q_TAIL, bool K_TAIL>
static cudaError_t launch_dkv_bm128_sw1(const DkvCoreParams& kp, int nk128, cudaStream_t stream) {
  using G = DkvOptCfg<128, 2, 2, false, false, false, Q_TAIL, K_TAIL, 1>;
  auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dkv_kernel<G>, G::SMEM, stream);
  if (e != cudaSuccess) return e;
  tc2_ta_opt_dkv_kernel<G><<<dim3((unsigned)kp.H, (unsigned)nk128, (unsigned)kp.L), G::NTHR, G::SMEM, stream>>>(kp);
  return cudaGetLastError();
}

// dkv_mode: 0=auto, 1=bm64_alias_no_fringe, 2=bm64_alias_fringe16, 3=bm128_sw1
static cudaError_t dispatch_opt_dkv_core(const DkvCoreParams& kp, int dkv_mode, cudaStream_t stream) {
  const int L = kp.L;
  const int rem64 = L % 64;
  const bool qt = rem64 != 0;
  const bool kt = (L % 32) != 0;
  const int nk64 = (L + 63) / 64;
  const int nk128 = (L + 127) / 128;

  if (dkv_mode == 0) {
    if (L <= 512) {
      if (!qt && !kt) return launch_dkv_bm64_alias_sw1<false, false>(kp, nk64, stream);
      // Single-launch 128r 0B BM=64 ALIAS wins L=200 (-2.08 us) and ties L=208;
      // tail-aware fringe16<true> remains wired & fixed in dkv_mode=2.
      return kt ? launch_dkv_bm64_alias_sw1<true, true>(kp, nk64, stream)
                : launch_dkv_bm64_alias_sw1<true, false>(kp, nk64, stream);
    }
    const bool qt128 = (L % 128) != 0;
    if (!qt128 && !kt) return launch_dkv_bm128_sw1<false, false>(kp, nk128, stream);
    return kt ? launch_dkv_bm128_sw1<true, true>(kp, nk128, stream)
              : launch_dkv_bm128_sw1<true, false>(kp, nk128, stream);
  }
  if (dkv_mode == 1) {
    if (!qt && !kt) return launch_dkv_bm64_alias_sw1<false, false>(kp, nk64, stream);
    if (!kt) return launch_dkv_bm64_alias_sw1<true, false>(kp, nk64, stream);
    return launch_dkv_bm64_alias_sw1<true, true>(kp, nk64, stream);
  }
  if (dkv_mode == 2 && qt && rem64 <= 16) {
    const int nfull = L / 64;
    auto e = kt ? launch_dkv_bm64_alias_sw1<true, false>(kp, nfull, stream)
                : launch_dkv_bm64_alias_sw1<false, false>(kp, nfull, stream);
    if (e != cudaSuccess) return e;
    DkvCoreParams kf = kp;
    kf.kt_off = nfull * 64;
    if (kt) {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dkv_fringe16_kernel<true, 2>,
                                 kDkvFringe16Smem, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_dkv_fringe16_kernel<true, 2><<<
          dim3(1u, (unsigned)((L + 3) / 4), (unsigned)kp.H), 128, kDkvFringe16Smem, stream>>>(kf);
    } else {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_dkv_fringe16_kernel<false, 2>,
                                 kDkvFringe16Smem, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_dkv_fringe16_kernel<false, 2><<<
          dim3(1u, (unsigned)((L + 3) / 4), (unsigned)kp.H), 128, kDkvFringe16Smem, stream>>>(kf);
    }
    return cudaGetLastError();
  }
  if (dkv_mode == 3) {
    const bool qt128 = (L % 128) != 0;
    if (!qt128 && !kt) return launch_dkv_bm128_sw1<false, false>(kp, nk128, stream);
    if (!kt) return launch_dkv_bm128_sw1<true, false>(kp, nk128, stream);
    return launch_dkv_bm128_sw1<true, true>(kp, nk128, stream);
  }
  return cudaErrorInvalidValue;
}

static cudaError_t launch_full_fwd(
    const bf* x, const uint8_t* key_mask, const uint8_t* row_valid,
    const bf* wp_f1, const float* bvec_f1, const bf* wo, const bf* bo,
    bf* out, float* stats, float* ln_stats_out, bf* y, bf* bias, bf* o, float* lse,
    int L, int transposed, float eps, bool save_for_bwd, bool add_res,
    const uint8_t* keep_u8, const float* kr_ptr,
    int fwd_mode, cudaStream_t stream) {
  if (L < 64 || (L % 8) != 0) return cudaErrorInvalidValue;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return cudaErrorInvalidValue;
  if (!x || !wp_f1 || !bvec_f1 || !wo || !out || !y || !bias || !o) return cudaErrorInvalidValue;
  const size_t T = (size_t)L * (size_t)L;
  const int nsm = query_sm_count(stream);

  // 1) F1 fused front (LN + QKVGB + any_live + bias planes)
  F1OptParams f1p{};
  f1p.x = x;
  f1p.wp_f1 = wp_f1;
  f1p.bvec_f1 = bvec_f1;
  f1p.mask = key_mask;
  f1p.y = y;
  f1p.bias = bias;
  f1p.stats = save_for_bwd ? stats : nullptr;
  f1p.ln_stats_out = ln_stats_out;
  f1p.T = T;
  f1p.L = L;
  f1p.transposed = transposed;
  f1p.eps = eps;
  {
    constexpr size_t TOK_PER_CTA = 8u * 16u;
    const unsigned grid_f1 = (unsigned)((T + TOK_PER_CTA - 1) / TOK_PER_CTA);
    auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_f1_kernel<1, 2>, kF1SmemBytes, stream);
    if (e != cudaSuccess) return e;
    tc2_ta_opt_f1_kernel<1, 2><<<grid_f1, 256, kF1SmemBytes, stream>>>(f1p);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }

  // 2) Attention forward core
  Lay ly{4 * kDHp, (long long)L * (4 * kDHp), (long long)T * (4 * kDHp), 32};
  Lay lo{kDHp, (long long)L * kDHp, (long long)T * kDHp, 32};
  FwdCoreParams fp{};
  fp.q = y; fp.k = y + kDHp; fp.v = y + 2 * kDHp;
  fp.bias = bias;
  fp.out = o;
  fp.lse = save_for_bwd ? lse : nullptr;
  fp.lq = ly; fp.lk = ly; fp.lv = ly; fp.lo = lo;
  fp.L = L; fp.H = kH;
  fp.scl = kScl32;
  fp.qt_off = 0;
  auto e = dispatch_opt_fwd_core(fp, fwd_mode, stream);
  if (e != cudaSuccess) return e;

  // 3) F3 fused back (gate + Wo + bo + optional dropout + optional residual + optional transpose)
  F3OptParams f3p{};
  f3p.o = o; f3p.g = y + 3 * kDHp; f3p.wo = wo; f3p.bo = bo;
  f3p.res = add_res ? x : nullptr;
  f3p.row_valid = row_valid;
  f3p.out = out;
  f3p.ldg = 4 * kDHp;
  f3p.ntile = T / 16u;
  f3p.L = L;
  f3p.transposed = transposed;
  f3p.keep_u8 = keep_u8;
  f3p.kr_ptr = kr_ptr;
  if (L <= 384) {
    const unsigned grid_f3 = (unsigned)std::min<size_t>((f3p.ntile + 3) / 4, (size_t)nsm * 16);
    if (keep_u8 != nullptr) {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_f3_kernel<4, 2, true>, kF3SmemBytes, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_f3_kernel<4, 2, true><<<grid_f3, 128, kF3SmemBytes, stream>>>(f3p);
    } else {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_f3_kernel<4, 2, false>, kF3SmemBytes, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_f3_kernel<4, 2, false><<<grid_f3, 128, kF3SmemBytes, stream>>>(f3p);
    }
  } else {
    const unsigned grid_f3 = (unsigned)std::min<size_t>((f3p.ntile + 7) / 8, (size_t)nsm * 8);
    if (keep_u8 != nullptr) {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_f3_kernel<8, 2, true>, kF3SmemBytes, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_f3_kernel<8, 2, true><<<grid_f3, 256, kF3SmemBytes, stream>>>(f3p);
    } else {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_f3_kernel<8, 2, false>, kF3SmemBytes, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_f3_kernel<8, 2, false><<<grid_f3, 256, kF3SmemBytes, stream>>>(f3p);
    }
  }
  return cudaGetLastError();
}

static cudaError_t launch_full_bwd(
    const bf* x, const bf* dout, const uint8_t* row_valid,
    const bf* wp_b1, const bf* wb, const bf* wo, const float* gamma,
    const bf* y, const bf* bias, const bf* o, const float* lse, const float* stats,
    bf* dpair, void* scratch_ptr, uint64_t scratch_bytes,
    int L, int transposed, bool add_res, bool add_dz, bool db_atomic,
    const uint8_t* keep_u8, const float* kr_ptr,
    int dq_mode, int dkv_mode, cudaStream_t stream) {
  if (L < 64 || (L % 8) != 0) return cudaErrorInvalidValue;
  if ((keep_u8 == nullptr) != (kr_ptr == nullptr)) return cudaErrorInvalidValue;
  if (!x || !dout || !wp_b1 || !wb || !wo || !gamma || !y || !bias || !o || !lse || !stats || !dpair || !scratch_ptr) {
    return cudaErrorInvalidValue;
  }
  const size_t T = (size_t)L * (size_t)L;
  const int nsm = query_sm_count(stream);
  const size_t groups = (size_t)((L + kRowsDq - 1) / kRowsDq);

  BumpAlloc arena{static_cast<uint8_t*>(scratch_ptr), scratch_bytes, 0};
  bool ok = true;
  bf* dqkvg = arena.take<bf>(T * (uint64_t)(4 * kDHp), &ok);
  bf* dov = arena.take<bf>(T * (uint64_t)kDHp, &ok);
  float* delta = arena.take<float>((uint64_t)kH * T, &ok);
  bf* bias_t = arena.take<bf>((uint64_t)kH * T, &ok);
  float* db_f32 = db_atomic ? arena.take<float>((uint64_t)kH * T, &ok) : nullptr;
  bf* dbp = db_atomic ? nullptr : arena.take<bf>((uint64_t)groups * (uint64_t)kH * T, &ok);
  bf* db = db_atomic ? nullptr : arena.take<bf>((uint64_t)kH * T, &ok);
  if (!ok) return cudaErrorMemoryAllocation;

  // 1) B3 fused back-front (optional dropout + dout @ wo^T + gate bwd + delta)
  B3OptParams b3p{};
  b3p.dout = dout; b3p.o = o; b3p.g = y + 3 * kDHp; b3p.wo = wo;
  b3p.row_valid = row_valid;
  b3p.dov = dov; b3p.dg = dqkvg + 3 * kDHp; b3p.delta = delta;
  b3p.ldg = 4 * kDHp; b3p.lddg = 4 * kDHp;
  b3p.ntile = T / 16u; b3p.L = L; b3p.transposed = transposed;
  b3p.keep_u8 = keep_u8; b3p.kr_ptr = kr_ptr;
  {
    const unsigned grid_b3 = (unsigned)std::min<size_t>((b3p.ntile + 3) / 4, (size_t)nsm * 16);
    auto e = RuntimeCache::set_smem((const void*)tc2_ta_opt_b3_kernel<4>, kB3SmemBytes, stream);
    if (e != cudaSuccess) return e;
    tc2_ta_opt_b3_kernel<4><<<grid_b3, 128, kB3SmemBytes, stream>>>(b3p);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }

  Lay ly{4 * kDHp, (long long)L * (4 * kDHp), (long long)T * (4 * kDHp), 32};
  Lay lo{kDHp, (long long)L * kDHp, (long long)T * kDHp, 32};

  // 2) dQ + dB
  if (db_atomic) {
    auto e = cudaMemsetAsync(db_f32, 0, (size_t)kH * T * sizeof(float), stream);
    if (e != cudaSuccess) return e;
  }
  DqCoreParams dqp{};
  dqp.q = y; dqp.k = y + kDHp; dqp.v = y + 2 * kDHp;
  dqp.dov = dov; dqp.bias = bias;
  dqp.lse = lse; dqp.delta = delta;
  dqp.dq = dqkvg; dqp.dbp = dbp; dqp.db_f32 = db_f32;
  dqp.lq = ly; dqp.lk = ly; dqp.lv = ly; dqp.ld = lo; dqp.ldq = ly;
  dqp.L = L; dqp.H = kH; dqp.ZH = kH;
  dqp.scl = kScl32; dqp.sm_scale = kSmScale32; dqp.qt_off = 0;
  auto e = dispatch_opt_dq_core(dqp, db_atomic, dq_mode, stream);
  if (e != cudaSuccess) return e;

  if (!db_atomic) {
    const long long plane8 = ((long long)kH * (long long)T) / 8;
    tc2_ta_opt_db_reduce_kernel<<<(unsigned)((plane8 + 255) / 256), 256, 0, stream>>>(
        dbp, db, (int)groups, plane8);
    e = cudaGetLastError();
    if (e != cudaSuccess) return e;
  }

  // 3) Bias transpose
  const dim3 bt_grid((unsigned)((L + 31) / 32), (unsigned)((L + 31) / 32), (unsigned)kH);
  if ((L % 32) == 0) {
    tc2_ta_opt_bias_transpose_kernel<true><<<bt_grid, 256, 0, stream>>>(bias, bias_t, L);
  } else {
    tc2_ta_opt_bias_transpose_kernel<false><<<bt_grid, 256, 0, stream>>>(bias, bias_t, L);
  }
  e = cudaGetLastError();
  if (e != cudaSuccess) return e;

  // 4) dK / dV
  DkvCoreParams kp{};
  kp.q = y; kp.k = y + kDHp; kp.v = y + 2 * kDHp;
  kp.dov = dov; kp.bias_t = bias_t;
  kp.lse = lse; kp.delta = delta;
  kp.dk = dqkvg + kDHp; kp.dv = dqkvg + 2 * kDHp;
  kp.lq = ly; kp.lk = ly; kp.lv = ly; kp.ld = lo; kp.ldk = ly; kp.ldv = ly;
  kp.L = L; kp.H = kH;
  kp.scl = kScl32; kp.sm_scale = kSmScale32; kp.kt_off = 0;
  e = dispatch_opt_dkv_core(kp, dkv_mode, stream);
  if (e != cudaSuccess) return e;

  // 5) B1 fused epilogue (dqkvg @ wp_b1 + db @ wb -> LN_bwd + optional residual + optional add_dz)
  B1OptParams b1p{};
  b1p.row_valid = row_valid;
  b1p.dqkvg = dqkvg; b1p.wp_b1 = wp_b1;
  b1p.db_bf16 = db; b1p.db_f32 = db_f32;
  b1p.wb = wb; b1p.x = x; b1p.stats = stats;
  b1p.dout_res = add_res ? dout : nullptr;
  b1p.gamma = gamma; b1p.dpair = dpair;
  b1p.ntile = T / 16u; b1p.L = L; b1p.transposed = transposed;
  b1p.add_dz = add_dz ? 1 : 0;
  const unsigned grid_b1 = (unsigned)((b1p.ntile + 7) / 8);
  if (db_atomic) {
    if (add_dz) {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_b1_kernel<8, true, true>, kB1SmemBytes, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_b1_kernel<8, true, true><<<grid_b1, 256, kB1SmemBytes, stream>>>(b1p);
    } else {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_b1_kernel<8, true, false>, kB1SmemBytes, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_b1_kernel<8, true, false><<<grid_b1, 256, kB1SmemBytes, stream>>>(b1p);
    }
  } else {
    if (add_dz) {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_b1_kernel<8, false, true>, kB1SmemBytes, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_b1_kernel<8, false, true><<<grid_b1, 256, kB1SmemBytes, stream>>>(b1p);
    } else {
      e = RuntimeCache::set_smem((const void*)tc2_ta_opt_b1_kernel<8, false, false>, kB1SmemBytes, stream);
      if (e != cudaSuccess) return e;
      tc2_ta_opt_b1_kernel<8, false, false><<<grid_b1, 256, kB1SmemBytes, stream>>>(b1p);
    }
  }
  return cudaGetLastError();
}

static inline Tc2Status map_cuda_err(cudaError_t e) noexcept {
  if (e == cudaSuccess) return TC2_OK;
  if (e == cudaErrorInvalidValue) return TC2_ERR_INVALID_ARG;
  if (e == cudaErrorMemoryAllocation) return TC2_ERR_OOM;
  return TC2_ERR_CUDA;
}

static inline bool is_aligned_16(const void* p) noexcept {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

static inline bool is_aligned_8_or_null(const void* p) noexcept {
  return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL;
}

static inline bool is_aligned_4_or_null(const void* p) noexcept {
  return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 3ULL) == 0ULL;
}

static inline bool pad_slice_ok(
    const Tc2ExecContext* ctx, const Tc2TapeSlice& s,
    const void* scratch_ptr, uint64_t scratch_used) noexcept {
  if (s.bytes == 0ULL) return true;
  if (!ctx || !ctx->tape_base) return false;
  if (s.offset > ctx->tape_bytes || s.bytes > ctx->tape_bytes - s.offset) return false;
  const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->tape_base);
  if (s.offset > UINTPTR_MAX - base) return false;
  const void* ptr = static_cast<const uint8_t*>(ctx->tape_base) + s.offset;
  return !ranges_overlap(scratch_ptr, scratch_used, ptr, s.bytes);
}

static inline bool pad_weights_ok(
    const Tc2ExecContext* ctx, const Tc2SublayerWeightDesc* w,
    const void* scratch_ptr, uint64_t scratch_used) noexcept {
  if (!ctx || !ctx->weight_slab_base || !w || w->bytes == 0ULL) return true;
  const uint64_t k_min = tc2::trunk::TriAttnSm80Layout::kTotalBytes;
  const uint64_t w_bytes = (w->bytes > k_min) ? w->bytes : k_min;
  const uintptr_t base = reinterpret_cast<uintptr_t>(ctx->weight_slab_base);
  if (w->offset > UINTPTR_MAX - base) return false;
  const void* ptr = static_cast<const uint8_t*>(ctx->weight_slab_base) + w->offset;
  return !ranges_overlap(scratch_ptr, scratch_used, ptr, w_bytes);
}

__global__ void __launch_bounds__(256) ta_pad_pair_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lp) {
  constexpr size_t D = 128u;
  const size_t total = static_cast<size_t>(Lp) * static_cast<size_t>(Lp);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256u) {
    const size_t i = idx / static_cast<size_t>(Lp);
    const size_t j = idx - i * static_cast<size_t>(Lp);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * D);
    if (i < static_cast<size_t>(L) && j < static_cast<size_t>(L)) {
      const uint4* sp = reinterpret_cast<const uint4*>(
          src + (i * static_cast<size_t>(L) + j) * D);
#pragma unroll
      for (size_t c = 0; c < D / 8u; ++c) dp[c] = sp[c];
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (size_t c = 0; c < D / 8u; ++c) dp[c] = z;
    }
  }
}

__global__ void __launch_bounds__(256) ta_unpad_pair_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, int L, int Lp) {
  constexpr size_t D = 128u;
  const size_t total = static_cast<size_t>(L) * static_cast<size_t>(L);
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
       idx < total; idx += static_cast<size_t>(gridDim.x) * 256u) {
    const size_t i = idx / static_cast<size_t>(L);
    const size_t j = idx - i * static_cast<size_t>(L);
    const uint4* sp = reinterpret_cast<const uint4*>(
        src + (i * static_cast<size_t>(Lp) + j) * D);
    uint4* dp = reinterpret_cast<uint4*>(dst + idx * D);
#pragma unroll
    for (size_t c = 0; c < D / 8u; ++c) dp[c] = sp[c];
  }
}

__global__ void ta_pad_mask_keep_kernel(
    const uint8_t* __restrict__ mask_in, uint8_t* __restrict__ mask_out,
    const uint8_t* __restrict__ keep_in, uint8_t* __restrict__ keep_out,
    int L, int Lp) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < Lp) {
    mask_out[i] = (i < L) ? (mask_in ? mask_in[i] : 1u) : 0u;
    if (keep_out) {
      for (int c = 0; c < 128; ++c) {
        const size_t off = static_cast<size_t>(i) * 128u + static_cast<size_t>(c);
        keep_out[off] = (i < L && keep_in) ? keep_in[off] : 0u;
      }
    }
  }
}

}  // namespace

extern "C" {

// Pre-configure dynamic SMEM attributes for all active kernels so CUDA Graph
// capture (CMDBUF=1) never calls cudaFuncSetAttribute during capture.
TC2_EXPORT int tc2_sm120a_triattn_opt_warmup(void* stream_v) {
  cudaStream_t s = static_cast<cudaStream_t>(stream_v);
  auto check = [&](const void* fn, int bytes) -> cudaError_t {
    return RuntimeCache::set_smem(fn, bytes, s);
  };
  cudaError_t e = cudaSuccess;
  if ((e = check((const void*)tc2_ta_opt_f1_kernel<1, 2>, kF1SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_f3_kernel<4, 2, false>, kF3SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_f3_kernel<4, 2, true>, kF3SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_f3_kernel<8, 2, false>, kF3SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_f3_kernel<8, 2, true>, kF3SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_b3_kernel<4>, kB3SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_b1_kernel<8, true, false>, kB1SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_b1_kernel<8, true, true>, kB1SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_b1_kernel<8, false, false>, kB1SmemBytes)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_b1_kernel<8, false, true>, kB1SmemBytes)) != cudaSuccess) return (int)e;

  // Fwd cores
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<64, 2, 2, 4, true, false, false, false, 1>>, FwdOptCfg<64, 2, 2, 4, true, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<64, 2, 2, 4, true, false, true, false, 1>>, FwdOptCfg<64, 2, 2, 4, true, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<64, 2, 2, 4, true, false, true, true, 1>>, FwdOptCfg<64, 2, 2, 4, true, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<64, 2, 3, 4, true, false, false, false, 1>>, FwdOptCfg<64, 2, 3, 4, true, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<64, 2, 3, 4, true, false, false, true, 1>>, FwdOptCfg<64, 2, 3, 4, true, false, false, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<64, 2, 3, 4, true, false, true, false, 1>>, FwdOptCfg<64, 2, 3, 4, true, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<64, 2, 3, 4, true, false, true, true, 1>>, FwdOptCfg<64, 2, 3, 4, true, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<128, 2, 4, 2, false, false, false, false, 1>>, FwdOptCfg<128, 2, 4, 2, false, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<128, 2, 4, 2, false, false, true, false, 1>>, FwdOptCfg<128, 2, 4, 2, false, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_kernel<FwdOptCfg<128, 2, 4, 2, false, false, true, true, 1>>, FwdOptCfg<128, 2, 4, 2, false, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_fringe16_kernel<false, 2, 4>, kFwdFringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_fwd_fringe16_kernel<true, 2, 4>, kFwdFringe16Smem)) != cudaSuccess) return (int)e;

  // dQ cores
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, false, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, true, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, false, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, false, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, true, 1>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, true, true, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, false, false, 0>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, false, false, 0>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, false, 0>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, false, 0>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, true, 0>>, DqOptCfg<64, 4, 4, 2, 2, false, false, false, false, false, false, false, true, true, 0>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 8, 2, 2, true, true, true, false, true, true, true, false, false, 1>>, DqOptCfg<64, 4, 8, 2, 2, true, true, true, false, true, true, true, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 8, 2, 2, true, true, true, false, true, true, true, true, false, 1>>, DqOptCfg<64, 4, 8, 2, 2, true, true, true, false, true, true, true, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_kernel<DqOptCfg<64, 4, 8, 2, 2, true, true, true, false, true, true, true, true, true, 1>>, DqOptCfg<64, 4, 8, 2, 2, true, true, true, false, true, true, true, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_fringe16_kernel<false, true, true, 2>, kDqFringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dq_fringe16_kernel<true, true, true, 2>, kDqFringe16Smem)) != cudaSuccess) return (int)e;

  // dKV cores
  if ((e = check((const void*)tc2_ta_opt_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, false, false, false, 1>>, DkvOptCfg<64, 2, 4, true, false, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, false, true, false, 1>>, DkvOptCfg<64, 2, 4, true, false, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dkv_kernel<DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>>, DkvOptCfg<64, 2, 4, true, false, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dkv_kernel<DkvOptCfg<128, 2, 2, false, false, false, false, false, 1>>, DkvOptCfg<128, 2, 2, false, false, false, false, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dkv_kernel<DkvOptCfg<128, 2, 2, false, false, false, true, false, 1>>, DkvOptCfg<128, 2, 2, false, false, false, true, false, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dkv_kernel<DkvOptCfg<128, 2, 2, false, false, false, true, true, 1>>, DkvOptCfg<128, 2, 2, false, false, false, true, true, 1>::SMEM)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dkv_fringe16_kernel<false, 2>, kDkvFringe16Smem)) != cudaSuccess) return (int)e;
  if ((e = check((const void*)tc2_ta_opt_dkv_fringe16_kernel<true, 2>, kDkvFringe16Smem)) != cudaSuccess) return (int)e;
  return 0;
}

// -----------------------------------------------------------------------------
// Official Wave 3 Tc2ArchOps entrypoints
// -----------------------------------------------------------------------------
TC2_EXPORT Tc2Status tc2_sm120a_triattn_opt_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != kD) return TC2_ERR_INVALID_ARG;
  const int L = (int)args->dims->L;
  if (L < 64 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->z_out.dtype != TC2_DTYPE_BF16) return TC2_ERR_INVALID_ARG;
  if (args->z_in.ld != kD || args->z_out.ld != kD) return TC2_ERR_INVALID_ARG;
  if (!args->z_in.ptr || !args->z_out.ptr) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_16(args->z_in.ptr) || !is_aligned_16(args->z_out.ptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_8_or_null(args->keep_u8) || !is_aligned_4_or_null(args->keep_rate_ptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t T = (uint64_t)L * (uint64_t)L;
  if (args->z_in.rows < T || args->z_out.rows < T) return TC2_ERR_INVALID_ARG;

  Sm120TriAttnWeightPtrs w{};
  if (!unpack_sm120_ta_weights(args->ctx->weight_slab_base, args->weights, &w)) {
    return TC2_ERR_INVALID_ARG;
  }

  const int idx = args->ending ? 1 : 0;
  const bool save = args->save_for_bwd != 0;
  if (args->ln_stats_out.valid != 0) {
    // Post-F3-output LN stats epilogue belongs to W3B-2; never emit stale pre-attention stats.
    return TC2_ERR_INVALID_ARG;
  }
  const bool has_tape = save && (args->tape != nullptr && args->ctx->tape_base != nullptr);
  if (has_tape && args->tape->ta_y_cols != 0 && args->tape->ta_y_cols != 512u) {
    return TC2_ERR_INVALID_ARG;
  }

  const uint64_t y_bytes = T * 512ULL * sizeof(bf);
  const uint64_t b_bytes = (uint64_t)kH * T * sizeof(bf);
  const uint64_t o_bytes = T * 128ULL * sizeof(bf);
  const uint64_t lse_bytes = (uint64_t)kH * T * sizeof(float);
  const uint64_t st_bytes = T * 2ULL * sizeof(float);

  bf* y = nullptr;
  bf* bias = nullptr;
  bf* o = nullptr;
  float* lse = nullptr;
  float* stats = nullptr;
  if (has_tape) {
    const uint32_t smask = args->tape->save_mask;
    const bool want_o_lse = (smask & TC2_SAVE_TRIATTN_O_LSE) != 0;
    const bool want_qkvg = (smask & TC2_SAVE_TA_QKVG) != 0;
    void* tb = args->ctx->tape_base;
    const uint64_t tbytes = args->ctx->tape_bytes;

    if (!slice_valid(tb, tbytes, args->tape->ta_qkvg[idx], y_bytes, want_qkvg) ||
        !slice_valid(tb, tbytes, args->tape->ta_bias[idx], b_bytes, want_qkvg) ||
        !slice_valid(tb, tbytes, args->tape->ta_o[idx], o_bytes, want_o_lse) ||
        !slice_valid(tb, tbytes, args->tape->ta_lse[idx], lse_bytes, want_o_lse) ||
        !slice_valid(tb, tbytes, args->tape->ta_st_in[idx], st_bytes, want_o_lse)) {
      return TC2_ERR_INVALID_ARG;
    }
    const bool has_lse = args->tape->ta_lse[idx].bytes != 0;
    const bool has_st = args->tape->ta_st_in[idx].bytes != 0;
    if (has_lse != has_st) return TC2_ERR_INVALID_ARG;

    y = slice_ptr<bf>(tb, args->tape->ta_qkvg[idx]);
    bias = slice_ptr<bf>(tb, args->tape->ta_bias[idx]);
    o = slice_ptr<bf>(tb, args->tape->ta_o[idx]);
    lse = slice_ptr<float>(tb, args->tape->ta_lse[idx]);
    stats = slice_ptr<float>(tb, args->tape->ta_st_in[idx]);
  } else if (save) {
    return TC2_ERR_INVALID_ARG;
  }

  BumpAlloc sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0};
  bool ok = true;
  if (y == nullptr) y = sc.take<bf>(T * 512ULL, &ok);
  if (bias == nullptr) bias = sc.take<bf>((uint64_t)kH * T, &ok);
  if (o == nullptr) o = sc.take<bf>(T * 128ULL, &ok);
  if (!ok) return TC2_ERR_OOM;

  const bool save_stats = save && (lse != nullptr && stats != nullptr);
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
  auto e = launch_full_fwd(
      static_cast<const bf*>(args->z_in.ptr), seq_mask, seq_mask,
      w.wp_f1, w.bvec_f1, w.wo, w.bo_bf16,
      static_cast<bf*>(args->z_out.ptr), stats, /*ln_stats_out=*/nullptr, y, bias, o, lse,
      L, args->ending ? 1 : 0, args->eps, save_stats, args->add_residual != 0,
      args->keep_u8, args->keep_rate_ptr, /*fwd_mode=*/0,
      static_cast<cudaStream_t>(args->ctx->stream));
  return map_cuda_err(e);
}

TC2_EXPORT Tc2Status tc2_sm120a_triattn_opt_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->weights || !args->tape) return TC2_ERR_INVALID_ARG;
  if (args->dims->C_z != kD) return TC2_ERR_INVALID_ARG;
  const int L = (int)args->dims->L;
  if (L < 64 || (L % 8) != 0) return TC2_ERR_INVALID_ARG;
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->dz_out.dtype != TC2_DTYPE_BF16 ||
      args->dz_in.dtype != TC2_DTYPE_BF16) return TC2_ERR_INVALID_ARG;
  if (args->z_in.ld != kD || args->dz_out.ld != kD || args->dz_in.ld != kD) return TC2_ERR_INVALID_ARG;
  if (!args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_16(args->z_in.ptr) || !is_aligned_16(args->dz_out.ptr) ||
      !is_aligned_16(args->dz_in.ptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_8_or_null(args->keep_u8) || !is_aligned_4_or_null(args->keep_rate_ptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape->ta_y_cols != 0 && args->tape->ta_y_cols != 512u) return TC2_ERR_INVALID_ARG;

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
  const uint64_t y_bytes = T * 512ULL * sizeof(bf);
  const uint64_t b_bytes = (uint64_t)kH * T * sizeof(bf);
  const uint64_t o_bytes = T * 128ULL * sizeof(bf);
  const uint64_t lse_bytes = (uint64_t)kH * T * sizeof(float);
  const uint64_t st_bytes = T * 2ULL * sizeof(float);
  void* tb = args->ctx->tape_base;
  const uint64_t tbytes = args->ctx->tape_bytes;
  if (!slice_valid(tb, tbytes, args->tape->ta_qkvg[idx], y_bytes, true) ||
      !slice_valid(tb, tbytes, args->tape->ta_bias[idx], b_bytes, true) ||
      !slice_valid(tb, tbytes, args->tape->ta_o[idx], o_bytes, true) ||
      !slice_valid(tb, tbytes, args->tape->ta_lse[idx], lse_bytes, true) ||
      !slice_valid(tb, tbytes, args->tape->ta_st_in[idx], st_bytes, true)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint8_t* seq_mask = args->masks ? args->masks->seq_mask_u8 : nullptr;
  auto e = launch_full_bwd(
      static_cast<const bf*>(args->z_in.ptr),
      static_cast<const bf*>(args->dz_out.ptr),
      seq_mask,
      w.wp_b1, w.wb, w.wo, w.gamma,
      slice_ptr<const bf>(tb, args->tape->ta_qkvg[idx]),
      slice_ptr<const bf>(tb, args->tape->ta_bias[idx]),
      slice_ptr<const bf>(tb, args->tape->ta_o[idx]),
      slice_ptr<const float>(tb, args->tape->ta_lse[idx]),
      slice_ptr<const float>(tb, args->tape->ta_st_in[idx]),
      static_cast<bf*>(args->dz_in.ptr),
      args->ctx->scratch_ptr, args->ctx->scratch_bytes,
      L, args->ending ? 1 : 0, args->add_residual != 0,
      args->cotangent.add_dz != 0, args->tape->db_atomic != 0,
      args->keep_u8, args->keep_rate_ptr,
      /*dq_mode=*/0, /*dkv_mode=*/0,
      static_cast<cudaStream_t>(args->ctx->stream));
  return map_cuda_err(e);
}

// -----------------------------------------------------------------------------
// Standalone C-ABI bench & verification entrypoints
// -----------------------------------------------------------------------------
TC2_EXPORT size_t tc2_sm120a_triattn_opt_fwd_scratch_bytes(int L, int save_for_bwd) {
  const bool need_tmp = (save_for_bwd == 0);
  return (size_t)calc_fwd_scratch_bytes(L, need_tmp, need_tmp, need_tmp);
}

TC2_EXPORT size_t tc2_sm120a_triattn_opt_bwd_scratch_bytes(int L, int db_atomic) {
  return (size_t)calc_bwd_scratch_bytes(L, db_atomic != 0);
}

TC2_EXPORT int tc2_sm120a_triattn_opt_fwd_cabi(
    const void* x, const uint8_t* key_mask, const uint8_t* row_valid,
    const void* wp_f1, const float* bvec_f1, const void* bo, const void* wo,
    void* out, float* stats, float* ln_stats_out, void* y, void* bias, void* o, float* lse,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, float eps, int save_for_bwd, int add_res, int fwd_mode, void* stream) {
  (void)ln_stats_out;
  return (int)launch_full_fwd(
      static_cast<const bf*>(x), key_mask, row_valid,
      static_cast<const bf*>(wp_f1), bvec_f1,
      static_cast<const bf*>(wo), static_cast<const bf*>(bo),
      static_cast<bf*>(out), stats, /*ln_stats_out=*/nullptr,
      static_cast<bf*>(y), static_cast<bf*>(bias), static_cast<bf*>(o), lse,
      L, transposed, eps, save_for_bwd != 0, add_res != 0,
      keep_u8, kr_ptr, fwd_mode, static_cast<cudaStream_t>(stream));
}

TC2_EXPORT int tc2_sm120a_triattn_opt_bwd_cabi(
    const void* x, const void* dout, const uint8_t* row_valid,
    const void* wp_b1, const void* wb, const void* wo, const float* gamma,
    const void* y, const void* bias, const void* o, const float* lse, const float* stats,
    void* dpair, void* scratch_ptr, size_t scratch_bytes,
    const uint8_t* keep_u8, const float* kr_ptr,
    int L, int transposed, int add_res, int add_dz, int db_atomic,
    int dq_mode, int dkv_mode, void* stream) {
  return (int)launch_full_bwd(
      static_cast<const bf*>(x), static_cast<const bf*>(dout), row_valid,
      static_cast<const bf*>(wp_b1), static_cast<const bf*>(wb),
      static_cast<const bf*>(wo), gamma,
      static_cast<const bf*>(y), static_cast<const bf*>(bias),
      static_cast<const bf*>(o), lse, stats,
      static_cast<bf*>(dpair), scratch_ptr, (uint64_t)scratch_bytes,
      L, transposed, add_res != 0, add_dz != 0, db_atomic != 0,
      keep_u8, kr_ptr, dq_mode, dkv_mode, static_cast<cudaStream_t>(stream));
}

TC2_EXPORT int tc2_sm120a_triattn_opt_core_fwd_cabi(
    const void* y, const void* bias, void* o, float* lse,
    int L, int fwd_mode, void* stream) {
  if (L < 64 || (L % 8) != 0 || !y || !bias || !o) return (int)cudaErrorInvalidValue;
  const size_t T = (size_t)L * (size_t)L;
  const bf* yb = static_cast<const bf*>(y);
  Lay ly{4 * kDHp, (long long)L * (4 * kDHp), (long long)T * (4 * kDHp), 32};
  Lay lo{kDHp, (long long)L * kDHp, (long long)T * kDHp, 32};
  FwdCoreParams fp{yb, yb + kDHp, yb + 2 * kDHp, static_cast<const bf*>(bias),
                   static_cast<bf*>(o), lse, ly, ly, ly, lo, L, kH, kScl32, 0};
  return (int)dispatch_opt_fwd_core(fp, fwd_mode, static_cast<cudaStream_t>(stream));
}

TC2_EXPORT int tc2_sm120a_triattn_opt_core_dq_cabi(
    const void* y, const void* dov, const void* bias, const float* lse, const float* delta,
    void* dqkvg, void* dbp, float* db_f32, int L, int db_atomic, int dq_mode, void* stream) {
  if (L < 64 || (L % 8) != 0 || !y || !dov || !bias || !lse || !delta || !dqkvg) return (int)cudaErrorInvalidValue;
  const size_t T = (size_t)L * (size_t)L;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (db_atomic) {
    if (!db_f32) return (int)cudaErrorInvalidValue;
    auto e = cudaMemsetAsync(db_f32, 0, (size_t)kH * T * sizeof(float), s);
    if (e != cudaSuccess) return (int)e;
  } else if (!dbp) {
    return (int)cudaErrorInvalidValue;
  }
  const bf* yb = static_cast<const bf*>(y);
  Lay ly{4 * kDHp, (long long)L * (4 * kDHp), (long long)T * (4 * kDHp), 32};
  Lay lo{kDHp, (long long)L * kDHp, (long long)T * kDHp, 32};
  DqCoreParams dp{yb, yb + kDHp, yb + 2 * kDHp, static_cast<const bf*>(dov),
                  static_cast<const bf*>(bias), lse, delta,
                  static_cast<bf*>(dqkvg), static_cast<bf*>(dbp), db_f32,
                  ly, ly, ly, lo, ly, L, kH, kH, kScl32, kSmScale32, 0};
  return (int)dispatch_opt_dq_core(dp, db_atomic != 0, dq_mode, s);
}

TC2_EXPORT int tc2_sm120a_triattn_opt_core_dkv_cabi(
    const void* y, const void* dov, const void* bias_t, const float* lse, const float* delta,
    void* dqkvg, int L, int dkv_mode, void* stream) {
  if (L < 64 || (L % 8) != 0 || !y || !dov || !bias_t || !lse || !delta || !dqkvg) return (int)cudaErrorInvalidValue;
  const size_t T = (size_t)L * (size_t)L;
  const bf* yb = static_cast<const bf*>(y);
  bf* dq = static_cast<bf*>(dqkvg);
  Lay ly{4 * kDHp, (long long)L * (4 * kDHp), (long long)T * (4 * kDHp), 32};
  Lay lo{kDHp, (long long)L * kDHp, (long long)T * kDHp, 32};
  DkvCoreParams kp{yb, yb + kDHp, yb + 2 * kDHp, static_cast<const bf*>(dov),
                   static_cast<const bf*>(bias_t), lse, delta,
                   dq + kDHp, dq + 2 * kDHp, ly, ly, ly, lo, ly, ly, L, kH, kScl32, kSmScale32, 0};
  return (int)dispatch_opt_dkv_core(kp, dkv_mode, static_cast<cudaStream_t>(stream));
}

// Direct Wave 3 ABI smoke helper for testing tc2_sm120a_triattn_opt_fwd/bwd directly from Python.
TC2_EXPORT int tc2_sm120a_triattn_opt_abi_test_fwd(
    const Tc2TriAttnFwdArgs* args) {
  return (int)tc2_sm120a_triattn_opt_fwd(args);
}

TC2_EXPORT int tc2_sm120a_triattn_opt_abi_test_bwd(
    const Tc2TriAttnBwdArgs* args) {
  return (int)tc2_sm120a_triattn_opt_bwd(args);
}

}  // extern "C"

namespace tc2::trunk {

Tc2Status tc2_sm120a_triattn_warmup(int dev) {
  const cudaError_t e = afm::cuda::warm_device(dev, TC2_ARCH_ID, [](int d) -> cudaError_t {
    cudaError_t err = afm::cuda::load_kernels(
        ta_pad_pair_kernel, ta_unpad_pair_kernel, ta_pad_mask_keep_kernel);
    if (err == cudaSuccess) err = afm::cuda::ScopedCublasHandle::warmup(d);
    if (err == cudaSuccess && tc2_sm120a_triattn_opt_warmup(nullptr) != 0) {
      err = cudaErrorInitializationError;
    }
    if (err == cudaSuccess && tc2_trunk_pt_warmup_sm120a(d) != TC2_OK) {
      err = cudaErrorInitializationError;
    }
    if (err == cudaSuccess && tc2_trunk_msa_opm_warmup(d) != TC2_OK) {
      err = cudaErrorInitializationError;
    }
    return err;
  });
  return (e == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status tc2_sm120a_triattn_opt_dispatch_fwd(const Tc2TriAttnFwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape && args->tape->ta_y_cols != 0u && args->tape->ta_y_cols != 512u) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  if (L <= 0 || args->dims->C_z != static_cast<uint32_t>(kD) ||
      !args->z_in.ptr || !args->z_out.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->z_out.dtype != TC2_DTYPE_BF16 ||
      args->z_in.ld != static_cast<uint32_t>(kD) || args->z_out.ld != static_cast<uint32_t>(kD)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->masks->L != static_cast<uint32_t>(L) ||
      ((args->masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u &&
       args->masks->seq_mask_u8 == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (args->z_in.rows < T || args->z_out.rows < T) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_16(args->z_in.ptr) || !is_aligned_16(args->z_out.ptr) ||
      !is_aligned_8_or_null(args->keep_u8) || !is_aligned_4_or_null(args->keep_rate_ptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L >= 64 && (L % 8) == 0) {
    return tc2_sm120a_triattn_opt_fwd(args);
  }
  const int Lp = (args->tape && args->tape->ta_s_pad != 0u)
                     ? static_cast<int>(args->tape->ta_s_pad)
                     : std::max(64, (L + 7) & ~7);
  if (Lp < 64 || Lp < L || (Lp % 8) != 0) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_16(args->ctx->scratch_ptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t lp64 = static_cast<uint64_t>(Lp);
  uint64_t Tp = 0, pair_raw_b = 0, tp_elems = 0, kpad_elems = 0;
  if (!checked_mul_u64(lp64, lp64, &Tp) ||
      !checked_mul_u64(T, static_cast<uint64_t>(kD) * sizeof(bf), &pair_raw_b) ||
      !checked_mul_u64(Tp, static_cast<uint64_t>(kD), &tp_elems) ||
      !checked_mul_u64(lp64, static_cast<uint64_t>(kD), &kpad_elems)) {
    return TC2_ERR_OVERFLOW;
  }
  const uint64_t keep_bytes = l64 * static_cast<uint64_t>(kD);
  BumpAlloc sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
  bool ok = true;
  bf* x_pad = sc.take<bf>(tp_elems, &ok);
  bf* o_pad = sc.take<bf>(tp_elems, &ok);
  uint8_t* m_pad = sc.take<uint8_t>(lp64, &ok);
  uint8_t* k_pad = args->keep_u8 ? sc.take<uint8_t>(kpad_elems, &ok) : nullptr;
  if (!ok) return TC2_ERR_OOM;
  if (ranges_overlap(args->ctx->scratch_ptr, sc.off, args->z_in.ptr, pair_raw_b) ||
      ranges_overlap(args->ctx->scratch_ptr, sc.off, args->z_out.ptr, pair_raw_b) ||
      ranges_overlap(args->ctx->scratch_ptr, sc.off, args->masks->seq_mask_u8, l64) ||
      ranges_overlap(args->ctx->scratch_ptr, sc.off, args->keep_u8, args->keep_u8 ? keep_bytes : 0ULL) ||
      ranges_overlap(args->ctx->scratch_ptr, sc.off, args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL) ||
      !pad_weights_ok(args->ctx, args->weights, args->ctx->scratch_ptr, sc.off)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->save_for_bwd != 0u && args->tape && args->ctx->tape_base) {
    const int idx = args->ending ? 1 : 0;
    if (!pad_slice_ok(args->ctx, args->tape->ta_qkvg[idx], args->ctx->scratch_ptr, sc.off) ||
        !pad_slice_ok(args->ctx, args->tape->ta_bias[idx], args->ctx->scratch_ptr, sc.off) ||
        !pad_slice_ok(args->ctx, args->tape->ta_o[idx], args->ctx->scratch_ptr, sc.off) ||
        !pad_slice_ok(args->ctx, args->tape->ta_lse[idx], args->ctx->scratch_ptr, sc.off) ||
        !pad_slice_ok(args->ctx, args->tape->ta_st_in[idx], args->ctx->scratch_ptr, sc.off)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const unsigned pad_grid = static_cast<unsigned>(std::min<uint64_t>((Tp + 255ULL) / 256ULL, 65535ULL));
  const unsigned unpad_grid = static_cast<unsigned>(std::min<uint64_t>((T + 255ULL) / 256ULL, 65535ULL));
  const unsigned mk_grid = static_cast<unsigned>((lp64 + 255ULL) / 256ULL);
  ta_pad_pair_kernel<<<pad_grid, 256, 0, stream>>>(
      static_cast<const bf*>(args->z_in.ptr), x_pad, L, Lp);
  ta_pad_mask_keep_kernel<<<mk_grid, 256, 0, stream>>>(
      args->masks->seq_mask_u8, m_pad, args->keep_u8, k_pad, L, Lp);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  const uint64_t used = align256_u64(sc.off);
  Tc2ExecContext sub_ctx = *args->ctx;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
  sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
  Tc2Dims dims_p = *args->dims;
  dims_p.L = static_cast<uint32_t>(Lp);
  Tc2MaskViews masks_p = *args->masks;
  masks_p.seq_mask_u8 = m_pad;
  masks_p.L = static_cast<uint32_t>(Lp);

  Tc2TriAttnFwdArgs a_p = *args;
  a_p.ctx = &sub_ctx;
  a_p.dims = &dims_p;
  a_p.masks = &masks_p;
  a_p.z_in = Tc2ConstTensorView{x_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.z_out = Tc2TensorView{o_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.keep_u8 = k_pad;
  const Tc2Status st = tc2_sm120a_triattn_opt_fwd(&a_p);
  if (st != TC2_OK) return st;

  ta_unpad_pair_kernel<<<unpad_grid, 256, 0, stream>>>(
      o_pad, static_cast<bf*>(args->z_out.ptr), L, Lp);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

Tc2Status tc2_sm120a_triattn_opt_dispatch_bwd(const Tc2TriAttnBwdArgs* args) {
  if (!args || !args->ctx || !args->dims || !args->masks || !args->weights || !args->tape) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape->ta_y_cols != 0u && args->tape->ta_y_cols != 512u) {
    return TC2_ERR_INVALID_ARG;
  }
  const int L = static_cast<int>(args->dims->L);
  if (L <= 0 || args->dims->C_z != static_cast<uint32_t>(kD) ||
      !args->z_in.ptr || !args->dz_out.ptr || !args->dz_in.ptr) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->z_in.dtype != TC2_DTYPE_BF16 || args->dz_out.dtype != TC2_DTYPE_BF16 ||
      args->dz_in.dtype != TC2_DTYPE_BF16 ||
      args->z_in.ld != static_cast<uint32_t>(kD) ||
      args->dz_out.ld != static_cast<uint32_t>(kD) ||
      args->dz_in.ld != static_cast<uint32_t>(kD)) {
    return TC2_ERR_INVALID_ARG;
  }
  if ((args->keep_u8 == nullptr) != (args->keep_rate_ptr == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->masks->L != static_cast<uint32_t>(L) ||
      ((args->masks->mask_flags & TC2_MASK_PHYSICAL_PAD) != 0u &&
       args->masks->seq_mask_u8 == nullptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t l64 = static_cast<uint64_t>(L);
  const uint64_t T = l64 * l64;
  if (args->z_in.rows < T || args->dz_out.rows < T || args->dz_in.rows < T) {
    return TC2_ERR_INVALID_ARG;
  }
  if (!is_aligned_16(args->z_in.ptr) || !is_aligned_16(args->dz_out.ptr) ||
      !is_aligned_16(args->dz_in.ptr) ||
      !is_aligned_8_or_null(args->keep_u8) || !is_aligned_4_or_null(args->keep_rate_ptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (L >= 64 && (L % 8) == 0) {
    return tc2_sm120a_triattn_opt_bwd(args);
  }
  const int Lp = (args->tape->ta_s_pad != 0u)
                     ? static_cast<int>(args->tape->ta_s_pad)
                     : std::max(64, (L + 7) & ~7);
  if (Lp < 64 || Lp < L || (Lp % 8) != 0) return TC2_ERR_INVALID_ARG;
  if (!is_aligned_16(args->ctx->scratch_ptr)) {
    return TC2_ERR_INVALID_ARG;
  }
  const uint64_t lp64 = static_cast<uint64_t>(Lp);
  uint64_t Tp = 0, pair_raw_b = 0, tp_elems = 0, kpad_elems = 0;
  if (!checked_mul_u64(lp64, lp64, &Tp) ||
      !checked_mul_u64(T, static_cast<uint64_t>(kD) * sizeof(bf), &pair_raw_b) ||
      !checked_mul_u64(Tp, static_cast<uint64_t>(kD), &tp_elems) ||
      !checked_mul_u64(lp64, static_cast<uint64_t>(kD), &kpad_elems)) {
    return TC2_ERR_OVERFLOW;
  }
  const uint64_t keep_bytes = l64 * static_cast<uint64_t>(kD);
  BumpAlloc sc{static_cast<uint8_t*>(args->ctx->scratch_ptr), args->ctx->scratch_bytes, 0ULL};
  bool ok = true;
  bf* x_pad = sc.take<bf>(tp_elems, &ok);
  bf* dy_pad = sc.take<bf>(tp_elems, &ok);
  bf* dx_pad = sc.take<bf>(tp_elems, &ok);
  uint8_t* m_pad = sc.take<uint8_t>(lp64, &ok);
  uint8_t* k_pad = args->keep_u8 ? sc.take<uint8_t>(kpad_elems, &ok) : nullptr;
  if (!ok) return TC2_ERR_OOM;
  if (ranges_overlap(args->ctx->scratch_ptr, sc.off, args->z_in.ptr, pair_raw_b) ||
      ranges_overlap(args->ctx->scratch_ptr, sc.off, args->dz_out.ptr, pair_raw_b) ||
      ranges_overlap(args->ctx->scratch_ptr, sc.off, args->dz_in.ptr, pair_raw_b) ||
      ranges_overlap(args->ctx->scratch_ptr, sc.off, args->masks->seq_mask_u8, l64) ||
      ranges_overlap(args->ctx->scratch_ptr, sc.off, args->keep_u8, args->keep_u8 ? keep_bytes : 0ULL) ||
      ranges_overlap(args->ctx->scratch_ptr, sc.off, args->keep_rate_ptr, args->keep_rate_ptr ? sizeof(float) : 0ULL) ||
      !pad_weights_ok(args->ctx, args->weights, args->ctx->scratch_ptr, sc.off)) {
    return TC2_ERR_INVALID_ARG;
  }
  if (args->tape && args->ctx->tape_base) {
    const int idx = args->ending ? 1 : 0;
    if (!pad_slice_ok(args->ctx, args->tape->ta_qkvg[idx], args->ctx->scratch_ptr, sc.off) ||
        !pad_slice_ok(args->ctx, args->tape->ta_bias[idx], args->ctx->scratch_ptr, sc.off) ||
        !pad_slice_ok(args->ctx, args->tape->ta_o[idx], args->ctx->scratch_ptr, sc.off) ||
        !pad_slice_ok(args->ctx, args->tape->ta_lse[idx], args->ctx->scratch_ptr, sc.off) ||
        !pad_slice_ok(args->ctx, args->tape->ta_st_in[idx], args->ctx->scratch_ptr, sc.off)) {
      return TC2_ERR_INVALID_ARG;
    }
  }
  const auto stream = static_cast<cudaStream_t>(args->ctx->stream);
  const unsigned pad_grid = static_cast<unsigned>(std::min<uint64_t>((Tp + 255ULL) / 256ULL, 65535ULL));
  const unsigned unpad_grid = static_cast<unsigned>(std::min<uint64_t>((T + 255ULL) / 256ULL, 65535ULL));
  const unsigned mk_grid = static_cast<unsigned>((lp64 + 255ULL) / 256ULL);
  ta_pad_pair_kernel<<<pad_grid, 256, 0, stream>>>(
      static_cast<const bf*>(args->z_in.ptr), x_pad, L, Lp);
  ta_pad_pair_kernel<<<pad_grid, 256, 0, stream>>>(
      static_cast<const bf*>(args->dz_out.ptr), dy_pad, L, Lp);
  if (args->cotangent.add_dz != 0u) {
    ta_pad_pair_kernel<<<pad_grid, 256, 0, stream>>>(
        static_cast<const bf*>(args->dz_in.ptr), dx_pad, L, Lp);
  }
  ta_pad_mask_keep_kernel<<<mk_grid, 256, 0, stream>>>(
      args->masks->seq_mask_u8, m_pad, args->keep_u8, k_pad, L, Lp);
  if (cudaGetLastError() != cudaSuccess) return TC2_ERR_CUDA;

  const uint64_t used = align256_u64(sc.off);
  Tc2ExecContext sub_ctx = *args->ctx;
  sub_ctx.scratch_ptr = static_cast<uint8_t*>(args->ctx->scratch_ptr) + used;
  sub_ctx.scratch_bytes = (args->ctx->scratch_bytes > used) ? (args->ctx->scratch_bytes - used) : 0ULL;
  Tc2Dims dims_p = *args->dims;
  dims_p.L = static_cast<uint32_t>(Lp);
  Tc2MaskViews masks_p = *args->masks;
  masks_p.seq_mask_u8 = m_pad;
  masks_p.L = static_cast<uint32_t>(Lp);

  Tc2TriAttnBwdArgs a_p = *args;
  a_p.ctx = &sub_ctx;
  a_p.dims = &dims_p;
  a_p.masks = &masks_p;
  a_p.z_in = Tc2ConstTensorView{x_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.dz_out = Tc2ConstTensorView{dy_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.dz_in = Tc2TensorView{dx_pad, Tp, 128u, 128u, TC2_DTYPE_BF16, 0};
  a_p.keep_u8 = k_pad;
  const Tc2Status st = tc2_sm120a_triattn_opt_bwd(&a_p);
  if (st != TC2_OK) return st;

  ta_unpad_pair_kernel<<<unpad_grid, 256, 0, stream>>>(
      dx_pad, static_cast<bf*>(args->dz_in.ptr), L, Lp);
  return (cudaGetLastError() == cudaSuccess) ? TC2_OK : TC2_ERR_CUDA;
}

}  // namespace tc2::trunk
