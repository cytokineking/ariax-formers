// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
//
// Hopper sm_90a Clean-Sheet TMA-3D WGMMA TriMul Contraction Kernels (V4):
//   1. K2 Forward:  outgoing A[c,i,k] @ B[c,j,k]^T, incoming A[c,k,i]^T @ B[c,k,j]
//   2. B2 Backward: Joint dA + dB in ONE launch with 16-ch L2-reuse grouping
//        outgoing: dA = dT @ B  (<0,1>),  dB = dT^T @ A (<1,1>)
//        incoming: dA = B @ dT^T (<0,0>), dB = A @ dT   (<0,1>)
//      NOTE: Each gradient independently issues TMA loads of dT; logical dT load
//      multiplicity is 2*ceil(L/BN) outgoing and 2*ceil(L/128) incoming. Grouping
//      targets L2 reuse rather than guaranteeing a single HBM3 read (at L=1408,
//      16 dT planes are ~60.5 MiB > H100's 50 MiB L2).
//
// Physical padding & API contract:
//   - Logical TMA dimensions are (L, L, 128) with physical row stride Ls elements
//     (Ls * 2 bytes; strict Ls * 2 % 16 == 0, i.e. Ls % 8 == 0) and channel stride
//     L * Ls elements.
//   - Input padding [L, Ls) is zero-filled by TMA hardware and excluded from math.
//   - Output padding: for the final 16-byte vector containing L-1, [L, round_up_8(L))
//     is written as +/-0.0 (0x0000 for non-negative scale; sign-preserving 0x0000/0x8000
//     if negative scale multiplies zero-filled input) rather than stale/NaN garbage,
//     while subsequent 16-byte vectors [round_up_8(L), Ls) are left UNTOUCHED by TMA
//     stores. This differs from generic tm_c4_contract128, which can read final-vector
//     input padding. Callers requiring zero-filled [round_up_8(L), Ls) must initialize it.
//   - When non-null, mask_u8 must provide at least L readable device bytes (byte
//     alignment suffices) and must not overlap writable outputs.
//   - Context lifetime: dynamic SMEM attribute cache is keyed on (kptr, dev, CUcontext)
//     and cleared by tc2_sm90_tm_k2_tma_reset_cache(). Callers destroying/recreating
//     a CUDA context at the same address must call reset_cache().
//
// Key V4 Hopper sm_90a design:
//   - Warp-specialized 3-WG (384 thr, 1 CTA/SM): WG0 TMA-3D producer (setmaxnreg.dec 40),
//     WG1/WG2 WGMMA consumers (setmaxnreg.inc 232) with wg_wait<1>() pipeline.
//   - 128x128x64 (L < 384, DB_EPI=2 with unconditional bulk_commit per rotation) and
//     128x256x64 (L >= 384, DB_EPI=1, 2x less A traffic) with async TMA-3D stores.
//   - Zero-cost NaN-proof masking:
//       C[i,j] = m_i * m_j * sum_k (m_k A[i,k]) * (m_k B[k,j])
//     Dead k-indices sanitized only on k-block(s) containing a dead bit in [0, L).
//     Dead (i,j) outputs masked in registers right before stsm_x4 via bitwise AND (0 extra
//     named_sync, 0 SMEM reads/writes, 0 NaN leaks even on 100%-NaN-poisoned dead rows/cols).
//   - Output-only "=f" first-MMA initialization with wg_fence/wg_commit inside each
//     branch (no indeterminate "+f" reads; 0 C7511/C7515/C7518/C7519/C7520 warnings).
//   - Mutex-safe CUtensorMap 3D pool (0 encodes during CMDBUF=1 graph replay),
//     strict stride_bytes % 16 == 0 guard, PDL support, 0 B spills, 0 (C7520) warnings.
#pragma once

#include "../../core/tc2_l2_pdl.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace tc2_tm_k2_tma_sm90 {

using bf = __nv_bfloat16;
constexpr int kC = 128;
constexpr int kMaxL = 2048;
constexpr int kMaxSmem = 232448;  // 227 KiB Hopper dynamic SMEM cap
constexpr uint64_t kMaxTmaStrideBytes = (1ULL << 40);

// ---------------------------------------------------------------------------
// Host helpers: SM90a check, SMEM attribute cache, mutex-safe 3D TMA pool
// ---------------------------------------------------------------------------

inline int sm_count(int dev) noexcept {
  static std::atomic<int> cache[64]{};
  if (dev >= 0 && dev < 64) {
    const int c = cache[dev].load(std::memory_order_relaxed);
    if (c > 0) return c;
  }
  int n = 0;
  if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
    return 132;
  }
  if (dev >= 0 && dev < 64) cache[dev].store(n, std::memory_order_relaxed);
  return n;
}

inline bool is_sm90_device(int dev) noexcept {
  static std::atomic<int> cache[64]{};
  if (dev >= 0 && dev < 64) {
    const int v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0) return v > 0;
  }
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    return false;
  }
  const bool ok = (maj == 9 && min == 0);
  if (dev >= 0 && dev < 64) cache[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

inline PFN_cuTensorMapEncodeTiled_v12000 tma_encoder() noexcept {
  static const auto fn = []() noexcept -> PFN_cuTensorMapEncodeTiled_v12000 {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    auto st = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr);
#else
    auto st = cudaGetDriverEntryPoint(
        "cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && qr == cudaDriverEntryPointSuccess)
               ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p)
               : nullptr;
  }();
  return fn;
}

inline CUresult cu_ctx_get_current(CUcontext* out) noexcept {
  using Fn = CUresult(CUDAAPI*)(CUcontext*);
  static const Fn fn = []() noexcept -> Fn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    auto st = cudaGetDriverEntryPointByVersion(
        "cuCtxGetCurrent", &p, 12000, cudaEnableDefault, &qr);
#else
    auto st = cudaGetDriverEntryPoint("cuCtxGetCurrent", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && qr == cudaDriverEntryPointSuccess)
               ? reinterpret_cast<Fn>(p)
               : nullptr;
  }();
  if (!fn || !out) return CUDA_ERROR_NOT_SUPPORTED;
  return fn(out);
}

inline CUresult cu_ctx_set_current(CUcontext ctx) noexcept {
  using Fn = CUresult(CUDAAPI*)(CUcontext);
  static const Fn fn = []() noexcept -> Fn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    auto st = cudaGetDriverEntryPointByVersion(
        "cuCtxSetCurrent", &p, 12000, cudaEnableDefault, &qr);
#else
    auto st = cudaGetDriverEntryPoint("cuCtxSetCurrent", &p, cudaEnableDefault, &qr);
#endif
    return (st == cudaSuccess && qr == cudaDriverEntryPointSuccess)
               ? reinterpret_cast<Fn>(p)
               : nullptr;
  }();
  if (!fn) return CUDA_ERROR_NOT_SUPPORTED;
  return fn(ctx);
}

inline const void* current_cu_context() noexcept {
  CUcontext ctx = nullptr;
  return (cu_ctx_get_current(&ctx) == CUDA_SUCCESS) ? static_cast<const void*>(ctx) : nullptr;
}

class SmemAttrCache {
 public:
  static constexpr int kCap = 1024;  // Accommodates >= 8 Hopper contexts x 68 specs (W13B-2 V2).

  void reset() noexcept {
    std::lock_guard<std::mutex> lock(mtx_);
    n_ = 0;
    for (int i = 0; i < kCap; ++i) {
      fn_[i] = nullptr;
      ctx_[i] = nullptr;
      dev_[i] = 0;
      bytes_[i] = 0;
    }
  }

  template <typename Fn>
  cudaError_t ensure(Fn kernel, int bytes) noexcept {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;
    const void* kptr = reinterpret_cast<const void*>(kernel);
    const void* ctx = current_cu_context();
    std::lock_guard<std::mutex> lock(mtx_);
    if (ctx != nullptr) {
      for (int i = 0; i < n_; ++i) {
        if (fn_[i] == kptr && dev_[i] == dev && ctx_[i] == ctx && bytes_[i] >= bytes) {
          return cudaSuccess;
        }
      }
    }
    err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err != cudaSuccess) return err;
    if (ctx != nullptr) {
      for (int i = 0; i < n_; ++i) {
        if (fn_[i] == kptr && dev_[i] == dev && ctx_[i] == ctx) {
          bytes_[i] = bytes;
          return cudaSuccess;
        }
      }
      if (n_ < kCap) {
        fn_[n_] = kptr;
        ctx_[n_] = ctx;
        dev_[n_] = dev;
        bytes_[n_] = bytes;
        ++n_;
      }
    }
    return cudaSuccess;
  }

 private:
  std::mutex mtx_;
  const void* fn_[kCap]{};
  const void* ctx_[kCap]{};
  int dev_[kCap]{};
  int bytes_[kCap]{};
  int n_ = 0;
};

inline SmemAttrCache& global_smem_cache() noexcept {
  static SmemAttrCache cache;
  return cache;
}

template <typename Fn>
inline cudaError_t ensure_smem(Fn kernel, int bytes) noexcept {
  return global_smem_cache().ensure(kernel, bytes);
}

inline bool ptr_aligned_16(const void* p) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL;
}

inline bool range_ok(const void* p, uint64_t bytes) noexcept {
  if (!p) return bytes == 0ULL;
  return bytes <= UINT64_MAX - static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

inline bool ranges_overlap(const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  return (pa <= pb) ? (static_cast<uint64_t>(pb - pa) < ab)
                    : (static_cast<uint64_t>(pa - pb) < bb);
}

// Strict TMA-3D geometry & byte-stride alignment check (returns false => graceful fallback).
inline bool check_shape_and_stride(int L, int Ls, uint64_t* out_ts = nullptr) noexcept {
  if (L < 1 || L > kMaxL || Ls < L || Ls > kMaxL) return false;
  const uint64_t row_bytes = static_cast<uint64_t>(Ls) * sizeof(bf);
  if ((row_bytes & 15ULL) != 0ULL) return false;  // strict stride_bytes % 16 == 0 (Ls % 8 == 0)
  const uint64_t ts = static_cast<uint64_t>(L) * static_cast<uint64_t>(Ls);
  if (ts == 0ULL || ts > static_cast<uint64_t>(INT_MAX)) return false;
  const uint64_t ch_bytes = ts * sizeof(bf);
  if ((ch_bytes & 15ULL) != 0ULL || ch_bytes >= kMaxTmaStrideBytes) return false;
  if (out_ts) *out_ts = ts;
  return true;
}

struct TmaKey3D {
  const void* base = nullptr;
  uint64_t dim0 = 0, dim1 = 0, dim2 = 0;
  uint64_t stride0_bytes = 0, stride1_bytes = 0;
  uint32_t box0 = 0, box1 = 0, box2 = 0;
  int swizzle = 0;
  int l2_promo = 0;
  int dev = 0;

  bool operator==(const TmaKey3D& o) const noexcept {
    return base == o.base && dim0 == o.dim0 && dim1 == o.dim1 && dim2 == o.dim2 &&
           stride0_bytes == o.stride0_bytes && stride1_bytes == o.stride1_bytes &&
           box0 == o.box0 && box1 == o.box1 && box2 == o.box2 &&
           swizzle == o.swizzle && l2_promo == o.l2_promo && dev == o.dev;
  }
};

// Fully mutex-protected fixed-capacity 3D CUtensorMap cache (0 data races,
// 0 encodes during CMDBUF=1 graph replay after warmup, clean eviction & reset).
class TmaMapPool3D {
 public:
  static constexpr int kCap = 1024;
  static constexpr uint32_t kHashSize = 2048;

  TmaMapPool3D() noexcept { reset(); }

  void reset() noexcept {
    std::lock_guard<std::mutex> lock(mtx_);
    for (int i = 0; i < kCap; ++i) {
      valid_[i] = false;
      lru_stamp_[i] = 0ULL;
    }
    for (uint32_t i = 0; i < kHashSize; ++i) hash_slot_[i] = -1;
    tick_ = 1ULL;
    hits_ = 0ULL;
    misses_ = 0ULL;
    encodes_ = 0ULL;
    evictions_ = 0ULL;
    clock_hand_ = 0;
  }

  void stats(uint64_t* hits, uint64_t* misses, uint64_t* encodes, uint64_t* evictions) noexcept {
    std::lock_guard<std::mutex> lock(mtx_);
    if (hits) *hits = hits_;
    if (misses) *misses = misses_;
    if (encodes) *encodes = encodes_;
    if (evictions) *evictions = evictions_;
  }

  bool get_or_encode(
      CUtensorMap* out, int dev, const void* base,
      uint64_t dim0, uint64_t dim1, uint64_t dim2,
      uint64_t stride0_bytes, uint64_t stride1_bytes,
      uint32_t box0, uint32_t box1, uint32_t box2,
      CUtensorMapSwizzle swz, CUtensorMapL2promotion l2,
      const char* tag) noexcept {
    if (!out || !base || !ptr_aligned_16(base)) return false;
    if ((stride0_bytes & 15ULL) != 0ULL || (stride1_bytes & 15ULL) != 0ULL) return false;
    if (stride0_bytes == 0ULL || stride1_bytes == 0ULL ||
        stride0_bytes >= kMaxTmaStrideBytes || stride1_bytes >= kMaxTmaStrideBytes) return false;

    const TmaKey3D key{base, dim0, dim1, dim2, stride0_bytes, stride1_bytes,
                       box0, box1, box2, static_cast<int>(swz), static_cast<int>(l2), dev};
    const uint32_t mask = kHashSize - 1u;
    const uint32_t h0 = hash_key(key) & mask;

    std::lock_guard<std::mutex> lock(mtx_);
    for (uint32_t probe = 0; probe < kHashSize; ++probe) {
      const int idx = hash_slot_[(h0 + probe) & mask];
      if (idx < 0) break;
      if (valid_[idx] && keys_[idx] == key) {
        lru_stamp_[idx] = tick_++;
        *out = maps_[idx];
        ++hits_;
        return true;
      }
    }

    ++misses_;
    auto fn = tma_encoder();
    if (!fn) {
      fprintf(stderr, "tm_k2_tma_sm90: cuTensorMapEncodeTiled unavailable (%s)\n", tag ? tag : "map");
      return false;
    }
    alignas(64) CUtensorMap m{};
    uint64_t gdim[3] = {dim0, dim1, dim2};
    uint64_t gstr[2] = {stride0_bytes, stride1_bytes};
    uint32_t bdim[3] = {box0, box1, box2};
    uint32_t estr[3] = {1u, 1u, 1u};
    const CUresult r = fn(
        &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(base),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
      fprintf(stderr, "tm_k2_tma_sm90: cuTensorMapEncodeTiled(%s) failed: %d\n",
              tag ? tag : "map", static_cast<int>(r));
      return false;
    }
    ++encodes_;

    int victim = -1;
    for (int i = 0; i < kCap; ++i) {
      const int idx = (clock_hand_ + i) % kCap;
      if (!valid_[idx]) {
        victim = idx;
        clock_hand_ = (idx + 1) % kCap;
        break;
      }
    }
    if (victim < 0) {
      uint64_t oldest = UINT64_MAX;
      victim = 0;
      for (int i = 0; i < kCap; ++i) {
        if (lru_stamp_[i] < oldest) {
          oldest = lru_stamp_[i];
          victim = i;
        }
      }
      erase_hash_locked(keys_[victim], victim);
      ++evictions_;
      clock_hand_ = (victim + 1) % kCap;
    }

    keys_[victim] = key;
    maps_[victim] = m;
    valid_[victim] = true;
    lru_stamp_[victim] = tick_++;
    insert_hash_locked(key, victim);
    *out = m;
    return true;
  }

 private:
  static uint32_t hash_key(const TmaKey3D& k) noexcept {
    uint64_t h = reinterpret_cast<uintptr_t>(k.base) ^ (k.dim0 * 0x9e3779b97f4a7c15ULL);
    h ^= (k.dim1 << 17) ^ (k.dim2 << 33) ^ k.stride0_bytes ^ (k.stride1_bytes << 7);
    h ^= static_cast<uint64_t>(k.box0 | (k.box1 << 8) | (k.box2 << 16)) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<uint64_t>((k.swizzle << 4) ^ (k.l2_promo << 8) ^ k.dev) * 0x94d049bb133111ebULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return static_cast<uint32_t>(h);
  }

  void insert_hash_locked(const TmaKey3D& k, int slot) noexcept {
    const uint32_t mask = kHashSize - 1u;
    const uint32_t h0 = hash_key(k) & mask;
    for (uint32_t probe = 0; probe < kHashSize; ++probe) {
      uint32_t pos = (h0 + probe) & mask;
      if (hash_slot_[pos] < 0) {
        hash_slot_[pos] = slot;
        return;
      }
    }
  }

  void erase_hash_locked(const TmaKey3D& k, int slot) noexcept {
    const uint32_t mask = kHashSize - 1u;
    const uint32_t h0 = hash_key(k) & mask;
    uint32_t hole = 0;
    bool found = false;
    for (uint32_t probe = 0; probe < kHashSize; ++probe) {
      const uint32_t pos = (h0 + probe) & mask;
      const int cur = hash_slot_[pos];
      if (cur < 0) break;
      if (cur == slot) {
        hole = pos;
        found = true;
        break;
      }
    }
    if (!found) return;
    uint32_t cur = (hole + 1u) & mask;
    for (;;) {
      const int entry = hash_slot_[cur];
      if (entry < 0) {
        hash_slot_[hole] = -1;
        return;
      }
      const uint32_t ideal = hash_key(keys_[entry]) & mask;
      const uint32_t dist_cur = (cur - ideal) & mask;
      const uint32_t dist_move = (cur - hole) & mask;
      if (dist_cur >= dist_move) {
        hash_slot_[hole] = entry;
        hole = cur;
      }
      cur = (cur + 1u) & mask;
    }
  }

  std::mutex mtx_;
  TmaKey3D keys_[kCap]{};
  alignas(64) CUtensorMap maps_[kCap]{};
  bool valid_[kCap]{};
  uint64_t lru_stamp_[kCap]{};
  int hash_slot_[kHashSize]{};
  uint64_t tick_ = 1ULL;
  uint64_t hits_ = 0ULL;
  uint64_t misses_ = 0ULL;
  uint64_t encodes_ = 0ULL;
  uint64_t evictions_ = 0ULL;
  int clock_hand_ = 0;
};

inline TmaMapPool3D& global_tma_pool_3d() noexcept {
  static TmaMapPool3D pool;
  return pool;
}

inline bool get_plane_map_64x64(
    CUtensorMap* out, int dev, const void* base, int L, int Ls, uint64_t ts,
    bool is_output, const char* tag,
    CUtensorMapL2promotion l2_in = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) noexcept {
  return global_tma_pool_3d().get_or_encode(
      out, dev, base,
      static_cast<uint64_t>(L), static_cast<uint64_t>(L), static_cast<uint64_t>(kC),
      static_cast<uint64_t>(Ls) * sizeof(bf), ts * sizeof(bf),
      64u, 64u, 1u,
      CU_TENSOR_MAP_SWIZZLE_128B,
      is_output ? CU_TENSOR_MAP_L2_PROMOTION_NONE : l2_in,
      tag);
}

// ---------------------------------------------------------------------------
// SM90A Device PTX Primitives
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t swz128(uint32_t row, uint32_t col_bytes) {
  return row * 128u + (((col_bytes >> 4) ^ (row & 7u)) << 4) + (col_bytes & 15u);
}
__device__ __forceinline__ void bar_init(uint64_t* b, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(sa(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void wait_bar(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "TWK2_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TWK2_%=;\n}\n"
      :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) {
  asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void prefetch_map(const void* m) {
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory");
}
__device__ __forceinline__ void load_3d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void load_3d_el(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void load_3d_ef(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <int POLICY>
__device__ __forceinline__ void load_3d_pol(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  if constexpr (POLICY == 1) load_3d_el(map, dst, bar, c0, c1, c2);
  else if constexpr (POLICY == 2) load_3d_ef(map, dst, bar, c0, c1, c2);
  else load_3d(map, dst, bar, c0, c1, c2);
}
__device__ __forceinline__ void store_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void store_3d_ef(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3, %4}], [%1], pol;\n}\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
template <bool STORE_EF>
__device__ __forceinline__ void store_3d_pol(const void* map, uint32_t src, int c0, int c1, int c2) {
  if constexpr (STORE_EF) store_3d_ef(map, src, c0, c1, c2);
  else store_3d(map, src, c0, c1, c2);
}
__device__ __forceinline__ void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
template <int N>
__device__ __forceinline__ void reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N>
__device__ __forceinline__ void reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ uint64_t gdesc(
    uint32_t saddr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint32_t layout) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3FFFu);
  d |= static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16u, 1024u, 1u); }
__device__ __forceinline__ uint64_t desc_mn128(uint32_t saddr, uint32_t lbo = 16u) {
  return gdesc(saddr, lbo, 1024u, 1u);
}

#define TCK2_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define TCK2_D16(b) TCK2_D8(b), TCK2_D8(b+8)
#define TCK2_D32(b) TCK2_D16(b), TCK2_D16(b+16)
#define TCK2_D64(b) TCK2_D32(b), TCK2_D32(b+32)
#define TCK2_O8(b) "=f"(d[b]), "=f"(d[b+1]), "=f"(d[b+2]), "=f"(d[b+3]), "=f"(d[b+4]), "=f"(d[b+5]), "=f"(d[b+6]), "=f"(d[b+7])
#define TCK2_O16(b) TCK2_O8(b), TCK2_O8(b+8)
#define TCK2_O32(b) TCK2_O16(b), TCK2_O16(b+16)
#define TCK2_O64(b) TCK2_O32(b), TCK2_O32(b+32)
#define TCK2_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

// Output-only "=f" initialization MMA (scale_d = 0) avoids reading indeterminate floats
// without triggering non-WGMMA accumulator writes (C7515/C7511).
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128_init(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nmov.pred p, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " TCK2_L64 ", %64, %65, p, 1, 1, %66, %67;\n}\n"
      : TCK2_O64(0) : "l"(a), "l"(b), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128_acc(float (&d)[64], uint64_t a, uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nmov.pred p, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " TCK2_L64 ", %64, %65, p, 1, 1, %66, %67;\n}\n"
      : TCK2_D64(0) : "l"(a), "l"(b), "n"(TA), "n"(TB));
}
__device__ __forceinline__ void stsm_x4(uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}

// ---------------------------------------------------------------------------
// Mask helpers: bits p >= L are set to 1 (TMA hardware already zero-fills >= L!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void init_mask_2048_pad1(
    uint32_t* sM, uint32_t* sKDead, uint32_t* sAnyDead, int L,
    const uint8_t* __restrict__ mask_u8, int tid) {
  if (tid == 0) { *sKDead = 0u; *sAnyDead = 0u; }
  __syncthreads();
  if (tid < 64) {
    uint32_t w = 0xFFFFFFFFu;
    const int p0 = tid * 32;
    if (p0 < L && mask_u8) {
      w = 0u;
#pragma unroll
      for (int b = 0; b < 32; ++b) {
        const int p = p0 + b;
        if (p >= L || __ldg(mask_u8 + p) != 0) w |= (1u << b);
      }
    }
    sM[tid] = w;
    if (w != 0xFFFFFFFFu) {
      atomicOr(sKDead, 1u << (tid >> 1));
      atomicOr(sAnyDead, 1u);
    }
  }
}

__device__ __forceinline__ uint64_t mask64_at(const uint32_t* sM, int base64) {
  const int wi = base64 >> 5;
  if (wi < 0 || wi >= 64) return ~0ULL;
  return static_cast<uint64_t>(sM[wi]) | (static_cast<uint64_t>(sM[wi + 1]) << 32);
}

__device__ __forceinline__ uint64_t live_span64(int base64, int L) {
  if (base64 >= L) return 0ULL;
  if (base64 + 64 <= L) return ~0ULL;
  return (1ULL << (L - base64)) - 1ULL;
}

__device__ __forceinline__ bool any_live_real_64(const uint32_t* sM, int base64, int L) {
  return (mask64_at(sM, base64) & live_span64(base64, L)) != 0ULL;
}

// Fast targeted k-only sanitization on a 64x64 SW128 panel.
// K_IS_ROW=true  (TA==1 or TB==1): dead k-rows overwritten with uint4{0} (0 SMEM reads!).
// K_IS_ROW=false (TA==0 or TB==0): only dead k-cols masked in-place.
template <bool K_IS_ROW>
__device__ __forceinline__ void sanitize_k_panel_swz128(
    uint8_t* panel_ptr, uint64_t kmask, int w_tid) {
  if (kmask == ~0ULL) return;
  if constexpr (K_IS_ROW) {
    uint64_t dead = ~kmask;
    const int c8 = w_tid & 7;
    const int slot = w_tid >> 3;
    int idx = 0;
    while (dead) {
      const int r = __ffsll(static_cast<long long>(dead)) - 1;
      dead &= (dead - 1ULL);
      if ((idx & 15) == slot) {
        *reinterpret_cast<uint4*>(
            panel_ptr + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 * 16))) =
            make_uint4(0u, 0u, 0u, 0u);
      }
      ++idx;
    }
  } else {
    for (int c8 = 0; c8 < 8; ++c8) {
      const uint32_t mb = static_cast<uint32_t>((kmask >> (c8 * 8)) & 0xFFULL);
      if (mb == 0xFFu) continue;
      if (w_tid < 64) {
        uint4* dp = reinterpret_cast<uint4*>(
            panel_ptr + swz128(static_cast<uint32_t>(w_tid), static_cast<uint32_t>(c8 * 16)));
        if (mb == 0u) {
          *dp = make_uint4(0u, 0u, 0u, 0u);
        } else {
          uint4 v = *dp;
          v.x &= ((mb & 1u) ? 0x0000FFFFu : 0u) | ((mb & 2u) ? 0xFFFF0000u : 0u);
          v.y &= ((mb & 4u) ? 0x0000FFFFu : 0u) | ((mb & 8u) ? 0xFFFF0000u : 0u);
          v.z &= ((mb & 16u) ? 0x0000FFFFu : 0u) | ((mb & 32u) ? 0xFFFF0000u : 0u);
          v.w &= ((mb & 64u) ? 0x0000FFFFu : 0u) | ((mb & 128u) ? 0xFFFF0000u : 0u);
          *dp = v;
        }
      }
    }
  }
}

__device__ __forceinline__ void lpt_slot_to_titj(int slot, int mt, int nt, int& ti, int& tj) {
  const int mf = mt - 1, nf = nt - 1;
  const int n_full = mf * nf;
  if (mf <= 0 || nf <= 0) {
    ti = slot / nt; tj = slot - ti * nt;
  } else if (slot < n_full) {
    ti = slot / nf; tj = slot - ti * nf;
  } else if (slot < n_full + mf) {
    ti = slot - n_full; tj = nf;
  } else if (slot < n_full + mf + nf) {
    ti = mf; tj = slot - n_full - mf;
  } else {
    ti = mf; tj = nf;
  }
}

__device__ __forceinline__ void swz2d_slot_to_titj(int slot, int mt, int nt, int& ti, int& tj) {
  constexpr int GM = 2;
  const int gr = slot / (GM * nt);
  const int rem = slot - gr * (GM * nt);
  const int m0 = gr * GM;
  const int h = (m0 + GM <= mt) ? GM : (mt - m0);
  tj = rem / h;
  ti = m0 + (rem - tj * h);
}

struct PipeState {
  int stage = 0;
  uint32_t phase = 0u;
  template <int ST>
  __device__ __forceinline__ void advance() {
    if (++stage == ST) { stage = 0; phase ^= 1u; }
  }
};

template <int TA, int TB, int NP_B, int POL_A, int POL_B>
__device__ __forceinline__ void issue_stage_tma(
    const CUtensorMap* map_a, const CUtensorMap* map_b,
    uint32_t s_base, uint32_t bar_full, int m0, int n0, int k0, int ch,
    int np_b_eff = NP_B) {
  expect_tx(bar_full, static_cast<uint32_t>(2 + np_b_eff) * 8192u);
  if constexpr (TA == 0) {
    load_3d_pol<POL_A>(map_a, s_base + 0u,    bar_full, k0, m0,      ch);
    load_3d_pol<POL_A>(map_a, s_base + 8192u, bar_full, k0, m0 + 64, ch);
  } else {
    load_3d_pol<POL_A>(map_a, s_base + 0u,    bar_full, m0,      k0, ch);
    load_3d_pol<POL_A>(map_a, s_base + 8192u, bar_full, m0 + 64, k0, ch);
  }
  for (int p = 0; p < np_b_eff; ++p) {
    const uint32_t dst = s_base + 16384u + static_cast<uint32_t>(p * 8192);
    if constexpr (TB == 0) {
      load_3d_pol<POL_B>(map_b, dst, bar_full, k0, n0 + p * 64, ch);
    } else {
      load_3d_pol<POL_B>(map_b, dst, bar_full, n0 + p * 64, k0, ch);
    }
  }
}

// Keeping wg_fence()/wg_commit() inside each branch prevents ptxas from injecting C7519/C7511.
template <int TA, int TB>
__device__ __forceinline__ void issue_wgmma_128_k64(
    float (&acc)[64], uint32_t sa_wg, uint32_t sb_p, bool zero_acc) {
  if (zero_acc) {
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t da = (TA == 0) ? desc_k128(sa_wg + static_cast<uint32_t>(kk * 32))
                                    : desc_mn128(sa_wg + static_cast<uint32_t>(kk * 2048), 16u);
      const uint64_t db = (TB == 0) ? desc_k128(sb_p + static_cast<uint32_t>(kk * 32))
                                    : desc_mn128(sb_p + static_cast<uint32_t>(kk * 2048), 8192u);
      if (kk == 0) mma_ss_n128_init<TA, TB>(acc, da, db);
      else mma_ss_n128_acc<TA, TB>(acc, da, db);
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
      mma_ss_n128_acc<TA, TB>(acc, da, db);
    }
    wg_commit();
  }
}

template <int TA, int TB>
__device__ __forceinline__ void issue_wgmma_256_k64(
    float (&acc0)[64], float (&acc1)[64], uint32_t sa_wg, uint32_t sb_p, bool zero_acc) {
  if (zero_acc) {
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t da = (TA == 0) ? desc_k128(sa_wg + static_cast<uint32_t>(kk * 32))
                                    : desc_mn128(sa_wg + static_cast<uint32_t>(kk * 2048), 16u);
      const uint64_t db0 = (TB == 0) ? desc_k128(sb_p + static_cast<uint32_t>(kk * 32))
                                     : desc_mn128(sb_p + static_cast<uint32_t>(kk * 2048), 8192u);
      const uint64_t db1 = (TB == 0) ? desc_k128(sb_p + 16384u + static_cast<uint32_t>(kk * 32))
                                     : desc_mn128(sb_p + 16384u + static_cast<uint32_t>(kk * 2048), 8192u);
      if (kk == 0) {
        mma_ss_n128_init<TA, TB>(acc0, da, db0);
        mma_ss_n128_init<TA, TB>(acc1, da, db1);
      } else {
        mma_ss_n128_acc<TA, TB>(acc0, da, db0);
        mma_ss_n128_acc<TA, TB>(acc1, da, db1);
      }
    }
    wg_commit();
  } else {
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t da = (TA == 0) ? desc_k128(sa_wg + static_cast<uint32_t>(kk * 32))
                                    : desc_mn128(sa_wg + static_cast<uint32_t>(kk * 2048), 16u);
      const uint64_t db0 = (TB == 0) ? desc_k128(sb_p + static_cast<uint32_t>(kk * 32))
                                     : desc_mn128(sb_p + static_cast<uint32_t>(kk * 2048), 8192u);
      const uint64_t db1 = (TB == 0) ? desc_k128(sb_p + 16384u + static_cast<uint32_t>(kk * 32))
                                     : desc_mn128(sb_p + 16384u + static_cast<uint32_t>(kk * 2048), 8192u);
      mma_ss_n128_acc<TA, TB>(acc0, da, db0);
      mma_ss_n128_acc<TA, TB>(acc1, da, db1);
    }
    wg_commit();
  }
}

// Epilogue with 0-sync, 0-SMEM-read, NaN-proof register bitwise masking before stsm_x4!
template <bool HAS_MASK, bool HAS_SCALE, bool STORE_EF, int WAIT_N>
__device__ __forceinline__ void store_epi_64x128_wg(
    const CUtensorMap* map_out, uint32_t s_epi_wg,
    float (&acc)[64], float out_scale, const uint32_t* sM, int L,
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
  uint64_t rmask = ~0ULL, cm0 = ~0ULL, cm1 = ~0ULL;
  uint32_t r0_all = 0xFFFFFFFFu, r1_all = 0xFFFFFFFFu;
  if constexpr (HAS_MASK) {
    if (any_dead_rt) {
      rmask = mask64_at(sM, m0 + wg_id * 64);
      cm0 = mask64_at(sM, n0);
      cm1 = mask64_at(sM, n0 + 64);
      const int rl0 = 16 * wiw + g8;
      r0_all = ((rmask >> rl0) & 1ULL) ? 0xFFFFFFFFu : 0u;
      r1_all = ((rmask >> (rl0 + 8)) & 1ULL) ? 0xFFFFFFFFu : 0u;
    }
  }
#pragma unroll
  for (int kq = 0; kq < 8; ++kq) {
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
        const uint64_t cm = (kq < 4) ? cm0 : cm1;
        const int cb = 16 * (kq & 3) + 2 * t4;
        const uint32_t cl0 = (((cm >> cb) & 1ULL) ? 0x0000FFFFu : 0u) |
                             (((cm >> (cb + 1)) & 1ULL) ? 0xFFFF0000u : 0u);
        const uint32_t cl1 = (((cm >> (cb + 8)) & 1ULL) ? 0x0000FFFFu : 0u) |
                             (((cm >> (cb + 9)) & 1ULL) ? 0xFFFF0000u : 0u);
        // Bitwise AND zeroes NaN bit patterns (0x7FC0) to exact +0.0 (0x0000).
        p0 &= (r0_all & cl0);
        p1 &= (r1_all & cl0);
        p2 &= (r0_all & cl1);
        p3 &= (r1_all & cl1);
      }
    }
    stsm_x4(s_epi_wg + static_cast<uint32_t>((kq >> 2) * 8192) +
                swz128(static_cast<uint32_t>(lrow), static_cast<uint32_t>((2 * (kq & 3) + lcol8) * 16)),
            p0, p1, p2, p3);
  }
  fence_proxy_async();
  named_sync(2 + wg_id, 128);
  if (w_tid == 0) {
    const int row0 = m0 + wg_id * 64;
    if (row0 < L) {
      store_3d_pol<STORE_EF>(map_out, s_epi_wg, n0, row0, ch);
      if (n0 + 64 < L) store_3d_pol<STORE_EF>(map_out, s_epi_wg + 8192u, n0 + 64, row0, ch);
    }
    // Unconditional commit keeps DB_EPI=2 bulk_wait_read<1> aligned 1:1 with epi_idx rotation.
    // PTX explicitly allows committing an empty bulk group when row0 >= L.
    bulk_commit();
  }
}

template <bool STORE_EF, int WAIT_N>
__device__ __forceinline__ void store_zero_64x128_wg(
    const CUtensorMap* map_out, uint8_t* raw, uint32_t s_base, uint32_t s_epi_wg,
    int L, int wg_id, int w_tid, int m0, int n0, int ch, bool need_wait_prev) {
  if (need_wait_prev) {
    if (w_tid == 0) bulk_wait_read<WAIT_N>();
    named_sync(2 + wg_id, 128);
  }
  uint4* p = reinterpret_cast<uint4*>(raw + (s_epi_wg - s_base));
#pragma unroll
  for (int i = w_tid; i < 1024; i += 128) p[i] = make_uint4(0u, 0u, 0u, 0u);
  fence_proxy_async();
  named_sync(2 + wg_id, 128);
  if (w_tid == 0) {
    const int row0 = m0 + wg_id * 64;
    if (row0 < L) {
      store_3d_pol<STORE_EF>(map_out, s_epi_wg, n0, row0, ch);
      if (n0 + 64 < L) store_3d_pol<STORE_EF>(map_out, s_epi_wg + 8192u, n0 + 64, row0, ch);
    }
    // Unconditional commit keeps DB_EPI=2 bulk_wait_read<1> aligned 1:1 with epi_idx rotation.
    bulk_commit();
  }
}

template <int TA, int TB, int BN, int ST, bool HAS_MASK, bool HAS_SCALE, bool STORE_EF, int DB_EPI, bool HALF_N_OPT = false>
__device__ __forceinline__ void consumer_run_tile(
    const CUtensorMap* map_out, uint8_t* raw, uint32_t s_base, uint32_t s_ab,
    uint32_t s_epi_base, uint32_t bar_full_base, uint32_t bar_empty_base,
    const uint32_t* sM, uint32_t k_dead_mask, bool any_dead_rt,
    int L, int ks_tot, float out_scale,
    int wg_id, int w_tid, int m0, int n0, int ch,
    PipeState& cons, int& epi_idx, bool& epi_primed) {
  constexpr int NP_B = BN / 64;
  constexpr uint32_t STG = static_cast<uint32_t>((2 + NP_B) * 8192);
  constexpr int WAIT_N = (DB_EPI > 1) ? 1 : 0;
  const bool half_n = HALF_N_OPT && (BN == 256) && (n0 + 128 >= L);

  if constexpr (HAS_MASK) {
    if (any_dead_rt) {
      const bool row_live = any_live_real_64(sM, m0, L) || any_live_real_64(sM, m0 + 64, L);
      bool col_live = any_live_real_64(sM, n0, L) || any_live_real_64(sM, n0 + 64, L);
      if constexpr (BN == 256) {
        if (!half_n) {
          col_live = col_live || any_live_real_64(sM, n0 + 128, L) || any_live_real_64(sM, n0 + 192, L);
        }
      }
      if (!row_live || !col_live) {
        const uint32_t ep0 = s_epi_base + static_cast<uint32_t>((BN == 128 && DB_EPI > 1 ? epi_idx : 0) * 32768 + wg_id * 16384);
        store_zero_64x128_wg<STORE_EF, WAIT_N>(map_out, raw, s_base, ep0, L, wg_id, w_tid, m0, n0, ch, epi_primed);
        if constexpr (BN == 256) {
          if (!half_n && n0 + 128 < L) {
            const uint32_t ep1 = (DB_EPI > 1) ? (ep0 + 32768u) : ep0;
            store_zero_64x128_wg<STORE_EF, WAIT_N>(map_out, raw, s_base, ep1, L, wg_id, w_tid, m0, n0 + 128, ch, (DB_EPI == 1) ? true : epi_primed);
          } else if constexpr (DB_EPI > 1) {
            if (w_tid == 0) bulk_commit();
          }
        } else if constexpr (DB_EPI > 1) {
          epi_idx ^= 1;
        }
        epi_primed = true;
        return;
      }
    }
  }

  // First live k-stage writes acc0/acc1 via output-only "=f" mma_ss_n128_init (scale_d=0);
  // accumulators are never read unless prev_s >= 0 (at least one live k-stage executed).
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
      wait_bar(bar_full_base + 8u * static_cast<uint32_t>(s), p);
      const uint32_t stg_off = s_ab + static_cast<uint32_t>(s) * STG;
      if (check_k_dead && ((k_dead_mask & (1u << k)) != 0u)) {
        const uint64_t km = mask64_at(sM, k0);
        if (km != ~0ULL) {
          fence_proxy_async();
          uint8_t* stg_ptr = raw + (stg_off - s_base);
          sanitize_k_panel_swz128<TA == 1>(stg_ptr + static_cast<uint32_t>(wg_id * 8192), km, w_tid);
          if (BN == 128 || half_n) {
            sanitize_k_panel_swz128<TB == 1>(stg_ptr + 16384u + static_cast<uint32_t>(wg_id * 8192), km, w_tid);
          } else {
            sanitize_k_panel_swz128<TB == 1>(stg_ptr + 16384u + static_cast<uint32_t>(wg_id * 16384), km, w_tid);
            sanitize_k_panel_swz128<TB == 1>(stg_ptr + 24576u + static_cast<uint32_t>(wg_id * 16384), km, w_tid);
          }
          fence_proxy_async();
          named_sync(1, 256);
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
      if (prev_s >= 0 && w_tid == 0) arrive(bar_empty_base + 8u * static_cast<uint32_t>(prev_s));
      prev_s = s;
      cons.template advance<ST>();
    }
  };

  if constexpr (HAS_MASK) {
    if (any_dead_rt) run_k_body(true);
    else run_k_body(false);
  } else {
    run_k_body(false);
  }

  const uint32_t ep0 = s_epi_base + static_cast<uint32_t>((BN == 128 && DB_EPI > 1 ? epi_idx : 0) * 32768 + wg_id * 16384);
  if (prev_s >= 0) {
    wg_wait<0>();
    if (w_tid == 0) arrive(bar_empty_base + 8u * static_cast<uint32_t>(prev_s));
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

template <int TA, int TB, int BN, int ST, int POL_A, int POL_B, bool HAS_MASK, bool HALF_N_OPT = false>
__device__ __forceinline__ void producer_run_tile(
    const CUtensorMap* map_a, const CUtensorMap* map_b,
    uint32_t s_ab, uint32_t bar_full_base, uint32_t bar_empty_base,
    const uint32_t* sM, bool any_dead_rt, int L, int ks_tot, int m0, int n0, int ch,
    PipeState& prod) {
  constexpr int NP_B = BN / 64;
  constexpr uint32_t STG = static_cast<uint32_t>((2 + NP_B) * 8192);
  const bool half_n = HALF_N_OPT && (BN == 256) && (n0 + 128 >= L);
  const int np_b_eff = half_n ? 2 : NP_B;
  if constexpr (HAS_MASK) {
    if (any_dead_rt) {
      const bool row_live = any_live_real_64(sM, m0, L) || any_live_real_64(sM, m0 + 64, L);
      bool col_live = any_live_real_64(sM, n0, L) || any_live_real_64(sM, n0 + 64, L);
      if constexpr (BN == 256) {
        if (!half_n) {
          col_live = col_live || any_live_real_64(sM, n0 + 128, L) || any_live_real_64(sM, n0 + 192, L);
        }
      }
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
    const uint32_t ep = prod.phase;
    wait_bar(bar_empty_base + 8u * static_cast<uint32_t>(s), ep);
    issue_stage_tma<TA, TB, NP_B, POL_A, POL_B>(
        map_a, map_b, s_ab + static_cast<uint32_t>(s) * STG,
        bar_full_base + 8u * static_cast<uint32_t>(s), m0, n0, k0, ch, np_b_eff);
    prod.template advance<ST>();
  }
}

#endif  // __CUDA_ARCH__ == 900

template <int BN, int ST, int DB_EPI>
struct WsCfg {
  static constexpr int NP_B = BN / 64;
  static constexpr int NTHR = 384;
  static constexpr int STG = (2 + NP_B) * 8192;
  static constexpr int AB_BYTES = ST * STG;
  static constexpr int EPI_BYTES = DB_EPI * 32768;
  static constexpr int META_OFF = AB_BYTES + EPI_BYTES;
  static constexpr int MASK_OFF = META_OFF + 256;
  static constexpr int SMEM = META_OFF + 1024;
  static_assert(BN == 128 || BN == 256, "BN in {128, 256}");
  static_assert(SMEM <= kMaxSmem, "SMEM exceeds 227 KiB Hopper cap");
};

// ---------------------------------------------------------------------------
// Kernel 1: K2 Forward (128x{128,256}x64 TMA-3D WGMMA Warp-Specialized)
// ---------------------------------------------------------------------------
template <int TA, int TB, int BN, int ST, int DB_EPI, bool HAS_MASK, bool HAS_SCALE, bool STORE_EF, int POL_AB, int SCHED>
__global__ void __launch_bounds__(384)
tm_k2_tma_ws_fwd(
    int L, int mt, int nt, int ntiles, float out_scale,
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b,
    const __grid_constant__ CUtensorMap map_out,
    const uint8_t* __restrict__ mask_u8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using Cfg = WsCfg<BN, ST, DB_EPI>;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t s_base = sa(raw);
  const uint32_t s_ab = s_base;
  const uint32_t s_epi = s_base + Cfg::AB_BYTES;
  const uint32_t bar_full = s_base + Cfg::META_OFF;
  const uint32_t bar_empty = bar_full + 8u * ST;
  uint32_t* sM = reinterpret_cast<uint32_t*>(raw + Cfg::MASK_OFF);
  uint32_t* sKDead = sM + 64;
  uint32_t* sAnyDead = sM + 65;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int w_tid = tid & 127;
  const int ks_tot = (L + 63) >> 6;
  const int mn = mt * nt;

  if (tid == 0) {
    uint64_t* bf_p = reinterpret_cast<uint64_t*>(raw + Cfg::META_OFF);
    uint64_t* be_p = bf_p + ST;
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      bar_init(bf_p + s, 1u);
      bar_init(be_p + s, 2u);
    }
    bar_init_fence();
  }
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (HAS_MASK) {
    if (mask_u8 != nullptr) {
      init_mask_2048_pad1(sM, sKDead, sAnyDead, L, mask_u8, tid);
    } else if (tid == 0) {
      *sKDead = 0u;
      *sAnyDead = 0u;
    }
  }
  __syncthreads();
  const uint32_t k_dead_mask = HAS_MASK ? *sKDead : 0u;
  const bool any_dead_rt = HAS_MASK && (*sAnyDead != 0u);

  auto decode_tile = [&](int idx, int& ch, int& m0, int& n0) {
    ch = idx / mn;
    const int slot = idx - ch * mn;
    int ti = 0, tj = 0;
    if constexpr (SCHED == 1) lpt_slot_to_titj(slot, mt, nt, ti, tj);
    else if constexpr (SCHED == 2) swz2d_slot_to_titj(slot, mt, nt, ti, tj);
    else { ti = slot / nt; tj = slot - ti * nt; }
    m0 = ti * 128;
    n0 = tj * BN;
  };

  if (wg == 0) {
    reg_dealloc<40>();
    if (w_tid == 0) {
      prefetch_map(&map_a);
      prefetch_map(&map_b);
      PipeState prod{0, 1u};
#pragma unroll 1
      for (int idx = static_cast<int>(blockIdx.x); idx < ntiles; idx += static_cast<int>(gridDim.x)) {
        int ch = 0, m0 = 0, n0 = 0;
        decode_tile(idx, ch, m0, n0);
        producer_run_tile<TA, TB, BN, ST, POL_AB, POL_AB, HAS_MASK>(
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
    decode_tile(idx, ch, m0, n0);
    consumer_run_tile<TA, TB, BN, ST, HAS_MASK, HAS_SCALE, STORE_EF, DB_EPI>(
        &map_out, raw, s_base, s_ab, s_epi, bar_full, bar_empty,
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
// Kernel 2: B2 Joint dA+dB (16-ch L2-reuse grouped launch; each grad loads dT)
// ---------------------------------------------------------------------------
template <bool OUTGOING, int BN, int ST, int DB_EPI, bool HAS_MASK, bool HAS_SCALE, bool STORE_EF, int POL_DT, int SCHED, int GRP = 16, bool HALF_N_OPT = false>
__global__ void __launch_bounds__(384)
tm_b2_tma_ws_joint_dadb(
    int L, int mt, int nt, int ntotal, float out_scale,
    const __grid_constant__ CUtensorMap map_dt,
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_b,
    const __grid_constant__ CUtensorMap map_da,
    const __grid_constant__ CUtensorMap map_db,
    const uint8_t* __restrict__ mask_u8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using Cfg = WsCfg<BN, ST, DB_EPI>;
  constexpr int TA0 = 0;
  constexpr int TB0 = OUTGOING ? 1 : 0;
  constexpr int TA1 = OUTGOING ? 1 : 0;
  constexpr int TB1 = 1;

  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t s_base = sa(raw);
  const uint32_t s_ab = s_base;
  const uint32_t s_epi = s_base + Cfg::AB_BYTES;
  const uint32_t bar_full = s_base + Cfg::META_OFF;
  const uint32_t bar_empty = bar_full + 8u * ST;
  uint32_t* sM = reinterpret_cast<uint32_t*>(raw + Cfg::MASK_OFF);
  uint32_t* sKDead = sM + 64;
  uint32_t* sAnyDead = sM + 65;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int w_tid = tid & 127;
  const int ks_tot = (L + 63) >> 6;
  const int mn = mt * nt;
  const int g_one = GRP * mn;

  if (tid == 0) {
    uint64_t* bf_p = reinterpret_cast<uint64_t*>(raw + Cfg::META_OFF);
    uint64_t* be_p = bf_p + ST;
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      bar_init(bf_p + s, 1u);
      bar_init(be_p + s, 2u);
    }
    bar_init_fence();
  }
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (HAS_MASK) {
    if (mask_u8 != nullptr) {
      init_mask_2048_pad1(sM, sKDead, sAnyDead, L, mask_u8, tid);
    } else if (tid == 0) {
      *sKDead = 0u;
      *sAnyDead = 0u;
    }
  }
  __syncthreads();
  const uint32_t k_dead_mask = HAS_MASK ? *sKDead : 0u;
  const bool any_dead_rt = HAS_MASK && (*sAnyDead != 0u);

  auto decode_joint = [&](int idx, int& ch, int& is_db, int& m0, int& n0) {
    int slot = 0;
    if constexpr (SCHED == 4 || SCHED == 5) {
      // W13B-2: ch outer (1-ch fits in 50 MiB L2 for all L<=2048), is_db mid, col-major (4) / snaked col-major (5)
      // so concurrent CTAs share the 32 KiB/stage B operand (dT on incoming; B/A on outgoing).
      const int cp = idx / mn;
      slot = idx - cp * mn;
      ch = cp >> 1;
      is_db = cp & 1;
      const int tj = slot / mt;
      const int ri = slot - tj * mt;
      const int ti = (SCHED == 5 && (tj & 1) != 0) ? (mt - 1 - ri) : ri;
      m0 = ti * 128;
      n0 = tj * BN;
      return;
    } else if constexpr (SCHED == 0 || SCHED == 3) {
      const int base = idx >> 1;
      is_db = idx & 1;
      const int g = base / g_one;
      const int rem = base - g * g_one;
      slot = rem / GRP;
      const int cin = rem - slot * GRP;
      ch = g * GRP + cin;
    } else if constexpr (SCHED == 1) {
      const int g = idx / (g_one * 2);
      const int rem = idx - g * (g_one * 2);
      const int cin_pair = rem / mn;
      slot = rem - cin_pair * mn;
      const int cin = cin_pair >> 1;
      is_db = cin_pair & 1;
      ch = g * GRP + cin;
    } else {
      const int base = idx >> 1;
      is_db = idx & 1;
      const int g = base / g_one;
      const int rem = base - g * g_one;
      const int cin = rem / mn;
      slot = rem - cin * mn;
      ch = g * GRP + cin;
    }
    int ti = 0, tj = 0;
    if constexpr (SCHED == 3) swz2d_slot_to_titj(slot, mt, nt, ti, tj);
    else lpt_slot_to_titj(slot, mt, nt, ti, tj);
    m0 = ti * 128;
    n0 = tj * BN;
  };

  if (wg == 0) {
    reg_dealloc<40>();
    if (w_tid == 0) {
      prefetch_map(&map_dt);
      prefetch_map(&map_a);
      prefetch_map(&map_b);
      PipeState prod{0, 1u};
#pragma unroll 1
      for (int idx = static_cast<int>(blockIdx.x); idx < ntotal; idx += static_cast<int>(gridDim.x)) {
        int ch = 0, is_db = 0, m0 = 0, n0 = 0;
        decode_joint(idx, ch, is_db, m0, n0);
        if (ch >= kC) continue;
        if (!is_db) {
          if constexpr (OUTGOING) {
            producer_run_tile<TA0, TB0, BN, ST, POL_DT, 0, HAS_MASK, HALF_N_OPT>(
                &map_dt, &map_b, s_ab, bar_full, bar_empty, sM, any_dead_rt, L, ks_tot, m0, n0, ch, prod);
          } else {
            producer_run_tile<TA0, TB0, BN, ST, 0, POL_DT, HAS_MASK, HALF_N_OPT>(
                &map_b, &map_dt, s_ab, bar_full, bar_empty, sM, any_dead_rt, L, ks_tot, m0, n0, ch, prod);
          }
        } else {
          if constexpr (OUTGOING) {
            producer_run_tile<TA1, TB1, BN, ST, POL_DT, 0, HAS_MASK, HALF_N_OPT>(
                &map_dt, &map_a, s_ab, bar_full, bar_empty, sM, any_dead_rt, L, ks_tot, m0, n0, ch, prod);
          } else {
            producer_run_tile<TA1, TB1, BN, ST, 0, POL_DT, HAS_MASK, HALF_N_OPT>(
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
    decode_joint(idx, ch, is_db, m0, n0);
    if (ch >= kC) continue;
    if (!is_db) {
      consumer_run_tile<TA0, TB0, BN, ST, HAS_MASK, HAS_SCALE, STORE_EF, DB_EPI, HALF_N_OPT>(
          &map_da, raw, s_base, s_ab, s_epi, bar_full, bar_empty,
          sM, k_dead_mask, any_dead_rt, L, ks_tot, out_scale, wg_id, w_tid, m0, n0, ch, cons, epi_idx, epi_primed);
    } else {
      consumer_run_tile<TA1, TB1, BN, ST, HAS_MASK, HAS_SCALE, STORE_EF, DB_EPI, HALF_N_OPT>(
          &map_db, raw, s_base, s_ab, s_epi, bar_full, bar_empty,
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
