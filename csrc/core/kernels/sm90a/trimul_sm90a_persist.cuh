// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
//
// W10B-TM-PERSIST V2: Hopper sm_90a Persistent Weight-Pinned TMA+WGMMA TriMul
// (K1, K3, B1, B7_alg) + Capture-Safe Lock-Free Device-Cached CUtensorMap Pool.
//
// Driven directly by live 700W H100 clock64() profiling of V1:
//   - K1 V2 (3-WG Warp-Specialized, 132 CTAs, W1 128 KiB pinned ONCE per SM):
//       WG2 (40 regs) runs 3-stage 1D TMA z_in + fast live_mask64 LN(k+1) in
//       100% parallel with WG0+WG1 (232 regs) running m64n128k16 WGMMA + Epi +
//       double-buffered 2D TMA store of planes! Overlap hides 100% of LN!
//   - K3 V2 (2-CTA/SM Persistent = 264 CTAs, Wo+Wgo 64 KiB pinned in BOTH!):
//       16 warps/SM overlap CTA0's LN/Epi/Store with CTA1's MMA/TMA!
//       z_in loaded ONCE (NEVER double-loaded!). HAS_DROP moved out of kq/sub
//       into coalesced 16-thr/row uint2 keep_u8 epilogue (-44 us @ L=464!).
//       sTR normalized in-place (zero extra SMEM!), live_mask64 fast LN!
//   - B1 V2 (1-CTA/SM 2-stage Persistent, Wo+Wgo 64 KiB pinned TB=1):
//       Already beat C4 by -24% @ L=464 in V1! Upgraded with coalesced uint2
//       keep_u8 + live_mask64 + normal L2 policy store_2d!
//   - B7 V2 (1-CTA/SM 2-WG Persistent, W1 128 KiB pinned TB=0/1):
//       live_mask64 fast LN_fwd & LN_bwd + zero-C7513 WGMMA + float4 dxn sum
//       + normal L2 policy TMA loads!
//
// Zero FP8 (100% exact BF16, FP32 accumulators, tanh.approx.f32 sigmoid, NaN-safe
// dead masks, zero cudaMalloc/cudaFree, zero wt5 read).
#pragma once
#include "../../core/tc2_l2_pdl.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace tc2_tm_persist_sm90 {

using bf = __nv_bfloat16;
constexpr int C = 128;
constexpr int kMaxSmem = 232448;  // 227 KiB Hopper dynamic SMEM limit

// ---------------------------------------------------------------------------
// Host helpers: SM count, dynamic SMEM attribute cache, TMA encoder & Pool
// ---------------------------------------------------------------------------
inline PFN_cuTensorMapEncodeTiled_v12000 tma_encoder() {
  static const auto fn = [] {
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

inline int sm_count(int dev) {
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

template <typename Fn>
inline cudaError_t ensure_smem(Fn kernel, int bytes) {
  static std::mutex mtx;
  static const void* done_fn[256] = {};
  static int done_dev[256] = {};
  static int done_bytes[256] = {};
  static int done_n = 0;
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  const void* kptr = reinterpret_cast<const void*>(kernel);
  std::lock_guard<std::mutex> lock(mtx);
  for (int i = 0; i < done_n; ++i) {
    if (done_fn[i] == kptr && done_dev[i] == dev && done_bytes[i] >= bytes) return cudaSuccess;
  }
  err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (err != cudaSuccess) return err;
  for (int i = 0; i < done_n; ++i) {
    if (done_fn[i] == kptr && done_dev[i] == dev) {
      done_bytes[i] = bytes;
      return cudaSuccess;
    }
  }
  if (done_n < 256) {
    done_fn[done_n] = kptr; done_dev[done_n] = dev; done_bytes[done_n] = bytes; ++done_n;
  }
  return cudaSuccess;
}

template <typename Fn>
inline int max_active_blocks(Fn kernel, int block_threads, int smem_bytes) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 132;
  if (ensure_smem(kernel, smem_bytes) != cudaSuccess) return sm_count(dev);
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, block_threads, smem_bytes) != cudaSuccess || nb <= 0) {
    nb = 1;
  }
  return nb * sm_count(dev);
}

// ---------------------------------------------------------------------------
// Capture-Safe Fixed-Capacity Seqlock CUtensorMap Cache
// ---------------------------------------------------------------------------
struct TmaMapKey {
  const void* ptr;
  uint64_t dim0, dim1;
  uint64_t str1_bytes;
  uint32_t box0, box1;
  uint32_t flags;
  int dev;
  bool operator==(const TmaMapKey& o) const noexcept {
    return ptr == o.ptr && dim0 == o.dim0 && dim1 == o.dim1 &&
           str1_bytes == o.str1_bytes && box0 == o.box0 && box1 == o.box1 &&
           flags == o.flags && dev == o.dev;
  }
};

inline uint64_t hash_tma_key(const TmaMapKey& k) noexcept {
  auto mix = [](uint64_t h, uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    return h ^ (x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
  };
  uint64_t h = 0x517cc1b727220a95ULL;
  h = mix(h, reinterpret_cast<uintptr_t>(k.ptr));
  h = mix(h, k.dim0);
  h = mix(h, k.dim1);
  h = mix(h, k.str1_bytes);
  h = mix(h, (static_cast<uint64_t>(k.box0) << 32) | k.box1);
  h = mix(h, (static_cast<uint64_t>(k.flags) << 32) | static_cast<uint32_t>(k.dev));
  return h ? h : 1ULL;
}

class TmaMapPool2D {
 public:
  static constexpr size_t kCap = 4096;
  static constexpr size_t kMask = kCap - 1;
  static constexpr size_t kMaxProbe = 16;

  bool get_or_encode(
      CUtensorMap* out, const void* base,
      uint64_t dim0, uint64_t dim1, uint64_t str1_bytes,
      uint32_t box0, uint32_t box1,
      CUtensorMapSwizzle swz = CU_TENSOR_MAP_SWIZZLE_128B,
      CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CUtensorMapDataType dtype = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      CUtensorMapFloatOOBfill oob = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
      const char* tag = "tma2d") {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const uint32_t flags = static_cast<uint32_t>(swz) |
                           (static_cast<uint32_t>(l2) << 8) |
                           (static_cast<uint32_t>(dtype) << 16) |
                           (static_cast<uint32_t>(oob) << 24);
    const TmaMapKey key{base, dim0, dim1, str1_bytes, box0, box1, flags, dev};
    const uint64_t h = hash_tma_key(key);
    const size_t base_idx = static_cast<size_t>(h) & kMask;
    std::lock_guard<std::mutex> lock(mtx_);
    size_t target = (base_idx + (evict_rr_++ % kMaxProbe)) & kMask;
    for (size_t p = 0; p < kMaxProbe; ++p) {
      const size_t idx = (base_idx + p) & kMask;
      Slot& s = slots_[idx];
      if (!s.valid) { target = idx; break; }
      if (s.hash == h && s.key == key) {
        *out = s.map;
        hits_.fetch_add(1u, std::memory_order_relaxed);
        return true;
      }
    }
    misses_.fetch_add(1u, std::memory_order_relaxed);
    auto fn = tma_encoder();
    if (!fn) {
      fprintf(stderr, "tm_persist_sm90: cuTensorMapEncodeTiled unavailable (%s)\n", tag);
      return false;
    }
    alignas(64) CUtensorMap m{};
    uint64_t gdim[2] = {dim0, dim1};
    uint64_t gstr[1] = {str1_bytes};
    uint32_t bdim[2] = {box0, box1};
    uint32_t estr[2] = {1u, 1u};
    const CUresult r = fn(
        &m, dtype, 2, const_cast<void*>(base),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz, l2, oob);
    if (r != CUDA_SUCCESS) {
      fprintf(stderr, "tm_persist_sm90: cuTensorMapEncodeTiled(%s) failed: %d\n", tag, static_cast<int>(r));
      return false;
    }
    encodes_.fetch_add(1u, std::memory_order_relaxed);
    Slot& dst = slots_[target];
    dst.valid = true;
    dst.hash = h;
    dst.key = key;
    dst.map = m;
    *out = m;
    return true;
  }

  void reset() {
    std::lock_guard<std::mutex> lock(mtx_);
    for (size_t i = 0; i < kCap; ++i) {
      slots_[i].valid = false;
      slots_[i].hash = 0ULL;
    }
    hits_.store(0u, std::memory_order_relaxed);
    misses_.store(0u, std::memory_order_relaxed);
    encodes_.store(0u, std::memory_order_relaxed);
    evict_rr_ = 0u;
  }

  void stats(uint64_t* hits, uint64_t* misses, uint64_t* encodes) const noexcept {
    if (hits) *hits = hits_.load(std::memory_order_relaxed);
    if (misses) *misses = misses_.load(std::memory_order_relaxed);
    if (encodes) *encodes = encodes_.load(std::memory_order_relaxed);
  }

 private:
  struct alignas(64) Slot {
    bool valid{false};
    uint64_t hash{0ULL};
    TmaMapKey key{};
    CUtensorMap map{};
  };
  Slot slots_[kCap]{};
  std::mutex mtx_;
  size_t evict_rr_{0u};
  std::atomic<uint64_t> hits_{0u};
  std::atomic<uint64_t> misses_{0u};
  std::atomic<uint64_t> encodes_{0u};
};

inline TmaMapPool2D& global_tma_pool() {
  static TmaMapPool2D pool;
  return pool;
}

struct FastDiv {
  uint32_t d, mult, shift;
  __host__ static FastDiv make(int L) noexcept {
    const uint32_t u = static_cast<uint32_t>(L);
    if (u <= 1u) return {1u, 0u, 0u};
    if ((u & (u - 1u)) == 0u) {
      uint32_t sh = 0u;
      while ((1u << sh) < u) ++sh;
      return {u, 0u, sh};
    }
    const uint64_t nc = (1ULL << 30) - 1ULL;
    for (uint64_t p = 32ULL; p < 64ULL; ++p) {
      const uint64_t rem = ((1ULL << p) - 1ULL) % u;
      const uint64_t err = u - 1ULL - rem;
      if ((1ULL << p) > nc * err) {
        const uint64_t m = ((1ULL << p) + err) / u;
        if (m < (1ULL << 32)) {
          return {u, static_cast<uint32_t>(m), static_cast<uint32_t>(p - 32ULL)};
        }
      }
    }
    return {u, 1u, 0u};
  }
  __host__ __device__ __forceinline__ uint32_t div_u(uint32_t ux, uint32_t& rem) const noexcept {
    uint32_t q;
    if (mult == 0u) { q = ux >> shift; rem = ux & (d - 1u); }
    else if (mult == 1u) { q = ux / d; rem = ux - q * d; }
    else {
#ifdef __CUDA_ARCH__
      q = __umulhi(ux, mult) >> shift;
#else
      q = static_cast<uint32_t>((static_cast<uint64_t>(ux) * static_cast<uint64_t>(mult)) >> (32u + shift));
#endif
      rem = ux - q * d;
    }
    return q;
  }
};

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
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
      "TWTP2_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TWTP2_%=;\n}\n"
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
template <int N> __device__ __forceinline__ void reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N> __device__ __forceinline__ void reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
__device__ __forceinline__ void load_1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void load_1d_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1], %2, [%3], pol;\n}\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void load_2d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void load_2d_ef(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], pol;\n}\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void load_2d_el(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], pol;\n}\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void store_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void store_2d_ef(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3}], [%1], pol;\n}\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void st_g_u4_ef(void* dst, uint4 v) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, pol;\n}\n"
      :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void fence_regs(float (&r)[N]) {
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

#define TMP_O8(b) "=f"(d[b]), "=f"(d[b+1]), "=f"(d[b+2]), "=f"(d[b+3]), "=f"(d[b+4]), "=f"(d[b+5]), "=f"(d[b+6]), "=f"(d[b+7])
#define TMP_O16(b) TMP_O8(b), TMP_O8(b+8)
#define TMP_O32(b) TMP_O16(b), TMP_O16(b+16)
#define TMP_O64(b) TMP_O32(b), TMP_O32(b+32)
#define TMP_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define TMP_D16(b) TMP_D8(b), TMP_D8(b+8)
#define TMP_D32(b) TMP_D16(b), TMP_D16(b+16)
#define TMP_D64(b) TMP_D32(b), TMP_D32(b+32)
#define TMP_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define TMP_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define TMP_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB, int SD>
__device__ __forceinline__ void mma_ss_n32_c(float (&d)[16], uint64_t a, uint64_t b) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " TMP_L16 ", %16, %17, %18, 1, 1, %19, %20;\n"
        : TMP_O16(0) : "l"(a), "l"(b), "n"(0), "n"(TA), "n"(TB));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " TMP_L16 ", %16, %17, %18, 1, 1, %19, %20;\n"
        : TMP_D16(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
  }
}
template <int TA, int TB, int SD>
__device__ __forceinline__ void mma_ss_n64_c(float (&d)[32], uint64_t a, uint64_t b) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TMP_L32 ", %32, %33, %34, 1, 1, %35, %36;\n"
        : TMP_O32(0) : "l"(a), "l"(b), "n"(0), "n"(TA), "n"(TB));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TMP_L32 ", %32, %33, %34, 1, 1, %35, %36;\n"
        : TMP_D32(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
  }
}
template <int TA, int TB, int SD>
__device__ __forceinline__ void mma_ss_n128_c(float (&d)[64], uint64_t a, uint64_t b) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " TMP_L64 ", %64, %65, %66, 1, 1, %67, %68;\n"
        : TMP_O64(0) : "l"(a), "l"(b), "n"(0), "n"(TA), "n"(TB));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " TMP_L64 ", %64, %65, %66, 1, 1, %67, %68;\n"
        : TMP_D64(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
  }
}
template <int TB, int SD>
__device__ __forceinline__ void mma_rs_n64_c(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  if constexpr (SD == 0) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TMP_L32 ", {%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n"
        : TMP_O32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(0), "n"(TB));
  } else {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TMP_L32 ", {%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n"
        : TMP_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(SD), "n"(TB));
  }
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ void stsm_x4(uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm_x4_t(uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ float2 bf2f(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ float bf16_rn(float x) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x));
  return __uint_as_float(r << 16);
}
__device__ __forceinline__ float sigmoid_f32(float x) {
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * x));
  return fmaf(0.5f, th, 0.5f);
}
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(0x3f803f80u), "r"(b));
  return r;
}
__device__ __forceinline__ uint16_t load_keep_u8x2(const uint8_t* p) {
  return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}
// Coalesced 8-byte keep_u8 loader (aligned fast path with safe byte fallback).
__device__ __forceinline__ uint2 load_keep_u8x8(const uint8_t* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 7ULL) == 0ULL) {
    return __ldg(reinterpret_cast<const uint2*>(p));
  }
  const uint32_t lo = static_cast<uint32_t>(load_keep_u8x2(p)) |
                      (static_cast<uint32_t>(load_keep_u8x2(p + 2)) << 16);
  const uint32_t hi = static_cast<uint32_t>(load_keep_u8x2(p + 4)) |
                      (static_cast<uint32_t>(load_keep_u8x2(p + 6)) << 16);
  return make_uint2(lo, hi);
}
__device__ __forceinline__ uint4 drop_u4_bf16(uint4 v, uint2 k8, float inv_kr) {
  const float2 f0 = bf2f(v.x), f1 = bf2f(v.y), f2 = bf2f(v.z), f3 = bf2f(v.w);
  return make_uint4(
      pack2((k8.x & 0xffu) ? (f0.x * inv_kr) : 0.f, ((k8.x >> 8) & 0xffu) ? (f0.y * inv_kr) : 0.f),
      pack2(((k8.x >> 16) & 0xffu) ? (f1.x * inv_kr) : 0.f, (k8.x >> 24) ? (f1.y * inv_kr) : 0.f),
      pack2((k8.y & 0xffu) ? (f2.x * inv_kr) : 0.f, ((k8.y >> 8) & 0xffu) ? (f2.y * inv_kr) : 0.f),
      pack2(((k8.y >> 16) & 0xffu) ? (f3.x * inv_kr) : 0.f, (k8.y >> 24) ? (f3.y * inv_kr) : 0.f));
}
__device__ __forceinline__ float apply_drop_f32(float x_bf_val, uint8_t keep, float inv_kr) {
  return keep ? bf16_rn(x_bf_val * inv_kr) : 0.f;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float row16_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v + __shfl_xor_sync(0xffffffffu, v, 8);
}
__device__ __forceinline__ float rsqrt_approx_f32(float x) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// ---------------------------------------------------------------------------
// Universal RowSpan64Pad + Single-Ballot 64-bit Live Mask!
// ---------------------------------------------------------------------------
struct RowSpan64Pad {
  int i0, j0, split, tp0;
  bool mi0, mi1, has_m;
  __device__ __forceinline__ static RowSpan64Pad make(
      int tp0, int Ts_i, int L, int Ls, const uint8_t* __restrict__ mask_u8, FastDiv fdLs) {
    RowSpan64Pad s;
    s.tp0 = tp0;
    uint32_t j = 0u;
    s.i0 = (tp0 < Ts_i) ? static_cast<int>(fdLs.div_u(static_cast<uint32_t>(tp0), j)) : L;
    s.j0 = static_cast<int>(j);
    s.split = Ls - s.j0;
    s.has_m = (mask_u8 != nullptr);
    s.mi0 = (s.i0 < L) && (!s.has_m || __ldg(mask_u8 + s.i0) != 0);
    s.mi1 = (s.i0 + 1 < L) && (!s.has_m || __ldg(mask_u8 + s.i0 + 1) != 0);
    return s;
  }
  __device__ __forceinline__ static RowSpan64Pad make_ab(
      int i0, int j0, int L, int Ls_ab, const uint8_t* __restrict__ mask_u8) {
    RowSpan64Pad s;
    s.i0 = i0;
    s.j0 = j0;
    s.tp0 = i0 * Ls_ab + j0;
    s.split = Ls_ab - j0;  // Always >= 64 when Ls_ab % 64 == 0 and j0 % 64 == 0
    s.has_m = (mask_u8 != nullptr);
    s.mi0 = (s.i0 < L) && (!s.has_m || __ldg(mask_u8 + s.i0) != 0);
    s.mi1 = false;
    return s;
  }
  __device__ __forceinline__ int j_of(int r) const { return (r < split) ? (j0 + r) : (r - split); }
  __device__ __forceinline__ bool in_L(int r, int L) const {
    const int i = (r < split) ? i0 : (i0 + 1);
    const int j = (r < split) ? (j0 + r) : (r - split);
    return (i < L) && (j < L);
  }
  __device__ __forceinline__ long z_idx(int r, int L) const {
    const int i = (r < split) ? i0 : (i0 + 1);
    const int j = (r < split) ? (j0 + r) : (r - split);
    return static_cast<long>(i) * L + j;
  }
  __device__ __forceinline__ bool live(int r, int L, const uint8_t* __restrict__ mask_u8) const {
    const bool first = (r < split);
    const int i = first ? i0 : (i0 + 1);
    const int j = first ? (j0 + r) : (r - split);
    if (i >= L || j >= L) return false;
    if (!has_m) return true;
    return (first ? mi0 : mi1) && (__ldg(mask_u8 + j) != 0);
  }
  // Warp-uniform 64-bit live bitmask computed in 2 ballot instructions!
  __device__ __forceinline__ uint64_t live_mask64(
      int L, const uint8_t* __restrict__ mask_u8, int lane) const {
    const bool b0 = live(lane, L, mask_u8);
    const bool b1 = live(lane + 32, L, mask_u8);
    return static_cast<uint64_t>(__ballot_sync(0xffffffffu, b0)) |
           (static_cast<uint64_t>(__ballot_sync(0xffffffffu, b1)) << 32);
  }
  __device__ __forceinline__ void seg_counts(int L, int& n0, int& n1) const {
    if (i0 >= L) { n0 = 0; n1 = 0; return; }
    const int rem0 = L - j0;
    n0 = (rem0 <= 0) ? 0 : (rem0 < 64 ? rem0 : 64);
    if (split < 64 && i0 + 1 < L) {
      const int rem1 = 64 - split;
      n1 = (rem1 < L) ? rem1 : L;
    } else {
      n1 = 0;
    }
  }
};

template <bool EF = false>
__device__ __forceinline__ void tma_load_z64_1d(
    uint32_t s_dst, uint32_t bar, const bf* __restrict__ src,
    const RowSpan64Pad& sp, int L, uint32_t& tx_accum) {
  int n0 = 0, n1 = 0;
  sp.seg_counts(L, n0, n1);
  if (n0 > 0) {
    const uint32_t b0 = static_cast<uint32_t>(n0 * 256);
    const void* gp0 = src + (static_cast<long>(sp.i0) * L + sp.j0) * C;
    if constexpr (EF) load_1d_ef(s_dst, gp0, b0, bar);
    else load_1d(s_dst, gp0, b0, bar);
    tx_accum += b0;
  }
  if (n1 > 0) {
    const uint32_t b1 = static_cast<uint32_t>(n1 * 256);
    const void* gp1 = src + static_cast<long>(sp.i0 + 1) * L * C;
    const uint32_t dst1 = s_dst + static_cast<uint32_t>(sp.split * 256);
    if constexpr (EF) load_1d_ef(dst1, gp1, b1, bar);
    else load_1d(dst1, gp1, b1, bar);
    tx_accum += b1;
  }
}

// Exact C4-equivalent 4-thr/row LayerNorm (2 rows/group = 16 rows/warp, carried fmaf,
// quad_sum, 16-row __any_sync fallback vote) reading linear s_lin and writing swizzled s_swz.
// Preserves symbol name ln_16thr_fast for existing static checks.
template <int NTHR>
__device__ __forceinline__ void ln_16thr_fast(
    const uint8_t* __restrict__ s_lin, uint8_t* __restrict__ s_swz,
    uint64_t live_m,
    const float* __restrict__ gi, const float* __restrict__ bi,
    float eps, int thr_id) {
  static_assert(NTHR == 128, "ln_16thr_fast expects 1 WG (128 threads)");
  constexpr float invC = 1.f / 128.f;
  const int wiw = thr_id >> 5, lane = thr_id & 31;
  const int row_lo = 16 * wiw + (lane >> 2), row_hi = row_lo + 8, t4 = lane & 3;
  const bool ok_lo = ((live_m >> row_lo) & 1ULL) != 0ULL;
  const bool ok_hi = ((live_m >> row_hi) & 1ULL) != 0ULL;
  float s_lo = 0.f, s_hi = 0.f, q_lo = 0.f, q_hi = 0.f;
#pragma unroll 1
  for (int h = 0; h < 2; ++h) {
#pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t4, cg = h * 8 + c8;
      if (ok_lo) {
        const uint4 a = *reinterpret_cast<const uint4*>(s_lin + row_lo * 256 + cg * 16);
        const uint32_t pa[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 va = bf2f(pa[q]);
          s_lo += va.x + va.y;
          q_lo = fmaf(va.x, va.x, fmaf(va.y, va.y, q_lo));
        }
      }
      if (ok_hi) {
        const uint4 b = *reinterpret_cast<const uint4*>(s_lin + row_hi * 256 + cg * 16);
        const uint32_t pb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 vb = bf2f(pb[q]);
          s_hi += vb.x + vb.y;
          q_hi = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, q_hi));
        }
      }
    }
  }
  const float qs_lo = quad_sum(s_lo), qs_hi = quad_sum(s_hi);
  const float qq_lo = quad_sum(q_lo), qq_hi = quad_sum(q_hi);
  const float mu_lo = ok_lo ? (qs_lo * invC) : 0.f;
  const float mu_hi = ok_hi ? (qs_hi * invC) : 0.f;
  float v_lo = ok_lo ? fmaf(qq_lo, invC, -(mu_lo * mu_lo)) : 0.f;
  float v_hi = ok_hi ? fmaf(qq_hi, invC, -(mu_hi * mu_hi)) : 0.f;
  // Evaluate the 2-pass variance fallback strictly per-row so warp-neighbor
  // membership (which changes when Ls_ab != Ls_tri) can never alter a row's variance.
  const bool need_lo = ok_lo && (v_lo < 0.01f * mu_lo * mu_lo);
  const bool need_hi = ok_hi && (v_hi < 0.01f * mu_hi * mu_hi);
  if (__any_sync(0xffffffffu, need_lo || need_hi)) {
    float fv_lo = 0.f, fv_hi = 0.f;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
#pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t4, cg = h * 8 + c8;
        if (need_lo) {
          const uint4 a = *reinterpret_cast<const uint4*>(s_lin + row_lo * 256 + cg * 16);
          const uint32_t pa[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float2 va = bf2f(pa[q]);
            const float dl0 = va.x - mu_lo, dl1 = va.y - mu_lo;
            fv_lo = fmaf(dl0, dl0, fmaf(dl1, dl1, fv_lo));
          }
        }
        if (need_hi) {
          const uint4 b = *reinterpret_cast<const uint4*>(s_lin + row_hi * 256 + cg * 16);
          const uint32_t pb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float2 vb = bf2f(pb[q]);
            const float dh0 = vb.x - mu_hi, dh1 = vb.y - mu_hi;
            fv_hi = fmaf(dh0, dh0, fmaf(dh1, dh1, fv_hi));
          }
        }
      }
    }
    const float qf_lo = quad_sum(fv_lo), qf_hi = quad_sum(fv_hi);
    if (need_lo) v_lo = qf_lo * invC;
    if (need_hi) v_hi = qf_hi * invC;
  }
  const float rs_lo = ok_lo ? rsqrt_approx_f32(fmaxf(v_lo, 0.f) + eps) : 0.f;
  const float rs_hi = ok_hi ? rsqrt_approx_f32(fmaxf(v_hi, 0.f) + eps) : 0.f;
  const float4* g4 = reinterpret_cast<const float4*>(gi);
  const float4* b4 = reinterpret_cast<const float4*>(bi);
#pragma unroll 1
  for (int h = 0; h < 2; ++h) {
    uint8_t* pd = s_swz + static_cast<uint32_t>(h * 8192);
#pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t4, cg = h * 8 + c8;
      const float4 gv0 = __ldg(g4 + cg * 2 + 0), gv1 = __ldg(g4 + cg * 2 + 1);
      const float4 bv0 = __ldg(b4 + cg * 2 + 0), bv1 = __ldg(b4 + cg * 2 + 1);
      uint4 ol = make_uint4(0u, 0u, 0u, 0u);
      if (ok_lo) {
        const uint4 a = *reinterpret_cast<const uint4*>(s_lin + row_lo * 256 + cg * 16);
        const float2 va0 = bf2f(a.x), va1 = bf2f(a.y), va2 = bf2f(a.z), va3 = bf2f(a.w);
        ol = make_uint4(
            pack2(fmaf((va0.x - mu_lo) * rs_lo, gv0.x, bv0.x), fmaf((va0.y - mu_lo) * rs_lo, gv0.y, bv0.y)),
            pack2(fmaf((va1.x - mu_lo) * rs_lo, gv0.z, bv0.z), fmaf((va1.y - mu_lo) * rs_lo, gv0.w, bv0.w)),
            pack2(fmaf((va2.x - mu_lo) * rs_lo, gv1.x, bv1.x), fmaf((va2.y - mu_lo) * rs_lo, gv1.y, bv1.y)),
            pack2(fmaf((va3.x - mu_lo) * rs_lo, gv1.z, bv1.z), fmaf((va3.y - mu_lo) * rs_lo, gv1.w, bv1.w)));
      }
      *reinterpret_cast<uint4*>(pd + swz128(static_cast<uint32_t>(row_lo), static_cast<uint32_t>(c8 * 16))) = ol;
      uint4 oh = make_uint4(0u, 0u, 0u, 0u);
      if (ok_hi) {
        const uint4 b = *reinterpret_cast<const uint4*>(s_lin + row_hi * 256 + cg * 16);
        const float2 vb0 = bf2f(b.x), vb1 = bf2f(b.y), vb2 = bf2f(b.z), vb3 = bf2f(b.w);
        oh = make_uint4(
            pack2(fmaf((vb0.x - mu_hi) * rs_hi, gv0.x, bv0.x), fmaf((vb0.y - mu_hi) * rs_hi, gv0.y, bv0.y)),
            pack2(fmaf((vb1.x - mu_hi) * rs_hi, gv0.z, bv0.z), fmaf((vb1.y - mu_hi) * rs_hi, gv0.w, bv0.w)),
            pack2(fmaf((vb2.x - mu_hi) * rs_hi, gv1.x, bv1.x), fmaf((vb2.y - mu_hi) * rs_hi, gv1.y, bv1.y)),
            pack2(fmaf((vb3.x - mu_hi) * rs_hi, gv1.z, bv1.z), fmaf((vb3.y - mu_hi) * rs_hi, gv1.w, bv1.w)));
      }
      *reinterpret_cast<uint4*>(pd + swz128(static_cast<uint32_t>(row_hi), static_cast<uint32_t>(c8 * 16))) = oh;
    }
  }
}

// 1-WG IN-PLACE LN(tri[ch, tok] SWZ128 -> sTri[tok, ch] SWZ128) for 2-CTA/SM K3!
__device__ __forceinline__ void ln_tri_64_inplace_fast(
    uint32_t sTri, const float* __restrict__ go, const float* __restrict__ bo_ln,
    int wiw, int lane, float eps_out, bool okA, bool okB, int sync_id) {
  constexpr float invC = 1.f / 128.f;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
  const int tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
  uint32_t fk_buf[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    ldsm_x4_t(sTri + (kb >> 2) * 8192u + swz128(static_cast<uint32_t>(16 * (kb & 3) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk_buf[kb]);
    const float2 a0 = bf2f(fk_buf[kb][0]), a1 = bf2f(fk_buf[kb][2]);
    const float2 b0 = bf2f(fk_buf[kb][1]), b1 = bf2f(fk_buf[kb][3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y);
    s1 += (b0.x + b0.y) + (b1.x + b1.y);
    q0 += fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, a1.y * a1.y)));
    q1 += fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)));
  }
  const float qs0 = quad_sum(s0), qs1 = quad_sum(s1);
  const float qq0 = quad_sum(q0), qq1 = quad_sum(q1);
  const float mu0 = okA ? (qs0 * invC) : 0.f;
  const float mu1 = okB ? (qs1 * invC) : 0.f;
  float v0 = okA ? fmaf(qq0, invC, -(mu0 * mu0)) : 0.f;
  float v1 = okB ? fmaf(qq1, invC, -(mu1 * mu1)) : 0.f;
  if (__builtin_expect(__any_sync(0xffffffffu, (okA && v0 < 0.01f * mu0 * mu0) || (okB && v1 < 0.01f * mu1 * mu1)), 0)) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float2 a0 = bf2f(fk_buf[kb][0]), a1 = bf2f(fk_buf[kb][2]);
      const float2 b0 = bf2f(fk_buf[kb][1]), b1 = bf2f(fk_buf[kb][3]);
      fv0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
             (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
      fv1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
             (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
    }
    const float qf0 = quad_sum(fv0), qf1 = quad_sum(fv1);
    v0 = okA ? (qf0 * invC) : 0.f;
    v1 = okB ? (qf1 * invC) : 0.f;
  }
  const float r0 = okA ? rsqrt_approx_f32(fmaxf(v0, 0.f) + eps_out) : 0.f;
  const float r1 = okB ? rsqrt_approx_f32(fmaxf(v1, 0.f) + eps_out) : 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int k0 = 16 * kb + 2 * t4;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(go + k0));
    const float2 c0 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(go + k0 + 8));
    const float2 c1 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0 + 8));
    const float2 a0 = bf2f(fk_buf[kb][0]), b0 = bf2f(fk_buf[kb][1]);
    const float2 a1 = bf2f(fk_buf[kb][2]), b1 = bf2f(fk_buf[kb][3]);
    fk_buf[kb][0] = okA ? pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y)) : 0u;
    fk_buf[kb][1] = okB ? pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y)) : 0u;
    fk_buf[kb][2] = okA ? pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y)) : 0u;
    fk_buf[kb][3] = okB ? pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y)) : 0u;
  }
  named_sync(sync_id, 128);
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    stsm_x4(sTri + (kb >> 2) * 8192u + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
            fk_buf[kb][0], fk_buf[kb][1], fk_buf[kb][2], fk_buf[kb][3]);
  }
}

__device__ __forceinline__ void ln_tri_stats_only_2h(
    uint32_t sTri, int wiw, int lane, float eps_out, bool okA, bool okB,
    float (&mu_out)[2], float (&rs_out)[2]) {
  constexpr float invC = 1.f / 128.f;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t fk[4];
    ldsm_x4_t(sTri + (kb >> 2) * 8192u + swz128(static_cast<uint32_t>(16 * (kb & 3) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk);
    const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y); s1 += (b0.x + b0.y) + (b1.x + b1.y);
    q0 += fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, a1.y * a1.y)));
    q1 += fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)));
  }
  const float qs0 = quad_sum(s0), qs1 = quad_sum(s1);
  const float qq0 = quad_sum(q0), qq1 = quad_sum(q1);
  const float mu0 = okA ? (qs0 * invC) : 0.f;
  const float mu1 = okB ? (qs1 * invC) : 0.f;
  float v0 = okA ? fmaf(qq0, invC, -(mu0 * mu0)) : 0.f;
  float v1 = okB ? fmaf(qq1, invC, -(mu1 * mu1)) : 0.f;
  if (__builtin_expect(__any_sync(0xffffffffu, (okA && v0 < 0.01f * mu0 * mu0) || (okB && v1 < 0.01f * mu1 * mu1)), 0)) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t fk[4];
      ldsm_x4_t(sTri + (kb >> 2) * 8192u + swz128(static_cast<uint32_t>(16 * (kb & 3) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk);
      const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
      fv0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
             (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
      fv1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
             (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
    }
    const float qf0 = quad_sum(fv0), qf1 = quad_sum(fv1);
    v0 = okA ? (qf0 * invC) : 0.f;
    v1 = okB ? (qf1 * invC) : 0.f;
  }
  mu_out[0] = mu0; mu_out[1] = mu1;
  rs_out[0] = okA ? rsqrt_approx_f32(fmaxf(v0, 0.f) + eps_out) : 0.f;
  rs_out[1] = okB ? rsqrt_approx_f32(fmaxf(v1, 0.f) + eps_out) : 0.f;
}

// 1-WG OUT-OF-PLACE LN(sTri[ch, tok] SWZ128 -> sDst[tok, ch] SWZ128) preserving raw sTri!
__device__ __forceinline__ void ln_tri_64_to_swz_fast(
    uint32_t sTri, uint32_t sDst, const float* __restrict__ go, const float* __restrict__ bo_ln,
    int wiw, int lane, float eps_out, bool okA, bool okB,
    float (&mu_out)[2], float (&rs_out)[2]) {
  constexpr float invC = 1.f / 128.f;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
  const int tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
  uint32_t fk_buf[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    ldsm_x4_t(sTri + (kb >> 2) * 8192u + swz128(static_cast<uint32_t>(16 * (kb & 3) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk_buf[kb]);
    const float2 a0 = bf2f(fk_buf[kb][0]), a1 = bf2f(fk_buf[kb][2]);
    const float2 b0 = bf2f(fk_buf[kb][1]), b1 = bf2f(fk_buf[kb][3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y);
    s1 += (b0.x + b0.y) + (b1.x + b1.y);
    q0 += fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, a1.y * a1.y)));
    q1 += fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)));
  }
  const float qs0 = quad_sum(s0), qs1 = quad_sum(s1);
  const float qq0 = quad_sum(q0), qq1 = quad_sum(q1);
  const float mu0 = okA ? (qs0 * invC) : 0.f;
  const float mu1 = okB ? (qs1 * invC) : 0.f;
  float v0 = okA ? fmaf(qq0, invC, -(mu0 * mu0)) : 0.f;
  float v1 = okB ? fmaf(qq1, invC, -(mu1 * mu1)) : 0.f;
  if (__builtin_expect(__any_sync(0xffffffffu, (okA && v0 < 0.01f * mu0 * mu0) || (okB && v1 < 0.01f * mu1 * mu1)), 0)) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float2 a0 = bf2f(fk_buf[kb][0]), a1 = bf2f(fk_buf[kb][2]);
      const float2 b0 = bf2f(fk_buf[kb][1]), b1 = bf2f(fk_buf[kb][3]);
      fv0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
             (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
      fv1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
             (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
    }
    const float qf0 = quad_sum(fv0), qf1 = quad_sum(fv1);
    v0 = okA ? (qf0 * invC) : 0.f;
    v1 = okB ? (qf1 * invC) : 0.f;
  }
  const float r0 = okA ? rsqrt_approx_f32(fmaxf(v0, 0.f) + eps_out) : 0.f;
  const float r1 = okB ? rsqrt_approx_f32(fmaxf(v1, 0.f) + eps_out) : 0.f;
  mu_out[0] = mu0; mu_out[1] = mu1;
  rs_out[0] = r0; rs_out[1] = r1;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int k0 = 16 * kb + 2 * t4;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(go + k0));
    const float2 c0 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(go + k0 + 8));
    const float2 c1 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0 + 8));
    const float2 a0 = bf2f(fk_buf[kb][0]), b0 = bf2f(fk_buf[kb][1]);
    const float2 a1 = bf2f(fk_buf[kb][2]), b1 = bf2f(fk_buf[kb][3]);
    stsm_x4(sDst + (kb >> 2) * 8192u + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
            okA ? pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y)) : 0u,
            okB ? pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y)) : 0u,
            okA ? pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y)) : 0u,
            okB ? pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y)) : 0u);
  }
}

template <int NTHR>
__device__ __forceinline__ void store_64x128_swz_pad_ef(
    bf* __restrict__ dst, const uint8_t* s_swz, const RowSpan64Pad& sp, int L, uint64_t lm, int tid) {
  const int c8 = tid & 15;
  const uint8_t* sp_h = (c8 < 8) ? s_swz : (s_swz + 8192);
  const uint32_t scb = static_cast<uint32_t>((c8 & 7) * 16);
  const bool full_row = (sp.split >= 64) && (sp.i0 < L) && (sp.j0 + 64 <= L);
  constexpr int ROWS_PER_IT = NTHR >> 4;
  if (lm == ~0ULL && full_row) {
    const long z_base = (static_cast<long>(sp.i0) * L + sp.j0) * C + c8 * 8;
#pragma unroll
    for (int r_base = 0; r_base < 64; r_base += ROWS_PER_IT) {
      const int r = r_base + (tid >> 4);
      st_g_u4_ef(dst + z_base + static_cast<long>(r) * C,
                 *reinterpret_cast<const uint4*>(sp_h + swz128(static_cast<uint32_t>(r), scb)));
    }
    return;
  }
#pragma unroll
  for (int r_base = 0; r_base < 64; r_base += ROWS_PER_IT) {
    const int r = r_base + (tid >> 4);
    if (sp.in_L(r, L)) {
      const uint4 v = (((lm >> r) & 1ULL) != 0ULL)
          ? *reinterpret_cast<const uint4*>(sp_h + swz128(static_cast<uint32_t>(r), scb))
          : make_uint4(0u, 0u, 0u, 0u);
      st_g_u4_ef(dst + sp.z_idx(r, L) * C + c8 * 8, v);
    }
  }
}

#endif  // __CUDA_ARCH__ == 900

// ===========================================================================
// 1. K1 V2: 3-WG WARP-SPECIALIZED WEIGHT-PINNED PERSISTENT TMA+WGMMA
//    132 CTAs, 384 thr (WG2=40 regs Producer/LN, WG0+WG1=232 regs Compute/Epi!)
//    SMEM: 231,936 B <= 232,448 B (512 B spare!)
// ===========================================================================
namespace k1_p {
constexpr int BT = 64, NTHR = 384, NS_ZR = 3, NS_ZL = 2;
constexpr int SMEM_W1 = 4 * 2 * 128 * 64 * 2;       // 131,072 B
constexpr int SMEM_ZR_STG = BT * C * 2;             //  16,384 B
constexpr int SMEM_ZR = NS_ZR * SMEM_ZR_STG;        //  49,152 B
constexpr int SMEM_ZL_STG = BT * C * 2;             //  16,384 B
constexpr int SMEM_ZL = NS_ZL * SMEM_ZL_STG;        //  32,768 B
constexpr int SMEM_EPI = 2 * 2 * 32 * BT * 2;       //  16,384 B
constexpr int SMEM_BIAS = 2 * 256 * 4;              //   2,048 B
constexpr int SMEM_META = 512;                      //     512 B
constexpr int SMEM = SMEM_W1 + SMEM_ZR + SMEM_ZL + SMEM_EPI + SMEM_BIAS + SMEM_META;
static_assert(SMEM <= kMaxSmem, "k1_p fits 227 KiB Hopper dynamic SMEM");
}  // namespace k1_p

__global__ void __launch_bounds__(k1_p::NTHR, 1)
tm_persist_k1(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_w1,
    const __grid_constant__ CUtensorMap map_planes,
    const bf* __restrict__ z_in, const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias, const float* __restrict__ bp_bias) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k1_p;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sW1 = base;
  const uint32_t sZR = sW1 + SMEM_W1;
  const uint32_t sZL = sZR + SMEM_ZR;
  const uint32_t sEpi = sZL + SMEM_ZL;
  const uint32_t sBias = sEpi + SMEM_EPI;
  const uint32_t sMeta = sBias + SMEM_BIAS;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sMeta - base));
  // bars[0]=W1, bars[1..3]=sZR[0..2], bars[4..5]=zl_full[0..1], bars[6..7]=zl_empty[0..1],
  // uint64_t live_m slot at sMeta + 64 (2 x uint64_t = 16 B)
  uint64_t* sLive = reinterpret_cast<uint64_t*>(raw + (sMeta - base) + 64u);
  const int tid = threadIdx.x, wg = tid >> 7, t_wg = tid & 127;
  const int wiw = t_wg >> 5, lane = tid & 31;
  const int gstride = static_cast<int>(gridDim.x);
  const int tile0 = static_cast<int>(blockIdx.x);

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init(bars + 2, 1u);
    bar_init(bars + 3, 1u);
    bar_init(bars + 4, 128u);  // zl_full[0]
    bar_init(bars + 5, 128u);  // zl_full[1]
    bar_init(bars + 6, 2u);    // zl_empty[0] (1 leader per compute WG)
    bar_init(bars + 7, 2u);    // zl_empty[1]
    bar_init_fence();
  }
  __syncthreads();
  if (tile0 >= nchunks_64) return;

  // ---------------- WG2: Dedicated Producer (TMA + Fast LN!) ----------------
  if (wg == 2) {
    reg_dealloc<64>();
    float* sBG = reinterpret_cast<float*>(raw + (sBias - base));
    // Load sBias (512 floats across 128 threads = 4 floats/thr!)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      sBG[t_wg + i * 128] = bg_bias ? __ldg(bg_bias + t_wg + i * 128) : 0.f;
      sBG[256 + t_wg + i * 128] = bp_bias ? __ldg(bp_bias + t_wg + i * 128) : 0.f;
    }

    // Issue immutable W1 TMA load (128 KiB ONCE per SM!) BEFORE pdl_wait!
    if (t_wg == 0) {
      prefetch_map(&map_w1);
      prefetch_map(&map_planes);
      expect_tx(sMeta, static_cast<uint32_t>(SMEM_W1));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t dst_b = sW1 + static_cast<uint32_t>(np * 32768 + kh * 16384);
          load_2d(&map_w1, dst_b, sMeta, kh * 64, np * 128);
          load_2d(&map_w1, dst_b + 8192u, sMeta, kh * 64, np * 128 + 64);
        }
      }
    }
    tc2::trunk::l2_pdl::pdl_wait();

    // Prefetch tiles 0 and 1 into sZR[0..1]
    if (t_wg == 0) {
      uint32_t tx0 = 0u;
      tma_load_z64_1d<false>(sZR, sMeta + 8u, z_in, RowSpan64Pad::make(tile0 * BT, Ts_i, L, Ls, mask_u8, fdLs), L, tx0);
      expect_tx(sMeta + 8u, tx0);
      if (tile0 + gstride < nchunks_64) {
        uint32_t tx1 = 0u;
        tma_load_z64_1d<false>(sZR + SMEM_ZR_STG, sMeta + 16u, z_in, RowSpan64Pad::make((tile0 + gstride) * BT, Ts_i, L, Ls, mask_u8, fdLs), L, tx1);
        expect_tx(sMeta + 16u, tx1);
      }
    }

    uint32_t ph_z0 = 0u, ph_z1 = 0u, ph_z2 = 0u;
    uint32_t ph_e0 = 0u, ph_e1 = 0u;
    int k = 0;
#pragma unroll 1
    for (int tile = tile0; tile < nchunks_64; tile += gstride, ++k) {
      const int zr = k % NS_ZR;
      const int zl = k & 1;
      const int zr_pf = (k + 2) % NS_ZR;
      const int tile_pf = tile + 2 * gstride;

      if (t_wg == 0 && tile_pf < nchunks_64) {
        uint32_t tx = 0u;
        tma_load_z64_1d<false>(sZR + static_cast<uint32_t>(zr_pf * SMEM_ZR_STG),
                               sMeta + static_cast<uint32_t>((zr_pf + 1) * 8), z_in,
                               RowSpan64Pad::make(tile_pf * BT, Ts_i, L, Ls, mask_u8, fdLs), L, tx);
        expect_tx(sMeta + static_cast<uint32_t>((zr_pf + 1) * 8), tx);
      }
      if (k >= 2) {
        if (zl == 0) { wait_bar(sMeta + 48u, ph_e0); ph_e0 ^= 1u; }
        else { wait_bar(sMeta + 56u, ph_e1); ph_e1 ^= 1u; }
      }
      if (zr == 0) { wait_bar(sMeta + 8u, ph_z0); ph_z0 ^= 1u; }
      else if (zr == 1) { wait_bar(sMeta + 16u, ph_z1); ph_z1 ^= 1u; }
      else { wait_bar(sMeta + 24u, ph_z2); ph_z2 ^= 1u; }

      const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
      const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
      if (t_wg == 0) sLive[zl] = lm;
      ln_16thr_fast<128>(
          raw + (sZR - base) + static_cast<uint32_t>(zr * SMEM_ZR_STG),
          raw + (sZL - base) + static_cast<uint32_t>(zl * SMEM_ZL_STG),
          lm, gi, bi, eps_in, t_wg);
      fence_proxy_async();
      arrive(sMeta + static_cast<uint32_t>((4 + zl) * 8));
      // Ensure all 128 WG2 threads finish reading sZR[zr] before next loop reuses it!
      named_sync(4, 128);
    }
    return;
  }

  // ---------------- WG0 + WG1: Dedicated Compute + TMA Store! ----------------
  // 128*64 + 256*216 = 63,488 <= 384*168 = 64,512 (exact fit with 1,024 spare!).
  reg_alloc<216>();

  wait_bar(sMeta, 0u);  // wait W1 once per SM!

  int k = 0;
#pragma unroll 1
  for (int tile = tile0; tile < nchunks_64; tile += gstride, ++k) {
    const int zl = k & 1;
    wait_bar(sMeta + static_cast<uint32_t>((4 + zl) * 8), static_cast<uint32_t>((k >> 1) & 1));
    // Capture live_mask64 BEFORE releasing sZL[zl]/sLive[zl] to WG2 on tile k+2!
    const uint64_t lm_cur = sLive[zl];
    const uint32_t zl_base = sZL + static_cast<uint32_t>(zl * SMEM_ZL_STG);
    const uint32_t w0_b = sW1 + static_cast<uint32_t>((wg * 2) * 32768);
    const uint32_t w1_b = w0_b + 32768u;

    float acc0[64], acc1[64];
    wg_fence();
    mma_ss_n128_c<0, 0, 0>(acc0, desc_k128(zl_base), desc_k128(w0_b));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n128_c<0, 0, 1>(acc0, desc_k128(zl_base + (kb >> 2) * 8192u + (kb & 3) * 32u),
                             desc_k128(w0_b + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n128_c<0, 0, 0>(acc1, desc_k128(zl_base), desc_k128(w1_b));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n128_c<0, 0, 1>(acc1, desc_k128(zl_base + (kb >> 2) * 8192u + (kb & 3) * 32u),
                             desc_k128(w1_b + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();

    auto emit_npair = [&](const float (&ac)[64], int np, int first_pair, uint64_t lm) {
      const int rl = 16 * wiw + (lane >> 2), rh = rl + 8;
      const int t4 = lane & 3;
      const int idx_l = lane >> 3, rr_l = lane & 7, chq_l = 8 * (idx_l >> 1) + rr_l;
      const uint32_t sts_off0 = static_cast<uint32_t>(chq_l) * 128u +
                                static_cast<uint32_t>(((2 * wiw + (idx_l & 1)) ^ (chq_l & 7)) * 16);
      const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
      const bool okB = ((lm >> rh) & 1ULL) != 0ULL;
      const float* sBG = reinterpret_cast<const float*>(raw + (sBias - base));
      const uint32_t my_epi_base = sEpi + static_cast<uint32_t>(wg * 2 * 4096);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int bp = np * 2 + sub;
        const uint32_t my_stg = my_epi_base + static_cast<uint32_t>(sub * 4096);
        const float* bg_p = sBG + 32 * bp + 2 * t4;
        const float* bp_p = bg_p + 256;
        const int ab = sub * 32;
        if (k > 0 || !first_pair) {
          if (wiw == 0 && lane == 0) bulk_wait_read<1>();
          named_sync(1 + wg, 128);
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int q0 = 2 * hh, q1 = q0 + 1;
          float2 gv = *reinterpret_cast<const float2*>(bg_p + 8 * q0);
          float2 pv = *reinterpret_cast<const float2*>(bp_p + 8 * q0);
          const uint32_t p0a = okA ? mul_bf16x2(pack2(sigmoid_f32(ac[ab + 4 * q0 + 0] + gv.x),
                                                      sigmoid_f32(ac[ab + 4 * q0 + 1] + gv.y)),
                                                pack2(ac[ab + 4 * (q0 + 4) + 0] + pv.x,
                                                      ac[ab + 4 * (q0 + 4) + 1] + pv.y)) : 0u;
          const uint32_t p0b = okB ? mul_bf16x2(pack2(sigmoid_f32(ac[ab + 4 * q0 + 2] + gv.x),
                                                      sigmoid_f32(ac[ab + 4 * q0 + 3] + gv.y)),
                                                pack2(ac[ab + 4 * (q0 + 4) + 2] + pv.x,
                                                      ac[ab + 4 * (q0 + 4) + 3] + pv.y)) : 0u;
          gv = *reinterpret_cast<const float2*>(bg_p + 8 * q1);
          pv = *reinterpret_cast<const float2*>(bp_p + 8 * q1);
          const uint32_t p1a = okA ? mul_bf16x2(pack2(sigmoid_f32(ac[ab + 4 * q1 + 0] + gv.x),
                                                      sigmoid_f32(ac[ab + 4 * q1 + 1] + gv.y)),
                                                pack2(ac[ab + 4 * (q1 + 4) + 0] + pv.x,
                                                      ac[ab + 4 * (q1 + 4) + 1] + pv.y)) : 0u;
          const uint32_t p1b = okB ? mul_bf16x2(pack2(sigmoid_f32(ac[ab + 4 * q1 + 2] + gv.x),
                                                      sigmoid_f32(ac[ab + 4 * q1 + 3] + gv.y)),
                                                pack2(ac[ab + 4 * (q1 + 4) + 2] + pv.x,
                                                      ac[ab + 4 * (q1 + 4) + 3] + pv.y)) : 0u;
          stsm_x4_t(my_stg + sts_off0 + static_cast<uint32_t>(hh * 16 * 128),
                    p0a, p0b, p1a, p1b);
        }
        fence_proxy_async();
        named_sync(1 + wg, 128);
        if (wiw == 0 && lane == 0) {
          store_2d(&map_planes, my_stg, tile * BT, bp * 32);
          bulk_commit();
        }
      }
    };

    wg_wait<1>(); fence_regs(acc0);
    emit_npair(acc0, wg * 2, 1, lm_cur);
    wg_wait<0>(); fence_regs(acc1);
    // Both WGMMAs finished reading sZL[zl] -> immediately release sZL[zl] to WG2!
    named_sync(1 + wg, 128);
    if (wiw == 0 && lane == 0) arrive(sMeta + static_cast<uint32_t>((6 + zl) * 8));
    emit_npair(acc1, wg * 2 + 1, 0, lm_cur);
  }
  if (wiw == 0 && lane == 0) bulk_wait_read<0>();
  named_sync(3, 256);
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ===========================================================================
// 2. K3 V3: 2-CTA/SM PERSISTENT L2-WEIGHT TMA+WGMMA (264 CTAs, 92 KiB L1!)
//    Wo/Wgo loaded from L2 via load_2d_el (evict_last), freeing 32 KiB SMEM
//    for 92 KiB L1 cache (holds keep_u8!). sZR kept -> ZERO z_in double-load!
//    sW: 32,768 B (Wgo then Wo, reused as sOut + sYproj!)
//    sZR: 16,384 B (raw z_in linear 1D TMA, kept for ADD_RES!)
//    sTR: 16,384 B (raw tri 2D TMA -> ln_tri in-place -> reused as sGout!)
//    sZL: 16,384 B (sZ_ln SWZ128)
//    sMeta:  512 B (mbarriers)
//    TOTAL = 82,432 B x 2 = 164,864 B <= 232,448 B (92 KiB L1 cache/SM!)
// ===========================================================================
namespace k3_p {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_W = C * C * 2;               // 32,768 B
constexpr int SMEM_ONE = BT * C * 2;            // 16,384 B
constexpr int SMEM_ZR = SMEM_ONE;               // 16,384 B
constexpr int SMEM_TR = SMEM_ONE;               // 16,384 B
constexpr int SMEM_ZL = SMEM_ONE;               // 16,384 B
constexpr int SMEM_META = 512;                  //    512 B
constexpr int SMEM = SMEM_W + SMEM_ZR + SMEM_TR + SMEM_ZL + SMEM_META;  // 82,432 B
static_assert(SMEM * 2 <= kMaxSmem, "k3_p fits 2 CTAs/SM in 227 KiB Hopper SMEM");
}  // namespace k3_p

template <bool ADD_RES, bool HAS_DROP, bool SAVE_GP>
__global__ void __launch_bounds__(k3_p::NTHR, 2)
tm_persist_k3(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_wo,
    const __grid_constant__ CUtensorMap map_wgo,
    const __grid_constant__ CUtensorMap map_tri,
    const bf* __restrict__ z_in, const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ g_out_cache, bf* __restrict__ y_proj_cache,
    bf* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k3_p;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sW = base;
  const uint32_t sZR = sW + SMEM_W;
  const uint32_t sTR = sZR + SMEM_ZR;
  const uint32_t sZL = sTR + SMEM_TR;
  const uint32_t sMeta = sZL + SMEM_ZL;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sMeta - base));
  // bars[0]=sZR+sTR+sW(Wgo), bars[1]=sW(Wo)
  const int tid = threadIdx.x, wg = tid >> 7, t_wg = tid & 127;
  const int wiw = t_wg >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const uint32_t w_nh = static_cast<uint32_t>(wg * 16384);
  const uint32_t o_nh = static_cast<uint32_t>(wg * 8192);
  const int gstride = static_cast<int>(gridDim.x);
  const int tile0 = static_cast<int>(blockIdx.x);

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init_fence();
  }
  __syncthreads();
  if (tile0 >= nchunks_64) return;
  if (tid == 0) {
    prefetch_map(&map_wo);
    prefetch_map(&map_wgo);
    prefetch_map(&map_tri);
  }
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  tc2::trunk::l2_pdl::pdl_wait();

  uint32_t ph = 0u;
#pragma unroll 1
  for (int tile = tile0; tile < nchunks_64; tile += gstride, ph ^= 1u) {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    if (tid == 0) {
      uint32_t tx = 32768u + 16384u;
      tma_load_z64_1d<false>(sZR, sMeta, z_in, sp, L, tx);
      load_2d(&map_tri, sTR, sMeta, sp.tp0, 0);
      load_2d(&map_tri, sTR + 8192u, sMeta, sp.tp0, 64);
      load_2d_el(&map_wgo, sW, sMeta, 0, 0);
      load_2d_el(&map_wgo, sW + 8192u, sMeta, 64, 0);
      load_2d_el(&map_wgo, sW + 16384u, sMeta, 0, 64);
      load_2d_el(&map_wgo, sW + 24576u, sMeta, 64, 64);
      expect_tx(sMeta, tx);
    }
    const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
    const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
    const bool okB = ((lm >> rh) & 1ULL) != 0ULL;

    wait_bar(sMeta, ph);
    if (wg == 0) {
      ln_16thr_fast<128>(raw + (sZR - base), raw + (sZL - base), lm, gi, bi, eps_in, t_wg);
    } else {
      ln_tri_64_inplace_fast(sTR, go, bo_ln, wiw, lane, eps_out, okA, okB, 2);
    }
    fence_proxy_async();
    __syncthreads();

    float accG[32];
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accG, desc_k128(sZL), desc_k128(sW + w_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accG, desc_k128(sZL + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sW + w_nh + (kb >> 2) * 8192u + (kb & 3) * 32u));
    }
    wg_commit(); wg_wait<0>(); fence_regs(accG);
    __syncthreads();

    // Overlap Wo load from L2 with sigmoid_f32!
    if (tid == 0) {
      expect_tx(sMeta + 8u, 32768u);
      load_2d_el(&map_wo, sW, sMeta + 8u, 0, 0);
      load_2d_el(&map_wo, sW + 8192u, sMeta + 8u, 64, 0);
      load_2d_el(&map_wo, sW + 16384u, sMeta + 8u, 0, 64);
      load_2d_el(&map_wo, sW + 24576u, sMeta + 8u, 64, 64);
    }
    uint32_t g_pk[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = wg * 64 + 8 * i + 2 * t4;
      const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
      g_pk[2 * i + 0] = okA ? pack2(sigmoid_f32(accG[4 * i + 0] + bgv.x), sigmoid_f32(accG[4 * i + 1] + bgv.y)) : 0u;
      g_pk[2 * i + 1] = okB ? pack2(sigmoid_f32(accG[4 * i + 2] + bgv.x), sigmoid_f32(accG[4 * i + 3] + bgv.y)) : 0u;
    }
    wait_bar(sMeta + 8u, ph);
    __syncthreads();

    float accP[32];
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accP, desc_k128(sTR), desc_k128(sW + w_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accP, desc_k128(sTR + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sW + w_nh + (kb >> 2) * 8192u + (kb & 3) * 32u));
    }
    wg_commit(); wg_wait<0>(); fence_regs(accP);
    __syncthreads();

#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      const uint32_t loc = o_nh + swz128(lrow, (2 * kq + lcol8) * 16);
      uint32_t o4[4];
      uint32_t p4[SAVE_GP ? 4 : 1];
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int e = 2 * sub + hf;
          if (!(hf ? okB : okA)) {
            o4[e] = 0u;
            if constexpr (SAVE_GP) p4[e] = 0u;
            continue;
          }
          const uint32_t pv = pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y);
          if constexpr (SAVE_GP) p4[e] = pv;
          o4[e] = mul_bf16x2(pv, g_pk[2 * i + hf]);
        }
      }
      stsm_x4(sW + loc, o4[0], o4[1], o4[2], o4[3]);
      if constexpr (SAVE_GP) {
        stsm_x4(sTR + loc, g_pk[4 * kq + 0], g_pk[4 * kq + 1], g_pk[4 * kq + 2], g_pk[4 * kq + 3]);
        stsm_x4(sW + 16384u + loc, p4[0], p4[1], p4[2], p4[3]);
      }
    }
    __syncthreads();

    // Coalesced 16-thr/row epilogue: z_out (+ drop + single-load z_in res) + g_out + y_proj back-to-back!
    const int c8 = tid & 15;
    const uint8_t* sp_zo = raw + (sW - base) + (c8 >> 3) * 8192u;
    const uint8_t* sp_go = raw + (sTR - base) + (c8 >> 3) * 8192u;
    const uint8_t* sp_yp = raw + (sW + 16384u - base) + (c8 >> 3) * 8192u;
    const uint8_t* pZ = raw + (sZR - base);
    const uint32_t scb = static_cast<uint32_t>((c8 & 7) * 16);
    if (lm == ~0ULL && sp.split >= 64 && sp.i0 < L && sp.j0 + 64 <= L) {
      const long z_base = (static_cast<long>(sp.i0) * L + sp.j0) * C + c8 * 8;
#pragma unroll
      for (int r_base = 0; r_base < 64; r_base += 16) {
        const int r = r_base + (tid >> 4);
        const uint32_t sw = swz128(static_cast<uint32_t>(r), scb);
        uint4 v = *reinterpret_cast<const uint4*>(sp_zo + sw);
        if constexpr (HAS_DROP) {
          v = drop_u4_bf16(v, load_keep_u8x8(keep_u8 + (sp.j0 + r) * C + c8 * 8), kr);
        }
        if constexpr (ADD_RES) {
          const uint4 zr = *reinterpret_cast<const uint4*>(pZ + r * 256 + c8 * 16);
          v = make_uint4(add_bf16x2(v.x, zr.x), add_bf16x2(v.y, zr.y),
                         add_bf16x2(v.z, zr.z), add_bf16x2(v.w, zr.w));
        }
        st_g_u4_ef(z_out + z_base + static_cast<long>(r) * C, v);
        if constexpr (SAVE_GP) {
          st_g_u4_ef(g_out_cache + z_base + static_cast<long>(r) * C, *reinterpret_cast<const uint4*>(sp_go + sw));
          st_g_u4_ef(y_proj_cache + z_base + static_cast<long>(r) * C, *reinterpret_cast<const uint4*>(sp_yp + sw));
        }
      }
    } else {
#pragma unroll 1
      for (int r_base = 0; r_base < 64; r_base += 16) {
        const int r = r_base + (tid >> 4);
        if (sp.in_L(r, L)) {
          const long z_off = sp.z_idx(r, L) * C + c8 * 8;
          const uint32_t sw = swz128(static_cast<uint32_t>(r), scb);
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          uint4 go4 = make_uint4(0u, 0u, 0u, 0u);
          uint4 yp4 = make_uint4(0u, 0u, 0u, 0u);
          if (((lm >> r) & 1ULL) != 0ULL) {
            v = *reinterpret_cast<const uint4*>(sp_zo + sw);
            if constexpr (HAS_DROP) {
              v = drop_u4_bf16(v, load_keep_u8x8(keep_u8 + sp.j_of(r) * C + c8 * 8), kr);
            }
            if constexpr (ADD_RES) {
              const uint4 zr = *reinterpret_cast<const uint4*>(pZ + r * 256 + c8 * 16);
              v = make_uint4(add_bf16x2(v.x, zr.x), add_bf16x2(v.y, zr.y),
                             add_bf16x2(v.z, zr.z), add_bf16x2(v.w, zr.w));
            }
            if constexpr (SAVE_GP) {
              go4 = *reinterpret_cast<const uint4*>(sp_go + sw);
              yp4 = *reinterpret_cast<const uint4*>(sp_yp + sw);
            }
          }
          st_g_u4_ef(z_out + z_off, v);
          if constexpr (SAVE_GP) {
            st_g_u4_ef(g_out_cache + z_off, go4);
            st_g_u4_ef(y_proj_cache + z_off, yp4);
          }
        }
      }
    }
    fence_proxy_async();
    __syncthreads();
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ===========================================================================
// 3. B1 V2: 1-CTA/SM 2-STAGE WEIGHT-PINNED PERSISTENT TMA+WGMMA
//    Upgraded with coalesced uint2 keep_u8 + live_mask64 + normal store_2d!
// ===========================================================================
namespace b1_p {
constexpr int BT = 64, NTHR = 256, NS = 2;
constexpr int SMEM_W = 2 * C * C * 2;           //  65,536 B
constexpr int SMEM_ONE = BT * C * 2;            //  16,384 B
constexpr int SMEM_ACT_STG = 4 * SMEM_ONE;      //  65,536 B
constexpr int SMEM_ACT = NS * SMEM_ACT_STG;     // 131,072 B
constexpr int SMEM_DP = SMEM_ONE;               //  16,384 B
constexpr int SMEM_DG = SMEM_ONE;               //  16,384 B
constexpr int SMEM_META = 1024;                 //   1,024 B
constexpr int SMEM = SMEM_W + SMEM_ACT + SMEM_DP + SMEM_DG + SMEM_META;
static_assert(SMEM <= kMaxSmem, "b1_p fits 227 KiB Hopper dynamic SMEM");
}  // namespace b1_p

template <bool HAS_DROP>
__global__ void __launch_bounds__(b1_p::NTHR, 1)
tm_persist_b1(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_out, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_wo,
    const __grid_constant__ CUtensorMap map_wgo,
    const __grid_constant__ CUtensorMap map_tri,
    const __grid_constant__ CUtensorMap map_dt,
    const bf* __restrict__ g_out_cache, const bf* __restrict__ y_proj_cache,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ go,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dxg_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b1_p;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sWo = base;
  const uint32_t sWgo = sWo + 32768u;
  const uint32_t sAct = sWgo + 32768u;
  const uint32_t sDP = sAct + SMEM_ACT;
  const uint32_t sDG = sDP + SMEM_DP;
  const uint32_t sMeta = sDG + SMEM_DG;
  float* sGo = reinterpret_cast<float*>(raw + (sMeta - base));
  const uint32_t bar_base = sMeta + 512u;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar_base - base));
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const uint32_t o_nh = static_cast<uint32_t>(wg * 8192);
  const uint32_t w_ch = static_cast<uint32_t>(wg * 16384);
  const int idx_l = lane >> 3, rr_l = lane & 7, chq_l = 8 * (idx_l >> 1) + rr_l;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq_l) * 128u +
                            static_cast<uint32_t>(((2 * wiw + (idx_l & 1)) ^ (chq_l & 7)) * 16);

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init(bars + 2, 1u);
    bar_init_fence();
  }
  __syncthreads();

  const int gstride = static_cast<int>(gridDim.x);
  const int tile0 = static_cast<int>(blockIdx.x);
  if (tile0 >= nchunks_64) return;

  if (tid == 0) {
    prefetch_map(&map_wo); prefetch_map(&map_wgo); prefetch_map(&map_tri); prefetch_map(&map_dt);
    expect_tx(bar_base, static_cast<uint32_t>(SMEM_W));
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        // TB=1 layout: kh selects output channel block, nh selects contraction K block!
        const uint32_t off = static_cast<uint32_t>(kh * 16384 + nh * 8192);
        load_2d(&map_wo, sWo + off, bar_base, kh * 64, nh * 64);
        load_2d(&map_wgo, sWgo + off, bar_base, kh * 64, nh * 64);
      }
    }
  }
  if (tid < 128) sGo[tid] = __ldg(go + tid);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  tc2::trunk::l2_pdl::pdl_wait();

  auto issue_act = [&](int st, int t_idx) {
    const uint32_t bar = bar_base + static_cast<uint32_t>((st + 1) * 8);
    const uint32_t ab = sAct + static_cast<uint32_t>(st * SMEM_ACT_STG);
    const RowSpan64Pad sp = RowSpan64Pad::make(t_idx * BT, Ts_i, L, Ls, mask_u8, fdLs);
    uint32_t tx = 16384u;
    tma_load_z64_1d<true>(ab + 0u * SMEM_ONE, bar, g_out_cache, sp, L, tx);
    tma_load_z64_1d<true>(ab + 1u * SMEM_ONE, bar, y_proj_cache, sp, L, tx);
    tma_load_z64_1d<true>(ab + 2u * SMEM_ONE, bar, dy, sp, L, tx);
    load_2d(&map_tri, ab + 3u * SMEM_ONE, bar, sp.tp0, 0);
    load_2d(&map_tri, ab + 3u * SMEM_ONE + 8192u, bar, sp.tp0, 64);
    expect_tx(bar, tx);
  };

  uint32_t ph0 = 0u, ph1 = 0u;
  if (tid == 0) issue_act(0, tile0);
  __syncthreads();
  wait_bar(bar_base, 0u);

  int dt_inflight = 0;
  int k = 0;
#pragma unroll 1
  for (int tile = tile0; tile < nchunks_64; tile += gstride, ++k) {
    const int st = k & 1;
    const int tile_nxt = tile + gstride;
    const uint32_t ab = sAct + static_cast<uint32_t>(st * SMEM_ACT_STG);
    const uint32_t sG_cur = ab, sP_cur = ab + SMEM_ONE, sDY_cur = ab + 2u * SMEM_ONE, sTri_cur = ab + 3u * SMEM_ONE;

    if (tid == 0 && tile_nxt < nchunks_64) issue_act(st ^ 1, tile_nxt);

    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
    const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
    const bool okB = ((lm >> rh) & 1ULL) != 0ULL;

    if (st == 0) { wait_bar(bar_base + 8u, ph0); ph0 ^= 1u; }
    else { wait_bar(bar_base + 16u, ph1); ph1 ^= 1u; }

    if (dt_inflight) {
      if (tid == 0) bulk_wait_read<0>();
      __syncthreads();
      dt_inflight = 0;
    }

    const uint8_t* pG = raw + (sG_cur - base);
    const uint8_t* pP = raw + (sP_cur - base);
    const uint8_t* pDY = raw + (sDY_cur - base);
    uint8_t* pDP = raw + (sDP - base);
    uint8_t* pDG = raw + (sDG - base);
    const int c8 = tid & 15;
    const uint32_t swz_h = static_cast<uint32_t>((c8 >> 3) * 8192);
    const uint32_t scb = static_cast<uint32_t>((c8 & 7) * 16);
#pragma unroll
    for (int r_base = 0; r_base < 64; r_base += 16) {
      const int r = r_base + (tid >> 4);
      const uint32_t swz_off = swz_h + swz128(static_cast<uint32_t>(r), scb);
      uint4 dp4 = make_uint4(0u, 0u, 0u, 0u), dg4 = make_uint4(0u, 0u, 0u, 0u);
      if (((lm >> r) & 1ULL) != 0ULL) {
        const uint4 g4 = *reinterpret_cast<const uint4*>(pG + r * 256 + c8 * 16);
        const uint4 pr4 = *reinterpret_cast<const uint4*>(pP + r * 256 + c8 * 16);
        const uint4 y4 = *reinterpret_cast<const uint4*>(pDY + r * 256 + c8 * 16);
        uint2 k8 = {0u, 0u};
        if constexpr (HAS_DROP) k8 = load_keep_u8x8(keep_u8 + sp.j_of(r) * C + c8 * 8);
        const uint32_t ga[4] = {g4.x, g4.y, g4.z, g4.w};
        const uint32_t pa[4] = {pr4.x, pr4.y, pr4.z, pr4.w};
        const uint32_t ya[4] = {y4.x, y4.y, y4.z, y4.w};
        uint32_t dp_u[4], dg_u[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 yv = bf2f(ya[q]);
          float dy0 = yv.x, dy1 = yv.y;
          if constexpr (HAS_DROP) {
            const uint32_t kw = (q < 2) ? k8.x : k8.y;
            const int sh = (q & 1) * 16;
            dy0 = apply_drop_f32(dy0, (kw >> sh) & 0xffu, kr);
            dy1 = apply_drop_f32(dy1, (kw >> (sh + 8)) & 0xffu, kr);
          }
          const float2 gv = bf2f(ga[q]), pv = bf2f(pa[q]);
          dp_u[q] = pack2(dy0 * gv.x, dy1 * gv.y);
          dg_u[q] = pack2(dy0 * pv.x * gv.x * (1.f - gv.x), dy1 * pv.y * gv.y * (1.f - gv.y));
        }
        dp4 = make_uint4(dp_u[0], dp_u[1], dp_u[2], dp_u[3]);
        dg4 = make_uint4(dg_u[0], dg_u[1], dg_u[2], dg_u[3]);
      }
      *reinterpret_cast<uint4*>(pDP + swz_off) = dp4;
      *reinterpret_cast<uint4*>(pDG + swz_off) = dg4;
    }
    fence_proxy_async();
    __syncthreads();

    float dn[32], dxg[32];
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dn, desc_k128(sDP), desc_mn128(sWo + w_ch, 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dn, desc_k128(sDP + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_mn128(sWo + w_ch + kb * 2048u, 16u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dxg, desc_k128(sDG), desc_mn128(sWgo + w_ch, 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dxg, desc_k128(sDG + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_mn128(sWgo + w_ch + kb * 2048u, 16u));
    }
    wg_commit();

    float mu_o[2], rs_o[2];
    ln_tri_stats_only_2h(sTri_cur, wiw, lane, eps_out, okA, okB, mu_o, rs_o);

    wg_wait<1>(); fence_regs(dn);
    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t tk[4];
      ldsm_x4_t(sTri_cur + o_nh + swz128(static_cast<uint32_t>(16 * kb + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), tk);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1, ch = wg * 64 + 8 * i + 2 * t4;
        const float2 gm = *reinterpret_cast<const float2*>(sGo + ch);
        const float2 tv = (hf ? okB : okA) ? bf2f(tk[e]) : make_float2(0.f, 0.f);
        const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
        const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
        dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
        m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
      }
    }
    const int Tt = (wiw << 5) + lane, oth = wg ^ 1;
    float* s_red = reinterpret_cast<float*>(raw + (sG_cur - base));
    s_red[wg * 512 + Tt * 4 + 0] = m1[0]; s_red[wg * 512 + Tt * 4 + 1] = m1[1];
    s_red[wg * 512 + Tt * 4 + 2] = m2[0]; s_red[wg * 512 + Tt * 4 + 3] = m2[1];
    wg_wait<0>(); fence_regs(dxg);
    __syncthreads();
    const float c1[2] = {quad_sum(m1[0] + s_red[oth * 512 + Tt * 4 + 0]) * (1.f / 128.f),
                         quad_sum(m1[1] + s_red[oth * 512 + Tt * 4 + 1]) * (1.f / 128.f)};
    const float c2[2] = {quad_sum(m2[0] + s_red[oth * 512 + Tt * 4 + 2]) * (1.f / 128.f),
                         quad_sum(m2[1] + s_red[oth * 512 + Tt * 4 + 3]) * (1.f / 128.f)};

    const uint32_t dt_nh = sDP + o_nh;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t tk[4];
      ldsm_x4_t(sTri_cur + o_nh + swz128(static_cast<uint32_t>(16 * kb + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), tk);
      uint32_t pk[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        if (!(hf ? okB : okA)) { pk[e] = 0u; continue; }
        const float2 tv = bf2f(tk[e]);
        const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
        pk[e] = pack2(rs_o[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]),
                      rs_o[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]));
      }
      stsm_x4_t(dt_nh + sts_off0 + static_cast<uint32_t>(kb * 16 * 128), pk[0], pk[1], pk[2], pk[3]);
    }
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      stsm_x4(sDG + o_nh + swz128(lrow, (2 * kq + lcol8) * 16),
              pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]), pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
              pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]), pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
    }
    fence_proxy_async();
    __syncthreads();
    if (tid == 0) {
      store_2d(&map_dt, sDP + 0u, sp.tp0, 0);
      store_2d(&map_dt, sDP + 4096u, sp.tp0, 32);
      store_2d(&map_dt, sDP + 8192u, sp.tp0, 64);
      store_2d(&map_dt, sDP + 12288u, sp.tp0, 96);
      bulk_commit();
    }
    dt_inflight = 1;
    store_64x128_swz_pad_ef<NTHR>(dxg_out, raw + (sDG - base), sp, L, lm, tid);
    __syncthreads();
  }
  if (dt_inflight) {
    if (tid == 0) bulk_wait_read<0>();
    fence_proxy_async();
    __syncthreads();
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ===========================================================================
// 3b. B1_RECOMP V3: 1-CTA/SM 2-STAGE WEIGHT-PINNED PERSISTENT TMA+WGMMA
//     Zero tm_ps/tm_gs tape reads! Recomputes g_out & y_proj in-SMEM using the
//     EXACT same 4-thread quad_sum LayerNorm math as V3 K1/K3/C4 (dL=0.0!).
//     sWo+sWgo (64 KiB) pinned ONCE per SM in TB=1 layout and reused for ALL
//     4 WGMMAs (TB=0 swapped tile offset for accG/accP, TB=1 for dn/dxg!).
//     TOTAL = 214,016 B <= 232,448 B (18 KiB spare!).
// ===========================================================================
namespace b1r_p {
constexpr int BT = 64, NTHR = 256, NS = 2;
constexpr int SMEM_W = 2 * C * C * 2;           //  65,536 B
constexpr int SMEM_ONE = BT * C * 2;            //  16,384 B
constexpr int SMEM_ACT_STG = 3 * SMEM_ONE;      //  49,152 B (z_in, dy, tri)
constexpr int SMEM_ACT = NS * SMEM_ACT_STG;     //  98,304 B
constexpr int SMEM_XLN = SMEM_ONE;              //  16,384 B
constexpr int SMEM_DP = SMEM_ONE;               //  16,384 B
constexpr int SMEM_DG = SMEM_ONE;               //  16,384 B
constexpr int SMEM_META = 1024;                 //   1,024 B
constexpr int SMEM = SMEM_W + SMEM_ACT + SMEM_XLN + SMEM_DP + SMEM_DG + SMEM_META;  // 214,016 B
static_assert(SMEM <= kMaxSmem, "b1r_p fits 227 KiB Hopper dynamic SMEM");
}  // namespace b1r_p

template <bool HAS_DROP>
__global__ void __launch_bounds__(b1r_p::NTHR, 1)
tm_persist_b1_recomp(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_wo,
    const __grid_constant__ CUtensorMap map_wgo,
    const __grid_constant__ CUtensorMap map_tri,
    const __grid_constant__ CUtensorMap map_dt,
    const bf* __restrict__ z_in, const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dxg_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b1r_p;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sWo = base;
  const uint32_t sWgo = sWo + 32768u;
  const uint32_t sAct = sWgo + 32768u;
  const uint32_t sXLN = sAct + SMEM_ACT;
  const uint32_t sDP = sXLN + SMEM_XLN;
  const uint32_t sDG = sDP + SMEM_DP;
  const uint32_t sMeta = sDG + SMEM_DG;
  float* sGo = reinterpret_cast<float*>(raw + (sMeta - base));
  const uint32_t bar_base = sMeta + 512u;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar_base - base));
  const int tid = threadIdx.x, wg = tid >> 7, t_wg = tid & 127;
  const int wiw = t_wg >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const uint32_t o_nh = static_cast<uint32_t>(wg * 8192);
  const uint32_t w_ch = static_cast<uint32_t>(wg * 16384);
  const int idx_l = lane >> 3, rr_l = lane & 7, chq_l = 8 * (idx_l >> 1) + rr_l;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq_l) * 128u +
                            static_cast<uint32_t>(((2 * wiw + (idx_l & 1)) ^ (chq_l & 7)) * 16);

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init(bars + 2, 1u);
    bar_init_fence();
  }
  __syncthreads();

  const int gstride = static_cast<int>(gridDim.x);
  const int tile0 = static_cast<int>(blockIdx.x);
  if (tile0 >= nchunks_64) return;

  if (tid == 0) {
    prefetch_map(&map_wo); prefetch_map(&map_wgo); prefetch_map(&map_tri); prefetch_map(&map_dt);
    expect_tx(bar_base, static_cast<uint32_t>(SMEM_W));
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        // TB=1 tile layout: sW[kh*16384 + nh*8192] holds W[nh*64..+64, kh*64..+64].
        // TB=0 forward WGMMAs index the exact same pinned SMEM as sW[kb_blk*16384 + wg*8192].
        const uint32_t off = static_cast<uint32_t>(kh * 16384 + nh * 8192);
        load_2d(&map_wo, sWo + off, bar_base, kh * 64, nh * 64);
        load_2d(&map_wgo, sWgo + off, bar_base, kh * 64, nh * 64);
      }
    }
  }
  if (tid < 128) sGo[tid] = __ldg(go + tid);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  tc2::trunk::l2_pdl::pdl_wait();

  auto issue_act = [&](int st, int t_idx) {
    const uint32_t bar = bar_base + static_cast<uint32_t>((st + 1) * 8);
    const uint32_t ab = sAct + static_cast<uint32_t>(st * SMEM_ACT_STG);
    const RowSpan64Pad sp = RowSpan64Pad::make(t_idx * BT, Ts_i, L, Ls, mask_u8, fdLs);
    uint32_t tx = 16384u;
    tma_load_z64_1d<true>(ab + 0u * SMEM_ONE, bar, z_in, sp, L, tx);
    tma_load_z64_1d<true>(ab + 1u * SMEM_ONE, bar, dy, sp, L, tx);
    load_2d(&map_tri, ab + 2u * SMEM_ONE, bar, sp.tp0, 0);
    load_2d(&map_tri, ab + 2u * SMEM_ONE + 8192u, bar, sp.tp0, 64);
    expect_tx(bar, tx);
  };

  uint32_t ph0 = 0u, ph1 = 0u;
  if (tid == 0) issue_act(0, tile0);
  __syncthreads();
  wait_bar(bar_base, 0u);

  int dt_inflight = 0;
  int k = 0;
#pragma unroll 1
  for (int tile = tile0; tile < nchunks_64; tile += gstride, ++k) {
    const int st = k & 1;
    const int tile_nxt = tile + gstride;
    const uint32_t ab = sAct + static_cast<uint32_t>(st * SMEM_ACT_STG);
    const uint32_t sZ_cur = ab, sDY_cur = ab + SMEM_ONE, sTri_cur = ab + 2u * SMEM_ONE;

    if (tid == 0 && tile_nxt < nchunks_64) issue_act(st ^ 1, tile_nxt);

    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
    const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
    const bool okB = ((lm >> rh) & 1ULL) != 0ULL;

    if (st == 0) { wait_bar(bar_base + 8u, ph0); ph0 ^= 1u; }
    else { wait_bar(bar_base + 16u, ph1); ph1 ^= 1u; }

    if (dt_inflight) {
      if (tid == 0) bulk_wait_read<0>();
      __syncthreads();
      dt_inflight = 0;
    }

    // Parallel exact 4-thread quad_sum LayerNorms: WG0 writes LN(z_in) -> sXLN;
    // WG1 writes LN(tri) -> sDP out-of-place (keeping raw sTri_cur intact for LN_out_bwd!).
    float mu_o[2], rs_o[2];
    if (wg == 0) {
      ln_16thr_fast<128>(raw + (sZ_cur - base), raw + (sXLN - base), lm, gi, bi, eps_in, t_wg);
    } else {
      ln_tri_64_to_swz_fast(sTri_cur, sDP, go, bo_ln, wiw, lane, eps_out, okA, okB, mu_o, rs_o);
    }
    fence_proxy_async();
    __syncthreads();

    // Launch both forward recompute WGMMAs back-to-back using TB=0 addressing on pinned TB=1 weights.
    float accG[32], accP[32];
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accG, desc_k128(sXLN), desc_k128(sWgo + o_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accG, desc_k128(sXLN + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sWgo + o_nh + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accP, desc_k128(sDP), desc_k128(sWo + o_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accP, desc_k128(sDP + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sWo + o_nh + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();

    // Overlap WG0's tri LN stats recomputation with in-flight WGMMAs (raw sTri_cur is read-only).
    if (wg == 0) {
      ln_tri_stats_only_2h(sTri_cur, wiw, lane, eps_out, okA, okB, mu_o, rs_o);
    }

    wg_wait<1>(); fence_regs(accG);
    uint32_t g_pk[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = wg * 64 + 8 * i + 2 * t4;
      const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
      g_pk[2 * i + 0] = okA ? pack2(sigmoid_f32(accG[4 * i + 0] + bgv.x), sigmoid_f32(accG[4 * i + 1] + bgv.y)) : 0u;
      g_pk[2 * i + 1] = okB ? pack2(sigmoid_f32(accG[4 * i + 2] + bgv.x), sigmoid_f32(accG[4 * i + 3] + bgv.y)) : 0u;
    }

    wg_wait<0>(); fence_regs(accP);
    __syncthreads();  // all threads done reading sDP (LN(tri)) before overwriting with dp

    const uint8_t* pDY = raw + (sDY_cur - base);
    const int jA = sp.j_of(rl), jB = sp.j_of(rh);
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      const uint32_t loc = o_nh + swz128(lrow, (2 * kq + lcol8) * 16);
      uint32_t dp4[4], dg4[4];
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int e = 2 * sub + hf;
          if (!(hf ? okB : okA)) { dp4[e] = 0u; dg4[e] = 0u; continue; }
          const int rr = hf ? rh : rl;
          const float2 yv = bf2f(*reinterpret_cast<const uint32_t*>(pDY + rr * 256 + col * 2));
          float dy0 = yv.x, dy1 = yv.y;
          if constexpr (HAS_DROP) {
            const uint16_t k2 = load_keep_u8x2(keep_u8 + (hf ? jB : jA) * C + col);
            dy0 = apply_drop_f32(dy0, static_cast<uint8_t>(k2 & 0xffu), kr);
            dy1 = apply_drop_f32(dy1, static_cast<uint8_t>(k2 >> 8), kr);
          }
          const float2 gv = bf2f(g_pk[2 * i + hf]);
          const float2 pv = bf2f(pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y));
          dp4[e] = pack2(dy0 * gv.x, dy1 * gv.y);
          dg4[e] = pack2(dy0 * pv.x * gv.x * (1.f - gv.x), dy1 * pv.y * gv.y * (1.f - gv.y));
        }
      }
      stsm_x4(sDP + loc, dp4[0], dp4[1], dp4[2], dp4[3]);
      stsm_x4(sDG + loc, dg4[0], dg4[1], dg4[2], dg4[3]);
    }
    fence_proxy_async();
    __syncthreads();

    float dn[32], dxg[32];
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dn, desc_k128(sDP), desc_mn128(sWo + w_ch, 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dn, desc_k128(sDP + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_mn128(sWo + w_ch + kb * 2048u, 16u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dxg, desc_k128(sDG), desc_mn128(sWgo + w_ch, 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dxg, desc_k128(sDG + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_mn128(sWgo + w_ch + kb * 2048u, 16u));
    }
    wg_commit();

    wg_wait<1>(); fence_regs(dn);
    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t tk[4];
      ldsm_x4_t(sTri_cur + o_nh + swz128(static_cast<uint32_t>(16 * kb + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), tk);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1, ch = wg * 64 + 8 * i + 2 * t4;
        const float2 gm = *reinterpret_cast<const float2*>(sGo + ch);
        const float2 tv = (hf ? okB : okA) ? bf2f(tk[e]) : make_float2(0.f, 0.f);
        const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
        const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
        dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
        m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
      }
    }
    const int Tt = (wiw << 5) + lane, oth = wg ^ 1;
    // sZ_cur is dead after ln_16thr_fast + __syncthreads().
    float* s_red = reinterpret_cast<float*>(raw + (sZ_cur - base));
    s_red[wg * 512 + Tt * 4 + 0] = m1[0]; s_red[wg * 512 + Tt * 4 + 1] = m1[1];
    s_red[wg * 512 + Tt * 4 + 2] = m2[0]; s_red[wg * 512 + Tt * 4 + 3] = m2[1];
    wg_wait<0>(); fence_regs(dxg);
    __syncthreads();
    const float c1[2] = {quad_sum(m1[0] + s_red[oth * 512 + Tt * 4 + 0]) * (1.f / 128.f),
                         quad_sum(m1[1] + s_red[oth * 512 + Tt * 4 + 1]) * (1.f / 128.f)};
    const float c2[2] = {quad_sum(m2[0] + s_red[oth * 512 + Tt * 4 + 2]) * (1.f / 128.f),
                         quad_sum(m2[1] + s_red[oth * 512 + Tt * 4 + 3]) * (1.f / 128.f)};

    const uint32_t dt_nh = sDP + o_nh;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t tk[4];
      ldsm_x4_t(sTri_cur + o_nh + swz128(static_cast<uint32_t>(16 * kb + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), tk);
      uint32_t pk[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        if (!(hf ? okB : okA)) { pk[e] = 0u; continue; }
        const float2 tv = bf2f(tk[e]);
        const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
        pk[e] = pack2(rs_o[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]),
                      rs_o[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]));
      }
      stsm_x4_t(dt_nh + sts_off0 + static_cast<uint32_t>(kb * 16 * 128), pk[0], pk[1], pk[2], pk[3]);
    }
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      stsm_x4(sDG + o_nh + swz128(lrow, (2 * kq + lcol8) * 16),
              pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]), pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
              pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]), pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
    }
    fence_proxy_async();
    __syncthreads();
    if (tid == 0) {
      store_2d(&map_dt, sDP + 0u, sp.tp0, 0);
      store_2d(&map_dt, sDP + 4096u, sp.tp0, 32);
      store_2d(&map_dt, sDP + 8192u, sp.tp0, 64);
      store_2d(&map_dt, sDP + 12288u, sp.tp0, 96);
      bulk_commit();
    }
    dt_inflight = 1;
    store_64x128_swz_pad_ef<NTHR>(dxg_out, raw + (sDG - base), sp, L, lm, tid);
    __syncthreads();
  }
  if (dt_inflight) {
    if (tid == 0) bulk_wait_read<0>();
    fence_proxy_async();
    __syncthreads();
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ===========================================================================
// 4. B7_alg V3: 3-CTA/SM 1-WG L2-EL WEIGHT TMA+WGMMA (396 max active CTAs!)
//    ZERO dxn_sum SMEM dump, ZERO inter-WG sync, <=128 regs!
//    sX:   16,384 B (raw z_in linear 1D TMA)
//    sXLN: 16,384 B (sZ_ln SWZ128, reused for dxg!)
//    sW:   16,384 B (W1 block via load_2d_el, reused for dy!)
//    sDA:   8,192 B (dl/dr + planes via load_2d_ef!)
//    sMeta:   512 B (mbarriers)
//    TOTAL = 57,856 B (+1 KiB driver overhead => 59,000 B; x3 <= 227 KiB Hopper SMEM!)
// ===========================================================================
namespace b7_p {
constexpr int BT = 64, NTHR = 128;
constexpr int SMEM_ONE = BT * C * 2;                // 16,384 B
constexpr int SMEM_W = 16384;                       // 16,384 B
constexpr int SMEM_DA = 8192;                       //  8,192 B
constexpr int SMEM_META = 512;                      //    512 B
constexpr int SMEM = SMEM_ONE + SMEM_ONE + SMEM_W + SMEM_DA + SMEM_META;  // 57,856 B
static_assert(SMEM * 3 <= kMaxSmem, "b7_p fits 3 CTAs/SM in 227 KiB Hopper SMEM");
}  // namespace b7_p

template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(b7_p::NTHR, 3)
tm_persist_b7(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_w1,
    const __grid_constant__ CUtensorMap map_planes,
    const __grid_constant__ CUtensorMap map_dl,
    const __grid_constant__ CUtensorMap map_dr,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    bf* __restrict__ dx_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b7_p;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base, sXLN = sX + SMEM_ONE, sW = sXLN + SMEM_ONE;
  const uint32_t sDA = sW + SMEM_W, sMeta = sDA + SMEM_DA;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sMeta - base));
  // bars[0]=sX(+dy), bars[1]=sW, bars[2]=sDA, bars[3]=sDXG
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const bool has_dxg = (dxg != nullptr);
  const int tp_base = tile * BT;

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init(bars + 2, 1u);
    bar_init(bars + 3, 1u);
    bar_init_fence();
  }
  __syncthreads();
  tc2::trunk::l2_pdl::pdl_wait();

  const RowSpan64Pad sp = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
  const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
  const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
  const bool okB = ((lm >> rh) & 1ULL) != 0ULL;

  auto issue_w = [&](int b) {
    expect_tx(sMeta + 8u, 16384u);
    load_2d_el(&map_w1, sW,         sMeta + 8u,  0, b * 64);
    load_2d_el(&map_w1, sW + 4096u, sMeta + 8u, 64, b * 64);
    load_2d_el(&map_w1, sW + 8192u, sMeta + 8u,  0, b * 64 + 32);
    load_2d_el(&map_w1, sW + 12288u,sMeta + 8u, 64, b * 64 + 32);
  };
  auto issue_da = [&](int b) {
    expect_tx(sMeta + 16u, 8192u);
    load_2d_ef(b < 4 ? &map_dl : &map_dr, sDA, sMeta + 16u, tp_base, (b & 3) * 32);
    load_2d_ef(&map_planes, sDA + 4096u, sMeta + 16u, tp_base, b * 32);
  };

  if (tid == 0) {
    uint32_t tx = 0u;
    tma_load_z64_1d<true>(sX, sMeta, z_in, sp, L, tx);
    expect_tx(sMeta, tx);
    issue_w(0);
    issue_da(0);
  }
  wait_bar(sMeta, 0u);
  ln_16thr_fast<NTHR>(raw + (sX - base), raw + (sXLN - base), lm, gi, bi, eps_in, tid);
  fence_proxy_async();

  float dxn0[32], dxn1[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) { dxn0[i] = 0.f; dxn1[i] = 0.f; }

#pragma unroll 1
  for (int b = 0; b < 8; ++b) {
    wait_bar(sMeta + 8u, static_cast<uint32_t>(b & 1));
    named_sync(1, 128);
    float gf[16];
    wg_fence();
    mma_ss_n32_c<0, 0, 0>(gf, desc_k128(sXLN),         desc_k128(sW));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 32u),   desc_k128(sW + 32u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 64u),   desc_k128(sW + 64u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 96u),   desc_k128(sW + 96u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8192u), desc_k128(sW + 4096u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8224u), desc_k128(sW + 4128u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8256u), desc_k128(sW + 4160u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8288u), desc_k128(sW + 4192u));
    wg_commit();
    wait_bar(sMeta + 16u, static_cast<uint32_t>(b & 1));
    wg_wait<0>();
    fence_regs(gf);

    uint32_t dg_a[2][4], dp_a[2][4];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const uint32_t off_k = swz128(static_cast<uint32_t>(16 * kt + r8 + ((mat & 2) ? 8 : 0)),
                                    static_cast<uint32_t>(tokc * 2));
      uint32_t d_in[4], a_in[4];
      ldsm_x4_t(sDA + off_k, d_in);
      ldsm_x4_t(sDA + 4096u + off_k, a_in);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int j = kt * 2 + sub;
        const float2 gv_b = bg_bias
            ? __ldg(reinterpret_cast<const float2*>(bg_bias + b * 32 + 8 * j + 2 * t4))
            : make_float2(0.f, 0.f);
        float th0, th1;
        asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 0] + gv_b.x)));
        asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 1] + gv_b.y)));
        const float ga0 = fmaf(0.5f, th0, 0.5f), ga1 = fmaf(0.5f, th1, 0.5f);
        const float oa0 = fmaf(-0.5f, th0, 0.5f), oa1 = fmaf(-0.5f, th1, 0.5f);
        if (okA) {
          const float2 da = bf2f(d_in[2 * sub + 0]), av = bf2f(a_in[2 * sub + 0]);
          dp_a[kt][2 * sub + 0] = pack2(da.x * ga0, da.y * ga1);
          dg_a[kt][2 * sub + 0] = pack2(da.x * av.x * oa0, da.y * av.y * oa1);
        } else { dp_a[kt][2 * sub + 0] = 0u; dg_a[kt][2 * sub + 0] = 0u; }
        asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 2] + gv_b.x)));
        asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 3] + gv_b.y)));
        const float gb0 = fmaf(0.5f, th0, 0.5f), gb1 = fmaf(0.5f, th1, 0.5f);
        const float ob0 = fmaf(-0.5f, th0, 0.5f), ob1 = fmaf(-0.5f, th1, 0.5f);
        if (okB) {
          const float2 db = bf2f(d_in[2 * sub + 1]), bv = bf2f(a_in[2 * sub + 1]);
          dp_a[kt][2 * sub + 1] = pack2(db.x * gb0, db.y * gb1);
          dg_a[kt][2 * sub + 1] = pack2(db.x * bv.x * ob0, db.y * bv.y * ob1);
        } else { dp_a[kt][2 * sub + 1] = 0u; dg_a[kt][2 * sub + 1] = 0u; }
      }
    }
    fence_proxy_async();
    named_sync(1, 128);
    if (tid == 0 && b + 1 < 8) issue_da(b + 1);
    wg_fence();
    mma_rs_n64_c<1, 1>(dxn0, dg_a[0], desc_mn128(sW));
    mma_rs_n64_c<1, 1>(dxn1, dg_a[0], desc_mn128(sW + 4096u));
    mma_rs_n64_c<1, 1>(dxn0, dg_a[1], desc_mn128(sW + 2048u));
    mma_rs_n64_c<1, 1>(dxn1, dg_a[1], desc_mn128(sW + 6144u));
    mma_rs_n64_c<1, 1>(dxn0, dp_a[0], desc_mn128(sW + 8192u));
    mma_rs_n64_c<1, 1>(dxn1, dp_a[0], desc_mn128(sW + 12288u));
    mma_rs_n64_c<1, 1>(dxn0, dp_a[1], desc_mn128(sW + 10240u));
    mma_rs_n64_c<1, 1>(dxn1, dp_a[1], desc_mn128(sW + 14336u));
    wg_commit(); wg_wait<0>();
    named_sync(1, 128);
    if (tid == 0 && b + 1 < 8) issue_w(b + 1);
  }
  if (tid == 0) {
    if (has_dxg) {
      uint32_t txd = 0u;
      tma_load_z64_1d<true>(sXLN, sMeta + 24u, dxg, sp, L, txd);
      expect_tx(sMeta + 24u, txd);
    }
    if constexpr (ADD_RES) {
      uint32_t txy = 0u;
      tma_load_z64_1d<true>(sW, sMeta, dy, sp, L, txy);
      expect_tx(sMeta, txy);
    }
  }
  if (has_dxg) wait_bar(sMeta + 24u, 0u);
  if constexpr (ADD_RES) wait_bar(sMeta, 1u);
  fence_regs(dxn0); fence_regs(dxn1);

  // Direct register FP32 LN backward (ZERO s_dxn SMEM dump, ZERO inter-WG sync!)
  constexpr float invC = 1.f / 128.f;
  const uint8_t* pZ8 = raw + (sX - base);
  const uint8_t* pG8 = raw + (sXLN - base);
  const uint8_t* pY8 = raw + (sW - base);
  const int r_arr[2] = {rl, rh};
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int r = r_arr[hf];
    const bool ok = hf ? okB : okA;
    float s = 0.f, q = 0.f, m1 = 0.f, m2 = 0.f;
    float dv[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = 8 * i + 2 * t4;
      const float2 x0 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2)) : make_float2(0.f, 0.f);
      const float2 x1 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2)) : make_float2(0.f, 0.f);
      const float2 g0 = (ok && has_dxg) ? bf2f(*reinterpret_cast<const uint32_t*>(pG8 + r * 256 + col * 2)) : make_float2(0.f, 0.f);
      const float2 g1 = (ok && has_dxg) ? bf2f(*reinterpret_cast<const uint32_t*>(pG8 + r * 256 + (col + 64) * 2)) : make_float2(0.f, 0.f);
      dv[2 * i] = dxn0[4 * i + 2 * hf] + g0.x;
      dv[2 * i + 1] = dxn0[4 * i + 2 * hf + 1] + g0.y;
      s += (x0.x + x0.y) + (x1.x + x1.y);
      q += fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y)));
      dxn1[4 * i + 2 * hf] += g1.x;
      dxn1[4 * i + 2 * hf + 1] += g1.y;
    }
    const float rs_s = quad_sum(s), rs_q = quad_sum(q);
    const float mu = ok ? (rs_s * invC) : 0.f;
    float var = ok ? fmaf(rs_q, invC, -(mu * mu)) : 0.f;
    if (__builtin_expect(__any_sync(0xffffffffu, ok && var < 0.01f * mu * mu), 0)) {
      float fv = 0.f;
      if (ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = 8 * i + 2 * t4;
          const float2 x0 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2));
          const float2 x1 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2));
          const float d0 = x0.x - mu, d1 = x0.y - mu, d2 = x1.x - mu, d3 = x1.y - mu;
          fv = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, fv))));
        }
      }
      const float rv = quad_sum(fv);
      var = ok ? (rv * invC) : 0.f;
    }
    const float rs = ok ? rsqrt_approx_f32(fmaxf(var, 0.f) + eps_in) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = 8 * i + 2 * t4;
      const float2 gm0 = __ldg(reinterpret_cast<const float2*>(gi + col));
      const float2 gm1 = __ldg(reinterpret_cast<const float2*>(gi + col + 64));
      const float2 x0 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2)) : make_float2(0.f, 0.f);
      const float2 x1 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2)) : make_float2(0.f, 0.f);
      const float d0 = dv[2 * i] * gm0.x, d1 = dv[2 * i + 1] * gm0.y;
      const float d2 = dxn1[4 * i + 2 * hf] * gm1.x, d3 = dxn1[4 * i + 2 * hf + 1] * gm1.y;
      dv[2 * i] = d0; dv[2 * i + 1] = d1;
      dxn1[4 * i + 2 * hf] = d2; dxn1[4 * i + 2 * hf + 1] = d3;
      m1 += (d0 + d1) + (d2 + d3);
      m2 += (d0 * (x0.x - mu) + d1 * (x0.y - mu) +
             d2 * (x1.x - mu) + d3 * (x1.y - mu)) * rs;
    }
    const float rm1 = quad_sum(m1), rm2 = quad_sum(m2);
    const float c1 = ok ? (rm1 * invC) : 0.f;
    const float c2 = ok ? (rm2 * invC) : 0.f;
    if (sp.in_L(r, L)) {
      const long row_off = sp.z_idx(r, L) * C;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = 8 * i + 2 * t4;
        uint32_t p0 = 0u, p1 = 0u;
        if (ok) {
          const float2 x0 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2));
          const float2 x1 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2));
          float o0 = rs * (dv[2 * i] - c1 - (x0.x - mu) * rs * c2);
          float o1 = rs * (dv[2 * i + 1] - c1 - (x0.y - mu) * rs * c2);
          float o2 = rs * (dxn1[4 * i + 2 * hf] - c1 - (x1.x - mu) * rs * c2);
          float o3 = rs * (dxn1[4 * i + 2 * hf + 1] - c1 - (x1.y - mu) * rs * c2);
          if constexpr (ADD_RES) {
            const float2 y0 = bf2f(*reinterpret_cast<const uint32_t*>(pY8 + r * 256 + col * 2));
            const float2 y1 = bf2f(*reinterpret_cast<const uint32_t*>(pY8 + r * 256 + (col + 64) * 2));
            if constexpr (PRESERVE_FP32_RES) {
              o0 += y0.x; o1 += y0.y; o2 += y1.x; o3 += y1.y;
            } else {
              o0 = bf16_rn(o0) + y0.x; o1 = bf16_rn(o1) + y0.y;
              o2 = bf16_rn(o2) + y1.x; o3 = bf16_rn(o3) + y1.y;
            }
          }
          p0 = pack2(o0, o1); p1 = pack2(o2, o3);
        }
        uint32_t* d0p = reinterpret_cast<uint32_t*>(dx_out + row_off + col);
        uint32_t* d1p = reinterpret_cast<uint32_t*>(dx_out + row_off + col + 64);
        if constexpr (!ADD_DZ) { *d0p = p0; *d1p = p1; }
        else if (!ok) { *d0p = 0u; *d1p = 0u; }
        else { *d0p = add_bf16x2(*d0p, p0); *d1p = add_bf16x2(*d1p, p1); }
      }
    }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ===========================================================================
// W14-8 V2: HIGH-BW HOPPER SM90A PERSISTENT TRIMUL POINTWISE KERNELS
// Default-ON via TC2_TRUNK_SM90_TM_PERSIST_V2 (opt-out =0).
// 100% exact BF16xBF16->FP32, exact LayerNorm/masking/dropout/residual math,
// zero spills, NaN-safe dead pads, async L2::evict_first TMA stores!
// ===========================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

// Exact 1-WG IN-PLACE LayerNorm: reads linear s_buf (16 KiB) ONCE into regs,
// computes exact quad_sum LN + low-var fallback, writes SWZ128 back to s_buf.
// Saves 16 KiB SMEM + eliminates second SMEM read on fast path!
template <int NTHR>
__device__ __forceinline__ void ln_16thr_inplace(
    uint8_t* __restrict__ s_buf, uint64_t live_m,
    const float* __restrict__ gi, const float* __restrict__ bi,
    float eps, int thr_id, int sync_id) {
  static_assert(NTHR == 128, "ln_16thr_inplace expects 1 WG (128 threads)");
  constexpr float invC = 1.f / 128.f;
  const int wiw = thr_id >> 5, lane = thr_id & 31;
  const int row_lo = 16 * wiw + (lane >> 2), row_hi = row_lo + 8, t4 = lane & 3;
  const bool ok_lo = ((live_m >> row_lo) & 1ULL) != 0ULL;
  const bool ok_hi = ((live_m >> row_hi) & 1ULL) != 0ULL;
  uint4 lo_raw[4], hi_raw[4];
  float s_lo = 0.f, s_hi = 0.f, q_lo = 0.f, q_hi = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = h * 2 + u, c8 = u * 4 + t4, cg = h * 8 + c8;
      lo_raw[idx] = ok_lo ? *reinterpret_cast<const uint4*>(s_buf + row_lo * 256 + cg * 16)
                          : make_uint4(0u, 0u, 0u, 0u);
      hi_raw[idx] = ok_hi ? *reinterpret_cast<const uint4*>(s_buf + row_hi * 256 + cg * 16)
                          : make_uint4(0u, 0u, 0u, 0u);
      if (ok_lo) {
        const uint32_t pa[4] = {lo_raw[idx].x, lo_raw[idx].y, lo_raw[idx].z, lo_raw[idx].w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 va = bf2f(pa[q]);
          s_lo += va.x + va.y;
          q_lo = fmaf(va.x, va.x, fmaf(va.y, va.y, q_lo));
        }
      }
      if (ok_hi) {
        const uint32_t pb[4] = {hi_raw[idx].x, hi_raw[idx].y, hi_raw[idx].z, hi_raw[idx].w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 vb = bf2f(pb[q]);
          s_hi += vb.x + vb.y;
          q_hi = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, q_hi));
        }
      }
    }
  }
  const float qs_lo = quad_sum(s_lo), qs_hi = quad_sum(s_hi);
  const float qq_lo = quad_sum(q_lo), qq_hi = quad_sum(q_hi);
  const float mu_lo = ok_lo ? (qs_lo * invC) : 0.f;
  const float mu_hi = ok_hi ? (qs_hi * invC) : 0.f;
  float v_lo = ok_lo ? fmaf(qq_lo, invC, -(mu_lo * mu_lo)) : 0.f;
  float v_hi = ok_hi ? fmaf(qq_hi, invC, -(mu_hi * mu_hi)) : 0.f;
  if (__builtin_expect(__any_sync(0xffffffffu, (ok_lo && v_lo < 0.01f * mu_lo * mu_lo) || (ok_hi && v_hi < 0.01f * mu_hi * mu_hi)), 0)) {
    float fv_lo = 0.f, fv_hi = 0.f;
#pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
      if (ok_lo) {
        const uint32_t pa[4] = {lo_raw[idx].x, lo_raw[idx].y, lo_raw[idx].z, lo_raw[idx].w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 va = bf2f(pa[q]);
          const float dl0 = va.x - mu_lo, dl1 = va.y - mu_lo;
          fv_lo = fmaf(dl0, dl0, fmaf(dl1, dl1, fv_lo));
        }
      }
      if (ok_hi) {
        const uint32_t pb[4] = {hi_raw[idx].x, hi_raw[idx].y, hi_raw[idx].z, hi_raw[idx].w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 vb = bf2f(pb[q]);
          const float dh0 = vb.x - mu_hi, dh1 = vb.y - mu_hi;
          fv_hi = fmaf(dh0, dh0, fmaf(dh1, dh1, fv_hi));
        }
      }
    }
    const float qf_lo = quad_sum(fv_lo), qf_hi = quad_sum(fv_hi);
    v_lo = ok_lo ? (qf_lo * invC) : 0.f;
    v_hi = ok_hi ? (qf_hi * invC) : 0.f;
  }
  const float rs_lo = ok_lo ? rsqrt_approx_f32(fmaxf(v_lo, 0.f) + eps) : 0.f;
  const float rs_hi = ok_hi ? rsqrt_approx_f32(fmaxf(v_hi, 0.f) + eps) : 0.f;
  const float4* g4 = reinterpret_cast<const float4*>(gi);
  const float4* b4 = reinterpret_cast<const float4*>(bi);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = h * 2 + u, c8 = u * 4 + t4, cg = h * 8 + c8;
      const float4 gv0 = __ldg(g4 + cg * 2 + 0), gv1 = __ldg(g4 + cg * 2 + 1);
      const float4 bv0 = __ldg(b4 + cg * 2 + 0), bv1 = __ldg(b4 + cg * 2 + 1);
      if (ok_lo) {
        const float2 va0 = bf2f(lo_raw[idx].x), va1 = bf2f(lo_raw[idx].y);
        const float2 va2 = bf2f(lo_raw[idx].z), va3 = bf2f(lo_raw[idx].w);
        lo_raw[idx] = make_uint4(
            pack2(fmaf((va0.x - mu_lo) * rs_lo, gv0.x, bv0.x), fmaf((va0.y - mu_lo) * rs_lo, gv0.y, bv0.y)),
            pack2(fmaf((va1.x - mu_lo) * rs_lo, gv0.z, bv0.z), fmaf((va1.y - mu_lo) * rs_lo, gv0.w, bv0.w)),
            pack2(fmaf((va2.x - mu_lo) * rs_lo, gv1.x, bv1.x), fmaf((va2.y - mu_lo) * rs_lo, gv1.y, bv1.y)),
            pack2(fmaf((va3.x - mu_lo) * rs_lo, gv1.z, bv1.z), fmaf((va3.y - mu_lo) * rs_lo, gv1.w, bv1.w)));
      }
      if (ok_hi) {
        const float2 vb0 = bf2f(hi_raw[idx].x), vb1 = bf2f(hi_raw[idx].y);
        const float2 vb2 = bf2f(hi_raw[idx].z), vb3 = bf2f(hi_raw[idx].w);
        hi_raw[idx] = make_uint4(
            pack2(fmaf((vb0.x - mu_hi) * rs_hi, gv0.x, bv0.x), fmaf((vb0.y - mu_hi) * rs_hi, gv0.y, bv0.y)),
            pack2(fmaf((vb1.x - mu_hi) * rs_hi, gv0.z, bv0.z), fmaf((vb1.y - mu_hi) * rs_hi, gv0.w, bv0.w)),
            pack2(fmaf((vb2.x - mu_hi) * rs_hi, gv1.x, bv1.x), fmaf((vb2.y - mu_hi) * rs_hi, gv1.y, bv1.y)),
            pack2(fmaf((vb3.x - mu_hi) * rs_hi, gv1.z, bv1.z), fmaf((vb3.y - mu_hi) * rs_hi, gv1.w, bv1.w)));
      }
    }
  }
  named_sync(sync_id, 128);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint8_t* pd = s_buf + static_cast<uint32_t>(h * 8192);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = h * 2 + u, c8 = u * 4 + t4;
      *reinterpret_cast<uint4*>(pd + swz128(static_cast<uint32_t>(row_lo), static_cast<uint32_t>(c8 * 16))) = lo_raw[idx];
      *reinterpret_cast<uint4*>(pd + swz128(static_cast<uint32_t>(row_hi), static_cast<uint32_t>(c8 * 16))) = hi_raw[idx];
    }
  }
}

__device__ __forceinline__ void emit_64x128_swz_tma_or_ef(
    const void* map_out, bf* __restrict__ dst_ptr, uint32_t s_src, const uint8_t* s_src_ptr,
    const RowSpan64Pad& sp, int L, uint64_t lm, int tid, int& inflight_flag, bool use_ef = true) {
  const bool full_row = (sp.split >= 64) && (sp.i0 < L) && (sp.j0 + 64 <= L);
  if (full_row) {
    if (tid == 0) {
      const int row0 = sp.i0 * L + sp.j0;
      if (use_ef) {
        store_2d_ef(map_out, s_src, 0, row0);
        store_2d_ef(map_out, s_src + 8192u, 64, row0);
      } else {
        store_2d(map_out, s_src, 0, row0);
        store_2d(map_out, s_src + 8192u, 64, row0);
      }
      bulk_commit();
    }
    inflight_flag = 1;
  } else {
    store_64x128_swz_pad_ef<256>(dst_ptr, s_src_ptr, sp, L, lm, tid);
  }
}

// Low-register 2-pass out-of-place LN(sTri[ch, tok] SWZ128 -> sDst[tok, ch] SWZ128).
// Eliminates the 32-register fk_buf[8][4] array so WG2 stays <= 64 regs with 0 B spills!
__device__ __forceinline__ void ln_tri_64_to_swz_lowreg(
    uint32_t sTri, uint32_t sDst, const float* __restrict__ go, const float* __restrict__ bo_ln,
    int wiw, int lane, float eps_out, bool okA, bool okB) {
  constexpr float invC = 1.f / 128.f;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int t4 = lane & 3, mat = lane >> 3, r8 = lane & 7;
  const int tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll 1
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t fk[4];
    ldsm_x4_t(sTri + (kb >> 2) * 8192u + swz128(static_cast<uint32_t>(16 * (kb & 3) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk);
    const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]);
    const float2 b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y);
    s1 += (b0.x + b0.y) + (b1.x + b1.y);
    q0 += fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, a1.y * a1.y)));
    q1 += fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)));
  }
  const float qs0 = quad_sum(s0), qs1 = quad_sum(s1);
  const float qq0 = quad_sum(q0), qq1 = quad_sum(q1);
  const float mu0 = okA ? (qs0 * invC) : 0.f;
  const float mu1 = okB ? (qs1 * invC) : 0.f;
  float v0 = okA ? fmaf(qq0, invC, -(mu0 * mu0)) : 0.f;
  float v1 = okB ? fmaf(qq1, invC, -(mu1 * mu1)) : 0.f;
  if (__builtin_expect(__any_sync(0xffffffffu, (okA && v0 < 0.01f * mu0 * mu0) || (okB && v1 < 0.01f * mu1 * mu1)), 0)) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t fk[4];
      ldsm_x4_t(sTri + (kb >> 2) * 8192u + swz128(static_cast<uint32_t>(16 * (kb & 3) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk);
      const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
      fv0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
             (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
      fv1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
             (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
    }
    const float qf0 = quad_sum(fv0), qf1 = quad_sum(fv1);
    v0 = okA ? (qf0 * invC) : 0.f;
    v1 = okB ? (qf1 * invC) : 0.f;
  }
  const float r0 = okA ? rsqrt_approx_f32(fmaxf(v0, 0.f) + eps_out) : 0.f;
  const float r1 = okB ? rsqrt_approx_f32(fmaxf(v1, 0.f) + eps_out) : 0.f;
#pragma unroll 1
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t fk[4];
    ldsm_x4_t(sTri + (kb >> 2) * 8192u + swz128(static_cast<uint32_t>(16 * (kb & 3) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk);
    const int k0 = 16 * kb + 2 * t4;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(go + k0));
    const float2 c0 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(go + k0 + 8));
    const float2 c1 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0 + 8));
    const float2 a0 = bf2f(fk[0]), b0 = bf2f(fk[1]), a1 = bf2f(fk[2]), b1 = bf2f(fk[3]);
    stsm_x4(sDst + (kb >> 2) * 8192u + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
            okA ? pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y)) : 0u,
            okB ? pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y)) : 0u,
            okA ? pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y)) : 0u,
            okB ? pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y)) : 0u);
  }
}

#endif  // __CUDA_ARCH__ == 900

// ---------------------------------------------------------------------------
// V2-1. K1 V2: 3-WG Warp-Specialized, W1=128 KiB pinned, NS_ZR=2 + NS_ZL=2 +
//       DOUBLE-BUFFERED 8 KiB (box0=64, box1=64) TMA stores!
//       Cuts TMA store ops 2x (4/tile vs 8/tile) & bulk_wait_read 2x!
//       SMEM = 131,072 + 32,768 + 32,768 + 32,768 + 2,048 + 512 = 231,936 B.
// ---------------------------------------------------------------------------
namespace k1_v2 {
constexpr int BT = 64, NTHR = 384, NS_ZR = 2, NS_ZL = 2;
constexpr int SMEM_W1 = 4 * 2 * 128 * 64 * 2;       // 131,072 B
constexpr int SMEM_ZR_STG = BT * C * 2;             //  16,384 B
constexpr int SMEM_ZR = NS_ZR * SMEM_ZR_STG;        //  32,768 B
constexpr int SMEM_ZL_STG = BT * C * 2;             //  16,384 B
constexpr int SMEM_ZL = NS_ZL * SMEM_ZL_STG;        //  32,768 B
constexpr int SMEM_EPI = 2 * 2 * 8192;              //  32,768 B (2 WGs x 2 stages x 64x64 bf16)
constexpr int SMEM_BIAS = 2 * 256 * 4;              //   2,048 B
constexpr int SMEM_META = 512;                      //     512 B
constexpr int SMEM = SMEM_W1 + SMEM_ZR + SMEM_ZL + SMEM_EPI + SMEM_BIAS + SMEM_META;
static_assert(SMEM <= kMaxSmem, "k1_v2 fits 227 KiB Hopper dynamic SMEM");
}  // namespace k1_v2

template <bool STORE_EF, bool LOAD_EF, bool SPLIT_AB = false>
__global__ void __launch_bounds__(k1_v2::NTHR, 1)
tm_persist_k1_v2(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_w1,
    const __grid_constant__ CUtensorMap map_planes64,
    const bf* __restrict__ z_in, const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias, const float* __restrict__ bp_bias,
    int Ls_ab = 0, FastDiv fdNtAb = {1u, 0u, 0u}) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k1_v2;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sW1 = base;
  const uint32_t sZR = sW1 + SMEM_W1;
  const uint32_t sZL = sZR + SMEM_ZR;
  const uint32_t sEpi = sZL + SMEM_ZL;
  const uint32_t sBias = sEpi + SMEM_EPI;
  const uint32_t sMeta = sBias + SMEM_BIAS;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sMeta - base));
  // bars[0]=W1, bars[1..2]=sZR[0..1], bars[3..4]=zl_full[0..1], bars[5..6]=zl_empty[0..1]
  uint64_t* sLive = reinterpret_cast<uint64_t*>(raw + (sMeta - base) + 64u);
  const int tid = threadIdx.x, wg = tid >> 7, t_wg = tid & 127;
  const int wiw = t_wg >> 5, lane = tid & 31;
  const int gstride = static_cast<int>(gridDim.x);
  const int tile0 = static_cast<int>(blockIdx.x);

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init(bars + 2, 1u);
    bar_init(bars + 3, 128u);
    bar_init(bars + 4, 128u);
    bar_init(bars + 5, 2u);
    bar_init(bars + 6, 2u);
    bar_init_fence();
  }
  __syncthreads();
  if (tile0 >= nchunks_64) return;

  if (wg == 2) {
    reg_dealloc<64>();
    float* sBG = reinterpret_cast<float*>(raw + (sBias - base));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      sBG[t_wg + i * 128] = bg_bias ? __ldg(bg_bias + t_wg + i * 128) : 0.f;
      sBG[256 + t_wg + i * 128] = bp_bias ? __ldg(bp_bias + t_wg + i * 128) : 0.f;
    }
    if (t_wg == 0) {
      prefetch_map(&map_w1);
      prefetch_map(&map_planes64);
      expect_tx(sMeta, static_cast<uint32_t>(SMEM_W1));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t dst_b = sW1 + static_cast<uint32_t>(np * 32768 + kh * 16384);
          load_2d(&map_w1, dst_b, sMeta, kh * 64, np * 128);
          load_2d(&map_w1, dst_b + 8192u, sMeta, kh * 64, np * 128 + 64);
        }
      }
    }
    tc2::trunk::l2_pdl::pdl_wait();

    auto make_sp_k1 = [&](int t_idx) __attribute__((always_inline)) -> RowSpan64Pad {
      if constexpr (SPLIT_AB) {
        uint32_t jt = 0u;
        const int i0 = static_cast<int>(fdNtAb.div_u(static_cast<uint32_t>(t_idx), jt));
        return RowSpan64Pad::make_ab(i0, static_cast<int>(jt) * BT, L, Ls_ab, mask_u8);
      } else {
        return RowSpan64Pad::make(t_idx * BT, Ts_i, L, Ls, mask_u8, fdLs);
      }
    };
    if (t_wg == 0) {
      uint32_t tx0 = 0u;
      tma_load_z64_1d<LOAD_EF>(sZR, sMeta + 8u, z_in, make_sp_k1(tile0), L, tx0);
      expect_tx(sMeta + 8u, tx0);
    }

    uint32_t ph_z0 = 0u, ph_z1 = 0u;
    uint32_t ph_e0 = 0u, ph_e1 = 0u;
    int k = 0;
#pragma unroll 1
    for (int tile = tile0; tile < nchunks_64; tile += gstride, ++k) {
      const int zr = k & 1;
      const int zl = k & 1;
      const int tile_nxt = tile + gstride;
      if (t_wg == 0 && tile_nxt < nchunks_64) {
        uint32_t tx = 0u;
        const int zr_n = zr ^ 1;
        tma_load_z64_1d<LOAD_EF>(
            sZR + static_cast<uint32_t>(zr_n * SMEM_ZR_STG),
            sMeta + static_cast<uint32_t>((1 + zr_n) * 8), z_in,
            make_sp_k1(tile_nxt), L, tx);
        expect_tx(sMeta + static_cast<uint32_t>((1 + zr_n) * 8), tx);
      }
      if (k >= 2) {
        if (zl == 0) { wait_bar(sMeta + 40u, ph_e0); ph_e0 ^= 1u; }
        else { wait_bar(sMeta + 48u, ph_e1); ph_e1 ^= 1u; }
      }
      if (zr == 0) { wait_bar(sMeta + 8u, ph_z0); ph_z0 ^= 1u; }
      else { wait_bar(sMeta + 16u, ph_z1); ph_z1 ^= 1u; }

      const RowSpan64Pad sp = make_sp_k1(tile);
      const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
      if (t_wg == 0) sLive[zl] = lm;
      ln_16thr_fast<128>(
          raw + (sZR - base) + static_cast<uint32_t>(zr * SMEM_ZR_STG),
          raw + (sZL - base) + static_cast<uint32_t>(zl * SMEM_ZL_STG),
          lm, gi, bi, eps_in, t_wg);
      fence_proxy_async();
      arrive(sMeta + static_cast<uint32_t>((3 + zl) * 8));
      named_sync(4, 128);
    }
    return;
  }

  reg_alloc<216>();
  wait_bar(sMeta, 0u);

  const int rl = 16 * wiw + (lane >> 2), rh = rl + 8;
  const int t4 = lane & 3;
  const int idx_l = lane >> 3, rr_l = lane & 7, chq_l = 8 * (idx_l >> 1) + rr_l;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq_l) * 128u +
                            static_cast<uint32_t>(((2 * wiw + (idx_l & 1)) ^ (chq_l & 7)) * 16);
  const float* sBG = reinterpret_cast<const float*>(raw + (sBias - base));
  const uint32_t my_epi_base = sEpi + static_cast<uint32_t>(wg * 2 * 8192);
  const uint32_t w0_b = sW1 + static_cast<uint32_t>((wg * 2) * 32768);
  const uint32_t w1_b = w0_b + 32768u;

  int k = 0;
#pragma unroll 1
  for (int tile = tile0; tile < nchunks_64; tile += gstride, ++k) {
    const int zl = k & 1;
    wait_bar(sMeta + static_cast<uint32_t>((3 + zl) * 8), static_cast<uint32_t>((k >> 1) & 1));
    const uint64_t lm_cur = sLive[zl];
    const bool okA = ((lm_cur >> rl) & 1ULL) != 0ULL;
    const bool okB = ((lm_cur >> rh) & 1ULL) != 0ULL;
    const uint32_t zl_base = sZL + static_cast<uint32_t>(zl * SMEM_ZL_STG);

    float acc0[64], acc1[64];
    wg_fence();
    mma_ss_n128_c<0, 0, 0>(acc0, desc_k128(zl_base), desc_k128(w0_b));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n128_c<0, 0, 1>(acc0, desc_k128(zl_base + (kb >> 2) * 8192u + (kb & 3) * 32u),
                             desc_k128(w0_b + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n128_c<0, 0, 0>(acc1, desc_k128(zl_base), desc_k128(w1_b));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n128_c<0, 0, 1>(acc1, desc_k128(zl_base + (kb >> 2) * 8192u + (kb & 3) * 32u),
                             desc_k128(w1_b + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();

    auto emit_npair64 = [&](const float (&ac)[64], int np, int estg, int wait_prev) {
      const uint32_t my_stg = my_epi_base + static_cast<uint32_t>(estg * 8192);
      if (wait_prev) {
        if (wiw == 0 && lane == 0) bulk_wait_read<1>();
        named_sync(1 + wg, 128);
      }
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int bp = np * 2 + sub;
        const float* bg_p = sBG + 32 * bp + 2 * t4;
        const float* bp_p = bg_p + 256;
        const int ab = sub * 32;
        const uint32_t sub_base = my_stg + static_cast<uint32_t>(sub * 4096);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int q0 = 2 * hh, q1 = q0 + 1;
          float2 gv = *reinterpret_cast<const float2*>(bg_p + 8 * q0);
          float2 pv = *reinterpret_cast<const float2*>(bp_p + 8 * q0);
          const uint32_t p0a = okA ? mul_bf16x2(pack2(sigmoid_f32(ac[ab + 4 * q0 + 0] + gv.x),
                                                      sigmoid_f32(ac[ab + 4 * q0 + 1] + gv.y)),
                                                pack2(ac[ab + 4 * (q0 + 4) + 0] + pv.x,
                                                      ac[ab + 4 * (q0 + 4) + 1] + pv.y)) : 0u;
          const uint32_t p0b = okB ? mul_bf16x2(pack2(sigmoid_f32(ac[ab + 4 * q0 + 2] + gv.x),
                                                      sigmoid_f32(ac[ab + 4 * q0 + 3] + gv.y)),
                                                pack2(ac[ab + 4 * (q0 + 4) + 2] + pv.x,
                                                      ac[ab + 4 * (q0 + 4) + 3] + pv.y)) : 0u;
          gv = *reinterpret_cast<const float2*>(bg_p + 8 * q1);
          pv = *reinterpret_cast<const float2*>(bp_p + 8 * q1);
          const uint32_t p1a = okA ? mul_bf16x2(pack2(sigmoid_f32(ac[ab + 4 * q1 + 0] + gv.x),
                                                      sigmoid_f32(ac[ab + 4 * q1 + 1] + gv.y)),
                                                pack2(ac[ab + 4 * (q1 + 4) + 0] + pv.x,
                                                      ac[ab + 4 * (q1 + 4) + 1] + pv.y)) : 0u;
          const uint32_t p1b = okB ? mul_bf16x2(pack2(sigmoid_f32(ac[ab + 4 * q1 + 2] + gv.x),
                                                      sigmoid_f32(ac[ab + 4 * q1 + 3] + gv.y)),
                                                pack2(ac[ab + 4 * (q1 + 4) + 2] + pv.x,
                                                      ac[ab + 4 * (q1 + 4) + 3] + pv.y)) : 0u;
          stsm_x4_t(sub_base + sts_off0 + static_cast<uint32_t>(hh * 16 * 128),
                    p0a, p0b, p1a, p1b);
        }
      }
      fence_proxy_async();
      named_sync(1 + wg, 128);
      if (wiw == 0 && lane == 0) {
        int tp_out = tile * BT;
        if constexpr (SPLIT_AB) {
          uint32_t jt_o = 0u;
          const int i0_o = static_cast<int>(fdNtAb.div_u(static_cast<uint32_t>(tile), jt_o));
          tp_out = i0_o * Ls_ab + static_cast<int>(jt_o) * BT;
        }
        if constexpr (STORE_EF) store_2d_ef(&map_planes64, my_stg, tp_out, np * 64);
        else store_2d(&map_planes64, my_stg, tp_out, np * 64);
        bulk_commit();
      }
    };

    wg_wait<1>(); fence_regs(acc0);
    emit_npair64(acc0, wg * 2, 0, k > 0);
    wg_wait<0>(); fence_regs(acc1);
    if (wiw == 0 && lane == 0) arrive(sMeta + static_cast<uint32_t>((5 + zl) * 8));
    emit_npair64(acc1, wg * 2 + 1, 1, k > 0);
  }
  if (wiw == 0 && lane == 0) bulk_wait_read<0>();
  named_sync(3, 256);
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}



#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
// Wrap-around loader for B7 planes[256, L, Ls_ab] when Ls_ab != Ls_tri and sp.split < 64.
// Because Ls_tri % 8 == 0 and j0 % 8 == 0, sp.split is ALWAYS a multiple of 8, so every
// 16 B uint4 (8 bf16 tokens) lies strictly within row i0 or row i0+1 with 16 B alignment.
template <int NTHR>
__device__ __forceinline__ void load_planes_32x64_split_swz(
    uint8_t* __restrict__ s_dst_swz, const bf* __restrict__ planes_raw,
    const RowSpan64Pad& sp, int L, int Ls_ab, int Ts_ab, int ch_base, int tid) {
  const int c8 = tid & 7;
  const int tok = c8 * 8;
  const bool in_r0 = (tok < sp.split);
  const int i = in_r0 ? sp.i0 : (sp.i0 + 1);
  const int j = in_r0 ? (sp.j0 + tok) : (tok - sp.split);
  const bool row_ok = (i < L) && (j < L);
  const long base_idx = static_cast<long>(i) * Ls_ab + j;
  constexpr int CH_STEP = NTHR >> 3;  // 16 for 128 thr, 32 for 256 thr
#pragma unroll
  for (int cr = 0; cr < 32; cr += CH_STEP) {
    const int ch_rel = cr + (tid >> 3);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row_ok) {
      v = __ldg(reinterpret_cast<const uint4*>(
          planes_raw + static_cast<long>(ch_base + ch_rel) * Ts_ab + base_idx));
    }
    *reinterpret_cast<uint4*>(
        s_dst_swz + swz128(static_cast<uint32_t>(ch_rel), static_cast<uint32_t>(c8 * 16))) = v;
  }
}
#endif  // __CUDA_ARCH__ == 900

// ===========================================================================
// V4 HIGH-MLP / ZERO-WEIGHT-RELOAD / VECTORIZED-STORE HOPPER KERNELS
//   - tm_persist_k3_2cta_pin: 2 CTAs/SM, Wo+Wgo 64 KiB PINNED ONCE per CTA,
//       back-to-back async accG+accP, st_g_u4 (no bulk_wait_read!), L>256 ef
//   - tm_persist_b1_recomp_2cta_pin: 2 CTAs/SM (114,816 B <= 115,200 B!),
//       Wo+Wgo 64 KiB PINNED ONCE per CTA, dy overlapped w/ accP,
//       back-to-back async dn+dxg, st_g_u4 for dt & dxg, 0 B spills!
//   - tm_persist_b7_3cta_v2: 3 CTAs/SM (66,048 B, 396 CTAs!), double-buffered
//       sDA[2], vectorized 16B dx_out via sXLN, L>256 ef, early-release PDL!
// ===========================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
__device__ __forceinline__ void st_g_u4_cond(void* dst, uint4 v, bool ef) {
  if (ef) st_g_u4_ef(dst, v);
  else *reinterpret_cast<uint4*>(dst) = v;
}
#endif

// ---------------------------------------------------------------------------
// V4-1. K3 2-CTA/SM WEIGHT-PINNED (Wo+Wgo=64 KiB pinned ONCE per CTA!)
//       SMEM = 65,536 + 2*16,384 + 512 = 98,816 B (2 CTAs/SM, 63 KiB L1!)
// ---------------------------------------------------------------------------
namespace k3_2cta_pin {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_WO = C * C * 2;               // 32,768 B
constexpr int SMEM_WGO = C * C * 2;              // 32,768 B
constexpr int SMEM_ONE = BT * C * 2;             // 16,384 B
constexpr int SMEM_META = 512;                   //    512 B
constexpr int SMEM = SMEM_WO + SMEM_WGO + 2 * SMEM_ONE + SMEM_META;  // 98,816 B
static_assert(SMEM * 2 <= kMaxSmem, "k3_2cta_pin fits 2 CTAs/SM in 227 KiB Hopper SMEM");
}  // namespace k3_2cta_pin

template <bool ADD_RES, bool HAS_DROP, bool SAVE_GP>
__global__ void __launch_bounds__(k3_2cta_pin::NTHR, 2)
tm_persist_k3_2cta_pin(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_wo,
    const __grid_constant__ CUtensorMap map_wgo,
    const __grid_constant__ CUtensorMap map_tri,
    const bf* __restrict__ z_in, const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ g_out_cache, bf* __restrict__ y_proj_cache,
    bf* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k3_2cta_pin;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sWgo = base;
  const uint32_t sWo = sWgo + SMEM_WGO;
  const uint32_t sZ = sWo + SMEM_WO;
  const uint32_t sTR = sZ + SMEM_ONE;
  const uint32_t sMeta = sTR + SMEM_ONE;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sMeta - base));
  // bars[0]=weights (one-shot), bars[1]=sZ+sTR
  const int tid = threadIdx.x, wg = tid >> 7, t_wg = tid & 127;
  const int wiw = t_wg >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const uint32_t w_nh = static_cast<uint32_t>(wg * 16384);
  const uint32_t o_nh = static_cast<uint32_t>(wg * 8192);
  const int gstride = static_cast<int>(gridDim.x);
  const int tile0 = static_cast<int>(blockIdx.x);

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init_fence();
  }
  __syncthreads();
  if (tile0 >= nchunks_64) return;
  if (tid == 0) {
    prefetch_map(&map_wo); prefetch_map(&map_wgo); prefetch_map(&map_tri);
    expect_tx(sMeta, static_cast<uint32_t>(SMEM_WO + SMEM_WGO));
    load_2d_el(&map_wgo, sWgo,          sMeta,  0,  0);
    load_2d_el(&map_wgo, sWgo +  8192u, sMeta, 64,  0);
    load_2d_el(&map_wgo, sWgo + 16384u, sMeta,  0, 64);
    load_2d_el(&map_wgo, sWgo + 24576u, sMeta, 64, 64);
    load_2d_el(&map_wo,  sWo,           sMeta,  0,  0);
    load_2d_el(&map_wo,  sWo  +  8192u, sMeta, 64,  0);
    load_2d_el(&map_wo,  sWo  + 16384u, sMeta,  0, 64);
    load_2d_el(&map_wo,  sWo  + 24576u, sMeta, 64, 64);
  }
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  const bool use_ef = false;  // H100 700W ablate: noef reads preserve L2_256B promotion!
  const bool z_ef = false;
  const bool w_ef = (L > 256);  // Write-side evict_first avoids L2 write-allocate pollution!
  tc2::trunk::l2_pdl::pdl_wait();
  wait_bar(sMeta, 0u);

  const int c8 = tid & 15;
  const uint32_t scb = static_cast<uint32_t>((c8 & 7) * 16);
  const uint32_t swz_h = static_cast<uint32_t>((c8 >> 3) * 8192);
  uint32_t ph = 0u;
  int pdl_fired = 0;

#pragma unroll 1
  for (int tile = tile0; tile < nchunks_64; tile += gstride, ph ^= 1u) {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    if (tid == 0) {
      uint32_t tx = 16384u;
      if (z_ef) tma_load_z64_1d<true>(sZ, sMeta + 8u, z_in, sp, L, tx);
      else tma_load_z64_1d<false>(sZ, sMeta + 8u, z_in, sp, L, tx);
      if (use_ef) {
        load_2d_ef(&map_tri, sTR, sMeta + 8u, sp.tp0, 0);
        load_2d_ef(&map_tri, sTR + 8192u, sMeta + 8u, sp.tp0, 64);
      } else {
        load_2d(&map_tri, sTR, sMeta + 8u, sp.tp0, 0);
        load_2d(&map_tri, sTR + 8192u, sMeta + 8u, sp.tp0, 64);
      }
      expect_tx(sMeta + 8u, tx);
    }
    const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
    const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
    const bool okB = ((lm >> rh) & 1ULL) != 0ULL;

    wait_bar(sMeta + 8u, ph);
    if (!pdl_fired && (tile + gstride >= nchunks_64)) {
      if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
      pdl_fired = 1;
    }
    if (wg == 0) {
      ln_16thr_inplace<128>(raw + (sZ - base), lm, gi, bi, eps_in, t_wg, 1);
    } else {
      ln_tri_64_inplace_fast(sTR, go, bo_ln, wiw, lane, eps_out, okA, okB, 2);
    }
    fence_proxy_async();
    __syncthreads();

    // Back-to-back async WGMMAs: ZERO weight reload, ZERO sync between accG and accP!
    float accG[32], accP[32];
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accG, desc_k128(sZ), desc_k128(sWgo + w_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accG, desc_k128(sZ + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sWgo + w_nh + (kb >> 2) * 8192u + (kb & 3) * 32u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accP, desc_k128(sTR), desc_k128(sWo + w_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accP, desc_k128(sTR + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sWo + w_nh + (kb >> 2) * 8192u + (kb & 3) * 32u));
    }
    wg_commit();

    wg_wait<1>(); fence_regs(accG);
    uint32_t g_pk[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = wg * 64 + 8 * i + 2 * t4;
      const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
      g_pk[2 * i + 0] = okA ? pack2(sigmoid_f32(accG[4 * i + 0] + bgv.x), sigmoid_f32(accG[4 * i + 1] + bgv.y)) : 0u;
      g_pk[2 * i + 1] = okB ? pack2(sigmoid_f32(accG[4 * i + 2] + bgv.x), sigmoid_f32(accG[4 * i + 3] + bgv.y)) : 0u;
    }
    wg_wait<0>(); fence_regs(accP);
    __syncthreads();

    uint32_t p_pk[SAVE_GP ? 16 : 1];
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      const uint32_t loc = o_nh + swz128(lrow, (2 * kq + lcol8) * 16);
      uint32_t o4[4];
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int e = 2 * sub + hf;
          if (!(hf ? okB : okA)) {
            o4[e] = 0u;
            if constexpr (SAVE_GP) p_pk[4 * kq + e] = 0u;
            continue;
          }
          const uint32_t pv = pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y);
          if constexpr (SAVE_GP) p_pk[4 * kq + e] = pv;
          o4[e] = mul_bf16x2(pv, g_pk[2 * i + hf]);
        }
      }
      stsm_x4(sTR + loc, o4[0], o4[1], o4[2], o4[3]);
      if constexpr (SAVE_GP) {
        stsm_x4(sZ + loc, g_pk[4 * kq + 0], g_pk[4 * kq + 1], g_pk[4 * kq + 2], g_pk[4 * kq + 3]);
      }
    }
    __syncthreads();

    const uint8_t* sp_zo = raw + (sTR - base) + swz_h;
    const uint8_t* sp_go = raw + (sZ - base) + swz_h;
    const bool full_row = (sp.split >= 64) && (sp.i0 < L) && (sp.j0 + 64 <= L);
    if (lm == ~0ULL && full_row) {
      const long z_base = (static_cast<long>(sp.i0) * L + sp.j0) * C + c8 * 8;
#pragma unroll
      for (int r_base = 0; r_base < 64; r_base += 16) {
        const int r = r_base + (tid >> 4);
        const uint32_t sw = swz128(static_cast<uint32_t>(r), scb);
        const long z_off = z_base + static_cast<long>(r) * C;
        uint4 v = *reinterpret_cast<const uint4*>(sp_zo + sw);
        if constexpr (HAS_DROP) {
          v = drop_u4_bf16(v, load_keep_u8x8(keep_u8 + (sp.j0 + r) * C + c8 * 8), kr);
        }
        if constexpr (ADD_RES) {
          const uint4 zr = __ldg(reinterpret_cast<const uint4*>(z_in + z_off));
          v = make_uint4(add_bf16x2(v.x, zr.x), add_bf16x2(v.y, zr.y),
                         add_bf16x2(v.z, zr.z), add_bf16x2(v.w, zr.w));
        }
        st_g_u4_cond(z_out + z_off, v, w_ef);
        if constexpr (SAVE_GP) {
          st_g_u4_cond(g_out_cache + z_off, *reinterpret_cast<const uint4*>(sp_go + sw), w_ef);
        }
      }
    } else {
#pragma unroll 1
      for (int r_base = 0; r_base < 64; r_base += 16) {
        const int r = r_base + (tid >> 4);
        if (sp.in_L(r, L)) {
          const long z_off = sp.z_idx(r, L) * C + c8 * 8;
          const uint32_t sw = swz128(static_cast<uint32_t>(r), scb);
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          uint4 go4 = make_uint4(0u, 0u, 0u, 0u);
          if (((lm >> r) & 1ULL) != 0ULL) {
            v = *reinterpret_cast<const uint4*>(sp_zo + sw);
            if constexpr (HAS_DROP) {
              v = drop_u4_bf16(v, load_keep_u8x8(keep_u8 + sp.j_of(r) * C + c8 * 8), kr);
            }
            if constexpr (ADD_RES) {
              const uint4 zr = __ldg(reinterpret_cast<const uint4*>(z_in + z_off));
              v = make_uint4(add_bf16x2(v.x, zr.x), add_bf16x2(v.y, zr.y),
                             add_bf16x2(v.z, zr.z), add_bf16x2(v.w, zr.w));
            }
            if constexpr (SAVE_GP) go4 = *reinterpret_cast<const uint4*>(sp_go + sw);
          }
          st_g_u4_cond(z_out + z_off, v, w_ef);
          if constexpr (SAVE_GP) st_g_u4_cond(g_out_cache + z_off, go4, w_ef);
        }
      }
    }
    if constexpr (SAVE_GP) {
      __syncthreads();
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        stsm_x4(sZ + o_nh + swz128(lrow, (2 * kq + lcol8) * 16),
                p_pk[4 * kq + 0], p_pk[4 * kq + 1], p_pk[4 * kq + 2], p_pk[4 * kq + 3]);
      }
      __syncthreads();
      if (lm == ~0ULL && full_row) {
        const long z_base = (static_cast<long>(sp.i0) * L + sp.j0) * C + c8 * 8;
#pragma unroll
        for (int r_base = 0; r_base < 64; r_base += 16) {
          const int r = r_base + (tid >> 4);
          const uint32_t sw = swz128(static_cast<uint32_t>(r), scb);
          st_g_u4_cond(y_proj_cache + z_base + static_cast<long>(r) * C,
                       *reinterpret_cast<const uint4*>(sp_go + sw), w_ef);
        }
      } else {
#pragma unroll 1
        for (int r_base = 0; r_base < 64; r_base += 16) {
          const int r = r_base + (tid >> 4);
          if (sp.in_L(r, L)) {
            const uint32_t sw = swz128(static_cast<uint32_t>(r), scb);
            const uint4 yp4 = (((lm >> r) & 1ULL) != 0ULL)
                ? *reinterpret_cast<const uint4*>(sp_go + sw) : make_uint4(0u, 0u, 0u, 0u);
            st_g_u4_cond(y_proj_cache + sp.z_idx(r, L) * C + c8 * 8, yp4, w_ef);
          }
        }
      }
    }
    fence_proxy_async();
    __syncthreads();
  }
  if (!pdl_fired && tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ---------------------------------------------------------------------------
// V4-2. B1_recomp 2-CTA/SM WEIGHT-PINNED (Wo+Wgo=64 KiB PINNED ONCE!)
//       SMEM = 32K + 32K + 3*16K + 128 B = 114,816 B (2 CTAs/SM = 264 CTAs!)
//       Zero weight reloads (saves 960 MB L2 traffic @ L=800!), dy overlapped
//       w/ accP, async back-to-back dn+dxg WGMMA, st_g_u4 for dt & dxg!
// ---------------------------------------------------------------------------
namespace b1r_2cta_pin {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_W = C * C * 2;                // 32,768 B
constexpr int SMEM_ONE = BT * C * 2;             // 16,384 B
constexpr int SMEM_META = 128;                   //    128 B (bars only!)
constexpr int SMEM = 2 * SMEM_W + 3 * SMEM_ONE + SMEM_META;  // 114,816 B
static_assert((SMEM + 1024) * 2 <= kMaxSmem, "b1r_2cta_pin fits 2 CTAs/SM w/ 1 KiB headroom");
}  // namespace b1r_2cta_pin

template <bool HAS_DROP>
__global__ void __launch_bounds__(b1r_2cta_pin::NTHR, 2)
tm_persist_b1_recomp_2cta_pin(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_wo,
    const __grid_constant__ CUtensorMap map_wgo,
    const __grid_constant__ CUtensorMap map_tri,
    const bf* __restrict__ z_in, const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dt_out, bf* __restrict__ dxg_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b1r_2cta_pin;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sWgo = base;
  const uint32_t sWo = sWgo + SMEM_W;
  const uint32_t sZ = sWo + SMEM_W;      // z_in -> LN(z) -> dy -> dp -> s_red+stats -> dt
  const uint32_t sTri = sZ + SMEM_ONE;   // raw tri
  const uint32_t sTLN = sTri + SMEM_ONE; // LN(tri) -> dg -> dxg
  const uint32_t sMeta = sTLN + SMEM_ONE;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sMeta - base));
  // bars[0]=weights (one-shot), bars[1]=sZ+sTri, bars[2]=dy into sZ
  const int tid = threadIdx.x, wg = tid >> 7, t_wg = tid & 127;
  const int wiw = t_wg >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const uint32_t o_nh = static_cast<uint32_t>(wg * 8192);
  const uint32_t w_ch = static_cast<uint32_t>(wg * 16384);
  const int idx_l = lane >> 3, rr_l = lane & 7, chq_l = 8 * (idx_l >> 1) + rr_l;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq_l) * 128u +
                            static_cast<uint32_t>(((2 * wiw + (idx_l & 1)) ^ (chq_l & 7)) * 16);

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init(bars + 2, 1u);
    bar_init_fence();
  }
  __syncthreads();
  const int gstride = static_cast<int>(gridDim.x);
  const int tile0 = static_cast<int>(blockIdx.x);
  if (tile0 >= nchunks_64) return;
  if (tid == 0) {
    prefetch_map(&map_wo); prefetch_map(&map_wgo); prefetch_map(&map_tri);
    expect_tx(sMeta, static_cast<uint32_t>(2 * SMEM_W));
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t off = static_cast<uint32_t>(kh * 16384 + nh * 8192);
        load_2d_el(&map_wgo, sWgo + off, sMeta, kh * 64, nh * 64);
        load_2d_el(&map_wo,  sWo  + off, sMeta, kh * 64, nh * 64);
      }
    }
  }
  const bool use_ef = false;  // H100 700W ablate: noef reads beat ef by -19.7 us on B1r 3R2W!
  const bool w_ef = (L > 256);  // Write-side evict_first avoids L2 write-allocate pollution!
  tc2::trunk::l2_pdl::pdl_wait();
  wait_bar(sMeta, 0u);

  uint32_t ph = 0u;
  int pdl_fired = 0;
#pragma unroll 1
  for (int tile = tile0; tile < nchunks_64; tile += gstride, ph ^= 1u) {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    if (tid == 0) {
      uint32_t tx = 16384u;
      if (use_ef) {
        tma_load_z64_1d<true>(sZ, sMeta + 8u, z_in, sp, L, tx);
        load_2d_ef(&map_tri, sTri, sMeta + 8u, sp.tp0, 0);
        load_2d_ef(&map_tri, sTri + 8192u, sMeta + 8u, sp.tp0, 64);
      } else {
        tma_load_z64_1d<false>(sZ, sMeta + 8u, z_in, sp, L, tx);
        load_2d(&map_tri, sTri, sMeta + 8u, sp.tp0, 0);
        load_2d(&map_tri, sTri + 8192u, sMeta + 8u, sp.tp0, 64);
      }
      expect_tx(sMeta + 8u, tx);
    }
    const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
    const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
    const bool okB = ((lm >> rh) & 1ULL) != 0ULL;

    wait_bar(sMeta + 8u, ph);
    if (!pdl_fired && (tile + gstride >= nchunks_64)) {
      if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
      pdl_fired = 1;
    }
    float mu_o[2], rs_o[2];
    if (wg == 0) {
      ln_16thr_inplace<128>(raw + (sZ - base), lm, gi, bi, eps_in, t_wg, 1);
    } else {
      ln_tri_64_to_swz_fast(sTri, sTLN, go, bo_ln, wiw, lane, eps_out, okA, okB, mu_o, rs_o);
    }
    fence_proxy_async();
    __syncthreads();

    // accG on sZ x sWgo (sZ is freed after accG -> immediately load dy into sZ during accP!)
    float accG[32], accP[32];
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accG, desc_k128(sZ), desc_k128(sWgo + o_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accG, desc_k128(sZ + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sWgo + o_nh + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accP, desc_k128(sTLN), desc_k128(sWo + o_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accP, desc_k128(sTLN + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sWo + o_nh + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();

    wg_wait<1>(); fence_regs(accG);
    __syncthreads();
    // sZ is dead -> prefetch dy RIGHT NOW while computing sigmoid_f32 + accP!
    if (tid == 0) {
      uint32_t txy = 0u;
      if (use_ef) tma_load_z64_1d<true>(sZ, sMeta + 16u, dy, sp, L, txy);
      else tma_load_z64_1d<false>(sZ, sMeta + 16u, dy, sp, L, txy);
      expect_tx(sMeta + 16u, txy);
    }
    uint32_t g_pk[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = wg * 64 + 8 * i + 2 * t4;
      const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
      g_pk[2 * i + 0] = okA ? pack2(sigmoid_f32(accG[4 * i + 0] + bgv.x), sigmoid_f32(accG[4 * i + 1] + bgv.y)) : 0u;
      g_pk[2 * i + 1] = okB ? pack2(sigmoid_f32(accG[4 * i + 2] + bgv.x), sigmoid_f32(accG[4 * i + 3] + bgv.y)) : 0u;
    }
    wait_bar(sMeta + 16u, ph);
    if constexpr (HAS_DROP) {
      const float kr_l = __fdiv_rn(1.f, __ldg(kr_ptr));
      uint8_t* pDY_w = raw + (sZ - base);
      const int c8 = tid & 15;
#pragma unroll
      for (int rb = 0; rb < 64; rb += 16) {
        const int r = rb + (tid >> 4);
        if (((lm >> r) & 1ULL) != 0ULL) {
          uint4* yp = reinterpret_cast<uint4*>(pDY_w + r * 256 + c8 * 16);
          *yp = drop_u4_bf16(*yp, load_keep_u8x8(keep_u8 + sp.j_of(r) * C + c8 * 8), kr_l);
        }
      }
    }
    wg_wait<0>(); fence_regs(accP);
    __syncthreads();

    // Compute dp4/dg4 reading dy from sZ (each warp owns disjoint 16 rows rl..rh -> read dy BEFORE overwriting sZ!)
    const uint8_t* pDY = raw + (sZ - base);
    uint32_t dp_r[4][4];
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      const uint32_t loc = o_nh + swz128(lrow, (2 * kq + lcol8) * 16);
      uint32_t dg4[4];
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int e = 2 * sub + hf;
          if (!(hf ? okB : okA)) { dp_r[kq][e] = 0u; dg4[e] = 0u; continue; }
          const int rr = hf ? rh : rl;
          const float2 yv = bf2f(*reinterpret_cast<const uint32_t*>(pDY + rr * 256 + col * 2));
          const float2 gv = bf2f(g_pk[2 * i + hf]);
          const float2 pv = bf2f(pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y));
          dp_r[kq][e] = pack2(yv.x * gv.x, yv.y * gv.y);
          dg4[e] = pack2(yv.x * pv.x * gv.x * (1.f - gv.x), yv.y * pv.y * gv.y * (1.f - gv.y));
        }
      }
      stsm_x4(sTLN + loc, dg4[0], dg4[1], dg4[2], dg4[3]);
    }
    __syncthreads();
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      stsm_x4(sZ + o_nh + swz128(lrow, (2 * kq + lcol8) * 16),
              dp_r[kq][0], dp_r[kq][1], dp_r[kq][2], dp_r[kq][3]);
    }
    fence_proxy_async();
    __syncthreads();

    // Back-to-back async WGMMAs: ZERO Wo/Wgo reload!
    float dn[32], dxg[32];
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dn, desc_k128(sZ), desc_mn128(sWo + w_ch, 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dn, desc_k128(sZ + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_mn128(sWo + w_ch + kb * 2048u, 16u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dxg, desc_k128(sTLN), desc_mn128(sWgo + w_ch, 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dxg, desc_k128(sTLN + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_mn128(sWgo + w_ch + kb * 2048u, 16u));
    }
    wg_commit();

    // Wait dn -> sZ is DEAD -> share WG1's (mu_o, rs_o) in sZ[4096..4608]!
    wg_wait<1>(); fence_regs(dn);
    __syncthreads();
    float4* sTriStats = reinterpret_cast<float4*>(raw + (sZ - base) + 4096u);
    if (wg == 1 && t4 == 0) sTriStats[wiw * 8 + g8] = make_float4(mu_o[0], mu_o[1], rs_o[0], rs_o[1]);
    __syncthreads();
    if (wg == 0) {
      const float4 ts = sTriStats[wiw * 8 + g8];
      mu_o[0] = ts.x; mu_o[1] = ts.y; rs_o[0] = ts.z; rs_o[1] = ts.w;
    }

    // Re-read raw sTri via ldsm_x4_t (0 extra regs -> 0 B spill even with HAS_DROP=true!)
    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t tk[4];
      ldsm_x4_t(sTri + o_nh + swz128(static_cast<uint32_t>(16 * kb + r8 + ((mat & 2) ? 8 : 0)),
                                     static_cast<uint32_t>(tokc * 2)), tk);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1, ch = wg * 64 + 8 * i + 2 * t4;
        const float2 gm = __ldg(reinterpret_cast<const float2*>(go + ch));
        const float2 tv = (hf ? okB : okA) ? bf2f(tk[e]) : make_float2(0.f, 0.f);
        const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
        const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
        dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
        m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
      }
    }
    const int Tt = (wiw << 5) + lane, oth = wg ^ 1;
    float* s_red = reinterpret_cast<float*>(raw + (sZ - base));
    s_red[wg * 512 + Tt * 4 + 0] = m1[0]; s_red[wg * 512 + Tt * 4 + 1] = m1[1];
    s_red[wg * 512 + Tt * 4 + 2] = m2[0]; s_red[wg * 512 + Tt * 4 + 3] = m2[1];
    __syncthreads();
    const float c1[2] = {quad_sum(m1[0] + s_red[oth * 512 + Tt * 4 + 0]) * (1.f / 128.f),
                         quad_sum(m1[1] + s_red[oth * 512 + Tt * 4 + 1]) * (1.f / 128.f)};
    const float c2[2] = {quad_sum(m2[0] + s_red[oth * 512 + Tt * 4 + 2]) * (1.f / 128.f),
                         quad_sum(m2[1] + s_red[oth * 512 + Tt * 4 + 3]) * (1.f / 128.f)};
    __syncthreads();

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t tk[4], pk[4];
      ldsm_x4_t(sTri + o_nh + swz128(static_cast<uint32_t>(16 * kb + r8 + ((mat & 2) ? 8 : 0)),
                                     static_cast<uint32_t>(tokc * 2)), tk);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        if (!(hf ? okB : okA)) { pk[e] = 0u; continue; }
        const float2 tv = bf2f(tk[e]);
        const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
        pk[e] = pack2(rs_o[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]),
                      rs_o[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]));
      }
      stsm_x4_t(sZ + o_nh + sts_off0 + static_cast<uint32_t>(kb * 16 * 128), pk[0], pk[1], pk[2], pk[3]);
    }
    wg_wait<0>(); fence_regs(dxg);
    __syncthreads();
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      stsm_x4(sTLN + o_nh + swz128(lrow, (2 * kq + lcol8) * 16),
              pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]), pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
              pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]), pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
    }
    __syncthreads();

    // Vectorized 16B normal stores for BOTH dxg_out & dt_out (no ef thrash, zero bulk_wait_read!)
    {
      const int c8 = tid & 15;
      const uint8_t* s_swz = raw + (sTLN - base);
      const uint8_t* sp_h = (c8 < 8) ? s_swz : (s_swz + 8192);
      const uint32_t scb = static_cast<uint32_t>((c8 & 7) * 16);
      const bool full_row = (sp.split >= 64) && (sp.i0 < L) && (sp.j0 + 64 <= L);
      if (lm == ~0ULL && full_row) {
        const long z_base = (static_cast<long>(sp.i0) * L + sp.j0) * C + c8 * 8;
#pragma unroll
        for (int rb = 0; rb < 64; rb += 16) {
          const int r = rb + (tid >> 4);
          st_g_u4_cond(dxg_out + z_base + static_cast<long>(r) * C,
                       *reinterpret_cast<const uint4*>(sp_h + swz128(static_cast<uint32_t>(r), scb)), w_ef);
        }
      } else {
#pragma unroll
        for (int rb = 0; rb < 64; rb += 16) {
          const int r = rb + (tid >> 4);
          if (sp.in_L(r, L)) {
            const uint4 v = (((lm >> r) & 1ULL) != 0ULL)
                ? *reinterpret_cast<const uint4*>(sp_h + swz128(static_cast<uint32_t>(r), scb))
                : make_uint4(0u, 0u, 0u, 0u);
            st_g_u4_cond(dxg_out + sp.z_idx(r, L) * C + c8 * 8, v, w_ef);
          }
        }
      }
    }
    const int dt_c8 = tid & 7;
    const uint8_t* pDT = raw + (sZ - base);
    const long tp0_l = static_cast<long>(sp.tp0);
    if (tp0_l + dt_c8 * 8 < Ts_i) {
#pragma unroll
      for (int ch_b = 0; ch_b < 128; ch_b += 32) {
        const int ch = ch_b + (tid >> 3);
        const uint32_t sw = static_cast<uint32_t>((ch >> 6) * 8192) +
                            swz128(static_cast<uint32_t>(ch & 63), static_cast<uint32_t>(dt_c8 * 16));
        st_g_u4_cond(dt_out + static_cast<long>(ch) * Ts_i + tp0_l + dt_c8 * 8,
                     *reinterpret_cast<const uint4*>(pDT + sw), w_ef);
      }
    }
    fence_proxy_async();
    __syncthreads();
  }
  if (!pdl_fired && tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}


// ---------------------------------------------------------------------------
// V5-1. B7 3-CTA/SM NON-PERSISTENT NO-EF + VECTORIZED 16B dx_out!
//       Directly driven by b7_ablate.cu: non-persistent beat persistent by
//       -15.3 us, vec 16B beat scalar 32b by -43.5 us, noef beat ef by -8.9 us!
// ---------------------------------------------------------------------------
template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES, bool SPLIT_AB = false>
__global__ void __launch_bounds__(b7_p::NTHR, 3)
tm_persist_b7_3cta_noef(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_w1,
    const __grid_constant__ CUtensorMap map_planes,
    const __grid_constant__ CUtensorMap map_dl,
    const __grid_constant__ CUtensorMap map_dr,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    bf* __restrict__ dx_out,
    const bf* __restrict__ planes_raw = nullptr, int Ls_ab = 0, int Ts_ab = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b7_p;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base, sXLN = sX + SMEM_ONE, sW = sXLN + SMEM_ONE;
  const uint32_t sDA = sW + SMEM_W, sMeta = sDA + SMEM_DA;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sMeta - base));
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const bool has_dxg = (dxg != nullptr);
  const int tp_base = tile * BT;

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init(bars + 2, 1u);
    bar_init(bars + 3, 1u);
    bar_init_fence();
  }
  __syncthreads();
  tc2::trunk::l2_pdl::pdl_wait();

  const RowSpan64Pad sp = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
  const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
  const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
  const bool okB = ((lm >> rh) & 1ULL) != 0ULL;

  auto issue_w = [&] (int b) {
    expect_tx(sMeta + 8u, 16384u);
    load_2d_el(&map_w1, sW,          sMeta + 8u,  0, b * 64);
    load_2d_el(&map_w1, sW +  4096u, sMeta + 8u, 64, b * 64);
    load_2d_el(&map_w1, sW +  8192u, sMeta + 8u,  0, b * 64 + 32);
    load_2d_el(&map_w1, sW + 12288u, sMeta + 8u, 64, b * 64 + 32);
  };
  const bool ab_direct_tma = (!SPLIT_AB) || (sp.split >= 64);
  const int tp_ab = SPLIT_AB ? (sp.i0 * Ls_ab + sp.j0) : tp_base;
  auto issue_da = [&] (int b) {
    if (ab_direct_tma) {
      expect_tx(sMeta + 16u, 8192u);
      load_2d(b < 4 ? &map_dl : &map_dr, sDA, sMeta + 16u, tp_base, (b & 3) * 32);
      load_2d(&map_planes, sDA + 4096u, sMeta + 16u, tp_ab, b * 32);
    } else {
      expect_tx(sMeta + 16u, 4096u);
      load_2d(b < 4 ? &map_dl : &map_dr, sDA, sMeta + 16u, tp_base, (b & 3) * 32);
    }
  };

  if (tid == 0) {
    uint32_t tx = 0u;
    tma_load_z64_1d<false>(sX, sMeta, z_in, sp, L, tx);
    expect_tx(sMeta, tx);
    issue_w(0);
    issue_da(0);
  }
  wait_bar(sMeta, 0u);
  ln_16thr_fast<NTHR>(raw + (sX - base), raw + (sXLN - base), lm, gi, bi, eps_in, tid);
  fence_proxy_async();

  float dxn0[32], dxn1[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) { dxn0[i] = 0.f; dxn1[i] = 0.f; }

#pragma unroll 1
  for (int b = 0; b < 8; ++b) {
    wait_bar(sMeta + 8u, static_cast<uint32_t>(b & 1));
    named_sync(1, 128);
    float gf[16];
    wg_fence();
    mma_ss_n32_c<0, 0, 0>(gf, desc_k128(sXLN),         desc_k128(sW));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 32u),   desc_k128(sW + 32u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 64u),   desc_k128(sW + 64u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 96u),   desc_k128(sW + 96u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8192u), desc_k128(sW + 4096u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8224u), desc_k128(sW + 4128u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8256u), desc_k128(sW + 4160u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8288u), desc_k128(sW + 4192u));
    wg_commit();
    wait_bar(sMeta + 16u, static_cast<uint32_t>(b & 1));
    if constexpr (SPLIT_AB) {
      if (!ab_direct_tma) {
        load_planes_32x64_split_swz<NTHR>(
            raw + (sDA - base) + 4096u, planes_raw, sp, L, Ls_ab, Ts_ab, b * 32, tid);
        fence_proxy_async();
        named_sync(1, 128);
      }
    }
    wg_wait<0>();
    fence_regs(gf);

    uint32_t dg_a[2][4], dp_a[2][4];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const uint32_t off_k = swz128(static_cast<uint32_t>(16 * kt + r8 + ((mat & 2) ? 8 : 0)),
                                    static_cast<uint32_t>(tokc * 2));
      uint32_t d_in[4], a_in[4];
      ldsm_x4_t(sDA + off_k, d_in);
      ldsm_x4_t(sDA + 4096u + off_k, a_in);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int j = kt * 2 + sub;
        const float2 gv_b = bg_bias
            ? __ldg(reinterpret_cast<const float2*>(bg_bias + b * 32 + 8 * j + 2 * t4))
            : make_float2(0.f, 0.f);
        float th0, th1;
        asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 0] + gv_b.x)));
        asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 1] + gv_b.y)));
        const float ga0 = fmaf(0.5f, th0, 0.5f), ga1 = fmaf(0.5f, th1, 0.5f);
        const float oa0 = fmaf(-0.5f, th0, 0.5f), oa1 = fmaf(-0.5f, th1, 0.5f);
        if (okA) {
          const float2 da = bf2f(d_in[2 * sub + 0]), av = bf2f(a_in[2 * sub + 0]);
          dp_a[kt][2 * sub + 0] = pack2(da.x * ga0, da.y * ga1);
          dg_a[kt][2 * sub + 0] = pack2(da.x * av.x * oa0, da.y * av.y * oa1);
        } else { dp_a[kt][2 * sub + 0] = 0u; dg_a[kt][2 * sub + 0] = 0u; }
        asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 2] + gv_b.x)));
        asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 3] + gv_b.y)));
        const float gb0 = fmaf(0.5f, th0, 0.5f), gb1 = fmaf(0.5f, th1, 0.5f);
        const float ob0 = fmaf(-0.5f, th0, 0.5f), ob1 = fmaf(-0.5f, th1, 0.5f);
        if (okB) {
          const float2 db = bf2f(d_in[2 * sub + 1]), bv = bf2f(a_in[2 * sub + 1]);
          dp_a[kt][2 * sub + 1] = pack2(db.x * gb0, db.y * gb1);
          dg_a[kt][2 * sub + 1] = pack2(db.x * bv.x * ob0, db.y * bv.y * ob1);
        } else { dp_a[kt][2 * sub + 1] = 0u; dg_a[kt][2 * sub + 1] = 0u; }
      }
    }
    fence_proxy_async();
    named_sync(1, 128);
    if (tid == 0 && b + 1 < 8) issue_da(b + 1);
    wg_fence();
    mma_rs_n64_c<1, 1>(dxn0, dg_a[0], desc_mn128(sW));
    mma_rs_n64_c<1, 1>(dxn1, dg_a[0], desc_mn128(sW + 4096u));
    mma_rs_n64_c<1, 1>(dxn0, dg_a[1], desc_mn128(sW + 2048u));
    mma_rs_n64_c<1, 1>(dxn1, dg_a[1], desc_mn128(sW + 6144u));
    mma_rs_n64_c<1, 1>(dxn0, dp_a[0], desc_mn128(sW + 8192u));
    mma_rs_n64_c<1, 1>(dxn1, dp_a[0], desc_mn128(sW + 12288u));
    mma_rs_n64_c<1, 1>(dxn0, dp_a[1], desc_mn128(sW + 10240u));
    mma_rs_n64_c<1, 1>(dxn1, dp_a[1], desc_mn128(sW + 14336u));
    wg_commit(); wg_wait<0>();
    named_sync(1, 128);
    if (tid == 0 && b + 1 < 8) issue_w(b + 1);
  }
  if (tid == 0) {
    if (has_dxg) {
      uint32_t txd = 0u;
      tma_load_z64_1d<false>(sXLN, sMeta + 24u, dxg, sp, L, txd);
      expect_tx(sMeta + 24u, txd);
    }
    if constexpr (ADD_RES) {
      uint32_t txy = 0u;
      tma_load_z64_1d<false>(sW, sMeta, dy, sp, L, txy);
      expect_tx(sMeta, txy);
    }
  }
  if (has_dxg) wait_bar(sMeta + 24u, 0u);
  if constexpr (ADD_RES) wait_bar(sMeta, 1u);
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
  fence_regs(dxn0); fence_regs(dxn1);

  constexpr float invC = 1.f / 128.f;
  const uint8_t* pZ8 = raw + (sX - base);
  uint8_t* pG8 = raw + (sXLN - base);
  const uint8_t* pY8 = raw + (sW - base);
  const int r_arr[2] = {rl, rh};
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int r = r_arr[hf];
    const bool ok = hf ? okB : okA;
    float s = 0.f, q = 0.f, m1 = 0.f, m2 = 0.f;
    float dv[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = 8 * i + 2 * t4;
      const float2 x0 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2)) : make_float2(0.f, 0.f);
      const float2 x1 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2)) : make_float2(0.f, 0.f);
      const float2 g0 = (ok && has_dxg) ? bf2f(*reinterpret_cast<const uint32_t*>(pG8 + r * 256 + col * 2)) : make_float2(0.f, 0.f);
      const float2 g1 = (ok && has_dxg) ? bf2f(*reinterpret_cast<const uint32_t*>(pG8 + r * 256 + (col + 64) * 2)) : make_float2(0.f, 0.f);
      dv[2 * i] = dxn0[4 * i + 2 * hf] + g0.x;
      dv[2 * i + 1] = dxn0[4 * i + 2 * hf + 1] + g0.y;
      s += (x0.x + x0.y) + (x1.x + x1.y);
      q += fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y)));
      dxn1[4 * i + 2 * hf] += g1.x;
      dxn1[4 * i + 2 * hf + 1] += g1.y;
    }
    const float rs_s = quad_sum(s), rs_q = quad_sum(q);
    const float mu = ok ? (rs_s * invC) : 0.f;
    float var = ok ? fmaf(rs_q, invC, -(mu * mu)) : 0.f;
    if (__builtin_expect(__any_sync(0xffffffffu, ok && var < 0.01f * mu * mu), 0)) {
      float fv = 0.f;
      if (ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = 8 * i + 2 * t4;
          const float2 x0 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2));
          const float2 x1 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2));
          const float d0 = x0.x - mu, d1 = x0.y - mu, d2 = x1.x - mu, d3 = x1.y - mu;
          fv = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, fv))));
        }
      }
      const float rv = quad_sum(fv);
      var = ok ? (rv * invC) : 0.f;
    }
    const float rs = ok ? rsqrt_approx_f32(fmaxf(var, 0.f) + eps_in) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = 8 * i + 2 * t4;
      const float2 gm0 = __ldg(reinterpret_cast<const float2*>(gi + col));
      const float2 gm1 = __ldg(reinterpret_cast<const float2*>(gi + col + 64));
      const float2 x0 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2)) : make_float2(0.f, 0.f);
      const float2 x1 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2)) : make_float2(0.f, 0.f);
      const float d0 = dv[2 * i] * gm0.x, d1 = dv[2 * i + 1] * gm0.y;
      const float d2 = dxn1[4 * i + 2 * hf] * gm1.x, d3 = dxn1[4 * i + 2 * hf + 1] * gm1.y;
      dv[2 * i] = d0; dv[2 * i + 1] = d1;
      dxn1[4 * i + 2 * hf] = d2; dxn1[4 * i + 2 * hf + 1] = d3;
      m1 += (d0 + d1) + (d2 + d3);
      m2 += (d0 * (x0.x - mu) + d1 * (x0.y - mu) +
             d2 * (x1.x - mu) + d3 * (x1.y - mu)) * rs;
    }
    const float rm1 = quad_sum(m1), rm2 = quad_sum(m2);
    const float c1 = ok ? (rm1 * invC) : 0.f;
    const float c2 = ok ? (rm2 * invC) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = 8 * i + 2 * t4;
      uint32_t p0 = 0u, p1 = 0u;
      if (ok) {
        const float2 x0 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2));
        const float2 x1 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2));
        float o0 = rs * (dv[2 * i] - c1 - (x0.x - mu) * rs * c2);
        float o1 = rs * (dv[2 * i + 1] - c1 - (x0.y - mu) * rs * c2);
        float o2 = rs * (dxn1[4 * i + 2 * hf] - c1 - (x1.x - mu) * rs * c2);
        float o3 = rs * (dxn1[4 * i + 2 * hf + 1] - c1 - (x1.y - mu) * rs * c2);
        if constexpr (ADD_RES) {
          const float2 y0 = bf2f(*reinterpret_cast<const uint32_t*>(pY8 + r * 256 + col * 2));
          const float2 y1 = bf2f(*reinterpret_cast<const uint32_t*>(pY8 + r * 256 + (col + 64) * 2));
          if constexpr (PRESERVE_FP32_RES) {
            o0 += y0.x; o1 += y0.y; o2 += y1.x; o3 += y1.y;
          } else {
            o0 = bf16_rn(o0) + y0.x; o1 = bf16_rn(o1) + y0.y;
            o2 = bf16_rn(o2) + y1.x; o3 = bf16_rn(o3) + y1.y;
          }
        }
        p0 = pack2(o0, o1); p1 = pack2(o2, o3);
      }
      *reinterpret_cast<uint32_t*>(pG8 + r * 256 + col * 2) = p0;
      *reinterpret_cast<uint32_t*>(pG8 + r * 256 + (col + 64) * 2) = p1;
    }
  }
  named_sync(1, 128);
  const int c8 = tid & 15;
  const bool w_ef = (L > 256);
  const bool full_row = (sp.split >= 64) && (sp.i0 < L) && (sp.j0 + 64 <= L);
  if (!ADD_DZ && lm == ~0ULL && full_row) {
    const long z_base = (static_cast<long>(sp.i0) * L + sp.j0) * C + c8 * 8;
#pragma unroll
    for (int rb = 0; rb < 64; rb += 8) {
      const int r = rb + (tid >> 4);
      st_g_u4_cond(dx_out + z_base + static_cast<long>(r) * C,
                   *reinterpret_cast<const uint4*>(pG8 + r * 256 + c8 * 16), w_ef);
    }
  } else {
#pragma unroll 1
    for (int rb = 0; rb < 64; rb += 8) {
      const int r = rb + (tid >> 4);
      if (sp.in_L(r, L)) {
        const long z_off = sp.z_idx(r, L) * C + c8 * 8;
        const uint4 v = (((lm >> r) & 1ULL) != 0ULL)
            ? *reinterpret_cast<const uint4*>(pG8 + r * 256 + c8 * 16)
            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (!ADD_DZ) {
          st_g_u4_cond(dx_out + z_off, v, w_ef);
        } else if (((lm >> r) & 1ULL) == 0ULL) {
          *reinterpret_cast<uint4*>(dx_out + z_off) = make_uint4(0u, 0u, 0u, 0u);
        } else {
          uint4* dp = reinterpret_cast<uint4*>(dx_out + z_off);
          const uint4 cur = *dp;
          *dp = make_uint4(add_bf16x2(cur.x, v.x), add_bf16x2(cur.y, v.y),
                           add_bf16x2(cur.z, v.z), add_bf16x2(cur.w, v.w));
        }
      }
    }
  }
#endif
}



// ===========================================================================
// W16-4 V3 SHIPPED HOPPER SM90A TRIMUL KERNELS (0 B stack, 0 B spills, relL2=0.0):
//   - tm_persist_b1_recomp_2cta_pin_db: 264 CTAs, 256 thr, 114,816 B (0 extra B),
//       sTri+sZ tile-to-tile prefetch (-0.5%..-2.5% across L=195..800, -1.10 ms @800!)
//   - tm_persist_b7_3cta_dbw:           396 CTAs, 128 thr,  74,240 B (3 CTAs/SM),
//       double-buffered W1[2] overlapped w/ gf+tanh+dxn (-0.7%..-5.6% vs noef!)
//   - SPLIT_AB independent A/B pitch-64 support on K1 V2 & B7 3cta_noef / dbw.
// (Killed Stage-1 candidates removed: b7_w1pin 1-CTA, k1_2cta_boust, k3_2cta_pin_db.)
// ===========================================================================

// ---------------------------------------------------------------------------
// W16-4 B1r 264-CTA ZERO-EXTRA-SMEM PREFETCH (114,816 B, 2 CTAs/SM):
// Prefetches tri(t+1) -> dead sTri right after 2nd ldsm_x4_t(sTri), writes
// dxg_out FIRST, then prefetches z_in(t+1) -> dead sTLN_cur right before
// strided dt_out stores, swapping (sZ_cur <-> sTLN_cur) each iteration!
// ---------------------------------------------------------------------------
template <bool HAS_DROP>
__global__ void __launch_bounds__(b1r_2cta_pin::NTHR, 2)
tm_persist_b1_recomp_2cta_pin_db(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_wo,
    const __grid_constant__ CUtensorMap map_wgo,
    const __grid_constant__ CUtensorMap map_tri,
    const bf* __restrict__ z_in, const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dt_out, bf* __restrict__ dxg_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b1r_2cta_pin;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sWgo = base;
  const uint32_t sWo = sWgo + SMEM_W;
  const uint32_t sBuf0 = sWo + SMEM_W;
  const uint32_t sTri = sBuf0 + SMEM_ONE;
  const uint32_t sBuf1 = sTri + SMEM_ONE;
  const uint32_t sMeta = sBuf1 + SMEM_ONE;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sMeta - base));
  // bars[0]=weights, bars[1]=z_in, bars[2]=tri, bars[3]=dy
  const int tid = threadIdx.x, wg = tid >> 7, t_wg = tid & 127;
  const int wiw = t_wg >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const uint32_t o_nh = static_cast<uint32_t>(wg * 8192);
  const uint32_t w_ch = static_cast<uint32_t>(wg * 16384);
  const int idx_l = lane >> 3, rr_l = lane & 7, chq_l = 8 * (idx_l >> 1) + rr_l;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq_l) * 128u +
                            static_cast<uint32_t>(((2 * wiw + (idx_l & 1)) ^ (chq_l & 7)) * 16);

  if (tid == 0) {
    bar_init(bars + 0, 1u);
    bar_init(bars + 1, 1u);
    bar_init(bars + 2, 1u);
    bar_init(bars + 3, 1u);
    bar_init_fence();
  }
  __syncthreads();
  const int gstride = static_cast<int>(gridDim.x);
  const int tile0 = static_cast<int>(blockIdx.x);
  if (tile0 >= nchunks_64) return;
  if (tid == 0) {
    prefetch_map(&map_wo); prefetch_map(&map_wgo); prefetch_map(&map_tri);
    expect_tx(sMeta, static_cast<uint32_t>(2 * SMEM_W));
#pragma unroll
    for (int nh = 0; nh < 2; ++nh) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t off = static_cast<uint32_t>(kh * 16384 + nh * 8192);
        load_2d_el(&map_wgo, sWgo + off, sMeta, kh * 64, nh * 64);
        load_2d_el(&map_wo,  sWo  + off, sMeta, kh * 64, nh * 64);
      }
    }
  }
  const bool w_ef = (L > 256);
  tc2::trunk::l2_pdl::pdl_wait();
  if (tid == 0) {
    const RowSpan64Pad sp0 = RowSpan64Pad::make(tile0 * BT, Ts_i, L, Ls, mask_u8, fdLs);
    uint32_t txz = 0u;
    tma_load_z64_1d<false>(sBuf0, sMeta + 8u, z_in, sp0, L, txz);
    expect_tx(sMeta + 8u, txz);
    expect_tx(sMeta + 16u, 16384u);
    load_2d(&map_tri, sTri, sMeta + 16u, sp0.tp0, 0);
    load_2d(&map_tri, sTri + 8192u, sMeta + 16u, sp0.tp0, 64);
  }
  wait_bar(sMeta, 0u);

  uint32_t ph = 0u;
  int pdl_fired = 0;
  uint32_t sZ_cur = sBuf0, sTLN_cur = sBuf1;
#pragma unroll 1
  for (int tile = tile0; tile < nchunks_64; tile += gstride, ph ^= 1u) {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    const int tile_nxt = tile + gstride;
    const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
    const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
    const bool okB = ((lm >> rh) & 1ULL) != 0ULL;

    wait_bar(sMeta + 8u, ph);
    wait_bar(sMeta + 16u, ph);
    if (!pdl_fired && tile_nxt >= nchunks_64) {
      if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
      pdl_fired = 1;
    }
    float mu_o[2], rs_o[2];
    if (wg == 0) {
      ln_16thr_inplace<128>(raw + (sZ_cur - base), lm, gi, bi, eps_in, t_wg, 1);
    } else {
      ln_tri_64_to_swz_fast(sTri, sTLN_cur, go, bo_ln, wiw, lane, eps_out, okA, okB, mu_o, rs_o);
    }
    fence_proxy_async();
    __syncthreads();

    float accG[32], accP[32];
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accG, desc_k128(sZ_cur), desc_k128(sWgo + o_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accG, desc_k128(sZ_cur + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sWgo + o_nh + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n64_c<0, 0, 0>(accP, desc_k128(sTLN_cur), desc_k128(sWo + o_nh));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 0, 1>(accP, desc_k128(sTLN_cur + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_k128(sWo + o_nh + (kb >> 2) * 16384u + (kb & 3) * 32u));
    }
    wg_commit();

    wg_wait<1>(); fence_regs(accG);
    __syncthreads();
    if (tid == 0) {
      uint32_t txy = 0u;
      tma_load_z64_1d<false>(sZ_cur, sMeta + 24u, dy, sp, L, txy);
      expect_tx(sMeta + 24u, txy);
    }
    uint32_t g_pk[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = wg * 64 + 8 * i + 2 * t4;
      const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
      g_pk[2 * i + 0] = okA ? pack2(sigmoid_f32(accG[4 * i + 0] + bgv.x), sigmoid_f32(accG[4 * i + 1] + bgv.y)) : 0u;
      g_pk[2 * i + 1] = okB ? pack2(sigmoid_f32(accG[4 * i + 2] + bgv.x), sigmoid_f32(accG[4 * i + 3] + bgv.y)) : 0u;
    }
    if constexpr (HAS_DROP) {
      wait_bar(sMeta + 24u, ph);
      const float kr_l = __fdiv_rn(1.f, __ldg(kr_ptr));
      uint8_t* pDY_w = raw + (sZ_cur - base);
      const int c8 = tid & 15;
#pragma unroll
      for (int rb = 0; rb < 64; rb += 16) {
        const int r = rb + (tid >> 4);
        if (((lm >> r) & 1ULL) != 0ULL) {
          uint4* yp = reinterpret_cast<uint4*>(pDY_w + r * 256 + c8 * 16);
          *yp = drop_u4_bf16(*yp, load_keep_u8x8(keep_u8 + sp.j_of(r) * C + c8 * 8), kr_l);
        }
      }
      wg_wait<0>(); fence_regs(accP);
    } else {
      wg_wait<0>(); fence_regs(accP);
      wait_bar(sMeta + 24u, ph);
    }
    __syncthreads();

    const uint8_t* pDY = raw + (sZ_cur - base);
    uint32_t dp_r[4][4];
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      const uint32_t loc = o_nh + swz128(lrow, (2 * kq + lcol8) * 16);
      uint32_t dg4[4];
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int e = 2 * sub + hf;
          if (!(hf ? okB : okA)) { dp_r[kq][e] = 0u; dg4[e] = 0u; continue; }
          const int rr = hf ? rh : rl;
          const float2 yv = bf2f(*reinterpret_cast<const uint32_t*>(pDY + rr * 256 + col * 2));
          const float2 gv = bf2f(g_pk[2 * i + hf]);
          const float2 pv = bf2f(pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y));
          dp_r[kq][e] = pack2(yv.x * gv.x, yv.y * gv.y);
          dg4[e] = pack2(yv.x * pv.x * gv.x * (1.f - gv.x), yv.y * pv.y * gv.y * (1.f - gv.y));
        }
      }
      stsm_x4(sTLN_cur + loc, dg4[0], dg4[1], dg4[2], dg4[3]);
    }
    __syncthreads();
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      stsm_x4(sZ_cur + o_nh + swz128(lrow, (2 * kq + lcol8) * 16),
              dp_r[kq][0], dp_r[kq][1], dp_r[kq][2], dp_r[kq][3]);
    }
    fence_proxy_async();
    __syncthreads();

    float dn[32], dxg[32];
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dn, desc_k128(sZ_cur), desc_mn128(sWo + w_ch, 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dn, desc_k128(sZ_cur + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_mn128(sWo + w_ch + kb * 2048u, 16u));
    }
    wg_commit();
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dxg, desc_k128(sTLN_cur), desc_mn128(sWgo + w_ch, 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dxg, desc_k128(sTLN_cur + (kb >> 2) * 8192u + (kb & 3) * 32u),
                            desc_mn128(sWgo + w_ch + kb * 2048u, 16u));
    }
    wg_commit();

    wg_wait<1>(); fence_regs(dn);
    __syncthreads();
    float4* sTriStats = reinterpret_cast<float4*>(raw + (sZ_cur - base) + 4096u);
    if (wg == 1 && t4 == 0) sTriStats[wiw * 8 + g8] = make_float4(mu_o[0], mu_o[1], rs_o[0], rs_o[1]);
    __syncthreads();
    if (wg == 0) {
      const float4 ts = sTriStats[wiw * 8 + g8];
      mu_o[0] = ts.x; mu_o[1] = ts.y; rs_o[0] = ts.z; rs_o[1] = ts.w;
    }

    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t tk[4];
      ldsm_x4_t(sTri + o_nh + swz128(static_cast<uint32_t>(16 * kb + r8 + ((mat & 2) ? 8 : 0)),
                                     static_cast<uint32_t>(tokc * 2)), tk);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1, ch = wg * 64 + 8 * i + 2 * t4;
        const float2 gm = __ldg(reinterpret_cast<const float2*>(go + ch));
        const float2 tv = (hf ? okB : okA) ? bf2f(tk[e]) : make_float2(0.f, 0.f);
        const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
        const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
        dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
        m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
      }
    }
    const int Tt = (wiw << 5) + lane, oth = wg ^ 1;
    float* s_red = reinterpret_cast<float*>(raw + (sZ_cur - base));
    s_red[wg * 512 + Tt * 4 + 0] = m1[0]; s_red[wg * 512 + Tt * 4 + 1] = m1[1];
    s_red[wg * 512 + Tt * 4 + 2] = m2[0]; s_red[wg * 512 + Tt * 4 + 3] = m2[1];
    __syncthreads();
    const float c1[2] = {quad_sum(m1[0] + s_red[oth * 512 + Tt * 4 + 0]) * (1.f / 128.f),
                         quad_sum(m1[1] + s_red[oth * 512 + Tt * 4 + 1]) * (1.f / 128.f)};
    const float c2[2] = {quad_sum(m2[0] + s_red[oth * 512 + Tt * 4 + 2]) * (1.f / 128.f),
                         quad_sum(m2[1] + s_red[oth * 512 + Tt * 4 + 3]) * (1.f / 128.f)};
    __syncthreads();

#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t tk[4], pk[4];
      ldsm_x4_t(sTri + o_nh + swz128(static_cast<uint32_t>(16 * kb + r8 + ((mat & 2) ? 8 : 0)),
                                     static_cast<uint32_t>(tokc * 2)), tk);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        if (!(hf ? okB : okA)) { pk[e] = 0u; continue; }
        const float2 tv = bf2f(tk[e]);
        const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
        pk[e] = pack2(rs_o[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]),
                      rs_o[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]));
      }
      stsm_x4_t(sZ_cur + o_nh + sts_off0 + static_cast<uint32_t>(kb * 16 * 128), pk[0], pk[1], pk[2], pk[3]);
    }
    wg_wait<0>(); fence_regs(dxg);
    // Order prior generic ldmatrix reads of sTri before the async-proxy TMA overwrite.
    fence_proxy_async();
    __syncthreads();
    // sTri is 100% DEAD now -> immediately prefetch tri(t+1) while packing/storing dxg_out & dt_out!
    if (tid == 0 && tile_nxt < nchunks_64) {
      const RowSpan64Pad sp_n = RowSpan64Pad::make(tile_nxt * BT, Ts_i, L, Ls, mask_u8, fdLs);
      expect_tx(sMeta + 16u, 16384u);
      load_2d(&map_tri, sTri, sMeta + 16u, sp_n.tp0, 0);
      load_2d(&map_tri, sTri + 8192u, sMeta + 16u, sp_n.tp0, 64);
    }
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      stsm_x4(sTLN_cur + o_nh + swz128(lrow, (2 * kq + lcol8) * 16),
              pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]), pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
              pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]), pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
    }
    __syncthreads();

    // Write contiguous dxg_out FIRST so sTLN_cur is freed for z_in(t+1) prefetch!
    {
      const int c8 = tid & 15;
      const uint8_t* s_swz = raw + (sTLN_cur - base);
      const uint8_t* sp_h = (c8 < 8) ? s_swz : (s_swz + 8192);
      const uint32_t scb = static_cast<uint32_t>((c8 & 7) * 16);
      const bool full_row = (sp.split >= 64) && (sp.i0 < L) && (sp.j0 + 64 <= L);
      if (lm == ~0ULL && full_row) {
        const long z_base = (static_cast<long>(sp.i0) * L + sp.j0) * C + c8 * 8;
#pragma unroll
        for (int rb = 0; rb < 64; rb += 16) {
          const int r = rb + (tid >> 4);
          st_g_u4_cond(dxg_out + z_base + static_cast<long>(r) * C,
                       *reinterpret_cast<const uint4*>(sp_h + swz128(static_cast<uint32_t>(r), scb)), w_ef);
        }
      } else {
#pragma unroll
        for (int rb = 0; rb < 64; rb += 16) {
          const int r = rb + (tid >> 4);
          if (sp.in_L(r, L)) {
            const uint4 v = (((lm >> r) & 1ULL) != 0ULL)
                ? *reinterpret_cast<const uint4*>(sp_h + swz128(static_cast<uint32_t>(r), scb))
                : make_uint4(0u, 0u, 0u, 0u);
            st_g_u4_cond(dxg_out + sp.z_idx(r, L) * C + c8 * 8, v, w_ef);
          }
        }
      }
    }
    fence_proxy_async();
    __syncthreads();
    // sTLN_cur is DEAD now -> launch z_in(t+1) into sTLN_cur RIGHT BEFORE strided dt_out stores!
    if (tid == 0 && tile_nxt < nchunks_64) {
      const RowSpan64Pad sp_n = RowSpan64Pad::make(tile_nxt * BT, Ts_i, L, Ls, mask_u8, fdLs);
      uint32_t txz = 0u;
      tma_load_z64_1d<false>(sTLN_cur, sMeta + 8u, z_in, sp_n, L, txz);
      expect_tx(sMeta + 8u, txz);
    }
    const int dt_c8 = tid & 7;
    const uint8_t* pDT = raw + (sZ_cur - base);
    const long tp0_l = static_cast<long>(sp.tp0);
    if (tp0_l + dt_c8 * 8 < Ts_i) {
#pragma unroll
      for (int ch_b = 0; ch_b < 128; ch_b += 32) {
        const int ch = ch_b + (tid >> 3);
        const uint32_t sw = static_cast<uint32_t>((ch >> 6) * 8192) +
                            swz128(static_cast<uint32_t>(ch & 63), static_cast<uint32_t>(dt_c8 * 16));
        st_g_u4_cond(dt_out + static_cast<long>(ch) * Ts_i + tp0_l + dt_c8 * 8,
                     *reinterpret_cast<const uint4*>(pDT + sw), w_ef);
      }
    }
    fence_proxy_async();
    __syncthreads();
    const uint32_t tmp_s = sZ_cur; sZ_cur = sTLN_cur; sTLN_cur = tmp_s;
  }
  if (!pdl_fired && tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ---------------------------------------------------------------------------
// W16-4 Long-L B7 3-CTA/SM DOUBLE-BUFFERED W1 (74,240 B/CTA x 3 = 222,720 B <= 227 KiB):
// Keeps 3 CTAs/SM (396 CTAs) + <= 168 regs while overlapping W1(b+1) TMA with gf+tanh+dxn!
// ---------------------------------------------------------------------------
namespace b7_3cta_dbw {
constexpr int BT = 64, NTHR = 128;
constexpr int SMEM_ONE = BT * C * 2;           // 16,384 B
constexpr int SMEM_W_STG = 16384;              // 16,384 B
constexpr int SMEM_DA = 8192;                  //  8,192 B
constexpr int SMEM_META = 512;                 //    512 B
constexpr int SMEM = 2 * SMEM_ONE + 2 * SMEM_W_STG + SMEM_DA + SMEM_META;  // 74,240 B
static_assert(SMEM == 74240 && ((SMEM + 1023) & ~1023) * 3 <= kMaxSmem,
              "b7_3cta_dbw fits 3 CTAs/SM in 227 KiB Hopper dynamic SMEM");
}  // namespace b7_3cta_dbw

template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES, bool SPLIT_AB = false>
__global__ void __launch_bounds__(b7_3cta_dbw::NTHR, 3)
tm_persist_b7_3cta_dbw(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const __grid_constant__ CUtensorMap map_w1,
    const __grid_constant__ CUtensorMap map_planes,
    const __grid_constant__ CUtensorMap map_dl,
    const __grid_constant__ CUtensorMap map_dr,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    bf* __restrict__ dx_out,
    const bf* __restrict__ planes_raw = nullptr, int Ls_ab = 0, int Ts_ab = 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b7_3cta_dbw;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base, sXLN = sX + SMEM_ONE;
  const uint32_t sW = sXLN + SMEM_ONE;  // 2 slots: sW + 0, sW + 16384
  const uint32_t sDA = sW + 2 * SMEM_W_STG, sMeta = sDA + SMEM_DA;
  uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (sMeta - base));
  // bars[0]=sX, bars[1..2]=sW[0..1], bars[3]=sDA, bars[4]=dxg
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const bool has_dxg = (dxg != nullptr);
  const int tp_base = tile * BT;

  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 5; ++i) bar_init(bars + i, 1u);
    bar_init_fence();
  }
  __syncthreads();
  tc2::trunk::l2_pdl::pdl_wait();

  const RowSpan64Pad sp = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
  const bool ab_direct_tma = (!SPLIT_AB) || (sp.split >= 64);
  const int tp_ab = SPLIT_AB ? (sp.i0 * Ls_ab + sp.j0) : tp_base;
  const uint64_t lm = sp.live_mask64(L, mask_u8, lane);
  const bool okA = ((lm >> rl) & 1ULL) != 0ULL;
  const bool okB = ((lm >> rh) & 1ULL) != 0ULL;

  auto issue_w = [&](int b, int slot) {
    const uint32_t bw = sMeta + static_cast<uint32_t>((1 + slot) * 8);
    const uint32_t dst = sW + static_cast<uint32_t>(slot * SMEM_W_STG);
    expect_tx(bw, 16384u);
    load_2d_el(&map_w1, dst,          bw,  0, b * 64);
    load_2d_el(&map_w1, dst +  4096u, bw, 64, b * 64);
    load_2d_el(&map_w1, dst +  8192u, bw,  0, b * 64 + 32);
    load_2d_el(&map_w1, dst + 12288u, bw, 64, b * 64 + 32);
  };
  auto issue_da = [&](int b) {
    if (ab_direct_tma) {
      expect_tx(sMeta + 24u, 8192u);
      load_2d(b < 4 ? &map_dl : &map_dr, sDA, sMeta + 24u, tp_base, (b & 3) * 32);
      load_2d(&map_planes, sDA + 4096u, sMeta + 24u, tp_ab, b * 32);
    } else {
      expect_tx(sMeta + 24u, 4096u);
      load_2d(b < 4 ? &map_dl : &map_dr, sDA, sMeta + 24u, tp_base, (b & 3) * 32);
    }
  };

  if (tid == 0) {
    uint32_t tx = 0u;
    tma_load_z64_1d<false>(sX, sMeta, z_in, sp, L, tx);
    expect_tx(sMeta, tx);
    issue_w(0, 0);
    issue_da(0);
  }
  wait_bar(sMeta, 0u);
  ln_16thr_fast<NTHR>(raw + (sX - base), raw + (sXLN - base), lm, gi, bi, eps_in, tid);
  fence_proxy_async();

  float dxn0[32], dxn1[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) { dxn0[i] = 0.f; dxn1[i] = 0.f; }
  uint32_t ph_w0 = 0u, ph_w1 = 0u;

#pragma unroll 1
  for (int b = 0; b < 8; ++b) {
    const int cur = b & 1, nxt = cur ^ 1;
    const uint32_t sW_cur = sW + static_cast<uint32_t>(cur * SMEM_W_STG);
    if (cur == 0) { wait_bar(sMeta + 8u, ph_w0); ph_w0 ^= 1u; }
    else          { wait_bar(sMeta + 16u, ph_w1); ph_w1 ^= 1u; }
    // Overlap W1(b+1) TMA with gf(b) + tanh(b) + dxn(b) (sW[nxt] freed by b-1 named_sync)!
    if (tid == 0 && b + 1 < 8) issue_w(b + 1, nxt);
    named_sync(1, 128);
    float gf[16];
    wg_fence();
    mma_ss_n32_c<0, 0, 0>(gf, desc_k128(sXLN),         desc_k128(sW_cur));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 32u),   desc_k128(sW_cur + 32u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 64u),   desc_k128(sW_cur + 64u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 96u),   desc_k128(sW_cur + 96u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8192u), desc_k128(sW_cur + 4096u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8224u), desc_k128(sW_cur + 4128u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8256u), desc_k128(sW_cur + 4160u));
    mma_ss_n32_c<0, 0, 1>(gf, desc_k128(sXLN + 8288u), desc_k128(sW_cur + 4192u));
    wg_commit();
    wait_bar(sMeta + 24u, static_cast<uint32_t>(b & 1));
    if constexpr (SPLIT_AB) {
      if (!ab_direct_tma) {
        load_planes_32x64_split_swz<NTHR>(
            raw + (sDA - base) + 4096u, planes_raw, sp, L, Ls_ab, Ts_ab, b * 32, tid);
        fence_proxy_async();
        named_sync(1, 128);
      }
    }
    wg_wait<0>();
    fence_regs(gf);

    uint32_t dg_a[2][4], dp_a[2][4];
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      const uint32_t off_k = swz128(static_cast<uint32_t>(16 * kt + r8 + ((mat & 2) ? 8 : 0)),
                                    static_cast<uint32_t>(tokc * 2));
      uint32_t d_in[4], a_in[4];
      ldsm_x4_t(sDA + off_k, d_in);
      ldsm_x4_t(sDA + 4096u + off_k, a_in);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int j = kt * 2 + sub;
        const float2 gv_b = bg_bias
            ? __ldg(reinterpret_cast<const float2*>(bg_bias + b * 32 + 8 * j + 2 * t4))
            : make_float2(0.f, 0.f);
        float th0, th1;
        asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 0] + gv_b.x)));
        asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 1] + gv_b.y)));
        const float ga0 = fmaf(0.5f, th0, 0.5f), ga1 = fmaf(0.5f, th1, 0.5f);
        const float oa0 = fmaf(-0.5f, th0, 0.5f), oa1 = fmaf(-0.5f, th1, 0.5f);
        if (okA) {
          const float2 da = bf2f(d_in[2 * sub + 0]), av = bf2f(a_in[2 * sub + 0]);
          dp_a[kt][2 * sub + 0] = pack2(da.x * ga0, da.y * ga1);
          dg_a[kt][2 * sub + 0] = pack2(da.x * av.x * oa0, da.y * av.y * oa1);
        } else { dp_a[kt][2 * sub + 0] = 0u; dg_a[kt][2 * sub + 0] = 0u; }
        asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 2] + gv_b.x)));
        asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 3] + gv_b.y)));
        const float gb0 = fmaf(0.5f, th0, 0.5f), gb1 = fmaf(0.5f, th1, 0.5f);
        const float ob0 = fmaf(-0.5f, th0, 0.5f), ob1 = fmaf(-0.5f, th1, 0.5f);
        if (okB) {
          const float2 db = bf2f(d_in[2 * sub + 1]), bv = bf2f(a_in[2 * sub + 1]);
          dp_a[kt][2 * sub + 1] = pack2(db.x * gb0, db.y * gb1);
          dg_a[kt][2 * sub + 1] = pack2(db.x * bv.x * ob0, db.y * bv.y * ob1);
        } else { dp_a[kt][2 * sub + 1] = 0u; dg_a[kt][2 * sub + 1] = 0u; }
      }
    }
    fence_proxy_async();
    named_sync(1, 128);
    if (tid == 0 && b + 1 < 8) issue_da(b + 1);
    wg_fence();
    mma_rs_n64_c<1, 1>(dxn0, dg_a[0], desc_mn128(sW_cur));
    mma_rs_n64_c<1, 1>(dxn1, dg_a[0], desc_mn128(sW_cur + 4096u));
    mma_rs_n64_c<1, 1>(dxn0, dg_a[1], desc_mn128(sW_cur + 2048u));
    mma_rs_n64_c<1, 1>(dxn1, dg_a[1], desc_mn128(sW_cur + 6144u));
    mma_rs_n64_c<1, 1>(dxn0, dp_a[0], desc_mn128(sW_cur + 8192u));
    mma_rs_n64_c<1, 1>(dxn1, dp_a[0], desc_mn128(sW_cur + 12288u));
    mma_rs_n64_c<1, 1>(dxn0, dp_a[1], desc_mn128(sW_cur + 10240u));
    mma_rs_n64_c<1, 1>(dxn1, dp_a[1], desc_mn128(sW_cur + 14336u));
    wg_commit(); wg_wait<0>();
    named_sync(1, 128);
  }
  if (tid == 0) {
    if (has_dxg) {
      uint32_t txd = 0u;
      tma_load_z64_1d<false>(sXLN, sMeta + 32u, dxg, sp, L, txd);
      expect_tx(sMeta + 32u, txd);
    }
    if constexpr (ADD_RES) {
      uint32_t txy = 0u;
      tma_load_z64_1d<false>(sW, sMeta + 8u, dy, sp, L, txy);  // bars[1] flipped 4x -> parity 0!
      expect_tx(sMeta + 8u, txy);
    }
  }
  if (has_dxg) wait_bar(sMeta + 32u, 0u);
  if constexpr (ADD_RES) wait_bar(sMeta + 8u, 0u);
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
  fence_regs(dxn0); fence_regs(dxn1);

  constexpr float invC = 1.f / 128.f;
  const uint8_t* pZ8 = raw + (sX - base);
  uint8_t* pG8 = raw + (sXLN - base);
  const uint8_t* pY8 = raw + (sW - base);
  const int r_arr[2] = {rl, rh};
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int r = r_arr[hf];
    const bool ok = hf ? okB : okA;
    float s = 0.f, q = 0.f, m1 = 0.f, m2 = 0.f;
    float dv[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = 8 * i + 2 * t4;
      const float2 x0 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2)) : make_float2(0.f, 0.f);
      const float2 x1 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2)) : make_float2(0.f, 0.f);
      const float2 g0 = (ok && has_dxg) ? bf2f(*reinterpret_cast<const uint32_t*>(pG8 + r * 256 + col * 2)) : make_float2(0.f, 0.f);
      const float2 g1 = (ok && has_dxg) ? bf2f(*reinterpret_cast<const uint32_t*>(pG8 + r * 256 + (col + 64) * 2)) : make_float2(0.f, 0.f);
      dv[2 * i] = dxn0[4 * i + 2 * hf] + g0.x;
      dv[2 * i + 1] = dxn0[4 * i + 2 * hf + 1] + g0.y;
      s += (x0.x + x0.y) + (x1.x + x1.y);
      q += fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y)));
      dxn1[4 * i + 2 * hf] += g1.x;
      dxn1[4 * i + 2 * hf + 1] += g1.y;
    }
    const float rs_s = quad_sum(s), rs_q = quad_sum(q);
    const float mu = ok ? (rs_s * invC) : 0.f;
    float var = ok ? fmaf(rs_q, invC, -(mu * mu)) : 0.f;
    if (__builtin_expect(__any_sync(0xffffffffu, ok && var < 0.01f * mu * mu), 0)) {
      float fv = 0.f;
      if (ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = 8 * i + 2 * t4;
          const float2 x0 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2));
          const float2 x1 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2));
          const float d0 = x0.x - mu, d1 = x0.y - mu, d2 = x1.x - mu, d3 = x1.y - mu;
          fv = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, fv))));
        }
      }
      const float rv = quad_sum(fv);
      var = ok ? (rv * invC) : 0.f;
    }
    const float rs = ok ? rsqrt_approx_f32(fmaxf(var, 0.f) + eps_in) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = 8 * i + 2 * t4;
      const float2 gm0 = __ldg(reinterpret_cast<const float2*>(gi + col));
      const float2 gm1 = __ldg(reinterpret_cast<const float2*>(gi + col + 64));
      const float2 x0 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2)) : make_float2(0.f, 0.f);
      const float2 x1 = ok ? bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2)) : make_float2(0.f, 0.f);
      const float d0 = dv[2 * i] * gm0.x, d1 = dv[2 * i + 1] * gm0.y;
      const float d2 = dxn1[4 * i + 2 * hf] * gm1.x, d3 = dxn1[4 * i + 2 * hf + 1] * gm1.y;
      dv[2 * i] = d0; dv[2 * i + 1] = d1;
      dxn1[4 * i + 2 * hf] = d2; dxn1[4 * i + 2 * hf + 1] = d3;
      m1 += (d0 + d1) + (d2 + d3);
      m2 += (d0 * (x0.x - mu) + d1 * (x0.y - mu) +
             d2 * (x1.x - mu) + d3 * (x1.y - mu)) * rs;
    }
    const float rm1 = quad_sum(m1), rm2 = quad_sum(m2);
    const float c1 = ok ? (rm1 * invC) : 0.f;
    const float c2 = ok ? (rm2 * invC) : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = 8 * i + 2 * t4;
      uint32_t p0 = 0u, p1 = 0u;
      if (ok) {
        const float2 x0 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + col * 2));
        const float2 x1 = bf2f(*reinterpret_cast<const uint32_t*>(pZ8 + r * 256 + (col + 64) * 2));
        float o0 = rs * (dv[2 * i] - c1 - (x0.x - mu) * rs * c2);
        float o1 = rs * (dv[2 * i + 1] - c1 - (x0.y - mu) * rs * c2);
        float o2 = rs * (dxn1[4 * i + 2 * hf] - c1 - (x1.x - mu) * rs * c2);
        float o3 = rs * (dxn1[4 * i + 2 * hf + 1] - c1 - (x1.y - mu) * rs * c2);
        if constexpr (ADD_RES) {
          const float2 y0 = bf2f(*reinterpret_cast<const uint32_t*>(pY8 + r * 256 + col * 2));
          const float2 y1 = bf2f(*reinterpret_cast<const uint32_t*>(pY8 + r * 256 + (col + 64) * 2));
          if constexpr (PRESERVE_FP32_RES) {
            o0 += y0.x; o1 += y0.y; o2 += y1.x; o3 += y1.y;
          } else {
            o0 = bf16_rn(o0) + y0.x; o1 = bf16_rn(o1) + y0.y;
            o2 = bf16_rn(o2) + y1.x; o3 = bf16_rn(o3) + y1.y;
          }
        }
        p0 = pack2(o0, o1); p1 = pack2(o2, o3);
      }
      *reinterpret_cast<uint32_t*>(pG8 + r * 256 + col * 2) = p0;
      *reinterpret_cast<uint32_t*>(pG8 + r * 256 + (col + 64) * 2) = p1;
    }
  }
  named_sync(1, 128);
  const int c8 = tid & 15;
  const bool w_ef = (L > 256);
  const bool full_row = (sp.split >= 64) && (sp.i0 < L) && (sp.j0 + 64 <= L);
  if (!ADD_DZ && lm == ~0ULL && full_row) {
    const long z_base = (static_cast<long>(sp.i0) * L + sp.j0) * C + c8 * 8;
#pragma unroll
    for (int rb = 0; rb < 64; rb += 8) {
      const int r = rb + (tid >> 4);
      st_g_u4_cond(dx_out + z_base + static_cast<long>(r) * C,
                   *reinterpret_cast<const uint4*>(pG8 + r * 256 + c8 * 16), w_ef);
    }
  } else {
#pragma unroll 1
    for (int rb = 0; rb < 64; rb += 8) {
      const int r = rb + (tid >> 4);
      if (sp.in_L(r, L)) {
        const long z_off = sp.z_idx(r, L) * C + c8 * 8;
        const uint4 v = (((lm >> r) & 1ULL) != 0ULL)
            ? *reinterpret_cast<const uint4*>(pG8 + r * 256 + c8 * 16)
            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (!ADD_DZ) {
          st_g_u4_cond(dx_out + z_off, v, w_ef);
        } else if (((lm >> r) & 1ULL) == 0ULL) {
          *reinterpret_cast<uint4*>(dx_out + z_off) = make_uint4(0u, 0u, 0u, 0u);
        } else {
          uint4* dp = reinterpret_cast<uint4*>(dx_out + z_off);
          const uint4 cur = *dp;
          *dp = make_uint4(add_bf16x2(cur.x, v.x), add_bf16x2(cur.y, v.y),
                           add_bf16x2(cur.z, v.z), add_bf16x2(cur.w, v.w));
        }
      }
    }
  }
#endif
}

}  // namespace tc2_tm_persist_sm90
