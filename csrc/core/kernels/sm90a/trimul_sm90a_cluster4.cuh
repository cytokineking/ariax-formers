// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
// Wave 7 Hopper sm_90a Exact-16-Bit BF16 TriMul Breakthrough Architecture (V3).
//
// Zero FP8 — 100% exact BF16 (FP32 accumulators, tanh.approx.f32 sigmoid, NaN-safe dead mask).
// Attacks the PROVEN silicon bottleneck — 264-CTA wave-2 / 528-CTA wave-3 quantization cliffs
// + register spills + wt5 redundancy + B1 recompute + ctr208 cliff on L=195:
//   1. K1-3CTA (BM=128, 2 WGs, 3 CTAs/SM = 396 CTAs >= 338 @ L=208 -> 1.000 EXACT WAVE!):
//      - <= 80 regs/thr, 74,752 B SMEM (x3 = 224,256 B <= 232,448 B), 0 B spills.
//      - Double-buffered W1[bp] via cp.async from L2 + coalesced 128B/ch epilogue.
//   2. K3-3CTA (BM=64, 2 WGs, 3 CTAs/SM = 396 CTAs -> 2 waves vs 3 waves!):
//      - <= 80 regs/thr, 65,536 B SMEM (x3 = 196,608 B <= 232,448 B), 0 B spills.
//      - Pure mma_ss_n64<0,0> (sW=32K streams Wgo then Wo from 100% hot L2),
//        g_pk[16] in regs, optional SAVE_GP (g_out, y_proj cache for B1-CACHED-3CTA).
//   3. B1-CACHED-3CTA & B1-SS-3CTA (BM=64, 2 WGs, 3 CTAs/SM = 396 CTAs -> 2 waves vs 3!):
//      - <= 80 regs/thr, 65,536 B SMEM, 0 B spills.
//      - B1-CACHED-3CTA runs only 2 GEMMs (dn, dxg), skips LN_in + gate + proj + sigmoid!
//   4. B7-PT-0SPILL (BM=128, 2 WGs, 2 CTAs/SM, 0 B spills, ZERO wt5, ZERO named_sync!)
//      + B7-BM64-1WG (BM=64, 1 WG, 4 CTAs/SM = 528 CTAs -> -50% WG tail!).
//   5. Fast vectorized ctr192+FRINGE for native unpadded L=195 (eliminates +1.79 ms ctr208 cliff!)
//      + ctr208 + 0-spill contract128 (L<=512).
//
// Zero cudaMalloc/cudaFree, 100% CMDBUF=1 capture-safe, all __global__ in tc2_tm_c4_sm90.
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
#include <mutex>

#include "trimul_sm90a_math.cuh"

namespace tc2_tm_c4_sm90 {

using ::tc2::sm90a_trimul::quad_sum;
using ::tc2::sm90a_trimul::sigmoid_f32;

using bf = __nv_bfloat16;
constexpr int C = 128;
constexpr int kMaxSmem = 232448;  // 227 KiB Hopper dynamic SMEM limit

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
  static const void* done_fn[512] = {};
  static int done_dev[512] = {};
  static int done_bytes[512] = {};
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
  if (done_n < 512) {
    done_fn[done_n] = kptr; done_dev[done_n] = dev; done_bytes[done_n] = bytes; ++done_n;
  }
  return cudaSuccess;
}

template <typename Fn>
inline int max_active_blocks(Fn kernel, int block_threads, int smem_bytes) {
  static std::mutex mtx;
  static const void* done_fn[512] = {};
  static int done_dev[512] = {};
  static int done_val[512] = {};
  static int done_n = 0;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 132;
  const void* kptr = reinterpret_cast<const void*>(kernel);
  {
    std::lock_guard<std::mutex> lock(mtx);
    for (int i = 0; i < done_n; ++i) {
      if (done_fn[i] == kptr && done_dev[i] == dev) return done_val[i];
    }
  }
  if (ensure_smem(kernel, smem_bytes) != cudaSuccess) return sm_count(dev);
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, block_threads, smem_bytes) != cudaSuccess || nb <= 0) {
    nb = 1;
  }
  const int nc = nb * sm_count(dev);
  std::lock_guard<std::mutex> lock(mtx);
  if (done_n < 512) { done_fn[done_n] = kptr; done_dev[done_n] = dev; done_val[done_n] = nc; ++done_n; }
  return nc;
}

template <int R>
inline bool make_map(
    CUtensorMap* out, const void* base,
    const uint64_t (&dims)[R], const uint64_t (&strides_bytes)[R - 1],
    const uint32_t (&box)[R], const char* what,
    CUtensorMapSwizzle swz = CU_TENSOR_MAP_SWIZZLE_128B,
    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
  alignas(64) CUtensorMap m{};
  uint32_t estride[R];
  uint64_t gdim[R], gstr[R > 1 ? R - 1 : 1];
  uint32_t bdim[R];
  for (int i = 0; i < R; ++i) { estride[i] = 1; gdim[i] = dims[i]; bdim[i] = box[i]; }
  for (int i = 0; i < R - 1; ++i) gstr[i] = strides_bytes[i];
  auto fn = tma_encoder();
  if (!fn) {
    fprintf(stderr, "tm_c4_sm90: cuTensorMapEncodeTiled unavailable (%s)\n", what);
    return false;
  }
  CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, R, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
      l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "tm_c4_sm90: cuTensorMapEncodeTiled(%s) failed: %d\n", what, static_cast<int>(r));
    return false;
  }
  *out = m;
  return true;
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

struct PlaneMaps208 {
  CUtensorMap m64;
  CUtensorMap mr16;
  CUtensorMap mc16;
  CUtensorMap mcor;
};

// ---------------------------------------------------------------------------
// SM90A Device PTX Primitives
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t swz128(uint32_t row, uint32_t col_bytes) {
  return ((row << 7) + col_bytes) ^ ((row & 7u) << 4);
}
__device__ __forceinline__ uint32_t swz32(uint32_t row, uint32_t col_bytes) {
  return row * 32u + ((((col_bytes >> 4) ^ ((row >> 2) & 1u)) << 4)) + (col_bytes & 15u);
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
      "TWV3_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TWV3_%=;\n}\n"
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
__device__ __forceinline__ void load_3d_ef(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4, %5}], [%2], pol;\n}\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void store_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N> __device__ __forceinline__ void reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
__device__ __forceinline__ void cp_async_16b(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_16b_z(uint32_t dst, const void* src, bool pred) {
  const uint32_t sb = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sb) : "memory");
}
__device__ __forceinline__ void cp_async_16b_bytes_ef(uint32_t dst, const void* src, uint32_t src_bytes) {
  // Workaround for NVIDIA bug #6132797: ptxas on SM90A can drop createpolicy.fractional.L2::evict_first
  // before hinted non-bulk cp.async, leaving an uninitialized cache descriptor.
  if (src_bytes == 16u) {
    cp_async_16b(dst, src);
    return;
  }
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_16b_z_ef(uint32_t dst, const void* src, bool pred) {
  cp_async_16b_bytes_ef(dst, src, pred ? 16u : 0u);
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void st_g_u4_el(void* dst, uint4 v) {
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
      "st.global.wb.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, pol;\n}\n"
      :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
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
__device__ __forceinline__ uint64_t desc_k32(uint32_t saddr) { return gdesc(saddr, 16u, 256u, 3u); }
__device__ __forceinline__ uint64_t desc_mn32(uint32_t saddr) { return gdesc(saddr, 16u, 256u, 3u); }

#define TMV3_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define TMV3_D16(b) TMV3_D8(b), TMV3_D8(b+8)
#define TMV3_D32(b) TMV3_D16(b), TMV3_D16(b+16)
#define TMV3_D64(b) TMV3_D32(b), TMV3_D32(b+32)
#define TMV3_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define TMV3_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define TMV3_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB, int SD>
__device__ __forceinline__ void mma_ss_n32_c(float (&d)[16], uint64_t a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " TMV3_L16 ", %16, %17, %18, 1, 1, %19, %20;\n"
      : TMV3_D16(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
}
template <int TA, int TB, int SD>
__device__ __forceinline__ void mma_ss_n64_c(float (&d)[32], uint64_t a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TMV3_L32 ", %32, %33, %34, 1, 1, %35, %36;\n"
      : TMV3_D32(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n64(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TMV3_L32 ", %32, %33, p, 1, 1, %35, %36;\n}\n"
      : TMV3_D32(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128(float (&d)[64], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " TMV3_L64 ", %64, %65, p, 1, 1, %67, %68;\n}\n"
      : TMV3_D64(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n16(float (&d)[8], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, %12;\n}\n"
      : TMV3_D8(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n8(float (&d)[4], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, %8;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB, int SD>
__device__ __forceinline__ void mma_rs_n64_c(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TMV3_L32 ", {%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n"
      : TMV3_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(SD), "n"(TB));
}

__device__ __forceinline__ void ldsm_x4(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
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

// Hopper PTX ldmatrix.m8n8.x4.trans lane geometry for 128B-swizzled [K][64 BF16] tiles.
struct WgmmaFragMap {
  int tile_q;    // 8x8 matrix id within x4 (0..3)
  int row_in_8;  // row within 8x8 matrix (0..7)
  int col_bf16;  // BF16 column offset inside warp's 16-column strip of 64 tokens

  __device__ __forceinline__ static WgmmaFragMap init(int warp_id, int lane_id) {
    return {lane_id >> 3, lane_id & 7, (warp_id << 4) | (lane_id & 8)};
  }
  __device__ __forceinline__ uint32_t row_for(int base_row) const {
    return static_cast<uint32_t>(base_row + row_in_8 + ((tile_q & 2) << 2));
  }
  __device__ __forceinline__ uint32_t col_bytes() const {
    return static_cast<uint32_t>(col_bf16 << 1);
  }
  __device__ __forceinline__ uint32_t tile_off(int base_row) const {
    return swz128(row_for(base_row), col_bytes());
  }
};

// Hopper PTX stmatrix.m8n8.x4.trans [32 ch][64 tok] BF16 128B-swizzled staging layout.
// Producer: warp w covers 16 token cols x 32 ch (two 16-ch halves, 2048 B apart).
// Consumer: warp w drains 8 ch (two 4-ch waves) or 16 ch (four 4-ch waves) x 8 uint4 chunks.
struct StmStageMap32x64 {
  uint32_t wr_lo;
  uint32_t wr_hi;
  int rd_chan0;
  int rd_seg;
  uint32_t rd_lo;
  uint32_t rd_hi;

  __device__ __forceinline__ static uint32_t swz_row_seg(int ch, int seg8) {
    return swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(seg8 << 4));
  }
  __device__ __forceinline__ static uint32_t wr_offset(int warp_id, int lane_id) {
    const int sub = lane_id >> 3;
    const int ch_in_16 = ((sub & 2) << 2) | (lane_id & 7);
    const int seg_in_8 = (warp_id << 1) | (sub & 1);
    return swz_row_seg(ch_in_16, seg_in_8);
  }
  __device__ __forceinline__ static StmStageMap32x64 init(int warp_id, int lane_id) {
    const uint32_t w0 = wr_offset(warp_id, lane_id);
    const int c0 = (warp_id << 3) | (lane_id >> 3);
    const int sg = lane_id & 7;
    return {w0, w0 | 2048u, c0, sg, swz_row_seg(c0, sg), swz_row_seg(c0 + 4, sg)};
  }
  __device__ __forceinline__ static int gated_chan(int blk32, int quad, int thr4) {
    return (blk32 << 5) | (quad << 3) | (thr4 << 1);
  }
  __device__ __forceinline__ static uint32_t slot_ring2_u32(uint32_t ring_base, int blk) {
    return ring_base + (static_cast<uint32_t>(blk & 1) << 12);
  }
  __device__ __forceinline__ static uint32_t slot_linear_u32(uint32_t buf_base, int blk) {
    return buf_base + (static_cast<uint32_t>(blk) << 12);
  }
  __device__ __forceinline__ void emit_half(
      uint32_t base_u, int half_idx, uint32_t a, uint32_t b, uint32_t c, uint32_t d) const {
    stsm_x4_t(base_u + wr_lo + (static_cast<uint32_t>(half_idx) << 11), a, b, c, d);
  }
  __device__ __forceinline__ void emit_block(
      uint32_t slot_u, const uint32_t (&quad_pk)[4][2]) const {
    stsm_x4_t(slot_u + wr_lo, quad_pk[0][0], quad_pk[0][1], quad_pk[1][0], quad_pk[1][1]);
    stsm_x4_t(slot_u + wr_hi, quad_pk[2][0], quad_pk[2][1], quad_pk[3][0], quad_pk[3][1]);
  }
  __device__ __forceinline__ uint4 fetch_lo(const uint8_t* slot_ptr) const {
    return *reinterpret_cast<const uint4*>(slot_ptr + rd_lo);
  }
  __device__ __forceinline__ uint4 fetch_hi(const uint8_t* slot_ptr) const {
    return *reinterpret_cast<const uint4*>(slot_ptr + rd_hi);
  }
};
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
__device__ __forceinline__ float apply_drop_f32(float x_bf_val, uint8_t keep, float inv_kr) {
  return keep ? bf16_rn(x_bf_val * inv_kr) : 0.f;
}
__device__ __forceinline__ float rsqrt_approx_f32(float x) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// ---------------------------------------------------------------------------
// Universal RowSpan64Pad: exact unpadded L (e.g. L=195, Ls=200)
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
  __device__ __forceinline__ int j_of(int r) const { return (r < split) ? (j0 + r) : (r - split); }
  __device__ __forceinline__ bool in_L(int r, int L) const {
    const int i = (r < split) ? i0 : (i0 + 1);
    const int j = (r < split) ? (j0 + r) : (r - split);
    return (i < L) && (j < L);
  }
  __device__ __forceinline__ int z_idx(int r, int L) const {
    const int i = (r < split) ? i0 : (i0 + 1);
    const int j = (r < split) ? (j0 + r) : (r - split);
    return i * L + j;
  }
  __device__ __forceinline__ bool live(int r, int L, const uint8_t* __restrict__ mask_u8) const {
    const bool first = (r < split);
    const int i = first ? i0 : (i0 + 1);
    const int j = first ? (j0 + r) : (r - split);
    if (i >= L || j >= L) return false;
    if (!has_m) return true;
    return (first ? mi0 : mi1) && (__ldg(mask_u8 + j) != 0);
  }
};

template <int NTHR, bool EVICT_FIRST = false>
__device__ __forceinline__ void load_64x128_pad_cp(
    uint32_t s_dst, const bf* __restrict__ src, const RowSpan64Pad& sp, int L,
    const uint8_t* __restrict__ mask_u8, int tid) {
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4, c8 = idx & 15;
    const bool ok = sp.live(r, L, mask_u8);
    const void* gp = src + static_cast<long>(ok ? sp.z_idx(r, L) : 0) * C + c8 * 8;
    const uint32_t dp = s_dst + static_cast<uint32_t>((c8 >> 3) * 8192) +
                        swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
    if constexpr (EVICT_FIRST) cp_async_16b_z_ef(dp, gp, ok);
    else cp_async_16b_z(dp, gp, ok);
  }
}

template <int NTHR, bool EVICT_FIRST = false>
__device__ __forceinline__ void load_tri_128x64_pad_cp(
    uint32_t s_dst, const bf* __restrict__ tri, int tp0, int Ts_i, int tid) {
#pragma unroll 1
  for (int idx = tid; idx < 128 * 8; idx += NTHR) {
    const int ch = idx >> 3, g = idx & 7, tp = tp0 + g * 8;
    const bool ok = (tp < Ts_i);
    const void* gp = tri + static_cast<long>(ch) * Ts_i + (ok ? tp : 0);
    const uint32_t dp = s_dst + swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(g) * 16u);
    if constexpr (EVICT_FIRST) cp_async_16b_z_ef(dp, gp, ok);
    else cp_async_16b_z(dp, gp, ok);
  }
}

template <int NTHR, bool EVICT_LAST = false, bool EVICT_FIRST = false>
__device__ __forceinline__ void store_64x128_pad_swz(
    bf* __restrict__ dst, const uint8_t* s_p0, const uint8_t* s_p1,
    const RowSpan64Pad& sp, int L, int tid) {
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4, c8 = idx & 15;
    if (sp.in_L(r, L)) {
      const uint8_t* sp_p = (c8 < 8) ? s_p0 : s_p1;
      const uint4 v = *reinterpret_cast<const uint4*>(
          sp_p + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u));
      void* gp = dst + static_cast<long>(sp.z_idx(r, L)) * C + c8 * 8;
      if constexpr (EVICT_LAST) st_g_u4_el(gp, v);
      else if constexpr (EVICT_FIRST) st_g_u4_ef(gp, v);
      else *reinterpret_cast<uint4*>(gp) = v;
    }
  }
}

template <int NTHR>
__device__ __forceinline__ void load_w128_cp(uint32_t s_dst, const bf* __restrict__ w, int tid) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
#pragma unroll 1
  for (int idx = tid; idx < 128 * 16; idx += NTHR) {
    const int n = idx >> 4, c8 = idx & 15;
    const uint32_t dp = s_dst + static_cast<uint32_t>((c8 >> 3) * 16384 + (n >> 6) * 8192) +
                        swz128(static_cast<uint32_t>(n & 63), static_cast<uint32_t>(c8 & 7) * 16u);
    cp_async_16b(dp, w4 + n * 16 + c8);
  }
}

template <int NTHR>
__device__ __forceinline__ void load_w1_b64_cp(uint32_t s_dst, const bf* __restrict__ w1, int bp, int tid) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w1 + static_cast<long>(bp * 64) * C);
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4, c8 = idx & 15;
    const uint32_t dp = s_dst + static_cast<uint32_t>((c8 >> 3) * 8192) +
                        swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
    cp_async_16b(dp, w4 + r * 16 + c8);
  }
}

template <int NTHR>
__device__ __forceinline__ void load_w1_b64_gp_split_cp(uint32_t s_dst, const bf* __restrict__ w1, int bp, int tid) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w1 + static_cast<long>(bp * 64) * C);
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4, c8 = idx & 15;
    const uint32_t dp = s_dst + static_cast<uint32_t>((r >> 5) * 8192 + (c8 >> 3) * 4096) +
                        swz128(static_cast<uint32_t>(r & 31), static_cast<uint32_t>(c8 & 7) * 16u);
    cp_async_16b(dp, w4 + r * 16 + c8);
  }
}

// W11-7 Design A2: Half-panel loader (is_proj=0: gate rows 0..31 -> s_dst[0..8K);
// is_proj=1: proj rows 32..63 -> s_dst[0..8K)) so 4/SM B7 can release & refill
// the gate half immediately after wg_wait<1>() while proj MMA runs!
template <int NTHR, int IS_PROJ>
__device__ __forceinline__ void load_w1_b64_half_cp(uint32_t s_dst, const bf* __restrict__ w1, int bp, int tid) {
  const uint4* w4 = reinterpret_cast<const uint4*>(w1 + static_cast<long>(bp * 64 + IS_PROJ * 32) * C);
#pragma unroll 1
  for (int idx = tid; idx < 32 * 16; idx += NTHR) {
    const int r = idx >> 4, c8 = idx & 15;
    const uint32_t dp = s_dst + static_cast<uint32_t>((c8 >> 3) * 4096) +
                        swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
    cp_async_16b(dp, w4 + r * 16 + c8);
  }
}

// ---------------------------------------------------------------------------
// LayerNorm & Epilogue Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ln_row_64_swz(
    const uint8_t* src0, const uint8_t* src1, uint8_t* dst0, uint8_t* dst1,
    int row_lo, int row_hi, int t4, bool ok_lo, bool ok_hi,
    const float* __restrict__ gamma, const float* __restrict__ beta, float eps,
    bool do_write = true) {
  constexpr float invC = 1.f / 128.f;
  float s_lo = 0.f, s_hi = 0.f, q_lo = 0.f, q_hi = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint8_t* px = h ? src1 : src0;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t4;
      const uint4 a = *reinterpret_cast<const uint4*>(px + swz128(row_lo, c8 * 16));
      const uint4 b = *reinterpret_cast<const uint4*>(px + swz128(row_hi, c8 * 16));
      const uint32_t pa[4] = {a.x, a.y, a.z, a.w};
      const uint32_t pb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 va = bf2f(pa[q]), vb = bf2f(pb[q]);
        s_lo += va.x + va.y; s_hi += vb.x + vb.y;
        q_lo = fmaf(va.x, va.x, fmaf(va.y, va.y, q_lo));
        q_hi = fmaf(vb.x, vb.x, fmaf(vb.y, vb.y, q_hi));
      }
    }
  }
  const float qs_lo = quad_sum(s_lo), qs_hi = quad_sum(s_hi);
  const float qq_lo = quad_sum(q_lo), qq_hi = quad_sum(q_hi);
  const float mu_lo = ok_lo ? (qs_lo * invC) : 0.f;
  const float mu_hi = ok_hi ? (qs_hi * invC) : 0.f;
  float v_lo = ok_lo ? fmaf(qq_lo, invC, -(mu_lo * mu_lo)) : 0.f;
  float v_hi = ok_hi ? fmaf(qq_hi, invC, -(mu_hi * mu_hi)) : 0.f;
  if (__any_sync(0xffffffffu, (ok_lo && v_lo < 0.01f * mu_lo * mu_lo) || (ok_hi && v_hi < 0.01f * mu_hi * mu_hi))) {
    float fv_lo = 0.f, fv_hi = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint8_t* px = h ? src1 : src0;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c8 = u * 4 + t4;
        const uint4 a = *reinterpret_cast<const uint4*>(px + swz128(row_lo, c8 * 16));
        const uint4 b = *reinterpret_cast<const uint4*>(px + swz128(row_hi, c8 * 16));
        const uint32_t pa[4] = {a.x, a.y, a.z, a.w};
        const uint32_t pb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 va = bf2f(pa[q]), vb = bf2f(pb[q]);
          const float dl0 = va.x - mu_lo, dl1 = va.y - mu_lo;
          const float dh0 = vb.x - mu_hi, dh1 = vb.y - mu_hi;
          fv_lo = fmaf(dl0, dl0, fmaf(dl1, dl1, fv_lo));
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
  const float4* g4 = reinterpret_cast<const float4*>(gamma);
  const float4* b4 = reinterpret_cast<const float4*>(beta);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint8_t* ps = h ? src1 : src0;
    uint8_t* pd = h ? dst1 : dst0;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t4, cg = h * 8 + c8;
      const uint4 a = *reinterpret_cast<const uint4*>(ps + swz128(row_lo, c8 * 16));
      const uint4 b = *reinterpret_cast<const uint4*>(ps + swz128(row_hi, c8 * 16));
      const uint32_t pa[4] = {a.x, a.y, a.z, a.w};
      const uint32_t pb[4] = {b.x, b.y, b.z, b.w};
      const float4 gv0 = __ldg(g4 + cg * 2 + 0), gv1 = __ldg(g4 + cg * 2 + 1);
      const float4 bv0 = __ldg(b4 + cg * 2 + 0), bv1 = __ldg(b4 + cg * 2 + 1);
      const float sv[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
      const float ov[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
      uint32_t ol[4], oh[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 va = bf2f(pa[q]), vb = bf2f(pb[q]);
        ol[q] = ok_lo ? pack2(fmaf((va.x - mu_lo) * rs_lo, sv[2 * q], ov[2 * q]),
                              fmaf((va.y - mu_lo) * rs_lo, sv[2 * q + 1], ov[2 * q + 1])) : 0u;
        oh[q] = ok_hi ? pack2(fmaf((vb.x - mu_hi) * rs_hi, sv[2 * q], ov[2 * q]),
                              fmaf((vb.y - mu_hi) * rs_hi, sv[2 * q + 1], ov[2 * q + 1])) : 0u;
      }
      if (do_write) {
        *reinterpret_cast<uint4*>(pd + swz128(row_lo, c8 * 16)) = make_uint4(ol[0], ol[1], ol[2], ol[3]);
        *reinterpret_cast<uint4*>(pd + swz128(row_hi, c8 * 16)) = make_uint4(oh[0], oh[1], oh[2], oh[3]);
      }
    }
  }
}

template <bool INPLACE>
__device__ __forceinline__ void ln_tri_64_to_row(
    uint32_t sTri, uint32_t sOut,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    int wiw, int lane, float eps_out, bool okA, bool okB,
    float (&mu_out)[2], float (&rs_out)[2], int sync_id = 1) {
  constexpr float invC = 1.f / 128.f;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int t4 = lane & 3;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t fk[4];
    ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
    const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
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
  if (__any_sync(0xffffffffu, (okA && v0 < 0.01f * mu0 * mu0) || (okB && v1 < 0.01f * mu1 * mu1))) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t fk[4];
      ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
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
  mu_out[0] = mu0; mu_out[1] = mu1;
  rs_out[0] = r0; rs_out[1] = r1;
  if constexpr (INPLACE) {
    uint32_t tmp[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4_t(sTri + fm.tile_off(kb << 4), tmp[kb]);
      const int k0 = 16 * kb + 2 * t4;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(go + k0));
      const float2 c0 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(go + k0 + 8));
      const float2 c1 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0 + 8));
      const float2 a0 = bf2f(tmp[kb][0]), b0 = bf2f(tmp[kb][1]);
      const float2 a1 = bf2f(tmp[kb][2]), b1 = bf2f(tmp[kb][3]);
      tmp[kb][0] = okA ? pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y)) : 0u;
      tmp[kb][1] = okB ? pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y)) : 0u;
      tmp[kb][2] = okA ? pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y)) : 0u;
      tmp[kb][3] = okB ? pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y)) : 0u;
    }
    named_sync(sync_id, 128);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      stsm_x4(sOut + (kb >> 2) * 8192 + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
              tmp[kb][0], tmp[kb][1], tmp[kb][2], tmp[kb][3]);
    }
  } else {
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t fk[4];
      ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
      const int k0 = 16 * kb + 2 * t4;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(go + k0));
      const float2 c0 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(go + k0 + 8));
      const float2 c1 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0 + 8));
      const float2 a0 = bf2f(fk[0]), b0 = bf2f(fk[1]);
      const float2 a1 = bf2f(fk[2]), b1 = bf2f(fk[3]);
      stsm_x4(sOut + (kb >> 2) * 8192 + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
              okA ? pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y)) : 0u,
              okB ? pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y)) : 0u,
              okA ? pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y)) : 0u,
              okB ? pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y)) : 0u);
    }
  }
}

__device__ __forceinline__ void ln_tri_stats_only(
    uint32_t sTri, int wiw, int lane, float eps_out, bool okA, bool okB,
    float (&mu_out)[2], float (&rs_out)[2]) {
  constexpr float invC = 1.f / 128.f;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t fk[4];
    ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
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
  if (__any_sync(0xffffffffu, (okA && v0 < 0.01f * mu0 * mu0) || (okB && v1 < 0.01f * mu1 * mu1))) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t fk[4];
      ldsm_x4_t(sTri + fm.tile_off(kb << 4), fk);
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

// B1 LN_out_bwd (2 WGs, nh=0,1) -> writes dt[128, L, Ls]!
__device__ __forceinline__ void b1_ln_out_bwd_write_dt_2wg(
    float (&dn)[32], uint32_t sTri, uint32_t sBuf, uint8_t* pBuf,
    const float* __restrict__ go, const float (&mu_o)[2], const float (&rs_o)[2],
    bf* __restrict__ dt_out, int Ts_i, const RowSpan64Pad& sp,
    bool okA, bool okB, int nh, int wiw, int lane, int sync_id, int out_sync_id) {
  const int t4 = lane & 3;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int Tt = (wiw << 5) + lane;
  const int oth = nh ^ 1;
  float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int ch_base = nh * 64 + 16 * kb;
    uint32_t tk[4];
    ldsm_x4_t(sTri + fm.tile_off(ch_base), tk);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 2 * kb + (e >> 1), hf = e & 1, ch = nh * 64 + 8 * i + 2 * t4;
      const float2 gm = __ldg(reinterpret_cast<const float2*>(go + ch));
      const float2 tv = (hf ? okB : okA) ? bf2f(tk[e]) : make_float2(0.f, 0.f);
      const float x0 = (tv.x - mu_o[hf]) * rs_o[hf], x1 = (tv.y - mu_o[hf]) * rs_o[hf];
      const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
      dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
      m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
    }
  }
  named_sync(sync_id, 256);
  float* s_red = reinterpret_cast<float*>(pBuf);
  s_red[nh * 512 + Tt * 4 + 0] = m1[0]; s_red[nh * 512 + Tt * 4 + 1] = m1[1];
  s_red[nh * 512 + Tt * 4 + 2] = m2[0]; s_red[nh * 512 + Tt * 4 + 3] = m2[1];
  named_sync(sync_id, 256);
  const float c1[2] = {quad_sum(m1[0] + s_red[oth * 512 + Tt * 4 + 0]) * (1.f / 128.f),
                       quad_sum(m1[1] + s_red[oth * 512 + Tt * 4 + 1]) * (1.f / 128.f)};
  const float c2[2] = {quad_sum(m2[0] + s_red[oth * 512 + Tt * 4 + 2]) * (1.f / 128.f),
                       quad_sum(m2[1] + s_red[oth * 512 + Tt * 4 + 3]) * (1.f / 128.f)};
  named_sync(sync_id, 256);
  const StmStageMap32x64 smap = StmStageMap32x64::init(wiw, lane);
  const uint32_t my_stg = sBuf + static_cast<uint32_t>(nh * 8192);
  uint8_t* my_stg_p = pBuf + static_cast<uint32_t>(nh * 8192);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int ch_base = nh * 64 + 16 * kb;
    uint32_t tk[4];
    ldsm_x4_t(sTri + fm.tile_off(ch_base), tk);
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
    smap.emit_half(my_stg, kb, pk[0], pk[1], pk[2], pk[3]);
  }
  named_sync(out_sync_id + nh, 128);
  const int tp = sp.tp0 + (smap.rd_seg << 3);
  if (tp < Ts_i) {
    const int base_ch = (wiw << 4) | (lane >> 3);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int ch = base_ch + (q << 2);
      st_g_u4_el(dt_out + static_cast<long>((nh << 6) + ch) * Ts_i + tp,
                 *reinterpret_cast<const uint4*>(my_stg_p + StmStageMap32x64::swz_row_seg(ch, smap.rd_seg)));
    }
  }
}

#endif  // __CUDA_ARCH__ == 900

// ===========================================================================
// 5. B7-BM64-1WG: 1 WG (128 thr), 4 CTAs/SM = 528 CTAs (50% smaller WG tail!)
//    SMEM: sX(16K) + sXLN(16K) + sW(16K, 1-stage!) + sD(8K, 2-stage) = 57,344 B x 4 = 229,376 B!
// ===========================================================================
namespace b7_bm64 {
constexpr int BT = 64, NTHR = 128;
constexpr int SMEM_X = BT * C * 2;          // 16,384 B
constexpr int SMEM_XLN = BT * C * 2;        // 16,384 B
constexpr int SMEM_W = 64 * C * 2;          // 16,384 B
constexpr int SMEM_D = 2 * 32 * BT * 2;     //  8,192 B (2 stages x [32, 64])
constexpr int SMEM = SMEM_X + SMEM_XLN + SMEM_W + SMEM_D;  // 57,344 B x 4 = 229,376 B!
static_assert(SMEM * 4 <= kMaxSmem, "b7_bm64 fits 4 CTAs/SM");
}  // namespace b7_bm64

template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(b7_bm64::NTHR, 4)
tm_v3_b7_bm64_1wg(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg,
    const bf* __restrict__ dl, const bf* __restrict__ dr,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ w1,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias, const float* __restrict__ bp_bias,
    bf* __restrict__ dx_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b7_bm64;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base, sXLN = sX + SMEM_X, sW = sXLN + SMEM_XLN, sD = sW + SMEM_W;
  uint8_t* x_p = raw + (sX - base);
  uint8_t* xln_p = raw + (sXLN - base);
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  tc2::trunk::l2_pdl::pdl_wait();

  auto load_d_b64 = [&](uint32_t dst, int b, int tp_base) {
    const bf* src_p = (b < 4) ? dl : dr;
    const int ch_base = (b & 3) * 32;
#pragma unroll 1
    for (int idx = tid; idx < 32 * 8; idx += NTHR) {
      const int ch = idx >> 3, g = idx & 7, tp = tp_base + g * 8;
      const bool ok = (tp < Ts_i);
      cp_async_16b_z_ef(dst + swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(g) * 16u),
                        src_p + static_cast<long>(ch_base + ch) * Ts_i + (ok ? tp : 0), ok);
    }
  };
  auto gemm1_n32 = [&](float (&ac)[16], uint32_t wb) {
    mma_ss_n32_c<0, 0, 0>(ac, desc_k128(sXLN), desc_k128(wb));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 32u), desc_k128(wb + 32u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 64u), desc_k128(wb + 64u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 96u), desc_k128(wb + 96u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8192u), desc_k128(wb + 4096u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8224u), desc_k128(wb + 4128u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8256u), desc_k128(wb + 4160u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8288u), desc_k128(wb + 4192u));
  };

#pragma unroll 1
  for (int tile = static_cast<int>(blockIdx.x); tile < nchunks_64; tile += static_cast<int>(gridDim.x)) {
    const int tp_base = tile * BT;
    const RowSpan64Pad sp = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
    const bool okA = sp.live(rl, L, mask_u8);
    const bool okB = sp.live(rh, L, mask_u8);

    load_64x128_pad_cp<NTHR, false>(sX, z_in, sp, L, mask_u8, tid);
    load_d_b64(sD, 0, tp_base);
    load_w1_b64_gp_split_cp<NTHR>(sW, w1, 0, tid);
    cp_commit(); cp_wait<0>(); fence_proxy_async(); named_sync(1, 128);

    ln_row_64_swz(x_p, x_p + BT * 128, xln_p, xln_p + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
    fence_proxy_async(); named_sync(1, 128);

    float dxn0[32], dxn1[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) { dxn0[i] = 0.f; dxn1[i] = 0.f; }

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      const int sl = b & 1;
      const uint32_t d_cur = sD + static_cast<uint32_t>(sl * 4096);
      const int ch_base = (b & 3) * 32;
      if (b + 1 < 8) {
        load_d_b64(sD + static_cast<uint32_t>((sl ^ 1) * 4096), b + 1, tp_base);
        cp_commit();
      }
      float gf[16], pf[16];
      {
        wg_fence(); gemm1_n32(gf, sW); wg_commit(); wg_wait<0>(); fence_regs(gf);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ch = b * 32 + 8 * j + 2 * t4;
          const float2 gv_b = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
          gf[4 * j + 0] = okA ? sigmoid_f32(gf[4 * j + 0] + gv_b.x) : 0.f;
          gf[4 * j + 1] = okA ? sigmoid_f32(gf[4 * j + 1] + gv_b.y) : 0.f;
          gf[4 * j + 2] = okB ? sigmoid_f32(gf[4 * j + 2] + gv_b.x) : 0.f;
          gf[4 * j + 3] = okB ? sigmoid_f32(gf[4 * j + 3] + gv_b.y) : 0.f;
        }
      }
      {
        wg_fence(); gemm1_n32(pf, sW + 8192u); wg_commit(); wg_wait<0>(); fence_regs(pf);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ch = b * 32 + 8 * j + 2 * t4;
          const float2 pv_b = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + ch)) : make_float2(0.f, 0.f);
          pf[4 * j + 0] = okA ? (pf[4 * j + 0] + pv_b.x) : 0.f;
          pf[4 * j + 1] = okA ? (pf[4 * j + 1] + pv_b.y) : 0.f;
          pf[4 * j + 2] = okB ? (pf[4 * j + 2] + pv_b.x) : 0.f;
          pf[4 * j + 3] = okB ? (pf[4 * j + 3] + pv_b.y) : 0.f;
        }
      }
      {
        uint32_t dg_a[2][4], dp_a[2][4];
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          uint32_t d_in[4];
          ldsm_x4_t(d_cur + fm.tile_off(kt << 4), d_in);
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int j = kt * 2 + sub;
            const float2 da = okA ? bf2f(d_in[2 * sub + 0]) : make_float2(0.f, 0.f);
            const float ga0 = gf[4 * j + 0], ga1 = gf[4 * j + 1];
            const float pa0 = pf[4 * j + 0], pa1 = pf[4 * j + 1];
            dg_a[kt][2 * sub + 0] = okA ? pack2(da.x * pa0 * ga0 * (1.f - ga0), da.y * pa1 * ga1 * (1.f - ga1)) : 0u;
            dp_a[kt][2 * sub + 0] = okA ? pack2(da.x * ga0, da.y * ga1) : 0u;
            const float2 db = okB ? bf2f(d_in[2 * sub + 1]) : make_float2(0.f, 0.f);
            const float gb0 = gf[4 * j + 2], gb1 = gf[4 * j + 3];
            const float pb0 = pf[4 * j + 2], pb1 = pf[4 * j + 3];
            dg_a[kt][2 * sub + 1] = okB ? pack2(db.x * pb0 * gb0 * (1.f - gb0), db.y * pb1 * gb1 * (1.f - gb1)) : 0u;
            dp_a[kt][2 * sub + 1] = okB ? pack2(db.x * gb0, db.y * gb1) : 0u;
          }
        }
        wg_fence();
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          const uint32_t koff = static_cast<uint32_t>(kt * 2048);
          mma_rs_n64_c<1, 1>(dxn0, dg_a[kt], desc_mn128(sW + koff));
          mma_rs_n64_c<1, 1>(dxn1, dg_a[kt], desc_mn128(sW + 4096u + koff));
        }
        wg_commit();
        wg_fence();
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          const uint32_t koff = static_cast<uint32_t>(kt * 2048);
          mma_rs_n64_c<1, 1>(dxn0, dp_a[kt], desc_mn128(sW + 8192u + koff));
          mma_rs_n64_c<1, 1>(dxn1, dp_a[kt], desc_mn128(sW + 12288u + koff));
        }
        wg_commit();
      }
      wg_wait<0>();
      if (b + 1 < 8) {
        load_w1_b64_gp_split_cp<NTHR>(sW, w1, b + 1, tid);
        cp_commit(); cp_wait<0>(); fence_proxy_async(); named_sync(1, 128);
      }
    }

    if (dxg != nullptr) load_64x128_pad_cp<NTHR, true>(sXLN, dxg, sp, L, mask_u8, tid);
    if constexpr (ADD_RES) load_64x128_pad_cp<NTHR, true>(sW, dy, sp, L, mask_u8, tid);
    if (dxg != nullptr || ADD_RES) { cp_commit(); cp_wait<0>(); fence_proxy_async(); named_sync(1, 128); }
    fence_regs(dxn0); fence_regs(dxn1);
    if (dxg != nullptr) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        float (&dn)[32] = p ? dxn1 : dxn0;
        const uint32_t xln_p = sXLN + static_cast<uint32_t>(p * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t gk[4];
          ldsm_x4(xln_p + swz128(lrow, (2 * kq + lcol8) * 16), gk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = 2 * kq + (e >> 1), hf = e & 1;
            if (hf ? okB : okA) {
              const float2 gv = bf2f(gk[e]);
              dn[4 * i + 2 * hf] += gv.x; dn[4 * i + 2 * hf + 1] += gv.y;
            }
          }
        }
      }
    }
    constexpr float invC = 1.f / 128.f;
    float sx[2] = {0.f, 0.f}, qx[2] = {0.f, 0.f};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const uint32_t xp = sX + static_cast<uint32_t>(p * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4];
        ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hf = e & 1;
          if (hf ? okB : okA) {
            const float2 v = bf2f(xk[e]);
            sx[hf] += v.x + v.y;
            qx[hf] = fmaf(v.x, v.x, fmaf(v.y, v.y, qx[hf]));
          }
        }
      }
    }
    const float qsx0 = quad_sum(sx[0]), qsx1 = quad_sum(sx[1]);
    const float qqx0 = quad_sum(qx[0]), qqx1 = quad_sum(qx[1]);
    const float mu[2] = {okA ? (qsx0 * invC) : 0.f, okB ? (qsx1 * invC) : 0.f};
    float var[2] = {okA ? fmaf(qqx0, invC, -(mu[0] * mu[0])) : 0.f,
                    okB ? fmaf(qqx1, invC, -(mu[1] * mu[1])) : 0.f};
    if (__syncthreads_or((okA && var[0] < 0.01f * mu[0] * mu[0]) || (okB && var[1] < 0.01f * mu[1] * mu[1]))) {
      float vx[2] = {0.f, 0.f};
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint32_t xp = sX + static_cast<uint32_t>(p * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t xk[4];
          ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hf = e & 1;
            if (hf ? okB : okA) {
              const float2 v = bf2f(xk[e]);
              const float d0 = v.x - mu[hf], d1 = v.y - mu[hf];
              vx[hf] = fmaf(d0, d0, fmaf(d1, d1, vx[hf]));
            }
          }
        }
      }
      const float qv0 = quad_sum(vx[0]), qv1 = quad_sum(vx[1]);
      var[0] = okA ? (qv0 * invC) : 0.f;
      var[1] = okB ? (qv1 * invC) : 0.f;
    }
    const float rs[2] = {okA ? rsqrt_approx_f32(fmaxf(var[0], 0.f) + eps_in) : 0.f,
                         okB ? rsqrt_approx_f32(fmaxf(var[1], 0.f) + eps_in) : 0.f};
    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      float (&dn)[32] = p ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(p * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4];
        ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1, col = p * 64 + 8 * i + 2 * t4;
          const float2 gm = __ldg(reinterpret_cast<const float2*>(gi + col));
          const float2 v = (hf ? okB : okA) ? bf2f(xk[e]) : make_float2(0.f, 0.f);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
          dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
          m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
        }
      }
    }
    const float c1[2] = {quad_sum(m1[0]) * invC, quad_sum(m1[1]) * invC};
    const float c2[2] = {quad_sum(m2[0]) * invC, quad_sum(m2[1]) * invC};
    named_sync(1, 128);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      float (&dn)[32] = p ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(p * 8192);
      const uint32_t xln_p = sXLN + static_cast<uint32_t>(p * 8192);
      const uint32_t dy_p = sW + static_cast<uint32_t>(p * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4], yk[4], out4[4];
        const uint32_t off = swz128(lrow, (2 * kq + lcol8) * 16);
        ldsm_x4(xp + off, xk);
        if constexpr (ADD_RES) ldsm_x4(dy_p + off, yk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1;
          if (!(hf ? okB : okA)) { out4[e] = 0u; continue; }
          const float2 v = bf2f(xk[e]);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          const float o0 = rs[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]);
          const float o1 = rs[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]);
          if constexpr (ADD_RES) {
            const float2 rv = bf2f(yk[e]);
            if constexpr (PRESERVE_FP32_RES) out4[e] = pack2(o0 + rv.x, o1 + rv.y);
            else out4[e] = pack2(bf16_rn(o0) + rv.x, bf16_rn(o1) + rv.y);
          } else out4[e] = pack2(o0, o1);
        }
        stsm_x4(xln_p + off, out4[0], out4[1], out4[2], out4[3]);
      }
    }
    named_sync(1, 128);
    if constexpr (!ADD_DZ) {
      store_64x128_pad_swz<128, false, true>(dx_out, xln_p, xln_p + BT * 128, sp, L, tid);
    } else {
#pragma unroll 1
      for (int ix = tid; ix < 64 * 16; ix += 128) {
        const int r = ix >> 4, cg = ix & 15;
        if (sp.in_L(r, L)) {
          uint4* dst = reinterpret_cast<uint4*>(dx_out + static_cast<long>(sp.z_idx(r, L)) * C + cg * 8);
          if (!sp.live(r, L, mask_u8)) st_g_u4_ef(dst, make_uint4(0u, 0u, 0u, 0u));
          else {
            const uint4 pv = *dst;
            const uint8_t* sp_p = (cg < 8) ? xln_p : (xln_p + BT * 128);
            const uint4 nv = *reinterpret_cast<const uint4*>(
                sp_p + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(cg & 7) * 16u));
            st_g_u4_ef(dst, make_uint4(add_bf16x2(pv.x, nv.x), add_bf16x2(pv.y, nv.y),
                                       add_bf16x2(pv.z, nv.z), add_bf16x2(pv.w, nv.w)));
          }
        }
      }
    }
    named_sync(1, 128);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ===========================================================================
// 6. Contractions: ctr192 (+FAST VECTORIZED FRINGE for L=193..196!), ctr208, contract128
// ===========================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
__device__ __forceinline__ void init_mask_256(
    uint32_t* s_m, int L, const uint8_t* __restrict__ mask_u8, int tid) {
  if (tid < 32) {
    uint32_t has_dead = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool in_b = (idx < L);
      const bool ok = in_b && (!mask_u8 || (__ldg(mask_u8 + idx) != 0));
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
      if (m != v) has_dead = 1u;
      if (tid == 0) s_m[i] = m;
    }
    if (tid == 0) s_m[8] = has_dead;
  }
}
__device__ __forceinline__ void sanitize_strip_swz128(
    uint8_t* strip_sm, int rows, int s, const uint32_t* s_m, int t_cons) {
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int idx = t_cons; idx < rows * 8; idx += 384) {
    const int r = idx >> 3, cg = idx & 7;
    const uint32_t rm = (s_m[r >> 5] >> (r & 31)) & 1u;
    uint4* dst = reinterpret_cast<uint4*>(strip_sm + swz128(r, cg * 16));
    if (rm == 0u) *dst = z;
    else {
      const int c0 = s * 64 + cg * 8;
      const uint32_t cb = (s_m[c0 >> 5] >> (c0 & 31)) & 0xFFu;
      if (cb == 0u) *dst = z;
      else if (cb != 0xFFu) {
        uint4 v = *dst;
        v.x &= ((cb & 1u) ? 0x0000FFFFu : 0u) | ((cb & 2u) ? 0xFFFF0000u : 0u);
        v.y &= ((cb & 4u) ? 0x0000FFFFu : 0u) | ((cb & 8u) ? 0xFFFF0000u : 0u);
        v.z &= ((cb & 16u) ? 0x0000FFFFu : 0u) | ((cb & 32u) ? 0xFFFF0000u : 0u);
        v.w &= ((cb & 64u) ? 0x0000FFFFu : 0u) | ((cb & 128u) ? 0xFFFF0000u : 0u);
        *dst = v;
      }
    }
  }
}
__device__ __forceinline__ void sanitize_tail208(
    uint8_t* tail_sm, const uint32_t* s_m, int t_cons) {
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int idx = t_cons; idx < 208 * 2; idx += 384) {
    const int r = idx >> 1, cg = idx & 1;
    const uint32_t rm = (s_m[r >> 5] >> (r & 31)) & 1u;
    uint4* dst = reinterpret_cast<uint4*>(tail_sm + swz32(r, cg * 16));
    if (rm == 0u) *dst = z;
    else {
      const int c0 = 192 + cg * 8;
      const uint32_t cb = (s_m[c0 >> 5] >> (c0 & 31)) & 0xFFu;
      if (cb == 0u) *dst = z;
      else if (cb != 0xFFu) {
        uint4 v = *dst;
        v.x &= ((cb & 1u) ? 0x0000FFFFu : 0u) | ((cb & 2u) ? 0xFFFF0000u : 0u);
        v.y &= ((cb & 4u) ? 0x0000FFFFu : 0u) | ((cb & 8u) ? 0xFFFF0000u : 0u);
        v.z &= ((cb & 16u) ? 0x0000FFFFu : 0u) | ((cb & 32u) ? 0xFFFF0000u : 0u);
        v.w &= ((cb & 64u) ? 0x0000FFFFu : 0u) | ((cb & 128u) ? 0xFFFF0000u : 0u);
        *dst = v;
      }
    }
  }
}
__device__ __forceinline__ void store_tile64_epi_wg(
    const CUtensorMap* map_out, uint32_t s_epi, const float (&acc)[32],
    int w, int warp, int lane, int m0, int n0, int ch, bool wait_prev) {
  if (wait_prev) {
    if (warp == 0 && lane == 0) bulk_wait_read<0>();
    named_sync(2 + w, 128);
  }
  const int lrow = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    stsm_x4(s_epi + swz128(lrow, (2 * kq + lcol8) * 16),
            pack2(acc[8 * kq + 0], acc[8 * kq + 1]), pack2(acc[8 * kq + 2], acc[8 * kq + 3]),
            pack2(acc[8 * kq + 4], acc[8 * kq + 5]), pack2(acc[8 * kq + 6], acc[8 * kq + 7]));
  }
  fence_proxy_async();
  named_sync(2 + w, 128);
  if (warp == 0 && lane == 0) {
    store_3d(map_out, s_epi, n0, m0, ch);
    bulk_commit();
  }
}
__device__ __forceinline__ void store_tile64_reg(
    bf* dst_ch, int L, int Ls, const float (&acc)[32], int warp, int lane, int m0, int n0) {
  const int g8 = lane >> 2, t4 = lane & 3;
  const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8;
  const int n_blocks = (min(64, L - n0) + 7) >> 3;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < n_blocks) {
      const int c0 = n0 + 8 * i + 2 * t4;
      if (r0 < L) *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r0) * Ls + c0) = pack2(acc[4 * i + 0], acc[4 * i + 1]);
      if (r1 < L) *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r1) * Ls + c0) = pack2(acc[4 * i + 2], acc[4 * i + 3]);
    }
  }
}
__device__ __forceinline__ void store_fringe_pair_safe(
    bf* dst, int L, int Ls, int r0, int r1, int c0, float f0, float f1, float f2, float f3) {
  if (c0 + 1 < L) {
    *reinterpret_cast<uint32_t*>(dst + static_cast<long>(r0) * Ls + c0) = pack2(f0, f1);
    *reinterpret_cast<uint32_t*>(dst + static_cast<long>(r1) * Ls + c0) = pack2(f2, f3);
  } else if (c0 < L) {
    dst[static_cast<long>(r0) * Ls + c0] = __float2bfloat16_rn(f0);
    dst[static_cast<long>(r1) * Ls + c0] = __float2bfloat16_rn(f2);
  }
}
__device__ __forceinline__ void store_fringe_b_safe(
    bf* dst, int L, int Ls, int n0, int n1, int mr0, float f0, float f1, float f2, float f3) {
  if (mr0 < L) {
    dst[static_cast<long>(mr0) * Ls + n0] = __float2bfloat16_rn(f0);
    dst[static_cast<long>(mr0) * Ls + n1] = __float2bfloat16_rn(f2);
  }
  if (mr0 + 1 < L) {
    dst[static_cast<long>(mr0 + 1) * Ls + n0] = __float2bfloat16_rn(f1);
    dst[static_cast<long>(mr0 + 1) * Ls + n1] = __float2bfloat16_rn(f3);
  }
}

// Fast vectorized fringe loader for ctr192+FRINGE (L=193..196, F <= 4)!
// Row fringe: coalesced uint4 loads! Col fringe: single __ldg per element!
__device__ __forceinline__ void load_fr192_fast(
    bf* r_fr, bf* c_fr, const bf* __restrict__ src_ch, int L, int Ls,
    const uint32_t* s_m, bool sanitize, int t_cons) {
  const int F = L - 192;
  const int Ls8 = min(Ls >> 3, 25);  // r_fr stride is 200 bf16 (25 x 8)
  // Row fringe [F, Ls]: coalesced uint4 copies!
  for (int idx = t_cons; idx < F * Ls8; idx += 384) {
    const int f = idx / Ls8, g = idx - f * Ls8, c = g * 8, r = 192 + f;
    uint4 v = __ldg(reinterpret_cast<const uint4*>(src_ch + static_cast<long>(r) * Ls + c));
    if (sanitize) {
      if (!((s_m[r >> 5] >> (r & 31)) & 1u)) v = make_uint4(0u, 0u, 0u, 0u);
      else {
        const uint32_t cb = (s_m[c >> 5] >> (c & 31)) & 0xFFu;
        v.x &= ((cb & 1u) ? 0x0000FFFFu : 0u) | ((cb & 2u) ? 0xFFFF0000u : 0u);
        v.y &= ((cb & 4u) ? 0x0000FFFFu : 0u) | ((cb & 8u) ? 0xFFFF0000u : 0u);
        v.z &= ((cb & 16u) ? 0x0000FFFFu : 0u) | ((cb & 32u) ? 0xFFFF0000u : 0u);
        v.w &= ((cb & 64u) ? 0x0000FFFFu : 0u) | ((cb & 128u) ? 0xFFFF0000u : 0u);
      }
    }
    *reinterpret_cast<uint4*>(r_fr + f * 200 + c) = v;
  }
  // Col fringe [F, 192]: each row 192..L-1 fits in 1 uint4 per row (8 bytes <= 16 bytes)!
  for (int idx = t_cons; idx < 192; idx += 384) {
    const bool ok_r = !sanitize || ((s_m[idx >> 5] >> (idx & 31)) & 1u);
    const bf* gp = src_ch + static_cast<long>(idx) * Ls + 192;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      if (f < F) {
        const bool ok = ok_r && (!sanitize || ((s_m[(192 + f) >> 5] >> ((192 + f) & 31)) & 1u));
        c_fr[f * 192 + idx] = ok ? __ldg(gp + f) : __float2bfloat16_rn(0.f);
      }
    }
  }
}

template <int TA, int TB>
__device__ __forceinline__ void fr192_add_k_tail(
    float (&acc)[32], const bf* a_rfr, const bf* a_cfr, const bf* b_rfr, const bf* b_cfr,
    int F, int m0, int n0, int warp, int lane) {
  const int g8 = lane >> 2, t4 = lane & 3;
  const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8;
  const bf* A_src = (TA == 0) ? a_cfr : a_rfr;
  const bf* B_src = (TB == 0) ? b_cfr : b_rfr;
  const int A_str = (TA == 0) ? 192 : 200;
  const int B_str = (TB == 0) ? 192 : 200;
#pragma unroll
  for (int f = 0; f < 4; ++f) {
    if (f < F) {
      const float a0 = __bfloat162float(A_src[f * A_str + r0]);
      const float a1 = __bfloat162float(A_src[f * A_str + r1]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = n0 + 8 * i + 2 * t4;
        const float2 bv = bf2f(*reinterpret_cast<const uint32_t*>(B_src + f * B_str + c0));
        acc[4 * i + 0] = fmaf(a0, bv.x, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(a0, bv.y, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(a1, bv.x, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(a1, bv.y, acc[4 * i + 3]);
      }
    }
  }
}

// Fast 1-pass-per-column edge dot product: each of the 384 consumer threads handles 1 column/row
// (t_cons < 192 -> top edge n=t_cons; t_cons >= 192 -> right edge m=t_cons-192) across ALL f=0..F-1
// simultaneously -> reads SMEM ONCE instead of Fx (3x-4x fewer SMEM loads!).
template <int TA, int TB, bool A_SPLIT, bool B_SPLIT>
__device__ __forceinline__ void fr192_edges_fast(
    bf* dst_ch, int L, int Ls,
    const uint8_t* pA0, const uint8_t* pA2,
    const uint8_t* pB0, const uint8_t* pB2,
    const bf* a_rfr, const bf* a_cfr, const bf* b_rfr, const bf* b_cfr,
    int t_cons) {
  constexpr int STRIP = 192 * 128;
  const int F = L - 192;
  const bf* A_m_fr = (TA == 0) ? a_rfr : a_cfr;
  const int A_m_str = (TA == 0) ? 200 : 192;
  const bf* A_k_fr = (TA == 0) ? a_cfr : a_rfr;
  const int A_k_str = (TA == 0) ? 192 : 200;
  const bf* B_n_fr = (TB == 0) ? b_rfr : b_cfr;
  const int B_n_str = (TB == 0) ? 200 : 192;
  const bf* B_k_fr = (TB == 0) ? b_cfr : b_rfr;
  const int B_k_str = (TB == 0) ? 192 : 200;

  const bool is_top = (t_cons < 192);
  const int idx = is_top ? t_cons : (t_cons - 192);
  const bf* fr_base_p = is_top ? A_m_fr : B_n_fr;
  const int fr_str = is_top ? A_m_str : B_n_str;
  const bf* kfr_base_p = is_top ? B_k_fr : A_k_fr;
  const int kfr_str = is_top ? B_k_str : A_k_str;
  const uint8_t* sm0 = is_top ? pB0 : pA0;
  const uint8_t* sm2 = is_top ? pB2 : pA2;
  const int tr_sm = is_top ? TB : TA;
  const bool split_sm = is_top ? B_SPLIT : A_SPLIT;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  if (tr_sm == 0) {
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      const uint8_t* sp = (split_sm && s == 2) ? sm2 : (sm0 + s * STRIP);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const uint4 vs = *reinterpret_cast<const uint4*>(sp + swz128(idx, static_cast<uint32_t>(g * 16)));
        const float2 s0 = bf2f(vs.x), s1 = bf2f(vs.y), s2 = bf2f(vs.z), s3 = bf2f(vs.w);
        const int k0 = s * 64 + g * 8;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
          if (f < F) {
            const uint4 vr = *reinterpret_cast<const uint4*>(fr_base_p + f * fr_str + k0);
            const float2 r0 = bf2f(vr.x), r1 = bf2f(vr.y), r2 = bf2f(vr.z), r3 = bf2f(vr.w);
            acc[f] = fmaf(r0.x, s0.x, fmaf(r0.y, s0.y, fmaf(r1.x, s1.x, fmaf(r1.y, s1.y,
                     fmaf(r2.x, s2.x, fmaf(r2.y, s2.y, fmaf(r3.x, s3.x, fmaf(r3.y, s3.y, acc[f]))))))));
          }
        }
      }
    }
  } else {
    const uint8_t* sp = (split_sm && (idx >= 128)) ? sm2 : (sm0 + (idx >> 6) * STRIP);
    const uint32_t cb = static_cast<uint32_t>(idx & 63) * 2u;
#pragma unroll
    for (int k = 0; k < 192; k += 4) {
      const float s0 = __bfloat162float(*reinterpret_cast<const bf*>(sp + swz128(k + 0, cb)));
      const float s1 = __bfloat162float(*reinterpret_cast<const bf*>(sp + swz128(k + 1, cb)));
      const float s2 = __bfloat162float(*reinterpret_cast<const bf*>(sp + swz128(k + 2, cb)));
      const float s3 = __bfloat162float(*reinterpret_cast<const bf*>(sp + swz128(k + 3, cb)));
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        if (f < F) {
          const uint2 vr = *reinterpret_cast<const uint2*>(fr_base_p + f * fr_str + k);
          const float2 r0 = bf2f(vr.x), r1 = bf2f(vr.y);
          acc[f] = fmaf(r0.x, s0, fmaf(r0.y, s1, fmaf(r1.x, s2, fmaf(r1.y, s3, acc[f]))));
        }
      }
    }
  }
#pragma unroll
  for (int f = 0; f < 4; ++f) {
    if (f < F) {
      float sum = acc[f];
#pragma unroll
      for (int fk = 0; fk < 4; ++fk) {
        if (fk < F) {
          sum = fmaf(__bfloat162float(fr_base_p[f * fr_str + 192 + fk]),
                     __bfloat162float(kfr_base_p[fk * kfr_str + idx]), sum);
        }
      }
      if (is_top) dst_ch[static_cast<long>(192 + f) * Ls + idx] = __float2bfloat16_rn(sum);
      else dst_ch[static_cast<long>(idx) * Ls + (192 + f)] = __float2bfloat16_rn(sum);
    }
  }
  if (t_cons < F * F) {
    const int fm = t_cons / F, fn = t_cons - fm * F;
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 192; k += 8) {
      const uint4 va = *reinterpret_cast<const uint4*>(A_m_fr + fm * A_m_str + k);
      const uint4 vb = *reinterpret_cast<const uint4*>(B_n_fr + fn * B_n_str + k);
      const float2 a0 = bf2f(va.x), b0 = bf2f(vb.x), a1 = bf2f(va.y), b1 = bf2f(vb.y);
      const float2 a2 = bf2f(va.z), b2 = bf2f(vb.z), a3 = bf2f(va.w), b3 = bf2f(vb.w);
      sum = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a1.x, b1.x, fmaf(a1.y, b1.y,
            fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, sum))))))));
    }
#pragma unroll
    for (int fk = 0; fk < 4; ++fk) {
      if (fk < F) sum = fmaf(__bfloat162float(A_m_fr[fm * A_m_str + 192 + fk]), __bfloat162float(B_n_fr[fn * B_n_str + 192 + fk]), sum);
    }
    dst_ch[static_cast<long>(192 + fm) * Ls + (192 + fn)] = __float2bfloat16_rn(sum);
  }
}
#endif

namespace cr192c4 {
constexpr int NTHR = 512, STRIP = 192 * 128, PLANE = 3 * STRIP;
constexpr int FR_R = 4 * 200 * 2, FR_C = 4 * 192 * 2, FR_TOT = 3 * (FR_R + FR_C);
constexpr int SMEM_FWD = 2 * PLANE + 3 * 8192 + 1024;
constexpr int SMEM_BWD = 2 * PLANE + 3 * 8192 + 2 * STRIP + 1024;
constexpr int SMEM_BWD_FR = SMEM_BWD + FR_TOT;
static_assert(SMEM_BWD_FR <= kMaxSmem, "cr192c4+fringe fits 227 KiB");
}  // namespace cr192c4

template <int TA, int TB>
__device__ __forceinline__ void cr192c4_mma(
    float (&acc)[32], uint32_t pA, uint32_t pB, int m0, int n0, int ks0, int ks1, bool acc_init) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr192c4;
  wg_fence();
  for (int kg = ks0; kg < ks1; ++kg) {
    const int ks = kg >> 2, kk = kg & 3;
    const uint64_t da = (TA == 0) ? desc_k128(pA + ks * STRIP + m0 * 128 + kk * 32)
                                  : desc_mn128(pA + (m0 >> 6) * STRIP + kg * 2048);
    const uint64_t db = (TB == 0) ? desc_k128(pB + ks * STRIP + n0 * 128 + kk * 32)
                                  : desc_mn128(pB + (n0 >> 6) * STRIP + kg * 2048);
    mma_ss_n64<TA, TB>(acc, da, db, (acc_init || kg > ks0) ? 1u : 0u);
  }
  wg_commit();
#else
  (void)acc; (void)pA; (void)pB; (void)m0; (void)n0; (void)ks0; (void)ks1; (void)acc_init;
#endif
}

template <int TA0, int TB0, bool BWD_PAIR, bool SLOT0_IS_A, int TA1, int TB1, bool ALIGNED_192, bool HAS_FRINGE = false>
__global__ void __launch_bounds__(cr192c4::NTHR, 1) tm_c4_ctr192(
    int L, int Ls, long Ts,
    const __grid_constant__ CUtensorMap map_p0,
    const __grid_constant__ CUtensorMap map_p1,
    const __grid_constant__ CUtensorMap map_p2,
    const __grid_constant__ CUtensorMap map_o0,
    const __grid_constant__ CUtensorMap map_o1,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ p0_ptr, const bf* __restrict__ p1_ptr, const bf* __restrict__ p2_ptr,
    bf* __restrict__ out0, bf* __restrict__ out1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr192c4;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sP0 = sa(raw), sP1 = sP0 + PLANE, sEpi = sP1 + PLANE, sPre = sEpi + 3 * 8192;
  const uint32_t bar_base = BWD_PAIR ? (sPre + 2 * STRIP) : sPre;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar_base - sP0) + 64u);
  auto bar_p = [&](int idx) { return bar_base + 8u * idx; };
  uint8_t* fr_base = raw + (bar_base - sP0) + 1024u;
  bf* p0_rfr = reinterpret_cast<bf*>(fr_base);
  bf* p0_cfr = reinterpret_cast<bf*>(fr_base + FR_R);
  bf* p1_rfr = reinterpret_cast<bf*>(fr_base + FR_R + FR_C);
  bf* p1_cfr = reinterpret_cast<bf*>(fr_base + 2 * FR_R + FR_C);
  bf* p2_rfr = reinterpret_cast<bf*>(fr_base + 2 * (FR_R + FR_C));
  bf* p2_cfr = reinterpret_cast<bf*>(fr_base + 2 * (FR_R + FR_C) + FR_R);
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, ch = blockIdx.x;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar_base - sP0));
    bar_init(bars + 0, 1); bar_init(bars + 1, 384); bar_init(bars + 2, 1); bar_init(bars + 3, 1);
    bar_init_fence();
  }
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (BWD_PAIR || HAS_FRINGE) { if (mask_u8 != nullptr) init_mask_256(s_m, L, mask_u8, tid); }
  __syncthreads();
  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&map_p0); prefetch_map(&map_p1);
      if constexpr (BWD_PAIR) prefetch_map(&map_p2);
      expect_tx(bar_p(0), 2 * PLANE);
#pragma unroll
      for (int s = 0; s < 3; ++s)
#pragma unroll
        for (int r = 0; r < 3; ++r) {
          load_3d(&map_p0, sP0 + s * STRIP + r * 8192, bar_p(0), s * 64, r * 64, ch);
          if constexpr (BWD_PAIR) load_3d_ef(&map_p1, sP1 + s * STRIP + r * 8192, bar_p(0), s * 64, r * 64, ch);
          else load_3d(&map_p1, sP1 + s * STRIP + r * 8192, bar_p(0), s * 64, r * 64, ch);
        }
      if constexpr (BWD_PAIR) {
        expect_tx(bar_p(3), 2 * STRIP);
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int r = 0; r < 3; ++r)
            load_3d_ef(&map_p2, sPre + s * STRIP + r * 8192, bar_p(3), s * 64, r * 64, ch);
        wait_bar(bar_p(1), 0);
        expect_tx(bar_p(2), STRIP);
#pragma unroll
        for (int r = 0; r < 3; ++r)
          load_3d_ef(&map_p2, sP1 + 2 * STRIP + r * 8192, bar_p(2), 128, r * 64, ch);
      }
    }
    return;
  }
  reg_alloc<152>();
  const int w = wg - 1, t_cons = tid - 128, m0 = w * 64;
  const int k16 = (ALIGNED_192 || HAS_FRINGE) ? 12 : ((L + 15) >> 4);
  const int k16_pre = min(k16, 8);
  const int F = HAS_FRINGE ? (L - 192) : 0;
  if constexpr (HAS_FRINGE) {
    const bool san = BWD_PAIR && (mask_u8 != nullptr && s_m[8] != 0u);
    load_fr192_fast(p0_rfr, p0_cfr, p0_ptr + static_cast<long>(ch) * Ts, L, Ls, s_m, san, t_cons);
    load_fr192_fast(p1_rfr, p1_cfr, p1_ptr + static_cast<long>(ch) * Ts, L, Ls, s_m, san, t_cons);
    if constexpr (BWD_PAIR) load_fr192_fast(p2_rfr, p2_cfr, p2_ptr + static_cast<long>(ch) * Ts, L, Ls, s_m, san, t_cons);
  }
  wait_bar(bar_p(0), 0);
  if constexpr (BWD_PAIR || HAS_FRINGE) {
    if (BWD_PAIR && mask_u8 != nullptr && s_m[8] != 0u) {
      for (int s = 0; s < 3; ++s) {
        sanitize_strip_swz128(raw + s * STRIP, 192, s, s_m, t_cons);
        sanitize_strip_swz128(raw + PLANE + s * STRIP, 192, s, s_m, t_cons);
      }
      fence_proxy_async();
    }
    if (HAS_FRINGE || (BWD_PAIR && mask_u8 != nullptr && s_m[8] != 0u)) named_sync(1, 384);
  }
  const uint32_t a0 = SLOT0_IS_A ? sP0 : sP1, b0 = SLOT0_IS_A ? sP1 : sP0, my_epi = sEpi + w * 8192;
  const uint8_t* a0_sm = SLOT0_IS_A ? raw : (raw + PLANE);
  const uint8_t* b0_sm = SLOT0_IS_A ? (raw + PLANE) : raw;
  const bf* ar0 = SLOT0_IS_A ? p0_rfr : p1_rfr; const bf* ac0 = SLOT0_IS_A ? p0_cfr : p1_cfr;
  const bf* br0 = SLOT0_IS_A ? p1_rfr : p0_rfr; const bf* bc0 = SLOT0_IS_A ? p1_cfr : p0_cfr;
  bf* dst0 = out0 + static_cast<long>(ch) * Ts;
#pragma unroll
  for (int nt = 0; nt < 3; ++nt) {
    float acc[32];
    cr192c4_mma<TA0, TB0>(acc, a0, b0, m0, nt * 64, 0, k16, false);
    wg_wait<0>(); fence_regs(acc);
    if constexpr (HAS_FRINGE) fr192_add_k_tail<TA0, TB0>(acc, ar0, ac0, br0, bc0, F, m0, nt * 64, warp, lane);
    if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o0, my_epi, acc, w, warp, lane, m0, nt * 64, ch, nt > 0);
    else store_tile64_reg(dst0, L, Ls, acc, warp, lane, m0, nt * 64);
  }
  if constexpr (HAS_FRINGE) fr192_edges_fast<TA0, TB0, false, false>(dst0, L, Ls, a0_sm, a0_sm, b0_sm, b0_sm, ar0, ac0, br0, bc0, t_cons);
  if constexpr (!BWD_PAIR) {
    if constexpr (ALIGNED_192) { if (warp == 0 && lane == 0) bulk_wait_read<0>(); }
  } else {
    fence_proxy_async(); arrive(bar_p(1));
    wait_bar(bar_p(3), 0);
    if (mask_u8 != nullptr && s_m[8] != 0u) {
      sanitize_strip_swz128(raw + (sPre - sP0), 192, 0, s_m, t_cons);
      sanitize_strip_swz128(raw + (sPre - sP0) + STRIP, 192, 1, s_m, t_cons);
      fence_proxy_async(); named_sync(1, 384);
    }
    bf* dst1 = out1 + static_cast<long>(ch) * Ts;
    if constexpr (TA1 == 0 && TB1 == 1) {
      float acc[3][32];
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) cr192c4_mma<TA1, TB1>(acc[nt], sPre, sP0, m0, nt * 64, 0, k16_pre, false);
      if (k16 > 8) {
        wait_bar(bar_p(2), 0);
        if (mask_u8 != nullptr && s_m[8] != 0u) {
          sanitize_strip_swz128(raw + PLANE + 2 * STRIP, 192, 2, s_m, t_cons);
          fence_proxy_async(); named_sync(1, 384);
        }
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) cr192c4_mma<TA1, TB1>(acc[nt], sP1, sP0, m0, nt * 64, 8, k16, true);
        wg_wait<2>(); fence_regs(acc[0]);
        if constexpr (HAS_FRINGE) fr192_add_k_tail<TA1, TB1>(acc[0], p2_rfr, p2_cfr, p0_rfr, p0_cfr, F, m0, 0, warp, lane);
        if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc[0], w, warp, lane, m0, 0, ch, true);
        else store_tile64_reg(dst1, L, Ls, acc[0], warp, lane, m0, 0);
        wg_wait<1>(); fence_regs(acc[1]);
        if constexpr (HAS_FRINGE) fr192_add_k_tail<TA1, TB1>(acc[1], p2_rfr, p2_cfr, p0_rfr, p0_cfr, F, m0, 64, warp, lane);
        if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc[1], w, warp, lane, m0, 64, ch, true);
        else store_tile64_reg(dst1, L, Ls, acc[1], warp, lane, m0, 64);
        wg_wait<0>(); fence_regs(acc[2]);
        if constexpr (HAS_FRINGE) fr192_add_k_tail<TA1, TB1>(acc[2], p2_rfr, p2_cfr, p0_rfr, p0_cfr, F, m0, 128, warp, lane);
        if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc[2], w, warp, lane, m0, 128, ch, true);
        else store_tile64_reg(dst1, L, Ls, acc[2], warp, lane, m0, 128);
      } else {
        wg_wait<0>();
        for (int nt = 0; nt < 3; ++nt) {
          fence_regs(acc[nt]);
          if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc[nt], w, warp, lane, m0, nt * 64, ch, true);
          else store_tile64_reg(dst1, L, Ls, acc[nt], warp, lane, m0, nt * 64);
        }
      }
      if constexpr (HAS_FRINGE) fr192_edges_fast<TA1, TB1, true, false>(dst1, L, Ls, raw + (sPre - sP0), raw + PLANE + 2 * STRIP, raw, raw, p2_rfr, p2_cfr, p0_rfr, p0_cfr, t_cons);
    } else {
      float acc0[32];
      float acc1[32];
      cr192c4_mma<TA1, TB1>(acc0, sP0, sPre, m0, 0, 0, k16, false);
      cr192c4_mma<TA1, TB1>(acc1, sP0, sPre, m0, 64, 0, k16, false);
      wg_wait<1>(); fence_regs(acc0);
      if constexpr (HAS_FRINGE) fr192_add_k_tail<TA1, TB1>(acc0, p0_rfr, p0_cfr, p2_rfr, p2_cfr, F, m0, 0, warp, lane);
      if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc0, w, warp, lane, m0, 0, ch, true);
      else store_tile64_reg(dst1, L, Ls, acc0, warp, lane, m0, 0);
      wg_wait<0>(); fence_regs(acc1);
      if constexpr (HAS_FRINGE) fr192_add_k_tail<TA1, TB1>(acc1, p0_rfr, p0_cfr, p2_rfr, p2_cfr, F, m0, 64, warp, lane);
      if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc1, w, warp, lane, m0, 64, ch, true);
      else store_tile64_reg(dst1, L, Ls, acc1, warp, lane, m0, 64);
      wait_bar(bar_p(2), 0);
      if (mask_u8 != nullptr && s_m[8] != 0u) {
        sanitize_strip_swz128(raw + PLANE + 2 * STRIP, 192, 2, s_m, t_cons);
        fence_proxy_async(); named_sync(1, 384);
      }
      float acc2[32];
      cr192c4_mma<TA1, TB1>(acc2, sP0, sP1, m0, 128, 0, k16, false);
      wg_wait<0>(); fence_regs(acc2);
      if constexpr (HAS_FRINGE) fr192_add_k_tail<TA1, TB1>(acc2, p0_rfr, p0_cfr, p2_rfr, p2_cfr, F, m0, 128, warp, lane);
      if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc2, w, warp, lane, m0, 128, ch, true);
      else store_tile64_reg(dst1, L, Ls, acc2, warp, lane, m0, 128);
      if constexpr (HAS_FRINGE) fr192_edges_fast<TA1, TB1, false, true>(dst1, L, Ls, raw, raw, raw + (sPre - sP0), raw + PLANE + 2 * STRIP, p0_rfr, p0_cfr, p2_rfr, p2_cfr, t_cons);
    }
    if constexpr (ALIGNED_192) { if (warp == 0 && lane == 0) bulk_wait_read<0>(); }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

namespace cr208c4 {
constexpr int NTHR = 512, STRIP = 208 * 128, TAIL_RAW = 208 * 32, TAIL_OFF = 3 * STRIP, PLANE = 87040;
constexpr int SMEM_FWD = 2 * PLANE + 3 * 8192 + 1024;
constexpr int SMEM_BWD = 2 * PLANE + 3 * 8192 + STRIP + 1024;
static_assert(SMEM_BWD <= kMaxSmem, "cr208c4 fits 227 KiB");
}  // namespace cr208c4

template <int T>
__device__ __forceinline__ uint64_t cr208c4_desc(uint32_t base, int mn0, int kk) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208c4;
  if (kk < 12) return (T == 0) ? desc_k128(base + (kk >> 2) * STRIP + mn0 * 128 + (kk & 3) * 32)
                               : desc_mn128(base + (mn0 >> 6) * STRIP + kk * 2048);
  return (T == 0) ? desc_k32(base + TAIL_OFF + mn0 * 32) : desc_mn128(base + (mn0 >> 6) * STRIP + 192 * 128);
#else
  (void)base; (void)mn0; (void)kk; return 0ULL;
#endif
}
template <int T>
__device__ __forceinline__ uint64_t cr208c4_desc_fr(uint32_t base, int kk) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208c4;
  if (kk < 12) return (T == 0) ? desc_k128(base + (kk >> 2) * STRIP + 192 * 128 + (kk & 3) * 32)
                               : desc_mn32(base + TAIL_OFF + kk * 512);
  return desc_mn32(base + TAIL_OFF + 192 * 32);
#else
  (void)base; (void)kk; return 0ULL;
#endif
}
template <bool EF>
__device__ __forceinline__ void cr208c4_load_strip(const PlaneMaps208* mp, uint32_t dst, int s, uint32_t bar, int ch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208c4;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    if constexpr (EF) load_3d_ef(&mp->m64, dst + s * STRIP + r * 8192, bar, s * 64, r * 64, ch);
    else load_3d(&mp->m64, dst + s * STRIP + r * 8192, bar, s * 64, r * 64, ch);
  }
  if constexpr (EF) load_3d_ef(&mp->mr16, dst + s * STRIP + 192 * 128, bar, s * 64, 192, ch);
  else load_3d(&mp->mr16, dst + s * STRIP + 192 * 128, bar, s * 64, 192, ch);
#else
  (void)mp; (void)dst; (void)s; (void)bar; (void)ch;
#endif
}
template <bool EF>
__device__ __forceinline__ void cr208c4_load_tail(const PlaneMaps208* mp, uint32_t dst, uint32_t bar, int ch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208c4;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    if constexpr (EF) load_3d_ef(&mp->mc16, dst + TAIL_OFF + r * 2048, bar, 192, r * 64, ch);
    else load_3d(&mp->mc16, dst + TAIL_OFF + r * 2048, bar, 192, r * 64, ch);
  }
  if constexpr (EF) load_3d_ef(&mp->mcor, dst + TAIL_OFF + 192 * 32, bar, 192, 192, ch);
  else load_3d(&mp->mcor, dst + TAIL_OFF + 192 * 32, bar, 192, 192, ch);
#else
  (void)mp; (void)dst; (void)bar; (void)ch;
#endif
}
template <int TA, int TB, bool N8_ONLY>
__device__ __forceinline__ void cr208c4_corner(
    bf* dst_ch, int L, int Ls, const uint8_t* pA_sm, const uint8_t* pB_sm, const uint8_t* pPre, int mode, int t_cons) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208c4;
  constexpr int R = N8_ONLY ? 8 : 16, K_SPLIT = N8_ONLY ? 4 : 1;
  if (t_cons >= R * R * K_SPLIT) return;
  const int out_idx = N8_ONLY ? (t_cons >> 2) : t_cons, ks = N8_ONLY ? (t_cons & 3) : 0;
  const int mr = out_idx / R, nc = out_idx - mr * R, m = 192 + mr, n = 192 + nc;
  const bool ok_mn = (m < L && n < L);
  auto la = [&](int k) -> float {
    if constexpr (TA == 0) {
      if (k < 64 && mode == 2) return __bfloat162float(*reinterpret_cast<const bf*>(pPre + swz128(m, static_cast<uint32_t>(k) * 2u)));
      if (k < 192) return __bfloat162float(*reinterpret_cast<const bf*>(pA_sm + (k >> 6) * STRIP + swz128(m, static_cast<uint32_t>(k & 63) * 2u)));
      return __bfloat162float(*reinterpret_cast<const bf*>(pA_sm + TAIL_OFF + swz32(m, static_cast<uint32_t>(k - 192) * 2u)));
    }
    return __bfloat162float(*reinterpret_cast<const bf*>(pA_sm + TAIL_OFF + swz32(k, static_cast<uint32_t>(mr) * 2u)));
  };
  auto lb = [&](int k) -> float {
    if constexpr (TB == 0) {
      if (k < 192) return __bfloat162float(*reinterpret_cast<const bf*>(pB_sm + (k >> 6) * STRIP + swz128(n, static_cast<uint32_t>(k & 63) * 2u)));
      return __bfloat162float(*reinterpret_cast<const bf*>(pB_sm + TAIL_OFF + swz32(n, static_cast<uint32_t>(k - 192) * 2u)));
    }
    return __bfloat162float(*reinterpret_cast<const bf*>(pB_sm + TAIL_OFF + swz32(k, static_cast<uint32_t>(nc) * 2u)));
  };
  float sum = 0.f;
  if (ok_mn) {
    for (int k = ks * 2; k < 192; k += K_SPLIT * 2) { sum = fmaf(la(k), lb(k), sum); sum = fmaf(la(k + 1), lb(k + 1), sum); }
    for (int k = 192 + ks; k < L; k += K_SPLIT) sum = fmaf(la(k), lb(k), sum);
  }
  if constexpr (N8_ONLY) {
    sum += __shfl_xor_sync(0xffffffffu, sum, 1); sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    if (ks == 0 && ok_mn) dst_ch[static_cast<long>(m) * Ls + n] = __float2bfloat16_rn(sum);
  } else if (ok_mn) dst_ch[static_cast<long>(m) * Ls + n] = __float2bfloat16_rn(sum);
#else
  (void)dst_ch; (void)L; (void)Ls; (void)pA_sm; (void)pB_sm; (void)pPre; (void)mode; (void)t_cons;
#endif
}

template <int TA0, int TB0, bool BWD_PAIR, bool SLOT0_IS_A, int TA1, int TB1, bool N8_ONLY>
__global__ void __launch_bounds__(cr208c4::NTHR, 1) tm_c4_ctr208(
    int L, int Ls, long Ts,
    const __grid_constant__ PlaneMaps208 mp0,
    const __grid_constant__ PlaneMaps208 mp1,
    const __grid_constant__ PlaneMaps208 mp2,
    const __grid_constant__ CUtensorMap map_o0,
    const __grid_constant__ CUtensorMap map_o1,
    const uint8_t* __restrict__ mask_u8,
    bf* __restrict__ out0, bf* __restrict__ out1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208c4;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sP0 = sa(raw), sP1 = sP0 + PLANE, sEpi = sP1 + PLANE, sPre = sEpi + 3 * 8192;
  const uint32_t bar_base = BWD_PAIR ? (sPre + STRIP) : sPre;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar_base - sP0) + 64u);
  auto bar_p = [&](int idx) { return bar_base + 8u * idx; };
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31, ch = blockIdx.x;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar_base - sP0));
    bar_init(bars + 0, 1); bar_init(bars + 1, 384); bar_init(bars + 2, 1); bar_init(bars + 3, 1); bar_init(bars + 4, 1);
    bar_init_fence();
  }
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (BWD_PAIR) { if (mask_u8 != nullptr) init_mask_256(s_m, L, mask_u8, tid); }
  __syncthreads();
  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&mp0.m64); prefetch_map(&mp1.m64);
      if constexpr (BWD_PAIR) prefetch_map(&mp2.m64);
      if constexpr (!BWD_PAIR) {
        expect_tx(bar_p(0), 2 * (3 * STRIP + TAIL_RAW));
        for (int s = 0; s < 3; ++s) { cr208c4_load_strip<false>(&mp0, sP0, s, bar_p(0), ch); cr208c4_load_strip<false>(&mp1, sP1, s, bar_p(0), ch); }
        cr208c4_load_tail<false>(&mp0, sP0, bar_p(0), ch); cr208c4_load_tail<false>(&mp1, sP1, bar_p(0), ch);
      } else {
        expect_tx(bar_p(0), 2 * STRIP);
        cr208c4_load_strip<false>(&mp0, sP0, 0, bar_p(0), ch); cr208c4_load_strip<true>(&mp1, sP1, 0, bar_p(0), ch);
        expect_tx(bar_p(4), 2 * (2 * STRIP + TAIL_RAW));
        cr208c4_load_strip<false>(&mp0, sP0, 1, bar_p(4), ch); cr208c4_load_strip<true>(&mp1, sP1, 1, bar_p(4), ch);
        cr208c4_load_strip<false>(&mp0, sP0, 2, bar_p(4), ch); cr208c4_load_strip<true>(&mp1, sP1, 2, bar_p(4), ch);
        cr208c4_load_tail<false>(&mp0, sP0, bar_p(4), ch); cr208c4_load_tail<true>(&mp1, sP1, bar_p(4), ch);
        expect_tx(bar_p(3), STRIP); cr208c4_load_strip<true>(&mp2, sPre, 0, bar_p(3), ch);
        wait_bar(bar_p(1), 0);
        expect_tx(bar_p(2), 2 * STRIP + TAIL_RAW);
        cr208c4_load_strip<true>(&mp2, sP1, 1, bar_p(2), ch); cr208c4_load_strip<true>(&mp2, sP1, 2, bar_p(2), ch);
        cr208c4_load_tail<true>(&mp2, sP1, bar_p(2), ch);
      }
    }
    return;
  }
  reg_alloc<152>();
  const int w = wg - 1, t_cons = tid - 128, m0 = w * 64, g8 = lane >> 2, t4 = lane & 3;
  const uint32_t my_epi = sEpi + w * 8192;
  bf* dst0 = out0 + static_cast<long>(ch) * Ts;
  const uint32_t a0 = SLOT0_IS_A ? sP0 : sP1, b0 = SLOT0_IS_A ? sP1 : sP0;
  auto run_fringe_0 = [&]() {
    float fr[8]{}, fb[8]{};
    wg_fence();
    if constexpr (N8_ONLY) {
      float a4[4];
#pragma unroll
      for (int kk = 0; kk < 13; ++kk) mma_ss_n8<TA0, TB0>(a4, cr208c4_desc<TA0>(a0, m0, kk), cr208c4_desc_fr<TB0>(b0, kk), kk ? 1u : 0u);
      wg_commit(); wg_wait<0>(); fr[0]=a4[0]; fr[1]=a4[1]; fr[2]=a4[2]; fr[3]=a4[3];
    } else {
#pragma unroll
      for (int kk = 0; kk < 13; ++kk) mma_ss_n16<TA0, TB0>(fr, cr208c4_desc<TA0>(a0, m0, kk), cr208c4_desc_fr<TB0>(b0, kk), kk ? 1u : 0u);
      wg_commit(); wg_wait<0>();
    }
    fence_regs(fr);
    const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8;
    store_fringe_pair_safe(dst0, L, Ls, r0, r1, 192 + 2 * t4, fr[0], fr[1], fr[2], fr[3]);
    if constexpr (!N8_ONLY) store_fringe_pair_safe(dst0, L, Ls, r0, r1, 200 + 2 * t4, fr[4], fr[5], fr[6], fr[7]);
    wg_fence();
    if constexpr (N8_ONLY) {
      float a4[4];
#pragma unroll
      for (int kk = 0; kk < 13; ++kk) mma_ss_n8<TB0, TA0>(a4, cr208c4_desc<TB0>(b0, m0, kk), cr208c4_desc_fr<TA0>(a0, kk), kk ? 1u : 0u);
      wg_commit(); wg_wait<0>(); fb[0]=a4[0]; fb[1]=a4[1]; fb[2]=a4[2]; fb[3]=a4[3];
    } else {
#pragma unroll
      for (int kk = 0; kk < 13; ++kk) mma_ss_n16<TB0, TA0>(fb, cr208c4_desc<TB0>(b0, m0, kk), cr208c4_desc_fr<TA0>(a0, kk), kk ? 1u : 0u);
      wg_commit(); wg_wait<0>();
    }
    fence_regs(fb);
    store_fringe_b_safe(dst0, L, Ls, r0, r1, 192 + 2 * t4, fb[0], fb[1], fb[2], fb[3]);
    if constexpr (!N8_ONLY) store_fringe_b_safe(dst0, L, Ls, r0, r1, 200 + 2 * t4, fb[4], fb[5], fb[6], fb[7]);
    cr208c4_corner<TA0, TB0, N8_ONLY>(dst0, L, Ls, raw + (a0 - sP0), raw + (b0 - sP0), nullptr, 0, t_cons);
  };
  if constexpr (!BWD_PAIR) {
    wait_bar(bar_p(0), 0);
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
      float acc[32]; wg_fence();
#pragma unroll
      for (int kk = 0; kk < 13; ++kk) mma_ss_n64<TA0, TB0>(acc, cr208c4_desc<TA0>(a0, m0, kk), cr208c4_desc<TB0>(b0, nt * 64, kk), kk ? 1u : 0u);
      wg_commit(); wg_wait<0>(); fence_regs(acc);
      store_tile64_epi_wg(&map_o0, my_epi, acc, w, warp, lane, m0, nt * 64, ch, nt > 0);
    }
    run_fringe_0();
    if (warp == 0 && lane == 0) bulk_wait_read<0>();
    named_sync(2 + w, 128);
  } else {
    wait_bar(bar_p(0), 0);
    const bool has_dead = (mask_u8 != nullptr && s_m[8] != 0u);
    if (has_dead) {
      sanitize_strip_swz128(raw, 208, 0, s_m, t_cons); sanitize_strip_swz128(raw + PLANE, 208, 0, s_m, t_cons);
      fence_proxy_async(); named_sync(1, 384);
    }
    if constexpr (TA0 == 0 && TB0 == 0) {
      float acc[3][32];
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) { wg_fence(); for (int kk = 0; kk < 4; ++kk) mma_ss_n64<TA0, TB0>(acc[nt], cr208c4_desc<TA0>(a0, m0, kk), cr208c4_desc<TB0>(b0, nt * 64, kk), kk ? 1u : 0u); wg_commit(); }
      wait_bar(bar_p(4), 0);
      if (has_dead) {
        sanitize_strip_swz128(raw + STRIP, 208, 1, s_m, t_cons); sanitize_strip_swz128(raw + 2 * STRIP, 208, 2, s_m, t_cons); sanitize_tail208(raw + TAIL_OFF, s_m, t_cons);
        sanitize_strip_swz128(raw + PLANE + STRIP, 208, 1, s_m, t_cons); sanitize_strip_swz128(raw + PLANE + 2 * STRIP, 208, 2, s_m, t_cons); sanitize_tail208(raw + PLANE + TAIL_OFF, s_m, t_cons);
        fence_proxy_async(); named_sync(1, 384);
      }
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) { wg_fence(); for (int kk = 4; kk < 13; ++kk) mma_ss_n64<TA0, TB0>(acc[nt], cr208c4_desc<TA0>(a0, m0, kk), cr208c4_desc<TB0>(b0, nt * 64, kk), 1u); wg_commit(); }
      wg_wait<2>(); fence_regs(acc[0]); store_tile64_epi_wg(&map_o0, my_epi, acc[0], w, warp, lane, m0, 0, ch, false);
      wg_wait<1>(); fence_regs(acc[1]); store_tile64_epi_wg(&map_o0, my_epi, acc[1], w, warp, lane, m0, 64, ch, true);
      wg_wait<0>(); fence_regs(acc[2]); store_tile64_epi_wg(&map_o0, my_epi, acc[2], w, warp, lane, m0, 128, ch, true);
    } else {
      wait_bar(bar_p(4), 0);
      if (has_dead) {
        sanitize_strip_swz128(raw + STRIP, 208, 1, s_m, t_cons); sanitize_strip_swz128(raw + 2 * STRIP, 208, 2, s_m, t_cons); sanitize_tail208(raw + TAIL_OFF, s_m, t_cons);
        sanitize_strip_swz128(raw + PLANE + STRIP, 208, 1, s_m, t_cons); sanitize_strip_swz128(raw + PLANE + 2 * STRIP, 208, 2, s_m, t_cons); sanitize_tail208(raw + PLANE + TAIL_OFF, s_m, t_cons);
        fence_proxy_async(); named_sync(1, 384);
      }
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) { float acc[32]; wg_fence(); for (int kk = 0; kk < 13; ++kk) mma_ss_n64<TA0, TB0>(acc, cr208c4_desc<TA0>(a0, m0, kk), cr208c4_desc<TB0>(b0, nt * 64, kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); fence_regs(acc); store_tile64_epi_wg(&map_o0, my_epi, acc, w, warp, lane, m0, nt * 64, ch, nt > 0); }
    }
    run_fringe_0();
    fence_proxy_async(); arrive(bar_p(1));
    wait_bar(bar_p(3), 0);
    if (has_dead) { sanitize_strip_swz128(raw + (sPre - sP0), 208, 0, s_m, t_cons); fence_proxy_async(); named_sync(1, 384); }
    bf* dst1 = out1 + static_cast<long>(ch) * Ts;
    const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8;
    if constexpr (TA1 == 0 && TB1 == 1) {
      float acc[3][32];
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) { wg_fence(); for (int kk = 0; kk < 4; ++kk) mma_ss_n64<TA1, TB1>(acc[nt], desc_k128(sPre + m0 * 128 + kk * 32), cr208c4_desc<TB1>(sP0, nt * 64, kk), kk ? 1u : 0u); wg_commit(); }
      wait_bar(bar_p(2), 0);
      if (has_dead) { sanitize_strip_swz128(raw + PLANE + STRIP, 208, 1, s_m, t_cons); sanitize_strip_swz128(raw + PLANE + 2 * STRIP, 208, 2, s_m, t_cons); sanitize_tail208(raw + PLANE + TAIL_OFF, s_m, t_cons); fence_proxy_async(); named_sync(1, 384); }
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) { wg_fence(); for (int kk = 4; kk < 13; ++kk) mma_ss_n64<TA1, TB1>(acc[nt], cr208c4_desc<TA1>(sP1, m0, kk), cr208c4_desc<TB1>(sP0, nt * 64, kk), 1u); wg_commit(); }
      wg_wait<2>(); fence_regs(acc[0]); store_tile64_epi_wg(&map_o1, my_epi, acc[0], w, warp, lane, m0, 0, ch, true);
      wg_wait<1>(); fence_regs(acc[1]); store_tile64_epi_wg(&map_o1, my_epi, acc[1], w, warp, lane, m0, 64, ch, true);
      wg_wait<0>(); fence_regs(acc[2]); store_tile64_epi_wg(&map_o1, my_epi, acc[2], w, warp, lane, m0, 128, ch, true);
      float fr[8]{}, fb[8]{};
      auto da_m = [&](int mm, int kk) { return (kk < 4) ? desc_k128(sPre + mm * 128 + kk * 32) : cr208c4_desc<0>(sP1, mm, kk); };
      auto da_f = [&](int kk) { return (kk < 4) ? desc_k128(sPre + 192 * 128 + kk * 32) : cr208c4_desc_fr<0>(sP1, kk); };
      wg_fence();
      if constexpr (N8_ONLY) { float a4[4]; for (int kk = 0; kk < 13; ++kk) mma_ss_n8<0, 1>(a4, da_m(m0, kk), cr208c4_desc_fr<1>(sP0, kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); fr[0]=a4[0]; fr[1]=a4[1]; fr[2]=a4[2]; fr[3]=a4[3]; }
      else { for (int kk = 0; kk < 13; ++kk) mma_ss_n16<0, 1>(fr, da_m(m0, kk), cr208c4_desc_fr<1>(sP0, kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); }
      fence_regs(fr);
      store_fringe_pair_safe(dst1, L, Ls, r0, r1, 192 + 2 * t4, fr[0], fr[1], fr[2], fr[3]);
      if constexpr (!N8_ONLY) store_fringe_pair_safe(dst1, L, Ls, r0, r1, 200 + 2 * t4, fr[4], fr[5], fr[6], fr[7]);
      wg_fence();
      if constexpr (N8_ONLY) { float a4[4]; for (int kk = 0; kk < 13; ++kk) mma_ss_n8<1, 0>(a4, cr208c4_desc<1>(sP0, m0, kk), da_f(kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); fb[0]=a4[0]; fb[1]=a4[1]; fb[2]=a4[2]; fb[3]=a4[3]; }
      else { for (int kk = 0; kk < 13; ++kk) mma_ss_n16<1, 0>(fb, cr208c4_desc<1>(sP0, m0, kk), da_f(kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); }
      fence_regs(fb);
      store_fringe_b_safe(dst1, L, Ls, r0, r1, 192 + 2 * t4, fb[0], fb[1], fb[2], fb[3]);
      if constexpr (!N8_ONLY) store_fringe_b_safe(dst1, L, Ls, r0, r1, 200 + 2 * t4, fb[4], fb[5], fb[6], fb[7]);
      cr208c4_corner<0, 1, N8_ONLY>(dst1, L, Ls, raw + PLANE, raw, raw + (sPre - sP0), 2, t_cons);
    } else {
      float acc0[32]; wg_fence();
      for (int kk = 0; kk < 13; ++kk) mma_ss_n64<TA1, TB1>(acc0, cr208c4_desc<TA1>(sP0, m0, kk), desc_mn128(sPre + (kk < 12 ? kk * 2048 : 192 * 128)), kk ? 1u : 0u);
      wg_commit();
      wait_bar(bar_p(2), 0);
      if (has_dead) { sanitize_strip_swz128(raw + PLANE + STRIP, 208, 1, s_m, t_cons); sanitize_strip_swz128(raw + PLANE + 2 * STRIP, 208, 2, s_m, t_cons); sanitize_tail208(raw + PLANE + TAIL_OFF, s_m, t_cons); fence_proxy_async(); named_sync(1, 384); }
      wg_wait<0>(); fence_regs(acc0); store_tile64_epi_wg(&map_o1, my_epi, acc0, w, warp, lane, m0, 0, ch, true);
      for (int nt = 1; nt < 3; ++nt) { float acc[32]; wg_fence(); for (int kk = 0; kk < 13; ++kk) mma_ss_n64<TA1, TB1>(acc, cr208c4_desc<TA1>(sP0, m0, kk), cr208c4_desc<TB1>(sP1, nt * 64, kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); fence_regs(acc); store_tile64_epi_wg(&map_o1, my_epi, acc, w, warp, lane, m0, nt * 64, ch, true); }
      float fr[8]{}, fb[8]{};
      auto db_m = [&](int nn, int kk) { return ((nn >> 6) == 0) ? desc_mn128(sPre + (kk < 12 ? kk * 2048 : 192 * 128)) : cr208c4_desc<1>(sP1, nn, kk); };
      wg_fence();
      if constexpr (N8_ONLY) { float a4[4]; for (int kk = 0; kk < 13; ++kk) mma_ss_n8<1, 1>(a4, cr208c4_desc<1>(sP0, m0, kk), cr208c4_desc_fr<1>(sP1, kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); fr[0]=a4[0]; fr[1]=a4[1]; fr[2]=a4[2]; fr[3]=a4[3]; }
      else { for (int kk = 0; kk < 13; ++kk) mma_ss_n16<1, 1>(fr, cr208c4_desc<1>(sP0, m0, kk), cr208c4_desc_fr<1>(sP1, kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); }
      fence_regs(fr);
      store_fringe_pair_safe(dst1, L, Ls, r0, r1, 192 + 2 * t4, fr[0], fr[1], fr[2], fr[3]);
      if constexpr (!N8_ONLY) store_fringe_pair_safe(dst1, L, Ls, r0, r1, 200 + 2 * t4, fr[4], fr[5], fr[6], fr[7]);
      wg_fence();
      if constexpr (N8_ONLY) { float a4[4]; for (int kk = 0; kk < 13; ++kk) mma_ss_n8<1, 1>(a4, db_m(m0, kk), cr208c4_desc_fr<1>(sP0, kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); fb[0]=a4[0]; fb[1]=a4[1]; fb[2]=a4[2]; fb[3]=a4[3]; }
      else { for (int kk = 0; kk < 13; ++kk) mma_ss_n16<1, 1>(fb, db_m(m0, kk), cr208c4_desc_fr<1>(sP0, kk), kk ? 1u : 0u); wg_commit(); wg_wait<0>(); }
      fence_regs(fb);
      store_fringe_b_safe(dst1, L, Ls, r0, r1, 192 + 2 * t4, fb[0], fb[1], fb[2], fb[3]);
      if constexpr (!N8_ONLY) store_fringe_b_safe(dst1, L, Ls, r0, r1, 200 + 2 * t4, fb[4], fb[5], fb[6], fb[7]);
      cr208c4_corner<1, 1, N8_ONLY>(dst1, L, Ls, raw, raw + PLANE, nullptr, 1, t_cons);
    }
    if (warp == 0 && lane == 0) bulk_wait_read<0>();
    named_sync(2 + w, 128);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

namespace ct128c4 {
constexpr int BM = 128, BN = 128, BK = 64, NS = 2, NTHR = 256;
constexpr int SA = BM * BK * 2, SB = BK * BN * 2, STG = SA + SB;
constexpr int MASK_WORDS = 64;  // 2048-bit mask (256 B), supports L <= 2048!
constexpr int SMEM = 1024 + NS * STG + MASK_WORDS * 4;
static_assert(MASK_WORDS * sizeof(uint32_t) == 256, "ct128c4 sM is 256 B");
static_assert(SMEM * 2 <= kMaxSmem, "ct128c4 fits 2 CTAs/SM");
}  // namespace ct128c4

template <int TA, int TB, bool IS_BWD, bool ALIGNED_128>
__global__ void __launch_bounds__(ct128c4::NTHR, 2) tm_c4_contract128(
    int L, int Ls, long Ts, int mt, int nt, int ntiles_per_op,
    const bf* __restrict__ A_base, const bf* __restrict__ B_base,
    const uint8_t* __restrict__ mask_u8, bf* __restrict__ out_base) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace ct128c4;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sAB = sa(raw);
  uint32_t* sM = reinterpret_cast<uint32_t*>(raw + NS * STG);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int ks_tot = (L + BK - 1) / BK, mn = mt * nt;
  tc2::trunk::l2_pdl::pdl_wait();
  if constexpr (IS_BWD) {
    if (tid < MASK_WORDS) {
      uint32_t w = 0u;
      const int p0 = tid * 32;
      if (p0 < L) {
        for (int b = 0; b < 32; ++b) {
          const int p = p0 + b;
          if (p < L && (!mask_u8 || __ldg(mask_u8 + p) != 0)) w |= (1u << b);
        }
      }
      sM[tid] = w;
    }
    __syncthreads();
  }
  auto mask_byte_at = [&](int col) {
    return (col >= 0 && col < MASK_WORDS * 32) ? ((sM[col >> 5] >> (col & 31)) & 0xFFu) : 0u;
  };
  auto word_all1 = [&](int col) {
    return (col >= 0 && col < MASK_WORDS * 32) && (sM[col >> 5] == 0xFFFFFFFFu);
  };
  auto load_stage = [&](int s_idx, const bf* Ac, const bf* Bc, int m0, int n0, int k0) {
    const uint32_t sa_p = sAB + static_cast<uint32_t>(s_idx * STG), sb_p = sa_p + SA;
    if constexpr (TA == 0) {
#pragma unroll 1
      for (int i = tid; i < 128 * 8; i += NTHR) {
        const int r = i >> 3, c8 = i & 7, gm = m0 + r, gk = k0 + c8 * 8;
        const bool ok = (ALIGNED_128 || (gm < L && gk < L)) && (!IS_BWD || !mask_u8 || ((sM[gm >> 5] >> (gm & 31)) & 1u));
        cp_async_16b_z(sa_p + static_cast<uint32_t>((r >> 6) * 8192) + swz128(r & 63, c8 * 16), Ac + static_cast<long>(ok ? gm : 0) * Ls + (ok ? gk : 0), ok);
      }
    } else {
#pragma unroll 1
      for (int i = tid; i < 64 * 16; i += NTHR) {
        const int r = i >> 4, c8 = i & 15, gk = k0 + r, gm = m0 + c8 * 8;
        const bool ok = (ALIGNED_128 || (gk < L && gm < L)) && (!IS_BWD || !mask_u8 || ((sM[gk >> 5] >> (gk & 31)) & 1u));
        cp_async_16b_z(sa_p + static_cast<uint32_t>((c8 >> 3) * 8192) + swz128(r, (c8 & 7) * 16), Ac + static_cast<long>(ok ? gk : 0) * Ls + (ok ? gm : 0), ok);
      }
    }
    if constexpr (TB == 0) {
#pragma unroll 1
      for (int i = tid; i < 128 * 8; i += NTHR) {
        const int r = i >> 3, c8 = i & 7, gn = n0 + r, gk = k0 + c8 * 8;
        const bool ok = (ALIGNED_128 || (gn < L && gk < L)) && (!IS_BWD || !mask_u8 || ((sM[gn >> 5] >> (gn & 31)) & 1u));
        cp_async_16b_z(sb_p + swz128(r, c8 * 16), Bc + static_cast<long>(ok ? gn : 0) * Ls + (ok ? gk : 0), ok);
      }
    } else {
#pragma unroll 1
      for (int i = tid; i < 64 * 16; i += NTHR) {
        const int r = i >> 4, c8 = i & 15, gk = k0 + r, gn = n0 + c8 * 8;
        const bool ok = (ALIGNED_128 || (gk < L && gn < L)) && (!IS_BWD || !mask_u8 || ((sM[gk >> 5] >> (gk & 31)) & 1u));
        cp_async_16b_z(sb_p + static_cast<uint32_t>((c8 >> 3) * 8192) + swz128(r, (c8 & 7) * 16), Bc + static_cast<long>(ok ? gk : 0) * Ls + (ok ? gn : 0), ok);
      }
    }
  };
#pragma unroll 1
  for (int idx = static_cast<int>(blockIdx.x); idx < ntiles_per_op; idx += gridDim.x) {
    const int ch = idx / mn, rem = idx - ch * mn, m0 = (rem / nt) * BM, n0 = (rem % nt) * BN;
    const bf *Ac = A_base + static_cast<long>(ch) * Ts, *Bc = B_base + static_cast<long>(ch) * Ts;
    bf* Oc = out_base + static_cast<long>(ch) * Ts;
    load_stage(0, Ac, Bc, m0, n0, 0); cp_commit();
    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = 0.f;
#pragma unroll 1
    for (int k = 0; k < ks_tot; ++k) {
      const int cur = k & 1;
      if (k + 1 < ks_tot) { load_stage(cur ^ 1, Ac, Bc, m0, n0, (k + 1) * BK); cp_commit(); cp_wait<1>(); }
      else cp_wait<0>();
      fence_proxy_async(); __syncthreads();
      const uint32_t sa_wg = sAB + static_cast<uint32_t>(cur * STG + wg * 8192), sb_p = sAB + static_cast<uint32_t>(cur * STG + SA);
      if constexpr (IS_BWD) {
        if (mask_u8 != nullptr) {
          const int ac0 = (TA == 0) ? (k * BK) : (m0 + wg * 64), bc0 = (TB == 0) ? (k * BK) : n0;
          if (!word_all1(ac0) || !word_all1(ac0 + 32)) {
#pragma unroll 1
            for (int i = tid & 127; i < 64 * 8; i += 128) {
              const int c8 = i & 7; const uint32_t mb = mask_byte_at(ac0 + c8 * 8);
              if (mb != 0xFFu) {
                uint4* dp = reinterpret_cast<uint4*>(raw + (sa_wg - sAB) + swz128(i >> 3, c8 * 16));
                uint4 v = *dp;
                v.x &= ((mb & 1u) ? 0x0000FFFFu : 0u) | ((mb & 2u) ? 0xFFFF0000u : 0u);
                v.y &= ((mb & 4u) ? 0x0000FFFFu : 0u) | ((mb & 8u) ? 0xFFFF0000u : 0u);
                v.z &= ((mb & 16u) ? 0x0000FFFFu : 0u) | ((mb & 32u) ? 0xFFFF0000u : 0u);
                v.w &= ((mb & 64u) ? 0x0000FFFFu : 0u) | ((mb & 128u) ? 0xFFFF0000u : 0u);
                *dp = v;
              }
            }
          }
          if (!word_all1(bc0) || !word_all1(bc0 + 32) ||
              (TB != 0 && (!word_all1(bc0 + 64) || !word_all1(bc0 + 96)))) {
#pragma unroll 1
            for (int i = tid; i < 128 * 8; i += NTHR) {
              const int r = i >> 3, c8 = i & 7, strip = (TB == 0) ? 0 : (r >> 6);
              const uint32_t mb = mask_byte_at(bc0 + strip * 64 + c8 * 8);
              if (mb != 0xFFu) {
                const uint32_t off = (TB == 0) ? swz128(r, c8 * 16) : (static_cast<uint32_t>(strip * 8192) + swz128(r & 63, c8 * 16));
                uint4* dp = reinterpret_cast<uint4*>(raw + (sb_p - sAB) + off);
                uint4 v = *dp;
                v.x &= ((mb & 1u) ? 0x0000FFFFu : 0u) | ((mb & 2u) ? 0xFFFF0000u : 0u);
                v.y &= ((mb & 4u) ? 0x0000FFFFu : 0u) | ((mb & 8u) ? 0xFFFF0000u : 0u);
                v.z &= ((mb & 16u) ? 0x0000FFFFu : 0u) | ((mb & 32u) ? 0xFFFF0000u : 0u);
                v.w &= ((mb & 64u) ? 0x0000FFFFu : 0u) | ((mb & 128u) ? 0xFFFF0000u : 0u);
                *dp = v;
              }
            }
          }
          fence_proxy_async(); __syncthreads();
        }
      }
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        mma_ss_n128<TA, TB>(acc,
                            (TA == 0) ? desc_k128(sa_wg + kk * 32) : desc_mn128(sa_wg + kk * 2048, 16u),
                            (TB == 0) ? desc_k128(sb_p + kk * 32) : desc_mn128(sb_p + kk * 2048, 8192u),
                            (k | kk) ? 1u : 0u);
      }
      wg_commit(); wg_wait<0>(); __syncthreads();
    }
    fence_regs(acc);
    const uint32_t epi_wg = sAB + static_cast<uint32_t>(wg * 16384);
#pragma unroll
    for (int kq = 0; kq < 8; ++kq) {
      stsm_x4(epi_wg + (kq >> 2) * 8192 + swz128(lrow, (2 * (kq & 3) + lcol8) * 16),
              pack2(acc[8 * kq + 0], acc[8 * kq + 1]), pack2(acc[8 * kq + 2], acc[8 * kq + 3]),
              pack2(acc[8 * kq + 4], acc[8 * kq + 5]), pack2(acc[8 * kq + 6], acc[8 * kq + 7]));
    }
    __syncthreads();
    const uint8_t *ep0 = raw + (epi_wg - sAB), *ep1 = ep0 + 8192;
#pragma unroll 1
    for (int i = tid & 127; i < 64 * 16; i += 128) {
      const int r = i >> 4, c8 = i & 15, gm = m0 + wg * 64 + r, gn = n0 + c8 * 8;
      if (ALIGNED_128 || (gm < L && gn < L)) {
        const uint4 v = *reinterpret_cast<const uint4*>((c8 < 8 ? ep0 : ep1) + swz128(r, (c8 & 7) * 16));
        st_g_u4_el(Oc + static_cast<long>(gm) * Ls + gn, v);
      }
    }
    __syncthreads();
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ===========================================================================
// V5 FINAL CHAMP (100% 2-WG, grid=nchunks non-persistent, sBias in SMEM,
// 0 B spills, ZERO wt5, exact FP32 g/p in B7 -> cos >= 0.99999!):
//   1. tm_v5_k1_3cta_np: BM=128, 2 WGs, 3 CTAs/SM = 396 CTAs (1.000 wave @ L<=208!)
//   2. tm_v5_k3_2wg_2cta / tm_v5_k3_2wg_3cta (m64n32!)
//   3. tm_v5_b1_cached_2wg_2cta (128 regs, 0 spills, 2 WGs!)
//   4. tm_v3_b7_bm64_1wg: 1 WG, 4 CTAs/SM = 528 CTAs, ZERO wt5, exact FP32 g/p!
// ===========================================================================
namespace k1_v5 {
constexpr int BM = 128, BT = 64, NTHR = 256;
constexpr int SMEM_Z = BM * C * 2;          // 32,768 B
constexpr int SMEM_W = 2 * 64 * C * 2;      // 32,768 B
constexpr int SMEM_STG = 2 * 4096;          //  8,192 B
constexpr int SMEM_BIAS = 2 * 256 * 4;      //  2,048 B
constexpr int SMEM = SMEM_Z + SMEM_W + SMEM_STG + SMEM_BIAS;  // 75,776 B x 3 = 227,328 B!
static_assert(SMEM * 3 <= kMaxSmem, "k1_v5 fits 3 CTAs/SM");
}  // namespace k1_v5

__global__ void __launch_bounds__(k1_v5::NTHR, 3)
tm_v5_k1_3cta_np(
    int L, int Ls, int Ts_i, int nchunks_128, float eps_in, FastDiv fdLs,
    const bf* __restrict__ z_in, const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const bf* __restrict__ w1, const float* __restrict__ bg_bias, const float* __restrict__ bp_bias,
    bf* __restrict__ planes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k1_v5;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_128) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sZ = base, sW = sZ + SMEM_Z, sStg = sW + SMEM_W, sBias = sStg + SMEM_STG;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  tc2::trunk::l2_pdl::pdl_wait();
  const int tp_base = tile * BM;
  {
    const RowSpan64Pad sp0 = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
    const RowSpan64Pad sp1 = RowSpan64Pad::make(tp_base + BT, Ts_i, L, Ls, mask_u8, fdLs);
    load_64x128_pad_cp<NTHR, false>(sZ, z_in, sp0, L, mask_u8, tid);
    load_64x128_pad_cp<NTHR, false>(sZ + 16384u, z_in, sp1, L, mask_u8, tid);
  }
  const RowSpan64Pad sp = RowSpan64Pad::make(tp_base + wg * BT, Ts_i, L, Ls, mask_u8, fdLs);
  {
    float* sBG = reinterpret_cast<float*>(raw + (sBias - base));
    sBG[tid] = bg_bias ? __ldg(bg_bias + tid) : 0.f;
    sBG[256 + tid] = bp_bias ? __ldg(bp_bias + tid) : 0.f;
  }
  load_w1_b64_cp<NTHR>(sW, w1, 0, tid);
  cp_commit(); cp_wait<0>(); __syncthreads();

  const bool okA = sp.live(rl, L, mask_u8);
  const bool okB = sp.live(rh, L, mask_u8);
  const uint32_t my_z = sZ + static_cast<uint32_t>(wg * 16384);
  const uint32_t my_stg = sStg + static_cast<uint32_t>(wg * 4096);
  uint8_t* my_z_p = raw + (my_z - base);
  uint8_t* my_stg_p = raw + (my_stg - base);
  ln_row_64_swz(my_z_p, my_z_p + BT * 128, my_z_p, my_z_p + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
  fence_proxy_async(); __syncthreads();

  const StmStageMap32x64 smap = StmStageMap32x64::init(wiw, lane);
  const int tp = sp.tp0 + (smap.rd_seg << 3);

#pragma unroll 1
  for (int bp = 0; bp < 8; ++bp) {
    const int sl = bp & 1;
    const uint32_t wb = sW + static_cast<uint32_t>(sl * 16384);
    if (bp + 1 < 8) {
      load_w1_b64_cp<NTHR>(sW + static_cast<uint32_t>((sl ^ 1) * 16384), w1, bp + 1, tid);
      cp_commit();
    }
    float acc[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_ss_n64<0, 0>(acc, desc_k128(my_z + (kb >> 2) * 8192 + (kb & 3) * 32),
                       desc_k128(wb + (kb >> 2) * 8192 + (kb & 3) * 32), kb ? 1u : 0u);
    }
    wg_commit(); wg_wait<0>(); fence_regs(acc);
    const float* sBG = reinterpret_cast<const float*>(raw + (sBias - base)) + 32 * bp + 2 * t4;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int q0 = 2 * hh, q1 = q0 + 1;
      float2 gv = *reinterpret_cast<const float2*>(sBG + 8 * q0);
      float2 pv = *reinterpret_cast<const float2*>(sBG + 256 + 8 * q0);
      const uint32_t p0a = okA ? mul_bf16x2(pack2(sigmoid_f32(acc[4 * q0 + 0] + gv.x), sigmoid_f32(acc[4 * q0 + 1] + gv.y)),
                                            pack2(acc[4 * (q0 + 4) + 0] + pv.x, acc[4 * (q0 + 4) + 1] + pv.y)) : 0u;
      const uint32_t p0b = okB ? mul_bf16x2(pack2(sigmoid_f32(acc[4 * q0 + 2] + gv.x), sigmoid_f32(acc[4 * q0 + 3] + gv.y)),
                                            pack2(acc[4 * (q0 + 4) + 2] + pv.x, acc[4 * (q0 + 4) + 3] + pv.y)) : 0u;
      gv = *reinterpret_cast<const float2*>(sBG + 8 * q1);
      pv = *reinterpret_cast<const float2*>(sBG + 256 + 8 * q1);
      const uint32_t p1a = okA ? mul_bf16x2(pack2(sigmoid_f32(acc[4 * q1 + 0] + gv.x), sigmoid_f32(acc[4 * q1 + 1] + gv.y)),
                                            pack2(acc[4 * (q1 + 4) + 0] + pv.x, acc[4 * (q1 + 4) + 1] + pv.y)) : 0u;
      const uint32_t p1b = okB ? mul_bf16x2(pack2(sigmoid_f32(acc[4 * q1 + 2] + gv.x), sigmoid_f32(acc[4 * q1 + 3] + gv.y)),
                                            pack2(acc[4 * (q1 + 4) + 2] + pv.x, acc[4 * (q1 + 4) + 3] + pv.y)) : 0u;
      smap.emit_half(my_stg, hh, p0a, p0b, p1a, p1b);
    }
    named_sync(1 + wg, 128);
    if (tp < Ts_i) {
      const int c0 = (bp << 5) + smap.rd_chan0;
      st_g_u4_el(planes + static_cast<long>(c0) * Ts_i + tp, smap.fetch_lo(my_stg_p));
      st_g_u4_el(planes + static_cast<long>(c0 + 4) * Ts_i + tp, smap.fetch_hi(my_stg_p));
    }
    if (bp + 1 < 8) { cp_wait<0>(); fence_proxy_async(); __syncthreads(); }
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// K3-2WG-2CTA (non-persistent grid=nchunks_64, 128 regs/thr, 0 spills, 2 WGs, sW=32K!)
// Pure SS m64n64 + overlapped Wo load + optional SAVE_GP!
namespace k3_v5 {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_W = C * C * 2;           // 32,768 B
constexpr int SMEM_Z = BT * C * 2;          // 16,384 B
constexpr int SMEM_T = BT * C * 2;          // 16,384 B
constexpr int SMEM = SMEM_W + SMEM_Z + SMEM_T;  // 65,536 B (x2=131K, x3=196K!)
static_assert(SMEM * 3 <= kMaxSmem, "k3_v5 fits 3 CTAs/SM");
}  // namespace k3_v5

// 2-CTA/SM K3 keeps raw z_in resident in sZRaw (eliminates duplicate z_in HBM load!).
namespace k3_v5_2cta {
constexpr int SMEM = k3_v5::SMEM + k3_v5::SMEM_Z;  // 81,920 B (x2 = 163,840 B <= 232,448 B!)
static_assert(SMEM * 2 <= kMaxSmem, "k3_v5_2cta fits 2 CTAs/SM");
}  // namespace k3_v5_2cta

template <bool ADD_RES, bool HAS_DROP, bool EVICT_TRI, bool SAVE_GP>
__global__ void __launch_bounds__(k3_v5::NTHR, 2)
tm_v5_k3_2wg_2cta(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const bf* __restrict__ tri, const bf* __restrict__ z_in,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo, const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ g_out_cache, bf* __restrict__ y_proj_cache,
    bf* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k3_v5;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sW = base, sZ = sW + SMEM_W, sTri = sZ + SMEM_Z, sZRaw = sTri + SMEM_T;
  uint8_t* sw_p = raw + (sW - base);
  uint8_t* sz_p = raw + (sZ - base);
  uint8_t* szraw_p = raw + (sZRaw - base);
  uint8_t* stri_p = raw + (sTri - base);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const uint32_t w_nh = static_cast<uint32_t>(wg * 8192);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  tc2::trunk::l2_pdl::pdl_wait();
  const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
  const bool okA = sp.live(rl, L, mask_u8);
  const bool okB = sp.live(rh, L, mask_u8);

  // Single z_in HBM load: keep pristine raw z_in in sZRaw when ADD_RES=true!
  load_64x128_pad_cp<NTHR, false>(ADD_RES ? sZRaw : sZ, z_in, sp, L, mask_u8, tid);
  load_tri_128x64_pad_cp<NTHR, EVICT_TRI>(sTri, tri, tile * BT, Ts_i, tid);
  load_w128_cp<NTHR>(sW, wgo, tid);
  cp_commit(); cp_wait<0>(); fence_proxy_async(); __syncthreads();

  if (wg == 0) {
    const uint8_t* ln_src = ADD_RES ? szraw_p : sz_p;
    ln_row_64_swz(ln_src, ln_src + BT * 128, sz_p, sz_p + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
  } else {
    float mu_d[2], rs_d[2];
    ln_tri_64_to_row<true>(sTri, sTri, go, bo_ln, wiw, lane, eps_out, okA, okB, mu_d, rs_d, 2);
  }
  fence_proxy_async(); __syncthreads();

  float accG[32];
  wg_fence();
  mma_ss_n64_c<0, 0, 0>(accG, desc_k128(sZ), desc_k128(sW + w_nh));
#pragma unroll
  for (int kb = 1; kb < 8; ++kb) {
    mma_ss_n64_c<0, 0, 1>(accG, desc_k128(sZ + (kb >> 2) * 8192 + (kb & 3) * 32),
                          desc_k128(sW + w_nh + (kb >> 2) * 16384 + (kb & 3) * 32));
  }
  wg_commit(); wg_wait<0>(); fence_regs(accG); __syncthreads();

  // Overlap Wo load with sigmoid_f32 (raw z_in already resident in sZRaw — zero HBM reload!).
  load_w128_cp<NTHR>(sW, wo, tid);
  cp_commit();

  uint32_t g_pk[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = wg * 64 + 8 * i + 2 * t4;
    const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
    g_pk[2 * i + 0] = okA ? pack2(sigmoid_f32(accG[4 * i + 0] + bgv.x), sigmoid_f32(accG[4 * i + 1] + bgv.y)) : 0u;
    g_pk[2 * i + 1] = okB ? pack2(sigmoid_f32(accG[4 * i + 2] + bgv.x), sigmoid_f32(accG[4 * i + 3] + bgv.y)) : 0u;
  }
  cp_wait<0>(); fence_proxy_async(); __syncthreads();

  float accP[32];
  wg_fence();
  mma_ss_n64_c<0, 0, 0>(accP, desc_k128(sTri), desc_k128(sW + w_nh));
#pragma unroll
  for (int kb = 1; kb < 8; ++kb) {
    mma_ss_n64_c<0, 0, 1>(accP, desc_k128(sTri + (kb >> 2) * 8192 + (kb & 3) * 32),
                          desc_k128(sW + w_nh + (kb >> 2) * 16384 + (kb & 3) * 32));
  }
  wg_commit(); wg_wait<0>(); fence_regs(accP); __syncthreads();

  if constexpr (SAVE_GP) {
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      stsm_x4(sTri + w_nh + swz128(lrow, (2 * kq + lcol8) * 16),
              g_pk[4 * kq + 0], g_pk[4 * kq + 1], g_pk[4 * kq + 2], g_pk[4 * kq + 3]);
    }
  }
  const int jA = sp.j_of(rl), jB = sp.j_of(rh);
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    const uint32_t loc = w_nh + swz128(lrow, (2 * kq + lcol8) * 16);
    uint32_t z4[4], o4[4], p4[4];
    if constexpr (ADD_RES) ldsm_x4(sZRaw + loc, z4);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
      const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
      const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * C + col) : 0u;
      const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * C + col) : 0u;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int e = 2 * sub + hf;
        if (!(hf ? okB : okA)) { o4[e] = 0u; p4[e] = 0u; continue; }
        const uint32_t pv = pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y);
        p4[e] = pv;
        uint32_t opk = mul_bf16x2(pv, g_pk[2 * i + hf]);
        if constexpr (HAS_DROP) {
          const float2 ov = bf2f(opk);
          const uint16_t k2 = hf ? k2B : k2A;
          opk = pack2(apply_drop_f32(ov.x, static_cast<uint8_t>(k2 & 0xffu), kr),
                      apply_drop_f32(ov.y, static_cast<uint8_t>(k2 >> 8), kr));
        }
        if constexpr (ADD_RES) opk = add_bf16x2(opk, z4[e]);
        o4[e] = opk;
      }
    }
    stsm_x4(sW + loc, o4[0], o4[1], o4[2], o4[3]);
    if constexpr (SAVE_GP) stsm_x4(sW + 16384u + loc, p4[0], p4[1], p4[2], p4[3]);
  }
  __syncthreads();
  store_64x128_pad_swz<NTHR, false, true>(z_out, sw_p, sw_p + BT * 128, sp, L, tid);
  if constexpr (SAVE_GP) {
    store_64x128_pad_swz<NTHR, false, true>(g_out_cache, stri_p, stri_p + BT * 128, sp, L, tid);
    store_64x128_pad_swz<NTHR, false, true>(y_proj_cache, sw_p + 16384u, sw_p + 16384u + BT * 128, sp, L, tid);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// K3-2WG-3CTA (BM=64, 2 WGs, 3 CTAs/SM = 396 CTAs, 24 warps/SM, m64n32 -> 0 spills @ 80 regs/thr!)
template <bool ADD_RES, bool HAS_DROP, bool EVICT_TRI, bool SAVE_GP>
__global__ void __launch_bounds__(k3_v5::NTHR, 3)
tm_v5_k3_2wg_3cta(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, float eps_out, FastDiv fdLs,
    const bf* __restrict__ tri, const bf* __restrict__ z_in,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo, const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ g_out_cache, bf* __restrict__ y_proj_cache,
    bf* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k3_v5;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sW = base, sZ = base + SMEM_W, sTri = base + SMEM_W + SMEM_Z;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const uint32_t w_nh = static_cast<uint32_t>(wg * 8192);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  bool okA, okB;
  tc2::trunk::l2_pdl::pdl_wait();
  {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    okA = sp.live(rl, L, mask_u8);
    okB = sp.live(rh, L, mask_u8);
    load_64x128_pad_cp<NTHR, false>(sZ, z_in, sp, L, mask_u8, tid);
  }
  load_tri_128x64_pad_cp<NTHR, EVICT_TRI>(sTri, tri, tile * BT, Ts_i, tid);
  load_w128_cp<NTHR>(sW, wgo, tid);
  cp_commit(); cp_wait<0>(); fence_proxy_async(); __syncthreads();

  if (wg == 0) {
    uint8_t* sz_p = raw + SMEM_W;
    ln_row_64_swz(sz_p, sz_p + BT * 128, sz_p, sz_p + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
  } else {
    float mu_d[2], rs_d[2];
    ln_tri_64_to_row<true>(sTri, sTri, go, bo_ln, wiw, lane, eps_out, okA, okB, mu_d, rs_d, 2);
  }
  fence_proxy_async(); __syncthreads();

  // Compute gate in 2x m64n32 halves (16 regs live instead of 32!) -> pack into g_pk[16]
  uint32_t g_pk[16];
#pragma unroll
  for (int sh = 0; sh < 2; ++sh) {
    float ag[16];
    const uint32_t w_sub = w_nh + static_cast<uint32_t>(sh * 4096);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      if (kb == 0)
        mma_ss_n32_c<0, 0, 0>(ag, desc_k128(sZ), desc_k128(sW + w_sub));
      else
        mma_ss_n32_c<0, 0, 1>(ag, desc_k128(sZ + (kb >> 2) * 8192 + (kb & 3) * 32),
                              desc_k128(sW + w_sub + (kb >> 2) * 16384 + (kb & 3) * 32));
    }
    wg_commit(); wg_wait<0>(); fence_regs(ag);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = wg * 64 + sh * 32 + 8 * i + 2 * t4;
      const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
      g_pk[sh * 8 + 2 * i + 0] = okA ? pack2(sigmoid_f32(ag[4 * i + 0] + bgv.x), sigmoid_f32(ag[4 * i + 1] + bgv.y)) : 0u;
      g_pk[sh * 8 + 2 * i + 1] = okB ? pack2(sigmoid_f32(ag[4 * i + 2] + bgv.x), sigmoid_f32(ag[4 * i + 3] + bgv.y)) : 0u;
    }
  }
  __syncthreads();
  load_w128_cp<NTHR>(sW, wo, tid);
  if constexpr (ADD_RES) {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    load_64x128_pad_cp<NTHR, true>(sZ, z_in, sp, L, mask_u8, tid);
  }
  cp_commit();
  cp_wait<0>(); fence_proxy_async(); __syncthreads();

  // Compute proj in 2x m64n32 halves; recompute lane/row indices & pack ok/jAB
  // so 2x m64n32 keeps peak speed AND targets 0 B stack/spills @ 80 regs/thr!
  static_assert(!SAVE_GP, "k3_2wg_3cta is rec0 (SAVE_GP=false); use k3_2wg_2cta for SAVE_GP=true");
  const uint32_t ok_pk = (okA ? 1u : 0u) | (okB ? 2u : 0u);
  uint32_t j_pk = 0u;
  if constexpr (HAS_DROP) {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    j_pk = static_cast<uint32_t>(sp.j_of(rl)) | (static_cast<uint32_t>(sp.j_of(rh)) << 16);
  }
  const int w_off = (tid >> 7) * 8192;
#pragma unroll
  for (int sh = 0; sh < 2; ++sh) {
    float ap[16];
    const uint32_t w_sub = static_cast<uint32_t>(w_off + sh * 4096);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      if (kb == 0)
        mma_ss_n32_c<0, 0, 0>(ap, desc_k128(sTri), desc_k128(sW + w_sub));
      else
        mma_ss_n32_c<0, 0, 1>(ap, desc_k128(sTri + (kb >> 2) * 8192 + (kb & 3) * 32),
                              desc_k128(sW + w_sub + (kb >> 2) * 16384 + (kb & 3) * 32));
    }
    wg_commit(); wg_wait<0>(); fence_regs(ap);
    const int e_tid = threadIdx.x, e_wg = e_tid >> 7, e_wiw = (e_tid >> 5) & 3, e_ln = e_tid & 31;
    const int e_lrow = 16 * e_wiw + (e_ln & 7) + 8 * ((e_ln >> 3) & 1), e_lcol8 = e_ln >> 4, e_t4 = e_ln & 3;
    const uint32_t e_wnh = static_cast<uint32_t>(e_wg * 8192);
    const bool e_okA = (ok_pk & 1u) != 0u, e_okB = (ok_pk & 2u) != 0u;
#pragma unroll
    for (int kq = 0; kq < 2; ++kq) {
      const uint32_t loc = e_wnh + swz128(e_lrow, (2 * (sh * 2 + kq) + e_lcol8) * 16);
      uint32_t buf4[4];
      if constexpr (ADD_RES) ldsm_x4(sZ + loc, buf4);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = 2 * kq + sub, gi_i = sh * 4 + i, col = e_wg * 64 + 8 * gi_i + 2 * e_t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int e = 2 * sub + hf;
          if (!(hf ? e_okB : e_okA)) { buf4[e] = 0u; continue; }
          const uint32_t pv = pack2(ap[4 * i + 2 * hf] + bov.x, ap[4 * i + 2 * hf + 1] + bov.y);
          uint32_t opk = mul_bf16x2(pv, g_pk[2 * gi_i + hf]);
          if constexpr (HAS_DROP) {
            const float2 ov = bf2f(opk);
            const uint32_t jj = hf ? (j_pk >> 16) : (j_pk & 0xffffu);
            const uint16_t k2 = load_keep_u8x2(keep_u8 + jj * C + col);
            opk = pack2(apply_drop_f32(ov.x, static_cast<uint8_t>(k2 & 0xffu), kr),
                        apply_drop_f32(ov.y, static_cast<uint8_t>(k2 >> 8), kr));
          }
          if constexpr (ADD_RES) opk = add_bf16x2(opk, buf4[e]);
          buf4[e] = opk;
        }
      }
      stsm_x4(sZ + loc, buf4[0], buf4[1], buf4[2], buf4[3]);
    }
  }
  __syncthreads();
  {
    const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
    uint8_t* sz_p = raw + SMEM_W;
    store_64x128_pad_swz<NTHR, false, true>(z_out, sz_p, sz_p + BT * 128, sp, L, tid);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// B1-CACHED-2WG-2CTA (non-persistent grid=nchunks_64, 128 regs/thr, 0 spills, 2 WGs, V2 winner!)
template <bool HAS_DROP>
__global__ void __launch_bounds__(k3_v5::NTHR, 2)
tm_v5_b1_cached_2wg_2cta(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_out, FastDiv fdLs,
    const bf* __restrict__ tri, const bf* __restrict__ g_out_cache,
    const bf* __restrict__ y_proj_cache, const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ wo, const bf* __restrict__ wgo,
    const float* __restrict__ go,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dt_out, bf* __restrict__ dxg_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k3_v5;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_64) return;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sW = base, sZ = sW + SMEM_W, sY = sZ + SMEM_Z;
  uint8_t* sz_p = raw + (sZ - base);
  uint8_t* sy_p = raw + (sY - base);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const uint32_t w_nh = static_cast<uint32_t>(wg * 8192);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  const RowSpan64Pad sp = RowSpan64Pad::make(tile * BT, Ts_i, L, Ls, mask_u8, fdLs);
  const bool okA = sp.live(rl, L, mask_u8);
  const bool okB = sp.live(rh, L, mask_u8);

  tc2::trunk::l2_pdl::pdl_wait();
  load_64x128_pad_cp<NTHR, true>(sW, g_out_cache, sp, L, mask_u8, tid);
  load_64x128_pad_cp<NTHR, true>(sW + 16384u, y_proj_cache, sp, L, mask_u8, tid);
  load_64x128_pad_cp<NTHR, true>(sY, dy, sp, L, mask_u8, tid);
  load_tri_128x64_pad_cp<NTHR, true>(sZ, tri, tile * BT, Ts_i, tid);
  cp_commit(); cp_wait<0>(); fence_proxy_async(); __syncthreads();

  const int jA = sp.j_of(rl), jB = sp.j_of(rh);
  uint32_t dp_arr[4][4], dg_arr[4][4];
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    const uint32_t off = w_nh + swz128(lrow, (2 * kq + lcol8) * 16);
    uint32_t g4[4], p4[4], y4[4];
    ldsm_x4(sW + off, g4);
    ldsm_x4(sW + 16384u + off, p4);
    ldsm_x4(sY + off, y4);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int i = 2 * kq + sub, col = wg * 64 + 8 * i + 2 * t4;
      const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * C + col) : 0u;
      const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * C + col) : 0u;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int e = 2 * sub + hf;
        if (!(hf ? okB : okA)) { dp_arr[kq][e] = 0u; dg_arr[kq][e] = 0u; continue; }
        const float2 yv = bf2f(y4[e]);
        float dy0 = yv.x, dy1 = yv.y;
        if constexpr (HAS_DROP) {
          const uint16_t k2 = hf ? k2B : k2A;
          dy0 = apply_drop_f32(dy0, static_cast<uint8_t>(k2 & 0xffu), kr);
          dy1 = apply_drop_f32(dy1, static_cast<uint8_t>(k2 >> 8), kr);
        }
        const float2 gv = bf2f(g4[e]), pv = bf2f(p4[e]);
        dp_arr[kq][e] = pack2(dy0 * gv.x, dy1 * gv.y);
        dg_arr[kq][e] = pack2(dy0 * pv.x * gv.x * (1.f - gv.x), dy1 * pv.y * gv.y * (1.f - gv.y));
      }
    }
  }
  __syncthreads();
  load_w128_cp<NTHR>(sW, wo, tid);
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    stsm_x4(sY + w_nh + swz128(lrow, (2 * kq + lcol8) * 16),
            dp_arr[kq][0], dp_arr[kq][1], dp_arr[kq][2], dp_arr[kq][3]);
  }
  cp_commit(); cp_wait<0>(); fence_proxy_async(); __syncthreads();

  {
    float dn[32];
    wg_fence();
    mma_ss_n64_c<0, 1, 0>(dn, desc_k128(sY), desc_mn128(sW + static_cast<uint32_t>(wg * 16384), 16u));
#pragma unroll
    for (int kb = 1; kb < 8; ++kb) {
      mma_ss_n64_c<0, 1, 1>(dn, desc_k128(sY + (kb >> 2) * 8192 + (kb & 3) * 32),
                            desc_mn128(sW + static_cast<uint32_t>(wg * 16384) + kb * 2048, 16u));
    }
    wg_commit();
    float mu_o[2], rs_o[2];
    ln_tri_stats_only(sZ, wiw, lane, eps_out, okA, okB, mu_o, rs_o);
    wg_wait<0>(); fence_regs(dn);
    b1_ln_out_bwd_write_dt_2wg(dn, sZ, sY, sy_p, go, mu_o, rs_o,
                               dt_out, Ts_i, sp, okA, okB, wg, wiw, lane, 1, 2);
  }
  __syncthreads();
  load_w128_cp<NTHR>(sW, wgo, tid);
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    stsm_x4(sZ + w_nh + swz128(lrow, (2 * kq + lcol8) * 16),
            dg_arr[kq][0], dg_arr[kq][1], dg_arr[kq][2], dg_arr[kq][3]);
  }
  cp_commit(); cp_wait<0>(); fence_proxy_async(); __syncthreads();

  float dxg[32];
  wg_fence();
  mma_ss_n64_c<0, 1, 0>(dxg, desc_k128(sZ), desc_mn128(sW + static_cast<uint32_t>(wg * 16384), 16u));
#pragma unroll
  for (int kb = 1; kb < 8; ++kb) {
    mma_ss_n64_c<0, 1, 1>(dxg, desc_k128(sZ + (kb >> 2) * 8192 + (kb & 3) * 32),
                          desc_mn128(sW + static_cast<uint32_t>(wg * 16384) + kb * 2048, 16u));
  }
  wg_commit(); wg_wait<0>(); fence_regs(dxg);
  __syncthreads();
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    stsm_x4(sZ + w_nh + swz128(lrow, (2 * kq + lcol8) * 16),
            pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]), pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
            pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]), pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
  }
  __syncthreads();
  store_64x128_pad_swz<NTHR, true, false>(dxg_out, sz_p, sz_p + BT * 128, sp, L, tid);
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}



// ---------------------------------------------------------------------------
// GATE 2A: Algebraic B7_alg on Hopper sm_90a (1 WG, 4 CTAs/SM = 528 CTAs!)
//   SMEM: sX(16K) + sXLN(16K) + sW(16K) + sD(4K d + 4K A) = 57,344 B (EXACT same!)
//   Deletes pf[16] + gemm1_n32(pf, sW+8192) + bp_bias! (-25% B7 FLOPs, 0 B spills!)
//   Overlaps load_da_b64(b+1) with wdx wgmma!
//   Identity on sm_90a:
//     K1 stores planes = BF16(BF16(sigmoid_f32(g)) * BF16(p))
//     dp = da * s
//     dg = da * planes * (1 - s)
// ---------------------------------------------------------------------------
template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(b7_bm64::NTHR, 4)
tm_c4_b7alg_bm64_1wg(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg,
    const bf* __restrict__ planes_ab,
    const bf* __restrict__ dl, const bf* __restrict__ dr,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ w1,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    bf* __restrict__ dx_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b7_bm64;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base, sXLN = sX + SMEM_X, sW = sXLN + SMEM_XLN, sD = sW + SMEM_W;
  const uint32_t sA = sD + 4096u;  // 4 KiB d + 4 KiB A inside existing 8 KiB SMEM_D!
  uint8_t* x_p = raw + (sX - base);
  uint8_t* xln_p = raw + (sXLN - base);
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  tc2::trunk::l2_pdl::pdl_wait();

  auto load_da_b64 = [&](int b, int tp_base, const RowSpan64Pad& sp) {
    const bf* d_src = (b < 4) ? dl : dr;
    const bf* a_src = planes_ab + static_cast<long>((b < 4) ? 0 : 128) * Ts_i;
    const int ch_base = (b & 3) * 32;
#pragma unroll 1
    for (int idx = tid; idx < 32 * 8; idx += NTHR) {
      const int ch = idx >> 3, g = idx & 7, tp = tp_base + g * 8;
      const int r0 = g * 8;
      const int col = sp.j_of(r0);
      int valid = (tp < Ts_i && sp.in_L(r0, L)) ? (L - col) : 0;
      if (valid > 8) valid = 8;
      else if (valid < 0) valid = 0;
      const uint32_t sb = static_cast<uint32_t>(valid * 2);
      const long off = static_cast<long>(ch_base + ch) * Ts_i + (sb ? tp : 0);
      const uint32_t soff = swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(g) * 16u);
      cp_async_16b_bytes_ef(sD + soff, d_src + off, sb);
      cp_async_16b_bytes_ef(sA + soff, a_src + off, sb);
    }
  };
  auto gemm1_n32 = [&](float (&ac)[16], uint32_t wb) {
    mma_ss_n32_c<0, 0, 0>(ac, desc_k128(sXLN), desc_k128(wb));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 32u), desc_k128(wb + 32u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 64u), desc_k128(wb + 64u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 96u), desc_k128(wb + 96u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8192u), desc_k128(wb + 4096u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8224u), desc_k128(wb + 4128u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8256u), desc_k128(wb + 4160u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8288u), desc_k128(wb + 4192u));
  };

#pragma unroll 1
  for (int tile = static_cast<int>(blockIdx.x); tile < nchunks_64; tile += static_cast<int>(gridDim.x)) {
    const int tp_base = tile * BT;
    const RowSpan64Pad sp = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
    const bool okA = sp.live(rl, L, mask_u8);
    const bool okB = sp.live(rh, L, mask_u8);

    load_64x128_pad_cp<NTHR, false>(sX, z_in, sp, L, mask_u8, tid);
    load_da_b64(0, tp_base, sp);
    load_w1_b64_gp_split_cp<NTHR>(sW, w1, 0, tid);
    cp_commit(); cp_wait<0>(); fence_proxy_async(); named_sync(1, 128);

    ln_row_64_swz(x_p, x_p + BT * 128, xln_p, xln_p + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
    fence_proxy_async(); named_sync(1, 128);

    float dxn0[32], dxn1[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) { dxn0[i] = 0.f; dxn1[i] = 0.f; }

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      float gf[16];
      wg_fence(); gemm1_n32(gf, sW); wg_commit(); wg_wait<0>(); fence_regs(gf);

      uint32_t dg_a[2][4], dp_a[2][4];
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t off_k = fm.tile_off(kt << 4);
        uint32_t d_in[4], a_in[4];
        ldsm_x4_t(sD + off_k, d_in);
        ldsm_x4_t(sA + off_k, a_in);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int j = kt * 2 + sub;
          const int ch = b * 32 + 8 * j + 2 * t4;
          const float2 gv_b = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
          float th0, th1;
          asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 0] + gv_b.x)));
          asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 1] + gv_b.y)));
          const float ga0 = fmaf(0.5f, th0, 0.5f), ga1 = fmaf(0.5f, th1, 0.5f);
          const float oa0 = fmaf(-0.5f, th0, 0.5f), oa1 = fmaf(-0.5f, th1, 0.5f);
          if (okA) {
            const float2 da = bf2f(d_in[2 * sub + 0]);
            const float2 av = bf2f(a_in[2 * sub + 0]);
            dp_a[kt][2 * sub + 0] = pack2(da.x * ga0, da.y * ga1);
            dg_a[kt][2 * sub + 0] = pack2(da.x * av.x * oa0, da.y * av.y * oa1);
          } else {
            dp_a[kt][2 * sub + 0] = 0u; dg_a[kt][2 * sub + 0] = 0u;
          }
          asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 2] + gv_b.x)));
          asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 3] + gv_b.y)));
          const float gb0 = fmaf(0.5f, th0, 0.5f), gb1 = fmaf(0.5f, th1, 0.5f);
          const float ob0 = fmaf(-0.5f, th0, 0.5f), ob1 = fmaf(-0.5f, th1, 0.5f);
          if (okB) {
            const float2 db = bf2f(d_in[2 * sub + 1]);
            const float2 bv = bf2f(a_in[2 * sub + 1]);
            dp_a[kt][2 * sub + 1] = pack2(db.x * gb0, db.y * gb1);
            dg_a[kt][2 * sub + 1] = pack2(db.x * bv.x * ob0, db.y * bv.y * ob1);
          } else {
            dp_a[kt][2 * sub + 1] = 0u; dg_a[kt][2 * sub + 1] = 0u;
          }
        }
      }
      // sD/sA dead now -> prefetch next b's (d, A) overlapping wdx wgmma!
      named_sync(1, 128);
      if (b + 1 < 8) {
        load_da_b64(b + 1, tp_base, sp);
        cp_commit();
      }
      wg_fence();
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t koff = static_cast<uint32_t>(kt * 2048);
        mma_rs_n64_c<1, 1>(dxn0, dg_a[kt], desc_mn128(sW + koff));
        mma_rs_n64_c<1, 1>(dxn1, dg_a[kt], desc_mn128(sW + 4096u + koff));
      }
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t koff = static_cast<uint32_t>(kt * 2048);
        mma_rs_n64_c<1, 1>(dxn0, dp_a[kt], desc_mn128(sW + 8192u + koff));
        mma_rs_n64_c<1, 1>(dxn1, dp_a[kt], desc_mn128(sW + 12288u + koff));
      }
      wg_commit();
      wg_wait<0>();
      if (b + 1 < 8) {
        load_w1_b64_gp_split_cp<NTHR>(sW, w1, b + 1, tid);
        cp_commit();
        cp_wait<0>();
        fence_proxy_async();
        named_sync(1, 128);
      }
    }

    if (dxg != nullptr) load_64x128_pad_cp<NTHR, true>(sXLN, dxg, sp, L, mask_u8, tid);
    if constexpr (ADD_RES) load_64x128_pad_cp<NTHR, true>(sW, dy, sp, L, mask_u8, tid);
    if (dxg != nullptr || ADD_RES) { cp_commit(); cp_wait<0>(); fence_proxy_async(); named_sync(1, 128); }
    fence_regs(dxn0); fence_regs(dxn1);
    if (dxg != nullptr) {
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        float (&dn)[32] = pp ? dxn1 : dxn0;
        const uint32_t xp = sXLN + static_cast<uint32_t>(pp * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t gk[4]; ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), gk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = 2 * kq + (e >> 1), hf = e & 1;
            if (hf ? okB : okA) {
              const float2 gv = bf2f(gk[e]);
              dn[4 * i + 2 * hf] += gv.x; dn[4 * i + 2 * hf + 1] += gv.y;
            }
          }
        }
      }
    }
    constexpr float invC = 1.f / 128.f;
    float sx[2] = {0.f, 0.f}, qx[2] = {0.f, 0.f};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4]; ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hf = e & 1;
          if (hf ? okB : okA) {
            const float2 v = bf2f(xk[e]);
            sx[hf] += v.x + v.y; qx[hf] = fmaf(v.x, v.x, fmaf(v.y, v.y, qx[hf]));
          }
        }
      }
    }
    const float qsx0 = quad_sum(sx[0]), qsx1 = quad_sum(sx[1]);
    const float qqx0 = quad_sum(qx[0]), qqx1 = quad_sum(qx[1]);
    const float mu[2] = {okA ? (qsx0 * invC) : 0.f, okB ? (qsx1 * invC) : 0.f};
    float var[2] = {okA ? fmaf(qqx0, invC, -(mu[0] * mu[0])) : 0.f,
                    okB ? fmaf(qqx1, invC, -(mu[1] * mu[1])) : 0.f};
    if (__syncthreads_or((okA && var[0] < 0.01f * mu[0] * mu[0]) || (okB && var[1] < 0.01f * mu[1] * mu[1]))) {
      float vx[2] = {0.f, 0.f};
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t xk[4]; ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hf = e & 1;
            if (hf ? okB : okA) {
              const float2 v = bf2f(xk[e]);
              const float d0 = v.x - mu[hf], d1 = v.y - mu[hf];
              vx[hf] = fmaf(d0, d0, fmaf(d1, d1, vx[hf]));
            }
          }
        }
      }
      const float qv0 = quad_sum(vx[0]), qv1 = quad_sum(vx[1]);
      var[0] = okA ? (qv0 * invC) : 0.f; var[1] = okB ? (qv1 * invC) : 0.f;
    }
    const float rs[2] = {okA ? rsqrt_approx_f32(fmaxf(var[0], 0.f) + eps_in) : 0.f,
                         okB ? rsqrt_approx_f32(fmaxf(var[1], 0.f) + eps_in) : 0.f};
    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      float (&dn)[32] = pp ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4]; ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1, col = pp * 64 + 8 * i + 2 * t4;
          const float2 gm = __ldg(reinterpret_cast<const float2*>(gi + col));
          const float2 v = (hf ? okB : okA) ? bf2f(xk[e]) : make_float2(0.f, 0.f);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
          dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
          m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
        }
      }
    }
    const float c1[2] = {quad_sum(m1[0]) * invC, quad_sum(m1[1]) * invC};
    const float c2[2] = {quad_sum(m2[0]) * invC, quad_sum(m2[1]) * invC};
    named_sync(1, 128);
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      float (&dn)[32] = pp ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
      const uint32_t xln_pp = sXLN + static_cast<uint32_t>(pp * 8192);
      const uint32_t dy_pp = sW + static_cast<uint32_t>(pp * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4], yk[4], out4[4];
        const uint32_t off = swz128(lrow, (2 * kq + lcol8) * 16);
        ldsm_x4(xp + off, xk);
        if constexpr (ADD_RES) ldsm_x4(dy_pp + off, yk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1;
          if (!(hf ? okB : okA)) { out4[e] = 0u; continue; }
          const float2 v = bf2f(xk[e]);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          const float o0 = rs[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]);
          const float o1 = rs[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]);
          if constexpr (ADD_RES) {
            const float2 rv = bf2f(yk[e]);
            if constexpr (PRESERVE_FP32_RES) out4[e] = pack2(o0 + rv.x, o1 + rv.y);
            else out4[e] = pack2(bf16_rn(o0) + rv.x, bf16_rn(o1) + rv.y);
          } else out4[e] = pack2(o0, o1);
        }
        stsm_x4(xln_pp + off, out4[0], out4[1], out4[2], out4[3]);
      }
    }
    named_sync(1, 128);
    if constexpr (!ADD_DZ) {
      store_64x128_pad_swz<128, false, true>(dx_out, xln_p, xln_p + BT * 128, sp, L, tid);
    } else {
#pragma unroll 1
      for (int ix = tid; ix < 64 * 16; ix += 128) {
        const int r = ix >> 4, cg = ix & 15;
        if (sp.in_L(r, L)) {
          uint4* dst = reinterpret_cast<uint4*>(dx_out + static_cast<long>(sp.z_idx(r, L)) * C + cg * 8);
          if (!sp.live(r, L, mask_u8)) st_g_u4_ef(dst, make_uint4(0u, 0u, 0u, 0u));
          else {
            const uint4 pv = *dst;
            const uint8_t* sp_p = (cg < 8) ? xln_p : (xln_p + BT * 128);
            const uint4 nv = *reinterpret_cast<const uint4*>(sp_p + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(cg & 7) * 16u));
            st_g_u4_ef(dst, make_uint4(add_bf16x2(pv.x, nv.x), add_bf16x2(pv.y, nv.y),
                                       add_bf16x2(pv.z, nv.z), add_bf16x2(pv.w, nv.w)));
          }
        }
      }
    }
    named_sync(1, 128);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

// ---------------------------------------------------------------------------
// W11-7 Design A2: B7_alg 4-CTA/SM Half-Panel Reuse (57,344 B SMEM, 0 extra SMEM!)
// Releases gate half sW[0..8K) after wg_wait<1>() to overlap w1_gate(b+1) with
// proj MMA, and overlaps w1_proj(b+1) with gemm1_n32(gf) + ldsm/tanh + gate MMA!
// ---------------------------------------------------------------------------
template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(b7_bm64::NTHR, 4)
tm_c4_b7alg_bm64_1wg_hp(
    int L, int Ls, int Ts_i, int nchunks_64, float eps_in, FastDiv fdLs,
    const bf* __restrict__ z_in, const bf* __restrict__ dxg,
    const bf* __restrict__ planes_ab,
    const bf* __restrict__ dl, const bf* __restrict__ dr,
    const bf* __restrict__ dy, const uint8_t* __restrict__ mask_u8,
    const bf* __restrict__ w1,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    bf* __restrict__ dx_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b7_bm64;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base, sXLN = sX + SMEM_X, sW = sXLN + SMEM_XLN, sD = sW + SMEM_W;
  const uint32_t sA = sD + 4096u;
  uint8_t* x_p = raw + (sX - base);
  uint8_t* xln_p = raw + (sXLN - base);
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const WgmmaFragMap fm = WgmmaFragMap::init(wiw, lane);
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  tc2::trunk::l2_pdl::pdl_wait();

  auto load_da_b64 = [&](int b, int tp_base, const RowSpan64Pad& sp) {
    const bf* d_src = (b < 4) ? dl : dr;
    const bf* a_src = planes_ab + static_cast<long>((b < 4) ? 0 : 128) * Ts_i;
    const int ch_base = (b & 3) * 32;
#pragma unroll 1
    for (int idx = tid; idx < 32 * 8; idx += NTHR) {
      const int ch = idx >> 3, g = idx & 7, tp = tp_base + g * 8;
      const int r0 = g * 8;
      const int col = sp.j_of(r0);
      int valid = (tp < Ts_i && sp.in_L(r0, L)) ? (L - col) : 0;
      if (valid > 8) valid = 8;
      else if (valid < 0) valid = 0;
      const uint32_t sb = static_cast<uint32_t>(valid * 2);
      const long off = static_cast<long>(ch_base + ch) * Ts_i + (sb ? tp : 0);
      const uint32_t soff = swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(g) * 16u);
      cp_async_16b_bytes_ef(sD + soff, d_src + off, sb);
      cp_async_16b_bytes_ef(sA + soff, a_src + off, sb);
    }
  };
  auto gemm1_n32 = [&](float (&ac)[16], uint32_t wb) {
    mma_ss_n32_c<0, 0, 0>(ac, desc_k128(sXLN), desc_k128(wb));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 32u), desc_k128(wb + 32u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 64u), desc_k128(wb + 64u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 96u), desc_k128(wb + 96u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8192u), desc_k128(wb + 4096u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8224u), desc_k128(wb + 4128u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8256u), desc_k128(wb + 4160u));
    mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8288u), desc_k128(wb + 4192u));
  };

#pragma unroll 1
  for (int tile = static_cast<int>(blockIdx.x); tile < nchunks_64; tile += static_cast<int>(gridDim.x)) {
    const int tp_base = tile * BT;
    const RowSpan64Pad sp = RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
    const bool okA = sp.live(rl, L, mask_u8);
    const bool okB = sp.live(rh, L, mask_u8);

    load_64x128_pad_cp<NTHR, false>(sX, z_in, sp, L, mask_u8, tid);
    load_da_b64(0, tp_base, sp);
    load_w1_b64_half_cp<NTHR, 0>(sW, w1, 0, tid);
    cp_commit();
    load_w1_b64_half_cp<NTHR, 1>(sW + 8192u, w1, 0, tid);
    cp_commit();
    cp_wait<1>(); fence_proxy_async(); named_sync(1, 128);

    ln_row_64_swz(x_p, x_p + BT * 128, xln_p, xln_p + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
    fence_proxy_async(); named_sync(1, 128);

    float dxn0[32], dxn1[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) { dxn0[i] = 0.f; dxn1[i] = 0.f; }

#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
      // On entry: sD/sA(b) and sW_gate(b) are ready; sW_proj(b) may still be in flight (<=1 cp group).
      float gf[16];
      wg_fence(); gemm1_n32(gf, sW); wg_commit(); wg_wait<0>(); fence_regs(gf);

      uint32_t dg_a[2][4], dp_a[2][4];
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t off_k = fm.tile_off(kt << 4);
        uint32_t d_in[4], a_in[4];
        ldsm_x4_t(sD + off_k, d_in);
        ldsm_x4_t(sA + off_k, a_in);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int j = kt * 2 + sub;
          const int ch = b * 32 + 8 * j + 2 * t4;
          const float2 gv_b = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
          float th0, th1;
          asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 0] + gv_b.x)));
          asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 1] + gv_b.y)));
          const float ga0 = fmaf(0.5f, th0, 0.5f), ga1 = fmaf(0.5f, th1, 0.5f);
          const float oa0 = fmaf(-0.5f, th0, 0.5f), oa1 = fmaf(-0.5f, th1, 0.5f);
          if (okA) {
            const float2 da = bf2f(d_in[2 * sub + 0]);
            const float2 av = bf2f(a_in[2 * sub + 0]);
            dp_a[kt][2 * sub + 0] = pack2(da.x * ga0, da.y * ga1);
            dg_a[kt][2 * sub + 0] = pack2(da.x * av.x * oa0, da.y * av.y * oa1);
          } else {
            dp_a[kt][2 * sub + 0] = 0u; dg_a[kt][2 * sub + 0] = 0u;
          }
          asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(0.5f * (gf[4 * j + 2] + gv_b.x)));
          asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(0.5f * (gf[4 * j + 3] + gv_b.y)));
          const float gb0 = fmaf(0.5f, th0, 0.5f), gb1 = fmaf(0.5f, th1, 0.5f);
          const float ob0 = fmaf(-0.5f, th0, 0.5f), ob1 = fmaf(-0.5f, th1, 0.5f);
          if (okB) {
            const float2 db = bf2f(d_in[2 * sub + 1]);
            const float2 bv = bf2f(a_in[2 * sub + 1]);
            dp_a[kt][2 * sub + 1] = pack2(db.x * gb0, db.y * gb1);
            dg_a[kt][2 * sub + 1] = pack2(db.x * bv.x * ob0, db.y * bv.y * ob1);
          } else {
            dp_a[kt][2 * sub + 1] = 0u; dg_a[kt][2 * sub + 1] = 0u;
          }
        }
      }
      // Wait for sW_proj(b) before overwriting sD/sA or issuing proj MMA.
      // sD/sA(b) are dead after ldsm_x4_t above.
      cp_wait<0>(); fence_proxy_async(); named_sync(1, 128);
      if (b + 1 < 8) {
        load_da_b64(b + 1, tp_base, sp);
        cp_commit();  // Group 0: da(b+1)
      }
      wg_fence();
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t koff = static_cast<uint32_t>(kt * 2048);
        mma_rs_n64_c<1, 1>(dxn0, dg_a[kt], desc_mn128(sW + koff));
        mma_rs_n64_c<1, 1>(dxn1, dg_a[kt], desc_mn128(sW + 4096u + koff));
      }
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t koff = static_cast<uint32_t>(kt * 2048);
        mma_rs_n64_c<1, 1>(dxn0, dp_a[kt], desc_mn128(sW + 8192u + koff));
        mma_rs_n64_c<1, 1>(dxn1, dp_a[kt], desc_mn128(sW + 12288u + koff));
      }
      wg_commit();
      // Release gate half sW[0..8K) immediately after gate MMA finishes!
      wg_wait<1>();
      named_sync(1, 128);
      if (b + 1 < 8) {
        load_w1_b64_half_cp<NTHR, 0>(sW, w1, b + 1, tid);
        cp_commit();  // Groups in flight: [da(b+1), w1_gate(b+1)]
      }
      // Wait for proj MMA to finish -> sW[8K..16K) is now dead!
      wg_wait<0>();
      named_sync(1, 128);
      if (b + 1 < 8) {
        load_w1_b64_half_cp<NTHR, 1>(sW + 8192u, w1, b + 1, tid);
        cp_commit();  // Groups in flight: [da(b+1), w1_gate(b+1), w1_proj(b+1)]
        // Wait for da(b+1) & w1_gate(b+1); leave w1_proj(b+1) overlapping next gemm1_n32 + ldsm/tanh!
        cp_wait<1>();
        fence_proxy_async();
        named_sync(1, 128);
      }
    }

    if (dxg != nullptr) load_64x128_pad_cp<NTHR, true>(sXLN, dxg, sp, L, mask_u8, tid);
    if constexpr (ADD_RES) load_64x128_pad_cp<NTHR, true>(sW, dy, sp, L, mask_u8, tid);
    if (dxg != nullptr || ADD_RES) { cp_commit(); cp_wait<0>(); fence_proxy_async(); named_sync(1, 128); }
    fence_regs(dxn0); fence_regs(dxn1);
    if (dxg != nullptr) {
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        float (&dn)[32] = pp ? dxn1 : dxn0;
        const uint32_t xp = sXLN + static_cast<uint32_t>(pp * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t gk[4]; ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), gk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = 2 * kq + (e >> 1), hf = e & 1;
            if (hf ? okB : okA) {
              const float2 gv = bf2f(gk[e]);
              dn[4 * i + 2 * hf] += gv.x; dn[4 * i + 2 * hf + 1] += gv.y;
            }
          }
        }
      }
    }
    constexpr float invC = 1.f / 128.f;
    float sx[2] = {0.f, 0.f}, qx[2] = {0.f, 0.f};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4]; ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hf = e & 1;
          if (hf ? okB : okA) {
            const float2 v = bf2f(xk[e]);
            sx[hf] += v.x + v.y; qx[hf] = fmaf(v.x, v.x, fmaf(v.y, v.y, qx[hf]));
          }
        }
      }
    }
    const float qsx0 = quad_sum(sx[0]), qsx1 = quad_sum(sx[1]);
    const float qqx0 = quad_sum(qx[0]), qqx1 = quad_sum(qx[1]);
    const float mu[2] = {okA ? (qsx0 * invC) : 0.f, okB ? (qsx1 * invC) : 0.f};
    float var[2] = {okA ? fmaf(qqx0, invC, -(mu[0] * mu[0])) : 0.f,
                    okB ? fmaf(qqx1, invC, -(mu[1] * mu[1])) : 0.f};
    if (__syncthreads_or((okA && var[0] < 0.01f * mu[0] * mu[0]) || (okB && var[1] < 0.01f * mu[1] * mu[1]))) {
      float vx[2] = {0.f, 0.f};
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t xk[4]; ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hf = e & 1;
            if (hf ? okB : okA) {
              const float2 v = bf2f(xk[e]);
              const float d0 = v.x - mu[hf], d1 = v.y - mu[hf];
              vx[hf] = fmaf(d0, d0, fmaf(d1, d1, vx[hf]));
            }
          }
        }
      }
      const float qv0 = quad_sum(vx[0]), qv1 = quad_sum(vx[1]);
      var[0] = okA ? (qv0 * invC) : 0.f; var[1] = okB ? (qv1 * invC) : 0.f;
    }
    const float rs[2] = {okA ? rsqrt_approx_f32(fmaxf(var[0], 0.f) + eps_in) : 0.f,
                         okB ? rsqrt_approx_f32(fmaxf(var[1], 0.f) + eps_in) : 0.f};
    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      float (&dn)[32] = pp ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4]; ldsm_x4(xp + swz128(lrow, (2 * kq + lcol8) * 16), xk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1, col = pp * 64 + 8 * i + 2 * t4;
          const float2 gm = __ldg(reinterpret_cast<const float2*>(gi + col));
          const float2 v = (hf ? okB : okA) ? bf2f(xk[e]) : make_float2(0.f, 0.f);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
          dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
          m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
        }
      }
    }
    const float c1[2] = {quad_sum(m1[0]) * invC, quad_sum(m1[1]) * invC};
    const float c2[2] = {quad_sum(m2[0]) * invC, quad_sum(m2[1]) * invC};
    named_sync(1, 128);
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      float (&dn)[32] = pp ? dxn1 : dxn0;
      const uint32_t xp = sX + static_cast<uint32_t>(pp * 8192);
      const uint32_t xln_pp = sXLN + static_cast<uint32_t>(pp * 8192);
      const uint32_t dy_pp = sW + static_cast<uint32_t>(pp * 8192);
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t xk[4], yk[4], out4[4];
        const uint32_t off = swz128(lrow, (2 * kq + lcol8) * 16);
        ldsm_x4(xp + off, xk);
        if constexpr (ADD_RES) ldsm_x4(dy_pp + off, yk);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 2 * kq + (e >> 1), hf = e & 1;
          if (!(hf ? okB : okA)) { out4[e] = 0u; continue; }
          const float2 v = bf2f(xk[e]);
          const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
          const float o0 = rs[hf] * (dn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]);
          const float o1 = rs[hf] * (dn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]);
          if constexpr (ADD_RES) {
            const float2 rv = bf2f(yk[e]);
            if constexpr (PRESERVE_FP32_RES) out4[e] = pack2(o0 + rv.x, o1 + rv.y);
            else out4[e] = pack2(bf16_rn(o0) + rv.x, bf16_rn(o1) + rv.y);
          } else out4[e] = pack2(o0, o1);
        }
        stsm_x4(xln_pp + off, out4[0], out4[1], out4[2], out4[3]);
      }
    }
    named_sync(1, 128);
    if constexpr (!ADD_DZ) {
      store_64x128_pad_swz<128, false, true>(dx_out, xln_p, xln_p + BT * 128, sp, L, tid);
    } else {
#pragma unroll 1
      for (int ix = tid; ix < 64 * 16; ix += 128) {
        const int r = ix >> 4, cg = ix & 15;
        if (sp.in_L(r, L)) {
          uint4* dst = reinterpret_cast<uint4*>(dx_out + static_cast<long>(sp.z_idx(r, L)) * C + cg * 8);
          if (!sp.live(r, L, mask_u8)) st_g_u4_ef(dst, make_uint4(0u, 0u, 0u, 0u));
          else {
            const uint4 pv = *dst;
            const uint8_t* sp_p = (cg < 8) ? xln_p : (xln_p + BT * 128);
            const uint4 nv = *reinterpret_cast<const uint4*>(sp_p + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(cg & 7) * 16u));
            st_g_u4_ef(dst, make_uint4(add_bf16x2(pv.x, nv.x), add_bf16x2(pv.y, nv.y),
                                       add_bf16x2(pv.z, nv.z), add_bf16x2(pv.w, nv.w)));
          }
        }
      }
    }
    named_sync(1, 128);
  }
  if (tid == 0) tc2::trunk::l2_pdl::pdl_launch_dependents();
#endif
}

}  // namespace tc2_tm_c4_sm90
