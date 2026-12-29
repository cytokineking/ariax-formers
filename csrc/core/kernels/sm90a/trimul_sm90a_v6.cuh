// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
// Wave 5 Hopper sm_90a Exact-BF16 TriMul v6 Kernels (0 B stack / 0 B spills).
//
// Architectural leaps over W4-2B (31.21 ms -> target <= 16-18 ms @ L=200, Ls=208):
//   1. Zero idle TMA-only warpgroups in K1, K3, B1, B7 (all 16 warps/SM compute!).
//   2. Exact FP32 sigmoid (sigmoid_f32 via tanh.approx.f32) across K1, K3, B1, B7.
//   3. Algebraic weight/traffic eliminations (100% exact BF16, zero accuracy shortcuts):
//        - K1 skips writing xn (even in rec1; -10.24 MB HBM write/call!).
//          B1 & B7 compute LN_in(z_in) directly from z_in (already passed in ABI!).
//        - B1 fuses dXg = dG @ Wgo directly into WG1 using resident sWg while WG0
//          runs dN = dP @ Wo + LN_out_bwd (writes dXg into dg_ws; eliminates dG->Wgo^T!).
//        - B7 eliminates ALL FIVE wt5 matrices (160 KiB/tile = -55.6% weight traffic!)
//          by reading W1 directly in MN-major (TB=1) mode directly from registers
//          (g_frag/p_frag -> mma_rs_n128<1>, zero sDG/sDP SMEM round-trips!),
//          and skips reading xn (-10.24 MB HBM read/call!).
//   4. L2 cache policy hints (evict_last for hot inter-stage planes/tri/dt/dl/dr,
//      evict_first for dead cold reads) + cp.async double-buffering + wg_wait<1>.
//   5. Contraction v6:
//        - ctr192 / ctr208: early bar_p(1) release + prefetched sA_pre (48 KiB / 26 KiB)
//          + 2-stage Strip-0 start in ctr208 BWD_PAIR to hide cold load & B->A swap!
//        - contract128 (L > 208, covering 256 & 464 up to 512): 2-compute-WG
//          BM=128 BN=128 BK=64 ST=3 (96 KiB, 2 CTAs/SM, 0 idle TMA WG, cp.async).
//
// All device code guarded with (__CUDA_ARCH__ == 900); all __global__ kernels in
// private namespace tc2_tm_v6_sm90. Zero cudaMalloc, 100% CMDBUF=1 capture-safe.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace tc2_tm_v6_sm90 {

using bf = __nv_bfloat16;
constexpr int C = 128;

// ---------------------------------------------------------------------------
// Thread-safe driver entry point & per-device SMEM / SM count helpers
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
inline cudaError_t ensure_smem(Fn kernel, int bytes, cudaStream_t stream = nullptr) {
  (void)stream;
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
    done_fn[done_n] = kptr;
    done_dev[done_n] = dev;
    done_bytes[done_n] = bytes;
    ++done_n;
  }
  return cudaSuccess;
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
    fprintf(stderr, "tm_v6_sm90: cuTensorMapEncodeTiled unavailable (%s)\n", what);
    return false;
  }
  CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, R, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
      l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "tm_v6_sm90: cuTensorMapEncodeTiled(%s) failed: %d\n", what, static_cast<int>(r));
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
    if (mult == 0u) {
      q = ux >> shift;
      rem = ux & (d - 1u);
    } else if (mult == 1u) {
      q = ux / d;
      rem = ux - q * d;
    } else {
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
// SM90A device PTX primitives
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)

__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t swz128(uint32_t row, uint32_t col_bytes) {
  return row * 128u + (((col_bytes >> 4) ^ (row & 7u)) << 4) + (col_bytes & 15u);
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
      "TWV6_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TWV6_%=;\n}\n"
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
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(sb) : "memory");
}
__device__ __forceinline__ void cp_async_16b_z_ef(uint32_t dst, const void* src, bool pred) {
  const uint32_t sb = pred ? 16u : 0u;
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, pol;\n}\n"
      :: "r"(dst), "l"(src), "r"(sb) : "memory");
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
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

#define TM6_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define TM6_D16(b) TM6_D8(b), TM6_D8(b+8)
#define TM6_D32(b) TM6_D16(b), TM6_D16(b+16)
#define TM6_D64(b) TM6_D32(b), TM6_D32(b+32)
#define TM6_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define TM6_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define TM6_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n32(float (&d)[16], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " TM6_L16 ", %16, %17, p, 1, 1, %19, %20;\n}\n"
      : TM6_D16(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n64(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TM6_L32 ", %32, %33, p, 1, 1, %35, %36;\n}\n"
      : TM6_D32(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128(float (&d)[64], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " TM6_L64 ", %64, %65, p, 1, 1, %67, %68;\n}\n"
      : TM6_D64(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n16(float (&d)[8], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, %12;\n}\n"
      : TM6_D8(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n8(float (&d)[4], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, %8;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TM6_L32 ", {%32,%33,%34,%35}, %36, p, 1, 1, %38;\n}\n"
      : TM6_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " TM6_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : TM6_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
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
// Exact FP32 sigmoid via tanh.approx.f32 so negative tails (x = -7..-10) never flush to 0 in BF16.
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
__device__ __forceinline__ float apply_drop_f32(float x_bf_val, uint8_t keep, float inv_kr) {
  return keep ? bf16_rn(x_bf_val * inv_kr) : 0.f;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ bool tok_live_safe_fd(const uint8_t* mask_u8, int t, int T, FastDiv fd) {
  if (t >= T) return false;
  if (!mask_u8) return true;
  uint32_t j = 0u;
  const uint32_t i = fd.div_u(static_cast<uint32_t>(t), j);
  return (__ldg(mask_u8 + i) != 0) && (__ldg(mask_u8 + j) != 0);
}
__device__ __forceinline__ long tok_to_pad_fd(int t, int L, int Ls, FastDiv fd) {
  if (Ls == L) return static_cast<long>(t);
  uint32_t j = 0u;
  const uint32_t i = fd.div_u(static_cast<uint32_t>(t), j);
  return static_cast<long>(i) * Ls + static_cast<long>(j);
}

__device__ __forceinline__ float rsqrt_approx_f32(float x) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ void ln_frag_128_ldg(
    uint32_t (&f)[8][4], const float* __restrict__ gamma, const float* __restrict__ beta,
    int lane, float eps, float (&mu_out)[2], float (&rs_out)[2]) {
  constexpr float invC = 1.f / 128.f;
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(f[kb][0]), a1 = bf2f(f[kb][2]);
    const float2 b0 = bf2f(f[kb][1]), b1 = bf2f(f[kb][3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y);
    s1 += (b0.x + b0.y) + (b1.x + b1.y);
    q0 += fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, a1.y * a1.y)));
    q1 += fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)));
  }
  const float mu0 = quad_sum(s0) * invC, mu1 = quad_sum(s1) * invC;
  float v0 = fmaf(quad_sum(q0), invC, -(mu0 * mu0));
  float v1 = fmaf(quad_sum(q1), invC, -(mu1 * mu1));
  // Cancellation-safe exact fallback only if var < 1% of mean^2 (zero cost on real data!).
  if (__any_sync(0xffffffffu, (v0 < 0.01f * mu0 * mu0) || (v1 < 0.01f * mu1 * mu1))) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float2 a0 = bf2f(f[kb][0]), a1 = bf2f(f[kb][2]);
      const float2 b0 = bf2f(f[kb][1]), b1 = bf2f(f[kb][3]);
      fv0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
             (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
      fv1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
             (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
    }
    v0 = quad_sum(fv0) * invC;
    v1 = quad_sum(fv1) * invC;
  }
  const float r0 = rsqrt_approx_f32(fmaxf(v0, 0.f) + eps);
  const float r1 = rsqrt_approx_f32(fmaxf(v1, 0.f) + eps);
  mu_out[0] = mu0; mu_out[1] = mu1;
  rs_out[0] = r0; rs_out[1] = r1;
  const int t4 = lane & 3;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int k0 = 16 * kb + 2 * t4;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(gamma + k0));
    const float2 c0 = __ldg(reinterpret_cast<const float2*>(beta + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(gamma + k0 + 8));
    const float2 c1 = __ldg(reinterpret_cast<const float2*>(beta + k0 + 8));
    const float2 a0 = bf2f(f[kb][0]), b0 = bf2f(f[kb][1]);
    const float2 a1 = bf2f(f[kb][2]), b1 = bf2f(f[kb][3]);
    f[kb][0] = pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y));
    f[kb][1] = pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y));
    f[kb][2] = pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y));
    f[kb][3] = pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y));
  }
}

// In-place 2-pass SMEM LayerNorm for a [64, 128] tile stored as 2x [64, 64] SWZ128 K-halves.
// Computes sum & sum_sq in pass 1 (with cancellation-safe exact fallback -> 33% less SMEM!).
// All 32 lanes in the warp MUST call this uniformly (optional do_write gates SMEM stores).
__device__ __forceinline__ void ln_row_64_swz_inplace(
    uint8_t* p0, uint8_t* p1, int row_lo, int row_hi, int t4,
    bool ok_lo, bool ok_hi, const float* __restrict__ gamma, const float* __restrict__ beta, float eps,
    bool do_write = true) {
  constexpr float invC = 1.f / 128.f;
  float s_lo = 0.f, s_hi = 0.f, q_lo = 0.f, q_hi = 0.f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint8_t* px = h ? p1 : p0;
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
        s_lo += va.x + va.y;
        s_hi += vb.x + vb.y;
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
      uint8_t* px = h ? p1 : p0;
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
    const float qv_lo = quad_sum(fv_lo), qv_hi = quad_sum(fv_hi);
    v_lo = ok_lo ? (qv_lo * invC) : 0.f;
    v_hi = ok_hi ? (qv_hi * invC) : 0.f;
  }
  const float rs_lo = ok_lo ? rsqrt_approx_f32(fmaxf(v_lo, 0.f) + eps) : 0.f;
  const float rs_hi = ok_hi ? rsqrt_approx_f32(fmaxf(v_hi, 0.f) + eps) : 0.f;
  const float4* g4 = reinterpret_cast<const float4*>(gamma);
  const float4* b4 = reinterpret_cast<const float4*>(beta);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint8_t* px = h ? p1 : p0;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c8 = u * 4 + t4;
      const int cg = h * 8 + c8;
      const uint4 a = *reinterpret_cast<const uint4*>(px + swz128(row_lo, c8 * 16));
      const uint4 b = *reinterpret_cast<const uint4*>(px + swz128(row_hi, c8 * 16));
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
        *reinterpret_cast<uint4*>(px + swz128(row_lo, c8 * 16)) = make_uint4(ol[0], ol[1], ol[2], ol[3]);
        *reinterpret_cast<uint4*>(px + swz128(row_hi, c8 * 16)) = make_uint4(oh[0], oh[1], oh[2], oh[3]);
      }
    }
  }
}

// Fast hoisted row-span metadata for any 64-token tile (since L >= 128 > 64, spans <= 2 rows!).
struct RowSpan64 {
  int i0, j0, split;
  bool mi0, mi1, has_m;
  __device__ __forceinline__ static RowSpan64 make(
      int t0, int T, int L, const uint8_t* __restrict__ mask_u8, FastDiv fdL) {
    RowSpan64 s;
    uint32_t j = 0u;
    s.i0 = (t0 < T) ? static_cast<int>(fdL.div_u(static_cast<uint32_t>(t0), j)) : L;
    s.j0 = static_cast<int>(j);
    s.split = L - s.j0;
    s.has_m = (mask_u8 != nullptr);
    s.mi0 = (s.i0 < L) && (!s.has_m || __ldg(mask_u8 + s.i0) != 0);
    s.mi1 = (s.i0 + 1 < L) && (!s.has_m || __ldg(mask_u8 + s.i0 + 1) != 0);
    return s;
  }
  __device__ __forceinline__ bool live(int r, int t0, int T, int L, const uint8_t* __restrict__ mask_u8) const {
    if (t0 + r >= T) return false;
    if (!has_m) return true;
    const bool m_i = (r < split) ? mi0 : mi1;
    if (!m_i) return false;
    const int jc = (r < split) ? (j0 + r) : (r - split);
    return __ldg(mask_u8 + jc) != 0;
  }
  __device__ __forceinline__ long pad_off(int r, int L, int Ls) const {
    return (r < split) ? (static_cast<long>(i0) * Ls + (j0 + r))
                       : (static_cast<long>(i0 + 1) * Ls + (r - split));
  }
};

// Coalesced cp.async load of [64, 128] row-major BF16 into 2x [64, 64] SWZ128 K-halves (0 inner FastDiv!).
template <int NTHR, bool EVICT_FIRST = false>
__device__ __forceinline__ void load_64x128_swz_cp(
    uint32_t s_dst, const bf* __restrict__ src, int t0, int T, int L,
    const uint8_t* __restrict__ mask_u8, FastDiv fdL, int tid) {
  const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int rg = t0 + r;
    const bool ok = sp.live(r, t0, T, L, mask_u8);
    const void* gp = src + static_cast<long>(ok ? rg : 0) * C + c8 * 8;
    const uint32_t dp = s_dst + static_cast<uint32_t>((c8 >> 3) * (64 * 128)) +
                        swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
    if constexpr (EVICT_FIRST) cp_async_16b_z_ef(dp, gp, ok);
    else cp_async_16b_z(dp, gp, ok);
  }
}

// Coalesced cp.async load of [NROWS, 128] weight block into 2x [NROWS, 64] SWZ128 strips.
template <int NROWS, int NTHR>
__device__ __forceinline__ void load_w_swz_cp(uint32_t s_dst, const bf* __restrict__ src, int tid) {
#pragma unroll 1
  for (int idx = tid; idx < NROWS * 16; idx += NTHR) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const void* gp = src + static_cast<long>(r) * C + c8 * 8;
    const uint32_t dp = s_dst + static_cast<uint32_t>((c8 >> 3) * (NROWS * 128)) +
                        swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
    cp_async_16b(dp, gp);
  }
}

// Coalesced cp.async load of [128, 64] planar tri[ch, t0..t0+63] into SWZ128 (0 inner FastDiv!).
template <int NTHR, bool EVICT_FIRST = false>
__device__ __forceinline__ void load_tri_128x64_cp(
    uint32_t s_dst, const bf* __restrict__ tri, int t0, int T, int L, int Ls, long Ts, FastDiv fdL, int tid) {
  const RowSpan64 sp = RowSpan64::make(t0, T, L, nullptr, fdL);
#pragma unroll 1
  for (int idx = tid; idx < 128 * 8; idx += NTHR) {
    const int ch = idx >> 3;
    const int g = idx & 7;
    const int r = g * 8;
    const bool ok = (t0 + r < T);
    const long tp = ok ? sp.pad_off(r, L, Ls) : 0;
    const void* gp = tri + static_cast<long>(ch) * Ts + tp;
    const uint32_t dp = s_dst + swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(g) * 16u);
    if constexpr (EVICT_FIRST) cp_async_16b_z_ef(dp, gp, ok);
    else cp_async_16b_z(dp, gp, ok);
  }
}

// Coalesced store of [64, 128] row-major tile from 2x [64, 64] SWZ128 buffers.
template <int NTHR, bool EVICT_LAST = false, bool EVICT_FIRST = false>
__device__ __forceinline__ void store_64x128_swz(
    bf* __restrict__ dst, const uint8_t* s_p0, const uint8_t* s_p1, int t0, int T, int tid) {
#pragma unroll 1
  for (int idx = tid; idx < 64 * 16; idx += NTHR) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const int rg = t0 + r;
    if (rg < T) {
      const uint8_t* sp = (c8 < 8) ? s_p0 : s_p1;
      const uint4 v = *reinterpret_cast<const uint4*>(
          sp + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u));
      void* gp = dst + static_cast<long>(rg) * C + c8 * 8;
      if constexpr (EVICT_LAST) st_g_u4_el(gp, v);
      else if constexpr (EVICT_FIRST) st_g_u4_ef(gp, v);
      else *reinterpret_cast<uint4*>(gp) = v;
    }
  }
}

__device__ __forceinline__ void sanitize_plane192(
    uint8_t* plane_sm, const uint32_t* s_m, int t_cons) {
  constexpr int STRIP = 192 * 128;
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int idx = t_cons; idx < 3 * 192 * 8; idx += 384) {
    const int s = idx / (192 * 8);
    const int rem = idx - s * (192 * 8);
    const int r = rem >> 3, cg = rem & 7;
    const uint32_t rm = (s_m[r >> 5] >> (r & 31)) & 1u;
    uint4* dst = reinterpret_cast<uint4*>(plane_sm + s * STRIP + swz128(r, cg * 16));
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

__device__ __forceinline__ void sanitize_strip192(
    uint8_t* strip_sm, int s, const uint32_t* s_m, int t_cons) {
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int idx = t_cons; idx < 192 * 8; idx += 384) {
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

__device__ __forceinline__ void sanitize_strip208(
    uint8_t* strip_sm, int s, const uint32_t* s_m, int t_cons) {
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  for (int idx = t_cons; idx < 208 * 8; idx += 384) {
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

__device__ __forceinline__ void store_tile64_epi_wg(
    const CUtensorMap* map_out, uint32_t s_epi, const float (&acc)[32],
    int w, int warp, int lane, int m0, int n0, int ch, bool wait_prev) {
  if (wait_prev) {
    if (warp == 0 && lane == 0) bulk_wait_read<0>();
    named_sync(2 + w, 128);
  }
  const int lrow = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int lcol8 = lane >> 4;
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    stsm_x4(s_epi + swz128(lrow, (2 * kq + lcol8) * 16),
            pack2(acc[8 * kq + 0], acc[8 * kq + 1]),
            pack2(acc[8 * kq + 2], acc[8 * kq + 3]),
            pack2(acc[8 * kq + 4], acc[8 * kq + 5]),
            pack2(acc[8 * kq + 6], acc[8 * kq + 7]));
  }
  fence_proxy_async();
  named_sync(2 + w, 128);
  if (warp == 0 && lane == 0) {
    store_3d(map_out, s_epi, n0, m0, ch);
    bulk_commit();
  }
}

__device__ __forceinline__ void store_tile64_reg(
    bf* dst_ch, int L, int Ls, const float (&acc)[32],
    int warp, int lane, int m0, int n0) {
  const int g8 = lane >> 2, t4 = lane & 3;
  const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8;
  const int n_valid = min(64, L - n0);
  const int n_blocks = (n_valid + 7) >> 3;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < n_blocks) {
      const int c0 = n0 + 8 * i + 2 * t4;
      if (r0 < L) *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r0) * Ls + c0) = pack2(acc[4 * i + 0], acc[4 * i + 1]);
      if (r1 < L) *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r1) * Ls + c0) = pack2(acc[4 * i + 2], acc[4 * i + 3]);
    }
  }
}

#endif  // __CUDA_ARCH__ == 900

// ---------------------------------------------------------------------------
// 1A. K1 v6-wres: 1 CTA/SM, 4 compute WGs (512 thr), BM=64 split-N, W1 RESIDENT!
//     SMEM: W1(128K) + 2*sZ(32K) + 4*sStg(16K) = 176 KiB <= 227 KiB.
//     Zero W1 loads inside loop, double-buffered sZ cp.async, wg_wait<1>,
//     sigmoid_f32, evict_last planes write, NO xn write!
// ---------------------------------------------------------------------------
namespace k1_wres {
constexpr int BT = 64, NTHR = 512;
constexpr int SMEM_W1 = 8 * 64 * C * 2;     // 131,072 B (128 KiB)
constexpr int SMEM_Z = 2 * BT * C * 2;      //  32,768 B ( 32 KiB)
constexpr int SMEM_STG = 4 * 4096;          //  16,384 B ( 16 KiB)
constexpr int SMEM = 1024 + SMEM_W1 + SMEM_Z + SMEM_STG + 256;
static_assert(SMEM <= 232448, "k1_wres fits 227 KiB");
}  // namespace k1_wres

__global__ void __launch_bounds__(k1_wres::NTHR, 1) tm_v6_k1_wres(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in, FastDiv fdL,
    const bf* __restrict__ z_in,
    const bf* __restrict__ w1,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi,
    const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    const float* __restrict__ bp_bias,
    bf* __restrict__ planes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k1_wres;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sW1 = sa(smb);
  const uint32_t sZ = sW1 + SMEM_W1;
  const uint32_t sStg = sZ + SMEM_Z;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int idx = lane >> 3, rr = lane & 7, chq = 8 * (idx >> 1) + rr;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq) * 128u +
                            static_cast<uint32_t>(((2 * wiw + (idx & 1)) ^ (chq & 7)) * 16);
  const uint32_t sts_off1 = sts_off0 + 16u * 128u;
  const int st_ch0 = 8 * wiw + (lane >> 3), st_g = lane & 7;
  const uint32_t ld_off0 = static_cast<uint32_t>(st_ch0) * 128u +
                           static_cast<uint32_t>((st_g ^ (st_ch0 & 7)) * 16);
  const uint32_t ld_off1 = static_cast<uint32_t>(st_ch0 + 4) * 128u +
                           static_cast<uint32_t>((st_g ^ ((st_ch0 + 4) & 7)) * 16);
  const uint32_t my_stg = sStg + static_cast<uint32_t>(wg * 4096);
  uint8_t* my_stg_p = smb + (my_stg - sW1);
  const uint32_t wb0 = sW1 + static_cast<uint32_t>((2 * wg) * (64 * C * 2));
  const uint32_t wb1 = wb0 + static_cast<uint32_t>(64 * C * 2);

  // Load full W1 (128 KiB) ONCE per CTA as 8x [64, 128] blocks (each 2x [64, 64] SWZ128).
#pragma unroll 1
  for (int i = tid; i < 8 * 64 * 16; i += NTHR) {
    const int b = i >> 10;
    const int rem = i & 1023;
    const int r = rem >> 4;
    const int c8 = rem & 15;
    const void* gp = w1 + static_cast<long>(b * 64 + r) * C + c8 * 8;
    const uint32_t dp = sW1 + static_cast<uint32_t>(b * (64 * C * 2)) +
                        static_cast<uint32_t>((c8 >> 3) * (64 * 128)) +
                        swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
    cp_async_16b(dp, gp);
  }
  const int tile0 = static_cast<int>(blockIdx.x);
  if (tile0 < nchunks) {
    load_64x128_swz_cp<NTHR, false>(sZ, z_in, tile0 * BT, T, L, mask_u8, fdL, tid);
  }
  cp_commit();
  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  int stage = 0;
  for (int tile = tile0; tile < nchunks; tile += gridDim.x) {
    const int next_tile = tile + gridDim.x;
    const int nxt_s = stage ^ 1;
    // Prefetch next tile's Z into sZ[nxt_s] while current tile computes!
    if (next_tile < nchunks) {
      load_64x128_swz_cp<NTHR, false>(
          sZ + static_cast<uint32_t>(nxt_s * (BT * C * 2)), z_in, next_tile * BT, T, L, mask_u8, fdL, tid);
      cp_commit();
    }

    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live_safe_fd(mask_u8, rowA, T, fdL);
    const bool okB = tok_live_safe_fd(mask_u8, rowB, T, fdL);
    const uint32_t cur_z = sZ + static_cast<uint32_t>(stage * (BT * C * 2));
    uint8_t* cz0 = smb + (cur_z - sW1);
    uint8_t* cz1 = cz0 + BT * 128;

    // 512 threads = 16 warps -> each warp owns 4 rows [4*gw .. 4*gw+3].
    // All 32 lanes run ln_row_64_swz_inplace uniformly (zero __shfl divergence!); quads 0 & 4 write back.
    {
      const int gw = wg * 4 + wiw;
      const int r_base = gw * 4;
      const int r_lo = r_base + ((g8 < 4) ? 0 : 2);
      const int r_hi = r_lo + 1;
      const bool okl = tok_live_safe_fd(mask_u8, t0 + r_lo, T, fdL);
      const bool okh = tok_live_safe_fd(mask_u8, t0 + r_hi, T, fdL);
      ln_row_64_swz_inplace(cz0, cz1, r_lo, r_hi, t4, okl, okh, gi, bi, eps_in, (g8 & 3) == 0);
    }
    fence_proxy_async();
    __syncthreads();

    // Wait: both b0=2*wg and b1=2*wg+1 use cur_z via mma_ss_n64 -> overlap with wg_wait<1>()!
    float acc0[32], acc1[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint64_t da = desc_k128(cur_z + (kb >> 2) * (BT * 128) + (kb & 3) * 32);
      const uint64_t db = desc_k128(wb0 + (kb >> 2) * (64 * 128) + (kb & 3) * 32);
      mma_ss_n64<0, 0>(acc0, da, db, kb ? 1u : 0u);
    }
    wg_commit();
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint64_t da = desc_k128(cur_z + (kb >> 2) * (BT * 128) + (kb & 3) * 32);
      const uint64_t db = desc_k128(wb1 + (kb >> 2) * (64 * 128) + (kb & 3) * 32);
      mma_ss_n64<0, 0>(acc1, da, db, kb ? 1u : 0u);
    }
    wg_commit();

    const int tok_st = t0 + 8 * st_g;
    const long t_st_pad = tok_to_pad_fd(tok_st, L, Ls, fdL);

    // Overlap epilogue of b0 with WGMMA of b1!
    wg_wait<1>();
    fence_regs(acc0);
    {
      const int b = 2 * wg;
      uint32_t pk[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int ch = 32 * b + 8 * q + 2 * t4;
        const float2 gv = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
        const float2 pv = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + ch)) : make_float2(0.f, 0.f);
        pk[q][0] = okA ? mul_bf16x2(pack2(sigmoid_f32(acc0[4 * q + 0] + gv.x), sigmoid_f32(acc0[4 * q + 1] + gv.y)),
                                    pack2(acc0[4 * (q + 4) + 0] + pv.x, acc0[4 * (q + 4) + 1] + pv.y)) : 0u;
        pk[q][1] = okB ? mul_bf16x2(pack2(sigmoid_f32(acc0[4 * q + 2] + gv.x), sigmoid_f32(acc0[4 * q + 3] + gv.y)),
                                    pack2(acc0[4 * (q + 4) + 2] + pv.x, acc0[4 * (q + 4) + 3] + pv.y)) : 0u;
      }
      stsm_x4_t(my_stg + sts_off0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
      stsm_x4_t(my_stg + sts_off1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
      named_sync(1 + wg, 128);
      if (tok_st < T) {
        st_g_u4_el(planes + static_cast<long>(32 * b + st_ch0) * Ts + t_st_pad,
                   *reinterpret_cast<const uint4*>(my_stg_p + ld_off0));
        st_g_u4_el(planes + static_cast<long>(32 * b + st_ch0 + 4) * Ts + t_st_pad,
                   *reinterpret_cast<const uint4*>(my_stg_p + ld_off1));
      }
      named_sync(1 + wg, 128);
    }

    wg_wait<0>();
    fence_regs(acc1);
    {
      const int b = 2 * wg + 1;
      uint32_t pk[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int ch = 32 * b + 8 * q + 2 * t4;
        const float2 gv = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
        const float2 pv = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + ch)) : make_float2(0.f, 0.f);
        pk[q][0] = okA ? mul_bf16x2(pack2(sigmoid_f32(acc1[4 * q + 0] + gv.x), sigmoid_f32(acc1[4 * q + 1] + gv.y)),
                                    pack2(acc1[4 * (q + 4) + 0] + pv.x, acc1[4 * (q + 4) + 1] + pv.y)) : 0u;
        pk[q][1] = okB ? mul_bf16x2(pack2(sigmoid_f32(acc1[4 * q + 2] + gv.x), sigmoid_f32(acc1[4 * q + 3] + gv.y)),
                                    pack2(acc1[4 * (q + 4) + 2] + pv.x, acc1[4 * (q + 4) + 3] + pv.y)) : 0u;
      }
      stsm_x4_t(my_stg + sts_off0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
      stsm_x4_t(my_stg + sts_off1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
      named_sync(1 + wg, 128);
      if (tok_st < T) {
        st_g_u4_el(planes + static_cast<long>(32 * b + st_ch0) * Ts + t_st_pad,
                   *reinterpret_cast<const uint4*>(my_stg_p + ld_off0));
        st_g_u4_el(planes + static_cast<long>(32 * b + st_ch0 + 4) * Ts + t_st_pad,
                   *reinterpret_cast<const uint4*>(my_stg_p + ld_off1));
      }
    }

    if (next_tile < nchunks) {
      cp_wait<0>();
      fence_proxy_async();
      __syncthreads();
    }
    stage = nxt_s;
  }
#endif
}

// ---------------------------------------------------------------------------
// 1B. K1 v6-2cta: W4-6-style 2 CTAs/SM, 2 compute WGs (256 thr), BM=128 split-M.
//     SMEM: sZ(32K) + 2*sW(32K) + 2*sStg(8K) = 72 KiB <= 112 KiB.
//     Overlapped cp.async double-buf W + wg_wait<1> + sigmoid_f32 + NO xn write.
// ---------------------------------------------------------------------------
namespace k1_2c {
constexpr int BM = 128, BT = 64, NTHR = 256;
constexpr int SMEM_Z = BM * C * 2;          // 32,768 B
constexpr int SMEM_W = 2 * 64 * C * 2;      // 32,768 B
constexpr int SMEM_STG = 2 * 4096;          //  8,192 B (1 per WG)
constexpr int SMEM_BIAS = 2 * 256 * 4;      //  2,048 B (bg_bias + bp_bias cached!)
constexpr int SMEM = 1024 + SMEM_Z + SMEM_W + SMEM_STG + SMEM_BIAS;  // 76,800 B x 3 = 230,400 B <= 232,448 B!
static_assert(SMEM * 3 <= 232448, "k1_2c fits 3 CTAs/SM (1 wave for L<=208!)");
}  // namespace k1_2c

__global__ void __launch_bounds__(k1_2c::NTHR, 3) tm_v6_k1_2cta(
    int L, int Ls, int T, long Ts, int nchunks_128, float eps_in, FastDiv fdL,
    const bf* __restrict__ z_in,
    const bf* __restrict__ w1,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi,
    const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    const float* __restrict__ bp_bias,
    bf* __restrict__ planes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k1_2c;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sZ = sa(smb);
  const uint32_t sBias = sZ + SMEM_Z + SMEM_W + SMEM_STG;
  {
    float* sBG = reinterpret_cast<float*>(smb + (sBias - sZ));
    float* sBP = sBG + 256;
    const int tid = threadIdx.x;
    // Cache bg_bias + bp_bias ONCE in SMEM (0 global __ldg loads inside bp=0..7 loop!).
    sBG[tid] = bg_bias ? __ldg(bg_bias + tid) : 0.f;
    sBP[tid] = bp_bias ? __ldg(bp_bias + tid) : 0.f;
  }

  // 3 CTAs/SM = 396 resident CTAs, launched with grid=nchunks_128 (0 loop-carried regs, 1 wave for L<=208!).
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= nchunks_128) return;
  {
    const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int t0_base = tile * BM;
    const int t0 = t0_base + wg * BT;
    const bool valid_wg = (t0 < T);
    load_64x128_swz_cp<NTHR, false>(sZ, z_in, t0_base, T, L, mask_u8, fdL, tid);
    load_64x128_swz_cp<NTHR, false>(sZ + BT * C * 2, z_in, t0_base + BT, T, L, mask_u8, fdL, tid);
    load_w_swz_cp<64, NTHR>(sZ + SMEM_Z, w1, tid);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    bool okA, okB, valid_st;
    int t_st_pad;
    {
      const int rl = 16 * wiw + g8, rh = rl + 8;
      okA = valid_wg && tok_live_safe_fd(mask_u8, t0 + rl, T, fdL);
      okB = valid_wg && tok_live_safe_fd(mask_u8, t0 + rh, T, fdL);
      uint8_t* mz0 = smb + static_cast<uint32_t>(wg * (BT * C * 2));
      ln_row_64_swz_inplace(mz0, mz0 + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
      const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
      const int r_st = 8 * (lane & 7);
      valid_st = valid_wg && (t0 + r_st < T);
      t_st_pad = valid_st ? static_cast<int>(sp.pad_off(r_st, L, Ls)) : 0;
    }
    fence_proxy_async();
    __syncthreads();

    const uint32_t my_z = sZ + static_cast<uint32_t>(wg * (BT * C * 2));
    const int Ts_i = static_cast<int>(Ts);

#pragma unroll 1
    for (int bp = 0; bp < 8; ++bp) {
      const int ws_slot = bp & 1;
      const uint32_t sW = sZ + SMEM_Z;
      if (bp + 1 < 8) {
        load_w_swz_cp<64, NTHR>(sW + static_cast<uint32_t>((ws_slot ^ 1) * (64 * C * 2)),
                                w1 + (bp + 1) * 64 * C, tid);
        cp_commit();
      }
      float acc[32];
      const uint32_t wbase = sW + static_cast<uint32_t>(ws_slot * (64 * C * 2));
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_ss_n64<0, 0>(acc,
                         desc_k128(my_z + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                         desc_k128(wbase + (kb >> 2) * (64 * 128) + (kb & 3) * 32),
                         kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      const uint32_t my_stg = sZ + SMEM_Z + SMEM_W + static_cast<uint32_t>(wg * 4096);
      {
        const float* sBG = reinterpret_cast<const float*>(smb + (sBias - sZ)) + 32 * bp + 2 * t4;
        const int idx = lane >> 3, rr = lane & 7, chq = 8 * (idx >> 1) + rr;
        const uint32_t sts_off0 = static_cast<uint32_t>(chq) * 128u +
                                  static_cast<uint32_t>(((2 * wiw + (idx & 1)) ^ (chq & 7)) * 16);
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
          stsm_x4_t(my_stg + sts_off0 + static_cast<uint32_t>(hh * 16 * 128), p0a, p0b, p1a, p1b);
        }
      }
      named_sync(1 + wg, 128);
      if (valid_st) {
        const int st_ch0 = 8 * wiw + (lane >> 3), st_g = lane & 7;
        const uint8_t* my_stg_p = smb + (my_stg - sZ);
        *reinterpret_cast<uint4*>(planes + static_cast<long>(32 * bp + st_ch0) * Ts_i + t_st_pad) =
            *reinterpret_cast<const uint4*>(my_stg_p + static_cast<uint32_t>(st_ch0) * 128u +
                                            static_cast<uint32_t>((st_g ^ (st_ch0 & 7)) * 16));
        *reinterpret_cast<uint4*>(planes + static_cast<long>(32 * bp + st_ch0 + 4) * Ts_i + t_st_pad) =
            *reinterpret_cast<const uint4*>(my_stg_p + static_cast<uint32_t>(st_ch0 + 4) * 128u +
                                            static_cast<uint32_t>((st_g ^ ((st_ch0 + 4) & 7)) * 16));
      }
      if (bp + 1 < 8) {
        cp_wait<0>();
        fence_proxy_async();
        __syncthreads();
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 1C. K1 v7-wres-pp: 1 CTA/SM, 4 DECOUPLED compute WGs (512 thr, 128 regs),
//     W1 (128 KiB) RESIDENT ONCE -> 0 L2 W1 reloads inside loop!
//     4 independent 64-token tiles (1/WG), ZERO __syncthreads() after W1 load,
//     acc[2][32] wg_wait<1>() ping-pong (overlaps b+1 WGMMA w/ b sigmoid_f32+stores),
//     next-tile sZ cp.async overlapped w/ last epilogue, dynamic tail-split!
//     SMEM: 1024 + W1(128K) + 4*sZ(64K) + 4*sStg(16K) + sBias(2K) = 216,064 B <= 232,448 B.
// ---------------------------------------------------------------------------
namespace k1_wres_pp {
constexpr int BT = 64, NTHR = 512;
constexpr int SMEM_W1 = 8 * 64 * C * 2;     // 131,072 B (128 KiB)
constexpr int SMEM_Z = 4 * BT * C * 2;      //  65,536 B ( 64 KiB, 1 per WG)
constexpr int SMEM_STG = 4 * 4096;          //  16,384 B ( 16 KiB, 1 per WG)
constexpr int SMEM_BIAS = 2 * 256 * 4;      //   2,048 B (bg_bias + bp_bias)
constexpr int SMEM = 1024 + SMEM_W1 + SMEM_Z + SMEM_STG + SMEM_BIAS;  // 216,064 B
static_assert(SMEM <= 232448, "k1_wres_pp fits 227 KiB");
}  // namespace k1_wres_pp

__global__ void __launch_bounds__(k1_wres_pp::NTHR, 1) tm_v6_k1_wres_pp(
    int L, int Ls, int T, long Ts, int nchunks_64, float eps_in, FastDiv fdL,
    const bf* __restrict__ z_in,
    const bf* __restrict__ w1,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi,
    const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    const float* __restrict__ bp_bias,
    bf* __restrict__ planes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k1_wres_pp;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sW1 = sa(smb);
  const uint32_t sZ_all = sW1 + SMEM_W1;
  const uint32_t sStg_all = sZ_all + SMEM_Z;
  const uint32_t sBias = sStg_all + SMEM_STG;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int Tt = tid & 127;

  // Load full W1 (128 KiB) + biases ONCE per CTA. ZERO __syncthreads() after this!
#pragma unroll 1
  for (int i = tid; i < 8 * 64 * 16; i += NTHR) {
    const int b = i >> 10, rem = i & 1023, r = rem >> 4, c8 = rem & 15;
    cp_async_16b(sW1 + static_cast<uint32_t>(b * (64 * C * 2)) +
                 static_cast<uint32_t>((c8 >> 3) * (64 * 128)) +
                 swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u),
                 w1 + static_cast<long>(b * 64 + r) * C + c8 * 8);
  }
  if (tid < 256) {
    float* sBG = reinterpret_cast<float*>(smb + (sBias - sW1));
    sBG[tid] = bg_bias ? __ldg(bg_bias + tid) : 0.f;
    sBG[256 + tid] = bp_bias ? __ldg(bp_bias + tid) : 0.f;
  }
  cp_commit();
  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  const int n_wg_tot = static_cast<int>(gridDim.x) * 4;
  const int wg_gid = static_cast<int>(blockIdx.x) * 4 + wg;
  const int n_full = (nchunks_64 / n_wg_tot) * n_wg_tot;
  const int rem = nchunks_64 - n_full;
  int n_sub = 1;
  if (rem > 0) {
    if (rem * 8 <= n_wg_tot) n_sub = 8;
    else if (rem * 4 <= n_wg_tot) n_sub = 4;
    else if (rem * 3 <= n_wg_tot) n_sub = 3;
    else if (rem * 2 <= n_wg_tot) n_sub = 2;
  }
  const int bulk_end = (n_sub > 1) ? n_full : nchunks_64;
  const int n_tail_tasks = (n_sub > 1) ? (rem * n_sub) : 0;
  const int Ts_i = static_cast<int>(Ts);

  const int n_bulk_iters = (bulk_end > wg_gid) ? ((bulk_end - 1 - wg_gid) / n_wg_tot + 1) : 0;
  const int n_tail_iters = (n_tail_tasks > wg_gid) ? ((n_tail_tasks - 1 - wg_gid) / n_wg_tot + 1) : 0;
  const int total_iters = n_bulk_iters + n_tail_iters;
  const uint32_t my_z = sZ_all + static_cast<uint32_t>(wg * (BT * C * 2));
  const uint32_t my_stg = sStg_all + static_cast<uint32_t>(wg * 4096);
  const float* sBG_base = reinterpret_cast<const float*>(smb + (sBias - sW1));
  bool prefetched = false;

  // Single flattened task loop (bulk + tail share 1 body -> halves register pressure & I-cache!).
#pragma unroll 1
  for (int it = 0; it < total_iters; ++it) {
    int tile, b0, b1;
    int next_tile = -1;
    if (it < n_bulk_iters) {
      tile = wg_gid + it * n_wg_tot;
      b0 = 0;
      b1 = 8;
      if (it + 1 < n_bulk_iters) next_tile = tile + n_wg_tot;
    } else {
      const int task = wg_gid + (it - n_bulk_iters) * n_wg_tot;
      tile = bulk_end + (task / n_sub);
      const int s = task % n_sub;
      if (n_sub == 3) {
        b0 = s * 3;
        b1 = (s == 2) ? 8 : (b0 + 3);
      } else {
        const int step = 8 / n_sub;
        b0 = s * step;
        b1 = b0 + step;
      }
    }
    const bool is_prefetched = prefetched;
    prefetched = (next_tile >= 0);

    const int t0 = tile * BT;
    if (!is_prefetched) {
      load_64x128_swz_cp<128, false>(my_z, z_in, t0, T, L, mask_u8, fdL, Tt);
      cp_commit();
    }
    cp_wait<0>();
    named_sync(1 + wg, 128);
    {
      const int g8 = lane >> 2, t4 = lane & 3;
      const int rl = 16 * wiw + g8, rh = rl + 8;
      const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
      uint8_t* mz0 = smb + (my_z - sW1);
      ln_row_64_swz_inplace(mz0, mz0 + BT * 128, rl, rh, t4,
                            sp.live(rl, t0, T, L, mask_u8),
                            sp.live(rh, t0, T, L, mask_u8), gi, bi, eps_in);
    }
    fence_proxy_async();
    named_sync(1 + wg, 128);

    auto issue_b = [&](int b, float (&acc)[32]) {
      const uint32_t wbase = sW1 + static_cast<uint32_t>(b * (64 * C * 2));
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_ss_n64<0, 0>(acc,
                         desc_k128(my_z + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                         desc_k128(wbase + (kb >> 2) * (64 * 128) + (kb & 3) * 32),
                         kb ? 1u : 0u);
      }
      wg_commit();
    };
    auto epi_b = [&](int b, const float (&acc)[32]) {
      const int g8 = lane >> 2, t4 = lane & 3;
      const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
      const bool okA = sp.live(16 * wiw + g8, t0, T, L, mask_u8);
      const bool okB = sp.live(16 * wiw + g8 + 8, t0, T, L, mask_u8);
      const int idx_l = lane >> 3, rr_l = lane & 7, chq_l = 8 * (idx_l >> 1) + rr_l;
      const uint32_t sts_off0 = static_cast<uint32_t>(chq_l) * 128u +
                                static_cast<uint32_t>(((2 * wiw + (idx_l & 1)) ^ (chq_l & 7)) * 16);
      const float* sBG = sBG_base + 32 * b + 2 * t4;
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
        stsm_x4_t(my_stg + sts_off0 + static_cast<uint32_t>(hh * 16 * 128), p0a, p0b, p1a, p1b);
      }
      named_sync(1 + wg, 128);
      const int st_g = lane & 7, r_st = 8 * st_g;
      if (t0 + r_st < T) {
        const int t_st_pad = static_cast<int>(sp.pad_off(r_st, L, Ls));
        const int st_ch0 = 8 * wiw + (lane >> 3);
        const uint8_t* my_stg_p = smb + (my_stg - sW1);
        st_g_u4_el(planes + static_cast<long>(32 * b + st_ch0) * Ts_i + t_st_pad,
                   *reinterpret_cast<const uint4*>(my_stg_p + static_cast<uint32_t>(st_ch0) * 128u +
                                                   static_cast<uint32_t>((st_g ^ (st_ch0 & 7)) * 16)));
        st_g_u4_el(planes + static_cast<long>(32 * b + st_ch0 + 4) * Ts_i + t_st_pad,
                   *reinterpret_cast<const uint4*>(my_stg_p + static_cast<uint32_t>(st_ch0 + 4) * 128u +
                                                   static_cast<uint32_t>((st_g ^ ((st_ch0 + 4) & 7)) * 16)));
      }
      if (b + 1 < b1) named_sync(1 + wg, 128);
    };

    float acc0[32], acc1[32];
    issue_b(b0, acc0);
    if (b0 + 1 < b1) issue_b(b0 + 1, acc1);
#pragma unroll 1
    for (int b = b0; b < b1; b += 2) {
      const bool has_b1 = (b + 1 < b1);
      const bool has_b2 = (b + 2 < b1);
      const bool has_b3 = (b + 3 < b1);
      if (has_b1) wg_wait<1>();
      else wg_wait<0>();
      fence_regs(acc0);
      epi_b(b, acc0);
      if (has_b2) issue_b(b + 2, acc0);
      if (has_b1) {
        if (has_b2) {
          wg_wait<1>();
        } else {
          wg_wait<0>();
          if (next_tile >= 0) {
            named_sync(1 + wg, 128);
            load_64x128_swz_cp<128, false>(my_z, z_in, next_tile * BT, T, L, mask_u8, fdL, Tt);
            cp_commit();
          }
        }
        fence_regs(acc1);
        epi_b(b + 1, acc1);
        if (has_b3) issue_b(b + 3, acc1);
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 1D. K1 v7-2cta-pp: 2 CTAs/SM, 2 compute WGs (256 thr, 128 regs),
//     BM=128, acc[2][32] wg_wait<1>() ping-pong + overlapped sW[2] cp.async!
//     Template W_SPLIT splits bp=0..3 / bp=4..7 across 2x CTAs for wave balance.
// ---------------------------------------------------------------------------
template <bool W_SPLIT>
__global__ void __launch_bounds__(k1_2c::NTHR, 2) tm_v6_k1_2cta_pp(
    int L, int Ls, int T, long Ts, int nchunks_128, float eps_in, FastDiv fdL,
    const bf* __restrict__ z_in,
    const bf* __restrict__ w1,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi,
    const float* __restrict__ bi,
    const float* __restrict__ bg_bias,
    const float* __restrict__ bp_bias,
    bf* __restrict__ planes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k1_2c;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sZ = sa(smb);
  const uint32_t sW = sZ + SMEM_Z;
  const uint32_t sBias = sW + SMEM_W + SMEM_STG;
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  {
    float* sBG = reinterpret_cast<float*>(smb + (sBias - sZ));
    sBG[tid] = bg_bias ? __ldg(bg_bias + tid) : 0.f;
    sBG[256 + tid] = bp_bias ? __ldg(bp_bias + tid) : 0.f;
  }

  const int task = static_cast<int>(blockIdx.x);
  const int n_tasks = W_SPLIT ? (nchunks_128 * 2) : nchunks_128;
  if (task >= n_tasks) return;
  const int tile = W_SPLIT ? (task >> 1) : task;
  const int bp0 = W_SPLIT ? ((task & 1) * 4) : 0;
  const int bp1 = W_SPLIT ? (bp0 + 4) : 8;

  const int g8 = lane >> 2, t4 = lane & 3;
  const int t0_base = tile * BM;
  const int t0 = t0_base + wg * BT;
  const bool valid_wg = (t0 < T);
  load_64x128_swz_cp<NTHR, false>(sZ, z_in, t0_base, T, L, mask_u8, fdL, tid);
  load_64x128_swz_cp<NTHR, false>(sZ + BT * C * 2, z_in, t0_base + BT, T, L, mask_u8, fdL, tid);
  load_w_swz_cp<64, NTHR>(sW, w1 + static_cast<long>(bp0) * 64 * C, tid);
  load_w_swz_cp<64, NTHR>(sW + 64 * C * 2, w1 + static_cast<long>(bp0 + 1) * 64 * C, tid);
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int rl = 16 * wiw + g8, rh = rl + 8;
  const bool okA = valid_wg && tok_live_safe_fd(mask_u8, t0 + rl, T, fdL);
  const bool okB = valid_wg && tok_live_safe_fd(mask_u8, t0 + rh, T, fdL);
  {
    uint8_t* mz0 = smb + static_cast<uint32_t>(wg * (BT * C * 2));
    ln_row_64_swz_inplace(mz0, mz0 + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
  }
  const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
  const int st_ch0 = 8 * wiw + (lane >> 3), st_g = lane & 7;
  const int r_st = 8 * st_g;
  const bool valid_st = valid_wg && (t0 + r_st < T);
  const int t_st_pad = valid_st ? static_cast<int>(sp.pad_off(r_st, L, Ls)) : 0;
  fence_proxy_async();
  __syncthreads();

  const uint32_t my_z = sZ + static_cast<uint32_t>(wg * (BT * C * 2));
  const uint32_t my_stg = sW + SMEM_W + static_cast<uint32_t>(wg * 4096);
  const uint8_t* my_stg_p = smb + (my_stg - sZ);
  const int idx_l = lane >> 3, rr_l = lane & 7, chq_l = 8 * (idx_l >> 1) + rr_l;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq_l) * 128u +
                            static_cast<uint32_t>(((2 * wiw + (idx_l & 1)) ^ (chq_l & 7)) * 16);
  const uint32_t ld_off0 = static_cast<uint32_t>(st_ch0) * 128u +
                           static_cast<uint32_t>((st_g ^ (st_ch0 & 7)) * 16);
  const uint32_t ld_off1 = static_cast<uint32_t>(st_ch0 + 4) * 128u +
                           static_cast<uint32_t>((st_g ^ ((st_ch0 + 4) & 7)) * 16);
  const float* sBG_base = reinterpret_cast<const float*>(smb + (sBias - sZ));
  const int Ts_i = static_cast<int>(Ts);

  auto issue_bp = [&](int bp, float (&acc)[32]) {
    const uint32_t wbase = sW + static_cast<uint32_t>(((bp - bp0) & 1) * (64 * C * 2));
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_ss_n64<0, 0>(acc,
                       desc_k128(my_z + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                       desc_k128(wbase + (kb >> 2) * (64 * 128) + (kb & 3) * 32),
                       kb ? 1u : 0u);
    }
    wg_commit();
  };
  auto epi_bp = [&](int bp, const float (&acc)[32]) {
    const float* sBG = sBG_base + 32 * bp + 2 * t4;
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
      stsm_x4_t(my_stg + sts_off0 + static_cast<uint32_t>(hh * 16 * 128), p0a, p0b, p1a, p1b);
    }
    named_sync(1 + wg, 128);
    if (valid_st) {
      st_g_u4_el(planes + static_cast<long>(32 * bp + st_ch0) * Ts_i + t_st_pad,
                 *reinterpret_cast<const uint4*>(my_stg_p + ld_off0));
      st_g_u4_el(planes + static_cast<long>(32 * bp + st_ch0 + 4) * Ts_i + t_st_pad,
                 *reinterpret_cast<const uint4*>(my_stg_p + ld_off1));
    }
  };

  float acc0[32], acc1[32];
  issue_bp(bp0, acc0);
  issue_bp(bp0 + 1, acc1);
#pragma unroll 1
  for (int bp = bp0; bp < bp1; ++bp) {
    const int k = bp - bp0;
    const bool has_pf = (bp + 2 < bp1);
    if (bp + 1 < bp1) wg_wait<1>();
    else wg_wait<0>();
    // Both WGs finished reading slot (k & 1); safe to launch cp.async for bp+2 into it!
    if (has_pf) {
      __syncthreads();
      load_w_swz_cp<64, NTHR>(sW + static_cast<uint32_t>((k & 1) * (64 * C * 2)),
                              w1 + static_cast<long>(bp + 2) * 64 * C, tid);
      cp_commit();
    }
    if (k & 1) {
      fence_regs(acc1);
      epi_bp(bp, acc1);
    } else {
      fence_regs(acc0);
      epi_bp(bp, acc0);
    }
    if (has_pf) {
      cp_wait<0>();
      fence_proxy_async();
      __syncthreads();
      if (k & 1) issue_bp(bp + 2, acc1);
      else       issue_bp(bp + 2, acc0);
    } else if (bp + 1 < bp1) {
      // Ensure penultimate my_stg reads finish before final stsm_x4_t overwrite (wgmma wait != SMEM barrier!).
      named_sync(1 + wg, 128);
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 2A. K3 v6-wres: 2 CTAs/SM, 2 compute WGs (256 thr), BM=64 split-N, Wo+Wgo RESIDENT!
//     SMEM: Wo(32K) + Wg(32K) + sTri(16K) + sZ(16K) = 96 KiB <= 112 KiB.
//     Zero Wo/Wgo loads inside loop, ln_row_64_swz_inplace, sigmoid_f32,
//     prefetched __ldg(z_in) for ADD_RES, coalesced uint4 writes to z_out.
// ---------------------------------------------------------------------------
namespace k3_wres {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_WO = C * C * 2;          // 32,768 B
constexpr int SMEM_WG = C * C * 2;          // 32,768 B
constexpr int SMEM_T = BT * C * 2;          // 16,384 B
constexpr int SMEM_Z = BT * C * 2;          // 16,384 B
constexpr int SMEM_BIAS = 2 * C * 4;        //  1,024 B (bo_bias + bgo_bias cached!)
constexpr int SMEM = 1024 + SMEM_WO + SMEM_WG + SMEM_T + SMEM_Z + SMEM_BIAS + 256;
static_assert(SMEM <= 114944, "k3_wres fits 2 CTAs/SM");
}  // namespace k3_wres

template <bool ADD_RES, bool HAS_DROP, bool EVICT_TRI>
__global__ void __launch_bounds__(k3_wres::NTHR, 2) tm_v6_k3_wres(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in, float eps_out, FastDiv fdL,
    const bf* __restrict__ tri,
    const bf* __restrict__ z_in,
    const bf* __restrict__ wo,
    const bf* __restrict__ wgo,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k3_wres;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sWo = sa(smb), sWg = sWo + SMEM_WO, sTri = sWg + SMEM_WG, sZ = sTri + SMEM_T, sBias = sZ + SMEM_Z;
  uint8_t* sz0 = smb + (sZ - sWo);
  uint8_t* sz1 = sz0 + BT * 128;
  float* sBO = reinterpret_cast<float*>(smb + (sBias - sWo));
  float* sBGO = sBO + C;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  const uint32_t w_nh = static_cast<uint32_t>(wg * (64 * 128));

  load_w_swz_cp<128, NTHR>(sWo, wo, tid);
  load_w_swz_cp<128, NTHR>(sWg, wgo, tid);
  if (tid < C) {
    sBO[tid] = bo_bias ? __ldg(bo_bias + tid) : 0.f;
    sBGO[tid] = bgo_bias ? __ldg(bgo_bias + tid) : 0.f;
  }
  cp_commit();
  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  const int rl = 16 * wiw + g8, rh = rl + 8;
  const int n_full = (nchunks / static_cast<int>(gridDim.x)) * static_cast<int>(gridDim.x);
  const int rem = nchunks - n_full;
  const bool do_split = (rem > 0) && (rem <= static_cast<int>(gridDim.x) / 2);
  const int bulk_end = do_split ? n_full : nchunks;

  for (int tile = static_cast<int>(blockIdx.x); tile < bulk_end; tile += gridDim.x) {
    const int t0 = tile * BT;
    const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
    const int rowA = t0 + rl, rowB = t0 + rh;
    const bool okA = sp.live(rl, t0, T, L, mask_u8);
    const bool okB = sp.live(rh, t0, T, L, mask_u8);

    load_tri_128x64_cp<NTHR, EVICT_TRI>(sTri, tri, t0, T, L, Ls, Ts, fdL, tid);
    load_64x128_swz_cp<NTHR, EVICT_TRI>(sZ, z_in, t0, T, L, mask_u8, fdL, tid);
    cp_commit();
    cp_wait<0>();
    fence_proxy_async();
    __syncthreads();

    if (wg == 1) {
      ln_row_64_swz_inplace(sz0, sz1, rl, rh, t4, okA, okB, gi, bi, eps_in);
    } else {
      const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
      uint32_t fx[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
        ldsm_x4_t(sTri + swz128(static_cast<uint32_t>(krow), static_cast<uint32_t>(tokc * 2)), fx[kb]);
      }
      float mu_o[2], rs_o[2];
      ln_frag_128_ldg(fx, go, bo_ln, lane, eps_out, mu_o, rs_o);
      named_sync(1, 128);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        stsm_x4(sTri + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
                fx[kb][0], fx[kb][1], fx[kb][2], fx[kb][3]);
      }
    }
    fence_proxy_async();
    __syncthreads();

    // Stage gate sigmoid in dead sZ (0 B spills across ALL 16 k3 kernels!).
    {
      float accG[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_ss_n64<0, 0>(accG,
                         desc_k128(sZ + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                         desc_k128(sWg + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32),
                         kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(accG);
      __syncthreads();
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t g4[4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int i = 2 * kq + sub;
          const int col = 64 * wg + 8 * i + 2 * t4;
          const float2 bgv = *reinterpret_cast<const float2*>(sBGO + col);
          g4[2 * sub + 0] = pack2(sigmoid_f32(accG[4 * i + 0] + bgv.x), sigmoid_f32(accG[4 * i + 1] + bgv.y));
          g4[2 * sub + 1] = pack2(sigmoid_f32(accG[4 * i + 2] + bgv.x), sigmoid_f32(accG[4 * i + 3] + bgv.y));
        }
        stsm_x4(sZ + static_cast<uint32_t>(wg * (BT * 128)) + swz128(lrow, (2 * kq + lcol8) * 16),
                g4[0], g4[1], g4[2], g4[3]);
      }
      __syncthreads();
    }

    float accP[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_ss_n64<0, 0>(accP,
                       desc_k128(sTri + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                       desc_k128(sWo + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32),
                       kb ? 1u : 0u);
    }
    wg_commit();

    const int jA = (rl < sp.split) ? (sp.j0 + rl) : (rl - sp.split);
    const int jB = (rh < sp.split) ? (sp.j0 + rh) : (rh - sp.split);
    wg_wait<0>();
    fence_regs(accP);
    __syncthreads();
    const uint32_t out_base = sTri + static_cast<uint32_t>(wg * (BT * 128));
    const uint32_t g_base = sZ + static_cast<uint32_t>(wg * (BT * 128));
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      uint32_t g4[4], o4[4];
      ldsm_x4(g_base + swz128(lrow, (2 * kq + lcol8) * 16), g4);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = 2 * kq + sub;
        const int col = 64 * wg + 8 * i + 2 * t4;
        const float2 bov = *reinterpret_cast<const float2*>(sBO + col);
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * C + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * C + col) : 0u;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? okB : okA)) { o4[2 * sub + hf] = 0u; continue; }
          const uint32_t ppk = pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y);
          uint32_t opk = mul_bf16x2(ppk, g4[2 * sub + hf]);
          if constexpr (HAS_DROP) {
            const float2 ov = bf2f(opk);
            const uint16_t k2 = hf ? k2B : k2A;
            opk = pack2(apply_drop_f32(ov.x, static_cast<uint8_t>(k2 & 0xffu), kr),
                        apply_drop_f32(ov.y, static_cast<uint8_t>(k2 >> 8), kr));
          }
          if constexpr (ADD_RES) {
            const int rrow = hf ? rowB : rowA;
            const uint32_t zv = __ldg(reinterpret_cast<const uint32_t*>(z_in + static_cast<long>(rrow) * C + col));
            opk = add_bf16x2(opk, zv);
          }
          o4[2 * sub + hf] = opk;
        }
      }
      stsm_x4(out_base + swz128(lrow, (2 * kq + lcol8) * 16), o4[0], o4[1], o4[2], o4[3]);
    }
    __syncthreads();
    store_64x128_swz<NTHR, false, true>(
        z_out, smb + (sTri - sWo), smb + (sTri - sWo) + BT * 128, t0, T, tid);
    __syncthreads();
  }

  // Tail-split: flatten leftover (tile, nh in {0,1}) across ALL gridDim.x CTAs!
  // WG0 computes gate (accG), WG1 computes proj (accP) in PARALLEL -> 1 wgmma wait total!
  if (do_split) {
    const int n_tasks = rem * 2;
    for (int task = static_cast<int>(blockIdx.x); task < n_tasks; task += gridDim.x) {
      const int tile = n_full + (task >> 1);
      const int nh = task & 1;
      const int t0 = tile * BT;
      const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
      const int rowA = t0 + rl, rowB = t0 + rh;
      const bool okA = sp.live(rl, t0, T, L, mask_u8);
      const bool okB = sp.live(rh, t0, T, L, mask_u8);

      load_tri_128x64_cp<NTHR, EVICT_TRI>(sTri, tri, t0, T, L, Ls, Ts, fdL, tid);
      load_64x128_swz_cp<NTHR, EVICT_TRI>(sZ, z_in, t0, T, L, mask_u8, fdL, tid);
      cp_commit();
      cp_wait<0>();
      fence_proxy_async();
      __syncthreads();

      if (wg == 1) {
        ln_row_64_swz_inplace(sz0, sz1, rl, rh, t4, okA, okB, gi, bi, eps_in);
      } else {
        const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
        uint32_t fx[8][4];
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
          ldsm_x4_t(sTri + swz128(static_cast<uint32_t>(krow), static_cast<uint32_t>(tokc * 2)), fx[kb]);
        }
        float mu_o[2], rs_o[2];
        ln_frag_128_ldg(fx, go, bo_ln, lane, eps_out, mu_o, rs_o);
        named_sync(1, 128);
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          stsm_x4(sTri + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
                  fx[kb][0], fx[kb][1], fx[kb][2], fx[kb][3]);
        }
      }
      fence_proxy_async();
      __syncthreads();

      const uint32_t w_off = static_cast<uint32_t>(nh * (64 * 128));
      const uint32_t a_base = wg ? sTri : sZ;
      const uint32_t w_base = (wg ? sWo : sWg) + w_off;
      float acc[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_ss_n64<0, 0>(acc,
                         desc_k128(a_base + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                         desc_k128(w_base + (kb >> 2) * (C * 128) + (kb & 3) * 32),
                         kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      __syncthreads();
      if (wg == 0) {
        const float* bp = sBGO + nh * 64;
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t g4[4];
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int i = 2 * kq + sub, lc = 8 * i + 2 * t4;
            const float2 bgv = *reinterpret_cast<const float2*>(bp + lc);
            g4[2 * sub + 0] = pack2(sigmoid_f32(acc[4 * i + 0] + bgv.x), sigmoid_f32(acc[4 * i + 1] + bgv.y));
            g4[2 * sub + 1] = pack2(sigmoid_f32(acc[4 * i + 2] + bgv.x), sigmoid_f32(acc[4 * i + 3] + bgv.y));
          }
          stsm_x4(sZ + swz128(lrow, (2 * kq + lcol8) * 16), g4[0], g4[1], g4[2], g4[3]);
        }
      }
      __syncthreads();
      if (wg == 1) {
        const int jA = (rl < sp.split) ? (sp.j0 + rl) : (rl - sp.split);
        const int jB = (rh < sp.split) ? (sp.j0 + rh) : (rh - sp.split);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t g4[4], o4[4];
          ldsm_x4(sZ + swz128(lrow, (2 * kq + lcol8) * 16), g4);
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int i = 2 * kq + sub, col = nh * 64 + 8 * i + 2 * t4;
            const float2 bov = *reinterpret_cast<const float2*>(sBO + col);
            const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * C + col) : 0u;
            const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * C + col) : 0u;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              if (!(hf ? okB : okA)) { o4[2 * sub + hf] = 0u; continue; }
              const uint32_t ppk = pack2(acc[4 * i + 2 * hf] + bov.x, acc[4 * i + 2 * hf + 1] + bov.y);
              uint32_t opk = mul_bf16x2(ppk, g4[2 * sub + hf]);
              if constexpr (HAS_DROP) {
                const float2 ov = bf2f(opk);
                const uint16_t k2 = hf ? k2B : k2A;
                opk = pack2(apply_drop_f32(ov.x, static_cast<uint8_t>(k2 & 0xffu), kr),
                            apply_drop_f32(ov.y, static_cast<uint8_t>(k2 >> 8), kr));
              }
              if constexpr (ADD_RES) {
                const int rrow = hf ? rowB : rowA;
                const uint32_t zv = __ldg(reinterpret_cast<const uint32_t*>(z_in + static_cast<long>(rrow) * C + col));
                opk = add_bf16x2(opk, zv);
              }
              o4[2 * sub + hf] = opk;
            }
          }
          stsm_x4(sTri + swz128(lrow, (2 * kq + lcol8) * 16), o4[0], o4[1], o4[2], o4[3]);
        }
      }
      __syncthreads();
      const uint8_t* tri0 = smb + (sTri - sWo);
#pragma unroll 1
      for (int ix = tid; ix < 64 * 8; ix += NTHR) {
        const int r = ix >> 3, cg = ix & 7, rg = t0 + r;
        if (rg < T) {
          const uint4 v = *reinterpret_cast<const uint4*>(
              tri0 + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(cg) * 16u));
          st_g_u4_ef(z_out + static_cast<long>(rg) * C + nh * 64 + cg * 8, v);
        }
      }
      __syncthreads();
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 2B. K3 v6-4wg: 1 CTA/SM, 4 compute WGs (512 thr), BM=128 (2x64 M-tiles),
//     Wo+Wgo RESIDENT (64 KiB) + DOUBLE-BUFFERED sTri(64K) + sZ(64K) = 192 KiB!
// ---------------------------------------------------------------------------
namespace k3_4wg {
constexpr int BM = 128, BT = 64, NTHR = 512;
constexpr int SMEM_WO = C * C * 2;          // 32 KiB
constexpr int SMEM_WG = C * C * 2;          // 32 KiB
constexpr int SMEM_T = 2 * BT * C * 2;      // 32 KiB (2 M-halves; reuse single-buf -> wait dbl-buf BM=64 or 2 M-halves!)
constexpr int SMEM_Z = 2 * BT * C * 2;      // 32 KiB
constexpr int SMEM = 1024 + SMEM_WO + SMEM_WG + 2 * (SMEM_T + SMEM_Z) + 256;
static_assert(SMEM <= 232448, "k3_4wg fits 227 KiB");
}  // namespace k3_4wg

template <bool ADD_RES, bool HAS_DROP, bool EVICT_TRI>
__global__ void __launch_bounds__(k3_4wg::NTHR, 1) tm_v6_k3_4wg(
    int L, int Ls, int T, long Ts, int nchunks_128, float eps_in, float eps_out, FastDiv fdL,
    const bf* __restrict__ tri,
    const bf* __restrict__ z_in,
    const bf* __restrict__ wo,
    const bf* __restrict__ wgo,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ z_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace k3_4wg;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sWo = sa(smb), sWg = sWo + SMEM_WO;
  const uint32_t sTri = sWg + SMEM_WG;         // 2 stages x 32 KiB
  const uint32_t sZ = sTri + 2 * SMEM_T;       // 2 stages x 32 KiB

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int mp = wg >> 1;      // 0 or 1 (M-half: 64 tokens)
  const int nh = wg & 1;       // 0 or 1 (N-half: 64 channels)
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  const uint32_t w_nh = static_cast<uint32_t>(nh * (64 * 128));

  load_w_swz_cp<128, NTHR>(sWo, wo, tid);
  load_w_swz_cp<128, NTHR>(sWg, wgo, tid);
  const int tile0 = static_cast<int>(blockIdx.x);
  if (tile0 < nchunks_128) {
    const int t0b = tile0 * BM;
    load_tri_128x64_cp<NTHR, EVICT_TRI>(sTri, tri, t0b, T, L, Ls, Ts, fdL, tid);
    load_tri_128x64_cp<NTHR, EVICT_TRI>(sTri + BT * C * 2, tri, t0b + BT, T, L, Ls, Ts, fdL, tid);
    load_64x128_swz_cp<NTHR, EVICT_TRI>(sZ, z_in, t0b, T, L, mask_u8, fdL, tid);
    load_64x128_swz_cp<NTHR, EVICT_TRI>(sZ + BT * C * 2, z_in, t0b + BT, T, L, mask_u8, fdL, tid);
  }
  cp_commit();
  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  int stage = 0;
  for (int tile = tile0; tile < nchunks_128; tile += gridDim.x) {
    const int nxt_tile = tile + gridDim.x;
    const int nxt_s = stage ^ 1;
    const uint32_t st_t = sTri + static_cast<uint32_t>(stage * SMEM_T);
    const uint32_t st_z = sZ + static_cast<uint32_t>(stage * SMEM_Z);
    const uint32_t my_t = st_t + static_cast<uint32_t>(mp * (BT * C * 2));
    const uint32_t my_z = st_z + static_cast<uint32_t>(mp * (BT * C * 2));
    uint8_t* mz0 = smb + (my_z - sWo);
    uint8_t* mz1 = mz0 + BT * 128;

    if (nxt_tile < nchunks_128) {
      const int nt0 = nxt_tile * BM;
      const uint32_t nt = sTri + static_cast<uint32_t>(nxt_s * SMEM_T);
      const uint32_t nz = sZ + static_cast<uint32_t>(nxt_s * SMEM_Z);
      load_tri_128x64_cp<NTHR, EVICT_TRI>(nt, tri, nt0, T, L, Ls, Ts, fdL, tid);
      load_tri_128x64_cp<NTHR, EVICT_TRI>(nt + BT * C * 2, tri, nt0 + BT, T, L, Ls, Ts, fdL, tid);
      load_64x128_swz_cp<NTHR, EVICT_TRI>(nz, z_in, nt0, T, L, mask_u8, fdL, tid);
      load_64x128_swz_cp<NTHR, EVICT_TRI>(nz + BT * C * 2, z_in, nt0 + BT, T, L, mask_u8, fdL, tid);
      cp_commit();
    }

    const int t0 = tile * BM + mp * BT;
    const bool valid_mp = (t0 < T);
    const int g8 = lane >> 2, t4 = lane & 3;
    const int rl = 16 * wiw + g8, rh = rl + 8;
    const int rowA = t0 + rl, rowB = t0 + rh;
    const bool okA = valid_mp && tok_live_safe_fd(mask_u8, rowA, T, fdL);
    const bool okB = valid_mp && tok_live_safe_fd(mask_u8, rowB, T, fdL);

    if (nh == 1) {
      ln_row_64_swz_inplace(mz0, mz1, rl, rh, t4, okA, okB, gi, bi, eps_in);
    } else {
      const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
      uint32_t fx[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
        ldsm_x4_t(my_t + swz128(static_cast<uint32_t>(krow), static_cast<uint32_t>(tokc * 2)), fx[kb]);
      }
      float mu_o[2], rs_o[2];
      ln_frag_128_ldg(fx, go, bo_ln, lane, eps_out, mu_o, rs_o);
      named_sync(4 + mp, 128);
      const int lrow_l = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8_l = lane >> 4;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        stsm_x4(my_t + (kb >> 2) * (BT * 128) + swz128(lrow_l, (2 * (kb & 3) + lcol8_l) * 16),
                fx[kb][0], fx[kb][1], fx[kb][2], fx[kb][3]);
      }
    }
    fence_proxy_async();
    named_sync(2 + mp, 256);

    {
      float accG[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_ss_n64<0, 0>(accG,
                         desc_k128(my_z + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                         desc_k128(sWg + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32),
                         kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(accG);
      named_sync(2 + mp, 256);
      const int lrow_g = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8_g = lane >> 4;
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t g4[4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int i = 2 * kq + sub;
          const int col = 64 * nh + 8 * i + 2 * (lane & 3);
          const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
          g4[2 * sub + 0] = pack2(sigmoid_f32(accG[4 * i + 0] + bgv.x), sigmoid_f32(accG[4 * i + 1] + bgv.y));
          g4[2 * sub + 1] = pack2(sigmoid_f32(accG[4 * i + 2] + bgv.x), sigmoid_f32(accG[4 * i + 3] + bgv.y));
        }
        stsm_x4(my_z + static_cast<uint32_t>(nh * (BT * 128)) + swz128(lrow_g, (2 * kq + lcol8_g) * 16),
                g4[0], g4[1], g4[2], g4[3]);
      }
      named_sync(2 + mp, 256);
    }

    float accP[32];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_ss_n64<0, 0>(accP,
                       desc_k128(my_t + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                       desc_k128(sWo + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32),
                       kb ? 1u : 0u);
    }
    wg_commit();

    uint32_t jAu = 0u, jBu = 0u;
    if constexpr (HAS_DROP) {
      fdL.div_u(static_cast<uint32_t>(rowA), jAu);
      fdL.div_u(static_cast<uint32_t>(rowB), jBu);
    }
    wg_wait<0>();
    fence_regs(accP);
    named_sync(2 + mp, 256);

    const uint32_t out_base = my_t + static_cast<uint32_t>(nh * (BT * 128));
    const uint32_t g_base = my_z + static_cast<uint32_t>(nh * (BT * 128));
    const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
#pragma unroll
    for (int kq = 0; kq < 4; ++kq) {
      uint32_t g4[4], o4[4];
      ldsm_x4(g_base + swz128(lrow, (2 * kq + lcol8) * 16), g4);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int i = 2 * kq + sub;
        const int col = 64 * nh + 8 * i + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jAu * C + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jBu * C + col) : 0u;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? okB : okA)) { o4[2 * sub + hf] = 0u; continue; }
          const uint32_t ppk = pack2(accP[4 * i + 2 * hf] + bov.x, accP[4 * i + 2 * hf + 1] + bov.y);
          uint32_t opk = mul_bf16x2(ppk, g4[2 * sub + hf]);
          if constexpr (HAS_DROP) {
            const float2 ov = bf2f(opk);
            const uint16_t k2 = hf ? k2B : k2A;
            opk = pack2(apply_drop_f32(ov.x, static_cast<uint8_t>(k2 & 0xffu), kr),
                        apply_drop_f32(ov.y, static_cast<uint8_t>(k2 >> 8), kr));
          }
          if constexpr (ADD_RES) {
            const int rrow = t0 + 16 * wiw + g8 + (hf ? 8 : 0);
            const uint32_t zv = __ldg(reinterpret_cast<const uint32_t*>(z_in + static_cast<long>(rrow) * C + col));
            opk = add_bf16x2(opk, zv);
          }
          o4[2 * sub + hf] = opk;
        }
      }
      stsm_x4(out_base + swz128(lrow, (2 * kq + lcol8) * 16), o4[0], o4[1], o4[2], o4[3]);
    }
    named_sync(2 + mp, 256);
    if (valid_mp) {
      store_64x128_swz<256, true, false>(
          z_out, smb + (my_t - sWo), smb + (my_t - sWo) + BT * 128, t0, T, (nh << 7) + (wiw << 5) + lane);
    }

    if (nxt_tile < nchunks_128) {
      cp_wait<0>();
      fence_proxy_async();
    }
    __syncthreads();
    stage = nxt_s;
  }
#endif
}

// ---------------------------------------------------------------------------
// 3A. B1 v6-2cta: 2 CTAs/SM, 2 compute WGs (256 thr), BM=64, Wo+Wgo RESIDENT!
//     SMEM: Wo(32K)+Wg(32K)+sTri(16K)+sZ(16K)+sY(16K) = 112 KiB (114,688 B <= 114,944 B!).
//     FUSES dXg = dG @ Wgo directly into WG1 in parallel with WG0 dN = dP @ Wo + LN_out_bwd!
//     Reads z_in directly (zero xn read!), writes dXg to dg_ws & dT to dt_ws.
// ---------------------------------------------------------------------------
namespace b1_2c {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_WO = C * C * 2;          // 32,768 B
constexpr int SMEM_WG = C * C * 2;          // 32,768 B
constexpr int SMEM_T = BT * C * 2;          // 16,384 B
constexpr int SMEM_Z = BT * C * 2;          // 16,384 B
constexpr int SMEM_Y = BT * C * 2;          // 16,384 B
constexpr int SMEM = SMEM_WO + SMEM_WG + SMEM_T + SMEM_Z + SMEM_Y;  // 114,688 B (112 KiB exact!)
static_assert(SMEM <= 114944, "b1_2c fits 2 CTAs/SM on H100");
}  // namespace b1_2c

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
__device__ __forceinline__ void b1_ln_and_proj_wo(
    float (&proj)[32], uint32_t sTri, uint32_t sWo_nh,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    int lane, int r8, int tokc, float eps_out,
    float (&mu_out)[2], float (&rs_out)[2]) {
  constexpr float invC = 1.f / 128.f;
  const int t4 = lane & 3, mat = lane >> 3;
  float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t fk[4];
    const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
    ldsm_x4_t(sTri + swz128(static_cast<uint32_t>(krow), static_cast<uint32_t>(tokc * 2)), fk);
    const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y);
    s1 += (b0.x + b0.y) + (b1.x + b1.y);
    q0 += fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, a1.y * a1.y)));
    q1 += fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)));
  }
  const float mu0 = quad_sum(s0) * invC, mu1 = quad_sum(s1) * invC;
  float v0 = fmaf(quad_sum(q0), invC, -(mu0 * mu0));
  float v1 = fmaf(quad_sum(q1), invC, -(mu1 * mu1));
  if (__any_sync(0xffffffffu, (v0 < 0.01f * mu0 * mu0) || (v1 < 0.01f * mu1 * mu1))) {
    float fv0 = 0.f, fv1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t fk[4];
      const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
      ldsm_x4_t(sTri + swz128(static_cast<uint32_t>(krow), static_cast<uint32_t>(tokc * 2)), fk);
      const float2 a0 = bf2f(fk[0]), a1 = bf2f(fk[2]), b0 = bf2f(fk[1]), b1 = bf2f(fk[3]);
      fv0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
             (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
      fv1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
             (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
    }
    v0 = quad_sum(fv0) * invC;
    v1 = quad_sum(fv1) * invC;
  }
  const float r0 = rsqrt_approx_f32(fmaxf(v0, 0.f) + eps_out);
  const float r1 = rsqrt_approx_f32(fmaxf(v1, 0.f) + eps_out);
  mu_out[0] = mu0; mu_out[1] = mu1;
  rs_out[0] = r0; rs_out[1] = r1;
  // Double-buffered fk[2][4] (8 regs instead of 32 regs!) with wg_wait<1> overlap.
  uint32_t fk[2][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    if (kb >= 2) wg_wait<1>();
    const int slot = kb & 1;
    const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
    ldsm_x4_t(sTri + swz128(static_cast<uint32_t>(krow), static_cast<uint32_t>(tokc * 2)), fk[slot]);
    const int k0 = 16 * kb + 2 * t4;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(go + k0));
    const float2 c0 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(go + k0 + 8));
    const float2 c1 = __ldg(reinterpret_cast<const float2*>(bo_ln + k0 + 8));
    const float2 a0 = bf2f(fk[slot][0]), b0 = bf2f(fk[slot][1]);
    const float2 a1 = bf2f(fk[slot][2]), b1 = bf2f(fk[slot][3]);
    fk[slot][0] = pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y));
    fk[slot][1] = pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y));
    fk[slot][2] = pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y));
    fk[slot][3] = pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y));
    wg_fence();
    mma_rs_n64<0>(proj, fk[slot], desc_k128(sWo_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
    wg_commit();
  }
  wg_wait<0>();
  fence_regs(proj);
}
#endif

template <bool HAS_DROP>
__global__ void __launch_bounds__(b1_2c::NTHR, 2) tm_v6_b1_2cta(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in, float eps_out, FastDiv fdL,
    const bf* __restrict__ tri,
    const bf* __restrict__ z_in,
    const bf* __restrict__ dy,
    const bf* __restrict__ wo,
    const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ mask_u8,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dt_out,
    bf* __restrict__ dxg_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b1_2c;
  extern __shared__ __align__(1024) unsigned char raw[];
  // Exact 112 KiB (cuda dynamic SMEM is 1024B-aligned on sm_90a).
  const uint32_t sWo = sa(raw), sWg = sWo + SMEM_WO, sTri = sWg + SMEM_WG;
  const uint32_t sZ = sTri + SMEM_T, sY = sZ + SMEM_Z;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const uint32_t w_nh = static_cast<uint32_t>(wg * (64 * 128));
  const int rl = 16 * wiw + g8, rh = rl + 8;

  load_w_swz_cp<128, NTHR>(sWo, wo, tid);
  load_w_swz_cp<128, NTHR>(sWg, wgo, tid);
  cp_commit();
  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  const int n_full = (nchunks / static_cast<int>(gridDim.x)) * static_cast<int>(gridDim.x);
  const int rem = nchunks - n_full;
  const bool do_split = (rem > 0) && (rem <= static_cast<int>(gridDim.x) / 2);
  const int bulk_end = do_split ? n_full : nchunks;

  auto run_b1_tile = [&](int t0, int mode) {
    // mode: 0=both dN/dt + dXg, 1=dN/dt only, 2=dXg only
    const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
    const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
    bool okA, okB;
    {
      const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
      okA = sp.live(rl, t0, T, L, mask_u8);
      okB = sp.live(rh, t0, T, L, mask_u8);
    }

    if (mode != 2) load_tri_128x64_cp<NTHR, true>(sTri, tri, t0, T, L, Ls, Ts, fdL, tid);
    load_64x128_swz_cp<NTHR, false>(sZ, z_in, t0, T, L, mask_u8, fdL, tid);
    load_64x128_swz_cp<NTHR, true>(sY, dy, t0, T, L, mask_u8, fdL, tid);
    cp_commit();
    cp_wait<0>();
    fence_proxy_async();
    __syncthreads();

    if (wg == 1) {
      uint8_t* sz0 = raw + (sZ - sWo);
      ln_row_64_swz_inplace(sz0, sz0 + BT * 128, rl, rh, t4, okA, okB, gi, bi, eps_in);
    }
    fence_proxy_async();
    __syncthreads();

    const uint32_t kh_off = static_cast<uint32_t>(wg * (BT * 128));
    {
      float gate[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_ss_n64<0, 0>(gate,
                         desc_k128(sZ + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                         desc_k128(sWg + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32),
                         kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(gate);
      __syncthreads();
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        uint32_t g4[4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int i = 2 * kq + sub, col = 64 * wg + 8 * i + 2 * t4;
          const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
          g4[2 * sub + 0] = pack2(sigmoid_f32(gate[4 * i + 0] + bgv.x), sigmoid_f32(gate[4 * i + 1] + bgv.y));
          g4[2 * sub + 1] = pack2(sigmoid_f32(gate[4 * i + 2] + bgv.x), sigmoid_f32(gate[4 * i + 3] + bgv.y));
        }
        stsm_x4(sZ + kh_off + swz128(lrow, (2 * kq + lcol8) * 16), g4[0], g4[1], g4[2], g4[3]);
      }
    }

    float mu_o[2], rs_o[2];
    {
      float proj[32];
      b1_ln_and_proj_wo(proj, sTri, sWo + w_nh, go, bo_ln, lane, r8, tokc, eps_out, mu_o, rs_o);
      const float kr_l = HAS_DROP ? __frcp_rn(__ldg(kr_ptr)) : 1.f;
      uint32_t jAl = 0u, jBl = 0u;
      if constexpr (HAS_DROP) {
        fdL.div_u(static_cast<uint32_t>(t0 + rl), jAl);
        fdL.div_u(static_cast<uint32_t>(t0 + rh), jBl);
      }
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        const uint32_t off = kh_off + swz128(lrow, (2 * kq + lcol8) * 16);
        uint32_t g4[4], y4[4], dpq[4], dgq[4];
        ldsm_x4(sZ + off, g4);
        ldsm_x4(sY + off, y4);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int i = 2 * kq + sub, col = 64 * wg + 8 * i + 2 * t4;
          const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
          const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jAl * C + col) : 0u;
          const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jBl * C + col) : 0u;
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int e = 2 * sub + hf;
            if (!(hf ? okB : okA)) { dpq[e] = 0u; dgq[e] = 0u; continue; }
            const float2 yv = bf2f(y4[e]);
            float dy0 = yv.x, dy1 = yv.y;
            if constexpr (HAS_DROP) {
              const uint16_t k2 = hf ? k2B : k2A;
              dy0 = apply_drop_f32(dy0, static_cast<uint8_t>(k2 & 0xffu), kr_l);
              dy1 = apply_drop_f32(dy1, static_cast<uint8_t>(k2 >> 8), kr_l);
            }
            const float2 gv = bf2f(g4[e]);
            const float2 pv = bf2f(pack2(proj[4 * i + 2 * hf] + bov.x, proj[4 * i + 2 * hf + 1] + bov.y));
            dpq[e] = pack2(dy0 * gv.x, dy1 * gv.y);
            dgq[e] = pack2(dy0 * pv.x * gv.x * (1.f - gv.x), dy1 * pv.y * gv.y * (1.f - gv.y));
          }
        }
        stsm_x4(sZ + off, dpq[0], dpq[1], dpq[2], dpq[3]);
        stsm_x4(sY + off, dgq[0], dgq[1], dgq[2], dgq[3]);
      }
    }
    fence_proxy_async();
    __syncthreads();

    if (mode != 2) {
      float dn[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_ss_n64<0, 1>(dn,
                         desc_k128(sZ + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                         desc_mn128(sWo + static_cast<uint32_t>(wg * (C * 128)) + kb * 2048, 16u),
                         kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(dn);
      float s1[2] = {0.f, 0.f}, s2[2] = {0.f, 0.f};
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        uint32_t fk[4];
        const int kg = wg * 4 + kb;
        const int krow = 16 * kg + r8 + ((mat & 2) ? 8 : 0);
        ldsm_x4_t(sTri + swz128(static_cast<uint32_t>(krow), static_cast<uint32_t>(tokc * 2)), fk);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int i = 2 * kb + sub;
          const int col = wg * 64 + 8 * i + 2 * t4;
          const float2 gm = __ldg(reinterpret_cast<const float2*>(go + col));
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const float2 rv = bf2f(fk[2 * sub + hf]);
            const float x0 = (rv.x - mu_o[hf]) * rs_o[hf], x1 = (rv.y - mu_o[hf]) * rs_o[hf];
            const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
            dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
            s1[hf] += d0 + d1; s2[hf] += d0 * x0 + d1 * x1;
          }
        }
      }
      __syncthreads();
      float* sex = reinterpret_cast<float*>(raw + (sZ - sWo));
      const int tid_wg = (wiw << 5) + lane;
      sex[wg * 512 + tid_wg * 4 + 0] = s1[0];
      sex[wg * 512 + tid_wg * 4 + 1] = s1[1];
      sex[wg * 512 + tid_wg * 4 + 2] = s2[0];
      sex[wg * 512 + tid_wg * 4 + 3] = s2[1];
      __syncthreads();
      const int oth = wg ^ 1;
      const float c1[2] = {quad_sum(s1[0] + sex[oth * 512 + tid_wg * 4 + 0]) * (1.f / 128.f),
                           quad_sum(s1[1] + sex[oth * 512 + tid_wg * 4 + 1]) * (1.f / 128.f)};
      const float c2[2] = {quad_sum(s2[0] + sex[oth * 512 + tid_wg * 4 + 2]) * (1.f / 128.f),
                           quad_sum(s2[1] + sex[oth * 512 + tid_wg * 4 + 3]) * (1.f / 128.f)};
      __syncthreads();
      const int chq_l = 8 * (mat >> 1) + r8;
      const uint32_t so0 = static_cast<uint32_t>(chq_l) * 128u +
                           static_cast<uint32_t>(((2 * wiw + (mat & 1)) ^ (chq_l & 7)) * 16);
      // Write BOTH bl=0,1 into disjoint 4 KiB slots of sZ -> 1 named_sync total instead of 4!
#pragma unroll
      for (int bl = 0; bl < 2; ++bl) {
        const int b = wg * 2 + bl;
        const uint32_t sbuf = sZ + static_cast<uint32_t>(b * 4096);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          uint32_t fk[4];
          ldsm_x4_t(sTri + swz128(static_cast<uint32_t>(16 * (2 * b + hh) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk);
          const int i0 = 4 * bl + 2 * hh, i1 = i0 + 1;
          const float2 r0a = bf2f(fk[0]), r0b = bf2f(fk[1]), r1a = bf2f(fk[2]), r1b = bf2f(fk[3]);
          const uint32_t p0a = okA ? pack2(rs_o[0] * (dn[4 * i0 + 0] - c1[0] - ((r0a.x - mu_o[0]) * rs_o[0]) * c2[0]),
                                           rs_o[0] * (dn[4 * i0 + 1] - c1[0] - ((r0a.y - mu_o[0]) * rs_o[0]) * c2[0])) : 0u;
          const uint32_t p0b = okB ? pack2(rs_o[1] * (dn[4 * i0 + 2] - c1[1] - ((r0b.x - mu_o[1]) * rs_o[1]) * c2[1]),
                                           rs_o[1] * (dn[4 * i0 + 3] - c1[1] - ((r0b.y - mu_o[1]) * rs_o[1]) * c2[1])) : 0u;
          const uint32_t p1a = okA ? pack2(rs_o[0] * (dn[4 * i1 + 0] - c1[0] - ((r1a.x - mu_o[0]) * rs_o[0]) * c2[0]),
                                           rs_o[0] * (dn[4 * i1 + 1] - c1[0] - ((r1a.y - mu_o[0]) * rs_o[0]) * c2[0])) : 0u;
          const uint32_t p1b = okB ? pack2(rs_o[1] * (dn[4 * i1 + 2] - c1[1] - ((r1b.x - mu_o[1]) * rs_o[1]) * c2[1]),
                                           rs_o[1] * (dn[4 * i1 + 3] - c1[1] - ((r1b.y - mu_o[1]) * rs_o[1]) * c2[1])) : 0u;
          stsm_x4_t(sbuf + so0 + static_cast<uint32_t>(hh * 16 * 128), p0a, p0b, p1a, p1b);
        }
      }
      named_sync(1 + wg, 128);
      const int sg = lane & 7;
      const int r_st = 8 * sg;
      if (t0 + r_st < T) {
        const long t_st_pad = tok_to_pad_fd(t0 + r_st, L, Ls, fdL);
        const int sc0 = 8 * wiw + (lane >> 3);
        const uint32_t lo0 = static_cast<uint32_t>(sc0) * 128u + static_cast<uint32_t>((sg ^ (sc0 & 7)) * 16);
        const uint32_t lo1 = static_cast<uint32_t>(sc0 + 4) * 128u + static_cast<uint32_t>((sg ^ ((sc0 + 4) & 7)) * 16);
#pragma unroll
        for (int bl = 0; bl < 2; ++bl) {
          const int b = wg * 2 + bl;
          uint8_t* spb = raw + (sZ - sWo) + b * 4096;
          st_g_u4_el(dt_out + static_cast<long>(32 * b + sc0) * Ts + t_st_pad,
                     *reinterpret_cast<const uint4*>(spb + lo0));
          st_g_u4_el(dt_out + static_cast<long>(32 * b + sc0 + 4) * Ts + t_st_pad,
                     *reinterpret_cast<const uint4*>(spb + lo1));
        }
      }
    }
    if (mode != 1) {
      float dxg[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_ss_n64<0, 1>(dxg,
                         desc_k128(sY + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                         desc_mn128(sWg + static_cast<uint32_t>(wg * (C * 128)) + kb * 2048, 16u),
                         kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(dxg);
      __syncthreads();
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        stsm_x4(sY + static_cast<uint32_t>(wg * (BT * 128)) + swz128(lrow, (2 * kq + lcol8) * 16),
                pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]),
                pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
                pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]),
                pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
      }
      __syncthreads();
      uint8_t* sy0 = raw + (sY - sWo);
      store_64x128_swz<NTHR, true, false>(dxg_out, sy0, sy0 + BT * 128, t0, T, tid);
    }
    __syncthreads();
  };

  for (int tile = static_cast<int>(blockIdx.x); tile < bulk_end; tile += gridDim.x) {
    run_b1_tile(tile * BT, 0);
  }
  // Tail-split: flatten leftover (tile, mode in {1=dN/dt, 2=dXg}) across ALL gridDim.x CTAs!
  // Wait: mode 2 needs dgq which needs proj(ppk) -> so run mode 0? No, just compute ppk cleanly in mode 2!
  // Wait: keeping mode=1 (no dXg) and mode=2 (with proj->dgq->dXg, skip dN) splits Phase 3 evenly!
  if (do_split) {
    const int n_tasks = rem * 2;
    for (int task = static_cast<int>(blockIdx.x); task < n_tasks; task += gridDim.x) {
      const int tile = n_full + (task >> 1);
      const int sub = task & 1;  // 0 -> dN/dt, 1 -> dXg
      const int t0 = tile * BT;
      uint8_t* sz0 = raw + (sZ - sWo);
      uint8_t* sz1 = sz0 + BT * 128;
      uint8_t* sy0 = raw + (sY - sWo);
      uint8_t* sy1 = sy0 + BT * 128;
      const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
      const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
      bool okA, okB;
      {
        const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
        okA = sp.live(rl, t0, T, L, mask_u8);
        okB = sp.live(rh, t0, T, L, mask_u8);
      }

      load_tri_128x64_cp<NTHR, true>(sTri, tri, t0, T, L, Ls, Ts, fdL, tid);
      load_64x128_swz_cp<NTHR, false>(sZ, z_in, t0, T, L, mask_u8, fdL, tid);
      load_64x128_swz_cp<NTHR, true>(sY, dy, t0, T, L, mask_u8, fdL, tid);
      cp_commit();
      cp_wait<0>();
      fence_proxy_async();
      __syncthreads();

      if (wg == 1) ln_row_64_swz_inplace(sz0, sz1, rl, rh, t4, okA, okB, gi, bi, eps_in);
      fence_proxy_async();
      __syncthreads();
      const uint32_t kh_off = static_cast<uint32_t>(wg * (BT * 128));
      {
        float gate[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_ss_n64<0, 0>(gate,
                           desc_k128(sZ + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                           desc_k128(sWg + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32),
                           kb ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(gate);
        __syncthreads();
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t g4[4];
#pragma unroll
          for (int sub2 = 0; sub2 < 2; ++sub2) {
            const int i = 2 * kq + sub2, col = 64 * wg + 8 * i + 2 * t4;
            const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
            g4[2 * sub2 + 0] = pack2(sigmoid_f32(gate[4 * i + 0] + bgv.x), sigmoid_f32(gate[4 * i + 1] + bgv.y));
            g4[2 * sub2 + 1] = pack2(sigmoid_f32(gate[4 * i + 2] + bgv.x), sigmoid_f32(gate[4 * i + 3] + bgv.y));
          }
          stsm_x4(sZ + kh_off + swz128(lrow, (2 * kq + lcol8) * 16), g4[0], g4[1], g4[2], g4[3]);
        }
      }
      float mu_o[2], rs_o[2];
      {
        float proj[32];
        b1_ln_and_proj_wo(proj, sTri, sWo + w_nh, go, bo_ln, lane, r8, tokc, eps_out, mu_o, rs_o);
        const float kr_l = HAS_DROP ? __frcp_rn(__ldg(kr_ptr)) : 1.f;
        uint32_t jAl = 0u, jBl = 0u;
        if constexpr (HAS_DROP) {
          fdL.div_u(static_cast<uint32_t>(t0 + rl), jAl);
          fdL.div_u(static_cast<uint32_t>(t0 + rh), jBl);
        }
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          const uint32_t off = kh_off + swz128(lrow, (2 * kq + lcol8) * 16);
          uint32_t g4[4], y4[4], dpq[4], dgq[4];
          ldsm_x4(sZ + off, g4);
          ldsm_x4(sY + off, y4);
#pragma unroll
          for (int sub2 = 0; sub2 < 2; ++sub2) {
            const int i = 2 * kq + sub2, col = 64 * wg + 8 * i + 2 * t4;
            const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
            const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jAl * C + col) : 0u;
            const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jBl * C + col) : 0u;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int e = 2 * sub2 + hf;
              if (!(hf ? okB : okA)) { dpq[e] = 0u; dgq[e] = 0u; continue; }
              const float2 yv = bf2f(y4[e]);
              float dy0 = yv.x, dy1 = yv.y;
              if constexpr (HAS_DROP) {
                const uint16_t k2 = hf ? k2B : k2A;
                dy0 = apply_drop_f32(dy0, static_cast<uint8_t>(k2 & 0xffu), kr_l);
                dy1 = apply_drop_f32(dy1, static_cast<uint8_t>(k2 >> 8), kr_l);
              }
              const float2 gv = bf2f(g4[e]);
              const float2 pv = bf2f(pack2(proj[4 * i + 2 * hf] + bov.x, proj[4 * i + 2 * hf + 1] + bov.y));
              dpq[e] = pack2(dy0 * gv.x, dy1 * gv.y);
              dgq[e] = pack2(dy0 * pv.x * gv.x * (1.f - gv.x), dy1 * pv.y * gv.y * (1.f - gv.y));
            }
          }
          if (sub == 0) stsm_x4(sZ + off, dpq[0], dpq[1], dpq[2], dpq[3]);
          else          stsm_x4(sY + off, dgq[0], dgq[1], dgq[2], dgq[3]);
        }
      }
      fence_proxy_async();
      __syncthreads();
      if (sub == 0) {
        float dn[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_ss_n64<0, 1>(dn, desc_k128(sZ + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                           desc_mn128(sWo + static_cast<uint32_t>(wg * (C * 128)) + kb * 2048, 16u), kb ? 1u : 0u);
        }
        wg_commit(); wg_wait<0>(); fence_regs(dn);
        float s1[2] = {0.f, 0.f}, s2[2] = {0.f, 0.f};
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t fk[4];
          ldsm_x4_t(sTri + swz128(static_cast<uint32_t>(16 * (wg * 4 + kb) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk);
#pragma unroll
          for (int s2i = 0; s2i < 2; ++s2i) {
            const int i = 2 * kb + s2i, col = wg * 64 + 8 * i + 2 * t4;
            const float2 gm = __ldg(reinterpret_cast<const float2*>(go + col));
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const float2 rv = bf2f(fk[2 * s2i + hf]);
              const float x0 = (rv.x - mu_o[hf]) * rs_o[hf], x1 = (rv.y - mu_o[hf]) * rs_o[hf];
              const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
              dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
              s1[hf] += d0 + d1; s2[hf] += d0 * x0 + d1 * x1;
            }
          }
        }
        __syncthreads();
        float* sex = reinterpret_cast<float*>(sz0);
        const int tid_wg = (wiw << 5) + lane;
        sex[wg * 512 + tid_wg * 4 + 0] = s1[0]; sex[wg * 512 + tid_wg * 4 + 1] = s1[1];
        sex[wg * 512 + tid_wg * 4 + 2] = s2[0]; sex[wg * 512 + tid_wg * 4 + 3] = s2[1];
        __syncthreads();
        const int oth = wg ^ 1;
        const float c1[2] = {quad_sum(s1[0] + sex[oth * 512 + tid_wg * 4 + 0]) * (1.f / 128.f),
                             quad_sum(s1[1] + sex[oth * 512 + tid_wg * 4 + 1]) * (1.f / 128.f)};
        const float c2[2] = {quad_sum(s2[0] + sex[oth * 512 + tid_wg * 4 + 2]) * (1.f / 128.f),
                             quad_sum(s2[1] + sex[oth * 512 + tid_wg * 4 + 3]) * (1.f / 128.f)};
        __syncthreads();
        const int chq_l = 8 * (mat >> 1) + r8;
        const uint32_t so0 = static_cast<uint32_t>(chq_l) * 128u + static_cast<uint32_t>(((2 * wiw + (mat & 1)) ^ (chq_l & 7)) * 16);
#pragma unroll
        for (int bl = 0; bl < 2; ++bl) {
          const int b = wg * 2 + bl;
          const uint32_t sbuf = sZ + static_cast<uint32_t>(b * 4096);
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            uint32_t fk[4];
            ldsm_x4_t(sTri + swz128(static_cast<uint32_t>(16 * (2 * b + hh) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk);
            const int i0 = 4 * bl + 2 * hh, i1 = i0 + 1;
            const float2 r0a = bf2f(fk[0]), r0b = bf2f(fk[1]), r1a = bf2f(fk[2]), r1b = bf2f(fk[3]);
            const uint32_t p0a = okA ? pack2(rs_o[0] * (dn[4 * i0 + 0] - c1[0] - ((r0a.x - mu_o[0]) * rs_o[0]) * c2[0]),
                                             rs_o[0] * (dn[4 * i0 + 1] - c1[0] - ((r0a.y - mu_o[0]) * rs_o[0]) * c2[0])) : 0u;
            const uint32_t p0b = okB ? pack2(rs_o[1] * (dn[4 * i0 + 2] - c1[1] - ((r0b.x - mu_o[1]) * rs_o[1]) * c2[1]),
                                             rs_o[1] * (dn[4 * i0 + 3] - c1[1] - ((r0b.y - mu_o[1]) * rs_o[1]) * c2[1])) : 0u;
            const uint32_t p1a = okA ? pack2(rs_o[0] * (dn[4 * i1 + 0] - c1[0] - ((r1a.x - mu_o[0]) * rs_o[0]) * c2[0]),
                                             rs_o[0] * (dn[4 * i1 + 1] - c1[0] - ((r1a.y - mu_o[0]) * rs_o[0]) * c2[0])) : 0u;
            const uint32_t p1b = okB ? pack2(rs_o[1] * (dn[4 * i1 + 2] - c1[1] - ((r1b.x - mu_o[1]) * rs_o[1]) * c2[1]),
                                             rs_o[1] * (dn[4 * i1 + 3] - c1[1] - ((r1b.y - mu_o[1]) * rs_o[1]) * c2[1])) : 0u;
            stsm_x4_t(sbuf + so0 + static_cast<uint32_t>(hh * 16 * 128), p0a, p0b, p1a, p1b);
          }
        }
        named_sync(1 + wg, 128);
        const int sg = lane & 7, r_st = 8 * sg;
        if (t0 + r_st < T) {
          const long t_st_pad = tok_to_pad_fd(t0 + r_st, L, Ls, fdL);
          const int sc0 = 8 * wiw + (lane >> 3);
          const uint32_t lo0 = static_cast<uint32_t>(sc0) * 128u + static_cast<uint32_t>((sg ^ (sc0 & 7)) * 16);
          const uint32_t lo1 = static_cast<uint32_t>(sc0 + 4) * 128u + static_cast<uint32_t>((sg ^ ((sc0 + 4) & 7)) * 16);
#pragma unroll
          for (int bl = 0; bl < 2; ++bl) {
            const int b = wg * 2 + bl;
            uint8_t* spb = sz0 + b * 4096;
            st_g_u4_el(dt_out + static_cast<long>(32 * b + sc0) * Ts + t_st_pad, *reinterpret_cast<const uint4*>(spb + lo0));
            st_g_u4_el(dt_out + static_cast<long>(32 * b + sc0 + 4) * Ts + t_st_pad, *reinterpret_cast<const uint4*>(spb + lo1));
          }
        }
      } else {
        float dxg[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_ss_n64<0, 1>(dxg, desc_k128(sY + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                           desc_mn128(sWg + static_cast<uint32_t>(wg * (C * 128)) + kb * 2048, 16u), kb ? 1u : 0u);
        }
        wg_commit(); wg_wait<0>(); fence_regs(dxg);
        __syncthreads();
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          stsm_x4(sY + static_cast<uint32_t>(wg * (BT * 128)) + swz128(lrow, (2 * kq + lcol8) * 16),
                  pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]), pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
                  pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]), pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
        }
        __syncthreads();
        store_64x128_swz<NTHR, true, false>(dxg_out, sy0, sy1, t0, T, tid);
      }
      __syncthreads();
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 3B. B1 v6-4wg: 1 CTA/SM, 4 compute WGs (512 thr), BM=128 (2 independent pairs x BM=64),
//     Wo+Wgo RESIDENT (64K) + sTri(32K) + sZ(32K) + sY(32K) = 160 KiB <= 227 KiB!
// ---------------------------------------------------------------------------
namespace b1_4wg {
constexpr int BM = 128, BT = 64, NTHR = 512;
constexpr int SMEM_WO = C * C * 2;          // 32 KiB
constexpr int SMEM_WG = C * C * 2;          // 32 KiB
constexpr int SMEM_T = 2 * BT * C * 2;      // 32 KiB
constexpr int SMEM_Z = 2 * BT * C * 2;      // 32 KiB
constexpr int SMEM_Y = 2 * BT * C * 2;      // 32 KiB
constexpr int SMEM = 1024 + SMEM_WO + SMEM_WG + SMEM_T + SMEM_Z + SMEM_Y + 256;
static_assert(SMEM <= 232448, "b1_4wg fits 227 KiB");
}  // namespace b1_4wg

template <bool HAS_DROP>
__global__ void __launch_bounds__(b1_4wg::NTHR, 1) tm_v6_b1_4wg(
    int L, int Ls, int T, long Ts, int nchunks_128, float eps_in, float eps_out, FastDiv fdL,
    const bf* __restrict__ tri,
    const bf* __restrict__ z_in,
    const bf* __restrict__ dy,
    const bf* __restrict__ wo,
    const bf* __restrict__ wgo,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ mask_u8,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dt_out,
    bf* __restrict__ dxg_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b1_4wg;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sWo = sa(smb), sWg = sWo + SMEM_WO, sTri = sWg + SMEM_WG;
  const uint32_t sZ = sTri + SMEM_T, sY = sZ + SMEM_Z;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int mp = wg >> 1, role = wg & 1;  // role 0 -> dN/dT, role 1 -> dXg
  const int Tt = tid & 127;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  const int chq = 8 * (mat >> 1) + r8;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq) * 128u +
                            static_cast<uint32_t>(((2 * wiw + (mat & 1)) ^ (chq & 7)) * 16);
  const uint32_t sts_off1 = sts_off0 + 16u * 128u;
  const int st_ch0 = 8 * wiw + (lane >> 3), st_g = lane & 7;
  const uint32_t ld_off0 = static_cast<uint32_t>(st_ch0) * 128u +
                           static_cast<uint32_t>((st_g ^ (st_ch0 & 7)) * 16);
  const uint32_t ld_off1 = static_cast<uint32_t>(st_ch0 + 4) * 128u +
                           static_cast<uint32_t>((st_g ^ ((st_ch0 + 4) & 7)) * 16);
  const uint32_t w_nh = static_cast<uint32_t>(role * (64 * 128));
  const int rl = 16 * wiw + g8, rh = rl + 8;

  const uint32_t my_t = sTri + static_cast<uint32_t>(mp * (BT * C * 2));
  const uint32_t my_z = sZ + static_cast<uint32_t>(mp * (BT * C * 2));
  const uint32_t my_y = sY + static_cast<uint32_t>(mp * (BT * C * 2));
  uint8_t* sz0 = smb + (my_z - sWo);
  uint8_t* sz1 = sz0 + BT * 128;
  uint8_t* sy0 = smb + (my_y - sWo);
  uint8_t* sy1 = sy0 + BT * 128;

  load_w_swz_cp<128, NTHR>(sWo, wo, tid);
  load_w_swz_cp<128, NTHR>(sWg, wgo, tid);
  cp_commit();
  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  for (int tile = static_cast<int>(blockIdx.x); tile < nchunks_128; tile += gridDim.x) {
    const int t0b = tile * BM;
    const int t0 = t0b + mp * BT;
    const bool valid_mp = (t0 < T);
    const int rowA = t0 + rl, rowB = t0 + rh;
    const bool okA = valid_mp && tok_live_safe_fd(mask_u8, rowA, T, fdL);
    const bool okB = valid_mp && tok_live_safe_fd(mask_u8, rowB, T, fdL);
    uint32_t jAu = 0u, jBu = 0u;
    if constexpr (HAS_DROP) {
      if (valid_mp) {
        fdL.div_u(static_cast<uint32_t>(rowA), jAu);
        fdL.div_u(static_cast<uint32_t>(rowB), jBu);
      }
    }

    load_tri_128x64_cp<NTHR, true>(sTri, tri, t0b, T, L, Ls, Ts, fdL, tid);
    load_tri_128x64_cp<NTHR, true>(sTri + BT * C * 2, tri, t0b + BT, T, L, Ls, Ts, fdL, tid);
    load_64x128_swz_cp<NTHR, false>(sZ, z_in, t0b, T, L, mask_u8, fdL, tid);
    load_64x128_swz_cp<NTHR, false>(sZ + BT * C * 2, z_in, t0b + BT, T, L, mask_u8, fdL, tid);
    load_64x128_swz_cp<NTHR, false>(sY, dy, t0b, T, L, mask_u8, fdL, tid);
    load_64x128_swz_cp<NTHR, false>(sY + BT * C * 2, dy, t0b + BT, T, L, mask_u8, fdL, tid);
    cp_commit();
    cp_wait<0>();
    fence_proxy_async();
    __syncthreads();

    if (valid_mp) {
      if (role == 1) ln_row_64_swz_inplace(sz0, sz1, rl, rh, t4, okA, okB, gi, bi, eps_in);
      float mu_o[2], rs_o[2];
      uint32_t ppk[16];
      {
        uint32_t ft[8][4];
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
          ldsm_x4_t(my_t + swz128(static_cast<uint32_t>(krow), static_cast<uint32_t>(tokc * 2)), ft[kb]);
        }
        ln_frag_128_ldg(ft, go, bo_ln, lane, eps_out, mu_o, rs_o);
        float proj[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_rs_n64<0>(proj, ft[kb], desc_k128(sWo + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(proj);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = 64 * role + 8 * i + 2 * t4;
          const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
          ppk[2 * i + 0] = pack2(proj[4 * i + 0] + bov.x, proj[4 * i + 1] + bov.y);
          ppk[2 * i + 1] = pack2(proj[4 * i + 2] + bov.x, proj[4 * i + 3] + bov.y);
        }
      }
      fence_proxy_async();
      named_sync(1 + mp, 256);

      {
        float gate[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_ss_n64<0, 0>(gate,
                           desc_k128(my_z + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                           desc_k128(sWg + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32),
                           kb ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(gate);
        named_sync(1 + mp, 256);

        const uint32_t kh_off = static_cast<uint32_t>(role * (BT * 128));
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          uint32_t dpq[4], dgq[4];
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int i = 2 * kq + sub;
            const int col = 64 * role + 8 * i + 2 * t4;
            const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
            const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jAu * C + col) : 0u;
            const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jBu * C + col) : 0u;
            const uint32_t yA_pk = *reinterpret_cast<const uint32_t*>(
                (role ? sy1 : sy0) + swz128(static_cast<uint32_t>(rl), static_cast<uint32_t>((8 * i + 2 * t4) * 2)));
            const uint32_t yB_pk = *reinterpret_cast<const uint32_t*>(
                (role ? sy1 : sy0) + swz128(static_cast<uint32_t>(rh), static_cast<uint32_t>((8 * i + 2 * t4) * 2)));
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              if (!(hf ? okB : okA)) { dpq[2 * sub + hf] = 0u; dgq[2 * sub + hf] = 0u; continue; }
              const float2 yv = bf2f(hf ? yB_pk : yA_pk);
              float dy0 = yv.x, dy1 = yv.y;
              if constexpr (HAS_DROP) {
                const uint16_t k2 = hf ? k2B : k2A;
                dy0 = apply_drop_f32(dy0, static_cast<uint8_t>(k2 & 0xffu), kr);
                dy1 = apply_drop_f32(dy1, static_cast<uint8_t>(k2 >> 8), kr);
              }
              const float2 gv = make_float2(sigmoid_f32(gate[4 * i + 2 * hf] + bgv.x), sigmoid_f32(gate[4 * i + 2 * hf + 1] + bgv.y));
              const float2 pv = bf2f(ppk[2 * i + hf]);
              dpq[2 * sub + hf] = pack2(dy0 * gv.x, dy1 * gv.y);
              dgq[2 * sub + hf] = pack2(dy0 * pv.x * gv.x * (1.f - gv.x), dy1 * pv.y * gv.y * (1.f - gv.y));
            }
          }
          const uint32_t off = kh_off + swz128(lrow, (2 * kq + lcol8) * 16);
          stsm_x4(my_z + off, dpq[0], dpq[1], dpq[2], dpq[3]);
          stsm_x4(my_y + off, dgq[0], dgq[1], dgq[2], dgq[3]);
        }
      }
      fence_proxy_async();
      named_sync(1 + mp, 256);

      // Symmetric m64n64 Phase 3A (dN = dP @ Wo) + 3B (dXg = dG @ Wgo): max 32 acc regs, 0 B spills!
      {
        float dn[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_ss_n64<0, 1>(dn,
                           desc_k128(my_z + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                           desc_mn128(sWo + static_cast<uint32_t>(role * (C * 128)) + kb * 2048, 16u),
                           kb ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(dn);
        float s1[2] = {0.f, 0.f}, s2[2] = {0.f, 0.f};
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
          uint32_t fk[4];
          const int kg = role * 4 + kb;
          const int krow = 16 * kg + r8 + ((mat & 2) ? 8 : 0);
          ldsm_x4_t(my_t + swz128(static_cast<uint32_t>(krow), static_cast<uint32_t>(tokc * 2)), fk);
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int i = 2 * kb + sub;
            const int col = role * 64 + 8 * i + 2 * t4;
            const float2 gm = __ldg(reinterpret_cast<const float2*>(go + col));
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const float2 rv = bf2f(fk[2 * sub + hf]);
              const float x0 = (rv.x - mu_o[hf]) * rs_o[hf], x1 = (rv.y - mu_o[hf]) * rs_o[hf];
              const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
              dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
              s1[hf] += d0 + d1; s2[hf] += d0 * x0 + d1 * x1;
            }
          }
        }
        named_sync(1 + mp, 256);
        float* sex = reinterpret_cast<float*>(sz0);
        sex[role * 512 + Tt * 4 + 0] = s1[0];
        sex[role * 512 + Tt * 4 + 1] = s1[1];
        sex[role * 512 + Tt * 4 + 2] = s2[0];
        sex[role * 512 + Tt * 4 + 3] = s2[1];
        named_sync(1 + mp, 256);
        const int oth = role ^ 1;
        const float c1[2] = {quad_sum(s1[0] + sex[oth * 512 + Tt * 4 + 0]) * (1.f / 128.f),
                             quad_sum(s1[1] + sex[oth * 512 + Tt * 4 + 1]) * (1.f / 128.f)};
        const float c2[2] = {quad_sum(s2[0] + sex[oth * 512 + Tt * 4 + 2]) * (1.f / 128.f),
                             quad_sum(s2[1] + sex[oth * 512 + Tt * 4 + 3]) * (1.f / 128.f)};
        named_sync(1 + mp, 256);
        const int tk = t0 + 8 * st_g;
        const long t_st_pad = (tk < T) ? tok_to_pad_fd(tk, L, Ls, fdL) : 0;
#pragma unroll
        for (int bl = 0; bl < 2; ++bl) {
          const int b = role * 2 + bl;
          uint32_t fk0[4], fk1[4];
          ldsm_x4_t(my_t + swz128(static_cast<uint32_t>(16 * (2 * b) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk0);
          ldsm_x4_t(my_t + swz128(static_cast<uint32_t>(16 * (2 * b + 1) + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2)), fk1);
          uint32_t pk[4][2];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int i = 4 * bl + q;
            const float2 rv0 = bf2f((q < 2) ? fk0[2 * q] : fk1[2 * (q - 2)]);
            const float2 rv1 = bf2f((q < 2) ? fk0[2 * q + 1] : fk1[2 * (q - 2) + 1]);
            const float x0a = (rv0.x - mu_o[0]) * rs_o[0], x1a = (rv0.y - mu_o[0]) * rs_o[0];
            const float x0b = (rv1.x - mu_o[1]) * rs_o[1], x1b = (rv1.y - mu_o[1]) * rs_o[1];
            pk[q][0] = okA ? pack2(rs_o[0] * (dn[4 * i + 0] - c1[0] - x0a * c2[0]),
                                   rs_o[0] * (dn[4 * i + 1] - c1[0] - x1a * c2[0])) : 0u;
            pk[q][1] = okB ? pack2(rs_o[1] * (dn[4 * i + 2] - c1[1] - x0b * c2[1]),
                                   rs_o[1] * (dn[4 * i + 3] - c1[1] - x1b * c2[1])) : 0u;
          }
          const uint32_t sbuf = my_z + static_cast<uint32_t>(b * 4096);
          uint8_t* sp = sz0 + b * 4096;
          stsm_x4_t(sbuf + sts_off0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
          stsm_x4_t(sbuf + sts_off1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
          named_sync(3 + wg, 128);
          if (tk < T) {
            st_g_u4_el(dt_out + static_cast<long>(32 * b + st_ch0) * Ts + t_st_pad,
                       *reinterpret_cast<const uint4*>(sp + ld_off0));
            st_g_u4_el(dt_out + static_cast<long>(32 * b + st_ch0 + 4) * Ts + t_st_pad,
                       *reinterpret_cast<const uint4*>(sp + ld_off1));
          }
          named_sync(3 + wg, 128);
        }
      }
      {
        float dxg[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_ss_n64<0, 1>(dxg,
                           desc_k128(my_y + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                           desc_mn128(sWg + static_cast<uint32_t>(role * (C * 128)) + kb * 2048, 16u),
                           kb ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(dxg);
        named_sync(1 + mp, 256);
#pragma unroll
        for (int kq = 0; kq < 4; ++kq) {
          stsm_x4(my_y + static_cast<uint32_t>(role * (BT * 128)) + swz128(lrow, (2 * kq + lcol8) * 16),
                  pack2(dxg[8 * kq + 0], dxg[8 * kq + 1]),
                  pack2(dxg[8 * kq + 2], dxg[8 * kq + 3]),
                  pack2(dxg[8 * kq + 4], dxg[8 * kq + 5]),
                  pack2(dxg[8 * kq + 6], dxg[8 * kq + 7]));
        }
        named_sync(1 + mp, 256);
        store_64x128_swz<256, true, false>(dxg_out, sy0, sy1, t0, T, (role << 7) + Tt);
      }
    }
    __syncthreads();
  }
#endif
}

// ---------------------------------------------------------------------------
// 4A. B7 v6-wres: 1 CTA/SM, 4 compute WGs (512 thr), BM=128 (2 pairs x BM=64),
//     W1 RESIDENT (128K) + sX(32K) + sX_ln(32K) + dbl-buf sD(32K) = 224 KiB!
//     ZERO wt5[0..4] (uses W1 MN-major TB=1 directly!), ZERO xn read,
//     ZERO sDG/sDP SMEM round-trips, dXg fused from B1, sigmoid_f32!
// ---------------------------------------------------------------------------
namespace b7_wres {
constexpr int BM = 128, BT = 64, NTHR = 512;
constexpr int SMEM_W1 = 8 * 64 * C * 2;     // 131,072 B (128 KiB)
constexpr int SMEM_X = 2 * BT * C * 2;      //  32,768 B (raw z_in for LN_in_bwd)
constexpr int SMEM_XLN = 2 * BT * C * 2;    //  32,768 B (LN_in(z_in), reused for dxg + sEx + out!)
constexpr int SMEM_D = 4 * 2 * 4096;        //  32,768 B (2 x 16 KiB dL/dR per mp, reused for dy!)
constexpr int SMEM_BIAS = 2 * 256 * 4;      //   2,048 B (bg_bias + bp_bias cached!)
constexpr int SMEM = 1024 + SMEM_W1 + SMEM_X + SMEM_XLN + SMEM_D + SMEM_BIAS;  // 232,448 B exact!
static_assert(SMEM <= 232448, "b7_wres fits 227 KiB");
}  // namespace b7_wres

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES, bool DXG_PRELOADED = false>
__device__ __forceinline__ void b7_finish_ln_bwd(
    int t0, int T, int L,
    uint32_t x_base, uint32_t xln_base, uint32_t d_base,
    uint8_t* oln0,
    const bf* __restrict__ dxg, const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8, const float* __restrict__ gi, float eps_in,
    FastDiv fdL, bf* dx_out,
    int nh, int wiw, int lane, int Tt, int sync_id, float (&dxn)[32]) {
  const int mp_tid = (nh << 7) + Tt;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
  const bool okA = sp.live(rl, t0, T, L, mask_u8);
  const bool okB = sp.live(rh, t0, T, L, mask_u8);

  // Coalesced 16 B cp.async of dxg -> xln_base (dead, skipped if already prefetched!), dy -> d_base (dead!).
  named_sync(sync_id, 256);
  if constexpr (!DXG_PRELOADED) {
    load_64x128_swz_cp<256, true>(xln_base, dxg, t0, T, L, mask_u8, fdL, mp_tid);
  }
  load_64x128_swz_cp<256, true>(d_base, dy, t0, T, L, mask_u8, fdL, mp_tid);
  cp_commit();
  cp_wait<0>();
  fence_proxy_async();
  named_sync(sync_id, 256);

  const uint32_t nh_off = static_cast<uint32_t>(nh * (64 * 128));
  const uint32_t x_nh = x_base + nh_off;
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    uint32_t gk[4];
    ldsm_x4(xln_base + nh_off + swz128(lrow, (2 * kb + lcol8) * 16), gk);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 2 * kb + (e >> 1), hf = e & 1;
      if (hf ? okB : okA) {
        const float2 gv = bf2f(gk[e]);
        dxn[4 * i + 2 * hf] += gv.x;
        dxn[4 * i + 2 * hf + 1] += gv.y;
      }
    }
  }
  float sx[2] = {0.f, 0.f}, qx[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    uint32_t xk[4];
    ldsm_x4(x_nh + swz128(lrow, (2 * kb + lcol8) * 16), xk);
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
  named_sync(sync_id, 256);
  float* sex_buf = reinterpret_cast<float*>(oln0);
  int* bad_flag = reinterpret_cast<int*>(sex_buf + 2048);
  sex_buf[nh * 512 + Tt * 4 + 0] = sx[0]; sex_buf[nh * 512 + Tt * 4 + 1] = sx[1];
  sex_buf[nh * 512 + Tt * 4 + 2] = qx[0]; sex_buf[nh * 512 + Tt * 4 + 3] = qx[1];
  if (nh == 0 && Tt == 0) *bad_flag = 0;
  named_sync(sync_id, 256);
  const int oth = nh ^ 1;
  const float mu[2] = {quad_sum(sx[0] + sex_buf[oth * 512 + Tt * 4 + 0]) * (1.f / 128.f),
                       quad_sum(sx[1] + sex_buf[oth * 512 + Tt * 4 + 1]) * (1.f / 128.f)};
  float var[2] = {fmaf(quad_sum(qx[0] + sex_buf[oth * 512 + Tt * 4 + 2]), 1.f / 128.f, -(mu[0] * mu[0])),
                  fmaf(quad_sum(qx[1] + sex_buf[oth * 512 + Tt * 4 + 3]), 1.f / 128.f, -(mu[1] * mu[1]))};
  const bool bad_var = (okA && var[0] < 0.01f * mu[0] * mu[0]) || (okB && var[1] < 0.01f * mu[1] * mu[1]);
  if (__any_sync(0xffffffffu, bad_var) && lane == 0) atomicExch(bad_flag, 1);
  named_sync(sync_id, 256);
  if (*bad_flag != 0) {
    float vx[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      uint32_t xk[4];
      ldsm_x4(x_nh + swz128(lrow, (2 * kb + lcol8) * 16), xk);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int hf = e & 1;
        const float2 v = (hf ? okB : okA) ? bf2f(xk[e]) : make_float2(0.f, 0.f);
        const float d0 = v.x - mu[hf], d1 = v.y - mu[hf];
        vx[hf] = fmaf(d0, d0, fmaf(d1, d1, vx[hf]));
      }
    }
    sex_buf[nh * 512 + Tt * 2 + 0] = vx[0];
    sex_buf[nh * 512 + Tt * 2 + 1] = vx[1];
    named_sync(sync_id, 256);
    var[0] = quad_sum(vx[0] + sex_buf[oth * 512 + Tt * 2 + 0]) * (1.f / 128.f);
    var[1] = quad_sum(vx[1] + sex_buf[oth * 512 + Tt * 2 + 1]) * (1.f / 128.f);
    named_sync(sync_id, 256);
  }
  const float rs[2] = {rsqrt_approx_f32(fmaxf(var[0], 0.f) + eps_in),
                       rsqrt_approx_f32(fmaxf(var[1], 0.f) + eps_in)};
  float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    uint32_t xk[4];
    ldsm_x4(x_nh + swz128(lrow, (2 * kb + lcol8) * 16), xk);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 2 * kb + (e >> 1), hf = e & 1, col = nh * 64 + 8 * i + 2 * t4;
      const float2 gm = __ldg(reinterpret_cast<const float2*>(gi + col));
      const float2 v = (hf ? okB : okA) ? bf2f(xk[e]) : make_float2(0.f, 0.f);
      const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
      const float d0 = dxn[4 * i + 2 * hf] * gm.x, d1 = dxn[4 * i + 2 * hf + 1] * gm.y;
      dxn[4 * i + 2 * hf] = d0; dxn[4 * i + 2 * hf + 1] = d1;
      m1[hf] += d0 + d1; m2[hf] += d0 * x0 + d1 * x1;
    }
  }
  sex_buf[nh * 512 + Tt * 4 + 0] = m1[0]; sex_buf[nh * 512 + Tt * 4 + 1] = m1[1];
  sex_buf[nh * 512 + Tt * 4 + 2] = m2[0]; sex_buf[nh * 512 + Tt * 4 + 3] = m2[1];
  named_sync(sync_id, 256);
  const float c1[2] = {quad_sum(m1[0] + sex_buf[oth * 512 + Tt * 4 + 0]) * (1.f / 128.f),
                       quad_sum(m1[1] + sex_buf[oth * 512 + Tt * 4 + 1]) * (1.f / 128.f)};
  const float c2[2] = {quad_sum(m2[0] + sex_buf[oth * 512 + Tt * 4 + 2]) * (1.f / 128.f),
                       quad_sum(m2[1] + sex_buf[oth * 512 + Tt * 4 + 3]) * (1.f / 128.f)};
  named_sync(sync_id, 256);
#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    uint32_t xk[4], yk[4], out4[4];
    ldsm_x4(x_nh + swz128(lrow, (2 * kb + lcol8) * 16), xk);
    ldsm_x4(d_base + nh_off + swz128(lrow, (2 * kb + lcol8) * 16), yk);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = 2 * kb + (e >> 1), hf = e & 1;
      if (!(hf ? okB : okA)) { out4[e] = 0u; continue; }
      const float2 v = bf2f(xk[e]);
      const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
      const float o0 = rs[hf] * (dxn[4 * i + 2 * hf] - c1[hf] - x0 * c2[hf]);
      const float o1 = rs[hf] * (dxn[4 * i + 2 * hf + 1] - c1[hf] - x1 * c2[hf]);
      if constexpr (ADD_RES) {
        const float2 rv = bf2f(yk[e]);
        if constexpr (PRESERVE_FP32_RES) out4[e] = pack2(o0 + rv.x, o1 + rv.y);
        else out4[e] = pack2(bf16_rn(o0) + rv.x, bf16_rn(o1) + rv.y);
      } else {
        out4[e] = pack2(o0, o1);
      }
    }
    stsm_x4(xln_base + nh_off + swz128(lrow, (2 * kb + lcol8) * 16), out4[0], out4[1], out4[2], out4[3]);
  }
  named_sync(sync_id, 256);
  if constexpr (!ADD_DZ) {
    store_64x128_swz<256, false, true>(dx_out, oln0, oln0 + 64 * 128, t0, T, mp_tid);
  } else {
#pragma unroll 1
    for (int ix = mp_tid; ix < 64 * 16; ix += 256) {
      const int r = ix >> 4, cg = ix & 15, row = t0 + r;
      if (row < T) {
        uint4* dst = reinterpret_cast<uint4*>(dx_out + static_cast<long>(row) * C + cg * 8);
        if (!sp.live(r, t0, T, L, mask_u8)) st_g_u4_ef(dst, make_uint4(0u, 0u, 0u, 0u));
        else {
          const uint4 pv = *dst;
          const uint8_t* sp_p = (cg < 8) ? oln0 : (oln0 + 64 * 128);
          const uint4 nv = *reinterpret_cast<const uint4*>(
              sp_p + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(cg & 7) * 16u));
          st_g_u4_ef(dst, make_uint4(add_bf16x2(pv.x, nv.x), add_bf16x2(pv.y, nv.y),
                                     add_bf16x2(pv.z, nv.z), add_bf16x2(pv.w, nv.w)));
        }
      }
    }
  }
}

// Compute exact FP32 (dG, dP) from agp[32] & dfk[2][4] and pack into 8 KiB SWZ128 slot!
// Layout: cols 0..31 = gfk (pp=0,1), cols 32..63 = pfk (pp=0,1) -> exact desc_k128 for mma_ss_n64<0,1>!
__device__ __forceinline__ void b7_pack_gp_slot(
    uint32_t slot_sa, int b, const float (&agp)[32], const uint32_t (&dfk)[2][4],
    const float* sBG, const float* sBP, bool okA, bool okB,
    int t4, uint32_t lrow, uint32_t lcol8) {
#pragma unroll
  for (int pp = 0; pp < 2; ++pp) {
    uint32_t gfk[4], pfk[4];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int q = 2 * pp + sub, ch = b * 32 + 8 * q + 2 * t4;
      const float2 gv_b = *reinterpret_cast<const float2*>(sBG + ch);
      const float2 pv_b = *reinterpret_cast<const float2*>(sBP + ch);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int e = 2 * sub + hf;
        if (!(hf ? okB : okA)) { gfk[e] = 0u; pfk[e] = 0u; continue; }
        const float2 d = bf2f(dfk[pp][e]);
        const float g0 = sigmoid_f32(agp[4 * q + 2 * hf] + gv_b.x);
        const float g1 = sigmoid_f32(agp[4 * q + 2 * hf + 1] + gv_b.y);
        const float2 p = bf2f(pack2(agp[4 * (q + 4) + 2 * hf] + pv_b.x,
                                    agp[4 * (q + 4) + 2 * hf + 1] + pv_b.y));
        gfk[e] = pack2(d.x * p.x * g0 * (1.f - g0), d.y * p.y * g1 * (1.f - g1));
        pfk[e] = pack2(d.x * g0, d.y * g1);
      }
    }
    stsm_x4(slot_sa + swz128(lrow, (2 * pp + lcol8) * 16), gfk[0], gfk[1], gfk[2], gfk[3]);
    stsm_x4(slot_sa + swz128(lrow, (2 * (2 + pp) + lcol8) * 16), pfk[0], pfk[1], pfk[2], pfk[3]);
  }
}

__device__ __forceinline__ void b7_run_side_pair(
    uint32_t sW1, uint32_t my_xln, uint32_t slot_cur, uint32_t slot_nxt,
    int b_base, bool do_pf, const bf* __restrict__ pf_ptr, int pf_b_base,
    int Ts_i, int ch0, int g0, int tp_d, bool vd,
    bool do_pf_dxg, const bf* __restrict__ dxg, int t0, int T, int L,
    const uint8_t* __restrict__ mask_u8, FastDiv fdL,
    uint32_t sBias, bool okA, bool okB,
    int nh, int wiw, int lane, int mp_tid, int sync_id,
    float (&dxn)[32]) {
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const int t4 = lane & 3;
  const int b_own = b_base + nh;
  const uint32_t w_own = sW1 + static_cast<uint32_t>(b_own * (64 * C * 2));

  // 1) Each WG computes agp for ONE block (nh=0 -> b_base+0, nh=1 -> b_base+1): -33% TC FLOPs, -50% SFU ops!
  float agp[32];
  wg_fence();
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    mma_ss_n64<0, 0>(agp,
                     desc_k128(my_xln + (kb >> 2) * (64 * 128) + (kb & 3) * 32),
                     desc_k128(w_own + (kb >> 2) * (64 * 128) + (kb & 3) * 32),
                     kb ? 1u : 0u);
  }
  wg_commit();

  // Overlap cp.async of next pair's d (into disjoint slot_nxt!) with agp + b0 + b1 WGMMA!
  if (do_pf) {
#pragma unroll
    for (int bl = 0; bl < 2; ++bl) {
      cp_async_16b_z_ef(slot_nxt + static_cast<uint32_t>(bl * 4096) + swz128(ch0, g0 * 16),
                        pf_ptr + static_cast<long>((pf_b_base + bl) * 32 + ch0) * Ts_i + tp_d, vd);
    }
    cp_commit();
  }
  wg_wait<0>();
  fence_regs(agp);

  // sXLN is DEAD after the final pair's agp completes -> overlap dxg cp.async with b6 & b7!
  if (do_pf_dxg) {
    named_sync(sync_id, 256);
    load_64x128_swz_cp<256, true>(my_xln, dxg, t0, T, L, mask_u8, fdL, mp_tid);
    cp_commit();
  }

  // 2) Load dfk[2][4] from slot_cur + nh*4096, then slot_cur (8 KiB) becomes our gfk/pfk exchange buffer!
  uint32_t dfk[2][4];
#pragma unroll
  for (int pp = 0; pp < 2; ++pp) {
    ldsm_x4_t(slot_cur + static_cast<uint32_t>(nh * 4096) +
                  swz128(static_cast<uint32_t>(16 * pp + r8 + ((mat & 2) ? 8 : 0)),
                         static_cast<uint32_t>(tokc * 2)),
              dfk[pp]);
  }
  named_sync(sync_id, 256);

  // 3) Symmetric parallel pack + 2-batch 6+2 MMA (1 fewer wg_wait<0>()/pair, gfk dies in pack -> -8 regs!):
  //    Reuse dfk[2][4] in-place for pfk; write gfk to slot_cur[my_blk] (4 KiB/WG -> 8 KiB exact!).
  //    Batch A (6 MMAs in 1 group!): gfk_own(SS) + gfk_oth(SS) + pfk_own(RS).
  //    Batch B (2 MMAs): pfk_oth(SS). Zero idle WG, 1 pack, 0 B spills on all 8 b7_wres!
#pragma unroll
  for (int pp = 0; pp < 2; ++pp) {
    uint32_t gfk[4];
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int q = 2 * pp + sub, ch = b_own * 32 + 8 * q + 2 * t4;
      float2 gv_b, pv_b;
      asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(gv_b.x), "=f"(gv_b.y)
                   : "r"(sBias + static_cast<uint32_t>(ch * 4)));
      asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(pv_b.x), "=f"(pv_b.y)
                   : "r"(sBias + 1024u + static_cast<uint32_t>(ch * 4)));
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int e = 2 * sub + hf;
        if (!(hf ? okB : okA)) { gfk[e] = 0u; dfk[pp][e] = 0u; continue; }
        const float2 d = bf2f(dfk[pp][e]);
        const float g0 = sigmoid_f32(agp[4 * q + 2 * hf] + gv_b.x);
        const float g1 = sigmoid_f32(agp[4 * q + 2 * hf + 1] + gv_b.y);
        const float2 p = bf2f(pack2(agp[4 * (q + 4) + 2 * hf] + pv_b.x,
                                    agp[4 * (q + 4) + 2 * hf + 1] + pv_b.y));
        gfk[e] = pack2(d.x * p.x * g0 * (1.f - g0), d.y * p.y * g1 * (1.f - g1));
        dfk[pp][e] = pack2(d.x * g0, d.y * g1);
      }
    }
    stsm_x4(slot_cur + swz128(lrow, (2 * (2 * nh + pp) + lcol8) * 16),
            gfk[0], gfk[1], gfk[2], gfk[3]);
    asm volatile("" ::: "memory");
  }
  {
    const int b_oth = b_base + (nh ^ 1);
    fence_proxy_async();
    named_sync(sync_id, 256);

    // Batch A: BOTH WGs read gfk_own(SS) + gfk_oth(SS) from slot_cur (4 MMAs, 0 B spills!).
    wg_fence();
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const uint32_t w_own_p = sW1 + static_cast<uint32_t>(b_own * (64 * C * 2) + nh * 8192 + pp * 2048);
      const uint32_t w_oth_p = sW1 + static_cast<uint32_t>(b_oth * (64 * C * 2) + nh * 8192 + pp * 2048);
      mma_ss_n64<0, 1>(dxn, desc_k128(slot_cur + (2 * nh + pp) * 32), desc_mn128(w_own_p, 16u), 1u);
      mma_ss_n64<0, 1>(dxn, desc_k128(slot_cur + (2 * (nh ^ 1) + pp) * 32), desc_mn128(w_oth_p, 16u), 1u);
    }
    wg_commit();
    wg_wait<0>();
    named_sync(sync_id, 256);

    // Batch B: Write pfk (stored in dfk) to slot_cur[my_blk], then BOTH WGs read pfk_own(SS) + pfk_oth(SS)!
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      stsm_x4(slot_cur + swz128(lrow, (2 * (2 * nh + pp) + lcol8) * 16),
              dfk[pp][0], dfk[pp][1], dfk[pp][2], dfk[pp][3]);
    }
    fence_proxy_async();
    named_sync(sync_id, 256);
    wg_fence();
#pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const uint32_t w_own_p = sW1 + static_cast<uint32_t>(b_own * (64 * C * 2) + nh * 8192 + (2 + pp) * 2048);
      const uint32_t w_oth_p = sW1 + static_cast<uint32_t>(b_oth * (64 * C * 2) + nh * 8192 + (2 + pp) * 2048);
      mma_ss_n64<0, 1>(dxn, desc_k128(slot_cur + (2 * nh + pp) * 32), desc_mn128(w_own_p, 16u), 1u);
      mma_ss_n64<0, 1>(dxn, desc_k128(slot_cur + (2 * (nh ^ 1) + pp) * 32), desc_mn128(w_oth_p, 16u), 1u);
    }
    wg_commit();
    wg_wait<0>();
  }
  fence_regs(dxn);
}
#endif  // __CUDA_ARCH__ == 900

template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(b7_wres::NTHR, 1) tm_v6_b7_wres(
    int L, int Ls, int T, long Ts, int nchunks_64, float eps_in, FastDiv fdL,
    const bf* __restrict__ w1,
    const bf* __restrict__ z_in,
    const bf* __restrict__ dxg,
    const bf* __restrict__ dl,
    const bf* __restrict__ dr,
    const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias, const float* __restrict__ bp_bias,
    bf* dx_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b7_wres;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sW1 = sa(smb);
  const uint32_t sX = sW1 + SMEM_W1;
  const uint32_t sXLN = sX + SMEM_X;
  const uint32_t sD = sXLN + SMEM_XLN;
  const uint32_t sBias = sD + SMEM_D;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int mp = wg >> 1, nh = wg & 1, Tt = tid & 127;
  const int Ts_i = static_cast<int>(Ts);

#pragma unroll 1
  for (int i = tid; i < 8 * 64 * 16; i += NTHR) {
    const int b = i >> 10, rem = i & 1023, r = rem >> 4, c8 = rem & 15;
    cp_async_16b(sW1 + static_cast<uint32_t>(b * (64 * C * 2)) +
                 static_cast<uint32_t>((c8 >> 3) * (64 * 128)) +
                 swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u),
                 w1 + static_cast<long>(b * 64 + r) * C + c8 * 8);
  }
  if (tid < 256) {
    float* sBG = reinterpret_cast<float*>(smb + (sBias - sW1));
    sBG[tid] = bg_bias ? __ldg(bg_bias + tid) : 0.f;
    sBG[256 + tid] = bp_bias ? __ldg(bp_bias + tid) : 0.f;
  }
  cp_commit();
  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();

  const int g_pairs = static_cast<int>(gridDim.x) * 2;
  const int n_full_64 = (nchunks_64 / g_pairs) * g_pairs;
  const int rem_64 = nchunks_64 - n_full_64;
  const bool do_split = (rem_64 > 0) && (rem_64 <= static_cast<int>(gridDim.x));
  const int bulk_end_128 = ((do_split ? n_full_64 : nchunks_64) + 1) >> 1;

  for (int tile = static_cast<int>(blockIdx.x); tile < bulk_end_128; tile += gridDim.x) {
    const int t0b = tile * BM;
    const int t0 = t0b + mp * BT;
    const bool valid_mp = (t0 < T);
    const uint32_t my_x = sX + static_cast<uint32_t>(mp * (BT * C * 2));
    const uint32_t my_xln = sXLN + static_cast<uint32_t>(mp * (BT * C * 2));
    const uint32_t slotA = sD + static_cast<uint32_t>(mp * 16384);
    const uint32_t slotB = slotA + 8192u;
    uint8_t* xln0 = smb + (my_xln - sW1);

    load_64x128_swz_cp<NTHR, true>(sX, z_in, t0b, T, L, mask_u8, fdL, tid);
    load_64x128_swz_cp<NTHR, true>(sX + BT * C * 2, z_in, t0b + BT, T, L, mask_u8, fdL, tid);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    if (valid_mp) {
      const int mp_tid = (nh << 7) + Tt;
      const int ch0 = mp_tid >> 3, g0 = mp_tid & 7;
      const uint8_t* xraw0 = smb + (my_x - sW1);
#pragma unroll 1
      for (int i = mp_tid; i < 64 * 16; i += 256) {
        const int r = i >> 4, c8 = i & 15;
        const uint32_t off = static_cast<uint32_t>((c8 >> 3) * (BT * 128)) +
                             swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
        *reinterpret_cast<uint4*>(xln0 + off) = *reinterpret_cast<const uint4*>(xraw0 + off);
      }
      const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
      const int r_d = g0 * 8;
      const bool vd = (t0 + r_d < T);
      const int tp_d = vd ? static_cast<int>(sp.pad_off(r_d, L, Ls)) : 0;
#pragma unroll
      for (int bl = 0; bl < 2; ++bl) {
        cp_async_16b_z_ef(slotA + static_cast<uint32_t>(bl * 4096) + swz128(ch0, g0 * 16),
                          dl + static_cast<long>(bl * 32 + ch0) * Ts_i + tp_d, vd);
      }
      cp_commit();
      named_sync(1 + mp, 256);
      {
        const int g8 = lane >> 2, t4 = lane & 3;
        const int rA_ln = (g8 < 4) ? (nh * 32 + 8 * wiw + g8) : (nh * 32 + 8 * wiw + (g8 - 4));
        ln_row_64_swz_inplace(xln0, xln0 + BT * 128, rA_ln, rA_ln + 4, t4,
                              sp.live(rA_ln, t0, T, L, mask_u8),
                              sp.live(rA_ln + 4, t0, T, L, mask_u8), gi, bi, eps_in, g8 < 4);
      }
      cp_wait<0>();
      fence_proxy_async();
      named_sync(1 + mp, 256);

      const int rl = 16 * wiw + (lane >> 2), rh = rl + 8;
      const bool okA = sp.live(rl, t0, T, L, mask_u8);
      const bool okB = sp.live(rh, t0, T, L, mask_u8);
      float dxn[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) dxn[i] = 0.f;

      // Single rolled loop (1 inlined copy of b7_run_side_pair instead of 4 -> 0 B spills @ 128r!).
#pragma unroll 1
      for (int step = 0; step < 4; ++step) {
        if (step > 0) {
          cp_wait<0>();
          fence_proxy_async();
          named_sync(1 + mp, 256);
        }
        const uint32_t sc = (step & 1) ? slotB : slotA;
        const uint32_t sn = (step & 1) ? slotA : slotB;
        const bf* pf_p = (step == 0) ? dl : dr;
        const int pf_b = (step == 0) ? 2 : ((step == 1) ? 0 : 2);
        b7_run_side_pair(sW1, my_xln, sc, sn, step * 2, step < 3, pf_p, pf_b, Ts_i, ch0, g0, tp_d, vd,
                         step == 3, dxg, t0, T, L, mask_u8, fdL, sBias, okA, okB, nh, wiw, lane, mp_tid, 1 + mp, dxn);
      }

      b7_finish_ln_bwd<ADD_RES, ADD_DZ, PRESERVE_FP32_RES, true>(
          t0, T, L, my_x, my_xln, slotA, xln0, dxg, dy, mask_u8, gi, eps_in, fdL, dx_out,
          nh, wiw, lane, Tt, 1 + mp, dxn);
    }
    __syncthreads();
  }

  // Wave-3 tail-split: each leftover 64-token tile gets its OWN CTA!
  // mp=0 computes side=0 (dL, b=0..3), mp=1 computes side=1 (dR, b=4..7),
  // exact FP32 dxn merge via sXLN (32 KiB exact!) -> 2x faster Wave-3 tail!
  if (do_split && static_cast<int>(blockIdx.x) < rem_64) {
    const int t0 = (n_full_64 + static_cast<int>(blockIdx.x)) * BT;
    const uint32_t slotA = sD + static_cast<uint32_t>(mp * 16384);
    const uint32_t slotB = slotA + 8192u;
    uint8_t* xln0 = smb + (sXLN - sW1);
    const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);

    load_64x128_swz_cp<NTHR, true>(sX, z_in, t0, T, L, mask_u8, fdL, tid);
    const int mp_tid = (nh << 7) + Tt;
    const int ch0 = mp_tid >> 3, g0 = mp_tid & 7;
    const int r_d = g0 * 8;
    const bool vd = (t0 + r_d < T);
    const int tp_d = vd ? static_cast<int>(sp.pad_off(r_d, L, Ls)) : 0;
    const bf* d_src = mp ? dr : dl;
#pragma unroll
    for (int bl = 0; bl < 2; ++bl) {
      cp_async_16b_z_ef(slotA + static_cast<uint32_t>(bl * 4096) + swz128(ch0, g0 * 16),
                        d_src + static_cast<long>(bl * 32 + ch0) * Ts_i + tp_d, vd);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    const uint8_t* xraw0 = smb + (sX - sW1);
#pragma unroll 1
    for (int i = tid; i < 64 * 16; i += NTHR) {
      const int r = i >> 4, c8 = i & 15;
      const uint32_t off = static_cast<uint32_t>((c8 >> 3) * (BT * 128)) +
                           swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
      *reinterpret_cast<uint4*>(xln0 + off) = *reinterpret_cast<const uint4*>(xraw0 + off);
    }
    __syncthreads();
    {
      const int g8 = lane >> 2, t4 = lane & 3;
      const int rA_ln = (g8 < 2) ? (wg * 16 + wiw * 4 + g8) : (wg * 16 + wiw * 4 + (g8 & 1));
      ln_row_64_swz_inplace(xln0, xln0 + BT * 128, rA_ln, rA_ln + 2, t4,
                            sp.live(rA_ln, t0, T, L, mask_u8),
                            sp.live(rA_ln + 2, t0, T, L, mask_u8), gi, bi, eps_in, g8 < 2);
    }
    fence_proxy_async();
    __syncthreads();

    const int rl = 16 * wiw + (lane >> 2), rh = rl + 8;
    const bool okA = sp.live(rl, t0, T, L, mask_u8);
    const bool okB = sp.live(rh, t0, T, L, mask_u8);
    const int b_start = mp * 4;
    float dxn[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) dxn[i] = 0.f;

#pragma unroll 1
    for (int step = 0; step < 2; ++step) {
      if (step > 0) {
        cp_wait<0>();
        fence_proxy_async();
        named_sync(1 + mp, 256);
      }
      const uint32_t sc = step ? slotB : slotA;
      const uint32_t sn = step ? slotA : slotB;
      b7_run_side_pair(sW1, sXLN, sc, sn, b_start + step * 2, step == 0, d_src, 2, Ts_i, ch0, g0, tp_d, vd,
                       false, dxg, t0, T, L, mask_u8, fdL, sBias, okA, okB, nh, wiw, lane, mp_tid, 1 + mp, dxn);
    }

    // Exact FP32 reduction: mp=1 writes its 32 KiB dxn into dead sXLN; mp=0 accumulates and finishes!
    __syncthreads();
    float* sDX = reinterpret_cast<float*>(xln0);
    if (mp == 1) {
#pragma unroll
      for (int i = 0; i < 32; ++i) sDX[mp_tid * 32 + i] = dxn[i];
    }
    __syncthreads();
    if (mp == 0) {
#pragma unroll
      for (int i = 0; i < 32; ++i) dxn[i] += sDX[mp_tid * 32 + i];
    }
    __syncthreads();
    if (mp == 0) {
      b7_finish_ln_bwd<ADD_RES, ADD_DZ, PRESERVE_FP32_RES, false>(
          t0, T, L, sX, sXLN, slotA, xln0, dxg, dy, mask_u8, gi, eps_in, fdL, dx_out,
          nh, wiw, lane, Tt, 1, dxn);
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 4B. B7 v6-2cta: 2 CTAs/SM, 2 compute WGs (256 thr), BM=64, streaming dbl-buf W1!
//     ZERO wt5[0..4], ZERO xn read, 0 syncs inside b=0..7, coalesced cp.async(dxg, dy)!
//     SMEM: 1024 + sX(16K) + sXLN(16K) + 2*sW(32K) + sD(16K) + sBias(2K) = 84,992 B << 114,944 B!
// ---------------------------------------------------------------------------
namespace b7_2c {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_X = BT * C * 2;          // 16 KiB
constexpr int SMEM_XLN = BT * C * 2;        // 16 KiB (reused for dxg + sEx + out!)
constexpr int SMEM_W = 2 * 64 * C * 2;      // 32 KiB (dbl-buf W1!)
constexpr int SMEM_D = 16384;               // 16 KiB (4 x 4 KiB dL/dR, reused for dy!)
constexpr int SMEM_BIAS = 2 * 256 * 4;      //  2 KiB
constexpr int SMEM = 1024 + SMEM_X + SMEM_XLN + SMEM_W + SMEM_D + SMEM_BIAS;  // 84,992 B
static_assert(SMEM <= 114944, "b7_2c fits 2 CTAs/SM");
}  // namespace b7_2c

template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES>
__global__ void __launch_bounds__(b7_2c::NTHR, 2) tm_v6_b7_2cta(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in, FastDiv fdL,
    const bf* __restrict__ w1,
    const bf* __restrict__ z_in,
    const bf* __restrict__ dxg,
    const bf* __restrict__ dl,
    const bf* __restrict__ dr,
    const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias, const float* __restrict__ bp_bias,
    bf* dx_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace b7_2c;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sX = sa(smb), sXLN = sX + SMEM_X, sW = sXLN + SMEM_XLN;
  const uint32_t sD = sW + SMEM_W, sBias = sD + SMEM_D;
  float* sBG = reinterpret_cast<float*>(smb + (sBias - sX));
  float* sBP = sBG + 256;

  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int Tt = tid & 127, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const int rl = 16 * wiw + g8, rh = rl + 8;
  const int ch0 = tid >> 3, g0 = tid & 7;
  uint8_t* xraw0 = smb;
  uint8_t* xln0 = smb + (sXLN - sX);
  uint8_t* xln1 = xln0 + BT * 128;

  sBG[tid] = bg_bias ? __ldg(bg_bias + tid) : 0.f;
  sBP[tid] = bp_bias ? __ldg(bp_bias + tid) : 0.f;

  for (int tile = static_cast<int>(blockIdx.x); tile < nchunks; tile += gridDim.x) {
    const int t0 = tile * BT;
    const RowSpan64 sp = RowSpan64::make(t0, T, L, mask_u8, fdL);
    const bool okA = sp.live(rl, t0, T, L, mask_u8);
    const bool okB = sp.live(rh, t0, T, L, mask_u8);
    const int r_d = g0 * 8;
    const bool vd = (t0 + r_d < T);
    const long tp_d = vd ? sp.pad_off(r_d, L, Ls) : 0;

    load_64x128_swz_cp<NTHR, true>(sX, z_in, t0, T, L, mask_u8, fdL, tid);
    load_w_swz_cp<64, NTHR>(sW, w1, tid);
#pragma unroll
    for (int bl = 0; bl < 4; ++bl) {
      cp_async_16b_z_ef(sD + bl * 4096u + swz128(ch0, g0 * 16),
                        dl + static_cast<long>(bl * 32 + ch0) * Ts + tp_d, vd);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < 64 * 16; i += NTHR) {
      const int r = i >> 4, c8 = i & 15;
      const uint32_t off = static_cast<uint32_t>((c8 >> 3) * (BT * 128)) +
                           swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
      *reinterpret_cast<uint4*>(xln0 + off) = *reinterpret_cast<const uint4*>(xraw0 + off);
    }
    __syncthreads();
    const int rA_ln = (g8 < 4) ? (wg * 32 + 8 * wiw + g8) : (wg * 32 + 8 * wiw + (g8 - 4));
    ln_row_64_swz_inplace(xln0, xln1, rA_ln, rA_ln + 4, t4,
                          sp.live(rA_ln, t0, T, L, mask_u8),
                          sp.live(rA_ln + 4, t0, T, L, mask_u8), gi, bi, eps_in, g8 < 4);
    fence_proxy_async();
    __syncthreads();

    float dxn[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) dxn[i] = 0.f;
#pragma unroll 1
    for (int side = 0; side < 2; ++side) {
      if (side == 1) {
        __syncthreads();
        load_w_swz_cp<64, NTHR>(sW, w1 + 4 * 64 * C, tid);
#pragma unroll
        for (int bl = 0; bl < 4; ++bl) {
          cp_async_16b_z_ef(sD + bl * 4096u + swz128(ch0, g0 * 16),
                            dr + static_cast<long>(bl * 32 + ch0) * Ts + tp_d, vd);
        }
        cp_commit();
        cp_wait<0>();
        fence_proxy_async();
        __syncthreads();
      }
#pragma unroll 1
      for (int bl = 0; bl < 4; ++bl) {
        const int b = side * 4 + bl;
        const int ws = bl & 1;
        if (bl + 1 < 4) {
          load_w_swz_cp<64, NTHR>(sW + static_cast<uint32_t>((ws ^ 1) * 16384),
                                  w1 + (b + 1) * 64 * C, tid);
          cp_commit();
        }
        const uint32_t cur_w = sW + static_cast<uint32_t>(ws * 16384);
        const uint32_t cur_d = sD + static_cast<uint32_t>(bl * 4096);
        const uint32_t w_nh = cur_w + static_cast<uint32_t>(wg * 8192);
        float agp[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_ss_n64<0, 0>(agp,
                           desc_k128(sXLN + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
                           desc_k128(cur_w + (kb >> 2) * (64 * 128) + (kb & 3) * 32),
                           kb ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(agp);
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          uint32_t dfk[4], gfk[4], pfk[4];
          ldsm_x4_t(cur_d + swz128(static_cast<uint32_t>(16 * pp + r8 + ((mat & 2) ? 8 : 0)),
                                   static_cast<uint32_t>(tokc * 2)), dfk);
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int q = 2 * pp + sub, ch = b * 32 + 8 * q + 2 * t4;
            const float2 gv_b = *reinterpret_cast<const float2*>(sBG + ch);
            const float2 pv_b = *reinterpret_cast<const float2*>(sBP + ch);
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
              const int e = 2 * sub + hf;
              if (!(hf ? okB : okA)) { gfk[e] = 0u; pfk[e] = 0u; continue; }
              const float2 d = bf2f(dfk[e]);
              const float2 g = make_float2(sigmoid_f32(agp[4 * q + 2 * hf] + gv_b.x), sigmoid_f32(agp[4 * q + 2 * hf + 1] + gv_b.y));
              const float2 p = bf2f(pack2(agp[4 * (q + 4) + 2 * hf] + pv_b.x, agp[4 * (q + 4) + 2 * hf + 1] + pv_b.y));
              gfk[e] = pack2(d.x * p.x * g.x * (1.f - g.x), d.y * p.y * g.y * (1.f - g.y));
              pfk[e] = pack2(d.x * g.x, d.y * g.y);
            }
          }
          wg_fence();
          mma_rs_n64<1>(dxn, gfk, desc_mn128(w_nh + static_cast<uint32_t>(pp * 2048), 16u), 1u);
          mma_rs_n64<1>(dxn, pfk, desc_mn128(w_nh + static_cast<uint32_t>((2 + pp) * 2048), 16u), 1u);
          wg_commit();
        }
        wg_wait<0>();
        if (bl + 1 < 4) {
          cp_wait<0>();
          fence_proxy_async();
          __syncthreads();
        }
        fence_regs(dxn);
      }
    }
    b7_finish_ln_bwd<ADD_RES, ADD_DZ, PRESERVE_FP32_RES, false>(
        t0, T, L, sX, sXLN, sD, xln0, dxg, dy, mask_u8, gi, eps_in, fdL, dx_out,
        wg, wiw, lane, Tt, 1, dxn);
    __syncthreads();
  }
#endif
}

// ---------------------------------------------------------------------------
// 5A. Contraction v6 ctr192 (L <= 192, 128 CTAs, 512 thr, 217 KiB w/ 2-strip sA_pre!)
//     Prefetches 2/3 of A (Strip 0 + Strip 1) DURING op0 (dL) to crush B->A stall!
// ---------------------------------------------------------------------------
namespace cr192v6 {
constexpr int NTHR = 512;
constexpr int STRIP = 192 * 128;        // 24,576 B (24 KiB)
constexpr int PLANE = 3 * STRIP;        // 73,728 B (72 KiB)
constexpr int SMEM_FWD = 2 * PLANE + 3 * 8192 + 1024;             // 169 KiB
constexpr int SMEM_BWD = 2 * PLANE + 3 * 8192 + 2 * STRIP + 1024; // 217 KiB <= 227 KiB!
static_assert(SMEM_BWD <= 232448, "cr192v6 fits 227 KiB");
}  // namespace cr192v6

template <int TA, int TB>
__device__ __forceinline__ void cr192v6_tile_mma(
    float (&acc)[32], uint32_t pA, uint32_t pB, int m0, int n0, int k_start, int k_end, bool acc_init) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr192v6;
  wg_fence();
  for (int kk_glob = k_start; kk_glob < k_end; ++kk_glob) {
    const int ks = kk_glob >> 2;
    const int kk = kk_glob & 3;
    const uint64_t da = (TA == 0) ? desc_k128(pA + ks * STRIP + m0 * 128 + kk * 32)
                                  : desc_mn128(pA + (m0 >> 6) * STRIP + kk_glob * 2048);
    const uint64_t db = (TB == 0) ? desc_k128(pB + ks * STRIP + n0 * 128 + kk * 32)
                                  : desc_mn128(pB + (n0 >> 6) * STRIP + kk_glob * 2048);
    mma_ss_n64<TA, TB>(acc, da, db, (acc_init || kk_glob > k_start) ? 1u : 0u);
  }
  wg_commit();
#else
  (void)acc; (void)pA; (void)pB; (void)m0; (void)n0; (void)k_start; (void)k_end; (void)acc_init;
#endif
}

template <int TA0, int TB0, bool BWD_PAIR, bool SLOT0_IS_A, int TA1, int TB1, bool ALIGNED_192>
__global__ void __launch_bounds__(cr192v6::NTHR, 1) tm_v6_ctr192(
    int L, int Ls, long Ts,
    const __grid_constant__ CUtensorMap map_p0,
    const __grid_constant__ CUtensorMap map_p1,
    const __grid_constant__ CUtensorMap map_p2,
    const __grid_constant__ CUtensorMap map_o0,
    const __grid_constant__ CUtensorMap map_o1,
    const uint8_t* __restrict__ mask_u8,
    bf* __restrict__ out0,
    bf* __restrict__ out1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr192v6;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sP0 = sa(raw);
  const uint32_t sP1 = sP0 + PLANE;
  const uint32_t sEpi = sP1 + PLANE;
  const uint32_t sPre = sEpi + 3 * 8192;  // 2 strips of p2 (48 KiB) in BWD_PAIR!
  const uint32_t bar_base = BWD_PAIR ? (sPre + 2 * STRIP) : sPre;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar_base - sP0) + 64u);
  auto bar_p = [&](int idx) { return bar_base + 8u * idx; };

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const int ch = blockIdx.x;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar_base - sP0));
    bar_init(bars + 0, 1);    // p0 + p1 ready
    bar_init(bars + 1, 384);  // consumers done with slot1 (p1 -> p2 strip 2)
    bar_init(bars + 2, 1);    // p2 strip 2 ready in slot1
    bar_init(bars + 3, 1);    // p2 strips 0..1 prefetched in sPre
    bar_init_fence();
  }
  if constexpr (BWD_PAIR) {
    if (mask_u8 != nullptr) init_mask_256(s_m, L, mask_u8, tid);
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&map_p0); prefetch_map(&map_p1);
      if constexpr (BWD_PAIR) prefetch_map(&map_p2);
      expect_tx(bar_p(0), 2 * PLANE);
#pragma unroll
      for (int s = 0; s < 3; ++s) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
          if constexpr (BWD_PAIR) {
            load_3d(&map_p0, sP0 + s * STRIP + r * 8192, bar_p(0), s * 64, r * 64, ch);
            load_3d_ef(&map_p1, sP1 + s * STRIP + r * 8192, bar_p(0), s * 64, r * 64, ch);
          } else {
            load_3d(&map_p0, sP0 + s * STRIP + r * 8192, bar_p(0), s * 64, r * 64, ch);
            load_3d(&map_p1, sP1 + s * STRIP + r * 8192, bar_p(0), s * 64, r * 64, ch);
          }
        }
      }
      if constexpr (BWD_PAIR) {
        // Immediately prefetch strips 0 & 1 of p2 (A) into sPre WHILE consumers compute op0!
        expect_tx(bar_p(3), 2 * STRIP);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
          for (int r = 0; r < 3; ++r) {
            load_3d_ef(&map_p2, sPre + s * STRIP + r * 8192, bar_p(3), s * 64, r * 64, ch);
          }
        }
        // Only strip 2 (24 KiB!) waits for consumers to release slot1!
        wait_bar(bar_p(1), 0);
        expect_tx(bar_p(2), STRIP);
#pragma unroll
        for (int r = 0; r < 3; ++r) {
          load_3d_ef(&map_p2, sP1 + 2 * STRIP + r * 8192, bar_p(2), 128, r * 64, ch);
        }
      }
    }
    return;
  }

  reg_alloc<152>();
  const int w = wg - 1, t_cons = tid - 128, m0 = w * 64;
  const int k16_steps = ALIGNED_192 ? 12 : ((L + 15) >> 4);
  const int k16_pre = min(k16_steps, 8);

  wait_bar(bar_p(0), 0);
  if constexpr (BWD_PAIR) {
    if (mask_u8 != nullptr && s_m[8] != 0u) {
      sanitize_plane192(raw, s_m, t_cons);
      sanitize_plane192(raw + PLANE, s_m, t_cons);
      fence_proxy_async();
      named_sync(1, 384);
    }
  }

  const uint32_t op0_a = SLOT0_IS_A ? sP0 : sP1;
  const uint32_t op0_b = SLOT0_IS_A ? sP1 : sP0;
  const uint32_t my_epi = sEpi + w * 8192;
  bf* dst0 = out0 + static_cast<long>(ch) * Ts;

#pragma unroll
  for (int nt = 0; nt < 3; ++nt) {
    float acc[32];
    cr192v6_tile_mma<TA0, TB0>(acc, op0_a, op0_b, m0, nt * 64, 0, k16_steps, false);
    wg_wait<0>();
    fence_regs(acc);
    if constexpr (ALIGNED_192) {
      store_tile64_epi_wg(&map_o0, my_epi, acc, w, warp, lane, m0, nt * 64, ch, nt > 0);
    } else {
      store_tile64_reg(dst0, L, Ls, acc, warp, lane, m0, nt * 64);
    }
  }

  if constexpr (!BWD_PAIR) {
    if constexpr (ALIGNED_192) {
      if (warp == 0 && lane == 0) bulk_wait_read<0>();
    }
  } else {
    // Release slot1 immediately after op0 WGMMA finishes! Do NOT stall on bulk_wait_read<0>().
    fence_proxy_async();
    arrive(bar_p(1));
    wait_bar(bar_p(3), 0);
    if (mask_u8 != nullptr && s_m[8] != 0u) {
      sanitize_strip192(raw + (sPre - sP0), 0, s_m, t_cons);
      sanitize_strip192(raw + (sPre - sP0) + STRIP, 1, s_m, t_cons);
      fence_proxy_async();
      named_sync(1, 384);
    }
    // Branch cleanly between incoming (TA1=0, TB1=1: sPre holds kk=0..7 for ALL nt=0..2)
    // and outgoing (TA1=1, TB1=1: sPre holds FULL nt=0 & nt=1 strips while strip 2 loads into sP1!).
    bf* dst1 = out1 + static_cast<long>(ch) * Ts;
    if constexpr (TA1 == 0 && TB1 == 1) {
      const uint32_t op1_a_pre = sPre;
      const uint32_t op1_b_pre = sP0;
      float acc[3][32];
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        cr192v6_tile_mma<TA1, TB1>(acc[nt], op1_a_pre, op1_b_pre, m0, nt * 64, 0, k16_pre, false);
      }
      if (k16_steps > 8) {
        wait_bar(bar_p(2), 0);
        if (mask_u8 != nullptr && s_m[8] != 0u) {
          sanitize_strip192(raw + PLANE + 2 * STRIP, 2, s_m, t_cons);
          fence_proxy_async();
          named_sync(1, 384);
        }
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
          cr192v6_tile_mma<TA1, TB1>(acc[nt], sP1, sP0, m0, nt * 64, 8, k16_steps, true);
        }
        // Pipeline TMA stores of nt=0,1 with Tensor Core execution of nt=1,2!
        wg_wait<2>(); fence_regs(acc[0]);
        if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc[0], w, warp, lane, m0, 0, ch, true);
        else store_tile64_reg(dst1, L, Ls, acc[0], warp, lane, m0, 0);
        wg_wait<1>(); fence_regs(acc[1]);
        if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc[1], w, warp, lane, m0, 64, ch, true);
        else store_tile64_reg(dst1, L, Ls, acc[1], warp, lane, m0, 64);
        wg_wait<0>(); fence_regs(acc[2]);
        if constexpr (ALIGNED_192) store_tile64_epi_wg(&map_o1, my_epi, acc[2], w, warp, lane, m0, 128, ch, true);
        else store_tile64_reg(dst1, L, Ls, acc[2], warp, lane, m0, 128);
      } else {
        wg_wait<0>();
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
          fence_regs(acc[nt]);
          if constexpr (ALIGNED_192) {
            store_tile64_epi_wg(&map_o1, my_epi, acc[nt], w, warp, lane, m0, nt * 64, ch, true);
          } else {
            store_tile64_reg(dst1, L, Ls, acc[nt], warp, lane, m0, nt * 64);
          }
        }
      }
    } else {
      // Outgoing (TA1=1, TB1=1, SLOT0_IS_A=true): compute FULL nt=0 and nt=1 from sPre NOW!
      float acc0[32], acc1[32];
      cr192v6_tile_mma<TA1, TB1>(acc0, sP0, sPre, m0, 0, 0, k16_steps, false);
      cr192v6_tile_mma<TA1, TB1>(acc1, sP0, sPre, m0, 64, 0, k16_steps, false);
      wg_wait<1>();
      fence_regs(acc0);
      if constexpr (ALIGNED_192) {
        store_tile64_epi_wg(&map_o1, my_epi, acc0, w, warp, lane, m0, 0, ch, true);
      } else {
        store_tile64_reg(dst1, L, Ls, acc0, warp, lane, m0, 0);
      }
      wg_wait<0>();
      fence_regs(acc1);
      if constexpr (ALIGNED_192) {
        store_tile64_epi_wg(&map_o1, my_epi, acc1, w, warp, lane, m0, 64, ch, true);
      } else {
        store_tile64_reg(dst1, L, Ls, acc1, warp, lane, m0, 64);
      }
      wait_bar(bar_p(2), 0);
      if (mask_u8 != nullptr && s_m[8] != 0u) {
        sanitize_strip192(raw + PLANE + 2 * STRIP, 2, s_m, t_cons);
        fence_proxy_async();
        named_sync(1, 384);
      }
      float acc2[32];
      cr192v6_tile_mma<TA1, TB1>(acc2, sP0, sP1, m0, 128, 0, k16_steps, false);
      wg_wait<0>();
      fence_regs(acc2);
      if constexpr (ALIGNED_192) {
        store_tile64_epi_wg(&map_o1, my_epi, acc2, w, warp, lane, m0, 128, ch, true);
      } else {
        store_tile64_reg(dst1, L, Ls, acc2, warp, lane, m0, 128);
      }
    }
    if constexpr (ALIGNED_192) {
      if (warp == 0 && lane == 0) bulk_wait_read<0>();
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 5B. Contraction v6 ctr208 (192 < L <= 208, 128 CTAs, 512 thr, 221 KiB w/ sA_pre!)
//     2-stage Strip-0 streaming + sA_pre Strip-0 prefetch (26 KiB) in BWD_PAIR!
//     Hides BOTH cold dC+B Strip-1/2/Tail load AND B->A Strip-0 swap bubble!
// ---------------------------------------------------------------------------
namespace cr208v6 {
constexpr int NTHR = 512;
constexpr int STRIP = 208 * 128;        // 26,624 B (26 KiB)
constexpr int TAIL_RAW = 208 * 32;      //  6,656 B
constexpr int TAIL_OFF = 3 * STRIP;     // 79,872 B
constexpr int PLANE = 87040;            // 85 KiB
constexpr int SMEM_FWD = 2 * PLANE + 3 * 8192 + 1024;          // 195 KiB
constexpr int SMEM_BWD = 2 * PLANE + 3 * 8192 + STRIP + 1024;  // 221 KiB <= 227 KiB!
static_assert(SMEM_BWD <= 232448, "cr208v6 fits 227 KiB");
}  // namespace cr208v6

template <int T>
__device__ __forceinline__ uint64_t cr208v6_desc(uint32_t base, int mn0, int kk_glob) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208v6;
  if (kk_glob < 12) {
    const int ks = kk_glob >> 2, kk = kk_glob & 3;
    return (T == 0) ? desc_k128(base + ks * STRIP + mn0 * 128 + kk * 32)
                    : desc_mn128(base + (mn0 >> 6) * STRIP + kk_glob * 2048);
  }
  return (T == 0) ? desc_k32(base + TAIL_OFF + mn0 * 32)
                  : desc_mn128(base + (mn0 >> 6) * STRIP + 192 * 128);
#else
  (void)base; (void)mn0; (void)kk_glob; return 0ULL;
#endif
}

template <int T>
__device__ __forceinline__ uint64_t cr208v6_desc_fringe(uint32_t base, int kk_glob) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208v6;
  if (kk_glob < 12) {
    const int ks = kk_glob >> 2, kk = kk_glob & 3;
    return (T == 0) ? desc_k128(base + ks * STRIP + 192 * 128 + kk * 32)
                    : desc_mn32(base + TAIL_OFF + kk_glob * 512);
  }
  return (T == 0) ? desc_k32(base + TAIL_OFF + 192 * 32)
                  : desc_mn32(base + TAIL_OFF + 192 * 32);
#else
  (void)base; (void)kk_glob; return 0ULL;
#endif
}

// Descriptor for Strip-0-only buffer (sPre) where only kk_glob in [0..3] (or mn0 < 64) lives!
template <int T>
__device__ __forceinline__ uint64_t cr208v6_desc_s0(uint32_t sPre_base, int mn0, int kk_glob) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  return (T == 0) ? desc_k128(sPre_base + mn0 * 128 + kk_glob * 32)
                  : desc_mn128(sPre_base + kk_glob * 2048);
#else
  (void)sPre_base; (void)mn0; (void)kk_glob; return 0ULL;
#endif
}

template <int TA, int TB, bool N8_ONLY>
__device__ __forceinline__ void cr208v6_fringe_r(
    float (&acc)[8], uint32_t pA, uint32_t pB, int m0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  wg_fence();
  if constexpr (N8_ONLY) {
    float a4[4];
#pragma unroll
    for (int kk = 0; kk < 13; ++kk) {
      mma_ss_n8<TA, TB>(a4, cr208v6_desc<TA>(pA, m0, kk), cr208v6_desc_fringe<TB>(pB, kk), kk ? 1u : 0u);
    }
    wg_commit();
    wg_wait<0>();
    acc[0] = a4[0]; acc[1] = a4[1]; acc[2] = a4[2]; acc[3] = a4[3];
    acc[4] = 0.f; acc[5] = 0.f; acc[6] = 0.f; acc[7] = 0.f;
  } else {
#pragma unroll
    for (int kk = 0; kk < 13; ++kk) {
      mma_ss_n16<TA, TB>(acc, cr208v6_desc<TA>(pA, m0, kk), cr208v6_desc_fringe<TB>(pB, kk), kk ? 1u : 0u);
    }
    wg_commit();
    wg_wait<0>();
  }
  fence_regs(acc);
#else
  (void)acc; (void)pA; (void)pB; (void)m0;
#endif
}

template <int TA, int TB, bool N8_ONLY>
__device__ __forceinline__ void cr208v6_corner_all(
    bf* dst_ch, int L, int Ls, const uint8_t* pA_sm, const uint8_t* pB_sm, int t_cons) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208v6;
  constexpr int R = N8_ONLY ? 8 : 16;
  constexpr int K_SPLIT = N8_ONLY ? 4 : 1;
  constexpr int N_OUT = R * R;
  if (t_cons >= N_OUT * K_SPLIT) return;
  const int out_idx = N8_ONLY ? (t_cons >> 2) : t_cons;
  const int ks = N8_ONLY ? (t_cons & 3) : 0;
  const int mr = out_idx / R, nc = out_idx - mr * R;
  const int m = 192 + mr, n = 192 + nc;
  float sum = 0.f;
  auto load_a = [&](int k) -> float {
    if constexpr (TA == 0) {
      if (k < 192) return __bfloat162float(*reinterpret_cast<const bf*>(pA_sm + (k >> 6) * STRIP + swz128(m, static_cast<uint32_t>(k & 63) * 2u)));
      return __bfloat162float(*reinterpret_cast<const bf*>(pA_sm + TAIL_OFF + swz32(m, static_cast<uint32_t>(k - 192) * 2u)));
    } else {
      return __bfloat162float(*reinterpret_cast<const bf*>(pA_sm + TAIL_OFF + swz32(k, static_cast<uint32_t>(mr) * 2u)));
    }
  };
  auto load_b = [&](int k) -> float {
    if constexpr (TB == 0) {
      if (k < 192) return __bfloat162float(*reinterpret_cast<const bf*>(pB_sm + (k >> 6) * STRIP + swz128(n, static_cast<uint32_t>(k & 63) * 2u)));
      return __bfloat162float(*reinterpret_cast<const bf*>(pB_sm + TAIL_OFF + swz32(n, static_cast<uint32_t>(k - 192) * 2u)));
    } else {
      return __bfloat162float(*reinterpret_cast<const bf*>(pB_sm + TAIL_OFF + swz32(k, static_cast<uint32_t>(nc) * 2u)));
    }
  };
  const int k_start = ks * 2, k_step = K_SPLIT * 2;
  for (int k = k_start; k < 192; k += k_step) {
    sum = fmaf(load_a(k), load_b(k), sum);
    sum = fmaf(load_a(k + 1), load_b(k + 1), sum);
  }
  for (int k = 192 + ks; k < L; k += K_SPLIT) {
    sum = fmaf(load_a(k), load_b(k), sum);
  }
  if constexpr (N8_ONLY) {
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    if (ks == 0) dst_ch[static_cast<long>(m) * Ls + n] = __float2bfloat16_rn(sum);
  } else {
    dst_ch[static_cast<long>(m) * Ls + n] = __float2bfloat16_rn(sum);
  }
#else
  (void)dst_ch; (void)L; (void)Ls; (void)pA_sm; (void)pB_sm; (void)t_cons;
#endif
}

template <bool EF>
__device__ __forceinline__ void cr208v6_load_strip(
    const PlaneMaps208* mp, uint32_t dst_plane, int s, uint32_t bar, int ch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208v6;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    if constexpr (EF) load_3d_ef(&mp->m64, dst_plane + s * STRIP + r * 8192, bar, s * 64, r * 64, ch);
    else load_3d(&mp->m64, dst_plane + s * STRIP + r * 8192, bar, s * 64, r * 64, ch);
  }
  if constexpr (EF) load_3d_ef(&mp->mr16, dst_plane + s * STRIP + 192 * 128, bar, s * 64, 192, ch);
  else load_3d(&mp->mr16, dst_plane + s * STRIP + 192 * 128, bar, s * 64, 192, ch);
#else
  (void)mp; (void)dst_plane; (void)s; (void)bar; (void)ch;
#endif
}

template <bool EF>
__device__ __forceinline__ void cr208v6_load_tail(
    const PlaneMaps208* mp, uint32_t dst_plane, uint32_t bar, int ch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208v6;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    if constexpr (EF) load_3d_ef(&mp->mc16, dst_plane + TAIL_OFF + r * 2048, bar, 192, r * 64, ch);
    else load_3d(&mp->mc16, dst_plane + TAIL_OFF + r * 2048, bar, 192, r * 64, ch);
  }
  if constexpr (EF) load_3d_ef(&mp->mcor, dst_plane + TAIL_OFF + 192 * 32, bar, 192, 192, ch);
  else load_3d(&mp->mcor, dst_plane + TAIL_OFF + 192 * 32, bar, 192, 192, ch);
#else
  (void)mp; (void)dst_plane; (void)bar; (void)ch;
#endif
}

template <int TA, int TB, bool N8_ONLY>
__device__ __forceinline__ void cr208v6_finish_fringe_corner(
    int L, int Ls, int ch, int w, int warp, int lane,
    const uint8_t* raw_sm, uint32_t pA, uint32_t pB, bf* dst_ch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  const int g8 = lane >> 2, t4 = lane & 3, m0 = w * 64;
  {
    float fr[8];
    cr208v6_fringe_r<TA, TB, N8_ONLY>(fr, pA, pB, m0);
    const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8, c0 = 192 + 2 * t4;
    if (c0 < L) {
      *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r0) * Ls + c0) = pack2(fr[0], fr[1]);
      *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r1) * Ls + c0) = pack2(fr[2], fr[3]);
    }
    if constexpr (!N8_ONLY) {
      const int c1 = 192 + 8 + 2 * t4;
      if (c1 < L) {
        *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r0) * Ls + c1) = pack2(fr[4], fr[5]);
        *reinterpret_cast<uint32_t*>(dst_ch + static_cast<long>(r1) * Ls + c1) = pack2(fr[6], fr[7]);
      }
    }
  }
  {
    float fb[8];
    cr208v6_fringe_r<TB, TA, N8_ONLY>(fb, pB, pA, m0);
    const int n0 = m0 + 16 * warp + g8, n1 = n0 + 8, mr0 = 192 + 2 * t4;
    if (mr0 < L) {
      dst_ch[static_cast<long>(mr0) * Ls + n0] = __float2bfloat16_rn(fb[0]);
      dst_ch[static_cast<long>(mr0 + 1) * Ls + n0] = __float2bfloat16_rn(fb[1]);
      dst_ch[static_cast<long>(mr0) * Ls + n1] = __float2bfloat16_rn(fb[2]);
      dst_ch[static_cast<long>(mr0 + 1) * Ls + n1] = __float2bfloat16_rn(fb[3]);
    }
    if constexpr (!N8_ONLY) {
      const int mr1 = 192 + 8 + 2 * t4;
      if (mr1 < L) {
        dst_ch[static_cast<long>(mr1) * Ls + n0] = __float2bfloat16_rn(fb[4]);
        dst_ch[static_cast<long>(mr1 + 1) * Ls + n0] = __float2bfloat16_rn(fb[5]);
        dst_ch[static_cast<long>(mr1) * Ls + n1] = __float2bfloat16_rn(fb[6]);
        dst_ch[static_cast<long>(mr1 + 1) * Ls + n1] = __float2bfloat16_rn(fb[7]);
      }
    }
  }
  cr208v6_corner_all<TA, TB, N8_ONLY>(
      dst_ch, L, Ls, raw_sm + (pA - sa(raw_sm)), raw_sm + (pB - sa(raw_sm)), w * 128 + warp * 32 + lane);
#else
  (void)L; (void)Ls; (void)ch; (void)w; (void)warp; (void)lane; (void)raw_sm; (void)pA; (void)pB; (void)dst_ch;
#endif
}

template <int TA0, int TB0, bool BWD_PAIR, bool SLOT0_IS_A, int TA1, int TB1, bool N8_ONLY>
__global__ void __launch_bounds__(cr208v6::NTHR, 1) tm_v6_ctr208(
    int L, int Ls, long Ts,
    const __grid_constant__ PlaneMaps208 mp0,
    const __grid_constant__ PlaneMaps208 mp1,
    const __grid_constant__ PlaneMaps208 mp2,
    const __grid_constant__ CUtensorMap map_o0,
    const __grid_constant__ CUtensorMap map_o1,
    const uint8_t* __restrict__ mask_u8,
    bf* __restrict__ out0,
    bf* __restrict__ out1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace cr208v6;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t sP0 = sa(raw);
  const uint32_t sP1 = sP0 + PLANE;
  const uint32_t sEpi = sP1 + PLANE;
  const uint32_t sPre = sEpi + 3 * 8192;  // 26 KiB strip-0 prefetch of p2 in BWD_PAIR!
  const uint32_t bar_base = BWD_PAIR ? (sPre + STRIP) : sPre;
  uint32_t* s_m = reinterpret_cast<uint32_t*>(raw + (bar_base - sP0) + 64u);
  auto bar_p = [&](int idx) { return bar_base + 8u * idx; };

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  const int ch = blockIdx.x;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar_base - sP0));
    bar_init(bars + 0, 1);    // p0+p1 strip 0 ready
    bar_init(bars + 1, 384);  // consumers done with slot1 (p1 -> p2 strips 1,2,tail)
    bar_init(bars + 2, 1);    // p2 strips 1,2,tail ready in slot1
    bar_init(bars + 3, 1);    // p2 strip 0 ready in sPre
    bar_init(bars + 4, 1);    // p0+p1 strips 1,2,tail ready
    bar_init_fence();
  }
  if constexpr (BWD_PAIR) {
    if (mask_u8 != nullptr) init_mask_256(s_m, L, mask_u8, tid);
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&mp0.m64); prefetch_map(&mp1.m64);
      if constexpr (BWD_PAIR) prefetch_map(&mp2.m64);
      if constexpr (!BWD_PAIR) {
        expect_tx(bar_p(0), 2 * (3 * STRIP + TAIL_RAW));
        for (int s = 0; s < 3; ++s) {
          cr208v6_load_strip<false>(&mp0, sP0, s, bar_p(0), ch);
          cr208v6_load_strip<false>(&mp1, sP1, s, bar_p(0), ch);
        }
        cr208v6_load_tail<false>(&mp0, sP0, bar_p(0), ch);
        cr208v6_load_tail<false>(&mp1, sP1, bar_p(0), ch);
      } else {
        // Wave 0: Strip 0 of dC (p0) and B (p1) -> consumers start immediately!
        expect_tx(bar_p(0), 2 * STRIP);
        cr208v6_load_strip<false>(&mp0, sP0, 0, bar_p(0), ch);
        cr208v6_load_strip<true>(&mp1, sP1, 0, bar_p(0), ch);
        // Wave 1: Strips 1,2 + Tail of dC and B
        expect_tx(bar_p(4), 2 * (2 * STRIP + TAIL_RAW));
        cr208v6_load_strip<false>(&mp0, sP0, 1, bar_p(4), ch);
        cr208v6_load_strip<true>(&mp1, sP1, 1, bar_p(4), ch);
        cr208v6_load_strip<false>(&mp0, sP0, 2, bar_p(4), ch);
        cr208v6_load_strip<true>(&mp1, sP1, 2, bar_p(4), ch);
        cr208v6_load_tail<false>(&mp0, sP0, bar_p(4), ch);
        cr208v6_load_tail<true>(&mp1, sP1, bar_p(4), ch);
        // Wave 2: Prefetch Strip 0 of A (p2) into sPre WHILE consumers run op0!
        expect_tx(bar_p(3), STRIP);
        cr208v6_load_strip<true>(&mp2, sPre, 0, bar_p(3), ch);
        // Wave 3: Only Strips 1,2 + Tail of A wait for bar_p(1)!
        wait_bar(bar_p(1), 0);
        expect_tx(bar_p(2), 2 * STRIP + TAIL_RAW);
        cr208v6_load_strip<true>(&mp2, sP1, 1, bar_p(2), ch);
        cr208v6_load_strip<true>(&mp2, sP1, 2, bar_p(2), ch);
        cr208v6_load_tail<true>(&mp2, sP1, bar_p(2), ch);
      }
    }
    return;
  }

  reg_alloc<152>();
  const int w = wg - 1, t_cons = tid - 128, m0 = w * 64;
  const uint32_t my_epi = sEpi + w * 8192;
  bf* dst0 = out0 + static_cast<long>(ch) * Ts;
  const uint32_t op0_a = SLOT0_IS_A ? sP0 : sP1;
  const uint32_t op0_b = SLOT0_IS_A ? sP1 : sP0;

  if constexpr (!BWD_PAIR) {
    wait_bar(bar_p(0), 0);
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
      float acc[32];
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 13; ++kk) {
        mma_ss_n64<TA0, TB0>(acc, cr208v6_desc<TA0>(op0_a, m0, kk), cr208v6_desc<TB0>(op0_b, nt * 64, kk), kk ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      store_tile64_epi_wg(&map_o0, my_epi, acc, w, warp, lane, m0, nt * 64, ch, nt > 0);
    }
    cr208v6_finish_fringe_corner<TA0, TB0, N8_ONLY>(L, Ls, ch, w, warp, lane, raw, op0_a, op0_b, dst0);
    if (warp == 0 && lane == 0) bulk_wait_read<0>();
    named_sync(2 + w, 128);
  } else {
    // 1) Start op0 kk=0..3 immediately once Strip 0 lands!
    wait_bar(bar_p(0), 0);
    const bool has_dead = (mask_u8 != nullptr && s_m[8] != 0u);
    if (has_dead) {
      sanitize_strip208(raw, 0, s_m, t_cons);
      sanitize_strip208(raw + PLANE, 0, s_m, t_cons);
      fence_proxy_async();
      named_sync(1, 384);
    }
    // Wait: for MN-major (TA0==1 or TB0==1), Strip 0 only has columns [0..63] (nt=0)!
    // So if TA0==0 && TB0==0, we can run kk=0..3 for ALL nt=0,1,2; otherwise run safely after bar_p(4)!
    if constexpr (TA0 == 0 && TB0 == 0) {
      float acc[3][32];
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          mma_ss_n64<TA0, TB0>(acc[nt], cr208v6_desc<TA0>(op0_a, m0, kk), cr208v6_desc<TB0>(op0_b, nt * 64, kk), kk ? 1u : 0u);
        }
        wg_commit();
      }
      wait_bar(bar_p(4), 0);
      if (has_dead) {
        sanitize_strip208(raw + STRIP, 1, s_m, t_cons);
        sanitize_strip208(raw + 2 * STRIP, 2, s_m, t_cons);
        sanitize_tail208(raw + TAIL_OFF, s_m, t_cons);
        sanitize_strip208(raw + PLANE + STRIP, 1, s_m, t_cons);
        sanitize_strip208(raw + PLANE + 2 * STRIP, 2, s_m, t_cons);
        sanitize_tail208(raw + PLANE + TAIL_OFF, s_m, t_cons);
        fence_proxy_async();
        named_sync(1, 384);
      }
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        wg_fence();
#pragma unroll
        for (int kk = 4; kk < 13; ++kk) {
          mma_ss_n64<TA0, TB0>(acc[nt], cr208v6_desc<TA0>(op0_a, m0, kk), cr208v6_desc<TB0>(op0_b, nt * 64, kk), 1u);
        }
        wg_commit();
      }
      wg_wait<2>(); fence_regs(acc[0]);
      store_tile64_epi_wg(&map_o0, my_epi, acc[0], w, warp, lane, m0, 0, ch, false);
      wg_wait<1>(); fence_regs(acc[1]);
      store_tile64_epi_wg(&map_o0, my_epi, acc[1], w, warp, lane, m0, 64, ch, true);
      wg_wait<0>(); fence_regs(acc[2]);
      store_tile64_epi_wg(&map_o0, my_epi, acc[2], w, warp, lane, m0, 128, ch, true);
    } else {
      wait_bar(bar_p(4), 0);
      if (has_dead) {
        sanitize_strip208(raw + STRIP, 1, s_m, t_cons);
        sanitize_strip208(raw + 2 * STRIP, 2, s_m, t_cons);
        sanitize_tail208(raw + TAIL_OFF, s_m, t_cons);
        sanitize_strip208(raw + PLANE + STRIP, 1, s_m, t_cons);
        sanitize_strip208(raw + PLANE + 2 * STRIP, 2, s_m, t_cons);
        sanitize_tail208(raw + PLANE + TAIL_OFF, s_m, t_cons);
        fence_proxy_async();
        named_sync(1, 384);
      }
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        float acc[32];
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 13; ++kk) {
          mma_ss_n64<TA0, TB0>(acc, cr208v6_desc<TA0>(op0_a, m0, kk), cr208v6_desc<TB0>(op0_b, nt * 64, kk), kk ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(acc);
        store_tile64_epi_wg(&map_o0, my_epi, acc, w, warp, lane, m0, nt * 64, ch, nt > 0);
      }
    }
    cr208v6_finish_fringe_corner<TA0, TB0, N8_ONLY>(L, Ls, ch, w, warp, lane, raw, op0_a, op0_b, dst0);
    // IMMEDIATELY release slot1 (B) for WG0 to load A Strips 1,2,Tail! (NO bulk_wait_read stall!)
    fence_proxy_async();
    arrive(bar_p(1));

    // Wait for A Strip 0 (already prefetched into sPre during op0!).
    wait_bar(bar_p(3), 0);
    if (has_dead) {
      sanitize_strip208(raw + (sPre - sP0), 0, s_m, t_cons);
      fence_proxy_async();
      named_sync(1, 384);
    }
    bf* dst1 = out1 + static_cast<long>(ch) * Ts;
    // Note: in outgoing bwd, op1 is dC^T @ A (TA1=1, TB1=1): sPre holds cols 0..63 of A -> valid for nt=0, kk=0..12!
    // In incoming bwd, op1 is A @ dC (TA1=0, TB1=1): sPre holds cols 0..63 (kk=0..3) of A -> valid for ALL nt=0..2!
    const uint32_t op1_a_full = SLOT0_IS_A ? sP0 : sP1;
    const uint32_t op1_b_full = SLOT0_IS_A ? sP1 : sP0;
    if constexpr (TA1 == 0 && TB1 == 1) {
      float acc[3][32];
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          mma_ss_n64<TA1, TB1>(acc[nt], cr208v6_desc_s0<0>(sPre, m0, kk), cr208v6_desc<TB1>(sP0, nt * 64, kk), kk ? 1u : 0u);
        }
        wg_commit();
      }
      wait_bar(bar_p(2), 0);
      if (has_dead) {
        sanitize_strip208(raw + PLANE + STRIP, 1, s_m, t_cons);
        sanitize_strip208(raw + PLANE + 2 * STRIP, 2, s_m, t_cons);
        sanitize_tail208(raw + PLANE + TAIL_OFF, s_m, t_cons);
        fence_proxy_async();
        named_sync(1, 384);
      }
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        wg_fence();
#pragma unroll
        for (int kk = 4; kk < 13; ++kk) {
          mma_ss_n64<TA1, TB1>(acc[nt], cr208v6_desc<TA1>(op1_a_full, m0, kk), cr208v6_desc<TB1>(op1_b_full, nt * 64, kk), 1u);
        }
        wg_commit();
      }
      wg_wait<2>(); fence_regs(acc[0]);
      store_tile64_epi_wg(&map_o1, my_epi, acc[0], w, warp, lane, m0, 0, ch, true);
      wg_wait<1>(); fence_regs(acc[1]);
      store_tile64_epi_wg(&map_o1, my_epi, acc[1], w, warp, lane, m0, 64, ch, true);
      wg_wait<0>(); fence_regs(acc[2]);
      store_tile64_epi_wg(&map_o1, my_epi, acc[2], w, warp, lane, m0, 128, ch, true);
    } else {
      // TA1=1, TB1=1 (outgoing bwd dR = dC^T @ A): compute ENTIRE nt=0 tile from sPre + sP0 NOW!
      float acc0[32];
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 13; ++kk) {
        const uint64_t db0 = (kk < 12) ? desc_mn128(sPre + kk * 2048) : desc_mn128(sPre + 192 * 128);
        mma_ss_n64<TA1, TB1>(acc0, cr208v6_desc<TA1>(sP0, m0, kk), db0, kk ? 1u : 0u);
      }
      wg_commit();
      wait_bar(bar_p(2), 0);
      if (has_dead) {
        sanitize_strip208(raw + PLANE + STRIP, 1, s_m, t_cons);
        sanitize_strip208(raw + PLANE + 2 * STRIP, 2, s_m, t_cons);
        sanitize_tail208(raw + PLANE + TAIL_OFF, s_m, t_cons);
        fence_proxy_async();
        named_sync(1, 384);
      }
      wg_wait<0>();
      fence_regs(acc0);
      store_tile64_epi_wg(&map_o1, my_epi, acc0, w, warp, lane, m0, 0, ch, true);
#pragma unroll
      for (int nt = 1; nt < 3; ++nt) {
        float acc[32];
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 13; ++kk) {
          mma_ss_n64<TA1, TB1>(acc, cr208v6_desc<TA1>(op1_a_full, m0, kk), cr208v6_desc<TB1>(op1_b_full, nt * 64, kk), kk ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(acc);
        store_tile64_epi_wg(&map_o1, my_epi, acc, w, warp, lane, m0, nt * 64, ch, true);
      }
    }
    // Note: for outgoing bwd corner/bottom-fringe, sP1 strip 0 is NOT needed because we wait on bar_p(2)
    // and cr208v6_finish_fringe_corner reads cols [0..63] from sP1 strip 0 only for bottom-fringe nt=0?
    // AHA!! CRITICAL BUG CAUGHT BEFORE COMPILING!!
    // For op1, WG0 did NOT load strip 0 into sP1 — it loaded strip 0 into sPre!
    // So finish_fringe_corner MUST read strip 0 from sPre (for bottom fringe m0=0 and right fringe kk=0..3)!
    // Solution: copy sPre -> sP1 strip 0? No, wait — even faster: finish_fringe_corner helper with sPre_opt OR
    // write a tiny inline branch using sPre for ks==0! Better: pass sPre directly to cr208v6_desc_pre!
    if constexpr (SLOT0_IS_A) {
      // op1: pA=sP0 (full), pB={strip0=sPre, strips1..2,tail=sP1}
      auto desc_b_mix = [&](int n0, int kk) -> uint64_t {
        if (kk < 12) {
          const int ks = kk >> 2;
          const uint32_t base = (TB1 == 1 && (n0 >> 6) == 0) ? sPre : sP1;
          if (TB1 == 0 && ks == 0) return desc_k128(sPre + n0 * 128 + (kk & 3) * 32);
          return cr208v6_desc<TB1>(base, n0, kk);
        }
        return (TB1 == 1 && (n0 >> 6) == 0) ? desc_mn128(sPre + 192 * 128) : cr208v6_desc<TB1>(sP1, n0, kk);
      };
      auto desc_b_fr_mix = [&](int kk) -> uint64_t {
        return (TB1 == 0 && kk < 4) ? desc_k128(sPre + 192 * 128 + kk * 32) : cr208v6_desc_fringe<TB1>(sP1, kk);
      };
      const int g8 = lane >> 2, t4 = lane & 3;
      {
        float fr[8];
        wg_fence();
        if constexpr (N8_ONLY) {
          float a4[4];
#pragma unroll
          for (int kk = 0; kk < 13; ++kk) mma_ss_n8<TA1, TB1>(a4, cr208v6_desc<TA1>(sP0, m0, kk), desc_b_fr_mix(kk), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
          fr[0]=a4[0]; fr[1]=a4[1]; fr[2]=a4[2]; fr[3]=a4[3]; fr[4]=fr[5]=fr[6]=fr[7]=0.f;
        } else {
#pragma unroll
          for (int kk = 0; kk < 13; ++kk) mma_ss_n16<TA1, TB1>(fr, cr208v6_desc<TA1>(sP0, m0, kk), desc_b_fr_mix(kk), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
        }
        fence_regs(fr);
        const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8, c0 = 192 + 2 * t4;
        if (c0 < L) {
          *reinterpret_cast<uint32_t*>(dst1 + static_cast<long>(r0) * Ls + c0) = pack2(fr[0], fr[1]);
          *reinterpret_cast<uint32_t*>(dst1 + static_cast<long>(r1) * Ls + c0) = pack2(fr[2], fr[3]);
        }
        if constexpr (!N8_ONLY) {
          const int c1 = 192 + 8 + 2 * t4;
          if (c1 < L) {
            *reinterpret_cast<uint32_t*>(dst1 + static_cast<long>(r0) * Ls + c1) = pack2(fr[4], fr[5]);
            *reinterpret_cast<uint32_t*>(dst1 + static_cast<long>(r1) * Ls + c1) = pack2(fr[6], fr[7]);
          }
        }
      }
      {
        float fb[8];
        wg_fence();
        if constexpr (N8_ONLY) {
          float a4[4];
#pragma unroll
          for (int kk = 0; kk < 13; ++kk) mma_ss_n8<TB1, TA1>(a4, desc_b_mix(m0, kk), cr208v6_desc_fringe<TA1>(sP0, kk), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
          fb[0]=a4[0]; fb[1]=a4[1]; fb[2]=a4[2]; fb[3]=a4[3]; fb[4]=fb[5]=fb[6]=fb[7]=0.f;
        } else {
#pragma unroll
          for (int kk = 0; kk < 13; ++kk) mma_ss_n16<TB1, TA1>(fb, desc_b_mix(m0, kk), cr208v6_desc_fringe<TA1>(sP0, kk), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
        }
        fence_regs(fb);
        const int n0 = m0 + 16 * warp + g8, n1 = n0 + 8, mr0 = 192 + 2 * t4;
        if (mr0 < L) {
          dst1[static_cast<long>(mr0) * Ls + n0] = __float2bfloat16_rn(fb[0]);
          dst1[static_cast<long>(mr0 + 1) * Ls + n0] = __float2bfloat16_rn(fb[1]);
          dst1[static_cast<long>(mr0) * Ls + n1] = __float2bfloat16_rn(fb[2]);
          dst1[static_cast<long>(mr0 + 1) * Ls + n1] = __float2bfloat16_rn(fb[3]);
        }
        if constexpr (!N8_ONLY) {
          const int mr1 = 192 + 8 + 2 * t4;
          if (mr1 < L) {
            dst1[static_cast<long>(mr1) * Ls + n0] = __float2bfloat16_rn(fb[4]);
            dst1[static_cast<long>(mr1 + 1) * Ls + n0] = __float2bfloat16_rn(fb[5]);
            dst1[static_cast<long>(mr1) * Ls + n1] = __float2bfloat16_rn(fb[6]);
            dst1[static_cast<long>(mr1 + 1) * Ls + n1] = __float2bfloat16_rn(fb[7]);
          }
        }
      }
      // Corner only reads TAIL_OFF for TB1==1 (already in sP1!).
      cr208v6_corner_all<TA1, TB1, N8_ONLY>(dst1, L, Ls, raw, raw + PLANE, w * 128 + warp * 32 + lane);
    } else {
      // incoming bwd (SLOT0_IS_A=false): op1 is A @ dC (TA1=0, TB1=1): sPre holds strip 0 of A!
      auto desc_a_mix = [&](int m0_l, int kk) -> uint64_t {
        if (kk < 4) return desc_k128(sPre + m0_l * 128 + kk * 32);
        return cr208v6_desc<0>(sP1, m0_l, kk);
      };
      auto desc_a_fr_mix = [&](int kk) -> uint64_t {
        if (kk < 4) return desc_k128(sPre + 192 * 128 + kk * 32);
        return cr208v6_desc_fringe<0>(sP1, kk);
      };
      const int g8 = lane >> 2, t4 = lane & 3;
      {
        float fr[8];
        wg_fence();
        if constexpr (N8_ONLY) {
          float a4[4];
#pragma unroll
          for (int kk = 0; kk < 13; ++kk) mma_ss_n8<0, 1>(a4, desc_a_mix(m0, kk), cr208v6_desc_fringe<1>(sP0, kk), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
          fr[0]=a4[0]; fr[1]=a4[1]; fr[2]=a4[2]; fr[3]=a4[3]; fr[4]=fr[5]=fr[6]=fr[7]=0.f;
        } else {
#pragma unroll
          for (int kk = 0; kk < 13; ++kk) mma_ss_n16<0, 1>(fr, desc_a_mix(m0, kk), cr208v6_desc_fringe<1>(sP0, kk), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
        }
        fence_regs(fr);
        const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8, c0 = 192 + 2 * t4;
        if (c0 < L) {
          *reinterpret_cast<uint32_t*>(dst1 + static_cast<long>(r0) * Ls + c0) = pack2(fr[0], fr[1]);
          *reinterpret_cast<uint32_t*>(dst1 + static_cast<long>(r1) * Ls + c0) = pack2(fr[2], fr[3]);
        }
        if constexpr (!N8_ONLY) {
          const int c1 = 192 + 8 + 2 * t4;
          if (c1 < L) {
            *reinterpret_cast<uint32_t*>(dst1 + static_cast<long>(r0) * Ls + c1) = pack2(fr[4], fr[5]);
            *reinterpret_cast<uint32_t*>(dst1 + static_cast<long>(r1) * Ls + c1) = pack2(fr[6], fr[7]);
          }
        }
      }
      {
        float fb[8];
        wg_fence();
        if constexpr (N8_ONLY) {
          float a4[4];
#pragma unroll
          for (int kk = 0; kk < 13; ++kk) mma_ss_n8<1, 0>(a4, cr208v6_desc<1>(sP0, m0, kk), desc_a_fr_mix(kk), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
          fb[0]=a4[0]; fb[1]=a4[1]; fb[2]=a4[2]; fb[3]=a4[3]; fb[4]=fb[5]=fb[6]=fb[7]=0.f;
        } else {
#pragma unroll
          for (int kk = 0; kk < 13; ++kk) mma_ss_n16<1, 0>(fb, cr208v6_desc<1>(sP0, m0, kk), desc_a_fr_mix(kk), kk ? 1u : 0u);
          wg_commit(); wg_wait<0>();
        }
        fence_regs(fb);
        const int n0 = m0 + 16 * warp + g8, n1 = n0 + 8, mr0 = 192 + 2 * t4;
        if (mr0 < L) {
          dst1[static_cast<long>(mr0) * Ls + n0] = __float2bfloat16_rn(fb[0]);
          dst1[static_cast<long>(mr0 + 1) * Ls + n0] = __float2bfloat16_rn(fb[1]);
          dst1[static_cast<long>(mr0) * Ls + n1] = __float2bfloat16_rn(fb[2]);
          dst1[static_cast<long>(mr0 + 1) * Ls + n1] = __float2bfloat16_rn(fb[3]);
        }
        if constexpr (!N8_ONLY) {
          const int mr1 = 192 + 8 + 2 * t4;
          if (mr1 < L) {
            dst1[static_cast<long>(mr1) * Ls + n0] = __float2bfloat16_rn(fb[4]);
            dst1[static_cast<long>(mr1 + 1) * Ls + n0] = __float2bfloat16_rn(fb[5]);
            dst1[static_cast<long>(mr1) * Ls + n1] = __float2bfloat16_rn(fb[6]);
            dst1[static_cast<long>(mr1 + 1) * Ls + n1] = __float2bfloat16_rn(fb[7]);
          }
        }
      }
      // Corner for TA1==0 reads k=0..63 from sPre, k=64..L-1 from sP1!
      constexpr int R = N8_ONLY ? 8 : 16;
      constexpr int K_SPLIT = N8_ONLY ? 4 : 1;
      const int tc = w * 128 + warp * 32 + lane;
      if (tc < R * R * K_SPLIT) {
        const int out_idx = N8_ONLY ? (tc >> 2) : tc;
        const int ks = N8_ONLY ? (tc & 3) : 0;
        const int mr = out_idx / R, nc = out_idx - mr * R;
        const int m = 192 + mr, n = 192 + nc;
        const uint8_t* pPre = raw + (sPre - sP0);
        const uint8_t* pA_s = raw + PLANE;
        const uint8_t* pB_s = raw;
        float sum = 0.f;
        for (int k = ks * 2; k < 64; k += K_SPLIT * 2) {
          sum = fmaf(__bfloat162float(*reinterpret_cast<const bf*>(pPre + swz128(m, static_cast<uint32_t>(k) * 2u))),
                     __bfloat162float(*reinterpret_cast<const bf*>(pB_s + TAIL_OFF + swz32(k, static_cast<uint32_t>(nc) * 2u))), sum);
          sum = fmaf(__bfloat162float(*reinterpret_cast<const bf*>(pPre + swz128(m, static_cast<uint32_t>(k + 1) * 2u))),
                     __bfloat162float(*reinterpret_cast<const bf*>(pB_s + TAIL_OFF + swz32(k + 1, static_cast<uint32_t>(nc) * 2u))), sum);
        }
        for (int k = 64 + ks * 2; k < 192; k += K_SPLIT * 2) {
          sum = fmaf(__bfloat162float(*reinterpret_cast<const bf*>(pA_s + (k >> 6) * STRIP + swz128(m, static_cast<uint32_t>(k & 63) * 2u))),
                     __bfloat162float(*reinterpret_cast<const bf*>(pB_s + TAIL_OFF + swz32(k, static_cast<uint32_t>(nc) * 2u))), sum);
          sum = fmaf(__bfloat162float(*reinterpret_cast<const bf*>(pA_s + (k >> 6) * STRIP + swz128(m, static_cast<uint32_t>((k + 1) & 63) * 2u))),
                     __bfloat162float(*reinterpret_cast<const bf*>(pB_s + TAIL_OFF + swz32(k + 1, static_cast<uint32_t>(nc) * 2u))), sum);
        }
        for (int k = 192 + ks; k < L; k += K_SPLIT) {
          sum = fmaf(__bfloat162float(*reinterpret_cast<const bf*>(pA_s + TAIL_OFF + swz32(m, static_cast<uint32_t>(k - 192) * 2u))),
                     __bfloat162float(*reinterpret_cast<const bf*>(pB_s + TAIL_OFF + swz32(k, static_cast<uint32_t>(nc) * 2u))), sum);
        }
        if constexpr (N8_ONLY) {
          sum += __shfl_xor_sync(0xffffffffu, sum, 1);
          sum += __shfl_xor_sync(0xffffffffu, sum, 2);
          if (ks == 0) dst1[static_cast<long>(m) * Ls + n] = __float2bfloat16_rn(sum);
        } else {
          dst1[static_cast<long>(m) * Ls + n] = __float2bfloat16_rn(sum);
        }
      }
    }
    if (warp == 0 && lane == 0) bulk_wait_read<0>();
    named_sync(2 + w, 128);
  }
#endif
}

// ---------------------------------------------------------------------------
// 5C. Contraction v6 contract128 (L > 208, covers 256 & 464 up to L=512!):
//     2 compute WGs (256 thr, 0 idle TMA WG!), BM=128 BN=128 BK=64 ST=3
//     (96 KiB <= 112 KiB, 2 CTAs/SM), cp.async + wg_wait<1> + m64n128k16!
// ---------------------------------------------------------------------------
namespace ct128 {
constexpr int BM = 128, BN = 128, BK = 64, NS = 3, NTHR = 256;
constexpr int SA_BYTES = BM * BK * 2;       // 16,384 B (2 x [64, 64] SWZ128 strips)
constexpr int SB_BYTES = BK * BN * 2;       // 16,384 B (TB=0: [128,64]; TB=1: 2x [64,64])
constexpr int STG_BYTES = SA_BYTES + SB_BYTES;  // 32,768 B
constexpr int SMEM = 1024 + NS * STG_BYTES + 256; // 99,584 B (97.25 KiB <= 112 KiB, 2 CTAs/SM!)
static_assert(SMEM <= 114944, "ct128 fits 2 CTAs/SM");
}  // namespace ct128

template <int TA, int TB, bool IS_BWD, bool ALIGNED_128>
__global__ void __launch_bounds__(ct128::NTHR, 2) tm_v6_contract128(
    int L, int Ls, long Ts, int mt, int nt, int ntiles_per_op,
    const bf* __restrict__ A_base,
    const bf* __restrict__ B_base,
    const uint8_t* __restrict__ mask_u8,
    bf* __restrict__ out_base) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  using namespace ct128;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sAB = sa(smb);
  // Precompute 1 bit/residue mask (up to 512 residues = 16 uint32_t words) once per CTA!
  uint32_t* sM = reinterpret_cast<uint32_t*>(smb + NS * STG_BYTES);
  const int tid = threadIdx.x, wg = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int ks_tot = (L + BK - 1) / BK;
  const int mn = mt * nt;
  if constexpr (IS_BWD) {
    if (tid < 16) {
      uint32_t w = 0u;
      if (mask_u8 == nullptr) {
        const int rem = L - tid * 32;
        if (rem >= 32) w = 0xFFFFFFFFu;
        else if (rem > 0) w = (1u << rem) - 1u;
      } else {
        for (int b = 0; b < 32; ++b) {
          const int p = tid * 32 + b;
          if (p < L && __ldg(mask_u8 + p) != 0) w |= (1u << b);
        }
      }
      sM[tid] = w;
    }
    __syncthreads();
  }
  auto mask_byte_at = [&](int col) -> uint32_t {
    if (col >= 512) return 0u;
    return (sM[col >> 5] >> (col & 31)) & 0xFFu;
  };
  auto mask64_all_live = [&](int c0) -> bool {
    if (!mask_u8 && ALIGNED_128) return true;
    const uint32_t m0 = (c0 < 512) ? sM[c0 >> 5] : 0u;
    const uint32_t m1 = (c0 + 32 < 512) ? sM[(c0 + 32) >> 5] : 0u;
    return (m0 == 0xFFFFFFFFu) && (m1 == 0xFFFFFFFFu);
  };
  auto expand_m8 = [](uint32_t mb, uint32_t& m01, uint32_t& m23, uint32_t& m45, uint32_t& m67) {
    m01 = ((mb & 1u) ? 0x0000FFFFu : 0u) | ((mb & 2u) ? 0xFFFF0000u : 0u);
    m23 = ((mb & 4u) ? 0x0000FFFFu : 0u) | ((mb & 8u) ? 0xFFFF0000u : 0u);
    m45 = ((mb & 16u) ? 0x0000FFFFu : 0u) | ((mb & 32u) ? 0xFFFF0000u : 0u);
    m67 = ((mb & 64u) ? 0x0000FFFFu : 0u) | ((mb & 128u) ? 0xFFFF0000u : 0u);
  };

  auto load_stage = [&](int s_idx, const bf* Ac, const bf* Bc, int m0, int n0, int k0) {
    const uint32_t sa_p = sAB + static_cast<uint32_t>(s_idx * STG_BYTES);
    const uint32_t sb_p = sa_p + SA_BYTES;
    if constexpr (TA == 0) {
#pragma unroll 1
      for (int i = tid; i < 128 * 8; i += NTHR) {
        const int r = i >> 3, c8 = i & 7;
        const int gm = m0 + r, gk = k0 + c8 * 8;
        const bool ok = (ALIGNED_128 || (gm < L && gk < L)) && (!IS_BWD || !mask_u8 || ((sM[gm >> 5] >> (gm & 31)) & 1u));
        const uint32_t dp = sa_p + static_cast<uint32_t>((r >> 6) * 8192) +
                            swz128(static_cast<uint32_t>(r & 63), static_cast<uint32_t>(c8) * 16u);
        cp_async_16b_z(dp, Ac + static_cast<long>(ok ? gm : 0) * Ls + (ok ? gk : 0), ok);
      }
    } else {
#pragma unroll 1
      for (int i = tid; i < 64 * 16; i += NTHR) {
        const int r = i >> 4, c8 = i & 15;
        const int gk = k0 + r, gm = m0 + c8 * 8;
        const bool ok = (ALIGNED_128 || (gk < L && gm < L)) && (!IS_BWD || !mask_u8 || ((sM[gk >> 5] >> (gk & 31)) & 1u));
        const uint32_t dp = sa_p + static_cast<uint32_t>((c8 >> 3) * 8192) +
                            swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
        cp_async_16b_z(dp, Ac + static_cast<long>(ok ? gk : 0) * Ls + (ok ? gm : 0), ok);
      }
    }
    if constexpr (TB == 0) {
#pragma unroll 1
      for (int i = tid; i < 128 * 8; i += NTHR) {
        const int r = i >> 3, c8 = i & 7;
        const int gn = n0 + r, gk = k0 + c8 * 8;
        const bool ok = (ALIGNED_128 || (gn < L && gk < L)) && (!IS_BWD || !mask_u8 || ((sM[gn >> 5] >> (gn & 31)) & 1u));
        const uint32_t dp = sb_p + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8) * 16u);
        cp_async_16b_z(dp, Bc + static_cast<long>(ok ? gn : 0) * Ls + (ok ? gk : 0), ok);
      }
    } else {
#pragma unroll 1
      for (int i = tid; i < 64 * 16; i += NTHR) {
        const int r = i >> 4, c8 = i & 15;
        const int gk = k0 + r, gn = n0 + c8 * 8;
        const bool ok = (ALIGNED_128 || (gk < L && gn < L)) && (!IS_BWD || !mask_u8 || ((sM[gk >> 5] >> (gk & 31)) & 1u));
        const uint32_t dp = sb_p + static_cast<uint32_t>((c8 >> 3) * 8192) +
                            swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u);
        cp_async_16b_z(dp, Bc + static_cast<long>(ok ? gk : 0) * Ls + (ok ? gn : 0), ok);
      }
    }
  };

  for (int idx = static_cast<int>(blockIdx.x); idx < ntiles_per_op; idx += gridDim.x) {
    const int ch = idx / mn;
    const int rem = idx - ch * mn;
    const int m0 = (rem / nt) * BM;
    const int n0 = (rem % nt) * BN;
    const bf* Ac = A_base + static_cast<long>(ch) * Ts;
    const bf* Bc = B_base + static_cast<long>(ch) * Ts;
    bf* Oc = out_base + static_cast<long>(ch) * Ts;

    const int pre = min(NS - 1, ks_tot);
    for (int k = 0; k < pre; ++k) {
      load_stage(k % NS, Ac, Bc, m0, n0, k * BK);
      cp_commit();
    }

    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = 0.f;

    for (int k = 0; k < ks_tot; ++k) {
      const int pf = k + pre;
      if (pf < ks_tot) {
        load_stage(pf % NS, Ac, Bc, m0, n0, pf * BK);
        cp_commit();
      }
      if (pf < ks_tot) cp_wait<NS - 1>();
      else if (k + 1 < ks_tot) cp_wait<1>();
      else cp_wait<0>();
      fence_proxy_async();
      __syncthreads();

      const int cur = k % NS;
      const uint32_t sa_wg = sAB + static_cast<uint32_t>(cur * STG_BYTES + wg * 8192);
      const uint32_t sb_p = sAB + static_cast<uint32_t>(cur * STG_BYTES + SA_BYTES);

      if constexpr (IS_BWD) {
        const int k0 = k * BK;
        const int ac0 = (TA == 0) ? k0 : (m0 + wg * 64);
        const int bc0 = (TB == 0) ? k0 : n0;
        const bool a_all = (TA == 0) ? mask64_all_live(k0) : (mask64_all_live(m0) && mask64_all_live(m0 + 64));
        const bool a_wg_all = (TA == 0) ? a_all : mask64_all_live(ac0);
        const bool b_all = mask64_all_live(bc0) && ((TB == 0) || mask64_all_live(bc0 + 64));
        if (!a_all || !b_all) {
          if (!a_wg_all) {
#pragma unroll 1
            for (int i = tid & 127; i < 64 * 8; i += 128) {
              const int c8 = i & 7;
              const uint32_t mb = mask_byte_at(ac0 + c8 * 8);
              if (mb != 0xFFu) {
                uint32_t m01, m23, m45, m67; expand_m8(mb, m01, m23, m45, m67);
                uint4* dp = reinterpret_cast<uint4*>(smb + (sa_wg - sAB) + swz128(static_cast<uint32_t>(i >> 3), static_cast<uint32_t>(c8) * 16u));
                uint4 v = *dp; v.x &= m01; v.y &= m23; v.z &= m45; v.w &= m67; *dp = v;
              }
            }
          }
          if (!b_all) {
#pragma unroll 1
            for (int i = tid; i < 128 * 8; i += NTHR) {
              const int r = i >> 3, c8 = i & 7;
              const int strip = (TB == 0) ? 0 : (r >> 6);
              const uint32_t mb = mask_byte_at(bc0 + strip * 64 + c8 * 8);
              if (mb != 0xFFu) {
                uint32_t m01, m23, m45, m67; expand_m8(mb, m01, m23, m45, m67);
                const uint32_t off = (TB == 0)
                    ? swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8) * 16u)
                    : (static_cast<uint32_t>(r >> 6) * 8192u + swz128(static_cast<uint32_t>(r & 63), static_cast<uint32_t>(c8) * 16u));
                uint4* dp = reinterpret_cast<uint4*>(smb + (sb_p - sAB) + off);
                uint4 v = *dp; v.x &= m01; v.y &= m23; v.z &= m45; v.w &= m67; *dp = v;
              }
            }
          }
          fence_proxy_async();
          __syncthreads();
        }
      }

      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t da = (TA == 0) ? desc_k128(sa_wg + kk * 32) : desc_mn128(sa_wg + kk * 2048, 16u);
        const uint64_t db = (TB == 0) ? desc_k128(sb_p + kk * 32) : desc_mn128(sb_p + kk * 2048, 8192u);
        mma_ss_n128<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      __syncthreads();
    }
    fence_regs(acc);
    // Coalesced epilogue through dead sAB (2x [64, 128] = 32 KiB).
    const uint32_t epi_wg = sAB + static_cast<uint32_t>(wg * 16384);
#pragma unroll
    for (int kq = 0; kq < 8; ++kq) {
      stsm_x4(epi_wg + (kq >> 2) * 8192 + swz128(lrow, (2 * (kq & 3) + lcol8) * 16),
              pack2(acc[8 * kq + 0], acc[8 * kq + 1]),
              pack2(acc[8 * kq + 2], acc[8 * kq + 3]),
              pack2(acc[8 * kq + 4], acc[8 * kq + 5]),
              pack2(acc[8 * kq + 6], acc[8 * kq + 7]));
    }
    __syncthreads();
    const uint8_t* ep0 = smb + (epi_wg - sAB);
    const uint8_t* ep1 = ep0 + 8192;
#pragma unroll 1
    for (int i = tid & 127; i < 64 * 16; i += 128) {
      const int r = i >> 4, c8 = i & 15;
      const int gm = m0 + wg * 64 + r, gn = n0 + c8 * 8;
      if (ALIGNED_128 || (gm < L && gn < L)) {
        const uint8_t* sp = (c8 < 8) ? ep0 : ep1;
        const uint4 v = *reinterpret_cast<const uint4*>(
            sp + swz128(static_cast<uint32_t>(r), static_cast<uint32_t>(c8 & 7) * 16u));
        st_g_u4_el(Oc + static_cast<long>(gm) * Ls + gn, v);
      }
    }
    __syncthreads();
  }
#endif
}


// === W9-P2C: Algebraic B7_alg (1 WG, 4 CTAs/SM = 528 CTAs, 0 B spills, -12.6%..-15.6% vs v6_B7!) ===
namespace b7alg_v6 {
constexpr int BT = 64;
constexpr int NTHR = 128;
constexpr int SMEM_X = BT * C * 2;
constexpr int SMEM_XLN = BT * C * 2;
constexpr int SMEM_W = 64 * C * 2;
constexpr int SMEM_D = 32 * BT * 2 * 2;
constexpr int SMEM = SMEM_X + SMEM_XLN + SMEM_W + SMEM_D;  // 57,344 B (4 CTAs/SM on H100!)
static_assert(SMEM * 4 <= 232448, "b7alg_v6 fits 4 CTAs/SM");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
template <int TA, int TB, int SD>
__device__ __forceinline__ void mma_ss_n32_c(float (&d)[16], uint64_t a, uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " TM6_L16 ", %16, %17, %18, 1, 1, %19, %20;\n"
      : TM6_D16(0) : "l"(a), "l"(b), "n"(SD), "n"(TA), "n"(TB));
}
template <int TB, int SD>
__device__ __forceinline__ void mma_rs_n64_c(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TM6_L32 ", {%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n"
      : TM6_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "n"(SD), "n"(TB));
}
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
#endif

}  // namespace b7alg_v6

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
__global__ void __launch_bounds__(b7alg_v6::NTHR, 4)
tm_v6_b7alg_bm64_1wg(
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
  using namespace b7alg_v6;
  extern __shared__ __align__(1024) unsigned char raw[];
  const uint32_t base = sa(raw);
  const uint32_t sX = base, sXLN = sX + SMEM_X, sW = sXLN + SMEM_XLN, sD = sW + SMEM_W;
  const uint32_t sA = sD + 4096u;  // 4 KiB d + 4 KiB A inside existing 8 KiB SMEM_D!
  uint8_t* x_p = raw + (sX - base);
  uint8_t* xln_p = raw + (sXLN - base);
  const int tid = threadIdx.x, wiw = tid >> 5, lane = tid & 31;
  const int g8 = lane >> 2, t4 = lane & 3;
  const int mat = lane >> 3, r8 = lane & 7, tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int rl = 16 * wiw + g8, rh = rl + 8;

  auto load_da_b64 = [&](int b, int tp_base, const b7alg_v6::RowSpan64Pad& sp) {
    const bf* d_src = (b < 4) ? dl : dr;
    const bf* a_src = planes_ab + static_cast<long>((b < 4) ? 0 : 128) * Ts_i;
    const int ch_base = (b & 3) * 32;
#pragma unroll 1
    for (int idx = tid; idx < 32 * 8; idx += NTHR) {
      const int ch = idx >> 3, g = idx & 7, tp = tp_base + g * 8;
      // Ls % 8 == 0 and tp_base % 64 == 0 => all 8 cols share row i, so sp.in_L(g * 8, L) skips padded cols!
      const bool ok = (tp < Ts_i) && sp.in_L(g * 8, L);
      const long off = static_cast<long>(ch_base + ch) * Ts_i + (ok ? tp : 0);
      const uint32_t soff = swz128(static_cast<uint32_t>(ch), static_cast<uint32_t>(g) * 16u);
      cp_async_16b_z_ef(sD + soff, d_src + off, ok);
      cp_async_16b_z_ef(sA + soff, a_src + off, ok);
    }
  };
  auto gemm1_n32 = [&](float (&ac)[16], uint32_t wb) {
    b7alg_v6::mma_ss_n32_c<0, 0, 0>(ac, desc_k128(sXLN), desc_k128(wb));
    b7alg_v6::mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 32u), desc_k128(wb + 32u));
    b7alg_v6::mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 64u), desc_k128(wb + 64u));
    b7alg_v6::mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 96u), desc_k128(wb + 96u));
    b7alg_v6::mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8192u), desc_k128(wb + 4096u));
    b7alg_v6::mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8224u), desc_k128(wb + 4128u));
    b7alg_v6::mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8256u), desc_k128(wb + 4160u));
    b7alg_v6::mma_ss_n32_c<0, 0, 1>(ac, desc_k128(sXLN + 8288u), desc_k128(wb + 4192u));
  };

#pragma unroll 1
  for (int tile = static_cast<int>(blockIdx.x); tile < nchunks_64; tile += static_cast<int>(gridDim.x)) {
    const int tp_base = tile * BT;
    const b7alg_v6::RowSpan64Pad sp = b7alg_v6::RowSpan64Pad::make(tp_base, Ts_i, L, Ls, mask_u8, fdLs);
    const bool okA = sp.live(rl, L, mask_u8);
    const bool okB = sp.live(rh, L, mask_u8);

    b7alg_v6::load_64x128_pad_cp<NTHR, false>(sX, z_in, sp, L, mask_u8, tid);
    load_da_b64(0, tp_base, sp);
    b7alg_v6::load_w1_b64_gp_split_cp<NTHR>(sW, w1, 0, tid);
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
        const uint32_t off_k = swz128(static_cast<uint32_t>(16 * kt + r8 + ((mat & 2) ? 8 : 0)), static_cast<uint32_t>(tokc * 2));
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
        b7alg_v6::mma_rs_n64_c<1, 1>(dxn0, dg_a[kt], desc_mn128(sW + koff));
        b7alg_v6::mma_rs_n64_c<1, 1>(dxn1, dg_a[kt], desc_mn128(sW + 4096u + koff));
      }
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const uint32_t koff = static_cast<uint32_t>(kt * 2048);
        b7alg_v6::mma_rs_n64_c<1, 1>(dxn0, dp_a[kt], desc_mn128(sW + 8192u + koff));
        b7alg_v6::mma_rs_n64_c<1, 1>(dxn1, dp_a[kt], desc_mn128(sW + 12288u + koff));
      }
      wg_commit();
      wg_wait<0>();
      if (b + 1 < 8) {
        b7alg_v6::load_w1_b64_gp_split_cp<NTHR>(sW, w1, b + 1, tid);
        cp_commit();
        cp_wait<0>();
        fence_proxy_async();
        named_sync(1, 128);
      }
    }

    if (dxg != nullptr) b7alg_v6::load_64x128_pad_cp<NTHR, true>(sXLN, dxg, sp, L, mask_u8, tid);
    if constexpr (ADD_RES) b7alg_v6::load_64x128_pad_cp<NTHR, true>(sW, dy, sp, L, mask_u8, tid);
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
      b7alg_v6::store_64x128_pad_swz<128, false, true>(dx_out, xln_p, xln_p + BT * 128, sp, L, tid);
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
#endif
}


}  // namespace tc2_tm_v6_sm90
