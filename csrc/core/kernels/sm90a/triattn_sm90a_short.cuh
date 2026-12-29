// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Compact Hopper sm_90a short-L TriangleAttention (C=128, H=4, D=32, L in [64, 256], L % 8 == 0).
// Eliminates the L=192->200 (+49.4%) cliff by:
//   1. Exact unpadded S_c = L storage across Q/K/V/G/O/sbias/LSE/delta/dbias/slab_ws
//      (saves 22% on pair tensors and 39% on dbias/slabs at L=200 vs S_pad=256).
//   2. Native BM=64, BN=64 WGMMA+TMA core for full 64-row interior tiles with tail-K
//      WGMMA narrowing (m64n8/n16/n32) and PV step skipping.
//   3. Compact mma.sync.m16n8k16 fringe kernels when 0 < L % 64 <= 32 (zero 64-row waste).
//   4. Exact 0-ULP T15 keep_u8 fused dropout (IEEE fdiv_rn by keep_rate_bf16) in fwd tail & bwd gate,
//      plus save_for_bwd=false (rec0 nosave) skipping LSE writes.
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

namespace tc2::sm90a_short::ta {

using bf = __nv_bfloat16;

constexpr int C = 128;
constexpr int NH = 4;
constexpr int D = 32;
constexpr float kScale = 0.17677669529663689f;    // 1 / sqrt(32)
constexpr float kInvScale = 5.656854249492381f;   // sqrt(32)
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kTau = 8.f;

// ---------------------------------------------------------------------------
// Thread-safe driver entry point & per-device dynamic SMEM / SM count helpers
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
    const uint64_t (&dims)[R], const uint64_t (&strides_el)[R - 1],
    const uint32_t (&box)[R], CUtensorMapSwizzle sw, const char* what,
    CUtensorMapDataType dt = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, int esize = 2) {
  alignas(64) CUtensorMap m{};
  uint64_t gstride[R > 1 ? R - 1 : 1];
  for (int i = 0; i < R - 1; ++i) gstride[i] = strides_el[i] * static_cast<uint64_t>(esize);
  uint32_t estride[R];
  uint64_t gdim[R];
  uint32_t bdim[R];
  for (int i = 0; i < R; ++i) {
    estride[i] = 1;
    gdim[i] = dims[i];
    bdim[i] = box[i];
  }
  auto fn = tma_encoder();
  if (!fn) {
    fprintf(stderr, "sm90a_short ta: cuTensorMapEncodeTiled unavailable (%s)\n", what);
    return false;
  }
  CUresult r = fn(
      &m, dt, R, const_cast<void*>(base), gdim, gstride, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "sm90a_short ta: cuTensorMapEncodeTiled(%s) failed: %d\n", what, static_cast<int>(r));
    return false;
  }
  *out = m;
  return true;
}

// ---------------------------------------------------------------------------
// Minimal self-contained sm_90a PTX helpers (mbarrier, TMA, wgmma, mma.sync)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t sa(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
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
__device__ __forceinline__ void wait(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "WT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WT_%=;\n}\n"
      :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void named_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void prefetch_map(const void* m) {
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory");
}
__device__ __forceinline__ void load_2d(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void load_3d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void reduce_add_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void reduce_add_4d(
    const void* map, uint32_t src, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void load_4d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void load_1d_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void store_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void store_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void store_4d(
    const void* map, uint32_t src, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void reduce_add_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group "
      "[%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void bulk_wait_read() {
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void bulk_wait() {
  asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(N) : "memory");
}

template <int N> __device__ __forceinline__ void reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
}
template <int N> __device__ __forceinline__ void reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> __device__ __forceinline__ void fence_regs(uint32_t (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i]) :: "memory");
}

__device__ __forceinline__ uint64_t gdesc(
    uint32_t saddr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint32_t layout) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3FFFu);
  d |= static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_k64(uint32_t saddr) { return gdesc(saddr, 16, 512, 2); }
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16, 1024, 1); }
__device__ __forceinline__ uint64_t desc_mn64(uint32_t saddr, uint32_t mn_block_bytes) {
  return gdesc(saddr, mn_block_bytes, 512, 2);
}
__device__ __forceinline__ uint64_t desc_mn128(uint32_t saddr, uint32_t mn_block_bytes) {
  return gdesc(saddr, mn_block_bytes, 1024, 1);
}

#define TA_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define TA_D16(b) TA_D8(b), TA_D8(b+8)
#define TA_D32(b) TA_D16(b), TA_D16(b+16)
#define TA_D64(b) TA_D32(b), TA_D32(b+32)
#define TA_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define TA_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define TA_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128(float (&d)[64], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " TA_L64 ", %64, %65, p, 1, 1, %67, %68;\n}\n"
      : TA_D64(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " TA_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : TA_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " TA_L32 ", {%32,%33,%34,%35}, %36, p, 1, 1, %38;\n}\n"
      : TA_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n40(float (&d)[20], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, "
      "{%20,%21,%22,%23}, %24, p, 1, 1, %26;\n}\n"
      : TA_D16(0), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n32(float (&d)[16], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " TA_L16 ", {%16,%17,%18,%19}, %20, p, 1, 1, %22;\n}\n"
      : TA_D16(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n16(float (&d)[8], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, "
      "{%8,%9,%10,%11}, %12, p, 1, 1, %14;\n}\n"
      : TA_D8(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
__device__ __forceinline__ void mma_rs_n8(float (&d)[4], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d));
}

// Warp-level m16n8k16 for compact fringe tail kernels.
__device__ __forceinline__ void mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldsm_x4(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t saddr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(saddr) : "memory");
}
__device__ __forceinline__ void stsm_x4(
    uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(saddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ float2 lds64f(uint32_t saddr) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(saddr) : "memory");
  return v;
}
__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sigmoid_t(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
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
  return __bfloat162float(__float2bfloat16_rn(x));
}
// Exact 0-ULP T15 keep_u8 dropout matching JAX prng_pack.py: (keep_bf * x_bf) / keep_rate_bf16.
// Verified 0 ULP diffs across 13.9M finite BF16 (x, kr) pairs by precomputing inv_kr = fdiv_rn(1, kr) once.
__device__ __forceinline__ float apply_drop_f32(float x_bf_val, uint8_t keep, float inv_kr) {
  return keep ? bf16_rn(x_bf_val * inv_kr) : 0.f;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ uint4 quad_transpose(const uint32_t (&in)[4], int lane) {
  const int t4 = lane & 3;
  uint32_t outw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int sidx = (t4 - k) & 3, didx = (t4 + k) & 3;
    uint32_t send = in[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) send = sidx == i ? in[i] : send;
    const uint32_t recv = __shfl_sync(0xffffffffu, send, (lane & ~3) | didx);
#pragma unroll
    for (int i = 0; i < 4; ++i) if (didx == i) outw[i] = recv;
  }
  return make_uint4(outw[0], outw[1], outw[2], outw[3]);
}
__device__ __forceinline__ uint4 quad_transpose_m(const uint32_t (&in)[4], int lane) {
  const int t4 = lane & 3;
  uint32_t outw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int sidx = (t4 - k) & 3, didx = (t4 + k) & 3;
    uint32_t send = in[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) send = sidx == i ? in[i] : send;
    const uint32_t recv = __shfl_sync(0xfu << (lane & ~3), send, (lane & ~3) | didx);
#pragma unroll
    for (int i = 0; i < 4; ++i) if (didx == i) outw[i] = recv;
  }
  return make_uint4(outw[0], outw[1], outw[2], outw[3]);
}

// ---------------------------------------------------------------------------
// 1. Compact WGMMA Front (handles full 64-row chunks jb in [0, JB_USED)).
//    Stores exact unpadded [B, L, L, 128] Q/K/V/G and [B, 4, L, L] sbias.
// ---------------------------------------------------------------------------
namespace fr {
constexpr int BM = 128, NX = 2;
constexpr int XT = BM * C;
constexpr int WT = 4 * C * C;
constexpr int WBT = 16 * C;
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + (WT + WBT + NX * XT) * 2 + 2 * C * 4 + 256;
static_assert(SMEM <= 232448, "smem fr");
}  // namespace fr

__global__ void __launch_bounds__(fr::THREADS, 1) ta_short_front_wgmma(
    int L, int jb_used, int nchunks, int ntiles, float eps, float inv_scale, int tr,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap wbmap,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap gmap,
    bf* __restrict__ BIAS,
    const int* __restrict__ ANY_LIVE) {
  using namespace fr;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sW = sa(smb), sWb = sW + WT * 2, sX = sWb + WBT * 2, sGB = sX + NX * XT * 2, bar0 = sGB + 2 * C * 4;
  float* gb = reinterpret_cast<float*>(smb + (sGB - sW));
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8 + 8 * s; };
  auto xe = [&](int s) { return bar0 + 8 + 8 * (NX + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid < 2 * C) gb[tid] = tid < C ? LNW[tid] : LNB[tid - C];
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&xmap); prefetch_map(&wmap); prefetch_map(&wbmap);
      expect_tx(wf, (WT + WBT) * 2);
      for (int kh = 0; kh < 2; ++kh) {
        for (int nb = 0; nb < 2; ++nb) load_2d(&wmap, sW + (kh * 4 * C + nb * 256) * 128, wf, kh * 64, nb * 256);
        load_2d(&wbmap, sWb + kh * 16 * 128, wf, kh * 64, 0);
      }
      int st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        wait(xe(st), ph ^ 1);
        expect_tx(xf(st), XT * 2);
        for (int k = 0; k < 2; ++k) {
          const int cid = min(2 * t + k, nchunks - 1);
          const int bi_c = cid / jb_used, j0 = (cid - bi_c * jb_used) * 64;
          const int b_c = bi_c / L, i_c = bi_c - b_c * L;
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t dst = sX + (st * XT + kh * BM * 64 + k * 64 * 64) * 2;
            if (tr) load_4d(&xmap, dst, xf(st), kh * 64, j0, i_c, b_c);
            else load_3d(&xmap, dst, xf(st), kh * 64, j0, bi_c);
          }
        }
        if (++st == NX) { st = 0; ph ^= 1; }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  wait(wf, 0);
  int st = 0, ph = 0;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    wait(xf(st), ph);
    const uint32_t xs = sX + st * XT * 2;
    auto chunk = [&](int c16) { return xs + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4); };
    uint32_t xa[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) ldsm_x4(chunk(2 * kb + lcol8), xa[kb]);
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
      s0 += (a.x + a.y) + (b.x + b.y);
      s1 += (c.x + c.y) + (d.x + d.y);
    }
    const float mu0 = quad_sum(s0) * (1.f / C), mu1 = quad_sum(s1) * (1.f / C);
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float2 a = bf2f(xa[kb][0]), b = bf2f(xa[kb][2]), c = bf2f(xa[kb][1]), d = bf2f(xa[kb][3]);
      v0 += (a.x - mu0) * (a.x - mu0) + (a.y - mu0) * (a.y - mu0) + (b.x - mu0) * (b.x - mu0) + (b.y - mu0) * (b.y - mu0);
      v1 += (c.x - mu1) * (c.x - mu1) + (c.y - mu1) * (c.y - mu1) + (d.x - mu1) * (d.x - mu1) + (d.y - mu1) * (d.y - mu1);
    }
    const float r0 = rsqrtf(quad_sum(v0) * (1.f / C) + eps), r1 = rsqrtf(quad_sum(v1) * (1.f / C) + eps);
    const int cid_w = 2 * t + w;
    const bool valid_w = (cid_w < nchunks);
    const int c_cl = valid_w ? cid_w : (nchunks - 1);
    const int bi_c = c_cl / jb_used, j0_c = (c_cl - bi_c * jb_used) * 64;
    const int b_c = bi_c / L, i_c = bi_c - b_c * L;
    const int ja_c = j0_c + 16 * wi + g8, jb_c = ja_c + 8;
    const bool mi_ok = (MASK == nullptr) || (MASK[b_c * L + i_c] != 0);
    const bool live0 = valid_w && ja_c < L && mi_ok && ((MASK == nullptr) || (MASK[b_c * L + ja_c] != 0));
    const bool live1 = valid_w && jb_c < L && mi_ok && ((MASK == nullptr) || (MASK[b_c * L + jb_c] != 0));
    uint32_t ya[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int k = 16 * kb + 8 * hf + 2 * t4;
        const float2 gm = *reinterpret_cast<const float2*>(gb + k);
        const float2 bt = *reinterpret_cast<const float2*>(gb + C + k);
        const float2 a = bf2f(xa[kb][2 * hf]), c = bf2f(xa[kb][2 * hf + 1]);
        ya[kb][2 * hf] = live0 ? pack2(fmaf((a.x - mu0) * r0, gm.x, bt.x), fmaf((a.y - mu0) * r0, gm.y, bt.y)) : 0u;
        ya[kb][2 * hf + 1] = live1 ? pack2(fmaf((c.x - mu1) * r1, gm.x, bt.x), fmaf((c.y - mu1) * r1, gm.y, bt.y)) : 0u;
      }
    }
    const CUtensorMap* omaps[4] = {&qmap, &kmap, &vmap, &gmap};
    float accs[2][64];
    auto issue = [&](float (&acc)[64], int c) {
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n128<0>(acc, ya[kb], desc_k128(sW + ((kb >> 2) * 4 * C + c * C) * 128 + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
    };
    issue(accs[0], 0);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float (&acc)[64] = accs[c & 1];
      if (c + 1 < 4) { issue(accs[(c + 1) & 1], c + 1); wg_wait<1>(); } else wg_wait<0>();
      fence_regs(acc);
      if (c > 0) {
        if (T == 0) bulk_wait_read<0>();
        named_sync(3 + w, 128);
      }
#pragma unroll
      for (int i2 = 0; i2 < 8; ++i2)
        stsm_x4(chunk(2 * i2 + lcol8),
                pack2(acc[8 * i2], acc[8 * i2 + 1]), pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]),
                pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]));
      fence_proxy_async();
      named_sync(3 + w, 128);
      if (T == 0 && valid_w) {
        for (int kh = 0; kh < 2; ++kh) store_3d(omaps[c], xs + kh * BM * 128 + 64 * w * 128, kh * 64, j0_c, bi_c);
        bulk_commit();
      }
    }
    {
      float acc[8];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n16<0>(acc, ya[kb], desc_k128(sWb + (kb >> 2) * 16 * 128 + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      if (t4 < 2 && valid_w) {
        const bool all_dead = (ANY_LIVE != nullptr && *ANY_LIVE == 0);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int j = hf ? jb_c : ja_c;
          if (j < L) {
            const bool keep = (MASK == nullptr) || (MASK[b_c * L + j] != 0) || (j == 0 && all_dead);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int h = 2 * t4 + e;
              const float val = keep ? acc[2 * hf + e] * inv_scale : -INFINITY;
              BIAS[(static_cast<long>(b_c * NH + h) * L + i_c) * L + j] = __float2bfloat16_rn(val);
            }
          }
        }
      }
    }
    if (T == 0 && valid_w) bulk_wait_read<0>();
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(st));
    if (++st == NX) { st = 0; ph ^= 1; }
  }
}

// ---------------------------------------------------------------------------
// 1b. Compact Fringe Front (handles j in [j_start, L), 16 tokens per warp via mma.sync).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) ta_short_front_tail(
    int B, int L, int j_start, float eps, float inv_scale, int tr,
    const bf* __restrict__ X, const bf* __restrict__ W4, const bf* __restrict__ WB16,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK, const int* __restrict__ ANY_LIVE,
    bf* __restrict__ Q, bf* __restrict__ K, bf* __restrict__ V, bf* __restrict__ G,
    bf* __restrict__ BIAS) {
  const int j_len = L - j_start;
  const int total_rows = B * L * j_len;
  const int row_base = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16;
  if (row_base >= total_rows) return;
  const int lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
  // Load 16 normalized rows into 8 k16 A-fragments [8][4].
  uint32_t ya[8][4];
  bool rlive[2] = {false, false};
  int b_r[2] = {0, 0}, i_r[2] = {0, 0}, j_r[2] = {0, 0};
  float s[2] = {0.f, 0.f}, v[2] = {0.f, 0.f};
  uint32_t xa[8][4];
  const bool all_dead = (ANY_LIVE != nullptr && *ANY_LIVE == 0);
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int rr = row_base + g8 + 8 * hf;
    if (rr < total_rows) {
      const int jl = rr % j_len;
      const int bi = rr / j_len;
      const int b = bi / L, i = bi - b * L, j = j_start + jl;
      b_r[hf] = b; i_r[hf] = i; j_r[hf] = j;
      rlive[hf] = (MASK == nullptr) || (MASK[b * L + i] != 0 && MASK[b * L + j] != 0);
      const long xidx = (static_cast<long>(b) * L + (tr ? j : i)) * L + (tr ? i : j);
      const bf* xp = X + xidx * C;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(xp + 16 * kb + 2 * t4);
        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(xp + 16 * kb + 8 + 2 * t4);
        xa[kb][hf] = u0;
        xa[kb][2 + hf] = u1;
        const float2 a0 = bf2f(u0), a1 = bf2f(u1);
        s[hf] += (a0.x + a0.y) + (a1.x + a1.y);
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) { xa[kb][hf] = 0u; xa[kb][2 + hf] = 0u; }
    }
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const float mu = quad_sum(s[hf]) * (1.f / C);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float2 a0 = bf2f(xa[kb][hf]), a1 = bf2f(xa[kb][2 + hf]);
      v[hf] += (a0.x - mu) * (a0.x - mu) + (a0.y - mu) * (a0.y - mu) +
               (a1.x - mu) * (a1.x - mu) + (a1.y - mu) * (a1.y - mu);
    }
    const float rs = rsqrtf(quad_sum(v[hf]) * (1.f / C) + eps);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int k0 = 16 * kb + 2 * t4;
      const float2 gm0 = __ldg(reinterpret_cast<const float2*>(LNW + k0));
      const float2 bt0 = __ldg(reinterpret_cast<const float2*>(LNB + k0));
      const float2 gm1 = __ldg(reinterpret_cast<const float2*>(LNW + k0 + 8));
      const float2 bt1 = __ldg(reinterpret_cast<const float2*>(LNB + k0 + 8));
      const float2 a0 = bf2f(xa[kb][hf]), a1 = bf2f(xa[kb][2 + hf]);
      ya[kb][hf] = rlive[hf] ? pack2(fmaf((a0.x - mu) * rs, gm0.x, bt0.x), fmaf((a0.y - mu) * rs, gm0.y, bt0.y)) : 0u;
      ya[kb][2 + hf] = rlive[hf] ? pack2(fmaf((a1.x - mu) * rs, gm1.x, bt1.x), fmaf((a1.y - mu) * rs, gm1.y, bt1.y)) : 0u;
    }
  }
  bf* outs[4] = {Q, K, V, G};
  // Compute Q/K/V/G outputs (each 128 cols = 16 n8 blocks) in 4-block (32-col) groups for coalesced uint4 writes.
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const bf* wm = W4 + static_cast<long>(m) * C * C;
#pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
      float acc[4][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int k0 = 16 * kb + 2 * t4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int n = 32 * ng + 8 * q + g8;
          const bf* wp = wm + static_cast<long>(n) * C + k0;
          uint32_t bfrag[2];
          bfrag[0] = *reinterpret_cast<const uint32_t*>(wp);
          bfrag[1] = *reinterpret_cast<const uint32_t*>(wp + 8);
          mma_m16n8k16(acc[q], ya[kb], bfrag);
        }
      }
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        uint32_t pk[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) pk[q] = pack2(acc[q][2 * hf], acc[q][2 * hf + 1]);
        const uint4 out4 = quad_transpose(pk, lane);
        const int rr = row_base + g8 + 8 * hf;
        if (rr < total_rows) {
          const long oidx = (static_cast<long>(b_r[hf]) * L + i_r[hf]) * L + j_r[hf];
          *reinterpret_cast<uint4*>(outs[m] + oidx * C + 32 * ng + 8 * t4) = out4;
        }
      }
    }
  }
  // Bias [4 heads] using single n8 MMA tile (rows 0..3 of WB16).
  {
    float bacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int k0 = 16 * kb + 2 * t4;
      const bf* wp = WB16 + static_cast<long>(g8) * C + k0;
      uint32_t bfrag[2];
      bfrag[0] = *reinterpret_cast<const uint32_t*>(wp);
      bfrag[1] = *reinterpret_cast<const uint32_t*>(wp + 8);
      mma_m16n8k16(bacc, ya[kb], bfrag);
    }
    if (t4 < 2) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int rr = row_base + g8 + 8 * hf;
        if (rr < total_rows) {
          const int b = b_r[hf], i = i_r[hf], j = j_r[hf];
          const bool keep = (MASK == nullptr) || (MASK[b * L + j] != 0) || (j == 0 && all_dead);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 2 * t4 + e;
            const float val = keep ? bacc[2 * hf + e] * inv_scale : -INFINITY;
            BIAS[(static_cast<long>(b * NH + h) * L + i) * L + j] = __float2bfloat16_rn(val);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Compact BM=64, BN=64 WGMMA+TMA Forward Core with Exact Tail-K Narrowing.
//    Works on unpadded S_c = L (L % 8 == 0). Handles qt in [0, QT_USED).
// ---------------------------------------------------------------------------
namespace f64 {
constexpr int BM = 64, BN = 64, R = 2, NKV = 3, NB = 2;
constexpr int QT = BM * D, KVT = BN * D, STG = 3 * KVT, BT = BM * BN;
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + NB * BT * 2 + (R * QT + NKV * R * STG) * 2 + 256;
static_assert(SMEM <= 232448, "smem f64");
}  // namespace f64

// TAIL_N: 0 (no tail), 8, 16, 32, or 64 (covers any L % 64 in {0,8,16,24,32,40,48,56}).
template <int TAIL_N, bool SAVE_LSE>
__global__ void __launch_bounds__(f64::THREADS, 1) ta_short_fwd_wgmma64(
    int N, int H, int S, int qt_used, int nk_full, int tail_k, int ntasks, float scl,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,
    bf* __restrict__ OUT,
    float* __restrict__ LSE,
    int* __restrict__ FLAGS) {
  using namespace f64;
  constexpr bool HAS_TAIL = (TAIL_N > 0);
  const int nk_total = nk_full + (HAS_TAIL ? 1 : 0);
  const int NG = (N + R - 1) / R;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sB = sa(smb), sQ = sB + NB * BT * 2, sKV = sQ + R * QT * 2, bar0 = sKV + NKV * R * STG * 2;
  const uint32_t qf = bar0, qe = bar0 + 8;
  auto kvf = [&](int s) { return bar0 + 16 + 8 * s; };
  auto kve = [&](int s) { return bar0 + 16 + 8 * (NKV + s); };
  auto bfu = [&](int s) { return bar0 + 16 + 8 * (2 * NKV + s); };
  auto bem = [&](int s) { return bar0 + 16 + 8 * (2 * NKV + NB + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < NKV * R * (KVT / 2); i += THREADS) {
    const int s = i / (KVT / 2), e = i % (KVT / 2);
    reinterpret_cast<uint32_t*>(smb + (sKV - sB) + (s * STG + 2 * KVT) * 2)[e] = 0x3F803F80u;
  }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sB));
    bar_init(bars, 1); bar_init(bars + 1, 8);
    for (int k = 0; k < NKV; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + NKV + k, 8); }
    for (int k = 0; k < NB; ++k) { bar_init(bars + 2 + 2 * NKV + k, 1); bar_init(bars + 2 + 2 * NKV + NB + k, 8); }
    bar_init_fence();
  }
  fence_proxy_async();
  __syncthreads();
  auto decode = [&](int t, int& b, int& h, int& qt, int& g) {
    qt = t % qt_used; int r = t / qt_used; h = r % H; r /= H; g = r % NG; b = r / NG;
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap);
      int lt = 0, st = 0, kph = 0, bs = 0, bph = 0;
      for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
        int b, h, qt, g; decode(t, b, h, qt, g);
        wait(qe, (lt & 1) ^ 1);
        expect_tx(qf, R * QT * 2);
        for (int r = 0; r < R; ++r) load_2d(&qmap, sQ + r * QT * 2, qf, h * D, row0(b, g * R + r) + qt * BM);
        for (int j = 0; j < nk_total; ++j) {
          wait(bem(bs), bph ^ 1);
          expect_tx(bfu(bs), BT * 2);
          load_3d(&bmap, sB + bs * BT * 2, bfu(bs), j * BN, qt * BM, b * H + h);
          if (++bs == NB) { bs = 0; bph ^= 1; }
          wait(kve(st), kph ^ 1);
          expect_tx(kvf(st), R * 2 * KVT * 2);
          for (int r = 0; r < R; ++r) {
            const int rw = row0(b, g * R + r) + j * BN;
            load_2d(&kmap, sKV + (st * R + r) * STG * 2, kvf(st), h * D, rw);
            load_2d(&vmap, sKV + ((st * R + r) * STG + KVT) * 2, kvf(st), h * D, rw);
          }
          if (++st == NKV) { st = 0; kph ^= 1; }
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  const uint32_t qlane = sQ + w * QT * 2 + lrow * D * 2;
  const uint32_t blane = sB + lrow * 128;
  int gst = 0, gph = 0, bs = 0, bph = 0, xst = 0, bad = 0;
  uint32_t qa[2][4];
  float o[20], m[2] = {-INFINITY, -INFINITY}, s[32];
  uint32_t p[16];

  auto G_full = [&]() {
    wait(bfu(bs), bph);
    const uint32_t btile = blane + bs * BT * 2;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      uint32_t r4[4];
      ldsm_x4(btile + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      s[8 * i2 + 0] = a0.x; s[8 * i2 + 1] = a0.y; s[8 * i2 + 2] = a1.x; s[8 * i2 + 3] = a1.y;
      s[8 * i2 + 4] = a2.x; s[8 * i2 + 5] = a2.y; s[8 * i2 + 6] = a3.x; s[8 * i2 + 7] = a3.y;
    }
    fence_regs(s);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(bem(bs));
    if (++bs == NB) { bs = 0; bph ^= 1; }
    wait(kvf(gst), gph);
    wg_fence();
    const uint32_t kaddr = sKV + (gst * R + w) * STG * 2;
    mma_rs_n64<0>(s, qa[0], desc_k64(kaddr), 1u);
    mma_rs_n64<0>(s, qa[1], desc_k64(kaddr + 32), 1u);
    wg_commit();
    if (++gst == NKV) { gst = 0; gph ^= 1; }
  };
  auto PV_full = [&]() {
    const uint32_t vaddr = sKV + ((xst * R + w) * STG + KVT) * 2;
#pragma unroll
    for (int kk = 0; kk < BN / 16; ++kk) {
      const uint32_t a[4] = {p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3]};
      mma_rs_n40<1>(o, a, desc_mn64(vaddr + kk * 1024, KVT * 2), 1u);
    }
    wg_commit();
  };
  auto release = [&]() {
    __syncwarp();
    if (lane == 0) arrive(kve(xst));
    if (++xst == NKV) xst = 0;
  };
  auto X_step = [&](bool wait_pv, int valid_cols) {
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = 8 * i + 2 * t4;
      const float s0 = (c0 < valid_cols) ? s[4 * i + 0] : -INFINITY;
      const float s1 = (c0 + 1 < valid_cols) ? s[4 * i + 1] : -INFINITY;
      const float s2 = (c0 < valid_cols) ? s[4 * i + 2] : -INFINITY;
      const float s3 = (c0 + 1 < valid_cols) ? s[4 * i + 3] : -INFINITY;
      m0 = fmaxf(m0, fmaxf(s0, s1));
      m1 = fmaxf(m1, fmaxf(s2, s3));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    m0 *= scl; m1 *= scl;
    const bool u0 = m0 > m[0] + kTau, u1 = m1 > m[1] + kTau;
    const float n0 = u0 ? m0 : m[0], n1 = u1 ? m1 : m[1];
    const float f0 = u0 ? ex2f(m[0] - n0) : 1.f, f1 = u1 ? ex2f(m[1] - n1) : 1.f;
    const float nm0 = n0 > -INFINITY ? -n0 : 0.f, nm1 = n1 > -INFINITY ? -n1 : 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = 8 * i + 2 * t4;
      const bool ok0 = (c0 < valid_cols), ok1 = (c0 + 1 < valid_cols);
      s[4 * i + 0] = ok0 ? ex2f(fmaf(s[4 * i + 0], scl, nm0)) : 0.f;
      s[4 * i + 1] = ok1 ? ex2f(fmaf(s[4 * i + 1], scl, nm0)) : 0.f;
      s[4 * i + 2] = ok0 ? ex2f(fmaf(s[4 * i + 2], scl, nm1)) : 0.f;
      s[4 * i + 3] = ok1 ? ex2f(fmaf(s[4 * i + 3], scl, nm1)) : 0.f;
    }
    if (wait_pv) {
      wg_wait<0>();
      fence_regs(o);
      release();
    }
    if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        o[4 * i] *= f0; o[4 * i + 1] *= f0; o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
      }
      m[0] = n0; m[1] = n1;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[2 * i] = pack2(s[4 * i], s[4 * i + 1]);
      p[2 * i + 1] = pack2(s[4 * i + 2], s[4 * i + 3]);
    }
  };

  int lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += static_cast<int>(gridDim.x), ++lt) {
    int b, h, qt, g; decode(t, b, h, qt, g);
    wait(qf, lt & 1);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      ldsm_x4(qlane + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), qa[ks]);
    fence_regs(qa[0]); fence_regs(qa[1]);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(qe);
#pragma unroll
    for (int i = 0; i < 20; ++i) o[i] = 0.f;
    m[0] = m[1] = -INFINITY;

    if (nk_full > 0) {
      G_full();
      wg_wait<0>();
      fence_regs(s);
      X_step(false, BN);
      for (int j = 1; j < nk_full; ++j) {
        G_full();
        PV_full();
        wg_wait<1>();
        fence_regs(s);
        X_step(true, BN);
      }
    }

    if constexpr (HAS_TAIL) {
      // Narrow tail-K tile: only TAIL_N columns in QK^T and ceil(TAIL_N/16) PV steps!
      wait(bfu(bs), bph);
      const uint32_t btile = blane + bs * BT * 2;
      constexpr int NI2 = (TAIL_N + 15) / 16;
      float st[TAIL_N / 2];
#pragma unroll
      for (int i2 = 0; i2 < NI2; ++i2) {
        uint32_t r4[4];
        ldsm_x4(btile + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
        const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
        st[8 * i2 + 0] = a0.x; st[8 * i2 + 1] = a0.y; st[8 * i2 + 2] = a1.x; st[8 * i2 + 3] = a1.y;
        if constexpr (TAIL_N > 8) {
          st[8 * i2 + 4] = a2.x; st[8 * i2 + 5] = a2.y; st[8 * i2 + 6] = a3.x; st[8 * i2 + 7] = a3.y;
        }
      }
      fence_regs(st);
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(bem(bs));
      if (++bs == NB) { bs = 0; bph ^= 1; }
      wait(kvf(gst), gph);
      wg_fence();
      const uint32_t kaddr = sKV + (gst * R + w) * STG * 2;
      if constexpr (TAIL_N == 8) {
        float t4d[4] = {st[0], st[1], st[2], st[3]};
        mma_rs_n8(t4d, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n8(t4d, qa[1], desc_k64(kaddr + 32), 1u);
        wg_commit();
        for (int i = 0; i < 4; ++i) st[i] = t4d[i];
      } else if constexpr (TAIL_N == 16) {
        float t8d[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) t8d[i] = st[i];
        mma_rs_n16<0>(t8d, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n16<0>(t8d, qa[1], desc_k64(kaddr + 32), 1u);
        wg_commit();
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = t8d[i];
      } else if constexpr (TAIL_N == 32) {
        float t16d[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) t16d[i] = st[i];
        mma_rs_n32<0>(t16d, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n32<0>(t16d, qa[1], desc_k64(kaddr + 32), 1u);
        wg_commit();
#pragma unroll
        for (int i = 0; i < 16; ++i) st[i] = t16d[i];
      } else {
        float t32d[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) t32d[i] = st[i];
        mma_rs_n64<0>(t32d, qa[0], desc_k64(kaddr), 1u);
        mma_rs_n64<0>(t32d, qa[1], desc_k64(kaddr + 32), 1u);
        wg_commit();
#pragma unroll
        for (int i = 0; i < 32; ++i) st[i] = t32d[i];
      }
      if (++gst == NKV) { gst = 0; gph ^= 1; }
      if (nk_full > 0) {
        PV_full();
        wg_wait<1>();
      } else {
        wg_wait<0>();
      }
      fence_regs(st);
      // Softmax over tail_k valid columns.
      float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        if (c0 < tail_k) { m0 = fmaxf(m0, st[4 * i + 0]); m1 = fmaxf(m1, st[4 * i + 2]); }
        if (c0 + 1 < tail_k) { m0 = fmaxf(m0, st[4 * i + 1]); m1 = fmaxf(m1, st[4 * i + 3]); }
      }
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
      m0 *= scl; m1 *= scl;
      const bool u0 = m0 > m[0] + kTau, u1 = m1 > m[1] + kTau;
      const float n0 = u0 ? m0 : m[0], n1 = u1 ? m1 : m[1];
      const float f0 = u0 ? ex2f(m[0] - n0) : 1.f, f1 = u1 ? ex2f(m[1] - n1) : 1.f;
      const float nm0 = n0 > -INFINITY ? -n0 : 0.f, nm1 = n1 > -INFINITY ? -n1 : 0.f;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        st[4 * i + 0] = (c0 < tail_k) ? ex2f(fmaf(st[4 * i + 0], scl, nm0)) : 0.f;
        st[4 * i + 1] = (c0 + 1 < tail_k) ? ex2f(fmaf(st[4 * i + 1], scl, nm0)) : 0.f;
        st[4 * i + 2] = (c0 < tail_k) ? ex2f(fmaf(st[4 * i + 2], scl, nm1)) : 0.f;
        st[4 * i + 3] = (c0 + 1 < tail_k) ? ex2f(fmaf(st[4 * i + 3], scl, nm1)) : 0.f;
      }
      if (nk_full > 0) {
        wg_wait<0>();
        fence_regs(o);
        release();
      }
      if (__any_sync(0xffffffffu, u0 | u1)) {
#pragma unroll
        for (int i = 0; i < 5; ++i) {
          o[4 * i] *= f0; o[4 * i + 1] *= f0; o[4 * i + 2] *= f1; o[4 * i + 3] *= f1;
        }
        m[0] = n0; m[1] = n1;
      }
      // Pack tail P into p[] (zeroing upper 8 cols when TAIL_N == 8).
      constexpr int PV_STEPS = (TAIL_N + 15) / 16;
      uint32_t pt[PV_STEPS * 4];
#pragma unroll
      for (int i = 0; i < PV_STEPS * 4; ++i) pt[i] = 0u;
#pragma unroll
      for (int i = 0; i < TAIL_N / 8; ++i) {
        pt[2 * i + 0] = pack2(st[4 * i + 0], st[4 * i + 1]);
        pt[2 * i + 1] = pack2(st[4 * i + 2], st[4 * i + 3]);
      }
      wg_fence();
      const uint32_t vaddr = sKV + ((xst * R + w) * STG + KVT) * 2;
#pragma unroll
      for (int kk = 0; kk < PV_STEPS; ++kk) {
        const uint32_t a[4] = {pt[4 * kk], pt[4 * kk + 1], pt[4 * kk + 2], pt[4 * kk + 3]};
        mma_rs_n40<1>(o, a, desc_mn64(vaddr + kk * 1024, KVT * 2), 1u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(o);
      release();
    } else {
      wg_fence();
      PV_full();
      wg_wait<0>();
      fence_regs(o);
      release();
    }

    const int n = g * R + w;
    if (n >= N) continue;
    const float l0 = o[16], l1 = o[18];
    const int q0 = qt * BM + 16 * wi + g8;
    const bool v0 = (q0 < S), v1 = (q0 + 8 < S);
    if (v0) bad |= !(l0 > 0.f) || !(l0 < 3.0e38f);
    if (v1) bad |= !(l1 > 0.f) || !(l1 < 3.0e38f);
    const float inv0 = (v0 && l0 > 0.f) ? 1.f / l0 : 0.f;
    const float inv1 = (v1 && l1 > 0.f) ? 1.f / l1 : 0.f;
    if constexpr (SAVE_LSE) {
      if (LSE != nullptr && t4 == 0) {
        float* lp = LSE + (static_cast<size_t>(b * N + n) * H + h) * S + q0;
        if (v0) lp[0] = (m[0] > -INFINITY ? m[0] : 0.f) + __log2f(l0);
        if (v1) lp[8] = (m[1] > -INFINITY ? m[1] : 0.f) + __log2f(l1);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const bool vv = half ? v1 : v0;
      if (!vv) continue;
      const float inv = half ? inv1 : inv0;
      uint32_t in[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        in[i] = pack2(o[4 * i + 2 * half] * inv, o[4 * i + 2 * half + 1] * inv);
      const uint4 out4 = quad_transpose_m(in, lane);
      const size_t orow = static_cast<size_t>(row0(b, n)) + q0 + 8 * half;
      *reinterpret_cast<uint4*>(OUT + orow * (H * D) + h * D + 8 * t4) = out4;
    }
  }
  if (bad) atomicAdd(FLAGS, 1);
}

// ---------------------------------------------------------------------------
// 2b. Compact Fringe Forward Attention Core (q in [q_start, L), 1 warp per (b,n,h,8q)).
// ---------------------------------------------------------------------------
template <bool SAVE_LSE>
__global__ void __launch_bounds__(128) ta_short_fwd_qtail(
    int B, int N, int H, int L, int q_start, float scl,
    const bf* __restrict__ Q, const bf* __restrict__ K, const bf* __restrict__ V,
    const bf* __restrict__ SBIAS, bf* __restrict__ OUT, float* __restrict__ LSE) {
  const int q_len = L - q_start;
  const int q_blks = (q_len + 7) >> 3;
  const int total_warps = B * N * H * q_blks;
  const int wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (wid >= total_warps) return;
  const int lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
  const int qb = wid % q_blks;
  int r = wid / q_blks;
  const int h = r % H; r /= H;
  const int n = r % N; r /= N;
  const int b = r;
  const int qr = q_start + qb * 8 + g8;
  const bool q_live = (qr < L);
  const int ld = H * D;
  const long row_base = static_cast<long>(b * N + n) * L;
  // Load 8-row Q fragment into m16n8k16 A-layout (rows 0..7 only, rows 8..15 zero).
  uint32_t qa[2][4];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    if (q_live) {
      const bf* qp = Q + (row_base + qr) * ld + h * D + 16 * kb + 2 * t4;
      qa[kb][0] = *reinterpret_cast<const uint32_t*>(qp);
      qa[kb][2] = *reinterpret_cast<const uint32_t*>(qp + 8);
    } else {
      qa[kb][0] = 0u; qa[kb][2] = 0u;
    }
    qa[kb][1] = 0u; qa[kb][3] = 0u;
  }
  const bf* b_row = q_live ? (SBIAS + (static_cast<long>(b * H + h) * L + qr) * L) : nullptr;
  float o[4][4];
#pragma unroll
  for (int d8 = 0; d8 < 4; ++d8) o[d8][0] = o[d8][1] = o[d8][2] = o[d8][3] = 0.f;
  float m_row = -INFINITY, l_row = 0.f;
  // Stream 8 keys per step: m16n8k16 directly matches 8 keys x 32 dims!
  for (int k0 = 0; k0 < L; k0 += 8) {
    const int kcol = k0 + 2 * t4;
    float s[4] = {-INFINITY, -INFINITY, 0.f, 0.f};
    if (q_live) {
      if (kcol < L) s[0] = __bfloat162float(b_row[kcol]);
      if (kcol + 1 < L) s[1] = __bfloat162float(b_row[kcol + 1]);
    }
    const int kk = k0 + g8;
    uint32_t kfrag[2][2];
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      if (kk < L) {
        const bf* kp = K + (row_base + kk) * ld + h * D + 16 * kb + 2 * t4;
        kfrag[kb][0] = *reinterpret_cast<const uint32_t*>(kp);
        kfrag[kb][1] = *reinterpret_cast<const uint32_t*>(kp + 8);
      } else {
        kfrag[kb][0] = 0u; kfrag[kb][1] = 0u;
      }
      mma_m16n8k16(s, qa[kb], kfrag[kb]);
    }
    float smax = fmaxf((kcol < L) ? s[0] : -INFINITY, (kcol + 1 < L) ? s[1] : -INFINITY);
    smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, 1));
    smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, 2));
    smax *= scl;
    const float mn = fmaxf(m_row, smax);
    const float alpha = (m_row > -INFINITY) ? ex2f(m_row - mn) : 0.f;
    const float nm = (mn > -INFINITY) ? -mn : 0.f;
    const float p0 = (kcol < L) ? ex2f(fmaf(s[0], scl, nm)) : 0.f;
    const float p1 = (kcol + 1 < L) ? ex2f(fmaf(s[1], scl, nm)) : 0.f;
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) {
      o[d8][0] *= alpha; o[d8][1] *= alpha;
    }
    l_row = l_row * alpha + quad_sum(p0 + p1);
    m_row = mn;
    // PV: P [16, 8] (only 8 keys => k16 split across lanes!) via exact register accumulate.
    // Pack P[0..7] into float per lane via shuffles or direct m16n8k16 with zero-padded second half.
    uint32_t pa[4] = {pack2(p0, p1), 0u, 0u, 0u};
    // Actually mma_m16n8k16 needs k=0..15 with lane t4 holding k=2*t4,2*t4+1 in a[0] and k=8+2*t4 in a[2]
    // (a[2]=0, zero V rows for k>=8). V is [k, d] so B fragment needs V[2*t4, d] in b[0] (low=k=2*t4, high=k=2*t4+1).
    // Even simpler: 4 warps share? No, warp-local 8-key V load:
    // lane (g8, t4) reads V[k0 + 2*t4, d8*8 + g8] and V[k0 + 2*t4 + 1, d8*8 + g8].
    const int vk0 = k0 + 2 * t4;
    const bf* vp0 = (vk0 < L) ? (V + (row_base + vk0) * ld + h * D) : nullptr;
    const bf* vp1 = (vk0 + 1 < L) ? (V + (row_base + vk0 + 1) * ld + h * D) : nullptr;
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) {
      const int dc = d8 * 8 + g8;
      const uint16_t v0 = vp0 ? __bfloat16_as_ushort(vp0[dc]) : 0u;
      const uint16_t v1 = vp1 ? __bfloat16_as_ushort(vp1[dc]) : 0u;
      uint32_t vf[2] = {static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16), 0u};
      mma_m16n8k16(o[d8], pa, vf);
    }
  }
  if (q_live) {
    const float inv = (l_row > 0.f) ? (1.f / l_row) : 0.f;
    if constexpr (SAVE_LSE) {
      if (LSE != nullptr && t4 == 0) {
        LSE[(static_cast<size_t>(b * N + n) * H + h) * L + qr] =
            (m_row > -INFINITY ? m_row : 0.f) + __log2f(l_row);
      }
    }
    uint32_t pk[4];
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) pk[d8] = pack2(o[d8][0] * inv, o[d8][1] * inv);
    const uint4 out4 = quad_transpose_m(pk, lane);
    *reinterpret_cast<uint4*>(OUT + (row_base + qr) * ld + h * D + 8 * t4) = out4;
  }
}

// ---------------------------------------------------------------------------
// 3. Compact WGMMA Tail with exact T15 keep_u8 fused dropout (0 ULP).
// ---------------------------------------------------------------------------
namespace tl {
constexpr int BM = 128, NX = 2, XT = BM * C, THREADS = 384;
constexpr int SMEM = 1024 + (C * C + NX * 3 * XT) * 2 + 256;
static_assert(SMEM <= 232448, "smem tl");
}  // namespace tl

template <bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(tl::THREADS, 1) ta_short_tail_wgmma(
    int L, int jb_used, int nchunks, int ntiles, int tr,
    const float* __restrict__ BO, const float* __restrict__ GB,
    const uint8_t* __restrict__ KEEP_U8, const float* __restrict__ KR_PTR,
    const __grid_constant__ CUtensorMap gmap,
    const __grid_constant__ CUtensorMap omap,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap ymap,
    const uint8_t* __restrict__ ROW_VALID) {
  using namespace tl;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sW = sa(smb), sX = sW + C * C * 2, bar0 = sX + NX * 3 * XT * 2;
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8 + 8 * s; };
  auto xe = [&](int s) { return bar0 + 8 + 8 * (NX + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    bar_init_fence();
  }
  __syncthreads();
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&gmap); prefetch_map(&omap); prefetch_map(&xmap); prefetch_map(&wmap); prefetch_map(&ymap);
      expect_tx(wf, C * C * 2);
      for (int kh = 0; kh < 2; ++kh) load_2d(&wmap, sW + kh * C * 128, wf, kh * 64, 0);
      int st = 0, ph = 0;
      const int load_a = ADD_RES ? 3 : 2;
      const CUtensorMap* maps[3] = {&gmap, &omap, &xmap};
      for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        wait(xe(st), ph ^ 1);
        expect_tx(xf(st), load_a * XT * 2);
        for (int k = 0; k < 2; ++k) {
          const int cid = min(2 * t + k, nchunks - 1);
          const int bi_c = cid / jb_used, j0 = (cid - bi_c * jb_used) * 64;
          const int b_c = bi_c / L, i_c = bi_c - b_c * L;
          for (int a = 0; a < load_a; ++a)
            for (int kh = 0; kh < 2; ++kh) {
              const uint32_t dst = sX + ((st * 3 + a) * XT + kh * BM * 64 + k * 64 * 64) * 2;
              if (a == 2 && tr) load_4d(maps[a], dst, xf(st), kh * 64, j0, i_c, b_c);
              else load_3d(maps[a], dst, xf(st), kh * 64, j0, bi_c);
            }
        }
        if (++st == NX) { st = 0; ph ^= 1; }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  wait(wf, 0);
  int st = 0, ph = 0;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    const int cid_w = 2 * t + w;
    const bool valid_w = (cid_w < nchunks);
    const int c_cl = valid_w ? cid_w : (nchunks - 1);
    const int bi_c = c_cl / jb_used, j0_c = (c_cl - bi_c * jb_used) * 64;
    const int b_c = bi_c / L, i_c = bi_c - b_c * L;
    const int ja_c = j0_c + 16 * wi + g8, jb_c = ja_c + 8;
    wait(xf(st), ph);
    const uint32_t gs = sX + st * 3 * XT * 2, os = gs + XT * 2, xs = os + XT * 2;
    auto chunk = [&](uint32_t base, int c16) { return base + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4); };
    uint32_t ua[8][4], xa[8][4];
    float acc[64];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t gg[4], oo[4];
      ldsm_x4(chunk(gs, 2 * kb + lcol8), gg);
      ldsm_x4(chunk(os, 2 * kb + lcol8), oo);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float2 a = bf2f(gg[e]);
        const float2 b = bf2f(oo[e]);
        if (GB != nullptr) {
          const float2 gv = __ldg(reinterpret_cast<const float2*>(GB + 16 * kb + 8 * (e >> 1) + 2 * t4));
          a.x += gv.x; a.y += gv.y;
        }
        ua[kb][e] = pack2(sigmoid_t(a.x) * b.x, sigmoid_t(a.y) * b.y);
      }
    }
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      mma_rs_n128<0>(acc, ua[kb], desc_k128(sW + (kb >> 2) * C * 128 + (kb & 3) * 32), kb ? 1u : 0u);
    wg_commit();
    if constexpr (ADD_RES) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) ldsm_x4(chunk(xs, 2 * kb + lcol8), xa[kb]);
    }
    const bool i_ok = (ROW_VALID == nullptr) || (ROW_VALID[i_c] != 0);
    const bool row_live0 = valid_w && ja_c < L && i_ok && ((ROW_VALID == nullptr) || (ROW_VALID[ja_c] != 0));
    const bool row_live1 = valid_w && jb_c < L && i_ok && ((ROW_VALID == nullptr) || (ROW_VALID[jb_c] != 0));
    wg_wait<0>();
    fence_regs(acc);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int col = 8 * i + 2 * t4;
      const float2 bv = (BO != nullptr) ? __ldg(reinterpret_cast<const float2*>(BO + col)) : make_float2(0.f, 0.f);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const bool rl = hf ? row_live1 : row_live0;
        if (!rl) {
          acc[4 * i + 2 * hf] = 0.f;
          acc[4 * i + 2 * hf + 1] = 0.f;
          continue;
        }
        float a0 = acc[4 * i + 2 * hf] + bv.x;
        float a1 = acc[4 * i + 2 * hf + 1] + bv.y;
        if constexpr (HAS_DROP) {
          const int j = hf ? jb_c : ja_c;
          const uint16_t k2 = *reinterpret_cast<const uint16_t*>(KEEP_U8 + j * C + col);
          a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), kr);
          a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), kr);
        }
        if constexpr (ADD_RES) {
          const float2 xv = bf2f(xa[i >> 1][2 * (i & 1) + hf]);
          a0 = bf16_rn(a0) + xv.x;
          a1 = bf16_rn(a1) + xv.y;
        }
        acc[4 * i + 2 * hf] = a0;
        acc[4 * i + 2 * hf + 1] = a1;
      }
    }
#pragma unroll
    for (int i2 = 0; i2 < 8; ++i2)
      stsm_x4(chunk(gs, 2 * i2 + lcol8),
              pack2(acc[8 * i2], acc[8 * i2 + 1]), pack2(acc[8 * i2 + 2], acc[8 * i2 + 3]),
              pack2(acc[8 * i2 + 4], acc[8 * i2 + 5]), pack2(acc[8 * i2 + 6], acc[8 * i2 + 7]));
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (T == 0 && valid_w) {
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = gs + kh * BM * 128 + 64 * w * 128;
        if (tr) store_4d(&ymap, src, kh * 64, j0_c, i_c, b_c);
        else store_3d(&ymap, src, kh * 64, j0_c, bi_c);
      }
      bulk_commit();
      bulk_wait_read<0>();
    }
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(st));
    if (++st == NX) { st = 0; ph ^= 1; }
  }
}

template <bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(128) ta_short_tail_tail(
    int B, int L, int j_start, int tr,
    const bf* __restrict__ G, const bf* __restrict__ O, const bf* __restrict__ X,
    const bf* __restrict__ WO, const float* __restrict__ BO, const float* __restrict__ GB,
    const uint8_t* __restrict__ ROW_VALID,
    const uint8_t* __restrict__ KEEP_U8, const float* __restrict__ KR_PTR,
    bf* __restrict__ OUT) {
  const int j_len = L - j_start;
  const int total_rows = B * L * j_len;
  const int row_base = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16;
  if (row_base >= total_rows) return;
  const int lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  uint32_t ua[8][4];
  bool rlive[2] = {false, false};
  int b_r[2] = {0, 0}, i_r[2] = {0, 0}, j_r[2] = {0, 0};
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int rr = row_base + g8 + 8 * hf;
    if (rr < total_rows) {
      const int jl = rr % j_len, bi = rr / j_len, b = bi / L, i = bi - b * L, j = j_start + jl;
      b_r[hf] = b; i_r[hf] = i; j_r[hf] = j;
      rlive[hf] = (ROW_VALID == nullptr) || (ROW_VALID[i] != 0 && ROW_VALID[j] != 0);
      const long idx = ((static_cast<long>(b) * L + i) * L + j) * C;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int c0 = 16 * kb + 2 * t4;
        const float2 g0 = bf2f(*reinterpret_cast<const uint32_t*>(G + idx + c0));
        const float2 o0 = bf2f(*reinterpret_cast<const uint32_t*>(O + idx + c0));
        const float2 g1 = bf2f(*reinterpret_cast<const uint32_t*>(G + idx + c0 + 8));
        const float2 o1 = bf2f(*reinterpret_cast<const uint32_t*>(O + idx + c0 + 8));
        const float2 gb0 = GB ? __ldg(reinterpret_cast<const float2*>(GB + c0)) : make_float2(0.f, 0.f);
        const float2 gb1 = GB ? __ldg(reinterpret_cast<const float2*>(GB + c0 + 8)) : make_float2(0.f, 0.f);
        ua[kb][hf] = pack2(sigmoid_t(g0.x + gb0.x) * o0.x, sigmoid_t(g0.y + gb0.y) * o0.y);
        ua[kb][2 + hf] = pack2(sigmoid_t(g1.x + gb1.x) * o1.x, sigmoid_t(g1.y + gb1.y) * o1.y);
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) { ua[kb][hf] = 0u; ua[kb][2 + hf] = 0u; }
    }
  }
#pragma unroll
  for (int ng = 0; ng < 4; ++ng) {
    float acc[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int k0 = 16 * kb + 2 * t4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const bf* wp = WO + static_cast<long>(32 * ng + 8 * q + g8) * C + k0;
        uint32_t bf2[2] = {*reinterpret_cast<const uint32_t*>(wp), *reinterpret_cast<const uint32_t*>(wp + 8)};
        mma_m16n8k16(acc[q], ua[kb], bf2);
      }
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int rr = row_base + g8 + 8 * hf;
      if (rr >= total_rows) continue;
      const long xidx = ((static_cast<long>(b_r[hf]) * L + (tr ? j_r[hf] : i_r[hf])) * L + (tr ? i_r[hf] : j_r[hf])) * C;
      uint32_t pk[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int col = 32 * ng + 8 * q + 2 * t4;
        if (!rlive[hf]) { pk[q] = 0u; continue; }
        const float2 bv = BO ? __ldg(reinterpret_cast<const float2*>(BO + col)) : make_float2(0.f, 0.f);
        float a0 = acc[q][2 * hf] + bv.x, a1 = acc[q][2 * hf + 1] + bv.y;
        if constexpr (HAS_DROP) {
          const uint16_t k2 = *reinterpret_cast<const uint16_t*>(KEEP_U8 + j_r[hf] * C + col);
          a0 = apply_drop_f32(bf16_rn(a0), static_cast<uint8_t>(k2 & 0xffu), kr);
          a1 = apply_drop_f32(bf16_rn(a1), static_cast<uint8_t>(k2 >> 8), kr);
        } else {
          a0 = bf16_rn(a0); a1 = bf16_rn(a1);
        }
        if constexpr (ADD_RES) {
          const float2 xv = bf2f(*reinterpret_cast<const uint32_t*>(X + xidx + col));
          a0 += xv.x; a1 += xv.y;
        }
        pk[q] = pack2(a0, a1);
      }
      const uint4 out4 = quad_transpose_m(pk, lane);
      *reinterpret_cast<uint4*>(OUT + xidx + 32 * ng + 8 * t4) = out4;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Compact WGMMA Gate Backward with exact T15 keep_u8 fused dropout (0 ULP).
// ---------------------------------------------------------------------------
namespace gb {
constexpr int BM = 128, NX = 2, XT = BM * C, THREADS = 384;
constexpr int SMEM = 1024 + (C * C + NX * 3 * XT) * 2 + 256;
static_assert(SMEM <= 232448, "smem gb");
}  // namespace gb

// Zeroes masked dead pair positions in dx_out (including NaN seeds) before ADD_DZ reduce-add.
__global__ void ta_short_zero_dead_pair(int L, const uint8_t* __restrict__ mask_u8, bf* __restrict__ dx_out) {
  const long T = static_cast<long>(L) * static_cast<long>(L);
  const long tid = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long row = tid >> 4;
  if (row >= T) return;
  const int i = static_cast<int>(row / L);
  const int j = static_cast<int>(row - static_cast<long>(i) * L);
  if (mask_u8[i] != 0 && mask_u8[j] != 0) return;
  const int c = (tid & 15) * 8;
  *reinterpret_cast<uint4*>(dx_out + row * C + c) = make_uint4(0u, 0u, 0u, 0u);
}

template <bool ADD_RES, bool HAS_DROP, bool ADD_DZ = false>
__global__ void __launch_bounds__(gb::THREADS, 1) ta_short_gate_bwd_wgmma(
    int L, int jb_used, int nchunks, int ntiles, int tr,
    const __grid_constant__ CUtensorMap dymap,
    const __grid_constant__ CUtensorMap gmap,
    const __grid_constant__ CUtensorMap omap,
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap domap,
    const __grid_constant__ CUtensorMap dgmap,
    const __grid_constant__ CUtensorMap seedmap,
    float* __restrict__ DELTA,
    const float* __restrict__ GB,
    const uint8_t* __restrict__ ROW_VALID,
    const uint8_t* __restrict__ KEEP_U8, const float* __restrict__ KR_PTR) {
  using namespace gb;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sW = sa(smb), sX = sW + C * C * 2, bar0 = sX + NX * 3 * XT * 2;
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8 + 8 * s; };
  auto xe = [&](int s) { return bar0 + 8 + 8 * (NX + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    bar_init_fence();
  }
  __syncthreads();
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&dymap); prefetch_map(&gmap); prefetch_map(&omap); prefetch_map(&wmap);
      expect_tx(wf, C * C * 2);
      for (int kh = 0; kh < 2; ++kh) load_2d(&wmap, sW + kh * C * 128, wf, kh * 64, 0);
      int st = 0, ph = 0;
      const CUtensorMap* maps[3] = {&dymap, &gmap, &omap};
      for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        wait(xe(st), ph ^ 1);
        expect_tx(xf(st), 3 * XT * 2);
        for (int k = 0; k < 2; ++k) {
          const int cid = min(2 * t + k, nchunks - 1);
          const int bi_c = cid / jb_used, j0 = (cid - bi_c * jb_used) * 64;
          const int b_c = bi_c / L, i_c = bi_c - b_c * L;
          for (int a = 0; a < 3; ++a)
            for (int kh = 0; kh < 2; ++kh) {
              const uint32_t dst = sX + ((st * 3 + a) * XT + kh * BM * 64 + k * 64 * 64) * 2;
              if (a == 0 && tr) load_4d(maps[a], dst, xf(st), kh * 64, j0, i_c, b_c);
              else load_3d(maps[a], dst, xf(st), kh * 64, j0, bi_c);
            }
        }
        if (++st == NX) { st = 0; ph ^= 1; }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  wait(wf, 0);
  int st = 0, ph = 0;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    const int cid_w = 2 * t + w;
    const bool valid_w = (cid_w < nchunks);
    const int c_cl = valid_w ? cid_w : (nchunks - 1);
    const int bi_c = c_cl / jb_used, j0_c = (c_cl - bi_c * jb_used) * 64;
    const int b_c = bi_c / L, i_c = bi_c - b_c * L;
    const int ja_c = j0_c + 16 * wi + g8, jb_c = ja_c + 8;
    wait(xf(st), ph);
    const uint32_t ys = sX + st * 3 * XT * 2, gs = ys + XT * 2, os = gs + XT * 2;
    auto chunk = [&](uint32_t base, int c16) { return base + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4); };
    auto store_rows = [&](const CUtensorMap* map, uint32_t base, int pr, bool reduce = false) {
      if (!valid_w) return;
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = base + kh * BM * 128 + 64 * w * 128;
        if (reduce) {
          if (pr) reduce_add_4d(map, src, kh * 64, j0_c, i_c, b_c);
          else reduce_add_3d(map, src, kh * 64, j0_c, bi_c);
        } else {
          if (pr) store_4d(map, src, kh * 64, j0_c, i_c, b_c);
          else store_3d(map, src, kh * 64, j0_c, bi_c);
        }
      }
      bulk_commit();
    };
    const bool i_ok = (ROW_VALID == nullptr) || (ROW_VALID[i_c] != 0);
    const bool row_live0 = valid_w && ja_c < L && i_ok && ((ROW_VALID == nullptr) || (ROW_VALID[ja_c] != 0));
    const bool row_live1 = valid_w && jb_c < L && i_ok && ((ROW_VALID == nullptr) || (ROW_VALID[jb_c] != 0));
    uint32_t ya[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(chunk(ys, 2 * kb + lcol8), ya[kb]);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (!((e & 1) ? row_live1 : row_live0)) ya[kb][e] = 0u;
      if constexpr (ADD_RES) stsm_x4(chunk(ys, 2 * kb + lcol8), ya[kb][0], ya[kb][1], ya[kb][2], ya[kb][3]);
    }
    if constexpr (ADD_RES) {
      fence_proxy_async();
      named_sync(3 + w, 128);
      if (T == 0) store_rows(&seedmap, ys, tr, ADD_DZ);
    }
    if constexpr (HAS_DROP) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hf = e & 1;
          if (!(hf ? row_live1 : row_live0)) continue;
          const int col = 16 * kb + 8 * (e >> 1) + 2 * t4;
          const int j = hf ? jb_c : ja_c;
          const uint16_t k2 = *reinterpret_cast<const uint16_t*>(KEEP_U8 + j * C + col);
          const float2 yv = bf2f(ya[kb][e]);
          ya[kb][e] = pack2(apply_drop_f32(yv.x, static_cast<uint8_t>(k2 & 0xffu), kr),
                            apply_drop_f32(yv.y, static_cast<uint8_t>(k2 >> 8), kr));
        }
      }
    }
    float du[64];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) mma_rs_n128<1>(du, ya[kb], desc_mn128(sW + kb * 2048, C * 128), kb ? 1u : 0u);
    wg_commit();
    if constexpr (ADD_RES) {
      if (T == 0 && valid_w) bulk_wait_read<0>();
      named_sync(3 + w, 128);
    }
    wg_wait<0>();
    fence_regs(du);
    uint32_t dga[8][4];
    float dl[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t gg[4], oo[4], da[4];
      ldsm_x4(chunk(gs, 2 * kb + lcol8), gg);
      ldsm_x4(chunk(os, 2 * kb + lcol8), oo);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        if (!(hf ? row_live1 : row_live0)) { da[e] = 0u; dga[kb][e] = 0u; continue; }
        float2 gv = bf2f(gg[e]);
        const float2 ov = bf2f(oo[e]);
        if (GB != nullptr) {
          const float2 gbv = __ldg(reinterpret_cast<const float2*>(GB + 16 * kb + 8 * (e >> 1) + 2 * t4));
          gv.x += gbv.x; gv.y += gbv.y;
        }
        const float s0 = sigmoid_t(gv.x), s1 = sigmoid_t(gv.y);
        const float u0 = du[4 * i + 2 * hf], u1 = du[4 * i + 2 * hf + 1];
        da[e] = pack2(u0 * s0, u1 * s1);
        dga[kb][e] = pack2(u0 * ov.x * s0 * (1.f - s0), u1 * ov.y * s1 * (1.f - s1));
        const float2 dr_ = bf2f(da[e]);
        dl[hf][i >> 2] = fmaf(dr_.x, ov.x, fmaf(dr_.y, ov.y, dl[hf][i >> 2]));
      }
      stsm_x4(chunk(gs, 2 * kb + lcol8), da[0], da[1], da[2], da[3]);
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf)
#pragma unroll
      for (int h = 0; h < 4; ++h) dl[hf][h] = quad_sum(dl[hf][h]);
    if (t4 == 0 && valid_w) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int j = hf ? jb_c : ja_c;
        if (j < L) {
#pragma unroll
          for (int h = 0; h < 4; ++h) DELTA[(bi_c * NH + h) * L + j] = dl[hf][h];
        }
      }
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (T == 0) store_rows(&domap, gs, 0);
    named_sync(3 + w, 128);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) stsm_x4(chunk(ys, 2 * kb + lcol8), dga[kb][0], dga[kb][1], dga[kb][2], dga[kb][3]);
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (T == 0) { store_rows(&dgmap, ys, 0); if (valid_w) bulk_wait_read<0>(); }
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(st));
    if (++st == NX) { st = 0; ph ^= 1; }
  }
}

template <bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(128) ta_short_gate_bwd_tail(
    int B, int L, int j_start, int tr,
    const bf* __restrict__ DY, const bf* __restrict__ G, const bf* __restrict__ O,
    const bf* __restrict__ WO, const float* __restrict__ GB, const uint8_t* __restrict__ ROW_VALID,
    const uint8_t* __restrict__ KEEP_U8, const float* __restrict__ KR_PTR,
    bf* __restrict__ DO_OUT, bf* __restrict__ DG_OUT, bf* __restrict__ SEED, float* __restrict__ DELTA) {
  const int j_len = L - j_start;
  const int total_rows = B * L * j_len;
  const int row_base = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16;
  if (row_base >= total_rows) return;
  const int lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  uint32_t ya[8][4];
  bool rlive[2] = {false, false};
  int b_r[2] = {0, 0}, i_r[2] = {0, 0}, j_r[2] = {0, 0};
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int rr = row_base + g8 + 8 * hf;
    if (rr < total_rows) {
      const int jl = rr % j_len, bi = rr / j_len, b = bi / L, i = bi - b * L, j = j_start + jl;
      b_r[hf] = b; i_r[hf] = i; j_r[hf] = j;
      rlive[hf] = (ROW_VALID == nullptr) || (ROW_VALID[i] != 0 && ROW_VALID[j] != 0);
      const long yidx = ((static_cast<long>(b) * L + (tr ? j : i)) * L + (tr ? i : j)) * C;
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int c0 = 16 * kb + 2 * t4;
        uint32_t y0 = rlive[hf] ? *reinterpret_cast<const uint32_t*>(DY + yidx + c0) : 0u;
        uint32_t y1 = rlive[hf] ? *reinterpret_cast<const uint32_t*>(DY + yidx + c0 + 8) : 0u;
        if constexpr (ADD_RES) {
          *reinterpret_cast<uint32_t*>(SEED + yidx + c0) = y0;
          *reinterpret_cast<uint32_t*>(SEED + yidx + c0 + 8) = y1;
        }
        if constexpr (HAS_DROP) {
          if (rlive[hf]) {
            const uint16_t k0 = *reinterpret_cast<const uint16_t*>(KEEP_U8 + j * C + c0);
            const uint16_t k1 = *reinterpret_cast<const uint16_t*>(KEEP_U8 + j * C + c0 + 8);
            const float2 f0 = bf2f(y0), f1 = bf2f(y1);
            y0 = pack2(apply_drop_f32(f0.x, static_cast<uint8_t>(k0 & 0xffu), kr),
                       apply_drop_f32(f0.y, static_cast<uint8_t>(k0 >> 8), kr));
            y1 = pack2(apply_drop_f32(f1.x, static_cast<uint8_t>(k1 & 0xffu), kr),
                       apply_drop_f32(f1.y, static_cast<uint8_t>(k1 >> 8), kr));
          }
        }
        ya[kb][hf] = y0;
        ya[kb][2 + hf] = y1;
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) { ya[kb][hf] = 0u; ya[kb][2 + hf] = 0u; }
    }
  }
  float dl[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int ng = 0; ng < 4; ++ng) {
    float du[4][4];
#pragma unroll
    for (int q = 0; q < 4; ++q) du[q][0] = du[q][1] = du[q][2] = du[q][3] = 0.f;
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int k0 = 16 * kb + 2 * t4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int col = 32 * ng + 8 * q + g8;
        // du = dyd @ Wo (Wo is [out=k, in=col], so gather column col across k0..k0+15)
        const uint16_t b0 = __bfloat16_as_ushort(WO[(k0 + 0) * C + col]);
        const uint16_t b1 = __bfloat16_as_ushort(WO[(k0 + 1) * C + col]);
        const uint16_t b2 = __bfloat16_as_ushort(WO[(k0 + 8) * C + col]);
        const uint16_t b3 = __bfloat16_as_ushort(WO[(k0 + 9) * C + col]);
        uint32_t bf2[2] = {static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                           static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16)};
        mma_m16n8k16(du[q], ya[kb], bf2);
      }
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int rr = row_base + g8 + 8 * hf;
      if (rr >= total_rows) continue;
      const long idx = ((static_cast<long>(b_r[hf]) * L + i_r[hf]) * L + j_r[hf]) * C;
      uint32_t pko[4], pkg[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int col = 32 * ng + 8 * q + 2 * t4;
        if (!rlive[hf]) { pko[q] = 0u; pkg[q] = 0u; continue; }
        float2 gv = bf2f(*reinterpret_cast<const uint32_t*>(G + idx + col));
        const float2 ov = bf2f(*reinterpret_cast<const uint32_t*>(O + idx + col));
        if (GB != nullptr) {
          const float2 gbv = __ldg(reinterpret_cast<const float2*>(GB + col));
          gv.x += gbv.x; gv.y += gbv.y;
        }
        const float s0 = sigmoid_t(gv.x), s1 = sigmoid_t(gv.y);
        const float u0 = du[q][2 * hf], u1 = du[q][2 * hf + 1];
        pko[q] = pack2(u0 * s0, u1 * s1);
        pkg[q] = pack2(u0 * ov.x * s0 * (1.f - s0), u1 * ov.y * s1 * (1.f - s1));
        const float2 dr_ = bf2f(pko[q]);
        dl[hf][ng] = fmaf(dr_.x, ov.x, fmaf(dr_.y, ov.y, dl[hf][ng]));
      }
      *reinterpret_cast<uint4*>(DO_OUT + idx + 32 * ng + 8 * t4) = quad_transpose_m(pko, lane);
      *reinterpret_cast<uint4*>(DG_OUT + idx + 32 * ng + 8 * t4) = quad_transpose_m(pkg, lane);
    }
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int rr = row_base + g8 + 8 * hf;
    const bool valid = (rr < total_rows);
    const long bi = valid ? (static_cast<long>(b_r[hf]) * L + i_r[hf]) : 0L;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const float s = quad_sum(valid ? dl[hf][h] : 0.f);
      if (t4 == 0 && valid) DELTA[(bi * NH + h) * L + j_r[hf]] = s;
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Compact BK=64, BQ=64 WGMMA+TMA Backward Key Side (dK, dV).
// ---------------------------------------------------------------------------
namespace kv64 {
constexpr int BK = 64, BQ = 64, KR = 2, NS = 4;
constexpr int BTQ = BQ * BK, QT = BQ * D, KT = BK * D;
constexpr int STG = BTQ * 2 + KR * (2 * QT * 2 + 2 * BQ * 4);
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + NS * STG + KR * 2 * KT * 2 + 256;
static_assert(SMEM <= 232448, "smem kv64");
}  // namespace kv64

__global__ void __launch_bounds__(kv64::THREADS, 1) ta_short_bwd_kv64_exact(
    int N, int H, int S, int kt_used, int qs_total, int ntasks, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    bf* __restrict__ DK, bf* __restrict__ DV, long ldo) {
  using namespace kv64;
  const int NG = (N + KR - 1) / KR;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sS = sa(smb), sKV = sS + NS * STG, bar0 = sKV + KR * 2 * KT * 2;
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sQr = [&](int s, int r) { return sS + s * STG + BTQ * 2 + r * (2 * QT * 2 + 2 * BQ * 4); };
  auto sDr = [&](int s, int r) { return sQr(s, r) + QT * 2; };
  auto sLr = [&](int s, int r) { return sQr(s, r) + 2 * QT * 2; };
  auto sK = [&](int r) { return sKV + r * 2 * KT * 2; };
  auto sV = [&](int r) { return sK(r) + KT * 2; };
  const uint32_t kvf = bar0, kve = bar0 + 8;
  auto sf = [&](int s) { return bar0 + 16 + 8 * s; };
  auto se = [&](int s) { return bar0 + 16 + 8 * (NS + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sS));
    bar_init(bars, 1); bar_init(bars + 1, 8);
    for (int k = 0; k < NS; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + NS + k, 8); }
    bar_init_fence();
  }
  __syncthreads();
  auto decode = [&](int t, int& b, int& h, int& kt, int& g) {
    kt = t % kt_used; int r = t / kt_used; h = r % H; r /= H; g = r % NG; b = r / NG;
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap);
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++lt) {
        int b, h, kt, g; decode(t, b, h, kt, g);
        wait(kve, (lt & 1) ^ 1);
        expect_tx(kvf, KR * 2 * KT * 2);
        for (int r = 0; r < KR; ++r) {
          load_2d(&kmap, sK(r), kvf, h * D, row0(b, g * KR + r) + kt * BK);
          load_2d(&vmap, sV(r), kvf, h * D, row0(b, g * KR + r) + kt * BK);
        }
        for (int s = 0; s < qs_total; ++s) {
          wait(se(st), ph ^ 1);
          const int qlen = min(BQ, S - s * BQ);
          const uint32_t lb = static_cast<uint32_t>(qlen * 4);
          // Exact byte count including truncated tail qlen on LSE & DELTA.
          const uint32_t tx_bytes = BTQ * 2 + KR * (2 * QT * 2 + 2 * lb);
          expect_tx(sf(st), tx_bytes);
          load_3d(&bmap, sBias(st), sf(st), kt * BK, s * BQ, b * H + h);
          for (int r = 0; r < KR; ++r) {
            const int n = min(g * KR + r, N - 1), rw = row0(b, n) + s * BQ;
            load_2d(&qmap, sQr(st, r), sf(st), h * D, rw);
            load_2d(&dmap, sDr(st, r), sf(st), h * D, rw);
            const long li = (static_cast<long>(b * N + n) * H + h) * S + s * BQ;
            if (lb > 0) {
              load_1d_bulk(sLr(st, r), LSE + li, lb, sf(st));
              load_1d_bulk(sLr(st, r) + BQ * 4, DELTA + li, lb, sf(st));
            }
          }
          if (++st == NS) { st = 0; ph ^= 1; }
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int tq = (lane & 7) + 8 * (lane >> 4), tch = 2 * wi + ((lane >> 3) & 1);
  uint32_t ka[2][4], va[2][4];
  float dk[16], dv[16], st_[32], dp[32];
  uint32_t pa[16], sa_[16];
  int st = 0, ph = 0, mst = 0;

  auto G = [&]() {
    wait(sf(st), ph);
    const uint32_t bt = sBias(st);
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      const int qr = 16 * i2 + tq;
      uint32_t r4[4];
      ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      st_[8 * i2 + 0] = a0.x; st_[8 * i2 + 1] = a0.y; st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
      st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y; st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
    }
    wg_fence();
    const uint32_t qb = sQr(st, w);
    mma_rs_n64<0>(st_, ka[0], desc_k64(qb), 1u);
    mma_rs_n64<0>(st_, ka[1], desc_k64(qb + 32), 1u);
    mma_rs_n64<0>(dp, va[0], desc_k64(qb + QT * 2), 0u);
    mma_rs_n64<0>(dp, va[1], desc_k64(qb + QT * 2 + 32), 1u);
    wg_commit();
  };
  auto M = [&]() {
    const uint32_t mb = sQr(mst, w);
#pragma unroll
    for (int kk = 0; kk < BQ / 16; ++kk) {
      const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
      const uint32_t c[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
      mma_rs_n32<1>(dv, a, desc_mn64(mb + QT * 2 + kk * 1024, QT * 2), 1u);
      mma_rs_n32<1>(dk, c, desc_mn64(mb + kk * 1024, QT * 2), 1u);
    }
    wg_commit();
  };
  auto X = [&](int q_valid) {
    const uint32_t lb = sLr(st, w);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = 8 * i + 2 * t4;
      const float2 ls = (c0 < q_valid) ? lds64f(lb + c0 * 4) : make_float2(0.f, 0.f);
      const float2 dl = (c0 < q_valid) ? lds64f(lb + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int col = c0 + (e & 1);
        const bool ok = (col < q_valid);
        const float l_ = (e & 1) ? ls.y : ls.x;
        const float d_ = (e & 1) ? dl.y : dl.x;
        const float p = ok ? ex2f(fmaf(st_[4 * i + e], scl, -l_)) : 0.f;
        st_[4 * i + e] = p;
        dp[4 * i + e] = ok ? (p * (dp[4 * i + e] - d_)) : 0.f;
      }
    }
  };
  auto pack = [&]() {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      pa[i] = pack2(st_[2 * i], st_[2 * i + 1]);
      sa_[i] = pack2(dp[2 * i], dp[2 * i + 1]);
    }
  };
  auto release = [&]() {
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(se(mst));
    if (++mst == NS) mst = 0;
  };

  int lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++lt) {
    int b, h, kt, g; decode(t, b, h, kt, g);
    wait(kvf, lt & 1);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t off = lrow * D * 2 + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4);
      ldsm_x4(sK(w) + off, ka[ks]);
      ldsm_x4(sV(w) + off, va[ks]);
    }
    fence_regs(ka[0]); fence_regs(ka[1]); fence_regs(va[0]); fence_regs(va[1]);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(kve);
#pragma unroll
    for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
    G();
    wg_wait<0>();
    fence_regs(st_); fence_regs(dp);
    X(min(BQ, S));
    if (++st == NS) { st = 0; ph ^= 1; }
    pack();
    for (int s = 1; s < qs_total; ++s) {
      G();
      M();
      wg_wait<1>();
      fence_regs(st_); fence_regs(dp);
      X(min(BQ, S - s * BQ));
      if (++st == NS) { st = 0; ph ^= 1; }
      wg_wait<0>();
      fence_regs(dk); fence_regs(dv);
      release();
      pack();
    }
    wg_fence();
    M();
    wg_wait<0>();
    fence_regs(dk); fence_regs(dv);
    release();
    const int n = g * KR + w;
    if (n >= N) continue;
    const int k0 = kt * BK + 16 * wi + g8;
    const long rbase = static_cast<long>(row0(b, n)) + k0;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (k0 + 8 * hf >= S) continue;
      uint32_t ink[4], inv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ink[i] = pack2(dk[4 * i + 2 * hf] * scale, dk[4 * i + 2 * hf + 1] * scale);
        inv[i] = pack2(dv[4 * i + 2 * hf], dv[4 * i + 2 * hf + 1]);
      }
      const uint4 vk = quad_transpose_m(ink, lane), vv = quad_transpose_m(inv, lane);
      const long off = (rbase + 8 * hf) * ldo + h * D + 8 * t4;
      *reinterpret_cast<uint4*>(DK + off) = vk;
      *reinterpret_cast<uint4*>(DV + off) = vv;
    }
  }
}

// ---------------------------------------------------------------------------
// 5b. Compact Fringe Backward Key Side (k in [k_start, L), 1 warp per (b,n,h,8k)).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) ta_short_bwd_kv_ktail(
    int B, int N, int H, int L, int k_start, float scl, float scale,
    const bf* __restrict__ Q, const bf* __restrict__ K, const bf* __restrict__ V,
    const bf* __restrict__ SBIAS, const bf* __restrict__ DO_IN,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    bf* __restrict__ DK, bf* __restrict__ DV) {
  const int k_len = L - k_start;
  const int k_blks = (k_len + 7) >> 3;
  const int total_warps = B * N * H * k_blks;
  const int wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (wid >= total_warps) return;
  const int lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
  const int kb_idx = wid % k_blks;
  int r = wid / k_blks;
  const int h = r % H; r /= H;
  const int n = r % N; r /= N;
  const int b = r;
  const int kr_i = k_start + kb_idx * 8 + g8;
  const bool k_live = (kr_i < L);
  const int ld = H * D;
  const long row_base = static_cast<long>(b * N + n) * L;
  uint32_t ka[2][4], va[2][4];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    if (k_live) {
      const bf* kp = K + (row_base + kr_i) * ld + h * D + 16 * kb + 2 * t4;
      const bf* vp = V + (row_base + kr_i) * ld + h * D + 16 * kb + 2 * t4;
      ka[kb][0] = *reinterpret_cast<const uint32_t*>(kp);
      ka[kb][2] = *reinterpret_cast<const uint32_t*>(kp + 8);
      va[kb][0] = *reinterpret_cast<const uint32_t*>(vp);
      va[kb][2] = *reinterpret_cast<const uint32_t*>(vp + 8);
    } else {
      ka[kb][0] = ka[kb][2] = 0u;
      va[kb][0] = va[kb][2] = 0u;
    }
    ka[kb][1] = ka[kb][3] = 0u;
    va[kb][1] = va[kb][3] = 0u;
  }
  float dk[4][4], dv[4][4];
#pragma unroll
  for (int d8 = 0; d8 < 4; ++d8) {
    dk[d8][0] = dk[d8][1] = dk[d8][2] = dk[d8][3] = 0.f;
    dv[d8][0] = dv[d8][1] = dv[d8][2] = dv[d8][3] = 0.f;
  }
  const bf* b_base = SBIAS + static_cast<long>(b * H + h) * L * L;
  const float* l_base = LSE + (static_cast<long>(b * N + n) * H + h) * L;
  const float* d_base = DELTA + (static_cast<long>(b * N + n) * H + h) * L;
  for (int q0 = 0; q0 < L; q0 += 8) {
    const int qcol = q0 + 2 * t4;
    float st[4] = {-INFINITY, -INFINITY, 0.f, 0.f};
    float dp[4] = {0.f, 0.f, 0.f, 0.f};
    if (k_live) {
      if (qcol < L) st[0] = __bfloat162float(b_base[static_cast<long>(qcol) * L + kr_i]);
      if (qcol + 1 < L) st[1] = __bfloat162float(b_base[static_cast<long>(qcol + 1) * L + kr_i]);
    }
    const int qq = q0 + g8;
    uint32_t qf[2][2], df[2][2];
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      if (qq < L) {
        const bf* qp = Q + (row_base + qq) * ld + h * D + 16 * kb + 2 * t4;
        const bf* op = DO_IN + (row_base + qq) * ld + h * D + 16 * kb + 2 * t4;
        qf[kb][0] = *reinterpret_cast<const uint32_t*>(qp);
        qf[kb][1] = *reinterpret_cast<const uint32_t*>(qp + 8);
        df[kb][0] = *reinterpret_cast<const uint32_t*>(op);
        df[kb][1] = *reinterpret_cast<const uint32_t*>(op + 8);
      } else {
        qf[kb][0] = qf[kb][1] = df[kb][0] = df[kb][1] = 0u;
      }
      mma_m16n8k16(st, ka[kb], qf[kb]);
      mma_m16n8k16(dp, va[kb], df[kb]);
    }
    const float l0 = (qcol < L) ? l_base[qcol] : 0.f;
    const float l1 = (qcol + 1 < L) ? l_base[qcol + 1] : 0.f;
    const float dt0 = (qcol < L) ? d_base[qcol] : 0.f;
    const float dt1 = (qcol + 1 < L) ? d_base[qcol + 1] : 0.f;
    const float p0 = (k_live && qcol < L) ? ex2f(fmaf(st[0], scl, -l0)) : 0.f;
    const float p1 = (k_live && qcol + 1 < L) ? ex2f(fmaf(st[1], scl, -l1)) : 0.f;
    const float ds0 = p0 * (dp[0] - dt0);
    const float ds1 = p1 * (dp[1] - dt1);
    uint32_t pa[4] = {pack2(p0, p1), 0u, 0u, 0u};
    uint32_t sa_[4] = {pack2(ds0, ds1), 0u, 0u, 0u};
    const int qk0 = q0 + 2 * t4;
    const bf* qp0 = (qk0 < L) ? (Q + (row_base + qk0) * ld + h * D) : nullptr;
    const bf* qp1 = (qk0 + 1 < L) ? (Q + (row_base + qk0 + 1) * ld + h * D) : nullptr;
    const bf* op0 = (qk0 < L) ? (DO_IN + (row_base + qk0) * ld + h * D) : nullptr;
    const bf* op1 = (qk0 + 1 < L) ? (DO_IN + (row_base + qk0 + 1) * ld + h * D) : nullptr;
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) {
      const int dc = d8 * 8 + g8;
      const uint32_t qv = static_cast<uint32_t>(qp0 ? __bfloat16_as_ushort(qp0[dc]) : 0u) |
                          (static_cast<uint32_t>(qp1 ? __bfloat16_as_ushort(qp1[dc]) : 0u) << 16);
      const uint32_t ov = static_cast<uint32_t>(op0 ? __bfloat16_as_ushort(op0[dc]) : 0u) |
                          (static_cast<uint32_t>(op1 ? __bfloat16_as_ushort(op1[dc]) : 0u) << 16);
      uint32_t qbf[2] = {qv, 0u}, obf[2] = {ov, 0u};
      mma_m16n8k16(dv[d8], pa, obf);
      mma_m16n8k16(dk[d8], sa_, qbf);
    }
  }
  if (k_live) {
    uint32_t pkk[4], pkv[4];
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) {
      pkk[d8] = pack2(dk[d8][0] * scale, dk[d8][1] * scale);
      pkv[d8] = pack2(dv[d8][0], dv[d8][1]);
    }
    const long off = (row_base + kr_i) * ld + h * D + 8 * t4;
    *reinterpret_cast<uint4*>(DK + off) = quad_transpose_m(pkk, lane);
    *reinterpret_cast<uint4*>(DV + off) = quad_transpose_m(pkv, lane);
  }
}

// ---------------------------------------------------------------------------
// 6. Compact BQ=64, BK=64, QR=8 WGMMA+TMA Backward Query Side (dQ, dBias).
// ---------------------------------------------------------------------------
namespace q8 {
constexpr int BQ = 64, BK = 64, RW = 4, QR = 8, NS = 2;
constexpr int QT = BQ * D, KT = BK * D, BT = BQ * BK;
constexpr int STG = BT * 2 + QR * 2 * KT * 2;
constexpr int DBT = 64 * 64 * 4;
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + QR * 2 * QT * 2 + NS * STG + DBT + 256;
static_assert(SMEM <= 232448, "smem q8");
}  // namespace q8

__global__ void __launch_bounds__(q8::THREADS, 1) ta_short_bwd_q8(
    int N, int H, int S, int qt_used, int ks_total, int ntasks, int P, long slabrows,
    float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,
    const __grid_constant__ CUtensorMap dbmap,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    bf* __restrict__ DQ, long ldo) {
  using namespace q8;
  const int NG = (N + QR - 1) / QR;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sQD = sa(smb), sS = sQD + QR * 2 * QT * 2, sDB = sS + NS * STG, bar0 = sDB + DBT;
  auto sQ = [&](int r) { return sQD + r * 2 * QT * 2; };
  auto sD = [&](int r) { return sQ(r) + QT * 2; };
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sKr = [&](int s, int r) { return sS + s * STG + BT * 2 + r * 2 * KT * 2; };
  auto sVr = [&](int s, int r) { return sKr(s, r) + KT * 2; };
  const uint32_t qf = bar0, qe = bar0 + 8;
  auto sf = [&](int s) { return bar0 + 16 + 8 * s; };
  auto se = [&](int s) { return bar0 + 16 + 8 * (NS + s); };
  const uint32_t dbx = bar0 + 16 + 8 * 2 * NS;
  const uint32_t dbf = dbx + 8, dbe = dbx + 16;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sQD));
    bar_init(bars, 1); bar_init(bars + 1, 8);
    for (int k = 0; k < NS; ++k) { bar_init(bars + 2 + k, 1); bar_init(bars + 2 + NS + k, 8); }
    bar_init(bars + 2 + 2 * NS, 4); bar_init(bars + 3 + 2 * NS, 4); bar_init(bars + 4 + 2 * NS, 1);
    bar_init_fence();
  }
  __syncthreads();
  auto decode = [&](int c, int& b, int& h, int& qt, int& g0, int& g1, int& p) {
    const int tile = c / P; p = c % P;
    qt = tile % qt_used; int r = tile / qt_used; h = r % H; b = r / H;
    g0 = static_cast<int>(static_cast<long>(p) * NG / P);
    g1 = static_cast<int>(static_cast<long>(p + 1) * NG / P);
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap); prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        for (int g = g0; g < g1; ++g, ++lt) {
          wait(qe, (lt & 1) ^ 1);
          expect_tx(qf, QR * 2 * QT * 2);
          for (int r = 0; r < QR; ++r) {
            load_2d(&qmap, sQ(r), qf, h * D, row0(b, g * QR + r) + qt * BQ);
            load_2d(&dmap, sD(r), qf, h * D, row0(b, g * QR + r) + qt * BQ);
          }
          for (int j = 0; j < ks_total; ++j) {
            wait(se(st), ph ^ 1);
            expect_tx(sf(st), STG);
            load_3d(&bmap, sBias(st), sf(st), j * BK, qt * BQ, b * H + h);
            for (int r = 0; r < QR; ++r) {
              load_2d(&kmap, sKr(st, r), sf(st), h * D, row0(b, g * QR + r) + j * BK);
              load_2d(&vmap, sVr(st, r), sf(st), h * D, row0(b, g * QR + r) + j * BK);
            }
            if (++st == NS) { st = 0; ph ^= 1; }
          }
        }
      }
    } else if (tid == 32) {
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
        for (int g = g0; g < g1; ++g) {
          for (int j = 0; j < ks_total; ++j, ++u) {
            wait(dbf, u & 1);
            for (int half = 0; half < 2; ++half)
              reduce_add_3d(&dbmap, sDB + half * 64 * 128, j * BK + half * 32, qt * BQ,
                            p * (H) + b * H + h);
            bulk_commit();
            bulk_wait_read<0>();
            arrive(dbe);
          }
          bulk_wait<0>();
        }
      }
      bulk_wait<0>();
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4, x7 = lane & 7;
  int dbu = 0;
  const uint32_t qoff = lrow * D * 2;
  float dq[RW][16];
  float s_[32], dp[32], db[32];
  uint32_t da[16];
  int st = 0, ph = 0, mst = 0, cur_b = 0, cur_h = 0, cur_qt = 0, cur_g = 0;
  auto frag = [&](uint32_t tile, int ks, uint32_t (&a)[4]) {
    ldsm_x4(tile + qoff + (((2 * ks + lcol8) ^ ((lrow >> 1) & 3)) << 4), a);
  };
  auto G = [&](int r) {
    if (r == 0) wait(sf(st), ph);
    const int rr = RW * w + r;
    const uint32_t bt = sBias(st) + lrow * 128;
#pragma unroll
    for (int i2 = 0; i2 < 4; ++i2) {
      uint32_t r4[4];
      ldsm_x4(bt + ((((2 * i2 + lcol8) & 7) ^ x7) << 4), r4);
      const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
      s_[8 * i2 + 0] = a0.x; s_[8 * i2 + 1] = a0.y; s_[8 * i2 + 2] = a1.x; s_[8 * i2 + 3] = a1.y;
      s_[8 * i2 + 4] = a2.x; s_[8 * i2 + 5] = a2.y; s_[8 * i2 + 6] = a3.x; s_[8 * i2 + 7] = a3.y;
    }
    uint32_t qa[2][4], oa[2][4];
    frag(sQ(rr), 0, qa[0]); frag(sQ(rr), 1, qa[1]); frag(sD(rr), 0, oa[0]); frag(sD(rr), 1, oa[1]);
    wg_fence();
    mma_rs_n64<0>(s_, qa[0], desc_k64(sKr(st, rr)), 1u);
    mma_rs_n64<0>(s_, qa[1], desc_k64(sKr(st, rr) + 32), 1u);
    mma_rs_n64<0>(dp, oa[0], desc_k64(sVr(st, rr)), 0u);
    mma_rs_n64<0>(dp, oa[1], desc_k64(sVr(st, rr) + 32), 1u);
    wg_commit();
  };
  auto M = [&](int r) {
    const int rr = RW * w + r;
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      const uint32_t a[4] = {da[4 * kk], da[4 * kk + 1], da[4 * kk + 2], da[4 * kk + 3]};
      mma_rs_n32<1>(dq[r], a, desc_mn64(sKr(mst, rr) + kk * 1024, KT * 2), 1u);
    }
    wg_commit();
  };
  auto X = [&](int r, int k_valid) {
    const int q0 = cur_qt * BQ + 16 * wi + g8;
    const bool v0 = (q0 < S), v1 = (q0 + 8 < S);
    const int n = cur_g * QR + RW * w + r;
    const long li = (static_cast<long>(cur_b * N + min(n, N - 1)) * H + cur_h) * S + q0;
    const float lse0 = v0 ? __ldg(LSE + li) : INFINITY;
    const float lse1 = v1 ? __ldg(LSE + li + 8) : INFINITY;
    const float dlt0 = v0 ? __ldg(DELTA + li) : 0.f;
    const float dlt1 = v1 ? __ldg(DELTA + li + 8) : 0.f;
    const float live = (n < N) ? 1.f : 0.f;
    if (k_valid == BK) {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int hf = (i >> 1) & 1;
        const float p = ex2f(fmaf(s_[i], scl, -(hf ? lse1 : lse0)));
        const float d = p * (dp[i] - (hf ? dlt1 : dlt0));
        dp[i] = d;
        db[i] = fmaf(d, live, db[i]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int col = (i >> 2) * 8 + 2 * t4 + (i & 1);
        const int hf = (i >> 1) & 1;
        const bool ok = (col < k_valid);
        const float p = ok ? ex2f(fmaf(s_[i], scl, -(hf ? lse1 : lse0))) : 0.f;
        const float d = ok ? (p * (dp[i] - (hf ? dlt1 : dlt0))) : 0.f;
        dp[i] = d;
        db[i] = fmaf(d, live, db[i]);
      }
    }
  };
  auto pack = [&]() {
#pragma unroll
    for (int i = 0; i < 16; ++i) da[i] = pack2(dp[2 * i], dp[2 * i + 1]);
  };
  auto flush = [&]() {
    if (w == 1) wait(dbe, (dbu & 1) ^ 1);
    else wait(dbx, dbu & 1);
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int row = 16 * wi + g8 + 8 * hf, col = 8 * i + 2 * t4, half = col >> 5, c = (col & 31) >> 2;
        const uint32_t addr = sDB + half * 64 * 128 + row * 128 + ((c ^ (row & 7)) << 4) + (col & 3) * 4;
        float x = 0.f, y = 0.f;
        asm volatile("{ .reg .pred p; setp.eq.s32 p, %3, 0; @p ld.shared.v2.f32 {%0, %1}, [%2]; }\n"
                     : "+f"(x), "+f"(y) : "r"(addr), "r"(w) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n"
                     :: "r"(addr), "f"(x + db[4 * i + 2 * hf]), "f"(y + db[4 * i + 2 * hf + 1]) : "memory");
      }
    if (w == 0) fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(w == 1 ? dbx : dbf);
    ++dbu;
#pragma unroll
    for (int i = 0; i < 32; ++i) db[i] = 0.f;
  };
  auto release = [&]() { fence_proxy_async(); __syncwarp(); if (lane == 0) arrive(se(mst)); if (++mst == NS) mst = 0; };

  int lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
    int b, h, qt, g0, g1, p; decode(t, b, h, qt, g0, g1, p);
    for (int g = g0; g < g1; ++g, ++lt) {
      cur_b = b; cur_h = h; cur_qt = qt; cur_g = g;
      const int q0 = qt * BQ + 16 * wi + g8;
      const bool v0 = (q0 < S), v1 = (q0 + 8 < S);
#pragma unroll
      for (int r = 0; r < RW; ++r) {
#pragma unroll
        for (int i = 0; i < 16; ++i) dq[r][i] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) db[i] = 0.f;
      wait(qf, lt & 1);
      G(0);
      wg_wait<0>();
      fence_regs(s_); fence_regs(dp);
      X(0, min(BK, S));
      pack();
      for (int j = 0; j < ks_total; ++j) {
        const int kv = min(BK, S - j * BK);
#pragma unroll
        for (int r = 1; r < RW; ++r) {
          G(r);
          M(r - 1);
          wg_wait<1>();
          fence_regs(s_); fence_regs(dp);
          X(r, kv);
          wg_wait<0>();
          fence_regs(dq[r - 1]);
          pack();
        }
        flush();
        if (++st == NS) { st = 0; ph ^= 1; }
        if (j + 1 < ks_total) {
          G(0);
          M(RW - 1);
          wg_wait<1>();
          fence_regs(s_); fence_regs(dp);
          X(0, min(BK, S - (j + 1) * BK));
          wg_wait<0>();
          fence_regs(dq[RW - 1]);
          release();
          pack();
        }
      }
      wg_fence();
      M(RW - 1);
      wg_wait<0>();
#pragma unroll
      for (int r = 0; r < RW; ++r) fence_regs(dq[r]);
      release();
      __syncwarp();
      if (lane == 0) arrive(qe);
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        const int n = g * QR + RW * w + r;
        if (n >= N) continue;
        const long rbase = static_cast<long>(row0(b, n)) + q0;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? v1 : v0)) continue;
          uint32_t in[4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            in[i] = pack2(dq[r][4 * i + 2 * hf] * scale, dq[r][4 * i + 2 * hf + 1] * scale);
          const uint4 v = quad_transpose_m(in, lane);
          *reinterpret_cast<uint4*>(DQ + (rbase + 8 * hf) * ldo + h * D + 8 * t4) = v;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 6b. Compact Fringe Backward Query Side (q in [q_start, L), dQ + dbias slab 0).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) ta_short_bwd_q_qtail(
    int B, int N, int H, int L, int q_start, float scl, float scale,
    const bf* __restrict__ Q, const bf* __restrict__ K, const bf* __restrict__ V,
    const bf* __restrict__ SBIAS, const bf* __restrict__ DO_IN,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    float* __restrict__ TARGET_DB, bf* __restrict__ DQ) {
  const int q_len = L - q_start;
  const int q_blks = (q_len + 7) >> 3;
  const int total_warps = B * N * H * q_blks;
  const int wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (wid >= total_warps) return;
  const int lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
  const int qb = wid % q_blks;
  int r = wid / q_blks;
  const int h = r % H; r /= H;
  const int n = r % N; r /= N;
  const int b = r;
  const int qr = q_start + qb * 8 + g8;
  const bool q_live = (qr < L);
  const int ld = H * D;
  const long row_base = static_cast<long>(b * N + n) * L;
  uint32_t qa[2][4], oa[2][4];
#pragma unroll
  for (int kb = 0; kb < 2; ++kb) {
    if (q_live) {
      const bf* qp = Q + (row_base + qr) * ld + h * D + 16 * kb + 2 * t4;
      const bf* op = DO_IN + (row_base + qr) * ld + h * D + 16 * kb + 2 * t4;
      qa[kb][0] = *reinterpret_cast<const uint32_t*>(qp);
      qa[kb][2] = *reinterpret_cast<const uint32_t*>(qp + 8);
      oa[kb][0] = *reinterpret_cast<const uint32_t*>(op);
      oa[kb][2] = *reinterpret_cast<const uint32_t*>(op + 8);
    } else {
      qa[kb][0] = qa[kb][2] = oa[kb][0] = oa[kb][2] = 0u;
    }
    qa[kb][1] = qa[kb][3] = oa[kb][1] = oa[kb][3] = 0u;
  }
  const float lse_v = q_live ? LSE[(static_cast<long>(b * N + n) * H + h) * L + qr] : 0.f;
  const float dlt_v = q_live ? DELTA[(static_cast<long>(b * N + n) * H + h) * L + qr] : 0.f;
  const bf* b_row = q_live ? (SBIAS + (static_cast<long>(b * H + h) * L + qr) * L) : nullptr;
  float* db_row = q_live ? (TARGET_DB + (static_cast<long>(b * H + h) * L + qr) * L) : nullptr;
  float dq[4][4];
#pragma unroll
  for (int d8 = 0; d8 < 4; ++d8) dq[d8][0] = dq[d8][1] = dq[d8][2] = dq[d8][3] = 0.f;
  for (int k0 = 0; k0 < L; k0 += 8) {
    const int kcol = k0 + 2 * t4;
    float st[4] = {-INFINITY, -INFINITY, 0.f, 0.f};
    float dp[4] = {0.f, 0.f, 0.f, 0.f};
    if (q_live) {
      if (kcol < L) st[0] = __bfloat162float(b_row[kcol]);
      if (kcol + 1 < L) st[1] = __bfloat162float(b_row[kcol + 1]);
    }
    const int kk = k0 + g8;
    uint32_t kf[2][2], vf[2][2];
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      if (kk < L) {
        const bf* kp = K + (row_base + kk) * ld + h * D + 16 * kb + 2 * t4;
        const bf* vp = V + (row_base + kk) * ld + h * D + 16 * kb + 2 * t4;
        kf[kb][0] = *reinterpret_cast<const uint32_t*>(kp);
        kf[kb][1] = *reinterpret_cast<const uint32_t*>(kp + 8);
        vf[kb][0] = *reinterpret_cast<const uint32_t*>(vp);
        vf[kb][1] = *reinterpret_cast<const uint32_t*>(vp + 8);
      } else {
        kf[kb][0] = kf[kb][1] = vf[kb][0] = vf[kb][1] = 0u;
      }
      mma_m16n8k16(st, qa[kb], kf[kb]);
      mma_m16n8k16(dp, oa[kb], vf[kb]);
    }
    const float p0 = (q_live && kcol < L) ? ex2f(fmaf(st[0], scl, -lse_v)) : 0.f;
    const float p1 = (q_live && kcol + 1 < L) ? ex2f(fmaf(st[1], scl, -lse_v)) : 0.f;
    const float ds0 = p0 * (dp[0] - dlt_v);
    const float ds1 = p1 * (dp[1] - dlt_v);
    if (q_live) {
      if (kcol < L) atomicAdd(db_row + kcol, ds0);
      if (kcol + 1 < L) atomicAdd(db_row + kcol + 1, ds1);
    }
    uint32_t sa_[4] = {pack2(ds0, ds1), 0u, 0u, 0u};
    const int kk0 = k0 + 2 * t4;
    const bf* kp0 = (kk0 < L) ? (K + (row_base + kk0) * ld + h * D) : nullptr;
    const bf* kp1 = (kk0 + 1 < L) ? (K + (row_base + kk0 + 1) * ld + h * D) : nullptr;
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) {
      const int dc = d8 * 8 + g8;
      const uint32_t kv = static_cast<uint32_t>(kp0 ? __bfloat16_as_ushort(kp0[dc]) : 0u) |
                          (static_cast<uint32_t>(kp1 ? __bfloat16_as_ushort(kp1[dc]) : 0u) << 16);
      uint32_t kbf[2] = {kv, 0u};
      mma_m16n8k16(dq[d8], sa_, kbf);
    }
  }
  if (q_live) {
    uint32_t pk[4];
#pragma unroll
    for (int d8 = 0; d8 < 4; ++d8) pk[d8] = pack2(dq[d8][0] * scale, dq[d8][1] * scale);
    *reinterpret_cast<uint4*>(DQ + (row_base + qr) * ld + h * D + 8 * t4) = quad_transpose_m(pk, lane);
  }
}

__global__ void __launch_bounds__(256) ta_short_reduce_slabs(
    const float* __restrict__ slabs, float* __restrict__ dbias, int P, long elems) {
  for (long i = static_cast<long>(blockIdx.x) * 256 + threadIdx.x; i < elems; i += static_cast<long>(gridDim.x) * 256) {
    float s = 0.f;
    for (int p = 0; p < P; ++p) s += slabs[static_cast<long>(p) * elems + i];
    dbias[i] = s;
  }
}

// ---------------------------------------------------------------------------
// 7. Compact WGMMA Head Backward (handles full 64-row chunks).
// ---------------------------------------------------------------------------
namespace hb {
constexpr int BM = 128, NX = 2, NR = 2;
constexpr int XT = BM * C, HT = BM * 64, THREADS = 384;
constexpr int SMEM = (4 * C * C + NR * HT + NX * XT) * 2 + (NH + 1) * C * 4 + 256;
static_assert(SMEM <= 232448, "smem hb");
}  // namespace hb

template <bool ADD_RES>
__global__ void __launch_bounds__(hb::THREADS, 1) ta_short_head_bwd_wgmma(
    int L, int jb_used, int nchunks, int ntiles, float eps, int tr,
    const __grid_constant__ CUtensorMap d0map,
    const __grid_constant__ CUtensorMap d1map,
    const __grid_constant__ CUtensorMap d2map,
    const __grid_constant__ CUtensorMap d3map,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap pmap,
    const float* __restrict__ DB,
    const float* __restrict__ WB,
    const float* __restrict__ LNW,
    const uint8_t* __restrict__ ROW_VALID) {
  using namespace hb;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sW = sa(raw), sR = sW + 4 * C * C * 2, sX = sR + NR * HT * 2, sP = sX + NX * XT * 2, bar0 = sP + (NH + 1) * C * 4;
  float* prm = reinterpret_cast<float*>(raw + (sP - sW));
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8 + 8 * s; };
  auto xe = [&](int s) { return bar0 + 8 + 8 * (NX + s); };
  auto rf = [&](int s) { return bar0 + 8 + 8 * (2 * NX + s); };
  auto re = [&](int s) { return bar0 + 8 + 8 * (2 * NX + NR + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < (NH + 1) * C; i += THREADS) prm[i] = i < NH * C ? WB[i] : LNW[i - NH * C];
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    for (int k = 0; k < NR; ++k) { bar_init(bars + 1 + 2 * NX + k, 1); bar_init(bars + 1 + 2 * NX + NR + k, 2); }
    bar_init_fence();
  }
  __syncthreads();
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      const CUtensorMap* dm[4] = {&d0map, &d1map, &d2map, &d3map};
      for (int a = 0; a < 4; ++a) prefetch_map(dm[a]);
      prefetch_map(&xmap); prefetch_map(&wmap);
      expect_tx(wf, 4 * C * C * 2);
      for (int kh = 0; kh < 2; ++kh)
        for (int nb = 0; nb < 2; ++nb) load_2d(&wmap, sW + (kh * 4 * C + nb * 256) * 128, wf, kh * 64, nb * 256);
      int xs = 0, xph = 0, rs = 0, rph = 0;
      for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        wait(xe(xs), xph ^ 1);
        expect_tx(xf(xs), XT * 2);
        for (int k = 0; k < 2; ++k) {
          const int cid = min(2 * t + k, nchunks - 1);
          const int bi_c = cid / jb_used, j0 = (cid - bi_c * jb_used) * 64;
          const int b_c = bi_c / L, i_c = bi_c - b_c * L;
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t dst = sX + (xs * XT + kh * BM * 64 + k * 64 * 64) * 2;
            if (tr) load_4d(&xmap, dst, xf(xs), kh * 64, j0, i_c, b_c);
            else load_3d(&xmap, dst, xf(xs), kh * 64, j0, bi_c);
          }
        }
        if (++xs == NX) { xs = 0; xph ^= 1; }
        for (int a = 0; a < 4; ++a)
          for (int kh = 0; kh < 2; ++kh) {
            wait(re(rs), rph ^ 1);
            expect_tx(rf(rs), HT * 2);
            for (int k = 0; k < 2; ++k) {
              const int cid = min(2 * t + k, nchunks - 1);
              const int bi_c = cid / jb_used, j0 = (cid - bi_c * jb_used) * 64;
              load_3d(dm[a], sR + rs * HT * 2 + k * 64 * 128, rf(rs), kh * 64, j0, bi_c);
            }
            if (++rs == NR) { rs = 0; rph ^= 1; }
          }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  wait(wf, 0);
  int xs = 0, xph = 0, rs = 0, rph = 0;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    const int cid_w = 2 * t + w;
    const bool valid_w = (cid_w < nchunks);
    const int c_cl = valid_w ? cid_w : (nchunks - 1);
    const int bi_c = c_cl / jb_used, j0_c = (c_cl - bi_c * jb_used) * 64;
    const int b_c = bi_c / L, i_c = bi_c - b_c * L;
    const int ja_c = j0_c + 16 * wi + g8, jb_c = ja_c + 8;
    float dbv[2][NH];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = hf ? jb_c : ja_c;
      const bool j_ok = valid_w && (j < L);
#pragma unroll
      for (int h = 0; h < NH; ++h)
        dbv[hf][h] = j_ok ? DB[(static_cast<long>(b_c * NH + h) * L + i_c) * L + j] : 0.f;
    }
    float gy[64];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        wait(rf(rs), rph);
        const uint32_t dt = sR + rs * HT * 2 + 64 * w * 128;
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n128<0, 1>(gy, desc_k128(dt + kk * 32),
                            desc_mn128(sW + (a * C + kh * 64 + 16 * kk) * 128, 4 * C * 128),
                            (a | kh | kk) ? 1u : 0u);
        wg_commit();
        wg_wait<0>();
        fence_regs(gy);
        if (T == 0) arrive(re(rs));
        if (++rs == NR) { rs = 0; rph ^= 1; }
      }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = 8 * i + 2 * t4;
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const float2 wv = *reinterpret_cast<const float2*>(prm + h * C + c);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          gy[4 * i + 2 * hf] = fmaf(dbv[hf][h], wv.x, gy[4 * i + 2 * hf]);
          gy[4 * i + 2 * hf + 1] = fmaf(dbv[hf][h], wv.y, gy[4 * i + 2 * hf + 1]);
        }
      }
    }
    wait(xf(xs), xph);
    const uint32_t xst = sX + xs * XT * 2;
    auto chunk = [&](int c16) { return xst + (c16 >> 3) * BM * 128 + lrow * 128 + (((c16 & 7) ^ (lrow & 7)) << 4); };
    uint32_t xa[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) ldsm_x4(chunk(2 * kb + lcol8), xa[kb]);
    float sx[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 v = bf2f(xa[kb][e]); sx[e & 1] += v.x + v.y; }
    const float mu[2] = {quad_sum(sx[0]) * (1.f / C), quad_sum(sx[1]) * (1.f / C)};
    float vx[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 v = bf2f(xa[kb][e]);
        vx[e & 1] += (v.x - mu[e & 1]) * (v.x - mu[e & 1]) + (v.y - mu[e & 1]) * (v.y - mu[e & 1]);
      }
    const float rs_[2] = {rsqrtf(quad_sum(vx[0]) * (1.f / C) + eps), rsqrtf(quad_sum(vx[1]) * (1.f / C) + eps)};
    float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1, c = 8 * i + 2 * t4;
        const float2 gm = *reinterpret_cast<const float2*>(prm + NH * C + c), v = bf2f(xa[kb][e]);
        const float d0 = gy[4 * i + 2 * hf] * gm.x, d1 = gy[4 * i + 2 * hf + 1] * gm.y;
        gy[4 * i + 2 * hf] = d0; gy[4 * i + 2 * hf + 1] = d1;
        m1[hf] += d0 + d1;
        m2[hf] += d0 * (v.x - mu[hf]) * rs_[hf] + d1 * (v.y - mu[hf]) * rs_[hf];
      }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) { m1[hf] = quad_sum(m1[hf]) * (1.f / C); m2[hf] = quad_sum(m2[hf]) * (1.f / C); }
    const bool i_ok = (ROW_VALID == nullptr) || (ROW_VALID[i_c] != 0);
    const bool row_live0 = valid_w && ja_c < L && i_ok && ((ROW_VALID == nullptr) || (ROW_VALID[ja_c] != 0));
    const bool row_live1 = valid_w && jb_c < L && i_ok && ((ROW_VALID == nullptr) || (ROW_VALID[jb_c] != 0));
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t o4[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        const bool rl = hf ? row_live1 : row_live0;
        const float2 v = bf2f(xa[kb][e]);
        const float x0 = (v.x - mu[hf]) * rs_[hf], x1 = (v.y - mu[hf]) * rs_[hf];
        o4[e] = rl ? pack2(rs_[hf] * (gy[4 * i + 2 * hf] - m1[hf] - x0 * m2[hf]),
                           rs_[hf] * (gy[4 * i + 2 * hf + 1] - m1[hf] - x1 * m2[hf]))
                   : 0u;
      }
      stsm_x4(chunk(2 * kb + lcol8), o4[0], o4[1], o4[2], o4[3]);
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (T == 0 && valid_w) {
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = xst + kh * BM * 128 + 64 * w * 128;
        if constexpr (ADD_RES) {
          if (tr) asm volatile("cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.tile.bulk_group [%0, {%2,%3,%4,%5}], [%1];\n"
                               :: "l"(&pmap), "r"(src), "r"(kh * 64), "r"(j0_c), "r"(i_c), "r"(b_c) : "memory");
          else asm volatile("cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [%0, {%2,%3,%4}], [%1];\n"
                            :: "l"(&pmap), "r"(src), "r"(kh * 64), "r"(j0_c), "r"(bi_c) : "memory");
        } else {
          if (tr) store_4d(&pmap, src, kh * 64, j0_c, i_c, b_c);
          else store_3d(&pmap, src, kh * 64, j0_c, bi_c);
        }
      }
      bulk_commit();
      bulk_wait_read<0>();
    }
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(xs));
    if (++xs == NX) { xs = 0; xph ^= 1; }
  }
}

// ---------------------------------------------------------------------------
// 7b. Compact Fringe Head Backward (j in [j_start, L), 16 tokens/warp via mma.sync).
// ---------------------------------------------------------------------------
template <bool ADD_RES>
__global__ void __launch_bounds__(128) ta_short_head_bwd_tail(
    int B, int L, int j_start, float eps, int tr,
    const bf* __restrict__ DQ, const bf* __restrict__ DK, const bf* __restrict__ DV, const bf* __restrict__ DG,
    const float* __restrict__ DB, const bf* __restrict__ X, const bf* __restrict__ W4,
    const float* __restrict__ WB, const float* __restrict__ LNW, const uint8_t* __restrict__ ROW_VALID,
    bf* __restrict__ DPAIR) {
  const int j_len = L - j_start;
  const int total_rows = B * L * j_len;
  const int row_base = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 16;
  if (row_base >= total_rows) return;
  const int lane = threadIdx.x & 31, g8 = lane >> 2, t4 = lane & 3;
  bool rlive[2] = {false, false};
  int b_r[2] = {0, 0}, i_r[2] = {0, 0}, j_r[2] = {0, 0};
  long pidx[2] = {0, 0}, xidx[2] = {0, 0};
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int rr = row_base + g8 + 8 * hf;
    if (rr < total_rows) {
      const int jl = rr % j_len, bi = rr / j_len, b = bi / L, i = bi - b * L, j = j_start + jl;
      b_r[hf] = b; i_r[hf] = i; j_r[hf] = j;
      rlive[hf] = (ROW_VALID == nullptr) || (ROW_VALID[i] != 0 && ROW_VALID[j] != 0);
      pidx[hf] = (static_cast<long>(b) * L + i) * L + j;
      xidx[hf] = (static_cast<long>(b) * L + (tr ? j : i)) * L + (tr ? i : j);
    }
  }
  const bf* ds[4] = {DQ, DK, DV, DG};
  // Pass 1: compute LN statistics (mu, rs) for both rows from X without holding all 128 channels in regs.
  float mu[2] = {0.f, 0.f}, rs[2] = {1.f, 1.f};
  float dbv[2][NH];
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int rr = row_base + g8 + 8 * hf;
    const bool live = (rr < total_rows) && rlive[hf];
    if (live) {
      for (int h = 0; h < NH; ++h)
        dbv[hf][h] = __ldg(DB + (static_cast<long>(b_r[hf] * NH + h) * L + i_r[hf]) * L + j_r[hf]);
    } else {
      for (int h = 0; h < NH; ++h) dbv[hf][h] = 0.f;
    }
    float sx = 0.f;
    if (live) {
      for (int c0 = 2 * t4; c0 < C; c0 += 8) {
        const float2 v = bf2f(__ldg(reinterpret_cast<const uint32_t*>(X + xidx[hf] * C + c0)));
        sx += v.x + v.y;
      }
    }
    mu[hf] = quad_sum(sx) * (1.f / C);
    float vx = 0.f;
    if (live) {
      for (int c0 = 2 * t4; c0 < C; c0 += 8) {
        const float2 v = bf2f(__ldg(reinterpret_cast<const uint32_t*>(X + xidx[hf] * C + c0)));
        const float d0 = v.x - mu[hf], d1 = v.y - mu[hf];
        vx += d0 * d0 + d1 * d1;
      }
    }
    const float vsum = quad_sum(vx);
    rs[hf] = live ? rsqrtf(vsum * (1.f / C) + eps) : 1.f;
  }
  // Pass 2: accumulate m1, m2 for LN backward one 32-col chunk at a time (0 B stack spills!).
  float m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
  auto compute_gy_chunk = [&](int ng, float (&gy)[4][4]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) gy[q][0] = gy[q][1] = gy[q][2] = gy[q][3] = 0.f;
    for (int m = 0; m < 4; ++m) {
      const bf* wm = W4 + static_cast<long>(m) * C * C;
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t da[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int rr = row_base + g8 + 8 * hf;
          if (rr < total_rows && rlive[hf]) {
            const bf* dp = ds[m] + pidx[hf] * C;
            da[hf] = __ldg(reinterpret_cast<const uint32_t*>(dp + 16 * kb + 2 * t4));
            da[2 + hf] = __ldg(reinterpret_cast<const uint32_t*>(dp + 16 * kb + 8 + 2 * t4));
          }
        }
        const int k0 = 16 * kb + 2 * t4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int col = 32 * ng + 8 * q + g8;
          const uint16_t b0 = __bfloat16_as_ushort(__ldg(wm + (k0 + 0) * C + col));
          const uint16_t b1 = __bfloat16_as_ushort(__ldg(wm + (k0 + 1) * C + col));
          const uint16_t b2 = __bfloat16_as_ushort(__ldg(wm + (k0 + 8) * C + col));
          const uint16_t b3 = __bfloat16_as_ushort(__ldg(wm + (k0 + 9) * C + col));
          uint32_t bf2[2] = {static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                             static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16)};
          mma_m16n8k16(gy[q], da, bf2);
        }
      }
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (!rlive[hf]) continue;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int col = 32 * ng + 8 * q + 2 * t4;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          const float2 wv = __ldg(reinterpret_cast<const float2*>(WB + h * C + col));
          gy[q][2 * hf] = fmaf(dbv[hf][h], wv.x, gy[q][2 * hf]);
          gy[q][2 * hf + 1] = fmaf(dbv[hf][h], wv.y, gy[q][2 * hf + 1]);
        }
      }
    }
  };
  for (int ng = 0; ng < 4; ++ng) {
    float gy[4][4];
    compute_gy_chunk(ng, gy);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (!rlive[hf]) continue;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int col = 32 * ng + 8 * q + 2 * t4;
        const float2 xv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(X + xidx[hf] * C + col)));
        const float2 gm = __ldg(reinterpret_cast<const float2*>(LNW + col));
        const float d0 = gy[q][2 * hf] * gm.x, d1 = gy[q][2 * hf + 1] * gm.y;
        m1[hf] += d0 + d1;
        m2[hf] += d0 * (xv.x - mu[hf]) * rs[hf] + d1 * (xv.y - mu[hf]) * rs[hf];
      }
    }
  }
  m1[0] = quad_sum(m1[0]) * (1.f / C); m1[1] = quad_sum(m1[1]) * (1.f / C);
  m2[0] = quad_sum(m2[0]) * (1.f / C); m2[1] = quad_sum(m2[1]) * (1.f / C);
  // Pass 3: emit LN backward + optional residual seed one 32-col chunk at a time.
  for (int ng = 0; ng < 4; ++ng) {
    float gy[4][4];
    compute_gy_chunk(ng, gy);
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int rr = row_base + g8 + 8 * hf;
      if (rr >= total_rows) continue;
      if (!rlive[hf]) {
        *reinterpret_cast<uint4*>(DPAIR + xidx[hf] * C + 32 * ng + 8 * t4) = make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      uint32_t pk[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int col = 32 * ng + 8 * q + 2 * t4;
        const float2 xv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(X + xidx[hf] * C + col)));
        const float2 gm = __ldg(reinterpret_cast<const float2*>(LNW + col));
        const float x0 = (xv.x - mu[hf]) * rs[hf], x1 = (xv.y - mu[hf]) * rs[hf];
        float r0 = rs[hf] * (gy[q][2 * hf] * gm.x - m1[hf] - x0 * m2[hf]);
        float r1 = rs[hf] * (gy[q][2 * hf + 1] * gm.y - m1[hf] - x1 * m2[hf]);
        if constexpr (ADD_RES) {
          const float2 pv = bf2f(*reinterpret_cast<const uint32_t*>(DPAIR + xidx[hf] * C + col));
          r0 = bf16_rn(r0) + pv.x;
          r1 = bf16_rn(r1) + pv.y;
        }
        pk[q] = pack2(r0, r1);
      }
      *reinterpret_cast<uint4*>(DPAIR + xidx[hf] * C + 32 * ng + 8 * t4) = quad_transpose_m(pk, lane);
    }
  }
}

__global__ void __launch_bounds__(128) ta_short_any_live(
    const uint8_t* __restrict__ mask_u8, int L, int* __restrict__ out) {
  int live = 0;
  if (mask_u8 == nullptr) {
    live = 1;
  } else {
    for (int i = threadIdx.x; i < L; i += blockDim.x) {
      if (mask_u8[i] != 0) live = 1;
    }
  }
  live = __syncthreads_or(live);
  if (threadIdx.x == 0) out[0] = live;
}

}  // namespace tc2::sm90a_short::ta
