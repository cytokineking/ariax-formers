// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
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
  auto encode_fn = tma_encoder();
  if (encode_fn == nullptr) {
    fprintf(stderr, "sm90a_short ta: missing cuTensorMapEncodeTiled symbol (%s)\n", what);
    return false;
  }
  constexpr int kRankStrides = (R > 1) ? (R - 1) : 1;
  uint64_t shape[R]{};
  uint32_t tile[R]{};
  uint32_t step[R]{};
  uint64_t pitch_bytes[kRankStrides]{};
  for (int axis = 0; axis < R; ++axis) {
    shape[axis] = dims[axis];
    tile[axis] = box[axis];
    step[axis] = 1u;
  }
  for (int axis = 0; axis < R - 1; ++axis) {
    pitch_bytes[axis] = strides_el[axis] * static_cast<uint64_t>(esize);
  }
  alignas(64) CUtensorMap desc{};
  const CUresult status = encode_fn(
      &desc, dt, static_cast<cuuint32_t>(R), const_cast<void*>(base),
      shape, pitch_bytes, tile, step,
      CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS) {
    fprintf(stderr, "sm90a_short ta: tensor map encode failed for %s (err=%d)\n",
            what, static_cast<int>(status));
    return false;
  }
  *out = desc;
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
__device__ __forceinline__ void reduce_add_3d(
    const void* tmap, uint32_t smem_ptr, int x, int y, int z) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group "
      "[%0, {%2, %3, %4}], [%1];\n"
      :: "l"(tmap), "r"(smem_ptr), "r"(x), "r"(y), "r"(z) : "memory");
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
template <int N>
__device__ __forceinline__ void fence_regs(float (&vals)[N]) {
#pragma unroll
  for (int idx = 0; idx < N; ++idx) asm volatile("" : "+f"(vals[idx]) :: "memory");
}
template <int N>
__device__ __forceinline__ void fence_regs(uint32_t (&vals)[N]) {
#pragma unroll
  for (int idx = 0; idx < N; ++idx) asm volatile("" : "+r"(vals[idx]) :: "memory");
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
__device__ __forceinline__ float sigmoid_t(float val) {
  float half_tanh;
  const float scaled = 0.5f * val;
  asm("tanh.approx.f32 %0, %1;" : "=f"(half_tanh) : "f"(scaled));
  return fmaf(half_tanh, 0.5f, 0.5f);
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
__device__ __forceinline__ float quad_sum(float val) {
  const float pair = val + __shfl_xor_sync(0xffffffffu, val, 1);
  return pair + __shfl_xor_sync(0xffffffffu, pair, 2);
}
__device__ __forceinline__ float quad_max(float val) {
  const float pair = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
  return fmaxf(pair, __shfl_xor_sync(0xffffffffu, pair, 2));
}
// XOR-involution 4x4 register transpose across each 4-lane quad: out_q[p] = in_p[q].
template <bool QUAD_ONLY_MASK>
__device__ __forceinline__ uint4 transpose_quad_4x4(const uint32_t (&src)[4], int lane_id) {
  const int t4 = lane_id & 3;
  const uint32_t sync_mask = QUAD_ONLY_MASK ? (0xfu << static_cast<uint32_t>(lane_id & ~3)) : 0xffffffffu;
  uint32_t outw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int sidx = (t4 - k) & 3, didx = (t4 + k) & 3;
    uint32_t send = src[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) send = (sidx == i) ? src[i] : send;
    const uint32_t recv = __shfl_sync(sync_mask, send, (lane_id & ~3) | didx);
#pragma unroll
    for (int i = 0; i < 4; ++i) if (didx == i) outw[i] = recv;
  }
  return make_uint4(outw[0], outw[1], outw[2], outw[3]);
}
__device__ __forceinline__ uint4 quad_transpose(const uint32_t (&in)[4], int lane) {
  return transpose_quad_4x4<false>(in, lane);
}
__device__ __forceinline__ uint4 quad_transpose_m(const uint32_t (&in)[4], int lane) {
  return transpose_quad_4x4<true>(in, lane);
}

// ---------------------------------------------------------------------------
// Ariax Bio Hopper SM90A tile-coordinate, swizzle, ring, and fragment helpers
// ---------------------------------------------------------------------------
struct RingCursor {
  int slot;
  int phase;
  __device__ __forceinline__ void step(int stages) {
    ++slot;
    if (slot == stages) {
      slot = 0;
      phase ^= 1;
    }
  }
};

struct WgLaneMap {
  int wg_slot;
  int wg_tid;
  int warp_in_wg;
  int lane;
  int group;
  int sub;
  int m_row;
  int m_col8;
  __device__ __forceinline__ static WgLaneMap make(int tid, int wg, bool include_wg_row) {
    const int ln = tid & 31;
    const int local = tid - (wg << 7);
    const int wi = local >> 5;
    const int base_row = include_wg_row ? ((wg - 1) * 64) : 0;
    const int r = base_row + wi * 16 + (ln & 7) + (((ln >> 3) & 1) << 3);
    return {wg - 1, local, wi, ln, ln >> 2, ln & 3, r, ln >> 4};
  }
};

struct ChunkGeom {
  int chunk_id;
  int batch_row;
  int batch;
  int row_i;
  int col_j0;
  bool valid;
};

__device__ __forceinline__ ChunkGeom decode_chunk_geom(
    int raw_cid, int nchunks, int jb_used, int L) {
  const bool valid = (raw_cid < nchunks);
  const int cid = valid ? raw_cid : (nchunks - 1);
  const int bi = cid / jb_used;
  const int j0 = (cid - bi * jb_used) * 64;
  const int b = bi / L;
  const int i = bi - b * L;
  return {cid, bi, b, i, j0, valid};
}

__device__ __forceinline__ uint32_t swizzled_tile128_addr(
    uint32_t tile_base, int bm_rows, int row, int col16) {
  const uint32_t plane = static_cast<uint32_t>(col16 >> 3) * static_cast<uint32_t>(bm_rows * 128);
  const uint32_t swz = static_cast<uint32_t>((col16 & 7) ^ (row & 7)) << 4;
  return tile_base + plane + static_cast<uint32_t>(row) * 128u + swz;
}

__device__ __forceinline__ void emit_bf16_tile_128(
    uint32_t tile_base, int bm_rows, const WgLaneMap& lm, const float (&acc)[64]) {
#pragma unroll
  for (int seg = 0; seg < 8; ++seg) {
    const int col16 = (seg << 1) + lm.m_col8;
    const uint32_t p0 = pack2(acc[seg * 8 + 0], acc[seg * 8 + 1]);
    const uint32_t p1 = pack2(acc[seg * 8 + 2], acc[seg * 8 + 3]);
    const uint32_t p2 = pack2(acc[seg * 8 + 4], acc[seg * 8 + 5]);
    const uint32_t p3 = pack2(acc[seg * 8 + 6], acc[seg * 8 + 7]);
    stsm_x4(swizzled_tile128_addr(tile_base, bm_rows, lm.m_row, col16), p0, p1, p2, p3);
  }
}

template <int N_WORDS>
__device__ __forceinline__ void load_bias_sw128(
    uint32_t row_base, int col8, int row_xor, bool transpose, float (&dst)[N_WORDS]) {
  constexpr int kSteps = (N_WORDS + 7) / 8;
#pragma unroll
  for (int step = 0; step < kSteps; ++step) {
    uint32_t raw4[4];
    if (!transpose) {
      const uint32_t col_swz = static_cast<uint32_t>(((step * 2 + col8) & 7) ^ row_xor) << 4;
      ldsm_x4(row_base + col_swz, raw4);
    } else {
      const int qrow = step * 16 + row_xor;
      const uint32_t col_swz = static_cast<uint32_t>(col8 ^ (qrow & 7)) << 4;
      ldsm_x4_t(row_base + static_cast<uint32_t>(qrow) * 128u + col_swz, raw4);
    }
    const float2 v0 = bf2f(raw4[0]);
    const float2 v1 = bf2f(raw4[1]);
    const float2 v2 = bf2f(raw4[2]);
    const float2 v3 = bf2f(raw4[3]);
    dst[step * 8 + 0] = v0.x;
    dst[step * 8 + 1] = v0.y;
    dst[step * 8 + 2] = v1.x;
    dst[step * 8 + 3] = v1.y;
    if constexpr (N_WORDS > 4) {
      dst[step * 8 + 4] = v2.x;
      dst[step * 8 + 5] = v2.y;
      dst[step * 8 + 6] = v3.x;
      dst[step * 8 + 7] = v3.y;
    }
  }
}

__device__ __forceinline__ void apply_ln_fwd_pair(
    const uint32_t (&x_frag)[8][4], uint32_t (&y_frag)[8][4],
    const float* gamma_beta, int sub4, float eps, bool live0, bool live1) {
  float sum_pair[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 lo0 = bf2f(x_frag[kb][0]), lo1 = bf2f(x_frag[kb][2]);
    const float2 hi0 = bf2f(x_frag[kb][1]), hi1 = bf2f(x_frag[kb][3]);
    sum_pair[0] += (lo0.x + lo0.y) + (lo1.x + lo1.y);
    sum_pair[1] += (hi0.x + hi0.y) + (hi1.x + hi1.y);
  }
  const float inv_c = 1.f / static_cast<float>(C);
  const float mean0 = quad_sum(sum_pair[0]) * inv_c;
  const float mean1 = quad_sum(sum_pair[1]) * inv_c;
  float var_pair[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 lo0 = bf2f(x_frag[kb][0]), lo1 = bf2f(x_frag[kb][2]);
    const float2 hi0 = bf2f(x_frag[kb][1]), hi1 = bf2f(x_frag[kb][3]);
    const float dx0 = lo0.x - mean0, dy0 = lo0.y - mean0, dx1 = lo1.x - mean0, dy1 = lo1.y - mean0;
    const float ex0 = hi0.x - mean1, ey0 = hi0.y - mean1, ex1 = hi1.x - mean1, ey1 = hi1.y - mean1;
    var_pair[0] += ((dx0 * dx0 + dy0 * dy0) + dx1 * dx1) + dy1 * dy1;
    var_pair[1] += ((ex0 * ex0 + ey0 * ey0) + ex1 * ex1) + ey1 * ey1;
  }
  const float rstd0 = rsqrtf(quad_sum(var_pair[0]) * inv_c + eps);
  const float rstd1 = rsqrtf(quad_sum(var_pair[1]) * inv_c + eps);
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
    for (int col_grp = 0; col_grp < 2; ++col_grp) {
      const int ch = kb * 16 + col_grp * 8 + sub4 * 2;
      const float2 gm = *reinterpret_cast<const float2*>(gamma_beta + ch);
      const float2 bt = *reinterpret_cast<const float2*>(gamma_beta + C + ch);
      const float2 r0 = bf2f(x_frag[kb][col_grp * 2 + 0]);
      const float2 r1 = bf2f(x_frag[kb][col_grp * 2 + 1]);
      const float n0x = fmaf((r0.x - mean0) * rstd0, gm.x, bt.x);
      const float n0y = fmaf((r0.y - mean0) * rstd0, gm.y, bt.y);
      const float n1x = fmaf((r1.x - mean1) * rstd1, gm.x, bt.x);
      const float n1y = fmaf((r1.y - mean1) * rstd1, gm.y, bt.y);
      y_frag[kb][col_grp * 2 + 0] = live0 ? pack2(n0x, n0y) : 0u;
      y_frag[kb][col_grp * 2 + 1] = live1 ? pack2(n1x, n1y) : 0u;
    }
  }
}

__device__ __forceinline__ void apply_ln_bwd_store(
    uint32_t x_tile_base, int bm_rows, const WgLaneMap& lm,
    float (&gy)[64], const float* gamma_ptr, float eps, bool live0, bool live1) {
  uint32_t x_frag[8][4];
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    ldsm_x4(swizzled_tile128_addr(x_tile_base, bm_rows, lm.m_row, kb * 2 + lm.m_col8), x_frag[kb]);
  }
  const float inv_c = 1.f / static_cast<float>(C);
  float acc_mu[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
      const float2 xv = bf2f(x_frag[kb][elem]);
      acc_mu[elem & 1] += xv.x + xv.y;
    }
  }
  const float mean[2] = {quad_sum(acc_mu[0]) * inv_c, quad_sum(acc_mu[1]) * inv_c};
  float acc_var[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
      const int rh = elem & 1;
      const float2 xv = bf2f(x_frag[kb][elem]);
      const float d0 = xv.x - mean[rh];
      const float d1 = xv.y - mean[rh];
      acc_var[rh] += d0 * d0 + d1 * d1;
    }
  }
  const float rstd[2] = {
      rsqrtf(quad_sum(acc_var[0]) * inv_c + eps),
      rsqrtf(quad_sum(acc_var[1]) * inv_c + eps)};
  float c1[2] = {0.f, 0.f};
  float c2[2] = {0.f, 0.f};
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
      const int seg = kb * 2 + (elem >> 1);
      const int rh = elem & 1;
      const int col = seg * 8 + lm.sub * 2;
      const float2 gm = *reinterpret_cast<const float2*>(gamma_ptr + col);
      const float2 xv = bf2f(x_frag[kb][elem]);
      const float g0 = gy[seg * 4 + rh * 2 + 0] * gm.x;
      const float g1 = gy[seg * 4 + rh * 2 + 1] * gm.y;
      gy[seg * 4 + rh * 2 + 0] = g0;
      gy[seg * 4 + rh * 2 + 1] = g1;
      c1[rh] += g0 + g1;
      c2[rh] += (g0 * (xv.x - mean[rh])) * rstd[rh]
              + (g1 * (xv.y - mean[rh])) * rstd[rh];
    }
  }
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    c1[rh] = quad_sum(c1[rh]) * inv_c;
    c2[rh] = quad_sum(c2[rh]) * inv_c;
  }
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    uint32_t out4[4];
#pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
      const int seg = kb * 2 + (elem >> 1);
      const int rh = elem & 1;
      const bool row_ok = (rh != 0) ? live1 : live0;
      if (!row_ok) {
        out4[elem] = 0u;
        continue;
      }
      const float2 xv = bf2f(x_frag[kb][elem]);
      const float xh0 = (xv.x - mean[rh]) * rstd[rh];
      const float xh1 = (xv.y - mean[rh]) * rstd[rh];
      const float dx0 = rstd[rh] * (gy[seg * 4 + rh * 2 + 0] - c1[rh] - xh0 * c2[rh]);
      const float dx1 = rstd[rh] * (gy[seg * 4 + rh * 2 + 1] - c1[rh] - xh1 * c2[rh]);
      out4[elem] = pack2(dx0, dx1);
    }
    stsm_x4(swizzled_tile128_addr(x_tile_base, bm_rows, lm.m_row, kb * 2 + lm.m_col8),
            out4[0], out4[1], out4[2], out4[3]);
  }
}

__device__ __forceinline__ void store_head_row_bf16(
    bf* dst_base, long row_idx, long row_stride, int head_idx,
    const float (&acc)[16], float scale_val, int half, const WgLaneMap& lm) {
  uint32_t packed[4];
#pragma unroll
  for (int grp = 0; grp < 4; ++grp) {
    const float v0 = acc[grp * 4 + half * 2 + 0] * scale_val;
    const float v1 = acc[grp * 4 + half * 2 + 1] * scale_val;
    packed[grp] = pack2(v0, v1);
  }
  const uint4 transposed = quad_transpose_m(packed, lm.lane);
  const long elem_off = (row_idx + static_cast<long>(half * 8)) * row_stride +
                        static_cast<long>(head_idx * D + lm.sub * 8);
  *reinterpret_cast<uint4*>(dst_base + elem_off) = transposed;
}

template <int N_SCORES, typename ReleaseFn>
__device__ __forceinline__ void online_softmax_update(
    float (&scores)[N_SCORES], float (&max_row)[2], float (&out_acc)[20],
    float scale_log2, int valid_cols, bool wait_prior_pv,
    ReleaseFn&& release_kv_cb) {
  constexpr int kGroups = N_SCORES / 4;
  const int sub4 = threadIdx.x & 3;
  float tile_max0 = -INFINITY;
  float tile_max1 = -INFINITY;
#pragma unroll
  for (int grp = 0; grp < kGroups; ++grp) {
    const int col = grp * 8 + sub4 * 2;
    const float a0 = (col < valid_cols) ? scores[grp * 4 + 0] : -INFINITY;
    const float a1 = (col + 1 < valid_cols) ? scores[grp * 4 + 1] : -INFINITY;
    const float b0 = (col < valid_cols) ? scores[grp * 4 + 2] : -INFINITY;
    const float b1 = (col + 1 < valid_cols) ? scores[grp * 4 + 3] : -INFINITY;
    tile_max0 = fmaxf(tile_max0, fmaxf(a0, a1));
    tile_max1 = fmaxf(tile_max1, fmaxf(b0, b1));
  }
  tile_max0 = quad_max(tile_max0) * scale_log2;
  tile_max1 = quad_max(tile_max1) * scale_log2;
  const bool shift0 = (tile_max0 > max_row[0] + kTau);
  const bool shift1 = (tile_max1 > max_row[1] + kTau);
  const float new_m0 = shift0 ? tile_max0 : max_row[0];
  const float new_m1 = shift1 ? tile_max1 : max_row[1];
  const float corr0 = shift0 ? ex2f(max_row[0] - new_m0) : 1.f;
  const float corr1 = shift1 ? ex2f(max_row[1] - new_m1) : 1.f;
  const float neg_m0 = (new_m0 > -INFINITY) ? -new_m0 : 0.f;
  const float neg_m1 = (new_m1 > -INFINITY) ? -new_m1 : 0.f;
#pragma unroll
  for (int grp = 0; grp < kGroups; ++grp) {
    const int col = grp * 8 + sub4 * 2;
    const bool ok0 = (col < valid_cols);
    const bool ok1 = (col + 1 < valid_cols);
    scores[grp * 4 + 0] = ok0 ? ex2f(fmaf(scores[grp * 4 + 0], scale_log2, neg_m0)) : 0.f;
    scores[grp * 4 + 1] = ok1 ? ex2f(fmaf(scores[grp * 4 + 1], scale_log2, neg_m0)) : 0.f;
    scores[grp * 4 + 2] = ok0 ? ex2f(fmaf(scores[grp * 4 + 2], scale_log2, neg_m1)) : 0.f;
    scores[grp * 4 + 3] = ok1 ? ex2f(fmaf(scores[grp * 4 + 3], scale_log2, neg_m1)) : 0.f;
  }
  if (wait_prior_pv) {
    wg_wait<0>();
    fence_regs(out_acc);
    release_kv_cb();
  }
  if (__any_sync(0xffffffffu, shift0 | shift1)) {
#pragma unroll
    for (int blk = 0; blk < 5; ++blk) {
      out_acc[blk * 4 + 0] *= corr0;
      out_acc[blk * 4 + 1] *= corr0;
      out_acc[blk * 4 + 2] *= corr1;
      out_acc[blk * 4 + 3] *= corr1;
    }
    max_row[0] = new_m0;
    max_row[1] = new_m1;
  }
}

// ---------------------------------------------------------------------------
// 1. Compact WGMMA Front (handles full 64-row chunks jb in [0, JB_USED)).
//    Stores exact unpadded [B, L, L, 128] Q/K/V/G and [B, 4, L, L] sbias.
// ---------------------------------------------------------------------------
namespace fr {
constexpr int BM = 128, NX = 2, XT = BM * C, WT = 4 * C * C, WBT = 16 * C;
constexpr int THREADS = 384;
constexpr int SMEM = 1024 + (WT + WBT + NX * XT) * 2 + 2 * C * 4 + 256;
static_assert(SMEM <= 232448, "smem fr");
}  // namespace fr

__global__ void __launch_bounds__(fr::THREADS, 1) ta_short_front_wgmma(
    int L, int jb_used, int nchunks, int ntiles, float eps, float inv_scale, int tr,
    const __grid_constant__ CUtensorMap tma_x, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_wb,
    const float* __restrict__ LNW, const float* __restrict__ LNB,
    const uint8_t* __restrict__ MASK,
    const __grid_constant__ CUtensorMap tma_q, const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v, const __grid_constant__ CUtensorMap tma_g,
    bf* __restrict__ BIAS,
    const int* __restrict__ ANY_LIVE) {
  extern __shared__ __align__(1024) unsigned char dyn_smem[];
  const uint32_t align_pad = (1024u - (sa(dyn_smem) & 1023u)) & 1023u;
  unsigned char* arena = dyn_smem + align_pad;
  const uint32_t base_w = sa(arena);
  const uint32_t base_wb = base_w + fr::WT * 2u;
  const uint32_t base_x = base_wb + fr::WBT * 2u;
  const uint32_t base_ln = base_x + fr::NX * fr::XT * 2u;
  const uint32_t base_bar = base_ln + 2u * C * 4u;
  float* ln_params = reinterpret_cast<float*>(arena + (base_ln - base_w));

  const uint32_t bar_w_ready = base_bar;
  auto bar_x_full = [&](int stage) { return base_bar + 8u * static_cast<uint32_t>(1 + stage); };
  auto bar_x_free = [&](int stage) { return base_bar + 8u * static_cast<uint32_t>(1 + fr::NX + stage); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid < 2 * C) {
    ln_params[tid] = (tid < C) ? LNW[tid] : LNB[tid - C];
  }
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_w));
    bar_init(bar_arr, 1u);
    for (int stage = 0; stage < fr::NX; ++stage) {
      bar_init(bar_arr + 1 + stage, 1u);
      bar_init(bar_arr + 1 + fr::NX + stage, 8u);
    }
    bar_init_fence();
  }
  __syncthreads();

  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_x);
      prefetch_map(&tma_w);
      prefetch_map(&tma_wb);
      expect_tx(bar_w_ready, static_cast<uint32_t>((fr::WT + fr::WBT) * 2));
      for (int kh = 0; kh < 2; ++kh) {
        for (int blk = 0; blk < 2; ++blk) {
          const uint32_t w_dst = base_w + static_cast<uint32_t>((kh * 4 * C + blk * 256) * 128);
          load_2d(&tma_w, w_dst, bar_w_ready, kh * 64, blk * 256);
        }
        load_2d(&tma_wb, base_wb + static_cast<uint32_t>(kh * 16 * 128), bar_w_ready, kh * 64, 0);
      }
      RingCursor prod{0, 0};
      for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
        wait(bar_x_free(prod.slot), static_cast<uint32_t>(prod.phase ^ 1));
        expect_tx(bar_x_full(prod.slot), static_cast<uint32_t>(fr::XT * 2));
        for (int half = 0; half < 2; ++half) {
          const ChunkGeom cg = decode_chunk_geom(tile_idx * 2 + half, nchunks, jb_used, L);
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t x_dst = base_x + static_cast<uint32_t>(
                (prod.slot * fr::XT + kh * fr::BM * 64 + half * 64 * 64) * 2);
            if (tr != 0) {
              load_4d(&tma_x, x_dst, bar_x_full(prod.slot), kh * 64, cg.col_j0, cg.row_i, cg.batch);
            } else {
              load_3d(&tma_x, x_dst, bar_x_full(prod.slot), kh * 64, cg.col_j0, cg.batch_row);
            }
          }
        }
        prod.step(fr::NX);
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, true);
  wait(bar_w_ready, 0u);
  const CUtensorMap* out_maps[4] = {&tma_q, &tma_k, &tma_v, &tma_g};
  RingCursor cons{0, 0};

  for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
    wait(bar_x_full(cons.slot), static_cast<uint32_t>(cons.phase));
    const uint32_t stage_x = base_x + static_cast<uint32_t>(cons.slot * fr::XT * 2);
    uint32_t x_frag[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(swizzled_tile128_addr(stage_x, fr::BM, lm.m_row, kb * 2 + lm.m_col8), x_frag[kb]);
    }
    const ChunkGeom cg = decode_chunk_geom(tile_idx * 2 + lm.wg_slot, nchunks, jb_used, L);
    const int j_lo = cg.col_j0 + lm.warp_in_wg * 16 + lm.group;
    const int j_hi = j_lo + 8;
    const bool i_valid = (MASK == nullptr) || (MASK[cg.batch * L + cg.row_i] != 0);
    const bool live_lo = cg.valid && (j_lo < L) && i_valid &&
                         ((MASK == nullptr) || (MASK[cg.batch * L + j_lo] != 0));
    const bool live_hi = cg.valid && (j_hi < L) && i_valid &&
                         ((MASK == nullptr) || (MASK[cg.batch * L + j_hi] != 0));
    uint32_t norm_frag[8][4];
    apply_ln_fwd_pair(x_frag, norm_frag, ln_params, lm.sub, eps, live_lo, live_hi);

    float proj_acc[2][64];
    auto dispatch_proj = [&](float (&dst)[64], int proj_id) __attribute__((always_inline)) {
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t w_off = static_cast<uint32_t>(((kb >> 2) * 4 * C + proj_id * C) * 128 + (kb & 3) * 32);
        mma_rs_n128<0>(dst, norm_frag[kb], desc_k128(base_w + w_off), kb ? 1u : 0u);
      }
      wg_commit();
    };
    dispatch_proj(proj_acc[0], 0);
#pragma unroll
    for (int proj_id = 0; proj_id < 4; ++proj_id) {
      float (&cur_acc)[64] = proj_acc[proj_id & 1];
      if (proj_id + 1 < 4) {
        dispatch_proj(proj_acc[(proj_id + 1) & 1], proj_id + 1);
        wg_wait<1>();
      } else {
        wg_wait<0>();
      }
      fence_regs(cur_acc);
      if (proj_id > 0) {
        if (lm.wg_tid == 0) bulk_wait_read<0>();
        named_sync(3 + lm.wg_slot, 128);
      }
      emit_bf16_tile_128(stage_x, fr::BM, lm, cur_acc);
      fence_proxy_async();
      named_sync(3 + lm.wg_slot, 128);
      if (lm.wg_tid == 0 && cg.valid) {
        for (int kh = 0; kh < 2; ++kh) {
          const uint32_t store_src = stage_x + static_cast<uint32_t>(kh * fr::BM * 128 + lm.wg_slot * 64 * 128);
          store_3d(out_maps[proj_id], store_src, kh * 64, cg.col_j0, cg.batch_row);
        }
        bulk_commit();
      }
    }

    float bias_acc[8];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint32_t wb_off = static_cast<uint32_t>((kb >> 2) * 16 * 128 + (kb & 3) * 32);
      mma_rs_n16<0>(bias_acc, norm_frag[kb], desc_k128(base_wb + wb_off), kb ? 1u : 0u);
    }
    wg_commit();
    wg_wait<0>();
    fence_regs(bias_acc);
    if (lm.sub < 2 && cg.valid) {
      const bool none_live = (ANY_LIVE != nullptr && *ANY_LIVE == 0);
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int j_col = (rh != 0) ? j_hi : j_lo;
        if (j_col >= L) continue;
        const bool keep_col = (MASK == nullptr) || (MASK[cg.batch * L + j_col] != 0) ||
                              (j_col == 0 && none_live);
        const long base_idx = (static_cast<long>(cg.batch * NH) * L + cg.row_i) * L + j_col;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int h_idx = lm.sub * 2 + e;
          const float out_b = keep_col ? (bias_acc[rh * 2 + e] * inv_scale) : -INFINITY;
          BIAS[base_idx + static_cast<long>(h_idx) * L * L] = __float2bfloat16_rn(out_b);
        }
      }
    }

    if (lm.wg_tid == 0 && cg.valid) bulk_wait_read<0>();
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(cons.slot));
    cons.step(fr::NX);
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
constexpr int BM = 64, BN = 64;
constexpr int R = 2, NKV = 3, NB = 2;
constexpr int THREADS = 384;
constexpr int QT = BM * D;
constexpr int KVT = BN * D;
constexpr int BT = BM * BN;
constexpr int STG = 3 * KVT;
constexpr int SMEM_BYTES_BASE = 1024 + 256;
constexpr int SMEM = SMEM_BYTES_BASE + (NB * BT + R * QT + NKV * R * STG) * 2;
static_assert(SMEM <= 232448, "smem f64");
}  // namespace f64

// TAIL_N: 0 (no tail), 8, 16, 32, or 64 (covers any L % 64 in {0,8,16,24,32,40,48,56}).
template <int TAIL_N, bool SAVE_LSE>
__global__ void __launch_bounds__(f64::THREADS, 1) ta_short_fwd_wgmma64(
    int N, int H, int S, int qt_used, int nk_full, int tail_k, int ntasks, float scl,
    const __grid_constant__ CUtensorMap tma_q, const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v, const __grid_constant__ CUtensorMap tma_b,
    bf* __restrict__ OUT,
    float* __restrict__ LSE,
    int* __restrict__ FLAGS) {
  constexpr bool kHasTail = (TAIL_N > 0);
  const int nk_total = nk_full + (kHasTail ? 1 : 0);
  const int num_groups = (N + f64::R - 1) / f64::R;
  extern __shared__ __align__(1024) unsigned char dyn_smem[];
  unsigned char* arena = dyn_smem + ((1024u - (sa(dyn_smem) & 1023u)) & 1023u);
  const uint32_t base_b = sa(arena);
  const uint32_t base_q = base_b + f64::NB * f64::BT * 2u;
  const uint32_t base_kv = base_q + f64::R * f64::QT * 2u;
  const uint32_t base_bar = base_kv + f64::NKV * f64::R * f64::STG * 2u;

  const uint32_t bar_q_full = base_bar;
  const uint32_t bar_q_free = base_bar + 8u;
  auto bar_kv_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + s); };
  auto bar_kv_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + f64::NKV + s); };
  auto bar_b_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + 2 * f64::NKV + s); };
  auto bar_b_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + 2 * f64::NKV + f64::NB + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  constexpr int kOnesWords = f64::KVT / 2;
  for (int idx = tid; idx < f64::NKV * f64::R * kOnesWords; idx += f64::THREADS) {
    const int stage_row = idx / kOnesWords;
    const int elem = idx - stage_row * kOnesWords;
    uint32_t* ones_ptr = reinterpret_cast<uint32_t*>(
        arena + (base_kv - base_b) + static_cast<uint32_t>((stage_row * f64::STG + 2 * f64::KVT) * 2));
    ones_ptr[elem] = 0x3F803F80u;  // packed BF16 (1.0f, 1.0f) for fused denominator accumulation
  }
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_b));
    bar_init(bar_arr, 1u);
    bar_init(bar_arr + 1, 8u);
    for (int s = 0; s < f64::NKV; ++s) {
      bar_init(bar_arr + 2 + s, 1u);
      bar_init(bar_arr + 2 + f64::NKV + s, 8u);
    }
    for (int s = 0; s < f64::NB; ++s) {
      bar_init(bar_arr + 2 + 2 * f64::NKV + s, 1u);
      bar_init(bar_arr + 2 + 2 * f64::NKV + f64::NB + s, 8u);
    }
    bar_init_fence();
  }
  fence_proxy_async();
  __syncthreads();

  auto unpack_task = [&](int task, int& batch, int& head, int& qtile, int& grp) {
    qtile = task % qt_used;
    int rem = task / qt_used;
    head = rem % H;
    rem /= H;
    grp = rem % num_groups;
    batch = rem / num_groups;
  };
  auto row_origin = [&](int batch, int row) -> int {
    const int clamped = min(row, N - 1);
    return (batch * N + clamped) * S;
  };

  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_q);
      prefetch_map(&tma_k);
      prefetch_map(&tma_v);
      prefetch_map(&tma_b);
      RingCursor kv_prod{0, 0};
      RingCursor b_prod{0, 0};
      int iter = 0;
      for (int task = blockIdx.x; task < ntasks; task += static_cast<int>(gridDim.x), ++iter) {
        int batch, head, qtile, grp;
        unpack_task(task, batch, head, qtile, grp);
        wait(bar_q_free, static_cast<uint32_t>((iter & 1) ^ 1));
        expect_tx(bar_q_full, static_cast<uint32_t>(f64::R * f64::QT * 2));
        for (int r = 0; r < f64::R; ++r) {
          load_2d(&tma_q, base_q + static_cast<uint32_t>(r * f64::QT * 2), bar_q_full,
                  head * D, row_origin(batch, grp * f64::R + r) + qtile * f64::BM);
        }
        for (int ktile = 0; ktile < nk_total; ++ktile) {
          wait(bar_b_free(b_prod.slot), static_cast<uint32_t>(b_prod.phase ^ 1));
          expect_tx(bar_b_full(b_prod.slot), static_cast<uint32_t>(f64::BT * 2));
          load_3d(&tma_b, base_b + static_cast<uint32_t>(b_prod.slot * f64::BT * 2),
                  bar_b_full(b_prod.slot), ktile * f64::BN, qtile * f64::BM, batch * H + head);
          b_prod.step(f64::NB);

          wait(bar_kv_free(kv_prod.slot), static_cast<uint32_t>(kv_prod.phase ^ 1));
          expect_tx(bar_kv_full(kv_prod.slot), static_cast<uint32_t>(f64::R * 2 * f64::KVT * 2));
          for (int r = 0; r < f64::R; ++r) {
            const int g_row = row_origin(batch, grp * f64::R + r) + ktile * f64::BN;
            const uint32_t k_dst = base_kv + static_cast<uint32_t>((kv_prod.slot * f64::R + r) * f64::STG * 2);
            load_2d(&tma_k, k_dst, bar_kv_full(kv_prod.slot), head * D, g_row);
            load_2d(&tma_v, k_dst + static_cast<uint32_t>(f64::KVT * 2), bar_kv_full(kv_prod.slot), head * D, g_row);
          }
          kv_prod.step(f64::NKV);
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, false);
  const int row_xor = lm.lane & 7;
  const uint32_t q_lane_base = base_q + static_cast<uint32_t>(lm.wg_slot * f64::QT * 2 + lm.m_row * D * 2);
  const uint32_t b_lane_base = base_b + static_cast<uint32_t>(lm.m_row * 128);
  RingCursor kv_cons{0, 0};
  RingCursor b_cons{0, 0};
  int pv_slot = 0;
  int bad_flag = 0;

  uint32_t q_frag[2][4];
  float out_acc[20];
  float max_row[2] = {-INFINITY, -INFINITY};
  float scores[32];
  uint32_t prob_frag[16];

  auto release_kv = [&]() __attribute__((always_inline)) {
    __syncwarp();
    if (lm.lane == 0) arrive(bar_kv_free(pv_slot));
    if (++pv_slot == f64::NKV) pv_slot = 0;
  };
  auto issue_qk_full = [&]() __attribute__((always_inline)) {
    wait(bar_b_full(b_cons.slot), static_cast<uint32_t>(b_cons.phase));
    const uint32_t tile_b = b_lane_base + static_cast<uint32_t>(b_cons.slot * f64::BT * 2);
    load_bias_sw128(tile_b, lm.m_col8, row_xor, false, scores);
    fence_regs(scores);
    fence_proxy_async();
    __syncwarp();
    if (lm.lane == 0) arrive(bar_b_free(b_cons.slot));
    b_cons.step(f64::NB);

    wait(bar_kv_full(kv_cons.slot), static_cast<uint32_t>(kv_cons.phase));
    wg_fence();
    const uint32_t k_addr = base_kv + static_cast<uint32_t>((kv_cons.slot * f64::R + lm.wg_slot) * f64::STG * 2);
    mma_rs_n64<0>(scores, q_frag[0], desc_k64(k_addr), 1u);
    mma_rs_n64<0>(scores, q_frag[1], desc_k64(k_addr + 32u), 1u);
    wg_commit();
    kv_cons.step(f64::NKV);
  };
  auto issue_pv_full = [&]() __attribute__((always_inline)) {
    const uint32_t v_addr = base_kv + static_cast<uint32_t>(((pv_slot * f64::R + lm.wg_slot) * f64::STG + f64::KVT) * 2);
#pragma unroll
    for (int step = 0; step < f64::BN / 16; ++step) {
      const uint32_t p_chunk[4] = {
          prob_frag[step * 4 + 0], prob_frag[step * 4 + 1],
          prob_frag[step * 4 + 2], prob_frag[step * 4 + 3]};
      mma_rs_n40<1>(out_acc, p_chunk, desc_mn64(v_addr + static_cast<uint32_t>(step * 1024), f64::KVT * 2u), 1u);
    }
    wg_commit();
  };
  auto pack_probs_full = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
      prob_frag[grp * 2 + 0] = pack2(scores[grp * 4 + 0], scores[grp * 4 + 1]);
      prob_frag[grp * 2 + 1] = pack2(scores[grp * 4 + 2], scores[grp * 4 + 3]);
    }
  };

  int iter = 0;
  for (int task = blockIdx.x; task < ntasks; task += static_cast<int>(gridDim.x), ++iter) {
    int batch, head, qtile, grp;
    unpack_task(task, batch, head, qtile, grp);
    wait(bar_q_full, static_cast<uint32_t>(iter & 1));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t swz = static_cast<uint32_t>((ks * 2 + lm.m_col8) ^ ((lm.m_row >> 1) & 3)) << 4;
      ldsm_x4(q_lane_base + swz, q_frag[ks]);
    }
    fence_regs(q_frag[0]);
    fence_regs(q_frag[1]);
    fence_proxy_async();
    __syncwarp();
    if (lm.lane == 0) arrive(bar_q_free);

#pragma unroll
    for (int idx = 0; idx < 20; ++idx) out_acc[idx] = 0.f;
    max_row[0] = -INFINITY;
    max_row[1] = -INFINITY;

    if (nk_full > 0) {
      issue_qk_full();
      wg_wait<0>();
      fence_regs(scores);
      online_softmax_update(scores, max_row, out_acc, scl, f64::BN, false, release_kv);
      pack_probs_full();
      for (int ktile = 1; ktile < nk_full; ++ktile) {
        issue_qk_full();
        issue_pv_full();
        wg_wait<1>();
        fence_regs(scores);
        online_softmax_update(scores, max_row, out_acc, scl, f64::BN, true, release_kv);
        pack_probs_full();
      }
    }

    if constexpr (kHasTail) {
      wait(bar_b_full(b_cons.slot), static_cast<uint32_t>(b_cons.phase));
      const uint32_t tile_b = b_lane_base + static_cast<uint32_t>(b_cons.slot * f64::BT * 2);
      float tail_scores[TAIL_N / 2];
      load_bias_sw128(tile_b, lm.m_col8, row_xor, false, tail_scores);
      fence_regs(tail_scores);
      fence_proxy_async();
      __syncwarp();
      if (lm.lane == 0) arrive(bar_b_free(b_cons.slot));
      b_cons.step(f64::NB);

      wait(bar_kv_full(kv_cons.slot), static_cast<uint32_t>(kv_cons.phase));
      wg_fence();
      const uint32_t k_addr = base_kv + static_cast<uint32_t>((kv_cons.slot * f64::R + lm.wg_slot) * f64::STG * 2);
      if constexpr (TAIL_N == 8) {
        mma_rs_n8(tail_scores, q_frag[0], desc_k64(k_addr), 1u);
        mma_rs_n8(tail_scores, q_frag[1], desc_k64(k_addr + 32u), 1u);
      } else if constexpr (TAIL_N == 16) {
        mma_rs_n16<0>(tail_scores, q_frag[0], desc_k64(k_addr), 1u);
        mma_rs_n16<0>(tail_scores, q_frag[1], desc_k64(k_addr + 32u), 1u);
      } else if constexpr (TAIL_N == 32) {
        mma_rs_n32<0>(tail_scores, q_frag[0], desc_k64(k_addr), 1u);
        mma_rs_n32<0>(tail_scores, q_frag[1], desc_k64(k_addr + 32u), 1u);
      } else {
        mma_rs_n64<0>(tail_scores, q_frag[0], desc_k64(k_addr), 1u);
        mma_rs_n64<0>(tail_scores, q_frag[1], desc_k64(k_addr + 32u), 1u);
      }
      wg_commit();
      kv_cons.step(f64::NKV);
      if (nk_full > 0) {
        issue_pv_full();
        wg_wait<1>();
      } else {
        wg_wait<0>();
      }
      fence_regs(tail_scores);
      online_softmax_update(tail_scores, max_row, out_acc, scl, tail_k, nk_full > 0, release_kv);

      constexpr int kTailPvSteps = (TAIL_N + 15) / 16;
      uint32_t tail_p[kTailPvSteps * 4];
#pragma unroll
      for (int idx = 0; idx < kTailPvSteps * 4; ++idx) tail_p[idx] = 0u;
#pragma unroll
      for (int grp = 0; grp < TAIL_N / 8; ++grp) {
        tail_p[grp * 2 + 0] = pack2(tail_scores[grp * 4 + 0], tail_scores[grp * 4 + 1]);
        tail_p[grp * 2 + 1] = pack2(tail_scores[grp * 4 + 2], tail_scores[grp * 4 + 3]);
      }
      wg_fence();
      const uint32_t v_addr = base_kv + static_cast<uint32_t>(((pv_slot * f64::R + lm.wg_slot) * f64::STG + f64::KVT) * 2);
#pragma unroll
      for (int step = 0; step < kTailPvSteps; ++step) {
        const uint32_t p_chunk[4] = {
            tail_p[step * 4 + 0], tail_p[step * 4 + 1],
            tail_p[step * 4 + 2], tail_p[step * 4 + 3]};
        mma_rs_n40<1>(out_acc, p_chunk, desc_mn64(v_addr + static_cast<uint32_t>(step * 1024), f64::KVT * 2u), 1u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(out_acc);
      release_kv();
    } else {
      wg_fence();
      issue_pv_full();
      wg_wait<0>();
      fence_regs(out_acc);
      release_kv();
    }

    const int n_row = grp * f64::R + lm.wg_slot;
    if (n_row >= N) continue;
    const float denom0 = out_acc[16];
    const float denom1 = out_acc[18];
    const int q_local = qtile * f64::BM + lm.warp_in_wg * 16 + lm.group;
    const bool valid0 = (q_local < S);
    const bool valid1 = (q_local + 8 < S);
    if (valid0) bad_flag |= !(denom0 > 0.f) || !(denom0 < 3.0e38f);
    if (valid1) bad_flag |= !(denom1 > 0.f) || !(denom1 < 3.0e38f);
    const float rcp0 = (valid0 && denom0 > 0.f) ? (1.f / denom0) : 0.f;
    const float rcp1 = (valid1 && denom1 > 0.f) ? (1.f / denom1) : 0.f;
    if constexpr (SAVE_LSE) {
      if (LSE != nullptr && lm.sub == 0) {
        float* lse_row = LSE + (static_cast<size_t>(batch * N + n_row) * H + head) * S + q_local;
        if (valid0) lse_row[0] = ((max_row[0] > -INFINITY) ? max_row[0] : 0.f) + __log2f(denom0);
        if (valid1) lse_row[8] = ((max_row[1] > -INFINITY) ? max_row[1] : 0.f) + __log2f(denom1);
      }
    }
    const long row_base = static_cast<long>(row_origin(batch, n_row)) + q_local;
    float o16[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o16[i] = out_acc[i];
    if (valid0) store_head_row_bf16(OUT, row_base, H * D, head, o16, rcp0, 0, lm);
    if (valid1) store_head_row_bf16(OUT, row_base, H * D, head, o16, rcp1, 1, lm);
  }
  if (bad_flag != 0) atomicAdd(FLAGS, 1);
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
    const __grid_constant__ CUtensorMap tma_g, const __grid_constant__ CUtensorMap tma_o,
    const __grid_constant__ CUtensorMap tma_x, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_y,
    const uint8_t* __restrict__ ROW_VALID) {
  extern __shared__ __align__(1024) unsigned char dyn_smem[];
  unsigned char* arena = dyn_smem + ((1024u - (sa(dyn_smem) & 1023u)) & 1023u);
  const uint32_t base_w = sa(arena);
  const uint32_t base_x = base_w + static_cast<uint32_t>(C * C * 2);
  const uint32_t base_bar = base_x + static_cast<uint32_t>(tl::NX * 3 * tl::XT * 2);
  const uint32_t bar_w_ready = base_bar;
  auto bar_x_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + s); };
  auto bar_x_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + tl::NX + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_w));
    bar_init(bar_arr, 1u);
    for (int s = 0; s < tl::NX; ++s) {
      bar_init(bar_arr + 1 + s, 1u);
      bar_init(bar_arr + 1 + tl::NX + s, 8u);
    }
    bar_init_fence();
  }
  __syncthreads();

  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_g);
      prefetch_map(&tma_o);
      prefetch_map(&tma_x);
      prefetch_map(&tma_w);
      prefetch_map(&tma_y);
      expect_tx(bar_w_ready, static_cast<uint32_t>(C * C * 2));
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tma_w, base_w + static_cast<uint32_t>(kh * C * 128), bar_w_ready, kh * 64, 0);
      }
      RingCursor prod{0, 0};
      const int num_inputs = ADD_RES ? 3 : 2;
      const CUtensorMap* in_maps[3] = {&tma_g, &tma_o, &tma_x};
      for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
        wait(bar_x_free(prod.slot), static_cast<uint32_t>(prod.phase ^ 1));
        expect_tx(bar_x_full(prod.slot), static_cast<uint32_t>(num_inputs * tl::XT * 2));
        for (int half = 0; half < 2; ++half) {
          const ChunkGeom cg = decode_chunk_geom(tile_idx * 2 + half, nchunks, jb_used, L);
          for (int src_id = 0; src_id < num_inputs; ++src_id) {
            for (int kh = 0; kh < 2; ++kh) {
              const uint32_t dst = base_x + static_cast<uint32_t>(
                  ((prod.slot * 3 + src_id) * tl::XT + kh * tl::BM * 64 + half * 64 * 64) * 2);
              if (src_id == 2 && tr != 0) {
                load_4d(in_maps[src_id], dst, bar_x_full(prod.slot), kh * 64, cg.col_j0, cg.row_i, cg.batch);
              } else {
                load_3d(in_maps[src_id], dst, bar_x_full(prod.slot), kh * 64, cg.col_j0, cg.batch_row);
              }
            }
          }
        }
        prod.step(tl::NX);
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, true);
  const float inv_keep = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  wait(bar_w_ready, 0u);
  RingCursor cons{0, 0};

  for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
    const ChunkGeom cg = decode_chunk_geom(tile_idx * 2 + lm.wg_slot, nchunks, jb_used, L);
    const int j_lo = cg.col_j0 + lm.warp_in_wg * 16 + lm.group;
    const int j_hi = j_lo + 8;
    wait(bar_x_full(cons.slot), static_cast<uint32_t>(cons.phase));
    const uint32_t stage_g = base_x + static_cast<uint32_t>(cons.slot * 3 * tl::XT * 2);
    const uint32_t stage_o = stage_g + static_cast<uint32_t>(tl::XT * 2);
    const uint32_t stage_x = stage_o + static_cast<uint32_t>(tl::XT * 2);

    uint32_t gated_frag[8][4];
    uint32_t res_frag[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t g_raw[4];
      uint32_t o_raw[4];
      const int col16 = kb * 2 + lm.m_col8;
      ldsm_x4(swizzled_tile128_addr(stage_g, tl::BM, lm.m_row, col16), g_raw);
      ldsm_x4(swizzled_tile128_addr(stage_o, tl::BM, lm.m_row, col16), o_raw);
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        float2 gv = bf2f(g_raw[elem]);
        const float2 ov = bf2f(o_raw[elem]);
        if (GB != nullptr) {
          const int ch = kb * 16 + (elem >> 1) * 8 + lm.sub * 2;
          const float2 gb_val = __ldg(reinterpret_cast<const float2*>(GB + ch));
          gv.x += gb_val.x;
          gv.y += gb_val.y;
        }
        gated_frag[kb][elem] = pack2(sigmoid_t(gv.x) * ov.x, sigmoid_t(gv.y) * ov.y);
      }
    }

    float proj[64];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint32_t w_off = static_cast<uint32_t>((kb >> 2) * C * 128 + (kb & 3) * 32);
      mma_rs_n128<0>(proj, gated_frag[kb], desc_k128(base_w + w_off), kb ? 1u : 0u);
    }
    wg_commit();
    if constexpr (ADD_RES) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        ldsm_x4(swizzled_tile128_addr(stage_x, tl::BM, lm.m_row, kb * 2 + lm.m_col8), res_frag[kb]);
      }
    }
    const bool i_valid = (ROW_VALID == nullptr) || (ROW_VALID[cg.row_i] != 0);
    const bool live_lo = cg.valid && (j_lo < L) && i_valid &&
                         ((ROW_VALID == nullptr) || (ROW_VALID[j_lo] != 0));
    const bool live_hi = cg.valid && (j_hi < L) && i_valid &&
                         ((ROW_VALID == nullptr) || (ROW_VALID[j_hi] != 0));
    wg_wait<0>();
    fence_regs(proj);

#pragma unroll
    for (int seg = 0; seg < 16; ++seg) {
      const int col = seg * 8 + lm.sub * 2;
      const float2 bo_val = (BO != nullptr)
                                ? __ldg(reinterpret_cast<const float2*>(BO + col))
                                : make_float2(0.f, 0.f);
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const bool is_live = (rh != 0) ? live_hi : live_lo;
        if (!is_live) {
          proj[seg * 4 + rh * 2 + 0] = 0.f;
          proj[seg * 4 + rh * 2 + 1] = 0.f;
          continue;
        }
        float v0 = proj[seg * 4 + rh * 2 + 0] + bo_val.x;
        float v1 = proj[seg * 4 + rh * 2 + 1] + bo_val.y;
        if constexpr (HAS_DROP) {
          const int j_col = (rh != 0) ? j_hi : j_lo;
          const uint16_t keep2 = *reinterpret_cast<const uint16_t*>(KEEP_U8 + j_col * C + col);
          v0 = apply_drop_f32(bf16_rn(v0), static_cast<uint8_t>(keep2 & 0xffu), inv_keep);
          v1 = apply_drop_f32(bf16_rn(v1), static_cast<uint8_t>(keep2 >> 8), inv_keep);
        }
        if constexpr (ADD_RES) {
          const float2 rv = bf2f(res_frag[seg >> 1][(seg & 1) * 2 + rh]);
          v0 = bf16_rn(v0) + rv.x;
          v1 = bf16_rn(v1) + rv.y;
        }
        proj[seg * 4 + rh * 2 + 0] = v0;
        proj[seg * 4 + rh * 2 + 1] = v1;
      }
    }
    emit_bf16_tile_128(stage_g, tl::BM, lm, proj);
    fence_proxy_async();
    named_sync(3 + lm.wg_slot, 128);
    if (lm.wg_tid == 0 && cg.valid) {
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = stage_g + static_cast<uint32_t>(kh * tl::BM * 128 + lm.wg_slot * 64 * 128);
        if (tr != 0) store_4d(&tma_y, src, kh * 64, cg.col_j0, cg.row_i, cg.batch);
        else store_3d(&tma_y, src, kh * 64, cg.col_j0, cg.batch_row);
      }
      bulk_commit();
      bulk_wait_read<0>();
    }
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(cons.slot));
    cons.step(tl::NX);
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
    const __grid_constant__ CUtensorMap tma_dy, const __grid_constant__ CUtensorMap tma_g,
    const __grid_constant__ CUtensorMap tma_o, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_do, const __grid_constant__ CUtensorMap tma_dg,
    const __grid_constant__ CUtensorMap tma_seed,
    float* __restrict__ DELTA,
    const float* __restrict__ GB,
    const uint8_t* __restrict__ ROW_VALID,
    const uint8_t* __restrict__ KEEP_U8, const float* __restrict__ KR_PTR) {
  extern __shared__ __align__(1024) unsigned char dyn_smem[];
  unsigned char* arena = dyn_smem + ((1024u - (sa(dyn_smem) & 1023u)) & 1023u);
  const uint32_t base_w = sa(arena);
  const uint32_t base_x = base_w + static_cast<uint32_t>(C * C * 2);
  const uint32_t base_bar = base_x + static_cast<uint32_t>(gb::NX * 3 * gb::XT * 2);
  const uint32_t bar_w_ready = base_bar;
  auto bar_x_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + s); };
  auto bar_x_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + gb::NX + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_w));
    bar_init(bar_arr, 1u);
    for (int s = 0; s < gb::NX; ++s) {
      bar_init(bar_arr + 1 + s, 1u);
      bar_init(bar_arr + 1 + gb::NX + s, 8u);
    }
    bar_init_fence();
  }
  __syncthreads();

  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_dy);
      prefetch_map(&tma_g);
      prefetch_map(&tma_o);
      prefetch_map(&tma_w);
      expect_tx(bar_w_ready, static_cast<uint32_t>(C * C * 2));
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tma_w, base_w + static_cast<uint32_t>(kh * C * 128), bar_w_ready, kh * 64, 0);
      }
      RingCursor prod{0, 0};
      const CUtensorMap* in_maps[3] = {&tma_dy, &tma_g, &tma_o};
      for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
        wait(bar_x_free(prod.slot), static_cast<uint32_t>(prod.phase ^ 1));
        expect_tx(bar_x_full(prod.slot), static_cast<uint32_t>(3 * gb::XT * 2));
        for (int half = 0; half < 2; ++half) {
          const ChunkGeom cg = decode_chunk_geom(tile_idx * 2 + half, nchunks, jb_used, L);
          for (int src_id = 0; src_id < 3; ++src_id) {
            for (int kh = 0; kh < 2; ++kh) {
              const uint32_t dst = base_x + static_cast<uint32_t>(
                  ((prod.slot * 3 + src_id) * gb::XT + kh * gb::BM * 64 + half * 64 * 64) * 2);
              if (src_id == 0 && tr != 0) {
                load_4d(in_maps[src_id], dst, bar_x_full(prod.slot), kh * 64, cg.col_j0, cg.row_i, cg.batch);
              } else {
                load_3d(in_maps[src_id], dst, bar_x_full(prod.slot), kh * 64, cg.col_j0, cg.batch_row);
              }
            }
          }
        }
        prod.step(gb::NX);
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, true);
  const float inv_keep = HAS_DROP ? __fdiv_rn(1.f, __ldg(KR_PTR)) : 1.f;
  wait(bar_w_ready, 0u);
  RingCursor cons{0, 0};

  for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
    const ChunkGeom cg = decode_chunk_geom(tile_idx * 2 + lm.wg_slot, nchunks, jb_used, L);
    const int j_lo = cg.col_j0 + lm.warp_in_wg * 16 + lm.group;
    const int j_hi = j_lo + 8;
    wait(bar_x_full(cons.slot), static_cast<uint32_t>(cons.phase));
    const uint32_t stage_y = base_x + static_cast<uint32_t>(cons.slot * 3 * gb::XT * 2);
    const uint32_t stage_g = stage_y + static_cast<uint32_t>(gb::XT * 2);
    const uint32_t stage_o = stage_g + static_cast<uint32_t>(gb::XT * 2);

    auto emit_chunk = [&](const CUtensorMap* dst_map, uint32_t smem_base, int use_tr, bool use_reduce) __attribute__((always_inline)) {
      if (!cg.valid) return;
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = smem_base + static_cast<uint32_t>(kh * gb::BM * 128 + lm.wg_slot * 64 * 128);
        if (use_reduce) {
          if (use_tr != 0) reduce_add_4d(dst_map, src, kh * 64, cg.col_j0, cg.row_i, cg.batch);
          else reduce_add_3d(dst_map, src, kh * 64, cg.col_j0, cg.batch_row);
        } else {
          if (use_tr != 0) store_4d(dst_map, src, kh * 64, cg.col_j0, cg.row_i, cg.batch);
          else store_3d(dst_map, src, kh * 64, cg.col_j0, cg.batch_row);
        }
      }
      bulk_commit();
    };

    const bool i_valid = (ROW_VALID == nullptr) || (ROW_VALID[cg.row_i] != 0);
    const bool live_lo = cg.valid && (j_lo < L) && i_valid &&
                         ((ROW_VALID == nullptr) || (ROW_VALID[j_lo] != 0));
    const bool live_hi = cg.valid && (j_hi < L) && i_valid &&
                         ((ROW_VALID == nullptr) || (ROW_VALID[j_hi] != 0));
    uint32_t dy_frag[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const uint32_t y_addr = swizzled_tile128_addr(stage_y, gb::BM, lm.m_row, kb * 2 + lm.m_col8);
      ldsm_x4(y_addr, dy_frag[kb]);
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        const bool is_live = ((elem & 1) != 0) ? live_hi : live_lo;
        if (!is_live) dy_frag[kb][elem] = 0u;
      }
      if constexpr (ADD_RES) {
        stsm_x4(y_addr, dy_frag[kb][0], dy_frag[kb][1], dy_frag[kb][2], dy_frag[kb][3]);
      }
    }
    if constexpr (ADD_RES) {
      fence_proxy_async();
      named_sync(3 + lm.wg_slot, 128);
      if (lm.wg_tid == 0) emit_chunk(&tma_seed, stage_y, tr, ADD_DZ);
    }
    if constexpr (HAS_DROP) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
        for (int elem = 0; elem < 4; ++elem) {
          const int rh = elem & 1;
          if (!((rh != 0) ? live_hi : live_lo)) continue;
          const int col = kb * 16 + (elem >> 1) * 8 + lm.sub * 2;
          const int j_col = (rh != 0) ? j_hi : j_lo;
          const uint16_t keep2 = *reinterpret_cast<const uint16_t*>(KEEP_U8 + j_col * C + col);
          const float2 yv = bf2f(dy_frag[kb][elem]);
          dy_frag[kb][elem] = pack2(
              apply_drop_f32(yv.x, static_cast<uint8_t>(keep2 & 0xffu), inv_keep),
              apply_drop_f32(yv.y, static_cast<uint8_t>(keep2 >> 8), inv_keep));
        }
      }
    }

    float du_acc[64];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_rs_n128<1>(du_acc, dy_frag[kb],
                     desc_mn128(base_w + static_cast<uint32_t>(kb * 2048), C * 128u),
                     kb ? 1u : 0u);
    }
    wg_commit();
    if constexpr (ADD_RES) {
      if (lm.wg_tid == 0 && cg.valid) bulk_wait_read<0>();
      named_sync(3 + lm.wg_slot, 128);
    }
    wg_wait<0>();
    fence_regs(du_acc);

    uint32_t dg_frag[8][4];
    float delta_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t g_raw[4];
      uint32_t o_raw[4];
      uint32_t do_raw[4];
      const uint32_t g_addr = swizzled_tile128_addr(stage_g, gb::BM, lm.m_row, kb * 2 + lm.m_col8);
      ldsm_x4(g_addr, g_raw);
      ldsm_x4(swizzled_tile128_addr(stage_o, gb::BM, lm.m_row, kb * 2 + lm.m_col8), o_raw);
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        const int seg = kb * 2 + (elem >> 1);
        const int rh = elem & 1;
        if (!((rh != 0) ? live_hi : live_lo)) {
          do_raw[elem] = 0u;
          dg_frag[kb][elem] = 0u;
          continue;
        }
        float2 gv = bf2f(g_raw[elem]);
        const float2 ov = bf2f(o_raw[elem]);
        if (GB != nullptr) {
          const int ch = kb * 16 + (elem >> 1) * 8 + lm.sub * 2;
          const float2 gb_val = __ldg(reinterpret_cast<const float2*>(GB + ch));
          gv.x += gb_val.x;
          gv.y += gb_val.y;
        }
        const float sig0 = sigmoid_t(gv.x);
        const float sig1 = sigmoid_t(gv.y);
        const float u0 = du_acc[seg * 4 + rh * 2 + 0];
        const float u1 = du_acc[seg * 4 + rh * 2 + 1];
        do_raw[elem] = pack2(u0 * sig0, u1 * sig1);
        dg_frag[kb][elem] = pack2(u0 * ov.x * sig0 * (1.f - sig0), u1 * ov.y * sig1 * (1.f - sig1));
        const float2 do_bf = bf2f(do_raw[elem]);
        delta_acc[rh][seg >> 2] = fmaf(do_bf.x, ov.x, fmaf(do_bf.y, ov.y, delta_acc[rh][seg >> 2]));
      }
      stsm_x4(g_addr, do_raw[0], do_raw[1], do_raw[2], do_raw[3]);
    }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
      for (int h_idx = 0; h_idx < 4; ++h_idx) {
        delta_acc[rh][h_idx] = quad_sum(delta_acc[rh][h_idx]);
      }
    }
    if (lm.sub == 0 && cg.valid) {
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int j_col = (rh != 0) ? j_hi : j_lo;
        if (j_col >= L) continue;
#pragma unroll
        for (int h_idx = 0; h_idx < 4; ++h_idx) {
          DELTA[(cg.batch_row * NH + h_idx) * L + j_col] = delta_acc[rh][h_idx];
        }
      }
    }
    fence_proxy_async();
    named_sync(3 + lm.wg_slot, 128);
    if (lm.wg_tid == 0) emit_chunk(&tma_do, stage_g, 0, false);
    named_sync(3 + lm.wg_slot, 128);
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      stsm_x4(swizzled_tile128_addr(stage_y, gb::BM, lm.m_row, kb * 2 + lm.m_col8),
              dg_frag[kb][0], dg_frag[kb][1], dg_frag[kb][2], dg_frag[kb][3]);
    }
    fence_proxy_async();
    named_sync(3 + lm.wg_slot, 128);
    if (lm.wg_tid == 0) {
      emit_chunk(&tma_dg, stage_y, 0, false);
      if (cg.valid) bulk_wait_read<0>();
    }
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(cons.slot));
    cons.step(gb::NX);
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
constexpr int THREADS = 384, SMEM = 1024 + NS * STG + KR * 2 * KT * 2 + 256;
static_assert(SMEM <= 232448, "smem kv64");
}  // namespace kv64

__global__ void __launch_bounds__(kv64::THREADS, 1) ta_short_bwd_kv64_exact(
    int N, int H, int S, int kt_used, int qs_total, int ntasks, float scl, float scale,
    const __grid_constant__ CUtensorMap tma_q, const __grid_constant__ CUtensorMap tma_do,
    const __grid_constant__ CUtensorMap tma_k, const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_b,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    bf* __restrict__ DK, bf* __restrict__ DV, long ldo) {
  const int num_groups = (N + kv64::KR - 1) / kv64::KR;
  extern __shared__ __align__(1024) unsigned char dyn_smem[];
  unsigned char* arena = dyn_smem + ((1024u - (sa(dyn_smem) & 1023u)) & 1023u);
  const uint32_t base_s = sa(arena);
  const uint32_t base_kv = base_s + static_cast<uint32_t>(kv64::NS * kv64::STG);
  const uint32_t base_bar = base_kv + static_cast<uint32_t>(kv64::KR * 2 * kv64::KT * 2);

  auto slot_bias = [&](int s) { return base_s + static_cast<uint32_t>(s * kv64::STG); };
  auto slot_q = [&](int s, int r) {
    return base_s + static_cast<uint32_t>(s * kv64::STG + kv64::BTQ * 2 + r * (2 * kv64::QT * 2 + 2 * kv64::BQ * 4));
  };
  auto slot_do = [&](int s, int r) { return slot_q(s, r) + static_cast<uint32_t>(kv64::QT * 2); };
  auto slot_stats = [&](int s, int r) { return slot_q(s, r) + static_cast<uint32_t>(2 * kv64::QT * 2); };
  auto base_k = [&](int r) { return base_kv + static_cast<uint32_t>(r * 2 * kv64::KT * 2); };
  auto base_v = [&](int r) { return base_k(r) + static_cast<uint32_t>(kv64::KT * 2); };

  const uint32_t bar_kv_full = base_bar;
  const uint32_t bar_kv_free = base_bar + 8u;
  auto bar_s_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + s); };
  auto bar_s_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + kv64::NS + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_s));
    bar_init(bar_arr, 1u);
    bar_init(bar_arr + 1, 8u);
    for (int s = 0; s < kv64::NS; ++s) {
      bar_init(bar_arr + 2 + s, 1u);
      bar_init(bar_arr + 2 + kv64::NS + s, 8u);
    }
    bar_init_fence();
  }
  __syncthreads();

  auto unpack_task = [&](int task, int& batch, int& head, int& ktile, int& grp) {
    ktile = task % kt_used;
    int rem = task / kt_used;
    head = rem % H;
    rem /= H;
    grp = rem % num_groups;
    batch = rem / num_groups;
  };
  auto row_origin = [&](int batch, int row) -> int {
    const int clamped = min(row, N - 1);
    return (batch * N + clamped) * S;
  };

  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_q);
      prefetch_map(&tma_do);
      prefetch_map(&tma_k);
      prefetch_map(&tma_v);
      prefetch_map(&tma_b);
      RingCursor prod{0, 0};
      int iter = 0;
      for (int task = blockIdx.x; task < ntasks; task += gridDim.x, ++iter) {
        int batch, head, ktile, grp;
        unpack_task(task, batch, head, ktile, grp);
        wait(bar_kv_free, static_cast<uint32_t>((iter & 1) ^ 1));
        expect_tx(bar_kv_full, static_cast<uint32_t>(kv64::KR * 2 * kv64::KT * 2));
        for (int r = 0; r < kv64::KR; ++r) {
          const int g_row = row_origin(batch, grp * kv64::KR + r) + ktile * kv64::BK;
          load_2d(&tma_k, base_k(r), bar_kv_full, head * D, g_row);
          load_2d(&tma_v, base_v(r), bar_kv_full, head * D, g_row);
        }
        for (int qstep = 0; qstep < qs_total; ++qstep) {
          wait(bar_s_free(prod.slot), static_cast<uint32_t>(prod.phase ^ 1));
          const int q_valid = min(kv64::BQ, S - qstep * kv64::BQ);
          const uint32_t stat_bytes = static_cast<uint32_t>(q_valid * 4);
          const uint32_t total_tx = static_cast<uint32_t>(kv64::BTQ * 2) +
                                    static_cast<uint32_t>(kv64::KR) * (static_cast<uint32_t>(2 * kv64::QT * 2) + 2u * stat_bytes);
          expect_tx(bar_s_full(prod.slot), total_tx);
          load_3d(&tma_b, slot_bias(prod.slot), bar_s_full(prod.slot),
                  ktile * kv64::BK, qstep * kv64::BQ, batch * H + head);
          for (int r = 0; r < kv64::KR; ++r) {
            const int n_row = min(grp * kv64::KR + r, N - 1);
            const int g_row = row_origin(batch, n_row) + qstep * kv64::BQ;
            load_2d(&tma_q, slot_q(prod.slot, r), bar_s_full(prod.slot), head * D, g_row);
            load_2d(&tma_do, slot_do(prod.slot, r), bar_s_full(prod.slot), head * D, g_row);
            if (stat_bytes > 0u) {
              const long stat_idx = (static_cast<long>(batch * N + n_row) * H + head) * S + qstep * kv64::BQ;
              load_1d_bulk(slot_stats(prod.slot, r), LSE + stat_idx, stat_bytes, bar_s_full(prod.slot));
              load_1d_bulk(slot_stats(prod.slot, r) + static_cast<uint32_t>(kv64::BQ * 4),
                           DELTA + stat_idx, stat_bytes, bar_s_full(prod.slot));
            }
          }
          prod.step(kv64::NS);
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, false);
  const int t_qrow = (lm.lane & 7) + ((lm.lane >> 4) << 3);
  const int t_col8 = (lm.warp_in_wg << 1) + ((lm.lane >> 3) & 1);
  uint32_t k_frag[2][4];
  uint32_t v_frag[2][4];
  float dk_acc[16];
  float dv_acc[16];
  float s_tile[32];
  float dp_tile[32];
  uint32_t p_pack[16];
  uint32_t ds_pack[16];
  RingCursor cons{0, 0};
  int mma_slot = 0;

  auto issue_scores = [&]() __attribute__((always_inline)) {
    wait(bar_s_full(cons.slot), static_cast<uint32_t>(cons.phase));
    load_bias_sw128(slot_bias(cons.slot), t_col8, t_qrow, true, s_tile);
    wg_fence();
    const uint32_t q_addr = slot_q(cons.slot, lm.wg_slot);
    mma_rs_n64<0>(s_tile, k_frag[0], desc_k64(q_addr), 1u);
    mma_rs_n64<0>(s_tile, k_frag[1], desc_k64(q_addr + 32u), 1u);
    mma_rs_n64<0>(dp_tile, v_frag[0], desc_k64(q_addr + static_cast<uint32_t>(kv64::QT * 2)), 0u);
    mma_rs_n64<0>(dp_tile, v_frag[1], desc_k64(q_addr + static_cast<uint32_t>(kv64::QT * 2 + 32)), 1u);
    wg_commit();
  };
  auto issue_dkv = [&]() __attribute__((always_inline)) {
    const uint32_t q_addr = slot_q(mma_slot, lm.wg_slot);
#pragma unroll
    for (int step = 0; step < kv64::BQ / 16; ++step) {
      const uint32_t p_vec[4] = {
          p_pack[step * 4 + 0], p_pack[step * 4 + 1],
          p_pack[step * 4 + 2], p_pack[step * 4 + 3]};
      const uint32_t ds_vec[4] = {
          ds_pack[step * 4 + 0], ds_pack[step * 4 + 1],
          ds_pack[step * 4 + 2], ds_pack[step * 4 + 3]};
      const uint32_t off = static_cast<uint32_t>(step * 1024);
      mma_rs_n32<1>(dv_acc, p_vec, desc_mn64(q_addr + static_cast<uint32_t>(kv64::QT * 2) + off, kv64::QT * 2u), 1u);
      mma_rs_n32<1>(dk_acc, ds_vec, desc_mn64(q_addr + off, kv64::QT * 2u), 1u);
    }
    wg_commit();
  };
  auto eval_softmax_ds = [&](int q_valid) __attribute__((always_inline)) {
    const uint32_t stat_addr = slot_stats(cons.slot, lm.wg_slot);
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
      const int col0 = grp * 8 + lm.sub * 2;
      const bool has_pair = (col0 < q_valid);
      const float2 lse_pair = has_pair ? lds64f(stat_addr + static_cast<uint32_t>(col0 * 4)) : make_float2(0.f, 0.f);
      const float2 dlt_pair = has_pair ? lds64f(stat_addr + static_cast<uint32_t>((kv64::BQ + col0) * 4)) : make_float2(0.f, 0.f);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool is_odd = ((e & 1) != 0);
        const bool valid = (col0 + (e & 1) < q_valid);
        const float lv = is_odd ? lse_pair.y : lse_pair.x;
        const float dv = is_odd ? dlt_pair.y : dlt_pair.x;
        const float prob = valid ? ex2f(fmaf(s_tile[grp * 4 + e], scl, -lv)) : 0.f;
        s_tile[grp * 4 + e] = prob;
        dp_tile[grp * 4 + e] = valid ? (prob * (dp_tile[grp * 4 + e] - dv)) : 0.f;
      }
    }
  };
  auto quantize_p_ds = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int idx = 0; idx < 16; ++idx) {
      p_pack[idx] = pack2(s_tile[idx * 2], s_tile[idx * 2 + 1]);
      ds_pack[idx] = pack2(dp_tile[idx * 2], dp_tile[idx * 2 + 1]);
    }
  };
  auto release_stage = [&]() __attribute__((always_inline)) {
    fence_proxy_async();
    __syncwarp();
    if (lm.lane == 0) arrive(bar_s_free(mma_slot));
    if (++mma_slot == kv64::NS) mma_slot = 0;
  };

  int iter = 0;
  for (int task = blockIdx.x; task < ntasks; task += gridDim.x, ++iter) {
    int batch, head, ktile, grp;
    unpack_task(task, batch, head, ktile, grp);
    wait(bar_kv_full, static_cast<uint32_t>(iter & 1));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t off = static_cast<uint32_t>(lm.m_row * D * 2) +
                           (static_cast<uint32_t>((ks * 2 + lm.m_col8) ^ ((lm.m_row >> 1) & 3)) << 4);
      ldsm_x4(base_k(lm.wg_slot) + off, k_frag[ks]);
      ldsm_x4(base_v(lm.wg_slot) + off, v_frag[ks]);
    }
    fence_regs(k_frag[0]);
    fence_regs(k_frag[1]);
    fence_regs(v_frag[0]);
    fence_regs(v_frag[1]);
    fence_proxy_async();
    __syncwarp();
    if (lm.lane == 0) arrive(bar_kv_free);

#pragma unroll
    for (int idx = 0; idx < 16; ++idx) {
      dk_acc[idx] = 0.f;
      dv_acc[idx] = 0.f;
    }
    issue_scores();
    wg_wait<0>();
    fence_regs(s_tile);
    fence_regs(dp_tile);
    eval_softmax_ds(min(kv64::BQ, S));
    cons.step(kv64::NS);
    quantize_p_ds();
    for (int qstep = 1; qstep < qs_total; ++qstep) {
      issue_scores();
      issue_dkv();
      wg_wait<1>();
      fence_regs(s_tile);
      fence_regs(dp_tile);
      eval_softmax_ds(min(kv64::BQ, S - qstep * kv64::BQ));
      cons.step(kv64::NS);
      wg_wait<0>();
      fence_regs(dk_acc);
      fence_regs(dv_acc);
      release_stage();
      quantize_p_ds();
    }
    wg_fence();
    issue_dkv();
    wg_wait<0>();
    fence_regs(dk_acc);
    fence_regs(dv_acc);
    release_stage();

    const int n_row = grp * kv64::KR + lm.wg_slot;
    if (n_row >= N) continue;
    const int k_local = ktile * kv64::BK + lm.warp_in_wg * 16 + lm.group;
    const long row_base = static_cast<long>(row_origin(batch, n_row)) + k_local;
    if (k_local < S) {
      store_head_row_bf16(DK, row_base, ldo, head, dk_acc, scale, 0, lm);
      store_head_row_bf16(DV, row_base, ldo, head, dv_acc, 1.f, 0, lm);
    }
    if (k_local + 8 < S) {
      store_head_row_bf16(DK, row_base, ldo, head, dk_acc, scale, 1, lm);
      store_head_row_bf16(DV, row_base, ldo, head, dv_acc, 1.f, 1, lm);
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
constexpr int STG = BT * 2 + QR * 2 * KT * 2, DBT = 64 * 64 * 4;
constexpr int THREADS = 384, SMEM = 1024 + QR * 2 * QT * 2 + NS * STG + DBT + 256;
static_assert(SMEM <= 232448, "smem q8");
}  // namespace q8

__global__ void __launch_bounds__(q8::THREADS, 1) ta_short_bwd_q8(
    int N, int H, int S, int qt_used, int ks_total, int ntasks, int P, long slabrows,
    float scl, float scale,
    const __grid_constant__ CUtensorMap tma_q, const __grid_constant__ CUtensorMap tma_do,
    const __grid_constant__ CUtensorMap tma_k, const __grid_constant__ CUtensorMap tma_v,
    const __grid_constant__ CUtensorMap tma_b, const __grid_constant__ CUtensorMap tma_db,
    const float* __restrict__ LSE, const float* __restrict__ DELTA,
    bf* __restrict__ DQ, long ldo) {
  (void)slabrows;
  const int num_groups = (N + q8::QR - 1) / q8::QR;
  extern __shared__ __align__(1024) unsigned char dyn_smem[];
  unsigned char* arena = dyn_smem + ((1024u - (sa(dyn_smem) & 1023u)) & 1023u);
  const uint32_t base_qd = sa(arena);
  const uint32_t base_s = base_qd + static_cast<uint32_t>(q8::QR * 2 * q8::QT * 2);
  const uint32_t base_db = base_s + static_cast<uint32_t>(q8::NS * q8::STG);
  const uint32_t base_bar = base_db + static_cast<uint32_t>(q8::DBT);

  auto slot_q = [&](int r) { return base_qd + static_cast<uint32_t>(r * 2 * q8::QT * 2); };
  auto slot_do = [&](int r) { return slot_q(r) + static_cast<uint32_t>(q8::QT * 2); };
  auto slot_bias = [&](int s) { return base_s + static_cast<uint32_t>(s * q8::STG); };
  auto slot_k = [&](int s, int r) {
    return base_s + static_cast<uint32_t>(s * q8::STG + q8::BT * 2 + r * 2 * q8::KT * 2);
  };
  auto slot_v = [&](int s, int r) { return slot_k(s, r) + static_cast<uint32_t>(q8::KT * 2); };

  const uint32_t bar_q_full = base_bar;
  const uint32_t bar_q_free = base_bar + 8u;
  auto bar_s_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + s); };
  auto bar_s_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(2 + q8::NS + s); };
  const uint32_t bar_db_mid = base_bar + 8u * static_cast<uint32_t>(2 + 2 * q8::NS);
  const uint32_t bar_db_ready = bar_db_mid + 8u;
  const uint32_t bar_db_free = bar_db_mid + 16u;

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_qd));
    bar_init(bar_arr, 1u);
    bar_init(bar_arr + 1, 8u);
    for (int s = 0; s < q8::NS; ++s) {
      bar_init(bar_arr + 2 + s, 1u);
      bar_init(bar_arr + 2 + q8::NS + s, 8u);
    }
    bar_init(bar_arr + 2 + 2 * q8::NS, 4u);
    bar_init(bar_arr + 3 + 2 * q8::NS, 4u);
    bar_init(bar_arr + 4 + 2 * q8::NS, 1u);
    bar_init_fence();
  }
  __syncthreads();

  auto unpack_task = [&](int task, int& batch, int& head, int& qtile, int& g_lo, int& g_hi, int& slab) {
    const int tile_id = task / P;
    slab = task - tile_id * P;
    qtile = tile_id % qt_used;
    const int bh = tile_id / qt_used;
    head = bh % H;
    batch = bh / H;
    g_lo = static_cast<int>(static_cast<long>(slab) * num_groups / P);
    g_hi = static_cast<int>(static_cast<long>(slab + 1) * num_groups / P);
  };
  auto row_origin = [&](int batch, int row) -> int {
    const int clamped = min(row, N - 1);
    return (batch * N + clamped) * S;
  };

  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tma_q);
      prefetch_map(&tma_do);
      prefetch_map(&tma_k);
      prefetch_map(&tma_v);
      prefetch_map(&tma_b);
      prefetch_map(&tma_db);
      RingCursor prod{0, 0};
      int iter = 0;
      for (int task = blockIdx.x; task < ntasks; task += gridDim.x) {
        int batch, head, qtile, g_lo, g_hi, slab;
        unpack_task(task, batch, head, qtile, g_lo, g_hi, slab);
        for (int grp = g_lo; grp < g_hi; ++grp, ++iter) {
          wait(bar_q_free, static_cast<uint32_t>((iter & 1) ^ 1));
          expect_tx(bar_q_full, static_cast<uint32_t>(q8::QR * 2 * q8::QT * 2));
          for (int r = 0; r < q8::QR; ++r) {
            const int g_row = row_origin(batch, grp * q8::QR + r) + qtile * q8::BQ;
            load_2d(&tma_q, slot_q(r), bar_q_full, head * D, g_row);
            load_2d(&tma_do, slot_do(r), bar_q_full, head * D, g_row);
          }
          for (int ktile = 0; ktile < ks_total; ++ktile) {
            wait(bar_s_free(prod.slot), static_cast<uint32_t>(prod.phase ^ 1));
            expect_tx(bar_s_full(prod.slot), static_cast<uint32_t>(q8::STG));
            load_3d(&tma_b, slot_bias(prod.slot), bar_s_full(prod.slot),
                    ktile * q8::BK, qtile * q8::BQ, batch * H + head);
            for (int r = 0; r < q8::QR; ++r) {
              const int g_row = row_origin(batch, grp * q8::QR + r) + ktile * q8::BK;
              load_2d(&tma_k, slot_k(prod.slot, r), bar_s_full(prod.slot), head * D, g_row);
              load_2d(&tma_v, slot_v(prod.slot, r), bar_s_full(prod.slot), head * D, g_row);
            }
            prod.step(q8::NS);
          }
        }
      }
    } else if (tid == 32) {
      int flush_seq = 0;
      for (int task = blockIdx.x; task < ntasks; task += gridDim.x) {
        int batch, head, qtile, g_lo, g_hi, slab;
        unpack_task(task, batch, head, qtile, g_lo, g_hi, slab);
        for (int grp = g_lo; grp < g_hi; ++grp) {
          for (int ktile = 0; ktile < ks_total; ++ktile, ++flush_seq) {
            wait(bar_db_ready, static_cast<uint32_t>(flush_seq & 1));
            const int slice_z = slab * H + batch * H + head;
            for (int half = 0; half < 2; ++half) {
              reduce_add_3d(&tma_db, base_db + static_cast<uint32_t>(half * 64 * 128),
                            ktile * q8::BK + half * 32, qtile * q8::BQ, slice_z);
            }
            bulk_commit();
            bulk_wait_read<0>();
            arrive(bar_db_free);
          }
          bulk_wait<0>();
        }
      }
      bulk_wait<0>();
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, false);
  const int row_xor = lm.lane & 7;
  const uint32_t q_row_off = static_cast<uint32_t>(lm.m_row * D * 2);

  float dq_acc[q8::RW][16];
  float s_tile[32];
  float dp_tile[32];
  float db_tile[32];
  uint32_t ds_pack[16];
  RingCursor cons{0, 0};
  int mma_slot = 0;
  int db_seq = 0;
  int cur_b = 0, cur_h = 0, cur_qt = 0, cur_g = 0;

  auto fetch_q_frag = [&](uint32_t tile_base, int ks, uint32_t (&dst)[4]) __attribute__((always_inline)) {
    const uint32_t swz = static_cast<uint32_t>((ks * 2 + lm.m_col8) ^ ((lm.m_row >> 1) & 3)) << 4;
    ldsm_x4(tile_base + q_row_off + swz, dst);
  };
  auto issue_scores = [&](int local_r) __attribute__((always_inline)) {
    if (local_r == 0) wait(bar_s_full(cons.slot), static_cast<uint32_t>(cons.phase));
    const int rr = lm.wg_slot * q8::RW + local_r;
    load_bias_sw128(slot_bias(cons.slot) + static_cast<uint32_t>(lm.m_row * 128),
                    lm.m_col8, row_xor, false, s_tile);
    uint32_t q_frag[2][4];
    uint32_t do_frag[2][4];
    fetch_q_frag(slot_q(rr), 0, q_frag[0]);
    fetch_q_frag(slot_q(rr), 1, q_frag[1]);
    fetch_q_frag(slot_do(rr), 0, do_frag[0]);
    fetch_q_frag(slot_do(rr), 1, do_frag[1]);
    wg_fence();
    const uint32_t k_base = slot_k(cons.slot, rr);
    const uint32_t v_base = slot_v(cons.slot, rr);
    mma_rs_n64<0>(s_tile, q_frag[0], desc_k64(k_base), 1u);
    mma_rs_n64<0>(s_tile, q_frag[1], desc_k64(k_base + 32u), 1u);
    mma_rs_n64<0>(dp_tile, do_frag[0], desc_k64(v_base), 0u);
    mma_rs_n64<0>(dp_tile, do_frag[1], desc_k64(v_base + 32u), 1u);
    wg_commit();
  };
  auto issue_dq = [&](int local_r) __attribute__((always_inline)) {
    const int rr = lm.wg_slot * q8::RW + local_r;
    const uint32_t k_base = slot_k(mma_slot, rr);
#pragma unroll
    for (int step = 0; step < q8::BK / 16; ++step) {
      const uint32_t ds_vec[4] = {
          ds_pack[step * 4 + 0], ds_pack[step * 4 + 1],
          ds_pack[step * 4 + 2], ds_pack[step * 4 + 3]};
      mma_rs_n32<1>(dq_acc[local_r], ds_vec,
                    desc_mn64(k_base + static_cast<uint32_t>(step * 1024), q8::KT * 2u), 1u);
    }
    wg_commit();
  };
  auto eval_ds = [&](int local_r, int k_valid) __attribute__((always_inline)) {
    const int q_local = cur_qt * q8::BQ + lm.warp_in_wg * 16 + lm.group;
    const bool ok0 = (q_local < S);
    const bool ok1 = (q_local + 8 < S);
    const int n_row = cur_g * q8::QR + lm.wg_slot * q8::RW + local_r;
    const long stat_idx = (static_cast<long>(cur_b * N + min(n_row, N - 1)) * H + cur_h) * S + q_local;
    const float lse0 = ok0 ? __ldg(LSE + stat_idx) : INFINITY;
    const float lse1 = ok1 ? __ldg(LSE + stat_idx + 8) : INFINITY;
    const float dlt0 = ok0 ? __ldg(DELTA + stat_idx) : 0.f;
    const float dlt1 = ok1 ? __ldg(DELTA + stat_idx + 8) : 0.f;
    const float active_w = (n_row < N) ? 1.f : 0.f;
    const bool full_k = (k_valid == q8::BK);
#pragma unroll
    for (int idx = 0; idx < 32; ++idx) {
      const bool odd_row = ((idx >> 1) & 1) != 0;
      const int col = (idx >> 2) * 8 + lm.sub * 2 + (idx & 1);
      const bool col_ok = full_k || (col < k_valid);
      const float prob = col_ok ? ex2f(fmaf(s_tile[idx], scl, -(odd_row ? lse1 : lse0))) : 0.f;
      const float ds_val = col_ok ? (prob * (dp_tile[idx] - (odd_row ? dlt1 : dlt0))) : 0.f;
      dp_tile[idx] = ds_val;
      db_tile[idx] = fmaf(ds_val, active_w, db_tile[idx]);
    }
  };
  auto quantize_ds = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int idx = 0; idx < 16; ++idx) {
      ds_pack[idx] = pack2(dp_tile[idx * 2], dp_tile[idx * 2 + 1]);
    }
  };
  auto flush_dbias = [&]() __attribute__((always_inline)) {
    if (lm.wg_slot == 1) wait(bar_db_free, static_cast<uint32_t>((db_seq & 1) ^ 1));
    else wait(bar_db_mid, static_cast<uint32_t>(db_seq & 1));
#pragma unroll
    for (int grp = 0; grp < 8; ++grp) {
#pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int r_pos = lm.warp_in_wg * 16 + lm.group + rh * 8;
        const int c_pos = grp * 8 + lm.sub * 2;
        const int half = c_pos >> 5;
        const int blk_c = (c_pos & 31) >> 2;
        const uint32_t db_addr = base_db + static_cast<uint32_t>(half * 64 * 128 + r_pos * 128) +
                                 (static_cast<uint32_t>(blk_c ^ (r_pos & 7)) << 4) +
                                 static_cast<uint32_t>((c_pos & 3) * 4);
        float prev0 = 0.f, prev1 = 0.f;
        asm volatile("{ .reg .pred p; setp.eq.s32 p, %3, 0; @p ld.shared.v2.f32 {%0, %1}, [%2]; }\n"
                     : "+f"(prev0), "+f"(prev1) : "r"(db_addr), "r"(lm.wg_slot) : "memory");
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n"
                     :: "r"(db_addr),
                        "f"(prev0 + db_tile[grp * 4 + rh * 2 + 0]),
                        "f"(prev1 + db_tile[grp * 4 + rh * 2 + 1]) : "memory");
      }
    }
    if (lm.wg_slot == 0) fence_proxy_async();
    __syncwarp();
    if (lm.lane == 0) arrive((lm.wg_slot == 1) ? bar_db_mid : bar_db_ready);
    ++db_seq;
#pragma unroll
    for (int idx = 0; idx < 32; ++idx) db_tile[idx] = 0.f;
  };
  auto release_stage = [&]() __attribute__((always_inline)) {
    fence_proxy_async();
    __syncwarp();
    if (lm.lane == 0) arrive(bar_s_free(mma_slot));
    if (++mma_slot == q8::NS) mma_slot = 0;
  };

  int iter = 0;
  for (int task = blockIdx.x; task < ntasks; task += gridDim.x) {
    int batch, head, qtile, g_lo, g_hi, slab;
    unpack_task(task, batch, head, qtile, g_lo, g_hi, slab);
    for (int grp = g_lo; grp < g_hi; ++grp, ++iter) {
      cur_b = batch;
      cur_h = head;
      cur_qt = qtile;
      cur_g = grp;
      const int q_local = qtile * q8::BQ + lm.warp_in_wg * 16 + lm.group;
      const bool valid0 = (q_local < S);
      const bool valid1 = (q_local + 8 < S);
#pragma unroll
      for (int r = 0; r < q8::RW; ++r) {
#pragma unroll
        for (int idx = 0; idx < 16; ++idx) dq_acc[r][idx] = 0.f;
      }
#pragma unroll
      for (int idx = 0; idx < 32; ++idx) db_tile[idx] = 0.f;

      wait(bar_q_full, static_cast<uint32_t>(iter & 1));
      issue_scores(0);
      wg_wait<0>();
      fence_regs(s_tile);
      fence_regs(dp_tile);
      eval_ds(0, min(q8::BK, S));
      quantize_ds();

      for (int ktile = 0; ktile < ks_total; ++ktile) {
        const int k_valid = min(q8::BK, S - ktile * q8::BK);
#pragma unroll
        for (int r = 1; r < q8::RW; ++r) {
          issue_scores(r);
          issue_dq(r - 1);
          wg_wait<1>();
          fence_regs(s_tile);
          fence_regs(dp_tile);
          eval_ds(r, k_valid);
          wg_wait<0>();
          fence_regs(dq_acc[r - 1]);
          quantize_ds();
        }
        flush_dbias();
        cons.step(q8::NS);
        if (ktile + 1 < ks_total) {
          issue_scores(0);
          issue_dq(q8::RW - 1);
          wg_wait<1>();
          fence_regs(s_tile);
          fence_regs(dp_tile);
          eval_ds(0, min(q8::BK, S - (ktile + 1) * q8::BK));
          wg_wait<0>();
          fence_regs(dq_acc[q8::RW - 1]);
          release_stage();
          quantize_ds();
        }
      }
      wg_fence();
      issue_dq(q8::RW - 1);
      wg_wait<0>();
#pragma unroll
      for (int r = 0; r < q8::RW; ++r) fence_regs(dq_acc[r]);
      release_stage();
      __syncwarp();
      if (lm.lane == 0) arrive(bar_q_free);

#pragma unroll
      for (int r = 0; r < q8::RW; ++r) {
        const int n_row = grp * q8::QR + lm.wg_slot * q8::RW + r;
        if (n_row >= N) continue;
        const long row_base = static_cast<long>(row_origin(batch, n_row)) + q_local;
        if (valid0) store_head_row_bf16(DQ, row_base, ldo, head, dq_acc[r], scale, 0, lm);
        if (valid1) store_head_row_bf16(DQ, row_base, ldo, head, dq_acc[r], scale, 1, lm);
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
constexpr int BM = 128;
constexpr int NX = 2;
constexpr int NR = 2;
constexpr int XT = BM * C;
constexpr int HT = BM * 64;
constexpr int THREADS = 384;
constexpr int SMEM = (4 * C * C + NR * HT + NX * XT) * 2 + (NH + 1) * C * 4 + 256;
static_assert(SMEM <= 232448, "smem hb");
}  // namespace hb

template <bool ADD_RES>
__global__ void __launch_bounds__(hb::THREADS, 1) ta_short_head_bwd_wgmma(
    int L, int jb_used, int nchunks, int ntiles, float eps, int tr,
    const __grid_constant__ CUtensorMap tma_d0, const __grid_constant__ CUtensorMap tma_d1,
    const __grid_constant__ CUtensorMap tma_d2, const __grid_constant__ CUtensorMap tma_d3,
    const __grid_constant__ CUtensorMap tma_x, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_dx,
    const float* __restrict__ DB,
    const float* __restrict__ WB,
    const float* __restrict__ LNW,
    const uint8_t* __restrict__ ROW_VALID) {
  extern __shared__ __align__(1024) unsigned char arena[];
  if ((sa(arena) & 1023u) != 0u) __trap();
  const uint32_t base_w = sa(arena);
  const uint32_t base_r = base_w + static_cast<uint32_t>(4 * C * C * 2);
  const uint32_t base_x = base_r + static_cast<uint32_t>(hb::NR * hb::HT * 2);
  const uint32_t base_p = base_x + static_cast<uint32_t>(hb::NX * hb::XT * 2);
  const uint32_t base_bar = base_p + static_cast<uint32_t>((NH + 1) * C * 4);
  float* param_buf = reinterpret_cast<float*>(arena + (base_p - base_w));

  const uint32_t bar_w_ready = base_bar;
  auto bar_x_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + s); };
  auto bar_x_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + hb::NX + s); };
  auto bar_r_full = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + 2 * hb::NX + s); };
  auto bar_r_free = [&](int s) { return base_bar + 8u * static_cast<uint32_t>(1 + 2 * hb::NX + hb::NR + s); };

  const int tid = threadIdx.x;
  const int wg_id = tid >> 7;
  for (int idx = tid; idx < (NH + 1) * C; idx += hb::THREADS) {
    param_buf[idx] = (idx < NH * C) ? WB[idx] : LNW[idx - NH * C];
  }
  if (tid == 0) {
    uint64_t* bar_arr = reinterpret_cast<uint64_t*>(arena + (base_bar - base_w));
    bar_init(bar_arr, 1u);
    for (int s = 0; s < hb::NX; ++s) {
      bar_init(bar_arr + 1 + s, 1u);
      bar_init(bar_arr + 1 + hb::NX + s, 8u);
    }
    for (int s = 0; s < hb::NR; ++s) {
      bar_init(bar_arr + 1 + 2 * hb::NX + s, 1u);
      bar_init(bar_arr + 1 + 2 * hb::NX + hb::NR + s, 2u);
    }
    bar_init_fence();
  }
  __syncthreads();

  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      const CUtensorMap* grad_maps[4] = {&tma_d0, &tma_d1, &tma_d2, &tma_d3};
      for (int m = 0; m < 4; ++m) prefetch_map(grad_maps[m]);
      prefetch_map(&tma_x);
      prefetch_map(&tma_w);
      expect_tx(bar_w_ready, static_cast<uint32_t>(4 * C * C * 2));
      for (int kh = 0; kh < 2; ++kh) {
        for (int blk = 0; blk < 2; ++blk) {
          const uint32_t w_dst = base_w + static_cast<uint32_t>((kh * 4 * C + blk * 256) * 128);
          load_2d(&tma_w, w_dst, bar_w_ready, kh * 64, blk * 256);
        }
      }
      RingCursor x_prod{0, 0};
      RingCursor r_prod{0, 0};
      for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
        wait(bar_x_free(x_prod.slot), static_cast<uint32_t>(x_prod.phase ^ 1));
        expect_tx(bar_x_full(x_prod.slot), static_cast<uint32_t>(hb::XT * 2));
        for (int half = 0; half < 2; ++half) {
          const ChunkGeom cg = decode_chunk_geom(tile_idx * 2 + half, nchunks, jb_used, L);
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t x_dst = base_x + static_cast<uint32_t>(
                (x_prod.slot * hb::XT + kh * hb::BM * 64 + half * 64 * 64) * 2);
            if (tr != 0) load_4d(&tma_x, x_dst, bar_x_full(x_prod.slot), kh * 64, cg.col_j0, cg.row_i, cg.batch);
            else load_3d(&tma_x, x_dst, bar_x_full(x_prod.slot), kh * 64, cg.col_j0, cg.batch_row);
          }
        }
        x_prod.step(hb::NX);

        for (int m = 0; m < 4; ++m) {
          for (int kh = 0; kh < 2; ++kh) {
            wait(bar_r_free(r_prod.slot), static_cast<uint32_t>(r_prod.phase ^ 1));
            expect_tx(bar_r_full(r_prod.slot), static_cast<uint32_t>(hb::HT * 2));
            for (int half = 0; half < 2; ++half) {
              const ChunkGeom cg = decode_chunk_geom(tile_idx * 2 + half, nchunks, jb_used, L);
              const uint32_t r_dst = base_r + static_cast<uint32_t>(r_prod.slot * hb::HT * 2 + half * 64 * 128);
              load_3d(grad_maps[m], r_dst, bar_r_full(r_prod.slot), kh * 64, cg.col_j0, cg.batch_row);
            }
            r_prod.step(hb::NR);
          }
        }
      }
    }
    return;
  }

  reg_alloc<232>();
  const WgLaneMap lm = WgLaneMap::make(tid, wg_id, true);
  wait(bar_w_ready, 0u);
  RingCursor x_cons{0, 0};
  RingCursor r_cons{0, 0};

  for (int tile_idx = blockIdx.x; tile_idx < ntiles; tile_idx += gridDim.x) {
    const ChunkGeom cg = decode_chunk_geom(tile_idx * 2 + lm.wg_slot, nchunks, jb_used, L);
    const int j_lo = cg.col_j0 + lm.warp_in_wg * 16 + lm.group;
    const int j_hi = j_lo + 8;
    float db_reg[2][NH];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int j_col = (rh != 0) ? j_hi : j_lo;
      const bool ok = cg.valid && (j_col < L);
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        db_reg[rh][h] = ok ? DB[(static_cast<long>(cg.batch * NH + h) * L + cg.row_i) * L + j_col] : 0.f;
      }
    }

    float d_norm[64];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        wait(bar_r_full(r_cons.slot), static_cast<uint32_t>(r_cons.phase));
        const uint32_t tile_r = base_r + static_cast<uint32_t>(r_cons.slot * hb::HT * 2 + lm.wg_slot * 64 * 128);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t w_off = static_cast<uint32_t>((m * C + kh * 64 + kk * 16) * 128);
          mma_ss_n128<0, 1>(d_norm, desc_k128(tile_r + static_cast<uint32_t>(kk * 32)),
                            desc_mn128(base_w + w_off, 4u * C * 128u),
                            ((m | kh | kk) != 0) ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(d_norm);
        if (lm.wg_tid == 0) arrive(bar_r_free(r_cons.slot));
        r_cons.step(hb::NR);
      }
    }

#pragma unroll
    for (int seg = 0; seg < 16; ++seg) {
      const int col = seg * 8 + lm.sub * 2;
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        const float2 wb_v = *reinterpret_cast<const float2*>(param_buf + h * C + col);
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          d_norm[seg * 4 + rh * 2 + 0] = fmaf(db_reg[rh][h], wb_v.x, d_norm[seg * 4 + rh * 2 + 0]);
          d_norm[seg * 4 + rh * 2 + 1] = fmaf(db_reg[rh][h], wb_v.y, d_norm[seg * 4 + rh * 2 + 1]);
        }
      }
    }

    wait(bar_x_full(x_cons.slot), static_cast<uint32_t>(x_cons.phase));
    const uint32_t stage_x = base_x + static_cast<uint32_t>(x_cons.slot * hb::XT * 2);
    const bool i_valid = (ROW_VALID == nullptr) || (ROW_VALID[cg.row_i] != 0);
    const bool live_lo = cg.valid && (j_lo < L) && i_valid &&
                         ((ROW_VALID == nullptr) || (ROW_VALID[j_lo] != 0));
    const bool live_hi = cg.valid && (j_hi < L) && i_valid &&
                         ((ROW_VALID == nullptr) || (ROW_VALID[j_hi] != 0));
    apply_ln_bwd_store(stage_x, hb::BM, lm, d_norm, param_buf + NH * C, eps, live_lo, live_hi);
    fence_proxy_async();
    named_sync(3 + lm.wg_slot, 128);
    if (lm.wg_tid == 0 && cg.valid) {
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = stage_x + static_cast<uint32_t>(kh * hb::BM * 128 + lm.wg_slot * 64 * 128);
        if constexpr (ADD_RES) {
          if (tr != 0) reduce_add_4d(&tma_dx, src, kh * 64, cg.col_j0, cg.row_i, cg.batch);
          else reduce_add_3d(&tma_dx, src, kh * 64, cg.col_j0, cg.batch_row);
        } else {
          if (tr != 0) store_4d(&tma_dx, src, kh * 64, cg.col_j0, cg.row_i, cg.batch);
          else store_3d(&tma_dx, src, kh * 64, cg.col_j0, cg.batch_row);
        }
      }
      bulk_commit();
      bulk_wait_read<0>();
    }
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(x_cons.slot));
    x_cons.step(hb::NX);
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
  auto compute_gy_chunk = [&](int ng, float (&gy)[4][4]) __attribute__((always_inline)) {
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
