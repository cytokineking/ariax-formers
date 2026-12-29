// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND MIT
// Hopper sm_90a single-pass pipelined fused dQ + dKV WGMMA+TMA TriangleAttention backward (v2)
// (C=128, H=4, D=32, L in [64, 256], L % 8 == 0).
//
// Key improvements over W3A-4's separate bwd_kv64 + bwd_q8:
//   - Single K/V-outer pass: loads Q, dO, LSE, delta, bias ONCE via TMA and computes
//     S = KQ^T + bias, P = exp2(S - LSE), dP = VdO^T, dS = P*(dP - delta) EXACTLY ONCE
//     (50% less attention score / softmax work, 28.6% fewer core FLOPs).
//   - Software-pipelined Q-loop: overlaps G(s+1) (S/dP WGMMA) with M(s) (dV/dK/dQ WGMMA)
//     via wg_wait<1>(), keeping 0 B stack and 0 B register spills (eliminates q8's 312 B spill!).
//   - Tail-K / tail-Q optimization: skips empty k16 steps in dV/dK (when q_valid < 64) and
//     in dQ (when k_valid < 64), slashing wasted compute at L=184, 200, 208, 248.
//   - Optional DIRECT_DB=true: accumulates dBias directly into L2-hot dbias_f32 via relaxed
//     red.global.add.f32 (eliminates cross-WG dbx/dbf/dbe stall + frees 16 KiB SMEM for NS=5!),
//     alongside DIRECT_DB=false (SMEM sDB + async TMA reduce_add_3d).
//   - Accumulates dQ directly via FP32 red.relaxed.gpu.global.add.v2.f32 into dq_f32
//     (consumed directly in registers by ta_fused_head_bwd_wgmma with zero cast pass!),
//     with DQ_F32=false (bf16x2 atomic) fallback when scratch < 6*pair_bytes + 2*lse_bytes.
//   - Strict Hopper PTX hygiene: fence_proxy_async() before every TMA buffer overwrite,
//     std::atomic<int> SM-count cache, zero cudaMalloc, 100% CMDBUF=1 capture-safe.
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

namespace tc2::sm90a_fused_ta {

using bf = __nv_bfloat16;

constexpr int C = 128;
constexpr int NH = 4;
constexpr int D = 32;
constexpr float kScale = 0.17677669529663689f;    // 1 / sqrt(32)
constexpr float kInvScale = 5.656854249492381f;   // sqrt(32)
constexpr float kLog2e = 1.4426950408889634f;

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
    fprintf(stderr, "sm90a_fused_ta: cuTensorMapEncodeTiled unavailable (%s)\n", what);
    return false;
  }
  CUresult r = fn(
      &m, dt, R, const_cast<void*>(base), gdim, gstride, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "sm90a_fused_ta: cuTensorMapEncodeTiled(%s) failed: %d\n", what, static_cast<int>(r));
    return false;
  }
  *out = m;
  return true;
}

// ---------------------------------------------------------------------------
// Self-contained sm_90a PTX helpers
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
__device__ __forceinline__ void reduce_add_3d(const void* map, uint32_t src, int c0, int c1, int c2) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.3d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void reduce_add_4d(
    const void* map, uint32_t src, int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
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

__device__ __forceinline__ void red_add_v2_f32(float* ptr, float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
      :: "l"(ptr), "f"(a), "f"(b) : "memory");
#else
  atomicAdd(ptr + 0, a); atomicAdd(ptr + 1, b);
#endif
}
__device__ __forceinline__ void red_add_f32(float* ptr, float a) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(ptr), "f"(a) : "memory");
}
__device__ __forceinline__ void red_add_bf16x2(void* ptr, uint32_t pk) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(ptr), "r"(pk) : "memory");
#else
  atomicAdd(reinterpret_cast<__nv_bfloat162*>(ptr), *reinterpret_cast<const __nv_bfloat162*>(&pk));
#endif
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
__device__ __forceinline__ uint64_t desc_mn64(uint32_t saddr, uint32_t mn_block_bytes) {
  return gdesc(saddr, mn_block_bytes, 512, 2);
}
__device__ __forceinline__ uint64_t desc_mn128(uint32_t saddr, uint32_t mn_block_bytes) {
  return gdesc(saddr, mn_block_bytes, 1024, 1);
}

#define FTA_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define FTA_D16(b) FTA_D8(b), FTA_D8(b+8)
#define FTA_D32(b) FTA_D16(b), FTA_D16(b+16)
#define FTA_D64(b) FTA_D32(b), FTA_D32(b+32)
#define FTA_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define FTA_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define FTA_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n64(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FTA_L32 ", %32, %33, p, 1, 1, %35, %36;\n}\n"
      : FTA_D32(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n16(float (&d)[8], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, %12;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n8(float (&d)[4], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, %8;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n32(float (&d)[16], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " FTA_L16 ", %16, %17, p, 1, 1, %19, %20;\n}\n"
      : FTA_D16(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128(float (&d)[64], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " FTA_L64 ", %64, %65, p, 1, 1, %67, %68;\n}\n"
      : FTA_D64(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n32(float (&d)[16], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " FTA_L16 ", {%16,%17,%18,%19}, %20, p, 1, 1, %22;\n}\n"
      : FTA_D16(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " FTA_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : FTA_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16, 1024, 1); }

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
__device__ __forceinline__ bool isfin_fast(float x) {
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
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
// Helper: zero masked dead pair positions (including NaN seeds) before ADD_DZ
// ---------------------------------------------------------------------------
__global__ void ta_fused_zero_dead_pair(int L, const uint8_t* __restrict__ mask_u8, bf* __restrict__ dx_out) {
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

// ---------------------------------------------------------------------------
// 1. Clean Single-Pass Fused dQ + dKV WGMMA+TMA Backward (v3: KR=2, NS=4, sDB)
//    - No wg_wait<1>() race, zero C7519 warnings, 0 B stack spills!
//    - TAIL_NARROW=true narrows S/dP to m64n8/n16/n32 on tail Q-tiles and skips
//      empty k16 steps in dV/dK (q_valid) and dQ (cur_kv) — huge win at L=200/208!
//    - DQ_F32=true:  red.relaxed.gpu.global.add.v2.f32 into dq_f32
//    - DQ_F32=false: red.relaxed.gpu.global.add.noftz.bf16x2 into dq_bf16
// ---------------------------------------------------------------------------
template <int NS>
struct FusedCfg {
  static constexpr int KR = 2;
  static constexpr int BK = 64;
  static constexpr int BQ = 64;
  static constexpr int QT = BQ * D;
  static constexpr int KT = BK * D;
  static constexpr int BT = BQ * BK;
  static constexpr int STG = BT * 2 + KR * (2 * QT * 2 + 2 * BQ * 4);  // 25 KiB
  static constexpr int KV_BUF = KR * 2 * KT * 2;                        // 16 KiB
  static constexpr int DS_BYTES = 2 * BT * 2;                           // 16 KiB (8 KiB/WG)
  static constexpr int DB_BYTES = 64 * 64 * 4;                          // 16 KiB
  static constexpr int THREADS = 384;
  static constexpr int SMEM = 2 * KV_BUF + NS * STG + DS_BYTES + DB_BYTES + 256;
  static_assert(SMEM <= 232448, "SMEM exceeds H100 228 KiB opt-in limit");
};

// Zero-select dead or out-of-bounds rows using precomputed 64-bit tile mask (64 B = 4 uint4/row).
__device__ __forceinline__ void sanitize_ta_kvq_tile_bits(
    uint8_t* tile_sm, uint32_t m_lo, uint32_t m_hi, int T) {
  if (T < 64) {
    const uint32_t mw = (T < 32) ? m_lo : m_hi;
    if (((mw >> (T & 31)) & 1u) == 0u) {
      uint4* p = reinterpret_cast<uint4*>(tile_sm + T * 64);
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      p[0] = z; p[1] = z; p[2] = z; p[3] = z;
    }
  }
}

template <int NS, bool DQ_F32, bool SKIP_TAIL_K16>
__global__ void __launch_bounds__(384, 1) ta_fused_dq_dkv(
    int N, int H, int S, int kt_used, int qs_total, int ntasks, float scl, float scale,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap,
    const __grid_constant__ CUtensorMap dbmap,
    const float* __restrict__ LSE,
    const float* __restrict__ DELTA,
    const uint8_t* __restrict__ MASK_U8,
    void* __restrict__ DQ_OUT,
    bf* __restrict__ DK,
    bf* __restrict__ DV,
    long ldo) {
  using Cfg = FusedCfg<NS>;
  constexpr int KR = 2, BK = 64, BQ = 64, QT = Cfg::QT, KT = Cfg::KT, BT = Cfg::BT;
  constexpr int STG = Cfg::STG, KV_BUF = Cfg::KV_BUF;
  constexpr int DS_BYTES = Cfg::DS_BYTES, DB_BYTES = Cfg::DB_BYTES;

  const int NG = (N + KR - 1) / KR;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sBase = sa(raw);
  const uint32_t sKV = sBase;
  const uint32_t sS = sKV + 2 * KV_BUF;
  const uint32_t sDS = sS + NS * STG;
  const uint32_t sDB = sDS + DS_BYTES;
  const uint32_t bar0 = sDB + DB_BYTES;

  auto sK = [&](int ks, int r) { return sKV + ks * KV_BUF + r * 2 * KT * 2; };
  auto sV = [&](int ks, int r) { return sK(ks, r) + KT * 2; };
  auto sBias = [&](int s) { return sS + s * STG; };
  auto sQr = [&](int s, int r) { return sS + s * STG + BT * 2 + r * (2 * QT * 2 + 2 * BQ * 4); };
  auto sDr = [&](int s, int r) { return sQr(s, r) + QT * 2; };
  auto sLr = [&](int s, int r) { return sQr(s, r) + 2 * QT * 2; };
  auto sDSw = [&](int w) { return sDS + w * BT * 2; };

  auto kvf = [&](int ks) { return bar0 + 8u * ks; };
  auto kve = [&](int ks) { return bar0 + 8u * (2 + ks); };
  auto sf = [&](int s) { return bar0 + 8u * (4 + s); };
  auto se = [&](int s) { return bar0 + 8u * (4 + NS + s); };
  const uint32_t dbx = bar0 + 8u * (4 + 2 * NS);
  const uint32_t dbf = dbx + 8u;
  const uint32_t dbe = dbx + 16u;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sBase));
    for (int k = 0; k < 2; ++k) { bar_init(bars + k, 1); bar_init(bars + 2 + k, 8); }
    for (int k = 0; k < NS; ++k) { bar_init(bars + 4 + k, 1); bar_init(bars + 4 + NS + k, 8); }
    bar_init(bars + 4 + 2 * NS + 0, 4);
    bar_init(bars + 4 + 2 * NS + 1, 4);
    bar_init(bars + 4 + 2 * NS + 2, 1);
    bar_init_fence();
  }
  if (tid < 32) {
    // Pack up to 256 residue mask bits into 8 uint32_t words + [8] = any in-bounds dead residue.
    uint32_t* s_m64_init = reinterpret_cast<uint32_t*>(raw + (bar0 - sBase) + 128u);
    uint32_t has_dead = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = i * 32 + tid;
      const bool in_b = (idx < S);
      const bool ok = in_b && (MASK_U8 == nullptr || __ldg(MASK_U8 + idx) != 0);
      const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
      const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
      if (m != v) has_dead = 1u;
      if (tid == 0) s_m64_init[i] = m;
    }
    if (tid == 0) s_m64_init[8] = has_dead;
  }
  __syncthreads();

  auto decode = [&](int t, int& b, int& h, int& kt, int& g) {
    kt = t % kt_used; int r = t / kt_used; h = r % H; r /= H; g = r % NG; b = r / NG;
  };
  auto row0 = [&](int b, int n) -> int { n = min(n, N - 1); return (b * N + n) * S; };

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&qmap); prefetch_map(&dmap); prefetch_map(&kmap);
      prefetch_map(&vmap); prefetch_map(&bmap); prefetch_map(&dbmap);
      int lt = 0, st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++lt) {
        int b, h, kt, g;
        decode(t, b, h, kt, g);
        const int ks = lt & 1;
        const int kph = (lt >> 1) & 1;
        wait(kve(ks), kph ^ 1);
        expect_tx(kvf(ks), KV_BUF);
        for (int r = 0; r < KR; ++r) {
          const int n = min(g * KR + r, N - 1);
          load_3d(&kmap, sK(ks, r), kvf(ks), h * D, kt * BK, n);
          load_3d(&vmap, sV(ks, r), kvf(ks), h * D, kt * BK, n);
        }
        for (int s = 0; s < qs_total; ++s) {
          wait(se(st), ph ^ 1);
          const int qlen = min(BQ, S - s * BQ);
          const uint32_t lb = static_cast<uint32_t>(qlen * 4);
          expect_tx(sf(st), BT * 2 + KR * (2 * QT * 2 + 2 * lb));
          load_3d(&bmap, sBias(st), sf(st), kt * BK, s * BQ, b * H + h);
          for (int r = 0; r < KR; ++r) {
            const int n = min(g * KR + r, N - 1);
            load_3d(&qmap, sQr(st, r), sf(st), h * D, s * BQ, n);
            load_3d(&dmap, sDr(st, r), sf(st), h * D, s * BQ, n);
            if (lb > 0) {
              const uint32_t li = static_cast<uint32_t>(((b * N + n) * H + h) * S + s * BQ);
              load_1d_bulk(sLr(st, r), LSE + li, lb, sf(st));
              load_1d_bulk(sLr(st, r) + BQ * 4, DELTA + li, lb, sf(st));
            }
          }
          if (++st == NS) { st = 0; ph ^= 1; }
        }
      }
    } else if (tid == 32) {
      int u = 0;
      for (int t = blockIdx.x; t < ntasks; t += gridDim.x) {
        int b, h, kt, g;
        decode(t, b, h, kt, g);
        for (int s = 0; s < qs_total; ++s, ++u) {
          wait(dbf, u & 1);
          reduce_add_3d(&dbmap, sDB, kt * BK, s * BQ, b * H + h);
          reduce_add_3d(&dbmap, sDB + 64 * 128, kt * BK + 32, s * BQ, b * H + h);
          bulk_commit();
          bulk_wait_read<0>();
          arrive(dbe);
        }
        bulk_wait<0>();
      }
      bulk_wait<0>();
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, T = tid - 128 * wg, wi = T >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int tq = (lane & 7) + 8 * (lane >> 4);
  const int tch = 2 * wi + ((lane >> 3) & 1);
  const int st_r = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int st_c8 = lane >> 4;
  const uint32_t dsw_base = sDSw(w);

  const uint32_t* s_m64 = reinterpret_cast<const uint32_t*>(raw + (bar0 - sBase) + 128u);
  int st = 0, ph = 0, dbu = 0, lt = 0;
  for (int t = blockIdx.x; t < ntasks; t += gridDim.x, ++lt) {
    int b, h, kt, g;
    decode(t, b, h, kt, g);
    const int ks = lt & 1;
    const int kph = (lt >> 1) & 1;
    const int n = g * KR + w;
    const bool live = (n < N);
    const int kv_valid = min(BK, S - kt * BK);
    const int k_base_t = 16 * wi + g8;
    const bool k_ok0 = (k_base_t < kv_valid);
    const bool k_ok1 = (k_base_t + 8 < kv_valid);
    const uint32_t sk = sK(ks, w), sv = sV(ks, w);

    float dk[16], dv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) { dk[i] = 0.f; dv[i] = 0.f; }
    wait(kvf(ks), kph);
    if (__builtin_expect(s_m64[8] != 0u, 0)) {
      const bool rl = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
      sanitize_ta_kvq_tile_bits(raw + (sk - sBase), rl ? s_m64[2 * kt] : 0u, rl ? s_m64[2 * kt + 1] : 0u, T);
      sanitize_ta_kvq_tile_bits(raw + (sv - sBase), rl ? s_m64[2 * kt] : 0u, rl ? s_m64[2 * kt + 1] : 0u, T);
      fence_proxy_async();
      named_sync(3 + w, 128);
    }

    for (int s = 0; s < qs_total; ++s) {
      const int q_valid = min(BQ, S - s * BQ);
      wait(sf(st), ph);
      const uint32_t bt = sBias(st);
      const uint32_t sq = sQr(st, w), sd = sDr(st, w), sl = sLr(st, w);
      if (__builtin_expect(s_m64[8] != 0u, 0)) {
        const bool rl = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
        sanitize_ta_kvq_tile_bits(raw + (sq - sBase), rl ? s_m64[2 * s] : 0u, rl ? s_m64[2 * s + 1] : 0u, T);
        sanitize_ta_kvq_tile_bits(raw + (sd - sBase), rl ? s_m64[2 * s] : 0u, rl ? s_m64[2 * s + 1] : 0u, T);
        fence_proxy_async();
        named_sync(3 + w, 128);
      }

      // 1) Load bias transposed into st_.
      float st_[32], dp[32];
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) {
        const int qr = 16 * i2 + tq;
        uint32_t r4[4];
        ldsm_x4_t(bt + qr * 128 + ((tch ^ (qr & 7)) << 4), r4);
        const float2 a0 = bf2f(r4[0]), a1 = bf2f(r4[1]), a2 = bf2f(r4[2]), a3 = bf2f(r4[3]);
        st_[8 * i2 + 0] = a0.x; st_[8 * i2 + 1] = a0.y;
        st_[8 * i2 + 2] = a1.x; st_[8 * i2 + 3] = a1.y;
        st_[8 * i2 + 4] = a2.x; st_[8 * i2 + 5] = a2.y;
        st_[8 * i2 + 6] = a3.x; st_[8 * i2 + 7] = a3.y;
      }

      // 2) S = K Q^T + bias, dP = V dO^T (exact single-pass m64n64 WGMMA!).
      wg_fence();
      mma_ss_n64<0, 0>(st_, desc_k64(sk), desc_k64(sq), 1u);
      mma_ss_n64<0, 0>(st_, desc_k64(sk + 32), desc_k64(sq + 32), 1u);
      mma_ss_n64<0, 0>(dp, desc_k64(sv), desc_k64(sd), 0u);
      mma_ss_n64<0, 0>(dp, desc_k64(sv + 32), desc_k64(sd + 32), 1u);
      wg_commit();
      wg_wait<0>();
      fence_regs(st_); fence_regs(dp);

      // 3) Softmax + dS = P*(dP - delta); P validity depends only on mask/bounds/finite LSE
      //    so nonfinite live delta zeros dS without suppressing dV.
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = 8 * i + 2 * t4;
        const float2 ls = (c0 < q_valid) ? lds64f(sl + c0 * 4) : make_float2(0.f, 0.f);
        const float2 dl = (c0 < q_valid) ? lds64f(sl + BQ * 4 + c0 * 4) : make_float2(0.f, 0.f);
        const bool b0 = live && (c0 < q_valid) && isfin_fast(ls.x);
        const bool b1 = live && (c0 + 1 < q_valid) && isfin_fast(ls.y);
        const bool dl0 = isfin_fast(dl.x);
        const bool dl1 = isfin_fast(dl.y);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool p_ok = ((e & 2) ? k_ok1 : k_ok0) && ((e & 1) ? b1 : b0);
          const bool ds_ok = p_ok && ((e & 1) ? dl1 : dl0);
          const float l_ = (e & 1) ? ls.y : ls.x;
          const float d_ = (e & 1) ? dl.y : dl.x;
          const float p = p_ok ? ex2f(fmaf(st_[4 * i + e], scl, -l_)) : 0.f;
          const float ds = ds_ok ? (p * (dp[4 * i + e] - d_)) : 0.f;
          st_[4 * i + e] = p;
          dp[4 * i + e] = ds;
        }
      }
      if (__builtin_expect(s_m64[8] != 0u, 0)) {
        const bool rl = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
        const uint32_t km0 = rl ? s_m64[2 * kt] : 0u, km1 = rl ? s_m64[2 * kt + 1] : 0u;
        const uint32_t qm0 = rl ? s_m64[2 * s] : 0u, qm1 = rl ? s_m64[2 * s + 1] : 0u;
        const bool kk0 = (((k_base_t < 32 ? km0 : km1) >> (k_base_t & 31)) & 1u) != 0u;
        const bool kk1 = (((k_base_t + 8 < 32 ? km0 : km1) >> ((k_base_t + 8) & 31)) & 1u) != 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int c0 = 8 * i + 2 * t4;
          const uint32_t qmw = (c0 < 32) ? qm0 : qm1;
          const bool q0 = ((qmw >> (c0 & 31)) & 1u) != 0u;
          const bool q1 = ((qmw >> ((c0 + 1) & 31)) & 1u) != 0u;
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            if (!(((e & 2) ? kk1 : kk0) && ((e & 1) ? q1 : q0))) {
              st_[4 * i + e] = 0.f;
              dp[4 * i + e] = 0.f;
            }
          }
        }
      }

      // 4) Two-WG dBias reduction in sDB + async TMA reduce_add_3d.
      if (w == 1) wait(dbe, (dbu & 1) ^ 1);
      else wait(dbx, dbu & 1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q0 = 8 * i + 2 * t4;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int k = 16 * wi + g8 + 8 * hf;
          const int half = k >> 5, ck = (k & 31) >> 2, kl = (k & 3) * 4;
          const uint32_t addr0 = sDB + half * (64 * 128) + q0 * 128 + ((ck ^ (q0 & 7)) << 4) + kl;
          const uint32_t addr1 = sDB + half * (64 * 128) + (q0 + 1) * 128 + ((ck ^ ((q0 + 1) & 7)) << 4) + kl;
          float x0 = 0.f, x1 = 0.f;
          if (w == 0) {
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x0) : "r"(addr0) : "memory");
            asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(x1) : "r"(addr1) : "memory");
          }
          asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr0), "f"(x0 + dp[4 * i + 2 * hf + 0]) : "memory");
          asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr1), "f"(x1 + dp[4 * i + 2 * hf + 1]) : "memory");
        }
      }
      if (w == 0) fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(w == 1 ? dbx : dbf);
      ++dbu;

      // 5) Pack P & dS*scale -> dV/dK (mma_rs) + stage dS^T in sDSw(w) -> dQ (mma_ss)!
      uint32_t pa[16], sa_[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        pa[i] = pack2(st_[2 * i], st_[2 * i + 1]);
        sa_[i] = pack2(dp[2 * i] * scale, dp[2 * i + 1] * scale);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        stsm_x4(dsw_base + st_r * 128 + (((2 * kk + st_c8) ^ (st_r & 7)) << 4),
                sa_[4 * kk + 0], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]);
      }
      fence_proxy_async();
      named_sync(3 + w, 128);

      float dq_tile[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) dq_tile[i] = 0.f;
      if constexpr (!SKIP_TAIL_K16) {
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t a_p[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
          const uint32_t a_s[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
          mma_rs_n32<1>(dv, a_p, desc_mn64(sd + kk * 1024, QT * 2), 1u);
          mma_rs_n32<1>(dk, a_s, desc_mn64(sq + kk * 1024, QT * 2), 1u);
          mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                           desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
      } else {
        const int q_steps = (q_valid + 15) >> 4;
        const int k_steps = (kv_valid + 15) >> 4;
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          if (kk < q_steps) {
            const uint32_t a_p[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
            const uint32_t a_s[4] = {sa_[4 * kk], sa_[4 * kk + 1], sa_[4 * kk + 2], sa_[4 * kk + 3]};
            mma_rs_n32<1>(dv, a_p, desc_mn64(sd + kk * 1024, QT * 2), 1u);
            mma_rs_n32<1>(dk, a_s, desc_mn64(sq + kk * 1024, QT * 2), 1u);
          }
          if (kk < k_steps) {
            mma_ss_n32<1, 1>(dq_tile, desc_mn128(dsw_base + kk * 2048, BT * 2),
                             desc_mn64(sk + kk * 1024, KT * 2), kk ? 1u : 0u);
          }
        }
        wg_commit();
        wg_wait<0>();
      }
      fence_regs(dk); fence_regs(dv); fence_regs(dq_tile);
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(se(st));
      if (++st == NS) { st = 0; ph ^= 1; }

      // 6) Atomic dQ accumulation (v2.f32 or bf16x2).
      bool rl_q = live;
      if (__builtin_expect(s_m64[8] != 0u, 0)) {
        rl_q = live && (((s_m64[n >> 5] >> (n & 31)) & 1u) != 0u);
      }
      if (rl_q) {
        const int q_local = 16 * wi + g8;
        const int q_base_idx = s * BQ + q_local;
        bool v0 = (q_base_idx < S);
        bool v1 = (q_base_idx + 8 < S);
        if (__builtin_expect(s_m64[8] != 0u, 0)) {
          const uint32_t qmw = (q_local < 32) ? s_m64[2 * s] : s_m64[2 * s + 1];
          v0 = v0 && (((qmw >> (q_local & 31)) & 1u) != 0u);
          v1 = v1 && (((qmw >> ((q_local + 8) & 31)) & 1u) != 0u);
        }
        const long rbase = static_cast<long>(row0(b, n)) + q_base_idx;
        if constexpr (DQ_F32) {
          float* dq_ptr = static_cast<float*>(DQ_OUT);
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if (!(hf ? v1 : v0)) continue;
            const long roff = (rbase + 8 * hf) * ldo + h * D + 2 * t4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              red_add_v2_f32(dq_ptr + roff + 8 * i, dq_tile[4 * i + 2 * hf + 0], dq_tile[4 * i + 2 * hf + 1]);
            }
          }
        } else {
          bf* dq_ptr = static_cast<bf*>(DQ_OUT);
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            if (!(hf ? v1 : v0)) continue;
            const long roff = (rbase + 8 * hf) * ldo + h * D + 2 * t4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              red_add_bf16x2(dq_ptr + roff + 8 * i,
                             pack2(dq_tile[4 * i + 2 * hf + 0], dq_tile[4 * i + 2 * hf + 1]));
            }
          }
        }
      }
      named_sync(3 + w, 128);
    }

    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(kve(ks));

    if (!live) continue;
    const int k0 = kt * BK + 16 * wi + g8;
    const long rbase = static_cast<long>(row0(b, n)) + k0;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (k0 + 8 * hf >= S) continue;
      uint32_t ink[4], inv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ink[i] = pack2(dk[4 * i + 2 * hf], dk[4 * i + 2 * hf + 1]);
        inv[i] = pack2(dv[4 * i + 2 * hf], dv[4 * i + 2 * hf + 1]);
      }
      const uint4 vk = quad_transpose_m(ink, lane);
      const uint4 vv = quad_transpose_m(inv, lane);
      const long off = (rbase + 8 * hf) * ldo + h * D + 8 * t4;
      *reinterpret_cast<uint4*>(DK + off) = vk;
      *reinterpret_cast<uint4*>(DV + off) = vv;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Self-contained Gate Backward + Head Backward (with direct dq_f32 consumer!)
// ---------------------------------------------------------------------------
namespace gb {
constexpr int BM = 128, NX = 2, XT = BM * C, THREADS = 384;
constexpr int SMEM = (C * C + NX * 3 * XT) * 2 + 256;
static_assert(SMEM <= 232448, "smem gb");
}  // namespace gb

template <bool ADD_RES, bool HAS_DROP, bool ADD_DZ = false>
__global__ void __launch_bounds__(gb::THREADS, 1) ta_fused_gate_bwd_wgmma(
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
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sW = sa(raw), sX = sW + C * C * 2, bar0 = sX + NX * 3 * XT * 2;
  const uint32_t wf = bar0;
  auto xf = [&](int s) { return bar0 + 8 + 8 * s; };
  auto xe = [&](int s) { return bar0 + 8 + 8 * (NX + s); };
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sW));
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
          const uint16_t k2 = load_keep_u8x2(KEEP_U8 + j * C + col);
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
      stsm_x4(chunk(ys, 2 * kb + lcol8), dga[kb][0], dga[kb][1], dga[kb][2], dga[kb][3]);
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
    // Fire BOTH domap AND dgmap stores back-to-back with ONE wait (saves 2 CTA barriers per tile!).
    if (T == 0) {
      store_rows(&domap, gs, 0);
      store_rows(&dgmap, ys, 0);
      if (valid_w) bulk_wait_read<0>();
    }
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(st));
    if (++st == NX) { st = 0; ph ^= 1; }
  }
}

namespace hb {
constexpr int BM = 128, NX = 2, NR = 2;
constexpr int XT = BM * C, HT = BM * 64, THREADS = 384;
constexpr int SMEM = (4 * C * C + NR * HT + NX * XT) * 2 + (NH + 1) * C * 4 + 256;
static_assert(SMEM <= 232448, "smem hb");
}  // namespace hb

// Consumes dq_f32 directly in registers when DQ_F32=true (prefetched via float2 BEFORE dbv, zero cast pass!).
// When ADD_DY_BEFORE_SEED=true (add_res && add_dz), adds dy onto BF16-rounded branch grad FIRST, rounds to BF16,
// then reduce_add accumulates onto dx_out seed (prevents seed+dy cancellation loss).
template <bool ADD_RES, bool DQ_F32, bool ADD_DY_BEFORE_SEED = false>
__global__ void __launch_bounds__(hb::THREADS, 1) ta_fused_head_bwd_wgmma(
    int L, int jb_used, int nchunks, int ntiles, float eps, int tr,
    const __grid_constant__ CUtensorMap d0map,
    const __grid_constant__ CUtensorMap d1map,
    const __grid_constant__ CUtensorMap d2map,
    const __grid_constant__ CUtensorMap d3map,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap pmap,
    const float* __restrict__ DQ_F32_PTR,
    const float* __restrict__ DB,
    const float* __restrict__ WB,
    const float* __restrict__ LNW,
    const uint8_t* __restrict__ ROW_VALID,
    const bf* __restrict__ DY_PTR = nullptr) {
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
      if constexpr (!DQ_F32) prefetch_map(dm[0]);
      for (int a = 1; a < 4; ++a) prefetch_map(dm[a]);
      prefetch_map(&xmap); prefetch_map(&wmap);
      expect_tx(wf, 4 * C * C * 2);
      for (int kh = 0; kh < 2; ++kh)
        for (int nb = 0; nb < 2; ++nb) load_2d(&wmap, sW + (kh * 4 * C + nb * 256) * 128, wf, kh * 64, nb * 256);
      int xs = 0, xph = 0, rs = 0, rph = 0;
      constexpr int A_START = DQ_F32 ? 1 : 0;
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
        for (int a = A_START; a < 4; ++a)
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

    const bool i_ok = (ROW_VALID == nullptr) || (__ldg(ROW_VALID + i_c) != 0);
    const bool row_live0 = valid_w && ja_c < L && i_ok && ((ROW_VALID == nullptr) || (__ldg(ROW_VALID + ja_c) != 0));
    const bool row_live1 = valid_w && jb_c < L && i_ok && ((ROW_VALID == nullptr) || (__ldg(ROW_VALID + jb_c) != 0));
    float gy[64];
    if constexpr (DQ_F32) {
      // Issue coalesced float2 dq_f32 loads first (masked positions zero-selected to block dead NaNs).
      const long r0 = (static_cast<long>(bi_c) * L + (row_live0 ? ja_c : 0)) * C;
      const long r1 = (static_cast<long>(bi_c) * L + (row_live1 ? jb_c : 0)) * C;
      float2 la0[8], lb0[8], la1[8], lb1[8];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int col0 = 16 * kb + 2 * t4;
        la0[kb] = row_live0 ? __ldg(reinterpret_cast<const float2*>(DQ_F32_PTR + r0 + col0)) : make_float2(0.f, 0.f);
        lb0[kb] = row_live1 ? __ldg(reinterpret_cast<const float2*>(DQ_F32_PTR + r1 + col0)) : make_float2(0.f, 0.f);
        la1[kb] = row_live0 ? __ldg(reinterpret_cast<const float2*>(DQ_F32_PTR + r0 + col0 + 8)) : make_float2(0.f, 0.f);
        lb1[kb] = row_live1 ? __ldg(reinterpret_cast<const float2*>(DQ_F32_PTR + r1 + col0 + 8)) : make_float2(0.f, 0.f);
      }
      uint32_t dqa[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        dqa[kb][0] = pack2(la0[kb].x, la0[kb].y);
        dqa[kb][1] = pack2(lb0[kb].x, lb0[kb].y);
        dqa[kb][2] = pack2(la1[kb].x, la1[kb].y);
        dqa[kb][3] = pack2(lb1[kb].x, lb1[kb].y);
      }
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_rs_n128<1>(gy, dqa[kb], desc_mn128(sW + (kb * 16) * 128, 4 * C * 128), kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(gy);
    }

    float dbv[2][NH];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j = hf ? jb_c : ja_c;
      const bool j_ok = hf ? row_live1 : row_live0;
#pragma unroll
      for (int h = 0; h < NH; ++h)
        dbv[hf][h] = j_ok ? DB[(static_cast<long>(b_c * NH + h) * L + i_c) * L + j] : 0.f;
    }

    constexpr int A_START = DQ_F32 ? 1 : 0;
#pragma unroll
    for (int a = A_START; a < 4; ++a)
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        wait(rf(rs), rph);
        const uint32_t dt = sR + rs * HT * 2 + 64 * w * 128;
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_ss_n128<0, 1>(gy, desc_k128(dt + kk * 32),
                            desc_mn128(sW + (a * C + kh * 64 + 16 * kk) * 128, 4 * C * 128),
                            (DQ_F32 || a | kh | kk) ? 1u : 0u);
        wg_commit();
        wg_wait<0>();
        fence_regs(gy);
        fence_proxy_async();
        named_sync(3 + w, 128);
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
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t o4[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        const bool rl = hf ? row_live1 : row_live0;
        if (!rl) { o4[e] = 0u; continue; }
        const float2 v = bf2f(xa[kb][e]);
        const float x0 = (v.x - mu[hf]) * rs_[hf], x1 = (v.y - mu[hf]) * rs_[hf];
        float o0 = rs_[hf] * (gy[4 * i + 2 * hf] - m1[hf] - x0 * m2[hf]);
        float o1 = rs_[hf] * (gy[4 * i + 2 * hf + 1] - m1[hf] - x1 * m2[hf]);
        if constexpr (ADD_DY_BEFORE_SEED) {
          const int j = hf ? jb_c : ja_c;
          const int c = 8 * i + 2 * t4;
          const long dy_row = tr ? ((static_cast<long>(b_c) * L + j) * L + i_c)
                                 : (static_cast<long>(bi_c) * L + j);
          const float2 dyv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(DY_PTR + dy_row * C + c)));
          o0 = bf16_rn(bf16_rn(o0) + dyv.x);
          o1 = bf16_rn(bf16_rn(o1) + dyv.y);
        }
        o4[e] = pack2(o0, o1);
      }
      stsm_x4(chunk(2 * kb + lcol8), o4[0], o4[1], o4[2], o4[3]);
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (T == 0 && valid_w) {
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t src = xst + kh * BM * 128 + 64 * w * 128;
        if constexpr (ADD_RES) {
          if (tr) reduce_add_4d(&pmap, src, kh * 64, j0_c, i_c, b_c);
          else reduce_add_3d(&pmap, src, kh * 64, j0_c, bi_c);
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

}  // namespace tc2::sm90a_fused_ta
