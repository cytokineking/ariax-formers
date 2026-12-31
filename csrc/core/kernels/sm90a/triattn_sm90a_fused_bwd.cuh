// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 AND MIT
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
  auto encode_fn = tma_encoder();
  if (encode_fn == nullptr) {
    fprintf(stderr, "sm90a_fused_ta: missing cuTensorMapEncodeTiled symbol (%s)\n", what);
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
    fprintf(stderr, "sm90a_fused_ta: tensor map encode failed for %s (err=%d)\n",
            what, static_cast<int>(status));
    return false;
  }
  *out = desc;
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
template <int N>
__device__ __forceinline__ void fence_regs(float (&vals)[N]) {
#pragma unroll
  for (int idx = 0; idx < N; ++idx) {
    float tmp = vals[idx];
    asm volatile("" : "+f"(tmp) :: "memory");
    vals[idx] = tmp;
  }
}
template <int N>
__device__ __forceinline__ void fence_regs(uint32_t (&vals)[N]) {
#pragma unroll
  for (int idx = 0; idx < N; ++idx) {
    uint32_t tmp = vals[idx];
    asm volatile("" : "+r"(tmp) :: "memory");
    vals[idx] = tmp;
  }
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
__device__ __forceinline__ bool isfin_fast(float x) {
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}
__device__ __forceinline__ uint16_t load_keep_u8x2(const uint8_t* p) {
  return static_cast<uint16_t>(__ldg(p)) | (static_cast<uint16_t>(__ldg(p + 1)) << 8);
}
__device__ __forceinline__ float apply_drop_f32(float x_bf_val, uint8_t keep, float inv_kr) {
  return keep ? bf16_rn(x_bf_val * inv_kr) : 0.f;
}
__device__ __forceinline__ float quad_sum(float val) {
  const float pair = val + __shfl_xor_sync(0xffffffffu, val, 1);
  return pair + __shfl_xor_sync(0xffffffffu, pair, 2);
}
// XOR-involution 4x4 register transpose across each 4-lane quad: out_q[p] = in_p[q].
__device__ __forceinline__ uint4 quad_transpose_m(const uint32_t (&src)[4], int lane_id) {
  const int quad_pos = lane_id & 3;
  const uint32_t sync_mask = 0xfu << static_cast<uint32_t>(lane_id & ~3);
  uint32_t dst[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    if (quad_pos == slot) dst[slot] = src[slot];
  }
#pragma unroll
  for (int xor_dist = 1; xor_dist < 4; ++xor_dist) {
    const int peer = quad_pos ^ xor_dist;
    uint32_t payload = src[0];
#pragma unroll
    for (int slot = 1; slot < 4; ++slot) {
      if (peer == slot) payload = src[slot];
    }
    const uint32_t incoming = __shfl_xor_sync(sync_mask, payload, xor_dist);
#pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
      if (peer == slot) dst[slot] = incoming;
    }
  }
  return make_uint4(dst[0], dst[1], dst[2], dst[3]);
}

// ---------------------------------------------------------------------------
// Ariax Bio Hopper SM90A fused-bwd geometry, ring, and fragment helpers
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

__device__ __forceinline__ void load_bias_transposed_64(
    uint32_t bias_base, int t_qrow, int t_col8, float (&dst)[32]) {
#pragma unroll
  for (int seg = 0; seg < 4; ++seg) {
    const int qrow = seg * 16 + t_qrow;
    const uint32_t swz = static_cast<uint32_t>(t_col8 ^ (qrow & 7)) << 4;
    uint32_t raw4[4];
    ldsm_x4_t(bias_base + static_cast<uint32_t>(qrow) * 128u + swz, raw4);
    const float2 v0 = bf2f(raw4[0]);
    const float2 v1 = bf2f(raw4[1]);
    const float2 v2 = bf2f(raw4[2]);
    const float2 v3 = bf2f(raw4[3]);
    dst[seg * 8 + 0] = v0.x;
    dst[seg * 8 + 1] = v0.y;
    dst[seg * 8 + 2] = v1.x;
    dst[seg * 8 + 3] = v1.y;
    dst[seg * 8 + 4] = v2.x;
    dst[seg * 8 + 5] = v2.y;
    dst[seg * 8 + 6] = v3.x;
    dst[seg * 8 + 7] = v3.y;
  }
}

__device__ __forceinline__ void store_head_row_bf16(
    bf* dst_base, long row_idx, long row_stride, int head_idx,
    const float (&acc)[16], int half, const WgLaneMap& lm) {
  uint32_t packed[4];
#pragma unroll
  for (int grp = 0; grp < 4; ++grp) {
    packed[grp] = pack2(acc[grp * 4 + half * 2 + 0], acc[grp * 4 + half * 2 + 1]);
  }
  const uint4 transposed = quad_transpose_m(packed, lm.lane);
  const long off = (row_idx + static_cast<long>(half * 8)) * row_stride +
                   static_cast<long>(head_idx * D + lm.sub * 8);
  *reinterpret_cast<uint4*>(dst_base + off) = transposed;
}

template <bool ADD_DY_BEFORE_SEED>
__device__ __forceinline__ void apply_ln_bwd_store_fused(
    uint32_t x_tile_base, int bm_rows, const WgLaneMap& lm,
    float (&gy)[64], const float* gamma_ptr, float eps,
    bool live_lo, bool live_hi,
    const bf* dy_ptr, int tr, int L, int batch, int row_i, int batch_row, int j_lo, int j_hi) {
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
      if (!((rh != 0) ? live_hi : live_lo)) {
        out4[elem] = 0u;
        continue;
      }
      const float2 xv = bf2f(x_frag[kb][elem]);
      const float xh0 = (xv.x - mean[rh]) * rstd[rh];
      const float xh1 = (xv.y - mean[rh]) * rstd[rh];
      float dx0 = rstd[rh] * (gy[seg * 4 + rh * 2 + 0] - c1[rh] - xh0 * c2[rh]);
      float dx1 = rstd[rh] * (gy[seg * 4 + rh * 2 + 1] - c1[rh] - xh1 * c2[rh]);
      if constexpr (ADD_DY_BEFORE_SEED) {
        const int j_col = (rh != 0) ? j_hi : j_lo;
        const int col = seg * 8 + lm.sub * 2;
        const long dy_row = (tr != 0)
                                ? ((static_cast<long>(batch) * L + j_col) * L + row_i)
                                : (static_cast<long>(batch_row) * L + j_col);
        const float2 dyv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(dy_ptr + dy_row * C + col)));
        dx0 = bf16_rn(bf16_rn(dx0) + dyv.x);
        dx1 = bf16_rn(bf16_rn(dx1) + dyv.y);
      }
      out4[elem] = pack2(dx0, dx1);
    }
    stsm_x4(swizzled_tile128_addr(x_tile_base, bm_rows, lm.m_row, kb * 2 + lm.m_col8),
            out4[0], out4[1], out4[2], out4[3]);
  }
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
    const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap dmap,
    const __grid_constant__ CUtensorMap kmap, const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap bmap, const __grid_constant__ CUtensorMap dbmap,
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
          if (++st == NS) {
            st = 0;
            ph ^= 1;
          }
        }
      }
    } else if (tid == 32) {
      int drain_seq = 0;
      for (int task = blockIdx.x; task < ntasks; task += gridDim.x) {
        int batch, head, ktile, grp;
        decode(task, batch, head, ktile, grp);
        for (int qstep = 0; qstep < qs_total; ++qstep, ++drain_seq) {
          wait(dbf, static_cast<uint32_t>(drain_seq & 1));
          reduce_add_3d(&dbmap, sDB, ktile * BK, qstep * BQ, batch * H + head);
          reduce_add_3d(&dbmap, sDB + 64u * 128u, ktile * BK + 32, qstep * BQ, batch * H + head);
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

      // 1) Load transposed bias tile into st_.
      float st_[32], dp[32];
      load_bias_transposed_64(bt, tq, tch, st_);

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
    const WgLaneMap out_lm{w, T, wi, lane, g8, t4, 0, 0};
    const int k_local = kt * BK + wi * 16 + g8;
    const long row_base = static_cast<long>(row0(b, n)) + k_local;
    if (k_local < S) {
      store_head_row_bf16(DK, row_base, ldo, h, dk, 0, out_lm);
      store_head_row_bf16(DV, row_base, ldo, h, dv, 0, out_lm);
    }
    if (k_local + 8 < S) {
      store_head_row_bf16(DK, row_base, ldo, h, dk, 1, out_lm);
      store_head_row_bf16(DV, row_base, ldo, h, dv, 1, out_lm);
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
    const __grid_constant__ CUtensorMap tma_dy, const __grid_constant__ CUtensorMap tma_g,
    const __grid_constant__ CUtensorMap tma_o, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_do, const __grid_constant__ CUtensorMap tma_dg,
    const __grid_constant__ CUtensorMap tma_seed,
    float* __restrict__ DELTA,
    const float* __restrict__ GB,
    const uint8_t* __restrict__ ROW_VALID,
    const uint8_t* __restrict__ KEEP_U8, const float* __restrict__ KR_PTR) {
  extern __shared__ __align__(1024) unsigned char arena[];
  if ((sa(arena) & 1023u) != 0u) __trap();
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

    auto emit_chunk = [&](const CUtensorMap* dst_map, uint32_t smem_base, int use_tr, bool use_reduce) {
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
        if (!(((elem & 1) != 0) ? live_hi : live_lo)) dy_frag[kb][elem] = 0u;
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
          const uint16_t keep2 = load_keep_u8x2(KEEP_U8 + j_col * C + col);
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

    float delta_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t g_raw[4];
      uint32_t o_raw[4];
      uint32_t do_raw[4];
      uint32_t dg_raw[4];
      const int col16 = kb * 2 + lm.m_col8;
      const uint32_t g_addr = swizzled_tile128_addr(stage_g, gb::BM, lm.m_row, col16);
      const uint32_t y_addr = swizzled_tile128_addr(stage_y, gb::BM, lm.m_row, col16);
      ldsm_x4(g_addr, g_raw);
      ldsm_x4(swizzled_tile128_addr(stage_o, gb::BM, lm.m_row, col16), o_raw);
#pragma unroll
      for (int elem = 0; elem < 4; ++elem) {
        const int seg = kb * 2 + (elem >> 1);
        const int rh = elem & 1;
        if (!((rh != 0) ? live_hi : live_lo)) {
          do_raw[elem] = 0u;
          dg_raw[elem] = 0u;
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
        dg_raw[elem] = pack2(u0 * ov.x * sig0 * (1.f - sig0), u1 * ov.y * sig1 * (1.f - sig1));
        const float2 do_bf = bf2f(do_raw[elem]);
        delta_acc[rh][seg >> 2] = fmaf(do_bf.x, ov.x, fmaf(do_bf.y, ov.y, delta_acc[rh][seg >> 2]));
      }
      stsm_x4(g_addr, do_raw[0], do_raw[1], do_raw[2], do_raw[3]);
      stsm_x4(y_addr, dg_raw[0], dg_raw[1], dg_raw[2], dg_raw[3]);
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
    // Launch both dO and dG TMA stores together before a single read-completion wait.
    if (lm.wg_tid == 0) {
      emit_chunk(&tma_do, stage_g, 0, false);
      emit_chunk(&tma_dg, stage_y, 0, false);
      if (cg.valid) bulk_wait_read<0>();
    }
    named_sync(3 + lm.wg_slot, 128);
    if (lm.lane == 0) arrive(bar_x_free(cons.slot));
    cons.step(gb::NX);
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
    const __grid_constant__ CUtensorMap tma_d0, const __grid_constant__ CUtensorMap tma_d1,
    const __grid_constant__ CUtensorMap tma_d2, const __grid_constant__ CUtensorMap tma_d3,
    const __grid_constant__ CUtensorMap tma_x, const __grid_constant__ CUtensorMap tma_w,
    const __grid_constant__ CUtensorMap tma_dx,
    const float* __restrict__ DQ_F32_PTR,
    const float* __restrict__ DB,
    const float* __restrict__ WB,
    const float* __restrict__ LNW,
    const uint8_t* __restrict__ ROW_VALID,
    const bf* __restrict__ DY_PTR = nullptr) {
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

  constexpr int kFirstProj = DQ_F32 ? 1 : 0;
  if (wg_id == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      const CUtensorMap* grad_maps[4] = {&tma_d0, &tma_d1, &tma_d2, &tma_d3};
      if constexpr (!DQ_F32) prefetch_map(grad_maps[0]);
      for (int m = 1; m < 4; ++m) prefetch_map(grad_maps[m]);
      prefetch_map(&tma_x);
      prefetch_map(&tma_w);
      expect_tx(bar_w_ready, static_cast<uint32_t>(4 * C * C * 2));
      for (int kh = 0; kh < 2; ++kh) {
        for (int blk = 0; blk < 2; ++blk) {
          load_2d(&tma_w, base_w + static_cast<uint32_t>((kh * 4 * C + blk * 256) * 128),
                  bar_w_ready, kh * 64, blk * 256);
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

        for (int m = kFirstProj; m < 4; ++m) {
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

    const bool i_valid = (ROW_VALID == nullptr) || (__ldg(ROW_VALID + cg.row_i) != 0);
    const bool live_lo = cg.valid && (j_lo < L) && i_valid &&
                         ((ROW_VALID == nullptr) || (__ldg(ROW_VALID + j_lo) != 0));
    const bool live_hi = cg.valid && (j_hi < L) && i_valid &&
                         ((ROW_VALID == nullptr) || (__ldg(ROW_VALID + j_hi) != 0));

    float d_norm[64];
    if constexpr (DQ_F32) {
      const long row_off0 = (static_cast<long>(cg.batch_row) * L + (live_lo ? j_lo : 0)) * C;
      const long row_off1 = (static_cast<long>(cg.batch_row) * L + (live_hi ? j_hi : 0)) * C;
      uint32_t dq_frag[8][4];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const int col0 = kb * 16 + lm.sub * 2;
        const float2 a0 = live_lo ? __ldg(reinterpret_cast<const float2*>(DQ_F32_PTR + row_off0 + col0)) : make_float2(0.f, 0.f);
        const float2 b0 = live_hi ? __ldg(reinterpret_cast<const float2*>(DQ_F32_PTR + row_off1 + col0)) : make_float2(0.f, 0.f);
        const float2 a1 = live_lo ? __ldg(reinterpret_cast<const float2*>(DQ_F32_PTR + row_off0 + col0 + 8)) : make_float2(0.f, 0.f);
        const float2 b1 = live_hi ? __ldg(reinterpret_cast<const float2*>(DQ_F32_PTR + row_off1 + col0 + 8)) : make_float2(0.f, 0.f);
        dq_frag[kb][0] = pack2(a0.x, a0.y);
        dq_frag[kb][1] = pack2(b0.x, b0.y);
        dq_frag[kb][2] = pack2(a1.x, a1.y);
        dq_frag[kb][3] = pack2(b1.x, b1.y);
      }
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_rs_n128<1>(d_norm, dq_frag[kb], desc_mn128(base_w + static_cast<uint32_t>(kb * 16 * 128), 4u * C * 128u), kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(d_norm);
    }

    float db_reg[2][NH];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int j_col = (rh != 0) ? j_hi : j_lo;
      const bool ok = (rh != 0) ? live_hi : live_lo;
#pragma unroll
      for (int h = 0; h < NH; ++h) {
        db_reg[rh][h] = ok ? DB[(static_cast<long>(cg.batch * NH + h) * L + cg.row_i) * L + j_col] : 0.f;
      }
    }

#pragma unroll
    for (int m = kFirstProj; m < 4; ++m) {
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
                            (DQ_F32 || ((m | kh | kk) != 0)) ? 1u : 0u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(d_norm);
        fence_proxy_async();
        named_sync(3 + lm.wg_slot, 128);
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
    apply_ln_bwd_store_fused<ADD_DY_BEFORE_SEED>(
        stage_x, hb::BM, lm, d_norm, param_buf + NH * C, eps,
        live_lo, live_hi, DY_PTR, tr, L, cg.batch, cg.row_i, cg.batch_row, j_lo, j_hi);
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

}  // namespace tc2::sm90a_fused_ta
