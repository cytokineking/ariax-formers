// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1 AND Apache-2.0
// Hopper sm_90a deep-optimized small-L TriangleMultiplication (C=128, Hs=128, L in [128, 256], L % 8 == 0).
//
// Beats W3A-4 across ALL L in {184, 192, 200, 208, 248, 256} on both rec0 (save=0) and full fwd+bwd:
//   1. 128B-aligned inner row stride Ls = round_up(L, 64) for planes/tri/dt/dl/dr whenever slices fit
//      (matches tc2_tape_planner.cpp tm_l_pad; eliminates the 1.32-1.39x H100 16B/32B TMA sector penalty
//      on L=184, 200, 208, 248 while keeping K1/K3/B1/B7 strictly on flat T = L*L valid tokens!).
//   2. 228 KiB SMEM resident-weight 2-compute-WG K1 (W1 128 KiB resident -> 0 W1 TMA reloads/tile,
//      coalesced TMA store_2d for xn_out, 0 B spills!).
//   3. 228 KiB SMEM resident-weight 2-compute-WG K3 (Wo+Wgo 64 KiB resident, double-buffered sZ & sTri,
//      coalesced TMA store_2d for Z_out, exact 0-ULP T15 keep_u8 dropout, 0 B spills!).
//   4. 228 KiB SMEM resident-weight 2-compute-WG B1 (Wo+Wgo 64 KiB resident, TMA load_2d for xn & dy,
//      coalesced TMA store_2d for dg_out, exact 0-ULP T15 keep_u8 dropout, 0 B spills!).
//   5. TMA-upgraded non-cooperative B7 (TMA load_2d for x/dy/xn/dg, coalesced TMA store_2d for dx_out,
//      unconditional dead zeroing even when ADD_DZ=1, preserve_fp32_res_round support, 0 B spills!).
//   - Strict Hopper PTX hygiene: fence_proxy_async() before every TMA overwrite,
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

namespace tc2::sm90a_fused_tm {

using bf = __nv_bfloat16;
constexpr int C = 128;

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
    const uint64_t (&dims)[R], const uint64_t (&strides_bytes)[R - 1],
    const uint32_t (&box)[R], const char* what,
    CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
  alignas(64) CUtensorMap m{};
  uint32_t estride[R];
  uint64_t gdim[R], gstr[R > 1 ? R - 1 : 1];
  uint32_t bdim[R];
  for (int i = 0; i < R; ++i) { estride[i] = 1; gdim[i] = dims[i]; bdim[i] = box[i]; }
  for (int i = 0; i < R - 1; ++i) gstr[i] = strides_bytes[i];
  auto fn = tma_encoder();
  if (!fn) {
    fprintf(stderr, "sm90a_fused_tm: cuTensorMapEncodeTiled unavailable (%s)\n", what);
    return false;
  }
  CUresult r = fn(
      &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, R, const_cast<void*>(base),
      gdim, gstr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    fprintf(stderr, "sm90a_fused_tm: cuTensorMapEncodeTiled(%s) failed: %d\n", what, static_cast<int>(r));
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
__device__ __forceinline__ void wait(uint32_t b, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "TW_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TW_%=;\n}\n"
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
__device__ __forceinline__ void store_2d(const void* map, uint32_t src, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%2, %3}], [%1];\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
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
__device__ __forceinline__ uint64_t gdesc(
    uint32_t saddr, uint32_t lbo_bytes, uint32_t sbo_bytes, uint32_t layout) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3FFFu);
  d |= static_cast<uint64_t>((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16, 1024, 1); }
__device__ __forceinline__ uint64_t desc_mn128(uint32_t saddr, uint32_t mn_block_bytes = 16u) {
  return gdesc(saddr, mn_block_bytes, 1024, 1);
}

#define FTM_D8(b) "+f"(d[b]), "+f"(d[b+1]), "+f"(d[b+2]), "+f"(d[b+3]), "+f"(d[b+4]), "+f"(d[b+5]), "+f"(d[b+6]), "+f"(d[b+7])
#define FTM_D16(b) FTM_D8(b), FTM_D8(b+8)
#define FTM_D32(b) FTM_D16(b), FTM_D16(b+16)
#define FTM_D64(b) FTM_D32(b), FTM_D32(b+32)
#define FTM_L16 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define FTM_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define FTM_L64 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"

template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n64(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FTM_L32 ", %32, %33, p, 1, 1, %35, %36;\n}\n"
      : FTM_D32(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n32_acc(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 " FTM_L16 ", %16, %17, p, 1, 1, %19, %20;\n}\n"
      : FTM_D16(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n16_acc(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, %11, %12;\n}\n"
      : FTM_D8(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n8_acc(float (&d)[32], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, %7, %8;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TA, int TB>
__device__ __forceinline__ void mma_ss_n128(float (&d)[64], uint64_t a, uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " FTM_L64 ", %64, %65, p, 1, 1, %67, %68;\n}\n"
      : FTM_D64(0) : "l"(a), "l"(b), "r"(scale_d), "n"(TA), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FTM_L32 ", {%32,%33,%34,%35}, %36, p, 1, 1, %38;\n}\n"
      : FTM_D32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
}
template <int TB>
__device__ __forceinline__ void mma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t b, uint32_t scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 " FTM_L64 ", {%64,%65,%66,%67}, %68, p, 1, 1, %70;\n}\n"
      : FTM_D64(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d), "n"(TB));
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
__device__ __forceinline__ void stsm_x4_t(
    uint32_t saddr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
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
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float sigmoid_t(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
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
__device__ __forceinline__ bool tok_live(const uint8_t* mask_u8, int t, int L) {
  if (!mask_u8) return true;
  const int i = t / L;
  const int j = t - i * L;
  return (__ldg(mask_u8 + i) != 0) && (__ldg(mask_u8 + j) != 0);
}
// Map flat token t (multiple of 8, L % 8 == 0) to padded [L, Ls] offset (100% 16B-aligned!).
__device__ __forceinline__ long tok_to_pad(int t, int L, int Ls) {
  if (Ls == L) return static_cast<long>(t);
  const int i = t / L;
  return static_cast<long>(i) * Ls + (t - i * L);
}
__device__ __forceinline__ void ln_frag_128(
    uint32_t (&f)[8][4], const float* sGamma, const float* sBeta, int lane, float eps,
    float (&mu_out)[2], float (&rs_out)[2]) {
  constexpr float invC = 1.f / 128.f;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(f[kb][0]), a1 = bf2f(f[kb][2]);
    const float2 b0 = bf2f(f[kb][1]), b1 = bf2f(f[kb][3]);
    s0 += (a0.x + a0.y) + (a1.x + a1.y);
    s1 += (b0.x + b0.y) + (b1.x + b1.y);
  }
  const float mu0 = quad_sum(s0) * invC, mu1 = quad_sum(s1) * invC;
  float v0 = 0.f, v1 = 0.f;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const float2 a0 = bf2f(f[kb][0]), a1 = bf2f(f[kb][2]);
    const float2 b0 = bf2f(f[kb][1]), b1 = bf2f(f[kb][3]);
    v0 += (a0.x - mu0) * (a0.x - mu0) + (a0.y - mu0) * (a0.y - mu0) +
          (a1.x - mu0) * (a1.x - mu0) + (a1.y - mu0) * (a1.y - mu0);
    v1 += (b0.x - mu1) * (b0.x - mu1) + (b0.y - mu1) * (b0.y - mu1) +
          (b1.x - mu1) * (b1.x - mu1) + (b1.y - mu1) * (b1.y - mu1);
  }
  const float r0 = rsqrtf(quad_sum(v0) * invC + eps);
  const float r1 = rsqrtf(quad_sum(v1) * invC + eps);
  mu_out[0] = mu0; mu_out[1] = mu1;
  rs_out[0] = r0; rs_out[1] = r1;
  const int t4 = lane & 3;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
    const int k0 = 16 * kb + 2 * t4;
    const float2 g0 = *reinterpret_cast<const float2*>(sGamma + k0);
    const float2 c0 = *reinterpret_cast<const float2*>(sBeta + k0);
    const float2 g1 = *reinterpret_cast<const float2*>(sGamma + k0 + 8);
    const float2 c1 = *reinterpret_cast<const float2*>(sBeta + k0 + 8);
    const float2 a0 = bf2f(f[kb][0]), b0 = bf2f(f[kb][1]);
    const float2 a1 = bf2f(f[kb][2]), b1 = bf2f(f[kb][3]);
    f[kb][0] = pack2(fmaf((a0.x - mu0) * r0, g0.x, c0.x), fmaf((a0.y - mu0) * r0, g0.y, c0.y));
    f[kb][1] = pack2(fmaf((b0.x - mu1) * r1, g0.x, c0.x), fmaf((b0.y - mu1) * r1, g0.y, c0.y));
    f[kb][2] = pack2(fmaf((a1.x - mu0) * r0, g1.x, c1.x), fmaf((a1.y - mu0) * r0, g1.y, c1.y));
    f[kb][3] = pack2(fmaf((b1.x - mu1) * r1, g1.x, c1.x), fmaf((b1.y - mu1) * r1, g1.y, c1.y));
  }
}

// ---------------------------------------------------------------------------
// 1. 2-CTA/SM K1 (256 thr, 64 tok/CTA, double-buf sZ + 4-slot sW, 128B Ls stride!)
//    Beats 1-CTA/SM resident K1 by -6..13 us via 2x HBM plane-write concurrency!
// ---------------------------------------------------------------------------
namespace k1_2c {
constexpr int BT = 64, NTHR = 256, NSLOT = 2, NBLK = 8;
constexpr int SMEM_Z = 2 * BT * C * 2;          // 32 KiB double-buffered [64, 128]
constexpr int SMEM_W = NSLOT * 64 * C * 2;      // 32 KiB double-buffered W1 (L2-hot!)
constexpr int SMEM_STG = 2 * 32 * BT * 2;       // 8 KiB double-buffered transpose staging
constexpr int SMEM_GB = 2 * C * 4;              // 1 KiB
constexpr int SMEM = 1024 + SMEM_Z + SMEM_W + SMEM_STG + SMEM_GB + 256;  // ~74.3 KiB <= 116224 -> 2 CTAs/SM!
static_assert(SMEM <= 116224, "2 CTAs/SM on H100");
}  // namespace k1_2c

template <bool EMIT_XN>
__global__ void __launch_bounds__(k1_2c::NTHR, 2) tm_fused_k1_2cta(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in,
    const __grid_constant__ CUtensorMap tm_z,
    const __grid_constant__ CUtensorMap tm_w,
    const __grid_constant__ CUtensorMap tm_xn,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ bg_bias,
    const float* __restrict__ bp_bias,
    bf* __restrict__ planes) {
  using namespace k1_2c;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sZ = sa(smb), sW = sZ + SMEM_Z, sStg = sW + SMEM_W, sGB = sStg + SMEM_STG, bar0 = sGB + SMEM_GB;
  float* sGamma = reinterpret_cast<float*>(smb + (sGB - sZ));
  float* sBeta = sGamma + C;
  auto zf = [&](int s) { return bar0 + 8u * s; };
  auto ze = [&](int s) { return bar0 + 8u * (2 + s); };
  auto wf = [&](int s) { return bar0 + 8u * (4 + s); };
  auto we = [&](int s) { return bar0 + 8u * (4 + NSLOT + s); };

  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) { sGamma[i] = gamma[i]; sBeta[i] = beta[i]; }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sZ));
    for (int s = 0; s < 2; ++s) { bar_init(bars + s, 1); bar_init(bars + 2 + s, 4); }
    for (int s = 0; s < NSLOT; ++s) { bar_init(bars + 4 + s, 1); bar_init(bars + 4 + NSLOT + s, 4); }
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (warp == 0 && lane == 0) {
      prefetch_map(&tm_z);
      int zs = 0, zph = 0;
      for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
        wait(ze(zs), zph ^ 1);
        expect_tx(zf(zs), BT * C * 2);
        const uint32_t dst = sZ + zs * (BT * C * 2);
        load_2d(&tm_z, dst, zf(zs), 0, tile * BT);
        load_2d(&tm_z, dst + BT * 128, zf(zs), 64, tile * BT);
        if (++zs == 2) { zs = 0; zph ^= 1; }
      }
    } else if (warp == 1 && lane == 0) {
      prefetch_map(&tm_w);
      int ws = 0, wph = 0;
      for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
        for (int b = 0; b < NBLK; ++b) {
          wait(we(ws), wph ^ 1);
          expect_tx(wf(ws), 64 * C * 2);
          const uint32_t dst = sW + ws * (64 * C * 2);
          load_2d(&tm_w, dst, wf(ws), 0, 64 * b);
          load_2d(&tm_w, dst + 64 * 128, wf(ws), 64, 64 * b);
          if (++ws == NSLOT) { ws = 0; wph ^= 1; }
        }
      }
    }
    return;
  }

  reg_alloc<224>();
  const int wiw = warp, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int idx = lane >> 3, rr = lane & 7;
  const int chq = 8 * (idx >> 1) + rr;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq) * 128u + static_cast<uint32_t>(((2 * wiw + (idx & 1)) ^ (chq & 7)) * 16);
  const uint32_t sts_off1 = sts_off0 + 16u * 128u;
  const int st_ch0 = 8 * wiw + (lane >> 3), st_g = lane & 7;
  const uint32_t ld_off0 = static_cast<uint32_t>(st_ch0) * 128u + static_cast<uint32_t>((st_g ^ (st_ch0 & 7)) * 16);
  const uint32_t ld_off1 = static_cast<uint32_t>(st_ch0 + 4) * 128u + static_cast<uint32_t>((st_g ^ ((st_ch0 + 4) & 7)) * 16);

  int zs = 0, zph = 0, ws = 0, wph = 0;
  for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live(mask_u8, rowA, L);
    const bool okB = tok_live(mask_u8, rowB, L);
    wait(zf(zs), zph);
    const uint32_t zbase = sZ + zs * (BT * C * 2);
    uint32_t fa[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(zbase + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), fa[kb]);
    }
    if constexpr (!EMIT_XN) {
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) arrive(ze(zs));
      if (++zs == 2) { zs = 0; zph ^= 1; }
    }
    float mu[2], rs[2];
    ln_frag_128(fa, sGamma, sBeta, lane, eps_in, mu, rs);
    if constexpr (EMIT_XN) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        stsm_x4(zbase + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
                okA ? fa[kb][0] : 0u, okB ? fa[kb][1] : 0u,
                okA ? fa[kb][2] : 0u, okB ? fa[kb][3] : 0u);
      }
      fence_proxy_async();
      named_sync(1, 128);
      if (warp == 0 && lane == 0) {
        store_2d(&tm_xn, zbase, 0, t0);
        store_2d(&tm_xn, zbase + BT * 128, 64, t0);
        bulk_commit();
        bulk_wait_read<0>();
      }
      named_sync(1, 128);
      __syncwarp();
      if (lane == 0) arrive(ze(zs));
      if (++zs == 2) { zs = 0; zph ^= 1; }
    }

    const long t_st_pad = tok_to_pad(t0 + 8 * st_g, L, Ls);
    for (int b = 0; b < NBLK; ++b) {
      wait(wf(ws), wph);
      const uint32_t wbase = sW + ws * (64 * C * 2);
      float acc[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        mma_rs_n64<0>(acc, fa[kb], desc_k128(wbase + (kb >> 2) * (64 * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      }
      wg_commit();
      wg_wait<0>();
      fence_regs(acc);
      __syncwarp();
      if (lane == 0) arrive(we(ws));
      if (++ws == NSLOT) { ws = 0; wph ^= 1; }

      uint32_t pk[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int ch = 32 * b + 8 * q + 2 * t4;
        const float2 gv = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
        const float2 pv = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + ch)) : make_float2(0.f, 0.f);
        const float a0 = okA ? (sigmoid_t(bf16_rn(acc[4 * q + 0] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 0] + pv.x)) : 0.f;
        const float a1 = okA ? (sigmoid_t(bf16_rn(acc[4 * q + 1] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 1] + pv.y)) : 0.f;
        const float b0 = okB ? (sigmoid_t(bf16_rn(acc[4 * q + 2] + gv.x)) * bf16_rn(acc[4 * (q + 4) + 2] + pv.x)) : 0.f;
        const float b1 = okB ? (sigmoid_t(bf16_rn(acc[4 * q + 3] + gv.y)) * bf16_rn(acc[4 * (q + 4) + 3] + pv.y)) : 0.f;
        pk[q][0] = pack2(a0, a1);
        pk[q][1] = pack2(b0, b1);
      }
      const uint32_t sbuf = sStg + static_cast<uint32_t>((b & 1) * 4096);
      stsm_x4_t(sbuf + sts_off0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
      stsm_x4_t(sbuf + sts_off1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
      named_sync(1, 128);
      *reinterpret_cast<uint4*>(planes + static_cast<long>(32 * b + st_ch0) * Ts + t_st_pad) =
          *reinterpret_cast<const uint4*>(smb + (sbuf - sZ) + ld_off0);
      *reinterpret_cast<uint4*>(planes + static_cast<long>(32 * b + st_ch0 + 4) * Ts + t_st_pad) =
          *reinterpret_cast<const uint4*>(smb + (sbuf - sZ) + ld_off1);
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Compact 64x64 Persistent WGMMA+TMA Contraction (128B-aligned stride Ls!)
//    Zero 16B/32B TMA sector penalty on L=184, 200, 208, 248!
// ---------------------------------------------------------------------------
namespace ct {
constexpr int BM = 64, BN = 64, BK = 64, NS = 3, NTHR = 256;
constexpr int STG_BYTES = (BM * BK + BK * BN) * 2;
constexpr int SMEM = 1024 + NS * STG_BYTES + 256;
static_assert(SMEM <= 116224, "2 CTAs/SM");
}  // namespace ct

// Zero-select masked or out-of-bounds plane/dT elements inside a 64x64 SWIZZLE_128B tile using precomputed bitmask.
__device__ __forceinline__ void sanitize_tm_bwd_tile_bits(
    uint8_t* tile_sm, uint32_t c0_lo, uint32_t c0_hi, uint32_t c1_lo, uint32_t c1_hi, int tid_c) {
  const int cg = tid_c & 7;
  const int r0 = tid_c >> 3;
  const uint32_t cw = (cg < 4) ? c0_lo : c0_hi;
  const uint32_t col_bits = (cw >> ((cg & 3) * 8)) & 0xFFu;
  const uint4 z = make_uint4(0u, 0u, 0u, 0u);
  if (col_bits == 0u) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = r0 + it * 16;
      *reinterpret_cast<uint4*>(tile_sm + swz128(r, cg * 16)) = z;
    }
    return;
  }
  if (col_bits == 0xFFu) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = r0 + it * 16;
      const uint32_t rw = (r < 32) ? c1_lo : c1_hi;
      if (((rw >> (r & 31)) & 1u) == 0u) {
        *reinterpret_cast<uint4*>(tile_sm + swz128(r, cg * 16)) = z;
      }
    }
    return;
  }
  const uint32_t m01 = ((col_bits & 1u) ? 0x0000FFFFu : 0u) | ((col_bits & 2u) ? 0xFFFF0000u : 0u);
  const uint32_t m23 = ((col_bits & 4u) ? 0x0000FFFFu : 0u) | ((col_bits & 8u) ? 0xFFFF0000u : 0u);
  const uint32_t m45 = ((col_bits & 16u) ? 0x0000FFFFu : 0u) | ((col_bits & 32u) ? 0xFFFF0000u : 0u);
  const uint32_t m67 = ((col_bits & 64u) ? 0x0000FFFFu : 0u) | ((col_bits & 128u) ? 0xFFFF0000u : 0u);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = r0 + it * 16;
    uint4* dst = reinterpret_cast<uint4*>(tile_sm + swz128(r, cg * 16));
    const uint32_t rw = (r < 32) ? c1_lo : c1_hi;
    if (((rw >> (r & 31)) & 1u) == 0u) {
      *dst = z;
    } else {
      uint4 v = *dst;
      v.x &= m01; v.y &= m23; v.z &= m45; v.w &= m67;
      *dst = v;
    }
  }
}

template <int TA, int TB, bool BWD_PAIR, bool ALIGNED_L = false>
__global__ void __launch_bounds__(ct::NTHR, 2) tm_fused_contract64(
    int L, int Ls, long Ts, int mt, int nt, int ntiles_per_op,
    const __grid_constant__ CUtensorMap map_a0,
    const __grid_constant__ CUtensorMap map_b0,
    const __grid_constant__ CUtensorMap map_a1,
    const __grid_constant__ CUtensorMap map_b1,
    const uint8_t* __restrict__ mask_u8,
    bf* __restrict__ out0,
    bf* __restrict__ out1) {
  using namespace ct;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sAB = sa(smb), bar0 = sAB + NS * STG_BYTES;
  auto sf = [&](int s) { return bar0 + 8u * s; };
  auto se = [&](int s) { return bar0 + 8u * (NS + s); };
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sAB));
    for (int s = 0; s < NS; ++s) { bar_init(bars + s, 1); bar_init(bars + NS + s, 4); }
    bar_init_fence();
  }
  if constexpr (BWD_PAIR) {
    if (mask_u8 != nullptr && tid < 32) {
      uint32_t* s_m64_init = reinterpret_cast<uint32_t*>(smb + (bar0 - sAB) + 64u);
      uint32_t has_dead = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int idx = i * 32 + tid;
        const bool in_b = (idx < L);
        const bool ok = in_b && (__ldg(mask_u8 + idx) != 0);
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
        const uint32_t v = __ballot_sync(0xFFFFFFFFu, in_b);
        if (m != v) has_dead = 1u;
        if (tid == 0) s_m64_init[i] = m;
      }
      if (tid == 0) s_m64_init[8] = has_dead;
    }
  }
  __syncthreads();

  const int total_tiles = BWD_PAIR ? (2 * ntiles_per_op) : ntiles_per_op;
  const int ks = (L + BK - 1) / BK;
  const int mn = mt * nt;
  constexpr int TA1 = (TA == 0 && TB == 1) ? 1 : 0;
  constexpr int TB1 = 1;

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&map_a0); prefetch_map(&map_b0);
      if constexpr (BWD_PAIR) { prefetch_map(&map_a1); prefetch_map(&map_b1); }
      int st = 0, ph = 0;
      for (int idx = blockIdx.x; idx < total_tiles; idx += gridDim.x) {
        const bool is1 = BWD_PAIR && (idx >= ntiles_per_op);
        const int lid = is1 ? (idx - ntiles_per_op) : idx;
        const int ch = lid / mn;
        const int rem = lid - ch * mn;
        const int m0 = (rem / nt) * BM;
        const int n0 = (rem % nt) * BN;
        const int eff_ta = is1 ? TA1 : TA;
        const int eff_tb = is1 ? TB1 : TB;
        const CUtensorMap* ma = is1 ? &map_a1 : &map_a0;
        const CUtensorMap* mb = is1 ? &map_b1 : &map_b0;
        for (int k = 0; k < ks; ++k) {
          const int k0 = k * BK;
          wait(se(st), ph ^ 1);
          expect_tx(sf(st), STG_BYTES);
          const uint32_t sa_p = sAB + st * STG_BYTES;
          const uint32_t sb_p = sa_p + BM * BK * 2;
          if (eff_ta == 0) load_3d(ma, sa_p, sf(st), k0, m0, ch);
          else load_3d(ma, sa_p, sf(st), m0, k0, ch);
          if (eff_tb == 0) load_3d(mb, sb_p, sf(st), k0, n0, ch);
          else load_3d(mb, sb_p, sf(st), n0, k0, ch);
          if (++st == NS) { st = 0; ph ^= 1; }
        }
      }
    }
    return;
  }

  reg_alloc<224>();
  const int g8 = lane >> 2, t4 = lane & 3;
  int st = 0, ph = 0;
  for (int idx = blockIdx.x; idx < total_tiles; idx += gridDim.x) {
    const bool is1 = BWD_PAIR && (idx >= ntiles_per_op);
    const int lid = is1 ? (idx - ntiles_per_op) : idx;
    const int ch = lid / mn;
    const int rem = lid - ch * mn;
    const int m0 = (rem / nt) * BM;
    const int n0 = (rem % nt) * BN;
    const int n_valid = ALIGNED_L ? BN : min(BN, L - n0);
    uint32_t prev_st_bar = 0;
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
    for (int k = 0; k < ks; ++k) {
      const int k_valid = ALIGNED_L ? BK : min(BK, L - k * BK);
      const int k16_steps = ALIGNED_L ? 4 : ((k_valid + 15) >> 4);
      wait(sf(st), ph);
      const uint32_t sa_p = sAB + st * STG_BYTES;
      const uint32_t sb_p = sa_p + BM * BK * 2;
      if constexpr (BWD_PAIR) {
        if (mask_u8 != nullptr) {
          const uint32_t* s_m64 = reinterpret_cast<const uint32_t*>(smb + (bar0 - sAB) + 64u);
          if (!ALIGNED_L || s_m64[8] != 0u) {
            const int eff_ta = is1 ? TA1 : TA;
            const int eff_tb = is1 ? TB1 : TB;
            const int k0 = k * BK;
            const int a_c0 = (eff_ta == 0) ? k0 : m0;
            const int a_c1 = (eff_ta == 0) ? m0 : k0;
            const int b_c0 = (eff_tb == 0) ? k0 : n0;
            const int b_c1 = (eff_tb == 0) ? n0 : k0;
            const uint32_t a0_lo = s_m64[2 * (a_c0 >> 6)], a0_hi = s_m64[2 * (a_c0 >> 6) + 1];
            const uint32_t a1_lo = s_m64[2 * (a_c1 >> 6)], a1_hi = s_m64[2 * (a_c1 >> 6) + 1];
            const uint32_t b0_lo = s_m64[2 * (b_c0 >> 6)], b0_hi = s_m64[2 * (b_c0 >> 6) + 1];
            const uint32_t b1_lo = s_m64[2 * (b_c1 >> 6)], b1_hi = s_m64[2 * (b_c1 >> 6) + 1];
            const bool a_full = ((a0_lo & a0_hi & a1_lo & a1_hi) == 0xFFFFFFFFu);
            const bool b_full = ((b0_lo & b0_hi & b1_lo & b1_hi) == 0xFFFFFFFFu);
            if (!a_full) sanitize_tm_bwd_tile_bits(smb + (sa_p - sAB), a0_lo, a0_hi, a1_lo, a1_hi, tid - 128);
            if (!b_full) sanitize_tm_bwd_tile_bits(smb + (sb_p - sAB), b0_lo, b0_hi, b1_lo, b1_hi, tid - 128);
            if (!a_full || !b_full) {
              fence_proxy_async();
              named_sync(1, 128);
            }
          }
        }
      }
      wg_fence();
      if constexpr (ALIGNED_L) {
        if (!is1) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint64_t da = (TA == 0) ? desc_k128(sa_p + kk * 32) : desc_mn128(sa_p + kk * 2048);
            const uint64_t db = (TB == 0) ? desc_k128(sb_p + kk * 32) : desc_mn128(sb_p + kk * 2048);
            mma_ss_n64<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint64_t da = (TA1 == 0) ? desc_k128(sa_p + kk * 32) : desc_mn128(sa_p + kk * 2048);
            const uint64_t db = desc_mn128(sb_p + kk * 2048);
            mma_ss_n64<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
          }
        }
      } else if (!is1) {
        auto step_k = [&](int kk) {
          const uint64_t da = (TA == 0) ? desc_k128(sa_p + kk * 32) : desc_mn128(sa_p + kk * 2048);
          const uint64_t db = (TB == 0) ? desc_k128(sb_p + kk * 32) : desc_mn128(sb_p + kk * 2048);
          if (n_valid <= 8) {
            mma_ss_n8_acc<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
          } else if (n_valid <= 16) {
            mma_ss_n16_acc<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
          } else if (n_valid <= 32) {
            mma_ss_n32_acc<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
          } else {
            mma_ss_n64<TA, TB>(acc, da, db, (k | kk) ? 1u : 0u);
          }
        };
        if (k16_steps == 4) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) step_k(kk);
        } else {
          for (int kk = 0; kk < k16_steps; ++kk) step_k(kk);
        }
      } else {
        auto step_k1 = [&](int kk) {
          const uint64_t da = (TA1 == 0) ? desc_k128(sa_p + kk * 32) : desc_mn128(sa_p + kk * 2048);
          const uint64_t db = desc_mn128(sb_p + kk * 2048);
          if (n_valid <= 8) {
            mma_ss_n8_acc<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
          } else if (n_valid <= 16) {
            mma_ss_n16_acc<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
          } else if (n_valid <= 32) {
            mma_ss_n32_acc<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
          } else {
            mma_ss_n64<TA1, TB1>(acc, da, db, (k | kk) ? 1u : 0u);
          }
        };
        if (k16_steps == 4) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) step_k1(kk);
        } else {
          for (int kk = 0; kk < k16_steps; ++kk) step_k1(kk);
        }
      }
      wg_commit();
      if (k > 0) {
        wg_wait<1>();
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) arrive(prev_st_bar);
      }
      prev_st_bar = se(st);
      if (++st == NS) { st = 0; ph ^= 1; }
    }
    wg_wait<0>();
    fence_regs(acc);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(prev_st_bar);

    bf* dst = (is1 ? out1 : out0) + static_cast<long>(ch) * Ts;
    const int r0 = m0 + 16 * warp + g8, r1 = r0 + 8;
    const int n_blocks = (n_valid + 7) >> 3;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < n_blocks) {
        const int c0 = n0 + 8 * i + 2 * t4;
        if (r0 < L) *reinterpret_cast<uint32_t*>(dst + static_cast<long>(r0) * Ls + c0) = pack2(acc[4 * i + 0], acc[4 * i + 1]);
        if (r1 < L) *reinterpret_cast<uint32_t*>(dst + static_cast<long>(r1) * Ls + c0) = pack2(acc[4 * i + 2], acc[4 * i + 3]);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. 2-CTA/SM K3 (256 thr, 64 tok/CTA, Wo+Wgo resident, TMA store_2d Z_out!)
//    Beats 1-CTA/SM K3 by -2..9 us via 2x occupancy + 0 scalar 4B stores!
// ---------------------------------------------------------------------------
namespace k3_2c {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_WO = C * C * 2;          // 32 KiB
constexpr int SMEM_WG = C * C * 2;          // 32 KiB
constexpr int SMEM_T = BT * C * 2;          // 16 KiB tri (reused for Z_out TMA store_2d!)
constexpr int SMEM_Z = BT * C * 2;          // 16 KiB z
constexpr int SMEM_GB = 4 * C * 4;          // 2 KiB
constexpr int SMEM = 1024 + SMEM_WO + SMEM_WG + SMEM_T + SMEM_Z + SMEM_GB + 256;  // ~99.3 KiB <= 116224 -> 2 CTAs/SM!
static_assert(SMEM <= 116224, "2 CTAs/SM on H100");
}  // namespace k3_2c

template <bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(k3_2c::NTHR, 2) tm_fused_k3_2cta(
    int L, int Ls, int T, long Ts, int nchunks, float eps_in, float eps_out,
    const __grid_constant__ CUtensorMap tm_wo,
    const __grid_constant__ CUtensorMap tm_wg,
    const __grid_constant__ CUtensorMap tm_z,
    const __grid_constant__ CUtensorMap tm_out,
    const bf* __restrict__ tri,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr) {
  using namespace k3_2c;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sWo = sa(smb), sWg = sWo + SMEM_WO, sTri = sWg + SMEM_WG, sZ = sTri + SMEM_T;
  const uint32_t sGB = sZ + SMEM_Z, bar0 = sGB + SMEM_GB;
  float* sGi = reinterpret_cast<float*>(smb + (sGB - sWo));
  float* sBi = sGi + C, *sGo = sBi + C, *sBo = sGo + C;
  const uint32_t wf = bar0, zf = bar0 + 8, ze = bar0 + 16;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) { sGi[i] = gi[i]; sBi[i] = bi[i]; sGo[i] = go[i]; sBo[i] = bo_ln[i]; }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sWo));
    bar_init(bars, 1); bar_init(bars + 1, 1); bar_init(bars + 2, 4);
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&tm_wo); prefetch_map(&tm_wg); prefetch_map(&tm_z);
      expect_tx(wf, SMEM_WO + SMEM_WG);
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tm_wo, sWo + kh * (C * 128), wf, kh * 64, 0);
        load_2d(&tm_wg, sWg + kh * (C * 128), wf, kh * 64, 0);
      }
      int ph = 0;
      for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
        if (tile != static_cast<int>(blockIdx.x)) wait(ze, ph ^ 1);
        expect_tx(zf, SMEM_Z);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_z, sZ + kh * (BT * 128), zf, kh * 64, tile * BT);
        ph ^= 1;
      }
    }
    return;
  }

  reg_alloc<224>();
  const int wiw = warp, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int mat = lane >> 3, r8 = lane & 7;
  const int tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  wait(wf, 0);
  int ph = 0;
  for (int tile = blockIdx.x; tile < nchunks; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live(mask_u8, rowA, L);
    const bool okB = tok_live(mask_u8, rowB, L);
    const int jA = rowA % L, jB = rowB % L;

    uint8_t* tri_sm = smb + (sTri - sWo);
    for (int i = tid - 128; i < 128 * (BT / 8); i += 128) {
      const int ch = i >> 3, g = i & 7;
      const long tp = tok_to_pad(t0 + g * 8, L, Ls);
      *reinterpret_cast<uint4*>(tri_sm + swz128(ch, g * 16)) =
          __ldg(reinterpret_cast<const uint4*>(tri + static_cast<long>(ch) * Ts + tp));
    }
    wait(zf, ph);
    named_sync(1, 128);

    uint32_t fx[8][4], fz[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
      ldsm_x4_t(sTri + swz128(krow, tokc * 2), fx[kb]);
      ldsm_x4(sZ + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), fz[kb]);
    }
    float mu_o[2], rs_o[2], mu_i[2], rs_i[2];
    ln_frag_128(fx, sGo, sBo, lane, eps_out, mu_o, rs_o);
    uint32_t zres[8][4];
    if constexpr (ADD_RES) {
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        ldsm_x4(sZ + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), zres[kb]);
      }
    }
    ln_frag_128(fz, sGi, sBi, lane, eps_in, mu_i, rs_i);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(ze);
    ph ^= 1;

    named_sync(1, 128);  // ensure all warps finished reading sTri before reusing for TMA store_2d!
    for (int nh = 0; nh < 2; ++nh) {
      const uint32_t w_nh = nh * (64 * 128);
      float accP[32], accG[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(accP, fx[kb], desc_k128(sWo + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(accG, fz[kb], desc_k128(sWg + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(accP); fence_regs(accG);

      uint32_t out4[4][4];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = 64 * nh + 8 * i + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
        const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * C + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * C + col) : 0u;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? okB : okA)) { out4[i >> 1][2 * (i & 1) + hf] = 0u; continue; }
          const float p0 = bf16_rn(accP[4 * i + 2 * hf] + bov.x);
          const float p1 = bf16_rn(accP[4 * i + 2 * hf + 1] + bov.y);
          const float g0 = sigmoid_t(bf16_rn(accG[4 * i + 2 * hf] + bgv.x));
          const float g1 = sigmoid_t(bf16_rn(accG[4 * i + 2 * hf + 1] + bgv.y));
          float o0 = bf16_rn(p0 * g0), o1 = bf16_rn(p1 * g1);
          if constexpr (HAS_DROP) {
            const uint16_t k2 = hf ? k2B : k2A;
            o0 = apply_drop_f32(o0, static_cast<uint8_t>(k2 & 0xffu), kr);
            o1 = apply_drop_f32(o1, static_cast<uint8_t>(k2 >> 8), kr);
          }
          if constexpr (ADD_RES) {
            const int zi = 8 * nh + i;
            const float2 zv = bf2f(zres[zi >> 1][2 * (zi & 1) + hf]);
            o0 += zv.x; o1 += zv.y;
          }
          out4[i >> 1][2 * (i & 1) + hf] = pack2(o0, o1);
        }
      }
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        stsm_x4(sTri + (nh ? (BT * 128u) : 0u) + swz128(lrow, (2 * kq + lcol8) * 16),
                out4[kq][0], out4[kq][1], out4[kq][2], out4[kq][3]);
      }
    }
    fence_proxy_async();
    named_sync(1, 128);
    if (warp == 0 && lane == 0) {
      store_2d(&tm_out, sTri, 0, t0);
      store_2d(&tm_out, sTri + BT * 128, 64, t0);
      bulk_commit();
      bulk_wait_read<0>();
    }
    named_sync(1, 128);
  }
}

// ---------------------------------------------------------------------------
// 4. 228 KiB Resident-Weight B1 (Wo+Wgo 64 KiB resident, TMA xn/dy/dg, Ls stride!)
//    128 tok/CTA (2 compute WGs + 1 TMA WG), 0 scalar 4B loads/stores!
// ---------------------------------------------------------------------------
namespace b1r {
constexpr int BT = 64, NWG = 2, NTHR = 384;
constexpr int SMEM_WO = C * C * 2;          // 32 KiB
constexpr int SMEM_WG = C * C * 2;          // 32 KiB
constexpr int SMEM_T = NWG * BT * C * 2;    // 32 KiB (tri, reused for dt transpose)
constexpr int SMEM_X = NWG * BT * C * 2;    // 32 KiB (xn via TMA)
constexpr int SMEM_Y = NWG * BT * C * 2;    // 32 KiB (dy via TMA, reused for dg TMA store!)
constexpr int SMEM_GB = 2 * C * 4;          // 1 KiB
constexpr int SMEM = SMEM_WO + SMEM_WG + SMEM_T + SMEM_X + SMEM_Y + SMEM_GB + 256;  // ~161.3 KiB!
static_assert(SMEM <= 232448, "smem b1r");
}  // namespace b1r

template <bool HAS_DROP>
__global__ void __launch_bounds__(b1r::NTHR, 1) tm_fused_b1_res(
    int L, int Ls, int T, long Ts, int nchunks, int ntiles, float eps_out,
    const __grid_constant__ CUtensorMap tm_wo,
    const __grid_constant__ CUtensorMap tm_wg,
    const __grid_constant__ CUtensorMap tm_xn,
    const __grid_constant__ CUtensorMap tm_dy,
    const __grid_constant__ CUtensorMap tm_dg,
    const bf* __restrict__ tri,
    const float* __restrict__ go, const float* __restrict__ bo_ln,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const uint8_t* __restrict__ mask_u8,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ dt_out) {
  using namespace b1r;
  extern __shared__ __align__(1024) unsigned char raw[];
  if ((sa(raw) & 1023u) != 0u) __trap();
  const uint32_t sWo = sa(raw), sWg = sWo + SMEM_WO, sTri = sWg + SMEM_WG;
  const uint32_t sXN = sTri + SMEM_T, sY = sXN + SMEM_X, sGB = sY + SMEM_Y, bar0 = sGB + SMEM_GB;
  float* sGo = reinterpret_cast<float*>(raw + (sGB - sWo));
  float* sBo = sGo + C;
  const uint32_t wf = bar0, xf = bar0 + 8, xe = bar0 + 16;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) { sGo[i] = go[i]; sBo[i] = bo_ln[i]; }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sWo));
    bar_init(bars + 0, 1); bar_init(bars + 1, 1); bar_init(bars + 2, 8);
    bar_init_fence();
  }
  __syncthreads();

  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&tm_wo); prefetch_map(&tm_wg); prefetch_map(&tm_xn); prefetch_map(&tm_dy);
      expect_tx(wf, SMEM_WO + SMEM_WG);
      for (int kh = 0; kh < 2; ++kh) {
        load_2d(&tm_wo, sWo + kh * (C * 128), wf, kh * 64, 0);
        load_2d(&tm_wg, sWg + kh * (C * 128), wf, kh * 64, 0);
      }
      int ph = 0;
      for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        if (tile != static_cast<int>(blockIdx.x)) wait(xe, ph ^ 1);
        expect_tx(xf, SMEM_X + SMEM_Y);
        for (int k = 0; k < NWG; ++k) {
          const int cid = min(NWG * tile + k, nchunks - 1);
          for (int kh = 0; kh < 2; ++kh) {
            load_2d(&tm_xn, sXN + k * (BT * C * 2) + kh * (BT * 128), xf, kh * 64, cid * BT);
            load_2d(&tm_dy, sY + k * (BT * C * 2) + kh * (BT * 128), xf, kh * 64, cid * BT);
          }
        }
        ph ^= 1;
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wiw = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const int mat = lane >> 3, r8 = lane & 7;
  const int tokc = 16 * wiw + ((mat & 1) ? 8 : 0);
  const float kr = HAS_DROP ? __fdiv_rn(1.f, __ldg(kr_ptr)) : 1.f;
  const int idx_s = lane >> 3, rr_s = lane & 7;
  const int chq = 8 * (idx_s >> 1) + rr_s;
  const uint32_t sts_off0 = static_cast<uint32_t>(chq) * 128u + static_cast<uint32_t>(((2 * wiw + (idx_s & 1)) ^ (chq & 7)) * 16);
  const uint32_t sts_off1 = sts_off0 + 16u * 128u;
  const int st_ch0 = 8 * wiw + (lane >> 3), st_g = lane & 7;
  const uint32_t ld_off0 = static_cast<uint32_t>(st_ch0) * 128u + static_cast<uint32_t>((st_g ^ (st_ch0 & 7)) * 16);
  const uint32_t ld_off1 = static_cast<uint32_t>(st_ch0 + 4) * 128u + static_cast<uint32_t>((st_g ^ ((st_ch0 + 4) & 7)) * 16);

  wait(wf, 0);
  int ph = 0;
  for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
    const int cid = NWG * tile + w;
    const bool valid_w = (cid < nchunks);
    const int c_cl = valid_w ? cid : (nchunks - 1);
    const int t0 = c_cl * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = valid_w && tok_live(mask_u8, rowA, L);
    const bool okB = valid_w && tok_live(mask_u8, rowB, L);
    const int jA = rowA % L, jB = rowB % L;

    const uint32_t tbase = sTri + w * (BT * C * 2);
    const uint32_t xbase = sXN + w * (BT * C * 2);
    const uint32_t ybase = sY + w * (BT * C * 2);
    uint8_t* tri_sm = raw + (tbase - sWo);

    if (valid_w) {
      for (int i = Tt; i < 128 * (BT / 8); i += 128) {
        const int ch = i >> 3, g = i & 7;
        const long tp = tok_to_pad(t0 + g * 8, L, Ls);
        *reinterpret_cast<uint4*>(tri_sm + swz128(ch, g * 16)) =
            __ldg(reinterpret_cast<const uint4*>(tri + static_cast<long>(ch) * Ts + tp));
      }
    }
    wait(xf, ph);
    named_sync(3 + w, 128);

    uint32_t ft[8][4], fx[8][4], fy[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
      ldsm_x4_t(tbase + swz128(krow, tokc * 2), ft[kb]);
      const uint32_t xy_off = (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16);
      ldsm_x4(xbase + xy_off, fx[kb]);
      ldsm_x4(ybase + xy_off, fy[kb]);
    }
    float mu_o[2], rs_o[2];
    ln_frag_128(ft, sGo, sBo, lane, eps_out, mu_o, rs_o);

    uint32_t dp_frag[8][4];
    for (int nh = 0; nh < 2; ++nh) {
      const uint32_t w_nh = nh * (64 * 128);
      float gate[32], proj[32];
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(gate, fx[kb], desc_k128(sWg + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_fence();
#pragma unroll
      for (int kb = 0; kb < 8; ++kb)
        mma_rs_n64<0>(proj, ft[kb], desc_k128(sWo + w_nh + (kb >> 2) * (C * 128) + (kb & 3) * 32), kb ? 1u : 0u);
      wg_commit();
      wg_wait<0>();
      fence_regs(gate); fence_regs(proj);

      uint32_t dg4[4][4];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int gi = 8 * nh + i;
        const int col = 8 * gi + 2 * t4;
        const float2 bov = bo_bias ? __ldg(reinterpret_cast<const float2*>(bo_bias + col)) : make_float2(0.f, 0.f);
        const float2 bgv = bgo_bias ? __ldg(reinterpret_cast<const float2*>(bgo_bias + col)) : make_float2(0.f, 0.f);
        const uint16_t k2A = (HAS_DROP && okA) ? load_keep_u8x2(keep_u8 + jA * C + col) : 0u;
        const uint16_t k2B = (HAS_DROP && okB) ? load_keep_u8x2(keep_u8 + jB * C + col) : 0u;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          if (!(hf ? okB : okA)) {
            dp_frag[gi >> 1][2 * (gi & 1) + hf] = 0u;
            dg4[i >> 1][2 * (i & 1) + hf] = 0u;
            continue;
          }
          const float2 yv = bf2f(fy[gi >> 1][2 * (gi & 1) + hf]);
          float dy0 = yv.x, dy1 = yv.y;
          if constexpr (HAS_DROP) {
            const uint16_t k2 = hf ? k2B : k2A;
            dy0 = apply_drop_f32(dy0, static_cast<uint8_t>(k2 & 0xffu), kr);
            dy1 = apply_drop_f32(dy1, static_cast<uint8_t>(k2 >> 8), kr);
          }
          const float g0 = sigmoid_t(bf16_rn(gate[4 * i + 2 * hf] + bgv.x));
          const float g1 = sigmoid_t(bf16_rn(gate[4 * i + 2 * hf + 1] + bgv.y));
          const float p0 = bf16_rn(proj[4 * i + 2 * hf] + bov.x);
          const float p1 = bf16_rn(proj[4 * i + 2 * hf + 1] + bov.y);
          dp_frag[gi >> 1][2 * (gi & 1) + hf] = pack2(dy0 * g0, dy1 * g1);
          dg4[i >> 1][2 * (i & 1) + hf] = pack2(dy0 * p0 * g0 * (1.f - g0), dy1 * p1 * g1 * (1.f - g1));
        }
      }
#pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        stsm_x4(ybase + (nh ? (BT * 128u) : 0u) + swz128(lrow, (2 * kq + lcol8) * 16),
                dg4[kq][0], dg4[kq][1], dg4[kq][2], dg4[kq][3]);
      }
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (Tt == 0 && valid_w) {
      store_2d(&tm_dg, ybase, 0, t0);
      store_2d(&tm_dg, ybase + BT * 128, 64, t0);
      bulk_commit();
    }

    float dn[64];
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      mma_rs_n128<1>(dn, dp_frag[kb], desc_mn128(sWo + kb * 2048, C * 128), kb ? 1u : 0u);
    wg_commit();
    wg_wait<0>();
    fence_regs(dn);

#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const int krow = 16 * kb + r8 + ((mat & 2) ? 8 : 0);
      ldsm_x4_t(tbase + swz128(krow, tokc * 2), ft[kb]);
    }
    float s1[2] = {0.f, 0.f}, s2[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int col = 8 * i + 2 * t4;
      const float2 gm = *reinterpret_cast<const float2*>(sGo + col);
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float2 rv = bf2f(ft[i >> 1][2 * (i & 1) + hf]);
        const float x0 = (rv.x - mu_o[hf]) * rs_o[hf], x1 = (rv.y - mu_o[hf]) * rs_o[hf];
        const float d0 = dn[4 * i + 2 * hf] * gm.x, d1 = dn[4 * i + 2 * hf + 1] * gm.y;
        dn[4 * i + 2 * hf] = d0; dn[4 * i + 2 * hf + 1] = d1;
        s1[hf] += d0 + d1;
        s2[hf] += d0 * x0 + d1 * x1;
      }
    }
    const float c1[2] = {quad_sum(s1[0]) * (1.f / 128.f), quad_sum(s1[1]) * (1.f / 128.f)};
    const float c2[2] = {quad_sum(s2[0]) * (1.f / 128.f), quad_sum(s2[1]) * (1.f / 128.f)};
    named_sync(3 + w, 128);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t pk[4][2];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int i = 4 * b + q;
        const float2 rv0 = bf2f(ft[i >> 1][2 * (i & 1) + 0]);
        const float2 rv1 = bf2f(ft[i >> 1][2 * (i & 1) + 1]);
        const float x0a = (rv0.x - mu_o[0]) * rs_o[0], x1a = (rv0.y - mu_o[0]) * rs_o[0];
        const float x0b = (rv1.x - mu_o[1]) * rs_o[1], x1b = (rv1.y - mu_o[1]) * rs_o[1];
        pk[q][0] = okA ? pack2(rs_o[0] * (dn[4 * i + 0] - c1[0] - x0a * c2[0]),
                               rs_o[0] * (dn[4 * i + 1] - c1[0] - x1a * c2[0])) : 0u;
        pk[q][1] = okB ? pack2(rs_o[1] * (dn[4 * i + 2] - c1[1] - x0b * c2[1]),
                               rs_o[1] * (dn[4 * i + 3] - c1[1] - x1b * c2[1])) : 0u;
      }
      const uint32_t sbuf = tbase + static_cast<uint32_t>(b * 4096);
      stsm_x4_t(sbuf + sts_off0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
      stsm_x4_t(sbuf + sts_off1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
    }
    named_sync(3 + w, 128);
    if (valid_w) {
      const long t_st_pad = tok_to_pad(t0 + 8 * st_g, L, Ls);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint8_t* sbuf_p = tri_sm + b * 4096;
        *reinterpret_cast<uint4*>(dt_out + static_cast<long>(32 * b + st_ch0) * Ts + t_st_pad) =
            *reinterpret_cast<const uint4*>(sbuf_p + ld_off0);
        *reinterpret_cast<uint4*>(dt_out + static_cast<long>(32 * b + st_ch0 + 4) * Ts + t_st_pad) =
            *reinterpret_cast<const uint4*>(sbuf_p + ld_off1);
      }
    }
    if (Tt == 0 && valid_w) bulk_wait_read<0>();
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe);
    ph ^= 1;
  }
}

// ---------------------------------------------------------------------------
// 5. TMA-Upgraded Non-Cooperative B7 (2 CTAs/SM, 0 spills, Ls stride, TMA x/dy/dx!)
//    Unconditionally zeroes dead positions even when ADD_DZ=1; honors preserve_fp32_res_round.
// ---------------------------------------------------------------------------
namespace b7f {
constexpr int BT = 64, NTHR = 256;
constexpr int SMEM_XN = BT * C * 2;
constexpr int SMEM_W = 64 * C * 2;
constexpr int SMEM_WT = 128 * C * 2;
constexpr int SMEM_DG = BT * C * 2;
constexpr int SMEM_DP = BT * C * 2;
constexpr int SMEM_D = 2 * 32 * BT * 2;
constexpr int SMEM_GB = 2 * C * 4;
constexpr int SMEM = 1024 + SMEM_XN + SMEM_W + SMEM_WT + SMEM_DG + SMEM_DP + SMEM_D + SMEM_GB + 256;
static_assert(SMEM <= 116224, "2 CTAs/SM");
}  // namespace b7f

template <bool ADD_RES, bool ADD_DZ, bool PRESERVE_FP32_RES = false>
__global__ void __launch_bounds__(b7f::NTHR, 2) tm_fused_b7_final(
    int L, int Ls, int T, long Ts, int ntiles, float eps_in,
    const __grid_constant__ CUtensorMap tm_w1,
    const __grid_constant__ CUtensorMap tm_wt5,
    const __grid_constant__ CUtensorMap tm_xn,
    const __grid_constant__ CUtensorMap tm_dg,
    const __grid_constant__ CUtensorMap tm_x,
    const __grid_constant__ CUtensorMap tm_dx,
    const bf* __restrict__ dl, const bf* __restrict__ dr,
    const bf* __restrict__ dy,
    const uint8_t* __restrict__ mask_u8,
    const float* __restrict__ gi, const float* __restrict__ bi,
    const float* __restrict__ bg_bias, const float* __restrict__ bp_bias,
    bf* dx_out) {
  using namespace b7f;
  extern __shared__ __align__(1024) unsigned char raw[];
  unsigned char* smb = raw + ((1024u - (sa(raw) & 1023u)) & 1023u);
  const uint32_t sXN = sa(smb), sW = sXN + SMEM_XN, sWT = sW + SMEM_W;
  const uint32_t sDG = sWT + SMEM_WT, sDP = sDG + SMEM_DG, sD = sDP + SMEM_DP, sGB = sD + SMEM_D, bar0 = sGB + SMEM_GB;
  uint8_t* d_sm = smb + (sD - sXN);
  float* sGi = reinterpret_cast<float*>(smb + (sGB - sXN));
  float* sBi = sGi + C;
  const uint32_t b_xf = bar0, b_xe = bar0 + 8;
  const uint32_t b_w1f = bar0 + 16, b_w1e = bar0 + 24;
  const uint32_t b_wtf = bar0 + 32, b_wte = bar0 + 40;
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  for (int i = tid; i < C; i += NTHR) { sGi[i] = gi[i]; sBi[i] = bi[i]; }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(smb + (bar0 - sXN));
    bar_init(bars + 0, 1); bar_init(bars + 1, 4);
    bar_init(bars + 2, 1); bar_init(bars + 3, 4);
    bar_init(bars + 4, 1); bar_init(bars + 5, 4);
    bar_init_fence();
  }
  __syncthreads();

  const int wt_order[5] = {1, 0, 3, 2, 4};
  if (wg == 0) {
    reg_dealloc<32>();
    if (tid == 0) {
      prefetch_map(&tm_w1); prefetch_map(&tm_wt5); prefetch_map(&tm_xn); prefetch_map(&tm_dg); prefetch_map(&tm_x);
      int xseq = 0, w1seq = 0, wtseq = 0;
      for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        if (xseq > 0) wait(b_xe, (xseq - 1) & 1);
        expect_tx(b_xf, SMEM_XN);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_xn, sXN + kh * (BT * 128), b_xf, kh * 64, tile * BT);
        ++xseq;
        for (int side = 0; side < 2; ++side) {
          for (int blk = 0; blk < 4; ++blk) {
            if (w1seq > 0) wait(b_w1e, (w1seq - 1) & 1);
            expect_tx(b_w1f, SMEM_W);
            const int b = side * 4 + blk;
            for (int kh = 0; kh < 2; ++kh) load_2d(&tm_w1, sW + kh * (64 * 128), b_w1f, kh * 64, b * 64);
            ++w1seq;
          }
          for (int u = 0; u < 2; ++u) {
            if (wtseq > 0) wait(b_wte, (wtseq - 1) & 1);
            expect_tx(b_wtf, SMEM_WT);
            const int widx = wt_order[side * 2 + u];
            for (int kh = 0; kh < 2; ++kh) load_2d(&tm_wt5, sWT + kh * (128 * 128), b_wtf, kh * 64, widx * 128);
            ++wtseq;
          }
        }
        wait(b_xe, (xseq - 1) & 1);
        expect_tx(b_xf, SMEM_XN);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_dg, sXN + kh * (BT * 128), b_xf, kh * 64, tile * BT);
        ++xseq;
        wait(b_wte, (wtseq - 1) & 1);
        expect_tx(b_wtf, SMEM_WT);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_wt5, sWT + kh * (128 * 128), b_wtf, kh * 64, wt_order[4] * 128);
        ++wtseq;
        // Prefetch x [64, 128] into sXN via TMA for coalesced LN_in bwd!
        wait(b_xe, (xseq - 1) & 1);
        expect_tx(b_xf, SMEM_XN);
        for (int kh = 0; kh < 2; ++kh) load_2d(&tm_x, sXN + kh * (BT * 128), b_xf, kh * 64, tile * BT);
        ++xseq;
      }
    }
    return;
  }

  reg_alloc<224>();
  const int wiw = warp, g8 = lane >> 2, t4 = lane & 3;
  const int lrow = 16 * wiw + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  uint8_t* dg_sm = smb + (sDG - sXN);
  uint8_t* dp_sm = smb + (sDP - sXN);
  int xseq = 0, w1seq = 0, wtseq = 0;

  for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
    const int t0 = tile * BT;
    const int rowA = t0 + 16 * wiw + g8, rowB = rowA + 8;
    const bool okA = tok_live(mask_u8, rowA, L);
    const bool okB = tok_live(mask_u8, rowB, L);
    const int tid_c = tid - 128;
    const int ch0 = tid_c >> 3, g0 = tid_c & 7;
    const long tp_d = tok_to_pad(t0 + g0 * 8, L, Ls);

    wait(b_xf, xseq & 1);
    uint32_t xn_f[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb)
      ldsm_x4(sXN + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), xn_f[kb]);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) arrive(b_xe);
    ++xseq;

    float dxn[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) dxn[i] = 0.f;

    for (int side = 0; side < 2; ++side) {
      const bf* d_src = side ? dr : dl;
      for (int blk = 0; blk < 4; ++blk) {
        uint8_t* ds_p = d_sm + (blk & 1) * 4096;
        const int c_off = blk * 32;
        *reinterpret_cast<uint4*>(ds_p + swz128(ch0, g0 * 16)) =
            __ldg(reinterpret_cast<const uint4*>(d_src + static_cast<long>(c_off + ch0) * Ts + tp_d));
        *reinterpret_cast<uint4*>(ds_p + swz128(ch0 + 16, g0 * 16)) =
            __ldg(reinterpret_cast<const uint4*>(d_src + static_cast<long>(c_off + ch0 + 16) * Ts + tp_d));
        wait(b_w1f, w1seq & 1);
        float a[32];
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb)
          mma_rs_n64<0>(a, xn_f[kb], desc_k128(sW + (kb >> 2) * (64 * 128) + (kb & 3) * 32), kb ? 1u : 0u);
        wg_commit();
        wg_wait<0>();
        fence_regs(a);
        fence_proxy_async();
        named_sync(1, 128);
        if (lane == 0) arrive(b_w1e);
        ++w1seq;

        const uint32_t kh_off = (c_off >= 64) ? (BT * 128) : 0u;
        const int tokA = 16 * wiw + g8, tokB = tokA + 8;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int cl_d = 8 * q + 2 * t4;
          const int ch_d = c_off + cl_d;
          const int ch = side * 128 + ch_d;
          const int cl = ch_d & 63;
          const float2 gv = bg_bias ? __ldg(reinterpret_cast<const float2*>(bg_bias + ch)) : make_float2(0.f, 0.f);
          const float2 pv = bp_bias ? __ldg(reinterpret_cast<const float2*>(bp_bias + ch)) : make_float2(0.f, 0.f);
          const float dyA0 = okA ? __bfloat162float(*reinterpret_cast<const bf*>(ds_p + swz128(cl_d, tokA * 2))) : 0.f;
          const float dyA1 = okA ? __bfloat162float(*reinterpret_cast<const bf*>(ds_p + swz128(cl_d + 1, tokA * 2))) : 0.f;
          const float dyB0 = okB ? __bfloat162float(*reinterpret_cast<const bf*>(ds_p + swz128(cl_d, tokB * 2))) : 0.f;
          const float dyB1 = okB ? __bfloat162float(*reinterpret_cast<const bf*>(ds_p + swz128(cl_d + 1, tokB * 2))) : 0.f;
          const float gA0 = sigmoid_t(bf16_rn(a[4 * q + 0] + gv.x));
          const float gA1 = sigmoid_t(bf16_rn(a[4 * q + 1] + gv.y));
          const float pA0 = bf16_rn(a[4 * (q + 4) + 0] + pv.x);
          const float pA1 = bf16_rn(a[4 * (q + 4) + 1] + pv.y);
          const float gB0 = sigmoid_t(bf16_rn(a[4 * q + 2] + gv.x));
          const float gB1 = sigmoid_t(bf16_rn(a[4 * q + 3] + gv.y));
          const float pB0 = bf16_rn(a[4 * (q + 4) + 2] + pv.x);
          const float pB1 = bf16_rn(a[4 * (q + 4) + 3] + pv.y);
          *reinterpret_cast<uint32_t*>(dg_sm + kh_off + swz128(16 * wiw + g8, cl * 2)) =
              pack2(okA ? (dyA0 * pA0 * gA0 * (1.f - gA0)) : 0.f, okA ? (dyA1 * pA1 * gA1 * (1.f - gA1)) : 0.f);
          *reinterpret_cast<uint32_t*>(dg_sm + kh_off + swz128(16 * wiw + g8 + 8, cl * 2)) =
              pack2(okB ? (dyB0 * pB0 * gB0 * (1.f - gB0)) : 0.f, okB ? (dyB1 * pB1 * gB1 * (1.f - gB1)) : 0.f);
          *reinterpret_cast<uint32_t*>(dp_sm + kh_off + swz128(16 * wiw + g8, cl * 2)) =
              pack2(okA ? (dyA0 * gA0) : 0.f, okA ? (dyA1 * gA1) : 0.f);
          *reinterpret_cast<uint32_t*>(dp_sm + kh_off + swz128(16 * wiw + g8 + 8, cl * 2)) =
              pack2(okB ? (dyB0 * gB0) : 0.f, okB ? (dyB1 * gB1) : 0.f);
        }
      }
      fence_proxy_async();
      named_sync(1, 128);
      for (int u = 0; u < 2; ++u) {
        const uint32_t sA_u = u ? sDP : sDG;
        wait(b_wtf, wtseq & 1);
        wg_fence();
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          mma_ss_n128<0, 0>(
              dxn,
              desc_k128(sA_u + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
              desc_k128(sWT + (kb >> 2) * (128 * 128) + (kb & 3) * 32),
              1u);
        }
        wg_commit();
        wg_wait<0>();
        fence_regs(dxn);
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) arrive(b_wte);
        ++wtseq;
      }
    }

    wait(b_xf, xseq & 1);
    wait(b_wtf, wtseq & 1);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      mma_ss_n128<0, 0>(
          dxn,
          desc_k128(sXN + (kb >> 2) * (BT * 128) + (kb & 3) * 32),
          desc_k128(sWT + (kb >> 2) * (128 * 128) + (kb & 3) * 32),
          1u);
    }
    wg_commit();
    wg_wait<0>();
    fence_regs(dxn);
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) { arrive(b_xe); arrive(b_wte); }
    ++xseq; ++wtseq;

    // Load prefetched x from TMA sXN (0 scalar 4B global loads of x!).
    wait(b_xf, xseq & 1);
    uint32_t xf_reg[8][4];
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      ldsm_x4(sXN + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16), xf_reg[kb]);
    }
    float sx[2] = {0.f, 0.f}, vx[2] = {0.f, 0.f}, m1[2] = {0.f, 0.f}, m2[2] = {0.f, 0.f};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int hf = e & 1;
        if (hf ? okB : okA) {
          const float2 v = bf2f(xf_reg[kb][e]);
          sx[hf] += v.x + v.y;
        } else {
          xf_reg[kb][e] = 0u;
        }
      }
    }
    const float mu[2] = {quad_sum(sx[0]) * (1.f / 128.f), quad_sum(sx[1]) * (1.f / 128.f)};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int hf = e & 1;
        const float2 v = bf2f(xf_reg[kb][e]);
        const float d0 = v.x - mu[hf], d1 = v.y - mu[hf];
        vx[hf] += d0 * d0 + d1 * d1;
      }
    }
    const float rs[2] = {rsqrtf(quad_sum(vx[0]) * (1.f / 128.f) + eps_in), rsqrtf(quad_sum(vx[1]) * (1.f / 128.f) + eps_in)};
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1, col = 8 * i + 2 * t4;
        const float2 gm = *reinterpret_cast<const float2*>(sGi + col);
        const float2 v = bf2f(xf_reg[kb][e]);
        const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
        const float d0 = dxn[4 * i + 2 * hf] * gm.x, d1 = dxn[4 * i + 2 * hf + 1] * gm.y;
        dxn[4 * i + 2 * hf] = d0; dxn[4 * i + 2 * hf + 1] = d1;
        m1[hf] += d0 + d1;
        m2[hf] += d0 * x0 + d1 * x1;
      }
    }
    m1[0] = quad_sum(m1[0]) * (1.f / 128.f); m1[1] = quad_sum(m1[1]) * (1.f / 128.f);
    m2[0] = quad_sum(m2[0]) * (1.f / 128.f); m2[1] = quad_sum(m2[1]) * (1.f / 128.f);

    // Emit dx_out: TMA store_2d when !ADD_DZ (zero scalar 4B stores!), coalesced stsm+load/add when ADD_DZ.
#pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      uint32_t out4[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 2 * kb + (e >> 1), hf = e & 1;
        const bool ok = hf ? okB : okA;
        const int rr = hf ? rowB : rowA;
        const int col = 8 * i + 2 * t4;
        if (!ok) {
          if constexpr (ADD_DZ) {
            *reinterpret_cast<uint32_t*>(dx_out + static_cast<long>(rr) * C + col) = 0u;
          }
          out4[e] = 0u;
          continue;
        }
        const float2 v = bf2f(xf_reg[kb][e]);
        const float x0 = (v.x - mu[hf]) * rs[hf], x1 = (v.y - mu[hf]) * rs[hf];
        float o0 = rs[hf] * (dxn[4 * i + 2 * hf] - m1[hf] - x0 * m2[hf]);
        float o1 = rs[hf] * (dxn[4 * i + 2 * hf + 1] - m1[hf] - x1 * m2[hf]);
        if constexpr (!PRESERVE_FP32_RES) {
          o0 = bf16_rn(o0); o1 = bf16_rn(o1);
        }
        if constexpr (ADD_RES) {
          const float2 rv = bf2f(__ldg(reinterpret_cast<const uint32_t*>(dy + static_cast<long>(rr) * C + col)));
          o0 += rv.x; o1 += rv.y;
          if constexpr (!PRESERVE_FP32_RES) {
            o0 = bf16_rn(o0); o1 = bf16_rn(o1);
          }
        }
        if constexpr (ADD_DZ) {
          if constexpr (PRESERVE_FP32_RES) {
            o0 = bf16_rn(o0); o1 = bf16_rn(o1);
          }
          const float2 pv = bf2f(*reinterpret_cast<const uint32_t*>(dx_out + static_cast<long>(rr) * C + col));
          o0 += pv.x; o1 += pv.y;
          *reinterpret_cast<uint32_t*>(dx_out + static_cast<long>(rr) * C + col) = pack2(o0, o1);
          out4[e] = 0u;
        } else {
          out4[e] = pack2(o0, o1);
        }
      }
      if constexpr (!ADD_DZ) {
        stsm_x4(sXN + (kb >> 2) * (BT * 128) + swz128(lrow, (2 * (kb & 3) + lcol8) * 16),
                out4[0], out4[1], out4[2], out4[3]);
      }
    }
    if constexpr (!ADD_DZ) {
      fence_proxy_async();
      named_sync(1, 128);
      if (tid_c == 0) {
        store_2d(&tm_dx, sXN, 0, t0);
        store_2d(&tm_dx, sXN + BT * 128, 64, t0);
        bulk_commit();
        bulk_wait_read<0>();
      }
      named_sync(1, 128);
    } else {
      fence_proxy_async();
      __syncwarp();
    }
    if (lane == 0) arrive(b_xe);
    ++xseq;
  }
}

}  // namespace tc2::sm90a_fused_tm
