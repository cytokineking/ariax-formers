// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave 7 (W7-B3) Strictly Opt-In Hopper sm_90a Hybrid FP8-Linear TriAttn + 8-Bit E4M3 Tape.
// Quantizes ONLY the 4 linear projections (F1 W_qkvg, F3 W_o, B3 W_o^T, B1 W_qkvg^T) in
// 1x128 row-scaled FP8 E4M3 WGMMA (m64n128k32.f32.e4m3.e4m3), while keeping QK^T + Bias,
// Softmax, PV, and B2 attention backward 100% EXACT BF16/FP32!
//
// Also includes Prototype 4: per-row E4M3 + FP16-scale 8-bit activation tape codec
// (130 B/row vs 256 B/row BF16 = 1.97x smaller HBM & VRAM).
//
// Unique private namespace: tc2_w7_ta_fp8_proj_sm90a
// Strict opt-in: BC2_CUDA_FP8=1 (default 0). Guarded by __CUDA_ARCH__ >= 900.
// Zero cudaMalloc / cudaFree / ScratchPool; 100% CMDBUF=1 capture-safe.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace tc2_w7_ta_fp8_proj_sm90a {

using bf = __nv_bfloat16;
static constexpr int kC = 128;
static constexpr int kNH = 4;
static constexpr int kD = 32;
static constexpr float kInvC = 1.0f / 128.0f;
static constexpr float kQMax = 448.0f;
static constexpr float kMinScale = 0.5f * 1e-12f * (1.0f / kQMax);
static constexpr float kSqrtD = 5.656854249492381f;
static constexpr int kMaxSmem = 232448;

// Pre-packed FP8 weight slab (from TriAttnSm90Layout = 172,032 B).
struct TaFp8ProjPackedLayout {
  static constexpr uint64_t kOffW4Q   = 0ULL;             // [512, 128] e4m3 (Q,K,V,G)
  static constexpr uint64_t kOffW4TQ  = 65536ULL;         // [512, 128] e4m3 (Q^T,K^T,V^T,G^T)
  static constexpr uint64_t kOffWoQ   = 131072ULL;        // [128, 128] e4m3
  static constexpr uint64_t kOffWoTQ  = 147456ULL;        // [128, 128] e4m3
  static constexpr uint64_t kOffSW4   = 163840ULL;        // [512] f32 (2048 B)
  static constexpr uint64_t kOffSW4T  = 165888ULL;        // [512] f32 (2048 B)
  static constexpr uint64_t kOffSWo   = 167936ULL;        // [128] f32 (512 B)
  static constexpr uint64_t kOffSWoT  = 168448ULL;        // [128] f32 (512 B)
  static constexpr uint64_t kOffWb16  = 168960ULL;        // [16, 128] bf16 (4096 B)
  static constexpr uint64_t kOffWbF32 = 173056ULL;        // [4, 128] f32 (2048 B)
  static constexpr uint64_t kOffGbF32 = 175104ULL;        // [128] f32 (512 B)
  static constexpr uint64_t kOffBoF32 = 175616ULL;        // [128] f32 (512 B)
  static constexpr uint64_t kOffGamma = 176128ULL;        // [128] f32 (512 B)
  static constexpr uint64_t kOffBeta  = 176640ULL;        // [128] f32 (512 B)
  static constexpr uint64_t kTotalBytes = 177152ULL;      // 173 KiB (256B aligned)
};

struct TaFp8ProjPtrs {
  const uint8_t* w4_q;
  const uint8_t* w4_t_q;
  const uint8_t* wo_q;
  const uint8_t* wo_t_q;
  const float* sw4;
  const float* sw4_t;
  const float* swo;
  const float* swo_t;
  const bf* wb16;
  const float* wb_f32;
  const float* gb_f32;
  const float* bo_f32;
  const float* gamma;
  const float* beta;
};

__host__ inline TaFp8ProjPtrs unpack_ta_fp8_w(const void* base) {
  const uint8_t* p = static_cast<const uint8_t*>(base);
  using L = TaFp8ProjPackedLayout;
  return {
      p + L::kOffW4Q, p + L::kOffW4TQ, p + L::kOffWoQ, p + L::kOffWoTQ,
      reinterpret_cast<const float*>(p + L::kOffSW4),
      reinterpret_cast<const float*>(p + L::kOffSW4T),
      reinterpret_cast<const float*>(p + L::kOffSWo),
      reinterpret_cast<const float*>(p + L::kOffSWoT),
      reinterpret_cast<const bf*>(p + L::kOffWb16),
      reinterpret_cast<const float*>(p + L::kOffWbF32),
      reinterpret_cast<const float*>(p + L::kOffGbF32),
      reinterpret_cast<const float*>(p + L::kOffBoF32),
      reinterpret_cast<const float*>(p + L::kOffGamma),
      reinterpret_cast<const float*>(p + L::kOffBeta)};
}

// ---------------------------------------------------------------------------
// Driver TMA descriptor helper (zero -lcuda link dependency!)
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

template <int R>
inline bool make_map(
    CUtensorMap* out, const void* base,
    const uint64_t (&dims)[R], const uint64_t (&strides_el)[R - 1],
    const uint32_t (&box)[R], CUtensorMapSwizzle sw,
    CUtensorMapDataType dt = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, int esize = 2) {
  alignas(64) CUtensorMap m{};
  uint64_t gstride[R > 1 ? R - 1 : 1];
  for (int i = 0; i < R - 1; ++i) gstride[i] = strides_el[i] * static_cast<uint64_t>(esize);
  uint32_t estride[R];
  uint64_t gdim[R];
  uint32_t bdim[R];
  for (int i = 0; i < R; ++i) { estride[i] = 1; gdim[i] = dims[i]; bdim[i] = box[i]; }
  auto fn = tma_encoder();
  if (!fn) return false;
  return fn(&m, dt, R, const_cast<void*>(base), gdim, gstride, bdim, estride,
            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS && ((*out = m), true);
}

// ---------------------------------------------------------------------------
// SM90A PTX Primitives (strict fence_proxy_async & barrier.cta.sync!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t sa(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
  (void)p; return 0u;
#endif
}
__device__ __forceinline__ uint32_t swz128_b(uint32_t row, uint32_t byte_off) {
  return row * 128u + (((byte_off >> 4) ^ (row & 7u)) << 4) + (byte_off & 15u);
}
__device__ __forceinline__ void bar_init(uint64_t* b, uint32_t count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(sa(b)), "r"(count) : "memory");
#else
  (void)b; (void)count;
#endif
}
__device__ __forceinline__ void bar_init_fence() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void arrive(uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
#else
  (void)b;
#endif
}
__device__ __forceinline__ void expect_tx(uint32_t b, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(b), "r"(bytes) : "memory");
#else
  (void)b; (void)bytes;
#endif
}
__device__ __forceinline__ void wait_bar(uint32_t b, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "{\n.reg .pred p;\n"
      "TAW_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TAW_%=;\n}\n"
      :: "r"(b), "r"(parity) : "memory");
#else
  (void)b; (void)parity;
#endif
}
__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void named_sync(int id, int n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory");
#else
  (void)id; (void)n;
#endif
}
__device__ __forceinline__ void prefetch_map(const void* m) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory");
#else
  (void)m;
#endif
}
__device__ __forceinline__ void load_2d(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
#else
  (void)map;(void)dst;(void)bar;(void)c0;(void)c1;
#endif
}
__device__ __forceinline__ void load_2d_ef(const void* map, uint32_t dst, uint32_t bar, int c0, int c1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%3, %4}], [%2], pol;\n}\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
#else
  (void)map;(void)dst;(void)bar;(void)c0;(void)c1;
#endif
}
__device__ __forceinline__ void store_2d_el(const void* map, uint32_t src, int c0, int c1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "{\n.reg .b64 pol;\n"
      "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3}], [%1], pol;\n}\n"
      :: "l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
#else
  (void)map;(void)src;(void)c0;(void)c1;
#endif
}
__device__ __forceinline__ void bulk_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void bulk_wait_read() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N) : "memory");
#endif
}
template <int N> __device__ __forceinline__ void reg_dealloc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N));
#endif
}
template <int N> __device__ __forceinline__ void reg_alloc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N));
#endif
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
  (void)addr; r[0]=r[1]=r[2]=r[3]=0u;
#endif
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
#else
  (void)addr;(void)r0;(void)r1;(void)r2;(void)r3;
#endif
}
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t layout) {
  return static_cast<uint64_t>((saddr >> 4) & 0x3FFFu) |
         (static_cast<uint64_t>((lbo >> 4) & 0x3FFFu) << 16) |
         (static_cast<uint64_t>((sbo >> 4) & 0x3FFFu) << 32) |
         (static_cast<uint64_t>(layout & 3u) << 62);
}
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16u, 1024u, 1u); }
__device__ __forceinline__ void wg_fence() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void wg_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void wgmma_m64n128k32_ss_e4m3(
    float (&d)[64], uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
      " %64, %65, p, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d));
#else
  (void)d; (void)da; (void)db; (void)scale_d;
#endif
}

__device__ __forceinline__ float2 bf2f(uint32_t v) {
  return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t add_bf16x2(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
#else
  float2 fa = bf2f(a), fb = bf2f(b);
  return pack_bf16x2(fa.x + fb.x, fa.y + fb.y);
#endif
}
__device__ __forceinline__ float tanh_approx(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float sigmoid_f(float x) {
  return fmaf(0.5f, tanh_approx(0.5f * x), 0.5f);
}
__device__ __forceinline__ float rcp_approx(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a0, float a1, float a2, float a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r;
  asm("{\n.reg .b16 t0, t1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t0, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 t1, %4, %3;\n"
      "mov.b32 %0, {t0, t1};\n}\n"
      : "=r"(r) : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
  return r;
#else
  (void)a0;(void)a1;(void)a2;(void)a3; return 0u;
#endif
}
__device__ __forceinline__ float2 unpack_e4m3x2_f2(uint16_t e2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t h2 = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  (void)e2; return make_float2(0.f, 0.f);
#endif
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float safe_inv_s(float amax) {
  return (amax > 1e-12f && isfinite(amax)) ? (kQMax / amax) : 0.0f;
}
__device__ __forceinline__ float safe_s(float amax) {
  return (amax > 1e-12f && isfinite(amax)) ? (amax / kQMax) : 0.0f;
}

// ============================================================================
// 0. Quantize TriAttnSm90Layout (172,032 B) -> FP8 E4M3 K-major weights (1x128)
// ============================================================================
__global__ void __launch_bounds__(256) ta_fp8_quant_weights_kernel(
    const bf* __restrict__ w4_in, const bf* __restrict__ wb16_in,
    const float* __restrict__ wb_f32_in, const float* __restrict__ gb_in,
    const float* __restrict__ bo_in, const bf* __restrict__ wo_in,
    const float* __restrict__ gm_in, const float* __restrict__ bt_in,
    uint8_t* __restrict__ w4_q, uint8_t* __restrict__ w4_t_q,
    uint8_t* __restrict__ wo_q, uint8_t* __restrict__ wo_t_q,
    float* __restrict__ sw4, float* __restrict__ sw4_t,
    float* __restrict__ swo, float* __restrict__ swo_t,
    bf* __restrict__ wb16_out, float* __restrict__ wb_f32_out,
    float* __restrict__ gb_out, float* __restrict__ bo_out,
    float* __restrict__ gm_out, float* __restrict__ bt_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, mode = blockIdx.x;
  auto q_rows = [&](const bf* src, uint8_t* dst, float* scl, int nrows) {
    for (int r = warp; r < nrows; r += 8) {
      const bf* rp = src + r * kC;
      const uint32_t pk0 = *reinterpret_cast<const uint32_t*>(rp + lane * 4);
      const uint32_t pk1 = *reinterpret_cast<const uint32_t*>(rp + lane * 4 + 2);
      const float2 f0 = bf2f(pk0), f1 = bf2f(pk1);
      const float mx = warp_max(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
      const float inv = safe_inv_s(mx);
      if (lane == 0) scl[r] = safe_s(mx);
      *reinterpret_cast<uint32_t*>(dst + r * kC + lane * 4) =
          pack_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    }
  };
  auto q_trans = [&](const bf* src, uint8_t* dst, float* scl) {
    for (int n = warp; n < kC; n += 8) {
      float vals[4], mx = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float v = __bfloat162float(src[(u * 32 + lane) * kC + n]);
        vals[u] = v; mx = fmaxf(mx, fabsf(v));
      }
      mx = warp_max(mx);
      const float inv = safe_inv_s(mx);
      if (lane == 0) scl[n] = safe_s(mx);
      #pragma unroll
      for (int u = 0; u < 4; ++u)
        dst[n * kC + u * 32 + lane] = static_cast<uint8_t>(pack_e4m3x4(vals[u] * inv, 0.f, 0.f, 0.f) & 0xffu);
    }
  };
  if (mode == 0) {
    // Note: TriAttnSm90Layout kW4 is [512, 128] = 4 blocks of [128, 128] (k=inner, n=outer)
    q_rows(w4_in, w4_q, sw4, 512);
  } else if (mode >= 1 && mode <= 4) {
    const int c = mode - 1;
    q_trans(w4_in + c * 128 * kC, w4_t_q + c * 128 * kC, sw4_t + c * 128);
  } else if (mode == 5) {
    q_rows(wo_in, wo_q, swo, 128);
  } else if (mode == 6) {
    q_trans(wo_in, wo_t_q, swo_t);
  } else if (mode == 7) {
    for (int i = tid; i < 16 * kC; i += 256) wb16_out[i] = wb16_in[i];
    for (int i = tid; i < 4 * kC; i += 256) wb_f32_out[i] = wb_f32_in[i];
    if (tid < kC) {
      gb_out[tid] = gb_in[tid]; bo_out[tid] = bo_in[tid];
      gm_out[tid] = gm_in[tid]; bt_out[tid] = bt_in[tid];
    }
  }
#else
  (void)w4_in;(void)wb16_in;(void)wb_f32_in;(void)gb_in;(void)bo_in;(void)wo_in;(void)gm_in;(void)bt_in;
  (void)w4_q;(void)w4_t_q;(void)wo_q;(void)wo_t_q;(void)sw4;(void)sw4_t;(void)swo;(void)swo_t;
  (void)wb16_out;(void)wb_f32_out;(void)gb_out;(void)bo_out;(void)gm_out;(void)bt_out;
#endif
}

// ============================================================================
// 1. F1: FP8 Linear Projection (LN(Z) @ W_qkvg -> BF16 Q, K, V, G + exact Bias!)
//    1 producer warp (reg_dealloc<40>) + 2 compute WGs (reg_alloc<232>) = 384 thr.
//    W4_q [512, 128] e4m3 = 64 KiB resident! X [128, 128] BF16 triple-buffered TMA.
//    Bias computed in exact FP32 dot product against wb_f32[4, 128].
// ============================================================================
namespace fp8_f1 {
constexpr int BM = 128, NX = 2, THREADS = 384;
// sW4(64K) + sX(2*32K=64K) + sXq(2*8K=16K) + sOut(2*16K=32K) + params(5K) + bars = 181 KiB
constexpr int SMEM = 65536 + NX * BM * kC * 2 + 2 * 64 * kC + 2 * 64 * kC * 2 + 6144;
static_assert(SMEM <= kMaxSmem, "fp8_f1 smem");
}  // namespace fp8_f1

template <bool SKIP_BIAS>
__global__ void __launch_bounds__(fp8_f1::THREADS, 1) ta_fp8_f1_wgmma(
    int L, int T, int ntiles, float eps, float inv_scale,
    const __grid_constant__ CUtensorMap xmap,
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap qmap,
    const __grid_constant__ CUtensorMap kmap,
    const __grid_constant__ CUtensorMap vmap,
    const __grid_constant__ CUtensorMap gmap,
    const float* __restrict__ sw4,
    const float* __restrict__ wb_f32,
    const float* __restrict__ lnw,
    const float* __restrict__ lnb,
    const uint8_t* __restrict__ mask,
    bf* __restrict__ bias_out,
    float2* __restrict__ ln_stats_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  using namespace fp8_f1;
  extern __shared__ __align__(1024) uint8_t raw[];
  const uint32_t sW = sa(raw);
  const uint32_t sX = sW + 65536u;
  const uint32_t sXq = sX + NX * BM * kC * 2u;
  const uint32_t sOut = sXq + 2u * 64u * kC;
  const uint32_t sPar = sOut + 2u * 64u * kC * 2u;
  const uint32_t bar0 = sPar + 5120u;
  float* sSw4 = reinterpret_cast<float*>(raw + (sPar - sW));
  float* sWb = sSw4 + 512;
  float* sLnw = sWb + 512;
  float* sLnb = sLnw + 128;

  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  for (int i = tid; i < 512; i += THREADS) { sSw4[i] = __ldg(sw4 + i); sWb[i] = __ldg(wb_f32 + i); }
  if (tid < kC) { sLnw[tid] = __ldg(lnw + tid); sLnb[tid] = __ldg(lnb + tid); }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    bar_init_fence();
  }
  __syncthreads();

  auto xf = [&](int s) { return bar0 + 8u + 8u * s; };
  auto xe = [&](int s) { return bar0 + 8u + 8u * (NX + s); };
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&wmap); prefetch_map(&xmap);
      expect_tx(bar0, 65536u);
      for (int c = 0; c < 4; ++c) load_2d(&wmap, sW + c * 16384u, bar0, 0, c * 128);
      int st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        wait_bar(xe(st), ph ^ 1);
        expect_tx(xf(st), BM * kC * 2u);
        for (int kh = 0; kh < 2; ++kh)
          load_2d_ef(&xmap, sX + st * BM * kC * 2u + kh * BM * 128u, xf(st), kh * 64, t * BM);
        if (++st == NX) { st = 0; ph ^= 1; }
      }
    }
    return;
  }

  reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int rlo = wi * 16 + g8, rhi = rlo + 8;
  const uint32_t sXqw = sXq + w * 8192u;
  const uint32_t sOutw = sOut + w * 16384u;
  wait_bar(bar0, 0);
  int st = 0, ph = 0;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    const int r0_w = t * BM + w * 64;
    const uint32_t xsb = sX + st * BM * kC * 2u;
    wait_bar(xf(st), ph);
    // LN + 1x128 E4M3 quantize (2 rows per quad) into sXqw (SWIZZLE_128B) + exact FP32 bias!
    float sxl = 0.f, sxh = 0.f;
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int rl = hr ? rhi : rlo;
      const int tk = r0_w + rl;
      const int ic = (tk < T) ? (tk / L) : 0, jc = (tk < T) ? (tk - ic * L) : 0;
      const bool live = (tk < T) && ((!mask) || (mask[ic] != 0u && mask[jc] != 0u));
      float xv[32];
      // Clean bank-conflict-free ldsm_x4 read (matches W4-1A exactly!)
      const int lrow = 64 * w + 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
      auto xchunk = [&](int c16_) { return xsb + (c16_ >> 3) * BM * 128u + lrow * 128u + (((c16_ & 7) ^ (lrow & 7)) << 4); };
      float sum_v = 0.f;
      #pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t xf4[4];
        ldsm_x4(xchunk(2 * kb + lcol8), xf4);
        const float2 a = bf2f(hr ? xf4[1] : xf4[0]), b = bf2f(hr ? xf4[3] : xf4[2]);
        sum_v += a.x + a.y + b.x + b.y;
      }
      const float mu_raw = quad_sum(sum_v) * kInvC;
      const float mu = live ? mu_raw : 0.f;
      float v2 = 0.f;
      #pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t xf4[4];
        ldsm_x4(xchunk(2 * kb + lcol8), xf4);
        const float2 a = bf2f(hr ? xf4[1] : xf4[0]), b = bf2f(hr ? xf4[3] : xf4[2]);
        const float d0=a.x-mu, d1=a.y-mu, d2=b.x-mu, d3=b.y-mu;
        v2 += d0*d0 + d1*d1 + d2*d2 + d3*d3;
      }
      const float v2_raw = quad_sum(v2) * kInvC;
      const float rs = live ? rsqrtf(v2_raw + eps) : 0.f;
      if (t4 == 0 && ln_stats_out && tk < T)
        ln_stats_out[tk] = live ? make_float2(mu, rs) : make_float2(0.f, rsqrtf(eps));
      float am = 0.f, bv_h[4] = {};
      #pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t xf4[4];
        ldsm_x4(xchunk(2 * kb + lcol8), xf4);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int col = 16 * kb + 8 * hf + 2 * t4;
          const float2 gm = *reinterpret_cast<const float2*>(sLnw + col);
          const float2 bt = *reinterpret_cast<const float2*>(sLnb + col);
          const uint32_t raw_p = hf ? (hr ? xf4[3] : xf4[2]) : (hr ? xf4[1] : xf4[0]);
          const float2 a = bf2f(raw_p);
          const float y0 = live ? fmaf((a.x - mu) * rs, gm.x, bt.x) : 0.f;
          const float y1 = live ? fmaf((a.y - mu) * rs, gm.y, bt.y) : 0.f;
          xv[kb * 4 + hf * 2 + 0] = y0; xv[kb * 4 + hf * 2 + 1] = y1;
          am = fmaxf(am, fmaxf(fabsf(y0), fabsf(y1)));
          if constexpr (!SKIP_BIAS) {
            #pragma unroll
            for (int h = 0; h < kNH; ++h) {
              const float2 wb = *reinterpret_cast<const float2*>(sWb + h * kC + col);
              bv_h[h] = fmaf(y0, wb.x, fmaf(y1, wb.y, bv_h[h]));
            }
          }
        }
      }
      if constexpr (!SKIP_BIAS) {
        #pragma unroll
        for (int h = 0; h < kNH; ++h) bv_h[h] = quad_sum(bv_h[h]);
        if (t4 == 0 && tk < T && bias_out) {
          const bool keep = (!mask) || (mask[jc] != 0u);
          #pragma unroll
          for (int h = 0; h < kNH; ++h)
            bias_out[(static_cast<int64_t>(h) * L + ic) * L + jc] =
                __float2bfloat16_rn(keep ? (bv_h[h] * inv_scale) : -INFINITY);
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am);
      if (hr) sxh = safe_s(am); else sxl = safe_s(am);
      #pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        // Pack 4 FP8 bytes per 2 BF16 pairs (offset 2*t4 -> exact swz128_b)
        const uint16_t p0 = static_cast<uint16_t>(pack_e4m3x4(xv[kb*4+0]*inv, xv[kb*4+1]*inv, 0.f, 0.f) & 0xffffu);
        const uint16_t p1 = static_cast<uint16_t>(pack_e4m3x4(xv[kb*4+2]*inv, xv[kb*4+3]*inv, 0.f, 0.f) & 0xffffu);
        *reinterpret_cast<uint16_t*>(raw + (sXqw + swz128_b(rl, kb * 16 + 2 * t4) - sW)) = p0;
        *reinterpret_cast<uint16_t*>(raw + (sXqw + swz128_b(rl, kb * 16 + 8 + 2 * t4) - sW)) = p1;
      }
    }
    fence_proxy_async();
    named_sync(3 + w, 128);

    // 4 projections Q, K, V, G via wgmma.m64n128k32.f32.e4m3.e4m3!
    #pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      float acc[64];
      const uint32_t sWc = sW + c * 16384u;
      wg_fence();
      wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sXqw + 0u),  desc_k128(sWc + 0u),  0);
      wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sXqw + 32u), desc_k128(sWc + 32u), 1);
      wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sXqw + 64u), desc_k128(sWc + 64u), 1);
      wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sXqw + 96u), desc_k128(sWc + 96u), 1);
      wg_commit(); wg_wait<0>();
      if (c > 0) { if (Tt == 0) bulk_wait_read<0>(); named_sync(3 + w, 128); }
      const float* swc = sSw4 + c * 128;
      auto ochunk = [&](int c16_) { return sOutw + (c16_ >> 3) * 64u * 128u + (16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1)) * 128u + (((c16_ & 7) ^ ((16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1)) & 7)) << 4); };
      #pragma unroll
      for (int i2 = 0; i2 < 8; ++i2) {
        uint32_t pk[4];
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int j = i2 * 2 + e;
          const float2 sw = *reinterpret_cast<const float2*>(swc + j * 8 + 2 * t4);
          pk[e * 2 + 0] = pack_bf16x2(acc[j*4+0] * sxl * sw.x, acc[j*4+1] * sxl * sw.y);
          pk[e * 2 + 1] = pack_bf16x2(acc[j*4+2] * sxh * sw.x, acc[j*4+3] * sxh * sw.y);
        }
        stsm_x4(ochunk(2 * i2 + (lane >> 4)), pk[0], pk[1], pk[2], pk[3]);
      }
      fence_proxy_async();
      named_sync(3 + w, 128);
      if (Tt == 0 && r0_w < T) {
        const CUtensorMap* om = (c == 0) ? &qmap : ((c == 1) ? &kmap : ((c == 2) ? &vmap : &gmap));
        for (int kh = 0; kh < 2; ++kh)
          store_2d_el(om, sOutw + kh * 64u * 128u, kh * 64, r0_w);
        bulk_commit();
      }
    }
    if (Tt == 0 && r0_w < T) bulk_wait_read<0>();
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(st));
    if (++st == NX) { st = 0; ph ^= 1; }
  }
#else
  (void)L;(void)T;(void)ntiles;(void)eps;(void)inv_scale;
  (void)xmap;(void)wmap;(void)qmap;(void)kmap;(void)vmap;(void)gmap;
  (void)sw4;(void)wb_f32;(void)lnw;(void)lnb;(void)mask;(void)bias_out;(void)ln_stats_out;
#endif
}

// ============================================================================
// 2. F3: FP8 Output Projection ((sig(G+gb)*O) @ W_o -> Z_out (+ drop + res))
// ============================================================================
namespace fp8_f3 {
constexpr int BM = 128, NX = 2, THREADS = 384;
// sWo(16K) + NX*(2 chunks * (G+O) * 64*128*2 = 128K) + sUq(2*8K=16K) + sOut(2*16K=32K) + params(4K) = 196 KiB!
// Residual X is loaded via L2-cached __ldg (eliminates 64 KiB TMA SMEM!).
constexpr int kChunkBytes = 64 * kC * 2;           // 16,384 B
constexpr int kStageBytes = 2 * 2 * kChunkBytes;   // 65,536 B (2 chunks x {G, O})
constexpr int SMEM = 16384 + NX * kStageBytes + 2 * 64 * kC + 2 * 64 * kC * 2 + 4096;
static_assert(SMEM <= kMaxSmem, "fp8_f3 smem");
}  // namespace fp8_f3

template <bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(fp8_f3::THREADS, 1) ta_fp8_f3_wgmma(
    int L, int T, int ntiles,
    const __grid_constant__ CUtensorMap gmap,
    const __grid_constant__ CUtensorMap omap,
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap ymap,
    const bf* __restrict__ x_res_raw,
    const float* __restrict__ swo,
    const float* __restrict__ bo,
    const float* __restrict__ gb,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr,
    const uint8_t* __restrict__ mask) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  using namespace fp8_f3;
  extern __shared__ __align__(1024) uint8_t raw[];
  const uint32_t sW = sa(raw);
  const uint32_t sX = sW + 16384u;
  const uint32_t sUq = sX + NX * kStageBytes;
  const uint32_t sOut = sUq + 2u * 64u * kC;
  const uint32_t sPar = sOut + 2u * 64u * kC * 2u;
  const uint32_t bar0 = sPar + 2048u;
  float* sSwo = reinterpret_cast<float*>(raw + (sPar - sW));
  float* sBo = sSwo + 128;
  float* sGb = sBo + 128;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  if (tid < kC) { sSwo[tid] = __ldg(swo + tid); sBo[tid] = __ldg(bo + tid); sGb[tid] = __ldg(gb + tid); }
  if (tid == 0) {
    uint64_t* bars = reinterpret_cast<uint64_t*>(raw + (bar0 - sW));
    bar_init(bars, 1);
    for (int k = 0; k < NX; ++k) { bar_init(bars + 1 + k, 1); bar_init(bars + 1 + NX + k, 8); }
    bar_init_fence();
  }
  __syncthreads();
  auto xf = [&](int s) { return bar0 + 8u + 8u * s; };
  auto xe = [&](int s) { return bar0 + 8u + 8u * (NX + s); };
  if (wg == 0) {
    reg_dealloc<40>();
    if (tid == 0) {
      prefetch_map(&wmap); prefetch_map(&gmap); prefetch_map(&omap); prefetch_map(&ymap);
      expect_tx(bar0, 16384u);
      load_2d(&wmap, sW, bar0, 0, 0);
      int st = 0, ph = 0;
      for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
        wait_bar(xe(st), ph ^ 1);
        expect_tx(xf(st), kStageBytes);
        for (int k = 0; k < 2; ++k) {
          const int r0 = (2 * t + k) * 64;
          for (int kh = 0; kh < 2; ++kh) {
            const uint32_t goff = sX + st * kStageBytes + k * 2u * kChunkBytes + kh * 8192u;
            load_2d_ef(&gmap, goff, xf(st), kh * 64, r0);
            load_2d_ef(&omap, goff + kChunkBytes, xf(st), kh * 64, r0);
          }
        }
        if (++st == NX) { st = 0; ph ^= 1; }
      }
    }
    return;
  }
  reg_alloc<232>();
  const int w = wg - 1, Tt = tid - 128 * wg, wi = Tt >> 5, g8 = lane >> 2, t4 = lane & 3;
  const int rlo = wi * 16 + g8, rhi = rlo + 8;
  const int lrow = 16 * wi + (lane & 7) + 8 * ((lane >> 3) & 1), lcol8 = lane >> 4;
  const float inv_kr = (HAS_DROP && keep_u8 && kr_ptr) ? rcp_approx(__ldg(kr_ptr)) : 1.f;
  const uint32_t sUqw = sUq + w * 8192u;
  const uint32_t sOutw = sOut + w * 16384u;
  wait_bar(bar0, 0);
  int st = 0, ph = 0;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    const int cid = 2 * t + w, r0_w = cid * 64;
    const bool valid_w = (r0_w < T);
    wait_bar(xf(st), ph);
    const uint32_t gs = sX + st * kStageBytes + w * 2u * kChunkBytes;
    const uint32_t os = gs + kChunkBytes;
    auto chunk = [&](uint32_t b, int c16) { return b + (c16 >> 3) * 64u * 128u + lrow * 128u + (((c16 & 7) ^ (lrow & 7)) << 4); };
    float sxl = 0.f, sxh = 0.f;
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int rl = hr ? rhi : rlo, tk = r0_w + rl;
      const int ic = (tk < T) ? (tk / L) : 0, jc = (tk < T) ? (tk - ic * L) : 0;
      const bool live = valid_w && (tk < T) && ((!mask) || (mask[ic] != 0u && mask[jc] != 0u));
      float uv[32], am = 0.f;
      #pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t gg4[4], oo4[4];
        ldsm_x4(chunk(gs, 2 * kb + lcol8), gg4);
        ldsm_x4(chunk(os, 2 * kb + lcol8), oo4);
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int col = 16 * kb + 8 * hf + 2 * t4;
          const float2 gv = bf2f(hf ? (hr ? gg4[3] : gg4[2]) : (hr ? gg4[1] : gg4[0]));
          const float2 ov = bf2f(hf ? (hr ? oo4[3] : oo4[2]) : (hr ? oo4[1] : oo4[0]));
          const float2 gbv = *reinterpret_cast<const float2*>(sGb + col);
          const float u0 = live ? (sigmoid_f(gv.x + gbv.x) * ov.x) : 0.f;
          const float u1 = live ? (sigmoid_f(gv.y + gbv.y) * ov.y) : 0.f;
          uv[kb*4+hf*2+0] = u0; uv[kb*4+hf*2+1] = u1;
          am = fmaxf(am, fmaxf(fabsf(u0), fabsf(u1)));
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am);
      if (hr) sxh = safe_s(am); else sxl = safe_s(am);
      #pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        *reinterpret_cast<uint16_t*>(raw + (sUqw + swz128_b(rl, kb * 16 + 2 * t4) - sW)) =
            static_cast<uint16_t>(pack_e4m3x4(uv[kb*4+0]*inv, uv[kb*4+1]*inv, 0.f, 0.f) & 0xffffu);
        *reinterpret_cast<uint16_t*>(raw + (sUqw + swz128_b(rl, kb * 16 + 8 + 2 * t4) - sW)) =
            static_cast<uint16_t>(pack_e4m3x4(uv[kb*4+2]*inv, uv[kb*4+3]*inv, 0.f, 0.f) & 0xffffu);
      }
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    float acc[64];
    wg_fence();
    wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sUqw + 0u),  desc_k128(sW + 0u),  0);
    wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sUqw + 32u), desc_k128(sW + 32u), 1);
    wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sUqw + 64u), desc_k128(sW + 64u), 1);
    wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sUqw + 96u), desc_k128(sW + 96u), 1);
    wg_commit(); wg_wait<0>();
    const int tk_lo = r0_w + rlo, tk_hi = r0_w + rhi;
    const int ic_l = (tk_lo < T) ? (tk_lo / L) : 0, jc_l = (tk_lo < T) ? (tk_lo - ic_l * L) : 0;
    const int ic_h = (tk_hi < T) ? (tk_hi / L) : 0, jc_h = (tk_hi < T) ? (tk_hi - ic_h * L) : 0;
    const bool lv_l = valid_w && (tk_lo < T) && ((!mask) || (mask[ic_l] != 0u && mask[jc_l] != 0u));
    const bool lv_h = valid_w && (tk_hi < T) && ((!mask) || (mask[ic_h] != 0u && mask[jc_h] != 0u));
    auto ochunk = [&](int c16) { return sOutw + (c16 >> 3) * 64u * 128u + lrow * 128u + (((c16 & 7) ^ (lrow & 7)) << 4); };
    #pragma unroll
    for (int i2 = 0; i2 < 8; ++i2) {
      uint32_t pk[4];
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = i2 * 2 + e, col = j * 8 + 2 * t4;
        const float2 sw = *reinterpret_cast<const float2*>(sSwo + col);
        const float2 bv = *reinterpret_cast<const float2*>(sBo + col);
        float a0 = lv_l ? fmaf(acc[j*4+0], sxl * sw.x, bv.x) : 0.f;
        float a1 = lv_l ? fmaf(acc[j*4+1], sxl * sw.y, bv.y) : 0.f;
        float a2 = lv_h ? fmaf(acc[j*4+2], sxh * sw.x, bv.x) : 0.f;
        float a3 = lv_h ? fmaf(acc[j*4+3], sxh * sw.y, bv.y) : 0.f;
        if constexpr (HAS_DROP) {
          if (lv_l) { a0 *= keep_u8[jc_l * kC + col] ? inv_kr : 0.f; a1 *= keep_u8[jc_l * kC + col + 1] ? inv_kr : 0.f; }
          if (lv_h) { a2 *= keep_u8[jc_h * kC + col] ? inv_kr : 0.f; a3 *= keep_u8[jc_h * kC + col + 1] ? inv_kr : 0.f; }
        }
        uint32_t pkl = pack_bf16x2(a0, a1), pkh = pack_bf16x2(a2, a3);
        if constexpr (ADD_RES) {
          if (lv_l) pkl = add_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(x_res_raw + static_cast<int64_t>(tk_lo) * kC + col)), pkl);
          if (lv_h) pkh = add_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(x_res_raw + static_cast<int64_t>(tk_hi) * kC + col)), pkh);
        }
        pk[e * 2 + 0] = pkl; pk[e * 2 + 1] = pkh;
      }
      stsm_x4(ochunk(2 * i2 + lcol8), pk[0], pk[1], pk[2], pk[3]);
    }
    fence_proxy_async();
    named_sync(3 + w, 128);
    if (Tt == 0 && valid_w) {
      for (int kh = 0; kh < 2; ++kh) store_2d_el(&ymap, sOutw + kh * 64u * 128u, kh * 64, r0_w);
      bulk_commit(); bulk_wait_read<0>();
    }
    named_sync(3 + w, 128);
    if (lane == 0) arrive(xe(st));
    if (++st == NX) { st = 0; ph ^= 1; }
  }
#else
  (void)L;(void)T;(void)ntiles;(void)gmap;(void)omap;(void)wmap;(void)ymap;(void)x_res_raw;
  (void)swo;(void)bo;(void)gb;(void)keep_u8;(void)kr_ptr;(void)mask;
#endif
}

// ============================================================================
// 3. B3: FP8 Gate/Out Backward (dY -> dU = dY @ W_o^T -> dO, dG, delta)
// ============================================================================
template <bool ADD_RES, bool HAS_DROP, bool ADD_DZ>
__global__ void __launch_bounds__(256, 1) ta_fp8_b3_wgmma(
    int L, int T,
    const bf* __restrict__ dy, const bf* __restrict__ g_in, const bf* __restrict__ o_in,
    const uint8_t* __restrict__ wo_t_q, const float* __restrict__ swo_t, const float* __restrict__ gb,
    const uint8_t* __restrict__ mask, const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ d_o_out, bf* __restrict__ d_g_out, bf* __restrict__ seed_out, float* __restrict__ delta_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  // 2 WGs x 64 rows = 128 rows/CTA, wo_t_q = 16 KiB resident!
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sW = raw;                        // 16 KiB
  uint8_t* sY = sW + 16384;                 // 2 x 8 KiB = 16 KiB
  float* sSwo = reinterpret_cast<float*>(sY + 16384);
  float* sGb = sSwo + 128;
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g8 = lane >> 2, t4 = lane & 3;
  const uint4* wg4 = reinterpret_cast<const uint4*>(wo_t_q);
  for (int idx = tid; idx < 128 * 8; idx += 256) {
    const uint32_t off = swz128_b(idx >> 3, (idx & 7) << 4);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa(sW + off)), "l"(wg4 + idx) : "memory");
  }
  if (tid < kC) { sSwo[tid] = __ldg(swo_t + tid); sGb[tid] = __ldg(gb + tid); }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
  fence_proxy_async(); __syncthreads();

  const int r0_w = blockIdx.x * 128 + wg * 64;
  if (r0_w >= T) return;
  const int rlo = w_in * 16 + g8, rhi = rlo + 8;
  const float inv_kr = (HAS_DROP && keep_u8 && kr_ptr) ? rcp_approx(__ldg(kr_ptr)) : 1.f;
  uint8_t* sYw = sY + wg * 8192;
  float syl = 0.f, syh = 0.f;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rl = hr ? rhi : rlo, tk = r0_w + rl;
    const int ic = (tk < T) ? (tk / L) : 0, jc = (tk < T) ? (tk - ic * L) : 0;
    const bool lv = (tk < T) && ((!mask) || (mask[ic] != 0u && mask[jc] != 0u));
    float yv[32], am = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t4;
      const uint4 yy = lv ? __ldg(reinterpret_cast<const uint4*>(dy + static_cast<int64_t>(tk) * kC) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t py[4] = {yy.x, yy.y, yy.z, yy.w};
      uint4 sd = make_uint4(0u,0u,0u,0u);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 f = bf2f(py[p]);
        float a0 = lv ? f.x : 0.f, a1 = lv ? f.y : 0.f;
        if constexpr (ADD_RES) {
          if (p == 0) sd.x = pack_bf16x2(a0, a1);
          else if (p == 1) sd.y = pack_bf16x2(a0, a1);
          else if (p == 2) sd.z = pack_bf16x2(a0, a1);
          else sd.w = pack_bf16x2(a0, a1);
        }
        if constexpr (HAS_DROP) {
          const int col = c8 * 8 + p * 2;
          if (lv) { a0 *= keep_u8[jc * kC + col] ? inv_kr : 0.f; a1 *= keep_u8[jc * kC + col + 1] ? inv_kr : 0.f; }
        }
        yv[u*8+p*2+0] = a0; yv[u*8+p*2+1] = a1;
        am = fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
      }
      if constexpr (ADD_RES) {
        if (seed_out != nullptr && tk < T) {
          if constexpr (ADD_DZ) {
            const uint4 pv = *reinterpret_cast<const uint4*>(seed_out + static_cast<int64_t>(tk) * kC + c8 * 8);
            sd.x = add_bf16x2(pv.x, sd.x); sd.y = add_bf16x2(pv.y, sd.y);
            sd.z = add_bf16x2(pv.z, sd.z); sd.w = add_bf16x2(pv.w, sd.w);
          }
          *reinterpret_cast<uint4*>(seed_out + static_cast<int64_t>(tk) * kC + c8 * 8) = sd;
        }
      }
    }
    am = quad_max(am);
    const float inv = safe_inv_s(am);
    if (hr) syh = safe_s(am); else syl = safe_s(am);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t4;
      *reinterpret_cast<uint2*>(sYw + swz128_b(rl, c8 * 8)) = make_uint2(
          pack_e4m3x4(yv[u*8+0]*inv, yv[u*8+1]*inv, yv[u*8+2]*inv, yv[u*8+3]*inv),
          pack_e4m3x4(yv[u*8+4]*inv, yv[u*8+5]*inv, yv[u*8+6]*inv, yv[u*8+7]*inv));
    }
  }
  fence_proxy_async();
  named_sync(3 + wg, 128);
  float du[64];
  const uint32_t sYb = sa(sYw), sWb = sa(sW);
  wg_fence();
  wgmma_m64n128k32_ss_e4m3(du, desc_k128(sYb + 0u),  desc_k128(sWb + 0u),  0);
  wgmma_m64n128k32_ss_e4m3(du, desc_k128(sYb + 32u), desc_k128(sWb + 32u), 1);
  wgmma_m64n128k32_ss_e4m3(du, desc_k128(sYb + 64u), desc_k128(sWb + 64u), 1);
  wgmma_m64n128k32_ss_e4m3(du, desc_k128(sYb + 96u), desc_k128(sWb + 96u), 1);
  wg_commit(); wg_wait<0>();

  const int tk_lo = r0_w + rlo, tk_hi = r0_w + rhi;
  const int ic_l = (tk_lo < T) ? (tk_lo / L) : 0, jc_l = (tk_lo < T) ? (tk_lo - ic_l * L) : 0;
  const int ic_h = (tk_hi < T) ? (tk_hi / L) : 0, jc_h = (tk_hi < T) ? (tk_hi - ic_h * L) : 0;
  const bool lv_l = (tk_lo < T) && ((!mask) || (mask[ic_l] != 0u && mask[jc_l] != 0u));
  const bool lv_h = (tk_hi < T) && ((!mask) || (mask[ic_h] != 0u && mask[jc_h] != 0u));
  float dl[2][4] = {};
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int col = j * 8 + 2 * t4;
    const float2 sw = *reinterpret_cast<const float2*>(sSwo + col);
    const float2 gbv = *reinterpret_cast<const float2*>(sGb + col);
    const uint32_t gl_ = lv_l ? __ldg(reinterpret_cast<const uint32_t*>(g_in + static_cast<int64_t>(tk_lo) * kC + col)) : 0u;
    const uint32_t ol_ = lv_l ? __ldg(reinterpret_cast<const uint32_t*>(o_in + static_cast<int64_t>(tk_lo) * kC + col)) : 0u;
    const uint32_t gh_ = lv_h ? __ldg(reinterpret_cast<const uint32_t*>(g_in + static_cast<int64_t>(tk_hi) * kC + col)) : 0u;
    const uint32_t oh_ = lv_h ? __ldg(reinterpret_cast<const uint32_t*>(o_in + static_cast<int64_t>(tk_hi) * kC + col)) : 0u;
    const float2 gfl = bf2f(gl_), ofl = bf2f(ol_), gfh = bf2f(gh_), ofh = bf2f(oh_);
    const float s0l = sigmoid_f(gfl.x + gbv.x), s1l = sigmoid_f(gfl.y + gbv.y);
    const float s0h = sigmoid_f(gfh.x + gbv.x), s1h = sigmoid_f(gfh.y + gbv.y);
    const float u0l = du[j*4+0] * syl * sw.x, u1l = du[j*4+1] * syl * sw.y;
    const float u0h = du[j*4+2] * syh * sw.x, u1h = du[j*4+3] * syh * sw.y;
    const float do0l = lv_l ? u0l * s0l : 0.f, do1l = lv_l ? u1l * s1l : 0.f;
    const float do0h = lv_h ? u0h * s0h : 0.f, do1h = lv_h ? u1h * s1h : 0.f;
    if (tk_lo < T) {
      *reinterpret_cast<uint32_t*>(d_o_out + static_cast<int64_t>(tk_lo) * kC + col) = pack_bf16x2(do0l, do1l);
      *reinterpret_cast<uint32_t*>(d_g_out + static_cast<int64_t>(tk_lo) * kC + col) =
          pack_bf16x2(lv_l ? u0l * ofl.x * s0l * (1.f - s0l) : 0.f, lv_l ? u1l * ofl.y * s1l * (1.f - s1l) : 0.f);
    }
    if (tk_hi < T) {
      *reinterpret_cast<uint32_t*>(d_o_out + static_cast<int64_t>(tk_hi) * kC + col) = pack_bf16x2(do0h, do1h);
      *reinterpret_cast<uint32_t*>(d_g_out + static_cast<int64_t>(tk_hi) * kC + col) =
          pack_bf16x2(lv_h ? u0h * ofh.x * s0h * (1.f - s0h) : 0.f, lv_h ? u1h * ofh.y * s1h * (1.f - s1h) : 0.f);
    }
    dl[0][j >> 2] = fmaf(do0l, ofl.x, fmaf(do1l, ofl.y, dl[0][j >> 2]));
    dl[1][j >> 2] = fmaf(do0h, ofh.x, fmaf(do1h, ofh.y, dl[1][j >> 2]));
  }
  #pragma unroll
  for (int hf = 0; hf < 2; ++hf)
    #pragma unroll
    for (int h = 0; h < 4; ++h) dl[hf][h] = quad_sum(dl[hf][h]);
  if (t4 == 0 && delta_out) {
    if (tk_lo < T) for (int h = 0; h < 4; ++h) delta_out[(static_cast<int64_t>(ic_l) * kNH + h) * L + jc_l] = dl[0][h];
    if (tk_hi < T) for (int h = 0; h < 4; ++h) delta_out[(static_cast<int64_t>(ic_h) * kNH + h) * L + jc_h] = dl[1][h];
  }
#else
  (void)L;(void)T;(void)dy;(void)g_in;(void)o_in;(void)wo_t_q;(void)swo_t;(void)gb;
  (void)mask;(void)keep_u8;(void)kr_ptr;(void)d_o_out;(void)d_g_out;(void)seed_out;(void)delta_out;
#endif
}

// ============================================================================
// 4. B1: FP8 Head Backward ((dQ,dK,dV,dG) @ W_qkvg^T + dB @ W_b^T -> LN bwd -> dZ)
// ============================================================================
__global__ void __launch_bounds__(256, 1) ta_fp8_b1_wgmma(
    int L, int T,
    const bf* __restrict__ dq_in, const bf* __restrict__ dk_in,
    const bf* __restrict__ dv_in, const bf* __restrict__ dg_in,
    const bf* __restrict__ x_in, const bf* __restrict__ seed_in,
    const float* __restrict__ db_in, const float2* __restrict__ ln_stats,
    const uint8_t* __restrict__ w4_t_q, const float* __restrict__ sw4_t,
    const float* __restrict__ wb_f32, const float* __restrict__ lnw,
    const uint8_t* __restrict__ mask, bf* __restrict__ dz_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  // sW4t(64K) + 2 WGs x sRq(8K) = 80 KiB (2 CTAs/SM potential!)
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sW = raw;                        // 64 KiB
  uint8_t* sR = sW + 65536;                 // 2 x 8 KiB = 16 KiB
  float* sSw4t = reinterpret_cast<float*>(sR + 16384); // 2 KiB
  float* sWb = sSw4t + 512;                 // 2 KiB
  float* sLnw = sWb + 512;                  // 512 B
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g8 = lane >> 2, t4 = lane & 3;
  const uint4* wg4 = reinterpret_cast<const uint4*>(w4_t_q);
  for (int idx = tid; idx < 512 * 8; idx += 256)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa(sW + swz128_b(idx >> 3, (idx & 7) << 4))), "l"(wg4 + idx) : "memory");
  for (int i = tid; i < 512; i += 256) { sSw4t[i] = __ldg(sw4_t + i); sWb[i] = __ldg(wb_f32 + i); }
  if (tid < kC) sLnw[tid] = __ldg(lnw + tid);
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
  fence_proxy_async(); __syncthreads();

  const int r0_w = blockIdx.x * 128 + wg * 64;
  if (r0_w >= T) return;
  const int rlo = w_in * 16 + g8, rhi = rlo + 8;
  const int tk_lo = r0_w + rlo, tk_hi = r0_w + rhi;
  const int ic_l = (tk_lo < T) ? (tk_lo / L) : 0, jc_l = (tk_lo < T) ? (tk_lo - ic_l * L) : 0;
  const int ic_h = (tk_hi < T) ? (tk_hi / L) : 0, jc_h = (tk_hi < T) ? (tk_hi - ic_h * L) : 0;
  const bool lv_l = (tk_lo < T) && ((!mask) || (mask[ic_l] != 0u && mask[jc_l] != 0u));
  const bool lv_h = (tk_hi < T) && ((!mask) || (mask[ic_h] != 0u && mask[jc_h] != 0u));
  uint8_t* sRw = sR + wg * 8192;
  float dxn[2][32] = {};
  #pragma unroll 1
  for (int c = 0; c < 4; ++c) {
    const bf* src_c = (c == 0) ? dq_in : ((c == 1) ? dk_in : ((c == 2) ? dv_in : dg_in));
    float srl = 0.f, srh = 0.f;
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int rl = hr ? rhi : rlo, tk = hr ? tk_hi : tk_lo;
      const bool lv = hr ? lv_h : lv_l;
      float rv[32], am = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t4;
        const uint4 qq = lv ? __ldg(reinterpret_cast<const uint4*>(src_c + static_cast<int64_t>(tk) * kC) + c8) : make_uint4(0u,0u,0u,0u);
        const uint32_t pq[4] = {qq.x, qq.y, qq.z, qq.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 f = bf2f(pq[p]);
          rv[u*8+p*2+0] = f.x; rv[u*8+p*2+1] = f.y;
          am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am);
      if (hr) srh = safe_s(am); else srl = safe_s(am);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t4;
        *reinterpret_cast<uint2*>(sRw + swz128_b(rl, c8 * 8)) = make_uint2(
            pack_e4m3x4(rv[u*8+0]*inv, rv[u*8+1]*inv, rv[u*8+2]*inv, rv[u*8+3]*inv),
            pack_e4m3x4(rv[u*8+4]*inv, rv[u*8+5]*inv, rv[u*8+6]*inv, rv[u*8+7]*inv));
      }
    }
    fence_proxy_async();
    named_sync(3 + wg, 128);
    float acc[64];
    const uint32_t sRb = sa(sRw), sWc = sa(sW + c * 16384);
    wg_fence();
    wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sRb + 0u),  desc_k128(sWc + 0u),  0);
    wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sRb + 32u), desc_k128(sWc + 32u), 1);
    wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sRb + 64u), desc_k128(sWc + 64u), 1);
    wgmma_m64n128k32_ss_e4m3(acc, desc_k128(sRb + 96u), desc_k128(sWc + 96u), 1);
    wg_commit(); wg_wait<0>();
    const float* swc = sSw4t + c * 128;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float2 sw = *reinterpret_cast<const float2*>(swc + j * 8 + 2 * t4);
      dxn[0][j*2+0] = fmaf(acc[j*4+0], srl * sw.x, dxn[0][j*2+0]);
      dxn[0][j*2+1] = fmaf(acc[j*4+1], srl * sw.y, dxn[0][j*2+1]);
      dxn[1][j*2+0] = fmaf(acc[j*4+2], srh * sw.x, dxn[1][j*2+0]);
      dxn[1][j*2+1] = fmaf(acc[j*4+3], srh * sw.y, dxn[1][j*2+1]);
    }
    named_sync(3 + wg, 128);
  }
  // Exact FP32 dB @ W_b^T + LN backward (split dxn_lo / dxn_hi via sRw -> 0 B stack/spills!)
  named_sync(3 + wg, 128);
  float* sDxn = reinterpret_cast<float*>(sRw);  // 8 KiB = 128 thr * 16 floats (spill hi row here!)
  #pragma unroll
  for (int j = 0; j < 16; ++j) sDxn[ltid * 16 + j] = dxn[1][j * 2 + 0];
  {
    const int tk = tk_lo;
    float dbv[4] = {};
    float2 st = make_float2(0.f, 0.f);
    float sa_ = 0.f, sb_ = 0.f;
    if (lv_l) {
      if (db_in) for (int h = 0; h < 4; ++h) dbv[h] = __ldg(db_in + (static_cast<int64_t>(h) * L + ic_l) * L + jc_l);
      st = __ldg(ln_stats + tk);
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int col = j * 8 + 2 * t4;
        const float2 fx = bf2f(__ldg(reinterpret_cast<const uint32_t*>(x_in + static_cast<int64_t>(tk) * kC + col)));
        const float2 gm = *reinterpret_cast<const float2*>(sLnw + col);
        float g0 = dxn[0][j*2+0], g1 = dxn[0][j*2+1];
        if (db_in) for (int h = 0; h < 4; ++h) { const float2 wb = *reinterpret_cast<const float2*>(sWb + h * kC + col); g0 = fmaf(dbv[h], wb.x, g0); g1 = fmaf(dbv[h], wb.y, g1); }
        const float x0 = (fx.x - st.x) * st.y, x1 = (fx.y - st.x) * st.y;
        const float q0 = gm.x * g0, q1 = gm.y * g1;
        sa_ += q0 + q1; sb_ = fmaf(q0, x0, fmaf(q1, x1, sb_));
      }
    }
    sa_ = quad_sum(sa_) * kInvC; sb_ = quad_sum(sb_) * kInvC;
    if (tk < T) {
      if (!lv_l) {
        #pragma unroll
        for (int j = 0; j < 16; ++j)
          *reinterpret_cast<uint32_t*>(dz_out + static_cast<int64_t>(tk) * kC + j * 8 + 2 * t4) = 0u;
      } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int col = j * 8 + 2 * t4;
          const float2 fx = bf2f(__ldg(reinterpret_cast<const uint32_t*>(x_in + static_cast<int64_t>(tk) * kC + col)));
          const float2 gm = *reinterpret_cast<const float2*>(sLnw + col);
          float g0 = dxn[0][j*2+0], g1 = dxn[0][j*2+1];
          if (db_in) for (int h = 0; h < 4; ++h) { const float2 wb = *reinterpret_cast<const float2*>(sWb + h * kC + col); g0 = fmaf(dbv[h], wb.x, g0); g1 = fmaf(dbv[h], wb.y, g1); }
          const float x0 = (fx.x - st.x) * st.y, x1 = (fx.y - st.x) * st.y;
          uint32_t pk = pack_bf16x2(st.y * (gm.x * g0 - sa_ - x0 * sb_), st.y * (gm.y * g1 - sa_ - x1 * sb_));
          if (seed_in) pk = add_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(seed_in + static_cast<int64_t>(tk) * kC + col)), pk);
          *reinterpret_cast<uint32_t*>(dz_out + static_cast<int64_t>(tk) * kC + col) = pk;
        }
      }
    }
  }
  {
    const int tk = tk_hi;
    float dbv[4] = {};
    float2 st = make_float2(0.f, 0.f);
    float sa_ = 0.f, sb_ = 0.f;
    if (lv_h) {
      if (db_in) for (int h = 0; h < 4; ++h) dbv[h] = __ldg(db_in + (static_cast<int64_t>(h) * L + ic_h) * L + jc_h);
      st = __ldg(ln_stats + tk);
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int col = j * 8 + 2 * t4;
        const float2 fx = bf2f(__ldg(reinterpret_cast<const uint32_t*>(x_in + static_cast<int64_t>(tk) * kC + col)));
        const float2 gm = *reinterpret_cast<const float2*>(sLnw + col);
        float g0 = sDxn[ltid * 16 + j], g1 = dxn[1][j*2+1];
        if (db_in) for (int h = 0; h < 4; ++h) { const float2 wb = *reinterpret_cast<const float2*>(sWb + h * kC + col); g0 = fmaf(dbv[h], wb.x, g0); g1 = fmaf(dbv[h], wb.y, g1); }
        const float x0 = (fx.x - st.x) * st.y, x1 = (fx.y - st.x) * st.y;
        const float q0 = gm.x * g0, q1 = gm.y * g1;
        sa_ += q0 + q1; sb_ = fmaf(q0, x0, fmaf(q1, x1, sb_));
      }
    }
    sa_ = quad_sum(sa_) * kInvC; sb_ = quad_sum(sb_) * kInvC;
    if (tk < T) {
      if (!lv_h) {
        #pragma unroll
        for (int j = 0; j < 16; ++j)
          *reinterpret_cast<uint32_t*>(dz_out + static_cast<int64_t>(tk) * kC + j * 8 + 2 * t4) = 0u;
      } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int col = j * 8 + 2 * t4;
          const float2 fx = bf2f(__ldg(reinterpret_cast<const uint32_t*>(x_in + static_cast<int64_t>(tk) * kC + col)));
          const float2 gm = *reinterpret_cast<const float2*>(sLnw + col);
          float g0 = sDxn[ltid * 16 + j], g1 = dxn[1][j*2+1];
          if (db_in) for (int h = 0; h < 4; ++h) { const float2 wb = *reinterpret_cast<const float2*>(sWb + h * kC + col); g0 = fmaf(dbv[h], wb.x, g0); g1 = fmaf(dbv[h], wb.y, g1); }
          const float x0 = (fx.x - st.x) * st.y, x1 = (fx.y - st.x) * st.y;
          uint32_t pk = pack_bf16x2(st.y * (gm.x * g0 - sa_ - x0 * sb_), st.y * (gm.y * g1 - sa_ - x1 * sb_));
          if (seed_in) pk = add_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(seed_in + static_cast<int64_t>(tk) * kC + col)), pk);
          *reinterpret_cast<uint32_t*>(dz_out + static_cast<int64_t>(tk) * kC + col) = pk;
        }
      }
    }
  }
#else
  (void)L;(void)T;(void)dq_in;(void)dk_in;(void)dv_in;(void)dg_in;(void)x_in;(void)seed_in;
  (void)db_in;(void)ln_stats;(void)w4_t_q;(void)sw4_t;(void)wb_f32;(void)lnw;(void)mask;(void)dz_out;
#endif
}

// ============================================================================
// 5. Prototype 4: Per-Row-Scaled E4M3 + FP16-Scale 8-Bit Activation Tape Codec
//    130 B/row vs 256 B/row BF16 = 1.969x smaller VRAM & HBM3 bandwidth!
// ============================================================================
__global__ void __launch_bounds__(256) tape_pack_e4m3_f16s_kernel(
    const bf* __restrict__ src, uint8_t* __restrict__ dst_q, __half* __restrict__ dst_s, int64_t n_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (row >= n_rows) return;
  const uint2 p = *reinterpret_cast<const uint2*>(src + row * kC + lane * 4);
  const float2 f0 = bf2f(p.x), f1 = bf2f(p.y);
  const float am = warp_max(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
  const float inv = safe_inv_s(am);
  if (lane == 0) dst_s[row] = __float2half_rn(safe_s(am));
  *reinterpret_cast<uint32_t*>(dst_q + row * kC + lane * 4) =
      pack_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
#else
  (void)src;(void)dst_q;(void)dst_s;(void)n_rows;
#endif
}

__global__ void __launch_bounds__(256) tape_unpack_e4m3_f16s_kernel(
    const uint8_t* __restrict__ src_q, const __half* __restrict__ src_s, bf* __restrict__ dst, int64_t n_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (row >= n_rows) return;
  const float sc = __half2float(__ldg(src_s + row));
  const uint32_t q4 = *reinterpret_cast<const uint32_t*>(src_q + row * kC + lane * 4);
  const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(q4 & 0xffffu));
  const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(q4 >> 16));
  *reinterpret_cast<uint2*>(dst + row * kC + lane * 4) =
      make_uint2(pack_bf16x2(f0.x * sc, f0.y * sc), pack_bf16x2(f1.x * sc, f1.y * sc));
#else
  (void)src_q;(void)src_s;(void)dst;(void)n_rows;
#endif
}

// Per-Row-Scaled E4M3 + FP32-Scale 8-Bit Activation Tape Codec (132 B/row vs 256 B/row BF16)
// Safe across the entire finite normal BF16 range without FP16 scale underflow/overflow.
__global__ void __launch_bounds__(256) tape_pack_e4m3_f32s_kernel(
    const bf* __restrict__ src, uint8_t* __restrict__ dst_q, float* __restrict__ dst_s, int64_t n_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (row >= n_rows) return;
  const uint2 p = *reinterpret_cast<const uint2*>(src + row * kC + lane * 4);
  const float2 f0 = bf2f(p.x), f1 = bf2f(p.y);
  const float am = warp_max(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
  constexpr float kMinF32Scale = 7.52316384526264e-37f;  // 2^-120: keeps FLT_MIN (2^-126) normal in e4m3 & BF16
  const bool valid_am = (am > 0.0f) && isfinite(am);
  const float raw_sc = am * (1.0f / kQMax);
  const bool clamp_lo = valid_am && (raw_sc < kMinF32Scale);
  const float sc = valid_am ? (clamp_lo ? kMinF32Scale : raw_sc) : 0.0f;
  const float inv = valid_am ? (clamp_lo ? __uint_as_float(0x7b800000u) : (1.0f / raw_sc)) : 0.0f;
  if (lane == 0) dst_s[row] = sc;
  *reinterpret_cast<uint32_t*>(dst_q + row * kC + lane * 4) =
      pack_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
#else
  (void)src;(void)dst_q;(void)dst_s;(void)n_rows;
#endif
}

__global__ void __launch_bounds__(256) tape_unpack_e4m3_f32s_kernel(
    const uint8_t* __restrict__ src_q, const float* __restrict__ src_s, bf* __restrict__ dst, int64_t n_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  if (row >= n_rows) return;
  const float sc = __ldg(src_s + row);
  const uint32_t q4 = *reinterpret_cast<const uint32_t*>(src_q + row * kC + lane * 4);
  const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(q4 & 0xffffu));
  const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(q4 >> 16));
  *reinterpret_cast<uint2*>(dst + row * kC + lane * 4) =
      make_uint2(pack_bf16x2(f0.x * sc, f0.y * sc), pack_bf16x2(f1.x * sc, f1.y * sc));
#else
  (void)src_q;(void)src_s;(void)dst;(void)n_rows;
#endif
}

}  // namespace tc2_w7_ta_fp8_proj_sm90a
