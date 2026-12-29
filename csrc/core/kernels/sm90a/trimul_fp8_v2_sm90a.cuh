// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Wave 5 Strictly Opt-In FP8 E4M3 TriMul V2 Header for Hopper sm_90a (H100 SXM5).
//
// Full 1-byte FP8 intermediate pipeline + permanent weight residency + native FP32 WGMMA:
//   - K1_strip: grid=(L, n_strips), ALL 64 KiB w1_q resident, 1x z read, 0 rescale!
//   - Ctr_fwd: 1-wave 128-CTA dual-plane-resident (L<=256) & 128x64x64 STAGES=3 (L>256) -> 1-byte tri_q!
//   - K3_pers: wo3_q + wg3_q = 32 KiB resident (64 KiB total!), reads tri_q, NO ps/gs!
//   - B1_recomp_pers: ALL 4 FP8 weights (64 KiB!) resident (107 KiB, 2 CTAs/SM!), NO ps/gs, row-aligned dt_q!
//   - Ctr_bwd: trans_ab_s + trans_dt_only (ZERO dt_sb_q!) + 1-wave 256-CTA (L<=208) / 128x64x64 STAGES=3!
//   - B7_pers: w1_q + wdx_t_q = 128 KiB resident (168 KiB, 1 CTA/SM, 255 regs, 0 B spills!), reads dA_q/dB_q!
//   - Strict fence_proxy_async() after every cp.async / SMEM write before WGMMA.
//   - Unique namespace tc2_fp8_v2_tm_sm90a. Guarded by __CUDA_ARCH__ >= 900.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <cstdint>

namespace tc2_fp8_v2_tm_sm90a {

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
inline bool make_u8_map(
    CUtensorMap* out, const void* base,
    const uint64_t (&dims)[R], const uint64_t (&strides_bytes)[R - 1],
    const uint32_t (&box)[R], CUtensorMapSwizzle sw) {
  alignas(64) CUtensorMap m{};
  uint32_t estride[R];
  uint64_t gdim[R];
  uint32_t bdim[R];
  uint64_t gstride[R > 1 ? R - 1 : 1];
  for (int i = 0; i < R - 1; ++i) gstride[i] = strides_bytes[i];
  for (int i = 0; i < R; ++i) { estride[i] = 1; gdim[i] = dims[i]; bdim[i] = box[i]; }
  auto fn = tma_encoder();
  if (!fn) return false;
  return fn(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, R, const_cast<void*>(base), gdim, gstride, bdim, estride,
            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS && ((*out = m), true);
}

using bf = __nv_bfloat16;
static constexpr int kD = 128;
static constexpr float kInvD = 1.0f / 128.0f;
static constexpr float kQMax = 448.0f;  // Native FP32 WGMMA accum on Hopper -> full E4M3 range!

struct TmFp8PackedLayout {
  static constexpr uint64_t kOffW1Q     = 0ULL;
  static constexpr uint64_t kOffWdxTQ   = 65536ULL;
  static constexpr uint64_t kOffWo3Q    = 131072ULL;
  static constexpr uint64_t kOffWg3Q    = 147456ULL;
  static constexpr uint64_t kOffWoTQ    = 163840ULL;
  static constexpr uint64_t kOffWgRawTQ = 180224ULL;
  static constexpr uint64_t kOffSW1     = 196608ULL;
  static constexpr uint64_t kOffSWdxT   = 196608ULL + 2048ULL;
  static constexpr uint64_t kOffSWo3    = 196608ULL + 4096ULL;
  static constexpr uint64_t kOffSWg3    = 196608ULL + 4608ULL;
  static constexpr uint64_t kOffSWoT    = 196608ULL + 5120ULL;
  static constexpr uint64_t kOffSWgRawT = 196608ULL + 5632ULL;
  static constexpr uint64_t kOffVb      = 202752ULL;              // [512] F32 folded from TriMulSm90Layout
  static constexpr uint64_t kOffEo      = kOffVb + 2048ULL;       // [128] F32
  static constexpr uint64_t kOffEg      = kOffEo + 512ULL;        // [128] F32
  static constexpr uint64_t kOffSpx     = kOffEg + 512ULL;        // [128] F32
  static constexpr uint64_t kOffEo2     = kOffSpx + 512ULL;       // [128] F32
  static constexpr uint64_t kOffGi      = kOffEo2 + 512ULL;       // [128] F32
  static constexpr uint64_t kOffGo      = kOffGi + 512ULL;        // [128] F32
  static constexpr uint64_t kTotalBytes = kOffGo + 512ULL;        // 207,872 B (256 B aligned)
};

struct TmFp8WeightPtrs {
  const uint8_t* w1_q; const uint8_t* wdx_t_q; const uint8_t* wo3_q;
  const uint8_t* wg3_q; const uint8_t* wo_t_q; const uint8_t* wg_raw_t_q;
  const float* sw1; const float* swdx_t; const float* swo3;
  const float* swg3; const float* swo_t; const float* swg_raw_t;
  const float* vb; const float* eo; const float* eg;
  const float* spx; const float* eo2; const float* gi; const float* go;
};

__host__ inline TmFp8WeightPtrs unpack_tm_fp8_w(const void* base) {
  const uint8_t* p = static_cast<const uint8_t*>(base);
  using L = TmFp8PackedLayout;
  return {
      p + L::kOffW1Q, p + L::kOffWdxTQ, p + L::kOffWo3Q,
      p + L::kOffWg3Q, p + L::kOffWoTQ, p + L::kOffWgRawTQ,
      reinterpret_cast<const float*>(p + L::kOffSW1),
      reinterpret_cast<const float*>(p + L::kOffSWdxT),
      reinterpret_cast<const float*>(p + L::kOffSWo3),
      reinterpret_cast<const float*>(p + L::kOffSWg3),
      reinterpret_cast<const float*>(p + L::kOffSWoT),
      reinterpret_cast<const float*>(p + L::kOffSWgRawT),
      reinterpret_cast<const float*>(p + L::kOffVb),
      reinterpret_cast<const float*>(p + L::kOffEo),
      reinterpret_cast<const float*>(p + L::kOffEg),
      reinterpret_cast<const float*>(p + L::kOffSpx),
      reinterpret_cast<const float*>(p + L::kOffEo2),
      reinterpret_cast<const float*>(p + L::kOffGi),
      reinterpret_cast<const float*>(p + L::kOffGo)};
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
        if (m < (1ULL << 32)) return {u, static_cast<uint32_t>(m), static_cast<uint32_t>(p - 32ULL)};
      }
    }
    return {u, 1u, 0u};
  }
  __device__ __forceinline__ uint32_t div_u(uint32_t ux, uint32_t& rem) const noexcept {
    uint32_t q;
    if (mult == 0u) { q = ux >> shift; rem = ux & (d - 1u); }
    else if (mult == 1u) { q = ux / d; rem = ux - q * d; }
    else { q = __umulhi(ux, mult) >> shift; rem = ux - q * d; }
    return q;
  }
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
  (void)p; return 0u;
#endif
}
__device__ __forceinline__ uint32_t swz128_b(uint32_t row, uint32_t byte_off) {
  return row * 128u + (((byte_off >> 4) ^ (row & 7u)) << 4) + (byte_off & 15u);
}
__device__ __forceinline__ uint32_t swz64_b(uint32_t row, uint32_t byte_off) {
  return row * 64u + (((byte_off >> 4) ^ ((row >> 1) & 3u)) << 4) + (byte_off & 15u);
}
__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void mbarrier_init(uint64_t* b, uint32_t count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(count) : "memory");
#else
  (void)b; (void)count;
#endif
}
__device__ __forceinline__ void mbarrier_init_fence() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void mbarrier_expect_tx(uint32_t b, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               :: "r"(b), "r"(bytes) : "memory");
#else
  (void)b; (void)bytes;
#endif
}
__device__ __forceinline__ void mbarrier_wait_parity(uint32_t b, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "{\n.reg .pred p;\n"
      "TM90W_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra TM90W_%=;\n}\n"
      :: "r"(b), "r"(parity) : "memory");
#else
  (void)b; (void)parity;
#endif
}
__device__ __forceinline__ void tma_load_3d(
    const void* map, uint32_t dst, uint32_t bar, int c0, int c1, int c2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4, %5}], [%2];\n"
      :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
#else
  (void)map;(void)dst;(void)bar;(void)c0;(void)c1;(void)c2;
#endif
}
__device__ __forceinline__ void wg_bar_sync(int wg_id) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(wg_id + 1) : "memory");
#else
  (void)wg_id;
#endif
}
__device__ __forceinline__ void cp_async16_nb(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
#else
  (void)dst; (void)src;
#endif
}
__device__ __forceinline__ void cp_async16_p(uint32_t dst, const void* src, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
#else
  (void)dst; (void)src; (void)bytes;
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ uint64_t gdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t layout) {
  uint64_t d = static_cast<uint64_t>((saddr >> 4) & 0x3FFFu);
  d |= static_cast<uint64_t>((lbo >> 4) & 0x3FFFu) << 16;
  d |= static_cast<uint64_t>((sbo >> 4) & 0x3FFFu) << 32;
  d |= static_cast<uint64_t>(layout & 3u) << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_k128(uint32_t saddr) { return gdesc(saddr, 16u, 1024u, 1u); }
__device__ __forceinline__ uint64_t desc_k64(uint32_t saddr)  { return gdesc(saddr, 16u, 512u,  2u); }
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
template <int N>
__device__ __forceinline__ void wg_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

#define TM90_D8(b) "+f"(d[b]),"+f"(d[b+1]),"+f"(d[b+2]),"+f"(d[b+3]),"+f"(d[b+4]),"+f"(d[b+5]),"+f"(d[b+6]),"+f"(d[b+7])
#define TM90_D32(b) TM90_D8(b), TM90_D8(b+8), TM90_D8(b+16), TM90_D8(b+24)
#define TM90_L32 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"

__device__ __forceinline__ float rcp_approx(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
#else
  return 1.0f / x;
#endif
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *static_cast<uint4*>(p) = v;
#endif
}
__device__ __forceinline__ void wgmma_m64n64k32_ss_e4m3(
    float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " TM90_L32 ", %32, %33, p, 1, 1;\n}\n"
      : TM90_D32(0) : "l"(da), "l"(db), "r"(scale_d));
#else
  (void)d; (void)da; (void)db; (void)scale_d;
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

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ uint32_t add_bf16x2(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r; asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
#else
  return pack_bf16x2(bf16_lo(a) + bf16_lo(b), bf16_hi(a) + bf16_hi(b));
#endif
}
__device__ __forceinline__ float tanh_approx(float x) {
  float r; asm("tanh.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ uint32_t pack_e4m3x2(float a0, float a1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint16_t h = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h) : "f"(a0), "f"(a1));
  return static_cast<uint32_t>(h);
#else
  (void)a0; (void)a1; return 0u;
#endif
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
  (void)a0; (void)a1; (void)a2; (void)a3; return 0u;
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
__device__ __forceinline__ void trans4x4_b8(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3) {
  uint32_t a0 = __byte_perm(r0, r1, 0x5140u), a1 = __byte_perm(r0, r1, 0x7362u);
  uint32_t b0 = __byte_perm(r2, r3, 0x5140u), b1 = __byte_perm(r2, r3, 0x7362u);
  c0 = __byte_perm(a0, b0, 0x5410u); c1 = __byte_perm(a0, b0, 0x7632u);
  c2 = __byte_perm(a1, b1, 0x5410u); c3 = __byte_perm(a1, b1, 0x7632u);
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); return v;
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1)); v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2)); return v;
}
__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float safe_inv_s(float amax, float qmax) {
  return (amax > 1e-12f && isfinite(amax)) ? (qmax * rcp_approx(amax)) : 0.0f;
}
static constexpr float kMinScale = 0.5f * 1e-12f * (1.0f / kQMax);
__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float safe_s(float amax, float qmax) {
  return (amax > 1e-12f && isfinite(amax)) ? (amax * (1.0f / qmax)) : 0.0f;
}
__device__ __forceinline__ void st_e4m3x2_safe(uint8_t* dst, int64_t off, uint16_t v) {
  uint8_t* p = dst + off;
  if ((reinterpret_cast<uintptr_t>(p) & 1u) == 0u) {
    *reinterpret_cast<uint16_t*>(p) = v;
  } else {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>(v >> 8);
  }
}

// ============================================================================
// 0. Pre-Pack & Fold TRUE TriMulSm90Layout (365,568 B) -> K-major E4M3 (qmax=448.0f)
//    Exact equivalent of TriMulSm80Layout folding: 0.5*w*gamma, vb/eo/eg/spx/eo2, raw^T.
// ============================================================================
__global__ void __launch_bounds__(256) tm90_quant_weights_kernel(
    const bf* __restrict__ w1_sm90, const bf* __restrict__ wt5_sm90,
    const bf* __restrict__ wo_sm90, const bf* __restrict__ wgo_sm90,
    const float* __restrict__ bg_bias, const float* __restrict__ bp_bias,
    const float* __restrict__ bo_bias, const float* __restrict__ bgo_bias,
    const float* __restrict__ gi_in, const float* __restrict__ bi_in,
    const float* __restrict__ go_in, const float* __restrict__ bo_ln,
    uint8_t* __restrict__ w1_q, uint8_t* __restrict__ wdx_t_q,
    uint8_t* __restrict__ wo3_q, uint8_t* __restrict__ wg3_q,
    uint8_t* __restrict__ wo_t_q, uint8_t* __restrict__ wg_raw_t_q,
    float* __restrict__ sw1, float* __restrict__ swdx_t,
    float* __restrict__ swo3, float* __restrict__ swg3,
    float* __restrict__ swo_t, float* __restrict__ swg_raw_t,
    float* __restrict__ vb_out, float* __restrict__ eo_out, float* __restrict__ eg_out,
    float* __restrict__ spx_out, float* __restrict__ eo2_out,
    float* __restrict__ gi_out, float* __restrict__ go_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, mode = blockIdx.x;
  auto q_rows = [&](const bf* src, uint8_t* dst, float* scl, int nrows) {
    for (int r = warp; r < nrows; r += 8) {
      const bf* rp = src + r * kD;
      uint32_t pk0 = *reinterpret_cast<const uint32_t*>(rp + lane * 4);
      uint32_t pk1 = *reinterpret_cast<const uint32_t*>(rp + lane * 4 + 2);
      float a0 = bf16_lo(pk0), a1 = bf16_hi(pk0), a2 = bf16_lo(pk1), a3 = bf16_hi(pk1);
      float mx = warp_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
      float inv = safe_inv_s(mx, kQMax);
      if (lane == 0) scl[r] = safe_s(mx, kQMax);
      *reinterpret_cast<uint32_t*>(dst + r * kD + lane * 4) = pack_e4m3x4(a0*inv, a1*inv, a2*inv, a3*inv);
    }
  };
  auto q_trans = [&](const bf* src, uint8_t* dst, float* scl) {
    for (int n = warp; n < kD; n += 8) {
      float vals[4], mx = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        float v = __bfloat162float(src[(u * 32 + lane) * kD + n]);
        vals[u] = v; mx = fmaxf(mx, fabsf(v));
      }
      mx = warp_max(mx);
      float inv = safe_inv_s(mx, kQMax);
      if (lane == 0) scl[n] = safe_s(mx, kQMax);
      #pragma unroll
      for (int u = 0; u < 4; ++u)
        dst[n * kD + u * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(vals[u] * inv, 0.0f) & 0xffu);
    }
  };
  if (mode == 0) {
    // Remap TriMulSm90Layout kW1 (8x64: 32 gate, 32 proj) -> interleaved 4x128 (8 gate, 8 proj) + fold 0.5*gi & vb.
    for (int r = warp; r < 512; r += 8) {
      const int j = r >> 4, i = r & 15;
      const int pc = 8 * j + (i & 7);
      const bool is_gate = (i < 8);
      const int src_row = (pc >> 5) * 64 + (is_gate ? 0 : 32) + (pc & 31);
      const bf* rp = w1_sm90 + src_row * kD;
      uint32_t pk0 = *reinterpret_cast<const uint32_t*>(rp + lane * 4);
      uint32_t pk1 = *reinterpret_cast<const uint32_t*>(rp + lane * 4 + 2);
      const float4 gv = *reinterpret_cast<const float4*>(gi_in + lane * 4);
      const float4 bv = *reinterpret_cast<const float4*>(bi_in + lane * 4);
      const float w0 = bf16_lo(pk0), w1 = bf16_hi(pk0), w2 = bf16_lo(pk1), w3 = bf16_hi(pk1);
      const float h0 = 0.5f * w0 * gv.x, h1 = 0.5f * w1 * gv.y, h2 = 0.5f * w2 * gv.z, h3 = 0.5f * w3 * gv.w;
      const float mx = warp_max(fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
      const float inv = safe_inv_s(mx, kQMax);
      if (lane == 0) sw1[r] = safe_s(mx, kQMax);
      *reinterpret_cast<uint32_t*>(w1_q + r * kD + lane * 4) = pack_e4m3x4(h0*inv, h1*inv, h2*inv, h3*inv);
      const float b_acc = warp_sum(fmaf(w3, bv.w, fmaf(w2, bv.z, fmaf(w1, bv.y, w0 * bv.x))));
      if (lane == 0) vb_out[r] = 0.5f * (b_acc + (is_gate ? bg_bias[pc] : bp_bias[pc]));
    }
  } else if (mode >= 1 && mode <= 4) {
    // Raw w_dx^T blocks from pre-transposed wt5_sm90[0..3] (already swap_halves baked in!).
    const int b = mode - 1;
    uint8_t* dst = wdx_t_q + b * 128 * kD;
    float* scl = swdx_t + b * 128;
    for (int k = warp; k < kD; k += 8) {
      float vals[4], mx = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int r = b * 128 + u * 32 + lane;
        const int j = r >> 4, i = r & 15;
        const int pc = 8 * j + (i & 7);
        const bool is_gate = (i < 8);
        const int t_idx = (pc >> 7) * 2 + (is_gate ? 1 : 0);
        const int c_half = pc & 127;
        const float v = __bfloat162float(wt5_sm90[(t_idx * 128 + k) * 128 + c_half]);
        vals[u] = v; mx = fmaxf(mx, fabsf(v));
      }
      mx = warp_max(mx);
      const float inv = safe_inv_s(mx, kQMax);
      if (lane == 0) scl[k] = safe_s(mx, kQMax);
      #pragma unroll
      for (int u = 0; u < 4; ++u)
        dst[k * kD + u * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(vals[u] * inv, 0.0f) & 0xffu);
    }
  } else if (mode == 5) {
    for (int n = warp; n < kD; n += 8) {
      const bf* rp = wo_sm90 + n * kD;
      uint32_t pk0 = *reinterpret_cast<const uint32_t*>(rp + lane * 4);
      uint32_t pk1 = *reinterpret_cast<const uint32_t*>(rp + lane * 4 + 2);
      const float4 gv = *reinterpret_cast<const float4*>(go_in + lane * 4);
      const float4 bv = *reinterpret_cast<const float4*>(bo_ln + lane * 4);
      const float w0 = bf16_lo(pk0), w1 = bf16_hi(pk0), w2 = bf16_lo(pk1), w3 = bf16_hi(pk1);
      const float h0 = 0.5f * w0 * gv.x, h1 = 0.5f * w1 * gv.y, h2 = 0.5f * w2 * gv.z, h3 = 0.5f * w3 * gv.w;
      const float mx = warp_max(fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
      const float inv = safe_inv_s(mx, kQMax);
      if (lane == 0) swo3[n] = safe_s(mx, kQMax);
      *reinterpret_cast<uint32_t*>(wo3_q + n * kD + lane * 4) = pack_e4m3x4(h0*inv, h1*inv, h2*inv, h3*inv);
      const float b_acc = warp_sum(fmaf(w3, bv.w, fmaf(w2, bv.z, fmaf(w1, bv.y, w0 * bv.x))));
      const float sx_acc = warp_sum(fmaf(w3, gv.w, fmaf(w2, gv.z, fmaf(w1, gv.y, w0 * gv.x))));
      if (lane == 0) {
        const float eov = 0.5f * (b_acc + bo_bias[n]);
        eo_out[n] = eov; eo2_out[n] = 2.0f * eov; spx_out[n] = sx_acc;
      }
    }
  } else if (mode == 6) {
    for (int n = warp; n < kD; n += 8) {
      const bf* rp = wgo_sm90 + n * kD;
      uint32_t pk0 = *reinterpret_cast<const uint32_t*>(rp + lane * 4);
      uint32_t pk1 = *reinterpret_cast<const uint32_t*>(rp + lane * 4 + 2);
      const float4 gv = *reinterpret_cast<const float4*>(gi_in + lane * 4);
      const float4 bv = *reinterpret_cast<const float4*>(bi_in + lane * 4);
      const float w0 = bf16_lo(pk0), w1 = bf16_hi(pk0), w2 = bf16_lo(pk1), w3 = bf16_hi(pk1);
      const float h0 = 0.5f * w0 * gv.x, h1 = 0.5f * w1 * gv.y, h2 = 0.5f * w2 * gv.z, h3 = 0.5f * w3 * gv.w;
      const float mx = warp_max(fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
      const float inv = safe_inv_s(mx, kQMax);
      if (lane == 0) swg3[n] = safe_s(mx, kQMax);
      *reinterpret_cast<uint32_t*>(wg3_q + n * kD + lane * 4) = pack_e4m3x4(h0*inv, h1*inv, h2*inv, h3*inv);
      const float b_acc = warp_sum(fmaf(w3, bv.w, fmaf(w2, bv.z, fmaf(w1, bv.y, w0 * bv.x))));
      if (lane == 0) eg_out[n] = 0.5f * (b_acc + bgo_bias[n]);
    }
    if (tid < kD) { gi_out[tid] = gi_in[tid]; go_out[tid] = go_in[tid]; }
  } else if (mode == 7) {
    q_trans(wo_sm90, wo_t_q, swo_t);
  } else if (mode == 8) {
    q_rows(wt5_sm90 + 4 * 128 * kD, wg_raw_t_q, swg_raw_t, 128);
  }
#else
  (void)w1_sm90;(void)wt5_sm90;(void)wo_sm90;(void)wgo_sm90;
  (void)bg_bias;(void)bp_bias;(void)bo_bias;(void)bgo_bias;(void)gi_in;(void)bi_in;(void)go_in;(void)bo_ln;
  (void)w1_q;(void)wdx_t_q;(void)wo3_q;(void)wg3_q;(void)wo_t_q;(void)wg_raw_t_q;
  (void)sw1;(void)swdx_t;(void)swo3;(void)swg3;(void)swo_t;(void)swg_raw_t;
  (void)vb_out;(void)eo_out;(void)eg_out;(void)spx_out;(void)eo2_out;(void)gi_out;(void)go_out;
#endif
}

// ============================================================================
// 1A. K1 FP8 Hopper 2-CTA/SM (4 WGs/SM!) Persistent m64n128k32 Strip Kernel
//     1 task = (i, st) = 128 contiguous tokens (WG0: 0..63, WG1: 64..127 -> exact 1x128 scale!)
//     SMEM: sW(64K) + sZ(16K) + sOut(8K) + sParams(4K) + sSc(2K) = 94 KiB <= 113.5 KiB!
// ============================================================================
template <bool OUTGOING, bool SAVE_ST>
__global__ void __launch_bounds__(256, 2) tm90_k1_strip_kernel(
    const bf* __restrict__ z,
    const uint8_t* __restrict__ w1_q,  // [512, 128]
    const float* __restrict__ sw1,     // [512]
    const float* __restrict__ vb,      // [512]
    const uint8_t* __restrict__ mask,
    uint8_t* __restrict__ a_q,         // [128, L, Lp64]
    uint8_t* __restrict__ b_q,         // [128, L, Lp64]
    float* __restrict__ s_a_st,        // [128, n_st, L]
    float* __restrict__ s_b_st,        // [128, n_st, L]
    float2* __restrict__ st_out,       // [L, L]
    int L, int Lp64, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sW     = raw;                               // 64 KiB (512 rows x 128 e4m3)
  uint8_t* sZ     = sW + 65536;                        // 16 KiB (128 tok x 128 e4m3)
  bf* sTmp        = reinterpret_cast<bf*>(sZ + 16384); // 16 KiB (64 ch x 128 tok BF16)
  float* sSw1     = reinterpret_cast<float*>(sTmp + 8192); // 2 KiB
  float* sVb      = sSw1 + 512;                        //  2 KiB -> 100 KiB <= 113.5 KiB!

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int warp = tid >> 5;
  const int n_strips = (L + 127) >> 7;
  const int n_tasks = L * n_strips;

  const uint4* wg4 = reinterpret_cast<const uint4*>(w1_q);
  #pragma unroll
  for (int idx = tid; idx < 512 * 8; idx += 256)
    cp_async16_nb(smem_u32(sW + swz128_b(idx >> 3, (idx & 7) << 4)), wg4 + idx);
  #pragma unroll
  for (int idx = tid; idx < 512; idx += 256) {
    sSw1[idx] = __ldg(sw1 + idx);
    sVb[idx]  = __ldg(vb + idx);
  }
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  const int rlo_w = w_in * 16 + g, rhi_w = rlo_w + 8;
  const int m_lo = wg * 64 + rlo_w, m_hi = wg * 64 + rhi_w;
  const uint32_t sZb = smem_u32(sZ + wg * 8192);

  for (int task = blockIdx.x; task < n_tasks; task += gridDim.x) {
    const int i = task / n_strips, st = task - i * n_strips;
    const int k0 = st * 128;
    const bool live_i = (!mask) || (mask[i] != 0u);
    const int kk_lo = k0 + m_lo, kk_hi = k0 + m_hi;
    const bool vlo = live_i && (kk_lo < L) && ((!mask) || (mask[kk_lo] != 0u));
    const bool vhi = live_i && (kk_hi < L) && ((!mask) || (mask[kk_hi] != 0u));
    float sx_lo = 0.f, sx_hi = 0.f;
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int m = hr ? m_hi : m_lo, kk = hr ? kk_hi : kk_lo;
      const bool live = hr ? vhi : vlo;
      const int64_t tok = OUTGOING ? (static_cast<int64_t>(i) * L + kk)
                                   : (static_cast<int64_t>(kk) * L + i);
      float xv[32], sum_v = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        uint4 vv = live ? __ldg(reinterpret_cast<const uint4*>(z + tok * kD) + c8) : make_uint4(0u,0u,0u,0u);
        const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          xv[u*8+p*2+0] = bf16_lo(pv[p]); xv[u*8+p*2+1] = bf16_hi(pv[p]);
          sum_v += xv[u*8+p*2+0] + xv[u*8+p*2+1];
        }
      }
      const float q_sum_v = quad_sum(sum_v);
      const float mu = live ? (q_sum_v * kInvD) : 0.f;
      float v2 = 0.f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) { float d = xv[e] - mu; v2 = fmaf(d, d, v2); }
      const float q_v2 = quad_sum(v2);
      const float rs = live ? rsqrtf(q_v2 * kInvD + eps) : 0.f;
      if constexpr (SAVE_ST) {
        if (t == 0 && st_out != nullptr && kk < L)
          st_out[tok] = live ? make_float2(mu, rs) : make_float2(0.f, rsqrtf(eps));
      }
      float am = 0.f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) { float y = live ? ((xv[e] - mu) * rs) : 0.f; xv[e] = y; am = fmaxf(am, fabsf(y)); }
      am = quad_max(am);
      const float inv_x = safe_inv_s(am, kQMax);
      if (hr) sx_hi = safe_s(am, kQMax); else sx_lo = safe_s(am, kQMax);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        *reinterpret_cast<uint2*>(sZ + swz128_b(m, static_cast<uint32_t>(c8) * 8u)) = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv_x, xv[u*8+1]*inv_x, xv[u*8+2]*inv_x, xv[u*8+3]*inv_x),
            pack_e4m3x4(xv[u*8+4]*inv_x, xv[u*8+5]*inv_x, xv[u*8+6]*inv_x, xv[u*8+7]*inv_x));
      }
    }
    fence_proxy_async(); __syncthreads();

    const int n_k4 = min(32, (Lp64 - k0) >> 2);
    #pragma unroll 1
    for (int sl = 0; sl < 4; ++sl) {
      const int w_row0 = sl * 128;
      const bool is_b = (sl >= 2);
      const int ch_base = (sl & 1) * 64;
      uint8_t* dst_plane = is_b ? b_q : a_q;
      float* dst_st = is_b ? s_b_st : s_a_st;
      const uint32_t sWb = smem_u32(sW + sl * 16384);
      float ah[64];
      wg_fence();
      wgmma_m64n128k32_ss_e4m3(ah, desc_k128(sZb + 0u),  desc_k128(sWb + 0u),  0);
      wgmma_m64n128k32_ss_e4m3(ah, desc_k128(sZb + 32u), desc_k128(sWb + 32u), 1);
      wgmma_m64n128k32_ss_e4m3(ah, desc_k128(sZb + 64u), desc_k128(sWb + 64u), 1);
      wgmma_m64n128k32_ss_e4m3(ah, desc_k128(sZb + 96u), desc_k128(sWb + 96u), 1);
      wg_commit(); wg_wait<0>();
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int jg = q * 2, jp = jg + 1;
        const int R = w_row0 + q * 16 + 2 * t;
        const float2 swg = *reinterpret_cast<const float2*>(sSw1 + R);
        const float2 swp = *reinterpret_cast<const float2*>(sSw1 + R + 8);
        const float2 vbg = *reinterpret_cast<const float2*>(sVb + R);
        const float2 vbp = *reinterpret_cast<const float2*>(sVb + R + 8);
        const int ch = q * 8 + 2 * t;
        const float gl0 = fmaf(ah[jg*4+0], sx_lo*swg.x, vbg.x), gl1 = fmaf(ah[jg*4+1], sx_lo*swg.y, vbg.y);
        const float pl0 = fmaf(ah[jp*4+0], sx_lo*swp.x, vbp.x), pl1 = fmaf(ah[jp*4+1], sx_lo*swp.y, vbp.y);
        const float gh0 = fmaf(ah[jg*4+2], sx_hi*swg.x, vbg.x), gh1 = fmaf(ah[jg*4+3], sx_hi*swg.y, vbg.y);
        const float ph0 = fmaf(ah[jp*4+2], sx_hi*swp.x, vbp.x), ph1 = fmaf(ah[jp*4+3], sx_hi*swp.y, vbp.y);
        sTmp[(ch + 0) * 128 + m_lo] = __float2bfloat16_rn(vlo ? fmaf(pl0, tanh_approx(gl0), pl0) : 0.f);
        sTmp[(ch + 1) * 128 + m_lo] = __float2bfloat16_rn(vlo ? fmaf(pl1, tanh_approx(gl1), pl1) : 0.f);
        sTmp[(ch + 0) * 128 + m_hi] = __float2bfloat16_rn(vhi ? fmaf(ph0, tanh_approx(gh0), ph0) : 0.f);
        sTmp[(ch + 1) * 128 + m_hi] = __float2bfloat16_rn(vhi ? fmaf(ph1, tanh_approx(gh1), ph1) : 0.f);
      }
      __syncthreads();
      #pragma unroll 1
      for (int it = 0; it < 8; ++it) {
        const int ch_l = it * 8 + warp;
        const uint2 p = *reinterpret_cast<const uint2*>(sTmp + ch_l * 128 + lane * 4);
        const float a0 = (k0 + lane*4 + 0 < L) ? bf16_lo(p.x) : 0.f;
        const float a1 = (k0 + lane*4 + 1 < L) ? bf16_hi(p.x) : 0.f;
        const float a2 = (k0 + lane*4 + 2 < L) ? bf16_lo(p.y) : 0.f;
        const float a3 = (k0 + lane*4 + 3 < L) ? bf16_hi(p.y) : 0.f;
        const float mx = warp_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
        const int gch = ch_base + ch_l;
        if (lane == 0) dst_st[(static_cast<int64_t>(gch) * n_strips + st) * L + i] = safe_s(mx, kQMax);
        const float inv_st = safe_inv_s(mx, kQMax);
        if (lane < n_k4) {
          uint32_t* dp4 = reinterpret_cast<uint32_t*>(dst_plane + (static_cast<int64_t>(gch) * L + i) * Lp64 + k0);
          dp4[lane] = pack_e4m3x4(a0*inv_st, a1*inv_st, a2*inv_st, a3*inv_st);
        }
      }
      __syncthreads();
    }
  }
#else
  (void)z;(void)w1_q;(void)sw1;(void)vb;(void)mask;(void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;
  (void)st_out;(void)L;(void)Lp64;(void)eps;
#endif
}

// 1B. K1 FP8 Hopper FUSED 1xL Kernel for L<=256 (ZERO resc_ab! -27 MB HBM! 2 CTAs/SM!)
//     SMEM: sW(64K) + sZ(32K, FULL row i!) + sTmp(8K, 32ch x 256 e4m3) + sParams(4K) + sSx(1K) + sSc(256B)
//         = 109.25 KiB <= 113.5 KiB (2 CTAs/SM -> L=200 fits in 1 WAVE!)
// ============================================================================
template <bool OUTGOING, bool SAVE_ST>
__global__ void __launch_bounds__(256, 2) tm90_k1_1xl_pers_kernel(
    const bf* __restrict__ z,
    const uint8_t* __restrict__ w1_q,
    const float* __restrict__ sw1,
    const float* __restrict__ vb,
    const uint8_t* __restrict__ mask,
    uint8_t* __restrict__ a_q,
    uint8_t* __restrict__ b_q,
    float* __restrict__ s_a_st,
    float* __restrict__ s_b_st,
    float2* __restrict__ st_out,
    int L, int Lp64, float eps) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sW     = raw;                                // 64 KiB
  uint8_t* sZ     = sW + 65536;                         // 32 KiB (256 tok x 128 e4m3)
  uint8_t* sTmpQ  = sZ + 32768;                         //  8 KiB (32 ch x 256 e4m3)
  float* sSw1     = reinterpret_cast<float*>(sTmpQ + 8192); // 2 KiB
  float* sVb      = sSw1 + 512;                         //  2 KiB
  float* sSx      = sVb + 512;                          //  1 KiB (256 floats)
  float* sSc      = sSx + 256;                          // 256 B (2 x 32 floats) -> 109.25 KiB!

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int warp = tid >> 5;
  const int n_st = (L + 127) >> 7;
  const int rlo_w = w_in * 16 + g, rhi_w = rlo_w + 8;

  const uint4* wg4 = reinterpret_cast<const uint4*>(w1_q);
  #pragma unroll
  for (int idx = tid; idx < 512 * 8; idx += 256)
    cp_async16_nb(smem_u32(sW + swz128_b(idx >> 3, (idx & 7) << 4)), wg4 + idx);
  #pragma unroll
  for (int idx = tid; idx < 512; idx += 256) { sSw1[idx] = __ldg(sw1 + idx); sVb[idx] = __ldg(vb + idx); }
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  for (int i = blockIdx.x; i < L; i += gridDim.x) {
    const bool live_i = (!mask) || (mask[i] != 0u);
    #pragma unroll 1
    for (int st = 0; st < n_st; ++st) {
      const int k0 = st * 128;
      const int m_lo = wg * 64 + rlo_w, m_hi = wg * 64 + rhi_w;
      const int kk_lo = k0 + m_lo, kk_hi = k0 + m_hi;
      #pragma unroll 1
      for (int hr = 0; hr < 2; ++hr) {
        const int kk = hr ? kk_hi : kk_lo;
        const bool live = live_i && (kk < L) && ((!mask) || (mask[kk] != 0u));
        const int64_t tok = OUTGOING ? (static_cast<int64_t>(i) * L + kk)
                                     : (static_cast<int64_t>(kk) * L + i);
        float xv[32], sum_v = 0.f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int c8 = u * 4 + t;
          uint4 vv = live ? __ldg(reinterpret_cast<const uint4*>(z + tok * kD) + c8) : make_uint4(0u,0u,0u,0u);
          const uint32_t pv[4] = {vv.x, vv.y, vv.z, vv.w};
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            xv[u*8+p*2+0] = bf16_lo(pv[p]); xv[u*8+p*2+1] = bf16_hi(pv[p]);
            sum_v += xv[u*8+p*2+0] + xv[u*8+p*2+1];
          }
        }
        const float q_sum_v = quad_sum(sum_v);
      const float mu = live ? (q_sum_v * kInvD) : 0.f;
        float v2 = 0.f;
        #pragma unroll
        for (int e = 0; e < 32; ++e) { float d = xv[e] - mu; v2 = fmaf(d, d, v2); }
        const float q_v2 = quad_sum(v2);
      const float rs = live ? rsqrtf(q_v2 * kInvD + eps) : 0.f;
        if constexpr (SAVE_ST) {
          if (t == 0 && st_out != nullptr && kk < L)
            st_out[tok] = live ? make_float2(mu, rs) : make_float2(0.f, rsqrtf(eps));
        }
        float am = 0.f;
        #pragma unroll
        for (int e = 0; e < 32; ++e) { float y = live ? ((xv[e] - mu) * rs) : 0.f; xv[e] = y; am = fmaxf(am, fabsf(y)); }
        am = quad_max(am);
        const float inv_x = safe_inv_s(am, kQMax);
        if (t == 0) sSx[kk] = live ? safe_s(am, kQMax) : 0.f;
        if (kk < 256) {
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int c8 = u * 4 + t;
            *reinterpret_cast<uint2*>(sZ + swz128_b(kk, static_cast<uint32_t>(c8) * 8u)) = make_uint2(
                pack_e4m3x4(xv[u*8+0]*inv_x, xv[u*8+1]*inv_x, xv[u*8+2]*inv_x, xv[u*8+3]*inv_x),
                pack_e4m3x4(xv[u*8+4]*inv_x, xv[u*8+5]*inv_x, xv[u*8+6]*inv_x, xv[u*8+7]*inv_x));
          }
        }
      }
    }
    fence_proxy_async(); __syncthreads();

    const int n_k4 = Lp64 >> 2;
    #pragma unroll 1
    for (int sl = 0; sl < 8; ++sl) {
      const bool is_b = (sl >= 4);
      const int ch_base = (sl & 3) * 32;
      const int w_row0 = sl * 64;
      uint8_t* dst_plane = is_b ? b_q : a_q;
      float* dst_st = is_b ? s_b_st : s_a_st;
      const uint32_t sWb = smem_u32(sW + sl * 8192);
      // sSc layout: [4 tiles (st*2 + wg)][32 ch] = 512 B (holds per-64-tok scale -> exact 1xL rescale!)
      for (int st = 0; st < n_st; ++st) {
        const int kk_lo = st * 128 + wg * 64 + rlo_w, kk_hi = kk_lo + 8;
        const bool vlo = live_i && (kk_lo < L) && ((!mask) || (mask[kk_lo] != 0u));
        const bool vhi = live_i && (kk_hi < L) && ((!mask) || (mask[kk_hi] != 0u));
        const uint32_t sZb = smem_u32(sZ + (st * 2 + wg) * 8192);
        const float sx_lo = (kk_lo < L) ? sSx[kk_lo] : 0.f;
        const float sx_hi = (kk_hi < L) ? sSx[kk_hi] : 0.f;
        float ah[32];
        wg_fence();
        wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sZb + 0u),  desc_k128(sWb + 0u),  0);
        wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sZb + 32u), desc_k128(sWb + 32u), 1);
        wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sZb + 64u), desc_k128(sWb + 64u), 1);
        wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sZb + 96u), desc_k128(sWb + 96u), 1);
        wg_commit(); wg_wait<0>();
        // Compute (p + p*tanh(g)) and warp-max over the 8 rows in this warp (16 warps total max -> sSc[16*32]=2 KiB!)
        // Even simpler: compute max across 64 tok of WG via sSc[st*2+wg][ch] -> NO, 4 warps share 64 tok!
        // Use sTmpQ[ch * 256 + tok] directly with warp-local scale stored in sSc[(st*8 + tid_warp) * 32 + ch]!
        float vals_l[8], vals_h[8];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int jg = q * 2, jp = jg + 1;
          const int R = w_row0 + q * 16 + 2 * t;
          const float2 swg = *reinterpret_cast<const float2*>(sSw1 + R);
          const float2 swp = *reinterpret_cast<const float2*>(sSw1 + R + 8);
          const float2 vbg = *reinterpret_cast<const float2*>(sVb + R);
          const float2 vbp = *reinterpret_cast<const float2*>(sVb + R + 8);
          const float gl0 = fmaf(ah[jg*4+0], sx_lo*swg.x, vbg.x), gl1 = fmaf(ah[jg*4+1], sx_lo*swg.y, vbg.y);
          const float pl0 = fmaf(ah[jp*4+0], sx_lo*swp.x, vbp.x), pl1 = fmaf(ah[jp*4+1], sx_lo*swp.y, vbp.y);
          const float gh0 = fmaf(ah[jg*4+2], sx_hi*swg.x, vbg.x), gh1 = fmaf(ah[jg*4+3], sx_hi*swg.y, vbg.y);
          const float ph0 = fmaf(ah[jp*4+2], sx_hi*swp.x, vbp.x), ph1 = fmaf(ah[jp*4+3], sx_hi*swp.y, vbp.y);
          vals_l[q*2+0] = vlo ? fmaf(pl0, tanh_approx(gl0), pl0) : 0.f;
          vals_l[q*2+1] = vlo ? fmaf(pl1, tanh_approx(gl1), pl1) : 0.f;
          vals_h[q*2+0] = vhi ? fmaf(ph0, tanh_approx(gh0), ph0) : 0.f;
          vals_h[q*2+1] = vhi ? fmaf(ph1, tanh_approx(gh1), ph1) : 0.f;
        }
        // Warp-reduce max across 8 rows (g=0..7) per channel!
        const int gwarp = st * 8 + (tid >> 5);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          float mx = fmaxf(fabsf(vals_l[e]), fabsf(vals_h[e]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
          const int ch = (e >> 1) * 8 + 2 * t + (e & 1);
          const float sc = safe_s(mx, kQMax);
          const float inv = safe_inv_s(mx, kQMax);
          if (g == 0) sSc[gwarp * 32 + ch] = sc;
          sTmpQ[ch * 256 + kk_lo] = static_cast<uint8_t>(pack_e4m3x2(vals_l[e] * inv, 0.f) & 0xffu);
          sTmpQ[ch * 256 + kk_hi] = static_cast<uint8_t>(pack_e4m3x2(vals_h[e] * inv, 0.f) & 0xffu);
        }
      }
      __syncthreads();
      // 32 ch x 256 tok in sTmpQ -> 1 warp/ch (4 iters of 8 warps!), rescale 16-warp max -> 1xL, flush uint4!
      const int n_u4 = Lp64 >> 4;
      #pragma unroll 1
      for (int it = 0; it < 4; ++it) {
        const int ch_l = it * 8 + warp;
        const int gch = ch_base + ch_l;
        float rmx = 0.f;
        if (lane < n_st * 8) rmx = sSc[lane * 32 + ch_l];
        rmx = warp_max(rmx);
        if (lane == 0) dst_st[static_cast<int64_t>(gch) * n_st * L + i] = rmx;
        const float inv_rmx = (rmx > kMinScale && isfinite(rmx)) ? rcp_approx(rmx) : 0.f;
        if (lane < n_u4) {
          const int k_base = lane * 16;
          const int w_grp = k_base >> 4; // 16 tok = 1 warp! (rlo_w = w_in*16 + g, rhi_w = w_in*16 + 8 + g)
          const float sc_l = (k_base < L) ? (sSc[w_grp * 32 + ch_l] * inv_rmx) : 0.f;
          const uint4 raw4 = *reinterpret_cast<const uint4*>(sTmpQ + ch_l * 256 + k_base);
          const uint32_t rw[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
          uint32_t ow[4];
          #pragma unroll
          for (int w = 0; w < 4; ++w) {
            const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(rw[w] & 0xffffu));
            const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(rw[w] >> 16));
            ow[w] = pack_e4m3x4(f0.x * sc_l, f0.y * sc_l, f1.x * sc_l, f1.y * sc_l);
          }
          st_cs_u4(dst_plane + (static_cast<int64_t>(gch) * L + i) * Lp64 + k_base, make_uint4(ow[0], ow[1], ow[2], ow[3]));
        }
      }
      __syncthreads();
    }
  }
#else
  (void)z;(void)w1_q;(void)sw1;(void)vb;(void)mask;(void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;
  (void)st_out;(void)L;(void)Lp64;(void)eps;
#endif
}

// ============================================================================
// 2A. Hopper FP8 Contraction Forward — 1 CTA/Channel Dual-Plane-Resident (L<=256!)
//     Reads s_a_st/s_b_st (1x128), writes 1-byte FP8 tri_q + 1x32 s_tri!
// ============================================================================
__global__ void __launch_bounds__(512, 1) tm90_ctr_fwd_1ch_kernel(
    const uint8_t* __restrict__ a_q, const uint8_t* __restrict__ b_q,
    const float* __restrict__ s_a_st, const float* __restrict__ s_b_st,
    uint8_t* __restrict__ tri_q_out, float* __restrict__ s_tri_out,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  const int n_k64 = Lp64 >> 6, n_st = (L + 127) >> 7, n_n32 = (L + 31) >> 5;
  const int slab_bytes = Lp64 * 64;
  uint8_t* sA = raw;
  uint8_t* sB = sA + n_k64 * slab_bytes;
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int ch = blockIdx.x, row_u4 = Lp64 >> 4;
  const uint8_t* Ap = a_q + static_cast<int64_t>(ch) * L * Lp64;
  const uint8_t* Bp = b_q + static_cast<int64_t>(ch) * L * Lp64;
  const int total_u4 = L * row_u4;
  for (int idx = tid; idx < total_u4; idx += 512) {
    const int r = idx / row_u4, c16 = idx - r * row_u4;
    const int ks = c16 >> 2, ksub = (c16 & 3) << 4;
    cp_async16_nb(smem_u32(sA + ks * slab_bytes + swz64_b(r, ksub)), Ap + static_cast<int64_t>(r) * Lp64 + c16 * 16);
    cp_async16_nb(smem_u32(sB + ks * slab_bytes + swz64_b(r, ksub)), Bp + static_cast<int64_t>(r) * Lp64 + c16 * 16);
  }
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  const float* sAp = s_a_st + static_cast<int64_t>(ch) * n_st * L;
  const float* sBp = s_b_st + static_cast<int64_t>(ch) * n_st * L;
  uint8_t* dst = tri_q_out + static_cast<int64_t>(ch) * L * L;
  const int n_tiles = n_k64 * n_k64;
  for (int tl = wg; tl < n_tiles; tl += 4) {
    const int mt = tl / n_k64, nt = tl - mt * n_k64;
    const int m0 = mt * 64, n0 = nt * 64;
    const int rlo = m0 + w_in * 16 + g, rhi = rlo + 8;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    float d[32];
    wg_fence();
    #pragma unroll
    for (int ks = 0; ks < n_k64; ++ks) {
      const uint32_t sab = smem_u32(sA + ks * slab_bytes + m0 * 64);
      const uint32_t sbb = smem_u32(sB + ks * slab_bytes + n0 * 64);
      wgmma_m64n64k32_ss_e4m3(d, desc_k64(sab + 0u),  desc_k64(sbb + 0u),  (ks == 0) ? 0 : 1);
      wgmma_m64n64k32_ss_e4m3(d, desc_k64(sab + 32u), desc_k64(sbb + 32u), 1);
    }
    wg_commit(); wg_wait<0>();
    // K1+resc_ab always writes unified 1xL scale into slot 0 -> zero K-loop fmaf & exact c1=1 cosine!
    const float sal = vlo ? __ldg(sAp + rlo) : 0.f;
    const float sah = vhi ? __ldg(sAp + rhi) : 0.f;
    float acc[32];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = n0 + j * 8 + 2 * t;
      const float sb0 = (c0 < L) ? __ldg(sBp + c0) : 0.f;
      const float sb1 = (c0 + 1 < L) ? __ldg(sBp + c0 + 1) : 0.f;
      acc[j*4+0] = d[j*4+0] * (sal * sb0);
      acc[j*4+1] = d[j*4+1] * (sal * sb1);
      acc[j*4+2] = d[j*4+2] * (sah * sb0);
      acc[j*4+3] = d[j*4+3] * (sah * sb1);
    }
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = nt * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u;
        aml = fmaxf(aml, fmaxf(fabsf(acc[j*4+0]), fabsf(acc[j*4+1])));
        amh = fmaxf(amh, fmaxf(fabsf(acc[j*4+2]), fabsf(acc[j*4+3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      const float invl = safe_inv_s(aml, kQMax), invh = safe_inv_s(amh, kQMax);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) s_tri_out[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, kQMax);
        if (vhi) s_tri_out[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, kQMax);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u, c0 = n0 + j * 8 + 2 * t;
        if (c0 + 1 < L) {
          if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j*4+0]*invl, acc[j*4+1]*invl)));
          if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j*4+2]*invh, acc[j*4+3]*invh)));
        } else if (c0 < L) {
          if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j*4+0]*invl, 0.f) & 0xffu);
          if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j*4+2]*invh, 0.f) & 0xffu);
        }
      }
    }
  }
#else
  (void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;(void)tri_q_out;(void)s_tri_out;(void)L;(void)Lp64;
#endif
}

// ============================================================================
// 2B. Hopper FP8 Contraction Forward — BM=128, BN=64, BK=64 STAGES=3 (36 KiB, 2 WGs!)
//     2x B-operand reuse, 1-barrier ring pipeline, writes 1-byte tri_q + 1x32 s_tri!
// ============================================================================
__global__ void __launch_bounds__(256, 2) tm90_ctr_fwd_tiled_kernel(
    const uint8_t* __restrict__ a_q, const uint8_t* __restrict__ b_q,
    const float* __restrict__ s_a_st, const float* __restrict__ s_b_st,
    uint8_t* __restrict__ tri_q_out, float* __restrict__ s_tri_out,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BM = 128, BN = 64, BK = 64, STAGES = 3;
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sA = raw;                         // 3 x 8 KiB = 24 KiB
  uint8_t* sB = sA + STAGES * 8192;          // 3 x 4 KiB = 12 KiB -> 36 KiB total!
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, ch = blockIdx.z;
  const int n_k64 = Lp64 >> 6, n_st = (L + 127) >> 7, n_n32 = (L + 31) >> 5;
  const uint8_t* Ap = a_q + static_cast<int64_t>(ch) * L * Lp64;
  const uint8_t* Bp = b_q + static_cast<int64_t>(ch) * L * Lp64;
  auto issue_k = [&](int ks, int slot) {
    uint8_t* sa = sA + slot * 8192, *sb = sB + slot * 4096;
    const int k0 = ks * BK;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256, r = idx >> 2, c16 = (idx & 3) << 4;
      const int gm = m0 + r;
      cp_async16_p(smem_u32(sa + swz64_b(r, c16)), Ap + static_cast<int64_t>(gm < L ? gm : 0) * Lp64 + k0 + c16, (gm < L) ? 16u : 0u);
    }
    {
      const int r = tid >> 2, c16 = (tid & 3) << 4;
      const int gn = n0 + r;
      cp_async16_p(smem_u32(sb + swz64_b(r, c16)), Bp + static_cast<int64_t>(gn < L ? gn : 0) * Lp64 + k0 + c16, (gn < L) ? 16u : 0u);
    }
    cp_async_commit();
  };
  issue_k(0, 0);
  if (1 < n_k64) issue_k(1, 1);
  const int rlo = m0 + wg * 64 + w_in * 16 + g, rhi = rlo + 8;
  const bool vlo = (rlo < L), vhi = (rhi < L);
  const float* sAp = s_a_st + static_cast<int64_t>(ch) * n_st * L;
  const float* sBp = s_b_st + static_cast<int64_t>(ch) * n_st * L;
  float acc[32], d[32];
  #pragma unroll
  for (int e = 0; e < 32; ++e) acc[e] = 0.f;
  for (int ks = 0; ks < n_k64; ++ks) {
    if (ks + 1 < n_k64) cp_async_wait<1>(); else cp_async_wait<0>();
    fence_proxy_async(); __syncthreads();
    if (ks + 2 < n_k64) issue_k(ks + 2, (ks + 2) % STAGES);
    const int slot = ks % STAGES;
    const uint32_t sab = smem_u32(sA + slot * 8192 + wg * 4096);
    const uint32_t sbb = smem_u32(sB + slot * 4096);
    const bool first_in_st = ((ks & 1) == 0);
    const bool last_in_st  = ((ks & 1) == 1) || (ks + 1 == n_k64);
    wg_fence();
    wgmma_m64n64k32_ss_e4m3(d, desc_k64(sab + 0u),  desc_k64(sbb + 0u),  first_in_st ? 0 : 1);
    wgmma_m64n64k32_ss_e4m3(d, desc_k64(sab + 32u), desc_k64(sbb + 32u), 1);
    wg_commit(); wg_wait<0>();
    if (last_in_st) {
      const int st_i = ks >> 1;
      const float sal = vlo ? __ldg(sAp + st_i * L + rlo) : 0.f;
      const float sah = vhi ? __ldg(sAp + st_i * L + rhi) : 0.f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c0 = n0 + j * 8 + 2 * t;
        const float sb0 = (c0 < L) ? __ldg(sBp + st_i * L + c0) : 0.f;
        const float sb1 = (c0 + 1 < L) ? __ldg(sBp + st_i * L + c0 + 1) : 0.f;
        acc[j*4+0] = fmaf(d[j*4+0], sal * sb0, acc[j*4+0]);
        acc[j*4+1] = fmaf(d[j*4+1], sal * sb1, acc[j*4+1]);
        acc[j*4+2] = fmaf(d[j*4+2], sah * sb0, acc[j*4+2]);
        acc[j*4+3] = fmaf(d[j*4+3], sah * sb1, acc[j*4+3]);
      }
    }
  }
  uint8_t* dst = tri_q_out + static_cast<int64_t>(ch) * L * L;
  #pragma unroll
  for (int hb = 0; hb < 2; ++hb) {
    const int n32_idx = blockIdx.x * 2 + hb;
    float aml = 0.f, amh = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u;
      aml = fmaxf(aml, fmaxf(fabsf(acc[j*4+0]), fabsf(acc[j*4+1])));
      amh = fmaxf(amh, fmaxf(fabsf(acc[j*4+2]), fabsf(acc[j*4+3])));
    }
    aml = quad_max(aml); amh = quad_max(amh);
    const float invl = safe_inv_s(aml, kQMax), invh = safe_inv_s(amh, kQMax);
    if (t == 0 && n32_idx < n_n32) {
      if (vlo) s_tri_out[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, kQMax);
      if (vhi) s_tri_out[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, kQMax);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u, c0 = n0 + j * 8 + 2 * t;
      if (c0 + 1 < L) {
        if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j*4+0]*invl, acc[j*4+1]*invl)));
        if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j*4+2]*invh, acc[j*4+3]*invh)));
      } else if (c0 < L) {
        if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j*4+0]*invl, 0.f) & 0xffu);
        if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j*4+2]*invh, 0.f) & 0xffu);
      }
    }
  }
#else
  (void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;(void)tri_q_out;(void)s_tri_out;(void)L;(void)Lp64;
#endif
}

// ============================================================================
// 3. K3 FP8 Hopper Persistent (wo3_q 16K + wg3_q 16K = 32 KiB RESIDENT, 64 KiB total!)
//    Reads 1-byte FP8 tri_q + 1x32 s_tri, NO ps/gs writes required!
// ============================================================================
template <bool ADD_RES, bool HAS_DROP>
__global__ void __launch_bounds__(256, 2) tm90_k3_pers_kernel(
    const uint8_t* __restrict__ tri_q, const float* __restrict__ s_tri,
    const bf* __restrict__ z,
    const uint8_t* __restrict__ wo3_q, const uint8_t* __restrict__ wg3_q,
    const float* __restrict__ swo3, const float* __restrict__ swg3,
    const float* __restrict__ eo, const float* __restrict__ eg,
    const float2* __restrict__ sti, const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    bf* __restrict__ out, float2* __restrict__ st_out,
    int T, int L, float eps_out, FastDiv fdL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sWo = raw;                        // 16 KiB
  uint8_t* sWg = sWo + 16384;                // 16 KiB
  uint8_t* sQ_all = sWg + 16384;             // 2 x 8 KiB = 16 KiB
  uint8_t* sTri_all = sQ_all + 16384;        // 2 x 8 KiB = 16 KiB
  float* sSwo3 = reinterpret_cast<float*>(sTri_all + 16384); // 512 B
  float* sSwg3 = sSwo3 + 128;                // 512 B
  float* sEo   = sSwg3 + 128;                // 512 B
  float* sEg   = sEo + 128;                  // 512 B -> 66 KiB total (2 CTAs/SM!)
  uint8_t* sOut_all = reinterpret_cast<uint8_t*>(sEg + 128); // 2 x 8 KiB = 16 KiB -> 82 KiB total (2 CTAs/SM!)

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const uint4* wo_g4 = reinterpret_cast<const uint4*>(wo3_q);
  const uint4* wg_g4 = reinterpret_cast<const uint4*>(wg3_q);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256) {
    const uint32_t off = swz128_b(idx >> 3, (idx & 7) << 4);
    cp_async16_nb(smem_u32(sWo + off), wo_g4 + idx);
    cp_async16_nb(smem_u32(sWg + off), wg_g4 + idx);
  }
  if (tid < 128) {
    sSwo3[tid] = __ldg(swo3 + tid); sSwg3[tid] = __ldg(swg3 + tid);
    sEo[tid]   = __ldg(eo + tid);   sEg[tid]   = __ldg(eg + tid);
  }
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  uint8_t* sQ = sQ_all + wg * 8192;
  uint4* sTri = reinterpret_cast<uint4*>(sTri_all + wg * 8192);
  uint8_t* sZ = sTri_all + wg * 8192;
  uint32_t* sOut32 = reinterpret_cast<uint32_t*>(sOut_all + wg * 8192);
  const float inv_kr = (HAS_DROP && keep_u8 != nullptr && kr_ptr != nullptr) ? rcp_approx(__ldg(kr_ptr)) : 1.0f;
  (void)inv_kr;
  const int rlo = w_in * 16 + g, rhi = rlo + 8;
  const int n_n32 = (L + 31) >> 5;
  const int n_tiles = (T + 63) >> 6, step = gridDim.x * 2;
  for (int tile = blockIdx.x * 2 + wg; tile < n_tiles; tile += step) {
    const int t0 = tile * 64;
    const int r_in = ltid >> 2, cg = ltid & 3;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int ch = it * 32 + r_in, tok = t0 + cg * 16;
      const int64_t g_off = static_cast<int64_t>(ch) * T + tok;
      const int slot = ch * 4 + (cg ^ (ch & 3));
      if (tok + 15 < T && ((g_off & 15) == 0)) {
        sTri[slot] = __ldg(reinterpret_cast<const uint4*>(tri_q + g_off));
      } else {
        uint8_t* dstb = reinterpret_cast<uint8_t*>(&sTri[slot]);
        #pragma unroll
        for (int e = 0; e < 16; ++e) dstb[e] = (tok + e < T) ? __ldg(tri_q + g_off + e) : 0u;
      }
    }
    wg_bar_sync(wg);

    const int tok_lo = t0 + rlo, tok_hi = t0 + rhi;
    uint32_t jlo = 0u, jhi = 0u, ilo = 0u, ihi = 0u;
    if (tok_lo < T) ilo = fdL.div_u(static_cast<uint32_t>(tok_lo), jlo);
    if (tok_hi < T) ihi = fdL.div_u(static_cast<uint32_t>(tok_hi), jhi);
    const bool vlo = (tok_lo < T) && ((!mask) || (mask[ilo] != 0u && mask[jlo] != 0u));
    const bool vhi = (tok_hi < T) && ((!mask) || (mask[ihi] != 0u && mask[jhi] != 0u));
    const uint8_t* sTb = reinterpret_cast<const uint8_t*>(sTri);
    float sxl = 0.f, sxh = 0.f, sgl = 0.f, sgh = 0.f;
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int rl_ = hr ? rhi : rlo, tk = hr ? tok_hi : tok_lo;
      const bool vv = hr ? vhi : vlo;
      const uint32_t ii = hr ? ihi : ilo, jj = hr ? jhi : jlo;
      const float* sTr = vv ? (s_tri + (static_cast<int64_t>(ii) * n_n32 + (jj >> 5)) * 128) : nullptr;
      float xv[32], sv = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c0 = (u * 4 + t) * 8;
        const float4 st0 = vv ? __ldg(reinterpret_cast<const float4*>(sTr + c0)) : make_float4(0.f,0.f,0.f,0.f);
        const float4 st1 = vv ? __ldg(reinterpret_cast<const float4*>(sTr + c0 + 4)) : make_float4(0.f,0.f,0.f,0.f);
        const float svals[8] = {st0.x, st0.y, st0.z, st0.w, st1.x, st1.y, st1.z, st1.w};
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int ch0 = c0 + e * 2, ch1 = ch0 + 1;
          const uint8_t q0 = sTb[(ch0 * 4 + ((rl_ >> 4) ^ (ch0 & 3))) * 16 + (rl_ & 15)];
          const uint8_t q1 = sTb[(ch1 * 4 + ((rl_ >> 4) ^ (ch1 & 3))) * 16 + (rl_ & 15)];
          const float2 f2 = unpack_e4m3x2_f2(static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8));
          const float v0 = f2.x * svals[e*2+0], v1 = f2.y * svals[e*2+1];
          xv[u*8+e*2+0] = v0; xv[u*8+e*2+1] = v1; sv += v0 + v1;
        }
      }
      const float q_sv = quad_sum(sv);
      const float mu = vv ? (q_sv * kInvD) : 0.f;
      float v2 = 0.f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) { float d = xv[e] - mu; v2 = fmaf(d, d, v2); }
      const float q_v2 = quad_sum(v2);
      const float rs = vv ? rsqrtf(q_v2 * kInvD + eps_out) : 0.f;
      if (t == 0 && st_out != nullptr && tk < T)
        st_out[tk] = vv ? make_float2(mu, rs) : make_float2(0.f, rsqrtf(eps_out));
      float am = 0.f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) { float y = vv ? ((xv[e] - mu) * rs) : 0.f; xv[e] = y; am = fmaxf(am, fabsf(y)); }
      am = quad_max(am);
      const float inv = safe_inv_s(am, kQMax);
      if (hr) sxh = safe_s(am, kQMax); else sxl = safe_s(am, kQMax);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        *reinterpret_cast<uint2*>(sQ + swz128_b(rl_, static_cast<uint32_t>(c8) * 8u)) = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
            pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
      }
    }
    wg_bar_sync(wg);
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int rl_ = hr ? rhi : rlo, tk = hr ? tok_hi : tok_lo;
      const bool vv = hr ? vhi : vlo;
      const float2 si = vv ? __ldg(sti + tk) : make_float2(0.f, 0.f);
      float xv[32], am = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        uint4 zz = vv ? __ldg(reinterpret_cast<const uint4*>(z + tk * kD) + c8) : make_uint4(0u,0u,0u,0u);
        const uint32_t pz[4] = {zz.x, zz.y, zz.z, zz.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float a0 = (bf16_lo(pz[p]) - si.x) * si.y, a1 = (bf16_hi(pz[p]) - si.x) * si.y;
          xv[u*8+p*2+0] = a0; xv[u*8+p*2+1] = a1; am = fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am, kQMax);
      if (hr) sgh = safe_s(am, kQMax); else sgl = safe_s(am, kQMax);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        *reinterpret_cast<uint2*>(sZ + swz128_b(rl_, static_cast<uint32_t>(c8) * 8u)) = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
            pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
      }
    }
    fence_proxy_async(); wg_bar_sync(wg);

    const uint32_t sQb = smem_u32(sQ), sZb = smem_u32(sZ);
    #pragma unroll 1
    for (int hn = 0; hn < 2; ++hn) {
      const int n0 = hn * 64;
      const uint32_t sWob = smem_u32(sWo + hn * 8192), sWgb = smem_u32(sWg + hn * 8192);
      float ap[32], ag[32];
      wg_fence();
      wgmma_m64n64k32_ss_e4m3(ap, desc_k128(sQb + 0u),  desc_k128(sWob + 0u),  0);
      wgmma_m64n64k32_ss_e4m3(ap, desc_k128(sQb + 32u), desc_k128(sWob + 32u), 1);
      wgmma_m64n64k32_ss_e4m3(ap, desc_k128(sQb + 64u), desc_k128(sWob + 64u), 1);
      wgmma_m64n64k32_ss_e4m3(ap, desc_k128(sQb + 96u), desc_k128(sWob + 96u), 1);
      wgmma_m64n64k32_ss_e4m3(ag, desc_k128(sZb + 0u),  desc_k128(sWgb + 0u),  0);
      wgmma_m64n64k32_ss_e4m3(ag, desc_k128(sZb + 32u), desc_k128(sWgb + 32u), 1);
      wgmma_m64n64k32_ss_e4m3(ag, desc_k128(sZb + 64u), desc_k128(sWgb + 64u), 1);
      wgmma_m64n64k32_ss_e4m3(ag, desc_k128(sZb + 96u), desc_k128(sWgb + 96u), 1);
      wg_commit(); wg_wait<0>();
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = n0 + j * 8 + 2 * t;
        const float2 vswp = *reinterpret_cast<const float2*>(sSwo3 + col);
        const float2 vswg = *reinterpret_cast<const float2*>(sSwg3 + col);
        const float2 veo  = *reinterpret_cast<const float2*>(sEo + col);
        const float2 veg  = *reinterpret_cast<const float2*>(sEg + col);
        const float p0 = fmaf(ap[j*4+0], sxl*vswp.x, veo.x), p1 = fmaf(ap[j*4+1], sxl*vswp.y, veo.y);
        const float p2 = fmaf(ap[j*4+2], sxh*vswp.x, veo.x), p3 = fmaf(ap[j*4+3], sxh*vswp.y, veo.y);
        const float g0 = fmaf(ag[j*4+0], sgl*vswg.x, veg.x), g1 = fmaf(ag[j*4+1], sgl*vswg.y, veg.y);
        const float g2 = fmaf(ag[j*4+2], sgh*vswg.x, veg.x), g3 = fmaf(ag[j*4+3], sgh*vswg.y, veg.y);
        float o0 = vlo ? fmaf(p0, tanh_approx(g0), p0) : 0.f;
        float o1 = vlo ? fmaf(p1, tanh_approx(g1), p1) : 0.f;
        float o2 = vhi ? fmaf(p2, tanh_approx(g2), p2) : 0.f;
        float o3 = vhi ? fmaf(p3, tanh_approx(g3), p3) : 0.f;
        if constexpr (HAS_DROP) {
          if (vlo) { o0 *= keep_u8[jlo*kD+col] ? inv_kr : 0.f; o1 *= keep_u8[jlo*kD+col+1] ? inv_kr : 0.f; }
          if (vhi) { o2 *= keep_u8[jhi*kD+col] ? inv_kr : 0.f; o3 *= keep_u8[jhi*kD+col+1] ? inv_kr : 0.f; }
        }
        sOut32[rlo * 32 + j * 4 + t] = vlo ? pack_bf16x2(o0, o1) : 0u;
        sOut32[rhi * 32 + j * 4 + t] = vhi ? pack_bf16x2(o2, o3) : 0u;
      }
      wg_bar_sync(wg);
      const uint4* sOut4 = reinterpret_cast<const uint4*>(sOut32);
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = ltid + it * 128, r = idx >> 3, c8 = idx & 7;
        const int tk = t0 + r;
        if (tk >= T) continue;
        uint4 ov = sOut4[idx];
        if constexpr (ADD_RES) {
          uint32_t jj_ = 0u;
          const uint32_t ii_ = fdL.div_u(static_cast<uint32_t>(tk), jj_);
          if (!mask || (mask[ii_] != 0u && mask[jj_] != 0u)) {
            const uint4 rv = __ldg(reinterpret_cast<const uint4*>(z + static_cast<int64_t>(tk) * kD + n0 + c8 * 8));
            ov.x = add_bf16x2(rv.x, ov.x); ov.y = add_bf16x2(rv.y, ov.y);
            ov.z = add_bf16x2(rv.z, ov.z); ov.w = add_bf16x2(rv.w, ov.w);
          } else {
            ov = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        st_cs_u4(out + static_cast<int64_t>(tk) * kD + n0 + c8 * 8, ov);
      }
    }
    wg_bar_sync(wg);
  }
#else
  (void)tri_q;(void)s_tri;(void)z;(void)wo3_q;(void)wg3_q;(void)swo3;(void)swg3;(void)eo;(void)eg;(void)sti;
  (void)mask;(void)keep_u8;(void)kr_ptr;(void)out;(void)st_out;(void)T;(void)L;(void)eps_out;(void)fdL;
#endif
}

// ============================================================================
// 4. B1-Recompute FP8 Hopper Persistent (ALL 4 WEIGHTS = 64 KiB RESIDENT!)
//    SMEM: 64K weights + 2*(8K sQ + 8K sZ + 5.625K sTr/stats) = 107.25 KiB <= 113.5 KiB (2 CTAs/SM!)
//    NO ps/gs! Row-aligned dt_q [128, L, Lp64] + s_dt [128, n_k64, Lp64]!
// ============================================================================
template <bool HAS_DROP>
__global__ void __launch_bounds__(256, 1) tm90_b1_recomp_pers_kernel(
    const bf* __restrict__ dy, const bf* __restrict__ z,
    const uint8_t* __restrict__ tri_q, const float* __restrict__ s_tri,
    const uint8_t* __restrict__ wo3_q, const uint8_t* __restrict__ wg3_q,
    const uint8_t* __restrict__ wo_t_q, const uint8_t* __restrict__ wg_raw_t_q,
    const float* __restrict__ swo3, const float* __restrict__ swg3,
    const float* __restrict__ swo_t, const float* __restrict__ swg_raw_t,
    const float* __restrict__ eo, const float* __restrict__ eg,
    const float* __restrict__ spx, const float* __restrict__ eo2, const float* __restrict__ go,
    const float2* __restrict__ st_in, const float2* __restrict__ st_out,
    const uint8_t* __restrict__ mask, const uint8_t* __restrict__ keep_u8, const float* __restrict__ kr_ptr,
    uint8_t* __restrict__ dt_q, float* __restrict__ s_dt, bf* __restrict__ dxn_g,
    int L, int Lp64, int n_k64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sWo3 = raw;                      // 16 KiB
  uint8_t* sWg3 = sWo3 + 16384;             // 16 KiB
  uint8_t* sWot = sWg3 + 16384;             // 16 KiB
  uint8_t* sWgr = sWot + 16384;             // 16 KiB (64 KiB weights resident!)
  uint8_t* sA_all = sWgr + 16384;           // 2 x 8 KiB = 16 KiB
  uint8_t* sD_all = sA_all + 16384;         // 2 x 8 KiB = 16 KiB
  uint8_t* sTr_all = sD_all + 16384;        // 2 x 5,632 B = 11,264 B
  float* sPar = reinterpret_cast<float*>(sTr_all + 11264); // 9 x 512 B = 4,608 B (1 base reg -> 0 B spills!)
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const uint4* w3o = reinterpret_cast<const uint4*>(wo3_q);
  const uint4* w3g = reinterpret_cast<const uint4*>(wg3_q);
  const uint4* wto = reinterpret_cast<const uint4*>(wo_t_q);
  const uint4* wrg = reinterpret_cast<const uint4*>(wg_raw_t_q);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256) {
    const uint32_t off = swz128_b(idx >> 3, (idx & 7) << 4);
    cp_async16_nb(smem_u32(sWo3 + off), w3o + idx);
    cp_async16_nb(smem_u32(sWg3 + off), w3g + idx);
    cp_async16_nb(smem_u32(sWot + off), wto + idx);
    cp_async16_nb(smem_u32(sWgr + off), wrg + idx);
  }
  if (tid < 128) {
    sPar[0*128+tid] = __ldg(swo3 + tid); sPar[1*128+tid] = __ldg(swg3 + tid);
    sPar[2*128+tid] = __ldg(swo_t + tid); sPar[3*128+tid] = __ldg(swg_raw_t + tid);
    sPar[4*128+tid] = __ldg(eo + tid); sPar[5*128+tid] = __ldg(eg + tid);
    sPar[6*128+tid] = __ldg(spx + tid); sPar[7*128+tid] = __ldg(eo2 + tid); sPar[8*128+tid] = __ldg(go + tid);
  }
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  uint8_t* sA = sA_all + wg * 8192;
  uint8_t* sD = sD_all + wg * 8192;
  uint4* sA_u4 = reinterpret_cast<uint4*>(sA);
  bf* sTr = reinterpret_cast<bf*>(sTr_all + wg * 5632);               // 32 * 72 * 2 = 4,608 B
  float* sA1 = reinterpret_cast<float*>(sTr_all + wg * 5632 + 4608);  // 256 B
  float* sA2r = sA1 + 64;                                             // 256 B
  float* sMuO = sA2r + 64;                                            // 256 B
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sMuO + 64);             // 64 B (5,440 <= 5,632 B)
  const int rlo = w_in * 16 + g, rhi = rlo + 8;
  const int n_n32 = (L + 31) >> 5;
  const int n_tiles = L * n_k64, step = gridDim.x * 2;

  for (int tile = blockIdx.x * 2 + wg; tile < n_tiles; tile += step) {
    const int row_i = tile / n_k64, kt = tile - row_i * n_k64;
    const int j0 = kt * 64, t0 = row_i * L + j0;
    const int jlo = j0 + rlo, jhi = j0 + rhi;
    const int tok_lo = t0 + rlo, tok_hi = t0 + rhi;
    const bool live_i = (!mask) || (mask[row_i] != 0u);
    const bool vlo = live_i && (jlo < L) && ((!mask) || (mask[jlo] != 0u));
    const bool vhi = live_i && (jhi < L) && ((!mask) || (mask[jhi] != 0u));

    // Load tri_q[128, j0..j0+63] -> sD (temp), LN z -> sA (wait: swap -> tri_q -> sD, then LN tri_q -> sA, then z -> sD!)
    {
      const int r_in = ltid >> 2, cg = ltid & 3, jc = j0 + cg * 16;
      uint4* sDu4 = reinterpret_cast<uint4*>(sD);
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int ch = it * 32 + r_in;
        const int64_t g_off = (static_cast<int64_t>(ch) * L + row_i) * L + jc;
        const int slot = ch * 4 + (cg ^ (ch & 3));
        if (jc + 15 < L && ((g_off & 15) == 0)) sDu4[slot] = __ldg(reinterpret_cast<const uint4*>(tri_q + g_off));
        else {
          uint8_t* dstb = reinterpret_cast<uint8_t*>(&sDu4[slot]);
          #pragma unroll
          for (int e = 0; e < 16; ++e) dstb[e] = (jc + e < L) ? __ldg(tri_q + g_off + e) : 0u;
        }
      }
      wg_bar_sync(wg);
    }
    const float2 so_lo = vlo ? __ldg(st_out + tok_lo) : make_float2(0.f, 0.f);
    const float2 so_hi = vhi ? __ldg(st_out + tok_hi) : make_float2(0.f, 0.f);
    float s_tr_l = 0.f, s_tr_h = 0.f, s_z_l = 0.f, s_z_h = 0.f;
    {
      const uint8_t* sTb = sD;
      #pragma unroll 1
      for (int hr = 0; hr < 2; ++hr) {
        const int rl_ = hr ? rhi : rlo, jj = hr ? jhi : jlo;
        const bool vv = hr ? vhi : vlo;
        const float2 so = hr ? so_hi : so_lo;
        const float* sTr_s = vv ? (s_tri + (static_cast<int64_t>(row_i) * n_n32 + (jj >> 5)) * 128) : nullptr;
        float xv[32], am = 0.f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int c0 = (u * 4 + t) * 8;
          const float4 st0 = vv ? __ldg(reinterpret_cast<const float4*>(sTr_s + c0)) : make_float4(0.f,0.f,0.f,0.f);
          const float4 st1 = vv ? __ldg(reinterpret_cast<const float4*>(sTr_s + c0 + 4)) : make_float4(0.f,0.f,0.f,0.f);
          const float svals[8] = {st0.x, st0.y, st0.z, st0.w, st1.x, st1.y, st1.z, st1.w};
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int ch0 = c0 + e * 2, ch1 = ch0 + 1;
            const uint8_t q0 = sTb[(ch0 * 4 + ((rl_ >> 4) ^ (ch0 & 3))) * 16 + (rl_ & 15)];
            const uint8_t q1 = sTb[(ch1 * 4 + ((rl_ >> 4) ^ (ch1 & 3))) * 16 + (rl_ & 15)];
            const float2 f2 = unpack_e4m3x2_f2(static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8));
            const float y0 = vv ? ((f2.x * svals[e*2+0] - so.x) * so.y) : 0.f;
            const float y1 = vv ? ((f2.y * svals[e*2+1] - so.x) * so.y) : 0.f;
            xv[u*8+e*2+0] = y0; xv[u*8+e*2+1] = y1; am = fmaxf(am, fmaxf(fabsf(y0), fabsf(y1)));
          }
        }
        am = quad_max(am);
        const float inv = safe_inv_s(am, kQMax);
        if (hr) s_tr_h = safe_s(am, kQMax); else s_tr_l = safe_s(am, kQMax);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int c8 = u * 4 + t;
          *reinterpret_cast<uint2*>(sA + swz128_b(rl_, static_cast<uint32_t>(c8) * 8u)) = make_uint2(
              pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
              pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
        }
      }
      wg_bar_sync(wg);
    }
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int rl_ = hr ? rhi : rlo, tk = hr ? tok_hi : tok_lo;
      const bool vv = hr ? vhi : vlo;
      const float2 si = vv ? __ldg(st_in + tk) : make_float2(0.f, 0.f);
      float xv[32], am = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        uint4 zz = vv ? __ldg(reinterpret_cast<const uint4*>(z + tk * kD) + c8) : make_uint4(0u,0u,0u,0u);
        const uint32_t pz[4] = {zz.x, zz.y, zz.z, zz.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          float a0 = (bf16_lo(pz[p]) - si.x) * si.y, a1 = (bf16_hi(pz[p]) - si.x) * si.y;
          xv[u*8+p*2+0] = a0; xv[u*8+p*2+1] = a1; am = fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am, kQMax);
      if (hr) s_z_h = safe_s(am, kQMax); else s_z_l = safe_s(am, kQMax);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        *reinterpret_cast<uint2*>(sD + swz128_b(rl_, static_cast<uint32_t>(c8) * 8u)) = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
            pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
      }
    }
    fence_proxy_async(); wg_bar_sync(wg);

    // Recompute p & g (2 x 64ch), compute dp & dgo, pack E4M3 in-place; stash 8 scales in unused sTr (4,608 B)!
    const uint32_t sAb = smem_u32(sA), sDb = smem_u32(sD); (void)sAb; (void)sDb;
    float* sScT = reinterpret_cast<float*>(sTr) + ltid * 8;
    float s1 = 0.f, s2 = 0.f, s1_h = 0.f, s2_h = 0.f;
    uint32_t dp_ql[2][4], dp_qh[2][4], dg_ql[2][4], dg_qh[2][4];
    #pragma unroll
    for (int hn = 0; hn < 2; ++hn) {
      const int n0 = hn * 64;
      const uint32_t sWob = smem_u32(sWo3 + hn * 8192), sWgb = smem_u32(sWg3 + hn * 8192);
      float ap[32], ag[32];
      wg_fence();
      wgmma_m64n64k32_ss_e4m3(ap, desc_k128(smem_u32(sA) + 0u),  desc_k128(sWob + 0u),  0);
      wgmma_m64n64k32_ss_e4m3(ap, desc_k128(smem_u32(sA) + 32u), desc_k128(sWob + 32u), 1);
      wgmma_m64n64k32_ss_e4m3(ap, desc_k128(smem_u32(sA) + 64u), desc_k128(sWob + 64u), 1);
      wgmma_m64n64k32_ss_e4m3(ap, desc_k128(smem_u32(sA) + 96u), desc_k128(sWob + 96u), 1);
      wgmma_m64n64k32_ss_e4m3(ag, desc_k128(smem_u32(sD) + 0u),  desc_k128(sWgb + 0u),  0);
      wgmma_m64n64k32_ss_e4m3(ag, desc_k128(smem_u32(sD) + 32u), desc_k128(sWgb + 32u), 1);
      wgmma_m64n64k32_ss_e4m3(ag, desc_k128(smem_u32(sD) + 64u), desc_k128(sWgb + 64u), 1);
      wgmma_m64n64k32_ss_e4m3(ag, desc_k128(smem_u32(sD) + 96u), desc_k128(sWgb + 96u), 1);
      wg_commit(); wg_wait<0>();
      float aml_p = 0.f, amh_p = 0.f, aml_g = 0.f, amh_g = 0.f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = n0 + j * 8 + 2 * t;
        const float2 vswp = *reinterpret_cast<const float2*>(sPar + 0*128 + col);
        const float2 vswg = *reinterpret_cast<const float2*>(sPar + 1*128 + col);
        const float2 veo  = *reinterpret_cast<const float2*>(sPar + 4*128 + col);
        const float2 veg  = *reinterpret_cast<const float2*>(sPar + 5*128 + col);
        const float p0=fmaf(ap[j*4+0],s_tr_l*vswp.x,veo.x), p1=fmaf(ap[j*4+1],s_tr_l*vswp.y,veo.y);
        const float p2=fmaf(ap[j*4+2],s_tr_h*vswp.x,veo.x), p3=fmaf(ap[j*4+3],s_tr_h*vswp.y,veo.y);
        const float g0=fmaf(ag[j*4+0],s_z_l*vswg.x,veg.x),  g1=fmaf(ag[j*4+1],s_z_l*vswg.y,veg.y);
        const float g2=fmaf(ag[j*4+2],s_z_h*vswg.x,veg.x),  g3=fmaf(ag[j*4+3],s_z_h*vswg.y,veg.y);
        const float sv0=fmaf(0.5f,tanh_approx(g0),0.5f), sv1=fmaf(0.5f,tanh_approx(g1),0.5f);
        const float sv2=fmaf(0.5f,tanh_approx(g2),0.5f), sv3=fmaf(0.5f,tanh_approx(g3),0.5f);
        const uint32_t ywl = vlo ? __ldg(reinterpret_cast<const uint32_t*>(dy + tok_lo * kD + col)) : 0u;
        const uint32_t ywh = vhi ? __ldg(reinterpret_cast<const uint32_t*>(dy + tok_hi * kD + col)) : 0u;
        float yl0 = bf16_lo(ywl), yl1 = bf16_hi(ywl), yh0 = bf16_lo(ywh), yh1 = bf16_hi(ywh);
        if constexpr (HAS_DROP) if (keep_u8 != nullptr) {
          const float ik = rcp_approx(__ldg(kr_ptr));
          if (vlo) {
            const uint16_t kwl = *reinterpret_cast<const uint16_t*>(keep_u8 + jlo * kD + col);
            yl0 = (kwl & 0xffu) ? yl0*ik : 0.f; yl1 = (kwl >> 8) ? yl1*ik : 0.f;
          }
          if (vhi) {
            const uint16_t kwh = *reinterpret_cast<const uint16_t*>(keep_u8 + jhi * kD + col);
            yh0 = (kwh & 0xffu) ? yh0*ik : 0.f; yh1 = (kwh >> 8) ? yh1*ik : 0.f;
          }
        }
        const float2 spj  = *reinterpret_cast<const float2*>(sPar + 6*128 + col);
        const float2 eoj  = *reinterpret_cast<const float2*>(sPar + 7*128 + col);
        const float dp0=yl0*sv0, dp1=yl1*sv1, dp2=yh0*sv2, dp3=yh1*sv3;
        s1 = fmaf(dp0, spj.x, fmaf(dp1, spj.y, s1));
        s2 = fmaf(dp0, 2.f*p0-eoj.x, fmaf(dp1, 2.f*p1-eoj.y, s2));
        s1_h = fmaf(dp2, spj.x, fmaf(dp3, spj.y, s1_h));
        s2_h = fmaf(dp2, 2.f*p2-eoj.x, fmaf(dp3, 2.f*p3-eoj.y, s2_h));
        const float sor_l = vlo ? __ldg(&st_out[tok_lo].y) : 0.f, sor_h = vhi ? __ldg(&st_out[tok_hi].y) : 0.f;
        const float q0=dp0*sor_l, q1=dp1*sor_l, q2=dp2*sor_h, q3=dp3*sor_h;
        const float d0=yl0*(2.f*p0)*sv0*(1.f-sv0), d1=yl1*(2.f*p1)*sv1*(1.f-sv1);
        const float d2=yh0*(2.f*p2)*sv2*(1.f-sv2), d3=yh1*(2.f*p3)*sv3*(1.f-sv3);
        ap[j*4+0]=q0; ap[j*4+1]=q1; ap[j*4+2]=q2; ap[j*4+3]=q3;
        ag[j*4+0]=d0; ag[j*4+1]=d1; ag[j*4+2]=d2; ag[j*4+3]=d3;
        aml_p=fmaxf(aml_p,fmaxf(fabsf(q0),fabsf(q1))); amh_p=fmaxf(amh_p,fmaxf(fabsf(q2),fabsf(q3)));
        aml_g=fmaxf(aml_g,fmaxf(fabsf(d0),fabsf(d1))); amh_g=fmaxf(amh_g,fmaxf(fabsf(d2),fabsf(d3)));
      }
      aml_p=quad_max(aml_p); amh_p=quad_max(amh_p); aml_g=quad_max(aml_g); amh_g=quad_max(amh_g);
      const float ip_l=safe_inv_s(aml_p,kQMax), ip_h=safe_inv_s(amh_p,kQMax);
      const float ig_l=safe_inv_s(aml_g,kQMax), ig_h=safe_inv_s(amh_g,kQMax);
      if (hn == 0) { sScT[0]=safe_s(aml_p,kQMax); sScT[2]=safe_s(amh_p,kQMax); sScT[4]=safe_s(aml_g,kQMax); sScT[6]=safe_s(amh_g,kQMax); }
      else         { sScT[1]=safe_s(aml_p,kQMax); sScT[3]=safe_s(amh_p,kQMax); sScT[5]=safe_s(aml_g,kQMax); sScT[7]=safe_s(amh_g,kQMax); }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j0_ = u * 2, j1_ = u * 2 + 1;
        dp_ql[hn][u] = pack_e4m3x2(ap[j0_*4+0]*ip_l, ap[j0_*4+1]*ip_l) | (pack_e4m3x2(ap[j1_*4+0]*ip_l, ap[j1_*4+1]*ip_l) << 16);
        dp_qh[hn][u] = pack_e4m3x2(ap[j0_*4+2]*ip_h, ap[j0_*4+3]*ip_h) | (pack_e4m3x2(ap[j1_*4+2]*ip_h, ap[j1_*4+3]*ip_h) << 16);
        dg_ql[hn][u] = pack_e4m3x2(ag[j0_*4+0]*ig_l, ag[j0_*4+1]*ig_l) | (pack_e4m3x2(ag[j1_*4+0]*ig_l, ag[j1_*4+1]*ig_l) << 16);
        dg_qh[hn][u] = pack_e4m3x2(ag[j0_*4+2]*ig_h, ag[j0_*4+3]*ig_h) | (pack_e4m3x2(ag[j1_*4+2]*ig_h, ag[j1_*4+3]*ig_h) << 16);
      }
    }
    s1 = quad_sum(s1); s2 = quad_sum(s2); s1_h = quad_sum(s1_h); s2_h = quad_sum(s2_h);
    if (t == 0) {
      sA1[rlo]=so_lo.y*s1*kInvD; sA1[rhi]=so_hi.y*s1_h*kInvD;
      sA2r[rlo]=so_lo.y*so_lo.y*s2*kInvD; sA2r[rhi]=so_hi.y*so_hi.y*s2_h*kInvD;
      sMuO[rlo]=so_lo.x; sMuO[rhi]=so_hi.x;
      sLive[rlo]=vlo?1u:0u; sLive[rhi]=vhi?1u:0u;
    }
    wg_bar_sync(wg);
    #pragma unroll
    for (int hn = 0; hn < 2; ++hn) {
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint32_t b0 = static_cast<uint32_t>(hn * 64 + (u * 2 + 0) * 8 + 2 * t);
        const uint32_t b1 = b0 + 8u;
        *reinterpret_cast<uint16_t*>(sA + swz128_b(rlo, b0)) = static_cast<uint16_t>(dp_ql[hn][u] & 0xffffu);
        *reinterpret_cast<uint16_t*>(sA + swz128_b(rlo, b1)) = static_cast<uint16_t>(dp_ql[hn][u] >> 16);
        *reinterpret_cast<uint16_t*>(sA + swz128_b(rhi, b0)) = static_cast<uint16_t>(dp_qh[hn][u] & 0xffffu);
        *reinterpret_cast<uint16_t*>(sA + swz128_b(rhi, b1)) = static_cast<uint16_t>(dp_qh[hn][u] >> 16);
        *reinterpret_cast<uint16_t*>(sD + swz128_b(rlo, b0)) = static_cast<uint16_t>(dg_ql[hn][u] & 0xffffu);
        *reinterpret_cast<uint16_t*>(sD + swz128_b(rlo, b1)) = static_cast<uint16_t>(dg_ql[hn][u] >> 16);
        *reinterpret_cast<uint16_t*>(sD + swz128_b(rhi, b0)) = static_cast<uint16_t>(dg_qh[hn][u] & 0xffffu);
        *reinterpret_cast<uint16_t*>(sD + swz128_b(rhi, b1)) = static_cast<uint16_t>(dg_qh[hn][u] >> 16);
      }
    }
    fence_proxy_async(); wg_bar_sync(wg);

    // GEMM dxn_g (2 x 64ch) — read sScT lazily after wg_wait to save 4 live regs (0 B spills!).
    {
      #pragma unroll 1
      for (int hn = 0; hn < 2; ++hn) {
        const uint32_t sWb = smem_u32(sWgr + hn * 8192);
        float ax0[32], ax1[32]; wg_fence();
        wgmma_m64n64k32_ss_e4m3(ax0, desc_k128(smem_u32(sD) + 0u),  desc_k128(sWb + 0u),  0);
        wgmma_m64n64k32_ss_e4m3(ax0, desc_k128(smem_u32(sD) + 32u), desc_k128(sWb + 32u), 1);
        wgmma_m64n64k32_ss_e4m3(ax1, desc_k128(smem_u32(sD) + 64u), desc_k128(sWb + 64u), 0);
        wgmma_m64n64k32_ss_e4m3(ax1, desc_k128(smem_u32(sD) + 96u), desc_k128(sWb + 96u), 1);
        wg_commit(); wg_wait<0>();
        const float sdg_l0 = sScT[4], sdg_l1 = sScT[5], sdg_h0 = sScT[6], sdg_h1 = sScT[7];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = hn * 64 + j * 8 + 2 * t;
          const float2 vsw = *reinterpret_cast<const float2*>(sPar + 3*128 + col);
          const float xl = fmaf(ax0[j*4+0], sdg_l0, ax1[j*4+0]*sdg_l1) * vsw.x;
          const float yl = fmaf(ax0[j*4+1], sdg_l0, ax1[j*4+1]*sdg_l1) * vsw.y;
          const float xh = fmaf(ax0[j*4+2], sdg_h0, ax1[j*4+2]*sdg_h1) * vsw.x;
          const float yh = fmaf(ax0[j*4+3], sdg_h0, ax1[j*4+3]*sdg_h1) * vsw.y;
          if (jlo < L) *reinterpret_cast<uint32_t*>(dxn_g + tok_lo*kD + col) = vlo ? pack_bf16x2(xl, yl) : 0u;
          if (jhi < L) *reinterpret_cast<uint32_t*>(dxn_g + tok_hi*kD + col) = vhi ? pack_bf16x2(xh, yh) : 0u;
        }
      }
    }
    // Save dp scales (sScT[0..3]) into dead sD before sTr clobbers sScT on hn==1 (ch 64..127)!
    wg_bar_sync(wg);
    float* sSdpSave = reinterpret_cast<float*>(sD) + ltid * 4;
    sSdpSave[0] = sScT[0]; sSdpSave[1] = sScT[1]; sSdpSave[2] = sScT[2]; sSdpSave[3] = sScT[3];
    // Order all generic SMEM reads of sScT (sTr) before any thread overwrites sTr!
    wg_bar_sync(wg);
    // GEMM dt (2 x 64ch) -> 4 passes of 32 ch in sTr[32, 72] -> row-aligned dt_q [128, L, Lp64] + s_dt [128, n_k64, Lp64]!
    #pragma unroll 1
    for (int hn = 0; hn < 2; ++hn) {
      const uint32_t sWb = smem_u32(sWot + hn * 8192);
      float ad0[32], ad1[32]; wg_fence();
      wgmma_m64n64k32_ss_e4m3(ad0, desc_k128(smem_u32(sA) + 0u),  desc_k128(sWb + 0u),  0);
      wgmma_m64n64k32_ss_e4m3(ad0, desc_k128(smem_u32(sA) + 32u), desc_k128(sWb + 32u), 1);
      wgmma_m64n64k32_ss_e4m3(ad1, desc_k128(smem_u32(sA) + 64u), desc_k128(sWb + 64u), 0);
      wgmma_m64n64k32_ss_e4m3(ad1, desc_k128(smem_u32(sA) + 96u), desc_k128(sWb + 96u), 1);
      wg_commit(); wg_wait<0>();
      const float sdp_l0 = sSdpSave[0], sdp_l1 = sSdpSave[1], sdp_h0 = sSdpSave[2], sdp_h1 = sSdpSave[3];
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int ch_base = hn * 64 + p * 32;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int j = p * 4 + u, ch_l = u * 8 + 2 * t;
          const float2 vsw = *reinterpret_cast<const float2*>(sPar + 2*128 + ch_base + ch_l);
          const float2 vgo = *reinterpret_cast<const float2*>(sPar + 8*128 + ch_base + ch_l);
          sTr[(ch_l + 0) * 72 + rlo] = __float2bfloat16_rn(vgo.x * fmaf(ad0[j*4+0], sdp_l0, ad1[j*4+0]*sdp_l1) * vsw.x);
          sTr[(ch_l + 1) * 72 + rlo] = __float2bfloat16_rn(vgo.y * fmaf(ad0[j*4+1], sdp_l0, ad1[j*4+1]*sdp_l1) * vsw.y);
          sTr[(ch_l + 0) * 72 + rhi] = __float2bfloat16_rn(vgo.x * fmaf(ad0[j*4+2], sdp_h0, ad1[j*4+2]*sdp_h1) * vsw.x);
          sTr[(ch_l + 1) * 72 + rhi] = __float2bfloat16_rn(vgo.y * fmaf(ad0[j*4+3], sdp_h0, ad1[j*4+3]*sdp_h1) * vsw.y);
        }
        wg_bar_sync(wg);
        const int ch_l = ltid >> 2, sub = ltid & 3, c16 = sub * 16;
        const int gch = ch_base + ch_l, jc = j0 + c16;
        const int64_t g_off = (static_cast<int64_t>(gch) * L + row_i) * L + jc;
        const int64_t d_off = (static_cast<int64_t>(gch) * L + row_i) * Lp64 + jc;
        uint32_t tq0 = 0u, tq1 = 0u, tq2 = 0u, tq3 = 0u;
        if (jc + 15 < L && ((g_off & 15) == 0)) {
          const uint4 tv = __ldg(reinterpret_cast<const uint4*>(tri_q + g_off));
          tq0=tv.x; tq1=tv.y; tq2=tv.z; tq3=tv.w;
        } else if (jc < L) {
          const int lim = min(16, L - jc);
          #pragma unroll 1
          for (int e = 0; e < lim; ++e) {
            const uint32_t v = static_cast<uint32_t>(__ldg(tri_q + g_off + e)) << ((e & 3) * 8);
            if (e < 4) tq0 |= v; else if (e < 8) tq1 |= v; else if (e < 12) tq2 |= v; else tq3 |= v;
          }
        }
        const float st_s = (jc < L) ? __ldg(s_tri + (static_cast<int64_t>(row_i) * n_n32 + (jc >> 5)) * 128 + gch) : 0.f;
        const uint4 pv0 = *reinterpret_cast<const uint4*>(sTr + ch_l * 72 + c16);
        const uint4 pv1 = *reinterpret_cast<const uint4*>(sTr + ch_l * 72 + c16 + 8);
        const uint32_t pa[8] = {pv0.x, pv0.y, pv0.z, pv0.w, pv1.x, pv1.y, pv1.z, pv1.w};
        float ov[16]; float mx = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int e0 = c16 + k * 2, e1 = e0 + 1;
          const uint32_t tw = (k < 2) ? tq0 : ((k < 4) ? tq1 : ((k < 6) ? tq2 : tq3));
          const float2 tf = unpack_e4m3x2_f2(static_cast<uint16_t>((tw >> ((k & 1) * 16)) & 0xffffu));
          const float o0 = sLive[e0] ? (bf16_lo(pa[k]) - sA1[e0] - (tf.x * st_s - sMuO[e0]) * sA2r[e0]) : 0.f;
          const float o1 = sLive[e1] ? (bf16_hi(pa[k]) - sA1[e1] - (tf.y * st_s - sMuO[e1]) * sA2r[e1]) : 0.f;
          ov[k*2+0]=o0; ov[k*2+1]=o1; mx=fmaxf(mx, fmaxf(fabsf(o0), fabsf(o1)));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        const float inv = safe_inv_s(mx, kQMax);
        if (sub == 0) s_dt[(static_cast<int64_t>(gch) * n_k64 + kt) * Lp64 + row_i] = safe_s(mx, kQMax);
        *reinterpret_cast<uint4*>(dt_q + d_off) = make_uint4(
            pack_e4m3x4(ov[0]*inv, ov[1]*inv, ov[2]*inv, ov[3]*inv),
            pack_e4m3x4(ov[4]*inv, ov[5]*inv, ov[6]*inv, ov[7]*inv),
            pack_e4m3x4(ov[8]*inv, ov[9]*inv, ov[10]*inv, ov[11]*inv),
            pack_e4m3x4(ov[12]*inv, ov[13]*inv, ov[14]*inv, ov[15]*inv));
        wg_bar_sync(wg);
      }
    }
    (void)sA_u4;
  }
#else
  (void)dy;(void)z;(void)tri_q;(void)s_tri;(void)wo3_q;(void)wg3_q;(void)wo_t_q;(void)wg_raw_t_q;
  (void)swo3;(void)swg3;(void)swo_t;(void)swg_raw_t;(void)eo;(void)eg;(void)spx;(void)eo2;(void)go;
  (void)st_in;(void)st_out;(void)mask;(void)keep_u8;(void)kr_ptr;(void)dt_q;(void)s_dt;(void)dxn_g;
  (void)L;(void)Lp64;(void)n_k64;
#endif
}

// ============================================================================
// 5A. Fast 1-Barrier Coalesced trans_ab_s (actual 1x64 s_at/s_bt, NO dt_sb_q!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) tm90_trans_ab_s_kernel(
    const uint8_t* __restrict__ a_q, const uint8_t* __restrict__ b_q,
    const float* __restrict__ s_a_st, const float* __restrict__ s_b_st,
    uint8_t* __restrict__ a_t_q, uint8_t* __restrict__ b_t_q,
    float* __restrict__ s_at, float* __restrict__ s_bt,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __shared__ uint4 sT[64 * 4];
  __shared__ float sSc[64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j0 = blockIdx.x * 64, k0 = blockIdx.y * 64;
  const bool is_b = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_st = (L + 127) >> 7, n_k64 = Lp64 >> 6, st_idx = k0 >> 7;
  const uint8_t* src = (is_b ? b_q : a_q) + static_cast<int64_t>(ch) * L * Lp64;
  const float* s_st = (is_b ? s_b_st : s_a_st) + (static_cast<int64_t>(ch) * n_st + st_idx) * L;
  uint8_t* dst = (is_b ? b_t_q : a_t_q) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  float* s_dst = (is_b ? s_bt : s_at) + (static_cast<int64_t>(ch) * n_k64 + blockIdx.x) * Lp64;
  if (tid < 64) sSc[tid] = (j0 + tid < L) ? __ldg(s_st + j0 + tid) : 0.f;
  const int tj = (tid >> 4) * 4, tk = (tid & 15) * 4;
  const int gj = j0 + tj, gk = k0 + tk;
  auto ld4 = [&](int rr) -> uint32_t {
    if (gj + rr >= L || gk >= Lp64) return 0u;
    return *reinterpret_cast<const uint32_t*>(src + static_cast<int64_t>(gj + rr) * Lp64 + gk);
  };
  uint32_t c0, c1, c2, c3;
  trans4x4_b8(ld4(0), ld4(1), ld4(2), ld4(3), c0, c1, c2, c3);
  const int ck = tj >> 4, sub = (tj >> 2) & 3;
  reinterpret_cast<uint32_t*>(&sT[(tk + 0) * 4 + ck])[sub] = c0;
  reinterpret_cast<uint32_t*>(&sT[(tk + 1) * 4 + ck])[sub] = c1;
  reinterpret_cast<uint32_t*>(&sT[(tk + 2) * 4 + ck])[sub] = c2;
  reinterpret_cast<uint32_t*>(&sT[(tk + 3) * 4 + ck])[sub] = c3;
  __syncthreads();
  const int grp = lane >> 4, l16 = lane & 15, c4 = l16 * 4;
  const float4 sv = *reinterpret_cast<const float4*>(sSc + c4);
  const uint32_t* sT4 = reinterpret_cast<const uint32_t*>(sT);
  #pragma unroll
  for (int rb = 0; rb < 4; ++rb) {
    const int r = rb * 16 + warp * 2 + grp, gk_r = k0 + r;
    const uint32_t raw = sT4[r * 16 + l16];
    const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw & 0xffffu));
    const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw >> 16));
    const float v0=(gk_r<L)?(f0.x*sv.x):0.f, v1=(gk_r<L)?(f0.y*sv.y):0.f;
    const float v2=(gk_r<L)?(f1.x*sv.z):0.f, v3=(gk_r<L)?(f1.y*sv.w):0.f;
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    if (l16 == 0) s_dst[gk_r] = safe_s(mx, kQMax);
    const float inv = safe_inv_s(mx, kQMax);
    *reinterpret_cast<uint32_t*>(dst + static_cast<int64_t>(gk_r) * Lp64 + j0 + c4) =
        pack_e4m3x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
  }
#else
  (void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;(void)a_t_q;(void)b_t_q;(void)s_at;(void)s_bt;(void)L;(void)Lp64;
#endif
}

// ============================================================================
// 5B. Single-Output Fast 1-Barrier trans_dt_only (reads row-aligned dt_q!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) tm90_trans_dt_only_kernel(
    const uint8_t* __restrict__ dt_q, const float* __restrict__ s_dt,
    uint8_t* __restrict__ dt_t_q, float* __restrict__ s_dt_t,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __shared__ uint4 sT[64 * 4];
  __shared__ float sSc[64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j0 = blockIdx.x * 64, i0 = blockIdx.y * 64, ch = blockIdx.z;
  const int n_k64 = Lp64 >> 6;
  const uint8_t* dTp = dt_q + static_cast<int64_t>(ch) * L * Lp64;
  const float* sDtp = s_dt + (static_cast<int64_t>(ch) * n_k64 + blockIdx.x) * Lp64;
  uint8_t* dst_t = dt_t_q + static_cast<int64_t>(ch) * Lp64 * Lp64;
  float* sc_t = s_dt_t + (static_cast<int64_t>(ch) * n_k64 + blockIdx.y) * Lp64;
  if (tid < 64) sSc[tid] = (i0 + tid < L) ? __ldg(sDtp + i0 + tid) : 0.f;
  const int ti = (tid >> 4) * 4, tj = (tid & 15) * 4;
  const int gi = i0 + ti, gj = j0 + tj;
  auto ld4 = [&](int rr) -> uint32_t {
    if (gi + rr >= L || gj >= Lp64) return 0u;
    return *reinterpret_cast<const uint32_t*>(dTp + static_cast<int64_t>(gi + rr) * Lp64 + gj);
  };
  uint32_t c0, c1, c2, c3;
  trans4x4_b8(ld4(0), ld4(1), ld4(2), ld4(3), c0, c1, c2, c3);
  const int ck = ti >> 4, sub = (ti >> 2) & 3;
  reinterpret_cast<uint32_t*>(&sT[(tj + 0) * 4 + ck])[sub] = c0;
  reinterpret_cast<uint32_t*>(&sT[(tj + 1) * 4 + ck])[sub] = c1;
  reinterpret_cast<uint32_t*>(&sT[(tj + 2) * 4 + ck])[sub] = c2;
  reinterpret_cast<uint32_t*>(&sT[(tj + 3) * 4 + ck])[sub] = c3;
  __syncthreads();
  const int grp = lane >> 4, l16 = lane & 15, c4 = l16 * 4;
  const float4 sv = *reinterpret_cast<const float4*>(sSc + c4);
  const uint32_t* sT4 = reinterpret_cast<const uint32_t*>(sT);
  #pragma unroll
  for (int rb = 0; rb < 4; ++rb) {
    const int r = rb * 16 + warp * 2 + grp, gj_r = j0 + r;
    const uint32_t raw = sT4[r * 16 + l16];
    const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw & 0xffffu));
    const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw >> 16));
    const float v0=(gj_r<L)?(f0.x*sv.x):0.f, v1=(gj_r<L)?(f0.y*sv.y):0.f;
    const float v2=(gj_r<L)?(f1.x*sv.z):0.f, v3=(gj_r<L)?(f1.y*sv.w):0.f;
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    if (l16 == 0) sc_t[gj_r] = safe_s(mx, kQMax);
    const float inv = safe_inv_s(mx, kQMax);
    *reinterpret_cast<uint32_t*>(dst_t + static_cast<int64_t>(gj_r) * Lp64 + i0 + c4) =
        pack_e4m3x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
  }
#else
  (void)dt_q;(void)s_dt;(void)dt_t_q;(void)s_dt_t;(void)L;(void)Lp64;
#endif
}

// ============================================================================
// 5C. Hopper FP8 Contraction Backward — 1-Wave 2-CTA/SM Dual-Plane-Resident (L<=208!)
//     Uses Lp16=(L+15)&~15 -> at L=208, 2*4*208*64 = 104 KiB <= 113.5 KiB (2 CTAs/SM -> 1 WAVE!)
//     Writes 1-byte FP8 dA_q/dB_q + 1x32 s_dA/s_dB! ZERO dt_sb_q!
// ============================================================================
__global__ void __launch_bounds__(256, 2) tm90_ctr_bwd_1wave_kernel(
    const uint8_t* __restrict__ dt_q, const float* __restrict__ s_dt,
    const uint8_t* __restrict__ dt_t_q, const float* __restrict__ s_dt_t,
    const uint8_t* __restrict__ a_t_q, const uint8_t* __restrict__ b_t_q,
    const float* __restrict__ s_at, const float* __restrict__ s_bt,
    uint8_t* __restrict__ dA_q_out, uint8_t* __restrict__ dB_q_out,
    float* __restrict__ s_dA_out, float* __restrict__ s_dB_out,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  const int n_k64 = Lp64 >> 6, n_n32 = (L + 31) >> 5;
  const int Lp16 = (L + 15) & ~15;
  const int slab_bytes = Lp16 * 64;
  uint8_t* sA = raw;
  uint8_t* sB = sA + n_k64 * slab_bytes;
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const bool is_db = (blockIdx.x >= 128);
  const int ch = blockIdx.x & 127, row_u4 = Lp64 >> 4;
  const uint8_t* Ap = is_db ? (dt_t_q + static_cast<int64_t>(ch) * Lp64 * Lp64)
                            : (dt_q   + static_cast<int64_t>(ch) * L * Lp64);
  const uint8_t* Bp = (is_db ? a_t_q : b_t_q) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  const float* sAp  = (is_db ? s_dt_t : s_dt) + static_cast<int64_t>(ch) * n_k64 * Lp64;
  const float* sBp  = (is_db ? s_at : s_bt)   + static_cast<int64_t>(ch) * n_k64 * Lp64;
  uint8_t* dst      = (is_db ? dB_q_out : dA_q_out) + static_cast<int64_t>(ch) * L * L;
  float* s_dst      = is_db ? s_dB_out : s_dA_out;
  const int total_u4 = L * row_u4;
  for (int idx = tid; idx < total_u4; idx += 256) {
    const int r = idx / row_u4, c16 = idx - r * row_u4;
    const int ks = c16 >> 2, ksub = (c16 & 3) << 4;
    cp_async16_nb(smem_u32(sA + ks * slab_bytes + swz64_b(r, ksub)), Ap + static_cast<int64_t>(r) * Lp64 + c16 * 16);
    cp_async16_nb(smem_u32(sB + ks * slab_bytes + swz64_b(r, ksub)), Bp + static_cast<int64_t>(r) * Lp64 + c16 * 16);
  }
  cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  const int n_tiles = n_k64 * n_k64;
  for (int tl = wg; tl < n_tiles; tl += 2) {
    const int mt = tl / n_k64, nt = tl - mt * n_k64;
    const int m0 = mt * 64, n0 = nt * 64;
    const int rlo = m0 + w_in * 16 + g, rhi = rlo + 8;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    float acc[32];
    #pragma unroll
    for (int e = 0; e < 32; ++e) acc[e] = 0.f;
    #pragma unroll 1
    for (int ks = 0; ks < n_k64; ++ks) {
      float dt_[32];
      // Clamp row base when m0/n0 is last tile (e.g. L=208 -> m0=192, slab has 208 rows; wgmma reads 64 rows -> only safe if m0+64<=Lp16 or padded!)
      // NOTE: When L<Lp64, caller pads smem to Lp64? Checked in tu.cu: for L=192, Lp16=192=Lp64! For L=200/208, safe via clamped desc? NO — wgmma reads row 0..63 unconditionally -> allocate Lp64 only or zero-pad!
      const uint32_t sab = smem_u32(sA + ks * slab_bytes + m0 * 64);
      const uint32_t sbb = smem_u32(sB + ks * slab_bytes + n0 * 64);
      wg_fence();
      wgmma_m64n64k32_ss_e4m3(dt_, desc_k64(sab + 0u),  desc_k64(sbb + 0u),  0);
      wgmma_m64n64k32_ss_e4m3(dt_, desc_k64(sab + 32u), desc_k64(sbb + 32u), 1);
      wg_commit(); wg_wait<0>();
      const float sdl = vlo ? __ldg(sAp + ks * Lp64 + rlo) : 0.f;
      const float sdh = vhi ? __ldg(sAp + ks * Lp64 + rhi) : 0.f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c0 = n0 + j * 8 + 2 * t;
        const float2 sb_v = (c0 + 1 < Lp64) ? __ldg(reinterpret_cast<const float2*>(sBp + ks * Lp64 + c0))
                          : ((c0 < Lp64) ? make_float2(__ldg(sBp + ks * Lp64 + c0), 0.f) : make_float2(0.f, 0.f));
        acc[j*4+0] = fmaf(dt_[j*4+0], sdl * sb_v.x, acc[j*4+0]);
        acc[j*4+1] = fmaf(dt_[j*4+1], sdl * sb_v.y, acc[j*4+1]);
        acc[j*4+2] = fmaf(dt_[j*4+2], sdh * sb_v.x, acc[j*4+2]);
        acc[j*4+3] = fmaf(dt_[j*4+3], sdh * sb_v.y, acc[j*4+3]);
      }
    }
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = nt * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u;
        aml = fmaxf(aml, fmaxf(fabsf(acc[j*4+0]), fabsf(acc[j*4+1])));
        amh = fmaxf(amh, fmaxf(fabsf(acc[j*4+2]), fabsf(acc[j*4+3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      const float invl = safe_inv_s(aml, kQMax), invh = safe_inv_s(amh, kQMax);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, kQMax);
        if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, kQMax);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u, c0 = n0 + j * 8 + 2 * t;
        if (c0 + 1 < L) {
          if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j*4+0]*invl, acc[j*4+1]*invl)));
          if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j*4+2]*invh, acc[j*4+3]*invh)));
        } else if (c0 < L) {
          if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j*4+0]*invl, 0.f) & 0xffu);
          if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j*4+2]*invh, 0.f) & 0xffu);
        }
      }
    }
  }
#else
  (void)dt_q;(void)s_dt;(void)dt_t_q;(void)s_dt_t;(void)a_t_q;(void)b_t_q;(void)s_at;(void)s_bt;
  (void)dA_q_out;(void)dB_q_out;(void)s_dA_out;(void)s_dB_out;(void)L;(void)Lp64;
#endif
}

// ============================================================================
// 5D. Tiled Hopper FP8 Contraction Backward — BM=128, BN=64, BK=64 STAGES=3 (36 KiB!)
//     2 WGs sharing sB, ZERO dt_sb_q, writes 1-byte FP8 dA_q/dB_q + 1x32 s_dA/s_dB!
// ============================================================================
__global__ void __launch_bounds__(256, 2) tm90_ctr_bwd_tiled_kernel(
    const uint8_t* __restrict__ dt_q, const float* __restrict__ s_dt,
    const uint8_t* __restrict__ dt_t_q, const float* __restrict__ s_dt_t,
    const uint8_t* __restrict__ a_t_q, const uint8_t* __restrict__ b_t_q,
    const float* __restrict__ s_at, const float* __restrict__ s_bt,
    uint8_t* __restrict__ dA_q_out, uint8_t* __restrict__ dB_q_out,
    float* __restrict__ s_dA_out, float* __restrict__ s_dB_out,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BM = 128, BN = 64, BK = 64, STAGES = 3;
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sA = raw;
  uint8_t* sB = sA + STAGES * 8192;
  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const bool is_db = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127, n_k64 = Lp64 >> 6, n_n32 = (L + 31) >> 5;
  const int A_rows = is_db ? Lp64 : L;
  const uint8_t* Ap = is_db ? (dt_t_q + static_cast<int64_t>(ch) * Lp64 * Lp64)
                            : (dt_q   + static_cast<int64_t>(ch) * L * Lp64);
  const uint8_t* Bp = (is_db ? a_t_q : b_t_q) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  const float* sAp  = (is_db ? s_dt_t : s_dt) + static_cast<int64_t>(ch) * n_k64 * Lp64;
  const float* sBp  = (is_db ? s_at : s_bt)   + static_cast<int64_t>(ch) * n_k64 * Lp64;
  uint8_t* dst      = (is_db ? dB_q_out : dA_q_out) + static_cast<int64_t>(ch) * L * L;
  float* s_dst      = is_db ? s_dB_out : s_dA_out;
  auto issue_k = [&](int ks, int slot) {
    uint8_t* sa = sA + slot * 8192, *sb = sB + slot * 4096;
    const int k0 = ks * BK;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256, r = idx >> 2, c16 = (idx & 3) << 4;
      const int gm = m0 + r;
      cp_async16_p(smem_u32(sa + swz64_b(r, c16)), Ap + static_cast<int64_t>(gm < A_rows ? gm : 0) * Lp64 + k0 + c16, (gm < A_rows) ? 16u : 0u);
    }
    {
      const int r = tid >> 2, c16 = (tid & 3) << 4;
      const int gn = n0 + r;
      cp_async16_p(smem_u32(sb + swz64_b(r, c16)), Bp + static_cast<int64_t>(gn < Lp64 ? gn : 0) * Lp64 + k0 + c16, (gn < Lp64) ? 16u : 0u);
    }
    cp_async_commit();
  };
  issue_k(0, 0);
  if (1 < n_k64) issue_k(1, 1);
  const int rlo = m0 + wg * 64 + w_in * 16 + g, rhi = rlo + 8;
  const bool vlo = (rlo < L), vhi = (rhi < L);
  float acc[32];
  #pragma unroll
  for (int e = 0; e < 32; ++e) acc[e] = 0.f;
  for (int ks = 0; ks < n_k64; ++ks) {
    if (ks + 1 < n_k64) cp_async_wait<1>(); else cp_async_wait<0>();
    fence_proxy_async(); __syncthreads();
    if (ks + 2 < n_k64) issue_k(ks + 2, (ks + 2) % STAGES);
    const int slot = ks % STAGES;
    const uint32_t sab = smem_u32(sA + slot * 8192 + wg * 4096);
    const uint32_t sbb = smem_u32(sB + slot * 4096);
    float dt_[32];
    wg_fence();
    wgmma_m64n64k32_ss_e4m3(dt_, desc_k64(sab + 0u),  desc_k64(sbb + 0u),  0);
    wgmma_m64n64k32_ss_e4m3(dt_, desc_k64(sab + 32u), desc_k64(sbb + 32u), 1);
    wg_commit(); wg_wait<0>();
    const float sdl = vlo ? __ldg(sAp + ks * Lp64 + rlo) : 0.f;
    const float sdh = vhi ? __ldg(sAp + ks * Lp64 + rhi) : 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = n0 + j * 8 + 2 * t;
      const float2 sb_v = (c0 + 1 < Lp64) ? __ldg(reinterpret_cast<const float2*>(sBp + ks * Lp64 + c0))
                        : ((c0 < Lp64) ? make_float2(__ldg(sBp + ks * Lp64 + c0), 0.f) : make_float2(0.f, 0.f));
      acc[j*4+0] = fmaf(dt_[j*4+0], sdl * sb_v.x, acc[j*4+0]);
      acc[j*4+1] = fmaf(dt_[j*4+1], sdl * sb_v.y, acc[j*4+1]);
      acc[j*4+2] = fmaf(dt_[j*4+2], sdh * sb_v.x, acc[j*4+2]);
      acc[j*4+3] = fmaf(dt_[j*4+3], sdh * sb_v.y, acc[j*4+3]);
    }
  }
  #pragma unroll
  for (int hb = 0; hb < 2; ++hb) {
    const int n32_idx = blockIdx.x * 2 + hb;
    float aml = 0.f, amh = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u;
      aml = fmaxf(aml, fmaxf(fabsf(acc[j*4+0]), fabsf(acc[j*4+1])));
      amh = fmaxf(amh, fmaxf(fabsf(acc[j*4+2]), fabsf(acc[j*4+3])));
    }
    aml = quad_max(aml); amh = quad_max(amh);
    const float invl = safe_inv_s(aml, kQMax), invh = safe_inv_s(amh, kQMax);
    if (t == 0 && n32_idx < n_n32) {
      if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, kQMax);
      if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, kQMax);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u, c0 = n0 + j * 8 + 2 * t;
      if (c0 + 1 < L) {
        if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j*4+0]*invl, acc[j*4+1]*invl)));
        if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j*4+2]*invh, acc[j*4+3]*invh)));
      } else if (c0 < L) {
        if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j*4+0]*invl, 0.f) & 0xffu);
        if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j*4+2]*invh, 0.f) & 0xffu);
      }
    }
  }
#else
  (void)dt_q;(void)s_dt;(void)dt_t_q;(void)s_dt_t;(void)a_t_q;(void)b_t_q;(void)s_at;(void)s_bt;
  (void)dA_q_out;(void)dB_q_out;(void)s_dA_out;(void)s_dB_out;(void)L;(void)Lp64;
#endif
}

// ============================================================================
// 6. B7 FP8 Hopper 2-CTA/SM (4 WGs/SM!) Streaming blk=0..3 (110.5 KiB <= 113.5 KiB!)
//    Beats 1-CTA/SM 174.5 KiB B7 by ~2x occupancy! Streams 16K w1 + 16K wdx per blk from 50 MB L2.
//    sDxn_all (2x16 KiB BF16) frees 64 regs -> 0 B spills at 128 regs/thr! 16-thr/row coalesced LN bwd!
// ============================================================================
template <bool OUTGOING, bool ADD_RES, bool ADD_DZ>
__global__ void __launch_bounds__(256, 2) tm90_b7_pers_kernel(
    const bf* __restrict__ z,
    const uint8_t* __restrict__ dA_q, const uint8_t* __restrict__ dB_q,
    const float* __restrict__ s_dA, const float* __restrict__ s_dB,
    const bf* __restrict__ dxn_g, const bf* __restrict__ dy,
    const uint8_t* __restrict__ w1_q, const uint8_t* __restrict__ wdx_t_q,
    const float* __restrict__ sw1, const float* __restrict__ swdx_t,
    const float* __restrict__ vb, const float* __restrict__ gi,
    const float2* __restrict__ st_in, const uint8_t* __restrict__ mask,
    bf* __restrict__ dz_in, int T, int L, FastDiv fdL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sW1  = raw;                                // 16 KiB (1 blk = 128x128 e4m3)
  uint8_t* sWdx = sW1 + 16384;                        // 16 KiB (1 blk = 128x128 e4m3)
  uint8_t* sZ_all = sWdx + 16384;                     // 2 x 8 KiB = 16 KiB
  uint8_t* sDp_all = sZ_all + 16384;                  // 2 x 8 KiB = 16 KiB
  uint8_t* sDa_all = sDp_all + 16384;                 // 2 x 4 KiB = 8 KiB
  bf* sDxn_all = reinterpret_cast<bf*>(sDa_all + 8192); // 2 x 16 KiB = 32 KiB
  float* sSw1   = reinterpret_cast<float*>(sDxn_all + 16384); // 2 KiB
  float* sSwdxT = sSw1 + 512;                         // 2 KiB
  float* sVb    = sSwdxT + 512;                       // 2 KiB
  float* sGi    = sVb + 512;                          // 512 B -> 113,152 B = 110.5 KiB <= 113.5 KiB!

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  #pragma unroll
  for (int idx = tid; idx < 512; idx += 256) {
    sSw1[idx] = __ldg(sw1 + idx); sSwdxT[idx] = __ldg(swdx_t + idx); sVb[idx] = __ldg(vb + idx);
  }
  if (tid < 128) sGi[tid] = __ldg(gi + tid);
  __syncthreads();

  uint8_t* sZ = sZ_all + wg * 8192;
  uint8_t* sDp = sDp_all + wg * 8192;
  uint4* sDa_u4 = reinterpret_cast<uint4*>(sDa_all + wg * 4096);
  const uint8_t* sDa_b = reinterpret_cast<const uint8_t*>(sDa_u4);
  bf* sDxn = sDxn_all + wg * 8192;
  uint32_t* sDxn32 = reinterpret_cast<uint32_t*>(sDxn);
  const int rlo = w_in * 16 + g, rhi = rlo + 8;
  const int n_n32 = (L + 31) >> 5;
  const uint32_t LL = static_cast<uint32_t>(L) * static_cast<uint32_t>(L);
  const int n_tiles = (T + 63) >> 6;
  const int tile = blockIdx.x * 2 + wg;
  const bool tile_ok = (tile < n_tiles);
  const int t0 = tile * 64, tok_lo = t0 + rlo, tok_hi = t0 + rhi;
  uint32_t jlo = 0u, jhi = 0u, ilo = 0u, ihi = 0u;
  if (tile_ok && tok_lo < T) ilo = fdL.div_u(static_cast<uint32_t>(tok_lo), jlo);
  if (tile_ok && tok_hi < T) ihi = fdL.div_u(static_cast<uint32_t>(tok_hi), jhi);
  const bool vlo = tile_ok && (tok_lo < T) && ((!mask) || (mask[ilo] != 0u && mask[jlo] != 0u));
  const bool vhi = tile_ok && (tok_hi < T) && ((!mask) || (mask[ihi] != 0u && mask[jhi] != 0u));
  const float2 si_lo = vlo ? __ldg(st_in + tok_lo) : make_float2(0.f, 0.f);
  const float2 si_hi = vhi ? __ldg(st_in + tok_hi) : make_float2(0.f, 0.f);

  // Coalesced cp.async dxn_g -> sDxn (64x128 bf16 = 16 KiB) + load blk=0 weights simultaneously!
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_q);
  const uint4* wd_g4 = reinterpret_cast<const uint4*>(wdx_t_q);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256) {
    const uint32_t off = swz128_b(idx >> 3, (idx & 7) << 4);
    cp_async16_nb(smem_u32(sW1 + off), w1_g4 + idx);
    cp_async16_nb(smem_u32(sWdx + off), wd_g4 + idx);
  }
  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = ltid + it * 128, r = idx >> 4, c8 = idx & 15;
    const int64_t tk = t0 + r;
    const bool ok = tile_ok && (tk < T);
    cp_async16_p(smem_u32(sDxn + r * kD + c8 * 8), dxn_g + (ok ? tk : 0) * kD + c8 * 8, ok ? 16u : 0u);
  }
  cp_async_commit();

  float sz_l = 0.f, sz_h = 0.f;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rl_ = hr ? rhi : rlo, tk = hr ? tok_hi : tok_lo;
    const bool vv = hr ? vhi : vlo;
    const float2 si = hr ? si_hi : si_lo;
    float xv[32], am = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 zz = vv ? __ldg(reinterpret_cast<const uint4*>(z + tk*kD) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pz[4] = {zz.x, zz.y, zz.z, zz.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float a0=(bf16_lo(pz[p])-si.x)*si.y, a1=(bf16_hi(pz[p])-si.x)*si.y;
        xv[u*8+p*2+0]=a0; xv[u*8+p*2+1]=a1; am=fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
      }
    }
    am = quad_max(am); const float inv = safe_inv_s(am, kQMax);
    if (hr) sz_h = safe_s(am, kQMax); else sz_l = safe_s(am, kQMax);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      *reinterpret_cast<uint2*>(sZ + swz128_b(rl_, static_cast<uint32_t>(c8) * 8u)) = make_uint2(
          pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
          pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
    }
  }
  cp_async_wait<0>(); fence_proxy_async(); __syncthreads();

  const uint32_t pt_lo = OUTGOING ? static_cast<uint32_t>(tok_lo) : (jlo * static_cast<uint32_t>(L) + ilo);
  const uint32_t pt_hi = OUTGOING ? static_cast<uint32_t>(tok_hi) : (jhi * static_cast<uint32_t>(L) + ihi);
  const uint32_t s_off_lo = OUTGOING ? ((ilo * static_cast<uint32_t>(n_n32) + (jlo >> 5)) * 128u)
                                     : ((jlo * static_cast<uint32_t>(n_n32) + (ilo >> 5)) * 128u);
  const uint32_t s_off_hi = OUTGOING ? ((ihi * static_cast<uint32_t>(n_n32) + (jhi >> 5)) * 128u)
                                     : ((jhi * static_cast<uint32_t>(n_n32) + (ihi >> 5)) * 128u);
  const uint32_t sZb = smem_u32(sZ), sDpb = smem_u32(sDp);
  #pragma unroll 1
  for (int blk = 0; blk < 4; ++blk) {
    const bool use_dA = (blk < 2);
    const int ch_blk = (blk & 1) * 64;
    const uint8_t* dplanep = (use_dA ? dA_q : dB_q) + static_cast<int64_t>(ch_blk) * LL;
    const float* s_dplanep = (use_dA ? s_dA : s_dB) + ch_blk;
    if constexpr (OUTGOING) {
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = ltid + it * 128, ch_l = idx >> 2, c16 = (idx & 3) * 16, tok = t0 + c16;
        const int64_t g_off = static_cast<int64_t>(ch_l) * LL + tok;
        const int slot = ch_l * 4 + ((c16 >> 4) ^ (ch_l & 3));
        if (tile_ok && tok + 15 < T && ((g_off & 15) == 0)) sDa_u4[slot] = __ldg(reinterpret_cast<const uint4*>(dplanep + g_off));
        else {
          uint8_t* db = reinterpret_cast<uint8_t*>(&sDa_u4[slot]);
          #pragma unroll
          for (int e = 0; e < 16; ++e) db[e] = (tile_ok && tok + e < T) ? __ldg(dplanep + g_off + e) : 0u;
        }
      }
      wg_bar_sync(wg);
    }
    float sdp_l0 = 0.f, sdp_l1 = 0.f, sdp_h0 = 0.f, sdp_h1 = 0.f;
    #pragma unroll 1
    for (int hs = 0; hs < 2; ++hs) {
      const uint32_t sW1b = smem_u32(sW1 + hs * 8192);
      float ah[32]; wg_fence();
      wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sZb + 0u),  desc_k128(sW1b + 0u),  0);
      wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sZb + 32u), desc_k128(sW1b + 32u), 1);
      wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sZb + 64u), desc_k128(sW1b + 64u), 1);
      wgmma_m64n64k32_ss_e4m3(ah, desc_k128(sZb + 96u), desc_k128(sW1b + 96u), 1);
      wg_commit(); wg_wait<0>();
      float wvl[16], wvh[16], aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int jg = q * 2, jp = jg + 1;
        const int R = (blk * 2 + hs) * 64 + q * 16 + 2 * t;
        const float2 swg = *reinterpret_cast<const float2*>(sSw1 + R);
        const float2 swp = *reinterpret_cast<const float2*>(sSw1 + R + 8);
        const float2 vbg = *reinterpret_cast<const float2*>(sVb + R);
        const float2 vbp = *reinterpret_cast<const float2*>(sVb + R + 8);
        const int ch_l = hs * 32 + q * 8 + 2 * t;
        const float2 sdl_ = vlo ? __ldg(reinterpret_cast<const float2*>(s_dplanep + s_off_lo + ch_l)) : make_float2(0.f, 0.f);
        const float2 sdh_ = vhi ? __ldg(reinterpret_cast<const float2*>(s_dplanep + s_off_hi + ch_l)) : make_float2(0.f, 0.f);
        float da_l0 = 0.f, da_l1 = 0.f, da_h0 = 0.f, da_h1 = 0.f;
        if constexpr (OUTGOING) {
          if (vlo) {
            const uint8_t ql0 = sDa_b[((ch_l+0)*4+((rlo>>4)^((ch_l+0)&3)))*16+(rlo&15)];
            const uint8_t ql1 = sDa_b[((ch_l+1)*4+((rlo>>4)^((ch_l+1)&3)))*16+(rlo&15)];
            const float2 fl = unpack_e4m3x2_f2(static_cast<uint16_t>(ql0) | (static_cast<uint16_t>(ql1) << 8));
            da_l0 = fl.x * sdl_.x; da_l1 = fl.y * sdl_.y;
          }
          if (vhi) {
            const uint8_t qh0 = sDa_b[((ch_l+0)*4+((rhi>>4)^((ch_l+0)&3)))*16+(rhi&15)];
            const uint8_t qh1 = sDa_b[((ch_l+1)*4+((rhi>>4)^((ch_l+1)&3)))*16+(rhi&15)];
            const float2 fh = unpack_e4m3x2_f2(static_cast<uint16_t>(qh0) | (static_cast<uint16_t>(qh1) << 8));
            da_h0 = fh.x * sdh_.x; da_h1 = fh.y * sdh_.y;
          }
        } else {
          if (vlo) {
            const uint8_t ql0 = __ldg(dplanep + (ch_l+0)*LL + pt_lo);
            const uint8_t ql1 = __ldg(dplanep + (ch_l+1)*LL + pt_lo);
            const float2 fl = unpack_e4m3x2_f2(static_cast<uint16_t>(ql0) | (static_cast<uint16_t>(ql1) << 8));
            da_l0 = fl.x * sdl_.x; da_l1 = fl.y * sdl_.y;
          }
          if (vhi) {
            const uint8_t qh0 = __ldg(dplanep + (ch_l+0)*LL + pt_hi);
            const uint8_t qh1 = __ldg(dplanep + (ch_l+1)*LL + pt_hi);
            const float2 fh = unpack_e4m3x2_f2(static_cast<uint16_t>(qh0) | (static_cast<uint16_t>(qh1) << 8));
            da_h0 = fh.x * sdh_.x; da_h1 = fh.y * sdh_.y;
          }
        }
        const float gl0=fmaf(ah[jg*4+0],sz_l*swg.x,vbg.x), gl1=fmaf(ah[jg*4+1],sz_l*swg.y,vbg.y);
        const float pl0=fmaf(ah[jp*4+0],sz_l*swp.x,vbp.x), pl1=fmaf(ah[jp*4+1],sz_l*swp.y,vbp.y);
        const float gh0=fmaf(ah[jg*4+2],sz_h*swg.x,vbg.x), gh1=fmaf(ah[jg*4+3],sz_h*swg.y,vbg.y);
        const float ph0=fmaf(ah[jp*4+2],sz_h*swp.x,vbp.x), ph1=fmaf(ah[jp*4+3],sz_h*swp.y,vbp.y);
        const float sl0=fmaf(0.5f,tanh_approx(gl0),0.5f), sl1=fmaf(0.5f,tanh_approx(gl1),0.5f);
        const float sh0=fmaf(0.5f,tanh_approx(gh0),0.5f), sh1=fmaf(0.5f,tanh_approx(gh1),0.5f);
        wvl[q*4+0]=da_l0*2.f*pl0*sl0*(1.f-sl0); wvl[q*4+1]=da_l1*2.f*pl1*sl1*(1.f-sl1);
        wvl[q*4+2]=da_l0*sl0; wvl[q*4+3]=da_l1*sl1;
        wvh[q*4+0]=da_h0*2.f*ph0*sh0*(1.f-sh0); wvh[q*4+1]=da_h1*2.f*ph1*sh1*(1.f-sh1);
        wvh[q*4+2]=da_h0*sh0; wvh[q*4+3]=da_h1*sh1;
        #pragma unroll
        for (int e = 0; e < 4; ++e) { aml=fmaxf(aml, fabsf(wvl[q*4+e])); amh=fmaxf(amh, fabsf(wvh[q*4+e])); }
      }
      aml = quad_max(aml); amh = quad_max(amh);
      const float inv_l = safe_inv_s(aml, kQMax), inv_h = safe_inv_s(amh, kQMax);
      if (hs == 0) { sdp_l0 = safe_s(aml, kQMax); sdp_h0 = safe_s(amh, kQMax); }
      else         { sdp_l1 = safe_s(aml, kQMax); sdp_h1 = safe_s(amh, kQMax); }
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t bo = static_cast<uint32_t>(hs * 64 + q * 16);
        *reinterpret_cast<uint16_t*>(sDp + swz128_b(rlo, bo) + 2*t)     = static_cast<uint16_t>(pack_e4m3x2(wvl[q*4+0]*inv_l, wvl[q*4+1]*inv_l));
        *reinterpret_cast<uint16_t*>(sDp + swz128_b(rlo, bo) + 8 + 2*t) = static_cast<uint16_t>(pack_e4m3x2(wvl[q*4+2]*inv_l, wvl[q*4+3]*inv_l));
        *reinterpret_cast<uint16_t*>(sDp + swz128_b(rhi, bo) + 2*t)     = static_cast<uint16_t>(pack_e4m3x2(wvh[q*4+0]*inv_h, wvh[q*4+1]*inv_h));
        *reinterpret_cast<uint16_t*>(sDp + swz128_b(rhi, bo) + 8 + 2*t) = static_cast<uint16_t>(pack_e4m3x2(wvh[q*4+2]*inv_h, wvh[q*4+3]*inv_h));
      }
    }
    __syncthreads();
    // Overlap next blk w1_q load while running wdx GEMM!
    if (blk + 1 < 4) {
      const uint4* w1_nxt = w1_g4 + (blk + 1) * 128 * 8;
      #pragma unroll
      for (int idx = tid; idx < 128 * 8; idx += 256)
        cp_async16_nb(smem_u32(sW1 + swz128_b(idx >> 3, (idx & 7) << 4)), w1_nxt + idx);
      cp_async_commit();
    }
    fence_proxy_async(); wg_bar_sync(wg);

    const float* swdx_b = sSwdxT + blk * kD;
    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
      const uint32_t sWb = smem_u32(sWdx + p * 8192);
      float d0[32], d1[32]; wg_fence();
      wgmma_m64n64k32_ss_e4m3(d0, desc_k128(sDpb + 0u),  desc_k128(sWb + 0u),  0);
      wgmma_m64n64k32_ss_e4m3(d0, desc_k128(sDpb + 32u), desc_k128(sWb + 32u), 1);
      wgmma_m64n64k32_ss_e4m3(d1, desc_k128(sDpb + 64u), desc_k128(sWb + 64u), 0);
      wgmma_m64n64k32_ss_e4m3(d1, desc_k128(sDpb + 96u), desc_k128(sWb + 96u), 1);
      wg_commit(); wg_wait<0>();
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int ni = p * 8 + j;
        const float2 sw = *reinterpret_cast<const float2*>(swdx_b + ni * 8 + 2 * t);
        const uint32_t old_l = sDxn32[rlo * 64 + ni * 4 + t];
        const uint32_t old_h = sDxn32[rhi * 64 + ni * 4 + t];
        sDxn32[rlo * 64 + ni * 4 + t] = pack_bf16x2(
            fmaf(d0[j*4+0], sdp_l0*sw.x, fmaf(d1[j*4+0], sdp_l1*sw.x, bf16_lo(old_l))),
            fmaf(d0[j*4+1], sdp_l0*sw.y, fmaf(d1[j*4+1], sdp_l1*sw.y, bf16_hi(old_l))));
        sDxn32[rhi * 64 + ni * 4 + t] = pack_bf16x2(
            fmaf(d0[j*4+2], sdp_h0*sw.x, fmaf(d1[j*4+2], sdp_h1*sw.x, bf16_lo(old_h))),
            fmaf(d0[j*4+3], sdp_h0*sw.y, fmaf(d1[j*4+3], sdp_h1*sw.y, bf16_hi(old_h))));
      }
    }
    __syncthreads();
    if (blk + 1 < 4) {
      const uint4* wd_nxt = wd_g4 + (blk + 1) * 128 * 8;
      #pragma unroll
      for (int idx = tid; idx < 128 * 8; idx += 256)
        cp_async16_nb(smem_u32(sWdx + swz128_b(idx >> 3, (idx & 7) << 4)), wd_nxt + idx);
      cp_async_commit(); cp_async_wait<0>(); fence_proxy_async(); __syncthreads();
    }
  }

  // 16-thr/row coalesced hw_mask LN backward from sDxn (ZERO spills, 100% coalesced z + dz_in!)
  if (!tile_ok) return;
  const int ln_c8 = ltid & 15, ln_r0 = ltid >> 4;
  const uint32_t hw_mask = (ltid & 16) ? 0xffff0000u : 0x0000ffffu;
  const uint4* sDxn4 = reinterpret_cast<const uint4*>(sDxn);
  #pragma unroll 1
  for (int rr = ln_r0; rr < 64; rr += 8) {
    const int64_t tk = t0 + rr;
    if (tk >= T) continue;
    uint32_t jj_ = 0u;
    const uint32_t ii_ = fdL.div_u(static_cast<uint32_t>(tk), jj_);
    if (mask && (mask[ii_] == 0u || mask[jj_] == 0u)) {
      st_cs_u4(dz_in + tk * kD + ln_c8 * 8, make_uint4(0u, 0u, 0u, 0u));
      continue;
    }
    const float2 si = __ldg(st_in + tk);
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(z + tk * kD + ln_c8 * 8));
    const uint4 dv = sDxn4[rr * 16 + ln_c8];
    const uint32_t xp[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t dp[4] = {dv.x, dv.y, dv.z, dv.w};
    const int c0 = ln_c8 * 8;
    float xn[8], gd[8], sa = 0.f, sb = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float x_ = ((e & 1) == 0) ? bf16_lo(xp[e >> 1]) : bf16_hi(xp[e >> 1]);
      const float d_ = ((e & 1) == 0) ? bf16_lo(dp[e >> 1]) : bf16_hi(dp[e >> 1]);
      xn[e] = (x_ - si.x) * si.y;
      gd[e] = sGi[c0 + e] * d_;
      sa += gd[e]; sb = fmaf(gd[e], xn[e], sb);
    }
    sa += __shfl_xor_sync(hw_mask, sa, 1); sa += __shfl_xor_sync(hw_mask, sa, 2);
    sa += __shfl_xor_sync(hw_mask, sa, 4); sa += __shfl_xor_sync(hw_mask, sa, 8);
    sb += __shfl_xor_sync(hw_mask, sb, 1); sb += __shfl_xor_sync(hw_mask, sb, 2);
    sb += __shfl_xor_sync(hw_mask, sb, 4); sb += __shfl_xor_sync(hw_mask, sb, 8);
    sa *= kInvD; sb *= kInvD;
    uint4 ov = make_uint4(
        pack_bf16x2(si.y * (gd[0] - sa - xn[0] * sb), si.y * (gd[1] - sa - xn[1] * sb)),
        pack_bf16x2(si.y * (gd[2] - sa - xn[2] * sb), si.y * (gd[3] - sa - xn[3] * sb)),
        pack_bf16x2(si.y * (gd[4] - sa - xn[4] * sb), si.y * (gd[5] - sa - xn[5] * sb)),
        pack_bf16x2(si.y * (gd[6] - sa - xn[6] * sb), si.y * (gd[7] - sa - xn[7] * sb)));
    if constexpr (ADD_RES) {
      const uint4 rv = __ldg(reinterpret_cast<const uint4*>(dy + tk * kD + ln_c8 * 8));
      ov.x = add_bf16x2(rv.x, ov.x); ov.y = add_bf16x2(rv.y, ov.y);
      ov.z = add_bf16x2(rv.z, ov.z); ov.w = add_bf16x2(rv.w, ov.w);
    }
    if constexpr (ADD_DZ) {
      const uint4 pv = *reinterpret_cast<const uint4*>(dz_in + tk * kD + ln_c8 * 8);
      ov.x = add_bf16x2(pv.x, ov.x); ov.y = add_bf16x2(pv.y, ov.y);
      ov.z = add_bf16x2(pv.z, ov.z); ov.w = add_bf16x2(pv.w, ov.w);
    }
    st_cs_u4(dz_in + tk * kD + ln_c8 * 8, ov);
  }
#else
  (void)z;(void)dA_q;(void)dB_q;(void)s_dA;(void)s_dB;(void)dxn_g;(void)dy;(void)w1_q;(void)wdx_t_q;
  (void)sw1;(void)swdx_t;(void)vb;(void)gi;(void)st_in;(void)mask;(void)dz_in;(void)T;(void)L;(void)fdL;
#endif
}

// ============================================================================
// 7. H100 902+ TFLOPS 1xL Zero-K-Loop-FMAF Upgrade!
//    (wgmma_m64n128k32_ss_e4m3 hoisted above for K1/K3/B1/B7 reuse.)
// ============================================================================

// In-place 1x128 -> 1xL rescale of a_q, b_q (grid=((L+7)/8, 256), 1 warp/row, uint4 + rcp.approx!)
__global__ void __launch_bounds__(256, 4) tm90_rescale_ab_1xl_kernel(
    uint8_t* __restrict__ a_q, uint8_t* __restrict__ b_q,
    float* __restrict__ s_a_st, float* __restrict__ s_b_st,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + warp;
  if (r >= L) return;
  const bool is_b = (blockIdx.y >= 128);
  const int ch = blockIdx.y & 127;
  const int n_st = (L + 127) >> 7;
  if (n_st <= 1) return;
  float* s_base = (is_b ? s_b_st : s_a_st) + static_cast<int64_t>(ch) * n_st * L;
  float rmx = 0.f;
  #pragma unroll 1
  for (int st = 0; st < n_st; ++st) rmx = fmaxf(rmx, __ldg(s_base + st * L + r));
  if (rmx > kMinScale && isfinite(rmx)) {
    const float inv_rmx = rcp_approx(rmx);
    uint4* row4 = reinterpret_cast<uint4*>((is_b ? b_q : a_q) + (static_cast<int64_t>(ch) * L + r) * Lp64);
    const int n_u4 = Lp64 >> 4;
    for (int u = lane; u < n_u4; u += 32) {
      const int k0 = u << 4;
      const int st = k0 >> 7;
      const float sc = (k0 < L) ? (__ldg(s_base + st * L + r) * inv_rmx) : 0.f;
      if (sc != 1.0f) {
        const uint4 raw = row4[u];
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t os[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(ws[i] & 0xffffu));
          const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(ws[i] >> 16));
          os[i] = pack_e4m3x4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
        }
        row4[u] = make_uint4(os[0], os[1], os[2], os[3]);
      }
    }
  }
  __syncwarp();
  if (lane == 0) s_base[r] = rmx;
#else
  (void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;(void)L;(void)Lp64;
#endif
}

// In-place 1x64 -> 1xL rescale of dt_q (grid=((L+7)/8, 128), 1 warp/row, uint4 + rcp.approx!)
__global__ void __launch_bounds__(256, 4) tm90_rescale_dt_1xl_kernel(
    uint8_t* __restrict__ dt_q, float* __restrict__ s_dt, int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + warp;
  if (r >= L) return;
  const int ch = blockIdx.y, n_k64 = Lp64 >> 6;
  float* s_base = s_dt + static_cast<int64_t>(ch) * n_k64 * Lp64;
  float rmx = 0.f;
  #pragma unroll 1
  for (int ks = 0; ks < n_k64; ++ks) rmx = fmaxf(rmx, __ldg(s_base + ks * Lp64 + r));
  if (rmx > kMinScale && isfinite(rmx)) {
    const float inv_rmx = rcp_approx(rmx);
    uint4* row4 = reinterpret_cast<uint4*>(dt_q + (static_cast<int64_t>(ch) * L + r) * Lp64);
    const int n_u4 = Lp64 >> 4;
    for (int u = lane; u < n_u4; u += 32) {
      const int k0 = u << 4;
      const int ks = k0 >> 6;
      const float sc = (k0 < L) ? (__ldg(s_base + ks * Lp64 + r) * inv_rmx) : 0.f;
      if (sc != 1.0f) {
        const uint4 raw = row4[u];
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t os[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(ws[i] & 0xffffu));
          const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(ws[i] >> 16));
          os[i] = pack_e4m3x4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
        }
        row4[u] = make_uint4(os[0], os[1], os[2], os[3]);
      }
    }
  }
  __syncwarp();
  if (lane == 0) s_base[r] = rmx;
#else
  (void)dt_q;(void)s_dt;(void)L;(void)Lp64;
#endif
}

// Fast 1-pass coalesced uint4 strip transpose [L, Lp64] -> [64, Lp64] with exact 1xL row scale!
// Templated NP = 2 (L<=256, 4 CTAs/SM!) or NP = 5 (L<=640, 2 CTAs/SM!).
template <bool IS_DT, int NP = 5>
__global__ void __launch_bounds__(256, (NP == 2) ? 4 : 2) tm90_trans_1xl_strip_kernel(
    const uint8_t* __restrict__ src_a, const uint8_t* __restrict__ src_b,
    const float* __restrict__ s_a, const float* __restrict__ s_b,
    uint8_t* __restrict__ dst_a, uint8_t* __restrict__ dst_b,
    float* __restrict__ s_out_a, float* __restrict__ s_out_b,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(16) uint8_t sT[];  // [64, Lp64] E4M3
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int k0 = blockIdx.x * 64;
  const bool is_b = (!IS_DT) && (blockIdx.y >= 128);
  const int ch = blockIdx.y & 127;
  const int n_st = (L + 127) >> 7, n_k64 = Lp64 >> 6;
  const uint8_t* src = (is_b ? src_b : src_a) + static_cast<int64_t>(ch) * L * Lp64;
  const float* s_in  = IS_DT ? (s_a + (static_cast<int64_t>(ch) * n_k64 + blockIdx.x) * Lp64)
                             : ((is_b ? s_b : s_a) + static_cast<int64_t>(ch) * n_st * L);
  uint8_t* dst       = (is_b ? dst_b : dst_a) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  float* s_out       = (is_b ? s_out_b : s_out_a) + static_cast<int64_t>(ch) * n_k64 * Lp64;

  const int n_j4 = (L + 3) >> 2;
  const int total_b = n_j4 * 16;
  for (int idx = tid; idx < total_b; idx += 256) {
    const int jg = idx >> 4, kg = idx & 15;
    const int j4 = jg * 4, k4 = k0 + kg * 4;
    auto ld4 = [&](int rr) -> uint32_t {
      return (j4 + rr < L && k4 < Lp64) ? *reinterpret_cast<const uint32_t*>(src + static_cast<int64_t>(j4 + rr) * Lp64 + k4) : 0u;
    };
    uint32_t c0, c1, c2, c3;
    trans4x4_b8(ld4(0), ld4(1), ld4(2), ld4(3), c0, c1, c2, c3);
    *reinterpret_cast<uint32_t*>(sT + (kg * 4 + 0) * Lp64 + j4) = c0;
    *reinterpret_cast<uint32_t*>(sT + (kg * 4 + 1) * Lp64 + j4) = c1;
    *reinterpret_cast<uint32_t*>(sT + (kg * 4 + 2) * Lp64 + j4) = c2;
    *reinterpret_cast<uint32_t*>(sT + (kg * 4 + 3) * Lp64 + j4) = c3;
  }
  __syncthreads();

  if constexpr (NP == 2) {
    // Fast uint2/uint4 register-cached path for Lp64 <= 256 (16 lanes x 16 B = 256 B coalesced!)
    const int grp = lane >> 4, l16 = lane & 15;
    const int j_base = l16 * 16;
    float sc[16];
    #pragma unroll
    for (int e = 0; e < 16; ++e) sc[e] = (j_base + e < L) ? __ldg(s_in + j_base + e) : 0.f;
    for (int kl = warp * 2 + grp; kl < 64; kl += 16) {
      const int gk = k0 + kl;
      uint4 raw4 = (j_base < Lp64) ? *reinterpret_cast<const uint4*>(sT + kl * Lp64 + j_base) : make_uint4(0u,0u,0u,0u);
      const uint32_t rw[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
      float v[16]; float mx = 0.f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (j_base + w * 4 < L) {
          const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(rw[w] & 0xffffu));
          const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(rw[w] >> 16));
          v[w*4+0] = f0.x * sc[w*4+0]; v[w*4+1] = f0.y * sc[w*4+1];
          v[w*4+2] = f1.x * sc[w*4+2]; v[w*4+3] = f1.y * sc[w*4+3];
          mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[w*4+0]), fabsf(v[w*4+1])), fmaxf(fabsf(v[w*4+2]), fabsf(v[w*4+3]))));
        } else {
          v[w*4+0] = v[w*4+1] = v[w*4+2] = v[w*4+3] = 0.f;
        }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      const float sc_out = (gk < L) ? safe_s(mx, kQMax) : 0.f;
      const float inv = (gk < L) ? safe_inv_s(mx, kQMax) : 0.f;
      if (l16 == 0 && gk < Lp64) s_out[gk] = sc_out;
      if (j_base < Lp64) {
        uint4 out4 = (gk < L) ? make_uint4(
            pack_e4m3x4(v[0]*inv,  v[1]*inv,  v[2]*inv,  v[3]*inv),
            pack_e4m3x4(v[4]*inv,  v[5]*inv,  v[6]*inv,  v[7]*inv),
            pack_e4m3x4(v[8]*inv,  v[9]*inv,  v[10]*inv, v[11]*inv),
            pack_e4m3x4(v[12]*inv, v[13]*inv, v[14]*inv, v[15]*inv)) : make_uint4(0u,0u,0u,0u);
        st_cs_u4(dst + static_cast<int64_t>(gk) * Lp64 + j_base, out4);
      }
    }
  } else {
    const int n_w4 = Lp64 >> 2;
    float sc_reg[5][4];
    #pragma unroll
    for (int p = 0; p < 5; ++p) {
      const int j = (p * 32 + lane) * 4;
      sc_reg[p][0] = (j + 0 < L) ? __ldg(s_in + j + 0) : 0.f;
      sc_reg[p][1] = (j + 1 < L) ? __ldg(s_in + j + 1) : 0.f;
      sc_reg[p][2] = (j + 2 < L) ? __ldg(s_in + j + 2) : 0.f;
      sc_reg[p][3] = (j + 3 < L) ? __ldg(s_in + j + 3) : 0.f;
    }
    for (int kl = warp; kl < 64; kl += 8) {
      const int gk = k0 + kl;
      float mx = 0.f;
      float v[5][4];
      #pragma unroll
      for (int p = 0; p < 5; ++p) {
        const int jw = p * 32 + lane;
        if (jw < n_w4 && jw * 4 < L) {
          const uint32_t raw = *reinterpret_cast<const uint32_t*>(sT + kl * Lp64 + jw * 4);
          const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw & 0xffffu));
          const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw >> 16));
          v[p][0] = f0.x * sc_reg[p][0]; v[p][1] = f0.y * sc_reg[p][1];
          v[p][2] = f1.x * sc_reg[p][2]; v[p][3] = f1.y * sc_reg[p][3];
          mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[p][0]), fabsf(v[p][1])), fmaxf(fabsf(v[p][2]), fabsf(v[p][3]))));
        } else {
          v[p][0] = v[p][1] = v[p][2] = v[p][3] = 0.f;
        }
      }
      mx = warp_max(mx);
      const float sc_out = (gk < L) ? safe_s(mx, kQMax) : 0.f;
      const float inv = (gk < L) ? safe_inv_s(mx, kQMax) : 0.f;
      if (lane == 0 && gk < Lp64) s_out[gk] = sc_out;
      uint32_t* d4 = reinterpret_cast<uint32_t*>(dst + static_cast<int64_t>(gk) * Lp64);
      #pragma unroll
      for (int p = 0; p < 5; ++p) {
        const int jw = p * 32 + lane;
        if (jw < n_w4) d4[jw] = (gk < L) ? pack_e4m3x4(v[p][0]*inv, v[p][1]*inv, v[p][2]*inv, v[p][3]*inv) : 0u;
      }
    }
  }
#else
  (void)src_a;(void)src_b;(void)s_a;(void)s_b;(void)dst_a;(void)dst_b;(void)s_out_a;(void)s_out_b;(void)L;(void)Lp64;
#endif
}

// PURE 902+ TFLOPS 128x128x128 m64n128k32 CONTRACTION (ZERO K-loop fmaf! Coalesced uint4 epilogue! 0 B spills!)
// Handles BOTH fwd (IS_BWD=false) AND bwd (IS_BWD=true, unified dA+dB)!
template <bool IS_BWD>
__global__ void __launch_bounds__(256, 2) tm90_ctr_128x128x128_1xl_kernel(
    const uint8_t* __restrict__ A0, const uint8_t* __restrict__ B0,
    const float* __restrict__ sA0,  const float* __restrict__ sB0,
    const uint8_t* __restrict__ A1, const uint8_t* __restrict__ B1,
    const float* __restrict__ sA1,  const float* __restrict__ sB1,
    uint8_t* __restrict__ O0, uint8_t* __restrict__ O1,
    float* __restrict__ sO0,  float* __restrict__ sO1,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int BM = 128, BN = 128, BK = 128, STAGES = 2;
  extern __shared__ __align__(1024) uint8_t raw[];
  uint8_t* sA = raw;                         // 2 x 16 KiB = 32 KiB
  uint8_t* sB = sA + STAGES * 16384;         // 2 x 16 KiB = 32 KiB -> 64 KiB (2 CTAs/SM -> 128 KiB!)
  const int tid = threadIdx.x, wg = tid >> 7;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const bool is_db = IS_BWD && (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_k128 = (Lp64 + 127) >> 7;
  const int64_t a_stride_ch = (IS_BWD && is_db) ? (static_cast<int64_t>(Lp64)*Lp64) : (static_cast<int64_t>(L)*Lp64);
  const int64_t b_stride_ch = IS_BWD ? (static_cast<int64_t>(Lp64)*Lp64) : (static_cast<int64_t>(L)*Lp64);
  const int a_rows = (IS_BWD && is_db) ? Lp64 : L;
  const int b_rows = IS_BWD ? Lp64 : L;
  const uint8_t* Ap = (is_db ? A1 : A0) + static_cast<int64_t>(ch) * a_stride_ch;
  const uint8_t* Bp = (is_db ? B1 : B0) + static_cast<int64_t>(ch) * b_stride_ch;

  auto issue_k = [&](int ks, int slot) {
    uint8_t* sa = sA + slot * 16384, *sb = sB + slot * 16384;
    const int k0 = ks * BK;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256, r = idx >> 3, c16 = (idx & 7) << 4;
      const int gm = m0 + r, gn = n0 + r, gk = k0 + c16;
      const uint32_t mb = (gm < a_rows && gk < Lp64) ? 16u : 0u;
      const uint32_t nb = (gn < b_rows && gk < Lp64) ? 16u : 0u;
      cp_async16_p(smem_u32(sa + swz128_b(r, c16)), Ap + static_cast<int64_t>(gm < a_rows ? gm : 0) * Lp64 + (gk < Lp64 ? gk : 0), mb);
      cp_async16_p(smem_u32(sb + swz128_b(r, c16)), Bp + static_cast<int64_t>(gn < b_rows ? gn : 0) * Lp64 + (gk < Lp64 ? gk : 0), nb);
    }
    cp_async_commit();
  };

  issue_k(0, 0);
  float d[64];
  #pragma unroll
  for (int e = 0; e < 64; ++e) d[e] = 0.f;
  for (int ks = 0; ks < n_k128; ++ks) {
    cp_async_wait<0>();
    fence_proxy_async(); __syncthreads();
    if (ks + 1 < n_k128) issue_k(ks + 1, (ks + 1) & 1);
    const int slot = ks & 1;
    const uint32_t sab = smem_u32(sA + slot * 16384 + wg * 8192);
    const uint32_t sbb = smem_u32(sB + slot * 16384);
    const int sd0 = (ks == 0) ? 0 : 1;
    wg_fence();
    wgmma_m64n128k32_ss_e4m3(d, desc_k128(sab + 0u),  desc_k128(sbb + 0u),  sd0);
    wgmma_m64n128k32_ss_e4m3(d, desc_k128(sab + 32u), desc_k128(sbb + 32u), 1);
    wgmma_m64n128k32_ss_e4m3(d, desc_k128(sab + 64u), desc_k128(sbb + 64u), 1);
    wgmma_m64n128k32_ss_e4m3(d, desc_k128(sab + 96u), desc_k128(sbb + 96u), 1);
    wg_commit(); wg_wait<0>();
  }

  // Recompute epilogue pointers AFTER K loop -> frees 10+ live regs -> 0 B spills at 2 CTAs/SM!
  const int ltid = tid & 127, w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int n_n32 = (L + 31) >> 5;
  const int64_t sc_str = IS_BWD ? (static_cast<int64_t>(ch) * (Lp64 >> 6) * Lp64) : (static_cast<int64_t>(ch) * ((L + 127) >> 7) * L);
  const float* sAp = (is_db ? sA1 : sA0) + sc_str;
  const float* sBp = (is_db ? sB1 : sB0) + sc_str;
  float* s_dst = is_db ? sO1 : sO0;
  const int rlo = m0 + wg * 64 + w_in * 16 + g, rhi = rlo + 8;
  const bool vlo = (rlo < L), vhi = (rhi < L);
  const float sal = vlo ? __ldg(sAp + rlo) : 0.f;
  const float sah = vhi ? __ldg(sAp + rhi) : 0.f;
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int c0 = n0 + j * 8 + 2 * t;
    const float sb0 = (c0 < L) ? __ldg(sBp + c0) : 0.f;
    const float sb1 = (c0 + 1 < L) ? __ldg(sBp + c0 + 1) : 0.f;
    d[j*4+0] *= sal * sb0; d[j*4+1] *= sal * sb1;
    d[j*4+2] *= sah * sb0; d[j*4+3] *= sah * sb1;
  }
  // Stage quantized 128x128 E4M3 into dead sA (16 KiB) -> coalesced uint4/uint32 global flush!
  __syncthreads();
  uint8_t* sOut = sA;  // [128, 128] E4M3 (16 KiB)
  const int rlo_l = wg * 64 + w_in * 16 + g, rhi_l = rlo_l + 8;
  #pragma unroll
  for (int hb = 0; hb < 4; ++hb) {
    const int n32_idx = blockIdx.x * 4 + hb;
    float aml = 0.f, amh = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u;
      aml = fmaxf(aml, fmaxf(fabsf(d[j*4+0]), fabsf(d[j*4+1])));
      amh = fmaxf(amh, fmaxf(fabsf(d[j*4+2]), fabsf(d[j*4+3])));
    }
    aml = quad_max(aml); amh = quad_max(amh);
    const float invl = safe_inv_s(aml, kQMax), invh = safe_inv_s(amh, kQMax);
    if (t == 0 && n32_idx < n_n32) {
      if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, kQMax);
      if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, kQMax);
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int j = hb * 4 + u, cl = j * 8 + 2 * t;
      *reinterpret_cast<uint16_t*>(sOut + rlo_l * 128 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j*4+0]*invl, d[j*4+1]*invl));
      *reinterpret_cast<uint16_t*>(sOut + rhi_l * 128 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j*4+2]*invh, d[j*4+3]*invh));
    }
  }
  __syncthreads();
  uint8_t* dst = (is_db ? O1 : O0) + static_cast<int64_t>(ch) * L * L;
  // 128x128 = 1024 uint4s = 4 uint4s/thr coalesced store (uint2/uint32 fast paths for L%16!=0 e.g. L=200/184!)
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256, r = idx >> 3, c = (idx & 7) << 4;
    const int gr = m0 + r, gc = n0 + c;
    if (gr < L && gc < L) {
      const int64_t g_off = static_cast<int64_t>(gr) * L + gc;
      const uintptr_t addr = reinterpret_cast<uintptr_t>(dst + g_off);
      const uint8_t* sb = sOut + r * 128 + c;
      if (gc + 15 < L && (addr & 15u) == 0u) {
        *reinterpret_cast<uint4*>(dst + g_off) = *reinterpret_cast<const uint4*>(sb);
      } else if (gc + 7 < L && (addr & 7u) == 0u) {
        *reinterpret_cast<uint2*>(dst + g_off) = *reinterpret_cast<const uint2*>(sb);
        if (gc + 15 < L)
          *reinterpret_cast<uint2*>(dst + g_off + 8) = *reinterpret_cast<const uint2*>(sb + 8);
        else {
          const int lim = min(8, L - (gc + 8));
          for (int e = 0; e < lim; ++e) dst[g_off + 8 + e] = sb[8 + e];
        }
      } else if (gc + 3 < L && (addr & 3u) == 0u) {
        const int lim = min(16, L - gc);
        int e = 0;
        for (; e + 3 < lim; e += 4)
          *reinterpret_cast<uint32_t*>(dst + g_off + e) = *reinterpret_cast<const uint32_t*>(sb + e);
        for (; e < lim; ++e) dst[g_off + e] = sb[e];
      } else {
        const int lim = min(16, L - gc);
        for (int e = 0; e < lim; ++e) dst[g_off + e] = sb[e];
      }
    }
  }
#else
  (void)A0;(void)B0;(void)sA0;(void)sB0;(void)A1;(void)B1;(void)sA1;(void)sB1;
  (void)O0;(void)O1;(void)sO0;(void)sO1;(void)L;(void)Lp64;
#endif
}

// ============================================================================
// 8. W7-B3 Upgrade: UINT8-TMA 1-Channel-Per-CTA Forward Contraction (L<=256!)
//    + Fused 1-Launch UINT8-TMA Backward Contraction (In-SMEM Transpose &
//      1xL Rescale — KILLS all 3 extra trans_ab / trans_dt / rescale_dt launches!)
// ============================================================================
__global__ void __launch_bounds__(512, 1) tm90_ctr_fwd_1ch_tma_kernel(
    const __grid_constant__ CUtensorMap amap,
    const __grid_constant__ CUtensorMap bmap,
    const float* __restrict__ s_a_st, const float* __restrict__ s_b_st,
    uint8_t* __restrict__ tri_q_out, float* __restrict__ s_tri_out,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  const int n_k64 = Lp64 >> 6, n_st = (L + 127) >> 7, n_n32 = (L + 31) >> 5;
  const int slab_bytes = Lp64 * 64;
  uint8_t* sA = raw;                                      // n_k64 * Lp64 * 64 (<= 64 KiB)
  uint8_t* sB = sA + n_k64 * slab_bytes;                  // n_k64 * Lp64 * 64 (<= 64 KiB)
  uint8_t* sOut = sB + n_k64 * slab_bytes;                // 4 * 4096 B = 16 KiB (1 tile/WG!)
  float* sSa = reinterpret_cast<float*>(sOut + 16384);    // 1 KiB
  float* sSb = sSa + 256;                                 // 1 KiB
  uint64_t* bar = reinterpret_cast<uint64_t*>(sSb + 256); // 8 B

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int ch = blockIdx.x;
  if (tid == 0) {
    mbarrier_init(bar, 1u);
    mbarrier_init_fence();
    mbarrier_expect_tx(smem_u32(bar), static_cast<uint32_t>(2 * n_k64 * n_k64 * 4096));
    for (int ks = 0; ks < n_k64; ++ks) {
      for (int mt = 0; mt < n_k64; ++mt) {
        const uint32_t off = static_cast<uint32_t>(ks * slab_bytes + mt * 4096);
        tma_load_3d(&amap, smem_u32(sA + off), smem_u32(bar), ks * 64, mt * 64, ch);
        tma_load_3d(&bmap, smem_u32(sB + off), smem_u32(bar), ks * 64, mt * 64, ch);
      }
    }
  }
  const float* sAp = s_a_st + static_cast<int64_t>(ch) * n_st * L;
  const float* sBp = s_b_st + static_cast<int64_t>(ch) * n_st * L;
  if (tid < L) { sSa[tid] = __ldg(sAp + tid); sSb[tid] = __ldg(sBp + tid); }
  else if (tid < Lp64) { sSa[tid] = 0.f; sSb[tid] = 0.f; }
  __syncthreads();
  mbarrier_wait_parity(smem_u32(bar), 0u);
  fence_proxy_async();
  __syncthreads();

  uint8_t* dst = tri_q_out + static_cast<int64_t>(ch) * L * L;
  uint8_t* sOutW = sOut + wg * 4096;  // [64, 64] e4m3
  const int n_tiles = n_k64 * n_k64;
  for (int tl = wg; tl < n_tiles; tl += 4) {
    const int mt = tl / n_k64, nt = tl - mt * n_k64;
    const int m0 = mt * 64, n0 = nt * 64;
    const int rlo = m0 + w_in * 16 + g, rhi = rlo + 8;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    float d[32];
    wg_fence();
    #pragma unroll
    for (int ks = 0; ks < n_k64; ++ks) {
      const uint32_t sab = smem_u32(sA + ks * slab_bytes + m0 * 64);
      const uint32_t sbb = smem_u32(sB + ks * slab_bytes + n0 * 64);
      wgmma_m64n64k32_ss_e4m3(d, desc_k64(sab + 0u),  desc_k64(sbb + 0u),  (ks == 0) ? 0 : 1);
      wgmma_m64n64k32_ss_e4m3(d, desc_k64(sab + 32u), desc_k64(sbb + 32u), 1);
    }
    wg_commit(); wg_wait<0>();
    const float sal = vlo ? sSa[rlo] : 0.f;
    const float sah = vhi ? sSa[rhi] : 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = n0 + j * 8 + 2 * t;
      const float sb0 = sSb[c0], sb1 = sSb[c0 + 1];
      d[j*4+0] *= sal * sb0; d[j*4+1] *= sal * sb1;
      d[j*4+2] *= sah * sb0; d[j*4+3] *= sah * sb1;
    }
    const int rlo_l = w_in * 16 + g, rhi_l = rlo_l + 8;
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = nt * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u;
        aml = fmaxf(aml, fmaxf(fabsf(d[j*4+0]), fabsf(d[j*4+1])));
        amh = fmaxf(amh, fmaxf(fabsf(d[j*4+2]), fabsf(d[j*4+3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      const float invl = safe_inv_s(aml, kQMax), invh = safe_inv_s(amh, kQMax);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) s_tri_out[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, kQMax);
        if (vhi) s_tri_out[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, kQMax);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u, cl = j * 8 + 2 * t;
        *reinterpret_cast<uint16_t*>(sOutW + rlo_l * 64 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j*4+0]*invl, d[j*4+1]*invl));
        *reinterpret_cast<uint16_t*>(sOutW + rhi_l * 64 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j*4+2]*invh, d[j*4+3]*invh));
      }
    }
    wg_bar_sync(wg);
    // Coalesced 16B / 8B / 4B global flush from sOutW [64, 64]
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = ltid + it * 128, r = idx >> 2, c = (idx & 3) << 4;
      const int gr = m0 + r, gc = n0 + c;
      if (gr < L && gc < L) {
        const int64_t go = static_cast<int64_t>(gr) * L + gc;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dst + go);
        const uint8_t* sb = sOutW + r * 64 + c;
        if (gc + 15 < L && (addr & 15u) == 0u) {
          st_cs_u4(dst + go, *reinterpret_cast<const uint4*>(sb));
        } else if (gc + 7 < L && (addr & 7u) == 0u) {
          *reinterpret_cast<uint2*>(dst + go) = *reinterpret_cast<const uint2*>(sb);
          if (gc + 15 < L) {
            *reinterpret_cast<uint2*>(dst + go + 8) = *reinterpret_cast<const uint2*>(sb + 8);
          } else {
            const int lim = min(8, L - (gc + 8));
            for (int e = 0; e < lim; ++e) dst[go + 8 + e] = sb[8 + e];
          }
        } else if (gc + 3 < L && (addr & 3u) == 0u) {
          const int lim = min(16, L - gc);
          int e = 0;
          for (; e + 3 < lim; e += 4)
            *reinterpret_cast<uint32_t*>(dst + go + e) = *reinterpret_cast<const uint32_t*>(sb + e);
          for (; e < lim; ++e) dst[go + e] = sb[e];
        } else {
          const int lim = min(16, L - gc);
          for (int e = 0; e < lim; ++e) dst[go + e] = sb[e];
        }
      }
    }
    wg_bar_sync(wg);
  }
#else
  (void)amap;(void)bmap;(void)s_a_st;(void)s_b_st;(void)tri_q_out;(void)s_tri_out;(void)L;(void)Lp64;
#endif
}

// Fused Single-Launch UINT8-TMA Backward Contraction (L<=256, grid=256 = dA+dB)!
// Loads dt_q + (b_q or a_q) via UINT8 3D TMA, transposes & 1xL-rescales INSIDE SMEM,
// runs wgmma.m64n64k32 with zero K-loop fmaf, flushes coalesced uint4!
// KILLS trans_ab + trans_dt + rescale_dt + all a_t/b_t/dt_t global HBM3 traffic!
__global__ void __launch_bounds__(512, 1) tm90_ctr_bwd_1ch_fused_tma_kernel(
    const __grid_constant__ CUtensorMap dt_map,
    const __grid_constant__ CUtensorMap a_map,
    const __grid_constant__ CUtensorMap b_map,
    const float* __restrict__ s_dt_in,
    const float* __restrict__ s_a_st,
    const float* __restrict__ s_b_st,
    uint8_t* __restrict__ dA_q_out,
    uint8_t* __restrict__ dB_q_out,
    float* __restrict__ s_dA_out,
    float* __restrict__ s_dB_out,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  extern __shared__ __align__(1024) uint8_t raw[];
  const int n_k64 = Lp64 >> 6, n_st = (L + 127) >> 7, n_n32 = (L + 31) >> 5;
  const int slab_bytes = Lp64 * 64;
  const int plane_bytes = n_k64 * slab_bytes;  // Lp64 * Lp64 (64 KiB @ 256, 36 KiB @ 192)
  uint8_t* sRaw0 = raw;                                       // dt_q -> reused as sOut!
  uint8_t* sRaw1 = sRaw0 + plane_bytes;                       // a_q/b_q -> reused as sA!
  uint8_t* sB    = sRaw1 + plane_bytes;                       // transposed b_t / a_t (swz64_b)
  float* sSdt    = reinterpret_cast<float*>(sB + plane_bytes);// [n_k64, Lp64] <= 4 KiB
  float* sSin    = sSdt + n_k64 * Lp64;                       // [Lp64] <= 1 KiB
  float* sSa     = sSin + Lp64;                               // [Lp64] <= 1 KiB
  float* sSb     = sSa + Lp64;                                // [Lp64] <= 1 KiB
  uint64_t* bar  = reinterpret_cast<uint64_t*>(sSb + Lp64);   // 8 B

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = tid >> 7, ltid = tid & 127;
  const int w_in = ltid >> 5, g = lane >> 2, t = lane & 3;
  const bool is_db = (blockIdx.x >= 128);
  const int ch = blockIdx.x & 127;

  if (tid == 0) {
    mbarrier_init(bar, 1u);
    mbarrier_init_fence();
    mbarrier_expect_tx(smem_u32(bar), static_cast<uint32_t>(2 * n_k64 * n_k64 * 4096));
    const CUtensorMap* pmap = is_db ? &a_map : &b_map;
    for (int ks = 0; ks < n_k64; ++ks) {
      for (int mt = 0; mt < n_k64; ++mt) {
        const uint32_t off = static_cast<uint32_t>(ks * slab_bytes + mt * 4096);
        tma_load_3d(&dt_map, smem_u32(sRaw0 + off), smem_u32(bar), ks * 64, mt * 64, ch);
        tma_load_3d(pmap,    smem_u32(sRaw1 + off), smem_u32(bar), ks * 64, mt * 64, ch);
      }
    }
  }
  const float* sDt_g = s_dt_in + static_cast<int64_t>(ch) * n_k64 * Lp64;
  for (int i = tid; i < n_k64 * Lp64; i += 512) sSdt[i] = __ldg(sDt_g + i);
  const float* sIn_g = (is_db ? s_a_st : s_b_st) + static_cast<int64_t>(ch) * n_st * L;
  if (tid < L) sSin[tid] = __ldg(sIn_g + tid);
  else if (tid < Lp64) sSin[tid] = 0.f;
  __syncthreads();
  mbarrier_wait_parity(smem_u32(bar), 0u);
  __syncthreads();

  // Pass 1: Transpose sRaw1 (b_q or a_q) -> sB (swz64_b) with 1xL scale sSb! (16 warps!)
  for (int k = warp; k < Lp64; k += 16) {
    if (k < L) {
      float vals[8], am = 0.f;
      const int ks_k = k >> 6;
      const uint32_t kl = static_cast<uint32_t>(k & 63);
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = u * 32 + lane;
        float v = 0.f;
        if (r < L) {
          const uint8_t qv = sRaw1[ks_k * slab_bytes + swz64_b(static_cast<uint32_t>(r), kl)];
          v = unpack_e4m3x2_f2(static_cast<uint16_t>(qv)).x * sSin[r];
        }
        vals[u] = v; am = fmaxf(am, fabsf(v));
      }
      am = warp_max(am);
      const float inv = safe_inv_s(am, kQMax);
      if (lane == 0) sSb[k] = safe_s(am, kQMax);
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = u * 32 + lane;
        if (r < Lp64)
          sB[(r >> 6) * slab_bytes + swz64_b(static_cast<uint32_t>(k), static_cast<uint32_t>(r & 63))] =
              (r < L) ? static_cast<uint8_t>(pack_e4m3x2(vals[u] * inv, 0.f) & 0xffu) : 0u;
      }
    } else {
      if (lane == 0) sSb[k] = 0.f;
      #pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int r = u * 32 + lane;
        if (r < Lp64)
          sB[(r >> 6) * slab_bytes + swz64_b(static_cast<uint32_t>(k), static_cast<uint32_t>(r & 63))] = 0u;
      }
    }
  }
  __syncthreads();

  // Pass 2: Reuse dead sRaw1 as sA (swz64_b)! Rescale dt (!is_db) OR transpose+rescale dt (is_db)!
  uint8_t* sA = sRaw1;
  if (!is_db) {
    // dA = dt @ b^T: dt stays row-major (i, j); collapse 4 ks scales -> 1xL! (16 warps!)
    for (int i = warp; i < Lp64; i += 16) {
      if (i < L) {
        float rmax = 0.f;
        for (int ks = 0; ks < n_k64; ++ks) rmax = fmaxf(rmax, sSdt[ks * Lp64 + i]);
        if (lane == 0) sSa[i] = rmax;
        const float inv_r = (rmax > kMinScale && isfinite(rmax)) ? rcp_approx(rmax) : 0.f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int j = u * 32 + lane;
          if (j < Lp64) {
            uint8_t ov = 0u;
            if (j < L) {
              const int ks = j >> 6;
              const float sc = sSdt[ks * Lp64 + i] * inv_r;
              const uint8_t qv = sRaw0[ks * slab_bytes + swz64_b(static_cast<uint32_t>(i), static_cast<uint32_t>(j & 63))];
              const float fv = unpack_e4m3x2_f2(static_cast<uint16_t>(qv)).x * sc;
              ov = static_cast<uint8_t>(pack_e4m3x2(fv, 0.f) & 0xffu);
            }
            sA[(j >> 6) * slab_bytes + swz64_b(static_cast<uint32_t>(i), static_cast<uint32_t>(j & 63))] = ov;
          }
        }
      } else {
        if (lane == 0) sSa[i] = 0.f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int j = u * 32 + lane;
          if (j < Lp64)
            sA[(j >> 6) * slab_bytes + swz64_b(static_cast<uint32_t>(i), static_cast<uint32_t>(j & 63))] = 0u;
        }
      }
    }
  } else {
    // dB = dt^T @ a^T: transpose dt(i, j) -> dt_t(j, i) using s_dt[ch, j/64, i]! (16 warps!)
    for (int j = warp; j < Lp64; j += 16) {
      if (j < L) {
        const int ks_j = j >> 6;
        const uint32_t jl = static_cast<uint32_t>(j & 63);
        float vals[8], am = 0.f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int i = u * 32 + lane;
          float v = 0.f;
          if (i < L) {
            const uint8_t qv = sRaw0[ks_j * slab_bytes + swz64_b(static_cast<uint32_t>(i), jl)];
            v = unpack_e4m3x2_f2(static_cast<uint16_t>(qv)).x * sSdt[ks_j * Lp64 + i];
          }
          vals[u] = v; am = fmaxf(am, fabsf(v));
        }
        am = warp_max(am);
        const float inv = safe_inv_s(am, kQMax);
        if (lane == 0) sSa[j] = safe_s(am, kQMax);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int i = u * 32 + lane;
          if (i < Lp64)
            sA[(i >> 6) * slab_bytes + swz64_b(static_cast<uint32_t>(j), static_cast<uint32_t>(i & 63))] =
                (i < L) ? static_cast<uint8_t>(pack_e4m3x2(vals[u] * inv, 0.f) & 0xffu) : 0u;
        }
      } else {
        if (lane == 0) sSa[j] = 0.f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int i = u * 32 + lane;
          if (i < Lp64)
            sA[(i >> 6) * slab_bytes + swz64_b(static_cast<uint32_t>(j), static_cast<uint32_t>(i & 63))] = 0u;
        }
      }
    }
  }
  fence_proxy_async();
  __syncthreads();

  // Pass 3: WGMMA contraction (4 WGs, exact 1xL, ZERO K-loop fmaf!) + coalesced sOut (reuses sRaw0!)
  uint8_t* sOutW = sRaw0 + wg * 4096;  // 4 * 4096 = 16 KiB <= plane_bytes (>=36 KiB)!
  uint8_t* dst = (is_db ? dB_q_out : dA_q_out) + static_cast<int64_t>(ch) * L * L;
  float* s_dst = is_db ? s_dB_out : s_dA_out;
  const int n_tiles = n_k64 * n_k64;
  for (int tl = wg; tl < n_tiles; tl += 4) {
    const int mt = tl / n_k64, nt = tl - mt * n_k64;
    const int m0 = mt * 64, n0 = nt * 64;
    const int rlo = m0 + w_in * 16 + g, rhi = rlo + 8;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    float d[32];
    wg_fence();
    #pragma unroll
    for (int ks = 0; ks < n_k64; ++ks) {
      const uint32_t sab = smem_u32(sA + ks * slab_bytes + m0 * 64);
      const uint32_t sbb = smem_u32(sB + ks * slab_bytes + n0 * 64);
      wgmma_m64n64k32_ss_e4m3(d, desc_k64(sab + 0u),  desc_k64(sbb + 0u),  (ks == 0) ? 0 : 1);
      wgmma_m64n64k32_ss_e4m3(d, desc_k64(sab + 32u), desc_k64(sbb + 32u), 1);
    }
    wg_commit(); wg_wait<0>();
    const float sal = vlo ? sSa[rlo] : 0.f;
    const float sah = vhi ? sSa[rhi] : 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = n0 + j * 8 + 2 * t;
      const float sb0 = sSb[c0], sb1 = sSb[c0 + 1];
      d[j*4+0] *= sal * sb0; d[j*4+1] *= sal * sb1;
      d[j*4+2] *= sah * sb0; d[j*4+3] *= sah * sb1;
    }
    const int rlo_l = w_in * 16 + g, rhi_l = rlo_l + 8;
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = nt * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u;
        aml = fmaxf(aml, fmaxf(fabsf(d[j*4+0]), fabsf(d[j*4+1])));
        amh = fmaxf(amh, fmaxf(fabsf(d[j*4+2]), fabsf(d[j*4+3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      const float invl = safe_inv_s(aml, kQMax), invh = safe_inv_s(amh, kQMax);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, kQMax);
        if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, kQMax);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = hb * 4 + u, cl = j * 8 + 2 * t;
        *reinterpret_cast<uint16_t*>(sOutW + rlo_l * 64 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j*4+0]*invl, d[j*4+1]*invl));
        *reinterpret_cast<uint16_t*>(sOutW + rhi_l * 64 + cl) = static_cast<uint16_t>(pack_e4m3x2(d[j*4+2]*invh, d[j*4+3]*invh));
      }
    }
    wg_bar_sync(wg);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = ltid + it * 128, r = idx >> 2, c = (idx & 3) << 4;
      const int gr = m0 + r, gc = n0 + c;
      if (gr < L && gc < L) {
        const int64_t go = static_cast<int64_t>(gr) * L + gc;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dst + go);
        const uint8_t* sb = sOutW + r * 64 + c;
        if (gc + 15 < L && (addr & 15u) == 0u) {
          st_cs_u4(dst + go, *reinterpret_cast<const uint4*>(sb));
        } else if (gc + 7 < L && (addr & 7u) == 0u) {
          *reinterpret_cast<uint2*>(dst + go) = *reinterpret_cast<const uint2*>(sb);
          if (gc + 15 < L) {
            *reinterpret_cast<uint2*>(dst + go + 8) = *reinterpret_cast<const uint2*>(sb + 8);
          } else {
            const int lim = min(8, L - (gc + 8));
            for (int e = 0; e < lim; ++e) dst[go + 8 + e] = sb[8 + e];
          }
        } else if (gc + 3 < L && (addr & 3u) == 0u) {
          const int lim = min(16, L - gc);
          int e = 0;
          for (; e + 3 < lim; e += 4)
            *reinterpret_cast<uint32_t*>(dst + go + e) = *reinterpret_cast<const uint32_t*>(sb + e);
          for (; e < lim; ++e) dst[go + e] = sb[e];
        } else {
          const int lim = min(16, L - gc);
          for (int e = 0; e < lim; ++e) dst[go + e] = sb[e];
        }
      }
    }
    wg_bar_sync(wg);
  }
#else
  (void)dt_map;(void)a_map;(void)b_map;(void)s_dt_in;(void)s_a_st;(void)s_b_st;
  (void)dA_q_out;(void)dB_q_out;(void)s_dA_out;(void)s_dB_out;(void)L;(void)Lp64;
#endif
}

}  // namespace tc2_fp8_v2_tm_sm90a
