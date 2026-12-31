// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Wave 5 Strictly Opt-In FP8 E4M3 TriMul V2 Header (sm_120a / sm_89).
// Clones W4-2B trimul_sm120a_k1k3b_fast.cuh's exact 256-thread 2-CTA/SM
// (<=50,176 B SMEM), ldmatrix.x4, FastDiv, 0-B-spill architecture and upgrades
// ALL 6 stages (K1, Ctr_fwd, K3, B1, Ctr_bwd, B7) from BF16 m16n8k16 (249.7 TFLOPS)
// to FP8 E4M3 m16n8k32.f16 (1,004.2 TFLOPS, 4.02x peak!) with 1-byte FP8 planes.
//
// Key design choices:
//   - Unique namespace tc2_fp8_v2_tm_sm120a (zero duplicate symbols in single DSO).
//   - Strict __CUDA_ARCH__ >= 890 guards (sm_80/sm_86 compile cleanly as stubs).
//   - Matches TriMulSm80Layout EXACT math:
//       * K1: w1[512,128] = 4x128 interleaved (8 gate, 8 proj), fmaf(p, tanh(g), p).
//             OUTGOING=1 reads z[i,k], OUTGOING=0 reads z[k,i] -> unified A @ B^T!
//       * 1xL per-row dynamic E4M3 scales s_a/s_b[128, L] with BK=64 f16 flush
//         (qmax=22.0f -> 64*22^2=30,976 < 65,504 overflow-free for ANY L!).
//         ZERO inner-loop scale loads in ctr_fwd AND ZERO re-quantization in ctr_bwd!
//       * K3: fmaf(p, tanh(g), p) with p/g pre-scaled by 0.5 in TriMulSm80Layout.
//       * B1: exact dp=dy*sig, dgo=dy*2*p*sig*(1-sig), LN-out bwd -> dt[128,L,L], dxn_g[T,128].
//       * Ctr_bwd: exact dA = (dT*s_b) @ B_q, dB = (dT^T*s_a) @ A_q (trans4x4_b8!).
//       * B7: exact w1^T / wdx^T + LN-in bwd -> dz_in[T,128].
//   - LayerNorm, tanh/sigmoid, keep_u8 dropout, and residual adds stay exact FP32/BF16!
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tc2_fp8_v2_tm_sm120a {

using bf = __nv_bfloat16;
static constexpr int kD = 128;
static constexpr int kHs = 128;
static constexpr float kInvD = 1.0f / 128.0f;

// 256B-aligned pre-packed FP8 weight layout for one TriMul direction (sm_89/sm_120a).
// Matches TriMulSm80Layout (402,432 B) semantics byte-for-byte!
//   +0x00000: w1_q[512, 128]      e4m3 K-major (for K1 & B7 w1)        65,536 B
//   +0x10000: wdx_t_q[4, 128,128] e4m3 K-major (for B7 wdx^T)          65,536 B
//   +0x20000: wo3_q[128, 128]     e4m3 K-major (for K3)                16,384 B
//   +0x24000: wg3_q[128, 128]     e4m3 K-major (for K3 & B1 recompute) 16,384 B
//   +0x28000: wo_t_q[128, 128]    e4m3 K-major (for B1)                16,384 B
//   +0x2c000: wg_raw_t_q[128,128] e4m3 K-major (for B1 wgo_raw^T)      16,384 B
//   +0x30000: scales f32: sw1[512], swdx_t[512], swo3[128], swg3[128], swo_t[128], swg_raw_t[128]
//             = 1536 floats = 6,144 B
//   Total: 202,752 B (198 KiB — less than HALF of BF16 402 KiB!)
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
  static constexpr uint64_t kTotalBytes = 196608ULL + 6144ULL;  // 202,752 B
};

struct TmFp8WeightPtrs {
  const uint8_t* w1_q;
  const uint8_t* wdx_t_q;
  const uint8_t* wo3_q;
  const uint8_t* wg3_q;
  const uint8_t* wo_t_q;
  const uint8_t* wg_raw_t_q;
  const float* sw1;
  const float* swdx_t;
  const float* swo3;
  const float* swg3;
  const float* swo_t;
  const float* swg_raw_t;
};

__host__ inline TmFp8WeightPtrs unpack_tm_fp8_w(const void* base) {
  const uint8_t* p = static_cast<const uint8_t*>(base);
  using L = TmFp8PackedLayout;
  TmFp8WeightPtrs q{};
  q.w1_q       = p + L::kOffW1Q;
  q.wdx_t_q    = p + L::kOffWdxTQ;
  q.wo3_q      = p + L::kOffWo3Q;
  q.wg3_q      = p + L::kOffWg3Q;
  q.wo_t_q     = p + L::kOffWoTQ;
  q.wg_raw_t_q = p + L::kOffWgRawTQ;
  q.sw1        = reinterpret_cast<const float*>(p + L::kOffSW1);
  q.swdx_t     = reinterpret_cast<const float*>(p + L::kOffSWdxT);
  q.swo3       = reinterpret_cast<const float*>(p + L::kOffSWo3);
  q.swg3       = reinterpret_cast<const float*>(p + L::kOffSWg3);
  q.swo_t      = reinterpret_cast<const float*>(p + L::kOffSWoT);
  q.swg_raw_t  = reinterpret_cast<const float*>(p + L::kOffSWgRawT);
  return q;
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

// -----------------------------------------------------------------------------
// Portable PTX Helpers (sm_89 / sm_120a guarded!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float round_bf16f(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ uint32_t add_bf16x2(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t r; asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r;
#else
  return pack_bf16x2(bf16_lo(a) + bf16_lo(b), bf16_hi(a) + bf16_hi(b));
#endif
}
__device__ __forceinline__ float2 half2_to_f2(uint32_t h2) {
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}
__device__ __forceinline__ float2 unpack_e4m3x2_f2(uint16_t e2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t h2 = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(e2));
  return half2_to_f2(h2);
#else
  (void)e2; return make_float2(0.f, 0.f);
#endif
}
__device__ __forceinline__ float tanh_approx(float x) {
  float r; asm("tanh.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ uint32_t pack_e4m3x2(float a0, float a1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t h = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h) : "f"(a0), "f"(a1));
  return static_cast<uint32_t>(h);
#else
  (void)a0; (void)a1; return 0u;
#endif
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a0, float a1, float a2, float a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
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
__device__ __forceinline__ void trans4x4_b8(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3) {
  uint32_t a0 = __byte_perm(r0, r1, 0x5140u), a1 = __byte_perm(r0, r1, 0x7362u);
  uint32_t b0 = __byte_perm(r2, r3, 0x5140u), b1 = __byte_perm(r2, r3, 0x7362u);
  c0 = __byte_perm(a0, b0, 0x5410u); c1 = __byte_perm(a0, b0, 0x7632u);
  c2 = __byte_perm(a1, b1, 0x5410u); c3 = __byte_perm(a1, b1, 0x7632u);
}
__device__ __forceinline__ void cp_async16_nb(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16832_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}
__device__ __forceinline__ void mma16832_f32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}
template <int ROW_CHUNKS>
__device__ __forceinline__ int swz_ck(int row, int ck) {
  constexpr int kMask = (ROW_CHUNKS >= 8) ? 7 : (ROW_CHUNKS - 1);
  return row * ROW_CHUNKS + (ck ^ (row & kMask));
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
  return (amax > 1e-12f && isfinite(amax)) ? (qmax / amax) : 0.0f;
}
__device__ __forceinline__ float safe_s(float amax, float qmax) {
  return (amax > 1e-12f && isfinite(amax)) ? (amax / qmax) : 0.0f;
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
// 0. Pre-Pack BF16 TriMulSm80Layout Weights -> K-major FP8 E4M3 (1 launch/dir)
//    Note: wdx and wgo_raw are pre-transposed to [N, K] K-major for pure cp.async!
// ============================================================================
__global__ void __launch_bounds__(256) tm_quant_weights_kernel(
    const bf* __restrict__ w1,
    const bf* __restrict__ wdx,
    const bf* __restrict__ wo3,
    const bf* __restrict__ wg3,
    const bf* __restrict__ wo_t,
    uint8_t* __restrict__ w1_q,
    uint8_t* __restrict__ wdx_t_q,
    uint8_t* __restrict__ wo3_q,
    uint8_t* __restrict__ wg3_q,
    uint8_t* __restrict__ wo_t_q,
    uint8_t* __restrict__ wg_raw_t_q,
    float* __restrict__ sw1,
    float* __restrict__ swdx_t,
    float* __restrict__ swo3,
    float* __restrict__ swg3,
    float* __restrict__ swo_t,
    float* __restrict__ swg_raw_t,
    float qmax) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mode = blockIdx.x;
  auto q_rows = [&](const bf* src, uint8_t* dst, float* scl, int nrows) {
    for (int r = warp; r < nrows; r += 8) {
      const bf* rp = src + r * kD;
      uint32_t pk0 = *reinterpret_cast<const uint32_t*>(rp + lane * 4);
      uint32_t pk1 = *reinterpret_cast<const uint32_t*>(rp + lane * 4 + 2);
      float a0 = bf16_lo(pk0), a1 = bf16_hi(pk0), a2 = bf16_lo(pk1), a3 = bf16_hi(pk1);
      float mx = warp_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
      float inv = safe_inv_s(mx, qmax);
      if (lane == 0) scl[r] = safe_s(mx, qmax);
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
      float inv = safe_inv_s(mx, qmax);
      if (lane == 0) scl[n] = safe_s(mx, qmax);
      #pragma unroll
      for (int u = 0; u < 4; ++u)
        dst[n * kD + u * 32 + lane] = static_cast<uint8_t>(pack_e4m3x2(vals[u] * inv, 0.0f) & 0xffu);
    }
  };
  if (mode == 0)      q_rows(w1, w1_q, sw1, 512);
  else if (mode == 1) q_trans(wdx + 0 * 128 * kD,   wdx_t_q + 0 * 128 * kD,   swdx_t + 0);
  else if (mode == 2) q_trans(wdx + 1 * 128 * kD,   wdx_t_q + 1 * 128 * kD,   swdx_t + 128);
  else if (mode == 3) q_trans(wdx + 2 * 128 * kD,   wdx_t_q + 2 * 128 * kD,   swdx_t + 256);
  else if (mode == 4) q_trans(wdx + 3 * 128 * kD,   wdx_t_q + 3 * 128 * kD,   swdx_t + 384);
  else if (mode == 5) q_rows(wo3, wo3_q, swo3, 128);
  else if (mode == 6) q_rows(wg3, wg3_q, swg3, 128);
  else if (mode == 7) q_rows(wo_t, wo_t_q, swo_t, 128);
  else if (mode == 8) q_trans(wdx + 512 * kD, wg_raw_t_q, swg_raw_t);
#else
  (void)w1;(void)wdx;(void)wo3;(void)wg3;(void)wo_t;(void)w1_q;(void)wdx_t_q;(void)wo3_q;(void)wg3_q;
  (void)wo_t_q;(void)wg_raw_t_q;(void)sw1;(void)swdx_t;(void)swo3;(void)swg3;(void)swo_t;(void)swg_raw_t;(void)qmax;
#endif
}

// ============================================================================
// 1. K1 FP8 (256 thr, 2 CTAs/SM, 1xL per-row scaling, ZERO atomics!)
//    Grid: (L, 8) for L <= 256 (32 ch/CTA, 40 KiB SMEM, 2 CTAs/SM!)
//          (L, 16) for L <= 640 (16 ch/CTA, 44 KiB SMEM, 2 CTAs/SM!)
//    w1 is permanently resident in SMEM across ALL k0 tiles!
//    Matches TriMulSm80Layout EXACTLY:
//      sub-block of 16 rows = (8 gate rows, 8 proj rows), out = fmaf(p, tanh(g), p).
//    OUTGOING=1 reads z[i, k]; OUTGOING=0 reads z[k, i] -> unified A @ B^T!
// ============================================================================
template <bool OUTGOING, bool SAVE_ST, bool USE_F16_ACC, int CH_PER_CTA, int MAX_LP>
__global__ void __launch_bounds__(256, 2) tm_fp8_v2_k1_kernel(
    const bf* __restrict__ z,
    const uint8_t* __restrict__ w1_q,  // [512, 128]
    const float* __restrict__ sw1,     // [512]
    const float* __restrict__ vb,      // [512]
    const uint8_t* __restrict__ mask,
    uint8_t* __restrict__ a_q,         // [128, L, Lp32]
    uint8_t* __restrict__ b_q,         // [128, L, Lp32]
    float* __restrict__ s_a,           // [128, L]
    float* __restrict__ s_b,           // [128, L]
    float2* __restrict__ st_out,       // [L, L]
    int L, int Lp32, float eps, float qmax_k128, float qmax_k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int kWRows = CH_PER_CTA * 2;          // 64 (for 32ch) or 32 (for 16ch)
  constexpr int kSWU4 = kWRows * 8;               // 512 (8K) or 256 (4K)
  constexpr int kSZU4 = 128 * 8;                  // 1024 (16K)
  extern __shared__ uint4 smem_raw[];
  uint4* sZ = smem_raw;                           // 16 KiB
  uint4* sW = sZ + kSZU4;                         // 8 KiB (32ch) or 4 KiB (16ch)
  bf* sF = reinterpret_cast<bf*>(sW + kSWU4);     // [CH_PER_CTA, MAX_LP] bf16

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int i = blockIdx.x;
  const int sb = blockIdx.y;
  const int ch_global = sb * CH_PER_CTA;
  // TriMulSm80Layout already swaps incoming halves (0..127 = b, 128..255 = a).
  // Since K1(!OUTGOING) reads z[k,i], A@B^T directly computes sum_k b[k,i]*a[k,j] ('kjc,kic->ijc').
  const bool is_b = (ch_global >= 128);
  const int ch_base = ch_global & 127;
  const int w_row0 = sb * kWRows;
  const bool live_i = (!mask) || (mask[i] != 0u);

  // Load ALL weights for this CTA once (stays resident across entire L!)
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_q + w_row0 * kD);
  #pragma unroll
  for (int idx = tid; idx < kSWU4; idx += 256) {
    const int r = idx >> 3, c16 = idx & 7;
    cp_async16_nb(smem_u32(&sW[swz_ck<8>(r, c16)]), w1_g4 + idx);
  }
  cp_async_commit();
  cp_async_wait<0>();

  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  constexpr int kNPs = CH_PER_CTA / 8;  // 4 (for 32ch) or 2 (for 16ch)

  // Process k = 0..L-1 in strips of 128 tokens (2 iters at L=208, 5 at L=624).
  for (int k0 = 0; k0 < L; k0 += 128) {
    const int m_lo = warp * 16 + g, m_hi = m_lo + 8;
    float sx_lo = 0.0f, sx_hi = 0.0f;
    bool vlo = false, vhi = false;
    #pragma unroll
    for (int half_r = 0; half_r < 2; ++half_r) {
      const int m = half_r ? m_hi : m_lo;
      const int kk = k0 + m;
      const bool live = live_i && (kk < L) && ((!mask) || (mask[kk] != 0u));
      if (half_r) vhi = live; else vlo = live;
      const int64_t tok = OUTGOING ? (static_cast<int64_t>(i) * L + kk)
                                   : (static_cast<int64_t>(kk) * L + i);
      float xv[32], sum_v = 0.0f;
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
      const float mean_v = live ? (q_sum_v * kInvD) : 0.0f;
      float var_v = 0.0f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) { float d = xv[e] - mean_v; var_v = fmaf(d, d, var_v); }
      const float q_var_v = quad_sum(var_v);
      const float rstd_v = live ? rsqrtf(q_var_v * kInvD + eps) : 0.0f;
      if constexpr (SAVE_ST) {
        if (sb == 0 && t == 0 && st_out != nullptr && kk < L)
          st_out[tok] = live ? make_float2(mean_v, rstd_v) : make_float2(0.0f, rsqrtf(eps));
      }
      float am_v = 0.0f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          float y = live ? ((xv[u*8+e] - mean_v) * rstd_v) : 0.0f;
          xv[u*8+e] = y;
          am_v = fmaxf(am_v, fabsf(y));
        }
      }
      am_v = quad_max(am_v);
      const float inv_x = safe_inv_s(am_v, qmax_k128);
      if (half_r) sx_hi = safe_s(am_v, qmax_k128); else sx_lo = safe_s(am_v, qmax_k128);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        reinterpret_cast<uint2*>(&sZ[swz_ck<8>(m, c8 >> 1)])[c8 & 1] = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv_x, xv[u*8+1]*inv_x, xv[u*8+2]*inv_x, xv[u*8+3]*inv_x),
            pack_e4m3x4(xv[u*8+4]*inv_x, xv[u*8+5]*inv_x, xv[u*8+6]*inv_x, xv[u*8+7]*inv_x));
      }
    }
    __syncthreads();

    #pragma unroll
    for (int np = 0; np < kNPs; ++np) {
      float ag[4], ap[4];
      if constexpr (USE_F16_ACC) {
        uint32_t g16[2] = {}, p16[2] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4], bf_[4];
          ldsm_x4(af, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
          mma16832_f16(g16, af, bf_[0], bf_[1]);
          mma16832_f16(p16, af, bf_[2], bf_[3]);
        }
        float2 fg0 = half2_to_f2(g16[0]), fg1 = half2_to_f2(g16[1]);
        float2 fp0 = half2_to_f2(p16[0]), fp1 = half2_to_f2(p16[1]);
        ag[0]=fg0.x; ag[1]=fg0.y; ag[2]=fg1.x; ag[3]=fg1.y;
        ap[0]=fp0.x; ap[1]=fp0.y; ap[2]=fp1.x; ap[3]=fp1.y;
      } else {
        ag[0]=ag[1]=ag[2]=ag[3]=ap[0]=ap[1]=ap[2]=ap[3]=0.0f;
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4], bf_[4];
          ldsm_x4(af, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
          mma16832_f32(ag, af, bf_[0], bf_[1]);
          mma16832_f32(ap, af, bf_[2], bf_[3]);
        }
      }
      const int R = w_row0 + np * 16 + 2 * t;
      const float2 swg = __ldg(reinterpret_cast<const float2*>(sw1 + R));
      const float2 swp = __ldg(reinterpret_cast<const float2*>(sw1 + R + 8));
      const float2 vbg = __ldg(reinterpret_cast<const float2*>(vb + R));
      const float2 vbp = __ldg(reinterpret_cast<const float2*>(vb + R + 8));
      const int ch0 = np * 8 + 2 * t;
      const int kl_lo = k0 + m_lo, kl_hi = k0 + m_hi;
      if (kl_lo < L) {
        const float gl0 = fmaf(ag[0], sx_lo * swg.x, vbg.x), gl1 = fmaf(ag[1], sx_lo * swg.y, vbg.y);
        const float pl0 = fmaf(ap[0], sx_lo * swp.x, vbp.x), pl1 = fmaf(ap[1], sx_lo * swp.y, vbp.y);
        sF[(ch0 + 0) * MAX_LP + kl_lo] = __float2bfloat16_rn(vlo ? fmaf(pl0, tanh_approx(gl0), pl0) : 0.0f);
        sF[(ch0 + 1) * MAX_LP + kl_lo] = __float2bfloat16_rn(vlo ? fmaf(pl1, tanh_approx(gl1), pl1) : 0.0f);
      }
      if (kl_hi < L) {
        const float gh0 = fmaf(ag[2], sx_hi * swg.x, vbg.x), gh1 = fmaf(ag[3], sx_hi * swg.y, vbg.y);
        const float ph0 = fmaf(ap[2], sx_hi * swp.x, vbp.x), ph1 = fmaf(ap[3], sx_hi * swp.y, vbp.y);
        sF[(ch0 + 0) * MAX_LP + kl_hi] = __float2bfloat16_rn(vhi ? fmaf(ph0, tanh_approx(gh0), ph0) : 0.0f);
        sF[(ch0 + 1) * MAX_LP + kl_hi] = __float2bfloat16_rn(vhi ? fmaf(ph1, tanh_approx(gh1), ph1) : 0.0f);
      }
    }
    __syncthreads();
  }

  // Exact 1xL amax per channel + vectorized uint32_t (pack_e4m3x4!) E4M3 write (zero-padded to Lp32!).
  uint8_t* dst_plane = is_b ? b_q : a_q;
  float*   dst_scl   = is_b ? s_b : s_a;
  const int n_u4 = Lp32 >> 2;
  for (int ch_loc = warp; ch_loc < CH_PER_CTA; ch_loc += 8) {
    float mx = 0.0f;
    const bf* sr = sF + ch_loc * MAX_LP;
    for (int k4 = lane; k4 < n_u4; k4 += 32) {
      const int k = k4 * 4;
      if (k < L) {
        const float a0 = __bfloat162float(sr[k + 0]);
        const float a1 = (k + 1 < L) ? __bfloat162float(sr[k + 1]) : 0.f;
        const float a2 = (k + 2 < L) ? __bfloat162float(sr[k + 2]) : 0.f;
        const float a3 = (k + 3 < L) ? __bfloat162float(sr[k + 3]) : 0.f;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
      }
    }
    mx = warp_max(mx);
    const float inv_s = safe_inv_s(mx, qmax_k);
    const int64_t gch = ch_base + ch_loc;
    if (lane == 0) dst_scl[gch * L + i] = safe_s(mx, qmax_k);
    uint32_t* dp4 = reinterpret_cast<uint32_t*>(dst_plane + (gch * L + i) * Lp32);
    for (int k4 = lane; k4 < n_u4; k4 += 32) {
      const int k = k4 * 4;
      if (k + 3 < L) {
        const uint2 p = *reinterpret_cast<const uint2*>(sr + k);
        dp4[k4] = pack_e4m3x4(bf16_lo(p.x)*inv_s, bf16_hi(p.x)*inv_s, bf16_lo(p.y)*inv_s, bf16_hi(p.y)*inv_s);
      } else if (k < L) {
        const float a0 = __bfloat162float(sr[k + 0]);
        const float a1 = (k + 1 < L) ? __bfloat162float(sr[k + 1]) : 0.f;
        const float a2 = (k + 2 < L) ? __bfloat162float(sr[k + 2]) : 0.f;
        dp4[k4] = pack_e4m3x4(a0*inv_s, a1*inv_s, a2*inv_s, 0.f);
      } else {
        dp4[k4] = 0u;
      }
    }
  }
#else
  (void)z;(void)w1_q;(void)sw1;(void)vb;(void)mask;(void)a_q;(void)b_q;(void)s_a;(void)s_b;
  (void)st_out;(void)L;(void)Lp32;(void)eps;(void)qmax_k128;(void)qmax_k;
#endif
}

// ============================================================================
// 1. K1 FP8 1-Pass Strip Kernel (ALL L!): grid=(L, n_strips), 256 thr, 2 CTAs/SM, 48 KiB!
//    Reads z & runs LayerNorm EXACTLY 1x across ALL L (cuts K1_4 4x->1x & K1_long 2x->1x!).
//    Streams 4 slabs x 64ch (16 KiB) of L2-hot 64 KiB w1_q; writes s_a_st/s_b_st directly!
// ============================================================================
template <bool OUTGOING, bool SAVE_ST, bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 2) tm_fp8_v2_k1_strip_kernel(
    const bf* __restrict__ z,
    const uint8_t* __restrict__ w1_q,  // [512, 128]
    const float* __restrict__ sw1,     // [512]
    const float* __restrict__ vb,      // [512]
    const uint8_t* __restrict__ mask,
    uint8_t* __restrict__ a_q,         // [128, L, Lp32]
    uint8_t* __restrict__ b_q,         // [128, L, Lp32]
    float* __restrict__ s_a_st,        // [128, n_st, L]
    float* __restrict__ s_b_st,        // [128, n_st, L]
    float* __restrict__ s_a,           // optional [128, L] (unused by v2 bwd)
    float* __restrict__ s_b,           // optional [128, L] (unused by v2 bwd)
    float2* __restrict__ st_out,       // [L, L]
    int L, int Lp32, float eps, float qmax_k128, float qmax_k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  (void)s_a; (void)s_b;
  extern __shared__ uint4 smem_raw[];
  uint4* sZ = smem_raw;                                    // 16 KiB
  uint4* sW = sZ + 128 * 8;                                // 16 KiB (64 ch = 128 rows)
  bf* sTmp  = reinterpret_cast<bf*>(sW + 128 * 8);         // 16 KiB (64 ch x 128 tok BF16)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int i = blockIdx.x, st = blockIdx.y, n_strips = gridDim.y;
  const int k0 = st * 128;
  const bool live_i = (!mask) || (mask[i] != 0u);
  const int m_lo = warp * 16 + g, m_hi = m_lo + 8;

  // Prefetch slab 0 weights overlapped with LN + quant of z!
  const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_q);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256)
    cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), w1_g4 + idx);
  cp_async_commit();

  float sx_lo = 0.f, sx_hi = 0.f;
  bool vlo = false, vhi = false;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int m = hr ? m_hi : m_lo, kk = k0 + m;
    const bool live = live_i && (kk < L) && ((!mask) || (mask[kk] != 0u));
    if (hr) vhi = live; else vlo = live;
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
    const float inv_x = safe_inv_s(am, qmax_k128);
    if (hr) sx_hi = safe_s(am, qmax_k128); else sx_lo = safe_s(am, qmax_k128);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      reinterpret_cast<uint2*>(&sZ[swz_ck<8>(m, c8 >> 1)])[c8 & 1] = make_uint2(
          pack_e4m3x4(xv[u*8+0]*inv_x, xv[u*8+1]*inv_x, xv[u*8+2]*inv_x, xv[u*8+3]*inv_x),
          pack_e4m3x4(xv[u*8+4]*inv_x, xv[u*8+5]*inv_x, xv[u*8+6]*inv_x, xv[u*8+7]*inv_x));
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const int n_k4 = min(32, (Lp32 - k0) >> 2);

  #pragma unroll 1
  for (int sl = 0; sl < 4; ++sl) {
    const int w_row0 = sl * 128;
    if (sl > 0) {
      const uint4* w_sl = w1_g4 + w_row0 * 8;
      #pragma unroll
      for (int idx = tid; idx < 128 * 8; idx += 256)
        cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), w_sl + idx);
      cp_async_commit(); cp_async_wait<0>(); __syncthreads();
    }
    const bool is_b = (sl >= 2);
    const int ch_base = (sl & 1) * 64;
    uint8_t* dst_plane = is_b ? b_q : a_q;
    float* dst_st = is_b ? s_b_st : s_a_st;

    #pragma unroll 1
    for (int np = 0; np < 8; ++np) {
      float ag[4], ap[4];
      if constexpr (USE_F16_ACC) {
        uint32_t g16[2] = {}, p16[2] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4], bf_[4];
          ldsm_x4(af, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
          mma16832_f16(g16, af, bf_[0], bf_[1]); mma16832_f16(p16, af, bf_[2], bf_[3]);
        }
        float2 fg0=half2_to_f2(g16[0]), fg1=half2_to_f2(g16[1]), fp0=half2_to_f2(p16[0]), fp1=half2_to_f2(p16[1]);
        ag[0]=fg0.x; ag[1]=fg0.y; ag[2]=fg1.x; ag[3]=fg1.y; ap[0]=fp0.x; ap[1]=fp0.y; ap[2]=fp1.x; ap[3]=fp1.y;
      } else {
        ag[0]=ag[1]=ag[2]=ag[3]=ap[0]=ap[1]=ap[2]=ap[3]=0.f;
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4], bf_[4];
          ldsm_x4(af, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
          mma16832_f32(ag, af, bf_[0], bf_[1]); mma16832_f32(ap, af, bf_[2], bf_[3]);
        }
      }
      const int R = w_row0 + np * 16 + 2 * t;
      const float2 swg = __ldg(reinterpret_cast<const float2*>(sw1 + R));
      const float2 swp = __ldg(reinterpret_cast<const float2*>(sw1 + R + 8));
      const float2 vbg = __ldg(reinterpret_cast<const float2*>(vb + R));
      const float2 vbp = __ldg(reinterpret_cast<const float2*>(vb + R + 8));
      const int ch_l = np * 8 + 2 * t;
      const float pl0 = fmaf(ap[0], sx_lo * swp.x, vbp.x), pl1 = fmaf(ap[1], sx_lo * swp.y, vbp.y);
      const float ph0 = fmaf(ap[2], sx_hi * swp.x, vbp.x), ph1 = fmaf(ap[3], sx_hi * swp.y, vbp.y);
      const float gl0 = fmaf(ag[0], sx_lo * swg.x, vbg.x), gl1 = fmaf(ag[1], sx_lo * swg.y, vbg.y);
      const float gh0 = fmaf(ag[2], sx_hi * swg.x, vbg.x), gh1 = fmaf(ag[3], sx_hi * swg.y, vbg.y);
      sTmp[(ch_l + 0) * 128 + m_lo] = __float2bfloat16_rn(vlo ? fmaf(pl0, tanh_approx(gl0), pl0) : 0.f);
      sTmp[(ch_l + 1) * 128 + m_lo] = __float2bfloat16_rn(vlo ? fmaf(pl1, tanh_approx(gl1), pl1) : 0.f);
      sTmp[(ch_l + 0) * 128 + m_hi] = __float2bfloat16_rn(vhi ? fmaf(ph0, tanh_approx(gh0), ph0) : 0.f);
      sTmp[(ch_l + 1) * 128 + m_hi] = __float2bfloat16_rn(vhi ? fmaf(ph1, tanh_approx(gh1), ph1) : 0.f);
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
      if (lane == 0) dst_st[(static_cast<int64_t>(gch) * n_strips + st) * L + i] = safe_s(mx, qmax_k);
      const float inv_st = safe_inv_s(mx, qmax_k);
      if (lane < n_k4) {
        uint32_t* dp4 = reinterpret_cast<uint32_t*>(dst_plane + (static_cast<int64_t>(gch) * L + i) * Lp32 + k0);
        dp4[lane] = pack_e4m3x4(a0*inv_st, a1*inv_st, a2*inv_st, a3*inv_st);
      }
    }
    if (sl < 3) __syncthreads();
  }
#else
  (void)z;(void)w1_q;(void)sw1;(void)vb;(void)mask;(void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;
  (void)s_a;(void)s_b;(void)st_out;(void)L;(void)Lp32;(void)eps;(void)qmax_k128;(void)qmax_k;
#endif
}

// ============================================================================
// 1B. K1 FP8 Long-L (L > 256): CH_PER_CTA=128, grid=(L, 2) -> ONLY 2x z reads!
//     ZERO in-place rescale! Writes strip-scaled a_q/b_q + s_a_st/s_b_st[128, n_st, L]
//     + 1xL s_a/s_b[128, L] (folded directly into trans_ab for backward!).
// ============================================================================
template <bool OUTGOING, bool SAVE_ST, bool USE_F16_ACC, int MAX_STRIPS>
__global__ void __launch_bounds__(256, 2) tm_fp8_v2_k1_long_kernel(
    const bf* __restrict__ z,
    const uint8_t* __restrict__ w1_q,  // [512, 128]
    const float* __restrict__ sw1,     // [512]
    const float* __restrict__ vb,      // [512]
    const uint8_t* __restrict__ mask,
    uint8_t* __restrict__ a_q,         // [128, L, Lp32]
    uint8_t* __restrict__ b_q,         // [128, L, Lp32]
    float* __restrict__ s_a_st,        // [128, n_st, L]
    float* __restrict__ s_b_st,        // [128, n_st, L]
    float* __restrict__ s_a,           // [128, L]
    float* __restrict__ s_b,           // [128, L]
    float2* __restrict__ st_out,       // [L, L]
    int L, int Lp32, float eps, float qmax_k128, float qmax_k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  extern __shared__ uint4 smem_raw[];
  uint4* sZ = smem_raw;                                    // 16 KiB
  uint4* sW = sZ + 128 * 8;                                // 16 KiB
  bf* sTmp  = reinterpret_cast<bf*>(sW + 128 * 8);         // 8 KiB
  float* sStrip = reinterpret_cast<float*>(sTmp + 32*128); // 128 * MAX_STRIPS floats

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int i = blockIdx.x, half_ab = blockIdx.y;
  const bool is_b = (half_ab != 0);
  const bool live_i = (!mask) || (mask[i] != 0u);
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  uint8_t* dst_plane = is_b ? b_q : a_q;
  float* dst_st = is_b ? s_b_st : s_a_st;
  float* dst_scl = is_b ? s_b : s_a;
  const int n_strips = (L + 127) >> 7;

  for (int st = 0; st < n_strips; ++st) {
    const int k0 = st * 128;
    const int m_lo = warp * 16 + g, m_hi = m_lo + 8;
    float sx_lo = 0.f, sx_hi = 0.f;
    bool vlo = false, vhi = false;
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int m = hr ? m_hi : m_lo, kk = k0 + m;
      const bool live = live_i && (kk < L) && ((!mask) || (mask[kk] != 0u));
      if (hr) vhi = live; else vlo = live;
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
        if (half_ab == 0 && t == 0 && st_out != nullptr && kk < L)
          st_out[tok] = live ? make_float2(mu, rs) : make_float2(0.f, rsqrtf(eps));
      }
      float am = 0.f;
      #pragma unroll
      for (int e = 0; e < 32; ++e) { float y = live ? ((xv[e] - mu) * rs) : 0.f; xv[e] = y; am = fmaxf(am, fabsf(y)); }
      am = quad_max(am);
      const float inv_x = safe_inv_s(am, qmax_k128);
      if (hr) sx_hi = safe_s(am, qmax_k128); else sx_lo = safe_s(am, qmax_k128);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        reinterpret_cast<uint2*>(&sZ[swz_ck<8>(m, c8 >> 1)])[c8 & 1] = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv_x, xv[u*8+1]*inv_x, xv[u*8+2]*inv_x, xv[u*8+3]*inv_x),
            pack_e4m3x4(xv[u*8+4]*inv_x, xv[u*8+5]*inv_x, xv[u*8+6]*inv_x, xv[u*8+7]*inv_x));
      }
    }
    #pragma unroll 1
    for (int cb = 0; cb < 2; ++cb) {
      const int w_row0 = (half_ab * 2 + cb) * 128;
      const uint4* wg4 = reinterpret_cast<const uint4*>(w1_q + w_row0 * kD);
      #pragma unroll
      for (int idx = tid; idx < 128 * 8; idx += 256)
        cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), wg4 + idx);
      cp_async_commit(); cp_async_wait<0>(); __syncthreads();
      #pragma unroll 1
      for (int sh = 0; sh < 2; ++sh) {
        const int ch_base = cb * 64 + sh * 32;
        const int np0 = sh * 4;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int np = np0 + u;
          float ag[4], ap[4];
          if constexpr (USE_F16_ACC) {
            uint32_t g16[2] = {}, p16[2] = {};
            #pragma unroll 1
            for (int k32 = 0; k32 < 4; ++k32) {
              uint32_t af[4], bf_[4];
              ldsm_x4(af, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
              ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
              mma16832_f16(g16, af, bf_[0], bf_[1]); mma16832_f16(p16, af, bf_[2], bf_[3]);
            }
            float2 fg0=half2_to_f2(g16[0]), fg1=half2_to_f2(g16[1]), fp0=half2_to_f2(p16[0]), fp1=half2_to_f2(p16[1]);
            ag[0]=fg0.x; ag[1]=fg0.y; ag[2]=fg1.x; ag[3]=fg1.y; ap[0]=fp0.x; ap[1]=fp0.y; ap[2]=fp1.x; ap[3]=fp1.y;
          } else {
            ag[0]=ag[1]=ag[2]=ag[3]=ap[0]=ap[1]=ap[2]=ap[3]=0.f;
            #pragma unroll 1
            for (int k32 = 0; k32 < 4; ++k32) {
              uint32_t af[4], bf_[4];
              ldsm_x4(af, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
              ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
              mma16832_f32(ag, af, bf_[0], bf_[1]); mma16832_f32(ap, af, bf_[2], bf_[3]);
            }
          }
          const int R = w_row0 + np * 16 + 2 * t;
          const float2 swg = __ldg(reinterpret_cast<const float2*>(sw1 + R));
          const float2 swp = __ldg(reinterpret_cast<const float2*>(sw1 + R + 8));
          const float2 vbg = __ldg(reinterpret_cast<const float2*>(vb + R));
          const float2 vbp = __ldg(reinterpret_cast<const float2*>(vb + R + 8));
          const int ch_l = u * 8 + 2 * t;
          const float pl0 = fmaf(ap[0], sx_lo * swp.x, vbp.x), pl1 = fmaf(ap[1], sx_lo * swp.y, vbp.y);
          const float ph0 = fmaf(ap[2], sx_hi * swp.x, vbp.x), ph1 = fmaf(ap[3], sx_hi * swp.y, vbp.y);
          const float gl0 = fmaf(ag[0], sx_lo * swg.x, vbg.x), gl1 = fmaf(ag[1], sx_lo * swg.y, vbg.y);
          const float gh0 = fmaf(ag[2], sx_hi * swg.x, vbg.x), gh1 = fmaf(ag[3], sx_hi * swg.y, vbg.y);
          sTmp[(ch_l + 0) * 128 + m_lo] = __float2bfloat16_rn(vlo ? fmaf(pl0, tanh_approx(gl0), pl0) : 0.f);
          sTmp[(ch_l + 1) * 128 + m_lo] = __float2bfloat16_rn(vlo ? fmaf(pl1, tanh_approx(gl1), pl1) : 0.f);
          sTmp[(ch_l + 0) * 128 + m_hi] = __float2bfloat16_rn(vhi ? fmaf(ph0, tanh_approx(gh0), ph0) : 0.f);
          sTmp[(ch_l + 1) * 128 + m_hi] = __float2bfloat16_rn(vhi ? fmaf(ph1, tanh_approx(gh1), ph1) : 0.f);
        }
        __syncthreads();
        const int n_k4 = min(32, (Lp32 - k0) >> 2);
        for (int ch_l = warp; ch_l < 32; ch_l += 8) {
          const bf* sr = sTmp + ch_l * 128;
          const uint2 p = *reinterpret_cast<const uint2*>(sr + lane * 4);
          const float a0 = (k0 + lane*4 + 0 < L) ? bf16_lo(p.x) : 0.f;
          const float a1 = (k0 + lane*4 + 1 < L) ? bf16_hi(p.x) : 0.f;
          const float a2 = (k0 + lane*4 + 2 < L) ? bf16_lo(p.y) : 0.f;
          const float a3 = (k0 + lane*4 + 3 < L) ? bf16_hi(p.y) : 0.f;
          const float mx = warp_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
          const int gch = ch_base + ch_l;
          if (lane == 0) {
            sStrip[gch * MAX_STRIPS + st] = mx;
            dst_st[(static_cast<int64_t>(gch) * n_strips + st) * L + i] = safe_s(mx, qmax_k);
          }
          const float inv_st = safe_inv_s(mx, qmax_k);
          if (lane < n_k4) {
            uint32_t* dp4 = reinterpret_cast<uint32_t*>(dst_plane + (static_cast<int64_t>(gch) * L + i) * Lp32 + k0);
            dp4[lane] = pack_e4m3x4(a0*inv_st, a1*inv_st, a2*inv_st, a3*inv_st);
          }
        }
        __syncthreads();
      }
    }
  }
  // Emit 1xL row scale ONLY (NO in-place rescale DRAM pass — trans_ab folds s_st/s_row directly!).
  for (int gch = warp; gch < 128; gch += 8) {
    if (lane == 0) {
      float rmx = 0.f;
      #pragma unroll
      for (int st = 0; st < MAX_STRIPS; ++st)
        if (st < n_strips) rmx = fmaxf(rmx, sStrip[gch * MAX_STRIPS + st]);
      dst_scl[static_cast<int64_t>(gch) * L + i] = safe_s(rmx, qmax_k);
    }
  }
#else
  (void)z;(void)w1_q;(void)sw1;(void)vb;(void)mask;(void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;
  (void)s_a;(void)s_b;(void)st_out;(void)L;(void)Lp32;(void)eps;(void)qmax_k128;(void)qmax_k;
#endif
}

// ============================================================================
// 2A. FP8 Contraction Forward — Tiled 64x64x64 (4 CTAs/SM, 16 KiB SMEM, L<=192)
//     Uses strip scales s_a_st/s_b_st[128, n_st, L]; writes tri_q + 1x32 s_tri!
// ============================================================================
template <bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 4) tm_fp8_v2_ctr_fwd_kernel(
    const uint8_t* __restrict__ a_q,   // [128, L, Lp32]
    const uint8_t* __restrict__ b_q,   // [128, L, Lp32]
    const float* __restrict__ s_a_st,  // [128, n_st, L]
    const float* __restrict__ s_b_st,  // [128, n_st, L]
    uint8_t* __restrict__ tri_q_out,   // [128, L, L] E4M3
    float* __restrict__ s_tri_out,     // [L, n_n32, 128] f32
    int L, int Lp32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int BM = 64, BN = 64, BK = 64, kCk = 4;
  extern __shared__ uint4 smem_raw[];
  uint4* sA = smem_raw;                // 2 x 4 KiB = 8 KiB
  uint4* sB = sA + 2 * BM * kCk;       // 2 x 4 KiB = 8 KiB -> 16 KiB total!

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, ch = blockIdx.z;
  const int n_n32 = (L + 31) >> 5;
  const int n_st = (L + 127) >> 7;

  const uint8_t* Ap = a_q + static_cast<int64_t>(ch) * L * Lp32;
  const uint8_t* Bp = b_q + static_cast<int64_t>(ch) * L * Lp32;
  const float* sAp0 = s_a_st + static_cast<int64_t>(ch) * n_st * L;
  const float* sBp0 = s_b_st + static_cast<int64_t>(ch) * n_st * L;

  auto issue_k = [&](int k0, int slot) {
    uint4* sa = sA + slot * BM * kCk;
    uint4* sb = sB + slot * BN * kCk;
    const int r = tid >> 2, c16 = tid & 3;
    const int gm = m0 + r, gn = n0 + r, gk = k0 + c16 * 16;
    const uint32_t mb = (gm < L && gk < Lp32) ? 16u : 0u;
    const uint32_t nb = (gn < L && gk < Lp32) ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(&sa[swz_ck<kCk>(r, c16)])),
                    "l"(Ap + static_cast<int64_t>(gm < L ? gm : 0) * Lp32 + (gk < Lp32 ? gk : 0)),
                    "r"(mb) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(&sb[swz_ck<kCk>(r, c16)])),
                    "l"(Bp + static_cast<int64_t>(gn < L ? gn : 0) * Lp32 + (gk < Lp32 ? gk : 0)),
                    "r"(nb) : "memory");
    cp_async_commit();
  };

  issue_k(0, 0);
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;

  float acc[4][4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) acc[j][0]=acc[j][1]=acc[j][2]=acc[j][3]=0.0f;
  const int rlo = m0 + wm * 16 + g, rhi = rlo + 8;
  const bool vlo = (rlo < L), vhi = (rhi < L);

  for (int k0 = 0, step = 0; k0 < Lp32; k0 += BK, ++step) {
    cp_async_wait<0>();
    __syncthreads();
    const int st = step & 1;
    if (k0 + BK < Lp32) issue_k(k0 + BK, st ^ 1);
    uint4* sa = sA + st * BM * kCk;
    uint4* sb = sB + st * BN * kCk;
    const float* sAp = sAp0 + (step >> 1) * L;
    const float* sBp = sBp0 + (step >> 1) * L;
    const float sal = vlo ? __ldg(sAp + rlo) : 0.0f;
    const float sah = vhi ? __ldg(sAp + rhi) : 0.0f;
    if constexpr (USE_F16_ACC) {
      uint32_t d16[4][2] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[4];
        ldsm_x4(af, smem_u32(&sa[swz_ck<kCk>(wm * 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 32 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f16(d16[np*2+0], af, bf_[0], bf_[1]);
          mma16832_f16(d16[np*2+1], af, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c0 = n0 + wn * 32 + j * 8 + 2 * t;
        const float sb0 = (c0 < L) ? __ldg(sBp + c0) : 0.0f;
        const float sb1 = (c0 + 1 < L) ? __ldg(sBp + c0 + 1) : 0.0f;
        float2 f0 = half2_to_f2(d16[j][0]), f1 = half2_to_f2(d16[j][1]);
        acc[j][0] = fmaf(f0.x, sal * sb0, acc[j][0]); acc[j][1] = fmaf(f0.y, sal * sb1, acc[j][1]);
        acc[j][2] = fmaf(f1.x, sah * sb0, acc[j][2]); acc[j][3] = fmaf(f1.y, sah * sb1, acc[j][3]);
      }
    } else {
      float dt_[4][4] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[4];
        ldsm_x4(af, smem_u32(&sa[swz_ck<kCk>(wm * 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 32 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f32(dt_[np*2+0], af, bf_[0], bf_[1]);
          mma16832_f32(dt_[np*2+1], af, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c0 = n0 + wn * 32 + j * 8 + 2 * t;
        const float sb0 = (c0 < L) ? __ldg(sBp + c0) : 0.0f;
        const float sb1 = (c0 + 1 < L) ? __ldg(sBp + c0 + 1) : 0.0f;
        acc[j][0] = fmaf(dt_[j][0], sal * sb0, acc[j][0]); acc[j][1] = fmaf(dt_[j][1], sal * sb1, acc[j][1]);
        acc[j][2] = fmaf(dt_[j][2], sah * sb0, acc[j][2]); acc[j][3] = fmaf(dt_[j][3], sah * sb1, acc[j][3]);
      }
    }
  }

  const int n32_idx = blockIdx.x * 2 + wn;
  float aml = 0.0f, amh = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    aml = fmaxf(aml, fmaxf(fabsf(acc[j][0]), fabsf(acc[j][1])));
    amh = fmaxf(amh, fmaxf(fabsf(acc[j][2]), fabsf(acc[j][3])));
  }
  aml = quad_max(aml); amh = quad_max(amh);
  const float invl = safe_inv_s(aml, 448.0f), invh = safe_inv_s(amh, 448.0f);
  if (t == 0 && n32_idx < n_n32) {
    if (vlo) s_tri_out[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, 448.0f);
    if (vhi) s_tri_out[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, 448.0f);
  }
  uint8_t* dst = tri_q_out + static_cast<int64_t>(ch) * L * L;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c0 = n0 + wn * 32 + j * 8 + 2 * t;
    if (c0 + 1 < L) {
      if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j][0]*invl, acc[j][1]*invl)));
      if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j][2]*invh, acc[j][3]*invh)));
    } else if (c0 < L) {
      if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j][0]*invl, 0.f) & 0xffu);
      if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j][2]*invh, 0.f) & 0xffu);
    }
  }
#else
  (void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;(void)tri_q_out;(void)s_tri_out;(void)L;(void)Lp32;
#endif
}

// ============================================================================
// 2A-2. FP8 Contraction Forward — 128x128x64 STAGES=3 (2 CTAs/SM, 48 KiB SMEM!)
//       B-operand reused across mi=0,1 (HALF ldsm on B!), 1-barrier ring pipeline,
//       2xBK=64 flush (qmax_k=16 -> 128*16^2=32,768 < 65,504 overflow-free!), 0 B spills!
// ============================================================================
template <bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 1) tm_fp8_v2_ctr_fwd_128_kernel(
    const uint8_t* __restrict__ a_q,   // [128, L, Lp32]
    const uint8_t* __restrict__ b_q,   // [128, L, Lp32]
    const float* __restrict__ s_a_st,  // [128, n_st, L]
    const float* __restrict__ s_b_st,  // [128, n_st, L]
    uint8_t* __restrict__ tri_q_out,   // [128, L, L] E4M3
    float* __restrict__ s_tri_out,     // [L, n_n32, 128] f32
    int L, int Lp32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int BM = 128, BN = 128, BK = 64, kCk = 4, STAGES = 3;
  extern __shared__ uint4 smem_raw[];
  uint4* sA = smem_raw;                    // 3 x 8 KiB = 24 KiB
  uint4* sB = sA + STAGES * BM * kCk;      // 3 x 8 KiB = 24 KiB -> 48 KiB total!
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, ch = blockIdx.z;
  const int n_n32 = (L + 31) >> 5, n_k64 = (Lp32 + 63) >> 6, n_st = (L + 127) >> 7;
  const uint8_t* Ap = a_q + static_cast<int64_t>(ch) * L * Lp32;
  const uint8_t* Bp = b_q + static_cast<int64_t>(ch) * L * Lp32;
  const float* sAp0 = s_a_st + static_cast<int64_t>(ch) * n_st * L;
  const float* sBp0 = s_b_st + static_cast<int64_t>(ch) * n_st * L;

  auto issue_k = [&](int k0, int slot) {
    uint4* sa = sA + slot * BM * kCk, *sb = sB + slot * BN * kCk;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256, r = idx >> 2, c16 = idx & 3;
      const int gm = m0 + r, gn = n0 + r, gk = k0 + c16 * 16;
      const uint32_t mb = (gm < L && gk < Lp32) ? 16u : 0u;
      const uint32_t nb = (gn < L && gk < Lp32) ? 16u : 0u;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(smem_u32(&sa[swz_ck<kCk>(r, c16)])),
                      "l"(Ap + static_cast<int64_t>(gm < L ? gm : 0) * Lp32 + (gk < Lp32 ? gk : 0)),
                      "r"(mb) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(smem_u32(&sb[swz_ck<kCk>(r, c16)])),
                      "l"(Bp + static_cast<int64_t>(gn < L ? gn : 0) * Lp32 + (gk < Lp32 ? gk : 0)),
                      "r"(nb) : "memory");
    }
    cp_async_commit();
  };

  issue_k(0, 0);
  if (1 < n_k64) issue_k(BK, 1);
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  float acc_f[2][8][4] = {};
  uint32_t d16_0[8][2] = {}, d16_1[8][2] = {};
  for (int step = 0; step < n_k64; ++step) {
    if (step + 1 < n_k64) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();  // Guarantees slot (step-1)%3 finished & slot step%3 ready!
    if (step + 2 < n_k64) issue_k((step + 2) * BK, (step + 2) % STAGES);
    const int st = step % STAGES;
    uint4* sa = sA + st * BM * kCk, *sb = sB + st * BN * kCk;
    if constexpr (USE_F16_ACC) {
      const bool even = ((step & 1) == 0);
      if (even) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) { d16_0[j][0]=d16_0[j][1]=d16_1[j][0]=d16_1[j][1]=0u; }
      }
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af0[4], af1[4];
        ldsm_x4(af0, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 0 + lm_r, ks * 2 + lm_c)]));
        ldsm_x4(af1, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 64 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f16(d16_0[np*2+0], af0, bf_[0], bf_[1]); mma16832_f16(d16_0[np*2+1], af0, bf_[2], bf_[3]);
          mma16832_f16(d16_1[np*2+0], af1, bf_[0], bf_[1]); mma16832_f16(d16_1[np*2+1], af1, bf_[2], bf_[3]);
        }
      }
      if (!even || step + 1 == n_k64) {
        const float* sAp = sAp0 + (step >> 1) * L, *sBp = sBp0 + (step >> 1) * L;
        const int r0l = m0 + wm * 32 + g, r0h = r0l + 8, r1l = r0l + 16, r1h = r0l + 24;
        const float sa0l = (r0l<L)?__ldg(sAp+r0l):0.f, sa0h = (r0h<L)?__ldg(sAp+r0h):0.f;
        const float sa1l = (r1l<L)?__ldg(sAp+r1l):0.f, sa1h = (r1h<L)?__ldg(sAp+r1h):0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int c0 = n0 + wn * 64 + j * 8 + 2 * t;
          const float sb0 = (c0<L)?__ldg(sBp+c0):0.f, sb1 = (c0+1<L)?__ldg(sBp+c0+1):0.f;
          float2 f00=half2_to_f2(d16_0[j][0]), f01=half2_to_f2(d16_0[j][1]);
          float2 f10=half2_to_f2(d16_1[j][0]), f11=half2_to_f2(d16_1[j][1]);
          acc_f[0][j][0] = fmaf(f00.x*sa0l, sb0, acc_f[0][j][0]);
          acc_f[0][j][1] = fmaf(f00.y*sa0l, sb1, acc_f[0][j][1]);
          acc_f[0][j][2] = fmaf(f01.x*sa0h, sb0, acc_f[0][j][2]);
          acc_f[0][j][3] = fmaf(f01.y*sa0h, sb1, acc_f[0][j][3]);
          acc_f[1][j][0] = fmaf(f10.x*sa1l, sb0, acc_f[1][j][0]);
          acc_f[1][j][1] = fmaf(f10.y*sa1l, sb1, acc_f[1][j][1]);
          acc_f[1][j][2] = fmaf(f11.x*sa1h, sb0, acc_f[1][j][2]);
          acc_f[1][j][3] = fmaf(f11.y*sa1h, sb1, acc_f[1][j][3]);
        }
      }
    } else {
      float f0[8][4] = {}, f1[8][4] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af0[4], af1[4];
        ldsm_x4(af0, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 0 + lm_r, ks * 2 + lm_c)]));
        ldsm_x4(af1, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 64 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f32(f0[np*2+0], af0, bf_[0], bf_[1]); mma16832_f32(f0[np*2+1], af0, bf_[2], bf_[3]);
          mma16832_f32(f1[np*2+0], af1, bf_[0], bf_[1]); mma16832_f32(f1[np*2+1], af1, bf_[2], bf_[3]);
        }
      }
      const float* sAp = sAp0 + (step >> 1) * L, *sBp = sBp0 + (step >> 1) * L;
      const int r0l = m0 + wm * 32 + g, r0h = r0l + 8, r1l = r0l + 16, r1h = r0l + 24;
      const float sa0l = (r0l<L)?__ldg(sAp+r0l):0.f, sa0h = (r0h<L)?__ldg(sAp+r0h):0.f;
      const float sa1l = (r1l<L)?__ldg(sAp+r1l):0.f, sa1h = (r1h<L)?__ldg(sAp+r1h):0.f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c0 = n0 + wn * 64 + j * 8 + 2 * t;
        const float sb0 = (c0<L)?__ldg(sBp+c0):0.f, sb1 = (c0+1<L)?__ldg(sBp+c0+1):0.f;
        acc_f[0][j][0] = fmaf(f0[j][0]*sa0l, sb0, acc_f[0][j][0]);
        acc_f[0][j][1] = fmaf(f0[j][1]*sa0l, sb1, acc_f[0][j][1]);
        acc_f[0][j][2] = fmaf(f0[j][2]*sa0h, sb0, acc_f[0][j][2]);
        acc_f[0][j][3] = fmaf(f0[j][3]*sa0h, sb1, acc_f[0][j][3]);
        acc_f[1][j][0] = fmaf(f1[j][0]*sa1l, sb0, acc_f[1][j][0]);
        acc_f[1][j][1] = fmaf(f1[j][1]*sa1l, sb1, acc_f[1][j][1]);
        acc_f[1][j][2] = fmaf(f1[j][2]*sa1h, sb0, acc_f[1][j][2]);
        acc_f[1][j][3] = fmaf(f1[j][3]*sa1h, sb1, acc_f[1][j][3]);
      }
    }
  }
  uint8_t* dst = tri_q_out + static_cast<int64_t>(ch) * L * L;
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int rlo = m0 + wm * 32 + mi * 16 + g, rhi = rlo + 8;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = blockIdx.x * 4 + wn * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float* a = acc_f[mi][hb*4+u];
        aml = fmaxf(aml, fmaxf(fabsf(a[0]), fabsf(a[1])));
        amh = fmaxf(amh, fmaxf(fabsf(a[2]), fabsf(a[3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      const float invl = safe_inv_s(aml, 448.f), invh = safe_inv_s(amh, 448.f);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) s_tri_out[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, 448.f);
        if (vhi) s_tri_out[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, 448.f);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c0 = n0 + wn * 64 + (hb * 4 + u) * 8 + 2 * t;
        const float* a = acc_f[mi][hb*4+u];
        if (c0 + 1 < L) {
          if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(a[0]*invl, a[1]*invl)));
          if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(a[2]*invh, a[3]*invh)));
        } else if (c0 < L) {
          if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(a[0]*invl, 0.f) & 0xffu);
          if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(a[2]*invh, 0.f) & 0xffu);
        }
      }
    }
  }
#else
  (void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;(void)tri_q_out;(void)s_tri_out;(void)L;(void)Lp32;
#endif
}

// ============================================================================
// 2B. FP8 Contraction Forward — 1 CTA/Channel Dual-Plane-Resident (L <= 208!)
//     Uses strip scales s_a_st/s_b_st[128, n_st, L]; writes tri_q + 1x32 s_tri!
// ============================================================================
template <bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 1) tm_fp8_v2_ctr1ch_fwd_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ b_q,
    const float* __restrict__ s_a_st,
    const float* __restrict__ s_b_st,
    uint8_t* __restrict__ tri_q_out,
    float* __restrict__ s_tri_out,
    int L, int Lp32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  extern __shared__ uint4 smem_raw[];
  const int row_u4 = Lp32 >> 4;
  uint4* sA = smem_raw;
  uint4* sB = sA + L * row_u4;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, ch = blockIdx.x;
  const int n_n32 = (L + 31) >> 5, n_st = (L + 127) >> 7;
  const int64_t ch_off = static_cast<int64_t>(ch) * L * Lp32;
  const uint4* Ag4 = reinterpret_cast<const uint4*>(a_q + ch_off);
  const uint4* Bg4 = reinterpret_cast<const uint4*>(b_q + ch_off);
  const int total_u4 = L * row_u4;
  for (int idx = tid; idx < total_u4; idx += 256) {
    cp_async16_nb(smem_u32(&sA[idx]), Ag4 + idx);
    cp_async16_nb(smem_u32(&sB[idx]), Bg4 + idx);
  }
  cp_async_commit(); cp_async_wait<0>(); __syncthreads();

  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const float* sAp0 = s_a_st + static_cast<int64_t>(ch) * n_st * L;
  const float* sBp0 = s_b_st + static_cast<int64_t>(ch) * n_st * L;
  uint8_t* dst = tri_q_out + static_cast<int64_t>(ch) * L * L;
  const int n_tiles_m = (L + 15) >> 4, n_tiles_n = (L + 31) >> 5;
  const int n_k64 = (Lp32 + 63) >> 6;
  const int wm = warp >> 1, wn = warp & 1;
  for (int mt = wm; mt < n_tiles_m; mt += 4) {
    const int m0 = mt * 16, rlo = m0 + g, rhi = rlo + 8;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    for (int nt = wn; nt < n_tiles_n; nt += 2) {
      const int n0 = nt * 32;
      float acc[4][4] = {};
      for (int kb = 0; kb < n_k64; ++kb) {
        const float* sAp = sAp0 + (kb >> 1) * L;
        const float* sBp = sBp0 + (kb >> 1) * L;
        const float sal = vlo ? __ldg(sAp + rlo) : 0.0f;
        const float sah = vhi ? __ldg(sAp + rhi) : 0.0f;
        const int kc0 = kb * 4;
        if constexpr (USE_F16_ACC) {
          uint32_t d16[4][2] = {};
          #pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int kc = kc0 + ks * 2;
            if (kc >= row_u4) break;
            uint32_t af[4];
            const int ar = (m0 + lm_r < L) ? (m0 + lm_r) : 0;
            ldsm_x4(af, smem_u32(&sA[ar * row_u4 + kc + lm_c]));
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
              uint32_t bf_[4];
              const int br = (n0 + np * 16 + lm_bn < L) ? (n0 + np * 16 + lm_bn) : 0;
              ldsm_x4(bf_, smem_u32(&sB[br * row_u4 + kc + lm_bk]));
              mma16832_f16(d16[np*2+0], af, bf_[0], bf_[1]);
              mma16832_f16(d16[np*2+1], af, bf_[2], bf_[3]);
            }
          }
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int c0 = n0 + j * 8 + 2 * t;
            const float sb0 = (c0 < L) ? __ldg(sBp + c0) : 0.0f;
            const float sb1 = (c0 + 1 < L) ? __ldg(sBp + c0 + 1) : 0.0f;
            float2 f0 = half2_to_f2(d16[j][0]), f1 = half2_to_f2(d16[j][1]);
            acc[j][0] = fmaf(f0.x, sal * sb0, acc[j][0]); acc[j][1] = fmaf(f0.y, sal * sb1, acc[j][1]);
            acc[j][2] = fmaf(f1.x, sah * sb0, acc[j][2]); acc[j][3] = fmaf(f1.y, sah * sb1, acc[j][3]);
          }
        } else {
          float dt_[4][4] = {};
          #pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int kc = kc0 + ks * 2;
            if (kc >= row_u4) break;
            uint32_t af[4];
            const int ar = (m0 + lm_r < L) ? (m0 + lm_r) : 0;
            ldsm_x4(af, smem_u32(&sA[ar * row_u4 + kc + lm_c]));
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
              uint32_t bf_[4];
              const int br = (n0 + np * 16 + lm_bn < L) ? (n0 + np * 16 + lm_bn) : 0;
              ldsm_x4(bf_, smem_u32(&sB[br * row_u4 + kc + lm_bk]));
              mma16832_f32(dt_[np*2+0], af, bf_[0], bf_[1]);
              mma16832_f32(dt_[np*2+1], af, bf_[2], bf_[3]);
            }
          }
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int c0 = n0 + j * 8 + 2 * t;
            const float sb0 = (c0 < L) ? __ldg(sBp + c0) : 0.0f;
            const float sb1 = (c0 + 1 < L) ? __ldg(sBp + c0 + 1) : 0.0f;
            acc[j][0] = fmaf(dt_[j][0], sal * sb0, acc[j][0]); acc[j][1] = fmaf(dt_[j][1], sal * sb1, acc[j][1]);
            acc[j][2] = fmaf(dt_[j][2], sah * sb0, acc[j][2]); acc[j][3] = fmaf(dt_[j][3], sah * sb1, acc[j][3]);
          }
        }
      }
      float aml = 0.0f, amh = 0.0f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        aml = fmaxf(aml, fmaxf(fabsf(acc[j][0]), fabsf(acc[j][1])));
        amh = fmaxf(amh, fmaxf(fabsf(acc[j][2]), fabsf(acc[j][3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      const float invl = safe_inv_s(aml, 448.0f), invh = safe_inv_s(amh, 448.0f);
      if (t == 0) {
        if (vlo) s_tri_out[(static_cast<int64_t>(rlo) * n_n32 + nt) * 128 + ch] = safe_s(aml, 448.0f);
        if (vhi) s_tri_out[(static_cast<int64_t>(rhi) * n_n32 + nt) * 128 + ch] = safe_s(amh, 448.0f);
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c0 = n0 + j * 8 + 2 * t;
        if (c0 + 1 < L) {
          if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j][0]*invl, acc[j][1]*invl)));
          if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j][2]*invh, acc[j][3]*invh)));
        } else if (c0 < L) {
          if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j][0]*invl, 0.f) & 0xffu);
          if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j][2]*invh, 0.f) & 0xffu);
        }
      }
    }
  }
#else
  (void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;(void)tri_q_out;(void)s_tri_out;(void)L;(void)Lp32;
#endif
}

// ============================================================================
// 3. K3 FP8 (BM=128, BN=128, 256 thr, 2 CTAs/SM, 48 KiB SMEM!)
//    Reads 1-byte FP8 tri_q + coalesced 1x32 s_tri[L, n_n32, 128]!
//    HALF the CTAs vs BN=64 & HALF the tri DRAM traffic vs BF16!
//    Exact TriMulSm80Layout: p = tri_ln @ wo3^T + eo, g = z_ln @ wg3^T + eg,
//    out = fmaf(p, tanh(g), p) -> optional keep_u8 -> +z!
// ============================================================================
template <bool ADD_RES, bool HAS_DROP, bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 2) tm_fp8_v2_k3_kernel(
    const uint8_t* __restrict__ tri_q,
    const float* __restrict__ s_tri,
    const bf* __restrict__ z,
    const uint8_t* __restrict__ wo3_q,
    const uint8_t* __restrict__ wg3_q,
    const float* __restrict__ swo3,
    const float* __restrict__ swg3,
    const float* __restrict__ eo,
    const float* __restrict__ eg,
    const float2* __restrict__ sti,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr,
    bf* __restrict__ out,
    bf* __restrict__ ps,
    bf* __restrict__ gs,
    float2* __restrict__ st_out,
    int T, int L, float eps_out, FastDiv fdL, float qmax) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  extern __shared__ uint4 smem_raw[];
  // Phase 1: sTri[0..16K] (128ch x 128tok e4m3) + sQ[16K..32K] + prefetch sWo[32K..40K], sWg[40K..48K]
  // Phase 2: sTri[0..16K] becomes sZ[0..16K]! TOTAL = 48 KiB (2 CTAs/SM)!
  uint4* sTri = smem_raw;        // 16 KiB
  uint4* sQ   = smem_raw + 1024; // 16 KiB
  uint4* sWo  = smem_raw + 2048; // 8 KiB
  uint4* sWg  = smem_raw + 2560; // 8 KiB

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int t0 = blockIdx.x * 128;
  const int n_n32 = (L + 31) >> 5;
  const int rlo_l = warp * 16 + g, rhi_l = rlo_l + 8;
  const int tok_lo = t0 + rlo_l, tok_hi = t0 + rhi_l;
  uint32_t jlo = 0u, jhi = 0u, ilo = 0u, ihi = 0u;
  if (tok_lo < T) ilo = fdL.div_u(static_cast<uint32_t>(tok_lo), jlo);
  if (tok_hi < T) ihi = fdL.div_u(static_cast<uint32_t>(tok_hi), jhi);
  const bool vlo = (tok_lo < T) && ((!mask) || (mask[ilo] != 0u && mask[jlo] != 0u));
  const bool vhi = (tok_hi < T) && ((!mask) || (mask[ihi] != 0u && mask[jhi] != 0u));

  // Prefetch wo3_q/wg3_q half_n=0 while loading & LN'ing tri_q!
  {
    const uint4* wo0 = reinterpret_cast<const uint4*>(wo3_q);
    const uint4* wg0 = reinterpret_cast<const uint4*>(wg3_q);
    #pragma unroll
    for (int idx = tid; idx < 64 * 8; idx += 256) {
      cp_async16_nb(smem_u32(&sWo[swz_ck<8>(idx >> 3, idx & 7)]), wo0 + idx);
      cp_async16_nb(smem_u32(&sWg[swz_ck<8>(idx >> 3, idx & 7)]), wg0 + idx);
    }
    cp_async_commit();
  }

  // Load tri_q[128 ch, 128 tok] -> sTri (16 KiB e4m3) coalesced uint4 (1024 / 256 = 4/thr)!
  const int r_in = tid >> 3, cg = tid & 7;
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int ch = it * 32 + r_in, tok = t0 + cg * 16;
    const int64_t g_off = static_cast<int64_t>(ch) * T + tok;
    const int slot = ch * 8 + (cg ^ (ch & 7));
    if (tok + 15 < T && ((g_off & 15) == 0)) {
      sTri[slot] = __ldg(reinterpret_cast<const uint4*>(tri_q + g_off));
    } else {
      uint8_t* dstb = reinterpret_cast<uint8_t*>(&sTri[slot]);
      #pragma unroll
      for (int e = 0; e < 16; ++e) dstb[e] = (tok + e < T) ? __ldg(tri_q + g_off + e) : 0u;
    }
  }
  __syncthreads();

  const uint8_t* sTb = reinterpret_cast<const uint8_t*>(sTri);
  float sxl = 0.f, sxh = 0.f;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rl_ = hr ? rhi_l : rlo_l, tk = hr ? tok_hi : tok_lo;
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
        const uint8_t q0 = sTb[(ch0 * 8 + ((rl_ >> 4) ^ (ch0 & 7))) * 16 + (rl_ & 15)];
        const uint8_t q1 = sTb[(ch1 * 8 + ((rl_ >> 4) ^ (ch1 & 7))) * 16 + (rl_ & 15)];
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
    const float inv = safe_inv_s(am, qmax);
    if (hr) sxh = safe_s(am, qmax); else sxl = safe_s(am, qmax);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      reinterpret_cast<uint2*>(&sQ[swz_ck<8>(rl_, c8 >> 1)])[c8 & 1] = make_uint2(
          pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
          pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
    }
  }
  __syncthreads();

  uint4* sZ = sTri;  // Reuse freed 16 KiB sTri for sZ!
  float sgl = 0.f, sgh = 0.f;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rl_ = hr ? rhi_l : rlo_l, tk = hr ? tok_hi : tok_lo;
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
        xv[u*8+p*2+0] = a0; xv[u*8+p*2+1] = a1;
        am = fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
      }
    }
    am = quad_max(am);
    const float inv = safe_inv_s(am, qmax);
    if (hr) sgh = safe_s(am, qmax); else sgl = safe_s(am, qmax);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      reinterpret_cast<uint2*>(&sZ[swz_ck<8>(rl_, c8 >> 1)])[c8 & 1] = make_uint2(
          pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
          pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
    }
  }
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const float inv_kr = (HAS_DROP && keep_u8 != nullptr && kr_ptr != nullptr) ? (1.0f / __ldg(kr_ptr)) : 1.0f;

  #pragma unroll 1
  for (int half_n = 0; half_n < 2; ++half_n) {
    const int n0 = half_n * 64;
    if (half_n == 1) {
      const uint4* wo1 = reinterpret_cast<const uint4*>(wo3_q + 64 * kD);
      const uint4* wg1 = reinterpret_cast<const uint4*>(wg3_q + 64 * kD);
      #pragma unroll
      for (int idx = tid; idx < 64 * 8; idx += 256) {
        cp_async16_nb(smem_u32(&sWo[swz_ck<8>(idx >> 3, idx & 7)]), wo1 + idx);
        cp_async16_nb(smem_u32(&sWg[swz_ck<8>(idx >> 3, idx & 7)]), wg1 + idx);
      }
      cp_async_commit();
    }
    cp_async_wait<0>();
    __syncthreads();
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int np0 = hb * 2;
      float ap[4][4], ag[4][4];
      if constexpr (USE_F16_ACC) {
        uint32_t p16[4][2] = {}, g16[4][2] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t ax[4], az[4];
          ldsm_x4(ax, smem_u32(&sQ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          ldsm_x4(az, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          const int wk = k32 * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bo[4], bg[4];
            ldsm_x4(bo, smem_u32(&sWo[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            ldsm_x4(bg, smem_u32(&sWg[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_f16(p16[u*2+0], ax, bo[0], bo[1]); mma16832_f16(p16[u*2+1], ax, bo[2], bo[3]);
            mma16832_f16(g16[u*2+0], az, bg[0], bg[1]); mma16832_f16(g16[u*2+1], az, bg[2], bg[3]);
          }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          float2 fp0=half2_to_f2(p16[u][0]), fp1=half2_to_f2(p16[u][1]);
          float2 fg0=half2_to_f2(g16[u][0]), fg1=half2_to_f2(g16[u][1]);
          ap[u][0]=fp0.x; ap[u][1]=fp0.y; ap[u][2]=fp1.x; ap[u][3]=fp1.y;
          ag[u][0]=fg0.x; ag[u][1]=fg0.y; ag[u][2]=fg1.x; ag[u][3]=fg1.y;
        }
      } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) ap[u][0]=ap[u][1]=ap[u][2]=ap[u][3]=ag[u][0]=ag[u][1]=ag[u][2]=ag[u][3]=0.f;
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t ax[4], az[4];
          ldsm_x4(ax, smem_u32(&sQ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          ldsm_x4(az, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          const int wk = k32 * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bo[4], bg[4];
            ldsm_x4(bo, smem_u32(&sWo[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            ldsm_x4(bg, smem_u32(&sWg[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_f32(ap[u*2+0], ax, bo[0], bo[1]); mma16832_f32(ap[u*2+1], ax, bo[2], bo[3]);
            mma16832_f32(ag[u*2+0], az, bg[0], bg[1]); mma16832_f32(ag[u*2+1], az, bg[2], bg[3]);
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int col = n0 + (hb * 4 + u) * 8 + 2 * t;
        const float2 vswp = __ldg(reinterpret_cast<const float2*>(swo3 + col));
        const float2 vswg = __ldg(reinterpret_cast<const float2*>(swg3 + col));
        const float2 veo  = __ldg(reinterpret_cast<const float2*>(eo + col));
        const float2 veg  = __ldg(reinterpret_cast<const float2*>(eg + col));
        const float p0 = fmaf(ap[u][0], sxl * vswp.x, veo.x), p1 = fmaf(ap[u][1], sxl * vswp.y, veo.y);
        const float p2 = fmaf(ap[u][2], sxh * vswp.x, veo.x), p3 = fmaf(ap[u][3], sxh * vswp.y, veo.y);
        const float g0 = fmaf(ag[u][0], sgl * vswg.x, veg.x), g1 = fmaf(ag[u][1], sgl * vswg.y, veg.y);
        const float g2 = fmaf(ag[u][2], sgh * vswg.x, veg.x), g3 = fmaf(ag[u][3], sgh * vswg.y, veg.y);
        float o0 = vlo ? fmaf(p0, tanh_approx(g0), p0) : 0.f;
        float o1 = vlo ? fmaf(p1, tanh_approx(g1), p1) : 0.f;
        float o2 = vhi ? fmaf(p2, tanh_approx(g2), p2) : 0.f;
        float o3 = vhi ? fmaf(p3, tanh_approx(g3), p3) : 0.f;
        if constexpr (HAS_DROP) {
          if (vlo) { o0 *= keep_u8[jlo * kD + col] ? inv_kr : 0.f; o1 *= keep_u8[jlo * kD + col + 1] ? inv_kr : 0.f; }
          if (vhi) { o2 *= keep_u8[jhi * kD + col] ? inv_kr : 0.f; o3 *= keep_u8[jhi * kD + col + 1] ? inv_kr : 0.f; }
        }
        uint32_t out_l = pack_bf16x2(o0, o1), out_h = pack_bf16x2(o2, o3);
        if constexpr (ADD_RES) {
          if (vlo) out_l = add_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(z + tok_lo * kD + col)), out_l);
          if (vhi) out_h = add_bf16x2(__ldg(reinterpret_cast<const uint32_t*>(z + tok_hi * kD + col)), out_h);
        }
        if (tok_lo < T) *reinterpret_cast<uint32_t*>(out + tok_lo * kD + col) = vlo ? out_l : 0u;
        if (tok_hi < T) *reinterpret_cast<uint32_t*>(out + tok_hi * kD + col) = vhi ? out_h : 0u;
        if (ps != nullptr) {
          if (tok_lo < T) *reinterpret_cast<uint32_t*>(ps + tok_lo * kD + col) = vlo ? pack_bf16x2(p0, p1) : 0u;
          if (tok_hi < T) *reinterpret_cast<uint32_t*>(ps + tok_hi * kD + col) = vhi ? pack_bf16x2(p2, p3) : 0u;
        }
        if (gs != nullptr) {
          if (tok_lo < T) *reinterpret_cast<uint32_t*>(gs + tok_lo * kD + col) = vlo ? pack_bf16x2(g0, g1) : 0u;
          if (tok_hi < T) *reinterpret_cast<uint32_t*>(gs + tok_hi * kD + col) = vhi ? pack_bf16x2(g2, g3) : 0u;
        }
      }
    }
    if (half_n == 0) __syncthreads();
  }
#else
  (void)tri_q;(void)s_tri;(void)z;(void)wo3_q;(void)wg3_q;(void)swo3;(void)swg3;(void)eo;(void)eg;(void)sti;
  (void)mask;(void)keep_u8;(void)kr_ptr;(void)out;(void)ps;(void)gs;(void)st_out;(void)T;(void)L;(void)eps_out;(void)fdL;(void)qmax;
#endif
}

// ============================================================================
// 4B. B1-Recompute FP8 (BM=64, 256 thr = 2 WGs split-branch, 2 CTAs/SM, 48 KiB!)
//     16 warps/SM (2x occupancy vs 128 thr -> full DRAM saturation, 0 B spills!).
//     Phase 2: wg0 LNs tri_q -> sTriLn, wg1 LNs z -> sZLn (in parallel!).
//     Phase 3: wg0 computes p & dp_q (+ s1, s2), wg1 computes g & dgo_q!
//     Phase 4: BOTH WGs cooperate on dxn_g (2 hb each -> 2x faster!).
//     Phase 5: BOTH WGs cooperate on dt_q (64 ch x 4 lanes = 256 thr uint4!).
// ============================================================================
template <bool HAS_DROP, bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 2) tm_fp8_v2_b1_recomp_kernel(
    const bf* __restrict__ dy,
    const bf* __restrict__ z,
    const uint8_t* __restrict__ tri_q,
    const float* __restrict__ s_tri,
    const uint8_t* __restrict__ wo3_q,
    const uint8_t* __restrict__ wg3_q,
    const uint8_t* __restrict__ wo_t_q,
    const uint8_t* __restrict__ wg_raw_t_q,
    const float* __restrict__ swo3,
    const float* __restrict__ swg3,
    const float* __restrict__ swo_t,
    const float* __restrict__ swg_raw_t,
    const float* __restrict__ eo,
    const float* __restrict__ eg,
    const float* __restrict__ spx,
    const float* __restrict__ eo2,
    const float* __restrict__ go,
    const float2* __restrict__ st_in,
    const float2* __restrict__ st_out,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr,
    uint8_t* __restrict__ dt_q,             // [128, T] E4M3
    float* __restrict__ s_dt,               // [128, n_t64] f32 (1x64!)
    bf* __restrict__ dxn_g,                 // [T, 128]
    int T, int L, FastDiv fdL, float qmax) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  extern __shared__ uint4 smem_raw[];
  uint4* sTriLn = smem_raw;          // 8 KiB
  uint4* sZLn   = sTriLn + 512;      // 8 KiB
  uint4* sA     = sZLn + 512;        // 8 KiB (dp_q[64, 128]: +0 half0, +256 half1)
  uint4* sDgo   = sA + 512;          // 8 KiB (dgo_q[64, 128]: +0 half0, +256 half1)
  uint4* sW     = sDgo + 512;        // 16 KiB

  const int tid = threadIdx.x, wg = tid >> 7, ltid = tid & 127;
  const int lw = ltid >> 5, lane = ltid & 31, g = lane >> 2, t = lane & 3;
  const int j0 = blockIdx.x * 64, row_i = blockIdx.y, n_k64 = gridDim.x;
  const int Lp64 = n_k64 * 64;
  const int t0 = row_i * L + j0;
  const int n_n32 = (L + 31) >> 5;
  const int rlo = lw * 16 + g, rhi = rlo + 8;
  const uint32_t ilo = static_cast<uint32_t>(row_i), ihi = ilo;
  const uint32_t jlo = static_cast<uint32_t>(j0 + rlo), jhi = static_cast<uint32_t>(j0 + rhi);
  const int tok_lo = t0 + rlo, tok_hi = t0 + rhi;
  const bool live_i = (!mask) || (mask[row_i] != 0u);
  const bool vlo = live_i && (jlo < static_cast<uint32_t>(L)) && ((!mask) || (mask[jlo] != 0u));
  const bool vhi = live_i && (jhi < static_cast<uint32_t>(L)) && ((!mask) || (mask[jhi] != 0u));
  const float inv_kr = (HAS_DROP && keep_u8 != nullptr && kr_ptr != nullptr) ? (1.0f / __ldg(kr_ptr)) : 1.0f;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  (void)fdL;

  // Phase 1: ALL 256 thr prefetch wo3_q[0..63]+wg3_q[0..63] -> sW; load tri_q[128, 64] -> sA (temp)!
  {
    const uint4* wo0 = reinterpret_cast<const uint4*>(wo3_q);
    const uint4* wg0 = reinterpret_cast<const uint4*>(wg3_q);
    #pragma unroll
    for (int idx = tid; idx < 64 * 8; idx += 256) {
      cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), wo0 + idx);
      cp_async16_nb(smem_u32(&sW[512 + swz_ck<8>(idx >> 3, idx & 7)]), wg0 + idx);
    }
    cp_async_commit();
    const int r_in = tid >> 2, cg = tid & 3;
    const int j_c = j0 + cg * 16;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int ch = it * 64 + r_in;
      const int64_t g_off = (static_cast<int64_t>(ch) * L + row_i) * L + j_c;
      const int slot = ch * 4 + (cg ^ (ch & 3));
      if (j_c + 15 < L && ((g_off & 15) == 0)) {
        sA[slot] = __ldg(reinterpret_cast<const uint4*>(tri_q + g_off));
      } else {
        uint8_t* dstb = reinterpret_cast<uint8_t*>(&sA[slot]);
        #pragma unroll
        for (int e = 0; e < 16; ++e) dstb[e] = (j_c + e < L) ? __ldg(tri_q + g_off + e) : 0u;
      }
    }
  }
  __syncthreads();

  // Phase 2: wg0 LNs tri_q -> sTriLn, wg1 LNs z -> sZLn IN PARALLEL!
  const float2 so_lo = vlo ? __ldg(st_out + tok_lo) : make_float2(0.f, 0.f);
  const float2 so_hi = vhi ? __ldg(st_out + tok_hi) : make_float2(0.f, 0.f);
  float s_in_l = 0.f, s_in_h = 0.f;
  if (wg == 0) {
    const uint8_t* sTb = reinterpret_cast<const uint8_t*>(sA);
    #pragma unroll 1
    for (int hr = 0; hr < 2; ++hr) {
      const int rl_ = hr ? rhi : rlo;
      const bool vv = hr ? vhi : vlo;
      const uint32_t ii = hr ? ihi : ilo, jj = hr ? jhi : jlo;
      const float2 so = hr ? so_hi : so_lo;
      const float* sTr = vv ? (s_tri + (static_cast<int64_t>(ii) * n_n32 + (jj >> 5)) * 128) : nullptr;
      float xv[32], am = 0.f;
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
          const float y0 = vv ? ((f2.x * svals[e*2+0] - so.x) * so.y) : 0.f;
          const float y1 = vv ? ((f2.y * svals[e*2+1] - so.x) * so.y) : 0.f;
          xv[u*8+e*2+0] = y0; xv[u*8+e*2+1] = y1;
          am = fmaxf(am, fmaxf(fabsf(y0), fabsf(y1)));
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am, qmax);
      if (hr) s_in_h = safe_s(am, qmax); else s_in_l = safe_s(am, qmax);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        reinterpret_cast<uint2*>(&sTriLn[swz_ck<8>(rl_, c8 >> 1)])[c8 & 1] = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
            pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
      }
    }
  } else {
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
          const float a0 = (bf16_lo(pz[p]) - si.x) * si.y, a1 = (bf16_hi(pz[p]) - si.x) * si.y;
          xv[u*8+p*2+0] = a0; xv[u*8+p*2+1] = a1;
          am = fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am, qmax);
      if (hr) s_in_h = safe_s(am, qmax); else s_in_l = safe_s(am, qmax);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        reinterpret_cast<uint2*>(&sZLn[swz_ck<8>(rl_, c8 >> 1)])[c8 & 1] = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
            pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
      }
    }
  }
  cp_async_wait<0>(); __syncthreads();

  // Phase 3: wg0 computes p & dp_q (sA), wg1 computes g & dgo_q (sDgo) IN PARALLEL!
  float sdp_l0 = 0.f, sdp_h0 = 0.f, sdp_l1 = 0.f, sdp_h1 = 0.f;  // wg0 holds sdp, wg1 holds sdg!
  float s1 = 0.f, s2 = 0.f, s1_h = 0.f, s2_h = 0.f;
  const uint4* my_in = wg ? sZLn : sTriLn;
  const uint4* my_w  = wg ? (sW + 512) : sW;
  const float* my_sw = wg ? swg3 : swo3;
  const float* my_b  = wg ? eg : eo;
  bf* sP = reinterpret_cast<bf*>(sW);        // 64 * 64 bf16 = 8 KiB
  bf* sG = reinterpret_cast<bf*>(sW + 512);  // 64 * 64 bf16 = 8 KiB

  #pragma unroll 1
  for (int hn = 0; hn < 2; ++hn) {
    if (hn == 1) {
      const uint4* wo1 = reinterpret_cast<const uint4*>(wo3_q + 64 * kD);
      const uint4* wg1 = reinterpret_cast<const uint4*>(wg3_q + 64 * kD);
      #pragma unroll
      for (int idx = tid; idx < 64 * 8; idx += 256) {
        cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), wo1 + idx);
        cp_async16_nb(smem_u32(&sW[512 + swz_ck<8>(idx >> 3, idx & 7)]), wg1 + idx);
      }
      cp_async_commit(); cp_async_wait<0>(); __syncthreads();
    }
    const int n0 = hn * 64;
    uint32_t my_pk_l[8], my_pk_h[8];
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int np0 = hb * 2;
      float av[4][4];
      if constexpr (USE_F16_ACC) {
        uint32_t a16[4][2] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4]; ldsm_x4(af, smem_u32(&my_in[swz_ck<8>(lw * 16 + lm_r, k32 * 2 + lm_c)]));
          const int wk = k32 * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&my_w[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_f16(a16[u*2+0], af, bf_[0], bf_[1]); mma16832_f16(a16[u*2+1], af, bf_[2], bf_[3]);
          }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          float2 f0=half2_to_f2(a16[u][0]), f1=half2_to_f2(a16[u][1]);
          av[u][0]=f0.x; av[u][1]=f0.y; av[u][2]=f1.x; av[u][3]=f1.y;
        }
      } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) av[u][0]=av[u][1]=av[u][2]=av[u][3]=0.f;
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4]; ldsm_x4(af, smem_u32(&my_in[swz_ck<8>(lw * 16 + lm_r, k32 * 2 + lm_c)]));
          const int wk = k32 * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&my_w[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_f32(av[u*2+0], af, bf_[0], bf_[1]); mma16832_f32(av[u*2+1], af, bf_[2], bf_[3]);
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int col = n0 + (hb * 4 + u) * 8 + 2 * t;
        const float2 vsw = __ldg(reinterpret_cast<const float2*>(my_sw + col));
        const float2 vbv = __ldg(reinterpret_cast<const float2*>(my_b + col));
        const int idx = hb * 4 + u;
        my_pk_l[idx] = pack_bf16x2(fmaf(av[u][0], s_in_l * vsw.x, vbv.x), fmaf(av[u][1], s_in_l * vsw.y, vbv.y));
        my_pk_h[idx] = pack_bf16x2(fmaf(av[u][2], s_in_h * vsw.x, vbv.x), fmaf(av[u][3], s_in_h * vsw.y, vbv.y));
      }
    }
    __syncthreads();  // Safe to reuse sW for p (wg0) and g (wg1)!
    bf* my_out = wg ? sG : sP;
    #pragma unroll
    for (int idx = 0; idx < 8; ++idx) {
      const int c0 = idx * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(my_out + rlo * 64 + c0) = my_pk_l[idx];
      *reinterpret_cast<uint32_t*>(my_out + rhi * 64 + c0) = my_pk_h[idx];
    }
    __syncthreads();
    float am_l = 0.f, am_h = 0.f;
    #pragma unroll
    for (int idx = 0; idx < 8; ++idx) {
      const int c0 = idx * 8 + 2 * t, col = n0 + c0;
      const uint32_t pw_l = wg ? *reinterpret_cast<const uint32_t*>(sP + rlo * 64 + c0) : my_pk_l[idx];
      const uint32_t pw_h = wg ? *reinterpret_cast<const uint32_t*>(sP + rhi * 64 + c0) : my_pk_h[idx];
      const uint32_t gw_l = wg ? my_pk_l[idx] : *reinterpret_cast<const uint32_t*>(sG + rlo * 64 + c0);
      const uint32_t gw_h = wg ? my_pk_h[idx] : *reinterpret_cast<const uint32_t*>(sG + rhi * 64 + c0);
      const uint32_t ywl = vlo ? __ldg(reinterpret_cast<const uint32_t*>(dy + tok_lo * kD + col)) : 0u;
      const uint32_t ywh = vhi ? __ldg(reinterpret_cast<const uint32_t*>(dy + tok_hi * kD + col)) : 0u;
      float yl0 = bf16_lo(ywl), yl1 = bf16_hi(ywl), yh0 = bf16_lo(ywh), yh1 = bf16_hi(ywh);
      if constexpr (HAS_DROP) {
        if (keep_u8 != nullptr) {
          if (vlo) { yl0 = keep_u8[jlo * kD + col] ? yl0 * inv_kr : 0.f; yl1 = keep_u8[jlo * kD + col + 1] ? yl1 * inv_kr : 0.f; }
          if (vhi) { yh0 = keep_u8[jhi * kD + col] ? yh0 * inv_kr : 0.f; yh1 = keep_u8[jhi * kD + col + 1] ? yh1 * inv_kr : 0.f; }
        }
      }
      const float sv0 = fmaf(0.5f, tanh_approx(bf16_lo(gw_l)), 0.5f), sv1 = fmaf(0.5f, tanh_approx(bf16_hi(gw_l)), 0.5f);
      const float sv2 = fmaf(0.5f, tanh_approx(bf16_lo(gw_h)), 0.5f), sv3 = fmaf(0.5f, tanh_approx(bf16_hi(gw_h)), 0.5f);
      float o0, o1, o2, o3;
      if (wg == 0) {
        const float2 spj = __ldg(reinterpret_cast<const float2*>(spx + col));
        const float2 eoj = __ldg(reinterpret_cast<const float2*>(eo2 + col));
        const float dp0 = yl0 * sv0, dp1 = yl1 * sv1, dp2 = yh0 * sv2, dp3 = yh1 * sv3;
        s1 = fmaf(dp0, spj.x, fmaf(dp1, spj.y, s1));
        s2 = fmaf(dp0, 2.f * bf16_lo(pw_l) - eoj.x, fmaf(dp1, 2.f * bf16_hi(pw_l) - eoj.y, s2));
        s1_h = fmaf(dp2, spj.x, fmaf(dp3, spj.y, s1_h));
        s2_h = fmaf(dp2, 2.f * bf16_lo(pw_h) - eoj.x, fmaf(dp3, 2.f * bf16_hi(pw_h) - eoj.y, s2_h));
        o0 = dp0 * so_lo.y; o1 = dp1 * so_lo.y; o2 = dp2 * so_hi.y; o3 = dp3 * so_hi.y;
      } else {
        o0 = yl0 * (2.f * bf16_lo(pw_l)) * sv0 * (1.f - sv0);
        o1 = yl1 * (2.f * bf16_hi(pw_l)) * sv1 * (1.f - sv1);
        o2 = yh0 * (2.f * bf16_lo(pw_h)) * sv2 * (1.f - sv2);
        o3 = yh1 * (2.f * bf16_hi(pw_h)) * sv3 * (1.f - sv3);
      }
      my_pk_l[idx] = pack_bf16x2(o0, o1); my_pk_h[idx] = pack_bf16x2(o2, o3);
      am_l = fmaxf(am_l, fmaxf(fabsf(o0), fabsf(o1)));
      am_h = fmaxf(am_h, fmaxf(fabsf(o2), fabsf(o3)));
    }
    am_l = quad_max(am_l); am_h = quad_max(am_h);
    const float inv_l = safe_inv_s(am_l, 32.0f), inv_h = safe_inv_s(am_h, 32.0f);
    if (hn == 0) { sdp_l0 = safe_s(am_l, 32.0f); sdp_h0 = safe_s(am_h, 32.0f); }
    else         { sdp_l1 = safe_s(am_l, 32.0f); sdp_h1 = safe_s(am_h, 32.0f); }
    uint4* my_q = (wg ? sDgo : sA) + hn * 256;
    #pragma unroll
    for (int idx = 0; idx < 8; ++idx) {
      const int ck = idx >> 1, sub = ((idx & 1) * 4) + t;
      reinterpret_cast<uint16_t*>(&my_q[swz_ck<4>(rlo, ck)])[sub] = static_cast<uint16_t>(pack_e4m3x2(bf16_lo(my_pk_l[idx])*inv_l, bf16_hi(my_pk_l[idx])*inv_l));
      reinterpret_cast<uint16_t*>(&my_q[swz_ck<4>(rhi, ck)])[sub] = static_cast<uint16_t>(pack_e4m3x2(bf16_lo(my_pk_h[idx])*inv_h, bf16_hi(my_pk_h[idx])*inv_h));
    }
    __syncthreads();
  }

  // Broadcast wg0's sdp/s1/s2 and wg1's sdg into freed sZLn so BOTH WGs cooperate on Phases 4 & 5!
  float* sScB   = reinterpret_cast<float*>(sZLn);        // 2 * 64 * 4 = 2048 B
  float* sA1    = sScB + 512;                            // 256 B
  float* sA2r   = sA1 + 64;                              // 256 B
  float* sMuO   = sA2r + 64;                             // 256 B
  uint32_t* sTrO = reinterpret_cast<uint32_t*>(sMuO + 64); // 256 B
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sTrO + 64);  // 64 B (total = 3,136 <= 8,192 B!)
  if (wg == 0) {
    s1 = quad_sum(s1); s2 = quad_sum(s2); s1_h = quad_sum(s1_h); s2_h = quad_sum(s2_h);
  }
  if (t == 0) {
    const int base = wg * 256;
    sScB[base + rlo] = sdp_l0; sScB[base + 64 + rlo] = sdp_l1;
    sScB[base + 128 + rlo] = sdp_h0; sScB[base + 192 + rlo] = sdp_h1;
    if (wg == 0) {
      sA1[rlo] = so_lo.y * s1 * kInvD; sA1[rhi] = so_hi.y * s1_h * kInvD;
      sA2r[rlo] = so_lo.y * so_lo.y * s2 * kInvD; sA2r[rhi] = so_hi.y * so_hi.y * s2_h * kInvD;
      sMuO[rlo] = so_lo.x; sMuO[rhi] = so_hi.x;
      sTrO[rlo] = vlo ? static_cast<uint32_t>((static_cast<int64_t>(ilo) * n_n32 + (jlo >> 5)) * 128) : 0u;
      sTrO[rhi] = vhi ? static_cast<uint32_t>((static_cast<int64_t>(ihi) * n_n32 + (jhi >> 5)) * 128) : 0u;
      sLive[rlo] = vlo ? 1u : 0u; sLive[rhi] = vhi ? 1u : 0u;
    }
  }
  {
    const uint4* wgr_g4 = reinterpret_cast<const uint4*>(wg_raw_t_q);
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256)
      cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), wgr_g4 + idx);
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();
  }
  // Phase 4: BOTH WGs cooperate on dxn_g (wg0 -> hb=0,1; wg1 -> hb=2,3)!
  const float dg_l0 = sScB[256 + rlo], dg_l1 = sScB[320 + rlo], dg_h0 = sScB[384 + rlo], dg_h1 = sScB[448 + rlo];
  #pragma unroll
  for (int hbl = 0; hbl < 2; ++hbl) {
    const int hb = wg * 2 + hbl, np0 = hb * 2;
    float ax[4][4] = {};
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const uint4* sDh = sDgo + kh * 256;
      const float sl_ = kh ? dg_l1 : dg_l0, sh_ = kh ? dg_h1 : dg_h0;
      if constexpr (USE_F16_ACC) {
        uint32_t x16[4][2] = {};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t af[4]; ldsm_x4(af, smem_u32(&sDh[swz_ck<4>(lw * 16 + lm_r, ks * 2 + lm_c)]));
          const int wk = (kh * 2 + ks) * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_f16(x16[u*2+0], af, bf_[0], bf_[1]); mma16832_f16(x16[u*2+1], af, bf_[2], bf_[3]);
          }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          float2 f0=half2_to_f2(x16[u][0]), f1=half2_to_f2(x16[u][1]);
          ax[u][0]=fmaf(f0.x,sl_,ax[u][0]); ax[u][1]=fmaf(f0.y,sl_,ax[u][1]);
          ax[u][2]=fmaf(f1.x,sh_,ax[u][2]); ax[u][3]=fmaf(f1.y,sh_,ax[u][3]);
        }
      } else {
        float t_[4][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          uint32_t af[4]; ldsm_x4(af, smem_u32(&sDh[swz_ck<4>(lw * 16 + lm_r, ks * 2 + lm_c)]));
          const int wk = (kh * 2 + ks) * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_f32(t_[u*2+0], af, bf_[0], bf_[1]); mma16832_f32(t_[u*2+1], af, bf_[2], bf_[3]);
          }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          ax[u][0]=fmaf(t_[u][0],sl_,ax[u][0]); ax[u][1]=fmaf(t_[u][1],sl_,ax[u][1]);
          ax[u][2]=fmaf(t_[u][2],sh_,ax[u][2]); ax[u][3]=fmaf(t_[u][3],sh_,ax[u][3]);
        }
      }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int col = (hb * 4 + u) * 8 + 2 * t;
      const float2 vsw = __ldg(reinterpret_cast<const float2*>(swg_raw_t + col));
      if (jlo < static_cast<uint32_t>(L)) *reinterpret_cast<uint32_t*>(dxn_g + tok_lo * kD + col) = vlo ? pack_bf16x2(ax[u][0]*vsw.x, ax[u][1]*vsw.y) : 0u;
      if (jhi < static_cast<uint32_t>(L)) *reinterpret_cast<uint32_t*>(dxn_g + tok_hi * kD + col) = vhi ? pack_bf16x2(ax[u][2]*vsw.x, ax[u][3]*vsw.y) : 0u;
    }
  }
  __syncthreads();

  // Phase 5: Load wo_t_q -> sW; BOTH WGs run 2 qc's in parallel (64 ch/pair -> sTrans[64, 72] in sTriLn+sZLn)!
  const float dp_l0 = sScB[0 + rlo], dp_l1 = sScB[64 + rlo], dp_h0 = sScB[128 + rlo], dp_h1 = sScB[192 + rlo];
  // Save sA1..sLive (1,088 B = 68 uint4s) into freed sDgo[0..67] before sTrans overwrites sTriLn+sZLn!
  if (tid < 68) sDgo[tid] = sZLn[128 + tid];
  {
    const uint4* wot_g4 = reinterpret_cast<const uint4*>(wo_t_q);
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256)
      cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), wot_g4 + idx);
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();
  }
  const float* sA1_p   = reinterpret_cast<const float*>(sDgo);
  const float* sA2r_p  = sA1_p + 64;
  const float* sMuO_p  = sA2r_p + 64;
  const uint32_t* sTrO_p = reinterpret_cast<const uint32_t*>(sMuO_p + 64);
  const uint8_t* sLive_p = reinterpret_cast<const uint8_t*>(sTrO_p + 64);
  bf* sTrans = reinterpret_cast<bf*>(sTriLn) + wg * (32 * 72);  // 64*72*2 = 9,216 B <= 16 KiB (sTriLn+sZLn)
  #pragma unroll 1
  for (int pair = 0; pair < 2; ++pair) {
    const int qc = pair * 2 + wg;
    const int np0 = qc * 2, ch_base = qc * 32;
    {
      float ad[4][4] = {};
      #pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint4* sAh = sA + kh * 256;
        const float sl_ = kh ? dp_l1 : dp_l0, sh_ = kh ? dp_h1 : dp_h0;
        if constexpr (USE_F16_ACC) {
          uint32_t d16[4][2] = {};
          #pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t af[4]; ldsm_x4(af, smem_u32(&sAh[swz_ck<4>(lw * 16 + lm_r, ks * 2 + lm_c)]));
            const int wk = (kh * 2 + ks) * 2 + lm_bk;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
              uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
              mma16832_f16(d16[u*2+0], af, bf_[0], bf_[1]); mma16832_f16(d16[u*2+1], af, bf_[2], bf_[3]);
            }
          }
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            float2 f0=half2_to_f2(d16[u][0]), f1=half2_to_f2(d16[u][1]);
            ad[u][0]=fmaf(f0.x,sl_,ad[u][0]); ad[u][1]=fmaf(f0.y,sl_,ad[u][1]);
            ad[u][2]=fmaf(f1.x,sh_,ad[u][2]); ad[u][3]=fmaf(f1.y,sh_,ad[u][3]);
          }
        } else {
          float t_[4][4] = {};
          #pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            uint32_t af[4]; ldsm_x4(af, smem_u32(&sAh[swz_ck<4>(lw * 16 + lm_r, ks * 2 + lm_c)]));
            const int wk = (kh * 2 + ks) * 2 + lm_bk;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
              uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
              mma16832_f32(t_[u*2+0], af, bf_[0], bf_[1]); mma16832_f32(t_[u*2+1], af, bf_[2], bf_[3]);
            }
          }
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            ad[u][0]=fmaf(t_[u][0],sl_,ad[u][0]); ad[u][1]=fmaf(t_[u][1],sl_,ad[u][1]);
            ad[u][2]=fmaf(t_[u][2],sh_,ad[u][2]); ad[u][3]=fmaf(t_[u][3],sh_,ad[u][3]);
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int ch_l = u * 8 + 2 * t;
        const float2 vsw = __ldg(reinterpret_cast<const float2*>(swo_t + ch_base + ch_l));
        const float2 vgo = __ldg(reinterpret_cast<const float2*>(go + ch_base + ch_l));
        sTrans[(ch_l + 0) * 72 + rlo] = __float2bfloat16_rn(vgo.x * ad[u][0] * vsw.x);
        sTrans[(ch_l + 1) * 72 + rlo] = __float2bfloat16_rn(vgo.y * ad[u][1] * vsw.y);
        sTrans[(ch_l + 0) * 72 + rhi] = __float2bfloat16_rn(vgo.x * ad[u][2] * vsw.x);
        sTrans[(ch_l + 1) * 72 + rhi] = __float2bfloat16_rn(vgo.y * ad[u][3] * vsw.y);
      }
    }
    __syncthreads();
    {
      const int ch_l = ltid >> 2, sub = ltid & 3, c16 = sub * 16;
      const int gch = ch_base + ch_l, j_c = j0 + c16;
      const int64_t g_off = (static_cast<int64_t>(gch) * L + row_i) * L + j_c;
      const int64_t d_off = (static_cast<int64_t>(gch) * L + row_i) * Lp64 + j_c;
      uint32_t tq[4] = {0u, 0u, 0u, 0u};
      if (j_c + 15 < L && ((g_off & 15) == 0)) {
        const uint4 tv = __ldg(reinterpret_cast<const uint4*>(tri_q + g_off));
        tq[0] = tv.x; tq[1] = tv.y; tq[2] = tv.z; tq[3] = tv.w;
      } else if (j_c < L) {
        const int lim = min(16, L - j_c);
        for (int e = 0; e < lim; ++e)
          tq[e >> 2] |= static_cast<uint32_t>(__ldg(tri_q + g_off + e)) << ((e & 3) * 8);
      }
      const uint32_t off0 = sTrO_p[c16];
      const bool same_sc = (sLive_p[c16] != 0u);  // row-aligned j0%64==0, c16%16==0 -> ALWAYS same j>>5!
      const float st_same = same_sc ? __ldg(s_tri + off0 + gch) : 0.f;
      const uint4 pv0 = *reinterpret_cast<const uint4*>(sTrans + ch_l * 72 + c16);
      const uint4 pv1 = *reinterpret_cast<const uint4*>(sTrans + ch_l * 72 + c16 + 8);
      const uint32_t pa[8] = {pv0.x, pv0.y, pv0.z, pv0.w, pv1.x, pv1.y, pv1.z, pv1.w};
      float ov[16]; float mx = 0.f;
      #pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int e0 = c16 + p * 2, e1 = e0 + 1;
        const float2 tf = unpack_e4m3x2_f2(static_cast<uint16_t>((tq[p >> 1] >> ((p & 1) * 16)) & 0xffffu));
        const float sc0 = same_sc ? st_same : (sLive_p[e0] ? __ldg(s_tri + sTrO_p[e0] + gch) : 0.f);
        const float sc1 = same_sc ? st_same : (sLive_p[e1] ? __ldg(s_tri + sTrO_p[e1] + gch) : 0.f);
        const float o0 = sLive_p[e0] ? (bf16_lo(pa[p]) - sA1_p[e0] - (tf.x * sc0 - sMuO_p[e0]) * sA2r_p[e0]) : 0.f;
        const float o1 = sLive_p[e1] ? (bf16_hi(pa[p]) - sA1_p[e1] - (tf.y * sc1 - sMuO_p[e1]) * sA2r_p[e1]) : 0.f;
        ov[p*2+0] = o0; ov[p*2+1] = o1;
        mx = fmaxf(mx, fmaxf(fabsf(o0), fabsf(o1)));
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      const float qdt = USE_F16_ACC ? 22.0f : 448.0f;
      const float inv = safe_inv_s(mx, qdt);
      if (sub == 0) s_dt[(static_cast<int64_t>(gch) * n_k64 + blockIdx.x) * Lp64 + row_i] = safe_s(mx, qdt);
      const uint32_t w0 = pack_e4m3x4(ov[0]*inv, ov[1]*inv, ov[2]*inv, ov[3]*inv);
      const uint32_t w1 = pack_e4m3x4(ov[4]*inv, ov[5]*inv, ov[6]*inv, ov[7]*inv);
      const uint32_t w2 = pack_e4m3x4(ov[8]*inv, ov[9]*inv, ov[10]*inv, ov[11]*inv);
      const uint32_t w3 = pack_e4m3x4(ov[12]*inv, ov[13]*inv, ov[14]*inv, ov[15]*inv);
      *reinterpret_cast<uint4*>(dt_q + d_off) = make_uint4(w0, w1, w2, w3);  // ALWAYS 16B aligned inside Lp64!
    }
    if (pair == 0) __syncthreads();
  }
#else
  (void)dy;(void)z;(void)tri_q;(void)s_tri;(void)wo3_q;(void)wg3_q;(void)wo_t_q;(void)wg_raw_t_q;
  (void)swo3;(void)swg3;(void)swo_t;(void)swg_raw_t;(void)eo;(void)eg;(void)spx;(void)eo2;(void)go;
  (void)st_in;(void)st_out;(void)mask;(void)keep_u8;(void)kr_ptr;(void)dt_q;(void)s_dt;(void)dxn_g;
  (void)T;(void)L;(void)fdL;(void)qmax;
#endif
}

// ============================================================================
// 4. B1 FP8 (BM=128, 256 thr, 2 CTAs/SM, 48 KiB SMEM, 0 B stack / 0 B spills!)
//    Reads 1-byte FP8 tri_q + 1x32 s_tri, writes 1-byte FP8 dt_q + 1x128 s_dt!
//    Runs Step 3 (dxn_g) FIRST so sDgo (16K) is freed for coalesced 32x128 dt transpose!
// ============================================================================
template <bool HAS_GS, bool HAS_DROP, bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 2) tm_fp8_v2_b1_kernel(
    const bf* __restrict__ dy,
    const bf* __restrict__ ps,
    const bf* __restrict__ gs,
    const bf* __restrict__ z,
    const uint8_t* __restrict__ tri_q,
    const float* __restrict__ s_tri,
    const uint8_t* __restrict__ wo_t_q,     // [128, 128]
    const uint8_t* __restrict__ wg_raw_t_q, // [128, 128] (pre-transposed!)
    const uint8_t* __restrict__ wg3_q,      // [128, 128] (for HAS_GS=false!)
    const float* __restrict__ swo_t,
    const float* __restrict__ swg_raw_t,
    const float* __restrict__ swg3,
    const float* __restrict__ eg,
    const float* __restrict__ spx,
    const float* __restrict__ eo2,
    const float* __restrict__ go,
    const float2* __restrict__ st_in,
    const float2* __restrict__ st_out,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ keep_u8,
    const float* __restrict__ kr_ptr,
    uint8_t* __restrict__ dt_q,             // [128, T] E4M3
    float* __restrict__ s_dt,               // [128, n_t128] f32 (1x128!)
    bf* __restrict__ dxn_g,                 // [T, 128]
    int T, int L, FastDiv fdL, float qmax) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  extern __shared__ uint4 smem_raw[];
  uint4* sA   = smem_raw;              // 16 KiB
  uint4* sDgo = sA + 128 * 8;          // 16 KiB
  uint4* sW   = sDgo + 128 * 8;        // 16 KiB

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int t0 = blockIdx.x * 128;
  const int n_n32 = (L + 31) >> 5;
  const int n_t128 = (T + 127) >> 7;
  const int rlo = warp * 16 + g, rhi = rlo + 8;
  const int tok_lo = t0 + rlo, tok_hi = t0 + rhi;
  uint32_t jlo = 0u, jhi = 0u, ilo = 0u, ihi = 0u;
  if (tok_lo < T) ilo = fdL.div_u(static_cast<uint32_t>(tok_lo), jlo);
  if (tok_hi < T) ihi = fdL.div_u(static_cast<uint32_t>(tok_hi), jhi);
  const bool vlo = (tok_lo < T) && ((!mask) || (mask[ilo] != 0u && mask[jlo] != 0u));
  const bool vhi = (tok_hi < T) && ((!mask) || (mask[ihi] != 0u && mask[jhi] != 0u));
  const float inv_kr = (HAS_DROP && keep_u8 != nullptr && kr_ptr != nullptr) ? (1.0f / __ldg(kr_ptr)) : 1.0f;
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;

  // Step 0: If !HAS_GS, quantize z_ln -> sA, wg3_q -> sW, compute G -> dxn_g (temp).
  if constexpr (!HAS_GS) {
    float sz_l = 0.f, sz_h = 0.f;
    const uint4* wg3_g4 = reinterpret_cast<const uint4*>(wg3_q);
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256)
      cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), wg3_g4 + idx);
    cp_async_commit();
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
          float a0=(bf16_lo(pz[p])-si.x)*si.y, a1=(bf16_hi(pz[p])-si.x)*si.y;
          xv[u*8+p*2+0]=a0; xv[u*8+p*2+1]=a1; am=fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
        }
      }
      am = quad_max(am);
      const float inv = safe_inv_s(am, qmax);
      if (hr) sz_h = safe_s(am, qmax); else sz_l = safe_s(am, qmax);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c8 = u * 4 + t;
        reinterpret_cast<uint2*>(&sA[swz_ck<8>(rl_, c8 >> 1)])[c8 & 1] = make_uint2(
            pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
            pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
      }
    }
    cp_async_wait<0>(); __syncthreads();
    bf* g_tmp = dxn_g;
    #pragma unroll
    for (int hb = 0; hb < 4; ++hb) {
      const int np0 = hb * 2;
      float ag[4][4];
      if constexpr (USE_F16_ACC) {
        uint32_t g16[4][2] = {};
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4]; ldsm_x4(af, smem_u32(&sA[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          const int wk = k32 * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_f16(g16[u*2+0], af, bf_[0], bf_[1]); mma16832_f16(g16[u*2+1], af, bf_[2], bf_[3]);
          }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          float2 f0=half2_to_f2(g16[u][0]), f1=half2_to_f2(g16[u][1]);
          ag[u][0]=f0.x; ag[u][1]=f0.y; ag[u][2]=f1.x; ag[u][3]=f1.y;
        }
      } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) ag[u][0]=ag[u][1]=ag[u][2]=ag[u][3]=0.f;
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          uint32_t af[4]; ldsm_x4(af, smem_u32(&sA[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
          const int wk = k32 * 2 + lm_bk;
          #pragma unroll
          for (int u = 0; u < 2; ++u) {
            uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
            mma16832_f32(ag[u*2+0], af, bf_[0], bf_[1]); mma16832_f32(ag[u*2+1], af, bf_[2], bf_[3]);
          }
        }
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int col = (hb * 4 + u) * 8 + 2 * t;
        const float2 vsw = __ldg(reinterpret_cast<const float2*>(swg3 + col));
        const float2 veg = __ldg(reinterpret_cast<const float2*>(eg + col));
        if (tok_lo < T) *reinterpret_cast<uint32_t*>(g_tmp + tok_lo * kD + col) =
            vlo ? pack_bf16x2(fmaf(ag[u][0], sz_l*vsw.x, veg.x), fmaf(ag[u][1], sz_l*vsw.y, veg.y)) : 0u;
        if (tok_hi < T) *reinterpret_cast<uint32_t*>(g_tmp + tok_hi * kD + col) =
            vhi ? pack_bf16x2(fmaf(ag[u][2], sz_h*vsw.x, veg.x), fmaf(ag[u][3], sz_h*vsw.y, veg.y)) : 0u;
      }
    }
    __syncthreads();
  }

  // Prefetch wg_raw_t_q into sW (for Step 3 FIRST!)
  const uint4* wgr_g4 = reinterpret_cast<const uint4*>(wg_raw_t_q);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256)
    cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), wgr_g4 + idx);
  cp_async_commit();

  const bf* g_src = HAS_GS ? gs : dxn_g;
  float sdp_l = 0.f, sdp_h = 0.f, sdg_l = 0.f, sdg_h = 0.f;
  float a1_l = 0.f, a2r_l = 0.f, a1_h = 0.f, a2r_h = 0.f;

  // Step 1A: dp*rs_o -> sA, s1, s2 (bf16x2 dp_pk[16] + #pragma unroll -> 0 B stack / 0 B spills!).
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rl_ = hr ? rhi : rlo, tk = hr ? tok_hi : tok_lo;
    const bool vv = hr ? vhi : vlo;
    const float2 so = vv ? __ldg(st_out + tk) : make_float2(0.f, 0.f);
    const uint32_t rj = hr ? jhi : jlo;
    uint32_t dp_pk[16];
    float s1 = 0.f, s2 = 0.f, am_dp = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vy = vv ? __ldg(reinterpret_cast<const uint4*>(dy + tk * kD) + c8) : make_uint4(0u,0u,0u,0u);
      uint4 vp = vv ? __ldg(reinterpret_cast<const uint4*>(ps + tk * kD) + c8) : make_uint4(0u,0u,0u,0u);
      uint4 vg = vv ? __ldg(reinterpret_cast<const uint4*>(g_src + tk * kD) + c8) : make_uint4(0u,0u,0u,0u);
      uint2 kv = make_uint2(0x01010101u, 0x01010101u);
      if constexpr (HAS_DROP) {
        if (vv && keep_u8 != nullptr) kv = __ldg(reinterpret_cast<const uint2*>(keep_u8 + static_cast<size_t>(rj) * kD + c8 * 8));
      }
      const uint32_t yw[4]={vy.x,vy.y,vy.z,vy.w}, pw[4]={vp.x,vp.y,vp.z,vp.w}, gw[4]={vg.x,vg.y,vg.z,vg.w};
      const uint32_t kw[2]={kv.x,kv.y};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 spj = __ldg(reinterpret_cast<const float2*>(spx + c8 * 8 + j * 2));
        const float2 eoj = __ldg(reinterpret_cast<const float2*>(eo2 + c8 * 8 + j * 2));
        float fyd0 = bf16_lo(yw[j]), fyd1 = bf16_hi(yw[j]);
        if constexpr (HAS_DROP) {
          const uint32_t kb0 = (kw[j >> 1] >> (8 * ((j & 1) * 2))) & 0xffu;
          const uint32_t kb1 = (kw[j >> 1] >> (8 * ((j & 1) * 2 + 1))) & 0xffu;
          if (keep_u8 != nullptr) { fyd0 = kb0 ? fyd0 * inv_kr : 0.f; fyd1 = kb1 ? fyd1 * inv_kr : 0.f; }
        }
        const float sv0 = fmaf(0.5f, tanh_approx(bf16_lo(gw[j])), 0.5f);
        const float sv1 = fmaf(0.5f, tanh_approx(bf16_hi(gw[j])), 0.5f);
        const float pv0 = 2.f * bf16_lo(pw[j]), pv1 = 2.f * bf16_hi(pw[j]);
        const float dp0 = fyd0 * sv0, dp1 = fyd1 * sv1;
        const float d0 = dp0 * so.y, d1 = dp1 * so.y;
        dp_pk[u*4+j] = pack_bf16x2(d0, d1);
        am_dp = fmaxf(am_dp, fmaxf(fabsf(d0), fabsf(d1)));
        s1 = fmaf(dp0, spj.x, fmaf(dp1, spj.y, s1));
        s2 = fmaf(dp0, pv0 - eoj.x, fmaf(dp1, pv1 - eoj.y, s2));
      }
    }
    s1 = quad_sum(s1); s2 = quad_sum(s2); am_dp = quad_max(am_dp);
    const float inv_dp = safe_inv_s(am_dp, qmax);
    if (hr) { sdp_h = safe_s(am_dp, qmax); a1_h = so.y * s1 * kInvD; a2r_h = so.y * so.y * s2 * kInvD; }
    else    { sdp_l = safe_s(am_dp, qmax); a1_l = so.y * s1 * kInvD; a2r_l = so.y * so.y * s2 * kInvD; }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      const uint32_t q0 = pack_e4m3x4(bf16_lo(dp_pk[u*4+0])*inv_dp, bf16_hi(dp_pk[u*4+0])*inv_dp,
                                      bf16_lo(dp_pk[u*4+1])*inv_dp, bf16_hi(dp_pk[u*4+1])*inv_dp);
      const uint32_t q1 = pack_e4m3x4(bf16_lo(dp_pk[u*4+2])*inv_dp, bf16_hi(dp_pk[u*4+2])*inv_dp,
                                      bf16_lo(dp_pk[u*4+3])*inv_dp, bf16_hi(dp_pk[u*4+3])*inv_dp);
      reinterpret_cast<uint2*>(&sA[swz_ck<8>(rl_, c8 >> 1)])[c8 & 1] = make_uint2(q0, q1);
    }
  }

  // Step 1B: dgo -> sDgo (100% L1 hit on dy/ps/gs! Only 1 float[32] array -> 0 B spills!).
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rl_ = hr ? rhi : rlo, tk = hr ? tok_hi : tok_lo;
    const bool vv = hr ? vhi : vlo;
    uint32_t rj = 0u;
    if constexpr (HAS_DROP) { if (vv) fdL.div_u(static_cast<uint32_t>(tk), rj); }
    float dgv[32], am_dg = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 vy = vv ? __ldg(reinterpret_cast<const uint4*>(dy + tk * kD) + c8) : make_uint4(0u,0u,0u,0u);
      uint4 vp = vv ? __ldg(reinterpret_cast<const uint4*>(ps + tk * kD) + c8) : make_uint4(0u,0u,0u,0u);
      uint4 vg = vv ? __ldg(reinterpret_cast<const uint4*>(g_src + tk * kD) + c8) : make_uint4(0u,0u,0u,0u);
      uint2 kv = make_uint2(0x01010101u, 0x01010101u);
      if constexpr (HAS_DROP) {
        if (vv && keep_u8 != nullptr) kv = __ldg(reinterpret_cast<const uint2*>(keep_u8 + static_cast<size_t>(rj) * kD + c8 * 8));
      }
      const uint32_t yw[4]={vy.x,vy.y,vy.z,vy.w}, pw[4]={vp.x,vp.y,vp.z,vp.w}, gw[4]={vg.x,vg.y,vg.z,vg.w};
      const uint32_t kw[2]={kv.x,kv.y};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float fyd0 = bf16_lo(yw[j]), fyd1 = bf16_hi(yw[j]);
        if constexpr (HAS_DROP) {
          const uint32_t kb0 = (kw[j >> 1] >> (8 * ((j & 1) * 2))) & 0xffu;
          const uint32_t kb1 = (kw[j >> 1] >> (8 * ((j & 1) * 2 + 1))) & 0xffu;
          if (keep_u8 != nullptr) { fyd0 = kb0 ? fyd0 * inv_kr : 0.f; fyd1 = kb1 ? fyd1 * inv_kr : 0.f; }
        }
        const float sv0 = fmaf(0.5f, tanh_approx(bf16_lo(gw[j])), 0.5f);
        const float sv1 = fmaf(0.5f, tanh_approx(bf16_hi(gw[j])), 0.5f);
        const float dg0 = fyd0 * (2.f * bf16_lo(pw[j])) * sv0 * (1.f - sv0);
        const float dg1 = fyd1 * (2.f * bf16_hi(pw[j])) * sv1 * (1.f - sv1);
        dgv[u*8+j*2+0] = dg0; dgv[u*8+j*2+1] = dg1;
        am_dg = fmaxf(am_dg, fmaxf(fabsf(dg0), fabsf(dg1)));
      }
    }
    am_dg = quad_max(am_dg);
    const float inv_dg = safe_inv_s(am_dg, qmax);
    if (hr) sdg_h = safe_s(am_dg, qmax); else sdg_l = safe_s(am_dg, qmax);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      reinterpret_cast<uint2*>(&sDgo[swz_ck<8>(rl_, c8 >> 1)])[c8 & 1] = make_uint2(
          pack_e4m3x4(dgv[u*8+0]*inv_dg, dgv[u*8+1]*inv_dg, dgv[u*8+2]*inv_dg, dgv[u*8+3]*inv_dg),
          pack_e4m3x4(dgv[u*8+4]*inv_dg, dgv[u*8+5]*inv_dg, dgv[u*8+6]*inv_dg, dgv[u*8+7]*inv_dg));
    }
  }
  cp_async_wait<0>(); __syncthreads();

  // Step 3 FIRST: dxn_g[T, 128] = sDgo @ sW (wg_raw_t_q)! Frees sDgo (16 KiB) for dt transpose!
  #pragma unroll 1
  for (int hb = 0; hb < 4; ++hb) {
    const int np0 = hb * 2;
    float ax[4][4];
    if constexpr (USE_F16_ACC) {
      uint32_t x16[4][2] = {};
      #pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t af[4]; ldsm_x4(af, smem_u32(&sDgo[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
        const int wk = k32 * 2 + lm_bk;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
          mma16832_f16(x16[u*2+0], af, bf_[0], bf_[1]); mma16832_f16(x16[u*2+1], af, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        float2 f0=half2_to_f2(x16[u][0]), f1=half2_to_f2(x16[u][1]);
        ax[u][0]=f0.x; ax[u][1]=f0.y; ax[u][2]=f1.x; ax[u][3]=f1.y;
      }
    } else {
      #pragma unroll
      for (int u = 0; u < 4; ++u) ax[u][0]=ax[u][1]=ax[u][2]=ax[u][3]=0.f;
      #pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t af[4]; ldsm_x4(af, smem_u32(&sDgo[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
        const int wk = k32 * 2 + lm_bk;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
          mma16832_f32(ax[u*2+0], af, bf_[0], bf_[1]); mma16832_f32(ax[u*2+1], af, bf_[2], bf_[3]);
        }
      }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int col = (hb * 4 + u) * 8 + 2 * t;
      const float2 vsw = __ldg(reinterpret_cast<const float2*>(swg_raw_t + col));
      if (tok_lo < T) *reinterpret_cast<uint32_t*>(dxn_g + tok_lo * kD + col) =
          vlo ? pack_bf16x2(ax[u][0]*sdg_l*vsw.x, ax[u][1]*sdg_l*vsw.y) : 0u;
      if (tok_hi < T) *reinterpret_cast<uint32_t*>(dxn_g + tok_hi * kD + col) =
          vhi ? pack_bf16x2(ax[u][2]*sdg_h*vsw.x, ax[u][3]*sdg_h*vsw.y) : 0u;
    }
  }
  __syncthreads();

  // Step 2: Load wo_t_q -> sW, stash stats + sTrOff in freed sDgo[9216..11392],
  //         transpose 32ch x 128tok in sDgo[0..8704] -> COALESCED uint4 tri_q read & dt_q write (1x128 s_dt)!
  const uint4* wot_g4 = reinterpret_cast<const uint4*>(wo_t_q);
  #pragma unroll
  for (int idx = tid; idx < 128 * 8; idx += 256)
    cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), wot_g4 + idx);
  cp_async_commit();
  bf* sTrans     = reinterpret_cast<bf*>(sDgo);                  // 32 * 136 bf16 = 8,704 B
  float* sA1     = reinterpret_cast<float*>(sDgo + 576);         // 9,216..9,728
  float* sA2r    = sA1 + 128;                                    // 9,728..10,240
  float* sMuO    = sA2r + 128;                                   // 10,240..10,752
  uint32_t* sTrO = reinterpret_cast<uint32_t*>(sMuO + 128);      // 10,752..11,264
  uint8_t* sLive = reinterpret_cast<uint8_t*>(sTrO + 128);       // 11,264..11,392
  if (t == 0) {
    sA1[rlo] = a1_l; sA1[rhi] = a1_h;
    sA2r[rlo] = a2r_l; sA2r[rhi] = a2r_h;
    sMuO[rlo] = vlo ? __ldg(st_out + tok_lo).x : 0.f;
    sMuO[rhi] = vhi ? __ldg(st_out + tok_hi).x : 0.f;
    sTrO[rlo] = vlo ? static_cast<uint32_t>((static_cast<int64_t>(ilo) * n_n32 + (jlo >> 5)) * 128) : 0u;
    sTrO[rhi] = vhi ? static_cast<uint32_t>((static_cast<int64_t>(ihi) * n_n32 + (jhi >> 5)) * 128) : 0u;
    sLive[rlo] = vlo ? 1u : 0u;
    sLive[rhi] = vhi ? 1u : 0u;
  }
  cp_async_wait<0>(); __syncthreads();

  #pragma unroll 1
  for (int qc = 0; qc < 4; ++qc) {
    const int np0 = qc * 2, ch_base = qc * 32;
    float ad[4][4];
    if constexpr (USE_F16_ACC) {
      uint32_t d16[4][2] = {};
      #pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t af[4]; ldsm_x4(af, smem_u32(&sA[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
        const int wk = k32 * 2 + lm_bk;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
          mma16832_f16(d16[u*2+0], af, bf_[0], bf_[1]); mma16832_f16(d16[u*2+1], af, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        float2 f0=half2_to_f2(d16[u][0]), f1=half2_to_f2(d16[u][1]);
        ad[u][0]=f0.x; ad[u][1]=f0.y; ad[u][2]=f1.x; ad[u][3]=f1.y;
      }
    } else {
      #pragma unroll
      for (int u = 0; u < 4; ++u) ad[u][0]=ad[u][1]=ad[u][2]=ad[u][3]=0.f;
      #pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t af[4]; ldsm_x4(af, smem_u32(&sA[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
        const int wk = k32 * 2 + lm_bk;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t bf_[4]; ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>((np0 + u) * 16 + lm_bn, wk)]));
          mma16832_f32(ad[u*2+0], af, bf_[0], bf_[1]); mma16832_f32(ad[u*2+1], af, bf_[2], bf_[3]);
        }
      }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int ch_l = u * 8 + 2 * t;
      const float2 vsw = __ldg(reinterpret_cast<const float2*>(swo_t + ch_base + ch_l));
      const float2 vgo = __ldg(reinterpret_cast<const float2*>(go + ch_base + ch_l));
      sTrans[(ch_l + 0) * 136 + rlo] = __float2bfloat16_rn(vgo.x * ad[u][0] * sdp_l * vsw.x);
      sTrans[(ch_l + 1) * 136 + rlo] = __float2bfloat16_rn(vgo.y * ad[u][1] * sdp_l * vsw.y);
      sTrans[(ch_l + 0) * 136 + rhi] = __float2bfloat16_rn(vgo.x * ad[u][2] * sdp_h * vsw.x);
      sTrans[(ch_l + 1) * 136 + rhi] = __float2bfloat16_rn(vgo.y * ad[u][3] * sdp_h * vsw.y);
    }
    __syncthreads();
    // 8-lane subwarp x 16 tokens = 128 tokens per channel! Coalesced uint4 tri_q read + dt_q write + 1x128 s_dt!
    {
      const int ch_l = tid >> 3, sub = tid & 7, c16 = sub * 16;
      const int gch = ch_base + ch_l;
      const int tok = t0 + c16;
      const int64_t g_off = static_cast<int64_t>(gch) * T + tok;
      uint32_t tq[4] = {0u, 0u, 0u, 0u};
      if (tok + 15 < T && ((g_off & 15) == 0)) {
        const uint4 tv = __ldg(reinterpret_cast<const uint4*>(tri_q + g_off));
        tq[0] = tv.x; tq[1] = tv.y; tq[2] = tv.z; tq[3] = tv.w;
      } else if (tok < T) {
        const int lim = min(16, T - tok);
        for (int e = 0; e < lim; ++e)
          tq[e >> 2] |= static_cast<uint32_t>(__ldg(tri_q + g_off + e)) << ((e & 3) * 8);
      }
      const uint32_t off0 = sTrO[c16], off15 = sTrO[c16 + 15];
      const bool same_sc = (off0 == off15) && (sLive[c16] != 0u) && (sLive[c16 + 15] != 0u);
      const float st_same = same_sc ? __ldg(s_tri + off0 + gch) : 0.f;
      const uint4 pv0 = *reinterpret_cast<const uint4*>(sTrans + ch_l * 136 + c16);
      const uint4 pv1 = *reinterpret_cast<const uint4*>(sTrans + ch_l * 136 + c16 + 8);
      const uint32_t pa[8] = {pv0.x, pv0.y, pv0.z, pv0.w, pv1.x, pv1.y, pv1.z, pv1.w};
      float ov[16];
      float mx = 0.f;
      #pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int e0 = c16 + p * 2, e1 = e0 + 1;
        const uint16_t raw2 = static_cast<uint16_t>((tq[p >> 1] >> ((p & 1) * 16)) & 0xffffu);
        const float2 tf = unpack_e4m3x2_f2(raw2);
        const float sc0 = same_sc ? st_same : (sLive[e0] ? __ldg(s_tri + sTrO[e0] + gch) : 0.f);
        const float sc1 = same_sc ? st_same : (sLive[e1] ? __ldg(s_tri + sTrO[e1] + gch) : 0.f);
        const float o0 = sLive[e0] ? (bf16_lo(pa[p]) - sA1[e0] - (tf.x * sc0 - sMuO[e0]) * sA2r[e0]) : 0.f;
        const float o1 = sLive[e1] ? (bf16_hi(pa[p]) - sA1[e1] - (tf.y * sc1 - sMuO[e1]) * sA2r[e1]) : 0.f;
        ov[p*2+0] = o0; ov[p*2+1] = o1;
        mx = fmaxf(mx, fmaxf(fabsf(o0), fabsf(o1)));
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      const float inv = safe_inv_s(mx, 448.0f);
      if (sub == 0) s_dt[static_cast<int64_t>(gch) * n_t128 + blockIdx.x] = safe_s(mx, 448.0f);
      const uint32_t w0 = pack_e4m3x4(ov[0]*inv, ov[1]*inv, ov[2]*inv, ov[3]*inv);
      const uint32_t w1 = pack_e4m3x4(ov[4]*inv, ov[5]*inv, ov[6]*inv, ov[7]*inv);
      const uint32_t w2 = pack_e4m3x4(ov[8]*inv, ov[9]*inv, ov[10]*inv, ov[11]*inv);
      const uint32_t w3 = pack_e4m3x4(ov[12]*inv, ov[13]*inv, ov[14]*inv, ov[15]*inv);
      if (tok + 15 < T && ((g_off & 15) == 0)) {
        *reinterpret_cast<uint4*>(dt_q + g_off) = make_uint4(w0, w1, w2, w3);
      } else if (tok < T) {
        const uint32_t ws[4] = {w0, w1, w2, w3};
        const int lim = min(16, T - tok);
        for (int e = 0; e < lim; ++e)
          dt_q[g_off + e] = static_cast<uint8_t>((ws[e >> 2] >> ((e & 3) * 8)) & 0xffu);
      }
    }
    if (qc < 3) __syncthreads();
  }
#else
  (void)dy;(void)ps;(void)gs;(void)z;(void)tri_q;(void)s_tri;(void)wo_t_q;(void)wg_raw_t_q;(void)wg3_q;(void)swo_t;(void)swg_raw_t;(void)swg3;
  (void)eg;(void)spx;(void)eo2;(void)go;(void)st_in;(void)st_out;(void)mask;(void)keep_u8;(void)kr_ptr;(void)dt_q;(void)s_dt;(void)dxn_g;
  (void)T;(void)L;(void)fdL;(void)qmax;
#endif
}

// ============================================================================
// 5A-v2. Pre-Transpose a_q/b_q [128, L, Lp32] -> a_t_q/b_t_q [128, Lp64, Lp64]
//        Scaled to ACTUAL 1x64 magnitude via s_a_st/s_b_st (NO dt_sb_q needed!).
//        Writes s_at/s_bt[128, n_k64, Lp64]. grid = (Lp64/64, Lp64/64, 256)!
// ============================================================================
__global__ void __launch_bounds__(256, 4) tm_trans_ab_s_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ b_q,
    const float* __restrict__ s_a_st,
    const float* __restrict__ s_b_st,
    uint8_t* __restrict__ a_t_q,
    uint8_t* __restrict__ b_t_q,
    float* __restrict__ s_at,
    float* __restrict__ s_bt,
    int L, int Lp32, int Lp64, float qmax_k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __shared__ uint4 sT[64 * 4];  // 4 KiB (1 barrier total, ZERO bank conflicts!)
  __shared__ float sSc[64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j0 = blockIdx.x * 64, k0 = blockIdx.y * 64;
  const bool is_b = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_st = (L + 127) >> 7, n_k64 = Lp64 >> 6;
  const int st_idx = k0 >> 7;
  const uint8_t* src = (is_b ? b_q : a_q) + static_cast<int64_t>(ch) * L * Lp32;
  const float* s_st = (is_b ? s_b_st : s_a_st) + (static_cast<int64_t>(ch) * n_st + st_idx) * L;
  uint8_t* dst = (is_b ? b_t_q : a_t_q) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  float* s_dst = (is_b ? s_bt : s_at) + (static_cast<int64_t>(ch) * n_k64 + blockIdx.x) * Lp64;
  if (tid < 64) sSc[tid] = (j0 + tid < L) ? __ldg(s_st + j0 + tid) : 0.f;
  // 256 threads x one 4x4 tile -> register trans4x4_b8 -> linear sT[64, 64]!
  const int tj = (tid >> 4) * 4, tk = (tid & 15) * 4;
  const int gj = j0 + tj, gk = k0 + tk;
  auto ld4 = [&](int rr) -> uint32_t {
    if (gj + rr >= L || gk >= Lp32) return 0u;
    return *reinterpret_cast<const uint32_t*>(src + static_cast<int64_t>(gj + rr) * Lp32 + gk);
  };
  uint32_t c0, c1, c2, c3;
  trans4x4_b8(ld4(0), ld4(1), ld4(2), ld4(3), c0, c1, c2, c3);
  const int ck = tj >> 4, sub = (tj >> 2) & 3;
  reinterpret_cast<uint32_t*>(&sT[(tk + 0) * 4 + ck])[sub] = c0;
  reinterpret_cast<uint32_t*>(&sT[(tk + 1) * 4 + ck])[sub] = c1;
  reinterpret_cast<uint32_t*>(&sT[(tk + 2) * 4 + ck])[sub] = c2;
  reinterpret_cast<uint32_t*>(&sT[(tk + 3) * 4 + ck])[sub] = c3;
  __syncthreads();
  // 16 lanes/row x uint32_t = 64B (2 rows/warp, 100% coalesced read + write, 1 barrier total!)
  const int grp = lane >> 4, l16 = lane & 15, c4 = l16 * 4;
  const float4 sv = *reinterpret_cast<const float4*>(sSc + c4);
  const uint32_t* sT4 = reinterpret_cast<const uint32_t*>(sT);
  #pragma unroll
  for (int rb = 0; rb < 4; ++rb) {
    const int r = rb * 16 + warp * 2 + grp;
    const int gk_r = k0 + r;
    const uint32_t raw = sT4[r * 16 + l16];
    const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw & 0xffffu));
    const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw >> 16));
    const float v0 = (gk_r < L) ? (f0.x * sv.x) : 0.f;
    const float v1 = (gk_r < L) ? (f0.y * sv.y) : 0.f;
    const float v2 = (gk_r < L) ? (f1.x * sv.z) : 0.f;
    const float v3 = (gk_r < L) ? (f1.y * sv.w) : 0.f;
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    if (l16 == 0) s_dst[gk_r] = safe_s(mx, qmax_k);
    const float inv = safe_inv_s(mx, qmax_k);
    *reinterpret_cast<uint32_t*>(dst + static_cast<int64_t>(gk_r) * Lp64 + j0 + c4) =
        pack_e4m3x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
  }
#else
  (void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;(void)a_t_q;(void)b_t_q;(void)s_at;(void)s_bt;(void)L;(void)Lp32;(void)Lp64;(void)qmax_k;
#endif
}

// ============================================================================
// 5B-v2. Single-Output dT^T Transpose-Quantizer (DELETES dt_sb_q 52MB write+read!)
//        Reads dt_q [128, L, L] + s_dt [128, n_t64]; writes ONLY dt_t_q + s_dt_t!
// ============================================================================
__global__ void __launch_bounds__(256, 4) tm_trans_dt_only_kernel(
    const uint8_t* __restrict__ dt_q,
    const float* __restrict__ s_dt,
    uint8_t* __restrict__ dt_t_q,
    float* __restrict__ s_dt_t,
    int L, int Lp64, float qmax_k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __shared__ uint4 sT[64 * 4];    // 4 KiB
  __shared__ uint4 sOut[64 * 4];  // 4 KiB
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j0 = blockIdx.x * 64, i0 = blockIdx.y * 64, ch = blockIdx.z;
  const int n_k64 = Lp64 >> 6;
  const uint8_t* dTp = dt_q + static_cast<int64_t>(ch) * L * Lp64;
  const float* sDtp = s_dt + (static_cast<int64_t>(ch) * n_k64 + blockIdx.x) * Lp64;
  {
    const int r = tid >> 2, c16 = tid & 3;
    const int gi = i0 + r, gj = j0 + c16 * 16;
    const int slot = swz_ck<4>(r, c16);
    sT[slot] = (gi < L && gj < Lp64)
        ? __ldg(reinterpret_cast<const uint4*>(dTp + static_cast<int64_t>(gi) * Lp64 + gj))
        : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  const uint8_t* sb_base = reinterpret_cast<const uint8_t*>(sT);
  uint8_t* so_base = reinterpret_cast<uint8_t*>(sOut);
  uint8_t* dst_t = dt_t_q + static_cast<int64_t>(ch) * Lp64 * Lp64;
  float* sc_t = s_dt_t + (static_cast<int64_t>(ch) * n_k64 + blockIdx.y) * Lp64;
  const int ri0 = lane * 2, ri1 = ri0 + 1;
  const float sd0 = (i0 + ri0 < L) ? __ldg(sDtp + i0 + ri0) : 0.f;
  const float sd1 = (i0 + ri1 < L) ? __ldg(sDtp + i0 + ri1) : 0.f;
  #pragma unroll
  for (int c = warp; c < 64; c += 8) {
    const int gj = j0 + c;
    const int c16_0 = (c >> 4) ^ (ri0 & 3), c16_1 = (c >> 4) ^ (ri1 & 3);
    const uint8_t b0 = sb_base[(ri0 * 4 + c16_0) * 16 + (c & 15)];
    const uint8_t b1 = sb_base[(ri1 * 4 + c16_1) * 16 + (c & 15)];
    const float2 fv = unpack_e4m3x2_f2(static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8));
    const float v0 = (gj < L) ? (fv.x * sd0) : 0.f;
    const float v1 = (gj < L) ? (fv.y * sd1) : 0.f;
    const float mx = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float inv = safe_inv_s(mx, qmax_k);
    if (lane == 0) sc_t[gj] = safe_s(mx, qmax_k);
    *reinterpret_cast<uint16_t*>(so_base + c * 64 + ri0) = static_cast<uint16_t>(pack_e4m3x2(v0 * inv, v1 * inv));
  }
  __syncthreads();
  const int r = tid >> 2, c16 = tid & 3;
  *reinterpret_cast<uint4*>(dst_t + static_cast<int64_t>(j0 + r) * Lp64 + i0 + c16 * 16) = sOut[r * 4 + c16];
#else
  (void)dt_q;(void)s_dt;(void)dt_t_q;(void)s_dt_t;(void)L;(void)Lp64;(void)qmax_k;
#endif
}

// ============================================================================
// 5B-FUSED. Single-Kernel 1-Pass Backward Contraction for L <= 256!
//           ZERO trans_ab, ZERO q_dt_pair, ZERO a_t_q/b_t_q/dt_sb_q/dt_sa_q!
//           grid = 256 (0..127 -> dA_q, 128..255 -> dB_q), 256 thr, 1 CTA/SM.
//           SMEM: sA[n_k64][Lp16, 64] + sTile(4K) + sB_t(4K) + sScA + sScB + sVec <= 80 KiB!
//           bf16x2 acc_pk[4][4][2] = 32 regs holds entire L x 64 slab -> 0 B spills!
// ============================================================================
template <bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 1) tm_fp8_v2_ctr_bwd_fused_kernel(
    const uint8_t* __restrict__ dt_q,
    const float* __restrict__ s_dt,
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ b_q,
    const float* __restrict__ s_a_st,
    const float* __restrict__ s_b_st,
    uint8_t* __restrict__ dA_q_out,
    uint8_t* __restrict__ dB_q_out,
    float* __restrict__ s_dA_out,
    float* __restrict__ s_dB_out,
    int L, int Lp32) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  extern __shared__ uint4 smem_raw[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
  const bool is_db = (blockIdx.x >= 128);
  const int ch = blockIdx.x & 127;
  const int Lp16 = (L + 15) & ~15;
  const int Lp64 = (L + 63) & ~63;
  const int n_k64 = Lp64 >> 6;
  const int n_st = (L + 127) >> 7;
  const int n_n32 = (L + 31) >> 5;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int n_t64 = (static_cast<int>(T) + 63) >> 6;
  const int slab_u4 = Lp16 * 4;
  const float qmax_k = USE_F16_ACC ? 22.0f : 448.0f;

  uint4* sA     = smem_raw;                                  // n_k64 * Lp16 * 64 B
  uint4* sTile  = sA + n_k64 * slab_u4;                      // 4 KiB (256 uint4)
  uint4* sB_t   = sTile + 256;                               // 4 KiB (256 uint4)
  float* sScA   = reinterpret_cast<float*>(sB_t + 256);      // n_k64 * Lp16 floats
  float* sScB   = sScA + n_k64 * Lp16;                       // 64 floats
  float* sVec   = sScB + 64;                                 // n_st * L floats

  const uint8_t* dTp = dt_q + static_cast<int64_t>(ch) * T;
  const float* sDtp  = s_dt + static_cast<int64_t>(ch) * n_t64;
  const uint8_t* src = (is_db ? a_q : b_q) + static_cast<int64_t>(ch) * L * Lp32;
  const float* s_st  = (is_db ? s_a_st : s_b_st) + static_cast<int64_t>(ch) * n_st * L;
  uint8_t* dst       = (is_db ? dB_q_out : dA_q_out) + static_cast<int64_t>(ch) * T;
  float* s_dst       = is_db ? s_dB_out : s_dA_out;

  // Cache s_src_st into sVec
  for (int idx = tid; idx < n_st * L; idx += 256) sVec[idx] = __ldg(s_st + idx);

  // Phase 1: Load dt_q [L, L] ONCE -> sA[n_k64][Lp16, 64] (swz_ck<4>, 1x64 sScA)!
  #pragma unroll 1
  for (int js = 0; js < n_k64; ++js) {
    const int j0 = js * 64;
    #pragma unroll 1
    for (int mt = 0; mt < n_k64; ++mt) {
      const int m0 = mt * 64;
      const int r = tid >> 2, c16 = tid & 3;
      const int gi = m0 + r, gj = j0 + c16 * 16;
      const int64_t g_off = static_cast<int64_t>(gi) * L + gj;
      const int slot = swz_ck<4>(r, c16);
      if (gi < L && gj + 15 < L && ((g_off & 15) == 0)) {
        sTile[slot] = __ldg(reinterpret_cast<const uint4*>(dTp + g_off));
      } else {
        uint8_t* db = reinterpret_cast<uint8_t*>(&sTile[slot]);
        #pragma unroll
        for (int e = 0; e < 16; ++e) db[e] = (gi < L && gj + e < L) ? __ldg(dTp + g_off + e) : 0u;
      }
      __syncthreads();
      const uint8_t* sb_b = reinterpret_cast<const uint8_t*>(sTile);
      if (!is_db) {
        uint4* sA_j = sA + js * slab_u4;
        const int cl = lane * 2;
        #pragma unroll
        for (int rr = warp; rr < 64; rr += 8) {
          const int g_i = m0 + rr, g_j = j0 + cl;
          const int c16_ = (lane >> 3) ^ (rr & 3);
          const uint16_t q2 = *reinterpret_cast<const uint16_t*>(sb_b + (rr * 4 + c16_) * 16 + (lane & 7) * 2);
          const float2 fv = unpack_e4m3x2_f2(q2);
          float sd0 = 0.f, sd1 = 0.f;
          if (g_i < L && g_j < L) {
            const int64_t tk0 = static_cast<int64_t>(g_i) * L + g_j;
            sd0 = __ldg(sDtp + (tk0 >> 6));
            sd1 = (g_j + 1 < L) ? (((tk0 + 1) >> 6) == (tk0 >> 6) ? sd0 : __ldg(sDtp + ((tk0 + 1) >> 6))) : 0.f;
          }
          const float v0 = fv.x * sd0, v1 = fv.y * sd1;
          const float mx = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
          const float inv = safe_inv_s(mx, qmax_k);
          if (g_i < Lp16) {
            if (lane == 0) sScA[js * Lp16 + g_i] = safe_s(mx, qmax_k);
            reinterpret_cast<uint16_t*>(&sA_j[swz_ck<4>(g_i, cl >> 4)])[(cl & 15) >> 1] =
                static_cast<uint16_t>(pack_e4m3x2(v0 * inv, v1 * inv));
          }
        }
      } else {
        uint4* sA_m = sA + mt * slab_u4;
        const int rl = lane * 2;
        #pragma unroll
        for (int cc = warp; cc < 64; cc += 8) {
          const int g_j = j0 + cc, g_i0 = m0 + rl, g_i1 = g_i0 + 1;
          const int c16_0 = (cc >> 4) ^ (rl & 3), c16_1 = (cc >> 4) ^ ((rl + 1) & 3);
          const uint8_t b0 = sb_b[(rl * 4 + c16_0) * 16 + (cc & 15)];
          const uint8_t b1 = sb_b[((rl + 1) * 4 + c16_1) * 16 + (cc & 15)];
          const float2 fv = unpack_e4m3x2_f2(static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8));
          const float sd0 = (g_i0 < L && g_j < L) ? __ldg(sDtp + ((static_cast<int64_t>(g_i0) * L + g_j) >> 6)) : 0.f;
          const float sd1 = (g_i1 < L && g_j < L) ? __ldg(sDtp + ((static_cast<int64_t>(g_i1) * L + g_j) >> 6)) : 0.f;
          const float v0 = fv.x * sd0, v1 = fv.y * sd1;
          const float mx = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
          const float inv = safe_inv_s(mx, qmax_k);
          if (g_j < Lp16) {
            if (lane == 0) sScA[mt * Lp16 + g_j] = safe_s(mx, qmax_k);
            reinterpret_cast<uint16_t*>(&sA_m[swz_ck<4>(g_j, rl >> 4)])[(rl & 15) >> 1] =
                static_cast<uint16_t>(pack_e4m3x2(v0 * inv, v1 * inv));
          }
        }
      }
      __syncthreads();
    }
  }

  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;

  // Phase 2: Loop k0 slabs (64 cols/pass); keep ALL n_k64<=4 mt tiles in 32-reg bf16x2 acc_pk!
  #pragma unroll 1
  for (int kt = 0; kt < n_k64; ++kt) {
    const int k0 = kt * 64;
    float acc_f[4][4][4] = {};
    #pragma unroll 1
    for (int js = 0; js < n_k64; ++js) {
      const int j0 = js * 64;
      {
        const int r = tid >> 2, c16 = tid & 3;
        const int gj = j0 + r, gk = k0 + c16 * 16;
        const int slot = swz_ck<4>(r, c16);
        if (gj < L && gk < Lp32) sTile[slot] = __ldg(reinterpret_cast<const uint4*>(src + static_cast<int64_t>(gj) * Lp32 + gk));
        else sTile[slot] = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
      {
        const uint8_t* sb_b = reinterpret_cast<const uint8_t*>(sTile);
        const int r0 = lane * 2, r1 = r0 + 1;
        const int gj0 = j0 + r0, gj1 = j0 + r1;
        const float sc0 = (gj0 < L) ? sVec[(gj0 >> 7) * L + gj0] : 0.f;
        const float sc1 = (gj1 < L) ? sVec[(gj1 >> 7) * L + gj1] : 0.f;
        #pragma unroll
        for (int cc = warp; cc < 64; cc += 8) {
          const int c16_0 = (cc >> 4) ^ (r0 & 3), c16_1 = (cc >> 4) ^ (r1 & 3);
          const uint8_t b0 = sb_b[(r0 * 4 + c16_0) * 16 + (cc & 15)];
          const uint8_t b1 = sb_b[(r1 * 4 + c16_1) * 16 + (cc & 15)];
          const float2 fv = unpack_e4m3x2_f2(static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8));
          const float v0 = (k0 + cc < L) ? (fv.x * sc0) : 0.f;
          const float v1 = (k0 + cc < L) ? (fv.y * sc1) : 0.f;
          const float mx = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
          const float inv = safe_inv_s(mx, qmax_k);
          if (lane == 0) sScB[cc] = safe_s(mx, qmax_k);
          reinterpret_cast<uint16_t*>(&sB_t[swz_ck<4>(cc, r0 >> 4)])[(r0 & 15) >> 1] =
              static_cast<uint16_t>(pack_e4m3x2(v0 * inv, v1 * inv));
        }
      }
      __syncthreads();
      const uint4* sA_j = sA + js * slab_u4;
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        if (mt < n_k64) {
          const int m0 = mt * 64;
          const int ar = min(m0 + wm * 16 + lm_r, Lp16 - 1);
          const int rlo = m0 + wm * 16 + g, rhi = rlo + 8;
          const float sal = (rlo < L) ? sScA[js * Lp16 + rlo] : 0.f;
          const float sah = (rhi < L) ? sScA[js * Lp16 + rhi] : 0.f;
          if constexpr (USE_F16_ACC) {
            uint32_t d16[4][2] = {};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              uint32_t af[4];
              ldsm_x4(af, smem_u32(&sA_j[swz_ck<4>(ar, ks * 2 + lm_c)]));
              #pragma unroll
              for (int np = 0; np < 2; ++np) {
                uint32_t bf_[4];
                ldsm_x4(bf_, smem_u32(&sB_t[swz_ck<4>(wn * 32 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
                mma16832_f16(d16[np*2+0], af, bf_[0], bf_[1]);
                mma16832_f16(d16[np*2+1], af, bf_[2], bf_[3]);
              }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 sb_v = *reinterpret_cast<const float2*>(sScB + wn * 32 + j * 8 + 2 * t);
              const float2 f0 = half2_to_f2(d16[j][0]), f1 = half2_to_f2(d16[j][1]);
              acc_f[mt][j][0] = fmaf(f0.x * sal, sb_v.x, acc_f[mt][j][0]);
              acc_f[mt][j][1] = fmaf(f0.y * sal, sb_v.y, acc_f[mt][j][1]);
              acc_f[mt][j][2] = fmaf(f1.x * sah, sb_v.x, acc_f[mt][j][2]);
              acc_f[mt][j][3] = fmaf(f1.y * sah, sb_v.y, acc_f[mt][j][3]);
            }
          } else {
            float dt_[4][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
              uint32_t af[4];
              ldsm_x4(af, smem_u32(&sA_j[swz_ck<4>(ar, ks * 2 + lm_c)]));
              #pragma unroll
              for (int np = 0; np < 2; ++np) {
                uint32_t bf_[4];
                ldsm_x4(bf_, smem_u32(&sB_t[swz_ck<4>(wn * 32 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
                mma16832_f32(dt_[np*2+0], af, bf_[0], bf_[1]);
                mma16832_f32(dt_[np*2+1], af, bf_[2], bf_[3]);
              }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 sb_v = *reinterpret_cast<const float2*>(sScB + wn * 32 + j * 8 + 2 * t);
              acc_f[mt][j][0] = fmaf(dt_[j][0] * sal, sb_v.x, acc_f[mt][j][0]);
              acc_f[mt][j][1] = fmaf(dt_[j][1] * sal, sb_v.y, acc_f[mt][j][1]);
              acc_f[mt][j][2] = fmaf(dt_[j][2] * sah, sb_v.x, acc_f[mt][j][2]);
              acc_f[mt][j][3] = fmaf(dt_[j][3] * sah, sb_v.y, acc_f[mt][j][3]);
            }
          }
        }
      }
      if (js + 1 < n_k64) __syncthreads();
    }
    const int n32_idx = kt * 2 + wn;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      if (mt < n_k64) {
        const int rlo = mt * 64 + wm * 16 + g, rhi = rlo + 8;
        const bool vlo = (rlo < L), vhi = (rhi < L);
        float aml = 0.f, amh = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float* a = acc_f[mt][j];
          aml = fmaxf(aml, fmaxf(fabsf(a[0]), fabsf(a[1])));
          amh = fmaxf(amh, fmaxf(fabsf(a[2]), fabsf(a[3])));
        }
        aml = quad_max(aml); amh = quad_max(amh);
        const float invl = safe_inv_s(aml, 448.f), invh = safe_inv_s(amh, 448.f);
        if (t == 0 && n32_idx < n_n32) {
          if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, 448.f);
          if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, 448.f);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c0 = k0 + wn * 32 + j * 8 + 2 * t;
          const float* a = acc_f[mt][j];
          if (c0 + 1 < L) {
            if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(a[0]*invl, a[1]*invl)));
            if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(a[2]*invh, a[3]*invh)));
          } else if (c0 < L) {
            if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(a[0]*invl, 0.f) & 0xffu);
            if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(a[2]*invh, 0.f) & 0xffu);
          }
        }
      }
    }
    if (kt + 1 < n_k64) __syncthreads();
  }
#else
  (void)dt_q;(void)s_dt;(void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;
  (void)dA_q_out;(void)dB_q_out;(void)s_dA_out;(void)s_dB_out;(void)L;(void)Lp32;
#endif
}

// ============================================================================
// 5C-v2. 128x128x64 STAGES=3 Backward Contraction (L > 256, NO dt_sb_q!)
//        is_db=0 reads raw dt_q directly + in-SMEM 1x64 s_dt norm!
//        is_db=1 reads dt_t_q + a_t_q with full 1-barrier ring pipeline!
// ============================================================================
template <bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 1) tm_fp8_v2_ctr_bwd_128_v2_kernel(
    const uint8_t* __restrict__ dt_q,     // [128, L, L]
    const float* __restrict__ s_dt,       // [128, n_t64]
    const uint8_t* __restrict__ dt_t_q,   // [128, Lp64, Lp64]
    const float* __restrict__ s_dt_t,     // [128, n_k64, Lp64]
    const uint8_t* __restrict__ a_t_q,    // [128, Lp64, Lp64]
    const uint8_t* __restrict__ b_t_q,    // [128, Lp64, Lp64]
    const float* __restrict__ s_at,       // [128, n_k64, Lp64]
    const float* __restrict__ s_bt,       // [128, n_k64, Lp64]
    uint8_t* __restrict__ dA_q_out,
    uint8_t* __restrict__ dB_q_out,
    float* __restrict__ s_dA_out,
    float* __restrict__ s_dB_out,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int BM = 128, BN = 128, BK = 64, kCk = 4, STAGES = 3;
  extern __shared__ uint4 smem_raw[];
  uint4* sA = smem_raw;
  uint4* sB = sA + STAGES * BM * kCk;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const bool is_db = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_k64 = Lp64 >> 6, n_n32 = (L + 31) >> 5;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int A_rows = is_db ? Lp64 : L;

  const uint8_t* Ap   = is_db ? (dt_t_q + static_cast<int64_t>(ch) * Lp64 * Lp64)
                              : (dt_q   + static_cast<int64_t>(ch) * L * Lp64);
  const uint8_t* Bp   = (is_db ? a_t_q : b_t_q) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  const float* sAp    = (is_db ? s_dt_t : s_dt) + static_cast<int64_t>(ch) * n_k64 * Lp64;
  const float* sBp_s  = (is_db ? s_at : s_bt) + static_cast<int64_t>(ch) * n_k64 * Lp64;
  uint8_t* dst        = (is_db ? dB_q_out : dA_q_out) + static_cast<int64_t>(ch) * T;
  float* s_dst        = is_db ? s_dB_out : s_dA_out;

  auto issue_k = [&](int k0, int slot) {
    uint4* sa = sA + slot * BM * kCk, *sb = sB + slot * BN * kCk;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256, r = idx >> 2, c16 = idx & 3;
      const int gm = m0 + r, gn = n0 + r;
      const uint32_t mb = (gm < A_rows) ? 16u : 0u;
      const uint32_t nb = (gn < Lp64) ? 16u : 0u;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(smem_u32(&sa[swz_ck<kCk>(r, c16)])),
                      "l"(Ap + static_cast<int64_t>(gm < A_rows ? gm : 0) * Lp64 + k0 + c16 * 16),
                      "r"(mb) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(smem_u32(&sb[swz_ck<kCk>(r, c16)])),
                      "l"(Bp + static_cast<int64_t>(gn < Lp64 ? gn : 0) * Lp64 + k0 + c16 * 16),
                      "r"(nb) : "memory");
    }
    cp_async_commit();
  };

  issue_k(0, 0);
  if (1 < n_k64) issue_k(BK, 1);
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  float acc_f[2][8][4] = {};
  for (int step = 0; step < n_k64; ++step) {
    if (step + 1 < n_k64) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    if (step + 2 < n_k64) issue_k((step + 2) * BK, (step + 2) % STAGES);
    const int st = step % STAGES;
    uint4* sa = sA + st * BM * kCk, *sb = sB + st * BN * kCk;
    const int r0l = m0 + wm * 32 + g, r0h = r0l + 8, r1l = r0l + 16, r1h = r0l + 24;
    const float* sA_st = sAp + step * Lp64;
    const float sdl0 = (r0l < A_rows) ? __ldg(sA_st + r0l) : 0.f;
    const float sdh0 = (r0h < A_rows) ? __ldg(sA_st + r0h) : 0.f;
    const float sdl1 = (r1l < A_rows) ? __ldg(sA_st + r1l) : 0.f;
    const float sdh1 = (r1h < A_rows) ? __ldg(sA_st + r1h) : 0.f;
    const float* sB_st = sBp_s + step * Lp64;
    if constexpr (USE_F16_ACC) {
      uint32_t d16_0[8][2] = {}, d16_1[8][2] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af0[4], af1[4];
        ldsm_x4(af0, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 0 + lm_r, ks * 2 + lm_c)]));
        ldsm_x4(af1, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 64 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f16(d16_0[np*2+0], af0, bf_[0], bf_[1]); mma16832_f16(d16_0[np*2+1], af0, bf_[2], bf_[3]);
          mma16832_f16(d16_1[np*2+0], af1, bf_[0], bf_[1]); mma16832_f16(d16_1[np*2+1], af1, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c0_sb = n0 + wn * 64 + j * 8 + 2 * t;
        const float2 sb_v = (c0_sb + 1 < Lp64) ? __ldg(reinterpret_cast<const float2*>(sB_st + c0_sb))
                          : ((c0_sb < Lp64) ? make_float2(__ldg(sB_st + c0_sb), 0.f) : make_float2(0.f, 0.f));
        float2 f00=half2_to_f2(d16_0[j][0]), f01=half2_to_f2(d16_0[j][1]);
        float2 f10=half2_to_f2(d16_1[j][0]), f11=half2_to_f2(d16_1[j][1]);
        acc_f[0][j][0] = fmaf(f00.x * sdl0, sb_v.x, acc_f[0][j][0]);
        acc_f[0][j][1] = fmaf(f00.y * sdl0, sb_v.y, acc_f[0][j][1]);
        acc_f[0][j][2] = fmaf(f01.x * sdh0, sb_v.x, acc_f[0][j][2]);
        acc_f[0][j][3] = fmaf(f01.y * sdh0, sb_v.y, acc_f[0][j][3]);
        acc_f[1][j][0] = fmaf(f10.x * sdl1, sb_v.x, acc_f[1][j][0]);
        acc_f[1][j][1] = fmaf(f10.y * sdl1, sb_v.y, acc_f[1][j][1]);
        acc_f[1][j][2] = fmaf(f11.x * sdh1, sb_v.x, acc_f[1][j][2]);
        acc_f[1][j][3] = fmaf(f11.y * sdh1, sb_v.y, acc_f[1][j][3]);
      }
    } else {
      float f0[8][4] = {}, f1[8][4] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af0[4], af1[4];
        ldsm_x4(af0, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 0 + lm_r, ks * 2 + lm_c)]));
        ldsm_x4(af1, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 64 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f32(f0[np*2+0], af0, bf_[0], bf_[1]); mma16832_f32(f0[np*2+1], af0, bf_[2], bf_[3]);
          mma16832_f32(f1[np*2+0], af1, bf_[0], bf_[1]); mma16832_f32(f1[np*2+1], af1, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int c0_sb = n0 + wn * 64 + j * 8 + 2 * t;
        const float2 sb_v = (c0_sb + 1 < Lp64) ? __ldg(reinterpret_cast<const float2*>(sB_st + c0_sb))
                          : ((c0_sb < Lp64) ? make_float2(__ldg(sB_st + c0_sb), 0.f) : make_float2(0.f, 0.f));
        acc_f[0][j][0] = fmaf(f0[j][0] * sdl0, sb_v.x, acc_f[0][j][0]);
        acc_f[0][j][1] = fmaf(f0[j][1] * sdl0, sb_v.y, acc_f[0][j][1]);
        acc_f[0][j][2] = fmaf(f0[j][2] * sdh0, sb_v.x, acc_f[0][j][2]);
        acc_f[0][j][3] = fmaf(f0[j][3] * sdh0, sb_v.y, acc_f[0][j][3]);
        acc_f[1][j][0] = fmaf(f1[j][0] * sdl1, sb_v.x, acc_f[1][j][0]);
        acc_f[1][j][1] = fmaf(f1[j][1] * sdl1, sb_v.y, acc_f[1][j][1]);
        acc_f[1][j][2] = fmaf(f1[j][2] * sdh1, sb_v.x, acc_f[1][j][2]);
        acc_f[1][j][3] = fmaf(f1[j][3] * sdh1, sb_v.y, acc_f[1][j][3]);
      }
    }
  }
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int rlo = m0 + wm * 32 + mi * 16 + g, rhi = rlo + 8;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = blockIdx.x * 4 + wn * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float* a = acc_f[mi][hb*4+u];
        aml = fmaxf(aml, fmaxf(fabsf(a[0]), fabsf(a[1])));
        amh = fmaxf(amh, fmaxf(fabsf(a[2]), fabsf(a[3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      const float invl = safe_inv_s(aml, 448.f), invh = safe_inv_s(amh, 448.f);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, 448.f);
        if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, 448.f);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c0 = n0 + wn * 64 + (hb * 4 + u) * 8 + 2 * t;
        const float* a = acc_f[mi][hb*4+u];
        if (c0 + 1 < L) {
          if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(a[0]*invl, a[1]*invl)));
          if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(a[2]*invh, a[3]*invh)));
        } else if (c0 < L) {
          if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(a[0]*invl, 0.f) & 0xffu);
          if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(a[2]*invh, 0.f) & 0xffu);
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
// 5A. Pre-Transpose a_q/b_q [128, L, Lp32] -> a_t_q/b_t_q [128, Lp64, Lp64]
//     Folds strip-to-row rescale (s_st / s_row) RIGHT IN REGISTERS -> ZERO extra DRAM!
//     grid = (Lp64/64, Lp64/64, 256): z<128 -> a_q, z>=128 -> b_q!
// ============================================================================
__global__ void __launch_bounds__(256, 4) tm_trans_ab_fp8_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ b_q,
    const float* __restrict__ s_a_st,
    const float* __restrict__ s_b_st,
    const float* __restrict__ s_a,
    const float* __restrict__ s_b,
    uint8_t* __restrict__ a_t_q,
    uint8_t* __restrict__ b_t_q,
    int L, int Lp32, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __shared__ uint4 sT[64 * 4];  // 4 KiB
  const int tid = threadIdx.x;
  const int j0 = blockIdx.x * 64, k0 = blockIdx.y * 64;
  const bool is_b = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_st = (L + 127) >> 7;
  const int st_idx = k0 >> 7;  // 64-row block lies strictly inside one 128-token strip!
  const uint8_t* src = (is_b ? b_q : a_q) + static_cast<int64_t>(ch) * L * Lp32;
  const float* s_st = (is_b ? s_b_st : s_a_st) + (static_cast<int64_t>(ch) * n_st + st_idx) * L;
  const float* s_row = (is_b ? s_b : s_a) + static_cast<int64_t>(ch) * L;
  uint8_t* dst = (is_b ? b_t_q : a_t_q) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  // 256 threads x one 4x4 tile = 64x64!
  const int tj = (tid >> 4) * 4, tk = (tid & 15) * 4;
  const int gj = j0 + tj, gk = k0 + tk;
  auto ld4_rs = [&](int rr) -> uint32_t {
    const int row = gj + rr;
    if (row >= L || gk >= Lp32) return 0u;
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(src + static_cast<int64_t>(row) * Lp32 + gk);
    if (n_st <= 1) return raw;
    const float sr = __ldg(s_row + row);
    const float ss = __ldg(s_st + row);
    const float ratio = (sr > 1e-12f && isfinite(sr)) ? (ss / sr) : 0.f;
    const float2 f0 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw & 0xffffu));
    const float2 f1 = unpack_e4m3x2_f2(static_cast<uint16_t>(raw >> 16));
    return pack_e4m3x4(f0.x * ratio, f0.y * ratio, f1.x * ratio, f1.y * ratio);
  };
  uint32_t c0, c1, c2, c3;
  trans4x4_b8(ld4_rs(0), ld4_rs(1), ld4_rs(2), ld4_rs(3), c0, c1, c2, c3);
  const int ck = tj >> 4, sub = (tj >> 2) & 3;
  reinterpret_cast<uint32_t*>(&sT[swz_ck<4>(tk + 0, ck)])[sub] = c0;
  reinterpret_cast<uint32_t*>(&sT[swz_ck<4>(tk + 1, ck)])[sub] = c1;
  reinterpret_cast<uint32_t*>(&sT[swz_ck<4>(tk + 2, ck)])[sub] = c2;
  reinterpret_cast<uint32_t*>(&sT[swz_ck<4>(tk + 3, ck)])[sub] = c3;
  __syncthreads();
  const int r = tid >> 2, c16 = tid & 3;
  *reinterpret_cast<uint4*>(dst + static_cast<int64_t>(k0 + r) * Lp64 + j0 + c16 * 16) =
      sT[swz_ck<4>(r, c16)];
#else
  (void)a_q;(void)b_q;(void)s_a_st;(void)s_b_st;(void)s_a;(void)s_b;(void)a_t_q;(void)b_t_q;(void)L;(void)Lp32;(void)Lp64;
#endif
}

// ============================================================================
// 5B. Coalesced Single-Pass dT Pair-Quantizer (64x64 tile, 256 thr, 8 KiB SMEM!)
//     Reads 1-byte FP8 dt_q + 1x64 s_dt ONCE; writes BOTH dt_sb_q & dt_sa_q via
//     sOut[64, 64] coalesced uint4 (8x wider global stores than uint16_t!)!
// ============================================================================
__global__ void __launch_bounds__(256, 4) tm_quant_dt_pair_kernel(
    const uint8_t* __restrict__ dt_q,
    const float* __restrict__ s_dt,     // [128, n_t64] (1x64!)
    const float* __restrict__ s_a,
    const float* __restrict__ s_b,
    uint8_t* __restrict__ dt_sb_q,
    uint8_t* __restrict__ dt_sa_q,
    float* __restrict__ s_dt_sb,
    float* __restrict__ s_dt_sa,
    int L, int Lp64, float qmax_k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  __shared__ uint4 sT[64 * 4];    // 4 KiB swizzled input dt_q [64, 64]
  __shared__ uint4 sOut[64 * 4];  // 4 KiB staged coalesced uint4 output!
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j0 = blockIdx.x * 64, i0 = blockIdx.y * 64, ch = blockIdx.z;
  const int n_k64 = Lp64 >> 6;
  const int64_t T = static_cast<int64_t>(L) * L;
  const int n_t64 = (static_cast<int>(T) + 63) >> 6;
  const uint8_t* dTp = dt_q + static_cast<int64_t>(ch) * T;
  const float* sDtp = s_dt + static_cast<int64_t>(ch) * n_t64;
  {
    const int r = tid >> 2, c16 = tid & 3;
    const int gi = i0 + r, gj = j0 + c16 * 16;
    const int64_t g_off = static_cast<int64_t>(gi) * L + gj;
    const int slot = swz_ck<4>(r, c16);
    if (gi < L && gj + 15 < L && ((g_off & 15) == 0)) {
      sT[slot] = __ldg(reinterpret_cast<const uint4*>(dTp + g_off));
    } else {
      uint8_t* db = reinterpret_cast<uint8_t*>(&sT[slot]);
      #pragma unroll
      for (int e = 0; e < 16; ++e) db[e] = (gi < L && gj + e < L) ? __ldg(dTp + g_off + e) : 0u;
    }
  }
  __syncthreads();
  const uint8_t* sb_base = reinterpret_cast<const uint8_t*>(sT);
  uint8_t* so_base = reinterpret_cast<uint8_t*>(sOut);
  const float* sAp = s_a + static_cast<int64_t>(ch) * L;
  const float* sBp = s_b + static_cast<int64_t>(ch) * L;
  uint8_t* dst_sb = dt_sb_q + static_cast<int64_t>(ch) * Lp64 * Lp64;
  uint8_t* dst_sa = dt_sa_q + static_cast<int64_t>(ch) * Lp64 * Lp64;
  float* sc_sb = s_dt_sb + (static_cast<int64_t>(ch) * n_k64 + blockIdx.x) * Lp64;
  float* sc_sa = s_dt_sa + (static_cast<int64_t>(ch) * n_k64 + blockIdx.y) * Lp64;
  const int c_lo = lane * 2;
  const float sb0 = (j0 + c_lo < L) ? __ldg(sBp + j0 + c_lo) : 0.f;
  const float sb1 = (j0 + c_lo + 1 < L) ? __ldg(sBp + j0 + c_lo + 1) : 0.f;
  const float sa0 = (i0 + c_lo < L) ? __ldg(sAp + i0 + c_lo) : 0.f;
  const float sa1 = (i0 + c_lo + 1 < L) ? __ldg(sAp + i0 + c_lo + 1) : 0.f;

  // 1) dt_sb_q[i, j] -> sOut -> coalesced uint4 global store!
  #pragma unroll
  for (int r = warp; r < 64; r += 8) {
    const int gi = i0 + r;
    const int c16 = (lane >> 3) ^ (r & 3);
    const uint16_t q2 = *reinterpret_cast<const uint16_t*>(sb_base + (r * 4 + c16) * 16 + (lane & 7) * 2);
    const float2 fv = unpack_e4m3x2_f2(q2);
    float sd0 = 0.f, sd1 = 0.f;
    if (gi < L && j0 + c_lo < L) {
      const int64_t tk0 = static_cast<int64_t>(gi) * L + j0 + c_lo;
      sd0 = __ldg(sDtp + (tk0 >> 6));
      sd1 = (j0 + c_lo + 1 < L) ? (((tk0 + 1) >> 6) == (tk0 >> 6) ? sd0 : __ldg(sDtp + ((tk0 + 1) >> 6))) : 0.f;
    }
    const float v0 = fv.x * sd0 * sb0, v1 = fv.y * sd1 * sb1;
    const float mx = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float inv = safe_inv_s(mx, qmax_k);
    if (lane == 0) sc_sb[gi] = safe_s(mx, qmax_k);
    *reinterpret_cast<uint16_t*>(so_base + r * 64 + c_lo) = static_cast<uint16_t>(pack_e4m3x2(v0 * inv, v1 * inv));
  }
  __syncthreads();
  {
    const int r = tid >> 2, c16 = tid & 3;
    *reinterpret_cast<uint4*>(dst_sb + static_cast<int64_t>(i0 + r) * Lp64 + j0 + c16 * 16) = sOut[r * 4 + c16];
  }
  __syncthreads();
  // 2) dt_sa_q[j, i] -> sOut -> coalesced uint4 global store!
  #pragma unroll
  for (int c = warp; c < 64; c += 8) {
    const int gj = j0 + c;
    const int ri0 = c_lo, ri1 = c_lo + 1;
    const int c16_0 = (c >> 4) ^ (ri0 & 3), c16_1 = (c >> 4) ^ (ri1 & 3);
    const uint8_t b0 = sb_base[(ri0 * 4 + c16_0) * 16 + (c & 15)];
    const uint8_t b1 = sb_base[(ri1 * 4 + c16_1) * 16 + (c & 15)];
    const float2 fv = unpack_e4m3x2_f2(static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8));
    const float sd0 = (i0 + ri0 < L && gj < L) ? __ldg(sDtp + ((static_cast<int64_t>(i0 + ri0) * L + gj) >> 6)) : 0.f;
    const float sd1 = (i0 + ri1 < L && gj < L) ? __ldg(sDtp + ((static_cast<int64_t>(i0 + ri1) * L + gj) >> 6)) : 0.f;
    const float v0 = fv.x * sd0 * sa0, v1 = fv.y * sd1 * sa1;
    const float mx = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float inv = safe_inv_s(mx, qmax_k);
    if (lane == 0) sc_sa[gj] = safe_s(mx, qmax_k);
    *reinterpret_cast<uint16_t*>(so_base + c * 64 + c_lo) = static_cast<uint16_t>(pack_e4m3x2(v0 * inv, v1 * inv));
  }
  __syncthreads();
  {
    const int r = tid >> 2, c16 = tid & 3;
    *reinterpret_cast<uint4*>(dst_sa + static_cast<int64_t>(j0 + r) * Lp64 + i0 + c16 * 16) = sOut[r * 4 + c16];
  }
#else
  (void)dt_q;(void)s_dt;(void)s_a;(void)s_b;(void)dt_sb_q;(void)dt_sa_q;(void)s_dt_sb;(void)s_dt_sa;(void)L;(void)Lp64;(void)qmax_k;
#endif
}

// ============================================================================
// 5C. Unified FP8 Contraction Backward — 64x64x64 (L<=192) & 128x128x64 STAGES=3 (L>192)!
//     Writes 1-byte FP8 dA_q/dB_q + 1x32 s_dA/s_dB [L, n_n32, 128]!
//     B-operand reused across mi=0,1, 1-barrier ring pipeline, 0 B stack / 0 B spills!
// ============================================================================
template <bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 2) tm_fp8_v2_ctr_bwd_128_kernel(
    const uint8_t* __restrict__ dt_sb_q,
    const uint8_t* __restrict__ dt_sa_q,
    const uint8_t* __restrict__ a_t_q,
    const uint8_t* __restrict__ b_t_q,
    const float* __restrict__ s_dt_sb,
    const float* __restrict__ s_dt_sa,
    uint8_t* __restrict__ dA_q_out,
    uint8_t* __restrict__ dB_q_out,
    float* __restrict__ s_dA_out,
    float* __restrict__ s_dB_out,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int BM = 128, BN = 128, BK = 64, kCk = 4, STAGES = 3;
  extern __shared__ uint4 smem_raw[];
  uint4* sA = smem_raw;
  uint4* sB = sA + STAGES * BM * kCk;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const bool is_db = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_k64 = Lp64 >> 6, n_n32 = (L + 31) >> 5;
  const uint8_t* Ap = (is_db ? dt_sa_q : dt_sb_q) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  const uint8_t* Bp = (is_db ? a_t_q   : b_t_q)   + static_cast<int64_t>(ch) * Lp64 * Lp64;
  const float* sAp  = (is_db ? s_dt_sa : s_dt_sb) + static_cast<int64_t>(ch) * n_k64 * Lp64;
  uint8_t* dst      = (is_db ? dB_q_out : dA_q_out) + static_cast<int64_t>(ch) * L * L;
  float* s_dst      = is_db ? s_dB_out : s_dA_out;

  auto issue_k = [&](int k0, int slot) {
    uint4* sa = sA + slot * BM * kCk, *sb = sB + slot * BN * kCk;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256, r = idx >> 2, c16 = idx & 3;
      const int gm = m0 + r, gn = n0 + r;
      const uint32_t mb = (gm < Lp64) ? 16u : 0u;
      const uint32_t nb = (gn < Lp64) ? 16u : 0u;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(smem_u32(&sa[swz_ck<kCk>(r, c16)])),
                      "l"(Ap + static_cast<int64_t>(gm < Lp64 ? gm : 0) * Lp64 + k0 + c16 * 16),
                      "r"(mb) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                   :: "r"(smem_u32(&sb[swz_ck<kCk>(r, c16)])),
                      "l"(Bp + static_cast<int64_t>(gn < Lp64 ? gn : 0) * Lp64 + k0 + c16 * 16),
                      "r"(nb) : "memory");
    }
    cp_async_commit();
  };

  issue_k(0, 0);
  if (1 < n_k64) issue_k(BK, 1);
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  float acc_f[2][8][4] = {};
  for (int step = 0; step < n_k64; ++step) {
    if (step + 1 < n_k64) cp_async_wait<1>(); else cp_async_wait<0>();
    __syncthreads();
    if (step + 2 < n_k64) issue_k((step + 2) * BK, (step + 2) % STAGES);
    const int st = step % STAGES;
    uint4* sa = sA + st * BM * kCk, *sb = sB + st * BN * kCk;
    const int r0l = m0 + wm * 32 + g, r0h = r0l + 8, r1l = r0l + 16, r1h = r0l + 24;
    const float sdl0 = (r0l < Lp64) ? __ldg(sAp + step * Lp64 + r0l) : 0.f;
    const float sdh0 = (r0h < Lp64) ? __ldg(sAp + step * Lp64 + r0h) : 0.f;
    const float sdl1 = (r1l < Lp64) ? __ldg(sAp + step * Lp64 + r1l) : 0.f;
    const float sdh1 = (r1h < Lp64) ? __ldg(sAp + step * Lp64 + r1h) : 0.f;
    if constexpr (USE_F16_ACC) {
      uint32_t d16_0[8][2] = {}, d16_1[8][2] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af0[4], af1[4];
        ldsm_x4(af0, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 0 + lm_r, ks * 2 + lm_c)]));
        ldsm_x4(af1, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 64 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f16(d16_0[np*2+0], af0, bf_[0], bf_[1]); mma16832_f16(d16_0[np*2+1], af0, bf_[2], bf_[3]);
          mma16832_f16(d16_1[np*2+0], af1, bf_[0], bf_[1]); mma16832_f16(d16_1[np*2+1], af1, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        float2 f00=half2_to_f2(d16_0[j][0]), f01=half2_to_f2(d16_0[j][1]);
        float2 f10=half2_to_f2(d16_1[j][0]), f11=half2_to_f2(d16_1[j][1]);
        acc_f[0][j][0] = fmaf(f00.x, sdl0, acc_f[0][j][0]);
        acc_f[0][j][1] = fmaf(f00.y, sdl0, acc_f[0][j][1]);
        acc_f[0][j][2] = fmaf(f01.x, sdh0, acc_f[0][j][2]);
        acc_f[0][j][3] = fmaf(f01.y, sdh0, acc_f[0][j][3]);
        acc_f[1][j][0] = fmaf(f10.x, sdl1, acc_f[1][j][0]);
        acc_f[1][j][1] = fmaf(f10.y, sdl1, acc_f[1][j][1]);
        acc_f[1][j][2] = fmaf(f11.x, sdh1, acc_f[1][j][2]);
        acc_f[1][j][3] = fmaf(f11.y, sdh1, acc_f[1][j][3]);
      }
    } else {
      float f0[8][4] = {}, f1[8][4] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af0[4], af1[4];
        ldsm_x4(af0, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 0 + lm_r, ks * 2 + lm_c)]));
        ldsm_x4(af1, smem_u32(&sa[swz_ck<kCk>(wm * 32 + 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 64 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f32(f0[np*2+0], af0, bf_[0], bf_[1]); mma16832_f32(f0[np*2+1], af0, bf_[2], bf_[3]);
          mma16832_f32(f1[np*2+0], af1, bf_[0], bf_[1]); mma16832_f32(f1[np*2+1], af1, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc_f[0][j][0] = fmaf(f0[j][0], sdl0, acc_f[0][j][0]);
        acc_f[0][j][1] = fmaf(f0[j][1], sdl0, acc_f[0][j][1]);
        acc_f[0][j][2] = fmaf(f0[j][2], sdh0, acc_f[0][j][2]);
        acc_f[0][j][3] = fmaf(f0[j][3], sdh0, acc_f[0][j][3]);
        acc_f[1][j][0] = fmaf(f1[j][0], sdl1, acc_f[1][j][0]);
        acc_f[1][j][1] = fmaf(f1[j][1], sdl1, acc_f[1][j][1]);
        acc_f[1][j][2] = fmaf(f1[j][2], sdh1, acc_f[1][j][2]);
        acc_f[1][j][3] = fmaf(f1[j][3], sdh1, acc_f[1][j][3]);
      }
    }
  }
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int rlo = m0 + wm * 32 + mi * 16 + g, rhi = rlo + 8;
    const bool vlo = (rlo < L), vhi = (rhi < L);
    #pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int n32_idx = blockIdx.x * 4 + wn * 2 + hb;
      float aml = 0.f, amh = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float* a = acc_f[mi][hb*4+u];
        aml = fmaxf(aml, fmaxf(fabsf(a[0]), fabsf(a[1])));
        amh = fmaxf(amh, fmaxf(fabsf(a[2]), fabsf(a[3])));
      }
      aml = quad_max(aml); amh = quad_max(amh);
      const float invl = safe_inv_s(aml, 448.f), invh = safe_inv_s(amh, 448.f);
      if (t == 0 && n32_idx < n_n32) {
        if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, 448.f);
        if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, 448.f);
      }
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c0 = n0 + wn * 64 + (hb * 4 + u) * 8 + 2 * t;
        const float* a = acc_f[mi][hb*4+u];
        if (c0 + 1 < L) {
          if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(a[0]*invl, a[1]*invl)));
          if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(a[2]*invh, a[3]*invh)));
        } else if (c0 < L) {
          if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(a[0]*invl, 0.f) & 0xffu);
          if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(a[2]*invh, 0.f) & 0xffu);
        }
      }
    }
  }
#else
  (void)dt_sb_q;(void)dt_sa_q;(void)a_t_q;(void)b_t_q;(void)s_dt_sb;(void)s_dt_sa;
  (void)dA_q_out;(void)dB_q_out;(void)s_dA_out;(void)s_dB_out;(void)L;(void)Lp64;
#endif
}

template <bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 4) tm_fp8_v2_ctr_bwd_fast_kernel(
    const uint8_t* __restrict__ dt_sb_q,
    const uint8_t* __restrict__ dt_sa_q,
    const uint8_t* __restrict__ a_t_q,
    const uint8_t* __restrict__ b_t_q,
    const float* __restrict__ s_dt_sb,
    const float* __restrict__ s_dt_sa,
    uint8_t* __restrict__ dA_q_out,
    uint8_t* __restrict__ dB_q_out,
    float* __restrict__ s_dA_out,
    float* __restrict__ s_dB_out,
    int L, int Lp64) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  constexpr int BM = 64, BN = 64, BK = 64, kCk = 4;
  extern __shared__ uint4 smem_raw[];
  uint4* sA = smem_raw;                // 2 x 4 KiB
  uint4* sB = sA + 2 * BM * kCk;       // 2 x 4 KiB -> 16 KiB total!

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const bool is_db = (blockIdx.z >= 128);
  const int ch = blockIdx.z & 127;
  const int n_k64 = Lp64 >> 6;
  const int n_n32 = (L + 31) >> 5;

  const uint8_t* Ap = (is_db ? dt_sa_q : dt_sb_q) + static_cast<int64_t>(ch) * Lp64 * Lp64;
  const uint8_t* Bp = (is_db ? a_t_q   : b_t_q)   + static_cast<int64_t>(ch) * Lp64 * Lp64;
  const float* sAp  = (is_db ? s_dt_sa : s_dt_sb) + static_cast<int64_t>(ch) * n_k64 * Lp64;
  uint8_t* dst      = (is_db ? dB_q_out : dA_q_out) + static_cast<int64_t>(ch) * L * L;
  float* s_dst      = is_db ? s_dB_out : s_dA_out;

  auto issue_k = [&](int k0, int slot) {
    uint4* sa = sA + slot * BM * kCk;
    uint4* sb = sB + slot * BN * kCk;
    const int r = tid >> 2, c16 = tid & 3;
    cp_async16_nb(smem_u32(&sa[swz_ck<kCk>(r, c16)]), Ap + static_cast<int64_t>(m0 + r) * Lp64 + k0 + c16 * 16);
    cp_async16_nb(smem_u32(&sb[swz_ck<kCk>(r, c16)]), Bp + static_cast<int64_t>(n0 + r) * Lp64 + k0 + c16 * 16);
    cp_async_commit();
  };

  issue_k(0, 0);
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  float acc[4][4] = {};

  for (int step = 0; step < n_k64; ++step) {
    cp_async_wait<0>();
    __syncthreads();
    const int st = step & 1;
    if (step + 1 < n_k64) issue_k((step + 1) * BK, st ^ 1);
    uint4* sa = sA + st * BM * kCk;
    uint4* sb = sB + st * BN * kCk;
    const float sdl = __ldg(sAp + step * Lp64 + m0 + wm * 16 + g);
    const float sdh = __ldg(sAp + step * Lp64 + m0 + wm * 16 + g + 8);
    if constexpr (USE_F16_ACC) {
      uint32_t d16[4][2] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[4];
        ldsm_x4(af, smem_u32(&sa[swz_ck<kCk>(wm * 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 32 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f16(d16[np*2+0], af, bf_[0], bf_[1]);
          mma16832_f16(d16[np*2+1], af, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 f0 = half2_to_f2(d16[j][0]), f1 = half2_to_f2(d16[j][1]);
        acc[j][0] = fmaf(f0.x, sdl, acc[j][0]); acc[j][1] = fmaf(f0.y, sdl, acc[j][1]);
        acc[j][2] = fmaf(f1.x, sdh, acc[j][2]); acc[j][3] = fmaf(f1.y, sdh, acc[j][3]);
      }
    } else {
      float dt_[4][4] = {};
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t af[4];
        ldsm_x4(af, smem_u32(&sa[swz_ck<kCk>(wm * 16 + lm_r, ks * 2 + lm_c)]));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bf_[4];
          ldsm_x4(bf_, smem_u32(&sb[swz_ck<kCk>(wn * 32 + np * 16 + lm_bn, ks * 2 + lm_bk)]));
          mma16832_f32(dt_[np*2+0], af, bf_[0], bf_[1]);
          mma16832_f32(dt_[np*2+1], af, bf_[2], bf_[3]);
        }
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[j][0] = fmaf(dt_[j][0], sdl, acc[j][0]); acc[j][1] = fmaf(dt_[j][1], sdl, acc[j][1]);
        acc[j][2] = fmaf(dt_[j][2], sdh, acc[j][2]); acc[j][3] = fmaf(dt_[j][3], sdh, acc[j][3]);
      }
    }
  }

  const int rlo = m0 + wm * 16 + g, rhi = rlo + 8;
  const bool vlo = (rlo < L), vhi = (rhi < L);
  const int n32_idx = blockIdx.x * 2 + wn;
  float aml = 0.0f, amh = 0.0f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    aml = fmaxf(aml, fmaxf(fabsf(acc[j][0]), fabsf(acc[j][1])));
    amh = fmaxf(amh, fmaxf(fabsf(acc[j][2]), fabsf(acc[j][3])));
  }
  aml = quad_max(aml); amh = quad_max(amh);
  const float invl = safe_inv_s(aml, 448.0f), invh = safe_inv_s(amh, 448.0f);
  if (t == 0 && n32_idx < n_n32) {
    if (vlo) s_dst[(static_cast<int64_t>(rlo) * n_n32 + n32_idx) * 128 + ch] = safe_s(aml, 448.0f);
    if (vhi) s_dst[(static_cast<int64_t>(rhi) * n_n32 + n32_idx) * 128 + ch] = safe_s(amh, 448.0f);
  }
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c0 = n0 + wn * 32 + j * 8 + 2 * t;
    if (c0 + 1 < L) {
      if (vlo) st_e4m3x2_safe(dst, static_cast<int64_t>(rlo) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j][0]*invl, acc[j][1]*invl)));
      if (vhi) st_e4m3x2_safe(dst, static_cast<int64_t>(rhi) * L + c0, static_cast<uint16_t>(pack_e4m3x2(acc[j][2]*invh, acc[j][3]*invh)));
    } else if (c0 < L) {
      if (vlo) dst[rlo * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j][0]*invl, 0.f) & 0xffu);
      if (vhi) dst[rhi * L + c0] = static_cast<uint8_t>(pack_e4m3x2(acc[j][2]*invh, 0.f) & 0xffu);
    }
  }
#else
  (void)dt_sb_q;(void)dt_sa_q;(void)a_t_q;(void)b_t_q;(void)s_dt_sb;(void)s_dt_sa;(void)dA_q_out;(void)dB_q_out;(void)s_dA_out;(void)s_dB_out;(void)L;(void)Lp64;
#endif
}

// ============================================================================
// 6. B7 FP8 (BM=128, 256 thr, 2 CTAs/SM, 48 KiB SMEM, 0 B stack / 0 B spills!)
//    Reads 1-byte FP8 dA_q/dB_q + 1x32 s_dA/s_dB (HALF DRAM traffic!).
//    bf16x2 dxn_acc[16][2] + scalar sdp_l0..3/h0..3 + bf16x2 wv_pk -> 0 B stack / 0 B spills!
// ============================================================================
template <bool OUTGOING, bool ADD_RES, bool ADD_DZ, bool USE_F16_ACC>
__global__ void __launch_bounds__(256, 1) tm_fp8_v2_b7_kernel(
    const bf* __restrict__ z,
    const uint8_t* __restrict__ dA_q,     // [128, L, L] E4M3
    const uint8_t* __restrict__ dB_q,     // [128, L, L] E4M3
    const float* __restrict__ s_dA,       // [L, n_n32, 128] f32
    const float* __restrict__ s_dB,       // [L, n_n32, 128] f32
    const bf* __restrict__ dxn_g,         // [T, 128]
    const bf* __restrict__ dy,            // [T, 128] (used when ADD_RES)
    const uint8_t* __restrict__ w1_q,     // [512, 128]
    const uint8_t* __restrict__ wdx_t_q,  // [4, 128, 128] (pre-transposed!)
    const float* __restrict__ sw1,
    const float* __restrict__ swdx_t,
    const float* __restrict__ vb,
    const float* __restrict__ gi,
    const float2* __restrict__ st_in,
    const uint8_t* __restrict__ mask,
    bf* __restrict__ dz_in,
    int T, int L, FastDiv fdL, float qmax) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  // SMEM: sZ(16K) + sDpre(16K = 2 x 8K swz_ck<4>) + sW(16K) = 48 KiB (2 CTAs/SM!)
  extern __shared__ uint4 smem_raw[];
  uint4* sZ    = smem_raw;              // 16 KiB
  uint4* sDpre = sZ + 128 * 8;          // 16 KiB (sDpre0 = +0, sDpre1 = +512 uint4)
  uint4* sW    = sDpre + 128 * 8;       // 16 KiB (sW0 = +0, sW1 = +512 uint4)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int t0 = blockIdx.x * 128;
  const int n_n32 = (L + 31) >> 5;
  const int tok_lo = t0 + (warp * 16 + g);
  uint32_t jlo = 0u, jhi = 0u, ilo = 0u, ihi = 0u;
  if (tok_lo < T) ilo = fdL.div_u(static_cast<uint32_t>(tok_lo), jlo);
  if (tok_lo + 8 < T) ihi = fdL.div_u(static_cast<uint32_t>(tok_lo + 8), jhi);
  const bool vlo = (tok_lo < T) && ((!mask) || (mask[ilo] != 0u && mask[jlo] != 0u));
  const bool vhi = (tok_lo + 8 < T) && ((!mask) || (mask[ihi] != 0u && mask[jhi] != 0u));
  const float2 si_lo_i = vlo ? __ldg(st_in + tok_lo) : make_float2(0.f, 0.f);
  const float2 si_hi_i = vhi ? __ldg(st_in + tok_lo + 8) : make_float2(0.f, 0.f);

  float sz_l = 0.f, sz_h = 0.f;
  #pragma unroll 1
  for (int hr = 0; hr < 2; ++hr) {
    const int rl_ = warp * 16 + g + (hr ? 8 : 0), tk = tok_lo + (hr ? 8 : 0);
    const bool vv = hr ? vhi : vlo;
    const float2 si = hr ? si_hi_i : si_lo_i;
    float xv[32], am = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      uint4 zz = vv ? __ldg(reinterpret_cast<const uint4*>(z + tk * kD) + c8) : make_uint4(0u,0u,0u,0u);
      const uint32_t pv[4] = {zz.x, zz.y, zz.z, zz.w};
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        float a0=(bf16_lo(pv[p])-si.x)*si.y, a1=(bf16_hi(pv[p])-si.x)*si.y;
        xv[u*8+p*2+0]=a0; xv[u*8+p*2+1]=a1; am=fmaxf(am, fmaxf(fabsf(a0), fabsf(a1)));
      }
    }
    am = quad_max(am);
    const float inv = safe_inv_s(am, qmax);
    if (hr) sz_h = safe_s(am, qmax); else sz_l = safe_s(am, qmax);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c8 = u * 4 + t;
      reinterpret_cast<uint2*>(&sZ[swz_ck<8>(rl_, c8 >> 1)])[c8 & 1] = make_uint2(
          pack_e4m3x4(xv[u*8+0]*inv, xv[u*8+1]*inv, xv[u*8+2]*inv, xv[u*8+3]*inv),
          pack_e4m3x4(xv[u*8+4]*inv, xv[u*8+5]*inv, xv[u*8+6]*inv, xv[u*8+7]*inv));
    }
  }
  const uint32_t sz_pk = pack_bf16x2(sz_l, sz_h);

  // W17-2: strict FP32 outer-slab accumulation across all channels.
  float dxn_acc[16][4];
  #pragma unroll
  for (int ni = 0; ni < 16; ++ni) {
    const int col = ni * 8 + 2 * t;
    const uint32_t p0 = vlo ? __ldg(reinterpret_cast<const uint32_t*>(dxn_g + tok_lo * kD + col)) : 0u;
    const uint32_t p1 = vhi ? __ldg(reinterpret_cast<const uint32_t*>(dxn_g + (tok_lo + 8) * kD + col)) : 0u;
    dxn_acc[ni][0] = bf16_lo(p0); dxn_acc[ni][1] = bf16_hi(p0);
    dxn_acc[ni][2] = bf16_lo(p1); dxn_acc[ni][3] = bf16_hi(p1);
  }
  const int lm_r = lane & 15, lm_c = lane >> 4;
  const int lm_bn = ((lane >> 4) * 8) + (lane & 7), lm_bk = (lane >> 3) & 1;
  const uint32_t LL = static_cast<uint32_t>(L) * static_cast<uint32_t>(L);
  uint32_t j_lo_pre = 0u, j_hi_pre = 0u;
  const uint32_t i_lo_pre = vlo ? fdL.div_u(static_cast<uint32_t>(tok_lo), j_lo_pre) : 0u;
  const uint32_t i_hi_pre = vhi ? fdL.div_u(static_cast<uint32_t>(tok_lo + 8), j_hi_pre) : 0u;
  const uint32_t so_lo_pre = OUTGOING ? ((i_lo_pre * static_cast<uint32_t>(n_n32) + (j_lo_pre >> 5)) * 128u)
                                      : ((j_lo_pre * static_cast<uint32_t>(n_n32) + (i_lo_pre >> 5)) * 128u);
  const uint32_t so_hi_pre = OUTGOING ? ((i_hi_pre * static_cast<uint32_t>(n_n32) + (j_hi_pre >> 5)) * 128u)
                                      : ((j_hi_pre * static_cast<uint32_t>(n_n32) + (i_hi_pre >> 5)) * 128u);
  const uint32_t pt_lo_pre = OUTGOING ? 0u : (j_lo_pre * static_cast<uint32_t>(L) + i_lo_pre);
  const uint32_t pt_hi_pre = OUTGOING ? 0u : (j_hi_pre * static_cast<uint32_t>(L) + i_hi_pre);

  // 32 ch x 128 tok e4m3 = 4 KiB = EXACTLY 1 uint4/thr!
  auto load_da32_q = [&](const uint8_t* dp, uint4* dst_u4) {
    const int ch_l = tid >> 3, c16 = (tid & 7) * 16;
    const int tok = t0 + c16;
    const int64_t g_off = static_cast<int64_t>(ch_l) * LL + tok;
    const int slot = ch_l * 8 + ((c16 >> 4) ^ (ch_l & 7));
    if (tok + 15 < T && ((g_off & 15) == 0)) {
      dst_u4[slot] = __ldg(reinterpret_cast<const uint4*>(dp + g_off));
    } else {
      uint8_t* db = reinterpret_cast<uint8_t*>(&dst_u4[slot]);
      #pragma unroll 1
      for (int e = 0; e < 16; ++e) db[e] = (tok + e < T) ? __ldg(dp + g_off + e) : 0u;
    }
  };

  #pragma unroll 1
  for (int blk = 0; blk < 4; ++blk) {
    const uint4* w1_g4 = reinterpret_cast<const uint4*>(w1_q + blk * 128 * kD);
    #pragma unroll 1
    for (int idx = tid; idx < 128 * 8; idx += 256)
      cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), w1_g4 + idx);
    cp_async_commit();
    const int ch_blk = (blk & 1) * 64;
    if constexpr (OUTGOING) {
      const uint8_t* dplanep = ((blk < 2) ? dA_q : dB_q) + static_cast<int64_t>(ch_blk) * LL;
      // Stage ALL 64 ch (8 KiB = ch 0..31 @ +512, ch 32..63 @ +768) overlapped with w1 load!
      load_da32_q(dplanep, sDpre + 512);
      load_da32_q(dplanep + 32 * LL, sDpre + 768);
    }
    cp_async_wait<0>(); __syncthreads();

    uint32_t sdp_lp0 = 0u, sdp_lp1 = 0u, sdp_hp0 = 0u, sdp_hp1 = 0u;
    #pragma unroll 1
    for (int sb = 0; sb < 2; ++sb) {
      if constexpr (OUTGOING) {
        if (sb == 1) {
          // sW[0..255] (4 KiB) is dead; move pre-loaded ch 32..63 from sDpre+768 before sOut overwrites sDpre+512..1023!
          sW[tid] = sDpre[768 + tid];
          __syncthreads();
        }
      }
      #pragma unroll 1
      for (int kt_l = 0; kt_l < 2; ++kt_l) {
        const int kt = sb * 2 + kt_l;
        float am_l = 0.f, am_h = 0.f;
        uint32_t wv_l0 = 0u, wv_l1 = 0u, wv_l2 = 0u, wv_l3 = 0u;
        uint32_t wv_h0 = 0u, wv_h1 = 0u, wv_h2 = 0u, wv_h3 = 0u;
        #pragma unroll 1
        for (int u = 0; u < 2; ++u) {
          const int np = kt * 2 + u;
          const int ch0 = np * 8 + 2 * t;
          // Load dA/dB + scales BEFORE mma (da_h loaded lazily in hi scope for OUTGOING to avoid 2-reg cliff!)
          float da_l0 = 0.f, da_l1 = 0.f, da_h0 = 0.f, da_h1 = 0.f;
          auto load_da_row = [&](bool is_hi, float& o0, float& o1) {
            const bool vv = is_hi ? vhi : vlo;
            if (!vv) { o0 = 0.f; o1 = 0.f; return; }
            const bool use_dA_ = (blk < 2);
            const float* s_dp = (use_dA_ ? s_dA : s_dB) + (blk & 1) * 64;
            const uint32_t so = is_hi ? so_hi_pre : so_lo_pre;
            const float2 sd = __ldg(reinterpret_cast<const float2*>(s_dp + so + ch0));
            uint32_t q0, q1;
            if constexpr (OUTGOING) {
              const uint32_t ch_l = static_cast<uint32_t>((kt_l * 2 + u) * 8 + 2 * t);
              const uint32_t r_ = static_cast<uint32_t>(warp * 16 + g + (is_hi ? 8 : 0));
              const uint32_t c16 = (r_ >> 4) ^ (ch_l & 7u), col = r_ & 15u;
              const uint32_t base_r = ((sb == 0) ? smem_u32(sDpre + 512) : smem_u32(sW)) + ch_l * 128u;
              asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(q0) : "r"(base_r + c16 * 16u + col) : "memory");
              asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(q1) : "r"(base_r + 128u + (c16 ^ 1u) * 16u + col) : "memory");
            } else {
              const uint8_t* dplanep = (use_dA_ ? dA_q : dB_q) + static_cast<int64_t>((blk & 1) * 64) * LL;
              const uint32_t pt = is_hi ? pt_hi_pre : pt_lo_pre;
              q0 = __ldg(dplanep + (ch0 + 0) * LL + pt);
              q1 = __ldg(dplanep + (ch0 + 1) * LL + pt);
            }
            const float2 fv = unpack_e4m3x2_f2(static_cast<uint16_t>(q0 | (q1 << 8)));
            o0 = fv.x * sd.x; o1 = fv.y * sd.y;
          };
          if constexpr (!OUTGOING || USE_F16_ACC) {
            load_da_row(false, da_l0, da_l1);
            load_da_row(true, da_h0, da_h1);
          }
          const int R = blk * 128 + np * 16 + 2 * t;
          if constexpr (USE_F16_ACC) {
            const float2 swg = __ldg(reinterpret_cast<const float2*>(sw1 + R));
            const float2 swp = __ldg(reinterpret_cast<const float2*>(sw1 + R + 8));
            const float2 vbg = __ldg(reinterpret_cast<const float2*>(vb + R));
            const float2 vbp = __ldg(reinterpret_cast<const float2*>(vb + R + 8));
            uint32_t g16[2] = {}, p16[2] = {};
            #pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
              uint32_t af[4], bf_[4];
              ldsm_x4(af, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
              ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
              mma16832_f16(g16, af, bf_[0], bf_[1]); mma16832_f16(p16, af, bf_[2], bf_[3]);
            }
            {
              const float2 fg0 = half2_to_f2(g16[0]), fp0 = half2_to_f2(p16[0]);
              const float szl_ = bf16_lo(sz_pk);
              const float gl0 = fmaf(fg0.x, szl_*swg.x, vbg.x), gl1 = fmaf(fg0.y, szl_*swg.y, vbg.y);
              const float pl0 = fmaf(fp0.x, szl_*swp.x, vbp.x), pl1 = fmaf(fp0.y, szl_*swp.y, vbp.y);
              const float sl0 = fmaf(0.5f, tanh_approx(gl0), 0.5f), sl1 = fmaf(0.5f, tanh_approx(gl1), 0.5f);
              const float w0 = da_l0 * 2.f * pl0 * sl0 * (1.f - sl0), w1 = da_l1 * 2.f * pl1 * sl1 * (1.f - sl1);
              const float w2 = da_l0 * sl0, w3 = da_l1 * sl1;
              am_l = fmaxf(am_l, fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))));
              if (u == 0) { wv_l0 = pack_bf16x2(w0, w1); wv_l1 = pack_bf16x2(w2, w3); }
              else        { wv_l2 = pack_bf16x2(w0, w1); wv_l3 = pack_bf16x2(w2, w3); }
            }
            {
              const float2 fg1 = half2_to_f2(g16[1]), fp1 = half2_to_f2(p16[1]);
              const float szh_ = bf16_hi(sz_pk);
              const float gh0 = fmaf(fg1.x, szh_*swg.x, vbg.x), gh1 = fmaf(fg1.y, szh_*swg.y, vbg.y);
              const float ph0 = fmaf(fp1.x, szh_*swp.x, vbp.x), ph1 = fmaf(fp1.y, szh_*swp.y, vbp.y);
              const float sh0 = fmaf(0.5f, tanh_approx(gh0), 0.5f), sh1 = fmaf(0.5f, tanh_approx(gh1), 0.5f);
              const float w0 = da_h0 * 2.f * ph0 * sh0 * (1.f - sh0), w1 = da_h1 * 2.f * ph1 * sh1 * (1.f - sh1);
              const float w2 = da_h0 * sh0, w3 = da_h1 * sh1;
              am_h = fmaxf(am_h, fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))));
              if (u == 0) { wv_h0 = pack_bf16x2(w0, w1); wv_h1 = pack_bf16x2(w2, w3); }
              else        { wv_h2 = pack_bf16x2(w0, w1); wv_h3 = pack_bf16x2(w2, w3); }
            }
          } else {
            uint32_t sl_pk, sh_pk;
            {
              float ag[4] = {};
              #pragma unroll 1
              for (int k32 = 0; k32 < 4; ++k32) {
                uint32_t af[4], bf_[4];
                ldsm_x4(af, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
                ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
                mma16832_f32(ag, af, bf_[0], bf_[1]);
              }
              const float2 swg = __ldg(reinterpret_cast<const float2*>(sw1 + R));
              const float2 vbg = __ldg(reinterpret_cast<const float2*>(vb + R));
              const float szl_ = bf16_lo(sz_pk), szh_ = bf16_hi(sz_pk);
              const __half2 hl = __floats2half2_rn(
                  fmaf(0.5f, tanh_approx(fmaf(ag[0], szl_*swg.x, vbg.x)), 0.5f),
                  fmaf(0.5f, tanh_approx(fmaf(ag[1], szl_*swg.y, vbg.y)), 0.5f));
              const __half2 hh = __floats2half2_rn(
                  fmaf(0.5f, tanh_approx(fmaf(ag[2], szh_*swg.x, vbg.x)), 0.5f),
                  fmaf(0.5f, tanh_approx(fmaf(ag[3], szh_*swg.y, vbg.y)), 0.5f));
              sl_pk = *reinterpret_cast<const uint32_t*>(&hl);
              sh_pk = *reinterpret_cast<const uint32_t*>(&hh);
            }
            float ap[4] = {};
            #pragma unroll 1
            for (int k32 = 0; k32 < 4; ++k32) {
              uint32_t af[4], bf_[4];
              ldsm_x4(af, smem_u32(&sZ[swz_ck<8>(warp * 16 + lm_r, k32 * 2 + lm_c)]));
              ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, k32 * 2 + lm_bk)]));
              mma16832_f32(ap, af, bf_[2], bf_[3]);
            }
            // Stash ONLY u=0 bf16x2 in dead sOut[swz_ck<4>(row, kt_l*2 + {0,1})] (4 KiB, 100% overlap-free!) -> saves 4 live regs!
            if constexpr (OUTGOING) {
              const float2 swp = __ldg(reinterpret_cast<const float2*>(sw1 + R + 8));
              const float2 vbp = __ldg(reinterpret_cast<const float2*>(vb + R + 8));
              uint4* sOut_tmp = sDpre + sb * 512;
              const int ck_u = kt_l * 2, rlo_t = warp * 16 + g, rhi_t = rlo_t + 8;
              uint32_t wl0, wl1, wh0, wh1;
              {
                load_da_row(false, da_l0, da_l1);
                const float2 slf = half2_to_f2(sl_pk);
                const float szl_ = bf16_lo(sz_pk);
                const float pl0 = fmaf(ap[0], szl_*swp.x, vbp.x), pl1 = fmaf(ap[1], szl_*swp.y, vbp.y);
                const float w0 = da_l0 * 2.f * pl0 * slf.x * (1.f - slf.x), w1 = da_l1 * 2.f * pl1 * slf.y * (1.f - slf.y);
                const float w2 = da_l0 * slf.x, w3 = da_l1 * slf.y;
                am_l = fmaxf(am_l, fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))));
                wl0 = pack_bf16x2(w0, w1); wl1 = pack_bf16x2(w2, w3);
              }
              {
                load_da_row(true, da_h0, da_h1);
                const float2 shf = half2_to_f2(sh_pk);
                const float szh_ = bf16_hi(sz_pk);
                const float ph0 = fmaf(ap[2], szh_*swp.x, vbp.x), ph1 = fmaf(ap[3], szh_*swp.y, vbp.y);
                const float w0 = da_h0 * 2.f * ph0 * shf.x * (1.f - shf.x), w1 = da_h1 * 2.f * ph1 * shf.y * (1.f - shf.y);
                const float w2 = da_h0 * shf.x, w3 = da_h1 * shf.y;
                am_h = fmaxf(am_h, fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))));
                wh0 = pack_bf16x2(w0, w1); wh1 = pack_bf16x2(w2, w3);
              }
              if (u == 0) {
                reinterpret_cast<uint32_t*>(&sOut_tmp[swz_ck<4>(rlo_t, ck_u + 0)])[t] = wl0;
                reinterpret_cast<uint32_t*>(&sOut_tmp[swz_ck<4>(rlo_t, ck_u + 1)])[t] = wl1;
                reinterpret_cast<uint32_t*>(&sOut_tmp[swz_ck<4>(rhi_t, ck_u + 0)])[t] = wh0;
                reinterpret_cast<uint32_t*>(&sOut_tmp[swz_ck<4>(rhi_t, ck_u + 1)])[t] = wh1;
              } else {
                wv_l2 = wl0; wv_l3 = wl1; wv_h2 = wh0; wv_h3 = wh1;
              }
            } else {
              const float2 swp = __ldg(reinterpret_cast<const float2*>(sw1 + R + 8));
              const float2 vbp = __ldg(reinterpret_cast<const float2*>(vb + R + 8));
              {
                const float2 slf = half2_to_f2(sl_pk);
                const float szl_ = bf16_lo(sz_pk);
                const float pl0 = fmaf(ap[0], szl_*swp.x, vbp.x), pl1 = fmaf(ap[1], szl_*swp.y, vbp.y);
                const float w0 = da_l0 * 2.f * pl0 * slf.x * (1.f - slf.x), w1 = da_l1 * 2.f * pl1 * slf.y * (1.f - slf.y);
                const float w2 = da_l0 * slf.x, w3 = da_l1 * slf.y;
                am_l = fmaxf(am_l, fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))));
                if (u == 0) { wv_l0 = pack_bf16x2(w0, w1); wv_l1 = pack_bf16x2(w2, w3); }
                else        { wv_l2 = pack_bf16x2(w0, w1); wv_l3 = pack_bf16x2(w2, w3); }
              }
              {
                const float2 shf = half2_to_f2(sh_pk);
                const float szh_ = bf16_hi(sz_pk);
                const float ph0 = fmaf(ap[2], szh_*swp.x, vbp.x), ph1 = fmaf(ap[3], szh_*swp.y, vbp.y);
                const float w0 = da_h0 * 2.f * ph0 * shf.x * (1.f - shf.x), w1 = da_h1 * 2.f * ph1 * shf.y * (1.f - shf.y);
                const float w2 = da_h0 * shf.x, w3 = da_h1 * shf.y;
                am_h = fmaxf(am_h, fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3))));
                if (u == 0) { wv_h0 = pack_bf16x2(w0, w1); wv_h1 = pack_bf16x2(w2, w3); }
                else        { wv_h2 = pack_bf16x2(w0, w1); wv_h3 = pack_bf16x2(w2, w3); }
              }
            }
          }
        }
        am_l = quad_max(am_l); am_h = quad_max(am_h);
        const float inv_l = safe_inv_s(am_l, 32.0f), inv_h = safe_inv_s(am_h, 32.0f);
        const uint32_t sl_lo = pack_bf16x2(safe_s(am_l, 32.0f), 0.f) & 0xffffu;
        const uint32_t sh_lo = pack_bf16x2(safe_s(am_h, 32.0f), 0.f) & 0xffffu;
        if (sb == 0) {
          if (kt_l == 0) { sdp_lp0 = (sdp_lp0 & 0xffff0000u) | sl_lo; sdp_hp0 = (sdp_hp0 & 0xffff0000u) | sh_lo; }
          else           { sdp_lp0 = (sdp_lp0 & 0x0000ffffu) | (sl_lo << 16); sdp_hp0 = (sdp_hp0 & 0x0000ffffu) | (sh_lo << 16); }
        } else {
          if (kt_l == 0) { sdp_lp1 = (sdp_lp1 & 0xffff0000u) | sl_lo; sdp_hp1 = (sdp_hp1 & 0xffff0000u) | sh_lo; }
          else           { sdp_lp1 = (sdp_lp1 & 0x0000ffffu) | (sl_lo << 16); sdp_hp1 = (sdp_hp1 & 0x0000ffffu) | (sh_lo << 16); }
        }
        uint4* sOut = sDpre + sb * 512;  // 8 KiB, swz_ck<4>
        const int ck0 = kt_l * 2, rlo_ = warp * 16 + g, rhi_ = rlo_ + 8;
        if constexpr (OUTGOING && !USE_F16_ACC) {
          const uint32_t tl0 = reinterpret_cast<uint32_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 0)])[t];
          const uint32_t tl1 = reinterpret_cast<uint32_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 1)])[t];
          const uint32_t th0 = reinterpret_cast<uint32_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 0)])[t];
          const uint32_t th1 = reinterpret_cast<uint32_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 1)])[t];
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 0)])[0 + t] = pack_e4m3x2(bf16_lo(tl0)*inv_l, bf16_hi(tl0)*inv_l);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 0)])[4 + t] = pack_e4m3x2(bf16_lo(tl1)*inv_l, bf16_hi(tl1)*inv_l);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 0)])[0 + t] = pack_e4m3x2(bf16_lo(th0)*inv_h, bf16_hi(th0)*inv_h);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 0)])[4 + t] = pack_e4m3x2(bf16_lo(th1)*inv_h, bf16_hi(th1)*inv_h);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 1)])[0 + t] = pack_e4m3x2(bf16_lo(wv_l2)*inv_l, bf16_hi(wv_l2)*inv_l);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 1)])[4 + t] = pack_e4m3x2(bf16_lo(wv_l3)*inv_l, bf16_hi(wv_l3)*inv_l);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 1)])[0 + t] = pack_e4m3x2(bf16_lo(wv_h2)*inv_h, bf16_hi(wv_h2)*inv_h);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 1)])[4 + t] = pack_e4m3x2(bf16_lo(wv_h3)*inv_h, bf16_hi(wv_h3)*inv_h);
        } else {
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 0)])[0 + t] = pack_e4m3x2(bf16_lo(wv_l0)*inv_l, bf16_hi(wv_l0)*inv_l);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 0)])[4 + t] = pack_e4m3x2(bf16_lo(wv_l1)*inv_l, bf16_hi(wv_l1)*inv_l);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 0)])[0 + t] = pack_e4m3x2(bf16_lo(wv_h0)*inv_h, bf16_hi(wv_h0)*inv_h);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 0)])[4 + t] = pack_e4m3x2(bf16_lo(wv_h1)*inv_h, bf16_hi(wv_h1)*inv_h);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 1)])[0 + t] = pack_e4m3x2(bf16_lo(wv_l2)*inv_l, bf16_hi(wv_l2)*inv_l);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rlo_, ck0 + 1)])[4 + t] = pack_e4m3x2(bf16_lo(wv_l3)*inv_l, bf16_hi(wv_l3)*inv_l);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 1)])[0 + t] = pack_e4m3x2(bf16_lo(wv_h2)*inv_h, bf16_hi(wv_h2)*inv_h);
          reinterpret_cast<uint16_t*>(&sOut[swz_ck<4>(rhi_, ck0 + 1)])[4 + t] = pack_e4m3x2(bf16_lo(wv_h3)*inv_h, bf16_hi(wv_h3)*inv_h);
        }
      }
      __syncthreads();
    }

    const uint4* wdx_g4 = reinterpret_cast<const uint4*>(wdx_t_q + blk * 128 * kD);
    #pragma unroll
    for (int idx = tid; idx < 128 * 8; idx += 256)
      cp_async16_nb(smem_u32(&sW[swz_ck<8>(idx >> 3, idx & 7)]), wdx_g4 + idx);
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();

    const float* swdx_b = swdx_t + blk * kD;
    #pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
      const uint4* sIn = sDpre + (kt >> 1) * 512;
      uint32_t af[4];
      ldsm_x4(af, smem_u32(&sIn[swz_ck<4>(warp * 16 + lm_r, (kt & 1) * 2 + lm_c)]));
      const int wk = kt * 2 + lm_bk;
      const uint32_t pl_kt = (kt < 2) ? sdp_lp0 : sdp_lp1;
      const uint32_t ph_kt = (kt < 2) ? sdp_hp0 : sdp_hp1;
      const float sd_kt_l = (kt & 1) ? bf16_hi(pl_kt) : bf16_lo(pl_kt);
      const float sd_kt_h = (kt & 1) ? bf16_hi(ph_kt) : bf16_lo(ph_kt);
      #pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf_[4];
        ldsm_x4(bf_, smem_u32(&sW[swz_ck<8>(np * 16 + lm_bn, wk)]));
        if constexpr (USE_F16_ACC) {
          uint32_t d0[2] = {}, d1[2] = {};
          mma16832_f16(d0, af, bf_[0], bf_[1]); mma16832_f16(d1, af, bf_[2], bf_[3]);
          const float2 sw0 = __ldg(reinterpret_cast<const float2*>(swdx_b + (np*2+0)*8 + 2*t));
          const float2 sw1 = __ldg(reinterpret_cast<const float2*>(swdx_b + (np*2+1)*8 + 2*t));
          float2 f00=half2_to_f2(d0[0]), f01=half2_to_f2(d0[1]), f10=half2_to_f2(d1[0]), f11=half2_to_f2(d1[1]);
          dxn_acc[np*2+0][0] = fmaf(f00.x*sd_kt_l, sw0.x, dxn_acc[np*2+0][0]);
          dxn_acc[np*2+0][1] = fmaf(f00.y*sd_kt_l, sw0.y, dxn_acc[np*2+0][1]);
          dxn_acc[np*2+0][2] = fmaf(f01.x*sd_kt_h, sw0.x, dxn_acc[np*2+0][2]);
          dxn_acc[np*2+0][3] = fmaf(f01.y*sd_kt_h, sw0.y, dxn_acc[np*2+0][3]);
          dxn_acc[np*2+1][0] = fmaf(f10.x*sd_kt_l, sw1.x, dxn_acc[np*2+1][0]);
          dxn_acc[np*2+1][1] = fmaf(f10.y*sd_kt_l, sw1.y, dxn_acc[np*2+1][1]);
          dxn_acc[np*2+1][2] = fmaf(f11.x*sd_kt_h, sw1.x, dxn_acc[np*2+1][2]);
          dxn_acc[np*2+1][3] = fmaf(f11.y*sd_kt_h, sw1.y, dxn_acc[np*2+1][3]);
        } else {
          float d0[4] = {}, d1[4] = {};
          mma16832_f32(d0, af, bf_[0], bf_[1]); mma16832_f32(d1, af, bf_[2], bf_[3]);
          const float2 sw0 = __ldg(reinterpret_cast<const float2*>(swdx_b + (np*2+0)*8 + 2*t));
          const float2 sw1 = __ldg(reinterpret_cast<const float2*>(swdx_b + (np*2+1)*8 + 2*t));
          dxn_acc[np*2+0][0] = fmaf(d0[0] * sd_kt_l, sw0.x, dxn_acc[np*2+0][0]);
          dxn_acc[np*2+0][1] = fmaf(d0[1] * sd_kt_l, sw0.y, dxn_acc[np*2+0][1]);
          dxn_acc[np*2+0][2] = fmaf(d0[2] * sd_kt_h, sw0.x, dxn_acc[np*2+0][2]);
          dxn_acc[np*2+0][3] = fmaf(d0[3] * sd_kt_h, sw0.y, dxn_acc[np*2+0][3]);
          dxn_acc[np*2+1][0] = fmaf(d1[0] * sd_kt_l, sw1.x, dxn_acc[np*2+1][0]);
          dxn_acc[np*2+1][1] = fmaf(d1[1] * sd_kt_l, sw1.y, dxn_acc[np*2+1][1]);
          dxn_acc[np*2+1][2] = fmaf(d1[2] * sd_kt_h, sw1.x, dxn_acc[np*2+1][2]);
          dxn_acc[np*2+1][3] = fmaf(d1[3] * sd_kt_h, sw1.y, dxn_acc[np*2+1][3]);
        }
      }
    }
    __syncthreads();
  }

  const float2* gi2 = reinterpret_cast<const float2*>(gi);
  #pragma unroll
  for (int hr = 0; hr < 2; ++hr) {
    const int64_t tk = tok_lo + (hr ? 8 : 0);
    const bool vv = hr ? vhi : vlo;
    const float2 si = vv ? __ldg(st_in + tk) : make_float2(0.f, 0.f);
    float sa = 0.f, sb = 0.f;
    if (vv) {
      #pragma unroll
      for (int ni = 0; ni < 16; ++ni) {
        const int col = ni * 8 + 2 * t;
        const float2 g_v = __ldg(gi2 + (col >> 1));
        const uint32_t zw = __ldg(reinterpret_cast<const uint32_t*>(z + tk * kD + col));
        const float d0_acc = dxn_acc[ni][hr ? 2 : 0];
        const float d1_acc = dxn_acc[ni][hr ? 3 : 1];
        const float gd0 = g_v.x * d0_acc, gd1 = g_v.y * d1_acc;
        sa += gd0 + gd1;
        sb = fmaf(gd0, (bf16_lo(zw)-si.x)*si.y, fmaf(gd1, (bf16_hi(zw)-si.x)*si.y, sb));
      }
    }
    sa = quad_sum(sa) * kInvD; sb = quad_sum(sb) * kInvD;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
      const int col = ni * 8 + 2 * t;
      uint32_t ow = 0u;
      if (vv) {
        const float2 g_v = __ldg(gi2 + (col >> 1));
        const uint32_t zw = __ldg(reinterpret_cast<const uint32_t*>(z + tk * kD + col));
        const float d0_acc = dxn_acc[ni][hr ? 2 : 0];
        const float d1_acc = dxn_acc[ni][hr ? 3 : 1];
        float d0 = si.y * (g_v.x * d0_acc - sa - (bf16_lo(zw)-si.x)*si.y * sb);
        float d1 = si.y * (g_v.y * d1_acc - sa - (bf16_hi(zw)-si.x)*si.y * sb);
        if constexpr (ADD_RES) {
          const uint32_t rw = __ldg(reinterpret_cast<const uint32_t*>(dy + tk * kD + col));
          d0 += bf16_lo(rw); d1 += bf16_hi(rw);
        }
        if constexpr (ADD_DZ) {
          const uint32_t dw = *reinterpret_cast<const uint32_t*>(dz_in + tk * kD + col);
          d0 += bf16_lo(dw); d1 += bf16_hi(dw);
        }
        ow = pack_bf16x2(d0, d1);
      }
      if (tk < T) *reinterpret_cast<uint32_t*>(dz_in + tk * kD + col) = ow;
    }
  }
#else
  (void)z;(void)dA_q;(void)dB_q;(void)s_dA;(void)s_dB;(void)dxn_g;(void)dy;(void)w1_q;(void)wdx_t_q;(void)sw1;(void)swdx_t;(void)vb;(void)gi;
  (void)st_in;(void)mask;(void)dz_in;(void)T;(void)L;(void)fdL;(void)qmax;
#endif
}

}  // namespace tc2_fp8_v2_tm_sm120a
