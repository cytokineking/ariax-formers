// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Standalone CUDA kernels for 32x128 block-sparse AtomWindowAttention:
//   - atom_window_pair_bias_proj_kernel: fused LN/RMSNorm(z_atom) @ W_b^T (+ b)
//   - atom_window_attn_32x128_fwd_kernel<B_PER_CTA>: 1-pass Tensor-Core
//     mma.sync.m16n8k16 kernel with shared 8 KiB sBias[32, 128] reused across
//     4 or 8 diffusion samples in 32 KiB static SMEM (zero HBM score materialization,
//     ping-pong cp.async K/V prefetch, ex2.approx.ftz.f32 online softmax, fused sigmoid(G))
//   - atom_window_attn_32x128_b1_fwd_kernel: 4-warp split-K Tensor-Core fast path
//     for B == 1 (all 4 warps active, 34.5 KiB static SMEM)
//   - atom_window_attn_32x128_scalar_kernel: portable D <= 64 / non-aligned fallback
//
// Invariants:
//   - Multi-arch clean (sm_80/86/89/90a/120a) with __CUDA_ARCH__ >= 800 PTX guards
//   - Zero spills (__launch_bounds__(128, 2)), static SMEM <= 48 KiB
//   - 100% capture-safe (CMDBUF=1): zero alloc/free/sync/getenv

#include "atom_window_attn.cuh"
#include "../../engine/pairformer_engine.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

inline constexpr float kAwLog2e = 1.4426950408889634074f;
inline constexpr uint32_t kAwD32 = 32u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
inline constexpr float kAwLn2 = 0.6931471805599453094f;
#endif

__device__ __forceinline__ float aw_bf16_to_f32(bf v) {
#if defined(__CUDA_ARCH__)
  return __bfloat162float(v);
#else
  uint32_t bits = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&v)) << 16;
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

__device__ __forceinline__ bf aw_f32_to_bf16(float v) {
#if defined(__CUDA_ARCH__)
  return __float2bfloat16_rn(v);
#else
  uint32_t bits = 0;
  __builtin_memcpy(&bits, &v, sizeof(bits));
  uint16_t h = static_cast<uint16_t>(bits >> 16);
  bf out{};
  __builtin_memcpy(&out, &h, sizeof(out));
  return out;
#endif
}

__device__ __forceinline__ float aw_bf16_lo(uint32_t v) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(v << 16);
#else
  uint32_t bits = v << 16;
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

__device__ __forceinline__ float aw_bf16_hi(uint32_t v) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(v & 0xffff0000u);
#else
  uint32_t bits = v & 0xffff0000u;
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

__device__ __forceinline__ float aw_exp2_approx(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ float aw_sigmoid_f32(float x) {
#if defined(__CUDA_ARCH__)
  return 1.0f / (1.0f + __expf(-x));
#else
  return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ uint32_t aw_pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
#else
  bf blo = aw_f32_to_bf16(lo);
  bf bhi = aw_f32_to_bf16(hi);
  uint16_t ulo = 0, uhi = 0;
  __builtin_memcpy(&ulo, &blo, 2);
  __builtin_memcpy(&uhi, &bhi, 2);
  return static_cast<uint32_t>(ulo) | (static_cast<uint32_t>(uhi) << 16);
#endif
}

__device__ __forceinline__ float aw_warp_sum(float v) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
#endif
  return v;
}

__device__ __forceinline__ float aw_shfl_max4(float v) {
#if defined(__CUDA_ARCH__)
  const uint32_t m = 0xfu << (threadIdx.x & 28u);
  v = fmaxf(v, __shfl_xor_sync(m, v, 1));
  v = fmaxf(v, __shfl_xor_sync(m, v, 2));
#endif
  return v;
}

__device__ __forceinline__ float aw_shfl_sum4(float v) {
#if defined(__CUDA_ARCH__)
  const uint32_t m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
#endif
  return v;
}

__device__ __forceinline__ int32_t aw_resolve_q_start(
    uint32_t w, const int32_t* __restrict__ q_window_start) {
  return q_window_start ? q_window_start[w] : static_cast<int32_t>(w * kAtomWinQ);
}

__device__ __forceinline__ int32_t aw_resolve_k_start(
    uint32_t w, uint32_t N_atoms, uint8_t clamp_k_window,
    const int32_t* __restrict__ k_window_start) {
  if (k_window_start) return k_window_start[w];
  int32_t s = static_cast<int32_t>(w * kAtomWinQ) - static_cast<int32_t>(kAtomWinDefaultOffset);
  if (clamp_k_window) {
    const int32_t max_start =
        (N_atoms > kAtomWinK) ? static_cast<int32_t>(N_atoms - kAtomWinK) : 0;
    if (s < 0) s = 0;
    if (s > max_start) s = max_start;
  }
  return s;
}

// 4-chunk XOR swizzle for D=32 (row = 64 B = 4 x uint4).
__device__ __forceinline__ uint32_t aw_swz4(uint32_t row, uint32_t c8) {
  return row * 4u + (c8 ^ (row & 3u));
}

// 32-bank conflict-free XOR swizzle for sBias[32, 128] BF16 stored as [32, 64] uint32_t.
// For uint4 chunks (c_u4 in 0..15): c_u4 ^ (row & 7) keeps 16B alignment AND makes
// groupID 0..7 x tid_in_grp 0..3 a bijection onto all 32 banks!
__device__ __forceinline__ uint32_t aw_bias_u4_idx(uint32_t row, uint32_t c_u4) {
  return row * 16u + (c_u4 ^ (row & 7u));
}

__device__ __forceinline__ uint32_t aw_bias_u32_idx(uint32_t row, uint32_t c_u32) {
  return row * 64u + (c_u32 ^ ((row & 7u) << 2));
}

// 32-bank conflict-free XOR swizzle for [32, 32] BF16 bias slice ([32, 16] uint32 / [32, 4] uint4).
__device__ __forceinline__ uint32_t aw_bias32_u4_idx(uint32_t row, uint32_t c_u4) {
  return row * 4u + (c_u4 ^ ((row >> 1) & 3u));
}

__device__ __forceinline__ uint32_t aw_bias32_u32_idx(uint32_t row, uint32_t c_u32) {
  return row * 16u + (c_u32 ^ (((row >> 1) & 3u) << 2));
}

struct alignas(8) AwF32x2 {
  float x;
  float y;
};

__device__ __forceinline__ float aw_neg_inf() {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(0xFF800000u);
#else
  return -INFINITY;
#endif
}

// Pure-bit OCP FP8 E4M3FN encode/decode (zero <cuda_fp8.h> dependency).
__device__ __forceinline__ float aw_e4m3fn_to_f32(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  if (exp == 0u) {
    const float v = static_cast<float>(man) * (1.0f / 512.0f);
    return (sign != 0u) ? -v : v;
  }
  if (exp == 15u && man == 7u) return 0.0f;
  const uint32_t bits = sign | ((exp + 120u) << 23) | (man << 20);
#if defined(__CUDA_ARCH__)
  return __uint_as_float(bits);
#else
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

// Exact lossless E4M3FN -> BF16 raw bits (pure integer ops; every finite E4M3FN value is exact in BF16!).
__device__ __forceinline__ uint16_t aw_e4m3fn_to_bf16_bits(uint8_t b) {
  const uint16_t sign16 = static_cast<uint16_t>(b & 0x80u) << 8;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  if (exp == 0u) {
    if (man == 0u) return sign16;
    uint32_t e = 121u;
    uint32_t m = man;
    while ((m & 8u) == 0u) {
      m <<= 1;
      e -= 1u;
    }
    return static_cast<uint16_t>(sign16 | (e << 7) | ((m & 7u) << 4));
  }
  if (exp == 15u && man == 7u) return 0u;
  return static_cast<uint16_t>(sign16 | ((exp + 120u) << 7) | (man << 4));
}

__device__ __forceinline__ uint8_t aw_f32_to_e4m3fn(float x) {
#if defined(__CUDA_ARCH__)
  if (!isfinite(x)) return 0u;
#else
  if (!__builtin_isfinite(x)) return 0u;
#endif
  const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  const float ax = fabsf(x);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < (1.0f / 1024.0f)) return sign;
  if (ax < (1.0f / 64.0f)) {
#if defined(__CUDA_ARCH__)
    const uint32_t iq = static_cast<uint32_t>(rintf(ax * 512.0f));
#else
    const uint32_t iq = static_cast<uint32_t>(__builtin_rintf(ax * 512.0f));
#endif
    if (iq >= 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | iq);
  }
  uint32_t bits = 0u;
#if defined(__CUDA_ARCH__)
  bits = __float_as_uint(ax);
#else
  __builtin_memcpy(&bits, &ax, sizeof(bits));
#endif
  uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  const uint32_t lsb = (mant >> 20) & 1u;
  uint32_t man3 = mant >> 20;
  if ((mant & 0x80000u) && ((mant & 0x7FFFFu) != 0u || lsb != 0u)) {
    man3 += 1u;
    if (man3 == 8u) {
      man3 = 0u;
      exp += 1u;
    }
  }
  const int e4 = static_cast<int>(exp) - 120;
  if (e4 > 15 || (e4 == 15 && man3 >= 6u)) return static_cast<uint8_t>(sign | 0x7Eu);
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | man3);
}

__device__ __forceinline__ void aw_atomic_max_nonneg_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__)
  if (isfinite(val) && val > 0.0f) {
    atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val));
  }
#else
  (void)addr;
  (void)val;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ uint32_t aw_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void aw_cp_async_16b_z(
    uint32_t dst_smem, const void* src_gmem, bool pred) {
  const uint32_t sz = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst_smem), "l"(src_gmem), "r"(sz) : "memory");
}

__device__ __forceinline__ void aw_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int WAIT_N>
__device__ __forceinline__ void aw_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(WAIT_N) : "memory");
}

__device__ __forceinline__ void aw_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void aw_ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void aw_mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Compute 16x32 scores S = Q[16, 32] @ K[32, 32]^T * scale_log2e using mma.sync.m16n8k16.
__device__ __forceinline__ void aw_warp_qk_16x32(
    float (&s)[4][4],
    const uint4* sQ_b,
    const uint4* sK_b,
    uint32_t q_row0,
    uint32_t lane,
    float scale_log2e) {
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
  const uint32_t bt_n = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t bt_k8 = (lane >> 3) & 1u;

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
  }

#pragma unroll
  for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
    uint32_t af[4];
    aw_ldmatrix_x4(af, aw_smem_u32(&sQ_b[aw_swz4(q_row0 + lm_r, k16 * 2u + lm_c8)]));
    const uint32_t kc8 = k16 * 2u + bt_k8;
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bp[4];
      aw_ldmatrix_x4(bp, aw_smem_u32(&sK_b[aw_swz4(static_cast<uint32_t>(np) * 16u + bt_n, kc8)]));
      aw_mma_m16n8k16(s[np * 2 + 0], af, bp[0], bp[1]);
      aw_mma_m16n8k16(s[np * 2 + 1], af, bp[2], bp[3]);
    }
  }

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    s[nt][0] *= scale_log2e;
    s[nt][1] *= scale_log2e;
    s[nt][2] *= scale_log2e;
    s[nt][3] *= scale_log2e;
  }
}

// Compute online softmax over S[16, 32] with shared sBias[32, 128] (log2 scaled),
// rescale O[16, 32] in-place, and pack BF16 probabilities directly into P_frag[2][4].
__device__ __forceinline__ void aw_warp_softmax_16x32(
    float (&s)[4][4],
    uint32_t (&p_frag)[2][4],
    float (&o)[4][4],
    float& m0, float& l0,
    float& m1, float& l1,
    const uint32_t* sBias_u32,
    uint32_t q_row0,
    uint32_t kt,
    uint32_t k_valid_bits,
    uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = q_row0 + gid;
  const uint32_t r1 = q_row0 + gid + 8u;

  float rm0 = -FLT_MAX;
  float rm1 = -FLT_MAX;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t k_loc = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const uint32_t c_u32 = kt * 16u + static_cast<uint32_t>(nt) * 4u + tid4;
    const uint32_t b0_p = sBias_u32[aw_bias_u32_idx(r0, c_u32)];
    const uint32_t b1_p = sBias_u32[aw_bias_u32_idx(r1, c_u32)];
    const bool v0 = ((k_valid_bits >> (k_loc + 0u)) & 1u) != 0u;
    const bool v1 = ((k_valid_bits >> (k_loc + 1u)) & 1u) != 0u;

    s[nt][0] = v0 ? (s[nt][0] + aw_bf16_lo(b0_p) * kAwLog2e) : -FLT_MAX;
    s[nt][1] = v1 ? (s[nt][1] + aw_bf16_hi(b0_p) * kAwLog2e) : -FLT_MAX;
    s[nt][2] = v0 ? (s[nt][2] + aw_bf16_lo(b1_p) * kAwLog2e) : -FLT_MAX;
    s[nt][3] = v1 ? (s[nt][3] + aw_bf16_hi(b1_p) * kAwLog2e) : -FLT_MAX;

    rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
    rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
  }
  rm0 = aw_shfl_max4(rm0);
  rm1 = aw_shfl_max4(rm1);

  const float mn0 = fmaxf(m0, rm0);
  const float mn1 = fmaxf(m1, rm1);
  const bool live0 = (mn0 > -0.5f * FLT_MAX);
  const bool live1 = (mn1 > -0.5f * FLT_MAX);
  const float a0 = (live0 && l0 > 0.0f) ? aw_exp2_approx(m0 - mn0) : 0.0f;
  const float a1 = (live1 && l1 > 0.0f) ? aw_exp2_approx(m1 - mn1) : 0.0f;
  if (live0) m0 = mn0;
  if (live1) m1 = mn1;

#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    o[dt][0] *= a0; o[dt][1] *= a0;
    o[dt][2] *= a1; o[dt][3] *= a1;
  }

  float ls0 = 0.0f;
  float ls1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t k_loc = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const bool v0 = ((k_valid_bits >> (k_loc + 0u)) & 1u) != 0u;
    const bool v1 = ((k_valid_bits >> (k_loc + 1u)) & 1u) != 0u;
    const float p0 = (live0 && v0) ? aw_exp2_approx(s[nt][0] - m0) : 0.0f;
    const float p1 = (live0 && v1) ? aw_exp2_approx(s[nt][1] - m0) : 0.0f;
    const float p2 = (live1 && v0) ? aw_exp2_approx(s[nt][2] - m1) : 0.0f;
    const float p3 = (live1 && v1) ? aw_exp2_approx(s[nt][3] - m1) : 0.0f;
    ls0 += p0 + p1;
    ls1 += p2 + p3;
    s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
  }
  l0 = l0 * a0 + aw_shfl_sum4(ls0);
  l1 = l1 * a1 + aw_shfl_sum4(ls1);

#pragma unroll
  for (int k16 = 0; k16 < 2; ++k16) {
    const int n0 = k16 * 2 + 0;
    const int n1 = k16 * 2 + 1;
    p_frag[k16][0] = aw_pack_bf16x2(s[n0][0], s[n0][1]);
    p_frag[k16][1] = aw_pack_bf16x2(s[n0][2], s[n0][3]);
    p_frag[k16][2] = aw_pack_bf16x2(s[n1][0], s[n1][1]);
    p_frag[k16][3] = aw_pack_bf16x2(s[n1][2], s[n1][3]);
  }
}

// Compute O[16, 32] += P[16, 32] @ V[32, 32] using ldmatrix.x4.trans + mma.sync.m16n8k16.
__device__ __forceinline__ void aw_warp_pv_16x32(
    float (&o)[4][4],
    const uint32_t (&p_frag)[2][4],
    const uint4* sV_b,
    uint32_t lane) {
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
#pragma unroll
  for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bp[4];
      aw_ldmatrix_x4_trans(
          bp, aw_smem_u32(&sV_b[aw_swz4(k16 * 16u + lm_r, static_cast<uint32_t>(np) * 2u + lm_c8)]));
      aw_mma_m16n8k16(o[np * 2 + 0], p_frag[k16], bp[0], bp[1]);
      aw_mma_m16n8k16(o[np * 2 + 1], p_frag[k16], bp[2], bp[3]);
    }
  }
}

// Warp-cooperative 16B cp.async load of a [32, 32] BF16 tile (128 uint4 chunks = 4 chunks/lane).
__device__ __forceinline__ void aw_cp_async_tile_32x32(
    uint4* dst_s,
    const bf* g_base,
    int32_t row_start,
    uint32_t N_atoms,
    uint64_t row_stride,
    uint32_t h_off,
    const uint8_t* atom_mask,
    bool apply_mask,
    uint32_t lane) {
#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t idx = it * 32u + lane;
    const uint32_t r = idx >> 2;
    const uint32_t c8 = idx & 3u;
    const int32_t g_row = row_start + static_cast<int32_t>(r);
    bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    if (valid && apply_mask && atom_mask) {
      valid = (atom_mask[g_row] != 0u);
    }
    const bf* src = valid ? (g_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                          : g_base;
    aw_cp_async_16b_z(aw_smem_u32(&dst_s[aw_swz4(r, c8)]), src, valid);
  }
}

// Warp-cooperative load of a [32, 32] tile from packed E4M3FN uint8_t buffer,
// decoding E4M3 -> exact BF16 in registers (zero rounding loss!).
__device__ __forceinline__ void aw_decode_e4m3_tile_32x32(
    uint4* dst_s,
    const uint8_t* g_base,
    int32_t row_start,
    uint32_t N_atoms,
    uint64_t row_stride,
    uint32_t h_off,
    const uint8_t* atom_mask,
    bool apply_mask,
    uint32_t lane) {
#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t idx = it * 32u + lane;
    const uint32_t r = idx >> 2;
    const uint32_t c8 = idx & 3u;
    const int32_t g_row = row_start + static_cast<int32_t>(r);
    bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    if (valid && apply_mask && atom_mask) valid = (atom_mask[g_row] != 0u);
    uint4 packed = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
      const uint8_t* src = g_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u;
      const uint16_t b0 = aw_e4m3fn_to_bf16_bits(src[0]);
      const uint16_t b1 = aw_e4m3fn_to_bf16_bits(src[1]);
      const uint16_t b2 = aw_e4m3fn_to_bf16_bits(src[2]);
      const uint16_t b3 = aw_e4m3fn_to_bf16_bits(src[3]);
      const uint16_t b4 = aw_e4m3fn_to_bf16_bits(src[4]);
      const uint16_t b5 = aw_e4m3fn_to_bf16_bits(src[5]);
      const uint16_t b6 = aw_e4m3fn_to_bf16_bits(src[6]);
      const uint16_t b7 = aw_e4m3fn_to_bf16_bits(src[7]);
      packed.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
      packed.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
      packed.z = static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16);
      packed.w = static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16);
    }
    dst_s[aw_swz4(r, c8)] = packed;
  }
}

// Softmax over S[16, 32] with a [32, 32] BF16 bias slice (aw_bias32_u32_idx).
__device__ __forceinline__ void aw_warp_softmax_16x32_slice(
    float (&s)[4][4],
    uint32_t (&p_frag)[2][4],
    float (&o)[4][4],
    float& m0, float& l0,
    float& m1, float& l1,
    const uint32_t* sBias32_u32,
    uint32_t q_row0,
    uint32_t k_valid_bits,
    uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = q_row0 + gid;
  const uint32_t r1 = q_row0 + gid + 8u;

  float rm0 = -FLT_MAX;
  float rm1 = -FLT_MAX;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t k_loc = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const uint32_t c_u32 = static_cast<uint32_t>(nt) * 4u + tid4;
    const uint32_t b0_p = sBias32_u32[aw_bias32_u32_idx(r0, c_u32)];
    const uint32_t b1_p = sBias32_u32[aw_bias32_u32_idx(r1, c_u32)];
    const bool v0 = ((k_valid_bits >> (k_loc + 0u)) & 1u) != 0u;
    const bool v1 = ((k_valid_bits >> (k_loc + 1u)) & 1u) != 0u;

    s[nt][0] = v0 ? (s[nt][0] + aw_bf16_lo(b0_p) * kAwLog2e) : -FLT_MAX;
    s[nt][1] = v1 ? (s[nt][1] + aw_bf16_hi(b0_p) * kAwLog2e) : -FLT_MAX;
    s[nt][2] = v0 ? (s[nt][2] + aw_bf16_lo(b1_p) * kAwLog2e) : -FLT_MAX;
    s[nt][3] = v1 ? (s[nt][3] + aw_bf16_hi(b1_p) * kAwLog2e) : -FLT_MAX;

    rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
    rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
  }
  rm0 = aw_shfl_max4(rm0);
  rm1 = aw_shfl_max4(rm1);

  const float mn0 = fmaxf(m0, rm0);
  const float mn1 = fmaxf(m1, rm1);
  const bool live0 = (mn0 > -0.5f * FLT_MAX);
  const bool live1 = (mn1 > -0.5f * FLT_MAX);
  const float a0 = (live0 && l0 > 0.0f) ? aw_exp2_approx(m0 - mn0) : 0.0f;
  const float a1 = (live1 && l1 > 0.0f) ? aw_exp2_approx(m1 - mn1) : 0.0f;
  if (live0) m0 = mn0;
  if (live1) m1 = mn1;

#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    o[dt][0] *= a0; o[dt][1] *= a0;
    o[dt][2] *= a1; o[dt][3] *= a1;
  }

  float ls0 = 0.0f;
  float ls1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t k_loc = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const bool v0 = ((k_valid_bits >> (k_loc + 0u)) & 1u) != 0u;
    const bool v1 = ((k_valid_bits >> (k_loc + 1u)) & 1u) != 0u;
    const float p0 = (live0 && v0) ? aw_exp2_approx(s[nt][0] - m0) : 0.0f;
    const float p1 = (live0 && v1) ? aw_exp2_approx(s[nt][1] - m0) : 0.0f;
    const float p2 = (live1 && v0) ? aw_exp2_approx(s[nt][2] - m1) : 0.0f;
    const float p3 = (live1 && v1) ? aw_exp2_approx(s[nt][3] - m1) : 0.0f;
    ls0 += p0 + p1;
    ls1 += p2 + p3;
    s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
  }
  l0 = l0 * a0 + aw_shfl_sum4(ls0);
  l1 = l1 * a1 + aw_shfl_sum4(ls1);

#pragma unroll
  for (int k16 = 0; k16 < 2; ++k16) {
    const int n0 = k16 * 2 + 0;
    const int n1 = k16 * 2 + 1;
    p_frag[k16][0] = aw_pack_bf16x2(s[n0][0], s[n0][1]);
    p_frag[k16][1] = aw_pack_bf16x2(s[n0][2], s[n0][3]);
    p_frag[k16][2] = aw_pack_bf16x2(s[n1][0], s[n1][1]);
    p_frag[k16][3] = aw_pack_bf16x2(s[n1][2], s[n1][3]);
  }
}

#endif  // __CUDA_ARCH__ >= 800

// ---------------------------------------------------------------------------
// Kernel 1: Fused atom-pair bias projection
//   bias[W, H, 32, 128] = Norm(z_atom[W, 32, 128, C_atompair]) @ W_b[H, C_atompair]^T (+ b)
// Grid: (W, 32), Block: 128 threads (4 warps, each warp handles 32 keys sequentially).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) atom_window_pair_bias_proj_kernel(
    const bf* __restrict__ z_atom,      // [W, 32, 128, C_ap]
    const float* __restrict__ ln_s,     // [C_ap] (nullable)
    const float* __restrict__ ln_b,     // [C_ap] (nullable)
    const bf* __restrict__ w_b,         // [H, C_ap]
    const float* __restrict__ bias_b,   // [H] (nullable)
    bf* __restrict__ bias_out,          // [W, H, 32, 128]
    uint32_t W, uint32_t H, uint32_t C_ap,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps_z) {
  // Up to 16 KiB dynamic? Keep static <= 8 KiB for H_tile=8, C_ap<=128 (or direct __ldg if C_ap>128).
  __shared__ float s_w[4][128];   // 2 KiB tile of 4 heads x up to 128 channels.
  __shared__ bf s_out[4][128];    // 1 KiB coalesced output staging for 4 heads x 128 keys.

  const uint32_t w = blockIdx.x;
  const uint32_t q = blockIdx.y;
  if (w >= W || q >= kAtomWinQ) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t row_base = (static_cast<uint64_t>(w) * kAtomWinQ + q) * kAtomWinK;
  const float inv_c = 1.0f / static_cast<float>(C_ap);
  const bool cache_w = (C_ap <= 128u);

  for (uint32_t h0 = 0u; h0 < H; h0 += 4u) {
    const uint32_t nh = (H - h0 < 4u) ? (H - h0) : 4u;
    if (cache_w) {
      for (uint32_t idx = tid; idx < nh * C_ap; idx += 128u) {
        const uint32_t dh = idx / C_ap;
        const uint32_t c = idx - dh * C_ap;
        s_w[dh][c] = aw_bf16_to_f32(w_b[static_cast<uint64_t>(h0 + dh) * C_ap + c]);
      }
      __syncthreads();
    }

    // Each warp computes 32 keys (one key per iteration across all 32 lanes).
    for (uint32_t kt = 0u; kt < 32u; ++kt) {
      const uint32_t k = wid * 32u + kt;
      const bf* zr = z_atom + (row_base + k) * C_ap;

      float mean = 0.0f;
      float rstd = 1.0f;
      if (norm_kind != AFM_PF_NORM_IDENTITY) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (uint32_t c = lane; c < C_ap; c += 32u) {
          const float v = aw_bf16_to_f32(zr[c]);
          sum += v;
          sum_sq = fmaf(v, v, sum_sq);
        }
        const float tot_s = (norm_kind == AFM_PF_NORM_LN) ? aw_warp_sum(sum) : 0.0f;
        const float tot_sq = aw_warp_sum(sum_sq);
        mean = (norm_kind == AFM_PF_NORM_LN) ? (tot_s * inv_c) : 0.0f;
        const float var = (norm_kind == AFM_PF_NORM_LN)
                              ? fmaxf(tot_sq * inv_c - mean * mean, 0.0f)
                              : (tot_sq * inv_c);
        rstd = rsqrtf(var + eps_z);
      }

      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t c = lane; c < C_ap; c += 32u) {
        float zn = aw_bf16_to_f32(zr[c]);
        if (norm_kind != AFM_PF_NORM_IDENTITY) {
          zn = (zn - mean) * rstd;
          if (has_scale && ln_s) zn *= ln_s[c];
          if (has_offset && ln_b) zn += ln_b[c];
        }
        if (cache_w) {
#pragma unroll
          for (uint32_t dh = 0u; dh < 4u; ++dh) {
            if (dh < nh) acc[dh] = fmaf(zn, s_w[dh][c], acc[dh]);
          }
        } else {
#pragma unroll
          for (uint32_t dh = 0u; dh < 4u; ++dh) {
            if (dh < nh) {
              acc[dh] = fmaf(zn, aw_bf16_to_f32(w_b[static_cast<uint64_t>(h0 + dh) * C_ap + c]), acc[dh]);
            }
          }
        }
      }

      for (uint32_t dh = 0u; dh < nh; ++dh) {
        const float dot = aw_warp_sum(acc[dh]) + (bias_b ? bias_b[h0 + dh] : 0.0f);
        if (lane == 0u) s_out[dh][k] = aw_f32_to_bf16(dot);
      }
    }
    __syncthreads();

    // Coalesced write of [nh, 128] keys to bias_out[w, h0+dh, q, 0..127].
    for (uint32_t dh = 0u; dh < nh; ++dh) {
      bf* dst = bias_out +
                ((static_cast<uint64_t>(w) * H + (h0 + dh)) * kAtomWinQ + q) * kAtomWinK;
      dst[tid] = s_out[dh][tid];
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: 1-Pass Tensor-Core 32x128 AtomWindowAttention (B >= 2)
//   One CTA owns (w, h, b_group) covering up to B_PER_CTA samples (4 or 8,
//   processed in waves of 4 warps = 1 warp/sample).
//   Shared sBias[32, 128] (8 KiB) loaded ONCE and reused across ALL samples!
//   Static SMEM = exactly 32 KiB (8 bias + 8 Q + 8 K + 8 V) <= 48 KiB.
// ---------------------------------------------------------------------------
template <uint32_t B_PER_CTA>
__global__ void __launch_bounds__(128, 2) atom_window_attn_32x128_fwd_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const bf* __restrict__ atom_pair_bias,  // [W, H, 32, 128]
    const int32_t* __restrict__ q_window_start,
    const int32_t* __restrict__ k_window_start,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ out_base,              // [B, N_atoms, H*32]
    float* __restrict__ lse_out,            // optional [B, H, N_atoms]
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H,
    uint64_t row_stride, uint8_t clamp_k_window, float scale_log2e) {
  static_assert(B_PER_CTA == 4u || B_PER_CTA == 8u, "B_PER_CTA must be 4 or 8");
  struct alignas(16) SmemB4 {
    uint32_t sBias[32u * 64u];  // 8,192 B (32 x 128 BF16, bank-conflict-free swizzled)
    uint4 sQ[4u][32u * 4u];     // 8,192 B (4 samples x [32, 32] BF16)
    uint4 sK[4u][32u * 4u];     // 8,192 B (4 samples x [32, 32] BF16)
    uint4 sV[4u][32u * 4u];     // 8,192 B (4 samples x [32, 32] BF16)
  };
  static_assert(sizeof(SmemB4) == kAtomWinSmemBytesB4, "SmemB4 must be 32 KiB");
  static_assert(sizeof(SmemB4) <= 49152u, "SmemB4 exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemB4 smem;

  const uint32_t w = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * B_PER_CTA;
  if (w >= W || h >= H || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t h_off = h * kAwD32;
  const uint32_t HD = H * kAwD32;

  const int32_t q_start = aw_resolve_q_start(w, q_window_start);
  const int32_t k_start = aw_resolve_k_start(w, N_atoms, clamp_k_window, k_window_start);

  // Load shared atom_pair_bias[w, h, 32, 128] ONCE into swizzled sBias (8 KiB) via 16B cp.async!
  const bf* bias_g = atom_pair_bias + (static_cast<uint64_t>(w) * H + h) * (kAtomWinQ * kAtomWinK);
  uint4* sBias_u4 = reinterpret_cast<uint4*>(smem.sBias);
#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t idx = it * 128u + tid;  // 512 uint4 total = 8 KiB
    const uint32_t br = idx >> 4;          // 0..31
    const uint32_t bc4 = idx & 15u;        // 0..15
    aw_cp_async_16b_z(aw_smem_u32(&sBias_u4[aw_bias_u4_idx(br, bc4)]), bias_g + idx * 8u, true);
  }
  aw_cp_async_commit();

  // Precompute 128-key validity bitmask in 4 registers per lane (zero SMEM).
  uint32_t k_valid_bits[4];
#pragma unroll
  for (uint32_t kt = 0u; kt < 4u; ++kt) {
    const int32_t k_idx = k_start + static_cast<int32_t>(kt * 32u + lane);
    bool vk = (k_idx >= 0) && (static_cast<uint32_t>(k_idx) < N_atoms);
    if (vk && atom_mask) vk = (atom_mask[k_idx] != 0u);
    k_valid_bits[kt] = __ballot_sync(0xffffffffu, vk);
  }

  aw_cp_async_wait<0>();
  __syncthreads();

  constexpr uint32_t kNumWaves = B_PER_CTA / 4u;
#pragma unroll
  for (uint32_t wv = 0u; wv < kNumWaves; ++wv) {
    const uint32_t b = b_grp0 + wv * 4u + wid;
    const bool b_active = (b < B);

    if (b_active) {
      const uint64_t b_elem_off = static_cast<uint64_t>(b) * N_atoms * row_stride;
      const bf* qb = q_base + b_elem_off;
      const bf* kb = k_base + b_elem_off;
      const bf* vb = v_base + b_elem_off;

      // Prologue: load Q[32, 32] and K[kt=0, 32, 32] for this warp's sample.
      aw_cp_async_tile_32x32(smem.sQ[wid], qb, q_start, N_atoms, row_stride, h_off, nullptr, false, lane);
      aw_cp_async_commit();
      aw_cp_async_tile_32x32(smem.sK[wid], kb, k_start, N_atoms, row_stride, h_off, atom_mask, true, lane);
      aw_cp_async_commit();
      aw_cp_async_wait<0>();
      __syncwarp();

      float o0[4][4] = {};
      float o1[4][4] = {};
      float m00 = -FLT_MAX, l00 = 0.0f, m01 = -FLT_MAX, l01 = 0.0f;
      float m10 = -FLT_MAX, l10 = 0.0f, m11 = -FLT_MAX, l11 = 0.0f;

#pragma unroll 1
      for (uint32_t kt = 0u; kt < 4u; ++kt) {
        const int32_t k_tile_start = k_start + static_cast<int32_t>(kt * 32u);

        // Prefetch V[kt] into sV[wid] while Q @ K[kt]^T + softmax run on sQ[wid], sK[wid].
        aw_cp_async_tile_32x32(
            smem.sV[wid], vb, k_tile_start, N_atoms, row_stride, h_off, atom_mask, true, lane);
        aw_cp_async_commit();

        uint32_t p0[2][4];
        uint32_t p1[2][4];
        {
          float s[4][4];
          aw_warp_qk_16x32(s, smem.sQ[wid], smem.sK[wid], 0u, lane, scale_log2e);
          aw_warp_softmax_16x32(
              s, p0, o0, m00, l00, m01, l01, smem.sBias, 0u, kt, k_valid_bits[kt], lane);
          aw_warp_qk_16x32(s, smem.sQ[wid], smem.sK[wid], 16u, lane, scale_log2e);
          aw_warp_softmax_16x32(
              s, p1, o1, m10, l10, m11, l11, smem.sBias, 16u, kt, k_valid_bits[kt], lane);
        }

        // Wait for V[kt], then prefetch K[kt+1] into now-idle sK[wid] while P @ V runs!
        __syncwarp();
        aw_cp_async_wait<0>();
        __syncwarp();

        if (kt + 1u < 4u) {
          aw_cp_async_tile_32x32(
              smem.sK[wid], kb, k_tile_start + 32, N_atoms, row_stride, h_off, atom_mask, true, lane);
          aw_cp_async_commit();
        }

        aw_warp_pv_16x32(o0, p0, smem.sV[wid], lane);
        aw_warp_pv_16x32(o1, p1, smem.sV[wid], lane);

        __syncwarp();
        if (kt + 1u < 4u) {
          aw_cp_async_wait<0>();
          __syncwarp();
        }
      }

      // Epilogue: normalize, apply optional fused sigmoid(G), store out + optional lse_out.
      const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
      bf* ob = out_base + static_cast<uint64_t>(b) * N_atoms * HD;
      float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H + h) * N_atoms) : nullptr;

      const float inv00 = (l00 > 0.0f) ? (1.0f / l00) : 0.0f;
      const float inv01 = (l01 > 0.0f) ? (1.0f / l01) : 0.0f;
      const float inv10 = (l10 > 0.0f) ? (1.0f / l10) : 0.0f;
      const float inv11 = (l11 > 0.0f) ? (1.0f / l11) : 0.0f;

      const int32_t qr[4] = {
          q_start + static_cast<int32_t>(gid),
          q_start + static_cast<int32_t>(gid + 8u),
          q_start + static_cast<int32_t>(16u + gid),
          q_start + static_cast<int32_t>(24u + gid),
      };
      if (lse_b && tid4 == 0u) {
        if (qr[0] >= 0 && static_cast<uint32_t>(qr[0]) < N_atoms)
          lse_b[qr[0]] = (l00 > 0.0f) ? (m00 * kAwLn2 + __logf(l00)) : -FLT_MAX;
        if (qr[1] >= 0 && static_cast<uint32_t>(qr[1]) < N_atoms)
          lse_b[qr[1]] = (l01 > 0.0f) ? (m01 * kAwLn2 + __logf(l01)) : -FLT_MAX;
        if (qr[2] >= 0 && static_cast<uint32_t>(qr[2]) < N_atoms)
          lse_b[qr[2]] = (l10 > 0.0f) ? (m10 * kAwLn2 + __logf(l10)) : -FLT_MAX;
        if (qr[3] >= 0 && static_cast<uint32_t>(qr[3]) < N_atoms)
          lse_b[qr[3]] = (l11 > 0.0f) ? (m11 * kAwLn2 + __logf(l11)) : -FLT_MAX;
      }

#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const uint32_t c0 = static_cast<uint32_t>(dt) * 8u + tid4 * 2u;
        const uint32_t c1 = c0 + 1u;
        const uint32_t d0 = h_off + c0;
        const uint32_t d1 = h_off + c1;

        if (qr[0] >= 0 && static_cast<uint32_t>(qr[0]) < N_atoms) {
          const uint64_t go = static_cast<uint64_t>(qr[0]) * row_stride;
          const float g0 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d0])) : 1.0f;
          const float g1 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d1])) : 1.0f;
          const uint64_t oo = static_cast<uint64_t>(qr[0]) * HD;
          ob[oo + d0] = aw_f32_to_bf16(o0[dt][0] * inv00 * g0);
          ob[oo + d1] = aw_f32_to_bf16(o0[dt][1] * inv00 * g1);
        }
        if (qr[1] >= 0 && static_cast<uint32_t>(qr[1]) < N_atoms) {
          const uint64_t go = static_cast<uint64_t>(qr[1]) * row_stride;
          const float g0 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d0])) : 1.0f;
          const float g1 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d1])) : 1.0f;
          const uint64_t oo = static_cast<uint64_t>(qr[1]) * HD;
          ob[oo + d0] = aw_f32_to_bf16(o0[dt][2] * inv01 * g0);
          ob[oo + d1] = aw_f32_to_bf16(o0[dt][3] * inv01 * g1);
        }
        if (qr[2] >= 0 && static_cast<uint32_t>(qr[2]) < N_atoms) {
          const uint64_t go = static_cast<uint64_t>(qr[2]) * row_stride;
          const float g0 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d0])) : 1.0f;
          const float g1 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d1])) : 1.0f;
          const uint64_t oo = static_cast<uint64_t>(qr[2]) * HD;
          ob[oo + d0] = aw_f32_to_bf16(o1[dt][0] * inv10 * g0);
          ob[oo + d1] = aw_f32_to_bf16(o1[dt][1] * inv10 * g1);
        }
        if (qr[3] >= 0 && static_cast<uint32_t>(qr[3]) < N_atoms) {
          const uint64_t go = static_cast<uint64_t>(qr[3]) * row_stride;
          const float g0 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d0])) : 1.0f;
          const float g1 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d1])) : 1.0f;
          const uint64_t oo = static_cast<uint64_t>(qr[3]) * HD;
          ob[oo + d0] = aw_f32_to_bf16(o1[dt][2] * inv11 * g0);
          ob[oo + d1] = aw_f32_to_bf16(o1[dt][3] * inv11 * g1);
        }
      }
    }
    if constexpr (kNumWaves > 1u) {
      if (wv + 1u < kNumWaves) __syncthreads();
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)atom_pair_bias;
  (void)q_window_start; (void)k_window_start; (void)atom_mask;
  (void)out_base; (void)lse_out; (void)B; (void)N_atoms; (void)W; (void)H;
  (void)row_stride; (void)clamp_k_window; (void)scale_log2e;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: 4-Warp Split-K Tensor-Core 32x128 AtomWindowAttention for B == 1
//   All 4 warps cooperate: qm = wid >> 1 (0..1), kh = wid & 1 (0..1, 64 keys each).
//   Static SMEM = 34.5 KiB (8 bias + 2 Q + 8 K + 8 V + 8.5 merge) <= 48 KiB.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 2) atom_window_attn_32x128_b1_fwd_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const bf* __restrict__ atom_pair_bias,
    const int32_t* __restrict__ q_window_start,
    const int32_t* __restrict__ k_window_start,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t N_atoms, uint32_t W, uint32_t H,
    uint64_t row_stride, uint8_t clamp_k_window, float scale_log2e) {
  struct alignas(16) SmemB1 {
    uint32_t sBias[32u * 64u];  // 8,192 B
    uint4 sQ[32u * 4u];         // 2,048 B
    uint4 sK[128u * 4u];        // 8,192 B
    uint4 sV[128u * 4u];        // 8,192 B
    float sM[2u][2u][16u];      // 256 B
    float sL[2u][2u][16u];      // 256 B
    float sO[2u][2u][16u * 32u];// 8,192 B
  };
  static_assert(sizeof(SmemB1) == kAtomWinSmemBytesB1, "SmemB1 must be 34.5 KiB");
  static_assert(sizeof(SmemB1) <= 49152u, "SmemB1 exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemB1 smem;

  const uint32_t w = blockIdx.x;
  const uint32_t h = blockIdx.y;
  if (w >= W || h >= H) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t qm = wid >> 1;
  const uint32_t kh = wid & 1u;
  const uint32_t h_off = h * kAwD32;
  const uint32_t HD = H * kAwD32;

  const int32_t q_start = aw_resolve_q_start(w, q_window_start);
  const int32_t k_start = aw_resolve_k_start(w, N_atoms, clamp_k_window, k_window_start);

  // Cooperatively load sBias, sQ, sK, sV with 128 threads via cp.async!
  const bf* bias_g = atom_pair_bias + (static_cast<uint64_t>(w) * H + h) * (kAtomWinQ * kAtomWinK);
  uint4* sBias_u4 = reinterpret_cast<uint4*>(smem.sBias);
#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t idx = it * 128u + tid;
    aw_cp_async_16b_z(
        aw_smem_u32(&sBias_u4[aw_bias_u4_idx(idx >> 4, idx & 15u)]), bias_g + idx * 8u, true);
  }
  {
    const uint32_t r = tid >> 2;
    const uint32_t c8 = tid & 3u;
    const int32_t g_row = q_start + static_cast<int32_t>(r);
    const bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    const bf* src = valid ? (q_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                          : q_base;
    aw_cp_async_16b_z(aw_smem_u32(&smem.sQ[aw_swz4(r, c8)]), src, valid);
  }
#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t idx = it * 128u + tid;
    const uint32_t r = idx >> 2;
    const uint32_t c8 = idx & 3u;
    const int32_t g_row = k_start + static_cast<int32_t>(r);
    bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    if (valid && atom_mask) valid = (atom_mask[g_row] != 0u);
    const bf* k_src = valid ? (k_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                            : k_base;
    const bf* v_src = valid ? (v_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                            : v_base;
    aw_cp_async_16b_z(aw_smem_u32(&smem.sK[aw_swz4(r, c8)]), k_src, valid);
    aw_cp_async_16b_z(aw_smem_u32(&smem.sV[aw_swz4(r, c8)]), v_src, valid);
  }
  aw_cp_async_commit();

  uint32_t k_valid_bits[2];
#pragma unroll
  for (uint32_t sub = 0u; sub < 2u; ++sub) {
    const uint32_t kt = kh * 2u + sub;
    const int32_t k_idx = k_start + static_cast<int32_t>(kt * 32u + lane);
    bool vk = (k_idx >= 0) && (static_cast<uint32_t>(k_idx) < N_atoms);
    if (vk && atom_mask) vk = (atom_mask[k_idx] != 0u);
    k_valid_bits[sub] = __ballot_sync(0xffffffffu, vk);
  }

  aw_cp_async_wait<0>();
  __syncthreads();

  float o[4][4] = {};
  float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
#pragma unroll
  for (uint32_t sub = 0u; sub < 2u; ++sub) {
    const uint32_t kt = kh * 2u + sub;
    float s[4][4];
    uint32_t p_frag[2][4];
    aw_warp_qk_16x32(s, smem.sQ, smem.sK + kt * 128u, qm * 16u, lane, scale_log2e);
    aw_warp_softmax_16x32(
        s, p_frag, o, m0, l0, m1, l1, smem.sBias, qm * 16u, kt, k_valid_bits[sub], lane);
    aw_warp_pv_16x32(o, p_frag, smem.sV + kt * 128u, lane);
  }

  if (tid4 == 0u) {
    smem.sM[qm][kh][gid] = m0;
    smem.sM[qm][kh][gid + 8u] = m1;
    smem.sL[qm][kh][gid] = l0;
    smem.sL[qm][kh][gid + 8u] = l1;
  }
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c0 = static_cast<uint32_t>(dt) * 8u + tid4 * 2u;
    smem.sO[qm][kh][gid * 32u + c0 + 0u] = o[dt][0];
    smem.sO[qm][kh][gid * 32u + c0 + 1u] = o[dt][1];
    smem.sO[qm][kh][(gid + 8u) * 32u + c0 + 0u] = o[dt][2];
    smem.sO[qm][kh][(gid + 8u) * 32u + c0 + 1u] = o[dt][3];
  }
  __syncthreads();

  if (kh == 0u) {
    float* lse_b = lse_out ? (lse_out + static_cast<uint64_t>(h) * N_atoms) : nullptr;
#pragma unroll
    for (uint32_t r_loc = 0u; r_loc < 16u; ++r_loc) {
      const int32_t q_idx = q_start + static_cast<int32_t>(qm * 16u + r_loc);
      if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= N_atoms) continue;
      const float ma = smem.sM[qm][0][r_loc];
      const float la = smem.sL[qm][0][r_loc];
      const float mb = smem.sM[qm][1][r_loc];
      const float lb = smem.sL[qm][1][r_loc];
      const float mn = fmaxf(ma, mb);
      const bool live = (mn > -0.5f * FLT_MAX);
      const float wa = (live && la > 0.0f) ? aw_exp2_approx(ma - mn) : 0.0f;
      const float wb = (live && lb > 0.0f) ? aw_exp2_approx(mb - mn) : 0.0f;
      const float lt = la * wa + lb * wb;
      const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
      if (lse_b && lane == 0u) {
        lse_b[q_idx] = (lt > 0.0f) ? (mn * kAwLn2 + __logf(lt)) : -FLT_MAX;
      }
      const float ov = (smem.sO[qm][0][r_loc * 32u + lane] * wa +
                        smem.sO[qm][1][r_loc * 32u + lane] * wb) *
                       inv_l;
      const float gv = g_base
                           ? aw_sigmoid_f32(aw_bf16_to_f32(
                                 g_base[static_cast<uint64_t>(q_idx) * row_stride + h_off + lane]))
                           : 1.0f;
      out_base[static_cast<uint64_t>(q_idx) * HD + h_off + lane] = aw_f32_to_bf16(ov * gv);
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)atom_pair_bias;
  (void)q_window_start; (void)k_window_start; (void)atom_mask;
  (void)out_base; (void)lse_out; (void)N_atoms; (void)W; (void)H;
  (void)row_stride; (void)clamp_k_window; (void)scale_log2e;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 4: Portable scalar fallback for D != 32 (D <= 64) or unaligned views.
// Grid: (W, H, B), Block: 128 threads (4 warps x 8 rows/warp).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) atom_window_attn_32x128_scalar_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const bf* __restrict__ atom_pair_bias,
    const int32_t* __restrict__ q_window_start,
    const int32_t* __restrict__ k_window_start,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H, uint32_t D,
    uint64_t row_stride, uint8_t clamp_k_window, float scale) {
  const uint32_t w = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t b = blockIdx.z;
  if (w >= W || h >= H || b >= B) return;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t h_off = h * D;
  const uint32_t HD = H * D;
  const int32_t q_start = aw_resolve_q_start(w, q_window_start);
  const int32_t k_start = aw_resolve_k_start(w, N_atoms, clamp_k_window, k_window_start);
  const uint64_t b_off = static_cast<uint64_t>(b) * N_atoms * row_stride;
  const bf* bias_wh = atom_pair_bias + (static_cast<uint64_t>(w) * H + h) * (kAtomWinQ * kAtomWinK);
  float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H + h) * N_atoms) : nullptr;

  for (uint32_t qr = wid; qr < kAtomWinQ; qr += 4u) {
    const int32_t q_idx = q_start + static_cast<int32_t>(qr);
    if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= N_atoms) continue;
    const bf* qp = q_base + b_off + static_cast<uint64_t>(q_idx) * row_stride + h_off;
    const float q0 = (lane < D) ? (aw_bf16_to_f32(qp[lane]) * scale) : 0.0f;
    const float q1 = (lane + 32u < D) ? (aw_bf16_to_f32(qp[lane + 32u]) * scale) : 0.0f;
    const bf* bias_row = bias_wh + qr * kAtomWinK;

    float m = -FLT_MAX;
    float l = 0.0f;
    float a0 = 0.0f;
    float a1 = 0.0f;

    for (uint32_t kc = 0u; kc < kAtomWinK; ++kc) {
      const int32_t k_idx = k_start + static_cast<int32_t>(kc);
      if (k_idx < 0 || static_cast<uint32_t>(k_idx) >= N_atoms) continue;
      if (atom_mask && atom_mask[k_idx] == 0u) continue;
      const uint64_t ko = b_off + static_cast<uint64_t>(k_idx) * row_stride + h_off;
      const bf* kp = k_base + ko;
      const bf* vp = v_base + ko;
      float dot = 0.0f;
      if (lane < D) dot = fmaf(q0, aw_bf16_to_f32(kp[lane]), dot);
      if (lane + 32u < D) dot = fmaf(q1, aw_bf16_to_f32(kp[lane + 32u]), dot);
      dot = aw_warp_sum(dot);
      const float sc = dot + aw_bf16_to_f32(bias_row[kc]);
      const float mn = fmaxf(m, sc);
      const float alpha = (l > 0.0f) ? expf(m - mn) : 0.0f;
      const float p = expf(sc - mn);
      l = l * alpha + p;
      a0 = fmaf(p, (lane < D) ? aw_bf16_to_f32(vp[lane]) : 0.0f, a0 * alpha);
      a1 = fmaf(p, (lane + 32u < D) ? aw_bf16_to_f32(vp[lane + 32u]) : 0.0f, a1 * alpha);
      m = mn;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    if (lse_b && lane == 0u) {
      lse_b[q_idx] = (l > 0.0f) ? (m + logf(l)) : -FLT_MAX;
    }
    bf* op = out_base + (static_cast<uint64_t>(b) * N_atoms + static_cast<uint32_t>(q_idx)) * HD + h_off;
    const bf* gp = g_base ? (g_base + b_off + static_cast<uint64_t>(q_idx) * row_stride + h_off) : nullptr;
    if (lane < D) {
      const float g = gp ? aw_sigmoid_f32(aw_bf16_to_f32(gp[lane])) : 1.0f;
      op[lane] = aw_f32_to_bf16(a0 * inv_l * g);
    }
    if (lane + 32u < D) {
      const float g = gp ? aw_sigmoid_f32(aw_bf16_to_f32(gp[lane + 32u])) : 1.0f;
      op[lane + 32u] = aw_f32_to_bf16(a1 * inv_l * g);
    }
  }
}

__global__ void __launch_bounds__(256) aw_add_qg_bias_kernel(
    bf* qkvg, const float* __restrict__ q_b, const float* __restrict__ g_b,
    uint64_t BN, uint32_t HD) {
  const uint64_t total = BN * HD;
  const uint64_t stride = 4ULL * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / HD;
    const uint32_t d = static_cast<uint32_t>(idx - t * HD);
    if (q_b) {
      bf* qp = qkvg + t * stride + d;
      *qp = aw_f32_to_bf16(aw_bf16_to_f32(*qp) + q_b[d]);
    }
    if (g_b) {
      bf* gp = qkvg + t * stride + 3ULL * HD + d;
      *gp = aw_f32_to_bf16(aw_bf16_to_f32(*gp) + g_b[d]);
    }
  }
}

__global__ void __launch_bounds__(256) aw_add_o_bias_kernel(
    bf* out, const float* __restrict__ o_b, uint64_t BN, uint32_t C_atom) {
  const uint64_t total = BN * C_atom;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(idx % C_atom);
    out[idx] = aw_f32_to_bf16(aw_bf16_to_f32(out[idx]) + o_b[c]);
  }
}

inline unsigned aw_grid_256(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

inline bool aw_is_16b_aligned(const void* ptr) noexcept {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

}  // namespace

int32_t pf_atom_window_pair_bias_proj_launch(
    const PfAtomWindowAttnParams& p,
    const void* z_atom,
    void* atom_pair_bias_out,
    cudaStream_t stream) noexcept {
  if (p.N_atoms == 0u || p.H == 0u || p.C_atompair == 0u) return AFM_PF_OK;
  const uint32_t W = (p.W > 0u) ? p.W : ((p.N_atoms + kAtomWinQ - 1u) / kAtomWinQ);
  if (!z_atom || !atom_pair_bias_out || !p.z_proj_w) return AFM_PF_ERR_INVALID_ARG;
  if (!(p.eps_z > 0.0f) || !std::isfinite(p.eps_z)) return AFM_PF_ERR_INVALID_ARG;

  dim3 grid(W, kAtomWinQ, 1u);
  atom_window_pair_bias_proj_kernel<<<grid, 128u, 0, stream>>>(
      static_cast<const bf*>(z_atom),
      p.ln_z_s, p.ln_z_b,
      static_cast<const bf*>(p.z_proj_w),
      p.z_proj_b,
      static_cast<bf*>(atom_pair_bias_out),
      W, p.H, p.C_atompair,
      p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_atom_window_attn_core_launch(
    const PfAtomWindowAttnParams& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    const void* atom_pair_bias,
    const int32_t* q_window_start,
    const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    void* out,
    float* lse_out,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.N_atoms == 0u || p.H == 0u || p.D == 0u) return AFM_PF_OK;
  if (p.B > AFM_PF_MAX_BATCH || p.D > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (!q_in || !atom_pair_bias || !out) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t W = (p.W > 0u) ? p.W : ((p.N_atoms + kAtomWinQ - 1u) / kAtomWinQ);
  const uint32_t HD = p.H * p.D;
  const uint64_t row_stride = p.packed_qkvg ? (4ULL * HD) : static_cast<uint64_t>(HD);

  const bf* q_ptr = static_cast<const bf*>(q_in);
  const bf* k_ptr = p.packed_qkvg ? (q_ptr + HD) : static_cast<const bf*>(k_in);
  const bf* v_ptr = p.packed_qkvg ? (q_ptr + 2ULL * HD) : static_cast<const bf*>(v_in);
  const bf* g_ptr = nullptr;
  if (p.has_gate) {
    g_ptr = p.packed_qkvg ? (q_ptr + 3ULL * HD) : static_cast<const bf*>(g_in);
  }
  if (!k_ptr || !v_ptr) return AFM_PF_ERR_INVALID_ARG;

  const float scale = (p.scale_override > 0.0f)
                          ? p.scale_override
                          : (1.0f / std::sqrt(static_cast<float>(p.D)));
  const float scale_log2e = scale * kAwLog2e;

  const bool tc_ok = (p.D == kAwD32) &&
                     aw_is_16b_aligned(q_ptr) && aw_is_16b_aligned(k_ptr) &&
                     aw_is_16b_aligned(v_ptr) && aw_is_16b_aligned(atom_pair_bias) &&
                     ((row_stride & 7ULL) == 0ULL);

  if (tc_ok) {
    if (p.B == 1u) {
      dim3 grid(W, p.H, 1u);
      atom_window_attn_32x128_b1_fwd_kernel<<<grid, 128u, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, g_ptr,
          static_cast<const bf*>(atom_pair_bias),
          q_window_start, k_window_start, atom_mask_u8,
          static_cast<bf*>(out), lse_out,
          p.N_atoms, W, p.H, row_stride, p.clamp_k_window, scale_log2e);
    } else if (static_cast<uint64_t>(W) * p.H * ((p.B + 3u) / 4u) < 512ULL) {
      dim3 grid(W, p.H, (p.B + 3u) / 4u);
      atom_window_attn_32x128_fwd_kernel<4u><<<grid, 128u, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, g_ptr,
          static_cast<const bf*>(atom_pair_bias),
          q_window_start, k_window_start, atom_mask_u8,
          static_cast<bf*>(out), lse_out,
          p.B, p.N_atoms, W, p.H, row_stride, p.clamp_k_window, scale_log2e);
    } else {
      dim3 grid(W, p.H, (p.B + 7u) / 8u);
      atom_window_attn_32x128_fwd_kernel<8u><<<grid, 128u, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, g_ptr,
          static_cast<const bf*>(atom_pair_bias),
          q_window_start, k_window_start, atom_mask_u8,
          static_cast<bf*>(out), lse_out,
          p.B, p.N_atoms, W, p.H, row_stride, p.clamp_k_window, scale_log2e);
    }
  } else {
    dim3 grid(W, p.H, p.B);
    atom_window_attn_32x128_scalar_kernel<<<grid, 128u, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, g_ptr,
        static_cast<const bf*>(atom_pair_bias),
        q_window_start, k_window_start, atom_mask_u8,
        static_cast<bf*>(out), lse_out,
        p.B, p.N_atoms, W, p.H, p.D, row_stride, p.clamp_k_window, scale);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_atom_window_attn_fwd_launch(
    const PfAtomWindowAttnParams& p,
    const void* a_in,
    const void* z_atom_in,
    const void* atom_pair_bias_in,
    const int32_t* q_window_start,
    const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    void* a_out,
    void* save_bias_out,
    float* save_lse_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.N_atoms == 0u || p.H == 0u || p.D == 0u) return AFM_PF_OK;
  if (p.C_atom == 0u || !p.w_qkvg || !p.o_w || !a_in || !a_out) return AFM_PF_ERR_INVALID_ARG;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint32_t W = (p.W > 0u) ? p.W : ((p.N_atoms + kAtomWinQ - 1u) / kAtomWinQ);
  const uint64_t BN = static_cast<uint64_t>(p.B) * p.N_atoms;
  const uint32_t HD = p.H * p.D;

  const uint64_t bias_b = atom_pair_bias_in
                              ? 0ULL
                              : pf_align256(static_cast<uint64_t>(W) * p.H * kAtomWinQ * kAtomWinK * 2ULL);
  const uint64_t qkvg_b = pf_align256(BN * 4ULL * HD * 2ULL);
  const uint64_t o_b = pf_align256(BN * HD * 2ULL);
  const uint64_t need = bias_b + qkvg_b + o_b;
  if (!scratch || scratch_bytes < need) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  const void* bias_src = atom_pair_bias_in;
  if (!bias_src) {
    if (!z_atom_in || !p.z_proj_w || p.C_atompair == 0u) return AFM_PF_ERR_INVALID_ARG;
    void* bias_buf = ws;
    ws += bias_b;
    const int32_t rc = pf_atom_window_pair_bias_proj_launch(p, z_atom_in, bias_buf, stream);
    if (rc != AFM_PF_OK) return rc;
    bias_src = bias_buf;
  }
  if (save_bias_out) {
    const uint64_t bsz = static_cast<uint64_t>(W) * p.H * kAtomWinQ * kAtomWinK * 2ULL;
    if (cudaMemcpyAsync(save_bias_out, bias_src, static_cast<size_t>(bsz),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }

  bf* qkvg = reinterpret_cast<bf*>(ws);
  ws += qkvg_b;
  bf* o_attn = reinterpret_cast<bf*>(ws);

  int32_t rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(BN), static_cast<int>(4u * HD), static_cast<int>(p.C_atom),
      a_in, static_cast<int>(p.C_atom), p.w_qkvg, static_cast<int>(p.C_atom),
      qkvg, static_cast<int>(4u * HD));
  if (rc != AFM_PF_OK) return rc;

  if (p.q_b || p.g_b) {
    aw_add_qg_bias_kernel<<<aw_grid_256(BN * HD), 256u, 0, stream>>>(
        qkvg, p.q_b, p.g_b, BN, HD);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  PfAtomWindowAttnParams core_p = p;
  core_p.W = W;
  core_p.packed_qkvg = 1u;
  rc = pf_atom_window_attn_core_launch(
      core_p, qkvg, nullptr, nullptr, nullptr, bias_src,
      q_window_start, k_window_start, atom_mask_u8, o_attn, save_lse_out, stream);
  if (rc != AFM_PF_OK) return rc;

  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(BN), static_cast<int>(p.C_atom), static_cast<int>(HD),
      o_attn, static_cast<int>(HD), p.o_w, static_cast<int>(HD),
      a_out, static_cast<int>(p.C_atom));
  if (rc != AFM_PF_OK) return rc;

  if (p.o_b) {
    aw_add_o_bias_kernel<<<aw_grid_256(BN * p.C_atom), 256u, 0, stream>>>(
        static_cast<bf*>(a_out), p.o_b, BN, p.C_atom);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

// ---------------------------------------------------------------------------
// W5-DIFF V2 Kernels:
//   - Packed 512 B/atom (128ch x 4 x 1B E4M3FN Q,K,V,G + FP32 scales_4h)
//   - 4-window K/V sharing (75% overlap: 16 -> 7 K/V tile loads!)
//   - OSTR = 136 output SMEM staging (1-way STS.64, eliminates 2-way conflict at 132!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) aw_zero_scales_kernel(
    float* __restrict__ scales_out, uint32_t count) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx < count) scales_out[idx] = 0.0f;
}

__global__ void __launch_bounds__(256) aw_finalize_e4m3_scales_kernel(
    float* __restrict__ scales_out, uint32_t count) {
  const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  if (idx < count) {
    const float amax = scales_out[idx];
    scales_out[idx] = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
  }
}

__global__ void __launch_bounds__(256) aw_qkvg_amax_kernel(
    const bf* __restrict__ q_in,
    const bf* __restrict__ k_in,
    const bf* __restrict__ v_in,
    const bf* __restrict__ g_in,
    float* __restrict__ amax_4h,
    uint64_t BN,
    uint32_t H,
    uint32_t D,
    uint64_t row_stride,
    uint8_t per_tensor) {
  const uint32_t proj = blockIdx.y;  // 0=Q, 1=K, 2=V, 3=G
  const uint32_t h = blockIdx.z;
  if (proj >= 4u || h >= H) return;
  const bf* src = (proj == 0u) ? q_in : ((proj == 1u) ? k_in : ((proj == 2u) ? v_in : g_in));
  if (!src) return;

  const uint64_t total = BN * D;
  const uint32_t h_off = h * D;
  float mx = 0.0f;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / D;
    const uint32_t d = static_cast<uint32_t>(idx - t * D);
    const float v = aw_bf16_to_f32(src[t * row_stride + h_off + d]);
#if defined(__CUDA_ARCH__)
    if (isfinite(v)) mx = fmaxf(mx, fabsf(v));
#else
    if (__builtin_isfinite(v)) mx = fmaxf(mx, fabsf(v));
#endif
  }

  __shared__ float s_mx[8];
#if defined(__CUDA_ARCH__)
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
#endif
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  if (lane == 0u) s_mx[wid] = mx;
  __syncthreads();
  if (wid == 0u) {
    float v = (lane < 8u) ? s_mx[lane] : 0.0f;
#if defined(__CUDA_ARCH__)
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
#endif
    if (lane == 0u) {
      if (per_tensor) {
        for (uint32_t hh = 0u; hh < H; ++hh) {
          aw_atomic_max_nonneg_f32(&amax_4h[proj * H + hh], v);
        }
      } else {
        aw_atomic_max_nonneg_f32(&amax_4h[proj * H + h], v);
      }
    }
  }
}

__global__ void __launch_bounds__(256) aw_qkvg_quant_e4m3_kernel(
    const bf* __restrict__ q_in,
    const bf* __restrict__ k_in,
    const bf* __restrict__ v_in,
    const bf* __restrict__ g_in,
    const float* __restrict__ amax_4h,
    uint8_t* __restrict__ qkvg_e4m3_out,
    uint64_t BN,
    uint32_t H,
    uint32_t D,
    uint64_t row_stride) {
  const uint32_t HD = H * D;
  const uint64_t total = BN * HD;
  const uint64_t out_stride = 4ULL * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / HD;
    const uint32_t hd = static_cast<uint32_t>(idx - t * HD);
    const uint32_t h = hd / D;
    const uint64_t src_off = t * row_stride + hd;
    const uint64_t dst_row = t * out_stride + hd;

    const float aq = amax_4h[0u * H + h];
    const float ak = amax_4h[1u * H + h];
    const float av = amax_4h[2u * H + h];
    const float ag = amax_4h[3u * H + h];
    qkvg_e4m3_out[dst_row + 0ULL * HD] =
        aw_f32_to_e4m3fn(aw_bf16_to_f32(q_in[src_off]) * ((aq > 0.0f) ? (448.0f / aq) : 0.0f));
    qkvg_e4m3_out[dst_row + 1ULL * HD] =
        aw_f32_to_e4m3fn(aw_bf16_to_f32(k_in[src_off]) * ((ak > 0.0f) ? (448.0f / ak) : 0.0f));
    qkvg_e4m3_out[dst_row + 2ULL * HD] =
        aw_f32_to_e4m3fn(aw_bf16_to_f32(v_in[src_off]) * ((av > 0.0f) ? (448.0f / av) : 0.0f));
    qkvg_e4m3_out[dst_row + 3ULL * HD] =
        g_in ? aw_f32_to_e4m3fn(aw_bf16_to_f32(g_in[src_off]) * ((ag > 0.0f) ? (448.0f / ag) : 0.0f))
             : 0u;
  }
}

// 4-window K/V-sharing 32x128 AtomWindowAttention (75% overlap -> 16 -> 7 K/V tile loads!):
//   - 4 warps = 4 adjacent windows [w0, w0+1, w0+2, w0+3] stepping by 32 Q atoms.
//   - Shared double-buffered sK[2][32, 32] & sV[2][32, 32] loaded ONCE per tile kt in 0..6.
//   - Output staged through OSTR = 136 (1-way STS.64, eliminating 2-way conflict at 132!).
//   - PACKED_E4M3 == true reads 512 B/atom (H*D=128) E4M3FN Q,K,V,G w/ exact E4M3->BF16 decode!
//   - Static SMEM == 41,984 B (41.0 KiB <= 49,152 B -> 2 CTAs/SM on sm_120a / sm_89!).
template <bool PACKED_E4M3>
__global__ void __launch_bounds__(128, 2) atom_window_attn_4win_32x128_kernel(
    const void* __restrict__ q_base,
    const void* __restrict__ k_base,
    const void* __restrict__ v_base,
    const void* __restrict__ g_base,
    const float* __restrict__ scales_4h,    // [4*H] FP32 (used iff PACKED_E4M3)
    const bf* __restrict__ atom_pair_bias,  // [W, H, 32, 128] BF16
    const uint8_t* __restrict__ atom_mask,  // [N_atoms] U8 (nullable)
    bf* __restrict__ out_base,              // [B, N_atoms, H*32] BF16
    float* __restrict__ lse_out,            // optional [B, H, N_atoms] FP32
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H,
    uint64_t row_stride, float scale_log2e) {
  struct alignas(16) Smem4Win {
    uint32_t sBias[4u][32u * 16u];           // 8,192 B (4 windows x [32, 32] BF16 slice)
    uint4 sQ[4u][32u * 4u];                  // 8,192 B (4 windows x [32, 32] BF16)
    uint4 sK[2u][32u * 4u];                  // 4,096 B (shared double-buffered K)
    uint4 sV[2u][32u * 4u];                  // 4,096 B (shared double-buffered V)
    float sO[32u * kAtomWinOStr];            // 17,408 B (OSTR=136 -> 1-way STS.64!)
  };
  static_assert(kAtomWinOStr == 136u, "OSTR must be 136 to eliminate 2-way STS.64 conflict");
  static_assert(sizeof(Smem4Win) == kAtomWinSmemBytes4Win, "Smem4Win must be 41,984 B");
  static_assert(sizeof(Smem4Win) <= 49152u, "Smem4Win exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ Smem4Win smem;

  const uint32_t w0 = blockIdx.x * kAtomWinShareCount;
  const uint32_t h = blockIdx.y;
  const uint32_t b = blockIdx.z;
  if (w0 >= W || h >= H || b >= B) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t dw = tid >> 5;   // 0..3 -> adjacent window index
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t w = w0 + dw;
  const bool w_active = (w < W);
  const uint32_t h_off = h * kAwD32;
  const uint32_t HD = H * kAwD32;
  const int32_t q_start = static_cast<int32_t>(w * kAtomWinQ);
  const int32_t k_base0 = static_cast<int32_t>(w0 * kAtomWinQ) - static_cast<int32_t>(kAtomWinDefaultOffset);

  const uint64_t b_elem_off = static_cast<uint64_t>(b) * N_atoms * row_stride;
  const float q_sc = (PACKED_E4M3 && scales_4h) ? scales_4h[0u * H + h] : 1.0f;
  const float k_sc = (PACKED_E4M3 && scales_4h) ? scales_4h[1u * H + h] : 1.0f;
  const float v_sc = (PACKED_E4M3 && scales_4h) ? scales_4h[2u * H + h] : 1.0f;
  const float g_sc = (PACKED_E4M3 && scales_4h) ? scales_4h[3u * H + h] : 1.0f;
  const float qk_scale_log2e = scale_log2e * q_sc * k_sc;

  // Load Q[32, 32] for each active window dw into sQ[dw].
  if (w_active) {
    if constexpr (PACKED_E4M3) {
      aw_decode_e4m3_tile_32x32(
          smem.sQ[dw], static_cast<const uint8_t*>(q_base) + b_elem_off,
          q_start, N_atoms, row_stride, h_off, nullptr, false, lane);
    } else {
      aw_cp_async_tile_32x32(
          smem.sQ[dw], static_cast<const bf*>(q_base) + b_elem_off,
          q_start, N_atoms, row_stride, h_off, nullptr, false, lane);
      aw_cp_async_commit();
    }
  }

  // Cooperatively load shared K/V tile kt=0 (rows [k_base0, k_base0+32)).
  if constexpr (PACKED_E4M3) {
    const uint8_t* kb = static_cast<const uint8_t*>(k_base) + b_elem_off;
    const uint8_t* vb = static_cast<const uint8_t*>(v_base) + b_elem_off;
#pragma unroll
    for (uint32_t it = 0u; it < 1u; ++it) {
      (void)it;
      const uint32_t r = tid >> 2;
      const uint32_t c8 = tid & 3u;
      const int32_t g_row = k_base0 + static_cast<int32_t>(r);
      bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
      if (valid && atom_mask) valid = (atom_mask[g_row] != 0u);
      uint4 kp = make_uint4(0u, 0u, 0u, 0u);
      uint4 vp = make_uint4(0u, 0u, 0u, 0u);
      if (valid) {
        const uint64_t off = static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u;
        const uint8_t* ks = kb + off;
        const uint8_t* vs = vb + off;
        kp.x = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[0])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[1])) << 16);
        kp.y = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[2])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[3])) << 16);
        kp.z = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[4])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[5])) << 16);
        kp.w = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[6])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[7])) << 16);
        vp.x = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[0])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[1])) << 16);
        vp.y = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[2])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[3])) << 16);
        vp.z = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[4])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[5])) << 16);
        vp.w = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[6])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[7])) << 16);
      }
      smem.sK[0][aw_swz4(r, c8)] = kp;
      smem.sV[0][aw_swz4(r, c8)] = vp;
    }
  } else {
    const bf* kb = static_cast<const bf*>(k_base) + b_elem_off;
    const bf* vb = static_cast<const bf*>(v_base) + b_elem_off;
    const uint32_t r = tid >> 2;
    const uint32_t c8 = tid & 3u;
    const int32_t g_row = k_base0 + static_cast<int32_t>(r);
    bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    if (valid && atom_mask) valid = (atom_mask[g_row] != 0u);
    const uint64_t off = valid ? (static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u) : 0ULL;
    aw_cp_async_16b_z(aw_smem_u32(&smem.sK[0][aw_swz4(r, c8)]), kb + off, valid);
    aw_cp_async_16b_z(aw_smem_u32(&smem.sV[0][aw_swz4(r, c8)]), vb + off, valid);
    aw_cp_async_commit();
  }
  aw_cp_async_wait<0>();
  __syncthreads();

  float o0[4][4] = {};
  float o1[4][4] = {};
  float m00 = -FLT_MAX, l00 = 0.0f, m01 = -FLT_MAX, l01 = 0.0f;
  float m10 = -FLT_MAX, l10 = 0.0f, m11 = -FLT_MAX, l11 = 0.0f;

  uint32_t st = 0u;
#pragma unroll 1
  for (uint32_t kt = 0u; kt < kAtomWinShareKTiles; ++kt) {
    const int32_t k_tile_start = k_base0 + static_cast<int32_t>(kt * 32u);
    const uint32_t next_st = st ^ 1u;

    // Load per-window [32, 32] bias slice if window dw consumes shared tile kt!
    const bool use_tile = w_active && (kt >= dw) && (kt < dw + 4u);
    if (use_tile) {
      const uint32_t sub = kt - dw;
      const bf* bias_wh = atom_pair_bias + (static_cast<uint64_t>(w) * H + h) * (kAtomWinQ * kAtomWinK);
      uint4* sBias_u4 = reinterpret_cast<uint4*>(smem.sBias[dw]);
#pragma unroll
      for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t idx = it * 32u + lane;
        const uint32_t br = idx >> 2;
        const uint32_t bc4 = idx & 3u;
        const bf* src = bias_wh + br * kAtomWinK + sub * 32u + bc4 * 8u;
        aw_cp_async_16b_z(aw_smem_u32(&sBias_u4[aw_bias32_u4_idx(br, bc4)]), src, true);
      }
      aw_cp_async_commit();
    }

    // Prefetch shared K/V tile kt+1 into double buffer next_st!
    if (kt + 1u < kAtomWinShareKTiles) {
      const int32_t k_next = k_tile_start + 32;
      const uint32_t r = tid >> 2;
      const uint32_t c8 = tid & 3u;
      const int32_t g_row = k_next + static_cast<int32_t>(r);
      bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
      if (valid && atom_mask) valid = (atom_mask[g_row] != 0u);
      if constexpr (PACKED_E4M3) {
        const uint8_t* kb = static_cast<const uint8_t*>(k_base) + b_elem_off;
        const uint8_t* vb = static_cast<const uint8_t*>(v_base) + b_elem_off;
        uint4 kp = make_uint4(0u, 0u, 0u, 0u);
        uint4 vp = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
          const uint64_t off = static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u;
          const uint8_t* ks = kb + off;
          const uint8_t* vs = vb + off;
          kp.x = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[0])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[1])) << 16);
          kp.y = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[2])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[3])) << 16);
          kp.z = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[4])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[5])) << 16);
          kp.w = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[6])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(ks[7])) << 16);
          vp.x = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[0])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[1])) << 16);
          vp.y = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[2])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[3])) << 16);
          vp.z = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[4])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[5])) << 16);
          vp.w = static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[6])) | (static_cast<uint32_t>(aw_e4m3fn_to_bf16_bits(vs[7])) << 16);
        }
        smem.sK[next_st][aw_swz4(r, c8)] = kp;
        smem.sV[next_st][aw_swz4(r, c8)] = vp;
      } else {
        const bf* kb = static_cast<const bf*>(k_base) + b_elem_off;
        const bf* vb = static_cast<const bf*>(v_base) + b_elem_off;
        const uint64_t off = valid ? (static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u) : 0ULL;
        aw_cp_async_16b_z(aw_smem_u32(&smem.sK[next_st][aw_swz4(r, c8)]), kb + off, valid);
        aw_cp_async_16b_z(aw_smem_u32(&smem.sV[next_st][aw_swz4(r, c8)]), vb + off, valid);
        aw_cp_async_commit();
      }
    }

    // Wait for bias slice (stage kt) while keeping K/V[next_st] flight safe before syncthreads.
    if (use_tile) {
      const int32_t k_idx = k_tile_start + static_cast<int32_t>(lane);
      bool vk = (k_idx >= 0) && (static_cast<uint32_t>(k_idx) < N_atoms);
      if (vk && atom_mask) vk = (atom_mask[k_idx] != 0u);
      const uint32_t k_valid_bits = __ballot_sync(0xffffffffu, vk);

      if (!PACKED_E4M3 && (kt + 1u < kAtomWinShareKTiles)) {
        aw_cp_async_wait<1>();
      } else {
        aw_cp_async_wait<0>();
      }
      __syncwarp();

      float s[4][4];
      uint32_t p0[2][4];
      uint32_t p1[2][4];
      aw_warp_qk_16x32(s, smem.sQ[dw], smem.sK[st], 0u, lane, qk_scale_log2e);
      aw_warp_softmax_16x32_slice(
          s, p0, o0, m00, l00, m01, l01, smem.sBias[dw], 0u, k_valid_bits, lane);
      aw_warp_pv_16x32(o0, p0, smem.sV[st], lane);

      aw_warp_qk_16x32(s, smem.sQ[dw], smem.sK[st], 16u, lane, qk_scale_log2e);
      aw_warp_softmax_16x32_slice(
          s, p1, o1, m10, l10, m11, l11, smem.sBias[dw], 16u, k_valid_bits, lane);
      aw_warp_pv_16x32(o1, p1, smem.sV[st], lane);
    }

    if (kt + 1u < kAtomWinShareKTiles) {
      aw_cp_async_wait<0>();
      __syncthreads();
      st = next_st;
    }
  }

  // Stage normalized + gated FP32 outputs into OSTR=136 SMEM via 1-way STS.64 (AwF32x2)!
  if (w_active) {
    float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H + h) * N_atoms) : nullptr;
    const float inv00 = (l00 > 0.0f) ? (v_sc / l00) : 0.0f;
    const float inv01 = (l01 > 0.0f) ? (v_sc / l01) : 0.0f;
    const float inv10 = (l10 > 0.0f) ? (v_sc / l10) : 0.0f;
    const float inv11 = (l11 > 0.0f) ? (v_sc / l11) : 0.0f;

    const int32_t qr[4] = {
        q_start + static_cast<int32_t>(gid),
        q_start + static_cast<int32_t>(gid + 8u),
        q_start + static_cast<int32_t>(16u + gid),
        q_start + static_cast<int32_t>(24u + gid),
    };
    const uint32_t r_loc[4] = {gid, gid + 8u, 16u + gid, 24u + gid};
    if (lse_b && tid4 == 0u) {
      if (qr[0] >= 0 && static_cast<uint32_t>(qr[0]) < N_atoms)
        lse_b[qr[0]] = (l00 > 0.0f) ? (m00 * kAwLn2 + __logf(l00)) : aw_neg_inf();
      if (qr[1] >= 0 && static_cast<uint32_t>(qr[1]) < N_atoms)
        lse_b[qr[1]] = (l01 > 0.0f) ? (m01 * kAwLn2 + __logf(l01)) : aw_neg_inf();
      if (qr[2] >= 0 && static_cast<uint32_t>(qr[2]) < N_atoms)
        lse_b[qr[2]] = (l10 > 0.0f) ? (m10 * kAwLn2 + __logf(l10)) : aw_neg_inf();
      if (qr[3] >= 0 && static_cast<uint32_t>(qr[3]) < N_atoms)
        lse_b[qr[3]] = (l11 > 0.0f) ? (m11 * kAwLn2 + __logf(l11)) : aw_neg_inf();
    }

    auto load_gate = [&](int32_t q_idx, uint32_t col) -> float {
      if (!g_base || q_idx < 0 || static_cast<uint32_t>(q_idx) >= N_atoms) return 1.0f;
      const uint64_t go = b_elem_off + static_cast<uint64_t>(q_idx) * row_stride + h_off + col;
      if constexpr (PACKED_E4M3) {
        return aw_sigmoid_f32(aw_e4m3fn_to_f32(static_cast<const uint8_t*>(g_base)[go]) * g_sc);
      } else {
        return aw_sigmoid_f32(aw_bf16_to_f32(static_cast<const bf*>(g_base)[go]));
      }
    };

#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const uint32_t c0 = static_cast<uint32_t>(dt) * 8u + tid4 * 2u;
      const uint32_t col_s = dw * 32u + c0;
      const float g00 = load_gate(qr[0], c0), g01 = load_gate(qr[0], c0 + 1u);
      const float g10 = load_gate(qr[1], c0), g11 = load_gate(qr[1], c0 + 1u);
      const float g20 = load_gate(qr[2], c0), g21 = load_gate(qr[2], c0 + 1u);
      const float g30 = load_gate(qr[3], c0), g31 = load_gate(qr[3], c0 + 1u);
      *reinterpret_cast<AwF32x2*>(&smem.sO[r_loc[0] * kAtomWinOStr + col_s]) =
          AwF32x2{o0[dt][0] * inv00 * g00, o0[dt][1] * inv00 * g01};
      *reinterpret_cast<AwF32x2*>(&smem.sO[r_loc[1] * kAtomWinOStr + col_s]) =
          AwF32x2{o0[dt][2] * inv01 * g10, o0[dt][3] * inv01 * g11};
      *reinterpret_cast<AwF32x2*>(&smem.sO[r_loc[2] * kAtomWinOStr + col_s]) =
          AwF32x2{o1[dt][0] * inv10 * g20, o1[dt][1] * inv10 * g21};
      *reinterpret_cast<AwF32x2*>(&smem.sO[r_loc[3] * kAtomWinOStr + col_s]) =
          AwF32x2{o1[dt][2] * inv11 * g30, o1[dt][3] * inv11 * g31};
    }
  }
  __syncthreads();

  // Coalesced global BF16 store from bank-conflict-free OSTR=136 staging buffer.
  bf* ob = out_base + static_cast<uint64_t>(b) * N_atoms * HD;
  for (uint32_t r = 0u; r < kAtomWinQ; ++r) {
    const uint32_t win_col = tid >> 5;
    const uint32_t c_loc = tid & 31u;
    const uint32_t gw = w0 + win_col;
    if (gw < W) {
      const uint32_t g_q = gw * kAtomWinQ + r;
      if (g_q < N_atoms) {
        ob[static_cast<uint64_t>(g_q) * HD + h_off + c_loc] =
            aw_f32_to_bf16(smem.sO[r * kAtomWinOStr + win_col * 32u + c_loc]);
      }
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)scales_4h;
  (void)atom_pair_bias; (void)atom_mask; (void)out_base; (void)lse_out;
  (void)B; (void)N_atoms; (void)W; (void)H; (void)row_stride; (void)scale_log2e;
#endif
}

// Single-window packed 512 B/atom E4M3 Tensor-Core kernel (supports custom window tables,
// clamp_k_window == 1, and cross-sample bias sharing across B_PER_CTA in {4, 8}).
template <uint32_t B_PER_CTA>
__global__ void __launch_bounds__(128, 2) atom_window_attn_32x128_e4m3_singlewin_kernel(
    const uint8_t* __restrict__ q_base,
    const uint8_t* __restrict__ k_base,
    const uint8_t* __restrict__ v_base,
    const uint8_t* __restrict__ g_base,
    const float* __restrict__ scales_4h,
    const bf* __restrict__ atom_pair_bias,
    const int32_t* __restrict__ q_window_start,
    const int32_t* __restrict__ k_window_start,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H,
    uint64_t row_stride, uint8_t clamp_k_window, float scale_log2e) {
  static_assert(B_PER_CTA == 4u || B_PER_CTA == 8u, "B_PER_CTA must be 4 or 8");
  struct alignas(16) SmemE4m3B4 {
    uint32_t sBias[32u * 64u];  // 8,192 B
    uint4 sQ[4u][32u * 4u];     // 8,192 B
    uint4 sK[4u][32u * 4u];     // 8,192 B
    uint4 sV[4u][32u * 4u];     // 8,192 B
  };
  static_assert(sizeof(SmemE4m3B4) == kAtomWinSmemBytesE4m3B4, "SmemE4m3B4 must be 32 KiB");
  static_assert(sizeof(SmemE4m3B4) <= 49152u, "SmemE4m3B4 exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemE4m3B4 smem;

  const uint32_t w = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * B_PER_CTA;
  if (w >= W || h >= H || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t h_off = h * kAwD32;
  const uint32_t HD = H * kAwD32;

  const int32_t q_start = aw_resolve_q_start(w, q_window_start);
  const int32_t k_start = aw_resolve_k_start(w, N_atoms, clamp_k_window, k_window_start);

  const float q_sc = scales_4h ? scales_4h[0u * H + h] : 1.0f;
  const float k_sc = scales_4h ? scales_4h[1u * H + h] : 1.0f;
  const float v_sc = scales_4h ? scales_4h[2u * H + h] : 1.0f;
  const float g_sc = scales_4h ? scales_4h[3u * H + h] : 1.0f;
  const float qk_scale_log2e = scale_log2e * q_sc * k_sc;

  const bf* bias_g = atom_pair_bias + (static_cast<uint64_t>(w) * H + h) * (kAtomWinQ * kAtomWinK);
  uint4* sBias_u4 = reinterpret_cast<uint4*>(smem.sBias);
#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t idx = it * 128u + tid;
    aw_cp_async_16b_z(aw_smem_u32(&sBias_u4[aw_bias_u4_idx(idx >> 4, idx & 15u)]), bias_g + idx * 8u, true);
  }
  aw_cp_async_commit();

  uint32_t k_valid_bits[4];
#pragma unroll
  for (uint32_t kt = 0u; kt < 4u; ++kt) {
    const int32_t k_idx = k_start + static_cast<int32_t>(kt * 32u + lane);
    bool vk = (k_idx >= 0) && (static_cast<uint32_t>(k_idx) < N_atoms);
    if (vk && atom_mask) vk = (atom_mask[k_idx] != 0u);
    k_valid_bits[kt] = __ballot_sync(0xffffffffu, vk);
  }
  aw_cp_async_wait<0>();
  __syncthreads();

  constexpr uint32_t kNumWaves = B_PER_CTA / 4u;
#pragma unroll
  for (uint32_t wv = 0u; wv < kNumWaves; ++wv) {
    const uint32_t b = b_grp0 + wv * 4u + wid;
    if (b < B) {
      const uint64_t b_elem_off = static_cast<uint64_t>(b) * N_atoms * row_stride;
      const uint8_t* qb = q_base + b_elem_off;
      const uint8_t* kb = k_base + b_elem_off;
      const uint8_t* vb = v_base + b_elem_off;

      aw_decode_e4m3_tile_32x32(smem.sQ[wid], qb, q_start, N_atoms, row_stride, h_off, nullptr, false, lane);
      float o0[4][4] = {};
      float o1[4][4] = {};
      float m00 = -FLT_MAX, l00 = 0.0f, m01 = -FLT_MAX, l01 = 0.0f;
      float m10 = -FLT_MAX, l10 = 0.0f, m11 = -FLT_MAX, l11 = 0.0f;

#pragma unroll 1
      for (uint32_t kt = 0u; kt < 4u; ++kt) {
        const int32_t k_tile_start = k_start + static_cast<int32_t>(kt * 32u);
        aw_decode_e4m3_tile_32x32(smem.sK[wid], kb, k_tile_start, N_atoms, row_stride, h_off, atom_mask, true, lane);
        aw_decode_e4m3_tile_32x32(smem.sV[wid], vb, k_tile_start, N_atoms, row_stride, h_off, atom_mask, true, lane);
        __syncwarp();
        float s[4][4];
        uint32_t p0[2][4];
        uint32_t p1[2][4];
        aw_warp_qk_16x32(s, smem.sQ[wid], smem.sK[wid], 0u, lane, qk_scale_log2e);
        aw_warp_softmax_16x32(s, p0, o0, m00, l00, m01, l01, smem.sBias, 0u, kt, k_valid_bits[kt], lane);
        aw_warp_pv_16x32(o0, p0, smem.sV[wid], lane);

        aw_warp_qk_16x32(s, smem.sQ[wid], smem.sK[wid], 16u, lane, qk_scale_log2e);
        aw_warp_softmax_16x32(s, p1, o1, m10, l10, m11, l11, smem.sBias, 16u, kt, k_valid_bits[kt], lane);
        aw_warp_pv_16x32(o1, p1, smem.sV[wid], lane);
        __syncwarp();
      }

      const uint8_t* gb = g_base ? (g_base + b_elem_off) : nullptr;
      bf* ob = out_base + static_cast<uint64_t>(b) * N_atoms * HD;
      float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H + h) * N_atoms) : nullptr;
      const float inv00 = (l00 > 0.0f) ? (v_sc / l00) : 0.0f;
      const float inv01 = (l01 > 0.0f) ? (v_sc / l01) : 0.0f;
      const float inv10 = (l10 > 0.0f) ? (v_sc / l10) : 0.0f;
      const float inv11 = (l11 > 0.0f) ? (v_sc / l11) : 0.0f;
      const int32_t qr[4] = {
          q_start + static_cast<int32_t>(gid),
          q_start + static_cast<int32_t>(gid + 8u),
          q_start + static_cast<int32_t>(16u + gid),
          q_start + static_cast<int32_t>(24u + gid),
      };
      if (lse_b && tid4 == 0u) {
        if (qr[0] >= 0 && static_cast<uint32_t>(qr[0]) < N_atoms)
          lse_b[qr[0]] = (l00 > 0.0f) ? (m00 * kAwLn2 + __logf(l00)) : aw_neg_inf();
        if (qr[1] >= 0 && static_cast<uint32_t>(qr[1]) < N_atoms)
          lse_b[qr[1]] = (l01 > 0.0f) ? (m01 * kAwLn2 + __logf(l01)) : aw_neg_inf();
        if (qr[2] >= 0 && static_cast<uint32_t>(qr[2]) < N_atoms)
          lse_b[qr[2]] = (l10 > 0.0f) ? (m10 * kAwLn2 + __logf(l10)) : aw_neg_inf();
        if (qr[3] >= 0 && static_cast<uint32_t>(qr[3]) < N_atoms)
          lse_b[qr[3]] = (l11 > 0.0f) ? (m11 * kAwLn2 + __logf(l11)) : aw_neg_inf();
      }
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const uint32_t c0 = static_cast<uint32_t>(dt) * 8u + tid4 * 2u;
        const uint32_t d0 = h_off + c0;
        const uint32_t d1 = d0 + 1u;
        if (qr[0] >= 0 && static_cast<uint32_t>(qr[0]) < N_atoms) {
          const uint64_t go = static_cast<uint64_t>(qr[0]) * row_stride;
          const uint64_t oo = static_cast<uint64_t>(qr[0]) * HD;
          const float g0 = gb ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gb[go + d0]) * g_sc) : 1.0f;
          const float g1 = gb ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gb[go + d1]) * g_sc) : 1.0f;
          ob[oo + d0] = aw_f32_to_bf16(o0[dt][0] * inv00 * g0);
          ob[oo + d1] = aw_f32_to_bf16(o0[dt][1] * inv00 * g1);
        }
        if (qr[1] >= 0 && static_cast<uint32_t>(qr[1]) < N_atoms) {
          const uint64_t go = static_cast<uint64_t>(qr[1]) * row_stride;
          const uint64_t oo = static_cast<uint64_t>(qr[1]) * HD;
          const float g0 = gb ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gb[go + d0]) * g_sc) : 1.0f;
          const float g1 = gb ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gb[go + d1]) * g_sc) : 1.0f;
          ob[oo + d0] = aw_f32_to_bf16(o0[dt][2] * inv01 * g0);
          ob[oo + d1] = aw_f32_to_bf16(o0[dt][3] * inv01 * g1);
        }
        if (qr[2] >= 0 && static_cast<uint32_t>(qr[2]) < N_atoms) {
          const uint64_t go = static_cast<uint64_t>(qr[2]) * row_stride;
          const uint64_t oo = static_cast<uint64_t>(qr[2]) * HD;
          const float g0 = gb ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gb[go + d0]) * g_sc) : 1.0f;
          const float g1 = gb ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gb[go + d1]) * g_sc) : 1.0f;
          ob[oo + d0] = aw_f32_to_bf16(o1[dt][0] * inv10 * g0);
          ob[oo + d1] = aw_f32_to_bf16(o1[dt][1] * inv10 * g1);
        }
        if (qr[3] >= 0 && static_cast<uint32_t>(qr[3]) < N_atoms) {
          const uint64_t go = static_cast<uint64_t>(qr[3]) * row_stride;
          const uint64_t oo = static_cast<uint64_t>(qr[3]) * HD;
          const float g0 = gb ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gb[go + d0]) * g_sc) : 1.0f;
          const float g1 = gb ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gb[go + d1]) * g_sc) : 1.0f;
          ob[oo + d0] = aw_f32_to_bf16(o1[dt][2] * inv11 * g0);
          ob[oo + d1] = aw_f32_to_bf16(o1[dt][3] * inv11 * g1);
        }
      }
    }
    if constexpr (kNumWaves > 1u) {
      if (wv + 1u < kNumWaves) __syncthreads();
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)scales_4h;
  (void)atom_pair_bias; (void)q_window_start; (void)k_window_start; (void)atom_mask;
  (void)out_base; (void)lse_out; (void)B; (void)N_atoms; (void)W; (void)H;
  (void)row_stride; (void)clamp_k_window; (void)scale_log2e;
#endif
}

// Scalar v2 fallback supporting packed E4M3FN and D <= 64.
__global__ void __launch_bounds__(128) atom_window_attn_32x128_e4m3_scalar_kernel(
    const uint8_t* __restrict__ q_base,
    const uint8_t* __restrict__ k_base,
    const uint8_t* __restrict__ v_base,
    const uint8_t* __restrict__ g_base,
    const float* __restrict__ scales_4h,
    const bf* __restrict__ atom_pair_bias,
    const int32_t* __restrict__ q_window_start,
    const int32_t* __restrict__ k_window_start,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H, uint32_t D,
    uint64_t row_stride, uint8_t clamp_k_window, float scale) {
  const uint32_t w = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t b = blockIdx.z;
  if (w >= W || h >= H || b >= B) return;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t h_off = h * D;
  const uint32_t HD = H * D;
  const int32_t q_start = aw_resolve_q_start(w, q_window_start);
  const int32_t k_start = aw_resolve_k_start(w, N_atoms, clamp_k_window, k_window_start);
  const uint64_t b_off = static_cast<uint64_t>(b) * N_atoms * row_stride;
  const bf* bias_wh = atom_pair_bias + (static_cast<uint64_t>(w) * H + h) * (kAtomWinQ * kAtomWinK);
  float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H + h) * N_atoms) : nullptr;
  const float q_sc = scales_4h ? scales_4h[0u * H + h] : 1.0f;
  const float k_sc = scales_4h ? scales_4h[1u * H + h] : 1.0f;
  const float v_sc = scales_4h ? scales_4h[2u * H + h] : 1.0f;
  const float g_sc = scales_4h ? scales_4h[3u * H + h] : 1.0f;
  const float qk_scale = scale * q_sc * k_sc;

  for (uint32_t qr = wid; qr < kAtomWinQ; qr += 4u) {
    const int32_t q_idx = q_start + static_cast<int32_t>(qr);
    if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= N_atoms) continue;
    const uint8_t* qp = q_base + b_off + static_cast<uint64_t>(q_idx) * row_stride + h_off;
    const float q0 = (lane < D) ? (aw_e4m3fn_to_f32(qp[lane]) * qk_scale) : 0.0f;
    const float q1 = (lane + 32u < D) ? (aw_e4m3fn_to_f32(qp[lane + 32u]) * qk_scale) : 0.0f;
    const bf* bias_row = bias_wh + qr * kAtomWinK;

    float m = -FLT_MAX, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (uint32_t kc = 0u; kc < kAtomWinK; ++kc) {
      const int32_t k_idx = k_start + static_cast<int32_t>(kc);
      if (k_idx < 0 || static_cast<uint32_t>(k_idx) >= N_atoms) continue;
      if (atom_mask && atom_mask[k_idx] == 0u) continue;
      const uint64_t ko = b_off + static_cast<uint64_t>(k_idx) * row_stride + h_off;
      const uint8_t* kp = k_base + ko;
      const uint8_t* vp = v_base + ko;
      float dot = 0.0f;
      if (lane < D) dot = fmaf(q0, aw_e4m3fn_to_f32(kp[lane]), dot);
      if (lane + 32u < D) dot = fmaf(q1, aw_e4m3fn_to_f32(kp[lane + 32u]), dot);
      dot = aw_warp_sum(dot);
      const float sc = dot + aw_bf16_to_f32(bias_row[kc]);
      const float mn = fmaxf(m, sc);
      const float alpha = (l > 0.0f) ? expf(m - mn) : 0.0f;
      const float p = expf(sc - mn);
      l = l * alpha + p;
      a0 = fmaf(p, (lane < D) ? aw_e4m3fn_to_f32(vp[lane]) : 0.0f, a0 * alpha);
      a1 = fmaf(p, (lane + 32u < D) ? aw_e4m3fn_to_f32(vp[lane + 32u]) : 0.0f, a1 * alpha);
      m = mn;
    }

    const float inv_l = (l > 0.0f) ? (v_sc / l) : 0.0f;
    if (lse_b && lane == 0u) lse_b[q_idx] = (l > 0.0f) ? (m + logf(l)) : aw_neg_inf();
    bf* op = out_base + (static_cast<uint64_t>(b) * N_atoms + static_cast<uint32_t>(q_idx)) * HD + h_off;
    const uint8_t* gp = g_base ? (g_base + b_off + static_cast<uint64_t>(q_idx) * row_stride + h_off) : nullptr;
    if (lane < D) {
      const float g = gp ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gp[lane]) * g_sc) : 1.0f;
      op[lane] = aw_f32_to_bf16(a0 * inv_l * g);
    }
    if (lane + 32u < D) {
      const float g = gp ? aw_sigmoid_f32(aw_e4m3fn_to_f32(gp[lane + 32u]) * g_sc) : 1.0f;
      op[lane + 32u] = aw_f32_to_bf16(a1 * inv_l * g);
    }
  }
}

int32_t pf_atom_window_pack_qkvg_e4m3_launch(
    const PfAtomWindowAttnParams& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    uint8_t* qkvg_e4m3_out,
    float* scales_4h_out,
    uint8_t per_tensor,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.N_atoms == 0u || p.H == 0u || p.D == 0u) return AFM_PF_OK;
  if (!q_in || !qkvg_e4m3_out || !scales_4h_out) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t HD = p.H * p.D;
  const uint64_t row_stride = p.packed_qkvg ? (4ULL * HD) : static_cast<uint64_t>(HD);
  const bf* q_ptr = static_cast<const bf*>(q_in);
  const bf* k_ptr = p.packed_qkvg ? (q_ptr + HD) : static_cast<const bf*>(k_in);
  const bf* v_ptr = p.packed_qkvg ? (q_ptr + 2ULL * HD) : static_cast<const bf*>(v_in);
  const bf* g_ptr = p.has_gate ? (p.packed_qkvg ? (q_ptr + 3ULL * HD) : static_cast<const bf*>(g_in))
                               : nullptr;
  if (!k_ptr || !v_ptr) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t n_scales = 4u * p.H;
  const uint64_t BN = static_cast<uint64_t>(p.B) * p.N_atoms;
  aw_zero_scales_kernel<<<aw_grid_256(n_scales), 256u, 0, stream>>>(scales_4h_out, n_scales);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  const unsigned gx = aw_grid_256(BN * p.D);
  dim3 grid(gx > 256u ? 256u : gx, 4u, p.H);
  aw_qkvg_amax_kernel<<<grid, 256u, 0, stream>>>(
      q_ptr, k_ptr, v_ptr, g_ptr, scales_4h_out, BN, p.H, p.D, row_stride, per_tensor);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  aw_qkvg_quant_e4m3_kernel<<<aw_grid_256(BN * HD), 256u, 0, stream>>>(
      q_ptr, k_ptr, v_ptr, g_ptr, scales_4h_out, qkvg_e4m3_out, BN, p.H, p.D, row_stride);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  aw_finalize_e4m3_scales_kernel<<<aw_grid_256(n_scales), 256u, 0, stream>>>(
      scales_4h_out, n_scales);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_atom_window_attn_core_v2_launch(
    const PfAtomWindowAttnParams& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    const float* scales_4h,
    uint8_t qkvg_is_e4m3,
    uint8_t share_4win,
    const void* atom_pair_bias,
    const int32_t* q_window_start,
    const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    void* out,
    float* lse_out,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.N_atoms == 0u || p.H == 0u || p.D == 0u) return AFM_PF_OK;
  if (p.B > AFM_PF_MAX_BATCH || p.D > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (!q_in || !atom_pair_bias || !out) return AFM_PF_ERR_INVALID_ARG;
  if (qkvg_is_e4m3 && !scales_4h) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t W = (p.W > 0u) ? p.W : ((p.N_atoms + kAtomWinQ - 1u) / kAtomWinQ);
  const uint32_t HD = p.H * p.D;
  const bool packed = (qkvg_is_e4m3 != 0u) || (p.packed_qkvg != 0u);
  const uint64_t row_stride = packed ? (4ULL * HD) : static_cast<uint64_t>(HD);
  const float scale = (p.scale_override > 0.0f)
                          ? p.scale_override
                          : (1.0f / std::sqrt(static_cast<float>(p.D)));
  const float scale_log2e = scale * kAwLog2e;

  const bool default_centered = (q_window_start == nullptr) && (k_window_start == nullptr) &&
                                (p.clamp_k_window == 0u);
  const bool unpacked_aligned =
      aw_is_16b_aligned(q_in) &&
      (p.packed_qkvg || (k_in != nullptr && v_in != nullptr &&
                         aw_is_16b_aligned(k_in) && aw_is_16b_aligned(v_in))) &&
      ((row_stride & 7ULL) == 0ULL);
  const bool can_share_4win = (p.D == kAwD32) && default_centered &&
                              aw_is_16b_aligned(atom_pair_bias) &&
                              (qkvg_is_e4m3 || unpacked_aligned);
  // Live silicon (RTX PRO 6000): 4-win/e4m3_4win is ~2x slower than bf16_1win (0.109 vs 0.053 ms at N=8192).
  // Keep 1-win as the fast default (share_4win == 0u); engage 4-win only when explicitly requested (1u).
  const bool use_4win = (share_4win == 1u && can_share_4win);

  if (use_4win) {
    dim3 grid((W + kAtomWinShareCount - 1u) / kAtomWinShareCount, p.H, p.B);
    if (qkvg_is_e4m3) {
      const auto* qb = static_cast<const uint8_t*>(q_in);
      const uint8_t* gp = p.has_gate ? (qb + 3ULL * HD) : nullptr;
      atom_window_attn_4win_32x128_kernel<true><<<grid, 128u, 0, stream>>>(
          qb, qb + HD, qb + 2ULL * HD, gp, scales_4h,
          static_cast<const bf*>(atom_pair_bias), atom_mask_u8,
          static_cast<bf*>(out), lse_out, p.B, p.N_atoms, W, p.H, row_stride, scale_log2e);
    } else {
      const auto* qb = static_cast<const bf*>(q_in);
      const bf* kb = p.packed_qkvg ? (qb + HD) : static_cast<const bf*>(k_in);
      const bf* vb = p.packed_qkvg ? (qb + 2ULL * HD) : static_cast<const bf*>(v_in);
      const bf* gp = p.has_gate ? (p.packed_qkvg ? (qb + 3ULL * HD) : static_cast<const bf*>(g_in))
                                : nullptr;
      if (!kb || !vb) return AFM_PF_ERR_INVALID_ARG;
      atom_window_attn_4win_32x128_kernel<false><<<grid, 128u, 0, stream>>>(
          qb, kb, vb, gp, nullptr,
          static_cast<const bf*>(atom_pair_bias), atom_mask_u8,
          static_cast<bf*>(out), lse_out, p.B, p.N_atoms, W, p.H, row_stride, scale_log2e);
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  if (!qkvg_is_e4m3) {
    return pf_atom_window_attn_core_launch(
        p, q_in, k_in, v_in, g_in, atom_pair_bias,
        q_window_start, k_window_start, atom_mask_u8, out, lse_out, stream);
  }

  const auto* qb = static_cast<const uint8_t*>(q_in);
  const uint8_t* gp = p.has_gate ? (qb + 3ULL * HD) : nullptr;
  if (p.D == kAwD32 && aw_is_16b_aligned(atom_pair_bias)) {
    if (static_cast<uint64_t>(W) * p.H * ((p.B + 3u) / 4u) < 512ULL) {
      dim3 grid(W, p.H, (p.B + 3u) / 4u);
      atom_window_attn_32x128_e4m3_singlewin_kernel<4u><<<grid, 128u, 0, stream>>>(
          qb, qb + HD, qb + 2ULL * HD, gp, scales_4h,
          static_cast<const bf*>(atom_pair_bias),
          q_window_start, k_window_start, atom_mask_u8,
          static_cast<bf*>(out), lse_out,
          p.B, p.N_atoms, W, p.H, row_stride, p.clamp_k_window, scale_log2e);
    } else {
      dim3 grid(W, p.H, (p.B + 7u) / 8u);
      atom_window_attn_32x128_e4m3_singlewin_kernel<8u><<<grid, 128u, 0, stream>>>(
          qb, qb + HD, qb + 2ULL * HD, gp, scales_4h,
          static_cast<const bf*>(atom_pair_bias),
          q_window_start, k_window_start, atom_mask_u8,
          static_cast<bf*>(out), lse_out,
          p.B, p.N_atoms, W, p.H, row_stride, p.clamp_k_window, scale_log2e);
    }
  } else {
    dim3 grid(W, p.H, p.B);
    atom_window_attn_32x128_e4m3_scalar_kernel<<<grid, 128u, 0, stream>>>(
        qb, qb + HD, qb + 2ULL * HD, gp, scales_4h,
        static_cast<const bf*>(atom_pair_bias),
        q_window_start, k_window_start, atom_mask_u8,
        static_cast<bf*>(out), lse_out,
        p.B, p.N_atoms, W, p.H, p.D, row_stride, p.clamp_k_window, scale);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_atom_window_attn_fwd_v2_launch(
    const PfAtomWindowAttnParams& p,
    uint8_t use_e4m3_qkvg,
    uint8_t share_4win,
    const void* a_in,
    const void* z_atom_in,
    const void* atom_pair_bias_in,
    const int32_t* q_window_start,
    const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    void* a_out,
    void* save_bias_out,
    float* save_lse_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.N_atoms == 0u || p.H == 0u || p.D == 0u) return AFM_PF_OK;
  if (p.C_atom == 0u || !p.w_qkvg || !p.o_w || !a_in || !a_out) return AFM_PF_ERR_INVALID_ARG;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  const uint32_t W = (p.W > 0u) ? p.W : ((p.N_atoms + kAtomWinQ - 1u) / kAtomWinQ);
  const uint64_t BN = static_cast<uint64_t>(p.B) * p.N_atoms;
  const uint32_t HD = p.H * p.D;

  const uint64_t bias_b = atom_pair_bias_in
                              ? 0ULL
                              : pf_align256(static_cast<uint64_t>(W) * p.H * kAtomWinQ * kAtomWinK * 2ULL);
  const uint64_t qkvg_b = pf_align256(BN * 4ULL * HD * 2ULL);
  const uint64_t e4m3_b = use_e4m3_qkvg ? pf_align256(BN * 4ULL * HD) : 0ULL;
  const uint64_t scales_b = use_e4m3_qkvg ? pf_align256(static_cast<uint64_t>(4u * p.H) * 4ULL) : 0ULL;
  const uint64_t o_b = pf_align256(BN * HD * 2ULL);
  const uint64_t need = bias_b + qkvg_b + e4m3_b + scales_b + o_b;
  if (!scratch || scratch_bytes < need) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  const void* bias_src = atom_pair_bias_in;
  if (!bias_src) {
    if (!z_atom_in || !p.z_proj_w || p.C_atompair == 0u) return AFM_PF_ERR_INVALID_ARG;
    void* bias_buf = ws;
    ws += bias_b;
    const int32_t rc = pf_atom_window_pair_bias_proj_launch(p, z_atom_in, bias_buf, stream);
    if (rc != AFM_PF_OK) return rc;
    bias_src = bias_buf;
  }
  if (save_bias_out) {
    const uint64_t bsz = static_cast<uint64_t>(W) * p.H * kAtomWinQ * kAtomWinK * 2ULL;
    if (cudaMemcpyAsync(save_bias_out, bias_src, static_cast<size_t>(bsz),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }

  bf* qkvg = reinterpret_cast<bf*>(ws);
  ws += qkvg_b;
  uint8_t* qkvg_e4m3 = nullptr;
  float* scales_4h = nullptr;
  if (use_e4m3_qkvg) {
    qkvg_e4m3 = ws;
    ws += e4m3_b;
    scales_4h = reinterpret_cast<float*>(ws);
    ws += scales_b;
  }
  bf* o_attn = reinterpret_cast<bf*>(ws);

  int32_t rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(BN), static_cast<int>(4u * HD), static_cast<int>(p.C_atom),
      a_in, static_cast<int>(p.C_atom), p.w_qkvg, static_cast<int>(p.C_atom),
      qkvg, static_cast<int>(4u * HD));
  if (rc != AFM_PF_OK) return rc;

  if (p.q_b || p.g_b) {
    aw_add_qg_bias_kernel<<<aw_grid_256(BN * HD), 256u, 0, stream>>>(
        qkvg, p.q_b, p.g_b, BN, HD);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }

  PfAtomWindowAttnParams core_p = p;
  core_p.W = W;
  core_p.packed_qkvg = 1u;
  if (use_e4m3_qkvg) {
    rc = pf_atom_window_pack_qkvg_e4m3_launch(
        core_p, qkvg, nullptr, nullptr, nullptr, qkvg_e4m3, scales_4h, 0u, stream);
    if (rc != AFM_PF_OK) return rc;
    rc = pf_atom_window_attn_core_v2_launch(
        core_p, qkvg_e4m3, nullptr, nullptr, nullptr, scales_4h, 1u, share_4win,
        bias_src, q_window_start, k_window_start, atom_mask_u8, o_attn, save_lse_out, stream);
  } else {
    rc = pf_atom_window_attn_core_v2_launch(
        core_p, qkvg, nullptr, nullptr, nullptr, nullptr, 0u, share_4win,
        bias_src, q_window_start, k_window_start, atom_mask_u8, o_attn, save_lse_out, stream);
  }
  if (rc != AFM_PF_OK) return rc;

  rc = pf_rm_gemm_nt_bf16(
      h, static_cast<int>(BN), static_cast<int>(p.C_atom), static_cast<int>(HD),
      o_attn, static_cast<int>(HD), p.o_w, static_cast<int>(HD),
      a_out, static_cast<int>(p.C_atom));
  if (rc != AFM_PF_OK) return rc;

  if (p.o_b) {
    aw_add_o_bias_kernel<<<aw_grid_256(BN * p.C_atom), 256u, 0, stream>>>(
        static_cast<bf*>(a_out), p.o_b, BN, p.C_atom);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

// ===========================================================================
// W11: Multi-Block Precomputed Biases, AF3-Family Atom Window Transformer
//      (incl. Dual-AdaLN CHAINED/PARALLEL, D=36->48/48 TC, Double-Gate FFN),
//      Biohub ESMFold2 +-64 SWA + 3D-RoPE Atom Transformer, & Deterministic
//      Atomic-Free CSR Atom <-> Token Pool / Broadcast
// ===========================================================================

namespace {

inline constexpr uint32_t kAwBiasPackMaxBlocks = 8u;

struct AwBiasDescPack {
  const float* ln_z_s[kAwBiasPackMaxBlocks];
  const float* ln_z_b[kAwBiasPackMaxBlocks];
  const bf* z_proj_w[kAwBiasPackMaxBlocks];
  const float* z_proj_b[kAwBiasPackMaxBlocks];
};

// Multi-block fused atom pair bias precompute (reads z_atom ONCE across all blocks!).
// Grid: (W, 32), Block: 128 threads (4 warps x 32 keys). SMEM: 3 KiB <= 48 KiB.
__global__ void __launch_bounds__(128) aw_precompute_window_biases_mb_kernel(
    const bf* __restrict__ z_atom,      // [W, 32, 128, C_ap]
    AwBiasDescPack desc,
    bf* __restrict__ biases_out,        // [n_blocks, W, H, 32, 128]
    uint32_t W,
    uint32_t H,
    uint32_t C_ap,
    uint32_t n_blocks,
    uint8_t norm_kind,
    uint8_t has_scale,
    uint8_t has_offset,
    float eps_z) {
  __shared__ float s_w[4][128];

  const uint32_t w = blockIdx.x;
  const uint32_t q = blockIdx.y;
  if (w >= W || q >= kAtomWinQ) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t row_base = (static_cast<uint64_t>(w) * kAtomWinQ + q) * kAtomWinK;
  const uint64_t blk_stride = static_cast<uint64_t>(W) * H * kAtomWinQ * kAtomWinK;
  const float inv_c = 1.0f / static_cast<float>(C_ap);

  for (uint32_t kt = 0u; kt < 32u; ++kt) {
    const uint32_t k = wid * 32u + kt;
    const bf* zr = z_atom + (row_base + k) * C_ap;
    float zv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum = 0.0f;
    float sum_sq = 0.0f;
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
      const uint32_t c = it * 32u + lane;
      if (c < C_ap) {
        const float v = aw_bf16_to_f32(zr[c]);
        zv[it] = v;
        sum += v;
        sum_sq = fmaf(v, v, sum_sq);
      }
    }
    float mean = 0.0f;
    float rstd = 1.0f;
    if (norm_kind != AFM_PF_NORM_IDENTITY) {
      const float tot_s = (norm_kind == AFM_PF_NORM_LN) ? aw_warp_sum(sum) : 0.0f;
      const float tot_sq = aw_warp_sum(sum_sq);
      mean = (norm_kind == AFM_PF_NORM_LN) ? (tot_s * inv_c) : 0.0f;
      const float var = (norm_kind == AFM_PF_NORM_LN)
                            ? fmaxf(tot_sq * inv_c - mean * mean, 0.0f)
                            : (tot_sq * inv_c);
      rstd = rsqrtf(var + eps_z);
#pragma unroll
      for (uint32_t it = 0u; it < 4u; ++it) {
        if (it * 32u + lane < C_ap) zv[it] = (zv[it] - mean) * rstd;
      }
    }

    for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
      const float* ln_s = desc.ln_z_s[blk];
      const float* ln_b = desc.ln_z_b[blk];
      const bf* w_b = desc.z_proj_w[blk];
      const float* bias_b = desc.z_proj_b[blk];
      bf* b_out = biases_out + static_cast<uint64_t>(blk) * blk_stride;

      for (uint32_t h0 = 0u; h0 < H; h0 += 4u) {
        const uint32_t nh = (H - h0 < 4u) ? (H - h0) : 4u;
        for (uint32_t idx = tid; idx < nh * C_ap; idx += 128u) {
          const uint32_t dh = idx / C_ap;
          const uint32_t c = idx - dh * C_ap;
          s_w[dh][c] = aw_bf16_to_f32(w_b[static_cast<uint64_t>(h0 + dh) * C_ap + c]);
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
          const uint32_t c = it * 32u + lane;
          if (c < C_ap) {
            float zn = zv[it];
            if (norm_kind != AFM_PF_NORM_IDENTITY) {
              if (has_scale && ln_s) zn *= ln_s[c];
              if (has_offset && ln_b) zn += ln_b[c];
            }
#pragma unroll
            for (uint32_t dh = 0u; dh < 4u; ++dh) {
              if (dh < nh) acc[dh] = fmaf(zn, s_w[dh][c], acc[dh]);
            }
          }
        }
        for (uint32_t dh = 0u; dh < nh; ++dh) {
          const float dot = aw_warp_sum(acc[dh]) + (bias_b ? bias_b[h0 + dh] : 0.0f);
          if (lane == 0u) {
            b_out[((static_cast<uint64_t>(w) * H + (h0 + dh)) * kAtomWinQ + q) * kAtomWinK + k] =
                aw_f32_to_bf16(dot);
          }
        }
        __syncthreads();
      }
    }
  }
}

// Warp-cooperative 6-chunk swizzle for D=48 (row = 96 B = 6 x uint4; bijective & conflict-free).
__device__ __forceinline__ uint32_t aw_swz6(uint32_t row, uint32_t c8) {
  return row * 6u + (c8 ^ ((row >> 2) & 1u));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ void aw_cp_async_tile_32x48(
    uint4* dst_s,
    const bf* g_base,
    int32_t row_start,
    uint32_t N_atoms,
    uint64_t row_stride,
    uint32_t h_off,
    const uint8_t* atom_mask,
    bool apply_mask,
    uint32_t lane) {
  for (uint32_t idx = lane; idx < 32u * 6u; idx += 32u) {
    const uint32_t r = idx / 6u;
    const uint32_t c8 = idx - r * 6u;
    const int32_t g_row = row_start + static_cast<int32_t>(r);
    bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    if (valid && apply_mask && atom_mask) valid = (atom_mask[g_row] != 0u);
    const bf* src = valid ? (g_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                          : g_base;
    aw_cp_async_16b_z(aw_smem_u32(&dst_s[aw_swz6(r, c8)]), src, valid);
  }
}

__device__ __forceinline__ void aw_warp_qk_16x32_d48(
    float (&s)[4][4],
    const uint4* sQ_b,
    const uint4* sK_b,
    uint32_t q_row0,
    uint32_t lane,
    float scale_log2e) {
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
  const uint32_t bt_n = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t bt_k8 = (lane >> 3) & 1u;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
  }
#pragma unroll
  for (uint32_t k16 = 0u; k16 < 3u; ++k16) {
    uint32_t af[4];
    aw_ldmatrix_x4(af, aw_smem_u32(&sQ_b[aw_swz6(q_row0 + lm_r, k16 * 2u + lm_c8)]));
    const uint32_t kc8 = k16 * 2u + bt_k8;
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bp[4];
      aw_ldmatrix_x4(bp, aw_smem_u32(&sK_b[aw_swz6(static_cast<uint32_t>(np) * 16u + bt_n, kc8)]));
      aw_mma_m16n8k16(s[np * 2 + 0], af, bp[0], bp[1]);
      aw_mma_m16n8k16(s[np * 2 + 1], af, bp[2], bp[3]);
    }
  }
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    s[nt][0] *= scale_log2e;
    s[nt][1] *= scale_log2e;
    s[nt][2] *= scale_log2e;
    s[nt][3] *= scale_log2e;
  }
}

__device__ __forceinline__ void aw_warp_softmax_16x32_d48(
    float (&s)[4][4],
    uint32_t (&p_frag)[2][4],
    float (&o)[6][4],
    float& m0, float& l0,
    float& m1, float& l1,
    const uint32_t* sBias_u32,
    uint32_t q_row0,
    uint32_t kt,
    uint32_t k_valid_bits,
    uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = q_row0 + gid;
  const uint32_t r1 = q_row0 + gid + 8u;

  float rm0 = -FLT_MAX;
  float rm1 = -FLT_MAX;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t k_loc = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const uint32_t c_u32 = kt * 16u + static_cast<uint32_t>(nt) * 4u + tid4;
    const uint32_t b0_p = sBias_u32[aw_bias_u32_idx(r0, c_u32)];
    const uint32_t b1_p = sBias_u32[aw_bias_u32_idx(r1, c_u32)];
    const bool v0 = ((k_valid_bits >> (k_loc + 0u)) & 1u) != 0u;
    const bool v1 = ((k_valid_bits >> (k_loc + 1u)) & 1u) != 0u;
    s[nt][0] = v0 ? (s[nt][0] + aw_bf16_lo(b0_p) * kAwLog2e) : -FLT_MAX;
    s[nt][1] = v1 ? (s[nt][1] + aw_bf16_hi(b0_p) * kAwLog2e) : -FLT_MAX;
    s[nt][2] = v0 ? (s[nt][2] + aw_bf16_lo(b1_p) * kAwLog2e) : -FLT_MAX;
    s[nt][3] = v1 ? (s[nt][3] + aw_bf16_hi(b1_p) * kAwLog2e) : -FLT_MAX;
    rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
    rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
  }
  rm0 = aw_shfl_max4(rm0);
  rm1 = aw_shfl_max4(rm1);

  const float mn0 = fmaxf(m0, rm0);
  const float mn1 = fmaxf(m1, rm1);
  const bool live0 = (mn0 > -0.5f * FLT_MAX);
  const bool live1 = (mn1 > -0.5f * FLT_MAX);
  const float a0 = (live0 && l0 > 0.0f) ? aw_exp2_approx(m0 - mn0) : 0.0f;
  const float a1 = (live1 && l1 > 0.0f) ? aw_exp2_approx(m1 - mn1) : 0.0f;
  if (live0) m0 = mn0;
  if (live1) m1 = mn1;

#pragma unroll
  for (int dt = 0; dt < 6; ++dt) {
    o[dt][0] *= a0; o[dt][1] *= a0;
    o[dt][2] *= a1; o[dt][3] *= a1;
  }

  float ls0 = 0.0f, ls1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t k_loc = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const bool v0 = ((k_valid_bits >> (k_loc + 0u)) & 1u) != 0u;
    const bool v1 = ((k_valid_bits >> (k_loc + 1u)) & 1u) != 0u;
    const float p0 = (live0 && v0) ? aw_exp2_approx(s[nt][0] - m0) : 0.0f;
    const float p1 = (live0 && v1) ? aw_exp2_approx(s[nt][1] - m0) : 0.0f;
    const float p2 = (live1 && v0) ? aw_exp2_approx(s[nt][2] - m1) : 0.0f;
    const float p3 = (live1 && v1) ? aw_exp2_approx(s[nt][3] - m1) : 0.0f;
    ls0 += p0 + p1;
    ls1 += p2 + p3;
    s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
  }
  l0 = l0 * a0 + aw_shfl_sum4(ls0);
  l1 = l1 * a1 + aw_shfl_sum4(ls1);

#pragma unroll
  for (int k16 = 0; k16 < 2; ++k16) {
    const int n0 = k16 * 2 + 0;
    const int n1 = k16 * 2 + 1;
    p_frag[k16][0] = aw_pack_bf16x2(s[n0][0], s[n0][1]);
    p_frag[k16][1] = aw_pack_bf16x2(s[n0][2], s[n0][3]);
    p_frag[k16][2] = aw_pack_bf16x2(s[n1][0], s[n1][1]);
    p_frag[k16][3] = aw_pack_bf16x2(s[n1][2], s[n1][3]);
  }
}

__device__ __forceinline__ void aw_warp_pv_16x32_d48(
    float (&o)[6][4],
    const uint32_t (&p_frag)[2][4],
    const uint4* sV_b,
    uint32_t lane) {
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
#pragma unroll
  for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
#pragma unroll
    for (int np = 0; np < 3; ++np) {
      uint32_t bp[4];
      aw_ldmatrix_x4_trans(
          bp, aw_smem_u32(&sV_b[aw_swz6(k16 * 16u + lm_r, static_cast<uint32_t>(np) * 2u + lm_c8)]));
      aw_mma_m16n8k16(o[np * 2 + 0], p_frag[k16], bp[0], bp[1]);
      aw_mma_m16n8k16(o[np * 2 + 1], p_frag[k16], bp[2], bp[3]);
    }
  }
}

// Row-specific inclusive +-half_window softmax over S[16, 32] (no pair bias, ESMFold2 SWA).
__device__ __forceinline__ void aw_warp_softmax_16x32_swa(
    float (&s)[4][4],
    uint32_t (&p_frag)[2][4],
    float (&o)[4][4],
    float& m0, float& l0,
    float& m1, float& l1,
    int32_t q_abs0,
    int32_t k_tile_start,
    int32_t half_window,
    bool q0_valid,
    bool q1_valid,
    uint32_t k_valid_bits,
    uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const int32_t r0 = q_abs0 + static_cast<int32_t>(gid);
  const int32_t r1 = r0 + 8;

  float rm0 = -FLT_MAX;
  float rm1 = -FLT_MAX;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t k_loc = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const int32_t k0 = k_tile_start + static_cast<int32_t>(k_loc);
    const int32_t k1 = k0 + 1;
    const bool kv0 = ((k_valid_bits >> (k_loc + 0u)) & 1u) != 0u;
    const bool kv1 = ((k_valid_bits >> (k_loc + 1u)) & 1u) != 0u;
    const int32_t d00 = r0 - k0;
    const int32_t d01 = r0 - k1;
    const int32_t d10 = r1 - k0;
    const int32_t d11 = r1 - k1;
    const bool v00 = q0_valid && kv0 && (d00 >= -half_window) && (d00 <= half_window);
    const bool v01 = q0_valid && kv1 && (d01 >= -half_window) && (d01 <= half_window);
    const bool v10 = q1_valid && kv0 && (d10 >= -half_window) && (d10 <= half_window);
    const bool v11 = q1_valid && kv1 && (d11 >= -half_window) && (d11 <= half_window);
    s[nt][0] = v00 ? s[nt][0] : -FLT_MAX;
    s[nt][1] = v01 ? s[nt][1] : -FLT_MAX;
    s[nt][2] = v10 ? s[nt][2] : -FLT_MAX;
    s[nt][3] = v11 ? s[nt][3] : -FLT_MAX;
    rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
    rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
  }
  rm0 = aw_shfl_max4(rm0);
  rm1 = aw_shfl_max4(rm1);

  const float mn0 = fmaxf(m0, rm0);
  const float mn1 = fmaxf(m1, rm1);
  const bool live0 = q0_valid && (mn0 > -0.5f * FLT_MAX);
  const bool live1 = q1_valid && (mn1 > -0.5f * FLT_MAX);
  const float a0 = (live0 && l0 > 0.0f) ? aw_exp2_approx(m0 - mn0) : 0.0f;
  const float a1 = (live1 && l1 > 0.0f) ? aw_exp2_approx(m1 - mn1) : 0.0f;
  if (live0) m0 = mn0;
  if (live1) m1 = mn1;

#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    o[dt][0] *= a0; o[dt][1] *= a0;
    o[dt][2] *= a1; o[dt][3] *= a1;
  }

  float ls0 = 0.0f, ls1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t k_loc = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const int32_t k0 = k_tile_start + static_cast<int32_t>(k_loc);
    const int32_t k1 = k0 + 1;
    const bool kv0 = ((k_valid_bits >> (k_loc + 0u)) & 1u) != 0u;
    const bool kv1 = ((k_valid_bits >> (k_loc + 1u)) & 1u) != 0u;
    const int32_t d00 = r0 - k0;
    const int32_t d01 = r0 - k1;
    const int32_t d10 = r1 - k0;
    const int32_t d11 = r1 - k1;
    const bool v00 = live0 && kv0 && (d00 >= -half_window) && (d00 <= half_window);
    const bool v01 = live0 && kv1 && (d01 >= -half_window) && (d01 <= half_window);
    const bool v10 = live1 && kv0 && (d10 >= -half_window) && (d10 <= half_window);
    const bool v11 = live1 && kv1 && (d11 >= -half_window) && (d11 <= half_window);
    const float p0 = v00 ? aw_exp2_approx(s[nt][0] - m0) : 0.0f;
    const float p1 = v01 ? aw_exp2_approx(s[nt][1] - m0) : 0.0f;
    const float p2 = v10 ? aw_exp2_approx(s[nt][2] - m1) : 0.0f;
    const float p3 = v11 ? aw_exp2_approx(s[nt][3] - m1) : 0.0f;
    ls0 += p0 + p1;
    ls1 += p2 + p3;
    s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
  }
  l0 = l0 * a0 + aw_shfl_sum4(ls0);
  l1 = l1 * a1 + aw_shfl_sum4(ls1);

#pragma unroll
  for (int k16 = 0; k16 < 2; ++k16) {
    const int n0 = k16 * 2 + 0;
    const int n1 = k16 * 2 + 1;
    p_frag[k16][0] = aw_pack_bf16x2(s[n0][0], s[n0][1]);
    p_frag[k16][1] = aw_pack_bf16x2(s[n0][2], s[n0][3]);
    p_frag[k16][2] = aw_pack_bf16x2(s[n1][0], s[n1][1]);
    p_frag[k16][3] = aw_pack_bf16x2(s[n1][2], s[n1][3]);
  }
}

#endif  // __CUDA_ARCH__ >= 800

// Native D=48 Tensor-Core 32x128 AtomWindowAttention (B == 1 split-K, 48,640 B <= 48 KiB).
__global__ void __launch_bounds__(128, 1) atom_window_attn_32x128_d48_b1_fwd_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const bf* __restrict__ atom_pair_bias,
    const int32_t* __restrict__ q_window_start,
    const int32_t* __restrict__ k_window_start,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t N_atoms, uint32_t W, uint32_t H,
    uint64_t row_stride, uint8_t clamp_k_window, float scale_log2e) {
  struct alignas(16) SmemD48B1 {
    uint32_t sBias[32u * 64u];    //  8,192 B
    uint4 sQ[32u * 6u];           //  3,072 B
    uint4 sK[128u * 6u];          // 12,288 B
    uint4 sV[128u * 6u];          // 12,288 B
    float sM[2u][2u][16u];        //    256 B
    float sL[2u][2u][16u];        //    256 B
    float sO[2u][2u][16u * 48u];  // 12,288 B
  };
  static_assert(sizeof(SmemD48B1) == kAtomWinSmemBytesD48B1, "SmemD48B1 must be 48,640 B");
  static_assert(sizeof(SmemD48B1) <= 49152u, "SmemD48B1 exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemD48B1 smem;

  const uint32_t w = blockIdx.x;
  const uint32_t h = blockIdx.y;
  if (w >= W || h >= H) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t qm = wid >> 1;
  const uint32_t kh = wid & 1u;
  const uint32_t h_off = h * kAtomWinD48;
  const uint32_t HD = H * kAtomWinD48;

  const int32_t q_start = aw_resolve_q_start(w, q_window_start);
  const int32_t k_start = aw_resolve_k_start(w, N_atoms, clamp_k_window, k_window_start);

  const bf* bias_g = atom_pair_bias + (static_cast<uint64_t>(w) * H + h) * (kAtomWinQ * kAtomWinK);
  uint4* sBias_u4 = reinterpret_cast<uint4*>(smem.sBias);
#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t idx = it * 128u + tid;
    aw_cp_async_16b_z(
        aw_smem_u32(&sBias_u4[aw_bias_u4_idx(idx >> 4, idx & 15u)]), bias_g + idx * 8u, true);
  }
  for (uint32_t idx = tid; idx < 32u * 6u; idx += 128u) {
    const uint32_t r = idx / 6u;
    const uint32_t c8 = idx - r * 6u;
    const int32_t g_row = q_start + static_cast<int32_t>(r);
    const bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    const bf* src = valid ? (q_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                          : q_base;
    aw_cp_async_16b_z(aw_smem_u32(&smem.sQ[aw_swz6(r, c8)]), src, valid);
  }
  for (uint32_t idx = tid; idx < 128u * 6u; idx += 128u) {
    const uint32_t r = idx / 6u;
    const uint32_t c8 = idx - r * 6u;
    const int32_t g_row = k_start + static_cast<int32_t>(r);
    bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    if (valid && atom_mask) valid = (atom_mask[g_row] != 0u);
    const bf* k_src = valid ? (k_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                            : k_base;
    const bf* v_src = valid ? (v_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                            : v_base;
    aw_cp_async_16b_z(aw_smem_u32(&smem.sK[aw_swz6(r, c8)]), k_src, valid);
    aw_cp_async_16b_z(aw_smem_u32(&smem.sV[aw_swz6(r, c8)]), v_src, valid);
  }
  aw_cp_async_commit();

  uint32_t k_valid_bits[2];
#pragma unroll
  for (uint32_t sub = 0u; sub < 2u; ++sub) {
    const uint32_t kt = kh * 2u + sub;
    const int32_t k_idx = k_start + static_cast<int32_t>(kt * 32u + lane);
    bool vk = (k_idx >= 0) && (static_cast<uint32_t>(k_idx) < N_atoms);
    if (vk && atom_mask) vk = (atom_mask[k_idx] != 0u);
    k_valid_bits[sub] = __ballot_sync(0xffffffffu, vk);
  }
  aw_cp_async_wait<0>();
  __syncthreads();

  float o[6][4] = {};
  float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
#pragma unroll
  for (uint32_t sub = 0u; sub < 2u; ++sub) {
    const uint32_t kt = kh * 2u + sub;
    float s[4][4];
    uint32_t p_frag[2][4];
    aw_warp_qk_16x32_d48(s, smem.sQ, smem.sK + kt * (32u * 6u), qm * 16u, lane, scale_log2e);
    aw_warp_softmax_16x32_d48(
        s, p_frag, o, m0, l0, m1, l1, smem.sBias, qm * 16u, kt, k_valid_bits[sub], lane);
    aw_warp_pv_16x32_d48(o, p_frag, smem.sV + kt * (32u * 6u), lane);
  }

  if (tid4 == 0u) {
    smem.sM[qm][kh][gid] = m0;
    smem.sM[qm][kh][gid + 8u] = m1;
    smem.sL[qm][kh][gid] = l0;
    smem.sL[qm][kh][gid + 8u] = l1;
  }
#pragma unroll
  for (int dt = 0; dt < 6; ++dt) {
    const uint32_t c0 = static_cast<uint32_t>(dt) * 8u + tid4 * 2u;
    smem.sO[qm][kh][gid * kAtomWinD48 + c0 + 0u] = o[dt][0];
    smem.sO[qm][kh][gid * kAtomWinD48 + c0 + 1u] = o[dt][1];
    smem.sO[qm][kh][(gid + 8u) * kAtomWinD48 + c0 + 0u] = o[dt][2];
    smem.sO[qm][kh][(gid + 8u) * kAtomWinD48 + c0 + 1u] = o[dt][3];
  }
  __syncthreads();

  if (kh == 0u) {
    float* lse_b = lse_out ? (lse_out + static_cast<uint64_t>(h) * N_atoms) : nullptr;
#pragma unroll
    for (uint32_t r_loc = 0u; r_loc < 16u; ++r_loc) {
      const int32_t q_idx = q_start + static_cast<int32_t>(qm * 16u + r_loc);
      if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= N_atoms) continue;
      const float ma = smem.sM[qm][0][r_loc];
      const float la = smem.sL[qm][0][r_loc];
      const float mb = smem.sM[qm][1][r_loc];
      const float lb = smem.sL[qm][1][r_loc];
      const float mn = fmaxf(ma, mb);
      const bool live = (mn > -0.5f * FLT_MAX);
      const float wa = (live && la > 0.0f) ? aw_exp2_approx(ma - mn) : 0.0f;
      const float wb = (live && lb > 0.0f) ? aw_exp2_approx(mb - mn) : 0.0f;
      const float lt = la * wa + lb * wb;
      const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
      if (lse_b && lane == 0u) {
        lse_b[q_idx] = (lt > 0.0f) ? (mn * kAwLn2 + __logf(lt)) : aw_neg_inf();
      }
      for (uint32_t d = lane; d < kAtomWinD48; d += 32u) {
        const float ov = (smem.sO[qm][0][r_loc * kAtomWinD48 + d] * wa +
                          smem.sO[qm][1][r_loc * kAtomWinD48 + d] * wb) * inv_l;
        const float gv = g_base
                             ? aw_sigmoid_f32(aw_bf16_to_f32(
                                   g_base[static_cast<uint64_t>(q_idx) * row_stride + h_off + d]))
                             : 1.0f;
        out_base[static_cast<uint64_t>(q_idx) * HD + h_off + d] = aw_f32_to_bf16(ov * gv);
      }
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)atom_pair_bias;
  (void)q_window_start; (void)k_window_start; (void)atom_mask;
  (void)out_base; (void)lse_out; (void)N_atoms; (void)W; (void)H;
  (void)row_stride; (void)clamp_k_window; (void)scale_log2e;
#endif
}

// Native D=48 Tensor-Core 32x128 AtomWindowAttention (B >= 2, 4 samples/CTA, 45,056 B <= 48 KiB).
__global__ void __launch_bounds__(128, 1) atom_window_attn_32x128_d48_b4_fwd_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const bf* __restrict__ atom_pair_bias,
    const int32_t* __restrict__ q_window_start,
    const int32_t* __restrict__ k_window_start,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H,
    uint64_t row_stride, uint8_t clamp_k_window, float scale_log2e) {
  struct alignas(16) SmemD48B4 {
    uint32_t sBias[32u * 64u];  //  8,192 B
    uint4 sQ[4u][32u * 6u];     // 12,288 B
    uint4 sK[4u][32u * 6u];     // 12,288 B
    uint4 sV[4u][32u * 6u];     // 12,288 B
  };
  static_assert(sizeof(SmemD48B4) == kAtomWinSmemBytesD48B4, "SmemD48B4 must be 45,056 B");
  static_assert(sizeof(SmemD48B4) <= 49152u, "SmemD48B4 exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemD48B4 smem;

  const uint32_t w = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * 4u;
  if (w >= W || h >= H || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t h_off = h * kAtomWinD48;
  const uint32_t HD = H * kAtomWinD48;

  const int32_t q_start = aw_resolve_q_start(w, q_window_start);
  const int32_t k_start = aw_resolve_k_start(w, N_atoms, clamp_k_window, k_window_start);

  const bf* bias_g = atom_pair_bias + (static_cast<uint64_t>(w) * H + h) * (kAtomWinQ * kAtomWinK);
  uint4* sBias_u4 = reinterpret_cast<uint4*>(smem.sBias);
#pragma unroll
  for (uint32_t it = 0u; it < 4u; ++it) {
    const uint32_t idx = it * 128u + tid;
    aw_cp_async_16b_z(
        aw_smem_u32(&sBias_u4[aw_bias_u4_idx(idx >> 4, idx & 15u)]), bias_g + idx * 8u, true);
  }
  aw_cp_async_commit();

  uint32_t k_valid_bits[4];
#pragma unroll
  for (uint32_t kt = 0u; kt < 4u; ++kt) {
    const int32_t k_idx = k_start + static_cast<int32_t>(kt * 32u + lane);
    bool vk = (k_idx >= 0) && (static_cast<uint32_t>(k_idx) < N_atoms);
    if (vk && atom_mask) vk = (atom_mask[k_idx] != 0u);
    k_valid_bits[kt] = __ballot_sync(0xffffffffu, vk);
  }
  aw_cp_async_wait<0>();
  __syncthreads();

  const uint32_t b = b_grp0 + wid;
  if (b >= B) return;

  const uint64_t b_elem_off = static_cast<uint64_t>(b) * N_atoms * row_stride;
  const bf* qb = q_base + b_elem_off;
  const bf* kb = k_base + b_elem_off;
  const bf* vb = v_base + b_elem_off;

  aw_cp_async_tile_32x48(smem.sQ[wid], qb, q_start, N_atoms, row_stride, h_off, nullptr, false, lane);
  aw_cp_async_tile_32x48(smem.sK[wid], kb, k_start, N_atoms, row_stride, h_off, atom_mask, true, lane);
  aw_cp_async_commit();
  aw_cp_async_wait<0>();
  __syncwarp();

  float o0[6][4] = {};
  float o1[6][4] = {};
  float m00 = -FLT_MAX, l00 = 0.0f, m01 = -FLT_MAX, l01 = 0.0f;
  float m10 = -FLT_MAX, l10 = 0.0f, m11 = -FLT_MAX, l11 = 0.0f;

#pragma unroll 1
  for (uint32_t kt = 0u; kt < 4u; ++kt) {
    const int32_t k_tile_start = k_start + static_cast<int32_t>(kt * 32u);
    aw_cp_async_tile_32x48(
        smem.sV[wid], vb, k_tile_start, N_atoms, row_stride, h_off, atom_mask, true, lane);
    aw_cp_async_commit();

    uint32_t p0[2][4];
    uint32_t p1[2][4];
    {
      float s[4][4];
      aw_warp_qk_16x32_d48(s, smem.sQ[wid], smem.sK[wid], 0u, lane, scale_log2e);
      aw_warp_softmax_16x32_d48(
          s, p0, o0, m00, l00, m01, l01, smem.sBias, 0u, kt, k_valid_bits[kt], lane);
      aw_warp_qk_16x32_d48(s, smem.sQ[wid], smem.sK[wid], 16u, lane, scale_log2e);
      aw_warp_softmax_16x32_d48(
          s, p1, o1, m10, l10, m11, l11, smem.sBias, 16u, kt, k_valid_bits[kt], lane);
    }
    __syncwarp();
    aw_cp_async_wait<0>();
    __syncwarp();
    if (kt + 1u < 4u) {
      aw_cp_async_tile_32x48(
          smem.sK[wid], kb, k_tile_start + 32, N_atoms, row_stride, h_off, atom_mask, true, lane);
      aw_cp_async_commit();
    }
    aw_warp_pv_16x32_d48(o0, p0, smem.sV[wid], lane);
    aw_warp_pv_16x32_d48(o1, p1, smem.sV[wid], lane);
    __syncwarp();
    if (kt + 1u < 4u) {
      aw_cp_async_wait<0>();
      __syncwarp();
    }
  }

  const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
  bf* ob = out_base + static_cast<uint64_t>(b) * N_atoms * HD;
  float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H + h) * N_atoms) : nullptr;
  const float inv00 = (l00 > 0.0f) ? (1.0f / l00) : 0.0f;
  const float inv01 = (l01 > 0.0f) ? (1.0f / l01) : 0.0f;
  const float inv10 = (l10 > 0.0f) ? (1.0f / l10) : 0.0f;
  const float inv11 = (l11 > 0.0f) ? (1.0f / l11) : 0.0f;
  const int32_t qr[4] = {
      q_start + static_cast<int32_t>(gid),
      q_start + static_cast<int32_t>(gid + 8u),
      q_start + static_cast<int32_t>(16u + gid),
      q_start + static_cast<int32_t>(24u + gid),
  };
  if (lse_b && tid4 == 0u) {
    if (qr[0] >= 0 && static_cast<uint32_t>(qr[0]) < N_atoms)
      lse_b[qr[0]] = (l00 > 0.0f) ? (m00 * kAwLn2 + __logf(l00)) : aw_neg_inf();
    if (qr[1] >= 0 && static_cast<uint32_t>(qr[1]) < N_atoms)
      lse_b[qr[1]] = (l01 > 0.0f) ? (m01 * kAwLn2 + __logf(l01)) : aw_neg_inf();
    if (qr[2] >= 0 && static_cast<uint32_t>(qr[2]) < N_atoms)
      lse_b[qr[2]] = (l10 > 0.0f) ? (m10 * kAwLn2 + __logf(l10)) : aw_neg_inf();
    if (qr[3] >= 0 && static_cast<uint32_t>(qr[3]) < N_atoms)
      lse_b[qr[3]] = (l11 > 0.0f) ? (m11 * kAwLn2 + __logf(l11)) : aw_neg_inf();
  }
#pragma unroll
  for (int dt = 0; dt < 6; ++dt) {
    const uint32_t c0 = static_cast<uint32_t>(dt) * 8u + tid4 * 2u;
    const uint32_t d0 = h_off + c0;
    const uint32_t d1 = d0 + 1u;
    if (qr[0] >= 0 && static_cast<uint32_t>(qr[0]) < N_atoms) {
      const uint64_t go = static_cast<uint64_t>(qr[0]) * row_stride;
      const uint64_t oo = static_cast<uint64_t>(qr[0]) * HD;
      const float g0 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d0])) : 1.0f;
      const float g1 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d1])) : 1.0f;
      ob[oo + d0] = aw_f32_to_bf16(o0[dt][0] * inv00 * g0);
      ob[oo + d1] = aw_f32_to_bf16(o0[dt][1] * inv00 * g1);
    }
    if (qr[1] >= 0 && static_cast<uint32_t>(qr[1]) < N_atoms) {
      const uint64_t go = static_cast<uint64_t>(qr[1]) * row_stride;
      const uint64_t oo = static_cast<uint64_t>(qr[1]) * HD;
      const float g0 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d0])) : 1.0f;
      const float g1 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d1])) : 1.0f;
      ob[oo + d0] = aw_f32_to_bf16(o0[dt][2] * inv01 * g0);
      ob[oo + d1] = aw_f32_to_bf16(o0[dt][3] * inv01 * g1);
    }
    if (qr[2] >= 0 && static_cast<uint32_t>(qr[2]) < N_atoms) {
      const uint64_t go = static_cast<uint64_t>(qr[2]) * row_stride;
      const uint64_t oo = static_cast<uint64_t>(qr[2]) * HD;
      const float g0 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d0])) : 1.0f;
      const float g1 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d1])) : 1.0f;
      ob[oo + d0] = aw_f32_to_bf16(o1[dt][0] * inv10 * g0);
      ob[oo + d1] = aw_f32_to_bf16(o1[dt][1] * inv10 * g1);
    }
    if (qr[3] >= 0 && static_cast<uint32_t>(qr[3]) < N_atoms) {
      const uint64_t go = static_cast<uint64_t>(qr[3]) * row_stride;
      const uint64_t oo = static_cast<uint64_t>(qr[3]) * HD;
      const float g0 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d0])) : 1.0f;
      const float g1 = gb ? aw_sigmoid_f32(aw_bf16_to_f32(gb[go + d1])) : 1.0f;
      ob[oo + d0] = aw_f32_to_bf16(o1[dt][2] * inv11 * g0);
      ob[oo + d1] = aw_f32_to_bf16(o1[dt][3] * inv11 * g1);
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)atom_pair_bias;
  (void)q_window_start; (void)k_window_start; (void)atom_mask;
  (void)out_base; (void)lse_out; (void)B; (void)N_atoms; (void)W; (void)H;
  (void)row_stride; (void)clamp_k_window; (void)scale_log2e;
#endif
}

// ESMFold2 +-64 inclusive sliding-window TC kernel (D=32, 32x160 tile, 31,232 B <= 48 KiB).
__global__ void __launch_bounds__(128, 2) atom_swa_32x160_d32_fwd_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ out_base,
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H,
    uint64_t row_stride, float scale_log2e,
    uint64_t mask_batch_stride, uint8_t zero_invalid_queries) {
  struct alignas(16) SmemSwa32x160 {
    uint4 sQ[32u * 4u];           //  2,048 B
    uint4 sK[5u][32u * 4u];       // 10,240 B (160 keys = [q0-64, q0+96))
    uint4 sV[5u][32u * 4u];       // 10,240 B
    float sM[2u][2u][16u];        //    256 B
    float sL[2u][2u][16u];        //    256 B
    float sO[2u][2u][16u * 32u];  //  8,192 B
  };
  static_assert(sizeof(SmemSwa32x160) == kAtomSwaSmemBytes32x160, "SmemSwa32x160 must be 31,232 B");
  static_assert(sizeof(SmemSwa32x160) <= 49152u, "SmemSwa32x160 exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemSwa32x160 smem;

  const uint32_t w = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t b = blockIdx.z;
  if (w >= W || h >= H || b >= B) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t qm = wid >> 1;
  const uint32_t kh = wid & 1u;
  const uint32_t h_off = h * kAwD32;
  const uint32_t HD = H * kAwD32;
  const uint64_t b_off = static_cast<uint64_t>(b) * N_atoms * row_stride;
  const bf* qb = q_base + b_off;
  const bf* kb = k_base + b_off;
  const bf* vb = v_base + b_off;
  const bf* gb = g_base ? (g_base + b_off) : nullptr;
  const uint8_t* mb = atom_mask ? (atom_mask + static_cast<uint64_t>(b) * mask_batch_stride) : nullptr;
  bf* ob = out_base + static_cast<uint64_t>(b) * N_atoms * HD;

  const int32_t q_start = static_cast<int32_t>(w * kAtomSwaWinQ);
  const int32_t k_base_idx = q_start - static_cast<int32_t>(kAtomSwaHalfWindow);

  // Load Q[32, 32] and all 5 K/V tiles [160, 32] once via cp.async (128 threads).
  {
    const uint32_t r = tid >> 2;
    const uint32_t c8 = tid & 3u;
    const int32_t g_row = q_start + static_cast<int32_t>(r);
    bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    if (valid && zero_invalid_queries && mb) valid = (mb[g_row] != 0u);
    const bf* src = valid ? (qb + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u) : qb;
    aw_cp_async_16b_z(aw_smem_u32(&smem.sQ[aw_swz4(r, c8)]), src, valid);
  }
#pragma unroll
  for (uint32_t kt = 0u; kt < kAtomSwaWinKTiles; ++kt) {
    const uint32_t r = tid >> 2;
    const uint32_t c8 = tid & 3u;
    const int32_t g_row = k_base_idx + static_cast<int32_t>(kt * 32u + r);
    bool valid = (g_row >= 0) && (static_cast<uint32_t>(g_row) < N_atoms);
    if (valid && mb) valid = (mb[g_row] != 0u);
    const bf* ks = valid ? (kb + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u) : kb;
    const bf* vs = valid ? (vb + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u) : vb;
    aw_cp_async_16b_z(aw_smem_u32(&smem.sK[kt][aw_swz4(r, c8)]), ks, valid);
    aw_cp_async_16b_z(aw_smem_u32(&smem.sV[kt][aw_swz4(r, c8)]), vs, valid);
  }
  aw_cp_async_commit();

  const int32_t q_abs0 = q_start + static_cast<int32_t>(qm * 16u);
  const int32_t q_r0 = q_abs0 + static_cast<int32_t>(gid);
  const int32_t q_r1 = q_r0 + 8;
  bool q0_valid = (q_r0 >= 0) && (static_cast<uint32_t>(q_r0) < N_atoms);
  bool q1_valid = (q_r1 >= 0) && (static_cast<uint32_t>(q_r1) < N_atoms);
  if (q0_valid && zero_invalid_queries && mb) q0_valid = (mb[q_r0] != 0u);
  if (q1_valid && zero_invalid_queries && mb) q1_valid = (mb[q_r1] != 0u);

  uint32_t k_valid_bits[3] = {0u, 0u, 0u};
  const uint32_t kt_begin = (kh == 0u) ? 0u : 3u;
  const uint32_t kt_count = (kh == 0u) ? 3u : 2u;
  for (uint32_t sub = 0u; sub < kt_count; ++sub) {
    const uint32_t kt = kt_begin + sub;
    const int32_t k_idx = k_base_idx + static_cast<int32_t>(kt * 32u + lane);
    bool vk = (k_idx >= 0) && (static_cast<uint32_t>(k_idx) < N_atoms);
    if (vk && mb) vk = (mb[k_idx] != 0u);
    k_valid_bits[sub] = __ballot_sync(0xffffffffu, vk);
  }
  aw_cp_async_wait<0>();
  __syncthreads();

  float o[4][4] = {};
  float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
  for (uint32_t sub = 0u; sub < kt_count; ++sub) {
    const uint32_t kt = kt_begin + sub;
    const int32_t k_tile_start = k_base_idx + static_cast<int32_t>(kt * 32u);
    float s[4][4];
    uint32_t p_frag[2][4];
    aw_warp_qk_16x32(s, smem.sQ, smem.sK[kt], qm * 16u, lane, scale_log2e);
    aw_warp_softmax_16x32_swa(
        s, p_frag, o, m0, l0, m1, l1,
        q_abs0, k_tile_start, static_cast<int32_t>(kAtomSwaHalfWindow),
        q0_valid, q1_valid, k_valid_bits[sub], lane);
    aw_warp_pv_16x32(o, p_frag, smem.sV[kt], lane);
  }

  if (tid4 == 0u) {
    smem.sM[qm][kh][gid] = m0;
    smem.sM[qm][kh][gid + 8u] = m1;
    smem.sL[qm][kh][gid] = l0;
    smem.sL[qm][kh][gid + 8u] = l1;
  }
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const uint32_t c0 = static_cast<uint32_t>(dt) * 8u + tid4 * 2u;
    smem.sO[qm][kh][gid * 32u + c0 + 0u] = o[dt][0];
    smem.sO[qm][kh][gid * 32u + c0 + 1u] = o[dt][1];
    smem.sO[qm][kh][(gid + 8u) * 32u + c0 + 0u] = o[dt][2];
    smem.sO[qm][kh][(gid + 8u) * 32u + c0 + 1u] = o[dt][3];
  }
  __syncthreads();

  if (kh == 0u) {
#pragma unroll
    for (uint32_t r_loc = 0u; r_loc < 16u; ++r_loc) {
      const int32_t q_idx = q_abs0 + static_cast<int32_t>(r_loc);
      if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= N_atoms) continue;
      if (zero_invalid_queries && mb && mb[q_idx] == 0u) {
        ob[static_cast<uint64_t>(q_idx) * HD + h_off + lane] = aw_f32_to_bf16(0.0f);
        continue;
      }
      const float ma = smem.sM[qm][0][r_loc];
      const float la = smem.sL[qm][0][r_loc];
      const float mb = smem.sM[qm][1][r_loc];
      const float lb = smem.sL[qm][1][r_loc];
      const float mn = fmaxf(ma, mb);
      const bool live = (mn > -0.5f * FLT_MAX);
      const float wa = (live && la > 0.0f) ? aw_exp2_approx(ma - mn) : 0.0f;
      const float wb = (live && lb > 0.0f) ? aw_exp2_approx(mb - mn) : 0.0f;
      const float lt = la * wa + lb * wb;
      const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
      const float ov = (smem.sO[qm][0][r_loc * 32u + lane] * wa +
                        smem.sO[qm][1][r_loc * 32u + lane] * wb) * inv_l;
      const float gv = gb
                           ? aw_sigmoid_f32(aw_bf16_to_f32(
                                 gb[static_cast<uint64_t>(q_idx) * row_stride + h_off + lane]))
                           : 1.0f;
      ob[static_cast<uint64_t>(q_idx) * HD + h_off + lane] = aw_f32_to_bf16(ov * gv);
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)atom_mask;
  (void)out_base; (void)B; (void)N_atoms; (void)W; (void)H;
  (void)row_stride; (void)scale_log2e; (void)mask_batch_stride; (void)zero_invalid_queries;
#endif
}

// Portable scalar SWA fallback for arbitrary D <= 64, half_window, or unaligned views.
__global__ void __launch_bounds__(128) atom_swa_scalar_fwd_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ out_base,
    uint32_t B, uint32_t N_atoms, uint32_t W, uint32_t H, uint32_t D,
    int32_t half_window, uint64_t row_stride, float scale,
    uint64_t mask_batch_stride, uint8_t zero_invalid_queries) {
  const uint32_t w = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t b = blockIdx.z;
  if (w >= W || h >= H || b >= B) return;

  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t h_off = h * D;
  const uint32_t HD = H * D;
  const uint64_t b_off = static_cast<uint64_t>(b) * N_atoms * row_stride;
  const uint8_t* mb = atom_mask ? (atom_mask + static_cast<uint64_t>(b) * mask_batch_stride) : nullptr;

  for (uint32_t qr = wid; qr < kAtomSwaWinQ; qr += 4u) {
    const int32_t q_idx = static_cast<int32_t>(w * kAtomSwaWinQ + qr);
    if (q_idx < 0 || static_cast<uint32_t>(q_idx) >= N_atoms) continue;
    bf* op = out_base + (static_cast<uint64_t>(b) * N_atoms + static_cast<uint32_t>(q_idx)) * HD + h_off;
    if (zero_invalid_queries && mb && mb[q_idx] == 0u) {
      if (lane < D) op[lane] = aw_f32_to_bf16(0.0f);
      if (lane + 32u < D) op[lane + 32u] = aw_f32_to_bf16(0.0f);
      continue;
    }
    const bf* qp = q_base + b_off + static_cast<uint64_t>(q_idx) * row_stride + h_off;
    const float q0 = (lane < D) ? (aw_bf16_to_f32(qp[lane]) * scale) : 0.0f;
    const float q1 = (lane + 32u < D) ? (aw_bf16_to_f32(qp[lane + 32u]) * scale) : 0.0f;

    const int32_t k_lo = (q_idx > half_window) ? (q_idx - half_window) : 0;
    const int32_t k_hi_raw = q_idx + half_window + 1;
    const int32_t k_hi = (k_hi_raw < static_cast<int32_t>(N_atoms))
                             ? k_hi_raw
                             : static_cast<int32_t>(N_atoms);
    float m = -FLT_MAX, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int32_t k_idx = k_lo; k_idx < k_hi; ++k_idx) {
      if (mb && mb[k_idx] == 0u) continue;
      const uint64_t ko = b_off + static_cast<uint64_t>(k_idx) * row_stride + h_off;
      const bf* kp = k_base + ko;
      const bf* vp = v_base + ko;
      float dot = 0.0f;
      if (lane < D) dot = fmaf(q0, aw_bf16_to_f32(kp[lane]), dot);
      if (lane + 32u < D) dot = fmaf(q1, aw_bf16_to_f32(kp[lane + 32u]), dot);
      dot = aw_warp_sum(dot);
      const float mn = fmaxf(m, dot);
      const float alpha = (l > 0.0f) ? expf(m - mn) : 0.0f;
      const float p = expf(dot - mn);
      l = l * alpha + p;
      a0 = fmaf(p, (lane < D) ? aw_bf16_to_f32(vp[lane]) : 0.0f, a0 * alpha);
      a1 = fmaf(p, (lane + 32u < D) ? aw_bf16_to_f32(vp[lane + 32u]) : 0.0f, a1 * alpha);
      m = mn;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const bf* gp = g_base ? (g_base + b_off + static_cast<uint64_t>(q_idx) * row_stride + h_off) : nullptr;
    if (lane < D) {
      const float gv = gp ? aw_sigmoid_f32(aw_bf16_to_f32(gp[lane])) : 1.0f;
      op[lane] = aw_f32_to_bf16(a0 * inv_l * gv);
    }
    if (lane + 32u < D) {
      const float gv = gp ? aw_sigmoid_f32(aw_bf16_to_f32(gp[lane + 32u])) : 1.0f;
      op[lane + 32u] = aw_f32_to_bf16(a1 * inv_l * gv);
    }
  }
}

// Row-wise FP32 LayerNorm (with optional scale) for AF3 AdaLN / scale-only s_cond norm.
// Supports broadcast s_cond (src_mod_rows = N_atoms) and NaN-safe atom_mask_u8 zeroing.
__global__ void __launch_bounds__(128) aw_norm_rows_bc_kernel(
    const bf* __restrict__ x_in,
    bf* __restrict__ x_out,
    const float* __restrict__ ln_s,
    const uint8_t* __restrict__ atom_mask,
    uint64_t total_rows,
    uint32_t N_atoms,
    uint32_t C,
    uint8_t apply_mask,
    float eps,
    uint64_t mask_batch_stride) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= total_rows) return;
  bf* dst = x_out + row * C;
  const uint64_t b_idx = row / N_atoms;
  const uint32_t a_idx = static_cast<uint32_t>(row - b_idx * N_atoms);
  if (apply_mask && atom_mask && atom_mask[b_idx * mask_batch_stride + a_idx] == 0u) {
    for (uint32_t c = lane; c < C; c += 32u) dst[c] = aw_f32_to_bf16(0.0f);
    return;
  }
  const bf* src = x_in + row * C;
  float sum = 0.0f, sum_sq = 0.0f;
  for (uint32_t c = lane; c < C; c += 32u) {
    const float v = aw_bf16_to_f32(src[c]);
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  sum = aw_warp_sum(sum);
  sum_sq = aw_warp_sum(sum_sq);
  const float inv_c = 1.0f / static_cast<float>(C);
  const float mean = sum * inv_c;
  const float rstd = rsqrtf(fmaxf(sum_sq * inv_c - mean * mean, 0.0f) + eps);
  for (uint32_t c = lane; c < C; c += 32u) {
    float y = (aw_bf16_to_f32(src[c]) - mean) * rstd;
    if (ln_s) y *= ln_s[c];
    dst[c] = aw_f32_to_bf16(y);
  }
}

__global__ void __launch_bounds__(256) aw_adaln_modulate_bc_kernel(
    bf* a_hat_inplace,
    const bf* __restrict__ g_ptr,
    const bf* __restrict__ b_ptr,
    const float* __restrict__ g_b,
    const uint8_t* __restrict__ atom_mask,
    uint64_t total_rows,
    uint32_t N_atoms,
    uint32_t C_a,
    uint64_t gb_stride,
    uint8_t s_broadcast,
    uint64_t mask_batch_stride,
    uint8_t zero_invalid_queries) {
  const uint64_t total = total_rows * C_a;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / C_a;
    const uint32_t c = static_cast<uint32_t>(idx - t * C_a);
    const uint64_t b_idx = t / N_atoms;
    const uint32_t a_idx = static_cast<uint32_t>(t - b_idx * N_atoms);
    if (zero_invalid_queries && atom_mask && atom_mask[b_idx * mask_batch_stride + a_idx] == 0u) {
      a_hat_inplace[idx] = aw_f32_to_bf16(0.0f);
      continue;
    }
    const uint64_t ct = s_broadcast ? static_cast<uint64_t>(a_idx) : t;
    const uint64_t sb_off = ct * gb_stride + c;
    const float g = aw_sigmoid_f32(aw_bf16_to_f32(g_ptr[sb_off]) + (g_b ? g_b[c] : 0.0f));
    const float a = aw_bf16_to_f32(a_hat_inplace[idx]);
    const float b = aw_bf16_to_f32(b_ptr[sb_off]);
    a_hat_inplace[idx] = aw_f32_to_bf16(fmaf(g, a, b));
  }
}

__global__ void __launch_bounds__(256) aw_add_qkvg_bias_kernel(
    bf* qkv,
    const float* __restrict__ q_b,
    const float* __restrict__ k_b,
    const float* __restrict__ v_b,
    const float* __restrict__ g_b,
    uint64_t BN,
    uint32_t HD,
    uint32_t qkv_mult) {
  const uint64_t total = BN * HD;
  const uint64_t stride = static_cast<uint64_t>(qkv_mult) * HD;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / HD;
    const uint32_t d = static_cast<uint32_t>(idx - t * HD);
    bf* row = qkv + t * stride + d;
    if (q_b) row[0] = aw_f32_to_bf16(aw_bf16_to_f32(row[0]) + q_b[d]);
    if (k_b) row[HD] = aw_f32_to_bf16(aw_bf16_to_f32(row[HD]) + k_b[d]);
    if (v_b) row[2ULL * HD] = aw_f32_to_bf16(aw_bf16_to_f32(row[2ULL * HD]) + v_b[d]);
    if (g_b && qkv_mult >= 4u) {
      row[3ULL * HD] = aw_f32_to_bf16(aw_bf16_to_f32(row[3ULL * HD]) + g_b[d]);
    }
  }
}

__global__ void __launch_bounds__(256) aw_pad_head_dim_kernel(
    const bf* __restrict__ src,
    bf* __restrict__ dst,
    uint64_t num_rows,
    uint32_t H,
    uint32_t D_src,
    uint32_t D_dst) {
  const uint64_t total = num_rows * H * D_dst;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t d = static_cast<uint32_t>(idx % D_dst);
    const uint64_t rh = idx / D_dst;
    dst[idx] = (d < D_src) ? src[rh * D_src + d] : aw_f32_to_bf16(0.0f);
  }
}

__global__ void __launch_bounds__(256) aw_unpad_head_dim_kernel(
    const bf* __restrict__ src,
    bf* __restrict__ dst,
    uint64_t num_rows,
    uint32_t H,
    uint32_t D_src,
    uint32_t D_dst) {
  const uint64_t total = num_rows * H * D_dst;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t d = static_cast<uint32_t>(idx % D_dst);
    const uint64_t rh = idx / D_dst;
    dst[idx] = src[rh * D_src + d];
  }
}

__global__ void __launch_bounds__(256) aw_swiglu_act_kernel(
    const bf* __restrict__ ab_in,
    bf* __restrict__ y_out,
    uint64_t num_tokens,
    uint32_t H_ffn,
    uint8_t gate_first) {
  const uint64_t total = num_tokens * H_ffn;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / H_ffn;
    const uint32_t h = static_cast<uint32_t>(idx - t * H_ffn);
    const float v0 = aw_bf16_to_f32(ab_in[t * (2ULL * H_ffn) + h]);
    const float v1 = aw_bf16_to_f32(ab_in[t * (2ULL * H_ffn) + H_ffn + h]);
    const float g = gate_first ? v0 : v1;
    const float u = gate_first ? v1 : v0;
    const float silu_g = g * aw_sigmoid_f32(g);
    y_out[idx] = aw_f32_to_bf16(silu_g * u);
  }
}

__global__ void __launch_bounds__(256) aw_gated_res_bc_kernel(
    const bf* res_in,
    const bf* __restrict__ delta,
    const bf* __restrict__ og_logits,
    const float* __restrict__ og_b,
    const uint8_t* __restrict__ atom_mask,
    bf* a_out,
    uint64_t total_rows,
    uint32_t N_atoms,
    uint32_t C_a,
    uint8_t s_broadcast,
    uint64_t mask_batch_stride,
    uint8_t zero_invalid_queries) {
  const uint64_t total = total_rows * C_a;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t t = idx / C_a;
    const uint32_t c = static_cast<uint32_t>(idx - t * C_a);
    const uint64_t b_idx = t / N_atoms;
    const uint32_t a_idx = static_cast<uint32_t>(t - b_idx * N_atoms);
    if (zero_invalid_queries && atom_mask && atom_mask[b_idx * mask_batch_stride + a_idx] == 0u) {
      a_out[idx] = aw_f32_to_bf16(0.0f);
      continue;
    }
    const uint64_t ct = s_broadcast ? static_cast<uint64_t>(a_idx) : t;
    const float og = aw_sigmoid_f32(
        aw_bf16_to_f32(og_logits[ct * C_a + c]) + (og_b ? og_b[c] : 0.0f));
    const float r = aw_bf16_to_f32(res_in[idx]);
    a_out[idx] = aw_f32_to_bf16(fmaf(og, aw_bf16_to_f32(delta[idx]), r));
  }
}

__global__ void __launch_bounds__(128) aw_gated_res_postln_bc_kernel(
    const bf* res_in,
    const bf* __restrict__ delta,
    const bf* __restrict__ og_logits,
    const float* __restrict__ og_b,
    const float* __restrict__ post_ln_s,
    const float* __restrict__ post_ln_b,
    const uint8_t* __restrict__ atom_mask,
    bf* a_out,
    uint64_t total_rows,
    uint32_t N_atoms,
    uint32_t C_a,
    uint8_t s_broadcast,
    float eps_post,
    uint64_t mask_batch_stride,
    uint8_t zero_invalid_queries) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t t = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (t >= total_rows) return;
  const uint64_t b_idx = t / N_atoms;
  const uint32_t a_idx = static_cast<uint32_t>(t - b_idx * N_atoms);
  const uint64_t base = t * C_a;
  if (zero_invalid_queries && atom_mask && atom_mask[b_idx * mask_batch_stride + a_idx] == 0u) {
    for (uint32_t c = lane; c < C_a; c += 32u) a_out[base + c] = aw_f32_to_bf16(0.0f);
    return;
  }
  const uint64_t ct = s_broadcast ? static_cast<uint64_t>(a_idx) : t;
  const uint64_t og_base = ct * C_a;
  float sum = 0.0f, sum_sq = 0.0f;
  for (uint32_t c = lane; c < C_a; c += 32u) {
    const float og = aw_sigmoid_f32(aw_bf16_to_f32(og_logits[og_base + c]) + (og_b ? og_b[c] : 0.0f));
    const float y = fmaf(og, aw_bf16_to_f32(delta[base + c]), aw_bf16_to_f32(res_in[base + c]));
    sum += y;
    sum_sq = fmaf(y, y, sum_sq);
  }
  sum = aw_warp_sum(sum);
  sum_sq = aw_warp_sum(sum_sq);
  const float inv_c = 1.0f / static_cast<float>(C_a);
  const float mean = sum * inv_c;
  const float rstd = rsqrtf(fmaxf(sum_sq * inv_c - mean * mean, 0.0f) + eps_post);
  for (uint32_t c = lane; c < C_a; c += 32u) {
    const float og = aw_sigmoid_f32(aw_bf16_to_f32(og_logits[og_base + c]) + (og_b ? og_b[c] : 0.0f));
    const float y = fmaf(og, aw_bf16_to_f32(delta[base + c]), aw_bf16_to_f32(res_in[base + c]));
    float yn = (y - mean) * rstd;
    if (post_ln_s) yn *= post_ln_s[c];
    if (post_ln_b) yn += post_ln_b[c];
    a_out[base + c] = aw_f32_to_bf16(yn);
  }
}

// ESMFold2 weightless RMSNorm + 6-way DiT adaLN-Zero modulation:
//   u = RMSNorm(x, eps) * (1 + scale) + shift
// (Preserves exact W11 11-arg kernel signature extracted by unit tests.)
__global__ void __launch_bounds__(128) aw_rms_dit_modulate_kernel(
    const bf* __restrict__ x_in,
    const bf* __restrict__ mod_6way,   // [B_mod, N_atoms, 6*C]
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ u_out,
    uint64_t total_rows,
    uint32_t N_atoms,
    uint32_t C,
    uint32_t shift_plane,              // 0 (MSA) or 3 (MLP)
    uint32_t scale_plane,              // 1 (MSA) or 4 (MLP)
    uint8_t mod_broadcast_b,
    float eps) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= total_rows) return;
  const uint32_t a_idx = static_cast<uint32_t>(row % N_atoms);
  bf* dst = u_out + row * C;
  if (atom_mask && atom_mask[a_idx] == 0u) {
    for (uint32_t c = lane; c < C; c += 32u) dst[c] = aw_f32_to_bf16(0.0f);
    return;
  }
  const bf* src = x_in + row * C;
  const uint64_t m_row = mod_broadcast_b ? static_cast<uint64_t>(a_idx) : row;
  const bf* mod = mod_6way + m_row * (6ULL * C);
  float sum_sq = 0.0f;
  for (uint32_t c = lane; c < C; c += 32u) {
    const float v = aw_bf16_to_f32(src[c]);
    sum_sq = fmaf(v, v, sum_sq);
  }
  const float rstd = rsqrtf(aw_warp_sum(sum_sq) / static_cast<float>(C) + eps);
  for (uint32_t c = lane; c < C; c += 32u) {
    const float xn = aw_bf16_to_f32(src[c]) * rstd;
    const float sh = aw_bf16_to_f32(mod[static_cast<uint64_t>(shift_plane) * C + c]);
    const float sc = aw_bf16_to_f32(mod[static_cast<uint64_t>(scale_plane) * C + c]);
    dst[c] = aw_f32_to_bf16(fmaf(xn, 1.0f + sc, sh));
  }
}

// W12 extended RMSNorm + 6-way DiT modulation with mask_batch_stride and key-only parity.
__global__ void __launch_bounds__(128) aw_rms_dit_modulate_v2_kernel(
    const bf* __restrict__ x_in,
    const bf* __restrict__ mod_6way,   // [B_mod, N_atoms, 6*C]
    const uint8_t* __restrict__ atom_mask,
    bf* __restrict__ u_out,
    uint64_t total_rows,
    uint32_t N_atoms,
    uint32_t C,
    uint32_t shift_plane,              // 0 (MSA) or 3 (MLP)
    uint32_t scale_plane,              // 1 (MSA) or 4 (MLP)
    uint8_t mod_broadcast_b,
    float eps,
    uint64_t mask_batch_stride,
    uint8_t zero_invalid_queries,
    uint8_t mod_silu = 0u) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= total_rows) return;
  const uint64_t b_idx = row / N_atoms;
  const uint32_t a_idx = static_cast<uint32_t>(row - b_idx * N_atoms);
  bf* dst = u_out + row * C;
  if (zero_invalid_queries && atom_mask && atom_mask[b_idx * mask_batch_stride + a_idx] == 0u) {
    for (uint32_t c = lane; c < C; c += 32u) dst[c] = aw_f32_to_bf16(0.0f);
    return;
  }
  const bf* src = x_in + row * C;
  const uint64_t m_row = mod_broadcast_b ? static_cast<uint64_t>(a_idx) : row;
  const bf* mod = mod_6way + m_row * (6ULL * C);
  float sum_sq = 0.0f;
  for (uint32_t c = lane; c < C; c += 32u) {
    const float v = aw_bf16_to_f32(src[c]);
    sum_sq = fmaf(v, v, sum_sq);
  }
  const float rstd = rsqrtf(aw_warp_sum(sum_sq) / static_cast<float>(C) + eps);
  for (uint32_t c = lane; c < C; c += 32u) {
    const float xn = aw_bf16_to_f32(src[c]) * rstd;
    float sh = aw_bf16_to_f32(mod[static_cast<uint64_t>(shift_plane) * C + c]);
    float sc = aw_bf16_to_f32(mod[static_cast<uint64_t>(scale_plane) * C + c]);
    if (mod_silu) {
      sh *= aw_sigmoid_f32(sh);
      sc *= aw_sigmoid_f32(sc);
    }
    dst[c] = aw_f32_to_bf16(fmaf(xn, 1.0f + sc, sh));
  }
}

// ESMFold2 fused raw DiT gated residual + optional next-sublayer RMSNorm + adaLN-Zero modulation!
// Alias-safe for x_out == x_in. (Preserves exact W11 14-arg kernel signature.)
__global__ void __launch_bounds__(128) aw_dit_gated_res_rms_mod_kernel(
    const bf* x_in,
    const bf* __restrict__ delta,
    const bf* __restrict__ mod_6way,
    const uint8_t* __restrict__ atom_mask,
    bf* x_out,
    bf* __restrict__ u_next,           // Nullable (when nullptr, skips next RMSNorm+mod).
    uint64_t total_rows,
    uint32_t N_atoms,
    uint32_t C,
    uint32_t gate_plane,               // 2 (MSA) or 5 (MLP)
    uint32_t next_shift_plane,         // 3 (MLP)
    uint32_t next_scale_plane,         // 4 (MLP)
    uint8_t mod_broadcast_b,
    float eps) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= total_rows) return;
  const uint32_t a_idx = static_cast<uint32_t>(row % N_atoms);
  bf* xo = x_out + row * C;
  bf* uo = u_next ? (u_next + row * C) : nullptr;
  if (atom_mask && atom_mask[a_idx] == 0u) {
    for (uint32_t c = lane; c < C; c += 32u) {
      xo[c] = aw_f32_to_bf16(0.0f);
      if (uo) uo[c] = aw_f32_to_bf16(0.0f);
    }
    return;
  }
  const bf* xi = x_in + row * C;
  const bf* di = delta + row * C;
  const uint64_t m_row = mod_broadcast_b ? static_cast<uint64_t>(a_idx) : row;
  const bf* mod = mod_6way + m_row * (6ULL * C);
  const bf* gate_p = mod + static_cast<uint64_t>(gate_plane) * C;

  float sum_sq = 0.0f;
  for (uint32_t c = lane; c < C; c += 32u) {
    const float y = fmaf(aw_bf16_to_f32(gate_p[c]), aw_bf16_to_f32(di[c]), aw_bf16_to_f32(xi[c]));
    xo[c] = aw_f32_to_bf16(y);
    if (uo) {
      const float yr = aw_bf16_to_f32(xo[c]);
      sum_sq = fmaf(yr, yr, sum_sq);
    }
  }
  if (uo) {
    const float rstd = rsqrtf(aw_warp_sum(sum_sq) / static_cast<float>(C) + eps);
    const bf* sh_p = mod + static_cast<uint64_t>(next_shift_plane) * C;
    const bf* sc_p = mod + static_cast<uint64_t>(next_scale_plane) * C;
    for (uint32_t c = lane; c < C; c += 32u) {
      const float xn = aw_bf16_to_f32(xo[c]) * rstd;
      uo[c] = aw_f32_to_bf16(fmaf(xn, 1.0f + aw_bf16_to_f32(sc_p[c]), aw_bf16_to_f32(sh_p[c])));
    }
  }
}

// W12 extended gated residual + optional next-sublayer RMSNorm + modulation.
__global__ void __launch_bounds__(128) aw_dit_gated_res_rms_mod_v2_kernel(
    const bf* x_in,
    const bf* __restrict__ delta,
    const bf* __restrict__ mod_6way,
    const uint8_t* __restrict__ atom_mask,
    bf* x_out,
    bf* __restrict__ u_next,           // Nullable (when nullptr, skips next RMSNorm+mod).
    uint64_t total_rows,
    uint32_t N_atoms,
    uint32_t C,
    uint32_t gate_plane,               // 2 (MSA) or 5 (MLP)
    uint32_t next_shift_plane,         // 3 (MLP)
    uint32_t next_scale_plane,         // 4 (MLP)
    uint8_t mod_broadcast_b,
    float eps,
    uint64_t mask_batch_stride,
    uint8_t zero_invalid_queries,
    uint8_t mod_silu = 0u,
    uint8_t zero_invalid_delta = 0u) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (row >= total_rows) return;
  const uint64_t b_idx = row / N_atoms;
  const uint32_t a_idx = static_cast<uint32_t>(row - b_idx * N_atoms);
  bf* xo = x_out + row * C;
  bf* uo = u_next ? (u_next + row * C) : nullptr;
  const bool is_invalid = atom_mask && atom_mask[b_idx * mask_batch_stride + a_idx] == 0u;
  if (zero_invalid_queries && is_invalid) {
    for (uint32_t c = lane; c < C; c += 32u) {
      xo[c] = aw_f32_to_bf16(0.0f);
      if (uo) uo[c] = aw_f32_to_bf16(0.0f);
    }
    return;
  }
  const bool zero_d = (zero_invalid_delta != 0u) && is_invalid;
  const bf* xi = x_in + row * C;
  const bf* di = delta + row * C;
  const uint64_t m_row = mod_broadcast_b ? static_cast<uint64_t>(a_idx) : row;
  const bf* mod = mod_6way + m_row * (6ULL * C);
  const bf* gate_p = mod + static_cast<uint64_t>(gate_plane) * C;

  float sum_sq = 0.0f;
  for (uint32_t c = lane; c < C; c += 32u) {
    const float xv = aw_bf16_to_f32(xi[c]);
    float y = xv;
    if (!zero_d) {
      float g = aw_bf16_to_f32(gate_p[c]);
      if (mod_silu) g *= aw_sigmoid_f32(g);
      y = fmaf(g, aw_bf16_to_f32(di[c]), xv);
    }
    xo[c] = aw_f32_to_bf16(y);
    if (uo) {
      const float yr = aw_bf16_to_f32(xo[c]);
      sum_sq = fmaf(yr, yr, sum_sq);
    }
  }
  if (uo) {
    const float rstd = rsqrtf(aw_warp_sum(sum_sq) / static_cast<float>(C) + eps);
    const bf* sh_p = mod + static_cast<uint64_t>(next_shift_plane) * C;
    const bf* sc_p = mod + static_cast<uint64_t>(next_scale_plane) * C;
    for (uint32_t c = lane; c < C; c += 32u) {
      const float xn = aw_bf16_to_f32(xo[c]) * rstd;
      float sh = aw_bf16_to_f32(sh_p[c]);
      float sc = aw_bf16_to_f32(sc_p[c]);
      if (mod_silu) {
        sh *= aw_sigmoid_f32(sh);
        sc *= aw_sigmoid_f32(sc);
      }
      uo[c] = aw_f32_to_bf16(fmaf(xn, 1.0f + sc, sh));
    }
  }
}

// In-place weightless QK-RMSNorm + 3D RoPE on packed [BN, qkv_mult * H * D] BF16.
// (Preserves exact W11 12-arg kernel signature extracted by unit tests.)
__global__ void __launch_bounds__(128) aw_qk_rmsnorm_rope_kernel(
    bf* qkv,
    const void* __restrict__ rope_cos,
    const void* __restrict__ rope_sin,
    uint64_t BN,
    uint32_t N_atoms,
    uint32_t H,
    uint32_t D,
    uint32_t qkv_mult,
    uint8_t rope_broadcast_b,
    uint8_t rope_is_bf16,
    uint8_t rope_interleaved,
    float eps_qk) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total_qh = BN * H;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (item >= 2ULL * total_qh) return;

  const bool is_k = (item >= total_qh);
  const uint64_t qh = is_k ? (item - total_qh) : item;
  const uint64_t tok = qh / H;
  const uint32_t h = static_cast<uint32_t>(qh - tok * H);
  const uint32_t HD = H * D;
  bf* row = qkv + tok * (static_cast<uint64_t>(qkv_mult) * HD) +
            (is_k ? static_cast<uint64_t>(HD) : 0ULL) + static_cast<uint64_t>(h) * D;

  float sum_sq = 0.0f;
  for (uint32_t d = lane; d < D; d += 32u) {
    const float v = aw_bf16_to_f32(row[d]);
    sum_sq = fmaf(v, v, sum_sq);
  }
  const float rstd = rsqrtf(aw_warp_sum(sum_sq) / static_cast<float>(D) + eps_qk);

  const uint32_t half_d = D >> 1;
  const uint64_t r_pos = rope_broadcast_b ? static_cast<uint64_t>(tok % N_atoms) : tok;
  const uint64_t r_off = r_pos * half_d;

  if (rope_cos && rope_sin) {
    for (uint32_t d = lane; d < half_d; d += 32u) {
      const float c = rope_is_bf16
                          ? aw_bf16_to_f32(static_cast<const bf*>(rope_cos)[r_off + d])
                          : static_cast<const float*>(rope_cos)[r_off + d];
      const float s = rope_is_bf16
                          ? aw_bf16_to_f32(static_cast<const bf*>(rope_sin)[r_off + d])
                          : static_cast<const float*>(rope_sin)[r_off + d];
      const uint32_t i0 = rope_interleaved ? (2u * d) : d;
      const uint32_t i1 = rope_interleaved ? (2u * d + 1u) : (d + half_d);
      const float x0 = aw_bf16_to_f32(row[i0]) * rstd;
      const float x1 = aw_bf16_to_f32(row[i1]) * rstd;
      row[i0] = aw_f32_to_bf16(fmaf(x0, c, -x1 * s));
      row[i1] = aw_f32_to_bf16(fmaf(x1, c, x0 * s));
    }
  } else {
    for (uint32_t d = lane; d < D; d += 32u) {
      row[d] = aw_f32_to_bf16(aw_bf16_to_f32(row[d]) * rstd);
    }
  }
}

// W12 extended optional QK-RMSNorm (with optional learned gamma) + 3D RoPE on [BN, qkv_mult * H * D] BF16.
// rope_layout: 0=half_D_rot_half, 1=full_D_rot_half, 2=interleaved (2d, 2d+1).
__global__ void __launch_bounds__(128) aw_qk_rmsnorm_rope_v2_kernel(
    bf* qkv,
    const void* __restrict__ rope_cos,
    const void* __restrict__ rope_sin,
    const float* __restrict__ q_norm_s,
    const float* __restrict__ k_norm_s,
    uint64_t BN,
    uint32_t N_atoms,
    uint32_t H,
    uint32_t D,
    uint32_t qkv_mult,
    uint8_t rope_broadcast_b,
    uint8_t rope_is_bf16,
    uint8_t rope_layout,
    uint32_t rope_width,
    uint8_t qk_norm,
    float eps_qk) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total_qh = BN * H;
  const uint64_t item = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  if (item >= 2ULL * total_qh) return;

  const bool is_k = (item >= total_qh);
  const uint64_t qh = is_k ? (item - total_qh) : item;
  const uint64_t tok = qh / H;
  const uint32_t h = static_cast<uint32_t>(qh - tok * H);
  const uint32_t HD = H * D;
  bf* row = qkv + tok * (static_cast<uint64_t>(qkv_mult) * HD) +
            (is_k ? static_cast<uint64_t>(HD) : 0ULL) + static_cast<uint64_t>(h) * D;
  const float* gamma = is_k ? k_norm_s : q_norm_s;

  float rstd = 1.0f;
  if (qk_norm) {
    float sum_sq = 0.0f;
    for (uint32_t d = lane; d < D; d += 32u) {
      const float v = aw_bf16_to_f32(row[d]);
      sum_sq = fmaf(v, v, sum_sq);
    }
    rstd = rsqrtf(aw_warp_sum(sum_sq) / static_cast<float>(D) + eps_qk);
  }

  const uint32_t half_d = D >> 1;
  const uint32_t eff_w = (rope_width > 0u) ? rope_width : ((rope_layout == 1u) ? D : half_d);
  const uint64_t r_pos = rope_broadcast_b ? static_cast<uint64_t>(tok % N_atoms) : tok;
  const uint64_t r_off = r_pos * eff_w;
  const bool is_interleaved = (rope_layout == 2u);
  const bool full_width = (!is_interleaved) && (eff_w == D);

  if (rope_cos && rope_sin) {
    for (uint32_t d = lane; d < half_d; d += 32u) {
      const uint32_t j0 = d;
      const uint32_t j1 = full_width ? (d + half_d) : d;
      const float c0 = rope_is_bf16
                           ? aw_bf16_to_f32(static_cast<const bf*>(rope_cos)[r_off + j0])
                           : static_cast<const float*>(rope_cos)[r_off + j0];
      const float c1 = rope_is_bf16
                           ? aw_bf16_to_f32(static_cast<const bf*>(rope_cos)[r_off + j1])
                           : static_cast<const float*>(rope_cos)[r_off + j1];
      const float s0 = rope_is_bf16
                           ? aw_bf16_to_f32(static_cast<const bf*>(rope_sin)[r_off + j0])
                           : static_cast<const float*>(rope_sin)[r_off + j0];
      const float s1 = rope_is_bf16
                           ? aw_bf16_to_f32(static_cast<const bf*>(rope_sin)[r_off + j1])
                           : static_cast<const float*>(rope_sin)[r_off + j1];
      const uint32_t i0 = is_interleaved ? (2u * d) : d;
      const uint32_t i1 = is_interleaved ? (2u * d + 1u) : (d + half_d);
      const float g0 = (qk_norm && gamma) ? gamma[i0] : 1.0f;
      const float g1 = (qk_norm && gamma) ? gamma[i1] : 1.0f;
      const float x0 = aw_bf16_to_f32(row[i0]) * rstd * g0;
      const float x1 = aw_bf16_to_f32(row[i1]) * rstd * g1;
      row[i0] = aw_f32_to_bf16(fmaf(x0, c0, -x1 * s0));
      row[i1] = aw_f32_to_bf16(fmaf(x1, c1, x0 * s1));
    }
  } else if (qk_norm) {
    for (uint32_t d = lane; d < D; d += 32u) {
      const float g = gamma ? gamma[d] : 1.0f;
      row[d] = aw_f32_to_bf16(aw_bf16_to_f32(row[d]) * rstd * g);
    }
  }
}

__global__ void __launch_bounds__(256) aw_silu_bf16_kernel(
    const bf* __restrict__ src, bf* __restrict__ dst, uint64_t total_elems) {
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_elems; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float v = aw_bf16_to_f32(src[idx]);
    dst[idx] = aw_f32_to_bf16(v * aw_sigmoid_f32(v));
  }
}

// Zero masked atom rows in-place (NaN-safe guard after double-gate ConditionedTransitionBlock).
__global__ void __launch_bounds__(256) aw_zero_masked_rows_kernel(
    bf* __restrict__ data,
    const uint8_t* __restrict__ atom_mask,
    uint64_t total_rows,
    uint32_t N_atoms,
    uint32_t C,
    uint64_t mask_batch_stride) {
  const uint64_t total = total_rows * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t row = idx / C;
    const uint64_t b_idx = row / N_atoms;
    const uint32_t a_idx = static_cast<uint32_t>(row - b_idx * N_atoms);
    if (atom_mask[b_idx * mask_batch_stride + a_idx] == 0u) data[idx] = aw_f32_to_bf16(0.0f);
  }
}

// Vectorized uint4 deterministic CSR atom -> token mean-pooling (8 BF16/thread, zero atomicAdd).
__global__ void __launch_bounds__(256) aw_atom_to_token_pool_vec_kernel(
    const bf* __restrict__ atom_in,
    const bf* skip_in,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ indices,
    const uint8_t* __restrict__ atom_mask,
    const float* __restrict__ inv_count,
    bf* token_out,
    uint32_t B,
    uint32_t L,
    uint32_t N_atoms,
    uint32_t C,
    uint8_t apply_relu,
    float denom_eps) {
  const uint32_t c_vecs = C >> 3;
  const uint64_t total_vecs = static_cast<uint64_t>(B) * L * c_vecs;
  const uint4* a4 = reinterpret_cast<const uint4*>(atom_in);
  const uint4* s4 = skip_in ? reinterpret_cast<const uint4*>(skip_in) : nullptr;
  uint4* o4 = reinterpret_cast<uint4*>(token_out);

  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_vecs; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t cv = static_cast<uint32_t>(idx % c_vecs);
    const uint64_t bt = idx / c_vecs;
    const uint32_t b = static_cast<uint32_t>(bt / L);
    const uint32_t t = static_cast<uint32_t>(bt - static_cast<uint64_t>(b) * L);

    const int32_t p0 = offsets[t];
    const int32_t p1 = offsets[t + 1u];
    const uint64_t a_b_base = static_cast<uint64_t>(b) * N_atoms * c_vecs;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t cnt = 0u;
    for (int32_t p = p0; p < p1; ++p) {
      const int32_t a = indices[p];
      if (a < 0 || static_cast<uint32_t>(a) >= N_atoms) continue;
      if (atom_mask && atom_mask[a] == 0u) continue;
      const uint4 v = a4[a_b_base + static_cast<uint64_t>(a) * c_vecs + cv];
      float f[8] = {aw_bf16_lo(v.x), aw_bf16_hi(v.x), aw_bf16_lo(v.y), aw_bf16_hi(v.y),
                    aw_bf16_lo(v.z), aw_bf16_hi(v.z), aw_bf16_lo(v.w), aw_bf16_hi(v.w)};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (apply_relu && f[k] < 0.0f) f[k] = 0.0f;
        acc[k] += f[k];
      }
      cnt += 1u;
    }
    const float sc = inv_count ? inv_count[t]
                               : ((cnt > 0u) ? (1.0f / (static_cast<float>(cnt) + denom_eps)) : 0.0f);
    float base[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (s4) {
      const uint4 sv = s4[idx];
      base[0] = aw_bf16_lo(sv.x); base[1] = aw_bf16_hi(sv.x);
      base[2] = aw_bf16_lo(sv.y); base[3] = aw_bf16_hi(sv.y);
      base[4] = aw_bf16_lo(sv.z); base[5] = aw_bf16_hi(sv.z);
      base[6] = aw_bf16_lo(sv.w); base[7] = aw_bf16_hi(sv.w);
    }
    uint4 out_u;
    out_u.x = aw_pack_bf16x2(fmaf(acc[0], sc, base[0]), fmaf(acc[1], sc, base[1]));
    out_u.y = aw_pack_bf16x2(fmaf(acc[2], sc, base[2]), fmaf(acc[3], sc, base[3]));
    out_u.z = aw_pack_bf16x2(fmaf(acc[4], sc, base[4]), fmaf(acc[5], sc, base[5]));
    out_u.w = aw_pack_bf16x2(fmaf(acc[6], sc, base[6]), fmaf(acc[7], sc, base[7]));
    o4[idx] = out_u;
  }
}

// Vectorized uint4 deterministic reverse token -> atom gather-add (8 BF16/thread).
__global__ void __launch_bounds__(256) aw_token_to_atom_broadcast_vec_kernel(
    const bf* __restrict__ token_in,
    const bf* skip_in,
    const int32_t* __restrict__ atom_to_token,
    const uint8_t* __restrict__ atom_mask,
    bf* atom_out,
    uint32_t B,
    uint32_t L,
    uint32_t N_atoms,
    uint32_t C) {
  const uint32_t c_vecs = C >> 3;
  const uint64_t total_vecs = static_cast<uint64_t>(B) * N_atoms * c_vecs;
  const uint4* t4 = reinterpret_cast<const uint4*>(token_in);
  const uint4* s4 = skip_in ? reinterpret_cast<const uint4*>(skip_in) : nullptr;
  uint4* o4 = reinterpret_cast<uint4*>(atom_out);

  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total_vecs; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t cv = static_cast<uint32_t>(idx % c_vecs);
    const uint64_t ba = idx / c_vecs;
    const uint32_t b = static_cast<uint32_t>(ba / N_atoms);
    const uint32_t a = static_cast<uint32_t>(ba - static_cast<uint64_t>(b) * N_atoms);
    if (atom_mask && atom_mask[a] == 0u) {
      o4[idx] = make_uint4(0u, 0u, 0u, 0u);
      continue;
    }
    float base[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (s4) {
      const uint4 sv = s4[idx];
      base[0] = aw_bf16_lo(sv.x); base[1] = aw_bf16_hi(sv.x);
      base[2] = aw_bf16_lo(sv.y); base[3] = aw_bf16_hi(sv.y);
      base[4] = aw_bf16_lo(sv.z); base[5] = aw_bf16_hi(sv.z);
      base[6] = aw_bf16_lo(sv.w); base[7] = aw_bf16_hi(sv.w);
    }
    const int32_t t = atom_to_token[a];
    if (t >= 0 && static_cast<uint32_t>(t) < L) {
      const uint4 tv = t4[(static_cast<uint64_t>(b) * L + static_cast<uint32_t>(t)) * c_vecs + cv];
      base[0] += aw_bf16_lo(tv.x); base[1] += aw_bf16_hi(tv.x);
      base[2] += aw_bf16_lo(tv.y); base[3] += aw_bf16_hi(tv.y);
      base[4] += aw_bf16_lo(tv.z); base[5] += aw_bf16_hi(tv.z);
      base[6] += aw_bf16_lo(tv.w); base[7] += aw_bf16_hi(tv.w);
    }
    uint4 out_u;
    out_u.x = aw_pack_bf16x2(base[0], base[1]);
    out_u.y = aw_pack_bf16x2(base[2], base[3]);
    out_u.z = aw_pack_bf16x2(base[4], base[5]);
    out_u.w = aw_pack_bf16x2(base[6], base[7]);
    o4[idx] = out_u;
  }
}

// Deterministic atomic-free CSR atom -> token mean-pooling (optional ReLU + skip add).
// Fixed sequential traversal order over [offsets[t], offsets[t+1]) in FP32 => bit-exact!
__global__ void __launch_bounds__(256) aw_atom_to_token_pool_kernel(
    const bf* __restrict__ atom_in,
    const bf* skip_in,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ indices,
    const uint8_t* __restrict__ atom_mask,
    const float* __restrict__ inv_count,
    bf* token_out,
    uint32_t B,
    uint32_t L,
    uint32_t N_atoms,
    uint32_t C,
    uint8_t apply_relu,
    float denom_eps) {
  const uint64_t total = static_cast<uint64_t>(B) * L * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(idx % C);
    const uint64_t bt = idx / C;
    const uint32_t b = static_cast<uint32_t>(bt / L);
    const uint32_t t = static_cast<uint32_t>(bt - static_cast<uint64_t>(b) * L);

    const int32_t p0 = offsets[t];
    const int32_t p1 = offsets[t + 1u];
    const bf* a_b = atom_in + static_cast<uint64_t>(b) * N_atoms * C;
    float acc = 0.0f;
    uint32_t cnt = 0u;
    for (int32_t p = p0; p < p1; ++p) {
      const int32_t a = indices[p];
      if (a < 0 || static_cast<uint32_t>(a) >= N_atoms) continue;
      if (atom_mask && atom_mask[a] == 0u) continue;
      float v = aw_bf16_to_f32(a_b[static_cast<uint64_t>(a) * C + c]);
      if (apply_relu && v < 0.0f) v = 0.0f;
      acc += v;
      cnt += 1u;
    }
    const float sc = inv_count ? inv_count[t]
                               : ((cnt > 0u) ? (1.0f / (static_cast<float>(cnt) + denom_eps)) : 0.0f);
    const float base = skip_in ? aw_bf16_to_f32(skip_in[idx]) : 0.0f;
    token_out[idx] = aw_f32_to_bf16(fmaf(acc, sc, base));
  }
}

// Deterministic atomic-free reverse token -> atom gather-add.
__global__ void __launch_bounds__(256) aw_token_to_atom_broadcast_kernel(
    const bf* __restrict__ token_in,
    const bf* skip_in,
    const int32_t* __restrict__ atom_to_token,
    const uint8_t* __restrict__ atom_mask,
    bf* atom_out,
    uint32_t B,
    uint32_t L,
    uint32_t N_atoms,
    uint32_t C) {
  const uint64_t total = static_cast<uint64_t>(B) * N_atoms * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t c = static_cast<uint32_t>(idx % C);
    const uint64_t ba = idx / C;
    const uint32_t b = static_cast<uint32_t>(ba / N_atoms);
    const uint32_t a = static_cast<uint32_t>(ba - static_cast<uint64_t>(b) * N_atoms);
    if (atom_mask && atom_mask[a] == 0u) {
      atom_out[idx] = aw_f32_to_bf16(0.0f);
      continue;
    }
    const float base = skip_in ? aw_bf16_to_f32(skip_in[idx]) : 0.0f;
    const int32_t t = atom_to_token[a];
    float tv = 0.0f;
    if (t >= 0 && static_cast<uint32_t>(t) < L) {
      tv = aw_bf16_to_f32(token_in[(static_cast<uint64_t>(b) * L + static_cast<uint32_t>(t)) * C + c]);
    }
    atom_out[idx] = aw_f32_to_bf16(base + tv);
  }
}

int32_t aw_launch_d48_core(
    const PfAtomWindowAttnParams& p,
    const bf* q_ptr,
    const bf* k_ptr,
    const bf* v_ptr,
    const bf* g_ptr,
    const bf* atom_pair_bias,
    const int32_t* q_window_start,
    const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    bf* out_ptr,
    float* lse_out,
    uint64_t row_stride,
    float scale_log2e,
    cudaStream_t stream) noexcept {
  const uint32_t W = (p.W > 0u) ? p.W : ((p.N_atoms + kAtomWinQ - 1u) / kAtomWinQ);
  if (p.B == 1u) {
    dim3 grid(W, p.H, 1u);
    atom_window_attn_32x128_d48_b1_fwd_kernel<<<grid, 128u, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, g_ptr, atom_pair_bias,
        q_window_start, k_window_start, atom_mask_u8,
        out_ptr, lse_out, p.N_atoms, W, p.H, row_stride, p.clamp_k_window, scale_log2e);
  } else {
    dim3 grid(W, p.H, (p.B + 3u) / 4u);
    atom_window_attn_32x128_d48_b4_fwd_kernel<<<grid, 128u, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, g_ptr, atom_pair_bias,
        q_window_start, k_window_start, atom_mask_u8,
        out_ptr, lse_out, p.B, p.N_atoms, W, p.H, row_stride, p.clamp_k_window, scale_log2e);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

}  // namespace

int32_t pf_atom_precompute_window_biases_launch(
    uint32_t W,
    uint32_t H_a,
    uint32_t C_atompair,
    uint32_t n_blocks,
    uint8_t norm_z_kind,
    uint8_t norm_z_scale,
    uint8_t norm_z_offset,
    float eps_z,
    const PfAtomBiasProjDesc* block_descs,
    const void* z_atom,
    void* biases_out,
    cudaStream_t stream) noexcept {
  if (W == 0u || H_a == 0u || C_atompair == 0u || n_blocks == 0u) return AFM_PF_OK;
  if (!block_descs || !z_atom || !biases_out) return AFM_PF_ERR_INVALID_ARG;
  if (!(eps_z > 0.0f) || !std::isfinite(eps_z)) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t blk_stride = static_cast<uint64_t>(W) * H_a * kAtomWinQ * kAtomWinK;
  if (C_atompair <= 128u) {
    for (uint32_t b0 = 0u; b0 < n_blocks; b0 += kAwBiasPackMaxBlocks) {
      const uint32_t nb = std::min<uint32_t>(kAwBiasPackMaxBlocks, n_blocks - b0);
      AwBiasDescPack pack{};
      for (uint32_t i = 0u; i < nb; ++i) {
        const auto& d = block_descs[b0 + i];
        if (!d.z_proj_w) return AFM_PF_ERR_INVALID_ARG;
        pack.ln_z_s[i] = d.ln_z_s;
        pack.ln_z_b[i] = d.ln_z_b;
        pack.z_proj_w[i] = static_cast<const bf*>(d.z_proj_w);
        pack.z_proj_b[i] = d.z_proj_b;
      }
      dim3 grid(W, kAtomWinQ, 1u);
      aw_precompute_window_biases_mb_kernel<<<grid, 128u, 0, stream>>>(
          static_cast<const bf*>(z_atom), pack,
          static_cast<bf*>(biases_out) + static_cast<uint64_t>(b0) * blk_stride,
          W, H_a, C_atompair, nb, norm_z_kind, norm_z_scale, norm_z_offset, eps_z);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
    return AFM_PF_OK;
  }

  for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
    PfAtomWindowAttnParams bp{};
    bp.W = W;
    bp.N_atoms = W * kAtomWinQ;
    bp.H = H_a;
    bp.C_atompair = C_atompair;
    bp.norm_z_kind = norm_z_kind;
    bp.norm_z_scale = norm_z_scale;
    bp.norm_z_offset = norm_z_offset;
    bp.eps_z = eps_z;
    bp.ln_z_s = block_descs[blk].ln_z_s;
    bp.ln_z_b = block_descs[blk].ln_z_b;
    bp.z_proj_w = block_descs[blk].z_proj_w;
    bp.z_proj_b = block_descs[blk].z_proj_b;
    const int32_t rc = pf_atom_window_pair_bias_proj_launch(
        bp, z_atom, static_cast<bf*>(biases_out) + static_cast<uint64_t>(blk) * blk_stride, stream);
    if (rc != AFM_PF_OK) return rc;
  }
  return AFM_PF_OK;
}

int32_t pf_atom_window_transformer_fwd_launch(
    const PfAtomTransformerParams& p,
    const void* a_in,
    const void* s_cond,
    const void* z_atom_in,
    const void* atom_pair_biases_in,
    const int32_t* q_window_start,
    const int32_t* k_window_start,
    const uint8_t* atom_mask_u8,
    void* a_out,
    void* save_biases_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream) noexcept {
  if (p.B_samples == 0u || p.N_atoms == 0u || p.n_blocks == 0u ||
      p.C_atom == 0u || p.H_a == 0u || p.D_a == 0u) {
    return AFM_PF_OK;
  }
  if (p.B_samples > AFM_PF_MAX_BATCH || p.D_a > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (p.kv_mode > ATOM_KV_PARALLEL || p.ffn_mode > ATOM_FFN_SWIGLU_UG) return AFM_PF_ERR_INVALID_ARG;
  if (!a_in || !s_cond || !a_out || !p.blocks) return AFM_PF_ERR_INVALID_ARG;
  if (!atom_pair_biases_in && !z_atom_in) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t W = (p.W > 0u) ? p.W : ((p.N_atoms + kAtomWinQ - 1u) / kAtomWinQ);
  const uint64_t BN = static_cast<uint64_t>(p.B_samples) * p.N_atoms;
  const uint32_t C_a = p.C_atom;
  const uint32_t C_s = (p.C_s_cond > 0u) ? p.C_s_cond : C_a;
  const uint32_t H_f = (p.H_ffn > 0u) ? p.H_ffn : (2u * C_a);
  const uint32_t HD = p.H_a * p.D_a;
  const bool pad_d48 = (p.D_a > 32u && p.D_a < 48u);
  if (p.use_e4m3_qkvg && pad_d48) return AFM_PF_ERR_UNSUPPORTED;
  const uint32_t HD_pad = pad_d48 ? (p.H_a * kAtomWinD48) : HD;
  const uint64_t s_rows = p.s_cond_broadcast_b ? static_cast<uint64_t>(p.N_atoms) : BN;
  const uint64_t full_bias_blk_elems = static_cast<uint64_t>(W) * p.H_a * kAtomWinQ * kAtomWinK;
  const uint64_t bias_blk_elems =
      (atom_pair_biases_in != nullptr && p.bias_block_stride != UINT64_MAX)
          ? p.bias_block_stride
          : full_bias_blk_elems;

  const uint64_t need = pf_atom_transformer_scratch_bytes(p, atom_pair_biases_in != nullptr);
  if (!scratch || scratch_bytes < need) return AFM_PF_ERR_OOM;

  auto* ws = static_cast<uint8_t*>(scratch);
  const bf* biases_ptr = static_cast<const bf*>(atom_pair_biases_in);
  if (!biases_ptr) {
    const uint64_t bias_b = aw_align256_const(static_cast<uint64_t>(p.n_blocks) * full_bias_blk_elems * 2ULL);
    bf* bias_buf = reinterpret_cast<bf*>(ws);
    ws += bias_b;
    // Stack-allocate descriptors in chunks of 8 to guarantee zero heap allocation.
    for (uint32_t b0 = 0u; b0 < p.n_blocks; b0 += kAwBiasPackMaxBlocks) {
      const uint32_t nb = std::min<uint32_t>(kAwBiasPackMaxBlocks, p.n_blocks - b0);
      PfAtomBiasProjDesc descs[kAwBiasPackMaxBlocks];
      for (uint32_t i = 0u; i < nb; ++i) descs[i] = p.blocks[b0 + i].z_bias;
      const int32_t rc = pf_atom_precompute_window_biases_launch(
          W, p.H_a, p.C_atompair, nb, p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z,
          descs, z_atom_in, bias_buf + static_cast<uint64_t>(b0) * full_bias_blk_elems, stream);
      if (rc != AFM_PF_OK) return rc;
    }
    biases_ptr = bias_buf;
  }
  if (save_biases_out) {
    const uint64_t bsz = static_cast<uint64_t>(p.n_blocks) * full_bias_blk_elems * 2ULL;
    if (cudaMemcpyAsync(save_biases_out, biases_ptr, static_cast<size_t>(bsz),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return AFM_PF_ERR_CUDA;
    }
  }

  const uint64_t ping_b = (p.n_blocks > 1u) ? aw_align256_const(BN * C_a * 2ULL) : 0ULL;
  const uint64_t u_b = aw_align256_const(BN * C_a * 2ULL);
  const uint64_t s_hat_b = aw_align256_const(s_rows * C_s * 2ULL);
  const uint64_t sb_b = aw_align256_const(s_rows * 2ULL * C_a * 2ULL);

  bf* ping_buf = (p.n_blocks > 1u) ? reinterpret_cast<bf*>(ws) : nullptr;
  ws += ping_b;
  bf* u_buf = reinterpret_cast<bf*>(ws);
  ws += u_b;
  bf* s_hat = reinterpret_cast<bf*>(ws);
  ws += s_hat_b;
  bf* sb_buf = reinterpret_cast<bf*>(ws);
  ws += sb_b;
  uint8_t* phase_ws = ws;
  const uint64_t phase_ws_bytes =
      scratch_bytes - static_cast<uint64_t>(phase_ws - static_cast<uint8_t*>(scratch));

  const float scale = (p.scale_override > 0.0f)
                          ? p.scale_override
                          : (1.0f / std::sqrt(static_cast<float>(p.D_a)));
  const float scale_log2e = scale * kAwLog2e;

  for (uint32_t blk_i = 0u; blk_i < p.n_blocks; ++blk_i) {
    const auto& blk = p.blocks[blk_i];
    if (!blk.attn_g_w || !blk.attn_b_w || !blk.o_w || !blk.attn_og_w) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    const bf* cur_a = (blk_i == 0u) ? static_cast<const bf*>(a_in)
                                    : (((blk_i & 1u) == 1u) ? ping_buf : static_cast<const bf*>(a_out));
    bf* next_a = ((blk_i + 1u == p.n_blocks) || ((blk_i & 1u) == 1u))
                     ? static_cast<bf*>(a_out)
                     : ping_buf;
    const bf* blk_bias = biases_ptr + static_cast<uint64_t>(blk_i) * bias_blk_elems;

    // Partition attention scratch (scoped before FFN reuses phase_ws).
    uint8_t* ap = phase_ws;
    bf* v_buf = nullptr;
    if (p.kv_mode != ATOM_KV_NONE) {
      if (!blk.attn_kv_g_w || !blk.attn_kv_b_w) return AFM_PF_ERR_INVALID_ARG;
      v_buf = reinterpret_cast<bf*>(ap);
      ap += aw_align256_const(BN * C_a * 2ULL);
    }
    bf* qkvg = reinterpret_cast<bf*>(ap);
    ap += aw_align256_const(BN * 4ULL * HD * 2ULL);
    uint8_t* qkvg_e4m3 = nullptr;
    float* scales_4h = nullptr;
    if (p.use_e4m3_qkvg) {
      qkvg_e4m3 = ap;
      ap += aw_align256_const(BN * 4ULL * HD);
      scales_4h = reinterpret_cast<float*>(ap);
      ap += aw_align256_const(static_cast<uint64_t>(4u * p.H_a) * 4ULL);
    }
    bf* o_attn = reinterpret_cast<bf*>(ap);
    ap += aw_align256_const(BN * HD * 2ULL);
    bf* qkvg_pad = pad_d48 ? reinterpret_cast<bf*>(ap) : nullptr;
    if (pad_d48) ap += aw_align256_const(BN * 4ULL * HD_pad * 2ULL);
    bf* o_pad = pad_d48 ? reinterpret_cast<bf*>(ap) : nullptr;

    // Scope PfScopedCublas tightly so FFN double-gate call never nests PfScopedCublas locks!
    {
      PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
      if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
      cublasHandle_t h = blas.get();

      // 1) Attention AdaLN #1: u = AdaLN_a(cur_a, s_cond).
      const uint8_t q_mask_en = p.zero_invalid_queries ? 1u : 0u;
      const uint8_t s_mask_en = p.s_cond_broadcast_b ? 0u : q_mask_en;
      aw_norm_rows_bc_kernel<<<static_cast<unsigned>((BN + 3ULL) / 4ULL), 128u, 0, stream>>>(
          cur_a, u_buf, blk.attn_a_ln_s, atom_mask_u8, BN, p.N_atoms, C_a, q_mask_en, p.eps_a,
          p.mask_batch_stride);
      aw_norm_rows_bc_kernel<<<static_cast<unsigned>((s_rows + 3ULL) / 4ULL), 128u, 0, stream>>>(
          static_cast<const bf*>(s_cond), s_hat, blk.attn_s_ln_s, atom_mask_u8,
          s_rows, p.N_atoms, C_s, s_mask_en, p.eps_s, p.mask_batch_stride);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

      int32_t rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_s),
          s_hat, static_cast<int>(C_s), blk.attn_g_w, static_cast<int>(C_s),
          sb_buf, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_s),
          s_hat, static_cast<int>(C_s), blk.attn_b_w, static_cast<int>(C_s),
          sb_buf + s_rows * C_a, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      aw_adaln_modulate_bc_kernel<<<aw_grid_256(BN * C_a), 256u, 0, stream>>>(
          u_buf, sb_buf, sb_buf + s_rows * C_a, blk.attn_g_b, atom_mask_u8,
          BN, p.N_atoms, C_a, C_a, p.s_cond_broadcast_b, p.mask_batch_stride, q_mask_en);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

      // 2) Optional Dual-AdaLN #2 for KV:
      //    ATOM_KV_CHAINED  (1): v = AdaLN_kv(u, s)      [OpenDDE / Protenix!]
      //    ATOM_KV_PARALLEL (2): v = AdaLN_k(cur_a, s)   [OpenFold-3!]
      if (p.kv_mode != ATOM_KV_NONE) {
        const bf* kv_src = (p.kv_mode == ATOM_KV_CHAINED) ? u_buf : cur_a;
        aw_norm_rows_bc_kernel<<<static_cast<unsigned>((BN + 3ULL) / 4ULL), 128u, 0, stream>>>(
            kv_src, v_buf, blk.attn_kv_a_ln_s, atom_mask_u8, BN, p.N_atoms, C_a, q_mask_en, p.eps_a,
            p.mask_batch_stride);
        if (blk.attn_kv_s_ln_s != blk.attn_s_ln_s) {
          aw_norm_rows_bc_kernel<<<static_cast<unsigned>((s_rows + 3ULL) / 4ULL), 128u, 0, stream>>>(
              static_cast<const bf*>(s_cond), s_hat, blk.attn_kv_s_ln_s, atom_mask_u8,
              s_rows, p.N_atoms, C_s, s_mask_en, p.eps_s, p.mask_batch_stride);
        }
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_s),
            s_hat, static_cast<int>(C_s), blk.attn_kv_g_w, static_cast<int>(C_s),
            sb_buf, static_cast<int>(C_a));
        if (rc != AFM_PF_OK) return rc;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_s),
            s_hat, static_cast<int>(C_s), blk.attn_kv_b_w, static_cast<int>(C_s),
            sb_buf + s_rows * C_a, static_cast<int>(C_a));
        if (rc != AFM_PF_OK) return rc;
        aw_adaln_modulate_bc_kernel<<<aw_grid_256(BN * C_a), 256u, 0, stream>>>(
            v_buf, sb_buf, sb_buf + s_rows * C_a, blk.attn_kv_g_b, atom_mask_u8,
            BN, p.N_atoms, C_a, C_a, p.s_cond_broadcast_b, p.mask_batch_stride, q_mask_en);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }

      // 3) Project Q, K, V, G directly into packed [BN, 4*HD] qkvg buffer (zero repack copy!).
      const int ldc_qkvg = static_cast<int>(4u * HD);
      if (p.kv_mode == ATOM_KV_NONE && blk.w_qkvg != nullptr) {
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(BN), ldc_qkvg, static_cast<int>(C_a),
            u_buf, static_cast<int>(C_a), blk.w_qkvg, static_cast<int>(C_a),
            qkvg, ldc_qkvg);
        if (rc != AFM_PF_OK) return rc;
      } else {
        const bf* q_w = nullptr;
        const bf* g_w = nullptr;
        const bf* kv_w = nullptr;
        if (blk.w_qg && blk.w_kv) {
          q_w = static_cast<const bf*>(blk.w_qg);
          g_w = q_w + static_cast<uint64_t>(HD) * C_a;
          kv_w = static_cast<const bf*>(blk.w_kv);
        } else if (blk.w_qkvg) {
          const bf* base_w = static_cast<const bf*>(blk.w_qkvg);
          q_w = base_w;
          kv_w = base_w + static_cast<uint64_t>(HD) * C_a;
          g_w = base_w + 3ULL * HD * C_a;
        } else {
          return AFM_PF_ERR_INVALID_ARG;
        }
        const bf* kv_in = (p.kv_mode == ATOM_KV_NONE) ? u_buf : v_buf;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(BN), static_cast<int>(HD), static_cast<int>(C_a),
            u_buf, static_cast<int>(C_a), q_w, static_cast<int>(C_a), qkvg, ldc_qkvg);
        if (rc != AFM_PF_OK) return rc;
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(BN), static_cast<int>(2u * HD), static_cast<int>(C_a),
            kv_in, static_cast<int>(C_a), kv_w, static_cast<int>(C_a), qkvg + HD, ldc_qkvg);
        if (rc != AFM_PF_OK) return rc;
        if (p.has_gate) {
          rc = pf_rm_gemm_nt_bf16(
              h, static_cast<int>(BN), static_cast<int>(HD), static_cast<int>(C_a),
              u_buf, static_cast<int>(C_a), g_w, static_cast<int>(C_a), qkvg + 3ULL * HD, ldc_qkvg);
          if (rc != AFM_PF_OK) return rc;
        }
      }
      if (blk.q_b || blk.g_b) {
        aw_add_qg_bias_kernel<<<aw_grid_256(BN * HD), 256u, 0, stream>>>(
            qkvg, blk.q_b, p.has_gate ? blk.g_b : nullptr, BN, HD);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      if (p.has_qk_norm) {
        PfBoltzGenQkNormParams qp{};
        qp.num_tokens = BN;
        qp.H = p.H_a;
        qp.D = p.D_a;
        qp.eps = (std::isfinite(p.eps_qk) && p.eps_qk > 0.0f) ? p.eps_qk : p.eps_a;
        qp.q_norm_s = blk.q_norm_s;
        qp.q_norm_b = blk.q_norm_b;
        qp.k_norm_s = blk.k_norm_s;
        qp.k_norm_b = blk.k_norm_b;
        rc = pf_boltzgen_qk_norm_packed_qkvg_launch(qp, qkvg, stream);
        if (rc != AFM_PF_OK) return rc;
      }

      // 4) 32x128 Windowed Attention: D=32 V2 TC, D=36->48 padded TC, D=48 TC, or scalar fallback.
      // When mask_batch_stride != 0 and B > 1, loop attention core per sample so each sample
      // uses its own exact [N_atoms] mask slice while keeping QKV/O/AdaLN/FFN fully batched!
      const uint32_t attn_splits =
          (atom_mask_u8 && p.mask_batch_stride != 0ULL && p.B_samples > 1u) ? p.B_samples : 1u;
      const uint32_t attn_b_per = (attn_splits > 1u) ? 1u : p.B_samples;
      for (uint32_t sb = 0u; sb < attn_splits; ++sb) {
        const uint64_t tok_off = static_cast<uint64_t>(sb) * p.N_atoms;
        const uint8_t* mb_ptr =
            atom_mask_u8 ? (atom_mask_u8 + static_cast<uint64_t>(sb) * p.mask_batch_stride) : nullptr;
        bf* qkvg_s = qkvg + tok_off * 4ULL * HD;
        bf* o_attn_s = o_attn + tok_off * HD;

        PfAtomWindowAttnParams ap_p{};
        ap_p.B = attn_b_per;
        ap_p.N_atoms = p.N_atoms;
        ap_p.W = W;
        ap_p.H = p.H_a;
        ap_p.D = p.D_a;
        ap_p.clamp_k_window = p.clamp_k_window;
        ap_p.has_gate = p.has_gate;
        ap_p.packed_qkvg = 1u;
        ap_p.scale_override = p.scale_override;

        if (p.D_a == kAwD32) {
          if (p.use_e4m3_qkvg) {
            rc = pf_atom_window_pack_qkvg_e4m3_launch(
                ap_p, qkvg_s, nullptr, nullptr, nullptr, qkvg_e4m3 + tok_off * 4ULL * HD,
                scales_4h, 0u, stream);
            if (rc != AFM_PF_OK) return rc;
            rc = pf_atom_window_attn_core_v2_launch(
                ap_p, qkvg_e4m3 + tok_off * 4ULL * HD, nullptr, nullptr, nullptr, scales_4h, 1u,
                p.share_4win, blk_bias, q_window_start, k_window_start, mb_ptr, o_attn_s, nullptr,
                stream);
          } else {
            rc = pf_atom_window_attn_core_v2_launch(
                ap_p, qkvg_s, nullptr, nullptr, nullptr, nullptr, 0u, p.share_4win,
                blk_bias, q_window_start, k_window_start, mb_ptr, o_attn_s, nullptr, stream);
          }
        } else if (p.D_a == kAtomWinD48 && aw_is_16b_aligned(qkvg_s) && aw_is_16b_aligned(blk_bias)) {
          const bf* gp = p.has_gate ? (qkvg_s + 3ULL * HD) : nullptr;
          rc = aw_launch_d48_core(
              ap_p, qkvg_s, qkvg_s + HD, qkvg_s + 2ULL * HD, gp, blk_bias,
              q_window_start, k_window_start, mb_ptr,
              o_attn_s, nullptr, 4ULL * HD, scale_log2e, stream);
        } else if (pad_d48 && aw_is_16b_aligned(blk_bias)) {
          bf* qp_s = qkvg_pad + tok_off * 4ULL * HD_pad;
          bf* op_s = o_pad + tok_off * HD_pad;
          aw_pad_head_dim_kernel<<<aw_grid_256(static_cast<uint64_t>(attn_b_per) * p.N_atoms * 4ULL * HD_pad), 256u, 0, stream>>>(
              qkvg_s, qp_s, static_cast<uint64_t>(attn_b_per) * p.N_atoms * 4ULL, p.H_a, p.D_a, kAtomWinD48);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
          PfAtomWindowAttnParams ap48 = ap_p;
          ap48.D = kAtomWinD48;
          const bf* gp = p.has_gate ? (qp_s + 3ULL * HD_pad) : nullptr;
          rc = aw_launch_d48_core(
              ap48, qp_s, qp_s + HD_pad, qp_s + 2ULL * HD_pad, gp, blk_bias,
              q_window_start, k_window_start, mb_ptr,
              op_s, nullptr, 4ULL * HD_pad, scale_log2e, stream);
          if (rc != AFM_PF_OK) return rc;
          aw_unpad_head_dim_kernel<<<aw_grid_256(static_cast<uint64_t>(attn_b_per) * p.N_atoms * HD), 256u, 0, stream>>>(
              op_s, o_attn_s, static_cast<uint64_t>(attn_b_per) * p.N_atoms, p.H_a, kAtomWinD48, p.D_a);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        } else {
          rc = pf_atom_window_attn_core_launch(
              ap_p, qkvg_s, nullptr, nullptr, nullptr, blk_bias,
              q_window_start, k_window_start, mb_ptr, o_attn_s, nullptr, stream);
        }
        if (rc != AFM_PF_OK) return rc;
      }

      // 5) OutProj + RAW s_cond output gate + residual -> next_a.
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(BN), static_cast<int>(C_a), static_cast<int>(HD),
          o_attn, static_cast<int>(HD), blk.o_w, static_cast<int>(HD),
          u_buf, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      if (blk.o_b) {
        aw_add_o_bias_kernel<<<aw_grid_256(BN * C_a), 256u, 0, stream>>>(u_buf, blk.o_b, BN, C_a);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_s),
          s_cond, static_cast<int>(C_s), blk.attn_og_w, static_cast<int>(C_s),
          sb_buf, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      aw_gated_res_bc_kernel<<<aw_grid_256(BN * C_a), 256u, 0, stream>>>(
          cur_a, u_buf, sb_buf, blk.attn_og_b, atom_mask_u8,
          next_a, BN, p.N_atoms, C_a, p.s_cond_broadcast_b, p.mask_batch_stride, q_mask_en);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }

    // 6) FFN Transition (+ optional post_lnorm):
    const uint8_t q_mask_en = p.zero_invalid_queries ? 1u : 0u;
    const uint8_t s_mask_en = p.s_cond_broadcast_b ? 0u : q_mask_en;
    if (p.ffn_mode == ATOM_FFN_DOUBLE_GATE) {
      PfBoltzGenCondTransParams ct{};
      ct.num_tokens = BN;
      ct.C_a = C_a;
      ct.C_cond = C_s;
      ct.H = H_f;
      ct.has_post_ln = p.has_post_ln;
      ct.eps_a = p.eps_a;
      ct.eps_s = p.eps_s;
      ct.eps_post = p.eps_post;
      ct.adaln_s_ln_s = blk.ffn_s_ln_s;
      ct.adaln_scale_w = blk.ffn_g_w;
      ct.adaln_scale_b = blk.ffn_g_b;
      ct.adaln_bias_w = blk.ffn_b_w;
      ct.w_ugv = blk.ffn_w_ugv;
      ct.w_swish = blk.ffn_w_swish;
      ct.w_ab = blk.ffn_w_ab;
      ct.w_ba = blk.ffn_w_out;
      ct.og_w = blk.ffn_og_w;
      ct.og_b = blk.ffn_og_b;
      ct.post_ln_s = blk.post_ln_s;
      ct.post_ln_b = blk.post_ln_b;
      ct.cond_L = (p.s_cond_broadcast_b && p.B_samples > 1u) ? static_cast<uint64_t>(p.N_atoms) : 0ULL;

      // Single vectorized batched launch even when B > 1 with broadcast s_cond!
      const int32_t rc = pf_boltzgen_cond_trans_fwd_launch(
          ct, next_a, s_cond, next_a, next_a, phase_ws, phase_ws_bytes,
          cublas_ws, cublas_ws_bytes, dev, stream);
      if (rc != AFM_PF_OK) return rc;
      if (atom_mask_u8 && q_mask_en) {
        aw_zero_masked_rows_kernel<<<aw_grid_256(BN * C_a), 256u, 0, stream>>>(
            next_a, atom_mask_u8, BN, p.N_atoms, C_a, p.mask_batch_stride);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
    } else {
      if (!blk.ffn_g_w || !blk.ffn_b_w || !blk.ffn_w_out || !blk.ffn_og_w) {
        return AFM_PF_ERR_INVALID_ARG;
      }
      const bf* w_ab_all = static_cast<const bf*>(blk.ffn_w_ugv ? blk.ffn_w_ugv : blk.ffn_w_swish);
      if (!w_ab_all) return AFM_PF_ERR_INVALID_ARG;
      const uint8_t gate_first = (p.ffn_mode == ATOM_FFN_SWIGLU) ? 1u : 0u;
      const uint32_t sw_mode = gate_first ? AFM_PF_SWIGLU_GATE_UP : AFM_PF_SWIGLU_UP_GATE;

      bf* ab_buf = reinterpret_cast<bf*>(phase_ws);
      bf* h_buf = reinterpret_cast<bf*>(phase_ws + aw_align256_const(BN * 2ULL * H_f * 2ULL));

      PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
      if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
      cublasHandle_t h = blas.get();

      aw_norm_rows_bc_kernel<<<static_cast<unsigned>((BN + 3ULL) / 4ULL), 128u, 0, stream>>>(
          next_a, u_buf, nullptr, atom_mask_u8, BN, p.N_atoms, C_a, q_mask_en, p.eps_a,
          p.mask_batch_stride);
      aw_norm_rows_bc_kernel<<<static_cast<unsigned>((s_rows + 3ULL) / 4ULL), 128u, 0, stream>>>(
          static_cast<const bf*>(s_cond), s_hat, blk.ffn_s_ln_s, atom_mask_u8,
          s_rows, p.N_atoms, C_s, s_mask_en, p.eps_s, p.mask_batch_stride);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

      int32_t rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_s),
          s_hat, static_cast<int>(C_s), blk.ffn_g_w, static_cast<int>(C_s),
          sb_buf, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_s),
          s_hat, static_cast<int>(C_s), blk.ffn_b_w, static_cast<int>(C_s),
          sb_buf + s_rows * C_a, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      aw_adaln_modulate_bc_kernel<<<aw_grid_256(BN * C_a), 256u, 0, stream>>>(
          u_buf, sb_buf, sb_buf + s_rows * C_a, blk.ffn_g_b, atom_mask_u8,
          BN, p.N_atoms, C_a, C_a, p.s_cond_broadcast_b, p.mask_batch_stride, q_mask_en);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

      // Reuse small-M fused 32x64x32 TC SwiGLU kernel when BN <= 512!
      int32_t sm_rc = AFM_PF_ERR_UNSUPPORTED;
      if (BN <= static_cast<uint64_t>(kBgSmallMMaxTokens)) {
        sm_rc = pf_boltzgen_small_m_gated_swiglu_tc_launch(
            u_buf, w_ab_all, w_ab_all + static_cast<uint64_t>(H_f) * C_a, nullptr,
            h_buf, BN, C_a, H_f, sw_mode, stream);
        if (sm_rc != AFM_PF_OK && sm_rc != AFM_PF_ERR_UNSUPPORTED) return sm_rc;
      }
      if (sm_rc != AFM_PF_OK) {
        rc = pf_rm_gemm_nt_bf16(
            h, static_cast<int>(BN), static_cast<int>(2u * H_f), static_cast<int>(C_a),
            u_buf, static_cast<int>(C_a), w_ab_all, static_cast<int>(C_a),
            ab_buf, static_cast<int>(2u * H_f));
        if (rc != AFM_PF_OK) return rc;
        aw_swiglu_act_kernel<<<aw_grid_256(BN * H_f), 256u, 0, stream>>>(
            ab_buf, h_buf, BN, H_f, gate_first);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }

      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(BN), static_cast<int>(C_a), static_cast<int>(H_f),
          h_buf, static_cast<int>(H_f), blk.ffn_w_out, static_cast<int>(H_f),
          u_buf, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(s_rows), static_cast<int>(C_a), static_cast<int>(C_s),
          s_cond, static_cast<int>(C_s), blk.ffn_og_w, static_cast<int>(C_s),
          sb_buf, static_cast<int>(C_a));
      if (rc != AFM_PF_OK) return rc;

      if (p.has_post_ln) {
        aw_gated_res_postln_bc_kernel<<<static_cast<unsigned>((BN + 3ULL) / 4ULL), 128u, 0, stream>>>(
            next_a, u_buf, sb_buf, blk.ffn_og_b, blk.post_ln_s, blk.post_ln_b, atom_mask_u8,
            next_a, BN, p.N_atoms, C_a, p.s_cond_broadcast_b, p.eps_post,
            p.mask_batch_stride, q_mask_en);
      } else {
        aw_gated_res_bc_kernel<<<aw_grid_256(BN * C_a), 256u, 0, stream>>>(
            next_a, u_buf, sb_buf, blk.ffn_og_b, atom_mask_u8,
            next_a, BN, p.N_atoms, C_a, p.s_cond_broadcast_b,
            p.mask_batch_stride, q_mask_en);
      }
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
}

int32_t pf_atom_swa_transformer_fwd_launch(
    const PfAtomSwaParams& p,
    const void* a_in,
    const void* rope_cos,
    const void* rope_sin,
    const uint8_t* atom_mask_u8,
    void* a_out,
    void* scratch,
    uint64_t scratch_bytes,
    void* cublas_ws,
    uint64_t cublas_ws_bytes,
    int dev,
    cudaStream_t stream,
    const void* c_cond) noexcept {
  if (p.B_samples == 0u || p.N_atoms == 0u || p.n_blocks == 0u ||
      p.C_atom == 0u || p.H_a == 0u || p.D_a == 0u) {
    return AFM_PF_OK;
  }
  if (p.B_samples > AFM_PF_MAX_BATCH || p.D_a > 64u || (p.D_a & 1u) != 0u) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (p.zero_invalid_queries && p.zero_invalid_attn_only) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!a_in || !a_out || !p.blocks) return AFM_PF_ERR_INVALID_ARG;
  if ((rope_cos == nullptr) != (rope_sin == nullptr)) return AFM_PF_ERR_INVALID_ARG;
  if (!p.mod_is_precomputed && !c_cond) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t need = pf_atom_swa_scratch_bytes(p);
  if (!scratch || scratch_bytes < need) return AFM_PF_ERR_OOM;

  const uint32_t W = (p.N_atoms + kAtomSwaWinQ - 1u) / kAtomSwaWinQ;
  const uint64_t BN = static_cast<uint64_t>(p.B_samples) * p.N_atoms;
  const uint64_t U = p.mod_broadcast_b ? static_cast<uint64_t>(p.N_atoms) : BN;
  const uint32_t C_a = p.C_atom;
  const uint32_t C_s = (p.C_cond > 0u) ? p.C_cond : C_a;
  const uint32_t HD = p.H_a * p.D_a;
  const uint32_t H_f = (p.H_ffn > 0u) ? p.H_ffn : (2u * C_a);
  const uint32_t qkv_mult = p.has_gate ? 4u : 3u;
  const uint64_t qkv_stride = static_cast<uint64_t>(qkv_mult) * HD;
  const uint8_t eff_rope_layout = p.rope_interleaved ? 2u : p.rope_layout;
  const uint32_t eff_rope_width =
      (p.rope_width > 0u) ? p.rope_width : ((eff_rope_layout == 1u) ? p.D_a : (p.D_a >> 1));

  auto* ws = static_cast<uint8_t*>(scratch);
  const uint64_t ping_b = (p.n_blocks > 1u) ? aw_align256_const(BN * C_a * 2ULL) : 0ULL;
  const uint64_t u_b = aw_align256_const(BN * C_a * 2ULL);
  bf* ping_buf = (p.n_blocks > 1u) ? reinterpret_cast<bf*>(ws) : nullptr;
  ws += ping_b;
  bf* u_buf = reinterpret_cast<bf*>(ws);
  ws += u_b;
  bf* raw_mod_buf = nullptr;
  const bf* cond_for_gemm = static_cast<const bf*>(c_cond);
  if (!p.mod_is_precomputed) {
    const uint64_t mod_blk_b = aw_align256_const(
        (p.mod_w_contiguous ? static_cast<uint64_t>(p.n_blocks) : 1ULL) * U * 6ULL * C_a * 2ULL);
    raw_mod_buf = reinterpret_cast<bf*>(ws);
    ws += mod_blk_b;
    if (p.mod_silu) {
      const uint64_t silu_b = aw_align256_const(U * C_s * 2ULL);
      bf* silu_buf = reinterpret_cast<bf*>(ws);
      ws += silu_b;
      aw_silu_bf16_kernel<<<aw_grid_256(U * C_s), 256u, 0, stream>>>(
          static_cast<const bf*>(c_cond), silu_buf, U * C_s);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      cond_for_gemm = silu_buf;
    }
  }
  uint8_t* phase_ws = ws;

  const float scale = (p.scale_override > 0.0f)
                          ? p.scale_override
                          : (1.0f / std::sqrt(static_cast<float>(p.D_a)));
  const float scale_log2e = scale * kAwLog2e;
  const uint8_t gate_first = (p.ffn_mode == ATOM_FFN_SWIGLU) ? 1u : 0u;
  const uint32_t sw_mode = gate_first ? AFM_PF_SWIGLU_GATE_UP : AFM_PF_SWIGLU_UP_GATE;

  PfScopedCublas blas(dev, stream, cublas_ws, cublas_ws_bytes);
  if (!blas) return AFM_PF_ERR_CAPTURE_UNSAFE;
  cublasHandle_t h = blas.get();

  // Single-GEMM folded modulation across all n_blocks when mod_w is packed contiguously!
  if (!p.mod_is_precomputed && p.mod_w_contiguous) {
    if (!p.blocks[0].mod_w) return AFM_PF_ERR_INVALID_ARG;
    const int32_t mrc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(U), static_cast<int>(p.n_blocks * 6u * C_a), static_cast<int>(C_s),
        cond_for_gemm, static_cast<int>(C_s), p.blocks[0].mod_w, static_cast<int>(C_s),
        raw_mod_buf, static_cast<int>(p.n_blocks * 6u * C_a));
    if (mrc != AFM_PF_OK) return mrc;
  }

  for (uint32_t blk_i = 0u; blk_i < p.n_blocks; ++blk_i) {
    const auto& blk = p.blocks[blk_i];
    if (!blk.w_qkv || !blk.o_w || !blk.ffn_w_gate_up || !blk.ffn_w_down) {
      return AFM_PF_ERR_INVALID_ARG;
    }
    const bf* mod = nullptr;
    if (p.mod_is_precomputed) {
      if (!blk.mod_6way) return AFM_PF_ERR_INVALID_ARG;
      mod = static_cast<const bf*>(blk.mod_6way);
    } else if (p.mod_w_contiguous) {
      bf* mb = raw_mod_buf + static_cast<uint64_t>(blk_i) * U * 6ULL * C_a;
      if (blk.mod_b) {
        aw_add_o_bias_kernel<<<aw_grid_256(U * 6ULL * C_a), 256u, 0, stream>>>(mb, blk.mod_b, U, 6u * C_a);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      mod = mb;
    } else {
      if (!blk.mod_w) return AFM_PF_ERR_INVALID_ARG;
      const int32_t mrc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(U), static_cast<int>(6u * C_a), static_cast<int>(C_s),
          cond_for_gemm, static_cast<int>(C_s), blk.mod_w, static_cast<int>(C_s),
          raw_mod_buf, static_cast<int>(6u * C_a));
      if (mrc != AFM_PF_OK) return mrc;
      if (blk.mod_b) {
        aw_add_o_bias_kernel<<<aw_grid_256(U * 6ULL * C_a), 256u, 0, stream>>>(raw_mod_buf, blk.mod_b, U, 6u * C_a);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
      mod = raw_mod_buf;
    }
    const bf* cur_a = (blk_i == 0u) ? static_cast<const bf*>(a_in)
                                    : (((blk_i & 1u) == 1u) ? ping_buf : static_cast<const bf*>(a_out));
    bf* next_a = ((blk_i + 1u == p.n_blocks) || ((blk_i & 1u) == 1u))
                     ? static_cast<bf*>(a_out)
                     : ping_buf;

    // 1) Weightless RMSNorm + DiT adaLN-Zero MSA modulation.
    // When mod_is_precomputed==0, SiLU was already applied to c_cond before the mod GEMM.
    const uint8_t precomp_mod_silu = (p.mod_is_precomputed && p.mod_silu) ? 1u : 0u;
    aw_rms_dit_modulate_v2_kernel<<<static_cast<unsigned>((BN + 3ULL) / 4ULL), 128u, 0, stream>>>(
        cur_a, mod, atom_mask_u8, u_buf, BN, p.N_atoms, C_a, 0u, 1u, p.mod_broadcast_b, p.eps,
        p.mask_batch_stride, p.zero_invalid_queries, precomp_mod_silu);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // 2) QKV(G) GEMM + optional bias + QK-RMSNorm (optional learned weights) + 3D RoPE.
    bf* qkv = reinterpret_cast<bf*>(phase_ws);
    bf* o_attn = reinterpret_cast<bf*>(phase_ws + aw_align256_const(BN * qkv_stride * 2ULL));
    int32_t rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(BN), static_cast<int>(qkv_stride), static_cast<int>(C_a),
        u_buf, static_cast<int>(C_a), blk.w_qkv, static_cast<int>(C_a),
        qkv, static_cast<int>(qkv_stride));
    if (rc != AFM_PF_OK) return rc;
    if (blk.q_b || blk.k_b || blk.v_b || blk.g_b) {
      aw_add_qkvg_bias_kernel<<<aw_grid_256(BN * HD), 256u, 0, stream>>>(
          qkv, blk.q_b, blk.k_b, blk.v_b, p.has_gate ? blk.g_b : nullptr, BN, HD, qkv_mult);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
    if (p.qk_norm || (rope_cos && rope_sin)) {
      aw_qk_rmsnorm_rope_v2_kernel<<<static_cast<unsigned>((2ULL * BN * p.H_a + 3ULL) / 4ULL), 128u, 0, stream>>>(
          qkv, rope_cos, rope_sin, blk.q_norm_s, blk.k_norm_s,
          BN, p.N_atoms, p.H_a, p.D_a, qkv_mult,
          p.rope_broadcast_b, p.rope_is_bf16, eff_rope_layout, eff_rope_width,
          p.qk_norm, p.eps_qk);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }

    // 3) +-half_window SWA attention (TC 32x160 for D==32 && half_window==64; scalar fallback).
    const uint8_t attn_zero_q = (p.zero_invalid_queries || p.zero_invalid_attn_only) ? 1u : 0u;
    const bf* gp = p.has_gate ? (qkv + 3ULL * HD) : nullptr;
    const bool use_swa_tc = (p.D_a == kAwD32) && (p.half_window == kAtomSwaHalfWindow) &&
                            aw_is_16b_aligned(qkv) && ((qkv_stride & 7ULL) == 0ULL);
    dim3 grid(W, p.H_a, p.B_samples);
    if (use_swa_tc) {
      atom_swa_32x160_d32_fwd_kernel<<<grid, 128u, 0, stream>>>(
          qkv, qkv + HD, qkv + 2ULL * HD, gp, atom_mask_u8,
          o_attn, p.B_samples, p.N_atoms, W, p.H_a, qkv_stride, scale_log2e,
          p.mask_batch_stride, attn_zero_q);
    } else {
      atom_swa_scalar_fwd_kernel<<<grid, 128u, 0, stream>>>(
          qkv, qkv + HD, qkv + 2ULL * HD, gp, atom_mask_u8,
          o_attn, p.B_samples, p.N_atoms, W, p.H_a, p.D_a,
          static_cast<int32_t>(p.half_window), qkv_stride, scale,
          p.mask_batch_stride, attn_zero_q);
    }
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // 4) OutProj + fused (raw gate_msa residual + RMSNorm + MLP shift/scale modulation).
    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(BN), static_cast<int>(C_a), static_cast<int>(HD),
        o_attn, static_cast<int>(HD), blk.o_w, static_cast<int>(HD),
        qkv, static_cast<int>(C_a));
    if (rc != AFM_PF_OK) return rc;
    if (blk.o_b) {
      aw_add_o_bias_kernel<<<aw_grid_256(BN * C_a), 256u, 0, stream>>>(qkv, blk.o_b, BN, C_a);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
    aw_dit_gated_res_rms_mod_v2_kernel<<<static_cast<unsigned>((BN + 3ULL) / 4ULL), 128u, 0, stream>>>(
        cur_a, qkv, mod, atom_mask_u8, next_a, u_buf,
        BN, p.N_atoms, C_a, 2u, 3u, 4u, p.mod_broadcast_b, p.eps,
        p.mask_batch_stride, p.zero_invalid_queries, precomp_mod_silu, p.zero_invalid_attn_only);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

    // 5) SwiGLU MLP (reusing small-M 32x64x32 TC kernel when BN <= 512!) + raw gate_mlp residual.
    bf* ab_buf = reinterpret_cast<bf*>(phase_ws);
    bf* h_buf = reinterpret_cast<bf*>(phase_ws + aw_align256_const(BN * 2ULL * H_f * 2ULL));
    const bf* w_gu = static_cast<const bf*>(blk.ffn_w_gate_up);
    int32_t sm_rc = AFM_PF_ERR_UNSUPPORTED;
    if (BN <= static_cast<uint64_t>(kBgSmallMMaxTokens)) {
      sm_rc = pf_boltzgen_small_m_gated_swiglu_tc_launch(
          u_buf, w_gu, w_gu + static_cast<uint64_t>(H_f) * C_a, nullptr,
          h_buf, BN, C_a, H_f, sw_mode, stream);
      if (sm_rc != AFM_PF_OK && sm_rc != AFM_PF_ERR_UNSUPPORTED) return sm_rc;
    }
    if (sm_rc != AFM_PF_OK) {
      rc = pf_rm_gemm_nt_bf16(
          h, static_cast<int>(BN), static_cast<int>(2u * H_f), static_cast<int>(C_a),
          u_buf, static_cast<int>(C_a), w_gu, static_cast<int>(C_a),
          ab_buf, static_cast<int>(2u * H_f));
      if (rc != AFM_PF_OK) return rc;
      aw_swiglu_act_kernel<<<aw_grid_256(BN * H_f), 256u, 0, stream>>>(
          ab_buf, h_buf, BN, H_f, gate_first);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }

    rc = pf_rm_gemm_nt_bf16(
        h, static_cast<int>(BN), static_cast<int>(C_a), static_cast<int>(H_f),
        h_buf, static_cast<int>(H_f), blk.ffn_w_down, static_cast<int>(H_f),
        u_buf, static_cast<int>(C_a));
    if (rc != AFM_PF_OK) return rc;
    if (blk.ffn_down_b) {
      aw_add_o_bias_kernel<<<aw_grid_256(BN * C_a), 256u, 0, stream>>>(u_buf, blk.ffn_down_b, BN, C_a);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    }
    aw_dit_gated_res_rms_mod_v2_kernel<<<static_cast<unsigned>((BN + 3ULL) / 4ULL), 128u, 0, stream>>>(
        next_a, u_buf, mod, atom_mask_u8, next_a, nullptr,
        BN, p.N_atoms, C_a, 5u, 0u, 0u, p.mod_broadcast_b, p.eps,
        p.mask_batch_stride, p.zero_invalid_queries, precomp_mod_silu);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

int32_t pf_atom_to_token_pool_fwd(
    const PfAtomPoolParams& p,
    const void* atom_in,
    const void* skip_in,
    const int32_t* token_atom_offsets,
    const int32_t* token_atom_indices,
    const uint8_t* atom_mask_u8,
    const float* inv_count,
    void* token_out,
    cudaStream_t stream) noexcept {
  if (p.B_samples == 0u || p.L_tokens == 0u || p.C == 0u) return AFM_PF_OK;
  if (!atom_in || !token_atom_offsets || !token_out) return AFM_PF_ERR_INVALID_ARG;
  if (p.N_atoms > 0u && !token_atom_indices) return AFM_PF_ERR_INVALID_ARG;
  if (!(p.denom_eps >= 0.0f) || !std::isfinite(p.denom_eps)) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t work = static_cast<uint64_t>(p.B_samples) * p.L_tokens * p.C;
  const bool use_vec = ((p.C & 7u) == 0u) && aw_is_16b_aligned(atom_in) &&
                       aw_is_16b_aligned(token_out) && (!skip_in || aw_is_16b_aligned(skip_in));
  if (use_vec) {
    aw_atom_to_token_pool_vec_kernel<<<aw_grid_256(work >> 3), 256u, 0, stream>>>(
        static_cast<const bf*>(atom_in),
        static_cast<const bf*>(skip_in),
        token_atom_offsets,
        token_atom_indices,
        atom_mask_u8,
        inv_count,
        static_cast<bf*>(token_out),
        p.B_samples, p.L_tokens, p.N_atoms, p.C, p.apply_relu, p.denom_eps);
  } else {
    aw_atom_to_token_pool_kernel<<<aw_grid_256(work), 256u, 0, stream>>>(
        static_cast<const bf*>(atom_in),
        static_cast<const bf*>(skip_in),
        token_atom_offsets,
        token_atom_indices,
        atom_mask_u8,
        inv_count,
        static_cast<bf*>(token_out),
        p.B_samples, p.L_tokens, p.N_atoms, p.C, p.apply_relu, p.denom_eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_token_to_atom_broadcast_fwd(
    const PfTokenBroadcastParams& p,
    const void* token_in,
    const void* skip_in,
    const int32_t* atom_to_token,
    const uint8_t* atom_mask_u8,
    void* atom_out,
    cudaStream_t stream) noexcept {
  if (p.B_samples == 0u || p.N_atoms == 0u || p.C == 0u) return AFM_PF_OK;
  if (!token_in || !atom_to_token || !atom_out) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t work = static_cast<uint64_t>(p.B_samples) * p.N_atoms * p.C;
  const bool use_vec = ((p.C & 7u) == 0u) && aw_is_16b_aligned(token_in) &&
                       aw_is_16b_aligned(atom_out) && (!skip_in || aw_is_16b_aligned(skip_in));
  if (use_vec) {
    aw_token_to_atom_broadcast_vec_kernel<<<aw_grid_256(work >> 3), 256u, 0, stream>>>(
        static_cast<const bf*>(token_in),
        static_cast<const bf*>(skip_in),
        atom_to_token,
        atom_mask_u8,
        static_cast<bf*>(atom_out),
        p.B_samples, p.L_tokens, p.N_atoms, p.C);
  } else {
    aw_token_to_atom_broadcast_kernel<<<aw_grid_256(work), 256u, 0, stream>>>(
        static_cast<const bf*>(token_in),
        static_cast<const bf*>(skip_in),
        atom_to_token,
        atom_mask_u8,
        static_cast<bf*>(atom_out),
        p.B_samples, p.L_tokens, p.N_atoms, p.C);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// ---------------------------------------------------------------------------
// Wave 11 Glue 1: Strong backend overrides for Track A C-ABI hooks.
// Translates AfmPfAtomTransformerFwdArgs / AfmPfAtomSwaFwdArgs using the
// single-source-of-truth AFMPFV21 slab layout planner (pf_compute_layout).
// Zero heap allocations, zero cudaMalloc, 100% CUDA-Graph capture safe.
// ---------------------------------------------------------------------------

int32_t pf_atom_transformer_fwd_backend(
    const AfmPfAtomTransformerFwdArgs* args, void* stream) noexcept {
#if !(defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) && !defined(__CUDACC__)
  (void)args;
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  if (!args || args->struct_bytes != sizeof(AfmPfAtomTransformerFwdArgs)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!args->a_in || !args->s_cond || !args->slab || !args->a_out ||
      !args->scratch || !args->cublas_ws) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!args->atom_pair_bias_in) return AFM_PF_ERR_INVALID_ARG;
  if (args->cublas_ws_bytes < AFM_PF_CUBLAS_WS_BYTES) return AFM_PF_ERR_OOM;

  const uint64_t f = args->op_flags;
  if ((f & AFM_PF_OP_SINGLE_TRANS_FP32) != 0ULL) {
    // Widening BF16 slab weights cannot recover strict FP32; use ATM2 V2 or cond_trans_f32_fwd!
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if (args->rope_cos != nullptr || args->rope_sin != nullptr) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  if (args->C_atom == 0u || (args->F_atom % args->C_atom) != 0u) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  const uint32_t tf = args->F_atom / args->C_atom;
  if (tf != 2u && tf != 4u) return AFM_PF_ERR_UNSUPPORTED;

  const bool has_kv_adaln =
      (f & (AFM_PF_OP_ATOM_KV_CHAINED | AFM_PF_OP_ATOM_KV_PARALLEL)) != 0ULL;
  const bool has_qk_norm = (f & AFM_PF_OP_DIFF_QK_NORM) != 0ULL;
  const bool is_d36_or_custom = (args->D == 36u || args->C_atom == 144u);
  const uint32_t c_cond = (args->C_cond > 0u) ? args->C_cond : args->C_atom;
  constexpr uint64_t kKeepSlabFlags =
      AFM_PF_OP_SINGLE_Q_BIAS | AFM_PF_OP_SINGLE_GO_BIAS |
      AFM_PF_OP_BOLTZGEN_DOUBLE_GATE | AFM_PF_OP_DIFF_QK_NORM |
      AFM_PF_OP_DIFF_POST_LNORM | AFM_PF_OP_DIFF_SWIGLU_SWAP_AB |
      AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_FAST_FP8_F16;

  AfmPfConfig cfg{};
  cfg.struct_bytes = sizeof(AfmPfConfig);
  cfg.arch_id = args->arch_id;
  cfg.model_kind = AFM_PF_MODEL_DIFFUSION;
  cfg.num_blocks = args->num_blocks;
  cfg.L = 1u;  // Slab offsets are independent of L; supports N_atoms > AFM_PF_MAX_L.
  cfg.B_samples = args->B;
  cfg.C_s = args->C_atom;
  cfg.H_s = args->H;
  cfg.D_s = args->D;
  cfg.trans_factor = tf;
  cfg.op_flags = (f & kKeepSlabFlags) | AFM_PF_OP_SINGLE_APB |
                 AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS |
                 AFM_PF_OP_SINGLE_PER_BLOCK_BIAS | AFM_PF_OP_TRANS_SWIGLU;
  if (c_cond != args->C_atom) afm_pf_set_c_s_cond(&cfg, c_cond);
  cfg.ln_eps_f32 = args->eps_a;
  cfg.norm_pair = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, 0u, 0u, args->eps_a};
  cfg.norm_single = AfmPfNormDesc{AFM_PF_NORM_LN, 0u, 0u, 1u, args->eps_a};
  cfg.norm_msa = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, 0u, 0u, args->eps_a};

  PfBlockLayout blk{};
  AfmPfSizes sz{};
  const int32_t lrc = (has_kv_adaln || is_d36_or_custom)
                          ? pf_compute_atom_layout(cfg, has_kv_adaln, false, false, &blk, &sz)
                          : pf_compute_layout(cfg, &blk, &sz);
  if (lrc != AFM_PF_OK) return lrc;
  if (args->slab_bytes < sz.slab_bytes) return AFM_PF_ERR_OOM;

  const bool is_double_gate = (f & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL;
  const uint32_t kv_mode =
      (f & AFM_PF_OP_ATOM_KV_CHAINED)
          ? ATOM_KV_CHAINED
          : ((f & AFM_PF_OP_ATOM_KV_PARALLEL) ? ATOM_KV_PARALLEL : ATOM_KV_NONE);
  PfAtomTransformerParams p{};
  p.B_samples = args->B;
  p.N_atoms = args->N_atoms;
  p.W = args->W;
  p.n_blocks = args->num_blocks;
  p.C_atom = args->C_atom;
  p.H_a = args->H;
  p.D_a = args->D;
  p.H_ffn = args->F_atom;
  p.C_s_cond = c_cond;
  p.C_atompair = args->C_atompair;
  p.kv_mode = kv_mode;
  // pack_trans already swaps w_a/w_b when DIFF_SWIGLU_SWAP_AB is set on standard SwiGLU,
  // and packs [w_u; w_g; w_v] on BOLTZGEN_DOUBLE_GATE.
  p.ffn_mode = is_double_gate ? ATOM_FFN_DOUBLE_GATE : ATOM_FFN_SWIGLU;
  p.norm_z_kind = args->norm_kind;
  p.norm_z_scale = 1u;
  p.norm_z_offset = 0u;
  p.clamp_k_window = args->clamp_k_window;
  p.has_gate = 1u;
  p.has_post_ln = ((f & AFM_PF_OP_DIFF_POST_LNORM) != 0ULL) ? 1u : 0u;
  p.s_cond_broadcast_b = args->cond_broadcast_b;
  p.share_4win = args->share_4win;
  p.use_e4m3_qkvg = ((f & AFM_PF_OP_COMP_HBM_STORAGE) != 0ULL) ? 1u : 0u;
  if (p.use_e4m3_qkvg && args->D > 32u && args->D < 48u) return AFM_PF_ERR_UNSUPPORTED;
  p.eps_a = args->eps_a;
  p.eps_s = args->eps_s;
  p.eps_post = (std::isfinite(args->eps_post) && args->eps_post > 0.0f)
                   ? args->eps_post
                   : args->eps_a;
  p.eps_z = args->eps_a;
  p.eps_qk = args->eps_a;
  p.scale_override = args->scale_override;
  p.mask_bias = (args->mask_bias != 0.0f) ? args->mask_bias : -1e9f;
  p.has_qk_norm = has_qk_norm ? 1u : 0u;
  p.bias_block_stride = afm_pf_atom_get_bias_shared(args) ? 0ULL : UINT64_MAX;
  p.mask_batch_stride =
      afm_pf_atom_get_mask_batch(args) ? static_cast<uint64_t>(args->N_atoms) : 0ULL;
  p.zero_invalid_queries = afm_pf_atom_get_zero_invalid_q(args);

  const uint64_t need_scratch = pf_atom_transformer_scratch_bytes(p, true);
  if (args->scratch_bytes < need_scratch) return AFM_PF_ERR_OOM;

  PfAtomTransformerBlockWeights blocks[AFM_PF_MAX_BLOCKS]{};
  const auto* slab_u8 = static_cast<const uint8_t*>(args->slab);
  const PfSingleApbOffsets& bo = blk.single_apb;
  const PfTransOffsets& sto = blk.single_trans;
  for (uint32_t i = 0u; i < args->num_blocks; ++i) {
    const uint8_t* bp =
        slab_u8 + blk.data_offset + static_cast<uint64_t>(i) * blk.block_stride_bytes;
    PfAtomTransformerBlockWeights& b = blocks[i];
    b.attn_a_ln_s = nullptr;
    b.attn_s_ln_s = pf_off_ptr<float>(bp, bo.adaln_s_ln_s);
    b.attn_g_w = pf_off_ptr(bp, bo.adaln_g_w);
    b.attn_g_b = pf_off_ptr<float>(bp, bo.adaln_g_b);
    b.attn_b_w = pf_off_ptr(bp, bo.adaln_b_w);
    if (bo.has_kv_adaln) {
      b.attn_kv_s_ln_s = pf_off_ptr<float>(bp, bo.kv_adaln_s_ln_s);
      b.attn_kv_g_w = pf_off_ptr(bp, bo.kv_adaln_g_w);
      b.attn_kv_g_b = pf_off_ptr<float>(bp, bo.kv_adaln_g_b);
      b.attn_kv_b_w = pf_off_ptr(bp, bo.kv_adaln_b_w);
    }
    if (bo.has_qk_norm) {
      b.q_norm_s = pf_off_ptr<float>(bp, bo.q_norm_s);
      b.q_norm_b = pf_off_ptr<float>(bp, bo.q_norm_b);
      b.k_norm_s = pf_off_ptr<float>(bp, bo.k_norm_s);
      b.k_norm_b = pf_off_ptr<float>(bp, bo.k_norm_b);
    }
    b.w_qkvg = pf_off_ptr(bp, bo.w_qkvg);
    b.q_b = bo.has_q_bias ? pf_off_ptr<float>(bp, bo.q_b) : nullptr;
    b.g_b = bo.has_go_bias ? pf_off_ptr<float>(bp, bo.g_b) : nullptr;
    b.o_w = pf_off_ptr(bp, bo.o_w);
    b.o_b = bo.has_go_bias ? pf_off_ptr<float>(bp, bo.o_b) : nullptr;
    b.attn_og_w = pf_off_ptr(bp, bo.og_w);
    b.attn_og_b = pf_off_ptr<float>(bp, bo.og_b);
    b.ffn_s_ln_s = pf_off_ptr<float>(bp, sto.adaln_s_ln_s);
    b.ffn_g_w = pf_off_ptr(bp, sto.adaln_g_w);
    b.ffn_g_b = pf_off_ptr<float>(bp, sto.adaln_g_b);
    b.ffn_b_w = pf_off_ptr(bp, sto.adaln_b_w);
    b.ffn_w_ugv = pf_off_ptr(bp, sto.w_ab);
    b.ffn_w_out = pf_off_ptr(bp, sto.w_out);
    b.ffn_og_w = pf_off_ptr(bp, sto.og_w);
    b.ffn_og_b = pf_off_ptr<float>(bp, sto.og_b);
    b.post_ln_s = sto.has_post_ln ? pf_off_ptr<float>(bp, sto.post_ln_s) : nullptr;
    b.post_ln_b = sto.has_post_ln ? pf_off_ptr<float>(bp, sto.post_ln_b) : nullptr;
  }
  p.blocks = blocks;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return AFM_PF_ERR_CUDA;
  return pf_atom_window_transformer_fwd_launch(
      p, args->a_in, args->s_cond, nullptr, args->atom_pair_bias_in,
      args->q_window_start, args->k_window_start, args->atom_mask_u8,
      args->a_out, nullptr,
      args->scratch, args->scratch_bytes, args->cublas_ws, args->cublas_ws_bytes,
      dev, static_cast<cudaStream_t>(stream));
#endif
}

int32_t pf_atom_swa_transformer_fwd_backend(
    const AfmPfAtomSwaFwdArgs* args, void* stream) noexcept {
#if !(defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) && !defined(__CUDACC__)
  (void)args;
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  if (!args || args->struct_bytes != sizeof(AfmPfAtomSwaFwdArgs)) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!args->a_in || !args->c_cond_or_mod || !args->slab || !args->a_out ||
      !args->scratch || !args->cublas_ws) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (args->cublas_ws_bytes < AFM_PF_CUBLAS_WS_BYTES) return AFM_PF_ERR_OOM;
  if ((args->rope_cos == nullptr) != (args->rope_sin == nullptr)) return AFM_PF_ERR_INVALID_ARG;
  if (args->C_atom == 0u || (args->F_atom % args->C_atom) != 0u) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  const uint32_t tf = args->F_atom / args->C_atom;
  if (tf != 2u && tf != 4u) return AFM_PF_ERR_UNSUPPORTED;

  const uint8_t rope_dtype = afm_pf_swa_get_rope_dtype(args);
  const uint8_t rope_layout = afm_pf_swa_get_rope_layout(args);
  const uint8_t rope_bcast = afm_pf_swa_get_rope_broadcast_b(args);
  const uint8_t has_gate = afm_pf_swa_get_has_gate(args);
  const uint8_t mod_silu = afm_pf_swa_get_mod_silu(args);
  const uint8_t qk_norm = afm_pf_swa_get_qk_norm(args);
  const uint8_t mask_batch = afm_pf_swa_get_mask_batch(args);
  const uint8_t zero_invalid_q = afm_pf_swa_get_zero_invalid_q(args);
  const uint8_t zero_invalid_attn_only = afm_pf_swa_get_zero_invalid_attn_only(args);
  if (zero_invalid_q && zero_invalid_attn_only) return AFM_PF_ERR_INVALID_ARG;
  if (rope_dtype > AFM_PF_ROPE_DTYPE_BF16 || rope_layout > AFM_PF_ROPE_LAYOUT_INTERLEAVED) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  // W12 P0.1 FIX: Match exact packed slab layout!
  // Compact SWA slabs (bridge-stripped when AFM_PF_OP_ATOM_SWA_ROPE is set) omit AdaLN/QK
  // (363,008 B stride for C=128,F=256); non-compact AFMPFV21 slabs retain SINGLE_ADALN,
  // DIFF_QK_NORM, and BOLTZGEN_DOUBLE_GATE (561,664 B stride for C=128,F=256).
  const bool compact_swa = (args->op_flags & AFM_PF_OP_ATOM_SWA_ROPE) != 0ULL;
  const uint64_t layout_flags =
      compact_swa
          ? 0ULL
          : (args->op_flags & (AFM_PF_OP_SINGLE_ADALN |
                               AFM_PF_OP_DIFF_QK_NORM |
                               AFM_PF_OP_BOLTZGEN_DOUBLE_GATE));
  constexpr uint64_t kKeepSwaSlabFlags =
      AFM_PF_OP_SINGLE_Q_BIAS | AFM_PF_OP_SINGLE_GO_BIAS |
      AFM_PF_OP_DIFF_SWIGLU_SWAP_AB | AFM_PF_OP_FAST_MXFP8 |
      AFM_PF_OP_FAST_FP8_F16;
  const uint32_t c_cond = (args->C_cond > 0u) ? args->C_cond : args->C_atom;
  const bool raw_mod = (args->mod_is_precomputed == 0u);

  AfmPfConfig cfg{};
  cfg.struct_bytes = sizeof(AfmPfConfig);
  cfg.arch_id = args->arch_id;
  cfg.model_kind = AFM_PF_MODEL_DIFFUSION;
  cfg.num_blocks = args->num_blocks;
  cfg.L = 1u;  // Slab offsets are independent of L; supports N_atoms > AFM_PF_MAX_L.
  cfg.B_samples = args->B;
  cfg.C_s = args->C_atom;
  cfg.H_s = args->H;
  cfg.D_s = args->D;
  cfg.trans_factor = tf;
  cfg.op_flags = (args->op_flags & kKeepSwaSlabFlags) | layout_flags |
                 AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS |
                 AFM_PF_OP_SINGLE_PER_BLOCK_BIAS | AFM_PF_OP_TRANS_SWIGLU;
  if (raw_mod && c_cond != args->C_atom) afm_pf_set_c_s_cond(&cfg, c_cond);
  cfg.ln_eps_f32 = args->eps_a;
  cfg.norm_pair = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, 0u, 0u, args->eps_a};
  const uint8_t is_ada = ((layout_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL) ? 1u : 0u;
  cfg.norm_single = AfmPfNormDesc{AFM_PF_NORM_LN, 0u, 0u, is_ada, args->eps_a};
  cfg.norm_msa = AfmPfNormDesc{AFM_PF_NORM_LN, 1u, 0u, 0u, args->eps_a};

  PfBlockLayout blk{};
  AfmPfSizes sz{};
  const int32_t lrc = raw_mod
                          ? pf_compute_atom_layout(cfg, false, true, true, &blk, &sz)
                          : pf_compute_layout(cfg, &blk, &sz);
  if (lrc != AFM_PF_OK) return lrc;
  if (args->slab_bytes < sz.slab_bytes) return AFM_PF_ERR_OOM;
  if ((layout_flags & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL) {
    return AFM_PF_ERR_UNSUPPORTED;
  }

  PfAtomSwaParams p{};
  p.B_samples = args->B;
  p.N_atoms = args->N_atoms;
  p.n_blocks = args->num_blocks;
  p.C_atom = args->C_atom;
  p.C_cond = c_cond;
  p.H_a = args->H;
  p.D_a = args->D;
  p.H_ffn = args->F_atom;
  p.half_window = (args->half_window > 0u) ? args->half_window : kAtomSwaHalfWindow;
  p.ffn_mode = ATOM_FFN_SWIGLU;  // pack_trans already handles DIFF_SWIGLU_SWAP_AB.
  p.mod_broadcast_b = args->cond_broadcast_b;
  p.rope_broadcast_b = rope_bcast;
  p.rope_is_bf16 = rope_dtype;
  p.rope_interleaved = (rope_layout == AFM_PF_ROPE_LAYOUT_INTERLEAVED) ? 1u : 0u;
  p.rope_layout = rope_layout;
  p.rope_width = (rope_layout == AFM_PF_ROPE_LAYOUT_FULL_ROT_HALF) ? args->D : (args->D >> 1);
  p.has_gate = has_gate;
  p.mod_is_precomputed = args->mod_is_precomputed;
  p.mod_silu = mod_silu;
  p.qk_norm = qk_norm;
  p.mask_batch_stride = mask_batch ? static_cast<uint64_t>(args->N_atoms) : 0ULL;
  p.zero_invalid_queries = zero_invalid_q;
  p.zero_invalid_attn_only = zero_invalid_attn_only;
  p.eps = args->eps_a;
  p.eps_qk = args->eps_qk;
  p.scale_override = args->scale_override;

  const uint64_t need_scratch = pf_atom_swa_scratch_bytes(p);
  if (args->scratch_bytes < need_scratch) return AFM_PF_ERR_OOM;

  PfAtomSwaBlockWeights blocks[AFM_PF_MAX_BLOCKS]{};
  const auto* slab_u8 = static_cast<const uint8_t*>(args->slab);
  const auto* mod_u8 = static_cast<const uint8_t*>(args->c_cond_or_mod);
  const uint64_t mod_b = args->cond_broadcast_b ? 1ULL : static_cast<uint64_t>(args->B);
  const uint64_t mod_blk_bytes = mod_b * args->N_atoms * 6ULL * args->C_atom * 2ULL;
  const PfSingleApbOffsets& bo = blk.single_apb;
  const PfTransOffsets& sto = blk.single_trans;
  for (uint32_t i = 0u; i < args->num_blocks; ++i) {
    const uint8_t* bp =
        slab_u8 + blk.data_offset + static_cast<uint64_t>(i) * blk.block_stride_bytes;
    PfAtomSwaBlockWeights& b = blocks[i];
    b.w_qkv = pf_off_ptr(bp, bo.w_qkvg);  // [Q; K; V] or [Q; K; V; G] when has_gate==1.
    b.q_b = bo.has_q_bias ? pf_off_ptr<float>(bp, bo.q_b) : nullptr;
    b.k_b = nullptr;
    b.v_b = nullptr;
    b.g_b = (has_gate && bo.has_go_bias) ? pf_off_ptr<float>(bp, bo.g_b) : nullptr;
    b.o_w = pf_off_ptr(bp, bo.o_w);
    b.o_b = bo.has_go_bias ? pf_off_ptr<float>(bp, bo.o_b) : nullptr;
    b.ffn_w_gate_up = pf_off_ptr(bp, sto.w_ab);
    b.ffn_w_down = pf_off_ptr(bp, sto.w_out);
    b.ffn_down_b = nullptr;
    b.q_norm_s = bo.has_qk_norm ? pf_off_ptr<float>(bp, bo.q_norm_s) : nullptr;
    b.k_norm_s = bo.has_qk_norm ? pf_off_ptr<float>(bp, bo.k_norm_s) : nullptr;
    if (raw_mod) {
      b.mod_6way = nullptr;
      b.mod_w = pf_off_ptr(bp, bo.swa_mod_w);
      b.mod_b = pf_off_ptr<float>(bp, bo.swa_mod_b);
    } else {
      b.mod_6way = mod_u8 + static_cast<uint64_t>(i) * mod_blk_bytes;
    }
  }
  p.blocks = blocks;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return AFM_PF_ERR_CUDA;
  return pf_atom_swa_transformer_fwd_launch(
      p, args->a_in, args->rope_cos, args->rope_sin, args->atom_mask_u8,
      args->a_out, args->scratch, args->scratch_bytes, args->cublas_ws, args->cublas_ws_bytes,
      dev, static_cast<cudaStream_t>(stream), raw_mod ? args->c_cond_or_mod : nullptr);
#endif
}

int32_t pf_atom_fwd_v2_backend(
    const AfmPfAtomCallV2* call, void* stream) noexcept {
#if !(defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) && !defined(__CUDACC__)
  (void)call;
  (void)stream;
  return AFM_PF_ERR_UNSUPPORTED_ARCH;
#else
  if (!call || call->struct_bytes != sizeof(AfmPfAtomCallV2) || call->version != AFM_PF_EXT_V2) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  AfmPfAtomLayoutV2 lay{};
  const int32_t qrc = pf_atom_query_v2(&call->spec, &lay);
  if (qrc != AFM_PF_OK) return qrc;
  const auto& sp = call->spec;
  const uint64_t f = sp.op_flags;
  const uint32_t io = sp.io_flags;
  if (!call->x || !call->cond || !call->slab || !call->out || !call->scratch || !call->cublas_ws) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (call->nbytes[5] < lay.slab_bytes || call->nbytes[10] < lay.scratch_bytes ||
      call->nbytes[11] < AFM_PF_CUBLAS_WS_BYTES) {
    return AFM_PF_ERR_OOM;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return AFM_PF_ERR_CUDA;
  const auto* slab_u8 = static_cast<const uint8_t*>(call->slab);
  auto slot = [&](const uint8_t* bp, uint32_t s) -> const void* {
    return (lay.off[s] != UINT64_MAX) ? (bp + lay.off[s]) : nullptr;
  };
  auto slot_f32 = [&](const uint8_t* bp, uint32_t s) -> const float* {
    return static_cast<const float*>(slot(bp, s));
  };

  if (sp.kind == AFM_PF_ATOM_SWA) {
    const bool raw_mod = (io & AFM_ATOM_IO_MOD_PRECOMP) == 0u;
    const bool has_gate = (io & AFM_ATOM_IO_HAS_GATE) != 0u;
    PfAtomSwaParams p{};
    p.B_samples = sp.B;
    p.N_atoms = sp.N;
    p.n_blocks = sp.T;
    p.C_atom = sp.C;
    p.C_cond = sp.S;
    p.H_a = sp.H;
    p.D_a = sp.D;
    p.H_ffn = sp.F;
    p.half_window = kAtomSwaHalfWindow;
    p.ffn_mode = ((f & AFM_PF_OP_DIFF_SWIGLU_SWAP_AB) != 0ULL) ? ATOM_FFN_SWIGLU_UG : ATOM_FFN_SWIGLU;
    p.mod_broadcast_b = (io & AFM_ATOM_IO_COND_BCAST) ? 1u : 0u;
    p.rope_broadcast_b = (io & AFM_ATOM_IO_ROPE_BCAST) ? 1u : 0u;
    p.rope_is_bf16 = (io & AFM_ATOM_IO_ROPE_BF16) ? 1u : 0u;
    p.rope_interleaved = (io & AFM_ATOM_IO_ROPE_INTERLEAVED) ? 1u : 0u;
    p.rope_layout = p.rope_interleaved ? 2u : ((sp.rope_width == sp.D) ? 1u : 0u);
    p.rope_width = sp.rope_width;
    p.has_gate = has_gate ? 1u : 0u;
    p.mod_is_precomputed = raw_mod ? 0u : 1u;
    p.mod_silu = (io & AFM_ATOM_IO_MOD_SILU) ? 1u : 0u;
    p.qk_norm = ((f & AFM_PF_OP_DIFF_QK_NORM) != 0ULL) ? 1u : 0u;
    p.mask_batch_stride = (io & AFM_ATOM_IO_MASK_BATCH) ? static_cast<uint64_t>(sp.N) : 0ULL;
    p.zero_invalid_queries = (io & AFM_ATOM_IO_ZERO_QUERY) ? 1u : 0u;
    p.zero_invalid_attn_only = (io & AFM_ATOM_IO_ZERO_ATTN_ONLY) ? 1u : 0u;
    if (p.zero_invalid_queries && p.zero_invalid_attn_only) return AFM_PF_ERR_INVALID_ARG;
    p.eps = call->eps_a;
    p.eps_qk = call->eps_qk;
    p.scale_override = call->scale;
    PfAtomSwaBlockWeights blocks[AFM_PF_MAX_BLOCKS]{};
    const uint64_t mod_b = p.mod_broadcast_b ? 1ULL : static_cast<uint64_t>(sp.B);
    const uint64_t mod_blk_bytes = mod_b * sp.N * 6ULL * sp.C * 2ULL;
    for (uint32_t i = 0u; i < sp.T; ++i) {
      const uint8_t* bp = slab_u8 + AFM_PF_ALIGN + static_cast<uint64_t>(i) * lay.block_stride;
      auto& b = blocks[i];
      b.w_qkv = slot(bp, 0u);
      b.q_b = slot_f32(bp, 1u);
      b.k_b = slot_f32(bp, 2u);
      b.v_b = slot_f32(bp, 3u);
      b.g_b = slot_f32(bp, 4u);
      b.o_w = slot(bp, 5u);
      b.o_b = slot_f32(bp, 6u);
      b.q_norm_s = slot_f32(bp, 7u);
      b.k_norm_s = slot_f32(bp, 9u);
      b.ffn_w_gate_up = slot(bp, 27u);
      b.ffn_w_down = slot(bp, 28u);
      b.ffn_down_b = slot_f32(bp, 33u);
      b.mod_w = slot(bp, 31u);
      b.mod_b = slot_f32(bp, 32u);
      b.mod_6way = raw_mod ? nullptr : (static_cast<const uint8_t*>(call->cond) + static_cast<uint64_t>(i) * mod_blk_bytes);
    }
    p.blocks = blocks;
    return pf_atom_swa_transformer_fwd_launch(
        p, call->x, call->rope_cos, call->rope_sin, call->mask, call->out,
        call->scratch, call->nbytes[10], call->cublas_ws, call->nbytes[11],
        dev, static_cast<cudaStream_t>(stream), raw_mod ? call->cond : nullptr);
  }

  // AFM_PF_ATOM_WINDOW
  if ((f & AFM_PF_OP_SINGLE_TRANS_FP32) != 0ULL) return AFM_PF_ERR_UNSUPPORTED;
  if (!call->bias) return AFM_PF_ERR_INVALID_ARG;
  PfAtomTransformerParams p{};
  p.B_samples = sp.B;
  p.N_atoms = sp.N;
  p.n_blocks = sp.T;
  p.C_atom = sp.C;
  p.C_s_cond = sp.S;
  p.H_a = sp.H;
  p.D_a = sp.D;
  p.H_ffn = sp.F;
  p.kv_mode = (f & AFM_PF_OP_ATOM_KV_CHAINED)
                  ? ATOM_KV_CHAINED
                  : ((f & AFM_PF_OP_ATOM_KV_PARALLEL) ? ATOM_KV_PARALLEL : ATOM_KV_NONE);
  p.ffn_mode = ((f & AFM_PF_OP_BOLTZGEN_DOUBLE_GATE) != 0ULL)
                   ? ATOM_FFN_DOUBLE_GATE
                   : (((f & AFM_PF_OP_DIFF_SWIGLU_SWAP_AB) != 0ULL) ? ATOM_FFN_SWIGLU_UG : ATOM_FFN_SWIGLU);
  p.clamp_k_window = (io & AFM_ATOM_IO_CLAMP_K) ? 1u : 0u;
  p.has_gate = 1u;
  p.has_post_ln = ((f & AFM_PF_OP_DIFF_POST_LNORM) != 0ULL) ? 1u : 0u;
  p.has_qk_norm = ((f & AFM_PF_OP_DIFF_QK_NORM) != 0ULL) ? 1u : 0u;
  p.s_cond_broadcast_b = (io & AFM_ATOM_IO_COND_BCAST) ? 1u : 0u;
  p.bias_block_stride = (io & AFM_ATOM_IO_BIAS_SHARED) ? 0ULL : UINT64_MAX;
  p.mask_batch_stride = (io & AFM_ATOM_IO_MASK_BATCH) ? static_cast<uint64_t>(sp.N) : 0ULL;
  p.zero_invalid_queries = (io & AFM_ATOM_IO_ZERO_QUERY) ? 1u : 0u;
  p.eps_a = call->eps_a;
  p.eps_s = call->eps_s;
  p.eps_qk = call->eps_qk;
  p.eps_post = call->eps_post;
  p.scale_override = call->scale;
  p.mask_bias = (call->mask_bias != 0.0f) ? call->mask_bias : -1e9f;
  PfAtomTransformerBlockWeights blocks[AFM_PF_MAX_BLOCKS]{};
  for (uint32_t i = 0u; i < sp.T; ++i) {
    const uint8_t* bp = slab_u8 + AFM_PF_ALIGN + static_cast<uint64_t>(i) * lay.block_stride;
    auto& b = blocks[i];
    b.w_qkvg = slot(bp, 0u);
    b.q_b = slot_f32(bp, 1u);
    b.g_b = slot_f32(bp, 4u);
    b.o_w = slot(bp, 5u);
    b.o_b = slot_f32(bp, 6u);
    b.q_norm_s = slot_f32(bp, 7u);
    b.q_norm_b = slot_f32(bp, 8u);
    b.k_norm_s = slot_f32(bp, 9u);
    b.k_norm_b = slot_f32(bp, 10u);
    b.attn_s_ln_s = slot_f32(bp, 11u);
    b.attn_g_w = slot(bp, 12u);
    b.attn_g_b = slot_f32(bp, 13u);
    b.attn_b_w = slot(bp, 14u);
    b.attn_og_w = slot(bp, 15u);
    b.attn_og_b = slot_f32(bp, 16u);
    b.attn_kv_s_ln_s = slot_f32(bp, 17u);
    b.attn_kv_g_w = slot(bp, 18u);
    b.attn_kv_g_b = slot_f32(bp, 19u);
    b.attn_kv_b_w = slot(bp, 20u);
    b.ffn_s_ln_s = slot_f32(bp, 21u);
    b.ffn_g_w = slot(bp, 22u);
    b.ffn_g_b = slot_f32(bp, 23u);
    b.ffn_b_w = slot(bp, 24u);
    b.ffn_og_w = slot(bp, 25u);
    b.ffn_og_b = slot_f32(bp, 26u);
    b.ffn_w_ugv = slot(bp, 27u);
    b.ffn_w_out = slot(bp, 28u);
    b.post_ln_s = slot_f32(bp, 29u);
    b.post_ln_b = slot_f32(bp, 30u);
  }
  p.blocks = blocks;
  return pf_atom_window_transformer_fwd_launch(
      p, call->x, call->cond, nullptr, call->bias, call->q_start, call->k_start, call->mask,
      call->out, nullptr, call->scratch, call->nbytes[10], call->cublas_ws, call->nbytes[11],
      dev, static_cast<cudaStream_t>(stream));
#endif
}

}  // namespace ariax_formers::pf
