// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
//
// Standalone CUDA kernels for Whole-Denoiser 200-Step Persistent Multi-Sample Diffusion:
//   1. diff_precompute_block_bias_kernel: fused LN/RMSNorm/Identity(z) @ W_z^T -> [H_s, L, L]
//   2. diff_multisample_apb_attn_kernel<D_PAD, B_SUB>: Tensor-Core mma.sync.m16n8k16
//      multi-sample attention (B=1..64, exact 1/sqrt(D_s) scaling for D_s=24/32/48/64,
//      48->64 SMEM padding, double-buffered cp.async K/V & pair_bias[BQ=32, BK=32],
//      ex2.approx.ftz.f32 online softmax, fused sigmoid(G), static SMEM == 44 KiB <= 48 KiB)
//   3. diff_multisample_apb_attn_scalar_kernel: portable fallback for non-aligned / odd D
//   4. diff_edm_step_update_kernel + diff_step_idx_advance_kernel:
//      deterministic Threefry-2x32 Box-Muller Gaussian noise + exact AF3/Boltz-2 EDM
//      stochastic noise & Euler step update in FP32 with ZERO host syncs.
//
// Invariants:
//   - Multi-arch clean (sm_80/86/89/90a/120a) with __CUDA_ARCH__ >= 800 PTX guards
//   - Static SMEM <= 44 KiB (<= 48 KiB), zero spills
//   - 100% capture-safe (CMDBUF=1): zero alloc/free/sync/getenv

#include "diffusion_200step.cuh"
#include "../../engine/pairformer_engine.hpp"
#if __has_include("core/afm_env.hpp")
#include "core/afm_env.hpp"
#define AFM_DIFF_HAS_ENV_HELPER 1
#elif __has_include("afm_env.hpp")
#include "afm_env.hpp"
#define AFM_DIFF_HAS_ENV_HELPER 1
#else
#define AFM_DIFF_HAS_ENV_HELPER 0
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#if defined(__linux__) && defined(__CUDACC__)
#include <cublas_v2.h>
#include <cublasLt.h>
#include <dlfcn.h>
#endif

namespace ariax_formers::pf {
namespace {

using bf = __nv_bfloat16;

inline constexpr float kDfLog2e = 1.4426950408889634074f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
inline constexpr float kDfLn2 = 0.6931471805599453094f;
#endif
inline constexpr float kDfTwoPi = 6.2831853071795864769f;
inline constexpr float kDfMinU = 5.960464477539063e-8f;  // 2^-24 exact IEEE FP32.
inline constexpr uint32_t kDfInitNoiseTag = 0xFFFFFFFFu;

__device__ __forceinline__ float df_bf16_to_f32(bf v) {
#if defined(__CUDA_ARCH__)
  return __bfloat162float(v);
#else
  uint32_t bits = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&v)) << 16;
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

__device__ __forceinline__ bf df_f32_to_bf16(float v) {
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

__device__ __forceinline__ float df_bf16_lo(uint32_t v) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(v << 16);
#else
  uint32_t bits = v << 16;
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

__device__ __forceinline__ float df_bf16_hi(uint32_t v) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(v & 0xffff0000u);
#else
  uint32_t bits = v & 0xffff0000u;
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

__device__ __forceinline__ float df_exp2_approx(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ float df_sigmoid_f32(float x) {
#if defined(__CUDA_ARCH__)
  return 1.0f / (1.0f + __expf(-x));
#else
  return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ uint32_t df_pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
#else
  bf blo = df_f32_to_bf16(lo);
  bf bhi = df_f32_to_bf16(hi);
  uint16_t ulo = 0, uhi = 0;
  __builtin_memcpy(&ulo, &blo, 2);
  __builtin_memcpy(&uhi, &bhi, 2);
  return static_cast<uint32_t>(ulo) | (static_cast<uint32_t>(uhi) << 16);
#endif
}

__device__ __forceinline__ float df_warp_sum(float v) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
#endif
  return v;
}

__device__ __forceinline__ float df_shfl_max4(float v) {
#if defined(__CUDA_ARCH__)
  const uint32_t m = 0xfu << (threadIdx.x & 28u);
  v = fmaxf(v, __shfl_xor_sync(m, v, 1));
  v = fmaxf(v, __shfl_xor_sync(m, v, 2));
#endif
  return v;
}

__device__ __forceinline__ float df_shfl_sum4(float v) {
#if defined(__CUDA_ARCH__)
  const uint32_t m = 0xfu << (threadIdx.x & 28u);
  v += __shfl_xor_sync(m, v, 1);
  v += __shfl_xor_sync(m, v, 2);
#endif
  return v;
}

// XOR chunk swizzle for ROW_CHUNKS in {4 (D_PAD=32), 8 (D_PAD=64)}.
template <uint32_t ROW_CHUNKS>
__device__ __forceinline__ uint32_t df_swz(uint32_t row, uint32_t c8) {
  constexpr uint32_t kMask = ROW_CHUNKS - 1u;
  return row * ROW_CHUNKS + (c8 ^ (row & kMask));
}

// 32-bank conflict-free XOR swizzle for sBias[32, 32] BF16 stored as [32, 16] uint32_t.
// Each row has 4 uint4 chunks; shift = (row >> 1) & 3 maps groupID 0..7 x tid_in_grp 0..3
// bijectively onto ALL 32 banks!
__device__ __forceinline__ uint32_t df_bias_u4_idx(uint32_t row, uint32_t c_u4) {
  return row * 4u + (c_u4 ^ ((row >> 1) & 3u));
}

__device__ __forceinline__ uint32_t df_bias_u32_idx(uint32_t row, uint32_t c_u32) {
  return row * 16u + (c_u32 ^ (((row >> 1) & 3u) << 2));
}

// Pure-bit OCP FP8 E4M3FN encode/decode (hardware cvt.rn.f16x2.e4m3x2 on sm_89+;
// zero <cuda_fp8.h> / <cuda_fp16.h> dependency).
__device__ __forceinline__ float df_e4m3fn_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  if ((b & 0x7Fu) == 0x7Fu) return 0.0f;  // NaN guard matching E4M3FN spec.
  uint32_t h2 = 0u;
  const uint16_t packed = static_cast<uint16_t>(b);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(packed));
  const uint16_t h0 = static_cast<uint16_t>(h2 & 0xFFFFu);
  float f0 = 0.0f;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f0) : "h"(h0));
  return f0;
#else
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  if (exp == 0u) {
    const float v = static_cast<float>(man) * (1.0f / 512.0f);
    return (sign != 0u) ? -v : v;
  }
  if (exp == 15u && man == 7u) return 0.0f;  // NaN guard.
  const uint32_t bits = sign | ((exp + 120u) << 23) | (man << 20);
#if defined(__CUDA_ARCH__)
  return __uint_as_float(bits);
#else
  float f = 0.0f;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
#endif
#endif
}

__device__ __forceinline__ void df_e4m3x2_to_f32x2(uint16_t packed, float& f0, float& f1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint32_t h2 = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(packed));
  const uint16_t h0 = static_cast<uint16_t>(h2 & 0xFFFFu);
  const uint16_t h1 = static_cast<uint16_t>(h2 >> 16);
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f0) : "h"(h0));
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(f1) : "h"(h1));
  if ((packed & 0x7Fu) == 0x7Fu) f0 = 0.0f;
  if ((packed & 0x7F00u) == 0x7F00u) f1 = 0.0f;
#else
  f0 = df_e4m3fn_to_f32(static_cast<uint8_t>(packed & 0xFFu));
  f1 = df_e4m3fn_to_f32(static_cast<uint8_t>(packed >> 8));
#endif
}

__device__ __forceinline__ uint8_t df_f32_to_e4m3fn(float x) {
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

__device__ __forceinline__ void df_atomic_max_nonneg_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__)
  if (isfinite(val) && val > 0.0f) {
    atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val));
  }
#else
  (void)addr;
  (void)val;
#endif
}

// 32-bank conflict-free involution swizzle for native D=48 / BK=48 tiles
// (6 uint4 = 24 uint32 = 96 B/row): c_u4 ^ ((row >> 2) & 1) maps {0..5} onto {0..5}
// with ZERO padding bytes and 32/32 distinct banks across every 8-row tile!
__device__ __forceinline__ uint32_t df_swz6(uint32_t row, uint32_t c8) {
  return row * 6u + (c8 ^ ((row >> 2) & 1u));
}

__device__ __forceinline__ uint32_t df_bias48_u32_idx(uint32_t row, uint32_t c_u32) {
  return row * 24u + (c_u32 ^ (((row >> 2) & 1u) << 2));
}

__device__ __forceinline__ float df_neg_inf() {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(0xFF800000u);
#else
  return -INFINITY;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ uint32_t df_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void df_cp_async_16b_z(
    uint32_t dst_smem, const void* src_gmem, bool pred) {
  const uint32_t sz = pred ? 16u : 0u;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst_smem), "l"(src_gmem), "r"(sz) : "memory");
}

__device__ __forceinline__ void df_cp_async_8b_z(
    uint32_t dst_smem, const void* src_gmem, bool pred) {
  const uint32_t sz = pred ? 8u : 0u;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               :: "r"(dst_smem), "l"(src_gmem), "r"(sz) : "memory");
}

__device__ __forceinline__ void df_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int WAIT_N>
__device__ __forceinline__ void df_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(WAIT_N) : "memory");
}

__device__ __forceinline__ void df_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void df_ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void df_mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <uint32_t D_PAD>
__device__ __forceinline__ void df_zero_pad_chunks_32(uint4* tile, uint32_t d_chunks, uint32_t lane) {
  constexpr uint32_t kC = D_PAD / 8u;
  if (d_chunks >= kC) return;
  for (uint32_t r = lane; r < 32u; r += 32u) {
    for (uint32_t c = d_chunks; c < kC; ++c) {
      tile[df_swz<kC>(r, c)] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

// Cooperative 16B cp.async load of a [32, D] tile into [32, D_PAD] swizzled SMEM.
// Only chunks c8 < d_chunks are issued (padded chunks [d_chunks..D_PAD/8) are zeroed in prologue).
template <uint32_t D_PAD>
__device__ __forceinline__ void df_cp_async_tile_32(
    uint4* dst_s,
    const bf* g_base,
    uint32_t row_start,
    uint32_t L,
    uint64_t row_stride,
    uint32_t h_off,
    uint32_t d_chunks,
    const uint8_t* seq_mask,
    bool apply_seq_mask,
    uint32_t lane) {
  constexpr uint32_t kC = D_PAD / 8u;
  const uint32_t total = 32u * d_chunks;
  for (uint32_t idx = lane; idx < total; idx += 32u) {
    const uint32_t r = idx / d_chunks;
    const uint32_t c8 = idx - r * d_chunks;
    const uint32_t g_row = row_start + r;
    bool valid = (g_row < L);
    if (valid && apply_seq_mask && seq_mask) valid = (seq_mask[g_row] != 0u);
    const bf* src = valid ? (g_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                          : g_base;
    df_cp_async_16b_z(df_smem_u32(&dst_s[df_swz<kC>(r, c8)]), src, valid);
  }
}

// Load shared [32, 32] pair_bias tile into swizzled sBias using 128 threads.
// Uses 16B cp.async when aligned (L % 8 == 0 && base aligned), else scalar BF16 copy.
__device__ __forceinline__ void df_load_bias_tile_32x32(
    uint32_t* sBias_u32,
    const bf* bias_h,
    uint32_t q0,
    uint32_t k0,
    uint32_t L,
    bool fast_u4,
    uint32_t tid) {
  if (fast_u4) {
    uint4* sBias_u4 = reinterpret_cast<uint4*>(sBias_u32);
    const uint32_t r = tid >> 2;    // 0..31
    const uint32_t c_u4 = tid & 3u; // 0..3 (32 BF16)
    const uint32_t qr = q0 + r;
    const uint32_t kc = k0 + c_u4 * 8u;
    const bool valid = (qr < L) && (kc < L);
    const bf* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
    df_cp_async_16b_z(df_smem_u32(&sBias_u4[df_bias_u4_idx(r, c_u4)]), src, valid);
    df_cp_async_commit();
  } else {
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
      const uint32_t idx = it * 128u + tid;  // 512 uint32 = 32 x 16
      const uint32_t r = idx >> 4;
      const uint32_t c_u32 = idx & 15u;
      const uint32_t qr = q0 + r;
      const uint32_t k_lo = k0 + c_u32 * 2u;
      const uint32_t k_hi = k_lo + 1u;
      float vlo = 0.0f;
      float vhi = 0.0f;
      if (qr < L) {
        const uint64_t ro = static_cast<uint64_t>(qr) * L;
        if (k_lo < L) vlo = df_bf16_to_f32(bias_h[ro + k_lo]);
        if (k_hi < L) vhi = df_bf16_to_f32(bias_h[ro + k_hi]);
      }
      sBias_u32[df_bias_u32_idx(r, c_u32)] = df_pack_bf16x2(vlo, vhi);
    }
  }
}

template <uint32_t D_PAD>
__device__ __forceinline__ void df_warp_qk_16x32(
    float (&s)[4][4],
    const uint4* sQ_b,
    const uint4* sK_b,
    uint32_t q_row0,
    uint32_t lane,
    float scale_log2e) {
  constexpr uint32_t kC = D_PAD / 8u;
  constexpr uint32_t kK16 = D_PAD / 16u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
  const uint32_t bt_n = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t bt_k8 = (lane >> 3) & 1u;

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
  }

#pragma unroll
  for (uint32_t k16 = 0u; k16 < kK16; ++k16) {
    uint32_t af[4];
    df_ldmatrix_x4(af, df_smem_u32(&sQ_b[df_swz<kC>(q_row0 + lm_r, k16 * 2u + lm_c8)]));
    const uint32_t kc8 = k16 * 2u + bt_k8;
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bp[4];
      df_ldmatrix_x4(bp, df_smem_u32(&sK_b[df_swz<kC>(static_cast<uint32_t>(np) * 16u + bt_n, kc8)]));
      df_mma_m16n8k16(s[np * 2 + 0], af, bp[0], bp[1]);
      df_mma_m16n8k16(s[np * 2 + 1], af, bp[2], bp[3]);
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

template <uint32_t D_PAD>
__device__ __forceinline__ void df_warp_softmax_16x32(
    float (&s)[4][4],
    uint32_t (&p_frag)[2][4],
    float (&o)[D_PAD / 8u][4],
    float& m0, float& l0,
    float& m1, float& l1,
    const uint32_t* sBias_u32,
    uint32_t q_row_local0,
    uint32_t q0_global,
    uint32_t k0_global,
    uint32_t L,
    uint32_t k_valid_bits,
    const uint8_t* pair_mask_2d,
    uint32_t lane) {
  constexpr uint32_t kOutTiles = D_PAD / 8u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = q_row_local0 + gid;
  const uint32_t r1 = q_row_local0 + gid + 8u;
  (void)q0_global;
  (void)k0_global;
  (void)L;
  (void)pair_mask_2d;
  // Sequence-key-only contract matching single_apb_tu.cu and Single APB backward.
  const uint32_t vm0 = k_valid_bits;
  const uint32_t vm1 = k_valid_bits;

  float rm0 = -FLT_MAX;
  float rm1 = -FLT_MAX;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t kl = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const uint32_t c_u32 = static_cast<uint32_t>(nt) * 4u + tid4;
    const uint32_t b0_p = sBias_u32[df_bias_u32_idx(r0, c_u32)];
    const uint32_t b1_p = sBias_u32[df_bias_u32_idx(r1, c_u32)];

    const bool v00 = ((vm0 >> (kl + 0u)) & 1u) != 0u;
    const bool v01 = ((vm0 >> (kl + 1u)) & 1u) != 0u;
    const bool v10 = ((vm1 >> (kl + 0u)) & 1u) != 0u;
    const bool v11 = ((vm1 >> (kl + 1u)) & 1u) != 0u;

    s[nt][0] = v00 ? (s[nt][0] + df_bf16_lo(b0_p) * kDfLog2e) : -FLT_MAX;
    s[nt][1] = v01 ? (s[nt][1] + df_bf16_hi(b0_p) * kDfLog2e) : -FLT_MAX;
    s[nt][2] = v10 ? (s[nt][2] + df_bf16_lo(b1_p) * kDfLog2e) : -FLT_MAX;
    s[nt][3] = v11 ? (s[nt][3] + df_bf16_hi(b1_p) * kDfLog2e) : -FLT_MAX;

    rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
    rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
  }
  rm0 = df_shfl_max4(rm0);
  rm1 = df_shfl_max4(rm1);

  const float mn0 = fmaxf(m0, rm0);
  const float mn1 = fmaxf(m1, rm1);
  const bool live0 = (mn0 > -0.5f * FLT_MAX);
  const bool live1 = (mn1 > -0.5f * FLT_MAX);
  const float a0 = (live0 && l0 > 0.0f) ? df_exp2_approx(m0 - mn0) : 0.0f;
  const float a1 = (live1 && l1 > 0.0f) ? df_exp2_approx(m1 - mn1) : 0.0f;
  if (live0) m0 = mn0;
  if (live1) m1 = mn1;

#pragma unroll
  for (uint32_t dt = 0u; dt < kOutTiles; ++dt) {
    o[dt][0] *= a0; o[dt][1] *= a0;
    o[dt][2] *= a1; o[dt][3] *= a1;
  }

  float ls0 = 0.0f;
  float ls1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t kl = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const bool v00 = ((vm0 >> (kl + 0u)) & 1u) != 0u;
    const bool v01 = ((vm0 >> (kl + 1u)) & 1u) != 0u;
    const bool v10 = ((vm1 >> (kl + 0u)) & 1u) != 0u;
    const bool v11 = ((vm1 >> (kl + 1u)) & 1u) != 0u;
    const float p0 = (live0 && v00) ? df_exp2_approx(s[nt][0] - m0) : 0.0f;
    const float p1 = (live0 && v01) ? df_exp2_approx(s[nt][1] - m0) : 0.0f;
    const float p2 = (live1 && v10) ? df_exp2_approx(s[nt][2] - m1) : 0.0f;
    const float p3 = (live1 && v11) ? df_exp2_approx(s[nt][3] - m1) : 0.0f;
    ls0 += p0 + p1;
    ls1 += p2 + p3;
    s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
  }
  l0 = l0 * a0 + df_shfl_sum4(ls0);
  l1 = l1 * a1 + df_shfl_sum4(ls1);

#pragma unroll
  for (int k16 = 0; k16 < 2; ++k16) {
    const int n0 = k16 * 2 + 0;
    const int n1 = k16 * 2 + 1;
    p_frag[k16][0] = df_pack_bf16x2(s[n0][0], s[n0][1]);
    p_frag[k16][1] = df_pack_bf16x2(s[n0][2], s[n0][3]);
    p_frag[k16][2] = df_pack_bf16x2(s[n1][0], s[n1][1]);
    p_frag[k16][3] = df_pack_bf16x2(s[n1][2], s[n1][3]);
  }
}

template <uint32_t D_PAD>
__device__ __forceinline__ void df_warp_pv_16x32(
    float (&o)[D_PAD / 8u][4],
    const uint32_t (&p_frag)[2][4],
    const uint4* sV_b,
    uint32_t lane) {
  constexpr uint32_t kC = D_PAD / 8u;
  constexpr uint32_t kNp = D_PAD / 16u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
#pragma unroll
  for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
#pragma unroll
    for (uint32_t np = 0u; np < kNp; ++np) {
      uint32_t bp[4];
      df_ldmatrix_x4_trans(bp, df_smem_u32(&sV_b[df_swz<kC>(k16 * 16u + lm_r, np * 2u + lm_c8)]));
      df_mma_m16n8k16(o[np * 2 + 0], p_frag[k16], bp[0], bp[1]);
      df_mma_m16n8k16(o[np * 2 + 1], p_frag[k16], bp[2], bp[3]);
    }
  }
}

  // ---------------------------------------------------------------------------
  // 2b. Native D=48 (3x16 MMA, BK=48, ZERO 48->64 padding) Device Helpers
  // ---------------------------------------------------------------------------
template <uint32_t ROWS>
__device__ __forceinline__ void df_cp_async_tile_d48(
    uint4* dst_s,
    const bf* g_base,
    uint32_t row_start,
    uint32_t L,
    uint64_t row_stride,
    uint32_t h_off,
    const uint8_t* seq_mask,
    bool apply_seq_mask,
    uint32_t lane) {
  constexpr uint32_t kTotal = ROWS * 6u;
  for (uint32_t idx = lane; idx < kTotal; idx += 32u) {
    const uint32_t r = idx / 6u;
    const uint32_t c8 = idx - r * 6u;
    const uint32_t g_row = row_start + r;
    bool valid = (g_row < L);
    if (valid && apply_seq_mask && seq_mask) valid = (seq_mask[g_row] != 0u);
    const bf* src = valid ? (g_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                          : g_base;
    df_cp_async_16b_z(df_smem_u32(&dst_s[df_swz6(r, c8)]), src, valid);
  }
}

// Cooperative load of ROWS (32 or 48) rows (K or V) by a 2-warp pair owning one sample slot.
template <uint32_t ROWS>
__device__ __forceinline__ void df_cp_async_tile_d48_2w_rows(
    uint4* dst_s,
    const bf* g_base,
    uint32_t row_start,
    uint32_t L,
    uint64_t row_stride,
    uint32_t h_off,
    const uint8_t* seq_mask,
    bool apply_seq_mask,
    uint32_t tid_in_pair) {
  constexpr uint32_t kTotal = ROWS * 6u;
  for (uint32_t idx = tid_in_pair; idx < kTotal; idx += 64u) {
    const uint32_t r = idx / 6u;
    const uint32_t c8 = idx - r * 6u;
    const uint32_t g_row = row_start + r;
    bool valid = (g_row < L);
    if (valid && apply_seq_mask && seq_mask) valid = (seq_mask[g_row] != 0u);
    const bf* src = valid ? (g_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                          : g_base;
    df_cp_async_16b_z(df_smem_u32(&dst_s[df_swz6(r, c8)]), src, valid);
  }
}

// Cooperative load of ROWS rows (K or V) by a 4-warp group (128 thr) owning one sample slot.
template <uint32_t ROWS>
__device__ __forceinline__ void df_cp_async_tile_d48_4w_rows(
    uint4* dst_s,
    const bf* g_base,
    uint32_t row_start,
    uint32_t L,
    uint64_t row_stride,
    uint32_t h_off,
    const uint8_t* seq_mask,
    bool apply_seq_mask,
    uint32_t tid_in_grp) {
  constexpr uint32_t kTotal = ROWS * 6u;
  for (uint32_t idx = tid_in_grp; idx < kTotal; idx += 128u) {
    const uint32_t r = idx / 6u;
    const uint32_t c8 = idx - r * 6u;
    const uint32_t g_row = row_start + r;
    bool valid = (g_row < L);
    if (valid && apply_seq_mask && seq_mask) valid = (seq_mask[g_row] != 0u);
    const bf* src = valid ? (g_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u)
                          : g_base;
    df_cp_async_16b_z(df_smem_u32(&dst_s[df_swz6(r, c8)]), src, valid);
  }
}

__device__ __forceinline__ void df_cp_async_tile_d48_2w(
    uint4* dst_s,
    const bf* g_base,
    uint32_t row_start,
    uint32_t L,
    uint64_t row_stride,
    uint32_t h_off,
    const uint8_t* seq_mask,
    bool apply_seq_mask,
    uint32_t tid_in_pair) {
  df_cp_async_tile_d48_2w_rows<48u>(
      dst_s, g_base, row_start, L, row_stride, h_off, seq_mask, apply_seq_mask, tid_in_pair);
}

// Load Q[16, 48] into staging SMEM slot with optional fused FP32 q_b addition.
__device__ __forceinline__ void df_load_q_16x48_with_bias(
    uint4* dst_s,
    const bf* q_b_base,
    const float* q_b,
    uint32_t q_row_start,
    uint32_t L,
    uint64_t row_stride,
    uint32_t h_off,
    uint32_t lane) {
  if (!q_b) {
    df_cp_async_tile_d48<16u>(dst_s, q_b_base, q_row_start, L, row_stride, h_off, nullptr, false, lane);
    df_cp_async_commit();
    return;
  }
  constexpr uint32_t kTotal = 16u * 6u;
  for (uint32_t idx = lane; idx < kTotal; idx += 32u) {
    const uint32_t r = idx / 6u;
    const uint32_t c8 = idx - r * 6u;
    const uint32_t g_row = q_row_start + r;
    uint4 out_u = make_uint4(0u, 0u, 0u, 0u);
    if (g_row < L) {
      const bf* src = q_b_base + static_cast<uint64_t>(g_row) * row_stride + h_off + c8 * 8u;
      const uint4 raw = *reinterpret_cast<const uint4*>(src);
      const float* qb = q_b + h_off + c8 * 8u;
      out_u.x = df_pack_bf16x2(df_bf16_lo(raw.x) + qb[0], df_bf16_hi(raw.x) + qb[1]);
      out_u.y = df_pack_bf16x2(df_bf16_lo(raw.y) + qb[2], df_bf16_hi(raw.y) + qb[3]);
      out_u.z = df_pack_bf16x2(df_bf16_lo(raw.z) + qb[4], df_bf16_hi(raw.z) + qb[5]);
      out_u.w = df_pack_bf16x2(df_bf16_lo(raw.w) + qb[6], df_bf16_hi(raw.w) + qb[7]);
    }
    dst_s[df_swz6(r, c8)] = out_u;
  }
}

__device__ __forceinline__ void df_ldmatrix_q_16x48(
    uint32_t (&q_frag)[3][4],
    const uint4* sQ_16x48,
    uint32_t lane) {
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
#pragma unroll
  for (uint32_t k16 = 0u; k16 < 3u; ++k16) {
    df_ldmatrix_x4(q_frag[k16], df_smem_u32(&sQ_16x48[df_swz6(lm_r, k16 * 2u + lm_c8)]));
  }
}

template <uint32_t BQ, uint32_t NTHREADS>
__device__ __forceinline__ void df_load_bias_bf16_bx48(
    uint32_t* sBias_u32,
    const bf* bias_h,
    uint32_t q0,
    uint32_t k0,
    uint32_t L,
    bool fast_u4,
    uint32_t tid) {
  if (fast_u4 && ((k0 & 7u) == 0u)) {
    uint4* sBias_u4 = reinterpret_cast<uint4*>(sBias_u32);
    constexpr uint32_t kTotalU4 = BQ * 6u;
    for (uint32_t idx = tid; idx < kTotalU4; idx += NTHREADS) {
      const uint32_t r = idx / 6u;
      const uint32_t c_u4 = idx - r * 6u;
      const uint32_t qr = q0 + r;
      const uint32_t kc = k0 + c_u4 * 8u;
      const bool valid = (qr < L) && (kc < L);
      const bf* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
      df_cp_async_16b_z(df_smem_u32(&sBias_u4[df_swz6(r, c_u4)]), src, valid);
    }
    df_cp_async_commit();
  } else {
    constexpr uint32_t kTotalU32 = BQ * 24u;
    for (uint32_t idx = tid; idx < kTotalU32; idx += NTHREADS) {
      const uint32_t r = idx / 24u;
      const uint32_t c_u32 = idx - r * 24u;
      const uint32_t qr = q0 + r;
      const uint32_t k_lo = k0 + c_u32 * 2u;
      const uint32_t k_hi = k_lo + 1u;
      float vlo = 0.0f;
      float vhi = 0.0f;
      if (qr < L) {
        const uint64_t ro = static_cast<uint64_t>(qr) * L;
        if (k_lo < L) vlo = df_bf16_to_f32(bias_h[ro + k_lo]);
        if (k_hi < L) vhi = df_bf16_to_f32(bias_h[ro + k_hi]);
      }
      sBias_u32[df_bias48_u32_idx(r, c_u32)] = df_pack_bf16x2(vlo, vhi);
    }
  }
}

template <uint32_t BQ, uint32_t NTHREADS>
__device__ __forceinline__ void df_load_bias_e4m3_bx48(
    uint8_t* sBias_e4,
    const uint8_t* bias_h,
    uint32_t q0,
    uint32_t k0,
    uint32_t L,
    bool fast_u16,
    bool fast_u8,
    uint32_t tid) {
  if (fast_u16 && ((k0 & 15u) == 0u)) {
    uint4* dst_u4 = reinterpret_cast<uint4*>(sBias_e4);
    constexpr uint32_t kTotalU4 = BQ * 3u;
    for (uint32_t idx = tid; idx < kTotalU4; idx += NTHREADS) {
      const uint32_t r = idx / 3u;
      const uint32_t c16 = idx - r * 3u;
      const uint32_t qr = q0 + r;
      const uint32_t kc = k0 + c16 * 16u;
      const bool valid = (qr < L) && (kc < L);
      const uint8_t* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
      df_cp_async_16b_z(df_smem_u32(&dst_u4[idx]), src, valid);
    }
    df_cp_async_commit();
  } else if (fast_u8 && ((k0 & 7u) == 0u)) {
    // 8-byte cp.async.ca load for L % 16 == 8 (covers L=200, 600, 1000, 1400!).
    uint2* dst_u2 = reinterpret_cast<uint2*>(sBias_e4);
    constexpr uint32_t kTotalU2 = BQ * 6u;
    for (uint32_t idx = tid; idx < kTotalU2; idx += NTHREADS) {
      const uint32_t r = idx / 6u;
      const uint32_t c8 = idx - r * 6u;
      const uint32_t qr = q0 + r;
      const uint32_t kc = k0 + c8 * 8u;
      const bool valid = (qr < L) && (kc < L);
      const uint8_t* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
      df_cp_async_8b_z(df_smem_u32(&dst_u2[idx]), src, valid);
    }
    df_cp_async_commit();
  } else {
    constexpr uint32_t kTotalU8 = BQ * 48u;
    for (uint32_t idx = tid; idx < kTotalU8; idx += NTHREADS) {
      const uint32_t r = idx / 48u;
      const uint32_t kc_loc = idx - r * 48u;
      const uint32_t qr = q0 + r;
      const uint32_t kc = k0 + kc_loc;
      sBias_e4[idx] = (qr < L && kc < L) ? bias_h[static_cast<uint64_t>(qr) * L + kc] : 0u;
    }
  }
}

template <uint32_t BQ, uint32_t NTHREADS>
__device__ __forceinline__ void df_load_bias_bf16_bx32(
    uint32_t* sBias_u32,
    const bf* bias_h,
    uint32_t q0,
    uint32_t k0,
    uint32_t L,
    bool fast_u4,
    uint32_t tid) {
  if (fast_u4 && ((k0 & 7u) == 0u)) {
    uint4* sBias_u4 = reinterpret_cast<uint4*>(sBias_u32);
    constexpr uint32_t kTotalU4 = BQ * 4u;
    for (uint32_t idx = tid; idx < kTotalU4; idx += NTHREADS) {
      const uint32_t r = idx >> 2;
      const uint32_t c_u4 = idx & 3u;
      const uint32_t qr = q0 + r;
      const uint32_t kc = k0 + c_u4 * 8u;
      const bool valid = (qr < L) && (kc < L);
      const bf* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
      df_cp_async_16b_z(df_smem_u32(&sBias_u4[df_bias_u4_idx(r, c_u4)]), src, valid);
    }
    df_cp_async_commit();
  } else {
    constexpr uint32_t kTotalU32 = BQ * 16u;
    for (uint32_t idx = tid; idx < kTotalU32; idx += NTHREADS) {
      const uint32_t r = idx >> 4;
      const uint32_t c_u32 = idx & 15u;
      const uint32_t qr = q0 + r;
      const uint32_t k_lo = k0 + c_u32 * 2u;
      const uint32_t k_hi = k_lo + 1u;
      float vlo = 0.0f;
      float vhi = 0.0f;
      if (qr < L) {
        const uint64_t ro = static_cast<uint64_t>(qr) * L;
        if (k_lo < L) vlo = df_bf16_to_f32(bias_h[ro + k_lo]);
        if (k_hi < L) vhi = df_bf16_to_f32(bias_h[ro + k_hi]);
      }
      sBias_u32[df_bias_u32_idx(r, c_u32)] = df_pack_bf16x2(vlo, vhi);
    }
  }
}

template <uint32_t BQ, uint32_t NTHREADS>
__device__ __forceinline__ void df_load_bias_e4m3_bx32(
    uint8_t* sBias_e4,
    const uint8_t* bias_h,
    uint32_t q0,
    uint32_t k0,
    uint32_t L,
    bool fast_u16,
    bool fast_u8,
    uint32_t tid) {
  if (fast_u16 && ((k0 & 15u) == 0u)) {
    uint4* dst_u4 = reinterpret_cast<uint4*>(sBias_e4);
    constexpr uint32_t kTotalU4 = BQ * 2u;
    for (uint32_t idx = tid; idx < kTotalU4; idx += NTHREADS) {
      const uint32_t r = idx >> 1;
      const uint32_t c16 = idx & 1u;
      const uint32_t qr = q0 + r;
      const uint32_t kc = k0 + c16 * 16u;
      const bool valid = (qr < L) && (kc < L);
      const uint8_t* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
      df_cp_async_16b_z(df_smem_u32(&dst_u4[idx]), src, valid);
    }
    df_cp_async_commit();
  } else if (fast_u8 && ((k0 & 7u) == 0u)) {
    // 8-byte cp.async.ca load for L % 16 == 8 (covers L=200, 600, 1000, 1400!).
    uint2* dst_u2 = reinterpret_cast<uint2*>(sBias_e4);
    constexpr uint32_t kTotalU2 = BQ * 4u;
    for (uint32_t idx = tid; idx < kTotalU2; idx += NTHREADS) {
      const uint32_t r = idx >> 2;
      const uint32_t c8 = idx & 3u;
      const uint32_t qr = q0 + r;
      const uint32_t kc = k0 + c8 * 8u;
      const bool valid = (qr < L) && (kc < L);
      const uint8_t* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
      df_cp_async_8b_z(df_smem_u32(&dst_u2[idx]), src, valid);
    }
    df_cp_async_commit();
  } else {
    constexpr uint32_t kTotalU8 = BQ * 32u;
    for (uint32_t idx = tid; idx < kTotalU8; idx += NTHREADS) {
      const uint32_t r = idx >> 5;
      const uint32_t kc_loc = idx & 31u;
      const uint32_t qr = q0 + r;
      const uint32_t kc = k0 + kc_loc;
      sBias_e4[idx] = (qr < L && kc < L) ? bias_h[static_cast<uint64_t>(qr) * L + kc] : 0u;
    }
  }
}

__device__ __forceinline__ void df_warp_qk_16x32_d48(
    float (&s)[4][4],
    const uint32_t (&q_frag)[3][4],
    const uint4* sK_32x48,
    uint32_t lane,
    float scale_log2e) {
  const uint32_t bt_n = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t bt_k8 = (lane >> 3) & 1u;

#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
  }

#pragma unroll
  for (uint32_t k16 = 0u; k16 < 3u; ++k16) {
    const uint32_t kc8 = k16 * 2u + bt_k8;
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      uint32_t bp[4];
      df_ldmatrix_x4(bp, df_smem_u32(&sK_32x48[df_swz6(static_cast<uint32_t>(np) * 16u + bt_n, kc8)]));
      df_mma_m16n8k16(s[np * 2 + 0], q_frag[k16], bp[0], bp[1]);
      df_mma_m16n8k16(s[np * 2 + 1], q_frag[k16], bp[2], bp[3]);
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

template <bool IS_E4M3_BIAS, bool FULL_VALID = false>
__device__ __forceinline__ void df_warp_softmax_16x32_d48(
    float (&s)[4][4],
    uint32_t (&p_frag)[2][4],
    float (&o)[6][4],
    float& m0, float& l0,
    float& m1, float& l1,
    const void* sBias_ptr,
    float bias_scale_log2e,
    uint32_t q_row_local0,
    uint32_t k_valid_bits,
    uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = q_row_local0 + gid;
  const uint32_t r1 = q_row_local0 + gid + 8u;
  if constexpr (FULL_VALID) {
    (void)k_valid_bits;
  }

  float rm0 = -FLT_MAX;
  float rm1 = -FLT_MAX;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    float b00 = 0.0f, b01 = 0.0f, b10 = 0.0f, b11 = 0.0f;
    if constexpr (IS_E4M3_BIAS) {
      // Packed 4-byte SMEM load + hardware cvt.rn.f16x2.e4m3x2 decode (sm_89+).
      const uint32_t* be_u32 = static_cast<const uint32_t*>(sBias_ptr);
      const uint32_t w_off = static_cast<uint32_t>(nt) * 2u + (tid4 >> 1);
      const uint32_t w0 = be_u32[r0 * 8u + w_off];
      const uint32_t w1 = be_u32[r1 * 8u + w_off];
      const uint16_t p0 = static_cast<uint16_t>((tid4 & 1u) ? (w0 >> 16) : (w0 & 0xFFFFu));
      const uint16_t p1 = static_cast<uint16_t>((tid4 & 1u) ? (w1 >> 16) : (w1 & 0xFFFFu));
      df_e4m3x2_to_f32x2(p0, b00, b01);
      df_e4m3x2_to_f32x2(p1, b10, b11);
      b00 *= bias_scale_log2e;
      b01 *= bias_scale_log2e;
      b10 *= bias_scale_log2e;
      b11 *= bias_scale_log2e;
    } else {
      const uint32_t* bb = static_cast<const uint32_t*>(sBias_ptr);
      const uint32_t c_u32 = static_cast<uint32_t>(nt) * 4u + tid4;
      const uint32_t b0_p = bb[df_bias_u32_idx(r0, c_u32)];
      const uint32_t b1_p = bb[df_bias_u32_idx(r1, c_u32)];
      b00 = df_bf16_lo(b0_p) * kDfLog2e;
      b01 = df_bf16_hi(b0_p) * kDfLog2e;
      b10 = df_bf16_lo(b1_p) * kDfLog2e;
      b11 = df_bf16_hi(b1_p) * kDfLog2e;
    }

    if constexpr (FULL_VALID) {
      s[nt][0] += b00;
      s[nt][1] += b01;
      s[nt][2] += b10;
      s[nt][3] += b11;
    } else {
      const uint32_t kl = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
      const bool v0 = ((k_valid_bits >> (kl + 0u)) & 1u) != 0u;
      const bool v1 = ((k_valid_bits >> (kl + 1u)) & 1u) != 0u;
      s[nt][0] = v0 ? (s[nt][0] + b00) : -FLT_MAX;
      s[nt][1] = v1 ? (s[nt][1] + b01) : -FLT_MAX;
      s[nt][2] = v0 ? (s[nt][2] + b10) : -FLT_MAX;
      s[nt][3] = v1 ? (s[nt][3] + b11) : -FLT_MAX;
    }

    rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
    rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
  }
  rm0 = df_shfl_max4(rm0);
  rm1 = df_shfl_max4(rm1);

  const float mn0 = fmaxf(m0, rm0);
  const float mn1 = fmaxf(m1, rm1);
  const bool live0 = FULL_VALID ? true : (mn0 > -0.5f * FLT_MAX);
  const bool live1 = FULL_VALID ? true : (mn1 > -0.5f * FLT_MAX);
  const float a0 = (live0 && l0 > 0.0f) ? df_exp2_approx(m0 - mn0) : 0.0f;
  const float a1 = (live1 && l1 > 0.0f) ? df_exp2_approx(m1 - mn1) : 0.0f;
  if (live0) m0 = mn0;
  if (live1) m1 = mn1;

#pragma unroll
  for (int dt = 0; dt < 6; ++dt) {
    o[dt][0] *= a0; o[dt][1] *= a0;
    o[dt][2] *= a1; o[dt][3] *= a1;
  }

  float ls0 = 0.0f;
  float ls1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    float p0, p1, p2, p3;
    if constexpr (FULL_VALID) {
      p0 = df_exp2_approx(s[nt][0] - m0);
      p1 = df_exp2_approx(s[nt][1] - m0);
      p2 = df_exp2_approx(s[nt][2] - m1);
      p3 = df_exp2_approx(s[nt][3] - m1);
    } else {
      const uint32_t kl = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
      const bool v0 = ((k_valid_bits >> (kl + 0u)) & 1u) != 0u;
      const bool v1 = ((k_valid_bits >> (kl + 1u)) & 1u) != 0u;
      p0 = (live0 && v0) ? df_exp2_approx(s[nt][0] - m0) : 0.0f;
      p1 = (live0 && v1) ? df_exp2_approx(s[nt][1] - m0) : 0.0f;
      p2 = (live1 && v0) ? df_exp2_approx(s[nt][2] - m1) : 0.0f;
      p3 = (live1 && v1) ? df_exp2_approx(s[nt][3] - m1) : 0.0f;
    }
    ls0 += p0 + p1;
    ls1 += p2 + p3;
    s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
  }
  l0 = l0 * a0 + df_shfl_sum4(ls0);
  l1 = l1 * a1 + df_shfl_sum4(ls1);

#pragma unroll
  for (int k16 = 0; k16 < 2; ++k16) {
    const int n0 = k16 * 2 + 0;
    const int n1 = k16 * 2 + 1;
    p_frag[k16][0] = df_pack_bf16x2(s[n0][0], s[n0][1]);
    p_frag[k16][1] = df_pack_bf16x2(s[n0][2], s[n0][3]);
    p_frag[k16][2] = df_pack_bf16x2(s[n1][0], s[n1][1]);
    p_frag[k16][3] = df_pack_bf16x2(s[n1][2], s[n1][3]);
  }
}

__device__ __forceinline__ void df_warp_pv_16x32_d48(
    float (&o)[6][4],
    const uint32_t (&p_frag)[2][4],
    const uint4* sV_32x48,
    uint32_t lane) {
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
#pragma unroll
  for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
#pragma unroll
    for (uint32_t np = 0u; np < 3u; ++np) {
      uint32_t bp[4];
      df_ldmatrix_x4_trans(bp, df_smem_u32(&sV_32x48[df_swz6(k16 * 16u + lm_r, np * 2u + lm_c8)]));
      df_mma_m16n8k16(o[np * 2 + 0], p_frag[k16], bp[0], bp[1]);
      df_mma_m16n8k16(o[np * 2 + 1], p_frag[k16], bp[2], bp[3]);
    }
  }
}

__device__ __forceinline__ void df_warp_qk_16x48(
    float (&s)[6][4],
    const uint32_t (&q_frag)[3][4],
    const uint4* sK_48x48,
    uint32_t lane,
    float scale_log2e) {
  const uint32_t bt_n = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t bt_k8 = (lane >> 3) & 1u;

#pragma unroll
  for (int nt = 0; nt < 6; ++nt) {
    s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
  }

#pragma unroll
  for (uint32_t k16 = 0u; k16 < 3u; ++k16) {
    const uint32_t kc8 = k16 * 2u + bt_k8;
#pragma unroll
    for (int np = 0; np < 3; ++np) {
      uint32_t bp[4];
      df_ldmatrix_x4(bp, df_smem_u32(&sK_48x48[df_swz6(static_cast<uint32_t>(np) * 16u + bt_n, kc8)]));
      df_mma_m16n8k16(s[np * 2 + 0], q_frag[k16], bp[0], bp[1]);
      df_mma_m16n8k16(s[np * 2 + 1], q_frag[k16], bp[2], bp[3]);
    }
  }

#pragma unroll
  for (int nt = 0; nt < 6; ++nt) {
    s[nt][0] *= scale_log2e;
    s[nt][1] *= scale_log2e;
    s[nt][2] *= scale_log2e;
    s[nt][3] *= scale_log2e;
  }
}

template <bool IS_E4M3_BIAS>
__device__ __forceinline__ void df_warp_softmax_16x48(
    float (&s)[6][4],
    uint32_t (&p_frag)[3][4],
    float (&o)[6][4],
    float& m0, float& l0,
    float& m1, float& l1,
    const void* sBias_ptr,
    float bias_scale_log2e,
    uint32_t q_row_local0,
    uint32_t k_valid_lo,
    uint32_t k_valid_hi,
    uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = q_row_local0 + gid;
  const uint32_t r1 = q_row_local0 + gid + 8u;

  float rm0 = -FLT_MAX;
  float rm1 = -FLT_MAX;
#pragma unroll
  for (int nt = 0; nt < 6; ++nt) {
    const uint32_t kl = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const bool v0 = (kl < 32u) ? (((k_valid_lo >> kl) & 1u) != 0u)
                               : (((k_valid_hi >> (kl - 32u)) & 1u) != 0u);
    const bool v1 = ((kl + 1u) < 32u) ? (((k_valid_lo >> (kl + 1u)) & 1u) != 0u)
                                      : (((k_valid_hi >> (kl + 1u - 32u)) & 1u) != 0u);
    float b00 = 0.0f, b01 = 0.0f, b10 = 0.0f, b11 = 0.0f;
    if constexpr (IS_E4M3_BIAS) {
      const uint32_t* be_u32 = static_cast<const uint32_t*>(sBias_ptr);
      const uint32_t w_off = static_cast<uint32_t>(nt) * 2u + (tid4 >> 1);
      const uint32_t w0 = be_u32[r0 * 12u + w_off];
      const uint32_t w1 = be_u32[r1 * 12u + w_off];
      const uint16_t p0 = static_cast<uint16_t>((tid4 & 1u) ? (w0 >> 16) : (w0 & 0xFFFFu));
      const uint16_t p1 = static_cast<uint16_t>((tid4 & 1u) ? (w1 >> 16) : (w1 & 0xFFFFu));
      df_e4m3x2_to_f32x2(p0, b00, b01);
      df_e4m3x2_to_f32x2(p1, b10, b11);
      b00 *= bias_scale_log2e;
      b01 *= bias_scale_log2e;
      b10 *= bias_scale_log2e;
      b11 *= bias_scale_log2e;
    } else {
      const uint32_t* bb = static_cast<const uint32_t*>(sBias_ptr);
      const uint32_t c_u32 = static_cast<uint32_t>(nt) * 4u + tid4;
      const uint32_t b0_p = bb[df_bias48_u32_idx(r0, c_u32)];
      const uint32_t b1_p = bb[df_bias48_u32_idx(r1, c_u32)];
      b00 = df_bf16_lo(b0_p) * kDfLog2e;
      b01 = df_bf16_hi(b0_p) * kDfLog2e;
      b10 = df_bf16_lo(b1_p) * kDfLog2e;
      b11 = df_bf16_hi(b1_p) * kDfLog2e;
    }

    s[nt][0] = v0 ? (s[nt][0] + b00) : -FLT_MAX;
    s[nt][1] = v1 ? (s[nt][1] + b01) : -FLT_MAX;
    s[nt][2] = v0 ? (s[nt][2] + b10) : -FLT_MAX;
    s[nt][3] = v1 ? (s[nt][3] + b11) : -FLT_MAX;

    rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
    rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
  }
  rm0 = df_shfl_max4(rm0);
  rm1 = df_shfl_max4(rm1);

  const float mn0 = fmaxf(m0, rm0);
  const float mn1 = fmaxf(m1, rm1);
  const bool live0 = (mn0 > -0.5f * FLT_MAX);
  const bool live1 = (mn1 > -0.5f * FLT_MAX);
  const float a0 = (live0 && l0 > 0.0f) ? df_exp2_approx(m0 - mn0) : 0.0f;
  const float a1 = (live1 && l1 > 0.0f) ? df_exp2_approx(m1 - mn1) : 0.0f;
  if (live0) m0 = mn0;
  if (live1) m1 = mn1;

#pragma unroll
  for (int dt = 0; dt < 6; ++dt) {
    o[dt][0] *= a0; o[dt][1] *= a0;
    o[dt][2] *= a1; o[dt][3] *= a1;
  }

  float ls0 = 0.0f;
  float ls1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 6; ++nt) {
    const uint32_t kl = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
    const bool v0 = (kl < 32u) ? (((k_valid_lo >> kl) & 1u) != 0u)
                               : (((k_valid_hi >> (kl - 32u)) & 1u) != 0u);
    const bool v1 = ((kl + 1u) < 32u) ? (((k_valid_lo >> (kl + 1u)) & 1u) != 0u)
                                      : (((k_valid_hi >> (kl + 1u - 32u)) & 1u) != 0u);
    const float p0 = (live0 && v0) ? df_exp2_approx(s[nt][0] - m0) : 0.0f;
    const float p1 = (live0 && v1) ? df_exp2_approx(s[nt][1] - m0) : 0.0f;
    const float p2 = (live1 && v0) ? df_exp2_approx(s[nt][2] - m1) : 0.0f;
    const float p3 = (live1 && v1) ? df_exp2_approx(s[nt][3] - m1) : 0.0f;
    ls0 += p0 + p1;
    ls1 += p2 + p3;
    s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
  }
  l0 = l0 * a0 + df_shfl_sum4(ls0);
  l1 = l1 * a1 + df_shfl_sum4(ls1);

#pragma unroll
  for (int k16 = 0; k16 < 3; ++k16) {
    const int n0 = k16 * 2 + 0;
    const int n1 = k16 * 2 + 1;
    p_frag[k16][0] = df_pack_bf16x2(s[n0][0], s[n0][1]);
    p_frag[k16][1] = df_pack_bf16x2(s[n0][2], s[n0][3]);
    p_frag[k16][2] = df_pack_bf16x2(s[n1][0], s[n1][1]);
    p_frag[k16][3] = df_pack_bf16x2(s[n1][2], s[n1][3]);
  }
}

__device__ __forceinline__ void df_warp_pv_16x48(
    float (&o)[6][4],
    const uint32_t (&p_frag)[3][4],
    const uint4* sV_48x48,
    uint32_t lane) {
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
#pragma unroll
  for (uint32_t k16 = 0u; k16 < 3u; ++k16) {
#pragma unroll
    for (uint32_t np = 0u; np < 3u; ++np) {
      uint32_t bp[4];
      df_ldmatrix_x4_trans(bp, df_smem_u32(&sV_48x48[df_swz6(k16 * 16u + lm_r, np * 2u + lm_c8)]));
      df_mma_m16n8k16(o[np * 2 + 0], p_frag[k16], bp[0], bp[1]);
      df_mma_m16n8k16(o[np * 2 + 1], p_frag[k16], bp[2], bp[3]);
    }
  }
}

#endif  // __CUDA_ARCH__ >= 800

// ---------------------------------------------------------------------------
// 1. Precompute-Once Fused Pair-Bias Projection Kernel (zero scratch!)
//    Grid: (L, ceil(L / 32)), Block: 128 threads (4 warps x 8 keys/warp).
//    Computes Norm(z[i, j, 0..C_z-1]) @ W_z[0..H_s-1, 0..C_z-1]^T -> bias[H_s, L, L].
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) diff_precompute_block_bias_kernel(
    const bf* __restrict__ z_in,       // [L, L, C_z]
    const float* __restrict__ ln_s,    // [C_z] (nullable)
    const float* __restrict__ ln_b,    // [C_z] (nullable)
    const bf* __restrict__ w_z,        // [H_s, C_z]
    const float* __restrict__ b_z,     // [H_s] (nullable)
    bf* __restrict__ bias_out,         // [H_s, L, L]
    uint32_t L, uint32_t C_z, uint32_t H_s,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps_z) {
  __shared__ float s_w[16][256];   // 16 KiB: up to 16 heads x 256 channels cached once per CTA.
  __shared__ bf s_out[16][32];     // 1 KiB coalesced write staging.

  const uint32_t i = blockIdx.x;
  const uint32_t j0 = blockIdx.y * 32u;
  if (i >= L || j0 >= L) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const float inv_c = 1.0f / static_cast<float>(C_z);
  const bool cache_w = (C_z <= 256u);

  for (uint32_t h0 = 0u; h0 < H_s; h0 += 16u) {
    const uint32_t nh = (H_s - h0 < 16u) ? (H_s - h0) : 16u;
    if (cache_w) {
      for (uint32_t idx = tid; idx < nh * C_z; idx += 128u) {
        const uint32_t dh = idx / C_z;
        const uint32_t c = idx - dh * C_z;
        s_w[dh][c] = df_bf16_to_f32(w_z[static_cast<uint64_t>(h0 + dh) * C_z + c]);
      }
      __syncthreads();
    }

    for (uint32_t jt = 0u; jt < 8u; ++jt) {
      const uint32_t jl = wid * 8u + jt;
      const uint32_t j = j0 + jl;
      if (j >= L) continue;
      const bf* zr = z_in + (static_cast<uint64_t>(i) * L + j) * C_z;

      float mean = 0.0f;
      float rstd = 1.0f;
      if (norm_kind != AFM_PF_NORM_IDENTITY) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (uint32_t c = lane; c < C_z; c += 32u) {
          const float v = df_bf16_to_f32(zr[c]);
          sum += v;
          sum_sq = fmaf(v, v, sum_sq);
        }
        const float tot_s = (norm_kind == AFM_PF_NORM_LN) ? df_warp_sum(sum) : 0.0f;
        const float tot_sq = df_warp_sum(sum_sq);
        mean = (norm_kind == AFM_PF_NORM_LN) ? (tot_s * inv_c) : 0.0f;
        const float var = (norm_kind == AFM_PF_NORM_LN)
                              ? fmaxf(tot_sq * inv_c - mean * mean, 0.0f)
                              : (tot_sq * inv_c);
        rstd = rsqrtf(var + eps_z);
      }

      float acc[16];
#pragma unroll
      for (int dh = 0; dh < 16; ++dh) acc[dh] = 0.0f;

      for (uint32_t c = lane; c < C_z; c += 32u) {
        float zn = df_bf16_to_f32(zr[c]);
        if (norm_kind != AFM_PF_NORM_IDENTITY) {
          zn = (zn - mean) * rstd;
          if (has_scale && ln_s) zn *= ln_s[c];
          if (has_offset && ln_b) zn += ln_b[c];
        }
        if (cache_w) {
#pragma unroll
          for (uint32_t dh = 0u; dh < 16u; ++dh) {
            if (dh < nh) acc[dh] = fmaf(zn, s_w[dh][c], acc[dh]);
          }
        } else {
#pragma unroll
          for (uint32_t dh = 0u; dh < 16u; ++dh) {
            if (dh < nh) {
              acc[dh] = fmaf(zn, df_bf16_to_f32(w_z[static_cast<uint64_t>(h0 + dh) * C_z + c]), acc[dh]);
            }
          }
        }
      }

#pragma unroll
      for (uint32_t dh = 0u; dh < 16u; ++dh) {
        if (dh < nh) {
          const float dot = df_warp_sum(acc[dh]) + (b_z ? b_z[h0 + dh] : 0.0f);
          if (lane == 0u) s_out[dh][jl] = df_f32_to_bf16(dot);
        }
      }
    }
    __syncthreads();

    // Coalesced global write of [nh, min(32, L-j0)] to bias_out[h0+dh, i, j0..].
    const uint32_t nj = (L - j0 < 32u) ? (L - j0) : 32u;
    for (uint32_t idx = tid; idx < nh * nj; idx += 128u) {
      const uint32_t dh = idx / nj;
      const uint32_t jl = idx - dh * nj;
      bias_out[static_cast<uint64_t>(h0 + dh) * L2 + static_cast<uint64_t>(i) * L + j0 + jl] =
          s_out[dh][jl];
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 2. Shared-Bias Multi-Sample Tensor-Core AttentionPairBias Kernel
//    Grid: (ceil(L / 32), H_s, ceil(B / 4)), Block: 128 threads (4 warps).
//    - D_PAD == 32 (D_s=24/32): B_SUB=4 (1 warp/sample, 1 wave = 4 samples/CTA),
//      double-buffered cp.async sK[2], sV[2], sBias[2] == 44 KiB static SMEM!
//    - D_PAD == 64 (D_s=48/64): B_SUB=2 (2 warps/sample, 2 waves = 4 samples/CTA),
//      double-buffered cp.async sK[2], sV[2], sBias[2] == 44 KiB static SMEM!
//    Exact 1/sqrt(D_s) scaling (never 1/sqrt(D_PAD)); 48->64 zero-padded in SMEM!
// ---------------------------------------------------------------------------
template <uint32_t D_PAD, uint32_t B_SUB>
__global__ void __launch_bounds__(128, 2) diff_multisample_apb_attn_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const bf* __restrict__ pair_bias,     // [H_s, L, L]
    const uint8_t* __restrict__ seq_mask, // [L] (nullable)
    const uint8_t* __restrict__ pair_mask_2d, // [L, L] (nullable)
    bf* __restrict__ out_base,            // [B, L, H_s*D_s]
    float* __restrict__ lse_out,          // optional [B, H_s, L]
    uint32_t B, uint32_t L, uint32_t H_s, uint32_t D_s,
    uint64_t row_stride, float scale_log2e, bool bias_u4_ok) {
  static_assert((D_PAD == 32u && B_SUB == 4u) || (D_PAD == 64u && B_SUB == 2u),
                "Supported configs: (D_PAD=32, B_SUB=4) or (D_PAD=64, B_SUB=2)");
  constexpr uint32_t kC = D_PAD / 8u;

  struct alignas(16) Smem {
    uint32_t sBias[2u][32u * 16u];          // 4,096 B (double-buffered [32, 32] BF16)
    uint4 sQ[B_SUB][32u * kC];              // 8,192 B (B_SUB x [32, D_PAD] BF16)
    uint4 sK[2u][B_SUB][32u * kC];          // 16,384 B (double-buffered K)
    uint4 sV[2u][B_SUB][32u * kC];          // 16,384 B (double-buffered V)
  };
  static_assert(sizeof(Smem) == 45056u, "Smem must be exactly 44 KiB");
  static_assert(sizeof(Smem) <= 49152u, "Smem exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr uint32_t kOutTiles = D_PAD / 8u;
  constexpr uint32_t kNumWaves = kDiffBTile / B_SUB;
  __shared__ Smem smem;

  const uint32_t q0 = blockIdx.x * kDiffBq;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * kDiffBTile;
  if (q0 >= L || h >= H_s || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;

  // Warp-to-(sample, qm) mapping:
  //   D_PAD=32, B_SUB=4: wid 0..3 -> 4 samples, each warp handles both qm=0 and qm=1
  //   D_PAD=64, B_SUB=2: wid 0,1 -> sample 0 (qm=0,1); wid 2,3 -> sample 1 (qm=0,1)
  const uint32_t s_slot = (B_SUB == 4u) ? wid : (wid >> 1);
  const uint32_t qm_self = (B_SUB == 4u) ? 0u : (wid & 1u);
  const uint32_t h_off = h * D_s;
  const uint32_t HD = H_s * D_s;
  const uint32_t d_chunks = D_s / 8u;
  const uint32_t n_kt = (L + kDiffBk - 1u) / kDiffBk;
  const bf* bias_h = pair_bias + static_cast<uint64_t>(h) * static_cast<uint64_t>(L) * L;

  // Zero-pad columns [D_s..D_PAD) once per CTA (e.g. D_s=48 -> chunks 6..7 zeroed).
  if (d_chunks < kC) {
    if (B_SUB == 4u || qm_self == 0u) {
      df_zero_pad_chunks_32<D_PAD>(smem.sQ[s_slot], d_chunks, lane);
      df_zero_pad_chunks_32<D_PAD>(smem.sK[0][s_slot], d_chunks, lane);
      df_zero_pad_chunks_32<D_PAD>(smem.sK[1][s_slot], d_chunks, lane);
      df_zero_pad_chunks_32<D_PAD>(smem.sV[0][s_slot], d_chunks, lane);
      df_zero_pad_chunks_32<D_PAD>(smem.sV[1][s_slot], d_chunks, lane);
    }
    __syncthreads();
  }

#pragma unroll
  for (uint32_t wv = 0u; wv < kNumWaves; ++wv) {
    const uint32_t b = b_grp0 + wv * B_SUB + s_slot;
    const bool b_active = (b < B);
    const uint64_t b_elem_off = static_cast<uint64_t>(b_active ? b : 0u) * L * row_stride;
    const bf* qb = q_base + b_elem_off;
    const bf* kb = k_base + b_elem_off;
    const bf* vb = v_base + b_elem_off;

    // Prologue: load Q and stage 0 (kt=0) of K, V, and shared pair_bias.
    const bool load_slot = b_active && (B_SUB == 4u || qm_self == 0u);
    if (load_slot) {
      df_cp_async_tile_32<D_PAD>(smem.sQ[s_slot], qb, q0, L, row_stride, h_off, d_chunks, nullptr, false, lane);
      df_cp_async_tile_32<D_PAD>(smem.sK[0][s_slot], kb, 0u, L, row_stride, h_off, d_chunks, seq_mask, true, lane);
      df_cp_async_tile_32<D_PAD>(smem.sV[0][s_slot], vb, 0u, L, row_stride, h_off, d_chunks, seq_mask, true, lane);
      df_cp_async_commit();
    }
    df_load_bias_tile_32x32(smem.sBias[0], bias_h, q0, 0u, L, bias_u4_ok, tid);
    df_cp_async_wait<0>();
    __syncthreads();

    float o0[kOutTiles][4] = {};
    float o1[kOutTiles][4] = {};
    float m00 = -FLT_MAX, l00 = 0.0f, m01 = -FLT_MAX, l01 = 0.0f;
    float m10 = -FLT_MAX, l10 = 0.0f, m11 = -FLT_MAX, l11 = 0.0f;

    uint32_t st = 0u;
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
      const uint32_t k0 = kt * kDiffBk;
      const uint32_t next_st = st ^ 1u;

      // Issue double-buffered cp.async prefetch for stage kt+1 while computing stage kt!
      if (kt + 1u < n_kt) {
        const uint32_t k_next = k0 + kDiffBk;
        if (load_slot) {
          df_cp_async_tile_32<D_PAD>(
              smem.sK[next_st][s_slot], kb, k_next, L, row_stride, h_off, d_chunks, seq_mask, true, lane);
          df_cp_async_tile_32<D_PAD>(
              smem.sV[next_st][s_slot], vb, k_next, L, row_stride, h_off, d_chunks, seq_mask, true, lane);
          df_cp_async_commit();
        }
        df_load_bias_tile_32x32(smem.sBias[next_st], bias_h, q0, k_next, L, bias_u4_ok, tid);
      }

      if (b_active) {
        const uint32_t kg = k0 + lane;
        const bool vk = (kg < L) && (!seq_mask || seq_mask[kg] != 0u);
        const uint32_t k_valid_bits = __ballot_sync(0xffffffffu, vk);

        if constexpr (B_SUB == 4u) {
          float s[4][4];
          uint32_t p0[2][4];
          uint32_t p1[2][4];
          df_warp_qk_16x32<D_PAD>(s, smem.sQ[s_slot], smem.sK[st][s_slot], 0u, lane, scale_log2e);
          df_warp_softmax_16x32<D_PAD>(
              s, p0, o0, m00, l00, m01, l01, smem.sBias[st], 0u, q0, k0, L, k_valid_bits, pair_mask_2d, lane);
          df_warp_pv_16x32<D_PAD>(o0, p0, smem.sV[st][s_slot], lane);

          df_warp_qk_16x32<D_PAD>(s, smem.sQ[s_slot], smem.sK[st][s_slot], 16u, lane, scale_log2e);
          df_warp_softmax_16x32<D_PAD>(
              s, p1, o1, m10, l10, m11, l11, smem.sBias[st], 16u, q0, k0, L, k_valid_bits, pair_mask_2d, lane);
          df_warp_pv_16x32<D_PAD>(o1, p1, smem.sV[st][s_slot], lane);
        } else {
          // B_SUB == 2, D_PAD == 64: each warp handles one qm=16 half (low register pressure!).
          float s[4][4];
          uint32_t p_frag[2][4];
          df_warp_qk_16x32<D_PAD>(
              s, smem.sQ[s_slot], smem.sK[st][s_slot], qm_self * 16u, lane, scale_log2e);
          df_warp_softmax_16x32<D_PAD>(
              s, p_frag, o0, m00, l00, m01, l01,
              smem.sBias[st], qm_self * 16u, q0, k0, L, k_valid_bits, pair_mask_2d, lane);
          df_warp_pv_16x32<D_PAD>(o0, p_frag, smem.sV[st][s_slot], lane);
        }
      }

      if (kt + 1u < n_kt) {
        df_cp_async_wait<0>();
        __syncthreads();
        st = next_st;
      }
    }

    // Epilogue: normalize, apply optional fused sigmoid(G) gate, store out[B, L, H*D] (strict d < D_s).
    if (b_active) {
      const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
      bf* ob = out_base + static_cast<uint64_t>(b) * L * HD;
      float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H_s + h) * L) : nullptr;

      const float inv00 = (l00 > 0.0f) ? (1.0f / l00) : 0.0f;
      const float inv01 = (l01 > 0.0f) ? (1.0f / l01) : 0.0f;
      const uint32_t r_base0 = q0 + ((B_SUB == 4u) ? 0u : (qm_self * 16u));
      const uint32_t r0 = r_base0 + gid;
      const uint32_t r1 = r_base0 + gid + 8u;

      if (lse_b && tid4 == 0u) {
        if (r0 < L) lse_b[r0] = (l00 > 0.0f) ? (m00 * kDfLn2 + __logf(l00)) : -FLT_MAX;
        if (r1 < L) lse_b[r1] = (l01 > 0.0f) ? (m01 * kDfLn2 + __logf(l01)) : -FLT_MAX;
      }

#pragma unroll
      for (uint32_t dt = 0u; dt < kOutTiles; ++dt) {
        const uint32_t c0 = dt * 8u + tid4 * 2u;
        const uint32_t c1 = c0 + 1u;
        if (c0 >= D_s) break;
        const uint32_t d0 = h_off + c0;
        const uint32_t d1 = h_off + c1;

        if (r0 < L) {
          const uint64_t go = static_cast<uint64_t>(r0) * row_stride;
          const uint64_t oo = static_cast<uint64_t>(r0) * HD;
          const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
          ob[oo + d0] = df_f32_to_bf16(o0[dt][0] * inv00 * g0);
          if (c1 < D_s) {
            const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
            ob[oo + d1] = df_f32_to_bf16(o0[dt][1] * inv00 * g1);
          }
        }
        if (r1 < L) {
          const uint64_t go = static_cast<uint64_t>(r1) * row_stride;
          const uint64_t oo = static_cast<uint64_t>(r1) * HD;
          const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
          ob[oo + d0] = df_f32_to_bf16(o0[dt][2] * inv01 * g0);
          if (c1 < D_s) {
            const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
            ob[oo + d1] = df_f32_to_bf16(o0[dt][3] * inv01 * g1);
          }
        }
      }

      if constexpr (B_SUB == 4u) {
        const float inv10 = (l10 > 0.0f) ? (1.0f / l10) : 0.0f;
        const float inv11 = (l11 > 0.0f) ? (1.0f / l11) : 0.0f;
        const uint32_t r2 = q0 + 16u + gid;
        const uint32_t r3 = q0 + 24u + gid;
        if (lse_b && tid4 == 0u) {
          if (r2 < L) lse_b[r2] = (l10 > 0.0f) ? (m10 * kDfLn2 + __logf(l10)) : -FLT_MAX;
          if (r3 < L) lse_b[r3] = (l11 > 0.0f) ? (m11 * kDfLn2 + __logf(l11)) : -FLT_MAX;
        }
#pragma unroll
        for (uint32_t dt = 0u; dt < kOutTiles; ++dt) {
          const uint32_t c0 = dt * 8u + tid4 * 2u;
          const uint32_t c1 = c0 + 1u;
          if (c0 >= D_s) break;
          const uint32_t d0 = h_off + c0;
          const uint32_t d1 = h_off + c1;
          if (r2 < L) {
            const uint64_t go = static_cast<uint64_t>(r2) * row_stride;
            const uint64_t oo = static_cast<uint64_t>(r2) * HD;
            const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
            ob[oo + d0] = df_f32_to_bf16(o1[dt][0] * inv10 * g0);
            if (c1 < D_s) {
              const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
              ob[oo + d1] = df_f32_to_bf16(o1[dt][1] * inv10 * g1);
            }
          }
          if (r3 < L) {
            const uint64_t go = static_cast<uint64_t>(r3) * row_stride;
            const uint64_t oo = static_cast<uint64_t>(r3) * HD;
            const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
            ob[oo + d0] = df_f32_to_bf16(o1[dt][2] * inv11 * g0);
            if (c1 < D_s) {
              const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
              ob[oo + d1] = df_f32_to_bf16(o1[dt][3] * inv11 * g1);
            }
          }
        }
      }
    }

    if constexpr (kNumWaves > 1u) {
      if (wv + 1u < kNumWaves) __syncthreads();
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)pair_bias;
  (void)seq_mask; (void)pair_mask_2d; (void)out_base; (void)lse_out;
  (void)B; (void)L; (void)H_s; (void)D_s; (void)row_stride; (void)scale_log2e; (void)bias_u4_ok;
#endif
}

// ---------------------------------------------------------------------------
// 3. Portable scalar fallback for arbitrary D_s <= 64 or unaligned inputs.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) diff_multisample_apb_attn_scalar_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const bf* __restrict__ pair_bias,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t L, uint32_t H_s, uint32_t D_s,
    uint64_t row_stride, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_rows = static_cast<uint64_t>(B) * H_s * L;
  if (qrow >= total_rows) return;

  const uint32_t i = static_cast<uint32_t>(qrow % L);
  const uint64_t bh = qrow / L;
  const uint32_t h = static_cast<uint32_t>(bh % H_s);
  const uint32_t b = static_cast<uint32_t>(bh / H_s);
  const uint32_t HD = H_s * D_s;
  const uint64_t b_off = static_cast<uint64_t>(b) * L * row_stride;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint32_t h_off = h * D_s;

  (void)pair_mask_2d;
  const bf* qp = q_base + b_off + static_cast<uint64_t>(i) * row_stride + h_off;
  const bf* bias_row = pair_bias + static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * L;

  const float q0 = (lane < D_s) ? (df_bf16_to_f32(qp[lane]) * scale) : 0.0f;
  const float q1 = (lane + 32u < D_s) ? (df_bf16_to_f32(qp[lane + 32u]) * scale) : 0.0f;

  float m = -FLT_MAX;
  float l = 0.0f;
  float a0 = 0.0f;
  float a1 = 0.0f;

  const uint64_t pm_row = static_cast<uint64_t>(i) * L;
  for (uint32_t j = 0u; j < L; ++j) {
    // Honor both sequence key mask and nonseparable 2D pair mask.
    if (seq_mask && seq_mask[j] == 0u) continue;
    if (pair_mask_2d && pair_mask_2d[pm_row + j] == 0u) continue;
    const uint64_t ko = b_off + static_cast<uint64_t>(j) * row_stride + h_off;
    const bf* kp = k_base + ko;
    const bf* vp = v_base + ko;
    float dot = 0.0f;
    if (lane < D_s) dot = fmaf(q0, df_bf16_to_f32(kp[lane]), dot);
    if (lane + 32u < D_s) dot = fmaf(q1, df_bf16_to_f32(kp[lane + 32u]), dot);
    dot = df_warp_sum(dot);
    const float sc = dot + df_bf16_to_f32(bias_row[j]);
    const float mn = fmaxf(m, sc);
    const float alpha = (l > 0.0f) ? expf(m - mn) : 0.0f;
    const float p = expf(sc - mn);
    l = l * alpha + p;
    a0 = fmaf(p, (lane < D_s) ? df_bf16_to_f32(vp[lane]) : 0.0f, a0 * alpha);
    a1 = fmaf(p, (lane + 32u < D_s) ? df_bf16_to_f32(vp[lane + 32u]) : 0.0f, a1 * alpha);
    m = mn;
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  if (lse_out && lane == 0u) {
    lse_out[qrow] = (l > 0.0f) ? (m + logf(l)) : -FLT_MAX;
  }
  bf* op = out_base + (static_cast<uint64_t>(b) * L + i) * HD + h_off;
  const bf* gp = g_base ? (g_base + b_off + static_cast<uint64_t>(i) * row_stride + h_off) : nullptr;
  if (lane < D_s) {
    const float g = gp ? df_sigmoid_f32(df_bf16_to_f32(gp[lane])) : 1.0f;
    op[lane] = df_f32_to_bf16(a0 * inv_l * g);
  }
  if (lane + 32u < D_s) {
    const float g = gp ? df_sigmoid_f32(df_bf16_to_f32(gp[lane + 32u])) : 1.0f;
    op[lane + 32u] = df_f32_to_bf16(a1 * inv_l * g);
  }
}

// ---------------------------------------------------------------------------
// 4. Deterministic Threefry-2x32 Box-Muller + In-Device EDM / Euler Step Kernel
//    Matches prng_threefry_gpu_tu.cu Threefry-2x32-20 rounds exactly.
//    Zero host syncs across all 200 denoising steps; 100% CUDA-Graph capture-safe!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t df_rotl32(uint32_t x, uint32_t d) {
  return (x << d) | (x >> (32u - d));
}

__device__ __forceinline__ void df_tf_round(uint32_t& x0, uint32_t& x1, uint32_t r) {
  x0 += x1;
  x1 = df_rotl32(x1, r) ^ x0;
}

__device__ __forceinline__ void df_threefry2x32(
    uint32_t k0, uint32_t k1, uint32_t c0, uint32_t c1,
    uint32_t& o0, uint32_t& o1) {
  const uint32_t k2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint32_t x0 = c0 + k0;
  uint32_t x1 = c1 + k1;
  df_tf_round(x0, x1, 13u); df_tf_round(x0, x1, 15u);
  df_tf_round(x0, x1, 26u); df_tf_round(x0, x1, 6u);
  x0 += k1; x1 += k2 + 1u;
  df_tf_round(x0, x1, 17u); df_tf_round(x0, x1, 29u);
  df_tf_round(x0, x1, 16u); df_tf_round(x0, x1, 24u);
  x0 += k2; x1 += k0 + 2u;
  df_tf_round(x0, x1, 13u); df_tf_round(x0, x1, 15u);
  df_tf_round(x0, x1, 26u); df_tf_round(x0, x1, 6u);
  x0 += k0; x1 += k1 + 3u;
  df_tf_round(x0, x1, 17u); df_tf_round(x0, x1, 29u);
  df_tf_round(x0, x1, 16u); df_tf_round(x0, x1, 24u);
  x0 += k1; x1 += k2 + 4u;
  df_tf_round(x0, x1, 13u); df_tf_round(x0, x1, 15u);
  df_tf_round(x0, x1, 26u); df_tf_round(x0, x1, 6u);
  x0 += k2; x1 += k0 + 5u;
  o0 = x0;
  o1 = x1;
}

__device__ __forceinline__ float df_u32_to_uniform(uint32_t r) {
  const uint32_t fbits = (r >> 9u) | 0x3F800000u;
#if defined(__CUDA_ARCH__)
  return __uint_as_float(fbits) - 1.0f;
#else
  float f = 0.0f;
  __builtin_memcpy(&f, &fbits, sizeof(f));
  return f - 1.0f;
#endif
}

__device__ __forceinline__ void df_threefry_box_muller(
    uint32_t sk0, uint32_t sk1, uint64_t pair_idx, float& z0, float& z1) {
  uint32_t r0, r1;
  df_threefry2x32(
      sk0, sk1,
      static_cast<uint32_t>(pair_idx >> 32u),
      static_cast<uint32_t>(pair_idx),
      r0, r1);
  const float u0 = fmaxf(df_u32_to_uniform(r0), kDfMinU);
  const float u1 = df_u32_to_uniform(r1);
  const float mag = sqrtf(-2.0f * logf(u0));
  float sn = 0.0f;
  float cs = 0.0f;
  sincosf(kDfTwoPi * u1, &sn, &cs);
  z0 = mag * cs;
  z1 = mag * sn;
}

__global__ void __launch_bounds__(256) diff_edm_step_update_kernel(
    const float* __restrict__ sigmas,
    const float* __restrict__ gammas,
    const float* __restrict__ noise_in,
    const uint32_t* __restrict__ step_idx_ptr,
    const float* __restrict__ step_scale_ptr,
    const float* __restrict__ noise_scale_ptr,
    const float* x_a,
    const float* x_b,
    float* x_out,
    float* __restrict__ t_hat_out,
    uint64_t num_elems,
    uint32_t num_steps,
    uint32_t phase,
    uint32_t step_idx_imm,
    uint32_t seed_k0,
    uint32_t seed_k1,
    float step_scale_imm,
    float noise_scale_imm,
    float gamma0,
    float gamma_min,
    uint32_t gamma_policy) {
  const uint32_t k_raw = step_idx_ptr ? *step_idx_ptr : step_idx_imm;
  const uint32_t k = (num_steps > 0u && k_raw >= num_steps) ? (num_steps - 1u) : k_raw;
  const float step_scale = step_scale_ptr ? *step_scale_ptr : step_scale_imm;
  const float noise_scale = noise_scale_ptr ? *noise_scale_ptr : noise_scale_imm;

  if (phase == AFM_DIFF_EDM_INIT_NOISE) {
    const float t0 = sigmas[0];
    const float std0 = t0 * noise_scale;
    if (t_hat_out && blockIdx.x == 0u && threadIdx.x == 0u) *t_hat_out = t0;
    if (noise_in) {
      for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
           i < num_elems; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
        x_out[i] = std0 * noise_in[i];
      }
      return;
    }
    uint32_t sk0, sk1;
    df_threefry2x32(seed_k0, seed_k1, 0u, kDfInitNoiseTag, sk0, sk1);
    const uint64_t n_pairs = (num_elems + 1ULL) >> 1u;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         p < n_pairs; p += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      float z0, z1;
      df_threefry_box_muller(sk0, sk1, p, z0, z1);
      const uint64_t i0 = p << 1u;
      x_out[i0] = std0 * z0;
      if (i0 + 1ULL < num_elems) x_out[i0 + 1ULL] = std0 * z1;
    }
    return;
  }

  const float t = sigmas[k];
  const float t_next = sigmas[k + 1u];
  const float t_sel = (gamma_policy == 1u) ? t_next : t;
  const float gamma = gammas ? gammas[k] : ((gamma0 > 0.0f && t_sel > gamma_min) ? gamma0 : 0.0f);
  const float t_hat = t * (1.0f + gamma);

  if (phase == AFM_DIFF_EDM_PRE_NOISE) {
    if (t_hat_out && blockIdx.x == 0u && threadIdx.x == 0u) *t_hat_out = t_hat;
    // Exact zero when gamma == 0 (avoids fmaf(t, t, -t*t) rounding residue under sqrtf!).
    const float var_delta = (gamma > 0.0f) ? fmaxf(fmaf(t_hat, t_hat, -t * t), 0.0f) : 0.0f;
    const float std = (gamma > 0.0f) ? (noise_scale * sqrtf(var_delta)) : 0.0f;
    if (noise_in) {
      for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
           i < num_elems; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
        x_out[i] = (std > 0.0f) ? fmaf(std, noise_in[i], x_a[i]) : x_a[i];
      }
      return;
    }
    uint32_t sk0, sk1;
    df_threefry2x32(seed_k0, seed_k1, 0u, k, sk0, sk1);
    const uint64_t n_pairs = (num_elems + 1ULL) >> 1u;
    for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
         p < n_pairs; p += static_cast<uint64_t>(gridDim.x) * 256ULL) {
      const uint64_t i0 = p << 1u;
      if (std > 0.0f) {
        float z0, z1;
        df_threefry_box_muller(sk0, sk1, p, z0, z1);
        x_out[i0] = fmaf(std, z0, x_a[i0]);
        if (i0 + 1ULL < num_elems) x_out[i0 + 1ULL] = fmaf(std, z1, x_a[i0 + 1ULL]);
      } else {
        x_out[i0] = x_a[i0];
        if (i0 + 1ULL < num_elems) x_out[i0 + 1ULL] = x_a[i0 + 1ULL];
      }
    }
    return;
  }

  // AFM_DIFF_EDM_POST_EULER: x_next = x_hat + step_scale * (t_next - t_hat) * (x_hat - x_denoised) / t_hat
  const float coeff = (t_hat > 0.0f) ? (step_scale * (t_next - t_hat) / t_hat) : 0.0f;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < num_elems; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float xh = x_a[i];
    const float xd = x_b[i];
    x_out[i] = fmaf(coeff, xh - xd, xh);
  }
}

__global__ void __launch_bounds__(1) diff_step_idx_advance_kernel(
    uint32_t* __restrict__ step_idx_ptr, uint32_t num_steps) {
  if (num_steps == 0u) return;
  const uint32_t next = *step_idx_ptr + 1u;
  *step_idx_ptr = (next < num_steps) ? next : 0u;
}

inline bool df_is_16b_aligned(const void* ptr) noexcept {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

inline unsigned df_grid_256(uint64_t elems) noexcept {
  const uint64_t b = (elems + 255ULL) / 256ULL;
  return static_cast<unsigned>(b == 0ULL ? 1ULL : (b > 65535ULL ? 65535ULL : b));
}

// ---------------------------------------------------------------------------
// 5. W5-DIFF: Native D=48 (3x16 MMA, BK=48, ZERO 48->64 padding), B_SUB up to 5
//    + 8-warp small-card variant (#318) + q_b support + E4M3 pair bias!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) diff_zero_scales_kernel(
    float* __restrict__ scales_out, uint64_t count) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < count; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    scales_out[i] = 0.0f;
  }
}

__global__ void __launch_bounds__(256) diff_finalize_e4m3_scales_kernel(
    float* __restrict__ scales_out, uint64_t count) {
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < count; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float amax = scales_out[i];
    scales_out[i] = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
  }
}

// Fast BF16 -> E4M3FN bias quantization + per-head amax reduction (when bf16_scratch supplied).
__global__ void __launch_bounds__(256) diff_bf16_bias_amax_kernel(
    const bf* __restrict__ bias_bf16, float* __restrict__ amax_h, uint32_t H_s, uint64_t L2) {
  const uint32_t h = blockIdx.y;
  if (h >= H_s) return;
  const bf* src = bias_bf16 + static_cast<uint64_t>(h) * L2;
  float mx = 0.0f;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < L2; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const float v = df_bf16_to_f32(src[i]);
    // Ignore large negative padding masks (e.g. -1e9 / -1e4) so masked columns never
    // blow up the per-head E4M3 scale and crush all valid bias entries to zero.
#if defined(__CUDA_ARCH__)
    if (isfinite(v) && v > -1.0e4f) mx = fmaxf(mx, fabsf(v));
#else
    if (__builtin_isfinite(v) && v > -1.0e4f) mx = fmaxf(mx, fabsf(v));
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
    if (lane == 0u) df_atomic_max_nonneg_f32(&amax_h[h], v);
  }
}

__global__ void __launch_bounds__(256) diff_bf16_bias_quant_e4m3_kernel(
    const bf* __restrict__ bias_bf16,
    const float* __restrict__ amax_h,
    uint8_t* __restrict__ bias_e4m3,
    uint32_t H_s,
    uint64_t L2) {
  const uint32_t h = blockIdx.y;
  if (h >= H_s) return;
  const float amax = amax_h[h];
  const float inv_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
  const bf* src = bias_bf16 + static_cast<uint64_t>(h) * L2;
  uint8_t* dst = bias_e4m3 + static_cast<uint64_t>(h) * L2;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < L2; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[i] = df_f32_to_e4m3fn(df_bf16_to_f32(src[i]) * inv_scale);
  }
}

// Zero-scratch 2-pass fused LN/RMSNorm/Identity(z) @ W_z^T -> E4M3FN pair bias.
// Pass 1 (PASS_QUANT == false): writes per-head amax into amax_h via atomicMax.
// Pass 2 (PASS_QUANT == true):  quantizes using amax_h and writes uint8_t bias_e4m3.
template <bool PASS_QUANT>
__global__ void __launch_bounds__(128, 4) diff_precompute_block_bias_e4m3_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const bf* __restrict__ w_z,
    const float* __restrict__ b_z,
    uint8_t* __restrict__ bias_e4m3_out,
    float* __restrict__ amax_h,
    uint32_t L, uint32_t C_z, uint32_t H_s,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps_z) {
  __shared__ float s_w[16][256];
  __shared__ uint8_t s_out_q[16][32];
  __shared__ float s_amax[16];

  const uint32_t i = blockIdx.x;
  const uint32_t j0 = blockIdx.y * 32u;
  if (i >= L || j0 >= L) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const float inv_c = 1.0f / static_cast<float>(C_z);
  const bool cache_w = (C_z <= 256u);
  const bf* z_row_base = z_in + static_cast<uint64_t>(i) * L * C_z;

  for (uint32_t h0 = 0u; h0 < H_s; h0 += 16u) {
    const uint32_t nh = (H_s - h0 < 16u) ? (H_s - h0) : 16u;
    const bf* w_z_blk = w_z + static_cast<uint64_t>(h0) * C_z;
    if (tid < 16u) s_amax[tid] = 0.0f;
    if (cache_w) {
      for (uint32_t idx = tid; idx < nh * C_z; idx += 128u) {
        const uint32_t dh = idx / C_z;
        const uint32_t c = idx - dh * C_z;
        const bf* wp = w_z_blk + static_cast<uint64_t>(dh) * C_z + c;
#if defined(__CUDA_ARCH__)
        s_w[dh][c] = df_bf16_to_f32(__ldg(wp));
#else
        s_w[dh][c] = df_bf16_to_f32(*wp);
#endif
      }
    }
    __syncthreads();

    for (uint32_t jt = 0u; jt < 8u; ++jt) {
      const uint32_t jl = wid * 8u + jt;
      const uint32_t j = j0 + jl;
      if (j >= L) continue;
      const bf* zr = z_row_base + static_cast<uint64_t>(j) * C_z;

      float mean = 0.0f;
      float rstd = 1.0f;
      if (norm_kind != AFM_PF_NORM_IDENTITY) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (uint32_t c = lane; c < C_z; c += 32u) {
          const float v = df_bf16_to_f32(zr[c]);
          sum += v;
          sum_sq = fmaf(v, v, sum_sq);
        }
        const float tot_s = (norm_kind == AFM_PF_NORM_LN) ? df_warp_sum(sum) : 0.0f;
        const float tot_sq = df_warp_sum(sum_sq);
        mean = (norm_kind == AFM_PF_NORM_LN) ? (tot_s * inv_c) : 0.0f;
        const float var = (norm_kind == AFM_PF_NORM_LN)
                              ? fmaxf(tot_sq * inv_c - mean * mean, 0.0f)
                              : (tot_sq * inv_c);
        rstd = rsqrtf(var + eps_z);
      }

      float acc[16];
#pragma unroll
      for (int dh = 0; dh < 16; ++dh) acc[dh] = 0.0f;

      for (uint32_t c = lane; c < C_z; c += 32u) {
        float zn = df_bf16_to_f32(zr[c]);
        if (norm_kind != AFM_PF_NORM_IDENTITY) {
          zn = (zn - mean) * rstd;
          if (has_scale && ln_s) zn *= ln_s[c];
          if (has_offset && ln_b) zn += ln_b[c];
        }
        if (cache_w) {
#pragma unroll
          for (uint32_t dh = 0u; dh < 16u; ++dh) {
            if (dh < nh) acc[dh] = fmaf(zn, s_w[dh][c], acc[dh]);
          }
        } else {
          for (uint32_t dh = 0u; dh < nh; ++dh) {
            acc[dh] = fmaf(zn, df_bf16_to_f32(w_z[static_cast<uint64_t>(h0 + dh) * C_z + c]), acc[dh]);
          }
        }
      }

      for (uint32_t dh = 0u; dh < nh; ++dh) {
        const float dot = df_warp_sum(acc[dh]) + (b_z ? b_z[h0 + dh] : 0.0f);
        if (lane == 0u) {
          if constexpr (PASS_QUANT) {
            const float amax = amax_h[h0 + dh];
            const float inv_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            s_out_q[dh][jl] = df_f32_to_e4m3fn(dot * inv_scale);
          } else {
#if defined(__CUDA_ARCH__)
            if (isfinite(dot)) df_atomic_max_nonneg_f32(&s_amax[dh], fabsf(dot));
#else
            if (__builtin_isfinite(dot)) df_atomic_max_nonneg_f32(&s_amax[dh], fabsf(dot));
#endif
          }
        }
      }
    }
    __syncthreads();

    if constexpr (PASS_QUANT) {
      const uint32_t nj = (L - j0 < 32u) ? (L - j0) : 32u;
      for (uint32_t idx = tid; idx < nh * nj; idx += 128u) {
        const uint32_t dh = idx / nj;
        const uint32_t jl = idx - dh * nj;
        bias_e4m3_out[static_cast<uint64_t>(h0 + dh) * L2 + static_cast<uint64_t>(i) * L + j0 + jl] =
            s_out_q[dh][jl];
      }
    } else {
      if (tid < nh) df_atomic_max_nonneg_f32(&amax_h[h0 + tid], s_amax[tid]);
    }
    __syncthreads();
  }
}

// W6B: Fused persistent Tensor-Core (mma.sync.m16n8k16) 2-pass LN/RMS/Identity(z) @ W_z^T -> E4M3FN.
// Eliminates the 7.61x scalar fallback cliff at L=1400 B=1 (21.5 -> 163.7 ms) with ZERO extra
// scratch, ZERO cudaMalloc, ZERO intermediate z_n/proj HBM round-trips, and 82x fewer global atomics!
//   - Supported: C_z % 32 == 0 && C_z <= MAX_CZ (128 or 256), H_s % 16 == 0, 16B-aligned z_in/w_z.
//   - Static SMEM: 22,592 B (MAX_CZ=128 -> 4 CTAs/SM) | 44,096 B (MAX_CZ=256 -> 2 CTAs/SM) <= 48 KiB.
//   - Zero __syncthreads() inside the persistent pair-tile loop (sZ[wid] & s_out[wid] warp-private!).
template <uint32_t MAX_CZ, bool PASS_QUANT>
__global__ void __launch_bounds__(128, (MAX_CZ <= 128u) ? 4 : 2)
diff_precompute_block_bias_e4m3_tc_kernel(
    const bf* __restrict__ z_in,
    const float* __restrict__ ln_s,
    const float* __restrict__ ln_b,
    const bf* __restrict__ w_z,
    const float* __restrict__ b_z,
    uint8_t* __restrict__ bias_e4m3_out,
    float* __restrict__ amax_h,
    uint64_t L2, uint32_t C_z, uint32_t H_s,
    uint8_t norm_kind, uint8_t has_scale, uint8_t has_offset, float eps_z,
    bool fast_u16_out) {
  static_assert(MAX_CZ == 128u || MAX_CZ == 256u, "MAX_CZ must be 128 or 256");
  constexpr uint32_t kStride = MAX_CZ >> 3;  // uint4 chunks per row (16 or 32)
  struct alignas(16) SmemTcBias {
    uint4 sZ[4u][16u * kStride];   // 16,384 B (128) | 32,768 B (256)
    uint4 sW[16u * kStride];       //  4,096 B (128) |  8,192 B (256)
    float s_ln_s[MAX_CZ];          //    512 B (128) |  1,024 B (256)
    float s_ln_b[MAX_CZ];          //    512 B (128) |  1,024 B (256)
    uint8_t s_out[4u][16u][16u];   //  1,024 B (warp-private [wid][head][row])
    float s_amax[16u];             //     64 B
  };
  static_assert(sizeof(SmemTcBias) <= 49152u, "SmemTcBias exceeds 48 KiB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemTcBias smem;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t lm_r = lane & 15u;
  const uint32_t lm_c8 = lane >> 4;
  const uint32_t bt_n = ((lane >> 4) * 8u) + (lane & 7u);
  const uint32_t bt_k8 = (lane >> 3) & 1u;
  const uint32_t c8_chunks = C_z >> 3;
  const uint32_t n_k16 = C_z >> 4;
  const float inv_c = 1.0f / static_cast<float>(C_z);

  for (uint32_t c = tid; c < C_z; c += 128u) {
    smem.s_ln_s[c] = (has_scale && ln_s) ? __ldg(ln_s + c) : 1.0f;
    smem.s_ln_b[c] = (has_offset && ln_b) ? __ldg(ln_b + c) : 0.0f;
  }
  __syncthreads();

  const uint64_t grid_stride_p = static_cast<uint64_t>(gridDim.x) * 64ULL;
  uint4* sZ_w = smem.sZ[wid];

  for (uint32_t h0 = 0u; h0 < H_s; h0 += 16u) {
    const uint32_t total_w = 16u * c8_chunks;
    for (uint32_t idx = tid; idx < total_w; idx += 128u) {
      const uint32_t dh = idx / c8_chunks;
      const uint32_t c8 = idx - dh * c8_chunks;
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
          w_z + static_cast<uint64_t>(h0 + dh) * C_z + c8 * 8u));
      smem.sW[dh * kStride + (c8 ^ (dh & 3u))] = wv;
    }
    if constexpr (!PASS_QUANT) {
      if (tid < 16u) smem.s_amax[tid] = 0.0f;
    }
    __syncthreads();

    const uint32_t hc00 = h0 + tid4 * 2u;
    const uint32_t hc01 = hc00 + 1u;
    const uint32_t hc10 = h0 + 8u + tid4 * 2u;
    const uint32_t hc11 = hc10 + 1u;
    const float bz00 = b_z ? __ldg(b_z + hc00) : 0.0f;
    const float bz01 = b_z ? __ldg(b_z + hc01) : 0.0f;
    const float bz10 = b_z ? __ldg(b_z + hc10) : 0.0f;
    const float bz11 = b_z ? __ldg(b_z + hc11) : 0.0f;

    float am00 = 0.0f, am01 = 0.0f, am10 = 0.0f, am11 = 0.0f;
    float inv00 = 0.0f, inv01 = 0.0f, inv10 = 0.0f, inv11 = 0.0f;
    if constexpr (PASS_QUANT) {
      const float a00 = amax_h[hc00], a01 = amax_h[hc01];
      const float a10 = amax_h[hc10], a11 = amax_h[hc11];
      inv00 = (a00 > 0.0f) ? (448.0f / a00) : 0.0f;
      inv01 = (a01 > 0.0f) ? (448.0f / a01) : 0.0f;
      inv10 = (a10 > 0.0f) ? (448.0f / a10) : 0.0f;
      inv11 = (a11 > 0.0f) ? (448.0f / a11) : 0.0f;
    }

    const uint64_t p_init = (static_cast<uint64_t>(blockIdx.x) * 4ULL + wid) * 16ULL;
    for (uint64_t p0 = p_init; p0 < L2; p0 += grid_stride_p) {
      // 1) Load & normalize Z_n[16, C_z] into warp-private sZ_w (1 global uint4 read/elem!).
      if (C_z == 128u) {
        const uint32_t r_sub = lane >> 4;
        const uint32_t c8 = lane & 15u;
        const uint32_t c0 = c8 << 3;
#pragma unroll
        for (uint32_t rb = 0u; rb < 16u; rb += 2u) {
          const uint32_t r = rb + r_sub;
          const uint64_t pg = p0 + r;
          uint4 out_u = make_uint4(0u, 0u, 0u, 0u);
          if (pg < L2) {
            const uint4 zv = *reinterpret_cast<const uint4*>(
                z_in + pg * 128ULL + c0);
            if (norm_kind == AFM_PF_NORM_IDENTITY) {
              out_u = zv;
            } else {
              float f[8] = {df_bf16_lo(zv.x), df_bf16_hi(zv.x),
                            df_bf16_lo(zv.y), df_bf16_hi(zv.y),
                            df_bf16_lo(zv.z), df_bf16_hi(zv.z),
                            df_bf16_lo(zv.w), df_bf16_hi(zv.w)};
              float s = (f[0] + f[1]) + (f[2] + f[3]) + (f[4] + f[5]) + (f[6] + f[7]);
              float sq = 0.0f;
#pragma unroll
              for (int k = 0; k < 8; ++k) sq = fmaf(f[k], f[k], sq);
              const uint32_t pair_mask = (r_sub == 0u) ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
              for (int o = 8; o > 0; o >>= 1) {
                s += __shfl_xor_sync(pair_mask, s, o);
                sq += __shfl_xor_sync(pair_mask, sq, o);
              }
              const float mu = (norm_kind == AFM_PF_NORM_LN) ? (s * inv_c) : 0.0f;
              const float var = (norm_kind == AFM_PF_NORM_LN)
                                    ? fmaxf(sq * inv_c - mu * mu, 0.0f)
                                    : (sq * inv_c);
              const float rs = rsqrtf(var + eps_z);
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                f[k] = fmaf((f[k] - mu) * rs, smem.s_ln_s[c0 + k], smem.s_ln_b[c0 + k]);
              }
              out_u.x = df_pack_bf16x2(f[0], f[1]);
              out_u.y = df_pack_bf16x2(f[2], f[3]);
              out_u.z = df_pack_bf16x2(f[4], f[5]);
              out_u.w = df_pack_bf16x2(f[6], f[7]);
            }
          }
          sZ_w[r * kStride + (c8 ^ (r & 3u))] = out_u;
        }
      } else {
        for (uint32_t r = 0u; r < 16u; ++r) {
          const uint64_t pg = p0 + r;
          uint4 out_u = make_uint4(0u, 0u, 0u, 0u);
          if (pg < L2) {
            const bool active_c = (lane < c8_chunks);
            const uint32_t c0 = lane << 3;
            uint4 zv = active_c ? *reinterpret_cast<const uint4*>(
                                      z_in + pg * static_cast<uint64_t>(C_z) + c0)
                                : make_uint4(0u, 0u, 0u, 0u);
            if (norm_kind == AFM_PF_NORM_IDENTITY) {
              out_u = zv;
            } else {
              float f[8] = {df_bf16_lo(zv.x), df_bf16_hi(zv.x),
                            df_bf16_lo(zv.y), df_bf16_hi(zv.y),
                            df_bf16_lo(zv.z), df_bf16_hi(zv.z),
                            df_bf16_lo(zv.w), df_bf16_hi(zv.w)};
              float s = active_c ? ((f[0] + f[1]) + (f[2] + f[3]) + (f[4] + f[5]) + (f[6] + f[7])) : 0.0f;
              float sq = 0.0f;
              if (active_c) {
#pragma unroll
                for (int k = 0; k < 8; ++k) sq = fmaf(f[k], f[k], sq);
              }
              s = df_warp_sum(s);
              sq = df_warp_sum(sq);
              if (active_c) {
                const float mu = (norm_kind == AFM_PF_NORM_LN) ? (s * inv_c) : 0.0f;
                const float var = (norm_kind == AFM_PF_NORM_LN)
                                      ? fmaxf(sq * inv_c - mu * mu, 0.0f)
                                      : (sq * inv_c);
                const float rs = rsqrtf(var + eps_z);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                  f[k] = fmaf((f[k] - mu) * rs, smem.s_ln_s[c0 + k], smem.s_ln_b[c0 + k]);
                }
                out_u.x = df_pack_bf16x2(f[0], f[1]);
                out_u.y = df_pack_bf16x2(f[2], f[3]);
                out_u.z = df_pack_bf16x2(f[4], f[5]);
                out_u.w = df_pack_bf16x2(f[6], f[7]);
              }
            }
          }
          if (lane < c8_chunks) {
            sZ_w[r * kStride + (lane ^ (r & 3u))] = out_u;
          }
        }
      }
      __syncwarp();

      // 2) Tensor-Core GEMM: [16, C_z] @ [16, C_z]^T -> [16, 16] in FP32 accumulators.
      float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t k16 = 0u; k16 < n_k16; ++k16) {
        uint32_t af[4];
        uint32_t bf_r[4];
        const uint32_t a_c8 = k16 * 2u + lm_c8;
        const uint32_t b_c8 = k16 * 2u + bt_k8;
        df_ldmatrix_x4(af, df_smem_u32(&sZ_w[lm_r * kStride + (a_c8 ^ (lm_r & 3u))]));
        df_ldmatrix_x4(bf_r, df_smem_u32(&smem.sW[bt_n * kStride + (b_c8 ^ (bt_n & 3u))]));
        df_mma_m16n8k16(acc0, af, bf_r[0], bf_r[1]);
        df_mma_m16n8k16(acc1, af, bf_r[2], bf_r[3]);
      }

      const uint32_t r0 = gid;
      const uint32_t r1 = gid + 8u;
      const bool v0 = (p0 + r0 < L2);
      const bool v1 = (p0 + r1 < L2);

      if constexpr (!PASS_QUANT) {
        if (v0) {
          const float d00 = acc0[0] + bz00, d01 = acc0[1] + bz01;
          const float d10 = acc1[0] + bz10, d11 = acc1[1] + bz11;
          if (isfinite(d00)) am00 = fmaxf(am00, fabsf(d00));
          if (isfinite(d01)) am01 = fmaxf(am01, fabsf(d01));
          if (isfinite(d10)) am10 = fmaxf(am10, fabsf(d10));
          if (isfinite(d11)) am11 = fmaxf(am11, fabsf(d11));
        }
        if (v1) {
          const float d00 = acc0[2] + bz00, d01 = acc0[3] + bz01;
          const float d10 = acc1[2] + bz10, d11 = acc1[3] + bz11;
          if (isfinite(d00)) am00 = fmaxf(am00, fabsf(d00));
          if (isfinite(d01)) am01 = fmaxf(am01, fabsf(d01));
          if (isfinite(d10)) am10 = fmaxf(am10, fabsf(d10));
          if (isfinite(d11)) am11 = fmaxf(am11, fabsf(d11));
        }
      } else {
        uint8_t (*so)[16u] = smem.s_out[wid];
        so[tid4 * 2u + 0u][r0] = df_f32_to_e4m3fn((acc0[0] + bz00) * inv00);
        so[tid4 * 2u + 1u][r0] = df_f32_to_e4m3fn((acc0[1] + bz01) * inv01);
        so[8u + tid4 * 2u + 0u][r0] = df_f32_to_e4m3fn((acc1[0] + bz10) * inv10);
        so[8u + tid4 * 2u + 1u][r0] = df_f32_to_e4m3fn((acc1[1] + bz11) * inv11);
        so[tid4 * 2u + 0u][r1] = df_f32_to_e4m3fn((acc0[2] + bz00) * inv00);
        so[tid4 * 2u + 1u][r1] = df_f32_to_e4m3fn((acc0[3] + bz01) * inv01);
        so[8u + tid4 * 2u + 0u][r1] = df_f32_to_e4m3fn((acc1[2] + bz10) * inv10);
        so[8u + tid4 * 2u + 1u][r1] = df_f32_to_e4m3fn((acc1[3] + bz11) * inv11);
        __syncwarp();

        if (fast_u16_out && p0 + 16ULL <= L2) {
          if (lane < 16u) {
            *reinterpret_cast<uint4*>(
                bias_e4m3_out + static_cast<uint64_t>(h0 + lane) * L2 + p0) =
                *reinterpret_cast<const uint4*>(so[lane]);
          }
        } else {
          const uint32_t np = (L2 - p0 < 16ULL) ? static_cast<uint32_t>(L2 - p0) : 16u;
          for (uint32_t idx = lane; idx < 16u * np; idx += 32u) {
            const uint32_t hl = idx / np;
            const uint32_t rl = idx - hl * np;
            bias_e4m3_out[static_cast<uint64_t>(h0 + hl) * L2 + p0 + rl] = so[hl][rl];
          }
        }
      }
      __syncwarp();
    }

    if constexpr (!PASS_QUANT) {
      // Reduce across all 8 groups (gid=0..7) sharing the same tid4 = lane & 3u.
#pragma unroll
      for (int o = 16; o >= 4; o >>= 1) {
        am00 = fmaxf(am00, __shfl_xor_sync(0xffffffffu, am00, o));
        am01 = fmaxf(am01, __shfl_xor_sync(0xffffffffu, am01, o));
        am10 = fmaxf(am10, __shfl_xor_sync(0xffffffffu, am10, o));
        am11 = fmaxf(am11, __shfl_xor_sync(0xffffffffu, am11, o));
      }
      if (gid == 0u) {
        df_atomic_max_nonneg_f32(&smem.s_amax[tid4 * 2u + 0u], am00);
        df_atomic_max_nonneg_f32(&smem.s_amax[tid4 * 2u + 1u], am01);
        df_atomic_max_nonneg_f32(&smem.s_amax[8u + tid4 * 2u + 0u], am10);
        df_atomic_max_nonneg_f32(&smem.s_amax[8u + tid4 * 2u + 1u], am11);
      }
      __syncthreads();
      if (tid < 16u) df_atomic_max_nonneg_f32(&amax_h[h0 + tid], smem.s_amax[tid]);
      __syncthreads();
    } else if (h0 + 16u < H_s) {
      __syncthreads();
    }
  }
#else
  (void)z_in; (void)ln_s; (void)ln_b; (void)w_z; (void)b_z;
  (void)bias_e4m3_out; (void)amax_h; (void)L2; (void)C_z; (void)H_s;
  (void)norm_kind; (void)has_scale; (void)has_offset; (void)eps_z; (void)fast_u16_out;
  (void)kStride;
#endif
}

// Native D=48 (3x16 MMA, BK=48, ZERO 48->64 padding!), B_SUB in {1..5} (default 5 -> 5 warps/CTA).
// Single [H, L, L] pair bias tile loaded ONCE per BK=48 step and shared across all B_SUB samples!
// Static SMEM (B_SUB=5): 49,152 B (BF16 double-buffered bias) or 47,616 B (E4M3 double-buffered bias).
// Both <= 49,152 B => 2 CTAs/SM on sm_120a / sm_89!
template <uint32_t B_SUB, bool IS_E4M3_BIAS>
__global__ void __launch_bounds__(B_SUB * 32u, 2) diff_multisample_apb_attn_d48_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const float* __restrict__ q_b,            // optional [H_s*48] FP32
    const void* __restrict__ pair_bias,       // [H_s, L, L] BF16 or uint8_t E4M3FN
    const float* __restrict__ bias_scales,    // optional [H_s] FP32 (when IS_E4M3_BIAS)
    const uint8_t* __restrict__ seq_mask,     // [L] (nullable)
    const uint8_t* __restrict__ pair_mask_2d, // reserved (sequence-key-only contract)
    bf* __restrict__ out_base,                // [B, L, H_s*48]
    float* __restrict__ lse_out,              // optional [B, H_s, L]
    uint32_t B, uint32_t L, uint32_t H_s,
    uint64_t row_stride, float scale_log2e, bool bias_fast_vec, bool bias_fast_u8) {
  static_assert(B_SUB >= 1u && B_SUB <= 5u, "B_SUB must be in 1..5");
  constexpr uint32_t kNThreads = B_SUB * 32u;
  constexpr uint32_t kBiasBytes = IS_E4M3_BIAS ? (16u * 48u) : (16u * 48u * 2u);

  struct alignas(16) SmemD48 {
    uint8_t sBias[2u][kBiasBytes];       // BF16: 3,072 B | E4M3: 1,536 B (double-buffered)
    uint4 sK[B_SUB][48u * 6u];           // B_SUB * 4,608 B (B_SUB=5: 23,040 B)
    uint4 sV[B_SUB][48u * 6u];           // B_SUB * 4,608 B (B_SUB=5: 23,040 B)
  };
  static_assert(sizeof(SmemD48) <= 49152u, "SmemD48 exceeds 48 KiB (2 CTAs/SM cliff)");
  static_assert(B_SUB != 5u || IS_E4M3_BIAS || sizeof(SmemD48) == kDiffD48SmemBytesB5Bf16,
                "SmemD48 B5 BF16 mismatch");
  static_assert(B_SUB != 5u || !IS_E4M3_BIAS || sizeof(SmemD48) == kDiffD48SmemBytesB5E4m3,
                "SmemD48 B5 E4M3 mismatch");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemD48 smem;
  (void)pair_mask_2d;

  const uint32_t q0 = blockIdx.x * kDiffD48Bq;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * B_SUB;
  if (q0 >= L || h >= H_s || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t b = b_grp0 + wid;
  const bool b_active = (b < B);

  const uint32_t h_off = h * 48u;
  const uint32_t HD = H_s * 48u;
  const uint32_t n_kt = (L + kDiffD48Bk - 1u) / kDiffD48Bk;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t b_elem_off = static_cast<uint64_t>(b_active ? b : 0u) * L * row_stride;
  const bf* qb = q_base + b_elem_off;
  const bf* kb = k_base + b_elem_off;
  const bf* vb = v_base + b_elem_off;
  const float bias_scale_log2e = (IS_E4M3_BIAS && bias_scales) ? (bias_scales[h] * kDfLog2e) : kDfLog2e;

  // Stage Q[16, 48] (+ optional FP32 q_b) into idle sV[wid], load into registers q_frag[3][4].
  if (b_active) {
    df_load_q_16x48_with_bias(smem.sV[wid], qb, q_b, q0, L, row_stride, h_off, lane);
  }
  // Simultaneously start loading bias tile 0 into sBias[0].
  if constexpr (IS_E4M3_BIAS) {
    const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + static_cast<uint64_t>(h) * L2;
    df_load_bias_e4m3_bx48<16u, kNThreads>(
        smem.sBias[0], bias_h, q0, 0u, L, bias_fast_vec, bias_fast_u8, tid);
  } else {
    const bf* bias_h = static_cast<const bf*>(pair_bias) + static_cast<uint64_t>(h) * L2;
    df_load_bias_bf16_bx48<16u, kNThreads>(
        reinterpret_cast<uint32_t*>(smem.sBias[0]), bias_h, q0, 0u, L, bias_fast_vec, tid);
  }
  df_cp_async_wait<0>();
  __syncthreads();

  uint32_t q_frag[3][4] = {};
  if (b_active) {
    df_ldmatrix_q_16x48(q_frag, smem.sV[wid], lane);
  }
  __syncthreads();

  // Prologue: load K[0] into warp-private sK[wid] (sV[wid] is now free for V[0] prefetch!).
  if (b_active) {
    df_cp_async_tile_d48<48u>(smem.sK[wid], kb, 0u, L, row_stride, h_off, seq_mask, true, lane);
    df_cp_async_commit();
    df_cp_async_wait<0>();
    __syncwarp();
  }

  float o[6][4] = {};
  float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
  uint32_t st = 0u;

  for (uint32_t kt = 0u; kt < n_kt; ++kt) {
    const uint32_t k0 = kt * kDiffD48Bk;
    const uint32_t next_st = st ^ 1u;
    const bool has_next = (kt + 1u < n_kt);

    // Prefetch V[kt] (warp-private, group 1) AND shared sBias[kt+1] (cooperative, group 2)
    // while computing Q@K[kt]^T! FIFO wait<1>() lets sBias[kt+1] keep flying across P@V[kt]!
    if (b_active) {
      df_cp_async_tile_d48<48u>(smem.sV[wid], vb, k0, L, row_stride, h_off, seq_mask, true, lane);
      df_cp_async_commit();
    }
    if (has_next) {
      const uint32_t k_next = k0 + kDiffD48Bk;
      if constexpr (IS_E4M3_BIAS) {
        const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + static_cast<uint64_t>(h) * L2;
        df_load_bias_e4m3_bx48<16u, kNThreads>(
            smem.sBias[next_st], bias_h, q0, k_next, L, bias_fast_vec, bias_fast_u8, tid);
      } else {
        const bf* bias_h = static_cast<const bf*>(pair_bias) + static_cast<uint64_t>(h) * L2;
        df_load_bias_bf16_bx48<16u, kNThreads>(
            reinterpret_cast<uint32_t*>(smem.sBias[next_st]), bias_h, q0, k_next, L, bias_fast_vec, tid);
      }
    }

    uint32_t p_frag[3][4] = {};
    if (b_active) {
      const uint32_t kg_lo = k0 + lane;
      const uint32_t kg_hi = k0 + 32u + lane;
      const bool vk_lo = (kg_lo < L) && (!seq_mask || seq_mask[kg_lo] != 0u);
      const bool vk_hi = (lane < 16u) && (kg_hi < L) && (!seq_mask || seq_mask[kg_hi] != 0u);
      const uint32_t k_valid_lo = __ballot_sync(0xffffffffu, vk_lo);
      const uint32_t k_valid_hi = __ballot_sync(0xffffffffu, vk_hi);

      float s[6][4];
      df_warp_qk_16x48(s, q_frag, smem.sK[wid], lane, scale_log2e);
      df_warp_softmax_16x48<IS_E4M3_BIAS>(
          s, p_frag, o, m0, l0, m1, l1, smem.sBias[st], bias_scale_log2e, 0u,
          k_valid_lo, k_valid_hi, lane);
    }

    // sK[wid]/sV[wid] are strictly warp-private -> wait<1>() + __syncwarp() only (saves 1 CTA barrier/iter!).
    if (has_next && bias_fast_vec) {
      df_cp_async_wait<1>();
    } else {
      df_cp_async_wait<0>();
    }
    if (b_active) __syncwarp();

    if (b_active && has_next) {
      df_cp_async_tile_d48<48u>(
          smem.sK[wid], kb, k0 + kDiffD48Bk, L, row_stride, h_off, seq_mask, true, lane);
      df_cp_async_commit();
    }
    if (b_active) {
      df_warp_pv_16x48(o, p_frag, smem.sV[wid], lane);
    }
    if (has_next) {
      df_cp_async_wait<0>();
      __syncthreads();
      st = next_st;
    }
  }

  // Epilogue: normalize, optional fused sigmoid(G) gate, emit -INFINITY on empty rows (#10).
  if (b_active) {
    const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
    bf* ob = out_base + static_cast<uint64_t>(b) * L * HD;
    float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H_s + h) * L) : nullptr;

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint32_t r0 = q0 + gid;
    const uint32_t r1 = q0 + gid + 8u;

    if (lse_b && tid4 == 0u) {
      if (r0 < L) lse_b[r0] = (l0 > 0.0f) ? (m0 * kDfLn2 + __logf(l0)) : df_neg_inf();
      if (r1 < L) lse_b[r1] = (l1 > 0.0f) ? (m1 * kDfLn2 + __logf(l1)) : df_neg_inf();
    }

#pragma unroll
    for (uint32_t dt = 0u; dt < 6u; ++dt) {
      const uint32_t c0 = dt * 8u + tid4 * 2u;
      const uint32_t d0 = h_off + c0;
      const uint32_t d1 = d0 + 1u;
      if (r0 < L) {
        const uint64_t go = static_cast<uint64_t>(r0) * row_stride;
        const uint64_t oo = static_cast<uint64_t>(r0) * HD;
        const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
        const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
        ob[oo + d0] = df_f32_to_bf16(o[dt][0] * inv0 * g0);
        ob[oo + d1] = df_f32_to_bf16(o[dt][1] * inv0 * g1);
      }
      if (r1 < L) {
        const uint64_t go = static_cast<uint64_t>(r1) * row_stride;
        const uint64_t oo = static_cast<uint64_t>(r1) * HD;
        const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
        const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
        ob[oo + d0] = df_f32_to_bf16(o[dt][2] * inv1 * g0);
        ob[oo + d1] = df_f32_to_bf16(o[dt][3] * inv1 * g1);
      }
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)q_b;
  (void)pair_bias; (void)bias_scales; (void)seq_mask; (void)pair_mask_2d;
  (void)out_base; (void)lse_out; (void)B; (void)L; (void)H_s;
  (void)row_stride; (void)scale_log2e; (void)bias_fast_vec; (void)bias_fast_u8; (void)kNThreads;
#endif
}

// 8-warp small-card variant for sm_120 <114-SM GPUs (#318):
//   BQ=32, BK=48, D=48, B_SUB=4 (2 warps/sample x 4 samples = 8 warps = 256 threads).
//   Static SMEM: 43,008 B (BF16 bias) or 39,936 B (E4M3 bias) <= 49,152 B (2 CTAs/SM = 512 thr/SM).
template <bool IS_E4M3_BIAS>
__global__ void __launch_bounds__(256, 2) diff_multisample_apb_attn_d48_8w_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const float* __restrict__ q_b,
    const void* __restrict__ pair_bias,
    const float* __restrict__ bias_scales,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t L, uint32_t H_s,
    uint64_t row_stride, float scale_log2e, bool bias_fast_vec, bool bias_fast_u8) {
  constexpr uint32_t kBiasBytes = IS_E4M3_BIAS ? (32u * 48u) : (32u * 48u * 2u);
  struct alignas(16) SmemD48_8w {
    uint8_t sBias[2u][kBiasBytes];  // BF16: 6,144 B | E4M3: 3,072 B
    uint4 sK[4u][48u * 6u];         // 18,432 B
    uint4 sV[4u][48u * 6u];         // 18,432 B
  };
  static_assert(sizeof(SmemD48_8w) <= 49152u, "SmemD48_8w exceeds 48 KiB");
  static_assert(IS_E4M3_BIAS || sizeof(SmemD48_8w) == kDiffD48SmemBytes8wBf16,
                "SmemD48_8w BF16 mismatch");
  static_assert(!IS_E4M3_BIAS || sizeof(SmemD48_8w) == kDiffD48SmemBytes8wE4m3,
                "SmemD48_8w E4M3 mismatch");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemD48_8w smem;
  (void)pair_mask_2d;

  const uint32_t q0 = blockIdx.x * 32u;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * 4u;
  if (q0 >= L || h >= H_s || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t s_slot = wid >> 1;      // 0..3
  const uint32_t qm_self = wid & 1u;     // 0..1 (16 Q rows each)
  const uint32_t tid_in_pair = qm_self * 32u + lane;
  const uint32_t b = b_grp0 + s_slot;
  const bool b_active = (b < B);

  const uint32_t h_off = h * 48u;
  const uint32_t HD = H_s * 48u;
  const uint32_t n_kt = (L + kDiffD48Bk - 1u) / kDiffD48Bk;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t b_elem_off = static_cast<uint64_t>(b_active ? b : 0u) * L * row_stride;
  const bf* qb = q_base + b_elem_off;
  const bf* kb = k_base + b_elem_off;
  const bf* vb = v_base + b_elem_off;
  const float bias_scale_log2e = (IS_E4M3_BIAS && bias_scales) ? (bias_scales[h] * kDfLog2e) : kDfLog2e;

  // Each warp stages its own Q[16, 48] into rows [qm_self*16 .. +16) of sV[s_slot].
  if (b_active) {
    df_load_q_16x48_with_bias(
        smem.sV[s_slot] + qm_self * 16u * 6u, qb, q_b, q0 + qm_self * 16u,
        L, row_stride, h_off, lane);
  }
  if constexpr (IS_E4M3_BIAS) {
    const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + static_cast<uint64_t>(h) * L2;
    df_load_bias_e4m3_bx48<32u, 256u>(
        smem.sBias[0], bias_h, q0, 0u, L, bias_fast_vec, bias_fast_u8, tid);
  } else {
    const bf* bias_h = static_cast<const bf*>(pair_bias) + static_cast<uint64_t>(h) * L2;
    df_load_bias_bf16_bx48<32u, 256u>(
        reinterpret_cast<uint32_t*>(smem.sBias[0]), bias_h, q0, 0u, L, bias_fast_vec, tid);
  }
  df_cp_async_wait<0>();
  __syncthreads();

  uint32_t q_frag[3][4] = {};
  if (b_active) {
    df_ldmatrix_q_16x48(q_frag, smem.sV[s_slot] + qm_self * 16u * 6u, lane);
  }
  __syncthreads();

  if (b_active) {
    df_cp_async_tile_d48_2w(smem.sK[s_slot], kb, 0u, L, row_stride, h_off, seq_mask, true, tid_in_pair);
    df_cp_async_commit();
    df_cp_async_wait<0>();
  }
  __syncthreads();

  float o[6][4] = {};
  float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
  uint32_t st = 0u;

  for (uint32_t kt = 0u; kt < n_kt; ++kt) {
    const uint32_t k0 = kt * kDiffD48Bk;
    const uint32_t next_st = st ^ 1u;
    const bool has_next = (kt + 1u < n_kt);

    if (b_active) {
      df_cp_async_tile_d48_2w(
          smem.sV[s_slot], vb, k0, L, row_stride, h_off, seq_mask, true, tid_in_pair);
      df_cp_async_commit();
    }
    if (has_next) {
      const uint32_t k_next = k0 + kDiffD48Bk;
      if constexpr (IS_E4M3_BIAS) {
        const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + static_cast<uint64_t>(h) * L2;
        df_load_bias_e4m3_bx48<32u, 256u>(
            smem.sBias[next_st], bias_h, q0, k_next, L, bias_fast_vec, bias_fast_u8, tid);
      } else {
        const bf* bias_h = static_cast<const bf*>(pair_bias) + static_cast<uint64_t>(h) * L2;
        df_load_bias_bf16_bx48<32u, 256u>(
            reinterpret_cast<uint32_t*>(smem.sBias[next_st]), bias_h, q0, k_next, L, bias_fast_vec, tid);
      }
    }

    uint32_t p_frag[3][4] = {};
    if (b_active) {
      const uint32_t kg_lo = k0 + lane;
      const uint32_t kg_hi = k0 + 32u + lane;
      const bool vk_lo = (kg_lo < L) && (!seq_mask || seq_mask[kg_lo] != 0u);
      const bool vk_hi = (lane < 16u) && (kg_hi < L) && (!seq_mask || seq_mask[kg_hi] != 0u);
      const uint32_t k_valid_lo = __ballot_sync(0xffffffffu, vk_lo);
      const uint32_t k_valid_hi = __ballot_sync(0xffffffffu, vk_hi);

      float s[6][4];
      df_warp_qk_16x48(s, q_frag, smem.sK[s_slot], lane, scale_log2e);
      df_warp_softmax_16x48<IS_E4M3_BIAS>(
          s, p_frag, o, m0, l0, m1, l1, smem.sBias[st], bias_scale_log2e, qm_self * 16u,
          k_valid_lo, k_valid_hi, lane);
    }

    if (has_next && bias_fast_vec) {
      df_cp_async_wait<1>();
    } else {
      df_cp_async_wait<0>();
    }
    __syncthreads();

    if (b_active && has_next) {
      df_cp_async_tile_d48_2w(
          smem.sK[s_slot], kb, k0 + kDiffD48Bk, L, row_stride, h_off, seq_mask, true, tid_in_pair);
      df_cp_async_commit();
    }
    if (b_active) {
      df_warp_pv_16x48(o, p_frag, smem.sV[s_slot], lane);
    }
    if (has_next) {
      df_cp_async_wait<0>();
      __syncthreads();
      st = next_st;
    }
  }

  if (b_active) {
    const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
    bf* ob = out_base + static_cast<uint64_t>(b) * L * HD;
    float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H_s + h) * L) : nullptr;

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint32_t r0 = q0 + qm_self * 16u + gid;
    const uint32_t r1 = r0 + 8u;

    if (lse_b && tid4 == 0u) {
      if (r0 < L) lse_b[r0] = (l0 > 0.0f) ? (m0 * kDfLn2 + __logf(l0)) : df_neg_inf();
      if (r1 < L) lse_b[r1] = (l1 > 0.0f) ? (m1 * kDfLn2 + __logf(l1)) : df_neg_inf();
    }

#pragma unroll
    for (uint32_t dt = 0u; dt < 6u; ++dt) {
      const uint32_t c0 = dt * 8u + tid4 * 2u;
      const uint32_t d0 = h_off + c0;
      const uint32_t d1 = d0 + 1u;
      if (r0 < L) {
        const uint64_t go = static_cast<uint64_t>(r0) * row_stride;
        const uint64_t oo = static_cast<uint64_t>(r0) * HD;
        const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
        const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
        ob[oo + d0] = df_f32_to_bf16(o[dt][0] * inv0 * g0);
        ob[oo + d1] = df_f32_to_bf16(o[dt][1] * inv0 * g1);
      }
      if (r1 < L) {
        const uint64_t go = static_cast<uint64_t>(r1) * row_stride;
        const uint64_t oo = static_cast<uint64_t>(r1) * HD;
        const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
        const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
        ob[oo + d0] = df_f32_to_bf16(o[dt][2] * inv1 * g0);
        ob[oo + d1] = df_f32_to_bf16(o[dt][3] * inv1 * g1);
      }
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)q_b;
  (void)pair_bias; (void)bias_scales; (void)seq_mask; (void)pair_mask_2d;
  (void)out_base; (void)lse_out; (void)B; (void)L; (void)H_s;
  (void)row_stride; (void)scale_log2e; (void)bias_fast_vec; (void)bias_fast_u8;
#endif
}

// ---------------------------------------------------------------------------
// W6-DIFF-FUSION: Dedicated B=1 D=48 kernel (BQ=32, BK=48, 2 warps = 64 thr,
//   100% active warps vs 25% before! 24/21 KiB double-buffered K/V/Bias SMEM,
//   4 CTAs/SM, 192 CTAs at L=384 -> 1 wave, 2x fewer K/V & bias reads,
//   1 barrier per BK=48 iteration!).
// ---------------------------------------------------------------------------
template <bool IS_E4M3_BIAS>
__global__ void __launch_bounds__(64, 4) diff_multisample_apb_attn_d48_b1_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const float* __restrict__ q_b,
    const void* __restrict__ pair_bias,
    const float* __restrict__ bias_scales,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t L, uint32_t H_s,
    uint64_t row_stride, float scale_log2e, bool bias_fast_vec, bool bias_fast_u8) {
  constexpr uint32_t kBiasBytes = IS_E4M3_BIAS ? (32u * 48u) : (32u * 48u * 2u);
  struct alignas(16) SmemD48B1 {
    uint8_t sBias[2u][kBiasBytes];  // BF16: 6,144 B | E4M3: 3,072 B
    uint4 sK[2u][48u * 6u];         // 9,216 B
    uint4 sV[2u][48u * 6u];         // 9,216 B
  };
  static_assert(sizeof(SmemD48B1) <= 49152u, "SmemD48B1 exceeds 48 KiB");
  static_assert(IS_E4M3_BIAS || sizeof(SmemD48B1) == kDiffD48SmemBytesB1Bf16,
                "SmemD48B1 BF16 mismatch");
  static_assert(!IS_E4M3_BIAS || sizeof(SmemD48B1) == kDiffD48SmemBytesB1E4m3,
                "SmemD48B1 E4M3 mismatch");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemD48B1 smem;
  (void)pair_mask_2d;

  const uint32_t q0 = blockIdx.x * 32u;
  const uint32_t h = blockIdx.y;
  const uint32_t b = blockIdx.z;
  if (q0 >= L || h >= H_s || b >= B) return;

  const uint32_t tid = threadIdx.x;  // 0..63
  const uint32_t wid = tid >> 5;     // 0..1 (16 Q rows each)
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;

  const uint32_t h_off = h * 48u;
  const uint32_t HD = H_s * 48u;
  const uint32_t n_kt = (L + kDiffD48Bk - 1u) / kDiffD48Bk;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t b_elem_off = static_cast<uint64_t>(b) * L * row_stride;
  const bf* qb = q_base + b_elem_off;
  const bf* kb = k_base + b_elem_off;
  const bf* vb = v_base + b_elem_off;
  const float bias_scale_log2e = (IS_E4M3_BIAS && bias_scales) ? (bias_scales[h] * kDfLog2e) : kDfLog2e;

  // Stage Q[32, 48] into idle sV[0] (16 rows/warp), load bias[0] in parallel.
  df_load_q_16x48_with_bias(
      smem.sV[0] + wid * 16u * 6u, qb, q_b, q0 + wid * 16u, L, row_stride, h_off, lane);
  if constexpr (IS_E4M3_BIAS) {
    const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + static_cast<uint64_t>(h) * L2;
    df_load_bias_e4m3_bx48<32u, 64u>(
        smem.sBias[0], bias_h, q0, 0u, L, bias_fast_vec, bias_fast_u8, tid);
  } else {
    const bf* bias_h = static_cast<const bf*>(pair_bias) + static_cast<uint64_t>(h) * L2;
    df_load_bias_bf16_bx48<32u, 64u>(
        reinterpret_cast<uint32_t*>(smem.sBias[0]), bias_h, q0, 0u, L, bias_fast_vec, tid);
  }
  df_cp_async_wait<0>();
  __syncthreads();

  uint32_t q_frag[3][4];
  df_ldmatrix_q_16x48(q_frag, smem.sV[0] + wid * 16u * 6u, lane);
  __syncthreads();

  // Prologue: load K[0] and V[0] into stage 0 (both warps cooperate!).
  df_cp_async_tile_d48_2w_rows<48u>(smem.sK[0], kb, 0u, L, row_stride, h_off, seq_mask, true, tid);
  df_cp_async_tile_d48_2w_rows<48u>(smem.sV[0], vb, 0u, L, row_stride, h_off, seq_mask, true, tid);
  df_cp_async_commit();
  df_cp_async_wait<0>();
  __syncthreads();

  float o[6][4] = {};
  float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
  uint32_t st = 0u;

  for (uint32_t kt = 0u; kt < n_kt; ++kt) {
    const uint32_t k0 = kt * kDiffD48Bk;
    const uint32_t next_st = st ^ 1u;
    const bool has_next = (kt + 1u < n_kt);

    if (has_next) {
      const uint32_t k_next = k0 + kDiffD48Bk;
      df_cp_async_tile_d48_2w_rows<48u>(smem.sK[next_st], kb, k_next, L, row_stride, h_off, seq_mask, true, tid);
      df_cp_async_tile_d48_2w_rows<48u>(smem.sV[next_st], vb, k_next, L, row_stride, h_off, seq_mask, true, tid);
      df_cp_async_commit();
      if constexpr (IS_E4M3_BIAS) {
        const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + static_cast<uint64_t>(h) * L2;
        df_load_bias_e4m3_bx48<32u, 64u>(
            smem.sBias[next_st], bias_h, q0, k_next, L, bias_fast_vec, bias_fast_u8, tid);
      } else {
        const bf* bias_h = static_cast<const bf*>(pair_bias) + static_cast<uint64_t>(h) * L2;
        df_load_bias_bf16_bx48<32u, 64u>(
            reinterpret_cast<uint32_t*>(smem.sBias[next_st]), bias_h, q0, k_next, L, bias_fast_vec, tid);
      }
    }

    const uint32_t kg_lo = k0 + lane;
    const uint32_t kg_hi = k0 + 32u + lane;
    const bool vk_lo = (kg_lo < L) && (!seq_mask || seq_mask[kg_lo] != 0u);
    const bool vk_hi = (lane < 16u) && (kg_hi < L) && (!seq_mask || seq_mask[kg_hi] != 0u);
    const uint32_t k_valid_lo = __ballot_sync(0xffffffffu, vk_lo);
    const uint32_t k_valid_hi = __ballot_sync(0xffffffffu, vk_hi);

    float s[6][4];
    uint32_t p_frag[3][4];
    df_warp_qk_16x48(s, q_frag, smem.sK[st], lane, scale_log2e);
    df_warp_softmax_16x48<IS_E4M3_BIAS>(
        s, p_frag, o, m0, l0, m1, l1, smem.sBias[st], bias_scale_log2e, wid * 16u,
        k_valid_lo, k_valid_hi, lane);
    df_warp_pv_16x48(o, p_frag, smem.sV[st], lane);

    if (has_next) {
      df_cp_async_wait<0>();
      __syncthreads();
      st = next_st;
    }
  }

  const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
  bf* ob = out_base + static_cast<uint64_t>(b) * L * HD;
  float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H_s + h) * L) : nullptr;
  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const uint32_t r0 = q0 + wid * 16u + gid;
  const uint32_t r1 = r0 + 8u;
  if (lse_b && tid4 == 0u) {
    if (r0 < L) lse_b[r0] = (l0 > 0.0f) ? (m0 * kDfLn2 + __logf(l0)) : df_neg_inf();
    if (r1 < L) lse_b[r1] = (l1 > 0.0f) ? (m1 * kDfLn2 + __logf(l1)) : df_neg_inf();
  }
#pragma unroll
  for (uint32_t dt = 0u; dt < 6u; ++dt) {
    const uint32_t c0 = dt * 8u + tid4 * 2u;
    const uint32_t d0 = h_off + c0;
    const uint32_t d1 = d0 + 1u;
    if (r0 < L) {
      const uint64_t go = static_cast<uint64_t>(r0) * row_stride;
      const uint64_t oo = static_cast<uint64_t>(r0) * HD;
      const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
      const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
      ob[oo + d0] = df_f32_to_bf16(o[dt][0] * inv0 * g0);
      ob[oo + d1] = df_f32_to_bf16(o[dt][1] * inv0 * g1);
    }
    if (r1 < L) {
      const uint64_t go = static_cast<uint64_t>(r1) * row_stride;
      const uint64_t oo = static_cast<uint64_t>(r1) * HD;
      const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
      const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
      ob[oo + d0] = df_f32_to_bf16(o[dt][2] * inv1 * g0);
      ob[oo + d1] = df_f32_to_bf16(o[dt][3] * inv1 * g1);
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)q_b;
  (void)pair_bias; (void)bias_scales; (void)seq_mask; (void)pair_mask_2d;
  (void)out_base; (void)lse_out; (void)B; (void)L; (void)H_s;
  (void)row_stride; (void)scale_log2e; (void)bias_fast_vec; (void)bias_fast_u8;
#endif
}

// ---------------------------------------------------------------------------
// W6-DIFF-FUSION: B=5 BQ=32 BK=32 D=48 10-warp kernel (2 warps/sample x 5 samples = 320 thr).
//   - Cuts K/V global loads by 2x vs BQ=16 and eliminates the 384 > 376 wave cliff at L=384, B=5!
//   - Static SMEM: 34,816 B (BF16) / 32,768 B (E4M3) <= 49,152 B (2 CTAs/SM = 640 thr/SM!).
//   - FIFO wait<1>() overlaps sBias[next_st] with P@V[kt]; 8B uint2 E4M3 bias loads for L%16==8!
// ---------------------------------------------------------------------------
template <bool IS_E4M3_BIAS>
__global__ void __launch_bounds__(320, 2) diff_multisample_apb_attn_d48_bq32_b5_10w_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const float* __restrict__ q_b,
    const void* __restrict__ pair_bias,
    const float* __restrict__ bias_scales,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t L, uint32_t H_s,
    uint64_t row_stride, float scale_log2e, bool bias_fast_vec, bool bias_fast_u8) {
  constexpr uint32_t kBiasBytes = IS_E4M3_BIAS ? (32u * 32u) : (32u * 32u * 2u);
  struct alignas(16) SmemD48_10w {
    uint8_t sBias[2u][kBiasBytes];  // BF16: 4,096 B | E4M3: 2,048 B
    uint4 sK[5u][32u * 6u];         // 15,360 B
    uint4 sV[5u][32u * 6u];         // 15,360 B
  };
  static_assert(sizeof(SmemD48_10w) <= 49152u, "SmemD48_10w exceeds 48 KiB");
  static_assert(IS_E4M3_BIAS || sizeof(SmemD48_10w) == kDiffD48SmemBytesBq32B5Bf16,
                "SmemD48_10w BF16 mismatch");
  static_assert(!IS_E4M3_BIAS || sizeof(SmemD48_10w) == kDiffD48SmemBytesBq32B5E4m3,
                "SmemD48_10w E4M3 mismatch");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemD48_10w smem;
  (void)pair_mask_2d;

  const uint32_t q0 = blockIdx.x * 32u;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * 5u;
  if (q0 >= L || h >= H_s || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;       // 0..319
  const uint32_t wid = tid >> 5;          // 0..9
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t s_slot = wid >> 1;       // 0..4
  const uint32_t qm_self = wid & 1u;      // 0..1 (16 Q rows each)
  const uint32_t tid_in_pair = qm_self * 32u + lane;
  const uint32_t b = b_grp0 + s_slot;
  const bool b_active = (b < B);

  const uint32_t h_off = h * 48u;
  const uint32_t HD = H_s * 48u;
  const uint32_t n_kt = (L + 31u) >> 5;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t b_elem_off = static_cast<uint64_t>(b_active ? b : 0u) * L * row_stride;
  const bf* qb = q_base + b_elem_off;
  const bf* kb = k_base + b_elem_off;
  const bf* vb = v_base + b_elem_off;
  const float bias_scale_log2e = (IS_E4M3_BIAS && bias_scales) ? (bias_scales[h] * kDfLog2e) : kDfLog2e;

  if (b_active) {
    df_load_q_16x48_with_bias(
        smem.sV[s_slot] + qm_self * 16u * 6u, qb, q_b, q0 + qm_self * 16u,
        L, row_stride, h_off, lane);
  }
  if constexpr (IS_E4M3_BIAS) {
    const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + static_cast<uint64_t>(h) * L2;
    df_load_bias_e4m3_bx32<32u, 320u>(
        smem.sBias[0], bias_h, q0, 0u, L, bias_fast_vec, bias_fast_u8, tid);
  } else {
    const bf* bias_h = static_cast<const bf*>(pair_bias) + static_cast<uint64_t>(h) * L2;
    df_load_bias_bf16_bx32<32u, 320u>(
        reinterpret_cast<uint32_t*>(smem.sBias[0]), bias_h, q0, 0u, L, bias_fast_vec, tid);
  }
  df_cp_async_wait<0>();
  __syncthreads();

  uint32_t q_frag[3][4] = {};
  if (b_active) {
    df_ldmatrix_q_16x48(q_frag, smem.sV[s_slot] + qm_self * 16u * 6u, lane);
  }
  __syncthreads();

  if (b_active) {
    df_cp_async_tile_d48_2w_rows<32u>(
        smem.sK[s_slot], kb, 0u, L, row_stride, h_off, seq_mask, true, tid_in_pair);
    df_cp_async_commit();
    df_cp_async_wait<0>();
  }
  __syncthreads();

  float o[6][4] = {};
  float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
  uint32_t st = 0u;

  for (uint32_t kt = 0u; kt < n_kt; ++kt) {
    const uint32_t k0 = kt << 5;
    const uint32_t next_st = st ^ 1u;
    const bool has_next = (kt + 1u < n_kt);

    if (b_active) {
      df_cp_async_tile_d48_2w_rows<32u>(
          smem.sV[s_slot], vb, k0, L, row_stride, h_off, seq_mask, true, tid_in_pair);
      df_cp_async_commit();
    }
    if (has_next) {
      const uint32_t k_next = k0 + 32u;
      if constexpr (IS_E4M3_BIAS) {
        const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + static_cast<uint64_t>(h) * L2;
        df_load_bias_e4m3_bx32<32u, 320u>(
            smem.sBias[next_st], bias_h, q0, k_next, L, bias_fast_vec, bias_fast_u8, tid);
      } else {
        const bf* bias_h = static_cast<const bf*>(pair_bias) + static_cast<uint64_t>(h) * L2;
        df_load_bias_bf16_bx32<32u, 320u>(
            reinterpret_cast<uint32_t*>(smem.sBias[next_st]), bias_h, q0, k_next, L, bias_fast_vec, tid);
      }
    }

    uint32_t p_frag[2][4] = {};
    if (b_active) {
      const uint32_t kg = k0 + lane;
      const bool vk = (kg < L) && (!seq_mask || seq_mask[kg] != 0u);
      const uint32_t k_valid_bits = __ballot_sync(0xffffffffu, vk);

      float s[4][4];
      df_warp_qk_16x32_d48(s, q_frag, smem.sK[s_slot], lane, scale_log2e);
      df_warp_softmax_16x32_d48<IS_E4M3_BIAS>(
          s, p_frag, o, m0, l0, m1, l1, smem.sBias[st], bias_scale_log2e, qm_self * 16u,
          k_valid_bits, lane);
    }

    if (has_next && bias_fast_vec) {
      df_cp_async_wait<1>();
    } else {
      df_cp_async_wait<0>();
    }
    __syncthreads();

    if (b_active && has_next) {
      df_cp_async_tile_d48_2w_rows<32u>(
          smem.sK[s_slot], kb, k0 + 32u, L, row_stride, h_off, seq_mask, true, tid_in_pair);
      df_cp_async_commit();
    }
    if (b_active) {
      df_warp_pv_16x32_d48(o, p_frag, smem.sV[s_slot], lane);
    }
    if (has_next) {
      df_cp_async_wait<0>();
      __syncthreads();
      st = next_st;
    }
  }

  if (b_active) {
    const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
    bf* ob = out_base + static_cast<uint64_t>(b) * L * HD;
    float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H_s + h) * L) : nullptr;
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint32_t r0 = q0 + qm_self * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    if (lse_b && tid4 == 0u) {
      if (r0 < L) lse_b[r0] = (l0 > 0.0f) ? (m0 * kDfLn2 + __logf(l0)) : df_neg_inf();
      if (r1 < L) lse_b[r1] = (l1 > 0.0f) ? (m1 * kDfLn2 + __logf(l1)) : df_neg_inf();
    }
#pragma unroll
    for (uint32_t dt = 0u; dt < 6u; ++dt) {
      const uint32_t c0 = dt * 8u + tid4 * 2u;
      const uint32_t d0 = h_off + c0;
      const uint32_t d1 = d0 + 1u;
      if (r0 < L) {
        const uint64_t go = static_cast<uint64_t>(r0) * row_stride;
        const uint64_t oo = static_cast<uint64_t>(r0) * HD;
        const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
        const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
        ob[oo + d0] = df_f32_to_bf16(o[dt][0] * inv0 * g0);
        ob[oo + d1] = df_f32_to_bf16(o[dt][1] * inv0 * g1);
      }
      if (r1 < L) {
        const uint64_t go = static_cast<uint64_t>(r1) * row_stride;
        const uint64_t oo = static_cast<uint64_t>(r1) * HD;
        const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
        const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
        ob[oo + d0] = df_f32_to_bf16(o[dt][2] * inv1 * g0);
        ob[oo + d1] = df_f32_to_bf16(o[dt][3] * inv1 * g1);
      }
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)q_b;
  (void)pair_bias; (void)bias_scales; (void)seq_mask; (void)pair_mask_2d;
  (void)out_base; (void)lse_out; (void)B; (void)L; (void)H_s;
  (void)row_stride; (void)scale_log2e; (void)bias_fast_vec; (void)bias_fast_u8;
#endif
}

// ---------------------------------------------------------------------------
// W7-E: 2-Stage cp.async Double-Buffered BQ=32, BK=32, D=48, B=5, 10-Warp Kernel
//   - Targets long-L (L > 512, B >= 5; benchmarkable across L >= 400) where BQ=16
//     re-reads K/V 2x as often (88x vs 44x at L=1400) and single-buffered bq32_b5_10w
//     pays 2 __syncthreads()/tile + non-overlapped K/V waits.
//   - Dynamic SMEM: sBias[2][32x32] + sK[2][5][32x48] + sV[2][5][32x48]
//     = 65,536 B (BF16) / 63,488 B (E4M3) -> 1 CTA/SM sm_86/89/120a,
//     2 CTAs/SM sm_80, 3 CTAs/SM sm_90a.
//   - EXACTLY 1 __syncthreads() per BK=32 tile; K[kt+1]+V[kt+1]+Bias[kt+1] fully
//     overlap Q@K[kt]^T + softmax + P@V[kt]; __launch_bounds__(320, 1) -> 0 B spills.
//   - Supports BOTH BF16 and pre-quantized E4M3FN pair_bias (+ optional q_b, seq_mask, g).
// ---------------------------------------------------------------------------
template <bool IS_E4M3_BIAS>
struct alignas(16) SmemD48Bq32B5Db {
  static constexpr uint32_t kBiasBytes = IS_E4M3_BIAS ? (32u * 32u) : (32u * 32u * 2u);
  uint8_t sBias[2u][kBiasBytes];      // BF16: 4,096 B | E4M3: 2,048 B
  uint4 sK[2u][5u][32u * 6u];         // 30,720 B (double-buffered K)
  uint4 sV[2u][5u][32u * 6u];         // 30,720 B (double-buffered V)
};
static_assert(sizeof(SmemD48Bq32B5Db<false>) == kDiffD48SmemBytesBq32B5DbBf16,
              "SmemD48Bq32B5Db BF16 mismatch");
static_assert(sizeof(SmemD48Bq32B5Db<true>) == kDiffD48SmemBytesBq32B5DbE4m3,
              "SmemD48Bq32B5Db E4M3 mismatch");

template <bool IS_E4M3_BIAS, bool HAS_SEQ_MASK = true>
__global__ void __launch_bounds__(320, 1) diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const float* __restrict__ q_b,
    const void* __restrict__ pair_bias,
    const float* __restrict__ bias_scales,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t L, uint32_t H_s,
    uint64_t row_stride, float scale_log2e, bool bias_fast_vec, bool bias_fast_u8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  extern __shared__ uint4 df_raw_smem[];
  auto* smem = reinterpret_cast<SmemD48Bq32B5Db<IS_E4M3_BIAS>*>(df_raw_smem);
  (void)pair_mask_2d;

  const uint32_t q0 = blockIdx.x * 32u;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * 5u;
  if (q0 >= L || h >= H_s || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;       // 0..319
  const uint32_t wid = tid >> 5;          // 0..9
  const uint32_t lane = tid & 31u;
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t s_slot = wid >> 1;       // 0..4
  const uint32_t qm_self = wid & 1u;      // 0..1 (16 Q rows each)
  const uint32_t tid_in_pair = qm_self * 32u + lane;
  const uint32_t b = b_grp0 + s_slot;
  const bool b_active = (b < B);

  const uint32_t h_off = h * 48u;
  const uint32_t HD = H_s * 48u;
  const uint32_t n_kt = (L + 31u) >> 5;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t b_elem_off = static_cast<uint64_t>(b_active ? b : 0u) * L * row_stride;
  const bf* qb = q_base + b_elem_off;
  const bf* kb = k_base + b_elem_off;
  const bf* vb = v_base + b_elem_off;
  const uint64_t bias_h_off = static_cast<uint64_t>(h) * L2;
  const float bias_scale_log2e = (IS_E4M3_BIAS && bias_scales) ? (bias_scales[h] * kDfLog2e) : kDfLog2e;

  // Stage Q[32, 48] (+ optional FP32 q_b) into idle sV[0][s_slot] concurrently with sBias[0].
  if (b_active) {
    df_load_q_16x48_with_bias(
        smem->sV[0][s_slot] + qm_self * 16u * 6u, qb, q_b, q0 + qm_self * 16u,
        L, row_stride, h_off, lane);
  }
  if constexpr (IS_E4M3_BIAS) {
    const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + bias_h_off;
    df_load_bias_e4m3_bx32<32u, 320u>(
        smem->sBias[0], bias_h, q0, 0u, L, bias_fast_vec, bias_fast_u8, tid);
  } else {
    const bf* bias_h = static_cast<const bf*>(pair_bias) + bias_h_off;
    df_load_bias_bf16_bx32<32u, 320u>(
        reinterpret_cast<uint32_t*>(smem->sBias[0]), bias_h, q0, 0u, L, bias_fast_vec, tid);
  }
  df_cp_async_wait<0>();
  __syncthreads();

  uint32_t q_frag[3][4] = {};
  if (b_active) {
    df_ldmatrix_q_16x48(q_frag, smem->sV[0][s_slot] + qm_self * 16u * 6u, lane);
  }
  __syncthreads();

  // Prologue: populate stage 0 with K[0] and V[0] (sBias[0] is already resident).
  const uint8_t* eff_seq_mask = HAS_SEQ_MASK ? seq_mask : nullptr;
  if constexpr (!HAS_SEQ_MASK) {
    (void)seq_mask;
  }
  if (b_active) {
    df_cp_async_tile_d48_2w_rows<32u>(
        smem->sK[0][s_slot], kb, 0u, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
    df_cp_async_tile_d48_2w_rows<32u>(
        smem->sV[0][s_slot], vb, 0u, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
    df_cp_async_commit();
    df_cp_async_wait<0>();
  }
  __syncthreads();

  float o[6][4] = {};
  float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
  uint32_t st = 0u;
  const uint32_t full_kt = L >> 5;
  if constexpr (HAS_SEQ_MASK) {
    (void)full_kt;
  }

  for (uint32_t kt = 0u; kt < n_kt; ++kt) {
    const uint32_t k0 = kt << 5;
    const uint32_t next_st = st ^ 1u;
    const bool has_next = (kt + 1u < n_kt);

    // Issue FULL next-stage prefetch (K[kt+1], V[kt+1], Bias[kt+1]) before compute so all
    // HBM latency overlaps Q@K[kt]^T + online softmax + P@V[kt] with only 1 barrier/tile!
    if (has_next) {
      const uint32_t k_next = k0 + 32u;
      if (b_active) {
        df_cp_async_tile_d48_2w_rows<32u>(
            smem->sK[next_st][s_slot], kb, k_next, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
        df_cp_async_tile_d48_2w_rows<32u>(
            smem->sV[next_st][s_slot], vb, k_next, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
        df_cp_async_commit();
      }
      if constexpr (IS_E4M3_BIAS) {
        const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + bias_h_off;
        df_load_bias_e4m3_bx32<32u, 320u>(
            smem->sBias[next_st], bias_h, q0, k_next, L, bias_fast_vec, bias_fast_u8, tid);
      } else {
        const bf* bias_h = static_cast<const bf*>(pair_bias) + bias_h_off;
        df_load_bias_bf16_bx32<32u, 320u>(
            reinterpret_cast<uint32_t*>(smem->sBias[next_st]), bias_h, q0, k_next, L, bias_fast_vec, tid);
      }
    }

    if (b_active) {
      float s[4][4];
      uint32_t p_frag[2][4] = {};
      df_warp_qk_16x32_d48(s, q_frag, smem->sK[st][s_slot], lane, scale_log2e);
      if constexpr (!HAS_SEQ_MASK) {
        if (kt < full_kt) {
          df_warp_softmax_16x32_d48<IS_E4M3_BIAS, true>(
              s, p_frag, o, m0, l0, m1, l1, smem->sBias[st], bias_scale_log2e, qm_self * 16u,
              0xffffffffu, lane);
        } else {
          const uint32_t k_valid_bits = (1u << (L - k0)) - 1u;
          df_warp_softmax_16x32_d48<IS_E4M3_BIAS, false>(
              s, p_frag, o, m0, l0, m1, l1, smem->sBias[st], bias_scale_log2e, qm_self * 16u,
              k_valid_bits, lane);
        }
      } else {
        const uint32_t kg = k0 + lane;
        const bool vk = (kg < L) && (!seq_mask || seq_mask[kg] != 0u);
        const uint32_t k_valid_bits = __ballot_sync(0xffffffffu, vk);
        df_warp_softmax_16x32_d48<IS_E4M3_BIAS, false>(
            s, p_frag, o, m0, l0, m1, l1, smem->sBias[st], bias_scale_log2e, qm_self * 16u,
            k_valid_bits, lane);
      }
      df_warp_pv_16x32_d48(o, p_frag, smem->sV[st][s_slot], lane);
    }

    if (has_next) {
      df_cp_async_wait<0>();
      __syncthreads();
      st = next_st;
    }
  }

  if (b_active) {
    const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
    bf* ob = out_base + static_cast<uint64_t>(b) * L * HD;
    float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H_s + h) * L) : nullptr;
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint32_t r0 = q0 + qm_self * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    if (lse_b && tid4 == 0u) {
      if (r0 < L) lse_b[r0] = (l0 > 0.0f) ? (m0 * kDfLn2 + __logf(l0)) : df_neg_inf();
      if (r1 < L) lse_b[r1] = (l1 > 0.0f) ? (m1 * kDfLn2 + __logf(l1)) : df_neg_inf();
    }
#pragma unroll
    for (uint32_t dt = 0u; dt < 6u; ++dt) {
      const uint32_t c0 = dt * 8u + tid4 * 2u;
      const uint32_t d0 = h_off + c0;
      const uint32_t d1 = d0 + 1u;
      if (r0 < L) {
        const uint64_t go = static_cast<uint64_t>(r0) * row_stride;
        const uint64_t oo = static_cast<uint64_t>(r0) * HD;
        const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
        const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
        ob[oo + d0] = df_f32_to_bf16(o[dt][0] * inv0 * g0);
        ob[oo + d1] = df_f32_to_bf16(o[dt][1] * inv0 * g1);
      }
      if (r1 < L) {
        const uint64_t go = static_cast<uint64_t>(r1) * row_stride;
        const uint64_t oo = static_cast<uint64_t>(r1) * HD;
        const float g0 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d0])) : 1.0f;
        const float g1 = gb ? df_sigmoid_f32(df_bf16_to_f32(gb[go + d1])) : 1.0f;
        ob[oo + d0] = df_f32_to_bf16(o[dt][2] * inv1 * g0);
        ob[oo + d1] = df_f32_to_bf16(o[dt][3] * inv1 * g1);
      }
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)q_b;
  (void)pair_bias; (void)bias_scales; (void)seq_mask; (void)pair_mask_2d;
  (void)out_base; (void)lse_out; (void)B; (void)L; (void)H_s;
  (void)row_stride; (void)scale_log2e; (void)bias_fast_vec; (void)bias_fast_u8;
#endif
}

template <bool IS_E4M3_BIAS, bool HAS_SEQ_MASK = true>
inline bool df_ensure_d48_bq32_b5_db_smem(cudaStream_t stream) noexcept {
#if defined(__CUDACC__)
  static constexpr int kMaxDevs = 32;
  static std::atomic<bool> ready[kMaxDevs]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return false;
  if (ready[dev].load(std::memory_order_acquire)) return true;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return false;
  }
  const int smem_bytes = static_cast<int>(sizeof(SmemD48Bq32B5Db<IS_E4M3_BIAS>));
  const cudaError_t err = cudaFuncSetAttribute(
      diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<IS_E4M3_BIAS, HAS_SEQ_MASK>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      smem_bytes);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  ready[dev].store(true, std::memory_order_release);
  return true;
#else
  (void)stream;
  return false;
#endif
}

// ---------------------------------------------------------------------------
// W9-C: BQ=64, BK=32, D=48, B_CHUNK=3 Sample-Split Double-Buffered 12-Warp Kernel
//   - For B=5: grid.x = 2 (3 samples + 2 samples), grid.y = ceil(L/64), grid.z = H_s.
//     Putting b_grp on blockIdx.x schedules sibling CTAs for the same (q_tile, h)
//     concurrently so pair_bias[h, q0:q0+64, :] hits L2 cache instead of re-reading HBM!
//   - Cuts K/V HBM/L2 reads by 2x vs BQ=32 (22 vs 44 Q-tiles at L=1400).
//   - Static SMEM: sBias[2][64x32] + sK[2][3][32x48] + sV[2][3][32x48]
//     = 45,056 B (BF16) / 40,960 B (E4M3) <= 49,152 B -> 2 CTAs/SM = 24 warps/SM
//     (20 active warps/SM average at B=5 = 2x W8's 10 warps/SM), ZERO cudaFuncSetAttribute!
//   - EXACTLY 1 __syncthreads() per BK=32 tile; 4 warps/sample issue only 1-2 cp.async
//     per thread for K/V prefetch; __launch_bounds__(384, 2) targets <= 80 regs, 0 spills.
// ---------------------------------------------------------------------------
template <bool IS_E4M3_BIAS>
struct alignas(16) SmemD48Bq64B3Db {
  static constexpr uint32_t kBiasBytes = IS_E4M3_BIAS ? (64u * 32u) : (64u * 32u * 2u);
  uint8_t sBias[2u][kBiasBytes];      // BF16: 8,192 B | E4M3: 4,096 B
  uint4 sK[2u][3u][32u * 6u];         // 18,432 B (double-buffered K, 3 samples)
  uint4 sV[2u][3u][32u * 6u];         // 18,432 B (double-buffered V, 3 samples)
};
static_assert(sizeof(SmemD48Bq64B3Db<false>) == kDiffD48SmemBytesBq64B3DbBf16,
              "SmemD48Bq64B3Db BF16 mismatch");
static_assert(sizeof(SmemD48Bq64B3Db<true>) == kDiffD48SmemBytesBq64B3DbE4m3,
              "SmemD48Bq64B3Db E4M3 mismatch");
static_assert(sizeof(SmemD48Bq64B3Db<false>) <= 49152u,
              "SmemD48Bq64B3Db BF16 exceeds 48 KiB");
static_assert(sizeof(SmemD48Bq64B3Db<true>) <= 49152u,
              "SmemD48Bq64B3Db E4M3 exceeds 48 KiB");

template <bool IS_E4M3_BIAS, bool HAS_SEQ_MASK = true>
__global__ void __launch_bounds__(384, 2) diff_multisample_apb_attn_d48_bq64_split_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const float* __restrict__ q_b,
    const void* __restrict__ pair_bias,
    const float* __restrict__ bias_scales,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t L, uint32_t H_s,
    uint64_t row_stride, float scale_log2e, bool bias_fast_vec, bool bias_fast_u8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ SmemD48Bq64B3Db<IS_E4M3_BIAS> smem;
  (void)pair_mask_2d;

  const uint32_t b_grp0 = blockIdx.x * 3u;
  const uint32_t q0 = blockIdx.y * 64u;
  const uint32_t h = blockIdx.z;
  if (q0 >= L || h >= H_s || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;       // 0..383
  const uint32_t wid = tid >> 5;          // 0..11
  const uint32_t lane = tid & 31u;
  const uint32_t s_slot = wid >> 2;       // 0..2
  const uint32_t qm_self = wid & 3u;      // 0..3 (16 Q rows each)
  const uint32_t tid_in_grp = qm_self * 32u + lane;
  const uint32_t b = b_grp0 + s_slot;
  const bool b_active = (b < B);

  const uint32_t h_off = h * 48u;
  const uint32_t n_kt = (L + 31u) >> 5;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t b_elem_off = static_cast<uint64_t>(b_active ? b : 0u) * L * row_stride;
  const bf* kb = k_base + b_elem_off;
  const bf* vb = v_base + b_elem_off;
  const uint64_t bias_h_off = static_cast<uint64_t>(h) * L2;
  const float bias_scale_log2e = (IS_E4M3_BIAS && bias_scales) ? (bias_scales[h] * kDfLog2e) : kDfLog2e;

  // Stage Q[64, 48] (+ optional FP32 q_b) across sK[0][s_slot] (rows 0..31) and
  // sV[0][s_slot] (rows 32..63) concurrently with sBias[0] (zero extra SMEM!).
  uint4* q_stage = (qm_self < 2u)
                       ? (smem.sK[0][s_slot] + qm_self * 16u * 6u)
                       : (smem.sV[0][s_slot] + (qm_self - 2u) * 16u * 6u);
  if (b_active) {
    df_load_q_16x48_with_bias(
        q_stage, q_base + b_elem_off, q_b, q0 + qm_self * 16u, L, row_stride, h_off, lane);
  }
  if constexpr (IS_E4M3_BIAS) {
    const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + bias_h_off;
    df_load_bias_e4m3_bx32<64u, 384u>(
        smem.sBias[0], bias_h, q0, 0u, L, bias_fast_vec, bias_fast_u8, tid);
  } else {
    const bf* bias_h = static_cast<const bf*>(pair_bias) + bias_h_off;
    df_load_bias_bf16_bx32<64u, 384u>(
        reinterpret_cast<uint32_t*>(smem.sBias[0]), bias_h, q0, 0u, L, bias_fast_vec, tid);
  }
  df_cp_async_wait<0>();
  __syncthreads();

  uint32_t q_frag[3][4];
  if (b_active) {
    df_ldmatrix_q_16x48(q_frag, q_stage, lane);
  }
  __syncthreads();

  const uint8_t* eff_seq_mask = HAS_SEQ_MASK ? seq_mask : nullptr;
  if constexpr (!HAS_SEQ_MASK) {
    (void)seq_mask;
  }
  if (b_active) {
    df_cp_async_tile_d48_4w_rows<32u>(
        smem.sK[0][s_slot], kb, 0u, L, row_stride, h_off, eff_seq_mask, true, tid_in_grp);
    df_cp_async_tile_d48_4w_rows<32u>(
        smem.sV[0][s_slot], vb, 0u, L, row_stride, h_off, eff_seq_mask, true, tid_in_grp);
    df_cp_async_commit();
    df_cp_async_wait<0>();
  }
  __syncthreads();

  float o[6][4] = {};
  float m0 = -FLT_MAX, l0 = 0.0f, m1 = -FLT_MAX, l1 = 0.0f;
  uint32_t st = 0u;
  const uint32_t full_kt = L >> 5;
  if constexpr (HAS_SEQ_MASK) {
    (void)full_kt;
  }

  for (uint32_t kt = 0u; kt < n_kt; ++kt) {
    const uint32_t k0 = kt << 5;
    const uint32_t next_st = st ^ 1u;
    const bool has_next = (kt + 1u < n_kt);

    if (has_next) {
      const uint32_t k_next = k0 + 32u;
      if (b_active) {
        df_cp_async_tile_d48_4w_rows<32u>(
            smem.sK[next_st][s_slot], kb, k_next, L, row_stride, h_off, eff_seq_mask, true, tid_in_grp);
        df_cp_async_tile_d48_4w_rows<32u>(
            smem.sV[next_st][s_slot], vb, k_next, L, row_stride, h_off, eff_seq_mask, true, tid_in_grp);
        df_cp_async_commit();
      }
      if constexpr (IS_E4M3_BIAS) {
        const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + bias_h_off;
        df_load_bias_e4m3_bx32<64u, 384u>(
            smem.sBias[next_st], bias_h, q0, k_next, L, bias_fast_vec, bias_fast_u8, tid);
      } else {
        const bf* bias_h = static_cast<const bf*>(pair_bias) + bias_h_off;
        df_load_bias_bf16_bx32<64u, 384u>(
            reinterpret_cast<uint32_t*>(smem.sBias[next_st]), bias_h, q0, k_next, L, bias_fast_vec, tid);
      }
    }

    if (b_active) {
      float s[4][4];
      uint32_t p_frag[2][4];  // Uninitialized: df_warp_softmax_16x32_d48 overwrites all 8 words.
      df_warp_qk_16x32_d48(s, q_frag, smem.sK[st][s_slot], lane, scale_log2e);
      if constexpr (!HAS_SEQ_MASK) {
        if (kt < full_kt) {
          df_warp_softmax_16x32_d48<IS_E4M3_BIAS, true>(
              s, p_frag, o, m0, l0, m1, l1, smem.sBias[st], bias_scale_log2e, qm_self * 16u,
              0xffffffffu, lane);
        } else {
          const uint32_t k_valid_bits = (1u << (L - k0)) - 1u;
          df_warp_softmax_16x32_d48<IS_E4M3_BIAS, false>(
              s, p_frag, o, m0, l0, m1, l1, smem.sBias[st], bias_scale_log2e, qm_self * 16u,
              k_valid_bits, lane);
        }
      } else {
        const uint32_t kg = k0 + lane;
        const bool vk = (kg < L) && (!seq_mask || seq_mask[kg] != 0u);
        const uint32_t k_valid_bits = __ballot_sync(0xffffffffu, vk);
        df_warp_softmax_16x32_d48<IS_E4M3_BIAS, false>(
            s, p_frag, o, m0, l0, m1, l1, smem.sBias[st], bias_scale_log2e, qm_self * 16u,
            k_valid_bits, lane);
      }
      df_warp_pv_16x32_d48(o, p_frag, smem.sV[st][s_slot], lane);
    }

    if (has_next) {
      df_cp_async_wait<0>();
      __syncthreads();
      st = next_st;
    }
  }

  if (b_active) {
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t HD = H_s * 48u;
    const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
    bf* ob = out_base + static_cast<uint64_t>(b) * L * HD;
    float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H_s + h) * L) : nullptr;
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const uint32_t r0 = q0 + qm_self * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    if (lse_b && tid4 == 0u) {
      if (r0 < L) lse_b[r0] = (l0 > 0.0f) ? (m0 * kDfLn2 + __logf(l0)) : df_neg_inf();
      if (r1 < L) lse_b[r1] = (l1 > 0.0f) ? (m1 * kDfLn2 + __logf(l1)) : df_neg_inf();
    }
    const bool ob_u32_ok = ((reinterpret_cast<uintptr_t>(ob) & 3u) == 0u) && ((HD & 1u) == 0u);
    const bool gb_u32_ok = (!gb) || (((reinterpret_cast<uintptr_t>(gb) & 3u) == 0u) && ((row_stride & 1ULL) == 0ULL));
    const uint64_t go0 = static_cast<uint64_t>(r0) * row_stride;
    const uint64_t oo0 = static_cast<uint64_t>(r0) * HD;
    const uint64_t go1 = static_cast<uint64_t>(r1) * row_stride;
    const uint64_t oo1 = static_cast<uint64_t>(r1) * HD;
#pragma unroll
    for (uint32_t dt = 0u; dt < 6u; ++dt) {
      const uint32_t d0 = h_off + dt * 8u + tid4 * 2u;
      if (r0 < L) {
        float g0 = 1.0f, g1 = 1.0f;
        if (gb) {
          if (gb_u32_ok) {
            const uint32_t gv = *reinterpret_cast<const uint32_t*>(gb + go0 + d0);
            g0 = df_sigmoid_f32(df_bf16_lo(gv));
            g1 = df_sigmoid_f32(df_bf16_hi(gv));
          } else {
            g0 = df_sigmoid_f32(df_bf16_to_f32(gb[go0 + d0]));
            g1 = df_sigmoid_f32(df_bf16_to_f32(gb[go0 + d0 + 1u]));
          }
        }
        const float v0 = o[dt][0] * inv0 * g0;
        const float v1 = o[dt][1] * inv0 * g1;
        if (ob_u32_ok) {
          *reinterpret_cast<uint32_t*>(ob + oo0 + d0) = df_pack_bf16x2(v0, v1);
        } else {
          ob[oo0 + d0] = df_f32_to_bf16(v0);
          ob[oo0 + d0 + 1u] = df_f32_to_bf16(v1);
        }
      }
      if (r1 < L) {
        float g0 = 1.0f, g1 = 1.0f;
        if (gb) {
          if (gb_u32_ok) {
            const uint32_t gv = *reinterpret_cast<const uint32_t*>(gb + go1 + d0);
            g0 = df_sigmoid_f32(df_bf16_lo(gv));
            g1 = df_sigmoid_f32(df_bf16_hi(gv));
          } else {
            g0 = df_sigmoid_f32(df_bf16_to_f32(gb[go1 + d0]));
            g1 = df_sigmoid_f32(df_bf16_to_f32(gb[go1 + d0 + 1u]));
          }
        }
        const float v0 = o[dt][2] * inv1 * g0;
        const float v1 = o[dt][3] * inv1 * g1;
        if (ob_u32_ok) {
          *reinterpret_cast<uint32_t*>(ob + oo1 + d0) = df_pack_bf16x2(v0, v1);
        } else {
          ob[oo1 + d0] = df_f32_to_bf16(v0);
          ob[oo1 + d0 + 1u] = df_f32_to_bf16(v1);
        }
      }
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)q_b;
  (void)pair_bias; (void)bias_scales; (void)seq_mask; (void)pair_mask_2d;
  (void)out_base; (void)lse_out; (void)B; (void)L; (void)H_s;
  (void)row_stride; (void)scale_log2e; (void)bias_fast_vec; (void)bias_fast_u8;
#endif
}

// ---------------------------------------------------------------------------
// W9-C Variant 2 (opt-in): BQ=64, BK=32, D=48, B=5, 10-Warp Double-Buffered Kernel
//   - Single CTA covers all 5 samples (1x pair_bias read, 100% active warps, 352 CTAs
//     = 1.87 waves at L=1400, H=16), each warp handles 2x 16x48 Q tiles (32 Q rows)
//     reusing sK/sV twice in registers per BK=32 tile!
//   - Dynamic SMEM: 69,632 B (BF16) / 65,536 B (E4M3) -> 1 CTA/SM, <= 204 regs/thr.
// ---------------------------------------------------------------------------
template <bool IS_E4M3_BIAS>
struct alignas(16) SmemD48Bq64B5Db {
  static constexpr uint32_t kBiasBytes = IS_E4M3_BIAS ? (64u * 32u) : (64u * 32u * 2u);
  uint8_t sBias[2u][kBiasBytes];      // BF16: 8,192 B | E4M3: 4,096 B
  uint4 sK[2u][5u][32u * 6u];         // 30,720 B
  uint4 sV[2u][5u][32u * 6u];         // 30,720 B
};
static_assert(sizeof(SmemD48Bq64B5Db<false>) == kDiffD48SmemBytesBq64B5DbBf16,
              "SmemD48Bq64B5Db BF16 mismatch");
static_assert(sizeof(SmemD48Bq64B5Db<true>) == kDiffD48SmemBytesBq64B5DbE4m3,
              "SmemD48Bq64B5Db E4M3 mismatch");

template <bool IS_E4M3_BIAS, bool HAS_SEQ_MASK = true>
__global__ void __launch_bounds__(320, 1) diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const float* __restrict__ q_b,
    const void* __restrict__ pair_bias,
    const float* __restrict__ bias_scales,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t L, uint32_t H_s,
    uint64_t row_stride, float scale_log2e, bool bias_fast_vec, bool bias_fast_u8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  extern __shared__ uint4 df_raw_smem[];
  auto* smem = reinterpret_cast<SmemD48Bq64B5Db<IS_E4M3_BIAS>*>(df_raw_smem);
  (void)pair_mask_2d;

  const uint32_t q0 = blockIdx.x * 64u;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * 5u;
  if (q0 >= L || h >= H_s || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;       // 0..319
  const uint32_t wid = tid >> 5;          // 0..9
  const uint32_t lane = tid & 31u;
  const uint32_t s_slot = wid >> 1;       // 0..4
  const uint32_t qm_self = wid & 1u;      // 0..1 (owns Q rows [qm_self*16..+16) and [32+qm_self*16..+16))
  const uint32_t tid_in_pair = qm_self * 32u + lane;
  const uint32_t b = b_grp0 + s_slot;
  const bool b_active = (b < B);

  const uint32_t h_off = h * 48u;
  const uint32_t n_kt = (L + 31u) >> 5;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t b_elem_off = static_cast<uint64_t>(b_active ? b : 0u) * L * row_stride;
  const bf* kb = k_base + b_elem_off;
  const bf* vb = v_base + b_elem_off;
  const uint64_t bias_h_off = static_cast<uint64_t>(h) * L2;
  const float bias_scale_log2e = (IS_E4M3_BIAS && bias_scales) ? (bias_scales[h] * kDfLog2e) : kDfLog2e;

  uint4* qs0 = smem->sK[0][s_slot] + qm_self * 16u * 6u;
  uint4* qs1 = smem->sV[0][s_slot] + qm_self * 16u * 6u;
  if (b_active) {
    df_load_q_16x48_with_bias(
        qs0, q_base + b_elem_off, q_b, q0 + qm_self * 16u, L, row_stride, h_off, lane);
    df_load_q_16x48_with_bias(
        qs1, q_base + b_elem_off, q_b, q0 + 32u + qm_self * 16u, L, row_stride, h_off, lane);
  }
  if constexpr (IS_E4M3_BIAS) {
    const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + bias_h_off;
    df_load_bias_e4m3_bx32<64u, 320u>(
        smem->sBias[0], bias_h, q0, 0u, L, bias_fast_vec, bias_fast_u8, tid);
  } else {
    const bf* bias_h = static_cast<const bf*>(pair_bias) + bias_h_off;
    df_load_bias_bf16_bx32<64u, 320u>(
        reinterpret_cast<uint32_t*>(smem->sBias[0]), bias_h, q0, 0u, L, bias_fast_vec, tid);
  }
  df_cp_async_wait<0>();
  __syncthreads();

  uint32_t q_frag[2][3][4];
  if (b_active) {
    df_ldmatrix_q_16x48(q_frag[0], qs0, lane);
    df_ldmatrix_q_16x48(q_frag[1], qs1, lane);
  }
  __syncthreads();

  const uint8_t* eff_seq_mask = HAS_SEQ_MASK ? seq_mask : nullptr;
  if constexpr (!HAS_SEQ_MASK) {
    (void)seq_mask;
  }
  if (b_active) {
    df_cp_async_tile_d48_2w_rows<32u>(
        smem->sK[0][s_slot], kb, 0u, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
    df_cp_async_tile_d48_2w_rows<32u>(
        smem->sV[0][s_slot], vb, 0u, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
    df_cp_async_commit();
    df_cp_async_wait<0>();
  }
  __syncthreads();

  float o[2][6][4] = {};
  float m0[2] = {-FLT_MAX, -FLT_MAX};
  float l0[2] = {0.0f, 0.0f};
  float m1[2] = {-FLT_MAX, -FLT_MAX};
  float l1[2] = {0.0f, 0.0f};
  uint32_t st = 0u;
  const uint32_t full_kt = L >> 5;
  if constexpr (HAS_SEQ_MASK) {
    (void)full_kt;
  }

  for (uint32_t kt = 0u; kt < n_kt; ++kt) {
    const uint32_t k0 = kt << 5;
    const uint32_t next_st = st ^ 1u;
    const bool has_next = (kt + 1u < n_kt);

    if (has_next) {
      const uint32_t k_next = k0 + 32u;
      if (b_active) {
        df_cp_async_tile_d48_2w_rows<32u>(
            smem->sK[next_st][s_slot], kb, k_next, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
        df_cp_async_tile_d48_2w_rows<32u>(
            smem->sV[next_st][s_slot], vb, k_next, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
        df_cp_async_commit();
      }
      if constexpr (IS_E4M3_BIAS) {
        const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + bias_h_off;
        df_load_bias_e4m3_bx32<64u, 320u>(
            smem->sBias[next_st], bias_h, q0, k_next, L, bias_fast_vec, bias_fast_u8, tid);
      } else {
        const bf* bias_h = static_cast<const bf*>(pair_bias) + bias_h_off;
        df_load_bias_bf16_bx32<64u, 320u>(
            reinterpret_cast<uint32_t*>(smem->sBias[next_st]), bias_h, q0, k_next, L, bias_fast_vec, tid);
      }
    }

    if (b_active) {
      uint32_t k_valid_bits = 0xffffffffu;
      bool full_tile = !HAS_SEQ_MASK && (kt < full_kt);
      if constexpr (HAS_SEQ_MASK) {
        const uint32_t kg = k0 + lane;
        const bool vk = (kg < L) && (!seq_mask || seq_mask[kg] != 0u);
        k_valid_bits = __ballot_sync(0xffffffffu, vk);
      } else if (!full_tile) {
        k_valid_bits = (1u << (L - k0)) - 1u;
      }
#pragma unroll
      for (uint32_t qi = 0u; qi < 2u; ++qi) {
        float s[4][4];
        uint32_t p_frag[2][4];
        df_warp_qk_16x32_d48(s, q_frag[qi], smem->sK[st][s_slot], lane, scale_log2e);
        if constexpr (!HAS_SEQ_MASK) {
          if (full_tile) {
            df_warp_softmax_16x32_d48<IS_E4M3_BIAS, true>(
                s, p_frag, o[qi], m0[qi], l0[qi], m1[qi], l1[qi], smem->sBias[st],
                bias_scale_log2e, qi * 32u + qm_self * 16u, 0xffffffffu, lane);
          } else {
            df_warp_softmax_16x32_d48<IS_E4M3_BIAS, false>(
                s, p_frag, o[qi], m0[qi], l0[qi], m1[qi], l1[qi], smem->sBias[st],
                bias_scale_log2e, qi * 32u + qm_self * 16u, k_valid_bits, lane);
          }
        } else {
          df_warp_softmax_16x32_d48<IS_E4M3_BIAS, false>(
              s, p_frag, o[qi], m0[qi], l0[qi], m1[qi], l1[qi], smem->sBias[st],
              bias_scale_log2e, qi * 32u + qm_self * 16u, k_valid_bits, lane);
        }
        df_warp_pv_16x32_d48(o[qi], p_frag, smem->sV[st][s_slot], lane);
      }
    }

    if (has_next) {
      df_cp_async_wait<0>();
      __syncthreads();
      st = next_st;
    }
  }

  if (b_active) {
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t HD = H_s * 48u;
    const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
    bf* ob = out_base + static_cast<uint64_t>(b) * L * HD;
    float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H_s + h) * L) : nullptr;
    const bool ob_u32_ok = ((reinterpret_cast<uintptr_t>(ob) & 3u) == 0u) && ((HD & 1u) == 0u);
    const bool gb_u32_ok = (!gb) || (((reinterpret_cast<uintptr_t>(gb) & 3u) == 0u) && ((row_stride & 1ULL) == 0ULL));
#pragma unroll
    for (uint32_t qi = 0u; qi < 2u; ++qi) {
      const float inv0 = (l0[qi] > 0.0f) ? (1.0f / l0[qi]) : 0.0f;
      const float inv1 = (l1[qi] > 0.0f) ? (1.0f / l1[qi]) : 0.0f;
      const uint32_t r0 = q0 + qi * 32u + qm_self * 16u + gid;
      const uint32_t r1 = r0 + 8u;
      if (lse_b && tid4 == 0u) {
        if (r0 < L) lse_b[r0] = (l0[qi] > 0.0f) ? (m0[qi] * kDfLn2 + __logf(l0[qi])) : df_neg_inf();
        if (r1 < L) lse_b[r1] = (l1[qi] > 0.0f) ? (m1[qi] * kDfLn2 + __logf(l1[qi])) : df_neg_inf();
      }
      const uint64_t go0 = static_cast<uint64_t>(r0) * row_stride;
      const uint64_t oo0 = static_cast<uint64_t>(r0) * HD;
      const uint64_t go1 = static_cast<uint64_t>(r1) * row_stride;
      const uint64_t oo1 = static_cast<uint64_t>(r1) * HD;
#pragma unroll
      for (uint32_t dt = 0u; dt < 6u; ++dt) {
        const uint32_t d0 = h_off + dt * 8u + tid4 * 2u;
        if (r0 < L) {
          float g0 = 1.0f, g1 = 1.0f;
          if (gb) {
            if (gb_u32_ok) {
              const uint32_t gv = *reinterpret_cast<const uint32_t*>(gb + go0 + d0);
              g0 = df_sigmoid_f32(df_bf16_lo(gv));
              g1 = df_sigmoid_f32(df_bf16_hi(gv));
            } else {
              g0 = df_sigmoid_f32(df_bf16_to_f32(gb[go0 + d0]));
              g1 = df_sigmoid_f32(df_bf16_to_f32(gb[go0 + d0 + 1u]));
            }
          }
          const float v0 = o[qi][dt][0] * inv0 * g0;
          const float v1 = o[qi][dt][1] * inv0 * g1;
          if (ob_u32_ok) {
            *reinterpret_cast<uint32_t*>(ob + oo0 + d0) = df_pack_bf16x2(v0, v1);
          } else {
            ob[oo0 + d0] = df_f32_to_bf16(v0);
            ob[oo0 + d0 + 1u] = df_f32_to_bf16(v1);
          }
        }
        if (r1 < L) {
          float g0 = 1.0f, g1 = 1.0f;
          if (gb) {
            if (gb_u32_ok) {
              const uint32_t gv = *reinterpret_cast<const uint32_t*>(gb + go1 + d0);
              g0 = df_sigmoid_f32(df_bf16_lo(gv));
              g1 = df_sigmoid_f32(df_bf16_hi(gv));
            } else {
              g0 = df_sigmoid_f32(df_bf16_to_f32(gb[go1 + d0]));
              g1 = df_sigmoid_f32(df_bf16_to_f32(gb[go1 + d0 + 1u]));
            }
          }
          const float v0 = o[qi][dt][2] * inv1 * g0;
          const float v1 = o[qi][dt][3] * inv1 * g1;
          if (ob_u32_ok) {
            *reinterpret_cast<uint32_t*>(ob + oo1 + d0) = df_pack_bf16x2(v0, v1);
          } else {
            ob[oo1 + d0] = df_f32_to_bf16(v0);
            ob[oo1 + d0 + 1u] = df_f32_to_bf16(v1);
          }
        }
      }
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)q_b;
  (void)pair_bias; (void)bias_scales; (void)seq_mask; (void)pair_mask_2d;
  (void)out_base; (void)lse_out; (void)B; (void)L; (void)H_s;
  (void)row_stride; (void)scale_log2e; (void)bias_fast_vec; (void)bias_fast_u8;
#endif
}

template <bool IS_E4M3_BIAS, bool HAS_SEQ_MASK = true>
inline bool df_ensure_d48_bq64_b5_db_smem(cudaStream_t stream) noexcept {
#if defined(__CUDACC__)
  static constexpr int kMaxDevs = 32;
  static std::atomic<bool> ready[kMaxDevs]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return false;
  if (ready[dev].load(std::memory_order_acquire)) return true;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return false;
  }
  const int smem_bytes = static_cast<int>(sizeof(SmemD48Bq64B5Db<IS_E4M3_BIAS>));
  const cudaError_t err = cudaFuncSetAttribute(
      diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel<IS_E4M3_BIAS, HAS_SEQ_MASK>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      smem_bytes);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  ready[dev].store(true, std::memory_order_release);
  return true;
#else
  (void)stream;
  return false;
#endif
}

// ---------------------------------------------------------------------------
// W10-E: Native D=48 BQ=64, BK=64, B=5, 10-warp Kernel (<= 98 KiB <= 99 KiB)
//   - sK[2] (60 KiB) + sV[1] (30 KiB) + sBiasHalf[2] (8 KiB BF16 / 4 KiB E4M3)
//     = 100,352 B (BF16) / 96,256 B (E4M3), strictly <= 99 KiB (101,376 B)!
//   - Halves K-tiles (44 -> 22 at L=1400), halves softmax rescalings & quad reductions.
//   - Split bias halves (qi=0 rows 0..31, qi=1 rows 32..63) enable full cp.async
//     overlap with ZERO extra barriers (2 __syncthreads() per BK=64 tile).
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint32_t df_bias64_u4_idx(uint32_t row, uint32_t c_u4) {
  return row * 8u + (c_u4 ^ (row & 7u));
}

__device__ __forceinline__ uint32_t df_bias64_u32_idx(uint32_t row, uint32_t c_u32) {
  return row * 32u + (c_u32 ^ ((row & 7u) << 2));
}

template <uint32_t NTHREADS>
__device__ __forceinline__ void df_load_bias_bf16_32x64_nocommit(
    uint32_t* sBias_u32,
    const bf* bias_h,
    uint32_t q0_half,
    uint32_t k0,
    uint32_t L,
    bool fast_u4,
    uint32_t tid) {
  if (fast_u4 && ((k0 & 7u) == 0u)) {
    uint4* sBias_u4 = reinterpret_cast<uint4*>(sBias_u32);
    constexpr uint32_t kTotalU4 = 32u * 8u;  // 256
    for (uint32_t idx = tid; idx < kTotalU4; idx += NTHREADS) {
      const uint32_t r = idx >> 3;
      const uint32_t c_u4 = idx & 7u;
      const uint32_t qr = q0_half + r;
      const uint32_t kc = k0 + c_u4 * 8u;
      const bool valid = (qr < L) && (kc < L);
      const bf* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
      df_cp_async_16b_z(df_smem_u32(&sBias_u4[df_bias64_u4_idx(r, c_u4)]), src, valid);
    }
  } else {
    constexpr uint32_t kTotalU32 = 32u * 32u;  // 1024
    for (uint32_t idx = tid; idx < kTotalU32; idx += NTHREADS) {
      const uint32_t r = idx >> 5;
      const uint32_t c_u32 = idx & 31u;
      const uint32_t qr = q0_half + r;
      const uint32_t k_lo = k0 + c_u32 * 2u;
      const uint32_t k_hi = k_lo + 1u;
      float vlo = 0.0f;
      float vhi = 0.0f;
      if (qr < L) {
        const uint64_t ro = static_cast<uint64_t>(qr) * L;
        if (k_lo < L) vlo = df_bf16_to_f32(bias_h[ro + k_lo]);
        if (k_hi < L) vhi = df_bf16_to_f32(bias_h[ro + k_hi]);
      }
      sBias_u32[df_bias64_u32_idx(r, c_u32)] = df_pack_bf16x2(vlo, vhi);
    }
  }
}

template <uint32_t NTHREADS>
__device__ __forceinline__ void df_load_bias_e4m3_32x64_nocommit(
    uint8_t* sBias_e4,
    const uint8_t* bias_h,
    uint32_t q0_half,
    uint32_t k0,
    uint32_t L,
    bool fast_u16,
    bool fast_u8,
    uint32_t tid) {
  if (fast_u16 && ((k0 & 15u) == 0u)) {
    uint4* dst_u4 = reinterpret_cast<uint4*>(sBias_e4);
    constexpr uint32_t kTotalU4 = 32u * 4u;  // 128
    for (uint32_t idx = tid; idx < kTotalU4; idx += NTHREADS) {
      const uint32_t r = idx >> 2;
      const uint32_t c16 = idx & 3u;
      const uint32_t qr = q0_half + r;
      const uint32_t kc = k0 + c16 * 16u;
      const bool valid = (qr < L) && (kc < L);
      const uint8_t* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
      df_cp_async_16b_z(df_smem_u32(&dst_u4[idx]), src, valid);
    }
  } else if (fast_u8 && ((k0 & 7u) == 0u)) {
    uint2* dst_u2 = reinterpret_cast<uint2*>(sBias_e4);
    constexpr uint32_t kTotalU2 = 32u * 8u;  // 256
    for (uint32_t idx = tid; idx < kTotalU2; idx += NTHREADS) {
      const uint32_t r = idx >> 3;
      const uint32_t c8 = idx & 7u;
      const uint32_t qr = q0_half + r;
      const uint32_t kc = k0 + c8 * 8u;
      const bool valid = (qr < L) && (kc < L);
      const uint8_t* src = valid ? (bias_h + static_cast<uint64_t>(qr) * L + kc) : bias_h;
      df_cp_async_8b_z(df_smem_u32(&dst_u2[idx]), src, valid);
    }
  } else {
    constexpr uint32_t kTotalU8 = 32u * 64u;  // 2048
    for (uint32_t idx = tid; idx < kTotalU8; idx += NTHREADS) {
      const uint32_t r = idx >> 6;
      const uint32_t kc_loc = idx & 63u;
      const uint32_t qr = q0_half + r;
      const uint32_t kc = k0 + kc_loc;
      sBias_e4[idx] = (qr < L && kc < L) ? bias_h[static_cast<uint64_t>(qr) * L + kc] : 0u;
    }
  }
}

template <bool IS_E4M3_BIAS, bool FULL_VALID = false>
__device__ __forceinline__ void df_warp_softmax_16x64_d48(
    float (&s0)[4][4],
    float (&s1)[4][4],
    uint32_t (&p_frag0)[2][4],
    uint32_t (&p_frag1)[2][4],
    float (&o)[6][4],
    float& m0, float& l0,
    float& m1, float& l1,
    const void* sBias_ptr,
    float bias_scale_log2e,
    uint32_t q_row_local0,
    uint32_t k_valid0,
    uint32_t k_valid1,
    uint32_t lane) {
  const uint32_t gid = lane >> 2;
  const uint32_t tid4 = lane & 3u;
  const uint32_t r0 = q_row_local0 + gid;
  const uint32_t r1 = q_row_local0 + gid + 8u;
  if constexpr (FULL_VALID) {
    (void)k_valid0;
    (void)k_valid1;
  }

  auto add_bias_and_max = [&](float (&s)[4][4], uint32_t half_k, uint32_t kv, float& rm0, float& rm1) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float b00 = 0.0f, b01 = 0.0f, b10 = 0.0f, b11 = 0.0f;
      if constexpr (IS_E4M3_BIAS) {
        const uint32_t* be_u32 = static_cast<const uint32_t*>(sBias_ptr);
        const uint32_t w_off = half_k * 8u + static_cast<uint32_t>(nt) * 2u + (tid4 >> 1);
        const uint32_t w0 = be_u32[r0 * 16u + w_off];
        const uint32_t w1 = be_u32[r1 * 16u + w_off];
        const uint16_t p0 = static_cast<uint16_t>((tid4 & 1u) ? (w0 >> 16) : (w0 & 0xFFFFu));
        const uint16_t p1 = static_cast<uint16_t>((tid4 & 1u) ? (w1 >> 16) : (w1 & 0xFFFFu));
        df_e4m3x2_to_f32x2(p0, b00, b01);
        df_e4m3x2_to_f32x2(p1, b10, b11);
        b00 *= bias_scale_log2e;
        b01 *= bias_scale_log2e;
        b10 *= bias_scale_log2e;
        b11 *= bias_scale_log2e;
      } else {
        const uint32_t* bb = static_cast<const uint32_t*>(sBias_ptr);
        const uint32_t c_u32 = half_k * 16u + static_cast<uint32_t>(nt) * 4u + tid4;
        const uint32_t b0_p = bb[df_bias64_u32_idx(r0, c_u32)];
        const uint32_t b1_p = bb[df_bias64_u32_idx(r1, c_u32)];
        b00 = df_bf16_lo(b0_p) * kDfLog2e;
        b01 = df_bf16_hi(b0_p) * kDfLog2e;
        b10 = df_bf16_lo(b1_p) * kDfLog2e;
        b11 = df_bf16_hi(b1_p) * kDfLog2e;
      }
      if constexpr (FULL_VALID) {
        s[nt][0] += b00; s[nt][1] += b01;
        s[nt][2] += b10; s[nt][3] += b11;
      } else {
        const uint32_t kl = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
        const bool v0 = ((kv >> (kl + 0u)) & 1u) != 0u;
        const bool v1 = ((kv >> (kl + 1u)) & 1u) != 0u;
        s[nt][0] = v0 ? (s[nt][0] + b00) : -FLT_MAX;
        s[nt][1] = v1 ? (s[nt][1] + b01) : -FLT_MAX;
        s[nt][2] = v0 ? (s[nt][2] + b10) : -FLT_MAX;
        s[nt][3] = v1 ? (s[nt][3] + b11) : -FLT_MAX;
      }
      rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
      rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
    }
  };

  float rm0 = -FLT_MAX;
  float rm1 = -FLT_MAX;
  add_bias_and_max(s0, 0u, k_valid0, rm0, rm1);
  add_bias_and_max(s1, 1u, k_valid1, rm0, rm1);
  rm0 = df_shfl_max4(rm0);
  rm1 = df_shfl_max4(rm1);

  const float mn0 = fmaxf(m0, rm0);
  const float mn1 = fmaxf(m1, rm1);
  const bool live0 = FULL_VALID ? true : (mn0 > -0.5f * FLT_MAX);
  const bool live1 = FULL_VALID ? true : (mn1 > -0.5f * FLT_MAX);
  const float a0 = (live0 && l0 > 0.0f) ? df_exp2_approx(m0 - mn0) : 0.0f;
  const float a1 = (live1 && l1 > 0.0f) ? df_exp2_approx(m1 - mn1) : 0.0f;
  if (live0) m0 = mn0;
  if (live1) m1 = mn1;

#pragma unroll
  for (int dt = 0; dt < 6; ++dt) {
    o[dt][0] *= a0; o[dt][1] *= a0;
    o[dt][2] *= a1; o[dt][3] *= a1;
  }

  float ls0 = 0.0f;
  float ls1 = 0.0f;
  auto exp_and_pack = [&](float (&s)[4][4], uint32_t (&pf)[2][4], uint32_t kv) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float p0, p1, p2, p3;
      if constexpr (FULL_VALID) {
        p0 = df_exp2_approx(s[nt][0] - m0);
        p1 = df_exp2_approx(s[nt][1] - m0);
        p2 = df_exp2_approx(s[nt][2] - m1);
        p3 = df_exp2_approx(s[nt][3] - m1);
      } else {
        const uint32_t kl = static_cast<uint32_t>(nt) * 8u + tid4 * 2u;
        const bool v0 = ((kv >> (kl + 0u)) & 1u) != 0u;
        const bool v1 = ((kv >> (kl + 1u)) & 1u) != 0u;
        p0 = (live0 && v0) ? df_exp2_approx(s[nt][0] - m0) : 0.0f;
        p1 = (live0 && v1) ? df_exp2_approx(s[nt][1] - m0) : 0.0f;
        p2 = (live1 && v0) ? df_exp2_approx(s[nt][2] - m1) : 0.0f;
        p3 = (live1 && v1) ? df_exp2_approx(s[nt][3] - m1) : 0.0f;
      }
      ls0 += p0 + p1;
      ls1 += p2 + p3;
      s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
    }
#pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
      const int n0 = k16 * 2 + 0;
      const int n1 = k16 * 2 + 1;
      pf[k16][0] = df_pack_bf16x2(s[n0][0], s[n0][1]);
      pf[k16][1] = df_pack_bf16x2(s[n0][2], s[n0][3]);
      pf[k16][2] = df_pack_bf16x2(s[n1][0], s[n1][1]);
      pf[k16][3] = df_pack_bf16x2(s[n1][2], s[n1][3]);
    }
  };
  exp_and_pack(s0, p_frag0, k_valid0);
  exp_and_pack(s1, p_frag1, k_valid1);

  l0 = l0 * a0 + df_shfl_sum4(ls0);
  l1 = l1 * a1 + df_shfl_sum4(ls1);
}
#endif  // __CUDA_ARCH__ >= 800

template <bool IS_E4M3_BIAS>
struct alignas(16) SmemD48Bq64Bk64B5 {
  static constexpr uint32_t kBiasHalfBytes = IS_E4M3_BIAS ? (32u * 64u) : (32u * 64u * 2u);
  uint8_t sBiasHalf[2u][kBiasHalfBytes];  // BF16: 8,192 B | E4M3: 4,096 B
  uint4 sK[2u][5u][64u * 6u];             // 61,440 B
  uint4 sV[5u][64u * 6u];                 // 30,720 B
};
static_assert(sizeof(SmemD48Bq64Bk64B5<false>) == kDiffD48SmemBytesBq64Bk64B5Bf16,
              "SmemD48Bq64Bk64B5 BF16 mismatch");
static_assert(sizeof(SmemD48Bq64Bk64B5<true>) == kDiffD48SmemBytesBq64Bk64B5E4m3,
              "SmemD48Bq64Bk64B5 E4M3 mismatch");
static_assert(sizeof(SmemD48Bq64Bk64B5<false>) <= (99u * 1024u),
              "SmemD48Bq64Bk64B5 BF16 exceeds 99 KiB");
static_assert(sizeof(SmemD48Bq64Bk64B5<true>) <= (99u * 1024u),
              "SmemD48Bq64Bk64B5 E4M3 exceeds 99 KiB");

template <bool IS_E4M3_BIAS, bool HAS_SEQ_MASK = true>
__global__ void __launch_bounds__(320, 1) diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const float* __restrict__ q_b,
    const void* __restrict__ pair_bias,
    const float* __restrict__ bias_scales,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t L, uint32_t H_s,
    uint64_t row_stride, float scale_log2e, bool bias_fast_vec, bool bias_fast_u8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  extern __shared__ uint4 df_raw_smem[];
  auto* smem = reinterpret_cast<SmemD48Bq64Bk64B5<IS_E4M3_BIAS>*>(df_raw_smem);
  (void)pair_mask_2d;

  const uint32_t q0 = blockIdx.x * 64u;
  const uint32_t h = blockIdx.y;
  const uint32_t b_grp0 = blockIdx.z * 5u;
  if (q0 >= L || h >= H_s || b_grp0 >= B) return;

  const uint32_t tid = threadIdx.x;       // 0..319
  const uint32_t wid = tid >> 5;          // 0..9
  const uint32_t lane = tid & 31u;
  const uint32_t s_slot = wid >> 1;       // 0..4
  const uint32_t qm_self = wid & 1u;      // 0..1
  const uint32_t tid_in_pair = qm_self * 32u + lane;
  const uint32_t b = b_grp0 + s_slot;
  const bool b_active = (b < B);

  const uint32_t h_off = h * 48u;
  const uint32_t n_kt = (L + 63u) >> 6;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t b_elem_off = static_cast<uint64_t>(b_active ? b : 0u) * L * row_stride;
  const bf* kb = k_base + b_elem_off;
  const bf* vb = v_base + b_elem_off;
  const uint64_t bias_h_off = static_cast<uint64_t>(h) * L2;
  const float bias_scale_log2e = (IS_E4M3_BIAS && bias_scales) ? (bias_scales[h] * kDfLog2e) : kDfLog2e;

  // Stage Q[0..63] via sK[0] + sV before main loop.
  uint4* qs0 = smem->sK[0][s_slot] + qm_self * 16u * 6u;
  uint4* qs1 = smem->sV[s_slot] + qm_self * 16u * 6u;
  if (b_active) {
    df_load_q_16x48_with_bias(
        qs0, q_base + b_elem_off, q_b, q0 + qm_self * 16u, L, row_stride, h_off, lane);
    df_load_q_16x48_with_bias(
        qs1, q_base + b_elem_off, q_b, q0 + 32u + qm_self * 16u, L, row_stride, h_off, lane);
  }
  df_cp_async_wait<0>();
  __syncthreads();

  uint32_t q_frag[2][3][4];
  if (b_active) {
    df_ldmatrix_q_16x48(q_frag[0], qs0, lane);
    df_ldmatrix_q_16x48(q_frag[1], qs1, lane);
  }
  __syncthreads();

  const uint8_t* eff_seq_mask = HAS_SEQ_MASK ? seq_mask : nullptr;
  if constexpr (!HAS_SEQ_MASK) {
    (void)seq_mask;
  }

  auto load_bias_half = [&](uint32_t half_q, uint32_t k0) {
    if constexpr (IS_E4M3_BIAS) {
      const uint8_t* bias_h = static_cast<const uint8_t*>(pair_bias) + bias_h_off;
      df_load_bias_e4m3_32x64_nocommit<320u>(
          smem->sBiasHalf[half_q], bias_h, q0 + half_q * 32u, k0, L, bias_fast_vec, bias_fast_u8, tid);
    } else {
      const bf* bias_h = static_cast<const bf*>(pair_bias) + bias_h_off;
      df_load_bias_bf16_32x64_nocommit<320u>(
          reinterpret_cast<uint32_t*>(smem->sBiasHalf[half_q]), bias_h, q0 + half_q * 32u, k0, L, bias_fast_vec, tid);
    }
  };

  // Prologue: load K[0] + BiasHalf[0](0), wait + sync, then launch async V(0) + BiasHalf[1](0).
  if (b_active) {
    df_cp_async_tile_d48_2w_rows<64u>(
        smem->sK[0][s_slot], kb, 0u, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
  }
  load_bias_half(0u, 0u);
  df_cp_async_commit();
  df_cp_async_wait<0>();
  __syncthreads();

  if (b_active) {
    df_cp_async_tile_d48_2w_rows<64u>(
        smem->sV[s_slot], vb, 0u, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
  }
  load_bias_half(1u, 0u);
  df_cp_async_commit();

  float o[2][6][4] = {};
  float m0[2] = {-FLT_MAX, -FLT_MAX};
  float l0[2] = {0.0f, 0.0f};
  float m1[2] = {-FLT_MAX, -FLT_MAX};
  float l1[2] = {0.0f, 0.0f};
  uint32_t st = 0u;
  const uint32_t full_kt = L >> 6;
  if constexpr (HAS_SEQ_MASK) {
    (void)full_kt;
  }

  for (uint32_t kt = 0u; kt < n_kt; ++kt) {
    const uint32_t k0 = kt << 6;
    const uint32_t next_st = st ^ 1u;
    const bool has_next = (kt + 1u < n_kt);
    const uint32_t k_next = k0 + 64u;

    // Group in flight entering Phase A: [V+B1(kt)].
    if (has_next) {
      if (b_active) {
        df_cp_async_tile_d48_2w_rows<64u>(
            smem->sK[next_st][s_slot], kb, k_next, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
      }
      df_cp_async_commit();  // Groups: [V+B1(kt), K(kt+1)]
    }

    uint32_t kv0 = 0xffffffffu;
    uint32_t kv1 = 0xffffffffu;
    const bool full_tile = !HAS_SEQ_MASK && (kt < full_kt);
    if (b_active) {
      if constexpr (HAS_SEQ_MASK) {
        const uint32_t kg0 = k0 + lane;
        const uint32_t kg1 = k0 + 32u + lane;
        kv0 = __ballot_sync(0xffffffffu, (kg0 < L) && (!seq_mask || seq_mask[kg0] != 0u));
        kv1 = __ballot_sync(0xffffffffu, (kg1 < L) && (!seq_mask || seq_mask[kg1] != 0u));
      } else if (!full_tile) {
        const uint32_t rem = L - k0;
        kv0 = (rem >= 32u) ? 0xffffffffu : ((1u << rem) - 1u);
        kv1 = (rem > 32u) ? ((1u << (rem - 32u)) - 1u) : 0u;
      }
    }

    uint32_t p_frag0[2][4];
    uint32_t p_frag1[2][4];
    // Phase A: qi=0 QK + 64-wide softmax overlaps V+B1(kt) and K(kt+1)!
    if (b_active) {
      float s0[4][4];
      float s1[4][4];
      df_warp_qk_16x32_d48(s0, q_frag[0], smem->sK[st][s_slot], lane, scale_log2e);
      df_warp_qk_16x32_d48(s1, q_frag[0], smem->sK[st][s_slot] + 32u * 6u, lane, scale_log2e);
      if constexpr (!HAS_SEQ_MASK) {
        if (full_tile) {
          df_warp_softmax_16x64_d48<IS_E4M3_BIAS, true>(
              s0, s1, p_frag0, p_frag1, o[0], m0[0], l0[0], m1[0], l1[0],
              smem->sBiasHalf[0], bias_scale_log2e, qm_self * 16u, 0xffffffffu, 0xffffffffu, lane);
        } else {
          df_warp_softmax_16x64_d48<IS_E4M3_BIAS, false>(
              s0, s1, p_frag0, p_frag1, o[0], m0[0], l0[0], m1[0], l1[0],
              smem->sBiasHalf[0], bias_scale_log2e, qm_self * 16u, kv0, kv1, lane);
        }
      } else {
        df_warp_softmax_16x64_d48<IS_E4M3_BIAS, false>(
            s0, s1, p_frag0, p_frag1, o[0], m0[0], l0[0], m1[0], l1[0],
            smem->sBiasHalf[0], bias_scale_log2e, qm_self * 16u, kv0, kv1, lane);
      }
    }

    // Sync 1: wait for V+B1(kt) while leaving K(kt+1) in flight; B0(kt) is now dead!
    if (has_next) {
      df_cp_async_wait<1>();
    } else {
      df_cp_async_wait<0>();
    }
    __syncthreads();

    // Phase B: issue B0(kt+1) immediately (overlaps qi=0 PV + qi=1 QK+softmax+PV).
    if (has_next) {
      load_bias_half(0u, k_next);
      df_cp_async_commit();  // Groups: [K(kt+1), B0(kt+1)]
    }

    if (b_active) {
      // qi=0 PV across all 64 keys.
      df_warp_pv_16x32_d48(o[0], p_frag0, smem->sV[s_slot], lane);
      df_warp_pv_16x32_d48(o[0], p_frag1, smem->sV[s_slot] + 32u * 6u, lane);

      // qi=1 QK + 64-wide softmax + PV (reuses p_frag0/p_frag1 -> minimal regs!).
      float s0[4][4];
      float s1[4][4];
      df_warp_qk_16x32_d48(s0, q_frag[1], smem->sK[st][s_slot], lane, scale_log2e);
      df_warp_qk_16x32_d48(s1, q_frag[1], smem->sK[st][s_slot] + 32u * 6u, lane, scale_log2e);
      if constexpr (!HAS_SEQ_MASK) {
        if (full_tile) {
          df_warp_softmax_16x64_d48<IS_E4M3_BIAS, true>(
              s0, s1, p_frag0, p_frag1, o[1], m0[1], l0[1], m1[1], l1[1],
              smem->sBiasHalf[1], bias_scale_log2e, qm_self * 16u, 0xffffffffu, 0xffffffffu, lane);
        } else {
          df_warp_softmax_16x64_d48<IS_E4M3_BIAS, false>(
              s0, s1, p_frag0, p_frag1, o[1], m0[1], l0[1], m1[1], l1[1],
              smem->sBiasHalf[1], bias_scale_log2e, qm_self * 16u, kv0, kv1, lane);
        }
      } else {
        df_warp_softmax_16x64_d48<IS_E4M3_BIAS, false>(
            s0, s1, p_frag0, p_frag1, o[1], m0[1], l0[1], m1[1], l1[1],
            smem->sBiasHalf[1], bias_scale_log2e, qm_self * 16u, kv0, kv1, lane);
      }
      df_warp_pv_16x32_d48(o[1], p_frag0, smem->sV[s_slot], lane);
      df_warp_pv_16x32_d48(o[1], p_frag1, smem->sV[s_slot] + 32u * 6u, lane);
    }

    if (has_next) {
      // Sync 2: K(kt+1) + B0(kt+1) ready; sV & B1(kt) now dead!
      df_cp_async_wait<0>();
      __syncthreads();
      if (b_active) {
        df_cp_async_tile_d48_2w_rows<64u>(
            smem->sV[s_slot], vb, k_next, L, row_stride, h_off, eff_seq_mask, true, tid_in_pair);
      }
      load_bias_half(1u, k_next);
      df_cp_async_commit();  // Group: [V+B1(kt+1)]
      st = next_st;
    }
  }

  if (b_active) {
    const uint32_t gid = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t HD = H_s * 48u;
    const bf* gb = g_base ? (g_base + b_elem_off) : nullptr;
    bf* ob = out_base + static_cast<uint64_t>(b) * L * HD;
    float* lse_b = lse_out ? (lse_out + (static_cast<uint64_t>(b) * H_s + h) * L) : nullptr;
    const bool ob_u32_ok = ((reinterpret_cast<uintptr_t>(ob) & 3u) == 0u) && ((HD & 1u) == 0u);
    const bool gb_u32_ok = (!gb) || (((reinterpret_cast<uintptr_t>(gb) & 3u) == 0u) && ((row_stride & 1ULL) == 0ULL));
#pragma unroll
    for (uint32_t qi = 0u; qi < 2u; ++qi) {
      const float inv0 = (l0[qi] > 0.0f) ? (1.0f / l0[qi]) : 0.0f;
      const float inv1 = (l1[qi] > 0.0f) ? (1.0f / l1[qi]) : 0.0f;
      const uint32_t r0 = q0 + qi * 32u + qm_self * 16u + gid;
      const uint32_t r1 = r0 + 8u;
      if (lse_b && tid4 == 0u) {
        if (r0 < L) lse_b[r0] = (l0[qi] > 0.0f) ? (m0[qi] * kDfLn2 + __logf(l0[qi])) : df_neg_inf();
        if (r1 < L) lse_b[r1] = (l1[qi] > 0.0f) ? (m1[qi] * kDfLn2 + __logf(l1[qi])) : df_neg_inf();
      }
      const uint64_t go0 = static_cast<uint64_t>(r0) * row_stride;
      const uint64_t oo0 = static_cast<uint64_t>(r0) * HD;
      const uint64_t go1 = static_cast<uint64_t>(r1) * row_stride;
      const uint64_t oo1 = static_cast<uint64_t>(r1) * HD;
#pragma unroll
      for (uint32_t dt = 0u; dt < 6u; ++dt) {
        const uint32_t d0 = h_off + dt * 8u + tid4 * 2u;
        if (r0 < L) {
          float g0 = 1.0f, g1 = 1.0f;
          if (gb) {
            if (gb_u32_ok) {
              const uint32_t gv = *reinterpret_cast<const uint32_t*>(gb + go0 + d0);
              g0 = df_sigmoid_f32(df_bf16_lo(gv));
              g1 = df_sigmoid_f32(df_bf16_hi(gv));
            } else {
              g0 = df_sigmoid_f32(df_bf16_to_f32(gb[go0 + d0]));
              g1 = df_sigmoid_f32(df_bf16_to_f32(gb[go0 + d0 + 1u]));
            }
          }
          const float v0 = o[qi][dt][0] * inv0 * g0;
          const float v1 = o[qi][dt][1] * inv0 * g1;
          if (ob_u32_ok) {
            *reinterpret_cast<uint32_t*>(ob + oo0 + d0) = df_pack_bf16x2(v0, v1);
          } else {
            ob[oo0 + d0] = df_f32_to_bf16(v0);
            ob[oo0 + d0 + 1u] = df_f32_to_bf16(v1);
          }
        }
        if (r1 < L) {
          float g0 = 1.0f, g1 = 1.0f;
          if (gb) {
            if (gb_u32_ok) {
              const uint32_t gv = *reinterpret_cast<const uint32_t*>(gb + go1 + d0);
              g0 = df_sigmoid_f32(df_bf16_lo(gv));
              g1 = df_sigmoid_f32(df_bf16_hi(gv));
            } else {
              g0 = df_sigmoid_f32(df_bf16_to_f32(gb[go1 + d0]));
              g1 = df_sigmoid_f32(df_bf16_to_f32(gb[go1 + d0 + 1u]));
            }
          }
          const float v0 = o[qi][dt][2] * inv1 * g0;
          const float v1 = o[qi][dt][3] * inv1 * g1;
          if (ob_u32_ok) {
            *reinterpret_cast<uint32_t*>(ob + oo1 + d0) = df_pack_bf16x2(v0, v1);
          } else {
            ob[oo1 + d0] = df_f32_to_bf16(v0);
            ob[oo1 + d0 + 1u] = df_f32_to_bf16(v1);
          }
        }
      }
    }
  }
#else
  (void)q_base; (void)k_base; (void)v_base; (void)g_base; (void)q_b;
  (void)pair_bias; (void)bias_scales; (void)seq_mask; (void)pair_mask_2d;
  (void)out_base; (void)lse_out; (void)B; (void)L; (void)H_s;
  (void)row_stride; (void)scale_log2e; (void)bias_fast_vec; (void)bias_fast_u8;
#endif
}

template <bool IS_E4M3_BIAS, bool HAS_SEQ_MASK = true>
inline bool df_ensure_d48_bq64_bk64_b5_smem(cudaStream_t stream) noexcept {
#if defined(__CUDACC__)
  static constexpr int kMaxDevs = 32;
  static std::atomic<bool> ready[kMaxDevs]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return false;
  if (ready[dev].load(std::memory_order_acquire)) return true;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return false;
  }
  const int smem_bytes = static_cast<int>(sizeof(SmemD48Bq64Bk64B5<IS_E4M3_BIAS>));
  const cudaError_t err = cudaFuncSetAttribute(
      diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel<IS_E4M3_BIAS, HAS_SEQ_MASK>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      smem_bytes);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  ready[dev].store(true, std::memory_order_release);
  return true;
#else
  (void)stream;
  return false;
#endif
}

// Capture-safe cached env selector AFM_DIFF_APB_VARIANT:
//   -1 = unset/auto (bq64_bk64_b5_10w [<=98 KiB] for B==5 && L>=512 when dyn SMEM fits <=99 KiB,
//                    falling back to bq64_b5_db_10w, then bq64_split, else W8)
//    0 = W8 baseline (bq32_b5_db_10w / bq32_b5_10w)
//    1 = W9 bq64_split (B_CHUNK=3, 12 warps, <=44 KiB static SMEM, 2 CTAs/SM)
//    2 = W9 bq64_b5_db_10w (B_CHUNK=5, 10 warps, 64/68 KiB dyn SMEM, 0 B spills)
//    3 = W10 bq64_bk64_b5_10w (B_CHUNK=5, 10 warps, BK=64, 94/98 KiB dyn SMEM <= 99 KiB)
inline int df_apb_variant(cudaStream_t stream) noexcept {
  static std::atomic<int> s_var{-2};
  const int cached = s_var.load(std::memory_order_acquire);
  if (cached != -2) return cached;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    return -1;
  }
  int parsed = -1;
#if AFM_DIFF_HAS_ENV_HELPER
  if (const char* s = ariax_formers::afm_getenv("AFM_DIFF_APB_VARIANT")) {
    if (s[0] == '0' && s[1] == '\0') parsed = 0;
    else if (s[0] == '1' && s[1] == '\0') parsed = 1;
    else if (s[0] == '2' && s[1] == '\0') parsed = 2;
    else if (s[0] == '3' && s[1] == '\0') parsed = 3;
  }
#endif
  s_var.store(parsed, std::memory_order_release);
  return parsed;
}

inline void df_dispatch_d48_bq64_split(
    const bf* q_ptr, const bf* k_ptr, const bf* v_ptr, const bf* g_ptr,
    const float* q_b, const void* pair_bias_in, const float* bias_scales,
    const uint8_t* seq_mask_u8, const uint8_t* pair_mask_2d,
    bf* out_ptr, float* lse_out,
    uint32_t B, uint32_t L, uint32_t H_s, uint64_t row_stride,
    float scale_log2e, bool bias_is_e4m3, bool bias_fast_vec, bool bias_fast_u8,
    cudaStream_t stream) noexcept {
  dim3 grid((B + 2u) / 3u, (L + 63u) / 64u, H_s);
  if (bias_is_e4m3) {
    if (seq_mask_u8) {
      diff_multisample_apb_attn_d48_bq64_split_kernel<true, true><<<grid, 384u, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
          seq_mask_u8, pair_mask_2d, out_ptr, lse_out,
          B, L, H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
    } else {
      diff_multisample_apb_attn_d48_bq64_split_kernel<true, false><<<grid, 384u, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
          nullptr, pair_mask_2d, out_ptr, lse_out,
          B, L, H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
    }
  } else if (seq_mask_u8) {
    diff_multisample_apb_attn_d48_bq64_split_kernel<false, true><<<grid, 384u, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
        seq_mask_u8, pair_mask_2d, out_ptr, lse_out,
        B, L, H_s, row_stride, scale_log2e, bias_fast_vec, false);
  } else {
    diff_multisample_apb_attn_d48_bq64_split_kernel<false, false><<<grid, 384u, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
        nullptr, pair_mask_2d, out_ptr, lse_out,
        B, L, H_s, row_stride, scale_log2e, bias_fast_vec, false);
  }
}

// V2 portable scalar fallback supporting q_b + E4M3FN pair bias + arbitrary D_s <= 64.
__global__ void __launch_bounds__(128) diff_multisample_apb_attn_scalar_v2_kernel(
    const bf* __restrict__ q_base,
    const bf* __restrict__ k_base,
    const bf* __restrict__ v_base,
    const bf* __restrict__ g_base,
    const float* __restrict__ q_b,
    const void* __restrict__ pair_bias,
    const float* __restrict__ bias_scales,
    uint8_t bias_is_e4m3,
    const uint8_t* __restrict__ seq_mask,
    const uint8_t* __restrict__ pair_mask_2d,
    bf* __restrict__ out_base,
    float* __restrict__ lse_out,
    uint32_t B, uint32_t L, uint32_t H_s, uint32_t D_s,
    uint64_t row_stride, float scale) {
  const uint32_t wid = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t qrow = static_cast<uint64_t>(blockIdx.x) * 4ULL + wid;
  const uint64_t total_rows = static_cast<uint64_t>(B) * H_s * L;
  if (qrow >= total_rows) return;

  const uint32_t i = static_cast<uint32_t>(qrow % L);
  const uint64_t bh = qrow / L;
  const uint32_t h = static_cast<uint32_t>(bh % H_s);
  const uint32_t b = static_cast<uint32_t>(bh / H_s);
  const uint32_t HD = H_s * D_s;
  const uint64_t b_off = static_cast<uint64_t>(b) * L * row_stride;
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint32_t h_off = h * D_s;
  (void)pair_mask_2d;

  const bf* qp = q_base + b_off + static_cast<uint64_t>(i) * row_stride + h_off;
  const float q0 = (lane < D_s)
                       ? ((df_bf16_to_f32(qp[lane]) + (q_b ? q_b[h_off + lane] : 0.0f)) * scale)
                       : 0.0f;
  const float q1 = (lane + 32u < D_s)
                       ? ((df_bf16_to_f32(qp[lane + 32u]) + (q_b ? q_b[h_off + lane + 32u] : 0.0f)) * scale)
                       : 0.0f;
  const float bscale = (bias_is_e4m3 && bias_scales) ? bias_scales[h] : 1.0f;
  const uint64_t bias_ro = static_cast<uint64_t>(h) * L2 + static_cast<uint64_t>(i) * L;

  float m = -FLT_MAX;
  float l = 0.0f;
  float a0 = 0.0f;
  float a1 = 0.0f;

  const uint64_t pm_row = static_cast<uint64_t>(i) * L;
  for (uint32_t j = 0u; j < L; ++j) {
    if (seq_mask && seq_mask[j] == 0u) continue;
    if (pair_mask_2d && pair_mask_2d[pm_row + j] == 0u) continue;
    const uint64_t ko = b_off + static_cast<uint64_t>(j) * row_stride + h_off;
    const bf* kp = k_base + ko;
    const bf* vp = v_base + ko;
    float dot = 0.0f;
    if (lane < D_s) dot = fmaf(q0, df_bf16_to_f32(kp[lane]), dot);
    if (lane + 32u < D_s) dot = fmaf(q1, df_bf16_to_f32(kp[lane + 32u]), dot);
    dot = df_warp_sum(dot);
    const float bv = bias_is_e4m3
                         ? (df_e4m3fn_to_f32(static_cast<const uint8_t*>(pair_bias)[bias_ro + j]) * bscale)
                         : df_bf16_to_f32(static_cast<const bf*>(pair_bias)[bias_ro + j]);
    const float sc = dot + bv;
    const float mn = fmaxf(m, sc);
    const float alpha = (l > 0.0f) ? expf(m - mn) : 0.0f;
    const float p = expf(sc - mn);
    l = l * alpha + p;
    a0 = fmaf(p, (lane < D_s) ? df_bf16_to_f32(vp[lane]) : 0.0f, a0 * alpha);
    a1 = fmaf(p, (lane + 32u < D_s) ? df_bf16_to_f32(vp[lane + 32u]) : 0.0f, a1 * alpha);
    m = mn;
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  if (lse_out && lane == 0u) {
    lse_out[qrow] = (l > 0.0f) ? (m + logf(l)) : df_neg_inf();
  }
  bf* op = out_base + (static_cast<uint64_t>(b) * L + i) * HD + h_off;
  const bf* gp = g_base ? (g_base + b_off + static_cast<uint64_t>(i) * row_stride + h_off) : nullptr;
  if (lane < D_s) {
    const float g = gp ? df_sigmoid_f32(df_bf16_to_f32(gp[lane])) : 1.0f;
    op[lane] = df_f32_to_bf16(a0 * inv_l * g);
  }
  if (lane + 32u < D_s) {
    const float g = gp ? df_sigmoid_f32(df_bf16_to_f32(gp[lane + 32u])) : 1.0f;
    op[lane + 32u] = df_f32_to_bf16(a1 * inv_l * g);
  }
}

}  // namespace

// W6B: Gate BQ=32 BK=32 10-warp D=48 kernel strictly to its proven 1-wave sweet spot
// (e.g. L=384 B=5 / B=32 where BQ=16 hits 384>376 cliff). Above L=512 it regresses
// +538..+1,395 ms at L=800..1400 due to 3x CTA barriers & non-overlapped single-buffered K/V.
inline constexpr bool df_use_d48_bq32_b5_10w(uint32_t B, uint32_t L, uint32_t H_s) noexcept {
  const uint32_t bq16_ctas_per_grp = ((L + kDiffD48Bq - 1u) / kDiffD48Bq) * H_s;
  const uint32_t bq32_ctas_per_grp = ((L + 31u) / 32u) * H_s;
  return (B >= 5u) && (L >= 360u && L <= 512u) &&
         (bq16_ctas_per_grp > 376u) && (bq32_ctas_per_grp <= 376u);
}

int32_t pf_diff_precompute_all_biases_launch(
    const PfDiffPrecomputeBiasParams& p,
    const void* z_in,
    const PfDiffBiasBlockWeights* block_weights,
    void* all_pair_bias_out,
    cudaStream_t stream) noexcept {
  if (p.num_blocks == 0u || p.L == 0u || p.C_z == 0u || p.H_s == 0u) return AFM_PF_OK;
  if (!z_in || !block_weights || !all_pair_bias_out) return AFM_PF_ERR_INVALID_ARG;
  if (!(p.eps_z > 0.0f) || !std::isfinite(p.eps_z)) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t blk_stride = static_cast<uint64_t>(p.H_s) * p.L * p.L;
  dim3 grid(p.L, (p.L + 31u) / 32u, 1u);
  bf* out_base = static_cast<bf*>(all_pair_bias_out);

  for (uint32_t blk = 0u; blk < p.num_blocks; ++blk) {
    const PfDiffBiasBlockWeights& bw = block_weights[blk];
    if (!bw.z_proj_w) return AFM_PF_ERR_INVALID_ARG;
    diff_precompute_block_bias_kernel<<<grid, 128u, 0, stream>>>(
        static_cast<const bf*>(z_in),
        bw.ln_z_s, bw.ln_z_b,
        static_cast<const bf*>(bw.z_proj_w),
        bw.z_proj_b,
        out_base + static_cast<uint64_t>(blk) * blk_stride,
        p.L, p.C_z, p.H_s,
        p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
    if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

int32_t pf_diff_multisample_apb_attn_launch(
    const PfDiffAttnParams& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    const void* pair_bias_in,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* out,
    float* lse_out,
    cudaStream_t stream) noexcept {
  if (p.B == 0u || p.L == 0u || p.H_s == 0u || p.D_s == 0u) return AFM_PF_OK;
  if (p.B > AFM_PF_MAX_BATCH || p.D_s > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (!q_in || !pair_bias_in || !out) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t HD = p.H_s * p.D_s;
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
                          : (1.0f / std::sqrt(static_cast<float>(p.D_s)));
  const float scale_log2e = scale * kDfLog2e;

  const bool qkv_aligned = df_is_16b_aligned(q_ptr) && df_is_16b_aligned(k_ptr) &&
                           df_is_16b_aligned(v_ptr) && ((row_stride & 7ULL) == 0ULL) &&
                           ((p.D_s & 7u) == 0u);
  const bool bias_u4_ok = df_is_16b_aligned(pair_bias_in) && ((p.L & 7u) == 0u);

  if (pair_mask_2d != nullptr) {
    // Fast TC kernels do not inspect pair_mask_2d; route to exact 2D-mask-aware kernel.
    const uint64_t total_qrows = static_cast<uint64_t>(p.B) * p.H_s * p.L;
    const unsigned grid = static_cast<unsigned>((total_qrows + 3ULL) / 4ULL);
    diff_multisample_apb_attn_scalar_kernel<<<grid, 128u, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, g_ptr,
        static_cast<const bf*>(pair_bias_in), seq_mask_u8, pair_mask_2d,
        static_cast<bf*>(out), lse_out,
        p.B, p.L, p.H_s, p.D_s, row_stride, scale);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  if (qkv_aligned && p.D_s <= 32u) {
    dim3 grid((p.L + kDiffBq - 1u) / kDiffBq, p.H_s, (p.B + kDiffBTile - 1u) / kDiffBTile);
    diff_multisample_apb_attn_kernel<32u, 4u><<<grid, 128u, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, g_ptr,
        static_cast<const bf*>(pair_bias_in), seq_mask_u8, pair_mask_2d,
        static_cast<bf*>(out), lse_out,
        p.B, p.L, p.H_s, p.D_s, row_stride, scale_log2e, bias_u4_ok);
  } else if (qkv_aligned && p.D_s == 48u) {
    const int apb_var = (p.B >= 2u) ? df_apb_variant(stream) : 0;
    const bool want_bq64_split = (apb_var == 1);
    const bool want_bq64_b5 =
        ((apb_var == 2) && (p.B >= 5u)) ||
        ((apb_var == 3) && (p.B >= 5u)) ||
        ((apb_var == -1) && pf_diff_use_d48_bq64_split(p.B, p.L));
    const bool want_bq64_bk64 =
        ((apb_var == 3) && (p.B >= 5u)) ||
        ((apb_var == -1) && want_bq64_b5);
    const bool bq64_bk64_smem_fits =
        (pf_diff_d48_bq64_bk64_b5_smem_bytes(false) <= (99u * 1024u));
    const bool bq64_b5_smem_fits =
        (pf_diff_d48_bq64_b5_db_smem_bytes(false) <= (99u * 1024u));
    if (p.B == 1u) {
      // W6B: 1-warp BQ=16 BK=48 (12.3 KiB SMEM -> 8 CTAs/SM, 100% active warp, eliminates
      // d48_b1 166-reg 1-CTA/SM stall and d48<4> 39.9 KiB 384>376 wave cliff!).
      dim3 grid((p.L + kDiffD48Bq - 1u) / kDiffD48Bq, p.H_s, 1u);
      diff_multisample_apb_attn_d48_kernel<1u, false><<<grid, 32u, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
          seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
          p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
    } else if (want_bq64_bk64 && bq64_bk64_smem_fits &&
               (seq_mask_u8 ? df_ensure_d48_bq64_bk64_b5_smem<false, true>(stream)
                            : df_ensure_d48_bq64_bk64_b5_smem<false, false>(stream))) {
      dim3 grid((p.L + 63u) / 64u, p.H_s, (p.B + 4u) / 5u);
      if (seq_mask_u8) {
        diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel<false, true>
            <<<grid, 320u, sizeof(SmemD48Bq64Bk64B5<false>), stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
                seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
                p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
      } else {
        diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel<false, false>
            <<<grid, 320u, sizeof(SmemD48Bq64Bk64B5<false>), stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
                nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
                p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
      }
    } else if (want_bq64_b5 && bq64_b5_smem_fits &&
               (seq_mask_u8 ? df_ensure_d48_bq64_b5_db_smem<false, true>(stream)
                            : df_ensure_d48_bq64_b5_db_smem<false, false>(stream))) {
      dim3 grid((p.L + 63u) / 64u, p.H_s, (p.B + 4u) / 5u);
      if (seq_mask_u8) {
        diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel<false, true>
            <<<grid, 320u, sizeof(SmemD48Bq64B5Db<false>), stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
                seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
                p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
      } else {
        diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel<false, false>
            <<<grid, 320u, sizeof(SmemD48Bq64B5Db<false>), stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
                nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
                p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
      }
    } else if (want_bq64_split || want_bq64_b5) {
      df_dispatch_d48_bq64_split(
          q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
          seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
          p.B, p.L, p.H_s, row_stride, scale_log2e, false, bias_u4_ok, false, stream);
    } else if (df_use_d48_bq32_b5_10w(p.B, p.L, p.H_s)) {
      dim3 grid((p.L + 31u) / 32u, p.H_s, (p.B + 4u) / 5u);
      diff_multisample_apb_attn_d48_bq32_b5_10w_kernel<false><<<grid, 320u, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
          seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
          p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
    } else if (pf_diff_use_d48_bq32_b5_db_long_l(p.B, p.L) &&
               (seq_mask_u8 ? df_ensure_d48_bq32_b5_db_smem<false, true>(stream)
                            : df_ensure_d48_bq32_b5_db_smem<false, false>(stream))) {
      dim3 grid((p.L + 31u) / 32u, p.H_s, (p.B + 4u) / 5u);
      if (seq_mask_u8) {
        diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<false, true>
            <<<grid, 320u, sizeof(SmemD48Bq32B5Db<false>), stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
                seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
                p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
      } else {
        diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<false, false>
            <<<grid, 320u, sizeof(SmemD48Bq32B5Db<false>), stream>>>(
                q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
                nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
                p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
      }
    } else if (p.B >= 5u) {
      dim3 grid((p.L + kDiffD48Bq - 1u) / kDiffD48Bq, p.H_s, (p.B + 4u) / 5u);
      diff_multisample_apb_attn_d48_kernel<5u, false><<<grid, 160u, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
          seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
          p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
    } else {
      dim3 grid((p.L + kDiffD48Bq - 1u) / kDiffD48Bq, p.H_s, 1u);
      diff_multisample_apb_attn_d48_kernel<4u, false><<<grid, 128u, 0, stream>>>(
          q_ptr, k_ptr, v_ptr, g_ptr, nullptr, pair_bias_in, nullptr,
          seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
          p.B, p.L, p.H_s, row_stride, scale_log2e, bias_u4_ok, false);
    }
  } else if (qkv_aligned && p.D_s <= 64u) {
    dim3 grid((p.L + kDiffBq - 1u) / kDiffBq, p.H_s, (p.B + kDiffBTile - 1u) / kDiffBTile);
    diff_multisample_apb_attn_kernel<64u, 2u><<<grid, 128u, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, g_ptr,
        static_cast<const bf*>(pair_bias_in), seq_mask_u8, pair_mask_2d,
        static_cast<bf*>(out), lse_out,
        p.B, p.L, p.H_s, p.D_s, row_stride, scale_log2e, bias_u4_ok);
  } else {
    const uint64_t total_qrows = static_cast<uint64_t>(p.B) * p.H_s * p.L;
    const unsigned grid = static_cast<unsigned>((total_qrows + 3ULL) / 4ULL);
    diff_multisample_apb_attn_scalar_kernel<<<grid, 128u, 0, stream>>>(
        q_ptr, k_ptr, v_ptr, g_ptr,
        static_cast<const bf*>(pair_bias_in), seq_mask_u8, pair_mask_2d,
        static_cast<bf*>(out), lse_out,
        p.B, p.L, p.H_s, p.D_s, row_stride, scale);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_edm_step_update_launch(
    const PfDiffEdmStepParams& p,
    const float* x_a,
    const float* x_b,
    float* x_out,
    float* t_hat_out,
    cudaStream_t stream) noexcept {
  if (p.num_elems == 0ULL) return AFM_PF_OK;
  if (!p.sigmas || !x_out) return AFM_PF_ERR_INVALID_ARG;
  if (p.phase == AFM_DIFF_EDM_PRE_NOISE && (!x_a)) return AFM_PF_ERR_INVALID_ARG;
  if (p.phase == AFM_DIFF_EDM_POST_EULER && (!x_a || !x_b)) return AFM_PF_ERR_INVALID_ARG;
  if (p.phase > AFM_DIFF_EDM_INIT_NOISE) return AFM_PF_ERR_INVALID_ARG;
  if (p.phase != AFM_DIFF_EDM_INIT_NOISE && p.num_steps == 0u) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t work =
      (p.phase == AFM_DIFF_EDM_POST_EULER || p.noise != nullptr)
          ? p.num_elems
          : ((p.num_elems + 1ULL) >> 1u);
  diff_edm_step_update_kernel<<<df_grid_256(work), 256u, 0, stream>>>(
      p.sigmas, p.gammas, p.noise, p.step_idx_ptr, p.step_scale_ptr, p.noise_scale_ptr,
      x_a, x_b, x_out, t_hat_out,
      p.num_elems, p.num_steps, p.phase, p.step_idx_imm,
      p.seed_k0, p.seed_k1, p.step_scale, p.noise_scale,
      p.gamma0, p.gamma_min, p.gamma_policy);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_step_idx_advance_launch(
    uint32_t* step_idx_ptr,
    uint32_t num_steps,
    cudaStream_t stream) noexcept {
  if (!step_idx_ptr || num_steps == 0u) return AFM_PF_ERR_INVALID_ARG;
  diff_step_idx_advance_kernel<<<1u, 1u, 0, stream>>>(step_idx_ptr, num_steps);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_precompute_all_biases_e4m3_launch(
    const PfDiffPrecomputeBiasParams& p,
    const void* z_in,
    const PfDiffBiasBlockWeights* block_weights,
    uint8_t* all_pair_bias_e4m3_out,
    float* scales_out,
    void* bf16_scratch,
    cudaStream_t stream) noexcept {
  if (p.num_blocks == 0u || p.L == 0u || p.C_z == 0u || p.H_s == 0u) return AFM_PF_OK;
  if (!z_in || !block_weights || !all_pair_bias_e4m3_out || !scales_out) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  if (!(p.eps_z > 0.0f) || !std::isfinite(p.eps_z)) return AFM_PF_ERR_INVALID_ARG;

  const uint64_t num_scales = static_cast<uint64_t>(p.num_blocks) * p.H_s;
  diff_zero_scales_kernel<<<df_grid_256(num_scales), 256u, 0, stream>>>(scales_out, num_scales);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;

  const uint64_t L2 = static_cast<uint64_t>(p.L) * p.L;
  const uint64_t blk_stride = static_cast<uint64_t>(p.H_s) * L2;
  dim3 grid(p.L, (p.L + 31u) / 32u, 1u);
  const unsigned q_blocks_x = df_grid_256(L2);
  dim3 q_grid(q_blocks_x > 256u ? 256u : q_blocks_x, p.H_s, 1u);

  for (uint32_t blk = 0u; blk < p.num_blocks; ++blk) {
    const PfDiffBiasBlockWeights& bw = block_weights[blk];
    if (!bw.z_proj_w) return AFM_PF_ERR_INVALID_ARG;
    uint8_t* out_blk = all_pair_bias_e4m3_out + static_cast<uint64_t>(blk) * blk_stride;
    float* amax_blk = scales_out + static_cast<uint64_t>(blk) * p.H_s;

    if (bf16_scratch) {
      diff_precompute_block_bias_kernel<<<grid, 128u, 0, stream>>>(
          static_cast<const bf*>(z_in), bw.ln_z_s, bw.ln_z_b,
          static_cast<const bf*>(bw.z_proj_w), bw.z_proj_b,
          static_cast<bf*>(bf16_scratch),
          p.L, p.C_z, p.H_s, p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      diff_bf16_bias_amax_kernel<<<q_grid, 256u, 0, stream>>>(
          static_cast<const bf*>(bf16_scratch), amax_blk, p.H_s, L2);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      diff_bf16_bias_quant_e4m3_kernel<<<q_grid, 256u, 0, stream>>>(
          static_cast<const bf*>(bf16_scratch), amax_blk, out_blk, p.H_s, L2);
      if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
    } else {
      const bool use_tc_e4m3 =
          (p.C_z >= 32u && p.C_z <= 256u && (p.C_z & 31u) == 0u &&
           p.H_s >= 16u && (p.H_s & 15u) == 0u &&
           df_is_16b_aligned(z_in) && df_is_16b_aligned(bw.z_proj_w));
      if (use_tc_e4m3) {
        const uint64_t n_tiles16 = (L2 + 15ULL) >> 4;
        const uint64_t n_ctas_raw = (n_tiles16 + 3ULL) >> 2;
        const bool fast_u16_out =
            ((L2 & 15ULL) == 0ULL) && df_is_16b_aligned(out_blk);
        if (p.C_z <= 128u) {
          const unsigned pgrid = static_cast<unsigned>(
              std::max<uint64_t>(1ULL, std::min<uint64_t>(n_ctas_raw, 752ULL)));
          diff_precompute_block_bias_e4m3_tc_kernel<128u, false><<<pgrid, 128u, 0, stream>>>(
              static_cast<const bf*>(z_in), bw.ln_z_s, bw.ln_z_b,
              static_cast<const bf*>(bw.z_proj_w), bw.z_proj_b,
              out_blk, amax_blk, L2, p.C_z, p.H_s,
              p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z, fast_u16_out);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
          diff_precompute_block_bias_e4m3_tc_kernel<128u, true><<<pgrid, 128u, 0, stream>>>(
              static_cast<const bf*>(z_in), bw.ln_z_s, bw.ln_z_b,
              static_cast<const bf*>(bw.z_proj_w), bw.z_proj_b,
              out_blk, amax_blk, L2, p.C_z, p.H_s,
              p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z, fast_u16_out);
        } else {
          const unsigned pgrid = static_cast<unsigned>(
              std::max<uint64_t>(1ULL, std::min<uint64_t>(n_ctas_raw, 376ULL)));
          diff_precompute_block_bias_e4m3_tc_kernel<256u, false><<<pgrid, 128u, 0, stream>>>(
              static_cast<const bf*>(z_in), bw.ln_z_s, bw.ln_z_b,
              static_cast<const bf*>(bw.z_proj_w), bw.z_proj_b,
              out_blk, amax_blk, L2, p.C_z, p.H_s,
              p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z, fast_u16_out);
          if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
          diff_precompute_block_bias_e4m3_tc_kernel<256u, true><<<pgrid, 128u, 0, stream>>>(
              static_cast<const bf*>(z_in), bw.ln_z_s, bw.ln_z_b,
              static_cast<const bf*>(bw.z_proj_w), bw.z_proj_b,
              out_blk, amax_blk, L2, p.C_z, p.H_s,
              p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z, fast_u16_out);
        }
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      } else {
        diff_precompute_block_bias_e4m3_kernel<false><<<grid, 128u, 0, stream>>>(
            static_cast<const bf*>(z_in), bw.ln_z_s, bw.ln_z_b,
            static_cast<const bf*>(bw.z_proj_w), bw.z_proj_b,
            out_blk, amax_blk,
            p.L, p.C_z, p.H_s, p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
        diff_precompute_block_bias_e4m3_kernel<true><<<grid, 128u, 0, stream>>>(
            static_cast<const bf*>(z_in), bw.ln_z_s, bw.ln_z_b,
            static_cast<const bf*>(bw.z_proj_w), bw.z_proj_b,
            out_blk, amax_blk,
            p.L, p.C_z, p.H_s, p.norm_z_kind, p.norm_z_scale, p.norm_z_offset, p.eps_z);
        if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
      }
    }
  }

  diff_finalize_e4m3_scales_kernel<<<df_grid_256(num_scales), 256u, 0, stream>>>(
      scales_out, num_scales);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// Coalesced 2D SMEM-tiled transpose [n_pairs, H_s] -> [H_s, L*L] at p_off (zero scatter thrash!).
__global__ void __launch_bounds__(256) diff_transpose_llh_to_hll_tiled_kernel(
    const bf* __restrict__ src_llh,
    bf* __restrict__ dst_hll,
    uint64_t p_off,
    uint64_t n_pairs,
    uint64_t L2,
    uint32_t H_s) {
  __shared__ bf tile[32][33];
  const uint64_t p0 = static_cast<uint64_t>(blockIdx.x) * 32ULL;
  const uint32_t h0 = blockIdx.y * 32u;
  const uint32_t tx = threadIdx.x;  // 0..31 (head dim on read, pair dim on write)
  const uint32_t ty = threadIdx.y;  // 0..7
#pragma unroll
  for (uint32_t k = 0u; k < 32u; k += 8u) {
    const uint32_t pl = ty + k;
    const uint64_t pg = p0 + pl;
    const uint32_t hg = h0 + tx;
    tile[pl][tx] = (pg < n_pairs && hg < H_s) ? src_llh[pg * H_s + hg] : bf{};
  }
  __syncthreads();
#pragma unroll
  for (uint32_t k = 0u; k < 32u; k += 8u) {
    const uint32_t hl = ty + k;
    const uint32_t hg = h0 + hl;
    const uint64_t pg = p0 + tx;
    if (hg < H_s && pg < n_pairs) {
      dst_hll[static_cast<uint64_t>(hg) * L2 + p_off + pg] = tile[tx][hl];
    }
  }
}

__global__ void __launch_bounds__(256) diff_transpose_llh_to_hll_flat_kernel(
    const bf* __restrict__ src_llh,
    bf* __restrict__ dst_hll,
    uint64_t p_off,
    uint64_t n_pairs,
    uint64_t L2,
    uint32_t H_s) {
  const uint64_t total = n_pairs * H_s;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t p = idx / H_s;
    const uint32_t h = static_cast<uint32_t>(idx - p * H_s);
    dst_hll[static_cast<uint64_t>(h) * L2 + p_off + p] = src_llh[idx];
  }
}

int32_t pf_diff_transpose_llh_to_hll_launch(
    const void* src_llh,
    void* dst_hll,
    uint64_t p_off,
    uint64_t n_pairs,
    uint64_t L2,
    uint32_t H_s,
    cudaStream_t stream) noexcept {
  if (n_pairs == 0ULL || H_s == 0u || L2 == 0ULL) return AFM_PF_OK;
  if (!src_llh || !dst_hll) return AFM_PF_ERR_INVALID_ARG;
  const uint64_t gx = (n_pairs + 31ULL) >> 5;
  if (gx <= 65535ULL && ((H_s + 31u) >> 5) <= 65535u) {
    dim3 grid(static_cast<unsigned>(gx), (H_s + 31u) >> 5, 1u);
    dim3 block(32u, 8u, 1u);
    diff_transpose_llh_to_hll_tiled_kernel<<<grid, block, 0, stream>>>(
        static_cast<const bf*>(src_llh), static_cast<bf*>(dst_hll), p_off, n_pairs, L2, H_s);
  } else {
    diff_transpose_llh_to_hll_flat_kernel<<<df_grid_256(n_pairs * H_s), 256u, 0, stream>>>(
        static_cast<const bf*>(src_llh), static_cast<bf*>(dst_hll), p_off, n_pairs, L2, H_s);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_bf16_bias_to_e4m3_launch(
    const void* bias_bf16,
    uint8_t* bias_e4m3_out,
    float* scales_out,
    uint32_t H_s,
    uint64_t L2,
    cudaStream_t stream) noexcept {
  if (H_s == 0u || L2 == 0ULL) return AFM_PF_OK;
  if (!bias_bf16 || !bias_e4m3_out || !scales_out) return AFM_PF_ERR_INVALID_ARG;
  diff_zero_scales_kernel<<<df_grid_256(H_s), 256u, 0, stream>>>(scales_out, H_s);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  const unsigned q_blocks_x = df_grid_256(L2);
  dim3 q_grid(q_blocks_x > 256u ? 256u : q_blocks_x, H_s, 1u);
  diff_bf16_bias_amax_kernel<<<q_grid, 256u, 0, stream>>>(
      static_cast<const bf*>(bias_bf16), scales_out, H_s, L2);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  diff_bf16_bias_quant_e4m3_kernel<<<q_grid, 256u, 0, stream>>>(
      static_cast<const bf*>(bias_bf16), scales_out, bias_e4m3_out, H_s, L2);
  if (cudaGetLastError() != cudaSuccess) return AFM_PF_ERR_CUDA;
  diff_finalize_e4m3_scales_kernel<<<df_grid_256(H_s), 256u, 0, stream>>>(scales_out, H_s);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_multisample_apb_attn_v2_launch(
    const PfDiffAttnV2Params& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    const float* q_b,
    const void* pair_bias_in,
    const float* bias_scales,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* out,
    float* lse_out,
    cudaStream_t stream) noexcept {
  const PfDiffAttnParams& bp = p.base;
  if (bp.B == 0u || bp.L == 0u || bp.H_s == 0u || bp.D_s == 0u) return AFM_PF_OK;
  if (bp.B > AFM_PF_MAX_BATCH || bp.D_s > 64u) return AFM_PF_ERR_INVALID_ARG;
  if (!q_in || !pair_bias_in || !out) return AFM_PF_ERR_INVALID_ARG;
  if (p.bias_is_e4m3 && !bias_scales) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t HD = bp.H_s * bp.D_s;
  const uint64_t row_stride = bp.packed_qkvg ? (4ULL * HD) : static_cast<uint64_t>(HD);

  const bf* q_ptr = static_cast<const bf*>(q_in);
  const bf* k_ptr = bp.packed_qkvg ? (q_ptr + HD) : static_cast<const bf*>(k_in);
  const bf* v_ptr = bp.packed_qkvg ? (q_ptr + 2ULL * HD) : static_cast<const bf*>(v_in);
  const bf* g_ptr = nullptr;
  if (bp.has_gate) {
    g_ptr = bp.packed_qkvg ? (q_ptr + 3ULL * HD) : static_cast<const bf*>(g_in);
  }
  if (!k_ptr || !v_ptr) return AFM_PF_ERR_INVALID_ARG;

  const float scale = (bp.scale_override > 0.0f)
                          ? bp.scale_override
                          : (1.0f / std::sqrt(static_cast<float>(bp.D_s)));
  const float scale_log2e = scale * kDfLog2e;

  const bool qkv_aligned = df_is_16b_aligned(q_ptr) && df_is_16b_aligned(k_ptr) &&
                           df_is_16b_aligned(v_ptr) && ((row_stride & 7ULL) == 0ULL) &&
                           ((bp.D_s & 7u) == 0u);
  const bool bias_fast_vec =
      df_is_16b_aligned(pair_bias_in) &&
      (p.bias_is_e4m3 ? ((bp.L & 15u) == 0u) : ((bp.L & 7u) == 0u));
  const bool bias_fast_u8 =
      p.bias_is_e4m3 && ((reinterpret_cast<uintptr_t>(pair_bias_in) & 7u) == 0u) &&
      ((bp.L & 7u) == 0u);

  // Fast path 1: Native D=48 (3x16 MMA, ZERO 48->64 padding), dedicated B=1 (100% active warps),
  // B=5 BQ=32 BK=32 10-warp (2x less K/V, eliminates 384>376 cliff at L=384!), B=5 BQ=16 BK=48,
  // and 8-warp small-card (#318)!
  // Note: TC kernels assume pair_mask_2d == nullptr; nonseparable 2D masks route to exact scalar_v2.
  if (pair_mask_2d == nullptr && qkv_aligned && bp.D_s == 48u) {
    const bool use_8w = (p.force_8warp != 0u) ||
                        (p.sm_count > 0u && p.sm_count < kDiffSmallCardSmThreshold);
    if (use_8w) {
      dim3 grid((bp.L + 31u) / 32u, bp.H_s, (bp.B + 3u) / 4u);
      if (p.bias_is_e4m3) {
        diff_multisample_apb_attn_d48_8w_kernel<true><<<grid, 256u, 0, stream>>>(
            q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
            seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
            bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
      } else {
        diff_multisample_apb_attn_d48_8w_kernel<false><<<grid, 256u, 0, stream>>>(
            q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
            seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
            bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
      }
    } else if (bp.B == 1u) {
      // W6B: 1-warp BQ=16 BK=48 (12.3/10.8 KiB SMEM -> 8 CTAs/SM, 100% active warp, eliminates
      // d48_b1 166-reg 1-CTA/SM stall and d48<4> 39.9 KiB 384>376 wave cliff!).
      dim3 grid((bp.L + kDiffD48Bq - 1u) / kDiffD48Bq, bp.H_s, 1u);
      if (p.bias_is_e4m3) {
        diff_multisample_apb_attn_d48_kernel<1u, true><<<grid, 32u, 0, stream>>>(
            q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
            seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
            bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
      } else {
        diff_multisample_apb_attn_d48_kernel<1u, false><<<grid, 32u, 0, stream>>>(
            q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
            seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
            bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
      }
    } else {
      const int apb_var = df_apb_variant(stream);
      const bool want_bq64_split = (apb_var == 1);
      const bool want_bq64_b5 =
          ((apb_var == 2) && (bp.B >= 5u)) ||
          ((apb_var == 3) && (bp.B >= 5u)) ||
          ((apb_var == -1) && pf_diff_use_d48_bq64_split(bp.B, bp.L));
      // W10.5 silicon-proven default: bq64_b5_db_10w (variant=2, 0 B spills, 3.332 s MX / 3.704 s BF16)
      // beats bq64_bk64_b5_10w (variant=3, 8-32 B stack spills, +26-29 ms on E4M3 bias); keep variant=3 opt-in.
      const bool want_bq64_bk64 = ((apb_var == 3) && (bp.B >= 5u));
      const bool bq64_bk64_smem_fits =
          (pf_diff_d48_bq64_bk64_b5_smem_bytes(p.bias_is_e4m3 != 0u) <= (99u * 1024u));
      const bool bq64_b5_smem_fits =
          (pf_diff_d48_bq64_b5_db_smem_bytes(p.bias_is_e4m3 != 0u) <= (99u * 1024u));
      if (want_bq64_bk64 && bq64_bk64_smem_fits &&
          (p.bias_is_e4m3
               ? (seq_mask_u8 ? df_ensure_d48_bq64_bk64_b5_smem<true, true>(stream)
                              : df_ensure_d48_bq64_bk64_b5_smem<true, false>(stream))
               : (seq_mask_u8 ? df_ensure_d48_bq64_bk64_b5_smem<false, true>(stream)
                              : df_ensure_d48_bq64_bk64_b5_smem<false, false>(stream)))) {
        dim3 grid((bp.L + 63u) / 64u, bp.H_s, (bp.B + 4u) / 5u);
        if (p.bias_is_e4m3) {
          if (seq_mask_u8) {
            diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel<true, true>
                <<<grid, 320u, sizeof(SmemD48Bq64Bk64B5<true>), stream>>>(
                    q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
                    seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
                    bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
          } else {
            diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel<true, false>
                <<<grid, 320u, sizeof(SmemD48Bq64Bk64B5<true>), stream>>>(
                    q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
                    nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
                    bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
          }
        } else if (seq_mask_u8) {
          diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel<false, true>
              <<<grid, 320u, sizeof(SmemD48Bq64Bk64B5<false>), stream>>>(
                  q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
                  seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
                  bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
        } else {
          diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel<false, false>
              <<<grid, 320u, sizeof(SmemD48Bq64Bk64B5<false>), stream>>>(
                  q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
                  nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
                  bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
        }
      } else if (want_bq64_b5 && bq64_b5_smem_fits &&
          (p.bias_is_e4m3
               ? (seq_mask_u8 ? df_ensure_d48_bq64_b5_db_smem<true, true>(stream)
                              : df_ensure_d48_bq64_b5_db_smem<true, false>(stream))
               : (seq_mask_u8 ? df_ensure_d48_bq64_b5_db_smem<false, true>(stream)
                              : df_ensure_d48_bq64_b5_db_smem<false, false>(stream)))) {
        dim3 grid((bp.L + 63u) / 64u, bp.H_s, (bp.B + 4u) / 5u);
        if (p.bias_is_e4m3) {
          if (seq_mask_u8) {
            diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel<true, true>
                <<<grid, 320u, sizeof(SmemD48Bq64B5Db<true>), stream>>>(
                    q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
                    seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
                    bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
          } else {
            diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel<true, false>
                <<<grid, 320u, sizeof(SmemD48Bq64B5Db<true>), stream>>>(
                    q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
                    nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
                    bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
          }
        } else if (seq_mask_u8) {
          diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel<false, true>
              <<<grid, 320u, sizeof(SmemD48Bq64B5Db<false>), stream>>>(
                  q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
                  seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
                  bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
        } else {
          diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel<false, false>
              <<<grid, 320u, sizeof(SmemD48Bq64B5Db<false>), stream>>>(
                  q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
                  nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
                  bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
        }
      } else if (want_bq64_split || want_bq64_b5) {
        df_dispatch_d48_bq64_split(
            q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
            seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
            bp.B, bp.L, bp.H_s, row_stride, scale_log2e, p.bias_is_e4m3 != 0u,
            bias_fast_vec, bias_fast_u8, stream);
      } else if (df_use_d48_bq32_b5_10w(bp.B, bp.L, bp.H_s)) {
        dim3 grid((bp.L + 31u) / 32u, bp.H_s, (bp.B + 4u) / 5u);
        if (p.bias_is_e4m3) {
          diff_multisample_apb_attn_d48_bq32_b5_10w_kernel<true><<<grid, 320u, 0, stream>>>(
              q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
              seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
              bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
        } else {
          diff_multisample_apb_attn_d48_bq32_b5_10w_kernel<false><<<grid, 320u, 0, stream>>>(
              q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
              seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
              bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
        }
      } else if (pf_diff_use_d48_bq32_b5_db_long_l(bp.B, bp.L) &&
                 (p.bias_is_e4m3
                      ? (seq_mask_u8 ? df_ensure_d48_bq32_b5_db_smem<true, true>(stream)
                                     : df_ensure_d48_bq32_b5_db_smem<true, false>(stream))
                      : (seq_mask_u8 ? df_ensure_d48_bq32_b5_db_smem<false, true>(stream)
                                     : df_ensure_d48_bq32_b5_db_smem<false, false>(stream)))) {
        dim3 grid((bp.L + 31u) / 32u, bp.H_s, (bp.B + 4u) / 5u);
        if (p.bias_is_e4m3) {
          if (seq_mask_u8) {
            diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<true, true>
                <<<grid, 320u, sizeof(SmemD48Bq32B5Db<true>), stream>>>(
                    q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
                    seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
                    bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
          } else {
            diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<true, false>
                <<<grid, 320u, sizeof(SmemD48Bq32B5Db<true>), stream>>>(
                    q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
                    nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
                    bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
          }
        } else if (seq_mask_u8) {
          diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<false, true>
              <<<grid, 320u, sizeof(SmemD48Bq32B5Db<false>), stream>>>(
                  q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
                  seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
                  bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
        } else {
          diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<false, false>
              <<<grid, 320u, sizeof(SmemD48Bq32B5Db<false>), stream>>>(
                  q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
                  nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
                  bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
        }
      } else if (bp.B >= 5u) {
        dim3 grid((bp.L + kDiffD48Bq - 1u) / kDiffD48Bq, bp.H_s, (bp.B + 4u) / 5u);
        if (p.bias_is_e4m3) {
          diff_multisample_apb_attn_d48_kernel<5u, true><<<grid, 160u, 0, stream>>>(
              q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
              seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
              bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
        } else {
          diff_multisample_apb_attn_d48_kernel<5u, false><<<grid, 160u, 0, stream>>>(
              q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
              seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
              bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
        }
      } else {
        dim3 grid((bp.L + kDiffD48Bq - 1u) / kDiffD48Bq, bp.H_s, 1u);
        if (p.bias_is_e4m3) {
          diff_multisample_apb_attn_d48_kernel<4u, true><<<grid, 128u, 0, stream>>>(
              q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
              seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
              bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
        } else {
          diff_multisample_apb_attn_d48_kernel<4u, false><<<grid, 128u, 0, stream>>>(
              q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
              seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
              bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
        }
      }
    }
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }

  // Fast path 2: existing D=24/32/64 TC kernel when BF16 bias, no q_b, and no 2D pair mask.
  if (pair_mask_2d == nullptr && !p.bias_is_e4m3 && !q_b && qkv_aligned) {
    return pf_diff_multisample_apb_attn_launch(
        bp, q_in, k_in, v_in, g_in, pair_bias_in, seq_mask_u8, pair_mask_2d,
        out, lse_out, stream);
  }

  // Portable fallback supporting q_b + E4M3FN pair bias + arbitrary D_s <= 64.
  const uint64_t total_qrows = static_cast<uint64_t>(bp.B) * bp.H_s * bp.L;
  const unsigned grid = static_cast<unsigned>((total_qrows + 3ULL) / 4ULL);
  diff_multisample_apb_attn_scalar_v2_kernel<<<grid, 128u, 0, stream>>>(
      q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales, p.bias_is_e4m3,
      seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
      bp.B, bp.L, bp.H_s, bp.D_s, row_stride, scale);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_multisample_apb_attn_d48_bq32_db_launch(
    const PfDiffAttnV2Params& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    const float* q_b,
    const void* pair_bias_in,
    const float* bias_scales,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* out,
    float* lse_out,
    cudaStream_t stream) noexcept {
  const PfDiffAttnParams& bp = p.base;
  if (bp.B == 0u || bp.L == 0u || bp.H_s == 0u || bp.D_s == 0u) return AFM_PF_OK;
  if (bp.B > AFM_PF_MAX_BATCH || bp.D_s != 48u) return AFM_PF_ERR_INVALID_ARG;
  if (!q_in || !pair_bias_in || !out) return AFM_PF_ERR_INVALID_ARG;
  if (p.bias_is_e4m3 && !bias_scales) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t HD = bp.H_s * 48u;
  const uint64_t row_stride = bp.packed_qkvg ? (4ULL * HD) : static_cast<uint64_t>(HD);
  const bf* q_ptr = static_cast<const bf*>(q_in);
  const bf* k_ptr = bp.packed_qkvg ? (q_ptr + HD) : static_cast<const bf*>(k_in);
  const bf* v_ptr = bp.packed_qkvg ? (q_ptr + 2ULL * HD) : static_cast<const bf*>(v_in);
  const bf* g_ptr = bp.has_gate ? (bp.packed_qkvg ? (q_ptr + 3ULL * HD) : static_cast<const bf*>(g_in)) : nullptr;
  if (!k_ptr || !v_ptr) return AFM_PF_ERR_INVALID_ARG;
  if (!df_is_16b_aligned(q_ptr) || !df_is_16b_aligned(k_ptr) || !df_is_16b_aligned(v_ptr) ||
      ((row_stride & 7ULL) != 0ULL)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  const float scale = (bp.scale_override > 0.0f)
                          ? bp.scale_override
                          : (1.0f / std::sqrt(48.0f));
  const float scale_log2e = scale * kDfLog2e;
  const bool bias_fast_vec =
      df_is_16b_aligned(pair_bias_in) &&
      (p.bias_is_e4m3 ? ((bp.L & 15u) == 0u) : ((bp.L & 7u) == 0u));
  const bool bias_fast_u8 =
      p.bias_is_e4m3 && ((reinterpret_cast<uintptr_t>(pair_bias_in) & 7u) == 0u) &&
      ((bp.L & 7u) == 0u);

  const bool smem_ok = p.bias_is_e4m3
                           ? (seq_mask_u8 ? df_ensure_d48_bq32_b5_db_smem<true, true>(stream)
                                          : df_ensure_d48_bq32_b5_db_smem<true, false>(stream))
                           : (seq_mask_u8 ? df_ensure_d48_bq32_b5_db_smem<false, true>(stream)
                                          : df_ensure_d48_bq32_b5_db_smem<false, false>(stream));
  if (!smem_ok) {
    return pf_diff_multisample_apb_attn_v2_launch(
        p, q_in, k_in, v_in, g_in, q_b, pair_bias_in, bias_scales,
        seq_mask_u8, pair_mask_2d, out, lse_out, stream);
  }

  dim3 grid((bp.L + 31u) / 32u, bp.H_s, (bp.B + 4u) / 5u);
  if (p.bias_is_e4m3) {
    if (seq_mask_u8) {
      diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<true, true>
          <<<grid, 320u, sizeof(SmemD48Bq32B5Db<true>), stream>>>(
              q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
              seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
              bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
    } else {
      diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<true, false>
          <<<grid, 320u, sizeof(SmemD48Bq32B5Db<true>), stream>>>(
              q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
              nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
              bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, bias_fast_u8);
    }
  } else if (seq_mask_u8) {
    diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<false, true>
        <<<grid, 320u, sizeof(SmemD48Bq32B5Db<false>), stream>>>(
            q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
            seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
            bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
  } else {
    diff_multisample_apb_attn_d48_bq32_b5_db_10w_kernel<false, false>
        <<<grid, 320u, sizeof(SmemD48Bq32B5Db<false>), stream>>>(
            q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, nullptr,
            nullptr, pair_mask_2d, static_cast<bf*>(out), lse_out,
            bp.B, bp.L, bp.H_s, row_stride, scale_log2e, bias_fast_vec, false);
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_multisample_apb_attn_d48_bq64_split_launch(
    const PfDiffAttnV2Params& p,
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* g_in,
    const float* q_b,
    const void* pair_bias_in,
    const float* bias_scales,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d,
    void* out,
    float* lse_out,
    cudaStream_t stream) noexcept {
  const PfDiffAttnParams& bp = p.base;
  if (bp.B == 0u || bp.L == 0u || bp.H_s == 0u || bp.D_s == 0u) return AFM_PF_OK;
  if (bp.B > AFM_PF_MAX_BATCH || bp.D_s != 48u) return AFM_PF_ERR_INVALID_ARG;
  if (!q_in || !pair_bias_in || !out) return AFM_PF_ERR_INVALID_ARG;
  if (p.bias_is_e4m3 && !bias_scales) return AFM_PF_ERR_INVALID_ARG;

  const uint32_t HD = bp.H_s * 48u;
  const uint64_t row_stride = bp.packed_qkvg ? (4ULL * HD) : static_cast<uint64_t>(HD);
  const bf* q_ptr = static_cast<const bf*>(q_in);
  const bf* k_ptr = bp.packed_qkvg ? (q_ptr + HD) : static_cast<const bf*>(k_in);
  const bf* v_ptr = bp.packed_qkvg ? (q_ptr + 2ULL * HD) : static_cast<const bf*>(v_in);
  const bf* g_ptr = bp.has_gate ? (bp.packed_qkvg ? (q_ptr + 3ULL * HD) : static_cast<const bf*>(g_in)) : nullptr;
  if (!k_ptr || !v_ptr) return AFM_PF_ERR_INVALID_ARG;
  if (!df_is_16b_aligned(q_ptr) || !df_is_16b_aligned(k_ptr) || !df_is_16b_aligned(v_ptr) ||
      ((row_stride & 7ULL) != 0ULL)) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  const float scale = (bp.scale_override > 0.0f)
                          ? bp.scale_override
                          : (1.0f / std::sqrt(48.0f));
  const float scale_log2e = scale * kDfLog2e;
  const bool bias_fast_vec =
      df_is_16b_aligned(pair_bias_in) &&
      (p.bias_is_e4m3 ? ((bp.L & 15u) == 0u) : ((bp.L & 7u) == 0u));
  const bool bias_fast_u8 =
      p.bias_is_e4m3 && ((reinterpret_cast<uintptr_t>(pair_bias_in) & 7u) == 0u) &&
      ((bp.L & 7u) == 0u);

  df_dispatch_d48_bq64_split(
      q_ptr, k_ptr, v_ptr, g_ptr, q_b, pair_bias_in, bias_scales,
      seq_mask_u8, pair_mask_2d, static_cast<bf*>(out), lse_out,
      bp.B, bp.L, bp.H_s, row_stride, scale_log2e, p.bias_is_e4m3 != 0u,
      bias_fast_vec, bias_fast_u8, stream);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// ---------------------------------------------------------------------------
// Wave 11 Kernels: Bias Unpack, Extra-Bias/Mask Fold, & FP64 3x3 Jacobi Kabsch
// ---------------------------------------------------------------------------
namespace {

__global__ void __launch_bounds__(256) diff_unpack_llbh_to_bhll_kernel(
    const bf* __restrict__ src_llbh,
    bf* __restrict__ dst_bhll,
    uint32_t num_blocks,
    uint32_t H_s,
    uint32_t L) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t BH = static_cast<uint64_t>(num_blocks) * H_s;
  const uint64_t total = L2 * BH;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint64_t p = idx / BH;
    const uint64_t bh = idx - p * BH;
    dst_bhll[bh * L2 + p] = src_llbh[idx];
  }
}

__global__ void __launch_bounds__(256) diff_fold_extra_and_mask_bf16_kernel(
    bf* __restrict__ bias_bhll,
    uint32_t num_blocks,
    uint32_t H_s,
    uint32_t L,
    const void* __restrict__ extra_attn_bias,
    uint8_t extra_bias_is_bf16,
    const uint8_t* __restrict__ seq_mask_u8,
    const uint8_t* __restrict__ pair_mask_2d_u8,
    float mask_bias) {
  const uint64_t L2 = static_cast<uint64_t>(L) * L;
  const uint64_t BH = static_cast<uint64_t>(num_blocks) * H_s;
  for (uint64_t p = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       p < L2; p += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t j = static_cast<uint32_t>(p % L);
    const bool masked =
        (seq_mask_u8 && seq_mask_u8[j] == 0u) ||
        (pair_mask_2d_u8 && pair_mask_2d_u8[p] == 0u);
    if (masked) {
      const bf mv = df_f32_to_bf16(mask_bias);
      for (uint64_t bh = 0ULL; bh < BH; ++bh) {
        bias_bhll[bh * L2 + p] = mv;
      }
    } else if (extra_attn_bias != nullptr) {
      const float ev = extra_bias_is_bf16
                           ? df_bf16_to_f32(static_cast<const bf*>(extra_attn_bias)[p])
                           : static_cast<const float*>(extra_attn_bias)[p];
      for (uint64_t bh = 0ULL; bh < BH; ++bh) {
        const uint64_t off = bh * L2 + p;
        bias_bhll[off] = df_f32_to_bf16(df_bf16_to_f32(bias_bhll[off]) + ev);
      }
    }
  }
}

__device__ __forceinline__ double df_warp_sum_f64(double v) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, o);
  }
#endif
  return v;
}

__device__ __forceinline__ bool df_isfinite_f64(double x) {
#if defined(__CUDA_ARCH__)
  return isfinite(x);
#else
  return __builtin_isfinite(x);
#endif
}

__device__ __forceinline__ void df_vec3_normalize_f64(double (&v)[3]) {
  const double n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (n > 1e-30 && df_isfinite_f64(n)) {
    const double inv = 1.0 / n;
    v[0] *= inv; v[1] *= inv; v[2] *= inv;
  }
}

__device__ __forceinline__ void df_vec3_cross_f64(
    const double (&a)[3], const double (&b)[3], double (&out)[3]) {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ __forceinline__ double df_vec3_dot_f64(
    const double (&a)[3], const double (&b)[3]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// 1 CTA (256 thr = 8 warps) per batch sample b; FP64 reduction + FP64-register 3x3
// cyclic Jacobi SVD on normalized G = H^T H (12 sweeps) with SO(3) det(R)=+1 guard.
__global__ void __launch_bounds__(256) diff_kabsch_align_fp64_kernel(
    const float* x_src,
    const float* x_tgt,
    const float* __restrict__ weights,
    float* x_aligned,
    uint32_t N) {
  __shared__ double s_red[8][9];
  __shared__ double s_c[6];   // p_bar[3], q_bar[3]
  __shared__ double s_R[9];   // row-major 3x3 rotation matrix
  __shared__ uint32_t s_ok[1];

  const uint32_t b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t base3 = static_cast<uint64_t>(b) * N * 3ULL;
  const uint64_t base1 = static_cast<uint64_t>(b) * N;

  // Pass 1: weighted centroids in FP64.
  double ws = 0.0, px = 0.0, py = 0.0, pz = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
  for (uint32_t i = tid; i < N; i += 256u) {
    double w = weights ? static_cast<double>(weights[base1 + i]) : 1.0;
    if (!df_isfinite_f64(w) || w <= 0.0) continue;
    const uint64_t o = base3 + static_cast<uint64_t>(i) * 3ULL;
    const double sx = static_cast<double>(x_src[o + 0ULL]);
    const double sy = static_cast<double>(x_src[o + 1ULL]);
    const double sz = static_cast<double>(x_src[o + 2ULL]);
    const double tx = static_cast<double>(x_tgt[o + 0ULL]);
    const double ty = static_cast<double>(x_tgt[o + 1ULL]);
    const double tz = static_cast<double>(x_tgt[o + 2ULL]);
    if (!df_isfinite_f64(sx) || !df_isfinite_f64(sy) || !df_isfinite_f64(sz) ||
        !df_isfinite_f64(tx) || !df_isfinite_f64(ty) || !df_isfinite_f64(tz)) {
      continue;
    }
    ws += w;
    px += w * sx; py += w * sy; pz += w * sz;
    qx += w * tx; qy += w * ty; qz += w * tz;
  }
  ws = df_warp_sum_f64(ws);
  px = df_warp_sum_f64(px); py = df_warp_sum_f64(py); pz = df_warp_sum_f64(pz);
  qx = df_warp_sum_f64(qx); qy = df_warp_sum_f64(qy); qz = df_warp_sum_f64(qz);
  if (lane == 0u) {
    s_red[wid][0] = ws;
    s_red[wid][1] = px; s_red[wid][2] = py; s_red[wid][3] = pz;
    s_red[wid][4] = qx; s_red[wid][5] = qy; s_red[wid][6] = qz;
  }
  __syncthreads();

  if (tid == 0u) {
    double tw = 0.0, tp[3] = {0.0, 0.0, 0.0}, tq[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 8; ++k) {
      tw += s_red[k][0];
      tp[0] += s_red[k][1]; tp[1] += s_red[k][2]; tp[2] += s_red[k][3];
      tq[0] += s_red[k][4]; tq[1] += s_red[k][5]; tq[2] += s_red[k][6];
    }
    if (tw > 1e-12 && df_isfinite_f64(tw)) {
      const double inv_w = 1.0 / tw;
      s_c[0] = tp[0] * inv_w; s_c[1] = tp[1] * inv_w; s_c[2] = tp[2] * inv_w;
      s_c[3] = tq[0] * inv_w; s_c[4] = tq[1] * inv_w; s_c[5] = tq[2] * inv_w;
      s_ok[0] = 1u;
    } else {
      s_ok[0] = 0u;
    }
  }
  __syncthreads();

  if (s_ok[0] == 0u) {
    // Degenerate zero-weight sample: preserve source coordinates without NaNs.
    for (uint32_t i = tid; i < N; i += 256u) {
      const uint64_t o = base3 + static_cast<uint64_t>(i) * 3ULL;
      const float sx = x_src[o + 0ULL];
      const float sy = x_src[o + 1ULL];
      const float sz = x_src[o + 2ULL];
      x_aligned[o + 0ULL] = sx;
      x_aligned[o + 1ULL] = sy;
      x_aligned[o + 2ULL] = sz;
    }
    return;
  }

  const double pbx = s_c[0], pby = s_c[1], pbz = s_c[2];
  const double qbx = s_c[3], qby = s_c[4], qbz = s_c[5];

  // Pass 2: weighted 3x3 cross-covariance H = sum_i w_i (p_i - p_bar)(q_i - q_bar)^T in FP64.
  double h00 = 0.0, h01 = 0.0, h02 = 0.0;
  double h10 = 0.0, h11 = 0.0, h12 = 0.0;
  double h20 = 0.0, h21 = 0.0, h22 = 0.0;
  for (uint32_t i = tid; i < N; i += 256u) {
    double w = weights ? static_cast<double>(weights[base1 + i]) : 1.0;
    if (!df_isfinite_f64(w) || w <= 0.0) continue;
    const uint64_t o = base3 + static_cast<uint64_t>(i) * 3ULL;
    const double sx = static_cast<double>(x_src[o + 0ULL]);
    const double sy = static_cast<double>(x_src[o + 1ULL]);
    const double sz = static_cast<double>(x_src[o + 2ULL]);
    const double tx = static_cast<double>(x_tgt[o + 0ULL]);
    const double ty = static_cast<double>(x_tgt[o + 1ULL]);
    const double tz = static_cast<double>(x_tgt[o + 2ULL]);
    if (!df_isfinite_f64(sx) || !df_isfinite_f64(sy) || !df_isfinite_f64(sz) ||
        !df_isfinite_f64(tx) || !df_isfinite_f64(ty) || !df_isfinite_f64(tz)) {
      continue;
    }
    const double dpx = w * (sx - pbx), dpy = w * (sy - pby), dpz = w * (sz - pbz);
    const double dqx = (tx - qbx), dqy = (ty - qby), dqz = (tz - qbz);
    h00 += dpx * dqx; h01 += dpx * dqy; h02 += dpx * dqz;
    h10 += dpy * dqx; h11 += dpy * dqy; h12 += dpy * dqz;
    h20 += dpz * dqx; h21 += dpz * dqy; h22 += dpz * dqz;
  }
  h00 = df_warp_sum_f64(h00); h01 = df_warp_sum_f64(h01); h02 = df_warp_sum_f64(h02);
  h10 = df_warp_sum_f64(h10); h11 = df_warp_sum_f64(h11); h12 = df_warp_sum_f64(h12);
  h20 = df_warp_sum_f64(h20); h21 = df_warp_sum_f64(h21); h22 = df_warp_sum_f64(h22);
  if (lane == 0u) {
    s_red[wid][0] = h00; s_red[wid][1] = h01; s_red[wid][2] = h02;
    s_red[wid][3] = h10; s_red[wid][4] = h11; s_red[wid][5] = h12;
    s_red[wid][6] = h20; s_red[wid][7] = h21; s_red[wid][8] = h22;
  }
  __syncthreads();

  if (tid == 0u) {
    double H[3][3] = {};
    for (int k = 0; k < 8; ++k) {
      H[0][0] += s_red[k][0]; H[0][1] += s_red[k][1]; H[0][2] += s_red[k][2];
      H[1][0] += s_red[k][3]; H[1][1] += s_red[k][4]; H[1][2] += s_red[k][5];
      H[2][0] += s_red[k][6]; H[2][1] += s_red[k][7]; H[2][2] += s_red[k][8];
    }
    double fro2 = 0.0;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) fro2 += H[r][c] * H[r][c];
    }
    const double h_fro = sqrt(fro2);
    if (!(h_fro > 1e-30) || !df_isfinite_f64(h_fro)) {
      s_R[0] = 1.0; s_R[1] = 0.0; s_R[2] = 0.0;
      s_R[3] = 0.0; s_R[4] = 1.0; s_R[5] = 0.0;
      s_R[6] = 0.0; s_R[7] = 0.0; s_R[8] = 1.0;
    } else {
      const double inv_f = 1.0 / h_fro;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) H[r][c] *= inv_f;
      }
      // Symmetric G = H^T * H in FP64 registers (G = V S^2 V^T).
      double G[3][3] = {};
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          G[i][j] = H[0][i] * H[0][j] + H[1][i] * H[1][j] + H[2][i] * H[2][j];
        }
      }
      double V[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
      constexpr int kP[3] = {0, 0, 1};
      constexpr int kQ[3] = {1, 2, 2};
      for (int sweep = 0; sweep < 12; ++sweep) {
        for (int pair = 0; pair < 3; ++pair) {
          const int p = kP[pair];
          const int q = kQ[pair];
          const double apq = G[p][q];
          const double scale_pq = fmax(1.0, fabs(G[p][p]) + fabs(G[q][q]));
          if (fabs(apq) <= 1e-15 * scale_pq) continue;
          const double tau = (G[q][q] - G[p][p]) / (2.0 * apq);
          const double t = (tau >= 0.0)
                               ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                               : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
          const double c = 1.0 / sqrt(1.0 + t * t);
          const double s = t * c;
          const double gpp = G[p][p];
          const double gqq = G[q][q];
          G[p][p] = c * c * gpp - 2.0 * s * c * apq + s * s * gqq;
          G[q][q] = s * s * gpp + 2.0 * s * c * apq + c * c * gqq;
          G[p][q] = 0.0;
          G[q][p] = 0.0;
          const int r = 3 - p - q;
          const double grp = G[r][p];
          const double grq = G[r][q];
          G[r][p] = G[p][r] = c * grp - s * grq;
          G[r][q] = G[q][r] = s * grp + c * grq;
          for (int i = 0; i < 3; ++i) {
            const double vip = V[i][p];
            const double viq = V[i][q];
            V[i][p] = c * vip - s * viq;
            V[i][q] = s * vip + c * viq;
          }
        }
      }
      // Sort eigenpairs descending: eig[0] >= eig[1] >= eig[2].
      double eig[3] = {G[0][0], G[1][1], G[2][2]};
      int ord[3] = {0, 1, 2};
      if (eig[ord[1]] > eig[ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
      if (eig[ord[2]] > eig[ord[1]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
      if (eig[ord[1]] > eig[ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }

      double v0[3] = {V[0][ord[0]], V[1][ord[0]], V[2][ord[0]]};
      double v1[3] = {V[0][ord[1]], V[1][ord[1]], V[2][ord[1]]};
      df_vec3_normalize_f64(v0);
      const double d01 = df_vec3_dot_f64(v0, v1);
      v1[0] -= d01 * v0[0]; v1[1] -= d01 * v0[1]; v1[2] -= d01 * v0[2];
      df_vec3_normalize_f64(v1);
      double v2[3];
      df_vec3_cross_f64(v0, v1, v2);  // det(V) = +1 guaranteed.

      double b0[3] = {
          H[0][0] * v0[0] + H[0][1] * v0[1] + H[0][2] * v0[2],
          H[1][0] * v0[0] + H[1][1] * v0[1] + H[1][2] * v0[2],
          H[2][0] * v0[0] + H[2][1] * v0[1] + H[2][2] * v0[2]};
      double b1[3] = {
          H[0][0] * v1[0] + H[0][1] * v1[1] + H[0][2] * v1[2],
          H[1][0] * v1[0] + H[1][1] * v1[1] + H[1][2] * v1[2],
          H[2][0] * v1[0] + H[2][1] * v1[1] + H[2][2] * v1[2]};

      double u0[3];
      const double n0 = sqrt(df_vec3_dot_f64(b0, b0));
      if (n0 > 1e-12) {
        const double inv = 1.0 / n0;
        u0[0] = b0[0] * inv; u0[1] = b0[1] * inv; u0[2] = b0[2] * inv;
      } else {
        u0[0] = 1.0; u0[1] = 0.0; u0[2] = 0.0;
      }
      const double du = df_vec3_dot_f64(u0, b1);
      double u1[3] = {b1[0] - du * u0[0], b1[1] - du * u0[1], b1[2] - du * u0[2]};
      const double n1 = sqrt(df_vec3_dot_f64(u1, u1));
      if (n1 > 1e-12) {
        const double inv = 1.0 / n1;
        u1[0] *= inv; u1[1] *= inv; u1[2] *= inv;
      } else {
        const double ref[3] = {(fabs(u0[0]) < 0.9) ? 1.0 : 0.0,
                               (fabs(u0[0]) < 0.9) ? 0.0 : 1.0,
                               0.0};
        const double dr = df_vec3_dot_f64(u0, ref);
        u1[0] = ref[0] - dr * u0[0];
        u1[1] = ref[1] - dr * u0[1];
        u1[2] = ref[2] - dr * u0[2];
        df_vec3_normalize_f64(u1);
      }
      double u2[3];
      df_vec3_cross_f64(u0, u1, u2);  // det(U) = +1 => det(R = V * U^T) = +1 (exact SO(3) optimal!).

      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          s_R[r * 3 + c] =
              v0[r] * u0[c] + v1[r] * u1[c] + v2[r] * u2[c];
        }
      }
    }
  }
  __syncthreads();

  // Pass 3: apply rigid transform x_aligned = R * (x_src - p_bar) + q_bar (alias-safe).
  const double r00 = s_R[0], r01 = s_R[1], r02 = s_R[2];
  const double r10 = s_R[3], r11 = s_R[4], r12 = s_R[5];
  const double r20 = s_R[6], r21 = s_R[7], r22 = s_R[8];
  for (uint32_t i = tid; i < N; i += 256u) {
    const uint64_t o = base3 + static_cast<uint64_t>(i) * 3ULL;
    const double dx = static_cast<double>(x_src[o + 0ULL]) - pbx;
    const double dy = static_cast<double>(x_src[o + 1ULL]) - pby;
    const double dz = static_cast<double>(x_src[o + 2ULL]) - pbz;
    x_aligned[o + 0ULL] = static_cast<float>(r00 * dx + r01 * dy + r02 * dz + qbx);
    x_aligned[o + 1ULL] = static_cast<float>(r10 * dx + r11 * dy + r12 * dz + qby);
    x_aligned[o + 2ULL] = static_cast<float>(r20 * dx + r21 * dy + r22 * dz + qbz);
  }
}

}  // namespace

int32_t pf_diff_unpack_llbh_to_bhll_launch(
    const void* src_llbh,
    void* dst_bhll,
    uint32_t num_blocks,
    uint32_t H_s,
    uint32_t L,
    cudaStream_t stream) noexcept {
  if (num_blocks == 0u || H_s == 0u || L == 0u) return AFM_PF_OK;
  if (!src_llbh || !dst_bhll) return AFM_PF_ERR_INVALID_ARG;
  diff_unpack_llbh_to_bhll_kernel<<<df_grid_256(static_cast<uint64_t>(num_blocks) * H_s * L * L), 256u, 0, stream>>>(
      static_cast<const bf*>(src_llbh), static_cast<bf*>(dst_bhll), num_blocks, H_s, L);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_fold_extra_and_mask_bf16_launch(
    void* bias_bhll,
    uint32_t num_blocks,
    uint32_t H_s,
    uint32_t L,
    const void* extra_attn_bias,
    uint8_t extra_bias_is_bf16,
    const uint8_t* seq_mask_u8,
    const uint8_t* pair_mask_2d_u8,
    float mask_bias,
    cudaStream_t stream) noexcept {
  if (num_blocks == 0u || H_s == 0u || L == 0u) return AFM_PF_OK;
  if (!extra_attn_bias && !seq_mask_u8 && !pair_mask_2d_u8) return AFM_PF_OK;
  if (!bias_bhll) return AFM_PF_ERR_INVALID_ARG;
  const float eff_mask_bias = (mask_bias != 0.0f) ? mask_bias : -1e9f;
  diff_fold_extra_and_mask_bf16_kernel<<<df_grid_256(static_cast<uint64_t>(L) * L), 256u, 0, stream>>>(
      static_cast<bf*>(bias_bhll), num_blocks, H_s, L,
      extra_attn_bias, extra_bias_is_bf16, seq_mask_u8, pair_mask_2d_u8, eff_mask_bias);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_kabsch_align_fwd_launch(
    const float* x_src,
    const float* x_tgt,
    const float* weights,
    float* x_aligned,
    uint32_t B,
    uint32_t N,
    cudaStream_t stream) noexcept {
  if (B == 0u || N == 0u) return AFM_PF_OK;
  if (!x_src || !x_tgt || !x_aligned) return AFM_PF_ERR_INVALID_ARG;
  diff_kabsch_align_fp64_kernel<<<B, 256u, 0, stream>>>(
      x_src, x_tgt, weights, x_aligned, N);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

// ---------------------------------------------------------------------------
// Wave 13: Split EDM V2 PRE Kernel (SE(3) Centering/Aug + Noise + c_in Scale)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float df_edm_pre_noise_elem(
    uint32_t sk0, uint32_t sk1, const float* __restrict__ noise_in, uint64_t idx) {
  if (noise_in) return noise_in[idx];
  float z0 = 0.0f, z1 = 0.0f;
  df_threefry_box_muller(sk0, sk1, idx >> 1u, z0, z1);
  return ((idx & 1ULL) == 0ULL) ? z0 : z1;
}

__global__ void __launch_bounds__(256) diff_edm_pre_v2_se3_kernel(
    const float* __restrict__ sigmas,
    const float* __restrict__ gammas,
    const uint32_t* __restrict__ step_idx_ptr,
    const float* __restrict__ x_in,
    const float* __restrict__ noise_in,
    const float* __restrict__ aug_rot,
    const float* __restrict__ aug_trans,
    const float* __restrict__ atom_weights,
    float* __restrict__ x_aug_out,
    float* __restrict__ x_noisy_in_out,
    float* __restrict__ t_hat_out,
    uint32_t N_atoms,
    uint32_t num_steps,
    uint32_t step_idx_imm,
    uint32_t seed_k0,
    uint32_t seed_k1,
    uint32_t flags,
    float noise_scale,
    float gamma0,
    float gamma_min,
    uint32_t gamma_policy,
    float sigma_data) {
  const uint32_t b = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t k_raw = step_idx_ptr ? *step_idx_ptr : step_idx_imm;
  const uint32_t k = (num_steps > 0u && k_raw >= num_steps) ? (num_steps - 1u) : k_raw;
  const float t = sigmas[k];
  const float t_next = sigmas[k + 1u];
  const float t_sel = (gamma_policy == 1u) ? t_next : t;
  const float gamma = gammas ? gammas[k] : ((gamma0 > 0.0f && t_sel > gamma_min) ? gamma0 : 0.0f);
  const float t_hat = t * (1.0f + gamma);
  const float var_delta = (gamma > 0.0f) ? fmaxf(fmaf(t_hat, t_hat, -t * t), 0.0f) : 0.0f;
  const float std = (gamma > 0.0f) ? (noise_scale * sqrtf(var_delta)) : 0.0f;
  const bool do_center = (flags & AFM_EDM_PRE_CENTER) != 0u;
  const bool scale_cin = (flags & AFM_EDM_PRE_SCALE_C_IN) != 0u;
  const float c_in = scale_cin ? rsqrtf(fmaf(t_hat, t_hat, sigma_data * sigma_data)) : 1.0f;

  if (t_hat_out && b == 0u && tid == 0u) *t_hat_out = t_hat;

  __shared__ double s_red[4][8];
  __shared__ double s_mean[3];
  const uint64_t b_atom0 = static_cast<uint64_t>(b) * N_atoms;
  const uint64_t b_elem0 = b_atom0 * 3ULL;

  if (do_center) {
    double mx = 0.0, my = 0.0, mz = 0.0, ws = 0.0;
    for (uint32_t i = tid; i < N_atoms; i += 256u) {
      const float w = atom_weights ? atom_weights[b_atom0 + i] : 1.0f;
      const double wd = static_cast<double>(w);
      const uint64_t off = b_elem0 + static_cast<uint64_t>(i) * 3ULL;
      mx += wd * static_cast<double>(x_in[off + 0ULL]);
      my += wd * static_cast<double>(x_in[off + 1ULL]);
      mz += wd * static_cast<double>(x_in[off + 2ULL]);
      ws += wd;
    }
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      mx += __shfl_down_sync(0xffffffffu, mx, offset);
      my += __shfl_down_sync(0xffffffffu, my, offset);
      mz += __shfl_down_sync(0xffffffffu, mz, offset);
      ws += __shfl_down_sync(0xffffffffu, ws, offset);
    }
    if (lane == 0u) {
      s_red[0][warp] = mx;
      s_red[1][warp] = my;
      s_red[2][warp] = mz;
      s_red[3][warp] = ws;
    }
    __syncthreads();
    if (warp == 0u) {
      mx = (lane < 8u) ? s_red[0][lane] : 0.0;
      my = (lane < 8u) ? s_red[1][lane] : 0.0;
      mz = (lane < 8u) ? s_red[2][lane] : 0.0;
      ws = (lane < 8u) ? s_red[3][lane] : 0.0;
      #pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        mx += __shfl_down_sync(0xffffffffu, mx, offset);
        my += __shfl_down_sync(0xffffffffu, my, offset);
        mz += __shfl_down_sync(0xffffffffu, mz, offset);
        ws += __shfl_down_sync(0xffffffffu, ws, offset);
      }
      if (lane == 0u) {
        const double inv_w = (ws > 0.0) ? (1.0 / ws) : 0.0;
        s_mean[0] = mx * inv_w;
        s_mean[1] = my * inv_w;
        s_mean[2] = mz * inv_w;
      }
    }
  } else if (tid == 0u) {
    s_mean[0] = 0.0;
    s_mean[1] = 0.0;
    s_mean[2] = 0.0;
  }
  __syncthreads();

  const double mean_x = s_mean[0], mean_y = s_mean[1], mean_z = s_mean[2];
  float r00 = 1.0f, r01 = 0.0f, r02 = 0.0f;
  float r10 = 0.0f, r11 = 1.0f, r12 = 0.0f;
  float r20 = 0.0f, r21 = 0.0f, r22 = 1.0f;
  if (aug_rot) {
    const float* R = aug_rot + static_cast<uint64_t>(b) * 9ULL;
    r00 = R[0]; r01 = R[1]; r02 = R[2];
    r10 = R[3]; r11 = R[4]; r12 = R[5];
    r20 = R[6]; r21 = R[7]; r22 = R[8];
  }
  const float tx = aug_trans ? aug_trans[static_cast<uint64_t>(b) * 3ULL + 0ULL] : 0.0f;
  const float ty = aug_trans ? aug_trans[static_cast<uint64_t>(b) * 3ULL + 1ULL] : 0.0f;
  const float tz = aug_trans ? aug_trans[static_cast<uint64_t>(b) * 3ULL + 2ULL] : 0.0f;
  uint32_t sk0 = 0u, sk1 = 0u;
  if (std > 0.0f && !noise_in) {
    df_threefry2x32(seed_k0, seed_k1, 0u, k, sk0, sk1);
  }

  for (uint32_t i = tid; i < N_atoms; i += 256u) {
    const uint64_t off = b_elem0 + static_cast<uint64_t>(i) * 3ULL;
    const float px = static_cast<float>(static_cast<double>(x_in[off + 0ULL]) - mean_x);
    const float py = static_cast<float>(static_cast<double>(x_in[off + 1ULL]) - mean_y);
    const float pz = static_cast<float>(static_cast<double>(x_in[off + 2ULL]) - mean_z);
    float rx = r00 * px + r01 * py + r02 * pz + tx;
    float ry = r10 * px + r11 * py + r12 * pz + ty;
    float rz = r20 * px + r21 * py + r22 * pz + tz;
    if (std > 0.0f) {
      rx = fmaf(std, df_edm_pre_noise_elem(sk0, sk1, noise_in, off + 0ULL), rx);
      ry = fmaf(std, df_edm_pre_noise_elem(sk0, sk1, noise_in, off + 1ULL), ry);
      rz = fmaf(std, df_edm_pre_noise_elem(sk0, sk1, noise_in, off + 2ULL), rz);
    }
    x_aug_out[off + 0ULL] = rx;
    x_aug_out[off + 1ULL] = ry;
    x_aug_out[off + 2ULL] = rz;
    if (x_noisy_in_out) {
      x_noisy_in_out[off + 0ULL] = c_in * rx;
      x_noisy_in_out[off + 1ULL] = c_in * ry;
      x_noisy_in_out[off + 2ULL] = c_in * rz;
    }
  }
}

__global__ void __launch_bounds__(256) diff_edm_scale_cin_kernel(
    const float* __restrict__ sigmas,
    const float* __restrict__ gammas,
    const uint32_t* __restrict__ step_idx_ptr,
    const float* __restrict__ x_aug,
    float* __restrict__ x_noisy_in_out,
    uint64_t num_elems,
    uint32_t num_steps,
    uint32_t step_idx_imm,
    float gamma0,
    float gamma_min,
    uint32_t gamma_policy,
    float sigma_data) {
  const uint32_t k_raw = step_idx_ptr ? *step_idx_ptr : step_idx_imm;
  const uint32_t k = (num_steps > 0u && k_raw >= num_steps) ? (num_steps - 1u) : k_raw;
  const float t = sigmas[k];
  const float t_next = sigmas[k + 1u];
  const float t_sel = (gamma_policy == 1u) ? t_next : t;
  const float gamma = gammas ? gammas[k] : ((gamma0 > 0.0f && t_sel > gamma_min) ? gamma0 : 0.0f);
  const float t_hat = t * (1.0f + gamma);
  const float c_in = rsqrtf(fmaf(t_hat, t_hat, sigma_data * sigma_data));
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       i < num_elems; i += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    x_noisy_in_out[i] = c_in * x_aug[i];
  }
}

int32_t pf_diff_edm_pre_v2_backend(
    const AfmPfDiffEdmPreV2Args* args, void* stream) noexcept {
  if (!args || !args->sigmas || !args->x_in || !args->x_aug_out) return AFM_PF_ERR_INVALID_ARG;
  if (args->num_elems == 0ULL) return AFM_PF_OK;
  auto s = static_cast<cudaStream_t>(stream);
  const bool do_center = (args->flags & AFM_EDM_PRE_CENTER) != 0u;
  const bool scale_cin = (args->flags & AFM_EDM_PRE_SCALE_C_IN) != 0u;
  const bool has_se3 = do_center || (args->aug_rot != nullptr) || (args->aug_trans != nullptr);
  if (has_se3) {
    diff_edm_pre_v2_se3_kernel<<<args->B, 256u, 0, s>>>(
        args->sigmas, args->gammas, args->step_idx_ptr,
        args->x_in, args->noise, args->aug_rot, args->aug_trans, args->atom_weights,
        args->x_aug_out, args->x_noisy_in_out, args->t_hat_out,
        args->N_atoms, args->num_steps, args->step_idx_imm,
        args->seed_k0, args->seed_k1, args->flags,
        args->noise_scale, args->gamma0, args->gamma_min, args->gamma_policy, args->sigma_data);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }
  PfDiffEdmStepParams p{};
  p.num_elems = args->num_elems;
  p.num_steps = args->num_steps;
  p.phase = AFM_DIFF_EDM_PRE_NOISE;
  p.step_idx_imm = args->step_idx_imm;
  p.seed_k0 = args->seed_k0;
  p.seed_k1 = args->seed_k1;
  p.noise_scale = args->noise_scale;
  p.step_idx_ptr = args->step_idx_ptr;
  p.sigmas = args->sigmas;
  p.gammas = args->gammas;
  p.noise = args->noise;
  p.gamma0 = args->gamma0;
  p.gamma_min = args->gamma_min;
  p.gamma_policy = args->gamma_policy;
  const int32_t rc = pf_diff_edm_step_update_launch(
      p, args->x_in, nullptr, args->x_aug_out, args->t_hat_out, s);
  if (rc != AFM_PF_OK) return rc;
  if (scale_cin) {
    diff_edm_scale_cin_kernel<<<df_grid_256(args->num_elems), 256u, 0, s>>>(
        args->sigmas, args->gammas, args->step_idx_ptr, args->x_aug_out, args->x_noisy_in_out,
        args->num_elems, args->num_steps, args->step_idx_imm,
        args->gamma0, args->gamma_min, args->gamma_policy, args->sigma_data);
    return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
  }
  return AFM_PF_OK;
}

// ---------------------------------------------------------------------------
// Wave 16-B: POKO #213 sm_120a cuBLASLt Tile 20/24 Heuristic Cache,
//            Odd-L Even-Grid Pad/Unpad, Exact-Zero Dead-Weight Check,
//            Grouped AdaLN Conditioning Projections, & CUDA 12.4+/13.0
//            Conditional WHILE Graph Hooks
// ---------------------------------------------------------------------------

namespace {

inline bool df_tile_cache_env_enabled_once() noexcept {
  static std::atomic<int> cached{-1};
  int cur = cached.load(std::memory_order_acquire);
  if (cur >= 0) return cur != 0;
#if AFM_DIFF_HAS_ENV_HELPER
  const char* raw = ariax_formers::afm_getenv("AFM_DIFF_TILE_CACHE", nullptr);
#else
  const char* raw = std::getenv("AFM_DIFF_TILE_CACHE");
#endif
  int val = 1;
  if (raw && (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 ||
              std::strcmp(raw, "FALSE") == 0 || std::strcmp(raw, "off") == 0 ||
              std::strcmp(raw, "OFF") == 0)) {
    val = 0;
  }
  cached.store(val, std::memory_order_release);
  return val != 0;
}

std::atomic<int> g_diff_tile_cache_override{-1};

inline bool df_is_tile_cache_enabled(bool capturing) noexcept {
  const int ov = g_diff_tile_cache_override.load(std::memory_order_acquire);
  if (ov >= 0) return ov != 0;
  // Never call getenv inside CUDA Graph capture.
  if (capturing) return true;
  return df_tile_cache_env_enabled_once();
}

__global__ void __launch_bounds__(256) diff_pad_rows_bf16_kernel(
    const bf* __restrict__ src,
    bf* __restrict__ dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C) {
  const uint64_t total = static_cast<uint64_t>(L_pad) * C;
  const bf z = df_f32_to_bf16(0.0f);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t r = static_cast<uint32_t>(idx / C);
    dst[idx] = (r < L) ? src[idx] : z;
  }
}

__global__ void __launch_bounds__(256) diff_unpad_rows_bf16_kernel(
    const bf* __restrict__ src,
    bf* __restrict__ dst,
    uint32_t L,
    uint32_t C) {
  const uint64_t total = static_cast<uint64_t>(L) * C;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    dst[idx] = src[idx];
  }
}

__global__ void __launch_bounds__(256) diff_pad_pair_bf16_kernel(
    const bf* __restrict__ src,
    bf* __restrict__ dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C) {
  const uint64_t row_pad = static_cast<uint64_t>(L_pad) * C;
  const uint64_t total = static_cast<uint64_t>(L_pad) * row_pad;
  const bf z = df_f32_to_bf16(0.0f);
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t i = static_cast<uint32_t>(idx / row_pad);
    const uint64_t rem = idx - static_cast<uint64_t>(i) * row_pad;
    const uint32_t j = static_cast<uint32_t>(rem / C);
    const uint32_t c = static_cast<uint32_t>(rem - static_cast<uint64_t>(j) * C);
    if (i < L && j < L) {
      dst[idx] = src[(static_cast<uint64_t>(i) * L + j) * C + c];
    } else {
      dst[idx] = z;
    }
  }
}

__global__ void __launch_bounds__(256) diff_unpad_pair_bf16_kernel(
    const bf* __restrict__ src,
    bf* __restrict__ dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C) {
  const uint64_t row = static_cast<uint64_t>(L) * C;
  const uint64_t total = static_cast<uint64_t>(L) * row;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < total; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    const uint32_t i = static_cast<uint32_t>(idx / row);
    const uint64_t rem = idx - static_cast<uint64_t>(i) * row;
    const uint32_t j = static_cast<uint32_t>(rem / C);
    const uint32_t c = static_cast<uint32_t>(rem - static_cast<uint64_t>(j) * C);
    dst[idx] = src[(static_cast<uint64_t>(i) * L_pad + j) * C + c];
  }
}

// Strict exact-zero check (max_abs == 0.0f equivalent on BF16 magnitudes; zero epsilon!).
__global__ void __launch_bounds__(256) diff_exact_zero_check_bf16_kernel(
    const uint16_t* __restrict__ w,
    uint64_t n,
    uint32_t* __restrict__ out_nonzero) {
  uint32_t local_nz = 0u;
  for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ULL + threadIdx.x;
       idx < n; idx += static_cast<uint64_t>(gridDim.x) * 256ULL) {
    if ((w[idx] & 0x7FFFu) != 0u) {
      local_nz = 1u;
      break;
    }
  }
#if defined(__CUDA_ARCH__)
  if (__syncthreads_or(local_nz != 0u) && threadIdx.x == 0u) {
    atomicOr(out_nonzero, 1u);
  }
#else
  if (local_nz != 0u && threadIdx.x == 0u) *out_nonzero = 1u;
#endif
}

#if defined(__linux__) && defined(__CUDACC__)
struct Diff200LtEntry {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr;
  cublasLtMatrixLayout_t b_desc = nullptr;
  cublasLtMatrixLayout_t c_desc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  uint8_t state = 0u;  // 0=building, 1=ready, 2=unsupported
  uint32_t chosen_tile_id = 0u;
};

struct Diff200LtTileCache {
  using FnCreate = cublasStatus_t (*)(cublasLtHandle_t*);
  using FnDescCreate = cublasStatus_t (*)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
  using FnDescDestroy = cublasStatus_t (*)(cublasLtMatmulDesc_t);
  using FnDescSetAttr = cublasStatus_t (*)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
  using FnLayoutCreate = cublasStatus_t (*)(cublasLtMatrixLayout_t*, cudaDataType, uint64_t, uint64_t, int64_t);
  using FnLayoutDestroy = cublasStatus_t (*)(cublasLtMatrixLayout_t);
  using FnPrefCreate = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
  using FnPrefDestroy = cublasStatus_t (*)(cublasLtMatmulPreference_t);
  using FnPrefSetAttr = cublasStatus_t (*)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
  using FnHeuristic = cublasStatus_t (*)(
      cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
      cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int,
      cublasLtMatmulHeuristicResult_t[], int*);
  using FnAlgoCfgGet = cublasStatus_t (*)(
      const cublasLtMatmulAlgo_t*, cublasLtMatmulAlgoConfigAttributes_t, void*, size_t, size_t*);
  using FnMatmul = cublasStatus_t (*)(
      cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t,
      const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t,
      void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

  std::mutex mu;
  std::atomic<bool> loaded{false};
  std::atomic<bool> load_failed{false};
  std::atomic<bool> dev_ready[32]{};
  cublasLtHandle_t handles[32]{};
  std::map<PfDiffLtAlgoKey, Diff200LtEntry> cache;

  FnCreate create = nullptr;
  FnDescCreate desc_create = nullptr;
  FnDescDestroy desc_destroy = nullptr;
  FnDescSetAttr desc_set_attr = nullptr;
  FnLayoutCreate layout_create = nullptr;
  FnLayoutDestroy layout_destroy = nullptr;
  FnPrefCreate pref_create = nullptr;
  FnPrefDestroy pref_destroy = nullptr;
  FnPrefSetAttr pref_set_attr = nullptr;
  FnHeuristic heuristic = nullptr;
  FnAlgoCfgGet algo_cfg_get = nullptr;
  FnMatmul matmul = nullptr;

  static Diff200LtTileCache& instance() noexcept {
    static Diff200LtTileCache inst;
    return inst;
  }

  bool bind(void* lib) noexcept {
    auto sym = [&](const char* n) -> void* { return dlsym(lib, n); };
    create = reinterpret_cast<FnCreate>(sym("cublasLtCreate"));
    desc_create = reinterpret_cast<FnDescCreate>(sym("cublasLtMatmulDescCreate"));
    desc_destroy = reinterpret_cast<FnDescDestroy>(sym("cublasLtMatmulDescDestroy"));
    desc_set_attr = reinterpret_cast<FnDescSetAttr>(sym("cublasLtMatmulDescSetAttribute"));
    layout_create = reinterpret_cast<FnLayoutCreate>(sym("cublasLtMatrixLayoutCreate"));
    layout_destroy = reinterpret_cast<FnLayoutDestroy>(sym("cublasLtMatrixLayoutDestroy"));
    pref_create = reinterpret_cast<FnPrefCreate>(sym("cublasLtMatmulPreferenceCreate"));
    pref_destroy = reinterpret_cast<FnPrefDestroy>(sym("cublasLtMatmulPreferenceDestroy"));
    pref_set_attr = reinterpret_cast<FnPrefSetAttr>(sym("cublasLtMatmulPreferenceSetAttribute"));
    heuristic = reinterpret_cast<FnHeuristic>(sym("cublasLtMatmulAlgoGetHeuristic"));
    algo_cfg_get = reinterpret_cast<FnAlgoCfgGet>(sym("cublasLtMatmulAlgoConfigGetAttribute"));
    matmul = reinterpret_cast<FnMatmul>(sym("cublasLtMatmul"));
    return create && desc_create && desc_destroy && desc_set_attr &&
           layout_create && layout_destroy && pref_create && pref_destroy &&
           pref_set_attr && heuristic && algo_cfg_get && matmul;
  }

  bool ensure_ready(int dev, bool capturing) noexcept {
    if (dev < 0 || dev >= 32) return false;
    if (dev_ready[dev].load(std::memory_order_acquire)) return true;
    if (load_failed.load(std::memory_order_acquire)) return false;
    if (!loaded.load(std::memory_order_acquire)) {
      if (capturing) return false;
      std::lock_guard<std::mutex> lk(mu);
      if (!loaded.load(std::memory_order_relaxed)) {
        bool ok = bind(RTLD_DEFAULT);
        if (!ok) {
          static constexpr const char* kLibs[] = {
              "libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
          for (const char* name : kLibs) {
            void* lib = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (lib && bind(lib)) {
              ok = true;
              break;
            }
          }
        }
        if (!ok) {
          load_failed.store(true, std::memory_order_release);
          return false;
        }
        loaded.store(true, std::memory_order_release);
      }
    }
    std::lock_guard<std::mutex> lk(mu);
    if (handles[dev] != nullptr) {
      dev_ready[dev].store(true, std::memory_order_release);
      return true;
    }
    if (capturing) return false;
    if (create(&handles[dev]) != CUBLAS_STATUS_SUCCESS) {
      handles[dev] = nullptr;
      return false;
    }
    dev_ready[dev].store(true, std::memory_order_release);
    return true;
  }
};

inline bool df_lt_ranges_overlap(
    const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0ULL || bb == 0ULL) return false;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  return (pa < pb + bb) && (pb < pa + ab);
}

inline bool df_lt_time_ms(
    Diff200LtTileCache& api, cublasLtHandle_t lh, const Diff200LtEntry& e,
    const cublasLtMatmulAlgo_t& algo, const float* alpha, const float* beta,
    const void* A, const void* B, void* C,
    void* ws, size_t ws_bytes, cudaStream_t stream, float* out_ms, int n_iters = 4) noexcept {
  if (api.matmul(lh, e.desc, alpha, B, e.a_desc, A, e.b_desc,
                 beta, C, e.c_desc, C, e.c_desc, &algo, ws, ws_bytes, stream) !=
      CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  if (cudaEventCreate(&e0) != cudaSuccess) return false;
  if (cudaEventCreate(&e1) != cudaSuccess) {
    cudaEventDestroy(e0);
    return false;
  }
  bool ok = (cudaEventRecord(e0, stream) == cudaSuccess);
  for (int it = 0; ok && it < n_iters; ++it) {
    ok = (api.matmul(lh, e.desc, alpha, B, e.a_desc, A, e.b_desc,
                     beta, C, e.c_desc, C, e.c_desc, &algo, ws, ws_bytes, stream) ==
          CUBLAS_STATUS_SUCCESS);
  }
  if (ok) ok = (cudaEventRecord(e1, stream) == cudaSuccess);
  if (ok) ok = (cudaEventSynchronize(e1) == cudaSuccess);
  if (ok) ok = (cudaEventElapsedTime(out_ms, e0, e1) == cudaSuccess);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ok;
}
#endif  // __linux__ && __CUDACC__

#if defined(__CUDACC__) && (CUDART_VERSION >= 12040)
__global__ void __launch_bounds__(1) diff_while_graph_step_check_kernel(
    const uint32_t* __restrict__ step_idx_ptr,
    uint32_t max_steps,
    cudaGraphConditionalHandle handle) {
#if defined(__CUDA_ARCH__)
  const uint32_t k = step_idx_ptr ? *step_idx_ptr : max_steps;
  cudaGraphSetConditional(handle, (k < max_steps) ? 1u : 0u);
#else
  (void)step_idx_ptr;
  (void)max_steps;
  (void)handle;
#endif
}
#endif  // __CUDACC__ && CUDART_VERSION >= 12040

}  // namespace

void pf_diff_set_tile_cache_enabled(int enabled) noexcept {
  g_diff_tile_cache_override.store(enabled ? 1 : 0, std::memory_order_release);
}

uint32_t pf_diff_lt_tile_cache_size() noexcept {
#if defined(__linux__) && defined(__CUDACC__)
  Diff200LtTileCache& api = Diff200LtTileCache::instance();
  std::lock_guard<std::mutex> lk(api.mu);
  return static_cast<uint32_t>(api.cache.size());
#else
  return 0u;
#endif
}

int32_t pf_diff_lt_select_and_gemm(
    int32_t dev,
    int32_t arch_id,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dtype,
    int32_t transA,
    int32_t transB,
    const void* A,
    int32_t lda,
    const void* B,
    int32_t ldb,
    void* C,
    int32_t ldc,
    float alpha,
    float beta,
    void* ws,
    uint64_t ws_bytes,
    cudaStream_t stream) noexcept {
#if defined(__linux__) && defined(__CUDACC__)
  if (M <= 0 || N <= 0 || K <= 0 || !A || !B || !C || !ws ||
      ws_bytes < AFM_PF_CUBLAS_WS_BYTES || dev < 0 || dev >= 32) {
    return AFM_PF_ERR_UNSUPPORTED;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone);
  if (!df_is_tile_cache_enabled(capturing)) return AFM_PF_ERR_UNSUPPORTED;
  // Strictly exact BF16xBF16->FP32 accumulation in the tile 20/24 heuristic cache.
  if (dtype != 0 || beta != 0.0f) return AFM_PF_ERR_UNSUPPORTED;
  Diff200LtTileCache& api = Diff200LtTileCache::instance();
  if (!api.ensure_ready(dev, capturing)) return AFM_PF_ERR_UNSUPPORTED;

  const PfDiffLtAlgoKey key{dev, M, N, K, dtype, transA, transB, arch_id, lda, ldb, ldc};
  // Thread-local O(1) Ready-only fast cache (zero mutex locks, zero allocations, 100% capture-safe).
  struct TlDfLtSlot {
    bool valid = false;
    PfDiffLtAlgoKey key{};
    Diff200LtEntry entry{};
  };
  thread_local TlDfLtSlot tl_slots[16];
  const uint32_t tl_idx =
      (static_cast<uint32_t>(M) * 2654435761u ^ static_cast<uint32_t>(N) * 40503u ^
       static_cast<uint32_t>(K) * 12289u ^ static_cast<uint32_t>(dev)) & 15u;
  Diff200LtEntry entry{};
  bool have_ready = false;
  bool should_build = false;
  if (tl_slots[tl_idx].valid && tl_slots[tl_idx].key == key) {
    entry = tl_slots[tl_idx].entry;
    have_ready = true;
  } else {
    std::lock_guard<std::mutex> lk(api.mu);
    const auto it = api.cache.find(key);
    if (it != api.cache.end()) {
      if (it->second.state == 1u) {
        entry = it->second;
        have_ready = true;
        tl_slots[tl_idx] = {true, key, entry};
      } else {
        return AFM_PF_ERR_UNSUPPORTED;
      }
    } else if (!capturing) {
      Diff200LtEntry building{};
      building.state = 0u;
      api.cache[key] = building;
      should_build = true;
    } else {
      return AFM_PF_ERR_UNSUPPORTED;
    }
  }

  const size_t max_ws = static_cast<size_t>(std::min<uint64_t>(ws_bytes, AFM_PF_CUBLAS_WS_BYTES));
  if (should_build) {
    Diff200LtEntry np{};
    np.state = 2u;
    cublasOperation_t op_a = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtHandle_t lh = api.handles[dev];
    const uint64_t a_rows = transB ? static_cast<uint64_t>(K) : static_cast<uint64_t>(N);
    const uint64_t a_cols = transB ? static_cast<uint64_t>(N) : static_cast<uint64_t>(K);
    const uint64_t b_rows = transA ? static_cast<uint64_t>(M) : static_cast<uint64_t>(K);
    const uint64_t b_cols = transA ? static_cast<uint64_t>(K) : static_cast<uint64_t>(M);
    bool ok =
        (api.desc_create(&np.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) &&
        (api.desc_set_attr(np.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) == CUBLAS_STATUS_SUCCESS) &&
        (api.desc_set_attr(np.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) == CUBLAS_STATUS_SUCCESS) &&
        (api.layout_create(&np.a_desc, CUDA_R_16BF, a_rows, a_cols, ldb) == CUBLAS_STATUS_SUCCESS) &&
        (api.layout_create(&np.b_desc, CUDA_R_16BF, b_rows, b_cols, lda) == CUBLAS_STATUS_SUCCESS) &&
        (api.layout_create(&np.c_desc, CUDA_R_16BF, static_cast<uint64_t>(N), static_cast<uint64_t>(M), ldc) == CUBLAS_STATUS_SUCCESS) &&
        (api.pref_create(&pref) == CUBLAS_STATUS_SUCCESS) &&
        (api.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)) == CUBLAS_STATUS_SUCCESS);

    // Query up to 64 heuristic algos so small-M (M <= 512) sees small tiles + split-K > 1,
    // and Blackwell sm_120a sees tiles 20/24 (strictly BF16 x BF16 -> FP32).
    const bool is_small_m = (M <= 512);
    const int req_n = is_small_m ? 64 : 16;
    cublasLtMatmulHeuristicResult_t hres[64];
    int n_found = 0;
    if (ok) {
      ok = (api.heuristic(lh, np.desc, np.a_desc, np.b_desc,
                          np.c_desc, np.c_desc, pref, req_n, hres, &n_found) == CUBLAS_STATUS_SUCCESS) &&
           (n_found > 0);
    }
    if (ok) {
      int idx_best = -1;
      uint32_t tile_ids[64]{};
      int splitk_vals[64]{};
      int idx_t20 = -1;
      int idx_t24 = -1;
      for (int i = 0; i < n_found; ++i) {
        if (hres[i].state != CUBLAS_STATUS_SUCCESS || hres[i].workspaceSize > max_ws) continue;
        if (idx_best < 0) idx_best = i;
        size_t sz = 0u;
        if (api.algo_cfg_get(&hres[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                             &tile_ids[i], sizeof(tile_ids[i]), &sz) == CUBLAS_STATUS_SUCCESS) {
          if (tile_ids[i] == 20u && idx_t20 < 0) idx_t20 = i;
          if (tile_ids[i] == 24u && idx_t24 < 0) idx_t24 = i;
        }
        int sk = 1;
        if (api.algo_cfg_get(&hres[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                             &sk, sizeof(sk), &sz) == CUBLAS_STATUS_SUCCESS) {
          splitk_vals[i] = (sk >= 1) ? sk : 1;
        } else {
          splitk_vals[i] = 1;
        }
      }
      if (idx_best < 0) {
        ok = false;
      } else {
        const uint64_t a_bytes = static_cast<uint64_t>(b_cols) * static_cast<uint64_t>(lda) * 2ULL;
        const uint64_t b_bytes = static_cast<uint64_t>(a_cols) * static_cast<uint64_t>(ldb) * 2ULL;
        const uint64_t c_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(ldc) * 2ULL;
        const bool can_time =
            !capturing &&
            !df_lt_ranges_overlap(C, c_bytes, A, a_bytes) &&
            !df_lt_ranges_overlap(C, c_bytes, B, b_bytes);
        if (can_time && (is_small_m || (arch_id >= 120 && (idx_t20 >= 0 || idx_t24 >= 0)))) {
          int cands[12];
          int n_cands = 0;
          auto add_cand = [&](int idx) {
            if (idx < 0 || n_cands >= 12) return;
            for (int k = 0; k < n_cands; ++k) {
              if (cands[k] == idx) return;
            }
            cands[n_cands++] = idx;
          };
          add_cand(idx_best);
          add_cand(idx_t20);
          add_cand(idx_t24);
          if (is_small_m) {
            // Surface split-K > 1 candidates across {2, 4, 8, 16} + distinct small-M tile IDs.
            const int target_sk[4] = {2, 4, 8, 16};
            for (int t = 0; t < 4; ++t) {
              for (int i = 0; i < n_found; ++i) {
                if (hres[i].state == CUBLAS_STATUS_SUCCESS && hres[i].workspaceSize <= max_ws &&
                    splitk_vals[i] == target_sk[t]) {
                  add_cand(i);
                  break;
                }
              }
            }
            for (int i = 0; i < n_found && n_cands < 12; ++i) {
              if (hres[i].state != CUBLAS_STATUS_SUCCESS || hres[i].workspaceSize > max_ws) continue;
              bool seen_tile = false;
              for (int k = 0; k < n_cands; ++k) {
                if (tile_ids[cands[k]] == tile_ids[i] && splitk_vals[cands[k]] == splitk_vals[i]) {
                  seen_tile = true;
                  break;
                }
              }
              if (!seen_tile) add_cand(i);
            }
          }
          float best_ms = 1e30f;
          const int n_iters = is_small_m ? 4 : 2;
          for (int ci = 0; ci < n_cands; ++ci) {
            const int idx = cands[ci];
            float ms = 0.0f;
            if (df_lt_time_ms(api, lh, np, hres[idx].algo, &alpha, &beta,
                              A, B, C, ws, max_ws, stream, &ms, n_iters) && ms < best_ms) {
              best_ms = ms;
              idx_best = idx;
            }
          }
        }
        np.algo = hres[idx_best].algo;
        np.chosen_tile_id = tile_ids[idx_best];
        np.state = 1u;
        entry = np;
        have_ready = true;
      }
    }
    if (!ok) {
      if (np.c_desc) api.layout_destroy(np.c_desc);
      if (np.b_desc) api.layout_destroy(np.b_desc);
      if (np.a_desc) api.layout_destroy(np.a_desc);
      if (np.desc) api.desc_destroy(np.desc);
      np.c_desc = nullptr; np.b_desc = nullptr; np.a_desc = nullptr; np.desc = nullptr;
    }
    if (pref) api.pref_destroy(pref);
    std::lock_guard<std::mutex> lk(api.mu);
    api.cache[key] = np;
    if (have_ready) tl_slots[tl_idx] = {true, key, entry};
  }

  if (!have_ready) return AFM_PF_ERR_UNSUPPORTED;
  const cublasStatus_t st = api.matmul(
      api.handles[dev], entry.desc, &alpha,
      B, entry.a_desc, A, entry.b_desc,
      &beta, C, entry.c_desc, C, entry.c_desc,
      &entry.algo, ws, max_ws, stream);
  return (st == CUBLAS_STATUS_SUCCESS) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)dev; (void)arch_id; (void)M; (void)N; (void)K; (void)dtype;
  (void)transA; (void)transB; (void)A; (void)lda; (void)B; (void)ldb;
  (void)C; (void)ldc; (void)alpha; (void)beta; (void)ws; (void)ws_bytes; (void)stream;
  return AFM_PF_ERR_UNSUPPORTED;
#endif
}

int32_t pf_diff_pad_rows_bf16_launch(
    const void* src,
    void* dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C,
    cudaStream_t stream) noexcept {
  if (L == 0u || C == 0u || L_pad == L) return AFM_PF_OK;
  if (!src || !dst || L_pad < L) return AFM_PF_ERR_INVALID_ARG;
  diff_pad_rows_bf16_kernel<<<df_grid_256(static_cast<uint64_t>(L_pad) * C), 256u, 0, stream>>>(
      static_cast<const bf*>(src), static_cast<bf*>(dst), L, L_pad, C);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_unpad_rows_bf16_launch(
    const void* src,
    void* dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C,
    cudaStream_t stream) noexcept {
  if (L == 0u || C == 0u || L_pad == L) return AFM_PF_OK;
  if (!src || !dst || L_pad < L) return AFM_PF_ERR_INVALID_ARG;
  diff_unpad_rows_bf16_kernel<<<df_grid_256(static_cast<uint64_t>(L) * C), 256u, 0, stream>>>(
      static_cast<const bf*>(src), static_cast<bf*>(dst), L, C);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_pad_pair_bf16_launch(
    const void* src,
    void* dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C,
    cudaStream_t stream) noexcept {
  if (L == 0u || C == 0u || L_pad == L) return AFM_PF_OK;
  if (!src || !dst || L_pad < L) return AFM_PF_ERR_INVALID_ARG;
  const uint64_t total = static_cast<uint64_t>(L_pad) * L_pad * C;
  diff_pad_pair_bf16_kernel<<<df_grid_256(total), 256u, 0, stream>>>(
      static_cast<const bf*>(src), static_cast<bf*>(dst), L, L_pad, C);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_unpad_pair_bf16_launch(
    const void* src,
    void* dst,
    uint32_t L,
    uint32_t L_pad,
    uint32_t C,
    cudaStream_t stream) noexcept {
  if (L == 0u || C == 0u || L_pad == L) return AFM_PF_OK;
  if (!src || !dst || L_pad < L) return AFM_PF_ERR_INVALID_ARG;
  const uint64_t total = static_cast<uint64_t>(L) * L * C;
  diff_unpad_pair_bf16_kernel<<<df_grid_256(total), 256u, 0, stream>>>(
      static_cast<const bf*>(src), static_cast<bf*>(dst), L, L_pad, C);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_check_exact_zero_bf16_launch(
    const void* weights,
    uint64_t num_elems,
    uint32_t* out_nonzero_flag,
    cudaStream_t stream) noexcept {
  if (!out_nonzero_flag) return AFM_PF_ERR_INVALID_ARG;
  cudaError_t e = cudaMemsetAsync(out_nonzero_flag, 0, sizeof(uint32_t), stream);
  if (e != cudaSuccess) return AFM_PF_ERR_CUDA;
  if (!weights || num_elems == 0ULL) return AFM_PF_OK;
  diff_exact_zero_check_bf16_kernel<<<df_grid_256(num_elems), 256u, 0, stream>>>(
      static_cast<const uint16_t*>(weights), num_elems, out_nonzero_flag);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
}

int32_t pf_diff_grouped_adaln_proj_launch(
    const PfDiffGroupedAdalnSpec& spec,
    void* cublas_handle_opaque,
    void* device_ptr_ws,
    uint64_t device_ptr_ws_bytes,
    cudaStream_t stream) noexcept {
#if defined(__linux__) && defined(__CUDACC__)
  if (spec.num_blocks == 0u || spec.tokens == 0u || spec.C_s_cond == 0u) return AFM_PF_OK;
  if (!cublas_handle_opaque || !device_ptr_ws) return AFM_PF_ERR_INVALID_ARG;
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess) return AFM_PF_ERR_CUDA;
  if (cap_status != cudaStreamCaptureStatusNone) return AFM_PF_ERR_CAPTURE_UNSAFE;
  const uint32_t W = (spec.window_size == 4u || spec.window_size == 8u || spec.window_size == 24u)
                         ? spec.window_size
                         : 8u;
  // Require space for 2 grouped tables (3 pointer arrays x W pointers each).
  const uint64_t table_bytes = static_cast<uint64_t>(W) * 3ULL * sizeof(void*);
  if (device_ptr_ws_bytes < table_bytes * 2ULL) return AFM_PF_ERR_INVALID_ARG;
  // Preserve strictly distinct input sources for normalized affine vs raw gate projections.
  const bool has_affine = spec.norm_s_cond && spec.w_affine && spec.out_affine && spec.C_affine_out > 0u;
  const bool has_gate = spec.raw_s_cond && spec.w_gate && spec.out_gate && spec.C_gate_out > 0u;
  if (has_affine && has_gate && spec.norm_s_cond == spec.raw_s_cond) {
    return AFM_PF_ERR_INVALID_ARG;
  }

  cublasHandle_t handle = reinterpret_cast<cublasHandle_t>(cublas_handle_opaque);
  if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  uint8_t* ws_base = static_cast<uint8_t*>(device_ptr_ws);
  const void* host_ptrs[3 * 24];

  for (uint32_t b0 = 0u; b0 < spec.num_blocks; b0 += W) {
    const uint32_t cnt = std::min<uint32_t>(W, spec.num_blocks - b0);
    // Group 1: normalized s_cond affine projections.
    if (has_affine) {
      const void** d_a = reinterpret_cast<const void**>(ws_base);
      const void** d_b = d_a + W;
      void** d_c = reinterpret_cast<void**>(ws_base + static_cast<uint64_t>(W) * 2ULL * sizeof(void*));
      for (uint32_t i = 0u; i < cnt; ++i) {
        host_ptrs[i] = spec.w_affine[b0 + i];
        host_ptrs[W + i] = spec.norm_s_cond;
        host_ptrs[2u * W + i] = spec.out_affine[b0 + i];
      }
      if (cudaMemcpyAsync(d_a, host_ptrs, sizeof(void*) * cnt, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(d_b, host_ptrs + W, sizeof(void*) * cnt, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(d_c, host_ptrs + 2u * W, sizeof(void*) * cnt, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      const cublasStatus_t st = cublasGemmBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          static_cast<int>(spec.C_affine_out), static_cast<int>(spec.tokens), static_cast<int>(spec.C_s_cond),
          &alpha,
          d_a, CUDA_R_16BF, static_cast<int>(spec.C_s_cond),
          d_b, CUDA_R_16BF, static_cast<int>(spec.C_s_cond),
          &beta,
          d_c, CUDA_R_16BF, static_cast<int>(spec.C_affine_out),
          static_cast<int>(cnt),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
    }
    // Group 2: raw output-gate projections (strictly distinct raw_s_cond source!).
    if (has_gate) {
      uint8_t* gbase = ws_base + table_bytes;
      const void** d_a = reinterpret_cast<const void**>(gbase);
      const void** d_b = d_a + W;
      void** d_c = reinterpret_cast<void**>(gbase + static_cast<uint64_t>(W) * 2ULL * sizeof(void*));
      for (uint32_t i = 0u; i < cnt; ++i) {
        host_ptrs[i] = spec.w_gate[b0 + i];
        host_ptrs[W + i] = spec.raw_s_cond;
        host_ptrs[2u * W + i] = spec.out_gate[b0 + i];
      }
      if (cudaMemcpyAsync(d_a, host_ptrs, sizeof(void*) * cnt, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(d_b, host_ptrs + W, sizeof(void*) * cnt, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(d_c, host_ptrs + 2u * W, sizeof(void*) * cnt, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return AFM_PF_ERR_CUDA;
      }
      const cublasStatus_t st = cublasGemmBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N,
          static_cast<int>(spec.C_gate_out), static_cast<int>(spec.tokens), static_cast<int>(spec.C_s_cond),
          &alpha,
          d_a, CUDA_R_16BF, static_cast<int>(spec.C_s_cond),
          d_b, CUDA_R_16BF, static_cast<int>(spec.C_s_cond),
          &beta,
          d_c, CUDA_R_16BF, static_cast<int>(spec.C_gate_out),
          static_cast<int>(cnt),
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (st != CUBLAS_STATUS_SUCCESS) return AFM_PF_ERR_CUDA;
    }
  }
  return AFM_PF_OK;
#else
  (void)spec; (void)cublas_handle_opaque; (void)device_ptr_ws;
  (void)device_ptr_ws_bytes; (void)stream;
  return AFM_PF_ERR_UNSUPPORTED;
#endif
}

extern "C" AFM_PF_EXPORT int32_t afm_diff_while_graph_step_check(
    uint32_t* step_idx_ptr,
    uint32_t max_steps,
    uint64_t cond_handle_raw,
    void* stream) noexcept {
#if defined(__CUDACC__) && (CUDART_VERSION >= 12040)
  if (!step_idx_ptr || max_steps == 0u) return AFM_PF_ERR_INVALID_ARG;
  cudaGraphConditionalHandle handle = static_cast<cudaGraphConditionalHandle>(cond_handle_raw);
  diff_while_graph_step_check_kernel<<<1u, 1u, 0, static_cast<cudaStream_t>(stream)>>>(
      step_idx_ptr, max_steps, handle);
  return (cudaGetLastError() == cudaSuccess) ? AFM_PF_OK : AFM_PF_ERR_CUDA;
#else
  (void)step_idx_ptr; (void)max_steps; (void)cond_handle_raw; (void)stream;
  return AFM_PF_ERR_UNSUPPORTED;
#endif
}

extern "C" AFM_PF_EXPORT int32_t afm_diff_while_graph_build_hook(
    void* outer_graph_ptr,
    uint32_t* step_idx_ptr,
    uint32_t max_steps,
    void* out_body_graph_ptr,
    uint64_t* out_cond_handle_raw) noexcept {
#if defined(__CUDACC__) && (CUDART_VERSION >= 12040)
  if (!outer_graph_ptr || !step_idx_ptr || max_steps == 0u ||
      !out_body_graph_ptr || !out_cond_handle_raw) {
    return AFM_PF_ERR_INVALID_ARG;
  }
  cudaGraph_t outer = static_cast<cudaGraph_t>(outer_graph_ptr);
  cudaGraphConditionalHandle handle{};
  cudaError_t e = cudaGraphConditionalHandleCreate(
      &handle, outer, 1u, cudaGraphCondAssignDefault);
  if (e != cudaSuccess) return AFM_PF_ERR_CUDA;
  cudaGraphNodeParams cparams{};
  cparams.type = cudaGraphNodeTypeConditional;
  cparams.conditional.handle = handle;
  cparams.conditional.type = cudaGraphCondTypeWhile;
  cparams.conditional.size = 1u;
  cudaGraphNode_t cond_node = nullptr;
#if CUDART_VERSION >= 13000
  e = cudaGraphAddNode(&cond_node, outer, nullptr, nullptr, 0, &cparams);
#else
  e = cudaGraphAddNode(&cond_node, outer, nullptr, 0, &cparams);
#endif
  if (e != cudaSuccess || cparams.conditional.phGraph_out == nullptr) return AFM_PF_ERR_CUDA;
  *static_cast<cudaGraph_t*>(out_body_graph_ptr) = cparams.conditional.phGraph_out[0];
  *out_cond_handle_raw = static_cast<uint64_t>(handle);
  return AFM_PF_OK;
#else
  (void)outer_graph_ptr; (void)step_idx_ptr; (void)max_steps;
  (void)out_body_graph_ptr; (void)out_cond_handle_raw;
  return AFM_PF_ERR_UNSUPPORTED;
#endif
}

}  // namespace ariax_formers::pf
