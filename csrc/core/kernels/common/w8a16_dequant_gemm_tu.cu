// Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
// SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
//
// Fused in-register / SMEM-tile W8A16 GEMM & SwiGLU-GEMM CUDA kernels:
//   - INT8 group-128 (symmetric signed int8_t + BF16 group scale)
//   - FP8 E4M3FN group-32 (uint8_t E4M3FN max=448 + UE8M0 or BF16 group scale)
//   - Decodes directly into registers -> mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//     (FP32 accumulation, 0 B register spills, ZERO DRAM dequant buffer!)
//   - Portable across sm_80, sm_86, sm_89, sm_90a, sm_100a, sm_120a (zero <cuda_fp8.h>).
//   - w8a16_gemm_linear_kernel: standard linear (QKV / O / Cond / Down).
//   - w8a16_gemm_swiglu_kernel: fused silu(gate) * up epilogue (ESMC-6B 2560->6912, Diff 768->1536).

#include "w8a16_dequant_gemm.cuh"

#if (defined(TC2_HAS_CUDA) && (TC2_HAS_CUDA != 0)) || defined(__CUDACC__)

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <mutex>

#include "../../core/tc2_raii.hpp"

namespace ariax_formers::w8 {
namespace {

using bf = __nv_bfloat16;

constexpr float kInv448 = 1.0f / 448.0f;
constexpr float kMinNormalBf16 = 1.17549435e-38f;  // 2^-126

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ void mma16816(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  }
  return v;
}

// Pure-bit OCP FP8 E4M3FN decode/encode (sm_80..120a portable, zero <cuda_fp8.h>).
__device__ __forceinline__ float e4m3fn_to_f32_dev(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  if (exp == 0u) {
    const float v = static_cast<float>(man) * (1.0f / 512.0f);
    return (sign != 0u) ? -v : v;
  }
  if (exp == 15u && man == 7u) return 0.0f;
  return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn_dev(float x) {
  if (!isfinite(x)) return 0x7Eu;
  const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  const float ax = fabsf(x);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < (1.0f / 1024.0f)) return sign;
  if (ax < (1.0f / 64.0f)) {
    const uint32_t iq = static_cast<uint32_t>(rintf(ax * 512.0f));
    if (iq >= 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | iq);
  }
  const uint32_t bits = __float_as_uint(ax);
  uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  const uint32_t round_bit = 0x80000u;
  const uint32_t sticky = mant & 0x7FFFFu;
  const uint32_t lsb = (mant >> 20) & 1u;
  uint32_t man3 = mant >> 20;
  if ((mant & round_bit) && (sticky != 0u || lsb != 0u)) {
    man3 += 1u;
    if (man3 == 8u) {
      man3 = 0u;
      exp += 1u;
    }
  }
  const int e4 = static_cast<int>(exp) - 120;
  if (e4 > 15 || (e4 == 15 && man3 >= 6u)) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | man3);
}

__device__ __forceinline__ uint8_t amax_to_ue8m0_dev(float amax, float& inv_s) {
  if (!(amax > 0.0f) || !isfinite(amax)) {
    inv_s = 0.0f;
    return 127u;  // 2^0 = 1.0f safe zero-group scale.
  }
  const float need = amax * kInv448;
  if (need <= __uint_as_float(0x00800000u)) {
    inv_s = __uint_as_float((254u - 1u) << 23);
    return 1u;
  }
  uint32_t exp = (__float_as_uint(need) + 0x007FFFFFu) >> 23;
  exp = max(1u, min(exp, 254u));
  inv_s = (exp == 254u) ? __uint_as_float(0x00400000u) : __uint_as_float((254u - exp) << 23);
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float ue8m0_to_f32_dev(uint8_t e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127.
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float load_scale_dev(
    const uint8_t* scale_base,
    uint8_t scale_dtype,
    uint64_t idx) {
  if (scale_dtype == AFM_W8_SCALE_UE8M0) {
    return ue8m0_to_f32_dev(__ldg(scale_base + idx));
  }
  const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(scale_base) + idx);
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float load_src_val(
    const void* src, uint64_t idx, uint8_t is_fp32) {
  if (is_fp32) {
    return __ldg(static_cast<const float*>(src) + idx);
  }
  return __bfloat162float(__ldg(static_cast<const bf*>(src) + idx));
}

// ============================================================================
// Pack Kernels (1 warp per group; zero-pads [in_features, padded_in))
// ============================================================================

__global__ void __launch_bounds__(256) w8_pack_int8_g128_kernel(
    const void* __restrict__ src_w,
    int8_t* __restrict__ dst_q,
    bf* __restrict__ dst_scale,
    uint32_t* __restrict__ bad_flag,
    uint32_t out_features,
    uint32_t in_features,
    uint32_t padded_in,
    uint32_t n_groups,
    uint8_t src_is_fp32) {
  const uint64_t wid = static_cast<uint64_t>(blockIdx.x) * 8ULL + (threadIdx.x >> 5);
  const uint64_t total_groups = static_cast<uint64_t>(out_features) * n_groups;
  if (wid >= total_groups) return;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = wid / n_groups;
  const uint64_t g = wid - row * n_groups;
  const uint64_t k0 = g * AFM_W8_GROUP_INT8;
  const uint64_t src_row_off = row * in_features;
  const uint64_t dst_row_off = row * padded_in + k0;

  float vals[4];
  float amax = 0.0f;
  bool bad = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t col = static_cast<uint32_t>(k0) + lane + static_cast<uint32_t>(i * 32);
    if (col < in_features) {
      const float v = load_src_val(src_w, src_row_off + col, src_is_fp32);
      if (!isfinite(v)) {
        bad = true;
        vals[i] = 0.0f;
      } else {
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
      }
    } else {
      vals[i] = 0.0f;
    }
  }
  if (bad && bad_flag) {
    atomicOr(bad_flag, 1u);
  }
  amax = warp_max(amax);

  float inv_s = 0.0f;
  if (amax == 0.0f) {
    if (lane == 0u) dst_scale[row * n_groups + g] = __float2bfloat16_rn(1.0f);
  } else {
    const float scale_raw = amax * (1.0f / 127.0f);
    bf sb = __float2bfloat16_rn(scale_raw);
    float s_eff = __bfloat162float(sb);
    if (!isfinite(s_eff)) {
      if (lane == 0u && bad_flag) atomicOr(bad_flag, 1u);
      s_eff = 1.0f;
      sb = __float2bfloat16_rn(1.0f);
    } else if (s_eff <= 0.0f) {
      sb = __float2bfloat16_rn(kMinNormalBf16);
      s_eff = __bfloat162float(sb);
    }
    inv_s = 1.0f / s_eff;
    if (!isfinite(inv_s)) {
      if (lane == 0u && bad_flag) atomicOr(bad_flag, 1u);
      inv_s = 0.0f;
    }
    if (lane == 0u) dst_scale[row * n_groups + g] = sb;
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t j = lane + static_cast<uint32_t>(i * 32);
    const uint32_t col = static_cast<uint32_t>(k0) + j;
    int8_t q = 0;
    if (col < in_features && amax > 0.0f) {
      const float qf = rintf(vals[i] * inv_s);
      q = static_cast<int8_t>(fmaxf(-127.0f, fminf(127.0f, qf)));
    }
    dst_q[dst_row_off + j] = q;
  }
}

__global__ void __launch_bounds__(256) w8_pack_e4m3_g32_kernel(
    const void* __restrict__ src_w,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_scale,
    uint32_t* __restrict__ bad_flag,
    uint32_t out_features,
    uint32_t in_features,
    uint32_t padded_in,
    uint32_t n_groups,
    uint8_t src_is_fp32,
    uint8_t scale_dtype) {
  const uint64_t wid = static_cast<uint64_t>(blockIdx.x) * 8ULL + (threadIdx.x >> 5);
  const uint64_t total_groups = static_cast<uint64_t>(out_features) * n_groups;
  if (wid >= total_groups) return;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = wid / n_groups;
  const uint64_t g = wid - row * n_groups;
  const uint64_t k0 = g * AFM_W8_GROUP_E4M3;
  const uint32_t col = static_cast<uint32_t>(k0) + lane;

  float v = 0.0f;
  if (col < in_features) {
    v = load_src_val(src_w, row * in_features + col, src_is_fp32);
    if (!isfinite(v)) {
      if (bad_flag) atomicOr(bad_flag, 1u);
      v = 0.0f;
    }
  }
  const float amax = warp_max(fabsf(v));

  float inv_s = 0.0f;
  if (scale_dtype == AFM_W8_SCALE_UE8M0) {
    const uint8_t se = amax_to_ue8m0_dev(amax, inv_s);
    if (lane == 0u) dst_scale[row * n_groups + g] = se;
  } else {
    auto* s_bf16 = reinterpret_cast<bf*>(dst_scale);
    if (amax == 0.0f) {
      if (lane == 0u) s_bf16[row * n_groups + g] = __float2bfloat16_rn(1.0f);
    } else {
      const float scale_raw = amax * kInv448;
      bf sb = __float2bfloat16_rn(scale_raw);
      float s_eff = __bfloat162float(sb);
      if (!isfinite(s_eff)) {
        if (lane == 0u && bad_flag) atomicOr(bad_flag, 1u);
        s_eff = 1.0f;
        sb = __float2bfloat16_rn(1.0f);
      } else if (s_eff <= 0.0f) {
        sb = __float2bfloat16_rn(kMinNormalBf16);
        s_eff = __bfloat162float(sb);
      }
      inv_s = 1.0f / s_eff;
      if (!isfinite(inv_s)) {
        if (lane == 0u && bad_flag) atomicOr(bad_flag, 1u);
        inv_s = 0.0f;
      }
      if (lane == 0u) s_bf16[row * n_groups + g] = sb;
    }
  }

  dst_q[row * padded_in + col] =
      (col < in_features && amax > 0.0f) ? f32_to_e4m3fn_dev(v * inv_s) : 0u;
}

// ============================================================================
// Fused In-Register Decode Helper for m16n8k16 B-fragment
//   Lane owns (n = groupID, k = 2*tid + {0,1} and 2*tid + {8,9}) inside BK=32 tile.
// ============================================================================

template <uint32_t FORMAT>
__device__ __forceinline__ uint32_t decode_w_pair_to_bf16x2(
    uint8_t q0, uint8_t q1, float scale) {
  if constexpr (FORMAT == AFM_W8_FMT_INT8_G128) {
    const float f0 = static_cast<float>(static_cast<int8_t>(q0)) * scale;
    const float f1 = static_cast<float>(static_cast<int8_t>(q1)) * scale;
    return pack_bf16x2(f0, f1);
  } else {
    const float f0 = e4m3fn_to_f32_dev(q0) * scale;
    const float f1 = e4m3fn_to_f32_dev(q1) * scale;
    return pack_bf16x2(f0, f1);
  }
}

__device__ __forceinline__ void load_a_frag_from_smem(
    uint32_t (&a)[4],
    const bf (*sA)[40],
    int wm,
    int k_off,
    int g,
    int t2) {
  const int r0 = wm + g;
  const int r1 = r0 + 8;
  const int c0 = k_off + t2;
  const int c1 = c0 + 8;
  a[0] = *reinterpret_cast<const uint32_t*>(&sA[r0][c0]);
  a[1] = *reinterpret_cast<const uint32_t*>(&sA[r1][c0]);
  a[2] = *reinterpret_cast<const uint32_t*>(&sA[r0][c1]);
  a[3] = *reinterpret_cast<const uint32_t*>(&sA[r1][c1]);
}

// ============================================================================
// Kernel 1: Fused In-Register W8A16 Linear GEMM (BM=64, BN=32, BK=32, 4 warps)
//   ZERO global DRAM dequant buffer; LOCAL:0 spills.
// ============================================================================

template <uint32_t FORMAT>
__global__ void __launch_bounds__(128) w8a16_gemm_linear_kernel(
    const void* __restrict__ x_in,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ bias_opt,
    void* __restrict__ out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t padded_in,
    uint32_t n_groups,
    uint8_t scale_dtype,
    uint8_t x_is_fp32,
    uint8_t out_is_fp32) {
  constexpr int kBM = 64;
  constexpr int kBN = 32;
  constexpr int kBK = 32;

  __shared__ __align__(16) bf sA[kBM][40];      // 5120 B (padded to avoid bank conflicts)
  __shared__ __align__(16) uint8_t sW[kBN][40]; // 1280 B (8B-aligned row stride)
  __shared__ float sScale[kBN];                 // 128 B

  const uint32_t m0 = blockIdx.x * kBM;
  const uint32_t n0 = blockIdx.y * kBN;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t2 = (lane & 3) * 2;
  const int wm = wid * 16;

  float acc[4][4] = {};
  const uint32_t n_tiles = (K + kBK - 1u) / kBK;

  for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
    const uint32_t k0 = kt * kBK;
    const uint32_t grp = (FORMAT == AFM_W8_FMT_INT8_G128) ? (kt >> 2) : kt;

    // Load A[64, 32] into SMEM (2048 elems / 128 threads = 16 elems/thread).
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = tid + i * 128; // 0..1023 pairs
      const int r = idx >> 4;        // 0..63
      const int c = (idx & 15) * 2;  // 0..30
      const uint32_t gm = m0 + static_cast<uint32_t>(r);
      const uint32_t gk = k0 + static_cast<uint32_t>(c);
      uint32_t packed = 0u;
      if (gm < M && gk < K) {
        const uint64_t base = static_cast<uint64_t>(gm) * K + gk;
        const float v0 = load_src_val(x_in, base, x_is_fp32);
        const float v1 = (gk + 1u < K) ? load_src_val(x_in, base + 1u, x_is_fp32) : 0.0f;
        packed = pack_bf16x2(v0, v1);
      }
      *reinterpret_cast<uint32_t*>(&sA[r][c]) = packed;
    }

    // Load quantized W[32, 32] bytes into SMEM (1024 B / 128 threads = 8 B/thread).
    {
      const int r = tid >> 2;        // 0..31
      const int c = (tid & 3) * 8;   // 0, 8, 16, 24
      const uint32_t gn = n0 + static_cast<uint32_t>(r);
      uint2 raw_w = {0u, 0u};
      if (gn < N && k0 < padded_in) {
        raw_w = *reinterpret_cast<const uint2*>(w_q + static_cast<uint64_t>(gn) * padded_in + k0 + c);
      }
      *reinterpret_cast<uint2*>(&sW[r][c]) = raw_w;
    }

    // Load per-row group scale (32 floats).
    if (tid < kBN) {
      const uint32_t gn = n0 + static_cast<uint32_t>(tid);
      sScale[tid] = (gn < N && grp < n_groups)
          ? load_scale_dev(w_scale, scale_dtype, static_cast<uint64_t>(gn) * n_groups + grp)
          : 0.0f;
    }
    __syncthreads();

    // Two k16 sub-steps: decode W directly in registers -> mma16816.
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int koff = ks * 16;
      uint32_t a_frag[4];
      load_a_frag_from_smem(a_frag, sA, wm, koff, g, t2);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int nr = ni * 8 + g;
        const float s = sScale[nr];
        const uint32_t b0 = decode_w_pair_to_bf16x2<FORMAT>(
            sW[nr][koff + t2], sW[nr][koff + t2 + 1], s);
        const uint32_t b1 = decode_w_pair_to_bf16x2<FORMAT>(
            sW[nr][koff + t2 + 8], sW[nr][koff + t2 + 9], s);
        mma16816(acc[ni], a_frag, b0, b1);
      }
    }
    __syncthreads();
  }

  // Epilogue: optional FP32 bias add + BF16/FP32 store.
  const uint32_t r0 = m0 + static_cast<uint32_t>(wm + g);
  const uint32_t r1 = r0 + 8u;
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const uint32_t c0 = n0 + static_cast<uint32_t>(ni * 8 + t2);
    const uint32_t c1 = c0 + 1u;
    const float b0 = (bias_opt && c0 < N) ? __ldg(bias_opt + c0) : 0.0f;
    const float b1 = (bias_opt && c1 < N) ? __ldg(bias_opt + c1) : 0.0f;
    if (r0 < M) {
      const uint64_t off = static_cast<uint64_t>(r0) * N;
      if (out_is_fp32) {
        auto* op = static_cast<float*>(out) + off;
        if (c0 < N) op[c0] = acc[ni][0] + b0;
        if (c1 < N) op[c1] = acc[ni][1] + b1;
      } else {
        auto* op = static_cast<bf*>(out) + off;
        if (c0 < N) op[c0] = __float2bfloat16_rn(acc[ni][0] + b0);
        if (c1 < N) op[c1] = __float2bfloat16_rn(acc[ni][1] + b1);
      }
    }
    if (r1 < M) {
      const uint64_t off = static_cast<uint64_t>(r1) * N;
      if (out_is_fp32) {
        auto* op = static_cast<float*>(out) + off;
        if (c0 < N) op[c0] = acc[ni][2] + b0;
        if (c1 < N) op[c1] = acc[ni][3] + b1;
      } else {
        auto* op = static_cast<bf*>(out) + off;
        if (c0 < N) op[c0] = __float2bfloat16_rn(acc[ni][2] + b0);
        if (c1 < N) op[c1] = __float2bfloat16_rn(acc[ni][3] + b1);
      }
    }
  }
}

// ============================================================================
// Kernel 2: Fused W8A16 SwiGLU GEMM (BM=64, BH=16, BK=32, 4 warps)
//   Reuses A tile across gate[0..H-1] and up[H..2H-1]; computes exact FP32
//   silu(gate) * up in registers and writes [M, H] directly!
// ============================================================================

template <uint32_t FORMAT>
__global__ void __launch_bounds__(128) w8a16_gemm_swiglu_kernel(
    const void* __restrict__ x_in,
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ bias_opt,
    void* __restrict__ out,
    uint32_t M,
    uint32_t H,
    uint32_t K,
    uint32_t padded_in,
    uint32_t n_groups,
    uint8_t scale_dtype,
    uint8_t x_is_fp32,
    uint8_t out_is_fp32) {
  constexpr int kBM = 64;
  constexpr int kBH = 16;
  constexpr int kBK = 32;

  __shared__ __align__(16) bf sA[kBM][40];         // 5120 B
  __shared__ __align__(16) uint8_t sWg[kBH][40];   // 640 B (gate rows, 8B-aligned stride)
  __shared__ __align__(16) uint8_t sWu[kBH][40];   // 640 B (up rows, 8B-aligned stride)
  __shared__ float sSg[kBH];
  __shared__ float sSu[kBH];

  const uint32_t m0 = blockIdx.x * kBM;
  const uint32_t h0 = blockIdx.y * kBH;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t2 = (lane & 3) * 2;
  const int wm = wid * 16;

  float acc_g[2][4] = {};
  float acc_u[2][4] = {};
  const uint32_t n_tiles = (K + kBK - 1u) / kBK;

  for (uint32_t kt = 0u; kt < n_tiles; ++kt) {
    const uint32_t k0 = kt * kBK;
    const uint32_t grp = (FORMAT == AFM_W8_FMT_INT8_G128) ? (kt >> 2) : kt;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = tid + i * 128;
      const int r = idx >> 4;
      const int c = (idx & 15) * 2;
      const uint32_t gm = m0 + static_cast<uint32_t>(r);
      const uint32_t gk = k0 + static_cast<uint32_t>(c);
      uint32_t packed = 0u;
      if (gm < M && gk < K) {
        const uint64_t base = static_cast<uint64_t>(gm) * K + gk;
        const float v0 = load_src_val(x_in, base, x_is_fp32);
        const float v1 = (gk + 1u < K) ? load_src_val(x_in, base + 1u, x_is_fp32) : 0.0f;
        packed = pack_bf16x2(v0, v1);
      }
      *reinterpret_cast<uint32_t*>(&sA[r][c]) = packed;
    }

    // 128 threads load 16x32 gate (threads 0..63) and 16x32 up (threads 64..127) in parallel!
    {
      const int is_up = tid >> 6;        // 0=gate, 1=up
      const int local = tid & 63;
      const int r = local >> 2;          // 0..15
      const int c = (local & 3) * 8;     // 0, 8, 16, 24
      const uint32_t gn = h0 + static_cast<uint32_t>(r) + (is_up ? H : 0u);
      const uint32_t max_n = is_up ? (2u * H) : H;
      uint2 raw_w = {0u, 0u};
      if (gn < max_n && k0 < padded_in) {
        raw_w = *reinterpret_cast<const uint2*>(w_q + static_cast<uint64_t>(gn) * padded_in + k0 + c);
      }
      if (is_up) {
        *reinterpret_cast<uint2*>(&sWu[r][c]) = raw_w;
      } else {
        *reinterpret_cast<uint2*>(&sWg[r][c]) = raw_w;
      }
    }

    if (tid < kBH * 2) {
      const int is_up = tid >> 4;
      const int r = tid & 15;
      const uint32_t gn = h0 + static_cast<uint32_t>(r) + (is_up ? H : 0u);
      const float sv = ((h0 + static_cast<uint32_t>(r)) < H && grp < n_groups)
          ? load_scale_dev(w_scale, scale_dtype, static_cast<uint64_t>(gn) * n_groups + grp)
          : 0.0f;
      if (is_up) sSu[r] = sv; else sSg[r] = sv;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int koff = ks * 16;
      uint32_t a_frag[4];
      load_a_frag_from_smem(a_frag, sA, wm, koff, g, t2);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const int nr = ni * 8 + g;
        const float sg = sSg[nr];
        const float su = sSu[nr];
        const uint32_t bg0 = decode_w_pair_to_bf16x2<FORMAT>(
            sWg[nr][koff + t2], sWg[nr][koff + t2 + 1], sg);
        const uint32_t bg1 = decode_w_pair_to_bf16x2<FORMAT>(
            sWg[nr][koff + t2 + 8], sWg[nr][koff + t2 + 9], sg);
        mma16816(acc_g[ni], a_frag, bg0, bg1);
        const uint32_t bu0 = decode_w_pair_to_bf16x2<FORMAT>(
            sWu[nr][koff + t2], sWu[nr][koff + t2 + 1], su);
        const uint32_t bu1 = decode_w_pair_to_bf16x2<FORMAT>(
            sWu[nr][koff + t2 + 8], sWu[nr][koff + t2 + 9], su);
        mma16816(acc_u[ni], a_frag, bu0, bu1);
      }
    }
    __syncthreads();
  }

  const uint32_t r0 = m0 + static_cast<uint32_t>(wm + g);
  const uint32_t r1 = r0 + 8u;
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const uint32_t c0 = h0 + static_cast<uint32_t>(ni * 8 + t2);
    const uint32_t c1 = c0 + 1u;
    const float bg0 = (bias_opt && c0 < H) ? __ldg(bias_opt + c0) : 0.0f;
    const float bg1 = (bias_opt && c1 < H) ? __ldg(bias_opt + c1) : 0.0f;
    const float bu0 = (bias_opt && c0 < H) ? __ldg(bias_opt + H + c0) : 0.0f;
    const float bu1 = (bias_opt && c1 < H) ? __ldg(bias_opt + H + c1) : 0.0f;

    auto silu_mul = [](float gval, float uval) noexcept -> float {
      return (gval / (1.0f + expf(-gval))) * uval;
    };

    if (r0 < M) {
      const uint64_t off = static_cast<uint64_t>(r0) * H;
      if (out_is_fp32) {
        auto* op = static_cast<float*>(out) + off;
        if (c0 < H) op[c0] = silu_mul(acc_g[ni][0] + bg0, acc_u[ni][0] + bu0);
        if (c1 < H) op[c1] = silu_mul(acc_g[ni][1] + bg1, acc_u[ni][1] + bu1);
      } else {
        auto* op = static_cast<bf*>(out) + off;
        if (c0 < H) op[c0] = __float2bfloat16_rn(silu_mul(acc_g[ni][0] + bg0, acc_u[ni][0] + bu0));
        if (c1 < H) op[c1] = __float2bfloat16_rn(silu_mul(acc_g[ni][1] + bg1, acc_u[ni][1] + bu1));
      }
    }
    if (r1 < M) {
      const uint64_t off = static_cast<uint64_t>(r1) * H;
      if (out_is_fp32) {
        auto* op = static_cast<float*>(out) + off;
        if (c0 < H) op[c0] = silu_mul(acc_g[ni][2] + bg0, acc_u[ni][2] + bu0);
        if (c1 < H) op[c1] = silu_mul(acc_g[ni][3] + bg1, acc_u[ni][3] + bu1);
      } else {
        auto* op = static_cast<bf*>(out) + off;
        if (c0 < H) op[c0] = __float2bfloat16_rn(silu_mul(acc_g[ni][2] + bg0, acc_u[ni][2] + bu0));
        if (c1 < H) op[c1] = __float2bfloat16_rn(silu_mul(acc_g[ni][3] + bg1, acc_u[ni][3] + bu1));
      }
    }
  }
}

// Per-device 4-byte non-finite scale sentinel strictly for non-capturing pack().
struct PackBadFlagSlot {
  std::mutex mu;
  tc2::trunk::UniqueDeviceMem mem;
};

PackBadFlagSlot* get_pack_bad_flag_slot(int dev) noexcept {
  static constexpr int kMaxDevs = 32;
  if (dev < 0 || dev >= kMaxDevs) return nullptr;
  static PackBadFlagSlot slots[kMaxDevs];
  return &slots[dev];
}

}  // namespace

int32_t w8_pack_cuda(
    const AfmW8PlanV1& plan,
    const AfmW8RowV1& row,
    uint8_t* out_slab,
    int dev,
    cudaStream_t stream) noexcept {
  PackBadFlagSlot* slot = get_pack_bad_flag_slot(dev);
  if (!slot) return AFM_W8_ERR_OOM;
  // Serialize the complete clear -> kernel -> D2H -> sync -> readback interval per device.
  std::lock_guard<std::mutex> lk(slot->mu);
  if (!slot->mem) {
    tc2::trunk::UniqueDeviceMem mem;
    if (tc2::trunk::UniqueDeviceMem::allocate(&mem, sizeof(uint32_t)) != cudaSuccess) {
      return AFM_W8_ERR_OOM;
    }
    slot->mem = std::move(mem);
  }
  uint32_t* bad_flag = slot->mem.as<uint32_t>();
  if (cudaMemsetAsync(bad_flag, 0, sizeof(uint32_t), stream) != cudaSuccess) {
    return AFM_W8_ERR_CUDA;
  }

  const uint64_t total_groups = static_cast<uint64_t>(row.out_features) * row.n_groups;
  const uint32_t grid = static_cast<uint32_t>((total_groups + 7ULL) / 8ULL);
  const uint8_t src_is_fp32 = (plan.flags & AFM_W8_FLAG_X_IN_FP32) ? 1u : 0u;
  uint8_t* w_dst = out_slab + row.weight_off;
  uint8_t* s_dst = out_slab + row.scale_off;

  if (plan.format == AFM_W8_FMT_INT8_G128) {
    w8_pack_int8_g128_kernel<<<grid, 256, 0, stream>>>(
        plan.x_or_src_w,
        reinterpret_cast<int8_t*>(w_dst),
        reinterpret_cast<bf*>(s_dst),
        bad_flag,
        row.out_features,
        row.in_features,
        row.padded_in,
        row.n_groups,
        src_is_fp32);
  } else if (plan.format == AFM_W8_FMT_E4M3_G32) {
    w8_pack_e4m3_g32_kernel<<<grid, 256, 0, stream>>>(
        plan.x_or_src_w,
        w_dst,
        s_dst,
        bad_flag,
        row.out_features,
        row.in_features,
        row.padded_in,
        row.n_groups,
        src_is_fp32,
        row.scale_dtype);
  } else {
    return AFM_W8_ERR_INVALID_ARG;
  }
  if (cudaGetLastError() != cudaSuccess) return AFM_W8_ERR_CUDA;

  if (row.has_bias) {
    if (cudaMemcpyAsync(
            out_slab + row.bias_off,
            plan.out_ptr,
            static_cast<size_t>(row.out_features) * sizeof(float),
            cudaMemcpyDeviceToDevice,
            stream) != cudaSuccess) {
      return AFM_W8_ERR_CUDA;
    }
  }

  uint32_t host_bad = 0u;
  if (cudaMemcpyAsync(&host_bad, bad_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
    return AFM_W8_ERR_CUDA;
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) return AFM_W8_ERR_CUDA;
  if (host_bad != 0u) return AFM_W8_ERR_NONFINITE_SCALE;
  return AFM_W8_OK;
}

int32_t w8_fwd_cuda(
    const AfmW8PlanV1& plan,
    const AfmW8RowV1& row,
    const uint8_t* slab,
    int /*dev*/,
    cudaStream_t stream) noexcept {
  const uint8_t* w_q = slab + row.weight_off;
  const uint8_t* w_s = slab + row.scale_off;
  const float* b_ptr = row.has_bias
      ? reinterpret_cast<const float*>(slab + row.bias_off)
      : nullptr;
  const uint8_t x_is_fp32 = (plan.flags & AFM_W8_FLAG_X_IN_FP32) ? 1u : 0u;
  const uint8_t out_is_fp32 = (plan.flags & AFM_W8_FLAG_OUT_FP32) ? 1u : 0u;
  const bool is_swiglu = (plan.flags & AFM_W8_FLAG_SWIGLU) != 0u;

  if (is_swiglu) {
    const uint32_t H = row.out_features >> 1;
    const dim3 grid((plan.m_tokens + 63u) >> 6, (H + 15u) >> 4);
    if (plan.format == AFM_W8_FMT_INT8_G128) {
      w8a16_gemm_swiglu_kernel<AFM_W8_FMT_INT8_G128><<<grid, 128, 0, stream>>>(
          plan.x_or_src_w, w_q, w_s, b_ptr, plan.out_ptr,
          plan.m_tokens, H, row.in_features, row.padded_in, row.n_groups,
          row.scale_dtype, x_is_fp32, out_is_fp32);
    } else {
      w8a16_gemm_swiglu_kernel<AFM_W8_FMT_E4M3_G32><<<grid, 128, 0, stream>>>(
          plan.x_or_src_w, w_q, w_s, b_ptr, plan.out_ptr,
          plan.m_tokens, H, row.in_features, row.padded_in, row.n_groups,
          row.scale_dtype, x_is_fp32, out_is_fp32);
    }
  } else {
    const dim3 grid((plan.m_tokens + 63u) >> 6, (row.out_features + 31u) >> 5);
    if (plan.format == AFM_W8_FMT_INT8_G128) {
      w8a16_gemm_linear_kernel<AFM_W8_FMT_INT8_G128><<<grid, 128, 0, stream>>>(
          plan.x_or_src_w, w_q, w_s, b_ptr, plan.out_ptr,
          plan.m_tokens, row.out_features, row.in_features, row.padded_in, row.n_groups,
          row.scale_dtype, x_is_fp32, out_is_fp32);
    } else {
      w8a16_gemm_linear_kernel<AFM_W8_FMT_E4M3_G32><<<grid, 128, 0, stream>>>(
          plan.x_or_src_w, w_q, w_s, b_ptr, plan.out_ptr,
          plan.m_tokens, row.out_features, row.in_features, row.padded_in, row.n_groups,
          row.scale_dtype, x_is_fp32, out_is_fp32);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? AFM_W8_OK : AFM_W8_ERR_CUDA;
}

}  // namespace ariax_formers::w8

#endif  // (TC2_HAS_CUDA != 0) || __CUDACC__
